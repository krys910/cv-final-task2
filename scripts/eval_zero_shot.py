#!/usr/bin/env python3
"""
Zero-shot 跨环境泛化评估 — 在未见过的环境 D 上测试模型。

指标:
  - Action L1 Loss (动作预测误差)
  - 各维度平均绝对误差
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor.converters import _extract_complementary_data, create_transition
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "act_calvin.yaml"


def adapt_calvin_batch(batch: dict) -> dict:
    batch = dict(batch)
    if "actions" in batch and "action" not in batch:
        batch["action"] = batch["actions"]
    if "actions_is_pad" in batch and "action_is_pad" not in batch:
        batch["action_is_pad"] = batch["actions_is_pad"]
    return batch


def adapt_calvin_metadata(ds_meta):
    if "actions" in ds_meta.features and "action" not in ds_meta.features:
        ds_meta.features["action"] = ds_meta.features["actions"]
    if "state" in ds_meta.features and OBS_STATE not in ds_meta.features:
        ds_meta.features[OBS_STATE] = ds_meta.features["state"]
    if ds_meta.stats and "actions" in ds_meta.stats and "action" not in ds_meta.stats:
        ds_meta.stats["action"] = ds_meta.stats["actions"]
    if ds_meta.stats and "state" in ds_meta.stats and OBS_STATE not in ds_meta.stats:
        ds_meta.stats[OBS_STATE] = ds_meta.stats["state"]
    return ds_meta


def calvin_batch_to_transition(batch: dict):
    batch = adapt_calvin_batch(batch)
    observation = {}
    for key in ("image", "wrist_image"):
        if key in batch:
            observation[key] = batch.pop(key)
    if "state" in batch:
        observation[OBS_STATE] = batch.pop("state")
    comp = _extract_complementary_data(batch)
    return create_transition(
        observation=observation or None,
        action=batch.get(ACTION),
        complementary_data=comp or None,
    )


def attach_calvin_preprocessor(preprocessor):
    preprocessor.to_transition = calvin_batch_to_transition
    return preprocessor


def squeeze_temporal_dims(batch: dict, keys: list[str]) -> dict:
    batch = dict(batch)
    for key in keys:
        if key not in batch:
            continue
        t = batch[key]
        if isinstance(t, torch.Tensor) and t.dim() == 5 and t.shape[1] == 1:
            batch[key] = t.squeeze(1)
    return batch


def build_delta_timestamps(meta, chunk_size: int) -> dict[str, list[float]]:
    fps = meta.fps
    action_key = "actions" if "actions" in meta.features else "action"
    delta: dict[str, list[float]] = {action_key: [i / fps for i in range(chunk_size)]}
    for cam in meta.camera_keys:
        delta[cam] = [0.0]
    return delta


def load_policy_from_checkpoint(checkpoint_dir: Path, ds_meta) -> tuple[PreTrainedPolicy, object]:
    checkpoint_dir = Path(checkpoint_dir)
    policy_dir = checkpoint_dir / "pretrained_model" if (checkpoint_dir / "pretrained_model").exists() else checkpoint_dir

    from lerobot.policies.act.modeling_act import ACTPolicy

    if (policy_dir / "config.json").exists():
        policy = ACTPolicy.from_pretrained(str(policy_dir))
        preprocessor, _ = make_pre_post_processors(
            policy_cfg=policy.config,
            dataset_stats=ds_meta.stats,
            pretrained_path=str(policy_dir),
        )
        return policy, attach_calvin_preprocessor(preprocessor)

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "act_calvin.yaml").read_text())
    policy_cfg = dict(cfg["policy"])
    policy_cfg.pop("type", None)
    act_config = ACTConfig(**policy_cfg)
    policy = make_policy(cfg=act_config, ds_meta=ds_meta)
    preprocessor, _ = make_pre_post_processors(policy_cfg=act_config, dataset_stats=ds_meta.stats)
    return policy, attach_calvin_preprocessor(preprocessor)


def prepare_act_batch(batch: dict, policy: PreTrainedPolicy) -> dict:
    """与 ACTPolicy.forward 一致，为 model() 调用补充 OBS_IMAGES。"""
    batch = dict(batch)
    if policy.config.image_features:
        batch[OBS_IMAGES] = [batch[key] for key in policy.config.image_features if key in batch]
    return batch


@torch.no_grad()
def evaluate_on_dataset(
    policy: PreTrainedPolicy,
    preprocessor,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict:
    # ACT+VAE 在 eval() 下 forward 无法算 KL；评估 loss 时保持 train() + no_grad
    policy.train()
    total_l1 = 0.0
    total_loss = 0.0
    dim_errors = None
    count = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        batch = preprocessor(batch)
        batch = squeeze_temporal_dims(batch, list(policy.config.image_features.keys()))
        batch = prepare_act_batch(batch, policy)
        loss, output = policy.forward(batch)
        total_loss += loss.item()
        total_l1 += output.get("l1_loss", loss.item())

        # 逐维度 L1
        action = batch["action"]
        if "action_is_pad" in batch:
            mask = ~batch["action_is_pad"].unsqueeze(-1)
        else:
            mask = torch.ones_like(action)

        if hasattr(policy, "model"):
            pred = policy.model(batch)[0]
        else:
            pred = policy(batch)[0] if callable(getattr(policy, "__call__", None)) else action

        err = (action - pred).abs() * mask
        dim_err = err.sum(dim=(0, 1)) / mask.sum(dim=(0, 1)).clamp(min=1)
        dim_errors = dim_err.cpu() if dim_errors is None else dim_errors + dim_err.cpu()
        count += 1
        if max_batches and count >= max_batches:
            break

    n = max(count, 1)
    result = {
        "num_batches": count,
        "loss": total_loss / n,
        "action_l1_loss": total_l1 / n,
    }
    if dim_errors is not None:
        dim_names = ["x", "y", "z", "rx", "ry", "rz", "gripper"]
        result["per_dim_l1"] = {dim_names[i]: dim_errors[i].item() / n for i in range(min(7, len(dim_errors)))}
    return result


def plot_comparison(results: dict[str, dict], output_path: Path) -> None:
    models = list(results.keys())
    l1_values = [results[m]["action_l1_loss"] for m in models]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, l1_values, color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("Action L1 Loss")
    ax.set_title("Zero-shot 跨环境泛化 — 环境 D 动作误差对比")
    for bar, val in zip(bars, l1_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.4f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logging.info("对比图已保存: %s", output_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Zero-shot 环境 D 评估")
    parser.add_argument("--dataset-root", type=Path, required=True, help="splitD v3.0 数据集路径")
    parser.add_argument("--repo-id", type=str, default="local/splitD")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="checkpoint 目录列表")
    parser.add_argument("--names", nargs="+", required=True, help="模型名称 (与 checkpoints 对应)")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "eval_env_d")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if len(args.checkpoints) != len(args.names):
        raise ValueError("--checkpoints 与 --names 数量须一致")

    device_str = args.device
    if not device_str:
        device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_str)

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "act_calvin.yaml").read_text())
    chunk_size = cfg["policy"]["chunk_size"]

    ds_meta = LeRobotDatasetMetadata(repo_id=args.repo_id, root=str(args.dataset_root))
    ds_meta = adapt_calvin_metadata(ds_meta)
    delta_timestamps = build_delta_timestamps(ds_meta, chunk_size)

    eval_ds = LeRobotDataset(
        repo_id=args.repo_id,
        root=str(args.dataset_root),
        delta_timestamps=delta_timestamps,
        video_backend=cfg["dataset"].get("video_backend", "pyav"),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for ckpt_path, name in zip(args.checkpoints, args.names):
        logging.info("评估模型: %s (%s)", name, ckpt_path)
        policy, preprocessor = load_policy_from_checkpoint(Path(ckpt_path), ds_meta)
        policy.to(device)
        metrics = evaluate_on_dataset(policy, preprocessor, eval_loader, device, args.max_batches)
        all_results[name] = metrics
        logging.info("%s: action_l1_loss=%.6f", name, metrics["action_l1_loss"])

    results_path = args.output_dir / "zero_shot_results.json"
    results_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
    plot_comparison(all_results, args.output_dir / "zero_shot_comparison.png")
    print(json.dumps(all_results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
