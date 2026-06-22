#!/usr/bin/env python3
"""
ACT 训练脚本 — 支持 WandB 日志、验证集 Action L1 Loss 曲线。

用于:
  - 阶段 1: 仅环境 B 基础策略训练
  - 阶段 2: 环境 A+B+C 联合训练 (相同超参数)
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.utils import cycle
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import get_step_checkpoint_dir, save_checkpoint, update_last_checkpoint
from lerobot.processor.converters import _extract_complementary_data, create_transition
from lerobot.utils.constants import ACTION, OBS_STATE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "act_calvin.yaml"


def adapt_calvin_batch(batch: dict) -> dict:
    """将 xiaoma26 数据集的 actions 键映射为 ACT 期望的 action 键。"""
    batch = dict(batch)
    if "actions" in batch and "action" not in batch:
        batch["action"] = batch["actions"]
    if "actions_is_pad" in batch and "action_is_pad" not in batch:
        batch["action_is_pad"] = batch["actions_is_pad"]
    return batch


def adapt_calvin_metadata(ds_meta):
    """为 ACT 补充 action / observation.state 别名；保留 actions 供数据集读取。"""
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
    """CALVIN 数据集使用扁平键名，需手动组装 EnvTransition 供 preprocessor 使用。"""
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


def squeeze_temporal_dims(batch: dict, keys: list[str]) -> dict:
    """LeRobot delta_timestamps 可能产生 (B, 1, C, H, W)，ResNet 需要 (B, C, H, W)。"""
    batch = dict(batch)
    for key in keys:
        if key not in batch:
            continue
        t = batch[key]
        if isinstance(t, torch.Tensor) and t.dim() == 5 and t.shape[1] == 1:
            batch[key] = t.squeeze(1)
    return batch


def resolve_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_episodes(
    num_episodes: int,
    val_ratio: float,
    seed: int,
    pool: list[int] | None = None,
) -> tuple[list[int], list[int]]:
    indices = list(pool) if pool is not None else list(range(num_episodes))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_count = max(1, int(len(indices) * val_ratio))
    val_eps = sorted(indices[:val_count])
    train_eps = sorted(indices[val_count:])
    return train_eps, val_eps


def get_scene_episodes(dataset_root: Path, scene: str) -> list[int]:
    import pandas as pd

    ep_dir = dataset_root / "meta" / "episodes"
    frames = [pd.read_parquet(p) for p in ep_dir.rglob("*.parquet")]
    df = pd.concat(frames, ignore_index=True)
    eps = sorted(df.loc[df["scene"] == scene, "episode_index"].astype(int).tolist())
    if not eps:
        raise ValueError(f"scene={scene} 未找到任何 episode，请检查 {ep_dir}")
    return eps


def build_delta_timestamps(meta, chunk_size: int) -> dict[str, list[float]]:
    fps = meta.fps
    # parquet 列名是 actions，与 metadata 中 action 别名不同
    action_key = "actions" if "actions" in meta.features else "action"
    delta: dict[str, list[float]] = {
        action_key: [i / fps for i in range(chunk_size)],
    }
    for cam in meta.camera_keys:
        delta[cam] = [0.0]
    return delta


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate(
    policy: PreTrainedPolicy,
    preprocessor,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    # ACT + VAE 在 eval() 下不返回 latent，验证时需保持 train() 模式（仍 no_grad）
    policy.train()
    totals = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0}
    count = 0
    for batch in dataloader:
        batch = preprocessor(batch)
        batch = squeeze_temporal_dims(batch, list(policy.config.image_features.keys()))
        loss, output = policy.forward(batch)
        totals["loss"] += loss.item()
        totals["l1_loss"] += output.get("l1_loss", 0.0)
        totals["kld_loss"] += output.get("kld_loss", 0.0)
        count += 1
        if max_batches and count >= max_batches:
            break
    policy.train()
    if count == 0:
        return totals
    return {k: v / count for k, v in totals.items()}


def train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    policy_cfg = dict(cfg["policy"])
    policy_cfg.pop("type", None)
    train_cfg = cfg["training"]
    wandb_cfg = cfg.get("wandb", {})

    device_str = resolve_device(args.device)
    device = torch.device(device_str)
    set_seed(train_cfg.get("seed", 1000))

    dataset_root = Path(args.dataset_root)
    repo_id = args.repo_id

    meta_path = dataset_root / "meta" / "info.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"数据集不存在: {dataset_root}\n请先运行 scripts/prepare_datasets.py")

    chunk_size = policy_cfg["chunk_size"]
    delta_timestamps = None  # 先加载 meta

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    ds_meta = LeRobotDatasetMetadata(repo_id=repo_id, root=str(dataset_root))
    ds_meta = adapt_calvin_metadata(ds_meta)
    delta_timestamps = build_delta_timestamps(ds_meta, chunk_size)

    episode_pool = get_scene_episodes(dataset_root, args.scene_filter) if args.scene_filter else None
    train_eps, val_eps = split_episodes(
        ds_meta.total_episodes,
        train_cfg.get("val_ratio", 0.1),
        train_cfg.get("seed", 1000),
        pool=episode_pool,
    )
    logging.info("Train episodes: %d, Val episodes: %d", len(train_eps), len(val_eps))

    train_ds = LeRobotDataset(
        repo_id=repo_id,
        root=str(dataset_root),
        episodes=train_eps,
        delta_timestamps=delta_timestamps,
        video_backend=cfg["dataset"].get("video_backend", "pyav"),
    )
    val_ds = LeRobotDataset(
        repo_id=repo_id,
        root=str(dataset_root),
        episodes=val_eps,
        delta_timestamps=delta_timestamps,
        video_backend=cfg["dataset"].get("video_backend", "pyav"),
    )

    act_config = ACTConfig(**policy_cfg)
    act_config.device = device_str

    policy = make_policy(cfg=act_config, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=act_config,
        dataset_stats=ds_meta.stats,
    )
    preprocessor.to_transition = calvin_batch_to_transition

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.default import DatasetConfig

    pipe_cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=repo_id, root=str(dataset_root)),
        policy=act_config,
        batch_size=train_cfg["batch_size"],
        steps=train_cfg["steps"],
        num_workers=train_cfg.get("num_workers", 4),
        output_dir=output_dir,
        job_name=args.job_name,
    )
    pipe_cfg.optimizer = act_config.get_optimizer_preset()
    pipe_cfg.scheduler = act_config.get_scheduler_preset()
    optimizer, lr_scheduler = make_optimizer_and_scheduler(pipe_cfg, policy)
    (output_dir / "train_config.json").write_text(json.dumps({"policy": policy_cfg, "training": train_cfg}, indent=2))
    (output_dir / "split_info.json").write_text(
        json.dumps({"train_episodes": train_eps, "val_episodes": val_eps}, indent=2)
    )

    wandb_logger = None
    if wandb_cfg.get("enable", True) and not args.no_wandb:
        import wandb

        wandb.init(
            project=wandb_cfg.get("project", "calvin-act-cross-env"),
            entity=wandb_cfg.get("entity"),
            name=args.job_name,
            config={"policy": policy_cfg, "training": train_cfg, "dataset": str(dataset_root)},
            dir=str(output_dir),
        )
        wandb_logger = wandb

    drop_n = getattr(act_config, "drop_n_last_frames", None)
    if drop_n is not None:
        train_sampler = EpisodeAwareSampler(
            train_ds.meta.episodes["dataset_from_index"],
            train_ds.meta.episodes["dataset_to_index"],
            episode_indices_to_use=train_eps,
            drop_n_last_frames=drop_n,
            shuffle=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg["batch_size"],
            sampler=train_sampler,
            num_workers=train_cfg.get("num_workers", 4),
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg["batch_size"],
            shuffle=True,
            num_workers=train_cfg.get("num_workers", 4),
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=min(2, train_cfg.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )

    steps = train_cfg["steps"]
    log_freq = train_cfg.get("log_freq", 100)
    val_freq = train_cfg.get("val_freq", 2000)
    save_freq = train_cfg.get("save_freq", 10000)
    grad_clip = train_cfg.get("grad_clip_norm", 10.0)
    val_max_batches = args.val_max_batches

    dl_iter = cycle(train_loader)
    running_loss = 0.0
    log_count = 0

    pbar = tqdm(range(steps), desc=args.job_name)
    for step in pbar:
        batch = next(dl_iter)
        batch = preprocessor(batch)
        batch = squeeze_temporal_dims(batch, list(act_config.image_features.keys()))

        policy.train()
        optimizer.zero_grad()
        loss, output_dict = policy.forward(batch)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()

        running_loss += loss.item()
        log_count += 1

        if (step + 1) % log_freq == 0:
            avg_loss = running_loss / log_count
            metrics = {
                "train/loss": avg_loss,
                "train/l1_loss": output_dict.get("l1_loss", avg_loss),
                "train/lr": optimizer.param_groups[0]["lr"],
            }
            if "kld_loss" in output_dict:
                metrics["train/kld_loss"] = output_dict["kld_loss"]
            pbar.set_postfix(loss=f"{avg_loss:.4f}")
            if wandb_logger:
                wandb_logger.log(metrics, step=step + 1)
            running_loss = 0.0
            log_count = 0

        if (step + 1) % val_freq == 0:
            val_metrics = evaluate(policy, preprocessor, val_loader, device, max_batches=val_max_batches)
            val_log = {f"val/{k}": v for k, v in val_metrics.items()}
            logging.info("Step %d validation: %s", step + 1, val_log)
            if wandb_logger:
                wandb_logger.log(val_log, step=step + 1)

        if (step + 1) % save_freq == 0 or step + 1 == steps:
            ckpt_dir = get_step_checkpoint_dir(output_dir, steps, step + 1)
            save_checkpoint(
                checkpoint_dir=ckpt_dir,
                step=step + 1,
                cfg=pipe_cfg,
                policy=policy,
                optimizer=optimizer,
                scheduler=lr_scheduler,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
            )
            update_last_checkpoint(ckpt_dir)

    if wandb_logger:
        wandb_logger.finish()

    logging.info("训练完成，模型保存至 %s", output_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset-root", type=Path, required=True, help="LeRobot v3.0 数据集本地路径")
    parser.add_argument("--repo-id", type=str, default="local/calvin", help="数据集 repo_id (本地标识)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--job-name", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--scene-filter", type=str, default=None, help="从合并数据集中筛选 scene (如 B)")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--val-max-batches", type=int, default=None, help="验证时最多使用的 batch 数")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
