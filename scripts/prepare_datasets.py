#!/usr/bin/env python3
"""
下载、转换 (v2.1→v3.0) 并合并 CALVIN LeRobot 数据集。

数据集: https://huggingface.co/datasets/xiaoma26/calvin-lerobot
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
HF_REPO = "xiaoma26/calvin-lerobot"
SPLITS = ("splitA", "splitB", "splitC", "splitD")
PYTHON = sys.executable


def run(cmd: list[str], env: dict | None = None, **kwargs) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    subprocess.run(cmd, check=True, env=run_env, **kwargs)


def download_split(split: str, data_root: Path, max_episodes: int | None) -> Path:
    """从 HuggingFace 下载指定 split。"""
    split_dir = data_root / "raw" / split
    if max_episodes is not None:
        patterns = [f"{split}/meta/*"]
        for ep in range(max_episodes):
            chunk = ep // 1000
            patterns.append(f"{split}/data/chunk-{chunk:03d}/episode_{ep:06d}.parquet")
            patterns.append(f"{split}/videos/chunk-{chunk:03d}/image/episode_{ep:06d}.mp4")
            patterns.append(f"{split}/videos/chunk-{chunk:03d}/wrist_image/episode_{ep:06d}.mp4")
        allow_patterns = patterns
    else:
        allow_patterns = [f"{split}/**"]

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            snapshot_download(
                repo_id=HF_REPO,
                repo_type="dataset",
                allow_patterns=allow_patterns,
                local_dir=str(data_root / "raw"),
                max_workers=16,
            )
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            print(f"[重试 {attempt + 1}/5] 下载失败: {exc}")
            import time

            time.sleep(2 ** attempt)
    if last_err is not None:
        raise last_err

    src = data_root / "raw" / split
    if not (src / "meta" / "info.json").exists():
        raise FileNotFoundError(f"未找到 {split} 元数据，请检查网络或 HuggingFace 登录状态。")
    return src


def patch_info_for_subset(split_src: Path, max_episodes: int) -> None:
    """快速测试模式下更新 info.json 中的 episode 数量。"""
    info_path = split_src / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["total_episodes"] = max_episodes
    info["total_chunks"] = max(1, (max_episodes + info.get("chunks_size", 1000) - 1) // info.get("chunks_size", 1000))
    info["splits"] = {"train": f"0:{max_episodes}"}
    info_path.write_text(json.dumps(info, indent=2))


def patch_episodes_stats(meta_dir: Path) -> None:
    """为 v2.1 episodes_stats 补全 v3.0 转换所需的 count 字段。"""
    import jsonlines

    episodes_path = meta_dir / "episodes.jsonl"
    stats_path = meta_dir / "episodes_stats.jsonl"
    if not episodes_path.exists() or not stats_path.exists():
        return

    lengths = {
        row["episode_index"]: row["length"]
        for row in jsonlines.open(episodes_path, "r")
    }

    patched_rows = []
    changed = False
    for row in jsonlines.open(stats_path, "r"):
        ep_idx = row["episode_index"]
        length = lengths.get(ep_idx, 1)
        stats = row.get("stats", {})
        for feature_stats in stats.values():
            if "count" not in feature_stats:
                feature_stats["count"] = [length]
                changed = True
        patched_rows.append(row)

    if changed:
        print(f"补全 episodes_stats count 字段: {stats_path}")
        with jsonlines.open(stats_path, mode="w") as writer:
            writer.write_all(patched_rows)


def convert_v21_to_v30(split: str, raw_dir: Path, out_dir: Path) -> Path:
    """将 v2.1 格式转换为 LeRobot v3.0。"""
    src = raw_dir / split
    dst = out_dir / split
    if (dst / "meta" / "info.json").exists():
        info = json.loads((dst / "meta" / "info.json").read_text())
        if info.get("codebase_version") == "v3.0":
            print(f"[跳过] {split} 已是 v3.0 格式: {dst}")
            return dst

    if not dst.exists():
        import shutil

        print(f"复制 {src} -> {dst}")
        shutil.copytree(src, dst)
    elif (dst / "meta" / "info.json").exists():
        info = json.loads((dst / "meta" / "info.json").read_text())
        if info.get("codebase_version") == "v3.0":
            print(f"[跳过] {split} 已是 v3.0 格式: {dst}")
            return dst

    # 清理上次失败转换留下的临时目录
    import shutil

    for tmp in (out_dir / f"{split}_old", out_dir / f"{split}_v30"):
        if tmp.exists():
            print(f"清理临时目录: {tmp}")
            shutil.rmtree(tmp)

    patch_episodes_stats(dst / "meta")

    # convert 脚本会把 root/repo_id 拼成最终路径，因此 root=父目录, repo_id=split 名
    convert_env = os.environ.copy()
    convert_env.pop("HF_ENDPOINT", None)

    run(
        [
            PYTHON,
            "-m",
            "lerobot.datasets.v30.convert_dataset_v21_to_v30",
            f"--repo-id={split}",
            f"--root={out_dir}",
            "--push-to-hub=false",
        ],
        env=convert_env,
    )

    # 转换完成后清理，避免磁盘翻倍占用
    import shutil

    old_dir = out_dir / f"{split}_old"
    v30_tmp = out_dir / f"{split}_v30"
    for p in (old_dir, v30_tmp, src):
        if p.exists():
            print(f"清理: {p}")
            shutil.rmtree(p)

    return dst


def merge_splits(v30_dir: Path) -> Path:
    """合并 splitA + splitB + splitC 为 splitABC。"""
    merged_dir = v30_dir / "splitABC"
    info_path = merged_dir / "meta" / "info.json"
    if info_path.exists():
        import json

        info = json.loads(info_path.read_text())
        if info.get("total_episodes", 0) > 0:
            print(f"[跳过] 合并数据集已存在: {merged_dir} ({info['total_episodes']} episodes)")
            return merged_dir
        print(f"[清理] 删除不完整的 merge 目录: {merged_dir}")
        shutil.rmtree(merged_dir)

    from lerobot.datasets.aggregate import aggregate_datasets

    splits = ["splitA", "splitB", "splitC"]
    print(f"合并 {splits} -> splitABC")
    aggregate_datasets(
        repo_ids=splits,
        aggr_repo_id="splitABC",
        roots=[str(v30_dir / s) for s in splits],
        aggr_root=merged_dir,
    )
    return merged_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="准备 CALVIN LeRobot 数据集")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(SPLITS),
        help="要下载/转换的 split 名称",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="每个 split 最多使用的 episode 数 (快速测试用)",
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-merge", action="store_true")
    args = parser.parse_args()

    raw_dir = args.data_root / "raw"
    v30_dir = args.data_root / "v30"
    v30_dir.mkdir(parents=True, exist_ok=True)

    converted: list[Path] = []
    for split in args.splits:
        v30_dst = v30_dir / split
        if (v30_dst / "meta" / "info.json").exists():
            info = json.loads((v30_dst / "meta" / "info.json").read_text())
            if info.get("codebase_version") == "v3.0":
                print(f"[跳过] {split} 已是 v3.0")
                converted.append(v30_dst)
                continue

        if not args.skip_download:
            src = download_split(split, args.data_root, args.max_episodes)
            if args.max_episodes is not None:
                patch_info_for_subset(src, args.max_episodes)
        else:
            src = raw_dir / split
            if not src.exists():
                raise FileNotFoundError(f"本地缺少 {src}，请先下载或去掉 --skip-download")

        converted.append(convert_v21_to_v30(split, raw_dir, v30_dir))

    if not args.skip_merge and all(s in args.splits for s in ("splitA", "splitB", "splitC")):
        merge_splits(v30_dir)

    print("\n=== 数据集准备完成 ===")
    print(f"数据目录: {v30_dir}")
    for p in sorted(v30_dir.iterdir()):
        info_path = p / "meta" / "info.json"
        if info_path.exists():
            info = json.loads(info_path.read_text())
            print(f"  {p.name}: {info.get('total_episodes', '?')} episodes, scene={info.get('scene', 'merged')}")


if __name__ == "__main__":
    main()
