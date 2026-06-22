#!/usr/bin/env python3
"""从 WandB 导出训练曲线图，用于实验报告。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import wandb


def export_run_plots(run_path: str, output_dir: Path) -> None:
    api = wandb.Api()
    run = api.run(run_path)
    history = run.history()

    output_dir.mkdir(parents=True, exist_ok=True)

    # 训练 Loss 曲线
    if "train/loss" in history.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(history["_step"], history["train/loss"], label="Train Loss", alpha=0.8)
        if "train/l1_loss" in history.columns:
            ax.plot(history["_step"], history["train/l1_loss"], label="Train L1 Loss", alpha=0.6)
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training Loss — {run.name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "train_loss.png", dpi=150)
        plt.close(fig)

    # 验证集指标曲线
    val_cols = [c for c in history.columns if c.startswith("val/")]
    if val_cols:
        fig, ax = plt.subplots(figsize=(10, 5))
        for col in val_cols:
            mask = history[col].notna()
            ax.plot(history.loc[mask, "_step"], history.loc[mask, col], label=col, marker="o", markersize=3)
        ax.set_xlabel("Step")
        ax.set_ylabel("Metric")
        ax.set_title(f"Validation Metrics — {run.name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "val_metrics.png", dpi=150)
        plt.close(fig)

    print(f"图表已导出至 {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 WandB 训练曲线")
    parser.add_argument("run_path", help="WandB run 路径，如 entity/project/runs/xxxxx")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wandb_plots"))
    args = parser.parse_args()
    export_run_plots(args.run_path, args.output_dir)


if __name__ == "__main__":
    main()
