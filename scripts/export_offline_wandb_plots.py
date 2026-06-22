#!/usr/bin/env python3
"""从 WandB offline run 导出训练/验证曲线（无需 cloud sync）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore


def _metric_key(item) -> str | None:
    raw = item.nested_key if item.nested_key else item.key
    if isinstance(raw, (list, tuple)):
        return str(raw[0]) if raw else None
    if raw in (None, "", b""):
        return None
    text = str(raw)
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text.replace("'", '"'))
            if isinstance(parsed, list) and parsed:
                return str(parsed[0])
        except (json.JSONDecodeError, ValueError):
            pass
    return text


def _parse_value(raw):
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw


def load_offline_history(wandb_file: Path) -> pd.DataFrame:
    ds = datastore.DataStore()
    ds.open_for_scan(str(wandb_file))
    rows: list[dict] = []
    while not ds.in_last_block():
        data = ds.scan_data()
        if data is None:
            break
        record = pb.Record()
        record.ParseFromString(data)
        if not record.history or len(record.history.item) == 0:
            continue
        row: dict = {}
        for item in record.history.item:
            key = _metric_key(item)
            if not key or key == "_wandb":
                continue
            row[key] = _parse_value(item.value_json)
        if row:
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "_step" in df.columns:
        df = df.sort_values("_step")
    return df


def export_plots(history: pd.DataFrame, title: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if "train/loss" in history.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(history["_step"], history["train/loss"], label="Train Loss", alpha=0.85)
        if "train/l1_loss" in history.columns:
            ax.plot(history["_step"], history["train/l1_loss"], label="Train L1 Loss", alpha=0.65)
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training Loss — {title}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "train_loss.png", dpi=150)
        plt.close(fig)

    val_cols = [c for c in history.columns if c.startswith("val/")]
    if val_cols:
        fig, ax = plt.subplots(figsize=(10, 5))
        for col in val_cols:
            mask = history[col].notna()
            ax.plot(
                history.loc[mask, "_step"],
                history.loc[mask, col],
                label=col,
                marker="o",
                markersize=3,
            )
        ax.set_xlabel("Step")
        ax.set_ylabel("Metric")
        ax.set_title(f"Validation Metrics — {title}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "val_metrics.png", dpi=150)
        plt.close(fig)

    history.to_csv(output_dir / "history.csv", index=False)
    print(f"已导出: {output_dir}")


def find_wandb_file(run_dir: Path) -> Path:
    matches = list(run_dir.glob("run-*.wandb"))
    if not matches:
        raise FileNotFoundError(f"未找到 run-*.wandb: {run_dir}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="从 offline WandB run 导出曲线")
    parser.add_argument("offline_run_dir", type=Path, help="offline-run-xxxx 目录")
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    wandb_file = find_wandb_file(args.offline_run_dir)
    history = load_offline_history(wandb_file)
    if history.empty:
        raise RuntimeError(f"未解析到 history: {args.offline_run_dir}")
    title = args.title or args.offline_run_dir.name
    export_plots(history, title, args.output_dir)


if __name__ == "__main__":
    main()
