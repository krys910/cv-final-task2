#!/usr/bin/env bash
# 阶段 1: 基础策略训练 — 仅环境 B
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
DATA_ROOT="${DATA_ROOT:-data/v30/splitABC}"
OUTPUT="${OUTPUT:-outputs/act_base_B}"

$PYTHON scripts/train_act_calvin.py \
  --dataset-root "$DATA_ROOT" \
  --repo-id local/splitABC \
  --scene-filter B \
  --output-dir "$OUTPUT" \
  --job-name act_base_B \
  "$@"
