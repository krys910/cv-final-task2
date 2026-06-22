#!/usr/bin/env bash
# 阶段 2: 多环境联合训练 — 环境 A+B+C
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
DATA_ROOT="${DATA_ROOT:-data/v30/splitABC}"
OUTPUT="${OUTPUT:-outputs/act_joint_ABC}"

$PYTHON scripts/train_act_calvin.py \
  --dataset-root "$DATA_ROOT" \
  --repo-id local/splitABC \
  --output-dir "$OUTPUT" \
  --job-name act_joint_ABC \
  "$@"
