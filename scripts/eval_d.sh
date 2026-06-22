#!/usr/bin/env bash
# 阶段 3: Zero-shot 跨环境泛化测试 — 环境 D
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
DATA_ROOT="${DATA_ROOT:-data/v30/splitD}"
BASE_CKPT="${BASE_CKPT:-outputs/act_base_B/checkpoints/last/pretrained_model}"
JOINT_CKPT="${JOINT_CKPT:-outputs/act_joint_ABC/checkpoints/last/pretrained_model}"

MAX_BATCHES="${MAX_BATCHES:-500}"

$PYTHON scripts/eval_zero_shot.py \
  --dataset-root "$DATA_ROOT" \
  --repo-id local/splitD \
  --checkpoints "$BASE_CKPT" "$JOINT_CKPT" \
  --names "Base (B only)" "Joint (A+B+C)" \
  --output-dir outputs/eval_env_d \
  --max-batches "$MAX_BATCHES" \
  "$@"
