#!/usr/bin/env bash
# 一键运行完整实验流程
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
QUICK="${QUICK:-}"

echo "========== 1/4 准备数据集 =========="
PREP_ARGS=()
if [[ -n "$QUICK" ]]; then
  PREP_ARGS+=(--max-episodes 20)
  echo "[快速模式] 每个 split 仅使用 20 个 episode"
fi
$PYTHON scripts/prepare_datasets.py "${PREP_ARGS[@]}"

echo "========== 2/4 基础策略训练 (环境 B) =========="
TRAIN_ARGS=()
if [[ -n "$QUICK" ]]; then
  TRAIN_ARGS+=(--val-max-batches 5)
fi
bash scripts/train_base_b.sh "${TRAIN_ARGS[@]}"

echo "========== 3/4 联合训练 (环境 A+B+C) =========="
bash scripts/train_joint_abc.sh "${TRAIN_ARGS[@]}"

echo "========== 4/4 Zero-shot 评估 (环境 D) =========="
EVAL_ARGS=()
if [[ -n "$QUICK" ]]; then
  EVAL_ARGS+=(--max-batches 10)
fi
bash scripts/eval_d.sh "${EVAL_ARGS[@]}"

echo "========== 实验完成 =========="
echo "训练输出: outputs/act_base_B, outputs/act_joint_ABC"
echo "评估结果: outputs/eval_env_d/zero_shot_results.json"
echo "对比图:   outputs/eval_env_d/zero_shot_comparison.png"
echo ""
echo "WandB 图表导出示例:"
echo "  python scripts/export_wandb_plots.py <entity>/calvin-act-cross-env/runs/<run_id>"
