#!/usr/bin/env bash
# 从云服务器同步实验产出到本地 Mac（含 WandB offline 日志）
set -euo pipefail

SERVER="${SERVER:-root@47.99.81.62}"
REMOTE_DIR="${REMOTE_DIR:-~/hw3-2}"
LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

SSH_OPTS=(-o StrictHostKeyChecking=no)
RSYNC_SSH="ssh ${SSH_OPTS[*]}"

if [[ -n "${SSHPASS:-}" ]]; then
  RSYNC_SSH="sshpass -e ssh ${SSH_OPTS[*]}"
fi

echo ">>> 同步 outputs/（模型 checkpoint + WandB offline + 评估结果）..."
echo "    远程: ${SERVER}:${REMOTE_DIR}/outputs/"
echo "    本地: ${LOCAL_DIR}/outputs/"
echo "    体积约 6GB，请耐心等待..."

mkdir -p "${LOCAL_DIR}/outputs"

rsync -avz --progress -e "${RSYNC_SSH}" \
  "${SERVER}:${REMOTE_DIR}/outputs/" \
  "${LOCAL_DIR}/outputs/"

echo ""
echo ">>> 同步训练日志..."
rsync -avz -e "${RSYNC_SSH}" \
  "${SERVER}:${REMOTE_DIR}/../merge_train.log" \
  "${LOCAL_DIR}/merge_train.log" 2>/dev/null || \
rsync -avz -e "${RSYNC_SSH}" \
  "${SERVER}:~/merge_train.log" \
  "${LOCAL_DIR}/merge_train.log" || true

echo ""
echo ">>> 导出 WandB 曲线图（offline，无需 login）..."
if SSHPASS='x3A2wzMXw4sDi6s' sshpass -e ssh "${SSH_OPTS[@]}" "${SERVER}" \
  "cd ${REMOTE_DIR} && source .venv/bin/activate && \
   python3 scripts/export_offline_wandb_plots.py outputs/act_base_B/wandb/offline-run-* --title act_base_B --output-dir outputs/wandb_plots/act_base_B && \
   python3 scripts/export_offline_wandb_plots.py outputs/act_joint_ABC/wandb/offline-run-* --title act_joint_ABC --output-dir outputs/wandb_plots/act_joint_ABC" 2>/dev/null; then
  rsync -avz -e "${RSYNC_SSH}" \
    "${SERVER}:${REMOTE_DIR}/outputs/wandb_plots/" \
    "${LOCAL_DIR}/outputs/wandb_plots/"
else
  echo "    (服务器导出失败，请手动运行 export_offline_wandb_plots.py)"
fi

echo ""
echo "=== 同步完成 ==="
echo "  模型:     outputs/act_base_B, outputs/act_joint_ABC"
echo "  评估:     outputs/eval_env_d/zero_shot_results.json"
echo "  WandB:    outputs/*/wandb/offline-run-*"
echo "  曲线图:   outputs/wandb_plots/act_base_B/, act_joint_ABC/"
