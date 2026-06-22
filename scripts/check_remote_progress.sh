#!/usr/bin/env bash
# 从本地 SSH 查看服务器实验进度（可选手动触发一次监控）
set -euo pipefail

SERVER="${SERVER:-root@47.99.81.62}"
REMOTE_DIR="${REMOTE_DIR:-~/hw3-2}"
RUN_CHECK="${RUN_CHECK:-0}"

if [[ "${1:-}" == "--check" ]]; then
  RUN_CHECK=1
fi

ssh_cmd() {
  if [[ -n "${SSHPASS:-}" ]]; then
    sshpass -e ssh -o StrictHostKeyChecking=no "$SERVER" "$@"
  else
    ssh -o StrictHostKeyChecking=no "$SERVER" "$@"
  fi
}

if [[ "$RUN_CHECK" == "1" ]]; then
  echo ">>> 触发一次监控检查..."
  ssh_cmd "cd $REMOTE_DIR && bash scripts/monitor_experiment.sh"
  echo ""
fi

echo ">>> 最新状态摘要 ($REMOTE_DIR/experiment_status.txt):"
echo "---"
ssh_cmd "cat $REMOTE_DIR/experiment_status.txt 2>/dev/null" || echo "(尚无状态文件，请先运行 setup_remote_monitor.sh)"
echo "---"
echo ""
echo ">>> 最近一次监控记录:"
ssh_cmd "tail -30 $REMOTE_DIR/experiment_monitor.log 2>/dev/null" || echo "(尚无监控日志)"
echo ""
echo "提示: bash scripts/check_remote_progress.sh --check  立即检查并更新"
