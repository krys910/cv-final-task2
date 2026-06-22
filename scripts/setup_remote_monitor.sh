#!/usr/bin/env bash
# 部署监控脚本到云服务器并启用 cron（每 30 分钟）
set -euo pipefail

SERVER="${SERVER:-root@47.99.81.62}"
REMOTE_DIR="${REMOTE_DIR:-~/hw3-2}"
INTERVAL_CRON="${INTERVAL_CRON:-30}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -z "${SSHPASS:-}" ]] && ! ssh -o BatchMode=yes -o ConnectTimeout=5 "$SERVER" true 2>/dev/null; then
  echo "需要 SSH 访问。可设置 SSHPASS 或使用 ssh key。"
  echo "  export SSHPASS='your_password'"
  echo "  bash scripts/setup_remote_monitor.sh"
  exit 1
fi

ssh_cmd() {
  if [[ -n "${SSHPASS:-}" ]]; then
    sshpass -e ssh -o StrictHostKeyChecking=no "$SERVER" "$@"
  else
    ssh -o StrictHostKeyChecking=no "$SERVER" "$@"
  fi
}

scp_cmd() {
  if [[ -n "${SSHPASS:-}" ]]; then
    sshpass -e scp -o StrictHostKeyChecking=no "$@"
  else
    scp -o StrictHostKeyChecking=no "$@"
  fi
}

echo ">>> 上传监控脚本..."
scp_cmd \
  "$SCRIPT_DIR/monitor_experiment.sh" \
  "$SCRIPT_DIR/start_monitor_daemon.sh" \
  "$SERVER:$REMOTE_DIR/scripts/"

ssh_cmd "chmod +x $REMOTE_DIR/scripts/monitor_experiment.sh $REMOTE_DIR/scripts/start_monitor_daemon.sh"

echo ">>> 安装 cron（每 ${INTERVAL_CRON} 分钟）..."
CRON_LINE="*/${INTERVAL_CRON} * * * * cd $REMOTE_DIR && bash scripts/monitor_experiment.sh >> $REMOTE_DIR/experiment_monitor_cron.log 2>&1"
ssh_cmd "(
  crontab -l 2>/dev/null | grep -v 'monitor_experiment.sh' || true
  echo '$CRON_LINE'
) | crontab -"

echo ">>> 立即执行一次检查..."
ssh_cmd "cd $REMOTE_DIR && bash scripts/monitor_experiment.sh | tail -25"

echo ""
echo "=== 部署完成 ==="
echo "服务器 cron: 每 ${INTERVAL_CRON} 分钟自动检查"
echo ""
echo "本地快速查看:"
echo "  bash scripts/check_remote_progress.sh"
