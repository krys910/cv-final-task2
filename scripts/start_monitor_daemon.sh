#!/usr/bin/env bash
# 在服务器上启动监控守护进程 — 每 30 分钟检查一次
set -euo pipefail

INTERVAL_MINUTES="${INTERVAL_MINUTES:-30}"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="${PID_FILE:-$PROJECT_ROOT/experiment_monitor.pid}"
DAEMON_LOG="${DAEMON_LOG:-$HOME/experiment_monitor_daemon.log}"

cd "$PROJECT_ROOT"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "监控已在运行 (PID $(cat "$PID_FILE"))"
  echo "查看: tail -f $PROJECT_ROOT/experiment_monitor.log"
  exit 0
fi

nohup bash -c "
  echo \"[\$(date)] monitor daemon started, interval=${INTERVAL_MINUTES}m\" >> \"$DAEMON_LOG\"
  while true; do
    bash \"$PROJECT_ROOT/scripts/monitor_experiment.sh\" >> \"$DAEMON_LOG\" 2>&1 || true
    sleep $((INTERVAL_MINUTES * 60))
  done
" >> "$DAEMON_LOG" 2>&1 &

echo $! > "$PID_FILE"
echo "监控守护进程已启动 (PID $(cat "$PID_FILE"))"
echo "  检查间隔: ${INTERVAL_MINUTES} 分钟"
echo "  状态摘要: $PROJECT_ROOT/experiment_status.txt"
echo "  详细日志: $PROJECT_ROOT/experiment_monitor.log"
echo "  守护日志: $DAEMON_LOG"
echo ""
echo "停止: kill \$(cat $PID_FILE)"
