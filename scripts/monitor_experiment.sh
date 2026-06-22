#!/usr/bin/env bash
# 实验进度监控 — 单次检查，建议 cron 每 30 分钟执行一次
#
# 用法:
#   bash scripts/monitor_experiment.sh          # 在服务器上运行
#   bash scripts/monitor_experiment.sh --once   # 同上（显式单次）
#
# 输出:
#   experiment_monitor.log  — 历史检查记录（追加）
#   experiment_status.txt   — 最新状态摘要（覆盖）

set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PROJECT_ROOT"

MONITOR_LOG="${MONITOR_LOG:-$PROJECT_ROOT/experiment_monitor.log}"
STATUS_FILE="${STATUS_FILE:-$PROJECT_ROOT/experiment_status.txt}"
TRAIN_LOG="${TRAIN_LOG:-$HOME/merge_train.log}"

# 日志超过 STALL_MINUTES 未更新且 GPU 为 0 时判定为可能卡住
STALL_MINUTES="${STALL_MINUTES:-45}"
# 首次加载大数据集允许的最长静默时间
LOADING_GRACE_MINUTES="${LOADING_GRACE_MINUTES:-30}"

timestamp() { date '+%Y-%m-%d %H:%M:%S %Z'; }

section() {
  echo ""
  echo "========== $1 =========="
}

get_gpu_util() {
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "N/A"
}

get_train_pids() {
  pgrep -af "train_act_calvin|train_only\.sh|train_base_b|train_joint_abc|eval_zero_shot" 2>/dev/null || true
}

latest_checkpoint_step() {
  local out_dir="$1"
  local ckpt_root="$out_dir/checkpoints"
  [[ -d "$ckpt_root" ]] || return 0
  find "$ckpt_root" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null \
    | grep -E '^[0-9]+$' | sort -n | tail -1
}

last_log_mtime_minutes_ago() {
  [[ -f "$TRAIN_LOG" ]] || { echo "9999"; return; }
  local now mtime diff
  now=$(date +%s)
  mtime=$(stat -c %Y "$TRAIN_LOG" 2>/dev/null || stat -f %m "$TRAIN_LOG" 2>/dev/null || echo "$now")
  diff=$(( (now - mtime) / 60 ))
  echo "$diff"
}

detect_phase() {
  if grep -q "全部完成" "$TRAIN_LOG" 2>/dev/null; then
    echo "COMPLETE"
    return
  fi
  if pgrep -f "eval_zero_shot" >/dev/null 2>&1; then
    echo "EVAL_D"
    return
  fi
  if pgrep -f "train_joint_abc|act_joint" >/dev/null 2>&1; then
    echo "JOINT_ABC"
    return
  fi
  if pgrep -f "train_base_b|act_base_B" >/dev/null 2>&1; then
    echo "BASE_B"
    return
  fi
  if pgrep -f "prepare_datasets|aggregate" >/dev/null 2>&1; then
    echo "DATA_PREP"
    return
  fi
  echo "IDLE"
}

detect_status() {
  local phase gpu_util log_idle train_running last_error

  phase=$(detect_phase)
  gpu_util=$(get_gpu_util | cut -d',' -f1 | tr -d ' %')
  log_idle=$(last_log_mtime_minutes_ago)
  train_running=false
  pgrep -f "train_act_calvin" >/dev/null 2>&1 && train_running=true

  last_error=""
  if [[ -f "$TRAIN_LOG" ]]; then
    last_error=$(grep -E "Traceback|ValueError|AttributeError|KeyError|OSError|CalledProcessError" "$TRAIN_LOG" 2>/dev/null | tail -1 || true)
  fi

  if [[ "$phase" == "COMPLETE" ]]; then
    echo "DONE|实验已全部完成"
    return
  fi

  if [[ "$train_running" == "true" ]]; then
    if [[ "$gpu_util" =~ ^[0-9]+$ ]] && [[ "$gpu_util" -gt 5 ]]; then
      echo "TRAINING|GPU ${gpu_util}%，训练进行中（阶段: $phase）"
      return
    fi
    if [[ "$log_idle" -lt "$LOADING_GRACE_MINUTES" ]]; then
      echo "LOADING|进程运行中，可能在加载数据集（阶段: $phase，日志 ${log_idle} 分钟前更新）"
      return
    fi
    if [[ "$log_idle" -ge "$STALL_MINUTES" ]]; then
      echo "STALLED|可能卡住：进程仍在但日志 ${log_idle} 分钟未更新，GPU ${gpu_util}%（阶段: $phase）"
      return
    fi
    echo "RUNNING|进程运行中（阶段: $phase，日志 ${log_idle} 分钟前更新，GPU ${gpu_util}%）"
    return
  fi

  # 无 train_act 进程
  if [[ -n "$last_error" ]] && [[ "$log_idle" -lt 120 ]]; then
    echo "FAILED|训练已停止，最近错误: ${last_error}"
    return
  fi

  if pgrep -f "train_only\.sh" >/dev/null 2>&1; then
    echo "PIPELINE|流水线脚本运行中，等待子进程（阶段: $phase）"
    return
  fi

  echo "IDLE|无训练进程（阶段: $phase）"
}

run_check() {
  local status_line status_code status_msg
  status_line=$(detect_status)
  status_code="${status_line%%|*}"
  status_msg="${status_line#*|}"

  {
    section "$(timestamp) 实验进度检查"
    echo "状态: [$status_code] $status_msg"
    echo ""
    echo "--- 磁盘 ---"
    df -h / | tail -1
    echo ""
    echo "--- GPU ---"
    echo "utilization,memory_used,memory_total"
    get_gpu_util
    echo ""
    echo "--- 进程 ---"
    procs=$(get_train_pids)
    if [[ -n "$procs" ]]; then
      echo "$procs"
    else
      echo "(无相关进程)"
    fi
    echo ""
    echo "--- 输出目录 ---"
    for d in outputs/act_base_B outputs/act_joint_ABC outputs/eval_env_d; do
      if [[ -d "$d" ]]; then
        step=$(latest_checkpoint_step "$d")
        size=$(du -sh "$d" 2>/dev/null | cut -f1)
        if [[ -n "$step" ]]; then
          echo "  $d: ${size}, latest_ckpt_step=${step}"
        else
          echo "  $d: ${size}, (无 checkpoint)"
        fi
      fi
    done
    [[ -d outputs ]] || echo "  (无 outputs/)"
    echo ""
    echo "--- 训练日志 (${TRAIN_LOG}) ---"
    echo "  最后修改: $(last_log_mtime_minutes_ago) 分钟前"
    if [[ -f "$TRAIN_LOG" ]]; then
      echo "  最近 INFO/阶段标记:"
      grep -E "^(==========|.* INFO )" "$TRAIN_LOG" 2>/dev/null | tail -5 | sed 's/^/    /' || true
      echo "  最近错误（如有）:"
      grep -E "Traceback|Error|Exception" "$TRAIN_LOG" 2>/dev/null | tail -3 | sed 's/^/    /' || echo "    (无)"
    else
      echo "  (日志文件不存在)"
    fi

    if [[ "$status_code" == "STALLED" || "$status_code" == "FAILED" ]]; then
      echo ""
      echo "--- 建议排查 ---"
      echo "  tail -80 $TRAIN_LOG"
      echo "  nvidia-smi"
      echo "  ps aux | grep train_act"
    fi
  } | tee -a "$MONITOR_LOG"

  {
    echo "last_check: $(timestamp)"
    echo "status: $status_code"
    echo "message: $status_msg"
    echo "phase: $(detect_phase)"
    echo "gpu: $(get_gpu_util)"
    echo "log_idle_minutes: $(last_log_mtime_minutes_ago)"
    echo "disk: $(df -h / | tail -1 | awk '{print $3"/"$2" used="$5}')"
  } > "$STATUS_FILE"

  echo ""
  echo "[monitor] 状态已写入 $STATUS_FILE"
}

run_check
