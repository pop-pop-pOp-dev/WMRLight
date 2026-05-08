#!/usr/bin/env bash
# Continuously mirror remote logs locally, regenerate plots/tables, and append a
# compact progress snapshot to plight/logs/watch.log every INTERVAL seconds.
# Run in background:
#   nohup bash plight/src/scripts/watch_remote.sh >/dev/null 2>&1 & disown
# Then tail -f plight/logs/watch.log

set -u

INTERVAL="${INTERVAL:-60}"
REMOTE_HOST="${REMOTE_HOST:-autodl-v100}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLIGHT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PLIGHT_DIR"

LOG_FILE="$PLIGHT_DIR/logs/watch.log"
PID_FILE="$PLIGHT_DIR/logs/watch.pid"
mkdir -p "$PLIGHT_DIR/logs" "$PLIGHT_DIR/results"

echo $$ > "$PID_FILE"
log () { printf "[%(%F %T)T] %s\n" -1 "$*" >>"$LOG_FILE"; }

pull_once () {
  local t0=$SECONDS
  bash "$PLIGHT_DIR/src/scripts/remote_pull_logs.sh" >/tmp/watch_pull.out 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    log "pull FAILED rc=$rc :: $(tail -n 1 /tmp/watch_pull.out)"
    return 1
  fi
  log "pull ok in $((SECONDS-t0))s"
}

plot_once () {
  python3 -m src.scripts.collect_metrics \
    --log_roots logs,logs_stage2,logs_ablation \
    --result_root results >/tmp/watch_plot.out 2>&1 || {
      log "plot FAILED :: $(tail -n 1 /tmp/watch_plot.out)"
      return 1
    }
}

snapshot_runs () {
  local header=$1
  printf "\n===== %s =====\n" "$header" >>"$LOG_FILE"

  # per-run episode counts (local mirror)
  for root in logs logs_stage2 logs_ablation; do
    for d in "$PLIGHT_DIR/$root"/*/; do
      [ -d "$d" ] || continue
      local f="$d/metrics.csv"
      [ -f "$f" ] || continue
      local n
      n=$(( $(wc -l <"$f") - 1 ))
      [ "$n" -lt 0 ] && n=0
      local last
      last=$(tail -n 1 "$f" 2>/dev/null | awk -F, '{printf "ep=%s mtt=%.2f", $1, $2}')
      local rel="${d#$PLIGHT_DIR/}"
      printf "  %-60s %3d/30  %s\n" "${rel%/}" "$n" "$last" >>"$LOG_FILE"
    done
  done

  # Explicit focus line for NewYork stage-2 run.
  local ny_dir="$PLIGHT_DIR/logs_stage2/prlight_newyork_seed0"
  local ny_csv="$ny_dir/metrics.csv"
  local ny_n=0
  local ny_last="ep=- mtt=-"
  if [ -f "$ny_csv" ]; then
    ny_n=$(( $(wc -l <"$ny_csv") - 1 ))
    [ "$ny_n" -lt 0 ] && ny_n=0
    if [ "$ny_n" -gt 0 ]; then
      ny_last=$(tail -n 1 "$ny_csv" 2>/dev/null | awk -F, '{printf "ep=%s mtt=%.2f", $1, $2}')
    fi
  fi
  printf "  [NY-Focus] %-47s %3d/30  %s\n" "logs_stage2/prlight_newyork_seed0" "$ny_n" "$ny_last" >>"$LOG_FILE"

  # paper comparison table (if exists)
  if [ -f "$PLIGHT_DIR/results/paper_vs_current.csv" ]; then
    echo "  --- paper_vs_current.csv ---" >>"$LOG_FILE"
    awk 'NR==1 || NR>1' "$PLIGHT_DIR/results/paper_vs_current.csv" | \
      awk -F, '{printf "  %-10s paper_mtt=%-8s cur_mtt=%-10s delta=%s\n", $1, $2, $6, $9}' \
      >>"$LOG_FILE"
  fi

  # remote process count + GPU util (single ssh)
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$REMOTE_HOST" '
    n=$(ps -ef | grep -c "[s]rc.scripts.run_prlight")
    gpu=$(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader | tr -d "\n")
    load=$(uptime | sed -E "s/.*load average: //")
    echo "remote_runs=$n gpu=[$gpu] load=$load"
  ' >>"$LOG_FILE" 2>/dev/null || echo "  ssh probe failed" >>"$LOG_FILE"
}

log "watcher started (pid=$$, interval=${INTERVAL}s, remote=$REMOTE_HOST)"
while :; do
  pull_once && plot_once
  snapshot_runs "snapshot @ $(date '+%F %T')"
  sleep "$INTERVAL"
done
