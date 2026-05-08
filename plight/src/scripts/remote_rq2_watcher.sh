#!/usr/bin/env bash
# Waits for Stage-2 jn3/hz3 seed 0 ckpts, then launches NewYork RQ2 run on remote.
set -euo pipefail
REMOTE_HOST="${REMOTE_HOST:-autodl-v100}"

read -r -d '' REMOTE_SCRIPT <<'REMOTE_EOF' || true
set -euo pipefail
cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight
PY=/root/autodl-tmp/venv/bin/python
mkdir -p par_logs

JN3=logs_stage2/prlight_jn3_seed0/model.pt
HZ3=logs_stage2/prlight_hz3_seed0/model.pt

wait_eps () {
  local dir="$1"; local need="$2"
  local f="$dir/metrics.csv"
  [ -f "$f" ] || return 1
  local n=$(( $(wc -l < "$f") - 1 )); [ "$n" -lt 0 ] && n=0
  [ "$n" -ge "$need" ]
}

(
  while :; do
    if wait_eps logs_stage2/prlight_jn3_seed0 30 && wait_eps logs_stage2/prlight_hz3_seed0 30; then
      break
    fi
    sleep 120
  done
  if [ -f par_logs/rq2_newyork_s0.pid ]; then
    echo "[watcher] rq2 already launched"
    exit 0
  fi
  nohup $PY -m src.scripts.run_prlight --dataset newyork --seed 0 \
      --log_root logs_stage2 --config configs/wm_stage2.yaml \
      --source_ckpts \
          logs/pretrained/plight_jn1_seed0.pt \
          logs/pretrained/plight_jn2_seed0.pt \
          logs/pretrained/plight_hz1_seed0.pt \
          logs/pretrained/plight_hz2_seed0.pt \
          logs/pretrained/plight_hz4_seed0.pt \
          logs_stage2/prlight_jn3_seed0/model.pt \
          logs_stage2/prlight_hz3_seed0/model.pt \
      >par_logs/rq2_newyork_s0.out 2>&1 &
  echo $! > par_logs/rq2_newyork_s0.pid
  echo "[watcher] launched rq2 newyork seed 0 pid=$(cat par_logs/rq2_newyork_s0.pid)"
) &
disown || true
echo "[watcher] daemon spawned"
REMOTE_EOF

ssh "$REMOTE_HOST" bash -s <<<"$REMOTE_SCRIPT"
