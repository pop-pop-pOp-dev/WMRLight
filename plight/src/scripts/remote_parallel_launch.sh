#!/usr/bin/env bash
# Fires all remaining independent runs in parallel on the remote V100S.
# Safe to re-run: it detects already-completed (metrics.csv with >=30 rows) runs and skips them.
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-autodl-v100}"

read -r -d '' REMOTE_SCRIPT <<'REMOTE_EOF' || true
set -euo pipefail
cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight
PY=/root/autodl-tmp/venv/bin/python

mkdir -p logs logs_stage2 logs_ablation par_logs

done_episodes () {
  local f="$1/metrics.csv"
  [ -f "$f" ] || { echo 0; return; }
  local n
  n=$(( $(wc -l < "$f") - 1 ))
  [ "$n" -lt 0 ] && n=0
  echo "$n"
}

launch () {
  local tag="$1"; shift
  local log_dir="$1"; shift
  local eps
  eps=$(done_episodes "$log_dir")
  if [ "$eps" -ge 30 ]; then
    echo "[skip] $tag already has $eps episodes"
    return
  fi
  if pgrep -f "run_prlight.*$tag" >/dev/null 2>&1; then
    echo "[skip] $tag already running"
    return
  fi
  echo "[launch] $tag"
  nohup "$@" >par_logs/$tag.out 2>&1 &
  disown || true
}

# --- Stage-2 (wm_stage2.yaml, mve=1) across seeds and datasets ---
launch stage2_jn3_s0 logs_stage2/prlight_jn3_seed0 \
  $PY -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_stage2 --config configs/wm_stage2.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch stage2_hz3_s0 logs_stage2/prlight_hz3_seed0 \
  $PY -m src.scripts.run_prlight --dataset hz3 --seed 0 --log_root logs_stage2 --config configs/wm_stage2.yaml \
    --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt

launch stage2_jn3_s1 logs_stage2/prlight_jn3_seed1 \
  $PY -m src.scripts.run_prlight --dataset jn3 --seed 1 --log_root logs_stage2 --config configs/wm_stage2.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch stage2_hz3_s1 logs_stage2/prlight_hz3_seed1 \
  $PY -m src.scripts.run_prlight --dataset hz3 --seed 1 --log_root logs_stage2 --config configs/wm_stage2.yaml \
    --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt

# --- Ablations on jn3 seed 0 with dedicated configs (independent logs, parallel-safe) ---
launch abl_full          logs_ablation/prlight_jn3_seed0_ablation_full \
  $PY -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --run_name prlight_jn3_seed0_ablation_full \
    --config configs/ablation_full.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch abl_no_latentcons logs_ablation/prlight_jn3_seed0_ablation_no_latentcons \
  $PY -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --run_name prlight_jn3_seed0_ablation_no_latentcons \
    --config configs/ablation_no_latentcons.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch abl_no_multistep  logs_ablation/prlight_jn3_seed0_ablation_no_multistep \
  $PY -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --run_name prlight_jn3_seed0_ablation_no_multistep \
    --config configs/ablation_no_multistep.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch abl_mve1          logs_ablation/prlight_jn3_seed0_ablation_mve1 \
  $PY -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --run_name prlight_jn3_seed0_ablation_mve1 \
    --config configs/ablation_mve1.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

echo "[done] parallel batch dispatched"
REMOTE_EOF

ssh "$REMOTE_HOST" bash -s <<<"$REMOTE_SCRIPT"
