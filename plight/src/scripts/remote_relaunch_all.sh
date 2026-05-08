#!/usr/bin/env bash
# 1) Kill any stuck NewYork / stage-1 / queue daemons
# 2) Relaunch NewYork (paper-faithful fast: action_interval=10, threads=16,
#    no OMP clamp, train_every=2) using available pretrained sources only
# 3) Relaunch Stage-2 (4 runs: jn3/hz3 x seed0/1) to rebuild lost data
# 4) Relaunch Ablation (4 runs: jn3 seed0 variants)
# All launched as nohup background processes with explicit par_logs/*.out
set -euo pipefail
REMOTE_HOST="${REMOTE_HOST:-autodl-v100}"

read -r -d '' REMOTE_SCRIPT <<'REMOTE_EOF' || true
set -euo pipefail
cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight
PY=/root/autodl-tmp/venv/bin/python

mkdir -p par_logs logs_stage2 logs_ablation

# --- kill anything that could interfere (stage1 wrapper, old newyork, queue daemon) ---
for pat in \
    "bash /root/autodl-tmp/mbrl/plight/run_stage1.sh" \
    "bash /root/autodl-tmp/mbrl/plight/run_queue_after_stage1.sh" \
    "remote_rq2_watcher" \
    "run_prlight --dataset newyork --seed 0"; do
  pids=$(pgrep -f "$pat" || true)
  if [ -n "$pids" ]; then
    echo "[kill] pat=$pat pids=$pids"
    kill $pids 2>/dev/null || true
  fi
done

sleep 3

# --- clean any empty newyork artifact so fresh run starts from zero ---
if [ -d logs_stage2/prlight_newyork_seed0 ]; then
  if ! [ -s logs_stage2/prlight_newyork_seed0/metrics.csv ]; then
    rm -rf logs_stage2/prlight_newyork_seed0
  fi
fi

# --- healthy environment: DO NOT clamp OMP/MKL to 1 (that kills CityFlow parallelism) ---
export CUDA_VISIBLE_DEVICES=0
unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS

launch () {
  local tag="$1"; shift
  echo "[launch] $tag -> par_logs/$tag.out"
  nohup "$@" >"par_logs/$tag.out" 2>&1 &
  echo $! > "par_logs/$tag.pid"
  disown || true
}

# === NewYork fast (paper-faithful) ===
launch newyork_fast $PY -m src.scripts.run_prlight \
  --dataset newyork --seed 0 \
  --log_root logs_stage2 \
  --config configs/wm_stage2_newyork_fast.yaml \
  --source_ckpts \
      logs/pretrained/plight_jn1_seed0.pt \
      logs/pretrained/plight_jn2_seed0.pt \
      logs/pretrained/plight_hz1_seed0.pt \
      logs/pretrained/plight_hz2_seed0.pt \
      logs/pretrained/plight_hz4_seed0.pt

# === Stage-2 rebuild (4 runs) ===
launch stage2_jn3_s0 $PY -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --log_root logs_stage2 --config configs/wm_stage2.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch stage2_jn3_s1 $PY -m src.scripts.run_prlight \
  --dataset jn3 --seed 1 --log_root logs_stage2 --config configs/wm_stage2.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch stage2_hz3_s0 $PY -m src.scripts.run_prlight \
  --dataset hz3 --seed 0 --log_root logs_stage2 --config configs/wm_stage2.yaml \
  --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt

launch stage2_hz3_s1 $PY -m src.scripts.run_prlight \
  --dataset hz3 --seed 1 --log_root logs_stage2 --config configs/wm_stage2.yaml \
  --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt

# === Ablation rebuild (4 runs on jn3 seed 0) ===
launch abl_full $PY -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --log_root logs_ablation \
  --run_name prlight_jn3_seed0_ablation_full \
  --config configs/ablation_full.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch abl_no_latentcons $PY -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --log_root logs_ablation \
  --run_name prlight_jn3_seed0_ablation_no_latentcons \
  --config configs/ablation_no_latentcons.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch abl_no_multistep $PY -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --log_root logs_ablation \
  --run_name prlight_jn3_seed0_ablation_no_multistep \
  --config configs/ablation_no_multistep.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

launch abl_mve1 $PY -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --log_root logs_ablation \
  --run_name prlight_jn3_seed0_ablation_mve1 \
  --config configs/ablation_mve1.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

echo "[done] dispatched all"
sleep 4
echo "=== live processes ==="
ps -eo pid,etime,pcpu,cmd | grep "src.scripts.run_prlight" | grep -v grep
REMOTE_EOF

ssh "$REMOTE_HOST" bash -s <<<"$REMOTE_SCRIPT"
