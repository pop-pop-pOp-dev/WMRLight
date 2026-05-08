#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight:${PYTHONPATH:-}

LOG_ROOT=logs_paper_final_seed0
PAR_LOG=par_logs/paper_final_seed0
mkdir -p "$LOG_ROOT" "$PAR_LOG" results

run_baseline_one() {
  local method="$1"
  local ds="$2"
  local run_name="${method}_${ds}_seed0"
  if [[ -f "$LOG_ROOT/$run_name/summary.json" ]]; then
    echo "[skip] $run_name"
    return 0
  fi
  echo "[start] $run_name"
  /root/autodl-tmp/venv/bin/python -m src.scripts.run_baseline \
    --method "$method" --dataset "$ds" --seed 0 \
    --config configs/base.yaml --log_root "$LOG_ROOT" \
    > "$PAR_LOG/$run_name.log" 2>&1
  echo "[done] $run_name"
}

run_prlight_one() {
  local ds="$1"
  local cfg="$2"
  local run_name="$3"
  shift 3
  if [[ -f "$LOG_ROOT/$run_name/summary.json" ]]; then
    echo "[skip] $run_name"
    return 0
  fi
  echo "[start] $run_name cfg=$cfg"
  /root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight \
    --dataset "$ds" --seed 0 --config "$cfg" --log_root "$LOG_ROOT" --run_name "$run_name" \
    --source_ckpts "$@" \
    > "$PAR_LOG/$run_name.log" 2>&1
  echo "[done] $run_name"
}

export -f run_baseline_one run_prlight_one
export LOG_ROOT PAR_LOG

# Stage A: all model-free/PLight baselines under the same current code and config.
TASKS="$PAR_LOG/baselines.tsv"
: > "$TASKS"
for ds in jn3 hz3 newyork; do
  for method in colight mplight attendlight attentionlight plight; do
    printf "%s\t%s\n" "$method" "$ds" >> "$TASKS"
  done
done
xargs -P 8 -n 2 bash -lc 'run_baseline_one "$0" "$1"' < "$TASKS"

# Stage B: PRLight and proposed WM-PRLight on JN3/HZ3.
run_prlight_one jn3 configs/base.yaml prlight_jn3_seed0 \
  logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt &
run_prlight_one hz3 configs/base.yaml prlight_hz3_seed0 \
  logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt &
run_prlight_one jn3 configs/paper_wm_jn3.yaml wm_prlight_jn3_seed0 \
  logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt &
run_prlight_one hz3 configs/paper_wm_hz3.yaml wm_prlight_hz3_seed0 \
  logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt &
wait

# Stage C: NewYork PRLight and proposed WM-PRLight, using source + target agents.
run_prlight_one newyork configs/base.yaml prlight_newyork_seed0 \
  logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt \
  logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt \
  "$LOG_ROOT/prlight_jn3_seed0/model.pt" "$LOG_ROOT/prlight_hz3_seed0/model.pt" &
run_prlight_one newyork configs/paper_wm_newyork.yaml wm_prlight_newyork_seed0 \
  logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt \
  logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt \
  "$LOG_ROOT/wm_prlight_jn3_seed0/model.pt" "$LOG_ROOT/wm_prlight_hz3_seed0/model.pt" &
wait

/root/autodl-tmp/venv/bin/python src/scripts/collect_paper_final_seed0.py \
  --log_root "$LOG_ROOT" \
  --out_csv results/paper_final_seed0_benchmark.csv
