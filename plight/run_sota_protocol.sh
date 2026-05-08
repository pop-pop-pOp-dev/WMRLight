#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight:${PYTHONPATH:-}

SEEDS="${SOTA_SEEDS:-0 1 2}"
TARGETS="${SOTA_TARGETS:-jn3 hz3}"
BASELINES="${SOTA_BASELINES:-colight mplight attendlight attentionlight plight}"
LOG_ROOT="${SOTA_LOG_ROOT:-logs_sota_protocol}"
CFG_ROOT="${SOTA_CFG_ROOT:-data/cfg_sota_protocol}"
PAR_LOG="${SOTA_PAR_LOG:-par_logs/sota_protocol}"
OUT_DIR="${SOTA_OUT_DIR:-results/sota_protocol}"
PARALLEL="${SOTA_PARALLEL:-3}"
PYTHON_BIN="${SOTA_PYTHON:-python}"

mkdir -p "$LOG_ROOT" "$CFG_ROOT" "$PAR_LOG" "$OUT_DIR"

echo "[data] generating held-out split flows"
"$PYTHON_BIN" -m src.scripts.generate_flow --root data --seed 0 --with_splits

run_pretrain() {
  local seed="$1"
  local datasets=(jn1_train jn2_train hz1_train hz2_train hz4_train)
  for ds in "${datasets[@]}"; do
    local ckpt="$LOG_ROOT/pretrained/plight_${ds}_seed${seed}.pt"
    if [[ -f "$ckpt" ]]; then
      echo "[skip] pretrain $ds seed=$seed"
      continue
    fi
    echo "[start] pretrain $ds seed=$seed"
    "$PYTHON_BIN" -m src.scripts.pretrain_plight \
      --datasets "$ds" --seed "$seed" --config configs/sota_protocol_base.yaml \
      --cfg_root "$CFG_ROOT" --log_root "$LOG_ROOT" \
      > "$PAR_LOG/pretrain_${ds}_seed${seed}.log" 2>&1
    echo "[done] pretrain $ds seed=$seed"
  done
}

run_prlight_one() {
  local dataset="$1" stage="$2" variant="$3" cfg="$4" seed="$5"
  local train_ds="${dataset}_train"
  local eval_ds="${dataset}_${stage}"
  local run="${dataset}__prlight__${stage}__seed${seed}__${variant}"
  [[ -f "$LOG_ROOT/$run/summary.json" ]] && { echo "[skip] $run"; return; }
  echo "[start] $run"
  local ckpts=()
  if [[ "$dataset" == "jn3" ]]; then
    ckpts=("$LOG_ROOT/pretrained/plight_jn1_train_seed${seed}.pt" "$LOG_ROOT/pretrained/plight_jn2_train_seed${seed}.pt")
  elif [[ "$dataset" == "hz3" ]]; then
    ckpts=("$LOG_ROOT/pretrained/plight_hz1_train_seed${seed}.pt" "$LOG_ROOT/pretrained/plight_hz2_train_seed${seed}.pt" "$LOG_ROOT/pretrained/plight_hz4_train_seed${seed}.pt")
  else
    echo "unknown target dataset: $dataset" >&2
    return 1
  fi
  "$PYTHON_BIN" -m src.scripts.run_prlight \
    --dataset "$train_ds" --eval_dataset "$eval_ds" --seed "$seed" --eval_seed "$seed" \
    --config "$cfg" --cfg_root "$CFG_ROOT" --log_root "$LOG_ROOT" --run_name "$run" \
    --source_ckpts "${ckpts[@]}" \
    > "$PAR_LOG/$run.log" 2>&1
  echo "[done] $run"
}

run_baseline_one() {
  local dataset="$1" method="$2" seed="$3"
  local run="${dataset}__${method}__test__seed${seed}__${method}"
  [[ -f "$LOG_ROOT/$run/summary.json" ]] && { echo "[skip] $run"; return; }
  echo "[start] $run"
  "$PYTHON_BIN" -m src.scripts.run_baseline \
    --method "$method" --dataset "${dataset}_train" --eval_dataset "${dataset}_test" \
    --seed "$seed" --eval_seed "$seed" --config configs/sota_protocol_base.yaml \
    --cfg_root "$CFG_ROOT" --log_root "$LOG_ROOT" --run_name "$run" \
    > "$PAR_LOG/$run.log" 2>&1
  echo "[done] $run"
}

export -f run_prlight_one run_baseline_one
export LOG_ROOT CFG_ROOT PAR_LOG PYTHON_BIN

for seed in $SEEDS; do
  run_pretrain "$seed"
done

echo "[validation] running PRLight and WM candidate variants"
VAL_TASKS="$PAR_LOG/validation_tasks.tsv"
: > "$VAL_TASKS"
for seed in $SEEDS; do
  for ds in $TARGETS; do
    printf "%s\tval\tbase\tconfigs/sota_protocol_base.yaml\t%s\n" "$ds" "$seed" >> "$VAL_TASKS"
    printf "%s\tval\twm_rand0\tconfigs/sota_protocol_wm_rand0.yaml\t%s\n" "$ds" "$seed" >> "$VAL_TASKS"
    printf "%s\tval\twm_rand005\tconfigs/sota_protocol_wm_rand005.yaml\t%s\n" "$ds" "$seed" >> "$VAL_TASKS"
    printf "%s\tval\twm_mve1\tconfigs/sota_protocol_wm_mve1.yaml\t%s\n" "$ds" "$seed" >> "$VAL_TASKS"
  done
done
xargs -P "$PARALLEL" -n 5 bash -lc 'run_prlight_one "$0" "$1" "$2" "$3" "$4"' < "$VAL_TASKS"

"$PYTHON_BIN" -m src.scripts.collect_sota_results --log_root "$LOG_ROOT" --out_dir "$OUT_DIR/validation"

SELECTED_CFG=$("$PYTHON_BIN" - "$OUT_DIR" <<'PY'
import csv
import sys
from pathlib import Path
out_dir = Path(sys.argv[1])
rows = list(csv.DictReader((out_dir / 'validation' / 'summary.csv').open()))
bases = {
    r['dataset']: float(r['mtt_mean'])
    for r in rows
    if r['stage'] == 'val' and r['method'] == 'prlight' and r['variant'] == 'base'
}
variants = sorted({
    r['variant']
    for r in rows
    if r['stage'] == 'val' and r['method'] == 'prlight' and r['variant'].startswith('wm_')
})
if not bases or not variants:
    raise SystemExit('no WM validation rows found')
scores = {}
for variant in variants:
    rel = []
    for r in rows:
        if r['stage'] != 'val' or r['method'] != 'prlight' or r['variant'] != variant:
            continue
        base = bases.get(r['dataset'])
        if base is None:
            continue
        rel.append((float(r['mtt_mean']) - base) / base)
    if rel:
        scores[variant] = sum(rel) / len(rel)
variant = min(scores, key=scores.get)
cfg={
    'wm_rand0':'configs/sota_protocol_wm_rand0.yaml',
    'wm_rand005':'configs/sota_protocol_wm_rand005.yaml',
    'wm_mve1':'configs/sota_protocol_wm_mve1.yaml',
}[variant]
out_dir.mkdir(parents=True, exist_ok=True)
out_dir.joinpath('selected_wm_variant.txt').write_text(
    f"{variant},{cfg},{scores[variant]}\n", encoding='utf-8'
)
print(cfg)
PY
)
SELECTED_VARIANT=$(cut -d, -f1 "$OUT_DIR/selected_wm_variant.txt")
echo "[validation] selected $SELECTED_VARIANT ($SELECTED_CFG)"

echo "[test] running held-out baselines, PRLight, and selected WM"
TEST_TASKS="$PAR_LOG/test_tasks.tsv"
: > "$TEST_TASKS"
for seed in $SEEDS; do
  for ds in $TARGETS; do
    for method in $BASELINES; do
      printf "baseline\t%s\t%s\t%s\t-\n" "$ds" "$method" "$seed" >> "$TEST_TASKS"
    done
    printf "prlight\t%s\tbase\tconfigs/sota_protocol_base.yaml\t%s\n" "$ds" "$seed" >> "$TEST_TASKS"
    printf "prlight\t%s\t%s\t%s\t%s\n" "$ds" "$SELECTED_VARIANT" "$SELECTED_CFG" "$seed" >> "$TEST_TASKS"
  done
done

run_test_task() {
  if [[ "$1" == "baseline" ]]; then
    run_baseline_one "$2" "$3" "$4"
  else
    run_prlight_one "$2" "test" "$3" "$4" "$5"
  fi
}
export -f run_test_task
xargs -P "$PARALLEL" -n 5 bash -lc 'run_test_task "$0" "$1" "$2" "$3" "$4"' < "$TEST_TASKS"

"$PYTHON_BIN" -m src.scripts.collect_sota_results --log_root "$LOG_ROOT" --out_dir "$OUT_DIR/final"
echo "[done] results in $OUT_DIR"
