#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/mbrl/plight

PY=/root/autodl-tmp/venv/bin/python
LOG_ROOT=logs_component_ablation_fast
PAR_LOG=par_logs/component_ablation_fast
mkdir -p "$LOG_ROOT" "$PAR_LOG" results
export PY LOG_ROOT PAR_LOG

run_one() {
  local ds="$1"
  local variant="$2"
  local cfg="$3"
  local seed="$4"
  local run="${ds}__${variant}__seed${seed}"
  local sources=()
  if [[ "$ds" == "jn3" ]]; then
    sources=(logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt)
  elif [[ "$ds" == "hz3" ]]; then
    sources=(logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt)
  else
    echo "unsupported dataset: $ds" >&2
    return 2
  fi

  if [[ -f "$LOG_ROOT/$run/summary.json" ]]; then
    echo "[skip] $run"
    return 0
  fi

  echo "[run] $run"
  "$PY" -m src.scripts.run_prlight \
    --dataset "$ds" \
    --seed "$seed" \
    --config "$cfg" \
    --log_root "$LOG_ROOT" \
    --run_name "$run" \
    --source_ckpts "${sources[@]}" \
    > "$PAR_LOG/$run.log" 2>&1
}
export -f run_one

cat > "$PAR_LOG/jobs.tsv" <<'JOBS'
jn3	wm_disabled	configs/component_wm_disabled.yaml	0
jn3	random_model	configs/component_random_model.yaml	0
jn3	learned_model	configs/component_learned_model.yaml	0
hz3	wm_disabled	configs/component_wm_disabled.yaml	0
hz3	random_model	configs/component_random_model.yaml	0
hz3	learned_model	configs/component_learned_model.yaml	0
JOBS

xargs -P 6 -n 4 bash -lc 'run_one "$0" "$1" "$2" "$3"' < "$PAR_LOG/jobs.tsv"

"$PY" - <<'PY'
from pathlib import Path
import csv
import json

root = Path("logs_component_ablation_fast")
rows = []
for d in sorted(root.glob("*")):
    summary = d / "summary.json"
    metrics = d / "metrics.csv"
    if not summary.exists() or not metrics.exists():
        continue
    parts = d.name.split("__")
    if len(parts) != 3:
        continue
    dataset, variant, seed_part = parts
    with summary.open() as f:
        s = json.load(f)
    with metrics.open() as f:
        last = list(csv.DictReader(f))[-1]
    rows.append({
        "dataset": dataset,
        "variant": variant,
        "seed": seed_part.replace("seed", ""),
        "final_mtt": float(last["avg_travel_time"]),
        "final_throughput": float(last["throughput"]),
        "final_queue": float(last["avg_queue_length"]),
        "final_reward": float(last["mean_reward"]),
        "summary_mtt_mean": s.get("avg_travel_time_mean"),
        "summary_mtt_std": s.get("avg_travel_time_std"),
    })

out = Path("results/component_ablation_fast_seed0.csv")
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
    if rows:
        writer.writeheader()
        writer.writerows(rows)
print(out)
for r in rows:
    print(r)
PY
