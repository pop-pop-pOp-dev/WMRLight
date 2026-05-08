#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

python -m src.scripts.prepare_data --root data --seed 0
python -m src.scripts.pretrain_plight --seed 0

# RQ1 baselines + PLight (parallel within each dataset)
for ds in jn3 hz3; do
  python -m src.scripts.run_baseline --method colight --dataset "${ds}" --seed 0 &
  python -m src.scripts.run_baseline --method mplight --dataset "${ds}" --seed 0 &
  python -m src.scripts.run_baseline --method attendlight --dataset "${ds}" --seed 0 &
  python -m src.scripts.run_baseline --method attentionlight --dataset "${ds}" --seed 0 &
  python -m src.scripts.run_baseline --method plight --dataset "${ds}" --seed 0 &
  wait
done

# RQ1 PRLight
python -m src.scripts.run_prlight \
  --dataset jn3 \
  --source_ckpts \
  logs/pretrained/plight_jn1_seed0.pt \
  logs/pretrained/plight_jn2_seed0.pt \
  --seed 0

python -m src.scripts.run_prlight \
  --dataset hz3 \
  --source_ckpts \
  logs/pretrained/plight_hz1_seed0.pt \
  logs/pretrained/plight_hz2_seed0.pt \
  logs/pretrained/plight_hz4_seed0.pt \
  --seed 0

# RQ2 baselines + PLight on NewYork (parallel)
python -m src.scripts.run_baseline --method colight --dataset newyork --seed 0 &
python -m src.scripts.run_baseline --method mplight --dataset newyork --seed 0 &
python -m src.scripts.run_baseline --method attendlight --dataset newyork --seed 0 &
python -m src.scripts.run_baseline --method attentionlight --dataset newyork --seed 0 &
python -m src.scripts.run_baseline --method plight --dataset newyork --seed 0 &
wait

# RQ2 PRLight uses source + RQ1 target agents
python -m src.scripts.run_prlight \
  --dataset newyork \
  --source_ckpts \
  logs/pretrained/plight_jn1_seed0.pt \
  logs/pretrained/plight_jn2_seed0.pt \
  logs/pretrained/plight_hz1_seed0.pt \
  logs/pretrained/plight_hz2_seed0.pt \
  logs/pretrained/plight_hz4_seed0.pt \
  logs/prlight_jn3_seed0/model.pt \
  logs/prlight_hz3_seed0/model.pt \
  --seed 0

# RQ3 ablation
python -m src.scripts.run_ablation --seed 0

python -m src.scripts.collect_metrics
