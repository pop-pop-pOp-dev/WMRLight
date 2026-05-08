#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight
mkdir -p logs_stage2
for seed in 0 1; do
  /root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset jn3 --seed "$seed" --log_root logs_stage2 --config configs/wm_stage2.yaml --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
  /root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset hz3 --seed "$seed" --log_root logs_stage2 --config configs/wm_stage2.yaml --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt
done
