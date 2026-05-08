#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight
mkdir -p logs_stage2
/root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight \
  --dataset newyork --seed 0 --log_root logs_stage2 --config configs/wm_stage2.yaml \
  --source_ckpts \
    logs/pretrained/plight_jn1_seed0.pt \
    logs/pretrained/plight_jn2_seed0.pt \
    logs/pretrained/plight_hz1_seed0.pt \
    logs/pretrained/plight_hz2_seed0.pt \
    logs/pretrained/plight_hz4_seed0.pt \
    logs_stage2/prlight_jn3_seed0/model.pt \
    logs_stage2/prlight_hz3_seed0/model.pt
