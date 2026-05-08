#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight
mkdir -p logs_ablation

# A: Stage1 full-ish (already mve=0 in wm.yaml), save as ablation_full
/root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --config configs/wm.yaml --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
mv logs_ablation/prlight_jn3_seed0 logs_ablation/prlight_jn3_seed0_ablation_full

# B: -LatentCons
python3 - <<'PY'
import yaml
p='configs/.tmp_ablation.yaml'
d=yaml.safe_load(open('configs/wm.yaml'))
d['wm']['latent_consistency_coef']=0.0
yaml.safe_dump(d, open(p,'w'), sort_keys=False)
PY
/root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --config configs/.tmp_ablation.yaml --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
mv logs_ablation/prlight_jn3_seed0 logs_ablation/prlight_jn3_seed0_ablation_no_latentcons

# C: -MultiStepSim
python3 - <<'PY'
import yaml
p='configs/.tmp_ablation.yaml'
d=yaml.safe_load(open(p))
d['wm']['latent_consistency_coef']=0.1
d['wm']['sim_horizon']=1
yaml.safe_dump(d, open(p,'w'), sort_keys=False)
PY
/root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --config configs/.tmp_ablation.yaml --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
mv logs_ablation/prlight_jn3_seed0 logs_ablation/prlight_jn3_seed0_ablation_no_multistep

# D: mve_horizon=1
python3 - <<'PY'
import yaml
p='configs/.tmp_ablation.yaml'
d=yaml.safe_load(open(p))
d['wm']['sim_horizon']=3
d['wm']['mve_horizon']=1
yaml.safe_dump(d, open(p,'w'), sort_keys=False)
PY
/root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset jn3 --seed 0 --log_root logs_ablation --config configs/.tmp_ablation.yaml --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
mv logs_ablation/prlight_jn3_seed0 logs_ablation/prlight_jn3_seed0_ablation_mve1
