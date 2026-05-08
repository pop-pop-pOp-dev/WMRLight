#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REMOTE_HOST="${REMOTE_HOST:-autodl-v100}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/autodl-tmp/mbrl}"
SESSION="${SESSION:-wm_prlight}"
REMOTE_PY="${REMOTE_PY:-/root/autodl-tmp/venv/bin/python}"

# Usage:
#   bash src/scripts/remote_launch.sh stage1
#   bash src/scripts/remote_launch.sh stage2
#   bash src/scripts/remote_launch.sh ablation
#   bash src/scripts/remote_launch.sh rq2
MODE="${1:-stage1}"

read -r -d '' COMMON <<"EOF" || true
set -euo pipefail
cd "__REMOTE_ROOT__/plight"
export PYTHONPATH="__REMOTE_ROOT__/plight:${PYTHONPATH:-}"
EOF

read -r -d '' CMD_STAGE1 <<"EOF" || true
for seed in 0 1; do
  "__REMOTE_PY__" -m src.scripts.run_prlight \
    --dataset jn3 --seed "\$seed" --config configs/wm.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
  "__REMOTE_PY__" -m src.scripts.run_prlight \
    --dataset hz3 --seed "\$seed" --config configs/wm.yaml \
    --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt
done
EOF

read -r -d '' CMD_STAGE2 <<"EOF" || true
for seed in 0 1; do
  "__REMOTE_PY__" -m src.scripts.run_prlight \
    --dataset jn3 --seed "\$seed" --config configs/wm_stage2.yaml \
    --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
  "__REMOTE_PY__" -m src.scripts.run_prlight \
    --dataset hz3 --seed "\$seed" --config configs/wm_stage2.yaml \
    --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt
done
EOF

read -r -d '' CMD_RQ2 <<"EOF" || true
"__REMOTE_PY__" -m src.scripts.run_prlight \
  --dataset newyork --seed 0 --config configs/wm_stage2.yaml \
  --source_ckpts \
    logs/pretrained/plight_jn1_seed0.pt \
    logs/pretrained/plight_jn2_seed0.pt \
    logs/pretrained/plight_hz1_seed0.pt \
    logs/pretrained/plight_hz2_seed0.pt \
    logs/pretrained/plight_hz4_seed0.pt \
    logs/prlight_jn3_seed0/model.pt \
    logs/prlight_hz3_seed0/model.pt
EOF

read -r -d '' CMD_ABLATION <<"EOF" || true
# -MVE
"__REMOTE_PY__" -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --config configs/wm.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

# -LatentCons (override with lightweight temp config)
cp configs/wm_stage2.yaml configs/.tmp_ablation.yaml
python3 - <<'PY'
import yaml
p='configs/.tmp_ablation.yaml'
d=yaml.safe_load(open(p))
d['wm']['latent_consistency_coef']=0.0
yaml.safe_dump(d, open(p,'w'), sort_keys=False)
PY
"__REMOTE_PY__" -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --config configs/.tmp_ablation.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

# -MultiStepSim
python3 - <<'PY'
import yaml
p='configs/.tmp_ablation.yaml'
d=yaml.safe_load(open(p))
d['wm']['latent_consistency_coef']=0.1
d['wm']['sim_horizon']=1
yaml.safe_dump(d, open(p,'w'), sort_keys=False)
PY
"__REMOTE_PY__" -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --config configs/.tmp_ablation.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt

# mve_horizon=1
python3 - <<'PY'
import yaml
p='configs/.tmp_ablation.yaml'
d=yaml.safe_load(open(p))
d['wm']['sim_horizon']=3
d['wm']['mve_horizon']=1
yaml.safe_dump(d, open(p,'w'), sort_keys=False)
PY
"__REMOTE_PY__" -m src.scripts.run_prlight \
  --dataset jn3 --seed 0 --config configs/.tmp_ablation.yaml \
  --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt
EOF

case "${MODE}" in
  stage1) CMD_BODY="${CMD_STAGE1}" ;;
  stage2) CMD_BODY="${CMD_STAGE2}" ;;
  rq2) CMD_BODY="${CMD_RQ2}" ;;
  ablation) CMD_BODY="${CMD_ABLATION}" ;;
  *)
    echo "Unknown mode: ${MODE}. Use stage1|stage2|rq2|ablation" >&2
    exit 1
    ;;
esac

REMOTE_CMD="$(printf "%s\n%s" "${COMMON}" "${CMD_BODY}")"
REMOTE_CMD="${REMOTE_CMD//__REMOTE_ROOT__/${REMOTE_ROOT}}"
REMOTE_CMD="${REMOTE_CMD//__REMOTE_PY__/${REMOTE_PY}}"

ssh "${REMOTE_HOST}" "tmux kill-session -t '${SESSION}' 2>/dev/null || true"
ssh "${REMOTE_HOST}" "tmux new-session -d -s '${SESSION}' \"bash -lc '$REMOTE_CMD'\""
echo "[launch] started tmux session '${SESSION}' on ${REMOTE_HOST} (mode=${MODE})"
echo "[launch] watch with: ssh ${REMOTE_HOST} 'tmux capture-pane -pt ${SESSION} | tail -100'"
