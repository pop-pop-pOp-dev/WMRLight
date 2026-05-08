#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/mbrl/plight
export PYTHONPATH=/root/autodl-tmp/mbrl/plight:${PYTHONPATH:-}
LOG_ROOT=logs_order_search_fast
PAR_LOG=par_logs/order_search_fast
mkdir -p "$LOG_ROOT" "$PAR_LOG" configs/order_search results

python_make_configs() {
/root/autodl-tmp/venv/bin/python - <<'PY'
from pathlib import Path
import yaml
base=Path('configs/base.yaml')
base_cfg=yaml.safe_load(base.read_text())
out=Path('configs/order_search'); out.mkdir(exist_ok=True)

def write(name,cfg):
    (out/name).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')

def cfg_common(hidden=64, lr=1e-3, eps_s=0.8, eps_e=0.05, target=5, threads=4, train_every=1):
    c=yaml.safe_load(yaml.safe_dump(base_cfg))
    c['env']['cityflow_threads']=threads
    c['model']['hidden_dim']=hidden
    c['train']['lr']=lr
    c['train']['epsilon_start']=eps_s
    c['train']['epsilon_end']=eps_e
    c['train']['target_update_steps']=target
    c['train']['train_every']=train_every
    return c
# AttentionLight search configs.
for name, params in {
    'attn_h64_lr1e3.yaml': dict(hidden=64, lr=1e-3, eps_s=0.8, eps_e=0.05, target=5),
    'attn_h128_lr1e3.yaml': dict(hidden=128, lr=1e-3, eps_s=0.8, eps_e=0.05, target=5),
    'attn_h128_lr5e4.yaml': dict(hidden=128, lr=5e-4, eps_s=0.8, eps_e=0.05, target=5),
    'attn_h128_lr3e4.yaml': dict(hidden=128, lr=3e-4, eps_s=0.8, eps_e=0.05, target=10),
    'attn_h64_loweps.yaml': dict(hidden=64, lr=5e-4, eps_s=0.3, eps_e=0.02, target=5),
    'attn_h128_loweps.yaml': dict(hidden=128, lr=5e-4, eps_s=0.3, eps_e=0.02, target=5),
}.items():
    write(name, cfg_common(**params))
# WM configs.
wm_base=cfg_common(hidden=64, lr=1e-3, eps_s=0.8, eps_e=0.05, target=5)
for name, params in {
    'wm_h64_rand0.yaml': dict(hidden=64, lr=1e-3, rand=0.0, mve=0, rcoef=0.5, ccoef=0.1),
    'wm_h64_rand005.yaml': dict(hidden=64, lr=1e-3, rand=0.05, mve=0, rcoef=0.5, ccoef=0.1),
    'wm_h128_rand0.yaml': dict(hidden=128, lr=5e-4, rand=0.0, mve=0, rcoef=0.5, ccoef=0.1),
    'wm_h128_rand005.yaml': dict(hidden=128, lr=5e-4, rand=0.05, mve=0, rcoef=0.5, ccoef=0.1),
    'wm_mve1_h64.yaml': dict(hidden=64, lr=1e-3, rand=0.05, mve=1, rcoef=0.5, ccoef=0.1),
    'wm_mve1_h128.yaml': dict(hidden=128, lr=5e-4, rand=0.05, mve=1, rcoef=0.5, ccoef=0.1),
}.items():
    c=cfg_common(hidden=params['hidden'], lr=params['lr'], threads=4)
    c['transfer']['random_action_prob']=params['rand']
    c['transfer']['guide_refresh_steps']=6
    c['transfer']['similarity_update_every']=1
    c['wm']={'enabled': True, 'mve_horizon': params['mve'], 'latent_consistency_coef': params['ccoef'], 'reward_loss_coef': params['rcoef'], 'sim_horizon':3, 'sim_beta':0.9, 'err_gate_mul':2.0, 'err_ema_momentum':0.99, 'start_after_episode':2}
    write(name,c)
PY
}
python_make_configs

run_attention() {
  local ds="$1" cfg="$2" variant="$3"
  local run="${ds}__attentionlight__${variant}__seed0"
  [[ -f "$LOG_ROOT/$run/summary.json" ]] && { echo "[skip] $run"; return; }
  echo "[start] $run"
  /root/autodl-tmp/venv/bin/python -m src.scripts.run_baseline --method attentionlight --dataset "$ds" --seed 0 --config "$cfg" --log_root "$LOG_ROOT" --run_name "$run" > "$PAR_LOG/$run.log" 2>&1
  echo "[done] $run"
}
run_wm() {
  local ds="$1" cfg="$2" variant="$3"
  local run="${ds}__wm_prlight__${variant}__seed0"
  [[ -f "$LOG_ROOT/$run/summary.json" ]] && { echo "[skip] $run"; return; }
  echo "[start] $run"
  if [[ "$ds" == "jn3" ]]; then
    /root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset "$ds" --seed 0 --config "$cfg" --log_root "$LOG_ROOT" --run_name "$run" --source_ckpts logs/pretrained/plight_jn1_seed0.pt logs/pretrained/plight_jn2_seed0.pt > "$PAR_LOG/$run.log" 2>&1
  else
    /root/autodl-tmp/venv/bin/python -m src.scripts.run_prlight --dataset "$ds" --seed 0 --config "$cfg" --log_root "$LOG_ROOT" --run_name "$run" --source_ckpts logs/pretrained/plight_hz1_seed0.pt logs/pretrained/plight_hz2_seed0.pt logs/pretrained/plight_hz4_seed0.pt > "$PAR_LOG/$run.log" 2>&1
  fi
  echo "[done] $run"
}
export -f run_attention run_wm
export LOG_ROOT PAR_LOG

TASKS="$PAR_LOG/tasks.tsv"; : > "$TASKS"
for ds in jn3 hz3; do
  for cfg in configs/order_search/attn_*.yaml; do
    v=$(basename "$cfg" .yaml); printf "attention\t%s\t%s\t%s\n" "$ds" "$cfg" "$v" >> "$TASKS"
  done
  for cfg in configs/order_search/wm_*.yaml; do
    v=$(basename "$cfg" .yaml); printf "wm\t%s\t%s\t%s\n" "$ds" "$cfg" "$v" >> "$TASKS"
  done
done
run_task() { if [[ "$1" == attention ]]; then run_attention "$2" "$3" "$4"; else run_wm "$2" "$3" "$4"; fi; }
export -f run_task
xargs -P 12 -n 4 bash -lc 'run_task "$0" "$1" "$2" "$3"' < "$TASKS"
/root/autodl-tmp/venv/bin/python src/scripts/collect_search_results.py --log_root "$LOG_ROOT" --out_csv results/order_search_fast.csv
