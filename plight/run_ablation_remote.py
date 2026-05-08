"""Run cleaned ablation matrix on remote machine (executed via ssh).

This file is uploaded to the remote box and executed there. It launches
ablation runs in 4-way parallel batches, gated to avoid CPU oversubscription.

Ablation conditions (per RQ1 target jn3/hz3):
  A. Full           = current SOTA config (margin0.2+BC0.8 on jn3, CE0.5 on hz3)
  B. -LatentCons    = lc=0
  C. -RewardHead    = rew=0
  D. -Distillation  = bc=0  (=PRLight + WM aux only)
  E. -PoolInit      = init_from_pool disabled (random init)

NewYork (1h profile, pure-BC framework):
  A. Full           = pure-BC0.5
  B. -Distillation  = bc=0   (=plain PRLight on 1h profile)
  C. +WMHeads       = enable rew=0.5 / lc=0.1 (re-add heads to test if hurts)
"""
from __future__ import annotations

import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path('/root/autodl-tmp/mbrl/plight')
PY = '/root/autodl-tmp/venv/bin/python'

JN3_SOURCES = [
    'logs_rq1_repro/pretrained/plight_jn1_seed0.pt',
    'logs_rq1_repro/pretrained/plight_jn2_seed0.pt',
]
HZ3_SOURCES = [
    'logs_rq1_repro/pretrained/plight_hz1_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz2_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz4_seed0.pt',
]
NY_SOURCES = JN3_SOURCES + HZ3_SOURCES + [
    'logs_wm_prlight_final/wm_prlight_jn3_seed0_margin02_bc08_rand005/model.pt',
    'logs_wm_prlight_final/wm_prlight_hz3_seed0_wm_distill_ce05/model.pt',
]

LOG_ROOT = 'logs_ablation_v2'

JOBS = []

# ---------- RQ1 jn3 ablations ---------- #
JN3_BASE = [
    PY, '-m', 'src.scripts.run_prlight',
    '--dataset', 'jn3',
    '--source_ckpts', *JN3_SOURCES,
    '--config', 'configs/rq1_wm_distill_margin02_bc08.yaml',
    '--data_root', 'data', '--cfg_root', 'data/cfg',
    '--log_root', LOG_ROOT, '--seed', '0',
    '--init_from_pool', '--init_source_idx', '1',
    '--sim_horizon', '1', '--similarity_mode', 'learned',
    '--random_action_prob', '0.05', '--similarity_window_steps', '6',
]
JOBS.append(('jn3_A_full', JN3_BASE + ['--run_name', 'ablation_jn3_A_full']))
JOBS.append(('jn3_B_no_lc', JN3_BASE + ['--run_name', 'ablation_jn3_B_no_lc',
                                          '--wm_latent_consistency_coef', '0.0']))
JOBS.append(('jn3_C_no_rew', JN3_BASE + ['--run_name', 'ablation_jn3_C_no_rew',
                                           '--wm_reward_loss_coef', '0.0']))
JOBS.append(('jn3_D_no_bc', JN3_BASE + ['--run_name', 'ablation_jn3_D_no_bc',
                                          '--wm_bc_loss_coef', '0.0']))
JN3_E = [
    PY, '-m', 'src.scripts.run_prlight',
    '--dataset', 'jn3',
    '--source_ckpts', *JN3_SOURCES,
    '--config', 'configs/rq1_wm_distill_margin02_bc08.yaml',
    '--data_root', 'data', '--cfg_root', 'data/cfg',
    '--log_root', LOG_ROOT, '--seed', '0',
    '--sim_horizon', '1', '--similarity_mode', 'learned',
    '--random_action_prob', '0.05', '--similarity_window_steps', '6',
    '--run_name', 'ablation_jn3_E_no_pool_init',
]
JOBS.append(('jn3_E_no_pool_init', JN3_E))

# ---------- RQ1 hz3 ablations ---------- #
HZ3_BASE = [
    PY, '-m', 'src.scripts.run_prlight',
    '--dataset', 'hz3',
    '--source_ckpts', *HZ3_SOURCES,
    '--config', 'configs/rq1_wm_distill_ce05.yaml',
    '--data_root', 'data', '--cfg_root', 'data/cfg',
    '--log_root', LOG_ROOT, '--seed', '0',
    '--init_from_pool', '--init_source_idx', '1',
    '--sim_horizon', '1', '--similarity_mode', 'learned',
    '--random_action_prob', '0.05', '--similarity_window_steps', '6',
]
JOBS.append(('hz3_A_full', HZ3_BASE + ['--run_name', 'ablation_hz3_A_full']))
JOBS.append(('hz3_B_no_lc', HZ3_BASE + ['--run_name', 'ablation_hz3_B_no_lc',
                                          '--wm_latent_consistency_coef', '0.0']))
JOBS.append(('hz3_C_no_rew', HZ3_BASE + ['--run_name', 'ablation_hz3_C_no_rew',
                                           '--wm_reward_loss_coef', '0.0']))
JOBS.append(('hz3_D_no_bc', HZ3_BASE + ['--run_name', 'ablation_hz3_D_no_bc',
                                          '--wm_bc_loss_coef', '0.0']))
HZ3_E = [
    PY, '-m', 'src.scripts.run_prlight',
    '--dataset', 'hz3',
    '--source_ckpts', *HZ3_SOURCES,
    '--config', 'configs/rq1_wm_distill_ce05.yaml',
    '--data_root', 'data', '--cfg_root', 'data/cfg',
    '--log_root', LOG_ROOT, '--seed', '0',
    '--sim_horizon', '1', '--similarity_mode', 'learned',
    '--random_action_prob', '0.05', '--similarity_window_steps', '6',
    '--run_name', 'ablation_hz3_E_no_pool_init',
]
JOBS.append(('hz3_E_no_pool_init', HZ3_E))

# ---------- RQ2 NewYork ablations ---------- #
NY_BASE = [
    PY, '-m', 'src.scripts.run_prlight',
    '--dataset', 'newyork',
    '--source_ckpts', *NY_SOURCES,
    '--config', 'configs/rq2_newyork_1h_wm_pure_bc.yaml',
    '--data_root', 'data', '--cfg_root', 'data/cfg',
    '--log_root', LOG_ROOT, '--seed', '1',
    '--init_from_pool', '--init_source_idx', '1',
    '--sim_horizon', '1', '--similarity_mode', 'learned',
    '--random_action_prob', '0.05', '--similarity_window_steps', '30',
]
JOBS.append(('ny_A_full', NY_BASE + ['--run_name', 'ablation_ny_A_full']))
JOBS.append(('ny_B_no_bc', NY_BASE + ['--run_name', 'ablation_ny_B_no_bc',
                                        '--wm_bc_loss_coef', '0.0']))
JOBS.append(('ny_C_with_heads', NY_BASE + ['--run_name', 'ablation_ny_C_with_heads',
                                              '--wm_reward_loss_coef', '0.5',
                                              '--wm_latent_consistency_coef', '0.1']))


def main() -> None:
    max_parallel = 4
    q = deque(JOBS)
    running = []
    while q or running:
        while q and len(running) < max_parallel:
            name, cmd = q.popleft()
            print(f'+ {name}', flush=True)
            running.append((name, subprocess.Popen(cmd, cwd=ROOT)))
        alive = []
        for name, proc in running:
            code = proc.poll()
            if code is None:
                alive.append((name, proc))
            elif code == 0:
                print(f'[done] {name}', flush=True)
            else:
                print(f'[fail] {name} exit={code}', flush=True)
        running = alive
        if running:
            time.sleep(15)
    print('[all done]', flush=True)


if __name__ == '__main__':
    main()
