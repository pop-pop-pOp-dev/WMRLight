"""Hangzhou hz3 SOTA-search batch on remote (80-CPU machine).

Goal: find a WM-PRLight hyperparameter that beats CoLight (~382.34) and
PRLight (~382.65) on hz3 multi-seed mean, currently WM CE0.5 mean = 382.98.

5 candidate variants x 3 seeds = 15 runs. Remote 4-way parallel; ~30 min/run
on hz3 30 episodes -> ~120 min wall.
"""
from __future__ import annotations

import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path('/root/autodl-tmp/mbrl/plight')
PY = '/root/autodl-tmp/venv/bin/python'

HZ3_SOURCES = [
    'logs_rq1_repro/pretrained/plight_hz1_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz2_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz4_seed0.pt',
]
LOG_ROOT = 'logs_hz3_search'

# Each variant overrides flags on top of configs/rq1_wm_distill_ce05.yaml.
# (config has bc_loss_coef=0.5, bc_margin=0.0, reward_loss_coef=0.5,
#  latent_consistency_coef=0.1, bc_start_after_episode=0)
VARIANTS = {
    'margin02_bc08':    ['--wm_bc_loss_coef', '0.8', '--wm_bc_margin', '0.2'],
    'margin01_bc05':    ['--wm_bc_loss_coef', '0.5', '--wm_bc_margin', '0.1'],
    'ce05_bcstart5':    ['--wm_bc_start_after_episode', '5'],
    'ce05_rewboost':    ['--wm_reward_loss_coef', '1.0'],
    'ce03_marg01':      ['--wm_bc_loss_coef', '0.3', '--wm_bc_margin', '0.1'],
}

SEEDS = (0, 1, 2)
JOBS: list[tuple[str, list[str]]] = []
for variant_name, override in VARIANTS.items():
    for seed in SEEDS:
        run_name = f'wm_prlight_hz3_{variant_name}_seed{seed}'
        cmd = [
            PY, '-m', 'src.scripts.run_prlight',
            '--dataset', 'hz3',
            '--source_ckpts', *HZ3_SOURCES,
            '--config', 'configs/rq1_wm_distill_ce05.yaml',
            '--data_root', 'data', '--cfg_root', 'data/cfg',
            '--log_root', LOG_ROOT,
            '--seed', str(seed),
            '--run_name', run_name,
            '--init_from_pool', '--init_source_idx', '1',
            '--sim_horizon', '1', '--similarity_mode', 'learned',
            '--random_action_prob', '0.05', '--similarity_window_steps', '6',
            *override,
        ]
        JOBS.append((f'{variant_name}_s{seed}', cmd))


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
