"""Revision-batch runner: B1 (jn3/hz3 seeds 3,4) + B6 (NY 3600s sanity)."""
from __future__ import annotations

import subprocess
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
NY_SOURCES = [
    'logs_rq1_repro/pretrained/plight_jn1_seed0.pt',
    'logs_rq1_repro/pretrained/plight_jn2_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz1_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz2_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz4_seed0.pt',
]

JOBS: list[tuple[str, list[str]]] = []

# B1.1 jn3 SOTA seeds 3,4 (margin distillation full WM)
for seed in (3, 4):
    JOBS.append((
        f'jn3_extra_s{seed}',
        [
            PY, '-m', 'src.scripts.run_prlight',
            '--dataset', 'jn3',
            '--source_ckpts', *JN3_SOURCES,
            '--config', 'configs/rq1_wm_distill_margin02_bc08.yaml',
            '--data_root', 'data', '--cfg_root', 'data/cfg',
            '--log_root', 'logs_rev_extra_seeds',
            '--seed', str(seed),
            '--run_name', f'wm_prlight_jn3_margin02_bc08_seed{seed}',
            '--init_from_pool', '--init_source_idx', '1',
            '--sim_horizon', '1', '--similarity_mode', 'learned',
            '--random_action_prob', '0.05', '--similarity_window_steps', '6',
        ],
    ))

# B1.2 hz3 SOTA seeds 3,4 (CE distillation + bcstart=5)
for seed in (3, 4):
    JOBS.append((
        f'hz3_extra_s{seed}',
        [
            PY, '-m', 'src.scripts.run_prlight',
            '--dataset', 'hz3',
            '--source_ckpts', *HZ3_SOURCES,
            '--config', 'configs/rq1_wm_distill_ce05_bcstart5.yaml',
            '--data_root', 'data', '--cfg_root', 'data/cfg',
            '--log_root', 'logs_rev_extra_seeds',
            '--seed', str(seed),
            '--run_name', f'wm_prlight_hz3_ce05_bcstart5_seed{seed}',
            '--init_from_pool', '--init_source_idx', '1',
            '--sim_horizon', '1', '--similarity_mode', 'learned',
            '--random_action_prob', '0.05', '--similarity_window_steps', '6',
        ],
    ))

# B6 NY 3600s sanity check: PRLight + WM-PRLight pure-BC, seed 0
JOBS.append((
    'ny_3600s_prlight_s0',
    [
        PY, '-m', 'src.scripts.run_prlight',
        '--dataset', 'newyork',
        '--source_ckpts', *NY_SOURCES,
        '--config', 'configs/rq2_newyork_3600s_sanity.yaml',
        '--data_root', 'data', '--cfg_root', 'data/cfg',
        '--log_root', 'logs_rev_ny_3600s',
        '--seed', '0',
        '--run_name', 'prlight_newyork_3600s_seed0',
        '--init_from_pool', '--init_source_idx', '1',
        '--sim_horizon', '1', '--similarity_mode', 'learned',
        '--random_action_prob', '0.05', '--similarity_window_steps', '30',
        '--wm_bc_loss_coef', '0.0',
        '--wm_reward_loss_coef', '0.0',
        '--wm_latent_consistency_coef', '0.0',
    ],
))
JOBS.append((
    'ny_3600s_wm_pure_bc_s0',
    [
        PY, '-m', 'src.scripts.run_prlight',
        '--dataset', 'newyork',
        '--source_ckpts', *NY_SOURCES,
        '--config', 'configs/rq2_newyork_3600s_sanity.yaml',
        '--data_root', 'data', '--cfg_root', 'data/cfg',
        '--log_root', 'logs_rev_ny_3600s',
        '--seed', '0',
        '--run_name', 'wm_prlight_newyork_3600s_purebc_seed0',
        '--init_from_pool', '--init_source_idx', '1',
        '--sim_horizon', '1', '--similarity_mode', 'learned',
        '--random_action_prob', '0.05', '--similarity_window_steps', '30',
    ],
))


def main() -> None:
    max_parallel = 6
    q = deque(JOBS)
    running: list = []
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
            time.sleep(20)
    print('[all done]', flush=True)


if __name__ == '__main__':
    main()
