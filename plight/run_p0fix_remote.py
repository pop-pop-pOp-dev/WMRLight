"""P0-fix: NewYork SOTA-tightening batch.

Insight: idx=1 init source is much stronger than idx=6 (PRLight idx=1=578.4 vs
idx=6=620.8). Existing WM 'SOTA' pure_bc05 was on idx=6 -> mean 586.1, which
actually loses to PRLight idx=1 (578.4). This batch combines pure_bc05 with
idx=1 and completes the n=3 multi-seed for the 2-seed candidates.
"""
import subprocess, time
from collections import deque
from pathlib import Path

ROOT = Path('/root/autodl-tmp/mbrl/plight')
PY = '/root/autodl-tmp/venv/bin/python'

SOURCES = [
    'logs_rq1_repro/pretrained/plight_jn1_seed0.pt',
    'logs_rq1_repro/pretrained/plight_jn2_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz1_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz2_seed0.pt',
    'logs_rq1_repro/pretrained/plight_hz4_seed0.pt',
    'logs_wm_prlight_final/wm_prlight_jn3_seed0_margin02_bc08_rand005/model.pt',
    'logs_wm_prlight_final/wm_prlight_hz3_seed0_wm_distill_ce05/model.pt',
]

LOG = 'logs_rq2_newyork_1h_p0fix'

JOBS: list[tuple[str, list[str]]] = []

# ===== 1) WM pure_bc05 + idx=1 x 3 seeds  (the new candidate SOTA) =====
for seed in (0, 1, 2):
    JOBS.append(
        (
            f'wm_purebc05_idx1_s{seed}',
            [
                PY, '-m', 'src.scripts.run_prlight',
                '--dataset', 'newyork',
                '--source_ckpts', *SOURCES,
                '--config', 'configs/rq2_newyork_1h_wm_pure_bc.yaml',
                '--data_root', 'data', '--cfg_root', 'data/cfg',
                '--log_root', LOG,
                '--seed', str(seed),
                '--run_name', f'wm_prlight_newyork_seed{seed}_idx1_purebc05_1h',
                '--init_from_pool', '--init_source_idx', '1',
                '--sim_horizon', '1', '--similarity_mode', 'learned',
                '--random_action_prob', '0.05',
                '--similarity_window_steps', '30',
            ],
        )
    )

# ===== 2) WM margin02_bc08 + idx=1 + seed=1 (fill n=3) =====
JOBS.append(
    (
        'wm_margin08_idx1_s1',
        [
            PY, '-m', 'src.scripts.run_prlight',
            '--dataset', 'newyork',
            '--source_ckpts', *SOURCES,
            '--config', 'configs/rq2_newyork_1h_wm.yaml',
            '--data_root', 'data', '--cfg_root', 'data/cfg',
            '--log_root', LOG,
            '--seed', '1',
            '--run_name', 'wm_prlight_newyork_seed1_idx1_margin02_bc08_1h',
            '--init_from_pool', '--init_source_idx', '1',
            '--wm_bc_loss_coef', '0.8',
            '--wm_bc_margin', '0.2',
            '--wm_mve_horizon', '0',
            '--sim_horizon', '1',
            '--random_action_prob', '0.05',
            '--similarity_window_steps', '30',
        ],
    )
)

# ===== 3) PRLight idx=1 + seed=1 (fill baseline n=3) =====
JOBS.append(
    (
        'prlight_idx1_s1',
        [
            PY, '-m', 'src.scripts.run_prlight',
            '--dataset', 'newyork',
            '--source_ckpts', *SOURCES,
            '--config', 'configs/rq2_newyork_1h_prlight.yaml',
            '--data_root', 'data', '--cfg_root', 'data/cfg',
            '--log_root', LOG,
            '--seed', '1',
            '--run_name', 'prlight_newyork_seed1_idx1_1h',
            '--init_from_pool', '--init_source_idx', '1',
            '--sim_horizon', '1', '--similarity_mode', 'learned',
            '--random_action_prob', '0.05',
            '--similarity_window_steps', '30',
        ],
    )
)


def main() -> None:
    queue = deque(JOBS)
    running: list[tuple[str, subprocess.Popen]] = []
    max_parallel = 4
    while queue or running:
        while queue and len(running) < max_parallel:
            name, cmd = queue.popleft()
            print('+', name, flush=True)
            running.append((name, subprocess.Popen(cmd, cwd=ROOT)))
        alive: list[tuple[str, subprocess.Popen]] = []
        for name, proc in running:
            code = proc.poll()
            if code is None:
                alive.append((name, proc))
            elif code == 0:
                print('[done]', name, flush=True)
            else:
                print('[fail]', name, code, flush=True)
        running = alive
        if running:
            time.sleep(15)
    print('[all done]', flush=True)


if __name__ == '__main__':
    main()
