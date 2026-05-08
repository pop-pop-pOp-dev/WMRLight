"""Aggressive 1-hour NewYork RQ2 batch on remote (80 CPU host).

Runs CoLight, PRLight (fixed-source), WM-PRLight CE0.5, WM-PRLight margin0.2+BC0.8 in parallel.
Each task pins cityflow_threads=16 and uses the 1h-profile config.
"""
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path("/root/autodl-tmp/mbrl/plight")
PY = "/root/autodl-tmp/venv/bin/python"

SOURCES = [
    "logs_rq1_repro/pretrained/plight_jn1_seed0.pt",
    "logs_rq1_repro/pretrained/plight_jn2_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz1_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz2_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz4_seed0.pt",
    "logs_wm_prlight_final/wm_prlight_jn3_seed0_margin02_bc08_rand005/model.pt",
    "logs_wm_prlight_final/wm_prlight_hz3_seed0_wm_distill_ce05/model.pt",
]

LOG_ROOT = "logs_rq2_newyork_1h"

JOBS = [
    (
        "colight_1h",
        [
            PY, "-m", "src.scripts.run_baseline",
            "--method", "colight",
            "--dataset", "newyork",
            "--config", "configs/rq2_newyork_1h_prlight.yaml",
            "--data_root", "data",
            "--cfg_root", "data/cfg",
            "--log_root", LOG_ROOT,
            "--seed", "0",
            "--run_name", "colight_newyork_seed0_1h",
        ],
    ),
    (
        "prlight_1h",
        [
            PY, "-m", "src.scripts.run_prlight",
            "--dataset", "newyork",
            "--source_ckpts", *SOURCES,
            "--config", "configs/rq2_newyork_1h_prlight.yaml",
            "--data_root", "data",
            "--cfg_root", "data/cfg",
            "--log_root", LOG_ROOT,
            "--seed", "0",
            "--run_name", "prlight_newyork_seed0_fixedsrc_1h",
            "--init_from_pool",
            "--init_source_idx", "6",
            "--sim_horizon", "1",
            "--similarity_mode", "learned",
            "--random_action_prob", "0.05",
            "--similarity_window_steps", "30",
        ],
    ),
    (
        "wm_ce05_1h",
        [
            PY, "-m", "src.scripts.run_prlight",
            "--dataset", "newyork",
            "--source_ckpts", *SOURCES,
            "--config", "configs/rq2_newyork_1h_wm.yaml",
            "--data_root", "data",
            "--cfg_root", "data/cfg",
            "--log_root", LOG_ROOT,
            "--seed", "0",
            "--run_name", "wm_prlight_newyork_seed0_ce05_1h",
            "--init_from_pool",
            "--init_source_idx", "6",
        ],
    ),
    (
        "wm_margin02_bc08_1h",
        [
            PY, "-m", "src.scripts.run_prlight",
            "--dataset", "newyork",
            "--source_ckpts", *SOURCES,
            "--config", "configs/rq2_newyork_1h_wm.yaml",
            "--data_root", "data",
            "--cfg_root", "data/cfg",
            "--log_root", LOG_ROOT,
            "--seed", "0",
            "--run_name", "wm_prlight_newyork_seed0_margin02_bc08_1h",
            "--init_from_pool",
            "--init_source_idx", "6",
            "--wm_bc_loss_coef", "0.8",
            "--wm_bc_margin", "0.2",
            "--wm_mve_horizon", "0",
            "--sim_horizon", "1",
            "--random_action_prob", "0.05",
            "--similarity_window_steps", "30",
        ],
    ),
]


def main() -> None:
    queue = deque(JOBS)
    running: list[tuple[str, subprocess.Popen]] = []
    max_parallel = 4  # 4 tasks * 16 threads = 64 < 80 CPU
    while queue or running:
        while queue and len(running) < max_parallel:
            name, cmd = queue.popleft()
            print("+", name, " ".join(cmd), flush=True)
            running.append((name, subprocess.Popen(cmd, cwd=ROOT)))
        alive: list[tuple[str, subprocess.Popen]] = []
        for name, proc in running:
            code = proc.poll()
            if code is None:
                alive.append((name, proc))
            elif code == 0:
                print("[done]", name, flush=True)
            else:
                print("[failed]", name, code, flush=True)
                sys.exit(code)
        running = alive
        if running:
            time.sleep(20)
    print("[all done]", flush=True)


if __name__ == "__main__":
    main()
