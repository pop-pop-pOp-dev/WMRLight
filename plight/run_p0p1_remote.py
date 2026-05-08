"""P0 + P1 batch on remote (80 CPU host).

P0: NewYork pure_bc + bc_start=5  x 3 seeds (apply hz3 finding to NY).
P1: hz3 ablation on new ce05_bcstart5 base (4 conditions: no_lc / no_rew /
    no_bc / no_pool), seed=0 only (reuse mid-grade signal).
"""
import subprocess
import time
from collections import deque
from pathlib import Path

ROOT = Path("/root/autodl-tmp/mbrl/plight")
PY = "/root/autodl-tmp/venv/bin/python"

NY_SOURCES = [
    "logs_rq1_repro/pretrained/plight_jn1_seed0.pt",
    "logs_rq1_repro/pretrained/plight_jn2_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz1_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz2_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz4_seed0.pt",
    "logs_wm_prlight_final/wm_prlight_jn3_seed0_margin02_bc08_rand005/model.pt",
    "logs_wm_prlight_final/wm_prlight_hz3_seed0_wm_distill_ce05/model.pt",
]

HZ3_SOURCES = [
    "logs_rq1_repro/pretrained/plight_hz1_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz2_seed0.pt",
    "logs_rq1_repro/pretrained/plight_hz4_seed0.pt",
]

NY_LOG = "logs_p0_newyork_purebc_bcstart5"
HZ_LOG = "logs_p1_hz3_ablation_v3"

JOBS: list[tuple[str, list[str]]] = []

# ============ P0: NewYork pure_bc + bc_start=5 x 3 seeds ============
for seed in (0, 1, 2):
    JOBS.append(
        (
            f"ny_purebc_bcstart5_s{seed}",
            [
                PY, "-m", "src.scripts.run_prlight",
                "--dataset", "newyork",
                "--source_ckpts", *NY_SOURCES,
                "--config", "configs/rq2_newyork_1h_wm_pure_bc.yaml",
                "--data_root", "data", "--cfg_root", "data/cfg",
                "--log_root", NY_LOG,
                "--seed", str(seed),
                "--run_name", f"wm_prlight_newyork_purebc_bcstart5_seed{seed}",
                "--init_from_pool", "--init_source_idx", "6",
                "--sim_horizon", "1", "--similarity_mode", "learned",
                "--random_action_prob", "0.05",
                "--similarity_window_steps", "30",
                "--wm_bc_start_after_episode", "5",
            ],
        )
    )

# ============ P1: hz3 ablation v3 on ce05_bcstart5 base (seed=0) ============
HZ3_BASE = [
    PY, "-m", "src.scripts.run_prlight",
    "--dataset", "hz3",
    "--source_ckpts", *HZ3_SOURCES,
    "--config", "configs/rq1_wm_distill_ce05_bcstart5.yaml",
    "--data_root", "data", "--cfg_root", "data/cfg",
    "--log_root", HZ_LOG,
    "--seed", "0",
    "--sim_horizon", "1", "--similarity_mode", "learned",
    "--random_action_prob", "0.05", "--similarity_window_steps", "6",
]

# B: remove latent consistency
JOBS.append(
    (
        "hz3_v3_B_no_lc",
        HZ3_BASE
        + [
            "--run_name", "ablation_v3_hz3_B_no_lc",
            "--init_from_pool", "--init_source_idx", "1",
            "--wm_latent_consistency_coef", "0.0",
        ],
    )
)
# C: remove reward head
JOBS.append(
    (
        "hz3_v3_C_no_rew",
        HZ3_BASE
        + [
            "--run_name", "ablation_v3_hz3_C_no_rew",
            "--init_from_pool", "--init_source_idx", "1",
            "--wm_reward_loss_coef", "0.0",
        ],
    )
)
# D: remove BC distillation entirely (also negates the bc_start=5 effect)
JOBS.append(
    (
        "hz3_v3_D_no_bc",
        HZ3_BASE
        + [
            "--run_name", "ablation_v3_hz3_D_no_bc",
            "--init_from_pool", "--init_source_idx", "1",
            "--wm_bc_loss_coef", "0.0",
        ],
    )
)
# E: remove pool initialization (but keep all WM losses)
JOBS.append(
    (
        "hz3_v3_E_no_pool",
        HZ3_BASE
        + [
            "--run_name", "ablation_v3_hz3_E_no_pool",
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
            print("+", name, flush=True)
            running.append((name, subprocess.Popen(cmd, cwd=ROOT)))
        alive: list[tuple[str, subprocess.Popen]] = []
        for name, proc in running:
            code = proc.poll()
            if code is None:
                alive.append((name, proc))
            elif code == 0:
                print("[done]", name, flush=True)
            else:
                print("[failed]", name, "exit=", code, flush=True)
        running = alive
        if running:
            time.sleep(15)
    print("[all done]", flush=True)


if __name__ == "__main__":
    main()
