from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


RQ1_SOURCES = {
    "jn3": ["jn1", "jn2"],
    "hz3": ["hz1", "hz2", "hz4"],
}
RQ1_INIT_SOURCE_IDX = {
    "jn3": 1,
    "hz3": 1,
}
VARIANT_CONFIGS = {
    "wm_distill_margin02_bc08": "configs/rq1_wm_distill_margin02_bc08.yaml",
    "wm_distill_ce02": "configs/rq1_wm_distill_ce02.yaml",
    "wm_distill_ce05": "configs/rq1_wm_distill_ce05.yaml",
    "wm_distill_margin02": "configs/rq1_wm_distill_margin02.yaml",
}


def run_parallel(commands: list[tuple[list[str], Path | None]], cwd: Path, max_parallel: int) -> None:
    queue = deque(commands)
    running: list[tuple[subprocess.Popen, list[str]]] = []
    while queue or running:
        while queue and len(running) < max_parallel:
            cmd, done_path = queue.popleft()
            if done_path is not None and done_path.exists():
                print(f"skip existing: {done_path}", flush=True)
                continue
            print("+", " ".join(cmd), flush=True)
            running.append((subprocess.Popen(cmd, cwd=cwd), cmd))

        still_running = []
        for proc, cmd in running:
            code = proc.poll()
            if code is None:
                still_running.append((proc, cmd))
            elif code != 0:
                raise subprocess.CalledProcessError(code, cmd)
        running = still_running

        if running:
            time.sleep(10)


def build_prlight_command(
    *,
    project_root: Path,
    target: str,
    variant: str,
    config: str,
    source_log_root: Path,
    log_root: Path,
    seed: int,
) -> tuple[list[str], Path]:
    source_ckpts = [
        source_log_root / "pretrained" / f"plight_{source}_seed{seed}.pt"
        for source in RQ1_SOURCES[target]
    ]
    run_name = f"wm_prlight_{target}_seed{seed}_{variant}"
    cmd = [
        sys.executable,
        "-m",
        "src.scripts.run_prlight",
        "--dataset",
        target,
        "--source_ckpts",
        *[str(path) for path in source_ckpts],
        "--config",
        config,
        "--data_root",
        "data",
        "--cfg_root",
        "data/cfg",
        "--log_root",
        str(log_root),
        "--seed",
        str(seed),
        "--run_name",
        run_name,
        "--init_from_pool",
        "--init_source_idx",
        str(RQ1_INIT_SOURCE_IDX[target]),
    ]
    return cmd, log_root / run_name / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_log_root", type=Path, default=Path("logs_rq1_repro"))
    parser.add_argument("--log_root", type=Path, default=Path("logs_wm_prlight_rq1"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--variants", nargs="+", default=list(VARIANT_CONFIGS))
    parser.add_argument("--targets", nargs="+", default=["jn3", "hz3"])
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    commands: list[tuple[list[str], Path | None]] = []
    for seed in args.seeds:
        for target in args.targets:
            for variant in args.variants:
                cmd, done_path = build_prlight_command(
                    project_root=project_root,
                    target=target,
                    variant=variant,
                    config=VARIANT_CONFIGS[variant],
                    source_log_root=args.source_log_root,
                    log_root=args.log_root,
                    seed=seed,
                )
                commands.append((cmd, done_path if args.skip_existing else None))

    run_parallel(commands, cwd=project_root, max_parallel=max(1, int(args.parallel)))

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.scripts.collect_wm_prlight_results",
            "--wm_log_root",
            str(args.log_root),
            "--baseline_csv",
            "results/tables/rq1_repro_results.csv",
            "--out_dir",
            "results/tables",
        ],
        cwd=project_root,
        check=True,
    )


if __name__ == "__main__":
    main()
