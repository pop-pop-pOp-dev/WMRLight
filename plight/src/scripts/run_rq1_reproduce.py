from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


BASELINE_METHODS = ["colight", "mplight", "attendlight", "attentionlight", "plight"]
RQ1_SOURCES = {
    "jn3": ["jn1", "jn2"],
    "hz3": ["hz1", "hz2", "hz4"],
}
RQ1_INIT_SOURCE_IDX = {
    "jn3": 1,  # jn2 is the stronger source policy in the reproduced pretraining.
    "hz3": 1,  # hz2 is the stable source; random hz4 initialization is brittle.
}


def run(cmd: list[str], cwd: Path, skip_existing: Path | None = None) -> None:
    if skip_existing is not None and skip_existing.exists():
        print(f"skip existing: {skip_existing}")
        return
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--cfg_root", type=Path, default=Path("data/cfg"))
    parser.add_argument("--log_root", type=Path, default=Path("logs_rq1_repro"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--methods", nargs="+", default=BASELINE_METHODS)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    datasets = sorted({source for sources in RQ1_SOURCES.values() for source in sources})

    for seed in args.seeds:
        pretrain_ckpts = [
            args.log_root / "pretrained" / f"plight_{dataset}_seed{seed}.pt"
            for dataset in datasets
        ]
        run(
            [
                sys.executable,
                "-m",
                "src.scripts.pretrain_plight",
                "--datasets",
                *datasets,
                "--config",
                str(args.config),
                "--data_root",
                str(args.data_root),
                "--cfg_root",
                str(args.cfg_root),
                "--log_root",
                str(args.log_root),
                "--seed",
                str(seed),
            ],
            cwd=project_root,
            skip_existing=pretrain_ckpts[-1] if args.skip_existing else None,
        )

        for target in ("jn3", "hz3"):
            for method in args.methods:
                run_name = f"{method}_{target}_seed{seed}_rq1"
                run(
                    [
                        sys.executable,
                        "-m",
                        "src.scripts.run_baseline",
                        "--method",
                        method,
                        "--dataset",
                        target,
                        "--config",
                        str(args.config),
                        "--data_root",
                        str(args.data_root),
                        "--cfg_root",
                        str(args.cfg_root),
                        "--log_root",
                        str(args.log_root),
                        "--seed",
                        str(seed),
                        "--run_name",
                        run_name,
                    ],
                    cwd=project_root,
                    skip_existing=(args.log_root / run_name / "summary.json") if args.skip_existing else None,
                )

            source_ckpts = [
                args.log_root / "pretrained" / f"plight_{source}_seed{seed}.pt"
                for source in RQ1_SOURCES[target]
            ]
            run_name = f"prlight_{target}_seed{seed}_rq1"
            run(
                [
                    sys.executable,
                    "-m",
                    "src.scripts.run_prlight",
                    "--dataset",
                    target,
                    "--source_ckpts",
                    *[str(path) for path in source_ckpts],
                    "--config",
                    str(args.config),
                    "--data_root",
                    str(args.data_root),
                    "--cfg_root",
                    str(args.cfg_root),
                    "--log_root",
                    str(args.log_root),
                    "--seed",
                    str(seed),
                    "--run_name",
                    run_name,
                    "--init_from_pool",
                    "--init_source_idx",
                    str(RQ1_INIT_SOURCE_IDX[target]),
                    "--sim_horizon",
                    "1",
                    "--similarity_mode",
                    "learned",
                    "--random_action_prob",
                    "0.05",
                    "--similarity_window_steps",
                    "6",
                ],
                cwd=project_root,
                skip_existing=(args.log_root / run_name / "summary.json") if args.skip_existing else None,
            )

    run(
        [
            sys.executable,
            "-m",
            "src.scripts.collect_rq1_results",
            "--log_root",
            str(args.log_root),
            "--out_dir",
            "results/tables",
        ],
        cwd=project_root,
    )


if __name__ == "__main__":
    main()
