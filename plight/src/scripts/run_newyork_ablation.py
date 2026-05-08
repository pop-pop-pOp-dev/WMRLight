"""Strategy-level ablation on the ``newyork`` (28x7=196 intersections) target.

Pass2 results show WMRLight wins big at ny16x3 (48 agents, -49% MTT vs colight)
but loses big at newyork (196 agents, +33% vs colight). Same NYC topology, 4x
scale flip. That points to a *strategy* failure rather than hyperparameter
mistuning. This script tests three competing hypotheses with one ablation each:

  A. ``wm_no_distill``  -- BC distillation from the small dense Asian source
     pool (jn/hz) is harmful at 196 agents. Disable BC, keep WM losses.
  B. ``wm_no_wm``       -- The world-model reward/consistency losses are too
     noisy at 196 agents. Keep BC distillation, disable WM losses.
  C. ``wm_self_guide``  -- The source pool is OOD (Asian dense -> NYC sparse).
     Replace the guide pool with a PLight ckpt pretrained on ``ny16x3``
     (same NYC topology, smaller scale).

Each hypothesis is run on ``newyork`` with seeds {0,1,2}. ``wm_main`` from
wave 3 of the v3 sprint serves as the unmodified control. Output CSV lives at
``results/v3_sprint/newyork_ablation.csv`` and summary at
``results/v3_sprint/newyork_ablation_summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATASET = "newyork"

ABLATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wm_no_distill", ("--wm_bc_loss_coef", "0.0")),
    ("wm_no_wm", ("--wm_reward_loss_coef", "0.0", "--wm_latent_consistency_coef", "0.0")),
    # wm_self_guide gets its --source_ckpts swapped at runtime (see _build_cmd).
    ("wm_self_guide", ()),
)


def _build_cmd(
    *,
    python_bin: str,
    config_path: Path,
    log_root: Path,
    tag: str,
    seed: int,
    asian_pool_ckpts: list[str],
    self_guide_ckpt: str,
    extra: tuple[str, ...],
    run_suffix: str = "",
) -> list[str]:
    run_name = f"v3_ablation_{DATASET}_{tag}{run_suffix}_seed{seed}"
    if tag == "wm_self_guide":
        source_ckpts = [self_guide_ckpt]
    else:
        source_ckpts = list(asian_pool_ckpts)
    return [
        python_bin,
        "-m",
        "src.scripts.run_prlight",
        "--dataset",
        DATASET,
        "--source_ckpts",
        *source_ckpts,
        "--config",
        str(config_path),
        "--log_root",
        str(log_root),
        "--seed",
        str(seed),
        "--eval_dataset",
        DATASET,
        "--eval_seed",
        str(seed),
        "--run_name",
        run_name,
        "--similarity_mode",
        "learned",
        "--random_action_prob",
        "0.05",
        "--wm_mve_horizon",
        "0",
        "--wm_reward_loss_coef",
        "0.1",
        "--wm_latent_consistency_coef",
        "0.1",
        "--wm_bc_loss_coef",
        "0.5",
        *extra,
    ]


def _run_one(
    *,
    tag: str,
    seed: int,
    root: Path,
    python_bin: str,
    config_path: Path,
    log_root: Path,
    asian_pool_ckpts: list[str],
    self_guide_ckpt: str,
    extra: tuple[str, ...],
    threads: int,
    run_suffix: str = "",
) -> dict:
    env = os.environ.copy()
    env["CITYFLOW_NUM_THREADS"] = str(threads)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = _build_cmd(
        python_bin=python_bin,
        config_path=config_path,
        log_root=log_root,
        tag=tag,
        seed=seed,
        asian_pool_ckpts=asian_pool_ckpts,
        self_guide_ckpt=self_guide_ckpt,
        extra=extra,
        run_suffix=run_suffix,
    )
    started = time.time()
    proc = subprocess.run(
        cmd, cwd=root, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )
    elapsed = time.time() - started
    summary_path = log_root / f"v3_ablation_{DATASET}_{tag}{run_suffix}_seed{seed}" / "summary.json"
    summary: dict = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
    return {
        "dataset": DATASET,
        "tag": tag,
        "seed": seed,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "mtt": summary.get("mtt"),
        "mth": summary.get("mth"),
        "mq": summary.get("mq"),
        "ar": summary.get("ar"),
        "pe": summary.get("pe"),
        "stdout_tail": (proc.stdout or "")[-2000:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path,
                        default=Path("configs/_v3_sprint_generated/sprint_newyork_t8.yaml"))
    parser.add_argument("--log_root", type=Path, default=Path("logs_v3_sprint"))
    parser.add_argument("--out", type=Path,
                        default=Path("results/v3_sprint/newyork_ablation.csv"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--threads_per_run", type=int, default=8)
    parser.add_argument("--max_workers", type=int, default=6)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--asian_pool_dir", type=Path, default=Path("logs_v3_pretrain"))
    parser.add_argument("--self_guide_ckpt", type=Path, required=True,
                        help="PLight ckpt pretrained on ny16x3 (Manhattan topology, smaller scale).")
    parser.add_argument("--tags", nargs="+", default=None,
                        help="Optional subset of ablation tags to run. Default: all.")
    parser.add_argument("--run_suffix", default="",
                        help="Append to run_name to avoid collisions when re-running a tag.")
    args = parser.parse_args()

    root = args.root.resolve()
    config_path = root / args.config
    if not config_path.exists():
        raise SystemExit(f"sprint newyork config missing: {config_path}. "
                         "Run sprint_dispatcher once first to generate it.")
    log_root = root / args.log_root
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    asian_pool_dir = root / args.asian_pool_dir
    asian_pool_ckpts = sorted(str(p) for p in asian_pool_dir.glob("plight_*/model.pt"))
    if not asian_pool_ckpts:
        raise SystemExit(f"no Asian source pool ckpts under {asian_pool_dir}")

    self_guide = (root / args.self_guide_ckpt).resolve()
    if not self_guide.exists():
        raise SystemExit(f"self-guide ckpt missing: {self_guide}")

    print(f"[ablation] asian pool size = {len(asian_pool_ckpts)}", flush=True)
    print(f"[ablation] self-guide ckpt = {self_guide}", flush=True)
    print(f"[ablation] threads_per_run={args.threads_per_run} max_workers={args.max_workers}", flush=True)

    selected = ABLATIONS
    if args.tags:
        selected = tuple((t, e) for (t, e) in ABLATIONS if t in set(args.tags))
        if not selected:
            raise SystemExit(f"--tags filtered to empty set: {args.tags}")
    jobs = [(tag, extra, seed) for (tag, extra) in selected for seed in args.seeds]
    print(f"[ablation] launching {len(jobs)} jobs (tags={[t for t,_ in selected]})", flush=True)

    rows: list[dict] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                _run_one,
                tag=tag, seed=seed, root=root, python_bin=args.python,
                config_path=config_path, log_root=log_root,
                asian_pool_ckpts=asian_pool_ckpts,
                self_guide_ckpt=str(self_guide),
                extra=extra, threads=args.threads_per_run,
                run_suffix=args.run_suffix,
            ): (tag, seed)
            for tag, extra, seed in jobs
        }
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(
                f"[done] tag={row['tag']} seed={row['seed']} rc={row['returncode']} "
                f"elapsed={row['elapsed_sec']} mtt={row['mtt']}",
                flush=True,
            )
            with out_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["dataset", "tag", "seed", "returncode", "elapsed_sec",
                                "mtt", "mth", "mq", "ar", "pe", "stdout_tail"],
                )
                writer.writeheader()
                writer.writerows(rows)

    summary: dict = {"dataset": DATASET, "by_tag": {}}
    for tag, _ in ABLATIONS:
        mtts = [float(r["mtt"]) for r in rows
                if r["tag"] == tag and r["returncode"] == 0 and r["mtt"] is not None]
        summary["by_tag"][tag] = {
            "n": len(mtts),
            "mean_mtt": (sum(mtts) / len(mtts)) if mtts else None,
            "min_mtt": min(mtts) if mtts else None,
        }
    summary_path = out_path.parent / "newyork_ablation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ablation] wall-clock={(time.time()-started)/60:.1f} min", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
