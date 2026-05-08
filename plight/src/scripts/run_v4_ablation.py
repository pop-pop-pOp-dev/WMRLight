"""WMRLight ablation runner — disable wm-loss / bc-loss components.

Spawns ``run_prlight`` jobs across (variant, dataset, seed) and writes
per-run summaries under ``logs_v4_ablation/``.

Variants
--------
- **no_bc**    : ``wm_bc_loss_coef = 0`` — keep world-model regularization,
                 remove behavior cloning to source policy.
- **no_wm**    : ``wm_reward_loss_coef = wm_latent_consistency_coef = 0`` —
                 keep BC, remove WM regularization.
- **init_only**: all three coefs = 0 — pure transfer, init from source ckpt
                 with no distillation losses.

The *full* variant ("wm_main") is the default WMRLight and lives at
``logs_v4_sprint_clean/v4_03_*_wmrlight_wm_main_seed*``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml


VARIANTS = {
    "no_bc": {
        "wm_bc_loss_coef": "0.0",
    },
    "no_wm": {
        "wm_reward_loss_coef": "0.0",
        "wm_latent_consistency_coef": "0.0",
    },
    "init_only": {
        "wm_bc_loss_coef": "0.0",
        "wm_reward_loss_coef": "0.0",
        "wm_latent_consistency_coef": "0.0",
    },
}

DATASETS = ("jn3", "hzbig", "nc24", "lsr10x10")
DATASET_EPISODES = {"jn3": 10, "hzbig": 40, "nc24": 15, "lsr10x10": 15}


def write_target_config(root: Path, dataset: str, threads: int, output_dir: Path) -> Path:
    cfg_path = root / "configs" / "base.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["env"]["cityflow_threads"] = int(threads)
    cfg["env"]["episode_seconds"] = 3600
    cfg["env"]["action_interval"] = 20
    cfg["env"]["min_action_time"] = 20
    cfg["env"]["yellow_time"] = 3
    cfg["train"]["episodes"] = DATASET_EPISODES.get(dataset, 20)
    cfg["train"]["epsilon_decay_episodes"] = max(8, int(cfg["train"]["episodes"]) - 5)
    cfg["train"]["eval_episodes"] = 1
    cfg.setdefault("wm", {})
    cfg["wm"].setdefault("enabled", True)
    cfg["wm"].setdefault("mve_horizon", 0)
    cfg["wm"].setdefault("reward_loss_coef", 0.1)
    cfg["wm"].setdefault("latent_consistency_coef", 0.1)
    cfg["wm"].setdefault("bc_loss_coef", 0.5)
    cfg["wm"].setdefault("bc_margin", 0.0)
    cfg["wm"].setdefault("bc_start_after_episode", 0)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"abl_{dataset}_t{threads}.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def discover_source_ckpts(root: Path) -> list[str]:
    pretrain_dir = root / "logs_v4_pretrain"
    return sorted(str(p) for p in pretrain_dir.glob("plight_*/model.pt"))


def build_cmd(variant: str, dataset: str, seed: int, run_name: str,
              python_bin: str, config_path: Path, log_root: Path,
              source_ckpts: list[str]) -> list[str]:
    cmd = [
        python_bin, "-m", "src.scripts.run_prlight",
        "--dataset", dataset,
        "--source_ckpts", *source_ckpts,
        "--config", str(config_path),
        "--log_root", str(log_root),
        "--seed", str(seed),
        "--eval_dataset", dataset,
        "--eval_seed", str(seed),
        "--run_name", run_name,
        "--similarity_mode", "learned",
        "--random_action_prob", "0.05",
        "--wm_mve_horizon", "0",
    ]
    for k, v in VARIANTS[variant].items():
        cmd.extend([f"--{k}", v])
    return cmd


def run_one(variant: str, dataset: str, seed: int, root: Path,
            python_bin: str, log_root: Path, source_ckpts: list[str],
            threads: int) -> dict:
    run_name = f"abl_{variant}_{dataset}_seed{seed}"
    config_path = write_target_config(root, dataset, threads, log_root / "_configs")
    cmd = build_cmd(variant, dataset, seed, run_name, python_bin,
                    config_path, log_root, source_ckpts)
    started = time.time()
    env = os.environ.copy()
    env["CITYFLOW_NUM_THREADS"] = str(threads)
    proc = subprocess.run(cmd, cwd=root, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          check=False)
    elapsed = time.time() - started
    summary_path = log_root / run_name / "summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.load(summary_path.open())
    return {
        "variant": variant,
        "dataset": dataset,
        "seed": seed,
        "run_name": run_name,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "mtt": summary.get("mtt"),
        "train_mtt": summary.get("train_mtt"),
        "stdout_tail": proc.stdout[-1500:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+",
                        default=list(VARIANTS.keys()),
                        choices=list(VARIANTS.keys()))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max_workers", type=int, default=2)
    parser.add_argument("--threads_per_run", type=int, default=4)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/mbrl/plight"))
    parser.add_argument("--log_root", type=Path,
                        default=Path("/root/autodl-tmp/mbrl/plight/logs_v4_ablation"))
    parser.add_argument("--out", type=Path,
                        default=Path("/root/autodl-tmp/mbrl/plight/results/v4_ablation/sprint.csv"))
    args = parser.parse_args()

    python_bin = "/root/miniconda3/bin/python"
    args.log_root.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    source_ckpts = discover_source_ckpts(args.root)
    print(f"[ablation] source pool: {len(source_ckpts)} ckpts")

    jobs = [(v, d, s) for v in args.variants for d in args.datasets for s in args.seeds]
    print(f"[ablation] {len(jobs)} jobs total — workers={args.max_workers}")

    rows: list[dict] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures = [ex.submit(run_one, v, d, s, args.root, python_bin,
                             args.log_root, source_ckpts, args.threads_per_run)
                   for v, d, s in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            rows.append(r)
            print(f"[done] variant={r['variant']:>10} dataset={r['dataset']:>10} "
                  f"seed={r['seed']} rc={r['returncode']} mtt={r['mtt']} "
                  f"({r['elapsed_sec']}s)")

    rows.sort(key=lambda x: (x["variant"], x["dataset"], x["seed"]))
    fieldnames = ["variant", "dataset", "seed", "run_name", "returncode",
                  "elapsed_sec", "mtt", "train_mtt", "stdout_tail"]
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[ablation] wrote {args.out}  total={time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
