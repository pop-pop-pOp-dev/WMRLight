"""V4 source-pool pretrainer.

Trains PLight on the source datasets so that
``sprint_dispatcher.discover_source_ckpts`` can use the resulting checkpoints
as a fresh, leak-free guide pool. v4 drops every Hangzhou source (the v3
ablation showed Asian-dense -> sparse-large transfer is harmful) and adds
``ny16x3`` so NYC targets get a topologically aligned teacher.

Output layout (matches the discovery rule in sprint_dispatcher):

    logs_v4_pretrain/plight_<dataset>_seed<N>/model.pt

Usage:
    python -m src.scripts.run_v4_pretrain
    python -m src.scripts.run_v4_pretrain --parallel 4 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml


SOURCE_DATASETS = ("jn1", "jn2", "ny16x3")
DATASET_EPISODES = {"ny16x3": 60}
DATASET_EPISODES_DEFAULT = 30


def _write_pretrain_config(base_cfg: dict, dataset: str, out_dir: Path, episodes: int, episode_seconds: int, threads: int) -> Path:
    cfg = json.loads(json.dumps(base_cfg))
    cfg.setdefault("env", {})
    cfg["env"]["cityflow_threads"] = int(threads)
    cfg["env"]["episode_seconds"] = int(episode_seconds)
    cfg.setdefault("train", {})
    cfg["train"]["episodes"] = int(episodes)
    cfg["train"]["epsilon_decay_episodes"] = max(5, int(episodes) - 10)
    cfg["train"]["warmup_size"] = 1000
    cfg["train"]["eval_episodes"] = 0
    cfg.setdefault("wm", {})
    cfg["wm"]["enabled"] = False
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"v4_pretrain_{dataset}.yaml"
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return p


def _run_one(dataset: str, seed: int, root: Path, python_bin: str, config_path: Path, log_root: Path, threads: int) -> dict:
    runs_root = root / "logs_v4_pretrain_runs"
    run_dir = runs_root / "pretrain" / f"plight_{dataset}_seed{seed}"
    candidate_ckpt = runs_root / "pretrained" / f"plight_{dataset}_seed{seed}.pt"
    env = os.environ.copy()
    env["CITYFLOW_NUM_THREADS"] = str(threads)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        python_bin, "-m", "src.scripts.pretrain_plight",
        "--datasets", dataset,
        "--config", str(config_path),
        "--seed", str(seed),
        "--log_root", str(runs_root),
    ]
    started = time.time()
    proc = subprocess.run(cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    elapsed = time.time() - started

    final_mtt = None
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text())
            final_mtt = float(data.get("best_train_mtt") or data["mtt"])
        except Exception:
            final_mtt = None
    return {
        "dataset": dataset,
        "seed": seed,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "ckpt": str(candidate_ckpt) if candidate_ckpt.exists() else None,
        "final_mtt": final_mtt,
        "stdout_tail": proc.stdout[-1500:] if proc.stdout else "",
    }


def _select_best(results: list[dict], dataset: str, log_root: Path) -> dict | None:
    candidates = [
        r for r in results
        if r["dataset"] == dataset and r["returncode"] == 0
        and r["final_mtt"] is not None and r["ckpt"] is not None
    ]
    if not candidates:
        return None
    best = min(candidates, key=lambda r: r["final_mtt"])
    target_dir = log_root / f"plight_{dataset}_seed0"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "model.pt").write_bytes(Path(best["ckpt"]).read_bytes())
    (target_dir / "best_meta.json").write_text(
        json.dumps({"chosen_seed": best["seed"], "final_mtt": best["final_mtt"], "elapsed_sec": best["elapsed_sec"]}, indent=2),
        encoding="utf-8",
    )
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--base_config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--log_root", type=Path, default=Path("logs_v4_pretrain"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--datasets", nargs="*", default=list(SOURCE_DATASETS))
    parser.add_argument("--episode_seconds", type=int, default=1800)
    parser.add_argument("--episodes", type=int, default=None,
                        help="Override DATASET_EPISODES (default uses DATASET_EPISODES/_DEFAULT).")
    parser.add_argument("--threads_per_run", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    root = args.root.resolve()
    base_cfg = yaml.safe_load((root / args.base_config).read_text(encoding="utf-8"))
    log_root = root / args.log_root
    log_root.mkdir(parents=True, exist_ok=True)

    cfg_dir = root / "configs" / "_v4_pretrain_generated"
    cfg_paths = {
        d: _write_pretrain_config(
            base_cfg, d, cfg_dir,
            episodes=(args.episodes if args.episodes is not None
                      else DATASET_EPISODES.get(d, DATASET_EPISODES_DEFAULT)),
            episode_seconds=args.episode_seconds, threads=args.threads_per_run,
        )
        for d in args.datasets
    }

    jobs = [(d, s) for d in args.datasets for s in args.seeds]
    print(f"[v4_pretrain] launching {len(jobs)} jobs (parallel={args.parallel}) seeds={args.seeds}", flush=True)

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = {
            executor.submit(_run_one, d, s, root, args.python, cfg_paths[d], log_root, args.threads_per_run): (d, s)
            for d, s in jobs
        }
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            print(
                f"[done rc={r['returncode']}] dataset={r['dataset']} seed={r['seed']} "
                f"elapsed={r['elapsed_sec']} mtt={r['final_mtt']}",
                flush=True,
            )

    failures = [r for r in results if r.get("returncode", 0) != 0]
    if failures:
        print(f"[v4_pretrain] {len(failures)} pretrain runs FAILED; aborting before sprint", flush=True)
        for r in failures:
            print(f"  - {r['dataset']} seed={r['seed']} rc={r['returncode']}: {r['stdout_tail'][-300:]}", flush=True)
        sys.exit(1)

    best_per_dataset: dict[str, dict] = {}
    for d in args.datasets:
        best = _select_best(results, d, log_root)
        if best is None:
            print(f"[v4_pretrain] no usable seed for dataset {d}", flush=True)
            sys.exit(1)
        best_per_dataset[d] = {"chosen_seed": best["seed"], "final_mtt": best["final_mtt"]}
        print(f"[best] {d} -> seed{best['seed']} mtt={best['final_mtt']:.2f}", flush=True)

    summary = {
        "log_root": str(log_root),
        "datasets": list(args.datasets),
        "seeds_attempted": list(args.seeds),
        "best_per_dataset": best_per_dataset,
        "ckpts": sorted(str(p) for p in log_root.glob("plight_*/model.pt")),
        "all_results": results,
    }
    (log_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v4_pretrain] wrote {log_root / 'summary.json'}", flush=True)
    if not summary["ckpts"]:
        print("[v4_pretrain] no ckpts produced", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
