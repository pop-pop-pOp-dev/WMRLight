from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import yaml


DATASETS = ("jn3", "hzbig", "nc24", "lsr10x10")
SMALL_DATASETS = {"jn3"}
LARGE_DATASETS = {"lsr10x10"}
# Six official LibSignal baselines (replaces the v3 reimplementation suite).
BASELINE_METHODS = ("maxpressure", "iql", "frap", "colight", "presslight", "mplight")
WMRLIGHT_METHOD = "wmrlight"

# Map our method label -> LibSignal agent name (run via run_libsignal_baseline.py).
LIBSIGNAL_AGENT = {
    "maxpressure": "maxpressure",
    "iql": "dqn",
    "frap": "frap",
    "colight": "colight",
    "presslight": "presslight",
    "mplight": "mplight",
}

# Per-dataset LibSignal training budget. Episode steps are 3600 to match the
# 1-hour sprint protocol used by WMRLight (``base.yaml: episode_seconds=3600``).
# Episode counts halved relative to the 1800-second variant so total wall-clock
# stays in the same ~3-5h envelope on a 80-core remote.
LIBSIGNAL_EPISODES = {
    "jn3": 100,
    "hzbig": 80,
    "nc24": 80,
    "lsr10x10": 25,
}
LIBSIGNAL_STEPS = 3600
LIBSIGNAL_TEST_STEPS = 3600
# CityFlow threads per LibSignal job. Multi-server max-throughput config.
# A=80c, B=128c, C=208c -- with 3 (datasets) * 3 (agents) * 3 (seeds) = 9 jobs
# per (server, wave) cell, thread=4..8 keeps every core busy without
# oversubscribing.
LIBSIGNAL_THREADS = {
    "jn3": 4,
    "hzbig": 4,
    "nc24": 4,
    "lsr10x10": 8,
}


@dataclass(frozen=True)
class Job:
    wave: int
    method: str
    dataset: str
    seed: int
    tag: str = "default"
    extra: tuple[str, ...] = field(default_factory=tuple)

    @property
    def run_name(self) -> str:
        return f"v4_{self.wave:02d}_{self.dataset}_{self.method}_{self.tag}_seed{self.seed}"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_target_config(
    base_cfg: dict,
    dataset: str,
    output_dir: Path,
    threads: int,
    preserve_runtime: bool,
) -> Path:
    cfg = json.loads(json.dumps(base_cfg))
    cfg["env"]["cityflow_threads"] = int(threads)
    if not preserve_runtime:
        cfg["env"]["episode_seconds"] = 3600
    cfg.setdefault("train", {})
    if not preserve_runtime:
        if dataset == "jn3":
            cfg["train"]["episodes"] = 10
        elif dataset == "hzbig":
            cfg["train"]["episodes"] = 40
        elif dataset == "lsr10x10":
            cfg["train"]["episodes"] = 15
        else:
            cfg["train"]["episodes"] = 15
        cfg["train"]["warmup_size"] = 1000
    cfg["train"]["eval_episodes"] = 1
    cfg["train"]["epsilon_decay_episodes"] = max(8, int(cfg["train"]["episodes"]) - 5)
    cfg.setdefault("wm", {})
    cfg["wm"].setdefault("enabled", True)
    cfg["wm"].setdefault("mve_horizon", 0)
    cfg["wm"].setdefault("reward_loss_coef", 0.1)
    cfg["wm"].setdefault("latent_consistency_coef", 0.1)
    cfg["wm"].setdefault("bc_loss_coef", 0.5)
    cfg["wm"].setdefault("bc_margin", 0.0)
    cfg["wm"].setdefault("bc_start_after_episode", 0)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"sprint_{dataset}_t{threads}.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def discover_source_ckpts(root: Path) -> list[str]:
    """Return the v4 source pool. Reads ONLY logs_v4_pretrain/.

    Hangzhou domains were dropped in v4. The pool now consists of Jinan
    sources plus the NYC small-scale teacher (ny16x3) so that NYC targets
    receive a topologically aligned guide and avoid the v3 OOD failure mode.
    """
    pretrain_dir = root / "logs_v4_pretrain"
    if not pretrain_dir.exists():
        raise FileNotFoundError(
            f"v4 pretrain directory missing: {pretrain_dir}. "
            "Run `python -m src.scripts.run_v4_pretrain` first."
        )
    ckpts = sorted(str(p) for p in pretrain_dir.glob("plight_*/model.pt"))
    if not ckpts:
        raise FileNotFoundError(
            f"No PLight source ckpts in {pretrain_dir}. "
            "Run `python -m src.scripts.run_v4_pretrain` first."
        )
    return ckpts


def build_jobs(seeds: Iterable[int], include_iterations: bool) -> list[Job]:
    """Build wave 0-3 jobs (no Wave 4 grid in v4).

    v4 relies on per-domain scale-adaptive WM/BC defaults applied inside
    ``run_prlight`` (driven by ``env.num_agents``), so the previous Wave 4
    sweep is skipped. ``include_iterations`` is preserved as a no-op for
    backward CLI compatibility.
    """
    del include_iterations  # unused in v4
    seeds = list(seeds)
    jobs: list[Job] = []
    for dataset in DATASETS:
        for seed in seeds:
            # Wave 0: rule-based (LibSignal MaxPressure)
            jobs.append(Job(0, "maxpressure", dataset, seed))
            # Wave 1: vanilla / phase-aware RL (LibSignal DQN, FRAP)
            for method in ("iql", "frap"):
                jobs.append(Job(1, method, dataset, seed))
            # Wave 2: pressure / graph RL (LibSignal CoLight, PressLight, MPLight)
            for method in ("colight", "presslight", "mplight"):
                jobs.append(Job(2, method, dataset, seed))
            # Wave 3: our method
            jobs.append(Job(3, WMRLIGHT_METHOD, dataset, seed, "wm_main"))
    return jobs


def command_for_job(
    job: Job,
    python_bin: str,
    config_path: Path,
    log_root: Path,
    source_ckpts: list[str],
) -> list[str]:
    if job.method == WMRLIGHT_METHOD:
        cmd = [
            python_bin, "-m",
            "src.scripts.run_prlight",
            "--dataset", job.dataset,
            "--source_ckpts", *source_ckpts,
            "--config", str(config_path),
            "--log_root", str(log_root),
            "--seed", str(job.seed),
            "--eval_dataset", job.dataset,
            "--eval_seed", str(job.seed),
            "--run_name", job.run_name,
            "--similarity_mode", "learned",
            "--random_action_prob", "0.05",
            "--wm_mve_horizon", "0",
        ]
        cmd += list(job.extra)
        return cmd
    if job.method in LIBSIGNAL_AGENT:
        episodes = LIBSIGNAL_EPISODES.get(job.dataset, 30)
        threads = LIBSIGNAL_THREADS.get(job.dataset, 4)
        return [
            python_bin, "-m",
            "src.scripts.run_libsignal_baseline",
            "--agent", LIBSIGNAL_AGENT[job.method],
            "--dataset", job.dataset,
            "--seed", str(job.seed),
            "--episodes", str(episodes),
            "--steps", str(LIBSIGNAL_STEPS),
            "--test_steps", str(LIBSIGNAL_TEST_STEPS),
            "--action_interval", "20",
            "--yellow_length", "3",
            "--learning_start", "300",
            "--thread_num", str(threads),
            "--log_root", str(log_root),
            "--run_name", job.run_name,
            "--method", job.method,
            "--tag", job.tag,
            "--ngpu", "0",
            "--no_test_when_train",
        ]
    # Legacy fallback (e.g. in-house plight) - retained for ablation runs.
    return [
        python_bin, "-m",
        "src.scripts.run_baseline",
        "--method", job.method,
        "--dataset", job.dataset,
        "--config", str(config_path),
        "--log_root", str(log_root),
        "--seed", str(job.seed),
        "--eval_dataset", job.dataset,
        "--eval_seed", str(job.seed),
        "--run_name", job.run_name,
    ]


def run_one(
    job: Job,
    root: Path,
    python_bin: str,
    config_path: Path,
    log_root: Path,
    source_ckpts: list[str],
    threads_per_run: int,
) -> dict:
    env = os.environ.copy()
    env["CITYFLOW_NUM_THREADS"] = str(threads_per_run)
    cmd = command_for_job(job, python_bin, config_path, log_root, source_ckpts)
    started = time.time()
    proc = subprocess.run(
        cmd,
        cwd=root,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.time() - started
    summary_path = log_root / job.run_name / "summary.json"
    summary = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
    return {
        "wave": job.wave,
        "dataset": job.dataset,
        "method": job.method,
        "tag": job.tag,
        "seed": job.seed,
        "run_name": job.run_name,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 3),
        "mtt": summary.get("mtt"),
        "mth": summary.get("mth"),
        "mq": summary.get("mq"),
        "ar": summary.get("ar"),
        "pe": summary.get("pe"),
        "stdout_tail": proc.stdout[-2000:],
    }


def write_results(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "wave",
        "dataset",
        "method",
        "tag",
        "seed",
        "run_name",
        "returncode",
        "elapsed_sec",
        "mtt",
        "mth",
        "mq",
        "ar",
        "pe",
        "stdout_tail",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def check_t2(rows: list[dict]) -> dict:
    ok = True
    details = {}
    for dataset in DATASETS:
        finished = [
            r
            for r in rows
            if r["dataset"] == dataset and r["returncode"] == 0 and r["mtt"] is not None
        ]
        if not finished:
            details[dataset] = {"ok": False, "reason": "no successful rows"}
            ok = False
            continue
        best_by_method = {}
        for r in finished:
            key = (r["method"], r["tag"])
            best_by_method[key] = min(float(r["mtt"]), best_by_method.get(key, float("inf")))
        wm_values = [v for (method, _), v in best_by_method.items() if method == WMRLIGHT_METHOD]
        if not wm_values:
            details[dataset] = {"ok": False, "reason": "no WMRLight rows"}
            ok = False
            continue
        wm = min(wm_values)
        non_wm = [v for (method, _), v in best_by_method.items() if method != WMRLIGHT_METHOD]
        second = min(non_wm) if non_wm else float("inf")
        maxpressure = min(
            v for (method, _), v in best_by_method.items() if method == "maxpressure"
        )
        improvement_second = (second - wm) / max(second, 1e-9)
        improvement_mp = (maxpressure - wm) / max(maxpressure, 1e-9)
        dataset_ok = improvement_second >= 0.10 and improvement_mp >= 0.30
        ok = ok and dataset_ok
        details[dataset] = {
            "ok": dataset_ok,
            "wm_best_mtt": wm,
            "second_best_mtt": second,
            "maxpressure_mtt": maxpressure,
            "improvement_vs_second": improvement_second,
            "improvement_vs_maxpressure": improvement_mp,
        }
    details["overall_ok"] = ok
    return details


def _run_wave(
    wave_jobs: list[Job],
    *,
    root: Path,
    base_cfg: dict,
    config_dir: Path,
    args,
    log_root: Path,
    source_ckpts: list[str],
    workers: int,
    rows: list[dict],
    out_path: Path,
    deadline: float | None,
) -> bool:
    """Run a single wave's jobs in parallel. Returns False if deadline passed."""
    if not wave_jobs:
        return True
    wave = wave_jobs[0].wave
    print(f"[wave {wave}] launching {len(wave_jobs)} jobs with max_workers={workers}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for job in wave_jobs:
            config_path = write_target_config(
                base_cfg,
                dataset=job.dataset,
                output_dir=config_dir,
                threads=args.threads_per_run,
                preserve_runtime=args.preserve_config_runtime,
            )
            fut = executor.submit(
                run_one,
                job,
                root,
                args.python,
                config_path,
                log_root,
                source_ckpts,
                args.threads_per_run,
            )
            futures[fut] = job
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(
                f"[done] wave={row['wave']} dataset={row['dataset']} method={row['method']} "
                f"tag={row['tag']} seed={row['seed']} rc={row['returncode']} mtt={row['mtt']}",
                flush=True,
            )
            write_results(out_path, rows)
            if deadline is not None and time.time() > deadline:
                print("[deadline] runtime budget exceeded; cancelling remaining futures in this wave", flush=True)
                for f in futures:
                    f.cancel()
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--base_config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--log_root", type=Path, default=Path("logs_v3_sprint"))
    parser.add_argument("--out", type=Path, default=Path("results/v3_sprint/sprint_results.csv"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--threads_per_run", type=int, default=8)
    parser.add_argument("--max_workers", type=int, default=None)
    parser.add_argument("--include_iterations", action="store_true")
    parser.add_argument("--preserve_config_runtime", action="store_true")
    parser.add_argument("--max_wave", type=int, default=None)
    parser.add_argument("--min_wave", type=int, default=None,
                        help="Skip waves below this index (useful for resuming wave 3 after baselines finished).")
    parser.add_argument("--max_runtime_h", type=float, default=None,
                        help="Soft wall-clock budget in hours. New waves stop launching once exceeded.")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Restrict to a subset of datasets (e.g. 'lsr10x10').")
    args = parser.parse_args()

    root = args.root.resolve()
    base_cfg = load_yaml(root / args.base_config)
    config_dir = root / "configs" / "_v3_sprint_generated"

    max_wave = int(args.max_wave) if args.max_wave is not None else 3
    min_wave = int(args.min_wave) if args.min_wave is not None else 0
    needs_wmrl = (max_wave >= 3) and (min_wave <= 3)
    if needs_wmrl:
        source_ckpts = discover_source_ckpts(root)
        print(f"[source-pool] {len(source_ckpts)} ckpts: {[Path(p).parent.name for p in source_ckpts]}", flush=True)
    else:
        source_ckpts = []
        print("[source-pool] skipped (only baseline waves requested)", flush=True)

    workers = args.max_workers or max(1, (os.cpu_count() or 8) // int(args.threads_per_run))
    log_root = root / args.log_root
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    deadline = (started + args.max_runtime_h * 3600) if args.max_runtime_h else None
    rows: list[dict] = []

    jobs = build_jobs(args.seeds, args.include_iterations)
    if args.max_wave is not None:
        jobs = [job for job in jobs if job.wave <= int(args.max_wave)]
    if args.min_wave is not None:
        jobs = [job for job in jobs if job.wave >= int(args.min_wave)]
    if args.datasets:
        wanted = set(args.datasets)
        jobs = [job for job in jobs if job.dataset in wanted]

    common_kwargs = dict(
        root=root, base_cfg=base_cfg, config_dir=config_dir, args=args,
        log_root=log_root, source_ckpts=source_ckpts, workers=workers,
        rows=rows, out_path=out_path, deadline=deadline,
    )

    waves_done = True
    for wave in sorted({job.wave for job in jobs}):
        if deadline is not None and time.time() > deadline:
            print(f"[deadline] skipping wave {wave}+; runtime budget hit", flush=True)
            waves_done = False
            break
        wave_jobs = [job for job in jobs if job.wave == wave]
        if not _run_wave(wave_jobs, **common_kwargs):
            waves_done = False
            break

    verdict = check_t2(rows)
    verdict_path = out_path.parent / "t2_verdict.json"
    verdict_path.parent.mkdir(parents=True, exist_ok=True)
    with verdict_path.open("w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
    print(json.dumps(verdict, indent=2), flush=True)
    print(f"[sprint] total wall-clock: {(time.time()-started)/3600:.2f}h, rows: {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
