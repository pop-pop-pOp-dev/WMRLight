"""Run an official LibSignal baseline and emit our standard summary.json.

This wrapper is invoked by ``sprint_dispatcher.py`` for every (dataset, agent,
seed) baseline cell. It:

  * patches a per-dataset LibSignal workspace's ``configs/tsc/base.yml`` with
    the run's hyperparameters (episodes, steps, yellow_length, action_interval,
    learning_start, etc.) under a fcntl flock so concurrent jobs targeting the
    same workspace serialize cleanly,
  * shells out to LibSignal's ``run.py`` with the right CityFlow network cfg,
  * parses the resulting stdout (and the DTL log if available) for per-episode
    test travel time + the final ``Final Travel Time is X.XXXX`` line,
  * writes our standard ``summary.json`` (mtt/mth/mq/ar/pe/...) plus a
    ``episode_metrics.csv`` curve so downstream aggregators don't need to know
    LibSignal's directory layout.

The wrapper is intentionally minimal: no new agent code, no MTT massaging.
What LibSignal reports is what we record, which is exactly the user's
requirement (real, official baselines).
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
LIBSIGNAL_TEMPLATE = REPO_ROOT / ".external_LibSignal"


DATASET_NETWORK = {
    "jn3": "wmrl_jn3",
    "ny16x3": "wmrl_ny16x3",
    "nc24": "wmrl_nc24",
    "lsr10x10": "wmrl_lsr10x10",
    "hzbig": "wmrl_hzbig",
}


@contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def ensure_workspace(template: Path, workspace: Path) -> None:
    if workspace.exists():
        return
    workspace.parent.mkdir(parents=True, exist_ok=True)
    # Hardlink-recursive copy is cheap (~5MB) and fully isolated for config edits.
    shutil.copytree(
        template,
        workspace,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", "data", "final_result"),
    )
    # Re-attach data/ separately so wmrl_data symlink is preserved.
    (workspace / "data").mkdir(exist_ok=True)
    raw = template / "data" / "raw_data"
    if raw.exists():
        os.symlink(raw.resolve(), workspace / "data" / "raw_data")
    wmrl_data = template / "data" / "wmrl_data"
    if wmrl_data.exists():
        os.symlink(os.readlink(wmrl_data) if wmrl_data.is_symlink() else wmrl_data.resolve(),
                   workspace / "data" / "wmrl_data")


def patch_base_yaml(workspace: Path,
                    *,
                    episodes: int,
                    steps: int,
                    test_steps: int,
                    yellow_length: int,
                    action_interval: int,
                    learning_start: int,
                    save_rate: int,
                    test_when_train: bool) -> None:
    base_path = workspace / "configs" / "tsc" / "base.yml"
    with base_path.open("r") as f:
        base = yaml.safe_load(f)
    trainer = base.setdefault("trainer", {})
    trainer["episodes"] = int(episodes)
    trainer["steps"] = int(steps)
    trainer["test_steps"] = int(test_steps)
    trainer["yellow_length"] = int(yellow_length)
    trainer["action_interval"] = int(action_interval)
    trainer["learning_start"] = int(learning_start)
    trainer["test_when_train"] = bool(test_when_train)
    logger = base.setdefault("logger", {})
    logger["save_rate"] = int(save_rate)
    base.setdefault("world", {})["saveReplay"] = False
    with base_path.open("w") as f:
        yaml.safe_dump(base, f, sort_keys=False)


_FINAL_RE = re.compile(
    r"Final Travel Time is\s*([\d.\-eE]+)"
    r".*?mean rewards:\s*([\d.\-eE]+)"
    r".*?queue:\s*([\d.\-eE]+)"
    r".*?delay:\s*([\d.\-eE]+)"
    r".*?throughput:\s*([\d.\-eE]+)"
)
_TEST_RE = re.compile(
    r"Test step:\s*(\d+)/\d+,\s*travel time\s*:\s*([\d.\-eE]+)"
    r",\s*rewards:\s*([\d.\-eE]+)"
    r",\s*queue:\s*([\d.\-eE]+)"
    r",\s*delay:\s*([\d.\-eE]+)"
    r",\s*throughput:\s*([\d.\-eE]+)"
)
_TRAIN_RE = re.compile(
    r"episode:\s*(\d+)/\d+,\s*real avg travel time:\s*([\d.\-eE]+)"
)


def parse_stdout(stdout: str) -> dict:
    finals = _FINAL_RE.findall(stdout)
    tests = _TEST_RE.findall(stdout)
    trains = _TRAIN_RE.findall(stdout)
    final = None
    if finals:
        f = finals[-1]
        final = {
            "mtt": float(f[0]),
            "mean_reward": float(f[1]),
            "mq": float(f[2]),
            "delay": float(f[3]),
            "mth": float(f[4]),
        }
    test_curve = [
        {
            "episode": int(t[0]),
            "test_mtt": float(t[1]),
            "reward": float(t[2]),
            "queue": float(t[3]),
            "delay": float(t[4]),
            "throughput": float(t[5]),
        }
        for t in tests
    ]
    train_curve = [
        {"episode": int(t[0]), "train_mtt": float(t[1])}
        for t in trains
    ]
    return {"final": final, "test_curve": test_curve, "train_curve": train_curve}


def write_summary(out_dir: Path, parsed: dict, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    final = parsed["final"]
    if final is None:
        summary = {"mtt": None, "mth": None, "mq": None, "ar": None, "pe": None,
                   "episodes": 0, "reward_final": None, "status": "no_final_line"}
    else:
        # Use test_curve as the per-episode evaluation trajectory; fall back
        # to the single final result.
        test_mtt = [t["test_mtt"] for t in parsed["test_curve"]]
        if not test_mtt:
            test_mtt = [final["mtt"]]
        ar = float(np.trapz(np.asarray(test_mtt, dtype=np.float64))) * 1e-5
        pe = float(test_mtt[2]) if len(test_mtt) >= 3 else float(test_mtt[-1])
        summary = {
            "mtt": final["mtt"],
            "mth": final["mth"],
            "mq": final["mq"],
            "ar": ar,
            "pe": pe,
            "episodes": len(test_mtt),
            "reward_final": final["mean_reward"],
            "delay_final": final["delay"],
            "status": "ok",
        }
    summary.update({k: v for k, v in meta.items()})
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    csv_path = out_dir / "episode_metrics.csv"
    fieldnames = ["episode", "train_mtt", "test_mtt", "reward", "queue", "delay", "throughput"]
    train_by_ep = {t["episode"]: t for t in parsed["train_curve"]}
    test_by_ep = {t["episode"]: t for t in parsed["test_curve"]}
    eps = sorted(set(train_by_ep) | set(test_by_ep))
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in eps:
            row = {"episode": ep}
            t = train_by_ep.get(ep, {})
            te = test_by_ep.get(ep, {})
            row["train_mtt"] = t.get("train_mtt")
            row["test_mtt"] = te.get("test_mtt")
            row["reward"] = te.get("reward")
            row["queue"] = te.get("queue")
            row["delay"] = te.get("delay")
            row["throughput"] = te.get("throughput")
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True,
                        help="LibSignal agent name (maxpressure|fixedtime|dqn|colight|frap|presslight|mplight)")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_NETWORK.keys()))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--test_steps", type=int, default=3600)
    parser.add_argument("--action_interval", type=int, default=20)
    parser.add_argument("--yellow_length", type=int, default=3)
    parser.add_argument("--learning_start", type=int, default=300)
    parser.add_argument("--thread_num", type=int, default=4)
    parser.add_argument("--workspace_root", type=Path,
                        default=REPO_ROOT / ".libsignal_workspaces")
    parser.add_argument("--log_root", type=Path, required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--method", required=True,
                        help="Method tag stored in the summary (e.g. iql / colight)")
    parser.add_argument("--tag", default="default")
    parser.add_argument("--ngpu", default="0")
    parser.add_argument("--no_test_when_train", action="store_true")
    args = parser.parse_args()

    # Per-job workspace so we never serialize on a shared base.yml or .cfg.
    # Disk cost is ~1.3 MB per job (configs + symlinked data), trivial.
    workspace = (args.workspace_root / f"{args.dataset}__{args.run_name}").resolve()
    out_dir = (args.log_root / args.run_name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    args.workspace_root.mkdir(parents=True, exist_ok=True)

    # The clone step itself can race on st_mtime/inode allocation when many
    # workers spawn at once, so we keep a tiny lock just for the clone phase
    # and immediately release it before the LibSignal subprocess.
    clone_lock = args.workspace_root / "_clone.lock"
    with file_lock(clone_lock):
        ensure_workspace(LIBSIGNAL_TEMPLATE, workspace)
    patch_base_yaml(
        workspace,
        episodes=args.episodes,
        steps=args.steps,
        test_steps=args.test_steps,
        yellow_length=args.yellow_length,
        action_interval=args.action_interval,
        learning_start=args.learning_start,
        save_rate=10**9,
        test_when_train=not args.no_test_when_train,
    )

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(workspace))
    # Pin BLAS/OMP threads to 1 to avoid futex deadlocks when running 30+
    # PyTorch CPU jobs concurrently (FRAP/CoLight stalled at 100% CPU
    # otherwise).  CityFlow threading is governed by ``--thread_num``.
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"
    env["MKL_THREADING_LAYER"] = "GNU"
    cmd = [
        sys.executable,
        "run.py",
        "-a", args.agent,
        "-n", DATASET_NETWORK[args.dataset],
        "-d", "onfly",
        "--thread_num", str(args.thread_num),
        "--seed", str(args.seed),
        "--prefix", args.run_name,
        "--ngpu", str(args.ngpu),
        "--debug", "False",
    ]
    started = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(workspace),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.time() - started

    # Best-effort cleanup so we don't leak per-job workspaces (50+ jobs * 1.3MB
    # is fine, but it adds up across multiple sprints).
    try:
        shutil.rmtree(workspace, ignore_errors=True)
    except Exception:
        pass

    stdout = proc.stdout
    parsed = parse_stdout(stdout)
    meta = {
        "agent": args.agent,
        "dataset": args.dataset,
        "method": args.method,
        "tag": args.tag,
        "seed": args.seed,
        "episodes_requested": args.episodes,
        "steps": args.steps,
        "action_interval": args.action_interval,
        "yellow_length": args.yellow_length,
        "elapsed_sec": round(elapsed, 3),
        "returncode": proc.returncode,
        "framework": "libsignal_official",
    }
    write_summary(out_dir, parsed, meta)
    (out_dir / "stdout.log").write_text(stdout[-200_000:])
    print(stdout[-2000:])
    if parsed["final"] is None:
        print(f"[run_libsignal_baseline] WARNING: no Final Travel Time line parsed for {args.run_name}", file=sys.stderr)
        return proc.returncode if proc.returncode else 2
    print(f"[run_libsignal_baseline] {args.run_name}: mtt={parsed['final']['mtt']:.4f} elapsed={elapsed:.1f}s")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
