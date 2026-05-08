from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_LOCAL_ROOTS = (
    "logs_multiseed_baselines",
    "logs_wm_prlight_multiseed",
    "logs_rq2_newyork",
)
DEFAULT_REMOTE_ROOTS = ("logs_rq2_newyork_remote",)
DEFAULT_REMOTE = "root@region-9.autodl.pro"
DEFAULT_REMOTE_PORT = 17286
DEFAULT_PROJECT_ROOT = Path("/root/autodl-tmp/mbrl/plight")
DEFAULT_REMOTE_PYTHON = "/root/autodl-tmp/venv/bin/python"
DEFAULT_INTERVAL_SECONDS = 300
TARGET_EPISODES = 30


def _metric(data: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in data:
            return data[name]
    return None


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _last_metric(path: Path) -> tuple[int, dict[str, Any] | None]:
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
    except Exception:
        return 0, None
    if not lines:
        return 0, None
    try:
        return len(lines), json.loads(lines[-1])
    except Exception:
        return len(lines), None


def _interesting_run(name: str) -> bool:
    lowered = name.lower()
    keys = ("newyork", "hz3", "jn3", "multiseed", "prlight", "colight")
    return any(key in lowered for key in keys)


def collect_logs(project_root: Path, roots: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root_name in roots:
        root = project_root / root_name
        if not root.exists():
            continue
        for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            if not _interesting_run(run_dir.name):
                continue
            summary_path = run_dir / "summary.json"
            metrics_path = run_dir / "metrics.jsonl"
            row: dict[str, Any] = {
                "root": root_name,
                "run": run_dir.name,
                "status": "STARTED",
                "episodes": 0,
                "target_episodes": TARGET_EPISODES,
                "mtt": None,
                "mq": None,
                "pe": None,
                "reward": None,
            }
            summary = _read_json(summary_path) if summary_path.exists() else None
            if summary is not None:
                row.update(
                    {
                        "status": "DONE",
                        "episodes": TARGET_EPISODES,
                        "mtt": _metric(summary, "mtt", "mean_travel_time"),
                        "mq": _metric(summary, "mq", "mean_queue"),
                        "pe": _metric(summary, "pe"),
                        "reward": _metric(summary, "reward", "ar"),
                    }
                )
            elif metrics_path.exists():
                episodes, last = _last_metric(metrics_path)
                row["status"] = "RUNNING"
                row["episodes"] = episodes
                if last:
                    row.update(
                        {
                            "mtt": _metric(last, "mtt", "mean_travel_time"),
                            "mq": _metric(last, "mq", "mean_queue"),
                            "pe": _metric(last, "pe"),
                            "reward": _metric(last, "reward", "ar"),
                        }
                    )
            rows.append(row)
    return rows


def collect_processes(project_root: Path) -> list[dict[str, Any]]:
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid,etime,pcpu,pmem,cmd"], text=True
        )
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    for line in output.splitlines()[1:]:
        lowered = line.lower()
        if "src.scripts.run_" not in lowered:
            continue
        if not any(key in lowered for key in ("newyork", "hz3", "jn3")):
            continue
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, elapsed, pcpu, pmem, cmd = parts
        rows.append(
            {
                "pid": pid,
                "elapsed": elapsed,
                "cpu": pcpu,
                "mem": pmem,
                "cmd": cmd.replace(str(project_root), ".")[:180],
            }
        )
    return rows


def collect_snapshot(project_root: Path, roots: tuple[str, ...], host: str) -> dict[str, Any]:
    return {
        "host": host,
        "time": datetime.now().isoformat(timespec="seconds"),
        "logs": collect_logs(project_root, roots),
        "processes": collect_processes(project_root),
    }


def collect_remote(args: argparse.Namespace) -> dict[str, Any] | None:
    command = [
        "ssh",
        "-p",
        str(args.remote_port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        args.remote,
        (
            f"cd {args.remote_project_root} && "
            f"PYTHONPATH={args.remote_project_root} {args.remote_python} "
            "-m src.scripts.monitor_experiment_progress "
            "--once --no-remote --json "
            f"--project-root {args.remote_project_root} "
            "--roots " + " ".join(args.remote_roots)
        ),
    ]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
        return json.loads(output)
    except Exception as exc:
        return {
            "host": f"remote:{args.remote}",
            "time": datetime.now().isoformat(timespec="seconds"),
            "logs": [],
            "processes": [],
            "error": str(exc),
        }


def print_snapshot(snapshot: dict[str, Any]) -> None:
    print(f"\n[{snapshot['time']}] {snapshot['host']}")
    if snapshot.get("error"):
        print(f"  ERROR: {snapshot['error']}")
        return

    logs = snapshot.get("logs", [])
    if logs:
        print("  Runs:")
        for row in logs:
            ep = f"{row['episodes']}/{row['target_episodes']}"
            print(
                "  "
                f"{row['status']:<8} {ep:<6} {row['root']}/{row['run']} "
                f"mtt={_fmt(row['mtt'])} mq={_fmt(row['mq'])} "
                f"pe={_fmt(row['pe'])} reward={_fmt(row['reward'])}"
            )
    else:
        print("  Runs: none")

    processes = snapshot.get("processes", [])
    if processes:
        print("  Processes:")
        for proc in processes:
            print(
                "  "
                f"pid={proc['pid']} elapsed={proc['elapsed']} "
                f"cpu={proc['cpu']} mem={proc['mem']} {proc['cmd']}"
            )
    else:
        print("  Processes: none")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--roots", nargs="+", default=list(DEFAULT_LOCAL_ROOTS))
    parser.add_argument("--remote-roots", nargs="+", default=list(DEFAULT_REMOTE_ROOTS))
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-remote", action="store_true")
    parser.add_argument("--remote", default=DEFAULT_REMOTE)
    parser.add_argument("--remote-port", type=int, default=DEFAULT_REMOTE_PORT)
    parser.add_argument("--remote-project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--remote-python", default=DEFAULT_REMOTE_PYTHON)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    while True:
        snapshots = [
            collect_snapshot(
                args.project_root,
                tuple(args.roots),
                host=os.uname().nodename,
            )
        ]
        if not args.no_remote:
            remote = collect_remote(args)
            if remote is not None:
                snapshots.append(remote)

        if args.json:
            print(json.dumps(snapshots[0] if args.no_remote else snapshots))
        else:
            print("\033[2J\033[H", end="")
            print("Experiment progress monitor")
            print(f"Refresh interval: {args.interval}s")
            for snapshot in snapshots:
                print_snapshot(snapshot)

        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
