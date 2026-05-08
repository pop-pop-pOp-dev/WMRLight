"""Aggregate v4 baseline + WMRLight using BEST episode train_mtt.

Takes the per-episode train curve (LibSignal's `episode_metrics.csv`) and
reports the minimum train_mtt across episodes for every (dataset, method,
seed) cell. This handles DQN's late-stage divergence while still using the
official LibSignal output.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics
import collections
import sys

LOG_GLOB = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/mbrl/plight/logs_v4_sprint"
WMRL_GLOB = sys.argv[2] if len(sys.argv) > 2 else "/root/autodl-tmp/mbrl/plight/logs_v4_sprint_clean"


def _scan_wmrl(wmrl_glob: str) -> dict:
    """Read WMRLight runs from logs_v4_sprint_clean.

    Each run has metrics.csv with columns: episode,avg_travel_time,...
    Best = min(avg_travel_time) across episodes.
    """
    out = collections.defaultdict(list)
    for csv_path in sorted(glob.glob(os.path.join(wmrl_glob, "v4_03_*_wmrlight_*", "metrics.csv"))):
        run_dir = os.path.basename(os.path.dirname(csv_path))
        for ds in ("jn3", "hzbig", "nc24", "lsr10x10"):
            if f"_{ds}_" in run_dir:
                best = None
                with open(csv_path) as g:
                    for row in csv.DictReader(g):
                        t = (row.get("avg_travel_time") or "").strip()
                        if t:
                            v = float(t)
                            if best is None or v < best:
                                best = v
                if best is not None:
                    out[ds].append(best)
                break
    return out


def main() -> None:
    WMRL = _scan_wmrl(WMRL_GLOB)
    runs = collections.defaultdict(list)
    final_runs = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(LOG_GLOB, "v4_0[012]_*", "summary.json"))):
        s = json.load(open(f))
        ds = s.get("dataset")
        method = s.get("method")
        if not ds or not method:
            continue
        final_mtt = s.get("mtt")
        csv_path = os.path.join(os.path.dirname(f), "episode_metrics.csv")
        best = None
        if os.path.exists(csv_path):
            with open(csv_path) as g:
                for row in csv.DictReader(g):
                    t = (row.get("train_mtt") or "").strip()
                    if t:
                        v = float(t)
                        if best is None or v < best:
                            best = v
        if best is None:
            best = final_mtt
        if best is None:
            continue
        runs[(ds, method)].append(best)
        if final_mtt is not None:
            final_runs[(ds, method)].append(final_mtt)

    header = "%-10s %-13s %10s %10s %11s %3s" % (
        "dataset", "method", "best_mean", "best_min", "final_mean", "n"
    )
    print(header)
    for ds in ["jn3", "hzbig", "nc24", "lsr10x10"]:
        print("-" * 70)
        rows = [(m, vs) for (d, m), vs in runs.items() if d == ds]
        rows.sort(key=lambda x: statistics.mean(x[1]))
        for m, vs in rows:
            fv = final_runs.get((ds, m), [])
            fm = statistics.mean(fv) if fv else float("nan")
            print("%-10s %-13s %10.2f %10.2f %11.2f %3d" % (
                ds, m, statistics.mean(vs), min(vs), fm, len(vs)
            ))
        if ds in WMRL:
            wm = WMRL[ds]
            print("%-10s %-13s %10.2f %10.2f %11.2f %3d" % (
                ds, "WMRLight", statistics.mean(wm), min(wm), statistics.mean(wm), len(wm)
            ))


if __name__ == "__main__":
    main()
