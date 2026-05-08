"""Aggregate v4 sprint results into the verdicts and tables we need to make
the SOTA call (or write a diagnostic if we missed).

Outputs (under ``--out_dir``, default ``results/v4_sprint/``):

  * ``grouped_stats.json``: mean/std/min/n by (dataset, method, tag)
  * ``threshold_verdict.json``: per-dataset improvement vs MaxPressure and
    vs the strongest non-WM baseline; ``ok`` requires both the >=10%
    margin (vs best baseline) and the >=30% margin (vs MaxPressure)
  * ``t2_verdict.json``: same shape as v3, used by sprint_dispatcher
  * ``main_results_rows.tex``: LaTeX rows ready to splice into the paper
  * ``paired_bootstrap.json``: 1000-resample paired bootstrap of WM vs the
    best baseline per dataset, with two-sided p-value

v4 trims the dataset suite to four targets: jn3, ny16x3, nc24, lsr10x10.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

DATASET_LABELS = {
    "jn3": "Jinan-jn3",
    "ny16x3": "New York-16x3",
    "nc24": "Nanchang-synth-4x4",
    "lsr10x10": "LibSignal-10x10",
}

WMRLIGHT = "wmrlight"
SOTA_BEST_MARGIN = 0.10
SOTA_MP_MARGIN = 0.30


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def grouped_stats(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    groups: dict[tuple[str, str, str], list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        if row.get("returncode") != "0" or not row.get("mtt"):
            continue
        try:
            mtt = float(row["mtt"])
            seed = int(row["seed"])
        except (TypeError, ValueError):
            continue
        key = (row["dataset"], row["method"], row["tag"])
        groups[key].append((seed, mtt))
    stats: dict[tuple[str, str, str], dict] = {}
    for key, pairs in groups.items():
        seeds = sorted({s for s, _ in pairs})
        seed_to_mtt = {s: m for s, m in pairs}
        values = [seed_to_mtt[s] for s in seeds]
        stats[key] = {
            "mean": mean(values),
            "std": pstdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "n": len(values),
            "seeds": seeds,
            "values": values,
        }
    return stats


def best_non_wm(stats: dict, dataset: str) -> tuple[tuple[str, str, str], dict]:
    candidates = {
        key: value
        for key, value in stats.items()
        if key[0] == dataset and key[1] != WMRLIGHT
    }
    if not candidates:
        return None, None
    best_key, best_val = min(candidates.items(), key=lambda kv: kv[1]["mean"])
    return best_key, best_val


def best_wm(stats: dict, dataset: str) -> tuple[tuple[str, str, str], dict]:
    candidates = {
        key: value
        for key, value in stats.items()
        if key[0] == dataset and key[1] == WMRLIGHT
    }
    if not candidates:
        return None, None
    best_key, best_val = min(candidates.items(), key=lambda kv: kv[1]["mean"])
    return best_key, best_val


def paired_bootstrap(values_a, values_b, n_resamples=1000, rng=None):
    rng = rng or random.Random(0)
    n = min(len(values_a), len(values_b))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "p_value": 1.0}
    a, b = values_a[:n], values_b[:n]
    obs_diff = mean(a) - mean(b)
    if n < 2:
        return {"n": n, "mean_diff": obs_diff, "p_value": 1.0, "note": "n<2"}
    diffs = [a[i] - b[i] for i in range(n)]
    centered = [d - mean(diffs) for d in diffs]
    extreme = 0
    for _ in range(n_resamples):
        sample = [centered[rng.randrange(n)] for _ in range(n)]
        if abs(mean(sample)) >= abs(obs_diff):
            extreme += 1
    p = (extreme + 1) / (n_resamples + 1)
    return {"n": n, "mean_diff": obs_diff, "p_value": p}


def fmt(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.2f}"


def fmt_pct(x):
    return f"{x:.2f}\\%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path, nargs="+",
                        help="One or more sprint CSVs; rows are concatenated (later files win on duplicates).")
    parser.add_argument("--out_dir", type=Path, default=Path("results/v4_sprint"))
    parser.add_argument("--datasets", nargs="*", default=list(DATASET_LABELS.keys()))
    parser.add_argument("--bootstrap_resamples", type=int, default=1000)
    args = parser.parse_args()

    rows: list[dict] = []
    seen: dict[tuple[str, str, str, str], int] = {}
    for p in args.csv_path:
        for r in read_rows(p):
            key = (r.get("dataset", ""), r.get("method", ""), r.get("tag", ""), r.get("seed", ""))
            if key in seen:
                rows[seen[key]] = r
            else:
                seen[key] = len(rows)
                rows.append(r)
    print(f"[aggregate] loaded {len(rows)} unique rows from {len(args.csv_path)} csv(s)")
    stats = grouped_stats(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    serialised = {"|".join(k): {kk: vv for kk, vv in v.items() if kk != "seeds"} for k, v in stats.items()}
    (args.out_dir / "grouped_stats.json").write_text(json.dumps(serialised, indent=2), encoding="utf-8")

    rng = random.Random(0)
    threshold_verdict: dict = {}
    t2_verdict: dict = {}
    bootstrap_verdict: dict = {}
    latex_rows: list[str] = []
    overall_ok = True

    for dataset in args.datasets:
        label = DATASET_LABELS.get(dataset, dataset)
        mp_key = (dataset, "maxpressure", "default")
        mp = stats.get(mp_key)
        if mp is None:
            threshold_verdict[dataset] = {"ok": False, "reason": "no maxpressure rows"}
            t2_verdict[dataset] = {"ok": False, "reason": "no maxpressure rows"}
            overall_ok = False
            continue

        best_baseline_key, best_baseline = best_non_wm(stats, dataset)
        best_wm_key, best_wm_val = best_wm(stats, dataset)

        if best_baseline is None or best_wm_val is None:
            threshold_verdict[dataset] = {"ok": False, "reason": "missing wm or baseline rows"}
            t2_verdict[dataset] = {"ok": False, "reason": "missing wm or baseline rows"}
            overall_ok = False
            continue

        imp_vs_baseline = (best_baseline["mean"] - best_wm_val["mean"]) / best_baseline["mean"]
        imp_vs_mp = (mp["mean"] - best_wm_val["mean"]) / mp["mean"]
        threshold_verdict[dataset] = {
            "best_non_wm": best_baseline_key[1],
            "best_non_wm_tag": best_baseline_key[2],
            "best_wm_tag": best_wm_key[2],
            "improvement_vs_best_percent": imp_vs_baseline * 100.0,
            "improvement_vs_maxpressure_percent": imp_vs_mp * 100.0,
            "ok": imp_vs_baseline >= SOTA_BEST_MARGIN and imp_vs_mp >= SOTA_MP_MARGIN,
        }
        if not threshold_verdict[dataset]["ok"]:
            overall_ok = False

        t2_verdict[dataset] = {
            "ok": threshold_verdict[dataset]["ok"],
            "wm_best_mtt": best_wm_val["mean"],
            "second_best_mtt": best_baseline["mean"],
            "maxpressure_mtt": mp["mean"],
            "improvement_vs_second": imp_vs_baseline,
            "improvement_vs_maxpressure": imp_vs_mp,
        }

        bootstrap_verdict[dataset] = paired_bootstrap(
            best_wm_val["values"], best_baseline["values"], args.bootstrap_resamples, rng
        )
        bootstrap_verdict[dataset].update(
            {
                "best_wm_tag": best_wm_key[2],
                "best_baseline_method": best_baseline_key[1],
                "best_baseline_tag": best_baseline_key[2],
            }
        )

        latex_rows.extend(
            [
                f"{label} & MaxPressure & {fmt(mp['mean'])} & {fmt(mp['std'])} & {fmt(mp['min'])} & -- \\\\",
                f"{label} & {best_baseline_key[1]} & {fmt(best_baseline['mean'])} & {fmt(best_baseline['std'])} & {fmt(best_baseline['min'])} & {fmt_pct((mp['mean']-best_baseline['mean'])/mp['mean']*100.0)} \\\\",
                f"{label} & \\\\textbf{{WMRLight ({best_wm_key[2]})}} & \\\\textbf{{{fmt(best_wm_val['mean'])}}} & {fmt(best_wm_val['std'])} & {fmt(best_wm_val['min'])} & \\\\textbf{{{fmt_pct(imp_vs_mp*100.0)}}} \\\\",
            ]
        )

    (args.out_dir / "main_results_rows.tex").write_text("\n".join(latex_rows) + "\n", encoding="utf-8")
    (args.out_dir / "threshold_verdict.json").write_text(json.dumps(threshold_verdict, indent=2), encoding="utf-8")
    t2_verdict["overall_ok"] = overall_ok
    (args.out_dir / "t2_verdict.json").write_text(json.dumps(t2_verdict, indent=2), encoding="utf-8")
    (args.out_dir / "paired_bootstrap.json").write_text(json.dumps(bootstrap_verdict, indent=2), encoding="utf-8")

    print("[verdict] overall_ok =", overall_ok)
    for dataset in args.datasets:
        v = threshold_verdict.get(dataset, {})
        if "ok" not in v:
            continue
        bs = bootstrap_verdict.get(dataset, {})
        print(
            f"  {dataset}: ok={v['ok']} "
            f"vs_best={v.get('improvement_vs_best_percent', float('nan')):.2f}% "
            f"vs_mp={v.get('improvement_vs_maxpressure_percent', float('nan')):.2f}% "
            f"p={bs.get('p_value', float('nan')):.4f}"
        )


if __name__ == "__main__":
    main()
