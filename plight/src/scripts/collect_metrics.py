from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


def _read_summary(run_dir: Path):
    p = run_dir / "summary.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _collect_table3(log_roots: Iterable[Path], out_csv: Path) -> pd.DataFrame:
    rows = []
    for log_root in log_roots:
        if not log_root.exists():
            continue
        for run in sorted(log_root.glob("*")):
            if not run.is_dir():
                continue
            s = _read_summary(run)
            if s is None:
                continue
            rows.append({"log_root": str(log_root), "run": run.name, **s})
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def _plot_curve(log_roots: Iterable[Path], run_prefix: str, out_png: Path) -> None:
    plt.figure(figsize=(8, 4))
    found = False
    for log_root in log_roots:
        if not log_root.exists():
            continue
        for run in sorted(log_root.glob(f"{run_prefix}*")):
            csv_path = run / "metrics.csv"
            if not csv_path.exists():
                continue
            try:
                df = pd.read_csv(csv_path)
            except pd.errors.EmptyDataError:
                continue
            if df.empty or "episode" not in df.columns or "avg_travel_time" not in df.columns:
                continue
            label = f"{run.name} @ {log_root.name}"
            plt.plot(df["episode"], df["avg_travel_time"], label=label)
            found = True
    if not found:
        return
    plt.xlabel("Episode")
    plt.ylabel("Average travel time")
    plt.legend(fontsize=7)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def _paper_comparison(df: pd.DataFrame, out_csv: Path) -> None:
    # Paper PRLight metrics from MBRL.pdf Table 3.
    paper = {
        "jn3": {"mtt": 375.67, "pe": 381.96, "ar": 1.10052},
        "hz3": {"mtt": 473.71, "pe": 487.61, "ar": 1.40221},
        "newyork": {"mtt": 1054.69, "pe": 1188.67, "ar": 3.23941},
    }
    rows = []
    if df.empty:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        return

    # Keep PRLight runs only and group by dataset extracted from run name.
    pr = df[df["run"].str.startswith("prlight_")].copy()
    if pr.empty:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        return
    pr["dataset"] = pr["run"].str.extract(r"^prlight_([a-z0-9]+)_seed")

    for ds, ref in paper.items():
        cand = pr[pr["dataset"] == ds]
        if cand.empty:
            rows.append(
                {
                    "dataset": ds,
                    "paper_mtt": ref["mtt"],
                    "paper_pe": ref["pe"],
                    "paper_ar": ref["ar"],
                    "best_run": "",
                    "best_mtt": "",
                    "best_pe": "",
                    "best_ar": "",
                    "delta_mtt_vs_paper": "",
                    "delta_pe_vs_paper": "",
                    "delta_ar_vs_paper": "",
                }
            )
            continue
        # Prefer full runs (episodes >= 30) when available to avoid smoke runs.
        if "episodes" in cand.columns:
            full = cand[cand["episodes"] >= 30]
            if full.empty:
                rows.append(
                    {
                        "dataset": ds,
                        "paper_mtt": ref["mtt"],
                        "paper_pe": ref["pe"],
                        "paper_ar": ref["ar"],
                        "best_run": "",
                        "best_mtt": "",
                        "best_pe": "",
                        "best_ar": "",
                        "delta_mtt_vs_paper": "",
                        "delta_pe_vs_paper": "",
                        "delta_ar_vs_paper": "",
                    }
                )
                continue
            cand = full
        # For transfer efficiency we prioritize PE first, then MTT.
        cand = cand.sort_values(["pe", "mtt"], ascending=[True, True])
        best = cand.iloc[0]
        rows.append(
            {
                "dataset": ds,
                "paper_mtt": ref["mtt"],
                "paper_pe": ref["pe"],
                "paper_ar": ref["ar"],
                "best_run": best["run"],
                "best_mtt": float(best["mtt"]),
                "best_pe": float(best["pe"]),
                "best_ar": float(best["ar"]),
                "delta_mtt_vs_paper": float(best["mtt"]) - ref["mtt"],
                "delta_pe_vs_paper": float(best["pe"]) - ref["pe"],
                "delta_ar_vs_paper": float(best["ar"]) - ref["ar"],
            }
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_roots", type=str, default="logs,logs_stage2,logs_ablation")
    parser.add_argument("--result_root", type=Path, default=Path("results"))
    args = parser.parse_args()

    log_roots = [Path(x.strip()) for x in args.log_roots.split(",") if x.strip()]
    df = _collect_table3(log_roots, args.result_root / "table3_all_runs.csv")
    _paper_comparison(df, args.result_root / "paper_vs_current.csv")
    _plot_curve(log_roots, "prlight_jn3", args.result_root / "rq1_jn3.png")
    _plot_curve(log_roots, "prlight_hz3", args.result_root / "rq1_hz3.png")
    _plot_curve(log_roots, "prlight_newyork", args.result_root / "rq2_newyork.png")


if __name__ == "__main__":
    main()
