from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


DATASET_LABELS = {
    "jn3": "Jinan-jn3",
    "hz4x4_real": "Hangzhou-4x4-real",
    "ny16x3": "New York-16x3",
    "newyork": "New York-28x7",
}


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def grouped_stats(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        if row.get("returncode") != "0" or not row.get("mtt"):
            continue
        key = (row["dataset"], row["method"], row["tag"])
        groups[key].append(float(row["mtt"]))
    stats = {}
    for key, values in groups.items():
        stats[key] = {
            "mean": mean(values),
            "std": pstdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "n": len(values),
        }
    return stats


def best_non_wm(stats: dict, dataset: str) -> tuple[tuple[str, str], dict]:
    candidates = {
        key: value
        for key, value in stats.items()
        if key[0] == dataset and key[1] != "wmrlight"
    }
    return min(candidates.items(), key=lambda item: item[1]["mean"])


def best_wm(stats: dict, dataset: str) -> tuple[tuple[str, str], dict]:
    candidates = {
        key: value
        for key, value in stats.items()
        if key[0] == dataset and key[1] == "wmrlight"
    }
    return min(candidates.items(), key=lambda item: item[1]["mean"])


def fmt(x: float) -> str:
    return f"{x:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--out_dir", type=Path, default=Path("results/v2_sprint"))
    args = parser.parse_args()

    rows = read_rows(args.csv_path)
    stats = grouped_stats(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "grouped_stats.json").open("w", encoding="utf-8") as f:
        json.dump({"|".join(k): v for k, v in stats.items()}, f, indent=2)

    latex_rows = []
    verdict = {}
    for dataset in DATASET_LABELS:
        label = DATASET_LABELS[dataset]
        mp = stats[(dataset, "maxpressure", "default")]
        best_key, best = best_non_wm(stats, dataset)
        wm_key, wm = best_wm(stats, dataset)
        imp_mp = (mp["mean"] - wm["mean"]) / mp["mean"] * 100.0
        imp_best = (best["mean"] - wm["mean"]) / best["mean"] * 100.0
        verdict[dataset] = {
            "best_non_wm": best_key[1],
            "best_non_wm_tag": best_key[2],
            "best_wm_tag": wm_key[2],
            "improvement_vs_best_percent": imp_best,
            "improvement_vs_maxpressure_percent": imp_mp,
            "ok": imp_best >= 10.0 and imp_mp >= 30.0,
        }
        latex_rows.extend(
            [
                f"{label} & MaxPressure & {fmt(mp['mean'])} & {fmt(mp['std'])} & {fmt(mp['min'])} & -- \\\\",
                f"{label} & {best_key[1]} & {fmt(best['mean'])} & {fmt(best['std'])} & {fmt(best['min'])} & {fmt((mp['mean']-best['mean'])/mp['mean']*100.0)}\\% \\\\",
                f"{label} & \\\\textbf{{WMRLight ({wm_key[2]})}} & \\\\textbf{{{fmt(wm['mean'])}}} & {fmt(wm['std'])} & {fmt(wm['min'])} & \\\\textbf{{{fmt(imp_mp)}\\%}} \\\\",
            ]
        )
    (args.out_dir / "main_results_rows.tex").write_text("\n".join(latex_rows) + "\n", encoding="utf-8")
    with (args.out_dir / "threshold_verdict.json").open("w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
