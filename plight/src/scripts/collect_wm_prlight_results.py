from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def parse_wm_run(name: str) -> tuple[str, int, str] | None:
    match = re.fullmatch(r"wm_prlight_(jn3|hz3)_seed(\d+)_(.+)", name)
    if match is None:
        return None
    dataset, seed, variant = match.groups()
    return dataset, int(seed), variant


def read_baselines(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_wm_rows(log_root: Path) -> list[dict]:
    rows = []
    for run_dir in sorted(log_root.iterdir()):
        if not run_dir.is_dir():
            continue
        parsed = parse_wm_run(run_dir.name)
        if parsed is None:
            continue
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        dataset, seed, variant = parsed
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset": dataset,
                "method": "wm_prlight",
                "variant": variant,
                "seed": seed,
                "run": run_dir.name,
                "mtt": summary["mtt"],
                "mth": summary["mth"],
                "mq": summary["mq"],
                "ar": summary["ar"],
                "pe": summary["pe"],
                "train_mtt": summary.get("train_mtt", ""),
                "train_mth": summary.get("train_mth", ""),
                "train_mq": summary.get("train_mq", ""),
                "init_source_idx": summary.get("init_source_idx", ""),
                "init_source_ckpt": summary.get("init_source_ckpt", ""),
                "sim_horizon": summary.get("sim_horizon", ""),
                "random_action_prob": summary.get("random_action_prob", ""),
            }
        )
    return rows


def best_baselines(rows: list[dict]) -> dict[tuple[str, str], dict]:
    best = {}
    metrics = {
        "mtt": min,
        "mq": min,
        "ar": min,
        "pe": min,
        "mth": max,
    }
    for dataset in sorted({row["dataset"] for row in rows}):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        for metric, reducer in metrics.items():
            values = [(float(row[metric]), row) for row in dataset_rows if row.get(metric) not in ("", None)]
            best[(dataset, metric)] = reducer(values, key=lambda x: x[0])[1]
    return best


def write_detail(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "method",
        "variant",
        "seed",
        "run",
        "mtt",
        "mth",
        "mq",
        "ar",
        "pe",
        "train_mtt",
        "train_mth",
        "train_mq",
        "init_source_idx",
        "init_source_ckpt",
        "sim_horizon",
        "random_action_prob",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_sota(path: Path, wm_rows: list[dict], baseline_rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    best = best_baselines(baseline_rows)
    fields = [
        "dataset",
        "variant",
        "seed",
        "mtt",
        "best_baseline_mtt",
        "best_baseline_mtt_method",
        "delta_mtt_vs_best",
        "mth",
        "best_baseline_mth",
        "best_baseline_mth_method",
        "delta_mth_vs_best",
        "mq",
        "best_baseline_mq",
        "best_baseline_mq_method",
        "delta_mq_vs_best",
        "ar",
        "best_baseline_ar",
        "best_baseline_ar_method",
        "delta_ar_vs_best",
        "pe",
        "best_baseline_pe",
        "best_baseline_pe_method",
        "delta_pe_vs_best",
        "sota_count",
    ]
    lower_better = {"mtt", "mq", "ar", "pe"}
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in wm_rows:
            out = {
                "dataset": row["dataset"],
                "variant": row["variant"],
                "seed": row["seed"],
            }
            sota_count = 0
            for metric in ("mtt", "mth", "mq", "ar", "pe"):
                value = float(row[metric])
                baseline = best[(row["dataset"], metric)]
                best_value = float(baseline[metric])
                delta = value - best_value
                is_sota = value <= best_value if metric in lower_better else value >= best_value
                sota_count += int(is_sota)
                out[metric] = value
                out[f"best_baseline_{metric}"] = best_value
                out[f"best_baseline_{metric}_method"] = baseline["method"]
                out[f"delta_{metric}_vs_best"] = delta
            out["sota_count"] = sota_count
            writer.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm_log_root", type=Path, required=True)
    parser.add_argument("--baseline_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()

    wm_rows = read_wm_rows(args.wm_log_root)
    baseline_rows = read_baselines(args.baseline_csv)
    wm_rows.sort(key=lambda r: (r["dataset"], r["variant"], r["seed"]))
    write_detail(args.out_dir / "wm_prlight_rq1_results.csv", wm_rows)
    write_sota(args.out_dir / "wm_prlight_rq1_sota_check.csv", wm_rows, baseline_rows)
    print(f"wrote {len(wm_rows)} WM rows to {args.out_dir}")


if __name__ == "__main__":
    main()
