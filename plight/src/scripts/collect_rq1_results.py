from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


PAPER_TABLE3 = {
    ("jn3", "colight"): {"paper_mtt": 498.36, "paper_mth": 7055.0, "paper_mq": 57.09, "paper_ar": 2.17556, "paper_pe": 1292.97},
    ("jn3", "mplight"): {"paper_mtt": 441.81, "paper_mth": 7087.0, "paper_mq": 46.95, "paper_ar": 1.49837, "paper_pe": 864.59},
    ("jn3", "attendlight"): {"paper_mtt": 416.49, "paper_mth": 7069.0, "paper_mq": 40.93, "paper_ar": 1.43734, "paper_pe": 540.25},
    ("jn3", "attentionlight"): {"paper_mtt": 374.97, "paper_mth": 7351.0, "paper_mq": 28.44, "paper_ar": 1.29838, "paper_pe": 575.54},
    ("jn3", "plight"): {"paper_mtt": 455.62, "paper_mth": 6894.0, "paper_mq": 46.19, "paper_ar": 2.04319, "paper_pe": 1328.57},
    ("jn3", "prlight"): {"paper_mtt": 375.67, "paper_mth": 7346.0, "paper_mq": 25.32, "paper_ar": 1.10052, "paper_pe": 381.96},
    ("hz3", "colight"): {"paper_mtt": 625.39, "paper_mth": 8131.0, "paper_mq": 35.24, "paper_ar": 2.55912, "paper_pe": 1735.63},
    ("hz3", "mplight"): {"paper_mtt": 576.13, "paper_mth": 8207.0, "paper_mq": 38.02, "paper_ar": 2.196235, "paper_pe": 1090.91},
    ("hz3", "attendlight"): {"paper_mtt": 570.62, "paper_mth": 8157.0, "paper_mq": 41.56, "paper_ar": 1.93544, "paper_pe": 757.53},
    ("hz3", "attentionlight"): {"paper_mtt": 497.81, "paper_mth": 8173.0, "paper_mq": 26.29, "paper_ar": 1.75715, "paper_pe": 1035.09},
    ("hz3", "plight"): {"paper_mtt": 646.92, "paper_mth": 8198.0, "paper_mq": 33.99, "paper_ar": 3.03232, "paper_pe": 1728.95},
    ("hz3", "prlight"): {"paper_mtt": 473.71, "paper_mth": 8238.0, "paper_mq": 22.17, "paper_ar": 1.40221, "paper_pe": 487.61},
}


def parse_run_name(name: str) -> tuple[str, str, int] | None:
    match = re.fullmatch(r"(.+?)_(jn3|hz3)_seed(\d+)_rq1", name)
    if match is None:
        return None
    method, dataset, seed = match.groups()
    return method, dataset, int(seed)


def read_rows(log_root: Path) -> list[dict]:
    rows = []
    for run_dir in sorted(log_root.iterdir()):
        if not run_dir.is_dir():
            continue
        parsed = parse_run_name(run_dir.name)
        if parsed is None:
            continue
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        method, dataset, seed = parsed
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "run": run_dir.name,
                "mtt": summary.get("mtt", ""),
                "mth": summary.get("mth", ""),
                "mq": summary.get("mq", ""),
                "ar": summary.get("ar", ""),
                "pe": summary.get("pe", ""),
                "train_mtt": summary.get("train_mtt", ""),
                "train_mth": summary.get("train_mth", ""),
                "train_mq": summary.get("train_mq", ""),
                "init_from_pool": summary.get("init_from_pool", ""),
                "init_source_idx": summary.get("init_source_idx", ""),
                "init_source_ckpt": summary.get("init_source_ckpt", ""),
                "sim_horizon": summary.get("sim_horizon", ""),
                "random_action_prob": summary.get("random_action_prob", ""),
                "similarity_window_steps": summary.get("similarity_window_steps", ""),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "method",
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
        "init_from_pool",
        "init_source_idx",
        "init_source_ckpt",
        "sim_horizon",
        "random_action_prob",
        "similarity_window_steps",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_paper_comparison(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "method",
        "seed",
        "mtt",
        "paper_mtt",
        "delta_mtt_vs_paper",
        "mth",
        "paper_mth",
        "delta_mth_vs_paper",
        "mq",
        "paper_mq",
        "delta_mq_vs_paper",
        "ar",
        "paper_ar",
        "delta_ar_vs_paper",
        "pe",
        "paper_pe",
        "delta_pe_vs_paper",
        "run",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            paper = PAPER_TABLE3.get((row["dataset"], row["method"]))
            if paper is None:
                continue
            out = {
                "dataset": row["dataset"],
                "method": row["method"],
                "seed": row["seed"],
                "run": row["run"],
            }
            for metric in ("mtt", "mth", "mq", "ar", "pe"):
                value = float(row[metric])
                paper_value = float(paper[f"paper_{metric}"])
                out[metric] = value
                out[f"paper_{metric}"] = paper_value
                out[f"delta_{metric}_vs_paper"] = value - paper_value
            writer.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()

    rows = read_rows(args.log_root)
    rows.sort(key=lambda r: (r["dataset"], r["method"], r["seed"]))
    write_csv(args.out_dir / "rq1_repro_results.csv", rows)
    write_paper_comparison(args.out_dir / "rq1_paper_vs_repro.csv", rows)
    print(f"wrote {len(rows)} rows to {args.out_dir}")


if __name__ == "__main__":
    main()
