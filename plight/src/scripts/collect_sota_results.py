from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def parse_run(name: str):
    parts = name.split("__")
    if len(parts) < 4:
        return None
    dataset, method, stage, seed_part = parts[:4]
    if not seed_part.startswith("seed"):
        return None
    try:
        seed = int(seed_part[len("seed") :])
    except ValueError:
        return None
    variant = parts[4] if len(parts) > 4 else method
    return {
        "dataset": dataset,
        "method": method,
        "stage": stage,
        "seed": seed,
        "variant": variant,
    }


def read_rows(log_root: Path):
    rows = []
    for run_dir in sorted(log_root.iterdir()):
        if not run_dir.is_dir():
            continue
        meta = parse_run(run_dir.name)
        if meta is None:
            continue
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append({"run": run_dir.name, **meta, **summary})
    return rows


def write_detail(rows, out_path: Path) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "dataset",
        "method",
        "variant",
        "stage",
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
    ]
    fields = preferred + [field for field in fields if field not in preferred]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return sum(values) / len(values)


def std(values):
    if len(values) <= 1:
        return 0.0
    mu = mean(values)
    return (sum((x - mu) ** 2 for x in values) / (len(values) - 1)) ** 0.5


def write_summary(rows, out_path: Path) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["method"], row["variant"], row["stage"])].append(row)

    summary_rows = []
    for (dataset, method, variant, stage), group in sorted(groups.items()):
        mtt = [float(row["mtt"]) for row in group]
        mth = [float(row["mth"]) for row in group]
        mq = [float(row["mq"]) for row in group]
        pe = [float(row["pe"]) for row in group]
        ar = [float(row["ar"]) for row in group]
        summary_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "variant": variant,
                "stage": stage,
                "n": len(group),
                "seeds": " ".join(str(row["seed"]) for row in sorted(group, key=lambda x: x["seed"])),
                "mtt_mean": mean(mtt),
                "mtt_std": std(mtt),
                "mth_mean": mean(mth),
                "mth_std": std(mth),
                "mq_mean": mean(mq),
                "mq_std": std(mq),
                "pe_mean": mean(pe),
                "pe_std": std(pe),
                "ar_mean": mean(ar),
                "ar_std": std(ar),
            }
        )

    fields = [
        "dataset",
        "method",
        "variant",
        "stage",
        "n",
        "seeds",
        "mtt_mean",
        "mtt_std",
        "mth_mean",
        "mth_std",
        "mq_mean",
        "mq_std",
        "pe_mean",
        "pe_std",
        "ar_mean",
        "ar_std",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("results/sota_protocol"))
    args = parser.parse_args()

    rows = read_rows(args.log_root)
    write_detail(rows, args.out_dir / "detail.csv")
    write_summary(rows, args.out_dir / "summary.csv")
    print(f"wrote {len(rows)} rows to {args.out_dir}")


if __name__ == "__main__":
    main()
