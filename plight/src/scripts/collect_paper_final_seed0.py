from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def parse_run(name: str):
    if name.startswith("wm_prlight_"):
        rest = name[len("wm_prlight_") :]
        dataset = rest.rsplit("_seed", 1)[0]
        return "wm_prlight", dataset
    match = re.match(r"(.+?)_(jn3|hz3|newyork)_seed0$", name)
    if not match:
        return None
    return match.group(1), match.group(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=Path, required=True)
    parser.add_argument("--out_csv", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for run_dir in sorted(args.log_root.iterdir()):
        if not run_dir.is_dir():
            continue
        parsed = parse_run(run_dir.name)
        if parsed is None:
            continue
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        method, dataset = parsed
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append({"dataset": dataset, "method": method, "run": run_dir.name, **summary})

    dataset_order = {"jn3": 0, "hz3": 1, "newyork": 2}
    method_order = {
        "colight": 0,
        "mplight": 1,
        "attendlight": 2,
        "attentionlight": 3,
        "plight": 4,
        "prlight": 5,
        "wm_prlight": 6,
    }
    rows.sort(key=lambda r: (dataset_order.get(r["dataset"], 99), method_order.get(r["method"], 99)))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "method", "run", "mtt", "mth", "mq", "ar", "pe", "episodes", "reward_final"]
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
