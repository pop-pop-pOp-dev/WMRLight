from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load_curves(run_dirs: list[Path], metric: str) -> list[pd.Series]:
    curves: list[pd.Series] = []
    for run_dir in run_dirs:
        csv_path = run_dir / "metrics.csv"
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            continue
        if df.empty or metric not in df.columns or "episode" not in df.columns:
            continue
        if int(df["episode"].max()) < 30:
            continue
        curve = df.sort_values("episode").set_index("episode")[metric].astype(float)
        curves.append(curve)
    return curves


def _plot_group(
    groups: dict[str, list[Path]],
    metric: str,
    ylabel: str,
    title: str,
    out_png: Path,
) -> None:
    plt.figure(figsize=(8, 4.5))
    found = False
    for label, run_dirs in groups.items():
        curves = _load_curves(run_dirs, metric)
        if not curves:
            continue
        df = pd.concat(curves, axis=1).sort_index()
        mean = df.mean(axis=1)
        if len(curves) > 1:
            std = df.std(axis=1).fillna(0.0)
            plt.fill_between(mean.index, mean - std, mean + std, alpha=0.16)
        plt.plot(mean.index, mean, label=f"{label} (n={len(curves)})", linewidth=2)
        found = True
    if not found:
        plt.close()
        return
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_root", type=Path, default=Path("results"))
    args = parser.parse_args()

    specs = {
        "jn3": {
            "PRLight reproduction": [
                Path("logs/prlight_jn3_seed0"),
                Path("logs/prlight_jn3_seed1"),
            ],
            "WM-PRLight Stage-1": [
                Path("logs_stage2/prlight_jn3_seed0_stage1_mve0_main"),
                Path("logs_stage2/prlight_jn3_seed1_stage1_mve0_main"),
            ],
            "WM-PRLight Stage-2": [
                Path("logs_stage2/prlight_jn3_seed0"),
                Path("logs_stage2/prlight_jn3_seed1"),
            ],
        },
        "hz3": {
            "PRLight reproduction": [
                Path("logs/prlight_hz3_seed0"),
                Path("logs/prlight_hz3_seed1"),
            ],
            "WM-PRLight Stage-1": [
                Path("logs_stage2/prlight_hz3_seed0_stage1_mve0_main"),
                Path("logs_stage2/prlight_hz3_seed1_stage1_mve0_main"),
            ],
            "WM-PRLight Stage-2": [
                Path("logs_stage2/prlight_hz3_seed0"),
                Path("logs_stage2/prlight_hz3_seed1"),
            ],
        },
        "newyork": {
            "WM-PRLight Stage-1": [
                Path("logs_stage2/prlight_newyork_seed0_stage1_mve0"),
                Path("logs_stage2/prlight_newyork_seed1_stage1_mve0"),
            ],
            "WM-PRLight Stage-2": [
                Path("logs_stage2/prlight_newyork_seed0"),
                Path("logs_stage2/prlight_newyork_seed1"),
            ],
        },
    }

    metric_specs = [
        ("avg_travel_time", "Average Travel Time", "mtt"),
        ("avg_queue_length", "Average Queue Length", "queue"),
    ]
    for dataset, groups in specs.items():
        for metric, ylabel, suffix in metric_specs:
            _plot_group(
                groups=groups,
                metric=metric,
                ylabel=ylabel,
                title=f"{dataset.upper()} Convergence ({ylabel})",
                out_png=args.result_root / f"convergence_{dataset}_{suffix}.png",
            )


if __name__ == "__main__":
    main()
