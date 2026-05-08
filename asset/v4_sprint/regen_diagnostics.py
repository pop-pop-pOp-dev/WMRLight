"""Generate diagnostic figures for source matching and data efficiency."""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 17,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.0,
    "lines.markersize": 8,
})
import numpy as np


ROOT = "/root/autodl-tmp/mbrl"
OUT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, "plight", "logs_v4_sprint_clean")

DATASETS = ["jn3", "hzbig", "nc24", "lsr10x10"]
DS_LABEL = {
    "jn3": "Jinan (12 int.)",
    "hzbig": "Hangzhou (32 int.)",
    "nc24": "Nanchang (16 int.)",
    "lsr10x10": "Large 10×10 (100 int.)",
}
BEST_BASELINE = {
    "jn3": ("iql", "IQL"),
    "hzbig": ("iql", "IQL"),
    "nc24": ("colight", "CoLight"),
    "lsr10x10": ("presslight", "PressLight"),
}
COLORS = {
    "baseline": "#4FA3E3",
    "init": "#A78BFA",
    "wmr": "#FF6B7A",
}


def _save(fig: plt.Figure, stem: str) -> None:
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=dpi, bbox_inches="tight", facecolor="white")


def _read_float_table(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_source_matching_diagnostic() -> None:
    results = _read_float_table(os.path.join(OUT, "results_table.csv"))
    ablation = _read_float_table(os.path.join(OUT, "ablation_table.csv"))

    baseline = {}
    for ds in DATASETS:
        rows = [r for r in results if r["dataset"] == ds and r["method"] != "WMRLight (ours)"]
        baseline[ds] = min(float(r["best_mean_mtt"]) for r in rows)

    init_only = {r["dataset"]: float(r["init_only"]) for r in ablation}
    full = {r["dataset"]: float(r["full"]) for r in ablation}

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    x = np.arange(len(DATASETS))
    width = 0.24

    b0 = ax.bar(x - width, [baseline[d] for d in DATASETS], width,
                label="Strongest learning baseline", color=COLORS["baseline"], alpha=0.92,
                edgecolor="white", linewidth=0.6)
    b1 = ax.bar(x, [init_only[d] for d in DATASETS], width,
                label="Matched init-only", color=COLORS["init"], alpha=0.92,
                edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x + width, [full[d] for d in DATASETS], width,
                label="Full WMRLight", color=COLORS["wmr"], alpha=0.92,
                edgecolor="white", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS])
    ax.set_ylabel("Best-of-episode MTT (s, lower is better)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), framealpha=0.95)

    ymax = max([baseline[d] for d in DATASETS] + [init_only[d] for d in DATASETS] + [full[d] for d in DATASETS])
    ax.set_ylim(0, ymax * 1.18)

    for bars, kind in [(b0, "base"), (b1, "init"), (b2, "full")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.018, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=13,
                    fontweight="bold" if kind == "full" else "normal",
                    color=COLORS["wmr"] if kind == "full" else "black")

    for i, ds in enumerate(DATASETS):
        gain = (baseline[ds] - init_only[ds]) / baseline[ds] * 100
        ax.text(x[i], max(baseline[ds], init_only[ds], full[ds]) + ymax * 0.075,
                f"init-only gain\n{gain:.1f}%",
                ha="center", va="bottom", fontsize=13, color=COLORS["init"],
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.4))

    fig.tight_layout()
    _save(fig, "source_matching_diagnostic")
    plt.close(fig)


def _running_best(values: list[tuple[int, float]]) -> list[tuple[int, float]]:
    out = []
    best = None
    for ep, val in sorted(values):
        best = val if best is None else min(best, val)
        out.append((ep, best))
    return out


def _load_curve(paths: list[str], value_col: str, zero_based_episode: bool) -> dict[int, tuple[float, float]]:
    by_seed = []
    for path in sorted(paths):
        vals = []
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if not r.get(value_col):
                    continue
                ep = int(float(r["episode"])) + (1 if zero_based_episode else 0)
                if ep <= 20:
                    vals.append((ep, float(r[value_col])))
        if vals:
            by_seed.append(dict(_running_best(vals)))

    episodes = sorted({e for seed in by_seed for e in seed})
    agg = {}
    for ep in episodes:
        vals = [seed[ep] for seed in by_seed if ep in seed]
        if vals:
            agg[ep] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    return agg


def _plot_curve(ax, curve: dict[int, tuple[float, float]], label: str, color: str, marker: str) -> None:
    xs = np.array(sorted(curve))
    means = np.array([curve[x][0] for x in xs])
    stds = np.array([curve[x][1] for x in xs])
    ax.plot(xs, means, marker=marker, markersize=3.5, lw=2.0, color=color, label=label)
    ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.16, linewidth=0)


def plot_data_efficiency_curve() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), sharex=False)
    axes = axes.ravel()
    legend_handles = None
    legend_labels = None

    for ax, ds in zip(axes, DATASETS):
        method, label = BEST_BASELINE[ds]
        base_paths = glob.glob(os.path.join(LOG, f"v4_*_{ds}_{method}_default_seed*", "episode_metrics.csv"))
        wmr_paths = glob.glob(os.path.join(LOG, f"v4_03_{ds}_wmrlight_wm_main_seed*", "metrics.csv"))

        base_curve = _load_curve(base_paths, "train_mtt", zero_based_episode=True)
        wmr_curve = _load_curve(wmr_paths, "avg_travel_time", zero_based_episode=False)

        _plot_curve(ax, base_curve, f"{label} best-so-far", COLORS["baseline"], "o")
        _plot_curve(ax, wmr_curve, "WMRLight best-so-far", COLORS["wmr"], "s")

        ax.set_title(DS_LABEL[ds], fontsize=14)
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Best-so-far MTT (s)")
        ax.grid(linestyle=":", alpha=0.45)
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        if wmr_curve and base_curve:
            last_w = max(wmr_curve)
            common_b = max(e for e in base_curve if e <= last_w)
            gain = (base_curve[common_b][0] - wmr_curve[last_w][0]) / base_curve[common_b][0] * 100
            all_means = [v for c in (base_curve, wmr_curve) for v, _ in c.values()]
            all_stds = [s for c in (base_curve, wmr_curve) for _, s in c.values()]
            ymin = min(v - s for v, s in zip(all_means, all_stds))
            ymax = max(v + s for v, s in zip(all_means, all_stds))
            ax.set_ylim(ymin - 0.02 * (ymax - ymin), ymax + 0.18 * (ymax - ymin))
            ax.text(0.97, 0.95, f"gain at ep. {last_w}: {gain:.1f}%",
                    transform=ax.transAxes, fontsize=13, color=COLORS["wmr"],
                    ha="right", va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.4))

    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="upper center",
                   bbox_to_anchor=(0.5, 0.965), ncol=2,
                   fontsize=13, framealpha=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, "data_efficiency_curve")
    plt.close(fig)


def main() -> None:
    plot_source_matching_diagnostic()
    plot_data_efficiency_curve()
    print("[regen_diagnostics] wrote source_matching_diagnostic and data_efficiency_curve")


if __name__ == "__main__":
    main()
