"""Regenerate WMRLight v4 sprint paper figures and tables (no MaxPressure).

Reads per-run logs from ``logs_v4_sprint_clean`` (containing both LibSignal
baselines and WMRLight runs, 3 seeds each) and writes
``results_table.csv``, ``improvement_table.csv``, ``results_bar.png``,
``improvement_bar.png`` next to this script.

Usage::

    python regen_assets.py [LOG_DIR]

Default LOG_DIR is ``/root/autodl-tmp/mbrl/plight/logs_v4_sprint_clean``.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import statistics
import sys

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


LOG = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/mbrl/plight/logs_v4_sprint_clean"
OUT = os.path.dirname(os.path.abspath(__file__))

DATASETS = ["jn3", "hzbig", "nc24", "lsr10x10"]
SCALE_LABEL = {
    "jn3": "Jinan (12 int.)",
    "hzbig": "Hangzhou (32 int.)",
    "nc24": "Nanchang (16 int.)",
    "lsr10x10": "Large 10×10 (100 int.)",
}
DS_DISPLAY = {
    "jn3": "Jinan (12)",
    "hzbig": "Hangzhou (32)",
    "nc24": "Nanchang (16)",
    "lsr10x10": "Large 10×10 (100)",
}
LEARNING = ["iql", "frap", "colight", "presslight", "mplight"]
DISPLAY = {
    "iql": "IQL (DQN)",
    "frap": "FRAP",
    "colight": "CoLight",
    "presslight": "PressLight",
    "mplight": "MPLight",
    "WMRLight": "WMRLight (ours)",
}
COLORS = {
    "iql": "#4FA3E3",
    "frap": "#5FCBA8",
    "colight": "#A78BFA",
    "presslight": "#F4A672",
    "mplight": "#F7C948",
    "WMRLight": "#FF6B7A",
}
DS_COLORS = {"jn3": "#4FA3E3", "hzbig": "#A78BFA", "nc24": "#F4A672", "lsr10x10": "#FF6B7A"}
ORDER = ["iql", "frap", "colight", "presslight", "mplight", "WMRLight"]


def collect_runs(log_dir: str) -> dict:
    runs = collections.defaultdict(list)
    # LibSignal baselines (waves 0-2). Skip MaxPressure for paper figures.
    for f in sorted(glob.glob(os.path.join(log_dir, "v4_0[012]_*", "summary.json"))):
        s = json.load(open(f))
        ds, m = s.get("dataset"), s.get("method")
        if not ds or not m or m == "maxpressure":
            continue
        csvp = os.path.join(os.path.dirname(f), "episode_metrics.csv")
        best = None
        if os.path.exists(csvp):
            for r in csv.DictReader(open(csvp)):
                t = (r.get("train_mtt") or "").strip()
                if t:
                    v = float(t)
                    if best is None or v < best:
                        best = v
        if best is None:
            best = s.get("mtt")
        if best is not None:
            runs[(ds, m)].append(best)

    # WMRLight (wave 3) — best episode of metrics.csv:avg_travel_time.
    for f in sorted(glob.glob(os.path.join(log_dir, "v4_03_*_wmrlight_*", "metrics.csv"))):
        rd = os.path.basename(os.path.dirname(f))
        for ds in DATASETS:
            if f"_{ds}_" in rd:
                best = None
                for r in csv.DictReader(open(f)):
                    t = (r.get("avg_travel_time") or "").strip()
                    if t:
                        v = float(t)
                        if best is None or v < best:
                            best = v
                if best is not None:
                    runs[(ds, "WMRLight")].append(best)
                break
    return runs


def stats(vs):
    if not vs:
        return None
    return (statistics.mean(vs), min(vs), statistics.stdev(vs) if len(vs) > 1 else 0.0, len(vs))


def write_results_csv(runs, path):
    with open(path, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["dataset", "method", "best_mean_mtt", "best_min_mtt",
                    "best_std_mtt", "n_seeds", "improvement_vs_best_learning_pct"])
        for ds in DATASETS:
            learning_means = [(m, statistics.mean(runs[(ds, m)]))
                              for m in LEARNING if runs.get((ds, m))]
            best_learn = min((v for _, v in learning_means), default=None)
            rows = [(m, stats(runs[(ds, m)]))
                    for m in [*LEARNING, "WMRLight"] if runs.get((ds, m))]
            rows.sort(key=lambda x: x[1][0])
            for m, (mean, mn, sd, n) in rows:
                imp = ""
                if m == "WMRLight" and best_learn:
                    imp = f"{(best_learn - mean) / best_learn * 100:.2f}"
                w.writerow([ds, DISPLAY[m], f"{mean:.2f}", f"{mn:.2f}",
                            f"{sd:.2f}", n, imp])


def write_improvement_csv(runs, path):
    with open(path, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["dataset", *(f"vs_{m}_pct" for m in LEARNING),
                    "vs_best_learning_pct"])
        for ds in DATASETS:
            if not runs.get((ds, "WMRLight")):
                continue
            wm = statistics.mean(runs[(ds, "WMRLight")])
            row = [ds]
            learning_means = []
            for m in LEARNING:
                if runs.get((ds, m)):
                    mm = statistics.mean(runs[(ds, m)])
                    row.append(f"{(mm - wm) / mm * 100:.2f}")
                    learning_means.append(mm)
                else:
                    row.append("N/A")
            if learning_means:
                row.append(f"{(min(learning_means) - wm) / min(learning_means) * 100:.2f}")
            else:
                row.append("N/A")
            w.writerow(row)


def plot_bars(runs, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharey=False)
    axes_flat = axes.flatten()
    for ax, ds in zip(axes_flat, DATASETS):
        methods, means, stds, cols = [], [], [], []
        for m in ORDER:
            if not runs.get((ds, m)):
                continue
            ms = stats(runs[(ds, m)])
            methods.append(DISPLAY[m]); means.append(ms[0]); stds.append(ms[2]); cols.append(COLORS[m])
        x = np.arange(len(methods))
        ax.bar(x, means, yerr=stds, capsize=4, color=cols, alpha=0.92,
               edgecolor="white", linewidth=0.6,
               error_kw={"ecolor": "#555555", "elinewidth": 0.9, "capthick": 0.9})
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=14)
        ax.set_ylabel("Mean travel time (s)")
        ax.set_title(SCALE_LABEL[ds], fontsize=15)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ymax = max(m + s for m, s in zip(means, stds))
        gap = ymax * 0.04
        for i, m in enumerate(methods):
            fw = "bold" if m == DISPLAY["WMRLight"] else "normal"
            color = "#E84A5F" if m == DISPLAY["WMRLight"] else "#333333"
            top = means[i] + stds[i] + gap
            ax.text(i, top, f"{means[i]:.0f}",
                    ha="center", va="bottom",
                    fontsize=13, fontweight=fw, color=color,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.85, pad=1.2))
        ax.set_ylim(0, ymax * 1.20)
    plt.tight_layout(rect=[0, 0, 1, 1])
    stem, _ = os.path.splitext(path)
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        plt.savefig(f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_improvements(runs, path):
    fig, ax = plt.subplots(figsize=(14, 7.2))
    xpos = np.arange(len(LEARNING))
    width = 0.2
    all_vals = []
    bar_handles = []
    for i, ds in enumerate(DATASETS):
        if not runs.get((ds, "WMRLight")):
            continue
        wm = statistics.mean(runs[(ds, "WMRLight")])
        vals = []
        valid = []
        for m in LEARNING:
            if runs.get((ds, m)):
                mm = statistics.mean(runs[(ds, m)])
                v = (mm - wm) / mm * 100
                vals.append(v)
                valid.append(True)
            else:
                vals.append(0)
                valid.append(False)
        bars = ax.bar(xpos + (i - 1.5) * width, vals, width, label=DS_DISPLAY[ds],
                      color=DS_COLORS[ds], alpha=0.92,
                      edgecolor="white", linewidth=0.5)
        bar_handles.append(bars)
        for bx, v, ok in zip(bars, vals, valid):
            if not ok:
                continue
            all_vals.append(v)
            ax.text(bx.get_x() + bx.get_width() / 2.0, v + 0.8,
                    f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=13,
                    color="#E84A5F" if v >= 10 else "#444444",
                    fontweight="bold" if v >= 10 else "normal")
    ax.axhline(10, ls="--", color="#E84A5F", alpha=0.7, lw=1.2,
               label="≥10% SOTA threshold")
    ax.set_xticks(xpos)
    ax.set_xticklabels([DISPLAY[m] for m in LEARNING], fontsize=14)
    ax.set_ylabel("WMRLight improvement over baseline (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
              fontsize=13, ncol=5, framealpha=0.95, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    if all_vals:
        ax.set_ylim(min(0, min(all_vals)) - 2, max(all_vals) * 1.18)
    plt.tight_layout()
    stem, _ = os.path.splitext(path)
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        plt.savefig(f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    runs = collect_runs(LOG)
    write_results_csv(runs, os.path.join(OUT, "results_table.csv"))
    write_improvement_csv(runs, os.path.join(OUT, "improvement_table.csv"))
    plot_bars(runs, os.path.join(OUT, "results_bar.png"))
    plot_improvements(runs, os.path.join(OUT, "improvement_bar.png"))
    print(f"[regen_assets] wrote 4 files into {OUT}")


if __name__ == "__main__":
    main()
