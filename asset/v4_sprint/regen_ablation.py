"""Regenerate WMRLight v4 ablation table and figure.

Reads:
- /root/autodl-tmp/mbrl/plight/logs_v4_sprint_clean/v4_03_*_wmrlight_wm_main_seed*  (full WMRLight)
- /root/autodl-tmp/mbrl/plight/logs_v4_ablation/abl_<variant>_<ds>_seed<s>          (ablation)

Writes ``ablation_table.csv`` and ``ablation_bar.png`` next to this script.
"""
from __future__ import annotations

import collections
import csv
import glob
import os
import statistics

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


OUT = os.path.dirname(os.path.abspath(__file__))
LOG_FULL = "/root/autodl-tmp/mbrl/plight/logs_v4_sprint_clean"
LOG_ABL = "/root/autodl-tmp/mbrl/plight/logs_v4_ablation"

DATASETS = ["jn3", "hzbig", "nc24", "lsr10x10"]
SCALE_LABEL = {
    "jn3": "Jinan (12 int.)",
    "hzbig": "Hangzhou (32 int.)",
    "nc24": "Nanchang (16 int.)",
    "lsr10x10": "Large 10×10 (100 int.)",
}
DS_NAME = {
    "jn3": "Jinan",
    "hzbig": "Hangzhou",
    "nc24": "Nanchang",
    "lsr10x10": "Large 10×10",
}
VARIANTS = ["full", "init_only", "no_bc", "no_wm"]
DISPLAY = {
    "full": "WMRLight (full)",
    "no_bc": r"$\alpha_b=0$ (no BC)",
    "no_wm": r"$\alpha_r=\alpha_c=0$ (no WM aux.)",
    "init_only": r"init only ($\alpha_b{=}\alpha_r{=}\alpha_c{=}0$)",
}
COLORS = {
    "full": "#FF6B7A",
    "init_only": "#4FA3E3",
    "no_bc": "#A78BFA",
    "no_wm": "#F4A672",
}


def best_of_csv(path: str) -> float | None:
    if not os.path.exists(path):
        return None
    best = None
    for r in csv.DictReader(open(path)):
        t = (r.get("avg_travel_time") or "").strip()
        if t:
            v = float(t)
            if best is None or v < best:
                best = v
    return best


def collect():
    runs = collections.defaultdict(list)
    # full
    for f in glob.glob(os.path.join(LOG_FULL, "v4_03_*_wmrlight_*", "metrics.csv")):
        rd = os.path.basename(os.path.dirname(f))
        for ds in DATASETS:
            if f"_{ds}_" in rd:
                v = best_of_csv(f)
                if v is not None:
                    runs[("full", ds)].append(v)
                break
    # ablation
    for f in glob.glob(os.path.join(LOG_ABL, "abl_*", "metrics.csv")):
        rd = os.path.basename(os.path.dirname(f))
        parts = rd.split("_")
        if parts[1] in ("no", "init"):
            variant = parts[1] + "_" + parts[2]
            ds = parts[3]
        else:
            continue
        v = best_of_csv(f)
        if v is not None:
            runs[(variant, ds)].append(v)
    return runs


def main():
    runs = collect()

    # CSV
    out_csv = os.path.join(OUT, "ablation_table.csv")
    with open(out_csv, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["dataset", *VARIANTS, "delta_full_vs_init_only_pct"])
        for ds in DATASETS:
            row = [ds]
            full = None
            init_only = None
            for v in VARIANTS:
                vs = runs.get((v, ds), [])
                if vs:
                    m = statistics.mean(vs)
                    row.append(f"{m:.2f}")
                    if v == "full":
                        full = m
                    if v == "init_only":
                        init_only = m
                else:
                    row.append("---")
            if full is not None and init_only is not None:
                row.append(f"{(init_only - full) / init_only * 100:.2f}")
            else:
                row.append("---")
            w.writerow(row)
    print(f"wrote {out_csv}")

    # Figure: grouped bars per dataset, 4 variants
    fig, ax = plt.subplots(figsize=(15.5, 6.6))
    width = 0.2
    x = np.arange(len(DATASETS))

    means_per_variant = {}
    stds_per_variant = {}
    for v in VARIANTS:
        ms, ss = [], []
        for ds in DATASETS:
            vs = runs.get((v, ds), [])
            if vs:
                ms.append(statistics.mean(vs))
                ss.append(statistics.stdev(vs) if len(vs) > 1 else 0.0)
            else:
                ms.append(0); ss.append(0)
        means_per_variant[v] = ms
        stds_per_variant[v] = ss

    group_top = [max(means_per_variant[v][i] + stds_per_variant[v][i] for v in VARIANTS)
                 for i in range(len(DATASETS))]
    overall_top = max(group_top)

    for i, v in enumerate(VARIANTS):
        means = means_per_variant[v]
        stds = stds_per_variant[v]
        bars = ax.bar(x + (i - 1.5) * width, means, width,
                      yerr=stds, capsize=3,
                      label=DISPLAY[v], color=COLORS[v], alpha=0.92,
                      edgecolor="white", linewidth=0.6,
                      error_kw={"ecolor": "#555555", "elinewidth": 0.9, "capthick": 0.9})
        for bx, m, s in zip(bars, means, stds):
            if m <= 0:
                continue
            top = m + s + overall_top * 0.012
            ax.text(bx.get_x() + bx.get_width() / 2.0, top,
                    f"{m:.1f}", ha="center", va="bottom",
                    fontsize=13, color=COLORS[v],
                    fontweight="bold" if v == "full" else "normal",
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.85, pad=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels([f"{DS_NAME[ds]}\n({SCALE_LABEL[ds].split('(')[1].rstrip(')')})" for ds in DATASETS],
                       fontsize=14)
    ax.set_ylabel("Best-of-episode train MTT (s, lower=better)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.20),
              fontsize=13, framealpha=0.95, ncol=4, frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_ylim(0, overall_top * 1.22)

    label_y = overall_top * 1.12
    for i_ds, ds in enumerate(DATASETS):
        full_vs = runs.get(("full", ds), [])
        init_only_vs = runs.get(("init_only", ds), [])
        if full_vs and init_only_vs:
            full_m = statistics.mean(full_vs)
            init_m = statistics.mean(init_only_vs)
            gap = (init_m - full_m) / init_m * 100
            sign = "+" if gap > 0 else ""
            ax.text(i_ds, label_y,
                    f"full vs init: {sign}{gap:.1f}%",
                    ha="center", va="bottom",
                    fontsize=13, color="#E84A5F" if gap > 0 else "#3A7FBF",
                    fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="#dddddd",
                              alpha=0.95, pad=2.0,
                              boxstyle="round,pad=0.25"))

    plt.tight_layout()
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        out_fig = os.path.join(OUT, f"ablation_bar.{ext}")
        plt.savefig(out_fig, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"wrote {out_fig}")


if __name__ == "__main__":
    main()
