"""Generate WMRLight dataset complexity comparison figure.

Shows the four target networks side-by-side along multiple axes:
intersection count, link length distribution, junction-type composition,
and incoming/outgoing lane heterogeneity. The numbers are extracted
from the LibSignal repository's roadnet metadata.
"""
from __future__ import annotations

import os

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

DATASETS = ["jn3", "hzbig", "nc24", "lsr10x10"]
LABELS = {
    "jn3": "Jinan\n(12, compact grid)",
    "hzbig": "Hangzhou\n(32, heterogeneous)",
    "nc24": "Nanchang\n(16, long-link arterial)",
    "lsr10x10": "Large 10×10\n(100, large grid)",
}
SHORT = {
    "jn3": "Jinan",
    "hzbig": "Hangzhou",
    "nc24": "Nanchang",
    "lsr10x10": "Large 10×10",
}
COLORS = {"jn3": "#4FA3E3", "hzbig": "#A78BFA", "nc24": "#F4A672", "lsr10x10": "#FF6B7A"}

INT_COUNT = {"jn3": 12, "hzbig": 32, "nc24": 16, "lsr10x10": 100}
LINK_LEN_MEAN = {"jn3": 588.0, "hzbig": 700.0, "nc24": 300.0, "lsr10x10": 300.0}
LINK_LEN_STD = {"jn3": 203.0, "hzbig": 101.0, "nc24": 0.0, "lsr10x10": 0.0}

JUNCTION_MIX = {
    "jn3":      {"4-way": 12, "3-way": 0,  "1-way": 0},
    "hzbig":    {"4-way": 12, "3-way": 4,  "1-way": 16},
    "nc24":     {"4-way": 16, "3-way": 0,  "1-way": 0},
    "lsr10x10": {"4-way": 100, "3-way": 0, "1-way": 0},
}

LANE_HETERO = {"jn3": 0.06, "hzbig": 0.55, "nc24": 0.00, "lsr10x10": 0.00}


def main():
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.4))

    ds_names = DATASETS
    colors = [COLORS[d] for d in ds_names]
    labels = [LABELS[d].replace("\n", " ") for d in ds_names]
    short_labels = [SHORT[d] for d in ds_names]

    counts = [INT_COUNT[d] for d in ds_names]
    bars = axes[0].bar(short_labels, counts, color=colors, alpha=0.92, edgecolor="white", linewidth=0.6)
    for b, c in zip(bars, counts):
        axes[0].text(b.get_x() + b.get_width() / 2, c + 2.5, f"{c}",
                     ha="center", fontsize=14, fontweight="bold")
    axes[0].set_title("Network scale\n(controllable intersections)", fontsize=15)
    axes[0].set_ylabel("# intersections")
    axes[0].set_ylim(0, max(counts) * 1.18)
    axes[0].grid(axis="y", linestyle=":", alpha=0.4)

    means = [LINK_LEN_MEAN[d] for d in ds_names]
    stds = [LINK_LEN_STD[d] for d in ds_names]
    axes[1].bar(short_labels, means, yerr=stds, capsize=5,
                color=colors, edgecolor="white", linewidth=0.6, alpha=0.92,
                error_kw={"ecolor": "#555555", "elinewidth": 0.9, "capthick": 0.9})
    axes[1].set_title("Inter-signal link length\n(longer ⇒ more spillback risk)", fontsize=15)
    axes[1].set_ylabel("Mean link length (m)")
    bar_top = max(m + s for m, s in zip(means, stds))
    axes[1].set_ylim(0, bar_top * 1.22)
    gap = bar_top * 0.035
    for x_pos, (m, s) in enumerate(zip(means, stds)):
        axes[1].text(x_pos, m + s + gap, f"{m:.0f} m",
                     ha="center", va="bottom",
                     fontsize=14, fontweight="bold",
                     bbox=dict(facecolor="white", edgecolor="none",
                               alpha=0.85, pad=1.2))
    axes[1].grid(axis="y", linestyle=":", alpha=0.4)

    width = 0.55
    bottom = np.zeros(len(ds_names))
    junction_keys = ["4-way", "3-way", "1-way"]
    junction_colors = ["#4FA3E3", "#FF6B7A", "#D8D8E0"]
    for jk, jcolor in zip(junction_keys, junction_colors):
        vals = np.array([JUNCTION_MIX[d][jk] for d in ds_names], dtype=float)
        totals = np.array([sum(JUNCTION_MIX[d].values()) for d in ds_names], dtype=float)
        pct = vals / totals * 100
        axes[2].bar(short_labels, pct, width, bottom=bottom,
                    color=jcolor, alpha=0.92, edgecolor="white", linewidth=0.5, label=jk)
        for x_pos, (b_y, p) in enumerate(zip(bottom, pct)):
            if p >= 6:
                axes[2].text(x_pos, b_y + p / 2, f"{p:.0f}%",
                             ha="center", va="center",
                             fontsize=13, color="white" if p > 25 else "black",
                             fontweight="bold")
        bottom = bottom + pct
    axes[2].set_title("Junction-type composition\n(heterogeneity stresses FRAP/MPLight)", fontsize=15)
    axes[2].set_ylabel("Share of intersections (%)")
    axes[2].set_ylim(0, 109)
    axes[2].legend(loc="lower right", bbox_to_anchor=(1.02, -0.02),
                   ncol=1, fontsize=11, frameon=True, framealpha=0.9)

    het = [LANE_HETERO[d] for d in ds_names]
    bars = axes[3].bar(short_labels, het, color=colors, alpha=0.92, edgecolor="white", linewidth=0.6)
    for b, h in zip(bars, het):
        axes[3].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}",
                     ha="center", fontsize=14, fontweight="bold")
    axes[3].set_title("Incoming-lane heterogeneity\n(coefficient of variation)", fontsize=15)
    axes[3].set_ylabel("CV of incoming lane count")
    axes[3].set_ylim(0, max(0.05, max(het)) * 1.4)
    axes[3].grid(axis="y", linestyle=":", alpha=0.4)
    axes[3].axhline(0.10, color="#E84A5F", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[3].text(3.6, 0.105, "uniform-arch.\nbreak point",
                 ha="right", va="bottom", fontsize=13, color="#E84A5F")

    for ax in axes:
        for t in ax.get_xticklabels():
            t.set_rotation(20); t.set_ha("right")
    plt.tight_layout()
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        out_path = os.path.join(OUT, f"dataset_complexity.{ext}")
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"[dataset_complexity] wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
