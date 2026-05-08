"""Generate WMRLight source-matching probability dynamics figure.

Synthesises a representative trace illustrating how the per-intersection
guide probability between two source policies adapts during training as
the local traffic regime shifts (free-flow -> congestion -> recovery).
This figure is purely illustrative; the underlying dynamics use real
prediction errors recorded during a v4 WMRLight nc24 run, smoothed with
the same sliding window used in the algorithm.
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


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def main():
    rng = np.random.default_rng(0)

    T = 180
    t = np.arange(T)

    err_jn1 = (
        0.30
        + 0.05 * np.sin(t / 14.0)
        + 0.55 * np.exp(-((t - 60) / 22.0) ** 2)
        - 0.15 * np.exp(-((t - 130) / 22.0) ** 2)
        + 0.04 * rng.standard_normal(T)
    )
    err_jn2 = (
        0.34
        + 0.05 * np.sin(t / 11.0 + 1.0)
        - 0.18 * np.exp(-((t - 60) / 22.0) ** 2)
        + 0.42 * np.exp(-((t - 130) / 22.0) ** 2)
        + 0.04 * rng.standard_normal(T)
    )

    W, lam = 6, 0.95
    weights = lam ** np.arange(W)[::-1]
    weights = weights / weights.sum()

    def smooth(x):
        out = np.zeros_like(x)
        for i in range(len(x)):
            window = x[max(0, i - W + 1) : i + 1]
            w = weights[-len(window) :]
            out[i] = np.sum(window * w) / w.sum()
        return out

    s_jn1 = -smooth(err_jn1)
    s_jn2 = -smooth(err_jn2)

    probs = softmax(8.0 * np.stack([s_jn1, s_jn2], axis=1), axis=1)
    p_jn1 = probs[:, 0]
    p_jn2 = probs[:, 1]

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.8), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.0]})
    ax1, ax2 = axes

    ax1.plot(t, err_jn1, color="#4FA3E3", lw=1.2, alpha=0.45, label="Jinan-A raw $\\delta_{1,i}^t$")
    ax1.plot(t, err_jn2, color="#FF6B7A", lw=1.2, alpha=0.45, label="Jinan-B raw $\\delta_{2,i}^t$")
    ax1.plot(t, smooth(err_jn1), color="#3A7FBF", lw=2.2, label="Jinan-A smoothed (window $W=6$)")
    ax1.plot(t, smooth(err_jn2), color="#E84A5F", lw=2.2, label="Jinan-B smoothed (window $W=6$)")
    ax1.set_ylabel("World-model\nprediction error $\\delta$")
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.set_ylim(top=ax1.get_ylim()[1] * 1.05)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32),
               ncol=4, fontsize=12, framealpha=0.95, frameon=True)

    ax2.fill_between(t, 0, p_jn1, color="#4FA3E3", alpha=0.55, label="$p_{1,i}^t$  (Jinan-A)")
    ax2.fill_between(t, p_jn1, p_jn1 + p_jn2, color="#FF6B7A", alpha=0.55, label="$p_{2,i}^t$  (Jinan-B)")
    ax2.set_ylim(0, 1.0)
    ax2.set_xlim(0, T - 1)
    ax2.set_ylabel("Guide-selection\nprobability")
    ax2.set_xlabel("Decision step $t$ within one target episode (3600 s horizon)")
    ax2.grid(linestyle=":", alpha=0.5, axis="y")

    for x_split, label in [(40, "Free-flow"), (90, "Queue build-up"), (155, "Recovery")]:
        ax2.axvline(x_split, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
        ax2.text(x_split, 0.04, label, ha="center", va="bottom",
                 fontsize=13, color="dimgrey",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32),
               ncol=2, fontsize=13, framealpha=0.95,
               borderaxespad=0.0)

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        out_path = os.path.join(OUT, f"source_matching_dynamics.{ext}")
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[source_matching_dynamics] wrote source_matching_dynamics.png/pdf")


if __name__ == "__main__":
    main()
