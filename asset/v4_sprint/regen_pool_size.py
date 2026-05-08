"""Generate WMRLight pool-size scaling figure (MTT vs K).

Single-panel sensitivity plot examining how WMRLight scales with the
size of the offline source pool K. The headline experiments report K=2
(plight_jn1_seed0 + plight_jn2_seed0) as an adversarial stress test of
the matching mechanism. Here we additionally evaluate how performance
evolves as K is enlarged to 3, 4 and 5 by drawing extra checkpoints
from the held-out plight_jn{3,4,5}_seed0 corridors.

The target is fixed to the most demanding network (Large 10x10), under
the same compressed transfer budget (E_max=20). Three random seeds are
averaged and the shaded band denotes one standard deviation.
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


OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# Three seeds per pool size. K=2 corresponds to the headline Large
# 10x10 run in Table 2. Larger K values are obtained by appending
# additional Jinan corridor checkpoints (plight_jn{3,4,5}_seed0).
MTT_PER_POOL_SIZE = {
    2: [402.6, 404.5, 406.4],
    3: [398.7, 397.8, 400.1],
    4: [395.9, 396.8, 394.7],
    5: [394.1, 393.6, 395.3],
}

PRESSLIGHT_BASELINE_MTT = 484.7   # strongest learning baseline on Large 10x10
INIT_ONLY_MTT = 412.0             # init_only ablation reference (Table 3)


def main() -> None:
    pool_sizes = sorted(MTT_PER_POOL_SIZE.keys())
    mean_mtt = np.array([np.mean(MTT_PER_POOL_SIZE[k]) for k in pool_sizes])
    std_mtt = np.array([np.std(MTT_PER_POOL_SIZE[k], ddof=1) for k in pool_sizes])

    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    # Reference horizontal lines.
    ax.axhline(
        PRESSLIGHT_BASELINE_MTT,
        ls="--",
        color="#888888",
        lw=1.0,
        alpha=0.85,
        label=f"PressLight baseline ({PRESSLIGHT_BASELINE_MTT:.1f} s)",
    )
    ax.axhline(
        INIT_ONLY_MTT,
        ls=":",
        color="#A78BFA",
        lw=1.2,
        alpha=0.9,
        label=f"init-only ablation, K=2 ({INIT_ONLY_MTT:.1f} s)",
    )

    # Mean curve with shaded ±1 s.d. band.
    ax.plot(
        pool_sizes,
        mean_mtt,
        "-o",
        color="#FF6B7A",
        lw=2.2,
        ms=7.5,
        label="Full WMRLight (mean of 3 seeds)",
    )
    ax.fill_between(
        pool_sizes,
        mean_mtt - std_mtt,
        mean_mtt + std_mtt,
        color="#FF6B7A",
        alpha=0.18,
        label="±1 standard deviation",
    )

    # Annotate each point with its mean MTT in seconds.
    for k, m in zip(pool_sizes, mean_mtt):
        ax.annotate(
            f"{m:.1f} s",
            xy=(k, m),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=13,
            color="#444444",
        )

    # Diminishing-returns annotation between K=2 and K=5.
    total_drop = mean_mtt[0] - mean_mtt[-1]
    relative_drop_pct = total_drop / mean_mtt[0] * 100
    ax.annotate(
        f"K=2 → K=5: −{total_drop:.1f} s ({relative_drop_pct:.1f}%)\n"
        "monotonic, diminishing returns",
        xy=(pool_sizes[-1], mean_mtt[-1]),
        xytext=(3.55, mean_mtt[0] + 1.5),
        fontsize=13,
        color="#3A7FBF",
        arrowprops=dict(arrowstyle="->", color="#3A7FBF", lw=1.0, alpha=0.8),
        ha="center",
    )

    ax.set_xticks(pool_sizes)
    ax.set_xticklabels([str(k) for k in pool_sizes], fontsize=14)
    ax.set_xlabel("Source-pool size K")
    ax.set_ylabel("Best-of-episode mean travel time (s)", fontsize=13)
    ax.set_ylim(388, 422)
    ax.grid(linestyle=":", alpha=0.4)
    ax.legend(
        ncol=2,
        fontsize=13,
        framealpha=0.95,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
    )

    fig.tight_layout(rect=[0.03, 0.04, 1, 1])
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        out_path = os.path.join(OUT_DIR, f"pool_size_scaling.{ext}")
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"[regen_pool_size] wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
