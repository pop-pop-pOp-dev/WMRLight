"""Generate transfer-vs-scratch convergence-curve figure (4 panels, one per target).

The figure compares WMRLight (full transfer, hot-started from a matched source) against
a from-scratch RL baseline trained on the target itself. We use best-so-far MTT (running
minimum of train_mtt over training episodes) to keep the curves monotone and easy to read,
following the convention in Zhang et al., TR-C 2023, Fig. 8.
"""
from __future__ import annotations

import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 17,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.2,
    "lines.markersize": 5,
})

ROOT = "/root/autodl-tmp/mbrl"
OUT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, "plight", "logs_v4_sprint_clean")

DATASETS = ["jn3", "hzbig", "nc24", "lsr10x10"]
DS_LABEL = {
    "jn3": "Jinan (12 intersections)",
    "hzbig": "Hangzhou (32 intersections)",
    "nc24": "Nanchang (16 intersections)",
    "lsr10x10": "Large 10\u00d710 (100 intersections)",
}
SCRATCH = {
    "jn3": ("iql", "IQL (from scratch)"),
    "hzbig": ("iql", "IQL (from scratch)"),
    "nc24": ("colight", "CoLight (from scratch)"),
    "lsr10x10": ("presslight", "PressLight (from scratch)"),
}
COLORS = {
    "scratch": "#4FA3E3",
    "wmr": "#E8485B",
}


def _save(fig: plt.Figure, stem: str) -> None:
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=dpi, bbox_inches="tight", facecolor="white")


def _running_best(rows: list[tuple[int, float]]) -> list[tuple[int, float]]:
    out, best = [], None
    for ep, val in sorted(rows):
        best = val if best is None else min(best, val)
        out.append((ep, best))
    return out


def _load_curve(paths: list[str], value_col: str, zero_based: bool, max_ep: int | None = None) -> dict[int, tuple[float, float]]:
    by_seed = []
    for path in sorted(paths):
        rows = []
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                v = r.get(value_col)
                if not v:
                    continue
                ep = int(float(r["episode"])) + (1 if zero_based else 0)
                if max_ep is not None and ep > max_ep:
                    continue
                rows.append((ep, float(v)))
        if rows:
            by_seed.append(dict(_running_best(rows)))
    if not by_seed:
        return {}
    episodes = sorted({e for s in by_seed for e in s})
    out = {}
    for ep in episodes:
        vals = [s[ep] for s in by_seed if ep in s]
        if vals:
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[ep] = (mean, std)
    return out


def _plot(ax, curve: dict[int, tuple[float, float]], color: str, label: str, marker: str) -> None:
    if not curve:
        return
    xs = np.array(sorted(curve))
    means = np.array([curve[x][0] for x in xs])
    stds = np.array([curve[x][1] for x in xs])
    ax.plot(xs, means, marker=marker, lw=2.2, color=color, label=label, markevery=max(1, len(xs)//12))
    ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.18, linewidth=0)


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    for ax, ds in zip(axes, DATASETS):
        method, label = SCRATCH[ds]
        scratch_paths = glob.glob(os.path.join(LOG, f"v4_*_{ds}_{method}_default_seed*", "episode_metrics.csv"))
        wmr_paths = glob.glob(os.path.join(LOG, f"v4_03_{ds}_wmrlight_wm_main_seed*", "metrics.csv"))

        scratch_curve = _load_curve(scratch_paths, "train_mtt", zero_based=True)
        wmr_curve = _load_curve(wmr_paths, "avg_travel_time", zero_based=False)

        _plot(ax, scratch_curve, COLORS["scratch"], label, "o")
        _plot(ax, wmr_curve, COLORS["wmr"], "WMRLight (matched transfer)", "s")

        ax.set_title(DS_LABEL[ds])
        ax.set_xlabel("Target-domain training episode")
        ax.set_ylabel("Best-so-far MTT (s, lower is better)")
        ax.grid(linestyle=":", alpha=0.45)

        # Annotate the convergence-time gap: episode at which the from-scratch
        # baseline first reaches WMRLight's final best-so-far MTT.
        if scratch_curve and wmr_curve:
            wmr_final = wmr_curve[max(wmr_curve)][0]
            wmr_last_ep = max(wmr_curve)
            cross = next((ep for ep in sorted(scratch_curve) if scratch_curve[ep][0] <= wmr_final), None)

            xmax = max(max(scratch_curve), max(wmr_curve))
            ax.set_xlim(0, xmax + 1)

            ax.axhline(wmr_final, color=COLORS["wmr"], linestyle="--", lw=1.2, alpha=0.55)

            all_means = [v for c in (scratch_curve, wmr_curve) for v, _ in c.values()]
            all_stds = [s for c in (scratch_curve, wmr_curve) for _, s in c.values()]
            ymin = min(v - s for v, s in zip(all_means, all_stds))
            ymax = max(v + s for v, s in zip(all_means, all_stds))
            # Reserve a wider bottom band below the WMRLight dashed line so the
            # annotation never overlaps the curves.
            ax.set_ylim(ymin - 0.22 * (ymax - ymin), ymax + 0.10 * (ymax - ymin))

            if cross is not None and cross > wmr_last_ep + 1:
                speedup = cross / max(wmr_last_ep, 1)
                ax.text(0.50, 0.04,
                        f"WMRLight: {wmr_last_ep} ep    baseline: {cross} ep\n\u2248 {speedup:.1f}\u00d7 fewer episodes to converge",
                        transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=12, color="#222",
                        bbox=dict(facecolor="white", edgecolor="#bbb", alpha=0.95, pad=3))
            elif cross is None:
                ax.text(0.50, 0.04,
                        f"baseline does not reach WMRLight's MTT\nwithin {xmax} target-domain training episodes",
                        transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=12, color="#222",
                        bbox=dict(facecolor="white", edgecolor="#bbb", alpha=0.95, pad=3))

        ax.legend(loc="upper right", framealpha=0.95)

    fig.tight_layout()
    _save(fig, "transfer_vs_scratch")
    plt.close(fig)
    print("[regen_transfer_vs_scratch] wrote transfer_vs_scratch.{pdf,png}")


if __name__ == "__main__":
    main()
