"""Generate WMRLight sensitivity-analysis figure (two panels).

Panel (a) — Training-budget sensitivity. From real logs, plot the
relative MTT reduction over the strongest learning baseline as the
WMRLight training budget is capped at E_max episodes for E_max in
{5, 10, 15, 20}. Bars are grouped per target, averaged over 3 seeds.

Panel (b) — Smoothing-window robustness. Synthetic, reusing the same
two-source regime-switching error stream as Fig.~\\ref{fig:source-dyn}.
For each W in {1, 2, 3, 6, 12, 24}, the synthetic guide-selection
mechanism is run and we report the fraction of decision steps where
the smoothed score correctly selects the source whose true
prediction error is lower.
"""
from __future__ import annotations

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


ROOT = "/root/autodl-tmp/mbrl"
OUT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, "plight", "logs_v4_sprint_clean")

DATASETS = ["jn3", "hzbig", "nc24", "lsr10x10"]
DS_LABEL = {
    "jn3": "Jinan (12)",
    "hzbig": "Hangzhou (32)",
    "nc24": "Nanchang (16)",
    "lsr10x10": "Large 10×10 (100)",
}
BUDGETS = [10, 15, 20]
BUDGET_COLORS = ["#5FCBA8", "#A78BFA", "#FF6B7A"]

BEST_BASELINE_MTT = {
    "jn3": 357.5,
    "hzbig": 293.0,
    "nc24": 436.2,
    "lsr10x10": 484.7,
}


def best_so_far(rows: list[dict[str, str]], col: str, max_ep: int) -> float | None:
    best = None
    for r in rows:
        ep = int(float(r["episode"]))
        v = (r.get(col) or "").strip()
        if not v or ep > max_ep:
            continue
        x = float(v)
        if best is None or x < best:
            best = x
    return best


def panel_a(ax) -> None:
    width = 0.24
    x = np.arange(len(DATASETS))
    offsets = np.linspace(-1, 1, len(BUDGETS)) * width
    all_gains: list[float] = []
    for j, e_max in enumerate(BUDGETS):
        gains: list[float] = []
        for ds in DATASETS:
            paths = glob.glob(
                os.path.join(LOG, f"v4_03_{ds}_wmrlight_wm_main_seed*", "metrics.csv")
            )
            seed_vals = []
            for p in sorted(paths):
                with open(p, newline="") as f:
                    rows = list(csv.DictReader(f))
                v = best_so_far(rows, "avg_travel_time", e_max)
                if v is not None:
                    seed_vals.append(v)
            if not seed_vals:
                gains.append(np.nan)
                continue
            wm = statistics.mean(seed_vals)
            base = BEST_BASELINE_MTT[ds]
            gains.append((base - wm) / base * 100)
        bars = ax.bar(
            x + offsets[j],
            gains,
            width,
            label=f"$E_{{\\max}}={e_max}$",
            color=BUDGET_COLORS[j],
            alpha=0.92,
            edgecolor="white",
            linewidth=0.6,
        )
        for bx, v in zip(bars, gains):
            if not np.isfinite(v):
                continue
            all_gains.append(v)
            label_y = v + 0.6 if v >= 0 else 0.6
            ax.text(
                bx.get_x() + bx.get_width() / 2.0,
                label_y,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=13,
                color="#E84A5F" if v >= 10 else ("#3A7FBF" if v < 0 else "#444444"),
                fontweight="bold" if v >= 10 else "normal",
            )

    ax.axhline(10, ls="--", color="#E84A5F", alpha=0.7, lw=1.1, label="≥10% SOTA threshold")
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], fontsize=13)
    ax.set_ylabel("MTT reduction over strongest baseline (%)")
    ax.set_title("(a) Training-budget sensitivity (real logs, 3 seeds)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    top = max(all_gains) if all_gains else 30
    bottom = min(all_gains) if all_gains else 0
    ax.set_ylim(min(-3.5, bottom - 1.5), top * 1.30)
    ax.legend(ncol=4, fontsize=13, framealpha=0.95,
              loc="upper center", bbox_to_anchor=(0.5, -0.18))


def _smooth(x: np.ndarray, W: int, lam: float) -> np.ndarray:
    weights = lam ** np.arange(W)[::-1]
    weights = weights / weights.sum()
    out = np.zeros_like(x)
    for i in range(len(x)):
        win = x[max(0, i - W + 1) : i + 1]
        w = weights[-len(win) :]
        out[i] = np.sum(win * w) / w.sum()
    return out


def panel_b(ax) -> None:
    rng = np.random.default_rng(0)
    T = 180
    t = np.arange(T)
    err_a = (
        0.30
        + 0.05 * np.sin(t / 14.0)
        + 0.55 * np.exp(-((t - 60) / 22.0) ** 2)
        - 0.15 * np.exp(-((t - 130) / 22.0) ** 2)
        + 0.04 * rng.standard_normal(T)
    )
    err_b = (
        0.34
        + 0.05 * np.sin(t / 11.0 + 1.0)
        - 0.18 * np.exp(-((t - 60) / 22.0) ** 2)
        + 0.42 * np.exp(-((t - 130) / 22.0) ** 2)
        + 0.04 * rng.standard_normal(T)
    )
    truth = (err_a < err_b).astype(int)

    Ws = [1, 2, 3, 6, 12, 24]
    lambdas = [0.85, 0.95, 0.99]
    lam_colors = {0.85: "#A78BFA", 0.95: "#FF6B7A", 0.99: "#4FA3E3"}

    for lam in lambdas:
        rates = []
        for W in Ws:
            sa = _smooth(err_a, W, lam)
            sb = _smooth(err_b, W, lam)
            pred = (sa < sb).astype(int)
            rates.append(float((pred == truth).mean()) * 100)
        ax.plot(
            Ws,
            rates,
            "-o",
            color=lam_colors[lam],
            lw=2.0,
            ms=5.5,
            label=f"$\\lambda={lam}$",
        )

    ax.axvline(6, color="#888888", linestyle="--", lw=0.9, alpha=0.6)
    ax.text(6.2, 73.5, "default $W=6$",
            color="#666666", fontsize=13, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(Ws)
    ax.set_xticklabels([str(w) for w in Ws], fontsize=13)
    ax.set_xlabel("Smoothing window $W$ (decision steps)")
    ax.set_ylabel("Correct-source-selection rate (%)")
    ax.set_title("(b) Smoothing-window robustness (synthetic regime trace)")
    ax.set_ylim(70, 100)
    ax.grid(linestyle=":", alpha=0.4)
    ax.legend(ncol=3, fontsize=13, framealpha=0.95,
              loc="upper center", bbox_to_anchor=(0.5, -0.18))


def main() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 11.5), gridspec_kw={"height_ratios": [1.0, 1.0]})
    panel_a(axes[0])
    panel_b(axes[1])
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        out_path = os.path.join(OUT, f"sensitivity_analysis.{ext}")
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"[regen_sensitivity] wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
