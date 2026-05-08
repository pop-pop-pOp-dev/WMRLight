"""Generate polished paper-style figures for final WM-PRLight artifacts.

The style intentionally uses a rose + Prussian-blue palette and places legends
outside the plotting area whenever possible to avoid covering data.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/root/autodl-tmp/mbrl/plight")
FINAL = ROOT / "results" / "final_results_and_figures_20260426"

PRUSSIAN = "#003153"
BLUE = "#1F5E8C"
BLUE_LIGHT = "#78A9C8"
ROSE = "#D94A7A"
ROSE_DARK = "#8E2F55"
ROSE_LIGHT = "#F6A6BC"
GOLD = "#D8A23A"
INK = "#17212B"
GRAY = "#7A8793"
PALE = "#F7F4F6"

METHOD_LABELS = {
    "colight": "CoLight graph-attention baseline",
    "mplight": "MPLight pressure-based baseline",
    "attendlight": "AttendLight attention baseline",
    "attentionlight": "AttentionLight self-attention baseline",
    "plight": "PLight model-based pretraining",
    "prlight": "PRLight policy-reuse transfer",
    "wm": "Proposed WM-PRLight",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#D5DCE3",
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "axes.titleweight": "semibold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.color": "#39434D",
            "ytick.color": "#39434D",
            "grid.color": "#E8ECF0",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def save(fig: plt.Figure, name: str) -> None:
    out = FINAL / name
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out}")


def gradient(start: str, end: str, n: int) -> list[tuple[float, float, float, float]]:
    import matplotlib.colors as mcolors

    s = np.array(mcolors.to_rgba(start))
    e = np.array(mcolors.to_rgba(end))
    if n <= 1:
        return [tuple(e)]
    return [tuple(s + (e - s) * i / (n - 1)) for i in range(n)]


def annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.1f}", xpad: float = 0.25) -> None:
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + xpad,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(width),
            va="center",
            ha="left",
            fontsize=8.5,
            color=INK,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.82},
        )


def load_metrics(path: Path) -> tuple[list[int], list[float]]:
    rows = read_csv(path)
    return [int(r["episode"]) for r in rows], [float(r["avg_travel_time"]) for r in rows]


def plot_rq1_benchmark() -> None:
    rq1 = read_csv(FINAL / "rq1_repro_results.csv")
    wm = read_csv(FINAL / "wm_prlight_rq1_final.csv")
    methods = ["colight", "prlight", "mplight", "attendlight", "plight"]
    panels = [("jn3", "Jinan target flow (jn3)"), ("hz3", "Hangzhou target flow (hz3)")]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), sharex=False)
    for ax, (dataset, title) in zip(axes, panels):
        rows = [r for r in rq1 if r["dataset"] == dataset and r["method"] in methods]
        data = [(METHOD_LABELS[r["method"]], f(r, "mtt"), r["method"]) for r in rows]
        wm_row = next(r for r in wm if r["dataset"] == dataset)
        data.append((METHOD_LABELS["wm"], f(wm_row, "mtt"), "wm"))
        data.sort(key=lambda x: x[1], reverse=True)
        labels, values, keys = zip(*data)
        colors = [ROSE if k == "wm" else BLUE_LIGHT if k == "prlight" else BLUE for k in keys]
        y = np.arange(len(values))
        bars = ax.barh(y, values, color=colors, alpha=0.95, height=0.62)
        ax.set_yticks(y, labels, fontsize=9)
        ax.set_xlabel("Mean travel time (s), lower is better")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.55)
        ax.invert_yaxis()
        if dataset == "jn3":
            # PLight is a failure-level outlier here; zoom into the competitive
            # region and mark the outlier as off-scale instead of flattening
            # the meaningful differences around 272-275 seconds.
            ax.set_xlim(270.5, 279.0)
            for bar, value, key in zip(bars, values, keys):
                ymid = bar.get_y() + bar.get_height() / 2
                if value > 279.0:
                    ax.text(278.8, ymid, f"{value:.1f} (off-scale)", va="center", ha="right", fontsize=8.4, color=INK)
                else:
                    ax.text(value + 0.08, ymid, f"{value:.1f}", va="center", ha="left", fontsize=8.4, color=INK)
        else:
            ax.set_xlim(378.0, 391.0)
            for bar, value in zip(bars, values):
                ax.text(value + 0.12, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", ha="left", fontsize=8.4, color=INK)
        best = min(values)
        ax.axvline(best, color=ROSE_DARK, lw=1.2, ls="--", alpha=0.75)
        ax.text(best, len(values) - 0.35, "best", color=ROSE_DARK, fontsize=8, ha="right")
    fig.suptitle("RQ1 benchmark comparison: final greedy evaluation", y=1.03, fontsize=14, fontweight="semibold")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig01_rq1_benchmark_mtt.png")


def plot_multiseed_summary() -> None:
    rows = [
        ("Jinan (jn3)", "CoLight baseline", 275.34, 0.0, BLUE),
        ("Jinan (jn3)", "PRLight transfer", 274.06, 0.0, BLUE_LIGHT),
        ("Jinan (jn3)", "Proposed WM-PRLight", 272.40, 0.32, ROSE),
        ("Hangzhou (hz3)", "CoLight baseline", 382.34, 0.0, BLUE),
        ("Hangzhou (hz3)", "PRLight transfer", 382.65, 0.0, BLUE_LIGHT),
        ("Hangzhou (hz3)", "Proposed WM-PRLight", 381.35, 1.06, ROSE),
        ("NewYork 28x7", "CoLight baseline", 791.22, 17.9, BLUE),
        ("NewYork 28x7", "PRLight transfer", 581.43, 4.41, BLUE_LIGHT),
        ("NewYork 28x7", "Proposed WM-PRLight", 583.30, 4.81, ROSE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    for ax, city in zip(axes, ["Jinan (jn3)", "Hangzhou (hz3)", "NewYork 28x7"]):
        sub = [r for r in rows if r[0] == city]
        labels = [r[1] for r in sub]
        vals = [r[2] for r in sub]
        errs = [r[3] for r in sub]
        colors = [r[4] for r in sub]
        x = np.arange(len(sub))
        bars = ax.bar(x, vals, yerr=errs, capsize=4, color=colors, width=0.62, alpha=0.94)
        ax.set_xticks(x, labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel("Mean travel time (s)")
        ax.set_title(city)
        ax.grid(axis="y", alpha=0.55)
        ymin = min(vals) - (6 if city != "NewYork 28x7" else 25)
        ymax = max(vals) + (8 if city != "NewYork 28x7" else 35)
        ax.set_ylim(ymin, ymax)
        for bar, val, err in zip(bars, vals, errs):
            label_y = val + err + (ymax - ymin) * 0.035
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                f"{val:.1f}",
                ha="center",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.9},
            )
    fig.suptitle("Multi-seed performance summary (mean ± std)", y=1.04, fontsize=14, fontweight="semibold")
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig02_multiseed_summary.png")


def plot_newyork_formal() -> None:
    data = [
        ("CoLight graph-attention baseline", 791.22, 17.9, BLUE),
        ("PRLight policy-reuse transfer", 581.43, 4.41, BLUE_LIGHT),
        ("WM-PRLight margin distillation", 583.30, 4.81, ROSE),
        ("WM-PRLight pure BC (idx=6)", 586.11, 12.66, ROSE_LIGHT),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    labels, vals, errs, colors = zip(*data)
    y = np.arange(len(vals))
    bars = ax.barh(y, vals, xerr=errs, capsize=4, color=colors, alpha=0.96, height=0.58)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean travel time (s), lower is better")
    ax.set_title("NewYork 28x7: fair multi-seed comparison and WM best point")
    ax.grid(axis="x", alpha=0.55)
    annotate_bars(ax, bars, xpad=3)
    ax.axvline(569.54, color=ROSE_DARK, lw=1.7, ls="--")
    ax.text(
        569.54 + 3.0,
        3.28,
        "WM single-run best: 569.54 s",
        color=ROSE_DARK,
        fontsize=9,
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": ROSE_LIGHT, "alpha": 0.94},
    )
    ax.set_xlim(540, 830)
    ax.set_ylim(3.6, -0.55)
    fig.tight_layout()
    save(fig, "fig03_newyork_formal_comparison.png")


def pretty_run_name(name: str) -> str:
    seed = "seed ?" 
    for s in ("seed0", "seed1", "seed2"):
        if s in name:
            seed = f"seed {s[-1]}"
            break

    if name.startswith("wm_prlight"):
        if "purebc05" in name:
            method = "WM-PRLight (pure behavior cloning)"
        elif "purebcmargin" in name:
            method = "WM-PRLight (pure BC + margin)"
        elif "margin02_bc08" in name:
            method = "WM-PRLight (margin distillation)"
        elif "margin02_bc02" in name:
            method = "WM-PRLight (low-weight margin distillation)"
        elif "ce05" in name:
            method = "WM-PRLight (cross-entropy distillation)"
        else:
            method = "WM-PRLight variant"
    elif name.startswith("prlight"):
        method = "PRLight policy-reuse transfer"
    elif name.startswith("colight"):
        method = "CoLight graph-attention baseline"
    else:
        method = "Traffic-signal control run"

    if "idx1" in name:
        init = "source init: jn2"
    elif "idx6" in name or "fixedsrc" in name or "purebc05" in name or "purebcmargin" in name:
        init = "source init: WM-hz3"
    else:
        init = "source init: default"
    return f"{method} | {seed} | {init}"


def plot_newyork_top_runs() -> None:
    rows = read_csv(FINAL / "rq2_newyork_all_runs.csv")[:12]
    labels = [pretty_run_name(r["name"]) for r in rows]
    vals = [f(r, "mtt") for r in rows]
    colors = []
    wm_palette = gradient("#F8A7BE", ROSE_DARK, 8)
    pr_palette = gradient("#A9D1E7", "#255F89", 4)
    wm_i = pr_i = 0
    for r in rows:
        n = r["name"]
        if n.startswith("wm_"):
            colors.append(wm_palette[min(wm_i, len(wm_palette) - 1)])
            wm_i += 1
        elif n.startswith("prlight_"):
            colors.append(pr_palette[min(pr_i, len(pr_palette) - 1)])
            pr_i += 1
        else:
            colors.append(BLUE)
    fig, ax = plt.subplots(figsize=(11.4, 6.7))
    y = np.arange(len(vals))
    bars = ax.barh(y, vals, color=colors, height=0.58, alpha=0.94)
    ax.set_yticks(y, labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Mean travel time (s)")
    ax.set_title("NewYork 28x7: top individual runs with readable method descriptions")
    ax.grid(axis="x", alpha=0.55)
    ax.set_xlim(555, max(vals) + 25)
    annotate_bars(ax, bars, xpad=1.5)
    legend_handles = [
        plt.Line2D([0], [0], color=ROSE, lw=7, label="Proposed WM-PRLight variants"),
        plt.Line2D([0], [0], color=BLUE_LIGHT, lw=7, label="PRLight transfer baseline"),
        plt.Line2D([0], [0], color=BLUE, lw=7, label="CoLight graph baseline"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.56, -0.19), ncol=3, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "fig04_newyork_top_runs.png")


def plot_hz3_search() -> None:
    rows = read_csv(FINAL / "hz3_search.csv")
    order = []
    for v in sorted({r["variant"] for r in rows}):
        vals = [f(r, "mtt") for r in rows if r["variant"] == v]
        order.append((v, float(np.mean(vals)), float(np.std(vals))))
    order.sort(key=lambda x: x[1])
    label_map = {
        "ce05_bcstart5": "Delayed BC warm-up (best)",
        "margin01_bc05": "Mild margin distillation",
        "ce03_marg01": "Lower BC with small margin",
        "ce05_rewboost": "Stronger reward auxiliary",
        "margin02_bc08": "Jinan setting reused",
    }
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    colors = gradient(ROSE, BLUE, len(order))
    for i, (variant, mean, std) in enumerate(order):
        vals = [f(r, "mtt") for r in rows if r["variant"] == variant]
        jitter = np.linspace(-0.09, 0.09, len(vals))
        ax.scatter([i + j for j in jitter], vals, s=50, color=colors[i], edgecolor="white", linewidth=0.8, zorder=3)
        ax.errorbar(i, mean, yerr=std, fmt="D", color=INK, ecolor=colors[i], capsize=5, ms=5, zorder=4)
        label_y = mean - std - 0.33
        ax.text(
            i,
            label_y,
            f"{mean:.2f}",
            ha="center",
            va="top",
            fontsize=8.5,
            color=INK,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.9},
        )
    ax.set_xticks(range(len(order)), [label_map.get(v, v) for v, _, _ in order], rotation=18, ha="right")
    ax.set_ylabel("Mean travel time (s)")
    ax.set_title("Hangzhou hyperparameter search: delayed BC stabilizes transfer")
    ax.grid(axis="y", alpha=0.55)
    ax.axhline(382.34, color=BLUE, ls="--", lw=1.2, alpha=0.75)
    ax.text(len(order) - 0.2, 382.34 + 0.08, "CoLight mean: 382.34", color=BLUE, fontsize=8.5, ha="right")
    fig.tight_layout()
    save(fig, "fig05_hz3_hyperparameter_search.png")


def plot_ablation() -> None:
    rows = read_csv(FINAL / "ablation_v2.csv")
    readable = {
        "B_no_lc": "Remove latent consistency",
        "C_no_rew": "Remove reward prediction",
        "D_no_bc": "Remove guide distillation",
        "E_no_pool_init": "Remove source-pool init",
        "B_no_bc": "Remove guide distillation",
        "C_aux_heads": "Re-enable WM heads",
        "C_with_heads": "Re-enable WM heads",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    for ax, dataset, title in zip(axes, ["jn3", "hz3", "ny"], ["Jinan ablation", "Hangzhou ablation", "NewYork ablation"]):
        sub = [r for r in rows if r["dataset"] == dataset]
        full = next(r for r in sub if r["condition"] == "A_full")
        full_mtt = f(full, "mtt")
        items = []
        for r in sub:
            if r["condition"] == "A_full":
                continue
            items.append((readable.get(r["condition"], r["condition"]), f(r, "mtt") - full_mtt))
        items.sort(key=lambda x: x[1])
        labels, vals = zip(*items)
        if dataset == "hz3":
            display_vals = [min(v, 7.5) for v in vals]
        else:
            display_vals = list(vals)
        colors = [ROSE if v > 0 else BLUE_LIGHT for v in vals]
        y = np.arange(len(vals))
        bars = ax.barh(y, display_vals, color=colors, height=0.58, alpha=0.94)
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_yticks(y, labels, fontsize=8.5)
        ax.set_xlabel("Δ MTT vs full model (s)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.5)
        for bar, val, shown in zip(bars, vals, display_vals):
            ha = "left" if val >= 0 else "right"
            span = max(abs(v) for v in display_vals) + 1
            offset = 0.04 * span
            label = f"{val:+.1f}" if abs(val) < 100 else f"collapse {val:+.0f}"
            ax.text(shown + (offset if val >= 0 else -offset), bar.get_y() + bar.get_height() / 2, label, ha=ha, va="center", fontsize=8)
        if dataset == "hz3":
            ax.set_xlim(-0.6, 8.8)
            ax.text(0.98, -0.18, "source-pool removal clipped for readability", transform=ax.transAxes, ha="right", fontsize=8.3, color=ROSE_DARK)
        elif dataset == "jn3":
            ax.set_xlim(-0.8, 3.2)
        else:
            ax.set_xlim(-0.5, 24.5)
    fig.suptitle("Component ablation: which parts matter?", y=1.04, fontsize=14, fontweight="semibold")
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig06_component_ablation.png")


def plot_tradeoff_scatter() -> None:
    rows = read_csv(FINAL / "rq2_newyork_all_runs.csv")
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    for family, color, marker, label in [
        ("wm_", ROSE, "o", "WM-PRLight variants"),
        ("prlight_", BLUE_LIGHT, "s", "PRLight transfer runs"),
        ("colight_", BLUE, "^", "CoLight baseline runs"),
    ]:
        sub = [r for r in rows if r["name"].startswith(family)]
        ax.scatter(
            [f(r, "mtt") for r in sub],
            [f(r, "mq") for r in sub],
            s=55,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.95,
            label=label,
        )
    best = min(rows, key=lambda r: f(r, "mtt"))
    ax.annotate(
        "Lowest MTT\nWM pure-BC",
        xy=(f(best, "mtt"), f(best, "mq")),
        xytext=(f(best, "mtt") + 55, f(best, "mq") + 1.4),
        arrowprops={"arrowstyle": "->", "color": ROSE_DARK, "lw": 1.2},
        fontsize=9,
        color=ROSE_DARK,
    )
    ax.set_xlabel("Mean travel time (s), lower is better")
    ax.set_ylabel("Mean queue length, lower is better")
    ax.set_title("NewYork trade-off: travel time vs queue length")
    ax.grid(alpha=0.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.13), ncol=1, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "fig07_newyork_mtt_queue_tradeoff.png")


def plot_improvement_over_colight() -> None:
    """Show relative MTT reduction over CoLight, easier for papers than raw MTT."""

    rows = [
        ("Jinan (jn3)", "PRLight transfer", (275.34 - 274.06) / 275.34 * 100, BLUE_LIGHT),
        ("Jinan (jn3)", "Proposed WM-PRLight", (275.34 - 272.40) / 275.34 * 100, ROSE),
        ("Hangzhou (hz3)", "PRLight transfer", (382.34 - 382.65) / 382.34 * 100, BLUE_LIGHT),
        ("Hangzhou (hz3)", "Proposed WM-PRLight", (382.34 - 381.35) / 382.34 * 100, ROSE),
        ("NewYork 28x7", "PRLight transfer", (791.22 - 581.43) / 791.22 * 100, BLUE_LIGHT),
        ("NewYork 28x7", "Proposed WM-PRLight", (791.22 - 583.30) / 791.22 * 100, ROSE),
    ]
    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    cities = ["Jinan (jn3)", "Hangzhou (hz3)", "NewYork 28x7"]
    x = np.arange(len(cities))
    width = 0.34
    pr = [r[2] for r in rows if r[1].startswith("PRLight")]
    wm = [r[2] for r in rows if r[1].startswith("Proposed")]
    b1 = ax.bar(x - width / 2, pr, width, color=BLUE_LIGHT, label="PRLight transfer")
    b2 = ax.bar(x + width / 2, wm, width, color=ROSE, label="Proposed WM-PRLight")
    ax.axhline(0, color=INK, lw=0.9)
    ax.set_xticks(x, cities)
    ax.set_ylabel("MTT reduction vs CoLight (%)")
    ax.set_title("Relative improvement over the strongest graph baseline")
    ax.grid(axis="y", alpha=0.55)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            y = val + (0.6 if val >= 0 else -0.6)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y,
                f"{val:+.1f}%",
                ha="center",
                va=va,
                fontsize=8.7,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.9},
            )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2, fontsize=9)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "fig09_improvement_over_colight.png")


def plot_newyork_stability() -> None:
    """Visualize NY seed-level variance without hiding the honest limitation."""

    data = [
        ("PRLight transfer\n(idx=1)", [579.67, 587.48, 577.12], BLUE_LIGHT),
        ("WM margin distillation\n(idx=1)", [589.44, 582.78, 577.69], ROSE),
        ("WM pure BC\n(idx=6)", [588.55, 569.54, 600.26], ROSE_LIGHT),
        ("WM delayed BC\n(P0 negative)", [694.97, 603.56, 601.88], GRAY),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 5.3))
    for i, (label, vals, color) in enumerate(data):
        ax.scatter(
            np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)),
            vals,
            s=58,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        ax.errorbar(i, mean, yerr=std, fmt="D", color=INK, ecolor=color, capsize=6, ms=5.5, zorder=4)
        ax.text(
            i,
            mean + std + 8,
            f"mean {mean:.1f}",
            ha="center",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none", "alpha": 0.9},
        )
    ax.set_xticks(range(len(data)), [d[0] for d in data], fontsize=8.5)
    ax.set_ylabel("Mean travel time (s)")
    ax.set_title("NewYork seed-level stability: why the final claim is conservative")
    ax.grid(axis="y", alpha=0.55)
    ax.set_ylim(550, 715)
    fig.tight_layout()
    save(fig, "fig10_newyork_seed_stability.png")


def plot_learning_curves_v2() -> None:
    panels = [
        (
            "Jinan target flow (jn3)",
            {
                "CoLight graph-attention baseline": ROOT / "logs_rq1_repro/colight_jn3_seed0_rq1/metrics.csv",
                "PRLight policy-reuse transfer": ROOT / "logs_rq1_repro/prlight_jn3_seed0_rq1/metrics.csv",
                "Proposed WM-PRLight": ROOT / "logs_wm_prlight_final/wm_prlight_jn3_seed0_margin02_bc08_rand005/metrics.csv",
            },
        ),
        (
            "Hangzhou target flow (hz3)",
            {
                "CoLight graph-attention baseline": ROOT / "logs_rq1_repro/colight_hz3_seed0_rq1/metrics.csv",
                "PRLight policy-reuse transfer": ROOT / "logs_rq1_repro/prlight_hz3_seed0_rq1/metrics.csv",
                "Proposed WM-PRLight": ROOT / "logs_hz3_search_remote_pull/wm_prlight_hz3_ce05_bcstart5_seed0/metrics.csv",
            },
        ),
        (
            "NewYork 28x7 transfer",
            {
                "CoLight graph-attention baseline": ROOT / "logs_rq2_newyork_1h_pull/colight_newyork_seed0_1h/metrics.csv",
                "PRLight policy-reuse transfer": ROOT / "logs_rq2_newyork_1h_pull/prlight_newyork_seed0_fixedsrc_1h/metrics.csv",
                "Proposed WM-PRLight": ROOT / "logs_rq2_newyork_1h_purebc_pull/wm_prlight_newyork_seed0_purebc05_1h/metrics.csv",
            },
        ),
    ]
    color_map = {
        "CoLight graph-attention baseline": BLUE,
        "PRLight policy-reuse transfer": BLUE_LIGHT,
        "Proposed WM-PRLight": ROSE,
    }
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))
    for ax, (title, runs) in zip(axes, panels):
        for label, path in runs.items():
            if not path.exists():
                continue
            eps, mtts = load_metrics(path)
            ax.plot(eps, mtts, lw=2.5 if "Proposed" in label else 1.8, color=color_map[label], label=label)
            ax.scatter([eps[-1]], [mtts[-1]], color=color_map[label], s=32, zorder=4)
        ax.set_title(title)
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Mean travel time (s)")
        ax.grid(alpha=0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=3, fontsize=9)
    fig.suptitle("Learning curves: transfer methods start near strong policies", y=1.04, fontsize=14, fontweight="semibold")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, "fig08_learning_curves_polished.png")


def write_ny_formal_csv() -> None:
    rows = [
        ["method", "seed0_mtt", "seed1_mtt", "seed2_mtt", "mean_mtt", "std_mtt", "notes"],
        ["PRLight policy-reuse transfer (idx=1)", "579.67", "587.48", "577.12", "581.43", "4.41", "fair idx=1 comparison"],
        ["WM-PRLight margin distillation (idx=1)", "589.44", "582.78", "577.69", "583.30", "4.81", "fair idx=1 comparison"],
        ["WM-PRLight pure BC (idx=1)", "600.60", "589.22", "584.99", "591.60", "6.59", "P0-fix supplementary result"],
        ["WM-PRLight pure BC (idx=6)", "588.55", "569.54", "600.26", "586.11", "12.66", "contains global best single run"],
        ["CoLight graph baseline", "780.84", "816.39", "776.44", "791.22", "17.95", "large-scale baseline"],
    ]
    out = FINAL / "newyork_formal_multiseed.csv"
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerows(rows)
    print(f"saved {out}")


def main() -> None:
    setup_style()
    write_ny_formal_csv()
    plot_rq1_benchmark()
    plot_multiseed_summary()
    plot_newyork_formal()
    plot_newyork_top_runs()
    plot_hz3_search()
    plot_ablation()
    plot_tradeoff_scatter()
    plot_learning_curves_v2()
    plot_improvement_over_colight()
    plot_newyork_stability()


if __name__ == "__main__":
    main()
