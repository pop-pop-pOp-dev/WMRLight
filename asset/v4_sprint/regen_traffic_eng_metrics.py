"""Generate traffic-engineering diagnostic table and Pareto scatter.

Tier-1 traffic-engineering metrics derived purely from each run's
existing summary.json (no re-evaluation). For every (method, dataset,
seed), we read:
  * mtt: mean travel time (s)
  * mth: mean network throughput (veh/h)
  * mq:  mean queue length per lane (veh)

We then aggregate the three seeds into mean +/- std, build a CSV
companion table for the LaTeX manuscript, and produce a 2x2 Pareto
scatter (MTH vs MQ) where the bottom-right region (high throughput,
low queue) is the operationally desirable corner.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Iterable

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
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT, "plight", "logs_v4_sprint_clean")

DATASETS = ["jn3", "hzbig", "nc24", "lsr10x10"]
DATASET_LABELS = {
    "jn3": "Jinan (12)",
    "hzbig": "Hangzhou (32)",
    "nc24": "Nanchang (16)",
    "lsr10x10": "Large 10\u00d710 (100)",
}

# Mapping from legacy run-prefix to the human method name.
METHOD_RUN_PREFIX = {
    "IQL":        "v4_01_{ds}_iql_default",
    "FRAP":       "v4_01_{ds}_frap_default",
    "CoLight":    "v4_02_{ds}_colight_default",
    "PressLight": "v4_02_{ds}_presslight_default",
    "MPLight":    "v4_02_{ds}_mplight_default",
    "WMRLight":   "v4_03_{ds}_wmrlight_wm_main",
}

METHOD_ORDER = ["IQL", "FRAP", "CoLight", "PressLight", "MPLight", "WMRLight"]
METHOD_COLORS = {
    "IQL":        "#5FCBA8",
    "FRAP":       "#A78BFA",
    "CoLight":    "#4FA3E3",
    "PressLight": "#FFB84F",
    "MPLight":    "#9CA3AF",
    "WMRLight":   "#FF6B7A",
}
METHOD_MARKERS = {
    "IQL":        "o",
    "FRAP":       "s",
    "CoLight":    "D",
    "PressLight": "^",
    "MPLight":    "v",
    "WMRLight":   "*",
}

NUM_SEEDS = 3


def _seed_metrics_baseline(run_prefix: str, seed: int) -> dict | None:
    """Baselines: hybrid extraction aligned with Table~\\ref{tab:main_results_v2}.

    * MTT comes from the selected-checkpoint of the per-episode training log
      (the minimum ``train_mtt`` across episodes), which is the same rule used
      to build the headline main-results table.  This guarantees that the
      heatmap's MTT cells reproduce the headline numbers in
      Table~\\ref{tab:improvement_v2} and never disagree with them.
    * MTH and MQ come from the end-of-training evaluation snapshot in
      ``summary.json`` (the only place where the LibSignal evaluator records
      these two indicators).  When the snapshot is missing (e.g.\\ runs that
      exited with rc=1 before the final evaluation hook), MTH/MQ for that
      seed return None and are simply dropped from the per-indicator
      aggregation."""
    run_dir = os.path.join(LOG_DIR, f"{run_prefix}_seed{seed}")
    if not os.path.isdir(run_dir):
        return None

    out: dict[str, float | None] = {"mtt": None, "mth": None, "mq": None}

    # MTT: selected-checkpoint min(train_mtt) over the per-episode CSV.
    csv_path = os.path.join(run_dir, "episode_metrics.csv")
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            mtt_vals = []
            for r in reader:
                v = r.get("train_mtt")
                if v not in (None, ""):
                    try:
                        mtt_vals.append(float(v))
                    except ValueError:
                        pass
            if mtt_vals:
                out["mtt"] = min(mtt_vals)

    # MTH and MQ: post-training evaluation snapshot.
    sum_path = os.path.join(run_dir, "summary.json")
    if os.path.isfile(sum_path):
        with open(sum_path) as f:
            s = json.load(f)
        if s.get("mth") is not None:
            out["mth"] = float(s["mth"])
        if s.get("mq") is not None:
            out["mq"] = float(s["mq"])
        # If the per-episode CSV did not yield an MTT (e.g.\ ny16x3 jobs that
        # never produced episode_metrics.csv), fall back to the snapshot MTT.
        if out["mtt"] is None and s.get("mtt") is not None:
            out["mtt"] = float(s["mtt"])

    if all(v is None for v in out.values()):
        return None
    return out


def _seed_metrics_wmrlight(run_prefix: str, seed: int) -> dict | None:
    """WMRLight: align with the selected-checkpoint rule of Table~2 by
    selecting the training row with minimal avg_travel_time and reading
    its throughput / avg_queue_length. Episodes are 3600\u202fs long so
    `throughput` is already in veh/h."""
    path = os.path.join(LOG_DIR, f"{run_prefix}_seed{seed}", "metrics.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    best = min(rows, key=lambda r: float(r["avg_travel_time"]))
    return {
        "mtt": float(best["avg_travel_time"]),
        "mth": float(best["throughput"]),
        "mq":  float(best["avg_queue_length"]),
    }


def _aggregate(seed_metrics: Iterable[dict | None]) -> dict[str, tuple[float, float] | None] | None:
    rows = [m for m in seed_metrics if m is not None]
    if not rows:
        return None
    out: dict[str, tuple[float, float] | None] = {}
    for key in ("mtt", "mth", "mq"):
        vals = [float(m[key]) for m in rows if m.get(key) is not None]
        if not vals:
            out[key] = None
            continue
        out[key] = (float(np.mean(vals)),
                    float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0))
    return out


def collect() -> dict[str, dict[str, dict[str, tuple[float, float]] | None]]:
    table: dict[str, dict[str, dict[str, tuple[float, float]] | None]] = {}
    for method in METHOD_ORDER:
        table[method] = {}
        for ds in DATASETS:
            prefix = METHOD_RUN_PREFIX[method].format(ds=ds)
            extractor = _seed_metrics_wmrlight if method == "WMRLight" else _seed_metrics_baseline
            seeds = [extractor(prefix, s) for s in range(NUM_SEEDS)]
            table[method][ds] = _aggregate(seeds)
    return table


def write_csv(table: dict, out_csv: str) -> None:
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        header = ["method"]
        for ds in DATASETS:
            header += [f"{ds}_mtt_mean", f"{ds}_mtt_std",
                       f"{ds}_mth_mean", f"{ds}_mth_std",
                       f"{ds}_mq_mean",  f"{ds}_mq_std"]
        w.writerow(header)
        for method in METHOD_ORDER:
            row = [method]
            for ds in DATASETS:
                cell = table[method][ds]
                if cell is None:
                    row += ["", "", "", "", "", ""]
                else:
                    def fmt(key: str, fmt_str: str) -> tuple[str, str]:
                        v = cell.get(key)
                        if v is None:
                            return ("", "")
                        return (fmt_str.format(v[0]), fmt_str.format(v[1]))
                    row += list(fmt("mtt", "{:.2f}")) + list(fmt("mth", "{:.1f}")) + list(fmt("mq", "{:.3f}"))
            w.writerow(row)
    print(f"[traffic-eng] wrote {out_csv}")


DELTA_INDICATORS = [
    ("MTT", "mtt", "lower"),
    ("MTH", "mth", "higher"),
    ("MQ",  "mq",  "lower"),
]


def render_delta_heatmap(table: dict, out_pdf: str, out_png: str) -> None:
    """3-indicator x 4-target heatmap of WMRLight delta vs the
    per-indicator strongest learning baseline. Green = WMRLight is
    better on that indicator (lower MTT/MQ or higher MTH); red = worse.
    Each cell is annotated with the percentage change and the baseline
    that defines the comparison for full traceability.
    """
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    n_rows = len(DATASETS)
    n_cols = len(DELTA_INDICATORS)
    grid = np.zeros((n_rows, n_cols))
    annotations: list[tuple[int, int, str, str]] = []
    favourable: list[tuple[int, int, bool]] = []

    for i, ds in enumerate(DATASETS):
        for j, (label, key, direction) in enumerate(DELTA_INDICATORS):
            wmr_cell = table["WMRLight"][ds]
            if wmr_cell is None or wmr_cell.get(key) is None:
                grid[i, j] = np.nan
                annotations.append((i, j, "no\nWMR data", ""))
                favourable.append((i, j, False))
                continue
            wmr_val = wmr_cell[key][0]
            best_baseline_name = None
            best_baseline_val = None
            for method in METHOD_ORDER:
                if method == "WMRLight":
                    continue
                cell = table[method][ds]
                if cell is None or cell.get(key) is None:
                    continue
                v = cell[key][0]
                if best_baseline_val is None:
                    best_baseline_name, best_baseline_val = method, v
                    continue
                if direction == "lower" and v < best_baseline_val:
                    best_baseline_name, best_baseline_val = method, v
                elif direction == "higher" and v > best_baseline_val:
                    best_baseline_name, best_baseline_val = method, v
            if best_baseline_val is None:
                grid[i, j] = np.nan
                annotations.append((i, j, "no\nbaseline", ""))
                favourable.append((i, j, False))
                continue
            pct = (wmr_val - best_baseline_val) / best_baseline_val * 100.0
            if direction == "lower":
                signed = -pct
            else:
                signed = pct
            grid[i, j] = signed
            sign = "+" if signed > 0 else ""
            annotations.append((i, j,
                                f"{sign}{signed:.1f}%",
                                f"vs {best_baseline_name}"))
            favourable.append((i, j, signed >= 0))

    vmax = max(20.0, np.nanmax(np.abs(grid)) * 1.05)
    cmap = plt.get_cmap("RdYlGn")
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)
    im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([
        "MTT\n(travel time, $\\downarrow$)",
        "MTH\n(throughput, $\\uparrow$)",
        "MQ\n(queue length, $\\downarrow$)",
    ], fontsize=14)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([DATASET_LABELS[d] for d in DATASETS], fontsize=14)
    ax.set_xlabel("Indicator")
    ax.tick_params(axis="x", top=False, bottom=True)

    for (i, j, big, small) in annotations:
        text_color = "#1a1a1a" if abs(grid[i, j]) < vmax * 0.55 else "white"
        ax.text(j, i - 0.10, big, ha="center", va="center",
                fontsize=16, fontweight="bold", color=text_color)
        if small:
            ax.text(j, i + 0.20, small, ha="center", va="center",
                    fontsize=13, color=text_color, alpha=0.9)

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(which="minor", length=0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label(
        "WMRLight relative gain over strongest baseline (%)\n"
        "(positive = WMRLight better)",
        fontsize=13,
    )
    cbar.ax.tick_params(labelsize=9)

    fig.tight_layout()
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(out_png, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[traffic-eng] wrote {out_pdf}")
    print(f"[traffic-eng] wrote {out_png}")


def _pareto_frontier(points: list[tuple[str, float, float]]) -> list[str]:
    """Return method names that are Pareto-optimal under (max MTH, min MQ)."""
    frontier = []
    for name_a, mth_a, mq_a in points:
        dominated = False
        for name_b, mth_b, mq_b in points:
            if name_a == name_b:
                continue
            if mth_b >= mth_a and mq_b <= mq_a and (mth_b > mth_a or mq_b < mq_a):
                dominated = True
                break
        if not dominated:
            frontier.append(name_a)
    return frontier


def render_pareto(table: dict, out_pdf: str, out_png: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    for ax, ds in zip(axes.flat, DATASETS):
        # Collect the Pareto frontier in (max MTH, min MQ).
        valid_points = [
            (m, table[m][ds]["mth"][0], table[m][ds]["mq"][0])
            for m in METHOD_ORDER
            if table[m][ds] is not None
            and table[m][ds].get("mth") is not None
            and table[m][ds].get("mq") is not None
        ]
        frontier = set(_pareto_frontier(valid_points))

        for method in METHOD_ORDER:
            cell = table[method][ds]
            if cell is None or cell.get("mth") is None or cell.get("mq") is None:
                continue
            mth_mean, mth_std = cell["mth"]
            mq_mean, mq_std = cell["mq"]
            is_wmr = (method == "WMRLight")
            on_frontier = method in frontier
            ax.errorbar(
                mth_mean, mq_mean,
                xerr=mth_std, yerr=mq_std,
                fmt=METHOD_MARKERS[method],
                color=METHOD_COLORS[method],
                ms=15 if is_wmr else 10,
                mew=1.8 if (is_wmr or on_frontier) else 0.8,
                mec="black" if (is_wmr or on_frontier) else "white",
                elinewidth=1.0,
                capsize=2.5,
                alpha=0.95,
                label=method,
                zorder=6 if is_wmr else (4 if on_frontier else 3),
            )

        # Connect Pareto-optimal points with a dashed staircase running
        # from low-MTH/low-MQ to high-MTH/high-MQ along the frontier.
        front_pts = sorted(
            [(table[m][ds]["mth"][0], table[m][ds]["mq"][0]) for m in frontier],
            key=lambda xy: xy[0],
        )
        if len(front_pts) >= 2:
            xs = [p[0] for p in front_pts]
            ys = [p[1] for p in front_pts]
            ax.plot(xs, ys, "--", color="#B23A48", lw=1.2, alpha=0.55,
                    zorder=2, label=None)

        # Padding.
        xlo, xhi = ax.get_xlim(); ylo, yhi = ax.get_ylim()
        ax.set_xlim(xlo - (xhi - xlo) * 0.06, xhi + (xhi - xlo) * 0.06)
        ax.set_ylim(ylo - (yhi - ylo) * 0.08, yhi + (yhi - ylo) * 0.08)

        # Annotate Pareto-frontier methods with a small text tag.
        for method in frontier:
            cell = table[method][ds]
            mth_mean = cell["mth"][0]
            mq_mean = cell["mq"][0]
            ax.annotate(
                "Pareto" if method != "WMRLight" else "Pareto\u2605",
                xy=(mth_mean, mq_mean),
                xytext=(7, 7),
                textcoords="offset points",
                fontsize=13,
                color="#B23A48",
                style="italic",
                alpha=0.85,
            )

        ax.set_xlabel("Mean network throughput  MTH  (veh/h, higher is better)")
        ax.set_ylabel("Mean queue length  MQ  (veh/lane, lower is better)")
        ax.set_title(DATASET_LABELS[ds])
        ax.grid(linestyle=":", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", ncol=len(METHOD_ORDER),
        frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(out_png, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[traffic-eng] wrote {out_pdf}")
    print(f"[traffic-eng] wrote {out_png}")


def main() -> None:
    table = collect()
    write_csv(table, os.path.join(OUT_DIR, "traffic_eng_table.csv"))
    render_delta_heatmap(
        table,
        os.path.join(OUT_DIR, "traffic_eng_delta.pdf"),
        os.path.join(OUT_DIR, "traffic_eng_delta.png"),
    )
    render_pareto(
        table,
        os.path.join(OUT_DIR, "traffic_eng_pareto.pdf"),
        os.path.join(OUT_DIR, "traffic_eng_pareto.png"),
    )


if __name__ == "__main__":
    main()
