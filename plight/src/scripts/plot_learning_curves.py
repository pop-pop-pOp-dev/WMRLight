"""Plot MTT-vs-episode learning curves for jn3 / hz3 / newyork (seed=0).

Three side-by-side subplots compare the SOTA WM-PRLight against CoLight and PRLight.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path("/root/autodl-tmp/mbrl/plight")
OUT_PNG = ROOT / "results" / "learning_curves.png"

PANELS = [
    {
        "title": "Jinan (jn3, within-network)",
        "runs": {
            "CoLight": ROOT / "logs_rq1_repro/colight_jn3_seed0_rq1/metrics.csv",
            "PRLight": ROOT / "logs_rq1_repro/prlight_jn3_seed0_rq1/metrics.csv",
            "WM-PRLight (margin02_bc08)": ROOT
            / "logs_wm_prlight_final/wm_prlight_jn3_seed0_margin02_bc08_rand005/metrics.csv",
        },
    },
    {
        "title": "Hangzhou (hz3, within-network)",
        "runs": {
            "CoLight": ROOT / "logs_rq1_repro/colight_hz3_seed0_rq1/metrics.csv",
            "PRLight": ROOT / "logs_rq1_repro/prlight_hz3_seed0_rq1/metrics.csv",
            "WM-PRLight (ce05_bcstart5)": ROOT
            / "logs_hz3_search_remote_pull/wm_prlight_hz3_ce05_bcstart5_seed0/metrics.csv",
        },
    },
    {
        "title": "New York (cross-network, 1h profile)",
        "runs": {
            "CoLight": ROOT / "logs_rq2_newyork_1h_pull/colight_newyork_seed0_1h/metrics.csv",
            "PRLight": ROOT
            / "logs_rq2_newyork_1h_pull/prlight_newyork_seed0_fixedsrc_1h/metrics.csv",
            "WM-PRLight (pure_bc)": ROOT
            / "logs_rq2_newyork_1h_purebc_pull/wm_prlight_newyork_seed0_purebc05_1h/metrics.csv",
        },
    },
]

COLORS = {
    "CoLight": "#1f77b4",
    "PRLight": "#ff7f0e",
}
WM_COLOR = "#2ca02c"


def load_curve(path: Path) -> tuple[list[int], list[float]]:
    eps, mtts = [], []
    with path.open() as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            eps.append(int(row["episode"]))
            mtts.append(float(row["avg_travel_time"]))
    return eps, mtts


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for ax, panel in zip(axes, PANELS):
        for label, path in panel["runs"].items():
            if not path.exists():
                print(f"[skip] {label}: {path} missing")
                continue
            eps, mtts = load_curve(path)
            color = COLORS.get(label) or WM_COLOR
            lw = 2.4 if "WM-" in label else 1.6
            ls = "-"
            ax.plot(eps, mtts, label=label, color=color, lw=lw, ls=ls)
            ax.scatter([eps[-1]], [mtts[-1]], color=color, s=28, zorder=5)
        ax.set_title(panel["title"], fontsize=11)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Mean Travel Time (s)  ↓ lower = better")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="best", framealpha=0.85)
    fig.suptitle(
        "WM-PRLight learning curves vs CoLight / PRLight (seed=0)",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
