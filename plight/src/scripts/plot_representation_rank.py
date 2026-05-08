"""Plot the representation-rank diagnostic as a paper-ready figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROSE = "#C84B68"
PRUSSIAN = "#1F3A5F"


def main():
    plight_root = Path(__file__).resolve().parents[2]
    rec_path = plight_root / "results" / "representation_rank.json"
    out_path = plight_root / "results" / "final_results_and_figures_20260426" / "fig11_representation_rank.png"
    records = json.loads(rec_path.read_text())

    labels = []
    n_intersections = []
    prlight_rank = []
    wm_rank = []
    for r in records:
        labels.append(r["name"])
        n_intersections.append(r["num_agents"])
        prlight_rank.append(r.get("prlight", {}).get("effective_rank", np.nan))
        wm_rank.append(r.get("wm", {}).get("effective_rank", np.nan))

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 4.2))

    x = np.arange(len(labels), dtype=float)
    bw = 0.35
    bars1 = ax.bar(x - bw / 2, prlight_rank, bw, color=PRUSSIAN,
                   edgecolor="white", linewidth=1.0,
                   label="PRLight (no WM heads)")
    bars2 = ax.bar(x + bw / 2, wm_rank, bw, color=ROSE,
                   edgecolor="white", linewidth=1.0,
                   label="WM-PRLight (with WM heads)")

    for bar in bars1:
        h = bar.get_height()
        if not np.isnan(h):
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=PRUSSIAN)
    for bar in bars2:
        h = bar.get_height()
        if not np.isnan(h):
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=ROSE)

    for xi, (pr, wm) in enumerate(zip(prlight_rank, wm_rank)):
        if np.isnan(pr) or np.isnan(wm):
            continue
        delta = wm - pr
        sign = "+" if delta >= 0 else ""
        ax.annotate(
            f"$\\Delta = {sign}{delta:.2f}$",
            xy=(xi, max(pr, wm) + 0.6),
            ha="center", va="bottom",
            fontsize=10,
            color="#444444",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Encoder effective rank (entropy)", fontsize=11)
    ax.set_ylim(0.0, max(max(prlight_rank), max(wm_rank)) * 1.25 + 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")
    # also a CSV for convenience
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w") as f:
        f.write("scenario,N,prlight_eff_rank,wm_eff_rank,delta\n")
        for lab, n, pr, wm in zip(labels, n_intersections, prlight_rank, wm_rank):
            f.write(f"{lab},{n},{pr:.4f},{wm:.4f},{wm-pr:.4f}\n")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
