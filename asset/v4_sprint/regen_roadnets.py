"""Generate Fig 4-style road network topology visualisation for the four
public CityFlow targets used in this paper.

Reads the actual roadnet JSON files shipped with the codebase, extracts
intersection coordinates and road polylines, and plots them in a 2x2
grid with academic styling matching the topology figure of
Shao et al., 2026 (Transportation Research Part C).

Usage::

    python regen_roadnets.py
"""
from __future__ import annotations

import json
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

DATASETS = [
    ("jn3",      "Jinan   (12 ctrl., 3$\\times$4 grid, mean link 588 m)",
     "/root/autodl-tmp/mbrl/plight/data/Jinan/3_4/roadnet_3_4.json"),
    ("hzbig",    "Hangzhou   (32 ctrl., heterogeneous, mean link 700 m)",
     "/root/autodl-tmp/mbrl/plight/data/Hangzhou/4_4_hetero/roadnet_4X4.json"),
    ("nc24",     "Nanchang   (16 ctrl., 4$\\times$4 corridor, 300 m link)",
     "/root/autodl-tmp/mbrl/plight/data/Nanchang/nc24/roadnet_nc24.json"),
    ("lsr10x10", "Large 10×10   (100 ctrl., synthetic grid, 300 m link)",
     "/root/autodl-tmp/mbrl/plight/data/LibSignal/10_10/roadnet_10_10.json"),
]

ROAD_COLOR = "#7A8AAA"
NODE_4WAY = "#4FA3E3"
NODE_3WAY = "#FF6B7A"
NODE_1WAY = "#A78BFA"
NODE_VIRT = "#D8D8E0"


def classify(intersections, roads):
    """Return a dict id->category among {real4, real3, real1, virtual}.

    Uses unique neighbour count via the road list to distinguish full
    crossings, T-junctions, and 1-way boundary stubs.
    """
    road_by_id = {r["id"]: r for r in roads}
    deg = {}
    for i in intersections:
        neighbours = set()
        for rid in i.get("roads", []):
            r = road_by_id.get(rid)
            if r is None:
                continue
            other = r["endIntersection"] if r["startIntersection"] == i["id"] else r["startIntersection"]
            neighbours.add(other)
        deg[i["id"]] = len(neighbours)
    cats = {}
    for i in intersections:
        if i.get("virtual", False):
            cats[i["id"]] = "virtual"
            continue
        d = deg.get(i["id"], 4)
        if d >= 4:
            cats[i["id"]] = "real4"
        elif d == 3:
            cats[i["id"]] = "real3"
        else:
            cats[i["id"]] = "real1"
    return cats


def load_network(path):
    j = json.load(open(path))
    inters = j["intersections"]
    roads = j["roads"]
    cats = classify(inters, roads)

    pts = []
    for i in inters:
        x = i["point"]["x"]
        y = i["point"]["y"]
        pts.append((i["id"], x, y, cats[i["id"]]))

    segs = []
    for r in roads:
        ps = r.get("points", [])
        if len(ps) < 2:
            continue
        xs = [p["x"] for p in ps]
        ys = [p["y"] for p in ps]
        segs.append((xs, ys))
    return pts, segs


def plot_network(ax, name, title, path):
    pts, segs = load_network(path)

    for xs, ys in segs:
        ax.plot(xs, ys, "-", color=ROAD_COLOR, lw=0.55, alpha=0.65, zorder=1)

    for _id, x, y, cat in pts:
        if cat == "virtual":
            ax.plot(x, y, "o", ms=2.8, mfc=NODE_VIRT, mec="white", mew=0.4, zorder=2)
        elif cat == "real3":
            ax.plot(x, y, "o", ms=4.6, mfc=NODE_3WAY, mec="white", mew=0.6, zorder=5)
        elif cat == "real1":
            ax.plot(x, y, "o", ms=4.4, mfc=NODE_1WAY, mec="white", mew=0.6, zorder=4)
        else:
            ax.plot(x, y, "o", ms=4.6, mfc=NODE_4WAY, mec="white", mew=0.6, zorder=3)

    xs_all = [x for _, x, _, _ in pts]
    ys_all = [y for _, _, y, _ in pts]
    pad_x = (max(xs_all) - min(xs_all)) * 0.05 + 50
    pad_y = (max(ys_all) - min(ys_all)) * 0.05 + 50
    ax.set_xlim(min(xs_all) - pad_x, max(xs_all) + pad_x)
    ax.set_ylim(min(ys_all) - pad_y, max(ys_all) + pad_y)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=15, pad=8)
    ax.set_xlabel("x (m)", fontsize=13)
    ax.set_ylabel("y (m)", fontsize=13)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(linestyle=":", alpha=0.35, lw=0.6)
    ax.set_axisbelow(True)

    n4 = sum(1 for _, _, _, c in pts if c == "real4")
    n3 = sum(1 for _, _, _, c in pts if c == "real3")
    n1 = sum(1 for _, _, _, c in pts if c == "real1")
    n_v = sum(1 for _, _, _, c in pts if c == "virtual")
    n_e = len(segs)
    txt = f"4-way: {n4}    3-way: {n3}    1-way: {n1}\nvirtual: {n_v}    roads: {n_e}"
    ax.text(0.02, 0.98, txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=13, color="#222222",
            bbox=dict(facecolor="white", edgecolor="#cccccc",
                      alpha=0.92, pad=2.5, boxstyle="round,pad=0.3"))


def main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, (name, title, path) in zip(axes.flatten(), DATASETS):
        plot_network(ax, name, title, path)

    legend_handles = [
        plt.Line2D([0], [0], color=ROAD_COLOR, lw=1.3, label="Road segment"),
        plt.Line2D([0], [0], marker="o", lw=0, mfc=NODE_4WAY, mec="white", mew=0.6,
                   ms=8, label="Controllable 4-way junction"),
        plt.Line2D([0], [0], marker="o", lw=0, mfc=NODE_3WAY, mec="white", mew=0.6,
                   ms=8, label="Controllable 3-way junction"),
        plt.Line2D([0], [0], marker="o", lw=0, mfc=NODE_1WAY, mec="white", mew=0.6,
                   ms=8, label="Controllable 1-way stub"),
        plt.Line2D([0], [0], marker="o", lw=0, mfc=NODE_VIRT, mec="white", mew=0.4,
                   ms=6, label="Virtual boundary node"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.005), ncol=5,
               fontsize=14, frameon=False)

    plt.tight_layout(rect=[0, 0.025, 1, 1])
    for ext, dpi in [("png", 160), ("pdf", 300)]:
        out_path = os.path.join(OUT, f"roadnet_topology.{ext}")
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"[regen_roadnets] wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
