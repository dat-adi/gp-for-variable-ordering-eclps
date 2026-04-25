"""
Plot 2: Per-type mean BT breakdown — grouped bar chart.

For each graph size (n=30, 50, 100), shows mean BT per graph type
(ER, planted-partition, random-regular) for DSATUR vs adaptive_c5.0.
Outputs papers/figures/per_type_breakdown.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT    = Path(__file__).parent.parent
SCRATCH = ROOT / "data" / "scratch"
OUT     = ROOT / "papers" / "figures" / "per_type_breakdown.pdf"

NS          = [30, 50, 100]
TYPE_ORDER  = ["er", "planted_partition", "random_regular"]
TYPE_LABELS = {"er": "ER", "planted_partition": "Planted", "random_regular": "Regular"}

COLORS = {"dsatur": "#4878d0", "adaptive_c5.0": "#d62728"}
LABELS = {"dsatur": "DSATUR", "adaptive_c5.0": "adaptive\_c5.0"}


def type_ratio(adaptive_bts: list[int], dsatur_bts: list[int],
               graph_types: list[str]) -> dict[str, float]:
    """Mean per-graph BT ratio (adaptive / DSATUR) grouped by graph type.
    Graphs where both counts are 0 contribute ratio 1.0."""
    buckets: dict[str, list[float]] = {}
    for a, d, gt in zip(adaptive_bts, dsatur_bts, graph_types):
        if a < 0 or d < 0:
            continue
        ratio = 1.0 if (d == 0 and a == 0) else (float("inf") if d == 0 else a / d)
        if ratio != float("inf"):
            buckets.setdefault(gt, []).append(ratio)
    return {gt: sum(v) / len(v) for gt, v in buckets.items()}


def load_data():
    data = {}
    for n in NS:
        with open(SCRATCH / f"eval_results_n{n}.json") as f:
            d = json.load(f)
        graph_types = d["graph_type"]
        data[n] = type_ratio(d["adaptive_c5.0"], d["dsatur"], graph_types)
    return data


def main():
    data = load_data()   # data[n][gt] = mean BT ratio

    n_types  = len(TYPE_ORDER)
    bar_w    = 0.45
    group_gap = 0.5

    fig, ax = plt.subplots(figsize=(7.5, 4.0))

    type_xticks: list[float] = []
    type_xticklabels: list[str] = []
    x = 0.0

    for n in NS:
        group_start = x
        for gt in TYPE_ORDER:
            val = data[n].get(gt, 1.0)
            color = "#d62728" if val < 1.0 else "#888888"
            ax.bar(x, val, bar_w, color=color, zorder=3)
            type_xticks.append(x)
            type_xticklabels.append(TYPE_LABELS[gt])
            x += bar_w + 0.15
        # n-group label
        center = (group_start + x - 0.15) / 2
        ax.annotate(f"$n={n}$", xy=(center, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -28), textcoords="offset points",
                    ha="center", fontsize=10, fontweight="bold")
        x += group_gap

    ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--", zorder=2,
               label="DSATUR (ratio = 1.0)")
    ax.set_ylabel("BT ratio  (adaptive\_c5.0 / DSATUR)", fontsize=11)
    ax.set_ylim(0.4, 1.15)
    ax.set_xticks(type_xticks)
    ax.set_xticklabels(type_xticklabels, fontsize=8.5)
    ax.set_xlim(left=-0.3)

    # Colour legend
    import matplotlib.patches as mpatches
    below = mpatches.Patch(color="#d62728", label="adaptive\_c5.0 improves")
    equal = mpatches.Patch(color="#888888", label="no change (ratio ≈ 1.0)")
    ax.legend(handles=[below, equal,
                        plt.Line2D([0], [0], color="black", linestyle="--", lw=1)],
              labels=["adaptive\\_c5.0 improves", "no change (ratio ≈ 1.0)", "DSATUR baseline"],
              fontsize=8.5, loc="lower left")

    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
