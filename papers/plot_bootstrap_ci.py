"""
Plot 3: Bootstrap 95% CI forest plot for BT ratio.

Reads eval_results_n{N}_bootstrap_ci.json for each scale.
Draws horizontal CI bands, one row per (method, n) combination,
grouped by n. Vertical dashed line at 1.0 = DSATUR.
Outputs papers/figures/bootstrap_ci_forest.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT    = Path(__file__).parent.parent
SCRATCH = ROOT / "data" / "scratch"
OUT     = ROOT / "papers" / "figures" / "bootstrap_ci_forest.pdf"

NS = [30, 50, 100]

# (ci_key, display_label, color)
METHODS = [
    ("adaptive_c5.0", "adaptive\\_c5.0", "#d62728"),
    ("res_dsatur",    "res. DSATUR",     "#2ca02c"),
    ("ido",           "IDO",             "#9467bd"),
]


def load_ci():
    ci: dict[int, dict] = {}
    for n in NS:
        path = SCRATCH / f"eval_results_n{n}_bootstrap_ci.json"
        with open(path) as f:
            ci[n] = json.load(f)["methods"]
    return ci


def main():
    ci = load_ci()

    n_methods = len(METHODS)
    n_sizes   = len(NS)
    group_gap = 0.5      # vertical gap between n-groups
    row_h     = 1.0      # height per method row

    total_rows = n_sizes * n_methods + (n_sizes - 1) * group_gap
    fig_h = max(4.0, total_rows * 0.55 + 1.0)
    fig, ax = plt.subplots(figsize=(6.0, fig_h))

    yticks, yticklabels = [], []
    group_label_ys = []
    y = 0.0

    for ni, n in enumerate(reversed(NS)):        # top = n=100
        group_top = y + n_methods * row_h
        group_label_ys.append((y + group_top) / 2)

        for mi, (key, label, color) in enumerate(METHODS):
            row_y = y + mi * row_h + row_h / 2
            yticks.append(row_y)
            yticklabels.append(label)

            entry = ci[n].get(key)
            if entry is None:
                continue

            pt = entry["ratio"]["point"]
            lo = entry["ratio"]["ci_lo"]
            hi = entry["ratio"]["ci_hi"]

            # CI bar
            ax.plot([lo, hi], [row_y, row_y], color=color, linewidth=2.5, solid_capstyle="butt")
            # Point estimate
            ax.plot(pt, row_y, "o", color=color, markersize=6, zorder=5)
            # Shade green if CI entirely below 1.0
            if hi < 1.0:
                ax.axhspan(row_y - row_h * 0.4, row_y + row_h * 0.4,
                           xmin=0, xmax=1, alpha=0.04, color="green", zorder=0)

        y += n_methods * row_h + group_gap

    # n-group labels on right y-axis
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(group_label_ys)
    ax2.set_yticklabels([f"$n={n}$" for n in reversed(NS)], fontsize=10, fontweight="bold")
    ax2.tick_params(length=0)
    ax2.spines[["top", "left", "bottom"]].set_visible(False)

    ax.axvline(1.0, color="black", linewidth=1.0, linestyle="--", zorder=2, label="DSATUR")
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=9)
    ax.set_xlabel("BT ratio vs DSATUR  (95% bootstrap CI)", fontsize=11)
    ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    # Clip x-axis so tight CIs are readable; annotate any CI endpoint that overflows
    x_clip = 1.5
    ax.set_xlim(left=0.6, right=x_clip)

    for ni, n in enumerate(reversed(NS)):
        for mi, (key, label, color) in enumerate(METHODS):
            entry = ci[n].get(key)
            if entry is None:
                continue
            hi = entry["ratio"]["ci_hi"]
            row_y = (ni * (n_methods * row_h + group_gap)) + mi * row_h + row_h / 2
            if hi > x_clip:
                ax.annotate(
                    f"→{hi:.1f}",
                    xy=(x_clip, row_y), xycoords="data",
                    xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5, color=color,
                )

    # Legend patch for shading
    sig_patch = mpatches.Patch(alpha=0.15, color="green", label="CI entirely below 1.0")
    ax.legend(handles=[sig_patch], fontsize=8, loc="lower right")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
