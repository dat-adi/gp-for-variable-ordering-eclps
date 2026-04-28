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
import matplotlib.ticker as ticker

ROOT    = Path(__file__).parent.parent
SCRATCH = ROOT / "data" / "scratch"
OUT     = ROOT / "papers" / "figures" / "bootstrap_ci_forest.pdf"

NS = [30, 50, 100]

# (ci_key, display_label, color)
METHODS = [
    ("adaptive_c5.0", r"adaptive\_c5.0", "#d62728"),
    ("res_dsatur",    "res. DSATUR",     "#2ca02c"),
    ("ido",           "IDO",             "#9467bd"),
]

SIG_COLOR  = "#2ca02c"
SIG_ALPHA  = 0.13   # axhspan fill alpha
LEG_ALPHA  = 0.40   # legend patch alpha — higher so it matches perceived color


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
    group_gap = 0.8
    row_h     = 1.0
    x_clip    = 1.5

    total_rows = n_sizes * n_methods + (n_sizes - 1) * group_gap
    fig_h = max(5.5, total_rows * 0.60 + 1.4)
    fig, ax = plt.subplots(figsize=(7.5, fig_h))

    yticks, yticklabels = [], []
    group_label_ys = []
    group_spans    = []
    y = 0.0

    for ni, n in enumerate(reversed(NS)):
        group_top = y + n_methods * row_h
        group_label_ys.append((y + group_top) / 2)
        group_spans.append((y, group_top))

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
            hi_clipped = min(hi, x_clip)

            # Significance shading — clearly visible green band
            if hi < 1.0:
                ax.axhspan(row_y - row_h * 0.44, row_y + row_h * 0.44,
                           color=SIG_COLOR, alpha=SIG_ALPHA, zorder=1, linewidth=0)

            # CI bar with end caps
            ax.plot([lo, hi_clipped], [row_y, row_y],
                    color=color, linewidth=2.2, solid_capstyle="butt", zorder=3)
            ax.plot([lo, lo], [row_y - 0.18, row_y + 0.18],
                    color=color, linewidth=1.8, zorder=3)
            ax.plot([hi_clipped, hi_clipped], [row_y - 0.18, row_y + 0.18],
                    color=color, linewidth=1.8, zorder=3)

            # Point estimate marker
            ax.plot(pt, row_y, "o", color=color, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=5)

            # Point estimate label — only draw if pt is within the visible range
            if pt <= x_clip:
                ax.text(pt, row_y + row_h * 0.30, f"{pt:.3f}",
                        ha="center", va="bottom", fontsize=7.5, color=color,
                        fontweight="bold", zorder=6)

        y += n_methods * row_h + group_gap

    # Alternating group backgrounds (drawn first so everything is on top)
    for gi, (gy0, gy1) in enumerate(group_spans):
        bg = "#f8f8f8" if gi % 2 == 0 else "#ffffff"
        ax.axhspan(gy0 - 0.10, gy1 + 0.10, color=bg, alpha=1.0, zorder=0)

    # Thin separator lines between groups
    sep_ys = []
    y_acc = 0.0
    for ni in range(n_sizes - 1):
        y_acc += n_methods * row_h + group_gap
        sep_ys.append(y_acc - group_gap / 2)
    for sy in sep_ys:
        ax.axhline(sy, color="#cccccc", linewidth=0.8, linestyle="-", zorder=2)

    # n-group labels on right axis
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(group_label_ys)
    ax2.set_yticklabels([f"$n = {n}$" for n in reversed(NS)],
                        fontsize=10, fontweight="bold")
    ax2.tick_params(length=0)
    ax2.spines[["top", "left", "bottom"]].set_visible(False)

    # DSATUR baseline
    ax.axvline(1.0, color="#333333", linewidth=1.2, linestyle="--", zorder=2)

    ax.text(1.007, 1.01, "DSATUR", fontsize=8, color="#333333",
            ha="left", va="bottom", style="italic", zorder=6,
            transform=ax.get_xaxis_transform())

    # Direction annotation — inside the plot area, lower left
    ax.annotate(r"$\leftarrow$ better", xy=(0.02, 0.015), xycoords="axes fraction",
                fontsize=8, color="#666666", ha="left", va="bottom")

    # Overflow annotations — CI hi truncated; add point estimate when it is also off-axis
    for ni, n in enumerate(reversed(NS)):
        for mi, (key, label, color) in enumerate(METHODS):
            entry = ci[n].get(key)
            if entry is None:
                continue
            pt  = entry["ratio"]["point"]
            hi  = entry["ratio"]["ci_hi"]
            row_y = (ni * (n_methods * row_h + group_gap)) + mi * row_h + row_h / 2
            if hi > x_clip:
                suffix = f"pt={pt:.2f}, hi→{hi:.1f}" if pt > x_clip else f"→{hi:.1f}"
                ax.annotate(
                    suffix,
                    xy=(x_clip, row_y), xycoords="data",
                    xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=color, fontweight="bold",
                )

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=9)
    ax.set_xlabel("BT ratio vs. DSATUR  (95% bootstrap CI,  $B = 10{,}000$)", fontsize=10)
    ax.set_xlim(left=0.6, right=x_clip)
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.05))
    ax.grid(axis="x", which="major", linestyle=":", linewidth=0.6, alpha=0.6, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)

    sig_patch = mpatches.Patch(color=SIG_COLOR, alpha=LEG_ALPHA,
                               label="CI entirely below 1.0")
    ax.legend(handles=[sig_patch], fontsize=8.5, loc="upper left",
              framealpha=0.9, edgecolor="#cccccc")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", dpi=200)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
