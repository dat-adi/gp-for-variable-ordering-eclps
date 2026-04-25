"""
Plot 1: BT ratio vs graph size — line chart.

Reads eval_results_n{30,50,100}.json for per-instance BT data,
and bootstrap CI JSON for sat_deg_a0.50 point estimates (not in eval_results).
Outputs papers/figures/ratio_vs_n.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT = Path(__file__).parent.parent


def _mean_bt_ratio(method_bts: list[int], dsatur_bts: list[int]) -> float:
    ratios = []
    for g, b in zip(method_bts, dsatur_bts):
        if g < 0 or b < 0:
            continue
        ratios.append(1.0 if b == 0 and g == 0 else (float("inf") if b == 0 else g / b))
    finite = [r for r in ratios if r != float("inf")]
    return sum(finite) / len(finite) if finite else float("nan")

SCRATCH = ROOT / "data" / "scratch"
OUT     = ROOT / "papers" / "figures" / "ratio_vs_n.pdf"

NS = [30, 50, 100]

EVAL_METHODS = {
    "adaptive\\_c5.0": "adaptive_c5.0",
    "res. DSATUR":     "res_dsatur",
    "IDO":             "ido",
}

CI_METHODS: dict[str, str] = {}

COLORS = {
    "adaptive\\_c5.0": "#d62728",
    "res. DSATUR":     "#2ca02c",
    "IDO":             "#9467bd",
}
STYLES = {
    "adaptive\\_c5.0": (None, 2.5, "o"),
    "res. DSATUR":     ((4, 2), 1.5, "^"),
    "IDO":             ((2, 2), 1.5, "D"),
}


def load_ratios() -> dict[str, list[float]]:
    ratios: dict[str, list[float]] = {label: [] for label in list(EVAL_METHODS) + list(CI_METHODS)}
    for n in NS:
        eval_path = SCRATCH / f"eval_results_n{n}.json"
        ci_path   = SCRATCH / f"eval_results_n{n}_bootstrap_ci.json"

        with open(eval_path) as f:
            eval_data = json.load(f)
        with open(ci_path) as f:
            ci_data = json.load(f)["methods"]

        dsatur_bts = eval_data["dsatur"]

        for label, key in EVAL_METHODS.items():
            ratios[label].append(_mean_bt_ratio(eval_data[key], dsatur_bts))

        for label, key in CI_METHODS.items():
            ratios[label].append(ci_data[key]["ratio"]["point"])

    return ratios


def main():
    ratios = load_ratios()

    fig, ax = plt.subplots(figsize=(5.5, 3.6))

    for label, vals in ratios.items():
        dash, lw, marker = STYLES[label]
        ax.plot(NS, vals, label=label, color=COLORS[label],
                linewidth=lw, dashes=dash if dash else [],
                marker=marker, markersize=6, zorder=3)

    ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--", label="DSATUR (baseline)", zorder=2)

    ax.set_xlabel("Graph size $n$", fontsize=11)
    ax.set_ylabel("Mean BT ratio vs DSATUR", fontsize=11)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_ylim(0.78, 1.15)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    # Annotate IDO values that exceed ylim
    clip_top = 1.15
    ido_vals = ratios["IDO"]
    for n_val, v in zip(NS, ido_vals):
        if v > clip_top:
            ax.annotate(
                f"{v:.2f}",
                xy=(n_val, clip_top), xycoords="data",
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
                color=COLORS["IDO"],
                arrowprops=dict(arrowstyle="-|>", color=COLORS["IDO"],
                                lw=1.2),
            )

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
