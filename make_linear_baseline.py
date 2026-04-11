"""
make_linear_baseline.py — Save hand-coded heuristics as model JSONs.

Generates two groups of fixed trees:

  Reference baselines (prior experiments):
    linear_baseline : sat + 2·dom          — bad baseline (dom rewarded)
    sat_only        : sat                  — pure saturation, no tie-breaking
    sat_plus_deg    : sat + deg            — linear degree tie-breaking (α=1)
    deg_sq_div_dom  : deg²/dom             — exp_003 core term approximation

  α grid: sat + α·deg for α in ALPHAS
    sat_deg_a{α}    e.g. sat_deg_a0.10, sat_deg_a1.00, sat_deg_a10.00

Usage:
    python make_linear_baseline.py

    # Evaluate α grid across all three scales:
    python3 evaluate.py models/sat_deg_a*.json
    python3 evaluate.py --n-vertices 50  models/sat_deg_a*.json
    python3 evaluate.py --n-vertices 100 models/sat_deg_a*.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from src.gp_tree import Node

ALPHAS = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def _save(tree: Node, exp_id: str) -> Path:
    model = {
        "experiment_id": exp_id,
        "rank": 1,
        "tree_repr": repr(tree),
        "tree_size": tree.size(),
        "surrogate_fitness": None,
        "val_mean_bt": None,
        "tree": tree.to_dict(),
    }
    out_path = Path("models") / f"{exp_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(model, f, indent=2)
    return out_path


def _sat_plus_alpha_deg(alpha: float) -> Node:
    """sat + α·deg"""
    return Node(
        op="add",
        children=[
            Node(op="sat"),
            Node(op="mul", children=[
                Node(op="__const__", const_val=alpha),
                Node(op="deg"),
            ]),
        ],
    )


# ── Reference baselines ───────────────────────────────────────────────────────

references = {
    # Largest Degree Ordering (Welsh & Powell 1967): score = static degree only.
    # Historical baseline DSATUR was designed to beat on random graphs.
    "ldo": Node(op="deg"),

    "linear_baseline": Node(
        op="add",
        children=[
            Node(op="sat"),
            Node(op="mul", children=[Node(op="__const__", const_val=2.0), Node(op="dom")]),
        ],
    ),
    "sat_only": Node(op="sat"),
    "sat_plus_deg": _sat_plus_alpha_deg(1.0),
    "deg_sq_div_dom": Node(
        op="protected_div",
        children=[
            Node(op="mul", children=[Node(op="deg"), Node(op="deg")]),
            Node(op="dom"),
        ],
    ),
}

print("Reference baselines:")
for name, tree in references.items():
    path = _save(tree, name)
    print(f"  {name:<20}  {tree!r}")

# ── α grid ────────────────────────────────────────────────────────────────────

print("\nα grid  (sat + α·deg):")
alpha_paths = []
for alpha in ALPHAS:
    name = f"sat_deg_a{alpha:.2f}"
    tree = _sat_plus_alpha_deg(alpha)
    path = _save(tree, name)
    alpha_paths.append(path)
    print(f"  α={alpha:<6}  {name:<22}  {tree!r}")

print()
print("Evaluate α grid:")
paths_str = " ".join(str(p) for p in alpha_paths)
print(f"  python3 evaluate.py {paths_str}")
print(f"  python3 evaluate.py --n-vertices 50  {paths_str}")
print(f"  python3 evaluate.py --n-vertices 100 {paths_str}")
