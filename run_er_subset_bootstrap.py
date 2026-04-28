"""
run_er_subset_bootstrap.py — ER-only paired bootstrap CI at n=100.

Runs DSATUR and adaptive_c5.0 on the ER graphs from the seed-9999 holdout and
computes paired bootstrap confidence intervals on that subset only.

Usage:
    python3 run_er_subset_bootstrap.py
    python3 run_er_subset_bootstrap.py --n-vertices 100 --holdout-seed 9999
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bootstrap_ci import _bootstrap_stat, _lose_fn, _ratio_fn, _win_fn
from evaluate import _get_or_create_holdout
from src.config import Config
from src.solver import run_adaptive_alpha, run_dsatur


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], float("nan")
    return statistics.mean(values), statistics.stdev(values)


def _valid_pairs(method_bts: list[int], baseline_bts: list[int]) -> list[tuple[int, int]]:
    return [(m, b) for m, b in zip(method_bts, baseline_bts) if m >= 0 and b >= 0]


def run_one(n_vertices: int, holdout_seed: int, config_path: str, c: float, B: int, bootstrap_seed: int, timeout: int):
    cfg = Config.load(config_path)
    cfg.evaluation.holdout_seed = holdout_seed

    holdout_path = Path(cfg.paths.holdout_dir) / f"n{n_vertices}_seed{holdout_seed}.json"
    holdout = _get_or_create_holdout(holdout_path, cfg, n_vertices)
    er_holdout = [graph for graph in holdout if graph.get("graph_type") == "er"]

    scratch_dir = Path(cfg.paths.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== ER-only bootstrap (n={n_vertices}, holdout_seed={holdout_seed}, "
        f"graphs={len(er_holdout)}, c={c:.1f}) ==="
    )
    print("Running DSATUR on ER subset...")
    dsatur_bts = run_dsatur(er_holdout, cfg.paths.eclipse_bin, cfg.paths.solver_template, timeout=timeout)
    print("Running adaptive_c5.0 on ER subset...")
    adaptive_bts = run_adaptive_alpha(
        c,
        er_holdout,
        cfg.paths.eclipse_bin,
        cfg.paths.solver_template,
        str(scratch_dir),
        timeout=timeout,
    )

    valid_pairs = _valid_pairs(adaptive_bts, dsatur_bts)
    adaptive_vals = [m for m, _ in valid_pairs]
    dsatur_vals = [b for _, b in valid_pairs]

    ratio = _bootstrap_stat(adaptive_bts, dsatur_bts, _ratio_fn, B, random.Random(bootstrap_seed))
    win = _bootstrap_stat(adaptive_bts, dsatur_bts, _win_fn, B, random.Random(bootstrap_seed))
    lose = _bootstrap_stat(adaptive_bts, dsatur_bts, _lose_fn, B, random.Random(bootstrap_seed))

    adaptive_mean, adaptive_std = _mean_std(adaptive_vals)
    dsatur_mean, dsatur_std = _mean_std(dsatur_vals)
    reduction = 100.0 * (1.0 - adaptive_mean / dsatur_mean) if dsatur_mean > 0 else float("nan")

    result = {
        "experiment": "er_subset_bootstrap",
        "subset": "er",
        "n_vertices": n_vertices,
        "holdout_seed": holdout_seed,
        "holdout_path": str(holdout_path),
        "bootstrap_B": B,
        "bootstrap_seed": bootstrap_seed,
        "adaptive_c": c,
        "n_graphs_subset": len(er_holdout),
        "n_pairs_valid": len(valid_pairs),
        "dsatur": dsatur_bts,
        "adaptive_c5.0": adaptive_bts,
        "summary": {
            "adaptive_mean_bt": adaptive_mean,
            "adaptive_std_bt": adaptive_std,
            "dsatur_mean_bt": dsatur_mean,
            "dsatur_std_bt": dsatur_std,
            "bt_reduction_pct": reduction,
            "ratio": {"point": ratio[0], "ci_lo": ratio[1], "ci_hi": ratio[2]},
            "win_pct": {"point": win[0], "ci_lo": win[1], "ci_hi": win[2]},
            "lose_pct": {"point": lose[0], "ci_lo": lose[1], "ci_hi": lose[2]},
        },
    }

    out_path = scratch_dir / f"er_subset_bootstrap_n{n_vertices}_seed{holdout_seed}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"adaptive={adaptive_mean:.1f}±{adaptive_std:.1f}   "
        f"dsatur={dsatur_mean:.1f}±{dsatur_std:.1f}   "
        f"reduction={reduction:.1f}%"
    )
    print(f"ratio={ratio[0]:.3f} [{ratio[1]:.3f}, {ratio[2]:.3f}]")
    print(f"saved -> {out_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Run ER-only paired bootstrap CI for adaptive_c5.0 vs DSATUR")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, default=100)
    parser.add_argument("--holdout-seed", type=int, default=9999)
    parser.add_argument("--adaptive-c", type=float, default=5.0)
    parser.add_argument("--B", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    run_one(
        n_vertices=args.n_vertices,
        holdout_seed=args.holdout_seed,
        config_path=args.config,
        c=args.adaptive_c,
        B=args.B,
        bootstrap_seed=args.bootstrap_seed,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
