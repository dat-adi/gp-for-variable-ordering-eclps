"""
run_sat_only_bootstrap.py — Paired bootstrap CI for sat-only vs DSATUR.

Targets the missing M2 ablation measurements at larger scales by running the
sat-only heuristic (alpha=0, no DSATUR tie-break) on the holdout sets and
computing paired bootstrap confidence intervals against DSATUR.

Usage:
    python3 run_sat_only_bootstrap.py
    python3 run_sat_only_bootstrap.py --n-vertices 50 100 --holdout-seed 9999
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
from src.gp_tree import Node
from src.solver import run_dsatur, run_tree


SAT_ONLY_MODEL = Path("models/sat_only.json")


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], float("nan")
    return statistics.mean(values), statistics.stdev(values)


def _load_sat_only_tree() -> Node:
    with open(SAT_ONLY_MODEL) as f:
        data = json.load(f)
    return Node.from_dict(data["tree"])


def _valid_pairs(method_bts: list[int], baseline_bts: list[int]) -> list[tuple[int, int]]:
    return [(m, b) for m, b in zip(method_bts, baseline_bts) if m >= 0 and b >= 0]


def run_one(n_vertices: int, holdout_seed: int, config_path: str, B: int, bootstrap_seed: int, timeout: int):
    cfg = Config.load(config_path)
    cfg.evaluation.holdout_seed = holdout_seed

    holdout_path = Path(cfg.paths.holdout_dir) / f"n{n_vertices}_seed{holdout_seed}.json"
    holdout = _get_or_create_holdout(holdout_path, cfg, n_vertices)

    scratch_dir = Path(cfg.paths.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    sat_only_tree = _load_sat_only_tree()

    print(f"\n=== sat-only bootstrap (n={n_vertices}, holdout_seed={holdout_seed}) ===")
    print("Running DSATUR...")
    dsatur_bts = run_dsatur(holdout, cfg.paths.eclipse_bin, cfg.paths.solver_template, timeout=timeout)
    print("Running sat-only...")
    sat_only_bts = run_tree(
        sat_only_tree,
        holdout,
        cfg.paths.eclipse_bin,
        cfg.paths.solver_template,
        str(scratch_dir),
        tag=f"sat_only_n{n_vertices}_s{holdout_seed}",
        timeout=timeout,
    )

    valid_pairs = _valid_pairs(sat_only_bts, dsatur_bts)
    sat_vals = [m for m, _ in valid_pairs]
    ds_vals = [b for _, b in valid_pairs]

    rng = random.Random(bootstrap_seed)
    ratio = _bootstrap_stat(sat_only_bts, dsatur_bts, _ratio_fn, B, rng)
    win = _bootstrap_stat(sat_only_bts, dsatur_bts, _win_fn, B, random.Random(bootstrap_seed))
    lose = _bootstrap_stat(sat_only_bts, dsatur_bts, _lose_fn, B, random.Random(bootstrap_seed))

    sat_mean, sat_std = _mean_std(sat_vals)
    ds_mean, ds_std = _mean_std(ds_vals)

    result = {
        "experiment": "sat_only_bootstrap",
        "n_vertices": n_vertices,
        "holdout_seed": holdout_seed,
        "holdout_path": str(holdout_path),
        "bootstrap_B": B,
        "bootstrap_seed": bootstrap_seed,
        "n_graphs": len(holdout),
        "n_pairs_valid": len(valid_pairs),
        "graph_type": [g["graph_type"] for g in holdout],
        "dsatur": dsatur_bts,
        "sat_only": sat_only_bts,
        "summary": {
            "sat_only_mean_bt": sat_mean,
            "sat_only_std_bt": sat_std,
            "dsatur_mean_bt": ds_mean,
            "dsatur_std_bt": ds_std,
            "ratio": {"point": ratio[0], "ci_lo": ratio[1], "ci_hi": ratio[2]},
            "win_pct": {"point": win[0], "ci_lo": win[1], "ci_hi": win[2]},
            "lose_pct": {"point": lose[0], "ci_lo": lose[1], "ci_hi": lose[2]},
        },
    }

    out_path = scratch_dir / f"sat_only_bootstrap_n{n_vertices}_seed{holdout_seed}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"ratio={ratio[0]:.3f} [{ratio[1]:.3f}, {ratio[2]:.3f}]   "
        f"sat_only_mean={sat_mean:.1f}   dsatur_mean={ds_mean:.1f}"
    )
    print(f"saved -> {out_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Run paired bootstrap CI for sat-only vs DSATUR")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--holdout-seed", type=int, default=9999)
    parser.add_argument("--B", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    all_results = []
    for n_vertices in args.n_vertices:
        all_results.append(
            run_one(
                n_vertices=n_vertices,
                holdout_seed=args.holdout_seed,
                config_path=args.config,
                B=args.B,
                bootstrap_seed=args.bootstrap_seed,
                timeout=args.timeout,
            )
        )

    summary_path = Path(Config.load(args.config).paths.scratch_dir) / (
        f"sat_only_bootstrap_summary_seed{args.holdout_seed}.json"
    )
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nsummary -> {summary_path}")


if __name__ == "__main__":
    main()
