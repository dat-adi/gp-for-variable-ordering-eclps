"""
cross_validate.py — Cross-validate models over multiple holdout seeds.

Runs evaluate.main for each seed and reports mean ± std of key metrics
(mean BT, ratio, win%, lose%) across seeds, giving a statistically grounded
picture of whether a result holds across different 60-graph samples.

Usage:
    # Validate α=0.5 and α=1.0 at n=30 over 5 seeds:
    python cross_validate.py models/sat_deg_a0.50.json models/sat_deg_a1.00.json

    # At n=50:
    python cross_validate.py --n-vertices 50 models/sat_deg_a0.50.json models/sat_deg_a1.00.json

    # Custom seeds:
    python cross_validate.py --seeds 101 202 303 404 505 models/sat_deg_a0.50.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus, save_corpus, load_corpus
from src.gp_tree import Node
from src.solver import run_tree, run_dsatur, run_first_fail
from evaluate import _rich_stats, _win_tie_lose, _mean_bt_ratio, _get_or_create_holdout

DEFAULT_SEEDS = [9999, 1111, 2222, 3333, 4444]


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    mu = sum(values) / n
    if n == 1:
        return mu, float("nan")
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    return mu, math.sqrt(var)


def evaluate_one_seed(
    model_paths: list[str],
    config_path: str,
    n_vertices: int,
    seed: int,
) -> dict[str, dict]:
    """
    Run all models + baselines on a single holdout seed.
    Returns {method_name: {"mean_bt": ..., "ratio": ..., "win": ..., "lose": ...}}.
    """
    cfg = Config.load(config_path)
    pc = cfg.paths
    ev = cfg.evaluation
    ev.holdout_seed = seed

    holdout_path = Path(pc.holdout_dir) / f"n{n_vertices}_seed{seed}.json"
    holdout = _get_or_create_holdout(holdout_path, cfg, n_vertices)
    graph_types = [g["graph_type"] for g in holdout]

    scratch_dir = Path(pc.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    dsatur_bts = run_dsatur(holdout, pc.eclipse_bin, pc.solver_template)

    all_results: dict[str, dict] = {}

    for model_path in model_paths:
        with open(model_path) as f:
            model_data = json.load(f)
        tree = Node.from_dict(model_data["tree"])
        exp_id = model_data.get("experiment_id", Path(model_path).stem)
        rank = model_data.get("rank", 1)
        name = f"{exp_id}_r{rank}"

        bts = run_tree(
            tree, holdout, pc.eclipse_bin, pc.solver_template,
            str(scratch_dir), tag=f"cv_{exp_id}_r{rank}_s{seed}",
        )
        s = _rich_stats(bts)
        win, tie, lose = _win_tie_lose(bts, dsatur_bts)
        ratio = _mean_bt_ratio(bts, dsatur_bts)
        all_results[name] = {
            "mean_bt": s["mean"], "ratio": ratio, "win": win, "lose": lose,
        }

    return all_results


def cross_validate(
    model_paths: list[str],
    config_path: str,
    n_vertices: int,
    seeds: list[int],
):
    cfg = Config.load(config_path)
    print(f"\n=== Cross-validation (n_vertices={n_vertices}, {len(seeds)} seeds) ===")
    print(f"Seeds: {seeds}\n")

    # Collect per-seed results: {name: {metric: [values across seeds]}}
    per_model: dict[str, dict[str, list[float]]] = {}

    for i, seed in enumerate(seeds):
        print(f"--- Seed {seed} ({i+1}/{len(seeds)}) ---")
        seed_results = evaluate_one_seed(model_paths, config_path, n_vertices, seed)
        for name, metrics in seed_results.items():
            if name not in per_model:
                per_model[name] = {"mean_bt": [], "ratio": [], "win": [], "lose": []}
            for k, v in metrics.items():
                per_model[name][k].append(v)
        # Print brief per-seed summary
        for name, metrics in seed_results.items():
            print(f"  {name:<22} mean={metrics['mean_bt']:6.1f}  ratio={metrics['ratio']:.3f}  "
                  f"win={metrics['win']:5.1f}%  lose={metrics['lose']:5.1f}%")
        print()

    # Aggregate and print summary
    print("=" * 80)
    print(f"SUMMARY — mean ± std across {len(seeds)} seeds")
    print("=" * 80)
    print(f"\n{'Method':<22} {'MeanBT':>12} {'Ratio':>12} {'Win%':>12} {'Lose%':>12}")
    print("─" * 74)
    for name, metrics in per_model.items():
        mbt_mu, mbt_std = _mean_std(metrics["mean_bt"])
        rat_mu, rat_std = _mean_std(metrics["ratio"])
        win_mu, win_std = _mean_std(metrics["win"])
        los_mu, los_std = _mean_std(metrics["lose"])
        print(
            f"{name:<22} "
            f"{mbt_mu:6.1f}±{mbt_std:4.1f}  "
            f"{rat_mu:.3f}±{rat_std:.3f}  "
            f"{win_mu:5.1f}±{win_std:4.1f}  "
            f"{los_mu:5.1f}±{los_std:4.1f}"
        )

    # Save results
    output = {
        "n_vertices": n_vertices,
        "seeds": seeds,
        "per_model": {
            name: {k: {"mean": _mean_std(v)[0], "std": _mean_std(v)[1], "values": v}
                   for k, v in metrics.items()}
            for name, metrics in per_model.items()
        },
    }
    out_path = Path(cfg.paths.scratch_dir) / f"cv_n{n_vertices}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-validate models over multiple holdout seeds")
    parser.add_argument("models", nargs="+", help="Model JSON files to evaluate")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                        help=f"Holdout seeds to evaluate over (default: {DEFAULT_SEEDS})")
    args = parser.parse_args()

    cfg_for_default = Config.load(args.config)
    n_v = args.n_vertices if args.n_vertices else cfg_for_default.corpus.n_vertices
    cross_validate(args.models, args.config, n_v, args.seeds)
