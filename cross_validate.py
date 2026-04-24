"""
cross_validate.py — Cross-validate models and heuristics over multiple holdout seeds.

Runs model JSONs, adaptive-α, and sat+α·residual_deg heuristics across multiple
60-graph holdout sets, reporting mean ± std of key metrics to validate whether
single-seed results hold generally.

Also supports a tune mode for adaptive-α: selects c on validation seeds
(1111–4444), then reports unbiased test performance on seed 9999 — avoiding
the data leakage of choosing c by looking at the test holdout.

Usage:
    # Cross-validate model JSONs at n=30:
    python cross_validate.py models/sat_deg_a0.50.json models/sat_deg_a1.00.json

    # Cross-validate adaptive-α at n=50 (no model JSON required):
    python cross_validate.py --adaptive-c 1.0 2.0 5.0 --n-vertices 50

    # Tune c on val seeds, test on seed 9999:
    python cross_validate.py --tune --adaptive-c 1.0 2.0 5.0 --n-vertices 100

    # Cross-validate sat+α·residual_deg:
    python cross_validate.py --resdeg-alpha 0.50 1.00 --n-vertices 50

    # Everything together:
    python cross_validate.py models/sat_deg_a0.50.json \\
        --adaptive-c 5.0 --resdeg-alpha 0.50 --n-vertices 100
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus, save_corpus, load_corpus
from src.gp_tree import Node
from src.solver import (run_tree, run_dsatur, run_adaptive_alpha,
                        run_sat_alpha_resdeg, run_adaptive_resdeg)
from evaluate import _rich_stats, _win_tie_lose, _mean_bt_ratio, _get_or_create_holdout

DEFAULT_SEEDS = [9999, 1111, 2222, 3333, 4444, 5555, 6666, 7777]
VAL_SEEDS    = [1111, 2222, 3333, 4444, 5555, 6666]  # used for c-selection tuning
TEST_SEED    = 9999                                   # held-out; never used for selection


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    mu = sum(values) / n
    if n == 1:
        return mu, float("nan")
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    return mu, math.sqrt(var)


def _record(bts: list[int], dsatur_bts: list[int]) -> dict:
    s = _rich_stats(bts)
    win, _, lose = _win_tie_lose(bts, dsatur_bts)
    ratio = _mean_bt_ratio(bts, dsatur_bts)
    return {"mean_bt": s["mean"], "ratio": ratio, "win": win, "lose": lose}


# ─── Single-seed evaluation ───────────────────────────────────────────────────


def evaluate_one_seed(
    model_paths: list[str],
    config_path: str,
    n_vertices: int,
    seed: int,
    adaptive_cs: list[float] | None = None,
    resdeg_alphas: list[float] | None = None,
    adaptive_resdeg_cs: list[float] | None = None,
) -> dict[str, dict]:
    """
    Run all requested heuristics on a single holdout seed.
    Returns {method_name: {"mean_bt", "ratio", "win", "lose"}}.
    """
    cfg = Config.load(config_path)
    pc = cfg.paths
    ev = cfg.evaluation
    ev.holdout_seed = seed

    holdout_path = Path(pc.holdout_dir) / f"n{n_vertices}_seed{seed}.json"
    holdout = _get_or_create_holdout(holdout_path, cfg, n_vertices)

    scratch_dir = Path(pc.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    dsatur_bts = run_dsatur(holdout, pc.eclipse_bin, pc.solver_template)
    all_results: dict[str, dict] = {}

    # Model JSON trees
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
        all_results[name] = _record(bts, dsatur_bts)

    # Adaptive-α heuristics
    for c in (adaptive_cs or []):
        name = f"adaptive_c{c:.1f}"
        bts = run_adaptive_alpha(c, holdout, pc.eclipse_bin, pc.solver_template,
                                 str(scratch_dir))
        all_results[name] = _record(bts, dsatur_bts)

    # sat + α·residual_deg heuristics
    for alpha in (resdeg_alphas or []):
        name = f"sat_resdeg_a{alpha:.2f}"
        bts = run_sat_alpha_resdeg(alpha, holdout, pc.eclipse_bin, pc.solver_template,
                                   str(scratch_dir))
        all_results[name] = _record(bts, dsatur_bts)

    # Adaptive residual-deg: sat + (c/deg_range)·res_deg
    for c in (adaptive_resdeg_cs or []):
        name = f"adaptive_resdeg_c{c:.1f}"
        bts = run_adaptive_resdeg(c, holdout, pc.eclipse_bin, pc.solver_template,
                                  str(scratch_dir))
        all_results[name] = _record(bts, dsatur_bts)

    return all_results


# ─── Cross-validation ─────────────────────────────────────────────────────────


def cross_validate(
    model_paths: list[str],
    config_path: str,
    n_vertices: int,
    seeds: list[int],
    adaptive_cs: list[float] | None = None,
    resdeg_alphas: list[float] | None = None,
    adaptive_resdeg_cs: list[float] | None = None,
):
    cfg = Config.load(config_path)
    print(f"\n=== Cross-validation (n={n_vertices}, {len(seeds)} seeds) ===")
    print(f"Seeds: {seeds}\n")

    per_model: dict[str, dict[str, list[float]]] = {}

    for i, seed in enumerate(seeds):
        print(f"--- Seed {seed} ({i+1}/{len(seeds)}) ---")
        seed_results = evaluate_one_seed(
            model_paths, config_path, n_vertices, seed,
            adaptive_cs=adaptive_cs, resdeg_alphas=resdeg_alphas,
            adaptive_resdeg_cs=adaptive_resdeg_cs,
        )
        for name, metrics in seed_results.items():
            if name not in per_model:
                per_model[name] = {"mean_bt": [], "ratio": [], "win": [], "lose": []}
            for k, v in metrics.items():
                per_model[name][k].append(v)
        for name, metrics in seed_results.items():
            print(f"  {name:<26} mean={metrics['mean_bt']:7.1f}  ratio={metrics['ratio']:.3f}"
                  f"  win={metrics['win']:5.1f}%  lose={metrics['lose']:5.1f}%")
        print()

    print("=" * 84)
    print(f"SUMMARY — mean ± std across {len(seeds)} seeds")
    print("=" * 84)
    print(f"\n{'Method':<26} {'MeanBT':>14} {'Ratio':>14} {'Win%':>13} {'Lose%':>13}")
    print("─" * 82)
    for name, metrics in per_model.items():
        mbt_mu, mbt_std = _mean_std(metrics["mean_bt"])
        rat_mu, rat_std = _mean_std(metrics["ratio"])
        win_mu, win_std = _mean_std(metrics["win"])
        los_mu, los_std = _mean_std(metrics["lose"])
        print(
            f"{name:<26} "
            f"{mbt_mu:6.1f}±{mbt_std:5.1f}  "
            f"{rat_mu:.3f}±{rat_std:.3f}  "
            f"{win_mu:5.1f}±{win_std:4.1f}  "
            f"{los_mu:5.1f}±{los_std:4.1f}"
        )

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


# ─── Adaptive-α tuning (leakage-free) ────────────────────────────────────────


def tune_adaptive_c(
    candidate_cs: list[float],
    config_path: str,
    n_vertices: int,
    val_seeds: list[int] = VAL_SEEDS,
    test_seed: int = TEST_SEED,
):
    """
    Select c for adaptive-α on val_seeds, then report unbiased test on test_seed.

    Tuning and test sets are disjoint: c is never chosen by looking at test_seed.
    The val_seeds are used solely for selection; the test_seed result is the
    unbiased estimate of the selected c's true performance.
    """
    print(f"\n=== Adaptive-α c-tuning (n={n_vertices}) ===")
    print(f"Candidate c values : {candidate_cs}")
    print(f"Validation seeds   : {val_seeds}")
    print(f"Test seed (held-out): {test_seed}\n")

    # ── Step 1: evaluate all c values on val_seeds ─────────────────────────────
    c_ratios: dict[float, list[float]] = {c: [] for c in candidate_cs}
    c_loses: dict[float, list[float]] = {c: [] for c in candidate_cs}

    for i, seed in enumerate(val_seeds):
        print(f"  Validation seed {seed} ({i+1}/{len(val_seeds)})...")
        seed_results = evaluate_one_seed(
            [], config_path, n_vertices, seed, adaptive_cs=candidate_cs,
        )
        for c in candidate_cs:
            name = f"adaptive_c{c:.1f}"
            c_ratios[c].append(seed_results[name]["ratio"])
            c_loses[c].append(seed_results[name]["lose"])

    # ── Step 2: pick best c by mean ratio (primary) then lose% (tiebreak) ──────
    print("\nValidation summary (mean ± std across val seeds):")
    print(f"  {'c':>6}  {'Ratio':>14}  {'Lose%':>12}")
    print("  " + "─" * 36)
    c_val_means: list[tuple[float, float, float, float]] = []
    for c in candidate_cs:
        mu_r, std_r = _mean_std(c_ratios[c])
        mu_l, std_l = _mean_std(c_loses[c])
        print(f"  c={c:<5.1f}  {mu_r:.3f}±{std_r:.3f}  {mu_l:5.1f}±{std_l:4.1f}")
        c_val_means.append((mu_r, mu_l, c, std_r))

    best_c = min(c_val_means, key=lambda x: (x[0], x[1]))[2]
    print(f"\n  → Best c on validation set: {best_c:.1f}")

    # ── Step 3: evaluate best c on test_seed ───────────────────────────────────
    print(f"\nTest result (seed={test_seed}, c={best_c:.1f} — selected without seeing this seed):")
    test_results = evaluate_one_seed(
        [], config_path, n_vertices, test_seed, adaptive_cs=[best_c],
    )
    name = f"adaptive_c{best_c:.1f}"
    r = test_results[name]
    print(f"  ratio={r['ratio']:.3f}  win={r['win']:.1f}%  lose={r['lose']:.1f}%  "
          f"mean_bt={r['mean_bt']:.1f}")

    return best_c, c_ratios, test_results


# ─── Entry point ──────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cross-validate heuristics; tune adaptive-α without data leakage"
    )
    parser.add_argument("models", nargs="*", help="Model JSON files to cross-validate")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                        help=f"Seeds for cross-validation (default: {DEFAULT_SEEDS})")
    parser.add_argument("--adaptive-c", type=float, nargs="+", metavar="C",
                        help="Adaptive-α c values to cross-validate or tune")
    parser.add_argument("--resdeg-alpha", type=float, nargs="+", metavar="A",
                        help="sat+α·residual_deg alpha values to cross-validate")
    parser.add_argument("--adaptive-resdeg-c", type=float, nargs="+", metavar="C",
                        help="sat+(c/deg_range)·residual_deg c values to cross-validate")
    parser.add_argument("--tune", action="store_true",
                        help="Tune adaptive-c on val seeds (1111-4444), test on 9999. "
                             "Requires --adaptive-c. Ignores --seeds.")
    args = parser.parse_args()

    cfg_for_default = Config.load(args.config)
    n_v = args.n_vertices if args.n_vertices else cfg_for_default.corpus.n_vertices

    if args.tune:
        if not args.adaptive_c:
            parser.error("--tune requires --adaptive-c")
        tune_adaptive_c(args.adaptive_c, args.config, n_v)
    else:
        cross_validate(
            args.models, args.config, n_v, args.seeds,
            adaptive_cs=args.adaptive_c,
            resdeg_alphas=args.resdeg_alpha,
            adaptive_resdeg_cs=args.adaptive_resdeg_c,
        )
