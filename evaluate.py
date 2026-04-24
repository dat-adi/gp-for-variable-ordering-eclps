"""
evaluate.py — Standalone evaluation entry point.

Loads one or more saved model JSON files, runs them on a pre-generated
holdout corpus (150 graphs, 50 per type by default), and reports rich statistics:

  - Mean, median, 75th, 90th percentile BT counts
  - Win / tie / lose rates vs DSATUR
  - Mean BT ratio vs DSATUR (GP_BT / DSATUR_BT per graph)
  - Per-type breakdown of all metrics

The holdout corpus is generated once and persisted in data/holdout/n30.json
so all evaluation runs use the same benchmark.  Pass --n-vertices to evaluate
on larger graphs (tests generalization beyond the training size of n=30).

Usage:
    python evaluate.py models/exp_001_rank1.json
    python evaluate.py models/exp_001_rank{1,2,3}.json   # compare models
    python evaluate.py --n-vertices 50 models/exp_001_rank1.json
    python evaluate.py --config other.yaml models/exp_001_rank1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus, save_corpus, load_corpus
from src.gp_tree import Node
from src.solver import (run_tree, run_dsatur, run_first_fail, run_ido, run_residual_dsatur,
                        run_hybrid_dsatur, run_rlf_static, run_dblac_static,
                        run_sat_alpha_resdeg, run_adaptive_alpha, run_adaptive_resdeg)


# ─── Statistics helpers ───────────────────────────────────────────────────────


def _percentile(sorted_vals: list[int], p: float) -> float:
    """Return the p-th percentile (0–1) of a sorted list."""
    if not sorted_vals:
        return float("nan")
    idx = int(len(sorted_vals) * p)
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])


def _rich_stats(bts: list[int]) -> dict:
    """Compute descriptive stats over a list of BT counts (-1 = timeout)."""
    valid = sorted(b for b in bts if b >= 0)
    n = len(valid)
    timeouts = bts.count(-1)
    if not n:
        return dict(mean=float("nan"), median=float("nan"), p75=float("nan"),
                    p90=float("nan"), timeouts=timeouts, n=0)
    return {
        "mean": sum(valid) / n,
        "median": _percentile(valid, 0.5),
        "p75": _percentile(valid, 0.75),
        "p90": _percentile(valid, 0.90),
        "timeouts": timeouts,
        "n": n,
    }


def _win_tie_lose(gp: list[int], baseline: list[int]) -> tuple[float, float, float]:
    """
    Return (win%, tie%, lose%) of gp vs baseline.
    Only counts pairs where both have valid (non-timeout) results.
    """
    pairs = [(g, b) for g, b in zip(gp, baseline) if g >= 0 and b >= 0]
    if not pairs:
        return float("nan"), float("nan"), float("nan")
    n = len(pairs)
    wins   = sum(1 for g, b in pairs if g < b)
    ties   = sum(1 for g, b in pairs if g == b)
    losses = sum(1 for g, b in pairs if g > b)
    return 100.0 * wins / n, 100.0 * ties / n, 100.0 * losses / n


def _mean_bt_ratio(gp: list[int], baseline: list[int]) -> float:
    """
    Mean of GP_BT / DSATUR_BT per graph.  Graphs where DSATUR has 0 BT are
    handled as 1 if GP also has 0, or inf otherwise (those skew the ratio up).
    Only averaged over graphs where both solvers return valid results.
    """
    ratios = []
    for g, b in zip(gp, baseline):
        if g < 0 or b < 0:
            continue
        if b == 0:
            ratios.append(1.0 if g == 0 else float("inf"))
        else:
            ratios.append(g / b)
    finite = [r for r in ratios if r != float("inf")]
    return sum(finite) / len(finite) if finite else float("nan")


# ─── Holdout corpus management ────────────────────────────────────────────────


def _get_or_create_holdout(holdout_path: Path, cfg: Config, n_vertices: int) -> list[dict]:
    """
    Load the pre-generated holdout corpus, or create and save it if missing.
    The holdout seed is disjoint from training (42), validation (8888).
    """
    if holdout_path.exists():
        return load_corpus(str(holdout_path))

    print(f"  Holdout corpus not found — generating {cfg.evaluation.holdout_n_graphs} graphs "
          f"(n={n_vertices}, seed={cfg.evaluation.holdout_seed})...")
    corpus = gen_mixed_corpus(n_vertices, cfg.evaluation.holdout_n_graphs,
                              base_seed=cfg.evaluation.holdout_seed)
    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    save_corpus(corpus, str(holdout_path))
    by_type = {}
    for g in corpus:
        by_type.setdefault(g["graph_type"], 0)
        by_type[g["graph_type"]] += 1
    for t, c in sorted(by_type.items()):
        print(f"    {t}: {c} graphs")
    print(f"  Holdout saved -> {holdout_path}")
    return corpus


# ─── Printing ─────────────────────────────────────────────────────────────────


def _print_results(results: dict[str, list[int]], baselines: dict[str, list[int]], graph_types: list[str]):
    """
    Print a comprehensive comparison table.

    Columns: mean | median | p75 | p90 | timeouts | win% | tie% | lose% | ratio | per-type means
    """
    unique_types = sorted(set(graph_types))

    def _type_mean(bts, gtype):
        vals = [b for b, t in zip(bts, graph_types) if t == gtype and b >= 0]
        return sum(vals) / len(vals) if vals else float("nan")

    all_methods = {**baselines, **results}
    dsatur_bts = baselines.get("dsatur", [])

    header_type = "".join(f"{t[:8]:>9}" for t in unique_types)
    print(
        f"\n{'Method':<18} {'Mean':>7} {'Med':>6} {'P75':>6} {'P90':>6} "
        f"{'TO':>4} {'Win%':>6} {'Tie%':>6} {'Los%':>6} {'Ratio':>7}{header_type}"
    )
    print("─" * (68 + 9 * len(unique_types)))

    for name, bts in all_methods.items():
        s = _rich_stats(bts)
        win, tie, lose = _win_tie_lose(bts, dsatur_bts) if name != "dsatur" else (float("nan"),) * 3
        ratio = _mean_bt_ratio(bts, dsatur_bts) if name != "dsatur" else 1.0
        type_means = "".join(f"{_type_mean(bts, t):>9.1f}" for t in unique_types)

        win_str = f"{win:>6.1f}" if win == win else f"{'—':>6}"
        tie_str = f"{tie:>6.1f}" if tie == tie else f"{'—':>6}"
        lose_str = f"{lose:>6.1f}" if lose == lose else f"{'—':>6}"
        ratio_str = f"{ratio:>7.3f}" if ratio == ratio else f"{'—':>7}"

        print(
            f"{name:<18} {s['mean']:>7.1f} {s['median']:>6.0f} "
            f"{s['p75']:>6.0f} {s['p90']:>6.0f} {s['timeouts']:>4d} "
            f"{win_str}{tie_str}{lose_str}{ratio_str}{type_means}"
        )

    # Per-instance detail for GP models vs DSATUR
    gp_names = [k for k in results if k.startswith("gp_") or k.startswith("model_")]
    if gp_names and dsatur_bts:
        print("\nPer-instance breakdown (GP vs DSATUR, * = GP better, = = tie, x = GP worse):")
        for name in gp_names:
            bts = results[name]
            markers = []
            for g, b in zip(bts, dsatur_bts):
                if g < 0 or b < 0:
                    markers.append("?")
                elif g < b:
                    markers.append("*")
                elif g == b:
                    markers.append("=")
                else:
                    markers.append("x")
            by_type_markers = {}
            for m, t in zip(markers, graph_types):
                by_type_markers.setdefault(t, []).append(m)
            parts = []
            for t in sorted(by_type_markers):
                wins = by_type_markers[t].count("*")
                ties = by_type_markers[t].count("=")
                losses = by_type_markers[t].count("x")
                parts.append(f"{t[:8]}: {wins}W {ties}T {losses}L")
            print(f"  {name:<18} {''.join(markers)}   {'  '.join(parts)}")


# ─── Entry point ──────────────────────────────────────────────────────────────


def main(model_paths: list[str], config_path: str, n_vertices: int,
         holdout_seed: int | None = None):
    cfg = Config.load(config_path)
    pc = cfg.paths
    ev = cfg.evaluation

    if holdout_seed is not None:
        ev.holdout_seed = holdout_seed
        holdout_filename = f"n{n_vertices}_seed{holdout_seed}.json"
    else:
        holdout_filename = f"n{n_vertices}.json"
    holdout_path = Path(pc.holdout_dir) / holdout_filename

    print(f"\n=== Evaluation (n_vertices={n_vertices}, holdout_seed={ev.holdout_seed}) ===\n")
    holdout = _get_or_create_holdout(holdout_path, cfg, n_vertices)
    graph_types = [g["graph_type"] for g in holdout]

    type_counts = {}
    for t in graph_types:
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"Holdout corpus: {len(holdout)} graphs — " +
          ", ".join(f"{c} {t}" for t, c in sorted(type_counts.items())))

    scratch_dir = Path(pc.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # ── Baselines ─────────────────────────────────────────────────────────────
    print("\nRunning baselines...")
    print("  DSATUR...")
    dsatur_bts = run_dsatur(holdout, pc.eclipse_bin, pc.solver_template)
    print("  first_fail...")
    ff_bts = run_first_fail(holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  IDO...")
    ido_bts = run_ido(holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  residual_dsatur...")
    res_dsatur_bts = run_residual_dsatur(holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  hybrid_dsatur...")
    hybrid_bts = run_hybrid_dsatur(holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  rlf_static...")
    rlf_bts = run_rlf_static(holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  dblac_static...")
    dblac_bts = run_dblac_static(holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  sat_resdeg_a0.50 (sat + 0.5·residual_deg)...")
    sar_050_bts = run_sat_alpha_resdeg(0.50, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  sat_resdeg_a1.00 (sat + 1.0·residual_deg)...")
    sar_100_bts = run_sat_alpha_resdeg(1.00, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  adaptive_a_c1.0 (sat + (1.0/deg_range)·deg)...")
    ada_c1_bts = run_adaptive_alpha(1.0, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  adaptive_a_c2.0 (sat + (2.0/deg_range)·deg)...")
    ada_c2_bts = run_adaptive_alpha(2.0, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  adaptive_a_c5.0 (sat + (5.0/deg_range)·deg)...")
    ada_c5_bts = run_adaptive_alpha(5.0, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  adaptive_resdeg_c1.0 (sat + (1.0/deg_range)·res_deg)...")
    adr_c1_bts = run_adaptive_resdeg(1.0, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  adaptive_resdeg_c2.0 (sat + (2.0/deg_range)·res_deg)...")
    adr_c2_bts = run_adaptive_resdeg(2.0, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))
    print("  adaptive_resdeg_c5.0 (sat + (5.0/deg_range)·res_deg)...")
    adr_c5_bts = run_adaptive_resdeg(5.0, holdout, pc.eclipse_bin, pc.solver_template, str(scratch_dir))

    baselines = {
        "dsatur": dsatur_bts,
        "first_fail": ff_bts,
        "ido": ido_bts,
        "res_dsatur": res_dsatur_bts,
        "hybrid_dsatur": hybrid_bts,
        "rlf_static": rlf_bts,
        "dblac_static": dblac_bts,
        "sat_resdeg_a0.50": sar_050_bts,
        "sat_resdeg_a1.00": sar_100_bts,
        "adaptive_c1.0": ada_c1_bts,
        "adaptive_c2.0": ada_c2_bts,
        "adaptive_c5.0": ada_c5_bts,
        "adaptive_resdeg_c1.0": adr_c1_bts,
        "adaptive_resdeg_c2.0": adr_c2_bts,
        "adaptive_resdeg_c5.0": adr_c5_bts,
    }

    # ── GP models ─────────────────────────────────────────────────────────────
    results: dict[str, list[int]] = {}
    print("\nRunning GP models...")
    for model_path in model_paths:
        with open(model_path) as f:
            model_data = json.load(f)
        tree = Node.from_dict(model_data["tree"])
        exp_id = model_data.get("experiment_id", "unknown")
        rank = model_data.get("rank", "?")
        name = f"{exp_id}_r{rank}"
        val_bt = model_data.get("val_mean_bt")
        val_bt = val_bt if val_bt is not None else float("nan")
        print(f"  {name}  (val_mean_bt={val_bt:.2f}, size={tree.size()})")
        print(f"    {tree!r}")
        bts = run_tree(
            tree, holdout, pc.eclipse_bin, pc.solver_template,
            str(scratch_dir), tag=f"eval_{exp_id}_r{rank}",
        )
        results[name] = bts

    # ── Print results ─────────────────────────────────────────────────────────
    _print_results(results, baselines, graph_types)

    # ── Save results JSON ─────────────────────────────────────────────────────
    output = {
        "n_vertices": n_vertices,
        "holdout_path": str(holdout_path),
        "n_holdout": len(holdout),
        "graph_type": graph_types,
        **baselines,
        **results,
    }
    results_path = scratch_dir / f"eval_results_n{n_vertices}.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved -> {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GP models on held-out graphs")
    parser.add_argument("models", nargs="*", help="Model JSON files to evaluate")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--n-vertices", type=int, default=None,
                        help="Graph size for evaluation (default: corpus.n_vertices from config)")
    parser.add_argument("--holdout-seed", type=int, default=None,
                        help="Override holdout seed (generates a separate holdout file; "
                             "default: holdout_seed from config)")
    args = parser.parse_args()

    cfg_for_default = Config.load(args.config)
    n_v = args.n_vertices if args.n_vertices else cfg_for_default.corpus.n_vertices
    main(args.models, args.config, n_v, holdout_seed=args.holdout_seed)
