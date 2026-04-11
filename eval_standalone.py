"""
eval_standalone.py — Evaluate standalone greedy/metaheuristic coloring algorithms.

Runs RLF, DBLAC, and EO as pure Python algorithms (no ECLiPSe CP solver).
Reports success rate and coloring effort per algorithm and graph type.

Metrics:
  RLF / DBLAC : success rate (% of graphs 3-colored within greedy steps)
  EO          : success rate + mean iterations for successful cases

Note: these algorithms are INCOMPLETE — they may fail to 3-color a graph
even when a valid 3-coloring exists.  The CP-based heuristics in evaluate.py
are always complete (always find a coloring if one exists).

Usage:
    python eval_standalone.py
    python eval_standalone.py --n-vertices 50
    python eval_standalone.py --n-vertices 100 --eo-iterations 50000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import load_corpus, gen_mixed_corpus, save_corpus
from src.greedy_heuristics import rlf_coloring, dblac_coloring, eo_coloring


def _validate_coloring(graph: dict, coloring) -> bool:
    """Return True if coloring is a valid proper 3-coloring."""
    if coloring is None:
        return False
    if isinstance(coloring, dict):
        color_of = coloring
    else:
        color_of = {v: coloring[v] for v in range(graph["n_vertices"])}
    for u, v in graph["edges"]:
        if color_of[u] == color_of[v]:
            return False
    return True


def _run_greedy(graphs: list[dict], algo_fn, **kwargs) -> list[dict]:
    """Run a greedy coloring function on each graph; return result dicts."""
    results = []
    for graph in graphs:
        coloring = algo_fn(graph, **kwargs)
        valid = _validate_coloring(graph, coloring)
        results.append({
            "success": coloring is not None and valid,
            "valid": valid,
            "graph_type": graph.get("graph_type", "unknown"),
        })
    return results


def _run_eo(graphs: list[dict], max_iterations: int, tau: float, seed: int) -> list[dict]:
    results = []
    for graph in graphs:
        coloring, iters = eo_coloring(graph, max_iterations=max_iterations, tau=tau, seed=seed)
        valid = _validate_coloring(graph, coloring) if coloring is not None else False
        results.append({
            "success": valid,
            "iterations": iters,
            "graph_type": graph.get("graph_type", "unknown"),
        })
    return results


def _print_greedy_summary(name: str, results: list[dict], graph_types: list[str]):
    n = len(results)
    success_rate = 100.0 * sum(r["success"] for r in results) / n
    unique_types = sorted(set(graph_types))
    type_rates = {}
    for gtype in unique_types:
        subset = [r for r, t in zip(results, graph_types) if t == gtype]
        type_rates[gtype] = 100.0 * sum(r["success"] for r in subset) / len(subset) if subset else float("nan")
    type_str = "  ".join(f"{t[:8]}: {type_rates[t]:.1f}%" for t in unique_types)
    print(f"  {name:<20} success={success_rate:5.1f}%   {type_str}")


def _print_eo_summary(results: list[dict], graph_types: list[str]):
    n = len(results)
    success_rate = 100.0 * sum(r["success"] for r in results) / n
    successful_iters = [r["iterations"] for r in results if r["success"]]
    mean_iters = sum(successful_iters) / len(successful_iters) if successful_iters else float("nan")
    unique_types = sorted(set(graph_types))
    type_parts = []
    for gtype in unique_types:
        subset = [r for r, t in zip(results, graph_types) if t == gtype]
        sr = 100.0 * sum(r["success"] for r in subset) / len(subset) if subset else float("nan")
        si = [r["iterations"] for r in subset if r["success"]]
        mi = sum(si) / len(si) if si else float("nan")
        type_parts.append(f"{gtype[:8]}: {sr:.1f}% ({mi:.0f} iters)")
    print(f"  {'eo':<20} success={success_rate:5.1f}%  mean_iters={mean_iters:.0f}   " +
          "  ".join(type_parts))


def main(config_path: str, n_vertices: int, eo_iterations: int, eo_seed: int):
    cfg = Config.load(config_path)
    pc = cfg.paths
    ev = cfg.evaluation

    holdout_path = Path(pc.holdout_dir) / f"n{n_vertices}.json"
    if holdout_path.exists():
        holdout = load_corpus(str(holdout_path))
    else:
        print(f"Generating holdout (n={n_vertices}, seed={ev.holdout_seed})...")
        holdout = gen_mixed_corpus(n_vertices, ev.holdout_n_graphs, base_seed=ev.holdout_seed)
        holdout_path.parent.mkdir(parents=True, exist_ok=True)
        save_corpus(holdout, str(holdout_path))

    graph_types = [g["graph_type"] for g in holdout]
    type_counts = {}
    for t in graph_types:
        type_counts[t] = type_counts.get(t, 0) + 1

    print(f"\n=== Standalone greedy evaluation (n={n_vertices}) ===")
    print(f"Holdout: {len(holdout)} graphs — " +
          ", ".join(f"{c} {t}" for t, c in sorted(type_counts.items())))
    print()
    print("Algorithm            Metric")
    print("─" * 70)

    rlf_results = _run_greedy(holdout, rlf_coloring, max_colors=3)
    _print_greedy_summary("rlf", rlf_results, graph_types)

    dblac_results = _run_greedy(holdout, dblac_coloring, max_colors=3)
    _print_greedy_summary("dblac", dblac_results, graph_types)

    eo_results = _run_eo(holdout, max_iterations=eo_iterations, tau=1.3, seed=eo_seed)
    _print_eo_summary(eo_results, graph_types)

    print()
    print("Note: RLF and DBLAC are deterministic greedy algorithms (success rate only).")
    print(f"      EO uses up to {eo_iterations} iterations per graph (seed={eo_seed}).")
    print("      All CP-based heuristics in evaluate.py are complete (always succeed).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, default=None)
    parser.add_argument("--eo-iterations", type=int, default=10_000)
    parser.add_argument("--eo-seed", type=int, default=42)
    args = parser.parse_args()

    cfg_for_default = Config.load(args.config)
    n_v = args.n_vertices if args.n_vertices else cfg_for_default.corpus.n_vertices
    main(args.config, n_v, args.eo_iterations, args.eo_seed)
