"""
collect_traces.py — Stage 1 entry point: generate training corpus and collect
                    multi-heuristic traces.

Runs DSATUR and first-fail on each graph, computes subtree backtrack counts,
matches branch-point states across heuristics, and saves the annotated traces.

Outputs:
    data/corpus/train_n30.json   — generated training graphs
    data/corpus/traces_n30.json  — DSATUR traces annotated with subtree BTs
                                   and cross-heuristic outcomes (first-fail)

Usage:
    python collect_traces.py [--config config.yaml]

Trace format note
-----------------
The v2 trace format stores vertex IDs for unchosen candidates, the cumulative
BT count at each branch point (bt_at_entry), the subtree backtrack count
(subtree_bt), and any cross-heuristic outcomes discovered by state matching.
Old trace files (v1) cannot be used with the new ranking_correlation_fitness —
regenerate by re-running this script.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus, save_corpus
from src.solver import collect_multi_heuristic_traces, save_traces


def main(config_path: str = "config.yaml"):
    cfg = Config.load(config_path)
    pc = cfg.paths
    cc = cfg.corpus

    corpus_dir = Path(pc.corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = corpus_dir / f"train_n{cc.n_vertices}.json"
    traces_path = corpus_dir / f"traces_n{cc.n_vertices}.json"

    print(f"Generating mixed training corpus "
          f"(n={cc.n_vertices}, {cc.n_graphs} graphs, seed={cc.seed})...")
    corpus = gen_mixed_corpus(cc.n_vertices, cc.n_graphs, base_seed=cc.seed)
    save_corpus(corpus, str(corpus_path))

    by_type: dict[str, list] = {}
    for g in corpus:
        by_type.setdefault(g["graph_type"], []).append(g["n_edges"])
    for t, edges in sorted(by_type.items()):
        print(f"  {t:20s}: {len(edges):2d} graphs, "
              f"edges {min(edges)}–{max(edges)}, mean {sum(edges)/len(edges):.1f}")

    heuristics = cfg.fitness.trace_heuristics
    print(f"\nCollecting traces  "
          f"(heuristics={heuristics}, eclipse={pc.eclipse_bin})...")
    traces = collect_multi_heuristic_traces(
        corpus,
        eclipse_bin=pc.eclipse_bin,
        solver_ecl=pc.solver_template,
        scratch_dir=pc.scratch_dir,
        timeout_sec=60,
    )
    save_traces(traces, str(traces_path))

    # ── Summary stats ────────────────────────────────────────────────────────
    total_bps = sum(len(t.branch_points) for t in traces)
    n_bad = sum(
        1 for t in traces for bp in t.branch_points if bp.subtree_bt > 0
    )
    n_cross = sum(
        1 for t in traces
        for bp in t.branch_points if bp.cross_heuristic_outcomes
    )
    mean_subtree_bt = (
        sum(bp.subtree_bt for t in traces for bp in t.branch_points) / max(1, total_bps)
    )

    print(f"\nTrace corpus summary:")
    print(f"  {total_bps} branch points across {len(traces)} graphs")
    print(f"  {n_bad} BPs with subtree_bt > 0  "
          f"({100*n_bad/max(1,total_bps):.1f}% suboptimal decisions)")
    print(f"  Mean subtree_bt per BP: {mean_subtree_bt:.2f}")
    print(f"  {n_cross} BPs with cross-heuristic ranking data "
          f"({100*n_cross/max(1,total_bps):.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect multi-heuristic traces for GP training"
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
