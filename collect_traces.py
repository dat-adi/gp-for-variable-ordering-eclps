"""
collect_traces.py — Stage 1 entry point: generate training corpus and collect DSATUR traces.

Reads config.yaml for graph generation parameters and ECLiPSe binary path.
Outputs:
    data/corpus/train_n30.json   — generated training graphs
    data/corpus/traces_n30.json  — DSATUR branch-point traces

Usage:
    python collect_traces.py [--config config.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus, save_corpus
from src.solver import collect_traces, save_traces, load_traces


def main(config_path: str = "config.yaml"):
    cfg = Config.load(config_path)
    pc = cfg.paths
    cc = cfg.corpus
    fc = cfg.fitness

    corpus_dir = Path(pc.corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = corpus_dir / f"train_n{cc.n_vertices}.json"
    traces_path = corpus_dir / f"traces_n{cc.n_vertices}.json"

    print(f"Generating mixed training corpus (n={cc.n_vertices}, {cc.n_graphs} graphs, seed={cc.seed})...")
    corpus = gen_mixed_corpus(cc.n_vertices, cc.n_graphs, base_seed=cc.seed)
    save_corpus(corpus, str(corpus_path))

    by_type: dict[str, list] = {}
    for g in corpus:
        by_type.setdefault(g["graph_type"], []).append(g["n_edges"])
    for t, edges in sorted(by_type.items()):
        print(f"  {t:20s}: {len(edges):2d} graphs, "
              f"edges {min(edges)}–{max(edges)}, mean {sum(edges)/len(edges):.1f}")

    print(f"\nCollecting DSATUR traces (eclipse={pc.eclipse_bin})...")
    traces = collect_traces(
        corpus,
        eclipse_bin=pc.eclipse_bin,
        solver_ecl=pc.solver_template,
        timeout_sec=60,
        lookahead_k=fc.backtrack_lookahead_k,
    )
    save_traces(traces, str(traces_path))

    total_bps = sum(len(t.branch_points) for t in traces)
    n_bad = sum(1 for t in traces for bp in t.branch_points if bp.backtrack_within_k)
    print(f"\nTrace corpus: {total_bps} branch points, "
          f"{n_bad} labeled backtrack-prone ({100*n_bad/total_bps:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect DSATUR traces for GP training")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
