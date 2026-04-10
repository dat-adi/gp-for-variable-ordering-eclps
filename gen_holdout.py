"""
gen_holdout.py — Generate and persist the holdout evaluation corpus.

Creates data/holdout/n{N}.json with holdout_n_graphs graphs (default 60,
20 per type) using holdout_seed from config.yaml.  Run once; subsequent
evaluate.py calls reuse the saved file for a consistent benchmark.

Usage:
    python gen_holdout.py [--config config.yaml] [--n-vertices 30]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus, save_corpus


def main(config_path: str = "config.yaml", n_vertices: int = None):
    cfg = Config.load(config_path)
    ev = cfg.evaluation
    pc = cfg.paths

    n = n_vertices if n_vertices else cfg.corpus.n_vertices
    holdout_path = Path(pc.holdout_dir) / f"n{n}.json"

    print(f"Generating holdout corpus: n={n}, {ev.holdout_n_graphs} graphs, seed={ev.holdout_seed}")
    corpus = gen_mixed_corpus(n, ev.holdout_n_graphs, base_seed=ev.holdout_seed)

    by_type: dict[str, int] = {}
    for g in corpus:
        by_type[g["graph_type"]] = by_type.get(g["graph_type"], 0) + 1
    for t, c in sorted(by_type.items()):
        print(f"  {t:20s}: {c} graphs")

    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    save_corpus(corpus, str(holdout_path))
    print(f"Holdout saved -> {holdout_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate holdout evaluation corpus")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, default=None)
    args = parser.parse_args()
    main(args.config, args.n_vertices)
