"""
gen_holdout.py — Generate and persist the holdout evaluation corpus.

Creates data/holdout/n{N}.json (primary) and data/holdout/n{N}_seed{S}.json
(seeded cross-validation files) with holdout_n_graphs graphs (150 by default,
50 per type).  Run once per seed; subsequent evaluate.py / cross_validate.py
calls reuse saved files for a consistent benchmark.

Usage:
    python gen_holdout.py                          # primary (holdout_seed from config)
    python gen_holdout.py --seeds 1111 2222 3333   # seeded cross-val files
    python gen_holdout.py --all-seeds              # primary + all standard CV seeds
    python gen_holdout.py --n-vertices 50          # different graph size
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus, save_corpus

ALL_CV_SEEDS = [9999, 1111, 2222, 3333, 4444, 5555, 6666, 7777]


def gen_one(n: int, n_graphs: int, seed: int, holdout_dir: Path, label: str):
    filename = f"n{n}_seed{seed}.json" if label != "primary" else f"n{n}.json"
    path = holdout_dir / filename
    print(f"Generating {filename}: n={n}, {n_graphs} graphs, seed={seed}")
    corpus = gen_mixed_corpus(n, n_graphs, base_seed=seed)
    by_type: dict[str, int] = {}
    for g in corpus:
        by_type[g["graph_type"]] = by_type.get(g["graph_type"], 0) + 1
    for t, c in sorted(by_type.items()):
        print(f"  {t:20s}: {c} graphs")
    holdout_dir.mkdir(parents=True, exist_ok=True)
    save_corpus(corpus, str(path))
    print(f"  -> {path}\n")


def main(config_path: str, n_vertices: int | None, seeds: list[int], all_seeds: bool):
    cfg = Config.load(config_path)
    ev = cfg.evaluation
    pc = cfg.paths

    n = n_vertices if n_vertices else cfg.corpus.n_vertices
    holdout_dir = Path(pc.holdout_dir)

    if all_seeds:
        seeds_to_gen = ALL_CV_SEEDS
        gen_primary = True
    elif seeds:
        seeds_to_gen = seeds
        gen_primary = False
    else:
        seeds_to_gen = []
        gen_primary = True

    if gen_primary:
        gen_one(n, ev.holdout_n_graphs, ev.holdout_seed, holdout_dir, "primary")

    for seed in seeds_to_gen:
        gen_one(n, ev.holdout_n_graphs, seed, holdout_dir, "cv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate holdout evaluation corpus")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", metavar="S",
                        help="Generate seeded cross-val files for these seeds")
    parser.add_argument("--all-seeds", action="store_true",
                        help=f"Generate primary + all standard CV seeds: {ALL_CV_SEEDS}")
    args = parser.parse_args()
    main(args.config, args.n_vertices, args.seeds or [], args.all_seeds)
