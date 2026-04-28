"""
train.py — GP training entry point.

Loads config.yaml, runs the island-model GP for N_GENERATIONS, re-ranks the
top-K individuals by direct ECLiPSe backtrack count on a validation corpus,
and saves the top-3 models to models/.

Outputs per run:
    models/exp_NNN_rank{1,2,3}.json     — serialized Node trees + metadata
    experiments/exp_NNN/config.yaml     — config snapshot
    experiments/exp_NNN/gp_stats.json   — per-generation stats

Usage:
    python train.py [--config config.yaml]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import yaml

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.graph_gen import gen_mixed_corpus
from src.gp_tree import (
    Node,
    erc_mutation,
    ramped_half_and_half,
    subtree_crossover,
    subtree_mutation,
)
from src.solver import run_tree


# ─── BT-based fitness ────────────────────────────────────────────────────────


def _bt_fitness(
    tree: Node,
    bt_graphs: list[dict],
    graph_types: list[str],
    cache: dict,
    cfg: Config,
) -> float:
    """
    Evaluate a GP tree by running it as an ECLiPSe heuristic on bt_graphs and
    measuring actual backtrack counts.

    Returns -(weighted_mean_BT) - bt_parsimony * size.
    Higher is better (fewer backtracks = less negative).

    Results are cached by tree repr so clones (common after convergence) cost zero
    additional ECLiPSe calls.  Timeout/failure is penalised at 5000 BT.
    """
    key = repr(tree)
    if key not in cache:
        fc = cfg.fitness
        pc = cfg.paths
        bts = run_tree(
            tree, bt_graphs,
            pc.eclipse_bin, pc.solver_template,
            pc.scratch_dir, tag="bt_fit",
            timeout=fc.bt_timeout,
        )
        wsum = wt = 0.0
        for bt, gtype in zip(bts, graph_types):
            if bt < 0:
                bt = 5000   # timeout / solver failure penalty
            w = 2.0 if gtype in ("er", "planted_partition") else 1.0
            wsum += bt * w
            wt += w
        cache[key] = -(wsum / wt) if wt > 0 else -5000.0
    return cache[key] - cfg.fitness.bt_parsimony * tree.size()


# ─── Seed individual ──────────────────────────────────────────────────────────


def _make_adaptive_seed() -> Node:
    """
    Build the adaptive_c5.0 formula as a GP Node tree:
        sat + (5.0 / deg_range) * deg

    This is the best hand-coded heuristic from the prior experiments, now
    expressible directly as a GP tree because deg_range is a terminal.
    Injecting one copy per island primes the population toward this known-good
    region of the search space without preventing GP from improving on it.
    """
    return Node(op="add", children=[
        Node(op="sat"),
        Node(op="mul", children=[
            Node(op="protected_div", children=[
                Node(op="__const__", const_val=5.0),
                Node(op="deg_range"),
            ]),
            Node(op="deg"),
        ]),
    ])


# ─── Tournament selection ─────────────────────────────────────────────────────


def tournament_select(
    population: list[Node],
    fitnesses: list[float],
    k: int,
    rng: random.Random,
) -> Node:
    contestants = rng.sample(range(len(population)), k)
    winner = max(contestants, key=lambda i: fitnesses[i])
    return population[winner]


# ─── Island evolution ─────────────────────────────────────────────────────────


def _evolve_island(
    island: list[Node],
    fitnesses: list[float],
    bt_graphs: list[dict],
    graph_types: list[str],
    bt_cache: dict,
    rng: random.Random,
    cfg: Config,
) -> tuple[list[Node], list[float]]:
    """
    Advance one island by a single generation using BT-based fitness.

    Convergence restart: when fewer than 25% of individuals are unique (by repr),
    30% of the island is replaced with fresh random trees.  The elitist at index 0
    is never replaced.  Uniqueness check replaces the old fitness-variance check
    because caching makes all clones have identical fitness regardless of variance.
    """
    ec = cfg.evolution
    tc = cfg.tree

    best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
    new_island: list[Node] = [island[best_idx].copy()]

    while len(new_island) < len(island):
        r = rng.random()
        if r < ec.p_crossover:
            p1 = tournament_select(island, fitnesses, ec.tournament_k, rng)
            p2 = tournament_select(island, fitnesses, ec.tournament_k, rng)
            c1, c2 = subtree_crossover(p1, p2, rng, max_tree_depth=tc.max_tree_depth)
            new_island.append(c1)
            if len(new_island) < len(island):
                new_island.append(c2)
        elif r < ec.p_crossover + ec.p_subtree_mut:
            parent = tournament_select(island, fitnesses, ec.tournament_k, rng)
            new_island.append(subtree_mutation(
                parent, tc.max_depth, rng,
                max_tree_depth=tc.max_tree_depth,
                erc_low=tc.erc_low, erc_high=tc.erc_high,
            ))
        else:
            parent = tournament_select(island, fitnesses, ec.tournament_k, rng)
            new_island.append(erc_mutation(
                parent, rng,
                erc_mutation_std=tc.erc_mutation_std,
                max_depth=tc.max_depth,
                erc_low=tc.erc_low, erc_high=tc.erc_high,
            ))

    new_fitnesses = [_bt_fitness(ind, bt_graphs, graph_types, bt_cache, cfg) for ind in new_island]

    # Restart when the island has collapsed to a handful of clones.
    unique_reprs = len(set(repr(ind) for ind in new_island))
    if unique_reprs <= max(2, len(new_island) // 4):
        n_replace = len(new_island) // 3
        fresh = ramped_half_and_half(n_replace, tc.max_depth, rng, tc.erc_low, tc.erc_high)
        worst_idxs = sorted(range(1, len(new_fitnesses)), key=lambda i: new_fitnesses[i])[:n_replace]
        for pos, idx in enumerate(worst_idxs):
            new_island[idx] = fresh[pos]
            new_fitnesses[idx] = _bt_fitness(fresh[pos], bt_graphs, graph_types, bt_cache, cfg)
        print(f"    [restart] unique={unique_reprs}/{len(new_island)} → replaced {n_replace}")

    return new_island, new_fitnesses


# ─── Main evolution loop ──────────────────────────────────────────────────────


def evolve(cfg: Config) -> tuple[list[Node], list[float], list[dict]]:
    """
    Run the island-model GP for cfg.evolution.n_generations generations using
    direct BT-based fitness (actual ECLiPSe backtrack counts on a small corpus).

    N_ISLANDS sub-populations evolve independently.  Every MIGRATION_INTERVAL
    generations the best individual from island i is sent to island (i+1) mod N
    (ring topology), replacing the destination's worst individual.

    Stats are recorded at the START of every generation (gen 0 = initial state),
    so performance is visible from the very beginning.

    Returns (flat_population, flat_fitnesses, per_gen_stats).
    """
    ec = cfg.evolution
    tc = cfg.tree
    fc = cfg.fitness

    rng = random.Random(ec.seed)
    island_rngs = [random.Random(ec.seed + i + 1) for i in range(ec.n_islands)]

    # Build the fixed BT-training corpus (distinct from val/holdout seeds)
    print(f"  Generating BT training corpus ({fc.bt_corpus_size} graphs, seed={fc.bt_corpus_seed})...")
    bt_graphs = gen_mixed_corpus(
        cfg.corpus.n_vertices, fc.bt_corpus_size, base_seed=fc.bt_corpus_seed
    )
    graph_types = [g["graph_type"] for g in bt_graphs]
    type_counts = {t: graph_types.count(t) for t in set(graph_types)}
    print(f"    {type_counts}")
    bt_cache: dict = {}

    print("  Initialising population via ramped half-and-half...")
    all_inds = ramped_half_and_half(ec.pop_size, tc.max_depth, rng, tc.erc_low, tc.erc_high)

    base = ec.pop_size // ec.n_islands
    sizes = [base] * ec.n_islands
    for i in range(ec.pop_size % ec.n_islands):
        sizes[i] += 1
    islands: list[list[Node]] = []
    offset = 0
    for sz in sizes:
        islands.append(all_inds[offset:offset + sz])
        offset += sz

    print("  Computing initial island fitnesses (BT-based)...")
    island_fitnesses: list[list[float]] = [
        [_bt_fitness(ind, bt_graphs, graph_types, bt_cache, cfg) for ind in isl]
        for isl in islands
    ]

    # Seed each island with the adaptive_c5.0 formula (sat + 5/deg_range * deg).
    # Replaces each island's worst individual so it enters selection pressure
    # immediately without dominating the population.
    seed = _make_adaptive_seed()
    seed_fit = _bt_fitness(seed, bt_graphs, graph_types, bt_cache, cfg)
    seed_bt = -bt_cache.get(repr(seed), 5000)
    print(f"  Seeding each island with adaptive_c5.0 (BT fitness={seed_fit:.4f}, mean_BT≈{seed_bt:.1f})")
    for isl_idx in range(ec.n_islands):
        fits = island_fitnesses[isl_idx]
        worst_idx = min(range(len(fits)), key=lambda i: fits[i])
        islands[isl_idx][worst_idx] = seed.copy()
        island_fitnesses[isl_idx][worst_idx] = seed_fit

    per_gen_stats: list[dict] = []

    def _record_gen(gen: int):
        best_fit = float("-inf")
        best_ind = None
        for isl, fits in zip(islands, island_fitnesses):
            idx = max(range(len(fits)), key=lambda i: fits[i])
            if fits[idx] > best_fit:
                best_fit = fits[idx]
                best_ind = isl[idx]
        all_fits = [f for fits in island_fitnesses for f in fits]
        avg_fit = sum(all_fits) / len(all_fits)
        best_bt = -bt_cache.get(repr(best_ind), 5000)
        island_bests = [max(fits) for fits in island_fitnesses]
        island_bts = [
            -bt_cache.get(repr(isl[max(range(len(fits)), key=lambda i: fits[i])]), 5000)
            for isl, fits in zip(islands, island_fitnesses)
        ]
        per_gen_stats.append({
            "generation": gen,
            "best_fitness": best_fit,
            "avg_fitness": avg_fit,
            "best_bt": best_bt,
            "best_tree_repr": repr(best_ind),
            "best_tree_size": best_ind.size(),
            "island_best_fitnesses": island_bests,
            "island_best_bts": island_bts,
            "cache_size": len(bt_cache),
        })
        isl_bt_str = " | ".join(f"{b:.1f}" for b in island_bts)
        print(
            f"  Gen {gen:3d}/{ec.n_generations}  "
            f"best_bt={best_bt:.1f}  fit={best_fit:.4f}  avg={avg_fit:.4f}  "
            f"size={best_ind.size():3d}  cache={len(bt_cache)}  "
            f"islands_bt=[{isl_bt_str}]"
        )

    for gen in range(ec.n_generations):
        if fc.fresh_corpus:
            bt_graphs = gen_mixed_corpus(
                cfg.corpus.n_vertices, fc.bt_corpus_size,
                base_seed=fc.bt_corpus_seed + gen,
            )
            graph_types = [g["graph_type"] for g in bt_graphs]
            bt_cache.clear()
        _record_gen(gen)
        for isl_idx in range(ec.n_islands):
            islands[isl_idx], island_fitnesses[isl_idx] = _evolve_island(
                islands[isl_idx], island_fitnesses[isl_idx],
                bt_graphs, graph_types, bt_cache,
                island_rngs[isl_idx], cfg,
            )
        if (gen + 1) % ec.migration_interval == 0:
            migrants = []
            for isl_idx in range(ec.n_islands):
                fits = island_fitnesses[isl_idx]
                best_idx = max(range(len(fits)), key=lambda i: fits[i])
                migrants.append((islands[isl_idx][best_idx].copy(), fits[best_idx]))
            for src_idx, (migrant, migrant_fit) in enumerate(migrants):
                dst_idx = (src_idx + 1) % ec.n_islands
                fits = island_fitnesses[dst_idx]
                worst_idx = min(range(len(fits)), key=lambda i: fits[i])
                islands[dst_idx][worst_idx] = migrant.copy()
                island_fitnesses[dst_idx][worst_idx] = migrant_fit

    _record_gen(ec.n_generations)

    population = [ind for isl in islands for ind in isl]
    fitnesses = [f for fits in island_fitnesses for f in fits]
    return population, fitnesses, per_gen_stats


# ─── Direct BT re-ranking ─────────────────────────────────────────────────────


def direct_backtrack_selection(
    candidates: list[Node],
    candidate_fits: list[float],
    cfg: Config,
    top_n: int = 3,
) -> tuple[list[Node], list[float], list[float]]:
    """
    Re-rank candidates by actual ECLiPSe BT count on a validation corpus.

    Returns (top_n trees, their surrogate fitnesses, their val mean BT scores).
    ER and planted-partition graphs are weighted 2× in the BT mean.
    Duplicates (same tree repr) are removed before evaluation.
    """
    ec = cfg.evolution
    ev = cfg.evaluation
    pc = cfg.paths

    val_graphs = gen_mixed_corpus(
        cfg.corpus.n_vertices, ev.val_n_graphs, base_seed=ev.val_seed
    )
    graph_types = [g["graph_type"] for g in val_graphs]
    er_count = graph_types.count("er")
    reg_count = graph_types.count("regular")
    pp_count = graph_types.count("planted_partition")
    print(
        f"  Direct BT eval on {ev.val_n_graphs} val graphs "
        f"({er_count} ER, {reg_count} regular, {pp_count} planted)..."
    )

    seen: set[str] = set()
    unique: list[tuple[Node, float]] = []
    for tree, fit in zip(candidates, candidate_fits):
        r = repr(tree)
        if r not in seen:
            seen.add(r)
            unique.append((tree, fit))
    if len(unique) < len(candidates):
        print(f"  (deduplicated {len(candidates) - len(unique)} clones)")

    results: list[tuple[float, float, Node]] = []
    for rank, (tree, surr_fit) in enumerate(unique, 1):
        bts = run_tree(
            tree, val_graphs,
            pc.eclipse_bin, pc.solver_template,
            pc.scratch_dir, tag=f"dbt_{rank}",
        )
        weighted_sum = weight_sum = 0.0
        for bt, gtype in zip(bts, graph_types):
            if bt < 0:
                bt = 5000   # timeout penalty — consistent with _bt_fitness
            w = 2.0 if gtype in ("er", "planted_partition") else 1.0
            weighted_sum += bt * w
            weight_sum += w
        mean_bt = weighted_sum / weight_sum if weight_sum > 0 else float("inf")
        results.append((mean_bt, surr_fit, tree))
        print(
            f"    Candidate {rank:2d}/{len(unique)}: "
            f"weighted mean BT = {mean_bt:.2f}  (train_fit={surr_fit:.4f})"
        )

    results.sort(key=lambda x: x[0])
    top = results[:top_n]
    return [t for _, _, t in top], [s for _, s, _ in top], [m for m, _, _ in top]


# ─── Experiment bookkeeping ───────────────────────────────────────────────────


def _next_experiment_id(experiments_dir: Path) -> str:
    existing = sorted(experiments_dir.glob("exp_*"))
    n = int(existing[-1].name.split("_")[1]) + 1 if existing else 1
    return f"exp_{n:03d}"


def _save_model(
    tree: Node,
    rank: int,
    exp_id: str,
    train_fitness: float,
    val_mean_bt: float,
    models_dir: Path,
):
    model = {
        "experiment_id": exp_id,
        "rank": rank,
        "tree_repr": repr(tree),
        "tree_size": tree.size(),
        "train_fitness": train_fitness,
        "val_mean_bt": val_mean_bt,
        "tree": tree.to_dict(),
    }
    path = models_dir / f"{exp_id}_rank{rank}.json"
    with open(path, "w") as f:
        json.dump(model, f, indent=2)
    print(f"  Model saved -> {path}")
    return path


# ─── Entry point ──────────────────────────────────────────────────────────────


def main(config_path: str = "config.yaml"):
    cfg = Config.load(config_path)
    pc = cfg.paths
    ec = cfg.evolution

    experiments_dir = Path(pc.experiments_dir)
    models_dir = Path(pc.models_dir)
    scratch_dir = Path(pc.scratch_dir)

    for d in (experiments_dir, models_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    exp_id = _next_experiment_id(experiments_dir)
    exp_dir = experiments_dir / exp_id
    exp_dir.mkdir()
    print(f"\n=== Experiment {exp_id} ===\n")

    # Save config snapshot
    shutil.copy(config_path, exp_dir / "config.yaml")

    print(
        f"Running GP  (pop={ec.pop_size}, gens={ec.n_generations}, "
        f"tournament_k={ec.tournament_k}, islands={ec.n_islands})"
    )
    print(
        f"  Operators: crossover={ec.p_crossover:.0%}  "
        f"subtree_mut={ec.p_subtree_mut:.0%}  "
        f"erc_mut={(1-ec.p_crossover-ec.p_subtree_mut):.0%}"
    )
    print(
        f"  BT fitness: corpus_size={cfg.fitness.bt_corpus_size}  "
        f"timeout={cfg.fitness.bt_timeout}s  parsimony={cfg.fitness.bt_parsimony}\n"
    )

    population, fitnesses, stats = evolve(cfg)

    stats_path = exp_dir / "gp_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nPer-generation stats -> {stats_path}")

    # Re-rank top-K by direct ECLiPSe BT count
    ranked_idx = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True)
    top_k = [population[i] for i in ranked_idx[:ec.top_k_direct]]
    top_k_fits = [fitnesses[i] for i in ranked_idx[:ec.top_k_direct]]

    print(f"\nRe-ranking top-{ec.top_k_direct} by direct ECLiPSe BT count...")
    top3, top3_fits, top3_val_bts = direct_backtrack_selection(top_k, top_k_fits, cfg, top_n=3)

    print("\nTop-3 individuals (ranked by direct BT):")
    saved_paths = []
    for rank, (tree, train_fit, val_bt) in enumerate(zip(top3, top3_fits, top3_val_bts), 1):
        print(f"  #{rank}  train_fit={train_fit:.4f}  val_mean_bt={val_bt:.2f}  size={tree.size()}")
        print(f"       {tree!r}")
        p = _save_model(tree, rank, exp_id, train_fit, val_bt, models_dir)
        saved_paths.append(str(p))

    print(f"\nTo evaluate: python evaluate.py {' '.join(saved_paths)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GP heuristic for graph 3-coloring")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()
    main(args.config)
