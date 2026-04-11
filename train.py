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
from src.fitness import stratified_ranking_correlation, per_type_ranking_correlation
from src.solver import run_tree, load_traces_with_corpus_backfill


# ─── Penalized fitness ────────────────────────────────────────────────────────


def _penalized_fitness(ind: Node, traces, parsimony_coeff: float) -> float:
    return stratified_ranking_correlation(ind, traces) - parsimony_coeff * ind.size()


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
    traces,
    rng: random.Random,
    cfg: Config,
) -> tuple[list[Node], list[float]]:
    """
    Advance one island by a single generation.

    Includes convergence restart: when fitness variance drops below threshold
    (and mean > 0.6, confirming real evolution has occurred), 30% of the
    island is replaced with fresh random trees.  The elitist at index 0 is
    never replaced.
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

    new_fitnesses = [_penalized_fitness(ind, traces, ec.parsimony_coeff) for ind in new_island]

    mean_fit = sum(new_fitnesses) / len(new_fitnesses)
    var_fit = sum((f - mean_fit) ** 2 for f in new_fitnesses) / len(new_fitnesses)
    if var_fit < ec.convergence_var_threshold and mean_fit > 0.6:
        n_replace = len(new_island) // 3
        fresh = ramped_half_and_half(
            n_replace, tc.max_depth, rng, tc.erc_low, tc.erc_high
        )
        worst_idxs = sorted(range(1, len(new_fitnesses)), key=lambda i: new_fitnesses[i])[:n_replace]
        for pos, idx in enumerate(worst_idxs):
            new_island[idx] = fresh[pos]
            new_fitnesses[idx] = _penalized_fitness(fresh[pos], traces, ec.parsimony_coeff)
        print(f"    [restart] var={var_fit:.2e} → replaced {n_replace} individuals")

    return new_island, new_fitnesses


# ─── Main evolution loop ──────────────────────────────────────────────────────


def evolve(traces, cfg: Config) -> tuple[list[Node], list[float], list[dict]]:
    """
    Run the island-model GP for cfg.evolution.n_generations generations.

    N_ISLANDS sub-populations evolve independently.  Every MIGRATION_INTERVAL
    generations the best individual from island i is sent to island (i+1) mod N
    (ring topology), replacing the destination's worst individual.

    Stats are recorded at the START of every generation (gen 0 = initial state),
    so performance is visible from the very beginning.

    Returns (flat_population, flat_fitnesses, per_gen_stats).
    """
    ec = cfg.evolution
    tc = cfg.tree

    rng = random.Random(ec.seed)
    island_rngs = [random.Random(ec.seed + i + 1) for i in range(ec.n_islands)]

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

    island_fitnesses: list[list[float]] = [
        [_penalized_fitness(ind, traces, ec.parsimony_coeff) for ind in isl]
        for isl in islands
    ]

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
        per_type = per_type_ranking_correlation(best_ind, traces)
        island_bests = [max(fits) for fits in island_fitnesses]
        per_gen_stats.append({
            "generation": gen,
            "best_fitness": best_fit,
            "avg_fitness": avg_fit,
            "best_tree_repr": repr(best_ind),
            "best_tree_size": best_ind.size(),
            "per_type_fitness": per_type,
            "island_best_fitnesses": island_bests,
        })
        type_str = "  ".join(f"{k}={v:.3f}" for k, v in sorted(per_type.items()))
        isl_str = " | ".join(f"{f:.4f}" for f in island_bests)
        print(
            f"  Gen {gen:3d}/{ec.n_generations}  "
            f"best={best_fit:.4f}  avg={avg_fit:.4f}  "
            f"size={best_ind.size():3d}  [{type_str}]  islands=[{isl_str}]"
        )

    for gen in range(ec.n_generations):
        _record_gen(gen)
        for isl_idx in range(ec.n_islands):
            islands[isl_idx], island_fitnesses[isl_idx] = _evolve_island(
                islands[isl_idx], island_fitnesses[isl_idx], traces, island_rngs[isl_idx], cfg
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
                continue
            w = 2.0 if gtype in ("er", "planted_partition") else 1.0
            weighted_sum += bt * w
            weight_sum += w
        mean_bt = weighted_sum / weight_sum if weight_sum > 0 else float("inf")
        results.append((mean_bt, surr_fit, tree))
        print(
            f"    Candidate {rank:2d}/{len(unique)}: "
            f"weighted mean BT = {mean_bt:.2f}  (surrogate={surr_fit:.4f})"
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
    surrogate_fitness: float,
    val_mean_bt: float,
    models_dir: Path,
):
    model = {
        "experiment_id": exp_id,
        "rank": rank,
        "tree_repr": repr(tree),
        "tree_size": tree.size(),
        "surrogate_fitness": surrogate_fitness,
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
    corpus_dir = Path(pc.corpus_dir)
    scratch_dir = Path(pc.scratch_dir)

    for d in (experiments_dir, models_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    exp_id = _next_experiment_id(experiments_dir)
    exp_dir = experiments_dir / exp_id
    exp_dir.mkdir()
    print(f"\n=== Experiment {exp_id} ===\n")

    # Save config snapshot
    shutil.copy(config_path, exp_dir / "config.yaml")

    # Load training traces
    n_v = cfg.corpus.n_vertices
    traces_path = str(corpus_dir / f"traces_n{n_v}.json")
    corpus_path = str(corpus_dir / f"train_n{n_v}.json")
    print("Loading trace corpus...")
    traces = load_traces_with_corpus_backfill(traces_path, corpus_path)
    total_bps = sum(len(t.branch_points) for t in traces)
    print(f"  {len(traces)} graphs, {total_bps} branch points\n")

    print(
        f"Running GP  (pop={ec.pop_size}, gens={ec.n_generations}, "
        f"tournament_k={ec.tournament_k}, islands={ec.n_islands})"
    )
    print(
        f"  Operators: crossover={ec.p_crossover:.0%}  "
        f"subtree_mut={ec.p_subtree_mut:.0%}  "
        f"erc_mut={(1-ec.p_crossover-ec.p_subtree_mut):.0%}\n"
    )

    population, fitnesses, stats = evolve(traces, cfg)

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
    for rank, (tree, surr_fit, val_bt) in enumerate(zip(top3, top3_fits, top3_val_bts), 1):
        print(f"  #{rank}  surrogate={surr_fit:.4f}  val_mean_bt={val_bt:.2f}  size={tree.size()}")
        print(f"       {tree!r}")
        p = _save_model(tree, rank, exp_id, surr_fit, val_bt, models_dir)
        saved_paths.append(str(p))

    print(f"\nTo evaluate: python evaluate.py {' '.join(saved_paths)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GP heuristic for graph 3-coloring")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()
    main(args.config)
