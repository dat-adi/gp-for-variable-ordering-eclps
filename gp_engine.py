"""
gp_engine.py — GP main loop: population initialisation, tournament selection,
               generational loop, ECLiPSe serialisation, held-out evaluation.

After GP terminates the top-K individuals (by surrogate fitness) are re-ranked
by actual ECLiPSe backtrack count on a validation corpus, and the top-3 are run
on held-out graphs and compared against DSATUR and first_fail.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

from graph_gen import gen_mixed_corpus
from gp_tree import (
    MAX_DEPTH,
    Node,
    erc_mutation,
    generate_ecl_solver,
    generate_ff_solver,
    ramped_half_and_half,
    subtree_crossover,
    subtree_mutation,
)
from fitness import load_fitness_corpus, stratified_ranking_accuracy, per_type_ranking_accuracy
from trace_collector import _write_graph_fact_file

# ─── Hyperparameters ──────────────────────────────────────────────────────────

POP_SIZE = 150
N_GENERATIONS = 200
TOURNAMENT_K = 3
P_CROSSOVER = 0.70
P_SUBTREE_MUT = 0.20
# P_ERC_MUT = 1 - P_CROSSOVER - P_SUBTREE_MUT = 0.10

# Parsimony pressure: fitness penalty per tree node
PARSIMONY_COEFF = 0.001

# Island model: number of sub-populations and migration interval (in generations)
N_ISLANDS = 3
MIGRATION_INTERVAL = 25   # migrate best individual from each island every N gens (ring topology)

# After evolution, re-rank this many top individuals using actual ECLiPSe BT counts
TOP_K_DIRECT = 50

# Island restart: if an island's fitness variance drops below this, replace 30% with fresh trees
CONVERGENCE_VAR_THRESHOLD = 1e-5

ECLIPSE_BIN = "/home/datadi/Code/coursework/declarative_programming/eclipse/bin/x86_64_linux/eclipse"
SOLVER_TEMPLATE = Path(__file__).parent / "solver_trace.ecl"
DATA_DIR = Path(__file__).parent / "data"

STATS_PATH = DATA_DIR / "gp_stats.json"
COMPARISON_PATH = DATA_DIR / "holdout_comparison.json"


# ─── Penalized fitness ────────────────────────────────────────────────────────


def _penalized_fitness(ind, traces) -> float:
    return stratified_ranking_accuracy(ind, traces) - PARSIMONY_COEFF * ind.size()


# ─── Tournament selection ─────────────────────────────────────────────────────


def tournament_select(
    population: list[Node],
    fitnesses: list[float],
    k: int = TOURNAMENT_K,
    rng: random.Random = None,
) -> Node:
    if rng is None:
        rng = random.Random()
    contestants = rng.sample(range(len(population)), k)
    winner = max(contestants, key=lambda i: fitnesses[i])
    return population[winner]


# ─── Generational loop ────────────────────────────────────────────────────────


def _evolve_island(
    island: list[Node],
    fitnesses: list[float],
    traces,
    rng: random.Random,
) -> tuple[list[Node], list[float]]:
    """
    Advance one island by a single generation. Returns (new_island, new_fitnesses).

    Includes convergence detection: if the island's fitness variance drops below
    CONVERGENCE_VAR_THRESHOLD (and mean fitness is above 0.6, confirming the
    population has actually evolved), 30% of the island is replaced with fresh
    random trees to restore diversity.  The elitist at index 0 is never replaced.
    """
    best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
    new_island: list[Node] = [island[best_idx].copy()]   # elitism

    while len(new_island) < len(island):
        r = rng.random()
        if r < P_CROSSOVER:
            p1 = tournament_select(island, fitnesses, TOURNAMENT_K, rng)
            p2 = tournament_select(island, fitnesses, TOURNAMENT_K, rng)
            c1, c2 = subtree_crossover(p1, p2, rng)
            new_island.append(c1)
            if len(new_island) < len(island):
                new_island.append(c2)
        elif r < P_CROSSOVER + P_SUBTREE_MUT:
            parent = tournament_select(island, fitnesses, TOURNAMENT_K, rng)
            new_island.append(subtree_mutation(parent, MAX_DEPTH, rng))
        else:
            parent = tournament_select(island, fitnesses, TOURNAMENT_K, rng)
            new_island.append(erc_mutation(parent, rng))

    new_fitnesses = [_penalized_fitness(ind, traces) for ind in new_island]

    # Convergence detection: restart 30% of island when fitness variance collapses.
    mean_fit = sum(new_fitnesses) / len(new_fitnesses)
    var_fit = sum((f - mean_fit) ** 2 for f in new_fitnesses) / len(new_fitnesses)
    if var_fit < CONVERGENCE_VAR_THRESHOLD and mean_fit > 0.6:
        n_replace = len(new_island) // 3
        fresh = ramped_half_and_half(n_replace, MAX_DEPTH, rng)
        # Sort from index 1 upward — index 0 is the elitist, never replaced
        worst_idxs = sorted(range(1, len(new_fitnesses)), key=lambda i: new_fitnesses[i])[:n_replace]
        for pos, idx in enumerate(worst_idxs):
            new_island[idx] = fresh[pos]
            new_fitnesses[idx] = _penalized_fitness(fresh[pos], traces)
        print(f"    [restart] var={var_fit:.2e} → replaced {n_replace} individuals")

    return new_island, new_fitnesses


def evolve(
    traces,
    seed: int = 0,
) -> tuple[list[Node], list[float], list[dict]]:
    """
    Run GP for N_GENERATIONS generations using an island model.

    N_ISLANDS sub-populations evolve independently.  Every MIGRATION_INTERVAL
    generations the best individual from each island is sent to the next island
    in a ring (island i → island (i+1) mod N) replacing the destination's worst.
    Ring topology limits spread to one hop per event, preserving diversity.

    Each island has its own independent RNG.  When an island converges (fitness
    variance < CONVERGENCE_VAR_THRESHOLD), 30% is replaced with fresh random
    trees to escape the local optimum.

    Returns (final_population, final_fitnesses, per_gen_stats).
    per_gen_stats has one entry per generation (0..N_GENERATIONS), recorded at
    the START of each generation so progress is visible from gen 0.
    """
    rng = random.Random(seed)
    # Each island gets its own independent RNG so evolution is truly parallel.
    island_rngs = [random.Random(seed + i + 1) for i in range(N_ISLANDS)]

    print("  Initialising population via ramped half-and-half...")
    all_inds = ramped_half_and_half(POP_SIZE, MAX_DEPTH, rng)

    # Distribute evenly across islands (last island gets any remainder)
    base = POP_SIZE // N_ISLANDS
    sizes = [base] * N_ISLANDS
    for i in range(POP_SIZE % N_ISLANDS):
        sizes[i] += 1
    islands: list[list[Node]] = []
    offset = 0
    for sz in sizes:
        islands.append(all_inds[offset:offset + sz])
        offset += sz

    island_fitnesses: list[list[float]] = [
        [_penalized_fitness(ind, traces) for ind in isl] for isl in islands
    ]

    per_gen_stats: list[dict] = []

    def _record_gen(gen: int):
        # Global best across all islands
        best_fit = float("-inf")
        best_ind = None
        for isl, fits in zip(islands, island_fitnesses):
            idx = max(range(len(fits)), key=lambda i: fits[i])
            if fits[idx] > best_fit:
                best_fit = fits[idx]
                best_ind = isl[idx]
        all_fits = [f for fits in island_fitnesses for f in fits]
        avg_fit = sum(all_fits) / len(all_fits)
        per_type = per_type_ranking_accuracy(best_ind, traces)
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
            f"  Gen {gen:3d}/{N_GENERATIONS}  "
            f"best={best_fit:.4f}  avg={avg_fit:.4f}  "
            f"size={best_ind.size():3d}  [{type_str}]  islands=[{isl_str}]"
        )

    for gen in range(N_GENERATIONS):
        _record_gen(gen)

        for isl_idx in range(N_ISLANDS):
            islands[isl_idx], island_fitnesses[isl_idx] = _evolve_island(
                islands[isl_idx], island_fitnesses[isl_idx], traces, island_rngs[isl_idx]
            )

        # Migration: ring topology — island i sends its best to island (i+1) % N_ISLANDS.
        # All-to-all migration collapsed all islands to the same tree; ring topology limits
        # spread to one hop per event, giving other islands time to develop distinct lineages.
        if (gen + 1) % MIGRATION_INTERVAL == 0:
            migrants = []
            for isl_idx in range(N_ISLANDS):
                fits = island_fitnesses[isl_idx]
                best_idx = max(range(len(fits)), key=lambda i: fits[i])
                migrants.append((islands[isl_idx][best_idx].copy(), fits[best_idx]))

            for src_idx, (migrant, migrant_fit) in enumerate(migrants):
                dst_idx = (src_idx + 1) % N_ISLANDS
                fits = island_fitnesses[dst_idx]
                worst_idx = min(range(len(fits)), key=lambda i: fits[i])
                islands[dst_idx][worst_idx] = migrant.copy()
                island_fitnesses[dst_idx][worst_idx] = migrant_fit

    # Final generation stats
    _record_gen(N_GENERATIONS)

    # Flatten all islands for return
    population = [ind for isl in islands for ind in isl]
    fitnesses = [f for fits in island_fitnesses for f in fits]
    return population, fitnesses, per_gen_stats


# ─── Direct backtrack selection ──────────────────────────────────────────────


def direct_backtrack_selection(
    candidates: list[Node],
    candidate_fits: list[float],
    top_n: int = 3,
    n_graphs: int = 24,
    n_vertices: int = 30,
    base_seed: int = 8888,
) -> tuple[list[Node], list[float]]:
    """
    Re-rank candidate trees by actual ECLiPSe backtrack count on a small
    validation corpus (disjoint from training and held-out seeds).

    ER and planted-partition graphs are weighted 2× in the mean BT calculation
    to prioritise generalisation on the hard graph types.

    Returns (top_n trees, their surrogate fitnesses) sorted by weighted mean BT
    ascending (fewer backtracks = better).
    """
    val_graphs = gen_mixed_corpus(n_vertices, n_graphs, base_seed=base_seed)
    graph_types = [g["graph_type"] for g in val_graphs]
    print(
        f"  Direct BT eval on {n_graphs} validation graphs "
        f"({graph_types.count('er')} ER, "
        f"{graph_types.count('regular')} regular, "
        f"{graph_types.count('planted_partition')} planted_partition)..."
    )

    # Deduplicate candidates by tree repr so convergence doesn't produce identical top-3.
    seen_reprs: set[str] = set()
    unique_candidates: list[tuple[Node, float]] = []
    for tree, surr_fit in zip(candidates, candidate_fits):
        r = repr(tree)
        if r not in seen_reprs:
            seen_reprs.add(r)
            unique_candidates.append((tree, surr_fit))
    if len(unique_candidates) < len(candidates):
        print(f"  (deduplicated {len(candidates) - len(unique_candidates)} duplicate trees)")

    results: list[tuple[float, float, Node]] = []   # (weighted_mean_bt, surr_fit, tree)
    for rank, (tree, surr_fit) in enumerate(unique_candidates, 1):
        gp_path = str(DATA_DIR / f"solver_dbt_{rank}.ecl")
        generate_ecl_solver(tree, str(SOLVER_TEMPLATE), gp_path, rank)
        bts = [_run_solver(gp_path, i, g) for i, g in enumerate(val_graphs)]

        # Weighted mean — ER and planted_partition count double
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
            f"    Candidate {rank:2d}/{len(unique_candidates)}: "
            f"weighted mean BT = {mean_bt:.2f}  (surrogate={surr_fit:.4f})"
        )

    results.sort(key=lambda x: x[0])
    top = results[:top_n]
    return [t for _, _, t in top], [s for _, s, _ in top]


# ─── ECLiPSe held-out evaluation ─────────────────────────────────────────────


def _run_solver(solver_path: str, graph_id: int, graph: dict, timeout: int = 30) -> int:
    """
    Invoke ECLiPSe with the given solver on one graph.
    Returns n_backtracks, or -1 on timeout / parse failure.
    """
    with tempfile.NamedTemporaryFile(suffix=".ecl", mode="w", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        _write_graph_fact_file(graph_id, graph, tmp_path)
        proc = subprocess.run(
            [ECLIPSE_BIN, "-f", solver_path, "-f", tmp_path, "-e", "main"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        m = re.search(r"RESULT \d+ \w+ (\d+)", proc.stdout)
        return int(m.group(1)) if m else -1
    except subprocess.TimeoutExpired:
        return -1
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def evaluate_on_held_out(
    top_trees: list[Node],
    n_graphs: int = 12,
    n_vertices: int = 30,
    base_seed: int = 9999,
) -> dict[str, list[int]]:
    """
    Generate held-out graphs (disjoint from training seed range) as a balanced
    mix of ER, random-regular, and planted-partition graphs, run each solver
    variant, and return backtrack counts per method.
    -1 indicates timeout or solver failure.
    """
    held_out = gen_mixed_corpus(n_vertices, n_graphs, base_seed=base_seed)
    graph_types = [g["graph_type"] for g in held_out]
    print(f"  Evaluating on {n_graphs} held-out graphs (n={n_vertices}): "
          f"{graph_types.count('er')} ER, "
          f"{graph_types.count('regular')} regular, "
          f"{graph_types.count('planted_partition')} planted_partition")

    results: dict[str, list[int]] = {"graph_type": graph_types, "dsatur": [], "first_fail": []}
    for rank in range(1, len(top_trees) + 1):
        results[f"gp_{rank}"] = []

    # ── DSATUR (baseline) ──────────────────────────────────────────────────
    print("  Running DSATUR...")
    for i, g in enumerate(held_out):
        n = _run_solver(str(SOLVER_TEMPLATE), i, g)
        results["dsatur"].append(n)

    # ── first_fail ─────────────────────────────────────────────────────────
    ff_path = str(DATA_DIR / "solver_ff.ecl")
    generate_ff_solver(str(SOLVER_TEMPLATE), ff_path)
    print("  Running first_fail...")
    for i, g in enumerate(held_out):
        n = _run_solver(ff_path, i, g)
        results["first_fail"].append(n)

    # ── GP-evolved heuristics ──────────────────────────────────────────────
    for rank, tree in enumerate(top_trees, 1):
        gp_path = str(DATA_DIR / f"solver_gp_{rank}.ecl")
        generate_ecl_solver(tree, str(SOLVER_TEMPLATE), gp_path, rank)
        print(f"  Running GP individual #{rank}...")
        for i, g in enumerate(held_out):
            n = _run_solver(gp_path, i, g)
            results[f"gp_{rank}"].append(n)

    return results


def _print_comparison(results: dict[str, list[int]]):
    graph_types = results.get("graph_type", [])
    unique_types = sorted(set(graph_types)) if graph_types else []

    def _stats(vals):
        valid = [v for v in vals if v >= 0]
        timeouts = vals.count(-1)
        if not valid:
            return float("nan"), float("nan"), timeouts
        mean = sum(valid) / len(valid)
        s = sorted(valid)
        median = s[len(s) // 2]
        return mean, median, timeouts

    def _stats_for_type(vals, gtype):
        filtered = [v for v, t in zip(vals, graph_types) if t == gtype and v >= 0]
        if not filtered:
            return float("nan")
        return sum(filtered) / len(filtered)

    type_header = "".join(f"{t[:8]:>10}" for t in unique_types)
    print(f"\n{'Method':<15} {'Mean BT':>10} {'Median BT':>10} {'Timeouts':>10}{type_header}")
    print("─" * (50 + 10 * len(unique_types)))
    for method, vals in results.items():
        if method == "graph_type":
            continue
        mean, median, timeouts = _stats(vals)
        type_means = "".join(f"{_stats_for_type(vals, t):>10.1f}" for t in unique_types)
        print(f"{method:<15} {mean:>10.1f} {median:>10.0f} {timeouts:>10}{type_means}")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)

    print("Loading trace corpus...")
    traces = load_fitness_corpus()
    total_bps = sum(len(t.branch_points) for t in traces)
    print(f"  {len(traces)} graphs, {total_bps} branch points\n")

    print(f"Running GP  (pop={POP_SIZE}, gens={N_GENERATIONS}, tournament_k={TOURNAMENT_K})")
    print(f"  Operators: crossover={P_CROSSOVER:.0%}  subtree_mut={P_SUBTREE_MUT:.0%}  erc_mut=10%\n")

    population, fitnesses, stats = evolve(traces, seed=42)

    # Persist per-generation stats
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nPer-generation stats -> {STATS_PATH}")

    # Re-rank top-k by direct ECLiPSe backtrack count on a validation corpus
    ranked_idx = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True)
    top_k_trees = [population[i] for i in ranked_idx[:TOP_K_DIRECT]]
    top_k_fits  = [fitnesses[i]  for i in ranked_idx[:TOP_K_DIRECT]]

    print(f"\nRe-ranking top-{TOP_K_DIRECT} by direct ECLiPSe backtrack count...")
    top3, top3_fits = direct_backtrack_selection(top_k_trees, top_k_fits, top_n=3)

    print("\nTop-3 individuals (ranked by direct BT):")
    for rank, (tree, fit) in enumerate(zip(top3, top3_fits), 1):
        print(f"  #{rank}  surrogate_fitness={fit:.4f}  size={tree.size()}")
        print(f"       {tree!r}")

    print("\nRunning held-out evaluation...")
    comparison = evaluate_on_held_out(top3)

    with open(COMPARISON_PATH, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Comparison -> {COMPARISON_PATH}")

    _print_comparison(comparison)
