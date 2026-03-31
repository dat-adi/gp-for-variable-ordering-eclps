"""
gp_engine.py — GP main loop: population initialisation, tournament selection,
               generational loop, ECLiPSe serialisation, held-out evaluation.

After GP terminates the top-3 individuals are serialised as ECLiPSe predicates,
run on held-out graphs, and compared against DSATUR and first_fail.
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

ECLIPSE_BIN = "/home/datadi/Code/coursework/declarative_programming/eclipse/bin/x86_64_linux/eclipse"
SOLVER_TEMPLATE = Path(__file__).parent / "solver_trace.ecl"
DATA_DIR = Path(__file__).parent / "data"

STATS_PATH = DATA_DIR / "gp_stats.json"
COMPARISON_PATH = DATA_DIR / "holdout_comparison.json"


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


def evolve(
    traces,
    seed: int = 0,
) -> tuple[list[Node], list[float], list[dict]]:
    """
    Run GP for N_GENERATIONS generations.

    Returns (final_population, final_fitnesses, per_gen_stats).
    per_gen_stats is a list with one entry per generation (0..N_GENERATIONS),
    recorded at the START of each generation so progress is visible from gen 0.
    """
    rng = random.Random(seed)

    print("  Initialising population via ramped half-and-half...")
    population = ramped_half_and_half(POP_SIZE, MAX_DEPTH, rng)
    fitnesses = [stratified_ranking_accuracy(ind, traces) for ind in population]

    per_gen_stats: list[dict] = []

    def _record_gen(gen: int):
        best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
        best_fit = fitnesses[best_idx]
        avg_fit = sum(fitnesses) / len(fitnesses)
        per_type = per_type_ranking_accuracy(population[best_idx], traces)
        per_gen_stats.append({
            "generation": gen,
            "best_fitness": best_fit,
            "avg_fitness": avg_fit,
            "best_tree_repr": repr(population[best_idx]),
            "best_tree_size": population[best_idx].size(),
            "per_type_fitness": per_type,
        })
        type_str = "  ".join(f"{k}={v:.3f}" for k, v in sorted(per_type.items()))
        print(
            f"  Gen {gen:3d}/{N_GENERATIONS}  "
            f"best={best_fit:.4f}  avg={avg_fit:.4f}  "
            f"size={population[best_idx].size():3d}  [{type_str}]"
        )
        return best_idx

    for gen in range(N_GENERATIONS):
        _record_gen(gen)

        best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
        new_population: list[Node] = [population[best_idx].copy()]   # elitism

        while len(new_population) < POP_SIZE:
            r = rng.random()
            if r < P_CROSSOVER:
                p1 = tournament_select(population, fitnesses, TOURNAMENT_K, rng)
                p2 = tournament_select(population, fitnesses, TOURNAMENT_K, rng)
                c1, c2 = subtree_crossover(p1, p2, rng)
                new_population.append(c1)
                if len(new_population) < POP_SIZE:
                    new_population.append(c2)
            elif r < P_CROSSOVER + P_SUBTREE_MUT:
                parent = tournament_select(population, fitnesses, TOURNAMENT_K, rng)
                new_population.append(subtree_mutation(parent, MAX_DEPTH, rng))
            else:
                parent = tournament_select(population, fitnesses, TOURNAMENT_K, rng)
                new_population.append(erc_mutation(parent, rng))

        population = new_population
        fitnesses = [stratified_ranking_accuracy(ind, traces) for ind in population]

    # Final generation stats (gen == N_GENERATIONS)
    _record_gen(N_GENERATIONS)

    return population, fitnesses, per_gen_stats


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

    # Top-3
    ranked_idx = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True)
    top3 = [population[i] for i in ranked_idx[:3]]
    top3_fits = [fitnesses[i] for i in ranked_idx[:3]]

    print("\nTop-3 individuals:")
    for rank, (tree, fit) in enumerate(zip(top3, top3_fits), 1):
        print(f"  #{rank}  fitness={fit:.4f}  size={tree.size()}")
        print(f"       {tree!r}")

    print("\nRunning held-out evaluation...")
    comparison = evaluate_on_held_out(top3)

    with open(COMPARISON_PATH, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Comparison -> {COMPARISON_PATH}")

    _print_comparison(comparison)
