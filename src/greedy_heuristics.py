"""
src/greedy_heuristics.py — Standalone greedy / metaheuristic graph coloring algorithms.

Three algorithms, each taking a graph dict (with "adj" and "n_vertices") and
returning a color assignment or None if it cannot 3-color within the limit.

  rlf_coloring(graph)    — Recursive Largest First (Leighton 1979)
  dblac_coloring(graph)  — Degree-Based Logical Adjacency Checking (2025)
  eo_coloring(graph)     — Extremal Optimization (Boettcher & Percus 2001)

All return 0-indexed: vertex 0..n-1 → color 0..max_colors-1, or None on failure.

Helper functions for static CP orderings:
  rlf_vertex_order(graph)    — 1-indexed vertex order derived from RLF assignment
  dblac_vertex_order(graph)  — 1-indexed vertex order (degree-descending static sort)
"""
from __future__ import annotations

import random


def _build_adj(graph: dict) -> dict[int, set[int]]:
    """Build {int vertex: set of int neighbors} from graph dict (handles JSON str keys)."""
    return {int(v): set(int(u) for u in nbrs) for v, nbrs in graph["adj"].items()}


# ─── RLF ─────────────────────────────────────────────────────────────────────


def rlf_coloring(graph: dict, max_colors: int = 3) -> dict[int, int] | None:
    """
    Recursive Largest First heuristic.
    Returns {vertex: color} (0-indexed, colors 0..max_colors-1) or None if
    more than max_colors are needed.
    """
    adjacency = _build_adj(graph)
    n = graph["n_vertices"]
    colored: dict[int, int] = {}
    remaining = set(range(n))
    color = -1

    while remaining:
        color += 1
        if color >= max_colors:
            return None

        # Step 1: vertex with max degree in remaining subgraph
        max_deg = -1
        first_v = None
        for v in remaining:
            deg = sum(1 for u in adjacency[v] if u in remaining)
            if deg > max_deg:
                max_deg = deg
                first_v = v
                if deg == len(remaining) - 1:
                    break

        # Build independent set C; U = candidates not adjacent to any in C
        C = [first_v]
        U = remaining - {first_v} - adjacency[first_v]

        # Step 2: grow C from U
        while U:
            best_v = None
            best_score = -1
            for v in U:
                # Score = neighbors in remaining \ U (vertices that would be excluded)
                score = sum(1 for u in adjacency[v] if u in remaining and u not in U)
                if score > best_score:
                    best_score = score
                    best_v = v
            C.append(best_v)
            U -= {best_v} | (adjacency[best_v] & U)

        # Step 3: assign color and remove from remaining
        for v in C:
            colored[v] = color
            remaining.remove(v)

    return colored


def rlf_vertex_order(graph: dict) -> list[int]:
    """
    Return the 1-indexed vertex ordering implied by RLF's assignment sequence.
    If RLF fails (returns None), fall back to degree-descending order.
    """
    adjacency = _build_adj(graph)
    n = graph["n_vertices"]
    order: list[int] = []
    remaining = set(range(n))
    max_colors = 3

    color = -1
    while remaining and color < max_colors - 1:
        color += 1
        max_deg = -1
        first_v = None
        for v in remaining:
            deg = sum(1 for u in adjacency[v] if u in remaining)
            if deg > max_deg:
                max_deg = deg
                first_v = v
                if deg == len(remaining) - 1:
                    break

        C = [first_v]
        U = remaining - {first_v} - adjacency[first_v]
        while U:
            best_v = None
            best_score = -1
            for v in U:
                score = sum(1 for u in adjacency[v] if u in remaining and u not in U)
                if score > best_score:
                    best_score = score
                    best_v = v
            C.append(best_v)
            U -= {best_v} | (adjacency[best_v] & U)

        for v in C:
            order.append(v)
            remaining.remove(v)

    # Append any remaining vertices (fallback if RLF exceeded max_colors)
    order.extend(remaining)
    return [v + 1 for v in order]   # convert to 1-indexed for ECLiPSe


# ─── DBLAC ───────────────────────────────────────────────────────────────────


def dblac_coloring(graph: dict, max_colors: int = 3) -> list[int] | None:
    """
    Degree-Based Logical Adjacency Checking heuristic (2025).
    Returns list of colors indexed by vertex (0-indexed) or None on failure.
    """
    adjacency = _build_adj(graph)
    n = graph["n_vertices"]
    order = sorted(range(n), key=lambda v: len(adjacency[v]), reverse=True)
    colors = [-1] * n

    for v in order:
        neighbor_colors = {colors[u] for u in adjacency[v] if colors[u] != -1}

        if not neighbor_colors:
            colors[v] = 0
            continue

        # Logical AND shortcut when exactly 2 neighbor colors are present
        if len(neighbor_colors) == 2:
            c1, c2 = list(neighbor_colors)
            and_color = c1 & c2
            if and_color < max_colors and and_color not in neighbor_colors:
                colors[v] = and_color
                continue

        # Smallest available color
        for c in range(max_colors):
            if c not in neighbor_colors:
                colors[v] = c
                break
        else:
            return None

    return colors


def dblac_vertex_order(graph: dict) -> list[int]:
    """
    Return the 1-indexed static vertex ordering used by DBLAC (degree-descending).
    """
    adjacency = _build_adj(graph)
    n = graph["n_vertices"]
    order = sorted(range(n), key=lambda v: len(adjacency[v]), reverse=True)
    return [v + 1 for v in order]   # 1-indexed for ECLiPSe


# ─── EO ──────────────────────────────────────────────────────────────────────


def eo_coloring(
    graph: dict,
    max_iterations: int = 10_000,
    tau: float = 1.3,
    seed: int | None = None,
) -> tuple[list[int] | None, int]:
    """
    Extremal Optimization for 3-coloring (Boettcher & Percus 2001).
    Returns (color_list, iterations_used).
    color_list is None if no valid 3-coloring found within max_iterations.
    Colors are 0-indexed.
    """
    rng = random.Random(seed)
    adjacency = _build_adj(graph)
    n = graph["n_vertices"]
    colors = [rng.randint(0, 2) for _ in range(n)]

    # Power-law rank probabilities (rank 0 = worst)
    probs = [(i + 1) ** (-tau) for i in range(n)]
    total = sum(probs)
    probs = [p / total for p in probs]

    for iteration in range(1, max_iterations + 1):
        vertex_conflicts = []
        for v in range(n):
            c = sum(1 for u in adjacency[v] if colors[u] == colors[v])
            vertex_conflicts.append((c, v))

        if sum(c for c, _ in vertex_conflicts) == 0:
            return colors, iteration - 1

        vertex_conflicts.sort(key=lambda x: x[0], reverse=True)

        # Rank-based probabilistic selection
        r = rng.random()
        cumsum = 0.0
        selected_idx = 0
        for i, p in enumerate(probs):
            cumsum += p
            if r < cumsum:
                selected_idx = i
                break
        v = vertex_conflicts[selected_idx][1]

        # Reassign to color that minimises conflicts
        current_color = colors[v]
        current_conflicts = vertex_conflicts[selected_idx][0]
        best_color = None
        best_count = float("inf")
        for c in range(3):
            if c == current_color:
                continue
            cnt = sum(1 for u in adjacency[v] if colors[u] == c)
            if cnt < best_count:
                best_count = cnt
                best_color = c

        # If no improvement, pick randomly to escape local minimum
        if best_color is None or best_count >= current_conflicts:
            best_color = rng.choice([c for c in range(3) if c != current_color])

        colors[v] = best_color

    return None, max_iterations
