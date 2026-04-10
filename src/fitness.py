"""
src/fitness.py — Ranking accuracy fitness for GP individuals.

No ECLiPSe calls — pure Python arithmetic over the precomputed trace corpus.

Fitness definition
------------------
At each branch point the trace records the chosen vertex's features AND the
features of every other uncolored candidate at that exact moment.

Branch points are split by whether DSATUR's choice led to a backtrack within
the next K events (backtrack_within_k flag):

  Good decision (no backtrack): for each candidate c, reward chosen_score > c_score.
  Bad  decision (backtrack):    for each candidate c, reward c_score >= chosen_score.

This fully pairwise formulation provides N_candidates × the signal density of
the old mean-comparison approach, and avoids mean-outlier distortion (a tree
that ranks chosen 1st of 8 now scores better than one that ranks chosen 2nd).

Branch points are weighted by the number of backtracks their parent graph
incurred — harder graphs contribute proportionally more to the fitness signal.
Graphs with 0 backtracks receive weight 1 (floor).

Accuracy is computed separately on good and bad branch points, then averaged
equally:

  fitness = 0.5 * acc_good + 0.5 * acc_bad

Baseline for degenerate expressions (all scores equal) and for random trees is
≈ 0.50.  DSATUR's own expression (always scores chosen highest) also lands at
≈ 0.50 (near-perfect on good decisions, near-zero on bad).  GP must score
above 0.50 by correctly ranking BOTH directions to improve.
"""
from __future__ import annotations

from src.solver import GraphTrace

_DEFAULT_TYPE_WEIGHTS = {
    "er": 0.40,
    "planted_partition": 0.40,
    "regular": 0.20,
}


# ─── Core accumulation helper ─────────────────────────────────────────────────


def _accumulate_branch_point(
    tree, bp, weight: float,
    cg: float, tg: float, cb: float, tb: float,
) -> tuple[float, float, float, float]:
    """
    Accumulate pairwise ranking scores for a single branch point.

    Good decision: for each candidate c, tg += weight; cg += weight if chosen > c.
    Bad  decision: for each candidate c, tb += weight; cb += weight if c >= chosen.

    Returns updated (cg, tg, cb, tb).
    """
    if not bp.candidates:
        return cg, tg, cb, tb
    chosen_score = tree.evaluate([bp.degree, bp.saturation, bp.domain_size])
    cand_scores = [tree.evaluate(c) for c in bp.candidates]
    if bp.backtrack_within_k:
        for cs in cand_scores:
            tb += weight
            if cs >= chosen_score:
                cb += weight
    else:
        for cs in cand_scores:
            tg += weight
            if chosen_score > cs:
                cg += weight
    return cg, tg, cb, tb


# ─── Core fitness function ────────────────────────────────────────────────────


def ranking_accuracy(tree, traces: list[GraphTrace]) -> float:
    """
    Compute ranking accuracy of tree over the trace corpus.

    Uses pairwise comparison (chosen vs each candidate individually) and
    backtrack-weighted branch points (weight = max(1, n_backtracks)).
    Returns a value in [0, 1].  Baseline for degenerate and random expressions
    is ≈ 0.50.
    """
    cg = tg = cb = tb = 0.0
    for trace in traces:
        weight = max(1.0, float(trace.n_backtracks))
        for bp in trace.branch_points:
            cg, tg, cb, tb = _accumulate_branch_point(tree, bp, weight, cg, tg, cb, tb)
    acc_good = cg / tg if tg > 0 else 0.0
    acc_bad  = cb / tb if tb > 0 else 0.0
    return 0.5 * acc_good + 0.5 * acc_bad


# ─── Per-type and stratified fitness ─────────────────────────────────────────


def per_type_ranking_accuracy(tree, traces: list[GraphTrace]) -> dict[str, float]:
    """
    Compute ranking accuracy separately for each graph_type present in traces.
    Traces without a graph_type are grouped under "unknown".
    Returns a dict mapping graph_type -> accuracy in [0, 1].
    """
    from collections import defaultdict
    buckets: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])

    for trace in traces:
        gtype = trace.graph_type or "unknown"
        weight = max(1.0, float(trace.n_backtracks))
        b = buckets[gtype]
        for bp in trace.branch_points:
            b[0], b[1], b[2], b[3] = _accumulate_branch_point(
                tree, bp, weight, b[0], b[1], b[2], b[3]
            )

    result = {}
    for gtype, (cg, tg, cb, tb) in buckets.items():
        acc_good = cg / tg if tg > 0 else 0.0
        acc_bad  = cb / tb if tb > 0 else 0.0
        result[gtype] = 0.5 * acc_good + 0.5 * acc_bad
    return result


def stratified_ranking_accuracy(
    tree,
    traces: list[GraphTrace],
    type_weights: dict[str, float] = None,
) -> float:
    """
    Type-stratified fitness: compute ranking_accuracy per graph type, then
    compute a weighted average that up-weights harder types.

    Default weights: er=0.40, planted_partition=0.40, regular=0.20.
    Falls back to plain equal-weighted average when graph_type is not populated.
    """
    if type_weights is None:
        type_weights = _DEFAULT_TYPE_WEIGHTS

    per_type = per_type_ranking_accuracy(tree, traces)
    if not per_type:
        return 0.0

    known = {k: v for k, v in per_type.items() if k in type_weights}
    unknown = {k: v for k, v in per_type.items() if k not in type_weights}

    if not known:
        return sum(per_type.values()) / len(per_type)

    assigned_weight = sum(type_weights[k] for k in known)
    remaining = 1.0 - assigned_weight
    unknown_weight_each = remaining / len(unknown) if unknown else 0.0

    total = sum(type_weights[k] * v for k, v in known.items())
    total += sum(unknown_weight_each * v for v in unknown.values())
    return total
