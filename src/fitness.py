"""
src/fitness.py — Subtree-backtrack ranking fitness for GP individuals.

No ECLiPSe calls — pure Python arithmetic over the precomputed trace corpus.

Fitness definition
------------------
The core signal is the actual subtree backtrack count (subtree_bt) for the
vertex chosen at each branch point.  This is more precise than the old binary
backtrack_within_k flag, which only indicated whether *any* backtrack occurred
in the next K events.

Two kinds of pairwise comparisons are accumulated per branch point:

  1. DSATUR-internal (always available):
       If subtree_bt == 0 (chosen was perfect):
           for each unchosen candidate c, reward chosen_score > c_score
           weight = 1
       If subtree_bt > 0 (chosen was suboptimal):
           for each unchosen candidate c, reward c_score >= chosen_score
           weight = subtree_bt   (harder decisions contribute more)

  2. Cross-heuristic (when available, from multi-heuristic collection):
       The DSATUR trace is annotated with the choice made by first-fail at the
       SAME solver state (same uncolored vertex set).  When the two heuristics
       disagree, we have two (vertex, subtree_bt) measurements for the same state.
       The vertex with *lower* subtree_bt should be ranked higher by the GP tree.
       weight = max(1, |bt_dsatur_chosen - bt_ff_chosen|)

Combined fitness = (correct_pairwise_weight) / (total_pairwise_weight) ∈ [0, 1].

Baseline for degenerate expressions (all scores equal) is 0.0 (constant-expression
guard: zero-variance branch points contribute weight but no correct credit).
Perfect ranking of all choices would score 1.0; inverse of perfect is 0.0.

Stratification
--------------
Three stratification functions are provided:
  ranking_correlation_fitness   — flat over all traces
  per_type_ranking_correlation  — dict: graph_type -> fitness
  stratified_ranking_correlation — weighted average by graph type

Default type weights: er=0.40, planted_partition=0.40, regular=0.20.
"""
from __future__ import annotations

from src.solver import GraphTrace

_DEFAULT_TYPE_WEIGHTS = {
    "er": 0.40,
    "planted_partition": 0.40,
    "regular": 0.20,
}


# ─── Graph-level constant helpers ────────────────────────────────────────────


def _graph_constants(trace) -> list[float]:
    """
    Return the graph-level constant feature values for a trace.

    These are appended to each per-vertex feature vector so that GP terminals
    deg_range and deg_std can access them at indices 3 and 4.  Falls back to
    0.0 when the trace predates these fields (old serialized trace files).
    """
    return [
        trace.deg_range if trace.deg_range is not None else 0.0,
        trace.deg_std if trace.deg_std is not None else 0.0,
    ]


# ─── Pairwise ranking helpers ─────────────────────────────────────────────────


def _accumulate_branch_point(
    tree,
    bp,
    graph_weight: float,
    correct: float,
    total: float,
    graph_constants: list = None,
) -> tuple[float, float]:
    """
    Accumulate weighted pairwise ranking scores for a single branch point.

    Returns updated (correct, total).

    DSATUR-internal comparisons (chosen vs each unchosen candidate):
      - subtree_bt == 0 → prefer chosen;  pair weight = graph_weight
      - subtree_bt >  0 → prefer any candidate;  pair weight = graph_weight * subtree_bt

    Cross-heuristic comparisons (when bp.cross_heuristic_outcomes is non-empty):
      For each alternative (vid, feats, alt_subtree_bt):
        - prefer the vertex with lower subtree_bt;
          pair weight = graph_weight * max(1, |subtree_bt - alt_subtree_bt|)

    Constant-expression guard:
      If all GP scores at a branch point (chosen + all candidates / alternatives)
      differ by less than 1e-6, the tree cannot discriminate any vertex.  In that
      case we add the full weight contribution but zero correct — awarding 0%
      accuracy for that branch point regardless of decision type.  This prevents
      constant trees from collecting spurious 100% credit on high-weight
      bad-decision branch points.
    """
    gc = graph_constants or []
    chosen_score = tree.evaluate([bp.degree, bp.saturation, bp.domain_size] + gc)

    # ── DSATUR-internal comparisons ───────────────────────────────────────────
    if bp.candidates:
        cand_scores = [tree.evaluate(c + gc) for c in bp.candidates]
        all_scores = [chosen_score] + cand_scores
        constant = (max(all_scores) - min(all_scores)) < 1e-6

        if bp.subtree_bt == 0:
            # Perfect choice: chosen should rank above all unchosen candidates
            pair_weight = graph_weight
            for cs in cand_scores:
                total += pair_weight
                if not constant and chosen_score > cs:
                    correct += pair_weight
        else:
            # Suboptimal choice: each unchosen candidate should rank above chosen
            pair_weight = graph_weight * bp.subtree_bt
            for cs in cand_scores:
                total += pair_weight
                if not constant and cs >= chosen_score:
                    correct += pair_weight

    # ── Cross-heuristic comparisons ───────────────────────────────────────────
    for alt_entry in bp.cross_heuristic_outcomes:
        # alt_entry = [vid, deg, sat, dom, subtree_bt]
        alt_feats = alt_entry[1:4] + gc
        alt_subtree_bt = alt_entry[4]
        alt_score = tree.evaluate(alt_feats)

        constant_xh = abs(chosen_score - alt_score) < 1e-6
        bt_diff = bp.subtree_bt - alt_subtree_bt
        pair_weight = graph_weight * max(1, abs(bt_diff))

        total += pair_weight
        if not constant_xh:
            if bt_diff > 0:
                # Alternative had fewer BTs → alternative should score higher
                if alt_score >= chosen_score:
                    correct += pair_weight
            elif bt_diff < 0:
                # Chosen had fewer BTs → chosen should score higher
                if chosen_score >= alt_score:
                    correct += pair_weight
            else:
                # Equal BTs → both answers equally good; award half credit
                correct += pair_weight * 0.5
        # constant_xh → no credit: non-discriminative expression gets 0

    return correct, total


# ─── Core fitness function ────────────────────────────────────────────────────


def ranking_correlation_fitness(tree, traces: list[GraphTrace]) -> float:
    """
    Compute weighted pairwise ranking accuracy using subtree backtrack counts.

    Branch points are weighted by max(1, n_backtracks_of_graph) so that graphs
    where the search struggles more contribute proportionally more signal.

    Returns a value in [0, 1].  Baseline for degenerate/random expressions ≈ 0.50.
    """
    correct = total = 0.0
    for trace in traces:
        weight = max(1.0, float(trace.n_backtracks))
        gc = _graph_constants(trace)
        for bp in trace.branch_points:
            correct, total = _accumulate_branch_point(tree, bp, weight, correct, total, gc)
    return correct / total if total > 0 else 0.0


# ─── Per-type and stratified fitness ─────────────────────────────────────────


def per_type_ranking_correlation(tree, traces: list[GraphTrace]) -> dict[str, float]:
    """
    Compute ranking_correlation_fitness separately for each graph_type in traces.
    Traces without a graph_type are grouped under "unknown".
    Returns a dict mapping graph_type -> accuracy in [0, 1].
    """
    from collections import defaultdict
    buckets: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

    for trace in traces:
        gtype = trace.graph_type or "unknown"
        weight = max(1.0, float(trace.n_backtracks))
        gc = _graph_constants(trace)
        b = buckets[gtype]
        for bp in trace.branch_points:
            b[0], b[1] = _accumulate_branch_point(tree, bp, weight, b[0], b[1], gc)

    return {
        gtype: (b[0] / b[1] if b[1] > 0 else 0.0)
        for gtype, b in buckets.items()
    }


def stratified_ranking_correlation(
    tree,
    traces: list[GraphTrace],
    type_weights: dict[str, float] = None,
) -> float:
    """
    Type-stratified fitness: compute ranking_correlation_fitness per graph type,
    then compute a weighted average that up-weights harder types.

    Default weights: er=0.40, planted_partition=0.40, regular=0.20.
    Falls back to plain equal-weighted average when graph_type is not populated.
    """
    if type_weights is None:
        type_weights = _DEFAULT_TYPE_WEIGHTS

    per_type = per_type_ranking_correlation(tree, traces)
    if not per_type:
        return 0.0

    known   = {k: v for k, v in per_type.items() if k in type_weights}
    unknown = {k: v for k, v in per_type.items() if k not in type_weights}

    if not known:
        return sum(per_type.values()) / len(per_type)

    assigned_weight = sum(type_weights[k] for k in known)
    remaining = 1.0 - assigned_weight
    unknown_weight_each = remaining / len(unknown) if unknown else 0.0

    base = sum(type_weights[k] * v for k, v in known.items())
    base += sum(unknown_weight_each * v for v in unknown.values())

    # Small size penalty applied after stratification so it does not distort
    # per-type averages.  Breaks ties in favour of smaller trees.
    return base - 1e-5 * tree.size()
