"""
fitness.py — Ranking accuracy fitness for GP individuals.

No ECLiPSe calls — pure Python arithmetic over the precomputed trace corpus.

Fitness definition
------------------
At each branch point the trace records the chosen vertex's features AND the
features of every other uncolored candidate at that exact moment.

Branch points are split by whether DSATUR's choice led to a backtrack within
the next K events (backtrack_within_k flag):

  Good decision (no backtrack): reward chosen_score > mean(candidate_scores)
  Bad  decision (backtrack):    reward mean(candidate_scores) >= chosen_score

Accuracy is computed separately on good and bad branch points, then averaged
equally:

  fitness = 0.5 * accuracy_good + 0.5 * accuracy_bad

This balanced formulation ensures that a constant expression (trivially
satisfies >= on every bad decision via equality) and DSATUR's own expression
(always scores chosen highest, earning 0 on bad decisions) both land at 0.50.
GP must score above 0.50 by correctly classifying BOTH types to improve.
"""
from __future__ import annotations

from trace_collector import GraphTrace, load_traces

DEFAULT_TRACES_PATH = "data/traces_n30.json"


# ─── Core fitness function ────────────────────────────────────────────────────


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def ranking_accuracy(tree, traces: list[GraphTrace]) -> float:
    """
    Compute ranking accuracy of tree over the trace corpus.

    At each branch point the chosen vertex's score is compared against the
    mean score of the actual unchosen candidates (recorded at the same
    timestep).  The direction of the desired inequality depends on whether
    DSATUR's choice at that branch point was productive:

      Good decision (backtrack_within_k=False):
          correct iff chosen_score > mean(candidate_scores)
      Bad  decision (backtrack_within_k=True):
          correct iff mean(candidate_scores) >= chosen_score

    Returns a value in [0, 1].  Baseline for degenerate expressions is 0.50.
    DSATUR's own expression also scores ~0.50 (perfect on good decisions,
    zero on bad).  GP must do better on both simultaneously to score above 0.50.
    """
    correct_good = total_good = 0
    correct_bad  = total_bad  = 0

    for trace in traces:
        for bp in trace.branch_points:
            if not bp.candidates:
                continue   # last vertex colored has no unchosen candidates
            chosen_score = tree.evaluate([bp.degree, bp.saturation, bp.domain_size])
            mean_cand = _mean([tree.evaluate(c) for c in bp.candidates])
            if bp.backtrack_within_k:
                total_bad += 1
                if mean_cand >= chosen_score:   # bad decision: a candidate should rank higher
                    correct_bad += 1
            else:
                total_good += 1
                if chosen_score > mean_cand:    # good decision: chosen was right
                    correct_good += 1

    acc_good = correct_good / total_good if total_good > 0 else 0.0
    acc_bad  = correct_bad  / total_bad  if total_bad  > 0 else 0.0
    return 0.5 * acc_good + 0.5 * acc_bad


# ─── Per-type and stratified fitness ─────────────────────────────────────────


def per_type_ranking_accuracy(tree, traces: list[GraphTrace]) -> dict[str, float]:
    """
    Compute ranking accuracy separately for each graph_type present in traces.
    Traces without a graph_type are grouped under "unknown".
    Returns a dict mapping graph_type -> accuracy in [0, 1].
    """
    from collections import defaultdict
    buckets: dict[str, tuple[int, int, int, int]] = defaultdict(lambda: (0, 0, 0, 0))

    for trace in traces:
        gtype = trace.graph_type or "unknown"
        cg, tg, cb, tb = buckets[gtype]
        for bp in trace.branch_points:
            if not bp.candidates:
                continue
            chosen_score = tree.evaluate([bp.degree, bp.saturation, bp.domain_size])
            mean_cand = _mean([tree.evaluate(c) for c in bp.candidates])
            if bp.backtrack_within_k:
                tb += 1
                if mean_cand >= chosen_score:
                    cb += 1
            else:
                tg += 1
                if chosen_score > mean_cand:
                    cg += 1
        buckets[gtype] = (cg, tg, cb, tb)

    result = {}
    for gtype, (cg, tg, cb, tb) in buckets.items():
        acc_good = cg / tg if tg > 0 else 0.0
        acc_bad  = cb / tb if tb > 0 else 0.0
        result[gtype] = 0.5 * acc_good + 0.5 * acc_bad
    return result


def stratified_ranking_accuracy(tree, traces: list[GraphTrace]) -> float:
    """
    Type-stratified fitness: compute ranking_accuracy per graph type, then
    compute a weighted average that up-weights harder types.

    Weights: er=0.40, planted_partition=0.40, regular=0.20.
    Any unknown type shares the remaining weight equally with other unknowns.
    Falls back to plain equal-weighted average when graph_type is not populated.
    """
    _TYPE_WEIGHTS = {
        "er": 0.40,
        "planted_partition": 0.40,
        "regular": 0.20,
    }

    per_type = per_type_ranking_accuracy(tree, traces)
    if not per_type:
        return 0.0

    known = {k: v for k, v in per_type.items() if k in _TYPE_WEIGHTS}
    unknown = {k: v for k, v in per_type.items() if k not in _TYPE_WEIGHTS}

    if not known:
        # All types unknown — fall back to equal weighting
        return sum(per_type.values()) / len(per_type)

    assigned_weight = sum(_TYPE_WEIGHTS[k] for k in known)
    remaining = 1.0 - assigned_weight
    unknown_weight_each = remaining / len(unknown) if unknown else 0.0

    total = sum(_TYPE_WEIGHTS[k] * v for k, v in known.items())
    total += sum(unknown_weight_each * v for v in unknown.values())
    return total


# ─── Corpus loader ────────────────────────────────────────────────────────────


def load_fitness_corpus(
    traces_path: str = DEFAULT_TRACES_PATH,
    corpus_path: str = "data/train_n30.json",
) -> list[GraphTrace]:
    """
    Load traces and backfill graph_type from the corpus file when missing
    (supports trace files collected before graph_type was added to GraphTrace).
    """
    import json
    from pathlib import Path

    traces = load_traces(traces_path)

    if any(t.graph_type is None for t in traces):
        cp = Path(corpus_path)
        if cp.exists():
            with open(cp) as f:
                corpus = json.load(f)
            for t in traces:
                if t.graph_type is None and t.graph_id < len(corpus):
                    t.graph_type = corpus[t.graph_id].get("graph_type")

    return traces


# ─── Smoke test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from gp_tree import Node, random_tree
    import random

    traces = load_fitness_corpus()
    total_bps = sum(len(t.branch_points) for t in traces)
    print(f"Corpus: {len(traces)} graphs, {total_bps} branch points")

    rng = random.Random(0)
    for i in range(5):
        tree = random_tree(rng=rng)
        fit = ranking_accuracy(tree, traces)
        print(f"  random tree {i}: fitness={fit:.4f}  repr={tree!r}")
