"""
run_branch_divergence_analysis.py — Compare adaptive_c5.0 decisions to DSATUR.

For each DSATUR branch point on the requested holdout sets, reconstruct the full
candidate set from the trace and ask what adaptive_c5.0 would select at that
same solver state. Reports:
  1. fraction of branch points where adaptive_c5.0 diverges from DSATUR
  2. whether divergence is concentrated at sat-tied branch points
  3. how often adaptive_c5.0 overrides the max-saturation choice entirely

Usage:
    python3 run_branch_divergence_analysis.py
    python3 run_branch_divergence_analysis.py --n-vertices 30 50 100 --holdout-seed 9999
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from evaluate import _get_or_create_holdout
from src.config import Config
from src.solver import collect_traces, save_traces


def _adaptive_alpha(deg_range: float, c: float) -> float:
    return c / deg_range if deg_range and deg_range > 0 else c


def _state_candidates(bp):
    rows = [{
        "vid": bp.vertex,
        "deg": float(bp.degree),
        "sat": float(bp.saturation),
        "dom": float(bp.domain_size),
    }]
    for vid, feats in zip(bp.candidate_vids, bp.candidates):
        rows.append({
            "vid": int(vid),
            "deg": float(feats[0]),
            "sat": float(feats[1]),
            "dom": float(feats[2]),
        })
    return rows


def _adaptive_choice(candidates: list[dict], deg_range: float, c: float) -> int:
    alpha = _adaptive_alpha(deg_range, c)
    best = max(candidates, key=lambda row: (row["sat"] + alpha * row["deg"], row["vid"]))
    return int(best["vid"])


def _dsatur_choice(candidates: list[dict]) -> int:
    best = max(candidates, key=lambda row: (row["sat"] * 1000.0 + row["deg"], row["vid"]))
    return int(best["vid"])


def _sat_tied(candidates: list[dict]) -> bool:
    max_sat = max(row["sat"] for row in candidates)
    return sum(1 for row in candidates if row["sat"] == max_sat) > 1


def _adaptive_overrides_sat(candidates: list[dict], adaptive_vid: int) -> bool:
    max_sat = max(row["sat"] for row in candidates)
    chosen_sat = next(row["sat"] for row in candidates if row["vid"] == adaptive_vid)
    return chosen_sat < max_sat


def _pct(numer: int, denom: int) -> float:
    return 100.0 * numer / denom if denom else float("nan")


def run_one(n_vertices: int, holdout_seed: int, config_path: str, c: float, timeout: int):
    cfg = Config.load(config_path)
    cfg.evaluation.holdout_seed = holdout_seed

    holdout_path = Path(cfg.paths.holdout_dir) / f"n{n_vertices}_seed{holdout_seed}.json"
    holdout = _get_or_create_holdout(holdout_path, cfg, n_vertices)

    print(f"\n=== branch divergence (n={n_vertices}, holdout_seed={holdout_seed}, c={c:.1f}) ===")
    traces = collect_traces(
        holdout,
        eclipse_bin=cfg.paths.eclipse_bin,
        solver_ecl=cfg.paths.solver_template,
        timeout_sec=timeout,
    )
    # collect_traces does not compute deg_range; backfill from holdout graphs.
    for trace, graph in zip(traces, holdout):
        degrees = [len(nbrs) for nbrs in graph["adj"].values()]
        trace.deg_range = float(max(degrees) - min(degrees)) if degrees else 0.0

    scratch_dir = Path(cfg.paths.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    traces_path = scratch_dir / f"dsatur_holdout_traces_n{n_vertices}_seed{holdout_seed}.json"
    save_traces(traces, str(traces_path))

    total = 0
    diverged = 0
    sat_tied_total = 0
    sat_tied_diverged = 0
    non_tied_total = 0
    non_tied_diverged = 0
    adaptive_sat_override = 0
    per_graph = []

    for trace in traces:
        graph_total = 0
        graph_diverged = 0
        for bp in trace.branch_points:
            candidates = _state_candidates(bp)
            dsatur_vid = _dsatur_choice(candidates)
            adaptive_vid = _adaptive_choice(candidates, trace.deg_range or 0.0, c)
            sat_tied = _sat_tied(candidates)
            overrides_sat = _adaptive_overrides_sat(candidates, adaptive_vid)

            total += 1
            graph_total += 1
            if dsatur_vid != bp.vertex:
                raise RuntimeError(
                    f"Reconstructed DSATUR choice mismatch on graph {trace.graph_id}: "
                    f"trace={bp.vertex}, recomputed={dsatur_vid}"
                )
            if adaptive_vid != dsatur_vid:
                diverged += 1
                graph_diverged += 1
            if sat_tied:
                sat_tied_total += 1
                if adaptive_vid != dsatur_vid:
                    sat_tied_diverged += 1
            else:
                non_tied_total += 1
                if adaptive_vid != dsatur_vid:
                    non_tied_diverged += 1
            if overrides_sat:
                adaptive_sat_override += 1

        per_graph.append({
            "graph_id": trace.graph_id,
            "graph_type": trace.graph_type,
            "n_branch_points": graph_total,
            "n_diverged": graph_diverged,
            "divergence_pct": _pct(graph_diverged, graph_total),
        })

    result = {
        "experiment": "branch_divergence",
        "n_vertices": n_vertices,
        "holdout_seed": holdout_seed,
        "holdout_path": str(holdout_path),
        "trace_path": str(traces_path),
        "adaptive_c": c,
        "summary": {
            "total_branch_points": total,
            "diverged_branch_points": diverged,
            "divergence_pct": _pct(diverged, total),
            "sat_tied_branch_points": sat_tied_total,
            "sat_tied_diverged": sat_tied_diverged,
            "sat_tied_divergence_pct": _pct(sat_tied_diverged, sat_tied_total),
            "non_tied_branch_points": non_tied_total,
            "non_tied_diverged": non_tied_diverged,
            "non_tied_divergence_pct": _pct(non_tied_diverged, non_tied_total),
            "adaptive_overrides_max_sat": adaptive_sat_override,
            "adaptive_overrides_max_sat_pct": _pct(adaptive_sat_override, total),
        },
        "per_graph": per_graph,
    }

    out_path = scratch_dir / f"branch_divergence_n{n_vertices}_seed{holdout_seed}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    s = result["summary"]
    print(
        f"diverged={s['diverged_branch_points']}/{s['total_branch_points']} "
        f"({s['divergence_pct']:.1f}%)"
    )
    print(
        f"sat-tied divergence={s['sat_tied_diverged']}/{s['sat_tied_branch_points']} "
        f"({s['sat_tied_divergence_pct']:.1f}%)"
    )
    print(
        f"non-tied divergence={s['non_tied_diverged']}/{s['non_tied_branch_points']} "
        f"({s['non_tied_divergence_pct']:.1f}%)"
    )
    print(
        f"adaptive overrides max-sat at {s['adaptive_overrides_max_sat']}/"
        f"{s['total_branch_points']} branch points "
        f"({s['adaptive_overrides_max_sat_pct']:.1f}%)"
    )
    print(f"saved -> {out_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Analyze adaptive_c5.0 vs DSATUR branching divergence")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-vertices", type=int, nargs="+", default=[30, 50, 100])
    parser.add_argument("--holdout-seed", type=int, default=9999)
    parser.add_argument("--adaptive-c", type=float, default=5.0)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    all_results = []
    for n_vertices in args.n_vertices:
        all_results.append(
            run_one(
                n_vertices=n_vertices,
                holdout_seed=args.holdout_seed,
                config_path=args.config,
                c=args.adaptive_c,
                timeout=args.timeout,
            )
        )

    summary_path = Path(Config.load(args.config).paths.scratch_dir) / (
        f"branch_divergence_summary_seed{args.holdout_seed}.json"
    )
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nsummary -> {summary_path}")


if __name__ == "__main__":
    main()
