"""
src/solver.py — All ECLiPSe interaction: trace collection, tree execution,
                baseline evaluation, and trace serialization.

This module is the I/O boundary between the pure GP components and the
ECLiPSe constraint solver.  Every subprocess call lives here.

Key functions
-------------
collect_multi_heuristic_traces(corpus, eclipse_bin, solver_ecl, scratch_dir)
    Run DSATUR and first-fail on each graph, compute subtree backtrack counts,
    match states across heuristics, and return annotated GraphTrace objects.

run_tree(tree, graphs, eclipse_bin, template, scratch_dir, tag) -> list[int]
    Run a GP tree as a heuristic on each graph; return BT counts.

run_dsatur(graphs, eclipse_bin, template) -> list[int]
    Run the unmodified DSATUR solver; return BT counts.

run_first_fail(graphs, eclipse_bin, template, scratch_dir) -> list[int]
    Run first_fail heuristic; return BT counts.

load_traces / save_traces — JSON persistence for GraphTrace objects.

Trace format (v2)
-----------------
TRACE lines now include:
  - Vertex IDs for each unchosen candidate: v(Vid, Deg, Sat, Dom)
  - The cumulative backtrack count at the moment this branch was created

Python computes subtree_bt(i) = bt_at_entry(next branch at depth <= depth_i)
minus bt_at_entry(i).  For the deepest/last branches, the RESULT count is used.

Cross-heuristic state matching
-------------------------------
After collecting DSATUR and first-fail traces, branch points at the same solver
state (same graph + same uncolored vertex set) but with different chosen vertices
are linked.  The DSATUR branch point gains a cross_heuristic_outcomes list of
[vid, deg, sat, dom, subtree_bt] entries from the first-fail run, providing
comparative ranking data for the fitness function.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from src.graph_gen import graph_to_eclipse_terms
from src.gp_tree import (Node, generate_ecl_solver, generate_ff_solver, generate_ff_trace_solver,
                         generate_ido_solver, generate_residual_dsatur_solver,
                         generate_hybrid_dsatur_solver, generate_static_order_solver,
                         generate_sat_alpha_resdeg_solver)
from src.greedy_heuristics import rlf_vertex_order, dblac_vertex_order, eo_coloring


# ─── Data structures ──────────────────────────────────────────────────────────


@dataclass
class BranchPoint:
    graph_id: int
    depth: int
    vertex: int
    degree: float
    saturation: float
    domain_size: float
    backtrack_within_k: bool = False          # legacy field, kept for compat
    candidates: list = field(default_factory=list)    # [[deg, sat, dom], ...]
    candidate_vids: list = field(default_factory=list) # vertex IDs parallel to candidates
    bt_at_entry: int = 0                      # cumulative BT count at BP creation
    subtree_bt: int = 0                       # backtracks inside this vertex's subtree
    cross_heuristic_outcomes: list = field(default_factory=list)
    # Each entry: [vid, deg, sat, dom, subtree_bt] — from another heuristic
    # that chose vid at the same solver state (same uncolored vertex set).


@dataclass
class GraphTrace:
    graph_id: int
    satisfiable: Optional[bool]
    n_backtracks: int
    branch_points: list[BranchPoint] = field(default_factory=list)
    graph_type: Optional[str] = None
    deg_range: Optional[float] = None   # max_degree - min_degree; None = not yet computed
    deg_std: Optional[float] = None     # std dev of degree sequence; None = not yet computed


# ─── Low-level helpers ────────────────────────────────────────────────────────


def _write_graph_fact_file(graph_id: int, graph: dict, path: str):
    """Write a .ecl file containing a single graph_input/3 fact for ECLiPSe."""
    edge_list = graph_to_eclipse_terms(graph)
    n = graph["n_vertices"]
    with open(path, "w") as f:
        f.write(":- dynamic graph_input/3.\n")
        f.write(f"graph_input({graph_id}, {n}, {edge_list}).\n")


def _parse_trace_output(stdout: str, graph_id: int) -> GraphTrace:
    """
    Parse ECLiPSe stdout (v2 format) into a GraphTrace.

    Expected line formats:
      TRACE <gid> <depth> <vertex> f(<deg>,<sat>,<dom>) [v(<vid>,<d>,<s>,<dom>),...] <bt_at_entry>
      BACKTRACK
      RESULT <gid> <satisfiable|unsatisfiable> <n_backtracks>

    subtree_bt is computed post-hoc from bt_at_entry values:
      subtree_bt(i) = bt_at_entry(j) - bt_at_entry(i)
    where j is the next branch point at depth <= depth_i.
    For the last branch at each depth level, n_backtracks (from RESULT) is used.
    """
    branch_points: list[BranchPoint] = []
    satisfiable: Optional[bool] = None
    n_backtracks: int = 0

    # Matches: TRACE <gid> <depth> <vertex> f(<deg>,<sat>,<dom>) [<candidates>] <bt_count>
    trace_re = re.compile(
        r"^TRACE (\d+) (\d+) (\d+) f\(([\d.]+),\s*([\d.]+),\s*([\d.]+)\) (\[.*\]) (\d+)$"
    )
    # Matches v(vid, deg, sat, dom) within the candidate list
    cand_re = re.compile(r"v\((\d+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\)")
    result_re = re.compile(r"^RESULT (\d+) (\w+) (\d+)$")

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue

        m = trace_re.match(line)
        if m:
            cands_raw = m.group(7)
            cand_vids = []
            candidates = []
            for c in cand_re.finditer(cands_raw):
                cand_vids.append(int(c.group(1)))
                candidates.append([float(c.group(2)), float(c.group(3)), float(c.group(4))])
            bp = BranchPoint(
                graph_id=int(m.group(1)),
                depth=int(m.group(2)),
                vertex=int(m.group(3)),
                degree=float(m.group(4)),
                saturation=float(m.group(5)),
                domain_size=float(m.group(6)),
                candidates=candidates,
                candidate_vids=cand_vids,
                bt_at_entry=int(m.group(8)),
            )
            branch_points.append(bp)
            continue

        m = result_re.match(line)
        if m:
            satisfiable = m.group(2) == "satisfiable"
            n_backtracks = int(m.group(3))

    # Compute subtree_bt for each branch point
    for i, bp in enumerate(branch_points):
        # Find next branch point at depth <= bp.depth
        for j in range(i + 1, len(branch_points)):
            if branch_points[j].depth <= bp.depth:
                bp.subtree_bt = branch_points[j].bt_at_entry - bp.bt_at_entry
                break
        else:
            # Last branch at this depth level — use the total BT count
            bp.subtree_bt = max(0, n_backtracks - bp.bt_at_entry)

    return GraphTrace(
        graph_id=graph_id,
        satisfiable=satisfiable,
        n_backtracks=n_backtracks,
        branch_points=branch_points,
    )


def _run_solver(
    solver_path: str,
    graph_id: int,
    graph: dict,
    eclipse_bin: str,
    timeout: int = 30,
) -> int:
    """
    Invoke ECLiPSe with the given solver on one graph.
    Returns n_backtracks, or -1 on timeout / parse failure.
    """
    with tempfile.NamedTemporaryFile(suffix=".ecl", mode="w", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        _write_graph_fact_file(graph_id, graph, tmp_path)
        proc = subprocess.run(
            [eclipse_bin, "-f", solver_path, "-f", tmp_path, "-e", "main"],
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


# ─── Trace collection ─────────────────────────────────────────────────────────


def _run_trace_solver(
    graph_id: int,
    graph: dict,
    eclipse_bin: str,
    solver_ecl: str,
    timeout_sec: int = 30,
) -> GraphTrace:
    """Run a trace-enabled solver on a single graph and return a GraphTrace."""
    with tempfile.NamedTemporaryFile(suffix=".ecl", mode="w", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        _write_graph_fact_file(graph_id, graph, tmp_path)
        proc = subprocess.run(
            [eclipse_bin, "-f", solver_ecl, "-f", tmp_path, "-e", "main"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        stdout = proc.stdout
        if proc.returncode != 0 and not stdout.strip():
            print(
                f"[WARN] graph {graph_id}: ECLiPSe exited {proc.returncode}, "
                f"stderr: {proc.stderr[:300]}"
            )
    except subprocess.TimeoutExpired:
        print(f"[WARN] graph {graph_id}: solver timed out after {timeout_sec}s, skipping")
        return GraphTrace(graph_id=graph_id, satisfiable=None, n_backtracks=-1)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return _parse_trace_output(stdout, graph_id)


# Keep backward-compatible alias used by collect_traces.py
def run_solver_on_graph(
    graph_id: int,
    graph: dict,
    eclipse_bin: str,
    solver_ecl: str,
    timeout_sec: int = 30,
    lookahead_k: int = 5,   # ignored — kept for API compat
) -> GraphTrace:
    return _run_trace_solver(graph_id, graph, eclipse_bin, solver_ecl, timeout_sec)


def collect_traces(
    corpus: list[dict],
    eclipse_bin: str,
    solver_ecl: str,
    timeout_sec: int = 30,
    lookahead_k: int = 5,   # ignored — kept for API compat
) -> list[GraphTrace]:
    """Run DSATUR trace solver on every graph in corpus. Returns branch-point traces."""
    traces = []
    for i, graph in enumerate(corpus):
        print(f"  Collecting DSATUR trace {i+1}/{len(corpus)} "
              f"(n={graph['n_vertices']}, m={graph['n_edges']})...")
        trace = _run_trace_solver(i, graph, eclipse_bin, solver_ecl, timeout_sec)
        trace.graph_type = graph.get("graph_type")
        traces.append(trace)
        status = ("SAT" if trace.satisfiable is True
                  else ("UNSAT" if trace.satisfiable is False else "TIMEOUT"))
        print(f"    -> {status}, {trace.n_backtracks} BT, "
              f"{len(trace.branch_points)} branch points")
    return traces


def merge_multi_heuristic_traces(
    primary_traces: list[GraphTrace],
    secondary_traces: list[GraphTrace],
) -> list[GraphTrace]:
    """
    Annotate primary_traces (DSATUR) with cross-heuristic outcomes from
    secondary_traces (first-fail).

    For each graph, a branch point in secondary_traces whose uncolored state
    (= frozenset of chosen + all candidate vertices) matches one in primary_traces
    AND chose a DIFFERENT vertex is recorded in BranchPoint.cross_heuristic_outcomes
    as [vid, deg, sat, dom, subtree_bt].

    Modifies primary_traces in-place and returns them.
    """
    secondary_by_id: dict[int, GraphTrace] = {t.graph_id: t for t in secondary_traces}
    n_matched = 0

    for ptrace in primary_traces:
        strace = secondary_by_id.get(ptrace.graph_id)
        if strace is None:
            continue

        # Build state → outcome map from secondary trace
        # state_key = frozenset of all uncolored vertex IDs at this branch point
        sec_state_map: dict[frozenset, tuple] = {}
        for bp in strace.branch_points:
            state = frozenset([bp.vertex] + bp.candidate_vids)
            # If multiple secondary BPs hit the same state (shouldn't happen in DFS
            # without restarts), keep the first one.
            if state not in sec_state_map:
                sec_state_map[state] = (
                    bp.vertex,
                    [bp.degree, bp.saturation, bp.domain_size],
                    bp.subtree_bt,
                )

        # Annotate primary branch points
        for bp in ptrace.branch_points:
            state = frozenset([bp.vertex] + bp.candidate_vids)
            if state not in sec_state_map:
                continue
            sec_vid, sec_feats, sec_subtree_bt = sec_state_map[state]
            if sec_vid == bp.vertex:
                # Same choice — no ranking information between heuristics
                continue
            # Different vertex chosen by secondary heuristic → genuine ranking pair
            bp.cross_heuristic_outcomes.append(
                [sec_vid] + sec_feats + [sec_subtree_bt]
            )
            n_matched += 1

    return primary_traces, n_matched


def collect_multi_heuristic_traces(
    corpus: list[dict],
    eclipse_bin: str,
    solver_ecl: str,
    scratch_dir: str,
    timeout_sec: int = 60,
) -> list[GraphTrace]:
    """
    Collect traces from DSATUR and first-fail on each graph, merge cross-heuristic
    ranking data into the DSATUR traces, and return the annotated list.

    Steps:
      1. Run solver_ecl (DSATUR trace) on all graphs.
      2. Generate and run a first-fail trace solver on all graphs.
      3. Match branch-point states across heuristics and annotate DSATUR BPs.
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    ff_trace_path = str(Path(scratch_dir) / "solver_trace_ff.ecl")
    generate_ff_trace_solver(solver_ecl, ff_trace_path)

    print("  Running DSATUR trace...")
    dsatur_traces: list[GraphTrace] = []
    for i, graph in enumerate(corpus):
        trace = _run_trace_solver(i, graph, eclipse_bin, solver_ecl, timeout_sec)
        trace.graph_type = graph.get("graph_type")
        trace.deg_range = float(_deg_range(graph))
        trace.deg_std = _deg_std(graph)
        dsatur_traces.append(trace)
        status = ("SAT" if trace.satisfiable is True
                  else ("UNSAT" if trace.satisfiable is False else "TIMEOUT"))
        print(f"    [{i+1}/{len(corpus)}] DSATUR  {status}, {trace.n_backtracks:4d} BT, "
              f"{len(trace.branch_points):3d} BPs")

    print("  Running first-fail trace...")
    ff_traces: list[GraphTrace] = []
    for i, graph in enumerate(corpus):
        trace = _run_trace_solver(i, graph, eclipse_bin, ff_trace_path, timeout_sec)
        trace.graph_type = graph.get("graph_type")
        trace.deg_range = float(_deg_range(graph))
        trace.deg_std = _deg_std(graph)
        ff_traces.append(trace)
        status = ("SAT" if trace.satisfiable is True
                  else ("UNSAT" if trace.satisfiable is False else "TIMEOUT"))
        print(f"    [{i+1}/{len(corpus)}] FF      {status}, {trace.n_backtracks:4d} BT, "
              f"{len(trace.branch_points):3d} BPs")

    print("  Merging cross-heuristic outcomes...")
    merged, n_matched = merge_multi_heuristic_traces(dsatur_traces, ff_traces)
    total_bps = sum(len(t.branch_points) for t in merged)
    print(f"  {n_matched} cross-heuristic matches out of {total_bps} total DSATUR BPs "
          f"({100*n_matched/max(1,total_bps):.1f}%)")
    return merged


# ─── GP tree / baseline execution ────────────────────────────────────────────


def run_tree(
    tree: Node,
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    tag: str = "tmp",
    timeout: int = 30,
) -> list[int]:
    """
    Run a GP tree as the vertex-selection heuristic on each graph.
    Returns BT count per graph (-1 = timeout/failure).

    Generates one solver ECLiPSe file per graph so that graph-level constants
    (deg_range, deg_std) are baked in as numeric literals — this is required
    whenever the tree contains deg_range or deg_std terminals.
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for i, graph in enumerate(graphs):
        graph_constants = {
            "deg_range": float(_deg_range(graph)),
            "deg_std": _deg_std(graph),
        }
        solver_path = str(Path(scratch_dir) / f"solver_{tag}_{i}.ecl")
        generate_ecl_solver(tree, template_path, solver_path, graph_constants=graph_constants)
        results.append(_run_solver(solver_path, i, graph, eclipse_bin, timeout))
    return results


def run_dsatur(
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    timeout: int = 30,
) -> list[int]:
    """Run unmodified DSATUR on each graph. Returns BT count per graph."""
    return [_run_solver(template_path, i, g, eclipse_bin, timeout) for i, g in enumerate(graphs)]


def run_first_fail(
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """Run first_fail heuristic on each graph. Returns BT count per graph."""
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    ff_path = str(Path(scratch_dir) / "solver_ff.ecl")
    generate_ff_solver(template_path, ff_path)
    return [_run_solver(ff_path, i, g, eclipse_bin, timeout) for i, g in enumerate(graphs)]


def run_ido(
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """Run IDO (Incidence Degree Ordering) heuristic on each graph."""
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    ido_path = str(Path(scratch_dir) / "solver_ido.ecl")
    generate_ido_solver(template_path, ido_path)
    return [_run_solver(ido_path, i, g, eclipse_bin, timeout) for i, g in enumerate(graphs)]


def run_rlf_static(
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """
    Run CP solver with a RLF-derived static vertex ordering on each graph.
    Generates a per-graph solver file since the ordering is graph-specific.
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for i, graph in enumerate(graphs):
        order = rlf_vertex_order(graph)
        solver_path = str(Path(scratch_dir) / f"solver_rlf_{i}.ecl")
        generate_static_order_solver(order, template_path, solver_path)
        results.append(_run_solver(solver_path, i, graph, eclipse_bin, timeout))
    return results


def run_dblac_static(
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """
    Run CP solver with a DBLAC-derived static vertex ordering on each graph.
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for i, graph in enumerate(graphs):
        order = dblac_vertex_order(graph)
        solver_path = str(Path(scratch_dir) / f"solver_dblac_{i}.ecl")
        generate_static_order_solver(order, template_path, solver_path)
        results.append(_run_solver(solver_path, i, graph, eclipse_bin, timeout))
    return results


def run_eo_standalone(
    graphs: list[dict],
    max_iterations: int = 10_000,
    tau: float = 1.3,
    seed: int = 42,
) -> list[dict]:
    """
    Run EO standalone (no ECLiPSe) on each graph.
    Returns list of dicts: {"success": bool, "iterations": int, "graph_type": str}.
    """
    results = []
    for graph in graphs:
        coloring, iters = eo_coloring(graph, max_iterations=max_iterations,
                                      tau=tau, seed=seed)
        results.append({
            "success": coloring is not None,
            "iterations": iters,
            "graph_type": graph.get("graph_type", "unknown"),
        })
    return results


def run_hybrid_dsatur(
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """Run hybrid DSATUR+IDO (sat primary, colored-neighbors tie-break)."""
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    hybrid_path = str(Path(scratch_dir) / "solver_hybrid.ecl")
    generate_hybrid_dsatur_solver(template_path, hybrid_path)
    return [_run_solver(hybrid_path, i, g, eclipse_bin, timeout) for i, g in enumerate(graphs)]


def run_residual_dsatur(
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """Run residual-degree DSATUR on each graph. Returns BT count per graph."""
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    res_path = str(Path(scratch_dir) / "solver_res_dsatur.ecl")
    generate_residual_dsatur_solver(template_path, res_path)
    return [_run_solver(res_path, i, g, eclipse_bin, timeout) for i, g in enumerate(graphs)]


def run_sat_alpha_resdeg(
    alpha: float,
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """Run sat + alpha*residual_deg heuristic on each graph.
    The same solver (with alpha embedded) is used for all graphs in the batch."""
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    alpha_tag = f"{alpha:.2f}".replace(".", "_")
    solver_path = str(Path(scratch_dir) / f"solver_sar_a{alpha_tag}.ecl")
    generate_sat_alpha_resdeg_solver(alpha, template_path, solver_path)
    return [_run_solver(solver_path, i, g, eclipse_bin, timeout) for i, g in enumerate(graphs)]


def _deg_range(graph: dict) -> int:
    """Return max_degree - min_degree of a graph. 0 for regular graphs."""
    degrees = [len(nbrs) for nbrs in graph["adj"].values()]
    return max(degrees) - min(degrees) if degrees else 0


def _deg_std(graph: dict) -> float:
    """Return standard deviation of the degree sequence. 0.0 for regular graphs."""
    degrees = [len(nbrs) for nbrs in graph["adj"].values()]
    if not degrees:
        return 0.0
    mean = sum(degrees) / len(degrees)
    variance = sum((d - mean) ** 2 for d in degrees) / len(degrees)
    return variance ** 0.5


def run_adaptive_resdeg(
    c: float,
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """
    Run sat + alpha(G)*residual_deg where alpha(G) = c / deg_range(G) per graph.

    Combines the scale-adaptive α from run_adaptive_alpha with the dynamic
    residual-degree signal from run_sat_alpha_resdeg.  For regular graphs
    (deg_range = 0), all residual degrees still vary during search (unlike
    static degrees), so the ordering is not degenerate even with the fallback α=c.
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for i, graph in enumerate(graphs):
        dr = _deg_range(graph)
        alpha = c / dr if dr > 0 else c
        solver_path = str(Path(scratch_dir) / f"solver_adr_c{c:.1f}_{i}.ecl")
        generate_sat_alpha_resdeg_solver(alpha, template_path, solver_path)
        results.append(_run_solver(solver_path, i, graph, eclipse_bin, timeout))
    return results


def run_adaptive_alpha(
    c: float,
    graphs: list[dict],
    eclipse_bin: str,
    template_path: str,
    scratch_dir: str,
    timeout: int = 30,
) -> list[int]:
    """
    Run sat + alpha(G)*deg where alpha(G) = c / deg_range(G) per graph.

    For regular graphs (deg_range = 0), all degrees are equal so alpha*deg is a
    constant offset — it doesn't affect vertex ordering regardless of alpha.
    We use alpha = c as a fallback (arbitrary; result equals sat_only on regular).

    The intent: on graphs with a narrow degree range (near-regular), alpha is
    large → aggressive degree weighting.  On graphs with wide degree spread
    (dense ER), alpha is small → closer to DSATUR.  This adapts the α=0.5 vs
    α=1.0 trade-off to the instance's own degree distribution.
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for i, graph in enumerate(graphs):
        dr = _deg_range(graph)
        alpha = c / dr if dr > 0 else c
        tree = Node(
            op="add",
            children=[
                Node(op="sat"),
                Node(op="mul", children=[
                    Node(op="__const__", const_val=alpha),
                    Node(op="deg"),
                ]),
            ],
        )
        solver_path = str(Path(scratch_dir) / f"solver_ada_c{c:.1f}_{i}.ecl")
        generate_ecl_solver(tree, template_path, solver_path)
        results.append(_run_solver(solver_path, i, graph, eclipse_bin, timeout))
    return results


# ─── Serialization ────────────────────────────────────────────────────────────


def save_traces(traces: list[GraphTrace], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump([asdict(t) for t in traces], f, indent=2)
    print(f"Saved {len(traces)} traces -> {output_path}")


def _bp_from_dict(d: dict) -> BranchPoint:
    """Deserialize a BranchPoint, filling in v2 fields with safe defaults for old files."""
    return BranchPoint(
        graph_id=d["graph_id"],
        depth=d["depth"],
        vertex=d["vertex"],
        degree=d["degree"],
        saturation=d["saturation"],
        domain_size=d["domain_size"],
        backtrack_within_k=d.get("backtrack_within_k", False),
        candidates=d.get("candidates", []),
        candidate_vids=d.get("candidate_vids", []),
        bt_at_entry=d.get("bt_at_entry", 0),
        subtree_bt=d.get("subtree_bt", 0),
        cross_heuristic_outcomes=d.get("cross_heuristic_outcomes", []),
    )


def load_traces(path: str) -> list[GraphTrace]:
    with open(path) as f:
        raw = json.load(f)
    traces = []
    for t in raw:
        bps = [_bp_from_dict(bp) for bp in t["branch_points"]]
        traces.append(GraphTrace(
            graph_id=t["graph_id"],
            satisfiable=t["satisfiable"],
            n_backtracks=t["n_backtracks"],
            branch_points=bps,
            graph_type=t.get("graph_type"),
            deg_range=t.get("deg_range"),   # None for old files; backfill via corpus
            deg_std=t.get("deg_std"),
        ))
    return traces


def load_traces_with_corpus_backfill(traces_path: str, corpus_path: str) -> list[GraphTrace]:
    """
    Load traces and backfill graph_type, deg_range, and deg_std from the corpus
    file when missing (supports trace files collected before these fields were added).
    """
    traces = load_traces(traces_path)
    needs_backfill = any(
        t.graph_type is None or t.deg_range is None or t.deg_std is None
        for t in traces
    )
    if needs_backfill:
        cp = Path(corpus_path)
        if cp.exists():
            with open(cp) as f:
                corpus = json.load(f)
            for t in traces:
                if t.graph_id < len(corpus):
                    g = corpus[t.graph_id]
                    if t.graph_type is None:
                        t.graph_type = g.get("graph_type")
                    if t.deg_range is None:
                        t.deg_range = float(_deg_range(g))
                    if t.deg_std is None:
                        t.deg_std = _deg_std(g)
    return traces
