"""
src/solver.py — All ECLiPSe interaction: trace collection, tree execution,
                baseline evaluation, and trace serialization.

This module is the I/O boundary between the pure GP components and the
ECLiPSe constraint solver.  Every subprocess call lives here.

Key functions
-------------
collect_traces(corpus, eclipse_bin, solver_ecl, lookahead_k) -> list[GraphTrace]
    Run DSATUR on each graph in corpus and record branch-point traces.

run_tree(tree, graphs, eclipse_bin, template, scratch_dir, tag) -> list[int]
    Run a GP tree as a heuristic on each graph; return BT counts.

run_dsatur(graphs, eclipse_bin, template) -> list[int]
    Run the unmodified DSATUR solver; return BT counts.

run_first_fail(graphs, eclipse_bin, template, scratch_dir) -> list[int]
    Run first_fail heuristic; return BT counts.

load_traces / save_traces — JSON persistence for GraphTrace objects.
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
from src.gp_tree import Node, generate_ecl_solver, generate_ff_solver


# ─── Data structures ──────────────────────────────────────────────────────────


@dataclass
class BranchPoint:
    graph_id: int
    depth: int
    vertex: int
    degree: float
    saturation: float
    domain_size: float
    backtrack_within_k: bool = False
    candidates: list = field(default_factory=list)   # [[deg, sat, dom], ...]


@dataclass
class GraphTrace:
    graph_id: int
    satisfiable: Optional[bool]
    n_backtracks: int
    branch_points: list[BranchPoint] = field(default_factory=list)
    graph_type: Optional[str] = None


# ─── Low-level helpers ────────────────────────────────────────────────────────


def _write_graph_fact_file(graph_id: int, graph: dict, path: str):
    """Write a .ecl file containing a single graph_input/3 fact for ECLiPSe."""
    edge_list = graph_to_eclipse_terms(graph)
    n = graph["n_vertices"]
    with open(path, "w") as f:
        f.write(":- dynamic graph_input/3.\n")
        f.write(f"graph_input({graph_id}, {n}, {edge_list}).\n")


def _parse_trace_output(stdout: str, graph_id: int, lookahead_k: int = 5) -> GraphTrace:
    """
    Parse ECLiPSe stdout into a GraphTrace.
    Lines are either:
      TRACE <graph_id> <depth> <vertex> f(<deg>,<sat>,<dom>) [<candidates>]
      BACKTRACK
      RESULT <graph_id> <satisfiable> <n_backtracks>
    """
    branch_points: list[BranchPoint] = []
    satisfiable: Optional[bool] = None
    n_backtracks: int = 0

    trace_re = re.compile(
        r"^TRACE (\d+) (\d+) (\d+) f\(([\d.]+),\s*([\d.]+),\s*([\d.]+)\) (\[.*\])$"
    )
    cand_re = re.compile(r"f\(([\d.]+),\s*([\d.]+),\s*([\d.]+)\)")
    result_re = re.compile(r"^RESULT (\d+) (\w+) (\d+)$")

    event_sequence: list[str] = []
    branch_event_indices: list[int] = []

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue

        m = trace_re.match(line)
        if m:
            candidates = [
                [float(c.group(1)), float(c.group(2)), float(c.group(3))]
                for c in cand_re.finditer(m.group(7))
            ]
            bp = BranchPoint(
                graph_id=int(m.group(1)),
                depth=int(m.group(2)),
                vertex=int(m.group(3)),
                degree=float(m.group(4)),
                saturation=float(m.group(5)),
                domain_size=float(m.group(6)),
                candidates=candidates,
            )
            branch_event_indices.append(len(event_sequence))
            event_sequence.append("branch")
            branch_points.append(bp)
            continue

        if line == "BACKTRACK":
            event_sequence.append("backtrack")
            continue

        m = result_re.match(line)
        if m:
            satisfiable = m.group(2) == "satisfiable"
            n_backtracks = int(m.group(3))

    for bp_idx, seq_pos in enumerate(branch_event_indices):
        lookahead = event_sequence[seq_pos + 1 : seq_pos + 1 + lookahead_k]
        branch_points[bp_idx].backtrack_within_k = "backtrack" in lookahead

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


def run_solver_on_graph(
    graph_id: int,
    graph: dict,
    eclipse_bin: str,
    solver_ecl: str,
    timeout_sec: int = 30,
    lookahead_k: int = 5,
) -> GraphTrace:
    """Run DSATUR trace collection on a single graph."""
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
            print(f"[WARN] graph {graph_id}: ECLiPSe exited {proc.returncode}, stderr: {proc.stderr[:300]}")
    except subprocess.TimeoutExpired:
        print(f"[WARN] graph {graph_id}: solver timed out after {timeout_sec}s, skipping")
        return GraphTrace(graph_id=graph_id, satisfiable=None, n_backtracks=-1)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return _parse_trace_output(stdout, graph_id, lookahead_k)


def collect_traces(
    corpus: list[dict],
    eclipse_bin: str,
    solver_ecl: str,
    timeout_sec: int = 30,
    lookahead_k: int = 5,
) -> list[GraphTrace]:
    """Run DSATUR on every graph in corpus and return branch-point traces."""
    traces = []
    for i, graph in enumerate(corpus):
        print(f"  Collecting trace {i+1}/{len(corpus)} (n={graph['n_vertices']}, m={graph['n_edges']})...")
        trace = run_solver_on_graph(i, graph, eclipse_bin, solver_ecl, timeout_sec, lookahead_k)
        trace.graph_type = graph.get("graph_type")
        traces.append(trace)
        status = "SAT" if trace.satisfiable is True else ("UNSAT" if trace.satisfiable is False else "TIMEOUT")
        print(f"    -> {status}, {trace.n_backtracks} backtracks, {len(trace.branch_points)} branch points")
    return traces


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
    Generates a solver ECLiPSe file in scratch_dir (transient).
    """
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    solver_path = str(Path(scratch_dir) / f"solver_{tag}.ecl")
    generate_ecl_solver(tree, template_path, solver_path)
    return [_run_solver(solver_path, i, g, eclipse_bin, timeout) for i, g in enumerate(graphs)]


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


# ─── Serialization ────────────────────────────────────────────────────────────


def save_traces(traces: list[GraphTrace], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump([asdict(t) for t in traces], f, indent=2)
    print(f"Saved {len(traces)} traces -> {output_path}")


def load_traces(path: str) -> list[GraphTrace]:
    with open(path) as f:
        raw = json.load(f)
    traces = []
    for t in raw:
        bps = [BranchPoint(**bp) for bp in t["branch_points"]]
        traces.append(GraphTrace(
            graph_id=t["graph_id"],
            satisfiable=t["satisfiable"],
            n_backtracks=t["n_backtracks"],
            branch_points=bps,
            graph_type=t.get("graph_type"),
        ))
    return traces


def load_traces_with_corpus_backfill(traces_path: str, corpus_path: str) -> list[GraphTrace]:
    """
    Load traces and backfill graph_type from the corpus file when missing
    (supports trace files collected before graph_type was added to GraphTrace).
    """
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
