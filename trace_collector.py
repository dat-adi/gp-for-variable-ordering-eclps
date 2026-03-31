import subprocess
import json
import re
import tempfile
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

from graph_gen import load_corpus, graph_to_eclipse_terms


ECLIPSE_BIN = "/home/datadi/Code/coursework/declarative_programming/eclipse/bin/x86_64_linux/eclipse"
SOLVER_ECL = Path(__file__).parent / "solver_trace.ecl"
BACKTRACK_LOOKAHEAD_K = 5


@dataclass
class BranchPoint:
    graph_id: int
    depth: int
    vertex: int
    degree: float
    saturation: float
    domain_size: float
    backtrack_within_k: bool = False
    candidates: list = field(default_factory=list)   # [[deg, sat, dom], ...] of unchosen vertices at this step


@dataclass
class GraphTrace:
    graph_id: int
    satisfiable: Optional[bool]
    n_backtracks: int
    branch_points: list[BranchPoint] = field(default_factory=list)
    graph_type: Optional[str] = None


def _write_graph_fact_file(graph_id: int, graph: dict, path: str):
    """Write a .ecl file containing a single graph_input/3 fact for ECLiPSe to load."""
    edge_list = graph_to_eclipse_terms(graph)
    n = graph["n_vertices"]
    with open(path, "w") as f:
        f.write(":- dynamic graph_input/3.\n")
        f.write(f"graph_input({graph_id}, {n}, {edge_list}).\n")


def _parse_trace_output(stdout: str, graph_id: int) -> GraphTrace:
    """
    Parse ECLiPSe stdout into a GraphTrace.
    Lines are either:
      TRACE <graph_id> <depth> <vertex> f(<deg>,<sat>,<dom>)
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
        lookahead_window = event_sequence[seq_pos + 1 : seq_pos + 1 + BACKTRACK_LOOKAHEAD_K]
        branch_points[bp_idx].backtrack_within_k = "backtrack" in lookahead_window

    return GraphTrace(
        graph_id=graph_id,
        satisfiable=satisfiable,
        n_backtracks=n_backtracks,
        branch_points=branch_points,
    )


def run_solver_on_graph(graph_id: int, graph: dict, timeout_sec: int = 30) -> GraphTrace:
    """
    Write graph as a Prolog fact file, invoke ECLiPSe loading both solver and fact file.
    ECLiPSe loads solver_trace.ecl then the fact file; initialization(main) fires automatically.
    No stdin used — avoids ECLiPSe REPL interception of piped input.
    """
    with tempfile.NamedTemporaryFile(suffix=".ecl", mode="w", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        _write_graph_fact_file(graph_id, graph, tmp_path)

        proc = subprocess.run(
            [ECLIPSE_BIN, "-f", str(SOLVER_ECL), "-f", tmp_path, "-e", "main"],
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

    return _parse_trace_output(stdout, graph_id)


def collect_traces(corpus: list[dict], timeout_sec: int = 30) -> list[GraphTrace]:
    traces = []
    for i, graph in enumerate(corpus):
        print(f"  Collecting trace {i+1}/{len(corpus)} (n={graph['n_vertices']}, m={graph['n_edges']})...")
        trace = run_solver_on_graph(graph_id=i, graph=graph, timeout_sec=timeout_sec)
        trace.graph_type = graph.get("graph_type")
        traces.append(trace)
        if trace.satisfiable is True:
            status = "SAT"
        elif trace.satisfiable is False:
            status = "UNSAT"
        else:
            status = "TIMEOUT"
        print(f"    -> {status}, {trace.n_backtracks} backtracks, {len(trace.branch_points)} branch points")
    return traces


def traces_to_feature_matrix(traces: list[GraphTrace]) -> tuple[list[list[float]], list[int]]:
    """
    Flatten all branch points into (X, y) for offline fitness evaluation.
    X[i] = [degree, saturation, domain_size]
    y[i] = 1 if backtrack_within_k else 0
    """
    X, y = [], []
    for trace in traces:
        for bp in trace.branch_points:
            X.append([bp.degree, bp.saturation, bp.domain_size])
            y.append(1 if bp.backtrack_within_k else 0)
    return X, y


def save_traces(traces: list[GraphTrace], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    serializable = [asdict(t) for t in traces]
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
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


if __name__ == "__main__":
    from graph_gen import gen_mixed_corpus, save_corpus

    print("Generating mixed training corpus (n=30, 50 graphs: ~17 ER + ~17 regular + ~16 planted)...")
    corpus = gen_mixed_corpus(n_vertices=30, n_graphs=50, base_seed=42)
    save_corpus(corpus, "data/train_n30.json")

    print("Collecting DSATUR traces...")
    traces = collect_traces(corpus, timeout_sec=60)
    save_traces(traces, "data/traces_n30.json")

    X, y = traces_to_feature_matrix(traces)
    if len(X) == 0:
        print("\nNo branch points collected -- check ECLiPSe invocation and ECLIPSE_BIN path.")
    else:
        n_bad = sum(y)
        print(f"\nTrace corpus: {len(X)} branch points, {n_bad} labeled backtrack-prone ({100*n_bad/len(X):.1f}%)")
