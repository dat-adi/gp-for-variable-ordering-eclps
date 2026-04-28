"""
src/gp_tree.py — Node dataclass, ERC leaves, function set, random tree generation,
                 crossover/mutation operators, ECLiPSe serialization, and
                 JSON serialization for model persistence.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

FEATURE_NAMES = ["deg", "sat", "dom", "deg_range", "deg_std"]
FUNCTION_NAMES = ["add", "sub", "mul", "protected_div", "max2", "min2", "if_gt"]
MAX_DEPTH = 4
MAX_TREE_DEPTH = MAX_DEPTH * 2   # hard cap on offspring depth to prevent bloat
ERC_LOW, ERC_HIGH = -5.0, 5.0
ERC_MUTATION_STD = 0.5

# ─── Node ─────────────────────────────────────────────────────────────────────


@dataclass
class Node:
    op: str                              # function name | feature name | "__const__"
    children: list[Node] = field(default_factory=list)
    const_val: Optional[float] = None   # populated only when op == "__const__"

    def is_leaf(self) -> bool:
        return not self.children

    def is_const(self) -> bool:
        return self.op == "__const__"

    def copy(self) -> Node:
        return Node(
            op=self.op,
            children=[c.copy() for c in self.children],
            const_val=self.const_val,
        )

    def evaluate(self, features: list[float]) -> float:
        """Evaluate the tree given features = [deg, sat, dom, deg_range, deg_std]."""
        if self.op == "deg":
            return features[0]
        if self.op == "sat":
            return features[1]
        if self.op == "dom":
            return features[2]
        if self.op == "deg_range":
            return features[3] if len(features) > 3 else 0.0
        if self.op == "deg_std":
            return features[4] if len(features) > 4 else 0.0
        if self.op == "__const__":
            return self.const_val

        if self.op == "if_gt":
            a = self.children[0].evaluate(features)
            b = self.children[1].evaluate(features)
            c = self.children[2].evaluate(features)
            d = self.children[3].evaluate(features)
            return c if a > b else d

        a = self.children[0].evaluate(features)
        b = self.children[1].evaluate(features)

        if self.op == "add":
            return a + b
        if self.op == "sub":
            return a - b
        if self.op == "mul":
            v = a * b
            return max(-1e9, min(1e9, v))   # clamp to avoid float overflow
        if self.op == "protected_div":
            return a / max(0.001, abs(b))
        if self.op == "max2":
            return max(a, b)
        if self.op == "min2":
            return min(a, b)
        raise ValueError(f"Unknown op: {self.op}")

    def depth(self) -> int:
        if not self.children:
            return 0
        return 1 + max(c.depth() for c in self.children)

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def nodes_list(self) -> list[Node]:
        """Flat DFS list of all nodes (self first)."""
        result = [self]
        for c in self.children:
            result.extend(c.nodes_list())
        return result

    def __repr__(self) -> str:
        if self.is_const():
            return f"{self.const_val:.3f}"
        if self.is_leaf():
            return self.op
        return f"{self.op}({', '.join(repr(c) for c in self.children)})"

    # ─── JSON serialization ───────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Serialize tree to a JSON-compatible nested dict."""
        return {
            "op": self.op,
            "const_val": self.const_val,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        """Reconstruct a Node tree from a dict produced by to_dict()."""
        return cls(
            op=d["op"],
            const_val=d.get("const_val"),
            children=[cls.from_dict(c) for c in d.get("children", [])],
        )


# ─── Leaf / node factories ────────────────────────────────────────────────────


def _random_leaf(rng: random.Random, erc_low: float = ERC_LOW, erc_high: float = ERC_HIGH) -> Node:
    if rng.random() < 0.5:
        return Node(op=rng.choice(FEATURE_NAMES))
    return Node(op="__const__", const_val=rng.uniform(erc_low, erc_high))


def _random_function(rng: random.Random) -> str:
    return rng.choice(FUNCTION_NAMES)


def _op_arity(op: str) -> int:
    return 4 if op == "if_gt" else 2


# ─── Tree generation ──────────────────────────────────────────────────────────


def _full_tree(depth: int, rng: random.Random, erc_low: float = ERC_LOW, erc_high: float = ERC_HIGH) -> Node:
    """All leaves at exactly the given depth."""
    if depth == 0:
        return _random_leaf(rng, erc_low, erc_high)
    op = _random_function(rng)
    return Node(op=op, children=[
        _full_tree(depth - 1, rng, erc_low, erc_high)
        for _ in range(_op_arity(op))
    ])


def _grow_tree(
    max_depth: int, rng: random.Random, current_depth: int = 0,
    erc_low: float = ERC_LOW, erc_high: float = ERC_HIGH,
) -> Node:
    """Leaves can appear at any depth up to max_depth."""
    n_terminals = len(FEATURE_NAMES) + 1   # +1 for ERC
    n_primitives = n_terminals + len(FUNCTION_NAMES)
    if current_depth >= max_depth or rng.random() < n_terminals / n_primitives:
        return _random_leaf(rng, erc_low, erc_high)
    op = _random_function(rng)
    return Node(op=op, children=[
        _grow_tree(max_depth, rng, current_depth + 1, erc_low, erc_high)
        for _ in range(_op_arity(op))
    ])


def random_tree(
    max_depth: int = MAX_DEPTH, rng: random.Random = None,
    erc_low: float = ERC_LOW, erc_high: float = ERC_HIGH,
) -> Node:
    """Single tree using ramped half-and-half (random depth, random method)."""
    if rng is None:
        rng = random.Random()
    depth = rng.randint(1, max_depth)
    return _full_tree(depth, rng, erc_low, erc_high) if rng.random() < 0.5 else _grow_tree(depth, rng, erc_low=erc_low, erc_high=erc_high)


def ramped_half_and_half(
    n: int, max_depth: int = MAX_DEPTH, rng: random.Random = None,
    erc_low: float = ERC_LOW, erc_high: float = ERC_HIGH,
) -> list[Node]:
    """
    Standard GP population initialisation.
    Evenly distributes n individuals across depths 1..max_depth,
    splitting each depth bucket half full / half grow.
    """
    if rng is None:
        rng = random.Random()
    depths = list(range(1, max_depth + 1))
    per_depth = n // len(depths)
    remainder = n % len(depths)
    population: list[Node] = []
    for i, d in enumerate(depths):
        count = per_depth + (1 if i < remainder else 0)
        half = count // 2
        for _ in range(half):
            population.append(_full_tree(d, rng, erc_low, erc_high))
        for _ in range(count - half):
            population.append(_grow_tree(d, rng, erc_low=erc_low, erc_high=erc_high))
    return population


# ─── Subtree navigation helpers ───────────────────────────────────────────────


def _get_node_info(root: Node, index: int):
    """
    Return (parent_node, child_index, target_node) for the node at DFS index.
    Root has parent_node=None, child_index=-1.
    """
    counter = [0]
    found = [None]

    def dfs(node, parent, child_idx):
        if found[0] is not None:
            return
        if counter[0] == index:
            found[0] = (parent, child_idx, node)
            return
        counter[0] += 1
        for i, child in enumerate(node.children):
            dfs(child, node, i)

    dfs(root, None, -1)
    return found[0]


def _replace_at(root: Node, index: int, new_subtree: Node) -> Node:
    """Replace node at DFS index with new_subtree. Returns (possibly new) root."""
    if index == 0:
        return new_subtree
    parent, child_idx, _ = _get_node_info(root, index)
    parent.children[child_idx] = new_subtree
    return root


# ─── Genetic operators ────────────────────────────────────────────────────────


def subtree_crossover(
    p1: Node, p2: Node, rng: random.Random = None,
    max_tree_depth: int = MAX_TREE_DEPTH,
) -> tuple[Node, Node]:
    """
    Swap a random subtree from p1 into p2 and vice-versa.
    Both parents are deep-copied before modification.
    Offspring that exceed max_tree_depth fall back to the respective parent copy.
    """
    if rng is None:
        rng = random.Random()
    c1, c2 = p1.copy(), p2.copy()
    idx1 = rng.randint(0, c1.size() - 1)
    idx2 = rng.randint(0, c2.size() - 1)
    _, _, st1 = _get_node_info(c1, idx1)
    _, _, st2 = _get_node_info(c2, idx2)
    st1_copy, st2_copy = st1.copy(), st2.copy()
    o1 = _replace_at(c1, idx1, st2_copy)
    o2 = _replace_at(c2, idx2, st1_copy)
    return (
        o1 if o1.depth() <= max_tree_depth else p1.copy(),
        o2 if o2.depth() <= max_tree_depth else p2.copy(),
    )


def subtree_mutation(
    tree: Node, max_depth: int = MAX_DEPTH, rng: random.Random = None,
    max_tree_depth: int = MAX_TREE_DEPTH,
    erc_low: float = ERC_LOW, erc_high: float = ERC_HIGH,
) -> Node:
    """
    Replace a random subtree with a freshly generated random tree.
    Falls back to the original tree if the result would exceed max_tree_depth.
    """
    if rng is None:
        rng = random.Random()
    child = tree.copy()
    idx = rng.randint(0, child.size() - 1)
    result = _replace_at(child, idx, random_tree(max_depth, rng, erc_low, erc_high))
    return result if result.depth() <= max_tree_depth else tree.copy()


def erc_mutation(
    tree: Node, rng: random.Random = None,
    erc_mutation_std: float = ERC_MUTATION_STD,
    max_depth: int = MAX_DEPTH,
    erc_low: float = ERC_LOW, erc_high: float = ERC_HIGH,
) -> Node:
    """
    Gaussian perturbation on a randomly chosen constant leaf.
    Falls back to subtree_mutation if the tree has no constants.
    """
    if rng is None:
        rng = random.Random()
    child = tree.copy()
    consts = [n for n in child.nodes_list() if n.is_const()]
    if not consts:
        return subtree_mutation(child, max_depth=max_depth, rng=rng, erc_low=erc_low, erc_high=erc_high)
    chosen = rng.choice(consts)
    chosen.const_val += rng.gauss(0, erc_mutation_std)
    chosen.const_val = max(erc_low, min(erc_high, chosen.const_val))
    return child


# ─── ECLiPSe serialization ────────────────────────────────────────────────────


def tree_to_ecl_expr(node: Node, constants: dict = None) -> str:
    """
    Convert a GP tree to an ECLiPSe arithmetic expression string suitable
    for use inside `is/2`.  Feature terminals map to Prolog variables
    Deg / Sat / Dom.  Graph-level terminals (deg_range, deg_std) are substituted
    with their numeric values when `constants` is provided; otherwise they emit
    Prolog variables DegRange / DegStd (which must be bound by the caller).
    protected_div uses max(0.001, abs(B)) as the denominator.
    """
    if constants and node.op in constants:
        return f"{constants[node.op]:.6f}"
    if node.op == "deg":
        return "Deg"
    if node.op == "sat":
        return "Sat"
    if node.op == "dom":
        return "Dom"
    if node.op == "deg_range":
        return "DegRange"
    if node.op == "deg_std":
        return "DegStd"
    if node.op == "__const__":
        return f"{node.const_val:.6f}"
    if node.op == "if_gt":
        raise ValueError("if_gt cannot be inlined into is/2; use generate_ecl_solver which calls _tree_to_ecl_stmts")

    a = tree_to_ecl_expr(node.children[0], constants)
    b = tree_to_ecl_expr(node.children[1], constants)

    if node.op == "add":
        return f"({a} + {b})"
    if node.op == "sub":
        return f"({a} - {b})"
    if node.op == "mul":
        return f"({a} * {b})"
    if node.op == "protected_div":
        return f"({a} / max(0.001, abs({b})))"
    if node.op == "max2":
        return f"max({a}, {b})"
    if node.op == "min2":
        return f"min({a}, {b})"
    raise ValueError(f"Unknown op: {node.op}")


def _tree_to_ecl_stmts(
    node: Node, constants: dict, counter: list
) -> tuple[list[str], str]:
    """
    Recursively convert a GP tree to (pre_stmts, expr_str) where pre_stmts are
    Prolog goals that must execute before the final `Score is expr_str` goal.
    Binary ops produce no pre_stmts; if_gt produces a conditional goal and a
    fresh TmpN variable that stands in for its value in the parent expression.
    """
    if constants and node.op in constants:
        return [], f"{constants[node.op]:.6f}"
    if node.op in ("deg", "sat", "dom", "deg_range", "deg_std", "__const__"):
        return [], tree_to_ecl_expr(node, constants)
    if node.op == "if_gt":
        a, b, c, d = node.children
        sa, ea = _tree_to_ecl_stmts(a, constants, counter)
        sb, eb = _tree_to_ecl_stmts(b, constants, counter)
        sc, ec = _tree_to_ecl_stmts(c, constants, counter)
        sd, ed = _tree_to_ecl_stmts(d, constants, counter)
        tmp = f"IfGtTmp{counter[0]}"
        counter[0] += 1
        cond = f"({ea} > {eb} -> {tmp} is {ec} ; {tmp} is {ed})"
        return sa + sb + sc + sd + [cond], tmp
    # binary ops
    sa, ea = _tree_to_ecl_stmts(node.children[0], constants, counter)
    sb, eb = _tree_to_ecl_stmts(node.children[1], constants, counter)
    if node.op == "add":
        expr = f"({ea} + {eb})"
    elif node.op == "sub":
        expr = f"({ea} - {eb})"
    elif node.op == "mul":
        expr = f"({ea} * {eb})"
    elif node.op == "protected_div":
        expr = f"({ea} / max(0.001, abs({eb})))"
    elif node.op == "max2":
        expr = f"max({ea}, {eb})"
    elif node.op == "min2":
        expr = f"min({ea}, {eb})"
    else:
        raise ValueError(f"Unknown op: {node.op}")
    return sa + sb, expr


_GP_SELECT_TEMPLATE = """\

% ─── GP-evolved selection heuristic (Individual #{rank}) ─────────────────────
% Python repr: {tree_repr}

gp_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, BestVertex) :-
    maplist(gp_vertex_score(AdjList, AssignedColors, ColorVarStructs), Uncolored, Scores),
    pairs_keys_values(ScorePairs, Scores, Uncolored),
    max_member(_-BestVertex, ScorePairs).

gp_vertex_score(AdjList, AssignedColors, ColorVarStructs, V, Score) :-
    degree(V, AdjList, Deg0),
    saturation(V, AdjList, AssignedColors, Sat0),
    domain_size(ColorVarStructs, V, Dom0),
    Deg is float(Deg0), Sat is float(Sat0), Dom is float(Dom0),
    {body}
"""


def generate_ecl_solver(
    tree: Node,
    template_path: str,
    output_path: str,
    rank: int = 1,
    graph_constants: dict = None,
):
    """
    Write a complete ECLiPSe solver file derived from template_path but with
    dsatur_select replaced by a GP-evolved gp_select predicate.

    graph_constants: optional dict mapping terminal names to per-graph float
    values (e.g. {"deg_range": 8.0, "deg_std": 2.34}).  When provided, these
    are baked directly into the arithmetic expression so no unbound Prolog
    variables remain.  Required whenever the tree uses deg_range or deg_std.
    """
    stmts, expr = _tree_to_ecl_stmts(tree, graph_constants or {}, [0])
    if stmts:
        body = ",\n    ".join(stmts) + f",\n    Score is {expr}."
    else:
        body = f"Score is {expr}."
    gp_block = _GP_SELECT_TEMPLATE.format(
        rank=rank,
        tree_repr=repr(tree),
        body=body,
    )

    with open(template_path) as f:
        source = f.read()

    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "gp_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError("Could not find dsatur_select call site in template — patch failed")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(gp_block)


_FF_BLOCK = """\

% ─── first_fail selection heuristic ─────────────────────────────────────────
% Select uncolored vertex with smallest domain; break ties by largest degree.

ff_select(Uncolored, AdjList, _AssignedColors, ColorVarStructs, BestVertex) :-
    maplist(ff_vertex_score(AdjList, ColorVarStructs), Uncolored, Scores),
    pairs_keys_values(ScorePairs, Scores, Uncolored),
    max_member(_-BestVertex, ScorePairs).

ff_vertex_score(AdjList, ColorVarStructs, V, Score) :-
    domain_size(ColorVarStructs, V, Dom),
    degree(V, AdjList, Deg),
    Score is -Dom * 1000 + Deg.
"""

# ff_select with no AssignedColors argument (trace variant uses ColorVarStructs directly)
_FF_TRACE_BLOCK = """\

% ─── first_fail selection heuristic (trace variant) ─────────────────────────
% Select uncolored vertex with smallest domain; break ties by largest degree.
% Signature matches search_ff which passes ColorVarStructs as third argument.

ff_select(Uncolored, AdjList, ColorVarStructs, BestVertex) :-
    maplist(ff_vertex_score(AdjList, ColorVarStructs), Uncolored, Scores),
    pairs_keys_values(ScorePairs, Scores, Uncolored),
    max_member(_-BestVertex, ScorePairs).

ff_vertex_score(AdjList, ColorVarStructs, V, Score) :-
    domain_size(ColorVarStructs, V, Dom),
    degree(V, AdjList, Deg),
    Score is -Dom * 1000 + Deg.
"""


_IDO_BLOCK = """\

% ─── IDO (Incidence Degree Ordering) selection ───────────────────────────────
% Select vertex with the most already-colored neighbors; break ties by degree.
% Simpler than DSATUR: counts colored neighbors (not distinct colors used).
% Reference: Brelaz (1979); IDO is the precursor saturation is derived from.

ido_select(Uncolored, AdjList, _AssignedColors, _ColorVarStructs, BestVertex) :-
    maplist(ido_vertex_score(AdjList, Uncolored), Uncolored, Scores),
    pairs_keys_values(ScorePairs, Scores, Uncolored),
    max_member(_-BestVertex, ScorePairs).

ido_vertex_score(AdjList, Uncolored, V, Score) :-
    member(adj(V, Nbrs), AdjList),
    length(Nbrs, Deg),
    include(ido_is_uncolored(Uncolored), Nbrs, UncoloredNbrs),
    length(UncoloredNbrs, UncoloredCount),
    ColoredCount is Deg - UncoloredCount,
    Score is ColoredCount * 1000 + Deg.

ido_is_uncolored(Uncolored, X) :- member(X, Uncolored).
"""

_HYBRID_DSATUR_BLOCK = """\

% ─── Hybrid DSATUR+IDO selection ─────────────────────────────────────────────
% DSATUR primary signal (max saturation) + IDO tie-breaking (max colored neighbors).
% On regular graphs, saturation ties are broken by colored_neighbors_count rather
% than static degree — the key weakness of standard DSATUR on regular graphs.

hybrid_select(Uncolored, AdjList, AssignedColors, _ColorVarStructs, BestVertex) :-
    maplist(hybrid_score(AdjList, AssignedColors, Uncolored), Uncolored, Scores),
    pairs_keys_values(ScorePairs, Scores, Uncolored),
    max_member(_-BestVertex, ScorePairs).

hybrid_score(AdjList, AssignedColors, Uncolored, V, Score) :-
    saturation(V, AdjList, AssignedColors, Sat),
    member(adj(V, Nbrs), AdjList),
    length(Nbrs, Deg),
    include(hybrid_is_uncolored(Uncolored), Nbrs, UncoloredNbrs),
    length(UncoloredNbrs, UncoloredCount),
    ColoredCount is Deg - UncoloredCount,
    Score is Sat * 1000000 + ColoredCount * 1000 + Deg.

hybrid_is_uncolored(Uncolored, X) :- member(X, Uncolored).
"""

_RES_DSATUR_BLOCK = """\

% ─── Residual DSATUR selection ───────────────────────────────────────────────
% DSATUR with residual degree (degree in the subgraph induced by remaining
% uncolored vertices) as tie-breaker, instead of static degree.
% Addresses the static-vs-residual degree approximation in standard DSATUR.

res_dsatur_select(Uncolored, AdjList, AssignedColors, _ColorVarStructs, BestVertex) :-
    maplist(res_dsatur_score(AdjList, AssignedColors, Uncolored), Uncolored, Scores),
    pairs_keys_values(ScorePairs, Scores, Uncolored),
    max_member(_-BestVertex, ScorePairs).

res_dsatur_score(AdjList, AssignedColors, Uncolored, V, Score) :-
    saturation(V, AdjList, AssignedColors, Sat),
    member(adj(V, Nbrs), AdjList),
    include(res_is_uncolored(Uncolored), Nbrs, UncoloredNbrs),
    length(UncoloredNbrs, ResDeg),
    Score is Sat * 1000 + ResDeg.

res_is_uncolored(Uncolored, X) :- member(X, Uncolored).
"""


def generate_ff_solver(template_path: str, output_path: str):
    """Write a first_fail variant of the solver (non-tracing)."""
    with open(template_path) as f:
        source = f.read()

    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "ff_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError("Could not find dsatur_select call site in template — patch failed")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(_FF_BLOCK)


def generate_ff_trace_solver(template_path: str, output_path: str):
    """
    Write a first_fail trace-enabled solver derived from solver_trace.ecl.

    Patches the trace template (which uses search_dsatur / dsatur_select) to
    use ff_select and renames the search predicate to search_ff so that both
    can coexist if needed.  The resulting file emits the same TRACE/BACKTRACK/
    RESULT protocol as solver_trace.ecl but selects vertices by first-fail.
    """
    with open(template_path) as f:
        source = f.read()

    # Replace the selection call inside search_dsatur.
    # ff_select in the trace variant takes (Uncolored, AdjList, ColorVarStructs, Chosen)
    # — no AssignedColors, because FF only needs domain sizes.
    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "ff_select(Uncolored, AdjList, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError(
            "Could not find dsatur_select call site in trace template — patch failed"
        )

    # Rename all occurrences of search_dsatur( to search_ff( so the predicate
    # and its recursive call and the solve_3color invocation all stay consistent.
    patched = patched.replace("search_dsatur(", "search_ff(")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(_FF_TRACE_BLOCK)


def generate_static_order_solver(vertex_order: list[int], template_path: str, output_path: str):
    """
    Write a solver that uses a fixed pre-computed vertex ordering.
    vertex_order: 1-indexed vertex IDs in the desired selection sequence.
    The solver picks the first vertex in the order list that is still uncolored.
    """
    order_str = "[" + ", ".join(str(v) for v in vertex_order) + "]"
    block = f"""
% ─── Static ordering selection ───────────────────────────────────────────────
% Pre-computed vertex order (e.g. from RLF or DBLAC).
static_order_select(Uncolored, _, _, _, BestVertex) :-
    member(BestVertex, {order_str}),
    member(BestVertex, Uncolored),
    !.
"""
    with open(template_path) as f:
        source = f.read()

    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "static_order_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError("Could not find dsatur_select call site in template — patch failed")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(block)


def generate_hybrid_dsatur_solver(template_path: str, output_path: str):
    """Write a hybrid DSATUR+IDO solver: sat primary, colored-neighbors tie-break."""
    with open(template_path) as f:
        source = f.read()

    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "hybrid_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError("Could not find dsatur_select call site in template — patch failed")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(_HYBRID_DSATUR_BLOCK)


def generate_ido_solver(template_path: str, output_path: str):
    """Write an IDO (Incidence Degree Ordering) variant of the solver."""
    with open(template_path) as f:
        source = f.read()

    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "ido_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError("Could not find dsatur_select call site in template — patch failed")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(_IDO_BLOCK)


def generate_residual_dsatur_solver(template_path: str, output_path: str):
    """Write a residual-degree DSATUR variant of the solver."""
    with open(template_path) as f:
        source = f.read()

    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "res_dsatur_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError("Could not find dsatur_select call site in template — patch failed")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(_RES_DSATUR_BLOCK)


def generate_sat_alpha_resdeg_solver(alpha: float, template_path: str, output_path: str):
    """
    Write a solver that scores vertices as sat + alpha * residual_deg.

    residual_deg is the number of still-uncolored neighbors — dynamic unlike
    static degree.  With positive alpha this is sat-primary with a fail-last
    residual tie-breaker (prefer more remaining neighbors); compare with
    res_dsatur which uses the same formula but with 1000× sat multiplier
    (making sat strictly primary).

    The alpha constant is embedded as an ECLiPSe float literal at generation time.
    """
    block = f"""
% ─── sat + alpha·residual_deg selection ──────────────────────────────────────
% Score = Sat + {alpha} * ResDeg where alpha is fixed at solver generation time.
% ResDeg = number of currently-uncolored neighbors (dynamic, varies during search).
% Compare: res_dsatur uses Sat*1000 + ResDeg (sat strictly primary, same features).

sar_select(Uncolored, AdjList, AssignedColors, _ColorVarStructs, BestVertex) :-
    maplist(sar_score(AdjList, AssignedColors, Uncolored), Uncolored, Scores),
    pairs_keys_values(ScorePairs, Scores, Uncolored),
    max_member(_-BestVertex, ScorePairs).

sar_score(AdjList, AssignedColors, Uncolored, V, Score) :-
    saturation(V, AdjList, AssignedColors, Sat),
    member(adj(V, Nbrs), AdjList),
    include(sar_is_uncolored(Uncolored), Nbrs, UncoloredNbrs),
    length(UncoloredNbrs, ResDeg),
    Score is Sat + {alpha} * ResDeg.

sar_is_uncolored(Uncolored, X) :- member(X, Uncolored).
"""
    with open(template_path) as f:
        source = f.read()

    patched = source.replace(
        "dsatur_select(Uncolored, AdjList, AssignedColors, Chosen),",
        "sar_select(Uncolored, AdjList, AssignedColors, ColorVarStructs, Chosen),",
    )
    if patched == source:
        raise RuntimeError("Could not find dsatur_select call site in template — patch failed")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(patched)
        f.write(block)
