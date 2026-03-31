import random
import json
from pathlib import Path


PHASE_TRANSITION_RATIO = 2.35
REGULAR_DEGREE = 4          # k for random regular graphs; near 3-col phase transition
REGULAR_MAX_ATTEMPTS = 2000  # configuration-model rejection attempts

# Planted partition difficulty levels.
# Each tuple is (p_in, p_out) calibrated so that
#   (1/3)*p_in + (2/3)*p_out ≈ 0.161
# matching ER's overall edge density at n=30, edge_ratio=2.35.
_PP_LEVELS = [
    (0.02, 0.233),   # easy:        strong community signal
    (0.07, 0.211),   # medium-easy
    (0.12, 0.182),   # medium-hard
    (0.16, 0.162),   # hard:        near-uniform (ER-like)
]


# ─── Erdős–Rényi ──────────────────────────────────────────────────────────────

def gen_erdos_renyi_graph(n_vertices: int, edge_ratio: float = PHASE_TRANSITION_RATIO, seed: int = None) -> dict:
    """
    Generate an Erdős-Rényi random graph G(n, m) with m = floor(edge_ratio * n) edges.
    """
    rng = random.Random(seed)
    n_edges = int(edge_ratio * n_vertices)
    all_possible_edges = [(u, v) for u in range(n_vertices) for v in range(u + 1, n_vertices)]

    if n_edges > len(all_possible_edges):
        raise ValueError(f"Requested {n_edges} edges but only {len(all_possible_edges)} possible for n={n_vertices}")

    sampled_edges = rng.sample(all_possible_edges, n_edges)

    adj = {v: set() for v in range(n_vertices)}
    for u, v in sampled_edges:
        adj[u].add(v)
        adj[v].add(u)

    return {
        "n_vertices": n_vertices,
        "n_edges": n_edges,
        "edge_ratio": round(n_edges / n_vertices, 4),
        "graph_type": "er",
        "seed": seed,
        "edges": sampled_edges,
        "adj": {v: sorted(nbrs) for v, nbrs in adj.items()},
    }


# ─── Random regular ───────────────────────────────────────────────────────────

def gen_random_regular_graph(n_vertices: int, degree: int = REGULAR_DEGREE, seed: int = None) -> dict:
    """
    Generate a uniformly random k-regular simple graph via the configuration model
    with rejection sampling.  Degree removes degree as a discriminating feature,
    creating a sharper phase-transition test for sat/dom-based heuristics.
    """
    if (n_vertices * degree) % 2 != 0:
        raise ValueError("n_vertices * degree must be even")

    rng = random.Random(seed)

    for attempt in range(REGULAR_MAX_ATTEMPTS):
        stubs = list(range(n_vertices)) * degree
        rng.shuffle(stubs)
        adj = {v: set() for v in range(n_vertices)}
        edges = []
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or v in adj[u]:
                ok = False
                break
            adj[u].add(v)
            adj[v].add(u)
            edges.append((min(u, v), max(u, v)))
        if ok:
            return {
                "n_vertices": n_vertices,
                "n_edges": len(edges),
                "edge_ratio": round(len(edges) / n_vertices, 4),
                "graph_type": "regular",
                "regular_degree": degree,
                "seed": seed,
                "edges": edges,
                "adj": {v: sorted(nbrs) for v, nbrs in adj.items()},
            }

    raise RuntimeError(
        f"Configuration model failed after {REGULAR_MAX_ATTEMPTS} attempts "
        f"for {degree}-regular graph on {n_vertices} vertices"
    )


# ─── Planted partition (stochastic block model) ───────────────────────────────

def gen_planted_partition_graph(
    n_vertices: int,
    n_communities: int = 3,
    p_in: float = 0.07,
    p_out: float = 0.211,
    seed: int = None,
) -> dict:
    """
    Generate a planted-partition graph (stochastic block model).

    Vertices are divided evenly into n_communities groups.  Each pair of
    vertices is connected with probability p_in (same community) or p_out
    (different community).  p_in < p_out produces graphs where communities
    correspond to natural color classes, giving a spectrum from trivially
    easy (large p_out/p_in) to hard (p_out ≈ p_in, near ER).

    Note: p_in > 0 means the planted partition is not a valid k-coloring;
    the constraint solver finds a valid coloring (if one exists) regardless.
    """
    rng = random.Random(seed)

    community = [i % n_communities for i in range(n_vertices)]
    rng.shuffle(community)

    adj = {v: set() for v in range(n_vertices)}
    edges = []
    for u in range(n_vertices):
        for v in range(u + 1, n_vertices):
            p = p_in if community[u] == community[v] else p_out
            if rng.random() < p:
                edges.append((u, v))
                adj[u].add(v)
                adj[v].add(u)

    return {
        "n_vertices": n_vertices,
        "n_edges": len(edges),
        "edge_ratio": round(len(edges) / n_vertices, 4),
        "graph_type": "planted_partition",
        "n_communities": n_communities,
        "p_in": p_in,
        "p_out": p_out,
        "communities": community,
        "seed": seed,
        "edges": edges,
        "adj": {v: sorted(nbrs) for v, nbrs in adj.items()},
    }


# ─── Mixed corpus ─────────────────────────────────────────────────────────────

def gen_mixed_corpus(n_vertices: int, n_graphs: int, base_seed: int = 42) -> list[dict]:
    """
    Generate a balanced mix of ER, random regular, and planted partition graphs.

    Roughly one-third each.  Planted partition instances cycle through four
    difficulty levels (easy → hard) so the corpus spans the full spectrum.

    Using a local RNG per generator (seeded by base_seed + type-specific
    offset) keeps the three streams independent.
    """
    per_type, remainder = divmod(n_graphs, 3)
    counts = [per_type + (1 if i < remainder else 0) for i in range(3)]

    corpus = []

    for i in range(counts[0]):
        corpus.append(gen_erdos_renyi_graph(n_vertices, seed=base_seed + i))

    for i in range(counts[1]):
        corpus.append(gen_random_regular_graph(n_vertices, seed=base_seed + 1000 + i))

    for i in range(counts[2]):
        p_in, p_out = _PP_LEVELS[i % len(_PP_LEVELS)]
        corpus.append(gen_planted_partition_graph(
            n_vertices, n_communities=3, p_in=p_in, p_out=p_out,
            seed=base_seed + 2000 + i,
        ))

    return corpus


# ─── Serialization helpers ────────────────────────────────────────────────────

def save_corpus(corpus: list[dict], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(corpus, f, indent=2)


def load_corpus(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def graph_to_eclipse_terms(graph: dict) -> str:
    """
    Serialize graph edges as a Prolog list of edge/2 terms.
    Vertices are 1-indexed for ECLiPSe convention.
    """
    edge_terms = ", ".join(f"e({u+1},{v+1})" for u, v in graph["edges"])
    return f"[{edge_terms}]"


# ─── Smoke test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    corpus = gen_mixed_corpus(n_vertices=30, n_graphs=50, base_seed=42)
    save_corpus(corpus, "data/train_n30.json")

    by_type: dict[str, list] = {}
    for g in corpus:
        by_type.setdefault(g["graph_type"], []).append(g["n_edges"])
    for t, edges in by_type.items():
        print(f"  {t:20s}: {len(edges):2d} graphs, "
              f"edges {min(edges)}–{max(edges)}, mean {sum(edges)/len(edges):.1f}")
