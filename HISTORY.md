# Project History

## Goal

Use Genetic Programming (GP) to evolve a variable-ordering heuristic for graph
3-coloring that outperforms DSATUR when used inside an ECLiPSe constraint solver.
The heuristic is a symbolic expression over three vertex features — degree (`deg`),
saturation (`sat`), domain size (`dom`) — and replaces DSATUR's hand-crafted
selection rule at each branch point during search.

Success is measured in **backtrack count** on held-out graphs: fewer backtracks
means better search guidance.

---

## Architecture

| File | Role |
|---|---|
| `graph_gen.py` | Generates ER, random-regular, and planted-partition graphs |
| `trace_collector.py` | Runs ECLiPSe with DSATUR and records branch-point traces |
| `fitness.py` | Pure-Python fitness functions (no ECLiPSe calls) |
| `gp_tree.py` | GP node representation, operators, ECLiPSe serialisation |
| `gp_engine.py` | Main GP loop: initialisation, selection, variation, evaluation |
| `solver_trace.ecl` | ECLiPSe solver template with DSATUR and trace output |

The design follows a functional core / business logic separation: `fitness.py`
and `gp_tree.py` contain pure functions; `gp_engine.py` orchestrates them.

---

## Training corpus

50 graphs, n=30 vertices, generated as a balanced mix:
- **17 Erdős–Rényi (ER)** at the 3-col phase transition (edge ratio ≈ 2.35)
- **17 random-regular** (4-regular, near phase transition)
- **16 planted-partition** (stochastic block model, 3 communities, 4 difficulty levels)

DSATUR traces are collected for all graphs and stored in `data/traces_n30.json`.
The corpus is stored in `data/train_n30.json`.

---

## Experiment 1 — Baseline GP run (seed=42, 200 generations)

**Hyperparameters:** POP=100, GENS=200, tournament_k=5, crossover=70%,
subtree_mut=20%, erc_mut=10%, MAX_DEPTH=4.

**Fitness function (v1):** `ranking_accuracy` — at each branch point, check
whether the GP tree scores the chosen vertex higher than the mean of unchosen
candidates (for good decisions) or lower (for bad decisions). Averaged equally
between good and bad accuracy across all branch points.

**Results:**

| Metric | Value |
|---|---|
| Final best fitness | 0.8752 |
| Plateau generation | ~30 (170 generations wasted) |
| Best tree size | 95 nodes |

Held-out evaluation on **10 ER graphs** only (design flaw — see below):

| Method | Mean BT | Median BT |
|---|---|---|
| DSATUR | 5.4 | 4 |
| first_fail | 5.4 | 4 |
| GP #1 | 166.7 | 136 |
| GP #2 | 166.7 | 136 |
| GP #3 | 165.2 | 136 |

**The GP performed ~30× worse than DSATUR in actual backtracks.**

---

## Diagnosis

Two root causes were identified:

### 1. Fitness–objective misalignment

`ranking_accuracy` trains GP to *mimic DSATUR on good decisions* and *disagree
at bad decisions*. But a bad DSATUR decision does not mean any other vertex is
better — the GP had no signal about which alternative was correct. It learned to
game the ranking metric without actually reducing backtracks.

### 2. Branch-point imbalance across graph types (generalisation failure)

The training corpus is mixed, but branch-point counts are highly uneven:

| Type | Graphs | Branch points | % of total | Mean backtracks |
|---|---|---|---|---|
| random-regular | 17 | 540 | 49% | 1.8 |
| planted-partition | 16 | 323 | 29% | 8.9 |
| ER | 17 | 232 | 21% | 8.4 |

Random-regular graphs contribute **49% of all branch points** yet have the
fewest backtracks (easiest type). The original fitness weights branch points
uniformly, so the GP was predominantly shaped by regular-graph behaviour —
learning an expression that degenerates when tested on ER or planted-partition
graphs where the heuristic actually matters.

Additionally, `deg` is **constant across all vertices** in regular graphs
(every vertex has degree 4), making it a useless feature there. Any evolved
expression that relies on `deg` for discrimination will behave as a constant
function on regular graphs.

---

## Changes made (2026-03-30)

### Stratified fitness (`fitness.py`)

Added two new functions:

- `per_type_ranking_accuracy(tree, traces)` — computes ranking accuracy
  separately for each `graph_type`, returning a `dict[str, float]`.
- `stratified_ranking_accuracy(tree, traces)` — computes per-type accuracy
  then **averages equally across types**, preventing high-branch-point types
  from dominating. This is now the primary fitness used in GP evolution.

### Graph type tracking (`trace_collector.py`)

Added `graph_type: Optional[str]` field to `GraphTrace`. Populated by
`collect_traces` from the corpus dict. `load_traces` is backward-compatible
(defaults to `None` for old files). `load_fitness_corpus` backfills
`graph_type` from `train_n30.json` when loading older trace files.

### Per-type stats during training (`gp_engine.py`)

Each generation now records `per_type_fitness` (dict) in `gp_stats.json` for
the best individual, enabling post-hoc analysis of which graph type drove
improvement or stalled.

### Mixed held-out evaluation (`gp_engine.py`)

`evaluate_on_held_out` now generates 12 held-out graphs (4 ER + 4 regular + 4
planted-partition) via `gen_mixed_corpus` instead of 10 ER-only graphs.
`_print_comparison` now shows per-type mean backtrack counts alongside the
overall mean/median, making generalisation visible at a glance.

---

---

## Experiment 2 — Stratified fitness re-run (seed=42, 200 generations)

**Hyperparameters:** POP=150, GENS=200, tournament_k=3, crossover=70%,
subtree_mut=20%, erc_mut=10%, MAX_DEPTH=4.

Changes from Experiment 1: stratified fitness (`stratified_ranking_accuracy`
averages equally across graph types), TOURNAMENT_K reduced 5→3 (less selection
pressure to delay convergence), POP_SIZE increased 100→150.

**Results on 12 held-out graphs (4 ER + 4 regular + 4 planted-partition, n=30):**

| Method | Mean BT | Median BT | Timeouts | ER | planted_partition | regular |
|---|---|---|---|---|---|---|
| dsatur | 5.6 | 4 | 0 | 4.0 | 8.5 | 4.2 |
| first_fail | 5.6 | 4 | 0 | 4.0 | 8.5 | 4.2 |
| **gp_1** | **4.2** | **4** | **0** | 7.0 | 5.5 | 0.2 |
| gp_2 | 8.1 | 4 | 0 | 7.0 | 13.0 | 4.2 |
| gp_3 | 8.1 | 4 | 0 | 7.0 | 13.0 | 4.2 |

**GP #1 beats DSATUR overall for the first time: 4.2 vs 5.6 mean backtracks (−25%).**

### Per-type breakdown

- **Regular graphs**: GP #1 near-perfect at 0.2 BT vs DSATUR's 4.2 — massive
  win, the evolved expression exploits `sat`/`dom` effectively where `deg` is
  uninformative.
- **Planted-partition**: GP #1 improves significantly (5.5 vs 8.5).
- **ER graphs**: GP #1 regresses (7.0 vs 4.0) — the stratified fitness did not
  overfit to regular graphs anymore, but ER generalisation is still weak.
  DSATUR's hand-crafted saturation rule remains hard to beat on ER at the phase
  transition.

GP #2 and #3 are substantially worse overall (8.1), suggesting the top of the
fitness landscape is narrow and the population had converged — only the single
best individual transferred well.

---

## Next steps / open questions

- **ER generalisation**: GP #1 is still worse on ER graphs (7.0 vs 4.0). The
  stratified fitness weights all types equally, but ER branch-points may need
  explicit up-weighting or a separate ER-only fitness component.
- **Direct backtrack fitness**: evaluate GP individuals by running them in
  ECLiPSe on a small training set and counting actual backtracks. This is
  slower but directly optimises the objective. Could be used for a final local
  search on the top-k individuals found by the fast surrogate fitness.
- **Parsimony pressure**: if tree bloat returns, adding a small size penalty
  (e.g. `−0.001 × size`) may reduce overfitting.
- **Diversity / premature convergence**: only GP #1 is useful; GP #2 and #3
  converged to the same poor local optimum. Consider island models or
  explicit diversity pressure to maintain multiple viable lineages.
