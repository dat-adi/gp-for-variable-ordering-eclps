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

### Current layout (post-restructure, 2026-04-10)

**Functional core** — pure functions, no subprocess or file I/O in the main paths:

| File | Role |
|---|---|
| `src/graph_gen.py` | Graph generation: ER, random-regular, planted-partition |
| `src/gp_tree.py` | Node dataclass, operators, ECLiPSe codegen, `to_dict`/`from_dict` |
| `src/fitness.py` | Pairwise BT-weighted stratified ranking accuracy |
| `src/config.py` | Config dataclasses loaded from `config.yaml` |

**Business logic** — orchestration and I/O:

| File | Role |
|---|---|
| `src/solver.py` | All ECLiPSe calls: trace collection, tree/baseline execution |
| `train.py` | GP evolution loop; saves models + experiment artifacts |
| `evaluate.py` | Load model JSON → run 60-graph holdout, print rich stats |
| `collect_traces.py` | Stage 1 entry point: generate corpus and DSATUR traces |
| `gen_holdout.py` | Pre-generate the holdout benchmark once |
| `solver_trace.ecl` | ECLiPSe solver template with DSATUR and trace output |

**Config and data:**

| Path | Content |
|---|---|
| `config.yaml` | Single source of truth: all hyperparameters |
| `data/corpus/` | `train_n30.json` (graphs) + `traces_n30.json` (DSATUR traces) |
| `data/holdout/` | `n30.json` — 60 pre-generated held-out graphs (20 per type) |
| `data/scratch/` | Transient ECLiPSe solver files (not tracked) |
| `experiments/exp_NNN/` | Config snapshot + `gp_stats.json` per run |
| `models/` | Serialized Node trees (`exp_NNN_rankK.json`) — primary artifact |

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

## Changes made (2026-04-09)

### Actor-critic correction (`gp_engine.py`)

Motivation from instructor feedback: the GP is already structured as an
evolution strategy (population = actor, mutation/recombination = policy update)
but the critic signal was purely surrogate-based (DSATUR trace imitation).
Introducing a periodic direct BT evaluation closes the gap between the proxy
fitness and the actual objective.

Two new functions added to `gp_engine.py`:

- `_bt_eval_individual(tree, bt_corpus)` — runs a GP tree as an ECLiPSe solver
  on a small fixed corpus and returns the weighted mean BT count (ER and
  planted-partition graphs weighted 2×, consistent with `direct_backtrack_selection`).
- `_critic_correction(islands, island_fitnesses, traces, bt_corpus)` — collects
  up to `BT_TOP_K_PER_ISLAND` unique top-surrogate candidates per island,
  evaluates each with real ECLiPSe BT counts, and injects the `BT_INJECT_N`
  best (fewest BT) into every island by replacing each island's worst-surrogate
  individual.

Wired into `evolve()`:
- A 6-graph critic corpus is generated once at startup (seed 7777, distinct from
  train/42, val/8888, held-out/9999).
- `_critic_correction` runs at every migration event (every 20 generations),
  immediately after migration — 10 correction steps over 200 generations.
- The critic result (`critic_best_bt`) is stored in `gp_stats.json` for every
  generation; non-null only at generations following a correction step.

New hyperparameters: `BT_CORPUS_SEED=7777`, `BT_CORPUS_SIZE=6`,
`BT_TOP_K_PER_ISLAND=3`, `BT_INJECT_N=1`.

**Cost:** ~9 candidates × 6 graphs × 10 events ≈ 540 additional ECLiPSe calls
per run (on top of the existing surrogate evaluations).

---

---

## Experiment 3 — Actor-critic regression + fix (2026-04-09)

**Results after adding actor-critic (Experiment 2 → broken run):**

| Method | Mean BT | Median BT | Timeouts | ER | planted_partition | regular |
|---|---|---|---|---|---|---|
| dsatur | 5.6 | 4 | 0 | 4.0 | 8.5 | 4.2 |
| gp_1 | 26.0 | 28 | 0 | 41.5 | 34.0 | 2.5 |
| gp_2 | 26.0 | 28 | 0 | 41.5 | 34.0 | 2.5 |
| gp_3 | 26.0 | 28 | 0 | 41.5 | 34.0 | 2.5 |

**Root cause:** all three GP individuals produced identical scores because
`_critic_correction` was injecting the global BT-best individual into
**every island** at every migration event. After 10 such correction steps
(200 gens / 20 interval), all 3 islands converged to the same tree.
The 6-graph critic corpus (seed 7777) is too small to be representative —
a single tree could overfit those 6 graphs while generalising poorly to ER
and planted-partition (41.5 and 34.0 vs 7.0 and 5.5 in Exp 2).

**Fix:** `_critic_correction` now evaluates each island's top-k candidates
independently and injects back into **that island only**. Cross-island
injection is removed entirely. Each island gets its own locally-BT-best
individual, preserving the diversity that the island model was designed to
maintain.

That fix was insufficient — the next run still showed all three GP individuals
with identical scores (26.0 BT). Post-mortem via `gp_stats.json` revealed two
further bugs:

---

## Diagnosis: two further bugs found (2026-04-09)

### Bug 1 — Shared RNG destroys island independence

`evolve()` passed the **same `rng` object** to `_evolve_island` for all three
islands:

```python
# before fix — shared rng
islands[isl_idx], ... = _evolve_island(..., rng)
```

Because `random.Random` is stateful, island 0's crossovers and mutations
consumed numbers that would have gone to island 1, making all islands
deterministically correlated. In `gp_stats.json`, island bests were
`[0.7747, 0.7747, 0.7747]` at generation 20 — identical after the very
first migration — confirming they had evolved in lockstep, not independently.

**Fix:** each island now gets its own `random.Random(seed + i + 1)` seeded
from the global seed, giving truly independent evolution.

### Bug 2 — Critic-injected individual eliminated before next correction

The critic found a BT=16 tree at gen 19's migration, injected it, but by
gen 39 the best critic candidate was BT=34.6. The injected tree's surrogate
fitness (computed via `_penalized_fitness`) was lower than the dominant tree
already in the island, so tournament selection eliminated it within a few
generations — before the next critic correction could build on it.

`gp_stats.json` shows the critic's best BT stabilised at 34.6 from gen 40
onward, never recovering the gen-20 result of 16.0.

**Fix:** when injecting a BT-good individual, assign it the island's current
best surrogate fitness rather than its actual (likely lower) surrogate value.
This shields it from elimination through at least one full generation cycle.

### Also: critic corpus too small (6 → 18 graphs)

A 6-graph corpus has high variance. The same-graph-type balance that drives
the held-out result is not guaranteed with 6 samples.

**Fix:** `BT_CORPUS_SIZE` increased from 6 to 18 (6 per graph type).

---

## Changes made (2026-04-09, round 2)

| Change | Location |
|---|---|
| Per-island `island_rngs[i]` replacing shared `rng` | `evolve()` in `gp_engine.py` |
| Critic injection uses `island_best_fit` instead of `_penalized_fitness` | `_critic_correction()` |
| `BT_CORPUS_SIZE` 6 → 18 | hyperparameters in `gp_engine.py` |

---

## Experiment 4 — Regression with fixed actor-critic (2026-04-09)

**Results (N_GENERATIONS=100, all-to-all migration, critic injection with island_best_fit=max):**

| Method | Mean BT | Median BT | Timeouts | ER | planted_partition | regular |
|---|---|---|---|---|---|---|
| dsatur | 5.6 | 4 | 0 | 4.0 | 8.5 | 4.2 |
| gp_1 | 17.8 | 25 | 0 | 27.2 | 22.0 | 4.0 |
| gp_2 | 17.8 | 25 | 0 | 27.2 | 22.0 | 4.0 |
| gp_3 | 17.8 | 25 | 0 | 27.2 | 22.0 | 4.0 |

All three GP individuals produce **identical** BT scores — a clear sign that
population converged to a single tree despite the Exp 3 bug fixes.  Two
remaining convergence bugs were identified:

### Bug 3 — All-to-all migration still collapses diversity

The previous migration sent the best of **each** island into **every other**
island.  With 3 islands and 5 migration events over 100 generations, any
island that temporarily dominates (e.g. after a lucky critic injection)
rapidly clones itself into all others.  After just 2–3 events all islands
share the same best tree.

**Fix:** Changed to **ring topology** — island *i* sends its best only to
island *(i+1) mod N*.  Each migration event is now a single hop; a good
individual must propagate through the ring over multiple events, giving the
other islands time to develop distinct lineages.  Also increased
`MIGRATION_INTERVAL` 20 → 25 to further slow spread.

### Bug 4 — Critic injection with `island_best_fit = max(fits)` causes immediate domination

Assigning the critic-injected tree the **maximum** surrogate fitness of its
island means tournament selection almost always picks it.  Within one
generation the injected tree fills the island via elitism + selection, then
the ring migration spreads it further.  The per-island injection introduced
in Exp 3 was correct in intent but wrong in implementation.

**Fix:** Injected tree receives the island **mean** surrogate fitness.  It
survives selection pressure (above the worst) without becoming the instant
tournament winner.

### Bug 5 — `direct_backtrack_selection` not deduplicating

After convergence, the flattened population of 150 individuals contains many
clones.  The top-20 by surrogate fitness were all the same tree, so the
top-3 by BT were also identical — masking the severity of convergence.

**Fix:** Added repr-based deduplication in `direct_backtrack_selection`
before evaluation.  A log line reports how many duplicates were removed.

### Also: N_GENERATIONS 100 → 200

Reduced to 100 during actor-critic development; restored to 200 to match the
Exp 2 run that produced gp_1 = 4.2 mean BT.

---

## Changes made (2026-04-09, round 3)

| Change | Location |
|---|---|
| Migration topology: all-to-all → ring (island i → i+1 mod N) | `evolve()` in `gp_engine.py` |
| `MIGRATION_INTERVAL` 20 → 25 | hyperparameters in `gp_engine.py` |
| Critic injection fitness: `max(fits)` → `mean(fits)` | `_critic_correction()` |
| Repr-based dedup in `direct_backtrack_selection` | `direct_backtrack_selection()` |
| `N_GENERATIONS` 100 → 200 | hyperparameters in `gp_engine.py` |

---

## Experiment 5 — Island model + actor-critic (2026-04-10)

**Hyperparameters:** POP=150, GENS=200, tournament_k=3, N_ISLANDS=3,
MIGRATION_INTERVAL=25 (ring topology), BT_CORPUS_SIZE=18, BT_TOP_K_PER_ISLAND=3,
BT_INJECT_N=1, critic injection fitness=`island_mean_fit`.

**Results on 12 held-out graphs:**

| Method | Mean BT | Median BT | Timeouts | ER | planted_partition | regular |
|---|---|---|---|---|---|---|
| dsatur | 5.6 | 4 | 0 | 4.0 | 8.5 | 4.2 |
| gp_1 | 26.2 | 31 | 0 | 40.0 | 34.8 | 4.0 |
| gp_2 | 26.2 | 31 | 0 | 40.0 | 34.8 | 4.0 |
| gp_3 | 26.2 | 31 | 0 | 40.0 | 34.8 | 4.0 |

All three GP individuals produce identical BT scores. GP is 5× worse overall,
10× worse on ER.

### Diagnosis: critic-injected individuals die under tournament selection

`gp_stats.json` reveals the key problem:

- **Gen 25 (first critic step):** `critic_best_bt = 5.87` — nearly matching
  DSATUR's 5.6! An excellent individual was found.
- **Gen 200 (final):** `critic_best_bt = 31.4` — massive regression.

The critic found an excellent tree early but **it was eliminated**.  With
`island_mean_fit ≈ 0.63` assigned to the injected individual vs the island
best at `≈ 0.77`, tournament selection (k=3) picks the injected individual
only ~15% of the time.  Within a few generations it is replaced by the
dominant clone, and by gen 50 the best tree structure is fixed for the rest of
evolution.

The fix history here has oscillated:

| Attempt | Injection fitness | Outcome |
|---|---|---|
| Exp 3 Bug 2 fix | `_penalized_fitness(ind, traces)` | Eliminated quickly (actual fitness lower than dominant tree) |
| Exp 4 Bug 4 fix | `max(fits)` (island best) | Instant domination → island collapse |
| Exp 5 (current) | `mean(fits)` | Too weak, eliminated in a few gens |

The Exp 3 failure with `_penalized_fitness` pre-dates the RNG and ring-topology
fixes.  With both bugs now fixed, the islands are genuinely independent — a
BT-optimal individual can spread within one island without collapsing the others
via ring migration.  Trying `_penalized_fitness` again in this corrected setting
is the natural next step.

---

## Changes made (2026-04-10)

| Change | Motivation |
|---|---|
| Critic injection: `island_mean_fit` → `_penalized_fitness(ind, traces)` | Let the BT-optimal individual compete on its actual surrogate merits; ring topology + per-island injection prevents cross-island collapse |
| `BT_TOP_K_PER_ISLAND` 3 → 5 | Wider candidate pool for the critic; more likely to find a tree with both good surrogate and good BT |

---

## Diagnosis: actor-critic consistently counterproductive (2026-04-10)

The pattern across Exp 3–5 is unambiguous: every experiment with actor-critic
is worse than Exp 2 without it (4.2 BT).  Three different injection fitness
schemes (penalized, max, mean, penalized again) all failed.  Root causes:

1. **BT signal on 18 graphs is too noisy** — a 5-graph subsample of ER at the
   phase transition can swing weighted-mean BT by 10+.  The critic is selecting
   for lucky instances, not genuinely better trees.

2. **Any injection mechanism causes convergence** — there is no injection fitness
   that threads the needle between "too strong → instant domination" and "too
   weak → eliminated before it matters."  This tension is structural: we are
   injecting an ECLiPSe-evaluated individual into a surrogate-fitness tournament
   where the scales are incommensurable.

3. **The surrogate fitness plateau is the real problem** — with binary
   ranking accuracy, the landscape saturates at gen ~30–50 and provides no
   further gradient.  The actor-critic was an attempt to rescue a stalled
   surrogate, but it introduces more noise than signal.

Additionally, the `ranking_accuracy` fitness used mean-comparison
(chosen vs mean of candidates), which loses the pairwise discrimination
between "ranked 1st" and "ranked 2nd."  Branch points were also weighted
uniformly, giving trivially-easy 0-backtrack graphs equal weight to
hard 40-backtrack graphs where heuristic quality actually matters.

---

## Changes made (2026-04-10, round 2)

### Remove actor-critic entirely (`gp_engine.py`)

`_critic_correction`, `_bt_eval_individual`, and all associated hyperparameters
(`BT_CORPUS_SEED`, `BT_CORPUS_SIZE`, `BT_TOP_K_PER_ISLAND`, `BT_INJECT_N`)
removed.  `direct_backtrack_selection` at the end of evolution is the correct
place for BT-based selection: large corpus (24 graphs), no injection, no
convergence pressure.

### Pairwise ranking fitness (`fitness.py`)

Replaced mean-comparison with fully pairwise comparison for both decision types:

- **Good decision**: for each candidate c, reward `chosen_score > c_score`
  (not `chosen_score > mean`). Gives N_candidates × signal density.
- **Bad decision**: for each candidate c, reward `c_score >= chosen_score`
  (not `mean >= chosen_score`). Symmetric with good direction; baseline ≈ 0.50.

New helper `_accumulate_branch_point(tree, bp, weight, cg, tg, cb, tb)`
encapsulates both directions, shared by `ranking_accuracy` and
`per_type_ranking_accuracy` (eliminates the old code duplication).

### Backtrack-weighted branch points (`fitness.py`)

Branch points now carry `weight = max(1.0, n_backtracks)` from their parent
graph.  A graph with 40 backtracks contributes 40× the signal of a trivially
easy 0-backtrack graph.  This directly aligns training pressure with the
objective: the GP should learn hardest from the graphs where heuristic quality
most affects backtrack count.

### Island restart on convergence (`gp_engine.py`)

When an island's fitness variance drops below `CONVERGENCE_VAR_THRESHOLD=1e-5`
(and mean fitness > 0.6, confirming actual evolution has occurred), 30% of the
island is replaced with fresh `ramped_half_and_half` trees.  The elitist at
index 0 is never replaced.  This directly addresses the all-islands-identical
failure mode seen in Exp 3–5 without disrupting the ring-migration topology.

### Enlarged direct BT evaluation pool (`gp_engine.py`)

- `TOP_K_DIRECT`: 20 → 50 (more diverse candidates evaluated by ECLiPSe)
- `direct_backtrack_selection` default `n_graphs`: 12 → 24 (more reliable BT ranking)

---

## Experiment 6 — Pairwise fitness + BT-weighting + convergence restart (2026-04-10)

**Hyperparameters:** POP=150, GENS=200, tournament_k=3, N_ISLANDS=3,
MIGRATION_INTERVAL=25 (ring topology), CONVERGENCE_VAR_THRESHOLD=1e-5 (30%
island restart), TOP_K_DIRECT=50, n_graphs_direct=24. No actor-critic.

**Fitness function (v3):** Fully pairwise ranking accuracy with
backtrack-weighted branch points (`weight = max(1.0, n_backtracks)`) and
stratified (per-type equal-weight) aggregation.

**Results on 12 held-out graphs (4 ER + 4 regular + 4 planted-partition, n=30):**

| Method | Mean BT | Median BT | Timeouts | ER | planted_partition | regular |
|---|---|---|---|---|---|---|
| dsatur | 5.6 | 4 | 0 | 4.0 | 8.5 | 4.2 |
| first_fail | 5.6 | 4 | 0 | 4.0 | 8.5 | 4.2 |
| **gp_1** | **6.0** | **4** | **0** | 10.0 | 5.5 | 2.5 |
| **gp_2** | **6.0** | **4** | **0** | 10.0 | 5.5 | 2.5 |
| gp_3 | 7.5 | 4 | 0 | 11.5 | 8.5 | 2.5 |

**Massive recovery from Exp 5 (26.2 → 6.0 for gp_1/2, −77%).**
GP remains 7% above DSATUR on mean BT (6.0 vs 5.6); median equal at 4.

### Per-type breakdown

- **Regular:** gp_1/2 at 2.5 vs DSATUR 4.2 (−40%) — strong win. Per-instance:
  the hard regular instance dropped 11 → 2; slight cost on the trivial case (0 → 1).
- **Planted-partition:** gp_1/2 at 5.5 vs DSATUR 8.5 (−35%) — significant win.
  The hardest planted instance halved (22 → 10) for gp_1/2. gp_3 could not find
  this improvement and matched DSATUR's 22 on that instance.
- **ER:** gp_1/2 at 10.0 vs DSATUR 4.0 — the entire regression is **one single
  outlier** (ER graph 3: 28 BT for gp_1/2, 34 for gp_3, vs DSATUR's 4). The
  other three ER graphs matched DSATUR exactly (4 BT each). The GP generalises
  well to most ER instances but fails catastrophically on this hard one.

### Diversity: partial success

gp_1 = gp_2 (two islands converged to the same tree), but gp_3 is distinct — it
differs on exactly two instances (ER[3]: 34 vs 28; planted[2]: 22 vs 10). Better
than Exp 5's complete three-way identity. The convergence restart prevented total
collapse, but `CONVERGENCE_VAR_THRESHOLD=1e-5` does not catch early-stage
convergence fast enough: islands 0 and 1 locked before the restart fires.

### Comparison with Exp 2 (best prior result: gp_1 = 4.2 BT)

| Metric | Exp 2 | Exp 6 |
|---|---|---|
| Mean BT | **4.2** | 6.0 |
| ER | 7.0 | 10.0 |
| Planted | **5.5** | **5.5** |
| Regular | **0.2** | 2.5 |

Planted-partition parity holds, but regular and ER both regressed. Exp 2 ran
without an island model (single flat population, stratified fitness only). The
island machinery introduced from Exp 3 onward appears to be the source of the
remaining gap. The pairwise + BT-weighted fitness is a more correct training
signal, yet has not surpassed Exp 2 — the fitness changes are necessary but not
sufficient while island convergence dynamics limit the best-individual quality
reached before direct BT selection.

### Root cause of residual ER weakness

The ER outlier (graph 3) is a hard phase-transition instance where DSATUR's
saturation rule picks the globally right vertex by pure greedy reasoning. GP has
learned a heuristic competitive on 3 of 4 ER instances but makes an
irrecoverable assignment on this one. Backtrack-weighting gives this instance
higher training weight, but because GP cannot observe the outcome of a decision
until after it is made, it commits to a bad ordering in the first few branch
points with no way to recover. This is not easily fixed by training pressure
alone; it may require an ensemble of heuristics or a representation with some
form of lookahead.

---

## Project restructure (2026-04-10)

Motivated by the need for a reproducible evaluation benchmark and a clean
separation between hyperparameter configuration, training, and evaluation.

### New layout

**Functional core** → `src/`: `graph_gen.py`, `gp_tree.py`, `fitness.py`, `config.py`
— pure functions, no subprocess or file I/O in the core logic paths.

**I/O boundary** → `src/solver.py`: all ECLiPSe subprocess calls consolidated
in one place (trace collection, tree execution, baseline execution).

**Entry points**: `collect_traces.py` (Stage 1), `train.py` (Stage 2),
`evaluate.py` (Stage 3), `gen_holdout.py` (one-time holdout setup).

**Config**: `config.yaml` at project root — single source of truth for every
hyperparameter. All modules receive values via function parameters; no
module-level constants in business logic.

### Model storage

`Node.to_dict()` / `Node.from_dict()` added to `src/gp_tree.py`. After each
training run the top-3 trees are persisted as `models/exp_NNN_rankK.json`:

```json
{
    "experiment_id": "exp_001",
    "rank": 1,
    "tree_repr": "mul(add(sat, dom), ...)",
    "tree_size": 15,
    "surrogate_fitness": 0.7834,
    "val_mean_bt": 5.2,
    "tree": { "op": "mul", "const_val": null, "children": [...] }
}
```

ECLiPSe solver files are transient and generated on-demand from the stored tree.

### More involved evaluation (`evaluate.py`)

The old 12-graph held-out evaluation is replaced by a persistent 60-graph
holdout benchmark (`data/holdout/n30.json`, 20 graphs per type, seed=9999).
New statistics reported:

- **Mean, median, P75, P90 BT** — tail behaviour reveals catastrophic failures
  that mean/median hides (e.g., the Exp 6 ER outlier at 28/34 BT)
- **Win / tie / lose %** vs DSATUR — direct success rate on individual graphs
- **Mean BT ratio** (GP / DSATUR) — signed improvement factor
- **Per-instance markers** (`*` = win, `=` = tie, `x` = loss) with per-type W/T/L counts

`evaluate.py` accepts multiple model paths for cross-experiment comparison and
a `--n-vertices` flag to test on larger graphs (generalization beyond n=30).

### Data directory structure

```
data/
├── corpus/      train_n30.json + traces_n30.json  (generated by collect_traces.py)
├── holdout/     n30.json  (60 graphs, generated once by gen_holdout.py)
└── scratch/     transient ECLiPSe solver .ecl files  (not tracked)
experiments/     exp_NNN/config.yaml + gp_stats.json  (per-run)
models/          exp_NNN_rankK.json  (persistent model artifacts, tracked in git)
```

---

## Experiment 7 — First run on restructured codebase (exp_001, 2026-04-10)

Evaluated on the new **60-graph holdout** (`data/holdout/n30.json`, 20 per type,
seed=9999). Results are not directly comparable to Exp 2–6 which used a 12-graph
benchmark.

**Results:**

| Method | Mean BT | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_partition | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| **exp_001_r3** | **5.8** | **4** | **4** | **22** | **0** | **15.0** | **65.0** | **20.0** | **1.212** | **6.9** | **7.4** | **3.1** |
| exp_001_r2 | 6.7 | 4 | 7 | 22 | 0 | 15.0 | 58.3 | 26.7 | 1.328 | 10.2 | 6.9 | 3.1 |
| exp_001_r1 | 6.7 | 4 | 7 | 22 | 0 | 15.0 | 58.3 | 26.7 | 1.328 | 10.2 | 6.9 | 3.1 |

**exp_001_r3 beats DSATUR on mean BT (5.8 vs 7.9, −27%) but loses on 20% of
individual instances (ratio 1.212).**

### Per-type breakdown

- **Regular:** exp_001_r3 at 3.1 vs DSATUR 10.0 (−69%) — strong win across the
  board, consistent with prior experiments where the GP exploits `sat`/`dom`
  effectively when `deg` is uninformative.
- **ER:** exp_001_r3 at 6.9 vs DSATUR 8.4 (−18%) — modest improvement; the phase-
  transition hard instances remain the primary failure mode (P90 = 22 vs DSATUR 16).
- **Planted-partition:** exp_001_r3 at 7.4 vs DSATUR 5.3 — **regression** on this
  type. r1/r2 at 6.9 is also worse than DSATUR. The pairwise + BT-weighted fitness
  did not generalise here as well as it did on the 12-graph benchmark in Exp 6.

### Notes

- exp_001_r3 (rank 3) outperforms r1 and r2 (rank 1/2) overall — a reminder that
  surrogate rank does not reliably predict held-out BT rank.
- The mean BT improvement is real but driven by large wins on regular graphs
  (which have high DSATUR BT in this holdout) rather than broad generalisation.
  The per-instance ratio of 1.212 (GP uses 21% more BT per graph on average)
  confirms the win is concentrated, not spread uniformly.
- The planted-partition regression relative to Exp 6 warrants investigation; the
  60-graph holdout may surface harder planted instances than the 12-graph benchmark
  previously used.

---

## Changes made (2026-04-10) — Subtree-backtrack ranking fitness + off-policy data collection

### Motivation

The previous `ranking_accuracy` fitness (v3: pairwise binary + BT-weighted) had
two structural problems:

1. **Surrogate gap**: the fitness uses a binary signal — did DSATUR's chosen
   vertex lead to a backtrack in the next K events? — rather than measuring the
   actual cost of the choice in the search tree.  A branch point where the wrong
   vertex led to 30 extra backtracks gets the same unit weight as one where it led
   to 1 extra backtrack.

2. **Distributional mismatch**: all training data comes from DSATUR's on-policy
   trajectory.  We never observe what would have happened if a different vertex had
   been chosen — so the GP has no direct signal about which unchosen candidate
   would have been better.

### New trace format (v2) — `solver_trace.ecl`

The ECLiPSe trace solver now emits:
```
TRACE <gid> <depth> <chosen_v> f(<deg>,<sat>,<dom>) [v(<vid>,<d>,<s>,<dom>),...] <bt_at_entry>
```

Two changes from v1:
- **Vertex IDs in candidates**: each unchosen candidate is now `v(Vid, Deg, Sat, Dom)`
  instead of `f(Deg, Sat, Dom)`, enabling Python to identify vertices across heuristic runs.
- **BT count at entry**: `bt_at_entry` is the global backtrack counter value when
  this branch point is created.  Python computes:
  ```
  subtree_bt(i) = bt_at_entry(next branch at depth ≤ depth_i) - bt_at_entry(i)
  ```
  using the RESULT count for the last branch at each depth level.  No ECLiPSe
  control-flow changes needed — pure post-processing.

**Backward compatibility:** old trace files (v1) cannot be used with the new
fitness — run `collect_traces.py` to regenerate.

### Multi-heuristic trace collection (`collect_traces.py`, `src/solver.py`)

`collect_traces.py` now calls `collect_multi_heuristic_traces`, which:
1. Runs `solver_trace.ecl` (DSATUR) on all training graphs.
2. Generates and runs a first-fail trace solver (`solver_trace_ff.ecl`, built by
   `generate_ff_trace_solver` in `gp_tree.py`) on the same graphs.
3. Matches branch-point states across heuristics:
   - State key = `frozenset({chosen_vertex} ∪ candidate_vertex_ids)` — the set of all
     uncolored vertices at that decision point.
   - When DSATUR and first-fail choose **different** vertices at the same state, this
     yields a genuine pairwise ranking data point: two vertices, two subtree BT counts.
   - The DSATUR `BranchPoint` records the first-fail outcome in
     `cross_heuristic_outcomes: list[[vid, deg, sat, dom, subtree_bt]]`.

New `BranchPoint` fields:
| Field | Type | Description |
|---|---|---|
| `candidate_vids` | `list[int]` | Vertex IDs parallel to `candidates` |
| `bt_at_entry` | `int` | Cumulative BT count when this BP was created |
| `subtree_bt` | `int` | Backtracks inside this vertex's subtree |
| `cross_heuristic_outcomes` | `list` | `[vid,deg,sat,dom,subtree_bt]` from first-fail at same state |

### New fitness function (`src/fitness.py`)

`ranking_correlation_fitness` (and `per_type_ranking_correlation`,
`stratified_ranking_correlation`) replace all previous fitness functions.

Two kinds of pairwise comparisons are accumulated per branch point:

**DSATUR-internal** (always available):
- `subtree_bt == 0` → chosen was perfect; reward `chosen_score > cand_score`, weight = `graph_bt_weight`
- `subtree_bt >  0` → chosen was suboptimal; reward `cand_score >= chosen_score`, weight = `graph_bt_weight × subtree_bt`

**Cross-heuristic** (when `cross_heuristic_outcomes` is non-empty):
- Compares the DSATUR choice vs the first-fail choice at the same state.
- Rewards the GP for ranking the lower-BT vertex higher.
- Weight = `graph_bt_weight × max(1, |bt_dsatur - bt_ff|)`

`graph_bt_weight = max(1.0, n_backtracks_of_graph)` as before.

Combined fitness = `correct_weight / total_weight ∈ [0, 1]`.
Baseline for random/degenerate trees ≈ 0.50.

Stratification structure unchanged: `per_type_ranking_correlation` per graph type,
then `stratified_ranking_correlation` = weighted average (er=0.40, planted=0.40,
regular=0.20).

### Config changes (`config.yaml`, `src/config.py`)

- `fitness.backtrack_lookahead_k` **removed** (no longer used).
- `fitness.trace_heuristics` **added**: `["dsatur", "first_fail"]` — controls which
  heuristics are run during trace collection.

### Files changed

| File | Change |
|---|---|
| `solver_trace.ecl` | v2 trace format: add vid to candidates, add bt_at_entry |
| `src/gp_tree.py` | Add `generate_ff_trace_solver` for first-fail tracing |
| `src/solver.py` | New `BranchPoint` fields; `_parse_trace_output` for v2; `collect_multi_heuristic_traces`; `merge_multi_heuristic_traces`; `_bp_from_dict` with backward-compat defaults |
| `src/fitness.py` | Full replacement: `ranking_correlation_fitness` + stratified variants |
| `collect_traces.py` | Calls `collect_multi_heuristic_traces`; summary reports cross-heuristic match rate |
| `config.yaml` | Remove `backtrack_lookahead_k`, add `trace_heuristics` |
| `src/config.py` | `FitnessConfig`: replace `backtrack_lookahead_k` with `trace_heuristics` |
| `train.py` | Import/call `stratified_ranking_correlation` and `per_type_ranking_correlation`; corpus path uses `n_vertices` from config |

---

## Experiment 8 — exp_002 (2026-04-10)

**Results on 60-graph holdout:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| exp_002_r3 | 28.3 | 11 | 31 | 76 | 0 | 15.0 | 18.3 | 66.7 | 7.389 | 44.9 | 37.1 | 3.0 |
| exp_002_r2 | 28.3 | 11 | 31 | 76 | 0 | 15.0 | 18.3 | 66.7 | 7.389 | 44.9 | 37.1 | 3.0 |
| exp_002_r1 | 28.3 | 11 | 31 | 76 | 0 | 15.0 | 18.3 | 66.7 | 7.389 | 44.9 | 37.1 | 3.0 |

All three ranks are identical and 7× worse than DSATUR overall. Strong regression
from exp_001 (5.8 → 28.3 mean BT). ER and planted-partition both catastrophic;
only regular is competitive (3.0 vs DSATUR 10.0).

### Root cause: constant-expression cheating in the pairwise fitness

The GP evolved a size-1 constant node that achieves ≈0.984 surrogate fitness —
higher than any discriminating tree. The bug is in `_accumulate_branch_point`:

- BT-weighting gives `pair_weight = graph_bt × subtree_bt` to bad-decision
  comparisons. Hard graphs (many BTs) contribute the most weight.
- On those same hard graphs, almost every branch point has `subtree_bt > 0`.
- For a constant tree (all scores equal), `cand_score >= chosen_score` is always
  `True` — so the constant tree earns **100% credit** on every high-weight
  bad-decision pair.
- Good decisions (subtree_bt == 0) give 0% to the constant tree, but carry weight
  = 1.0 each — negligible relative to the heavy bad-decision pairs.

Net result: a constant expression naturally achieves ~97–98% pairwise accuracy by
exploiting the asymmetry between the (unweighted) good-decision floor and the
(heavily-weighted) bad-decision ceiling. Any discriminating tree that occasionally
mis-ranks a candidate scores lower than the constant, so evolution converges to
the constant. All three islands collapse to the same tree, hence identical r1/r2/r3.

---

## Bugfix: constant-expression guard in pairwise fitness (2026-04-10)

### Change 1 — Variance check in `_accumulate_branch_point` (`src/fitness.py`)

Before performing pairwise comparisons, collect all GP scores at the branch point
(chosen + unchosen DSATUR candidates; chosen + cross-heuristic alternatives).

If `max(scores) - min(scores) < 1e-6` (constant expression cannot discriminate):
- `total` is still incremented by the normal pair weights.
- `correct` is NOT incremented — zero credit regardless of decision type.

This flips the constant tree's incentive: instead of scoring ≈0.98, it scores
≈0.0 because it earns nothing from any branch point where it assigns identical
scores (which is every branch point for a pure constant node).

The check is per-section: DSATUR-internal candidates are checked together
(one `constant` flag); cross-heuristic alternatives are checked per-pair
(`constant_xh = abs(chosen_score - alt_score) < 1e-6`).

### Change 2 — Size penalty in `stratified_ranking_correlation` (`src/fitness.py`)

`return base - 1e-5 * tree.size()`

Applied after the per-type weighted average so it does not distort stratification.
This is a tie-breaker in favour of smaller trees; it is much weaker than the
existing `parsimony_coeff=0.001` penalty in `_penalized_fitness` (train.py) and
does not materially change the fitness landscape on its own.

### Expected effect

- Constant/near-constant trees: surrogate fitness drops from ~0.98 → ~0.0.
- Discriminating trees: unaffected at branch points where scores vary; affected
  only at branch points where the tree happens to assign equal scores.
- Baseline for a random tree: ≈0.50 on discriminable branch points, 0.0 on
  non-discriminable ones — average will be below 0.50.

### Files changed

| File | Change |
|---|---|
| `src/fitness.py` | Variance check in `_accumulate_branch_point`; size penalty in `stratified_ranking_correlation`; docstring baseline note updated |

---

## Experiment 9 — exp_003 (2026-04-10)

**Fitness:** `ranking_correlation_fitness` with constant-expression guard (variance
check in `_accumulate_branch_point`) and size penalty in
`stratified_ranking_correlation`. Replaces the broken pairwise fitness from exp_002.

**Results on 60-graph holdout (20 per type, n=30, seed=9999):**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| exp_003_r3 | 28.8 | 28 | 46 | 61 | 0 | 8.3 | 3.3 | 88.3 | 7.341 | 43.2 | 33.8 | 9.5 |
| exp_003_r2 | 7.6 | 4 | 4 | 16 | 0 | 3.3 | 96.7 | 0.0 | 0.992 | 7.5 | 5.3 | 10.0 |
| **exp_003_r1** | **6.8** | **4** | **7** | **13** | **0** | **6.7** | **88.3** | **5.0** | **0.983** | **6.0** | **4.5** | **10.0** |

**exp_003_r1 beats DSATUR on mean BT (6.8 vs 7.9, −14%) with a BT ratio of 0.983.**

### Key findings

- **Constant-score cheating eliminated.** The variance guard successfully prevents
  degenerate trees from achieving high surrogate fitness. exp_003_r2 and r1 produce
  discriminating heuristics (ratio < 1.0), a clean break from exp_002's 7× regression.

- **Modest but real improvement over DSATUR.** exp_003_r1 at 6.8 mean BT is the
  first result with `ranking_correlation_fitness` to beat DSATUR. Gains are
  concentrated on ER (6.0 vs 8.4, −29%) and planted-partition (4.5 vs 5.3, −15%);
  regular is unchanged (10.0 each).

- **Ties dominate (88.3%).** The GP matches DSATUR on nearly 9 out of 10 instances,
  winning on only 4 graphs and losing on 3. The improvement is real but narrow.

- **Short of prior best.** exp_003_r1 at 6.8 is worse than exp_001_r3 at 5.8 mean
  BT (achieved with the simpler v3 pairwise fitness). The added complexity of
  subtree-backtrack ranking does not compensate for the inherent noise and sparsity
  of cross-heuristic preference signals.

- **r3 collapsed.** exp_003_r3 (rank 3) is catastrophically bad (28.8 mean BT,
  7.3× ratio) — a sign that at least one island still converged to a near-useless
  tree despite the guard. r1 and r2 are competitive, suggesting two islands evolved
  genuine heuristics while the third did not escape a local attractor.

### Interpretation

The ranking-correlation fitness is methodologically sound and avoids reward hacking,
but the fundamental limitation remains the informational poverty of local vertex
features (`sat`, `dom`, `deg`) on Erdős–Rényi phase-transition graphs. No surrogate
refinement can extract discriminatory power that does not exist in the input.
The evolved heuristic effectively mirrors DSATUR on most instances and offers only
marginal gains on structured classes, reinforcing that offline symbolic regression
over 1-hop features cannot robustly outperform human-designed heuristics on random
graphs. Future progress requires either richer features or instance-specific
adaptation.

---

## Next steps (2026-04-10)

1. **Stability check** — Run 5 independent training seeds and report mean ± std BT
   of the best individual from each. Determines whether the 6.8 result is stable or
   a lucky draw.

2. **Generalization test** — Evaluate the best n=30 trained tree on n=50 and n=100
   holdout sets. This is the key generalization test promised in the proposal.

3. **Simple linear baseline** — Add a `sat + 2*dom` fixed heuristic to check whether
   GP's symbolic search is actually needed or whether a hand-tuned linear combination
   can match it.
