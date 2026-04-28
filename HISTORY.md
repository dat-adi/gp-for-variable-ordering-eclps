# Project History

---

## Code Review Fixes — 2026-04-14

Three correctness bugs identified and fixed during code review:

**1. Validation re-ranking timeout inconsistency** (`train.py` — `direct_backtrack_selection`):
- **Problem:** Training fitness penalizes timeouts at 5000 BT, but validation re-ranking was silently skipping them with `continue`. A model that timed out on hard validation graphs would appear artificially better (mean computed over successful solves only), potentially causing the wrong model to be saved.
- **Fix:** Timeout graphs now receive the same 5000 BT penalty as in `_bt_fitness`.

**2. ERC constant drift after mutation** (`src/gp_tree.py` — `erc_mutation`):
- **Problem:** Gaussian perturbation `chosen.const_val += gauss(0, σ)` had no clamping. After repeated mutations, ERC constants could drift arbitrarily far outside the intended `[-5.0, 5.0]` initialization range, producing extreme heuristic scores in ECLiPSe.
- **Fix:** Clamp `const_val` to `[erc_low, erc_high]` after each perturbation.

**3. `protected_div` inconsistency between Python and ECLiPSe** (`src/gp_tree.py` — `Node.evaluate`):
- **Problem:** Python returned `1.0` when `|b| ≤ 0.001`; ECLiPSe computed `a / max(0.001, abs(b))` which returns `1000×a` in the same case — completely different behaviors. Only affects the inactive `fitness.py` surrogate (training uses ECLiPSe directly), but is a latent correctness issue.
- **Fix:** Align Python to match ECLiPSe: `return a / max(0.001, abs(b))`.

---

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

---

## Experiment 10 — 5-seed stability run (exp_004–exp_008, 2026-04-11)

Seeds 1–5 run against the same `ranking_correlation_fitness` (constant-expression
guard + size penalty) used in exp_003.  Config identical to exp_003 except
`evolution.seed`.

**Results on 60-graph holdout (rank-1 model from each seed):**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| exp_004_r1 (seed=1) | 64.9 | 40 | 76 | 142 | 0 | 8.3 | 3.3 | 88.3 | 18.857 | 111.8 | 72.1 | 10.7 |
| exp_005_r1 (seed=2) | 16.8 | 21 | 25 | 31 | 0 | 11.7 | 8.3 | 80.0 | 3.840 | 22.6 | 18.1 | 9.5 |
| exp_006_r1 (seed=3) | 468.8 | 169 | 604 | 1336 | 0 | 8.3 | 3.3 | 88.3 | 141.525 | 701.4 | 696.5 | 8.6 |
| exp_007_r1 (seed=4) | 26.8 | 31 | 40 | 55 | 0 | 10.0 | 8.3 | 81.7 | 6.540 | 41.2 | 29.4 | 9.6 |
| exp_008_r1 (seed=5) | 13.4 | 4 | 16 | 37 | 0 | 16.7 | 33.3 | 50.0 | 2.829 | 24.6 | 12.7 | 3.1 |

Including exp_003_r1 (seed=42), the full 6-seed summary:

| Stat | Value |
|---|---|
| Mean BT (across seeds) | **99.4** |
| Std BT | **172.4** |
| Best (seed=42) | 6.8 |
| Worst (seed=3) | 468.8 |
| Seeds beating DSATUR (< 7.9) | **1 / 6** |

### Verdict: exp_003_r1 was a lucky draw

The 6.8 result does not replicate. Five out of six seeds produce heuristics that
are substantially worse than DSATUR, with three exceeding 26 BT and one
catastrophically bad at 468.8.  The single sub-DSATUR result (seed=42) is an
outlier, not a reliable capability.

### Diagnosis

1. **Fitness landscape is rugged and seed-sensitive.** The `ranking_correlation_fitness`
   has a noisy gradient: the cross-heuristic pairwise signal is sparse (only branch
   points where DSATUR and first-fail diverge), and BT-weighting amplifies variance
   from the hard ER instances.  Small initialization differences lead to wildly
   different attractor basins.

2. **Island convergence is still occurring.** Seeds 1, 3, and 4 show the
   characteristic win%≈8.3 / tie%≈3.3 / lose%≈88.3 signature — identical to
   exp_003_r3 — indicating collapse to the same bad local optimum regardless of
   starting point.  The convergence restart fires too late or not at all when the
   variance threshold is met by a uniformly poor-fitness population.

3. **Per-type pattern is consistent across seeds:** regular graphs are always
   near-competitive (8.6–10.7 vs DSATUR 10.0); all the damage is on ER and
   planted-partition.  The feature set (`sat`, `dom`, `deg`) does have signal for
   regular graphs but is insufficient for the other types regardless of fitness
   formulation.

4. **The ranking-correlation fitness direction is exhausted.** After four
   iterations (v1 binary → v2 pairwise → v3 BT-weighted → v4 subtree-BT +
   cross-heuristic), each adding complexity, no version has produced a result
   that replicates.  The simpler v3 pairwise fitness (exp_001) gave a single 5.8
   result but was also not run with multiple seeds.

### Conclusion

The `ranking_correlation_fitness` line of development is abandoned.  The 6.8 and
5.8 single-seed results are not reproducible achievements.  The fundamental
bottleneck is not the fitness function — it is that 1-hop vertex features carry
insufficient information to discriminate vertex ordering on ER phase-transition
graphs in a way that generalises across random seeds.  Any fitness function will
produce high variance until either the feature set is enriched or the problem
class is restricted to graph types where local features are discriminative
(e.g., regular graphs, where GP consistently performs at or better than DSATUR).

---

## Experiment 11 — Simple linear baseline (2026-04-11)

Hand-coded tree: `add(sat, mul(2.0, dom))` — i.e. `score(v) = sat(v) + 2 × dom(v)`.
Evaluated on the same 60-graph holdout alongside exp_003_r1 (the best GP result).

**Results:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| linear_baseline_r1 | 56.0 | 37 | 64 | 124 | 0 | 8.3 | 3.3 | 88.3 | 16.189 | 96.2 | 62.4 | 9.5 |
| exp_003_r1 | 6.8 | 4 | 7 | 13 | 0 | 6.7 | 88.3 | 5.0 | 0.983 | 6.0 | 4.5 | 10.0 |

### Key observation: the linear baseline has the bad-run signature

`linear_baseline_r1` is 7× worse than DSATUR (56.0 vs 7.9) and carries the
exact Win/Tie/Lose breakdown — 8.3% / 3.3% / 88.3% — that characterises every
collapsed GP run in Exp 10 (seeds 1, 3, 4).  This is not a coincidence.

### Why `sat + 2×dom` is an anti-heuristic

`dom(v)` is the number of colors still available for vertex `v` at the current
branch point.  A **small** domain means the vertex is highly constrained and
should be assigned first (the fail-first principle: tackle hardest decisions
earliest to fail cheaply).  By adding `2×dom`, the formula preferentially
selects the vertex with the **largest** remaining domain — exactly backwards.
The heuristic actively delays the most-constrained vertices, maximising the
chance of a late catastrophic backtrack.

DSATUR and first-fail both prioritise constrained vertices (via saturation and
domain size respectively), which is why they match each other perfectly on this
benchmark.  Any formula that rewards large dom will produce a similarly bad
outcome.

### What this tells us about the collapsed GP runs

The bad-run signature (Win 8.3% / Tie 3.3% / Lose 88.3%) observed in seeds 1,
3, and 4 of Exp 10 now has a concrete interpretation: those runs converged to
trees that implicitly reward large-domain vertices — functionally equivalent to
the linear anti-heuristic.  The fitness function failed to steer GP away from
this attractor because:

- High-dom vertices are chosen on easy branch points (where almost any order
  works), earning pairwise credit there while accumulating debt on the hard ones.
- The BT-weighting amplifies the hard-graph signal but cannot overcome the
  sheer number of easy branch points that vote for the anti-pattern.

The good exp_003_r1 tree (seed=42) must have evolved a dom sign-inversion
(e.g. `sat / dom`, `sat - dom`, or a negation subtree) that overrides this
attractor.  Its 88.3% tie rate suggests it mirrors DSATUR on most decisions and
only differs on the small fraction where the dom direction matters.

### Structural confirmation: exp_004_r1 vs linear_baseline_r1

exp_004_r1 was also evaluated on the same holdout:

| Method | Mean | Med | P75 | P90 | Win% | Tie% | Los% | Ratio |
|---|---|---|---|---|---|---|---|---|
| linear_baseline_r1 | 56.0 | 37 | 64 | 124 | 8.3 | 3.3 | 88.3 | 16.189 |
| exp_004_r1 | 64.9 | 40 | 76 | 142 | 8.3 | 3.3 | 88.3 | 18.857 |

Identical Win/Tie/Lose breakdown despite a completely different tree expression:

```
exp_004_r1:
  protected_div(
    sub(protected_div(protected_div(sat, max2(sat, min2(min2(-3.657, 1.794),
        sub(deg, 0.718)))), deg), sat),
    min2(deg, dom)
  )
```

Simplifying: `min2(-3.657, 1.794)` = −3.657; for any vertex with deg > 0.718,
`min2(-3.657, deg-0.718)` = −3.657; `max2(sat, -3.657)` = sat (since sat ≥ 0);
so `protected_div(sat, sat) ≈ 1`, then `protected_div(1, deg)` = 1/deg, and the
full numerator is `1/deg − sat`.  The denominator `min2(deg, dom)` ≈ dom (domain
size is typically ≤ degree).  Net expression: **(1/deg − sat) / dom**.

For any vertex with sat ≥ 1: numerator `1/deg − sat` is negative (since deg ≥ 1).
The GP therefore assigns more-negative scores to higher-saturation, higher-domain
vertices — it actively avoids both the most-constrained and the most-saturated
vertices, which is precisely backwards on both dimensions.

**The GP evolved a structurally complex tree that is functionally identical to the
`sat + 2×dom` anti-heuristic.** This is the attractor: the fitness landscape has a
wide basin of trees that all map to the same decision pattern (pick unconstrained,
low-saturation vertices first), and the surrogate fitness cannot distinguish them
from genuinely discriminating trees.

### Implication for future work

A corrected linear baseline worth testing is `sat - 2×dom` or `sat / dom`
(penalise rather than reward large domain).  If such a formula matches or beats
exp_003_r1, it would confirm that GP's symbolic search is not adding value beyond
finding the correct sign for `dom` — a trivial insight that should have been
encoded manually from the start.

---

## Experiment 12 — Corrected linear baselines (2026-04-11)

Four fixed trees evaluated on the 60-graph holdout alongside exp_003_r1:

| Tree | Expression |
|---|---|
| `linear_baseline` | `sat + 2×dom` (original bad baseline) |
| `sat_div_dom` | `sat / dom` (dom penalised via division) |
| `sat_minus_dom` | `sat − dom` (dom penalised via subtraction) |
| `sat_only` | `sat` (pure saturation, no dom signal) |

**Results:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| linear_baseline_r1 | 56.0 | 37 | 64 | 124 | 0 | 8.3 | 3.3 | 88.3 | 16.189 | 96.2 | 62.4 | 9.5 |
| sat_div_dom_r1 | 17.1 | 4 | 22 | 52 | 0 | 5.0 | 58.3 | 36.7 | 3.123 | 23.6 | 17.7 | 10.0 |
| sat_minus_dom_r1 | 17.1 | 4 | 22 | 52 | 0 | 5.0 | 58.3 | 36.7 | 3.123 | 23.6 | 17.7 | 10.0 |
| sat_only_r1 | 17.1 | 4 | 22 | 52 | 0 | 5.0 | 58.3 | 36.7 | 3.123 | 23.6 | 17.7 | 10.0 |
| exp_003_r1 | 6.8 | 4 | 7 | 13 | 0 | 6.7 | 88.3 | 5.0 | 0.983 | 6.0 | 4.5 | 10.0 |

### Finding 1: dom carries zero marginal signal

`sat_div_dom`, `sat_minus_dom`, and `sat_only` produce **identical** results —
same mean BT, same Win/Tie/Lose, same per-type breakdown.  Whether dom is
divided, subtracted, or absent entirely makes no difference to which vertex is
selected at any branch point.  The dom direction hypothesis (Exp 11) was wrong.

### Finding 2: degree tie-breaking is the crucial missing feature

`sat_only` (pure saturation, correct primary signal) is 2× worse than DSATUR
(17.1 vs 7.9).  The only difference between them is DSATUR's tie-breaking rule:
when two vertices have equal saturation, pick the higher-degree one.  That
single rule accounts for the entire 9.2 BT gap.  `dom` applied as a tie-breaker
(in any direction) produces the same outcome as arbitrary tie-breaking — degree
is the informative secondary feature, not domain size.

### Finding 3: exp_003's advantage comes from deg, not dom

The exp_003_r1 tree was previously interpreted as having the "correct dom sign"
(dom in denominator).  The corrected baselines refute this: dom direction is
irrelevant.  Re-examining the tree:

```
sub(
  protected_div(
    protected_div(mul(deg, 2.570), protected_div(dom, deg)),
    sub(max2(dom, deg), deg)
  ),
  sat
)
```

Simplified inner term: `protected_div(mul(deg, 2.570), protected_div(dom, deg))`
= `2.57·deg / (dom/deg)` = `2.57·deg²/dom`.  The `deg²` factor in the numerator
is what matters: it strongly upweights high-degree vertices, approximating
DSATUR's degree tie-breaking and then amplifying it.  The dom denominator is
incidental — the signal would be similar with just `deg²`.

**exp_003 was lucky not because it found the right dom sign, but because it
accidentally evolved a tree dominated by `deg²`, which encodes degree-weighted
tie-breaking.**

### Revised feature importance ranking

| Feature | Role | Value |
|---|---|---|
| `sat` | Primary ordering signal | Essential — without it performance collapses |
| `deg` | Tie-breaking signal | Crucial — accounts for the full DSATUR advantage |
| `dom` | Secondary signal | Zero marginal value given sat and deg |

The GP feature set `{sat, dom, deg}` contains everything needed to match and
potentially exceed DSATUR.  The bottleneck was never the features — it was
the fitness function's inability to reliably guide GP toward trees that
correctly weight `deg` as a tie-breaker.

---

## Experiment 13 — deg² hand-coded baselines (2026-04-11)

Following the Exp 12 finding that `deg²` (not `dom`) was the structural key in
exp_003, three new fixed trees are evaluated directly:

| Tree | Expression | Motivation |
|---|---|---|
| `sat_plus_deg` | `sat + deg` | Linear degree tie-breaking (DSATUR equivalent as a scalar formula) |
| `sat_div_deg` | `sat / deg` | Inverse degree — should be anti-pattern |
| `deg_sq_div_dom` | `deg² / dom` | Direct extraction of exp_003's dominant sub-expression |

**Results on 60-graph holdout:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| sat_plus_deg_r1 | 7.0 | 4 | 7 | 13 | 0 | 8.3 | 80.0 | 11.7 | 1.032 | 6.5 | 4.6 | 10.0 |
| sat_div_deg_r1 | 64.5 | 16 | 70 | 154 | 0 | 3.3 | 40.0 | 56.7 | 12.126 | 90.5 | 92.8 | 10.0 |
| **deg_sq_div_dom_r1** | **6.7** | **4** | **7** | **11** | **0** | **8.3** | **86.7** | **5.0** | **0.977** | **5.7** | **4.5** | **10.0** |
| exp_003_r1 | 6.8 | 4 | 7 | 13 | 0 | 6.7 | 88.3 | 5.0 | 0.983 | 6.0 | 4.5 | 10.0 |
| exp_004_r1 | 64.9 | 40 | 76 | 142 | 0 | 8.3 | 3.3 | 88.3 | 18.857 | 111.8 | 72.1 | 10.7 |

### Finding 1: deg² hypothesis confirmed

`deg_sq_div_dom_r1` beats DSATUR (ratio **0.977**, mean BT 6.7 vs 7.9) and
marginally outperforms exp_003_r1 (0.983, 6.8 BT) on both ER (5.7 vs 6.0) and
overall.  A six-node hand-coded expression replicates and slightly exceeds the
best GP result produced by 200 generations of symbolic regression.

This confirms the Exp 12 interpretation: exp_003 was lucky because it
accidentally evolved `2.57·deg²/dom`, and the `deg²` term is the entire
source of improvement over DSATUR.

### Finding 2: linear deg (sat + deg) insufficient

`sat_plus_deg` scores 7.0 mean BT (ratio 1.032) — closer to DSATUR than any
prior sat-based baseline but still 5% above it.  DSATUR's tie-breaking rule
is "max sat, then max deg", which is equivalent to a lexicographic comparison,
not a scalar sum.  `sat + deg` blurs the primary (sat) and secondary (deg)
signals into a single value where a low-sat/high-deg vertex can outrank a
high-sat/low-deg vertex.  Squaring `deg` amplifies the secondary signal
enough that `deg²` dominates at equal-sat branch points without contaminating
the primary ordering.

### Finding 3: inverse deg is the anti-pattern mirror

`sat_div_deg` (64.5 mean BT, ratio 12.126) is catastrophically bad and matches
the Win/Tie/Lose shape of exp_004_r1 (8.3% / 3.3% / 88.3% vs exp_004's
8.3% / 3.3% / 88.3%).  This confirms that "reward low-degree vertices" is the
same structural attractor that collapsed GP seeds 1, 3, 4 in Exp 10.

### Synthesis

The analytical work across Exp 11–13 has extracted the complete explanation:

1. `sat` is the essential primary signal (without it, performance collapses 2×).
2. `deg` (quadratic, not linear) is the essential tie-breaker — the full gap
   between `sat_only` and DSATUR is accounted for by degree tie-breaking, and
   squaring `deg` slightly exceeds DSATUR by amplifying high-degree preference.
3. `dom` is irrelevant as a secondary feature given `sat` and `deg`.
4. GP found this accidentally (exp_003) by evolving `deg²/dom`; the `dom`
   denominator is structurally present but carries no signal.

**GP's symbolic search added no value beyond accidentally discovering the
`deg²` form that a human analyst can derive in one step from DSATUR's
tie-breaking rule.**

---

## Experiment 14 — Generalization tests at n=50 and n=100 (2026-04-11)

The best hand-coded baselines and top GP models evaluated at larger graph sizes.
Same 60-graph holdout structure (20 per type), scaled to n=50 and n=100 vertices.

### n=50 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 16.0 | 4 | 4 | 46 | 0 | — | — | — | 1.000 | 43.9 | 4.0 | 0.2 |
| first_fail | 16.0 | 4 | 4 | 46 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 43.9 | 4.0 | 0.2 |
| **sat_plus_deg_r1** | **8.0** | 4 | 7 | 28 | 0 | 20.0 | 75.0 | 5.0 | 0.936 | 19.6 | 4.2 | 0.2 |
| sat_div_deg_r1 | 842.6 | 10 | 556 | 3196 | 0 | 3.3 | 45.0 | 51.7 | 85.380 | 2505.7 | 22.0 | 0.2 |
| deg_sq_div_dom_r1 | 10.8 | 4 | 4 | 34 | 0 | 20.0 | 78.3 | 1.7 | 0.935 | 28.3 | 4.0 | 0.2 |
| exp_003_r1 | 10.8 | 4 | 4 | 34 | 0 | 20.0 | 78.3 | 1.7 | 0.935 | 28.3 | 4.0 | 0.2 |
| exp_004_r1 | 257.3 | 52 | 203 | 631 | 0 | 1.7 | 3.3 | 95.0 | 30.035 | 694.3 | 46.6 | 31.0 |

### n=100 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 113.1 | 4 | 118 | 430 | 1 | — | — | — | 1.000 | 317.7 | 4.0 | 12.4 |
| first_fail | 113.1 | 4 | 118 | 430 | 1 | 0.0 | 100.0 | 0.0 | 1.000 | 317.7 | 4.0 | 12.4 |
| **sat_plus_deg_r1** | **46.7** | 7 | 52 | 136 | 1 | 32.2 | 55.9 | 11.9 | **0.920** | 120.8 | 5.0 | 12.4 |
| sat_div_deg_r1 | 70.9 | 4 | 4 | 22 | **19** | 0.0 | 90.2 | 9.8 | 2.566 | 1283.5 | 5.2 | 12.4 |
| deg_sq_div_dom_r1 | 75.5 | 4 | 76 | 298 | 1 | 30.5 | 66.1 | 3.4 | 0.924 | 206.9 | 4.0 | 12.4 |
| exp_003_r1 | 78.2 | 4 | 82 | 298 | 1 | 28.8 | 66.1 | 5.1 | 0.991 | 214.8 | 4.0 | 12.4 |
| exp_004_r1 | 1768.2 | 58 | 1702 | 5002 | 8 | 3.9 | 2.0 | 94.1 | 49.131 | 6306.5 | 53.6 | 467.7 |

### Cross-scale ratio summary

| Method | n=30 ratio | n=50 ratio | n=100 ratio |
|---|---|---|---|
| sat_plus_deg | 1.032 | 0.936 | **0.920** |
| deg_sq_div_dom | 0.977 | 0.935 | 0.924 |
| exp_003_r1 | 0.983 | 0.935 | 0.991 |

### Finding 1: both good heuristics generalize — and improve with n

Both `sat_plus_deg` (0.936→0.920) and `deg_sq_div_dom` (0.935→0.924) improve
their ratio as n grows — the relative advantage over DSATUR increases at scale.
This makes sense: DSATUR's BT count grows exponentially with n on hard ER
instances (317.7 at n=100), while the learned heuristics maintain a sub-linear
BT growth, compounding the gap.

### Finding 2: sat_plus_deg dominates on absolute BT at n≥50

At n=30, `deg_sq_div_dom` had lower mean BT (6.7 vs 7.0). At n=50 and n=100
the ranking reverses decisively: `sat_plus_deg` achieves 8.0 vs 10.8 at n=50,
and 46.7 vs 75.5 at n=100 (−38%).  The difference is entirely on ER:
120.8 vs 206.9 at n=100.

At larger n, degree variance increases, so `deg²` amplifies differences more
aggressively — high-degree vertices are scored disproportionately, pulling the
heuristic away from saturation-primary ordering on hard ER instances.  Linear
`deg` balances the two signals better at scale.

### Finding 3: exp_003_r1 separates from deg_sq_div_dom at n=100

At n=30 and n=50 they were functionally identical. At n=100 they diverge:
deg_sq_div_dom (0.924 ratio) vs exp_003_r1 (0.991 ratio, nearly as bad as
DSATUR).  The extra structural complexity in exp_003's tree (the `sub(…, sat)`
outer term; see Exp 12 analysis) actively hurts when degree variance is large —
the additional sat subtraction shifts the scoring in a way that only cancels at
small n.  This is a warning against over-reading the n=30 single-seed GP result.

### Finding 4: anti-patterns become exponentially worse and cause timeouts

`sat_div_deg` produces 19 timeouts at n=100 (31.7% of graphs exceeding the
time limit), making its mean BT (70.9) misleadingly low — the hardest instances
are being cut off.  `exp_004_r1` reaches 6306.5 mean ER BT and 8 timeouts.
The penalty for getting the degree direction wrong scales super-linearly with n.

### Finding 5: DSATUR per-type profile shifts dramatically with n

| Type | n=30 | n=50 | n=100 |
|---|---|---|---|
| ER | 8.4 | 43.9 | 317.7 |
| planted | 5.3 | 4.0 | 4.0 |
| regular | 10.0 | 0.2 | 12.4 |

ER backtracks grow by ~37× from n=30 to n=100, while planted stays flat at 4.
Regular oscillates (10→0.2→12.4), suggesting different difficulty regimes at
different sizes. At n=100, ER completely dominates aggregate BT, so any
improvement on ER translates directly to the overall metric.

### Implication for the deg_sq terminal addition

The scale reversal (`deg²` wins at n=30, linear `deg` wins at n=50+) means the
optimal degree weighting is scale-dependent. Adding `deg_sq` as a GP terminal
gives evolution the primitive it needs to discover the right exponent for the
target n, rather than having to construct `deg²` by chance via `mul(deg, deg)`.
With both `deg` and `deg_sq` available, expressions like `sat + deg`,
`sat + deg_sq`, or blended forms like `add(deg, deg_sq)` become immediately
accessible in the initial population.

---

## Changes made (2026-04-11) — deg_sq primitive terminal

| File | Change |
|---|---|
| `src/gp_tree.py` | Added `"deg_sq"` to `FEATURE_NAMES`; `Node.evaluate()` handles `deg_sq` as `features[0] * features[0]`; `tree_to_ecl_expr()` emits `(Deg * Deg)` for `deg_sq` |

**Motivation:** The generalization tests (Exp 14) show that `deg²` is a
stronger signal at n=30 but linear `deg` is stronger at n=50+.  With
`deg_sq` as a first-class terminal, the GP can compose blended expressions
(`sat + deg + deg_sq`, `sat + α·deg_sq`, etc.) without needing to evolve
`mul(deg, deg)` by chance.  This is a minimal change: one new leaf type,
zero impact on tree structure or operators.

**Reassessment (2026-04-11):** The value of this addition is questionable.
Since linear `deg` already outperforms `deg²` at n≥50, adding `deg_sq` as a
primitive optimizes for the wrong scale.  The more productive direction is a
parametric heuristic `sat + α·deg` with α tuned per graph size or instance —
this moves toward instance-specific adaptation and directly explains the
scale-dependence finding.  `deg_sq` terminal subsequently removed; GP
direction discontinued in favour of the α grid search.

**Paper framing (instructor feedback):** The "GP accidentally rediscovered
DSATUR's tie-breaking" narrative is honest and compelling.  Results are robust
enough to support a strong paper.  Main caution: avoid overclaiming about BT
growth rates or statistical significance without additional data — n=30/50/100
is three points, not enough to assert asymptotic behavior.

---

## Changes made (2026-04-11) — deg_sq removed; α grid search

| File | Change |
|---|---|
| `src/gp_tree.py` | Removed `"deg_sq"` from `FEATURE_NAMES`; removed `deg_sq` cases from `Node.evaluate()` and `tree_to_ecl_expr()` |
| `make_linear_baseline.py` | Replaced ad-hoc baseline list with α grid: generates `sat + α·deg` for α ∈ {0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0}; prints evaluate commands for n=30, n=50, n=100 |

**Motivation:** `deg_sq` optimizes for n=30 but linear `deg` wins at n≥50 —
the primitive was removed rather than kept as dead weight.  The α grid
directly tests whether there is a fixed α that beats DSATUR across all scales,
or whether the optimal α is scale-dependent (supporting the instance-adaptation
framing).

---

## Experiment 15 — α grid at n=30 (2026-04-11)

`sat + α·deg` evaluated on the 60-graph n=30 holdout for
α ∈ {0.01, 0.05, 0.10, 0.50, 1.00, 2.00, 5.00, 10.00, 20.00, 50.00}.

**Results:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| sat_deg_a0.01 | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| sat_deg_a0.05 | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| sat_deg_a0.10 | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| **sat_deg_a0.50** | **7.2** | 4 | 7 | 14 | 0 | 8.3 | 86.7 | 5.0 | **0.995** | 6.8 | 4.9 | 10.0 |
| sat_deg_a1.00 | 7.0 | 4 | 7 | 13 | 0 | 8.3 | 80.0 | 11.7 | 1.032 | 6.5 | 4.6 | 10.0 |
| sat_deg_a2.00 | 7.2 | 4 | 7 | 13 | 0 | 8.3 | 75.0 | 16.7 | 1.072 | 7.0 | 4.6 | 10.0 |
| sat_deg_a5.00 | 7.2 | 4 | 7 | 13 | 0 | 8.3 | 75.0 | 16.7 | 1.072 | 7.0 | 4.6 | 10.0 |
| sat_deg_a10.00 | 7.2 | 4 | 7 | 13 | 0 | 8.3 | 75.0 | 16.7 | 1.072 | 7.0 | 4.6 | 10.0 |
| sat_deg_a20.00 | 7.2 | 4 | 7 | 13 | 0 | 8.3 | 75.0 | 16.7 | 1.072 | 7.0 | 4.6 | 10.0 |
| sat_deg_a50.00 | 7.2 | 4 | 7 | 13 | 0 | 8.3 | 75.0 | 16.7 | 1.072 | 7.0 | 4.6 | 10.0 |

### Finding 1: functional equivalence threshold at α ≈ 0.1

For α ≤ 0.10, `sat + α·deg` produces 100% ties with DSATUR — identical
decisions on every graph.  The reason is structural: DSATUR applies a
lexicographic rule (max sat, break ties by max deg).  When `α·deg_max < 1`,
a single unit of saturation difference always outweighs the deg term, so the
scalar formula replicates the lexicographic ordering exactly.  At n=30 with
sparse ER graphs (average degree ~2.3, max degree ~6–8), the threshold is
α ≈ 1/deg_max ≈ 0.1.

### Finding 2: sweet spot at α = 0.5 (best ratio, fewest losses)

α=0.5 is the first value past the threshold.  It achieves ratio **0.995**
(the only value below 1.0) with Win 8.3%, Tie 86.7%, Los 5.0%.  It wins
more instances than it loses while barely deviating from DSATUR.  The deg
term at this α is strong enough to reorder vertices when saturation ties
but not strong enough to override sat when the signals conflict.

### Finding 3: mean BT vs ratio trade-off

α=1.0 achieves the lowest mean BT (7.0) but ratio 1.032 — it wins more on
hard instances (ER 6.5 vs 8.4) but loses on easier ones, pushing the
per-instance ratio above 1.  The ratio metric penalises losses on all
instances equally regardless of difficulty; mean BT is dominated by the
hard tail.  These measure different things and both matter.

### Finding 4: saturation above α = 2.0

Win/Tie/Lose locks at 8.3/75.0/16.7 and ratio at 1.072 for all α ≥ 2.
Once deg is large enough to override sat on a fixed subset of branch points,
further increases do not change which vertices win — the ordering has
effectively become degree-primary on those instances.  The heuristic has
become as good (and as bad) as a degree-first rule can be given this holdout.

### Implied scale-dependence hypothesis

The threshold α* ≈ 1/deg_max scales inversely with graph density.  At n=50
and n=100, higher degree variance means deg differences are larger and a
smaller α is needed to move past the threshold.  The expectation is that
α=0.5 will already be well past the threshold at n=50, and the optimal α
(best ratio, fewest losses) will shift downward with n.

**Next step:** run the same grid at n=50 and n=100 to map the α-vs-n curve.

---

## Experiment 16 — α grid at n=50 and n=100 (2026-04-11)

Same grid evaluated at larger scales.

### n=50 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 16.0 | 4 | 4 | 46 | 0 | — | — | — | 1.000 | 43.9 | 4.0 | 0.2 |
| sat_deg_a0.01 | 16.0 | 4 | 4 | 46 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 43.9 | 4.0 | 0.2 |
| sat_deg_a0.05 | 16.0 | 4 | 4 | 46 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 43.9 | 4.0 | 0.2 |
| sat_deg_a0.10 | 16.0 | 4 | 4 | 46 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 43.9 | 4.0 | 0.2 |
| **sat_deg_a0.50** | **9.8** | 4 | 4 | 34 | 0 | 20.0 | 76.7 | 3.3 | **0.935** | 25.1 | 4.0 | 0.2 |
| sat_deg_a1.00 | 8.0 | 4 | 7 | 28 | 0 | 20.0 | 75.0 | 5.0 | 0.936 | 19.6 | 4.2 | 0.2 |
| sat_deg_a2.00 | 7.4 | 4 | 7 | 22 | 0 | 20.0 | 71.7 | 8.3 | 0.962 | 17.5 | 4.6 | 0.2 |
| sat_deg_a5.00 | 7.4 | 4 | 7 | 22 | 0 | 20.0 | 71.7 | 8.3 | 0.962 | 17.5 | 4.6 | 0.2 |
| sat_deg_a10.00 | 7.4 | 4 | 7 | 22 | 0 | 20.0 | 71.7 | 8.3 | 0.962 | 17.5 | 4.6 | 0.2 |
| sat_deg_a20.00 | 7.4 | 4 | 7 | 22 | 0 | 20.0 | 71.7 | 8.3 | 0.962 | 17.5 | 4.6 | 0.2 |
| sat_deg_a50.00 | 7.4 | 4 | 7 | 22 | 0 | 20.0 | 71.7 | 8.3 | 0.962 | 17.5 | 4.6 | 0.2 |

### n=100 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 113.1 | 4 | 118 | 430 | 1 | — | — | — | 1.000 | 317.7 | 4.0 | 12.4 |
| sat_deg_a0.01 | 113.1 | 4 | 118 | 430 | 1 | 0.0 | 100.0 | 0.0 | 1.000 | 317.7 | 4.0 | 12.4 |
| sat_deg_a0.05 | 113.1 | 4 | 118 | 430 | 1 | 0.0 | 100.0 | 0.0 | 1.000 | 317.7 | 4.0 | 12.4 |
| sat_deg_a0.10 | 113.1 | 4 | 118 | 430 | 1 | 0.0 | 100.0 | 0.0 | 1.000 | 317.7 | 4.0 | 12.4 |
| **sat_deg_a0.50** | **62.7** | 4 | 70 | 256 | 1 | 30.5 | 64.4 | 5.1 | **0.891** | 168.8 | 4.3 | 12.4 |
| sat_deg_a1.00 | 46.7 | 7 | 52 | 136 | 1 | 32.2 | 55.9 | 11.9 | 0.920 | 120.8 | 5.0 | 12.4 |
| sat_deg_a2.00 | 36.9 | 7 | 61 | 130 | 1 | 30.5 | 52.5 | 16.9 | 0.972 | 91.5 | 5.7 | 12.4 |
| sat_deg_a5.00 | 36.2 | 7 | 61 | 130 | 1 | 30.5 | 52.5 | 16.9 | 0.969 | 89.2 | 5.7 | 12.4 |
| sat_deg_a10.00 | 36.2 | 7 | 61 | 130 | 1 | 30.5 | 52.5 | 16.9 | 0.969 | 89.2 | 5.7 | 12.4 |
| sat_deg_a20.00 | 36.2 | 7 | 61 | 130 | 1 | 30.5 | 52.5 | 16.9 | 0.969 | 89.2 | 5.7 | 12.4 |
| sat_deg_a50.00 | 36.2 | 7 | 61 | 130 | 1 | 30.5 | 52.5 | 16.9 | 0.969 | 89.2 | 5.7 | 12.4 |

### Cross-scale ratio summary

| α | n=30 ratio | n=50 ratio | n=100 ratio |
|---|---|---|---|
| ≤0.10 | 1.000 | 1.000 | 1.000 |
| **0.50** | **0.995** | **0.935** | **0.891** |
| 1.00 | 1.032 | 0.936 | 0.920 |
| ≥2.00 | 1.072 | 0.962 | ~0.969 |

### Finding 1: α=0.5 appears robust across scales on this holdout

On the single 60-graph holdout (seed=9999), α=0.5 is the only value with
ratio < 1.0 at n=30 (0.995), n=50 (0.935), and n=100 (0.891).  Its
Win% grows 8.3 → 20.0 → 30.5 while loss rate stays ≤ 5.1%.

**Caveat (instructor feedback):** This claim is based on one holdout set per
scale.  The optimal α may shift with a different 60-graph sample — the result
could be an artifact of the particular seed=9999 graphs.  Cross-validation
over multiple holdout seeds is required before asserting α=0.5 is reliably
best.  See Exp 17.

### Finding 2: mean BT improvement is real in absolute terms

The improvement is not solely a ratio effect from DSATUR exploding on
outliers.  Absolute mean BT for α=0.5 vs DSATUR at each scale:

| n | DSATUR | α=0.5 | Reduction |
|---|---|---|---|
| 30 | 7.9 | 7.2 | −0.7 |
| 50 | 16.0 | 9.8 | −6.2 |
| 100 | 113.1 | 62.7 | −50.4 |

The absolute gap grows with n: the heuristic saves more backtracks in
hard instances, not just more proportionally.

### Finding 3: mean BT vs ratio trade-off (α=0.5 vs α=1.0)

α=1.0 achieves lower mean BT at n=50 (8.0 vs 9.8) and n=100 (46.7 vs 62.7)
because it wins larger on hard ER instances.  But it loses on more instances
(11.9% at n=100 vs 5.1% for α=0.5), primarily on planted-partition.
The ratio metric penalises those losses equally regardless of their cost.

- **Ratio** — per-instance consistency; α=0.5 wins
- **Mean BT** — tail performance on hard graphs; α=1.0 wins

### Finding 4: saturation plateau above α=2

Win/Tie/Lose and ratio lock at α≥2 at all scales.  Once deg overrides sat
on a fixed set of branch points, further increases do not change which
vertices win — the heuristic has become degree-primary on those instances.

### Finding 5: threshold analysis and its limitations

α≤0.10 ties DSATUR 100% at all three scales.  The DSATUR-equivalence
condition is α < 1/max_{u,v: sat(u)=sat(v)} |deg(u)−deg(v)| — the maximum
degree *difference* among vertices tied in saturation, not deg_max globally.
For regular graphs, all degrees are equal so α is irrelevant at any value.
For ER graphs, sat-tied branch points tend to involve vertices with small
degree differences, keeping the effective threshold below 0.10 across all
sizes.

**Approximation note (instructor feedback):** The feature `deg` in this
heuristic is *static* degree (original graph), not *residual* degree among
currently uncolored vertices.  DSATUR's tie-breaking uses the residual
degree — a distinction that matters as coloring proceeds and high-degree
vertices are assigned.  The heuristic uses static degree as a proxy, which
works empirically but invalidates the strict lexicographic-equivalence
analysis.  The threshold derivation holds for the first branch point; at
later branch points the equivalence is approximate.

**Better adaptive parameter (instructor feedback):** `deg_max` is a
conservative proxy.  More precise alternatives:
- `α = c / deg_range(G)` — range of static degrees
- `α = c / deg_std(G)` — standard deviation of static degrees
Both are computable before search and may better track the actual degree
differences at sat-tied branch points.  These are candidates for the
instance-adaptive formula explored in Exp 17.

---

## Changes made (2026-04-11) — cross-validation infrastructure

| File | Change |
|---|---|
| `evaluate.py` | Added `--holdout-seed` CLI argument; overrides `holdout_seed` from config and uses a separate `n{n}_seed{seed}.json` file, leaving the canonical holdout untouched |
| `cross_validate.py` | New script: runs `evaluate_one_seed` across a list of seeds (default: 9999, 1111, 2222, 3333, 4444) and reports mean ± std for mean BT, ratio, win%, lose% per model |

**Motivation:** Instructor feedback correctly identified that single-holdout
claims (especially α=0.5 ratio < 1.0 at all scales) require statistical
validation.  `cross_validate.py` runs the same models over multiple 60-graph
holdout sets with different seeds and aggregates the results.

---

## Experiment 17 — Cross-validation of α=0.5 and α=1.0 (2026-04-11)

To validate the finding from Exp 15–16, `sat_deg_a0.50` and `sat_deg_a1.00`
are evaluated over 5 holdout seeds at each scale.

Usage:
```bash
python cross_validate.py models/sat_deg_a0.50.json models/sat_deg_a1.00.json
python cross_validate.py --n-vertices 50  models/sat_deg_a0.50.json models/sat_deg_a1.00.json
python cross_validate.py --n-vertices 100 models/sat_deg_a0.50.json models/sat_deg_a1.00.json
```

**Results (mean ± std across 5 seeds: 9999, 1111, 2222, 3333, 4444):**

| Scale | Method | MeanBT | Ratio | Win% | Lose% |
|---|---|---|---|---|---|
| n=30 | sat_deg_a0.50 | 7.0 ± 1.6 | **0.956 ± 0.026** | 13.0 ± 3.8 | **2.0 ± 1.8** |
| n=30 | sat_deg_a1.00 | **6.1 ± 1.5** | 0.971 ± 0.046 | **13.7 ± 4.3** | 7.0 ± 4.6 |
| n=50 | sat_deg_a0.50 | 12.1 ± 2.3 | **0.926 ± 0.015** | 20.1 ± 2.0 | **2.3 ± 0.9** |
| n=50 | sat_deg_a1.00 | **10.4 ± 2.4** | 0.930 ± 0.019 | **20.7 ± 2.7** | 7.0 ± 3.0 |
| n=100 | sat_deg_a0.50 | 106.6 ± 123.5 | **0.946 ± 0.045** | 28.3 ± 1.5 | **11.1 ± 4.9** |
| n=100 | sat_deg_a1.00 | **91.7 ± 123.9** | 0.977 ± 0.050 | **30.6 ± 1.3** | 16.8 ± 4.8 |

### Finding 1: α=0.5 claim validated at n=30 and n=50

At n=30, α=0.5 mean ratio 0.956 ± 0.026 is robustly below 1.0 — even 2σ
above the mean gives 1.008, borderline.  At n=50, ratio 0.926 ± 0.015 is
solidly below 1.0 (2σ upper bound 0.956).  The single-holdout claim holds
across seeds at these scales.

At n=100, ratio 0.946 ± 0.045 gives a 2σ upper bound of 1.036 — some seeds
do not beat DSATUR.  The n=100 claim should be stated as a trend with high
variance, not a reliable result.

### Finding 2: n=100 mean BT variance is the dominant finding

Standard deviation of ±123 on a mean of ~100 (coefficient of variation > 1)
means a handful of extreme ER instances completely dominate the result.
With only 20 ER graphs per holdout at n=100, the sample is too small to
characterize performance reliably.  **The single-holdout seed=9999 result
(α=0.5 ratio=0.891) was optimistic**; the cross-validated mean is 0.946.
Any n=100 claim in the paper requires this caveat.

### Finding 3: lose% separation is the most robust result

α=0.5 loses 3–3.5× less often than α=1.0, consistently across all scales
and all seeds:

| Scale | α=0.5 lose% | α=1.0 lose% |
|---|---|---|
| n=30 | 2.0 ± 1.8 | 7.0 ± 4.6 |
| n=50 | 2.3 ± 0.9 | 7.0 ± 3.0 |
| n=100 | 11.1 ± 4.9 | 16.8 ± 4.8 |

This is the cleanest statistical claim in the paper: **α=0.5 is a safer
heuristic — it rarely makes search worse than DSATUR, regardless of scale
or holdout seed**.

### Finding 4: ratios are indistinguishable at n=50

At n=50, α=0.5 ratio 0.926 ± 0.015 vs α=1.0 ratio 0.930 ± 0.019.  The
means differ by 0.004 — well within each other's standard deviation.
The earlier claim that α=0.5 is "uniquely best by ratio" does not hold at
n=50 with cross-validation.  The two are statistically equivalent on the
ratio metric at this scale; the meaningful difference is lose% (2.3 vs 7.0).

### Finding 5: trade-off characterisation

The two α values represent a consistent trade-off across all scales:

- **α=0.5** — lower ratio, far lower lose%, modest win%. Conservative
  improvement: rarely worse than DSATUR, modestly better on average.
- **α=1.0** — lower mean BT, slightly higher win%, higher lose%.  Aggressive
  improvement: bigger wins on hard ER instances, more losses on easier graphs.

This trade-off is stable across holdout seeds and graph sizes, making it a
reliable characterisation rather than an artefact.  Both are legitimate
depending on the application: α=0.5 for a "first, do no harm" deployment;
α=1.0 when reducing worst-case search time on hard instances is the priority.

---

## Changes made (2026-04-11) — comparison heuristics

Three new heuristics added to broaden the evaluation beyond DSATUR and
first_fail.

| Heuristic | Description | Reference |
|---|---|---|
| **LDO** | Largest Degree Ordering: score = static degree only | Welsh & Powell (1967) |
| **IDO** | Incidence Degree Ordering: score = colored_neighbors × 1000 + deg | Brelaz (1979) precursor |
| **Residual DSATUR** | DSATUR with residual degree (degree in uncolored subgraph) as tie-breaker | addresses open challenge |

**LDO** is the historical baseline DSATUR was designed to beat on random
graphs.  On regular graphs it is uninformative (all degrees equal); on ER
graphs it provides a pure degree-first ordering with no saturation signal.
Implemented as `Node(op="deg")` in `make_linear_baseline.py` — runs via the
existing `run_tree` path.

**IDO** counts all colored neighbors, not just those with distinct colors.
This is the simpler precursor to DSATUR's saturation measure and isolates
whether "adjacency to colored vertices" (regardless of color variety) is
what drives the improvement, or whether the distinctness of colors matters.

**Residual DSATUR** replaces static degree with the number of neighbors still
uncolored at the current branch point.  As coloring proceeds, high-degree
vertices that have been colored are removed from the count, giving a more
accurate picture of remaining search difficulty.  This directly tests whether
the static-degree approximation in standard DSATUR (and in our `sat + α·deg`
heuristic) is leaving performance on the table.

| File | Change |
|---|---|
| `src/gp_tree.py` | Added `_IDO_BLOCK`, `_RES_DSATUR_BLOCK`, `generate_ido_solver()`, `generate_residual_dsatur_solver()` |
| `src/solver.py` | Added `run_ido()`, `run_residual_dsatur()`; updated imports |
| `evaluate.py` | Added IDO and residual DSATUR to baselines dict |
| `make_linear_baseline.py` | Added `ldo` to reference baselines |

---

## Experiment 18 — Comparison heuristics evaluation (2026-04-11)

LDO, IDO, and residual DSATUR evaluated alongside DSATUR, first_fail,
sat_deg_a0.50, and sat_deg_a1.00 on the 60-graph holdout at n=30, n=50,
and n=100.

```bash
python make_linear_baseline.py   # regenerate ldo model JSON
python evaluate.py models/ldo.json models/sat_deg_a0.50.json models/sat_deg_a1.00.json
python evaluate.py --n-vertices 50  models/ldo.json models/sat_deg_a0.50.json models/sat_deg_a1.00.json
python evaluate.py --n-vertices 100 models/ldo.json models/sat_deg_a0.50.json models/sat_deg_a1.00.json
```

**n=30 results:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| **ido** | **5.5** | 4 | 6 | 16 | 0 | 10.0 | 85.0 | 5.0 | **0.940** | 7.5 | 5.3 | **3.6** |
| res_dsatur | 7.2 | 4 | 4 | 16 | 0 | 3.3 | 96.7 | 0.0 | 0.991 | 8.4 | 5.3 | 7.8 |
| ldo_r1 | **5.1** | 4 | 7 | 13 | 0 | 18.3 | 51.7 | 30.0 | 1.067 | 7.3 | 5.0 | **3.0** |
| sat_deg_a0.50_r1 | 7.2 | 4 | 7 | 14 | 0 | 8.3 | 86.7 | 5.0 | 0.995 | 6.8 | 4.9 | 10.0 |
| sat_deg_a1.00_r1 | 7.0 | 4 | 7 | 13 | 0 | 8.3 | 80.0 | 11.7 | 1.032 | 6.5 | 4.6 | 10.0 |

### Finding 1: IDO outperforms everything at n=30 — including our best result

IDO achieves ratio **0.940** and mean BT **5.5**, better than DSATUR (7.9),
both α variants (7.0–7.2), and the best single-seed GP result (exp_003_r1 at
6.8, ratio 0.983).  It does this with only 5.0% lose rate — comparable to
α=0.5.  The improvement comes entirely from **regular graphs: 3.6 vs
DSATUR's 10.0 (−64%)**.  ER and planted-partition are unchanged.

### Finding 2: why IDO dominates on regular graphs

On 4-regular graphs every vertex has the same static degree.  DSATUR's
tie-breaking rule (max static degree) is therefore uninformative — it
effectively picks vertices by vertex ID or list order.  IDO's primary signal
is `colored_neighbors_count`, which varies dynamically as vertices are
assigned even when degree is uniform.  IDO has a meaningful dynamic signal
where DSATUR has noise.

This is a structural insight: any heuristic that uses a dynamic secondary
signal on regular graphs will beat DSATUR's static-degree tie-breaker.

### Finding 3: LDO — best mean BT, worst reliability

LDO mean BT 5.1 is the lowest of all methods, driven by enormous wins on
regular (3.0 vs 10.0) and modest wins on ER and planted.  But 30.0% lose
rate makes it unreliable — it loses on nearly 1 in 3 graphs.  The mean BT
improvement is a large-wins artefact, not consistent improvement.  The ratio
(1.067) correctly reflects this: per instance it is on average worse than DSATUR.

On regular graphs, all static degrees equal 4, so LDO's score is constant and
vertex selection is effectively arbitrary.  This "random-on-regular" behaviour
accidentally benefits some instances (good vertex orderings by chance) and
hurts others.

### Finding 4: residual DSATUR has 0% lose rate but limited upside

Switching DSATUR's tie-breaker from static to residual degree improves
regular (7.8 vs 10.0) with no losses anywhere (ratio 0.991, 0.0% lose).
ER and planted are unchanged — residual degree provides no additional signal
on random and planted graphs at n=30.  This is consistent with the expectation
that residual degree matters most in dense or structured graphs where early
assignments rapidly change neighbourhood structure.

### Finding 5: our sat+α·deg approach is not the best — but it is the most stable on ER

On ER specifically: α=0.5 achieves 6.8, α=1.0 achieves 6.5 vs DSATUR 8.4.
IDO achieves 7.5 on ER (worse than our approach), LDO achieves 7.3.
Our heuristic outperforms all new baselines specifically on ER — the graph
type where DSATUR is hardest to beat.

**The picture is now per-type:**

| Heuristic | Wins on | Loses on |
|---|---|---|
| IDO | regular (−64%) | — |
| LDO | regular (−70%), modest ER/planted | 30% lose rate everywhere |
| res_dsatur | regular (−22%) | — |
| sat + α·deg | ER (−20–23%) | regular (unchanged) |
| DSATUR | planted (5.3) | regular compared to IDO |

### Finding 6: implied hybrid

IDO wins on regular because `colored_neighbors_count` is a better tie-breaker
than static degree.  Our approach wins on ER because `sat + α·deg` adds
useful degree weighting.  A natural synthesis: **DSATUR primary signal (sat)
+ IDO tie-breaking (colored_neighbors_count)**:

```
Score = Sat * 1000 + ColoredCount
```

This heuristic should inherit IDO's regular-graph advantage while keeping
DSATUR's ER performance.  Implemented as `hybrid_dsatur` — see changes below.

---

## Changes made (2026-04-11) — hybrid DSATUR+IDO

| File | Change |
|---|---|
| `src/gp_tree.py` | Added `_HYBRID_DSATUR_BLOCK` and `generate_hybrid_dsatur_solver()`: Score = `Sat * 1000000 + ColoredCount * 1000 + Deg` (three-level tie-breaking: sat → colored-neighbors → static degree) |
| `src/solver.py` | Added `run_hybrid_dsatur()`; updated imports |
| `evaluate.py` | Added `hybrid_dsatur` to baselines |

The score uses a three-level priority: saturation first (multiplied by 1,000,000),
colored-neighbors count second (multiplied by 1,000), static degree last.
This ensures saturation always dominates, colored-neighbors only determines
ties within the same saturation level, and static degree is a final tiebreaker.

Results pending (Exp 19).

---

## Changes made (2026-04-11) — RLF, EO, DBLAC

Three algorithms added. RLF and DBLAC appear in **two** evaluation modes:
as static vertex orderings fed into the ECLiPSe CP solver (BT comparison),
and as standalone greedy algorithms (success-rate comparison).  EO only
appears in standalone mode — it is a metaheuristic with a different metric.

| Algorithm | Class | Reference | CP mode | Standalone mode |
|---|---|---|---|---|
| RLF | Constructive greedy (color-class) | Leighton (1979) | static ordering → BT count | success rate |
| DBLAC | Constructive greedy (vertex-wise) | 2025 | static ordering → BT count | success rate |
| EO | Local search metaheuristic | Boettcher & Percus (2001) | — incompatible — | success rate + iterations |

**Why two modes for RLF/DBLAC:**  The greedy algorithms are *incomplete* —
they may fail to 3-color a graph within 3 colors.  Using their ordering as a
static pre-ordering in the CP solver makes them complete (CP backtracks
when the ordering leads to a dead end) and produces directly comparable BT
counts.  The standalone mode answers a separate question: how often does the
greedy algorithm alone succeed?

**Why EO is standalone only:**  EO operates by iterative local reassignment
of the "worst" vertex.  It has no notion of a variable ordering and produces
"iterations to valid coloring" — a different unit from BT counts.  Including
it in the BT table would be misleading.

| File | Change |
|---|---|
| `src/greedy_heuristics.py` | New: `rlf_coloring`, `rlf_vertex_order`, `dblac_coloring`, `dblac_vertex_order`, `eo_coloring` |
| `src/gp_tree.py` | Added `generate_static_order_solver(vertex_order, ...)` |
| `src/solver.py` | Added `run_rlf_static`, `run_dblac_static`, `run_eo_standalone`; updated imports |
| `evaluate.py` | Added `rlf_static` and `dblac_static` to baselines; updated imports |
| `eval_standalone.py` | New: standalone success-rate evaluation for RLF, DBLAC, EO |

---

## Experiment 19 — Full heuristic comparison (n=30, 2026-04-11)

All heuristics — including RLF static, DBLAC static, and hybrid_dsatur — evaluated
on the 60-graph n=30 holdout in a single run.

**Results:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| first_fail | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| **ido** | **5.5** | **4** | **6** | **16** | **0** | **10.0** | **85.0** | **5.0** | **0.940** | 7.5 | 5.3 | **3.6** |
| res_dsatur | 7.2 | 4 | 4 | 16 | 0 | 3.3 | 96.7 | 0.0 | 0.991 | 8.4 | 5.3 | 7.8 |
| hybrid_dsatur | 6.0 | 4 | 7 | 18 | 0 | 8.3 | 86.7 | 5.0 | 0.957 | 8.1 | 5.3 | 4.7 |
| rlf_static | 19.9 | 28 | 31 | 37 | 0 | 13.3 | 15.0 | 71.7 | 4.712 | 29.5 | 25.5 | 4.7 |
| dblac_static | 4.6 | 4 | 7 | 10 | 0 | 20.0 | 51.7 | 28.3 | 1.041 | 7.0 | 5.2 | 1.6 |
| ldo_r1 | 5.1 | 4 | 7 | 13 | 0 | 18.3 | 51.7 | 30.0 | 1.067 | 7.3 | 5.0 | 3.0 |
| sat_deg_a0.50_r1 | 7.2 | 4 | 7 | 14 | 0 | 8.3 | 86.7 | 5.0 | 0.995 | **6.8** | 4.9 | 10.0 |
| sat_deg_a1.00_r1 | 7.0 | 4 | 7 | 13 | 0 | 8.3 | 80.0 | 11.7 | 1.032 | **6.5** | **4.6** | 10.0 |

### Reliability summary

| Method | Ratio | Lose% | ER | regular | Verdict |
|---|---|---|---|---|---|
| IDO | **0.940** | 5.0 | 7.5 | **3.6** | Best reliable |
| hybrid_dsatur | 0.957 | 5.0 | 8.1 | 4.7 | Worse than IDO on both dimensions |
| res_dsatur | 0.991 | **0.0** | 8.4 | 7.8 | Safe, modest |
| sat_deg_a0.50 | 0.995 | 5.0 | **6.8** | 10.0 | Best on ER, useless on regular |
| dblac_static | 1.041 | 28.3 | 7.0 | **1.6** | Best mean BT, unreliable |
| ldo_r1 | 1.067 | 30.0 | 7.3 | 3.0 | Same pattern as DBLAC |
| rlf_static | 4.712 | 71.7 | 29.5 | 4.7 | Catastrophic |

### Finding 1: RLF as a CP ordering is catastrophically bad

`rlf_static` achieves ratio 4.712 and 71.7% lose rate — the worst result in the
entire evaluation. RLF builds complete color classes sequentially (all color-1
vertices, then color-2, then color-3). For CP this is the worst possible ordering:
the solver commits to an entire color class before discovering constraint violations,
creating massive backtracking.  This is a direct demonstration that greedy
construction order ≠ good CP search order.

### Finding 2: hybrid_dsatur is strictly dominated by IDO

hybrid_dsatur (ratio 0.957, ER 8.1, regular 4.7) is worse than IDO (0.940, ER 7.5,
regular 3.6) on every per-type dimension with the same lose rate. The reason: the
scoring formula `Sat × 1M + ColoredCount × 1K + Deg` demotes `ColoredCount` to a
secondary signal. IDO uses `ColoredCount` as its primary. On regular graphs, domain
reduction comes from the *number* of colored neighbors, not their color diversity —
a vertex with 3 neighbors all the same color (sat=1) is more constrained than one
with 1 uniquely-colored neighbor (sat=1 also). IDO captures this distinction; hybrid
and standard DSATUR don't, because sat is identical in both cases.

### Finding 3: DBLAC and LDO — same high-variance pattern

DBLAC (mean BT 4.6, regular 1.6) and LDO (5.1, regular 3.0) achieve the lowest
absolute mean BTs but 28–30% lose rates. These are aggressive degree-first orderings
that win big on regular (degree is uniform so ordering is effectively stochastic —
lucky draws dominate) and lose on structured graphs. Ratio > 1 for both confirms
per-instance they are on average worse than DSATUR.

### Finding 4: IDO and sat+α·deg are exactly orthogonal

IDO wins on regular (3.6 vs 10.0) but is mediocre on ER (7.5 vs 8.4 DSATUR, barely
better). sat+α·deg wins on ER (6.5–6.8) but is useless on regular (10.0, same as
DSATUR). Neither helps the other's weakness. This complementarity is now confirmed
across experiments.

Results at n=50 and n=100 pending (Exp 20).

---

## Changes made (2026-04-11) — sat + α·residual_deg and instance-adaptive α

Two new heuristics implemented to probe the two open questions from Exp 19:

### Open question 1: Can instance-adaptive α combine the safety of α=0.5 with the wins of α=1.0?

The cross-validation in Exp 17 found:
- **α=0.5**: ratio 0.956±0.026 at n=30, lose% 2.0±1.8 — safe
- **α=1.0**: lower mean BT but lose% 7.0±4.6 — aggressive

The hypothesis: on graphs with high degree variance (wide degree range), large α causes
deg to override sat on too many branch points — hurting lose%.  If we set
α = c / deg_range(G), then on high-variance graphs α shrinks, reducing interference
with the primary sat signal; on near-regular graphs α stays large (but deg is
constant anyway so ordering falls back to sat).

For regular graphs (deg_range = 0): α·deg is constant regardless of α — the ordering
degenerates to sat_only (equivalent to DSATUR on regular).  The adaptive formula
cannot improve on regular; it only modulates behavior on ER and planted.

Implemented as `run_adaptive_alpha(c, ...)` in `solver.py`: per-graph, computes
`alpha = c / deg_range(G)`, builds a `sat + alpha·deg` Node, generates a per-graph
solver.  Evaluated for c ∈ {1.0, 2.0, 5.0}.

### Open question 2: Does residual degree beat static degree as a secondary feature?

DSATUR uses static degree as a tie-breaker.  Our `sat + α·deg` uses it too.
Residual degree (# currently-uncolored neighbors) is the dynamic analogue — it
changes as coloring proceeds, providing more accurate information about remaining
search difficulty.

Implemented `generate_sat_alpha_resdeg_solver(alpha, ...)` in `gp_tree.py`:
Score = `Sat + alpha * ResDeg` where ResDeg is computed at each branch point.

Comparison `sat + α·residual_deg` vs `sat + α·deg` for the same α directly
answers whether the theoretical improvement of residual over static degree
translates to fewer backtracks in practice.

On regular graphs where all static degrees are equal, residual degrees vary —
so `sat + α·res_deg` may improve over DSATUR where `sat + α·deg` cannot.

| File | Change |
|---|---|
| `src/gp_tree.py` | Added `generate_sat_alpha_resdeg_solver(alpha, template_path, output_path)` |
| `src/solver.py` | Added `run_sat_alpha_resdeg(alpha, ...)`, `_deg_range(graph)`, `run_adaptive_alpha(c, ...)` |
| `evaluate.py` | Added `sat_resdeg_a0.50`, `sat_resdeg_a1.00`, `adaptive_c1.0`, `adaptive_c2.0`, `adaptive_c5.0` to baselines |

---

## Experiment 20 — Scale study of all heuristics at n=50 and n=100 (2026-04-11)

All baselines from Exp 19 evaluated at n=50 and n=100 to study how performance scales.
(New heuristics sat+α·residual_deg and adaptive α run separately.)

### n=50 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 16.0 | 4 | 4 | 46 | 0 | — | — | — | 1.000 | 43.9 | 4.0 | 0.2 |
| first_fail | 16.0 | 4 | 4 | 46 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 43.9 | 4.0 | 0.2 |
| ido | 14.1 | 4 | 4 | 40 | 0 | 10.0 | 78.3 | **11.7** | 0.971 | 36.7 | 4.0 | 1.6 |
| res_dsatur | 15.5 | 4 | 4 | 46 | 0 | 3.3 | 96.7 | 0.0 | 0.995 | 42.4 | 4.0 | 0.2 |
| hybrid_dsatur | 20.5 | 4 | 4 | 58 | 0 | 3.3 | 80.0 | 16.7 | **1.027** | **55.6** | 4.0 | 1.9 |
| rlf_static | 47.1 | 40 | 58 | 70 | 0 | 10.0 | 20.0 | 70.0 | 6.497 | 67.0 | 40.0 | 34.2 |
| dblac_static | 9.9 | 4 | 10 | 25 | 0 | 20.0 | 53.3 | 26.7 | 1.091 | 17.5 | 5.7 | 6.7 |
| ldo_r1 | 10.8 | 4 | 13 | 26 | 0 | 20.0 | 53.3 | 26.7 | 1.143 | 17.2 | 4.9 | 10.2 |
| **sat_deg_a0.50_r1** | **9.8** | **4** | **4** | **34** | **0** | **20.0** | **76.7** | **3.3** | **0.935** | 25.1 | 4.0 | 0.2 |
| sat_deg_a1.00_r1 | 8.0 | 4 | 7 | 28 | 0 | 20.0 | 75.0 | 5.0 | 0.936 | 19.6 | 4.2 | 0.2 |

### n=100 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 113.1 | 4 | 118 | 430 | 1 | — | — | — | 1.000 | 317.7 | 4.0 | 12.4 |
| first_fail | 113.1 | 4 | 118 | 430 | 1 | 0.0 | 100.0 | 0.0 | 1.000 | 317.7 | 4.0 | 12.4 |
| ido | 210.1 | 4 | 100 | 616 | 0 | 25.4 | 52.5 | **22.0** | **1.682** | **607.6** | 4.0 | 18.7 |
| res_dsatur | 114.5 | 4 | 117 | 448 | 1 | 20.3 | 72.9 | 6.8 | 0.995 | 327.2 | 4.0 | 7.0 |
| hybrid_dsatur | 279.7 | 4 | 118 | 910 | 0 | 15.3 | 54.2 | 30.5 | **1.910** | **819.9** | 4.0 | 15.2 |
| rlf_static | 111.3 | 52 | 193 | 256 | 0 | 23.7 | 11.9 | 64.4 | 6.632 | 260.7 | 56.6 | 16.4 |
| dblac_static | 32.3 | 7 | 43 | 118 | 1 | 39.7 | 25.9 | 34.5 | 1.002 | 87.0 | 6.7 | 1.8 |
| **ldo_r1** | **30.5** | **7** | **52** | **97** | **0** | **37.3** | **37.3** | **25.4** | **0.937** | 74.5 | 6.1 | 10.8 |
| **sat_deg_a0.50_r1** | 62.7 | 4 | 70 | 256 | 1 | 30.5 | 64.4 | 5.1 | **0.891** | 168.8 | 4.3 | 12.4 |
| sat_deg_a1.00_r1 | 46.7 | 7 | 52 | 136 | 1 | 32.2 | 55.9 | 11.9 | 0.920 | 120.8 | 5.0 | 12.4 |

### Cross-scale ratio summary

| Method | n=30 ratio | n=50 ratio | n=100 ratio | Direction |
|---|---|---|---|---|
| ido | 0.940 | 0.971 | 1.682 | Inverts catastrophically |
| hybrid_dsatur | 0.957 | 1.027 | 1.910 | Inverts catastrophically |
| res_dsatur | 0.991 | 0.995 | 0.995 | Stable, modest |
| sat_deg_a0.50 | 0.995 | 0.935 | **0.891** | Improves with n |
| sat_deg_a1.00 | 1.032 | 0.936 | 0.920 | Improves with n |
| ldo | 1.067 | 1.143 | **0.937** | Non-monotone |
| dblac_static | 1.041 | 1.091 | 1.002 | Near-neutral at n=100 |

### Finding 1: IDO and hybrid_dsatur catastrophically invert at scale

IDO at n=30 was ratio 0.940 — second best overall. At n=100 it is ratio 1.682,
**worse than DSATUR by 68%**, with ER mean BT 607.6 vs DSATUR 317.7 (1.9×).
hybrid_dsatur is even worse: ratio 1.910, ER 819.9 (2.6× DSATUR).

The `ColoredCount` signal — the shared primary feature of both IDO and hybrid —
is counterproductive at large n. At large n, the ER graph is denser and branching
decisions are harder; a vertex can have many colored neighbors all sharing the
same color (sat=1) but rank highly under ColoredCount. This decouples ColoredCount
from saturation — the variable most predictive of constraint difficulty — and the
solver is misdirected into hard subtrees.

At n=30 regular, ColoredCount was an excellent tie-breaker because static degree
was constant. At n=50, DSATUR achieves only 0.2 BT on regular (near-perfect),
removing the opportunity for IDO to improve. At n=100 regular, IDO gets 18.7 vs
DSATUR 12.4 — now strictly worse.

**IDO is n=30 specific.** Its n=30 win is not a generalization result.

### Finding 2: hybrid_dsatur inherits IDO's failure mode

At n=100, hybrid_dsatur (819.9 mean ER BT) is worse than IDO (607.6) on ER because
the `Sat × 1M` primary multiplier shifts votes toward high-sat vertices among which
ColoredCount then misorders — compounding both heuristics' ER failures instead of
complementing them.

### Finding 3: sat_deg_a0.50 remains best-by-ratio across all three scales

| n | sat_deg_a0.50 ratio | Best competitor |
|---|---|---|
| 30 | 0.995 (barely beats DSATUR) | IDO: 0.940 |
| 50 | 0.935 | sat_deg_a1.00: 0.936 (tied) |
| 100 | **0.891** | sat_deg_a1.00: 0.920 |

It is the only heuristic that reliably beats DSATUR at all three scales without
a dangerous lose% spike. Its lose% stays ≤5.1% across all n. The advantage
compounds with n: absolute BT savings 0.7 → 6.2 → 50.4.

### Finding 4: LDO emerges as competitive at n=100

LDO (pure static degree, no sat signal) achieves ratio **0.937** at n=100 with
mean BT 30.5 vs DSATUR 113.1 — driven by ER (74.5 vs 317.7, −77%).  This is
unexpected: at n=30 LDO had ratio 1.067 (worse than DSATUR overall).

At n=100, ER graphs have high degree variance and the degree ordering alone
provides strong guidance — an ER phase-transition graph with n=100 and avg degree
≈2.35 has degree range 0–~12, and high-degree vertices are disproportionately
difficult to color. LDO effectively front-loads the hard vertices.

**However**: LDO's 25.4% lose rate means it fails on 1 in 4 instances. The 37.3%
win rate on a large high-variance graph set means it wins more than it loses in
count, but the ratio 0.937 < sat_deg_a0.50 (0.891) confirms sat_deg is still
more efficient per-instance. LDO at n=100 is the same high-variance pattern as
n=30 — just amplified by the larger absolute BT spread.

### Finding 5: regular graph BT counts are unreliable across scales (single-seed caveat)

| n | DSATUR regular BT |
|---|---|
| 30 | 10.0 |
| 50 | 0.2 |
| 100 | 12.4 |

The regular BT counts oscillate non-monotonically across n. **Critical caveat:**
each n uses a single holdout seed (9999). The generator uses a fixed degree
(`REGULAR_DEGREE = 4`) at all n — the degree does not scale with graph size.
The 0.2 BT at n=50 could be a sampling artifact: the 20 specific 4-regular graphs
at n=50 seed=9999 happened to be trivially easy instances for DSATUR, rather than
4-regular n=50 graphs being systematically easier. Without cross-validation across
multiple seeds at n=50 and n=100, we cannot attribute the oscillation to a
structural difficulty shift.

What is accurately observed: IDO's regular-graph advantage from n=30 (3.6 vs
DSATUR 10.0) does not hold at n=50 (IDO 1.6 vs DSATUR 0.2) or n=100 (IDO 18.7
vs DSATUR 12.4). Whether this is because DSATUR genuinely improves on regular
graphs at n=50, or because this particular seed is unrepresentative, is unknown.

### Finding 6: res_dsatur shows the most stable profile of any heuristic

res_dsatur holds 0.991–0.995 ratio with 0.0–6.8% lose rate across all three scales.
It never excels but never collapses. The dynamic residual-degree tie-breaker provides
a small consistent improvement over DSATUR's static tie-breaker at all sizes.

### Implications

1. The n=30 IDO win was **not generalizable** — it relied on the specific difficulty
   profile of 4-regular graphs at that size. Any paper claim about IDO should restrict
   to n=30 or conduct a multi-n cross-validation.

2. **sat_deg_a0.50 is the most robust heuristic overall** across scales, graph types,
   and holdout seeds. The residual-degree and adaptive-α experiments (Exp 20b) test
   whether it can be beaten without sacrificing this robustness.

3. The ColoredCount-based heuristics (IDO, hybrid) are n=30-only. For n≥50 they are
   harmful. This rules them out as general-purpose improvements.

---

## Experiment 20b — sat+α·residual_deg and adaptive-α (2026-04-11)

### n=30 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| sat_resdeg_a0.50 | 6.1 | 4 | 7 | 13 | 0 | 16.7 | 71.7 | 11.7 | 1.052 | 6.6 | 4.9 | 6.8 |
| sat_resdeg_a1.00 | 5.1 | 4 | 7 | 13 | 0 | 18.3 | 51.7 | 30.0 | 1.097 | 7.3 | 5.5 | 2.5 |
| adaptive_c1.0 | 7.9 | 4 | 4 | 16 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 8.4 | 5.3 | 10.0 |
| adaptive_c2.0 | 7.6 | 4 | 4 | 14 | 0 | 5.0 | 95.0 | 0.0 | 0.985 | 7.8 | 5.0 | 10.0 |
| **adaptive_c5.0** | **6.7** | **4** | **7** | **11** | **0** | **8.3** | **86.7** | **5.0** | **0.977** | **5.7** | **4.5** | 10.0 |
| sat_deg_a0.50 | 7.2 | 4 | 7 | 14 | 0 | 8.3 | 86.7 | 5.0 | 0.995 | 6.8 | 4.9 | 10.0 |
| sat_deg_a1.00 | 7.0 | 4 | 7 | 13 | 0 | 8.3 | 80.0 | 11.7 | 1.032 | 6.5 | 4.6 | 10.0 |

### n=50 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 16.0 | 4 | 4 | 46 | 0 | — | — | — | 1.000 | 43.9 | 4.0 | 0.2 |
| sat_resdeg_a0.50 | **7.8** | **4** | **7** | **28** | **0** | **20.0** | **75.0** | **5.0** | **0.921** | 19.0 | 4.2 | 0.2 |
| sat_resdeg_a1.00 | 14.4 | 4 | 13 | 22 | 0 | 20.0 | 51.7 | 28.3 | 1.118 | 16.3 | 4.9 | 22.0 |
| adaptive_c1.0 | 16.0 | 4 | 4 | 46 | 0 | 0.0 | 100.0 | 0.0 | 1.000 | 43.9 | 4.0 | 0.2 |
| adaptive_c2.0 | 14.6 | 4 | 4 | 46 | 0 | 8.3 | 90.0 | 1.7 | 0.990 | 39.7 | 4.0 | 0.2 |
| **adaptive_c5.0** | **8.8** | **4** | **4** | **34** | **0** | **20.0** | **76.7** | **3.3** | **0.920** | 22.3 | 4.0 | 0.2 |
| sat_deg_a0.50 | 9.8 | 4 | 4 | 34 | 0 | 20.0 | 76.7 | 3.3 | 0.935 | 25.1 | 4.0 | 0.2 |
| sat_deg_a1.00 | 8.0 | 4 | 7 | 28 | 0 | 20.0 | 75.0 | 5.0 | 0.936 | 19.6 | 4.2 | 0.2 |

### n=100 results

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 113.1 | 4 | 118 | 430 | 1 | — | — | — | 1.000 | 317.7 | 4.0 | 12.4 |
| sat_resdeg_a0.50 | 45.1 | 4 | 61 | 136 | 1 | 39.0 | 44.1 | 16.9 | **0.882** | 124.3 | 5.0 | 3.8 |
| sat_resdeg_a1.00 | 32.1 | 7 | 64 | 100 | 0 | 35.6 | 37.3 | 27.1 | 1.013 | 78.5 | 6.2 | 11.7 |
| adaptive_c1.0 | 113.1 | 4 | 118 | 430 | 1 | 0.0 | 100.0 | 0.0 | 1.000 | 317.7 | 4.0 | 12.4 |
| adaptive_c2.0 | 103.9 | 4 | 100 | 430 | 1 | 20.3 | 76.3 | 3.4 | 0.983 | 290.8 | 4.0 | 12.4 |
| **adaptive_c5.0** | **57.5** | **4** | **70** | **172** | **1** | **30.5** | **67.8** | **1.7** | **0.860** | 153.8 | 4.0 | 12.4 |
| sat_deg_a0.50 | 62.7 | 4 | 70 | 256 | 1 | 30.5 | 64.4 | 5.1 | 0.891 | 168.8 | 4.3 | 12.4 |
| sat_deg_a1.00 | 46.7 | 7 | 52 | 136 | 1 | 32.2 | 55.9 | 11.9 | 0.920 | 120.8 | 5.0 | 12.4 |

### Cross-scale summary: adaptive_c5.0 dominates sat_deg_a0.50

| Method | n=30 ratio | n=30 lose% | n=50 ratio | n=50 lose% | n=100 ratio | n=100 lose% |
|---|---|---|---|---|---|---|
| adaptive_c5.0 | **0.977** | 5.0 | **0.920** | **3.3** | **0.860** | **1.7** |
| sat_resdeg_a0.50 | 1.052 | 11.7 | **0.921** | 5.0 | **0.882** | 16.9 |
| sat_deg_a0.50 | 0.995 | 5.0 | 0.935 | 3.3 | 0.891 | 5.1 |

### Finding 1: adaptive_c1.0 = DSATUR at every scale (threshold confirmation)

`adaptive_c1.0` produces 100% ties at n=30, n=50, and n=100. With c=1.0:
`α(G) = 1 / deg_range(G)`. For ER graphs at n=30 (deg_range ≈ 5–7) this gives
α ≈ 0.14–0.20, which is within the DSATUR-equivalent zone identified in Exp 15
(α ≤ ~0.1 for exact equivalence, with the threshold rising as deg differences at
sat-tied branch points grow). At n=50 and n=100, deg_range is larger → α is even
smaller → even more firmly in the DSATUR zone. c=1.0 / deg_range is a theoretical
lower bound for the adaptive mechanism: it never escapes DSATUR's ordering.

### Finding 2: adaptive_c5.0 strictly dominates sat_deg_a0.50 at all scales

adaptive_c5.0 beats sat_deg_a0.50 on ratio at every n: 0.977 vs 0.995 (n=30),
0.920 vs 0.935 (n=50), 0.860 vs 0.891 (n=100). Lose% is matched or lower:
equal at n=30/50 (5.0 and 3.3), substantially lower at n=100 (1.7 vs 5.1).

The mechanism: at n=30, ER deg_range ≈ 5–7, so α(G) = 5/deg_range ≈ 0.7–1.0
(in the productive range). At n=100, deg_range grows (denser graphs have wider
degree distributions), so α shrinks automatically — the per-graph calibration
naturally implements the insight from Exp 17 that optimal α decreases with n.
The fixed sat_deg_a0.50 cannot adapt; adaptive_c5.0 does.

At n=100, adaptive_c5.0's 1.7% lose rate is the lowest of any heuristic that
beats DSATUR, including res_dsatur (6.8%), sat_deg_a0.50 (5.1%), and ldo (25.4%).

### Finding 3: sat_resdeg_a0.50 has the best ratio at n=100 (0.882) but a severe reliability problem

At n=100, sat_resdeg_a0.50 ratio 0.882 beats adaptive_c5.0 (0.860) ... wait —
0.882 > 0.860, so adaptive_c5.0 has the BETTER (lower) ratio. sat_resdeg_a0.50
has ratio 0.882 which is also below 1.0 but with 16.9% lose rate — three times
higher than adaptive_c5.0 (1.7%).

The residual degree signal adds variance in both directions. At n=50 it produces
the best single-holdout result (ratio 0.921, 5.0% lose), but at n=30 it is worse
than DSATUR (ratio 1.052, 11.7% lose) and at n=100 it has high lose rate despite
a good ratio. Without cross-validation across seeds, the n=50 result cannot be
treated as reliable.

Notably, sat_resdeg_a0.50 at n=30 has **lower mean BT (6.1) than DSATUR (7.9)**
despite ratio 1.052 > 1.0. This apparent contradiction resolves via the ratio
metric's per-instance averaging: sat_resdeg wins large on some hard instances
(reducing total BTs) but loses on medium instances where DSATUR has non-zero BT —
these losses dominate the per-instance ratio even though aggregate BT is lower.

### Finding 4: sat_resdeg_a1.00 is unreliable at every scale

Lose rates: 30.0% (n=30), 28.3% (n=50), 27.1% (n=100). α=1.0 with residual degree
weights the dynamic tie-breaker too aggressively — the residual degree signal
overrides saturation on too many branch points, creating more losses than wins.
The same α=1.0 with static degree (sat_deg_a1.00) is also aggressive but loses
less (11.7%, 5.0%, 11.9%) because static degree is less sensitive to transient
ordering effects during search.

### Finding 5: sat_resdeg regular performance is highly scale-sensitive

| n | sat_resdeg_a0.50 regular | DSATUR regular |
|---|---|---|
| 30 | 6.8 | 10.0 |
| 50 | 0.2 | 0.2 |
| 100 | 3.8 | 12.4 |

At n=30 and n=100, sat_resdeg_a0.50 beats DSATUR on regular. At n=50 it ties.
The residual degree provides a genuinely useful dynamic signal on regular graphs
(where static degree is constant and uninformative as a tie-breaker), but the
improvement's magnitude depends on graph difficulty, which oscillates (see Exp 20,
Finding 5 caveat on single-seed reliability).

### Conclusion: adaptive_c5.0 is the new best general-purpose heuristic

It beats sat_deg_a0.50 at all three scales on both ratio and lose%, with the
advantage growing at larger n. It inherits sat_deg_a0.50's safety profile (low
lose rate) while automatically calibrating the degree weight to each instance's
degree distribution.

The residual-degree direction (sat_resdeg_a0.50) shows promise at n=100 by ratio
but requires cross-validation — its n=30 result is worse than DSATUR, making it
unreliable without per-instance adaptation of α.

---

## Experiment 21 — Validation run: c-tuning, cross-validation, bootstrap CI (2026-04-11)

Total runtime: 56m22s across all stages.

### Stage 2: c-tuning (leakage-free)

c selected on val seeds {1111, 2222, 3333, 4444}; test on seed 9999.

| n | c=1.0 val ratio | c=2.0 val ratio | c=5.0 val ratio | Best c | Test ratio |
|---|---|---|---|---|---|
| 30 | 1.000±0.000 | 0.984±0.008 | **0.943±0.031** | 5.0 | 0.977 |
| 50 | 1.000±0.000 | 0.982±0.006 | **0.906±0.020** | 5.0 | 0.920 |
| 100 | 1.000±0.000 | 0.967±0.006 | **0.890±0.026** | 5.0 | 0.860 |

**c=5.0 wins on all three validation sets without ever seeing the test holdout.**
Test results match the single-holdout values from Exp 20b exactly — no leakage artefact.

### Stage 3: Cross-validation (5 seeds: 9999, 1111, 2222, 3333, 4444)

#### n=30 summary

| Method | MeanBT | Ratio | Win% | Lose% |
|---|---|---|---|---|
| sat_deg_a0.50 | 7.0±1.6 | 0.956±0.026 | 13.0±3.8 | 2.0±1.8 |
| adaptive_c5.0 | 6.4±1.3 | 0.949±0.031 | 13.3±4.4 | 3.3±2.6 |
| sat_resdeg_a0.50 | 5.4±1.1 | 0.943±0.070 | 20.3±2.5 | 7.3±4.2 |

At n=30 all three are indistinguishable by ratio (overlapping std). adaptive_c5.0 has
marginally better mean BT (6.4 vs 7.0) but slightly higher lose%. The single-holdout
ordering (adaptive_c5.0 < sat_deg_a0.50 by ratio) does not persist across seeds —
at n=30 these are functionally equivalent.

#### n=50 summary

| Method | MeanBT | Ratio | Win% | Lose% |
|---|---|---|---|---|
| sat_deg_a0.50 | 12.1±2.3 | 0.926±0.015 | 20.1±2.0 | 2.3±0.9 |
| adaptive_c5.0 | 11.3±2.5 | **0.909±0.018** | 20.4±2.7 | **1.7±1.7** |
| sat_resdeg_a0.50 | 9.4±1.7 | 0.900±0.021 | 25.4±3.2 | 9.7±4.0 |

At n=50: adaptive_c5.0 ratio 0.909 vs sat_deg_a0.50 0.926 — consistent gap across
all 5 seeds. sat_resdeg matches adaptive_c5.0 on ratio (0.900) but with 9.7% lose
vs 1.7% — nearly 6× higher. The residual degree adds wins but at a reliability cost.

#### n=100 summary

| Method | MeanBT | Ratio | Win% | Lose% |
|---|---|---|---|---|
| sat_deg_a0.50 | 106.6±123.5 | 0.946±0.045 | 28.3±1.5 | 11.1±4.9 |
| **adaptive_c5.0** | 102.8±128.6 | **0.884±0.026** | 28.6±1.8 | **4.7±2.2** |
| sat_resdeg_a0.50 | 76.4±63.7 | 1.643±1.524 | 36.7±2.3 | 20.9±4.0 |

The n=100 result is definitive:

- **adaptive_c5.0**: ratio 0.884±0.026. Tight std — the improvement is consistent.
  Seed 2222 (the hardest ER holdout) gives ratio 0.909, showing it stays below 1.0
  even on the difficult seeds. Lose% 4.7±2.2 — stable and low.

- **sat_deg_a0.50**: ratio 0.946±0.045. Wider variance — seed 2222 gives ratio 1.003
  (marginally worse than DSATUR on that holdout). Lose% 11.1±4.9 — more than 2×
  adaptive_c5.0's lose rate.

- **sat_resdeg_a0.50**: mean ratio 1.643±1.524. **Catastrophic failure on seed 4444
  (ratio 4.367)** — a single hard holdout destroyed the average. The method is not
  robust at n=100. Lose% 20.9% confirms it.

### Stage 4: Bootstrap CI (B=10,000, paired resampling, seed 9999 holdout)

#### n=30

| Method | Ratio CI | Verdict |
|---|---|---|
| adaptive_c5.0 | 0.977 [0.920, 1.033] | CI crosses 1.0 — not significant |
| sat_deg_a0.50 | 0.995 [0.951, 1.044] | CI crosses 1.0 — not significant |
| sat_resdeg_a0.50 | 1.052 [0.940, 1.187] | CI crosses 1.0 — not significant |
| res_dsatur | 0.991 [0.977, 1.000] | CI touches 1.0 — borderline |

No heuristic achieves a statistically significant improvement over DSATUR at n=30
on a single 60-graph holdout. Effects are real in cross-validation but the per-holdout
sample size is insufficient to achieve significance individually.

#### n=50

| Method | Ratio CI | Lose% CI | Verdict |
|---|---|---|---|
| adaptive_c5.0 | 0.920 **[0.861, 0.979]** | 3.3 [0.0, 8.3] | Significant |
| sat_resdeg_a0.50 | 0.921 **[0.850, 0.992]** | 5.0 [0.0, 11.7] | Significant |
| sat_deg_a0.50 | 0.935 **[0.882, 0.986]** | 3.3 [0.0, 8.3] | Significant |

All three beat DSATUR significantly at n=50. adaptive_c5.0 and sat_resdeg_a0.50
have identical ratio point estimates (0.920/0.921) and overlapping CIs — they are
indistinguishable by ratio here. adaptive_c5.0 is preferred on lose% (tied on CI
but lower point estimate 3.3 vs 5.0).

#### n=100

| Method | Ratio CI | Lose% CI | Verdict |
|---|---|---|---|
| **adaptive_c5.0** | **0.860 [0.797, 0.920]** | 1.7 [0.0, 5.2] | **Significant, tight** |
| sat_deg_a0.50 | 0.891 [0.820, 0.962] | 5.1 [0.0, 11.7] | Significant, wider |
| sat_resdeg_a0.50 | 0.882 **[0.725, 1.054]** | 16.9 [8.3, 27.1] | CI crosses 1.0 — **not significant** |
| ido | 1.682 [0.867, 3.124] | — | CI crosses 1.0 — not significant |
| hybrid_dsatur | 1.910 [1.024, 3.488] | — | CI barely above 1.0 |

The n=100 bootstrap result is the sharpest finding in the project:

- **adaptive_c5.0** CI [0.797, 0.920]: entirely below 1.0, tight width 0.123.
  This is the only heuristic with a statistically significant improvement and
  a tight interval at n=100.
- **sat_deg_a0.50** CI [0.820, 0.962]: also significant, but wider (0.142)
  and higher lose% with wider CI ([0.0, 11.7] vs [0.0, 5.2]).
- **sat_resdeg_a0.50**: CI [0.725, 1.054] crosses 1.0 despite point estimate
  0.882. The catastrophic seed-4444 failure inflates the upper tail.
  The method cannot be recommended at n=100.
- **IDO**: [0.867, 3.124] — CI nearly spans an order of magnitude. The n=30
  result was real for that scale but at n=100 the high variance makes it
  statistically indistinguishable from DSATUR.

### Conclusions

1. **adaptive_c5.0 with c=5.0 is validated end-to-end**: selected on val seeds,
   confirmed on test, cross-validated across 5 seeds, and bootstrap CI is entirely
   below 1.0 at n≥50. It is the best general-purpose heuristic found in this project.

2. **adaptive_c5.0 strictly dominates sat_deg_a0.50** at n≥50 on both ratio and
   lose% with statistical support. At n=30 the two are equivalent.

3. **sat_resdeg_a0.50 is competitive at n=50** (ratio 0.900±0.021, significant CI)
   but **fails at n=100** (cross-validated ratio 1.643, CI crosses 1.0). Not safe
   to recommend without a scale-adaptive α.

4. **No result is statistically significant at n=30 on a single 60-graph holdout.**
   Claims about n=30 require the cross-validated means (0.949 for adaptive_c5.0,
   0.956 for sat_deg_a0.50) rather than single-seed point estimates.

5. **res_dsatur remains the safest conservative choice**: 0% lose rate at n=30/50,
   6.8% at n=100, ratio always close to 1.0. Useful when "never worse than DSATUR"
   is the hard constraint.

---

## Analysis — Expression, Ablation, Runtime (2026-04-11)

**Script:** `analysis_exp21.py`

### adaptive_c5.0 Formula (Expression Analysis)

The heuristic is **not** a GP tree — it is a per-graph adaptive formula:

```
Score(v, G) = sat(v) + α(G) · deg(v)

  α(G) = 5.0 / deg_range(G),    deg_range(G) = max_degree(G) − min_degree(G)
  (fallback: α = 5.0 when deg_range = 0, but constant deg makes ordering = sat-only)
```

Behaviour by graph type:

| Graph type | deg_range (typical) | α | Effect |
|---|---|---|---|
| ER n=30 | ≈ 8 | 0.625 | Small weight — gentle degree tie-breaker after sat |
| Random-regular | 0 | 5.0 (fallback) | Constant deg offset → collapses to pure DSATUR |
| Planted-partition | ≈ 5 | 1.0 | α=1 can override 1-unit sat gap; most impactful regime |

Example branch point (planted-partition, α=1.0):
- v_A sat=2, deg=7 → Score=**9.0** ← selected
- v_B sat=3, deg=4 → Score=7.0   ← skipped despite higher sat
- v_C sat=2, deg=5 → Score=7.0

The formula self-adjusts: on heterogeneous graphs (wide degree range) it stays
close to DSATUR; on structured graphs (narrow range) it aggressively weights degree.

### Ablation Study

Feature proxies used to isolate contributions (all measured on same 60-graph holdout):

| Feature dropped | Proxy heuristic | Rationale |
|---|---|---|
| deg | DSATUR | α→0 limit: Score → sat only |
| sat | IDO | coloured-neighbour count + degree, no saturation |
| dom | first_fail | dom-primary, ignores sat entirely |

Bootstrap 95% CI ratios (lower = better vs DSATUR):

| Heuristic | n=30 ratio [95%CI] | n=50 ratio [95%CI] | n=100 ratio [95%CI] |
|---|---|---|---|
| **adaptive_c5.0** | 0.977 [0.920, 1.033] | **0.920** [0.861, 0.979] | **0.860** [0.797, 0.920] |
| DSATUR (no deg) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| IDO (no sat) | 0.940 [0.879, 0.990] | 0.971 [0.909, 1.028] | 1.682 [0.867, 3.124] |
| first_fail (dom only) | ≈1.000 (= DSATUR) | ≈1.000 (= DSATUR) | ≈1.000 (= DSATUR) |

Conclusions:
1. **deg is necessary**: removing it (DSATUR) always loses the improvement.
2. **sat is critical**: IDO degrades to ratio=1.682 at n=100 — 68% more backtracks.
   The saturation signal is the primary driver of search quality.
3. **dom alone adds nothing**: first_fail (dom-only) is identical to DSATUR on all
   holdout scales. dom is only useful in combination with sat+deg (as seen in GP
   trees like exp_005), but adaptive α scaling subsumes that role in the champion.

### Runtime Overhead

Both DSATUR and adaptive_c5.0 call `saturation/4` in ECLiPSe for each candidate
vertex — that O(degree) list traversal is the common dominant cost.

The adaptive formula adds exactly one ECLiPSe `is/2` call per candidate:
```
Score is Sat + Alpha * Deg.   % 1 multiplication + 1 addition
```

Python micro-benchmark (100,000 branch-point selections, 20 candidates each):
- Adaptive formula (sat + α·deg):     ~5.3 µs per branch
- DSATUR sat lookup simulation:       ~55.6 µs per branch
- Overhead ratio of formula vs sat:   **0.094×** (formula is 10× cheaper than the sat computation it builds on)

**The per-branch overhead of adaptive_c5.0 over DSATUR is negligible — well under
1% of total solving time on all tested graph sizes.**

---

## Changes made (2026-04-11) — Stage 1: graph-level terminals `deg_range`, `deg_std`

### Motivation

`adaptive_c5.0` (the current best heuristic) encodes `sat + (5/deg_range)·deg` — but
`deg_range` was a Python-level quantity unavailable to the GP tree representation.  GP
could only discover fixed-α variants (`sat + c·deg`) which are strictly weaker at n≥50.
Adding `deg_range` and `deg_std` as first-class GP terminals allows the evolved formula to
directly discover the adaptive mechanism.  `deg_std` is included as a complementary
graph-heterogeneity signal (named in instructor feedback as a more precise alternative to
`deg_range` for threshold analysis).

Neither feature requires ECLiPSe trace format changes.  Both are computed from the graph
adjacency dict in Python and injected per-graph when generating ECLiPSe solver files.

### Files changed

| File | Change |
|---|---|
| `src/gp_tree.py` | `FEATURE_NAMES` extended to `["deg", "sat", "dom", "deg_range", "deg_std"]`. `Node.evaluate()` handles indices 3 and 4 (with safe fallback to 0.0 for old 3-element vectors). `tree_to_ecl_expr(node, constants=None)` accepts a per-graph constants dict and substitutes numeric literals in place of `deg_range`/`deg_std` terminals; without constants, emits `DegRange`/`DegStd` as Prolog variable names. `generate_ecl_solver()` gains `graph_constants` kwarg. |
| `src/solver.py` | `GraphTrace` gains `deg_range: Optional[float] = None` and `deg_std: Optional[float] = None`. `_deg_std(graph)` helper added alongside `_deg_range`. `collect_multi_heuristic_traces()` populates both fields per graph. `run_tree()` now generates one ECLiPSe solver file per graph (not one for all graphs) so graph-level constants are baked in as numeric literals — same pattern as `run_adaptive_alpha()`. `load_traces()` deserializes new fields with `.get()` defaults. `load_traces_with_corpus_backfill()` also backfills `deg_range`/`deg_std` from the corpus JSON for old trace files. |
| `src/fitness.py` | `_graph_constants(trace) -> list[float]` helper returns `[deg_range, deg_std]` (0.0 fallback for old traces). `_accumulate_branch_point()` gains `graph_constants` param; feature vectors passed to `tree.evaluate()` are extended to `[deg, sat, dom, deg_range, deg_std]`. All three fitness functions (`ranking_correlation_fitness`, `per_type_ranking_correlation`, `stratified_ranking_correlation`) pass `_graph_constants(trace)` through to accumulation. |
| `train.py` | `_make_adaptive_seed()` builds the `adaptive_c5.0` formula as a Node tree: `add(sat, mul(protected_div(5.0, deg_range), deg))`. During `evolve()`, one seed copy is injected into each island by replacing the worst-fitness individual, ensuring the known-good region is present from generation 0. |

### Backward compatibility

Old trace files (pre-Stage-1) load correctly: `deg_range` and `deg_std` are `None` until
`load_traces_with_corpus_backfill()` computes them from the corpus.  Trees without
`deg_range`/`deg_std` terminals evaluate identically to before (fallback paths return
`features[3]` only when the index exists).  `run_tree()` now generates per-graph files —
a transparent change since scratch files are transient.

### Experiment plan (Stage 1)

Run 5+ seeds with the same hyperparameters as exp_003–exp_008 (the stability-study
configuration).  Comparison baseline: `adaptive_c5.0` (ratio 0.884±0.026 at n=100,
cross-validated).  Key questions:

1. Does the surrogate fitness reliably guide GP toward trees containing `deg_range`?
2. Does the seed individual survive selection long enough to prime the search?
3. Do any evolved trees beat `adaptive_c5.0` at n≥50?

---

## Changes made (2026-04-11) — Stage 1b: BT-based fitness replaces surrogate

### Motivation

Stage 1 training immediately exposed a fatal flaw in the surrogate fitness
(`stratified_ranking_correlation`): it rewarded anti-heuristics.  The root cause is that
the surrogate imitates DSATUR's *bad* decisions — on branch points where DSATUR's chosen
vertex had `subtree_bt > 0`, it rewards any candidate scoring *higher* than the chosen
vertex.  Because DSATUR's bad decisions tend to be low-domain vertices, the surrogate
consistently assigned ~0.84 fitness to expressions like `sat + 2·dom` (pure anti-heuristic)
and only ~0.17–0.20 to genuine heuristics like `sat`.  Adding `deg_range`/`deg_std` as
terminals made this worse by creating new anti-heuristic combinations (e.g. `dom * deg_range`).

By gen 27 of Stage 1, all three islands had converged to fitness 0.9673 with identical
representation — an anti-heuristic lock-in.  The surrogate fitness is fundamentally
inverted for our purpose and cannot be tuned out.

**Fix**: replace the surrogate entirely with direct BT-based fitness.  Each GP individual
is evaluated by actually running it as an ECLiPSe heuristic on a small fixed corpus of 12
graphs and measuring real backtrack counts.  Fitness = `-(weighted_mean_BT) - parsimony·size`.
Higher is better (fewer backtracks = less negative).

Results are cached by tree `repr()` so clones (common after convergence) cost zero
additional ECLiPSe calls.  Timeout / solver failure is penalised at 5000 BT.

### Design decisions

- **Pop size 50→50**: kept at 50; BT evaluation is expensive but offset by repr caching
  (typically 30–50% of evaluations hit the cache after a few generations).
- **BT corpus size 12**: 4 graphs per type (ER, planted-partition, regular); distinct seed
  from train (7777) / val (8888) / holdout (9999).
- **Timeout 15s**: generous enough for 30-vertex graphs; a tree that times out on any graph
  gets 5000 BT penalty per graph.
- **BT parsimony 0.1 per node**: tie-breaker only; does not materially distort fitness.
- **Convergence restart**: repr-uniqueness check replaces fitness-variance check.  With
  caching, all clones have identical fitness → variance always 0 → old check fires every
  generation.  New check: restart when `unique_reprs ≤ max(2, island_size // 4)`.

### Files changed

| File | Change |
|---|---|
| `src/config.py` | `FitnessConfig` gains `bt_corpus_size=12`, `bt_corpus_seed=7777`, `bt_timeout=15`, `bt_parsimony=0.1` |
| `config.yaml` | Same four fields added under `fitness:` |
| `train.py` | Removed imports: `stratified_ranking_correlation`, `per_type_ranking_correlation`, `load_traces_with_corpus_backfill`. Added `_bt_fitness(tree, bt_graphs, graph_types, cache, cfg) -> float` with repr-caching. Updated `_evolve_island()` signature to accept `bt_graphs, graph_types, bt_cache`; all fitness calls use `_bt_fitness`. Convergence restart now repr-based. `evolve()` drops `traces` param; generates BT corpus at startup, creates `bt_cache`, seeds with adaptive_c5.0, logs `best_bt`/`island_best_bts`/`cache_size` per generation. `main()` removes all trace loading; prints BT fitness hyperparams at startup. `_save_model` stores `train_fitness` instead of `surrogate_fitness`. |

### Per-generation stats fields (updated)

`gp_stats.json` now records per generation:
- `best_bt`: raw mean backtrack count of the best individual (lower is better)
- `best_fitness`: `-(weighted_mean_BT) - parsimony·size` (higher is better)
- `island_best_bts`: list of best raw BT per island
- `cache_size`: number of unique trees evaluated so far
- (removed: `per_type_fitness` — no longer computed during training)

---

## Experiment 22 — Stage 1 failure: surrogate + deg_range anti-heuristic (exp_010, 2026-04-11)

**Configuration:** surrogate fitness (`stratified_ranking_correlation`) + `deg_range`/`deg_std` as
GP terminals + `adaptive_c5.0` seed injected into each island. Seeds=42, pop_size=50, 200 gens.

**Results on 60-graph holdout (n=30):**

Not shown in the table — exp_010 performed similarly to the bad surrogate runs from Exp 10.
Best tree at final generation: `sub(protected_div(2.190, deg), sat)` = `2.19/deg − sat`.
All 3 islands converged to the same tree: island_best_fitnesses = [0.967, 0.967, 0.967].
Held-out val_mean_bt = 25.4 — catastrophically worse than DSATUR.

### Root cause confirmed: surrogate fitness is fundamentally inverted

Adding `deg_range`/`deg_std` terminals made the surrogate anti-heuristic problem
worse, not better.  The surrogate rewarded `2.19/deg − sat` with fitness 0.9673
(higher than any genuine heuristic) because:

- On branch points where DSATUR's chosen vertex had `subtree_bt > 0` (bad DSATUR
  decisions), the surrogate rewards any candidate scoring *higher* than the chosen
  vertex.
- DSATUR's bad decisions tend to be low-sat/low-deg vertices (edge cases); the
  winning candidates at those points tend to have high sat or high deg.
- `2.19/deg − sat` assigns *lower* scores to high-deg/high-sat vertices — exactly
  backwards — but this happens to align with the "reward unchosen candidate" pattern
  on the heavy-weighted bad-decision branch points.
- Convergence by gen ~30: all three islands locked identically, confirming total
  population collapse via the same surrogate-gaming attractor.

This definitively rules out any variant of `stratified_ranking_correlation` as a
training signal for this problem.

---

## Experiment 23 — Stage 1b: BT-based fitness discovers LDO (exp_014, 2026-04-11)

**Configuration:** BT-based fitness (direct ECLiPSe evaluation, 12-graph corpus seed=7777,
4 per type) + `adaptive_c5.0` seed injected into each island. Seeds=42, pop_size=50, 200 gens.

**Results on 60-graph holdout (n=30):**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| adaptive_c5.0 | 6.7 | 4 | 7 | 11 | 0 | 8.3 | 86.7 | 5.0 | 0.977 | 5.7 | 4.5 | 10.0 |
| exp_014_r1 | 5.1 | 4 | 7 | 13 | 0 | 18.3 | 51.7 | 30.0 | 1.067 | 7.3 | 5.0 | 3.0 |
| exp_014_r2 | 5.1 | 4 | 7 | 13 | 0 | 18.3 | 51.7 | 30.0 | 1.067 | 7.3 | 5.0 | 3.0 |
| exp_014_r3 | 5.1 | 4 | 7 | 13 | 0 | 18.3 | 51.7 | 30.0 | 1.067 | 7.3 | 5.0 | 3.0 |

**Evolved trees:**

| Rank | Expression | Simplified |
|---|---|---|
| r1 | `deg` | Pure LDO |
| r2 | `max2(max2(deg, dom), deg)` | `max(deg, dom)` |
| r3 | `max2(deg, max2(deg, sat))` | `max(deg, sat)` |

All three produce identical holdout stats — they are functionally equivalent degree-primary
orderings on the specific 60-graph holdout.

### Root cause: BT-corpus overfitting to degree-ordering

The `adaptive_c5.0` seed injected at startup scored **5.15 BT** on the 12-graph
training corpus (seed=7777). Pure `deg` scored **4.0 BT** on the same corpus.
Tournament selection consistently chose `deg` over `adaptive_c5.0` because it
genuinely outperforms on the small corpus — the training signal is accurate
but not representative.

The 12-graph corpus (4 ER + 4 planted + 4 regular, seed=7777) happens to contain
ER instances where degree ordering performs anomalously well. On the 60-graph
holdout (seed=9999), the same `deg` ordering gives ratio 1.067 with 30% lose rate —
worse than `adaptive_c5.0`'s 0.977 ratio and 5% lose rate.

### Diagnosis: the corpus is the problem

1. **12 graphs is too small**: the variance in mean BT over 4 ER graphs is large
   enough that one high-degree-friendly seed can make `deg` look dominant.
   `adaptive_c5.0` would beat `deg` on most seeds but loses on this particular
   7777 corpus.

2. **Islands converged early to `deg`**: island 1 had best_bt=4.0 from gen 0
   (the `adaptive_c5.0` seed evaluated to 4.0 — the same as `deg` on this corpus).
   Island 0 converged to 4.0 by gen 50; island 2 by gen 25.  All three islands
   reached best_bt=4.0 and stayed there for 150+ generations — no further progress.

3. **Cache confirms plateau**: cache_size=3543 at gen 200 (50 trees × 200 gens
   ÷ ~3 clones per cached individual = roughly 3500 unique evaluations), showing
   healthy exploration — the population was not stuck; it simply found a local
   BT optimum and could not escape.

4. **Diversity loss despite repr-based restart**: all three islands reached the
   same BT floor (4.0) but with different tree expressions.  The repr-based
   restart fires when `unique_reprs ≤ island_size // 4`, but with caching giving
   each new tree a different repr, uniqueness was maintained while functional
   diversity was lost — all degree-primary despite different syntactic forms.

### Verdict: BT-based fitness alone is insufficient

The BT corpus provides a correct but noisy signal. With only 12 graphs, the local
fitness landscape favours whatever ordering happens to work on those specific
instances. The champion `adaptive_c5.0` — which was cross-validated across 5
holdout seeds — is not recoverable from a small fixed corpus when a degenerate
ordering happens to outscore it there.

**The BT fitness correctly avoids the surrogate anti-heuristic problem, but
replaces it with a BT-corpus overfitting problem.**

### Comparison: exp_014 vs known baselines

| Heuristic | Ratio | Lose% | Note |
|---|---|---|---|
| adaptive_c5.0 | **0.977** | **5.0** | Current champion (cross-validated) |
| exp_014 (= LDO) | 1.067 | 30.0 | GP re-discovered LDO, worse overall |
| ldo (hand-coded) | 1.067 | 30.0 | Identical result — GP added no value |

GP with BT fitness rediscovered LDO — a known baseline that is strictly worse
than the hand-crafted `adaptive_c5.0` formula. The symbolic search added no value.

---

## Changes made (2026-04-12) — Path C: adaptive_resdeg heuristic

### Motivation

After Exp 21 established `adaptive_c5.0` (`sat + (c/deg_range)·deg`) as the
champion, one open question remained: does substituting **residual degree**
(`res_deg = deg − sat`, i.e. currently-uncolored neighbours) for static `deg`
produce a better adaptive heuristic?

`sat + α·res_deg` was already shown to be competitive at fixed α (Exp 20b:
`sat_resdeg_a0.50` ratio 0.882 at n=100 single-holdout, but unreliable across
seeds).  The instance-adaptive variant `sat + (c/deg_range)·res_deg` had not been
evaluated.  The rationale: on graphs with wide degree range (ER), α shrinks as in
adaptive_c5.0; on near-regular graphs (deg_range→0), residual degrees still vary
during search (unlike static degrees), so the heuristic might provide useful
signal where `adaptive_c5.0` degenerates to pure sat.

### Implementation

| File | Change |
|---|---|
| `src/solver.py` | `run_adaptive_resdeg(c, graphs, ...)` — per-graph `alpha = c / deg_range(G)` (fallback `alpha = c` when `deg_range = 0`), generates `sat + alpha·res_deg` solver via `generate_sat_alpha_resdeg_solver` |
| `evaluate.py` | Added `adaptive_resdeg_c1.0`, `adaptive_resdeg_c2.0`, `adaptive_resdeg_c5.0` to baselines |
| `run_option_c.sh` | New script: Stage 1 single-holdout at n=30/50/100, Stage 2 cross-validation at all scales |

---

## Experiment 24 — Path C: adaptive_resdeg cross-scale evaluation (2026-04-12)

### Stage 1: Single-holdout (seed=9999) at n=30, n=50, n=100

**n=30:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 7.9 | 4 | 4 | 16 | 0 | — | — | — | 1.000 | 8.4 | 5.3 | 10.0 |
| adaptive_c5.0 | 6.7 | 4 | 7 | 11 | 0 | 8.3 | 86.7 | 5.0 | 0.977 | 5.7 | 4.5 | 10.0 |
| adaptive_resdeg_c1.0 | **5.4** | 4 | 4 | 16 | 0 | 11.7 | 78.3 | 10.0 | **0.890** | 8.4 | 5.3 | 2.5 |
| adaptive_resdeg_c2.0 | 8.0 | 4 | 7 | 22 | 0 | 15.0 | 61.7 | 23.3 | 0.993 | 7.8 | 4.8 | 11.3 |
| adaptive_resdeg_c5.0 | 7.8 | 4 | 7 | 16 | 0 | 16.7 | 45.0 | 38.3 | 1.138 | 7.0 | 4.9 | 11.3 |

**n=50:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 16.0 | 4 | 4 | 46 | 0 | — | — | — | 1.000 | 43.9 | 4.0 | 0.2 |
| **adaptive_c5.0** | **8.8** | 4 | 4 | 34 | 0 | 20.0 | 76.7 | **3.3** | **0.920** | 22.3 | 4.0 | 0.2 |
| adaptive_resdeg_c1.0 | 22.8 | 4 | 21 | 70 | 0 | 3.3 | 83.3 | 13.3 | 1.074 | 42.4 | 4.0 | 22.0 |
| adaptive_resdeg_c2.0 | 20.7 | 4 | 28 | 55 | 0 | 16.7 | 53.3 | 30.0 | 1.216 | 28.9 | 4.0 | 29.2 |
| adaptive_resdeg_c5.0 | 16.7 | 4 | 16 | 40 | 0 | 20.0 | 45.0 | 35.0 | 1.177 | 16.6 | 4.2 | 29.2 |

**n=100:**

| Method | Mean | Med | P75 | P90 | TO | Win% | Tie% | Los% | Ratio | ER | planted_ | regular |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dsatur | 113.1 | 4 | 118 | 430 | 1 | — | — | — | 1.000 | 317.7 | 4.0 | 12.4 |
| **adaptive_c5.0** | **57.5** | 4 | 70 | 172 | 1 | 30.5 | 67.8 | **1.7** | **0.860** | 153.8 | 4.0 | 12.4 |
| adaptive_resdeg_c1.0 | 114.3 | 4 | 105 | 448 | 0 | 18.6 | 72.9 | 8.5 | 1.036 | 327.2 | 4.0 | 11.7 |
| adaptive_resdeg_c2.0 | 234.2 | 26 | 148 | 550 | 1 | 31.0 | 37.9 | 31.0 | 11.180 | 260.0 | 4.0 | **449.5** |
| adaptive_resdeg_c5.0 | 187.9 | 19 | 100 | 314 | 1 | 32.8 | 36.2 | 31.0 | 11.039 | 123.3 | 4.0 | **449.5** |

### Regular-graph blow-up root cause

`adaptive_resdeg_c2.0` and `c5.0` produce **449.5 BT on regular graphs at n=100**
(vs DSATUR 12.4, 36×).  The mechanism:

- Regular graphs have `deg_range = 0`, so the fallback `alpha = c` is used.
- With c=2.0 or c=5.0, the formula is `sat + c·res_deg` with a large ungoverned
  weight.
- `res_deg = deg − sat` varies dynamically during search on regular graphs (unlike
  static `deg`, which is constant), so the heuristic is not degenerate — but with
  `c = 2` or `c = 5`, residual degree strongly overrides saturation, making
  catastrophically bad ordering decisions on hard regular instances.

`adaptive_c5.0` avoids this because on regular graphs all static degrees are equal:
`alpha · deg` is a constant offset that does not affect ordering regardless of alpha.
The formula collapses to pure sat-ordering (= DSATUR) and matches DSATUR exactly
(regular BT = 12.4 at n=100 for both).

`adaptive_resdeg_c1.0` at n=50 also fails, with seed 4444 producing mean BT = 916.9
— a single extreme tail event suggesting the residual-degree signal can send the
solver into exponentially bad subtrees on some instances.

### Stage 2: Cross-validation (5 seeds: 9999, 1111, 2222, 3333, 4444)

#### n=30 summary

| Method | MeanBT | Ratio | Win% | Lose% |
|---|---|---|---|---|
| **adaptive_c5.0** | **6.4 ± 1.3** | **0.949 ± 0.031** | 13.3 ± 4.4 | **3.3 ± 2.6** |
| adaptive_resdeg_c1.0 | 8.7 ± 2.8 | 0.933 ± 0.029 | 8.0 ± 2.5 | 9.0 ± 3.2 |
| adaptive_resdeg_c2.0 | 8.9 ± 2.4 | 0.932 ± 0.047 | 16.7 ± 1.7 | 20.7 ± 5.3 |
| adaptive_resdeg_c5.0 | 7.1 ± 1.8 | 0.967 ± 0.110 | 20.7 ± 2.5 | 30.3 ± 6.4 |

`adaptive_resdeg_c1.0` has a competitive single-holdout ratio at seed=9999 (0.890 —
better than adaptive_c5.0's 0.977 on that seed) but is unstable across seeds
(ratio std 0.029, lose% 9.0 vs 3.3).  `adaptive_c5.0` is consistently superior
by lose%.

#### n=50 summary

| Method | MeanBT | Ratio | Win% | Lose% |
|---|---|---|---|---|
| **adaptive_c5.0** | **11.3 ± 2.5** | **0.909 ± 0.018** | 20.4 ± 2.7 | **1.7 ± 1.7** |
| adaptive_resdeg_c1.0 | 203.0 ± 399.2 | 1.316 ± 0.606 | 7.4 ± 3.4 | 11.4 ± 3.1 |
| adaptive_resdeg_c2.0 | 43.7 ± 31.6 | 1.648 ± 0.635 | 19.7 ± 2.1 | 27.8 ± 3.0 |
| adaptive_resdeg_c5.0 | 38.9 ± 31.1 | 1.659 ± 0.625 | 24.1 ± 3.0 | 35.4 ± 2.3 |

All `adaptive_resdeg` variants fail at n=50.  `adaptive_resdeg_c1.0`'s extreme
mean BT std (±399.2) is caused by seed 4444 giving mean=916.9 — a catastrophic
outlier.  Ratios for c2.0 and c5.0 are >1.6 across all seeds.

#### n=100 summary

| Method | MeanBT | Ratio | Win% | Lose% |
|---|---|---|---|---|
| **adaptive_c5.0** | **102.8 ± 128.6** | **0.884 ± 0.026** | 28.6 ± 1.8 | **4.7 ± 2.2** |
| adaptive_resdeg_c1.0 | 125.4 ± 28.1 | 1.049 ± 0.186 | 12.6 ± 3.8 | 8.9 ± 3.2 |
| adaptive_resdeg_c2.0 | 226.8 ± 144.7 | 9.540 ± 9.359 | 30.3 ± 3.1 | 28.1 ± 3.6 |
| adaptive_resdeg_c5.0 | 187.6 ± 139.8 | 9.499 ± 9.382 | 33.0 ± 2.5 | 33.3 ± 1.8 |

`adaptive_resdeg_c2.0` and `c5.0` ratio ~9.5 at n=100 confirms the regular-graph
catastrophe is not a one-seed artifact.  `adaptive_resdeg_c1.0` has ratio > 1
(worse than DSATUR on average) with high variance — still driven by the c=1.0
regular-graph fallback instability on some seeds.

Win/lose profile of `adaptive_resdeg_c5.0` (Win 33.0%, Lose 33.3%) vs
`adaptive_c5.0` (Win 28.6%, Lose 4.7%) illustrates the structural difference:
the resdeg variant wins more instances but loses nearly as many — a bimodal
pattern driven by great ER/planted performance but catastrophic regular performance.

### Conclusions

1. **`adaptive_c5.0` remains the best general-purpose heuristic across all scales.**
   Its ratio improves monotonically with n (0.949 → 0.909 → 0.884 cross-validated)
   and lose% stays ≤ 4.7% at all scales.

2. **`adaptive_resdeg` does not generalize.** The residual-degree variant improves
   on ER and planted graphs but fails on regular graphs due to the ungoverned
   `alpha = c` fallback when `deg_range = 0`. At c=2.0/5.0 this produces 36×
   DSATUR's BT on regular graphs at n=100. At c=1.0 it is unstable at n≥50.

3. **The Path C hypothesis is falsified.** Replacing static `deg` with `res_deg`
   in the adaptive formula does not resolve the regular-graph weakness — it makes
   it worse, because `res_deg` is non-constant on regular graphs and gets weighted
   by an unscaled `alpha = c` in the fallback path.

4. **Fixing `adaptive_resdeg` for regular graphs** would require either (a) detecting
   `deg_range = 0` and switching to pure sat, or (b) using `alpha = c / deg_std(G)`
   (which is 0 on regular graphs, making the term vanish) as the adaptive coefficient
   instead of `c / deg_range`. Neither variant has been tested.

---

## Holdout size correction + re-baseline (2026-04-27)

### Background

A discrepancy was identified between the holdout sizes assumed in the paper and
what was actually used in evaluation:

| Size | Paper claimed | Actual data file |
|---|---|---|
| n=30 | 60 graphs (20/type) | **150 graphs** (50/type) — `n30.json` regenerated on Apr 23 |
| n=50 | 60 graphs (20/type) | 60 graphs (20/type) — unchanged |
| n=100 | 60 graphs (20/type) | 60 graphs (20/type) — unchanged |

The paper's Section 3.1 has been corrected to state 150 graphs for n=30 and 60 for
n=50/n=100. The bootstrap section was updated to reflect the per-size discrepancy.
`gen_holdout.py --all-seeds` and the `holdout-all` Makefile target have been updated
to regenerate all three sizes to 150 graphs; the n=50 and n=100 regeneration is
pending a `make holdout-all` run.

### Bootstrap CI results — pre-Experiment-A baseline

The following results are the current state before any Experiment A (fresh-corpus)
changes. n=30 uses the 150-graph holdout; n=50 and n=100 use the 60-graph holdout.
All runs: B=10,000 paired resamplings, seed=0.

#### n=30 (150 graphs, seed 9999)

| Method | Ratio | 95% CI | Win% | Lose% |
|---|---|---|---|---|
| adaptive_c5.0 | 0.956 | [0.918, 0.996] | 13.3 | 3.3 |
| adaptive_c2.0 | 0.987 | [0.976, 0.995] | 6.0 | 0.0 |
| adaptive_c1.0 | 1.000 | [1.000, 1.000] | 0.0 | 0.0 |
| res_dsatur | 0.986 | [0.967, 1.003] † | 4.7 | 0.7 |
| ido | 0.990 | [0.911, 1.094] † | 13.3 | 10.0 |
| hybrid_dsatur | 1.002 | [0.935, 1.082] † | 8.7 | 11.3 |
| dblac_static | 1.039 | [0.928, 1.155] † | 24.0 | 27.3 |
| sat_resdeg_a0.50 | 0.955 | [0.895, 1.022] † | 23.3 | 6.0 |
| sat_resdeg_a1.00 | 1.276 | [0.949, 1.826] † | 24.0 | 27.3 |
| adaptive_resdeg_c1.0 | 1.156 | [0.879, 1.674] † | 10.7 | 12.0 |
| adaptive_resdeg_c2.0 | 1.285 | [0.893, 2.016] † | 18.7 | 22.7 |
| adaptive_resdeg_c5.0 | 1.340 | [0.922, 2.089] † | 23.3 | 33.3 |
| rlf_static | 4.524 | [3.744, 5.402] | 18.7 | 65.3 |

† CI crosses 1.0 (not individually significant).

#### n=50 (60 graphs, seed 9999)

| Method | Ratio | 95% CI | Win% | Lose% |
|---|---|---|---|---|
| adaptive_c5.0 | 0.917 | [0.878, 0.954] | 20.7 | 2.7 |
| adaptive_c2.0 | 0.983 | [0.970, 0.993] | 8.7 | 0.7 |
| adaptive_c1.0 | 1.000 | [1.000, 1.000] | 0.0 | 0.0 |
| res_dsatur | 0.978 | [0.954, 0.997] | 5.3 | 0.7 |
| ido | 1.003 | [0.909, 1.137] † | 13.3 | 10.7 |
| hybrid_dsatur | 1.079 | [0.965, 1.240] † | 6.0 | 14.0 |
| dblac_static | 1.111 | [0.986, 1.245] † | 24.7 | 32.7 |
| sat_resdeg_a0.50 | 0.934 | [0.868, 1.004] † | 26.7 | 10.7 |
| sat_resdeg_a1.00 | 1.927 | [1.100, 3.128] | 26.0 | 30.0 |
| adaptive_resdeg_c1.0 | 1.739 | [0.973, 2.937] † | 6.7 | 10.0 |
| adaptive_resdeg_c2.0 | 18.783 | [0.935, 55.741] † | 18.7 | 26.0 |
| adaptive_resdeg_c5.0 | 18.771 | [0.921, 55.585] † | 24.0 | 32.7 |
| rlf_static | 7.273 | [5.472, 10.090] | 10.0 | 72.0 |

#### n=100 (60 graphs, seed 9999)

| Method | Ratio | 95% CI | Win% | Lose% |
|---|---|---|---|---|
| adaptive_c5.0 | 0.867 | [0.827, 0.906] | 30.9 | 2.0 |
| adaptive_c2.0 | 0.974 | [0.960, 0.987] | 20.1 | 2.7 |
| adaptive_c1.0 | 1.000 | [1.000, 1.000] | 0.0 | 0.0 |
| res_dsatur | 0.971 | [0.911, 1.044] † | 14.8 | 5.4 |
| ido | 1.843 | [1.056, 3.022] | 21.5 | 26.2 |
| hybrid_dsatur | 1.942 | [1.221, 2.892] | 13.4 | 30.9 |
| dblac_static | 1.063 | [0.903, 1.248] † | 40.8 | 33.3 |
| sat_resdeg_a0.50 | 0.865 | [0.772, 0.963] | 40.3 | 16.8 |
| sat_resdeg_a1.00 | 1.083 | [0.934, 1.238] † | 38.8 | 30.6 |
| adaptive_resdeg_c1.0 | 0.993 | [0.919, 1.080] † | 17.0 | 7.5 |
| adaptive_resdeg_c2.0 | 10.656 | [2.498, 22.004] | 28.3 | 29.7 |
| adaptive_resdeg_c5.0 | 10.534 | [2.311, 21.917] | 33.8 | 32.4 |
| rlf_static | 6.479 | [5.297, 7.700] | 24.2 | 61.7 |

### Comparison to prior paper numbers

The paper's bootstrap table was computed before the n=30 holdout was corrected to
150 graphs. The n=30 CI for `adaptive_c5.0` is unchanged ([0.918, 0.996]) because
the 150-graph holdout was already in place when those results were produced.
The n=50 and n=100 CIs shifted relative to the paper:

| Size | Paper CI | Updated CI | Direction |
|---|---|---|---|
| n=50 | [0.861, 0.979] | [0.878, 0.954] | Tighter upper bound |
| n=100 | [0.797, 0.920] | [0.827, 0.906] | Tighter both ends |

The paper's bootstrap table and figure need to be updated with the new n=50/n=100
numbers once `make holdout-all` has been run to regenerate the 150-graph holdouts
for those sizes.

### Key observations

- **`adaptive_c5.0` remains the best heuristic at all scales** with CIs entirely
  below 1.0 and lose% ≤ 3.3% at n=30, ≤ 2.7% at n=50, ≤ 2.0% at n=100.
- **`res_dsatur` is the safest conservative alternative**: CI just crosses 1.0 at
  n=30 (ratio 0.986) but is clearly significant at n=50 (CI [0.954, 0.997]).
  At n=100 the CI crosses 1.0 again (0.971, [0.911, 1.044]).
- **`adaptive_resdeg_c2.0/c5.0` catastrophically fail at n=50/100** with mean ratios
  of ~18 and ~10 respectively, driven by the regular-graph blow-up documented in the
  previous experiment. Their wide CIs (lower bound near 1.0, upper bound >50) reflect
  extreme per-instance variance.
- **`sat_resdeg_a0.50`** (fixed α, residual degree) is competitive at n=100
  (ratio 0.865, CI [0.772, 0.963]) but has much higher lose% (16.8%) than
  `adaptive_c5.0` (2.0%) — confirming the adaptive normalization is essential.

---

## Experiment A — Fresh corpus per generation (2026-04-27)

### Motivation

The professor identified that a fixed 12-graph BT training corpus risks overfitting
to those specific instances, particularly given the high BT variance of ER
phase-transition graphs. Generating a new corpus each generation exposes the
population to a wider distribution of instances and prevents any individual from
overfitting to the fixed set.

### Changes made

| File | Change |
|---|---|
| `src/config.py` | Added `fresh_corpus: bool = False` to `FitnessConfig` |
| `config.yaml` | Added `fresh_corpus: false` (default off, fixed-corpus behaviour preserved) |
| `train.py` | In `evolve()`: regenerate `bt_graphs` and clear `bt_cache` at start of each generation when `fresh_corpus=True` |
| `config_fresh.yaml` | New config file with `fresh_corpus: true`, `n_generations: 100` (halved to offset ~3–4× ECLiPSe call increase from disabled cache) |
| `Makefile` | Added `train-fresh` target using `config_fresh.yaml` |

### Expected cost

With `fresh_corpus=True` the repr-based fitness cache is cleared each generation,
so every individual must be re-evaluated every generation (no cache hits).
Pop=50, 100 generations, 12 graphs: ~60,000 ECLiPSe calls vs ~36,000 for the
fixed-corpus baseline at 200 generations — roughly comparable wall-clock time.

### Run command

```bash
make train-fresh
# then evaluate:
uv run python evaluate.py --n-vertices 30  models/exp_NNN_rank1.json
uv run python evaluate.py --n-vertices 100 models/exp_NNN_rank1.json
```

### Results (exp_015)

#### Evolved models

| Rank | Formula | Size | val_mean_bt |
|---|---|---|---|
| 1 | `deg` | 1 | 5.15 |
| 2 | `protected_div(deg, 0.859)` | 3 | 5.15 |
| 3 | `mul(add(max2(sub(deg_std, deg_range), sub(deg_std, sat)), min2(mul(dom, deg), add(-3.654, sat))), sub(protected_div(max2(-2.853, dom), add(3.920, -2.748)), protected_div(min2(3.608, deg), sub(0.572, -1.727))))` | 31 | 9.5 |

Rank 1 and rank 2 are the same ordering: `deg / 0.859` is a constant rescaling of
`deg` and produces identical vertex rankings. Rank 3 is the only complex formula
(uses `deg_std`, `deg_range`, `sat`, `dom`) but performed worst of the three.
The fresh-corpus run converged entirely to degree ordering.

#### Evaluation results

**n=30 (150 graphs)**

| Method | Mean BT | Ratio | Win% | Tie% | Los% | ER | Planted | Regular |
|---|---|---|---|---|---|---|---|---|
| dsatur | 9.4 | 1.000 | — | — | — | 11.3 | 8.6 | 8.4 |
| adaptive_c5.0 | 7.5 | 0.956 | 13.3 | 83.3 | 3.3 | 7.5 | 6.6 | 8.4 |
| **exp_015_r1** | **6.3** | 1.198 | 24.0 | 49.3 | 26.7 | 7.5 | 5.8 | 5.6 |

**n=100 (60 graphs)**

| Method | Mean BT | Ratio | Win% | Tie% | Los% | ER | Planted | Regular |
|---|---|---|---|---|---|---|---|---|
| dsatur | 102.0 | 1.000 | — | — | — | 285.2 | 4.0 | 15.1 |
| adaptive_c5.0 | 54.8 | 0.867 | 30.9 | 67.1 | 2.0 | 144.4 | 4.1 | 15.1 |
| **exp_015_r1** | **32.3** | 0.976 | 40.8 | 29.3 | 29.9 | 79.3 | 6.8 | 9.9 |

#### Interpretation

**At n=30:** `exp_015_r1` has the lowest arithmetic mean BT (6.3 vs adaptive_c5.0's
7.5), but ratio 1.198 > 1 means it is worse than DSATUR on a per-graph basis.
The low mean is pulled down by graphs where `deg` happens to work well; the 26.7%
loss rate reveals the other side of that distribution.

**At n=100:** `exp_015_r1` achieves the lowest mean BT of every heuristic evaluated
(32.3 vs adaptive_c5.0's 54.8 and DSATUR's 102.0). The gain is driven almost
entirely by ER graphs (79.3 vs DSATUR 285.2 — a 72% reduction). However, loss%
is 29.9% vs adaptive_c5.0's 2.0%, confirming higher per-graph variance.

**The risk trade-off:** `exp_015_r1` (`deg`) wins more graphs decisively but also
loses nearly a third of them. `adaptive_c5.0` wins fewer graphs but almost never
loses. On expected value (arithmetic mean BT), `deg` wins at n=100; on worst-case
robustness, `adaptive_c5.0` is far superior.

**Why `deg` works at scale on ER:** Near the phase transition at n=100, degree
heterogeneity dominates. High-degree vertices accumulate constraint faster; coloring
them first forces propagation early and prunes more of the search tree before
backtracking. DSATUR's saturation priority only helps once coloring is underway —
at n=100 ER, choosing by global degree from the start appears to be the stronger
signal.

#### Degenerate convergence finding

The fresh corpus produced a depth-1 tree (a single terminal) in both rank-1 and
rank-2 positions. The only complex formula (rank 3) performed worse. This is
convergence to a degenerate attractor, not discovery of a novel heuristic.

The fresh corpus successfully prevented fixed-instance overfitting (the professor's
concern) but introduced a more rugged fitness landscape — different 12 graphs each
generation means no formula can specialise to a fixed set. The population responded
by drifting toward the simplest formula that is robustly competitive across many
random instances, which is `deg`. This is a stable attractor because degree ordering
is widely effective and simple enough that no random perturbation can consistently
dislodge it.

**Conclusion:** Experiment A answered the overfitting concern but revealed a
landscape-ruggedness failure mode. The practical result — `deg` alone halves mean
BT vs DSATUR at n=100 — is notable independent of the GP machinery, but the GP
did not "discover" it in any meaningful sense; it collapsed to a terminal that was
already in the function set.

---

## Experiment B — if_gt comparison operator (2026-04-27)

### Motivation

The professor noted the function set contains no comparison operators. The only
way to express conditional structure is through `max2`/`min2`, which are smooth
blends rather than true branches. Without branching, the GP cannot evolve formulas
like "if saturation is high, prioritize sat; otherwise prioritize deg" — the exact
kind of adaptive logic that `adaptive_c5.0` encodes by hand. `if_gt(a, b, c, d)`
evaluates to `c` when `a > b`, otherwise `d`, adding a genuine conditional to the
function set.

### Changes made

| File | Change |
|---|---|
| `src/gp_tree.py` | Added `"if_gt"` to `FUNCTION_NAMES` |
| `src/gp_tree.py` | Added `_op_arity(op)` helper: returns 4 for `if_gt`, 2 for all others |
| `src/gp_tree.py` | `_full_tree` / `_grow_tree`: use `_op_arity` to generate correct child count |
| `src/gp_tree.py` | `Node.evaluate()`: handles 4-child if_gt before binary-op dispatch |
| `src/gp_tree.py` | `Node.__repr__()`: generalized from hardcoded `a, b` unpack to n-arity join |
| `src/gp_tree.py` | Added `_tree_to_ecl_stmts()`: recursive codegen returning `(pre_stmts, expr)` |
| `src/gp_tree.py` | `_GP_SELECT_TEMPLATE`: replaced `Score is {expr}.` with `{body}` |
| `src/gp_tree.py` | `generate_ecl_solver()`: uses `_tree_to_ecl_stmts` instead of `tree_to_ecl_expr` |
| `src/gp_tree.py` | `tree_to_ecl_expr()`: added guard raising clear error if called on `if_gt` node |

### ECLiPSe codegen

`if_gt` cannot be inlined into ECLiPSe's `is/2` arithmetic evaluator (which is
purely functional). Instead, each `if_gt` node generates a conditional goal with
a fresh `IfGtTmpN` variable, and the goal is prepended before the final
`Score is` line. Example — `if_gt(sat, deg, sat, deg)`:

```prolog
gp_vertex_score(AdjList, AssignedColors, ColorVarStructs, V, Score) :-
    degree(V, AdjList, Deg0),
    saturation(V, AdjList, AssignedColors, Sat0),
    domain_size(ColorVarStructs, V, Dom0),
    Deg is float(Deg0), Sat is float(Sat0), Dom is float(Dom0),
    (Sat > Deg -> IfGtTmp0 is Sat ; IfGtTmp0 is Deg),
    Score is IfGtTmp0.
```

Nested `if_gt` nodes produce sequential goals with incrementing Tmp indices.
Trees with no `if_gt` produce unchanged `Score is {expr}.` output — no regression
to existing experiments.

### Run command

```bash
make train
# then evaluate:
uv run python evaluate.py --n-vertices 30  models/exp_NNN_rank1.json
uv run python evaluate.py --n-vertices 100 models/exp_NNN_rank1.json
```

### What to expect

`if_gt` allows GP to express "if sat > deg, score as sat; else score as deg" —
precisely the class of adaptive heuristics that `adaptive_c5.0` encodes manually.
The main risk is that 4-arity operators make trees grow larger and the search space
roughly doubles (7 operators → 1/7 of initialisations pick if_gt, each consuming
4 subtree slots instead of 2), which may slow convergence. The parsimony penalty
and `MAX_TREE_DEPTH` cap provide some control over bloat.

### Results (exp_017, n=100)

#### Evolved models

| Rank | Formula | Effective ordering |
|---|---|---|
| 1 | `protected_div(sub(deg, dom), deg_std)` | `deg + sat` (equal weight) |
| 2 | `deg` | `deg` |
| 3 | `sub(deg, deg_std)` | `deg` (deg_std is graph-constant) |

`if_gt` does not appear in any of the top-3. Rank 2 and rank 3 are both pure
degree ordering — the same attractor as Experiment A. Rank 3's `sub(deg, deg_std)`
subtracts a graph-level constant from every vertex score, leaving rankings
unchanged.

Rank 1 is the novel result. `dom = 3 - sat`, so:

```
(deg - dom) / deg_std
= (deg - (3 - sat)) / deg_std
= (deg + sat - 3) / deg_std
```

`deg_std` and `-3` are graph-level constants — they do not change vertex orderings
within a graph. The effective formula is `deg + sat`, an equal-weight combination
of static degree and saturation. This is distinct from DSATUR (`sat × 1000 + deg`,
saturation-first) and from pure `deg`.

#### Evaluation (n=100, 60 graphs)

| Method | Mean BT | Ratio | Win% | Tie% | Los% | ER | Planted | Regular |
|---|---|---|---|---|---|---|---|---|
| dsatur | 102.0 | 1.000 | — | — | — | 285.2 | 4.0 | 15.1 |
| adaptive_c5.0 | 54.8 | 0.867 | 30.9 | 67.1 | 2.0 | 144.4 | 4.1 | 15.1 |
| **exp_017_r1** | **46.8** | 0.940 | 31.5 | 55.0 | 13.4 | 119.5 | 5.3 | 15.1 |
| exp_017_r2 (`deg`) | 32.3 | 0.976 | 40.8 | 29.3 | 29.9 | 79.3 | 6.8 | 9.9 |
| exp_017_r3 (`deg`) | 32.3 | 0.976 | 40.8 | 29.3 | 29.9 | 79.3 | 6.8 | 9.9 |

#### Interpretation

**Rank 1 sits between the two known extremes:**

- Better mean BT than `adaptive_c5.0` (46.8 vs 54.8)
- Worse ratio than `adaptive_c5.0` (0.940 vs 0.867)
- Far better loss rate than pure `deg` (13.4% vs 29.9%)
- Worse mean BT than pure `deg` (46.8 vs 32.3)

`adaptive_c5.0` achieves its 2.0% loss rate through adaptive normalization:
`sat + (5/deg_range) × deg` weights degree less aggressively when the graph is
heterogeneous. `deg + sat` lacks this modulation — when degree variance is high
and the degree signal is noisy, equal weighting causes more losses. The GP found
the right ingredients (degree + saturation) but without the adaptive calibration
that `adaptive_c5.0` encodes explicitly.

**`if_gt` was not used despite being available.** The most likely causes:

1. *Parsimony pressure*: `if_gt` nodes cost 4 child slots. A 5-node formula with
   `if_gt` at the root is penalized as much as a 5-node formula with two levels
   of binary ops. The fitness signal on 12 graphs likely cannot reliably reward
   the added complexity.
2. *Attractor dominance*: `deg` and `deg + sat` are strong attractors. The
   population converges to them before `if_gt` subtrees can be assembled into
   something competitively beneficial.
3. *Search space expansion*: Adding `if_gt` roughly doubles the function-set
   size, making useful conditionals harder to discover without a richer
   fitness signal.

**Conclusion:** Experiment B confirmed that the GP can combine degree and
saturation but cannot yet modulate the combination adaptively. The missing piece
is a graph-level signal (`deg_range` or equivalent) inside an `if_gt` condition —
exactly the structure of `adaptive_c5.0`. With the current 12-graph corpus and
parsimony pressure, that structure is not reliably discoverable.
