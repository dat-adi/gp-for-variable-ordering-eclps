# Reviewer Report: "GP as Hypothesis Generator"

**Paper:** GP as Hypothesis Generator: Evolving and Distilling an Adaptive Variable
Ordering Heuristic for Graph 3-Coloring

**Reviewer synthesis:** combines independent analyses from two reviewers; overlapping
findings are merged and the sharpest version of each critique is kept.

---

## Summary

The paper applies GP to discover variable-ordering heuristics for Graph 3-Coloring in
ECLiPSe CLP(FD), documents four fitness-formulation failures, extracts feature-importance
signals from those failures, and distills them into `adaptive_c5.0`:

    Score(v, G) = sat(v) + 5/Δdeg(G) · deg(v)

The heuristic is validated with bootstrap CIs and five-seed cross-validation. The core
narrative — GP fails as a direct optimizer but its failures expose structure that a human
converts into a reliable formula — is interesting and honest.

The paper is **not ready to publish in its current form.** Two of the three central
contributions contain technical errors (the dom identity, the ablation logic), the
abstract overclaims significance at n=30, and the GP-as-methodology framing remains a
retrospective story rather than a replicable procedure.

---

## Strengths

- Honest reporting of GP instability across seeds and fitness formulations.
- Appropriate statistical tools (bootstrap CIs, five-seed cross-validation, blind holdout).
- Clean final formula with sub-1% runtime overhead.
- Improvement that grows with n without re-tuning is genuine positive evidence.

---

## Major Issues

### M1 — dom = 3 − sat is a structural identity, not an empirical discovery

**Lines:** 63, 113, 377–385

The paper frames the zero marginal value of `dom` as "an empirical proof" and lists it as
a numbered contribution (Section 1, point 2). This is overclaimed on two levels.

**Level 1 — the caveat is wrong.** The paper states the identity holds "when no color
appears twice" in N(v). This is incorrect. The domain of v is the set of colors *not
used by any colored neighbor*, i.e., not forbidden by any neighbor. Repeated colors in
N(v) do not change the forbidden-color set — if two neighbors both have color 1, color 1
is still forbidden exactly once. Therefore `dom(v) = 3 − sat(v)` holds **unconditionally**
in any valid partial 3-coloring, not just in the regime where repetitions are unlikely.
The footnote confuses the forbidden-color set with constraint-propagation behavior.

**Level 2 — the identity is definitional.** With 3 available colors, sat(v) colors
forbidden, dom(v) = 3 − sat(v) follows from set cardinality. No experiment is needed to
establish it; any constraint programmer would derive it at problem-setup time.

**Fix:** Rewrite Section 5.2 as a one-paragraph theoretical observation:
> "Since dom(v) = 3 − sat(v) holds unconditionally in any valid partial 3-coloring
> (dom counts available colors, sat counts forbidden ones, and 3 − sat = dom by
> definition), any formula containing only sat and dom is algebraically equivalent to
> sat-only. This is a structural property of the 3-coloring model, not a GP discovery."

Remove "empirical proof" from the abstract (line 63) and the contribution list (line 113).
What remains genuinely interesting is that GP trees kept allocating capacity to `dom`
despite its redundancy — that is a fitness-design insight about GP's ability to identify
algebraically equivalent features, and should be reframed as such.

---

### M2 — Ablation table uses wrong proxies; "deg is necessary" conclusion is circular

**Lines:** 228, 389, 650–683

Line 652 states: "Removing deg recovers DSATUR (α → 0)."

This is wrong. Setting α = 0 gives `Score(v) = sat(v)` — **sat-only**, not DSATUR.
DSATUR selects the vertex with highest saturation *and breaks ties by static degree*.
Sat-only has no degree tiebreaking. These are empirically different: Section 5.3 itself
reports sat-only at 17.1 mean BT vs. DSATUR at 7.9 mean BT — a factor of 2.2.

The ablation table (Table 5) then uses DSATUR as the proxy for "feature removed: deg,"
showing ratio [1.000, 1.000] by definition (DSATUR is the baseline). This makes the
conclusion "deg is necessary — removing it (DSATUR) eliminates all improvement"
**tautological**: DSATUR is the reference point, so of course removing the additional
degree term returns you to ratio 1.0. The table does not show what happens when degree
is truly removed (i.e., sat-only), which would show ratio ~2.2 — a much stronger argument
for deg's necessity.

The same issue applies to the dom row: "removing dom corresponds to first-fail
(DSATUR-equivalent)" conflates two separate claims. First-fail selects minimum domain;
DSATUR selects maximum saturation. In 3-coloring these coincide because dom = 3 − sat,
but the paper needs to state this derivation explicitly rather than asserting equivalence.

**Fix — rebuild the ablation table:**

| Feature removed | Correct proxy heuristic | Justification |
|---|---|---|
| none | adaptive_c5.0 | — |
| deg | sat-only (α = 0, no tiebreak) | removes explicit and implicit deg |
| sat | IDO | existing measurement |
| dom | first-fail | equiv. to sat-only by identity in M1 |
| adaptive term | DSATUR | α → 0 with DSATUR's tiebreak intact |

Use the sat-only measurements already reported in Section 5.3 (mean BT 17.1 at n=30)
as the deg-removed row. This makes the "deg is necessary" conclusion empirically grounded
rather than circular.

---

### M3 — Abstract overclaims significance at n=30; statistical language needs tightening

**Lines:** 69–72, 602–603, 637

The abstract states the heuristic "beats DSATUR at all tested scales." At n=30 the
bootstrap CI is **[0.920, 1.033]** — it crosses 1.0. The paper acknowledges on page 9
that "no heuristic achieves individual statistical significance at n=30," making the
abstract claim directly inconsistent with the body.

"Overlapping standard deviations" (line 602) is not a valid significance test. The
bootstrap CIs are computed on seed-9999 only; the claim "statistically significant
improvement" (line 637) is supported only for that holdout, not across all five
generator seeds.

**Fixes:**
- Abstract: "at n ≥ 50, bootstrap CI lies entirely below 1.0; at n=30, the
  cross-validated mean ratio is 0.949 but individual-holdout significance is not achieved."
- Line 602: replace "statistically indistinguishable (overlapping standard deviations)"
  with "the point estimates overlap and neither achieves significance on individual holdouts."
- Line 637: replace "confirming a statistically significant improvement" with
  "the CI lying below 1.0 on the seed-9999 holdout is consistent with improvement, though
  significance across all five generator seeds requires a paired test."

---

### M4 — Causal explanation for GP failure is asserted, not established

**Lines:** 346–349, 706–717

The paper moves from "our four fitness formulations failed" to the general claim "any
fitness function based on local features will have a noisy gradient at the hard instances
that matter most." This conflates four possible explanations:

1. The surrogate objectives were poorly aligned with BT count.
2. The search budget (200 generations, 150 individuals) was insufficient.
3. The primitive set lacked the expressive power needed.
4. Local vertex features genuinely cannot discriminate orderings at the phase transition.

The paper establishes (1) through the fitness-formulation progression but presents (4) as
if it were a demonstrated conclusion. The footnote citing exponential sparsity of
satisfying colorings is consistent with (4) but does not rule out (1)–(3).

**Fix:** Reframe as a hypothesis rather than a conclusion:
> "The convergence instability is consistent with the hypothesis that 1-hop features
> carry insufficient discriminating power near the phase transition, but we cannot rule
> out that improved surrogate objectives or a larger budget would close the gap."

---

## Medium Issues

### Med1 — The heuristic's novelty relative to DSATUR is unquantified

**Lines:** 471–474, 523–535

`adaptive_c5.0` adds `(5/Δdeg)·deg(v)` to the saturation score. Whether this changes
the ordering relative to DSATUR depends entirely on whether the degree term ever
overrides a saturation difference. The paper never reports:

- What fraction of branch points does `adaptive_c5.0` make a different selection than DSATUR?
- Are the gains concentrated at tie-breaking branch points (sat tied, deg breaks) or do
  they also occur when the formula reverses a saturation preference?

Without this, the result reads as "a tuned degree weight helps at tie-breaking" rather
than a new heuristic principle. A one-table experiment counting branching-decision
divergence would sharpen the claim considerably.

---

### Med2 — Section 4 and Appendix A are redundant; cut one

**Lines:** 317–350 (Section 4), 778–833 (Appendix A)

Section 4 summarizes all four fitness formulations in ~650 words. Appendix A covers
the same four formulations in ~700 words with more experimental detail. Neither version
is complete enough to stand alone. The result is that readers encounter the same material
twice with neither instance being definitive.

**Fix:** Reduce Section 4 to a 3–4 sentence overview with a pointer to Appendix A, or
merge them and cut the redundant prose. The appendix version is more useful; the summary
version is more readable — pick one and delete the other.

---

### Med3 — The 52% ER BT reduction claim needs per-type error bars

**Lines:** 642–644

"adaptive_c5.0 reduces ER BT by 52% at n=100 (153.8 vs. 317.7)" — this is the paper's
most striking quantitative claim and appears without standard deviation or CI on the
ER-only subset. The aggregate n=100 cross-validated std is 128.6 with mean 102.8,
indicating extreme right-skew dominated by hard ER instances. A 52% reduction on
precisely the high-variance class needs its own error characterization. As written it
could be driven by a small number of instances where the heuristic happened to win on
very hard graphs.

**Fix:** Report mean ± std and a bootstrap CI for the ER-only subset separately.

---

### Med4 — Sub-expression extraction methodology is not explained

**Lines:** 392–399

The key scientific contribution of the paper — recovering a useful ordering rule from
one successful GP tree when five of six seeds diverged — gets one paragraph. Missing:

- How was exp_003_r1's expression algebraically simplified? By hand? Automated?
- What principled criterion determined which sub-expression to extract?
- Why is a sub-expression from one successful tree among six considered trustworthy?

Without answers, "GP as hypothesis generator" is a retrospective narrative, not a
replicable methodology. A 1-page description of the extraction procedure (even informal)
would substantially strengthen the contribution.

---

### Med5 — Irrelevant baselines inflate Section 6

**Lines:** 438–465

RLF-static (ratio 4.7–6.6) and DBLAC-static are included in the cross-scale comparison.
Both are incompatible with CP search by design — RLF commits entire color classes before
propagation, which is the worst possible CP ordering. Demonstrating this adds no insight
to the comparison against `adaptive_c5.0`.

The space would be better spent including dom/wdeg (cited in related work as the closest
adaptive competitor) or explaining why it was excluded.

---

### Med6 — Reproducibility gaps

**Lines:** 221–235, 263–276, 641

The following are not sufficiently specified for replication:

- Planted-partition parameters (community sizes, intra/inter-community edge probabilities
  per difficulty level).
- Timeout policy (what happens to timed-out instances in the BT statistics?).
- Whether sat/unsat ratios differ by graph family at n=50 and n=100.
- Exact ECLiPSe tie-breaking defaults when the custom heuristic scores are equal.
- Per-family graph counts at n=50 and n=100 (only n=30 counts are given).

---

## Minor Issues

- **Rhetoric:** "Unambiguous" (line 675), "genuine generalization" (line 721), "strictly
  dominates" (line 499) are too absolute for results with the observed variance. Use
  "consistent," "empirically supported," "dominates on all tested metrics."
- **Footnote overload:** 20+ footnotes interrupt the reading flow. Definitions of
  ramped half-and-half, tournament selection, and IDO belong inline or in the notation
  table. Keep footnotes for caveats that would interrupt a sentence, not for definitions.
- **Editorial tone:** "The most scientifically productive phase of the project" (Section 5
  intro) belongs in a blog post, not a paper.
- **Δdeg = 0 edge case:** The paper says collapsing to α=0 "exactly matches DSATUR" on
  regular graphs. DSATUR still uses degree as a tiebreaker; sat-only does not. On
  4-regular graphs the degree tiebreaker never fires (all degrees equal), so the claim
  is accidentally correct but for the wrong reason. One sentence clarifying this avoids
  a reviewer objection.

---

## Recommendation

**Major revision required.** The two technical corrections (M1 and M2) must be made
before the feature-importance claims are trustworthy. The statistical language (M3) must
be tightened before the abstract is accurate. These are not cosmetic changes — M2 in
particular requires re-running or re-framing the ablation with a sat-only proxy for
"deg removed."

The narrative core (GP as hypothesis generator, honest failure reporting, clean final
formula) is publishable in spirit. With the corrections above this is a workshop or
short-paper contribution; with Med1 (decision divergence analysis) and Med4 (extraction
methodology) also addressed, it approaches a full conference paper.

**Priority order for revision:**
1. M2 — fix the ablation table (affects conclusions in Section 8)
2. M1 — reframe dom discussion as a theoretical identity (affects abstract and intro)
3. M3 — fix the n=30 claim in the abstract
4. M4 — hedge the GP failure explanation
5. Med2 — cut Section 4 / Appendix A redundancy
6. Med1 — add branching-decision divergence analysis
7. Med3 — add per-type error bars on the 52% ER claim
8. Med4 — describe sub-expression extraction procedure
9. Med5/Med6 — cut irrelevant baselines, pin down experimental details
