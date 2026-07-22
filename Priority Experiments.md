# AAAI L2 — Priority Experiments (Theoretical & Practical)

**Framing.** "Theoretical experiments" here does **not** mean experiments that
establish theory — L1 owns Claim C, and proving it here cannibalises that lane.
It means experiments that test whether the *cited* theory's prediction cashes out
empirically. Those decide whether your theory section is load-bearing or
decorative.

**Why they come first:** their outcomes determine what the applied experiments are
*allowed to claim*. Running the foil matrix before knowing whether the headline arm
is circular risks burning compute on a result you must later demote.

**Cost legend:** ⚡ = minutes, on existing run. ⏱ = hours. 🔋 = full matrix sweep.

---

# TIER 0 — RUN BEFORE ANYTHING ELSE (⚡, on data you already have)

These three cost almost nothing, use the completed HaluEval run, and each can
*invalidate downstream work*. Not running them first is the main way to waste
effort.

## T0.1 — `ρ(W, err | conf)` per arm  ⚡ **[THEORY-TESTING · decisive]**
**Question:** is the trained arm's +0.077 a genuine width result (C) or a
supervised probe in disguise (B)?
**Why first:** it decides headline-vs-probe for the entire paper. Every downstream
claim inherits this verdict.
**Already computed** in `screen.py` as `partial_corr`; just surface per-arm.
**Read:** moderate → C confirmed, headline stands. Large → B in disguise, demote
the arm to probe and switch to the fallback abstract.
**Falsifies:** the paper's central claim if large.

## T0.2 — Focal-set size distribution  ⚡ **[THEORY-TESTING · prerequisite]**
**Question:** do the `|F_k|` actually *vary*?
**Why it matters:** the cardinality channel is the entire DS signature. If the
frame is all-singletons, `W ≡ 0`; if one giant cluster, `W ≈ const`. Either way the
belief-function framing is vacuous and A7 cannot mean anything.
**Output:** histogram of `|F_k|` per frame, per K.
**Falsifies:** the DS framing outright if degenerate — and would explain a NULL.

## T0.3 — Geometric vs recon mass divergence  ⚡ **[PRACTICAL · sanity]**
**Question:** do the trained-recon masses actually differ from geometric?
**Why:** if `m_recon ≈ m_geometric`, A1's middle rung is vacuous — you have two
arms measuring one thing.
**Check:** mean `|m_geo − m_recon|`, plus correlation of the resulting `W`s.
**Falsifies:** the three-arm ladder's structure.

---

# TIER 1 — THEORY-TESTING (⏱, decides what the paper claims)

## T1.1 — A7: cardinality vs cardinality-blind functionals ⏱ **[highest theoretical value]**
**Question:** does the `|F_k|` channel carry signal beyond generic mass dispersion?
**Design:** `credal_width` vs `mass_entropy`, `1 − max_k m_k`, `gini` — all scalars
off the **same** `m`, differing only in whether cardinality is used. Same screen,
same CI.
**Why it's the single most important theory experiment:** it is the only test that
distinguishes "random-set width" from "soft clustering with a spread scalar." Your
whole DS section rests on it.
**Read:** `W` wins CI-separated → DS is the mechanism, headline the random-set
claim. Ties → DS is framing; report honestly as generic spread.
**Run on:** headline cells and arms, not once.

## T1.2 — A3: signal integrity (W vs shuffled / gaussian) ⏱ **[theory-adjacent]**
**Question:** is it the *width* doing the work, or merely *a feature of matching
scale*?
**Design:** replace `W` with (i) a permutation of `W` (same marginal, destroyed
item-alignment) and (ii) Gaussian noise moment-matched to `W`.
**Why:** the cheapest possible refutation of "you just added a feature." Reviewers
reach for this immediately.
**Read:** `W_true` ≫ both controls, or `W` is not the mechanism.

## T1.3 — Same-`conf` stratum analysis ⏱ **[theory-testing · the direct test]**
**Question:** the smoking-gun version of Claim C's empirical analogue — among pairs
where confidence is *matched*, does `W` still order correct vs wrong?
**Design:** select items with `|conf_i − conf_j| < ε`; within that stratum, measure
whether `W` discriminates error. This isolates exactly the information `conf`
cannot express.
**Why it's valuable:** it is the closest experimental analogue to the impossibility
result, and answers "is `W` non-redundant" *directly* rather than through a partial
correlation. Strong figure material.
**Read:** above-chance discrimination in the matched-confidence stratum is the
cleanest possible evidence for non-redundancy.

---

# TIER 2 — PRACTICAL / APPLIED (🔋, produces the actual result)

## T2.1 — The foil-cell matrix 🔋 **[the paper's result]**
**Design:** PopQA + MedQA × {LLaMA-3.1-8B, Mistral-7B, Qwen2.5-7B}, K ∈ {100, 200},
5 seeds, bootstrap 2000.
**Why here and not earlier:** HaluEval is the sanity cell — you've pre-committed
not to headline it. *This* is where the result lives. But it's also the most
expensive, so Tier 0/1 should have already settled what a positive result would
mean.
**Read:** the verdict matrix → outcome (a) / (b) / (c) per the roadmap.
**Note:** these cells are the deferral paper's largest exogenous-proxy failures —
the most room for an endogenous signal to help.

## T2.2 — A2: K-sweep 🔋 **[load-bearing confound control]**
**Question:** is the verdict an artifact of cluster resolution?
**Design:** K ∈ {50, 100, 200, 400}; report gap ± CI vs K; flag any K with < 50
points/cluster.
**Why reviewers demand it:** a NULL invites "underpowered / wrong K," and a
positive invites "you tuned K." The sweep answers both.

## T2.3 — A4: marginal decomposition ⏱ **[the headline table]**
**Design:** AURC for `conf` alone, `W` alone, `conf + W`. This *is* the main table.
Partial correlation reported alongside.
**Why:** it's the result readers actually look at, and it makes the marginal
contribution legible rather than buried in a gap number.

## T2.4 — A1: the three-arm ladder ⏱ **[mechanism]**
**Design:** geometric → trained-recon (C) → trained-error (B), with epistemic tags.
**Why:** separates "learning helps" from "supervision-on-the-target helps" — two
completely different claims. Gated by T0.3 (if recon ≈ geometric, the middle rung
is vacuous).

---

# TIER 3 — ROBUSTNESS (appendix; run if time)

| # | Experiment | Value |
|---|---|---|
| T3.1 | **Symmetric frame** (both pools) vs `h_correct`-only | Confirms the reference-manifold choice isn't driving the result. *Higher value than its tier suggests* — it's a named modelling choice a reviewer will probe. |
| T3.2 | A8: frame-seed stability | A signal that flips sign across KMeans seeds isn't a signal. |
| T3.3 | A5: `τ` robustness band | You've decided not to tune; report stability across `τ ∈ {0.1, 0.5, 1, 2}`. |
| T3.4 | A6: pooling robustness | **Cannot run** — cache is pooled-only. Declare as future work in Limitations. |

---

# THE CRITICAL PATH (dependency-ordered)

```
T0.1 ρ(W,err|conf) ──┐
T0.2 size dist ──────┼──► decides WHAT the paper can claim  (⚡ today)
T0.3 geo≠recon ──────┘
          │
          ▼
T1.1 A7 (cardinality) ──► decides IF the DS framing is load-bearing  (⏱)
T1.2 A3, T1.3 same-conf ─► defends the signal's integrity
          │
          ▼
T2.1 foil matrix ────────► the actual result  (🔋)
T2.2 K-sweep, T2.3 A4, T2.4 A1 ──► the tables
          │
          ▼
T3.x robustness ─────────► the appendix
```

**Minimum publishable set:** T0.1, T0.2, T1.1, T2.1, T2.2, T2.3. Everything else
strengthens but is not load-bearing.

---

# The honest note on ordering

The instinct is to run the foil matrix first — it's the "real" experiment. Resist
it. Three ⚡ checks on data you already have can tell you that:
- the headline arm is circular (T0.1), or
- the frame is degenerate so `W` is meaningless (T0.2), or
- two of your three arms are the same arm (T0.3).

Any one of those changes what the foil matrix is *for*. A day of Tier 0 protects
weeks of Tier 2.

---

# Mapping experiments to claims (what breaks if each fails)

| Experiment | Claim it supports | If it fails |
|---|---|---|
| T0.1 `ρ` | the width is non-redundant with confidence | headline → probe; fallback abstract |
| T0.2 sizes | the cardinality channel is meaningful | DS framing vacuous; explains NULL |
| T1.1 A7 | DS structure is the *mechanism* | honest "generic spread" paper |
| T1.2 A3 | it's the width, not any feature | signal is not the mechanism |
| T1.3 same-conf | direct non-redundancy evidence | weakens but doesn't kill (partial corr remains) |
| T2.1 foil | the effect exists off the sanity cell | outcome (b), rigorous negative |
| T2.2 K-sweep | not a resolution artifact | confound uncontrolled; reviewers reject |
```