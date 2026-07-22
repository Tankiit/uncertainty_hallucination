# Path (c): The Density & Saturation Paper — What To Change

**Thesis (provisional, pending §1):** credal width computed over KMeans frames of
LLM hidden states is dominated by *local density* rather than epistemic spread,
because (i) the standard coefficient `1 − 1/|F_k|` saturates on empirical frames
and (ii) at usable temperatures the mass is near one-hot, so `W` degenerates into
a landing-cluster-size lookup. Practitioners applying RS-UQ to representation
space are measuring typicality.

**Audience:** anyone building on RS-NN / RS-LLM in representation space. This is a
*negative-methodological* paper — it says a widely-assumed reading of a standard
quantity is wrong in this regime, and shows why mechanically.

---

## §1 — FIRST: establish the mechanism (this is not optional)

Everything rests on one claim you have not yet tested: **that landing-cluster size
explains the `W` gap between pools.** Right now you have circumstantial evidence
(break-pairing, τ=10 null, saturation) but no direct demonstration.

Run these, reframed from paired to **marginal** (break-pairing showed pairing is
inert, so pool-level comparisons are the right unit):

### R1 — Is `W` numerically a size lookup?
```
corr( W , 1 − 1/|F_{argmax m}| )   over all 2N items, per τ
```
If > 0.95 at your headline τ, `W` *is* the size-only approximation.

### R2 — Does size alone reproduce the pool gap?
```
P( size(wrong item) < size(correct item) )   for random cross-pool pairs
```
Compare to the observed 0.4241 (i.e. expect ≈ 0.58 if size fully explains it).
**Use the break-pairing construction** — random cross-pool draws, not within-question.

### R3 — Does the gap survive conditioning on size? ← **the decisive test**
Stratify all items by landing-cluster size (deciles). Within each stratum,
compare `W` for correct-pool vs wrong-pool items.
- **Gap vanishes within strata** → density fully explains it → **paper (c) confirmed**
- **Gap persists within strata** → `W` carries something beyond size → **you're in
  path (a), not (c)** — reframe before writing

### R4 — Density directly
Skip the cluster proxy: compute k-NN distance (k=10, 50) for every item in `H_all`.
```
corr( W , −kNN_dist )        and     P( kNN_dist(wrong) > kNN_dist(correct) )
```
This tests density *without* the clustering intermediary, so it separates "KMeans
carves dense regions into big clusters" from "the effect is about density itself."
Strongest single piece of mechanism evidence.

**Do not write §3–§5 until R3 returns.**

---

## §2 — What to CHANGE in the current setup

| Current | Change to | Why |
|---|---|---|
| `τ = 1.0` as headline | **Report the full sweep; no single headline τ** | τ=1 was arbitrary and sits at `max_k m_k` = 0.53. The sweep *is* the finding — it shows the one-hot→uniform transition and where `W` stops meaning anything. |
| Paired / matched-confidence framing | **Marginal two-sample framing** | Break-pairing proved pairing is inert. Continuing to present paired statistics overstates the design. |
| `W` as "epistemic spread" | **`W` as a statistic whose behaviour is being characterised** | Don't assume the interpretation the paper is disputing. |
| AURC/deferral screen as the outcome | **Distributional comparison + mechanism tests** | Deferral was never validly testable on this cache (error isn't model-produced). Drop the deferral claim entirely. |
| Sign test with ties in denominator | **Ties dropped (already fixed)** | Keep this; it's a real methodological point and it mattered at τ=10. |
| A7 as "cardinality vs blind" verdict | **A7 as evidence of saturation, then re-run rescaled** | Current A7 null is uninformative — the channel was flat. |

---

## §3 — What to ADD (the constructive half)

A pure negative is publishable but thin. These make it a contribution rather than
a complaint:

### A. The saturation analysis (analytic, cheap, high value)
Characterise `1 − 1/|F_k|` as a function of cluster size:
- coefficient reaches 0.9 at |F_k| = 10, 0.99 at 100, 0.999 at 1000
- so **all information lives in clusters of size < ~10**
- report, for your frames, what fraction of *mass* lands in the saturated regime
- state the general condition: the coefficient is informative only when the size
  distribution is concentrated below ~10, which KMeans on 13k points at K≤400
  never produces

This is a clean, general, reusable result. It applies to anyone's frame, not just
yours.

### B. Rescaled coefficients (the fix)
Propose and test alternatives with range on empirical size distributions:
```
W_log  = Σ_k m_k · log|F_k| / log(max|F_k|)
W_rank = Σ_k m_k · rank(|F_k|)/K
W_norm = Σ_k m_k · (|F_k| − min)/(max − min)
```
Re-run the pool comparison with each. Two possible outcomes, both useful:
- rescaled versions still track density → **the problem is density, not the
  coefficient** (stronger negative)
- rescaled versions decouple from density → **the coefficient was the problem**
  (constructive fix, and a better paper)

### C. The τ characterisation as a design guideline
Turn the sweep into practical guidance: identify the regime where `m` is neither
one-hot (`W` = size lookup) nor uniform (`W` = constant). Report whether such a
regime exists at all for high-dimensional hidden states. If it's narrow or empty,
**that is a substantive finding about applying RS-UQ in rep-space.**

### D. Density-decoupled frames (optional, strongest if it works)
Try balanced/equal-size KMeans so landing-cluster size is uninformative by
construction. If `W` then shows no pool gap, that closes the argument: the entire
effect was size. If a gap remains, `W` has content beyond density.

---

## §4 — What to DROP

- **The deferral claim.** Not testable on this cache. One Limitations paragraph
  explaining why (error labels aren't model-produced; at deployment all states are
  on-distribution) — this is itself a useful caution.
- **The inverted-uncertainty pivot.** Break-pairing killed the paired reading it
  rested on.
- **C-vs-B / headline-vs-probe machinery.** Irrelevant now; no arm is headlining a
  deferral claim.
- **The recon arm.** Mis-specced (targets `m_geometric`) and broken (R²<0). Drop or
  mention in one line. Don't debug it for this paper.
- **A3 controls, A1 ladder, foil-cell matrix as planned.** All were built for the
  deferral question.

---

## §5 — What SURVIVES (and it's a lot)

These are already run and directly support (c):

| Asset | Role in paper (c) |
|---|---|
| Break-pairing control | **Central.** Proves the effect is marginal, not paired — first hint of a distributional/density mechanism |
| Swap-labels control | Calibration; shows the test is sound |
| τ sweep | **Central.** The one-hot → uniform characterisation |
| T0.2 size distribution (1/32/809) | **Central.** The saturation evidence |
| Tie-handling correction | Methodological rigour; mattered at τ=10 |
| T1.1 A7 null | Reframed as *evidence the channel was saturated*, not as a cardinality verdict |
| 6,554-pair independent replication | Robustness of the base effect |

You have most of the paper's evidence already. §1 adds the mechanism; §3 adds the
constructive half.

---

## §6 — Framing and positioning

**Title direction:** something like *"What Does Credal Width Measure in
Representation Space?"* or *"Saturation and Density in Random-Set Uncertainty over
Hidden States."* Ask-a-question framing suits a characterisation paper.

**Relationship to RS-NN / RS-LLM:** respectful and specific. Their frames are over
*class labels* / *vocabulary* — spaces where focal sets are small and the
cardinality coefficient has range. Your finding is that **the construction does not
transfer to hidden-state frames**, where cluster sizes span three orders of
magnitude. That's a scope result about their method, not a refutation of it. Say
that explicitly; it's both correct and collegial.

**Venue fit:** this is a solid workshop paper or a short/findings-track submission.
It could reach a main track if §3B (rescaled coefficients) or §3D (balanced frames)
yields a working fix — a diagnosis *plus* a remedy is a full paper; a diagnosis
alone usually isn't.

**Relationship to L1 theory:** unchanged and undamaged. Claim C is about belief
functions abstractly; nothing here contradicts it. The finding is that a *particular
empirical instantiation* fails to realise the theoretical quantity — which is a
useful, non-threatening bridge between the theory lane and practice. Worth one
sentence so the lanes stay coherent.

---

## §7 — Immediate next actions

1. **R3 + R4** (size-conditioning, kNN density) — decides (c) vs (a). One run.
2. **§3A saturation analysis** — analytic, no compute, write it today.
3. **§3B rescaled coefficients** — cheap, and determines whether you have a fix.
4. Only then: outline, and decide venue based on whether 3B/3D produced a remedy.

**Stop condition to watch:** if R3 shows the gap *persists* within size strata,
you're not writing (c). Reframe to (a) — "credal width distinguishes on- from
off-distribution continuations" — before drafting anything.