# Tier 0 + Tier 1 — llama3_8b / halueval_qa

6554 question pairs -> 13108 items, d=4096. Headline K=200, seeds=[0, 1, 2], B=2000, noise floor=0.02.
Confidence foil: negative generation logprob. Split: single 60/40 via screen.single_split_indices.

## T0.2 — focal-set size distribution (is the cardinality channel alive?)

| K | pts/cluster | singletons | size min/med/max | width_coef range | width_coef std |
|---|---|---|---|---|---|
| 50 | 262 | 0.0 | 2 / 159 / 1879 | [0.5000, 0.9995] | 0.1257 |
| 100 | 131 | 1.0 | 2 / 61 / 1650 | [0.5000, 0.9994] | 0.1240 |
| 200 | 66 | 4.3 | 1 / 32 / 809 | [0.0000, 0.9988] | 0.1529 |
| 400 | 33 ⚠ | 29.7 | 1 / 12 / 1245 | [0.0000, 0.9992] | 0.2841 |

## T0.1 — rho(W, err | conf) per arm (width vs supervised probe)

| arm | partial rho (mean±sd) | 95% CI (seed 0) | rho(W,err) | rho(W,conf) |
|---|---|---|---|---|
| geometric | -0.0588 ± 0.0272 | [-0.0846, -0.0231] | -0.0591 | -0.0053 |
| trained_unsupervised | +0.0623 ± 0.0044 | [+0.0353, +0.0873] | +0.0620 | -0.0004 |
| trained_supervised | -0.0740 ± 0.0160 | [-0.0898, -0.0288] | -0.0749 | -0.0127 |

## T0.3 — geometric vs recon mass (are two arms secretly one arm?)

- **mean TV(m_geo, m_recon)**: 0.7515 ± 0.0042
- **median TV**: 0.7784 ± 0.0069
- **corr(W_geo, W_recon)**: -0.0186 ± 0.0207
- **argmax cluster agreement**: 0.0751 ± 0.0209

## T1.1 — A7: cardinality vs cardinality-blind functionals

All four scalars come off the SAME mass vector; only `credal_width` uses |F_k|.


**arm: geometric**

| functional | gap (mean±sd) | CI (seed 0) | verdicts across seeds |
|---|---|---|---|
| credal_width (CARDINALITY) | -0.0026 ± 0.0018 | [-0.0054, -0.0006] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| mass_entropy (blind) | -0.0038 ± 0.0043 | [-0.0014, +0.0006] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| one_minus_max (blind) | -0.0173 ± 0.0131 | [-0.0123, -0.0071] | HURTS, SIGNIFICANTLY-WORSE-BUT-TINY |
| gini (blind) | -0.0136 ± 0.0098 | [-0.0115, -0.0070] | HURTS, SIGNIFICANTLY-WORSE-BUT-TINY |

**arm: trained_unsupervised**

| functional | gap (mean±sd) | CI (seed 0) | verdicts across seeds |
|---|---|---|---|
| credal_width (CARDINALITY) | -0.0238 ± 0.0020 | [-0.0352, -0.0185] | HURTS |
| mass_entropy (blind) | -0.0189 ± 0.0010 | [-0.0279, -0.0130] | HURTS, SIGNIFICANTLY-WORSE-BUT-TINY |
| one_minus_max (blind) | -0.0208 ± 0.0046 | [-0.0343, -0.0180] | HURTS, SIGNIFICANTLY-WORSE-BUT-TINY |
| gini (blind) | -0.0235 ± 0.0017 | [-0.0344, -0.0180] | HURTS |

**arm: trained_supervised**

| functional | gap (mean±sd) | CI (seed 0) | verdicts across seeds |
|---|---|---|---|
| credal_width (CARDINALITY) | -0.0018 ± 0.0009 | [-0.0053, -0.0007] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| mass_entropy (blind) | -0.1859 ± 0.0030 | [-0.1975, -0.1706] | HURTS |
| one_minus_max (blind) | -0.1886 ± 0.0024 | [-0.2012, -0.1735] | HURTS |
| gini (blind) | -0.1901 ± 0.0026 | [-0.2019, -0.1742] | HURTS |

## T1.2 — A3: signal integrity (W vs permuted / moment-matched Gaussian)


**arm: geometric**

| variant | gap (mean±sd) | CI (seed 0) | verdicts across seeds |
|---|---|---|---|
| W_true | -0.0026 ± 0.0018 | [-0.0054, -0.0006] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| W_permuted | -0.0039 ± 0.0045 | [-0.0013, +0.0007] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| W_gaussian | -0.0082 ± 0.0042 | [-0.0153, -0.0091] | SIGNIFICANTLY-WORSE-BUT-TINY |

**arm: trained_unsupervised**

| variant | gap (mean±sd) | CI (seed 0) | verdicts across seeds |
|---|---|---|---|
| W_true | -0.0238 ± 0.0020 | [-0.0352, -0.0185] | HURTS |
| W_permuted | -0.0011 ± 0.0012 | [-0.0001, +0.0003] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| W_gaussian | -0.0082 ± 0.0042 | [-0.0153, -0.0091] | SIGNIFICANTLY-WORSE-BUT-TINY |

**arm: trained_supervised**

| variant | gap (mean±sd) | CI (seed 0) | verdicts across seeds |
|---|---|---|---|
| W_true | -0.0018 ± 0.0009 | [-0.0053, -0.0007] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| W_permuted | -0.0051 ± 0.0063 | [-0.0017, +0.0003] | NULL (CI spans 0), SIGNIFICANTLY-WORSE-BUT-TINY |
| W_gaussian | -0.0082 ± 0.0042 | [-0.0153, -0.0091] | SIGNIFICANTLY-WORSE-BUT-TINY |

## T1.3 — same-conf stratum: P(W_wrong > W_correct) at matched confidence

Chance = 0.500. `conf` column shows how well the logprob foil separates the same pairs (it collapses to chance as the band tightens, by construction).

| arm | band | n pairs | max |Δconf| | P(W_wrong>W_correct) | 95% CI | above chance | P(conf) |
|---|---|---|---|---|---|---|---|
Traceback (most recent call last):
  File "/Users/tanmoy/research/Credal_Sets/Random_Sets/rsuq/summarise_tier01.py", line 114, in <module>
    main(sys.argv[1] if len(sys.argv) > 1 else "results_tier01.json")
  File "/Users/tanmoy/research/Credal_Sets/Random_Sets/rsuq/summarise_tier01.py", line 105, in main
    nabove = sum(1 for b in bs if b["above_chance"])
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/tanmoy/research/Credal_Sets/Random_Sets/rsuq/summarise_tier01.py", line 105, in <genexpr>
    nabove = sum(1 for b in bs if b["above_chance"])
                                  ~^^^^^^^^^^^^^^^^
KeyError: 'above_chance'

---

## Diagnostic: the `trained_unsupervised` (recon) head does not fit

Run separately (`MLPRegressor`, K=200, seed 0, test split):

| quantity | value |
|---|---|
| `n_iter_` | 16 (of max 300) — stopped on tol, not iteration cap |
| training `loss_` | 0.00103 |
| **R² vs its own geometric target (test)** | **−0.0390** |
| R² of the trivial "predict train-mean" baseline | −0.0003 |

The head converged to a near-constant predictor that is *worse than the mean*.
The small `loss_` is an artifact of scale: a 200-component mass vector has
typical entries ~0.005, so squared errors are ~1e-5 regardless of fit quality.
