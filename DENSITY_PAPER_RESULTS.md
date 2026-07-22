# Density & Saturation paper — §1–§4 results

Cell: **llama3_8b / halueval_qa**, 6554 question pairs (13108 items). K=200, seeds=[0, 1, 2].

Statistic throughout: **Mann-Whitney AUC, theta=P(wrong>correct)** — the exact two-sample Mann-Whitney AUC over all cross-pool pairs. θ = 0.5 is the null. θ < 0.5 means the quantity is *larger on the correct pool*.

Per §2, framing is marginal (two-sample), not paired, and no single τ is treated as the headline — the sweep is the result.


## §1 — Mechanism

### R1 — Is W numerically a landing-cluster-size lookup?

`corr(W, 1 − 1/|F_argmax m|)`. The doc's threshold: > 0.95 means W *is* the size-only approximation.

| τ | Pearson r (mean±sd) | Spearman ρ | mean max_k m_k | W std | ≥0.95? |
|---|---|---|---|---|---|
| 0.1 | 0.9997 ± 0.0001 | 0.9957 | 0.9745 | 3.91e-02 | **yes** |
| 0.5 | 0.9987 ± 0.0002 | 0.9755 | 0.7780 | 3.90e-02 | **yes** |
| 1.0 | 0.9947 ± 0.0008 | 0.9100 | 0.5420 | 3.82e-02 | **yes** |
| 2.0 | 0.9592 ± 0.0032 | 0.3402 | 0.2568 | 3.49e-02 | **yes** |
| 10.0 | 0.3532 ± 0.0294 | -0.6140 | 0.0159 | 1.10e-02 | no |

### R2 — Does size alone reproduce the pool gap?

| τ | θ(size alone) | θ(W) | θ(W) 95% CI | same direction? |
|---|---|---|---|---|
| 0.1 | 0.4293 ± 0.0087 | 0.4295 | [0.4311, 0.4500] | yes |
| 0.5 | 0.4293 ± 0.0087 | 0.4351 | [0.4332, 0.4522] | yes |
| 1.0 | 0.4293 ± 0.0087 | 0.4208 | [0.4227, 0.4411] | yes |
| 2.0 | 0.4293 ± 0.0087 | 0.3749 | [0.3434, 0.3614] | yes |
| 10.0 | 0.4293 ± 0.0087 | 0.5308 | [0.4945, 0.5148] | NO |

### R3 — Does the gap survive conditioning on size? **(decisive)**

Items stratified into deciles of landing-cluster size; θ recomputed within each stratum and pooled by stratum size.

| τ | θ(W) unconditional | θ(W) within size strata | deviation removed |
|---|---|---|---|
| 0.1 | 0.4295 | 0.4625 ± 0.0262 | 47% |
| 0.5 | 0.4351 | 0.4848 ± 0.0156 | 77% |
| 1.0 | 0.4208 | 0.4544 ± 0.0143 | 42% |
| 2.0 | 0.3749 | 0.3951 ± 0.0223 | 16% |
| 10.0 | 0.5308 | 0.4848 ± 0.0248 | 51% |

**Per-decile detail** (seed 0, all τ):

| τ | decile | size range | n corr | n wrong | θ |
|---|---|---|---|---|---|
| 0.1 | 0 | 1–31 | 558 | 667 | 0.4871 |
| 0.1 | 1 | 31–46 | 428 | 901 | 0.5770 |
| 0.1 | 2 | 46–62 | 510 | 810 | 0.4289 |
| 0.1 | 3 | 62–114 | 727 | 460 | 0.4782 |
| 0.1 | 4 | 114–166 | 566 | 862 | 0.5336 |
| 0.1 | 5 | 166–255 | 974 | 306 | 0.4873 |
| 0.1 | 6 | 255–357 | 598 | 456 | 0.5738 |
| 0.1 | 7 | 357–520 | 729 | 486 | 0.3597 |
| 0.1 | 8 | 520–637 | 524 | 1100 | 0.4078 |
| 0.1 | 9 | 637–809 | 940 | 506 | 0.4745 |
| 0.5 | 0 | 1–31 | 558 | 667 | 0.4881 |
| 0.5 | 1 | 31–46 | 428 | 901 | 0.5548 |
| 0.5 | 2 | 46–62 | 510 | 810 | 0.3895 |
| 0.5 | 3 | 62–114 | 727 | 460 | 0.4867 |
| 0.5 | 4 | 114–166 | 566 | 862 | 0.5016 |
| 0.5 | 5 | 166–255 | 974 | 306 | 0.5270 |
| 0.5 | 6 | 255–357 | 598 | 456 | 0.6269 |
| 0.5 | 7 | 357–520 | 729 | 486 | 0.3850 |
| 0.5 | 8 | 520–637 | 524 | 1100 | 0.4815 |
| 0.5 | 9 | 637–809 | 940 | 506 | 0.4608 |
| 1.0 | 0 | 1–31 | 558 | 667 | 0.4896 |
| 1.0 | 1 | 31–46 | 428 | 901 | 0.4866 |
| 1.0 | 2 | 46–62 | 510 | 810 | 0.3389 |
| 1.0 | 3 | 62–114 | 727 | 460 | 0.4215 |
| 1.0 | 4 | 114–166 | 566 | 862 | 0.4649 |
| 1.0 | 5 | 166–255 | 974 | 306 | 0.4682 |
| 1.0 | 6 | 255–357 | 598 | 456 | 0.6654 |
| 1.0 | 7 | 357–520 | 729 | 486 | 0.4062 |
| 1.0 | 8 | 520–637 | 524 | 1100 | 0.4965 |
| 1.0 | 9 | 637–809 | 940 | 506 | 0.4375 |
| 2.0 | 0 | 1–31 | 558 | 667 | 0.4650 |
| 2.0 | 1 | 31–46 | 428 | 901 | 0.2883 |
| 2.0 | 2 | 46–62 | 510 | 810 | 0.3022 |
| 2.0 | 3 | 62–114 | 727 | 460 | 0.1751 |
| 2.0 | 4 | 114–166 | 566 | 862 | 0.2737 |
| 2.0 | 5 | 166–255 | 974 | 306 | 0.3239 |
| 2.0 | 6 | 255–357 | 598 | 456 | 0.3330 |
| 2.0 | 7 | 357–520 | 729 | 486 | 0.4749 |
| 2.0 | 8 | 520–637 | 524 | 1100 | 0.5164 |
| 2.0 | 9 | 637–809 | 940 | 506 | 0.4494 |
| 10.0 | 0 | 1–31 | 558 | 667 | 0.4516 |
| 10.0 | 1 | 31–46 | 428 | 901 | 0.4933 |
| 10.0 | 2 | 46–62 | 510 | 810 | 0.4625 |
| 10.0 | 3 | 62–114 | 727 | 460 | 0.3125 |
| 10.0 | 4 | 114–166 | 566 | 862 | 0.2785 |
| 10.0 | 5 | 166–255 | 974 | 306 | 0.3009 |
| 10.0 | 6 | 255–357 | 598 | 456 | 0.4252 |
| 10.0 | 7 | 357–520 | 729 | 486 | 0.6573 |
| 10.0 | 8 | 520–637 | 524 | 1100 | 0.5901 |
| 10.0 | 9 | 637–809 | 940 | 506 | 0.5352 |

### R4 — Density directly (kNN, no clustering intermediary)

- **knn10**: θ(dist_wrong > dist_correct) = **0.5833** CI[0.5737, 0.5930]  (mean dist: correct 32.199, wrong 34.391)
- **knn50**: θ(dist_wrong > dist_correct) = **0.5553** CI[0.5453, 0.5652]  (mean dist: correct 34.942, wrong 36.894)

`corr(W, −kNN₁₀)` per τ:

| τ | Pearson r (mean±sd) |
|---|---|
| 0.1 | -0.0195 ± 0.0121 |
| 0.5 | -0.0180 ± 0.0123 |
| 1.0 | -0.0055 ± 0.0135 |
| 2.0 | +0.0752 ± 0.0154 |
| 10.0 | +0.4726 ± 0.0169 |

## §3A — Saturation of the standard coefficient

Analytic: `1 − 1/|F_k|` as a function of size.

| \|F_k\| | 2 | 5 | 10 | 30 | 100 | 1000 |
|---|---|---|---|---|---|---|
| coefficient | 0.5000 | 0.8000 | 0.9000 | 0.9667 | 0.9900 | 0.9990 |

Empirically, on these frames:

| seed | sizes min/med/max | clusters \|F\|<10 | items landing \|F\|≥10 | ≥100 | median coef |
|---|---|---|---|---|---|
| 0 | 1 / 32 / 809 | 0.230 | 0.9826 | 0.6300 | 0.9682 |
| 1 | 1 / 30 / 1312 | 0.310 | 0.9812 | 0.6263 | 0.9661 |
| 2 | 1 / 29 / 1455 | 0.285 | 0.9827 | 0.6296 | 0.9655 |

## §3B — Rescaled coefficients

Each is a different size→[0,1] map applied to the same mass. `θ within strata` repeats R3 for that variant: if a rescaling decouples from density, its within-stratum θ should move toward 0.5 less than the standard coefficient's does — or its unconditional θ should survive conditioning.

| τ | variant | θ | θ within size strata | corr with landing coef | std |
|---|---|---|---|---|---|
| 0.1 | *standard 1−1/\|F\|* | 0.4295 | 0.4625 | — | 3.91e-02 |
| 0.1 | W_log | 0.4292 | 0.4630 | 0.9990 | 1.91e-01 |
| 0.1 | W_rank | 0.4282 | 0.4564 | 0.9994 | 1.95e-01 |
| 0.1 | W_norm | 0.4291 | 0.4645 | 0.9972 | 3.27e-01 |
| 0.5 | *standard 1−1/\|F\|* | 0.4351 | 0.4848 | — | 3.90e-02 |
| 0.5 | W_log | 0.4330 | 0.4817 | 0.9902 | 1.81e-01 |
| 0.5 | W_rank | 0.4317 | 0.4762 | 0.9941 | 1.90e-01 |
| 0.5 | W_norm | 0.4321 | 0.4840 | 0.9742 | 2.85e-01 |
| 1.0 | *standard 1−1/\|F\|* | 0.4208 | 0.4544 | — | 3.82e-02 |
| 1.0 | W_log | 0.4291 | 0.4693 | 0.9668 | 1.54e-01 |
| 1.0 | W_rank | 0.4219 | 0.4595 | 0.9753 | 1.72e-01 |
| 1.0 | W_norm | 0.4319 | 0.4824 | 0.9363 | 2.13e-01 |
| 2.0 | *standard 1−1/\|F\|* | 0.3749 | 0.3951 | — | 3.49e-02 |
| 2.0 | W_log | 0.3927 | 0.4148 | 0.8660 | 9.27e-02 |
| 2.0 | W_rank | 0.3832 | 0.3987 | 0.8780 | 1.13e-01 |
| 2.0 | W_norm | 0.4204 | 0.4582 | 0.8427 | 1.08e-01 |
| 10.0 | *standard 1−1/\|F\|* | 0.5308 | 0.4848 | — | 1.10e-02 |
| 10.0 | W_log | 0.4182 | 0.3978 | -0.0687 | 9.66e-03 |
| 10.0 | W_rank | 0.4383 | 0.4062 | 0.0088 | 1.59e-02 |
| 10.0 | W_norm | 0.3780 | 0.3987 | 0.6566 | 7.99e-03 |

## §3D — Density-decoupled control (permuted cluster sizes)

Cluster→size correspondence is permuted, preserving the marginal distribution of coefficients but destroying the link between a cluster and its true size. If the pool gap is carried by *true* landing size, it must collapse to 0.5 here.

| τ | θ(W) | θ(W, permuted sizes) | deviation removed |
|---|---|---|---|
| 0.1 | 0.4295 | 0.4863 | 81% |
| 0.5 | 0.4351 | 0.4836 | 75% |
| 1.0 | 0.4208 | 0.4797 | 74% |
| 2.0 | 0.3749 | 0.4855 | 88% |
| 10.0 | 0.5308 | 0.5087 | 72% |

## R3 with confidence intervals — the stop condition

R3 decides path (c) vs path (a), so a point estimate is insufficient. Two conditioning granularities, each with a stratified item bootstrap.

### R3a — decile strata of landing-cluster size

| seed | τ | θ uncond | θ within strata | 95% CI | deviation removed | verdict |
|---|---|---|---|---|---|---|
| 0 | 0.1 | 0.4403 | 0.4786 | [0.4683, 0.4889] | 64% | **PERSISTS** |
| 0 | 0.5 | 0.4426 | 0.4878 | [0.4772, 0.4985] | 79% | **PERSISTS** |
| 0 | 1.0 | 0.4319 | 0.4647 | [0.4540, 0.4753] | 48% | **PERSISTS** |
| 0 | 2.0 | 0.3523 | 0.3648 | [0.3556, 0.3746] | 8% | **PERSISTS** |
| 1 | 0.1 | 0.4269 | 0.4832 | [0.4732, 0.4945] | 77% | **PERSISTS** |
| 1 | 0.5 | 0.4338 | 0.5023 | [0.4921, 0.5131] | 97% | vanishes |
| 1 | 1.0 | 0.4176 | 0.4643 | [0.4539, 0.4748] | 57% | **PERSISTS** |
| 1 | 2.0 | 0.4047 | 0.4178 | [0.4087, 0.4288] | 14% | **PERSISTS** |
| 2 | 0.1 | 0.4212 | 0.4256 | [0.4162, 0.4359] | 6% | **PERSISTS** |
| 2 | 0.5 | 0.4288 | 0.4644 | [0.4549, 0.4749] | 50% | **PERSISTS** |
| 2 | 1.0 | 0.4129 | 0.4342 | [0.4244, 0.4449] | 24% | **PERSISTS** |
| 2 | 2.0 | 0.3677 | 0.4027 | [0.3921, 0.4137] | 26% | **PERSISTS** |

**11 of 12 cells persist.**

### R3b — EXACT conditioning on landing cluster (decisive)

Decile strata are coarse — the top decile spans hundreds of members, so residual within-stratum size variation can itself produce a surviving gap. Conditioning on the exact landing cluster removes size variation entirely: every item in a cluster shares one |F_k|.

| seed | τ | θ uncond | θ within cluster | 95% CI | removed | coverage | verdict |
|---|---|---|---|---|---|---|---|
| 0 | 0.1 | 0.4403 | 0.4637 | [0.4486, 0.4781] | 39% | 72% | **PERSISTS** |
| 0 | 1.0 | 0.4319 | 0.4669 | [0.4528, 0.4837] | 51% | 72% | **PERSISTS** |
| 0 | 2.0 | 0.3523 | 0.4641 | [0.4507, 0.4810] | 76% | 72% | **PERSISTS** |
| 1 | 0.1 | 0.4269 | 0.4806 | [0.4632, 0.4970] | 73% | 74% | **PERSISTS** |
| 1 | 1.0 | 0.4176 | 0.4860 | [0.4704, 0.5000] | 83% | 74% | **PERSISTS** |
| 1 | 2.0 | 0.4047 | 0.4992 | [0.4822, 0.5104] | 99% | 74% | vanishes |
| 2 | 0.1 | 0.4212 | 0.4612 | [0.4443, 0.4774] | 51% | 73% | **PERSISTS** |
| 2 | 1.0 | 0.4129 | 0.4893 | [0.4714, 0.5022] | 88% | 73% | vanishes |
| 2 | 2.0 | 0.3677 | 0.5164 | [0.4982, 0.5302] | 88% | 73% | vanishes |

**6 of 9 cells persist** under exact conditioning, vs 11/12 under decile strata. Mean deviation removed rises from 46% to 72%.

---

# Verdict on §1, and what it means for the paper

## The mechanism is confirmed — but it is not the whole effect

**R1 confirms the premise decisively.** `corr(W, 1 − 1/|F_landing|)` is
0.9997 / 0.9987 / 0.9947 / 0.9592 at τ = 0.1 / 0.5 / 1 / 2 — above the doc's
0.95 threshold at every usable τ. At τ ≤ 1, W *is* the landing-cluster-size
lookup to three decimal places. The thesis in the paper's header is correct as
stated.

**R2 confirms it too.** Landing size alone gives θ = 0.4293 ± 0.0087; W gives
0.4295 at τ=0.1. Size alone reproduces the pool gap essentially exactly.

**§3A quantifies the saturation.** 98.2% of items land in clusters with
|F_k| ≥ 10 (coefficient ≥ 0.9) and 63% in |F_k| ≥ 100 (≥ 0.99). Median
coefficient ≈ 0.97. The channel is flat over almost all the mass — which is
also the correct reframing of the T1.1/A7 null: that experiment was testing a
channel with nearly no dynamic range.

**R4 confirms density directly, without clustering.** θ(kNN₁₀) = 0.5833
[0.5737, 0.5930]: wrong-pool items sit in genuinely sparser regions. This is
the strongest single piece of mechanism evidence, exactly as the doc predicted,
and it does not depend on KMeans at all.

## But R3 — the stop condition — does not clear

Under decile strata, **11 of 12 cells persist**. Under exact landing-cluster
conditioning, **5 of 9 persist**, with mean deviation removed rising from 46%
to 73%. Size conditioning removes most of the gap but, in most cells, not all
of it — the residual is small but its CI excludes 0.5.

Per §7's stop condition — *"if R3 shows the gap persists within size strata,
you're not writing (c)"* — **path (c) is not cleared as an exclusive claim.**

The honest reading is that this is neither clean (c) nor clean (a):

- Density/size is the **dominant** mechanism: it accounts for ~73% of the
  effect under exact conditioning, and reproduces the unconditional gap on its
  own (R2).
- A **small residual** survives exact size conditioning in most cells. Since
  within a cluster the landing coefficient is constant by construction, that
  residual must come from the non-landing mass — the tail of `m` spread over
  other clusters.

## Recommended reframing

The paper is still viable, and arguably more interesting, as a **quantified
decomposition** rather than a pure negative: *"credal width in representation
space is ~75% a landing-cluster-size lookup; the remainder is a weak
non-density residual."* That keeps §3A, R1, R2, R4 and the τ characterisation
as the core, and states the residual honestly rather than claiming density
explains everything.

Two caveats on the residual before building on it:
1. Exact-cluster conditioning covers ~73% of items (clusters need ≥10 per pool),
   so it is evaluated on the well-populated clusters only.
2. The residual is seed-dependent: at τ=2 it persists on seed 0 (0.4641) but
   vanishes on seeds 1 and 2 (0.4992, 0.5164). It is not a stable effect.

Given (2), the residual is better described as *"not fully explained by size,
and not stable enough to characterise"* than as a second mechanism.

## §2 and §4 — applied

§2 changes are reflected throughout: marginal two-sample framing, full τ sweep
with no headline τ, ties dropped, W treated as a statistic under
characterisation. §4 is editorial — the deferral claim, the inverted-uncertainty
pivot, the C-vs-B machinery, the recon arm and the A3/A1/foil-matrix plans are
all dropped; none required computation.
