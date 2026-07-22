# Paired contrastive width — compiled results

Independent re-derivation (`check_paired_width.py`), sharing no code with `run_tier01.py` / `screen.py`. All 6,554 question pairs; the geometric arm trains nothing, so no split is needed.

**Null:** P(W_wrong > W_correct) = 0.500. Below 0.5 means width is *higher on the correct answer* — the opposite of the theory's prediction.

**`break-pairing`** shuffles the wrong-arm rows against the correct-arm rows: it preserves both marginal W distributions but destroys within-question matching. **`marginal share`** is how much of the deviation from chance survives that shuffle — near 100% means the effect is a pool-level marginal shift, not a paired effect.

**`swap-labels`** randomly reassigns which member of each pair is 'correct'; it must land on 0.500 for the test to be calibrated.


## tau sweep (K=200, seed 0, one shared frame)

| tau | P(W_wrong>W_correct) | 95% CI | sig | break-pairing | marginal share | swap-labels | W std |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.4349 | [0.4227, 0.4472] | *** | 0.4423 | 89% | 0.4938 | 3.34e-02 |
| 0.5 | 0.4416 | [0.4294, 0.4537] | *** | 0.4471 | 91% | 0.4906 | 3.33e-02 |
| 1.0 | 0.4248 | [0.4127, 0.4369] | *** | 0.4333 | 89% | 0.4953 | 3.25e-02 |
| 2.0 | 0.3515 | [0.3399, 0.3633] | *** | 0.3543 | 98% | 0.5001 | 2.89e-02 |
| 10.0 | 0.4966 | [0.4844, 0.5088] | ns | 0.5052 | n/a | 0.5065 | 7.03e-03 |

## trim sweep, tau=1.0 (K=200, seed 0, one shared frame)

Clusters with |F_k| < min_size are dropped and mass renormalised over the rest.

| min_size | P(W_wrong>W_correct) | 95% CI | sig | break-pairing | marginal share | swap-labels | W std |
|---|---|---|---|---|---|---|---|
| 1 (200/200 clusters) | 0.4243 | [0.4122, 0.4364] | *** | 0.4333 | 88% | 0.4959 | 3.25e-02 |
| 2 (197/200 clusters) | 0.4244 | [0.4123, 0.4365] | *** | 0.4333 | 88% | 0.4961 | 2.89e-02 |
| 5 (178/200 clusters) | 0.4214 | [0.4094, 0.4336] | *** | 0.4309 | 88% | 0.4954 | 1.95e-02 |
| 10 (154/200 clusters) | 0.4318 | [0.4197, 0.4440] | *** | 0.4388 | 90% | 0.4971 | 1.29e-02 |
| 30 (106/200 clusters) | 0.4191 | [0.4071, 0.4313] | *** | 0.4228 | 95% | 0.5017 | 7.22e-03 |
| 100 (31/200 clusters) | 0.4466 | [0.4344, 0.4588] | *** | 0.4538 | 87% | 0.4950 | 2.02e-03 |

## trim sweep, tau=2.0 (K=200, seed 0, one shared frame)

Clusters with |F_k| < min_size are dropped and mass renormalised over the rest.

| min_size | P(W_wrong>W_correct) | 95% CI | sig | break-pairing | marginal share | swap-labels | W std |
|---|---|---|---|---|---|---|---|
| 1 (200/200 clusters) | 0.3523 | [0.3407, 0.3641] | *** | 0.3543 | 99% | 0.5004 | 2.89e-02 |
| 2 (197/200 clusters) | 0.3512 | [0.3396, 0.3630] | *** | 0.3541 | 98% | 0.5000 | 2.49e-02 |
| 5 (178/200 clusters) | 0.3534 | [0.3417, 0.3652] | *** | 0.3529 | 100% | 0.4947 | 1.46e-02 |
| 10 (154/200 clusters) | 0.3877 | [0.3758, 0.3997] | *** | 0.3941 | 94% | 0.4938 | 8.65e-03 |
| 30 (106/200 clusters) | 0.3831 | [0.3712, 0.3951] | *** | 0.3831 | 100% | 0.5003 | 4.71e-03 |
| 100 (31/200 clusters) | 0.4487 | [0.4365, 0.4609] | *** | 0.4512 | 95% | 0.4951 | 1.56e-03 |

## K sweep (tau=2.0, seeds 0/1/2)


**min_size = 1**

| K (seed) | P(W_wrong>W_correct) | 95% CI | sig | break-pairing | marginal share | swap-labels | W std |
|---|---|---|---|---|---|---|---|
| 50 (s0) | 0.5183 | [0.5061, 0.5305] | * | 0.5040 | 22% | 0.4932 | 1.23e-02 |
| 50 (s1) | 0.3697 | [0.3580, 0.3816] | *** | 0.3798 | 92% | 0.5048 | 6.52e-03 |
| 50 (s2) | 0.4244 | [0.4123, 0.4365] | *** | 0.4307 | 92% | 0.4959 | 1.05e-02 |
| 100 (s0) | 0.4339 | [0.4218, 0.4460] | *** | 0.4327 | 102% | 0.4949 | 2.00e-02 |
| 100 (s1) | 0.3694 | [0.3577, 0.3813] | *** | 0.3697 | 100% | 0.5050 | 2.18e-02 |
| 100 (s2) | 0.3760 | [0.3642, 0.3879] | *** | 0.3705 | 104% | 0.4998 | 1.73e-02 |
| 200 (s0) | 0.3520 | [0.3403, 0.3637] | *** | 0.3543 | 98% | 0.4997 | 2.89e-02 |
| 200 (s1) | 0.4096 | [0.3976, 0.4217] | *** | 0.4028 | 108% | 0.5035 | 3.82e-02 |
| 200 (s2) | 0.3689 | [0.3572, 0.3808] | *** | 0.3642 | 104% | 0.4998 | 3.75e-02 |
| 400 (s0) | 0.3630 | [0.3513, 0.3749] | *** | 0.3677 | 97% | 0.5005 | 7.20e-02 |
| 400 (s1) | 0.3937 | [0.3817, 0.4057] | *** | 0.4004 | 94% | 0.5043 | 6.15e-02 |
| 400 (s2) | 0.3633 | [0.3516, 0.3752] | *** | 0.3674 | 97% | 0.4959 | 5.65e-02 |

**min_size = 30**

| K (seed) | P(W_wrong>W_correct) | 95% CI | sig | break-pairing | marginal share | swap-labels | W std |
|---|---|---|---|---|---|---|---|
| 50 (s0) | 0.4756 | [0.4634, 0.4879] | ** | 0.4716 | 116% | 0.4996 | 2.50e-03 |
| 50 (s1) | 0.3798 | [0.3680, 0.3918] | *** | 0.3839 | 97% | 0.4991 | 2.70e-03 |
| 50 (s2) | 0.4392 | [0.4271, 0.4514] | *** | 0.4445 | 91% | 0.5019 | 2.38e-03 |
| 100 (s0) | 0.4196 | [0.4075, 0.4317] | *** | 0.4231 | 96% | 0.4947 | 3.51e-03 |
| 100 (s1) | 0.4318 | [0.4197, 0.4440] | *** | 0.4315 | 100% | 0.5022 | 3.12e-03 |
| 100 (s2) | 0.3554 | [0.3437, 0.3672] | *** | 0.3663 | 92% | 0.4957 | 3.34e-03 |
| 200 (s0) | 0.3831 | [0.3712, 0.3951] | *** | 0.3831 | 100% | 0.5003 | 4.71e-03 |
| 200 (s1) | 0.3973 | [0.3854, 0.4094] | *** | 0.3982 | 99% | 0.5036 | 4.69e-03 |
| 200 (s2) | 0.3815 | [0.3697, 0.3935] | *** | 0.3839 | 98% | 0.5014 | 4.31e-03 |
| 400 (s0) | 0.3798 | [0.3680, 0.3918] | *** | 0.3776 | 102% | 0.4961 | 4.86e-03 |
| 400 (s1) | 0.4027 | [0.3907, 0.4148] | *** | 0.3998 | 103% | 0.5028 | 5.53e-03 |
| 400 (s2) | 0.4142 | [0.4021, 0.4263] | *** | 0.4146 | 100% | 0.5031 | 5.36e-03 |

**seed stability** (does the sign hold?)

| K | min_size | mean P | sd across seeds | all below chance |
|---|---|---|---|---|
| 50 | 1 | 0.4375 | 0.0613 | NO |
| 50 | 30 | 0.4316 | 0.0395 | yes |
| 100 | 1 | 0.3931 | 0.0290 | yes |
| 100 | 30 | 0.4023 | 0.0335 | yes |
| 200 | 1 | 0.3769 | 0.0242 | yes |
| 200 | 30 | 0.3873 | 0.0071 | yes |
| 400 | 1 | 0.3733 | 0.0144 | yes |
| 400 | 30 | 0.3989 | 0.0143 | yes |

---

# What the sweeps establish

**1. The effect is real and robust — for K >= 100.** Across 9 (K, seed) cells at
K in {100, 200, 400}, every cell lands below chance with p < 1e-26, seed sd
0.014-0.034. It survives tau in [0.1, 2.0] and survives trimming that removes
94 of 200 clusters.

**2. It is inverted relative to the theory.** Width is consistently *higher on
the correct answer*. The DS prediction is the opposite.

**3. It is a marginal effect, not a paired one.** The `break-pairing` control
retains 88-108% of the deviation from chance in essentially every cell. The
within-question matching — the whole premise of the T1.3 design — contributes
almost nothing beyond the difference in the two pools' marginal W
distributions.

**4. It is not driven by tiny clusters.** At min_size=100 only 31 of 200
clusters survive and W's spread collapses from 2.9e-2 to 1.6e-3, yet the
effect persists (0.4487, p=1.6e-16). So it is not an artifact of the handful of
singleton/doubleton clusters where `1 - 1/|F_k|` has real dynamic range.

**5. K=50 is the one unstable regime.** Seed 0 lands *above* chance (0.5183)
while seeds 1 and 2 land below (0.3697, 0.4244) — seed sd 0.061, sign not
stable. Trimming stabilises it (all three below chance). K=50 gives ~262
points/cluster; the frame is likely too coarse to resolve the structure.

**6. tau=10 kills it, as it should.** Mass goes uniform (mean max_k m_k =
0.015 ~ 1/K), W collapses to near-constant (std 7e-3), and the effect goes to
0.4966, ns. That the signal disappears exactly when W stops varying is a
consistency check: this is a genuine W-mediated effect, not a labelling
artifact.

**Calibration.** The `swap-labels` control sits in [0.4906, 0.5065] across all
34 configurations, so the sign test is unbiased. Ties are dropped per the
standard sign test.

# Consequence for T1.3

The T1.3 read in Priority Experiments.md — "above-chance discrimination in the
matched-confidence stratum is the cleanest possible evidence for
non-redundancy" — does not apply as written. The discrimination is
*below* chance, and finding (3) shows the matched-confidence stratification is
not what produces it. Any claim from this experiment has to be stated as a
marginal distributional difference in the inverted direction, not as a paired
matched-confidence result.
