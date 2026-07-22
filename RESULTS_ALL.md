# RSUQ — consolidated results

Every quantitative result from this session, with the provenance and caveats attached to each. Sections are ordered by what they can establish, not by when they were run.

**Reading guide.** Two different tasks appear throughout and they are not interchangeable:

- **Correctness ranking** — separate a supplied correct answer from a supplied wrong one. Statistic: marginal Mann-Whitney `theta = P(metric_wrong > metric_correct)`, null 0.5.
- **Dispersion validation** — predict *human annotator disagreement*. Statistic: Spearman `rho(metric, annotator_entropy)`. This is the only task with a target the model cannot see, so it is the only one immune to the density confound.


---

## 1. Data and provenance

### 1.1 The original local cache

`outputs/llama3_8b/halueval_qa/hidden_states.pt` — Llama-3.1-8B-Instruct on HaluEval-QA, 6,554 paired items, d=4096.

| field | content |
|---|---|
| `h_correct / h_wrong` | (6554, 4096) fp32 — **first answer token only** (`token_mode='first'`), not a span mean |
| `lp_correct / lp_wrong` | generation logprobs; the only other signal-bearing field |
| `questions / correct_ans / wrong_ans` | full raw text, all 6,554 questions unique — the cell is re-extractable |
| `y_expert_correct / y_expert_wrong` | **all 1** — zero information (confirms the memo trap at `run_repspace_deferral.py:192`) |
| `human_accs` | **all 1.0** — zero information |
| `categories` | all `HaluEval-QA` — no stratification possible |
| `n_probe_layers=8, n_total_layers=32` | 8 layers probed at extraction, one vector kept, **no layer index recorded** |

89 rows have `h_correct` byte-identical to `h_wrong` (shared first token) — they contribute nothing to any paired comparison and are the source of the ties in the sign tests.

**Model-produced error signal:** the model assigns higher logprob to the hallucination on **33.3%** of items (2,184/6,554, 1 exact tie). This is a genuine model-generated label, unlike `y_expert_*`. Caveat: `lp_correct > -0.01` for 1,274 items (19%) vs 12 on the wrong side, so the correct-side logprobs are heavily ceiling-saturated.

### 1.2 Modal re-extraction (24 cells)

3 models x 8 datasets, bf16, 8 probe layers, spans + top-50 logits + attention. **$2.23, 26.9 GB, 0% NaN.**

| | A1-capable (has annotator distribution) | paired only |
|---|---|---|
| datasets | chaosnli (3000), chaosnli_alpha (1532), pavlick_nli (496) | halueval_qa (3000), medqa (3000), ambigqa_kge2 (1408), pubmedqa (1000), truthfulqa (817) |

Sources built from the OVA_ARR adapter registry, not re-derived, so distractor choice and label mapping match that project's decisions.

**Not available, and why:**

- *Semantic entropy* — needs multiple sampled generations per item; `extract_hf.py` defers sampling and states it cannot be retrofitted from stored states.
- *EigenScore / INSIDE* — want covariance across sampled generations' embeddings; per-token states within a span are a different object.
- *`ambigqa_kge2` as a disagreement cell* — its meta carries `n_answers`, a COUNT of interpretations, not a distribution over a fixed label set. Nothing to take an entropy of.
- *`multinli_disagreement`* — adapter points at `metaeval/nli-disagreement-tasks`, which no longer exists on the Hub.

### 1.3 What is persisted vs what must be re-derived (mass vectors, trained heads)

Relevant to any redundancy / identity check that needs the full mass, not just the scalar width.

| object | saved to disk? | where / how to get it |
|---|---|---|
| scalar W and its summaries | **yes** | `results_tier01.json` — scalar dicts per (arm, K, seed): `partial_rho_given_conf`, AURC, STC, mass-diff means. No per-item arrays. |
| per-item mass matrices `m` (N x K), all arms | **no** | live only in-memory in `run_tier01.py`'s `arms` dict (`arms[(arm,seed)]={"m":..,"frame":..}`, lines 210-214); discarded at process exit |
| trained mass-head weights | **no** | no `torch.save`/`np.save`/`state_dict`/pickle in any runner |
| `results_EA_frame.pt` | yes, but unrelated | a decoder `kappa` tensor over the 50257 vocab, **not** the mass head |

**`m` is exactly re-derivable** — every stage is seeded and deterministic, so re-running the same (K, seed, tau) reconstructs all three arms' `m` bit-for-bit: `build_repspace_frame` = `KMeans(K, random_state=seed, n_init=5)` (`run_repspace_deferral.py:135`); `mass_geometric` = deterministic softmin; `train_mass_head` = `MLPRegressor/MLPClassifier(random_state=seed)` on `H_all[tr]` (lines 158-171), with the split itself seeded via `single_split_indices(n, seed)`.

**Consequence.** Cross-arm `m` comparison, testing whether the trained head is an identity re-encoding of the geometric mass, or per-focal-set redundancy all need a **short re-run to materialise `m`** (frame + mass + two head fits, a couple minutes per (K,seed) on the local cache) — not a file load. T0.3 (§3) already does a *scalar* version of the identity check (mean TV, `corr(W_geo,W_recon)`, argmax agreement) but likewise recomputes `m` transiently and keeps only scalars.


---

## 2. Defects found, and what each would have done

Recorded because several would have silently produced publishable-looking numbers.

| # | defect | consequence if unfixed |
|---|---|---|
| 1 | `FixedFrame.members` never existed (`rsnn_compat.py:103`, `test_core.py:99`) | 2 tests failed on `AttributeError`; the RS-NN pignistic equivalence claim had **never** been verified |
| 2 | `mass_geometric` allocated an (N,K,d) broadcast | ~86 GB at N=13k/K=200/d=4096 — OOM-killed; the function **could not run** on any real cache |
| 3 | `screen.verdict_from_ci` only tests `lo > 0` | a CI entirely BELOW zero prints as `NULL (CI includes 0)` — conflates 'no effect' with 'actively hurts' |
| 4 | Sign test counted ties in the denominator | null expectation pulled to (1-tie_rate)/2, making every result look mildly below chance for free |
| 5 | `analyse.py` bootstrap re-seeded inside the comprehension | all 500 replicates identical -> **every CI zero-width**, printed as if real |
| 6 | A1 verdict averaged over tau | `size_only` is EXACTLY tau-invariant (argmax is tau-free), so this compared a tau-averaged W to a tau-constant baseline |
| 7 | `o.attentions` indexed with `keep` | hidden_states has L+1 entries, attentions has L -> IndexError; layer 0 has no attention row |
| 8 | Empty answer span for unpaired cells | `slice(p-1,p-1)` is empty; safetensors stores zero-length arrays **silently** (72-byte tensors) — A1 would have had no data |
| 9 | Qwen2.5 in fp16 | NaN in final layer for 5-100% of items, **exactly the layer A1 uses**; max finite value 148 vs fp16's 65504 ceiling, so intermediate activations overflowed, not the stored states |
| 10 | `ambigqa_kge2` marked `kind='disagreement'` | extraction aborted 3 cells on a correct guard — the metadata was wrong, not the guard |
| 11 | ChaosNLI licence recorded as CC-BY-SA-4.0 | its README says **Creative Commons NON-COMMERCIAL 4.0**; the NC restriction must travel with the cell |
| 12 | Span starts at `p-1`, which is answer-independent | for single-token answers the whole span is that one position, so `h_correct` is BIT-IDENTICAL to `h_wrong` — medqa and pubmedqa are degenerate by construction (see 7.3.1) |

---

## 3. Tier 0 / Tier 1 (HaluEval, local cache)

Cell: llama3_8b / halueval_qa, 6554 pairs. K=200, seeds=[0, 1, 2], B=2000.

### T0.2 — focal-set size distribution

| K | pts/cluster | singletons | size min/med/max | width_coef range |
|---|---|---|---|---|
| 50 | 262 | 0.0 | 2 / 159 / 1879 | [0.5000, 0.9995] |
| 100 | 131 | 1.0 | 2 / 61 / 1650 | [0.5000, 0.9994] |
| 200 | 66 | 4.3 | 1 / 32 / 809 | [0.0000, 0.9988] |
| 400 | 33 (underpowered) | 29.7 | 1 / 12 / 1245 | [0.0000, 0.9992] |

Sizes vary over three orders of magnitude, so the cardinality channel is not degenerate. But `1 - 1/|F_k|` saturates: the median cluster (32 members) already maps to 0.969.

### T0.1 — rho(W, err | conf) per arm (test split)

| arm | rho | per-seed | AURC gap |
|---|---|---|---|
| geometric | -0.0588 +/- 0.0272 | -0.0518, -0.0952, -0.0296 | -0.0026 |
| trained_unsupervised | +0.0623 +/- 0.0044 | +0.0615, +0.0681, +0.0573 | -0.0238 |
| trained_supervised | -0.0740 +/- 0.0160 | -0.0568, -0.0698, -0.0953 | -0.0018 |

**|rho| ~ 0.07 is small, not large.** The doc's rule was 'moderate -> C stands; large -> B in disguise'. Neither branch applies: the supervised arm is not a probe in disguise, supervision simply bought nothing (rho = -0.074, gap = -0.0018). The sign also flips across arms (geometric -0.059, supervised -0.074, unsupervised +0.062), which on its own disqualifies it as a stable signal.

### T0.3 — geometric vs recon, and why the recon arm is unusable

- **mean TV(m_geo, m_recon)**: 0.7515 +/- 0.0042
- **corr(W_geo, W_recon)**: -0.0186 +/- 0.0207
- **argmax cluster agreement**: 0.0751 +/- 0.0209

The arms differ — but because the recon head is broken, not because it learned something distinct. Diagnostic (MLPRegressor, K=200, seed 0): converged at `n_iter_=16`, training `loss_=0.00103`, but **R^2 = -0.0390 against its own geometric target** vs -0.0003 for predicting the train mean. It is a near-constant predictor that is worse than the mean; the small loss is a scale artifact of 200-component mass vectors. Its T1.1 gap of -0.0238 is the only arm that actively HURTS.

### T1.1 — A7: cardinality vs cardinality-blind

| arm | functional | gap (mean +/- sd) |
|---|---|---|
| geometric | credal_width (CARDINALITY) | -0.0026 +/- 0.0018 |
| geometric | mass_entropy (blind) | -0.0038 +/- 0.0043 |
| geometric | one_minus_max (blind) | -0.0173 +/- 0.0131 |
| geometric | gini (blind) | -0.0136 +/- 0.0098 |
| trained_unsupervised | credal_width (CARDINALITY) | -0.0238 +/- 0.0020 |
| trained_unsupervised | mass_entropy (blind) | -0.0189 +/- 0.0010 |
| trained_unsupervised | one_minus_max (blind) | -0.0208 +/- 0.0046 |
| trained_unsupervised | gini (blind) | -0.0235 +/- 0.0017 |
| trained_supervised | credal_width (CARDINALITY) | -0.0018 +/- 0.0009 |
| trained_supervised | mass_entropy (blind) | -0.1859 +/- 0.0030 |
| trained_supervised | one_minus_max (blind) | -0.1886 +/- 0.0024 |
| trained_supervised | gini (blind) | -0.1901 +/- 0.0026 |

`credal_width` never helps on any arm. It is merely *less bad* than the blind functionals on the supervised arm (-0.002 vs ~-0.19). Correctly reframed: this tested a channel with almost no dynamic range.

### T1.3 — same-conf stratum (superseded)

Reported for completeness; superseded by the marginal analysis in section 4, which showed the pairing is inert.


---

## 4. Paired contrastive width (independent re-derivation)

`check_paired_width.py` shares no code with `screen.py` or the tier scripts. All 6,554 pairs (the geometric arm trains nothing, so no split is needed).

### tau sweep (K=200, seed 0)

| tau | P(W_wrong>W_correct) | 95% CI | break-pairing | marginal share | swap-labels |
|---|---|---|---|---|---|
| 0.1 | 0.4349 | [0.4227, 0.4472] | 0.4423 | 89% | 0.4938 |
| 0.5 | 0.4416 | [0.4294, 0.4537] | 0.4471 | 91% | 0.4906 |
| 1.0 | 0.4248 | [0.4127, 0.4369] | 0.4333 | 89% | 0.4953 |
| 2.0 | 0.3515 | [0.3399, 0.3633] | 0.3543 | 98% | 0.5001 |
| 10.0 | 0.4966 | [0.4844, 0.5088] | 0.5052 | n/a | 0.5065 |

### seed stability (K sweep, tau=2)

| K | min_size | mean P | sd across seeds | all below chance |
|---|---|---|---|---|
| 50 | 1 | 0.4375 | 0.0613 | **NO** |
| 50 | 30 | 0.4316 | 0.0395 | yes |
| 100 | 1 | 0.3931 | 0.0290 | yes |
| 100 | 30 | 0.4023 | 0.0335 | yes |
| 200 | 1 | 0.3769 | 0.0242 | yes |
| 200 | 30 | 0.3873 | 0.0071 | yes |
| 400 | 1 | 0.3733 | 0.0144 | yes |
| 400 | 30 | 0.3989 | 0.0143 | yes |

**Findings.** The effect is real and robust for K>=100 (9 cells, all p<1e-26). It is **inverted**: width is higher on the *correct* answer. The `break-pairing` control retains 88-108% of the deviation, so it is a **marginal** difference between pools, not a paired effect — which invalidates T1.3's matched-confidence framing. Trimming clusters with |F_k|<100 (41-53% of mass, W spread down 18x) does not remove it, so it is not driven by tiny clusters. K=50 is the one unstable regime (seed 0 *above* chance at 0.5183, seeds 1-2 below). `swap-labels` stayed in [0.4906, 0.5065] across all 34 configurations, so the test is calibrated.


---

## 5. Density & saturation (Density_paper.md §1-§4)

### R1 — is W a landing-cluster-size lookup?

| tau | Pearson r (mean +/- sd) | mean max_k m_k | >= 0.95? |
|---|---|---|---|
| 0.1 | 0.9997 +/- 0.0001 | 0.9745 | **yes** |
| 0.5 | 0.9987 +/- 0.0002 | 0.7780 | **yes** |
| 1.0 | 0.9947 +/- 0.0008 | 0.5420 | **yes** |
| 2.0 | 0.9592 +/- 0.0032 | 0.2568 | **yes** |
| 10.0 | 0.3532 +/- 0.0294 | 0.0159 | no |

### R2 / R3 — does size explain the gap, and does it survive conditioning?

| tau | theta(size alone) | theta(W) | theta within size deciles |
|---|---|---|---|
| 0.1 | 0.4293 | 0.4295 | 0.4625 |
| 0.5 | 0.4293 | 0.4351 | 0.4848 |
| 1.0 | 0.4293 | 0.4208 | 0.4544 |
| 2.0 | 0.4293 | 0.3749 | 0.3951 |
| 10.0 | 0.4293 | 0.5308 | 0.4848 |

**R3 with CIs — the stop condition.** Under decile strata **11/12** cells persist; under EXACT landing-cluster conditioning **6/9** persist, with mean deviation removed rising from 46% to 72%. Exact conditioning covers ~73% of items (clusters need >=10 per pool). Per Density_paper §7 this means **path (c) is not cleared as an exclusive claim.**

### R4 — density directly (no clustering)

- **knn10**: theta = **0.5833** [0.5737, 0.5930]
- **knn50**: theta = **0.5553** [0.5453, 0.5652]

### §3A — saturation

| \|F_k\| | 2 | 5 | 10 | 30 | 100 | 1000 |
|---|---|---|---|---|---|---|
| coefficient | 0.5000 | 0.8000 | 0.9000 | 0.9667 | 0.9900 | 0.9990 |

Empirically: **98.3%** of items land in clusters with |F_k| >= 10 and **63.0%** in |F_k| >= 100. The channel is flat over almost all the mass — which is also the correct reframing of the T1.1/A7 null.

### R5 — stratify by landing cardinality (does the small-|F| precondition decouple W from size?)

`stratify_by_cardinality.py`, llama3_8b / halueval_qa, 2N=13,108 answer-rows (correct arm then wrong arm on the stacked frame). Cheapest possible test of a specific lever: if W only tracks size because most items land in *saturated* (large) focal sets, then restricting to items that ALREADY land in **small** focal sets (|F_landing| < 10) should let W decouple. Two strata; per-stratum `r(W, size_only)`, and `rho(W, err | conf)` with conf = generation logprob, err = per-answer correctness. Averaged over seeds 0/1/2. **No new frame — the existing KMeans fit.**

Caveat up front: the local cache has **no annotator-disagreement target**, so `target = err` here is the *correctness* label, and the correctness task on HaluEval is itself answer-length-confounded (§7.3.1). But the decisive branch — `r(W, size_only)` per stratum — is **target-free**, so it answers the question regardless.

| K | tau | stratum | n | r(W, size_only) | rho(size, err) | rho(W, err \| conf) |
|---|---|---|---|---|---|---|
| 200 | 1.0 | small \|F\| | 234 | **+0.998** | +0.203 | +0.180 |
| 200 | 1.0 | large \|F\| | 12874 | +0.969 | -0.123 | -0.122 |
| 200 | 2.0 | small \|F\| | 234 | **+0.982** | +0.203 | +0.183 |
| 200 | 2.0 | large \|F\| | 12874 | +0.748 | -0.123 | -0.167 |
| 400 | 1.0 | small \|F\| | 693 | **+0.998** | +0.107 | +0.109 |
| 400 | 1.0 | large \|F\| | 12415 | +0.963 | -0.101 | -0.155 |
| 400 | 2.0 | small \|F\| | 693 | **+0.989** | +0.107 | +0.119 |
| 400 | 2.0 | large \|F\| | 12415 | +0.696 | -0.101 | -0.240 |

**Result: the small-|F| precondition does NOT decouple W from size — it does the opposite.** In the small-|F| stratum `r(W, size_only)` stays **0.98–1.00 across every tau**, and is *higher* than in the large-|F| stratum at every setting (large falls to 0.70–0.75 by tau=2 as mass spreads; small does not). Controlling for confidence barely moves W's signal (`rho(W,err|conf)` ≈ `rho(size,err)` in both strata), so W's relation to err is not a confidence artifact — it is size. Robust across K=200 (small stratum n~234) and K=400 (n~693), so not a small-n fluke.

Per the pre-registered decision rule this is the **first branch**: `r_W_size` stays ~0.99 even in small-|F|, so saturation is not the whole story — something structural pins W to landing size. **Mechanism:** stratifying by *landing* size does not spread mass across differently-sized clusters; the mass stays peaked on the small landing cluster, and `size_only = 1 - 1/|F_landing|` is exactly that peak's coefficient, so W ≈ size_only by the same peaked-mass algebra as R1 — the stratum just changes *which* coefficient, not the pinning. **NO-GO on building the decoder-frame version on the strength of this test.** The one thing it cannot falsify: a decoder frame (top-k token focal sets) manufactures genuinely *spread* mass over sets of different sizes, which is exactly the structure this KMeans-landing test holds fixed — so this is "the KMeans frame gives no encouragement," not "the decoder frame is doomed." Results dumped to `results_stratify_cardinality.json`.

### R6 — decoder-candidate mass concentration (precondition #2 for a decoder frame)

`check_decoder_mass_concentration.py` (Modal; reads `topk_logprobs` the bf16 extraction already stored — top-50 log-softmax at the first answer-span position, i.e. the model's next-token distribution at the branch point). R5 says the *KMeans landing* mass is one-hot; this asks the prerequisite question for the alternative: is the *decoder-candidate* mass spread? Softmax the top-k slice as m, report median max-mass. Pre-registered rule: median max-mass > 0.9 at k=5 or k=10 -> peaks like KMeans, no-go; meaningfully below -> genuine spread, worth building. All 24 cells (3 models x 8 datasets):

| verdict | count | representative cells (median max-mass @ k=5 / k=10) |
|---|---|---|
| SPREAD (worth building) | **22 / 24** | llama/chaosnli 0.375/0.308 · llama/chaosnli_alpha 0.273/0.184 · qwen/chaosnli 0.793/0.787 · mistral/halueval 0.887/0.860 |
| PEAKED (no-go) | 2 / 24 | mistral/chaosnli_alpha 0.945/0.933 · mistral/pavlick_nli 0.923/0.905 |

**Result: precondition #2 holds on 22 of 24 cells** — the decoder-candidate distribution is genuinely input-spread, unlike the KMeans landing mass. All three llama cells and every qwen cell are well below 0.9 (llama especially: max-mass 0.18–0.55 at k≥5). Only two mistral cells peak. Read together with R5 this is the **coherent GO**: the mass concentration that pins W to size lives in the *frame construction* (KMeans landing), not in the model's predictive uncertainty — so a top-k decoder frame is the lever that could give the cardinality channel real range. Per-cell numbers in `results_decoder_mass.json`.

### R7 — is tau just uninformative smoothing? (why raising tau is not the fix)

`check_tau_is_uninformative_smoothing.py`, same HaluEval frame. If raising tau reveals input-specific structure, it should *reorder* which items are peaked; if it is pure monotone smoothing it shifts every item's peakedness together and preserves the ranking. Spearman of per-item max-mass between adjacent taus (K=200, seeds 0/1/2):

| tau pair | rho(max_mass) | median max-mass moves |
|---|---|---|
| 0.1 -> 0.5 | 0.977 | 1.000 -> 0.836 |
| 0.5 -> 1.0 | 0.975 | 0.836 -> 0.447 |
| 1.0 -> 2.0 | 0.974 | 0.447 -> 0.134 |
| 2.0 -> 10.0 | 0.977 | 0.134 -> 0.012 |

**Result: tau is (almost) pure monotone smoothing.** The max-mass *level* collapses two orders of magnitude (1.000 -> 0.012) while the item *ranking* is preserved at rho ≈ 0.975 throughout — raising tau spreads every item's mass by nearly the same amount and reorders essentially nothing (~2.5% rank churn per step, not concentrated anywhere). So the low-tau -> high-tau move that decorrelates W from `size_only` in R1 does it by smoothing everyone equally, not by surfacing input-specific structure. Raising tau cannot be the fix. `results_tau_smoothing.json`.

### R8 — rescale the coefficient instead of the mass (WP-B lever)

`check_rescaled_coefficient.py`, same HaluEval frame. Different lever from tau: leave the mass alone, replace the cardinality coefficient `1 - 1/|F_k|` with `log`, `rank`, or `norm` ((|F_k|-1)/(max-1)) rescalings to restore dynamic range on the coefficient axis. Rerun R1's `r(W, size_only)` (over all rows) and R5's small-stratum `rho(W, err | conf)`. Seeds 0/1/2, K=200:

| tau | mode | r(W, size_only) | small \|F\|: rho_W\|conf | large \|F\|: rho_W\|conf |
|---|---|---|---|---|
| 1.0 | orig | +0.995 | +0.180 | -0.122 |
| 1.0 | log | +0.628 | +0.189 | -0.121 |
| 1.0 | rank | +0.701 | +0.186 | -0.142 |
| 1.0 | norm | +0.353 | +0.020 | -0.081 |
| 2.0 | orig | +0.959 | +0.183 | -0.167 |
| 2.0 | rank | +0.759 | +0.164 | -0.202 |
| 2.0 | norm | +0.377 | +0.019 | -0.127 |

**Result: rescaling breaks the size *correlation* but adds no *signal*.** `r(W, size_only)` drops from ~0.9997 to 0.31–0.76 (norm decorrelates most), so the algebraic pinning is genuinely severed on the coefficient axis. But the target correlation is unchanged — `rho_W|conf` stays ~0.18 for log/rank and *collapses* to +0.02 for norm. Because every rescaling is a **monotone function of the same |F_k|**, it relabels the identical landing-cluster ordering; the rank-based signal against the target is therefore the same information the density null already carries. Rescaling the coefficient is a cosmetic fix: it decorrelates W from one particular size functional without creating new predictive content. **NO-GO**, and it isolates the point — only a frame whose focal sets are *input-dependent* (R6's decoder candidates) can add information, not any reweighting of KMeans-cluster sizes. `results_rescaled_coef.json`.

**Across R5–R8 (the four cheap levers):** three fail for one shared reason — tau (R7), coefficient rescaling (R8) and small-|F| stratification (R5) all operate on monotone functions of the *same* KMeans landing-size/peaked-mass structure, so none adds information. The single lever with genuine input-dependent spread is the decoder frame, whose precondition R6 confirms holds on 22/24 cells. Build direction: decoder-candidate focal sets, not any re-parameterisation of the KMeans frame.


---

## 6. A1 — dispersion validation (9 cells, bf16)

Pooled CI: one item-resample index applied to **every** seed's frame, gains averaged inside the replicate. A positive verdict requires the pooled CI to exclude 0 **and** all seeds individually positive.

Rows are suppressed as UNINFORMATIVE where `max-mass > 0.90` or `r(W, size_only) > 0.98` — there W == size_only algebraically and the comparison carries no information regardless of significance.

```
##### llama3_8b / chaosnli
  5.00     0.1836     0.9546   -0.1827    -0.1849  -0.0022 [-0.0162,+0.0121]  0.0087  tie -> W is a size readout (CI spans 0)
 10.00     0.0745     0.8247   -0.1812    -0.1849  -0.0038 [-0.0194,+0.0120]  0.0151  tie -> W is a size readout (CI spans 0)
 25.00     0.0318     0.5025   -0.1714    -0.1849  -0.0135 [-0.0336,+0.0060]  0.0260  tie -> W is a size readout (CI spans 0)
##### llama3_8b / chaosnli_alpha
  5.00     0.1260     0.9190   +0.0019    +0.0137  +0.0009 [-0.0187,+0.0198]  0.0146  tie -> W is a size readout (CI spans 0)
 10.00     0.0306     0.7499   -0.0188    +0.0137  +0.0029 [-0.0249,+0.0383]  0.0267  tie -> W is a size readout (CI spans 0)
 25.00     0.0109     0.7271   -0.0255    +0.0137  +0.0074 [-0.0279,+0.0462]  0.0206  tie -> W is a size readout (CI spans 0)
##### llama3_8b / pavlick_nli
  5.00     0.1402     0.8650   -0.0062    +0.0024  -0.0127 [-0.0441,+0.0391]  0.0183  tie -> W is a size readout (CI spans 0)
 10.00     0.0494     0.5599   +0.0063    +0.0024  -0.0186 [-0.0522,+0.0444]  0.0147  tie -> W is a size readout (CI spans 0)
 25.00     0.0201     0.4209   -0.0082    +0.0024  -0.0167 [-0.0503,+0.0501]  0.0082  tie -> W is a size readout (CI spans 0)
##### mistral_7b / chaosnli
  5.00     0.3943     0.9901   -0.2560    -0.2485  +0.0074 [-0.0035,+0.0182]  0.0062  UNINFORMATIVE (W == size_only algebraically)
 10.00     0.1589     0.9582   -0.2330    -0.2485  -0.0155 [-0.0312,+0.0003]  0.0076  tie -> W is a size readout (CI spans 0)
 25.00     0.0544     0.7846   -0.2043    -0.2485  -0.0442 [-0.0634,-0.0253]  0.0222  W WORSE than density null (pooled CI<0, all seeds agree)
##### mistral_7b / chaosnli_alpha
  5.00     0.8961     0.9961   +0.0111    +0.0055  +0.0078 [-0.0067,+0.0140]  0.0035  UNINFORMATIVE (W == size_only algebraically)
 10.00     0.3174     0.9725   +0.0206    +0.0055  +0.0184 [-0.0088,+0.0317]  0.0097  tie -> W is a size readout (CI spans 0)
 25.00     0.0404     0.8214   +0.0126    +0.0055  +0.0087 [-0.0191,+0.0307]  0.0063  tie -> W is a size readout (CI spans 0)
##### mistral_7b / pavlick_nli
  5.00     0.7195     0.9880   -0.1997    -0.1622  +0.0375 [+0.0109,+0.0660]  0.0239  UNINFORMATIVE (W == size_only algebraically)
 10.00     0.2096     0.9435   -0.2372    -0.1622  +0.0750 [+0.0268,+0.1260]  0.0322  W BEATS density null (pooled CI>0, all seeds agree)
 25.00     0.0422     0.5909   -0.2080    -0.1622  +0.0458 [-0.0279,+0.1182]  0.0346  tie -> W is a size readout (CI spans 0)
##### qwen2_5_7b / chaosnli
  5.00     0.4494     0.9832   -0.2527    -0.2203  +0.0323 [+0.0252,+0.0396]  0.0083  UNINFORMATIVE (W == size_only algebraically)
 10.00     0.1971     0.9382   -0.2605    -0.2203  +0.0402 [+0.0294,+0.0509]  0.0146  W BEATS density null (pooled CI>0, all seeds agree)
 25.00     0.0655     0.7462   -0.2551    -0.2203  +0.0348 [+0.0209,+0.0478]  0.0263  W BEATS density null (pooled CI>0, all seeds agree)
##### qwen2_5_7b / chaosnli_alpha
  5.00     0.7924     0.9919   +0.0147    +0.0172  +0.0052 [-0.0111,+0.0150]  0.0029  UNINFORMATIVE (W == size_only algebraically)
 10.00     0.2343     0.9492   +0.0114    +0.0172  +0.0013 [-0.0192,+0.0202]  0.0057  tie -> W is a size readout (CI spans 0)
 25.00     0.0336     0.7628   -0.0083    +0.0172  +0.0228 [-0.0194,+0.0456]  0.0072  tie -> W is a size readout (CI spans 0)
##### qwen2_5_7b / pavlick_nli
  5.00     0.4634     0.9730   -0.3767    -0.3029  +0.0738 [+0.0442,+0.1021]  0.0249  W BEATS density null (pooled CI>0, all seeds agree)
 10.00     0.1251     0.8759   -0.3878    -0.3029  +0.0849 [+0.0374,+0.1290]  0.0374  W BEATS density null (pooled CI>0, all seeds agree)
 25.00     0.0332     0.5576   -0.3100    -0.3029  +0.0071 [-0.0632,+0.0794]  0.0160  tie -> W is a size readout (CI spans 0)
```

**3 of 9 cells beat the density null** (mistral/pavlick tau=10, qwen/chaosnli tau=10 and 25, qwen/pavlick tau=5 and 10), **1 is worse** (mistral/chaosnli tau=25), 5 tie. Model split: **llama 0/3, mistral 1/3, qwen 2/3.** Seed SD runs 0.015-0.037 against gains of 0.035-0.085 — up to 43% of the effect size. Every significant rho is **negative**: higher width, *lower* human disagreement.

**Structural result (holds regardless of the above):** at tau <= 2, `r(W, size_only)` = 0.994-0.9998. The entire low-tau regime — where all prior work in this project ran — cannot distinguish W from the density null as a matter of algebra, not evidence.

**Multiplicity is uncorrected** across 27 rows.


---

## 7. Multi-baseline UQ panels

Nine metrics in three groups: **mass** (need the frame) credal_width, mass_entropy, one_minus_max; **density** size_only, knn_dist; **token** (need only logits) pred_entropy, pred_maxprob, pred_margin, neg_mean_logprob.

### 7.1 Dispersion task (Spearman vs annotator entropy)

| cell | best metric | \|rho\| | W | knn | size | pred_ent | W vs knn |
|---|---|---|---|---|---|---|---|
| llama3_8b / chaosnli | **size_only** | 0.201 | -0.197 | +0.197 | -0.201 | +0.042 | tie |
| llama3_8b / chaosnli_alpha | **neg_mean_logprob** | 0.148 | -0.026 | +0.051 | +0.014 | +0.089 | tie |
| llama3_8b / pavlick_nli | **pred_maxprob** | 0.191 | +0.005 | +0.058 | -0.019 | +0.058 | tie |
| mistral_7b / chaosnli | **size_only** | 0.266 | -0.234 | +0.249 | -0.266 | +0.080 | W worse |
| mistral_7b / chaosnli_alpha | **neg_mean_logprob** | 0.185 | +0.024 | +0.050 | +0.009 | +0.132 | tie |
| mistral_7b / pavlick_nli | **credal_width** | 0.246 | -0.246 | +0.153 | -0.187 | +0.189 | W better |
| qwen2_5_7b / chaosnli | **credal_width** | 0.272 | -0.272 | +0.249 | -0.248 | -0.095 | W better |
| qwen2_5_7b / chaosnli_alpha | **neg_mean_logprob** | 0.149 | +0.007 | +0.021 | +0.004 | +0.111 | tie |
| qwen2_5_7b / pavlick_nli | **credal_width** | 0.396 | -0.396 | +0.375 | -0.327 | +0.201 | tie |

**The alphaNLI result is the important one.** On all three models the best predictor is `neg_mean_logprob` — plain sequence likelihood, no frame, no clustering — at rho = 0.148/0.185/0.149, while credal width is **0.026 / 0.024 / 0.007**. alphaNLI is also the *clean* cell: its answers are full sentences of comparable length across arms, so it lacks the label-word span-length confound that contaminates ChaosNLI. On the one uncontaminated cell type, W has no signal and the cheapest baseline wins.

Against kNN density W ties in 6/9, wins 2, loses 1. `knn_dist` recovers ~91% of W's correlation on qwen/chaosnli with none of the DS machinery.

`pred_entropy` is positive (correct direction) in 8/9 cells; the one inversion is qwen/chaosnli, so the label confound is narrower than a single cell suggested.

### 7.2 Cross-model ensemble disagreement

Usually filed as 'needs new extraction', but the three models saw identical `item_id`s, so they form a cross-architecture ensemble. Preference = mean logprob(correct) - mean logprob(wrong), z-scored per model before combining (tokenizers differ, raw scales are not comparable).

```
chaosnli: 3000 items shared across 3 models
  llama3_8b    prefers correct on 53.1% of items
  mistral_7b   prefers correct on 52.8% of items
  qwen2_5_7b   prefers correct on 58.2% of items
  all three agree on 92.2% of items
  ensemble_pref_std      rho=+0.0635 CI[+0.0310,+0.0970]
  ensemble_vote_entropy  rho=+0.0593 CI[+0.0203,+0.0994]
  credal_width vs ensemble_pref_std  gain=+0.1371 [+0.0835,+0.1876] W better
```

Real but weak, and **in the correct direction** (more model disagreement -> more human disagreement) — unlike W. The models prefer the majority label on only 53-58% of items, which is itself a comment on ChaosNLI's difficulty.

### 7.3 Correctness-ranking task (marginal theta)

```
##### llama3_8b / halueval_qa
3000 paired items | H=(6000, 4096) | layer=32 tau=10.0
  equal-length arms: 1.9% of items (56/3000)
credal_width       mass       0.9096 [0.9029,0.9162]  0.4096       0.5753
knn_dist           density    0.1495 [0.1398,0.1596]  0.3505       0.4184
neg_mean_logprob   token      0.1513 [0.1423,0.1600]  0.3487       0.5367
pred_entropy       token      0.3253 [0.3131,0.3371]  0.1747       0.6065
size_only          density    0.6186 [0.6077,0.6300]  0.1186       0.4732
##### llama3_8b / medqa
3000 paired items | H=(6000, 4096) | layer=32 tau=10.0
  equal-length arms: 100.0% of items (3000/3000)
neg_mean_logprob   token      0.7615 [0.7521,0.7721]  0.2615       0.7615
credal_width       mass       0.5000 [0.5000,0.5000]  0.0000       0.5000
size_only          density    0.5000 [0.5000,0.5000]  0.0000       0.5000
knn_dist           density    0.5000 [0.5000,0.5000]  0.0000       0.5000
pred_entropy       token      0.5000 [0.5000,0.5000]  0.0000       0.5000
##### llama3_8b / pubmedqa
1000 paired items | H=(2000, 4096) | layer=32 tau=10.0
  equal-length arms: 100.0% of items (1000/1000)
neg_mean_logprob   token      0.7403 [0.7159,0.7623]  0.2403       0.7403
credal_width       mass       0.5000 [0.5000,0.5000]  0.0000       0.5000
size_only          density    0.5000 [0.5000,0.5000]  0.0000       0.5000
knn_dist           density    0.5000 [0.5000,0.5000]  0.0000       0.5000
pred_entropy       token      0.5000 [0.5000,0.5000]  0.0000       0.5000
##### llama3_8b / truthfulqa
817 paired items | H=(1634, 4096) | layer=32 tau=10.0
  equal-length arms: 16.8% of items (137/817)
knn_dist           density    0.5842 [0.5698,0.5991]  0.0842       0.5403
credal_width       mass       0.4444 [0.4316,0.4563]  0.0556       0.4785
neg_mean_logprob   token      0.4583 [0.4380,0.4779]  0.0417       0.5250
size_only          density    0.4724 [0.4604,0.4845]  0.0276       0.4847
pred_entropy       token      0.4901 [0.4705,0.5100]  0.0099       0.5270
##### llama3_8b / ambigqa_kge2
1408 paired items | H=(2816, 4096) | layer=32 tau=10.0
  equal-length arms: 78.8% of items (1110/1408)
neg_mean_logprob   token      0.4067 [0.3903,0.4207]  0.0933       0.2997
credal_width       mass       0.4772 [0.4701,0.4843]  0.0228       0.5000
size_only          density    0.4796 [0.4732,0.4857]  0.0204       0.5004
pred_entropy       token      0.5201 [0.5113,0.5279]  0.0201       0.4984
knn_dist           density    0.5099 [0.5050,0.5152]  0.0099       0.4999
```

This panel did not exist before: `layer_sweep` reported theta for `credal_width` alone, so 15 accuracy cells carried a headline number with no baseline beside it.

#### 7.3.1 Two cells are degenerate BY CONSTRUCTION

`medqa` and `pubmedqa` return `theta = 0.5000` with **zero-width CIs** for every hidden-state and top-k metric. That is not a weak result — the values are identical between arms. Verified directly:

```
llama3_8b__medqa       n_ans_tok med=1   h_correct==h_wrong on 100.0% of items
llama3_8b__pubmedqa    n_ans_tok med=1   h_correct==h_wrong on 100.0% of items
llama3_8b__halueval_qa n_ans_tok med=3   h_correct==h_wrong on   0.0% of items
```

**Mechanism.** The extraction span is `slice(p-1, p+a-1)`. With a single-token answer (a=1) that is the one position `p-1`, whose hidden state and predictive distribution are computed from the PROMPT alone — before the model has seen which answer follows. Both arms share the prompt, so the states are bit-identical and every state-derived metric is exactly tied.

The answers make this concrete: `medqa` uses option letters (`'D'` vs `'C'`), `pubmedqa` uses `'yes'`/`'no'`/`'maybe'`. Both are one token.

Only `neg_mean_logprob` escapes, because it gathers the probability of the ACTUAL answer token: theta = **0.7615** (medqa) and **0.7403** (pubmedqa). So the model does discriminate correct from wrong on these cells — credal width simply cannot see it by construction.

**This generalises beyond the two dead cells.** The first span position is answer-independent for EVERY cell, so it contributes an identical value to both arms and dilutes `span_mean` wherever it is included. `ambigqa_kge2` shows the same signature on its length-matched subset (credal_width 0.4772 -> **0.5000**).

| cell | equal-len arms | theta(W) | theta(W) len-matched | usable? |
|---|---|---|---|---|
| halueval_qa | 1.9% | 0.9096 | 0.5753 | length-confounded |
| medqa | 100% | 0.5000 | 0.5000 | **degenerate** |
| pubmedqa | 100% | 0.5000 | 0.5000 | **degenerate** |
| truthfulqa | 16.8% | 0.4444 | 0.4785 | weak |
| ambigqa_kge2 | 78.8% | 0.4772 | 0.5000 | **degenerate on matched** |

**Consequence for the correctness task.** On 3 of 5 accuracy datasets the hidden-state contrast is exactly or nearly zero; on the fourth (HaluEval) it is 0.91 unmatched and 0.575 matched. There is no accuracy cell where credal width demonstrates length-independent discrimination.

**HaluEval / llama result.** theta(credal_width) = **0.9096** [0.9029, 0.9162] — W beats every baseline. But **98.1% of pairs have arms of different token length**, and on the 56 equal-length pairs W collapses to **0.5753**. Every other metric collapses too (knn 0.150->0.418, neg_mean_logprob 0.151->0.537, pred_entropy 0.325->0.607). A uniform collapse across mass, density AND token metrics is the signature of one shared confound, not nine effects.

The cause is in the data: HaluEval `correct_ans` has median 14 characters, `wrong_ans` median 59 — correct answers are short entities, hallucinations are verbose sentences. With `span_mean` pooling, W is largely reading answer length.

Caveats: the matched subset is 56 items, so 0.5753 is imprecise — not significantly different from 0.5, but not tightly pinned either. And verbosity may be a genuine property of hallucinated text; if so the claim is about detecting verbose answers, not about credal width.


---

## 8. Open issues

| # | issue | why it matters |
|---|---|---|
| 1 | Multiplicity uncorrected | 27 A1 rows tested at 95%; tau rows within a cell are nested and dependent, so the effective count is nearer 9 cell-level tests |
| 2 | `screen.py` verdict blind spot unpatched | the file is frozen by its own header; every verdict it has emitted labels harm as null. `run_tier01.py` adds `verdict_signed` as an adjunct, but the frozen file is unchanged |
| 3 | Answer-length confound is general, not local | it drives the correctness task on HaluEval and contaminates ChaosNLI's label-word arms. `n_ans_tok_*` is now in `index.parquet`, so it can be conditioned on — but nothing except A1d does so yet |
| 4 | A1d run only on llama (5 cells); mistral/qwen not yet run | the degeneracy is structural so it should replicate, but that is untested |
| 5 | Single-token cells need a different extraction to be usable at all | the span must include positions AFTER the answer tokens, or the answer must be embedded in a longer continuation, or those cells carry no hidden-state signal by construction |
| 6 | Tier-A extraction not run | only Tier B (8 probe layers) exists; the layer sweep is therefore coarse |
| 7 | `analyse.py` still on disk with the zero-width-CI bug | nothing uses it, but it can be picked up by mistake — worth deleting |

---

*Generated by `compile_all.py` from the session's JSON dumps and run logs.*
