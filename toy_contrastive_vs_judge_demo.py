"""
toy_contrastive_vs_judge_demo.py

Second AAAI toy demo (distinct from toy_synthetic_mechanism_demo.py,
which illustrates the DS-width/density mechanism -- this one supports
the related-work differentiation from Santilli et al. 2025, ACL).

WHAT THIS SHOWS:
  Paradigm A (generate-then-judge, Santilli's setting): correctness is
  score_judge(response, reference). As judge quality improves toward
  length-invariant (their LM-as-judge finding), r(label, length) -> 0.
  This is reproducible on synthetic data and matches their result.

  Paradigm B (contrastive-paired, HaluEval/AAAI's setting): correctness
  is WHICH SLOT an item occupies (correct vs. hallucinated), fixed by
  two SEPARATE writing/generation processes at dataset-construction
  time. There is no judge_quality parameter in this paradigm -- the
  label is definitional, not scored. No amount of "better judging" can
  touch r(label, length) here, because no judging happens.

THE POINT: this isn't "we didn't try Santilli's fix." It's that their
fix targets a variable (judge quality) that doesn't exist in a
contrastive-paired benchmark's pipeline at all.

ASSUMPTIONS -- confirm before trusting output:
  A1. Paradigm A's judge is modeled as score = (1-alpha)*length_noise +
      alpha*true_quality, alpha=0 ~ length-sensitive (ROUGE-L-like),
      alpha=1 ~ length-invariant (LM-judge-like). A simplification for
      illustration, not a quantitative claim about any real judge.
  A2. Paradigm B's two length distributions use HaluEval's own reported
      medians (correct ~14 chars, wrong ~59 chars) as the illustrative
      anchor -- swap if you want a dataset-agnostic version instead.
"""

import numpy as np
from scipy import stats


def paradigm_a_generate_then_judge(n=2000, alpha_values=(0.0, 0.25, 0.5, 0.75, 1.0), seed=0):
    """Generate-then-judge (Santilli's setting). Shows r(label,length) -> 0
    as judge quality (alpha) increases -- reproducing their finding."""
    rng = np.random.default_rng(seed)
    length = rng.gamma(shape=4.0, scale=15.0, size=n)
    true_quality = rng.normal(0, 1, size=n)
    length_noise = (length - length.mean()) / length.std()

    results = []
    for alpha in alpha_values:
        score = (1 - alpha) * length_noise + alpha * true_quality
        label = (score > np.median(score)).astype(float)
        r, p = stats.pointbiserialr(label, length)
        results.append({"alpha_judge_quality": alpha, "r_label_length": r, "p": p})
        print(f"alpha={alpha:.2f}: r(label, length) = {r:+.4f}")

    return results


def paradigm_b_contrastive_paired(n=2000, seed=0, correct_len_mean=14, wrong_len_mean=59):
    """Contrastive-paired (HaluEval/AAAI's setting). No judge, no alpha --
    label is which slot the text occupies, fixed at construction time."""
    rng = np.random.default_rng(seed + 1)
    len_correct = rng.gamma(shape=4.0, scale=correct_len_mean / 4.0, size=n)
    len_wrong = rng.gamma(shape=4.0, scale=wrong_len_mean / 4.0, size=n)

    length = np.concatenate([len_correct, len_wrong])
    label = np.concatenate([np.ones(n), np.zeros(n)])

    r, p = stats.pointbiserialr(label, length)
    print(f"\nr(label, length) = {r:+.4f}  (p={p:.2e})")
    print("No alpha to sweep -- there's no judge-quality dial in this "
          "paradigm at all, which is the structural point being illustrated.")

    return {"r_label_length": r, "p": p}


if __name__ == "__main__":
    print("=== Paradigm A: generate-then-judge (Santilli's setting) ===")
    paradigm_a_generate_then_judge()

    print("\n=== Paradigm B: contrastive-paired (AAAI/HaluEval's setting) ===")
    paradigm_b_contrastive_paired()
