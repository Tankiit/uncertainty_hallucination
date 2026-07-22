
import numpy as np
from scipy import stats


def paradigm_a_generate_then_judge(n=2000, alpha_values=(0.0, 0.25, 0.5, 0.75, 1.0), seed=0):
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
