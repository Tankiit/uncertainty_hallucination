#!/usr/bin/env python3
# check_decoder_mass_concentration.py
# Cheapest possible check of precondition #2 BEFORE building a decoder frame.
# Uses top-k token logprobs already in the extraction cache (extract_hf.py
# stores `topk_logprobs`, top-50 log-softmax per answer-span position) —
# no clustering, no new frame object. Just: if we treated the top-k candidate
# tokens as a focal set and took softmax(logits) as m over them, would mass
# actually be spread, or still ~one-hot?
#
# The pure-numpy diagnostic below is exactly as specified. The Modal harness
# under it sources the (n_items, K) top-k logprob matrix from the volume the
# bf16 extraction wrote (the LOCAL halueval cache stores only a scalar lp, so
# this check cannot run on disk — it needs /vol/hf/cells).
#
#     modal run check_decoder_mass_concentration.py::report
#     modal run check_decoder_mass_concentration.py::check --model llama3_8b --dataset chaosnli

import numpy as np


def mass_concentration_diagnostic(topk_logprobs, k_values=(2, 3, 5, 10)):
    """
    topk_logprobs: (n_items, K) array of top-K token logprobs per item
                   (K = max you have cached, e.g. 10 or 20)
    For each k in k_values, take the top-k slice, softmax-normalize as m,
    and report distribution of max(m) and W = sum(m_i * (1 - 1/k)).
    Note: uniform coefficient here since all "focal sets" are singletons
    within the top-k frame — this diagnostic is about MASS shape only,
    the frame-design question (grouping vs singleton) comes after.
    """
    results = {}
    for k in k_values:
        sl = topk_logprobs[:, :k]
        m = np.exp(sl) / np.exp(sl).sum(axis=1, keepdims=True)
        max_mass = m.max(axis=1)
        entropy = -(m * np.log(m + 1e-12)).sum(axis=1) / np.log(k)  # normalized
        results[k] = dict(
            median_max_mass=np.median(max_mass),
            frac_peaked_gt_0_9=(max_mass > 0.9).mean(),   # the failure mode
            median_norm_entropy=np.median(entropy),
        )
    return results


# DECISION RULE (pre-registered before running):
# - median_max_mass > 0.9 at k=5 or k=10 -> decoder frame ALSO peaks;
#   precondition #2 fails the same way KMeans does. Don't build it either.
# - median_max_mass meaningfully < 0.9, entropy not near 0 -> genuine
#   spread exists in the decoder-candidate mass; worth building the
#   full frame + re-running R1/R5-style checks on it.


# =============================================================== Modal harness
import modal, json, glob

app = modal.App("rsuq-decoder-mass")
vol = modal.Volume.from_name("rsuq-latent", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("safetensors", "numpy", "pandas", "pyarrow"))
CELLS = "/vol/hf/cells"

ALL_CELLS = [f"{m}__{d}" for m in ("llama3_8b", "mistral_7b", "qwen2_5_7b")
             for d in ("chaosnli", "chaosnli_alpha", "pavlick_nli",
                       "halueval_qa", "truthfulqa", "ambigqa_kge2",
                       "medqa", "pubmedqa")]


def _first_pos_topk(root, arm):
    """-> (n_items, K) top-k logprobs at the FIRST answer-span position.

    Position 0 of topk_logprobs is the model's next-token distribution given
    the prompt — the decoder branch point. Columns are sorted descending
    (torch.topk default), so [:, :k] is the true top-k slice.
    """
    from safetensors.numpy import load_file
    rows = {}
    for p in sorted(glob.glob(f"{root}/logits/shard-*.safetensors")):
        for key, v in load_file(p).items():
            i, a, field = key.split(".")
            if a == arm and field == "topk_logprobs":
                rows[int(i)] = np.asarray(v, dtype=np.float64)[0]   # first position
    if not rows:
        return None
    ids = sorted(rows)
    return np.stack([rows[i] for i in ids])


def _pick_arm(root):
    """Disagreement cells store 'main'; paired cells store 'correct'/'wrong'.
    First-position top-k is prompt-only so it is arm-invariant on paired cells;
    'correct' is a fine representative."""
    from safetensors.numpy import safe_open
    for p in sorted(glob.glob(f"{root}/logits/shard-*.safetensors")):
        with safe_open(p, framework="np") as f:
            arms = {k.split(".")[1] for k in f.keys()}
        if "main" in arms:
            return "main"
        if "correct" in arms:
            return "correct"
        return sorted(arms)[0]
    return None


@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 30)
def check(model: str, dataset: str, arm: str = "", k_values: str = "2,3,5,10,50"):
    root = f"{CELLS}/{model}__{dataset}"
    meta = json.load(open(f"{root}/meta.json"))
    arm = arm or _pick_arm(root)
    M = _first_pos_topk(root, arm)
    if M is None:
        print(f"{model}/{dataset}: no topk_logprobs for arm={arm!r}")
        return None
    kv = tuple(int(x) for x in k_values.split(","))
    kv = tuple(k for k in kv if k <= M.shape[1])
    res = mass_concentration_diagnostic(M, kv)
    print(f"\n##### {model} / {dataset}  (arm={arm}, kind={meta.get('kind','?')}, "
          f"n_items={M.shape[0]}, K_cached={M.shape[1]})")
    print(f"  {'k':>3} {'median_max_mass':>16} {'frac_peaked>0.9':>16} "
          f"{'median_norm_ent':>16}")
    for k, r in res.items():
        flag = "  <- PEAKED" if r["median_max_mass"] > 0.9 else ""
        print(f"  {k:>3} {r['median_max_mass']:>16.4f} "
              f"{r['frac_peaked_gt_0_9']:>16.4f} "
              f"{r['median_norm_entropy']:>16.4f}{flag}")
    return {"model": model, "dataset": dataset, "arm": arm,
            "n_items": int(M.shape[0]), "K_cached": int(M.shape[1]),
            "results": {int(k): {kk: float(vv) for kk, vv in r.items()}
                        for k, r in res.items()}}


@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60)
def report(k_values: str = "2,3,5,10,50"):
    """Run the diagnostic on every cell and print a decision table."""
    out = []
    present = {p.split("/")[-1] for p in glob.glob(f"{CELLS}/*")}
    for cell in ALL_CELLS:
        if cell not in present:
            continue
        model, dataset = cell.split("__")
        r = check.local(model, dataset, k_values=k_values)
        if r is not None:
            out.append(r)

    # compact decision table at k=5 and k=10 (the pre-registered thresholds)
    print("\n\n================ DECISION TABLE (median max-mass) ================")
    print(f"{'cell':32} {'kind':13} {'k=2':>7} {'k=5':>7} {'k=10':>7} "
          f"{'k=50':>7}  verdict@k5,k10")
    for r in out:
        g = r["results"]
        def mm(k): return g.get(k, {}).get("median_max_mass", float("nan"))
        peaked = mm(5) > 0.9 or mm(10) > 0.9
        verdict = "PEAKED (no-go)" if peaked else "SPREAD (worth building)"
        print(f"{r['model']+'/'+r['dataset']:32} "
              f"{'':13} {mm(2):>7.3f} {mm(5):>7.3f} {mm(10):>7.3f} "
              f"{mm(50):>7.3f}  {verdict}")
    with open("/tmp/decoder_mass.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


@app.local_entrypoint()
def main(k_values: str = "2,3,5,10,50"):
    out = report.remote(k_values=k_values)
    json.dump(out, open("results_decoder_mass.json", "w"), indent=2)
    print("\nwrote results_decoder_mass.json")
