#!/usr/bin/env python3
# stratify_by_cardinality.py
# Cheapest possible test: does W's signal improve in items that ALREADY
# land in small focal sets, using the existing frame + cache? No new
# frame construction beyond the KMeans we already fit for every W.
#
# LOCAL DATA CONSTRAINT (read this before interpreting):
#   The only local hidden-states cache is llama3_8b / halueval_qa (paired,
#   first-answer-token, 6554x4096). It carries NO annotator-disagreement
#   target (human_accs all 1.0, y_expert all 1). The bf16 disagreement cells
#   (chaosnli / chaosnli_alpha / pavlick) live on the Modal volume and cannot
#   be framed locally. So on this first pass:
#       target = err  = per-answer correctness label (0 correct arm, 1 wrong)
#       conf   = lp   = generation logprob of the answer (model confidence)
#   The r_W_size branch is TARGET-FREE (it is just corr(W, size_only) per
#   stratum), so it answers the primary question regardless of target choice.
#   The partial-rho branch is a correctness-task read here, not the dispersion
#   target the eventual decoder-frame version wants.

import argparse
import numpy as np
from scipy import stats


# ----------------------------------------------------------------- the diagnostic
def stratified_diagnostic(W, landing_size, target, conf, size_only,
                          small_thresh=10):
    """
    W, landing_size, target, conf, size_only: arrays, one row per item
      target = whatever you're predicting (err, or annotator disagreement)
      size_only = the 1 - 1/|F_landing| baseline you already compute

    Returns per-stratum: r(W, size), rho(W, target), rho(size, target),
    partial rho(W, target | conf), and n per stratum.
    """
    small = landing_size < small_thresh
    strata = {"small_|F|": small, "large_|F|": ~small}

    results = {}
    for name, mask in strata.items():
        n = int(mask.sum())
        if n < 30:
            results[name] = {"n": n, "note": "too few items, skip"}
            continue
        r_w_size = stats.pearsonr(W[mask], size_only[mask])[0]
        rho_w = stats.spearmanr(W[mask], target[mask])[0]
        rho_size = stats.spearmanr(size_only[mask], target[mask])[0]
        # partial corr of W with target controlling for conf
        rho_w_partial = partial_corr(W[mask], target[mask], conf[mask])
        results[name] = dict(n=n, r_W_size=r_w_size, rho_W=rho_w,
                             rho_size=rho_size, rho_W_partial_conf=rho_w_partial)
    return results


def partial_corr(x, y, z):
    # residualize x and y on z, correlate residuals
    bx = np.polyfit(z, x, 1); rx = x - np.polyval(bx, z)
    by = np.polyfit(z, y, 1); ry = y - np.polyval(by, z)
    return stats.pearsonr(rx, ry)[0]


# ----------------------------------------------------------------- frame + width
def fit_frame(H, K, seed):
    """KMeans frame; tau-independent, so one fit serves the whole tau sweep."""
    from sklearn.cluster import KMeans
    km = KMeans(K, random_state=seed, n_init=5).fit(H)
    sizes = np.bincount(km.labels_, minlength=K).astype(float)
    sizes[sizes == 0] = 1.0
    return km.cluster_centers_, sizes


def width_and_landing(H, centroids, sizes, tau):
    """W_i = sum_k m_ik (1 - 1/|F_k|); land = argmax_k m_ik; identical to
    check_paired_width.width / analyse_hf._signals."""
    from scipy.spatial.distance import cdist
    d = cdist(H, centroids)
    e = np.exp(-(d - d.min(-1, keepdims=True)) / tau)
    m = e / e.sum(-1, keepdims=True)
    coef = 1.0 - 1.0 / sizes
    W = m @ coef
    land = m.argmax(-1)
    return W, sizes[land], coef[land], m.max(-1)         # W, |F_land|, size_only, max_mass


# ----------------------------------------------------------------- data
def load_halueval(path):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    hc = d["h_correct"].float().numpy().astype(np.float64)
    hw = d["h_wrong"].float().numpy().astype(np.float64)
    lpc = d["lp_correct"].float().numpy().astype(np.float64)
    lpw = d["lp_wrong"].float().numpy().astype(np.float64)
    return hc, hw, lpc, lpw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache",
                    default="outputs/llama3_8b/halueval_qa/hidden_states.pt")
    ap.add_argument("--k", type=int, nargs="+", default=[200, 400])
    ap.add_argument("--taus", type=float, nargs="+",
                    default=[0.1, 0.5, 1.0, 2.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--small_thresh", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    hc, hw, lpc, lpw = load_halueval(args.cache)
    N = len(hc)
    H = np.vstack([hc, hw])                       # 2N rows: correct arm, then wrong
    target = np.concatenate([np.zeros(N), np.ones(N)])     # err: 0 correct, 1 wrong
    conf = np.concatenate([lpc, lpw])                      # generation logprob
    print(f"cache: {args.cache}")
    print(f"{N} pairs -> {2*N} answer-rows | d={hc.shape[1]}")
    print(f"target = per-answer err (0 correct, 1 wrong); conf = generation logprob")
    print(f"small_|F| threshold: landing cluster size < {args.small_thresh}\n")

    import json
    dump = []
    for K in args.k:
        # frame is tau-independent -> fit once per (K, seed), reuse over taus
        frames = {sd: fit_frame(H, K, sd) for sd in args.seeds}
        # aggregate the per-stratum numbers across seeds for each tau
        for tau in args.taus:
            agg = {"small_|F|": [], "large_|F|": []}
            ns = {"small_|F|": [], "large_|F|": []}
            for sd in args.seeds:
                centroids, sizes = frames[sd]
                W, Fland, size_only, maxmass = width_and_landing(
                    H, centroids, sizes, tau)
                res = stratified_diagnostic(W, Fland, target, conf, size_only,
                                            args.small_thresh)
                for name in ("small_|F|", "large_|F|"):
                    r = res[name]
                    ns[name].append(r["n"])
                    if "r_W_size" in r:
                        agg[name].append(r)
                    dump.append(dict(K=K, tau=tau, seed=sd, stratum=name, **r))

            print(f"===== K={K}  tau={tau} =====", flush=True)
            for name in ("small_|F|", "large_|F|"):
                rows = agg[name]
                nmean = np.mean(ns[name])
                if not rows:
                    print(f"  {name:9s}: n~{nmean:.0f}  (too few, skipped)")
                    continue
                def ms(key):
                    v = np.array([r[key] for r in rows])
                    return v.mean(), v.std()
                r_ws_m, r_ws_s = ms("r_W_size")
                rw_m, rw_s = ms("rho_W")
                rs_m, rs_s = ms("rho_size")
                rp_m, rp_s = ms("rho_W_partial_conf")
                print(f"  {name:9s}: n~{nmean:6.0f}  "
                      f"r(W,size)={r_ws_m:+.4f}+/-{r_ws_s:.4f}  "
                      f"rho_W={rw_m:+.4f}+/-{rw_s:.4f}  "
                      f"rho_size={rs_m:+.4f}+/-{rs_s:.4f}  "
                      f"rho_W|conf={rp_m:+.4f}+/-{rp_s:.4f}")
            print()

    if args.out:
        json.dump(dump, open(args.out, "w"), indent=2, default=float)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
