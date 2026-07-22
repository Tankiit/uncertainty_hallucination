#!/usr/bin/env python3
# check_rescaled_coefficient.py
# The other normalization idea worth ruling in/out explicitly (WP-B):
# rescale the CARDINALITY COEFFICIENT itself (log/rank/norm of |F_k|)
# instead of touching mass concentration at all. Different lever than tau --
# restores dynamic range on the coefficient side rather than forcing mass
# to spread. Then rerun R1's r(W_rescaled, size_only) and R5's
# rho(W_rescaled, err | conf) with this in place of the original W.

import argparse
import numpy as np
from scipy import stats


def rescaled_width(m, sizes, mode="log"):
    """
    m: (n_items, K) mass matrix
    sizes: (K,) focal set cardinalities
    mode: 'log' -> log(|F_k|)/log(max|F_k|)
          'rank' -> percentile rank of |F_k| among the K sets
          'norm' -> (|F_k|-1)/(max|F_k|-1), same shape as original but
                    rescaled to use the full [0,1] range regardless of
                    the raw size distribution
    """
    if mode == "log":
        coef = np.log(sizes) / np.log(sizes.max())
    elif mode == "rank":
        coef = stats.rankdata(sizes) / len(sizes)
    elif mode == "norm":
        coef = (sizes - 1) / (sizes.max() - 1)
    elif mode == "orig":                       # the original 1 - 1/|F_k|
        coef = 1.0 - 1.0 / sizes
    return (m * coef[None, :]).sum(axis=1)


# ------------------------------------------------------------ R5 diagnostic
def partial_corr(x, y, z):
    bx = np.polyfit(z, x, 1); rx = x - np.polyval(bx, z)
    by = np.polyfit(z, y, 1); ry = y - np.polyval(by, z)
    return stats.pearsonr(rx, ry)[0]


def stratified(W, landing_size, target, conf, size_only, small_thresh=10):
    small = landing_size < small_thresh
    out = {}
    for name, mask in {"small_|F|": small, "large_|F|": ~small}.items():
        n = int(mask.sum())
        if n < 30:
            out[name] = {"n": n}
            continue
        out[name] = dict(
            n=n,
            r_W_size=stats.pearsonr(W[mask], size_only[mask])[0],
            rho_W=stats.spearmanr(W[mask], target[mask])[0],
            rho_W_partial_conf=partial_corr(W[mask], target[mask], conf[mask]))
    return out


# ------------------------------------------------------------ frame + data
def fit_frame(H, K, seed):
    from sklearn.cluster import KMeans
    km = KMeans(K, random_state=seed, n_init=5).fit(H)
    sizes = np.bincount(km.labels_, minlength=K).astype(float)
    sizes[sizes == 0] = 1.0
    return km.cluster_centers_, sizes


def soft_mass(H, centroids, tau):
    from scipy.spatial.distance import cdist
    d = cdist(H, centroids)
    e = np.exp(-(d - d.min(-1, keepdims=True)) / tau)
    return e / e.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache",
                    default="outputs/llama3_8b/halueval_qa/hidden_states.pt")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.1, 1.0, 2.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+",
                    default=["orig", "log", "rank", "norm"])
    ap.add_argument("--small_thresh", type=int, default=10)
    ap.add_argument("--out", default="results_rescaled_coef.json")
    args = ap.parse_args()

    import torch, json
    d = torch.load(args.cache, map_location="cpu", weights_only=False)
    hc = d["h_correct"].float().numpy().astype(np.float64)
    hw = d["h_wrong"].float().numpy().astype(np.float64)
    lpc = d["lp_correct"].float().numpy().astype(np.float64)
    lpw = d["lp_wrong"].float().numpy().astype(np.float64)
    N = len(hc)
    H = np.vstack([hc, hw])
    target = np.concatenate([np.zeros(N), np.ones(N)])   # err
    conf = np.concatenate([lpc, lpw])                    # generation logprob
    print(f"cache: {args.cache}   {2*N} answer-rows, K={args.k}")
    print("size_only baseline = original 1 - 1/|F_landing| (the density null)")
    print("R1 = Pearson r(W_mode, size_only) over ALL rows")
    print("R5 = stratified rho(W_mode, err | conf) in small/large |F| strata\n")

    frames = {sd: fit_frame(H, args.k, sd) for sd in args.seeds}
    dump = []

    for tau in args.taus:
        print(f"================= tau = {tau} =================")
        # accumulate across seeds
        acc = {mode: {"r1": [], "small_rW": [], "small_rp": [],
                      "large_rW": [], "large_rp": [], "n_small": []}
               for mode in args.modes}
        for sd in args.seeds:
            centroids, sizes = frames[sd]
            m = soft_mass(H, centroids, tau)
            land = m.argmax(1)
            size_only = (1.0 - 1.0 / sizes)[land]      # original density null
            Fland = sizes[land]
            for mode in args.modes:
                W = rescaled_width(m, sizes, mode)
                r1 = stats.pearsonr(W, size_only)[0]
                st = stratified(W, Fland, target, conf, size_only,
                                args.small_thresh)
                acc[mode]["r1"].append(r1)
                acc[mode]["n_small"].append(st["small_|F|"]["n"])
                if "rho_W" in st["small_|F|"]:
                    acc[mode]["small_rW"].append(st["small_|F|"]["rho_W"])
                    acc[mode]["small_rp"].append(
                        st["small_|F|"]["rho_W_partial_conf"])
                acc[mode]["large_rW"].append(st["large_|F|"]["rho_W"])
                acc[mode]["large_rp"].append(
                    st["large_|F|"]["rho_W_partial_conf"])
                dump.append(dict(tau=tau, seed=sd, mode=mode, r1=r1,
                                 small=st["small_|F|"], large=st["large_|F|"]))

        hdr = (f"  {'mode':6} {'r(W,size_only)':>16} "
               f"{'small: rho_W|conf':>18} {'large: rho_W|conf':>18}")
        print(hdr)
        for mode in args.modes:
            a = acc[mode]
            def ms(x): x = np.array(x); return (x.mean(), x.std()) if len(x) else (float('nan'), 0)
            r1m, r1s = ms(a["r1"])
            sm, ss = ms(a["small_rp"])
            lm, ls = ms(a["large_rp"])
            nsmall = int(np.mean(a["n_small"])) if a["n_small"] else 0
            print(f"  {mode:6} {r1m:>+9.4f}+/-{r1s:.4f} "
                  f"{sm:>+11.4f}+/-{ss:.4f} {lm:>+11.4f}+/-{ls:.4f}"
                  f"   (n_small~{nsmall})")
        print()

    json.dump(dump, open(args.out, "w"), indent=2, default=float)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
