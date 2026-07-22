#!/usr/bin/env python3
"""r3_exact.py — R3 with EXACT conditioning on the landing cluster.

Decile strata are coarse: the top size-decile spans hundreds of members, so
residual within-stratum size variation can by itself produce a surviving gap
and masquerade as "W carries something beyond size". Conditioning on the exact
landing cluster removes size variation completely — within a cluster, every
item has identical |F_k| and therefore identical landing coefficient.

If a gap survives THIS, W genuinely carries information beyond landing size.
"""
from __future__ import annotations
import argparse, json
import numpy as np
from scipy.stats import rankdata


def auc(xc, xw):
    n1, n2 = len(xw), len(xc)
    if n1 == 0 or n2 == 0:
        return float("nan")
    r = rankdata(np.concatenate([xw, xc]))
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def pooled_exact(W, land, N, K, min_per_pool, idx_c=None, idx_w=None):
    Wc, Ww, Lc, Lw = W[:N], W[N:], land[:N], land[N:]
    if idx_c is not None:
        Wc, Lc, Ww, Lw = Wc[idx_c], Lc[idx_c], Ww[idx_w], Lw[idx_w]
    num = den = 0.0
    used = 0
    for k in range(K):
        cs, ws = Lc == k, Lw == k
        if cs.sum() < min_per_pool or ws.sum() < min_per_pool:
            continue
        wgt = cs.sum() + ws.sum()
        num += auc(Wc[cs], Ww[ws]) * wgt
        den += wgt
        used += 1
    return (num / den if den else float("nan")), used, den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache",
                    default="outputs/llama3_8b/halueval_qa/hidden_states.pt")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--taus", default="0.1,1.0,2.0")
    ap.add_argument("--min_per_pool", type=int, default=10)
    ap.add_argument("--B", type=int, default=400)
    ap.add_argument("--out", default="results_r3_exact.json")
    args = ap.parse_args()

    import torch
    from sklearn.cluster import KMeans
    from scipy.spatial.distance import cdist
    d = torch.load(args.cache, map_location="cpu", weights_only=False)
    hc = d["h_correct"].float().numpy().astype(np.float64)
    hw = d["h_wrong"].float().numpy().astype(np.float64)
    N = len(hc); H = np.vstack([hc, hw])

    out = []
    for sd in [int(s) for s in args.seeds.split(",")]:
        km = KMeans(args.k, random_state=sd, n_init=5).fit(H)
        sizes = np.bincount(km.labels_, minlength=args.k).astype(float)
        coef = 1.0 - 1.0 / np.maximum(sizes, 1.0)
        dist = cdist(H, km.cluster_centers_)
        for tau in [float(t) for t in args.taus.split(",")]:
            e = np.exp(-(dist - dist.min(-1, keepdims=True)) / tau)
            m = e / e.sum(-1, keepdims=True)
            W = m @ coef
            land = m.argmax(-1)
            uncond = auc(W[:N], W[N:])
            point, used, cov = pooled_exact(W, land, N, args.k,
                                            args.min_per_pool)
            rng = np.random.default_rng(sd)
            boot = np.array([pooled_exact(W, land, N, args.k, args.min_per_pool,
                                          rng.integers(0, N, N),
                                          rng.integers(0, N, N))[0]
                             for _ in range(args.B)])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            verdict = ("VANISHES (CI covers 0.5)" if lo <= 0.5 <= hi
                       else "PERSISTS (CI excludes 0.5)")
            row = {"seed": sd, "tau": tau, "auc_uncond": uncond,
                   "auc_within_exact_cluster": point, "ci": [float(lo), float(hi)],
                   "clusters_used": int(used), "items_covered": int(cov),
                   "coverage_frac": float(cov / (2 * N)), "verdict": verdict,
                   "frac_deviation_removed":
                       float(1 - abs(point - .5) / max(abs(uncond - .5), 1e-9))}
            out.append(row)
            print(f"seed={sd} tau={tau:<5} uncond={uncond:.4f} "
                  f"within-cluster={point:.4f} CI[{lo:.4f},{hi:.4f}] "
                  f"removed={row['frac_deviation_removed']*100:4.0f}%  "
                  f"[{used} clusters, {cov/(2*N)*100:.0f}% of items]  {verdict}",
                  flush=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
