#!/usr/bin/env python3
"""r3_confidence.py — bootstrap CI for the R3 pooled within-size-stratum AUC.

R3 is Density_paper.md's stop condition ("gap vanishes -> (c); gap persists ->
(a)"), so a point estimate is not enough to decide it. This re-runs R3 with a
stratified item bootstrap and reports whether the pooled within-stratum theta
is distinguishable from 0.5.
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


def pooled_within(W, land_sz, N, qs, idx_c=None, idx_w=None):
    """Size-weighted mean of per-decile AUC."""
    Wc, Ww = W[:N], W[N:]
    Sc, Sw = land_sz[:N], land_sz[N:]
    if idx_c is not None:
        Wc, Sc, Ww, Sw = Wc[idx_c], Sc[idx_c], Ww[idx_w], Sw[idx_w]
    num = den = 0.0
    for i in range(len(qs) - 1):
        cs = (Sc >= qs[i]) & (Sc < qs[i + 1])
        ws = (Sw >= qs[i]) & (Sw < qs[i + 1])
        if cs.sum() < 30 or ws.sum() < 30:
            continue
        a = auc(Wc[cs], Ww[ws])
        wgt = cs.sum() + ws.sum()
        num += a * wgt
        den += wgt
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache",
                    default="outputs/llama3_8b/halueval_qa/hidden_states.pt")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--taus", default="0.1,0.5,1.0,2.0")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default="results_r3_ci.json")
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
            land_sz = sizes[m.argmax(-1)]
            qs = np.quantile(land_sz, np.linspace(0, 1, 11)); qs[-1] += 1e-9

            uncond = auc(W[:N], W[N:])
            point = pooled_within(W, land_sz, N, qs)
            rng = np.random.default_rng(sd)
            boot = np.array([
                pooled_within(W, land_sz, N, qs,
                              rng.integers(0, N, N), rng.integers(0, N, N))
                for _ in range(args.B)])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            verdict = ("VANISHES (CI covers 0.5)" if lo <= 0.5 <= hi
                       else "PERSISTS (CI excludes 0.5)")
            row = {"seed": sd, "tau": tau, "auc_uncond": uncond,
                   "auc_within": point, "ci": [float(lo), float(hi)],
                   "verdict": verdict,
                   "frac_deviation_removed":
                       float(1 - abs(point - .5) / max(abs(uncond - .5), 1e-9))}
            out.append(row)
            print(f"seed={sd} tau={tau:<5} uncond={uncond:.4f} "
                  f"within={point:.4f} CI[{lo:.4f},{hi:.4f}] "
                  f"removed={row['frac_deviation_removed']*100:4.0f}%  {verdict}",
                  flush=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
