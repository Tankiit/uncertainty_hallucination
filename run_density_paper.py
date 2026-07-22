#!/usr/bin/env python3
"""run_density_paper.py — Density_paper.md sections 1-4.

  §1  R1  is W numerically a landing-cluster-size lookup?
      R2  does size alone reproduce the pool gap?
      R3  does the gap survive conditioning on size?   <-- DECISIVE
      R4  density directly, via kNN distance (no clustering intermediary)
  §2  marginal (two-sample) framing throughout; full tau sweep, no headline tau
  §3  A saturation analysis   B rescaled coefficients
      C tau regime characterisation   D density-decoupled frames
  §4  drop list is editorial — nothing to compute

Everything is a MARGINAL two-sample comparison (break-pairing showed the
pairing is inert). The statistic is the Mann-Whitney AUC

    theta = P(X_wrong > X_correct) + 0.5 P(equal)

over ALL cross-pool pairs — the exact version of the doc's random-cross-pool
draw, with no sampling noise. theta = 0.5 is the null.

    python run_density_paper.py --k 200 --seeds 0,1,2
"""
from __future__ import annotations
import argparse, json, time
import numpy as np

T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


# ------------------------------------------------------------------ statistic
def auc(x_correct, x_wrong):
    """theta = P(x_wrong > x_correct) + 0.5 P(tie), via rank sums. Exactly the
    Mann-Whitney U statistic normalised to [0,1]; 0.5 = no separation."""
    n1, n2 = len(x_wrong), len(x_correct)
    if n1 == 0 or n2 == 0:
        return float("nan")
    r = np.concatenate([x_wrong, x_correct]).argsort().argsort().astype(float)
    # average ranks for ties
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([x_wrong, x_correct]))
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def auc_ci(x_correct, x_wrong, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    n1, n2 = len(x_wrong), len(x_correct)
    out = np.empty(B)
    for b in range(B):
        out[b] = auc(x_correct[rng.integers(0, n2, n2)],
                     x_wrong[rng.integers(0, n1, n1)])
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return auc(x_correct, x_wrong), float(lo), float(hi)


def split_pools(v, N):
    return v[:N], v[N:]


# --------------------------------------------------------------------- frames
def fit_frame(H, K, seed):
    from sklearn.cluster import KMeans
    km = KMeans(K, random_state=seed, n_init=5).fit(H)
    sizes = np.bincount(km.labels_, minlength=K).astype(float)
    return km.cluster_centers_, sizes, km.labels_


def masses(H, centroids, tau):
    from scipy.spatial.distance import cdist
    d = cdist(H, centroids)
    e = np.exp(-(d - d.min(-1, keepdims=True)) / tau)
    return e / e.sum(-1, keepdims=True)


# ------------------------------------------------------- coefficient variants
def coefs(sizes):
    """The standard coefficient plus the §3B rescalings. All are functions of
    |F_k| alone; they differ only in how they map size -> [0,1]."""
    s = np.maximum(sizes, 1.0)
    rank = np.argsort(np.argsort(s)).astype(float)
    return {
        "standard 1-1/|F|": 1.0 - 1.0 / s,
        "W_log":  np.log(s) / np.log(s.max()),
        "W_rank": rank / len(s),
        "W_norm": (s - s.min()) / max(s.max() - s.min(), 1e-12),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache",
                    default="outputs/llama3_8b/halueval_qa/hidden_states.pt")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--taus", default="0.1,0.5,1.0,2.0,10.0")
    ap.add_argument("--out", default="results_density.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    taus = [float(t) for t in args.taus.split(",")]

    import torch
    d = torch.load(args.cache, map_location="cpu", weights_only=False)
    hc = d["h_correct"].float().numpy().astype(np.float64)
    hw = d["h_wrong"].float().numpy().astype(np.float64)
    N = len(hc)
    H = np.vstack([hc, hw])
    log(f"cell={d.get('model_key')} / {d.get('dataset')}  N_pairs={N}  H={H.shape}")
    R = {"cell": {"model": str(d.get("model_key")), "dataset": str(d.get("dataset")),
                  "n_pairs": int(N)},
         "config": {"K": args.k, "seeds": seeds, "taus": taus,
                    "statistic": "Mann-Whitney AUC, theta=P(wrong>correct)"}}

    # ===================================================== R4 (frame-free) ===
    # Density without the clustering intermediary. Done once: independent of
    # K, seed and tau.
    log("=== R4  kNN density (frame-free) ===")
    from sklearn.neighbors import NearestNeighbors
    r4 = {}
    nn = NearestNeighbors(n_neighbors=51, algorithm="brute").fit(H)
    dist, _ = nn.kneighbors(H)
    for k in (10, 50):
        knn = dist[:, 1:k + 1].mean(1)          # exclude self
        c_, w_ = split_pools(knn, N)
        th, lo, hi = auc_ci(c_, w_)
        r4[f"knn{k}"] = {"auc_wrong_gt_correct": th, "ci": [lo, hi],
                         "mean_correct": float(c_.mean()),
                         "mean_wrong": float(w_.mean())}
        log(f"  kNN{k}: P(dist_wrong > dist_correct) = {th:.4f} "
            f"CI[{lo:.4f},{hi:.4f}]   mean corr={c_.mean():.3f} wrong={w_.mean():.3f}")
    R["R4_knn_density"] = r4
    knn10 = dist[:, 1:11].mean(1)

    # ===================================================== §3A saturation ====
    log("=== §3A  saturation of 1 - 1/|F_k| ===")
    tbl = {str(s): 1 - 1 / s for s in (2, 5, 10, 30, 100, 1000)}
    log("  coefficient by size: " +
        "  ".join(f"|F|={s}->{v:.4f}" for s, v in tbl.items()))
    R["S3A_saturation_curve"] = tbl

    per_seed_frames = {}
    sat = {}
    for sd in seeds:
        t = time.time()
        cent, sizes, labels = fit_frame(H, args.k, sd)
        per_seed_frames[sd] = (cent, sizes, labels)
        # fraction of ITEMS whose landing cluster is in the saturated regime,
        # and fraction of clusters
        land_sz = sizes[labels]
        sat[str(sd)] = {
            "frac_items_land_size_ge_10": float((land_sz >= 10).mean()),
            "frac_items_land_size_ge_30": float((land_sz >= 30).mean()),
            "frac_items_land_size_ge_100": float((land_sz >= 100).mean()),
            "frac_clusters_size_lt_10": float((sizes < 10).mean()),
            "coef_p05": float(np.percentile(1 - 1 / np.maximum(sizes, 1), 5)),
            "coef_median": float(np.median(1 - 1 / np.maximum(sizes, 1))),
            "sizes_min_med_max": [float(sizes.min()), float(np.median(sizes)),
                                  float(sizes.max())]}
        log(f"  seed={sd} ({time.time()-t:.0f}s) items landing in |F|>=10: "
            f"{sat[str(sd)]['frac_items_land_size_ge_10']:.4f}, >=100: "
            f"{sat[str(sd)]['frac_items_land_size_ge_100']:.4f}; "
            f"clusters with |F|<10: {sat[str(sd)]['frac_clusters_size_lt_10']:.4f}")
    R["S3A_empirical_saturation"] = sat

    # ============================================ R1 / R2 / R3 / §3B / §3D ===
    rows = []
    for sd in seeds:
        cent, sizes, labels = per_seed_frames[sd]
        CO = coefs(sizes)
        for tau in taus:
            m = masses(H, cent, tau)
            land = m.argmax(-1)                    # landing cluster
            land_sz = sizes[land]
            W = m @ CO["standard 1-1/|F|"]
            coef_land = CO["standard 1-1/|F|"][land]

            # ---- R1: is W a size lookup? ----
            from scipy.stats import pearsonr, spearmanr
            r1_p = float(pearsonr(W, coef_land)[0])
            r1_s = float(spearmanr(W, coef_land)[0])

            # ---- R2: does size alone reproduce the gap? ----
            c_sz, w_sz = split_pools(land_sz, N)
            th_sz = auc(c_sz, w_sz)                 # P(size_wrong > size_correct)
            c_W, w_W = split_pools(W, N)
            th_W, loW, hiW = auc_ci(c_W, w_W, seed=sd)

            # ---- R3: does the gap survive conditioning on size? ----
            # decile strata of landing-cluster size; within-stratum AUC of W
            qs = np.quantile(land_sz, np.linspace(0, 1, 11))
            qs[-1] += 1e-9
            strata, pooled_num, pooled_den = [], 0.0, 0.0
            for i in range(10):
                sel = (land_sz >= qs[i]) & (land_sz < qs[i + 1])
                cs, ws = sel[:N], sel[N:]
                if cs.sum() < 30 or ws.sum() < 30:
                    continue
                th_i = auc(W[:N][cs], W[N:][ws])
                wgt = cs.sum() + ws.sum()
                strata.append({"decile": i, "n_correct": int(cs.sum()),
                               "n_wrong": int(ws.sum()),
                               "size_lo": float(qs[i]), "size_hi": float(qs[i + 1]),
                               "auc": th_i})
                pooled_num += th_i * wgt
                pooled_den += wgt
            r3_pooled = pooled_num / pooled_den if pooled_den else float("nan")

            # ---- §3D: permuted-size control ----
            # Break the correspondence between a cluster and its true size,
            # keeping the marginal distribution of coefficients identical.
            # If the gap is carried by true landing size, it must vanish here.
            rng = np.random.default_rng(500 + sd)
            perm_coef = CO["standard 1-1/|F|"][rng.permutation(len(sizes))]
            W_perm = m @ perm_coef
            th_perm = auc(*split_pools(W_perm, N))

            # ---- §3B: rescaled coefficients ----
            resc = {}
            for name, cf in CO.items():
                if name == "standard 1-1/|F|":
                    continue
                Wr = m @ cf
                th_r = auc(*split_pools(Wr, N))
                # and the same size-conditioning test
                num = den = 0.0
                for i in range(10):
                    sel = (land_sz >= qs[i]) & (land_sz < qs[i + 1])
                    cs, ws = sel[:N], sel[N:]
                    if cs.sum() < 30 or ws.sum() < 30:
                        continue
                    num += auc(Wr[:N][cs], Wr[N:][ws]) * (cs.sum() + ws.sum())
                    den += cs.sum() + ws.sum()
                resc[name] = {"auc": th_r,
                              "auc_within_size_strata": num / den if den else float("nan"),
                              "corr_with_coef_land": float(pearsonr(Wr, cf[land])[0]),
                              "std": float(Wr.std())}

            # ---- R4 correlation at this tau ----
            r4_corr = float(pearsonr(W, -knn10)[0])

            row = {"seed": sd, "tau": tau,
                   "R1_pearson_W_vs_coef_land": r1_p,
                   "R1_spearman_W_vs_coef_land": r1_s,
                   "R2_auc_size_alone": th_sz,
                   "R2_auc_W": th_W, "R2_auc_W_ci": [loW, hiW],
                   "R3_pooled_within_size_auc": r3_pooled,
                   "R3_strata": strata,
                   "S3D_auc_permuted_sizes": th_perm,
                   "S3B_rescaled": resc,
                   "R4_corr_W_vs_neg_knn10": r4_corr,
                   "mean_max_mass": float(m.max(-1).mean()),
                   "W_std": float(W.std())}
            rows.append(row)
            log(f"  seed={sd} tau={tau:<5} R1 r={r1_p:.4f}  R2 size={th_sz:.4f} "
                f"W={th_W:.4f}  R3 within-strata={r3_pooled:.4f}  "
                f"permuted={th_perm:.4f}  R4 r={r4_corr:+.4f}")
    R["main"] = rows

    json.dump(R, open(args.out, "w"), indent=2, default=float)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
