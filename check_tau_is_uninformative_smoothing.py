#!/usr/bin/env python3
# check_tau_is_uninformative_smoothing.py
# Formalizes why raising tau can't be the fix: shows tau-induced spread
# is unconditional on input identity (same effect on every item), vs
# genuine spread (input-dependent). Reuses the existing tau-sweep frame.

import argparse
import numpy as np
from scipy import stats


def tau_smoothing_diagnostic(m_by_tau, item_ids):
    """
    m_by_tau: dict[tau] -> (n_items, K) mass matrix, from the existing
              tau-sweep run (already computed, just re-load).
    Tests: does raising tau change EVERY item's peakedness by roughly the
    same multiplicative amount (= pure smoothing, input-independent),
    or does it change peakedness differentially depending on the item
    (= tau is revealing something input-specific)?
    """
    taus = sorted(m_by_tau.keys())
    max_mass = {t: m_by_tau[t].max(axis=1) for t in taus}

    # if smoothing is uniform, log(max_mass) at different taus should be
    # near-perfectly rank-correlated (same ordering of items, just shifted)
    results = {}
    for i in range(1, len(taus)):
        t0, t1 = taus[i-1], taus[i]
        rho = stats.spearmanr(max_mass[t0], max_mass[t1])[0]
        results[(t0, t1)] = rho
    return results
    # DECISION: rho ~1.0 across all tau pairs -> confirms tau reorders
    # nothing, it's pure monotone smoothing, same item ranking throughout.
    # rho meaningfully < 1 somewhere -> tau IS revealing input-specific
    # structure at that transition; worth inspecting which items flip.


# ------------------------------------------------------------- frame + data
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
    ap.add_argument("--taus", type=float, nargs="+",
                    default=[0.1, 0.5, 1.0, 2.0, 10.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_tau_smoothing.json")
    args = ap.parse_args()

    import torch, json
    d = torch.load(args.cache, map_location="cpu", weights_only=False)
    hc = d["h_correct"].float().numpy().astype(np.float64)
    hw = d["h_wrong"].float().numpy().astype(np.float64)
    H = np.vstack([hc, hw])
    item_ids = np.arange(len(H))
    print(f"cache: {args.cache}   {len(H)} rows, K={args.k}, "
          f"taus={args.taus}\n")

    dump = []
    per_pair = {}
    for sd in args.seeds:
        centroids, sizes = fit_frame(H, args.k, sd)
        m_by_tau = {t: soft_mass(H, centroids, t) for t in args.taus}
        res = tau_smoothing_diagnostic(m_by_tau, item_ids)
        # also record how far the median max-mass itself moves, so a high rho
        # is not mistaken for "nothing changed" — the LEVEL shifts a lot even
        # though the ORDER does not.
        mm = {t: float(np.median(m_by_tau[t].max(1))) for t in args.taus}
        print(f"--- seed {sd} ---")
        print(f"  median max-mass by tau: " +
              "  ".join(f"{t}:{mm[t]:.3f}" for t in sorted(mm)))
        for (t0, t1), rho in res.items():
            print(f"  spearman(max_mass@{t0}, max_mass@{t1}) = {rho:.5f}")
            per_pair.setdefault((t0, t1), []).append(rho)
        dump.append({"seed": sd, "median_max_mass": mm,
                     "rho": {f"{a}->{b}": v for (a, b), v in res.items()}})
        print()

    print("===== averaged over seeds =====")
    for (t0, t1), vals in per_pair.items():
        v = np.array(vals)
        print(f"  rho(max_mass@{t0} , max_mass@{t1}) = {v.mean():.5f} "
              f"+/- {v.std():.5f}   (min {v.min():.5f})")
    json.dump(dump, open(args.out, "w"), indent=2, default=float)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
