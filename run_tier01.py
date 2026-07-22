#!/usr/bin/env python3
"""run_tier01.py — Tier 0 + Tier 1 of Priority Experiments.md.

Runs on the completed HaluEval cell (llama3_8b / halueval_qa) that already
exists on disk. Everything is scored through screen.py — THE PROTOCOL — so
the numbers here are directly comparable to run_repspace_deferral.py output.

  TIER 0 (prerequisites; each can invalidate downstream work)
    T0.1  rho(W, err | conf) per arm      — width vs supervised probe
    T0.2  focal-set size distribution     — is the cardinality channel alive?
    T0.3  geometric vs recon mass         — are two arms secretly one arm?

  TIER 1 (theory-testing; decides what the paper may claim)
    T1.1  A7: cardinality vs cardinality-blind functionals off the SAME m
    T1.2  A3: W vs permuted-W and moment-matched Gaussian
    T1.3  same-conf stratum: does W order correct-vs-wrong at matched conf?

Usage:
    python run_tier01.py --cache outputs/llama3_8b/halueval_qa/hidden_states.pt

Outputs results_tier01.json plus a human-readable summary on stdout.
"""
from __future__ import annotations
import argparse, json, time, warnings
import numpy as np

# THE PROTOCOL — imported, never re-implemented (see screen.py header).
from screen import (aurc, stc, compose_aurc_fixed, aurc_gap_bootstrap,
                    verdict_from_ci, partial_corr_W_given_conf,
                    single_split_indices, NOISE_FLOOR, N_BOOT)
from run_repspace_deferral import (load_cache, build_repspace_frame,
                                   mass_geometric, width_from_mass,
                                   train_mass_head)

warnings.filterwarnings("ignore")
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


# ------------------------------------------------------- scalar functionals
# All take the SAME mass matrix m (N, K). They differ ONLY in whether the
# focal-set cardinality |F_k| enters. That contrast is the A7 experiment.
def f_credal_width(m, frame):
    """USES cardinality: sum_k m_k (1 - 1/|F_k|)."""
    return width_from_mass(m, frame)


def f_mass_entropy(m, frame):
    """Cardinality-blind: Shannon entropy of the mass vector."""
    return -(m * np.log(np.clip(m, 1e-12, None))).sum(-1)


def f_one_minus_max(m, frame):
    """Cardinality-blind: 1 - max_k m_k."""
    return 1.0 - m.max(-1)


def f_gini(m, frame):
    """Cardinality-blind: 1 - sum_k m_k^2."""
    return 1.0 - (m ** 2).sum(-1)


FUNCTIONALS = {
    "credal_width (CARDINALITY)": f_credal_width,
    "mass_entropy (blind)":       f_mass_entropy,
    "one_minus_max (blind)":      f_one_minus_max,
    "gini (blind)":               f_gini,
}


def screen_signal(sig, conf, y, tr, te, seed, label):
    """Score one scalar signal through the frozen screen: does conf+sig beat
    conf alone on held-out AURC? Returns the standard arm dict."""
    a_conf, unc_conf = compose_aurc_fixed([conf[tr]], y[tr], [conf[te]], y[te])
    a_cs,   unc_cs   = compose_aurc_fixed([conf[tr], sig[tr]], y[tr],
                                          [conf[te], sig[te]], y[te])
    row = {"signal": label,
           "STC": stc(sig[te], y[te]),
           "partial_rho_given_conf": partial_corr_W_given_conf(
               sig[te], y[te].astype(float), conf[te]),
           "aurc_conf": a_conf,
           "aurc_conf_plus_sig": a_cs,
           "aurc_sig_alone": aurc(sig[te], y[te])}
    if unc_conf is None or unc_cs is None:
        row.update({"gap_mean": None, "gap_lo": None, "gap_hi": None,
                    "verdict": "NULL (train single-class)"})
    else:
        g, lo, hi = aurc_gap_bootstrap(unc_conf, unc_cs, y[te],
                                       B=N_BOOT, seed=seed)
        row.update({"gap_mean": g, "gap_lo": lo, "gap_hi": hi,
                    "verdict": verdict_from_ci(g, lo, hi),
                    "verdict_signed": signed_verdict(g, lo, hi)})
    return row


def signed_verdict(gap_mean, lo, hi, noise_floor=NOISE_FLOOR):
    """Adjunct to screen.verdict_from_ci, which only tests `lo > 0` and so
    labels a CI lying ENTIRELY BELOW zero as 'NULL (CI includes 0)'. That
    conflates 'no effect' with 'the signal actively hurts' — a distinction
    T1.1 depends on (a cardinality-blind functional that degrades AURC is not
    a tie with W). screen.py is frozen by its own header, so the finer label
    lives here instead. The protocol verdict is still reported verbatim.
    """
    if lo > 0:
        return ("HELPS" if gap_mean > noise_floor
                else "SIGNIFICANT-BUT-TINY")
    if hi < 0:
        return ("HURTS" if gap_mean < -noise_floor
                else "SIGNIFICANTLY-WORSE-BUT-TINY")
    return "NULL (CI spans 0)"


def boot_ci(vals, stat, B=2000, seed=0):
    """Nonparametric bootstrap CI of `stat` over items."""
    rng = np.random.default_rng(seed)
    n = len(vals[0])
    out = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        out[b] = stat(*[v[idx] for v in vals])
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return float(np.nanmean(out)), float(lo), float(hi)


# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache",
                    default="outputs/llama3_8b/halueval_qa/hidden_states.pt")
    ap.add_argument("--k", type=int, default=200, help="headline K")
    ap.add_argument("--k_sweep", default="50,100,200,400")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--out", default="results_tier01.json")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    k_sweep = [int(k) for k in args.k_sweep.split(",")]

    # ------------------------------------------------------------- load
    cells = load_cache(args.cache)
    (model_key, dataset_key), c = next(iter(cells.items()))
    h_pos, h_neg = c["h_pos"], c["h_neg"]
    N, d = h_pos.shape
    H_all = np.vstack([h_pos, h_neg])
    y = np.r_[np.zeros(N), np.ones(N)].astype(int)      # 1 = error (h_wrong)
    assert "lp_pos" in c, "cache has no logprob foil; conf would be a probe"
    conf = -np.r_[c["lp_pos"], c["lp_neg"]]             # higher = less confident
    log(f"cell=({model_key},{dataset_key}) N_pairs={N} H={H_all.shape} "
        f"conf=logprob-foil")

    R = {"cell": {"model": model_key, "dataset": dataset_key,
                  "n_pairs": int(N), "d_model": int(d),
                  "n_items": int(2 * N)},
         "config": {"headline_K": args.k, "k_sweep": k_sweep, "seeds": seeds,
                    "tau": args.tau, "B": N_BOOT, "noise_floor": NOISE_FLOOR,
                    "conf_foil": "negative generation logprob",
                    "split": "single 60/40 via screen.single_split_indices"}}

    # =================================================== T0.2 size distribution
    # Cheapest and most decisive prerequisite: if |F_k| does not vary, W is
    # constant and the whole DS framing is vacuous. Run this across the K sweep.
    log("=== T0.2  focal-set size distribution ===")
    t02 = {}
    frames = {}                       # (K, seed) -> frame, reused downstream
    for K in k_sweep:
        per_seed = []
        for sd in seeds:
            t = time.time()
            fr = build_repspace_frame(H_all, K, sd)
            frames[(K, sd)] = fr
            sz = fr["sizes"]
            wc = fr["width_coef"]
            per_seed.append({
                "seed": sd,
                "n_clusters_nonempty": int((sz > 0).sum()),
                "n_singletons": int((sz == 1).sum()),
                "size_min": float(sz.min()), "size_max": float(sz.max()),
                "size_median": float(np.median(sz)),
                "size_mean": float(sz.mean()), "size_std": float(sz.std()),
                "size_p05": float(np.percentile(sz, 5)),
                "size_p95": float(np.percentile(sz, 95)),
                "width_coef_min": float(wc.min()),
                "width_coef_max": float(wc.max()),
                "width_coef_std": float(wc.std()),
                "pts_per_cluster": float(2 * N / K),
                "underpowered_lt50_per_cluster": bool(2 * N / K < 50),
                "hist_counts": np.histogram(sz, bins=10)[0].tolist(),
                "hist_edges": [float(x) for x in np.histogram(sz, bins=10)[1]],
            })
            log(f"  K={K:4d} seed={sd}  {time.time()-t:5.1f}s  "
                f"sizes {sz.min():.0f}/{np.median(sz):.0f}/{sz.max():.0f} "
                f"(min/med/max)  singletons={int((sz==1).sum())}  "
                f"width_coef range [{wc.min():.4f},{wc.max():.4f}]")
        t02[str(K)] = per_seed
    R["T0.2_size_distribution"] = t02

    # ------------------------------------------- build arms at the headline K
    # An "arm" is a way of producing the mass vector m. All arms share the
    # frame, the split, and the conf foil, so they are directly comparable.
    log(f"=== building arms at headline K={args.k} ===")
    arms = {}          # (arm, seed) -> dict(m=..., tr=..., te=...)
    for sd in seeds:
        fr = frames[(args.k, sd)]
        tr, te = single_split_indices(2 * N, sd)
        t = time.time()
        m_geo = mass_geometric(H_all, fr, tau=args.tau)
        arms[("geometric", sd)] = {"m": m_geo, "frame": fr, "tr": tr, "te": te}
        for mode in ("unsupervised", "supervised"):
            head = train_mass_head(H_all[tr], fr, mode, y_tr=y[tr], seed=sd)
            arms[(f"trained_{mode}", sd)] = {"m": head(H_all), "frame": fr,
                                             "tr": tr, "te": te}
        log(f"  seed={sd} arms built in {time.time()-t:.1f}s")
    arm_names = ["geometric", "trained_unsupervised", "trained_supervised"]

    # ======================================= T0.1 partial correlation per arm
    # Is the arm's gain a genuine width result, or a supervised probe in
    # disguise? Computed on the TEST split only: the supervised head saw the
    # train labels, so train-split rho would be contaminated by construction.
    log("=== T0.1  rho(W, err | conf) per arm ===")
    t01 = {}
    for arm in arm_names:
        rows = []
        for sd in seeds:
            A = arms[(arm, sd)]
            te = A["te"]
            W = width_from_mass(A["m"], A["frame"])
            rho_mean, rho_lo, rho_hi = boot_ci(
                [W[te], y[te].astype(float), conf[te]],
                lambda w, e, cf: partial_corr_W_given_conf(w, e, cf),
                B=2000, seed=sd)
            raw = partial_corr_W_given_conf(W[te], y[te].astype(float), conf[te])
            rows.append({"seed": sd, "partial_rho": raw,
                         "boot_mean": rho_mean, "ci_lo": rho_lo,
                         "ci_hi": rho_hi,
                         "rho_W_err_marginal": float(np.corrcoef(W[te], y[te])[0, 1]),
                         "rho_W_conf": float(np.corrcoef(W[te], conf[te])[0, 1])})
            log(f"  {arm:22s} seed={sd}  rho={raw:+.4f} "
                f"CI[{rho_lo:+.4f},{rho_hi:+.4f}]  "
                f"rho(W,conf)={rows[-1]['rho_W_conf']:+.3f}")
        t01[arm] = rows
    R["T0.1_partial_corr_per_arm"] = t01

    # ================================== T0.3 geometric vs recon mass divergence
    # The unsupervised head regresses onto the geometric mass, so it IS the
    # reconstruction arm. If m_recon ~= m_geo the middle rung of A1 is vacuous.
    log("=== T0.3  geometric vs recon (unsupervised) mass divergence ===")
    t03 = []
    for sd in seeds:
        G = arms[("geometric", sd)]
        Rc = arms[("trained_unsupervised", sd)]
        te = G["te"]
        mg, mr = G["m"][te], Rc["m"][te]
        l1 = np.abs(mg - mr).sum(-1)          # per-item L1 over the simplex
        tv = 0.5 * l1                          # total variation distance
        Wg = width_from_mass(G["m"], G["frame"])[te]
        Wr = width_from_mass(Rc["m"], Rc["frame"])[te]
        row = {"seed": sd,
               "mean_abs_mass_diff_per_component": float(np.abs(mg - mr).mean()),
               "mean_L1_mass_diff": float(l1.mean()),
               "mean_total_variation": float(tv.mean()),
               "median_total_variation": float(np.median(tv)),
               "max_total_variation": float(tv.max()),
               "corr_W_geo_vs_W_recon": float(np.corrcoef(Wg, Wr)[0, 1]),
               "spearman_W_geo_vs_W_recon": float(
                   np.corrcoef(np.argsort(np.argsort(Wg)),
                               np.argsort(np.argsort(Wr)))[0, 1]),
               "argmax_agreement": float((mg.argmax(-1) == mr.argmax(-1)).mean())}
        t03.append(row)
        log(f"  seed={sd}  meanTV={row['mean_total_variation']:.4f}  "
            f"corr(W_geo,W_recon)={row['corr_W_geo_vs_W_recon']:+.4f}  "
            f"argmax agree={row['argmax_agreement']:.3f}")
    R["T0.3_geo_vs_recon"] = t03

    # ============================ T1.1 A7: cardinality vs cardinality-blind
    # The single most important theory experiment: all four scalars come off
    # the SAME m and differ only in whether |F_k| is used.
    log("=== T1.1  A7 cardinality vs cardinality-blind functionals ===")
    t11 = {}
    for arm in arm_names:
        t11[arm] = {}
        for label, fn in FUNCTIONALS.items():
            rows = []
            for sd in seeds:
                A = arms[(arm, sd)]
                sig = fn(A["m"], A["frame"])
                rows.append(screen_signal(sig, conf, y, A["tr"], A["te"],
                                          sd, label))
                r = rows[-1]
                log(f"  {arm:22s} {label:28s} seed={sd} "
                    f"gap={r['gap_mean']:+.4f} CI[{r['gap_lo']:+.4f},"
                    f"{r['gap_hi']:+.4f}] {r['verdict_signed']}")
            t11[arm][label] = rows
    R["T1.1_A7_cardinality"] = t11

    # ================================ T1.2 A3: signal integrity vs controls
    # Same screen, but W replaced by (i) a permutation of itself (same
    # marginal, destroyed item-alignment) and (ii) moment-matched Gaussian.
    log("=== T1.2  A3 signal integrity (W vs permuted / gaussian) ===")
    t12 = {}
    for arm in arm_names:
        t12[arm] = {}
        for sd in seeds:
            A = arms[(arm, sd)]
            W = width_from_mass(A["m"], A["frame"])
            rng = np.random.default_rng(1000 + sd)
            variants = {
                "W_true":     W,
                "W_permuted": rng.permutation(W),
                "W_gaussian": rng.normal(W.mean(), W.std() + 1e-12, size=W.shape),
            }
            for label, sig in variants.items():
                rows = t12[arm].setdefault(label, [])
                rows.append(screen_signal(sig, conf, y, A["tr"], A["te"],
                                          sd, label))
                r = rows[-1]
                log(f"  {arm:22s} {label:12s} seed={sd} "
                    f"gap={r['gap_mean']:+.4f} CI[{r['gap_lo']:+.4f},"
                    f"{r['gap_hi']:+.4f}] {r['verdict_signed']}")
    R["T1.2_A3_signal_integrity"] = t12

    # ================================== T1.3 same-conf stratum (paired form)
    # The cache is natively contrastive: question i yields (h_correct,
    # h_wrong) with logprobs for both. That gives an exact matched-confidence
    # design without epsilon-matching across unrelated items — restrict to
    # pairs whose two confidences are close, then ask whether W still orders
    # wrong above correct. Chance = 0.5.
    log("=== T1.3  same-conf stratum (within-question pairs) ===")
    conf_pos, conf_neg = conf[:N], conf[N:]
    dconf = np.abs(conf_pos - conf_neg)
    t13 = {}
    for arm in arm_names:
        t13[arm] = []
        for sd in seeds:
            A = arms[(arm, sd)]
            W = width_from_mass(A["m"], A["frame"])
            W_pos, W_neg = W[:N], W[N:]
            # restrict to test-split questions only (a question is a test
            # question if BOTH of its items are on the test side), so the
            # supervised arm cannot be scored on items it trained on.
            on_te = np.zeros(2 * N, bool); on_te[A["te"]] = True
            q_te = on_te[:N] & on_te[N:]
            bands = {}
            for q in (0.10, 0.25, 0.50, 1.00):
                thr = np.quantile(dconf[q_te], q)
                sel = q_te & (dconf <= thr)
                if sel.sum() < 30:
                    continue
                wp, wn, cp, cn = (W_pos[sel], W_neg[sel],
                                  conf_pos[sel], conf_neg[sel])
                w_disc = lambda a, b: float((b > a).mean())
                m_, lo_, hi_ = boot_ci([wp, wn], w_disc, B=2000, seed=sd)
                cm_, clo_, chi_ = boot_ci([cp, cn], w_disc, B=2000, seed=sd)
                bands[f"tightest_{int(q*100)}pct"] = {
                    "n_pairs": int(sel.sum()),
                    "max_abs_dconf": float(thr),
                    "P_W_wrong_gt_W_correct": w_disc(wp, wn),
                    "W_ci_lo": lo_, "W_ci_hi": hi_,
                    "W_above_chance": bool(lo_ > 0.5),
                    "P_conf_wrong_gt_conf_correct": w_disc(cp, cn),
                    "conf_ci_lo": clo_, "conf_ci_hi": chi_,
                }
                b = bands[f"tightest_{int(q*100)}pct"]
                log(f"  {arm:22s} seed={sd} band={q:4.0%} n={b['n_pairs']:5d} "
                    f"P(W_wrong>W_correct)={b['P_W_wrong_gt_W_correct']:.4f} "
                    f"CI[{lo_:.4f},{hi_:.4f}] "
                    f"(conf={b['P_conf_wrong_gt_conf_correct']:.4f})")
            t13[arm].append({"seed": sd, "bands": bands})
    R["T1.3_same_conf_stratum"] = t13

    R["runtime_seconds"] = time.time() - T0
    with open(args.out, "w") as f:
        json.dump(R, f, indent=2)
    log(f"wrote {args.out}  ({R['runtime_seconds']:.0f}s total)")


if __name__ == "__main__":
    main()
