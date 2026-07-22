#!/usr/bin/env python3
"""compile_density.py — render results_density.json as the §1-§4 report.

    python compile_density.py > DENSITY_PAPER_RESULTS.md
"""
from __future__ import annotations
import json
import numpy as np

P = print


def agg(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None
         and not np.isnan(r[key])]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"),) * 2


def main(path="results_density.json"):
    R = json.load(open(path))
    c, cfg = R["cell"], R["config"]
    rows = R["main"]
    taus = cfg["taus"]

    P(f"# Density & Saturation paper — §1–§4 results\n")
    P(f"Cell: **{c['model']} / {c['dataset']}**, {c['n_pairs']} question pairs "
      f"({2*c['n_pairs']} items). K={cfg['K']}, seeds={cfg['seeds']}.\n")
    P(f"Statistic throughout: **{cfg['statistic']}** — the exact two-sample "
      f"Mann-Whitney AUC over all cross-pool pairs. θ = 0.5 is the null. "
      f"θ < 0.5 means the quantity is *larger on the correct pool*.\n")
    P("Per §2, framing is marginal (two-sample), not paired, and no single τ "
      "is treated as the headline — the sweep is the result.\n")

    # ------------------------------------------------------------------ §1
    P("\n## §1 — Mechanism\n")

    P("### R1 — Is W numerically a landing-cluster-size lookup?\n")
    P("`corr(W, 1 − 1/|F_argmax m|)`. The doc's threshold: > 0.95 means W *is* "
      "the size-only approximation.\n")
    P("| τ | Pearson r (mean±sd) | Spearman ρ | mean max_k m_k | W std | ≥0.95? |")
    P("|---|---|---|---|---|---|")
    for t in taus:
        sub = [r for r in rows if r["tau"] == t]
        p, ps = agg(sub, "R1_pearson_W_vs_coef_land")
        s, _ = agg(sub, "R1_spearman_W_vs_coef_land")
        mm, _ = agg(sub, "mean_max_mass")
        ws, _ = agg(sub, "W_std")
        P(f"| {t} | {p:.4f} ± {ps:.4f} | {s:.4f} | {mm:.4f} | {ws:.2e} | "
          f"{'**yes**' if p >= 0.95 else 'no'} |")

    P("\n### R2 — Does size alone reproduce the pool gap?\n")
    P("| τ | θ(size alone) | θ(W) | θ(W) 95% CI | same direction? |")
    P("|---|---|---|---|---|")
    for t in taus:
        sub = [r for r in rows if r["tau"] == t]
        sz, szs = agg(sub, "R2_auc_size_alone")
        w, _ = agg(sub, "R2_auc_W")
        ci = sub[0]["R2_auc_W_ci"]
        same = "yes" if (sz - 0.5) * (w - 0.5) > 0 else "NO"
        P(f"| {t} | {sz:.4f} ± {szs:.4f} | {w:.4f} | "
          f"[{ci[0]:.4f}, {ci[1]:.4f}] | {same} |")

    P("\n### R3 — Does the gap survive conditioning on size? **(decisive)**\n")
    P("Items stratified into deciles of landing-cluster size; θ recomputed "
      "within each stratum and pooled by stratum size.\n")
    P("| τ | θ(W) unconditional | θ(W) within size strata | deviation removed |")
    P("|---|---|---|---|")
    for t in taus:
        sub = [r for r in rows if r["tau"] == t]
        w, _ = agg(sub, "R2_auc_W")
        s, ssd = agg(sub, "R3_pooled_within_size_auc")
        d_un, d_st = abs(w - 0.5), abs(s - 0.5)
        removed = (1 - d_st / d_un) * 100 if d_un > 1e-6 else float("nan")
        P(f"| {t} | {w:.4f} | {s:.4f} ± {ssd:.4f} | {removed:.0f}% |")

    P("\n**Per-decile detail** (seed 0, all τ):\n")
    P("| τ | decile | size range | n corr | n wrong | θ |")
    P("|---|---|---|---|---|---|")
    for t in taus:
        sub = [r for r in rows if r["tau"] == t and r["seed"] == cfg["seeds"][0]]
        for st in sub[0]["R3_strata"]:
            P(f"| {t} | {st['decile']} | {st['size_lo']:.0f}–{st['size_hi']:.0f} "
              f"| {st['n_correct']} | {st['n_wrong']} | {st['auc']:.4f} |")

    P("\n### R4 — Density directly (kNN, no clustering intermediary)\n")
    for k, v in R["R4_knn_density"].items():
        P(f"- **{k}**: θ(dist_wrong > dist_correct) = **{v['auc_wrong_gt_correct']:.4f}** "
          f"CI[{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]  "
          f"(mean dist: correct {v['mean_correct']:.3f}, wrong {v['mean_wrong']:.3f})")
    P("\n`corr(W, −kNN₁₀)` per τ:\n")
    P("| τ | Pearson r (mean±sd) |")
    P("|---|---|")
    for t in taus:
        sub = [r for r in rows if r["tau"] == t]
        r_, rs = agg(sub, "R4_corr_W_vs_neg_knn10")
        P(f"| {t} | {r_:+.4f} ± {rs:.4f} |")

    # ------------------------------------------------------------------ §3A
    P("\n## §3A — Saturation of the standard coefficient\n")
    P("Analytic: `1 − 1/|F_k|` as a function of size.\n")
    P("| \\|F_k\\| | " + " | ".join(R["S3A_saturation_curve"].keys()) + " |")
    P("|---|" + "---|" * len(R["S3A_saturation_curve"]))
    P("| coefficient | " +
      " | ".join(f"{v:.4f}" for v in R["S3A_saturation_curve"].values()) + " |")
    P("\nEmpirically, on these frames:\n")
    P("| seed | sizes min/med/max | clusters \\|F\\|<10 | items landing \\|F\\|≥10 | ≥100 | median coef |")
    P("|---|---|---|---|---|---|")
    for sd, v in R["S3A_empirical_saturation"].items():
        mn, md, mx = v["sizes_min_med_max"]
        P(f"| {sd} | {mn:.0f} / {md:.0f} / {mx:.0f} | "
          f"{v['frac_clusters_size_lt_10']:.3f} | "
          f"{v['frac_items_land_size_ge_10']:.4f} | "
          f"{v['frac_items_land_size_ge_100']:.4f} | {v['coef_median']:.4f} |")

    # ------------------------------------------------------------------ §3B
    P("\n## §3B — Rescaled coefficients\n")
    P("Each is a different size→[0,1] map applied to the same mass. "
      "`θ within strata` repeats R3 for that variant: if a rescaling decouples "
      "from density, its within-stratum θ should move toward 0.5 less than the "
      "standard coefficient's does — or its unconditional θ should survive "
      "conditioning.\n")
    names = list(rows[0]["S3B_rescaled"].keys())
    P("| τ | variant | θ | θ within size strata | corr with landing coef | std |")
    P("|---|---|---|---|---|---|")
    for t in taus:
        sub = [r for r in rows if r["tau"] == t]
        w, _ = agg(sub, "R2_auc_W")
        s, _ = agg(sub, "R3_pooled_within_size_auc")
        P(f"| {t} | *standard 1−1/\\|F\\|* | {w:.4f} | {s:.4f} | — | "
          f"{agg(sub,'W_std')[0]:.2e} |")
        for n in names:
            a = float(np.mean([r["S3B_rescaled"][n]["auc"] for r in sub]))
            sa = float(np.mean([r["S3B_rescaled"][n]["auc_within_size_strata"]
                                for r in sub]))
            cc = float(np.mean([r["S3B_rescaled"][n]["corr_with_coef_land"]
                                for r in sub]))
            sd_ = float(np.mean([r["S3B_rescaled"][n]["std"] for r in sub]))
            P(f"| {t} | {n} | {a:.4f} | {sa:.4f} | {cc:.4f} | {sd_:.2e} |")

    # ------------------------------------------------------------------ §3D
    P("\n## §3D — Density-decoupled control (permuted cluster sizes)\n")
    P("Cluster→size correspondence is permuted, preserving the marginal "
      "distribution of coefficients but destroying the link between a cluster "
      "and its true size. If the pool gap is carried by *true* landing size, "
      "it must collapse to 0.5 here.\n")
    P("| τ | θ(W) | θ(W, permuted sizes) | deviation removed |")
    P("|---|---|---|---|")
    for t in taus:
        sub = [r for r in rows if r["tau"] == t]
        w, _ = agg(sub, "R2_auc_W")
        p_, _ = agg(sub, "S3D_auc_permuted_sizes")
        d_un, d_p = abs(w - 0.5), abs(p_ - 0.5)
        rem = (1 - d_p / d_un) * 100 if d_un > 1e-6 else float("nan")
        P(f"| {t} | {w:.4f} | {p_:.4f} | {rem:.0f}% |")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "results_density.json")
