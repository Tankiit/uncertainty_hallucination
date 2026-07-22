#!/usr/bin/env python3
"""summarise_tier01.py — render results_tier01.json as the decision tables
that Priority Experiments.md asks each experiment to produce.

Reports mean +/- across seeds, and for the gap-based experiments carries the
per-seed CI verdicts through so a result that is only significant on one seed
cannot masquerade as a stable effect.
"""
from __future__ import annotations
import json, sys
import numpy as np


def agg(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"),) * 2


def main(path="results_tier01.json"):
    R = json.load(open(path))
    c, cfg = R["cell"], R["config"]
    P = print
    P(f"# Tier 0 + Tier 1 — {c['model']} / {c['dataset']}")
    P(f"\n{c['n_pairs']} question pairs -> {c['n_items']} items, d={c['d_model']}. "
      f"Headline K={cfg['headline_K']}, seeds={cfg['seeds']}, B={cfg['B']}, "
      f"noise floor={cfg['noise_floor']}.")
    P(f"Confidence foil: {cfg['conf_foil']}. Split: {cfg['split']}.\n")

    # ---------------------------------------------------------------- T0.2
    P("## T0.2 — focal-set size distribution (is the cardinality channel alive?)\n")
    P("| K | pts/cluster | singletons | size min/med/max | width_coef range | width_coef std |")
    P("|---|---|---|---|---|---|")
    for K, rows in R["T0.2_size_distribution"].items():
        r = rows[0]
        sing = np.mean([x["n_singletons"] for x in rows])
        P(f"| {K} | {r['pts_per_cluster']:.0f}"
          f"{' ⚠' if r['underpowered_lt50_per_cluster'] else ''} | {sing:.1f} | "
          f"{r['size_min']:.0f} / {r['size_median']:.0f} / {r['size_max']:.0f} | "
          f"[{r['width_coef_min']:.4f}, {r['width_coef_max']:.4f}] | "
          f"{r['width_coef_std']:.4f} |")

    # ---------------------------------------------------------------- T0.1
    P("\n## T0.1 — rho(W, err | conf) per arm (width vs supervised probe)\n")
    P("| arm | partial rho (mean±sd) | 95% CI (seed 0) | rho(W,err) | rho(W,conf) |")
    P("|---|---|---|---|---|")
    for arm, rows in R["T0.1_partial_corr_per_arm"].items():
        m, s = agg(rows, "partial_rho")
        r0 = rows[0]
        mm, _ = agg(rows, "rho_W_err_marginal")
        mc, _ = agg(rows, "rho_W_conf")
        P(f"| {arm} | {m:+.4f} ± {s:.4f} | [{r0['ci_lo']:+.4f}, {r0['ci_hi']:+.4f}] "
          f"| {mm:+.4f} | {mc:+.4f} |")

    # ---------------------------------------------------------------- T0.3
    P("\n## T0.3 — geometric vs recon mass (are two arms secretly one arm?)\n")
    rows = R["T0.3_geo_vs_recon"]
    for k, lbl in [("mean_total_variation", "mean TV(m_geo, m_recon)"),
                   ("median_total_variation", "median TV"),
                   ("corr_W_geo_vs_W_recon", "corr(W_geo, W_recon)"),
                   ("argmax_agreement", "argmax cluster agreement")]:
        m, s = agg(rows, k)
        P(f"- **{lbl}**: {m:.4f} ± {s:.4f}")

    # ---------------------------------------------------------------- T1.1
    P("\n## T1.1 — A7: cardinality vs cardinality-blind functionals\n")
    P("All four scalars come off the SAME mass vector; only `credal_width` uses |F_k|.\n")
    for arm, fns in R["T1.1_A7_cardinality"].items():
        P(f"\n**arm: {arm}**\n")
        P("| functional | gap (mean±sd) | CI (seed 0) | verdicts across seeds |")
        P("|---|---|---|---|")
        for label, rows in fns.items():
            m, s = agg(rows, "gap_mean")
            r0 = rows[0]
            vs = ", ".join(sorted({r.get("verdict_signed", "?") for r in rows}))
            P(f"| {label} | {m:+.4f} ± {s:.4f} | "
              f"[{r0['gap_lo']:+.4f}, {r0['gap_hi']:+.4f}] | {vs} |")

    # ---------------------------------------------------------------- T1.2
    P("\n## T1.2 — A3: signal integrity (W vs permuted / moment-matched Gaussian)\n")
    for arm, vars_ in R["T1.2_A3_signal_integrity"].items():
        P(f"\n**arm: {arm}**\n")
        P("| variant | gap (mean±sd) | CI (seed 0) | verdicts across seeds |")
        P("|---|---|---|---|")
        for label, rows in vars_.items():
            m, s = agg(rows, "gap_mean")
            r0 = rows[0]
            vs = ", ".join(sorted({r.get("verdict_signed", "?") for r in rows}))
            P(f"| {label} | {m:+.4f} ± {s:.4f} | "
              f"[{r0['gap_lo']:+.4f}, {r0['gap_hi']:+.4f}] | {vs} |")

    # ---------------------------------------------------------------- T1.3
    P("\n## T1.3 — same-conf stratum: P(W_wrong > W_correct) at matched confidence\n")
    P("Chance = 0.500. `conf` column shows how well the logprob foil separates "
      "the same pairs (it collapses to chance as the band tightens, by construction).\n")
    P("| arm | band | n pairs | max |Δconf| | P(W_wrong>W_correct) | 95% CI | above chance | P(conf) |")
    P("|---|---|---|---|---|---|---|---|")
    for arm, seed_rows in R["T1.3_same_conf_stratum"].items():
        bands = {}
        for sr in seed_rows:
            for bname, b in sr["bands"].items():
                bands.setdefault(bname, []).append(b)
        for bname, bs in bands.items():
            m, s = agg(bs, "P_W_wrong_gt_W_correct")
            b0 = bs[0]
            nabove = sum(1 for b in bs if b["above_chance"])
            P(f"| {arm} | {bname} | {b0['n_pairs']} | {b0['max_abs_dconf']:.4f} | "
              f"{m:.4f} ± {s:.4f} | [{b0['W_ci_lo']:.4f}, {b0['W_ci_hi']:.4f}] | "
              f"{nabove}/{len(bs)} seeds | {b0['P_conf_wrong_gt_conf_correct']:.4f} |")

    P(f"\n_runtime {R['runtime_seconds']:.0f}s_")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_tier01.json")
