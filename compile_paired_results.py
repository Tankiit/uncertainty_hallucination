#!/usr/bin/env python3
"""compile_paired_results.py — assemble the paired-contrastive sweeps into one
markdown report.

Reads the JSON dumps written by check_paired_width.py --out and renders the
tau / trim / K tables side by side, carrying the two controls through so the
marginal-vs-paired distinction stays visible in every table.

    python compile_paired_results.py > PAIRED_WIDTH_RESULTS.md
"""
from __future__ import annotations
import json, os
import numpy as np

CHANCE = 0.5


def load(path):
    return json.load(open(path)) if os.path.exists(path) else []


def sig(p):
    return "***" if p < 1e-10 else "**" if p < 1e-3 else "*" if p < 0.05 else "ns"


def row(r, keycols):
    """One result row: observed + both controls."""
    obs = r["p_hat"]
    brk = r.get("control_break", {}).get("p_hat", float("nan"))
    swp = r.get("control_swap", {}).get("p_hat", float("nan"))
    # how much of the effect survives breaking the pairing?
    d_obs, d_brk = CHANCE - obs, CHANCE - brk
    # ratio is meaningless when the observed effect is itself null — the
    # denominator is ~0 and the percentage explodes (or goes negative)
    share = (f"{d_brk / d_obs * 100:.0f}%"
             if r["binom_p"] < 0.05 and abs(d_obs) > 1e-3 else "n/a")
    return (f"| {keycols} | {obs:.4f} | [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] | "
            f"{sig(r['binom_p'])} | {brk:.4f} | {share} | {swp:.4f} | "
            f"{r['W_std']:.2e} |")


HEAD = ("| {k} | P(W_wrong>W_correct) | 95% CI | sig | break-pairing | "
        "marginal share | swap-labels | W std |")
RULE = "|---|---|---|---|---|---|---|---|"


def table(rows, keyname, keyfn):
    print(HEAD.format(k=keyname)); print(RULE)
    for r in rows:
        print(row(r, keyfn(r)))


def main():
    print("# Paired contrastive width — compiled results\n")
    print("Independent re-derivation (`check_paired_width.py`), sharing no code "
          "with `run_tier01.py` / `screen.py`. All 6,554 question pairs; the "
          "geometric arm trains nothing, so no split is needed.\n")
    print("**Null:** P(W_wrong > W_correct) = 0.500. Below 0.5 means width is "
          "*higher on the correct answer* — the opposite of the theory's "
          "prediction.\n")
    print("**`break-pairing`** shuffles the wrong-arm rows against the "
          "correct-arm rows: it preserves both marginal W distributions but "
          "destroys within-question matching. **`marginal share`** is how much "
          "of the deviation from chance survives that shuffle — near 100% means "
          "the effect is a pool-level marginal shift, not a paired effect.\n")
    print("**`swap-labels`** randomly reassigns which member of each pair is "
          "'correct'; it must land on 0.500 for the test to be calibrated.\n")

    tau = load("results_tau_sweep.json")
    if tau:
        print("\n## tau sweep (K=200, seed 0, one shared frame)\n")
        table(tau, "tau", lambda r: f"{r['tau']}")

    for f, lbl in [("results_trim_tau1.json", "tau=1.0"),
                   ("results_trim_tau2.json", "tau=2.0")]:
        t = load(f)
        if t:
            print(f"\n## trim sweep, {lbl} (K=200, seed 0, one shared frame)\n")
            print(f"Clusters with |F_k| < min_size are dropped and mass "
                  f"renormalised over the rest.\n")
            table(t, "min_size", lambda r: (f"{r['min_size']} "
                  f"({r['n_clusters_kept']}/{r['n_clusters_kept']+r['n_clusters_dropped']} "
                  f"clusters)"))

    ks = load("results_ksweep.json")
    if ks:
        print("\n## K sweep (tau=2.0, seeds 0/1/2)\n")
        for ms in sorted({r["min_size"] for r in ks}):
            sub = [r for r in ks if r["min_size"] == ms]
            print(f"\n**min_size = {ms}**\n")
            table(sub, "K (seed)", lambda r: f"{r['K']} (s{r['seed']})")
        # stability across seeds
        print("\n**seed stability** (does the sign hold?)\n")
        print("| K | min_size | mean P | sd across seeds | all below chance |")
        print("|---|---|---|---|---|")
        for K in sorted({r["K"] for r in ks}):
            for ms in sorted({r["min_size"] for r in ks}):
                sub = [r["p_hat"] for r in ks
                       if r["K"] == K and r["min_size"] == ms]
                if not sub:
                    continue
                print(f"| {K} | {ms} | {np.mean(sub):.4f} | {np.std(sub):.4f} | "
                      f"{'yes' if all(p < CHANCE for p in sub) else 'NO'} |")


if __name__ == "__main__":
    main()
