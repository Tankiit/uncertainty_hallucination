#!/usr/bin/env python3
from __future__ import annotations
import os
import numpy as np

                                                                            
from run_repspace_deferral import (build_repspace_frame, mass_geometric,
                                    width_from_mass)
from screen import single_split_indices, partial_corr_W_given_conf

                                                                            
CACHE = "outputs/llama3_8b/halueval_qa/hidden_states.pt"
K = 200
TAU = 1.0
SEEDS = [0, 1, 2]
                                                                             
T01_RECORDED = {0: -0.0518, 1: -0.0952, 2: -0.0296}
LENGTH_MODE = "char"                                                    

                                                                     
                                                                          
                                                                        
                                                                             
                                              
FRAME_DIR = "frames_halueval_geo"


def build_or_load_frame(H_all, K, sd):
    os.makedirs(FRAME_DIR, exist_ok=True)
    p = os.path.join(FRAME_DIR, f"frame_K{K}_seed{sd}.npz")
    if os.path.exists(p):
        z = np.load(p)
        sizes = z["sizes"]
        return {"centroids": z["centroids"], "sizes": sizes,
                "width_coef": 1 - 1 / np.maximum(sizes, 1.0)}
    fr = build_repspace_frame(H_all, K, sd)
    np.savez(p, centroids=fr["centroids"], sizes=fr["sizes"])
    return fr


def load_cell(path):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    hc = d["h_correct"].float().numpy().astype(np.float64)
    hw = d["h_wrong"].float().numpy().astype(np.float64)
    lpc = d["lp_correct"].float().numpy().astype(np.float64)
    lpw = d["lp_wrong"].float().numpy().astype(np.float64)
    return hc, hw, lpc, lpw, list(d["correct_ans"]), list(d["wrong_ans"])


def response_length(correct_ans, wrong_ans, mode="char"):
    f = (lambda s: len(s)) if mode == "char" else (lambda s: len(s.split()))
    return np.array([f(x) for x in correct_ans] + [f(x) for x in wrong_ans],
                    dtype=np.float64)


def partial_corr_two(W, err, conf, length):
    from scipy.stats import pearsonr
    Z = np.column_stack([np.ones_like(conf), conf, length])

    def resid(a):
        beta, *_ = np.linalg.lstsq(Z, a, rcond=None)
        return a - Z @ beta

    return float(pearsonr(resid(W), resid(err))[0])


def main():
    hc, hw, lpc, lpw, ca, wa = load_cell(CACHE)
    N = len(hc)
    H_all = np.vstack([hc, hw])                                 
    y = np.r_[np.zeros(N), np.ones(N)]                                        
    conf = -np.r_[lpc, lpw]                                                         
    length = response_length(ca, wa, LENGTH_MODE)             

    print(f"cell = llama3_8b/halueval_qa  N_pairs={N}  rows={2*N}  "
          f"K={K} tau={TAU}  length={LENGTH_MODE}")
    print(f"r(err, length) over all rows = "
          f"{np.corrcoef(y, length)[0,1]:+.4f}  "
          f"(err is the arm label; length nearly copies it — see caveat)\n")

    c1, c3_conf, c3_both = [], [], []
    for sd in SEEDS:
        fr = build_or_load_frame(H_all, K, sd)
        m = mass_geometric(H_all, fr, tau=TAU)
        W = width_from_mass(m, fr)
        _, te = single_split_indices(2 * N, sd)                                     

                                                                              
                                                                               
                                                                             
                                                                                  
        rho_conf = partial_corr_W_given_conf(W[te], y[te], conf[te])
        if sd == 0:
            assert abs(rho_conf - T01_RECORDED[0]) < 5e-3, (
                f"seed 0 anchor broke: {rho_conf:+.4f} != {T01_RECORDED[0]:+.4f} "
                f"— structural config drift, STOP")

                                                                              
        r_wl = float(np.corrcoef(W, length)[0, 1])
                                                                              
        rho_both = partial_corr_two(W[te], y[te], conf[te], length[te])

        c1.append(r_wl); c3_conf.append(rho_conf); c3_both.append(rho_both)
        drift = "" if abs(rho_conf - T01_RECORDED[sd]) < 5e-3 else\
            f"  [frame-noise: recorded {T01_RECORDED[sd]:+.4f}]"
        print(f"seed {sd}:  r(W,length)={r_wl:+.4f}   "
              f"rho(W,err|conf)={rho_conf:+.4f}{drift}   "
              f"rho(W,err|conf,length)={rho_both:+.4f}")

    a = lambda v: (np.mean(v), np.std(v))
    rec = np.array(list(T01_RECORDED.values()))
    print(f"\nCheck 1  r(W, response_length)      = {a(c1)[0]:+.4f} +/- {a(c1)[1]:.4f}")
    print(f"Check 3  rho(W, err | conf)         = {a(c3_conf)[0]:+.4f} +/- {a(c3_conf)[1]:.4f}  "
          f"(recorded {rec.mean():+.4f} +/- {rec.std():.4f})")
    print(f"Check 3  rho(W, err | conf, length) = {a(c3_both)[0]:+.4f} +/- {a(c3_both)[1]:.4f}")
    print("\nInterpretation: err == arm label and length ~ arm, so controlling "
          "for length removes signal that is itself largely the label. A partial "
          "rho that collapses toward 0 means W's apparent error signal was "
          "length; one that survives means W separates arms beyond length.")


if __name__ == "__main__":
    main()
