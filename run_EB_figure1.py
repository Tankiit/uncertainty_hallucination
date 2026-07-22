#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys, os
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rsuq"))

DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")

                                                                
PROBES = [
    ("bank",  "I sat by the edge of the river",
              "I deposited the cheque at the"),
    ("spring","The flowers all bloom in early",
              "The mattress is supported by each metal"),
    ("bark",  "The tall oak tree had rough",
              "The angry guard dog began to"),
    ("plant", "She gently watered the potted",
              "They built a large chemical"),
    ("match", "To light the candle he struck a",
              "Our team lost the championship"),
    ("court", "The medieval king summoned his royal",
              "They served an ace on the tennis"),
    ("seal",  "On the arctic ice slept a fat",
              "He stamped the letter with a wax"),
    ("rock",  "The climbers scaled the sheer granite",
              "The crowd loved the loud punk"),
]


@torch.inference_mode()
def fixed_W_and_turnover(model, tokenizer, frame, mass_head=None,
                         topk=10, pool="last4_mean"):
    from rsuq.core.beliefs import cluster_prob_mass
    from rsuq.core.signals import credal_width
    from rsuq.align import locate_word_positions
    model.eval()
    kappa, sizes = frame.kappa, frame.sizes
    rows = []
    for tok, ctxA, ctxB in PROBES:
        row = {"token": tok}
        tops = {}
        skip = False
        for tag, ctx in (("A", ctxA), ("B", ctxB)):
            full = ctx + " " + tok
            try:
                loc = locate_word_positions(tokenizer, full, tok, which="first")
            except ValueError:
                skip = True; break
            ids = loc["input_ids"].to(DEVICE)
            pos = max(loc["score_index"] - 1, 0)                             
            out = model(ids, output_hidden_states=(pool == "last4_mean"))
            logits = out.logits[0, pos]
            p = torch.softmax(logits, -1).cpu()
            if mass_head is None:
                m = cluster_prob_mass(p, kappa, frame.K)                   
            else:
                if pool == "last4_mean":
                    h = torch.stack(out.hidden_states[-4:], 0).mean(0)[0, pos]
                else:
                    h = out.hidden_states[-1][0, pos]
                m = mass_head.masses(h.to(DEVICE)).cpu()
            row[f"W_fixed_{tag}"] = float(credal_width(m, sizes))
            tops[tag] = set(logits.topk(topk).indices.cpu().tolist())
        if skip:
            continue
        a, b = tops["A"], tops["B"]
        row["competitor_jaccard"] = len(a & b)/len(a | b) if (a | b) else 1.0
        row["dW_fixed"] = abs(row["W_fixed_A"] - row["W_fixed_B"])
        row["W_ctx_A"] = None                                                 
        row["W_ctx_B"] = None
        row["dW_ctx"] = None
        rows.append(row)
    return rows


def summarise(rows):
    jac = np.array([r["competitor_jaccard"] for r in rows])
    dwf = np.array([r["dW_fixed"] for r in rows])
    out = {"n_probes": len(rows),
           "mean_competitor_jaccard": float(jac.mean()),
           "mean_dW_fixed": float(dwf.mean())}
                                                                       
                                                                             
    out["note"] = ("contextual-W column stubbed; fixed-W + turnover ready. "
                   "Fill dW_ctx from ContextFrame to complete the figure, then "
                   "add corr(1-jac, dW_ctx) and corr(1-jac, dW_fixed) here.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--frame", default="results_EA_frame.pt",
                    help="reuse the frame built by run_EA_gate.py")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rsuq.core.frame import FixedFrame

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if os.path.exists(args.frame):
        frame = FixedFrame.load(args.frame)
    else:
        frame = FixedFrame.from_model(model, K=args.k, pca_dim=args.pca)

    rows = fixed_W_and_turnover(model, tok, frame, mass_head=None)
    out = {"model": args.model, "rows": rows, "summary": summarise(rows)}
    print(json.dumps(out, indent=2))
    with open("results_EB_figure1.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nFixed-W + turnover computed. Contextual-W stubbed (needs E-C "
          "ContextFrame). Sanity: mean competitor Jaccard should be LOW "
          f"(got {out['summary']['mean_competitor_jaccard']:.3f}).")


if __name__ == "__main__":
    main()
