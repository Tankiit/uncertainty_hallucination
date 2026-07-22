#!/usr/bin/env python3
"""load_ensemble_lp.py — build the aligned_items dict for ensemble_credal_width.

Plain script, no Modal app. Reads the extraction cells from a local directory
(sync them once with:  modal volume get rsuq-latent /hf/cells ./cells) and
produces exactly what compute_ensemble_width() wants:

    item_id -> {"lp_correct": [M vals], "lp_wrong": [M vals], "models": [...]}

where M = number of models and each lp is the MEAN realised-token logprob of
that arm (length-normalized; matches analyse_hf.ensemble_disagreement / §7.2).

A1 (alignment) is CONFIRMED, not assumed: the {model}__{dataset} cells share an
item_id, and we align by the intersection. The run PRINTS the per-model counts
and the intersection size so the assumption is visible before you trust it.

    python load_ensemble_lp.py --cells_dir ./cells/hf/cells --dataset halueval_qa
    python load_ensemble_lp.py --cells_dir ./cells/hf/cells --dataset chaosnli \
        --models llama3_8b,mistral_7b,qwen2_5_7b --out ensemble_lp_chaosnli.json
"""
import argparse, json, glob, os
import numpy as np


def load_field(root, arm, field):
    """-> {item_id: np.array} for one (arm, logits-field) across all shards."""
    from safetensors.numpy import load_file
    out = {}
    for p in sorted(glob.glob(f"{root}/logits/shard-*.safetensors")):
        for k, v in load_file(p).items():
            i, a, f_ = k.split(".")
            if a == arm and f_ == field:
                out[int(i)] = np.asarray(v, dtype=np.float64)
    return out


def annotator_entropy(root):
    """soft-label -> Shannon entropy per item; None if the cell has no target."""
    import pandas as pd
    idx = pd.read_parquet(f"{root}/index.parquet")
    col = ("soft_labels" if "soft_labels" in idx.columns
           else "annotator_labels" if "annotator_labels" in idx.columns else None)
    if col is None:
        return None
    ent = {}
    for iid, raw in zip(idx.item_id, idx[col]):
        v = json.loads(raw) if isinstance(raw, str) else raw
        p = np.asarray(v, float).ravel()
        if col == "annotator_labels" and p.size and float(p.max()) == p.max().astype(int):
            lab = p.astype(int)
            if lab.min() >= 0 and lab.size > 1 and p.sum() != 1.0:
                p = np.bincount(lab, minlength=int(lab.max()) + 1).astype(float)
        p = p / max(p.sum(), 1e-12)
        ent[int(iid)] = float(-(p * np.log(np.clip(p, 1e-12, None))).sum())
    return ent


def ans_tok_lengths(root):
    """n_ans_tok_* from index.parquet if present (for the length-confound check)."""
    import pandas as pd
    idx = pd.read_parquet(f"{root}/index.parquet")
    cc = [c for c in idx.columns if "n_ans_tok" in c]
    if not cc:
        return None
    return {int(i): {c: (None if r[c] is None else float(r[c])) for c in cc}
            for i, r in zip(idx.item_id, idx.to_dict("records"))}


def build_aligned(cells_dir, dataset, models, reduce="mean"):
    red = np.mean if reduce == "mean" else np.sum
    per = {}
    for m in models:
        root = os.path.join(cells_dir, f"{m}__{dataset}")
        if not os.path.isdir(root):
            print(f"  MISSING cell dir {root} — skipping {m}")
            continue
        rc = load_field(root, "correct", "realised_logprob")
        rw = load_field(root, "wrong", "realised_logprob")
        ids = [i for i in (set(rc) & set(rw)) if np.size(rc[i]) and np.size(rw[i])]
        per[m] = {i: (float(red(rc[i])), float(red(rw[i]))) for i in ids}
    models = [m for m in models if m in per]
    if len(models) < 2:
        raise SystemExit(f"{dataset}: <2 models with data ({models}); no ensemble")

    common = sorted(set.intersection(*[set(per[m]) for m in models]))
    print(f"\n##### {dataset}  (reduce={reduce})")
    for m in models:
        print(f"  {m:12s}: {len(per[m]):5d} items with paired realised_logprob")
    print(f"  INTERSECTION shared across {len(models)} models: {len(common)} items")
    if not common:
        raise SystemExit("  A1 FAILS: no shared item_id — build alignment first")

    aligned = {i: {"lp_correct": [per[m][i][0] for m in models],
                   "lp_wrong":  [per[m][i][1] for m in models],
                   "models": models}
               for i in common}

    root0 = os.path.join(cells_dir, f"{models[0]}__{dataset}")
    ent = annotator_entropy(root0)
    ntok = ans_tok_lengths(root0)
    n_ent = 0
    for i in common:
        if ent is not None and i in ent:
            aligned[i]["annotator_entropy"] = ent[i]; n_ent += 1
        if ntok is not None and i in ntok:
            aligned[i]["ans_tok"] = ntok[i]
    print(f"  annotator_entropy: {n_ent}/{len(common)} items "
          f"({'DISPERSION target present' if n_ent else 'correctness cell, no dispersion target'})")
    print(f"  answer-token lengths: {'attached' if ntok else 'not in index.parquet'}")
    return aligned, models, common, bool(n_ent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells_dir", required=True,
                    help="dir holding {model}__{dataset}/ cells "
                         "(e.g. ./cells/hf/cells after `modal volume get`)")
    ap.add_argument("--dataset", default="halueval_qa")
    ap.add_argument("--models", default="llama3_8b,mistral_7b,qwen2_5_7b")
    ap.add_argument("--reduce", choices=["mean", "sum"], default="mean")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    aligned, models, common, has_disp = build_aligned(
        args.cells_dir, args.dataset, args.models.split(","), args.reduce)
    out = args.out or f"ensemble_lp_{args.dataset}.json"
    # keys -> str for JSON; load back with {int(k): v for k, v in ...}
    json.dump({str(k): v for k, v in aligned.items()}, open(out, "w"), indent=2)
    print(f"\nwrote {out}  ({len(common)} items, dispersion_target={has_disp})")


if __name__ == "__main__":
    main()
