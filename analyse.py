"""analyse.py — consumes extract.py's volume. Run after extraction.

FOUR ANALYSES, in order of what they can establish
--------------------------------------------------
  A1  DISPERSION VALIDATION  (disagreement cells only)   <- the strongest
        Does W predict HUMAN annotator disagreement?
        Immune to the density confound: annotators cannot see your hidden
        states, so a W~entropy correlation cannot be explained by typicality.
        This is the experiment that tests what RSUQ actually claims.

  A2  LAYER SWEEP
        At which depth (if any) does W behave differently? v1 discarded the
        layer index so this was unanswerable. Spans across layers fix that.

  A3  DECODER-INDUCED FRAMES
        Focal sets from top-k token clusters instead of hidden-state KMeans.
        Small focal sets -> the cardinality coefficient has RANGE, which the
        saturation analysis says is the precondition W never had.

  A4  DENSITY CONTROLS
        Re-run the confound checks on every new construction. Any frame that
        reproduces the ~0.999 size-lookup correlation is measuring density
        again, whatever else changed.

    modal run analyse.py::dispersion --model llama3_8b --dataset chaosnli
    modal run analyse.py::layer_sweep --model llama3_8b --dataset chaosnli
    modal run analyse.py::decoder_frame --model llama3_8b --dataset halueval_qa
    modal run analyse.py::report
"""
import modal, json, os, glob

app = modal.App("rsuq-analyse")
vol = modal.Volume.from_name("rsuq-latent", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch", "numpy", "pandas", "pyarrow",
                      "scikit-learn", "scipy"))


# --------------------------------------------------------------- helpers
def _load(root, need_ann=False):
    """Stream shards -> list of records."""
    import torch
    out = []
    for p in sorted(glob.glob(f"{root}/items/*.pt")):
        for r in torch.load(p, weights_only=False):
            if need_ann and not ("annotator_labels" in r or "soft_labels" in r):
                continue
            out.append(r)
    return out


def _pool(span, scheme):
    import numpy as np
    return {"first": span[0], "last": span[-1],
            "span_mean": span.mean(0), "span_max": span.max(0)}[scheme]


def credal_width(m, sizes):
    import numpy as np
    return (m * (1.0 - 1.0 / np.asarray(sizes, float))).sum(-1)


def soft_mass(H, centroids, tau=1.0):
    import numpy as np
    from scipy.spatial.distance import cdist
    d = cdist(H, centroids)
    e = np.exp(-(d - d.min(-1, keepdims=True)) / tau)
    return e / e.sum(-1, keepdims=True)


def annotator_entropy(rec):
    """External dispersion target: entropy of the human label distribution."""
    import numpy as np
    if "soft_labels" in rec:
        p = np.asarray(rec["soft_labels"], float)
    else:
        lab = np.asarray(rec["annotator_labels"]).ravel()
        k = int(lab.max()) + 1
        p = np.bincount(lab, minlength=k).astype(float)
    p = p / max(p.sum(), 1e-12)
    return float(-(p * np.log(np.clip(p, 1e-12, None))).sum())


# ================================================================ A1
@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60)
def dispersion(model: str, dataset: str, scheme: str = "span_mean",
               layer: int = -1, K: int = 200, taus: str = "0.5,1,2",
               seeds: str = "0,1,2"):
    """A1 — does W predict HUMAN disagreement? The validation experiment.

    Reports Spearman rho(W, annotator_entropy) with bootstrap CI, and the same
    for cardinality-blind functionals so the DS channel is testable here too.
    """
    import numpy as np, pandas as pd
    from sklearn.cluster import KMeans
    from scipy.stats import spearmanr

    root = f"/vol/raw/{model}/{dataset}"
    meta = json.load(open(f"{root}/meta.json"))
    assert meta["has_dispersion_target"], f"{dataset} has no annotator labels"
    if layer < 0: layer = meta["n_total_layers"] + 1 + layer
    assert layer in meta["captured_layers"], meta["captured_layers"]

    recs = _load(root, need_ann=True)
    # For NLI-style cells the 'answer' arm may be absent; use the question-side
    # state if that is what was stored.
    arm = "correct" if "correct" in recs[0] else None
    H = np.stack([_pool(r[arm]["h"][layer].astype(np.float32), scheme)
                  if arm else r["h"][layer].astype(np.float32).mean(0)
                  for r in recs])
    ent = np.array([annotator_entropy(r) for r in recs])
    print(f"{len(recs)} items | H={H.shape} | annot-entropy "
          f"mean={ent.mean():.3f} std={ent.std():.3f} "
          f"(zero-variance target would be useless)")
    if ent.std() < 1e-6:
        raise RuntimeError("annotator entropy is constant — no dispersion target")

    rows = []
    for sd in [int(s) for s in seeds.split(",")]:
        km = KMeans(K, random_state=sd, n_init=4).fit(H)
        sizes = np.bincount(km.labels_, minlength=K).astype(float)
        sizes[sizes == 0] = 1
        for tau in [float(t) for t in taus.split(",")]:
            m = soft_mass(H, km.cluster_centers_, tau)
            sig = {
                "credal_width": credal_width(m, sizes),
                "mass_entropy": -(m * np.log(np.clip(m, 1e-12, None))).sum(-1),
                "one_minus_max": 1 - m.max(-1),
                "size_only": 1 - 1 / sizes[m.argmax(-1)],   # the density null
            }
            for name, s in sig.items():
                rho, p = spearmanr(s, ent)
                bs = [spearmanr(s[i], ent[i])[0] for i in
                      (np.random.default_rng(sd).integers(0, len(s), len(s))
                       for _ in range(500))]
                rows.append({"seed": sd, "tau": tau, "signal": name,
                             "spearman_rho": float(rho), "p": float(p),
                             "ci_lo": float(np.percentile(bs, 2.5)),
                             "ci_hi": float(np.percentile(bs, 97.5)),
                             "median_max_mass": float(np.median(m.max(-1)))})
                print(f"  seed={sd} tau={tau:4.1f} {name:14s} "
                      f"rho={rho:+.4f} CI[{rows[-1]['ci_lo']:+.4f},"
                      f"{rows[-1]['ci_hi']:+.4f}] p={p:.2e}")

    df = pd.DataFrame(rows)
    dst = f"/vol/derived/{model}/{dataset}"; os.makedirs(dst, exist_ok=True)
    df.to_parquet(f"{dst}/A1_dispersion_L{layer}_{scheme}.parquet"); vol.commit()

    cw = df[df.signal == "credal_width"].spearman_rho.mean()
    so = df[df.signal == "size_only"].spearman_rho.mean()
    print(f"\nVERDICT: credal_width rho={cw:+.4f} | size_only rho={so:+.4f}")
    print("  -> W beats the density null" if abs(cw) > abs(so) + 0.02
          else "  -> W does NOT beat the density null (still a size readout)")
    return df.to_dict("records")


# ================================================================ A2
@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60 * 2)
def layer_sweep(model: str, dataset: str, scheme: str = "span_mean",
                K: int = 200, tau: float = 1.0, seed: int = 0):
    """A2 — behaviour across depth. Unanswerable in v1 (layer index discarded)."""
    import numpy as np, pandas as pd
    from sklearn.cluster import KMeans
    from scipy.stats import spearmanr

    root = f"/vol/raw/{model}/{dataset}"
    meta = json.load(open(f"{root}/meta.json"))
    recs = _load(root)
    has_ann = meta["has_dispersion_target"]
    ent = np.array([annotator_entropy(r) for r in recs]) if has_ann else None
    paired = "correct" in recs[0]

    rows = []
    for L in meta["captured_layers"]:
        if paired:
            Hc = np.stack([_pool(r["correct"]["h"][L].astype(np.float32), scheme) for r in recs])
            Hw = np.stack([_pool(r["wrong"]["h"][L].astype(np.float32), scheme) for r in recs])
            H = np.vstack([Hc, Hw])
        else:
            H = np.stack([r["h"][L].astype(np.float32).mean(0) for r in recs])
        km = KMeans(K, random_state=seed, n_init=4).fit(H)
        sizes = np.bincount(km.labels_, minlength=K).astype(float); sizes[sizes == 0] = 1
        m = soft_mass(H, km.cluster_centers_, tau)
        Wv = credal_width(m, sizes)
        r = {"layer": L, "median_max_mass": float(np.median(m.max(-1))),
             "size_min": float(sizes.min()), "size_med": float(np.median(sizes)),
             "size_max": float(sizes.max()),
             # A4: is W just the size lookup at this layer?
             "corr_W_sizeonly": float(np.corrcoef(
                 Wv, 1 - 1 / sizes[m.argmax(-1)])[0, 1])}
        if paired:
            n = len(recs)
            r["theta_pool_gap"] = float((Wv[n:] > Wv[:n]).mean())
        if has_ann:
            r["rho_W_annotator_entropy"] = float(spearmanr(Wv[:len(ent)], ent)[0])
        rows.append(r)
        print(f"  L{L:2d} maxm={r['median_max_mass']:.3f} "
              f"corr_size={r['corr_W_sizeonly']:+.4f} "
              + (f"theta={r.get('theta_pool_gap',float('nan')):.4f} " if paired else "")
              + (f"rho_ann={r.get('rho_W_annotator_entropy',float('nan')):+.4f}" if has_ann else ""))

    df = pd.DataFrame(rows)
    dst = f"/vol/derived/{model}/{dataset}"; os.makedirs(dst, exist_ok=True)
    df.to_parquet(f"{dst}/A2_layer_sweep_{scheme}.parquet"); vol.commit()
    return df.to_dict("records")


# ================================================================ A3
@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60)
def decoder_frame(model: str, dataset: str, topk: int = 20, seed: int = 0):
    """A3 — focal sets from TOP-K TOKENS, not hidden-state clusters.

    The frame is induced by the model's own decision (which tokens compete),
    so focal sets are genuine alternatives AND small — the regime where
    1 - 1/|F_k| has dynamic range. This is the construction the saturation
    analysis predicts should work.

    Focal sets here: group the top-k tokens by surface-form equivalence
    (casing/whitespace/leading-space variants collapse to one alternative).
    """
    import numpy as np, pandas as pd
    from transformers import AutoTokenizer

    root = f"/vol/raw/{model}/{dataset}"
    meta = json.load(open(f"{root}/meta.json"))
    tok = AutoTokenizer.from_pretrained(meta["tokenizer"])
    recs = _load(root)
    paired = "correct" in recs[0]

    def norm(t):                      # surface-form equivalence class
        return tok.convert_ids_to_tokens(int(t)).lstrip("Ġ▁ ").lower()

    def frame_width(tk_ids, tk_lp):
        """Per position: group top-k into surface-form classes, mass = summed
        prob, |F_k| = class size. Returns mean width over answer positions."""
        ws = []
        for pos in range(tk_ids.shape[0]):
            ids, lp = tk_ids[pos][:topk], tk_lp[pos][:topk].astype(np.float64)
            p = np.exp(lp - lp.max()); p /= p.sum()
            cls = {}
            for i, t in enumerate(ids):
                cls.setdefault(norm(t), []).append(i)
            mass = np.array([p[ix].sum() for ix in cls.values()])
            size = np.array([len(ix) for ix in cls.values()], float)
            ws.append(float((mass * (1 - 1 / size)).sum()))
        return float(np.mean(ws)), float(np.mean([len(set(
            norm(t) for t in tk_ids[p][:topk])) for p in range(tk_ids.shape[0])]))

    rows = []
    for r in recs:
        e = {"item_id": r["item_id"]}
        for arm in (("correct", "wrong") if paired else ("h",)):
            W, nclass = frame_width(r[arm]["topk_ids"], r[arm]["topk_logprobs"])
            e[f"W_{arm}"] = W; e[f"nclass_{arm}"] = nclass
        rows.append(e)
    df = pd.DataFrame(rows)

    print(f"decoder-frame width: mean classes/position="
          f"{df.filter(like='nclass_').mean().mean():.1f} of top-{topk}")
    print(f"  -> focal sets are SMALL (the saturation precondition)")
    if paired:
        th = float((df.W_wrong > df.W_correct).mean())
        print(f"  theta P(W_wrong > W_correct) = {th:.4f}")
    dst = f"/vol/derived/{model}/{dataset}"; os.makedirs(dst, exist_ok=True)
    df.to_parquet(f"{dst}/A3_decoder_frame_k{topk}.parquet"); vol.commit()
    return df.head(20).to_dict("records")


# ================================================================ report
@app.function(image=image, volumes={"/vol": vol})
def report():
    import pandas as pd
    for p in sorted(glob.glob("/vol/derived/*/*/*.parquet")):
        print(f"\n=== {p} ===")
        print(pd.read_parquet(p).head(12).to_string(index=False))
