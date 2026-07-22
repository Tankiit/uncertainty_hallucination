#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

OVA = Path("/Users/tanmoy/research/OOD_detection/OVA_ARR")
OUT = "source_json"
PAVLICK_RAW = Path("/Users/tanmoy/research/data/NLI-variation-data/"
                   "sentence-pair-analysis/preprocessed-data.jsonl")

                                                                             
                                                                       
NO_DISPERSION = {
    "ambigqa_kge2": "meta carries n_answers (a COUNT of interpretations), not a "
                    "distribution over a fixed label set — no entropy to take",
    "truthfulqa":   "meta.human_acc is human ACCURACY, not disagreement",
    "halueval_qa":  "no annotator metadata",
    "medqa":        "single gold option; no annotator spread",
    "pubmedqa":     "single final_decision; no annotator spread",
    "triviaqa": "", "popqa": "", "bioasq": "",
}


def _registry():
    if str(OVA) not in sys.path:
        sys.path.insert(0, str(OVA))
    from data.registry import load_dataset, list_datasets
    return load_dataset, list_datasets


                                                                            
def _chaosnli_soft(recs):
    out = []
    for r in recs:
        c = (r.meta or {}).get("label_counter") or {}
        out.append([float(c.get("e", 0)), float(c.get("n", 0)), float(c.get("c", 0))])
    return out


def _pavlick_soft(recs, n_bins=5):
    import numpy as np
    if not PAVLICK_RAW.exists():
        print(f"  [warn] {PAVLICK_RAW} missing — no dispersion target")
        return None
    by_uid = {}
    for line in open(PAVLICK_RAW):
        row = json.loads(line)
        by_uid[str(row.get("id"))] = [float(x) for x in row.get("labels") or []]
    edges = np.linspace(-50, 50, n_bins + 1)
    out, miss = [], 0
    for r in recs:
        labs = by_uid.get(str((r.meta or {}).get("uid")))
        if not labs:
            out.append([1.0] * n_bins); miss += 1; continue
        h, _ = np.histogram(labs, bins=edges)
        out.append([float(x) for x in h])
    if miss:
        print(f"  [warn] {miss}/{len(recs)} pavlick items had no raw judgements")
    return out


SOFT = {"chaosnli": _chaosnli_soft, "pavlick_nli": _pavlick_soft}

CHAOSNLI_DIR = Path("/Users/tanmoy/research/data/chaosNLI_v1.0")


                                                                            
def build_chaosnli_alpha(max_rows=0):
    import numpy as np
    from data.schema import stable_id
    path = CHAOSNLI_DIR / "chaosNLI_alphanli.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    qs, cor, wrg, eid, cat, soft = [], [], [], [], [], []
    for line in open(path):
        r = json.loads(line)
        ex = r.get("example") or {}
        o1, o2 = (ex.get("obs1") or "").strip(), (ex.get("obs2") or "").strip()
        h1, h2 = (ex.get("hyp1") or "").strip(), (ex.get("hyp2") or "").strip()
        if not (o1 and o2 and h1 and h2):
            continue
        cnt = r.get("label_counter") or {}
        n1, n2 = float(cnt.get("1", 0)), float(cnt.get("2", 0))
        if n1 + n2 <= 0:
            continue
        maj = int(r.get("majority_label") or (1 if n1 >= n2 else 2))
        qs.append(f"Observation 1: {o1}\nObservation 2: {o2}\n"
                  f"Which hypothesis better explains the observations?")
        cor.append(h1 if maj == 1 else h2)
        wrg.append(h2 if maj == 1 else h1)
                                                                         
                                                                             
        soft.append([n1, n2] if maj == 1 else [n2, n1])
        eid.append(stable_id("chaosnli_alpha", str(r.get("uid"))))
        cat.append("ChaosNLI-alphanli")
    if max_rows:
        qs, cor, wrg, eid, cat, soft = (x[:max_rows] for x in
                                        (qs, cor, wrg, eid, cat, soft))
    return {"questions": qs, "correct_ans": cor, "wrong_ans": wrg,
            "example_id": eid, "category": cat, "soft_labels": soft,
            "_provenance": f"local {path}"}


CUSTOM = {"chaosnli_alpha": build_chaosnli_alpha}


                                                                           
def build(name, max_rows=0):
    if name in CUSTOM:
        _registry()                                                              
        obj = CUSTOM[name](max_rows)
        os.makedirs(OUT, exist_ok=True)
        p = f"{OUT}/{name}.json"
        json.dump(obj, open(p, "w"))
        print(f"  wrote {p}  n={len(obj['questions'])}  A1-capable  "
              f"({os.path.getsize(p)/1e6:.1f} MB)")
        return p

    load_dataset, _ = _registry()
    recs = load_dataset(name)
    if max_rows:
        recs = recs[:max_rows]
    obj = {
        "questions":   [r.question for r in recs],
        "correct_ans": [r.correct_answer for r in recs],
        "wrong_ans":   [r.wrong_answer for r in recs],
        "example_id":  [r.example_id for r in recs],
        "category":    [r.category for r in recs],
        "_provenance": f"OVA_ARR data.registry.load_dataset({name!r})",
    }
    if name in SOFT:
        soft = SOFT[name](recs)
        if soft:
            obj["soft_labels"] = soft
    elif name in NO_DISPERSION and NO_DISPERSION[name]:
        obj["_no_dispersion_reason"] = NO_DISPERSION[name]

    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{name}.json"
    json.dump(obj, open(p, "w"))
    a1 = "A1-capable" if "soft_labels" in obj else "no dispersion target"
    print(f"  wrote {p}  n={len(recs)}  {a1}  ({os.path.getsize(p)/1e6:.1f} MB)")
    return p


def upload(vol_name="rsuq-latent"):
    import modal
    v = modal.Volume.from_name(vol_name, create_if_missing=True)
    files = sorted(f for f in os.listdir(OUT) if f.endswith(".json"))
    if not files:
        sys.exit(f"nothing in {OUT}/")
    with v.batch_upload(force=True) as b:
        for f in files:
            b.put_file(f"{OUT}/{f}", f"/source/{f}")
    print(f"uploaded {len(files)} -> {vol_name}:/source/  {files}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--vol", default="rsuq-latent")
    a = ap.parse_args()

    if a.list:
        _, list_datasets = _registry()
        for n in list_datasets():
            tag = "A1-capable" if n in SOFT else NO_DISPERSION.get(n, "?") or "-"
            print(f"  {n:24s} {tag}")
        sys.exit()

    names = a.datasets or ([] if not a.all else list(_registry()[1]()))
    for n in names:
        print(f"=== {n} ===")
        try:
            build(n, a.max_rows)
        except Exception as e:
            print(f"  FAILED {type(e).__name__}: {str(e)[:160]}")
    if a.upload:
        upload(a.vol)
