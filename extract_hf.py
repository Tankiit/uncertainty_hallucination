import modal, json, hashlib, time, os

app = modal.App("rsuq-extract-hf")
vol = modal.Volume.from_name("rsuq-latent", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch", "transformers", "accelerate", "safetensors",
                      "numpy", "pandas", "pyarrow", "huggingface_hub"))

MODELS = {
    "llama3_8b":  "meta-llama/Llama-3.1-8B-Instruct",
    "mistral_7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen2_5_7b": "Qwen/Qwen2.5-7B-Instruct",
}

                                                                             
                                                                           
DATASETS = {
                                                                            
                                                                          
                                                                         
    "chaosnli":       dict(kind="disagreement", licence="CC-BY-NC-4.0",
                           upstream="ChaosNLI SNLI+MNLI (Nie et al. 2020) — NON-COMMERCIAL"),
    "chaosnli_alpha": dict(kind="disagreement", licence="CC-BY-NC-4.0",
                           upstream="ChaosNLI-alphaNLI (Nie et al. 2020) over ART — NON-COMMERCIAL"),
    "pavlick_nli":  dict(kind="disagreement", licence="CC-BY-4.0",
                         upstream="Pavlick & Kwiatkowski 2019"),
                                                                               
                                                                               
                                                                              
                                                                
    "ambigqa_kge2": dict(kind="accuracy", licence="CC-BY-SA-3.0",
                         upstream="AmbigQA / NaturalQuestions (share-alike)"),
    "truthfulqa":   dict(kind="accuracy", licence="Apache-2.0",
                         upstream="TruthfulQA (Lin et al. 2022)"),
    "halueval_qa":  dict(kind="accuracy", licence="MIT",
                         upstream="HaluEval (Li et al. 2023)"),
    "medqa":        dict(kind="accuracy", licence="research-use-only",
                         upstream="MedQA/USMLE — CHECK TERMS before any text release"),
    "pubmedqa":     dict(kind="accuracy", licence="MIT-annotations",
                         upstream="PubMedQA; abstracts under PubMed terms"),
}

TIER_A_CELLS = [("llama3_8b", "chaosnli"), ("llama3_8b", "halueval_qa")]
SHARD = 500


def layer_set(n, mode):
    import numpy as np
    return {"all": list(range(n + 1)),
            "probe": sorted(set(np.linspace(0, n, 8).astype(int).tolist()))}[mode]


@app.function(image=image, gpu="A10G", volumes={"/vol": vol},
              timeout=60 * 60 * 6,
              secrets=[modal.Secret.from_name("huggingface")])
def extract(model: str, dataset: str, tier: str = "B",
            topk: int = 50, attn_topm: int = 32, limit: int = 0,
            resume: bool = True, dtype: str = "bf16"):
    import torch, numpy as np, pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.numpy import save_file

    t0 = time.time()
    spec = DATASETS[dataset]
    full = tier == "A"
    cell = f"{model}__{dataset}"
    root = f"/vol/hf/cells/{cell}"
    for sub in ("states", "logits", "attn"):
        os.makedirs(f"{root}/{sub}", exist_ok=True)

    with open(f"/vol/source/{dataset}.json") as f:
        D = json.load(f)
    Q, C, W = D["questions"], D.get("correct_ans"), D.get("wrong_ans")
    ann, soft = D.get("annotator_labels"), D.get("soft_labels")
    n = len(Q) if not limit else min(limit, len(Q))
    if spec["kind"] == "disagreement" and ann is None and soft is None:
        raise RuntimeError(f"{dataset}: disagreement cell without annotator labels")

    mid = MODELS[model]
    tok = AutoTokenizer.from_pretrained(mid)
                                                                              
                                                                             
                                                                             
                                                                            
                                                                             
                                                                          
    DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    net = AutoModelForCausalLM.from_pretrained(
        mid, torch_dtype=DT[dtype], device_map="cuda",
        attn_implementation="eager").eval()                                       
    L = net.config.num_hidden_layers
    keep = layer_set(L, "all" if full else "probe")
                                                                              
                                                                            
                                                                            
    attn_layers = [l for l in keep if l >= 1]

    json.dump({
        "cell": cell, "model_id": mid, "dataset": dataset,
        "kind": spec["kind"], "licence": spec["licence"],
        "upstream": spec["upstream"], "redistributes_text": False,
        "tier": tier, "dtype": dtype, "n_total_layers": L, "captured_layers": keep,
        "layer_semantics": "hidden_states index; 0 = embeddings",
        "attention_layers": attn_layers,
        "attention_semantics": "attn[i] is hidden layer attention_layers[i]; "
                               "hidden layer 0 has no attention row",
        "storage": "SPANS (n_ans_tok, d) fp16; poolings derived downstream",
        "attention": "head-averaged full rows" if full
                     else f"top-{attn_topm} attended positions",
        "topk": topk, "n_items": n, "tokenizer": tok.name_or_path,
        "sampling": "not captured (deferred; needs a second generation pass)",
        "code_sha1": hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, open(f"{root}/meta.json", "w"), indent=2)

    @torch.no_grad()
    def enc(q, ans):
        pid = tok(q, return_tensors="pt").input_ids.cuda()
        aid = tok(ans, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        o = net(torch.cat([pid, aid], 1), output_hidden_states=True,
                output_attentions=True)
        p, a = pid.shape[1], aid.shape[1]
                                                                               
                                                                              
                                                                               
                                                                              
                                                                              
        sl = slice(p - 1, p + a - 1) if a > 0 else slice(p - 1, p)
        lp = torch.log_softmax(o.logits[0, sl].float(), -1)
        tv, ti = lp.topk(topk, -1)
                                                                              
                                                                           
                                                                            
                                                                           
                                                                             
                                                                              
        A = torch.stack([o.attentions[l - 1][0].mean(0)[sl, :p]
                         for l in attn_layers])                                            
        if full:
            attn = A.half().cpu().numpy()
            attn_idx = None
        else:                                                                      
            v, ix = A.topk(min(attn_topm, p), dim=-1)
            attn, attn_idx = v.half().cpu().numpy(), ix.int().cpu().numpy()
        h = np.stack([o.hidden_states[l][0, sl].float().cpu().numpy() for l in keep])
        assert h.shape[1] > 0, f"empty span (a={a}, p={p}) — would store nothing"
                                                                             
                                                                             
                                                                  
        h = h.astype(np.float16)
        if not np.isfinite(h).all():
            bad = [keep[i] for i in range(len(keep)) if not np.isfinite(h[i]).all()]
            raise RuntimeError(
                f"non-finite hidden states at layers {bad} with dtype={dtype!r}. "
                f"Re-run with dtype='bf16' (fp16 overflows on some models).")
                                                                          
                                                                      
        realised = (lp.gather(1, aid[0].unsqueeze(1)).squeeze(1).float().cpu().numpy()
                    if a > 0 else np.zeros(0, dtype=np.float32))
        return dict(
            h=h,
            topk_logprobs=tv.half().cpu().numpy(), topk_ids=ti.int().cpu().numpy(),
            ans_ids=aid[0].int().cpu().numpy(), realised_logprob=realised,
            attn=attn, attn_idx=attn_idx, n_ans_tok=int(a), n_ctx=int(p))

    rows = []
    for s0 in range(0, n, SHARD):
        s1 = min(s0 + SHARD, n)
        sid = s0 // SHARD
        tgt = f"{root}/states/shard-{sid:05d}.safetensors"
        if resume and os.path.exists(tgt):
            print(f"skip shard {sid}", flush=True); continue

        st, lg, at = {}, {}, {}
        for i in range(s0, s1):
            arms = (("correct", C[i]), ("wrong", W[i])) if C is not None\
                   else (("main", ""),)
            ntok = {}
            for arm, ans in arms:
                r = enc(Q[i], ans)
                ntok[arm] = r["n_ans_tok"]
                st[f"{i}.{arm}.h"] = r["h"]                                  
                lg[f"{i}.{arm}.topk_logprobs"] = r["topk_logprobs"]
                lg[f"{i}.{arm}.topk_ids"] = r["topk_ids"]
                lg[f"{i}.{arm}.ans_ids"] = r["ans_ids"]
                lg[f"{i}.{arm}.realised_logprob"] = r["realised_logprob"]
                at[f"{i}.{arm}.attn"] = r["attn"]
                if r["attn_idx"] is not None:
                    at[f"{i}.{arm}.attn_idx"] = r["attn_idx"]
                                                                                  
                                                                                  
                                                                        
                                                                             
                                                                          
            row = dict(item_id=i, shard=sid, licence=spec["licence"],
                       n_ctx=r["n_ctx"],
                       **{f"n_ans_tok_{a}": v for a, v in ntok.items()})
            if C is not None:
                row["degenerate_first_token"] = bool(
                    st[f"{i}.correct.h"].shape[1] and
                    lg[f"{i}.correct.ans_ids"][0] == lg[f"{i}.wrong.ans_ids"][0])
                                                                     
            if soft is not None: row["soft_labels"] = json.dumps(soft[i])
            elif ann is not None: row["annotator_labels"] = json.dumps(ann[i])
            rows.append(row)
            if (i - s0 + 1) % 50 == 0:
                print(f"  {i-s0+1}/{s1-s0}  {(time.time()-t0)/(i-s0+1):.2f}s/item",
                      flush=True)

        save_file(st, tgt)
        save_file(lg, f"{root}/logits/shard-{sid:05d}.safetensors")
        save_file(at, f"{root}/attn/shard-{sid:05d}.safetensors")
        vol.commit()
        print(f"wrote shard {sid}", flush=True)

    pd.DataFrame(rows).to_parquet(f"{root}/index.parquet"); vol.commit()
    el = time.time() - t0
    gb = sum(os.path.getsize(os.path.join(dp, f))
             for sub in ("states", "logits", "attn")
             for dp, _, fs in os.walk(f"{root}/{sub}") for f in fs) / 1e9
    print(f"[done] {cell} tier={tier} n={n} {el/60:.1f}min "
          f"{gb:.2f}GB ${el/3600*1.10:.2f}")
    return dict(cell=cell, n=n, gb=gb, cost=el / 3600 * 1.10)


@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60 * 12)
def run_tier(tier: str = "B", models: str = "", datasets: str = "",
             dtype: str = "bf16"):
    if tier == "A":
        jobs = [(m, d, "A", 50, 32, 0, True, dtype) for m, d in TIER_A_CELLS]
    else:
        ms = models.split(",") if models else list(MODELS)
        ds = datasets.split(",") if datasets else list(DATASETS)
        jobs = [(m, d, "B", 50, 32, 0, True, dtype) for m in ms for d in ds]
    print(f"tier {tier}: {len(jobs)} cells")
    ok, fail, cost, gb = [], [], 0.0, 0.0
    for r in extract.starmap(jobs, return_exceptions=True):
        if isinstance(r, Exception): fail.append(r); print("FAIL:", r)
        else: ok.append(r); cost += r["cost"]; gb += r["gb"]
    print(f"{len(ok)}/{len(jobs)} ok  ${cost:.2f}  {gb:.1f}GB")


@app.function(image=image, gpu="A10G", volumes={"/vol": vol}, timeout=60 * 30,
              secrets=[modal.Secret.from_name("huggingface")])
def probe():
    return extract.local("llama3_8b", "chaosnli", tier="A", limit=200,
                         dtype="bf16")


@app.function(image=image, volumes={"/vol": vol}, timeout=60 * 60 * 4,
              secrets=[modal.Secret.from_name("huggingface")])
def push(repo: str, private: bool = False):
    from huggingface_hub import HfApi
    import pandas as pd, glob
    cells = []
    for mp in sorted(glob.glob("/vol/hf/cells/*/meta.json")):
        m = json.load(open(mp))
        gb = sum(os.path.getsize(os.path.join(dp, f))
                 for dp, _, fs in os.walk(os.path.dirname(mp)) for f in fs) / 1e9
        cells.append((m, gb))
    card = ["---", "license: other",
            "tags: [uncertainty-quantification, hidden-states, dempster-shafer]",
            "---", "", "# RSUQ Latent States", "",
            "Hidden-state spans, top-k logits, and attention from frozen LLMs.",
            "**No source text is redistributed** — measurements are keyed by",
            "`item_id`; use the loader to rejoin with the upstream dataset.", "",
            "## Cells", "",
            "| cell | kind | layers | items | GB | upstream licence |",
            "|---|---|---|---|---|---|"]
    for m, gb in cells:
        card.append(f"| `{m['cell']}` | {m['kind']} | {len(m['captured_layers'])} "
                    f"| {m['n_items']} | {gb:.1f} | {m['licence']} — {m['upstream']} |")
    card += ["", "## Licence", "",
             "Each cell inherits its upstream dataset's terms (column above).",
             "Cells marked `research-use-only` or share-alike carry additional",
             "obligations; check the upstream source before redistribution.", "",
             "## Not included", "",
             "- Source text (by design; use the loader)",
             "- Sampled continuations (deferred; needs a second generation pass)"]
    open("/vol/hf/README.md", "w").write("\n".join(card))
    HfApi().upload_folder(folder_path="/vol/hf", repo_id=repo,
                          repo_type="dataset", private=private)
    print(f"pushed to https://huggingface.co/datasets/{repo}")
