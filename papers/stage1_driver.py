
from __future__ import annotations
import numpy as np
import torch

                                                             
                                        
                                        
                                          
                                           

DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
K, SEEDS = 200, (0, 1, 2)


                                                                            
def lemma_q11_vertexwise(n_trials: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    for _ in range(n_trials):
        Kc = rng.integers(2, 6)
        sizes = rng.integers(1, 50, Kc).astype(float)
        m = rng.dirichlet(np.ones(Kc))
        W = m @ (1 - 1 / sizes)
        per_vertex = (m * (1 - 1 / sizes) + (sizes - 1) * m / sizes).sum() / 2
        assert np.isclose(W, per_vertex, atol=1e-12)
    return True


                                                                              
@torch.no_grad()
def experiment0_confusion_alignment(model, tokenizer, frame, texts,
                                    ks=(5, 10), max_positions: int = 20_000,
                                    n_baseline: int = 50, seed: int = 0):
    model.eval()
    kappa = frame.kappa
    rng = np.random.default_rng(seed)

    same_frac = {k: [] for k in ks}
    n = 0
    for text in texts:
        if n >= max_positions:
            break
        ids = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=256)["input_ids"].to(DEVICE)
        if ids.shape[1] < 16:
            continue
        logits = model(ids).logits[0]                               
        for k in ks:
            top = logits.topk(k, dim=-1).indices.cpu()              
            c = kappa[top]                                          
                                                                     
            eq = (c.unsqueeze(-1) == c.unsqueeze(-2)).float()
            pairs = (eq.sum((-1, -2)) - k) / (k * (k - 1))
            same_frac[k].extend(pairs.tolist())
        n += ids.shape[1]

                                                                          
    results = {}
    for k in ks:
        obs = float(np.mean(same_frac[k]))
                                                                             
                                                                               
        szs = frame.sizes.numpy()
        V = float(len(kappa))
        base_analytic = float((szs * (szs - 1)).sum() / (V * (V - 1)))
        ratio = obs / max(base_analytic, 1e-12)
                                                                               
        arr = np.array(same_frac[k])
        bci = np.quantile([arr[rng.integers(0, len(arr), len(arr))].mean()
                           for _ in range(1000)], [0.025, 0.975])
        results[k] = {"observed": obs, "baseline": base_analytic,
                      "ratio": ratio,
                      "obs_ci": [float(bci[0]), float(bci[1])],
                      "pass": bool(bci[0] > base_analytic)}
    results["verdict"] = ("PASS" if all(results[k]["pass"] for k in ks)
                          else "FAIL — frame foundation unsound; stop and "
                               "rethink the partition before anything else")
    return results


                                                                            
def experiment1_bag_matters(model, tokenizer, frame, texts,
                            Ns=(1, 4, 8, 16), kinds=("mc_dropout",),
                            n_examples: int = 4000, epochs: int = 3):
    raise NotImplementedError(
        "Wire: collect (bag_mean_state, kappa(gold)) pairs per (N, kind, "
        "seed) cell; reuse train.train_mass_head; report val CE per cell "
        "with bootstrap CI on CE(N=16) - CE(N=1). Cells: len(Ns) x "
        "len(kinds) x 3 seeds; ~minutes per cell on M2 at 4k examples.")


if __name__ == "__main__":
    assert lemma_q11_vertexwise()
    print("Q1.1 vertexwise lemma: pinned OK")
                                        
                                               
                                     
                                                              
