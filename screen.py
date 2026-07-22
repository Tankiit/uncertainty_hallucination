
from __future__ import annotations
import numpy as np

                                                                               
NOISE_FLOOR = 0.02
N_BOOT      = 2000


                                                                        
def aurc(unc: np.ndarray, err: np.ndarray, n: int = 50) -> float:
    e = np.asarray(err)[np.argsort(unc)]
    m = len(e)
    cs = np.concatenate(([0.0], np.cumsum(e)))
    ks = np.maximum(1, (np.linspace(1, n, n) * m / n).astype(int))
    risks = cs[ks] / ks
    covs  = np.linspace(1 / n, 1, n)
    return float(np.trapezoid(risks, covs))


                                                                      
def stc(W: np.ndarray, err: np.ndarray) -> float:
    from scipy.stats import pointbiserialr
    return float(pointbiserialr(err, (W > np.median(W)).astype(float))[0])


                                                                      
def partial_corr_W_given_conf(W: np.ndarray, err: np.ndarray,
                              conf: np.ndarray) -> float:
    from scipy.stats import pearsonr
    def resid(a, b):
                                                             
        b1 = b - b.mean()
        coef = (a - a.mean()) @ b1 / (b1 @ b1 + 1e-12)
        return a - (a.mean() + coef * b1)
    rW  = resid(W,    conf)
    rE  = resid(err,  conf)
    return float(pearsonr(rW, rE)[0])


                                                                      
def compose_aurc_fixed(sigs_tr, y_tr, sigs_te, y_te):
    if len(set(np.asarray(y_tr).tolist())) < 2:
        return None, None
    from sklearn.linear_model import LogisticRegression
    Xtr = np.column_stack(sigs_tr)
    Xte = np.column_stack(sigs_te)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    lr  = LogisticRegression(max_iter=500).fit(Xtr, y_tr)
    unc = lr.predict_proba(Xte)[:, 1]
    return aurc(unc, y_te), unc


def aurc_gap_bootstrap(unc_conf_te: np.ndarray,
                       unc_confW_te: np.ndarray,
                       y_te: np.ndarray,
                       B: int = N_BOOT,
                       seed: int = 0):
    rng = np.random.default_rng(seed)
    y_te = np.asarray(y_te)
    n = len(y_te)
    gaps = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        a_conf  = aurc(unc_conf_te[idx],  y_te[idx])
        a_confW = aurc(unc_confW_te[idx], y_te[idx])
        gaps[b] = a_conf - a_confW
    lo, hi = np.nanpercentile(gaps, [2.5, 97.5])
    return float(np.nanmean(gaps)), float(lo), float(hi)


                                                                            
def verdict_from_ci(gap_mean: float, lo: float, hi: float,
                    noise_floor: float = NOISE_FLOOR) -> str:
    if lo > 0 and gap_mean > noise_floor:
        return "HELPS (CI>0 and > noise floor)"
    if lo > 0:
        return "SIGNIFICANT-BUT-TINY (CI>0 but < noise floor)"
    return "NULL (CI includes 0)"


def single_split_indices(n: int, seed: int, train_frac: float = 0.6
                         ) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    k = int(n * train_frac)
    return idx[:k], idx[k:]


                                                                                 
def assert_cell_ok(h: np.ndarray, conf: np.ndarray, err: np.ndarray) -> None:
    N = h.shape[0]
    assert h.ndim == 2, f"h must be (N, d), got shape {h.shape}"
    assert conf.shape == (N,), f"conf must be ({N},), got {conf.shape}"
    assert err.shape  == (N,), f"err must be ({N},), got {err.shape}"
    assert set(np.unique(err).tolist()) <= {0, 1}, "err must be binary"
    assert err.sum() > 0, "cell has no errors — AURC undefined"
    assert err.sum() < N, "cell is all errors — AURC undefined"
