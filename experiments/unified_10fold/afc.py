"""Train-only Adaptive Feature Conditioning (AFC) selectors."""
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from fkfp.core import compute_metrics, set_seed

from .common import DEV, _to_cpu_np

# ---------------------------------------------------------------------------
# AFC selectors: ORIGINAL (tail slice) vs PATCHED (leak-free stratified inner CV)
# ---------------------------------------------------------------------------
def afc_select_orig(model_fn, X_tr, Y_tr, X_va, Y_va, full_kwargs, seed=0):
    scores = {}
    for cond in ("ln", "fs", "raw"):
        kw = dict(full_kwargs, cond_mode=cond, ensemble_E=1)
        set_seed(seed)
        out = model_fn(X_tr, Y_tr, X_va, Y_va, **kw)
        m = compute_metrics(_to_cpu_np(out[0]), _to_cpu_np(Y_va))
        scores[cond] = float(m["auc"] + m["acc"])
    return max(scores, key=scores.get), scores


def afc_select_patched(model_fn, X_pool, Y_pool, full_kwargs, max_sub=2000, seed=42):
    """Parameter-free, strictly leak-free stratified inner-CV AFC selector.
    - Never reads X_test.
    - Falls back cleanly to 'raw' when total N < 20 or any class has < 2 samples
      (prevents degenerate single-class val slices in tiny few-shot pools).
    - Otherwise runs min(3, min_class_count)-fold stratified CV over {'ln','fs','raw'}.
    """
    N = X_pool.shape[0]
    y_cls = np.argmax(_to_cpu_np(Y_pool), axis=1)
    _, counts = np.unique(y_cls, return_counts=True)
    min_c = int(counts.min()) if len(counts) > 0 else 0
    n_classes = int(Y_pool.shape[1])
    if len(counts) < n_classes or N < 20 or min_c < 2:
        return "raw", {"fallback": "raw_small_pool", "N": int(N), "min_class_count": min_c}

    # Stratified subsample for fast AFC selection on very large datasets
    if N > max_sub:
        g = torch.Generator().manual_seed(seed)
        keep = []
        for c in range(n_classes):
            ic = torch.where(Y_pool[:, c] == 1)[0]
            k = max(2, int(round(max_sub * len(ic) / N)))
            k = min(k, len(ic))
            perm = torch.randperm(len(ic), generator=g)[:k]
            keep.append(ic[perm])
        idx = torch.cat(keep)
        Xs, Ys = X_pool[idx], Y_pool[idx]
        ys = np.argmax(_to_cpu_np(Ys), axis=1)
        _, counts_s = np.unique(ys, return_counts=True)
        min_c = int(counts_s.min())
    else:
        Xs, Ys, ys = X_pool, Y_pool, y_cls

    n_splits = min(3, min_c)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = {c: [] for c in ("ln", "fs", "raw")}
    for fi, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(ys)), ys)):
        Xtr, Ytr = Xs[tr_i].to(DEV), Ys[tr_i].to(DEV)
        Xva, Yva = Xs[va_i].to(DEV), Ys[va_i]
        for cond in ("ln", "fs", "raw"):
            kw = dict(full_kwargs, cond_mode=cond, ensemble_E=1)
            set_seed(seed + fi)
            try:
                out = model_fn(Xtr, Ytr, Xva, Yva, **kw)
                m = compute_metrics(_to_cpu_np(out[0]), _to_cpu_np(Yva))
                scores[cond].append(float(m["auc"] + m["acc"]))
            except Exception:
                scores[cond].append(0.0)
    mean_scores = {c: float(np.mean(v)) for c, v in scores.items()}
    best = max(mean_scores, key=mean_scores.get)
    meta = {
        "n_splits": int(n_splits),
        "N_used": int(Xs.shape[0]),
        "scores": mean_scores,
        "selected": best,
    }
    return best, meta


