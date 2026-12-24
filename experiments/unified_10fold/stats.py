"""Statistical testing utilities: paired t, exact Wilcoxon, Holm, BH-FDR, McNemar, per-class P/R/F1."""
import math
import numpy as np
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

from .common import _to_cpu_np

# ---------------------------------------------------------------------------
# Statistical helpers: paired t, exact Wilcoxon, Holm, BH-FDR, McNemar
# ---------------------------------------------------------------------------
def _stat_summary(vals):
    a = np.asarray(vals, dtype=float)
    n = len(a)
    mu = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(n, 1))
    ci95 = float(stats.t.ppf(0.975, df=max(n - 1, 1)) * se) if n > 1 else 0.0
    return mu, sd, ci95


def _paired_tests(a, b):
    """Exact two-sided paired t-test and Wilcoxon signed-rank test (a vs b)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    if len(a) < 2 or np.allclose(diff, 0.0):
        return 1.0, 1.0
    _, tp = stats.ttest_rel(a, b)
    tp = float(tp) if np.isfinite(tp) else 1.0
    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        return tp, 1.0
    try:
        # method='exact' guarantees exact 2/2^n floor when no ties/zeros
        _, wp = stats.wilcoxon(nonzero, zero_method="wilcox", method="exact")
    except Exception:
        try:
            _, wp = stats.wilcoxon(nonzero)
        except Exception:
            wp = tp
    wp = float(wp) if np.isfinite(wp) else 1.0
    return tp, wp


def _holm_adjust(pvals):
    """Step-down Holm-Bonferroni adjusted p-values (exact, monotone)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([])
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _bh_adjust(pvals):
    """Benjamini-Hochberg FDR q-values (monotone)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([])
    order = np.argsort(p)[::-1]
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for i, idx in enumerate(order):
        rank = m - i
        val = min(1.0, (m / rank) * p[idx])
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj


def _exact_mcnemar(logits_a, logits_b, y_onehot):
    """Exact two-sided binomial McNemar test on paired test predictions."""
    ya = np.argmax(_to_cpu_np(logits_a), axis=1)
    yb = np.argmax(_to_cpu_np(logits_b), axis=1)
    yt = np.argmax(_to_cpu_np(y_onehot), axis=1)
    ca = ya == yt
    cb = yb == yt
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        return n10, n01, 1.0
    p_val = float(stats.binomtest(k=n10, n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return n10, n01, p_val


def _per_class_rows(ds_label, method, logits, Y_te):
    logits_np = _to_cpu_np(logits)
    y_true = np.argmax(_to_cpu_np(Y_te), axis=1)
    y_pred = np.argmax(logits_np, axis=1)
    labels = list(range(Y_te.shape[1]))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    rows = []
    for c in labels:
        rows.append({
            "dataset": ds_label,
            "method": method,
            "class_idx": c,
            "support": int(sup[c]),
            "precision": float(p[c] * 100.0),
            "recall": float(r[c] * 100.0),
            "f1": float(f1[c] * 100.0),
        })
    return rows


