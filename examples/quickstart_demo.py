"""Zero-setup quickstart demonstration of Fast-Kernel Forward Projection v2 (FK-FP v2).

Runs in ~3 seconds on any CPU laptop with no external dataset downloads required:
  1. Multi-class Digits recognition (sklearn.datasets.load_digits, 1797 samples x 64 features)
     comparing RF, FP (Base), FK-FP v1, FK-FP v2 (AFC + GCV/LOOCV + E=3), and BP (Adam).
  2. Small-sample Clinical Breast Cancer classification (load_breast_cancer, N < m regime)
     showcasing the Dual Kernel Ridge branch + exact local artanh readout.
  3. Streaming RLS verification against exact batch ridge solve.
"""
import os
import sys
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fkfp import (
    StreamingRLS,
    bp_mlp,
    compute_metrics,
    set_seed,
    train_mlp_fp,
)


def _to_onehot(y, n_classes):
    return torch.eye(n_classes, dtype=torch.float32)[torch.as_tensor(y, dtype=torch.long)]


def _afc_select_mlp(X_tr, Y_tr, seed=0):
    n_va = max(int(0.15 * X_tr.shape[0]), 20)
    X_sub, Y_sub = X_tr[:-n_va], Y_tr[:-n_va]
    X_val, Y_val = X_tr[-n_va:], Y_tr[-n_va:]
    scores = {}
    for cond in ("ln", "fs", "raw"):
        set_seed(seed)
        logits, _, _ = train_mlp_fp(
            X_sub, Y_sub, X_val, Y_val,
            method="fk", hidden_dims=(256, 256), cond_mode=cond,
            g="tanh", orthogonal_qu=True, auto_layers=True,
            label_gain=None, ensemble_E=1, seed=seed,
        )
        m = compute_metrics(logits, Y_val)
        scores[cond] = m["auc"] + m["acc"]
    return max(scores, key=scores.get), scores


def run_digits_benchmark():
    print("=" * 72)
    print("1. Multi-Class Handwritten Digits (1,797 samples, 64 features, 10 classes)")
    print("=" * 72)
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    X_tr_t, X_te_t = torch.from_numpy(X_tr), torch.from_numpy(X_te)
    Y_tr_t, Y_te_t = _to_onehot(y_tr, 10), _to_onehot(y_te, 10)

    best_cond, afc_scores = _afc_select_mlp(X_tr_t, Y_tr_t, seed=42)
    print(f"Train-only AFC selection -> '{best_cond}' (val scores: "
          + ", ".join(f"{k}={v:.3f}" for k, v in afc_scores.items()) + ")\n")

    configs = [
        ("RF", dict(method="rf", hidden_dims=(256, 256))),
        ("FP (Base)", dict(method="base", hidden_dims=(256, 256))),
        ("FK-FP v1 (LN)", dict(method="fk", hidden_dims=(256, 256), cond_mode="ln", g="tanh", label_gain=1.0)),
        ("FK-FP v2 (Ours)", dict(method="fk", hidden_dims=(256, 256), cond_mode=best_cond,
                                 g="tanh", orthogonal_qu=True, auto_layers=True,
                                 label_gain=None, ensemble_E=3, return_readouts=True)),
    ]

    print(f"{'Method':<18} | {'Test AUC (%)':>12} | {'Test Acc (%)':>12} | {'Train Time (s)':>14}")
    print("-" * 66)
    for name, kw in configs:
        set_seed(0)
        logits, dt, readouts = train_mlp_fp(X_tr_t, Y_tr_t, X_te_t, Y_te_t, **kw)
        m = compute_metrics(logits, Y_te_t)
        print(f"{name:<18} | {m['auc']*100:11.2f}% | {m['acc']*100:11.2f}% | {dt:13.3f}s")
        if readouts is not None:
            r_accs = [compute_metrics(ro, Y_te_t)["acc"] * 100 for ro in readouts]
            print(f"  -> Exact invertible artanh local readouts: Layer 1={r_accs[0]:.1f}%, Layer 2={r_accs[1]:.1f}%")

    # Backpropagation reference
    n_va = int(0.15 * X_tr_t.shape[0])
    set_seed(0)
    _, te_m, dt_bp, ep = bp_mlp(
        X_tr_t[:-n_va], Y_tr_t[:-n_va], X_tr_t[-n_va:], Y_tr_t[-n_va:],
        X_te_t, Y_te_t, hidden=(256, 256), max_epochs=30, seed=0,
    )
    print(f"{'BP (Adam ref.)':<18} | {te_m['auc']*100:11.2f}% | {te_m['acc']*100:11.2f}% | {dt_bp:13.3f}s")


def run_dual_fewshot_and_rls():
    print("\n" + "=" * 72)
    print("2. Sample-Scarce Clinical Regime (Breast Cancer, N=80 < width=256 Dual Kernel)")
    print("=" * 72)
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=80, stratify=y, random_state=7)
    mu, sd = X_tr.mean(axis=0, keepdims=True), X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr = ((X_tr - mu) / sd).astype(np.float32)
    X_te = ((X_te - mu) / sd).astype(np.float32)
    X_tr_t, X_te_t = torch.from_numpy(X_tr), torch.from_numpy(X_te)
    Y_tr_t, Y_te_t = _to_onehot(y_tr, 2), _to_onehot(y_te, 2)

    for label, kw in [
        ("FP (Base)", dict(method="base")),
        ("FK-FP v2 (Lin Dual)", dict(method="fk", cond_mode="fs", orthogonal_qu=True,
                                     auto_layers=True, head_kernel="linear", ensemble_E=3)),
        ("FK-FP v2 (RBF Dual)", dict(method="fk", cond_mode="fs", orthogonal_qu=True,
                                     auto_layers=True, head_kernel="rbf", ensemble_E=3)),
    ]:
        set_seed(0)
        logits, dt, _ = train_mlp_fp(X_tr_t, Y_tr_t, X_te_t, Y_te_t, hidden_dims=(256, 256), **kw)
        m = compute_metrics(logits, Y_te_t)
        print(f"  {label:<22} AUC={m['auc']*100:6.2f}%  Acc={m['acc']*100:6.2f}%  ({dt:.3f}s)")

    print("\n" + "=" * 72)
    print("3. Streaming Online RLS Verification (Sherman-Morrison vs Batch Ridge)")
    print("=" * 72)
    set_seed(0)
    A = torch.randn(100, 32)
    Z = torch.randn(100, 10)
    rls = StreamingRLS(A[:70], Z[:70], lam=1.0)
    for i in range(70, 100):
        rls.update(A[i], Z[i])
    A_c = A - rls.mu_a
    Z_c = Z - rls.z_mean
    W_batch = torch.linalg.solve(A_c.T @ A_c + 1.0 * torch.eye(32), A_c.T @ Z_c)
    diff = float((rls.W - W_batch).abs().max().item())
    print(f"  Streamed 30 incremental updates -> max |W_RLS - W_batch|_inf = {diff:.3e}")


if __name__ == "__main__":
    run_digits_benchmark()
    run_dual_fewshot_and_rls()
