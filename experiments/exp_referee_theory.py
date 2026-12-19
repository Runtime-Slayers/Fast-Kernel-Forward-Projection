"""Referee-verification theory & diagnostic suite for FK-FP:
  1. Float64 vs Float32 Primal-Dual push-through precision verification.
  2. Network-level Streaming RLS test (Head-only exactness vs Layer-1 drift vs Batch).
  3. Proposition 2 Empirical Local Readout quality (artanh layer-wise test accuracy/AUC).
  4. GCV vs Held-out 20% validation penalty selection across MLP, 1D-CNN, and 2D-CNN.
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fkfp.core import (
    Conditioner,
    StreamingRLS,
    compute_metrics,
    concat_ones,
    dual_ridge_loocv,
    forward_adaptive,
    make_Q,
    make_U,
    primal_ridge_gcv,
    set_seed,
    solve_adaptive,
    synthesize_targets,
)
from fkfp.data import load_dataset
from fkfp.models import train_conv1d_fp, train_mlp_fp

OUT = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
os.makedirs(OUT, exist_ok=True)


def test_primal_dual_precision():
    """Compare float64 exact push-through vs float32 across N."""
    rows = []
    m = 1024
    for N in (16, 32, 64, 128, 256, 512, 1024, 2048):
        set_seed(0)
        A32 = torch.randn(N, m, dtype=torch.float32)
        Z32 = torch.randn(N, 64, dtype=torch.float32)
        A64, Z64 = A32.double(), Z32.double()

        t0 = time.perf_counter()
        sp32 = primal_ridge_gcv(A32, Z32, lam=1.0, auto=False)
        t_p32 = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sd32 = dual_ridge_loocv(A32, Z32, lam=1.0, kernel="linear", auto=False)
        t_d32 = (time.perf_counter() - t0) * 1000
        diff32 = float((sp32["W"] - sd32["W"]).abs().max().item())

        t0 = time.perf_counter()
        sp64 = primal_ridge_gcv(A64, Z64, lam=1.0, auto=False)
        t_p64 = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sd64 = dual_ridge_loocv(A64, Z64, lam=1.0, kernel="linear", auto=False)
        t_d64 = (time.perf_counter() - t0) * 1000
        diff64 = float((sp64["W"] - sd64["W"]).abs().max().item())

        rows.append({
            "N": N, "m": m,
            "primal_ms": t_p64, "dual_ms": t_d64,
            "speedup": t_p64 / max(t_d64, 1e-6),
            "diff_fp32": diff32, "diff_fp64": diff64,
        })
        print(f"[Primal-Dual] N={N:4d} fp32_diff={diff32:.2e} fp64_diff={diff64:.2e} speedup={t_p64/t_d64:.2f}x", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "theory_primal_dual_precision.csv"), index=False)


def test_network_rls_scope():
    """Quantify RLS exactness at single-layer, head-only network update, vs hidden-layer-1 update."""
    X_tv, Y_tv, X_te, Y_te, _ = load_dataset("FashionMNIST")
    set_seed(0)
    idx = torch.randperm(X_tv.shape[0])[:6000]
    X_tr, Y_tr = X_tv[idx], Y_tv[idx]
    n_init, n_stream = 5000, 1000
    hidden = (512, 512)

    def _fit_batch(Xtr, Ytr, lam=10.0):
        A, Ate = Xtr.double(), X_te.double()
        Y = Ytr.double()
        state = []
        for l, h in enumerate(hidden):
            cond = Conditioner("fs")
            cond.fit(A.float())
            Ah = cond(A.float()).double()
            Ateh = cond(Ate.float()).double()
            Q = make_Q(Ah.shape[1], h, orthogonal=True).double()
            U = make_U(Y.shape[1], h, gain=0.8, orthogonal=True).double()
            Zt = torch.tanh(Ah @ Q) + torch.tanh(Y @ U)
            rls = StreamingRLS.__new__(StreamingRLS)
            mu_a = Ah.mean(dim=0, keepdim=True)
            z_m = Zt.mean(dim=0, keepdim=True)
            Ac, Zc = Ah - mu_a, Zt - z_m
            G = Ac.T @ Ac + lam * torch.eye(Ac.shape[1], dtype=torch.float64)
            W = torch.linalg.solve(G, Ac.T @ Zc)
            Z = Ac @ W + z_m
            Zte = (Ateh - mu_a) @ W + z_m
            state.append({"cond": cond, "Q": Q, "U": U, "mu_a": mu_a, "z_m": z_m, "W": W, "G_inv": torch.linalg.inv(G)})
            A, Ate = torch.relu(Z), torch.relu(Zte)
        # Head
        cond_o = Conditioner("fs")
        cond_o.fit(A.float())
        Ao = cond_o(A.float()).double()
        Ateo = cond_o(Ate.float()).double()
        mu_o = Ao.mean(dim=0, keepdim=True)
        z_o = (2.0 * Y - 1.0).mean(dim=0, keepdim=True)
        Ao_c = Ao - mu_o
        G_o = Ao_c.T @ Ao_c + lam * torch.eye(Ao_c.shape[1], dtype=torch.float64)
        W_o = torch.linalg.solve(G_o, Ao_c.T @ ((2.0 * Y - 1.0) - z_o))
        logits_batch = (Ateo - mu_o) @ W_o + z_o
        return state, cond_o, mu_o, z_o, W_o, G_o, A, Ate, logits_batch

    # 1. Batch retrain on full 6000 samples (fixed seed projections for deterministic baseline)
    set_seed(123)
    st_full, _, _, _, W_o_full, _, _, _, l_full = _fit_batch(X_tr, Y_tr)

    # 2. Initial fit on 5000 samples with identical Q/U
    set_seed(123)
    st_init, cond_o_init, mu_o_init, z_o_init, W_o_init, G_o_init, A_init, Ate_init, l_init = _fit_batch(X_tr[:n_init], Y_tr[:n_init])

    # 3. Stream remaining 1000 samples into HEAD ONLY (upstream frozen features -> exact batch head retrain on frozen features)
    # Also compare exact single-layer RLS vs batch on the final head features of all 6000 samples
    P_head = torch.linalg.inv(G_o_init)
    W_head_rls = W_o_init.clone()
    # Pass new X_tr[5000:6000] through frozen hidden layers 1..2
    cur = X_tr[n_init:].double()
    for lp in st_init:
        ch = lp["cond"](cur.float()).double()
        cur = torch.relu((ch - lp["mu_a"]) @ lp["W"] + lp["z_m"])
    Ao_new = cond_o_init(cur.float()).double()
    Yo_new = 2.0 * Y_tr[n_init:].double() - 1.0
    for i in range(n_stream):
        a = (Ao_new[i:i + 1] - mu_o_init).squeeze(0)
        z = (Yo_new[i:i + 1] - z_o_init).squeeze(0)
        Pa = P_head @ a
        kg = Pa / (1.0 + float(a @ Pa))
        P_head = P_head - torch.outer(kg, Pa)
        W_head_rls = W_head_rls + torch.outer(kg, z - W_head_rls.T @ a)
    # Batch solve over ALL 6000 frozen head features with fixed mu_o_init/z_o_init
    A_all_frozen = torch.cat([A_init, cur], dim=0)
    Ao_all = cond_o_init(A_all_frozen.float()).double()
    Ac_all = Ao_all - mu_o_init
    Zc_all = (2.0 * Y_tr.double() - 1.0) - z_o_init
    W_head_batch_frozen = torch.linalg.solve(Ac_all.T @ Ac_all + 10.0 * torch.eye(Ac_all.shape[1], dtype=torch.float64), Ac_all.T @ Zc_all)
    head_rls_vs_batch_diff = float((W_head_rls - W_head_batch_frozen).abs().max().item())
    l_head_rls = (cond_o_init(Ate_init.float()).double() - mu_o_init) @ W_head_rls + z_o_init

    # 4. Stream Layer-1 ONLY via Sherman-Morrison while keeping Layer-2 & Head frozen (measures downstream drift)
    lp0 = st_init[0]
    P1 = lp0["G_inv"].clone()
    W1_rls = lp0["W"].clone()
    Ah1_new = lp0["cond"](X_tr[n_init:]).double()
    Zt1_new = torch.tanh(Ah1_new @ lp0["Q"]) + torch.tanh(Y_tr[n_init:].double() @ lp0["U"])
    for i in range(n_stream):
        a = (Ah1_new[i:i + 1] - lp0["mu_a"]).squeeze(0)
        z = (Zt1_new[i:i + 1] - lp0["z_m"]).squeeze(0)
        Pa = P1 @ a
        kg = Pa / (1.0 + float(a @ Pa))
        P1 = P1 - torch.outer(kg, Pa)
        W1_rls = W1_rls + torch.outer(kg, z - W1_rls.T @ a)
    # Forward test through updated W1_rls -> frozen W2 -> updated W_head_rls
    cur_te = torch.relu((st_init[0]["cond"](X_te).double() - st_init[0]["mu_a"]) @ W1_rls + st_init[0]["z_m"])
    cur_te = torch.relu((st_init[1]["cond"](cur_te.float()).double() - st_init[1]["mu_a"]) @ st_init[1]["W"] + st_init[1]["z_m"])
    l_l1_drift = (cond_o_init(cur_te.float()).double() - mu_o_init) @ W_head_rls + z_o_init

    res = {
        "n_init": n_init, "n_stream": n_stream,
        "head_only_rls_vs_batch_linf_fp64": head_rls_vs_batch_diff,
        "init_5k_acc": compute_metrics(l_init.numpy(), Y_te)["acc"] * 100,
        "head_rls_6k_acc": compute_metrics(l_head_rls.numpy(), Y_te)["acc"] * 100,
        "layer1_rls_frozen_downstream_acc": compute_metrics(l_l1_drift.numpy(), Y_te)["acc"] * 100,
        "full_batch_retrain_6k_acc": compute_metrics(l_full.numpy(), Y_te)["acc"] * 100,
        "layer1_drift_logit_linf": float((l_l1_drift - l_full).abs().max().item()),
    }
    print("[Network RLS]", res, flush=True)
    with open(os.path.join(OUT, "theory_network_rls.json"), "w") as f:
        json.dump(res, f, indent=2)


def test_local_readouts():
    """Proposition 2 empirical readout accuracy on FMNIST MLP (layers 1-3) and ECG5000 1D-CNN (blocks 1-4)."""
    rows = []
    # FMNIST MLP
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset("FashionMNIST")
    for fold in range(5):
        tr_m = folds != fold
        set_seed(fold)
        logits_b, _, ro_b = train_mlp_fp(X_tv[tr_m], Y_tv[tr_m], X_te, Y_te, method="base", return_readouts=False)
        logits_fk, _, ro_fk = train_mlp_fp(
            X_tv[tr_m], Y_tv[tr_m], X_te, Y_te, method="fk", cond_mode="fs",
            orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=1,
            seed=fold, return_readouts=True,
        )
        m_head = compute_metrics(logits_fk.numpy(), Y_te)
        for li, ro in enumerate(ro_fk, 1):
            ml = compute_metrics(ro.numpy(), Y_te)
            rows.append({"dataset": "FMNIST MLP", "fold": fold, "layer": f"Layer {li}",
                         "auc": ml["auc"] * 100, "acc": ml["acc"] * 100})
        rows.append({"dataset": "FMNIST MLP", "fold": fold, "layer": "Head",
                     "auc": m_head["auc"] * 100, "acc": m_head["acc"] * 100})

    # ECG5000 1D-CNN
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset("ECG5000")
    for fold in range(5):
        tr_m = folds != fold
        set_seed(fold)
        logits_fk, _, ro_fk = train_conv1d_fp(
            X_tv[tr_m], Y_tv[tr_m], X_te, Y_te, method="fk", hidden_dim=32, n_blocks=4,
            cond_mode="fs", orthogonal_qu=True, auto_layers=True, label_gain=None,
            ensemble_E=1, seed=fold, return_readouts=True,
        )
        for bi in (1, 3, 5, 7):  # end of blocks 1..4
            ml = compute_metrics(ro_fk[bi].numpy(), Y_te)
            rows.append({"dataset": "ECG5000 1D-CNN", "fold": fold, "layer": f"Block {(bi+1)//2}",
                         "auc": ml["auc"] * 100, "acc": ml["acc"] * 100})
        mh = compute_metrics(logits_fk.numpy(), Y_te)
        rows.append({"dataset": "ECG5000 1D-CNN", "fold": fold, "layer": "Head",
                     "auc": mh["auc"] * 100, "acc": mh["acc"] * 100})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "theory_local_readouts.csv"), index=False)
    print(df.groupby(["dataset", "layer"])[["auc", "acc"]].agg(["mean", "std"]), flush=True)


def test_gcv_vs_heldout():
    """Compare GCV vs fixed lam=10 vs held-out 20% validation selection across representative tasks."""
    rows = []
    # FMNIST MLP (12k deterministic split)
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset("FashionMNIST")
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(X_tv.shape[0], generator=g)[:12000]
        Xs, Ys = X_tv[idx], Y_tv[idx]
        # GCV
        set_seed(seed)
        l_gcv, _, _ = train_mlp_fp(Xs, Ys, X_te, Y_te, method="fk", cond_mode="fs",
                                   orthogonal_qu=True, auto_layers=True, label_gain=None, seed=seed)
        # Fixed lambda=10
        set_seed(seed)
        l_fix, _, _ = train_mlp_fp(Xs, Ys, X_te, Y_te, method="fk", cond_mode="fs",
                                   orthogonal_qu=True, auto_layers=False, reg_factor=10.0,
                                   label_gain=None, seed=seed)
        # Held-out val lambda (single global grid search on 80/20 train split, then refit on all 100% Xs)
        n_va = 2400
        best_l, best_sc = 10.0, -1.0
        for lc in (1e-3, 0.1, 1.0, 5.0, 10.0, 50.0, 200.0):
            set_seed(seed)
            lv, _, _ = train_mlp_fp(Xs[:-n_va], Ys[:-n_va], Xs[-n_va:], Ys[-n_va:], method="fk",
                                    cond_mode="fs", orthogonal_qu=True, auto_layers=False,
                                    reg_factor=lc, label_gain=None, seed=seed)
            mv = compute_metrics(lv.numpy(), Ys[-n_va:])
            if mv["auc"] + mv["acc"] > best_sc:
                best_sc, best_l = mv["auc"] + mv["acc"], lc
        set_seed(seed)
        l_val, _, _ = train_mlp_fp(Xs, Ys, X_te, Y_te, method="fk", cond_mode="fs",
                                   orthogonal_qu=True, auto_layers=False, reg_factor=best_l,
                                   label_gain=None, seed=seed)
        for tag, lgt in [("Fixed lam=10", l_fix), ("GCV (per-layer)", l_gcv), ("Held-out Val (global)", l_val)]:
            m = compute_metrics(lgt.numpy(), Y_te)
            rows.append({"dataset": "FMNIST-MLP(12k)", "seed": seed, "selector": tag,
                         "auc": m["auc"] * 100, "acc": m["acc"] * 100, "chosen_lam": best_l if "Val" in tag else None})

    # ECG5000 1D-CNN
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset("ECG5000")
    for fold in range(5):
        tr_m = folds != fold
        Xtr, Ytr = X_tv[tr_m], Y_tv[tr_m]
        set_seed(fold)
        l_gcv, _ = train_conv1d_fp(Xtr, Ytr, X_te, Y_te, method="fk", cond_mode="fs",
                                   orthogonal_qu=True, auto_layers=True, label_gain=None, seed=fold)
        set_seed(fold)
        l_fix, _ = train_conv1d_fp(Xtr, Ytr, X_te, Y_te, method="fk", cond_mode="fs",
                                   orthogonal_qu=True, auto_layers=False, reg_factor=10.0,
                                   label_gain=None, seed=fold)
        n_va = max(int(0.2 * Xtr.shape[0]), 20)
        best_l, best_sc = 10.0, -1.0
        for lc in (1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0):
            set_seed(fold)
            lv, _ = train_conv1d_fp(Xtr[:-n_va], Ytr[:-n_va], Xtr[-n_va:], Ytr[-n_va:],
                                    method="fk", cond_mode="fs", orthogonal_qu=True,
                                    auto_layers=False, reg_factor=lc, label_gain=None, seed=fold)
            mv = compute_metrics(lv.numpy(), Ytr[-n_va:])
            if mv["auc"] + mv["acc"] > best_sc:
                best_sc, best_l = mv["auc"] + mv["acc"], lc
        set_seed(fold)
        l_val, _ = train_conv1d_fp(Xtr, Ytr, X_te, Y_te, method="fk", cond_mode="fs",
                                   orthogonal_qu=True, auto_layers=False, reg_factor=best_l,
                                   label_gain=None, seed=fold)
        for tag, lgt in [("Fixed lam=10", l_fix), ("GCV (per-layer)", l_gcv), ("Held-out Val (global)", l_val)]:
            m = compute_metrics(lgt.numpy(), Y_te)
            rows.append({"dataset": "ECG5000 1D-CNN", "seed": fold, "selector": tag,
                         "auc": m["auc"] * 100, "acc": m["acc"] * 100, "chosen_lam": best_l if "Val" in tag else None})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "theory_gcv_vs_val.csv"), index=False)
    print(df.groupby(["dataset", "selector"])[["auc", "acc"]].agg(["mean", "std"]), flush=True)


if __name__ == "__main__":
    test_primal_dual_precision()
    test_network_rls_scope()
    test_local_readouts()
    test_gcv_vs_heldout()
