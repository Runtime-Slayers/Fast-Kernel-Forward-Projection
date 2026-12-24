"""Stage 3: Strictly disjoint few-shot sweeps with inner-CV AFC and fair train-only tuned BP."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "unified_10fold"

from fkfp.baselines import Conv2dBP, ViTBP, bp_conv2d, bp_vit
from fkfp.core import compute_metrics, set_seed
from fkfp.data import load_dataset, subsample_dataset
from fkfp.models import train_conv2d_fp, train_vit_fp

from .afc import afc_select_orig, afc_select_patched
from .common import (
    CKPT_DIR,
    DEV,
    FEWSHOT_REPS,
    OUT_DIR,
    _load_prepared,
    _save_json,
    _sync,
    _to_cpu_np,
)

# ---------------------------------------------------------------------------
# Fair tuned BP baseline for few-shot (strictly train-only inner-val selection!)
# ---------------------------------------------------------------------------
def _train_bp_fs_single(model, X_tr, Y_tr, X_va, Y_va, X_te, lr, wd, weighted,
                        max_epochs=80, patience=15, augment=False, seed=0):
    set_seed(seed)
    model = model.to(DEV)
    Xt = X_tr.to(DEV).float()
    Yt = Y_tr.to(DEV).float()
    Xv = X_va.to(DEV).float()
    Yv = Y_va.to(DEV).float()
    Xe = X_te.to(DEV).float()

    N = Xt.shape[0]
    bs = min(max(4, N // 2), 16)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    if weighted:
        pos = Yt.sum(dim=0).clamp(min=1.0)
        neg = (Yt.shape[0] - pos).clamp(min=1.0)
        pw = (neg / pos).clamp(max=10.0)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        lossf = nn.BCEWithLogitsLoss()

    best_va, bad, best_state = float("inf"), 0, None
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(N, device=DEV)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb, yb = Xt[idx], Yt[idx]
            if xb.shape[0] < 2:
                continue
            if augment and xb.ndim == 4 and xb.shape[1] in (1, 3):
                # Mild random horizontal flip for 2D images (train only)
                fl = torch.rand(xb.shape[0], device=DEV) < 0.5
                if fl.any():
                    xb = xb.clone()
                    xb[fl] = torch.flip(xb[fl], dims=[-1])
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(Xv), Yv).item())
        if np.isfinite(vl) and vl < best_va - 1e-5:
            best_va, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_logits = model(Xv).detach().cpu()
        outs = []
        for s in range(0, Xe.shape[0], 256):
            outs.append(model(Xe[s:s + 256]).detach().cpu())
        te_logits = torch.cat(outs, dim=0)
    return va_logits, te_logits


def bp_fewshot_tuned(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, is_vit=False, hd=16,
                     ensemble_E=3, seed=0):
    """Fair tuned BP few-shot baseline: selects (lr, wd, weighted) strictly on (X_va, Y_va)."""
    if is_vit:
        _, H, W, C = X_tr.shape
        build = lambda: ViTBP(H, W, C, Y_tr.shape[1], patch_size=4, embed_dim=64,
                              num_heads=8, n_layers=4, mlp_dim=64)
        Xt, Xv, Xe = X_tr, X_va, X_te
        aug = False
    else:
        Xt = X_tr.permute(0, 3, 1, 2).contiguous()
        Xv = X_va.permute(0, 3, 1, 2).contiguous()
        Xe = X_te.permute(0, 3, 1, 2).contiguous()
        in_c = Xt.shape[1]
        n_cls = Y_tr.shape[1]
        build = lambda: Conv2dBP(in_c, n_cls, hidden_dim=hd, n_blocks=4)
        aug = True

    grid = [(lr, wd, w) for lr in (3e-4, 1e-3, 3e-3) for wd in (1e-4, 1e-3) for w in (False, True)]
    best_sc, best_cfg, best_l1 = -1.0, (1e-3, 1e-4, False), None
    _sync()
    t0 = time.perf_counter()
    for lr, wd, w in grid:
        va_l, te_l = _train_bp_fs_single(build(), Xt, Y_tr, Xv, Y_va, Xe,
                                         lr=lr, wd=wd, weighted=w, augment=aug, seed=seed)
        mv = compute_metrics(_to_cpu_np(va_l), _to_cpu_np(Y_va))
        sc = float(mv["auc"] + mv["acc"])
        if sc > best_sc:
            best_sc, best_cfg, best_l1 = sc, (lr, wd, w), te_l
    if ensemble_E == 1:
        _sync()
        return compute_metrics(_to_cpu_np(best_l1), _to_cpu_np(Y_te)), time.perf_counter() - t0, best_cfg

    lr, wd, w = best_cfg
    l_sum = best_l1.clone()
    for e in range(1, ensemble_E):
        _, te_l = _train_bp_fs_single(build(), Xt, Y_tr, Xv, Y_va, Xe,
                                      lr=lr, wd=wd, weighted=w, augment=aug,
                                      seed=seed * 100 + e)
        l_sum = l_sum + te_l
    _sync()
    return compute_metrics(_to_cpu_np(l_sum / ensemble_E), _to_cpu_np(Y_te)), time.perf_counter() - t0, best_cfg



# ---------------------------------------------------------------------------
# STAGE 3: Patched Leak-Free Few-Shot Suite + Tuned BP Baseline (Table 8)
# ---------------------------------------------------------------------------
def run_stage3_fewshot():
    print("\n" + "=" * 78)
    print(f"STAGE 3: FEW-SHOT (ORIG AFC vs PATCHED INNER-CV AFC + TUNED BP) | {FEWSHOT_REPS} DRAWS")
    print("=" * 78, flush=True)

    specs = {
        "cxr": ("CXR", "cxr", [5, 10, 20, 30, 50], 16, False, False),
        "oct": ("OCT", "oct", [5, 10, 20, 30, 50], 16, False, False),
        "cifar2": ("CIFAR2", "CIFAR10", [25, 50, 75, 100], 32, True, True),
        "breast": ("BreastMNIST", "breastmnist", [5, 10, 20, 40], 16, True, False),
        "pneumonia": ("PneumoniaMNIST", "pneumoniamnist", [5, 10, 20, 40], 16, True, False),
    }

    fs_afc_log = {}
    for ds_key, (ds_label, load_key, n_list, hd, pad, is_vit) in specs.items():
        ckpt_fs = os.path.join(OUT_DIR, f"s3_fewshot_{ds_key}.csv")
        if os.path.exists(ckpt_fs):
            print(f"[S3 SKIP - cached] {ds_label}", flush=True)
            continue

        X_tv, Y_tv, X_te, Y_te, folds = load_dataset(load_key)
        X_tv, Y_tv, X_te, Y_te = X_tv.float(), Y_tv.float(), X_te.float(), Y_te.float()
        if ds_key == "cifar2":
            s_tr = Y_tv[:, :2].any(dim=1)
            s_te = Y_te[:, :2].any(dim=1)
            X_tv, Y_tv, folds = X_tv[s_tr].contiguous(), Y_tv[s_tr][:, :2].contiguous(), folds[s_tr]
            X_te, Y_te = X_te[s_te].contiguous(), Y_te[s_te][:, :2].contiguous()

        tr0 = folds != 0
        X_pool, Y_pool = X_tv[tr0], Y_tv[tr0]
        X_te_d = X_te.to(DEV)
        y_te_np = _to_cpu_np(Y_te)
        rows = []
        fs_afc_log[ds_key] = {}

        for nc in n_list:
            # 1) Compare Original AFC vs. Patched Leak-Free Stratified Inner-CV AFC
            n_tr0 = max(round(nc * 0.8), 1)
            Xs_a, Ys_a = subsample_dataset(X_pool, Y_pool, max(n_tr0, 2), seed=1000 + nc)
            n_va_a = max(min(10, Xs_a.shape[0] // 4), 1)
            fn_fs = train_vit_fp if is_vit else train_conv2d_fp
            cfg_fs = dict(method="fk") if is_vit else dict(
                method="fk", hidden_dim=hd, n_blocks=4, pad=pad, reduce_factor=0.01,
                g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None,
            )
            try:
                orig_cond, orig_sc = afc_select_orig(
                    fn_fs, Xs_a[:-n_va_a].to(DEV), Ys_a[:-n_va_a].to(DEV),
                    Xs_a[-n_va_a:].to(DEV), Ys_a[-n_va_a:], cfg_fs, seed=0
                )
            except Exception:
                orig_cond, orig_sc = "ln", {"error": "fallback_ln"}

            patch_cond, patch_meta = afc_select_patched(fn_fs, Xs_a, Ys_a, cfg_fs, max_sub=1500, seed=42)
            fs_afc_log[ds_key][f"Nc={nc}"] = {
                "orig_cond": orig_cond, "orig_scores": orig_sc,
                "patched_cond": patch_cond, "patched_meta": patch_meta,
            }
            print(f"\n[S3 {ds_label} Nc={nc}] orig_AFC={orig_cond} -> patched_AFC={patch_cond} ({patch_meta})", flush=True)

            # 2) Pre-generate identical, strictly DISJOINT (tr, va) draws for ALL methods
            draws = []
            for rep in range(FEWSHOT_REPS):
                n_tr = max(round(nc * 0.8), 1)
                n_va = max(nc - n_tr, 1)
                g_draw = torch.Generator().manual_seed(1000 * rep + nc)
                tr_idxs, va_idxs = [], []
                for c in range(Y_pool.shape[1]):
                    ic = torch.where(Y_pool[:, c] == 1)[0]
                    perm = torch.randperm(len(ic), generator=g_draw)
                    need = min(n_tr + n_va, len(ic))
                    nt_c = min(n_tr, max(need - 1, 1))
                    tr_idxs.append(ic[perm[:nt_c]])
                    va_idxs.append(ic[perm[nt_c:need]])
                ti = torch.cat(tr_idxs)
                vi = torch.cat(va_idxs)
                draws.append((X_pool[ti].float(), Y_pool[ti].float(),
                              X_pool[vi].float(), Y_pool[vi].float()))

            for E_val in (1, 3):
                configs = [
                    ("RF", "rf", dict(ensemble_E=E_val)),
                    ("FP (Base)", "base", dict(ensemble_E=E_val)),
                    ("FK-FP Lin (Patched AFC)", "fk", dict(cond_mode=patch_cond, head_kernel="linear", ensemble_E=E_val)),
                    ("FK-FP RBF (Patched AFC)", "fk", dict(cond_mode=patch_cond, head_kernel="rbf", ensemble_E=E_val)),
                ]
                if orig_cond != patch_cond:
                    configs.extend([
                        ("FK-FP Lin (Orig AFC)", "fk", dict(cond_mode=orig_cond, head_kernel="linear", ensemble_E=E_val)),
                        ("FK-FP RBF (Orig AFC)", "fk", dict(cond_mode=orig_cond, head_kernel="rbf", ensemble_E=E_val)),
                    ])

                for m_name, meth, kw in configs:
                    if not is_vit and meth == "fk":
                        kw = dict(kw, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None)
                    aucs, accs = [], []
                    for rep, (Xs_tr, Ys_tr, Xs_va, Ys_va) in enumerate(draws):
                        Xs_all = torch.cat([Xs_tr, Xs_va], dim=0).to(DEV)
                        Ys_all = torch.cat([Ys_tr, Ys_va], dim=0).to(DEV)
                        set_seed(rep)
                        if is_vit:
                            l, dt = train_vit_fp(Xs_all, Ys_all, X_te_d, Y_te, method=meth, **kw)
                        else:
                            l, dt = train_conv2d_fp(Xs_all, Ys_all, X_te_d, Y_te, method=meth,
                                                    hidden_dim=hd, n_blocks=4, pad=pad,
                                                    reduce_factor=0.01, seed=rep, **kw)
                        mc = compute_metrics(_to_cpu_np(l), y_te_np)
                        aucs.append(mc["auc"] * 100.0)
                        accs.append(mc["acc"] * 100.0)
                        rows.append({
                            "dataset": ds_label, "n_sample": nc, "E": E_val, "method": m_name,
                            "afc_used": kw.get("cond_mode", "n/a"), "rep": rep,
                            "auc": mc["auc"] * 100.0, "acc": mc["acc"] * 100.0,
                            "f1": mc["f1"] * 100.0, "time_s": float(dt),
                        })
                    print(f"  E={E_val} {m_name:24s}: AUC={np.mean(aucs):5.2f}±{np.std(aucs):4.2f} | Acc={np.mean(accs):5.2f}", flush=True)

                # BP (Default, lr=1e-4) reference
                aucs_bd, accs_bd = [], []
                for rep, (Xs_tr, Ys_tr, Xs_va, Ys_va) in enumerate(draws):
                    if is_vit:
                        _, m_bp, dt_bp, _ = bp_vit(Xs_tr.to(DEV), Ys_tr.to(DEV), Xs_va.to(DEV), Ys_va.to(DEV),
                                                   X_te_d, Y_te, lr=1e-4, patience=10, max_epochs=60,
                                                   seed=rep, ensemble_E=E_val)
                    else:
                        _, m_bp, dt_bp, _ = bp_conv2d(Xs_tr.to(DEV), Ys_tr.to(DEV), Xs_va.to(DEV), Ys_va.to(DEV),
                                                      X_te_d, Y_te, hidden_dim=hd, lr=1e-4, patience=10,
                                                      max_epochs=60, seed=rep, channels_last=False, ensemble_E=E_val)
                    aucs_bd.append(m_bp["auc"] * 100.0)
                    accs_bd.append(m_bp["acc"] * 100.0)
                    rows.append({
                        "dataset": ds_label, "n_sample": nc, "E": E_val, "method": "BP (Default)",
                        "afc_used": "n/a", "rep": rep,
                        "auc": m_bp["auc"] * 100.0, "acc": m_bp["acc"] * 100.0,
                        "f1": m_bp["f1"] * 100.0, "time_s": float(dt_bp),
                    })
                print(f"  E={E_val} {'BP (Default)':24s}: AUC={np.mean(aucs_bd):5.2f}±{np.std(aucs_bd):4.2f} | Acc={np.mean(accs_bd):5.2f}", flush=True)

                # BP (Tuned, strict train-only inner-val grid + CosineAnnealing + aug)
                aucs_bt, accs_bt = [], []
                for rep, (Xs_tr, Ys_tr, Xs_va, Ys_va) in enumerate(draws):
                    m_bt, dt_bt, cfg_bt = bp_fewshot_tuned(
                        Xs_tr, Ys_tr, Xs_va, Ys_va, X_te, Y_te,
                        is_vit=is_vit, hd=hd, ensemble_E=E_val, seed=rep,
                    )
                    aucs_bt.append(m_bt["auc"] * 100.0)
                    accs_bt.append(m_bt["acc"] * 100.0)
                    rows.append({
                        "dataset": ds_label, "n_sample": nc, "E": E_val, "method": "BP (Tuned)",
                        "afc_used": str(cfg_bt), "rep": rep,
                        "auc": m_bt["auc"] * 100.0, "acc": m_bt["acc"] * 100.0,
                        "f1": m_bt["f1"] * 100.0, "time_s": float(dt_bt),
                    })
                print(f"  E={E_val} {'BP (Tuned)':24s}: AUC={np.mean(aucs_bt):5.2f}±{np.std(aucs_bt):4.2f} | Acc={np.mean(accs_bt):5.2f}", flush=True)
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()

        pd.DataFrame(rows).to_csv(ckpt_fs, index=False)

    _save_json(fs_afc_log, os.path.join(OUT_DIR, "s3_fewshot_afc_audit.json"))




if __name__ == "__main__":
    run_stage3_fewshot()
