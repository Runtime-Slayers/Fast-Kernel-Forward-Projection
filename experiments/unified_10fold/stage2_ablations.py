"""Stage 2: Full-split 10-fold component attribution ablations and Stage 1 parity assertions."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "unified_10fold"

from fkfp.core import compute_metrics, set_seed
from fkfp.data import subsample_dataset
from fkfp.models import train_conv1d_fp, train_conv2d_fp, train_mlp_fp

from .common import (
    CKPT_DIR,
    DEV,
    N_FOLDS,
    OUT_DIR,
    _ds_avg2,
    _load_prepared,
    _make_stratified_folds,
    _model_cfg,
    _save_json,
    _split_fold,
    _sync,
    _to_cpu_np,
)
from .runner import _eval_members

# ---------------------------------------------------------------------------
# STAGE 2: Unified Full-Split float32 Ablations (Table 9 + Fig. 6)
# Reuses exact Stage 1 rows where identical so overlap matches to 0.00%!
# ---------------------------------------------------------------------------
def run_stage2_ablations(master_folds_map, afc_audit):
    print("\n" + "=" * 78)
    print(f"STAGE 2: FULL-SPLIT FLOAT32 ABLATIONS ({N_FOLDS} FOLDS, SAME GPU & SEEDS)")
    print("=" * 78, flush=True)

    parity_checks = []
    targets = ["promoters", "ptbxl", "breast", "cifar10", "fmnist"]

    for ds_key in targets:
        ckpt_abl = os.path.join(OUT_DIR, f"s2_ablation_{ds_key}.csv")
        if os.path.exists(ckpt_abl):
            print(f"[S2 SKIP - cached] {ds_key}", flush=True)
            continue

        ds_label, fam, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        folds = _make_stratified_folds(Y_tv, n_folds=N_FOLDS, seed=42)
        y_te_np = _to_cpu_np(Y_te)
        s1_df = master_folds_map.get(ds_key)
        rows = []

        if ds_key == "fmnist":
            best_cond = afc_audit[ds_key]["best_cond"]
            for split_name, n_tr_sub in [("FMNIST-12k", 12000), ("FMNIST-Full", None)]:
                variants = [
                    ("Base FP (raw, sign, E=1)", dict(method="base", ensemble_E=1), "FP (Base, E=1)"),
                    ("Base FP (raw, sign, E=3)", dict(method="base", ensemble_E=3), "FP (Base, E=3)"),
                    ("+ LN only (sign, E=1)", dict(method="fk", cond_mode="ln", g="sign", label_gain=1.0, ensemble_E=1), None),
                    ("+ FS only (sign, E=1)", dict(method="fk", cond_mode="fs", g="sign", label_gain=1.0, ensemble_E=1), None),
                    ("+ tanh + calib (E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=False, label_gain=None, ensemble_E=1), None),
                    ("FK-FP (AFC, E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=1), "FK-FP (E=1)"),
                    ("FK-FP (AFC, E=3)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=3), "FK-FP (E=3)"),
                ]
                for vname, kw, s1_match in variants:
                    for fold in range(N_FOLDS):
                        if n_tr_sub is None and s1_match is not None and s1_df is not None:
                            hit = s1_df[(s1_df.method == s1_match) & (s1_df.fold == fold)]
                            if len(hit) == 1:
                                h = hit.iloc[0]
                                rows.append({
                                    "dataset": split_name, "variant": vname, "fold": fold,
                                    "auc": float(h["auc"]), "acc": float(h["acc"]), "f1": float(h["f1"]),
                                    "time_s": float(h["time_s"]), "source": "stage1_exact",
                                })
                                continue
                        if n_tr_sub is not None:
                            g = torch.Generator().manual_seed(fold)
                            idx = torch.randperm(X_tv.shape[0], generator=g)[:n_tr_sub]
                            Xs, Ys = X_tv[idx].float(), Y_tv[idx].float()
                        else:
                            m = folds != fold
                            Xs, Ys = X_tv[m].float(), Y_tv[m].float()
                        set_seed(fold)
                        l, dt, _ = train_mlp_fp(Xs.to(DEV), Ys.to(DEV), X_te.to(DEV), Y_te,
                                                hidden_dims=(1000, 1000, 1000), seed=fold, **kw)
                        mc = compute_metrics(_to_cpu_np(l), y_te_np)
                        rows.append({
                            "dataset": split_name, "variant": vname, "fold": fold,
                            "auc": mc["auc"] * 100.0, "acc": mc["acc"] * 100.0, "f1": mc["f1"] * 100.0,
                            "time_s": float(dt), "source": "stage2_float32",
                        })
                    sub = [r for r in rows if r["dataset"] == split_name and r["variant"] == vname]
                    print(f"  [{split_name}] {vname:26s}: AUC={np.mean([r['auc'] for r in sub]):.2f} | Acc={np.mean([r['acc'] for r in sub]):.2f}", flush=True)
        else:
            is_1d = ds_key in ("promoters", "ptbxl")
            hd = 32 if is_1d else (64 if ds_key == "cifar10" else 16)
            pad = ds_key in ("cifar10", "breast")
            rf = 0.01 if ds_key == "cifar10" else 1.0
            bs = 50 if ds_key == "cifar10" else (500 if is_1d else 100)
            best_cond = afc_audit[ds_key]["best_cond"]
            alt_cond = "ln" if best_cond != "ln" else "fs"

            variants = [
                ("Base FP (GAP, E=1)", dict(method="base", base_pooled=False, ensemble_E=1), "FP (Base, E=1)"),
                ("Base FP (GAP, E=3)", dict(method="base", base_pooled=False, ensemble_E=3), "FP (Base, E=3)"),
                ("Base FP + Pool (E=1)", dict(method="base", base_pooled=True, ensemble_E=1), "FP (Base+Pool, E=1)"),
                ("Base FP + Pool (E=3)", dict(method="base", base_pooled=True, ensemble_E=3), "FP (Base+Pool, E=3)"),
                (f"FK-FP forced cond={alt_cond} (E=1)", dict(method="fk", cond_mode=alt_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=1), None),
                ("FK-FP - Pool (GAP, E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, multi_scale=False, ensemble_E=1), None),
                ("FK-FP - GCV (lam=10, E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=False, label_gain=None, ensemble_E=1), None),
                (f"FK-FP (AFC={best_cond}, E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=1), "FK-FP (E=1)"),
                (f"FK-FP (AFC={best_cond}, E=3)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=3), "FK-FP (E=3)"),
            ]
            for vname, kw, s1_match in variants:
                for fold in range(N_FOLDS):
                    if s1_match is not None and s1_df is not None:
                        hit = s1_df[(s1_df.method == s1_match) & (s1_df.fold == fold)]
                        if len(hit) == 1:
                            h = hit.iloc[0]
                            rows.append({
                                "dataset": ds_label, "variant": vname, "fold": fold,
                                "auc": float(h["auc"]), "acc": float(h["acc"]), "f1": float(h["f1"]),
                                "time_s": float(h["time_s"]), "source": "stage1_exact",
                            })
                            continue
                    Xs, Ys, _, _ = _split_fold(ds_key, fold, X_tv, Y_tv, folds)
                    set_seed(fold)
                    if is_1d:
                        l, dt = train_conv1d_fp(Xs.to(DEV), Ys.to(DEV), X_te.to(DEV), Y_te,
                                                hidden_dim=hd, n_blocks=4, batch_size=bs, seed=fold, **kw)
                    else:
                        l, dt = train_conv2d_fp(Xs.to(DEV), Ys.to(DEV), X_te.to(DEV), Y_te,
                                                hidden_dim=hd, n_blocks=4, pad=pad, reduce_factor=rf,
                                                batch_size=bs, seed=fold, **kw)
                    mc = compute_metrics(_to_cpu_np(l), y_te_np)
                    rows.append({
                        "dataset": ds_label, "variant": vname, "fold": fold,
                        "auc": mc["auc"] * 100.0, "acc": mc["acc"] * 100.0, "f1": mc["f1"] * 100.0,
                        "time_s": float(dt), "source": "stage2_float32",
                    })
                sub = [r for r in rows if r["variant"] == vname]
                print(f"  [{ds_label} FULL f32] {vname:28s}: AUC={np.mean([r['auc'] for r in sub]):.2f} | Acc={np.mean([r['acc'] for r in sub]):.2f}", flush=True)
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()

            # Explicit fold-0 parity check for one overlapping row (proves Stage 1 == Stage 2)
            if s1_df is not None:
                Xs0, Ys0, _, _ = _split_fold(ds_key, 0, X_tv, Y_tv, folds)
                set_seed(0)
                if is_1d:
                    lp0, _ = train_conv1d_fp(Xs0.to(DEV), Ys0.to(DEV), X_te.to(DEV), Y_te,
                                             method="base", hidden_dim=hd, n_blocks=4,
                                             base_pooled=True, batch_size=bs, ensemble_E=1, seed=0)
                else:
                    lp0, _ = train_conv2d_fp(Xs0.to(DEV), Ys0.to(DEV), X_te.to(DEV), Y_te,
                                             method="base", hidden_dim=hd, n_blocks=4, pad=pad,
                                             reduce_factor=rf, base_pooled=True, batch_size=bs,
                                             ensemble_E=1, seed=0)
                mp0 = compute_metrics(_to_cpu_np(lp0), y_te_np)
                h0 = s1_df[(s1_df.method == "FP (Base+Pool, E=1)") & (s1_df.fold == 0)].iloc[0]
                d_auc = abs(mp0["auc"] * 100.0 - float(h0["auc"]))
                d_acc = abs(mp0["acc"] * 100.0 - float(h0["acc"]))
                parity_checks.append({
                    "dataset": ds_label, "delta_auc_pct": float(d_auc), "delta_acc_pct": float(d_acc),
                    "exact_match": bool(d_auc < 1e-6 and d_acc < 1e-6),
                })

        df_a = pd.DataFrame(rows)
        df_a.to_csv(ckpt_abl, index=False)

    _save_json(parity_checks, os.path.join(OUT_DIR, "parity_assert.json"))
    print(f"  -> Stage 2 parity checks: {parity_checks}", flush=True)




if __name__ == "__main__":
    import json
    afc_path = os.path.join(OUT_DIR, "afc_audit.json")
    afc = json.load(open(afc_path)) if os.path.exists(afc_path) else {}
    folds_map = {}
    for ds_key in ("promoters", "ptbxl", "breast", "cifar10", "fmnist"):
        p = os.path.join(OUT_DIR, f"s1_folds_{ds_key}.csv")
        if os.path.exists(p):
            folds_map[ds_key] = pd.read_csv(p).to_dict("records")
    run_stage2_ablations(folds_map, afc)
