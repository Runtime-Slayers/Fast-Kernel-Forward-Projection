"""Stage 1: Unified 10-fold benchmarks, Holm/BH tests, McNemar, and uniform per-class P/R/F1."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "unified_10fold"

from fkfp.models import train_conv1d_fp, train_conv2d_fp, train_mlp_fp, train_vit_fp

from .afc import afc_select_patched
from .common import (
    ALL_DATASETS,
    CKPT_DIR,
    DEV,
    N_FOLDS,
    OUT_DIR,
    _load_prepared,
    _make_stratified_folds,
    _model_cfg,
    _save_json,
)
from .runner import _run_method_fold
from .stats import (
    _bh_adjust,
    _exact_mcnemar,
    _holm_adjust,
    _paired_tests,
    _per_class_rows,
    _stat_summary,
)

# ---------------------------------------------------------------------------
# STAGE 1: Unified 10-Fold Main Benchmarks (Pure float32, Single T4 GPU)
# ---------------------------------------------------------------------------
def run_stage1_main():
    print("\n" + "=" * 78)
    print(f"STAGE 1: UNIFIED {N_FOLDS}-FOLD MAIN BENCHMARKS | device={DEV} | dtype=float32")
    print("=" * 78, flush=True)

    afc_audit = {}
    all_summaries = []
    all_perclass = []
    mcnemar_rows = []
    master_folds_map = {}

    for ds_key in ALL_DATASETS:
        ckpt_sum = os.path.join(OUT_DIR, f"s1_summary_{ds_key}.csv")
        ckpt_fld = os.path.join(OUT_DIR, f"s1_folds_{ds_key}.csv")
        ckpt_pc = os.path.join(OUT_DIR, f"s1_perclass_{ds_key}.csv")
        ckpt_mc = os.path.join(OUT_DIR, f"s1_mcnemar_{ds_key}.csv")
        ckpt_afc = os.path.join(CKPT_DIR, f"afc_{ds_key}.json")

        ds_label, fam, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        folds = _make_stratified_folds(Y_tv, n_folds=N_FOLDS, seed=42)

        if os.path.exists(ckpt_sum) and os.path.exists(ckpt_fld) and os.path.exists(ckpt_afc):
            print(f"[S1 SKIP - cached] {ds_label}", flush=True)
            all_summaries.append(pd.read_csv(ckpt_sum))
            master_folds_map[ds_key] = pd.read_csv(ckpt_fld)
            with open(ckpt_afc) as f:
                afc_audit[ds_key] = json.load(f)
            if os.path.exists(ckpt_pc):
                all_perclass.append(pd.read_csv(ckpt_pc))
            if os.path.exists(ckpt_mc):
                mcnemar_rows.append(pd.read_csv(ckpt_mc))
            continue

        t_ds0 = time.perf_counter()
        # Select AFC strictly on fold-0 TRAINING data via patched stratified inner CV
        model_fn, cfg = _model_cfg(ds_key)
        tr0 = folds != 0
        best_cond, afc_meta = afc_select_patched(model_fn, X_tv[tr0], Y_tv[tr0], cfg, max_sub=2000, seed=42)
        afc_audit[ds_key] = {"dataset": ds_label, "best_cond": best_cond, "meta": afc_meta}
        _save_json(afc_audit[ds_key], ckpt_afc)
        print(f"\n=== [S1] {ds_label} ({fam}) | N_tv={len(X_tv)} N_te={len(X_te)} | AFC={best_cond} ({afc_meta}) ===", flush=True)

        is_cnn = ds_key not in ("fmnist", "cifar2")
        methods = ["RF"]
        if ds_key == "fmnist":
            methods.append("K-ELM")
        methods.extend(["LS", "FP (Base, E=3)", "FP (Base, E=1)"])
        if is_cnn:
            methods.extend(["FP (Base+Pool, E=3)", "FP (Base+Pool, E=1)"])
        methods.extend(["FK-FP (E=3)", "FK-FP (E=1)", "BP (E=1)"])
        if ds_key in ("ecg5000", "breast", "organa", "cifar2"):
            methods.append("BP (E=3)")
        if ds_key in ("breast", "pneumonia", "cxr"):
            methods.append("BP (Tuned, E=1)")

        fold_rows = []
        pc_rows = []
        f0_logits = {}
        member_cache = {}

        for m_tag in methods:
            for fold in range(N_FOLDS):
                m, dt, logits_np, pk_mb = _run_method_fold(
                    ds_key, m_tag, fold, best_cond, X_tv, Y_tv, X_te, Y_te, folds, cache=member_cache
                )
                fold_rows.append({
                    "dataset": ds_label, "ds_key": ds_key, "model": fam, "method": m_tag,
                    "fold": fold, "afc_mode": best_cond,
                    "auc": m["auc"] * 100.0, "acc": m["acc"] * 100.0, "f1": m["f1"] * 100.0,
                    "time_s": dt, "gpu_peak_mb": pk_mb, "dtype": "float32",
                })
                if fold == 0 and logits_np is not None:
                    f0_logits[m_tag] = logits_np
                    if ds_key in ("ecg5000", "breast", "pneumonia", "blood", "organa", "cxr", "oct", "ptbxl"):
                        pc_rows.extend(_per_class_rows(ds_label, m_tag, logits_np, Y_te))
            sub_m = [r for r in fold_rows if r["method"] == m_tag]
            am, asd, _ = _stat_summary([r["auc"] for r in sub_m])
            cm, csd, _ = _stat_summary([r["acc"] for r in sub_m])
            tm, _, _ = _stat_summary([r["time_s"] for r in sub_m])
            print(f"  {m_tag:20s}: AUC={am:6.2f}±{asd:4.2f} | Acc={cm:6.2f}±{csd:4.2f} | t={tm:6.2f}s", flush=True)
            if DEV.type == "cuda":
                torch.cuda.empty_cache()

        df_f = pd.DataFrame(fold_rows)
        df_f.to_csv(ckpt_fld, index=False)
        master_folds_map[ds_key] = df_f

        fk3 = df_f[df_f.method == "FK-FP (E=3)"].sort_values("fold")
        fk3_acc = fk3["acc"].values
        fk3_auc = fk3["auc"].values
        sum_rows = []
        for m_tag in methods:
            sub = df_f[df_f.method == m_tag].sort_values("fold")
            am, asd, aci = _stat_summary(sub["auc"])
            cm, csd, cci = _stat_summary(sub["acc"])
            fm, fsd, fci = _stat_summary(sub["f1"])
            tm, tsd, _ = _stat_summary(sub["time_s"])
            pm = float(np.nanmax(sub["gpu_peak_mb"].values)) if np.isfinite(sub["gpu_peak_mb"]).any() else float("nan")
            tp_acc, wp_acc = _paired_tests(fk3_acc, sub["acc"].values)
            tp_auc, wp_auc = _paired_tests(fk3_auc, sub["auc"].values)
            sum_rows.append({
                "dataset": ds_label, "ds_key": ds_key, "model": fam, "method": m_tag,
                "n_folds": N_FOLDS, "afc_mode": best_cond, "n_test": int(len(Y_te)),
                "auc_mean": am, "auc_sd": asd, "auc_ci95": aci,
                "acc_mean": cm, "acc_sd": csd, "acc_ci95": cci,
                "f1_mean": fm, "f1_sd": fsd, "f1_ci95": fci,
                "time_mean_s": tm, "time_sd_s": tsd, "gpu_peak_mb": pm,
                "p_ttest_acc_vs_fk3": tp_acc, "p_wilcoxon_acc_vs_fk3": wp_acc,
                "p_ttest_auc_vs_fk3": tp_auc, "p_wilcoxon_auc_vs_fk3": wp_auc,
            })
        df_s = pd.DataFrame(sum_rows)
        df_s.to_csv(ckpt_sum, index=False)
        all_summaries.append(df_s)

        if pc_rows:
            df_pc = pd.DataFrame(pc_rows)
            df_pc.to_csv(ckpt_pc, index=False)
            all_perclass.append(df_pc)

        if "FK-FP (E=3)" in f0_logits:
            mc_list = []
            for base_tag in ("FP (Base, E=3)", "FP (Base+Pool, E=3)", "RF"):
                if base_tag in f0_logits:
                    n10, n01, pmc = _exact_mcnemar(f0_logits["FK-FP (E=3)"], f0_logits[base_tag], Y_te)
                    mc_list.append({
                        "dataset": ds_label, "n_test": int(len(Y_te)),
                        "pair": f"FK-FP(E=3) vs {base_tag}",
                        "fk_only_right": n10, "base_only_right": n01, "p_mcnemar_exact": pmc,
                    })
            if mc_list:
                df_mc = pd.DataFrame(mc_list)
                df_mc.to_csv(ckpt_mc, index=False)
                mcnemar_rows.append(df_mc)

        print(f"  -> {ds_label} finished in {time.perf_counter()-t_ds0:.1f}s (checkpoint saved)", flush=True)

    # Save master CSVs + Holm-Bonferroni & Benjamini-Hochberg across all m=12 datasets
    _save_json(afc_audit, os.path.join(OUT_DIR, "afc_audit.json"))
    df_all_sum = pd.concat(all_summaries, ignore_index=True)
    df_all_sum.to_csv(os.path.join(OUT_DIR, "s1_master_summary.csv"), index=False)
    if all_perclass:
        pd.concat(all_perclass, ignore_index=True).to_csv(os.path.join(OUT_DIR, "s1_perclass_all.csv"), index=False)
    if mcnemar_rows:
        pd.concat(mcnemar_rows, ignore_index=True).to_csv(os.path.join(OUT_DIR, "s1_mcnemar.csv"), index=False)

    # Cross-dataset Holm-Bonferroni & BH-FDR for key paired comparisons
    adj_rows = []
    for comp in ("FP (Base, E=3)", "FP (Base+Pool, E=3)", "LS", "BP (E=1)"):
        sub = df_all_sum[df_all_sum.method == comp].copy()
        if sub.empty:
            continue
        for metric in ("acc", "auc"):
            p_t = sub[f"p_ttest_{metric}_vs_fk3"].values
            p_w = sub[f"p_wilcoxon_{metric}_vs_fk3"].values
            pt_h = _holm_adjust(p_t)
            pt_bh = _bh_adjust(p_t)
            pw_h = _holm_adjust(p_w)
            pw_bh = _bh_adjust(p_w)
            for i, (_, r) in enumerate(sub.iterrows()):
                adj_rows.append({
                    "comparison": f"FK-FP(E=3) vs {comp}", "metric": metric,
                    "dataset": r["dataset"], "n_folds": int(r["n_folds"]),
                    "p_t_raw": float(p_t[i]), "p_t_holm": float(pt_h[i]), "q_t_bh": float(pt_bh[i]),
                    "p_w_raw": float(p_w[i]), "p_w_holm": float(pw_h[i]), "q_w_bh": float(pw_bh[i]),
                })
    pd.DataFrame(adj_rows).to_csv(os.path.join(OUT_DIR, "master_stats_holm_bh.csv"), index=False)
    return master_folds_map, afc_audit




if __name__ == "__main__":
    run_stage1_main()
