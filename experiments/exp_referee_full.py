"""Comprehensive Referee-Revision Experimental Suite for FK-FP (NCAA Submission).

Covers all Mock Referee Report requirements:
  - 5-fold/5-seed evaluation across all 12 datasets (with paired t-test, Wilcoxon p, 95% CI).
  - Exact matched baselines: RF, K-ELM / H-ELM, Local Supervision (LS),
    Base FP (E=1), Base FP (E=3), Base FP + Pooled Head (E=1 & E=3),
    FK-FP (E=1 & E=3), Standard BP (E=1 & E=3, incl. CIFAR2 ViT), Validation-Tuned BP.
  - Exact wall-clock train time (s) & isolated subprocess peak RSS memory (MB) on CPU.
  - Per-class Precision / Recall / F1 on imbalanced clinical benchmarks.
  - Component ablations on FMNIST (12k & full), PTBXL-MI (4k), CIFAR10, Promoters, BreastMNIST.
  - Matched-E (E=1 and E=3) few-shot learning on CXR, OCT, CIFAR2, BreastMNIST, PneumoniaMNIST.
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fkfp.baselines import (
    bp_conv1d,
    bp_conv2d,
    bp_conv2d_tuned,
    bp_mlp,
    bp_vit,
    elm_mlp,
    ls_conv1d,
    ls_conv2d,
    ls_mlp,
    ls_vit,
)
from fkfp.core import compute_metrics, mean_sd_pct, mean_sd_sec, set_seed
from fkfp.data import load_dataset, subsample_dataset
from fkfp.models import train_conv1d_fp, train_conv2d_fp, train_mlp_fp, train_vit_fp
from exp1_benchmarks import afc_select

OUT = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if (os.environ.get("FKFP_DEVICE", "auto") != "cpu" and torch.cuda.is_available()) else "cpu")


def _ds_avg2(x):
    return (
        torch.nn.functional.avg_pool2d(x.permute(0, 3, 1, 2), kernel_size=2, stride=2)
        .permute(0, 2, 3, 1)
        .contiguous()
    )


def _stat_summary(vals):
    a = np.asarray(vals, dtype=float)
    n = len(a)
    mu = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(max(n, 1))
    ci95 = float(stats.t.ppf(0.975, df=max(n - 1, 1)) * se) if n > 1 else 0.0
    return mu, sd, ci95


def _paired_p(a, b):
    """Return (paired_t_p, wilcoxon_p) comparing FK-FP `a` vs baseline `b`."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = a - b
    if len(a) < 2 or np.allclose(diff, 0.0):
        return 1.0, 1.0
    _, tp = stats.ttest_rel(a, b)
    try:
        _, wp = stats.wilcoxon(diff)
    except Exception:
        wp = float(tp)
    return float(tp), float(wp)


def _per_class_rows(dataset, method, logits_or_probs, Y_te, class_names=None):
    logits_np = np.asarray(logits_or_probs, dtype=np.float64)
    y_true = np.argmax(np.asarray(Y_te), axis=1)
    y_pred = np.argmax(logits_np, axis=1)
    n_c = Y_te.shape[1]
    labels = list(range(n_c))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    rows = []
    for c in labels:
        cname = class_names[c] if (class_names and c < len(class_names)) else f"Class {c}"
        rows.append({
            "dataset": dataset, "method": method, "class_idx": c, "class_name": cname,
            "support": int(sup[c]),
            "precision": float(p[c] * 100), "recall": float(r[c] * 100), "f1": float(f1[c] * 100),
        })
    return rows


def _measure_rss_subprocess(dataset_key, method_tag, best_cond="ln", cache=None):
    """Spawn a clean single-fold worker to record isolated peak RSS (MB) AND fold-0 results."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        lpath = tf.name
    cmd = [
        sys.executable, __file__, "--rss-worker", dataset_key,
        "--method", method_tag, "--afc", best_cond, "--logits-out", lpath,
    ]
    env = dict(os.environ)
    env["FKFP_RESULTS_DIR"] = OUT
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    rss_mb = float("nan")
    try:
        payload = torch.load(lpath, map_location="cpu", weights_only=False) if os.path.getsize(lpath) > 0 else {}
    except Exception:
        payload = {}
    finally:
        if os.path.exists(lpath):
            os.remove(lpath)
    for line in proc.stdout.splitlines():
        if line.startswith("RSS_MB="):
            rss_mb = float(line.split("=", 1)[1].strip())
    if cache is not None and isinstance(payload, dict) and "f0" in payload:
        cache[(method_tag, 0)] = payload["f0"]
        if "e1" in payload:
            cache[(payload["e1_tag"], 0)] = payload["e1"]
    return rss_mb


def _load_prepared(ds_key):
    if ds_key == "fmnist":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("FashionMNIST")
        return "FMNIST", "MLP (3x1000)", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "promoters":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("human_nontata_promoters")
        return "Promoters", "1D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "ptbxl":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("ptbxl_mi")
        return "PTBXL-MI", "1D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "cifar2":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("CIFAR10")
        s_tv, s_te = Y_tv[:, :2].any(dim=1), Y_te[:, :2].any(dim=1)
        return "CIFAR2", "2D-ViT", X_tv[s_tv], Y_tv[s_tv][:, :2], X_te[s_te], Y_te[s_te][:, :2], folds[s_tv]
    if ds_key == "cifar10":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("CIFAR10")
        return "CIFAR10", "2D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "cxr":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("cxr")
        return "CXR", "2D-CNN", _ds_avg2(X_tv), Y_tv, _ds_avg2(X_te), Y_te, folds
    if ds_key == "oct":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("oct")
        return "OCT", "2D-CNN", _ds_avg2(X_tv), Y_tv, _ds_avg2(X_te), Y_te, folds
    if ds_key == "ecg5000":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("ECG5000")
        return "ECG5000", "1D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "blood":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("bloodmnist")
        return "BloodMNIST", "2D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "breast":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("breastmnist")
        return "BreastMNIST", "2D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "organa":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("organamnist")
        return "OrganAMNIST", "2D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    if ds_key == "pneumonia":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("pneumoniamnist")
        return "PneumoniaMNIST", "2D-CNN", X_tv, Y_tv, X_te, Y_te, folds
    raise ValueError(ds_key)


def _afc_mode_for_fold0(ds_key, X_tv, Y_tv, folds):
    tr0 = folds != 0
    Xc, Yc = X_tv[tr0], Y_tv[tr0]
    set_seed(99)
    n_sub = min(3000 if ds_key in ("fmnist", "promoters", "ptbxl") else 1500, Xc.shape[0])
    perm = torch.randperm(Xc.shape[0])[:n_sub]
    Xs, Ys = Xc[perm], Yc[perm]
    n_va = max(min(int(0.2 * Xs.shape[0]), 600), 20)
    if ds_key == "fmnist":
        cfg = dict(hidden_dims=(1000, 1000, 1000), method="fk", g="tanh",
                   orthogonal_qu=True, auto_layers=True, label_gain=None)
        fn = train_mlp_fp
    elif ds_key in ("promoters", "ptbxl", "ecg5000"):
        hd = 32
        cfg = dict(method="fk", hidden_dim=hd, n_blocks=4, g="tanh",
                   orthogonal_qu=True, auto_layers=True, label_gain=None)
        fn = train_conv1d_fp
    elif ds_key == "cifar2":
        cfg = dict(method="fk")
        fn = train_vit_fp
    else:
        hd = 64 if ds_key == "cifar10" else 16
        pad = ds_key in ("cifar10", "blood", "breast", "organa", "pneumonia")
        rf = 0.01 if ds_key == "cifar10" else 1.0
        cfg = dict(method="fk", hidden_dim=hd, n_blocks=4, pad=pad,
                   reduce_factor=rf, g="tanh", orthogonal_qu=True,
                   auto_layers=True, label_gain=None)
        fn = train_conv2d_fp
    Xs_in = Xs.to(DEV) if DEV.type == "cuda" else Xs
    Ys_in = Ys.to(DEV) if DEV.type == "cuda" else Ys
    best, scores = afc_select(fn, Xs_in[:-n_va], Ys_in[:-n_va], Xs_in[-n_va:], Ys[-n_va:], cfg, seed=0)
    return best, scores


def _eval_members(l_sum, dt_sum, members, Y_te):
    """Extract matched (E=1, E=3) metric tuples from a single ensemble_E=3 call."""
    m_logits, m_times = members
    m3 = compute_metrics(l_sum.numpy(), Y_te)
    m1 = compute_metrics(m_logits[0].numpy(), Y_te)
    return (m3, dt_sum, l_sum), (m1, m_times[0], m_logits[0])


def _run_one_fold(ds_key, method_tag, fold, best_cond, X_tv, Y_tv, X_te, Y_te, folds, cache=None):
    """Execute one fold/seed for a dataset and method, returning (metrics_dict, train_time_s, logits_or_None)."""
    if cache is not None and (method_tag, fold) in cache:
        return cache.pop((method_tag, fold))
    if ds_key == "cifar10":
        tr_all = folds != 0
        X_tr_pool, Y_tr_pool = X_tv[tr_all], Y_tv[tr_all]
        X_tr, Y_tr = subsample_dataset(X_tr_pool, Y_tr_pool, 1000, seed=fold)
        # Disjoint validation split from held-out CIFAR10 fold 0 for BP / LS early stopping
        va_all = folds == 0
        X_va, Y_va = subsample_dataset(X_tv[va_all], Y_tv[va_all], 200, seed=fold)
    else:
        tr_m = folds != fold
        va_m = folds == fold
        X_tr, Y_tr = X_tv[tr_m], Y_tv[tr_m]
        X_va, Y_va = X_tv[va_m], Y_tv[va_m]

    if DEV.type == "cuda":
        X_tr, Y_tr = X_tr.to(DEV), Y_tr.to(DEV)
        X_va, Y_va = X_va.to(DEV), Y_va.to(DEV)
        X_te = X_te.to(DEV)

    set_seed(fold)
    if ds_key == "fmnist":
        if method_tag == "RF":
            l, dt, _ = train_mlp_fp(X_tr, Y_tr, X_te, Y_te, method="rf", seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "K-ELM":
            m, dt = elm_mlp(X_tr, Y_tr, X_te, Y_te, hidden=(1000, 1000, 1000), kernel=False, seed=fold)
            return m, dt, None
        if method_tag == "LS":
            m, dt, _ = ls_mlp(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold)
            return m, dt, None
        if method_tag == "FP (Base, E=1)":
            l, dt, _ = train_mlp_fp(X_tr, Y_tr, X_te, Y_te, method="base", ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FP (Base, E=3)":
            l, dt, _, mem = train_mlp_fp(X_tr, Y_tr, X_te, Y_te, method="base", ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = r1
            return r3
        if method_tag == "FK-FP (E=1)":
            l, dt, _ = train_mlp_fp(X_tr, Y_tr, X_te, Y_te, method="fk", cond_mode=best_cond,
                                    g="tanh", orthogonal_qu=True, auto_layers=True,
                                    label_gain=None, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FK-FP (E=3)":
            l, dt, _, mem = train_mlp_fp(X_tr, Y_tr, X_te, Y_te, method="fk", cond_mode=best_cond,
                                         g="tanh", orthogonal_qu=True, auto_layers=True,
                                         label_gain=None, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = r1
            return r3
        if method_tag == "BP (E=1)":
            _, m, dt, _ = bp_mlp(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold, ensemble_E=1)
            return m, dt, None
        if method_tag == "BP (E=3)":
            _, m, dt, _ = bp_mlp(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold, ensemble_E=3)
            return m, dt, None

    elif ds_key in ("promoters", "ptbxl", "ecg5000"):
        hd = 32
        Xtr_h = X_tr.half() if ds_key in ("promoters", "ptbxl") else X_tr
        Xtr_f = X_tr.float()
        if method_tag == "RF":
            l, dt = train_conv1d_fp(Xtr_h, Y_tr, X_te, Y_te, method="rf", hidden_dim=hd, n_blocks=4, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "LS":
            m, dt, _ = ls_conv1d(Xtr_f, Y_tr, X_va.float(), Y_va, X_te, Y_te, hidden_dim=hd, n_blocks=4, seed=fold)
            return m, dt, None
        if method_tag == "FP (Base, E=1)":
            l, dt = train_conv1d_fp(Xtr_h, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                    base_pooled=False, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FP (Base, E=3)":
            l, dt, mem = train_conv1d_fp(Xtr_h, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                         base_pooled=False, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = r1
            return r3
        if method_tag == "FP (Base+Pool, E=1)":
            l, dt = train_conv1d_fp(Xtr_h, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                    base_pooled=True, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FP (Base+Pool, E=3)":
            l, dt, mem = train_conv1d_fp(Xtr_h, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                         base_pooled=True, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FP (Base+Pool, E=1)", fold)] = r1
            return r3
        if method_tag == "FK-FP (E=1)":
            l, dt = train_conv1d_fp(Xtr_h, Y_tr, X_te, Y_te, method="fk", hidden_dim=hd, n_blocks=4,
                                    cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True,
                                    label_gain=None, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FK-FP (E=3)":
            l, dt, mem = train_conv1d_fp(Xtr_h, Y_tr, X_te, Y_te, method="fk", hidden_dim=hd, n_blocks=4,
                                         cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True,
                                         label_gain=None, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = r1
            return r3
        if method_tag == "BP (E=1)":
            _, m, dt, _ = bp_conv1d(Xtr_f, Y_tr, X_va.float(), Y_va, X_te, Y_te, hidden_dim=hd, n_blocks=4, seed=fold, ensemble_E=1)
            return m, dt, None
        if method_tag == "BP (E=3)":
            _, m, dt, _ = bp_conv1d(Xtr_f, Y_tr, X_va.float(), Y_va, X_te, Y_te, hidden_dim=hd, n_blocks=4, seed=fold, ensemble_E=3)
            return m, dt, None

    elif ds_key == "cifar2":
        if method_tag == "RF":
            l, dt = train_vit_fp(X_tr, Y_tr, X_te, Y_te, method="rf", seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "LS":
            m, dt, _ = ls_vit(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold)
            return m, dt, None
        if method_tag == "FP (Base, E=1)":
            l, dt = train_vit_fp(X_tr, Y_tr, X_te, Y_te, method="base", ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FP (Base, E=3)":
            l, dt, mem = train_vit_fp(X_tr, Y_tr, X_te, Y_te, method="base", ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = r1
            return r3
        if method_tag == "FK-FP (E=1)":
            l, dt = train_vit_fp(X_tr, Y_tr, X_te, Y_te, method="fk", cond_mode=best_cond, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FK-FP (E=3)":
            l, dt, mem = train_vit_fp(X_tr, Y_tr, X_te, Y_te, method="fk", cond_mode=best_cond, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = r1
            return r3
        if method_tag == "BP (E=1)":
            _, m, dt, _ = bp_vit(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold, ensemble_E=1)
            return m, dt, None
        if method_tag == "BP (E=3)":
            _, m, dt, _ = bp_vit(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold, ensemble_E=3)
            return m, dt, None

    else:  # 2D-CNN
        hd = 64 if ds_key == "cifar10" else 16
        pad = ds_key in ("cifar10", "blood", "breast", "organa", "pneumonia")
        rf = 0.01 if ds_key == "cifar10" else 1.0
        bs_fp = 50 if ds_key == "cifar10" else 100
        Xtr_in = X_tr.half() if ds_key == "cifar10" else X_tr
        if method_tag == "RF":
            l, dt = train_conv2d_fp(Xtr_in, Y_tr, X_te, Y_te, method="rf", hidden_dim=hd, n_blocks=4,
                                    pad=pad, reduce_factor=rf, batch_size=bs_fp, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "LS":
            m, dt, _ = ls_conv2d(X_tr.float(), Y_tr, X_va.float(), Y_va, X_te, Y_te, hidden_dim=hd,
                                 n_blocks=4, seed=fold, channels_last=False)
            return m, dt, None
        if method_tag == "FP (Base, E=1)":
            l, dt = train_conv2d_fp(Xtr_in, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                    pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                    base_pooled=False, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FP (Base, E=3)":
            l, dt, mem = train_conv2d_fp(Xtr_in, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                         pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                         base_pooled=False, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = r1
            return r3
        if method_tag == "FP (Base+Pool, E=1)":
            l, dt = train_conv2d_fp(Xtr_in, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                    pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                    base_pooled=True, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FP (Base+Pool, E=3)":
            l, dt, mem = train_conv2d_fp(Xtr_in, Y_tr, X_te, Y_te, method="base", hidden_dim=hd, n_blocks=4,
                                         pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                         base_pooled=True, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FP (Base+Pool, E=1)", fold)] = r1
            return r3
        if method_tag == "FK-FP (E=1)":
            l, dt = train_conv2d_fp(Xtr_in, Y_tr, X_te, Y_te, method="fk", hidden_dim=hd, n_blocks=4,
                                    pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                    cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                    auto_layers=True, label_gain=None, ensemble_E=1, seed=fold)
            return compute_metrics(l.numpy(), Y_te), dt, l
        if method_tag == "FK-FP (E=3)":
            l, dt, mem = train_conv2d_fp(Xtr_in, Y_tr, X_te, Y_te, method="fk", hidden_dim=hd, n_blocks=4,
                                         pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                         cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                         auto_layers=True, label_gain=None, ensemble_E=3, seed=fold, return_members=True)
            r3, r1 = _eval_members(l, dt, mem, Y_te)
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = r1
            return r3
        if method_tag == "BP (E=1)":
            _, m, dt, _ = bp_conv2d(X_tr.float(), Y_tr, X_va.float(), Y_va, X_te, Y_te,
                                    hidden_dim=hd, n_blocks=4, max_epochs=30, batch_size=64 if hd == 64 else 128,
                                    seed=fold, channels_last=False, ensemble_E=1)
            return m, dt, None
        if method_tag == "BP (E=3)":
            _, m, dt, _ = bp_conv2d(X_tr.float(), Y_tr, X_va.float(), Y_va, X_te, Y_te,
                                    hidden_dim=hd, n_blocks=4, max_epochs=30, batch_size=64 if hd == 64 else 128,
                                    seed=fold, channels_last=False, ensemble_E=3)
            return m, dt, None
        if method_tag == "BP (Tuned, E=1)":
            _, m, dt, _ = bp_conv2d_tuned(X_tr.float(), Y_tr, X_va.float(), Y_va, X_te, Y_te,
                                          hidden_dim=hd, n_blocks=4, seed=fold, channels_last=False, ensemble_E=1)
            return m, dt, None
        if method_tag == "BP (Tuned, E=3)":
            _, m, dt, _ = bp_conv2d_tuned(X_tr.float(), Y_tr, X_va.float(), Y_va, X_te, Y_te,
                                          hidden_dim=hd, n_blocks=4, seed=fold, channels_last=False, ensemble_E=3)
            return m, dt, None
    raise ValueError((ds_key, method_tag))


def run_benchmark_dataset(ds_key, methods=None, n_folds=5, measure_rss=True):
    ds_label, fam, X_tv, Y_tv, X_te, Y_te, folds = _load_prepared(ds_key)
    best_cond, afc_scores = _afc_mode_for_fold0(ds_key, X_tv, Y_tv, folds)
    print(f"=== {ds_label} ({fam}) | AFC -> {best_cond} {afc_scores} ===", flush=True)

    is_cnn = ds_key not in ("fmnist", "cifar2")
    if methods is None:
        # Execute E=3 before its matching E=1 so member e=0 is reused without duplicate work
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
    perclass_rows = []
    rss_cache = {}
    member_cache = {}
    for m_tag in methods:
        rss_mb = _measure_rss_subprocess(ds_key, m_tag, best_cond=best_cond, cache=member_cache) if measure_rss else float("nan")
        rss_cache[m_tag] = rss_mb
        for fold in range(n_folds):
            m, dt, logits = _run_one_fold(ds_key, m_tag, fold, best_cond, X_tv, Y_tv, X_te, Y_te, folds, cache=member_cache)
            fold_rows.append({
                "dataset": ds_label, "model": fam, "method": m_tag, "fold": fold,
                "afc_mode": best_cond,
                "auc": m["auc"] * 100.0, "acc": m["acc"] * 100.0, "f1": m["f1"] * 100.0,
                "time_s": dt, "rss_mb": rss_mb,
            })
            print(f"  {m_tag:20s} f={fold}: AUC={m['auc']*100:5.1f} Acc={m['acc']*100:5.1f} F1={m['f1']*100:5.1f} t={dt:5.2f}s rss={rss_mb:5.1f}MB", flush=True)
            if fold == 0 and logits is not None and ds_key in ("ecg5000", "breast", "pneumonia", "blood", "organa", "cxr", "oct", "ptbxl"):
                perclass_rows.extend(_per_class_rows(ds_label, m_tag, logits.numpy(), Y_te))

    df_f = pd.DataFrame(fold_rows)
    df_f.to_csv(os.path.join(OUT, f"referee_folds_{ds_key}.csv"), index=False)

    # Paired stats vs FK-FP (E=3) and FK-FP (E=1)
    fk3_acc = df_f[df_f.method == "FK-FP (E=3)"].sort_values("fold")["acc"].values
    fk3_auc = df_f[df_f.method == "FK-FP (E=3)"].sort_values("fold")["auc"].values
    sum_rows = []
    for m_tag in methods:
        sub = df_f[df_f.method == m_tag].sort_values("fold")
        auc_m, auc_s, auc_ci = _stat_summary(sub["auc"])
        acc_m, acc_s, acc_ci = _stat_summary(sub["acc"])
        f1_m, f1_s, f1_ci = _stat_summary(sub["f1"])
        tm_m, tm_s, _ = _stat_summary(sub["time_s"])
        t_p_acc, w_p_acc = _paired_p(fk3_acc, sub["acc"].values) if len(fk3_acc) == len(sub) else (float("nan"), float("nan"))
        t_p_auc, w_p_auc = _paired_p(fk3_auc, sub["auc"].values) if len(fk3_auc) == len(sub) else (float("nan"), float("nan"))
        sum_rows.append({
            "dataset": ds_label, "model": fam, "method": m_tag, "n_folds": n_folds, "afc_mode": best_cond,
            "auc_mean": auc_m, "auc_sd": auc_s, "auc_ci95": auc_ci,
            "acc_mean": acc_m, "acc_sd": acc_s, "acc_ci95": acc_ci,
            "f1_mean": f1_m, "f1_sd": f1_s, "f1_ci95": f1_ci,
            "time_mean": tm_m, "time_sd": tm_s, "rss_mb": rss_cache[m_tag],
            "p_ttest_acc_vs_fk3": t_p_acc, "p_wilcoxon_acc_vs_fk3": w_p_acc,
            "p_ttest_auc_vs_fk3": t_p_auc, "p_wilcoxon_auc_vs_fk3": w_p_auc,
        })
    pd.DataFrame(sum_rows).to_csv(os.path.join(OUT, f"referee_summary_{ds_key}.csv"), index=False)
    if perclass_rows:
        pd.DataFrame(perclass_rows).to_csv(os.path.join(OUT, f"referee_perclass_{ds_key}.csv"), index=False)


def run_ablation_suite(targets=("fmnist", "promoters", "breast", "cifar10", "ptbxl")):
    """5-fold / 5-seed component & head attribution ablations across MLP, 1D-CNN, and 2D-CNN."""
    for ds_key in targets:
        ds_label, fam, X_tv, Y_tv, X_te, Y_te, folds = _load_prepared(ds_key)
        rows = []
        if ds_key == "fmnist":
            # Reconcile 12k vs full 48k AND depth/width on the exact same full 10k test set across 5 seeds
            for split_name, n_tr_sub in [("FMNIST-12k", 12000), ("FMNIST-Full48k", None)]:
                variants = [
                    ("Base FP (raw, sign)", dict(method="base", ensemble_E=1)),
                    ("Base FP (E=3)", dict(method="base", ensemble_E=3)),
                    ("+ LN only (sign)", dict(method="fk", cond_mode="ln", g="sign", label_gain=1.0, ensemble_E=1)),
                    ("+ FS only (sign)", dict(method="fk", cond_mode="fs", g="sign", label_gain=1.0, ensemble_E=1)),
                    ("+ tanh + calib (FS)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True, auto_layers=False, label_gain=None, ensemble_E=1)),
                    ("FK-FP (E=1)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=1)),
                    ("FK-FP (E=3)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=3)),
                ]
                for vname, kw in variants:
                    for seed in range(5):
                        if n_tr_sub is not None:
                            g = torch.Generator().manual_seed(seed)
                            idx = torch.randperm(X_tv.shape[0], generator=g)[:n_tr_sub]
                            Xs, Ys = X_tv[idx], Y_tv[idx]
                        else:
                            m = folds != seed
                            Xs, Ys = X_tv[m], Y_tv[m]
                        if DEV.type == "cuda":
                            Xs, Ys = Xs.to(DEV), Ys.to(DEV)
                        Xte_in = X_te.to(DEV) if DEV.type == "cuda" else X_te
                        set_seed(seed)
                        l, dt, _ = train_mlp_fp(Xs, Ys, Xte_in, Y_te, hidden_dims=(1000, 1000, 1000), seed=seed, **kw)
                        mc = compute_metrics(l.numpy(), Y_te)
                        rows.append({"dataset": split_name, "variant": vname, "fold": seed,
                                     "auc": mc["auc"] * 100, "acc": mc["acc"] * 100, "f1": mc["f1"] * 100, "time_s": dt})
        else:
            # CNN ablations: Promoters (6k deterministic subset / 5 folds), PTBXL (4k / 5 seeds), CIFAR10 (5 reps), BreastMNIST (all 5 folds)
            is_1d = ds_key in ("promoters", "ptbxl")
            hd = 32 if is_1d else (64 if ds_key == "cifar10" else 16)
            pad = ds_key in ("cifar10", "breast")
            rf = 0.01 if ds_key == "cifar10" else 1.0
            bs = 50 if ds_key == "cifar10" else (100 if not is_1d else 500)
            best_cond, _ = _afc_mode_for_fold0(ds_key, X_tv, Y_tv, folds)
            alt_cond = "ln" if best_cond != "ln" else "fs"
            variants = [
                ("Base FP (GAP, E=1)", dict(method="base", base_pooled=False, ensemble_E=1)),
                ("Base FP (GAP, E=3)", dict(method="base", base_pooled=False, ensemble_E=3)),
                ("Base FP + Pool (E=1)", dict(method="base", base_pooled=True, ensemble_E=1)),
                ("Base FP + Pool (E=3)", dict(method="base", base_pooled=True, ensemble_E=3)),
                (f"FK-FP cond={alt_cond} (E=1)", dict(method="fk", cond_mode=alt_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=1)),
                ("FK-FP - Pool (GAP, E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, multi_scale=False, ensemble_E=1)),
                ("FK-FP - GCV (lam=10, E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=False, label_gain=None, ensemble_E=1)),
                (f"FK-FP (AFC={best_cond}, E=1)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=1)),
                (f"FK-FP (AFC={best_cond}, E=3)", dict(method="fk", cond_mode=best_cond, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=3)),
            ]
            for vname, kw in variants:
                for fold in range(5):
                    if ds_key == "cifar10":
                        tr_m = folds != 0
                        Xs, Ys = subsample_dataset(X_tv[tr_m].half(), Y_tv[tr_m], 1000, seed=fold)
                    elif ds_key == "ptbxl":
                        g = torch.Generator().manual_seed(fold)
                        idx = torch.randperm(X_tv.shape[0], generator=g)[:4000]
                        Xs, Ys = X_tv[idx].half(), Y_tv[idx]
                    elif ds_key == "promoters":
                        tr_m = folds != fold
                        g = torch.Generator().manual_seed(fold)
                        Xp, Yp = X_tv[tr_m], Y_tv[tr_m]
                        idx = torch.randperm(Xp.shape[0], generator=g)[:6000]
                        Xs, Ys = Xp[idx].half(), Yp[idx]
                    else:
                        tr_m = folds != fold
                        Xs, Ys = X_tv[tr_m], Y_tv[tr_m]
                    if DEV.type == "cuda":
                        Xs, Ys = Xs.to(DEV), Ys.to(DEV)
                    Xte_in = X_te.to(DEV) if DEV.type == "cuda" else X_te
                    set_seed(fold)
                    if is_1d:
                        l, dt = train_conv1d_fp(Xs, Ys, Xte_in, Y_te, hidden_dim=hd, n_blocks=4, batch_size=bs, seed=fold, **kw)
                    else:
                        l, dt = train_conv2d_fp(Xs, Ys, Xte_in, Y_te, hidden_dim=hd, n_blocks=4, pad=pad, reduce_factor=rf, batch_size=bs, seed=fold, **kw)
                    mc = compute_metrics(l.numpy(), Y_te)
                    rows.append({"dataset": ds_label, "variant": vname, "fold": fold,
                                 "auc": mc["auc"] * 100, "acc": mc["acc"] * 100, "f1": mc["f1"] * 100, "time_s": dt})
                    print(f"  [{ds_label} abl] {vname:26s} f={fold}: Acc={mc['acc']*100:.1f} AUC={mc['auc']*100:.1f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"referee_ablation_{ds_key}.csv"), index=False)


def run_matched_fewshot(targets=("cxr", "oct", "cifar2", "breast", "pneumonia")):
    """Few-shot at native resolution under matched E=1 and E=3 across all methods (5 draws)."""
    specs = {
        "cxr": ("CXR", "cxr", [5, 10, 20, 30, 50], 16, False, False),
        "oct": ("OCT", "oct", [5, 10, 20, 30, 50], 16, False, False),
        "cifar2": ("CIFAR2", "CIFAR10", [25, 50, 75, 100], 32, True, True),
        "breast": ("BreastMNIST", "breastmnist", [5, 10, 20, 40], 16, True, False),
        "pneumonia": ("PneumoniaMNIST", "pneumoniamnist", [5, 10, 20, 40], 16, True, False),
    }
    for ds_key in targets:
        ds_label, load_key, n_list, hd, pad, is_vit = specs[ds_key]
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset(load_key)
        if ds_key == "cifar2":
            s_tr, s_te = Y_tv[:, :2].any(dim=1), Y_te[:, :2].any(dim=1)
            X_tv, Y_tv, folds = X_tv[s_tr], Y_tv[s_tr][:, :2], folds[s_tr]
            X_te, Y_te = X_te[s_te], Y_te[s_te][:, :2]
        tr0 = folds != 0
        X_pool, Y_pool = X_tv[tr0], Y_tv[tr0]
        rows = []
        for nc in n_list:
            n_tr0 = max(round(nc * 0.8), 1)
            Xs_a, Ys_a = subsample_dataset(X_pool, Y_pool, max(n_tr0, 2), seed=1000 + nc)
            n_va_a = max(min(10, Xs_a.shape[0] // 4), 1)
            try:
                if is_vit:
                    best_cond, _ = afc_select(train_vit_fp, Xs_a[:-n_va_a], Ys_a[:-n_va_a], Xs_a[-n_va_a:], Ys_a[-n_va_a:], dict(method="fk"))
                else:
                    cfg = dict(method="fk", hidden_dim=hd, n_blocks=4, pad=pad, reduce_factor=0.01, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None)
                    best_cond, _ = afc_select(train_conv2d_fp, Xs_a[:-n_va_a], Ys_a[:-n_va_a], Xs_a[-n_va_a:], Ys_a[-n_va_a:], cfg)
            except Exception:
                best_cond = "ln"
            for E_val in (1, 3):
                for m_name, meth, kw in [
                    ("RF", "rf", dict(ensemble_E=E_val)),
                    ("FP (Base)", "base", dict(ensemble_E=E_val)),
                    ("FK-FP (Lin Dual)", "fk", dict(cond_mode=best_cond, head_kernel="linear", ensemble_E=E_val)),
                    ("FK-FP (RBF Dual)", "fk", dict(cond_mode=best_cond, head_kernel="rbf", ensemble_E=E_val)),
                ]:
                    if not is_vit and meth == "fk":
                        kw = dict(kw, g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None)
                    for rep in range(5):
                        n_tr = round(nc * 0.8)
                        n_va = max(nc - n_tr, 1)
                        Xs_tr, Ys_tr = subsample_dataset(X_pool, Y_pool, n_tr, seed=100 * rep + nc)
                        Xs_va, Ys_va = subsample_dataset(X_pool, Y_pool, n_va, seed=200 * rep + nc)
                        Xs_all, Ys_all = torch.cat([Xs_tr, Xs_va], 0), torch.cat([Ys_tr, Ys_va], 0)
                        if DEV.type == "cuda":
                            Xs_all, Ys_all = Xs_all.to(DEV), Ys_all.to(DEV)
                        Xte_in = X_te.to(DEV) if DEV.type == "cuda" else X_te
                        set_seed(rep)
                        if is_vit:
                            l, dt = train_vit_fp(Xs_all, Ys_all, Xte_in, Y_te, method=meth, **kw)
                        else:
                            l, dt = train_conv2d_fp(Xs_all, Ys_all, Xte_in, Y_te, method=meth,
                                                    hidden_dim=hd, n_blocks=4, pad=pad, reduce_factor=0.01, seed=rep, **kw)
                        mc = compute_metrics(l.numpy(), Y_te)
                        rows.append({"dataset": ds_label, "n_sample": nc, "E": E_val, "method": m_name,
                                     "rep": rep, "auc": mc["auc"] * 100, "acc": mc["acc"] * 100, "f1": mc["f1"] * 100})
                # BP baseline at matched E
                for rep in range(5):
                    n_tr = round(nc * 0.8)
                    n_va = max(nc - n_tr, 1)
                    Xs_tr, Ys_tr = subsample_dataset(X_pool, Y_pool, n_tr, seed=100 * rep + nc)
                    Xs_va, Ys_va = subsample_dataset(X_pool, Y_pool, n_va, seed=200 * rep + nc)
                    if is_vit:
                        _, m_bp, _, _ = bp_vit(Xs_tr, Ys_tr, Xs_va, Ys_va, X_te, Y_te,
                                               lr=1e-4, patience=10, max_epochs=60,
                                               seed=rep, ensemble_E=E_val)
                    else:
                        _, m_bp, _, _ = bp_conv2d(Xs_tr, Ys_tr, Xs_va, Ys_va, X_te, Y_te,
                                                  hidden_dim=hd, lr=1e-4, patience=10, max_epochs=60,
                                                  seed=rep, channels_last=False, ensemble_E=E_val)
                    rows.append({"dataset": ds_label, "n_sample": nc, "E": E_val, "method": "BP (ref.)",
                                 "rep": rep, "auc": m_bp["auc"] * 100, "acc": m_bp["acc"] * 100, "f1": m_bp["f1"] * 100})
            print(f"[Few-Shot {ds_label}] Nc={nc} done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"referee_fewshot_{ds_key}.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rss-worker", type=str, default=None)
    ap.add_argument("--method", type=str, default=None)
    ap.add_argument("--afc", type=str, default=None)
    ap.add_argument("--logits-out", type=str, default=None)
    ap.add_argument("--bench", nargs="+", default=None)
    ap.add_argument("--ablation", nargs="+", default=None)
    ap.add_argument("--fewshot", nargs="+", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-rss", action="store_true")
    args = ap.parse_args()

    if args.rss_worker:
        _, _, X_tv, Y_tv, X_te, Y_te, folds = _load_prepared(args.rss_worker)
        best_cond = args.afc or (
            "fs" if args.rss_worker in ("fmnist", "ptbxl", "ecg5000", "breast") else (
                "raw" if args.rss_worker == "promoters" else "ln"
            )
        )
        sub_cache = {}
        res0 = _run_one_fold(args.rss_worker, args.method, 0, best_cond, X_tv, Y_tv, X_te, Y_te, folds, cache=sub_cache)
        if args.logits_out:
            out_d = {"f0": res0}
            for (et, _), ev in sub_cache.items():
                out_d["e1_tag"] = et
                out_d["e1"] = ev
            torch.save(out_d, args.logits_out)
        # macOS ru_maxrss is in bytes; Linux is KiB
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
        print(f"RSS_MB={rss_mb:.2f}", flush=True)
        return

    if args.bench:
        for ds in args.bench:
            run_benchmark_dataset(ds, n_folds=args.folds, measure_rss=not args.no_rss)
    if args.ablation:
        run_ablation_suite(args.ablation)
    if args.fewshot:
        run_matched_fewshot(args.fewshot)


if __name__ == "__main__":
    main()
