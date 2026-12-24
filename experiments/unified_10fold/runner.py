"""Single-fold execution helper across all closed-form and gradient-based models."""
import time
import numpy as np
import torch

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
from fkfp.core import compute_metrics, set_seed
from fkfp.models import train_conv1d_fp, train_conv2d_fp, train_mlp_fp, train_vit_fp

from .common import DEV, _gpu_peak_mb, _reset_gpu_peak, _split_fold, _sync, _to_cpu_np

# ---------------------------------------------------------------------------
# Unified single-fold runner (PURE float32, exact seed control, GPU VRAM log)
# ---------------------------------------------------------------------------
def _eval_members(l_sum, dt_sum, members, Y_te):
    m_logits, m_times = members
    l3 = _to_cpu_np(l_sum)
    l1 = _to_cpu_np(m_logits[0])
    y = _to_cpu_np(Y_te)
    return (compute_metrics(l3, y), float(dt_sum), l3), (compute_metrics(l1, y), float(m_times[0]), l1)



def _run_method_fold(ds_key, method_tag, fold, best_cond, X_tv, Y_tv, X_te, Y_te, folds, cache=None):
    if cache is not None and (method_tag, fold) in cache:
        return cache.pop((method_tag, fold))
    X_tr, Y_tr, X_va, Y_va = _split_fold(ds_key, fold, X_tv, Y_tv, folds)
    X_tr_d = X_tr.to(DEV)
    Y_tr_d = Y_tr.to(DEV)
    X_va_d = X_va.to(DEV)
    Y_va_d = Y_va.to(DEV)
    X_te_d = X_te.to(DEV)
    y_te_np = _to_cpu_np(Y_te)

    _reset_gpu_peak()
    set_seed(fold)
    logits_np = None

    if ds_key == "fmnist":
        if method_tag == "RF":
            l, dt, _ = train_mlp_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="rf", seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "K-ELM":
            m, dt = elm_mlp(X_tr_d, Y_tr_d, X_te_d, Y_te, hidden=(1000, 1000, 1000), kernel=False, seed=fold)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "LS":
            m, dt, _ = ls_mlp(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te, seed=fold)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "FP (Base, E=3)":
            l, dt, _, mem = train_mlp_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base",
                                         ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FP (Base, E=1)":
            l, dt, _ = train_mlp_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "FK-FP (E=3)":
            l, dt, _, mem = train_mlp_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", cond_mode=best_cond,
                                         g="tanh", orthogonal_qu=True, auto_layers=True,
                                         label_gain=None, ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FK-FP (E=1)":
            l, dt, _ = train_mlp_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", cond_mode=best_cond,
                                    g="tanh", orthogonal_qu=True, auto_layers=True,
                                    label_gain=None, ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "BP (E=1)":
            _, m, dt, _ = bp_mlp(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te, seed=fold, ensemble_E=1)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "BP (E=3)":
            _, m, dt, _ = bp_mlp(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te, seed=fold, ensemble_E=3)
            res = (m, float(dt), None, _gpu_peak_mb())
        else:
            raise ValueError((ds_key, method_tag))

    elif ds_key in ("promoters", "ptbxl", "ecg5000"):
        hd = 32
        bs_fp = 500 if ds_key != "ecg5000" else 100
        if method_tag == "RF":
            l, dt = train_conv1d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="rf", hidden_dim=hd,
                                    n_blocks=4, batch_size=bs_fp, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "LS":
            m, dt, _ = ls_conv1d(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te,
                                 hidden_dim=hd, n_blocks=4, seed=fold)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "FP (Base, E=3)":
            l, dt, mem = train_conv1d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                         n_blocks=4, base_pooled=False, batch_size=bs_fp,
                                         ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FP (Base, E=1)":
            l, dt = train_conv1d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                    n_blocks=4, base_pooled=False, batch_size=bs_fp, ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "FP (Base+Pool, E=3)":
            l, dt, mem = train_conv1d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                         n_blocks=4, base_pooled=True, batch_size=bs_fp,
                                         ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FP (Base+Pool, E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FP (Base+Pool, E=1)":
            l, dt = train_conv1d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                    n_blocks=4, base_pooled=True, batch_size=bs_fp, ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "FK-FP (E=3)":
            l, dt, mem = train_conv1d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", hidden_dim=hd,
                                         n_blocks=4, cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                         auto_layers=True, label_gain=None, batch_size=bs_fp,
                                         ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FK-FP (E=1)":
            l, dt = train_conv1d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", hidden_dim=hd,
                                    n_blocks=4, cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                    auto_layers=True, label_gain=None, batch_size=bs_fp, ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "BP (E=1)":
            _, m, dt, _ = bp_conv1d(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te,
                                    hidden_dim=hd, n_blocks=4, seed=fold, ensemble_E=1)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "BP (E=3)":
            _, m, dt, _ = bp_conv1d(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te,
                                    hidden_dim=hd, n_blocks=4, seed=fold, ensemble_E=3)
            res = (m, float(dt), None, _gpu_peak_mb())
        else:
            raise ValueError((ds_key, method_tag))

    elif ds_key == "cifar2":
        if method_tag == "RF":
            l, dt = train_vit_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="rf", seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "LS":
            m, dt, _ = ls_vit(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te, seed=fold)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "FP (Base, E=3)":
            l, dt, mem = train_vit_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base",
                                      ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FP (Base, E=1)":
            l, dt = train_vit_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "FK-FP (E=3)":
            l, dt, mem = train_vit_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", cond_mode=best_cond,
                                      ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FK-FP (E=1)":
            l, dt = train_vit_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", cond_mode=best_cond,
                                 ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "BP (E=1)":
            _, m, dt, _ = bp_vit(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te, seed=fold, ensemble_E=1)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "BP (E=3)":
            _, m, dt, _ = bp_vit(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te, seed=fold, ensemble_E=3)
            res = (m, float(dt), None, _gpu_peak_mb())
        else:
            raise ValueError((ds_key, method_tag))

    else:  # 2D-CNN
        hd = 64 if ds_key == "cifar10" else 16
        pad = ds_key in ("cifar10", "blood", "breast", "organa", "pneumonia")
        rf = 0.01 if ds_key == "cifar10" else 1.0
        bs_fp = 50 if ds_key == "cifar10" else 100
        if method_tag == "RF":
            l, dt = train_conv2d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="rf", hidden_dim=hd, n_blocks=4,
                                    pad=pad, reduce_factor=rf, batch_size=bs_fp, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "LS":
            m, dt, _ = ls_conv2d(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te, hidden_dim=hd,
                                 n_blocks=4, seed=fold, channels_last=False)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "FP (Base, E=3)":
            l, dt, mem = train_conv2d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                         n_blocks=4, pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                         base_pooled=False, ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FP (Base, E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FP (Base, E=1)":
            l, dt = train_conv2d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                    n_blocks=4, pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                    base_pooled=False, ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "FP (Base+Pool, E=3)":
            l, dt, mem = train_conv2d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                         n_blocks=4, pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                         base_pooled=True, ensemble_E=3, seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FP (Base+Pool, E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FP (Base+Pool, E=1)":
            l, dt = train_conv2d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="base", hidden_dim=hd,
                                    n_blocks=4, pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                    base_pooled=True, ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "FK-FP (E=3)":
            l, dt, mem = train_conv2d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", hidden_dim=hd,
                                         n_blocks=4, pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                         cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                         auto_layers=True, label_gain=None, ensemble_E=3,
                                         seed=fold, return_members=True)
            (m3, dt3, l3), (m1, dt1, l1) = _eval_members(l, dt, mem, Y_te)
            pk = _gpu_peak_mb()
            if cache is not None:
                cache[("FK-FP (E=1)", fold)] = (m1, dt1, l1, pk)
            res = (m3, dt3, l3, pk)
        elif method_tag == "FK-FP (E=1)":
            l, dt = train_conv2d_fp(X_tr_d, Y_tr_d, X_te_d, Y_te, method="fk", hidden_dim=hd,
                                    n_blocks=4, pad=pad, reduce_factor=rf, batch_size=bs_fp,
                                    cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                    auto_layers=True, label_gain=None, ensemble_E=1, seed=fold)
            logits_np = _to_cpu_np(l)
            res = (compute_metrics(logits_np, y_te_np), float(dt), logits_np, _gpu_peak_mb())
        elif method_tag == "BP (E=1)":
            _, m, dt, _ = bp_conv2d(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te,
                                    hidden_dim=hd, n_blocks=4, max_epochs=30,
                                    batch_size=64 if hd == 64 else 128,
                                    seed=fold, channels_last=False, ensemble_E=1)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "BP (E=3)":
            _, m, dt, _ = bp_conv2d(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te,
                                    hidden_dim=hd, n_blocks=4, max_epochs=30,
                                    batch_size=64 if hd == 64 else 128,
                                    seed=fold, channels_last=False, ensemble_E=3)
            res = (m, float(dt), None, _gpu_peak_mb())
        elif method_tag == "BP (Tuned, E=1)":
            _, m, dt, _ = bp_conv2d_tuned(X_tr_d, Y_tr_d, X_va_d, Y_va_d, X_te_d, Y_te,
                                          hidden_dim=hd, n_blocks=4, seed=fold,
                                          channels_last=False, ensemble_E=1)
            res = (m, float(dt), None, _gpu_peak_mb())
        else:
            raise ValueError((ds_key, method_tag))
    return res


