"""Experiment 2: Generalisation & critical-dataset benchmarks.
Part A: CXR / OCT full-set 2D-CNN (base paper medical datasets).
Part B: Few-shot (CXR, OCT, CIFAR2) incl. dual-kernel branch showcase.
Part C: Five new critical datasets (PneumoniaMNIST, BreastMNIST, BloodMNIST,
        OrganAMNIST, ECG5000) with the SAME frozen v2 protocol (AFC on train only).
"""
import sys, os, time, argparse
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import torch
from fkfp_data import load_dataset, subsample_dataset
from fkfp_core import compute_metrics, mean_sd_pct, mean_sd_sec, set_seed
from fkfp_models import train_conv2d_fp, train_conv1d_fp
from fkfp_bp import bp_conv2d, bp_conv1d
from exp1_runner import afc_select

OUT = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
os.makedirs(OUT, exist_ok=True)


def part_a_full2d(ds_key, ds_label, n_folds=2):
    rows = []
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset(ds_key)
    # Downsample 128x128 -> 64x64 for CPU-memory-bounded full-set training
    # (layer-1 activations at 128x128 require ~2.1 GB in fp16). Few-shot runs keep 128x128.
    def _ds(x):
        x = x.permute(0, 3, 1, 2)
        x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        return x.permute(0, 2, 3, 1).contiguous()
    X_tv, X_te = _ds(X_tv), _ds(X_te)
    # AFC on train-only subsample
    tr0 = folds != 0
    Xc, Yc = X_tv[tr0], Y_tv[tr0]
    perm = torch.randperm(Xc.shape[0])[:1500]
    Xc, Yc = Xc[perm], Yc[perm]
    cfg = dict(method="fk", hidden_dim=16, n_blocks=4, pad=False, label_gain=None)
    best_cond, afc_scores = afc_select(train_conv2d_fp, Xc[:-300], Yc[:-300], Xc[-300:], Yc[-300:], cfg)
    print(f"[AFC {ds_label}] {afc_scores} -> {best_cond}", flush=True)

    configs = [
        ("RF", dict(method="rf")),
        ("FP (Base)", dict(method="base")),
        ("FK-FP v2 (final)", dict(method="fk", cond_mode=best_cond, g="tanh",
                                  orthogonal_qu=True, auto_layers=True,
                                  label_gain=None, ensemble_E=3)),
    ]
    for m_name, kw in configs:
        aucs, accs, f1s, times = [], [], [], []
        for fold in range(n_folds):
            tr_mask = folds != fold
            set_seed(fold)
            logits, t_s = train_conv2d_fp(X_tv[tr_mask], Y_tv[tr_mask], X_te, Y_te,
                                          hidden_dim=16, n_blocks=4, **kw)
            m = compute_metrics(logits, Y_te)
            aucs.append(m["auc"]); accs.append(m["acc"]); f1s.append(m["f1"]); times.append(t_s)
            print(f"  {m_name} fold {fold}: acc={m['acc']*100:.1f} auc={m['auc']*100:.1f} ({t_s:.1f}s)", flush=True)
        rows.append({"dataset": ds_label, "model": "2D-CNN", "method": m_name,
                     "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                     "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                     "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                     "time_mean": mean_sd_sec(times)[1]})
        pd.DataFrame(rows).to_csv(f"{OUT}/exp2_full_{ds_key}.csv", index=False)
    aucs, accs, f1s, times = [], [], [], []
    for fold in range(n_folds):
        tr_mask = folds != fold
        va_mask = ~tr_mask
        set_seed(fold)
        tr_m, te_m, t_s, ep = bp_conv2d(X_tv[tr_mask], Y_tv[tr_mask], X_tv[va_mask],
                                        Y_tv[va_mask], X_te, Y_te, hidden_dim=16,
                                        max_epochs=20, seed=fold, batch_size=64,
                                        channels_last=False)
        aucs.append(te_m["auc"]); accs.append(te_m["acc"]); f1s.append(te_m["f1"]); times.append(t_s)
        print(f"  BP fold {fold}: acc={te_m['acc']*100:.1f} ({t_s:.1f}s)", flush=True)
    rows.append({"dataset": ds_label, "model": "2D-CNN", "method": "BP (ref.)",
                 "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                 "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                 "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                 "time_mean": mean_sd_sec(times)[1]})
    pd.DataFrame(rows).to_csv(f"{OUT}/exp2_full_{ds_key}.csv", index=False)
    print(f"DONE part A {ds_label}", flush=True)


def part_b_fewshot(ds_key, ds_label, n_list, hdim, pad, reps=5, vit=False):
    rows = []
    if vit:
        from fkfp_models import train_vit_fp
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset(ds_key, )
        sel_tr = Y_tv[:, :2].any(dim=1); sel_te = Y_te[:, :2].any(dim=1)
        X_tv, Y_tv, folds = X_tv[sel_tr], Y_tv[sel_tr][:, :2], folds[sel_tr]
        X_te, Y_te = X_te[sel_te], Y_te[sel_te][:, :2]
    else:
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset(ds_key)
    tr0 = folds != 0
    X_pool, Y_pool = X_tv[tr0], Y_tv[tr0]

    for n_sample in n_list:
        # AFC: conditioning selected on training rows only (rep-0 draw)
        n_tr0 = max(round(n_sample * 0.8), 1)
        Xs_a, Ys_a = subsample_dataset(X_pool, Y_pool, max(n_tr0, 2), seed=1000 + n_sample)
        n_va_a = max(min(10, Xs_a.shape[0] // 4), 1)
        try:
            if vit:
                from fkfp_models import train_vit_fp as _afcf
                extra_a = dict()
                kw_a = dict(method="fk", label_gain=None)
                best_cond, _ = afc_select(_afcf, Xs_a[:-n_va_a], Ys_a[:-n_va_a],
                                          Xs_a[-n_va_a:], Ys_a[-n_va_a:], kw_a)
            else:
                extra_a = dict(hidden_dim=hdim, n_blocks=4, pad=pad, reduce_factor=0.01)
                kw_a = dict(method="fk", g="tanh", orthogonal_qu=True, auto_layers=True,
                            label_gain=None, **extra_a)
                best_cond, _ = afc_select(train_conv2d_fp, Xs_a[:-n_va_a], Ys_a[:-n_va_a],
                                          Xs_a[-n_va_a:], Ys_a[-n_va_a:], kw_a)
        except Exception:
            best_cond = "ln"
        print(f"[AFC few-shot {ds_label} N={n_sample}] -> {best_cond}", flush=True)
        for m_name, meth, kw in [
            ("RF", "rf", dict()),
            ("FP (Base)", "base", dict()),
            ("FK-FP v2 (Lin Dual)", "fk", dict(cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                               auto_layers=True, label_gain=None,
                                               head_kernel="linear", ensemble_E=1)),
            ("FK-FP v2 (RBF Dual)", "fk", dict(cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                               auto_layers=True, label_gain=None,
                                               head_kernel="rbf", ensemble_E=1)),
        ]:
            if vit and meth == "fk":
                kw = {k: kw[k] for k in ("cond_mode", "head_kernel", "ensemble_E")}
            tr_aucs, te_aucs, te_accs, times = [], [], [], []
            for rep in range(reps):
                n_tr = round(n_sample * 0.8)
                n_va = max(n_sample - n_tr, 1)
                Xs_tr, Ys_tr = subsample_dataset(X_pool, Y_pool, n_tr, seed=100 * rep + n_sample)
                Xs_va, Ys_va = subsample_dataset(X_pool, Y_pool, n_va, seed=200 * rep + n_sample)
                Xs_all = torch.cat([Xs_tr, Xs_va], dim=0)
                Ys_all = torch.cat([Ys_tr, Ys_va], dim=0)
                set_seed(rep)
                if vit:
                    logits, t_s = train_vit_fp(Xs_all, Ys_all, X_te, Y_te, method=meth, **kw)
                else:
                    logits, t_s = train_conv2d_fp(Xs_all, Ys_all, X_te, Y_te, method=meth,
                                                  hidden_dim=hdim, n_blocks=4, pad=pad,
                                                  reduce_factor=0.01, **kw)
                m = compute_metrics(logits, Y_te)
                tr_aucs.append(0.0); te_aucs.append(m["auc"]); te_accs.append(m["acc"]); times.append(t_s)
                print(f"  N={n_sample} {m_name} rep{rep}: auc={m['auc']*100:.1f} acc={m['acc']*100:.1f} ({t_s:.1f}s)", flush=True)
            rows.append({"dataset": ds_label, "n_sample": n_sample, "method": m_name,
                         "test_auc_str": mean_sd_pct(te_aucs)[0],
                         "test_acc_str": mean_sd_pct(te_accs)[0],
                         "test_auc_mean": mean_sd_pct(te_aucs)[1],
                         "test_acc_mean": mean_sd_pct(te_accs)[1],
                         "time_mean": mean_sd_sec(times)[1]})
            pd.DataFrame(rows).to_csv(f"{OUT}/exp2_fewshot_{ds_label}.csv", index=False)
        # BP reference at this shot level
        tr_aucs, te_aucs, te_accs, times = [], [], [], []
        for rep in range(reps):
            n_tr = round(n_sample * 0.8)
            n_va = max(n_sample - n_tr, 1)
            Xs_tr, Ys_tr = subsample_dataset(X_pool, Y_pool, n_tr, seed=100 * rep + n_sample)
            Xs_va, Ys_va = subsample_dataset(X_pool, Y_pool, n_va, seed=200 * rep + n_sample)
            set_seed(rep)
            from fkfp_bp import bp_conv2d
            tr_m, te_m, t_s, ep = bp_conv2d(Xs_tr, Ys_tr, Xs_va, Ys_va, X_te, Y_te,
                                            hidden_dim=hdim, lr=1e-4, patience=10,
                                            max_epochs=60, seed=rep, channels_last=False)
            te_aucs.append(te_m["auc"]); te_accs.append(te_m["acc"]); times.append(t_s)
            print(f"  N={n_sample} BP rep{rep}: auc={te_m['auc']*100:.1f} ({t_s:.1f}s)", flush=True)
        rows.append({"dataset": ds_label, "n_sample": n_sample, "method": "BP (ref.)",
                     "test_auc_str": mean_sd_pct(te_aucs)[0],
                     "test_acc_str": mean_sd_pct(te_accs)[0],
                     "test_auc_mean": mean_sd_pct(te_aucs)[1],
                     "test_acc_mean": mean_sd_pct(te_accs)[1],
                     "time_mean": mean_sd_sec(times)[1]})
        pd.DataFrame(rows).to_csv(f"{OUT}/exp2_fewshot_{ds_label}.csv", index=False)
    print(f"DONE fewshot {ds_label}", flush=True)


def part_c_new(ds_key, ds_label, model="2d", hdim=16, n_folds=2, bp=True):
    rows = []
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset(ds_key)
    tr0 = folds != 0
    Xc, Yc = X_tv[tr0], Y_tv[tr0]
    perm = torch.randperm(Xc.shape[0])[:1500]
    Xc, Yc = Xc[perm], Yc[perm]
    n_va = min(300, Xc.shape[0] // 5)
    if model == "2d":
        model_fn = train_conv2d_fp
        extra = dict(hidden_dim=hdim, n_blocks=4, pad=True)  # 28x28 inputs need padding
        bp_fn, bp_kw = bp_conv2d, dict(hidden_dim=hdim, max_epochs=30)
    else:
        model_fn = train_conv1d_fp
        extra = dict(hidden_dim=hdim, n_blocks=4)
        bp_fn, bp_kw = bp_conv1d, dict(hidden_dim=hdim, max_epochs=25)
    cfg = dict(method="fk", label_gain=None, **extra)
    best_cond, afc_scores = afc_select(model_fn, Xc[:-n_va], Yc[:-n_va], Xc[-n_va:], Yc[-n_va:], cfg)
    print(f"[AFC {ds_label}] {afc_scores} -> {best_cond}", flush=True)

    configs = [
        ("RF", dict(method="rf")),
        ("FP (Base)", dict(method="base")),
        ("FK-FP v2 (final)", dict(method="fk", cond_mode=best_cond, g="tanh",
                                  orthogonal_qu=True, auto_layers=True,
                                  label_gain=None, ensemble_E=3)),
    ]
    for m_name, kw in configs:
        aucs, accs, f1s, times = [], [], [], []
        for fold in range(n_folds):
            tr_mask = folds != fold
            set_seed(fold)
            logits, t_s = model_fn(X_tv[tr_mask], Y_tv[tr_mask], X_te, Y_te, **extra, **kw)
            m = compute_metrics(logits, Y_te)
            aucs.append(m["auc"]); accs.append(m["acc"]); f1s.append(m["f1"]); times.append(t_s)
            print(f"  {m_name} fold {fold}: acc={m['acc']*100:.1f} auc={m['auc']*100:.1f} ({t_s:.1f}s)", flush=True)
        rows.append({"dataset": ds_label, "model": "2D-CNN" if model == "2d" else "1D-CNN",
                     "method": m_name,
                     "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                     "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                     "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                     "time_mean": mean_sd_sec(times)[1]})
        pd.DataFrame(rows).to_csv(f"{OUT}/exp2_new_{ds_key}.csv", index=False)
    if bp:
        aucs, accs, f1s, times = [], [], [], []
        for fold in range(n_folds):
            tr_mask = folds != fold
            va_mask = ~tr_mask
            set_seed(fold)
            if model == "2d":
                Xtr_ = X_tv[tr_mask].permute(0, 3, 1, 2)
                Xva_ = X_tv[va_mask].permute(0, 3, 1, 2)
                Xte_ = X_te.permute(0, 3, 1, 2)
            else:
                Xtr_ = X_tv[tr_mask]   # (N, L, C) — bp_conv1d permutes internally
                Xva_ = X_tv[va_mask]
                Xte_ = X_te
            tr_m, te_m, t_s, ep = bp_fn(Xtr_, Y_tv[tr_mask], Xva_, Y_tv[va_mask], Xte_, Y_te,
                                        seed=fold, **bp_kw)
            aucs.append(te_m["auc"]); accs.append(te_m["acc"]); f1s.append(te_m["f1"]); times.append(t_s)
            print(f"  BP fold {fold}: acc={te_m['acc']*100:.1f} ({t_s:.1f}s)", flush=True)
        rows.append({"dataset": ds_label, "model": "2D-CNN" if model == "2d" else "1D-CNN",
                     "method": "BP (ref.)",
                     "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                     "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                     "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                     "time_mean": mean_sd_sec(times)[1]})
        pd.DataFrame(rows).to_csv(f"{OUT}/exp2_new_{ds_key}.csv", index=False)
    print(f"DONE new dataset {ds_label}", flush=True)


def fewshot_new(ds_key, ds_label, n_list, reps=5):
    """Few-shot on new datasets with conv2d small net (dual-kernel showcase)."""
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset(ds_key)
    tr0 = folds != 0
    X_pool, Y_pool = X_tv[tr0], Y_tv[tr0]
    rows = []
    for n_sample in n_list:
        n_tr0 = max(round(n_sample * 0.8), 1)
        Xs_a, Ys_a = subsample_dataset(X_pool, Y_pool, max(n_tr0, 2), seed=1000 + n_sample)
        n_va_a = max(min(10, Xs_a.shape[0] // 4), 1)
        try:
            kw_a = dict(method="fk", g="tanh", orthogonal_qu=True, auto_layers=True,
                        label_gain=None, hidden_dim=16, n_blocks=4)
            best_cond, _ = afc_select(train_conv2d_fp, Xs_a[:-n_va_a], Ys_a[:-n_va_a],
                                      Xs_a[-n_va_a:], Ys_a[-n_va_a:], kw_a)
        except Exception:
            best_cond = "ln"
        print(f"[AFC few-shot {ds_label} N={n_sample}] -> {best_cond}", flush=True)
        for m_name, meth, kw in [
            ("RF", "rf", dict()),
            ("FP (Base)", "base", dict()),
            ("FK-FP v2 (Lin Dual)", "fk", dict(cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                               auto_layers=True, label_gain=None,
                                               head_kernel="linear")),
            ("FK-FP v2 (RBF Dual)", "fk", dict(cond_mode=best_cond, g="tanh", orthogonal_qu=True,
                                               auto_layers=True, label_gain=None,
                                               head_kernel="rbf")),
        ]:
            te_aucs, te_accs, times = [], [], []
            for rep in range(reps):
                n_tr = round(n_sample * 0.8)
                n_va = max(n_sample - n_tr, 1)
                Xs_tr, Ys_tr = subsample_dataset(X_pool, Y_pool, n_tr, seed=100 * rep + n_sample)
                Xs_va, Ys_va = subsample_dataset(X_pool, Y_pool, n_va, seed=200 * rep + n_sample)
                Xs_all = torch.cat([Xs_tr, Xs_va], dim=0)
                Ys_all = torch.cat([Ys_tr, Ys_va], dim=0)
                set_seed(rep)
                logits, t_s = train_conv2d_fp(Xs_all, Ys_all, X_te, Y_te, method=meth,
                                              hidden_dim=16, n_blocks=4, pad=True, **kw)
                m = compute_metrics(logits, Y_te)
                te_aucs.append(m["auc"]); te_accs.append(m["acc"]); times.append(t_s)
            rows.append({"dataset": ds_label, "n_sample": n_sample, "method": m_name,
                         "test_auc_str": mean_sd_pct(te_aucs)[0],
                         "test_acc_str": mean_sd_pct(te_accs)[0],
                         "test_auc_mean": mean_sd_pct(te_aucs)[1],
                         "test_acc_mean": mean_sd_pct(te_accs)[1],
                         "time_mean": mean_sd_sec(times)[1]})
            pd.DataFrame(rows).to_csv(f"{OUT}/exp2_fewshot_{ds_label}.csv", index=False)
    print(f"DONE fewshot-new {ds_label}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["cxr", "oct", "fs_cxr", "fs_oct", "fs_cifar2",
                                     "pneumonia", "breast", "blood", "organa", "ecg5000",
                                     "fs_breast", "fs_pneumonia"])
    part = ap.parse_args().part
    if part == "cxr":
        part_a_full2d("cxr", "CXR")
    elif part == "oct":
        part_a_full2d("oct", "OCT")
    elif part == "fs_cxr":
        part_b_fewshot("cxr", "CXR", [5, 10, 20, 30, 50], 16, False)
    elif part == "fs_oct":
        part_b_fewshot("oct", "OCT", [5, 10, 20, 30, 50], 16, False)
    elif part == "fs_cifar2":
        part_b_fewshot("CIFAR10", "CIFAR2", [25, 50, 100], 32, True, reps=3, vit=True)
    elif part == "pneumonia":
        part_c_new("pneumoniamnist", "PneumoniaMNIST")
    elif part == "breast":
        part_c_new("breastmnist", "BreastMNIST")
    elif part == "blood":
        part_c_new("bloodmnist", "BloodMNIST")
    elif part == "organa":
        part_c_new("organamnist", "OrganAMNIST")
    elif part == "ecg5000":
        part_c_new("ECG5000", "ECG5000", model="1d", hdim=32)
    elif part == "fs_breast":
        fewshot_new("breastmnist", "BreastMNIST", [5, 10, 20, 40])
    elif part == "fs_pneumonia":
        fewshot_new("pneumoniamnist", "PneumoniaMNIST", [5, 10, 20, 40])
