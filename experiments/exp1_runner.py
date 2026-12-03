"""Experiment 1: Main benchmarks on the five base-paper datasets.
Protocol identical to base paper Table 1 (folds from fp_datasets; fixed test sets).
Methods: RF, FP (Base), FK-FP v1 (user's), FK-FP v2 (final), BP (ref.).
"""
import sys, os, time, argparse
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import torch
from fkfp_data import load_dataset, subsample_dataset
from fkfp_core import compute_metrics, mean_sd_pct, mean_sd_sec, set_seed
from fkfp_models import train_mlp_fp, train_conv1d_fp, train_conv2d_fp, train_vit_fp
from fkfp_bp import bp_mlp, bp_conv1d, bp_conv2d

OUT = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
os.makedirs(OUT, exist_ok=True)


def _merge_rows(path, row):
    import pandas as pd
    try:
        old = pd.read_csv(path)
        old = old[old["method"] != row["method"]]
    except Exception:
        old = pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)


def afc_select(model_fn, X_tr, Y_tr, X_va, Y_va, full_kwargs, seed=0):
    """Adaptive Feature Conditioning: choose LN vs FS on an internal validation split
    drawn from TRAINING data only. Returns the winning cond_mode and val scores."""
    scores = {}
    for cond in ("ln", "fs", "raw"):
        kw = dict(full_kwargs)
        kw["cond_mode"] = cond
        kw["ensemble_E"] = 1
        set_seed(seed)
        out = model_fn(X_tr, Y_tr, X_va, Y_va, **kw)
        logits = out[0]
        m = compute_metrics(logits, Y_va)
        scores[cond] = m["auc"] + m["acc"]
    best = max(scores, key=scores.get)
    return best, scores


def run(dataset, only=None):
    rows = []
    t_start = time.time()

    if dataset == "fmnist":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("FashionMNIST")
        n_folds, model_kw, bp_fn, bp_kw = 5, {}, bp_mlp, dict(hidden=(1000, 1000, 1000))
        model_fn, fam = train_mlp_fp, "MLP (3x1000)"

        # AFC selection on training data only (fold 0 held in; last 20% of it as val)
        tr_mask0 = folds != 0
        Xc, Yc = X_tv[tr_mask0], Y_tv[tr_mask0]
        n = Xc.shape[0]
        perm = torch.randperm(n)[:6000]
        Xc_s, Yc_s = Xc[perm], Yc[perm]
        n_va = 1200
        cfg = dict(hidden_dims=(1000, 1000, 1000), method="fk", g="tanh",
                   orthogonal_qu=True, auto_layers=True, label_gain=None)
        best_cond, afc_scores = afc_select(train_mlp_fp, Xc_s[:-n_va], Yc_s[:-n_va],
                                           Xc_s[-n_va:], Yc_s[-n_va:], cfg)
        print(f"[AFC] scores={afc_scores} -> cond={best_cond}", flush=True)

        configs = [
            ("RF", dict(method="rf")),
            ("FP (Base)", dict(method="base")),
            ("FK-FP v1 (LN)", dict(method="fk", cond_mode="ln", g="tanh", label_gain=1.0)),
            ("FK-FP v2 (final)", dict(method="fk", cond_mode=best_cond, g="tanh",
                                      orthogonal_qu=True, auto_layers=True,
                                      label_gain=None, ensemble_E=3)),
        ]
        for m_name, kw in configs:
            if only and m_name not in only:
                continue
            aucs, accs, f1s, times = [], [], [], []
            for fold in range(n_folds):
                tr_mask = folds != fold
                set_seed(fold)
                logits, t_s, _ = train_mlp_fp(X_tv[tr_mask], Y_tv[tr_mask], X_te, Y_te,
                                              hidden_dims=(1000, 1000, 1000), **kw)
                m = compute_metrics(logits, Y_te)
                aucs.append(m["auc"]); accs.append(m["acc"]); f1s.append(m["f1"]); times.append(t_s)
                print(f"  fold {fold}: acc={m['acc']*100:.1f} auc={m['auc']*100:.1f} ({t_s:.1f}s)", flush=True)
            rows.append({"dataset": "FMNIST", "model": fam, "method": m_name,
                         "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                         "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                         "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                         "time_mean": mean_sd_sec(times)[1]})
            _merge_rows(f"{OUT}/exp1_{dataset}.csv", rows[-1])
        aucs, accs, f1s, times = [], [], [], []
        for fold in range(3 if (not only or "BP (ref.)" in only) else 0):
            tr_mask = folds != fold
            va_mask = ~tr_mask
            set_seed(fold)
            tr_m, te_m, t_s, ep = bp_mlp(X_tv[tr_mask], Y_tv[tr_mask], X_tv[va_mask],
                                         Y_tv[va_mask], X_te, Y_te, seed=fold, **bp_kw)
            aucs.append(te_m["auc"]); accs.append(te_m["acc"]); f1s.append(te_m["f1"]); times.append(t_s)
            print(f"  BP fold {fold}: acc={te_m['acc']*100:.1f} ({t_s:.1f}s)", flush=True)
        if aucs:
            rows.append({"dataset": "FMNIST", "model": fam, "method": "BP (ref.)",
                     "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                     "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                     "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                     "time_mean": mean_sd_sec(times)[1]})

    elif dataset in ("promoters", "ptbxl"):
        ds_key = "human_nontata_promoters" if dataset == "promoters" else "ptbxl_mi"
        ds_label = "Promoters" if dataset == "promoters" else "PTBXL-MI"
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset(ds_key)
        X_tv = X_tv.half()  # fp16 storage: full PTBXL tensor is ~440 MB in fp32
        n_folds = 3
        model_fn, fam = train_conv1d_fp, "1D-CNN"

        tr_mask0 = folds != 0
        Xc, Yc = X_tv[tr_mask0], Y_tv[tr_mask0]
        n = Xc.shape[0]
        perm = torch.randperm(n)[:3000]
        Xc_s, Yc_s = Xc[perm], Yc[perm]
        n_va = 600
        cfg = dict(method="fk", g="tanh", orthogonal_qu=True, auto_layers=True, label_gain=None)
        best_cond, afc_scores = afc_select(train_conv1d_fp, Xc_s[:-n_va], Yc_s[:-n_va],
                                           Xc_s[-n_va:], Yc_s[-n_va:], cfg)
        print(f"[AFC] scores={afc_scores} -> cond={best_cond}", flush=True)

        configs = [
            ("RF", dict(method="rf")),
            ("FP (Base)", dict(method="base")),
            ("FK-FP v1 (LN)", dict(method="fk", cond_mode="ln", g="tanh", label_gain=1.0)),
            ("FK-FP v2 (final)", dict(method="fk", cond_mode=best_cond, g="tanh",
                                      orthogonal_qu=True, auto_layers=True,
                                      label_gain=None, ensemble_E=3)),
        ]
        for m_name, kw in configs:
            if only and m_name not in only:
                continue
            aucs, accs, f1s, times = [], [], [], []
            for fold in range(n_folds):
                tr_mask = folds != fold
                set_seed(fold)
                logits, t_s = train_conv1d_fp(X_tv[tr_mask], Y_tv[tr_mask], X_te, Y_te,
                                              hidden_dim=32, n_blocks=4, **kw)
                m = compute_metrics(logits, Y_te)
                aucs.append(m["auc"]); accs.append(m["acc"]); f1s.append(m["f1"]); times.append(t_s)
                print(f"  fold {fold}: acc={m['acc']*100:.1f} auc={m['auc']*100:.1f} ({t_s:.1f}s)", flush=True)
            rows.append({"dataset": ds_label, "model": fam, "method": m_name,
                         "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                         "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                         "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                         "time_mean": mean_sd_sec(times)[1]})
            pd.DataFrame(rows).to_csv(f"{OUT}/exp1_partial.csv", index=False)
        aucs, accs, f1s, times = [], [], [], []
        for fold in range(3):
            tr_mask = folds != fold
            va_mask = ~tr_mask
            set_seed(fold)
            tr_m, te_m, t_s, ep = bp_conv1d(X_tv[tr_mask].float(), Y_tv[tr_mask], X_tv[va_mask].float(),
                                            Y_tv[va_mask], X_te, Y_te, seed=fold)
            aucs.append(te_m["auc"]); accs.append(te_m["acc"]); f1s.append(te_m["f1"]); times.append(t_s)
            print(f"  BP fold {fold}: acc={te_m['acc']*100:.1f} ({t_s:.1f}s)", flush=True)
        if aucs:
            rows.append({"dataset": ds_label, "model": fam, "method": "BP (ref.)",
                     "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                     "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                     "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                     "time_mean": mean_sd_sec(times)[1]})

    elif dataset == "cifar2":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("CIFAR10")
        sel_tv = Y_tv[:, :2].any(dim=1)
        sel_te = Y_te[:, :2].any(dim=1)
        X_tv, Y_tv, folds = X_tv[sel_tv], Y_tv[sel_tv][:, :2], folds[sel_tv]
        X_te, Y_te = X_te[sel_te], Y_te[sel_te][:, :2]
        n_folds = 3
        model_fn, fam = train_vit_fp, "2D-ViT"

        # AFC for ViT between ln/fs on train-only subsample
        tr_mask0 = folds != 0
        Xc, Yc = X_tv[tr_mask0], Y_tv[tr_mask0]
        perm = torch.randperm(Xc.shape[0])[:2000]
        Xc_s, Yc_s = Xc[perm], Yc[perm]
        cfg = dict(method="fk")
        best_cond, afc_scores = afc_select(train_vit_fp, Xc_s[:-400], Yc_s[:-400],
                                           Xc_s[-400:], Yc_s[-400:], cfg)
        print(f"[AFC] scores={afc_scores} -> cond={best_cond}", flush=True)

        configs = [
            ("RF", dict(method="rf")),
            ("FP (Base)", dict(method="base")),
            ("FK-FP v1 (LN)", dict(method="fk", cond_mode="ln")),
            ("FK-FP v2 (final)", dict(method="fk", cond_mode=best_cond, ensemble_E=3)),
        ]
        for m_name, kw in configs:
            if only and m_name not in only:
                continue
            aucs, accs, f1s, times = [], [], [], []
            for fold in range(n_folds):
                tr_mask = folds != fold
                set_seed(fold)
                logits, t_s = train_vit_fp(X_tv[tr_mask], Y_tv[tr_mask], X_te, Y_te, **kw)
                m = compute_metrics(logits, Y_te)
                aucs.append(m["auc"]); accs.append(m["acc"]); f1s.append(m["f1"]); times.append(t_s)
                print(f"  fold {fold}: acc={m['acc']*100:.1f} auc={m['auc']*100:.1f} ({t_s:.1f}s)", flush=True)
            rows.append({"dataset": "CIFAR2", "model": fam, "method": m_name,
                         "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                         "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                         "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                         "time_mean": mean_sd_sec(times)[1]})
            pd.DataFrame(rows).to_csv(f"{OUT}/exp1_partial.csv", index=False)

    elif dataset == "cifar10":
        X_tv, Y_tv, X_te, Y_te, folds = load_dataset("CIFAR10")
        tr_mask = folds != 0
        X_tr, Y_tr = X_tv[tr_mask].half(), Y_tv[tr_mask]
        del X_tv  # free the 614 MB fp32 trainval tensor
        n_reps = 3
        model_fn, fam = train_conv2d_fp, "2D-CNN"

        # AFC on 1500-sample subset, train-only
        Xs0, Ys0 = subsample_dataset(X_tr, Y_tr, 150, seed=99)
        n_va = 300
        cfg = dict(method="fk", hidden_dim=64, n_blocks=4, pad=True, reduce_factor=0.01,
                   label_gain=None)
        best_cond, afc_scores = afc_select(train_conv2d_fp, Xs0[:-n_va], Ys0[:-n_va],
                                           Xs0[-n_va:], Ys0[-n_va:], cfg)
        print(f"[AFC] scores={afc_scores} -> cond={best_cond}", flush=True)

        configs = [
            ("RF", dict(method="rf")),
            ("FP (Base)", dict(method="base")),
            ("FK-FP v1 (LN)", dict(method="fk", cond_mode="ln", g="tanh", label_gain=1.0)),
            ("FK-FP v2 (final)", dict(method="fk", cond_mode=best_cond, g="tanh",
                                      orthogonal_qu=True, auto_layers=True,
                                      label_gain=None, ensemble_E=3)),
        ]
        for m_name, kw in configs:
            if only and m_name not in only:
                continue
            aucs, accs, f1s, times = [], [], [], []
            for rep in range(n_reps):
                Xs, Ys = subsample_dataset(X_tr, Y_tr, 1000, seed=rep)
                set_seed(rep)
                logits, t_s = train_conv2d_fp(Xs, Ys, X_te, Y_te, hidden_dim=64,
                                              n_blocks=4, pad=True, reduce_factor=0.01,
                                              batch_size=50, **kw)
                m = compute_metrics(logits, Y_te)
                aucs.append(m["auc"]); accs.append(m["acc"]); f1s.append(m["f1"]); times.append(t_s)
                print(f"  rep {rep}: acc={m['acc']*100:.1f} auc={m['auc']*100:.1f} ({t_s:.1f}s)", flush=True)
                pd.DataFrame(rows).to_csv(f"{OUT}/exp1_partial.csv", index=False)
            rows.append({"dataset": "CIFAR10", "model": fam, "method": m_name,
                         "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                         "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                         "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                         "time_mean": mean_sd_sec(times)[1]})
        aucs, accs, f1s, times = [], [], [], []
        for rep in range(2 if (not only or "BP (ref.)" in only) else 0):
            Xs, Ys = subsample_dataset(X_tr, Y_tr, 1000, seed=rep)
            n_va = 200
            perm = torch.randperm(Xs.shape[0])
            Xva, Yva = Xs[perm[:n_va]], Ys[perm[:n_va]]
            Xtr2 = torch.cat([Xs[perm[n_va:]], Xva[:100]], dim=0).float()
            Ytr2 = torch.cat([Ys[perm[n_va:]], Yva[:100]], dim=0)
            set_seed(rep)
            tr_m, te_m, t_s, ep = bp_conv2d(Xtr2, Ytr2, Xva[100:].float(), Yva[100:],
                                            X_te, Y_te, hidden_dim=64, max_epochs=25,
                                            seed=rep, batch_size=64)
            aucs.append(te_m["auc"]); accs.append(te_m["acc"]); f1s.append(te_m["f1"]); times.append(t_s)
            print(f"  BP rep {rep}: acc={te_m['acc']*100:.1f} ({t_s:.1f}s)", flush=True)
        if aucs:
            rows.append({"dataset": "CIFAR10", "model": fam, "method": "BP (ref.)",
                     "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                     "f1_str": mean_sd_pct(f1s)[0], "time_str": mean_sd_sec(times)[0],
                     "auc_mean": mean_sd_pct(aucs)[1], "acc_mean": mean_sd_pct(accs)[1],
                     "time_mean": mean_sd_sec(times)[1]})

    out_csv = f"{OUT}/exp1_{dataset}.csv"
    try:
        old = pd.read_csv(out_csv)
        old = old[~old["method"].isin([r["method"] for r in rows])]
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(out_csv, index=False)
    except Exception:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"DONE {dataset} in {(time.time()-t_start)/60:.1f} min -> {out_csv}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["fmnist", "promoters", "ptbxl", "cifar2", "cifar10"])
    ap.add_argument("--only", default=None, help="comma-separated method names to run")
    args = ap.parse_args()
    keymap = {"rf": "RF", "base": "FP (Base)", "v1": "FK-FP v1 (LN)",
              "v2": "FK-FP v2 (final)", "bp": "BP (ref.)"}
    only = [keymap[m.strip()] for m in args.only.split(",")] if args.only else None
    run(args.dataset, only=only)
