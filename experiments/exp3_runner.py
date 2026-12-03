"""Experiment 3: Thorough ablation study.
A. Component ablation (MLP on FMNIST subsample; conv1d on PTBXL subsample)
B. Depth / width sweeps (MLP depth & bottleneck; conv1d blocks & width)
C. Sensitivity sweeps (lambda, label gain rho, ensemble E, input noise)
"""
import sys, os, time, argparse, math
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import torch
from fkfp_data import load_dataset, subsample_dataset
from fkfp_core import compute_metrics, mean_sd_pct, mean_sd_sec, set_seed
from fkfp_models import train_mlp_fp, train_conv1d_fp

OUT = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
os.makedirs(OUT, exist_ok=True)


def get_sub(ds, n, n_test=2000):
    X_tv, Y_tv, X_te, Y_te, folds = load_dataset(ds)
    idx = torch.randperm(X_tv.shape[0])[:n]
    return X_tv[idx], Y_tv[idx], X_te[:n_test], Y_te[:n_test], folds


def comp_ablation_mlp():
    Xs, Ys, Xte, Yte, _ = get_sub("FashionMNIST", 12000)
    configs = [
        ("Base FP (raw, sign, primal)", dict(method="base")),
        ("+ LN only (sign)", dict(method="fk", cond_mode="ln", g="sign", label_gain=1.0)),
        ("+ FS only (sign)", dict(method="fk", cond_mode="fs", g="sign", label_gain=1.0)),
        ("+ tanh only (raw)", dict(method="fk", cond_mode="raw", g="tanh", label_gain=1.0)),
        ("v1: LN+tanh (fixed lam)", dict(method="fk", cond_mode="ln", g="tanh", label_gain=1.0)),
        ("v2: FS+tanh+calib+GCV", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                       auto_layers=True, label_gain=None)),
        ("v2: LN+tanh+calib+GCV", dict(method="fk", cond_mode="ln", g="tanh", orthogonal_qu=True,
                                       auto_layers=True, label_gain=None)),
        ("v2 - GCV (lam=10 fixed)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                         auto_layers=False, label_gain=None)),
        ("v2 - orth U (random U)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=False,
                                        auto_layers=True, label_gain=None)),
        ("v2 + rho=1.5 (fixed)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                              auto_layers=True, label_gain=1.5)),
        ("v2 + rho=2.0 (fixed)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                              auto_layers=True, label_gain=2.0)),
        ("v2 + RGT (gamma=0.3)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                      auto_layers=True, label_gain=None, rgt_gamma=0.3)),
        ("v2 E=3 ensemble", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                 auto_layers=True, label_gain=None, ensemble_E=3)),
        ("v2 E=5 ensemble", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                 auto_layers=True, label_gain=None, ensemble_E=5)),
    ]
    rows = []
    for name, kw in configs:
        aucs, accs, times = [], [], []
        for seed in range(3):
            set_seed(seed)
            logits, t_s, _ = train_mlp_fp(Xs, Ys, Xte, Yte, hidden_dims=(1000, 1000, 1000), **kw)
            m = compute_metrics(logits, Yte)
            aucs.append(m["auc"]); accs.append(m["acc"]); times.append(t_s)
        rows.append({"dataset": "FMNIST-MLP(12k)", "variant": name,
                     "auc_str": mean_sd_pct(aucs)[0], "acc_str": mean_sd_pct(accs)[0],
                     "acc_mean": mean_sd_pct(accs)[1], "auc_mean": mean_sd_pct(aucs)[1],
                     "time_str": mean_sd_sec(times)[0]})
        print(f"{name:38s} acc={rows[-1]['acc_str']} auc={rows[-1]['auc_str']}", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/exp3a_component_mlp.csv", index=False)


def comp_ablation_conv1d():
    X_tv, Y_tv, X_te, Y_te, _ = load_dataset("ptbxl_mi")
    idx = torch.randperm(X_tv.shape[0])[:4000]
    Xs, Ys = X_tv[idx], Y_tv[idx]
    Xte, Yte = X_te, Y_te
    configs = [
        ("Base FP (raw, sign, primal)", dict(method="base")),
        ("+ LN only (sign)", dict(method="fk", cond_mode="ln", g="sign", label_gain=1.0)),
        ("+ FS only (sign)", dict(method="fk", cond_mode="fs", g="sign", label_gain=1.0)),
        ("+ tanh only (raw)", dict(method="fk", cond_mode="raw", g="tanh", label_gain=1.0)),
        ("v1: LN+tanh (fixed lam)", dict(method="fk", cond_mode="ln", g="tanh", label_gain=1.0)),
        ("v2: FS+tanh+calib+GCV", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                       auto_layers=True, label_gain=None)),
        ("v2 - GCV (lam=10 fixed)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                         auto_layers=False, label_gain=None)),
        ("v2 - orth U (random U)", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=False,
                                        auto_layers=True, label_gain=None)),
        ("v2 E=3 ensemble", dict(method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                 auto_layers=True, label_gain=None, ensemble_E=3)),
    ]
    rows = []
    for name, kw in configs:
        set_seed(0)
        logits, t_s = train_conv1d_fp(Xs, Ys, Xte, Yte, hidden_dim=32, n_blocks=4, **kw)
        m = compute_metrics(logits, Yte)
        rows.append({"dataset": "PTBXL-1D-CNN(4k)", "variant": name,
                     "acc_str": f"{m['acc']*100:.1f}", "auc_str": f"{m['auc']*100:.1f}",
                     "acc_mean": m["acc"] * 100, "auc_mean": m["auc"] * 100,
                     "time_str": f"{t_s:.2f}"})
        print(f"{name:38s} acc={m['acc']*100:.1f} auc={m['auc']*100:.1f} ({t_s:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/exp3a_component_conv1d.csv", index=False)


def depth_width_sweeps():
    Xs, Ys, Xte, Yte, _ = get_sub("FashionMNIST", 12000)
    rows = []
    for depth in (1, 2, 3, 4):
        aucs, accs = [], []
        for seed in (0, 1):
            set_seed(seed)
            logits, _, _ = train_mlp_fp(Xs, Ys, Xte, Yte, hidden_dims=tuple([1000] * depth),
                                        method="fk", cond_mode="fs", g="tanh",
                                        orthogonal_qu=True, auto_layers=True, label_gain=None)
            m = compute_metrics(logits, Yte)
            aucs.append(m["auc"]); accs.append(m["acc"])
        rows.append({"sweep": "depth", "value": f"{depth}x1000", "method": "FK-FP v2",
                     "acc_str": mean_sd_pct(accs)[0], "auc_str": mean_sd_pct(aucs)[0],
                     "acc_mean": mean_sd_pct(accs)[1]})
        print(f"depth {depth}: {rows[-1]['acc_str']}", flush=True)
    for m3 in (100, 200, 400, 800, 1000):
        aucs, accs = [], []
        for seed in (0, 1):
            set_seed(seed)
            logits, _, _ = train_mlp_fp(Xs, Ys, Xte, Yte, hidden_dims=(1000, 1000, m3),
                                        method="fk", cond_mode="fs", g="tanh",
                                        orthogonal_qu=True, auto_layers=True, label_gain=None)
            m = compute_metrics(logits, Yte)
            aucs.append(m["auc"]); accs.append(m["acc"])
        rows.append({"sweep": "bottleneck m3", "value": str(m3), "method": "FK-FP v2",
                     "acc_str": mean_sd_pct(accs)[0], "auc_str": mean_sd_pct(aucs)[0],
                     "acc_mean": mean_sd_pct(accs)[1]})
        print(f"m3 {m3}: {rows[-1]['acc_str']}", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/exp3b_depth_width_mlp.csv", index=False)

    # conv1d blocks/width on PTBXL subsample
    X_tv, Y_tv, X_te, Y_te, _ = load_dataset("ptbxl_mi")
    idx = torch.randperm(X_tv.shape[0])[:4000]
    Xs, Ys = X_tv[idx], Y_tv[idx]
    rows2 = []
    for nb in (2, 3, 4):
        set_seed(0)
        logits, t_s = train_conv1d_fp(Xs, Ys, X_te, Y_te, hidden_dim=32, n_blocks=nb,
                                      method="fk", cond_mode="fs", g="tanh",
                                      orthogonal_qu=True, auto_layers=True, label_gain=1.0)
        m = compute_metrics(logits, Y_te)
        rows2.append({"sweep": "blocks", "value": str(nb), "method": "FK-FP v2",
                      "acc_str": f"{m['acc']*100:.1f}", "auc_str": f"{m['auc']*100:.1f}",
                      "acc_mean": m["acc"] * 100, "time_str": f"{t_s:.1f}"})
        print(f"blocks {nb}: {m['acc']*100:.1f}", flush=True)
        pd.DataFrame(rows2).to_csv(f"{OUT}/exp3b_depth_width_conv1d.csv", index=False)
    for hd in (16, 32, 64):
        set_seed(0)
        logits, t_s = train_conv1d_fp(Xs, Ys, X_te, Y_te, hidden_dim=hd, n_blocks=4,
                                      method="fk", cond_mode="fs", g="tanh",
                                      orthogonal_qu=True, auto_layers=True, label_gain=1.0)
        m = compute_metrics(logits, Y_te)
        rows2.append({"sweep": "width", "value": str(hd), "method": "FK-FP v2",
                      "acc_str": f"{m['acc']*100:.1f}", "auc_str": f"{m['auc']*100:.1f}",
                      "acc_mean": m["acc"] * 100, "time_str": f"{t_s:.1f}"})
        print(f"width {hd}: {m['acc']*100:.1f}", flush=True)
        pd.DataFrame(rows2).to_csv(f"{OUT}/exp3b_depth_width_conv1d.csv", index=False)


def sensitivity():
    Xs, Ys, Xte, Yte, _ = get_sub("FashionMNIST", 12000)
    rows = []
    # lambda sweep (fixed lambda, no GCV, E=1)
    for lam in (0.01, 0.1, 1.0, 5.0, 10.0, 40.0, 80.0):
        set_seed(0)
        logits, _, _ = train_mlp_fp(Xs, Ys, Xte, Yte, hidden_dims=(1000, 1000, 1000),
                                    method="base", reg_factor=lam)
        m = compute_metrics(logits, Yte)
        rows.append({"sweep": "lambda", "value": str(lam), "method": "FP (Base)",
                     "acc_str": f"{m['acc']*100:.1f}", "acc_mean": m["acc"] * 100})
        set_seed(0)
        logits, _, _ = train_mlp_fp(Xs, Ys, Xte, Yte, hidden_dims=(1000, 1000, 1000),
                                    method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                    auto_layers=False, reg_factor=lam, label_gain=None)
        m = compute_metrics(logits, Yte)
        rows.append({"sweep": "lambda", "value": str(lam), "method": "FK-FP v2",
                     "acc_str": f"{m['acc']*100:.1f}", "acc_mean": m["acc"] * 100})
        print(f"lam {lam}: base={rows[-2]['acc_str']} v2={rows[-1]['acc_str']}", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/exp3c_sensitivity.csv", index=False)
    # rho sweep
    rows2 = []
    for rho in (0.5, 1.0, 1.5, 2.0, 3.0):
        set_seed(0)
        logits, _, _ = train_mlp_fp(Xs, Ys, Xte, Yte, hidden_dims=(1000, 1000, 1000),
                                    method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                    auto_layers=True, label_gain=rho)  # fixed-rho sweep row
        m = compute_metrics(logits, Yte)
        rows2.append({"sweep": "label_gain_rho", "value": str(rho), "method": "FK-FP v2",
                      "acc_str": f"{m['acc']*100:.1f}", "acc_mean": m["acc"] * 100})
        print(f"rho {rho}: {m['acc']*100:.1f}", flush=True)
        pd.DataFrame(rows2).to_csv(f"{OUT}/exp3c_rho.csv", index=False)
    # E sweep
    rows3 = []
    for E in (1, 2, 3, 5, 7):
        set_seed(0)
        logits, t_s, _ = train_mlp_fp(Xs, Ys, Xte, Yte, hidden_dims=(1000, 1000, 1000),
                                      method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                      auto_layers=True, label_gain=1.0, ensemble_E=E)
        m = compute_metrics(logits, Yte)
        rows3.append({"sweep": "ensemble_E", "value": str(E), "method": "FK-FP v2",
                      "acc_str": f"{m['acc']*100:.1f}", "acc_mean": m["acc"] * 100,
                      "time_str": f"{t_s:.2f}"})
        print(f"E {E}: {m['acc']*100:.1f} ({t_s:.1f}s)", flush=True)
        pd.DataFrame(rows3).to_csv(f"{OUT}/exp3c_ensemble.csv", index=False)
    # noise robustness
    rows4 = []
    for sigma in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        Xs_n = Xs + sigma * torch.randn_like(Xs)
        Xte_n = Xte + sigma * torch.randn_like(Xte)
        set_seed(0)
        logits, _, _ = train_mlp_fp(Xs_n, Ys, Xte_n, Yte, hidden_dims=(1000, 1000, 1000),
                                    method="base")
        m1 = compute_metrics(logits, Yte)
        set_seed(0)
        logits, _, _ = train_mlp_fp(Xs_n, Ys, Xte_n, Yte, hidden_dims=(1000, 1000, 1000),
                                    method="fk", cond_mode="fs", g="tanh", orthogonal_qu=True,
                                    auto_layers=True, label_gain=1.0, ensemble_E=3)
        m2 = compute_metrics(logits, Yte)
        rows4.append({"sweep": "noise_sigma", "value": str(sigma), "method": "FP (Base)",
                      "acc_str": f"{m1['acc']*100:.1f}", "acc_mean": m1["acc"] * 100})
        rows4.append({"sweep": "noise_sigma", "value": str(sigma), "method": "FK-FP v2",
                      "acc_str": f"{m2['acc']*100:.1f}", "acc_mean": m2["acc"] * 100})
        print(f"sigma {sigma}: base={m1['acc']*100:.1f} v2={m2['acc']*100:.1f}", flush=True)
        pd.DataFrame(rows4).to_csv(f"{OUT}/exp3c_noise.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["comp_mlp", "comp_conv", "sweeps", "sens"])
    part = ap.parse_args().part
    if part == "comp_mlp":
        comp_ablation_mlp()
    elif part == "comp_conv":
        comp_ablation_conv1d()
    elif part == "sweeps":
        depth_width_sweeps()
    elif part == "sens":
        sensitivity()
