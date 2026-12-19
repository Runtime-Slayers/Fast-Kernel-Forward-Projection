"""Generate publication-grade figures (PDF for NCAA manuscript + PNG for GitHub README)
directly from verified empirical CSV/JSON files in results/.

Design rules enforcing readability (Referee Minor Comment #1):
  - Base font >= 9.5 pt, tick labels >= 8.5 pt, axis titles >= 10 pt, titles >= 10.5 pt
  - Generous figure dimensions and clean legends (outside or non-overlapping)
  - 95% CI or +-SD error bars shown explicitly where fold/seed data exist
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
PAPER_FIG_DIR = os.environ.get(
    "FKFP_PAPER_FIG_DIR",
    "/Users/saranboddu/Desktop/Amrita/Year_3/Sem_6/Maths/Work/FP_Modified/Mine/top pick explained/Springer_From_Milton_sir/figures",
)
os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.8,
    "figure.titlesize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

COLORS = {
    "RF": "#7f8c8d",
    "K-ELM": "#8e44ad",
    "LS": "#d35400",
    "FP (Base, E=1)": "#3498db",
    "FP (Base+Pool, E=3)": "#1abc9c",
    "FK-FP (E=1)": "#1f618d",
    "FK-FP (E=3)": "#0b5345",
    "BP (E=1)": "#c0392b",
    "BP (Tuned, E=1)": "#e74c3c",
}


def _save(fig, name_no_ext):
    pdf_path = os.path.join(PAPER_FIG_DIR, f"{name_no_ext}.pdf")
    png_path = os.path.join(ASSETS_DIR, f"{name_no_ext}.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


def _load_summary(key):
    p = os.path.join(RES_DIR, f"referee_summary_{key}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def fig3_main_benchmarks():
    """Paired 5-fold benchmark accuracy & AUC across base and biomedical tasks."""
    keys = [
        ("fmnist", "FMNIST\n(MLP)"),
        ("promoters", "Promoters\n(1D-CNN)"),
        ("ptbxl", "PTBXL-MI\n(1D-CNN)"),
        ("cifar2", "CIFAR2\n(2D-ViT)"),
        ("cifar10", "CIFAR10\n(2D-CNN)"),
        ("cxr", "CXR\n(2D-CNN)"),
        ("oct", "OCT\n(2D-CNN)"),
        ("ecg5000", "ECG5000\n(1D-CNN)"),
        ("blood", "Blood\n(2D-CNN)"),
        ("breast", "Breast\n(2D-CNN)"),
        ("organa", "OrganA\n(2D-CNN)"),
        ("pneumonia", "Pneumonia\n(2D-CNN)"),
    ]
    present = [(k, lbl, _load_summary(k)) for k, lbl in keys]
    present = [(k, lbl, df) for k, lbl, df in present if df is not None]
    if not present:
        return

    methods = ["RF", "LS", "FP (Base, E=1)", "FK-FP (E=1)", "FK-FP (E=3)", "BP (E=1)"]
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), sharex=True)
    x = np.arange(len(present))
    w = 0.13

    for ax, metric, title in [
        (axes[0], "acc", "Classification Accuracy (%, 5-Fold Mean ± SD)"),
        (axes[1], "auc", "Macro-Averaged ROC-AUC (%, 5-Fold Mean ± SD)"),
    ]:
        for i, m in enumerate(methods):
            vals, errs = [], []
            for k, _, df in present:
                sub = df[df["method"] == m]
                if len(sub) == 0 and m == "BP (E=1)":
                    sub = df[df["method"] == "BP (Tuned, E=1)"]
                vals.append(float(sub[f"{metric}_mean"].iloc[0]) if len(sub) else np.nan)
                errs.append(float(sub[f"{metric}_sd"].iloc[0]) if len(sub) else 0.0)
            offset = (i - (len(methods) - 1) / 2.0) * w
            ax.bar(
                x + offset, vals, width=w, yerr=errs, capsize=2,
                color=COLORS.get(m, "#333333"), edgecolor="white", linewidth=0.5,
                label=m if ax is axes[0] else None, alpha=0.92,
            )
        ax.set_ylabel(f"{metric.upper()} (%)")
        ax.set_title(title, pad=6)
        ax.set_ylim(20 if metric == "acc" else 40, 103)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl, _ in present])
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=6, frameon=True)
    fig.tight_layout()
    _save(fig, "fig3_main_benchmarks")


def fig4_fewshot():
    """Matched-E (E=1 vs E=3) few-shot AUC curves on CXR, OCT, CIFAR2, BreastMNIST, PneumoniaMNIST."""
    ds_list = [
        ("cxr", "CXR (2D-CNN)"),
        ("oct", "OCT (2D-CNN)"),
        ("cifar2", "CIFAR2 (2D-ViT)"),
        ("breast", "BreastMNIST (2D-CNN)"),
        ("pneumonia", "PneumoniaMNIST (2D-CNN)"),
    ]
    loaded = [(k, t, os.path.join(RES_DIR, f"referee_fewshot_{k}.csv")) for k, t in ds_list]
    loaded = [(k, t, pd.read_csv(p)) for k, t, p in loaded if os.path.exists(p)]
    if not loaded:
        return

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    axes_flat = axes.ravel()
    styles = [
        ("RF", 1, ":", "o", "#7f8c8d", "RF (E=1)"),
        ("FP (Base)", 1, ":", "s", "#5dade2", "Base FP (E=1)"),
        ("FP (Base)", 3, "--", "s", "#2e86c1", "Base FP (E=3)"),
        ("FK-FP (Lin Dual)", 1, "-", "^", "#1f618d", "FK-FP Lin (E=1)"),
        ("FK-FP (Lin Dual)", 3, "-", "D", "#0b5345", "FK-FP Lin (E=3)"),
        ("FK-FP (RBF Dual)", 3, "-.", "v", "#16a085", "FK-FP RBF (E=3)"),
        ("BP (ref.)", 1, ":", "x", "#e74c3c", "BP ref. (E=1)"),
        ("BP (ref.)", 3, "--", "+", "#922b21", "BP ref. (E=3)"),
    ]
    for idx, (k, title, df) in enumerate(loaded):
        ax = axes_flat[idx]
        for mname, eval_, ls_, mk_, col_, lbl in styles:
            sub = df[(df["method"] == mname) & (df["E"] == eval_)]
            if len(sub) == 0:
                continue
            g = sub.groupby("n_sample")["auc"].agg(["mean", "std"]).reset_index()
            ax.errorbar(
                g["n_sample"], g["mean"], yerr=g["std"], linestyle=ls_, marker=mk_,
                color=col_, linewidth=1.8, markersize=5.5, capsize=3,
                label=lbl if idx == 0 else None,
            )
        ax.set_title(title)
        ax.set_xlabel("Samples per Class ($N_c$)")
        ax.set_ylabel("Test ROC-AUC (%)")
        ax.set_ylim(38, 100)

    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[-1].legend(handles, labels, loc="center", frameon=True, title="Matched-E Regimes", fontsize=9.5)
    fig.tight_layout()
    _save(fig, "fig4_fewshot")


def fig5_ablations():
    """Component & head attribution ablations + FMNIST 12k vs 48k reconciliation."""
    panels = []
    for k, title in [
        ("fmnist", "FMNIST-12k vs. Full 48k MLP Ablation"),
        ("promoters", "Promoters 1D-CNN Attribution"),
        ("breast", "BreastMNIST 2D-CNN Attribution"),
        ("cifar10", "CIFAR10 2D-CNN Attribution"),
    ]:
        p = os.path.join(RES_DIR, f"referee_ablation_{k}.csv")
        if os.path.exists(p):
            panels.append((k, title, pd.read_csv(p)))
    if not panels:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    axes_flat = axes.ravel()
    for idx, (k, title, df) in enumerate(panels):
        ax = axes_flat[idx]
        if k == "fmnist":
            s12 = df[df["dataset"] == "FMNIST-12k"].groupby("variant")["acc"].agg(["mean", "std"])
            s48 = df[df["dataset"] == "FMNIST-Full48k"].groupby("variant")["acc"].agg(["mean", "std"])
            order = [v for v in df["variant"].unique() if v in s12.index]
            y = np.arange(len(order))
            ax.barh(y + 0.18, s12.loc[order, "mean"], xerr=s12.loc[order, "std"], height=0.34, color="#5499c7", label="12k Train Split")
            ax.barh(y - 0.18, s48.loc[order, "mean"], xerr=s48.loc[order, "std"], height=0.34, color="#0b5345", label="Full 48k Train")
            ax.set_yticks(y)
            ax.set_yticklabels(order)
            ax.set_xlim(81.5, 88.2)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
        else:
            agg = df.groupby("variant")["auc"].agg(["mean", "std"])
            order = list(df["variant"].unique())
            y = np.arange(len(order))
            cols = ["#3498db" if "Base" in v else ("#e67e22" if "- " in v or "cond=" in v else "#0b5345") for v in order]
            ax.barh(y, agg.loc[order, "mean"], xerr=agg.loc[order, "std"], height=0.62, color=cols, capsize=2.5)
            ax.set_yticks(y)
            ax.set_yticklabels(order)
            ax.set_xlabel("Test ROC-AUC (%)")
        if k == "fmnist":
            ax.set_xlabel("Test Accuracy (%)")
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, "fig5_ablation")


def fig6_complexity_and_readouts():
    """4-panel quantitative evidence: Primal/Dual scaling, precision, GCV vs Val, Layerwise readouts."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8))

    p_scale = os.path.join(RES_DIR, "theory_primal_dual_precision.csv")
    if os.path.exists(p_scale):
        df = pd.read_csv(p_scale)
        ax = axes[0, 0]
        ax.plot(df["N"], df["primal_ms"], "s-", color="#c0392b", linewidth=2, label="Primal Ridge ($m=1024$)")
        ax.plot(df["N"], df["dual_ms"], "o-", color="#0b5345", linewidth=2, label="Dual Kernel ($N \\times N$)")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.axvline(1024, color="#555", linestyle=":", linewidth=1.2)
        ax.set_xlabel("Sample Count $N$ (log scale)")
        ax.set_ylabel("Solve Time (ms, log scale)")
        ax.set_title("(a) Primal vs. Dual Wall-Clock Crossover ($m=1024$)")
        ax.legend(frameon=True)

        ax2 = axes[0, 1]
        ax2.plot(df["N"], df["diff_fp32"], "^--", color="#d35400", linewidth=2, label=r"float32 Gram ($\max|W_{P}-W_{D}|$)")
        ax2.plot(df["N"], df["diff_fp64"], "o-", color="#1f618d", linewidth=2, label="float64 Gram (Machine Precision)")
        ax2.set_xscale("log", base=2); ax2.set_yscale("log")
        ax2.set_xlabel("Sample Count $N$ (log scale)")
        ax2.set_ylabel("Max Weight Discrepancy $\\|W_P - W_D\\|_\\infty$")
        ax2.set_title("(b) Exact Primal–Dual Equivalence Error")
        ax2.legend(frameon=True)

    p_ro = os.path.join(RES_DIR, "theory_local_readouts.csv")
    if os.path.exists(p_ro):
        df = pd.read_csv(p_ro)
        ax = axes[1, 0]
        for ds, col, mk, xpos in [
            ("FMNIST MLP", "#1f618d", "o", [0, 1, 2, 4]),
            ("ECG5000 1D-CNN", "#0b5345", "s", [0, 1, 2, 3, 4]),
        ]:
            sub = df[df["dataset"] == ds]
            order = list(sub["layer"].unique())
            agg = sub.groupby("layer")["acc"].agg(["mean", "std"]).loc[order]
            ax.errorbar(xpos[:len(order)], agg["mean"], yerr=agg["std"], marker=mk, linewidth=2, capsize=3, color=col, label=ds)
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(["L1 / B1", "L2 / B2", "L3 / B3", "B4", "Final Head"])
        ax.set_ylabel("Readout Test Accuracy (%)")
        ax.set_title("(c) Layer-by-Layer Invertible $\\mathrm{artanh}$ Readouts")
        ax.legend(frameon=True)

    p_gcv = os.path.join(RES_DIR, "theory_gcv_vs_val.csv")
    if os.path.exists(p_gcv):
        df = pd.read_csv(p_gcv)
        ax = axes[1, 1]
        sels = ["Fixed lam=10", "GCV (per-layer)", "Held-out Val (global)"]
        x = np.arange(len(sels))
        w = 0.34
        for idx, (ds, col) in enumerate([("FMNIST-MLP(12k)", "#3498db"), ("ECG5000 1D-CNN", "#0b5345")]):
            sub = df[df["dataset"] == ds].groupby("selector")["acc"].agg(["mean", "std"]).loc[sels]
            ax.bar(x + (idx - 0.5) * w, sub["mean"], yerr=sub["std"], width=w, capsize=3, color=col, label=ds)
        ax.set_xticks(x)
        ax.set_xticklabels(["Fixed $\\lambda=10$", "Closed-Form GCV", "Held-Out Val."])
        ax.set_ylim(80, 96)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("(d) Label-Free GCV vs. Held-Out Validation Tuning")
        ax.legend(frameon=True)

    fig.tight_layout()
    _save(fig, "fig6_theory_scaling")


if __name__ == "__main__":
    fig3_main_benchmarks()
    fig4_fewshot()
    fig5_ablations()
    fig6_complexity_and_readouts()
