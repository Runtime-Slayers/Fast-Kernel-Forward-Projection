"""Generate all paper figures from result CSVs (matplotlib, Nature-Communications aesthetic).

Rules enforced:
  - bold UPPERCASE panel letters A/B/C/D at the top-left of each panel
  - legends NEVER overlap data: shared legends are placed outside the axes
    (loc="outside upper center" with constrained layout) or in verified
    whitespace corners inside the axes
  - tick labels rotated with ha='right' so dataset names never collide
"""
import os, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

_chinese_font = "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf"
if os.path.exists(_chinese_font):
    fm.fontManager.addfont(_chinese_font)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7, "lines.linewidth": 1.4,
                     "legend.fontsize": 7})

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PAPER_DIR)
RES = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
FIG = os.path.join(PAPER_DIR, "figures")
os.makedirs(FIG, exist_ok=True)
SAVE_PDF = os.environ.get("FKFP_SAVE_PDF", "0") == "1"

C = {"RF": "#8f96a3", "FP (Base)": "#3f6fb5", "FK-FP v1 (LN)": "#e0a13e",
     "FK-FP v2 (final)": "#a33b3b", "BP (ref.)": "#4b8f5c"}
LABEL = {"RF": "RF", "FP (Base)": "FP (base)", "FK-FP v1 (LN)": "FK-FP v1",
         "FK-FP v2 (final)": "FK-FP v2 (ours)", "BP (ref.)": "BP (ref.)"}


def load(pattern):
    frames = []
    for f in sorted(glob.glob(f"{RES}/{pattern}")):
        try:
            frames.append(pd.read_csv(f))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def panel_letter(ax, letter, x=-0.12, y=1.10):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left")


def fig_main_benchmarks():
    df = load("exp1_*.csv")
    if df.empty:
        print("no exp1 data"); return
    df = df.drop_duplicates(subset=["dataset", "method"], keep="last")
    ds_order = ["FMNIST", "Promoters", "PTBXL-MI", "CIFAR2", "CIFAR10"]
    m_order = ["RF", "FP (Base)", "FK-FP v1 (LN)", "FK-FP v2 (final)", "BP (ref.)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), constrained_layout=True)
    x = np.arange(len(ds_order))
    w = 0.155
    for ax, metric, ylab, letter in [(axes[0], "acc_mean", "Test accuracy (%)", "A"),
                                     (axes[1], "auc_mean", "Test AUC (%)", "B")]:
        for i, meth in enumerate(m_order):
            vals, errs = [], []
            for ds in ds_order:
                r = df[(df.dataset == ds) & (df.method == meth)]
                if r.empty:
                    vals.append(np.nan); errs.append(0)
                else:
                    v = r.iloc[0][metric]
                    sd_str = r.iloc[0][f"{metric.split('_')[0]}_str"]
                    try:
                        sd = float(sd_str.split("±")[1])
                    except Exception:
                        sd = 0.0
                    vals.append(v); errs.append(sd)
            ax.bar(x + (i - 2) * w, vals, w, yerr=errs, capsize=1.5,
                   color=C[meth], label=LABEL[meth], edgecolor="white", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_order, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_ylim(30 if metric == "acc_mean" else 45, 101)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        panel_letter(ax, letter, x=-0.13, y=1.04)
    # one shared legend, placed OUTSIDE the panels -> can never overlap bars
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=5, frameon=False, fontsize=7.2,
               columnspacing=1.2, handletextpad=0.5)
    if SAVE_PDF:
        fig.savefig(f"{FIG}/fig2_main_benchmarks.pdf")
    fig.savefig(f"{FIG}/fig2_main_benchmarks.png", dpi=200)
    plt.close(fig)
    print("fig2 done")


def fig_fewshot():
    combos = [("CXR", "A"), ("OCT", "B"), ("CIFAR2", "C"), ("BreastMNIST", "D")]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.6), constrained_layout=True)
    meth_style = {"RF": ("#8f96a3", "s", "--"), "FP (Base)": ("#3f6fb5", "o", "-"),
                  "FK-FP v2 (Lin Dual)": ("#a33b3b", "D", "-"),
                  "FK-FP v2 (RBF Dual)": ("#7c2a8f", "^", "-"), "BP (ref.)": ("#4b8f5c", "v", "-")}
    lab = {"RF": "RF", "FP (Base)": "FP (base)", "FK-FP v2 (Lin Dual)": "FK-FP v2 (lin)",
           "FK-FP v2 (RBF Dual)": "FK-FP v2 (RBF)", "BP (ref.)": "BP (ref.)"}
    for (ds, letter), ax in zip(combos, axes):
        df = load(f"exp2_fewshot_{ds}.csv")
        if df.empty:
            ax.text(0.5, 0.5, "pending", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(ds, fontsize=8); continue
        for meth, (col, mk, ls) in meth_style.items():
            sub = df[df.method == meth].sort_values("n_sample")
            if sub.empty:
                continue
            auc = sub["test_auc_mean"].values
            sd = np.array([float(s.split("±")[1]) for s in sub["test_auc_str"]])
            ax.errorbar(sub["n_sample"], auc, yerr=sd, color=col, marker=mk, ms=3, ls=ls,
                        label=lab[meth], capsize=1.5)
        ax.set_title(ds, fontsize=8)
        ax.set_xlabel("N train / class", fontsize=7.5)
        ax.tick_params(labelsize=7)
        if letter == "A":
            ax.set_ylabel("Test AUC")
        ax.grid(alpha=0.25, linewidth=0.5)
        panel_letter(ax, letter, x=-0.22, y=1.13)
    # single shared legend OUTSIDE, above all four panels
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=5, frameon=False, fontsize=7.2,
               columnspacing=1.2, handletextpad=0.5)
    if SAVE_PDF:
        fig.savefig(f"{FIG}/fig3_fewshot.pdf")
    fig.savefig(f"{FIG}/fig3_fewshot.png", dpi=200)
    plt.close(fig)
    print("fig3 done")


def fig_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.9), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    # A: component ablation (MLP)
    SHORT = {"Base FP (raw, sign, primal)": "Base FP (raw, sign)",
             "+ LN only (sign)": "+ LN only", "+ FS only (sign)": "+ FS only",
             "+ tanh only (raw)": "+ tanh only", "v1: LN+tanh (fixed lam)": "v1: LN+tanh",
             "v2 - GCV (lam=10 fixed)": "v2 - GCV (lam=10)",
             "v2 - orth U (random U)": "v2 - orth U (rand U)",
             "v2 + rho=1.5 (fixed)": "v2 + rho=1.5", "v2 + rho=2.0 (fixed)": "v2 + rho=2.0"}
    f = f"{RES}/exp3a_component_mlp.csv"
    if os.path.exists(f):
        d = pd.read_csv(f)
        d = d.iloc[::-1]
        names = [SHORT.get(n, n) for n in d["variant"]]   # single-line labels
        colors = ["#a33b3b" if raw.startswith(("v2", "FS")) else ("#e0a13e" if raw.startswith("v1") else "#8f96a3")
                  for raw in d["variant"]]
        axes[0].barh(range(len(d)), d["acc_mean"], xerr=[float(s.split("±")[1]) for s in d["acc_str"]],
                     color=colors, capsize=1.5)
        axes[0].set_yticks(range(len(d))); axes[0].set_yticklabels(names, fontsize=6.2)
        axes[0].set_xlabel("Test acc (%)")
        axes[0].set_xlim(84.9, 87.7)
        axes[0].grid(axis="x", alpha=0.25, linewidth=0.5)
        # colour coding is explained in the figure caption (no in-axes legend:
        # bars span the full x-range, so any in-axes legend would overlap)
        panel_letter(axes[0], "A", x=-0.42, y=1.05)
    # B: lambda sensitivity
    f = f"{RES}/exp3c_sensitivity.csv"
    if os.path.exists(f):
        d = pd.read_csv(f)
        for meth, col in [("FP (Base)", "#3f6fb5"), ("FK-FP v2", "#a33b3b")]:
            sub = d[d.method == meth].sort_values("value", key=lambda s: s.astype(float))
            axes[1].plot(sub["value"].astype(float), sub["acc_mean"], marker="o", ms=3, color=col, label=meth)
        axes[1].set_xscale("log"); axes[1].set_xlabel(r"ridge penalty $\lambda_l$", fontsize=7.5)
        axes[1].set_ylabel("Test acc (%)", fontsize=7.5)
        axes[1].set_title(r"$\lambda$ sensitivity", fontsize=8)
        axes[1].grid(alpha=0.25, linewidth=0.5)
        axes[1].legend(loc="lower left", frameon=False, fontsize=6.5)
        panel_letter(axes[1], "B", x=-0.24, y=1.05)
    # C: ensemble size
    f = f"{RES}/exp3c_ensemble.csv"
    if os.path.exists(f):
        d = pd.read_csv(f).sort_values("value", key=lambda s: s.astype(float))
        ax2 = axes[2]
        l1, = ax2.plot(d["value"].astype(float), d["acc_mean"], marker="D", ms=3.5, color="#a33b3b")
        ax2.set_xlabel("ensemble size $E$", fontsize=7.5)
        ax2.set_ylabel("Test acc (%)", fontsize=7.5)
        ax2b = ax2.twinx()
        l2, = ax2b.plot(d["value"].astype(float), d["time_str"].astype(float), color="#8f96a3", ls="--", marker="s", ms=3)
        ax2b.set_ylabel("train time (s)", color="#5a6068", fontsize=7.5)
        ax2.set_title("projection ensembling", fontsize=8)
        ax2.grid(alpha=0.25, linewidth=0.5)
        # line meanings are given in the caption; no in-axes legend (twin-axis
        # curves occupy every corner of the panel)
        panel_letter(ax2, "C", x=-0.26, y=1.05)
    if SAVE_PDF:
        fig.savefig(f"{FIG}/fig4_ablation.pdf")
    fig.savefig(f"{FIG}/fig4_ablation.png", dpi=200)
    plt.close(fig)
    print("fig4 done")


def fig_complexity():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.3, 1.0]})
    f = f"{RES}/exp4d_primal_dual_scaling.csv"
    if os.path.exists(f):
        d = pd.read_csv(f).sort_values("N")
        axes[0].loglog(d["N"], d["primal_ms"], marker="o", ms=3.5, color="#3f6fb5", label="primal ridge")
        axes[0].loglog(d["N"], d["dual_ms"], marker="D", ms=3.5, color="#a33b3b", label="dual kernel")
        axes[0].set_xlabel("N samples (m = 1024 fixed)")
        axes[0].set_ylabel("layer solve time (ms)")
        axes[0].set_ylim(0.8, 400)   # headroom so the legend clears both curves
        axes[0].set_title("adaptive solver scaling", fontsize=8)
        axes[0].grid(alpha=0.25, linewidth=0.5, which="both")
        axes[0].legend(loc="upper left", frameon=False, fontsize=6.5)
        panel_letter(axes[0], "A", x=-0.18, y=1.06)
    f = f"{RES}/exp4e_rls_verification.json"
    if os.path.exists(f):
        res = json.load(open(f))
        txt = (f"Streaming RLS ({res['n_stream']} samples, m=256)\n"
               f"per-sample update: {res['rls_per_sample_ms']*1000:.0f} $\\mu$s\n"
               f"full re-inversion: {res['single_full_reinversion_ms']:.1f} ms\n"
               f"max $\\|W_{{RLS}}-W_{{batch}}\\|_\\infty$: {res['max_diff_vs_batch']:.1e}")
        axes[1].text(0.5, 0.55, txt, transform=axes[1].transAxes, va="center", ha="center",
                     fontsize=8, linespacing=1.7,
                     bbox=dict(fc="#f6f8fb", ec="#123456", lw=0.5, boxstyle="round,pad=0.6"))
        axes[1].axis("off")
        axes[1].set_title("streaming RLS verification", fontsize=8)
        panel_letter(axes[1], "B", x=0.0, y=1.06)
    if SAVE_PDF:
        fig.savefig(f"{FIG}/fig5_complexity.pdf")
    fig.savefig(f"{FIG}/fig5_complexity.png", dpi=200)
    plt.close(fig)
    print("fig5 done")


def fig_depth_width():
    f = f"{RES}/exp3b_depth_width_mlp.csv"
    if not os.path.exists(f):
        print("no sweeps"); return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), constrained_layout=True)
    depth = d[d.sweep == "depth"].sort_values("value")
    axes[0].plot(depth["value"], depth["acc_mean"], marker="o", ms=3.5, color="#a33b3b")
    axes[0].set_xlabel("depth (hidden layers $\\times$ 1000)")
    axes[0].set_ylabel("Test acc (%)")
    axes[0].grid(alpha=0.25, linewidth=0.5)
    axes[0].set_title("MLP depth", fontsize=8)
    bot = d[d.sweep == "bottleneck m3"].sort_values("value", key=lambda s: s.astype(float))
    axes[1].plot(bot["value"].astype(float), bot["acc_mean"], marker="s", ms=3.5, color="#3f6fb5")
    axes[1].set_xlabel(r"bottleneck width $m_3$")
    axes[1].set_ylabel("Test acc (%)")
    axes[1].grid(alpha=0.25, linewidth=0.5)
    axes[1].set_title("bottleneck width", fontsize=8)
    panel_letter(axes[0], "A", x=-0.18, y=1.06)
    panel_letter(axes[1], "B", x=-0.20, y=1.06)
    if SAVE_PDF:
        fig.savefig(f"{FIG}/fig6_sweeps.pdf")
    fig.savefig(f"{FIG}/fig6_sweeps.png", dpi=200)
    plt.close(fig)
    print("fig6 done")


if __name__ == "__main__":
    fig_main_benchmarks()
    fig_fewshot()
    fig_ablation()
    fig_complexity()
    fig_depth_width()
    print("all figures done ->", FIG)
