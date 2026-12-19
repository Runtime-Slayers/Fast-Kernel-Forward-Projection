"""Aggregate all referee CSV outputs into formatted Markdown and LaTeX summary tables."""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT, "results"))

BENCH_KEYS = [
    "fmnist", "promoters", "ptbxl", "cifar2", "cifar10",
    "cxr", "oct", "ecg5000", "blood", "breast", "organa", "pneumonia",
]


def summarize_benchmarks():
    frames = []
    for k in BENCH_KEYS:
        p = os.path.join(RES, f"referee_summary_{k}.csv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    if not frames:
        print("No referee_summary_*.csv files found yet.")
        return
    df = pd.concat(frames, ignore_index=True)
    print(f"Loaded {df['dataset'].nunique()}/12 datasets ({len(df)} rows):")
    for ds, sub in df.groupby("dataset", sort=False):
        print(f"\n=== {ds} (AFC={sub['afc_mode'].iloc[0]}) ===")
        for _, r in sub.iterrows():
            print(
                f"  {r['method']:20s} | AUC={r['auc_mean']:5.2f}±{r['auc_sd']:4.2f} "
                f"| Acc={r['acc_mean']:5.2f}±{r['acc_sd']:4.2f} "
                f"| F1={r['f1_mean']:5.2f}±{r['f1_sd']:4.2f} "
                f"| t={r['time_mean']:6.2f}s | RSS={r['rss_mb']:6.1f}MB "
                f"| pt_acc={r['p_ttest_acc_vs_fk3']:.4g} pw_acc={r['p_wilcoxon_acc_vs_fk3']:.4g}"
            )


def summarize_perclass():
    for k in ("ecg5000", "breast", "pneumonia", "cxr", "blood", "organa", "oct"):
        p = os.path.join(RES, f"referee_perclass_{k}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            sub = df[df["method"].isin(["FP (Base, E=3)", "FP (Base+Pool, E=3)", "FK-FP (E=3)"])]
            print(f"\n=== Per-Class ({k}) ===")
            print(sub.to_string(index=False))


def summarize_ablation_and_fewshot():
    for k in ("fmnist", "promoters", "breast", "ptbxl", "cifar10"):
        p = os.path.join(RES, f"referee_ablation_{k}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            agg = df.groupby(["dataset", "variant"], sort=False)[["auc", "acc", "f1", "time_s"]].agg(["mean", "std"])
            print(f"\n=== Ablation ({k}) ===")
            print(agg.round(2).to_string())

    for k in ("cxr", "oct", "cifar2", "breast", "pneumonia"):
        p = os.path.join(RES, f"referee_fewshot_{k}.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            agg = df.groupby(["n_sample", "E", "method"], sort=False)[["auc", "acc", "f1"]].agg(["mean", "std"])
            print(f"\n=== Few-Shot ({k}) ===")
            print(agg.round(2).to_string())


if __name__ == "__main__":
    summarize_benchmarks()
    summarize_perclass()
    summarize_ablation_and_fewshot()
