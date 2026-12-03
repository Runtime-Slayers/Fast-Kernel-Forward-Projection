"""Generate LaTeX tables + number macros from experiment CSVs (no hand-typed numbers).

Tables follow the base-paper (Nature Communications) conventions:
  - matrix layout: one row per (dataset, metric), one column per method
  - booktabs rules only, no vertical rules
  - asterisk marks the best feedback-free result per dataset
"""
import os, json, glob, sys
import pandas as pd

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PAPER_DIR)
RES = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
TAB = os.path.join(PAPER_DIR, "tables")
os.makedirs(TAB, exist_ok=True)


def load(pattern):
    frames = []
    for f in sorted(glob.glob(f"{RES}/{pattern}")):
        if "partial" in f:
            continue
        try:
            frames.append(pd.read_csv(f))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def cell(r, metric):
    if r is None or len(r) == 0:
        return "--"
    return str(r.iloc[0][f"{metric}_str"])


# ----------------------------- Table 1 (main benchmarks, matrix) -----------------------------
def table1():
    df = load("exp1_*.csv")
    if df.empty:
        return None, {}
    df = df.drop_duplicates(subset=["dataset", "method"], keep="last")
    order_ds = ["FMNIST", "Promoters", "PTBXL-MI", "CIFAR2", "CIFAR10"]
    order_m = ["RF", "FP (Base)", "FK-FP v1 (LN)", "FK-FP v2 (final)", "BP (ref.)"]
    m_short = {"RF": "RF", "FP (Base)": "FP (base)", "FK-FP v1 (LN)": "FK-FP v1",
               "FK-FP v2 (final)": "FK-FP v2 (ours)", "BP (ref.)": "BP (ref.)"}
    ds_label = {"FMNIST": "FMNIST MLP", "Promoters": "Promoters 1D-CNN",
                "PTBXL-MI": "PTBXL-MI 1D-CNN", "CIFAR2": "CIFAR2 2D-ViT",
                "CIFAR10": "CIFAR10 2D-CNN"}
    lines = [
        "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
        " & & \\multicolumn{5}{c}{\\textbf{Method}} \\\\",
        "\\cmidrule(lr){3-7}",
        "\\textbf{Dataset} & \\textbf{Metric} & RF & FP (base) & FK-FP v1 & FK-FP v2 (ours) & BP (ref.) \\\\",
        "\\midrule",
    ]
    nums = {}
    for ds in order_ds:
        sub = df[df["dataset"] == ds]
        if sub.empty:
            continue
        # best feedback-free accuracy (excl. BP reference) gets the asterisk
        ff = sub[sub["method"] != "BP (ref.)"]
        best_acc = ff["acc_mean"].max() if not ff.empty else None
        first = True
        for meth in order_m:
            r = sub[sub["method"] == meth]
            if first:
                lines.append(f"\\multirow{{2}}{{*}}{{{ds_label[ds]}}} & AUC & " +
                             " & ".join(cell(sub[sub['method'] == m], 'auc') for m in order_m) + " \\\\")
                lines.append(f" & Acc & " + " & ".join(_acc_cell(sub, m, best_acc) for m in order_m) + " \\\\")
                first = False
            # numbers macros
            methkey = {"RF": "rf", "FP (Base)": "base", "FK-FP v1 (LN)": "vone",
                       "FK-FP v2 (final)": "vtwo", "BP (ref.)": "bp"}[meth]
            dskey = ds.lower().replace("-", "").replace("cifar2", "cifartwo").replace("cifar10", "cifarten")
            if not r.empty:
                nums[f"{dskey}{methkey}acc"] = f"{r.iloc[0]['acc_mean']:.1f}"
                nums[f"{dskey}{methkey}auc"] = f"{r.iloc[0]['auc_mean']:.1f}"
        rb = sub[sub["method"] == "FP (Base)"]; rv = sub[sub["method"] == "FK-FP v2 (final)"]
        if not rb.empty and not rv.empty:
            nums[f"{dskey}delta"] = f"{rv.iloc[0]['acc_mean'] - rb.iloc[0]['acc_mean']:+.1f}"
        lines.append("\\addlinespace")
    body_lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    tex = "\n".join(body_lines) + "\n"
    open(f"{TAB}/table1.tex", "w").write(tex)
    return tex, nums


def _acc_cell(sub, meth, best_acc):
    r = sub[sub["method"] == meth]
    if r.empty:
        return "--"
    s = str(r.iloc[0]["acc_str"])
    if meth != "BP (ref.)" and best_acc is not None and \
       abs(r.iloc[0]["acc_mean"] - best_acc) < 1e-9:
        s += "*"
    return s


# ----------------------------- Table 2 (generalisation, matrix) -----------------------------
def table2():
    frames = [load("exp2_full_*.csv"), load("exp2_new_*.csv")]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None, {}
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["dataset", "method"], keep="last")
    order_ds = ["CXR", "OCT", "ECG5000", "BloodMNIST", "BreastMNIST", "OrganAMNIST", "PneumoniaMNIST"]
    order_m = ["RF", "FP (Base)", "FK-FP v2 (final)", "BP (ref.)"]
    lines = [
        "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
        " & & \\multicolumn{4}{c}{\\textbf{Method}} \\\\",
        "\\cmidrule(lr){3-6}",
        "\\textbf{Dataset} & \\textbf{Metric} & RF & FP (base) & FK-FP v2 (ours) & BP (ref.) \\\\",
        "\\midrule",
    ]
    for ds in order_ds:
        sub = df[df["dataset"] == ds]
        if sub.empty:
            continue
        lines.append(f"\\multirow{{2}}{{*}}{{{ds}}} & AUC & " +
                     " & ".join(cell(sub[sub['method'] == m], 'auc') for m in order_m) + " \\\\")
        lines.append(" & Acc & " +
                     " & ".join(cell(sub[sub['method'] == m], 'acc') for m in order_m) + " \\\\")
        lines.append("\\addlinespace")
    body_lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    tex = "\n".join(body_lines) + "\n"
    open(f"{TAB}/table2.tex", "w").write(tex)
    return tex, {}


# ----------------------------- Table 3 (component ablation, two half-width blocks) -----------------------------
def table3():
    f_mlp = f"{RES}/exp3a_component_mlp.csv"
    f_conv = f"{RES}/exp3a_component_conv1d.csv"
    if not os.path.exists(f_mlp):
        return None, {}

    def block(fname, title):
        d = pd.read_csv(fname)
        out = ["\\begin{tabular}[t]{@{}lcc@{}}", "\\toprule",
               f"\\multicolumn{{3}}{{c}}{{\\textbf{{{title}}}}} \\\\",
               "\\midrule",
               "\\textbf{Variant} & \\textbf{AUC (\\%)} & \\textbf{Acc (\\%)} \\\\", "\\midrule"]
        best = d["acc_mean"].max()
        for _, r in d.iterrows():
            s = str(r["acc_str"])
            if abs(r["acc_mean"] - best) < 1e-9:
                s += "*"
            auc = str(r["auc_str"])
            # bold the best feedback-free accuracy value
            if abs(r["acc_mean"] - best) < 1e-9:
                s = f"\\textbf{{{s}}}"
            out.append(f"{r['variant']} & {auc} & {s} \\\\")
        out += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(out)

    left = block(f_mlp, "FMNIST MLP (12k)")
    right = block(f_conv, "PTBXL-MI 1D-CNN (4k)") if os.path.exists(f_conv) else ""
    tex = left + ("\n\\hfill\n" + right if right else "") + "\n"
    open(f"{TAB}/table3.tex", "w").write(tex)

    # SI table: PTBXL ablation on its own
    if os.path.exists(f_conv):
        d = pd.read_csv(f_conv)
        out = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule",
               "\\textbf{Variant} & \\textbf{AUC (\\%)} & \\textbf{Acc (\\%)} \\\\", "\\midrule"]
        for _, r in d.iterrows():
            out.append(f"{r['variant']} & {r['auc_str']} & {r['acc_str']} \\\\")
        out += ["\\bottomrule", "\\end{tabular}"]
        open(f"{TAB}/table3_ptbxl.tex", "w").write("\n".join(out) + "\n")
    return tex, {}


# ----------------------------- Table 4 (few-shot, SI) -----------------------------
def table4():
    frames = [load("exp2_fewshot_*.csv")]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None, {}
    df = pd.concat(frames, ignore_index=True)
    ds_order = sorted(df["dataset"].unique())
    lines = []
    for ds in ds_order:
        sub = df[df["dataset"] == ds]
        for n in sorted(sub["n_sample"].unique()):
            s2 = sub[sub["n_sample"] == n]
            cells = []
            for meth in ["RF", "FP (Base)", "FK-FP v2 (Lin Dual)", "FK-FP v2 (RBF Dual)", "BP (ref.)"]:
                r = s2[s2["method"] == meth]
                cells.append(r.iloc[0]["test_auc_str"] if not r.empty else "--")
            lines.append(f"{ds} & {int(n)} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    tex = ("\\begin{tabular}{@{}lllllll@{}}\n\\toprule\n"
           "\\textbf{Dataset} & \\textbf{$N$/class} & \\textbf{RF} & \\textbf{FP (base)} & "
           "\\textbf{v2 (Lin)} & \\textbf{v2 (RBF)} & \\textbf{BP} \\\\\n\\midrule\n"
           + body + "\n\\bottomrule\n\\end{tabular}\n")
    open(f"{TAB}/table4_fewshot.tex", "w").write(tex)
    return tex, {}


if __name__ == "__main__":
    nums = {}
    for fn in (table1, table2, table3, table4):
        _, n = fn()
        nums.update(n)
    with open(f"{TAB}/numbers.tex", "w") as f:
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
    print("tables written to", TAB)
    print(json.dumps(nums, indent=1))
