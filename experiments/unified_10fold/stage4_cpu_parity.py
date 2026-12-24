"""Stage 4: Host-CPU numerical parity verification (isolated subprocess per run)."""
import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "unified_10fold"

from .common import (
    CODE_ROOT,
    DATA_DIR,
    N_FOLDS,
    OUT_DIR,
    _load_prepared,
    _make_stratified_folds,
    _save_json,
)
from .runner import _run_method_fold

# ---------------------------------------------------------------------------
# STAGE 4: Separate Host-CPU Parity & Isolated Subprocess Peak RSS Telemetry
# ---------------------------------------------------------------------------
def _cpu_worker():
    idx_ds = sys.argv.index("--ds") + 1
    idx_m = sys.argv.index("--m") + 1
    idx_c = sys.argv.index("--cond") + 1
    idx_o = sys.argv.index("--out") + 1
    ds_key, m_tag, cond, out_json = sys.argv[idx_ds], sys.argv[idx_m], sys.argv[idx_c], sys.argv[idx_o]
    _, _, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
    folds = _make_stratified_folds(Y_tv, n_folds=N_FOLDS, seed=42)
    m, dt, _, _ = _run_method_fold(ds_key, m_tag, 0, cond, X_tv, Y_tv, X_te, Y_te, folds)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
    _save_json({"auc": m["auc"] * 100.0, "acc": m["acc"] * 100.0, "f1": m["f1"] * 100.0,
                "time_s": float(dt), "cpu_rss_mb": float(rss_mb)}, out_json)


def run_stage4_cpu_parity_rss(afc_audit, master_folds_map):
    print("\n" + "=" * 78)
    print("STAGE 4: HOST-CPU PARITY & ISOLATED SUBPROCESS PEAK RSS TELEMETRY")
    print("=" * 78, flush=True)
    ckpt_cpu = os.path.join(OUT_DIR, "cpu_parity_rss.csv")
    if os.path.exists(ckpt_cpu):
        print("[S4 SKIP - cached]", flush=True)
        return

    rows = []
    for ds_key in ("ecg5000", "breast", "cxr"):
        cond = afc_audit[ds_key]["best_cond"]
        s1_df = master_folds_map.get(ds_key)
        for m_tag in ("FK-FP (E=3)", "LS", "BP (Tuned, E=1)" if ds_key in ("breast", "cxr") else "BP (E=1)"):
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tmp_out = tf.name
            env = dict(os.environ)
            env["FKFP_FORCE_CPU"] = "1"
            env["FKFP_DATA_DIR"] = DATA_DIR
            env["FKFP_CODE_ROOT"] = CODE_ROOT
            env["CUDA_VISIBLE_DEVICES"] = ""
            cmd = [sys.executable, __file__, "--cpu-worker", "--ds", ds_key, "--m", m_tag,
                   "--cond", cond, "--out", tmp_out]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and os.path.getsize(tmp_out) > 0:
                with open(tmp_out) as f:
                    res = json.load(f)
                gpu_auc, gpu_acc, gpu_t = float("nan"), float("nan"), float("nan")
                if s1_df is not None:
                    h = s1_df[(s1_df.method == m_tag) & (s1_df.fold == 0)]
                    if len(h) == 1:
                        gpu_auc = float(h.iloc[0]["auc"])
                        gpu_acc = float(h.iloc[0]["acc"])
                        gpu_t = float(h.iloc[0]["time_s"])
                rows.append({
                    "dataset": ds_key, "method": m_tag, "fold": 0, "afc_mode": cond,
                    "cpu_auc": res["auc"], "cpu_acc": res["acc"], "cpu_f1": res["f1"],
                    "cpu_time_s": res["time_s"], "cpu_rss_mb": res["cpu_rss_mb"],
                    "gpu_auc": gpu_auc, "gpu_acc": gpu_acc, "gpu_time_s": gpu_t,
                    "delta_auc_cpu_gpu": abs(res["auc"] - gpu_auc) if np.isfinite(gpu_auc) else float("nan"),
                    "delta_acc_cpu_gpu": abs(res["acc"] - gpu_acc) if np.isfinite(gpu_acc) else float("nan"),
                })
                print(f"  [CPU] {ds_key:8s} {m_tag:16s}: AUC={res['auc']:.2f} (GPU {gpu_auc:.2f}) | RSS={res['cpu_rss_mb']:.1f}MB | t={res['time_s']:.2f}s", flush=True)
            else:
                print(f"  [CPU WARN] {ds_key} {m_tag} rc={proc.returncode}: {proc.stderr[-300:]}", flush=True)
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
    pd.DataFrame(rows).to_csv(ckpt_cpu, index=False)




if __name__ == "__main__":
    if "--cpu-worker" in sys.argv:
        _cpu_worker()
    else:
        afc_path = os.path.join(OUT_DIR, "afc_audit.json")
        afc = json.load(open(afc_path)) if os.path.exists(afc_path) else {}
        folds_map = {}
        for ds_key in ("cxr", "ecg5000", "breast"):
            p = os.path.join(OUT_DIR, f"s1_folds_{ds_key}.csv")
            if os.path.exists(p):
                folds_map[ds_key] = pd.read_csv(p).to_dict("records")
        run_stage4_cpu_parity_rss(afc, folds_map)
