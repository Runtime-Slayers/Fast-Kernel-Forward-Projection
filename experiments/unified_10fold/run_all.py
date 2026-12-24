"""Orchestrator for the segmented 10-fold single-GPU FK-FP benchmark suite.

Usage:
    python experiments/unified_10fold/run_all.py                  # Run all 4 stages
    python experiments/unified_10fold/run_all.py --stages 1 2     # Run selected stages
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "unified_10fold"

from .common import CODE_ROOT, DATA_DIR, DEV, FEWSHOT_REPS, N_FOLDS, OUT_DIR, _save_json
from .stage1_benchmarks import run_stage1_main
from .stage2_ablations import run_stage2_ablations
from .stage3_fewshot import run_stage3_fewshot
from .stage4_cpu_parity import run_stage4_cpu_parity_rss

REQUIRED_NPZ = [
    "FashionMNIST_data.npz", "human_nontata_promoters_data.npz", "ptbxl_mi_data.npz",
    "CIFAR10_data.npz", "cxr_data.npz", "oct_data.npz", "ECG5000_data.npz",
    "bloodmnist_data.npz", "breastmnist_data.npz", "organamnist_data.npz",
    "pneumoniamnist_data.npz",
]


def _load_stage1_cache():
    afc_path = os.path.join(OUT_DIR, "afc_audit.json")
    afc = json.load(open(afc_path)) if os.path.exists(afc_path) else {}
    folds_map = {}
    for ds_key in ("promoters", "ptbxl", "breast", "cifar10", "fmnist", "cxr", "ecg5000"):
        p = os.path.join(OUT_DIR, f"s1_folds_{ds_key}.csv")
        if os.path.exists(p):
            folds_map[ds_key] = pd.read_csv(p).to_dict("records")
    return folds_map, afc


def main():
    parser = argparse.ArgumentParser(description="Run segmented FK-FP 10-fold suite")
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3, 4],
                        choices=[1, 2, 3, 4], help="Stages to execute (default: 1 2 3 4)")
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    manifest = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "device": str(DEV),
        "dtype": "float32",
        "n_folds": N_FOLDS,
        "fewshot_reps": FEWSHOT_REPS,
        "stages": args.stages,
        "data_dir": DATA_DIR,
        "code_root": CODE_ROOT,
        "out_dir": OUT_DIR,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    _save_json(manifest, os.path.join(OUT_DIR, "run_manifest.json"))
    print("MANIFEST:", json.dumps(manifest, indent=2), flush=True)

    missing = [fn for fn in REQUIRED_NPZ if not os.path.exists(os.path.join(DATA_DIR, fn))]
    if missing:
        raise FileNotFoundError(f"Missing dataset archives in {DATA_DIR}: {missing}")

    master_folds_map, afc_audit = ({}, {})
    if 1 in args.stages:
        master_folds_map, afc_audit = run_stage1_main()
    elif any(s in args.stages for s in (2, 4)):
        master_folds_map, afc_audit = _load_stage1_cache()

    if 2 in args.stages:
        run_stage2_ablations(master_folds_map, afc_audit)
    if 3 in args.stages:
        run_stage3_fewshot()
    if 4 in args.stages:
        run_stage4_cpu_parity_rss(afc_audit, master_folds_map)

    elapsed_min = (time.perf_counter() - t_all0) / 60.0
    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    manifest["total_minutes"] = round(elapsed_min, 2)
    _save_json(manifest, os.path.join(OUT_DIR, "run_manifest.json"))
    print(f"\nCOMPLETE in {elapsed_min:.2f} minutes -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
