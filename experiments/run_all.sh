#!/bin/bash
# Master experiment queue — runs all benchmark, ablation, and scaling stages sequentially.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$SCRIPT_DIR"
mkdir -p "$ROOT_DIR/results"

run() {
  echo "[queue] START $1 at $(date)"
  python3 $2
  echo "[queue] END $1 at $(date)"
}

run exp1_fmnist   "exp1_benchmarks.py fmnist"
run exp1_ptbxl    "exp1_benchmarks.py ptbxl"
run exp1_prom     "exp1_benchmarks.py promoters"
run exp1_cifar2   "exp1_benchmarks.py cifar2"
run exp1_cifar10  "exp1_benchmarks.py cifar10"
run exp2_cxr      "exp2_generalisation.py cxr"
run exp2_oct      "exp2_generalisation.py oct"
run exp2_fs_cxr   "exp2_generalisation.py fs_cxr"
run exp2_fs_oct   "exp2_generalisation.py fs_oct"
run exp2_fs_c2    "exp2_generalisation.py fs_cifar2"
run exp2_pneu     "exp2_generalisation.py pneumonia"
run exp2_breast   "exp2_generalisation.py breast"
run exp2_blood    "exp2_generalisation.py blood"
run exp2_organa   "exp2_generalisation.py organa"
run exp2_ecg      "exp2_generalisation.py ecg5000"
run exp2_fs_bre   "exp2_generalisation.py fs_breast"
run exp2_fs_pneu  "exp2_generalisation.py fs_pneumonia"
run exp3a_mlp     "exp3_ablation.py comp_mlp"
run exp3a_conv    "exp3_ablation.py comp_conv"
run exp3b         "exp3_ablation.py sweeps"
run exp3c         "exp3_ablation.py sens"
run exp4_scaling  "exp4_scaling.py"
run figures       "generate_figures.py"
echo "[queue] ALL DONE at $(date)"
