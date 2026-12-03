#!/bin/bash
# Master experiment queue — runs stages sequentially.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$SCRIPT_DIR" || exit 1
mkdir -p "$ROOT_DIR/results"

# Wait for the currently-running exp1 fmnist process to finish
while pgrep -f "exp1_runner.py fmnist" > /dev/null; do sleep 20; done
echo "[queue] exp1 fmnist finished at $(date)" >> queue_status.log

run() {
  echo "[queue] START $1 at $(date)" >> queue_status.log
  timeout 5400 python3 $2 >> logs_$1.txt 2>&1
  echo "[queue] END $1 exit=$? at $(date)" >> queue_status.log
}

run exp1_ptbxl_bp "exp1_runner.py ptbxl --only bp"
run exp1_prom     "exp1_runner.py promoters"
run exp1_cifar2   "exp1_runner.py cifar2"
run exp1_cifar10  "exp1_runner.py cifar10"
run exp3a_conv    "exp3_runner.py comp_conv"
run exp3b         "exp3_runner.py sweeps"
run exp3c         "exp3_runner.py sens"
run exp2_cxr      "exp2_runner.py cxr"
run exp2_oct      "exp2_runner.py oct"
run exp2_fs_cxr   "exp2_runner.py fs_cxr"
run exp2_fs_oct   "exp2_runner.py fs_oct"
run exp2_fs_c2    "exp2_runner.py fs_cifar2"
run exp2_pneu     "exp2_runner.py pneumonia"
run exp2_breast   "exp2_runner.py breast"
run exp2_blood    "exp2_runner.py blood"
run exp2_organa   "exp2_runner.py organa"
run exp2_ecg      "exp2_runner.py ecg5000"
run exp2_fs_bre   "exp2_runner.py fs_breast"
run exp2_fs_pneu  "exp2_runner.py fs_pneumonia"
echo "[queue] ALL DONE at $(date)" >> queue_status.log
