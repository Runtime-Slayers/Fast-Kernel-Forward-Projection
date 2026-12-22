# Fast-Kernel Forward Projection (`fkfp`)

<!-- STANDARDS_BADGES_START -->
[![CI](https://github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection/actions/workflows/codeql.yml/badge.svg)](https://github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection/badge)](https://scorecard.dev/viewer/?uri=github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection)
[![fair-software.eu (3/5)](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8B%20%20%E2%97%8F%20%20%E2%97%8B-yellow)](https://fair-software.eu)
[![REUSE status](https://api.reuse.software/badge/github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection)](https://api.reuse.software/info/github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection)
[![codecov](https://codecov.io/gh/Runtime-Slayers/Fast-Kernel-Forward-Projection/graph/badge.svg)](https://codecov.io/gh/Runtime-Slayers/Fast-Kernel-Forward-Projection)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
<!-- ZENODO_DOI_BADGE -->
<!-- SWHID_BADGE -->
<!-- RRID_BADGE -->
<!-- BIOTOOLS_BADGE -->
<!-- OSF_BADGE -->
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18530/badge)](https://www.bestpractices.dev/projects/18530)
<!-- READTHEDOCS_BADGE -->
<!-- PREPRINT_OR_JOSS_BADGE -->
<!-- STANDARDS_BADGES_END -->

Closed-form, backpropagation-free neural network training across **MLPs, 1D-CNNs, 2D-CNNs, and 2D-ViTs** with exact linear-algebraic solvers, zero iterative epochs, and optional **CUDA GPU** acceleration (`FKFP_DEVICE=auto|cuda|cpu`).

## Key Components

1. **Train-Only Adaptive Feature Conditioning (AFC):** Selects between row-wise LayerNorm (`ln`, $\epsilon=10^{-4}$), shrinkage feature standardisation (`fs`, $s=0.1$, $\epsilon=10^{-2}$), and raw features with an intercept (`raw`) on an internal 80/20 split of each training fold (no test leakage). ZCA whitening (`zca`) is also available for controlled comparisons.
2. **Variance-Calibrated QR Target Synthesis & Invertible Readout:** Uses QR-orthogonalised input/label projection matrices $(Q_l, U_l)$ (unit column norm, $Q_l^\top Q_l = I$), smooth bijective $\tanh(\cdot)$, and automatic label-gain calibration $\rho^* \in [0.5, 8.0]$, enabling exact local layerwise decoding via $\operatorname{artanh}(\cdot)\,U_l^+$.
3. **Adaptive Primal / Dual Solver Switch & Streaming RLS:**
   - **$N \ge m$ (Primal):** Centred ridge regression with closed-form Generalised Cross-Validation (GCV) $\lambda_l$ selection (token-normalised residual sum of squares in convolutional layers) and Sherman–Morrison rank-1 streaming updates (`StreamingRLS`) at the head layer.
   - **$N < m$ (Dual):** Exact Leave-One-Out Cross-Validation (LOOCV) dual kernel ridge (linear push-through exact to $10^{-13}$ in `float64`, plus RBF and Nyström RBF extensions).
4. **Multi-Scale Convolutional Pooling & $E$-Seed Ensembling:** Extracts LayerNorm-ed `[mean; max]` descriptors across convolutional blocks (plus $2\times2$ spatial quadrant means at the final 2D-CNN block) and sums logits over $E$ independent seeds.

> **Version 2.1 Numerical Fixes:** Corrected `_gcv_solve` to accumulate token-normalised `z_ss = ||Z||_F^2 / n_tok` (preventing $\lambda=100$ clamping in CNN conv layers) and removed a redundant $1/\sqrt{m_{\mathrm{out}}}$ divisor after QR orthonormalisation in `make_Q`. Added native CUDA GPU execution across `core.py`, `models.py`, `baselines.py`, and `exp_referee_full.py` with `torch.cuda.synchronize()` timing brackets and automatic `e=0` member reuse when running `E=3`.

## Repository Layout

```text
src/fkfp/
  core.py        # AFC, QR/tanh targets, adaptive GCV/LOOCV/Nyström solvers, RLS, exact readout
  models.py      # MLP, 1D-CNN, 2D-CNN, 2D-ViT FP / RF / FK-FP implementations (CPU & CUDA)
  baselines.py   # Matched BP, validation-tuned BP, greedy Local Supervision (LS), and ELM/H-ELM
  data.py        # Dataset loading and deterministic class-balanced subsampling
examples/
  quickstart_demo.py        # End-to-end synthetic classification demo
  worked_example.py         # Sherman-Morrison RLS vs. batch ridge equivalence check
  verify_paper_example.py   # Deterministic 1D-CNN walkthrough exercising primal & dual branches
experiments/
  prepare_data.py           # Downloads & caches all 12 benchmark datasets
  exp_referee_theory.py     # Primal-dual precision, network RLS, local readouts, GCV vs. val
  exp_referee_full.py       # 5-fold benchmarks, isolated RSS, per-class metrics, ablations, few-shot
  export_latex_tables.py    # Aggregates results/referee_*.csv into summary tables
  plot_referee_figures.py   # Generates publication plots in assets/*.png
tests/
  test_fkfp_core.py         # Unit tests covering all core solvers, RLS, readout, and baselines
results/
  referee_*.csv             # Refreshed 5-fold benchmark, ablation, few-shot, and per-class CSVs
  theory_*.{csv,json}       # Refreshed mathematical & scaling verification outputs
  gpu_cxr/                  # Tesla T4 GPU cross-hardware parity run for CXR
assets/
  fig3_main_benchmarks.png  # 12-dataset 5-fold Acc & ROC-AUC summary
  fig4_fewshot.png          # Matched-E (E=1, 3) few-shot ROC-AUC curves
  fig5_ablation.png         # FMNIST-12k vs. 48k & CNN component attribution
  fig6_theory_scaling.png   # Primal-dual crossover, precision, local readouts, GCV vs. val
```

## Installation & Quick Verification

```bash
python -m pip install -e ".[dev]"

# Run unit tests (7 tests)
pytest tests/test_fkfp_core.py

# Deterministic walkthrough verifying primal GCV -> dual kernel switch & RLS exactness
python examples/verify_paper_example.py
python examples/worked_example.py
python examples/quickstart_demo.py
```

Expected output snippet from `examples/verify_paper_example.py`:
```text
Layer 1 solver: primal | rho* = 1.7198
FS mu: [0.55, 0.467, 0.433]
Head solver: dual_lin | Z_head: tensor([[ 0.0400, -0.0400], [-0.0400,  0.0400]])
```

## Reproducing All Benchmarks & Theory Checks

```bash
# 1. Prepare datasets into local cache
export FKFP_DATA_DIR=./data_cache
python experiments/prepare_data.py

# 2. Theoretical / precision / RLS / GCV verification
python experiments/exp_referee_theory.py

# 3. 5-fold benchmarks (auto-selects CUDA if available; override with FKFP_DEVICE=cpu)
python experiments/exp_referee_full.py --bench ecg5000 breast organa pneumonia blood cxr --folds 5
python experiments/exp_referee_full.py --bench oct cifar2 promoters fmnist ptbxl cifar10 --folds 5

# 4. Component ablations & matched-E few-shot sweeps
python experiments/exp_referee_full.py --ablation fmnist breast promoters ptbxl cifar10
python experiments/exp_referee_full.py --fewshot cxr oct cifar2 breast pneumonia

# 5. Aggregate summaries and regenerate figures
python experiments/export_latex_tables.py
python experiments/plot_referee_figures.py
```

## Primary 5-Fold Benchmark Results (`results/referee_summary_*.csv`)

Every `(dataset, method)` timing comparison executes on identical hardware within that dataset:
- **Cohort A (Apple M3 CPU, 8 cores, 16 GB RAM, PyTorch 2.2.2):** `ECG5000`, `BreastMNIST`, `OrganAMNIST`, `PneumoniaMNIST`, `BloodMNIST`, `CXR`.
- **Cohort B (NVIDIA Tesla T4 GPU, 4 vCPU, PyTorch 2.11.0+cu130):** `FMNIST`, `Promoters`, `PTBXL-MI`, `CIFAR2`, `CIFAR10`, `OCT` (plus all ablations & few-shot sweeps).
- **Cross-hardware parity (`CXR`):** Apple M3 CPU `FK-FP (E=3)` **94.423% AUC / 80.641% Acc** (`80.54s` vs. `BP Tuned 620.03s`, **7.7×**); Tesla T4 GPU `FK-FP (E=3)` **94.424% AUC / 80.641% Acc** (`3.55s` vs. `BP Tuned 35.89s`, **10.1×**).

| Dataset (HW) | AFC | RF (AUC/Acc) | LS (AUC/Acc) | Base FP E=3 (AUC/Acc) | Base+Pool E=3 (AUC/Acc) | FK-FP E=1 (AUC/Acc) | **FK-FP E=3 (AUC/Acc)** | BP E=1 (AUC/Acc) | Time FK3 / BP1 (s) | CPU RSS FK3 / LS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FMNIST (T4) | `ln` | 97.95 / 84.13 | 98.96 / 89.36 | 98.39 / **86.72** | — | 98.33 / 85.77 | **98.53** / 86.44 | 99.03 / 89.02 | 1.89 / 11.10 | CUDA ctx |
| Promoters (T4) | `raw` | 80.10 / 72.89 | 92.86 / 85.68 | 89.68 / 82.31 | **91.68 / 84.28** | 90.46 / 83.24 | 91.54 / 84.09 | 92.88 / 85.93 | 5.51 / 13.17 | CUDA ctx |
| PTBXL-MI (T4) | `raw` | 94.58 / 89.67 | 96.57 / 91.99 | 96.78 / 91.85 | 97.56 / 92.76 | 96.24 / 91.93 | **97.63 / 93.27** | 99.00 / 96.24 | 6.76 / 22.28 | CUDA ctx |
| CIFAR2 ViT (T4) | `ln` | 86.55 / 78.95 | 94.15 / 86.64 | **92.02 / 83.90** | — | 90.94 / 82.85 | 91.77 / 83.52 | 96.91 / 90.66 | 3.31 / 12.41 | CUDA ctx |
| CIFAR10 (T4) | `raw` | 81.29 / 40.27 | 92.07 / 62.25 | 87.95 / 52.91 | 88.19 / 54.75 | 86.79 / 52.76 | **89.16 / 56.33** | 93.84 / 65.58 | 46.55 / 55.37 | CUDA ctx |
| CXR (M3) | `raw` | 86.98 / 71.79 | 92.32 / 76.70 | 93.52 / 79.33 | 93.51 / 79.33 | 93.13 / 79.78 | **94.42 / 80.64** | 90.66 / 73.37 | 80.54 / 170.74 | 1956.7 / 2473.6 |
| OCT (T4) | `raw` | 82.35 / 62.79 | 98.77 / 94.60 | 99.15 / 94.54 | 99.27 / 94.90 | 98.09 / 92.11 | **99.44 / 95.31** | 99.91 / 99.05 | 2.98 / 16.74 | CUDA ctx |
| ECG5000 (M3) | `raw` | 87.91 / 90.88 | 86.49 / 92.76 | 89.09 / 92.13 | 88.27 / 92.61 | 88.47 / 92.84 | **89.89 / 93.33** | 92.45 / 93.79 | 5.29 / 9.84 | 712.8 / 915.4 |
| BloodMNIST (M3) | `raw` | 89.89 / 60.65 | 98.60 / 87.73 | 98.26 / 85.93 | 98.55 / **87.41** | 97.43 / 82.25 | **98.57** / 86.31 | 99.25 / 92.31 | 47.18 / 119.25 | 1039.8 / 1410.1 |
| BreastMNIST (M3) | `raw` | 76.56 / 77.44 | 81.85 / 81.15 | 83.24 / 81.54 | 81.73 / 81.03 | 83.66 / 81.79 | **86.82 / 82.69** | 64.36 / 36.92 | 7.22 / 4.03\* | 661.4 / 607.1 |
| OrganAMNIST (M3) | `raw` | 87.62 / 52.36 | 96.67 / 78.17 | 97.56 / 80.51 | 97.60 / **81.29** | 96.06 / 75.75 | **97.78** / 80.61 | 97.79 / 82.04 | 25.15 / 86.21 | 827.5 / 1118.0 |
| PneumoniaMNIST (M3) | `ln` | 90.70 / 82.18 | 93.40 / 83.65 | 92.98 / 83.37 | 92.88 / 83.33 | 91.06 / 82.56 | **93.93 / 84.04** | 93.71 / 81.99 | 46.30 / 49.52\* | 957.2 / 1165.1 |

*\*Validation-tuned BP (`E=1`) recovers small-sample stability at much higher CPU cost: `BreastMNIST` **86.62% / 83.21%** (`72.05s`, **10.0×** slower than FK-FP E=3), `PneumoniaMNIST` **93.11% / 84.97%** (`228.34s`, **4.9×** slower), `CXR` **91.04% / 73.75%** (`620.03s`, **7.7×** slower). Additional baselines: `FMNIST K-ELM` 97.93% / 83.90% (`0.22s`); `CIFAR2 BP (E=3)` 97.78% / 92.17% (`39.27s`); `ECG5000 BP (E=3)` 93.06% / 94.16% (`31.44s`); `OrganAMNIST BP (E=3)` 98.35% / 85.29% (`257.5s`).*

## Visual Results

![Twelve-Dataset Benchmark Summary](assets/fig3_main_benchmarks.png)
![Matched-E Few-Shot ROC-AUC Curves](assets/fig4_fewshot.png)
![Component Attribution Ablations](assets/fig5_ablation.png)
![Theoretical and Solver Verification](assets/fig6_theory_scaling.png)

## Citation & Acknowledgements

See [`CITATION.cff`](CITATION.cff) for software citation metadata.

- **Authors:** Boddu Saran, Varshita Killampalli, Sevita Vasantula, Likith Palakurthi (Department of Artificial Intelligence and Data Science, Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, India)
- **Acknowledgements:** Supervision and technical feedback by Lecturer Milton and Dean Soman.
- **License:** MIT (see [`LICENSE`](LICENSE)).
