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

1. **Train-Only Adaptive Feature Conditioning (AFC):** Selects between row-wise LayerNorm (`ln`, epsilon `1e-4`), shrinkage feature standardisation (`fs`, `s=0.1`, epsilon `1e-2`), and raw features with an intercept (`raw`) strictly on training folds using stratified inner cross-validation (no test leakage; `raw` fallback when `N < 20`). ZCA whitening (`zca`) is also available for controlled comparisons.
2. **Variance-Calibrated QR Target Synthesis & Invertible Readout:** Uses QR-orthogonalised input/label projection matrices `(Q_l, U_l)`, smooth bijective `tanh(.)`, and automatic label-gain calibration `rho* in [0.5, 8.0]`, enabling exact local layerwise decoding via `artanh(.) U_l^+`.
3. **Adaptive Primal / Dual Solver Switch & Streaming RLS:**
   - **`N >= m` (Primal):** Centred ridge regression with closed-form Generalised Cross-Validation (GCV) `lambda_l` selection (token-normalised residual sum of squares in convolutional layers) and Sherman-Morrison rank-1 streaming updates (`StreamingRLS`) at the head layer.
   - **`N < m` (Dual):** Exact Leave-One-Out Cross-Validation (LOOCV) dual kernel ridge (classical push-through identity verified to `<= 1.31e-13` in `float64`, plus RBF and Nystrom RBF extensions).
4. **Multi-Scale Convolutional Pooling & E-Seed Ensembling:** Extracts LayerNorm-ed `[mean; max]` descriptors across odd convolutional blocks (plus `2x2` spatial quadrant means at the final 2D-CNN block) and sums logits over `E` independent seeds.

> **Unified 10-Fold Single-GPU Benchmark Release:** `experiments/unified_10fold/` splits the 10-fold single-GPU benchmark suite cleanly into modular scripts (`common.py`, `stats.py`, `afc.py`, `runner.py`, `stage1_benchmarks.py`, `stage2_ablations.py`, `stage3_fewshot.py`, `stage4_cpu_parity.py`, and `run_all.py`) covering all 12 benchmarks, full-split component attribution ablations (`0.00%` Table 5-to-Table 9 parity in `results/unified_10fold/parity_assert.json`), strictly disjoint few-shot sweeps (`FK-FP Lin Dual` with inner-CV AFC and fair train-only tuned BP), and Stage 4 CPU-GPU numerical parity on a single NVIDIA Tesla T4 GPU (`float32` inputs, PyTorch `2.11.0+cu130`).

## Repository Layout

```text
src/fkfp/
  core.py        # AFC, QR/tanh targets, adaptive GCV/LOOCV/Nystrom solvers, RLS, exact readout
  models.py      # MLP, 1D-CNN, 2D-CNN, 2D-ViT FP / RF / FK-FP implementations (CPU & CUDA)
  baselines.py   # Matched BP, validation-tuned BP, greedy Local Supervision (LS), and K-ELM
  data.py        # Dataset loading and deterministic class-balanced subsampling
examples/
  quickstart_demo.py        # End-to-end synthetic classification demo
  worked_example.py         # Sherman-Morrison RLS vs. batch ridge equivalence check
  verify_paper_example.py   # Deterministic 1D-CNN walkthrough exercising primal & dual branches
experiments/
  prepare_data.py           # Downloads & caches all 12 benchmark datasets
  unified_10fold/           # Segmented 10-fold single-GPU suite (run standalone or via run_all.py)
    common.py               # Path discovery, device helpers, dataset loader, 10-fold splitter
    stats.py                # Paired t, exact Wilcoxon, Holm, BH-FDR, McNemar, uniform P/R/F1
    afc.py                  # Train-only AFC selectors (stratified inner-CV)
    runner.py               # Single-fold runner across all closed-form & gradient models
    stage1_benchmarks.py    # 12-dataset 10-fold benchmarks + Holm/BH + McNemar + P/R/F1
    stage2_ablations.py     # Full-split 10-fold ablations + parity assertions
    stage3_fewshot.py       # Disjoint few-shot sweeps (FK-FP Lin Dual + fair tuned BP)
    stage4_cpu_parity.py    # Isolated host-CPU numerical parity check
    run_all.py              # CLI orchestrator (--stages 1 2 3 4)
  exp_referee_theory.py     # Primal-dual precision, network RLS, local readouts, GCV vs. val
  exp_referee_full.py       # Earlier 5-fold runner (retained for audit history)
  export_latex_tables.py    # Aggregates summary CSVs
  plot_referee_figures.py   # Generates plots in assets/*.png
tests/
  test_fkfp_core.py         # Unit tests covering core solvers, RLS, readout, and baselines
results/
  unified_10fold/           # Primary 10-fold single-T4 CSV/JSON artifacts (parity, Holm/BH, McNemar, P/R/F1)
  referee_*.csv             # Earlier 5-fold audit history
  theory_*.{csv,json}       # Mathematical & scaling verification outputs
assets/
  fig3_main_benchmarks.png  # 12-dataset unified 10-fold Acc & ROC-AUC summary
  fig4_fewshot.png          # Matched-E (E=3) disjoint few-shot ROC-AUC curves w/ tuned BP
  fig5_ablation.png         # Full-split 10-fold FMNIST & CNN component attribution
  fig6_theory_scaling.png   # Primal-dual crossover, precision, local readouts, GCV vs. val
```

## Installation & Quick Verification

```bash
python -m pip install -e ".[dev]"

# Run unit tests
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

## Reproducing the Unified 10-Fold Suite & Theory Checks

```bash
# 1. Prepare all 12 datasets into local cache
export FKFP_DATA_DIR=./data_cache
python experiments/prepare_data.py

# 2. Theoretical / precision / RLS / GCV verification
python experiments/exp_referee_theory.py

# 3. Segmented 10-fold single-GPU suite (run all or individual stages)
export FKFP_INPUT_ROOT=./data_cache
export FKFP_OUT_DIR=./results/unified_10fold
python experiments/unified_10fold/run_all.py --stages 1 2 3 4
# Or run stages independently:
# python experiments/unified_10fold/stage1_benchmarks.py
# python experiments/unified_10fold/stage2_ablations.py
# python experiments/unified_10fold/stage3_fewshot.py
# python experiments/unified_10fold/stage4_cpu_parity.py
```

## Unified 10-Fold Benchmark Results (`results/unified_10fold/s1_master_summary.csv`)

All twelve benchmarks executed sequentially on a single **NVIDIA Tesla T4 GPU** (`float32` inputs, full `trainval` splits, `StratifiedKFold(10, shuffle=True, random_state=42)` on 11 datasets and 10 disjoint 10k draws on `CIFAR10`; bold highlights the best closed-form method per dataset):

| Dataset | AFC | RF (AUC/Acc) | LS (AUC/Acc) | Base FP E=3 (AUC/Acc) | Base+Pool E=3 (AUC/Acc) | FK-FP E=1 (AUC/Acc) | FK-FP E=3 (AUC/Acc) | BP E=1 (AUC/Acc) | Time FK3 / LS / BP1 (s) | VRAM FK3 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FMNIST | `ln` | 97.96 / 84.06 | 98.96 / 89.59 | 98.42 / **86.77** | — | 98.36 / 85.90 | **98.53** / 86.54 | 99.05 / 89.07 | 1.73 / 21.13 / 10.69 | 2412 |
| Promoters | `raw` | 80.44 / 73.08 | 92.91 / 85.72 | 89.67 / 82.36 | 91.57 / **84.24** | 90.68 / 83.36 | **91.63** / 84.20 | 93.22 / 86.16 | 5.27 / 43.62 / 13.68 | 814 |
| PTBXL-MI | `fs` | 94.77 / 89.96 | 96.68 / 92.29 | 96.66 / 91.59 | 97.49 / 92.79 | 96.94 / 92.32 | **97.94** / **93.31** | 99.25 / 96.53 | 9.73 / 34.27 / 28.79 | 1638 |
| CIFAR2 ViT | `ln` | 86.74 / 79.06 | 93.96 / 86.54 | **91.98** / **84.00** | — | 90.65 / 82.59 | 91.73 / 83.55 | 97.05 / 90.96 | 3.50 / 17.35 / 14.91 | 3963 |
| CIFAR10 | `raw` | 81.49 / 40.53 | 91.91 / 61.93 | 87.94 / 52.99 | 88.22 / 54.56 | 86.87 / 52.77 | **89.14** / **56.26** | 93.79 / 66.14 | 45.80 / 69.74 / 57.27 | 1962 |
| CXR | `raw` | 87.57 / 72.18 | 92.41 / 76.47 | 93.15 / 78.62 | 93.13 / 78.17 | 93.23 / 79.49 | **94.55** / **80.82** | 92.14 / 75.03 | 3.86 / 28.11 / 10.28\* | 909 |
| OCT | `raw` | 82.15 / 62.94 | 98.99 / 94.63 | 99.21 / 96.08 | 99.37 / **96.59** | 98.28 / 92.61 | **99.39** / 95.37 | 99.94 / 98.78 | 3.14 / 21.65 / 16.65 | 778 |
| ECG5000 | `raw` | 88.20 / 91.38 | 85.53 / 91.76 | 89.14 / 92.26 | 88.22 / 92.77 | 88.74 / 92.98 | **90.22** / **93.42** | 92.25 / 93.91 | 0.97 / 2.84 / 0.64 | 66 |
| BloodMNIST | `raw` | 89.90 / 60.17 | 98.60 / 87.46 | 98.27 / 85.55 | **98.58** / **87.15** | 97.56 / 82.79 | 98.57 / 86.47 | 99.30 / 92.31 | 2.57 / 16.68 / 6.90 | 303 |
| BreastMNIST | `raw` | 76.93 / 76.86 | 80.89 / 80.26 | 84.86 / 81.73 | 82.45 / 80.32 | 83.13 / 80.77 | **87.44** / **82.95** | 68.40 / 48.08 | 0.94 / 2.72 / 0.36\* | 95 |
| OrganAMNIST | `raw` | 88.15 / 53.82 | 96.75 / 78.57 | 97.58 / 80.10 | 97.69 / **81.60** | 96.21 / 75.86 | **97.90** / 81.21 | 97.86 / 82.61 | 1.76 / 9.63 / 4.63 | 161 |
| PneumoniaMNIST | `raw` | 90.50 / 82.20 | 92.59 / 82.40 | 93.27 / 83.46 | 93.31 / 83.51 | 89.19 / 82.90 | **93.63** / **83.81** | 93.68 / 85.51 | 2.13 / 12.34 / 3.60\* | 203 |

*\*Validation-tuned BP (`E=1`): `BreastMNIST` **87.45 / 83.14** (`7.67s`, **8.2x** slower than FK-FP E=3), `PneumoniaMNIST` **93.03 / 85.03** (`13.55s`, **6.4x** slower), `CXR` **93.53 / 79.65** (`37.75s`, **9.8x** slower). Additional baselines: `FMNIST K-ELM` 97.94 / 84.01 (`0.19s`); `CIFAR2 BP (E=3)` 97.91 / 92.32; `ECG5000 BP (E=3)` 93.04 / 94.09; `OrganAMNIST BP (E=3)` 98.45 / 85.45.*

### Key Statistical & Parity Checks
- **Multiple-testing correction (`results/unified_10fold/master_stats_holm_bh.csv`):** With `n=10` stratified folds (exact two-sided Wilcoxon floor `2/2^10 = 0.00195`), **5/12** datasets show significant accuracy *gains* over `Base FP (E=3)` surviving Holm-Bonferroni under exact Wilcoxon (`ECG5000`, `PTBXL-MI`, `Promoters`, `CIFAR10`, `CXR`; **4/12** under paired t-test) and **7/12** under BH-FDR (adding `OrganAMNIST` and `BloodMNIST`). `FMNIST` (`+0.11%` AUC, `-0.23%` Acc, `p_w,holm = 0.0234`) and `CIFAR2` ViT (`-0.45%` Acc, `q_w,BH = 0.0410`) slightly favour `Base FP` on accuracy.
- **Stage 1 <-> Stage 2 parity (`results/unified_10fold/parity_assert.json`):** `delta_auc_pct = 0.0`, `delta_acc_pct = 0.0` across `Promoters`, `PTBXL-MI`, `BreastMNIST`, and `CIFAR10`.
- **Host CPU-GPU numerical parity (`results/unified_10fold/cpu_parity_rss.csv`, fold 0):** `CXR` delta AUC = `0.001%` (`75.9s` CPU vs. `3.86s` GPU), `ECG5000` delta AUC = `0.002%`, `BreastMNIST` delta AUC = `0.021%`. *(Note: container-level `ru_maxrss` reports shared parent host HWM inside cloud containers and is omitted as algorithmic memory; GPU VRAM is measured via `torch.cuda.max_memory_allocated()`.)*
- **Full-split ablation highlight:** Removing GCV (`lambda=10`) collapses `BreastMNIST` (`-21.25%` AUC), `CIFAR10` (`-18.27%` AUC, `-30.00%` Acc), and `Promoters` (`-8.00%` AUC); on full `PTBXL-MI` (`9,158` records), fixed `lambda=10` slightly outperforms GCV (`97.41% / 93.04%` vs. `96.94% / 92.32%`).

## Visual Results

![Twelve-Dataset Unified 10-Fold Benchmark Summary](assets/fig3_main_benchmarks.png)
![Matched-E Few-Shot ROC-AUC Curves](assets/fig4_fewshot.png)
![Full-Split 10-Fold Component Attribution Ablations](assets/fig5_ablation.png)
![Theoretical and Solver Verification](assets/fig6_theory_scaling.png)

## Citation & Acknowledgements

See [`CITATION.cff`](CITATION.cff) for software citation metadata.

- **Authors:** Boddu Saran, Varshita Killampalli, Sevita Vasantula, Likith Palakurthi (Department of Artificial Intelligence and Data Science, Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, India)
- **Acknowledgements:** Guidance and constructive technical feedback by Dr. Milton Mondal (Assistant Professor) and Dr. Soman K. P. (Professor and Dean), Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore.
- **License:** MIT (see [`LICENSE`](LICENSE)).
