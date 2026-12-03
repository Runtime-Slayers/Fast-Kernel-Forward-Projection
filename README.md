<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=24&duration=2600&pause=1100&color=1D4ED8&center=true&vcenter=true&width=960&lines=Fast-Kernel+Forward+Projection+(FK-FP+v1+%26+v2);Backpropagation-Free+Closed-Form+Deep+Learning;Adaptive+Conditioning+%C2%B7+Dual+RKHS+%C2%B7+GCV%2FLOOCV+%C2%B7+Streaming+RLS" alt="Fast-Kernel Forward Projection Typing Header" />

# Fast-Kernel Forward Projection (FK-FP v2)

<p><strong>Higher-Accuracy, Generalised Closed-Form Learning Without Backpropagation</strong></p>

[![Organization](https://img.shields.io/badge/Runtime%20Slayers-Team%208%20%C2%B7%20Amrita%20AI-0f172a?style=for-the-badge&logo=github)](https://github.com/Runtime-Slayers)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-2563eb?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![CI](https://img.shields.io/badge/Tests-Pytest%20Verified-0d9488?style=for-the-badge&logo=pytest&logoColor=white)](.github/workflows/ci.yml)
[![Base Paper](https://img.shields.io/badge/Grounded%20In-Nature%20Communications%202026-7c3aed?style=for-the-badge)](https://doi.org/10.1038/s41467-026-69161-1)

*Boddu Saran, Varshita K, Sevita, and P. Likith — Team 8, Semester 6, Amrita Vishwa Vidyapeetham (Coimbatore, India)*

</div>

---

## Executive Summary

**Forward Projection (FP)** (O'Shea & Rajendran, *Nature Communications* 17:2414, 2026) trains deep neural networks **without backpropagation, weight-transport symmetry, or iterative epochs** by solving each layer $l \in \{1, \dots, L\}$ in closed form onto randomly synthesized local target potentials in a single forward pass.

However, deploying Base FP across wide, deep, amplitude-sensitive, few-shot, or streaming workloads exposes four structural bottlenecks:
1. **ReLU activation collinearity & rank collapse** producing ill-conditioned Gram matrices $A_{l-1}^\top A_{l-1}$ from upstream layer activations $A_{l-1}$.
2. **Non-invertible $\operatorname{sign}(\cdot)$ targets** preventing exact analytical layer-wise label decoding.
3. **Unfavorable $\mathcal{O}(m_{l-1}^3)$ primal matrix inversion** when incoming feature width $m_{l-1}$ exceeds training sample count $N$ ($N < m_{l-1}$), alongside strictly linear feature maps.
4. **Static batch rigidity** requiring full matrix re-inversion whenever new observations arrive.

This repository presents the **complete two-stage research progression (`FK-FP v1` $\rightarrow$ `FK-FP v2`)**, full PyTorch implementation, multi-modality benchmarks across **12 datasets** (5 base-paper benchmarks + 7 biomedical/time-series generalisation tasks), ablation & complexity suites, and the *Nature Communications*-style LaTeX manuscript sources.

> **Key Empirical Summary:** **Fast-Kernel FP v2** outperforms Base FP in test accuracy and Area Under the ROC Curve (AUC) on **all 5 base-paper benchmarks** and **all 7 generalisation benchmarks** while remaining **100% single-pass and backpropagation-free**. Against full iterative Adam Backpropagation (BP), BP retains the lead on 7 of the 12 full-data benchmarks, while **FK-FP v2 outperforms BP** on **CIFAR-10** ($50.8\%$ vs $49.2\%$), **Chest X-Ray (CXR)** ($80.6\%$ vs $75.6\%$), **ECG5000** ($96.6\%$ vs $96.1\%$), and **BreastMNIST** ($83.7\%$ vs $51.6\%$), and remains discriminative in few-shot regimes where BP collapses near chance.

---

## Table of Contents

- [1. Evolution of Our Work: Base FP → FK-FP v1 → FK-FP v2](#1-evolution-of-our-work-base-fp--fk-fp-v1--fk-fp-v2)
- [2. System Architecture & Block Diagrams](#2-system-architecture--block-diagrams)
- [3. Detailed Block-by-Block Technical Explanation](#3-detailed-block-by-block-technical-explanation)
- [4. Architectural Comparison Matrix](#4-architectural-comparison-matrix)
- [5. Benchmark Results & Empirical Analysis](#5-benchmark-results--empirical-analysis)
- [6. Worked Numerical Walkthrough](#6-worked-numerical-walkthrough)
- [7. Repository Structure](#7-repository-structure)
- [8. Quickstart, Testing & Reproduction](#8-quickstart-testing--reproduction)
- [9. Team & Citations](#9-team--citations)

---

## 1. Evolution of Our Work: Base FP → FK-FP v1 → FK-FP v2

| Stage | What We Built | Key Discovery & Empirical Lesson |
| :--- | :--- | :--- |
| **Base FP** *(O'Shea & Rajendran, 2026)* | Single-pass layer-wise ridge regression onto $\operatorname{sign}(A_{l-1}Q_l) + \operatorname{sign}(Y U_l)$ using fixed random input/label projections $(Q_l, U_l)$ and one-hot labels $Y$. | Eliminates backpropagation, but suffers from ReLU rank collapse, non-invertible $\operatorname{sign}(\cdot)$ targets, $\mathcal{O}(m_{l-1}^3)$ inversion in few-shot ($N < m_{l-1}$), and static batching. |
| **Fast-Kernel FP v1** *(Theoretical Monograph)* | Introduced Zero-Phase Component Analysis (**ZCA**) / **LayerNorm (LN)** pre-conditioning, bijective $\tanh$ targets, variance-calibrated $(Q_l, U_l)$, the **Adaptive Primal/Dual Solver Switch** ($N < m_{l-1}$ vs $N \ge m_{l-1}$), Reproducing Kernel Hilbert Space (**RKHS**) kernels, **Streaming Recursive Least Squares (RLS)** (Sherman–Morrison / Woodbury), and **Exact Invertible Readout** ($\operatorname{artanh}$). | Addressed the four mathematical bottlenecks and improved FMNIST ($86.3\%$) & CIFAR-2 ($83.3\%$), **but regressed on Promoters ($-1.6$ pts) and CIFAR-10 ($-5.8$ pts)** because global row-wise LayerNorm destroyed amplitude-coded features and fixed ridge penalty $\lambda_l$ mis-scaled across layers. |
| **Fast-Kernel FP v2** *(Final Architecture)* | Added **(1) Adaptive Feature Conditioning (AFC)** with shrinkage **Feature Standardisation (FS)** selected from training data only, **(2) QR-orthogonalised variance-calibrated targets** with label gain $\rho$, **(3) Closed-form auto-regularisation via Generalized Cross-Validation (GCV) & Leave-One-Out Cross-Validation (LOOCV) + Nyström RBF**, **(4) Multi-scale pooled CNN head**, and **(5) Projection Ensembling ($E=3$)**. | **Repaired every v1 regression and achieved best closed-form accuracy on 12/12 benchmarks** — auto-tuning $\lambda_l$ without hand-tuned penalties, with zero test leakage and single-pass training. |

### Key Notation & Acronyms

- **Model Families & Baselines:** **RF** = Random Features (fixed normalized random projections + ridge head); **FP (Base)** = Base Forward Projection; **FK-FP v1 / v2** = Fast-Kernel Forward Projection v1 / v2; **BP (Ref.)** = Iterative Adam Backpropagation reference.
- **Dimensions:** $N$ = training samples; $n$ = token rows entering a layer ($n = N$ for MLPs; total spatial/temporal patches across $N$ samples for CNNs); $m \equiv m_{l-1}$ = incoming feature width at layer $l$; $m_l$ = width of layer $l$; $m_L$ = number of output classes.

---

## 2. System Architecture & Block Diagrams

### 2.1 Fast-Kernel FP v2 Layer & Network Block Diagram

<p align="center">
  <a href="assets/fast_kernel_fp_v2_architecture.svg">
    <img src="assets/fast_kernel_fp_v2_architecture.svg" width="100%" alt="Fast-Kernel Forward Projection v2 Complete Architecture Block Diagram" />
  </a>
</p>

### 2.2 Multi-Layer Cascade & Phase Separation (`l = 1 → ⋯ → L`)

Because each layer solves a local convex closed-form problem, **training** and **inference** are cleanly decoupled, and different layers inside the same network can dynamically select opposite solver branches depending on $N \gtrless m_{l-1}$:

```mermaid
flowchart LR
    subgraph Train["Phase 1: Single-Pass Training (per seed e = 1..E, l = 1..L)"]
        direction LR
        X["Input X = A₀"] --> C1["AFC₁<br/>(LN/FS/ZCA/Raw)"]
        C1 -->|"Â₀"| S1{"Switch₁<br/>N ≷ m₀"}
        S1 -->|"Dual or Primal"| W1["Solve W₁<br/>(LOOCV / GCV)"]
        W1 --> F1["A₁ = f(Â₀W₁)"]
        F1 --> C2["AFC₂"]
        C2 -->|"Â₁"| S2{"Switch₂<br/>N ≷ m₁"}
        S2 -->|"Dual or Primal"| W2["Solve W₂"]
        W2 --> Dots["⋯ → Head + Layer L"]
        Dots --> Ens["Average Logits Over E=3 Seeds<br/>Ẑ_L = (1/E) ∑ Z_L^(e)"]
        Y["Labels Y"] -.->|"Q₁, U₁ + tanh"| W1
        Y -.->|"Q₂, U₂ + tanh"| W2
        W1 -.->|"Audit"| R1["Ŷ₁ = artanh(…)U₁⁺"]
        W2 -.->|"Audit"| R2["Ŷ₂ = artanh(…)U₂⁺"]
    end

    subgraph Infer["Phase 2: Label-Free Forward Inference (Q_l, U_l, Z̃_l Discarded)"]
        direction LR
        XT["x_new"] --> IC1["Frozen Cond₁"] --> IW1["W₁ → ReLU"] --> IC2["Frozen Cond₂"] --> IW2["W₂ → ⋯"] --> Out["P̂ = softmax(Ẑ_L)"]
    end
```

### 2.3 Preceding Fast-Kernel FP v1 Block Diagram (Baseline Monograph)

<details>
<summary><b>Click to view the original Fast-Kernel FP v1 architectural diagram (before AFC, GCV/LOOCV, Multi-Scale Head & Ensembling)</b></summary>

<p align="center">
  <img src="assets/fast_kernel_fp_v1_diagram.webp" width="90%" alt="Fast-Kernel FP v1 Architecture Block Diagram" />
</p>

</details>

---

## 3. Detailed Block-by-Block Technical Explanation

### Block 1 — Adaptive Feature Conditioning (AFC)
Downstream of $\operatorname{ReLU}(Z_{l-1})$, activations are sparse, non-negative, and strongly collinear. FK-FP v2 unifies four conditioning modes in `Conditioner` (`src/fkfp_core.py`) and selects the optimal mode per dataset **strictly on an 85%/15% training-only split** (`afc_select` in `experiments/exp1_runner.py`):

- **Shrinkage Feature Standardisation (`fs`)** — Preserves cross-feature amplitude ordering (essential for ECG waveforms and DNA $k$-mers that row-wise LayerNorm erases) while driving column means $\mu_{l-1}$ to zero and bounding nullspace singular values (with fixed shrinkage $s = 0.1$ and jitter $\epsilon = 10^{-2}$):

$$\hat{\sigma}_j^2 = (1 - s)\,\sigma_j^2 + s\,\overline{\sigma^2} + \epsilon, \qquad \hat{A}_{l-1} = (A_{l-1} - \mathbf{1}\mu_{l-1})\,\operatorname{diag}(\hat{\sigma}^{-1})$$

- **Row-Wise LayerNorm (`ln`)** — Per-sample zero-mean, unit-variance scaling at $\mathcal{O}(nm)$ cost; optimal for wide dense layers and visual patches.
- **Spectral-Shrinkage Fractional ZCA (`zca`)** — Zero-Phase Component Analysis whitening via $\Sigma_{l-1}^{-1/2}$ (with eigenvalue floor $0.5\,\overline{\lambda}_{\text{cov}}$ and fractional power $0.25$ on centered activations $\bar{A}_{l-1} = A_{l-1} - \mathbf{1}\mu_{l-1}$), proven in [`paper/si.tex`](paper/si.tex) and [`paper/references/dual_kernel_and_whitened_forward_projection_fast_kernel_fp.tex`](paper/references/dual_kernel_and_whitened_forward_projection_fast_kernel_fp.tex) to minimize expected distortion $\|\hat{A}_{l-1} - \bar{A}_{l-1}\|_F^2$.
- **Raw + Intercept (`raw`)** — Appends a unit bias column without rescaling, preserving absolute signal magnitude when required (e.g., nucleotide sequences).

---

### Block 2 — Orthogonal Variance-Calibrated Target Synthesis
Before training layer $l$, fixed random projection matrices $Q_l \in \mathbb{R}^{m_{l-1} \times m_l}$ (indexed by $(a, b)$) and $U_l \in \mathbb{R}^{m_L \times m_l}$ (indexed by $(c, b)$) are drawn with variance matched to layer dimensions and **QR-orthonormalised** (`make_Q`, `make_U`), where $U_l^+$ denotes the Moore–Penrose pseudoinverse:

$$(Q_l)_{ab} \sim \mathcal{N}\!\left(0, \frac{1}{m_{l-1}}\right) \xrightarrow{\text{column QR}} \text{orthonormal columns}, \qquad (U_l)_{cb} \sim \mathcal{N}\!\left(0, \frac{1}{m_L}\right) \xrightarrow{\text{row QR}} U_l U_l^+ = I_{m_L}$$

Passing both projections through the $C^\infty$ diffeomorphism $g(\cdot) = \tanh(\cdot)$ produces bounded, zero-centred, bijective target potentials:

$$\tilde{Z}_l = \tanh(\hat{A}_{l-1} Q_l) + \rho\,\tanh(Y U_l) \in (-1-\rho,\, 1+\rho)^{n \times m_l}$$

where label gain $\rho$ can be fixed or matched automatically in closed form to $\operatorname{std}(\tanh(\hat{A}_{l-1}Q_l)) / \operatorname{std}(\tanh(Y U_l))$.

---

### Block 3 — Adaptive Solver Switch & Closed-Form Auto-Regularisation
At each layer (and the output head), `solve_adaptive` inspects the sample-to-feature ratio $N \gtrless m \equiv m_{l-1}$ and computes layer pre-activations $Z_l = \hat{A}_{l-1} W_l$ (or $K_{l,\text{test}}\alpha_l$ for nonlinear kernels):

1. **Dual Kernel Ridge Branch ($N < m$ — Sample-Scarce / Wide Layers):**
   Solves an $N \times N$ kernel system instead of an $m \times m$ matrix, with computational speedup scaling as $(m/N)^2$:

   $$\alpha_l = (K_l + \lambda_l I_N)^{-1} \tilde{Z}_l, \qquad W_l^{\text{dual, lin}} = \hat{A}_{l-1}^\top \alpha_l$$

   - **Exact Primal–Dual Equivalence (Push-Through Identity):** For a linear kernel $K_l = \hat{A}_{l-1}\hat{A}_{l-1}^\top$, $\hat{A}_{l-1}^\top (\hat{A}_{l-1}\hat{A}_{l-1}^\top + \lambda_l I_N)^{-1} \tilde{Z}_l = (\hat{A}_{l-1}^\top \hat{A}_{l-1} + \lambda_l I_m)^{-1} \hat{A}_{l-1}^\top \tilde{Z}_l$ identically.
   - **RKHS Nonlinear Generalisation:** Supports Radial Basis Function (**RBF**) kernels $\kappa(\mathbf{u}, \mathbf{v}) = \exp(-\gamma\|\mathbf{u}-\mathbf{v}\|_2^2)$ with median-distance bandwidth $\gamma$, plus a **Nyström RBF head** ($M_{\max}=1500$ centres) when $N \ge m$.
   - **Exact LOOCV Auto-$\lambda_l$:** Computes leave-one-out error across the candidate grid $\Lambda_{\text{dual}}$ directly from the single eigendecomposition $K_l = V\operatorname{diag}(\nu)V^\top$ and hat-matrix diagonal $H_{ii}(\lambda)$.

2. **Primal Ridge & Streaming RLS Branch ($N \ge m$ — Data-Rich / Streaming):**
   - **GCV Auto-$\lambda_l$:** Diagonalises the token-normalised Gram matrix $G_l = \tfrac{1}{n}\hat{A}_{l-1}^\top \hat{A}_{l-1}$ once and selects $\lambda_l^{\text{GCV}} = \arg\min_{\lambda} \frac{\text{RSS}(\lambda)}{(1 - \text{df}(\lambda)/n)^2}$, where $\text{RSS}(\lambda)$ is the fitted residual sum of squares and $\text{df}(\lambda) = \operatorname{tr}(G_l(G_l+\lambda I)^{-1})$ is the effective degrees of freedom.
   - **Streaming Online RLS (`StreamingRLS`):** Maintains $P_l = (G_l + \lambda_l I)^{-1}$ and updates weights incrementally per arriving sample $(\hat{\mathbf{a}}, \tilde{\mathbf{z}})$ via the **Sherman–Morrison** rank-1 update (or **Woodbury** for mini-batches of size $B$) in $\mathcal{O}(m^2 + m\,m_l)$ time:

   $$\mathbf{k}_l = \frac{P_l \hat{\mathbf{a}}}{1 + \hat{\mathbf{a}}^\top P_l \hat{\mathbf{a}}}, \qquad P_l^{\text{new}} = P_l - \mathbf{k}_l \hat{\mathbf{a}}^\top P_l, \qquad W_l^{\text{new}} = W_l + \mathbf{k}_l\big(\tilde{\mathbf{z}}^\top - \hat{\mathbf{a}}^\top W_l\big)$$

---

### Block 4 — Multi-Scale Pooled Head (Convolutional Architectures)
After every odd-indexed convolutional layer in 1D/2D-CNNs (`train_conv1d_fp`, `train_conv2d_fp`), activations are aggregated into LayerNorm-ed $[\text{mean};\, \max]$ descriptors (plus four spatial quadrant means at the final 2D-CNN layer) and concatenated across blocks before solving the adaptive output head against $\pm 1$ targets. This preserves extremal spatial/temporal activations discarded by global average pooling alone.

---

### Block 5 — Projection Ensembling ($E$ Seeds)
All random projections $\{Q_l^{(e)}, U_l^{(e)}\}$ are drawn independently across $E = 3$ seeds, trained in closed form, and their final logits averaged:

$$\hat{Z}_L = \frac{1}{E}\sum_{e=1}^E Z_L^{(e)}, \qquad \hat{P} = \operatorname{softmax}(\hat{Z}_L)$$

Because each member is an unbiased closed-form model, averaging reduces Monte-Carlo target variance while remaining completely feedback-free.

---

### Block 6 — Exact Invertible Local Readout
Because $g = \tanh$ is strictly invertible on $(-1, 1)$ with $g^{-1} = \operatorname{artanh}$, any intermediate layer $l$ can decode local class predictions directly from $Z_l = \hat{A}_{l-1}W_l$ via `exact_readout` (with safety clamp $\delta = 10^{-3}$):

$$\hat{Y}_l = \operatorname{artanh}\!\Big(\operatorname{clip}\big(Z_l - \tanh(\hat{A}_{l-1} Q_l),\, -1+\delta,\, 1-\delta\big)\Big)\, U_l^+$$

When the local regression fit is exact ($Z_l = \tilde{Z}_l$), $\hat{Y}_l = Y$ identically (zero-distortion local recovery), enabling layer-by-layer interpretability audits and optional Residual Error-Guided Targets (RGT).

---

## 4. Architectural Comparison Matrix

| Component | Base FP *(O'Shea & Rajendran, 2026)* | Fast-Kernel FP v1 *(Monograph)* | Fast-Kernel FP v2 *(Final — This Repo)* |
| :--- | :--- | :--- | :--- |
| **Input Conditioning** | Raw $A_{l-1}$ + intercept | Global ZCA or row-wise LayerNorm | **AFC**: Train-only 85/15 selection over `LN`, shrinkage `FS`, `ZCA`, `raw+1` |
| **Target Nonlinearity** | Discontinuous $\operatorname{sign}(\cdot)$ | Smooth bijective $\tanh(\cdot)$ | Smooth bijective $\tanh(\cdot)$ + **label gain $\rho$** |
| **Random Projections** | Unscaled $\mathcal{N}(0, 1)$ | Variance-calibrated $1/m$ | Variance-calibrated + **QR-orthogonalised $(Q_l, U_l)$** |
| **Solver Branching** | Monolithic primal $\mathcal{O}(m^3)$ | Adaptive Switch ($N < m$ dual vs $N \ge m$ primal) | Adaptive Switch + **Nyström RBF head** ($M_{\max} = 1500$) |
| **Regularisation ($\lambda_l$)** | Fixed hand-tuned $\lambda$ | Fixed hand-tuned $\lambda$ | **Auto-tuned $\lambda_l$**: closed-form **GCV** (primal) & **LOOCV** (dual) |
| **CNN Feature Head** | Final-layer Global Avg Pool | Final-layer Global Avg Pool | **Multi-scale `[mean; max]` + 4-quadrant pooling** |
| **Variance Reduction** | Single seed ($E = 1$) | Single seed ($E = 1$) | **Projection Ensembling** ($E = 3$ independent seeds) |
| **Online Adaptation & Audit** | Static batch; surrogate readout | Sherman–Morrison RLS + exact $\operatorname{artanh}$ readout | Sherman–Morrison / Woodbury RLS + exact $\operatorname{artanh}$ readout |

---

## 5. Benchmark Results & Empirical Analysis

All values below are extracted directly from the released result CSVs/JSONs in [`results/`](results/) (generated programmatically via [`paper/make_tables.py`](paper/make_tables.py) and [`paper/make_figures.py`](paper/make_figures.py)).

### 5.1 Base-Paper Five-Task Suite (`results/exp1_*.csv`)

Datasets match O'Shea & Rajendran (2026): **FMNIST** (Fashion-MNIST 10-class images), **Promoters** (Human non-TATA DNA promoter sequences), **PTBXL-MI** (PTB-XL 12-lead ECG Myocardial Infarction), **CIFAR-2** (binary CIFAR-10 vehicle/animal split, classes 0 vs 1; BP not evaluated in `exp1_cifar2.csv`), and **CIFAR-10** (10-class natural images, 1,000 samples/class).

| Dataset & Backbone | Metric | RF | FP (Base) | FK-FP v1 (LN) | **FK-FP v2 (Ours)** | BP (Ref.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FMNIST** (`MLP 3×1000`, 5 folds) | AUC (%) | 98.0 ± 0.0 | 98.3 ± 0.0 | 98.4 ± 0.0 | **98.5 ± 0.0** | 99.0 ± 0.0 |
| | Acc (%) | 83.8 ± 0.0 | 86.3 ± 0.1 | 86.3 ± 0.1 | **86.8 ± 0.0** (`+0.5`) | 88.8 ± 0.3 |
| | Time (s) | 2.18 | 6.05 | 8.51 | 25.05 | 197.87 |
| **Promoters** (`1D-CNN`, 3 folds) | AUC (%) | 78.7 ± 0.1 | 89.3 ± 0.0 | 87.5 ± 0.0 | **90.2 ± 0.0** | 93.3 ± 0.2 |
| | Acc (%) | 71.6 ± 0.1 | 82.1 ± 0.1 | 80.5 ± 0.1 | **82.6 ± 0.1** (`+0.5`) | 86.2 ± 0.6 |
| | Time (s) | 6.14 | 17.67 | 45.87 | 59.19 | 194.76 |
| **PTBXL-MI** (`1D-CNN`, 3 folds) | AUC (%) | 94.7 ± 0.1 | 95.8 ± 0.1 | 97.4 ± 0.1 | **97.8 ± 0.1** | 99.1 ± 0.1 |
| | Acc (%) | 88.7 ± 0.3 | 90.9 ± 0.2 | 92.7 ± 0.4 | **93.6 ± 0.3** (`+2.7`) | 96.1 ± 0.2 |
| | Time (s) | 8.81 | 27.62 | 65.89 | 124.51 | 282.95 |
| **CIFAR-2** (`2D-ViT`, 3 folds) | AUC (%) | 87.3 ± 0.0 | 90.5 ± 0.0 | 91.6 ± 0.0 | **92.3 ± 0.0** | — |
| | Acc (%) | 79.5 ± 0.1 | 83.1 ± 0.2 | 83.3 ± 0.2 | **84.1 ± 0.2** (`+0.9`) | — |
| | Time (s) | 6.72 | 10.81 | 17.64 | 53.09 | — |
| **CIFAR-10** (`2D-CNN`, 3 reps) | AUC (%) | 81.6 ± 0.1 | 85.2 ± 0.1 | 83.9 ± 0.1 | **88.7 ± 0.0** | 87.2 ± 0.1 |
| | Acc (%) | 40.6 ± 0.3 | 48.8 ± 0.3 | 43.0 ± 0.3 | **50.8 ± 0.3** (`+2.0`) | 49.2 ± 0.5 |
| | Time (s) | 51.94 | 157.37 | 258.45 | 782.18 | 285.02 |

<p align="center">
  <img src="paper/figures/fig2_main_benchmarks.png" width="95%" alt="Main Benchmark Comparison (Accuracy and AUC)" />
</p>

### 5.2 Generalisation to 7 Medical & Time-Series Datasets (`results/exp2_*.csv`)

Evaluating the **frozen FK-FP v2 protocol** (only train-only AFC runs per dataset) across two base medical tasks (`CXR` Chest X-Ray, `OCT` Retinal Optical Coherence Tomography) and five previously unseen biomedical benchmarks (`ECG5000`, `BloodMNIST`, `BreastMNIST`, `OrganAMNIST`, `PneumoniaMNIST`):

| Dataset | Modality / Classes | RF (AUC / Acc) | FP Base (AUC / Acc) | **FK-FP v2 (AUC / Acc)** | BP Ref. (AUC / Acc) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CXR** | Chest X-Ray (2 classes) | 86.0 / 70.2 | 90.6 / 75.7 | **94.2 / 80.6** (`+3.6` / `+4.9`) | 91.9 / 75.6 |
| **OCT** | Retinal OCT (4 classes) | 81.7 / 62.5 | 95.6 / 88.4 | **99.1 / 94.8** (`+3.5` / `+6.4`) | 100.0 / 98.8 |
| **ECG5000** | Ambulatory ECG (5 classes) | 94.4 / 93.2 | 96.0 / 94.6 | **97.6 / 96.6** (`+1.6` / `+2.0`) | 96.8 / 96.1 |
| **BloodMNIST** | Blood Microscopy (8 classes) | 88.7 / 58.2 | 97.1 / 81.2 | **98.2 / 83.3** (`+1.1` / `+2.1`) | 99.3 / 92.1 |
| **BreastMNIST** | Breast Ultrasound (2 classes, 546 imgs) | 81.4 / 80.4 | 73.4 / 74.7 | **85.0 / 83.7** (`+11.6` / `+9.0`) | 73.4 / 51.6 ± 24.7 |
| **OrganAMNIST** | Abdominal CT (11 classes) | 86.1 / 50.5 | 94.3 / 71.6 | **96.9 / 77.6** (`+2.6` / `+6.0`) | 97.8 / 82.4 |
| **PneumoniaMNIST** | Paediatric X-Ray (2 classes) | 92.0 / 83.4 | 88.9 / 81.3 | **93.8 / 85.2** (`+4.9` / `+3.9`) | 93.3 / 85.9 |

### 5.3 Few-Shot Learning, Component Ablation & Solver Scaling

<p align="center">
  <img src="paper/figures/fig3_fewshot.png" width="95%" alt="Few-Shot Generalisation Across CXR, OCT, CIFAR-2, and BreastMNIST" />
</p>

- **Few-Shot Regime (`N < m`):** Backpropagation collapses near random chance on CXR (`49.1–54.9` AUC), OCT (`51.4–56.9` AUC), and CIFAR-2 (`49.0–56.6` AUC). On **CIFAR-2**, FK-FP v2 (Linear Dual) outperforms Base FP by **`+16.2` AUC** at $N=25$ (`76.6` vs `60.4`), **`+10.7`** at $N=50$ (`82.9` vs `72.2`), and **`+7.9`** at $N=100$ (`87.0` vs `79.1`). On **OCT** at $N=5$, RBF Dual lifts AUC from `35.8` (Base FP collapse) to `54.8`.

<p align="center">
  <img src="paper/figures/fig4_ablation.png" width="95%" alt="Component Ablation, Lambda Sensitivity, and Projection Ensembling" />
</p>

- **Ablation & Sensitivity (`results/exp3*.csv`):**
  - On FMNIST MLP (`12k` training subsample), Base FP achieves `85.2%` Acc; full v2 reaches `86.7%` ($E=1$), `87.3%` ($E=3$), and `87.4%` ($E=5$).
  - On PTBXL-MI 1D-CNN (`4k` training subsample), removing GCV (`lam=10` fixed) drops accuracy from `91.3%` to `89.0%` (`-2.3` pts), while $E=3$ raises accuracy to `93.2%`.
  - Under Gaussian input noise ($\sigma = 1.0$), FK-FP v2 maintains `+2.05` percentage points higher accuracy than Base FP (`65.3%` vs `63.25%`).

<p align="center">
  <img src="paper/figures/fig5_complexity.png" width="90%" alt="Primal vs Dual Solver Scaling and Streaming RLS Verification" />
</p>

- **Complexity Crossover & Streaming RLS (`results/exp4d_primal_dual_scaling.csv`, [`results/exp4e_rls_verification.json`](results/exp4e_rls_verification.json)):**
  - At $m = 1024$, the Dual Kernel branch is up to **`43.8×` faster** than Primal Ridge at $N = 64$ (`0.43 ms` vs `18.94 ms`) and **`8.88×` faster** at $N = 256$, while Primal becomes **`9.04×` faster** at $N = 4096$ (`65.96 ms` vs `596.35 ms`). Linear primal–dual weight discrepancy stays $\le 1.38 \times 10^{-4}$ across all $N$.
  - Streaming RLS ($1200$ samples, $m = 256$) processes each sample in **`86 µs`** (`0.086 ms`) vs **`1.72 ms`** for a single full matrix re-inversion (**~20× speedup per update**), matching batch ridge within $\max \|W_{\text{RLS}} - W_{\text{batch}}\|_\infty = 9.30 \times 10^{-8}$.

<details>
<summary><b>Click to view MLP depth & bottleneck width sweeps (Fig. 6)</b></summary>

<p align="center">
  <img src="paper/figures/fig6_sweeps.png" width="85%" alt="MLP Depth and Bottleneck Width Sweeps" />
</p>

</details>

---

## 6. Worked Numerical Walkthrough

To inspect every matrix operation transparently, [`src/verify_worked_example.py`](src/verify_worked_example.py) runs a 4-patient hospital heart-disease screening problem ($N = 4$, $m_0 = 3$, hidden widths $(5, 4, 2)$) that forces the Adaptive Solver Switch through **both regimes inside one network**:
- **Layer 1** ($N = 4 \ge m_0 = 3$) $\rightarrow$ **Primal Ridge + GCV**
- **Layer 2** ($N = 4 < m_1 = 5$) $\rightarrow$ **Dual Kernel Ridge** (exact push-through equivalence)
- **Layer 3** ($N = 4 \ge m_2 = 4$) $\rightarrow$ **Primal Ridge + GCV**
- **Streaming RLS Check** $\rightarrow$ Sherman–Morrison sequential updates match exact batch ridge to $\max \|W_{\text{RLS}} - W_{\text{batch}}\|_\infty = 1.05 \times 10^{-15}$
- **Unseen Patient Inference** $\rightarrow$ Strictly label-free forward pass using cached $(\mu_l, \hat{\sigma}_l, W_l)$

---

## 7. Repository Structure

```text
Fast-Kernel-Forward-Projection/
├── README.md                          # Project overview, block diagrams, math & benchmark guide
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Excludes data caches, LaTeX build artifacts, and PDFs/Word docs
├── .github/workflows/ci.yml           # Automated pytest, worked example & table/figure checks
├── assets/
│   ├── fast_kernel_fp_v2_architecture.svg  # Full FK-FP v2 layer & network block diagram
│   └── fast_kernel_fp_v1_diagram.webp      # Preceding FK-FP v1 topology diagram
├── src/
│   ├── __init__.py                    # Package exports
│   ├── fkfp_core.py                   # AFC, Q/U synthesis, GCV/LOOCV/Nyström solvers, RLS, readout
│   ├── fkfp_models.py                 # MLP, 1D-CNN, 2D-CNN, and ViT FP/FK-FP/RF trainers
│   ├── fkfp_bp.py                     # Backpropagation reference baselines (Adam + early stopping)
│   ├── fkfp_data.py                   # Dataset loader (Mendeley fp_datasets, MedMNIST, UCR ECG5000)
│   └── verify_worked_example.py       # 4-patient worked numerical walkthrough + RLS verification
├── experiments/
│   ├── exp1_runner.py                 # Base-paper 5-benchmark suite + train-only AFC selection
│   ├── exp2_runner.py                 # CXR/OCT, few-shot regimes & 5 unseen biomedical datasets
│   ├── exp3_runner.py                 # Component ablation, depth/width, lambda/rho/E/noise sweeps
│   ├── exp4_runner.py                 # Primal-dual scaling crossover & streaming RLS benchmark
│   ├── prepare_new_data.py            # MedMNIST & ECG5000 downloader/formatter
│   ├── convert_medmnist.py            # MedMNIST NPZ to fp_data converter
│   └── run_queue.sh                   # Full sequential reproduction queue
├── results/                           # All 28 empirical CSV & JSON benchmark outputs
├── paper/
│   ├── README.md                      # Manuscript build guide
│   ├── paper.tex                      # Main two-column manuscript (Nature Communications layout)
│   ├── paper_preamble.tex             # Macros, colours, page-1 masthead & styling
│   ├── paper_results.tex              # Architecture TikZ Fig. 1 & empirical Results text
│   ├── paper_methods.tex              # Discussion, Methods, Data/Code availability & References
│   ├── si.tex                         # Supplementary Information (derivations, proofs, algorithms)
│   ├── make_tables.py                 # Programmatic LaTeX table generator from results/*.csv
│   ├── make_figures.py                # Programmatic figure generator from results/*.csv
│   ├── figures/                       # Generated PNG figures (Fig. 2 – Fig. 6)
│   ├── tables/                        # Auto-generated LaTeX tables & numbers.tex macros
│   └── references/
│       ├── dual_kernel_and_whitened_forward_projection_fast_kernel_fp.tex
│       └── v1_benchmarks_report.tex
└── tests/
    └── test_fkfp_core.py              # Unit tests for push-through, RLS, readout, AFC & model families
```

---

## 8. Quickstart, Testing & Reproduction

### Installation
```bash
git clone https://github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection.git
cd Fast-Kernel-Forward-Projection
pip install -r requirements.txt
```

### Run Unit Tests & Numerical Walkthrough (No External Datasets Required)
```bash
# 1. Verify push-through equivalence, RLS, exact readout, AFC & all 4 model backbones
python -m pytest -v

# 2. Run the 4-patient worked numerical walkthrough
python src/verify_worked_example.py

# 3. Regenerate paper tables and PNG figures directly from results/
python paper/make_tables.py
python paper/make_figures.py
```

### Full Dataset Reproduction (Optional)
1. Download the base-paper pre-processed archive (`fp_datasets`, Mendeley accession `fb7xddyxs4`) into `./data/` (or set `FKFP_DATA_DIR=/path/to/fp_data`).
2. Download and convert MedMNIST v2 and UCR ECG5000:
   ```bash
   python experiments/prepare_new_data.py
   python experiments/convert_medmnist.py
   ```
3. Execute experiments (`exp1`–`exp4`):
   ```bash
   python experiments/exp1_runner.py fmnist
   python experiments/exp1_runner.py promoters
   python experiments/exp1_runner.py ptbxl
   python experiments/exp1_runner.py cifar2
   python experiments/exp1_runner.py cifar10
   python experiments/exp2_runner.py cxr       # also: oct, fs_cxr, fs_oct, fs_cifar2, pneumonia, breast, blood, organa, ecg5000
   python experiments/exp3_runner.py comp_mlp  # also: comp_conv, sweeps, sens
   python experiments/exp4_runner.py
   ```

---

## 9. Team & Citations

Developed by **Team 8 (Semester 6), Amrita Vishwa Vidyapeetham, Coimbatore, India** under the **Runtime Slayers** collective:
- **Boddu Saran** · **Varshita K** · **Sevita** · **P. Likith**

### References
```bibtex
@article{oshea2026fp,
  author  = {O'Shea, R. and Rajendran, B.},
  title   = {Closed-form feedback-free learning with forward projection},
  journal = {Nature Communications},
  volume  = {17},
  pages   = {2414},
  year    = {2026},
  doi     = {10.1038/s41467-026-69161-1}
}

@techreport{saran2026fkfpv2,
  author      = {Saran, Boddu and K, Varshita and Sevita and Likith, P.},
  title       = {Fast-Kernel Forward Projection v2: Higher-Accuracy, Generalised Closed-Form Learning Without Backpropagation},
  institution = {Team 8, Semester 6, Amrita Vishwa Vidyapeetham},
  year        = {2026}
}
```
