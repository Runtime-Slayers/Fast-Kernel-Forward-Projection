<div align="center">

# Fast-Kernel Forward Projection (FK-FP v2)

<p><strong>Higher-Accuracy, Generalised Closed-Form Deep Learning Without Backpropagation</strong></p>

[![Organization](https://img.shields.io/badge/Runtime%20Slayers-Team%208%20%C2%B7%20Amrita%20AI-0f172a?style=for-the-badge&logo=github)](https://github.com/Runtime-Slayers)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-2563eb?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](pyproject.toml)
[![CI](https://img.shields.io/badge/Tests-Pytest%20Verified-0d9488?style=for-the-badge&logo=pytest&logoColor=white)](.github/workflows/ci.yml)
[![Base Paper](https://img.shields.io/badge/Grounded%20In-Nature%20Communications%202026-7c3aed?style=for-the-badge)](https://doi.org/10.1038/s41467-026-69161-1)

*Bhavanam Rajendra, Boddu Saran, Varshita K, Muthuraman ramanathan,  Sevita, and P. Likith — Team 8, Semester 6, Amrita Vishwa Vidyapeetham (Coimbatore, India)*

</div>

---

## Executive Summary

**Forward Projection (FP)** (O'Shea & Rajendran, *Nature Communications* 17:2414, 2026) trains deep neural networks **without backpropagation, weight-transport symmetry, or iterative epochs** by solving each layer $l \in \{1, \dots, L\}$ in closed form onto randomly synthesized local target potentials in a single forward pass.

However, deploying Base FP across wide, deep, amplitude-sensitive, few-shot, or streaming workloads exposes four structural bottlenecks:
1. **ReLU activation collinearity & rank collapse** producing ill-conditioned Gram matrices $A_{l-1}^\top A_{l-1}$ downstream of non-negative activations.
2. **Non-invertible targets** ($`\mathrm{sign}(\cdot)`$) preventing exact analytical layer-wise label decoding.
3. **Unfavorable primal matrix inversion** ($`\mathcal{O}(m_{l-1}^3)`$) when incoming feature width $`m_{l-1}`$ exceeds training sample count $`N`$ ($`N < m_{l-1}`$), alongside strictly linear feature maps.
4. **Static batch rigidity** requiring full matrix re-inversion whenever new observations arrive.

This repository delivers the **complete two-stage architecture (`FK-FP v1` to `FK-FP v2`)**, packaged as an installable Python library (`fkfp`) with reproducible experiment runners, zero-setup laptop demos, automated unit tests, and empirical outputs across **12 benchmark datasets**.

> **Key Empirical Summary:** **Fast-Kernel FP v2** outperforms Base FP in both test accuracy and Area Under the ROC Curve (AUC) across **all 5 base-paper benchmarks** and **all 7 generalisation benchmarks** while remaining **100% single-pass and backpropagation-free**. Against iterative Adam Backpropagation (BP), BP leads on 7 of the 12 full-data tasks, while **FK-FP v2 outperforms BP** on **CIFAR-10** (50.8% vs 49.2%), **Chest X-Ray (CXR)** (80.6% vs 75.6%), **ECG5000** (96.6% vs 96.1%), and **BreastMNIST** (83.7% vs 51.6%), and remains stable in few-shot regimes where BP collapses near chance.

---

## Quickstart (Runs in ~3 Seconds on Any Laptop)

No external dataset downloads or GPU required:

```bash
git clone https://github.com/Runtime-Slayers/Fast-Kernel-Forward-Projection.git
cd Fast-Kernel-Forward-Projection
pip install -e ".[dev]"        # or: pip install -r requirements.txt

python -m pytest -v            # Run all unit & mathematical invariant tests
python examples/quickstart_demo.py   # End-to-end benchmark on Digits + Breast Cancer + RLS
python examples/worked_example.py    # 4-patient hospital walkthrough (Primal -> Dual -> Primal + RLS)
```

---

## Table of Contents

- [1. Evolution of Our Work: Base FP → FK-FP v1 → FK-FP v2](#1-evolution-of-our-work-base-fp--fk-fp-v1--fk-fp-v2)
- [2. System Architecture & Block Diagrams](#2-system-architecture--block-diagrams)
- [3. Detailed Block-by-Block Technical Explanation](#3-detailed-block-by-block-technical-explanation)
- [4. Architectural Comparison Matrix](#4-architectural-comparison-matrix)
- [5. Dataset Splits, Experimental Protocol & Benchmark Results](#5-dataset-splits-experimental-protocol--benchmark-results)
- [6. Worked Numerical Walkthrough](#6-worked-numerical-walkthrough)
- [7. Repository Structure](#7-repository-structure)
- [8. Full Reproduction & Dataset Preparation](#8-full-reproduction--dataset-preparation)
- [9. Team & Citations](#9-team--citations)

---

## 1. Evolution of Our Work: Base FP → FK-FP v1 → FK-FP v2

| Stage | What We Built | Key Discovery & Empirical Lesson |
| :--- | :--- | :--- |
| **Base FP** *(O'Shea & Rajendran, 2026)* | Single-pass layer-wise ridge regression onto $\mathrm{sign}(A_{l-1}Q_l) + \mathrm{sign}(Y U_l)$ using fixed random input/label projections $(Q_l, U_l)$ and one-hot labels $Y$. | Eliminates backpropagation, but suffers from ReLU rank collapse, non-invertible $\mathrm{sign}(\cdot)$ targets, $\mathcal{O}(m_{l-1}^3)$ inversion in few-shot ($N < m_{l-1}$), and static batching. |
| **Fast-Kernel FP v1** | Introduced Zero-Phase Component Analysis (**ZCA**) / **LayerNorm (LN)** pre-conditioning, bijective $\tanh$ targets, variance-calibrated $(Q_l, U_l)$, the **Adaptive Primal/Dual Solver Switch** ($N < m_{l-1}$ vs $N \ge m_{l-1}$), Reproducing Kernel Hilbert Space (**RKHS**) kernels, **Streaming Recursive Least Squares (RLS)** (Sherman–Morrison / Woodbury), and **Exact Invertible Readout** ($\mathrm{artanh}$). | Addressed the four structural bottlenecks and improved FMNIST & CIFAR-2, **but regressed on Promoters (-1.6 pts) and CIFAR-10 (-5.8 pts)** because global row-wise LayerNorm erased amplitude-coded features and fixed ridge penalty $\lambda_l$ mis-scaled across layers. |
| **Fast-Kernel FP v2** *(Final Architecture)* | Added **(1) Adaptive Feature Conditioning (AFC)** with shrinkage **Feature Standardisation (FS)** selected from training data only, **(2) QR-orthogonalised variance-calibrated targets** with label gain $\rho$, **(3) Closed-form auto-regularisation via Generalized Cross-Validation (GCV) & Leave-One-Out Cross-Validation (LOOCV) + Nyström RBF**, **(4) Multi-scale pooled CNN head**, and **(5) Projection Ensembling** ($E = 3$). | **Repaired every v1 regression and achieved the best closed-form accuracy on 12/12 benchmarks** — auto-tuning $\lambda_l$ without hand-tuned penalties, with zero test leakage and single-pass training. |

### Key Notation & Acronyms

- **Methods:** **RF** = Random Features (fixed normalized random projections + ridge head); **FP (Base)** = Base Forward Projection; **FK-FP v1 / v2** = Fast-Kernel Forward Projection v1 / v2; **BP (Ref.)** = Iterative Adam Backpropagation reference.
- **Dimensions:** $N$ = training samples; $n$ = token rows entering a layer ($n = N$ for MLPs; total spatial/temporal patches across $N$ samples for CNNs); $m \equiv m_{l-1}$ = incoming feature width at layer $l$; $m_l$ = width of layer $l$; $m_L$ = number of output classes.

---

## 2. System Architecture & Block Diagrams

### 2.1 Fast-Kernel FP v2 Layer & Network Block Diagram

<p align="center">
  <img src="assets/fast_kernel_fp_v2_architecture.svg" width="100%" alt="Fast-Kernel Forward Projection v2 Complete Architecture Block Diagram" />
</p>

### 2.2 Multi-Layer Cascade & Phase Separation (`l = 1 → ⋯ → L`)

Because each layer solves a local convex closed-form problem, **training** and **inference** are cleanly decoupled, and different layers inside the same network can dynamically select opposite solver branches depending on $N$ relative to $m_{l-1}$:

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
        Dots --> Ens["Sum Logits Over E=3 Seeds<br/>Ẑ_L = ∑ Z_L^(e)"]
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

### 2.3 Preceding Fast-Kernel FP v1 Block Diagram

<details>
<summary><b>Click to view the original Fast-Kernel FP v1 architectural diagram (before AFC, GCV/LOOCV, Multi-Scale Head & Ensembling)</b></summary>

<p align="center">
  <img src="assets/fast_kernel_fp_v1_diagram.webp" width="90%" alt="Fast-Kernel FP v1 Architecture Block Diagram" />
</p>

</details>

---

## 3. Detailed Block-by-Block Technical Explanation

### Block 1 — Adaptive Feature Conditioning (AFC)
Downstream of $\mathrm{ReLU}(Z_{l-1})$, activations are sparse, non-negative, and strongly collinear. FK-FP v2 supports four conditioning modes in `Conditioner` (`src/fkfp/core.py`) and selects the active mode per dataset (`"ln"`, `"fs"`, or `"raw"`) **strictly on an 80%/20% training-only split** (`afc_select` in `experiments/exp1_benchmarks.py`), while retaining `"zca"` for standalone whitening evaluations:

- **Shrinkage Feature Standardisation (`fs`)** — Preserves cross-feature amplitude ordering (essential for ECG waveforms and DNA $k$-mers that row-wise LayerNorm erases) while driving column means $\mu_{l-1}$ to zero and bounding nullspace singular values (shrinkage $s = 0.1$, jitter $\epsilon = 10^{-2}$):

$$\hat{\sigma}_j^2 = (1 - s)\,\sigma_j^2 + s\,\overline{\sigma^2} + \epsilon, \qquad \hat{A}_{l-1} = (A_{l-1} - \mathbf{1}\mu_{l-1})\,\mathrm{diag}(\hat{\sigma}^{-1})$$

- **Row-Wise LayerNorm (`ln`)** — Per-sample zero-mean, unit-variance scaling at $\mathcal{O}(nm)$ cost; optimal for wide dense layers and visual patches.
- **Spectral-Shrinkage Fractional ZCA (`zca`)** — Zero-Phase Component Analysis whitening via $`\Sigma_{l-1}^{-1/2}`$ (eigenvalue floor $`0.5\,\overline{\lambda}_{\text{cov}}`$, fractional power $`0.25`$ on centered activations $`\bar{A}_{l-1} = A_{l-1} - \mathbf{1}\mu_{l-1}`$), minimizing distortion $`\|\hat{A}_{l-1} - \bar{A}_{l-1}\|_F^2`$.
- **Raw + Intercept (`raw`)** — Appends a unit bias column without rescaling, preserving absolute signal magnitude when required (e.g., nucleotide sequences).

---

### Block 2 — Orthogonal Variance-Calibrated Target Synthesis
Before training layer $l$, fixed random projection matrices $Q_l \in \mathbb{R}^{m_{l-1} \times m_l}$ and $U_l \in \mathbb{R}^{m_L \times m_l}$ are drawn with variance matched to layer dimensions and **QR-orthonormalised** (`make_Q`, `make_U`), where $U_l^+$ denotes the Moore–Penrose pseudoinverse:

$$(Q_l)_{ab} \sim \mathcal{N}\!\left(0, \frac{1}{m_{l-1}}\right) \xrightarrow{\text{column QR}} \text{orthonormal columns}, \qquad (U_l)_{cb} \sim \mathcal{N}\!\left(0, \frac{1}{m_L}\right) \xrightarrow{\text{row QR}} U_l U_l^+ = I_{m_L}$$

Passing both projections through the $C^\infty$ diffeomorphism $g(\cdot) = \tanh(\cdot)$ produces bounded, zero-centred, bijective target potentials:

$$\tilde{Z}_l = \tanh(\hat{A}_{l-1} Q_l) + \rho\,\tanh(Y U_l) \in (-1-\rho,\, 1+\rho)^{n \times m_l}$$

where label gain $\rho$ can be fixed or matched automatically in closed form to $\mathrm{std}(\tanh(\hat{A}_{l-1}Q_l)) / \mathrm{std}(\tanh(Y U_l))$.

---

### Block 3 — Adaptive Solver Switch & Closed-Form Auto-Regularisation
At each layer (and the output head), `solve_adaptive` inspects the sample-to-feature ratio $`N`$ vs. $`m \equiv m_{l-1}`$ and computes layer pre-activations $`Z_l = \hat{A}_{l-1} W_l`$ (or $`K_{l,\text{test}}\alpha_l`$ for nonlinear kernels):

#### 1. Dual Kernel Ridge Branch ($N < m$ — Sample-Scarce / Wide Layers)
Solves an $N \times N$ kernel system instead of an $m \times m$ matrix, with computational speedup scaling as $(m/N)^2$:

$$\alpha_l = (K_l + \lambda_l I_N)^{-1} \tilde{Z}_l, \qquad W_l^{\text{dual, lin}} = \hat{A}_{l-1}^\top \alpha_l$$

- **Exact Primal–Dual Equivalence (Push-Through Identity):** For a linear kernel $`K_l = \hat{A}_{l-1}\hat{A}_{l-1}^\top`$, $`\hat{A}_{l-1}^\top (\hat{A}_{l-1}\hat{A}_{l-1}^\top + \lambda_l I_N)^{-1} \tilde{Z}_l = (\hat{A}_{l-1}^\top \hat{A}_{l-1} + \lambda_l I_m)^{-1} \hat{A}_{l-1}^\top \tilde{Z}_l`$ identically.
- **RKHS Nonlinear Generalisation:** Supports Radial Basis Function (**RBF**) kernels $`\kappa(\mathbf{u}, \mathbf{v}) = \exp(-\gamma\|\mathbf{u}-\mathbf{v}\|_2^2)`$ with median-distance bandwidth $`\gamma`$, plus a **Nyström RBF head** ($`M_{\max}=1500`$ centres) when $`N \ge m`$.
- **Exact LOOCV Auto-Regularisation:** Computes leave-one-out error across the candidate grid $`\Lambda_{\text{dual}}`$ directly from the single eigendecomposition $`K_l = V\,\mathrm{diag}(\nu)\,V^\top`$ and hat-matrix diagonal $`H_{ii}(\lambda)`$.

#### 2. Primal Ridge & Streaming RLS Branch ($N \ge m$ — Data-Rich / Streaming)
- **GCV Auto-Regularisation:** Diagonalises the Gram matrix ($`G_l = \hat{A}_{l-1}^\top \hat{A}_{l-1}`$ in `primal_ridge_gcv`, or token-normalised $`\frac{1}{n}\hat{A}_{l-1}^\top \hat{A}_{l-1}`$ in convolutional layers) once and selects $`\lambda_l^{\text{GCV}} = \arg\min_{\lambda} \frac{\mathrm{RSS}(\lambda)}{(1 - \mathrm{df}(\lambda)/n)^2}`$, where $`\mathrm{RSS}(\lambda)`$ is the fitted residual sum of squares and $`\mathrm{df}(\lambda) = \mathrm{tr}(G_l(G_l+\lambda I)^{-1})`$ is the effective degrees of freedom.
- **Streaming Online RLS (`StreamingRLS`):** Maintains the unnormalised regularised precision matrix $`P_l = (\hat{A}_{l-1}^\top \hat{A}_{l-1} + \lambda_l I)^{-1}`$ and updates weights incrementally per arriving sample $`(\hat{\mathbf{a}}, \tilde{\mathbf{z}})`$ via the **Sherman–Morrison** rank-1 update in $`\mathcal{O}(m^2 + m\,m_l)`$ time:

$$\mathbf{k}_l = \frac{P_l \hat{\mathbf{a}}}{1 + \hat{\mathbf{a}}^\top P_l \hat{\mathbf{a}}}, \qquad P_l^{\text{new}} = P_l - \mathbf{k}_l \hat{\mathbf{a}}^\top P_l, \qquad W_l^{\text{new}} = W_l + \mathbf{k}_l\big(\tilde{\mathbf{z}}^\top - \hat{\mathbf{a}}^\top W_l\big)$$

---

### Block 4 — Multi-Scale Pooled Head (Convolutional Architectures)
After every odd-indexed convolutional layer in 1D/2D-CNNs (`train_conv1d_fp`, `train_conv2d_fp`), activations are aggregated into LayerNorm-ed $[\text{mean};\, \max]$ descriptors (plus four spatial quadrant means at the final 2D-CNN layer) and concatenated across blocks before solving the adaptive output head against $\pm 1$ targets. This preserves extremal spatial/temporal activations discarded by global average pooling alone.

---

### Block 5 — Projection Ensembling ($E$ Seeds)
All random projections $\{Q_l^{(e)}, U_l^{(e)}\}$ are drawn independently across $E = 3$ seeds, trained in closed form, and their final logits aggregated across seeds:

$$\hat{Z}_L = \sum_{e=1}^E Z_L^{(e)}, \qquad \hat{P} = \mathrm{softmax}(\hat{Z}_L)$$

Because each member is an unbiased closed-form model, ensembling reduces Monte-Carlo target variance while remaining completely feedback-free.

---

### Block 6 — Exact Invertible Local Readout
Because $g = \tanh$ is strictly invertible on $(-1, 1)$ with $g^{-1} = \mathrm{artanh}$, any intermediate layer $l$ can decode local class predictions directly from $Z_l = \hat{A}_{l-1}W_l$ via `exact_readout` (with safety clamp $\delta = 10^{-3}$):

$$\hat{Y}_l = \mathrm{artanh}\!\Big(\mathrm{clip}\big(Z_l - \tanh(\hat{A}_{l-1} Q_l),\, -1+\delta,\, 1-\delta\big)\Big)\, U_l^+$$

When the local regression fit is exact ($`Z_l = \tilde{Z}_l`$ with $`\rho = 1`$), $`\hat{Y}_l = Y`$ identically (zero-distortion local recovery), enabling layer-by-layer interpretability audits and optional Residual Error-Guided Targets (**RGT**, where deeper layers regress onto $`Y_{\text{res}}^{(l)} = \mathrm{clip}(Y - \gamma\,\mathrm{softmax}(\hat{Y}_{l-1}),\, 0,\, 1)`$).

---

## 4. Architectural Comparison Matrix

| Component | Base FP *(O'Shea & Rajendran, 2026)* | Fast-Kernel FP v1 | Fast-Kernel FP v2 *(This Repo)* |
| :--- | :--- | :--- | :--- |
| **Input Conditioning** | Raw $A_{l-1}$ + intercept | Global ZCA or row-wise LayerNorm | **AFC**: Train-only 80/20 selection over `LN`, shrinkage `FS`, `raw+1` (`ZCA` standalone) |
| **Target Nonlinearity** | Discontinuous $\mathrm{sign}(\cdot)$ | Smooth bijective $\tanh(\cdot)$ | Smooth bijective $\tanh(\cdot)$ + **label gain** $\rho$ |
| **Random Projections** | Unscaled $\mathcal{N}(0, 1)$ | Variance-calibrated $1/m$ | Variance-calibrated + **QR-orthogonalised** $(Q_l, U_l)$ |
| **Solver Branching** | Monolithic primal $\mathcal{O}(m^3)$ | Adaptive Switch ($N < m$ dual vs $N \ge m$ primal) | Adaptive Switch + **Nyström RBF head** ($M_{\max} = 1500$) |
| **Regularisation** ($\lambda_l$) | Fixed hand-tuned $\lambda$ | Fixed hand-tuned $\lambda$ | **Auto-tuned** $\lambda_l$: closed-form **GCV** (primal) & **LOOCV** (dual) |
| **CNN Feature Head** | Final-layer Global Avg Pool | Final-layer Global Avg Pool | **Multi-scale `[mean; max]` + 4-quadrant pooling** |
| **Variance Reduction** | Single seed ($E = 1$) | Single seed ($E = 1$) | **Projection Ensembling** ($E = 3$ independent seeds) |
| **Online Adaptation & Audit** | Static batch; surrogate readout | Sherman–Morrison RLS + exact $\mathrm{artanh}$ readout | Sherman–Morrison RLS + exact $\mathrm{artanh}$ readout |

---

## 5. Dataset Splits, Experimental Protocol & Benchmark Results

> **Protocol Note:** Every dataset uses a 5-fold `X_trainval` (80% train / 20% held-out per fold) and a separate fixed `X_test`. Closed-form FP methods do not use epochs or early stopping, so the held-out 20% fold is only used as a validation split by **BP (ref.)**; **AFC** selects conditioning (`ln` / `fs` / `raw`) on an internal 80%/20% split inside the training fold, and $\lambda_l$ is auto-tuned purely on training data via closed-form **GCV** ($N \ge m$) or **LOOCV** ($N < m$). All metrics below are taken directly from [`results/`](results/) and figures in [`assets/`](assets/) regenerate via `python experiments/generate_figures.py`.

### 5.1 Dataset Splits Summary

| Experiment | Dataset | Model | Train % | Val % *(BP only)* | Test % | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 1 (Base)** | **FMNIST** | MLP ($3\times1000$) | **68.6%** *(48k)* | **17.1%** *(12k)* | **14.3%** *(10k)* | 60k `trainval` / 10k `test`; 5 folds |
| **Exp 1 (Base)** | **Promoters** | 1D-CNN (4 blocks, $h=32$) | **80% of `trainval`** | **20% of `trainval`** | **100% of `X_test`** | Mendeley `fb7xddyxs4`; 3 folds |
| **Exp 1 (Base)** | **PTBXL-MI** | 1D-CNN (4 blocks, $h=32$) | **80% of `trainval`** | **20% of `trainval`** | **100% of `X_test`** | Mendeley `fb7xddyxs4`; 3 folds |
| **Exp 1 (Base)** | **CIFAR-2** | 2D-ViT ($4\times4$ patches) | **66.7%** *(8k)* | **16.7%** *(2k, unused)* | **16.7%** *(2k)* | Classes 0–1 of CIFAR-10 (10k / 2k); 3 folds |
| **Exp 1 (Base)** | **CIFAR-10** | 2D-CNN (4 blocks, $h=64$) | **50.0%** *(10k)* | *(0% FP / 0.5% BP)* | **50.0%** *(10k)* | 1,000/class subsampled train (3 reps) + 10k test |
| **Exp 2A (Med)** | **CXR** & **OCT** | 2D-CNN (4 blocks, $h=16$) | **80% of `trainval`** | **20% of `trainval`** | **100% of `X_test`** | Downsampled $128\times128 \to 64\times64$; 2 folds |
| **Exp 2C (Unseen)** | **ECG5000** | 1D-CNN (4 blocks, $h=32$) | **~8.0%** *(~400)* | **~2.0%** *(~100)* | **90.0%** *(4,500)* | Standard UCR 500 / 4,500 split; 2 folds |
| **Exp 2C (Unseen)** | **BloodMNIST** | 2D-CNN (4 blocks, $h=16$) | **~64.8%** *(5,120)* | **~16.2%** *(1,280)* | **~19.0%** *(1,500)* | Capped 800/class `trainval`, 1,500 test; 2 folds |
| **Exp 2C (Unseen)** | **OrganAMNIST** | 2D-CNN (4 blocks, $h=16$) | **55.0%** *(2,640)* | **13.75%** *(660)* | **31.25%** *(1,500)* | Capped 300/class `trainval`, 1,500 test; 2 folds |
| **Exp 2C (Unseen)** | **PneumoniaMNIST** & **BreastMNIST** | 2D-CNN (4 blocks, $h=16$) | **80% of `trainval`** | **20% of `trainval`** | **100% of `X_test`** | Full MedMNIST `train+val` combined vs. `test`; 2 folds |
| **Exp 2B (Few-Shot)** | **CXR, OCT, CIFAR-2, Breast/Pneumonia** | 2D-CNN / 2D-ViT | **100%** of $N$-shot (FP) / **80%** (BP) | **20%** of $N$-shot *(BP)*; ≤25% for AFC | **100% of `X_test`** | Evaluates dual-kernel branch ($N < m$) across 3–5 reps |
| **Exp 3 (Ablation)** | **FMNIST** (12k) & **PTBXL-MI** (4k) | MLP / 1D-CNN | Subsampled train | AFC internal split | **100% of `X_test`** | Component ablation, depth/width, $\lambda$, $\rho$, $E$, input noise |
| **Exp 4 & Demo** | **Gaussian / Hospital Screening** | Linear / MLP | Synthetic / 4 patients | — | Batch vs. RLS / 1 patient | Solver scaling ($N \in [16,4096], m=1024$), RLS & $\mathrm{artanh}$ audit |

### 5.2 Base-Paper Five-Task Suite (`results/exp1_*.csv`)

| Dataset & Backbone | Metric | RF | FP (Base) | FK-FP v1 (LN) | **FK-FP v2 (Ours)** | BP (Ref.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FMNIST** (`MLP 3×1000`, 5 folds) | AUC (%) | 98.0 ± 0.0 | 98.3 ± 0.0 | 98.4 ± 0.0 | **98.5 ± 0.0** | 99.0 ± 0.0 |
| | Acc (%) | 83.8 ± 0.0 | 86.3 ± 0.1 | 86.3 ± 0.1 | **86.8 ± 0.0** | 88.8 ± 0.3 |
| | Time (s) | 2.18 | 6.05 | 8.51 | 25.05 | 197.87 |
| **Promoters** (`1D-CNN`, 3 folds) | AUC (%) | 78.7 ± 0.1 | 89.3 ± 0.0 | 87.5 ± 0.0 | **90.2 ± 0.0** | 93.3 ± 0.2 |
| | Acc (%) | 71.6 ± 0.1 | 82.1 ± 0.1 | 80.5 ± 0.1 | **82.6 ± 0.1** | 86.2 ± 0.6 |
| | Time (s) | 6.14 | 17.67 | 45.87 | 59.19 | 194.76 |
| **PTBXL-MI** (`1D-CNN`, 3 folds) | AUC (%) | 94.7 ± 0.1 | 95.8 ± 0.1 | 97.4 ± 0.1 | **97.8 ± 0.1** | 99.1 ± 0.1 |
| | Acc (%) | 88.7 ± 0.3 | 90.9 ± 0.2 | 92.7 ± 0.4 | **93.6 ± 0.3** | 96.1 ± 0.2 |
| | Time (s) | 8.81 | 27.62 | 65.89 | 124.51 | 282.95 |
| **CIFAR-2** (`2D-ViT`, 3 folds) | AUC (%) | 87.3 ± 0.0 | 90.5 ± 0.0 | 91.6 ± 0.0 | **92.3 ± 0.0** | — |
| | Acc (%) | 79.5 ± 0.1 | 83.1 ± 0.2 | 83.3 ± 0.2 | **84.1 ± 0.2** | — |
| | Time (s) | 6.72 | 10.81 | 17.64 | 53.09 | — |
| **CIFAR-10** (`2D-CNN`, 3 reps) | AUC (%) | 81.6 ± 0.1 | 85.2 ± 0.1 | 83.9 ± 0.1 | **88.7 ± 0.0** | 87.2 ± 0.1 |
| | Acc (%) | 40.6 ± 0.3 | 48.8 ± 0.3 | 43.0 ± 0.3 | **50.8 ± 0.3** | 49.2 ± 0.5 |
| | Time (s) | 51.94 | 157.37 | 258.45 | 782.18 | 285.02 |

> **Notes:** Unrounded accuracy gains of FK-FP v2 over Base FP: FMNIST +0.48%, Promoters +0.46%, PTBXL-MI +2.66%, CIFAR-2 +0.92%, and CIFAR-10 +1.99%. On CIFAR-10, FK-FP v2 runs `E = 3` independent 2D-CNN ensemble passes (~260 s per pass); single-seed `E = 1` runs in roughly the same CPU budget as BP (285 s). BP was not evaluated on CIFAR-2 in `exp1_cifar2.csv`.

<p align="center">
  <img src="assets/fig2_main_benchmarks.png" width="95%" alt="Main Benchmark Comparison (Accuracy and AUC)" />
</p>

### 5.3 Generalisation to 7 Medical & Time-Series Datasets (`results/exp2_*.csv`)

Evaluating the **frozen FK-FP v2 protocol** (only train-only AFC runs per dataset) across two base medical tasks (`CXR` Chest X-Ray, `OCT` Retinal Optical Coherence Tomography) and five previously unseen biomedical benchmarks (`ECG5000`, `BloodMNIST`, `BreastMNIST`, `OrganAMNIST`, `PneumoniaMNIST`):

| Dataset | Modality / Classes | RF (AUC / Acc) | FP Base (AUC / Acc) | **FK-FP v2 (AUC / Acc)** | BP Ref. (AUC / Acc) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CXR** | Chest X-Ray (2 classes) | 86.0 / 70.2 | 90.6 / 75.7 | **94.2 / 80.6** | 91.9 / 75.6 |
| **OCT** | Retinal OCT (4 classes) | 81.7 / 62.5 | 95.6 / 88.4 | **99.1 / 94.8** | 100.0 / 98.8 |
| **ECG5000** | Ambulatory ECG (5 classes) | 94.4 / 93.2 | 96.0 / 94.6 | **97.6 / 96.6** | 96.8 / 96.1 |
| **BloodMNIST** | Blood Microscopy (8 classes) | 88.7 / 58.2 | 97.1 / 81.2 | **98.2 / 83.3** | 99.3 / 92.1 |
| **BreastMNIST** | Breast Ultrasound (2 classes) | 81.4 / 80.4 | 73.4 / 74.7 | **85.0 / 83.7** | 73.4 / 51.6 ± 24.7 |
| **OrganAMNIST** | Abdominal CT (11 classes) | 86.1 / 50.5 | 94.3 / 71.6 | **96.9 / 77.6** | 97.8 / 82.4 |
| **PneumoniaMNIST** | Paediatric X-Ray (2 classes) | 92.0 / 83.4 | 88.9 / 81.3 | **93.8 / 85.2** | 93.3 / 85.9 |

### 5.4 Few-Shot Learning, Component Ablation & Solver Scaling

<p align="center">
  <img src="assets/fig3_fewshot.png" width="95%" alt="Few-Shot Generalisation Across CXR, OCT, CIFAR-2, and BreastMNIST" />
</p>

- **Few-Shot Regime** ($N < m$): Backpropagation collapses near random chance on CXR (49.1–54.9 AUC), OCT (51.4–56.9 AUC), and CIFAR-2 (49.0–56.6 AUC). On **CIFAR-2**, FK-FP v2 (Linear Dual) outperforms Base FP by **+16.2 AUC** at $N = 25$ (76.6 vs 60.4), **+10.7** at $N = 50$ (82.9 vs 72.2), and **+7.9** at $N = 100$ (87.0 vs 79.1). On **OCT** at $N = 5$, RBF Dual lifts AUC from 35.8 (Base FP collapse) to 54.8.

<p align="center">
  <img src="assets/fig4_ablation.png" width="95%" alt="Component Ablation, Lambda Sensitivity, and Projection Ensembling" />
</p>

- **Ablation & Sensitivity (`results/exp3*.csv`):**
  - On FMNIST MLP (`12k` training subsample), Base FP achieves 85.2% Acc; full v2 reaches 86.7% ($E = 1$), 87.3% ($E = 3$), and 87.4% ($E = 5$).
  - On PTBXL-MI 1D-CNN (`4k` training subsample), removing GCV (`lam=10` fixed) drops accuracy from 91.3% to 89.0% (-2.3 pts), while $E = 3$ raises accuracy to 93.2%.
  - Under Gaussian input noise ($\sigma = 1.0$), FK-FP v2 maintains +2.05 percentage points higher accuracy than Base FP (65.3% vs 63.25%).

<p align="center">
  <img src="assets/fig5_complexity.png" width="90%" alt="Primal vs Dual Solver Scaling and Streaming RLS Verification" />
</p>

- **Complexity Crossover & Streaming RLS ([`results/exp4d_primal_dual_scaling.csv`](results/exp4d_primal_dual_scaling.csv), [`results/exp4e_rls_verification.json`](results/exp4e_rls_verification.json)):**
  - At $m = 1024$, the Dual Kernel branch is up to **43.8× faster** than Primal Ridge at $N = 64$ (0.43 ms vs 18.94 ms) and **8.88× faster** at $N = 256$, while Primal becomes **9.04× faster** at $N = 4096$ (65.96 ms vs 596.35 ms). Linear primal–dual weight discrepancy stays $\le 1.38 \times 10^{-4}$ across all $N$.
  - Streaming RLS (1200 samples, $m = 256$) processes each sample in **86 µs** (0.086 ms) vs **1.72 ms** for a single full matrix re-inversion (~20× speedup per update), matching batch ridge within $\max \|W_{\text{RLS}} - W_{\text{batch}}\|_\infty = 9.30 \times 10^{-8}$.

<details>
<summary><b>Click to view MLP depth & bottleneck width sweeps (Fig. 6)</b></summary>

<p align="center">
  <img src="assets/fig6_sweeps.png" width="85%" alt="MLP Depth and Bottleneck Width Sweeps" />
</p>

</details>

---

## 6. Worked Numerical Walkthrough

To inspect every matrix operation transparently, [`examples/worked_example.py`](examples/worked_example.py) executes a 4-patient hospital heart-disease screening problem ($`N = 4`$, $`m_0 = 3`$, hidden widths $`(5, 4, 2)`$) that forces the Adaptive Solver Switch through **both regimes inside one network**:
- **Layer 1** ($N = 4 \ge m_0 = 3$) → **Primal Ridge + GCV**
- **Layer 2** ($N = 4 < m_1 = 5$) → **Dual Kernel Ridge** (exact push-through equivalence)
- **Layer 3** ($N = 4 \ge m_2 = 4$) → **Primal Ridge + GCV**
- **Streaming RLS Check** → Sherman–Morrison sequential updates match exact batch ridge to $\max \|W_{\text{RLS}} - W_{\text{batch}}\|_\infty = 1.05 \times 10^{-15}$
- **Unseen Patient Inference** → Strictly label-free forward pass using cached $(\mu_l, \hat{\sigma}_l, W_l)$

---

## 7. Repository Structure

```text
Fast-Kernel-Forward-Projection/
├── README.md                          # Architecture overview, block diagrams, benchmarks & usage
├── LICENSE                            # MIT License
├── pyproject.toml                     # Standard PEP 621 packaging (`pip install -e .` -> `import fkfp`)
├── requirements.txt                   # Core dependencies
├── .gitignore                         # Excludes caches, datasets, PDFs & Word documents
├── .github/
│   └── workflows/
│       └── ci.yml                     # Automated pytest, demos & figure generation checks
├── assets/                            # Architecture diagrams & benchmark figures (directly embedded)
│   ├── fast_kernel_fp_v2_architecture.svg
│   ├── fast_kernel_fp_v1_diagram.webp
│   ├── fig2_main_benchmarks.png
│   ├── fig3_fewshot.png
│   ├── fig4_ablation.png
│   ├── fig5_complexity.png
│   └── fig6_sweeps.png
├── src/
│   └── fkfp/                          # Installable Python library
│       ├── __init__.py                # Public API exports
│       ├── core.py                    # AFC, Q/U synthesis, GCV/LOOCV/Nyström solvers, RLS, readout
│       ├── models.py                  # MLP, 1D-CNN, 2D-CNN, and ViT FP/FK-FP/RF trainers
│       ├── baselines.py               # Backpropagation reference baselines (Adam + early stopping)
│       └── data.py                    # Portable dataset loader (Mendeley, MedMNIST, ECG5000)
├── examples/                          # Zero-download runnable examples for quick evaluation
│   ├── quickstart_demo.py             # ~3s end-to-end demo on Digits & Breast Cancer + RLS check
│   └── worked_example.py              # 4-patient matrix walkthrough exercising both solver branches
├── experiments/                       # Full benchmark suite & figure generator
│   ├── exp1_benchmarks.py             # Base-paper 5-benchmark suite + train-only AFC selection
│   ├── exp2_generalisation.py         # CXR/OCT, few-shot regimes & 5 unseen biomedical datasets
│   ├── exp3_ablation.py               # Component ablation, depth/width, lambda/rho/E/noise sweeps
│   ├── exp4_scaling.py                # Primal-dual scaling crossover & streaming RLS benchmark
│   ├── generate_figures.py            # Regenerates assets/fig2..fig6.png directly from results/
│   ├── prepare_data.py                # Automated MedMNIST v2 & UCR ECG5000 downloader/converter
│   └── run_all.sh                     # Sequential reproduction queue
├── results/                           # All 27 complete empirical CSV & JSON benchmark outputs
└── tests/
    └── test_fkfp_core.py              # Unit tests for push-through, RLS, readout, AFC & all models
```

---

## 8. Full Reproduction & Dataset Preparation

1. **Solver scaling & RLS benchmark (no external datasets needed):**
   ```bash
   python experiments/exp4_scaling.py
   python experiments/generate_figures.py
   ```
2. **Download & convert MedMNIST v2 + UCR ECG5000 automatically:**
   ```bash
   python experiments/prepare_data.py
   ```
3. **Base-paper datasets (`FashionMNIST`, `Promoters`, `PTBXL-MI`, `CIFAR-10`, `CXR`, `OCT`):**
   Download the pre-processed archive (`fp_datasets`, Mendeley accession `fb7xddyxs4`) into `./data/` (or set `FKFP_DATA_DIR=/path/to/fp_data`), then run:
   ```bash
   python experiments/exp1_benchmarks.py fmnist     # promoters, ptbxl, cifar2, cifar10
   python experiments/exp2_generalisation.py cxr    # oct, fs_cxr, fs_oct, fs_cifar2, pneumonia, breast, blood, organa, ecg5000
   python experiments/exp3_ablation.py comp_mlp     # comp_conv, sweeps, sens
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
