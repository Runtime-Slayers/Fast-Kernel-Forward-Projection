"""Worked numerical walkthrough of Fast-Kernel FP v2 — hospital heart-disease screening.
N=4 patients, m0=3 features, widths (5, 4), m3=2 classes.
Layer 1 (N>=3): primal ridge + GCV.  Layer 2 (N=4<5): dual kernel ridge (exact switch
branch).  Layer 3 (N>=4): primal ridge.  Prints every intermediate quantity, verifies
streaming RLS against the batch solution, and runs unseen-patient inference.
"""
import math
import torch

torch.manual_seed(7)

X = torch.tensor([[0.2, 0.8, 0.5],
                  [0.9, 0.1, 0.4],
                  [0.5, 0.6, 0.7],
                  [0.3, 0.9, 0.2]], dtype=torch.float64)
Y = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]], dtype=torch.float64)
x_new = torch.tensor([[0.4, 0.7, 0.6]], dtype=torch.float64)
widths = [5, 4, 2]
lam, eps, delta, rho = 0.05, 0.05, 1e-3, 1.0


def r4(t):
    return torch.round(t * 10000) / 10000


def feature_standardize(A, A_new=None):
    mu = A.mean(dim=0, keepdim=True)
    var = A.var(dim=0, unbiased=False, keepdim=True)
    scale = torch.sqrt((1 - 0.1) * var + 0.1 * var.mean() + eps)
    out = (A - mu) / scale
    out_new = (A_new - mu) / scale if A_new is not None else None
    return out, out_new, mu, scale


def make_Q(m_in, m_out):
    Q = torch.randn(m_in, m_out, dtype=torch.float64) / math.sqrt(m_in)
    if m_out <= m_in:  # orthogonalise only tall matrices
        Qr, _ = torch.linalg.qr(Q)
        return Qr / math.sqrt(m_out)
    return Q


def make_U(m_L, m_out):
    U = torch.randn(m_L, m_out, dtype=torch.float64) / math.sqrt(m_L)
    Ur, _ = torch.linalg.qr(U.T, mode="reduced")
    return Ur.T * 0.8


def gcv_solve(G, B, n):
    evals, evecs = torch.linalg.eigh(G)
    VtB = evecs.T @ B
    b_ss = float((B * B).sum())
    best, W_best = float("inf"), None
    for lam_c in (0.01, 0.1, 1.0, 10.0, 100.0):
        W_c = evecs @ ((1.0 / (evals + lam_c)).unsqueeze(1) * VtB)
        rss = max(b_ss - 2 * float((W_c * B).sum()) + float((W_c * (G @ W_c)).sum()), 1e-12)
        df = float((evals / (evals + lam_c)).sum())
        gcv = rss / max((1 - df / n) ** 2, 1e-3)
        if gcv < best:
            best, W_best = gcv, W_c
    return W_best


def solve(A_hat, Zt, is_dual):
    n, m = A_hat.shape
    A_c, Z_c = A_hat - A_hat.mean(dim=0, keepdim=True), Zt - Zt.mean(dim=0, keepdim=True)
    if is_dual:
        K = A_c @ A_c.T
        alpha = torch.linalg.solve(K + lam * torch.eye(n, dtype=torch.float64), Z_c)
        W = A_c.T @ alpha
        mode = "dual kernel ridge (N < m; push-through exact)"
    else:
        G = A_c.T @ A_c / n
        W = gcv_solve(G, A_c.T @ Z_c / n, n)
        mode = "primal ridge + GCV (N >= m)"
    return W, mode


A, A_new = X.clone(), x_new.clone()
for l, h in enumerate(widths):
    A_hat, A_hat_new, mu, scale = feature_standardize(A, A_new)
    Q, U = make_Q(A_hat.shape[1], h), make_U(2, h)
    Zt = torch.tanh(A_hat @ Q) + rho * torch.tanh(Y @ U)
    W, mode = solve(A_hat, Zt, is_dual=(A_hat.shape[0] < A_hat.shape[1]))
    Z, Z_new = A_hat @ W, A_hat_new @ W
    print(f"\n=== Layer {l+1} (width {h}, solver: {mode}) ===")
    print("Q_l (calibrated orthogonal columns):\n", r4(Q))
    print("U_l (row-orthogonal, gain 0.8):\n", r4(U))
    print("Z_tilde_l:\n", r4(Zt))
    print("W_l:\n", r4(W))
    print("Z_l:\n", r4(Z))
    R = torch.clamp(Z - torch.tanh(A_hat @ Q), -1 + delta, 1 - delta)
    Yhat = torch.atanh(R) @ torch.linalg.pinv(U)
    print("Exact local readout Y_hat_l:\n", r4(Yhat))
    A, A_new = torch.relu(Z), torch.relu(Z_new)

print("\n=== Streaming RLS verification (layer-1 solve, Sherman-Morrison sequential ingestion) ===")
A_hat, _, mu, scale = feature_standardize(X)
torch.manual_seed(11)
Q1, U1 = make_Q(3, 5), make_U(2, 5)
Zt1 = torch.tanh(A_hat @ Q1) + rho * torch.tanh(Y @ U1)
m = 3
G = A_hat.T @ A_hat + 0.05 * torch.eye(m, dtype=torch.float64)
W_batch = torch.linalg.solve(G, A_hat.T @ Zt1)
P = torch.eye(m, dtype=torch.float64) / 0.05
W_rls = torch.zeros(m, 5, dtype=torch.float64)
for i in range(4):
    a, z = A_hat[i], Zt1[i]
    Pa = P @ a
    kg = Pa / (1 + float(a @ Pa))
    P = P - torch.outer(kg, Pa)
    W_rls = W_rls + torch.outer(kg, z - W_rls.T @ a)
print("max |W_RLS - W_batch| =", float((W_rls - W_batch).abs().max()))

print("\n=== Unseen patient (Eman) inference ===")
print("input x_new =", x_new.tolist())
print("final logits Z_3(test) =", r4(A_new))
print("softmax probabilities =", r4(torch.softmax(A_new, dim=1)))
