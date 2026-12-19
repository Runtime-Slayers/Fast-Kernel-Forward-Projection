"""Unit and mathematical-invariant tests for Fast-Kernel Forward Projection v2."""
import os
import sys
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fkfp import (
    Conditioner,
    StreamingRLS,
    bp_vit,
    compute_metrics,
    dual_ridge_loocv,
    elm_mlp,
    exact_readout,
    forward_adaptive,
    ls_mlp,
    make_Q,
    make_U,
    primal_ridge_gcv,
    set_seed,
    solve_adaptive,
    synthesize_targets,
    train_conv1d_fp,
    train_conv2d_fp,
    train_mlp_fp,
    train_vit_fp,
)


def test_primal_dual_push_through_equivalence():
    """Theorem 1: Linear Dual Ridge (N < m) equals Primal Ridge to machine precision."""
    set_seed(42)
    N, m, k = 12, 48, 8
    A = torch.randn(N, m, dtype=torch.float64)
    Z = torch.randn(N, k, dtype=torch.float64)
    lam = 1.5
    primal = primal_ridge_gcv(A, Z, lam=lam, auto=False)
    dual = dual_ridge_loocv(A, Z, lam=lam, kernel="linear", auto=False)
    assert dual["mode"] == "dual_lin"
    max_diff = float((primal["W"] - dual["W"]).abs().max().item())
    assert max_diff < 1e-12


def test_adaptive_solver_switch_routes_correctly():
    """solve_adaptive selects dual when N < m and primal (or Nystrom) when N >= m."""
    set_seed(0)
    A_wide = torch.randn(10, 32)
    Z_wide = torch.randn(10, 4)
    sol_dual_lin = solve_adaptive(A_wide, Z_wide, kernel="linear", auto=True)
    sol_dual_rbf = solve_adaptive(A_wide, Z_wide, kernel="rbf", auto=True)
    assert sol_dual_lin["mode"] == "dual_lin"
    assert sol_dual_rbf["mode"] == "dual_rbf"

    A_tall = torch.randn(64, 16)
    Z_tall = torch.randn(64, 4)
    sol_primal = solve_adaptive(A_tall, Z_tall, kernel="linear", auto=True)
    sol_nystrom = solve_adaptive(A_tall, Z_tall, kernel="rbf", auto=True, nystrom_limit=32)
    assert sol_primal["mode"] == "primal"
    assert sol_nystrom["mode"] == "nystrom_rbf"
    assert forward_adaptive(A_tall[:5], sol_primal).shape == (5, 4)
    assert forward_adaptive(A_tall[:5], sol_nystrom).shape == (5, 4)


def test_streaming_rls_matches_batch_ridge():
    """Sherman-Morrison rank-1 streaming updates match exact batch ridge solve."""
    set_seed(7)
    N, m, k, lam = 40, 10, 4, 1.0
    A = torch.randn(N, m)
    Z = torch.randn(N, k)
    n_init = 25
    rls = StreamingRLS(A[:n_init], Z[:n_init], lam=lam)
    for i in range(n_init, N):
        rls.update(A[i], Z[i])

    A_c = A - rls.mu_a
    Z_c = Z - rls.z_mean
    W_batch = torch.linalg.solve(A_c.T @ A_c + lam * torch.eye(m), A_c.T @ Z_c)
    max_diff = float((rls.W - W_batch).abs().max().item())
    assert max_diff < 1e-4


def test_exact_invertible_readout_zero_distortion():
    """Proposition 2: Exact recovery Y_hat == Y when Z == Z_tilde."""
    set_seed(3)
    N, m_in, m_out, C = 8, 16, 12, 3
    A_hat = torch.randn(N, m_in)
    Y = torch.eye(C)[torch.arange(N) % C]
    Q = make_Q(m_in, m_out, orthogonal=True)
    U = make_U(C, m_out, gain=0.6, orthogonal=True)
    Z_tilde = synthesize_targets(A_hat, Y, Q, U, g="tanh", label_gain=1.0)
    Y_hat = exact_readout(Z_tilde, A_hat, Q, U)
    max_err = float((Y_hat - Y).abs().max().item())
    assert max_err < 1e-4


def test_conditioner_modes_and_single_sample_safety():
    """All four AFC modes (ln, fs, zca, raw) transform cleanly and handle N=1 safely."""
    set_seed(11)
    X_tr = torch.relu(torch.randn(32, 16))
    X_te = torch.relu(torch.randn(10, 16))
    for mode in ("ln", "fs", "zca", "raw"):
        cond = Conditioner(mode=mode)
        cond.fit(X_tr)
        Z_tr = cond(X_tr)
        Z_te = cond(X_te)
        assert Z_tr.shape == X_tr.shape
        assert Z_te.shape == X_te.shape
        assert torch.isfinite(Z_tr).all()
        assert torch.isfinite(Z_te).all()

    # Single-sample CNN head FS conditioning should not produce NaN
    X1_single = torch.randn(1, 16, 2)
    Y1_single = torch.tensor([[1.0, 0.0]])
    logits, _ = train_conv1d_fp(
        X1_single, Y1_single, X1_single, Y1_single,
        method="fk", hidden_dim=4, n_blocks=1, cond_mode="fs",
    )
    assert torch.isfinite(logits).all()


def test_end_to_end_model_families_smoke():
    """Verify MLP, 1D-CNN, 2D-CNN, and ViT FK-FP v2 pipelines run end-to-end."""
    set_seed(0)
    X_tr = torch.randn(40, 16)
    Y_tr = torch.eye(3)[torch.arange(40) % 3]
    X_te = torch.randn(12, 16)
    Y_te = torch.eye(3)[torch.arange(12) % 3]
    logits, dt, readouts = train_mlp_fp(
        X_tr, Y_tr, X_te, Y_te, method="fk", hidden_dims=(24, 24),
        cond_mode="fs", orthogonal_qu=True, auto_layers=True,
        label_gain=None, ensemble_E=2, return_readouts=True,
    )
    assert logits.shape == (12, 3)
    assert len(readouts) == 2
    assert dt >= 0

    X1_tr = torch.randn(20, 32, 2)
    X1_te = torch.randn(8, 32, 2)
    l1, _ = train_conv1d_fp(
        X1_tr, Y_tr[:20], X1_te, Y_te[:8], method="fk",
        hidden_dim=8, n_blocks=2, cond_mode="fs", orthogonal_qu=True,
        auto_layers=True, label_gain=None, ensemble_E=2,
    )
    assert l1.shape == (8, 3)

    X2_tr = torch.randn(16, 16, 16, 3)
    X2_te = torch.randn(6, 16, 16, 3)
    l2, _ = train_conv2d_fp(
        X2_tr, Y_tr[:16], X2_te, Y_te[:6], method="fk",
        hidden_dim=4, n_blocks=2, pad=True, cond_mode="ln",
        orthogonal_qu=True, auto_layers=True, label_gain=None, ensemble_E=2,
    )
    assert l2.shape == (6, 3)

    Y2_tr = torch.eye(2)[torch.arange(16) % 2]
    Y2_te = torch.eye(2)[torch.arange(6) % 2]
    lv, _ = train_vit_fp(
        X2_tr, Y2_tr, X2_te, Y2_te, method="fk",
        patch_size=4, embed_dim=16, num_heads=2, n_layers=1, mlp_dim=16,
        cond_mode="ln", ensemble_E=2,
    )
    assert lv.shape == (6, 2)
    m = compute_metrics(lv, Y2_te)
    assert 0.0 <= m["acc"] <= 1.0
    assert 0.0 <= m["auc"] <= 1.0


def test_calibrated_gain_readout_and_baselines_smoke():
    """Verify auto-gain readout decoding, base_pooled CNN, LS, ELM, and ViT-BP."""
    set_seed(5)
    N, m_in, m_out, C = 10, 12, 8, 3
    A_hat = torch.randn(N, m_in)
    Y = torch.eye(C)[torch.arange(N) % C]
    Q = make_Q(m_in, m_out, orthogonal=True)
    U = make_U(C, m_out, gain=0.6, orthogonal=True)
    Z_tilde, gain = synthesize_targets(A_hat, Y, Q, U, g="tanh", label_gain=None, return_gain=True)
    Y_hat = exact_readout(Z_tilde, A_hat, Q, U, label_gain=gain)
    assert float((Y_hat - Y).abs().max().item()) < 1e-4

    # Base+Pool and Conv1D layer readouts
    X1_tr = torch.randn(16, 20, 2)
    X1_te = torch.randn(6, 20, 2)
    Y_tr = torch.eye(3)[torch.arange(16) % 3]
    Y_te = torch.eye(3)[torch.arange(6) % 3]
    lbp, _ = train_conv1d_fp(
        X1_tr, Y_tr, X1_te, Y_te, method="base", base_pooled=True,
        hidden_dim=4, n_blocks=2,
    )
    assert lbp.shape == (6, 3)
    lfk1, _, ro1 = train_conv1d_fp(
        X1_tr, Y_tr, X1_te, Y_te, method="fk",
        hidden_dim=4, n_blocks=2, return_readouts=True,
    )
    assert lfk1.shape == (6, 3) and len(ro1) == 4

    # Closed-form ELM and gradient baselines (LS + ViT BP)
    X_mlp = torch.randn(24, 10)
    Ym = torch.eye(2)[torch.arange(24) % 2]
    m_elm, _ = elm_mlp(X_mlp[:18], Ym[:18], X_mlp[18:], Ym[18:], hidden=(16, 16), seed=0)
    m_ls, _, _ = ls_mlp(X_mlp[:12], Ym[:12], X_mlp[12:18], Ym[12:18], X_mlp[18:], Ym[18:], hidden=(16,), max_epochs=2)
    assert 0.0 <= m_elm["acc"] <= 1.0 and 0.0 <= m_ls["acc"] <= 1.0

    X_img = torch.randn(16, 8, 8, 3)
    Yi = torch.eye(2)[torch.arange(16) % 2]
    _, m_vit_bp, _, _ = bp_vit(X_img[:10], Yi[:10], X_img[10:13], Yi[10:13], X_img[13:], Yi[13:],
                               patch_size=4, embed_dim=8, num_heads=2, n_layers=1, mlp_dim=8, max_epochs=2)
    assert 0.0 <= m_vit_bp["acc"] <= 1.0
