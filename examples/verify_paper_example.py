"""Exact verification script for Example 1 (end-to-end FK-FP Layer 1 Primal + Head Dual trace)
shown in Section 3.2 of the FK-FP Neural Computing and Applications manuscript.
"""
import os
import sys
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from fkfp.core import (
    Conditioner,
    dual_ridge_loocv,
    exact_readout,
    forward_adaptive,
    make_Q,
    make_U,
    primal_ridge_gcv,
    set_seed,
    synthesize_targets,
)


def main():
    set_seed(7)
    x0 = torch.tensor([[0.2, 0.8, 1.0, 0.4, 0.1]])
    x1 = torch.tensor([[0.9, 0.3, 0.1, 0.2, 0.8]])
    P0 = x0.unfold(1, 3, 1).squeeze(0)
    P1 = x1.unfold(1, 3, 1).squeeze(0)
    A0 = torch.cat([P0, P1], dim=0)  # (6, 3) -> n_tok=6 > m=3
    Y_tok = torch.tensor([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3)

    cond = Conditioner("fs")
    cond.fit(A0)
    A0_hat = cond(A0)
    Q1 = make_Q(3, 2, orthogonal=True)
    U1 = make_U(2, 2, gain=0.8, orthogonal=True)
    Zt1, rho1 = synthesize_targets(
        A0_hat, Y_tok, Q1, U1, g="tanh", label_gain=None, return_gain=True
    )
    sol1 = primal_ridge_gcv(A0_hat, Zt1, auto=True)
    Z1 = forward_adaptive(A0_hat, sol1)
    A1 = torch.relu(Z1)
    Yhat1 = exact_readout(Z1, A0_hat, Q1, U1, label_gain=rho1)

    p0 = torch.cat([A1[:3].mean(0), A1[:3].amax(0)])
    p1 = torch.cat([A1[3:].mean(0), A1[3:].amax(0)])
    H = torch.stack([p0, p1], dim=0)  # (2, 4) -> N=2 < m=4 -> dual branch
    Y_cls = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    sol_dual = dual_ridge_loocv(H, 2.0 * Y_cls - 1.0, lam=0.5, kernel="linear", auto=False)
    Z_head = forward_adaptive(H, sol_dual)

    print("Layer 1 solver:", sol1["mode"], "| rho* =", round(rho1, 4))
    print("FS mu:", [round(float(v), 3) for v in cond.fs.mu.squeeze()])
    print("FS v_hat:", [round(float(v), 3) for v in cond.fs.scale.squeeze()])
    print("A1(x0):", torch.round(A1[:3] * 1000) / 1000)
    print("A1(x1):", torch.round(A1[3:] * 1000) / 1000)
    print("Token local readout acc:", float((Yhat1.argmax(1) == Y_tok.argmax(1)).float().mean()))
    print("Head solver:", sol_dual["mode"], "| Z_head:", torch.round(Z_head * 1000) / 1000)
    assert float((Y_cls.argmax(1) == Z_head.argmax(1)).float().mean()) == 1.0


if __name__ == "__main__":
    main()
