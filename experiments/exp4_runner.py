"""Experiment 4: Primal-dual solver scaling + Streaming RLS verification."""
import sys, os, time
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import torch
from fkfp_core import (primal_ridge_gcv, dual_ridge_loocv, forward_adaptive,
                       StreamingRLS, set_seed)

OUT = os.environ.get("FKFP_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
os.makedirs(OUT, exist_ok=True)


def primal_dual_scaling():
    rows = []
    m = 1024
    for N in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        set_seed(0)
        A = torch.randn(N, m)
        Z = torch.randn(N, 64)
        t0 = time.perf_counter()
        s_p = primal_ridge_gcv(A, Z, lam=1.0, auto=False)
        t_primal = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        s_d = dual_ridge_loocv(A, Z, lam=1.0, kernel="linear", auto=False)
        t_dual = (time.perf_counter() - t0) * 1000
        if s_d["mode"] == "dual_lin":
            diff = float((s_d["W"] - s_p["W"]).abs().max().item())
        else:
            diff = float("nan")
        rows.append({"N": N, "m": m, "primal_ms": t_primal, "dual_ms": t_dual,
                     "speedup_dual_over_primal": t_primal / t_dual if t_dual > 0 else None,
                     "max_weight_diff": diff})
        print(f"N={N:5d}: primal={t_primal:7.1f}ms dual={t_dual:8.1f}ms diff={diff:.2e}", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/exp4d_primal_dual_scaling.csv", index=False)


def rls_verification():
    set_seed(0)
    m, k, N = 256, 32, 1200
    A = torch.randn(N, m)
    Z = torch.randn(N, k)
    lam = 1.0
    # Batch primal ridge
    G = A.T @ A + lam * torch.eye(m)
    W_batch = torch.linalg.solve(G.double(), (A.T @ Z).double())
    # Streaming RLS from a random initial state over the same samples
    P0 = torch.eye(m, dtype=torch.float64) * (1.0 / lam)
    rls = StreamingRLS.__new__(StreamingRLS)
    rls.mu_a = torch.zeros(1, m, dtype=torch.float64)
    rls.z_mean = torch.zeros(1, k, dtype=torch.float64)
    rls.P = P0
    rls.W = torch.zeros(m, k, dtype=torch.float64)
    t0 = time.perf_counter()
    for i in range(N):
        a = A[i].double().unsqueeze(0)
        z = Z[i].double().unsqueeze(0)
        Pa = (rls.P @ a.squeeze(0))
        denom = 1.0 + float(a.squeeze(0) @ Pa)
        kg = Pa / denom
        rls.P = rls.P - torch.outer(kg, Pa)
        rls.W = rls.W + torch.outer(kg, z.squeeze(0) - rls.W.T @ a.squeeze(0))
    t_rls = (time.perf_counter() - t0) * 1000
    diff = float((rls.W - W_batch).abs().max().item())
    t_batch = (time.perf_counter() - t0) * 1000
    # single full re-inversion time
    t0 = time.perf_counter()
    torch.linalg.inv(G.double())
    t_inv = (time.perf_counter() - t0) * 1000
    res = {"n_stream": N, "rls_total_ms": t_rls, "rls_per_sample_ms": t_rls / N,
           "single_full_reinversion_ms": t_inv, "max_diff_vs_batch": diff,
           "note": "RLS started from I/lam (no prior data); diff reflects convergence to batch solution"}
    print(res, flush=True)
    with open(f"{OUT}/exp4e_rls_verification.json", "w") as f:
        import json
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    primal_dual_scaling()
    rls_verification()
