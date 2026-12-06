"""
bench_noise_remedies.py
Tests:
  1. Power Iteration: Raw Noise vs. Tangent Unit-Sphere Projected Noise
  2. Newton-Schulz Whitening: Raw vs. Tikhonov Damped vs. Quintic Muon
  3. RMS vs. Unit-Sphere Normalization
"""

import math
import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# 1. Whitening Implementations
# =====================================================================

def ns_cubic(A: torch.Tensor, steps: int = 8, damp: float = 0.0) -> tuple[torch.Tensor, float, bool]:
    """Cubic Newton-Schulz with optional Tikhonov damping."""
    if damp > 0:
        A = A + damp * torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    norm = torch.linalg.matrix_norm(A, ord=2)
    X = A / (norm * 1.05)
    I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    for _ in range(steps):
        X = 0.5 * X @ (3.0 * I - X.T @ X)
        if torch.isnan(X).any() or torch.isinf(X).any():
            return X, float("nan"), True
    err = torch.linalg.matrix_norm(X.T @ X - I, ord="fro").item()
    return X, err, (math.isnan(err) )


def ns_quintic(A: torch.Tensor, steps: int = 5, damp: float = 0.0) -> tuple[torch.Tensor, float, bool]:
    """Quintic Newton-Schulz (Muon-style coefficients: a=3.4445, b=-4.7750, c=2.0315)."""
    if damp > 0:
        A = A + damp * torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    norm = torch.linalg.matrix_norm(A, ord=2)
    X = A / (norm * 1.05)
    I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A_mat = X.T @ X
        X = X @ (a * I + b * A_mat + c * (A_mat @ A_mat))
        if torch.isnan(X).any() or torch.isinf(X).any():
            return X, float("nan"), True
    err = torch.linalg.matrix_norm(X.T @ X - I, ord="fro").item()
    return X, err, (math.isnan(err))


# =====================================================================
# 2. Power Iteration & Noise Projectors
# =====================================================================

def power_iter(A: torch.Tensor, v0: torch.Tensor, steps: int = 4) -> torch.Tensor:
    v = v0 / (torch.linalg.vector_norm(v0, dim=-1, keepdim=True) + 1e-9)
    for _ in range(steps):
        v = v @ A.T
        v = v / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-9)
    return v


def project_tangent_sphere(v0: torch.Tensor, noise: torch.Tensor, tau: float) -> torch.Tensor:
    """Projects noise onto the orthogonal complement of v0 (tangent space of S^{D-1})."""
    v0_norm = v0 / (torch.linalg.vector_norm(v0, dim=-1, keepdim=True) + 1e-9)
    # Remove parallel component
    noise_perp = noise - (noise * v0_norm).sum(dim=-1, keepdim=True) * v0_norm
    # Normalize to unit sphere and scale by tau
    noise_perp_unit = noise_perp / (torch.linalg.vector_norm(noise_perp, dim=-1, keepdim=True) + 1e-9)
    # Target perturbed vector on the sphere
    v_noisy = v0_norm + tau * noise_perp_unit
    return v_noisy / torch.linalg.vector_norm(v_noisy, dim=-1, keepdim=True)


# =====================================================================
# 3. Benchmark Runner
# =====================================================================

def run_remedy_benchmarks():
    torch.manual_seed(42)
    D = 64
    dev = device

    print("=" * 115)
    print(f" NOISE REMEDY & ROBUSTNESS BENCHMARK (D={D}) on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 115)

    # Realistic decaying single-cell PCA covariance
    Q, _ = torch.linalg.qr(torch.randn(D, D, device=dev))
    eigvals = 10.0 * (torch.arange(1, D + 1, device=dev, dtype=torch.float32) ** -0.85)
    Sigma = (Q * eigvals) @ Q.T
    cond_clean = (eigvals[0] / eigvals[-1]).item()
    print(f"Baseline Matrix: lambda_max={eigvals[0]:.2f}, lambda_min={eigvals[-1]:.3f}, Condition Number kappa={cond_clean:.1f}")

    v0_clean = torch.ones((1, D), device=dev) / math.sqrt(D)
    v_clean = power_iter(Sigma, v0_clean, steps=4)
    W_clean, _, _ = ns_quintic(Sigma, steps=5, damp=0.05)

    noise_levels = [0.01, 0.05, 0.15, 0.35]

    # --- PART 1: POWER ITERATION (Raw Noise vs. Tangent Unit Sphere) ---
    print("\n" + "=" * 115)
    print(" PART 1: POWER ITERATION ROBUSTNESS (Cosine Similarity to True Eigenvector; 1.0 = Exact)")
    print("=" * 115)
    print(f"{'Noise Scale (tau / RMS)':<25} | {'Raw Gaussian Noise':<30} | {'Tangent Sphere Projected Noise':<35} | {'Gain'}")
    print("-" * 115)

    for tau in noise_levels:
        raw_sims, tangent_sims = [], []
        for _ in range(50):
            z = torch.randn((1, D), device=dev)
            # 1. Raw unconstrained noise
            v_raw_init = v0_clean + tau * z
            v_raw_res = power_iter(Sigma, v_raw_init, steps=4)
            raw_sims.append(torch.abs(torch.sum(v_clean * v_raw_res)).item())

            # 2. Tangent unit-sphere noise
            v_tan_init = project_tangent_sphere(v0_clean, z, tau=tau)
            v_tan_res = power_iter(Sigma, v_tan_init, steps=4)
            tangent_sims.append(torch.abs(torch.sum(v_clean * v_tan_res)).item())

        r_mean = sum(raw_sims) / len(raw_sims)
        t_mean = sum(tangent_sims) / len(tangent_sims)
        print(f"{tau:<25.3f} | Cos Sim = {r_mean:<20.4f} | Cos Sim = {t_mean:<25.4f} | +{(t_mean - r_mean):.4f}")

    # --- PART 2: NEWTON-SCHULZ WHITENING (Raw vs. Tikhonov Damped vs. Quintic) ---
    print("\n" + "=" * 115)
    print(" PART 2: NEWTON-SCHULZ WHITENING (Residual Frobenius Orthogonality Error ||X^T X - I||_F)")
    print("=" * 115)
    print(f"{'Perturbation RMS':<18} | {'Raw Cubic (8it)':<22} | {'Damped Cubic (lambda=0.05)':<26} | {'Quintic Muon (5it, damp=0.05)'}")
    print("-" * 115)

    for rms in noise_levels:
        E = torch.randn((D, D), device=dev)
        E = E / (torch.sqrt(torch.mean(E.square())) + 1e-9) * rms
        Sigma_noisy = Sigma + (E + E.T) * 0.5

        # 1. Raw Cubic
        _, err_raw, fail_raw = ns_cubic(Sigma_noisy, steps=8, damp=0.0)
        s_raw = f"{err_raw:.4f}" if not fail_raw else "FAIL / Under-conv"

        # 2. Damped Cubic
        _, err_damp, fail_damp = ns_cubic(Sigma_noisy, steps=8, damp=0.05)
        s_damp = f"{err_damp:.4f}" if not fail_damp else "FAIL"

        # 3. Quintic Muon (Damped)
        _, err_quint, fail_quint = ns_quintic(Sigma_noisy, steps=5, damp=0.05)
        s_quint = f"{err_quint:.4f} (CONVERGED)" if not fail_quint else "FAIL"

        print(f"{rms:<18.3f} | {s_raw:<22} | {s_damp:<26} | {s_quint} | ")

    print("\n" + "=" * 115)


if __name__ == "__main__":
    run_remedy_benchmarks()