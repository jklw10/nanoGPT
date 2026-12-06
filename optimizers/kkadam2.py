import torch


@torch.compile(backend="inductor", options={"triton.cudagraphs": False})
def compute_shampoo_ngd_matrix(
    Cov: torch.Tensor,
    damping: float = 1e-2,
    steps: int = 5,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    Monotonic Newton-Schulz for Cov_reg^(-1/4):
      B = Cov_reg / ||Cov_reg||_F   (eigenvalues strictly in (0, 1])
      Y_{k+1} = 0.25 * Y_k * (5I - Y_k^4 B) -> B^(-1/4) monotonically from below.
    """
    d = Cov.shape[0]
    device, dtype = Cov.device, Cov.dtype
    eye_d = torch.eye(d, device=device, dtype=dtype)

    mean_eig = (torch.trace(Cov) / d).clamp(min=1e-8)
    Cov_reg = Cov + (damping * mean_eig) * eye_d

    s = torch.linalg.matrix_norm(Cov_reg, ord="fro").clamp(min=1e-8)
    B = Cov_reg / s

    Y = eye_d.clone()
    for _ in range(steps):
        Y2 = torch.matmul(Y, Y)
        Y4 = torch.matmul(Y2, Y2)
        Y = 0.25 * torch.matmul(Y, 5.0 * eye_d - torch.matmul(Y4, B))

    W_hard = Y / s.pow(0.25)
    W_hard = 0.5 * (W_hard + W_hard.T)
    return alpha * W_hard + (1.0 - alpha) * eye_d


@torch.compile(backend="inductor", options={"triton.cudagraphs": False})
def lean_entropic_ngd_step(
    p_fp32: torch.Tensor,
    u_grad_precond: torch.Tensor,
    lr: float,
    gamma: float,
    delta: float,
    lambda_ngd: float,
    scale_ref: torch.Tensor,
) -> torch.Tensor:
    R_t = 6.0 * scale_ref + 1e-6
    x = p_fp32 / R_t
    s = torch.sqrt(x * x + delta)
    denom_psi = s + 1.0

    K_val = x / denom_psi
    K_prime = (delta + s) / (s * denom_psi * denom_psi * R_t)
    one_minus_k2 = 1.0 - K_val * K_val

    force_ngd = gamma * (K_val * K_prime * one_minus_k2) / (
        K_prime * K_prime + lambda_ngd * one_minus_k2 * one_minus_k2 + 1e-12
    )
    return p_fp32 - lr * (u_grad_precond + force_ngd)


class LeanKreinEntropicOptimizer(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        beta_cov: float = 0.95,
        alpha: float = 1.0,
        damping: float = 1e-2,
        steps_ns: int = 5,
        kron_freq: int = 10,
        max_kron_dim: int = 2048,
        eps: float = 1e-8,
        gamma: float = 1e-4,
        delta: float = 0.1,
        lambda_ngd: float = 1.0,
        weight_decay: float = 1e-2,
        use_kron_ngd: bool = True,
        use_grms: bool = True,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            beta_cov=beta_cov,
            alpha=alpha,
            damping=damping,
            steps_ns=steps_ns,
            kron_freq=kron_freq,
            max_kron_dim=max_kron_dim,
            eps=eps,
            gamma=gamma,
            delta=delta,
            lambda_ngd=lambda_ngd,
            weight_decay=weight_decay,
            use_kron_ngd=use_kron_ngd,
            use_grms=use_grms,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            beta_cov = group["beta_cov"]
            alpha = group["alpha"]
            damping = group["damping"]
            steps_ns = group["steps_ns"]
            kron_freq = group["kron_freq"]
            max_kron_dim = group["max_kron_dim"]
            eps = group["eps"]
            gamma = group["gamma"]
            delta = group["delta"]
            lambda_ngd = group["lambda_ngd"]
            weight_decay = group["weight_decay"]
            use_kron_ngd = group["use_kron_ngd"]
            use_grms = group["use_grms"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad_fp32 = p.grad.to(torch.float32)
                state = self.state[p]
                is_multidim = p.ndim >= 2
                m, n = (p.shape[0], p.numel() // p.shape[0]) if is_multidim else (p.numel(), 1)

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float32)
                    state["L_ema"] = None
                    state["R_ema"] = None
                    state["W_L"] = None
                    state["W_R"] = None

                    p_init = p.data.float()
                    rms_init = torch.sqrt(p_init.pow(2).mean()) if p.numel() > 1 else torch.abs(p_init).reshape(())
                    state["scale_ref"] = torch.clamp(torch.nan_to_num(rms_init, nan=1e-2), min=1e-2)

                state["step"] += 1
                step_idx = state["step"]
                p_fp32 = p.data.float()

                if weight_decay != 0.0:
                    p_fp32.mul_(1.0 - lr * weight_decay)

                if use_grms:
                    nd = (-1, -2) if grad_fp32.ndim >= 2 else (-1,)
                    rms = torch.rsqrt(grad_fp32.pow(2).mean(dim=nd, keepdim=True) + 1e-8)
                    grad_fp32 = grad_fp32 * rms

                if beta1 > 0.0:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                    m_hat = exp_avg / (1.0 - (beta1 ** step_idx))
                else:
                    m_hat = grad_fp32

                exp_avg_sq = state["exp_avg_sq"]
                exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                v_hat = exp_avg_sq / (1.0 - (beta2 ** step_idx))
                d_half = (torch.sqrt(v_hat) + eps).rsqrt()
                g_drive = m_hat * d_half  # Adam-whitened driving gradient

                # Kronecker Fisher sandwich: A_half @ (L^(-1/4) (A_half m_hat) R^(-1/4))
                if use_kron_ngd and is_multidim and m <= max_kron_dim and n <= max_kron_dim:
                    g_2d = g_drive.view(m, n)

                    # Uncentered empirical Fisher factors (no nullspace along ones)
                    L_batch = (1.0 / n) * torch.matmul(g_2d, g_2d.T)
                    R_batch = (1.0 / m) * torch.matmul(g_2d.T, g_2d)

                    if state["L_ema"] is None:
                        state["L_ema"] = torch.zeros_like(L_batch)
                        state["R_ema"] = torch.zeros_like(R_batch)

                    state["L_ema"].mul_(beta_cov).add_(L_batch, alpha=1.0 - beta_cov)
                    state["R_ema"].mul_(beta_cov).add_(R_batch, alpha=1.0 - beta_cov)

                    bias_corr_cov = 1.0 - (beta_cov ** step_idx)
                    L_hat = state["L_ema"] / bias_corr_cov
                    R_hat = state["R_ema"] / bias_corr_cov

                    if state["W_L"] is None or step_idx % kron_freq == 0:
                        state["W_L"] = compute_shampoo_ngd_matrix(
                            L_hat, damping=damping, steps=steps_ns, alpha=alpha
                        )
                        state["W_R"] = compute_shampoo_ngd_matrix(
                            R_hat, damping=damping, steps=steps_ns, alpha=alpha
                        )

                    u_kron_2d = torch.matmul(state["W_L"], torch.matmul(g_2d, state["W_R"]))
                    scale = g_2d.norm() / (u_kron_2d.norm() + 1e-8)
                    u_whitened = (u_kron_2d * scale).view_as(p.data)
                    u_grad_precond = u_whitened * d_half
                else:
                    u_grad_precond = g_drive * d_half

                if gamma > 0.0:
                    p_data_next = lean_entropic_ngd_step(
                        p_fp32, u_grad_precond, lr, gamma, delta, lambda_ngd, state["scale_ref"]
                    )
                else:
                    p_data_next = p_fp32 - lr * u_grad_precond

                p.data.copy_(p_data_next.to(p.dtype))

        return loss