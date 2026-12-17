import torch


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


def _init_eigenbasis(Cov: torch.Tensor) -> torch.Tensor:
    d = Cov.shape[0]
    mean_eig = (torch.trace(Cov) / d).clamp(min=1e-12)
    Cov_reg = Cov + (1e-6 * mean_eig) * torch.eye(d, device=Cov.device, dtype=Cov.dtype)
    _, Q = torch.linalg.eigh(Cov_reg)
    return Q.flip(-1)  # descending eigenvalue order


def _qr_step_basis(Cov: torch.Tensor, Q_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = Cov.shape[0]
    est_eig = torch.sum(Q_prev * (Cov @ Q_prev), dim=0)
    sort_idx = torch.argsort(est_eig, descending=True)
    Q_sorted = Q_prev[:, sort_idx]

    mean_eig = (torch.trace(Cov) / d).clamp(min=1e-12)
    Cov_reg = Cov + (1e-6 * mean_eig) * torch.eye(d, device=Cov.device, dtype=Cov.dtype)

    Q_new, R_qr = torch.linalg.qr(Cov_reg @ Q_sorted)
    signs = torch.where(torch.diagonal(R_qr) >= 0.0, 1.0, -1.0)
    Q_new = Q_new * signs.unsqueeze(0)
    return Q_new, sort_idx


class PoincareSOAPOptimizer(torch.optim.Optimizer):
    """
    Working Whitening (SOAP: Adam in smooth QR-tracked Shampoo eigenbasis)
    + Working PoincareNGD (smooth Poincare damped NGD step with rms_init scale_ref).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        beta_cov: float = 0.95,
        kron_freq: int = 10,
        max_kron_dim: int = 2048,
        eps: float = 1e-8,
        gamma: float = 1e-4,
        delta: float = 0.1,
        lambda_ngd: float = 1.0,
        weight_decay: float = 1e-2,
        use_soap: bool = True,
        use_grms: bool = True,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            beta_cov=beta_cov,
            kron_freq=kron_freq,
            max_kron_dim=max_kron_dim,
            eps=eps,
            gamma=gamma,
            delta=delta,
            lambda_ngd=lambda_ngd,
            weight_decay=weight_decay,
            use_soap=use_soap,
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
            kron_freq = group["kron_freq"]
            max_kron_dim = group["max_kron_dim"]
            eps = group["eps"]
            gamma = group["gamma"]
            delta = group["delta"]
            lambda_ngd = group["lambda_ngd"]
            weight_decay = group["weight_decay"]
            use_soap = group["use_soap"]
            use_grms = group["use_grms"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad_fp32 = p.grad.to(torch.float32)
                state = self.state[p]
                is_multidim = p.ndim >= 2
                m, n = (p.shape[0], p.numel() // p.shape[0]) if is_multidim else (p.numel(), 1)
                do_soap = use_soap and is_multidim and (m <= max_kron_dim) and (n <= max_kron_dim)

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float32)
                    state["L_ema"] = None
                    state["R_ema"] = None
                    state["Q_L"] = None
                    state["Q_R"] = None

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
                    grad_fp32 = grad_fp32 * torch.rsqrt(grad_fp32.pow(2).mean(dim=nd, keepdim=True) + 1e-8)

                # First moment in original coordinates
                if beta1 > 0.0:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                    m_hat = exp_avg / (1.0 - (beta1 ** step_idx))
                else:
                    m_hat = grad_fp32

                if do_soap:
                    g_2d = grad_fp32.view(m, n)
                    m_2d = m_hat.view(m, n)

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

                    if state["Q_L"] is None:
                        state["Q_L"] = _init_eigenbasis(L_hat)
                        state["Q_R"] = _init_eigenbasis(R_hat)
                    elif step_idx % kron_freq == 0:
                        Q_L_new, idx_L = _qr_step_basis(L_hat, state["Q_L"])
                        Q_R_new, idx_R = _qr_step_basis(R_hat, state["Q_R"])
                        v_rot = state["exp_avg_sq"].view(m, n)[idx_L, :][:, idx_R]
                        state["exp_avg_sq"].copy_(v_rot.view_as(p.data))
                        state["Q_L"] = Q_L_new
                        state["Q_R"] = Q_R_new

                    Q_L, Q_R = state["Q_L"], state["Q_R"]
                    g_rot = torch.matmul(Q_L.T, torch.matmul(g_2d, Q_R))
                    m_rot = torch.matmul(Q_L.T, torch.matmul(m_2d, Q_R))

                    v_rot = state["exp_avg_sq"].view(m, n)
                    v_rot.mul_(beta2).addcmul_(g_rot, g_rot, value=1.0 - beta2)
                    v_hat_rot = v_rot / (1.0 - (beta2 ** step_idx))

                    u_rot = m_rot / (torch.sqrt(v_hat_rot) + eps)
                    u_grad_precond = torch.matmul(Q_L, torch.matmul(u_rot, Q_R.T)).view_as(p.data)
                else:
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                    v_hat = exp_avg_sq / (1.0 - (beta2 ** step_idx))
                    u_grad_precond = m_hat / (torch.sqrt(v_hat) + eps)

                if gamma > 0.0:
                    p_data_next = lean_entropic_ngd_step(
                        p_fp32, u_grad_precond, lr, gamma, delta, lambda_ngd, state["scale_ref"]
                    )
                else:
                    p_data_next = p_fp32 - lr * u_grad_precond

                p.data.copy_(p_data_next.to(p.dtype))

        return loss