import torch


@torch.compile(backend="inductor", options={"triton.cudagraphs": False})
def uncollapsed_krein_step(
    p_plus: torch.Tensor,
    p_minus: torch.Tensor,
    u_grad: torch.Tensor,
    lr: float,
    weight_decay: float,
    tension_decay: float,
    gamma: float,
    delta: float,
    lambda_ngd: float,
    scale_ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p_fp32 = p_plus - p_minus

    if gamma > 0.0:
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
        u_total = u_grad + force_ngd
    else:
        u_total = u_grad

    # Burg + Euclidean mirror step: inv_metric(q) = q / (q + scale_ref)
    wd_term = lr * weight_decay
    arg_plus = torch.clamp(-lr * u_total / (p_plus + scale_ref) - wd_term, min=-0.25, max=0.25)
    arg_minus = torch.clamp(lr * u_total / (p_minus + scale_ref) - wd_term, min=-0.25, max=0.25)

    eps_floor = 1e-5 * scale_ref
    p_plus_next = torch.clamp(p_plus * torch.exp(arg_plus), min=eps_floor)
    p_minus_next = torch.clamp(p_minus * torch.exp(arg_minus), min=eps_floor)

    # Decay shared null-space slack c = min(p_+, p_-) without shifting net weight (p_+ - p_-)
    if tension_decay > 0.0:
        c = torch.minimum(p_plus_next, p_minus_next)
        decay_frac = min(0.5, lr * tension_decay)
        delta_c = decay_frac * torch.clamp(c - eps_floor, min=0.0)
        p_plus_next = p_plus_next - delta_c
        p_minus_next = p_minus_next - delta_c

    p_data_next = p_plus_next - p_minus_next
    return p_plus_next, p_minus_next, p_data_next


@torch.compile(backend="inductor", options={"triton.cudagraphs": False})
def smooth_ngd_1d_step(
    p_fp32: torch.Tensor,
    u_grad: torch.Tensor,
    lr: float,
    weight_decay: float,
    gamma: float,
    delta: float,
    lambda_ngd: float,
    scale_ref: torch.Tensor,
) -> torch.Tensor:
    if weight_decay != 0.0:
        p_fp32 = p_fp32 * (1.0 - lr * weight_decay)
    if gamma > 0.0:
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
        u_grad = u_grad + force_ngd
    return p_fp32 - lr * u_grad


class UncollapsedKreinOptimizer(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        tension_decay: float = 0.5,
        slack_ratio: float = 1.0,
        gamma: float = 1e-4,
        delta: float = 0.1,
        lambda_ngd: float = 1.0,
        use_grms: bool = True,
        apply_to_1d: bool = False,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            tension_decay=tension_decay,
            slack_ratio=slack_ratio,
            gamma=gamma,
            delta=delta,
            lambda_ngd=lambda_ngd,
            use_grms=use_grms,
            apply_to_1d=apply_to_1d,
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
            eps = group["eps"]
            wd = group["weight_decay"]
            tension_decay = group["tension_decay"]
            slack_ratio = group["slack_ratio"]
            gamma = group["gamma"]
            delta = group["delta"]
            lambda_ngd = group["lambda_ngd"]
            use_grms = group["use_grms"]
            apply_to_1d = group["apply_to_1d"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad_fp32 = p.grad.to(torch.float32)
                state = self.state[p]
                use_split = apply_to_1d or (p.ndim >= 2)

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float32)
                    p_init = p.data.float()
                    rms_init = torch.sqrt(p_init.pow(2).mean()) if p.numel() > 1 else torch.abs(p_init).reshape(())
                    scale_ref = torch.clamp(torch.nan_to_num(rms_init, nan=1e-2), min=1e-2)
                    state["scale_ref"] = scale_ref

                    if use_split:
                        tau = slack_ratio * scale_ref
                        state["p_plus"] = torch.clamp(p_init, min=0.0) + tau
                        state["p_minus"] = torch.clamp(-p_init, min=0.0) + tau

                state["step"] += 1
                step_idx = state["step"]

                if use_grms:
                    nd = (-1, -2) if grad_fp32.ndim >= 2 else (-1,)
                    grad_fp32 = grad_fp32 * torch.rsqrt(grad_fp32.pow(2).mean(dim=nd, keepdim=True) + 1e-8)

                exp_avg = state["exp_avg"]
                exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                m_hat = exp_avg / (1.0 - (beta1 ** step_idx))

                exp_avg_sq = state["exp_avg_sq"]
                exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                v_hat = exp_avg_sq / (1.0 - (beta2 ** step_idx))

                u_grad = m_hat / (torch.sqrt(v_hat) + eps)

                if use_split:
                    p_plus_next, p_minus_next, p_data_next = uncollapsed_krein_step(
                        state["p_plus"],
                        state["p_minus"],
                        u_grad,
                        lr,
                        wd,
                        tension_decay,
                        gamma,
                        delta,
                        lambda_ngd,
                        state["scale_ref"],
                    )
                    state["p_plus"].copy_(p_plus_next)
                    state["p_minus"].copy_(p_minus_next)
                else:
                    p_data_next = smooth_ngd_1d_step(
                        p.data.float(),
                        u_grad,
                        lr,
                        wd,
                        gamma,
                        delta,
                        lambda_ngd,
                        state["scale_ref"],
                    )

                p.data.copy_(p_data_next.to(p.dtype))

        return loss