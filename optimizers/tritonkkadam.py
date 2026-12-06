import torch
import triton
import triton.language as tl


def _dtype_id(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise TypeError(f"Unsupported dtype for Triton kernel: {dtype}")


# =====================================================================
# Multi-Tensor & Batched Triton Kernels
# =====================================================================

@triton.jit
def _multi_non_kron_small_kernel(
    p_ptrs_ptr,
    grad_ptrs_ptr,
    m_ptrs_ptr,
    v_ptrs_ptr,
    sref_ptrs_ptr,
    numels_ptr,
    lr,
    beta1,
    beta2,
    inv_bc1,
    inv_bc2,
    eps,
    weight_decay,
    gamma,
    delta,
    lambda_ngd,
    P_DTYPE_ID: tl.constexpr,
    G_DTYPE_ID: tl.constexpr,
    USE_GRMS: tl.constexpr,
    USE_BETA1: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_GAMMA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0)
    numel = tl.load(numels_ptr + k)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    if G_DTYPE_ID == 0:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    elif G_DTYPE_ID == 1:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
    else:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float16))

    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if USE_GRMS:
        mean_sq = tl.sum(g * g, axis=0) / numel
        g = g * tl.rsqrt(mean_sq + 1e-8)

    if USE_BETA1:
        m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
        m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0)
        m_buf = beta1 * m_buf + (1.0 - beta1) * g
        tl.store(m_ptr + offs, m_buf, mask=mask)
        m_hat = m_buf * inv_bc1
    else:
        m_hat = g

    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    v_buf = tl.load(v_ptr + offs, mask=mask, other=0.0)
    v_buf = beta2 * v_buf + (1.0 - beta2) * (g * g)
    tl.store(v_ptr + offs, v_buf, mask=mask)

    d_half = tl.rsqrt(tl.sqrt(v_buf * inv_bc2) + eps)
    u_grad_precond = (m_hat * d_half) * d_half

    if P_DTYPE_ID == 0:
        p_ptr = tl.load(p_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    elif P_DTYPE_ID == 1:
        p_ptr = tl.load(p_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
    else:
        p_ptr = tl.load(p_ptrs_ptr + k).to(tl.pointer_type(tl.float16))

    p_raw = tl.load(p_ptr + offs, mask=mask, other=0.0)
    p_val = p_raw.to(tl.float32)
    if HAS_WD:
        p_val = p_val * (1.0 - lr * weight_decay)

    if HAS_GAMMA:
        sref_ptr = tl.load(sref_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
        scale_ref = tl.load(sref_ptr)
        R_t = 6.0 * scale_ref + 1e-6
        x = p_val / R_t
        s = tl.sqrt(x * x + delta)
        denom_psi = s + 1.0
        K_val = x / denom_psi
        K_prime = (delta + s) / (s * denom_psi * denom_psi * R_t)
        one_minus_k2 = 1.0 - K_val * K_val
        force_ngd = gamma * (K_val * K_prime * one_minus_k2) / (
            K_prime * K_prime + lambda_ngd * one_minus_k2 * one_minus_k2 + 1e-12
        )
        p_next = p_val - lr * (u_grad_precond + force_ngd)
    else:
        p_next = p_val - lr * u_grad_precond

    tl.store(p_ptr + offs, p_next.to(p_raw.dtype), mask=mask)


@triton.jit
def _sum_sq_reduce_kernel(
    x_ptr,
    out_sum_sq_ptr,
    inner_numel,
    BLOCK_SIZE: tl.constexpr,
):
    slice_id = tl.program_id(0)
    block_id = tl.program_id(1)
    offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < inner_numel
    x = tl.load(x_ptr + slice_id * inner_numel + offs, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(out_sum_sq_ptr + slice_id, tl.sum(x * x, axis=0))


@triton.jit
def _fused_non_kron_large_kernel(
    p_ptr,
    grad_ptr,
    exp_avg_ptr,
    exp_avg_sq_ptr,
    sum_sq_g_ptr,
    scale_ref_ptr,
    total_numel,
    inner_numel,
    lr,
    beta1,
    beta2,
    inv_bc1,
    inv_bc2,
    eps,
    weight_decay,
    gamma,
    delta,
    lambda_ngd,
    USE_GRMS: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
    USE_BETA1: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_GAMMA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_numel

    g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if USE_GRMS:
        if SINGLE_SLICE:
            sum_sq = tl.load(sum_sq_g_ptr)
        else:
            slice_id = offs // inner_numel
            sum_sq = tl.load(sum_sq_g_ptr + slice_id, mask=mask, other=0.0)
        g = g * tl.rsqrt(sum_sq / inner_numel + 1e-8)

    if USE_BETA1:
        m_buf = tl.load(exp_avg_ptr + offs, mask=mask, other=0.0)
        m_buf = beta1 * m_buf + (1.0 - beta1) * g
        tl.store(exp_avg_ptr + offs, m_buf, mask=mask)
        m_hat = m_buf * inv_bc1
    else:
        m_hat = g

    v_buf = tl.load(exp_avg_sq_ptr + offs, mask=mask, other=0.0)
    v_buf = beta2 * v_buf + (1.0 - beta2) * (g * g)
    tl.store(exp_avg_sq_ptr + offs, v_buf, mask=mask)

    d_half = tl.rsqrt(tl.sqrt(v_buf * inv_bc2) + eps)
    u_grad_precond = (m_hat * d_half) * d_half

    p_raw = tl.load(p_ptr + offs, mask=mask, other=0.0)
    p_val = p_raw.to(tl.float32)
    if HAS_WD:
        p_val = p_val * (1.0 - lr * weight_decay)

    if HAS_GAMMA:
        scale_ref = tl.load(scale_ref_ptr)
        R_t = 6.0 * scale_ref + 1e-6
        x = p_val / R_t
        s = tl.sqrt(x * x + delta)
        denom_psi = s + 1.0
        K_val = x / denom_psi
        K_prime = (delta + s) / (s * denom_psi * denom_psi * R_t)
        one_minus_k2 = 1.0 - K_val * K_val
        force_ngd = gamma * (K_val * K_prime * one_minus_k2) / (
            K_prime * K_prime + lambda_ngd * one_minus_k2 * one_minus_k2 + 1e-12
        )
        p_next = p_val - lr * (u_grad_precond + force_ngd)
    else:
        p_next = p_val - lr * u_grad_precond

    tl.store(p_ptr + offs, p_next.to(p_raw.dtype), mask=mask)


@triton.jit
def _sum_sq_reduce_batched_kernel(
    grad_ptrs_ptr,
    out_sum_sq_ptr,
    inner_numel,
    outer,
    G_DTYPE_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    ko = tl.program_id(0)
    k = ko // outer
    slice_id = ko % outer
    block_id = tl.program_id(1)
    offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < inner_numel

    if G_DTYPE_ID == 0:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    elif G_DTYPE_ID == 1:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
    else:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float16))

    g = tl.load(g_ptr + slice_id * inner_numel + offs, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(out_sum_sq_ptr + ko, tl.sum(g * g, axis=0))


@triton.jit
def _kron_stage1_batched_kernel(
    grad_ptrs_ptr,
    m_ptrs_ptr,
    v_ptrs_ptr,
    g_3d_ptr,
    sum_sq_g_ptr,
    norm_sq_g_ptr,
    mn,
    inner_numel,
    outer,
    beta1,
    beta2,
    inv_bc1,
    inv_bc2,
    eps,
    G_DTYPE_ID: tl.constexpr,
    USE_GRMS: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
    USE_BETA1: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    if G_DTYPE_ID == 0:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    elif G_DTYPE_ID == 1:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
    else:
        g_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float16))

    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if USE_GRMS:
        if SINGLE_SLICE:
            sum_sq = tl.load(sum_sq_g_ptr + k)
        else:
            slice_id = offs // inner_numel
            sum_sq = tl.load(sum_sq_g_ptr + k * outer + slice_id, mask=mask, other=0.0)
        g = g * tl.rsqrt(sum_sq / inner_numel + 1e-8)

    if USE_BETA1:
        m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
        m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0)
        m_buf = beta1 * m_buf + (1.0 - beta1) * g
        tl.store(m_ptr + offs, m_buf, mask=mask)
        m_hat = m_buf * inv_bc1
    else:
        m_hat = g

    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    v_buf = tl.load(v_ptr + offs, mask=mask, other=0.0)
    v_buf = beta2 * v_buf + (1.0 - beta2) * (g * g)
    tl.store(v_ptr + offs, v_buf, mask=mask)

    d_half = tl.rsqrt(tl.sqrt(v_buf * inv_bc2) + eps)
    g_drive = tl.where(mask, m_hat * d_half, 0.0)
    tl.store(g_3d_ptr + k * mn + offs, g_drive, mask=mask)
    tl.atomic_add(norm_sq_g_ptr + k, tl.sum(g_drive * g_drive, axis=0))


@triton.jit
def _sum_sq_scalar_batched_kernel(
    x_3d_ptr,
    out_ptr,
    mn,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn
    x = tl.load(x_3d_ptr + k * mn + offs, mask=mask, other=0.0)
    tl.atomic_add(out_ptr + k, tl.sum(x * x, axis=0))


@triton.jit
def _kron_stage3_batched_kernel(
    p_ptrs_ptr,
    u_kron_3d_ptr,
    v_ptrs_ptr,
    norm_sq_g_ptr,
    norm_sq_u_ptr,
    sref_ptrs_ptr,
    mn,
    lr,
    inv_bc2,
    eps,
    weight_decay,
    gamma,
    delta,
    lambda_ngd,
    P_DTYPE_ID: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_GAMMA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    norm_g = tl.sqrt(tl.maximum(tl.load(norm_sq_g_ptr + k), 0.0))
    norm_u = tl.sqrt(tl.maximum(tl.load(norm_sq_u_ptr + k), 0.0))
    scale = norm_g / (norm_u + 1e-8)

    u_kron = tl.load(u_kron_3d_ptr + k * mn + offs, mask=mask, other=0.0)
    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    v_buf = tl.load(v_ptr + offs, mask=mask, other=0.0)
    d_half = tl.rsqrt(tl.sqrt(v_buf * inv_bc2) + eps)
    u_grad_precond = (u_kron * scale) * d_half

    if P_DTYPE_ID == 0:
        p_ptr = tl.load(p_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    elif P_DTYPE_ID == 1:
        p_ptr = tl.load(p_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
    else:
        p_ptr = tl.load(p_ptrs_ptr + k).to(tl.pointer_type(tl.float16))

    p_raw = tl.load(p_ptr + offs, mask=mask, other=0.0)
    p_val = p_raw.to(tl.float32)
    if HAS_WD:
        p_val = p_val * (1.0 - lr * weight_decay)

    if HAS_GAMMA:
        sref_ptr = tl.load(sref_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
        scale_ref = tl.load(sref_ptr)
        R_t = 6.0 * scale_ref + 1e-6
        x = p_val / R_t
        s = tl.sqrt(x * x + delta)
        denom_psi = s + 1.0
        K_val = x / denom_psi
        K_prime = (delta + s) / (s * denom_psi * denom_psi * R_t)
        one_minus_k2 = 1.0 - K_val * K_val
        force_ngd = gamma * (K_val * K_prime * one_minus_k2) / (
            K_prime * K_prime + lambda_ngd * one_minus_k2 * one_minus_k2 + 1e-12
        )
        p_next = p_val - lr * (u_grad_precond + force_ngd)
    else:
        p_next = p_val - lr * u_grad_precond

    tl.store(p_ptr + offs, p_next.to(p_raw.dtype), mask=mask)


@triton.jit
def _cov_stats_batched_kernel(
    cov_ema_ptr,
    stats_ptr,
    d,
    dd,
    inv_bias_corr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < dd

    val = tl.load(cov_ema_ptr + k * dd + offs, mask=mask, other=0.0) * inv_bias_corr
    sum_sq = tl.sum(val * val, axis=0)
    is_diag = mask & ((offs % (d + 1)) == 0)
    diag_sum = tl.sum(tl.where(is_diag, val, 0.0), axis=0)

    tl.atomic_add(stats_ptr + k * 2 + 0, sum_sq)
    tl.atomic_add(stats_ptr + k * 2 + 1, diag_sum)


@triton.jit
def _cov_init_b_y1_batched_kernel(
    cov_ema_ptr,
    stats_ptr,
    B_ptr,
    Y_ptr,
    d,
    dd,
    inv_bias_corr,
    damping,
    COMPUTE_Y1: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < dd

    sum_sq = tl.load(stats_ptr + k * 2 + 0)
    tr = tl.load(stats_ptr + k * 2 + 1)
    mean_eig = tl.maximum(tr / d, 1e-8)
    reg = damping * mean_eig
    norm_sq_reg = tl.maximum(sum_sq + 2.0 * reg * tr + (d * 1.0) * (reg * reg), 0.0)
    s = tl.maximum(tl.sqrt(norm_sq_reg), 1e-8)
    inv_s = 1.0 / s

    base = k * dd
    val = tl.load(cov_ema_ptr + base + offs, mask=mask, other=0.0) * inv_bias_corr
    is_diag = (offs % (d + 1)) == 0
    cov_reg = tl.where(is_diag, val + reg, val)
    b_val = cov_reg * inv_s
    tl.store(B_ptr + base + offs, b_val, mask=mask)

    if COMPUTE_Y1:
        y1_val = tl.where(is_diag, 1.25 - 0.25 * b_val, -0.25 * b_val)
    else:
        y1_val = tl.where(is_diag, 1.0, 0.0)
    tl.store(Y_ptr + base + offs, y1_val, mask=mask)


@triton.jit
def _shampoo_finalize_batched_kernel(
    Y_ptr,
    stats_ptr,
    W_out_ptr,
    d,
    dd,
    damping,
    alpha,
    TILE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1)
    pid_c = tl.program_id(2)
    r = pid_r * TILE + tl.arange(0, TILE)[:, None]
    c = pid_c * TILE + tl.arange(0, TILE)[None, :]
    mask = (r < d) & (c < d)

    sum_sq = tl.load(stats_ptr + k * 2 + 0)
    tr = tl.load(stats_ptr + k * 2 + 1)
    mean_eig = tl.maximum(tr / d, 1e-8)
    reg = damping * mean_eig
    norm_sq_reg = tl.maximum(sum_sq + 2.0 * reg * tr + (d * 1.0) * (reg * reg), 0.0)
    s = tl.maximum(tl.sqrt(norm_sq_reg), 1e-8)
    inv_s_quarter = tl.rsqrt(tl.sqrt(s))

    base = k * dd
    y_rc = tl.load(Y_ptr + base + r * d + c, mask=mask, other=0.0)
    y_cr = tl.load(Y_ptr + base + c * d + r, mask=mask, other=0.0)
    w_hard = 0.5 * inv_s_quarter * (y_rc + y_cr)
    w_out = tl.where(r == c, alpha * w_hard + (1.0 - alpha), alpha * w_hard)
    tl.store(W_out_ptr + base + r * d + c, w_out, mask=mask)


# =====================================================================
# Helpers & Optimizer
# =====================================================================

def _compute_shampoo_ngd_batched(
    cov_ema_batched: torch.Tensor,
    inv_bias_corr: float,
    damping: float,
    steps: int,
    alpha: float,
    out_batched: torch.Tensor,
    stats_buf: torch.Tensor,
    ns_buf: torch.Tensor,
) -> torch.Tensor:
    K_total, d, _ = cov_ema_batched.shape
    dd = d * d
    BLOCK = 1024
    TILE = 32
    # Cap NS workspace usage at ~128 MB (32M floats) via K chunking
    max_chunk = max(1, (32 * 1024 * 1024) // max(1, 5 * dd))
    chunk_k = min(K_total, max_chunk)

    for start in range(0, K_total, chunk_k):
        end = min(start + chunk_k, K_total)
        Kc = end - start
        cov_c = cov_ema_batched[start:end]
        out_c = out_batched[start:end]
        stats_c = stats_buf[: Kc * 2].view(Kc, 2)
        stats_c.zero_()

        grid_1d = (Kc, triton.cdiv(dd, BLOCK))
        _cov_stats_batched_kernel[grid_1d](
            cov_c, stats_c, d, dd, inv_bias_corr, BLOCK_SIZE=BLOCK, num_warps=8
        )

        kdd = Kc * dd
        B = ns_buf[0:kdd].view(Kc, d, d)
        Y = ns_buf[kdd : 2 * kdd].view(Kc, d, d)
        Y2 = ns_buf[2 * kdd : 3 * kdd].view(Kc, d, d)
        Y4 = ns_buf[3 * kdd : 4 * kdd].view(Kc, d, d)
        Y_next = ns_buf[4 * kdd : 5 * kdd].view(Kc, d, d)

        _cov_init_b_y1_batched_kernel[grid_1d](
            cov_c,
            stats_c,
            B,
            Y,
            d,
            dd,
            inv_bias_corr,
            damping,
            COMPUTE_Y1=(steps > 0),
            BLOCK_SIZE=BLOCK,
            num_warps=8,
        )

        for _ in range(max(steps - 1, 0)):
            torch.bmm(Y, Y, out=Y2)
            torch.bmm(Y2, Y2, out=Y4)
            torch.bmm(Y4, B, out=Y2)
            torch.baddbmm(Y, Y, Y2, beta=1.25, alpha=-0.25, out=Y_next)
            Y, Y_next = Y_next, Y

        grid_3d = (Kc, triton.cdiv(d, TILE), triton.cdiv(d, TILE))
        _shampoo_finalize_batched_kernel[grid_3d](
            Y, stats_c, out_c, d, dd, damping, alpha, TILE=TILE, num_warps=8
        )

    return out_batched


def compute_shampoo_ngd_matrix(
    Cov: torch.Tensor,
    damping: float = 1e-2,
    steps: int = 5,
    alpha: float = 1.0,
) -> torch.Tensor:
    d = Cov.shape[0]
    if Cov.is_cuda and Cov.dtype == torch.float32:
        Cov_c = (Cov if Cov.is_contiguous() else Cov.contiguous()).unsqueeze(0)
        out = torch.empty((1, d, d), device=Cov.device, dtype=torch.float32)
        stats_buf = torch.empty(2, device=Cov.device, dtype=torch.float32)
        ns_buf = torch.empty(5 * d * d, device=Cov.device, dtype=torch.float32)
        _compute_shampoo_ngd_batched(Cov_c, 1.0, damping, steps, alpha, out, stats_buf, ns_buf)
        return out[0]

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


class _PtrTable:
    """Caches device pointer arrays and syncs only changed gradient pointers."""

    def __init__(self, device: torch.device, params, states):
        K = len(params)
        self.device = device
        self.K = K
        self.params = params
        self.states = states

        self.p_ptrs_list = [p.data_ptr() for p in params]
        self.m_ptrs_list = [s["exp_avg"].data_ptr() for s in states]
        self.v_ptrs_list = [s["exp_avg_sq"].data_ptr() for s in states]
        self.sref_ptrs_list = [s["scale_ref"].data_ptr() for s in states]
        self.numels_list = [p.numel() for p in params]

        self.p_ptrs = torch.tensor(self.p_ptrs_list, dtype=torch.int64, device=device)
        self.m_ptrs = torch.tensor(self.m_ptrs_list, dtype=torch.int64, device=device)
        self.v_ptrs = torch.tensor(self.v_ptrs_list, dtype=torch.int64, device=device)
        self.sref_ptrs = torch.tensor(self.sref_ptrs_list, dtype=torch.int64, device=device)
        self.numels = torch.tensor(self.numels_list, dtype=torch.int64, device=device)

        self.grad_ptrs_cpu = torch.empty(K, dtype=torch.int64, pin_memory=True)
        self.grad_ptrs_gpu = torch.empty(K, dtype=torch.int64, device=device)
        self.last_grad_ptrs = [0] * K

    def matches(self, params, states) -> bool:
        if len(params) != self.K:
            return False
        for i in range(self.K):
            if (
                params[i].data_ptr() != self.p_ptrs_list[i]
                or states[i]["exp_avg"].data_ptr() != self.m_ptrs_list[i]
                or states[i]["exp_avg_sq"].data_ptr() != self.v_ptrs_list[i]
                or states[i]["scale_ref"].data_ptr() != self.sref_ptrs_list[i]
            ):
                return False
        return True

    def sync_grads(self, grads) -> torch.Tensor:
        changed = False
        last = self.last_grad_ptrs
        cpu_buf = self.grad_ptrs_cpu
        for i in range(self.K):
            ptr = grads[i].data_ptr()
            if ptr != last[i]:
                last[i] = ptr
                cpu_buf[i] = ptr
                changed = True
        if changed:
            self.grad_ptrs_gpu.copy_(cpu_buf, non_blocking=True)
        return self.grad_ptrs_gpu


class _KronBucket(_PtrTable):
    """Batched state backing + pointer table for Kron tensors sharing (m, n, inner_numel)."""

    def __init__(self, device: torch.device, params, states, m: int, n: int):
        super().__init__(device, params, states)
        K = self.K
        self.m = m
        self.n = n

        self.L_ema = torch.zeros((K, m, m), device=device, dtype=torch.float32)
        self.R_ema = torch.zeros((K, n, n), device=device, dtype=torch.float32)
        self.W_L = torch.empty((K, m, m), device=device, dtype=torch.float32)
        self.W_R = torch.empty((K, n, n), device=device, dtype=torch.float32)

        self.sync_state_views(states)

    def sync_state_views(self, states):
        for k, s in enumerate(states):
            if s["L_ema"] is None:
                s["L_ema"] = self.L_ema[k]
                s["R_ema"] = self.R_ema[k]
            elif s["L_ema"].data_ptr() != self.L_ema[k].data_ptr():
                self.L_ema[k].copy_(s["L_ema"])
                self.R_ema[k].copy_(s["R_ema"])
                s["L_ema"] = self.L_ema[k]
                s["R_ema"] = self.R_ema[k]

            if s["W_L"] is not None and s["W_L"].data_ptr() != self.W_L[k].data_ptr():
                self.W_L[k].copy_(s["W_L"])
                self.W_R[k].copy_(s["W_R"])
                s["W_L"] = self.W_L[k]
                s["W_R"] = self.W_R[k]

    def bind_w_views(self, states):
        for k, s in enumerate(states):
            s["W_L"] = self.W_L[k]
            s["W_R"] = self.W_R[k]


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
        self._workspaces = {}
        self._small_tables = {}
        self._kron_buckets = {}

    def _get_workspace(self, device: torch.device, need_scalars: int, need_kron: int, need_stats: int, need_ns: int):
        ws = self._workspaces.get(device)
        if ws is None:
            ws = {
                "scalar_buf": torch.empty(max(16, need_scalars), device=device, dtype=torch.float32),
                "kron_buf": torch.empty(max(1, need_kron), device=device, dtype=torch.float32),
                "stats_buf": torch.empty(max(2, need_stats), device=device, dtype=torch.float32),
                "ns_buf": torch.empty(max(1, need_ns), device=device, dtype=torch.float32),
            }
            self._workspaces[device] = ws
            return ws

        if ws["scalar_buf"].numel() < need_scalars:
            ws["scalar_buf"] = torch.empty(need_scalars, device=device, dtype=torch.float32)
        if ws["kron_buf"].numel() < need_kron:
            ws["kron_buf"] = torch.empty(need_kron, device=device, dtype=torch.float32)
        if ws["stats_buf"].numel() < need_stats:
            ws["stats_buf"] = torch.empty(need_stats, device=device, dtype=torch.float32)
        if ws["ns_buf"].numel() < need_ns:
            ws["ns_buf"] = torch.empty(need_ns, device=device, dtype=torch.float32)
        return ws

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        BLOCK_LARGE = 1024

        for group_idx, group in enumerate(self.param_groups):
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

            use_beta1 = beta1 > 0.0
            has_wd = weight_decay != 0.0
            has_gamma = gamma > 0.0

            small_groups = {}   # (device, p_dtype, g_dtype, step_idx) -> (params, grads, states)
            kron_groups = {}    # (device, m, n, inner_numel, p_dtype, g_dtype) -> (params, grads, states)
            large_non_kron = [] # list of (p, grad, state, total_numel, inner_numel)

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                total_numel = p.numel()
                is_multidim = p.ndim >= 2
                m, n = (p.shape[0], total_numel // p.shape[0]) if is_multidim else (total_numel, 1)

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                    state["L_ema"] = None
                    state["R_ema"] = None
                    state["W_L"] = None
                    state["W_R"] = None

                    p_init = p.detach().float()
                    rms_init = (
                        torch.sqrt(p_init.pow(2).mean())
                        if total_numel > 1
                        else torch.abs(p_init).reshape(())
                    )
                    state["scale_ref"] = torch.clamp(torch.nan_to_num(rms_init, nan=1e-2), min=1e-2)

                state["step"] += 1
                step_idx = state["step"]

                if not p.is_cuda:
                    self._step_cpu_fallback(p, state, group, step_idx, is_multidim, m, n)
                    continue

                grad = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                if not p.is_contiguous():
                    # Rare non-contiguous parameter: process safely via CPU/single fallback
                    self._step_noncontig_cuda(p, grad, state, group, step_idx, is_multidim, m, n)
                    continue

                inner_numel = (p.shape[-2] * p.shape[-1]) if p.ndim >= 2 else total_numel
                outer = total_numel // inner_numel
                is_kron = use_kron_ngd and is_multidim and m <= max_kron_dim and n <= max_kron_dim

                if is_kron:
                    key = (p.device, m, n, inner_numel, p.dtype, grad.dtype)
                    bucket = kron_groups.get(key)
                    if bucket is None:
                        bucket = ([], [], [])
                        kron_groups[key] = bucket
                    bucket[0].append(p)
                    bucket[1].append(grad)
                    bucket[2].append(state)
                elif outer == 1 and total_numel <= 4096:
                    key = (p.device, p.dtype, grad.dtype, step_idx)
                    bucket = small_groups.get(key)
                    if bucket is None:
                        bucket = ([], [], [])
                        small_groups[key] = bucket
                    bucket[0].append(p)
                    bucket[1].append(grad)
                    bucket[2].append(state)
                else:
                    large_non_kron.append((p, grad, state, total_numel, inner_numel, outer))

            # 1) Multi-tensor fused launch for all small non-Kron tensors
            for (device, p_dtype, g_dtype, step_idx), (params, grads, states) in small_groups.items():
                tkey = (group_idx, device, p_dtype, g_dtype)
                table = self._small_tables.get(tkey)
                if table is None or not table.matches(params, states):
                    table = _PtrTable(device, params, states)
                    self._small_tables[tkey] = table

                grad_ptrs = table.sync_grads(grads)
                max_numel = max(table.numels_list)
                block_small = max(16, triton.next_power_of_2(max_numel))
                warps = 2 if block_small <= 128 else (4 if block_small <= 512 else 8)
                inv_bc1 = (1.0 / (1.0 - (beta1 ** step_idx))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step_idx))

                _multi_non_kron_small_kernel[(table.K,)](
                    table.p_ptrs,
                    grad_ptrs,
                    table.m_ptrs,
                    table.v_ptrs,
                    table.sref_ptrs,
                    table.numels,
                    lr,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    weight_decay,
                    gamma,
                    delta,
                    lambda_ngd,
                    P_DTYPE_ID=_dtype_id(p_dtype),
                    G_DTYPE_ID=_dtype_id(g_dtype),
                    USE_GRMS=use_grms,
                    USE_BETA1=use_beta1,
                    HAS_WD=has_wd,
                    HAS_GAMMA=has_gamma,
                    BLOCK_SIZE=block_small,
                    num_warps=warps,
                )

            # 2) Large non-Kron tensors (e.g. wte, wpe)
            for p, grad, state, total_numel, inner_numel, outer in large_non_kron:
                step_idx = state["step"]
                inv_bc1 = (1.0 / (1.0 - (beta1 ** step_idx))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step_idx))
                ws = self._get_workspace(p.device, outer, 0, 0, 0)
                sum_sq_g_buf = ws["scalar_buf"][:outer]
                if use_grms:
                    sum_sq_g_buf.zero_()
                    _sum_sq_reduce_kernel[(outer, triton.cdiv(inner_numel, BLOCK_LARGE))](
                        grad, sum_sq_g_buf, inner_numel, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                    )
                _fused_non_kron_large_kernel[(triton.cdiv(total_numel, BLOCK_LARGE),)](
                    p.detach(),
                    grad,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    sum_sq_g_buf,
                    state["scale_ref"],
                    total_numel,
                    inner_numel,
                    lr,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    weight_decay,
                    gamma,
                    delta,
                    lambda_ngd,
                    USE_GRMS=use_grms,
                    SINGLE_SLICE=(outer == 1),
                    USE_BETA1=use_beta1,
                    HAS_WD=has_wd,
                    HAS_GAMMA=has_gamma,
                    BLOCK_SIZE=BLOCK_LARGE,
                    num_warps=8,
                )

            # 3) Shape-bucketed batched Kronecker + batched Newton-Schulz
            for (device, m, n, inner_numel, p_dtype, g_dtype), (params, grads, states) in kron_groups.items():
                bkey = (group_idx, device, m, n, inner_numel, p_dtype, g_dtype)
                bucket = self._kron_buckets.get(bkey)
                if bucket is None or not bucket.matches(params, states):
                    bucket = _KronBucket(device, params, states, m, n)
                    self._kron_buckets[bkey] = bucket
                else:
                    bucket.sync_state_views(states)

                K = bucket.K
                mn = m * n
                outer = mn // inner_numel
                single_slice = outer == 1
                grad_ptrs = bucket.sync_grads(grads)

                step0 = states[0]["step"]
                same_step = all(s["step"] == step0 for s in states)
                if not same_step:
                    # Fallback cleanly if layers have divergent step counts
                    for p, grad, state in zip(params, grads, states):
                        self._step_noncontig_cuda(p, grad, state, group, state["step"], True, m, n)
                    continue

                inv_bc1 = (1.0 / (1.0 - (beta1 ** step0))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step0))

                any_w_none = any(s["W_L"] is None for s in states)
                need_kron_update = any_w_none or (step0 % kron_freq == 0)

                max_d = max(m, n) if need_kron_update else 0
                dd_max = max_d * max_d
                max_chunk = max(1, (32 * 1024 * 1024) // max(1, 5 * dd_max)) if need_kron_update else 0
                ns_chunk_k = min(K, max_chunk) if need_kron_update else 0

                need_scalars = K * outer + 2 * K
                need_kron = 3 * K * mn
                need_stats = 2 * ns_chunk_k
                need_ns = 5 * ns_chunk_k * dd_max

                ws = self._get_workspace(device, need_scalars, need_kron, need_stats, need_ns)
                scalar_slice = ws["scalar_buf"][:need_scalars]
                scalar_slice.zero_()

                sum_sq_g_buf = scalar_slice[: K * outer]
                norm_sq_g_buf = scalar_slice[K * outer : K * outer + K]
                norm_sq_u_buf = scalar_slice[K * outer + K : need_scalars]

                g_d_id = _dtype_id(g_dtype)
                p_d_id = _dtype_id(p_dtype)

                if use_grms:
                    _sum_sq_reduce_batched_kernel[(K * outer, triton.cdiv(inner_numel, BLOCK_LARGE))](
                        grad_ptrs,
                        sum_sq_g_buf,
                        inner_numel,
                        outer,
                        G_DTYPE_ID=g_d_id,
                        BLOCK_SIZE=BLOCK_LARGE,
                        num_warps=8,
                    )

                kron_buf = ws["kron_buf"]
                g_3d = kron_buf[0 : K * mn].view(K, m, n)
                tmp_3d = kron_buf[K * mn : 2 * K * mn].view(K, m, n)
                u_kron_3d = kron_buf[2 * K * mn : 3 * K * mn].view(K, m, n)

                grid_2d = (K, triton.cdiv(mn, BLOCK_LARGE))
                _kron_stage1_batched_kernel[grid_2d](
                    grad_ptrs,
                    bucket.m_ptrs,
                    bucket.v_ptrs,
                    g_3d,
                    sum_sq_g_buf,
                    norm_sq_g_buf,
                    mn,
                    inner_numel,
                    outer,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    G_DTYPE_ID=g_d_id,
                    USE_GRMS=use_grms,
                    SINGLE_SLICE=single_slice,
                    USE_BETA1=use_beta1,
                    BLOCK_SIZE=BLOCK_LARGE,
                    num_warps=8,
                )

                one_minus_beta_cov = 1.0 - beta_cov
                bucket.L_ema.baddbmm_(g_3d, g_3d.transpose(1, 2), beta=beta_cov, alpha=one_minus_beta_cov / n)
                bucket.R_ema.baddbmm_(g_3d.transpose(1, 2), g_3d, beta=beta_cov, alpha=one_minus_beta_cov / m)

                if need_kron_update:
                    inv_bc_cov = 1.0 / (1.0 - (beta_cov ** step0))
                    _compute_shampoo_ngd_batched(
                        bucket.L_ema,
                        inv_bc_cov,
                        damping,
                        steps_ns,
                        alpha,
                        bucket.W_L,
                        ws["stats_buf"],
                        ws["ns_buf"],
                    )
                    _compute_shampoo_ngd_batched(
                        bucket.R_ema,
                        inv_bc_cov,
                        damping,
                        steps_ns,
                        alpha,
                        bucket.W_R,
                        ws["stats_buf"],
                        ws["ns_buf"],
                    )
                    if any_w_none:
                        bucket.bind_w_views(states)

                torch.bmm(g_3d, bucket.W_R, out=tmp_3d)
                torch.bmm(bucket.W_L, tmp_3d, out=u_kron_3d)

                _sum_sq_scalar_batched_kernel[grid_2d](
                    u_kron_3d, norm_sq_u_buf, mn, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                )

                _kron_stage3_batched_kernel[grid_2d](
                    bucket.p_ptrs,
                    u_kron_3d,
                    bucket.v_ptrs,
                    norm_sq_g_buf,
                    norm_sq_u_buf,
                    bucket.sref_ptrs,
                    mn,
                    lr,
                    inv_bc2,
                    eps,
                    weight_decay,
                    gamma,
                    delta,
                    lambda_ngd,
                    P_DTYPE_ID=p_d_id,
                    HAS_WD=has_wd,
                    HAS_GAMMA=has_gamma,
                    BLOCK_SIZE=BLOCK_LARGE,
                    num_warps=8,
                )

        return loss

    def _step_noncontig_cuda(self, p, grad, state, group, step_idx, is_multidim, m, n):
        p_work = p.detach().contiguous()
        p_orig = p.detach()
        tmp_p = p_work
        # Reuse CPU fallback math on CUDA tensor for rare non-contiguous / divergent-step params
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

        grad_fp32 = grad.to(torch.float32)
        p_fp32 = tmp_p.float()
        if weight_decay != 0.0:
            p_fp32.mul_(1.0 - lr * weight_decay)
        if use_grms:
            nd = (-1, -2) if grad_fp32.ndim >= 2 else (-1,)
            grad_fp32 = grad_fp32 * torch.rsqrt(grad_fp32.pow(2).mean(dim=nd, keepdim=True) + 1e-8)
        if beta1 > 0.0:
            state["exp_avg"].mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
            m_hat = state["exp_avg"] / (1.0 - (beta1 ** step_idx))
        else:
            m_hat = grad_fp32
        state["exp_avg_sq"].mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
        v_hat = state["exp_avg_sq"] / (1.0 - (beta2 ** step_idx))
        d_half = (torch.sqrt(v_hat) + eps).rsqrt()
        g_drive = m_hat * d_half

        if use_kron_ngd and is_multidim and m <= max_kron_dim and n <= max_kron_dim:
            g_2d = g_drive.view(m, n)
            if state["L_ema"] is None:
                state["L_ema"] = torch.zeros((m, m), device=p.device, dtype=torch.float32)
                state["R_ema"] = torch.zeros((n, n), device=p.device, dtype=torch.float32)
            state["L_ema"].addmm_(g_2d, g_2d.T, beta=beta_cov, alpha=(1.0 - beta_cov) / n)
            state["R_ema"].addmm_(g_2d.T, g_2d, beta=beta_cov, alpha=(1.0 - beta_cov) / m)
            if state["W_L"] is None or step_idx % kron_freq == 0:
                bias_corr_cov = 1.0 - (beta_cov ** step_idx)
                state["W_L"] = compute_shampoo_ngd_matrix(
                    state["L_ema"] / bias_corr_cov, damping=damping, steps=steps_ns, alpha=alpha
                )
                state["W_R"] = compute_shampoo_ngd_matrix(
                    state["R_ema"] / bias_corr_cov, damping=damping, steps=steps_ns, alpha=alpha
                )
            u_kron_2d = torch.matmul(state["W_L"], torch.matmul(g_2d, state["W_R"]))
            scale = g_2d.norm() / (u_kron_2d.norm() + 1e-8)
            u_grad_precond = (u_kron_2d * scale).view_as(p) * d_half
        else:
            u_grad_precond = g_drive * d_half

        if gamma > 0.0:
            p_data_next = lean_entropic_ngd_step(
                p_fp32, u_grad_precond, lr, gamma, delta, lambda_ngd, state["scale_ref"]
            )
        else:
            p_data_next = p_fp32 - lr * u_grad_precond
        p_orig.copy_(p_data_next.to(p.dtype))

    def _step_cpu_fallback(self, p, state, group, step_idx, is_multidim, m, n):
        self._step_noncontig_cuda(p, p.grad, state, group, step_idx, is_multidim, m, n)