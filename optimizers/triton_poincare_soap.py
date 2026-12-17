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

    u_grad_precond = m_hat / (tl.sqrt(v_buf * inv_bc2) + eps)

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
    block_id = tl.program_id(0).to(tl.int64)
    slice_id = tl.program_id(1).to(tl.int64)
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
    pid = tl.program_id(0).to(tl.int64)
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

    u_grad_precond = m_hat / (tl.sqrt(v_buf * inv_bc2) + eps)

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
    ko = tl.program_id(0).to(tl.int64)
    k = ko // outer
    slice_id = ko % outer
    block_id = tl.program_id(1).to(tl.int64)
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


# =====================================================================
# SOAP Batched Triton Kernels
# =====================================================================

@triton.jit
def _soap_stage1_batched_kernel(
    grad_ptrs_ptr,
    m_ptrs_ptr,
    g_3d_ptr,
    m_3d_ptr,
    sum_sq_g_ptr,
    mn,
    inner_numel,
    outer,
    beta1,
    inv_bc1,
    G_DTYPE_ID: tl.constexpr,
    USE_GRMS: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
    USE_BETA1: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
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

    tl.store(g_3d_ptr + k * mn + offs, g, mask=mask)

    if USE_BETA1:
        m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
        m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0)
        m_buf = beta1 * m_buf + (1.0 - beta1) * g
        tl.store(m_ptr + offs, m_buf, mask=mask)
        m_hat = m_buf * inv_bc1
        tl.store(m_3d_ptr + k * mn + offs, m_hat, mask=mask)


@triton.jit
def _cov_prepare_lhat_and_trace_kernel(
    cov_ema_ptr,
    lhat_out_ptr,
    tr_out_ptr,
    d,
    dd,
    inv_bias_corr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < dd

    base = k * dd
    val = tl.load(cov_ema_ptr + base + offs, mask=mask, other=0.0) * inv_bias_corr
    tl.store(lhat_out_ptr + base + offs, val, mask=mask)

    is_diag = mask & ((offs % (d + 1)) == 0)
    if tl.sum(is_diag.to(tl.int32), axis=0) > 0:
        diag_sum = tl.sum(tl.where(is_diag, val, 0.0), axis=0)
        tl.atomic_add(tr_out_ptr + k, diag_sum)


@triton.jit
def _add_reg_diag_batched_kernel(
    mat_ptr,
    tr_ptr,
    d,
    dd,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < d

    tr = tl.load(tr_ptr + k)
    mean_eig = tl.maximum(tr / d, 1e-12)
    reg = 1e-6 * mean_eig

    diag_offs = k * dd + idx * (d + 1)
    val = tl.load(mat_ptr + diag_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + diag_offs, val + reg, mask=mask)


@triton.jit
def _col_dot_batched_kernel(
    A_ptr,
    B_ptr,
    out_ptr,
    d,
    dd,
    TILE_R: tl.constexpr,
    TILE_C: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    c = pid_c * TILE_C + tl.arange(0, TILE_C)
    c_mask = c < d

    acc = tl.zeros([TILE_C], dtype=tl.float32)
    base = k * dd
    for r0 in range(0, d, TILE_R):
        r = r0 + tl.arange(0, TILE_R)[:, None]
        mask = (r < d) & c_mask[None, :]
        idx = base + r * d + c[None, :]
        a = tl.load(A_ptr + idx, mask=mask, other=0.0)
        b = tl.load(B_ptr + idx, mask=mask, other=0.0)
        acc += tl.sum(a * b, axis=0)

    tl.store(out_ptr + k * d + c, acc, mask=c_mask)


@triton.jit
def _permute_q_batched_kernel(
    Q_in_ptr,
    sort_idx_ptr,
    Q_out_ptr,
    d,
    dd,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < dd

    r = offs // d
    c = offs % d
    src_c = tl.load(sort_idx_ptr + k * d + c, mask=mask, other=0)
    val = tl.load(Q_in_ptr + k * dd + r * d + src_c, mask=mask, other=0.0)
    tl.store(Q_out_ptr + k * dd + offs, val, mask=mask)


@triton.jit
def _apply_qr_signs_batched_kernel(
    Q_new_ptr,
    R_qr_ptr,
    Q_out_ptr,
    d,
    dd,
    stride_qb,
    stride_qr,
    stride_qc,
    stride_rb,
    stride_rr,
    stride_rc,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < dd

    r = offs // d
    c = offs % d
    r_diag = tl.load(R_qr_ptr + k * stride_rb + c * (stride_rr + stride_rc), mask=mask, other=0.0)
    sign = tl.where(r_diag >= 0.0, 1.0, -1.0)
    q_val = tl.load(Q_new_ptr + k * stride_qb + r * stride_qr + c * stride_qc, mask=mask, other=0.0)
    tl.store(Q_out_ptr + k * dd + offs, q_val * sign, mask=mask)


@triton.jit
def _soap_permute_v_gather_kernel(
    v_ptrs_ptr,
    idx_L_ptr,
    idx_R_ptr,
    out_3d_ptr,
    m,
    n,
    mn,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    r = offs // n
    c = offs % n
    src_r = tl.load(idx_L_ptr + k * m + r, mask=mask, other=0)
    src_c = tl.load(idx_R_ptr + k * n + c, mask=mask, other=0)
    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    val = tl.load(v_ptr + src_r * n + src_c, mask=mask, other=0.0)
    tl.store(out_3d_ptr + k * mn + offs, val, mask=mask)


@triton.jit
def _copy_ptrs_to_3d_kernel(
    src_ptrs_ptr,
    dst_3d_ptr,
    mn,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    src_ptr = tl.load(src_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    val = tl.load(src_ptr + offs, mask=mask, other=0.0)
    tl.store(dst_3d_ptr + k * mn + offs, val, mask=mask)


@triton.jit
def _copy_3d_to_ptrs_kernel(
    src_3d_ptr,
    dst_ptrs_ptr,
    mn,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    val = tl.load(src_3d_ptr + k * mn + offs, mask=mask, other=0.0)
    dst_ptr = tl.load(dst_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    tl.store(dst_ptr + offs, val, mask=mask)


@triton.jit
def _soap_stage2_batched_kernel(
    g_rot_3d_ptr,
    m_rot_3d_ptr,
    v_ptrs_ptr,
    u_rot_3d_ptr,
    mn,
    beta2,
    inv_bc2,
    eps,
    USE_BETA1: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    g_rot = tl.load(g_rot_3d_ptr + k * mn + offs, mask=mask, other=0.0)
    if USE_BETA1:
        m_rot = tl.load(m_rot_3d_ptr + k * mn + offs, mask=mask, other=0.0)
    else:
        m_rot = g_rot

    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    v_buf = tl.load(v_ptr + offs, mask=mask, other=0.0)
    v_buf = beta2 * v_buf + (1.0 - beta2) * (g_rot * g_rot)
    tl.store(v_ptr + offs, v_buf, mask=mask)

    u_rot = m_rot / (tl.sqrt(v_buf * inv_bc2) + eps)
    tl.store(u_rot_3d_ptr + k * mn + offs, u_rot, mask=mask)


@triton.jit
def _soap_stage3_batched_kernel(
    p_ptrs_ptr,
    u_precond_3d_ptr,
    sref_ptrs_ptr,
    mn,
    lr,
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
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    u_grad_precond = tl.load(u_precond_3d_ptr + k * mn + offs, mask=mask, other=0.0)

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


# =====================================================================
# Batched & Reference Eigenbasis / NGD Helpers
# =====================================================================

def _init_eigenbasis_batched(
    cov_ema_batched: torch.Tensor,
    inv_bias_corr: float,
    out_Q_batched: torch.Tensor,
    tr_buf: torch.Tensor,
    mat_ws_buf: torch.Tensor,
) -> None:
    K_total, d, _ = cov_ema_batched.shape
    dd = d * d
    BLOCK = 1024
    max_chunk = max(1, (32 * 1024 * 1024) // max(1, dd))
    chunk_k = min(K_total, max_chunk)

    for start in range(0, K_total, chunk_k):
        end = min(start + chunk_k, K_total)
        Kc = end - start
        cov_c = cov_ema_batched[start:end]
        tr_c = tr_buf[:Kc]
        tr_c.zero_()
        cov_reg = mat_ws_buf[: Kc * dd].view(Kc, d, d)

        _cov_prepare_lhat_and_trace_kernel[(Kc, triton.cdiv(dd, BLOCK))](
            cov_c, cov_reg, tr_c, d, dd, inv_bias_corr, BLOCK_SIZE=BLOCK, num_warps=8
        )
        _add_reg_diag_batched_kernel[(Kc, triton.cdiv(d, 256))](
            cov_reg, tr_c, d, dd, BLOCK_SIZE=256, num_warps=4
        )
        _, Q = torch.linalg.eigh(cov_reg)
        out_Q_batched[start:end].copy_(Q.flip(-1))


def _qr_step_basis_batched(
    cov_ema_batched: torch.Tensor,
    Q_prev_batched: torch.Tensor,
    inv_bias_corr: float,
    out_sort_idx: torch.Tensor,
    tr_buf: torch.Tensor,
    mat_ws_buf: torch.Tensor,
    eig_buf: torch.Tensor,
) -> None:
    K_total, d, _ = cov_ema_batched.shape
    dd = d * d
    BLOCK = 1024
    max_chunk = max(1, (32 * 1024 * 1024) // max(1, 2 * dd))
    chunk_k = min(K_total, max_chunk)

    for start in range(0, K_total, chunk_k):
        end = min(start + chunk_k, K_total)
        Kc = end - start
        cov_c = cov_ema_batched[start:end]
        Q_c = Q_prev_batched[start:end]
        tr_c = tr_buf[:Kc]
        tr_c.zero_()

        kdd = Kc * dd
        ws1 = mat_ws_buf[0:kdd].view(Kc, d, d)
        ws2 = mat_ws_buf[kdd : 2 * kdd].view(Kc, d, d)
        est_eig = eig_buf[: Kc * d].view(Kc, d)

        grid_dd = (Kc, triton.cdiv(dd, BLOCK))
        _cov_prepare_lhat_and_trace_kernel[grid_dd](
            cov_c, ws1, tr_c, d, dd, inv_bias_corr, BLOCK_SIZE=BLOCK, num_warps=8
        )
        torch.bmm(ws1, Q_c, out=ws2)
        _col_dot_batched_kernel[(Kc, triton.cdiv(d, 32))](
            Q_c, ws2, est_eig, d, dd, TILE_R=64, TILE_C=32, num_warps=4
        )
        sort_idx = torch.argsort(est_eig, dim=-1, descending=True)
        out_sort_idx[start:end].copy_(sort_idx)

        _add_reg_diag_batched_kernel[(Kc, triton.cdiv(d, 256))](
            ws1, tr_c, d, dd, BLOCK_SIZE=256, num_warps=4
        )
        _permute_q_batched_kernel[grid_dd](
            Q_c, sort_idx, ws2, d, dd, BLOCK_SIZE=BLOCK, num_warps=8
        )
        torch.bmm(ws1, ws2, out=Q_c)

        Q_new, R_qr = torch.linalg.qr(Q_c)
        _apply_qr_signs_batched_kernel[grid_dd](
            Q_new,
            R_qr,
            Q_c,
            d,
            dd,
            Q_new.stride(0),
            Q_new.stride(1),
            Q_new.stride(2),
            R_qr.stride(0),
            R_qr.stride(1),
            R_qr.stride(2),
            BLOCK_SIZE=BLOCK,
            num_warps=8,
        )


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
    return Q.flip(-1)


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


# =====================================================================
# Pointer Tables, Bucketing, and Optimizer
# =====================================================================

class _PtrTable:
    """Caches device pointer arrays and syncs only changed gradient pointers safely."""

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

        self.grad_ptrs_gpu = torch.empty(K, dtype=torch.int64, device=device)
        self.last_grad_ptrs = [0] * K
        self._cpu_ring = [[torch.empty(K, dtype=torch.int64, pin_memory=True), None]]
        self._ring_next = 0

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
        ptrs = [g.data_ptr() for g in grads]
        last = self.last_grad_ptrs
        changed = False
        for i in range(self.K):
            if ptrs[i] != last[i]:
                changed = True
                break
        if changed:
            for i in range(self.K):
                last[i] = ptrs[i]
            slot = None
            for entry in self._cpu_ring:
                ev = entry[1]
                if ev is None or ev.query():
                    slot = entry
                    break
            if slot is None:
                if len(self._cpu_ring) < 16:
                    slot = [torch.empty(self.K, dtype=torch.int64, pin_memory=True), None]
                    self._cpu_ring.append(slot)
                else:
                    slot = self._cpu_ring[self._ring_next]
                    self._ring_next = (self._ring_next + 1) % 16
                    slot[1].synchronize()
            buf = slot[0]
            for i in range(self.K):
                buf[i] = ptrs[i]
            stream = torch.cuda.current_stream(self.device)
            self.grad_ptrs_gpu.copy_(buf, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(stream)
            slot[1] = ev
        return self.grad_ptrs_gpu


class _SOAPBucket(_PtrTable):
    """Batched state backing + pointer table for SOAP tensors sharing (m, n, inner_numel)."""

    def __init__(self, device: torch.device, params, states, m: int, n: int):
        super().__init__(device, params, states)
        K = self.K
        self.m = m
        self.n = n

        self.L_ema = torch.zeros((K, m, m), device=device, dtype=torch.float32)
        self.R_ema = torch.zeros((K, n, n), device=device, dtype=torch.float32)
        self.Q_L = torch.empty((K, m, m), device=device, dtype=torch.float32)
        self.Q_R = torch.empty((K, n, n), device=device, dtype=torch.float32)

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

            if s["Q_L"] is not None and s["Q_L"].data_ptr() != self.Q_L[k].data_ptr():
                self.Q_L[k].copy_(s["Q_L"])
                self.Q_R[k].copy_(s["Q_R"])
                s["Q_L"] = self.Q_L[k]
                s["Q_R"] = self.Q_R[k]

    def bind_q_views(self, states):
        for k, s in enumerate(states):
            s["Q_L"] = self.Q_L[k]
            s["Q_R"] = self.Q_R[k]


class PoincareSOAPOptimizer(torch.optim.Optimizer):
    """
    Tritonized PoincareSOAPOptimizer:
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
        q_init_step: int = 1,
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
            q_init_step=q_init_step,
        )
        super().__init__(params, defaults)
        self._workspaces = {}
        self._small_tables = {}
        self._soap_buckets = {}

    def _get_workspace(
        self,
        device: torch.device,
        need_scalars: int,
        need_soap: int,
        need_tr: int,
        need_qr_mat: int,
        need_eig: int,
        need_idx: int,
    ):
        ws = self._workspaces.get(device)
        if ws is None:
            ws = {
                "scalar_buf": torch.empty(max(16, need_scalars), device=device, dtype=torch.float32),
                "soap_buf": torch.empty(max(1, need_soap), device=device, dtype=torch.float32),
                "tr_buf": torch.empty(max(1, need_tr), device=device, dtype=torch.float32),
                "qr_mat_buf": torch.empty(max(1, need_qr_mat), device=device, dtype=torch.float32),
                "eig_buf": torch.empty(max(1, need_eig), device=device, dtype=torch.float32),
                "idx_buf": torch.empty(max(1, need_idx), device=device, dtype=torch.int64),
            }
            self._workspaces[device] = ws
            return ws

        if ws["scalar_buf"].numel() < need_scalars:
            ws["scalar_buf"] = torch.empty(need_scalars, device=device, dtype=torch.float32)
        if ws["soap_buf"].numel() < need_soap:
            ws["soap_buf"] = torch.empty(need_soap, device=device, dtype=torch.float32)
        if ws["tr_buf"].numel() < need_tr:
            ws["tr_buf"] = torch.empty(need_tr, device=device, dtype=torch.float32)
        if ws["qr_mat_buf"].numel() < need_qr_mat:
            ws["qr_mat_buf"] = torch.empty(need_qr_mat, device=device, dtype=torch.float32)
        if ws["eig_buf"].numel() < need_eig:
            ws["eig_buf"] = torch.empty(need_eig, device=device, dtype=torch.float32)
        if ws["idx_buf"].numel() < need_idx:
            ws["idx_buf"] = torch.empty(need_idx, device=device, dtype=torch.int64)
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
            kron_freq = group["kron_freq"]
            max_kron_dim = group["max_kron_dim"]
            eps = group["eps"]
            gamma = group["gamma"]
            delta = group["delta"]
            lambda_ngd = group["lambda_ngd"]
            weight_decay = group["weight_decay"]
            use_soap = group["use_soap"]
            use_grms = group["use_grms"]
            q_init_step = max(1, int(group.get("q_init_step", 1)))

            use_beta1 = beta1 > 0.0
            has_wd = weight_decay != 0.0
            has_gamma = gamma > 0.0

            small_groups = {}   # (device, p_dtype, g_dtype, step_idx) -> (params, grads, states)
            soap_groups = {}    # (device, m, n, inner_numel, p_dtype, g_dtype) -> (params, grads, states)
            large_non_soap = [] # list of (p, grad, state, total_numel, inner_numel, outer)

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
                    state["Q_L"] = None
                    state["Q_R"] = None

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
                    self._step_fallback(p, p.grad, state, group, step_idx, is_multidim, m, n)
                    continue

                grad = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                if not p.is_contiguous():
                    self._step_fallback(p, grad, state, group, step_idx, is_multidim, m, n)
                    continue

                inner_numel = (p.shape[-2] * p.shape[-1]) if p.ndim >= 2 else total_numel
                outer = total_numel // inner_numel
                do_soap = use_soap and is_multidim and (m <= max_kron_dim) and (n <= max_kron_dim)

                if do_soap:
                    key = (p.device, m, n, inner_numel, p.dtype, grad.dtype)
                    bucket = soap_groups.get(key)
                    if bucket is None:
                        bucket = ([], [], [])
                        soap_groups[key] = bucket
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
                    large_non_soap.append((p, grad, state, total_numel, inner_numel, outer))

            # 1) Multi-tensor fused launch for all small non-SOAP tensors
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

            # 2) Large non-SOAP tensors (e.g. wte, wpe, or all weights if use_soap=False)
            for p, grad, state, total_numel, inner_numel, outer in large_non_soap:
                step_idx = state["step"]
                inv_bc1 = (1.0 / (1.0 - (beta1 ** step_idx))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step_idx))
                ws = self._get_workspace(p.device, outer if use_grms else 0, 0, 0, 0, 0, 0)
                sum_sq_g_buf = ws["scalar_buf"][:outer]
                if use_grms:
                    sum_sq_g_buf.zero_()
                    _sum_sq_reduce_kernel[(triton.cdiv(inner_numel, BLOCK_LARGE), outer)](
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

            # 3) Shape-bucketed batched SOAP + QR basis tracking
            for (device, m, n, inner_numel, p_dtype, g_dtype), (params, grads, states) in soap_groups.items():
                bkey = (group_idx, device, m, n, inner_numel, p_dtype, g_dtype)
                bucket = self._soap_buckets.get(bkey)
                if bucket is None or not bucket.matches(params, states):
                    bucket = _SOAPBucket(device, params, states, m, n)
                    self._soap_buckets[bkey] = bucket
                else:
                    bucket.sync_state_views(states)

                K = bucket.K
                mn = m * n
                outer = mn // inner_numel
                single_slice = outer == 1
                grad_ptrs = bucket.sync_grads(grads)

                step0 = states[0]["step"]
                same_step = all(s["step"] == step0 for s in states)
                all_q_none = all(s["Q_L"] is None for s in states)
                any_q_none = any(s["Q_L"] is None for s in states)
                if not same_step or (any_q_none and not all_q_none):
                    for p, grad, state in zip(params, grads, states):
                        self._step_fallback(p, grad, state, group, state["step"], True, m, n)
                    continue

                inv_bc1 = (1.0 / (1.0 - (beta1 ** step0))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step0))

                need_init_q = all_q_none and (step0 >= q_init_step)
                need_qr_step = (not all_q_none) and (step0 > q_init_step) and (step0 % kron_freq == 0)
                use_basis = (not all_q_none) or need_init_q

                max_d = max(m, n) if (need_init_q or need_qr_step) else 0
                dd_max = max_d * max_d
                n_mat_ws = 2 if need_qr_step else (1 if need_init_q else 0)
                if n_mat_ws > 0:
                    max_chunk = max(1, (32 * 1024 * 1024) // max(1, n_mat_ws * dd_max))
                    qr_chunk_k = min(K, max_chunk)
                else:
                    qr_chunk_k = 0

                need_scalars = K * outer if use_grms else 0
                need_soap = (3 if use_beta1 else 2) * K * mn
                need_tr = qr_chunk_k
                need_qr_mat = n_mat_ws * qr_chunk_k * dd_max
                need_eig = qr_chunk_k * max_d if need_qr_step else 0
                need_idx = K * (m + n) if need_qr_step else 0

                ws = self._get_workspace(
                    device, need_scalars, need_soap, need_tr, need_qr_mat, need_eig, need_idx
                )

                sum_sq_g_buf = ws["scalar_buf"][: max(1, need_scalars)]
                g_d_id = _dtype_id(g_dtype)
                p_d_id = _dtype_id(p_dtype)

                if use_grms:
                    sum_sq_g_buf.zero_()
                    _sum_sq_reduce_batched_kernel[(K * outer, triton.cdiv(inner_numel, BLOCK_LARGE))](
                        grad_ptrs,
                        sum_sq_g_buf,
                        inner_numel,
                        outer,
                        G_DTYPE_ID=g_d_id,
                        BLOCK_SIZE=BLOCK_LARGE,
                        num_warps=8,
                    )

                soap_buf = ws["soap_buf"]
                buf0 = soap_buf[0 : K * mn].view(K, m, n)
                if use_beta1:
                    buf1 = soap_buf[K * mn : 2 * K * mn].view(K, m, n)
                    buf2 = soap_buf[2 * K * mn : 3 * K * mn].view(K, m, n)
                else:
                    buf1 = buf0
                    buf2 = soap_buf[K * mn : 2 * K * mn].view(K, m, n)

                grid_2d = (K, triton.cdiv(mn, BLOCK_LARGE))
                _soap_stage1_batched_kernel[grid_2d](
                    grad_ptrs,
                    bucket.m_ptrs,
                    buf0,
                    buf1,
                    sum_sq_g_buf,
                    mn,
                    inner_numel,
                    outer,
                    beta1,
                    inv_bc1,
                    G_DTYPE_ID=g_d_id,
                    USE_GRMS=use_grms,
                    SINGLE_SLICE=single_slice,
                    USE_BETA1=use_beta1,
                    BLOCK_SIZE=BLOCK_LARGE,
                    num_warps=8,
                )

                one_minus_beta_cov = 1.0 - beta_cov
                bucket.L_ema.baddbmm_(buf0, buf0.transpose(1, 2), beta=beta_cov, alpha=one_minus_beta_cov / n)
                bucket.R_ema.baddbmm_(buf0.transpose(1, 2), buf0, beta=beta_cov, alpha=one_minus_beta_cov / m)

                if need_init_q:
                    inv_bc_cov = 1.0 / (1.0 - (beta_cov ** step0))
                    _init_eigenbasis_batched(
                        bucket.L_ema, inv_bc_cov, bucket.Q_L, ws["tr_buf"], ws["qr_mat_buf"]
                    )
                    _init_eigenbasis_batched(
                        bucket.R_ema, inv_bc_cov, bucket.Q_R, ws["tr_buf"], ws["qr_mat_buf"]
                    )
                    bucket.bind_q_views(states)
                    if step0 > 1:
                        _copy_ptrs_to_3d_kernel[grid_2d](
                            bucket.v_ptrs, buf2, mn, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                        )
                        v_tmp = torch.empty((K, m, n), device=device, dtype=torch.float32)
                        torch.bmm(buf2, bucket.Q_R.square(), out=v_tmp)
                        torch.bmm(bucket.Q_L.square().transpose(1, 2), v_tmp, out=buf2)
                        _copy_3d_to_ptrs_kernel[grid_2d](
                            buf2, bucket.v_ptrs, mn, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                        )
                elif need_qr_step:
                    inv_bc_cov = 1.0 / (1.0 - (beta_cov ** step0))
                    idx_L = ws["idx_buf"][: K * m].view(K, m)
                    idx_R = ws["idx_buf"][K * m : K * (m + n)].view(K, n)
                    _qr_step_basis_batched(
                        bucket.L_ema,
                        bucket.Q_L,
                        inv_bc_cov,
                        idx_L,
                        ws["tr_buf"],
                        ws["qr_mat_buf"],
                        ws["eig_buf"],
                    )
                    _qr_step_basis_batched(
                        bucket.R_ema,
                        bucket.Q_R,
                        inv_bc_cov,
                        idx_R,
                        ws["tr_buf"],
                        ws["qr_mat_buf"],
                        ws["eig_buf"],
                    )
                    _soap_permute_v_gather_kernel[grid_2d](
                        bucket.v_ptrs, idx_L, idx_R, buf2, m, n, mn, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                    )
                    _copy_3d_to_ptrs_kernel[grid_2d](
                        buf2, bucket.v_ptrs, mn, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                    )

                if use_basis:
                    Q_L, Q_R = bucket.Q_L, bucket.Q_R
                    Q_L_T = Q_L.transpose(1, 2)

                    # g_rot -> buf0
                    torch.bmm(buf0, Q_R, out=buf2)
                    torch.bmm(Q_L_T, buf2, out=buf0)

                    # m_rot -> buf1 (aliases buf0 when beta1 <= 0)
                    if use_beta1:
                        torch.bmm(buf1, Q_R, out=buf2)
                        torch.bmm(Q_L_T, buf2, out=buf1)

                    # v_rot update + u_rot -> buf2
                    _soap_stage2_batched_kernel[grid_2d](
                        buf0,
                        buf1,
                        bucket.v_ptrs,
                        buf2,
                        mn,
                        beta2,
                        inv_bc2,
                        eps,
                        USE_BETA1=use_beta1,
                        BLOCK_SIZE=BLOCK_LARGE,
                        num_warps=8,
                    )

                    # u_grad_precond = Q_L @ u_rot @ Q_R.T -> buf2
                    torch.bmm(buf2, Q_R.transpose(1, 2), out=buf0)
                    torch.bmm(Q_L, buf0, out=buf2)
                else:
                    # Warmup steps before q_init_step: diagonal Adam in original coordinates
                    _soap_stage2_batched_kernel[grid_2d](
                        buf0,
                        buf1,
                        bucket.v_ptrs,
                        buf2,
                        mn,
                        beta2,
                        inv_bc2,
                        eps,
                        USE_BETA1=use_beta1,
                        BLOCK_SIZE=BLOCK_LARGE,
                        num_warps=8,
                    )

                # Weight decay + Poincare NGD + writeback to p
                _soap_stage3_batched_kernel[grid_2d](
                    bucket.p_ptrs,
                    buf2,
                    bucket.sref_ptrs,
                    mn,
                    lr,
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

    def _step_fallback(self, p, grad, state, group, step_idx, is_multidim, m, n):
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
        q_init_step = max(1, int(group.get("q_init_step", 1)))

        do_soap = use_soap and is_multidim and (m <= max_kron_dim) and (n <= max_kron_dim)

        grad_fp32 = grad.to(torch.float32)
        p_fp32 = p.detach().float()

        if weight_decay != 0.0:
            p_fp32.mul_(1.0 - lr * weight_decay)

        if use_grms:
            nd = (-1, -2) if grad_fp32.ndim >= 2 else (-1,)
            grad_fp32 = grad_fp32 * torch.rsqrt(grad_fp32.pow(2).mean(dim=nd, keepdim=True) + 1e-8)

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

            if step_idx >= q_init_step:
                bias_corr_cov = 1.0 - (beta_cov ** step_idx)
                L_hat = state["L_ema"] / bias_corr_cov
                R_hat = state["R_ema"] / bias_corr_cov

                if state["Q_L"] is None:
                    state["Q_L"] = _init_eigenbasis(L_hat)
                    state["Q_R"] = _init_eigenbasis(R_hat)
                    if step_idx > 1:
                        ql_sq = state["Q_L"].square()
                        qr_sq = state["Q_R"].square()
                        v_proj = torch.matmul(ql_sq.T, torch.matmul(state["exp_avg_sq"].view(m, n), qr_sq))
                        state["exp_avg_sq"].copy_(v_proj.view_as(p.data))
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

        p.detach().copy_(p_data_next.to(p.dtype))