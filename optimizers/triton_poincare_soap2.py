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
# Non-SOAP Triton Kernels (Small & Batched Large, Standard & Factored-v)
# =====================================================================

@triton.jit
def _multi_non_kron_small_v2_kernel(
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
    u_scale,
    P_DTYPE_ID: tl.constexpr,
    G_DTYPE_ID: tl.constexpr,
    M_DTYPE_ID: tl.constexpr,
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
        if M_DTYPE_ID == 0:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g
            tl.store(m_ptr + offs, m_buf, mask=mask)
        else:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g
            tl.store(m_ptr + offs, m_buf.to(tl.bfloat16), mask=mask)
        m_hat = m_buf * inv_bc1
    else:
        m_hat = g

    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    v_buf = tl.load(v_ptr + offs, mask=mask, other=0.0)
    v_buf = beta2 * v_buf + (1.0 - beta2) * (g * g)
    tl.store(v_ptr + offs, v_buf, mask=mask)

    u_grad_precond = u_scale * (m_hat / (tl.sqrt(v_buf * inv_bc2) + eps))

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
def _sum_sq_reduce_batched_kernel(
    grad_ptrs_ptr,
    out_sum_sq_ptr,
    inner_numel,
    outer,
    G_DTYPE_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    block_id = tl.program_id(0).to(tl.int64)
    ko = tl.program_id(1).to(tl.int64)
    k = ko // outer
    slice_id = ko % outer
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
def _fused_non_kron_large_batched_kernel(
    p_ptrs_ptr,
    grad_ptrs_ptr,
    m_ptrs_ptr,
    v_ptrs_ptr,
    sref_ptrs_ptr,
    sum_sq_g_ptr,
    mn,
    inner_numel,
    outer,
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
    u_scale,
    P_DTYPE_ID: tl.constexpr,
    G_DTYPE_ID: tl.constexpr,
    M_DTYPE_ID: tl.constexpr,
    USE_GRMS: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
    USE_BETA1: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_GAMMA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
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
        if M_DTYPE_ID == 0:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g
            tl.store(m_ptr + offs, m_buf, mask=mask)
        else:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g
            tl.store(m_ptr + offs, m_buf.to(tl.bfloat16), mask=mask)
        m_hat = m_buf * inv_bc1
    else:
        m_hat = g

    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    v_buf = tl.load(v_ptr + offs, mask=mask, other=0.0)
    v_buf = beta2 * v_buf + (1.0 - beta2) * (g * g)
    tl.store(v_ptr + offs, v_buf, mask=mask)

    u_grad_precond = u_scale * (m_hat / (tl.sqrt(v_buf * inv_bc2) + eps))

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
def _large_factored_v_reduce_batched_kernel(
    grad_ptrs_ptr,
    sum_sq_g_ptr,
    row_out_ptr,
    col_out_ptr,
    m,
    n,
    inner_numel,
    outer,
    G_DTYPE_ID: tl.constexpr,
    USE_GRMS: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
    TILE_R: tl.constexpr,
    TILE_C: tl.constexpr,
    R_ITERS: tl.constexpr,
):
    br0 = tl.program_id(0).to(tl.int64) * R_ITERS
    bc = tl.program_id(1).to(tl.int64)
    k = tl.program_id(2).to(tl.int64)
    c = bc * TILE_C + tl.arange(0, TILE_C)
    c_mask = c < n

    if G_DTYPE_ID == 0:
        grad_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    elif G_DTYPE_ID == 1:
        grad_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
    else:
        grad_ptr = tl.load(grad_ptrs_ptr + k).to(tl.pointer_type(tl.float16))

    if USE_GRMS and SINGLE_SLICE:
        sum_sq = tl.load(sum_sq_g_ptr + k)
        inv_rms = tl.rsqrt(sum_sq / inner_numel + 1e-8)

    col_acc = tl.zeros([TILE_C], dtype=tl.float32)
    for it in range(R_ITERS):
        r = (br0 + it) * TILE_R + tl.arange(0, TILE_R)
        r_mask = r < m
        mask = r_mask[:, None] & c_mask[None, :]
        offs = r[:, None] * n + c[None, :]

        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if USE_GRMS:
            if SINGLE_SLICE:
                g = g * inv_rms
            else:
                slice_id = offs // inner_numel
                sum_sq = tl.load(sum_sq_g_ptr + k * outer + slice_id, mask=mask, other=0.0)
                g = g * tl.rsqrt(sum_sq / inner_numel + 1e-8)

        g2 = g * g
        tl.atomic_add(row_out_ptr + k * m + r, tl.sum(g2, axis=1) / n, mask=r_mask)
        col_acc += tl.sum(g2, axis=0) / m

    tl.atomic_add(col_out_ptr + k * n + c, col_acc, mask=c_mask)


@triton.jit
def _factored_v_ema_update_kernel(
    row_tmp_ptr,
    col_tmp_ptr,
    v_L_ptr,
    v_R_ptr,
    v_mean_ptr,
    m,
    n,
    beta2,
    inv_bc2,
    BLOCK_SIZE: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    r_sum = tl.zeros((), dtype=tl.float32)
    for r0 in range(0, m, BLOCK_SIZE):
        r = r0 + tl.arange(0, BLOCK_SIZE)
        mask = r < m
        offs = k * m + r
        rt = tl.load(row_tmp_ptr + offs, mask=mask, other=0.0)
        vl = tl.load(v_L_ptr + offs, mask=mask, other=0.0)
        vl = beta2 * vl + (1.0 - beta2) * rt
        tl.store(v_L_ptr + offs, vl, mask=mask)
        r_sum += tl.sum(vl, axis=0)

    v_mean = tl.maximum((r_sum / m) * inv_bc2, 1e-16)
    tl.store(v_mean_ptr + k, v_mean)

    for c0 in range(0, n, BLOCK_SIZE):
        c = c0 + tl.arange(0, BLOCK_SIZE)
        mask = c < n
        offs = k * n + c
        ct = tl.load(col_tmp_ptr + offs, mask=mask, other=0.0)
        vr = tl.load(v_R_ptr + offs, mask=mask, other=0.0)
        vr = beta2 * vr + (1.0 - beta2) * ct
        tl.store(v_R_ptr + offs, vr, mask=mask)


@triton.jit
def _fused_non_kron_large_factored_batched_kernel(
    p_ptrs_ptr,
    grad_ptrs_ptr,
    m_ptrs_ptr,
    v_row_ptr,
    v_col_ptr,
    v_mean_ptr,
    sref_ptrs_ptr,
    sum_sq_g_ptr,
    m,
    n,
    mn,
    inner_numel,
    outer,
    lr,
    beta1,
    inv_bc1,
    inv_bc2,
    eps,
    weight_decay,
    gamma,
    delta,
    lambda_ngd,
    u_scale,
    P_DTYPE_ID: tl.constexpr,
    G_DTYPE_ID: tl.constexpr,
    M_DTYPE_ID: tl.constexpr,
    USE_GRMS: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
    USE_BETA1: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_GAMMA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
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
        if M_DTYPE_ID == 0:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g
            tl.store(m_ptr + offs, m_buf, mask=mask)
        else:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g
            tl.store(m_ptr + offs, m_buf.to(tl.bfloat16), mask=mask)
        m_hat = m_buf * inv_bc1
    else:
        m_hat = g

    r = offs // n
    c = offs % n
    vr = tl.load(v_row_ptr + k * m + r, mask=mask, other=0.0) * inv_bc2
    vc = tl.load(v_col_ptr + k * n + c, mask=mask, other=0.0) * inv_bc2
    v_mean = tl.load(v_mean_ptr + k)
    v_hat = (vr * vc) / v_mean

    u_grad_precond = u_scale * (m_hat / (tl.sqrt(v_hat) + eps))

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
# SOAP V2 Batched Triton Kernels (pid on axis 0, k on axis 1)
# =====================================================================

@triton.jit
def _soap_stage1_v2_kernel(
    grad_ptrs_ptr,
    g_3d_ptr,
    sum_sq_g_ptr,
    mn,
    inner_numel,
    outer,
    G_DTYPE_ID: tl.constexpr,
    USE_GRMS: tl.constexpr,
    SINGLE_SLICE: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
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

    if OUT_BF16:
        tl.store(g_3d_ptr + k * mn + offs, g.to(tl.bfloat16), mask=mask)
    else:
        tl.store(g_3d_ptr + k * mn + offs, g, mask=mask)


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
    val = tl.load(cov_ema_ptr + base + offs, mask=mask, other=0.0).to(tl.float32) * inv_bias_corr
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
        a = tl.load(A_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + idx, mask=mask, other=0.0).to(tl.float32)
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
    val = tl.load(Q_in_ptr + k * dd + r * d + src_c, mask=mask, other=0.0).to(tl.float32)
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
def _soap_permute_v_gather_v2_kernel(
    v_ptrs_ptr,
    idx_L_ptr,
    idx_R_ptr,
    out_3d_ptr,
    m,
    n,
    mn,
    PERMUTE_L: tl.constexpr,
    PERMUTE_R: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    r = offs // n
    c = offs % n
    src_r = tl.load(idx_L_ptr + k * m + r, mask=mask, other=0) if PERMUTE_L else r
    src_c = tl.load(idx_R_ptr + k * n + c, mask=mask, other=0) if PERMUTE_R else c
    v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    val = tl.load(v_ptr + src_r * n + src_c, mask=mask, other=0.0)
    tl.store(out_3d_ptr + k * mn + offs, val, mask=mask)


@triton.jit
def _copy_ptrs_to_3d_typed_kernel(
    src_ptrs_ptr,
    dst_3d_ptr,
    mn,
    SRC_DTYPE_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    if SRC_DTYPE_ID == 0:
        src_ptr = tl.load(src_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
    else:
        src_ptr = tl.load(src_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
    val = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dst_3d_ptr + k * mn + offs, val, mask=mask)


@triton.jit
def _copy_3d_to_ptrs_typed_kernel(
    src_3d_ptr,
    dst_ptrs_ptr,
    mn,
    DST_DTYPE_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    val = tl.load(src_3d_ptr + k * mn + offs, mask=mask, other=0.0)
    if DST_DTYPE_ID == 0:
        dst_ptr = tl.load(dst_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
        tl.store(dst_ptr + offs, val, mask=mask)
    else:
        dst_ptr = tl.load(dst_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
        tl.store(dst_ptr + offs, val.to(tl.bfloat16), mask=mask)


@triton.jit
def _soap_factored_v_stats_kernel(
    g_ptr,
    row_out_ptr,
    col_out_ptr,
    m,
    n,
    mn,
    TILE_R: tl.constexpr,
    TILE_C: tl.constexpr,
):
    br = tl.program_id(0).to(tl.int64)
    bc = tl.program_id(1).to(tl.int64)
    k = tl.program_id(2).to(tl.int64)
    r = br * TILE_R + tl.arange(0, TILE_R)
    c = bc * TILE_C + tl.arange(0, TILE_C)
    r_mask = r < m
    c_mask = c < n
    mask = r_mask[:, None] & c_mask[None, :]

    g = tl.load(g_ptr + k * mn + r[:, None] * n + c[None, :], mask=mask, other=0.0).to(tl.float32)
    g2 = g * g
    tl.atomic_add(row_out_ptr + k * m + r, tl.sum(g2, axis=1) / n, mask=r_mask)
    tl.atomic_add(col_out_ptr + k * n + c, tl.sum(g2, axis=0) / m, mask=c_mask)


@triton.jit
def _soap_stage2_v2_kernel(
    g_rot_3d_ptr,
    m_ptrs_ptr,
    v_ptrs_ptr,
    v_L_ptr,
    v_R_ptr,
    v_mean_ptr,
    u_rot_3d_ptr,
    n,
    mn,
    beta1,
    beta2,
    inv_bc1,
    inv_bc2,
    eps,
    u_scale,
    USE_BETA1: tl.constexpr,
    M_DTYPE_ID: tl.constexpr,
    FACTORED_V: tl.constexpr,
    U_OUT_BF16: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    g_rot = tl.load(g_rot_3d_ptr + k * mn + offs, mask=mask, other=0.0).to(tl.float32)

    if USE_BETA1:
        if M_DTYPE_ID == 0:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g_rot
            tl.store(m_ptr + offs, m_buf, mask=mask)
        else:
            m_ptr = tl.load(m_ptrs_ptr + k).to(tl.pointer_type(tl.bfloat16))
            m_buf = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            m_buf = beta1 * m_buf + (1.0 - beta1) * g_rot
            tl.store(m_ptr + offs, m_buf.to(tl.bfloat16), mask=mask)
        m_hat = m_buf * inv_bc1
    else:
        m_hat = g_rot

    if FACTORED_V:
        r = offs // n
        c = offs % n
        m_dim = mn // n
        vl = tl.load(v_L_ptr + k * m_dim + r, mask=mask, other=0.0) * inv_bc2
        vc = tl.load(v_R_ptr + k * n + c, mask=mask, other=0.0) * inv_bc2
        v_mean = tl.load(v_mean_ptr + k)
        v_hat = (vl * vc) / v_mean
    else:
        v_ptr = tl.load(v_ptrs_ptr + k).to(tl.pointer_type(tl.float32))
        v_buf = tl.load(v_ptr + offs, mask=mask, other=0.0)
        v_buf = beta2 * v_buf + (1.0 - beta2) * (g_rot * g_rot)
        tl.store(v_ptr + offs, v_buf, mask=mask)
        v_hat = v_buf * inv_bc2

    u_rot = u_scale * (m_hat / (tl.sqrt(v_hat) + eps))
    if U_OUT_BF16:
        tl.store(u_rot_3d_ptr + k * mn + offs, u_rot.to(tl.bfloat16), mask=mask)
    else:
        tl.store(u_rot_3d_ptr + k * mn + offs, u_rot, mask=mask)


@triton.jit
def _soap_stage3_v2_kernel(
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
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < mn

    u_grad_precond = tl.load(u_precond_3d_ptr + k * mn + offs, mask=mask, other=0.0).to(tl.float32)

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
# Batched Eigenbasis / QR Helpers (FP32 Compute, Configurable Storage)
# =====================================================================

_MAX_QR_WS_FLOATS = 15 * 1024 * 1024  # 60 MB cap on qr_mat_buf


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
    max_chunk = max(1, _MAX_QR_WS_FLOATS // max(1, dd))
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
        out_Q_batched[start:end].copy_(Q.flip(-1).to(out_Q_batched.dtype))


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
    q_is_fp32 = Q_prev_batched.dtype == torch.float32
    n_ws = 2 if q_is_fp32 else 3
    max_chunk = max(1, _MAX_QR_WS_FLOATS // max(1, n_ws * dd))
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
        if q_is_fp32:
            Q_f = Q_c
        else:
            Q_f = mat_ws_buf[2 * kdd : 3 * kdd].view(Kc, d, d)
            Q_f.copy_(Q_c)

        est_eig = eig_buf[: Kc * d].view(Kc, d)
        grid_dd = (Kc, triton.cdiv(dd, BLOCK))
        _cov_prepare_lhat_and_trace_kernel[grid_dd](
            cov_c, ws1, tr_c, d, dd, inv_bias_corr, BLOCK_SIZE=BLOCK, num_warps=8
        )
        torch.bmm(ws1, Q_f, out=ws2)
        _col_dot_batched_kernel[(Kc, triton.cdiv(d, 32))](
            Q_f, ws2, est_eig, d, dd, TILE_R=64, TILE_C=32, num_warps=4
        )
        sort_idx = torch.argsort(est_eig, dim=-1, descending=True)
        out_sort_idx[start:end].copy_(sort_idx)

        _add_reg_diag_batched_kernel[(Kc, triton.cdiv(d, 256))](
            ws1, tr_c, d, dd, BLOCK_SIZE=256, num_warps=4
        )
        _permute_q_batched_kernel[grid_dd](
            Q_f, sort_idx, ws2, d, dd, BLOCK_SIZE=BLOCK, num_warps=8
        )
        torch.bmm(ws1, ws2, out=Q_f)

        Q_new, R_qr = torch.linalg.qr(Q_f)
        _apply_qr_signs_batched_kernel[grid_dd](
            Q_new,
            R_qr,
            Q_f,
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
        if not q_is_fp32:
            Q_c.copy_(Q_f)


# =====================================================================
# Pointer Tables, Bucketing, and V2 Optimizer
# =====================================================================

def _ptr_of(t):
    return t.data_ptr() if t is not None else 0


class _PtrTableV2:
    def __init__(self, device: torch.device, params, states):
        K = len(params)
        self.device = device
        self.K = K
        self.params = params
        self.states = states

        self.p_ptrs_list = [p.data_ptr() for p in params]
        self.m_ptrs_list = [_ptr_of(s["exp_avg"]) for s in states]
        self.v_ptrs_list = [_ptr_of(s["exp_avg_sq"]) for s in states]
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
                or _ptr_of(states[i]["exp_avg"]) != self.m_ptrs_list[i]
                or _ptr_of(states[i]["exp_avg_sq"]) != self.v_ptrs_list[i]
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


class _LargeBucketV2(_PtrTableV2):
    def __init__(self, device: torch.device, params, states, m: int, n: int, factored_v: bool):
        super().__init__(device, params, states)
        K = self.K
        self.m = m
        self.n = n
        self.factored_v = factored_v
        if factored_v:
            self.v_row = torch.zeros((K, m), device=device, dtype=torch.float32)
            self.v_col = torch.zeros((K, n), device=device, dtype=torch.float32)
        else:
            self.v_row = None
            self.v_col = None
        self.sync_state_views(states)

    def sync_state_views(self, states):
        if not self.factored_v:
            return
        for k, s in enumerate(states):
            vr = s.get("v_row")
            if vr is None:
                s["v_row"] = self.v_row[k]
            elif vr.data_ptr() != self.v_row[k].data_ptr():
                self.v_row[k].copy_(vr)
                s["v_row"] = self.v_row[k]
            vc = s.get("v_col")
            if vc is None:
                s["v_col"] = self.v_col[k]
            elif vc.data_ptr() != self.v_col[k].data_ptr():
                self.v_col[k].copy_(vc)
                s["v_col"] = self.v_col[k]


class _SOAPBucketV2(_PtrTableV2):
    def __init__(
        self,
        device: torch.device,
        params,
        states,
        m: int,
        n: int,
        side: str,
        q_dtype: torch.dtype,
        cov_dtype: torch.dtype,
        factored_v: bool,
    ):
        super().__init__(device, params, states)
        K = self.K
        self.m = m
        self.n = n
        self.side = side
        self.q_dtype = q_dtype
        self.cov_dtype = cov_dtype
        self.factored_v = factored_v
        self.cov_steps = 0

        self.L_ema = torch.zeros((K, m, m), device=device, dtype=cov_dtype) if "L" in side else None
        self.R_ema = torch.zeros((K, n, n), device=device, dtype=cov_dtype) if "R" in side else None
        self.Q_L = torch.empty((K, m, m), device=device, dtype=q_dtype) if "L" in side else None
        self.Q_R = torch.empty((K, n, n), device=device, dtype=q_dtype) if "R" in side else None

        if factored_v:
            self.v_L = torch.zeros((K, m), device=device, dtype=torch.float32)
            self.v_R = torch.zeros((K, n), device=device, dtype=torch.float32)
        else:
            self.v_L = None
            self.v_R = None

        self.sync_state_views(states)

    def sync_state_views(self, states):
        for k, s in enumerate(states):
            if self.L_ema is not None:
                if s["L_ema"] is None:
                    s["L_ema"] = self.L_ema[k]
                elif s["L_ema"].data_ptr() != self.L_ema[k].data_ptr():
                    self.L_ema[k].copy_(s["L_ema"])
                    s["L_ema"] = self.L_ema[k]
                if s["Q_L"] is not None and s["Q_L"].data_ptr() != self.Q_L[k].data_ptr():
                    self.Q_L[k].copy_(s["Q_L"])
                    s["Q_L"] = self.Q_L[k]

            if self.R_ema is not None:
                if s["R_ema"] is None:
                    s["R_ema"] = self.R_ema[k]
                elif s["R_ema"].data_ptr() != self.R_ema[k].data_ptr():
                    self.R_ema[k].copy_(s["R_ema"])
                    s["R_ema"] = self.R_ema[k]
                if s["Q_R"] is not None and s["Q_R"].data_ptr() != self.Q_R[k].data_ptr():
                    self.Q_R[k].copy_(s["Q_R"])
                    s["Q_R"] = self.Q_R[k]

    def bind_q_views(self, states):
        for k, s in enumerate(states):
            if self.Q_L is not None:
                s["Q_L"] = self.Q_L[k]
            if self.Q_R is not None:
                s["Q_R"] = self.Q_R[k]


class PoincareSOAPV2Optimizer(torch.optim.Optimizer):
    """
    Faster, lower-VRAM PoincareSOAPOptimizer V2.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        beta_cov: float = 0.95,
        kron_freq: int = 50,
        cov_freq: int = 1,
        max_kron_dim: int = 2048,
        one_sided_dim: int = 0,
        max_one_sided_dim: int | None = None,
        eps: float = 1e-8,
        gamma: float = 1e-4,
        delta: float = 0.1,
        lambda_ngd: float = 1.0,
        weight_decay: float = 1e-2,
        use_soap: bool = True,
        use_grms: bool = True,
        q_init_step: int = 1,
        q_dtype: torch.dtype = torch.bfloat16,
        cov_dtype: torch.dtype = torch.float32,
        m_dtype: torch.dtype = torch.float32,
        factored_v: bool = False,
        factored_non_soap_v: bool = False,
        u_scale: float = 1.0,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            beta_cov=beta_cov,
            kron_freq=kron_freq,
            cov_freq=max(1, int(cov_freq)),
            max_kron_dim=max_kron_dim,
            one_sided_dim=int(one_sided_dim),
            max_one_sided_dim=int(max_one_sided_dim) if max_one_sided_dim is not None else int(max_kron_dim),
            eps=eps,
            gamma=gamma,
            delta=delta,
            lambda_ngd=lambda_ngd,
            weight_decay=weight_decay,
            use_soap=use_soap,
            use_grms=use_grms,
            q_init_step=q_init_step,
            q_dtype=q_dtype,
            cov_dtype=cov_dtype,
            m_dtype=m_dtype,
            factored_v=factored_v,
            factored_non_soap_v=factored_non_soap_v,
            u_scale=u_scale,
        )
        super().__init__(params, defaults)
        self._workspaces = {}
        self._small_tables = {}
        self._large_buckets = {}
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

        for key, need, dt in [
            ("scalar_buf", need_scalars, torch.float32),
            ("soap_buf", need_soap, torch.float32),
            ("tr_buf", need_tr, torch.float32),
            ("qr_mat_buf", need_qr_mat, torch.float32),
            ("eig_buf", need_eig, torch.float32),
            ("idx_buf", need_idx, torch.int64),
        ]:
            if ws[key].numel() < need:
                ws[key] = torch.empty(need, device=device, dtype=dt)
        return ws

    def _rotate_m_bmm(self, side: str, buf, tmp, ql_f, qr_f, forward: bool):
        if forward:
            if side == "LR":
                torch.bmm(buf, qr_f, out=tmp)
                torch.bmm(ql_f.transpose(1, 2), tmp, out=buf)
            elif side == "L":
                torch.bmm(ql_f.transpose(1, 2), buf, out=tmp)
                buf.copy_(tmp)
            else:
                torch.bmm(buf, qr_f, out=tmp)
                buf.copy_(tmp)
        else:
            if side == "LR":
                torch.bmm(buf, qr_f.transpose(1, 2), out=tmp)
                torch.bmm(ql_f, tmp, out=buf)
            elif side == "L":
                torch.bmm(ql_f, buf, out=tmp)
                buf.copy_(tmp)
            else:
                torch.bmm(buf, qr_f.transpose(1, 2), out=tmp)
                buf.copy_(tmp)

    def _rotate_m_chunked(self, bucket, Q_L, Q_R, m, n, mn, m_d_id, forward: bool, BLOCK_LARGE: int):
        K = bucket.K
        device = bucket.p_ptrs.device
        c_m = max(1, min(K, (4 * 1024 * 1024) // max(1, mn)))
        m_buf = torch.empty((c_m, m, n), device=device, dtype=torch.float32)
        m_tmp = torch.empty((c_m, m, n), device=device, dtype=torch.float32)
        side = bucket.side
        for s in range(0, K, c_m):
            e = min(s + c_m, K)
            kc = e - s
            grid_c = (triton.cdiv(mn, BLOCK_LARGE), kc)
            _copy_ptrs_to_3d_typed_kernel[grid_c](
                bucket.m_ptrs[s:e], m_buf[:kc], mn, SRC_DTYPE_ID=m_d_id, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
            )
            ql_f = Q_L[s:e].float() if Q_L is not None else None
            qr_f = Q_R[s:e].float() if Q_R is not None else None
            self._rotate_m_bmm(side, m_buf[:kc], m_tmp[:kc], ql_f, qr_f, forward)
            _copy_3d_to_ptrs_typed_kernel[grid_c](
                m_buf[:kc], bucket.m_ptrs[s:e], mn, DST_DTYPE_ID=m_d_id, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
            )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        BLOCK_LARGE = 1024
        BLOCK_LG = 2048

        for group_idx, group in enumerate(self.param_groups):
            lr = group["lr"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            beta_cov = group["beta_cov"]
            kron_freq = group["kron_freq"]
            cov_freq = group["cov_freq"]
            max_kron_dim = group["max_kron_dim"]
            one_sided_dim = group["one_sided_dim"]
            max_one_sided_dim = group["max_one_sided_dim"]
            eps = group["eps"]
            gamma = group["gamma"]
            delta = group["delta"]
            lambda_ngd = group["lambda_ngd"]
            weight_decay = group["weight_decay"]
            use_soap = group["use_soap"]
            use_grms = group["use_grms"]
            q_init_step = max(1, int(group.get("q_init_step", 1)))
            q_dtype = group["q_dtype"]
            cov_dtype = group["cov_dtype"]
            m_dtype = group["m_dtype"]
            factored_v = group["factored_v"]
            factored_non_soap_v = group.get("factored_non_soap_v", False)
            u_scale = float(group["u_scale"])

            use_beta1 = beta1 > 0.0
            has_wd = weight_decay != 0.0
            has_gamma = gamma > 0.0
            m_d_id = _dtype_id(m_dtype)
            use_bf16_soap = q_dtype == torch.bfloat16

            small_groups = {}
            large_groups = {}
            soap_groups = {}

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                total_numel = p.numel()
                is_multidim = p.ndim >= 2
                m, n = (p.shape[0], total_numel // p.shape[0]) if is_multidim else (total_numel, 1)

                side = None
                if use_soap and is_multidim:
                    if one_sided_dim > 0 and max(m, n) > one_sided_dim:
                        if min(m, n) <= max_kron_dim and max(m, n) <= max_one_sided_dim:
                            side = "L" if m <= n else "R"
                    elif m <= max_kron_dim and n <= max_kron_dim:
                        side = "LR"

                use_fact_this = (factored_v or (factored_non_soap_v and side is None)) and is_multidim

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = (
                        torch.zeros(p.shape, device=p.device, dtype=m_dtype) if use_beta1 else None
                    )
                    state["exp_avg_sq"] = (
                        None if use_fact_this else torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                    )
                    if side is None and use_fact_this:
                        state["v_row"] = None
                        state["v_col"] = None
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

                if not p.is_cuda or not p.is_contiguous():
                    raise RuntimeError("PoincareSOAPV2Optimizer expects contiguous CUDA tensors.")

                grad = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                inner_numel = (p.shape[-2] * p.shape[-1]) if p.ndim >= 2 else total_numel
                outer = total_numel // inner_numel

                if side is not None:
                    key = (p.device, m, n, inner_numel, side, p.dtype, grad.dtype)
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
                    key = (p.device, m, n, inner_numel, is_multidim, p.dtype, grad.dtype)
                    bucket = large_groups.get(key)
                    if bucket is None:
                        bucket = ([], [], [])
                        large_groups[key] = bucket
                    bucket[0].append(p)
                    bucket[1].append(grad)
                    bucket[2].append(state)

            # 1) Multi-tensor fused small non-SOAP tensors
            for (device, p_dtype, g_dtype, step_idx), (params, grads, states) in small_groups.items():
                tkey = (group_idx, device, p_dtype, g_dtype)
                table = self._small_tables.get(tkey)
                if table is None or not table.matches(params, states):
                    table = _PtrTableV2(device, params, states)
                    self._small_tables[tkey] = table

                grad_ptrs = table.sync_grads(grads)
                max_numel = max(table.numels_list)
                block_small = max(16, triton.next_power_of_2(max_numel))
                warps = 2 if block_small <= 128 else (4 if block_small <= 512 else 8)
                inv_bc1 = (1.0 / (1.0 - (beta1 ** step_idx))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step_idx))

                _multi_non_kron_small_v2_kernel[(table.K,)](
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
                    u_scale,
                    P_DTYPE_ID=_dtype_id(p_dtype),
                    G_DTYPE_ID=_dtype_id(g_dtype),
                    M_DTYPE_ID=m_d_id,
                    USE_GRMS=use_grms,
                    USE_BETA1=use_beta1,
                    HAS_WD=has_wd,
                    HAS_GAMMA=has_gamma,
                    BLOCK_SIZE=block_small,
                    num_warps=warps,
                )

            # 2) Shape-bucketed batched large non-SOAP tensors (wte, >max_kron_dim MLP/QKV)
            for (device, m, n, inner_numel, is_multidim, p_dtype, g_dtype), (params, grads, states) in large_groups.items():
                use_fact_lg = (factored_v or factored_non_soap_v) and is_multidim
                lkey = (group_idx, device, m, n, inner_numel, is_multidim, p_dtype, g_dtype)
                bucket = self._large_buckets.get(lkey)
                if bucket is None or bucket.factored_v != use_fact_lg or not bucket.matches(params, states):
                    bucket = _LargeBucketV2(device, params, states, m, n, use_fact_lg)
                    self._large_buckets[lkey] = bucket
                else:
                    bucket.sync_state_views(states)

                K = bucket.K
                mn = m * n
                outer = mn // inner_numel
                single_slice = outer == 1
                grad_ptrs = bucket.sync_grads(grads)

                step0 = states[0]["step"]
                inv_bc1 = (1.0 / (1.0 - (beta1 ** step0))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step0))

                need_grms_sc = K * outer if use_grms else 0
                need_fact_sc = (K * (m + n + 1)) if use_fact_lg else 0
                need_sc = need_grms_sc + need_fact_sc
                ws = self._get_workspace(device, need_sc, 0, 0, 0, 0, 0)
                sc = ws["scalar_buf"]
                sum_sq_g_buf = sc[: max(1, need_grms_sc)]
                g_d_id = _dtype_id(g_dtype)
                p_d_id = _dtype_id(p_dtype)

                if need_grms_sc + (K * (m + n) if use_fact_lg else 0) > 0:
                    sc[: need_grms_sc + (K * (m + n) if use_fact_lg else 0)].zero_()

                if use_grms:
                    _sum_sq_reduce_batched_kernel[(triton.cdiv(inner_numel, BLOCK_LARGE), K * outer)](
                        grad_ptrs,
                        sum_sq_g_buf,
                        inner_numel,
                        outer,
                        G_DTYPE_ID=g_d_id,
                        BLOCK_SIZE=BLOCK_LARGE,
                        num_warps=8,
                    )

                if use_fact_lg:
                    row_tmp = sc[need_grms_sc : need_grms_sc + K * m]
                    col_tmp = sc[need_grms_sc + K * m : need_grms_sc + K * (m + n)]
                    v_mean_buf = sc[need_grms_sc + K * (m + n) : need_grms_sc + K * (m + n) + K]
                    _large_factored_v_reduce_batched_kernel[(triton.cdiv(m, 64 * 4), triton.cdiv(n, 64), K)](
                        grad_ptrs,
                        sum_sq_g_buf,
                        row_tmp,
                        col_tmp,
                        m,
                        n,
                        inner_numel,
                        outer,
                        G_DTYPE_ID=g_d_id,
                        USE_GRMS=use_grms,
                        SINGLE_SLICE=single_slice,
                        TILE_R=64,
                        TILE_C=64,
                        R_ITERS=4,
                        num_warps=8,
                    )
                    _factored_v_ema_update_kernel[(K,)](
                        row_tmp,
                        col_tmp,
                        bucket.v_row,
                        bucket.v_col,
                        v_mean_buf,
                        m,
                        n,
                        beta2,
                        inv_bc2,
                        BLOCK_SIZE=1024,
                        num_warps=4,
                    )
                    _fused_non_kron_large_factored_batched_kernel[(triton.cdiv(mn, BLOCK_LG), K)](
                        bucket.p_ptrs,
                        grad_ptrs,
                        bucket.m_ptrs,
                        bucket.v_row,
                        bucket.v_col,
                        v_mean_buf,
                        bucket.sref_ptrs,
                        sum_sq_g_buf,
                        m,
                        n,
                        mn,
                        inner_numel,
                        outer,
                        lr,
                        beta1,
                        inv_bc1,
                        inv_bc2,
                        eps,
                        weight_decay,
                        gamma,
                        delta,
                        lambda_ngd,
                        u_scale,
                        P_DTYPE_ID=p_d_id,
                        G_DTYPE_ID=g_d_id,
                        M_DTYPE_ID=m_d_id,
                        USE_GRMS=use_grms,
                        SINGLE_SLICE=single_slice,
                        USE_BETA1=use_beta1,
                        HAS_WD=has_wd,
                        HAS_GAMMA=has_gamma,
                        BLOCK_SIZE=BLOCK_LG,
                        num_warps=8,
                    )
                else:
                    _fused_non_kron_large_batched_kernel[(triton.cdiv(mn, BLOCK_LG), K)](
                        bucket.p_ptrs,
                        grad_ptrs,
                        bucket.m_ptrs,
                        bucket.v_ptrs,
                        bucket.sref_ptrs,
                        sum_sq_g_buf,
                        mn,
                        inner_numel,
                        outer,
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
                        u_scale,
                        P_DTYPE_ID=p_d_id,
                        G_DTYPE_ID=g_d_id,
                        M_DTYPE_ID=m_d_id,
                        USE_GRMS=use_grms,
                        SINGLE_SLICE=single_slice,
                        USE_BETA1=use_beta1,
                        HAS_WD=has_wd,
                        HAS_GAMMA=has_gamma,
                        BLOCK_SIZE=BLOCK_LG,
                        num_warps=8,
                    )

            # 3) Shape-bucketed batched SOAP V2
            for (device, m, n, inner_numel, side, p_dtype, g_dtype), (params, grads, states) in soap_groups.items():
                bkey = (group_idx, device, m, n, inner_numel, side, p_dtype, g_dtype)
                bucket = self._soap_buckets.get(bkey)
                if bucket is None or not bucket.matches(params, states):
                    bucket = _SOAPBucketV2(device, params, states, m, n, side, q_dtype, cov_dtype, factored_v)
                    self._soap_buckets[bkey] = bucket
                else:
                    bucket.sync_state_views(states)

                K = bucket.K
                mn = m * n
                outer = mn // inner_numel
                single_slice = outer == 1
                grad_ptrs = bucket.sync_grads(grads)

                step0 = states[0]["step"]
                all_q_none = all(
                    ("L" in side and s["Q_L"] is None) or ("R" in side and s["Q_R"] is None)
                    for s in states
                )
                inv_bc1 = (1.0 / (1.0 - (beta1 ** step0))) if use_beta1 else 1.0
                inv_bc2 = 1.0 / (1.0 - (beta2 ** step0))

                need_init_q = all_q_none and (step0 >= q_init_step)
                need_qr_step = (not all_q_none) and (step0 > q_init_step) and (step0 % kron_freq == 0)
                use_basis = (not all_q_none) or need_init_q
                need_cov = (step0 == 1) or (step0 % cov_freq == 0) or need_qr_step

                d_L = m if "L" in side else 0
                d_R = n if "R" in side else 0
                max_d = max(d_L, d_R) if (need_init_q or need_qr_step) else 0
                dd_max = max_d * max_d
                n_mat_ws = (2 if q_dtype == torch.float32 else 3) if need_qr_step else (1 if need_init_q else 0)
                if n_mat_ws > 0:
                    qr_chunk_k = min(K, max(1, _MAX_QR_WS_FLOATS // max(1, n_mat_ws * dd_max)))
                else:
                    qr_chunk_k = 0

                need_grms_sc = K * outer if use_grms else 0
                need_fact_sc = (K * (m + n + 1)) if factored_v else 0
                need_scalars = need_grms_sc + need_fact_sc
                need_soap = (K * mn) if use_bf16_soap else (2 * K * mn)
                need_tr = qr_chunk_k
                need_qr_mat = n_mat_ws * qr_chunk_k * dd_max
                need_eig = qr_chunk_k * max_d if need_qr_step else 0
                need_idx = K * (d_L + d_R) if need_qr_step else 0

                ws = self._get_workspace(
                    device, need_scalars, need_soap, need_tr, need_qr_mat, need_eig, need_idx
                )

                sc = ws["scalar_buf"]
                sum_sq_g_buf = sc[: max(1, need_grms_sc)]
                g_d_id = _dtype_id(g_dtype)
                p_d_id = _dtype_id(p_dtype)

                if need_grms_sc + (K * (m + n) if factored_v else 0) > 0:
                    sc[: need_grms_sc + (K * (m + n) if factored_v else 0)].zero_()

                if use_grms:
                    _sum_sq_reduce_batched_kernel[(triton.cdiv(inner_numel, BLOCK_LARGE), K * outer)](
                        grad_ptrs,
                        sum_sq_g_buf,
                        inner_numel,
                        outer,
                        G_DTYPE_ID=g_d_id,
                        BLOCK_SIZE=BLOCK_LARGE,
                        num_warps=8,
                    )

                soap_buf = ws["soap_buf"]
                grid_2d = (triton.cdiv(mn, BLOCK_LARGE), K)

                if use_bf16_soap:
                    q_flat = soap_buf[: K * mn].view(torch.bfloat16)
                    q0 = q_flat[: K * mn].view(K, m, n)
                    q1 = q_flat[K * mn : 2 * K * mn].view(K, m, n)
                    stage1_out = q0
                else:
                    buf0 = soap_buf[0 : K * mn].view(K, m, n)
                    buf2 = soap_buf[K * mn : 2 * K * mn].view(K, m, n)
                    stage1_out = buf0

                _soap_stage1_v2_kernel[grid_2d](
                    grad_ptrs,
                    stage1_out,
                    sum_sq_g_buf,
                    mn,
                    inner_numel,
                    outer,
                    G_DTYPE_ID=g_d_id,
                    USE_GRMS=use_grms,
                    SINGLE_SLICE=single_slice,
                    OUT_BF16=use_bf16_soap,
                    BLOCK_SIZE=BLOCK_LARGE,
                    num_warps=8,
                )

                if need_cov:
                    bucket.cov_steps += 1
                    eff_freq = 1 if step0 == 1 else cov_freq
                    beta_cov_eff = beta_cov ** eff_freq
                    alpha_cov = 1.0 - beta_cov_eff
                    if stage1_out.dtype == cov_dtype:
                        if bucket.L_ema is not None:
                            bucket.L_ema.baddbmm_(
                                stage1_out, stage1_out.transpose(1, 2), beta=beta_cov_eff, alpha=alpha_cov / n
                            )
                        if bucket.R_ema is not None:
                            bucket.R_ema.baddbmm_(
                                stage1_out.transpose(1, 2), stage1_out, beta=beta_cov_eff, alpha=alpha_cov / m
                            )
                    else:
                        c_cov = max(1, min(K, (4 * 1024 * 1024) // max(1, mn)))
                        for s in range(0, K, c_cov):
                            e = min(s + c_cov, K)
                            g_c = stage1_out[s:e].to(cov_dtype)
                            if bucket.L_ema is not None:
                                bucket.L_ema[s:e].baddbmm_(
                                    g_c, g_c.transpose(1, 2), beta=beta_cov_eff, alpha=alpha_cov / n
                                )
                            if bucket.R_ema is not None:
                                bucket.R_ema[s:e].baddbmm_(
                                    g_c.transpose(1, 2), g_c, beta=beta_cov_eff, alpha=alpha_cov / m
                                )
                            del g_c

                if need_init_q:
                    beta_cov_eff = beta_cov if bucket.cov_steps == 1 else (beta_cov ** cov_freq)
                    inv_bc_cov = 1.0 / (1.0 - (beta_cov_eff ** bucket.cov_steps))
                    if bucket.L_ema is not None:
                        _init_eigenbasis_batched(bucket.L_ema, inv_bc_cov, bucket.Q_L, ws["tr_buf"], ws["qr_mat_buf"])
                    if bucket.R_ema is not None:
                        _init_eigenbasis_batched(bucket.R_ema, inv_bc_cov, bucket.Q_R, ws["tr_buf"], ws["qr_mat_buf"])
                    bucket.bind_q_views(states)
                    if step0 > 1 and use_beta1:
                        self._rotate_m_chunked(
                            bucket, bucket.Q_L, bucket.Q_R, m, n, mn, m_d_id, forward=True, BLOCK_LARGE=BLOCK_LARGE
                        )
                    if step0 > 1 and not factored_v:
                        c_v = max(1, min(K, (4 * 1024 * 1024) // max(1, mn)))
                        v_buf = torch.empty((c_v, m, n), device=device, dtype=torch.float32)
                        v_tmp = torch.empty((c_v, m, n), device=device, dtype=torch.float32)
                        for s in range(0, K, c_v):
                            e = min(s + c_v, K)
                            kc = e - s
                            grid_c = (triton.cdiv(mn, BLOCK_LARGE), kc)
                            _copy_ptrs_to_3d_typed_kernel[grid_c](
                                bucket.v_ptrs[s:e], v_buf[:kc], mn, SRC_DTYPE_ID=0, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                            )
                            if side == "LR":
                                torch.bmm(v_buf[:kc], bucket.Q_R[s:e].float().square(), out=v_tmp[:kc])
                                torch.bmm(bucket.Q_L[s:e].float().square().transpose(1, 2), v_tmp[:kc], out=v_buf[:kc])
                            elif side == "L":
                                torch.bmm(bucket.Q_L[s:e].float().square().transpose(1, 2), v_buf[:kc], out=v_tmp[:kc])
                                v_buf[:kc].copy_(v_tmp[:kc])
                            else:
                                torch.bmm(v_buf[:kc], bucket.Q_R[s:e].float().square(), out=v_tmp[:kc])
                                v_buf[:kc].copy_(v_tmp[:kc])
                            _copy_3d_to_ptrs_typed_kernel[grid_c](
                                v_buf[:kc], bucket.v_ptrs[s:e], mn, DST_DTYPE_ID=0, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                            )
                        del v_buf, v_tmp
                elif need_qr_step:
                    beta_cov_eff = beta_cov ** cov_freq
                    inv_bc_cov = 1.0 / (1.0 - (beta_cov_eff ** bucket.cov_steps))

                    c_m = max(1, min(K, (4 * 1024 * 1024) // max(1, mn)))
                    m_single_chunk = use_beta1 and (c_m == K)
                    if m_single_chunk:
                        m_hold = torch.empty((K, m, n), device=device, dtype=torch.float32)
                        m_tmp = torch.empty((K, m, n), device=device, dtype=torch.float32)
                        _copy_ptrs_to_3d_typed_kernel[grid_2d](
                            bucket.m_ptrs, m_hold, mn, SRC_DTYPE_ID=m_d_id, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                        )
                        ql_f = bucket.Q_L.float() if bucket.Q_L is not None else None
                        qr_f = bucket.Q_R.float() if bucket.Q_R is not None else None
                        self._rotate_m_bmm(side, m_hold, m_tmp, ql_f, qr_f, forward=False)
                    elif use_beta1:
                        self._rotate_m_chunked(
                            bucket, bucket.Q_L, bucket.Q_R, m, n, mn, m_d_id, forward=False, BLOCK_LARGE=BLOCK_LARGE
                        )

                    idx_L = ws["idx_buf"][: K * d_L].view(K, d_L) if d_L > 0 else ws["idx_buf"][:1]
                    idx_R = ws["idx_buf"][K * d_L : K * (d_L + d_R)].view(K, d_R) if d_R > 0 else ws["idx_buf"][:1]
                    if bucket.L_ema is not None:
                        _qr_step_basis_batched(
                            bucket.L_ema, bucket.Q_L, inv_bc_cov, idx_L, ws["tr_buf"], ws["qr_mat_buf"], ws["eig_buf"]
                        )
                    if bucket.R_ema is not None:
                        _qr_step_basis_batched(
                            bucket.R_ema, bucket.Q_R, inv_bc_cov, idx_R, ws["tr_buf"], ws["qr_mat_buf"], ws["eig_buf"]
                        )

                    if m_single_chunk:
                        ql_f = bucket.Q_L.float() if bucket.Q_L is not None else None
                        qr_f = bucket.Q_R.float() if bucket.Q_R is not None else None
                        self._rotate_m_bmm(side, m_hold, m_tmp, ql_f, qr_f, forward=True)
                        _copy_3d_to_ptrs_typed_kernel[grid_2d](
                            m_hold, bucket.m_ptrs, mn, DST_DTYPE_ID=m_d_id, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                        )
                        del m_hold, m_tmp
                    elif use_beta1:
                        self._rotate_m_chunked(
                            bucket, bucket.Q_L, bucket.Q_R, m, n, mn, m_d_id, forward=True, BLOCK_LARGE=BLOCK_LARGE
                        )

                    if factored_v:
                        if d_L > 0:
                            bucket.v_L.copy_(torch.gather(bucket.v_L, 1, idx_L))
                        if d_R > 0:
                            bucket.v_R.copy_(torch.gather(bucket.v_R, 1, idx_R))
                    else:
                        c_v = max(1, min(K, (4 * 1024 * 1024) // max(1, mn)))
                        v_buf = torch.empty((c_v, m, n), device=device, dtype=torch.float32)
                        for s in range(0, K, c_v):
                            e = min(s + c_v, K)
                            kc = e - s
                            grid_c = (triton.cdiv(mn, BLOCK_LARGE), kc)
                            _soap_permute_v_gather_v2_kernel[grid_c](
                                bucket.v_ptrs[s:e],
                                idx_L[s:e] if d_L > 0 else idx_L,
                                idx_R[s:e] if d_R > 0 else idx_R,
                                v_buf[:kc],
                                m,
                                n,
                                mn,
                                PERMUTE_L=(d_L > 0),
                                PERMUTE_R=(d_R > 0),
                                BLOCK_SIZE=BLOCK_LARGE,
                                num_warps=8,
                            )
                            _copy_3d_to_ptrs_typed_kernel[grid_c](
                                v_buf[:kc], bucket.v_ptrs[s:e], mn, DST_DTYPE_ID=0, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
                            )
                        del v_buf

                if use_basis:
                    Q_L, Q_R = bucket.Q_L, bucket.Q_R
                    if use_bf16_soap:
                        if side == "LR":
                            torch.bmm(q0, Q_R, out=q1)
                            torch.bmm(Q_L.transpose(1, 2), q1, out=q0)
                            g_rot_t, u_rot_t = q0, q1
                        elif side == "L":
                            torch.bmm(Q_L.transpose(1, 2), q0, out=q1)
                            g_rot_t, u_rot_t = q1, q0
                        else:
                            torch.bmm(q0, Q_R, out=q1)
                            g_rot_t, u_rot_t = q1, q0
                        u_out_bf16 = True
                    else:
                        if side == "LR":
                            torch.bmm(buf0, Q_R, out=buf2)
                            torch.bmm(Q_L.transpose(1, 2), buf2, out=buf0)
                        elif side == "L":
                            torch.bmm(Q_L.transpose(1, 2), buf0, out=buf2)
                            buf0.copy_(buf2)
                        else:
                            torch.bmm(buf0, Q_R, out=buf2)
                            buf0.copy_(buf2)
                        g_rot_t, u_rot_t = buf0, buf2
                        u_out_bf16 = False
                else:
                    if use_bf16_soap:
                        g_rot_t, u_rot_t = q0, q1
                        u_out_bf16 = True
                    else:
                        g_rot_t, u_rot_t = buf0, buf2
                        u_out_bf16 = False

                if factored_v:
                    row_tmp = sc[need_grms_sc : need_grms_sc + K * m]
                    col_tmp = sc[need_grms_sc + K * m : need_grms_sc + K * (m + n)]
                    v_mean_buf = sc[need_grms_sc + K * (m + n) : need_grms_sc + K * (m + n) + K]
                    _soap_factored_v_stats_kernel[(triton.cdiv(m, 64), triton.cdiv(n, 64), K)](
                        g_rot_t, row_tmp, col_tmp, m, n, mn, TILE_R=64, TILE_C=64, num_warps=8
                    )
                    _factored_v_ema_update_kernel[(K,)](
                        row_tmp,
                        col_tmp,
                        bucket.v_L,
                        bucket.v_R,
                        v_mean_buf,
                        m,
                        n,
                        beta2,
                        inv_bc2,
                        BLOCK_SIZE=1024,
                        num_warps=4,
                    )
                    v_L_arg, v_R_arg, v_mean_arg = bucket.v_L, bucket.v_R, v_mean_buf
                else:
                    v_L_arg = v_R_arg = v_mean_arg = sc[:1]

                _soap_stage2_v2_kernel[grid_2d](
                    g_rot_t,
                    bucket.m_ptrs,
                    bucket.v_ptrs,
                    v_L_arg,
                    v_R_arg,
                    v_mean_arg,
                    u_rot_t,
                    n,
                    mn,
                    beta1,
                    beta2,
                    inv_bc1,
                    inv_bc2,
                    eps,
                    u_scale,
                    USE_BETA1=use_beta1,
                    M_DTYPE_ID=m_d_id,
                    FACTORED_V=factored_v,
                    U_OUT_BF16=u_out_bf16,
                    BLOCK_SIZE=BLOCK_LARGE,
                    num_warps=8,
                )

                if use_basis:
                    if use_bf16_soap:
                        if side == "LR":
                            torch.bmm(u_rot_t, Q_R.transpose(1, 2), out=q0)
                            torch.bmm(Q_L, q0, out=q1)
                        elif side == "L":
                            torch.bmm(Q_L, u_rot_t, out=q1)
                        else:
                            torch.bmm(u_rot_t, Q_R.transpose(1, 2), out=q1)
                        u_precond_t = q1
                    else:
                        if side == "LR":
                            torch.bmm(buf2, Q_R.transpose(1, 2), out=buf0)
                            torch.bmm(Q_L, buf0, out=buf2)
                        elif side == "L":
                            torch.bmm(Q_L, buf2, out=buf0)
                            buf2.copy_(buf0)
                        else:
                            torch.bmm(buf2, Q_R.transpose(1, 2), out=buf0)
                            buf2.copy_(buf0)
                        u_precond_t = buf2
                else:
                    u_precond_t = u_rot_t

                _soap_stage3_v2_kernel[grid_2d](
                    bucket.p_ptrs,
                    u_precond_t,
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