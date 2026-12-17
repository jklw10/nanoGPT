from __future__ import annotations
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# =====================================================================
# 1. Shared Triton Kernels
# =====================================================================

@triton.jit
def _scatter_stats_kernel(
    X_ptr, assign_ptr, w_ptr,
    sumx_ptr, sumx2_ptr, wsum_ptr, cnt_ptr,
    N, D,
    stride_xn, stride_xd,
    stride_sn, stride_sd,
    COMPUTE_VAR: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass sorted-tile weighted sums (and optional E[X^2] for K-Vars)."""
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    a = tl.load(assign_ptr + n_offs, mask=n_mask, other=0)
    w = tl.load(w_ptr + n_offs, mask=n_mask, other=0.0)

    c_first = tl.load(assign_ptr + pid_n * BLOCK_N)
    last_idx = tl.minimum((pid_n + 1) * BLOCK_N - 1, N - 1)
    c_last = tl.load(assign_ptr + last_idx)

    x = tl.load(
        X_ptr + n_offs.to(tl.int64)[:, None] * stride_xn + d_offs.to(tl.int64)[None, :] * stride_xd,
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    if c_first == c_last:
        wx = x * w[:, None]
        c_off = c_first.to(tl.int64) * stride_sn + d_offs.to(tl.int64) * stride_sd
        tl.atomic_add(sumx_ptr + c_off, tl.sum(wx, axis=0), mask=d_mask)
        if COMPUTE_VAR:
            tl.atomic_add(sumx2_ptr + c_off, tl.sum(wx * x, axis=0), mask=d_mask)
        if pid_d == 0:
            tl.atomic_add(wsum_ptr + c_first, tl.sum(w, axis=0))
            tl.atomic_add(cnt_ptr + c_first, tl.sum(n_mask.to(tl.float32), axis=0))
    elif c_last - c_first <= 16:
        c = c_first
        while c <= c_last:
            mask_c = n_mask & (a == c)
            if tl.sum(mask_c.to(tl.int32), axis=0) > 0:
                w_c = tl.where(mask_c, w, 0.0)
                wx_c = x * w_c[:, None]
                c_off = c.to(tl.int64) * stride_sn + d_offs.to(tl.int64) * stride_sd
                tl.atomic_add(sumx_ptr + c_off, tl.sum(wx_c, axis=0), mask=d_mask)
                if COMPUTE_VAR:
                    tl.atomic_add(sumx2_ptr + c_off, tl.sum(wx_c * x, axis=0), mask=d_mask)
                if pid_d == 0:
                    tl.atomic_add(wsum_ptr + c, tl.sum(w_c, axis=0))
                    tl.atomic_add(cnt_ptr + c, tl.sum(mask_c.to(tl.float32), axis=0))
            c += 1
    else:
        wx = x * w[:, None]
        a_off = a.to(tl.int64)[:, None] * stride_sn + d_offs.to(tl.int64)[None, :] * stride_sd
        m2d = n_mask[:, None] & d_mask[None, :]
        tl.atomic_add(sumx_ptr + a_off, wx, mask=m2d)
        if COMPUTE_VAR:
            tl.atomic_add(sumx2_ptr + a_off, wx * x, mask=m2d)
        if pid_d == 0:
            tl.atomic_add(wsum_ptr + a, w, mask=n_mask)
            tl.atomic_add(cnt_ptr + a, n_mask.to(tl.float32), mask=n_mask)


@triton.jit
def _proj_axes_kernel(
    X_ptr, assign_ptr,
    V1_ptr, V2_ptr,
    p1_ptr, p2_ptr,
    N, D,
    stride_xn, stride_xd,
    stride_vn, stride_vd,
    NUM_AXES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Projects sorted X_ord onto 1 or 2 per-cluster axes in a single pass."""
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    a = tl.load(assign_ptr + n_offs, mask=n_mask, other=0)
    c_first = tl.load(assign_ptr + pid_n * BLOCK_N)
    last_idx = tl.minimum((pid_n + 1) * BLOCK_N - 1, N - 1)
    c_last = tl.load(assign_ptr + last_idx)

    acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)

    for d0 in range(0, D, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        x = tl.load(
            X_ptr + n_offs.to(tl.int64)[:, None] * stride_xn + d_offs.to(tl.int64)[None, :] * stride_xd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if c_first == c_last:
            v1_c = tl.load(V1_ptr + c_first.to(tl.int64) * stride_vn + d_offs.to(tl.int64) * stride_vd, mask=d_mask, other=0.0)
            acc1 += tl.sum(x * v1_c[None, :], axis=1)
            if NUM_AXES == 2:
                v2_c = tl.load(V2_ptr + c_first.to(tl.int64) * stride_vn + d_offs.to(tl.int64) * stride_vd, mask=d_mask, other=0.0)
                acc2 += tl.sum(x * v2_c[None, :], axis=1)
        else:
            v1_a = tl.load(
                V1_ptr + a.to(tl.int64)[:, None] * stride_vn + d_offs.to(tl.int64)[None, :] * stride_vd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            acc1 += tl.sum(x * v1_a, axis=1)
            if NUM_AXES == 2:
                v2_a = tl.load(
                    V2_ptr + a.to(tl.int64)[:, None] * stride_vn + d_offs.to(tl.int64)[None, :] * stride_vd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                acc2 += tl.sum(x * v2_a, axis=1)

    tl.store(p1_ptr + n_offs, acc1, mask=n_mask)
    if NUM_AXES == 2:
        tl.store(p2_ptr + n_offs, acc2, mask=n_mask)


@triton.jit
def _proj_sub_weight_2axes_kernel(
    X_ptr, assign_ptr,
    V1_ptr, V2_ptr,
    mv1_ptr, mv2_ptr, w_ptr,
    out1_ptr, out2_ptr,
    N, D,
    stride_xn, stride_xd,
    stride_vn, stride_vd,
    APPLY_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused 2-axis projection, centroid-dot subtraction, and optional sample weighting."""
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N
    n_offs = n0 + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    c_first = tl.load(assign_ptr + n0)
    last_idx = tl.minimum(n0 + BLOCK_N - 1, N - 1)
    c_last = tl.load(assign_ptr + last_idx)

    acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)

    if c_first == c_last:
        c_row = c_first.to(tl.int64) * stride_vn
        for d0 in range(0, D, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            x = tl.load(
                X_ptr + n_offs.to(tl.int64)[:, None] * stride_xn + d_offs.to(tl.int64)[None, :] * stride_xd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            v1_c = tl.load(V1_ptr + c_row + d_offs.to(tl.int64) * stride_vd, mask=d_mask, other=0.0)
            v2_c = tl.load(V2_ptr + c_row + d_offs.to(tl.int64) * stride_vd, mask=d_mask, other=0.0)
            acc1 += tl.sum(x * v1_c[None, :], axis=1)
            acc2 += tl.sum(x * v2_c[None, :], axis=1)
        mv1 = tl.zeros((BLOCK_N,), dtype=tl.float32) + tl.load(mv1_ptr + c_first)
        mv2 = tl.zeros((BLOCK_N,), dtype=tl.float32) + tl.load(mv2_ptr + c_first)
    else:
        a = tl.load(assign_ptr + n_offs, mask=n_mask, other=0)
        a_row = a.to(tl.int64)[:, None] * stride_vn
        for d0 in range(0, D, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            m2d = n_mask[:, None] & d_mask[None, :]
            x = tl.load(
                X_ptr + n_offs.to(tl.int64)[:, None] * stride_xn + d_offs.to(tl.int64)[None, :] * stride_xd,
                mask=m2d,
                other=0.0,
            ).to(tl.float32)
            v1_a = tl.load(V1_ptr + a_row + d_offs.to(tl.int64)[None, :] * stride_vd, mask=m2d, other=0.0)
            v2_a = tl.load(V2_ptr + a_row + d_offs.to(tl.int64)[None, :] * stride_vd, mask=m2d, other=0.0)
            acc1 += tl.sum(x * v1_a, axis=1)
            acc2 += tl.sum(x * v2_a, axis=1)
        mv1 = tl.load(mv1_ptr + a, mask=n_mask, other=0.0)
        mv2 = tl.load(mv2_ptr + a, mask=n_mask, other=0.0)

    z1 = acc1 - mv1
    z2 = acc2 - mv2
    if APPLY_W:
        w = tl.load(w_ptr + n_offs, mask=n_mask, other=0.0)
        z1 = z1 * w
        z2 = z2 * w

    tl.store(out1_ptr + n_offs, z1, mask=n_mask)
    tl.store(out2_ptr + n_offs, z2, mask=n_mask)


@triton.jit
def _scatter_2axes_kernel(
    X_ptr, assign_ptr,
    buf1_ptr, buf2_ptr,
    out1_ptr, out2_ptr,
    s1_ptr, s2_ptr,
    N, D,
    stride_xn, stride_xd,
    stride_on, stride_od,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Dual power-iteration scatter: raw_V1 += X * buf1, raw_V2 += X * buf2."""
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    a = tl.load(assign_ptr + n_offs, mask=n_mask, other=0)
    b1 = tl.load(buf1_ptr + n_offs, mask=n_mask, other=0.0)
    b2 = tl.load(buf2_ptr + n_offs, mask=n_mask, other=0.0)

    c_first = tl.load(assign_ptr + pid_n * BLOCK_N)
    last_idx = tl.minimum((pid_n + 1) * BLOCK_N - 1, N - 1)
    c_last = tl.load(assign_ptr + last_idx)

    x = tl.load(
        X_ptr + n_offs.to(tl.int64)[:, None] * stride_xn + d_offs.to(tl.int64)[None, :] * stride_xd,
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    if c_first == c_last:
        c_off = c_first.to(tl.int64) * stride_on + d_offs.to(tl.int64) * stride_od
        tl.atomic_add(out1_ptr + c_off, tl.sum(x * b1[:, None], axis=0), mask=d_mask)
        tl.atomic_add(out2_ptr + c_off, tl.sum(x * b2[:, None], axis=0), mask=d_mask)
        if pid_d == 0:
            tl.atomic_add(s1_ptr + c_first, tl.sum(b1, axis=0))
            tl.atomic_add(s2_ptr + c_first, tl.sum(b2, axis=0))
    elif c_last - c_first <= 16:
        c = c_first
        while c <= c_last:
            mask_c = n_mask & (a == c)
            if tl.sum(mask_c.to(tl.int32), axis=0) > 0:
                b1_c = tl.where(mask_c, b1, 0.0)
                b2_c = tl.where(mask_c, b2, 0.0)
                c_off = c.to(tl.int64) * stride_on + d_offs.to(tl.int64) * stride_od
                tl.atomic_add(out1_ptr + c_off, tl.sum(x * b1_c[:, None], axis=0), mask=d_mask)
                tl.atomic_add(out2_ptr + c_off, tl.sum(x * b2_c[:, None], axis=0), mask=d_mask)
                if pid_d == 0:
                    tl.atomic_add(s1_ptr + c, tl.sum(b1_c, axis=0))
                    tl.atomic_add(s2_ptr + c, tl.sum(b2_c, axis=0))
            c += 1
    else:
        a_off = a.to(tl.int64)[:, None] * stride_on + d_offs.to(tl.int64)[None, :] * stride_od
        m2d = n_mask[:, None] & d_mask[None, :]
        tl.atomic_add(out1_ptr + a_off, x * b1[:, None], mask=m2d)
        tl.atomic_add(out2_ptr + a_off, x * b2[:, None], mask=m2d)
        if pid_d == 0:
            tl.atomic_add(s1_ptr + a, b1, mask=n_mask)
            tl.atomic_add(s2_ptr + a, b2, mask=n_mask)


@triton.jit
def _mode_track_2d_kernel(
    u1_ptr, u2_ptr, w_ptr,
    starts_ptr, ends_ptr, wsum_safe_ptr,
    del1_ptr, del2_ptr,
    BLOCK_N: tl.constexpr,
):
    """Runs all 3 iterations of 2D mode tracking per cluster in 1 kernel."""
    c = tl.program_id(0)
    start = tl.load(starts_ptr + c)
    end = tl.load(ends_ptr + c)
    if start >= end:
        tl.store(del1_ptr + c, 1.0)
        tl.store(del2_ptr + c, 0.0)
        return

    n_iter = (end - start + BLOCK_N - 1) // BLOCK_N
    wsum_safe = tl.load(wsum_safe_ptr + c)

    var1 = 0.0
    for it in range(0, n_iter):
        offs = start + it * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < end
        u1 = tl.load(u1_ptr + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        var1 += tl.sum(w * u1 * u1, axis=0)

    sig1 = tl.sqrt(tl.maximum(var1 / wsum_safe, 1e-12))
    cA1, cA2 = -0.75 * sig1, 0.0
    cB1, cB2 = 0.75 * sig1, 0.0

    for _ in range(3):
        swA = 0.0
        swB = 0.0
        sA1, sA2 = 0.0, 0.0
        sB1, sB2 = 0.0, 0.0
        for it in range(0, n_iter):
            offs = start + it * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = offs < end
            u1 = tl.load(u1_ptr + offs, mask=mask, other=0.0)
            u2 = tl.load(u2_ptr + offs, mask=mask, other=0.0)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0)

            dA2 = (u1 - cA1) * (u1 - cA1) + (u2 - cA2) * (u2 - cA2)
            dB2 = (u1 - cB1) * (u1 - cB1) + (u2 - cB2) * (u2 - cB2)
            is_B = mask & (dB2 < dA2)
            wB = tl.where(is_B, w, 0.0)
            wA = tl.where(mask & (~is_B), w, 0.0)

            swA += tl.sum(wA, axis=0)
            swB += tl.sum(wB, axis=0)
            sA1 += tl.sum(wA * u1, axis=0)
            sA2 += tl.sum(wA * u2, axis=0)
            sB1 += tl.sum(wB * u1, axis=0)
            sB2 += tl.sum(wB * u2, axis=0)

        swA_safe = tl.maximum(swA, 1e-6)
        swB_safe = tl.maximum(swB, 1e-6)
        cA1, cA2 = sA1 / swA_safe, sA2 / swA_safe
        cB1, cB2 = sB1 / swB_safe, sB2 / swB_safe

    tl.store(del1_ptr + c, cB1 - cA1)
    tl.store(del2_ptr + c, cB2 - cA2)


@triton.jit
def _kde_hist_kernel(
    proj_ptr, w_ptr, is_B_ptr,
    starts_ptr, ends_ptr,
    mu_v_ptr, wsum_safe_ptr,
    lo_v_ptr, span_ptr, std_p_ptr,
    histA_ptr, histB_ptr,
    NUM_BINS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Per-cluster variance, outlier-safe bounds (+-18 sigma cap), and split-half histogram."""
    c = tl.program_id(0)
    start = tl.load(starts_ptr + c)
    end = tl.load(ends_ptr + c)
    mu_v = tl.load(mu_v_ptr + c)

    if start >= end:
        tl.store(lo_v_ptr + c, mu_v - 1e-4)
        tl.store(span_ptr + c, 2e-4)
        tl.store(std_p_ptr + c, 1e-6)
        return

    n_iter = (end - start + BLOCK_N - 1) // BLOCK_N
    wsum_safe = tl.load(wsum_safe_ptr + c)

    var_num = 0.0
    p_min_acc = 1e30
    p_max_acc = -1e30

    for it in range(0, n_iter):
        offs = start + it * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < end
        p = tl.load(proj_ptr + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)

        diff = p - mu_v
        var_num += tl.sum(tl.where(mask, w * diff * diff, 0.0), axis=0)

        inlier = mask & (w >= 0.5)
        p_min_acc = tl.minimum(p_min_acc, tl.min(tl.where(inlier, p, 1e30), axis=0))
        p_max_acc = tl.maximum(p_max_acc, tl.max(tl.where(inlier, p, -1e30), axis=0))

    std_p = tl.sqrt(tl.maximum(var_num / wsum_safe, 1e-12))
    has_inlier = p_min_acc <= p_max_acc
    p_min_in = tl.where(has_inlier, p_min_acc, mu_v)
    p_max_in = tl.where(has_inlier, p_max_acc, mu_v)

    lo_v = tl.maximum(tl.minimum(mu_v - 4.0 * std_p, p_min_in), mu_v - 18.0 * std_p)
    hi_v = tl.minimum(tl.maximum(mu_v + 4.0 * std_p, p_max_in), mu_v + 18.0 * std_p)
    span = tl.maximum(hi_v - lo_v, 2e-4)

    tl.store(lo_v_ptr + c, lo_v)
    tl.store(span_ptr + c, span)
    tl.store(std_p_ptr + c, std_p)

    max_bin = float(NUM_BINS - 1)
    base_c = c * NUM_BINS

    for it in range(0, n_iter):
        offs = start + it * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < end
        p = tl.load(proj_ptr + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        is_B = tl.load(is_B_ptr + offs, mask=mask, other=0.0)

        raw_pos = (p - lo_v) / span * max_bin
        in_bounds = mask & (raw_pos >= 0.0) & (raw_pos <= max_bin)
        pos = tl.minimum(tl.maximum(raw_pos, 0.0), max_bin - 1e-4)

        b0 = pos.to(tl.int32)
        b1 = tl.minimum(b0 + 1, NUM_BINS - 1)
        frac = pos - b0.to(tl.float32)

        w_in = tl.where(in_bounds, w, 0.0)
        w0 = w_in * (1.0 - frac)
        w1 = w_in * frac
        is_A = 1.0 - is_B

        tl.atomic_add(histA_ptr + base_c + b0, w0 * is_A, mask=in_bounds)
        tl.atomic_add(histA_ptr + base_c + b1, w1 * is_A, mask=in_bounds)
        tl.atomic_add(histB_ptr + base_c + b0, w0 * is_B, mask=in_bounds)
        tl.atomic_add(histB_ptr + base_c + b1, w1 * is_B, mask=in_bounds)


@triton.jit
def _split_centroids_kernel(
    X_ptr, assign_ptr, w_ptr, proj_ptr, thresh_ptr,
    sumL_ptr, sumR_ptr, wl_ptr, wr_ptr, cntL_ptr,
    N, D,
    stride_xn, stride_xd,
    stride_sn, stride_sd,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Computes left/right child centroids and weights in 1 pass over X_ord."""
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    a = tl.load(assign_ptr + n_offs, mask=n_mask, other=0)
    w = tl.load(w_ptr + n_offs, mask=n_mask, other=0.0)
    p = tl.load(proj_ptr + n_offs, mask=n_mask, other=0.0)

    c_first = tl.load(assign_ptr + pid_n * BLOCK_N)
    last_idx = tl.minimum((pid_n + 1) * BLOCK_N - 1, N - 1)
    c_last = tl.load(assign_ptr + last_idx)

    x = tl.load(
        X_ptr + n_offs.to(tl.int64)[:, None] * stride_xn + d_offs.to(tl.int64)[None, :] * stride_xd,
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    if c_first == c_last:
        th_c = tl.load(thresh_ptr + c_first)
        is_l_c = n_mask & (p < th_c)
        wl_c = tl.where(is_l_c, w, 0.0)
        wr_c = tl.where(n_mask & (~is_l_c), w, 0.0)
        c_off = c_first.to(tl.int64) * stride_sn + d_offs.to(tl.int64) * stride_sd

        tl.atomic_add(sumL_ptr + c_off, tl.sum(x * wl_c[:, None], axis=0), mask=d_mask)
        tl.atomic_add(sumR_ptr + c_off, tl.sum(x * wr_c[:, None], axis=0), mask=d_mask)
        if pid_d == 0:
            tl.atomic_add(wl_ptr + c_first, tl.sum(wl_c, axis=0))
            tl.atomic_add(wr_ptr + c_first, tl.sum(wr_c, axis=0))
            tl.atomic_add(cntL_ptr + c_first, tl.sum(is_l_c.to(tl.float32), axis=0))
    elif c_last - c_first <= 16:
        c = c_first
        while c <= c_last:
            mask_c = n_mask & (a == c)
            if tl.sum(mask_c.to(tl.int32), axis=0) > 0:
                th_c = tl.load(thresh_ptr + c)
                is_l_c = mask_c & (p < th_c)
                wl_c = tl.where(is_l_c, w, 0.0)
                wr_c = tl.where(mask_c & (~is_l_c), w, 0.0)
                c_off = c.to(tl.int64) * stride_sn + d_offs.to(tl.int64) * stride_sd

                tl.atomic_add(sumL_ptr + c_off, tl.sum(x * wl_c[:, None], axis=0), mask=d_mask)
                tl.atomic_add(sumR_ptr + c_off, tl.sum(x * wr_c[:, None], axis=0), mask=d_mask)
                if pid_d == 0:
                    tl.atomic_add(wl_ptr + c, tl.sum(wl_c, axis=0))
                    tl.atomic_add(wr_ptr + c, tl.sum(wr_c, axis=0))
                    tl.atomic_add(cntL_ptr + c, tl.sum(is_l_c.to(tl.float32), axis=0))
            c += 1
    else:
        th_a = tl.load(thresh_ptr + a, mask=n_mask, other=0.0)
        is_l_a = n_mask & (p < th_a)
        wl_a = tl.where(is_l_a, w, 0.0)
        wr_a = tl.where(n_mask & (~is_l_a), w, 0.0)
        a_off = a.to(tl.int64)[:, None] * stride_sn + d_offs.to(tl.int64)[None, :] * stride_sd
        m2d = n_mask[:, None] & d_mask[None, :]

        tl.atomic_add(sumL_ptr + a_off, x * wl_a[:, None], mask=m2d)
        tl.atomic_add(sumR_ptr + a_off, x * wr_a[:, None], mask=m2d)
        if pid_d == 0:
            tl.atomic_add(wl_ptr + a, wl_a, mask=n_mask)
            tl.atomic_add(wr_ptr + a, wr_a, mask=n_mask)
            tl.atomic_add(cntL_ptr + a, is_l_a.to(tl.float32), mask=n_mask)


# =====================================================================
# 2. Shared GPU Primitives
# =====================================================================

@torch.no_grad()
def assign_and_weights(
    X_work: torch.Tensor,
    x_sq: torch.Tensor | None,
    M: torch.Tensor,
    robust_cap_q: float | None = None,
    spherical: bool = False,
    V_diag: torch.Tensor | None = None,
    cluster_w: torch.Tensor | None = None,
    X_sq_elem: torch.Tensor | None = None,
    compute_dist2: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Unified chunked assignment:
      - V_diag is None & spherical=False -> Euclidean
      - V_diag is None & spherical=True  -> Cosine / Spherical
      - V_diag is not None               -> Diagonal Mahalanobis (K-Vars)
    """
    n, d = X_work.shape
    m = M.shape[0]
    dev = X_work.device
    if spherical:
        robust_cap_q = None

    need_dist2 = compute_dist2 or (robust_cap_q is not None and n > 1)
    assign = torch.empty(n, device=dev, dtype=torch.int64)
    raw_dist2 = torch.empty(n, device=dev, dtype=torch.float32) if need_dist2 else None

    chunk = 32768
    if V_diag is not None:
        inv_v = 1.0 / V_diag.clamp(min=1e-6)
        mu_inv_v = M * inv_v
        log_det = torch.log(V_diag.clamp(min=1e-6)).sum(dim=1)
        log_pi = torch.log((cluster_w if cluster_w is not None else torch.ones(m, device=dev) / m).clamp(min=1e-9))
        c_bias = (M * mu_inv_v).sum(dim=1) + log_det - 2.0 * log_pi

        inv_v_T = inv_v.T.contiguous()
        mu_inv_v_T = mu_inv_v.T.contiguous()
        half_neg_bias = -0.5 * c_bias
        pen_term = log_det - 2.0 * log_pi

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            Xc = X_work[s:e]
            Xc2 = X_sq_elem[s:e] if X_sq_elem is not None else (Xc * Xc)
            scores = (Xc @ mu_inv_v_T) + half_neg_bias
            scores.addmm_(Xc2, inv_v_T, beta=1.0, alpha=-0.5)
            mx, idx = torch.max(scores, dim=1)
            assign[s:e] = idx
            if need_dist2:
                raw_dist2[s:e] = torch.clamp(-2.0 * mx - pen_term[idx], min=0.0)
    else:
        M_eval = F.normalize(M, p=2, dim=-1) if spherical else M
        half_x = X_work.dtype == torch.float16
        M_T = (M_eval.half() if half_x else M_eval).T.contiguous()
        c_half = None if spherical else 0.5 * torch.linalg.vector_norm(M_eval, dim=1).square()

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            if spherical:
                scores = torch.mm(X_work[s:e], M_T)
                if half_x:
                    scores = scores.float()
                mx, idx = torch.max(scores, dim=1)
                if need_dist2:
                    raw_dist2[s:e] = torch.clamp(2.0 - 2.0 * mx, min=0.0)
            else:
                scores = torch.mm(X_work[s:e], M_T)
                if half_x:
                    scores = scores.float()
                scores = scores - c_half
                mx, idx = torch.max(scores, dim=1)
                if need_dist2:
                    xsq_c = x_sq[s:e] if x_sq is not None else X_work[s:e].square().sum(dim=1)
                    raw_dist2[s:e] = torch.clamp(xsq_c - 2.0 * mx, min=0.0)
            assign[s:e] = idx

    if robust_cap_q is not None and n > 1:
        k_top = max(1, int(round((1.0 - robust_cap_q) * n)))
        cap = torch.topk(raw_dist2, k_top, largest=True).values[-1:].clamp(min=1e-6)
        if V_diag is not None:
            med_d2 = torch.median(raw_dist2).clamp(min=1e-6)
            cap = torch.minimum(cap, max(3.5, 12.0 / math.sqrt(max(1, d))) * med_d2)
        w_pt = torch.clamp(cap / torch.clamp(raw_dist2, min=1e-6), max=1.0)
    else:
        w_pt = torch.ones(n, device=dev, dtype=torch.float32)

    return assign, w_pt, raw_dist2


@torch.no_grad()
def sort_and_cluster_stats(
    X_work: torch.Tensor,
    assign: torch.Tensor,
    w_pt: torch.Tensor,
    is_B: torch.Tensor | None,
    m: int,
    C_fallback: torch.Tensor | None = None,
    spherical: bool = False,
    compute_var: bool = False,
    var_shrink: float = 8.0,
    var_floor: float = 1e-4,
    return_raw_mean: bool = False,
):
    n, d = X_work.shape
    dev = X_work.device

    assign_sorted, order = torch.sort(assign)
    assign_i32 = assign_sorted.to(torch.int32).contiguous()
    X_ord = X_work[order].contiguous()
    w_ord = w_pt[order].contiguous()
    is_B_ord = is_B[order].contiguous() if is_B is not None else None

    sums = torch.zeros((m, d), device=dev, dtype=torch.float32)
    sums2 = torch.zeros((m, d), device=dev, dtype=torch.float32) if compute_var else sums
    w_sum = torch.zeros(m, device=dev, dtype=torch.float32)
    cnt_f = torch.zeros(m, device=dev, dtype=torch.float32)

    BLOCK_N = 64
    BLOCK_D = 128 if d >= 64 else 64
    _scatter_stats_kernel[(triton.cdiv(n, BLOCK_N), triton.cdiv(d, BLOCK_D))](
        X_ord, assign_i32, w_ord,
        sums, sums2, w_sum, cnt_f,
        n, d,
        X_ord.stride(0), X_ord.stride(1),
        sums.stride(0), sums.stride(1),
        COMPUTE_VAR=compute_var, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )

    counts = cnt_f.to(torch.int32)
    ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    starts = ends - counts

    w_sum_safe = w_sum.clamp(min=1e-6)
    M_raw = sums / w_sum_safe.unsqueeze(1)
    if C_fallback is not None:
        M_raw = torch.where((counts >= 1).unsqueeze(1), M_raw, C_fallback)
    M = F.normalize(M_raw, p=2, dim=-1) if spherical else M_raw

    V_diag = None
    if compute_var:
        var_emp = torch.clamp(sums2 / w_sum_safe.unsqueeze(1) - M * M, min=0.0)
        var_iso = var_emp.mean(dim=1, keepdim=True)
        alpha = (var_shrink / (w_sum_safe + var_shrink)).unsqueeze(1)
        V_diag = (1.0 - alpha) * var_emp + alpha * var_iso + var_floor

    if return_raw_mean:
        return X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, M_raw, V_diag
    return X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, V_diag


@torch.no_grad()
def lloyd_refine(
    X_work: torch.Tensor,
    x_sq: torch.Tensor | None,
    M: torch.Tensor,
    steps: int,
    robust_cap_q: float | None = None,
    spherical: bool = False,
    min_child_w: float = 0.0,
    V_diag: torch.Tensor | None = None,
    cluster_w: torch.Tensor | None = None,
    var_shrink: float = 8.0,
    var_floor: float = 1e-4,
    precomp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    return_assign: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Unified weighted Lloyd / Diagonal-Gaussian Hard-EM refinement."""
    dev = X_work.device
    n, d = X_work.shape
    eff_robust = None if spherical else robust_cap_q
    last_assign = None
    pruned = False

    if V_diag is not None:
        if precomp is not None:
            g_mean, X_shift, X2_shift, X2_raw = precomp
        else:
            g_mean = X_work.mean(dim=0, keepdim=True)
            X_shift = X_work - g_mean
            X2_shift = X_shift * X_shift
            X2_raw = X_work * X_work
    else:
        g_mean = None
        X2_shift = None
        X2_raw = None

    for _ in range(steps):
        m = M.shape[0]
        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, M, eff_robust, spherical,
            V_diag=V_diag, cluster_w=cluster_w, X_sq_elem=X2_raw, compute_dist2=False,
        )
        last_assign = assign

        if eff_robust is None:
            w_sum = torch.bincount(assign, minlength=m).float()
            sums = torch.zeros((m, d), device=dev, dtype=torch.float32)
            sums.index_add_(0, assign, X_work)
            if V_diag is not None:
                sums2 = torch.zeros((m, d), device=dev, dtype=torch.float32)
                sums2.index_add_(0, assign, X2_shift)
        else:
            w_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign, w_pt)
            sums = torch.zeros((m, d), device=dev, dtype=torch.float32)
            sums.index_add_(0, assign, X_work * w_pt.unsqueeze(1))
            if V_diag is not None:
                sums2 = torch.zeros((m, d), device=dev, dtype=torch.float32)
                sums2.index_add_(0, assign, X2_shift * w_pt.unsqueeze(1))

        if m > 1 and min_child_w > 0.0:
            alive = w_sum >= min_child_w
            pruned = not bool(alive.all())
            if pruned:
                if not alive.any():
                    alive[w_sum.argmax()] = True
                w_alive = w_sum[alive]
                w_alive_safe = w_alive.clamp(min=1e-6)
                M_new = sums[alive] / w_alive_safe.unsqueeze(1)
                M_new = torch.where((w_alive > 0.0).unsqueeze(1), M_new, M[alive])
                if spherical:
                    M_new = F.normalize(M_new, p=2, dim=-1)
                M = M_new

                if V_diag is not None:
                    M_shift = M - g_mean
                    var_emp = torch.clamp(sums2[alive] / w_alive_safe.unsqueeze(1) - M_shift * M_shift, min=0.0)
                    var_iso = var_emp.mean(dim=1, keepdim=True)
                    alpha = (var_shrink / (w_alive_safe + var_shrink)).unsqueeze(1)
                    V_diag = (1.0 - alpha) * var_emp + alpha * var_iso + var_floor
                    cluster_w = w_alive / w_alive.sum().clamp(min=1e-6)
                continue

        pruned = False
        w_alive_safe = w_sum.clamp(min=1e-6)
        M_new = sums / w_alive_safe.unsqueeze(1)
        M_new = torch.where((w_sum > 0.0).unsqueeze(1), M_new, M)
        if spherical:
            M_new = F.normalize(M_new, p=2, dim=-1)
        M = M_new

        if V_diag is not None:
            M_shift = M - g_mean
            var_emp = torch.clamp(sums2 / w_alive_safe.unsqueeze(1) - M_shift * M_shift, min=0.0)
            var_iso = var_emp.mean(dim=1, keepdim=True)
            alpha = (var_shrink / (w_alive_safe + var_shrink)).unsqueeze(1)
            V_diag = (1.0 - alpha) * var_emp + alpha * var_iso + var_floor
            cluster_w = w_sum / w_sum.sum().clamp(min=1e-6)

    if return_assign and (last_assign is None or pruned or V_diag is not None):
        last_assign, _, _ = assign_and_weights(
            X_work, x_sq, M, None, spherical,
            V_diag=V_diag, cluster_w=cluster_w, X_sq_elem=X2_raw, compute_dist2=False,
        )
    return M, V_diag, cluster_w, (last_assign if return_assign else None)


@torch.no_grad()
def propose_vstar(
    X_ord: torch.Tensor,
    assign_i32: torch.Tensor,
    w_ord: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    w_sum_safe: torch.Tensor,
    M: torch.Tensor,
    prev_V: torch.Tensor | None = None,
    power_iters: int = 3,
    gen: torch.Generator | None = None,
    buf1: torch.Tensor | None = None,
    buf2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, d = X_ord.shape
    m = M.shape[0]
    dev = X_ord.device
    eff_iters = max(power_iters, 10 if m == 1 else (6 if m <= 4 else power_iters))

    if gen is not None:
        V1 = torch.randn((m, d), generator=gen, device=dev, dtype=torch.float32)
    else:
        V1 = torch.randn((m, d), device=dev, dtype=torch.float32)
    if prev_V is not None and d > 1:
        V1_orth = V1 - (V1 * prev_V).sum(dim=1, keepdim=True) * prev_V
        V1 = torch.where(V1_orth.norm(dim=1, keepdim=True) > 1e-3, V1_orth, V1)
    V1 = (V1 / (V1.norm(dim=1, keepdim=True) + 1e-9)).contiguous()

    if gen is not None:
        V2 = torch.randn((m, d), generator=gen, device=dev, dtype=torch.float32)
    else:
        V2 = torch.randn((m, d), device=dev, dtype=torch.float32)
    if d > 1:
        V2_orth = V2 - (V2 * V1).sum(dim=1, keepdim=True) * V1
        V2 = torch.where(V2_orth.norm(dim=1, keepdim=True) > 1e-3, V2_orth, V2)
    V2 = (V2 / (V2.norm(dim=1, keepdim=True) + 1e-9)).contiguous()

    if buf1 is None:
        buf1 = torch.empty(n, device=dev, dtype=torch.float32)
    if buf2 is None:
        buf2 = torch.empty(n, device=dev, dtype=torch.float32)

    raw_V1 = torch.empty((m, d), device=dev, dtype=torch.float32)
    raw_V2 = torch.empty((m, d), device=dev, dtype=torch.float32)
    s1 = torch.empty(m, device=dev, dtype=torch.float32)
    s2 = torch.empty(m, device=dev, dtype=torch.float32)

    PROJ_BLOCK_N = 32 if n <= 4096 else 64
    SCAT_BLOCK_N = 64
    BLOCK_D = 128 if d >= 64 else 64
    grid_proj = (triton.cdiv(n, PROJ_BLOCK_N),)
    grid_scat = (triton.cdiv(n, SCAT_BLOCK_N), triton.cdiv(d, BLOCK_D))

    for _ in range(eff_iters):
        mv1 = (M * V1).sum(dim=1).contiguous()
        mv2 = (M * V2).sum(dim=1).contiguous()
        _proj_sub_weight_2axes_kernel[grid_proj](
            X_ord, assign_i32, V1, V2, mv1, mv2, w_ord, buf1, buf2,
            n, d, X_ord.stride(0), X_ord.stride(1), V1.stride(0), V1.stride(1),
            APPLY_W=True, BLOCK_N=PROJ_BLOCK_N, BLOCK_D=BLOCK_D,
        )

        raw_V1.zero_()
        raw_V2.zero_()
        s1.zero_()
        s2.zero_()
        _scatter_2axes_kernel[grid_scat](
            X_ord, assign_i32, buf1, buf2, raw_V1, raw_V2, s1, s2,
            n, d, X_ord.stride(0), X_ord.stride(1), raw_V1.stride(0), raw_V1.stride(1),
            BLOCK_N=SCAT_BLOCK_N, BLOCK_D=BLOCK_D,
        )

        V1_new = raw_V1 - s1.unsqueeze(1) * M
        n1 = V1_new.norm(dim=1, keepdim=True)
        V1 = torch.where(n1 > 1e-8, V1_new / (n1 + 1e-9), V1).contiguous()

        V2_new = raw_V2 - s2.unsqueeze(1) * M
        if d > 1:
            V2_new = V2_new - (V2_new * V1).sum(dim=1, keepdim=True) * V1
        n2 = V2_new.norm(dim=1, keepdim=True)
        V2 = torch.where(n2 > 1e-8, V2_new / (n2 + 1e-9), V2).contiguous()

    mv1 = (M * V1).sum(dim=1).contiguous()
    mv2 = (M * V2).sum(dim=1).contiguous()
    _proj_sub_weight_2axes_kernel[grid_proj](
        X_ord, assign_i32, V1, V2, mv1, mv2, w_ord, buf1, buf2,
        n, d, X_ord.stride(0), X_ord.stride(1), V1.stride(0), V1.stride(1),
        APPLY_W=False, BLOCK_N=PROJ_BLOCK_N, BLOCK_D=BLOCK_D,
    )
    u1, u2 = buf1, buf2

    del1 = torch.empty(m, device=dev, dtype=torch.float32)
    del2 = torch.empty(m, device=dev, dtype=torch.float32)
    _mode_track_2d_kernel[(m,)](u1, u2, w_ord, starts, ends, w_sum_safe, del1, del2, BLOCK_N=256)

    norm_del = torch.sqrt(del1 * del1 + del2 * del2)
    inv_norm = (1.0 / norm_del.clamp(min=1e-9)).unsqueeze(1)
    V_star = (del1.unsqueeze(1) * inv_norm) * V1 + (del2.unsqueeze(1) * inv_norm) * V2
    V_star = torch.where(norm_del.unsqueeze(1) > 1e-8, V_star, V1)
    V_star = (V_star / (V_star.norm(dim=1, keepdim=True) + 1e-9)).contiguous()
    return V_star, V1


@torch.no_grad()
def eval_axis_kde_valley(
    X_ord: torch.Tensor,
    assign_i32: torch.Tensor,
    w_ord: torch.Tensor,
    is_B_ord: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    total_cnt: torch.Tensor,
    w_sum: torch.Tensor,
    w_sum_safe: torch.Tensor,
    M: torch.Tensor,
    V_axis: torch.Tensor,
    num_bins: int,
    dist2: torch.Tensor,
    bw_scale: float,
    min_child_w: float,
    valley_rel_thresh: float,
    agree_thresh: float,
    allow_bisect_fallback: bool = False,
    compute_split_centroids: bool = True,
    proj_buf: torch.Tensor | None = None,
):
    n, d = X_ord.shape
    m = M.shape[0]
    dev = X_ord.device

    proj = proj_buf if proj_buf is not None else torch.empty(n, device=dev, dtype=torch.float32)
    PROJ_BLOCK_N = 32 if n <= 4096 else 64
    SCAT_BLOCK_N = 64
    BLOCK_D = 128 if d >= 64 else 64
    _proj_axes_kernel[(triton.cdiv(n, PROJ_BLOCK_N),)](
        X_ord, assign_i32, V_axis, V_axis, proj, proj,
        n, d, X_ord.stride(0), X_ord.stride(1), V_axis.stride(0), V_axis.stride(1),
        NUM_AXES=1, BLOCK_N=PROJ_BLOCK_N, BLOCK_D=BLOCK_D,
    )

    dot_mu_v = (M * V_axis).sum(dim=1)
    lo_v = torch.empty(m, device=dev, dtype=torch.float32)
    span = torch.empty(m, device=dev, dtype=torch.float32)
    std_p = torch.empty(m, device=dev, dtype=torch.float32)
    hist_A = torch.zeros((m, num_bins), device=dev, dtype=torch.float32)
    hist_B = torch.zeros((m, num_bins), device=dev, dtype=torch.float32)

    _kde_hist_kernel[(m,)](
        proj, w_ord, is_B_ord, starts, ends,
        dot_mu_v, w_sum_safe, lo_v, span, std_p,
        hist_A, hist_B, NUM_BINS=num_bins, BLOCK_N=256,
    )

    max_bin = float(num_bins - 1)
    raw_ab = torch.stack([hist_A, hist_B], dim=2)
    std_bins = torch.clamp((std_p / span) * max_bin, min=1.0)
    h_bins = torch.clamp(bw_scale * std_bins * (0.5 * total_cnt).clamp(min=2.0).pow(-0.2), min=0.75)
    K_kernel = torch.exp(-0.5 * dist2.unsqueeze(0) / (h_bins * h_bins).view(m, 1, 1))
    K_kernel = K_kernel / K_kernel.sum(dim=1, keepdim=True).clamp(min=1e-6)
    dens_ab = torch.bmm(K_kernel, raw_ab)

    p_A = dens_ab[:, :, 0] / dens_ab[:, :, 0].sum(dim=1, keepdim=True).clamp(min=1e-6)
    p_B = dens_ab[:, :, 1] / dens_ab[:, :, 1].sum(dim=1, keepdim=True).clamp(min=1e-6)

    lp_A = torch.cummax(p_A, dim=1).values
    rp_A = torch.cummax(p_A.flip(1), dim=1).values.flip(1)
    lp_B = torch.cummax(p_B, dim=1).values
    rp_B = torch.cummax(p_B.flip(1), dim=1).values.flip(1)

    peak_A = torch.minimum(lp_A, rp_A)
    peak_B = torch.minimum(lp_B, rp_B)
    drop_A = (peak_A - p_A).clamp(min=0.0)
    drop_B = (peak_B - p_B).clamp(min=0.0)

    rel_drop = torch.minimum(drop_A / peak_A.clamp(min=1e-9), drop_B / peak_B.clamp(min=1e-9))
    abs_drop = torch.minimum(drop_A, drop_B)
    min_peak_global = torch.minimum(p_A.max(dim=1).values, p_B.max(dim=1).values)
    global_drop = abs_drop / min_peak_global.clamp(min=1e-9).unsqueeze(1)

    mass_A_left = torch.cumsum(p_A, dim=1) - 0.5 * p_A
    mass_B_left = torch.cumsum(p_B, dim=1) - 0.5 * p_B
    min_side_frac = torch.minimum(
        torch.minimum(mass_A_left, 1.0 - mass_A_left),
        torch.minimum(mass_B_left, 1.0 - mass_B_left),
    ).clamp(min=0.0)
    min_side_w = min_side_frac * w_sum.unsqueeze(1)

    rel_thresh = torch.clamp(1.20 / torch.sqrt(min_side_w.clamp(min=1.0)), min=valley_rel_thresh)
    valid_bin = (min_side_w >= min_child_w) & (rel_drop >= rel_thresh) & (global_drop >= 0.015)

    p_mean = 0.5 * (p_A + p_B)
    cdf = torch.cumsum(p_mean, dim=1).clamp(0.0, 1.0)
    center_wt = torch.sqrt((4.0 * cdf * (1.0 - cdf)).clamp(min=0.0))
    bin_score = torch.where(valid_bin, abs_drop * center_wt, -1.0)

    best_score, v_idx = bin_score.max(dim=1)
    df_A = p_A[:, 1:] - p_A[:, :-1]
    df_B = p_B[:, 1:] - p_B[:, :-1]
    agree = (df_A * df_B).sum(dim=1) / ((df_A.norm(dim=1) * df_B.norm(dim=1)) + 1e-8)

    v_cand = lo_v + (v_idx.float() / max_bin) * span
    has_valley = (best_score > 0.0) & (agree > agree_thresh) & (w_sum >= 2.0 * min_child_w)

    if not compute_split_centroids:
        return has_valley, has_valley, best_score, None, None, None

    thresh = torch.where(has_valley, v_cand, dot_mu_v)

    sum_left = torch.zeros((m, d), device=dev, dtype=torch.float32)
    sum_right = torch.zeros((m, d), device=dev, dtype=torch.float32)
    wl = torch.zeros(m, device=dev, dtype=torch.float32)
    wr = torch.zeros(m, device=dev, dtype=torch.float32)
    cnt_left = torch.zeros(m, device=dev, dtype=torch.float32)

    _split_centroids_kernel[(triton.cdiv(n, SCAT_BLOCK_N), triton.cdiv(d, BLOCK_D))](
        X_ord, assign_i32, w_ord, proj, thresh,
        sum_left, sum_right, wl, wr, cnt_left,
        n, d, X_ord.stride(0), X_ord.stride(1), sum_left.stride(0), sum_left.stride(1),
        BLOCK_N=SCAT_BLOCK_N, BLOCK_D=BLOCK_D,
    )

    cnt_right = total_cnt - cnt_left
    C_left = sum_left / wl.clamp(min=1e-6).unsqueeze(1)
    C_right = sum_right / wr.clamp(min=1e-6).unsqueeze(1)

    can_split_size = (cnt_left >= 2.0) & (cnt_right >= 2.0) & (wl >= min_child_w) & (wr >= min_child_w)
    valid_split = has_valley & can_split_size
    delta_sse = (wl * wr / (wl + wr).clamp(min=1e-6)) * torch.linalg.vector_norm(C_left - C_right, dim=1).square()
    delta_sse = torch.where(can_split_size if allow_bisect_fallback else valid_split, delta_sse, 0.0)

    return valid_split, can_split_size, best_score, delta_sse, C_left, C_right


@torch.no_grad()
def detect_valleys_multiprobe(
    X_ord, assign_i32, w_ord, is_B_ord, starts, ends,
    total_cnt, w_sum, w_sum_safe, M, prev_V,
    num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
    num_probes, spherical, allow_bisect_fallback: bool = False,
    gen: torch.Generator | None = None,
    buf1: torch.Tensor | None = None,
    buf2: torch.Tensor | None = None,
    proj_buf: torch.Tensor | None = None,
):
    m, d = M.shape
    dev = M.device

    best_valid = torch.zeros(m, device=dev, dtype=torch.bool)
    best_bisect = torch.zeros(m, device=dev, dtype=torch.bool)
    best_score = torch.full((m,), -1.0, device=dev, dtype=torch.float32)
    best_dsse = torch.zeros(m, device=dev, dtype=torch.float32)
    best_Cl = M.clone()
    best_Cr = M.clone()
    best_V = torch.zeros((m, d), device=dev, dtype=torch.float32)

    for probe_idx in range(num_probes):
        V_star, V1 = propose_vstar(
            X_ord, assign_i32, w_ord, starts, ends, w_sum_safe, M,
            prev_V=(prev_V if probe_idx == 0 else None),
            power_iters=3 if probe_idx == 0 else 4,
            gen=gen,
            buf1=buf1,
            buf2=buf2,
        )
        axes = [V_star, V1] if (probe_idx > 0 or m <= 2) else [V_star]
        for V_ax in axes:
            valid_sp, can_sp, sc, dsse, Cl, Cr = eval_axis_kde_valley(
                X_ord, assign_i32, w_ord, is_B_ord, starts, ends,
                total_cnt, w_sum, w_sum_safe, M, V_ax,
                num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
                allow_bisect_fallback=allow_bisect_fallback,
                compute_split_centroids=True,
                proj_buf=proj_buf,
            )
            if spherical:
                Cl = F.normalize(Cl, p=2, dim=-1)
                Cr = F.normalize(Cr, p=2, dim=-1)

            improve_val = valid_sp & ((~best_valid) | (sc > best_score))
            improve_bis = allow_bisect_fallback & (~best_valid) & can_sp & (dsse > best_dsse)
            improve = improve_val | improve_bis

            best_valid = best_valid | valid_sp
            best_bisect = best_bisect | can_sp
            best_score = torch.where(improve_val, sc, best_score)
            best_dsse = torch.where(improve, dsse, best_dsse)
            best_Cl = torch.where(improve.unsqueeze(1), Cl, best_Cl)
            best_Cr = torch.where(improve.unsqueeze(1), Cr, best_Cr)
            best_V = torch.where(improve.unsqueeze(1), V_ax, best_V)

        if probe_idx + 1 < num_probes and (best_valid | (w_sum < 2.0 * min_child_w)).all():
            break

    return best_valid, best_bisect, best_score, best_dsse, best_Cl, best_Cr, best_V


def prepare_workspace(X: torch.Tensor, sub_n: int | None, spherical: bool, seed: int):
    n, _ = X.shape
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    eff_n = n if sub_n is None else min(n, sub_n)
    if eff_n < n:
        perm = torch.randperm(n, generator=gen, device=dev)[:eff_n]
        X_sub = X[perm]
    else:
        X_sub = X
    X_sub = torch.nan_to_num(X_sub.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    if spherical:
        X_work = F.normalize(X_sub, p=2, dim=-1).contiguous()
        x_sq = torch.ones(eff_n, device=dev, dtype=torch.float32)
    else:
        X_work = X_sub.contiguous()
        x_sq = torch.linalg.vector_norm(X_work, dim=1).square()
    is_B = (torch.rand(eff_n, generator=gen, device=dev) < 0.5).float()
    return X_work, x_sq, is_B, eff_n


@torch.no_grad()
def divisive_kde_loop(
    X_work: torch.Tensor,
    x_sq: torch.Tensor,
    is_B: torch.Tensor,
    k_limit: int,
    spherical: bool,
    robust_cap_q: float | None,
    bw_scale: float,
    min_child_w: float,
    valley_rel_thresh: float,
    agree_thresh: float,
    num_probes: int,
    force_to_k: bool = False,
    init_C: torch.Tensor | None = None,
    valley_boost: float = 2.5,
    seed: int = 0,
):
    n, d = X_work.shape
    dev = X_work.device
    gen = torch.Generator(device=dev).manual_seed(seed + 101)
    num_bins = 64
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()

    if init_C is not None:
        C = init_C.float().clone()
    else:
        m_vec = X_work.mean(dim=0, keepdim=True)
        if spherical:
            if m_vec.norm() < 1e-3:
                v = torch.randn((1, d), generator=gen, device=dev)
                v = v / v.norm()
                for _ in range(4):
                    v = (X_work @ v.T).T @ X_work
                    v = v / v.norm()
                C = v
            else:
                C = F.normalize(m_vec, p=2, dim=-1)
        else:
            C = m_vec

    prev_V = torch.zeros((C.shape[0], d), device=dev, dtype=torch.float32)
    eff_robust = None if spherical else robust_cap_q

    buf1 = torch.empty(n, device=dev, dtype=torch.float32)
    buf2 = torch.empty(n, device=dev, dtype=torch.float32)
    proj_buf = torch.empty(n, device=dev, dtype=torch.float32)

    split_rounds = 0
    while C.shape[0] < k_limit:
        m = C.shape[0]
        budget = k_limit - m

        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, C, eff_robust, spherical, compute_dist2=(eff_robust is not None)
        )
        X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, M_raw, _ = sort_and_cluster_stats(
            X_work, assign, w_pt, is_B, m, C_fallback=C, spherical=spherical, compute_var=False, return_raw_mean=True
        )

        valid_sp, can_bisect, _, delta_sse, C_left, C_right, V_star = detect_valleys_multiprobe(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, prev_V, num_bins, dist2, bw_scale,
            min_child_w, valley_rel_thresh, agree_thresh, num_probes, spherical,
            allow_bisect_fallback=force_to_k, gen=gen,
            buf1=buf1, buf2=buf2, proj_buf=proj_buf,
        )

        elig = valid_sp | (can_bisect if force_to_k else torch.zeros_like(valid_sp))
        if force_to_k:
            rank_score = torch.where(
                elig, delta_sse * torch.where(valid_sp, valley_boost, 1.0), -1.0
            )
            max_rs = rank_score.max()
            elig_pick = elig & (rank_score >= 0.05 * max_rs) & (rank_score > 0.0)
        else:
            rank_score = torch.where(elig, delta_sse, -1.0)
            elig_pick = elig

        b_pick = min(budget, max(1, (2 * m + 2) // 3))
        _, top_ids = torch.topk(rank_score, b_pick, largest=True)
        top_ids = top_ids[elig_pick[top_ids]]
        if top_ids.numel() == 0:
            C = M
            break

        split_rounds += 1
        split_mask = torch.zeros(m, device=dev, dtype=torch.bool)
        split_mask[top_ids] = True

        C = torch.cat([M[~split_mask], C_left[top_ids], C_right[top_ids]], dim=0)
        prev_V = torch.cat([prev_V[~split_mask], V_star[top_ids], V_star[top_ids]], dim=0)

    return C, split_rounds, num_bins, dist2


@torch.no_grad()
def _eval_edge_valleys_cent(
    X_work: torch.Tensor,
    assign: torch.Tensor,
    w_pt: torch.Tensor,
    is_B: torch.Tensor,
    M: torch.Tensor,
    a_ids: torch.Tensor,
    b_ids: torch.Tensor,
    num_bins: int,
    dist2: torch.Tensor,
    bw_scale: float,
    min_child_w: float,
    valley_rel_thresh: float,
    agree_thresh: float,
    w_sum: torch.Tensor | None = None,
    compute_sep_z: bool = False,
):
    """Vectorized split-half KDE valley test along M[b]-M[a] for arbitrary (even overlapping) edges."""
    dev = X_work.device
    m = M.shape[0]
    E = a_ids.numel()

    diff = M[b_ids] - M[a_ids]
    v_norm = diff.norm(dim=1)
    v_cent = diff / v_norm.clamp(min=1e-9).unsqueeze(1)
    P_all = X_work @ v_cent.T  # (n, E)

    inc = torch.zeros((m, E), device=dev, dtype=torch.bool)
    e_ar = torch.arange(E, device=dev, dtype=torch.int64)
    inc[a_ids, e_ar] = True
    inc[b_ids, e_ar] = True

    pt_idx, edge_idx = torch.nonzero(inc[assign], as_tuple=True)
    if pt_idx.numel() == 0:
        f = torch.zeros(E, device=dev, dtype=torch.bool)
        z = torch.zeros(E, device=dev, dtype=torch.float32)
        return f, v_norm, z, z

    proj_ie = P_all[pt_idx, edge_idx]
    w_ie = w_pt[pt_idx]
    isB_ie = is_B[pt_idx]

    w_e = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(0, edge_idx, w_ie)
    w_e_safe = w_e.clamp(min=1e-6)
    cnt_e = torch.bincount(edge_idx, minlength=E).float()

    mu_e = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(0, edge_idx, w_ie * proj_ie) / w_e_safe
    var_e = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(
        0, edge_idx, w_ie * (proj_ie - mu_e[edge_idx]).square()
    ) / w_e_safe
    std_e = torch.sqrt(var_e.clamp(min=1e-12))

    lo_e = torch.full((E,), 1e30, device=dev, dtype=torch.float32).scatter_reduce_(
        0, edge_idx, proj_ie, reduce="amin", include_self=True
    )
    hi_e = torch.full((E,), -1e30, device=dev, dtype=torch.float32).scatter_reduce_(
        0, edge_idx, proj_ie, reduce="amax", include_self=True
    )
    span_e = (hi_e - lo_e).clamp(min=1e-5)

    max_bin = float(num_bins - 1)
    bin_ie = torch.clamp(((proj_ie - lo_e[edge_idx]) / span_e[edge_idx] * max_bin).long(), 0, num_bins - 1)
    flat_idx = edge_idx * num_bins + bin_ie

    hist_A = torch.zeros(E * num_bins, device=dev, dtype=torch.float32).scatter_add_(
        0, flat_idx, w_ie * (1.0 - isB_ie)
    ).view(E, num_bins)
    hist_B = torch.zeros(E * num_bins, device=dev, dtype=torch.float32).scatter_add_(
        0, flat_idx, w_ie * isB_ie
    ).view(E, num_bins)

    raw_ab = torch.stack([hist_A, hist_B], dim=2)
    std_bins = torch.clamp((std_e / span_e) * max_bin, min=1.0)
    h_bins = torch.clamp(bw_scale * std_bins * (0.5 * cnt_e).clamp(min=2.0).pow(-0.2), min=0.75)
    K_kernel = torch.exp(-0.5 * dist2.unsqueeze(0) / (h_bins * h_bins).view(E, 1, 1))
    K_kernel = K_kernel / K_kernel.sum(dim=1, keepdim=True).clamp(min=1e-6)
    dens_ab = torch.bmm(K_kernel, raw_ab)

    p_A = dens_ab[:, :, 0] / dens_ab[:, :, 0].sum(dim=1, keepdim=True).clamp(min=1e-6)
    p_B = dens_ab[:, :, 1] / dens_ab[:, :, 1].sum(dim=1, keepdim=True).clamp(min=1e-6)

    lp_A = torch.cummax(p_A, dim=1).values
    rp_A = torch.cummax(p_A.flip(1), dim=1).values.flip(1)
    lp_B = torch.cummax(p_B, dim=1).values
    rp_B = torch.cummax(p_B.flip(1), dim=1).values.flip(1)

    peak_A = torch.minimum(lp_A, rp_A)
    peak_B = torch.minimum(lp_B, rp_B)
    drop_A = (peak_A - p_A).clamp(min=0.0)
    drop_B = (peak_B - p_B).clamp(min=0.0)

    rel_drop = torch.minimum(drop_A / peak_A.clamp(min=1e-9), drop_B / peak_B.clamp(min=1e-9))
    abs_drop = torch.minimum(drop_A, drop_B)
    min_peak_global = torch.minimum(p_A.max(dim=1).values, p_B.max(dim=1).values)
    global_drop = abs_drop / min_peak_global.clamp(min=1e-9).unsqueeze(1)

    mass_A_left = torch.cumsum(p_A, dim=1) - 0.5 * p_A
    mass_B_left = torch.cumsum(p_B, dim=1) - 0.5 * p_B
    min_side_frac = torch.minimum(
        torch.minimum(mass_A_left, 1.0 - mass_A_left),
        torch.minimum(mass_B_left, 1.0 - mass_B_left),
    ).clamp(min=0.0)
    min_side_w = min_side_frac * w_e.unsqueeze(1)

    rel_thresh = torch.clamp(1.20 / torch.sqrt(min_side_w.clamp(min=1.0)), min=valley_rel_thresh)
    valid_bin = (min_side_w >= min_child_w) & (rel_drop >= rel_thresh) & (global_drop >= 0.015)

    p_mean = 0.5 * (p_A + p_B)
    cdf = torch.cumsum(p_mean, dim=1).clamp(0.0, 1.0)
    center_wt = torch.sqrt((4.0 * cdf * (1.0 - cdf)).clamp(min=0.0))
    best_score = torch.where(valid_bin, abs_drop * center_wt, -1.0).max(dim=1).values

    df_A = p_A[:, 1:] - p_A[:, :-1]
    df_B = p_B[:, 1:] - p_B[:, :-1]
    agree = (df_A * df_B).sum(dim=1) / ((df_A.norm(dim=1) * df_B.norm(dim=1)) + 1e-8)
    has_valley = (best_score > 0.0) & (agree > agree_thresh) & (w_e >= 2.0 * min_child_w)

    if not compute_sep_z:
        return has_valley, v_norm, None, None

    is_pt_a = assign[pt_idx] == a_ids[edge_idx]
    mu_a_1d = (M[a_ids] * v_cent).sum(dim=1)
    mu_b_1d = (M[b_ids] * v_cent).sum(dim=1)
    mu_ie = torch.where(is_pt_a, mu_a_1d[edge_idx], mu_b_1d[edge_idx])
    wd2_ie = w_ie * (proj_ie - mu_ie).square()

    s2_a = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(
        0, edge_idx[is_pt_a], wd2_ie[is_pt_a]
    ) / w_sum[a_ids].clamp(min=1e-6)
    s2_b = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(
        0, edge_idx[~is_pt_a], wd2_ie[~is_pt_a]
    ) / w_sum[b_ids].clamp(min=1e-6)
    sep_z = v_norm / torch.sqrt((s2_a + s2_b).clamp(min=1e-8))
    sep_min_z = v_norm / torch.sqrt(torch.minimum(s2_a, s2_b).clamp(min=1e-8))
    return has_valley, v_norm, sep_z, sep_min_z
@torch.no_grad()
def merge_colliding_gaussians(
    X_work: torch.Tensor,
    x_sq: torch.Tensor,
    M: torch.Tensor,
    V_diag: torch.Tensor,
    cluster_w: torch.Tensor,
    collide_drop_thresh: float,
    em_steps_per_round: int,
    robust_cap_q: float | None,
    min_child_w: float,
    var_shrink: float,
    var_floor: float,
    precomp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = X_work.device
    n = X_work.shape[0]
    gen = torch.Generator(device=dev).manual_seed(0)
    is_B = (torch.rand(n, generator=gen, device=dev) < 0.5).float()

    num_bins = 64
    idx_b = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx_b.unsqueeze(0) - idx_b.unsqueeze(1)).square()
    X2_raw = precomp[3] if precomp is not None else (X_work * X_work)
    edge_chunk = 256

    for _ in range(8):
        m = M.shape[0]
        if m <= 1:
            break

        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, M, robust_cap_q, spherical=False,
            V_diag=V_diag, cluster_w=cluster_w, X_sq_elem=X2_raw,
            compute_dist2=(robust_cap_q is not None),
        )
        w_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign, w_pt)
        counts = torch.bincount(assign, minlength=m)
        alive = (counts >= 2) & (w_sum >= min_child_w)
        if not alive.all():
            if not alive.any():
                alive[w_sum.argmax()] = True
            M = M[alive]
            V_diag = V_diag[alive]
            w_alive = w_sum[alive]
            cluster_w = w_alive / w_alive.sum().clamp(min=1e-9)
            continue

        ii, jj = torch.triu_indices(m, m, offset=1, device=dev)
        diff = M[jj] - M[ii]
        d2_mm = (diff * diff).sum(dim=1)
        u2 = (diff * diff) / d2_mm.clamp(min=1e-18).unsqueeze(1)
        s2_i = (u2 * V_diag[ii]).sum(dim=1).clamp(min=1e-8)
        s2_j = (u2 * V_diag[jj]).sum(dim=1).clamp(min=1e-8)
        pair_cost = d2_mm / (s2_i + s2_j)
        sep_min_diag = d2_mm / torch.minimum(s2_i, s2_j)

        cand_mask = (pair_cost <= 13.5) & (sep_min_diag <= 49.0)
        if not cand_mask.any():
            break

        # Test at most top-4 lowest-pair_cost colliding neighbors per cluster
        cost_mat = torch.full((m, m), 1e30, device=dev, dtype=torch.float32)
        c_i, c_j, c_p = ii[cand_mask], jj[cand_mask], pair_cost[cand_mask]
        cost_mat[c_i, c_j] = c_p
        cost_mat[c_j, c_i] = c_p

        top_vals, top_j = torch.topk(cost_mat, min(4, m - 1), dim=1, largest=False)
        valid_nb = top_vals < 1e29
        src_i = torch.arange(m, device=dev).unsqueeze(1).expand_as(top_j)[valid_nb]
        dst_j = top_j[valid_nb]
        edges = torch.unique(torch.stack([torch.minimum(src_i, dst_j), torch.maximum(src_i, dst_j)], dim=1), dim=0)
        a_ids, b_ids = edges[:, 0], edges[:, 1]
        c_cost = cost_mat[a_ids, b_ids]
        E = a_ids.numel()

        if E <= edge_chunk:
            val_cent, v_norm, sep_z, sep_min_z = _eval_edge_valleys_cent(
                X_work, assign, w_pt, is_B, M, a_ids, b_ids,
                num_bins, dist2, bw_scale=1.05, min_child_w=min_child_w,
                valley_rel_thresh=collide_drop_thresh, agree_thresh=0.32,
                w_sum=w_sum, compute_sep_z=True,
            )
        else:
            vc_l, vn_l, sz_l, smz_l = [], [], [], []
            for s in range(0, E, edge_chunk):
                e = s + edge_chunk
                vc, vn, sz, smz = _eval_edge_valleys_cent(
                    X_work, assign, w_pt, is_B, M, a_ids[s:e], b_ids[s:e],
                    num_bins, dist2, bw_scale=1.05, min_child_w=min_child_w,
                    valley_rel_thresh=collide_drop_thresh, agree_thresh=0.32,
                    w_sum=w_sum, compute_sep_z=True,
                )
                vc_l.append(vc); vn_l.append(vn); sz_l.append(sz); smz_l.append(smz)
            val_cent = torch.cat(vc_l)
            v_norm = torch.cat(vn_l)
            sep_z = torch.cat(sz_l)
            sep_min_z = torch.cat(smz_l)

        should_merge = ((~val_cent) & (sep_z <= 3.5) & (sep_min_z <= 5.5)) | (v_norm < 1e-6)
        if not should_merge.any():
            break

        s_a = a_ids[should_merge]
        s_b = b_ids[should_merge]
        s_cost = c_cost[should_merge] + 1e-7 * (s_a.float() * m + s_b.float())
        order = torch.argsort(s_cost)

        used = [False] * m
        pick_a, pick_b = [], []
        for u, v in zip(s_a[order].tolist(), s_b[order].tolist()):
            if not used[u] and not used[v]:
                used[u] = True
                used[v] = True
                pick_a.append(u)
                pick_b.append(v)

        a_m = torch.tensor(pick_a, device=dev, dtype=torch.int64)
        b_m = torch.tensor(pick_b, device=dev, dtype=torch.int64)

        wa = cluster_w[a_m].unsqueeze(1)
        wb = cluster_w[b_m].unsqueeze(1)
        wab = (wa + wb).clamp(min=1e-9)
        mab = (wa * M[a_m] + wb * M[b_m]) / wab
        vab = (
            wa * (V_diag[a_m] + (M[a_m] - mab).square())
            + wb * (V_diag[b_m] + (M[b_m] - mab).square())
        ) / wab

        keep = torch.ones(m, device=dev, dtype=torch.bool)
        keep[b_m] = False
        M[a_m] = mab
        V_diag[a_m] = vab
        cluster_w[a_m] = wab.squeeze(1)

        M = M[keep]
        V_diag = V_diag[keep]
        cluster_w = cluster_w[keep]
        cluster_w = cluster_w / cluster_w.sum().clamp(min=1e-9)

    return M, V_diag, cluster_w
@torch.no_grad()
def merge_unimodal_pairs(
    X_work: torch.Tensor,
    x_sq: torch.Tensor,
    is_B: torch.Tensor,
    C: torch.Tensor,
    num_bins: int,
    dist2: torch.Tensor,
    bw_scale: float,
    min_child_w: float,
    valley_rel_thresh: float,
    agree_thresh: float,
    robust_cap_q: float | None,
    spherical: bool,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    dev = X_work.device
    if spherical:
        robust_cap_q = None

    for _ in range(4):
        m = C.shape[0]
        if m <= 1:
            break

        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, C, robust_cap_q, spherical, compute_dist2=(robust_cap_q is not None)
        )
        w_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign, w_pt)
        counts = torch.bincount(assign, minlength=m)
        alive = (counts >= 2) & (w_sum >= min_child_w)
        if not alive.all():
            if not alive.any():
                alive[w_sum.argmax()] = True
            C = C[alive]
            continue

        sums = torch.zeros_like(C)
        sums.index_add_(0, assign, X_work * w_pt.unsqueeze(1))
        M = sums / w_sum.clamp(min=1e-6).unsqueeze(1)
        if spherical:
            M = F.normalize(M, p=2, dim=-1)

        ar_m = torch.arange(m, device=dev, dtype=torch.int64)
        m_sq = (M * M).sum(dim=1)
        d2_mm = (m_sq.unsqueeze(1) + m_sq.unsqueeze(0) - 2.0 * (M @ M.T)).clamp(min=0.0)
        w_prod = (w_sum.unsqueeze(1) * w_sum.unsqueeze(0)) / (w_sum.unsqueeze(1) + w_sum.unsqueeze(0)).clamp(min=1e-6)
        ward_mat = (w_prod * d2_mm).masked_fill(torch.eye(m, device=dev, dtype=torch.bool), 1e30)

        # Deduplicated nearest-Ward-neighbor edge list (<= m overlapping edges)
        nn = ward_mat.argmin(dim=1)
        u_e = torch.minimum(ar_m, nn)
        v_e = torch.maximum(ar_m, nn)
        edges = torch.unique(torch.stack([u_e, v_e], dim=1), dim=0)
        a_ids, b_ids = edges[:, 0], edges[:, 1]

        # 1-shot vectorized KDE valley check on all candidate edges along M[b]-M[a]
        val_cent, v_norm, _, _ = _eval_edge_valleys_cent(
            X_work, assign, w_pt, is_B, M, a_ids, b_ids,
            num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
        )
        cand = (~val_cent) | (v_norm < 1e-6)
        if not cand.any():
            C = M
            break

        # Build surviving cost matrix (only ~val_cent edges)
        surv_cost = torch.full((m, m), 1e30, device=dev, dtype=torch.float32)
        c_a, c_b = a_ids[cand], b_ids[cand]
        surv_cost[c_a, c_b] = ward_mat[c_a, c_b]
        surv_cost[c_b, c_a] = ward_mat[c_a, c_b]

        best_s = surv_cost.argmin(dim=1)
        mutual_s = (best_s[best_s] == ar_m) & (ar_m < best_s) & (surv_cost[ar_m, best_s] < 1e29)
        if not mutual_s.any():
            C = M
            break

        a_m, b_m = ar_m[mutual_s], best_s[mutual_s]
        if not spherical:
            # Confirm surviving candidates along v_star only (never touches separated pairs)
            P = a_m.numel()
            pair_map = torch.full((m,), -1, device=dev, dtype=torch.int64)
            p_ar = torch.arange(P, device=dev, dtype=torch.int64)
            pair_map[a_m] = p_ar
            pair_map[b_m] = p_ar
            pt_pair = pair_map[assign]
            mask_p = pt_pair >= 0

            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, p_cnt, pw_sum, pw_safe, _, M_p_raw, _ = sort_and_cluster_stats(
                X_work[mask_p], pt_pair[mask_p], w_pt[mask_p], is_B[mask_p], P, spherical=False, return_raw_mean=True
            )
            v_star, _ = propose_vstar(
                X_ord, assign_i32, w_ord, starts, ends, pw_safe, M_p_raw, prev_V=None, power_iters=3, gen=gen
            )
            val_star, *_ = eval_axis_kde_valley(
                X_ord, assign_i32, w_ord, is_B_ord, starts, ends, p_cnt,
                pw_sum, pw_safe, M_p_raw, v_star, num_bins, dist2, bw_scale,
                min_child_w, valley_rel_thresh, agree_thresh, compute_split_centroids=False,
            )
            ok = (~val_star) | ((M[b_m] - M[a_m]).norm(dim=1) < 1e-6)
            if not ok.any():
                C = M
                break
            a_m, b_m = a_m[ok], b_m[ok]

        wa = w_sum[a_m].unsqueeze(1)
        wb = w_sum[b_m].unsqueeze(1)
        merged = (wa * M[a_m] + wb * M[b_m]) / (wa + wb).clamp(min=1e-6)
        if spherical:
            merged = F.normalize(merged, p=2, dim=-1)

        keep = torch.ones(m, device=dev, dtype=torch.bool)
        keep[b_m] = False
        M[a_m] = merged
        C = M[keep]

    return C