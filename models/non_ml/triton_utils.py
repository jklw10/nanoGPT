from __future__ import annotations
from typing import Literal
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
def _proj_sub_weight_2axes_kernel(
    X_ptr, assign_ptr, V1_ptr, V2_ptr, mv1_ptr, mv2_ptr, w_ptr, out1_ptr, out2_ptr,
    N, D, stride_xn, stride_xd, stride_vn, stride_vd,
    APPLY_W: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Fused 2-axis projection + mean-subtraction (+ optional weighting) over sorted X_ord."""
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N
    n_offs = n0 + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    c_first = tl.load(assign_ptr + n0)
    c_last = tl.load(assign_ptr + tl.minimum(n0 + BLOCK_N - 1, N - 1))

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

    z1, z2 = acc1 - mv1, acc2 - mv2
    if APPLY_W:
        w = tl.load(w_ptr + n_offs, mask=n_mask, other=0.0)
        z1, z2 = z1 * w, z2 * w
    tl.store(out1_ptr + n_offs, z1, mask=n_mask)
    tl.store(out2_ptr + n_offs, z2, mask=n_mask)


@triton.jit
def _scatter_2axes_kernel(
    X_ptr, assign_ptr, buf1_ptr, buf2_ptr, out1_ptr, out2_ptr, s1_ptr, s2_ptr,
    N, D, stride_xn, stride_xd, stride_on, stride_od,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Fused 2-axis covariance accumulation over sorted X_ord."""
    pid_n, pid_d = tl.program_id(0), tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    a = tl.load(assign_ptr + n_offs, mask=n_mask, other=0)
    b1 = tl.load(buf1_ptr + n_offs, mask=n_mask, other=0.0)
    b2 = tl.load(buf2_ptr + n_offs, mask=n_mask, other=0.0)

    c_first = tl.load(assign_ptr + pid_n * BLOCK_N)
    c_last = tl.load(assign_ptr + tl.minimum((pid_n + 1) * BLOCK_N - 1, N - 1))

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
            mc = n_mask & (a == c)
            if tl.sum(mc.to(tl.int32), axis=0) > 0:
                b1c, b2c = tl.where(mc, b1, 0.0), tl.where(mc, b2, 0.0)
                c_off = c.to(tl.int64) * stride_on + d_offs.to(tl.int64) * stride_od
                tl.atomic_add(out1_ptr + c_off, tl.sum(x * b1c[:, None], axis=0), mask=d_mask)
                tl.atomic_add(out2_ptr + c_off, tl.sum(x * b2c[:, None], axis=0), mask=d_mask)
                if pid_d == 0:
                    tl.atomic_add(s1_ptr + c, tl.sum(b1c, axis=0))
                    tl.atomic_add(s2_ptr + c, tl.sum(b2c, axis=0))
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
    u1_ptr, u2_ptr, w_ptr, starts_ptr, ends_ptr, wsum_safe_ptr,
    del1_ptr, del2_ptr, BLOCK_N: tl.constexpr,
):
    """Per-cluster 2-means mode tracking in the dominant 2D subspace (V1, V2)."""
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

    cA1, cA2, cB1, cB2 = -0.75 * sig1, 0.0, 0.75 * sig1, 0.0
    for _ in range(3):
        swA = 0.0
        swB = 0.0
        sA1 = 0.0
        sA2 = 0.0
        sB1 = 0.0
        sB2 = 0.0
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
        cA1, cA2 = sA1 / tl.maximum(swA, 1e-6), sA2 / tl.maximum(swA, 1e-6)
        cB1, cB2 = sB1 / tl.maximum(swB, 1e-6), sB2 / tl.maximum(swB, 1e-6)

    tl.store(del1_ptr + c, cB1 - cA1)
    tl.store(del2_ptr + c, cB2 - cA2)


@triton.jit
def _proj_axis_kernel(
    X_ptr, assign_ptr,
    V_ptr, proj_ptr,
    N, D,
    stride_xn, stride_xd,
    stride_vn, stride_vd,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Projects sorted X_ord onto per-cluster unit axis V in a single pass."""
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    a = tl.load(assign_ptr + n_offs, mask=n_mask, other=0)
    c_first = tl.load(assign_ptr + pid_n * BLOCK_N)
    last_idx = tl.minimum((pid_n + 1) * BLOCK_N - 1, N - 1)
    c_last = tl.load(assign_ptr + last_idx)

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for d0 in range(0, D, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        x = tl.load(
            X_ptr + n_offs.to(tl.int64)[:, None] * stride_xn + d_offs.to(tl.int64)[None, :] * stride_xd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if c_first == c_last:
            v_c = tl.load(
                V_ptr + c_first.to(tl.int64) * stride_vn + d_offs.to(tl.int64) * stride_vd,
                mask=d_mask,
                other=0.0,
            )
            acc += tl.sum(x * v_c[None, :], axis=1)
        else:
            v_a = tl.load(
                V_ptr + a.to(tl.int64)[:, None] * stride_vn + d_offs.to(tl.int64)[None, :] * stride_vd,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(x * v_a, axis=1)

    tl.store(proj_ptr + n_offs, acc, mask=n_mask)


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
    """
    Conservative linear-splatting KDE histogram:
    Adapts span to actual inliers up to +-18 sigma, completely preserving rare outer clusters
    without nonlinear Jacobian warping or artificial boundary drops.
    """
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
# 2. Geometric & Algebraic Primitives
# =====================================================================

@torch.no_grad()
def project_tangent_sphere(v0: torch.Tensor, pert: torch.Tensor, tau: float = 0.25) -> torch.Tensor:
    """
    Projects perturbation onto tangent space T_{v0} S^{D-1} and constructs:
      v_pert = Normalize(v0_unit + tau * z_perp_unit)
    Guarantees <v_pert, v0_unit> = 1 / sqrt(1 + tau^2) > 0 strictly.
    """
    v0_norm = v0 / (torch.linalg.vector_norm(v0, dim=-1, keepdim=True) + 1e-9)
    pert_perp = pert - (pert * v0_norm).sum(dim=-1, keepdim=True) * v0_norm
    pert_norm = torch.linalg.vector_norm(pert_perp, dim=-1, keepdim=True)
    z_unit = torch.where(pert_norm > 1e-6, pert_perp / (pert_norm + 1e-9), torch.zeros_like(pert_perp))
    v_pert = v0_norm + tau * z_unit
    return v_pert / (torch.linalg.vector_norm(v_pert, dim=-1, keepdim=True) + 1e-9)


@torch.no_grad()
def to_softsign_ball(
    X: torch.Tensor,
    ball_scale: float | torch.Tensor | None = None,
    delta: float = 0.05,
    max_norm: float = 1.0 - 1e-4,
) -> tuple[torch.Tensor, float]:
    """Smooth pseudo-absolute Softsign radial map into open unit ball B^D (C^inf at origin)."""
    X_f = X.float()
    r2 = X_f.square().sum(dim=-1, keepdim=True)
    if ball_scale is None:
        r = torch.sqrt(r2.clamp(min=1e-12))
        s_t = torch.median(r).clamp(min=1e-3)
        scale_val = float(s_t.item())
    elif isinstance(ball_scale, torch.Tensor):
        s_t = ball_scale.to(device=X.device, dtype=torch.float32).clamp(min=1e-3)
        scale_val = float(s_t.item())
    else:
        scale_val = max(float(ball_scale), 1e-3)
        s_t = torch.tensor(scale_val, device=X.device, dtype=torch.float32)

    denom = torch.sqrt(r2 + delta * (s_t * s_t)) + s_t
    X_ball = X_f / denom
    nrm = torch.linalg.vector_norm(X_ball, dim=-1, keepdim=True)
    X_ball = torch.where(nrm > max_norm, X_ball * (max_norm / nrm.clamp(min=1e-9)), X_ball)
    return X_ball.contiguous(), scale_val


@torch.no_grad()
def einstein_midpoint_from_klein(M_klein: torch.Tensor, max_norm: float = 1.0 - 1e-4) -> torch.Tensor:
    """Exact Poincare-ball barycenters via Klein-model Einstein midpoint."""
    m_sq = M_klein.square().sum(dim=1, keepdim=True)
    scale_k = torch.where(m_sq >= 1.0, torch.rsqrt(m_sq + 1e-4) * max_norm, torch.ones_like(m_sq))
    M_k = M_klein * scale_k
    k_sq = M_k.square().sum(dim=1, keepdim=True).clamp(max=1.0 - 1e-5)
    M_p = M_k / (1.0 + torch.sqrt(1.0 - k_sq))
    nrm = torch.linalg.vector_norm(M_p, dim=1, keepdim=True)
    return torch.where(nrm > max_norm, M_p * (max_norm / nrm.clamp(min=1e-9)), M_p)


@torch.no_grad()
def coprime_weyl_indices(n: int, eff_n: int, device: torch.device) -> torch.Tensor:
    """Deterministic full-period low-discrepancy golden-ratio strided indices mod n."""
    phi = 0.618033988749895
    step = max(1, int(round(phi * n)))
    while math.gcd(step, n) != 1:
        step += 1
    return (torch.arange(eff_n, device=device, dtype=torch.int64) * (step % n)) % n


@torch.no_grad()
def prepare_workspace(
    X: torch.Tensor,
    sub_n: int | None = 16384,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    ball_scale: float | None = None,
    deterministic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float | None]:
    """Single-call subsampling, NaN sanitization, geometric mapping, and split-half setup."""
    n, _ = X.shape
    dev = X.device
    eff_n = n if sub_n is None else min(n, sub_n)

    if eff_n < n:
        if deterministic:
            perm = coprime_weyl_indices(n, eff_n, dev)
        else:
            perm = torch.randperm(n, device=dev)[:eff_n]
        X_sub = X[perm]
    else:
        X_sub = X

    X_sub = torch.nan_to_num(X_sub.float(), nan=0.0, posinf=1e4, neginf=-1e4)

    eff_ball_scale = None
    if metric == "spherical":
        X_work = F.normalize(X_sub, p=2, dim=-1).contiguous()
        x_sq = torch.ones(eff_n, device=dev, dtype=torch.float32)
    elif metric == "poincare":
        X_work, eff_ball_scale = to_softsign_ball(X_sub, ball_scale=ball_scale)
        x_sq = X_work.square().sum(dim=1)
    else:
        X_work = X_sub.contiguous()
        x_sq = torch.linalg.vector_norm(X_work, dim=1).square()

    if deterministic:
        idx_h = torch.arange(eff_n, device=dev, dtype=torch.int64)
        idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
        idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
        idx_h = idx_h ^ (idx_h >> 16)
        is_B = (idx_h & 1).float()
    else:
        is_B = (torch.rand(eff_n, device=dev) < 0.5).float()

    return X_work, x_sq, is_B, eff_n, eff_ball_scale


@torch.no_grad()
def propose_vstar(
    X_ord: torch.Tensor,
    assign_i32: torch.Tensor,
    w_ord: torch.Tensor,
    w_sum_safe: torch.Tensor,
    M_raw: torch.Tensor,
    prev_V: torch.Tensor | None = None,
    power_iters: int = 3,
    starts: torch.Tensor | None = None,
    ends: torch.Tensor | None = None,
    buf1: torch.Tensor | None = None,
    buf2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Deterministic zero-sync 2D orthogonal subspace + mode-tracking split proposal.
    CUDA Graph safe: zero host-device synchronization (.item()), static shapes.
    """
    n, d = X_ord.shape
    m = M_raw.shape[0]
    dev = X_ord.device
    eff_iters = max(power_iters, 10 if m == 1 else (6 if m <= 4 else power_iters))

    if starts is None or ends is None:
        counts = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(
            0, assign_i32.long(), torch.ones(n, device=dev, dtype=torch.float32)
        ).to(torch.int32)
        ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
        starts = ends - counts

    ar_m = torch.arange(m, device=dev)
    V1 = torch.zeros((m, d), device=dev, dtype=torch.float32)
    V1.scatter_(1, (ar_m % d).unsqueeze(1), 1.0)
    if prev_V is not None and prev_V.shape == (m, d) and d > 1:
        pvn = torch.linalg.vector_norm(prev_V, dim=1, keepdim=True)
        pvu = prev_V / (pvn + 1e-9)
        v1o = V1 - (V1 * pvu).sum(dim=1, keepdim=True) * pvu
        v1n = torch.linalg.vector_norm(v1o, dim=1, keepdim=True)
        V1 = torch.where((pvn > 1e-3) & (v1n > 1e-3), v1o / (v1n + 1e-9), V1)

    V2 = torch.zeros((m, d), device=dev, dtype=torch.float32)
    V2.scatter_(1, ((ar_m + 1) % d).unsqueeze(1), 1.0)
    if d > 1:
        v2o = V2 - (V2 * V1).sum(dim=1, keepdim=True) * V1
        v2n = torch.linalg.vector_norm(v2o, dim=1, keepdim=True)
        V2 = torch.where(v2n > 1e-3, v2o / (v2n + 1e-9), V2)

    if n == 0:
        return V1.contiguous(), V1.contiguous()

    if buf1 is None:
        buf1 = torch.empty(n, device=dev, dtype=torch.float32)
    if buf2 is None:
        buf2 = torch.empty(n, device=dev, dtype=torch.float32)

    raw_V1 = torch.empty((m, d), device=dev, dtype=torch.float32)
    raw_V2 = torch.empty((m, d), device=dev, dtype=torch.float32)
    s1 = torch.empty(m, device=dev, dtype=torch.float32)
    s2 = torch.empty(m, device=dev, dtype=torch.float32)

    PB = 32 if n <= 4096 else 64
    SB = 64
    BD = 128 if d >= 64 else 64
    gp, gs = (triton.cdiv(n, PB),), (triton.cdiv(n, SB), triton.cdiv(d, BD))

    for _ in range(eff_iters):
        mv1 = (M_raw * V1).sum(dim=1).contiguous()
        mv2 = (M_raw * V2).sum(dim=1).contiguous()
        _proj_sub_weight_2axes_kernel[gp](
            X_ord, assign_i32, V1, V2, mv1, mv2, w_ord, buf1, buf2,
            n, d, X_ord.stride(0), X_ord.stride(1), V1.stride(0), V1.stride(1),
            APPLY_W=True, BLOCK_N=PB, BLOCK_D=BD,
        )
        raw_V1.zero_()
        raw_V2.zero_()
        s1.zero_()
        s2.zero_()
        _scatter_2axes_kernel[gs](
            X_ord, assign_i32, buf1, buf2, raw_V1, raw_V2, s1, s2,
            n, d, X_ord.stride(0), X_ord.stride(1), raw_V1.stride(0), raw_V1.stride(1),
            BLOCK_N=SB, BLOCK_D=BD,
        )
        V1_new = raw_V1 - s1.unsqueeze(1) * M_raw
        n1 = torch.linalg.vector_norm(V1_new, dim=1, keepdim=True)
        V1 = torch.where(n1 > 1e-8, V1_new / (n1 + 1e-9), V1).contiguous()

        V2_new = raw_V2 - s2.unsqueeze(1) * M_raw
        if d > 1:
            V2_new = V2_new - (V2_new * V1).sum(dim=1, keepdim=True) * V1
        n2 = torch.linalg.vector_norm(V2_new, dim=1, keepdim=True)
        V2 = torch.where(n2 > 1e-8, V2_new / (n2 + 1e-9), V2).contiguous()

    mv1 = (M_raw * V1).sum(dim=1).contiguous()
    mv2 = (M_raw * V2).sum(dim=1).contiguous()
    _proj_sub_weight_2axes_kernel[gp](
        X_ord, assign_i32, V1, V2, mv1, mv2, w_ord, buf1, buf2,
        n, d, X_ord.stride(0), X_ord.stride(1), V1.stride(0), V1.stride(1),
        APPLY_W=False, BLOCK_N=PB, BLOCK_D=BD,
    )
    del1 = torch.empty(m, device=dev, dtype=torch.float32)
    del2 = torch.empty(m, device=dev, dtype=torch.float32)
    _mode_track_2d_kernel[(m,)](buf1, buf2, w_ord, starts, ends, w_sum_safe, del1, del2, BLOCK_N=256)

    nd = torch.sqrt(del1 * del1 + del2 * del2)
    inv_n = (1.0 / nd.clamp(min=1e-9)).unsqueeze(1)
    V_star = (del1.unsqueeze(1) * inv_n) * V1 + (del2.unsqueeze(1) * inv_n) * V2
    V_star = torch.where(nd.unsqueeze(1) > 1e-8, V_star, V1)
    V_star = (V_star / (torch.linalg.vector_norm(V_star, dim=1, keepdim=True) + 1e-9)).contiguous()
    return V_star, V1


@torch.no_grad()
def estimate_rank1_whitened(
    X_ord: torch.Tensor,
    assign_i32: torch.Tensor,
    w_ord: torch.Tensor,
    w_sum_safe: torch.Tensor,
    M: torch.Tensor,
    V_diag: torch.Tensor,
    prev_U: torch.Tensor | None = None,
    power_iters: int = 4,
    rank1_shrink: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Deterministic whitened dual power iteration for Sandwiched Sherman-Morrison rank-1 covariance.
    Returns (tilde_U [unit-norm in whitened space], lam1 [>= 1.0], lam_perp [= 1.0]).
    """
    dev = X_ord.device
    k, d = M.shape
    inv_std = torch.rsqrt(V_diag.clamp(min=1e-4))

    if prev_U is not None and prev_U.shape == (k, d):
        tilde_U = prev_U / (torch.linalg.vector_norm(prev_U, dim=1, keepdim=True) + 1e-9)
    else:
        dim_idx = torch.arange(k, device=dev) % d
        tilde_U = torch.zeros((k, d), device=dev, dtype=torch.float32)
        tilde_U.scatter_(1, dim_idx.unsqueeze(1), 1.0)

    dim_deg = (torch.arange(k, device=dev) + 1) % d
    u_deg = torch.zeros((k, d), device=dev, dtype=torch.float32)
    u_deg.scatter_(1, dim_deg.unsqueeze(1), 1.0)

    tilde_X = (X_ord - M[assign_i32]) * inv_std[assign_i32]

    for _ in range(max(1, power_iters)):
        proj = (tilde_X * tilde_U[assign_i32]).sum(dim=1)
        tilde_U_new = torch.zeros((k, d), device=dev, dtype=torch.float32)
        tilde_U_new.scatter_add_(0, assign_i32.unsqueeze(1).expand(-1, d), tilde_X * (w_ord * proj).unsqueeze(1))
        norms = torch.linalg.vector_norm(tilde_U_new, dim=1, keepdim=True)
        tilde_U = torch.where(norms < 1e-6, u_deg, tilde_U_new / (norms + 1e-9))

    proj_w = (tilde_X * tilde_U[assign_i32]).sum(dim=1)
    var_w = torch.zeros(k, device=dev, dtype=torch.float32).scatter_add_(0, assign_i32, w_ord * proj_w.square())
    lam_emp = var_w / w_sum_safe
    shrink = w_sum_safe / (w_sum_safe + rank1_shrink)
    lam1 = 1.0 + shrink * torch.clamp(lam_emp - 1.0, min=0.0)
    lam_perp = torch.ones(k, device=dev, dtype=torch.float32)

    return tilde_U, lam1, lam_perp


# =====================================================================
# 3. Assignment, Statistics & Lloyd Refinement
# =====================================================================

@torch.no_grad()
def assign_and_weights(
    X_work: torch.Tensor,
    x_sq: torch.Tensor | None,
    M: torch.Tensor,
    robust_cap_q: float | None = None,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    V_diag: torch.Tensor | None = None,
    cluster_w: torch.Tensor | None = None,
    X_sq_elem: torch.Tensor | None = None,
    compute_dist2: bool = True,
    rank1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Unified chunked assignment for Euclidean, Spherical, Poincare, and Sandwiched Mahalanobis metrics."""
    n, d = X_work.shape
    m = M.shape[0]
    dev = X_work.device
    if metric == "spherical":
        robust_cap_q = None

    need_dist2 = compute_dist2 or (robust_cap_q is not None and n > 1)
    assign = torch.empty(n, device=dev, dtype=torch.int64)
    raw_dist2 = torch.empty(n, device=dev, dtype=torch.float32) if need_dist2 else None

    chunk = 32768
    if V_diag is not None:
        if rank1 is not None:
            tilde_U, lam1, lam_perp = rank1
            V_eff = V_diag * lam_perp.unsqueeze(1)
            inv_v = 1.0 / V_eff.clamp(min=1e-6)
            eta = ((1.0 / lam_perp.clamp(min=1e-6)) - (1.0 / lam1.clamp(min=1.0))).clamp(min=0.0)
            Q_r1 = torch.sqrt(eta).unsqueeze(1) * tilde_U * torch.rsqrt(V_diag.clamp(min=1e-6))
            Q_r1_T = Q_r1.T.contiguous()
            mq = (M * Q_r1).sum(dim=1)
            log_det = (
                torch.log(V_diag.clamp(min=1e-6)).sum(dim=1)
                + torch.log(lam1.clamp(min=1.0))
                + float(max(0, d - 1)) * torch.log(lam_perp.clamp(min=1e-6))
            )
        else:
            V_eff = V_diag
            inv_v = 1.0 / V_eff.clamp(min=1e-6)
            Q_r1_T = None
            mq = None
            log_det = torch.log(V_diag.clamp(min=1e-6)).sum(dim=1)

        mu_inv_v = M * inv_v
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
            if Q_r1_T is not None:
                q_proj = (Xc @ Q_r1_T) - mq
                scores.add_(0.5 * (q_proj * q_proj))
            mx, idx = torch.max(scores, dim=1)
            assign[s:e] = idx
            if need_dist2:
                raw_dist2[s:e] = torch.clamp(-2.0 * mx - pen_term[idx], min=0.0)
    elif metric == "poincare":
        half_x = X_work.dtype == torch.float16
        M_f = M.float()
        m_sq = M_f.square().sum(dim=1).clamp(max=1.0 - 1e-4)
        gamma_m = 1.0 / (1.0 - m_sq).clamp(min=1e-2)
        M_scaled = M_f * gamma_m.unsqueeze(1)
        M_scaled_T = (M_scaled.half() if half_x else M_scaled).T.contiguous()
        c_term = 0.5 * m_sq * gamma_m

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            Xc = X_work[s:e]
            xsq_c = x_sq[s:e] if x_sq is not None else Xc.float().square().sum(dim=1)
            scores = torch.mm(Xc, M_scaled_T)
            if half_x:
                scores = scores.float()
            scores = scores - c_term - 0.5 * xsq_c.unsqueeze(1) * gamma_m.unsqueeze(0)
            mx, idx = torch.max(scores, dim=1)
            assign[s:e] = idx
            if need_dist2:
                # 2 * sinh^2(d_H / 2) preserves scale invariance across the ball boundary
                raw_dist2[s:e] = torch.clamp((-4.0 * mx) / (1.0 - xsq_c).clamp(min=1e-3), min=0.0)
    else:
        is_sph = (metric == "spherical")
        M_eval = F.normalize(M, p=2, dim=-1) if is_sph else M
        half_x = X_work.dtype == torch.float16
        M_T = (M_eval.half() if half_x else M_eval).T.contiguous()
        c_half = None if is_sph else 0.5 * torch.linalg.vector_norm(M_eval, dim=1).square()

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            if is_sph:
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
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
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

    if metric == "spherical":
        M = F.normalize(M_raw, p=2, dim=-1)
    elif metric == "poincare":
        x_ord_sq = X_ord.float().square().sum(dim=1)
        one_minus_x2 = (1.0 - x_ord_sq).clamp(min=1e-2)
        w_einstein = w_ord * ((1.0 + x_ord_sq) / one_minus_x2)
        w_ein_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign_sorted, w_einstein)
        X_ein = X_ord.float() * (w_ord * (2.0 / one_minus_x2)).unsqueeze(1)
        sums_ein = torch.zeros((m, d), device=dev, dtype=torch.float32)
        sums_ein.index_add_(0, assign_sorted, X_ein)
        M_klein = sums_ein / w_ein_sum.clamp(min=1e-6).unsqueeze(1)
        M_p = einstein_midpoint_from_klein(M_klein)
        M = torch.where((counts >= 1).unsqueeze(1), M_p, M_raw)
    else:
        M = M_raw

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
    X: torch.Tensor,
    x_sq: torch.Tensor | None,
    C_init: torch.Tensor,
    steps: int = 5,
    robust_cap_q: float | None = None,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    min_child_w: float = 1.0,
    V_diag: torch.Tensor | None = None,
    cluster_w: torch.Tensor | None = None,
    var_shrink: float = 8.0,
    var_floor: float = 1e-4,
    return_assign: bool = True,
    rank1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    use_rank1: bool = False,
    rank1_shrink: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, tuple | None]:
    """Lloyd/EM polish with boolean tensor slicing. Always returns a fixed 5-element tuple."""
    C_curr = C_init.clone()
    k = C_curr.shape[0]
    compute_var = (V_diag is not None)
    curr_rank1 = rank1

    for _ in range(max(1, steps)):
        if k == 0:
            break

        assign, w_pt, _ = assign_and_weights(
            X, x_sq, C_curr, robust_cap_q, metric=metric,
            V_diag=V_diag, cluster_w=cluster_w,
            compute_dist2=(robust_cap_q is not None),
            rank1=curr_rank1,
        )

        X_ord, assign_i32, w_ord, _, _, _, _, w_sum, w_sum_safe, M_new, V_new = sort_and_cluster_stats(
            X, assign, w_pt, None, k, C_fallback=C_curr, metric=metric,
            compute_var=compute_var, var_shrink=var_shrink, var_floor=var_floor,
        )

        dead_mask = (w_sum < min_child_w)
        if dead_mask.any() and (~dead_mask).any():
            keep = ~dead_mask
            C_curr = M_new[keep]
            k_new = C_curr.shape[0]

            new_ids = torch.cumsum(keep.to(torch.int32), dim=0) - 1
            remap = torch.where(keep, new_ids, -1)
            valid_pts = remap[assign_i32] >= 0

            assign_i32 = remap[assign_i32][valid_pts]
            X_ord = X_ord[valid_pts]
            w_ord = w_ord[valid_pts]

            if V_diag is not None:
                V_diag = V_new[keep]
            w_sum_safe = w_sum_safe[keep]

            if cluster_w is not None:
                cluster_w = w_sum[keep] / w_sum[keep].sum().clamp(min=1e-9)
            if curr_rank1 is not None:
                curr_rank1 = (curr_rank1[0][keep], curr_rank1[1][keep], curr_rank1[2][keep])
            k = k_new
        else:
            C_curr = torch.where((w_sum >= min_child_w).unsqueeze(1), M_new, C_curr)
            if V_diag is not None:
                V_diag = torch.where((w_sum >= min_child_w).unsqueeze(1), V_new, V_diag)
            if cluster_w is not None:
                cluster_w = w_sum / w_sum.sum().clamp(min=1e-9)

        if use_rank1 and k > 0:
            prev_U = curr_rank1[0] if curr_rank1 is not None else None
            curr_rank1 = estimate_rank1_whitened(
                X_ord, assign_i32, w_ord, w_sum_safe, C_curr, V_diag,
                prev_U=prev_U, power_iters=2, rank1_shrink=rank1_shrink,
            )

    assign_out = None
    if return_assign and k > 0:
        assign_out, _, _ = assign_and_weights(
            X, x_sq, C_curr, None, metric=metric,
            V_diag=V_diag, cluster_w=cluster_w,
            compute_dist2=False, rank1=curr_rank1,
        )

    return C_curr, V_diag, cluster_w, assign_out, curr_rank1


# =====================================================================
# 4. Divisive KDE Valley Detection & Probing
# =====================================================================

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
    if V_axis.ndim == 1:
        V_axis = V_axis.unsqueeze(0)
    proj = proj_buf if proj_buf is not None else torch.empty(n, device=dev, dtype=torch.float32)
    PROJ_BLOCK_N = 32 if n <= 4096 else 64
    BLOCK_D = 128 if d >= 64 else 64
    _proj_axis_kernel[(triton.cdiv(n, PROJ_BLOCK_N),)](
        X_ord, assign_i32, V_axis, proj,
        n, d, X_ord.stride(0), X_ord.stride(1), V_axis.stride(0), V_axis.stride(1),
        BLOCK_N=PROJ_BLOCK_N, BLOCK_D=BLOCK_D,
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
    K_kernel = K_kernel / (K_kernel.sum(dim=1, keepdim=True) + 1e-6)
    dens_ab = torch.bmm(K_kernel, raw_ab)

    p_A = dens_ab[:, :, 0] / (dens_ab[:, :, 0].sum(dim=1, keepdim=True) + 1e-6)
    p_B = dens_ab[:, :, 1] / (dens_ab[:, :, 1].sum(dim=1, keepdim=True) + 1e-6)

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

    SCAT_BLOCK_N = 64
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
    prev_V: torch.Tensor,
    num_bins: int,
    dist2: torch.Tensor,
    bw_scale: float,
    min_child_w: float,
    valley_rel_thresh: float,
    agree_thresh: float,
    num_probes: int,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    allow_bisect_fallback: bool = False,
    probe_mode: Literal["tangent_noise", "deterministic"] = "deterministic",
    tau: float = 0.25,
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

    V_star, V1 = propose_vstar(
        X_ord, assign_i32, w_ord, w_sum_safe, M,
        prev_V=prev_V, power_iters=3, starts=starts, ends=ends,
    )

    cand_axes = [V_star, V1]
    for probe_idx in range(1, num_probes):
        if probe_mode == "tangent_noise":
            z_noise = torch.randn_like(V_star)
            cand_axes.append(project_tangent_sphere(V_star, z_noise, tau=tau))
        else:
            dim_idx = (torch.arange(m, device=dev) + probe_idx) % d
            e_can = torch.zeros((m, d), device=dev, dtype=torch.float32)
            e_can.scatter_(1, dim_idx.unsqueeze(1), 1.0)
            cand_axes.append(project_tangent_sphere(V_star, e_can, tau=tau))

    for ax_group in (0, 1):
        if ax_group == 0:
            axes_list = cand_axes
        else:
            if best_valid.any() or m > 12:
                break
            dim0 = torch.arange(m, device=dev) % d
            e0 = torch.zeros((m, d), device=dev, dtype=torch.float32)
            e0.scatter_(1, dim0.unsqueeze(1), 1.0)
            axes_list = [project_tangent_sphere(V_star, e0, tau=0.75)]
            for seed_idx in range(3):
                V_loc = torch.empty((m, d), device=dev, dtype=torch.float32)
                has_loc = False
                for c in range(m):
                    s, e = int(starts[c].item()), int(ends[c].item())
                    if e - s >= 32:
                        has_loc = True
                        Xc = X_ord[s:min(e, s + 512)].float()
                        x0 = Xc[seed_idx % Xc.shape[0]]
                        d2 = (Xc - x0).square().sum(dim=1)
                        nn = torch.topk(d2, min(32, max(8, Xc.shape[0] // 16)), largest=False).indices
                        dv = Xc[nn].mean(dim=0) - M[c]
                        V_loc[c] = dv / (dv.norm() + 1e-9)
                    else:
                        V_loc[c] = V_star[c]
                if has_loc:
                    axes_list.append(V_loc)

        for V_ax in axes_list:
            valid_sp, can_sp, sc, dsse, Cl, Cr = eval_axis_kde_valley(
                X_ord, assign_i32, w_ord, is_B_ord, starts, ends,
                total_cnt, w_sum, w_sum_safe, M, V_ax,
                num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
                allow_bisect_fallback=allow_bisect_fallback,
                compute_split_centroids=True,
                proj_buf=proj_buf,
            )
            if metric == "spherical":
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

            if (best_valid | (w_sum < 2.0 * min_child_w)).all():
                break

    return best_valid, best_bisect, best_score, best_dsse, best_Cl, best_Cr, best_V


@torch.no_grad()
def divisive_kde_loop(
    X_work: torch.Tensor,
    x_sq: torch.Tensor,
    is_B: torch.Tensor,
    k_limit: int,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    bw_scale: float = 0.85,
    min_child_w: float = 12.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    num_probes: int = 2,
    force_to_k: bool = False,
    init_C: torch.Tensor | None = None,
    valley_boost: float = 2.5,
    probe_mode: Literal["tangent_noise", "deterministic"] = "deterministic",
) -> tuple[torch.Tensor, int]:
    """Divisive KDE splitting loop. Returns (centroids, split_rounds)."""
    n, d = X_work.shape
    dev = X_work.device
    num_bins = 64
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()

    if init_C is not None:
        C = init_C.float().clone()
    else:
        m_vec = X_work.mean(dim=0, keepdim=True)
        if metric == "spherical":
            if m_vec.norm() < 1e-3:
                if probe_mode == "tangent_noise":
                    v = torch.randn((1, d), device=dev)
                    v = v / (v.norm() + 1e-9)
                else:
                    v = F.one_hot(torch.zeros(1, device=dev, dtype=torch.int64), num_classes=d).float()
                for _ in range(4):
                    v = (X_work @ v.T).T @ X_work
                    v = v / (v.norm() + 1e-9)
                C = v
            else:
                C = F.normalize(m_vec, p=2, dim=-1)
        elif metric == "poincare":
            one_minus_x2 = (1.0 - x_sq).clamp(min=1e-2)
            w_ein = (1.0 + x_sq) / one_minus_x2
            k_mean = (X_work * (2.0 / one_minus_x2).unsqueeze(1)).sum(dim=0, keepdim=True) / w_ein.sum().clamp(min=1e-6)
            C = einstein_midpoint_from_klein(k_mean)
        else:
            C = m_vec

    prev_V = torch.zeros((C.shape[0], d), device=dev, dtype=torch.float32)
    eff_robust = None if metric == "spherical" else robust_cap_q
    proj_buf = torch.empty(n, device=dev, dtype=torch.float32)

    split_rounds = 0
    while C.shape[0] < k_limit:
        m = C.shape[0]
        budget = k_limit - m

        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, C, eff_robust, metric=metric, compute_dist2=(eff_robust is not None)
        )
        X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, M_raw, _ = sort_and_cluster_stats(
            X_work, assign, w_pt, is_B, m, C_fallback=C, metric=metric,
            compute_var=False, return_raw_mean=True,
        )

        valid_sp, can_bisect, _, delta_sse, C_left, C_right, V_star = detect_valleys_multiprobe(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, prev_V, num_bins, dist2, bw_scale,
            min_child_w, valley_rel_thresh, agree_thresh, num_probes, metric=metric,
            allow_bisect_fallback=force_to_k, probe_mode=probe_mode,
            proj_buf=proj_buf,
        )
        if metric == "poincare":
            nl = torch.linalg.vector_norm(C_left, dim=1, keepdim=True)
            nr = torch.linalg.vector_norm(C_right, dim=1, keepdim=True)
            C_left = torch.where(nl > (1.0 - 1e-4), C_left * ((1.0 - 1e-4) / nl.clamp(min=1e-9)), C_left)
            C_right = torch.where(nr > (1.0 - 1e-4), C_right * ((1.0 - 1e-4) / nr.clamp(min=1e-9)), C_right)
            m2 = M.square().sum(dim=1).clamp(max=1.0 - 1e-4)
            one_minus_m2_sq = (1.0 - m2).square() + 1e-3
            delta_sse = delta_sse / one_minus_m2_sq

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

    return C, split_rounds


# =====================================================================
# 5. Collision & Unimodal Merging
# =====================================================================

@torch.no_grad()
def merge_colliding_gaussians(
    X_c: torch.Tensor,
    x_c_sq: torch.Tensor,
    M: torch.Tensor,
    V_diag: torch.Tensor,
    cluster_w: torch.Tensor,
    collide_drop_thresh: float = 0.11,
    em_steps_per_round: int = 1,
    robust_cap_q: float | None = None,
    min_child_w: float = 8.0,
    var_shrink: float = 8.0,
    var_floor: float = 1e-4,
    rank1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    rank1_shrink: float = 16.0,
    max_rounds: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple | None]:
    """Greedy directional Mahalanobis + split-half KDE chord valley collision merger."""
    dev = X_c.device
    n = X_c.shape[0]
    curr_M = M.clone()
    curr_V = V_diag.clone()
    curr_w = cluster_w.clone()
    curr_r1 = rank1

    idx_h = torch.arange(n, device=dev, dtype=torch.int64)
    idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
    idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
    is_B = ((idx_h ^ (idx_h >> 16)) & 1).float()

    num_bins = 64
    idx_b = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx_b.unsqueeze(0) - idx_b.unsqueeze(1)).square()
    X2_raw = X_c * X_c

    merged_any = False

    for _ in range(max_rounds):
        m = curr_M.shape[0]
        if m <= 1:
            break

        assign, w_pt, _ = assign_and_weights(
            X_c, x_c_sq, curr_M, robust_cap_q, metric="euclidean",
            V_diag=curr_V, cluster_w=curr_w, X_sq_elem=X2_raw,
            compute_dist2=(robust_cap_q is not None), rank1=curr_r1,
        )
        w_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign, w_pt)
        counts = torch.bincount(assign, minlength=m)
        alive = (counts >= 2) & (w_sum >= min_child_w)
        if not alive.all():
            if not alive.any():
                alive[w_sum.argmax()] = True
            curr_M, curr_V = curr_M[alive], curr_V[alive]
            curr_w = w_sum[alive] / w_sum[alive].sum().clamp(min=1e-9)
            if curr_r1 is not None:
                curr_r1 = (curr_r1[0][alive], curr_r1[1][alive], curr_r1[2][alive])
            continue

        ii, jj = torch.triu_indices(m, m, offset=1, device=dev)
        diff = curr_M[jj] - curr_M[ii]
        d2_mm = (diff * diff).sum(dim=1)
        u2 = (diff * diff) / d2_mm.clamp(min=1e-18).unsqueeze(1)
        s2_i = (u2 * curr_V[ii]).sum(dim=1).clamp(min=1e-8)
        s2_j = (u2 * curr_V[jj]).sum(dim=1).clamp(min=1e-8)
        pair_cost = d2_mm / (s2_i + s2_j)
        sep_min_diag = d2_mm / torch.minimum(s2_i, s2_j)

        cand_mask = (pair_cost <= 13.5) & (sep_min_diag <= 49.0)
        if not cand_mask.any():
            break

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

        val_cent, v_norm = _eval_edge_valleys_cent(
            X_c, assign, w_pt, is_B, curr_M, a_ids, b_ids,
            num_bins, dist2, bw_scale=1.05, min_valley_w=min_child_w,
            valley_rel_thresh=collide_drop_thresh, agree_thresh=0.32,
        )
        should_merge = (~val_cent) | (v_norm < 1e-6)
        if not should_merge.any():
            break

        s_a, s_b = a_ids[should_merge], b_ids[should_merge]
        order = torch.argsort(c_cost[should_merge])
        used = [False] * m
        pick_a, pick_b = [], []
        for u, v in zip(s_a[order].tolist(), s_b[order].tolist()):
            if not used[u] and not used[v]:
                used[u] = used[v] = True
                pick_a.append(u)
                pick_b.append(v)

        merged_any = True
        a_m = torch.tensor(pick_a, device=dev, dtype=torch.int64)
        b_m = torch.tensor(pick_b, device=dev, dtype=torch.int64)
        wa = curr_w[a_m].unsqueeze(1)
        wb = curr_w[b_m].unsqueeze(1)
        wab = (wa + wb).clamp(min=1e-9)
        mab = (wa * curr_M[a_m] + wb * curr_M[b_m]) / wab
        vab = (wa * (curr_V[a_m] + (curr_M[a_m] - mab).square()) + wb * (curr_V[b_m] + (curr_M[b_m] - mab).square())) / wab

        keep = torch.ones(m, device=dev, dtype=torch.bool)
        keep[b_m] = False
        curr_M[a_m] = mab
        curr_V[a_m] = vab.clamp(min=var_floor)
        curr_w[a_m] = wab.squeeze(1)

        curr_M = curr_M[keep]
        curr_V = curr_V[keep]
        curr_w = curr_w[keep] / curr_w[keep].sum().clamp(min=1e-9)
        if curr_r1 is not None:
            curr_r1 = (curr_r1[0][keep], curr_r1[1][keep], curr_r1[2][keep])

    if merged_any and em_steps_per_round > 0 and curr_M.shape[0] > 0:
        curr_M, curr_V, curr_w, _, curr_r1 = lloyd_refine(
            X_c, x_c_sq, curr_M, steps=em_steps_per_round, robust_cap_q=robust_cap_q,
            metric="euclidean", min_child_w=min_child_w, V_diag=curr_V, cluster_w=curr_w,
            var_shrink=var_shrink, var_floor=var_floor, return_assign=False,
            rank1=curr_r1, use_rank1=(curr_r1 is not None), rank1_shrink=rank1_shrink,
        )

    return curr_M, curr_V, curr_w, curr_r1


@torch.no_grad()
def merge_unimodal_pairs(
    X_work: torch.Tensor,
    x_sq: torch.Tensor,
    is_B: torch.Tensor,
    C: torch.Tensor,
    bw_scale: float = 0.85,
    min_valley_w: float = 6.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    robust_cap_q: float | None = None,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    min_keep_w: float = 3.0,
    num_bins: int = 64,
) -> torch.Tensor:
    """Pairwise Ward edge validation with split-half KDE valley confirmation."""
    dev = X_work.device
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()
    eff_robust = None if metric == "spherical" else robust_cap_q

    for _ in range(4):
        m = C.shape[0]
        if m <= 1:
            break

        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, C, eff_robust, metric=metric, compute_dist2=(eff_robust is not None)
        )
        w_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign, w_pt)
        counts = torch.bincount(assign, minlength=m)
        alive = (counts >= 2) & (w_sum >= min_keep_w)
        if not alive.all():
            if not alive.any():
                alive[w_sum.argmax()] = True
            C = C[alive]
            continue

        if metric == "poincare":
            one_minus_x2 = (1.0 - x_sq).clamp(min=1e-2)
            w_eff = w_pt * ((1.0 + x_sq) / one_minus_x2)
            w_ein_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign, w_eff)
            sums = torch.zeros_like(C)
            sums.index_add_(0, assign, X_work * (w_pt * (2.0 / one_minus_x2)).unsqueeze(1))
            M = einstein_midpoint_from_klein(sums / w_ein_sum.clamp(min=1e-6).unsqueeze(1))
        else:
            sums = torch.zeros_like(C)
            sums.index_add_(0, assign, X_work * w_pt.unsqueeze(1))
            M = sums / w_sum.clamp(min=1e-6).unsqueeze(1)
            if metric == "spherical":
                M = F.normalize(M, p=2, dim=-1)

        ar_m = torch.arange(m, device=dev, dtype=torch.int64)
        m_sq = (M * M).sum(dim=1)
        d2_mm = (m_sq.unsqueeze(1) + m_sq.unsqueeze(0) - 2.0 * (M @ M.T)).clamp(min=0.0)
        if metric == "poincare":
            cf = 1.0 / (1.0 - m_sq.clamp(max=1.0 - 1e-4)).clamp(min=1e-2)
            d2_mm = d2_mm * (cf.unsqueeze(1) * cf.unsqueeze(0))
        w_prod = (w_sum.unsqueeze(1) * w_sum.unsqueeze(0)) / (w_sum.unsqueeze(1) + w_sum.unsqueeze(0)).clamp(min=1e-6)
        ward_mat = (w_prod * d2_mm).masked_fill(torch.eye(m, device=dev, dtype=torch.bool), 1e30)

        nn = ward_mat.argmin(dim=1)
        u_e = torch.minimum(ar_m, nn)
        v_e = torch.maximum(ar_m, nn)
        edges = torch.unique(torch.stack([u_e, v_e], dim=1), dim=0)
        a_ids, b_ids = edges[:, 0], edges[:, 1]

        val_cent, v_norm = _eval_edge_valleys_cent(
            X_work, assign, w_pt, is_B, M, a_ids, b_ids,
            num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh,
        )
        cand = (~val_cent) | (v_norm < 1e-6)
        if not cand.any():
            C = M
            break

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
        if metric != "spherical":
            P = a_m.numel()
            pair_map = torch.full((m,), -1, device=dev, dtype=torch.int64)
            p_ar = torch.arange(P, device=dev, dtype=torch.int64)
            pair_map[a_m] = p_ar
            pair_map[b_m] = p_ar
            pt_pair = pair_map[assign]
            mask_p = pt_pair >= 0

            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, p_cnt, pw_sum, pw_safe, _, M_p_raw, _ = sort_and_cluster_stats(
                X_work[mask_p], pt_pair[mask_p], w_pt[mask_p], is_B[mask_p], P, metric="euclidean", return_raw_mean=True
            )
            v_star, _ = propose_vstar(
                X_ord, assign_i32, w_ord, pw_safe, M_p_raw, prev_V=None, power_iters=3, starts=starts, ends=ends
            )
            val_star, *_ = eval_axis_kde_valley(
                X_ord, assign_i32, w_ord, is_B_ord, starts, ends, p_cnt,
                pw_sum, pw_safe, M_p_raw, v_star, num_bins, dist2, bw_scale,
                min_valley_w, valley_rel_thresh, agree_thresh, compute_split_centroids=False,
            )
            ok = (~val_star) | ((M[b_m] - M[a_m]).norm(dim=1) < 1e-6)
            if not ok.any():
                C = M
                break
            a_m, b_m = a_m[ok], b_m[ok]

        wa = w_sum[a_m].unsqueeze(1)
        wb = w_sum[b_m].unsqueeze(1)
        merged = (wa * M[a_m] + wb * M[b_m]) / (wa + wb).clamp(min=1e-6)
        if metric == "spherical":
            merged = F.normalize(merged, p=2, dim=-1)
        elif metric == "poincare":
            nl = torch.linalg.vector_norm(merged, dim=1, keepdim=True)
            merged = torch.where(nl > (1.0 - 1e-4), merged * ((1.0 - 1e-4) / nl.clamp(min=1e-9)), merged)

        keep = torch.ones(m, device=dev, dtype=torch.bool)
        keep[b_m] = False
        M[a_m] = merged
        C = M[keep]

    return C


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
    min_valley_w: float,
    valley_rel_thresh: float,
    agree_thresh: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservative split-half linear-splatted KDE valley evaluation along pairwise inter-cluster chords."""
    dev = X_work.device
    m = M.shape[0]
    E = a_ids.numel()

    diff = M[b_ids] - M[a_ids]
    v_norm = diff.norm(dim=1)
    v_cent = diff / v_norm.clamp(min=1e-9).unsqueeze(1)
    P_all = X_work @ v_cent.T

    inc = torch.zeros((m, E), device=dev, dtype=torch.bool)
    e_ar = torch.arange(E, device=dev, dtype=torch.int64)
    inc[a_ids, e_ar] = True
    inc[b_ids, e_ar] = True

    pt_idx, edge_idx = torch.nonzero(inc[assign], as_tuple=True)
    if pt_idx.numel() == 0:
        return torch.zeros(E, device=dev, dtype=torch.bool), v_norm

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

    inlier_ie = w_ie >= 0.5
    p_min_src = torch.where(inlier_ie, proj_ie, torch.full_like(proj_ie, 1e30))
    p_max_src = torch.where(inlier_ie, proj_ie, torch.full_like(proj_ie, -1e30))
    p_in_min = torch.full((E,), 1e30, device=dev, dtype=torch.float32).scatter_reduce_(
        0, edge_idx, p_min_src, reduce="amin", include_self=True
    )
    p_in_max = torch.full((E,), -1e30, device=dev, dtype=torch.float32).scatter_reduce_(
        0, edge_idx, p_max_src, reduce="amax", include_self=True
    )
    has_in = p_in_min <= p_in_max
    p_min_in = torch.where(has_in, p_in_min, mu_e)
    p_max_in = torch.where(has_in, p_in_max, mu_e)

    lo_e = torch.maximum(torch.minimum(mu_e - 4.0 * std_e, p_min_in), mu_e - 18.0 * std_e)
    hi_e = torch.minimum(torch.maximum(mu_e + 4.0 * std_e, p_max_in), mu_e + 18.0 * std_e)
    span_e = torch.clamp(hi_e - lo_e, min=2e-4)

    max_bin = float(num_bins - 1)
    raw_pos = (proj_ie - lo_e[edge_idx]) / span_e[edge_idx] * max_bin
    in_bounds = (raw_pos >= 0.0) & (raw_pos <= max_bin)
    pos = torch.clamp(raw_pos, 0.0, max_bin - 1e-4)
    b0 = pos.long()
    b1 = torch.clamp(b0 + 1, max=num_bins - 1)
    frac = pos - b0.float()

    flat_0 = edge_idx * num_bins + b0
    flat_1 = edge_idx * num_bins + b1
    w_in = torch.where(in_bounds, w_ie, 0.0)
    w0 = w_in * (1.0 - frac)
    w1 = w_in * frac

    hist_A = torch.zeros(E * num_bins, device=dev, dtype=torch.float32).scatter_add_(
        0, flat_0, w0 * (1.0 - isB_ie)
    ).scatter_add_(
        0, flat_1, w1 * (1.0 - isB_ie)
    ).view(E, num_bins)

    hist_B = torch.zeros(E * num_bins, device=dev, dtype=torch.float32).scatter_add_(
        0, flat_0, w0 * isB_ie
    ).scatter_add_(
        0, flat_1, w1 * isB_ie
    ).view(E, num_bins)

    raw_ab = torch.stack([hist_A, hist_B], dim=2)
    std_bins = torch.clamp((std_e / span_e) * max_bin, min=1.0)
    h_bins = torch.clamp(bw_scale * std_bins * (0.5 * cnt_e).clamp(min=2.0).pow(-0.2), min=0.75)
    K_kernel = torch.exp(-0.5 * dist2.unsqueeze(0) / (h_bins * h_bins).view(E, 1, 1))
    K_kernel = K_kernel / (K_kernel.sum(dim=1, keepdim=True) + 1e-6)
    dens_ab = torch.bmm(K_kernel, raw_ab)

    p_A = dens_ab[:, :, 0] / (dens_ab[:, :, 0].sum(dim=1, keepdim=True) + 1e-6)
    p_B = dens_ab[:, :, 1] / (dens_ab[:, :, 1].sum(dim=1, keepdim=True) + 1e-6)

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
    valid_bin = (min_side_w >= min_valley_w) & (rel_drop >= rel_thresh) & (global_drop >= 0.015)

    p_mean = 0.5 * (p_A + p_B)
    cdf = torch.cumsum(p_mean, dim=1).clamp(0.0, 1.0)
    center_wt = torch.sqrt((4.0 * cdf * (1.0 - cdf)).clamp(min=0.0))
    best_score = torch.where(valid_bin, abs_drop * center_wt, -1.0).max(dim=1).values

    df_A = p_A[:, 1:] - p_A[:, :-1]
    df_B = p_B[:, 1:] - p_B[:, :-1]
    agree = (df_A * df_B).sum(dim=1) / ((df_A.norm(dim=1) * df_B.norm(dim=1)) + 1e-8)
    has_valley = (best_score > 0.0) & (agree > agree_thresh) & (w_e >= 2.0 * min_valley_w)

    return has_valley, v_norm

