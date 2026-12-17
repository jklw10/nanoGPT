import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from models.non_ml.triton_clusters import (
    kmeans_v11,
    warmup_kmeans_graphs,
    warmup_polish_graphs,
)


@triton.jit
def _store_buf(ptr, val, mask, USE_BF16: tl.constexpr):
    if USE_BF16:
        tl.store(ptr, val.to(tl.bfloat16), mask=mask)
    else:
        tl.store(ptr, val, mask=mask)


@triton.jit
def _u_rel_kernel(
    ck_ptr,
    u_rel_ptr,
    L_c,
    C,
    L_PAD: tl.constexpr,
    C_PAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_l = tl.arange(0, L_PAD)
    offs_c = tl.arange(0, C_PAD)
    mask_l = offs_l < L_c
    ck = tl.load(ck_ptr + pid * L_c + offs_l, mask=mask_l, other=-1)
    one_hot = tl.where(
        (ck[:, None] == offs_c[None, :]) & mask_l[:, None], 1, 0
    ).to(tl.int32)
    u_rel = tl.cumsum(one_hot, axis=0)
    tl.store(
        u_rel_ptr + pid * L_c * C + offs_l[:, None] * C + offs_c[None, :],
        u_rel,
        mask=mask_l[:, None] & (offs_c[None, :] < C),
    )


@torch.library.custom_op("cluster_attn::compute_u_rel", mutates_args=())
def _compute_u_rel_op(
    ck_bh: torch.Tensor, nc: int, L_c: int, C: int
) -> torch.Tensor:
    BH = ck_bh.shape[0]
    u_rel = torch.empty((BH, nc, L_c, C), device=ck_bh.device, dtype=torch.int32)
    _u_rel_kernel[(BH * nc,)](
        ck_bh.contiguous(),
        u_rel,
        L_c,
        C,
        L_PAD=max(16, triton.next_power_of_2(L_c)),
        C_PAD=max(2, triton.next_power_of_2(C)),
        num_warps=4,
    )
    return u_rel


@_compute_u_rel_op.register_fake
def _(ck_bh, nc, L_c, C):
    return torch.empty(
        (ck_bh.shape[0], nc, L_c, C), device=ck_bh.device, dtype=torch.int32
    )


@triton.jit
def _inter_kv_fwd_kernel(
    k_ptr,
    v_ptr,
    ck_ptr,
    u_rel_ptr,
    rates_ptr,
    dS_buf_ptr,
    dz_buf_ptr,
    T_pad,
    T_valid,
    nc,
    n_write,
    H,
    L_c,
    F,
    D,
    C: tl.constexpr,
    M_LOC: tl.constexpr,
    L_PAD: tl.constexpr,
    F_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    USE_BF16: tl.constexpr,
    USE_DENOM: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    h = bh % H
    K_TOT: tl.constexpr = C + M_LOC

    offs_l = tl.arange(0, L_PAD)
    offs_f = tl.arange(0, F_PAD)
    offs_d = tl.arange(0, D_PAD)
    mask_l = offs_l < L_c
    mask_f = offs_f < F
    mask_d = offs_d < D
    mask_fd = mask_f[:, None] & mask_d[None, :]

    t_vec = m * L_c + offs_l
    mask_t = mask_l & (t_vec < T_valid)
    L_valid = tl.minimum(L_c, tl.maximum(0, T_valid - m * L_c))

    K_m = tl.load(
        k_ptr + (bh * T_pad + t_vec[:, None]) * F + offs_f[None, :],
        mask=mask_t[:, None] & mask_f[None, :],
        other=0.0,
    ).to(tl.float32)
    V_m = tl.load(
        v_ptr + (bh * T_pad + t_vec[:, None]) * D + offs_d[None, :],
        mask=mask_t[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    if USE_BF16:
        V_dot = V_m.to(tl.bfloat16)
    else:
        V_dot = V_m

    if C > 0:
        ck_vec = tl.load(ck_ptr + bh * T_pad + t_vec, mask=mask_t, other=-1)
        for c in range(C):
            dU = tl.load(
                u_rel_ptr + ((bh * nc + m) * L_c + (L_c - 1)) * C + c
            )
            if dU > 0:
                rate = tl.load(rates_ptr + h * K_TOT + c)
                u_vec = tl.load(
                    u_rel_ptr + ((bh * nc + m) * L_c + offs_l) * C + c,
                    mask=mask_l,
                    other=0,
                )
                hit_k = ck_vec == c
                beta_vec = tl.where(
                    hit_k, tl.exp(-(dU - u_vec).to(tl.float32) * rate), 0.0
                )
                K_scaled = K_m * beta_vec[:, None]
                if USE_BF16:
                    dS_c = tl.dot(
                        tl.trans(K_scaled.to(tl.bfloat16)),
                        V_dot,
                        allow_tf32=ALLOW_TF32,
                    )
                else:
                    dS_c = tl.dot(
                        tl.trans(K_scaled), V_dot, allow_tf32=ALLOW_TF32
                    )
                buf_base = ((bh * n_write + m) * K_TOT + c) * F * D
                _store_buf(
                    dS_buf_ptr
                    + buf_base
                    + offs_f[:, None] * D
                    + offs_d[None, :],
                    dS_c,
                    mask_fd,
                    USE_BF16,
                )
                if USE_DENOM:
                    z_base = ((bh * n_write + m) * K_TOT + c) * F
                    _store_buf(
                        dz_buf_ptr + z_base + offs_f,
                        tl.sum(K_scaled, axis=0),
                        mask_f,
                        USE_BF16,
                    )

    if M_LOC > 0:
        if L_valid > 0:
            ej_loc = (L_valid - 1 - offs_l).to(tl.float32)
            for m_br in tl.static_range(M_LOC):
                slot = C + m_br
                rate = tl.load(rates_ptr + h * K_TOT + slot)
                beta_vec = tl.where(
                    mask_t, tl.exp(-tl.maximum(ej_loc, 0.0) * rate), 0.0
                )
                K_scaled = K_m * beta_vec[:, None]
                if USE_BF16:
                    dS_c = tl.dot(
                        tl.trans(K_scaled.to(tl.bfloat16)),
                        V_dot,
                        allow_tf32=ALLOW_TF32,
                    )
                else:
                    dS_c = tl.dot(
                        tl.trans(K_scaled), V_dot, allow_tf32=ALLOW_TF32
                    )
                buf_base = ((bh * n_write + m) * K_TOT + slot) * F * D
                _store_buf(
                    dS_buf_ptr
                    + buf_base
                    + offs_f[:, None] * D
                    + offs_d[None, :],
                    dS_c,
                    mask_fd,
                    USE_BF16,
                )
                if USE_DENOM:
                    z_base = ((bh * n_write + m) * K_TOT + slot) * F
                    _store_buf(
                        dz_buf_ptr + z_base + offs_f,
                        tl.sum(K_scaled, axis=0),
                        mask_f,
                        USE_BF16,
                    )


@triton.jit
def _inter_scan_fwd_kernel(
    u_rel_ptr,
    rates_ptr,
    dS_buf_ptr,
    dz_buf_ptr,
    S_ckpt_ptr,
    z_ckpt_ptr,
    S_final_ptr,
    z_final_ptr,
    T_valid,
    nc,
    n_write,
    n_ckpt,
    H,
    L_c,
    F,
    D,
    C: tl.constexpr,
    K_TOT: tl.constexpr,
    F_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    SAVE_FINAL: tl.constexpr,
    USE_BF16: tl.constexpr,
    USE_DENOM: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    k_idx = tl.program_id(1).to(tl.int64)
    h = bh % H

    rate = tl.load(rates_ptr + h * K_TOT + k_idx)
    offs_f = tl.arange(0, F_PAD)
    offs_d = tl.arange(0, D_PAD)
    mask_f = offs_f < F
    mask_d = offs_d < D
    mask_fd = mask_f[:, None] & mask_d[None, :]

    S_c = tl.zeros((F_PAD, D_PAD), dtype=tl.float32)
    z_c = tl.zeros((F_PAD,), dtype=tl.float32)

    for m in range(n_write):
        if C == 0:
            dU = tl.minimum(L_c, tl.maximum(0, T_valid - m * L_c))
        else:
            if k_idx < C:
                dU = tl.load(
                    u_rel_ptr + ((bh * nc + m) * L_c + (L_c - 1)) * C + k_idx
                )
            else:
                dU = tl.minimum(L_c, tl.maximum(0, T_valid - m * L_c))

        if dU > 0:
            carry = tl.exp(-dU.to(tl.float32) * rate)
            dS_m = tl.load(
                dS_buf_ptr
                + ((bh * n_write + m) * K_TOT + k_idx) * F * D
                + offs_f[:, None] * D
                + offs_d[None, :],
                mask=mask_fd,
                other=0.0,
            ).to(tl.float32)
            S_c = S_c * carry + dS_m
            if USE_DENOM:
                dz_m = tl.load(
                    dz_buf_ptr
                    + ((bh * n_write + m) * K_TOT + k_idx) * F
                    + offs_f,
                    mask=mask_f,
                    other=0.0,
                ).to(tl.float32)
                z_c = z_c * carry + dz_m

        if m < n_ckpt:
            ck_base = ((bh * n_ckpt + m) * K_TOT + k_idx) * F * D
            _store_buf(
                S_ckpt_ptr + ck_base + offs_f[:, None] * D + offs_d[None, :],
                S_c,
                mask_fd,
                USE_BF16,
            )
            if USE_DENOM:
                zk_base = ((bh * n_ckpt + m) * K_TOT + k_idx) * F
                _store_buf(z_ckpt_ptr + zk_base + offs_f, z_c, mask_f, USE_BF16)

    if SAVE_FINAL:
        _store_buf(
            S_final_ptr
            + (bh * K_TOT + k_idx) * F * D
            + offs_f[:, None] * D
            + offs_d[None, :],
            S_c,
            mask_fd,
            USE_BF16,
        )
        if USE_DENOM:
            _store_buf(
                z_final_ptr + (bh * K_TOT + k_idx) * F + offs_f,
                z_c,
                mask_f,
                USE_BF16,
            )


@triton.jit
def _inter_read_fwd_kernel(
    q_ptr,
    cq_ptr,
    gq_ptr,
    u_rel_ptr,
    w_loc_ptr,
    rates_ptr,
    S_ckpt_ptr,
    z_ckpt_ptr,
    num_inter_ptr,
    den_inter_ptr,
    T_pad,
    T_valid,
    nc,
    n_ckpt,
    H,
    L_c,
    F,
    D,
    C: tl.constexpr,
    P: tl.constexpr,
    M_LOC: tl.constexpr,
    L_PAD: tl.constexpr,
    F_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    USE_BF16: tl.constexpr,
    USE_DENOM: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64) + 1
    h = bh % H
    K_TOT: tl.constexpr = C + M_LOC

    offs_l = tl.arange(0, L_PAD)
    offs_f = tl.arange(0, F_PAD)
    offs_d = tl.arange(0, D_PAD)
    mask_l = offs_l < L_c
    mask_f = offs_f < F
    mask_d = offs_d < D
    mask_fd = mask_f[:, None] & mask_d[None, :]

    t_vec = m * L_c + offs_l
    mask_t = mask_l & (t_vec < T_valid)

    Q_m = tl.load(
        q_ptr + (bh * T_pad + t_vec[:, None]) * F + offs_f[None, :],
        mask=mask_t[:, None] & mask_f[None, :],
        other=0.0,
    ).to(tl.float32)
    if USE_BF16:
        Q_dot = Q_m.to(tl.bfloat16)
    else:
        Q_dot = Q_m

    num_acc = tl.zeros((L_PAD, D_PAD), dtype=tl.float32)
    den_acc = tl.zeros((L_PAD,), dtype=tl.float32)

    if C > 0:
        if P == 2:
            cq0 = tl.load(cq_ptr + (bh * T_pad + t_vec) * 2 + 0, mask=mask_t, other=-1)
            cq1 = tl.load(cq_ptr + (bh * T_pad + t_vec) * 2 + 1, mask=mask_t, other=-1)
            gq0 = tl.load(gq_ptr + (bh * T_pad + t_vec) * 2 + 0, mask=mask_t, other=0.0)
            gq1 = tl.load(gq_ptr + (bh * T_pad + t_vec) * 2 + 1, mask=mask_t, other=0.0)
            for c in range(C):
                hit0 = cq0 == c
                hit1 = cq1 == c
                if tl.sum(tl.where(hit0 | hit1, 1, 0)) > 0:
                    S_m = tl.load(
                        S_ckpt_ptr
                        + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F * D
                        + offs_f[:, None] * D
                        + offs_d[None, :],
                        mask=mask_fd,
                        other=0.0,
                    )
                    O_m = tl.dot(Q_dot, S_m, allow_tf32=ALLOW_TF32)
                    rate = tl.load(rates_ptr + h * K_TOT + c)
                    u_vec = tl.load(
                        u_rel_ptr + ((bh * nc + m) * L_c + offs_l) * C + c,
                        mask=mask_l,
                        other=0,
                    )
                    w_c = tl.where(hit0, gq0, 0.0) + tl.where(hit1, gq1, 0.0)
                    scale_c = w_c * tl.exp(-u_vec.to(tl.float32) * rate)
                    num_acc += O_m * scale_c[:, None]
                    if USE_DENOM:
                        z_m = tl.load(
                            z_ckpt_ptr
                            + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F
                            + offs_f,
                            mask=mask_f,
                            other=0.0,
                        ).to(tl.float32)
                        den_acc += tl.sum(Q_m * z_m[None, :], axis=1) * scale_c
        else:
            for c in range(C):
                w_c = tl.zeros((L_PAD,), dtype=tl.float32)
                has_read = 0
                for p in tl.static_range(P):
                    cq_p = tl.load(
                        cq_ptr + (bh * T_pad + t_vec) * P + p, mask=mask_t, other=-1
                    )
                    hit_p = cq_p == c
                    has_read += tl.sum(tl.where(hit_p, 1, 0))
                    gq_p = tl.load(
                        gq_ptr + (bh * T_pad + t_vec) * P + p, mask=hit_p, other=0.0
                    )
                    w_c += tl.where(hit_p, gq_p, 0.0)
                if has_read > 0:
                    S_m = tl.load(
                        S_ckpt_ptr
                        + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F * D
                        + offs_f[:, None] * D
                        + offs_d[None, :],
                        mask=mask_fd,
                        other=0.0,
                    )
                    O_m = tl.dot(Q_dot, S_m, allow_tf32=ALLOW_TF32)
                    rate = tl.load(rates_ptr + h * K_TOT + c)
                    u_vec = tl.load(
                        u_rel_ptr + ((bh * nc + m) * L_c + offs_l) * C + c,
                        mask=mask_l,
                        other=0,
                    )
                    scale_c = w_c * tl.exp(-u_vec.to(tl.float32) * rate)
                    num_acc += O_m * scale_c[:, None]
                    if USE_DENOM:
                        z_m = tl.load(
                            z_ckpt_ptr
                            + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F
                            + offs_f,
                            mask=mask_f,
                            other=0.0,
                        ).to(tl.float32)
                        den_acc += tl.sum(Q_m * z_m[None, :], axis=1) * scale_c

    if M_LOC > 0:
        for m_br in tl.static_range(M_LOC):
            slot = C + m_br
            S_m = tl.load(
                S_ckpt_ptr
                + ((bh * n_ckpt + (m - 1)) * K_TOT + slot) * F * D
                + offs_f[:, None] * D
                + offs_d[None, :],
                mask=mask_fd,
                other=0.0,
            )
            O_m = tl.dot(Q_dot, S_m, allow_tf32=ALLOW_TF32)
            rate = tl.load(rates_ptr + h * K_TOT + slot)
            w_m = tl.load(
                w_loc_ptr + (bh * T_pad + t_vec) * M_LOC + m_br,
                mask=mask_t,
                other=0.0,
            )
            scale_m = w_m * tl.exp(-(offs_l.to(tl.float32) + 1.0) * rate)
            num_acc += O_m * scale_m[:, None]
            if USE_DENOM:
                z_m = tl.load(
                    z_ckpt_ptr
                    + ((bh * n_ckpt + (m - 1)) * K_TOT + slot) * F
                    + offs_f,
                    mask=mask_f,
                    other=0.0,
                ).to(tl.float32)
                den_acc += tl.sum(Q_m * z_m[None, :], axis=1) * scale_m

    tl.store(
        num_inter_ptr + (bh * T_pad + t_vec[:, None]) * D + offs_d[None, :],
        num_acc,
        mask=mask_l[:, None] & mask_d[None, :],
    )
    if USE_DENOM:
        tl.store(den_inter_ptr + bh * T_pad + t_vec, den_acc, mask=mask_l)


@triton.jit
def _inter_read_bwd_kernel(
    q_ptr,
    cq_ptr,
    gq_ptr,
    u_rel_ptr,
    w_loc_ptr,
    rates_ptr,
    S_ckpt_ptr,
    z_ckpt_ptr,
    d_num_ptr,
    d_den_ptr,
    dq_ptr,
    d_gq_ptr,
    dw_loc_ptr,
    dS_buf_ptr,
    dz_buf_ptr,
    d_rate_read_ptr,
    has_read_ptr,
    T_pad,
    T_valid,
    nc,
    n_ckpt,
    H,
    L_c,
    F,
    D,
    C: tl.constexpr,
    P: tl.constexpr,
    M_LOC: tl.constexpr,
    L_PAD: tl.constexpr,
    F_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    USE_BF16: tl.constexpr,
    USE_DENOM: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64) + 1
    h = bh % H
    K_TOT: tl.constexpr = C + M_LOC

    offs_l = tl.arange(0, L_PAD)
    offs_f = tl.arange(0, F_PAD)
    offs_d = tl.arange(0, D_PAD)
    mask_l = offs_l < L_c
    mask_f = offs_f < F
    mask_d = offs_d < D
    mask_fd = mask_f[:, None] & mask_d[None, :]

    t_vec = m * L_c + offs_l
    mask_t = mask_l & (t_vec < T_valid)

    Q_m = tl.load(
        q_ptr + (bh * T_pad + t_vec[:, None]) * F + offs_f[None, :],
        mask=mask_t[:, None] & mask_f[None, :],
        other=0.0,
    ).to(tl.float32)
    dNum_m = tl.load(
        d_num_ptr + (bh * T_pad + t_vec[:, None]) * D + offs_d[None, :],
        mask=mask_t[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    if USE_DENOM:
        dDen_m = tl.load(d_den_ptr + bh * T_pad + t_vec, mask=mask_t, other=0.0)
    else:
        dDen_m = tl.zeros((L_PAD,), dtype=tl.float32)

    if USE_BF16:
        dNum_dot = dNum_m.to(tl.bfloat16)
    else:
        dNum_dot = dNum_m

    dq_acc = tl.zeros((L_PAD, F_PAD), dtype=tl.float32)

    if C > 0:
        if P == 2:
            cq0 = tl.load(cq_ptr + (bh * T_pad + t_vec) * 2 + 0, mask=mask_t, other=-1)
            cq1 = tl.load(cq_ptr + (bh * T_pad + t_vec) * 2 + 1, mask=mask_t, other=-1)
            gq0 = tl.load(gq_ptr + (bh * T_pad + t_vec) * 2 + 0, mask=mask_t, other=0.0)
            gq1 = tl.load(gq_ptr + (bh * T_pad + t_vec) * 2 + 1, mask=mask_t, other=0.0)
            d_gq0 = tl.zeros((L_PAD,), dtype=tl.float32)
            d_gq1 = tl.zeros((L_PAD,), dtype=tl.float32)

            for c in range(C):
                hit0 = cq0 == c
                hit1 = cq1 == c
                has_read = tl.sum(tl.where(hit0 | hit1, 1, 0))
                flag_idx = (bh * n_ckpt + (m - 1)) * K_TOT + c
                tl.store(has_read_ptr + flag_idx, tl.where(has_read > 0, 1, 0))

                if has_read > 0:
                    S_m = tl.load(
                        S_ckpt_ptr
                        + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F * D
                        + offs_f[:, None] * D
                        + offs_d[None, :],
                        mask=mask_fd,
                        other=0.0,
                    )
                    q_grad_base = tl.dot(
                        dNum_dot, tl.trans(S_m), allow_tf32=ALLOW_TF32
                    )
                    if USE_DENOM:
                        z_m = tl.load(
                            z_ckpt_ptr
                            + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F
                            + offs_f,
                            mask=mask_f,
                            other=0.0,
                        ).to(tl.float32)
                        q_grad_base += dDen_m[:, None] * z_m[None, :]

                    dot_r_vec = tl.sum(Q_m * q_grad_base, axis=1)
                    rate = tl.load(rates_ptr + h * K_TOT + c)
                    u_vec = tl.load(
                        u_rel_ptr + ((bh * nc + m) * L_c + offs_l) * C + c,
                        mask=mask_l,
                        other=0,
                    )
                    alpha_vec = tl.exp(-u_vec.to(tl.float32) * rate)
                    dg_c = alpha_vec * dot_r_vec
                    d_gq0 += tl.where(hit0, dg_c, 0.0)
                    d_gq1 += tl.where(hit1, dg_c, 0.0)

                    w_c = tl.where(hit0, gq0, 0.0) + tl.where(hit1, gq1, 0.0)
                    read_scale = w_c * alpha_vec
                    d_rate_mc = tl.sum(
                        w_c * dot_r_vec * (-u_vec.to(tl.float32) * alpha_vec)
                    )

                    dq_acc += q_grad_base * read_scale[:, None]
                    Q_scaled = Q_m * read_scale[:, None]
                    if USE_BF16:
                        dS_mc = tl.dot(
                            tl.trans(Q_scaled.to(tl.bfloat16)),
                            dNum_dot,
                            allow_tf32=ALLOW_TF32,
                        )
                    else:
                        dS_mc = tl.dot(
                            tl.trans(Q_scaled), dNum_dot, allow_tf32=ALLOW_TF32
                        )

                    buf_base = ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F * D
                    _store_buf(
                        dS_buf_ptr + buf_base + offs_f[:, None] * D + offs_d[None, :],
                        dS_mc,
                        mask_fd,
                        USE_BF16,
                    )
                    if USE_DENOM:
                        z_base = ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F
                        _store_buf(
                            dz_buf_ptr + z_base + offs_f,
                            tl.sum(Q_scaled * dDen_m[:, None], axis=0),
                            mask_f,
                            USE_BF16,
                        )
                    tl.store(d_rate_read_ptr + flag_idx, d_rate_mc)
                else:
                    tl.store(d_rate_read_ptr + flag_idx, 0.0)

            tl.store(d_gq_ptr + (bh * T_pad + t_vec) * 2 + 0, d_gq0, mask=mask_t)
            tl.store(d_gq_ptr + (bh * T_pad + t_vec) * 2 + 1, d_gq1, mask=mask_t)
        else:
            for c in range(C):
                has_read = 0
                for p in tl.static_range(P):
                    cq_p = tl.load(
                        cq_ptr + (bh * T_pad + t_vec) * P + p, mask=mask_t, other=-1
                    )
                    has_read += tl.sum(tl.where(cq_p == c, 1, 0))
                flag_idx = (bh * n_ckpt + (m - 1)) * K_TOT + c
                tl.store(has_read_ptr + flag_idx, tl.where(has_read > 0, 1, 0))

                if has_read > 0:
                    S_m = tl.load(
                        S_ckpt_ptr
                        + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F * D
                        + offs_f[:, None] * D
                        + offs_d[None, :],
                        mask=mask_fd,
                        other=0.0,
                    )
                    q_grad_base = tl.dot(
                        dNum_dot, tl.trans(S_m), allow_tf32=ALLOW_TF32
                    )
                    if USE_DENOM:
                        z_m = tl.load(
                            z_ckpt_ptr
                            + ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F
                            + offs_f,
                            mask=mask_f,
                            other=0.0,
                        ).to(tl.float32)
                        q_grad_base += dDen_m[:, None] * z_m[None, :]

                    dot_r_vec = tl.sum(Q_m * q_grad_base, axis=1)
                    rate = tl.load(rates_ptr + h * K_TOT + c)
                    u_vec = tl.load(
                        u_rel_ptr + ((bh * nc + m) * L_c + offs_l) * C + c,
                        mask=mask_l,
                        other=0,
                    )
                    alpha_vec = tl.exp(-u_vec.to(tl.float32) * rate)
                    read_scale = tl.zeros((L_PAD,), dtype=tl.float32)
                    d_rate_mc = 0.0
                    for p in tl.static_range(P):
                        cq_p = tl.load(
                            cq_ptr + (bh * T_pad + t_vec) * P + p, mask=mask_t, other=-1
                        )
                        hit_p = cq_p == c
                        gq_p = tl.load(
                            gq_ptr + (bh * T_pad + t_vec) * P + p, mask=hit_p, other=0.0
                        )
                        tl.store(
                            d_gq_ptr + (bh * T_pad + t_vec) * P + p,
                            alpha_vec * dot_r_vec,
                            mask=hit_p,
                        )
                        d_rate_mc += tl.sum(
                            tl.where(
                                hit_p,
                                gq_p * dot_r_vec * (-u_vec.to(tl.float32) * alpha_vec),
                                0.0,
                            )
                        )
                        read_scale += tl.where(hit_p, gq_p * alpha_vec, 0.0)

                    dq_acc += q_grad_base * read_scale[:, None]
                    Q_scaled = Q_m * read_scale[:, None]
                    if USE_BF16:
                        dS_mc = tl.dot(
                            tl.trans(Q_scaled.to(tl.bfloat16)),
                            dNum_dot,
                            allow_tf32=ALLOW_TF32,
                        )
                    else:
                        dS_mc = tl.dot(
                            tl.trans(Q_scaled), dNum_dot, allow_tf32=ALLOW_TF32
                        )

                    buf_base = ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F * D
                    _store_buf(
                        dS_buf_ptr + buf_base + offs_f[:, None] * D + offs_d[None, :],
                        dS_mc,
                        mask_fd,
                        USE_BF16,
                    )
                    if USE_DENOM:
                        z_base = ((bh * n_ckpt + (m - 1)) * K_TOT + c) * F
                        _store_buf(
                            dz_buf_ptr + z_base + offs_f,
                            tl.sum(Q_scaled * dDen_m[:, None], axis=0),
                            mask_f,
                            USE_BF16,
                        )
                    tl.store(d_rate_read_ptr + flag_idx, d_rate_mc)
                else:
                    tl.store(d_rate_read_ptr + flag_idx, 0.0)

    if M_LOC > 0:
        for m_br in tl.static_range(M_LOC):
            slot = C + m_br
            flag_idx = (bh * n_ckpt + (m - 1)) * K_TOT + slot
            tl.store(has_read_ptr + flag_idx, 1)

            S_m = tl.load(
                S_ckpt_ptr
                + ((bh * n_ckpt + (m - 1)) * K_TOT + slot) * F * D
                + offs_f[:, None] * D
                + offs_d[None, :],
                mask=mask_fd,
                other=0.0,
            )
            q_grad_base = tl.dot(dNum_dot, tl.trans(S_m), allow_tf32=ALLOW_TF32)
            if USE_DENOM:
                z_m = tl.load(
                    z_ckpt_ptr
                    + ((bh * n_ckpt + (m - 1)) * K_TOT + slot) * F
                    + offs_f,
                    mask=mask_f,
                    other=0.0,
                ).to(tl.float32)
                q_grad_base += dDen_m[:, None] * z_m[None, :]

            dot_r_vec = tl.sum(Q_m * q_grad_base, axis=1)
            rate = tl.load(rates_ptr + h * K_TOT + slot)
            w_m = tl.load(
                w_loc_ptr + (bh * T_pad + t_vec) * M_LOC + m_br,
                mask=mask_t,
                other=0.0,
            )
            alpha_vec = tl.exp(-(offs_l.to(tl.float32) + 1.0) * rate)
            tl.store(
                dw_loc_ptr + (bh * T_pad + t_vec) * M_LOC + m_br,
                alpha_vec * dot_r_vec,
                mask=mask_t,
            )
            d_rate_mc = tl.sum(
                tl.where(
                    mask_t,
                    w_m
                    * dot_r_vec
                    * (-(offs_l.to(tl.float32) + 1.0) * alpha_vec),
                    0.0,
                )
            )
            read_scale = tl.where(mask_t, w_m * alpha_vec, 0.0)
            dq_acc += q_grad_base * read_scale[:, None]
            Q_scaled = Q_m * read_scale[:, None]
            if USE_BF16:
                dS_mc = tl.dot(
                    tl.trans(Q_scaled.to(tl.bfloat16)),
                    dNum_dot,
                    allow_tf32=ALLOW_TF32,
                )
            else:
                dS_mc = tl.dot(tl.trans(Q_scaled), dNum_dot, allow_tf32=ALLOW_TF32)

            buf_base = ((bh * n_ckpt + (m - 1)) * K_TOT + slot) * F * D
            _store_buf(
                dS_buf_ptr + buf_base + offs_f[:, None] * D + offs_d[None, :],
                dS_mc,
                mask_fd,
                USE_BF16,
            )
            if USE_DENOM:
                z_base = ((bh * n_ckpt + (m - 1)) * K_TOT + slot) * F
                _store_buf(
                    dz_buf_ptr + z_base + offs_f,
                    tl.sum(Q_scaled * dDen_m[:, None], axis=0),
                    mask_f,
                    USE_BF16,
                )
            tl.store(d_rate_read_ptr + flag_idx, d_rate_mc)

    tl.store(
        dq_ptr + (bh * T_pad + t_vec[:, None]) * F + offs_f[None, :],
        dq_acc,
        mask=mask_l[:, None] & mask_f[None, :],
    )


@triton.jit
def _inter_scan_bwd_kernel(
    u_rel_ptr,
    rates_ptr,
    S_ckpt_ptr,
    z_ckpt_ptr,
    dS_buf_ptr,
    dz_buf_ptr,
    d_rate_read_ptr,
    has_read_ptr,
    d_rates_bh_ptr,
    T_valid,
    nc,
    n_ckpt,
    H,
    L_c,
    F,
    D,
    C: tl.constexpr,
    K_TOT: tl.constexpr,
    F_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    USE_BF16: tl.constexpr,
    USE_DENOM: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    k_idx = tl.program_id(1).to(tl.int64)
    h = bh % H

    rate = tl.load(rates_ptr + h * K_TOT + k_idx)
    offs_f = tl.arange(0, F_PAD)
    offs_d = tl.arange(0, D_PAD)
    mask_f = offs_f < F
    mask_d = offs_d < D
    mask_fd = mask_f[:, None] & mask_d[None, :]

    dS_c = tl.zeros((F_PAD, D_PAD), dtype=tl.float32)
    dz_c = tl.zeros((F_PAD,), dtype=tl.float32)
    d_rate = 0.0

    for m_rev in range(n_ckpt):
        m = n_ckpt - 1 - m_rev
        idx_mc = (bh * n_ckpt + m) * K_TOT + k_idx
        flag = tl.load(has_read_ptr + idx_mc)
        if flag > 0:
            dS_c += tl.load(
                dS_buf_ptr
                + idx_mc * F * D
                + offs_f[:, None] * D
                + offs_d[None, :],
                mask=mask_fd,
                other=0.0,
            ).to(tl.float32)
            if USE_DENOM:
                dz_c += tl.load(
                    dz_buf_ptr + idx_mc * F + offs_f, mask=mask_f, other=0.0
                ).to(tl.float32)
            d_rate += tl.load(d_rate_read_ptr + idx_mc)

        if C == 0:
            dU = tl.minimum(L_c, tl.maximum(0, T_valid - m * L_c))
        else:
            if k_idx < C:
                dU = tl.load(
                    u_rel_ptr + ((bh * nc + m) * L_c + (L_c - 1)) * C + k_idx
                )
            else:
                dU = tl.minimum(L_c, tl.maximum(0, T_valid - m * L_c))

        if dU > 0:
            carry = tl.exp(-dU.to(tl.float32) * rate)
            if m > 0:
                S_prev = tl.load(
                    S_ckpt_ptr
                    + ((bh * n_ckpt + (m - 1)) * K_TOT + k_idx) * F * D
                    + offs_f[:, None] * D
                    + offs_d[None, :],
                    mask=mask_fd,
                    other=0.0,
                ).to(tl.float32)
                d_carry = tl.sum(dS_c * S_prev)
                if USE_DENOM:
                    z_prev = tl.load(
                        z_ckpt_ptr
                        + ((bh * n_ckpt + (m - 1)) * K_TOT + k_idx) * F
                        + offs_f,
                        mask=mask_f,
                        other=0.0,
                    ).to(tl.float32)
                    d_carry += tl.sum(dz_c * z_prev)
                d_rate += d_carry * (-dU.to(tl.float32) * carry)

            _store_buf(
                dS_buf_ptr + idx_mc * F * D + offs_f[:, None] * D + offs_d[None, :],
                dS_c,
                mask_fd,
                USE_BF16,
            )
            if USE_DENOM:
                _store_buf(dz_buf_ptr + idx_mc * F + offs_f, dz_c, mask_f, USE_BF16)
                dz_c = dz_c * carry

            dS_c = dS_c * carry

    tl.store(d_rates_bh_ptr + bh * K_TOT + k_idx, d_rate)


@triton.jit
def _inter_kv_bwd_kernel(
    k_ptr,
    v_ptr,
    ck_ptr,
    u_rel_ptr,
    rates_ptr,
    dS_buf_ptr,
    dz_buf_ptr,
    dk_ptr,
    dv_ptr,
    d_rate_write_ptr,
    T_pad,
    T_valid,
    nc,
    n_ckpt,
    H,
    L_c,
    F,
    D,
    C: tl.constexpr,
    M_LOC: tl.constexpr,
    L_PAD: tl.constexpr,
    F_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    USE_BF16: tl.constexpr,
    USE_DENOM: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    h = bh % H
    K_TOT: tl.constexpr = C + M_LOC

    offs_l = tl.arange(0, L_PAD)
    offs_f = tl.arange(0, F_PAD)
    offs_d = tl.arange(0, D_PAD)
    mask_l = offs_l < L_c
    mask_f = offs_f < F
    mask_d = offs_d < D
    mask_fd = mask_f[:, None] & mask_d[None, :]

    t_vec = m * L_c + offs_l
    mask_t = mask_l & (t_vec < T_valid)
    L_valid = tl.minimum(L_c, tl.maximum(0, T_valid - m * L_c))

    K_m = tl.load(
        k_ptr + (bh * T_pad + t_vec[:, None]) * F + offs_f[None, :],
        mask=mask_t[:, None] & mask_f[None, :],
        other=0.0,
    ).to(tl.float32)
    V_m = tl.load(
        v_ptr + (bh * T_pad + t_vec[:, None]) * D + offs_d[None, :],
        mask=mask_t[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    if USE_BF16:
        K_dot = K_m.to(tl.bfloat16)
        V_dot = V_m.to(tl.bfloat16)
    else:
        K_dot = K_m
        V_dot = V_m

    dk_acc = tl.zeros((L_PAD, F_PAD), dtype=tl.float32)
    dv_acc = tl.zeros((L_PAD, D_PAD), dtype=tl.float32)

    if C > 0:
        ck_vec = tl.load(ck_ptr + bh * T_pad + t_vec, mask=mask_t, other=-1)
        for c in range(C):
            idx_mc = (bh * n_ckpt + m) * K_TOT + c
            dU = tl.load(
                u_rel_ptr + ((bh * nc + m) * L_c + (L_c - 1)) * C + c
            )
            if dU > 0:
                dS_dot = tl.load(
                    dS_buf_ptr
                    + idx_mc * F * D
                    + offs_f[:, None] * D
                    + offs_d[None, :],
                    mask=mask_fd,
                    other=0.0,
                )
                rate = tl.load(rates_ptr + h * K_TOT + c)
                u_vec = tl.load(
                    u_rel_ptr + ((bh * nc + m) * L_c + offs_l) * C + c,
                    mask=mask_l,
                    other=0,
                )
                hit_k = ck_vec == c
                ej = (dU - u_vec).to(tl.float32)
                beta_vec = tl.where(hit_k, tl.exp(-ej * rate), 0.0)

                dS_K = tl.dot(V_dot, tl.trans(dS_dot), allow_tf32=ALLOW_TF32)
                dV_c = tl.dot(K_dot, dS_dot, allow_tf32=ALLOW_TF32)
                if USE_DENOM:
                    dz_c = tl.load(
                        dz_buf_ptr + idx_mc * F + offs_f, mask=mask_f, other=0.0
                    ).to(tl.float32)
                    dS_K += dz_c[None, :]

                dk_acc += tl.where(hit_k[:, None], beta_vec[:, None] * dS_K, 0.0)
                dv_acc += tl.where(hit_k[:, None], beta_vec[:, None] * dV_c, 0.0)
                d_beta_vec = tl.sum(dS_K * K_m, axis=1)
                tl.store(
                    d_rate_write_ptr + idx_mc,
                    tl.sum(tl.where(hit_k, d_beta_vec * (-ej * beta_vec), 0.0)),
                )
            else:
                tl.store(d_rate_write_ptr + idx_mc, 0.0)

    if M_LOC > 0:
        ej_loc = (L_valid - 1 - offs_l).to(tl.float32)
        for m_br in tl.static_range(M_LOC):
            slot = C + m_br
            idx_mc = (bh * n_ckpt + m) * K_TOT + slot
            if L_valid > 0:
                dS_dot = tl.load(
                    dS_buf_ptr
                    + idx_mc * F * D
                    + offs_f[:, None] * D
                    + offs_d[None, :],
                    mask=mask_fd,
                    other=0.0,
                )
                rate = tl.load(rates_ptr + h * K_TOT + slot)
                beta_vec = tl.where(
                    mask_t, tl.exp(-tl.maximum(ej_loc, 0.0) * rate), 0.0
                )

                dS_K = tl.dot(V_dot, tl.trans(dS_dot), allow_tf32=ALLOW_TF32)
                dV_c = tl.dot(K_dot, dS_dot, allow_tf32=ALLOW_TF32)
                if USE_DENOM:
                    dz_c = tl.load(
                        dz_buf_ptr + idx_mc * F + offs_f, mask=mask_f, other=0.0
                    ).to(tl.float32)
                    dS_K += dz_c[None, :]

                dk_acc += beta_vec[:, None] * dS_K
                dv_acc += beta_vec[:, None] * dV_c
                d_beta_vec = tl.sum(dS_K * K_m, axis=1)
                tl.store(
                    d_rate_write_ptr + idx_mc,
                    tl.sum(tl.where(mask_t, d_beta_vec * (-ej_loc * beta_vec), 0.0)),
                )
            else:
                tl.store(d_rate_write_ptr + idx_mc, 0.0)

    tl.store(
        dk_ptr + (bh * T_pad + t_vec[:, None]) * F + offs_f[None, :],
        dk_acc,
        mask=mask_l[:, None] & mask_f[None, :],
    )
    tl.store(
        dv_ptr + (bh * T_pad + t_vec[:, None]) * D + offs_d[None, :],
        dv_acc,
        mask=mask_l[:, None] & mask_d[None, :],
    )


@torch.library.custom_op("cluster_attn::unified_inter_fwd", mutates_args=())
def _unified_inter_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ck: torch.Tensor,
    cq: torch.Tensor,
    gq: torch.Tensor,
    u_rel: torch.Tensor,
    w_loc: torch.Tensor,
    rates: torch.Tensor,
    T_valid: int,
    L_c: int,
    H: int,
    C: int,
    P: int,
    M_loc: int,
    save_final: bool,
    use_bf16: bool,
    use_denom: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    BH, T_pad, F_dim = q.shape
    D_dim = v.shape[-1]
    nc = T_pad // L_c
    n_ckpt = max(0, nc - 1)
    n_write = nc if save_final else n_ckpt
    K_tot = C + M_loc
    ckpt_dtype = torch.bfloat16 if use_bf16 else torch.float32

    if n_write == 0 or K_tot == 0:
        return (
            torch.zeros((BH, T_pad, D_dim), device=q.device, dtype=torch.float32),
            torch.zeros((BH, T_pad), device=q.device, dtype=torch.float32)
            if use_denom
            else q.new_empty(0, dtype=torch.float32),
            q.new_empty((BH, K_tot, F_dim, D_dim), dtype=ckpt_dtype)
            if save_final
            else q.new_empty(0, dtype=ckpt_dtype),
            q.new_empty((BH, K_tot, F_dim), dtype=ckpt_dtype)
            if (save_final and use_denom)
            else q.new_empty(0, dtype=ckpt_dtype),
            q.new_empty((BH, 0, K_tot, F_dim, D_dim), dtype=ckpt_dtype),
            q.new_empty(0, dtype=ckpt_dtype),
        )

    num_inter = torch.empty(
        (BH, T_pad, D_dim), device=q.device, dtype=torch.float32
    )
    num_inter[:, :L_c].zero_()
    if use_denom:
        den_inter = torch.empty((BH, T_pad), device=q.device, dtype=torch.float32)
        den_inter[:, :L_c].zero_()
        dz_buf = torch.empty(
            (BH, n_write, K_tot, F_dim), device=q.device, dtype=ckpt_dtype
        )
        z_ckpt = torch.empty(
            (BH, n_ckpt, K_tot, F_dim), device=q.device, dtype=ckpt_dtype
        )
    else:
        den_inter = q.new_empty(0, dtype=torch.float32)
        dz_buf = q.new_empty(0, dtype=ckpt_dtype)
        z_ckpt = q.new_empty(0, dtype=ckpt_dtype)

    dS_buf = torch.empty(
        (BH, n_write, K_tot, F_dim, D_dim), device=q.device, dtype=ckpt_dtype
    )
    S_ckpt = torch.empty(
        (BH, n_ckpt, K_tot, F_dim, D_dim), device=q.device, dtype=ckpt_dtype
    )
    S_final = (
        torch.empty((BH, K_tot, F_dim, D_dim), device=q.device, dtype=ckpt_dtype)
        if save_final
        else q.new_empty(0, dtype=ckpt_dtype)
    )
    z_final = (
        torch.empty((BH, K_tot, F_dim), device=q.device, dtype=ckpt_dtype)
        if (save_final and use_denom)
        else q.new_empty(0, dtype=ckpt_dtype)
    )

    L_PAD = max(16, triton.next_power_of_2(L_c))
    F_PAD = max(16, triton.next_power_of_2(F_dim))
    D_PAD = max(16, triton.next_power_of_2(D_dim))
    warps_kv = 8 if (F_PAD > 64 or D_PAD > 32) else 4
    allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)

    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    ck_c, cq_c, gq_c = ck.contiguous(), cq.contiguous(), gq.contiguous()
    u_rel_c, w_loc_c, rates_c = u_rel.contiguous(), w_loc.contiguous(), rates.contiguous()

    _inter_kv_fwd_kernel[(BH, n_write)](
        k_c, v_c, ck_c, u_rel_c, rates_c, dS_buf, dz_buf,
        T_pad, T_valid, nc, n_write, H, L_c, F_dim, D_dim,
        C=C, M_LOC=M_loc, L_PAD=L_PAD, F_PAD=F_PAD, D_PAD=D_PAD,
        USE_BF16=use_bf16, USE_DENOM=use_denom, ALLOW_TF32=allow_tf32,
        num_warps=warps_kv,
    )

    _inter_scan_fwd_kernel[(BH, K_tot)](
        u_rel_c, rates_c, dS_buf, dz_buf, S_ckpt, z_ckpt, S_final, z_final,
        T_valid, nc, n_write, n_ckpt, H, L_c, F_dim, D_dim,
        C=C, K_TOT=K_tot, F_PAD=F_PAD, D_PAD=D_PAD,
        SAVE_FINAL=save_final, USE_BF16=use_bf16, USE_DENOM=use_denom,
        num_warps=4,
    )

    if nc > 1:
        _inter_read_fwd_kernel[(BH, nc - 1)](
            q_c, cq_c, gq_c, u_rel_c, w_loc_c, rates_c, S_ckpt, z_ckpt,
            num_inter, den_inter,
            T_pad, T_valid, nc, n_ckpt, H, L_c, F_dim, D_dim,
            C=C, P=P, M_LOC=M_loc, L_PAD=L_PAD, F_PAD=F_PAD, D_PAD=D_PAD,
            USE_BF16=use_bf16, USE_DENOM=use_denom, ALLOW_TF32=allow_tf32,
            num_warps=warps_kv,
        )

    return num_inter, den_inter, S_final, z_final, S_ckpt, z_ckpt


@_unified_inter_fwd_op.register_fake
def _(
    q, k, v, ck, cq, gq, u_rel, w_loc, rates,
    T_valid, L_c, H, C, P, M_loc, save_final, use_bf16, use_denom,
):
    BH, T_pad, F_dim = q.shape
    D_dim = v.shape[-1]
    nc = T_pad // L_c
    n_ckpt = max(0, nc - 1)
    K_tot = C + M_loc
    ckpt_dtype = torch.bfloat16 if use_bf16 else torch.float32
    return (
        q.new_empty((BH, T_pad, D_dim), dtype=torch.float32),
        q.new_empty((BH, T_pad), dtype=torch.float32)
        if use_denom
        else q.new_empty(0, dtype=torch.float32),
        q.new_empty((BH, K_tot, F_dim, D_dim), dtype=ckpt_dtype)
        if save_final
        else q.new_empty(0, dtype=ckpt_dtype),
        q.new_empty((BH, K_tot, F_dim), dtype=ckpt_dtype)
        if (save_final and use_denom)
        else q.new_empty(0, dtype=ckpt_dtype),
        q.new_empty((BH, n_ckpt, K_tot, F_dim, D_dim), dtype=ckpt_dtype),
        q.new_empty((BH, n_ckpt, K_tot, F_dim), dtype=ckpt_dtype)
        if use_denom
        else q.new_empty(0, dtype=ckpt_dtype),
    )


@torch.library.custom_op("cluster_attn::unified_inter_bwd", mutates_args=())
def _unified_inter_bwd_op(
    d_num: torch.Tensor,
    d_den: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ck: torch.Tensor,
    cq: torch.Tensor,
    gq: torch.Tensor,
    u_rel: torch.Tensor,
    w_loc: torch.Tensor,
    rates: torch.Tensor,
    S_ckpt: torch.Tensor,
    z_ckpt: torch.Tensor,
    T_valid: int,
    L_c: int,
    H: int,
    C: int,
    P: int,
    M_loc: int,
    use_bf16: bool,
    use_denom: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    BH, T_pad, F_dim = q.shape
    D_dim = v.shape[-1]
    nc = T_pad // L_c
    B = BH // H
    n_ckpt = max(0, nc - 1)
    K_tot = C + M_loc

    if n_ckpt == 0 or K_tot == 0:
        return (
            torch.zeros_like(q),
            torch.zeros_like(k),
            torch.zeros_like(v),
            torch.zeros_like(gq),
            torch.zeros_like(w_loc),
            torch.zeros_like(rates),
        )

    ckpt_dtype = torch.bfloat16 if use_bf16 else torch.float32
    dq = torch.empty_like(q, dtype=torch.float32)
    dq[:, :L_c].zero_()
    dk = torch.empty_like(k, dtype=torch.float32)
    dk[:, (nc - 1) * L_c :].zero_()
    dv = torch.empty_like(v, dtype=torch.float32)
    dv[:, (nc - 1) * L_c :].zero_()
    d_gq = torch.zeros_like(gq, dtype=torch.float32)
    dw_loc = torch.zeros_like(w_loc, dtype=torch.float32)

    dS_buf = torch.empty(
        (BH, n_ckpt, K_tot, F_dim, D_dim), device=q.device, dtype=ckpt_dtype
    )
    dz_buf = (
        torch.empty((BH, n_ckpt, K_tot, F_dim), device=q.device, dtype=ckpt_dtype)
        if use_denom
        else q.new_empty(0, dtype=ckpt_dtype)
    )
    d_rate_read = torch.empty(
        (BH, n_ckpt, K_tot), device=q.device, dtype=torch.float32
    )
    d_rate_write = torch.empty(
        (BH, n_ckpt, K_tot), device=q.device, dtype=torch.float32
    )
    has_read = torch.empty((BH, n_ckpt, K_tot), device=q.device, dtype=torch.int32)
    d_rates_bh = torch.empty((BH, K_tot), device=q.device, dtype=torch.float32)

    L_PAD = max(16, triton.next_power_of_2(L_c))
    F_PAD = max(16, triton.next_power_of_2(F_dim))
    D_PAD = max(16, triton.next_power_of_2(D_dim))
    allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)

    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    ck_c, cq_c, gq_c = ck.contiguous(), cq.contiguous(), gq.contiguous()
    u_rel_c, w_loc_c, rates_c = u_rel.contiguous(), w_loc.contiguous(), rates.contiguous()
    d_num_c = d_num.contiguous()
    d_den_c = d_den.contiguous() if use_denom else d_den

    _inter_read_bwd_kernel[(BH, n_ckpt)](
        q_c, cq_c, gq_c, u_rel_c, w_loc_c, rates_c, S_ckpt, z_ckpt,
        d_num_c, d_den_c, dq, d_gq, dw_loc, dS_buf, dz_buf,
        d_rate_read, has_read,
        T_pad, T_valid, nc, n_ckpt, H, L_c, F_dim, D_dim,
        C=C, P=P, M_LOC=M_loc, L_PAD=L_PAD, F_PAD=F_PAD, D_PAD=D_PAD,
        USE_BF16=use_bf16, USE_DENOM=use_denom, ALLOW_TF32=allow_tf32,
        num_warps=8,
    )

    _inter_scan_bwd_kernel[(BH, K_tot)](
        u_rel_c, rates_c, S_ckpt, z_ckpt, dS_buf, dz_buf,
        d_rate_read, has_read, d_rates_bh,
        T_valid, nc, n_ckpt, H, L_c, F_dim, D_dim,
        C=C, K_TOT=K_tot, F_PAD=F_PAD, D_PAD=D_PAD,
        USE_BF16=use_bf16, USE_DENOM=use_denom,
        num_warps=4,
    )

    _inter_kv_bwd_kernel[(BH, n_ckpt)](
        k_c, v_c, ck_c, u_rel_c, rates_c, dS_buf, dz_buf,
        dk, dv, d_rate_write,
        T_pad, T_valid, nc, n_ckpt, H, L_c, F_dim, D_dim,
        C=C, M_LOC=M_loc, L_PAD=L_PAD, F_PAD=F_PAD, D_PAD=D_PAD,
        USE_BF16=use_bf16, USE_DENOM=use_denom, ALLOW_TF32=allow_tf32,
        num_warps=8,
    )

    d_rates = (
        (d_rates_bh + d_rate_write.sum(dim=1))
        .view(B, H, K_tot)
        .sum(dim=0)
        .to(rates.dtype)
    )
    return (
        dq.to(q.dtype),
        dk.to(k.dtype),
        dv.to(v.dtype),
        d_gq.to(gq.dtype),
        dw_loc.to(w_loc.dtype),
        d_rates,
    )


@_unified_inter_bwd_op.register_fake
def _(
    d_num, d_den, q, k, v, ck, cq, gq, u_rel, w_loc, rates,
    S_ckpt, z_ckpt, T_valid, L_c, H, C, P, M_loc, use_bf16, use_denom,
):
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(gq),
        torch.empty_like(w_loc),
        torch.empty_like(rates),
    )


def _unified_inter_setup(ctx, inputs, output):
    (
        q, k, v, ck, cq, gq, u_rel, w_loc, rates,
        T_valid, L_c, H, C, P, M_loc, save_final, use_bf16, use_denom,
    ) = inputs
    _, _, _, _, S_ckpt, z_ckpt = output
    ctx.save_for_backward(q, k, v, ck, cq, gq, u_rel, w_loc, rates, S_ckpt, z_ckpt)
    ctx.meta = (T_valid, L_c, H, C, P, M_loc, use_bf16, use_denom)


def _unified_inter_backward(ctx, d_num, d_den, _ds, _dz, _ds_ckpt, _dz_ckpt):
    q, k, v, ck, cq, gq, u_rel, w_loc, rates, S_ckpt, z_ckpt = ctx.saved_tensors
    T_valid, L_c, H, C, P, M_loc, use_bf16, use_denom = ctx.meta
    dq, dk, dv, d_gq, dw_loc, d_rates = _unified_inter_bwd_op(
        d_num, d_den, q, k, v, ck, cq, gq, u_rel, w_loc, rates,
        S_ckpt, z_ckpt, T_valid, L_c, H, C, P, M_loc, use_bf16, use_denom,
    )
    return (
        dq, dk, dv, None, None, d_gq, None, dw_loc, d_rates,
        None, None, None, None, None, None, None, None, None,
    )


_unified_inter_fwd_op.register_autograd(
    _unified_inter_backward, setup_context=_unified_inter_setup
)


class ClusteredInterFn:
    @staticmethod
    def apply(
        q, k, v, ck, cq, gq, u_rel, rates, T_valid, H, P,
        save_final=True, use_bf16=False, use_denom=True,
    ):
        _, _, L_c, C = u_rel.shape
        w_loc = q.new_empty((q.shape[0], q.shape[1], 0), dtype=torch.float32)
        num, den, S_fin, z_fin, _, _ = _unified_inter_fwd_op(
            q, k, v, ck, cq, gq, u_rel, w_loc, rates,
            T_valid, L_c, H, C, P, 0, save_final, use_bf16, use_denom,
        )
        return num, den, S_fin, z_fin


class LocalInterFn:
    @staticmethod
    def apply(
        q, k, v, w_loc, loc_rates, T_valid, L_c, H, M_loc,
        save_final=True, use_bf16=False, use_denom=True,
    ):
        empty_i = q.new_empty(0, dtype=torch.int32)
        empty_f = q.new_empty(0, dtype=torch.float32)
        num, den, S_fin, z_fin, _, _ = _unified_inter_fwd_op(
            q, k, v, empty_i, empty_i, empty_f, empty_i, w_loc, loc_rates,
            T_valid, L_c, H, 0, 1, M_loc, save_final, use_bf16, use_denom,
        )
        return num, den, S_fin, z_fin


@triton.jit
def _fused_intra_fwd_kernel(
    W_base_ptr,
    ck_ptr,
    cq_ptr,
    gq_ptr,
    u_rel_ptr,
    w_loc_ptr,
    w_cls_ptr,
    cls_rates_ptr,
    loc_rates_ptr,
    W_out_ptr,
    s_wb_n,
    s_wb_i,
    s_wb_j,
    nc,
    H,
    L_c,
    C,
    P: tl.constexpr,
    M_LOC: tl.constexpr,
    BLOCK_L: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = (pid // nc) % H
    offs = tl.arange(0, BLOCK_L)
    mask_l = offs < L_c

    ck_j = tl.load(ck_ptr + pid * L_c + offs, mask=mask_l, other=-1)
    safe_ck = tl.where(ck_j >= 0, ck_j, 0)
    rate_j = tl.load(cls_rates_ptr + h * C + safe_ck, mask=mask_l, other=0.0)
    u_j = tl.load(
        u_rel_ptr + pid * L_c * C + offs * C + safe_ck, mask=mask_l, other=0
    )

    causal = (
        (offs[:, None] >= offs[None, :])
        & mask_l[:, None]
        & (mask_l & (ck_j >= 0))[None, :]
    )
    u_ij = tl.load(
        u_rel_ptr + pid * L_c * C + offs[:, None] * C + safe_ck[None, :],
        mask=causal,
        other=0,
    )
    du = (u_ij - u_j[None, :]).to(tl.float32)

    match = tl.zeros((BLOCK_L, BLOCK_L), dtype=tl.float32)
    for p in tl.static_range(P):
        cq_i_p = tl.load(
            cq_ptr + pid * L_c * P + offs * P + p, mask=mask_l, other=-1
        )
        gq_i_p = tl.load(
            gq_ptr + pid * L_c * P + offs * P + p, mask=mask_l, other=0.0
        )
        match += tl.where(
            (cq_i_p[:, None] == ck_j[None, :]) & (ck_j[None, :] >= 0),
            gq_i_p[:, None],
            0.0,
        )

    w_cls_i = tl.load(w_cls_ptr + pid * L_c + offs, mask=mask_l, other=0.0)
    mod_tot = w_cls_i[:, None] * tl.exp(-du * rate_j[None, :]) * match

    if M_LOC > 0:
        dt_pos = tl.where(
            causal, (offs[:, None] - offs[None, :]).to(tl.float32), 0.0
        )
        for m in tl.static_range(M_LOC):
            w_m = tl.load(
                w_loc_ptr + pid * L_c * M_LOC + offs * M_LOC + m,
                mask=mask_l,
                other=0.0,
            )
            r_m = tl.load(loc_rates_ptr + h * M_LOC + m)
            mod_tot += w_m[:, None] * tl.exp(-r_m * dt_pos)

    mod_tot = tl.where(causal, mod_tot, 0.0)
    wb_offs = pid * s_wb_n + offs[:, None] * s_wb_i + offs[None, :] * s_wb_j
    W_base = tl.load(W_base_ptr + wb_offs, mask=causal, other=0.0).to(tl.float32)
    _store_buf(
        W_out_ptr + wb_offs,
        W_base * mod_tot,
        mask_l[:, None] & mask_l[None, :],
        OUT_BF16,
    )


@triton.jit
def _fused_intra_bwd_kernel(
    dW_out_ptr,
    W_base_ptr,
    ck_ptr,
    cq_ptr,
    gq_ptr,
    u_rel_ptr,
    w_loc_ptr,
    w_cls_ptr,
    cls_rates_ptr,
    loc_rates_ptr,
    dW_base_ptr,
    d_gq_ptr,
    d_w_loc_ptr,
    d_w_cls_ptr,
    d_cls_rates_chunk_ptr,
    d_loc_rates_chunk_ptr,
    s_wb_n,
    s_wb_i,
    s_wb_j,
    nc,
    H,
    L_c,
    C,
    P: tl.constexpr,
    M_LOC: tl.constexpr,
    BLOCK_L: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = (pid // nc) % H
    offs = tl.arange(0, BLOCK_L)
    mask_l = offs < L_c

    ck_j = tl.load(ck_ptr + pid * L_c + offs, mask=mask_l, other=-1)
    safe_ck = tl.where(ck_j >= 0, ck_j, 0)
    rate_j = tl.load(cls_rates_ptr + h * C + safe_ck, mask=mask_l, other=0.0)
    u_j = tl.load(
        u_rel_ptr + pid * L_c * C + offs * C + safe_ck, mask=mask_l, other=0
    )

    valid_j = mask_l & (ck_j >= 0)
    causal = (offs[:, None] >= offs[None, :]) & mask_l[:, None] & valid_j[None, :]
    u_ij = tl.load(
        u_rel_ptr + pid * L_c * C + offs[:, None] * C + safe_ck[None, :],
        mask=causal,
        other=0,
    )
    du = (u_ij - u_j[None, :]).to(tl.float32)

    match = tl.zeros((BLOCK_L, BLOCK_L), dtype=tl.float32)
    for p in tl.static_range(P):
        cq_i_p = tl.load(
            cq_ptr + pid * L_c * P + offs * P + p, mask=mask_l, other=-1
        )
        gq_i_p = tl.load(
            gq_ptr + pid * L_c * P + offs * P + p, mask=mask_l, other=0.0
        )
        match += tl.where(
            (cq_i_p[:, None] == ck_j[None, :]) & (ck_j[None, :] >= 0),
            gq_i_p[:, None],
            0.0,
        )

    decay_cls = tl.exp(-du * rate_j[None, :])
    w_cls_i = tl.load(w_cls_ptr + pid * L_c + offs, mask=mask_l, other=0.0)
    mod_cls = decay_cls * match
    mod_tot = w_cls_i[:, None] * mod_cls

    dt_pos = tl.where(
        causal, (offs[:, None] - offs[None, :]).to(tl.float32), 0.0
    )
    if M_LOC > 0:
        for m in tl.static_range(M_LOC):
            w_m = tl.load(
                w_loc_ptr + pid * L_c * M_LOC + offs * M_LOC + m,
                mask=mask_l,
                other=0.0,
            )
            r_m = tl.load(loc_rates_ptr + h * M_LOC + m)
            mod_tot += w_m[:, None] * tl.exp(-r_m * dt_pos)

    wb_offs = pid * s_wb_n + offs[:, None] * s_wb_i + offs[None, :] * s_wb_j
    dW_out = tl.load(dW_out_ptr + wb_offs, mask=causal, other=0.0).to(tl.float32)
    W_base = tl.load(W_base_ptr + wb_offs, mask=causal, other=0.0).to(tl.float32)
    _store_buf(
        dW_base_ptr + wb_offs,
        tl.where(causal, dW_out * mod_tot, 0.0),
        mask_l[:, None] & mask_l[None, :],
        OUT_BF16,
    )

    d_mod_tot = tl.where(causal, dW_out * W_base, 0.0)
    tl.store(
        d_w_cls_ptr + pid * L_c + offs,
        tl.sum(d_mod_tot * mod_cls, axis=1),
        mask=mask_l,
    )

    d_common_cls = d_mod_tot * w_cls_i[:, None] * decay_cls
    for p in tl.static_range(P):
        cq_i_p = tl.load(
            cq_ptr + pid * L_c * P + offs * P + p, mask=mask_l, other=-1
        )
        is_hit = causal & (cq_i_p[:, None] == ck_j[None, :]) & (ck_j[None, :] >= 0)
        tl.store(
            d_gq_ptr + pid * L_c * P + offs * P + p,
            tl.sum(tl.where(is_hit, d_common_cls, 0.0), axis=1),
            mask=mask_l,
        )

    d_cls_rate_j = tl.sum(d_common_cls * match * (-du), axis=0)
    for c_id in range(C):
        tl.store(
            d_cls_rates_chunk_ptr + pid * C + c_id,
            tl.sum(tl.where(valid_j & (ck_j == c_id), d_cls_rate_j, 0.0), axis=0),
        )

    if M_LOC > 0:
        for m in tl.static_range(M_LOC):
            w_m = tl.load(
                w_loc_ptr + pid * L_c * M_LOC + offs * M_LOC + m,
                mask=mask_l,
                other=0.0,
            )
            r_m = tl.load(loc_rates_ptr + h * M_LOC + m)
            dec_m = tl.exp(-r_m * dt_pos)
            tl.store(
                d_w_loc_ptr + pid * L_c * M_LOC + offs * M_LOC + m,
                tl.sum(tl.where(causal, d_mod_tot * dec_m, 0.0), axis=1),
                mask=mask_l,
            )
            tl.store(
                d_loc_rates_chunk_ptr + pid * M_LOC + m,
                tl.sum(
                    tl.where(
                        causal, d_mod_tot * w_m[:, None] * dec_m * (-dt_pos), 0.0
                    )
                ),
            )


@torch.library.custom_op("cluster_attn::fused_intra_fwd", mutates_args=())
def _fused_intra_fwd_op(
    W_base: torch.Tensor,
    ck: torch.Tensor,
    cq: torch.Tensor,
    gq: torch.Tensor,
    u_rel: torch.Tensor,
    w_loc: torch.Tensor,
    w_cls: torch.Tensor,
    cls_rates: torch.Tensor,
    loc_rates: torch.Tensor,
    nc: int,
    H: int,
    C: int,
    P: int,
    M_loc: int,
) -> torch.Tensor:
    N_CH, L_c, _ = W_base.shape
    W_base_c = W_base.contiguous()
    W_out = torch.empty_like(W_base_c)
    _fused_intra_fwd_kernel[(N_CH,)](
        W_base_c, ck.contiguous(), cq.contiguous(), gq.contiguous(),
        u_rel.contiguous(), w_loc.contiguous(), w_cls.contiguous(),
        cls_rates.contiguous(), loc_rates.contiguous(), W_out,
        W_base_c.stride(0), W_base_c.stride(1), W_base_c.stride(2),
        nc, H, L_c, C, P=P, M_LOC=M_loc,
        BLOCK_L=triton.next_power_of_2(L_c),
        OUT_BF16=(W_base.dtype == torch.bfloat16),
        num_warps=4,
    )
    return W_out


@_fused_intra_fwd_op.register_fake
def _(W_base, *args):
    return torch.empty_like(W_base)


@torch.library.custom_op("cluster_attn::fused_intra_bwd", mutates_args=())
def _fused_intra_bwd_op(
    dW_out: torch.Tensor,
    W_base: torch.Tensor,
    ck: torch.Tensor,
    cq: torch.Tensor,
    gq: torch.Tensor,
    u_rel: torch.Tensor,
    w_loc: torch.Tensor,
    w_cls: torch.Tensor,
    cls_rates: torch.Tensor,
    loc_rates: torch.Tensor,
    nc: int,
    H: int,
    C: int,
    P: int,
    M_loc: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    N_CH, L_c, _ = W_base.shape
    B = N_CH // (H * nc)
    W_base_c = W_base.contiguous()
    dW_base = torch.empty_like(W_base_c)
    d_gq = torch.zeros_like(gq)
    d_w_loc = torch.zeros_like(w_loc)
    d_w_cls = torch.zeros_like(w_cls)
    d_cls_chunk = torch.empty(
        (N_CH, C), device=W_base_c.device, dtype=torch.float32
    )
    d_loc_chunk = torch.empty(
        (N_CH, max(1, M_loc)), device=W_base_c.device, dtype=torch.float32
    )

    _fused_intra_bwd_kernel[(N_CH,)](
        dW_out.contiguous(), W_base_c, ck.contiguous(), cq.contiguous(),
        gq.contiguous(), u_rel.contiguous(), w_loc.contiguous(),
        w_cls.contiguous(), cls_rates.contiguous(), loc_rates.contiguous(),
        dW_base, d_gq, d_w_loc, d_w_cls, d_cls_chunk, d_loc_chunk,
        W_base_c.stride(0), W_base_c.stride(1), W_base_c.stride(2),
        nc, H, L_c, C, P=P, M_LOC=M_loc,
        BLOCK_L=triton.next_power_of_2(L_c),
        OUT_BF16=(W_base.dtype == torch.bfloat16),
        num_warps=4,
    )
    d_loc_r = (
        d_loc_chunk[:, :M_loc].view(B, H, nc, M_loc).sum(dim=(0, 2))
        if M_loc > 0
        else torch.empty_like(loc_rates)
    )
    return (
        dW_base,
        d_gq,
        d_w_loc,
        d_w_cls,
        d_cls_chunk.view(B, H, nc, C).sum(dim=(0, 2)),
        d_loc_r,
    )


@_fused_intra_bwd_op.register_fake
def _(dW_out, W_base, ck, cq, gq, u_rel, w_loc, w_cls, cls_rates, loc_rates, *args):
    return (
        torch.empty_like(W_base),
        torch.empty_like(gq),
        torch.empty_like(w_loc),
        torch.empty_like(w_cls),
        torch.empty_like(cls_rates),
        torch.empty_like(loc_rates),
    )


def _fused_intra_setup(ctx, inputs, output):
    W_base, ck, cq, gq, u_rel, w_loc, w_cls, cls_rates, loc_rates, nc, H, C, P, M_loc = inputs
    ctx.save_for_backward(W_base, ck, cq, gq, u_rel, w_loc, w_cls, cls_rates, loc_rates)
    ctx.meta = (nc, H, C, P, M_loc)


def _fused_intra_backward(ctx, dW_out):
    W_base, ck, cq, gq, u_rel, w_loc, w_cls, cls_rates, loc_rates = ctx.saved_tensors
    nc, H, C, P, M_loc = ctx.meta
    dW_base, d_gq, d_w_loc, d_w_cls, d_cls_r, d_loc_r = _fused_intra_bwd_op(
        dW_out, W_base, ck, cq, gq, u_rel, w_loc, w_cls, cls_rates, loc_rates,
        nc, H, C, P, M_loc,
    )
    return (
        dW_base, None, None, d_gq, None, d_w_loc, d_w_cls, d_cls_r, d_loc_r,
        None, None, None, None, None,
    )


_fused_intra_fwd_op.register_autograd(
    _fused_intra_backward, setup_context=_fused_intra_setup
)


class FusedIntraFn:
    @staticmethod
    def apply(*args):
        return _fused_intra_fwd_op(*args)


def _principal_axis_order(sub: torch.Tensor) -> torch.Tensor:
    centered = sub - sub.mean(dim=0, keepdim=True)
    v = torch.randn(sub.shape[1], device=sub.device, dtype=sub.dtype)
    v = v / (torch.linalg.norm(v) + 1e-9)
    for _ in range(3):
        z = centered @ v
        v = centered.T @ z
        v = v / (torch.linalg.norm(v) + 1e-9)
    return torch.argsort(centered @ v)


@torch.library.custom_op(
    "cluster_attn::push_reservoir", mutates_args=("reservoir",)
)
def _push_reservoir_op(k_dir_h: torch.Tensor, reservoir: torch.Tensor) -> None:
    _, R, _ = reservoir.shape
    N = k_dir_h.shape[1]
    take = min(N, 256)
    step = max(1, N // take)
    samples = k_dir_h[:, ::step][:, :take].to(reservoir.dtype)
    m = samples.shape[1]
    if m <= 0:
        return
    if m >= R:
        reservoir.copy_(samples[:, -R:])
    else:
        reservoir[:, :-m].copy_(reservoir[:, m:].clone())
        reservoir[:, -m:].copy_(samples)


@_push_reservoir_op.register_fake
def _(k_dir_h, reservoir):
    return None


class ClusteredLinearMetricSimplexAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert (
            config.n_embd % config.n_head == 0
        ), "n_embd must be divisible by n_head."

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.feat_dim = 2 * self.head_dim
        self.M_loc = getattr(config, "attn_local_branches", 2)
        self.C = getattr(config, "attn_clusters", 8)
        self.P = min(self.C, getattr(config, "attn_top_p", 2))
        self.chunk_size = getattr(config, "linear_chunk_size", 64)
        self.reservoir_size = getattr(config, "attn_reservoir_size", 2048)
        self.use_bf16 = bool(getattr(config, "use_bf16", False))
        self.inter_bf16 = bool(getattr(config, "cls_inter_bf16", self.use_bf16))
        self.use_denom = bool(getattr(config, "cls_use_denom", True))

        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        ctrl_dim = self.n_head + config.n_embd + self.n_head * (self.M_loc + 1)
        self.ctrl_proj = nn.Linear(config.n_embd, ctrl_dim, bias=False)
        nn.init.normal_(self.ctrl_proj.weight, std=0.01)

        eye = torch.eye(self.head_dim).repeat(config.n_head, 1, 1)
        noise = torch.randn(config.n_head, self.head_dim, self.head_dim) * 0.02
        self.metric_proj = nn.Parameter(eye + noise)

        self.log_temp = nn.Parameter(torch.zeros(1, config.n_head, 1, 1))
        self.log_route_temp = nn.Parameter(
            torch.full((1, config.n_head, 1, 1), math.log(4.0))
        )

        if self.M_loc > 0:
            init_loc = torch.logspace(-1.0, 0.3, steps=self.M_loc).unsqueeze(0)
            self.log_loc_decay = nn.Parameter(
                torch.log(torch.expm1(init_loc)).repeat(config.n_head, 1)
            )
        else:
            self.register_parameter("log_loc_decay", None)

        init_cls = torch.logspace(-3.0, -1.3, steps=self.C).unsqueeze(0)
        self.log_cls_decay = nn.Parameter(
            torch.log(torch.expm1(init_cls)).repeat(config.n_head, 1)
        )

        if not self.use_denom:
            self.head_rms_scale = nn.Parameter(
                torch.ones(1, config.n_head, 1, self.head_dim)
            )
        else:
            self.register_parameter("head_rms_scale", None)

        self.register_buffer(
            "key_centroids",
            F.normalize(
                torch.randn(config.n_head, self.C, self.head_dim), p=2, dim=-1
            ),
        )
        self.register_buffer(
            "key_reservoir",
            F.normalize(
                torch.randn(config.n_head, self.reservoir_size, self.head_dim),
                p=2,
                dim=-1,
            ),
            persistent=False,
        )
        self.resid_dropout = nn.Dropout(config.dropout)

    @torch.no_grad()
    def _push_reservoir(self, k_dir: torch.Tensor):
        if k_dir.dim() == 4:
            k_dir = k_dir.transpose(0, 1).reshape(self.n_head, -1, self.head_dim)
        _push_reservoir_op(k_dir.detach(), self.key_reservoir)

    @torch.no_grad()
    def refresh_clusters(self):
        use_g = self.key_centroids.device.type == "cuda"
        for h in range(self.n_head):
            C_h, coarse_assign, _ = kmeans_v11(
                self.key_reservoir[h],
                k=self.C,
                sub_n=self.reservoir_size,
                metric="spherical",
                polish_steps=3,
                return_assign=True,
                half_x=True,
                use_graph=use_g,
            )
            C_h = F.normalize(C_h.to(self.key_centroids.dtype), p=2, dim=-1)

            # Balanced split for dead / collapsed clusters via principal axis bisection
            counts = torch.bincount(coarse_assign, minlength=self.C)
            dead_idxs = (counts == 0).nonzero(as_tuple=True)[0].tolist()
            if dead_idxs:
                for d_idx in dead_idxs:
                    heaviest = int(torch.argmax(counts).item())
                    if counts[heaviest] <= 4:
                        break
                    in_heavy = (coarse_assign == heaviest).nonzero(as_tuple=True)[0]
                    sub_pts = self.key_reservoir[h, in_heavy].float()
                    order = _principal_axis_order(sub_pts)
                    half = len(order) // 2
                    C_h[heaviest] = F.normalize(sub_pts[order[:half]].mean(dim=0), p=2, dim=-1)
                    C_h[d_idx] = F.normalize(sub_pts[order[half:]].mean(dim=0), p=2, dim=-1)
                    counts[heaviest] = half
                    counts[d_idx] = len(order) - half

            self.key_centroids[h].copy_(C_h[: self.C])

    def _prepare_all(
        self,
        x: torch.Tensor,
        calc_dtype: torch.dtype,
        dot_dtype: torch.dtype | None = None,
        return_k_dir: bool = False,
    ):
        if dot_dtype is None:
            dot_dtype = calc_dtype
        B, T, _ = x.size()
        H, d_k = self.n_head, self.head_dim
        BT = B * T

        qkv = self.qkv_proj(x).view(B, T, 3, H, d_k)
        # Compute projection and routing in calc_dtype (float32) for exact equivalence
        q_h = qkv[:, :, 0].permute(2, 0, 1, 3).reshape(H, BT, d_k).to(calc_dtype)
        k_h = qkv[:, :, 1].permute(2, 0, 1, 3).reshape(H, BT, d_k).to(calc_dtype)
        v_c = qkv[:, :, 2].permute(0, 2, 1, 3).to(dot_dtype)

        M_symm = 0.5 * (self.metric_proj + self.metric_proj.transpose(-1, -2)).to(calc_dtype)
        qk_m = torch.bmm(torch.cat([q_h, k_h], dim=1), M_symm)
        q_m_h, k_m_h = qk_m[:, :BT], qk_m[:, BT:]

        q_dir_h = F.normalize(q_m_h, p=2, dim=-1)
        k_dir_h = F.normalize(k_m_h, p=2, dim=-1)

        centroids_t = self.key_centroids.to(calc_dtype).transpose(-1, -2)
        k_sim = torch.bmm(k_dir_h, centroids_t).view(H, B, T, self.C).permute(1, 0, 2, 3)
        ck = torch.argmax(k_sim, dim=-1).to(torch.int32)

        q_sim = torch.bmm(q_dir_h, centroids_t).view(H, B, T, self.C).permute(1, 0, 2, 3)
        top_scores, cq = torch.topk(q_sim, k=self.P, dim=-1)
        cq = cq.to(torch.int32)
        route_temp = torch.exp(
            torch.clamp(self.log_route_temp.to(calc_dtype), min=-2.0, max=4.0)
        )
        gq = F.softmax(top_scores * route_temp, dim=-1)

        temp = (F.softplus(self.log_temp) + 0.5).to(calc_dtype)
        q_s = q_m_h.view(H, B, T, d_k).transpose(0, 1) * temp
        k_s = k_m_h.view(H, B, T, d_k).transpose(0, 1) * temp
        q_bi = torch.cat([F.softplus(q_s), F.softplus(-q_s)], dim=-1)
        k_bi = torch.cat([F.softplus(k_s), F.softplus(-k_s)], dim=-1)
        q_feat = F.normalize(q_bi * q_bi + 1e-6, p=2, dim=-1).to(dot_dtype)
        k_feat = F.normalize(k_bi * k_bi + 1e-6, p=2, dim=-1)

        sk_raw, out_gate_raw, branch_raw = torch.split(
            self.ctrl_proj(x), [H, self.n_embd, H * (self.M_loc + 1)], dim=-1
        )
        sk = torch.exp(
            torch.clamp(
                sk_raw.transpose(1, 2).unsqueeze(-1).to(calc_dtype),
                min=-3.0,
                max=3.0,
            )
        )
        k_gated = (k_feat * sk).to(dot_dtype)
        out_gate = torch.sigmoid(out_gate_raw.to(calc_dtype) + 1.0)
        if self.M_loc > 0:
            bw = (
                F.softmax(
                    branch_raw.view(B, T, H, self.M_loc + 1)
                    .transpose(1, 2)
                    .to(calc_dtype),
                    dim=-1,
                )
                + 1e-4
            )
            w_loc, w_cls = bw[..., : self.M_loc], bw[..., self.M_loc]
            loc_rates = (F.softplus(self.log_loc_decay) + 1e-5).to(calc_dtype)
        else:
            w_loc = branch_raw.new_empty((B, H, T, 0), dtype=calc_dtype)
            w_cls = torch.ones((B, H, T), device=x.device, dtype=calc_dtype)
            loc_rates = branch_raw.new_empty((H, 0), dtype=calc_dtype)

        cls_rates = (F.softplus(self.log_cls_decay) + 1e-4).to(calc_dtype)
        res = (
            q_feat, k_gated, v_c, out_gate, w_loc, w_cls, loc_rates, cls_rates,
            ck, cq, gq,
        )
        return (res, k_dir_h) if return_k_dir else res

    def _forward_impl(
        self, x: torch.Tensor, causal: bool = True, return_state: bool = False
    ):
        assert causal, "ClusteredLinearMetricSimplexAttention is causal-only."
        B, T, C_emb = x.size()
        H, d_k, F_dim = self.n_head, self.head_dim, self.feat_dim
        BH = B * H
        device = x.device
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        use_bf16_path = (self.use_bf16 or torch.is_autocast_enabled()) and (
            device.type == "cuda"
        )
        dot_dtype = torch.bfloat16 if use_bf16_path else calc_dtype
        use_bf16_inter = (self.inter_bf16 or use_bf16_path) and (
            device.type == "cuda"
        )

        (
            q_dot, k_dot, v_dot, out_gate, w_loc, w_cls, loc_rates, cls_rates,
            ck, cq, gq,
        ), k_dir_h = self._prepare_all(
            x, calc_dtype, dot_dtype=dot_dtype, return_k_dir=True
        )

        state = None
        with torch.autocast(device_type=device.type, enabled=False):
            L_c = min(self.chunk_size, T) if not return_state else self.chunk_size
            pad_T = (L_c - (T % L_c)) % L_c
            T_pad = T + pad_T
            nc = T_pad // L_c

            def _pad_t(t: torch.Tensor, val: float = 0.0) -> torch.Tensor:
                if pad_T == 0:
                    return t
                if t.dim() == 3:
                    return F.pad(t, (0, pad_T), value=val)
                if t.shape[-1] == 0:
                    return t.new_empty((B, H, T_pad, 0), dtype=t.dtype)
                return F.pad(t, (0, 0, 0, pad_T), value=val)

            q_bh = _pad_t(q_dot).reshape(BH, T_pad, F_dim)
            k_bh = _pad_t(k_dot).reshape(BH, T_pad, F_dim)
            v_bh = _pad_t(v_dot).reshape(BH, T_pad, d_k)
            ck_bh = _pad_t(ck, -1).reshape(BH, T_pad)
            cq_bh = _pad_t(cq, -1).reshape(BH, T_pad, self.P)
            gq_bh = _pad_t(gq).reshape(BH, T_pad, self.P)
            w_loc_bh = _pad_t(w_loc).reshape(BH, T_pad, self.M_loc)
            w_cls_bh = _pad_t(w_cls).reshape(BH, T_pad)

            W_base = torch.bmm(
                q_bh.view(BH * nc, L_c, F_dim),
                k_bh.view(BH * nc, L_c, F_dim).transpose(1, 2),
            )
            u_rel = _compute_u_rel_op(ck_bh, nc, L_c, self.C)
            W_intra = FusedIntraFn.apply(
                W_base,
                ck_bh.view(BH * nc, L_c),
                cq_bh.view(BH * nc, L_c, self.P),
                gq_bh.view(BH * nc, L_c, self.P).float(),
                u_rel.view(BH * nc, L_c, self.C),
                w_loc_bh.view(BH * nc, L_c, self.M_loc).float(),
                w_cls_bh.view(BH * nc, L_c).float(),
                cls_rates.float(),
                loc_rates.float(),
                nc, H, self.C, self.P, self.M_loc,
            )
            num_intra = torch.bmm(
                W_intra, v_bh.view(BH * nc, L_c, d_k)
            ).view(BH, T_pad, d_k).to(calc_dtype)
            den_intra = (
                W_intra.sum(dim=-1).view(BH, T_pad).to(calc_dtype)
                if self.use_denom
                else None
            )

            if nc > 1 or return_state:
                gq_eff = gq_bh.float() * w_cls_bh.float().unsqueeze(-1)
                rates_all = (
                    torch.cat([cls_rates.float(), loc_rates.float()], dim=1)
                    if self.M_loc > 0
                    else cls_rates.float()
                )
                num_inter, den_inter, S_fin, z_fin, _, _ = _unified_inter_fwd_op(
                    q_bh, k_bh, v_bh, ck_bh, cq_bh, gq_eff, u_rel,
                    w_loc_bh.float(), rates_all,
                    T, L_c, H, self.C, self.P, self.M_loc,
                    return_state, use_bf16_inter, self.use_denom,
                )
                num_tot = num_intra + num_inter.to(calc_dtype)
                den_tot = (
                    den_intra + den_inter.to(calc_dtype)
                    if self.use_denom
                    else None
                )
            else:
                num_tot, den_tot = num_intra, den_intra

            if self.use_denom:
                denom = den_tot.clamp(min=1e-9).unsqueeze(-1)
                out_calc = (num_tot / denom)[:, :T, :].view(B, H, T, d_k)
            else:
                out_raw = num_tot[:, :T, :].view(B, H, T, d_k)
                rms = torch.rsqrt(out_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                out_calc = out_raw * rms * self.head_rms_scale.to(calc_dtype)

            if return_state:
                st_dtype = torch.bfloat16 if self.use_bf16 else calc_dtype
                S_cls_fin = S_fin[:, : self.C].view(B, H, self.C, F_dim, d_k).to(st_dtype)
                S_loc_fin = S_fin[:, self.C :].view(B, H, self.M_loc, F_dim, d_k).to(st_dtype)
                state = {"S_loc": S_loc_fin, "S_cls": S_cls_fin}
                if self.use_denom:
                    state["z_loc"] = z_fin[:, self.C :].view(B, H, self.M_loc, F_dim).to(st_dtype)
                    state["z_cls"] = z_fin[:, : self.C].view(B, H, self.C, F_dim).to(st_dtype)

        out = out_calc.transpose(1, 2).contiguous().view(B, T, C_emb)
        out = self.resid_dropout(self.out_proj((out * out_gate).to(dtype=x.dtype)))
        if self.training:
            self._push_reservoir(k_dir_h)
        return out, state

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        out, _ = self._forward_impl(x, causal=causal, return_state=False)
        return out

    @torch.no_grad()
    def prefill(self, x: torch.Tensor):
        return self._forward_impl(x, causal=True, return_state=True)

    def init_recurrent_state(self, batch_size: int, device, dtype=None):
        if dtype is None:
            dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        H, d_k, F_dim = self.n_head, self.head_dim, self.feat_dim
        st = {
            "S_loc": torch.zeros(batch_size, H, self.M_loc, F_dim, d_k, device=device, dtype=dtype),
            "S_cls": torch.zeros(batch_size, H, self.C, F_dim, d_k, device=device, dtype=dtype),
        }
        if self.use_denom:
            st["z_loc"] = torch.zeros(batch_size, H, self.M_loc, F_dim, device=device, dtype=dtype)
            st["z_cls"] = torch.zeros(batch_size, H, self.C, F_dim, device=device, dtype=dtype)
        return st

    @torch.no_grad()
    def step(self, x_t: torch.Tensor, state: dict):
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
        B, T, C_emb = x_t.size()
        assert T == 1, "step() processes exactly 1 token at a time."
        H, d_k, F_dim = self.n_head, self.head_dim, self.feat_dim
        calc_dtype = torch.float64 if x_t.dtype == torch.float64 else torch.float32
        
        # Match st_dtype directly to the incoming recurrent state tensor
        st_dtype = state["S_loc"].dtype if self.M_loc > 0 else state["S_cls"].dtype

        (
            q_feat, k_gated, v_c, out_gate, w_loc, w_cls, loc_rates, cls_rates,
            ck, cq, gq,
        ) = self._prepare_all(x_t, calc_dtype, dot_dtype=st_dtype)

        with torch.autocast(device_type=x_t.device.type, enabled=False):
            q_t = q_feat.squeeze(2).to(st_dtype)
            k_t = k_gated.squeeze(2).to(st_dtype)
            v_t = v_c.squeeze(2).to(st_dtype)
            w_loc_t, w_cls_t = w_loc.squeeze(2), w_cls.squeeze(2)
            ck_t, cq_t, gq_t = ck.squeeze(2).long(), cq.squeeze(2).long(), gq.squeeze(2)

            kv_outer = torch.bmm(
                k_t.reshape(B * H, F_dim, 1), v_t.reshape(B * H, 1, d_k)
            ).view(B, H, 1, F_dim, d_k)
            q_col = q_t.reshape(B * H, F_dim, 1)

            if self.M_loc > 0:
                gamma_loc = torch.exp(-loc_rates).view(1, H, self.M_loc, 1, 1).to(st_dtype)
                S_loc_new = gamma_loc * state["S_loc"] + kv_outer
                q_S_loc = torch.bmm(
                    S_loc_new.transpose(-1, -2).reshape(B * H, self.M_loc * d_k, F_dim),
                    q_col,
                ).view(B, H, self.M_loc, d_k).to(calc_dtype)
                num_loc = (w_loc_t.unsqueeze(-1) * q_S_loc).sum(dim=2)
                if self.use_denom:
                    z_loc_new = gamma_loc.squeeze(-1) * state["z_loc"] + k_t.unsqueeze(2)
                    q_z_loc = torch.bmm(
                        z_loc_new.reshape(B * H, self.M_loc, F_dim), q_col
                    ).view(B, H, self.M_loc).to(calc_dtype)
                    den_loc = (w_loc_t * q_z_loc).sum(dim=2)
            else:
                S_loc_new, num_loc, den_loc = state["S_loc"], 0.0, 0.0

            gamma_cls = torch.exp(-cls_rates).view(1, H, self.C).to(st_dtype)
            write_mask = F.one_hot(ck_t, self.C).to(st_dtype)
            eff_gamma = torch.where(write_mask > 0.5, gamma_cls, 1.0)
            S_cls_new = (
                eff_gamma[..., None, None] * state["S_cls"]
                + write_mask[..., None, None] * kv_outer
            )
            S_sel = torch.take_along_dim(S_cls_new, cq_t[..., None, None], dim=2)
            q_S_cls = torch.bmm(
                S_sel.transpose(-1, -2).reshape(B * H, self.P * d_k, F_dim), q_col
            ).view(B, H, self.P, d_k).to(calc_dtype)
            num_tot = num_loc + w_cls_t.unsqueeze(-1) * (gq_t.unsqueeze(-1) * q_S_cls).sum(dim=2)

            new_st = {"S_loc": S_loc_new, "S_cls": S_cls_new}
            if self.use_denom:
                z_cls_new = (
                    eff_gamma[..., None] * state["z_cls"]
                    + write_mask[..., None] * k_t.unsqueeze(2)
                )
                z_sel = torch.take_along_dim(z_cls_new, cq_t[..., None], dim=2)
                q_z_cls = torch.bmm(
                    z_sel.reshape(B * H, self.P, F_dim), q_col
                ).view(B, H, self.P).to(calc_dtype)
                den_cls = (gq_t * q_z_cls).sum(dim=2)
                out_t = num_tot / (den_loc + w_cls_t * den_cls).clamp(min=1e-9).unsqueeze(-1)
                new_st["z_loc"] = z_loc_new
                new_st["z_cls"] = z_cls_new
            else:
                rms = torch.rsqrt(num_tot.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                out_t = num_tot * rms * self.head_rms_scale.squeeze(2).to(calc_dtype)

        out_t = (out_t.reshape(B, 1, C_emb) * out_gate).to(dtype=x_t.dtype)
        return self.resid_dropout(self.out_proj(out_t)), new_st


def warmup_attn_cluster_graphs(configs, device: str = "cuda"):
    if device != "cuda":
        return
    specs = {
        (
            (getattr(cfg, "attn_clusters", 8), cfg.n_embd // cfg.n_head),
            getattr(cfg, "attn_reservoir_size", 2048),
            "spherical",
            3,
        )
        for cfg in configs
        if cfg.attn_type == "clustered_linear_simplex"
    }
    for dim, sub_n, metric, p_steps in specs:
        warmup_kmeans_graphs([dim], sub_n=sub_n, metric=metric, half_x=True, device=device)
        warmup_polish_graphs(
            [dim], sub_n=sub_n, steps=p_steps, metric=metric, half_x=True, device=device
        )