# models/non_bp/triton_utils.py
"""Reusable Triton kernels for Non-BP models (O(T) arc-length EMA & Flash online-softmax)."""
import torch

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    # -----------------------------------------------------------------------
    # O(T) Arc-Length EMA Kernels (Strictly Causal, Backward, & Inclusive)
    # -----------------------------------------------------------------------

    @triton.jit
    def _arc_fwd_ema_kernel(
        bx_ptr, U_ptr, beta_ptr, G_V_ptr, seen_v_ptr, h_flat_ptr, g_ptr,
        B, T, D, alpha,
        DO_POS_SCATTER: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        b_t_off = b * T
        b_tm1_off = b * (T - 1)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        tok0 = tl.load(bx_ptr + b_t_off).to(tl.int64)
        u_prev = tl.load(U_ptr + tok0 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        b0 = tl.load(beta_ptr + b_t_off).to(tl.float32)
        ds0 = tl.maximum(b0, 0.10)
        g0 = tl.exp(-alpha * ds0)
        tl.store(g_ptr + b_t_off, g0)
        m = (1.0 - g0) * u_prev

        for t in range(1, T):
            tok = tl.load(bx_ptr + b_t_off + t).to(tl.int64)
            u_t = tl.load(U_ptr + tok * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            de = u_t - u_prev
            ds_geo = tl.maximum(tl.sqrt(tl.sum(de * de, axis=0)) * 0.7071067811865475, 1e-4)
            bt = tl.load(beta_ptr + b_t_off + t).to(tl.float32)
            ds_t = tl.maximum(ds_geo * bt, 1e-4)
            g_t = tl.exp(-alpha * ds_t)
            tl.store(g_ptr + b_t_off + t, g_t)

            h_raw = g_t * m
            inv_n = tl.rsqrt(tl.maximum(tl.sum(h_raw * h_raw, axis=0), 0.01))
            h_n = h_raw * inv_n
            tl.store(
                h_flat_ptr + (b_tm1_off + (t - 1)) * D + d_offs,
                h_n.to(h_flat_ptr.dtype.element_ty),
                mask=d_mask,
            )
            if DO_POS_SCATTER:
                tl.atomic_add(G_V_ptr + tok * D + d_offs, h_n, mask=d_mask)
                tl.atomic_add(seen_v_ptr + tok, 1.0)
            m = h_raw + (1.0 - g_t) * u_t
            u_prev = u_t


    @triton.jit
    def _arc_bwd_ema_kernel(
        bx_ptr, g_ptr, R_ptr, G_U_ptr, H_U_ptr, seen_u_ptr,
        B, T, D,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        b_t_off = b * T
        b_tm1_off = b * (T - 1)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        tok_last = tl.load(bx_ptr + b_t_off + (T - 1)).to(tl.int64)
        tl.atomic_add(seen_u_ptr + tok_last, 1.0)
        g_next = tl.load(g_ptr + b_t_off + (T - 1)).to(tl.float32)

        b_vec = tl.zeros((BLOCK_D,), dtype=tl.float32)
        c = 0.0
        for it in range(T - 1):
            t = (T - 2) - it
            r_next = tl.load(R_ptr + (b_tm1_off + t) * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            b_vec = g_next * (r_next + b_vec)
            c = g_next * (1.0 + c)

            g_t = tl.load(g_ptr + b_t_off + t).to(tl.float32)
            w_t = 1.0 - g_t
            tok_t = tl.load(bx_ptr + b_t_off + t).to(tl.int64)
            tl.atomic_add(G_U_ptr + tok_t * D + d_offs, w_t * b_vec, mask=d_mask)
            tl.atomic_add(H_U_ptr + tok_t, w_t * c)
            tl.atomic_add(seen_u_ptr + tok_t, 1.0)
            g_next = g_t


    @triton.jit
    def _arc_ds_ema_kernel(
        ds_ptr, ds_ema_ptr, s_arc_ptr,
        B, T, alpha,
        BLOCK_B: tl.constexpr,
    ):
        b_offs = tl.program_id(0).to(tl.int64) * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        b_mask = b_offs < B
        base = b_offs * T
        d_cur = tl.zeros((BLOCK_B,), dtype=tl.float32)
        s_cur = tl.zeros((BLOCK_B,), dtype=tl.float32)
        for t in range(T):
            idx = base + t
            ds_t = tl.load(ds_ptr + idx, mask=b_mask, other=0.0).to(tl.float32)
            g_t = tl.exp(-alpha * ds_t)
            d_cur = g_t * d_cur + (1.0 - g_t) * ds_t
            s_cur = s_cur + ds_t
            tl.store(ds_ema_ptr + idx, d_cur, mask=b_mask)
            tl.store(s_arc_ptr + idx, s_cur, mask=b_mask)


    @triton.jit
    def _arc_ema_inclusive_kernel(
        x_ptr, ds_ptr, alphas_ptr, out_ptr, raw_last_ptr,
        B, T, D, S,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        alpha = tl.load(alphas_ptr + s).to(tl.float32)

        base_ds = b * T
        base_x = b * T * D + d_offs
        base_o = (s * B + b) * T * D + d_offs
        h_cur = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(T):
            ds_t = tl.load(ds_ptr + base_ds + t).to(tl.float32)
            g_t = tl.exp(-alpha * ds_t)
            x_t = tl.load(x_ptr + base_x + t * D, mask=d_mask, other=0.0).to(tl.float32)
            h_cur = g_t * h_cur + (1.0 - g_t) * x_t
            inv_n = tl.rsqrt(tl.maximum(tl.sum(h_cur * h_cur, axis=0), 1e-24))
            tl.store(out_ptr + base_o + t * D, h_cur * inv_n, mask=d_mask)

        tl.store(raw_last_ptr + (b * S + s) * D + d_offs, h_cur, mask=d_mask)


    # -----------------------------------------------------------------------
    # Flash Online-Softmax Kernels (Hybrid IS, Exact LSE, & 1-Feat Newton)
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash_hybrid_fwd_kernel(
        H_ptr, V_head_ptr, log_pi_head_ptr, Vn_tail_ptr, V_pos_ptr, R_ptr, LSE_ptr,
        M, K_h, K_t, D, chunk_size, a_log2e, log_tail_w_log2,
        EVEN_KH: tl.constexpr,
        EVEN_KT: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        PURE_F16_ACC: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_mc = tl.program_id(0)
        c_id = tl.program_id(1).to(tl.int64)
        m_start = c_id * chunk_size + pid_mc * BLOCK_M
        m_end = tl.minimum(M, (c_id + 1) * chunk_size)
        m_offs = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        h_m = tl.load(
            H_ptr + m_offs.to(tl.int64)[:, None] * D + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if USE_F16_ACC:
            # Fold a_log2e into h_m once (||h_m||<=1, a_log2e<=46 -> max |dot|<<65504)
            h_m = (h_m.to(tl.float32) * a_log2e).to(tl.float16)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if PURE_F16_ACC:
            acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float16)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        k_ar = tl.arange(0, BLOCK_N)
        step_v = BLOCK_N * D

        # Exact head loop (pinned in L2)
        vh_ptrs = V_head_ptr + k_ar[:, None] * D + d_offs[None, :]
        lp_ptrs = log_pi_head_ptr + k_ar
        for k0 in range(0, K_h, BLOCK_N):
            if EVEN_KH:
                vh_k = tl.load(vh_ptrs)
                lp = tl.load(lp_ptrs).to(tl.float32)
                if USE_F16_ACC:
                    s = tl.dot(h_m, tl.trans(vh_k), out_dtype=tl.float16).to(tl.float32) + lp[None, :]
                else:
                    s = tl.dot(h_m, tl.trans(vh_k)) * a_log2e + lp[None, :]
            else:
                k_mask = (k0 + k_ar) < K_h
                vh_k = tl.load(vh_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
                lp = tl.load(lp_ptrs, mask=k_mask, other=0.0).to(tl.float32)
                if USE_F16_ACC:
                    s = tl.dot(h_m, tl.trans(vh_k), out_dtype=tl.float16).to(tl.float32) + lp[None, :]
                else:
                    s = tl.dot(h_m, tl.trans(vh_k)) * a_log2e + lp[None, :]
                s = tl.where(k_mask[None, :], s, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_ij)
            p = tl.exp2(s - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if PURE_F16_ACC:
                acc = acc * alpha.to(tl.float16)[:, None]
                acc = tl.dot(p.to(tl.float16), vh_k, acc, out_dtype=tl.float16)
            elif USE_F16_ACC:
                acc = acc * alpha[:, None]
                acc = acc + tl.dot(p.to(tl.float16), vh_k, out_dtype=tl.float16).to(tl.float32)
            else:
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(tl.bfloat16), vh_k, acc)
            m_i = m_ij
            vh_ptrs += step_v
            lp_ptrs += BLOCK_N

        # Tail-only IS loop (shift m_i instead of adding scalar bias to every tile element)
        if USE_F16_ACC:
            m_i = m_i - log_tail_w_log2
        vt_ptrs = Vn_tail_ptr + c_id * (K_t * D) + k_ar[:, None] * D + d_offs[None, :]
        for k0 in range(0, K_t, BLOCK_N):
            if EVEN_KT:
                vt_k = tl.load(vt_ptrs)
                if USE_F16_ACC:
                    s = tl.dot(h_m, tl.trans(vt_k), out_dtype=tl.float16).to(tl.float32)
                else:
                    s = tl.dot(h_m, tl.trans(vt_k)) * a_log2e + log_tail_w_log2
            else:
                k_mask = (k0 + k_ar) < K_t
                vt_k = tl.load(vt_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
                if USE_F16_ACC:
                    s = tl.dot(h_m, tl.trans(vt_k), out_dtype=tl.float16).to(tl.float32)
                else:
                    s = tl.dot(h_m, tl.trans(vt_k)) * a_log2e + log_tail_w_log2
                s = tl.where(k_mask[None, :], s, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_ij)
            p = tl.exp2(s - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if PURE_F16_ACC:
                acc = acc * alpha.to(tl.float16)[:, None]
                acc = tl.dot(p.to(tl.float16), vt_k, acc, out_dtype=tl.float16)
            elif USE_F16_ACC:
                acc = acc * alpha[:, None]
                acc = acc + tl.dot(p.to(tl.float16), vt_k, out_dtype=tl.float16).to(tl.float32)
            else:
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(tl.bfloat16), vt_k, acc)
            m_i = m_ij
            vt_ptrs += step_v
        if USE_F16_ACC:
            m_i = m_i + log_tail_w_log2

        mu = acc.to(tl.float32) * (1.0 / l_i)[:, None]
        tl.store(LSE_ptr + m_offs, m_i + tl.log2(l_i), mask=m_mask)
        row_pos = m_offs.to(tl.int64)
        v_pos = tl.load(
            V_pos_ptr + row_pos[:, None] * D + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        out_dtype = tl.float16 if USE_F16_ACC else tl.bfloat16
        tl.store(
            R_ptr + row_pos[:, None] * D + d_offs[None, :],
            (v_pos - mu).to(out_dtype),
            mask=m_mask[:, None] & d_mask[None, :],
        )


    @triton.jit
    def _flash_is_bwd_kernel(
        H_ptr, Vn_ptr, ids_ptr, log_pi_ptr, LSE_ptr, G_V_ptr, H_V_ptr,
        M, K, D, chunk_size, a_log2e, scalar_bias_log2,
        IS_CHUNKED: tl.constexpr,
        HAS_LOG_PI: tl.constexpr,
        USE_SCALAR_BIAS: tl.constexpr,
        EVEN_KD: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        PURE_F16_ACC: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        c_id = tl.program_id(1).to(tl.int64)
        k_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = k_offs < K
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        vn_base = Vn_ptr + (c_id * (K * D) if IS_CHUNKED else 0)
        if EVEN_KD:
            vn_k = tl.load(vn_base + k_offs[:, None] * D + d_offs[None, :])
            if HAS_LOG_PI:
                lp_k = tl.load(log_pi_ptr + k_offs).to(tl.float32)
        else:
            vn_k = tl.load(vn_base + k_offs[:, None] * D + d_offs[None, :], mask=k_mask[:, None] & d_mask[None, :], other=0.0)
            if HAS_LOG_PI:
                lp_k = tl.load(log_pi_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        if USE_F16_ACC:
            vn_k = (vn_k.to(tl.float32) * a_log2e).to(tl.float16)

        m_begin = c_id * chunk_size
        m_end = tl.minimum(M, m_begin + chunk_size)
        m_ar = tl.arange(0, BLOCK_M)
        h_ptrs = H_ptr + m_begin * D + m_ar[:, None] * D + d_offs[None, :]
        lse_ptrs = LSE_ptr + m_begin + m_ar
        step_h = BLOCK_M * D

        if PURE_F16_ACC:
            g_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float16)
        else:
            g_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        h_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for m0 in range(m_begin, m_end, BLOCK_M):
            m_mask = (m0 + m_ar) < m_end
            if EVEN_KD:
                h_m = tl.load(h_ptrs, mask=m_mask[:, None], other=0.0)
            else:
                h_m = tl.load(h_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
            lse_m = tl.load(lse_ptrs, mask=m_mask, other=0.0)
            if USE_SCALAR_BIAS:
                lse_m = lse_m - scalar_bias_log2
            if USE_F16_ACC:
                s = tl.dot(vn_k, tl.trans(h_m), out_dtype=tl.float16).to(tl.float32)
            else:
                s = tl.dot(vn_k, tl.trans(h_m)) * a_log2e
            if HAS_LOG_PI:
                s = s + lp_k[:, None]
            p = tl.exp2(s - lse_m[None, :])
            p = tl.where(m_mask[None, :], p, 0.0)
            h_acc += tl.sum(p, axis=1)
            if PURE_F16_ACC:
                g_acc = tl.dot(p.to(tl.float16), h_m, g_acc, out_dtype=tl.float16)
            elif USE_F16_ACC:
                g_acc = g_acc + tl.dot(p.to(tl.float16), h_m, out_dtype=tl.float16).to(tl.float32)
            else:
                g_acc = tl.dot(p.to(tl.bfloat16), h_m, g_acc)
            h_ptrs += step_h
            lse_ptrs += BLOCK_M

        ids = tl.load(
            ids_ptr + (c_id * K if IS_CHUNKED else 0) + k_offs,
            mask=k_mask,
            other=0,
        ).to(tl.int64)
        tl.atomic_add(
            G_V_ptr + ids[:, None] * D + d_offs[None, :],
            -g_acc.to(tl.float32),
            mask=k_mask[:, None] & d_mask[None, :],
        )
        tl.atomic_add(H_V_ptr + ids, h_acc, mask=k_mask)


    @triton.jit
    def _flash_lse_kernel(
        H_ptr, V_ptr, bias_ptr, LSE_ptr,
        M, V, D, scale_log2e, bias_scale_log2e,
        EVEN_VD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        m_offs = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        h_m = tl.load(H_ptr + m_offs[:, None] * D + d_offs[None, :], mask=m_mask[:, None] & d_mask[None, :], other=0.0)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        k_ar = tl.arange(0, BLOCK_N).to(tl.int64)
        v_ptrs = V_ptr + k_ar[:, None] * D + d_offs[None, :]
        b_ptrs = bias_ptr + k_ar
        step_v = BLOCK_N * D

        for k0 in range(0, V, BLOCK_N):
            if EVEN_VD:
                v_k = tl.load(v_ptrs)
                b_k = tl.load(b_ptrs).to(tl.float32)
                s = tl.dot(h_m, tl.trans(v_k)) * scale_log2e + (b_k * bias_scale_log2e)[None, :]
            else:
                k_mask = (k0 + k_ar) < V
                v_k = tl.load(v_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
                b_k = tl.load(b_ptrs, mask=k_mask, other=0.0).to(tl.float32)
                s = tl.dot(h_m, tl.trans(v_k)) * scale_log2e + (b_k * bias_scale_log2e)[None, :]
                s = tl.where(k_mask[None, :], s, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(tl.exp2(s - m_ij[:, None]), axis=1)
            m_i = m_ij
            v_ptrs += step_v
            b_ptrs += BLOCK_N

        tl.store(LSE_ptr + m_offs, (m_i + tl.log2(l_i)) * 0.6931471805599453, mask=m_mask)


    @triton.jit
    def _flash_1feat_eval_kernel(
        H_ptr, V_ptr, bias_ptr, LSE_ptr, MU_ptr, VAR_ptr,
        M, V, D, a_log2e,
        NEED_GH: tl.constexpr,
        EVEN_VD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        m_offs = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        h_m = tl.load(H_ptr + m_offs[:, None] * D + d_offs[None, :], mask=m_mask[:, None] & d_mask[None, :], other=0.0)
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if NEED_GH:
            s1_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
            s2_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        k_ar = tl.arange(0, BLOCK_N).to(tl.int64)
        v_ptrs = V_ptr + k_ar[:, None] * D + d_offs[None, :]
        b_ptrs = bias_ptr + k_ar
        step_v = BLOCK_N * D

        for k0 in range(0, V, BLOCK_N):
            if EVEN_VD:
                v_k = tl.load(v_ptrs)
                b_k = tl.load(b_ptrs).to(tl.float32)
                ell = tl.dot(h_m, tl.trans(v_k))
                z = ell * a_log2e + (b_k * 1.4426950408889634)[None, :]
            else:
                k_mask = (k0 + k_ar) < V
                v_k = tl.load(v_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
                b_k = tl.load(b_ptrs, mask=k_mask, other=0.0).to(tl.float32)
                ell = tl.dot(h_m, tl.trans(v_k))
                z = ell * a_log2e + (b_k * 1.4426950408889634)[None, :]
                z = tl.where(k_mask[None, :], z, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(z, axis=1))
            alpha = tl.exp2(m_i - m_ij)
            p = tl.exp2(z - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if NEED_GH:
                p_ell = p * ell
                s1_i = s1_i * alpha + tl.sum(p_ell, axis=1)
                s2_i = s2_i * alpha + tl.sum(p_ell * ell, axis=1)
            m_i = m_ij
            v_ptrs += step_v
            b_ptrs += BLOCK_N

        tl.store(LSE_ptr + m_offs, (m_i + tl.log2(l_i)) * 0.6931471805599453, mask=m_mask)
        if NEED_GH:
            inv_l = 1.0 / l_i
            mu = s1_i * inv_l
            var = tl.maximum(s2_i * inv_l - mu * mu, 0.0)
            tl.store(MU_ptr + m_offs, mu, mask=m_mask)
            tl.store(VAR_ptr + m_offs, var, mask=m_mask)


# ---------------------------------------------------------------------------
# Python Launchers
# ---------------------------------------------------------------------------

@torch.no_grad()
def arc_fwd_ema_beta(
    bx: torch.Tensor,
    U_bf: torch.Tensor,
    beta: torch.Tensor,
    alpha: float,
    h_flat_bf: torch.Tensor,
    g_seq: torch.Tensor,
    G_V: torch.Tensor | None = None,
    seen_v: torch.Tensor | None = None,
):
    B, T = bx.shape
    d_dim = U_bf.shape[1]
    do_pos = (G_V is not None) and (seen_v is not None)
    _arc_fwd_ema_kernel[(B,)](
        bx, U_bf, beta,
        G_V if do_pos else beta,
        seen_v if do_pos else beta,
        h_flat_bf, g_seq,
        B, T, d_dim, float(alpha),
        DO_POS_SCATTER=do_pos,
        BLOCK_D=triton.next_power_of_2(d_dim),
        num_warps=4,
    )


@torch.no_grad()
def arc_ds_ema_fast(ds: torch.Tensor, alpha: float = 0.4) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused O(T) scalar EMA + cumulative arc-length over (B, T) tensor."""
    ds_c = ds.contiguous()
    B, T = ds_c.shape
    ds_ema = torch.empty_like(ds_c, dtype=torch.float32)
    s_arc = torch.empty_like(ds_c, dtype=torch.float32)
    block_b = 32
    _arc_ds_ema_kernel[(triton.cdiv(B, block_b),)](
        ds_c, ds_ema, s_arc, B, T, float(alpha),
        BLOCK_B=block_b, num_warps=1,
    )
    return ds_ema, s_arc


@torch.no_grad()
def arc_ema_inclusive_fast(
    x_seq: torch.Tensor,
    ds: torch.Tensor,
    scales: tuple[float, ...],
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Fused O(T) multi-scale inclusive normalized EMA with zero (B, T, T) allocation."""
    x_c = x_seq.contiguous()
    ds_c = ds.contiguous()
    B, T, D = x_c.shape
    S = len(scales)
    alphas_t = torch.tensor([1.0 / float(l) for l in scales], device=x_c.device, dtype=torch.float32)
    out = torch.empty((S, B, T, D), device=x_c.device, dtype=torch.float32)
    raw_last = torch.empty((B, S, D), device=x_c.device, dtype=torch.float32)
    _arc_ema_inclusive_kernel[(B, S)](
        x_c, ds_c, alphas_t, out, raw_last,
        B, T, D, S,
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=4,
    )
    return [out[i] for i in range(S)], raw_last


@torch.no_grad()
def flash_lse(
    H_bf: torch.Tensor,
    V_bf: torch.Tensor,
    bias: torch.Tensor,
    scale: float = 1.0,
    bias_scale: float = 1.0,
    bm: int = 64,
    bn: int = 64,
    num_warps: int = 4,
    num_stages: int = 1,
) -> torch.Tensor:
    """Exact natural-log logsumexp(scale * H @ V.T + bias_scale * bias) without materializing (M, V)."""
    M, D = H_bf.shape
    V = V_bf.shape[0]
    block_d = triton.next_power_of_2(D)
    lse = torch.empty((M,), device=H_bf.device, dtype=torch.float32)
    _flash_lse_kernel[(triton.cdiv(M, bm),)](
        H_bf.contiguous(), V_bf.contiguous(), bias.contiguous(), lse,
        M, V, D, float(scale) * LOG2E, float(bias_scale) * LOG2E,
        EVEN_VD=(V % bn == 0) and (D == block_d),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=block_d,
        num_warps=num_warps, num_stages=num_stages,
    )
    return lse


@torch.no_grad()
def flash_1feat_eval(
    h_bf: torch.Tensor,
    V_bf: torch.Tensor,
    log_pi: torch.Tensor,
    ell_y: torch.Tensor,
    b_y: torch.Tensor,
    a: float,
    need_gh: bool = False,
    bm: int = 64,
    bn: int = 64,
    num_warps: int = 4,
    num_stages: int = 1,
) -> tuple[float, torch.Tensor | None, torch.Tensor | None]:
    """Exact 1-feature CE (and Newton grad/hessian) over (M, V) without materializing logits/probs."""
    M, D = h_bf.shape
    V = V_bf.shape[0]
    dev = h_bf.device
    block_d = triton.next_power_of_2(D)
    lse = torch.empty((M,), device=dev, dtype=torch.float32)
    mu = torch.empty((M,), device=dev, dtype=torch.float32) if need_gh else lse
    var = torch.empty((M,), device=dev, dtype=torch.float32) if need_gh else lse
    _flash_1feat_eval_kernel[(triton.cdiv(M, bm),)](
        h_bf, V_bf, log_pi, lse, mu, var,
        M, V, D, float(a) * LOG2E,
        NEED_GH=need_gh,
        EVEN_VD=(V % bn == 0) and (D == block_d),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=block_d,
        num_warps=num_warps, num_stages=num_stages,
    )
    n = float(M)
    ce = float((lse.double() - (float(a) * ell_y.double() + b_y.double())).sum().item()) / n
    if not need_gh:
        return ce, None, None
    g = float((mu.double() - ell_y.double()).sum().item()) / n
    h = float(var.double().sum().item()) / n
    return (
        ce,
        torch.tensor([g], device=dev, dtype=torch.float64),
        torch.tensor([[h]], device=dev, dtype=torch.float64),
    )


if HAS_TRITON:
    # -----------------------------------------------------------------------
    # Boost Acceleration Kernels (Fused Bias-Softmax, Grouped Jac, Triu Add)
    # -----------------------------------------------------------------------

    @triton.jit
    def _bias_softmax_bf16_inplace_kernel(
        L_ptr, bias_ptr,
        V, stride_m,
        BLOCK_V: tl.constexpr,
        LOG2E_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr = L_ptr + row * stride_m

        m_i = float("-inf")
        l_i = 0.0
        for v0 in range(0, V, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            b = tl.load(bias_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            s = (x + b) * LOG2E_C
            s = tl.where(v_mask, s, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(s, axis=0))
            l_i = l_i * tl.exp2(m_i - m_ij) + tl.sum(tl.exp2(s - m_ij), axis=0)
            m_i = m_ij

        inv_l = 1.0 / l_i
        for v0 in range(0, V, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            b = tl.load(bias_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            p = tl.exp2((x + b) * LOG2E_C - m_i) * inv_l
            tl.store(row_ptr + v_offs, p.to(tl.bfloat16), mask=v_mask)


    @triton.jit
    def _grouped_jac_delta_kernel(
        x_ptr, mu_ptr, J_ptr, order_ptr, w_ptr, starts_ptr, counts_ptr, tmp_ptr,
        d_t, d_o, M_top, stride_jk,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_O: tl.constexpr,
    ):
        k = tl.program_id(0).to(tl.int64)
        pid_o = tl.program_id(1).to(tl.int64)
        cnt_k = tl.load(counts_ptr + k).to(tl.int32)
        if cnt_k == 0:
            return
        start_k = tl.load(starts_ptr + k).to(tl.int64)

        o_offs = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        o_mask = o_offs < d_o
        d_ar = tl.arange(0, BLOCK_D)
        m_ar = tl.arange(0, BLOCK_M)

        J_k_base = J_ptr + k * stride_jk
        mu_k_base = mu_ptr + k * d_t

        for m0 in range(0, cnt_k, BLOCK_M):
            m_pos = m0 + m_ar
            m_mask = m_pos < cnt_k
            orig_idx = tl.load(order_ptr + start_k + m_pos, mask=m_mask, other=0).to(tl.int64)
            n_idx = orig_idx // M_top
            w_val = tl.load(w_ptr + orig_idx, mask=m_mask, other=0.0).to(tl.float32)

            acc = tl.zeros((BLOCK_M, BLOCK_O), dtype=tl.float32)
            for d0 in range(0, d_t, BLOCK_D):
                d_offs = d0 + d_ar
                d_mask = d_offs < d_t
                x_tile = tl.load(
                    x_ptr + n_idx[:, None] * d_t + d_offs[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                mu_vec = tl.load(mu_k_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dx_bf = (x_tile - mu_vec[None, :]).to(tl.bfloat16)
                j_tile = tl.load(
                    J_k_base + d_offs[:, None] * d_o + o_offs[None, :],
                    mask=d_mask[:, None] & o_mask[None, :],
                    other=0.0,
                )
                acc = tl.dot(dx_bf, j_tile, acc)

            tl.store(
                tmp_ptr + orig_idx[:, None] * d_o + o_offs[None, :],
                acc * w_val[:, None],
                mask=m_mask[:, None] & o_mask[None, :],
            )


    @triton.jit
    def _scatter_triu_add_kernel(
        tt_ptr, triu_flat_ptr, ks_ptr, sum_tt_ptr,
        d2, triu_len,
        BLOCK_T: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < triu_len
        k = tl.load(ks_ptr + g).to(tl.int64)
        flat_idx = tl.load(triu_flat_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        val = tl.load(tt_ptr + g * d2 + flat_idx, mask=t_mask, other=0.0).to(tl.float32)
        dst_ptr = sum_tt_ptr + k * triu_len + t_offs
        cur = tl.load(dst_ptr, mask=t_mask, other=0.0)
        tl.store(dst_ptr, cur + val, mask=t_mask)


@torch.no_grad()
def bias_softmax_bf16_inplace(L_bf: torch.Tensor, bias_f: torch.Tensor) -> torch.Tensor:
    """In-place fp32-accumulated softmax(L_bf.float() + bias_f) -> L_bf with zero (M, V) fp32 alloc."""
    M, V = L_bf.shape
    _bias_softmax_bf16_inplace_kernel[(M,)](
        L_bf, bias_f,
        V, L_bf.stride(0),
        BLOCK_V=2048,
        LOG2E_C=LOG2E,
        num_warps=8,
    )
    return L_bf


@torch.no_grad()
def grouped_jac_delta(
    J_bf: torch.Tensor,
    mu_bf: torch.Tensor,
    w_m: torch.Tensor,
    idx_m: torch.Tensor,
    x_tan: torch.Tensor,
) -> torch.Tensor:
    """Cluster-grouped Triton ((x_tan - mu[k]) @ J[k]) weighted sum without gathering J[idx_m]."""
    N, M_top = idx_m.shape
    K, d_t, d_o = J_bf.shape
    dev = x_tan.device
    if N == 0 or M_top == 0:
        return torch.zeros((N, d_o), device=dev, dtype=torch.float32)

    x_bf = x_tan.contiguous() if x_tan.dtype == torch.bfloat16 else x_tan.bfloat16().contiguous()
    mu_c = mu_bf.contiguous()
    J_c = J_bf.contiguous()
    w_flat = w_m.float().reshape(-1).contiguous()
    k_flat = idx_m.reshape(-1)
    order = torch.argsort(k_flat)
    counts = torch.bincount(k_flat[order], minlength=K)
    starts = torch.cumsum(counts, dim=0) - counts
    tmp_f = torch.empty((N * M_top, d_o), device=dev, dtype=torch.float32)

    block_m = 32 if (N * M_top) >= 24 * K else 16
    block_d = 64
    block_o = 64
    _grouped_jac_delta_kernel[(K, triton.cdiv(d_o, block_o))](
        x_bf, mu_c, J_c, order, w_flat, starts, counts, tmp_f,
        d_t, d_o, M_top, d_t * d_o,
        BLOCK_M=block_m, BLOCK_D=block_d, BLOCK_O=block_o,
        num_warps=4, num_stages=2,
    )
    return tmp_f.view(N, M_top, d_o).sum(dim=1)


@torch.no_grad()
def scatter_triu_add(
    sum_tt: torch.Tensor,
    ks_sub: torch.Tensor,
    tt_blk: torch.Tensor,
    triu_flat: torch.Tensor,
):
    """Fused upper-triangle add into sum_tt[ks_sub] (requires distinct cluster ids in ks_sub)."""
    G, d_tan, _ = tt_blk.shape
    triu_len = triu_flat.numel()
    block_t = 1024
    _scatter_triu_add_kernel[(G, triton.cdiv(triu_len, block_t))](
        tt_blk.contiguous(), triu_flat.contiguous(), ks_sub.contiguous(), sum_tt,
        d_tan * d_tan, triu_len,
        BLOCK_T=block_t, num_warps=4,
    )


if HAS_TRITON:
    @triton.jit
    def _weighted_gather_sum_kernel(
        W_ptr, w_ptr, idx_ptr, out_ptr,
        D,
        M_TOP: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        base = n * M_TOP
        for j in tl.static_range(M_TOP):
            k = tl.load(idx_ptr + base + j).to(tl.int64)
            wj = tl.load(w_ptr + base + j).to(tl.float32)
            v = tl.load(W_ptr + k * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            acc += wj * v
        tl.store(out_ptr + n * D + d_offs, acc, mask=d_mask)


    @triton.jit
    def _pack_relu_rff_bf16_kernel(
        x_ptr, raw_nl_ptr, out_ptr,
        d_lin, d_nl, stride_out,
        s_lin: tl.constexpr,
        s_nl: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_NL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * d_lin
        out_row = out_ptr + row * stride_out
        for l0 in range(0, d_lin, BLOCK_L):
            l_offs = l0 + tl.arange(0, BLOCK_L)
            l_mask = l_offs < d_lin
            xv = tl.load(x_row + l_offs, mask=l_mask, other=0.0).to(tl.float32)
            tl.store(out_row + l_offs, (xv * s_lin).to(tl.bfloat16), mask=l_mask)

        nl_offs = tl.arange(0, BLOCK_NL)
        nl_mask = nl_offs < d_nl
        nl_val = tl.load(raw_nl_ptr + row * d_nl + nl_offs, mask=nl_mask, other=0.0).to(tl.float32)
        nl_val = tl.where(nl_mask & (nl_val > 0.0), nl_val, 0.0)
        sq = tl.sum(nl_val * nl_val, axis=0)
        inv_n = tl.rsqrt(tl.maximum(sq, 1e-24)) * s_nl
        tl.store(out_row + d_lin + nl_offs, (nl_val * inv_n).to(tl.bfloat16), mask=nl_mask)


@torch.no_grad()
def weighted_gather_sum(
    W_bf: torch.Tensor,
    w_m: torch.Tensor,
    idx_m: torch.Tensor,
) -> torch.Tensor:
    """Computes (w_m.unsqueeze(2) * W_bf[idx_m].float()).sum(dim=1) without (N, M, D) temp allocs."""
    N, M_top = idx_m.shape
    D = W_bf.shape[1]
    out = torch.empty((N, D), device=W_bf.device, dtype=torch.float32)
    block_d = 256 if D >= 256 else triton.next_power_of_2(D)
    _weighted_gather_sum_kernel[(N, triton.cdiv(D, block_d))](
        W_bf.contiguous(), w_m.float().contiguous(), idx_m.contiguous(), out,
        D,
        M_TOP=M_top,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


@torch.no_grad()
def pack_relu_rff_bf16(
    x_in_bf: torch.Tensor,
    raw_nl_bf: torch.Tensor,
    s_lin: float = 0.8660254037844386,
    s_nl: float = 0.5,
) -> torch.Tensor:
    """Fused cat([s_lin * x_in_bf, s_nl * normalize(relu(raw_nl_bf))], dim=-1) in bf16."""
    N, d_lin = x_in_bf.shape
    d_nl = raw_nl_bf.shape[1]
    stride_out = d_lin + d_nl
    out = torch.empty((N, stride_out), device=x_in_bf.device, dtype=torch.bfloat16)
    block_nl = max(64, triton.next_power_of_2(d_nl))
    num_warps = 8 if block_nl >= 1024 else 4
    _pack_relu_rff_bf16_kernel[(N,)](
        x_in_bf.contiguous(), raw_nl_bf.contiguous(), out,
        d_lin, d_nl, stride_out,
        s_lin=float(s_lin),
        s_nl=float(s_nl),
        BLOCK_L=1024,
        BLOCK_NL=block_nl,
        num_warps=num_warps,
    )
    return out


if HAS_TRITON:
    @triton.jit
    def _weighted_gram_kernel(
        L_ptr, p_ptr, out_ptr,
        n_f, M_tot, stride_f, chunk_e,
        BLOCK_F: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        e_start = pid * chunk_e
        e_end = tl.minimum(M_tot, e_start + chunk_e)

        f_offs = tl.arange(0, BLOCK_F)
        f_mask = f_offs < n_f
        e_ar = tl.arange(0, BLOCK_E)
        acc = tl.zeros((BLOCK_F, BLOCK_F), dtype=tl.float32)

        for e0 in range(e_start, e_end, BLOCK_E):
            e_offs = e0 + e_ar
            e_mask = e_offs < e_end
            p = tl.load(p_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            L_bf = tl.load(
                L_ptr + f_offs.to(tl.int64)[:, None] * stride_f + e_offs.to(tl.int64)[None, :],
                mask=f_mask[:, None] & e_mask[None, :],
                other=0.0,
            )
            Lp_bf = (L_bf.to(tl.float32) * p[None, :]).to(tl.bfloat16)
            acc = tl.dot(Lp_bf, tl.trans(L_bf), acc)

        out_offs = (pid * BLOCK_F * BLOCK_F) + f_offs[:, None] * BLOCK_F + f_offs[None, :]
        tl.store(out_ptr + out_offs, acc)


    @triton.jit
    def _fused_nfeat_ce_bf16_kernel(
        L_ptr, base_ptr, bias_ptr, w_ptr, y_ptr, ce_ptr,
        n_f, V, stride_f,
        HAS_BASE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        LOG2E_C: tl.constexpr,
        LN2_C: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        row_off = b * V
        base_row_ptr = base_ptr + row_off
        L_row_ptr = L_ptr + row_off

        m_i = float("-inf")
        l_i = 0.0
        for v0 in range(0, V, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            if HAS_BASE:
                z = tl.load(base_row_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            else:
                z = tl.zeros((BLOCK_V,), dtype=tl.float32)
            if HAS_BIAS:
                z += tl.load(bias_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            lp_r = L_row_ptr
            for i in range(n_f):
                wi = tl.load(w_ptr + i).to(tl.float32)
                if wi != 0.0:
                    li = tl.load(lp_r + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                    z += wi * li
                lp_r += stride_f
            z_s = tl.where(v_mask, z * LOG2E_C, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(z_s, axis=0))
            l_i = l_i * tl.exp2(m_i - m_ij) + tl.sum(tl.exp2(z_s - m_ij), axis=0)
            m_i = m_ij

        y_b = tl.load(y_ptr + b).to(tl.int64)
        zy = tl.full((), 0.0, dtype=tl.float32)
        if HAS_BASE:
            zy += tl.load(base_row_ptr + y_b).to(tl.float32)
        if HAS_BIAS:
            zy += tl.load(bias_ptr + y_b).to(tl.float32)
        lp_y = L_row_ptr + y_b
        for i in range(n_f):
            wi = tl.load(w_ptr + i).to(tl.float32)
            if wi != 0.0:
                zy += wi * tl.load(lp_y).to(tl.float32)
            lp_y += stride_f
        tl.store(ce_ptr + b, (m_i + tl.log2(l_i)) * LN2_C - zy)


    @triton.jit
    def _fused_nfeat_gh_1to4_kernel(
        L_ptr, base_ptr, bias_ptr, w_ptr, y_ptr, ce_ptr, mu_ptr, gy_ptr, H_ptr,
        V, stride_f,
        N_F: tl.constexpr,
        HAS_BASE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        LOG2E_C: tl.constexpr,
        LN2_C: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        row_off = b * V
        base_row_ptr = base_ptr + row_off
        l0_ptr = L_ptr + row_off
        l1_ptr = l0_ptr + stride_f
        l2_ptr = l1_ptr + stride_f
        l3_ptr = l2_ptr + stride_f

        w0 = tl.load(w_ptr + 0).to(tl.float32)
        w1 = tl.load(w_ptr + 1).to(tl.float32) if N_F >= 2 else 0.0
        w2 = tl.load(w_ptr + 2).to(tl.float32) if N_F >= 3 else 0.0
        w3 = tl.load(w_ptr + 3).to(tl.float32) if N_F >= 4 else 0.0

        # Pass 1: pure 1D online LSE (skips zero-weight features)
        m_i = float("-inf")
        l_i = 0.0
        for v0 in range(0, V, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            if HAS_BASE:
                z = tl.load(base_row_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            else:
                z = tl.zeros((BLOCK_V,), dtype=tl.float32)
            if HAS_BIAS:
                z += tl.load(bias_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            if w0 != 0.0:
                z += w0 * tl.load(l0_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            if N_F >= 2:
                if w1 != 0.0:
                    z += w1 * tl.load(l1_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            if N_F >= 3:
                if w2 != 0.0:
                    z += w2 * tl.load(l2_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            if N_F >= 4:
                if w3 != 0.0:
                    z += w3 * tl.load(l3_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            z_s = tl.where(v_mask, z * LOG2E_C, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(z_s, axis=0))
            l_i = l_i * tl.exp2(m_i - m_ij) + tl.sum(tl.exp2(z_s - m_ij), axis=0)
            m_i = m_ij

        inv_l = 1.0 / l_i
        y_b = tl.load(y_ptr + b).to(tl.int64)
        zy = tl.full((), 0.0, dtype=tl.float32)
        if HAS_BASE:
            zy += tl.load(base_row_ptr + y_b).to(tl.float32)
        if HAS_BIAS:
            zy += tl.load(bias_ptr + y_b).to(tl.float32)
        gy_row = gy_ptr + b * N_F
        ly0 = tl.load(l0_ptr + y_b).to(tl.float32)
        zy += w0 * ly0
        tl.store(gy_row + 0, ly0)
        if N_F >= 2:
            ly1 = tl.load(l1_ptr + y_b).to(tl.float32)
            zy += w1 * ly1
            tl.store(gy_row + 1, ly1)
        if N_F >= 3:
            ly2 = tl.load(l2_ptr + y_b).to(tl.float32)
            zy += w2 * ly2
            tl.store(gy_row + 2, ly2)
        if N_F >= 4:
            ly3 = tl.load(l3_ptr + y_b).to(tl.float32)
            zy += w3 * ly3
            tl.store(gy_row + 3, ly3)
        tl.store(ce_ptr + b, (m_i + tl.log2(l_i)) * LN2_C - zy)

        # Pass 2: pure 1D vector accumulation (zero inner-loop barriers, zero tl.dot, exact fp32)
        mu0_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        h00_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        if N_F >= 2:
            mu1_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h01_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h11_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        if N_F >= 3:
            mu2_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h02_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h12_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h22_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
        if N_F >= 4:
            mu3_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h03_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h13_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h23_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            h33_v = tl.zeros((BLOCK_V,), dtype=tl.float32)

        for v0 in range(0, V, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            if HAS_BASE:
                z = tl.load(base_row_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            else:
                z = tl.zeros((BLOCK_V,), dtype=tl.float32)
            if HAS_BIAS:
                z += tl.load(bias_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            l0 = tl.load(l0_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            z += w0 * l0
            if N_F >= 2:
                l1 = tl.load(l1_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                z += w1 * l1
            if N_F >= 3:
                l2 = tl.load(l2_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                z += w2 * l2
            if N_F >= 4:
                l3 = tl.load(l3_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                z += w3 * l3

            p = tl.where(v_mask, tl.exp2(z * LOG2E_C - m_i) * inv_l, 0.0)
            pl = p * l0
            mu0_v += pl
            h00_v += pl * l0
            if N_F >= 2:
                pl = p * l1
                mu1_v += pl
                h01_v += pl * l0
                h11_v += pl * l1
            if N_F >= 3:
                pl = p * l2
                mu2_v += pl
                h02_v += pl * l0
                h12_v += pl * l1
                h22_v += pl * l2
            if N_F >= 4:
                pl = p * l3
                mu3_v += pl
                h03_v += pl * l0
                h13_v += pl * l1
                h23_v += pl * l2
                h33_v += pl * l3

        mu_row = mu_ptr + b * N_F
        h_row = H_ptr + b * (N_F * N_F)
        tl.store(mu_row + 0, tl.sum(mu0_v, axis=0))
        tl.store(h_row + 0, tl.sum(h00_v, axis=0))
        if N_F >= 2:
            tl.store(mu_row + 1, tl.sum(mu1_v, axis=0))
            s01 = tl.sum(h01_v, axis=0)
            tl.store(h_row + 1, s01)
            tl.store(h_row + N_F + 0, s01)
            tl.store(h_row + N_F + 1, tl.sum(h11_v, axis=0))
        if N_F >= 3:
            tl.store(mu_row + 2, tl.sum(mu2_v, axis=0))
            s02 = tl.sum(h02_v, axis=0)
            s12 = tl.sum(h12_v, axis=0)
            tl.store(h_row + 2, s02)
            tl.store(h_row + 2 * N_F + 0, s02)
            tl.store(h_row + N_F + 2, s12)
            tl.store(h_row + 2 * N_F + 1, s12)
            tl.store(h_row + 2 * N_F + 2, tl.sum(h22_v, axis=0))
        if N_F >= 4:
            tl.store(mu_row + 3, tl.sum(mu3_v, axis=0))
            s03 = tl.sum(h03_v, axis=0)
            s13 = tl.sum(h13_v, axis=0)
            s23 = tl.sum(h23_v, axis=0)
            tl.store(h_row + 3, s03)
            tl.store(h_row + 3 * N_F + 0, s03)
            tl.store(h_row + N_F + 3, s13)
            tl.store(h_row + 3 * N_F + 1, s13)
            tl.store(h_row + 2 * N_F + 3, s23)
            tl.store(h_row + 3 * N_F + 2, s23)
            tl.store(h_row + 3 * N_F + 3, tl.sum(h33_v, axis=0))


    @triton.jit
    def _fused_nfeat_gh_kernel(
        L_ptr, base_ptr, bias_ptr, w_ptr, y_ptr, ce_ptr, mu_ptr, gy_ptr, H_ptr,
        n_f, V, stride_f,
        HAS_BASE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        LOG2E_C: tl.constexpr,
        LN2_C: tl.constexpr,
        BLOCK_V1: tl.constexpr,
        BLOCK_V2: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        row_off = b * V
        base_row_ptr = base_ptr + row_off
        L_row_ptr = L_ptr + row_off

        # Pass 1: online LSE with 1D coalesced reads (skips zero-weight features)
        m_i = float("-inf")
        l_i = 0.0
        for v0 in range(0, V, BLOCK_V1):
            v_offs = v0 + tl.arange(0, BLOCK_V1)
            v_mask = v_offs < V
            if HAS_BASE:
                z = tl.load(base_row_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            else:
                z = tl.zeros((BLOCK_V1,), dtype=tl.float32)
            if HAS_BIAS:
                z += tl.load(bias_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            lp_r = L_row_ptr
            for i in range(n_f):
                wi = tl.load(w_ptr + i).to(tl.float32)
                if wi != 0.0:
                    li = tl.load(lp_r + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                    z += wi * li
                lp_r += stride_f
            z_s = tl.where(v_mask, z * LOG2E_C, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(z_s, axis=0))
            l_i = l_i * tl.exp2(m_i - m_ij) + tl.sum(tl.exp2(z_s - m_ij), axis=0)
            m_i = m_ij

        inv_l = 1.0 / l_i
        y_b = tl.load(y_ptr + b).to(tl.int64)
        zy = tl.full((), 0.0, dtype=tl.float32)
        if HAS_BASE:
            zy += tl.load(base_row_ptr + y_b).to(tl.float32)
        if HAS_BIAS:
            zy += tl.load(bias_ptr + y_b).to(tl.float32)
        gy_row = gy_ptr + b * n_f
        lp_y = L_row_ptr + y_b
        for i in range(n_f):
            ly_i = tl.load(lp_y).to(tl.float32)
            wi = tl.load(w_ptr + i).to(tl.float32)
            zy += wi * ly_i
            tl.store(gy_row + i, ly_i)
            lp_y += stride_f
        tl.store(ce_ptr + b, (m_i + tl.log2(l_i)) * LN2_C - zy)

        # Pass 2: fused E_p[L] and bf16-tensor-core E_p[L L^T] (fp32 accumulator, zero fp32 logits/p alloc)
        f_offs = tl.arange(0, BLOCK_F)
        f_mask = f_offs < n_f
        w_vec = tl.load(w_ptr + f_offs, mask=f_mask, other=0.0).to(tl.float32)
        f_ptrs_base = L_row_ptr + f_offs.to(tl.int64)[:, None] * stride_f
        mu_acc = tl.zeros((BLOCK_F,), dtype=tl.float32)
        h_acc = tl.zeros((BLOCK_F, BLOCK_F), dtype=tl.float32)

        for v0 in range(0, V, BLOCK_V2):
            v_offs = v0 + tl.arange(0, BLOCK_V2)
            v_mask = v_offs < V
            L_bf = tl.load(
                f_ptrs_base + v_offs[None, :],
                mask=f_mask[:, None] & v_mask[None, :],
                other=0.0,
            )
            L_f = L_bf.to(tl.float32)
            if HAS_BASE:
                z = tl.load(base_row_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            else:
                z = tl.zeros((BLOCK_V2,), dtype=tl.float32)
            if HAS_BIAS:
                z += tl.load(bias_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)
            z += tl.sum(L_f * w_vec[:, None], axis=0)
            p = tl.where(v_mask, tl.exp2(z * LOG2E_C - m_i) * inv_l, 0.0)
            Lp = L_f * p[None, :]
            mu_acc += tl.sum(Lp, axis=1)
            h_acc = tl.dot(Lp.to(tl.bfloat16), tl.trans(L_bf), h_acc)

        tl.store(mu_ptr + b * n_f + f_offs, mu_acc, mask=f_mask)
        h_out = H_ptr + b * n_f * n_f + f_offs[:, None] * n_f + f_offs[None, :]
        tl.store(h_out, h_acc, mask=f_mask[:, None] & f_mask[None, :])


@torch.no_grad()
def weighted_gram_bf16(L_cur: torch.Tensor, p_fp32: torch.Tensor, n_ctas: int = 112) -> torch.Tensor:
    """TF32-tensor-core / fp32-accumulated sum_{b,v} p[b,v] * L[i,b,v] * L[j,b,v] in one DRAM pass.

    Supports L_cur shape (n_f, b_len, V) where each L_cur[i] is contiguous (even if stride(0) > b_len*V).
    """
    n_f, b_len, V = L_cur.shape
    M_tot = b_len * V
    if n_f == 0 or M_tot == 0:
        return torch.zeros((n_f, n_f), device=L_cur.device, dtype=torch.float64)
    block_f = max(16, triton.next_power_of_2(n_f))
    block_e = 128
    chunk_e = max(block_e, triton.cdiv(triton.cdiv(M_tot, n_ctas), block_e) * block_e)
    eff_ctas = triton.cdiv(M_tot, chunk_e)
    out_part = torch.empty((eff_ctas, block_f, block_f), device=L_cur.device, dtype=torch.float32)
    _weighted_gram_kernel[(eff_ctas,)](
        L_cur, p_fp32.contiguous(), out_part,
        n_f, M_tot, L_cur.stride(0), chunk_e,
        BLOCK_F=block_f,
        BLOCK_E=block_e,
        num_warps=4,
        num_stages=2,
    )
    return out_part.sum(dim=0, dtype=torch.float64)[:n_f, :n_f]


@torch.no_grad()
def fused_nfeat_ce_bf16(
    L_cur: torch.Tensor | None,
    base_bf: torch.Tensor | None,
    bias_f: torch.Tensor | None,
    w_f: torch.Tensor | None,
    y_sub: torch.Tensor,
) -> torch.Tensor:
    """1-pass exact CE over bf16 (n_f, b_len, V) + optional bf16 base + fp32 bias with zero (b_len, V) fp32 alloc."""
    b_len = y_sub.shape[0]
    dev = y_sub.device
    has_base = base_bf is not None
    has_bias = bias_f is not None
    if L_cur is not None and L_cur.shape[0] > 0:
        n_f, _, V = L_cur.shape
        stride_f = L_cur.stride(0)
        L_arg = L_cur
        w_arg = w_f.contiguous()
    else:
        n_f = 0
        stride_f = 0
        V = base_bf.shape[1] if has_base else bias_f.shape[0]
        L_arg = base_bf if has_base else bias_f
        w_arg = bias_f if has_bias else (base_bf if has_base else y_sub)
    ce_out = torch.empty((b_len,), device=dev, dtype=torch.float32)
    _fused_nfeat_ce_bf16_kernel[(b_len,)](
        L_arg,
        base_bf if has_base else L_arg,
        bias_f if has_bias else y_sub,
        w_arg,
        y_sub.contiguous(),
        ce_out,
        n_f, V, stride_f,
        HAS_BASE=has_base,
        HAS_BIAS=has_bias,
        LOG2E_C=LOG2E,
        LN2_C=LN2,
        BLOCK_V=2048,
        num_warps=8,
    )
    return ce_out


@torch.no_grad()
def fused_nfeat_gh(
    L_cur: torch.Tensor,
    base_bf: torch.Tensor | None,
    bias_f: torch.Tensor | None,
    w_f: torch.Tensor,
    y_sub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-pass fused CE + mu(grad) + gy + TF32 E_p[L L^T] over bf16 (n_f, b_len, V) with zero fp32 logits/p alloc."""
    n_f, b_len, V = L_cur.shape
    dev = L_cur.device
    has_base = base_bf is not None
    has_bias = bias_f is not None
    ce_out = torch.empty((b_len,), device=dev, dtype=torch.float32)
    mu_out = torch.empty((b_len, n_f), device=dev, dtype=torch.float32)
    gy_out = torch.empty((b_len, n_f), device=dev, dtype=torch.float32)
    H_out = torch.empty((b_len, n_f, n_f), device=dev, dtype=torch.float32)
    if 1 <= n_f <= 4:
        _fused_nfeat_gh_1to4_kernel[(b_len,)](
            L_cur,
            base_bf if has_base else L_cur,
            bias_f if has_bias else y_sub,
            w_f.contiguous(),
            y_sub.contiguous(),
            ce_out, mu_out, gy_out, H_out,
            V, L_cur.stride(0),
            N_F=n_f,
            HAS_BASE=has_base,
            HAS_BIAS=has_bias,
            LOG2E_C=LOG2E,
            LN2_C=LN2,
            BLOCK_V=512 if n_f == 4 else 1024,
            num_warps=8,
        )
        return ce_out, mu_out, gy_out, H_out
    block_f = max(16, triton.next_power_of_2(n_f))
    _fused_nfeat_gh_kernel[(b_len,)](
        L_cur,
        base_bf if has_base else L_cur,
        bias_f if has_bias else y_sub,
        w_f.contiguous(),
        y_sub.contiguous(),
        ce_out, mu_out, gy_out, H_out,
        n_f, V, L_cur.stride(0),
        HAS_BASE=has_base,
        HAS_BIAS=has_bias,
        LOG2E_C=LOG2E,
        LN2_C=LN2,
        BLOCK_V1=1024,
        BLOCK_V2=128,
        BLOCK_F=block_f,
        num_warps=4,
        num_stages=2,
    )
    return ce_out, mu_out, gy_out, H_out