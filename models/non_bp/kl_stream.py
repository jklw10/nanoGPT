# models/non_bp/kl_stream.py
"""
Streaming Tikhonov-Fisher KL basis refiner (Hybrid exact top-K head + tail IS-SNIS).

Uses O(T) Triton arc-length EMA + Flash online-softmax hybrid kernel, dual Fisher
whitening (C_h^-1 on dV, C_r^-1 on dU), internal zeroing (zlp), sequential
non-repeating train.bin memmap streaming, and a disjoint train-tail line search.

Usage:
    # 1) Throughput + exact fp32 baseline parity check
    python -m models.non_bp.kl_stream --bench

    # 2) Scaling curve (0M -> 10M -> 20M -> 40M -> 80M fresh tokens)
    python -m models.non_bp.kl_stream --pass-tokens 10000000 --snaps 1,2,4,8

    # 3) Save snapshots
    python -m models.non_bp.kl_stream --pass-tokens 50000000 --snaps 2,8 --save-dir data/SPPMI/kl_hybrid
"""
import argparse
from dataclasses import replace
from functools import partial
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import triton
import triton.language as tl

import parts.utils as utils
from models.non_bp.archelpers import (
    _fast_1feat_eval,
    _newton_calib_features,
    _surprisal_beta,
)
from models.non_bp.backbone import NonBPConfig
from models.non_bp.triton_utils import (
    HAS_TRITON,
    LOG2E as _LOG2E,
    _arc_bwd_ema_kernel,
    _arc_fwd_ema_kernel,
    _flash_hybrid_fwd_kernel,
    _flash_is_bwd_kernel,
    arc_fwd_ema_beta,
    flash_1feat_eval,
)


def _fmt_sec(sec: float) -> str:
    if sec < 60.0:
        return f"{sec:.1f}s"
    if sec < 3600.0:
        return f"{int(sec // 60)}m{int(sec % 60):02d}s"
    return f"{sec / 3600.0:.2f}h"


def _cosine_anisotropy_exact(X: torch.Tensor) -> float:
    Xn = F.normalize(X, dim=-1, eps=1e-12)
    v = float(Xn.shape[0])
    s_vec = Xn.sum(dim=0)
    return float(((s_vec * s_vec).sum().item() - v) / max(1.0, v * (v - 1.0)))


def _effective_rank(X: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(Xc, full_matrices=False)
    eigs = (S * S).clamp(min=1e-12)
    p = eigs / eigs.sum()
    return float(math.exp(-(p * torch.log(p)).sum().item()))


@torch.no_grad()
def _hypersphere_fixed_point_center(X: torch.Tensor, max_iter: int = 16, eps: float = 1e-12) -> torch.Tensor:
    target = 1.0 / float(X.shape[0])
    Xn = F.normalize(X - X.mean(dim=0, keepdim=True), dim=-1, eps=eps)
    for _ in range(max_iter):
        mu = Xn.mean(dim=0, keepdim=True)
        if float((mu * mu).sum().item()) <= target:
            break
        Xn = F.normalize(Xn - mu, dim=-1, eps=eps)
    return Xn


@torch.no_grad()
def _hypersphere_fixed_point_center_masked(
    X: torch.Tensor, mask: torch.Tensor | None, max_iter: int = 12, eps: float = 1e-12
) -> torch.Tensor:
    if mask is None or bool(mask.all().item()):
        return _hypersphere_fixed_point_center(X, max_iter=max_iter, eps=eps)
    n_act = int(mask.sum().item())
    if n_act <= 1:
        return X
    target = 1.0 / float(n_act)
    Xa = X[mask]
    Xa = F.normalize(Xa - Xa.mean(dim=0, keepdim=True), dim=-1, eps=eps)
    for _ in range(max_iter):
        mu = Xa.mean(dim=0, keepdim=True)
        if float((mu * mu).sum().item()) <= target:
            break
        Xa = F.normalize(Xa - mu, dim=-1, eps=eps)
    out = X.clone()
    out[mask] = Xa
    return out


# ---------------------------------------------------------------------------
# Fast Streaming Memmap Reader & Unigram Counter
# ---------------------------------------------------------------------------

def _open_train_memmap(dataset: str) -> np.memmap:
    return np.memmap(os.path.join("data", dataset, "train.bin"), dtype=np.uint16, mode="r")


@torch.no_grad()
def _compute_uni_from_memmap(
    mm: np.memmap, V_sz: int, n_tokens: int, dev: torch.device, chunk_toks: int = 16_777_216
) -> tuple[torch.Tensor, torch.Tensor]:
    t0 = time.perf_counter()
    n_use = len(mm) if n_tokens <= 0 else min(int(n_tokens), len(mm))
    cnt = torch.zeros((V_sz,), device=dev, dtype=torch.int64)
    for off in range(0, n_use, chunk_toks):
        end = min(n_use, off + chunk_toks)
        arr = np.array(mm[off:end], dtype=np.int32)
        t = torch.from_numpy(arr).to(dev, non_blocking=True)
        cnt.add_(torch.bincount(t.long(), minlength=V_sz))
    uni_cnt = cnt.float()
    uni_p = ((uni_cnt + 0.5) / (uni_cnt.sum() + 0.5 * V_sz)).contiguous()
    print(f"[UNI] Counted {n_use / 1e6:.1f}M tokens in {_fmt_sec(time.perf_counter() - t0)} (seen={(uni_cnt > 0).float().mean().item() * 100:.1f}%)", flush=True)
    return uni_cnt, uni_p


# ---------------------------------------------------------------------------
# In-Place Arc-Length Kernel & Preconditioners
# ---------------------------------------------------------------------------

@torch.no_grad()
def _arc_causal_w_bf(
    bx: torch.Tensor,
    uni_p: torch.Tensor,
    alpha: float,
    E_ds: torch.Tensor | None,
    mask_lt: torch.Tensor,
) -> torch.Tensor:
    beta = _surprisal_beta(bx, uni_p).clamp_(min=0.05)
    if E_ds is None:
        ds = beta
    else:
        e_seq = E_ds[bx]
        de = e_seq[:, 1:] - e_seq[:, :-1]
        ds_geo = de.norm(dim=-1).mul_(1.0 / math.sqrt(2.0)).clamp_(min=1e-4)
        ds = torch.empty_like(beta)
        ds[:, 0] = beta[:, 0].clamp(min=0.10)
        ds[:, 1:] = (ds_geo * beta[:, 1:]).clamp_(min=1e-4)
    s_c = torch.cumsum(ds, dim=1)
    D = (s_c.unsqueeze(2) - s_c.unsqueeze(1)).clamp_(min=0.0)
    D.mul_(-alpha).masked_fill_(~mask_lt.unsqueeze(0), -1e4).exp_()
    D.mul_((1.0 - torch.exp(-alpha * ds)).unsqueeze(1))
    return D.bfloat16()


@torch.no_grad()
def _arc_fwd_ema_fast(
    bx: torch.Tensor,
    U_bf: torch.Tensor,
    uni_p: torch.Tensor,
    alpha: float,
    h_flat_bf: torch.Tensor,
    g_seq: torch.Tensor,
    G_V: torch.Tensor | None = None,
    seen_v: torch.Tensor | None = None,
):
    beta = _surprisal_beta(bx, uni_p).clamp_(min=0.05).contiguous()
    arc_fwd_ema_beta(bx, U_bf, beta, alpha, h_flat_bf, g_seq, G_V=G_V, seen_v=seen_v)


@torch.no_grad()
def _arc_h_seq_fast(bx: torch.Tensor, U_bf: torch.Tensor, uni_p: torch.Tensor, alpha: float, mask_lt: torch.Tensor):
    B, T = bx.shape
    d_dim = U_bf.shape[1]
    h_flat_bf = torch.empty((B * (T - 1), d_dim), device=bx.device, dtype=torch.bfloat16)
    g_seq = torch.empty((B, T), device=bx.device, dtype=torch.float32)
    _arc_fwd_ema_fast(bx, U_bf, uni_p, alpha, h_flat_bf, g_seq)
    h_seq = torch.zeros((B, T, d_dim), device=bx.device, dtype=torch.float32)
    h_seq[:, 1:].copy_(h_flat_bf.view(B, T - 1, d_dim).float())
    return h_seq, g_seq


@torch.no_grad()
def _spd_inv_shrunk(C_raw: torch.Tensor, n_obs: float, damp: float = 0.50) -> tuple[torch.Tensor, float]:
    d = C_raw.shape[0]
    C = (float(d) / max(1.0, n_obs)) * (0.5 * (C_raw + C_raw.T))
    tr_c2 = float((C * C).sum().item())
    tr_c = float(torch.trace(C).item())
    num = (1.0 - 2.0 / d) * tr_c2 + tr_c * tr_c
    den = (n_obs + 1.0 - 2.0 / d) * (tr_c2 - (tr_c * tr_c) / d)
    delta = 0.05 if den <= 1e-12 else max(0.02, min(0.50, num / den))
    C_reg = (1.0 - delta) * C + delta * torch.eye(d, device=C.device, dtype=C.dtype)
    ev, Q = torch.linalg.eigh(C_reg)
    ev_c = ev.clamp(min=0.0) + damp
    C_inv = (Q * ev_c.reciprocal().unsqueeze(0)) @ Q.T
    return 0.5 * (C_inv + C_inv.T), float((ev_c.max() / ev_c.min()).item())


@torch.no_grad()
def _fit_1d_scale(
    h_cal: torch.Tensor,
    V_sem: torch.Tensor,
    log_pi: torch.Tensor,
    y_cal: torch.Tensor,
    a_init: float | None = None,
    chunk: int = 2048,
) -> tuple[float, float]:
    dev = h_cal.device
    warm = (a_init is not None and a_init > 0.0)
    if h_cal.is_cuda and HAS_TRITON and h_cal.shape[1] <= 128:
        h_bf = h_cal.bfloat16().contiguous()
        V_bf = V_sem.bfloat16().contiguous()
        log_pi_f = log_pi.float().contiguous()
        ell_y = (h_bf.float() * V_bf[y_cal].float()).sum(dim=-1)
        b_y = log_pi_f[y_cal]
        ev = lambda w_v, need_gh=False: flash_1feat_eval(
            h_bf, V_bf, log_pi_f, ell_y, b_y, float(w_v[0].item()), need_gh=need_gh
        )
    else:
        ev = partial(
            _fast_1feat_eval, H0_cal=h_cal.bfloat16(), U0_bf=V_sem.bfloat16(),
            base_fn=lambda s, e: log_pi.unsqueeze(0).expand(e - s, -1),
            cal_y=y_cal, N_cal=y_cal.shape[0], dev=dev, chunk=chunk,
        )
    w, ce = _newton_calib_features(
        ev, 1, dev,
        w_init=[float(a_init) if warm else 2.0],
        nonneg=[True],
        steps=6 if warm else 10,
        hi_pos=32.0,
    )
    return float(w[0].item()), float(ce)


# ---------------------------------------------------------------------------
# Gradient Accumulation Kernels (FP32 Baseline Reference + Flash Hybrid)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _accum_batch_fp32_ref(
    bx, U_cur, V_cur, a_cur, log_pi, uni_p, alpha_arc, mask_lt,
    G_U, G_V, H_U, H_V, seen_u, seen_v, C_h, chunk=1024,
):
    B, T = bx.shape
    V_sz, d_dim = V_cur.shape
    W_bf = _arc_causal_w_bf(bx, uni_p, alpha_arc, U_cur.bfloat16(), mask_lt)
    h_raw = torch.bmm(W_bf, U_cur.bfloat16()[bx]).float()
    h_seq = h_raw / h_raw.norm(dim=-1, keepdim=True).clamp(min=0.10)
    y_flat = bx[:, 1:].reshape(-1)
    h_flat = h_seq[:, 1:].reshape(-1, d_dim)
    V_bf = V_cur.bfloat16()
    V_t_bf = V_bf.T.contiguous()
    r_seq = torch.zeros((B, T, d_dim), device=bx.device, dtype=torch.float32)
    r_flat = torch.empty((B * (T - 1), d_dim), device=bx.device, dtype=torch.float32)
    for s in range(0, y_flat.numel(), chunk):
        e = min(y_flat.numel(), s + chunk)
        hs, ys = h_flat[s:e], y_flat[s:e]
        hs_bf = hs.bfloat16()
        if C_h is not None:
            C_h.add_(hs.T @ hs)
        p = F.softmax(a_cur * (hs_bf @ V_t_bf).float() + log_pi.unsqueeze(0), dim=-1)
        p_bf = p.bfloat16()
        r_flat[s:e] = V_cur[ys] - (p_bf @ V_bf).float()
        G_V.index_add_(0, ys, hs)
        G_V.sub_((p_bf.T @ hs_bf).float())
        H_V.add_(p.sum(dim=0))
        seen_v.add_(torch.bincount(ys, minlength=V_sz).float())
    r_seq[:, 1:] = r_flat.view(B, T - 1, d_dim)
    bx_f = bx.reshape(-1)
    G_U.index_add_(0, bx_f, torch.bmm(W_bf.transpose(1, 2), r_seq.bfloat16()).float().reshape(-1, d_dim))
    H_U.index_add_(0, bx_f, W_bf.sum(dim=1, dtype=torch.float32).reshape(-1))
    seen_u.add_(torch.bincount(bx_f, minlength=V_sz).float())


_PROF_STAGES = (
    "beta",
    "arc_fwd",
    "pos_gth",
    "tail_idx",
    "tail_gth",
    "flash_fwd",
    "bwd_head",
    "bwd_tail",
    "cov_Ch",
    "cov_Cr",
    "arc_bwd",
)


@torch.no_grad()
def _accum_batch_hybrid(
    bx, U_bf, V_bf,
    head_ids, V_head_bf, log_pi_head_log2,
    tail_ids, tail_cdf, log_tail_w,
    uni_p, alpha_arc,
    G_U, G_V_out, H_U, H_V_out, seen_u, seen_v, C_h, C_r,
    h_flat_bf, g_seq, lse_buf, r_flat_bf,
    a_cur=10.0, n_neg=2048, chunk=4096,
    split_h=16, bm=64, bn=64, num_warps=4, num_stages=1, use_f16_acc=True, pure_f16_acc=True,
    prof_ev=None,
):
    """Exact top-K_head + tail-only IS-SNIS via O(T) Triton EMA + Flash-Hybrid."""
    B, T = bx.shape
    d_dim = V_bf.shape[1]
    K_h = V_head_bf.shape[0]
    N_b = B * (T - 1)
    y_flat = bx[:, 1:].reshape(-1)
    BLOCK_M, BLOCK_N = bm, bn
    BLOCK_D = triton.next_power_of_2(d_dim)

    if prof_ev is None:
        _arc_fwd_ema_fast(bx, U_bf, uni_p, alpha_arc, h_flat_bf, g_seq, G_V=G_V_out, seen_v=seen_v)
    else:
        prof_ev[0].record()
        beta = _surprisal_beta(bx, uni_p).clamp_(min=0.05).contiguous()
        prof_ev[1].record()
        do_pos = (G_V_out is not None) and (seen_v is not None)
        _arc_fwd_ema_kernel[(B,)](
            bx, U_bf, beta,
            G_V_out if do_pos else beta,
            seen_v if do_pos else beta,
            h_flat_bf, g_seq,
            B, T, d_dim, float(alpha_arc),
            DO_POS_SCATTER=do_pos,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        prof_ev[2].record()
    V_pos_bf = V_bf[y_flat]
    if prof_ev is not None:
        prof_ev[3].record()

    chk_align = max(BLOCK_M, ((chunk + BLOCK_M - 1) // BLOCK_M) * BLOCK_M)
    n_chunks = (N_b + chk_align - 1) // chk_align
    n_tail = tail_ids.numel()

    t_idx = torch.searchsorted(tail_cdf, torch.rand((n_chunks, n_neg), device=bx.device)).clamp_(max=n_tail - 1)
    neg_ids_all = tail_ids[t_idx]
    if prof_ev is not None:
        prof_ev[4].record()
    Vn_tail_all = V_bf[neg_ids_all]
    if prof_ev is not None:
        prof_ev[5].record()
    a_log2e = float(a_cur) * _LOG2E
    log_tail_w_log2 = float(log_tail_w) * _LOG2E

    even_kh = (K_h % BLOCK_N == 0) and (d_dim == BLOCK_D)
    even_kt = (n_neg % BLOCK_N == 0) and (d_dim == BLOCK_D)
    _flash_hybrid_fwd_kernel[(triton.cdiv(chk_align, BLOCK_M), n_chunks)](
        h_flat_bf, V_head_bf, log_pi_head_log2, Vn_tail_all, V_pos_bf, r_flat_bf, lse_buf,
        N_b, K_h, n_neg, d_dim, chk_align, a_log2e, log_tail_w_log2,
        EVEN_KH=even_kh, EVEN_KT=even_kt, USE_F16_ACC=use_f16_acc, PURE_F16_ACC=pure_f16_acc,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        num_warps=num_warps, num_stages=num_stages,
    )
    if prof_ev is not None:
        prof_ev[6].record()
    # Head backward (exact, pinned in L2, split across M to fill all SMs)
    chk_h = max(BLOCK_M, triton.cdiv(N_b, max(1, split_h) * BLOCK_M) * BLOCK_M)
    n_h_chunks = triton.cdiv(N_b, chk_h)
    _flash_is_bwd_kernel[(triton.cdiv(K_h, BLOCK_N), n_h_chunks)](
        h_flat_bf, V_head_bf, head_ids, log_pi_head_log2, lse_buf, G_V_out, H_V_out,
        N_b, K_h, d_dim, chk_h, a_log2e, 0.0,
        IS_CHUNKED=False, HAS_LOG_PI=True, USE_SCALAR_BIAS=False, EVEN_KD=even_kh,
        USE_F16_ACC=use_f16_acc, PURE_F16_ACC=pure_f16_acc,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        num_warps=num_warps, num_stages=num_stages,
    )
    if prof_ev is not None:
        prof_ev[7].record()
    # Tail backward (chunked IS)
    _flash_is_bwd_kernel[(triton.cdiv(n_neg, BLOCK_N), n_chunks)](
        h_flat_bf, Vn_tail_all, neg_ids_all, g_seq, lse_buf, G_V_out, H_V_out,
        N_b, n_neg, d_dim, chk_align, a_log2e, log_tail_w_log2,
        IS_CHUNKED=True, HAS_LOG_PI=False, USE_SCALAR_BIAS=True, EVEN_KD=even_kt,
        USE_F16_ACC=use_f16_acc, PURE_F16_ACC=pure_f16_acc,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        num_warps=num_warps, num_stages=num_stages,
    )
    if prof_ev is not None:
        prof_ev[8].record()

    n_cov = min(8192, N_b)
    if C_h is not None:
        hs_c = h_flat_bf[:n_cov].float()
        C_h.addmm_(hs_c.T, hs_c)
    if prof_ev is not None:
        prof_ev[9].record()
    if C_r is not None:
        rs_c = r_flat_bf[:n_cov].float()
        C_r.addmm_(rs_c.T, rs_c)
    if prof_ev is not None:
        prof_ev[10].record()

    _arc_bwd_ema_kernel[(B,)](
        bx, g_seq, r_flat_bf, G_U, H_U, seen_u,
        B, T, d_dim,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    if prof_ev is not None:
        prof_ev[11].record()


# ---------------------------------------------------------------------------
# Throughput + Gradient Parity Micro-Benchmark
# ---------------------------------------------------------------------------

@triton.jit
def _dot_peak_kernel(
    A_ptr, B_ptr, C_ptr, ITERS,
    F16_OUT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    a = tl.load(A_ptr + tl.arange(0, BM)[:, None] * BK + tl.arange(0, BK)[None, :])
    b = tl.load(B_ptr + tl.arange(0, BN)[:, None] * BK + tl.arange(0, BK)[None, :])
    if F16_OUT:
        acc = tl.zeros((BM, BN), dtype=tl.float16)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(ITERS):
        if F16_OUT:
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float16)
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C_ptr + pid * (BM * BN) + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :], acc.to(tl.float32))


def _ck_stats(ck) -> str:
    n_regs = getattr(ck, "n_regs", "?")
    n_spills = getattr(ck, "n_spills", "?")
    md = getattr(ck, "metadata", None)
    smem = getattr(md, "shared", getattr(ck, "shared", "?"))
    mma_f16 = mma_f32 = mma_bf = 0
    try:
        ptx = ck.asm.get("ptx", "")
        for ln in ptx.splitlines():
            if "mma.sync" in ln:
                if ".f16.f16.f16.f16" in ln:
                    mma_f16 += 1
                elif ".f32.f16.f16.f32" in ln:
                    mma_f32 += 1
                elif ".f32.bf16.bf16.f32" in ln:
                    mma_bf += 1
    except Exception:
        pass
    return f"regs={n_regs} spills={n_spills} smem={smem}B mma(f16/f32/bf)={mma_f16}/{mma_f32}/{mma_bf}"


@torch.no_grad()
def run_throughput_bench(
    U_init: torch.Tensor, V_init: torch.Tensor, mm: np.memmap, uni_p: torch.Tensor,
    V_sz: int, d_dim: int, batch_size: int, block_size: int, chunk: int, n_neg: int, k_head: int,
):
    dev = U_init.device
    log_pi = torch.log(uni_p.clamp(min=1e-12))
    mask_lt = torch.tril(torch.ones((block_size, block_size), device=dev, dtype=torch.bool), diagonal=-1)
    rare_mask = uni_p < 1e-4
    alpha_arc = 1.0
    a_cur = 10.0

    U_cur = F.normalize(U_init, dim=-1, eps=1e-12).contiguous()
    V_cur = F.normalize(V_init, dim=-1, eps=1e-12).contiguous()
    U_bf = U_cur.bfloat16().contiguous()
    V_bf = V_cur.bfloat16().contiguous()

    # Fixed 262,144-token slice for exact cosine parity across all B <= 256
    n_ref_toks = 8 * 64 * block_size
    n_time_toks = 16 * 128 * block_size  # 1,048,576 tokens for low-noise timing
    toks_all = torch.from_numpy(np.array(mm[:n_time_toks], dtype=np.int32)).to(dev)
    toks_ref = toks_all[:n_ref_toks]

    def _fresh_bufs():
        return (
            torch.zeros((V_sz, d_dim), device=dev, dtype=torch.float32),
            torch.zeros((V_sz, d_dim), device=dev, dtype=torch.float32),
            torch.zeros((V_sz,), device=dev, dtype=torch.float32),
            torch.zeros((V_sz,), device=dev, dtype=torch.float32),
            torch.zeros((V_sz,), device=dev, dtype=torch.float32),
            torch.zeros((V_sz,), device=dev, dtype=torch.float32),
            torch.zeros((d_dim, d_dim), device=dev, dtype=torch.float32),
        )

    def _cos(a, b):
        return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())

    # Exact fp32 baseline reference on the 262k parity slice
    ref_bufs = _fresh_bufs()
    tr = toks_ref.view(8, 64, block_size).long()
    _accum_batch_fp32_ref(tr[0], U_cur, V_cur, a_cur, log_pi, uni_p, alpha_arc, mask_lt, *_fresh_bufs(), chunk=1024)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for k in range(8):
        _accum_batch_fp32_ref(tr[k], U_cur, V_cur, a_cur, log_pi, uni_p, alpha_arc, mask_lt, *ref_bufs, chunk=1024)
    torch.cuda.synchronize(dev)
    ref_tps = n_ref_toks / (time.perf_counter() - t0)
    ref_gu, ref_gv = ref_bufs[0], ref_bufs[1]
    ref_gv_r = ref_gv[rare_mask]
    ref_gv_n = float(ref_gv.norm().item())

    eff_k_head = min(k_head, max(1, V_sz - max(1, n_neg)))
    head_ids = torch.topk(uni_p, eff_k_head, largest=True).indices
    V_head_bf = V_bf[head_ids].contiguous()
    log_pi_head_log2 = (log_pi[head_ids] * _LOG2E).contiguous()
    is_h = torch.zeros((V_sz,), device=dev, dtype=torch.bool)
    is_h[head_ids] = True
    tail_ids = torch.nonzero(~is_h, as_tuple=False).squeeze(1)
    pi_tail = uni_p[tail_ids]
    Pi_tail = float(pi_tail.sum().item())
    tail_cdf = (pi_tail / Pi_tail).cumsum(0); tail_cdf[-1] = 1.0
    log_tail_w = math.log(Pi_tail / float(n_neg))

    props = torch.cuda.get_device_properties(dev)
    BLOCK_D = triton.next_power_of_2(d_dim)
    chk_align = max(64, ((chunk + 63) // 64) * 64)
    even_kh = (eff_k_head % 64 == 0) and (d_dim == BLOCK_D)
    even_kt = (n_neg % 64 == 0) and (d_dim == BLOCK_D)
    print(
        f"\n[HW] {props.name} | SMs={props.multi_processor_count} | VRAM={props.total_memory / 1e9:.1f}G | "
        f"V={V_sz} D={d_dim} (BLOCK_D={BLOCK_D}) T={block_size} K_h={eff_k_head} n_neg={n_neg} "
        f"tail={tail_ids.numel()} chk_align={chk_align} even_kh={even_kh} even_kt={even_kt}",
        flush=True,
    )

    U_f16 = U_cur.half().contiguous()
    V_f16 = V_cur.half().contiguous()
    V_head_f16 = V_f16[head_ids].contiguous()

    bs = batch_size
    n_rb = n_ref_toks // (bs * block_size)
    tb_ref = toks_ref[: n_rb * bs * block_size].view(n_rb, bs, block_size).long()
    n_tb = toks_all.numel() // (bs * block_size)
    tb_time = toks_all[: n_tb * bs * block_size].view(n_tb, bs, block_size).long()
    N_buf = bs * (block_size - 1)
    g_seq = torch.empty((bs, block_size), device=dev, dtype=torch.float32)
    lse_buf = torch.empty((N_buf,), device=dev, dtype=torch.float32)

    # Sweep: old bf16 baseline vs new f16p_sh16_64x64_w4s1 default
    sweep = [
        ("bf16_sh1_64x64_w4s2", False, False, 1, 64, 64, 4, 2),
        ("f16a_sh16_64x64_w4s1", True, False, 16, 64, 64, 4, 1),
        ("f16p_sh16_64x64_w4s1", True, True, 16, 64, 64, 4, 1),
        ("f16p_sh7_64x64_w4s1", True, True, 7, 64, 64, 4, 1),
    ]

    print(f"\n[BENCH] B={bs} c={chunk} vs exact fp32 ref ({ref_tps:,.0f} tok/s, rare=uni_p<1e-4)...", flush=True)
    print(f"  {'Config':<24} | {'tok/s':>10} | {'xRef':>6} | {'VRAM':>6} | {'cos(GU)':>7} | {'cos(GV)':>7} | {'cosGVr':>7} | {'|GV|/|r|':>8} | {'9.04B':>7}")
    print("  " + "-" * 108)

    best_cfg = None
    best_tps = -1.0
    for lbl, f16a, f16p, sh, bm, bn, nw, ns in sweep:
        h_buf = r_buf = bufs = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            dt_t = torch.float16 if f16a else torch.bfloat16
            h_buf = torch.empty((N_buf, d_dim), device=dev, dtype=dt_t)
            r_buf = torch.empty((N_buf, d_dim), device=dev, dtype=dt_t)
            Um, Vm, Vhm = (U_f16, V_f16, V_head_f16) if f16a else (U_bf, V_bf, V_head_bf)

            def _run(bx, b_arr, prof_ev=None):
                _accum_batch_hybrid(
                    bx, Um, Vm,
                    head_ids, Vhm, log_pi_head_log2,
                    tail_ids, tail_cdf, log_tail_w,
                    uni_p, alpha_arc,
                    *b_arr, None, h_buf, g_seq, lse_buf, r_buf,
                    a_cur=a_cur, n_neg=n_neg, chunk=chunk,
                    split_h=sh, bm=bm, bn=bn, num_warps=nw, num_stages=ns,
                    use_f16_acc=f16a, pure_f16_acc=f16p,
                    prof_ev=prof_ev,
                )

            _run(tb_ref[0], _fresh_bufs())
            torch.cuda.synchronize(dev)
            bufs = _fresh_bufs()
            for k in range(n_rb):
                _run(tb_ref[k], bufs)
            torch.cuda.synchronize(dev)

            c_gu = _cos(bufs[0], ref_gu)
            c_gv = _cos(bufs[1], ref_gv)
            c_gvr = _cos(bufs[1][rare_mask], ref_gv_r)
            n_rat = float(bufs[1].norm().item()) / max(1e-8, ref_gv_n)

            t0 = time.perf_counter()
            for k in range(n_tb):
                _run(tb_time[k], bufs)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            tps = (n_tb * bs * block_size) / dt
            wall_ms = (dt * 1000.0) / n_tb
            vram = torch.cuda.max_memory_allocated(dev) / 1e9

            print(
                f"  {lbl:<24} | {tps:10,.0f} | {tps / ref_tps:5.1f}x | {vram:5.2f}G | "
                f"{c_gu:7.4f} | {c_gv:7.4f} | {c_gvr:7.4f} | {n_rat:8.4f} | {_fmt_sec(9.04e9 / tps):>7}",
                flush=True,
            )
            if tps > best_tps:
                best_tps = tps
                best_cfg = (lbl, f16a, f16p, sh, bm, bn, nw, ns, wall_ms)
        except Exception as ex:
            lines = [ln.strip() for ln in str(ex).splitlines() if ln.strip()]
            msg = lines[-1] if lines else str(ex)
            print(f"  {lbl:<24} | ERR: {type(ex).__name__}: {msg[:100]}", flush=True)
        finally:
            del h_buf, r_buf, bufs

    if best_cfg is not None:
        lbl, f16a, f16p, sh, bm, bn, nw, ns, wall_ms = best_cfg
        dt_t = torch.float16 if f16a else torch.bfloat16
        h_buf = torch.empty((N_buf, d_dim), device=dev, dtype=dt_t)
        r_buf = torch.empty((N_buf, d_dim), device=dev, dtype=dt_t)
        Um, Vm, Vhm = (U_f16, V_f16, V_head_f16) if f16a else (U_bf, V_bf, V_head_bf)
        bufs = _fresh_bufs()
        n_ev = len(_PROF_STAGES) + 1
        ev_rows = [[torch.cuda.Event(enable_timing=True) for _ in range(n_ev)] for _ in range(n_tb)]
        for k in range(n_tb):
            _accum_batch_hybrid(
                tb_time[k], Um, Vm,
                head_ids, Vhm, log_pi_head_log2,
                tail_ids, tail_cdf, log_tail_w,
                uni_p, alpha_arc,
                *bufs, None, h_buf, g_seq, lse_buf, r_buf,
                a_cur=a_cur, n_neg=n_neg, chunk=chunk,
                split_h=sh, bm=bm, bn=bn, num_warps=nw, num_stages=ns,
                use_f16_acc=f16a, pure_f16_acc=f16p,
                prof_ev=ev_rows[k],
            )
        torch.cuda.synchronize(dev)
        sm = {nm: 0.0 for nm in _PROF_STAGES}
        for k in range(n_tb):
            row = ev_rows[k]
            for i, nm in enumerate(_PROF_STAGES):
                sm[nm] += row[i].elapsed_time(row[i + 1])
        for nm in _PROF_STAGES:
            sm[nm] /= n_tb

        N_b = N_buf
        chk_a = max(bm, ((chunk + bm - 1) // bm) * bm)
        n_chunks = (N_b + chk_a - 1) // chk_a
        chk_h = max(bm, triton.cdiv(N_b, max(1, sh) * bm) * bm)
        n_h_chunks = triton.cdiv(N_b, chk_h)
        prof_sum = sum(sm.values())
        meta = {
            "beta": f"elems={bs * block_size:,}",
            "arc_fwd": f"grid=({bs},)",
            "pos_gth": f"rows={N_b:,} (~{2 * 2 * N_b * d_dim / (max(sm['pos_gth'], 1e-6) * 1e6):.0f} GB/s)",
            "tail_idx": f"draws={n_chunks * n_neg:,} ({n_chunks}x{n_neg})",
            "tail_gth": f"rows={n_chunks * n_neg:,} (~{2 * 2 * n_chunks * n_neg * d_dim / (max(sm['tail_gth'], 1e-6) * 1e6):.0f} GB/s)",
            "flash_fwd": f"grid=({triton.cdiv(chk_a, bm)}, {n_chunks}) (~{4 * N_b * (eff_k_head + n_neg) * d_dim / (max(sm['flash_fwd'], 1e-6) * 1e9):.1f} TF/s)",
            "bwd_head": f"grid=({triton.cdiv(eff_k_head, bn)}, {n_h_chunks}) (~{4 * N_b * eff_k_head * d_dim / (max(sm['bwd_head'], 1e-6) * 1e9):.1f} TF/s)",
            "bwd_tail": f"grid=({triton.cdiv(n_neg, bn)}, {n_chunks}) (~{4 * N_b * n_neg * d_dim / (max(sm['bwd_tail'], 1e-6) * 1e9):.1f} TF/s)",
            "cov_Ch": f"n_cov={min(8192, N_b)} (~{2 * min(8192, N_b) * d_dim * d_dim / (max(sm['cov_Ch'], 1e-6) * 1e9):.1f} TF/s)",
            "cov_Cr": "skipped in bench",
            "arc_bwd": f"grid=({bs},) atomic_rows={N_b:,}",
        }
        print(f"\n[BEST PROFILE] {lbl} (wall={wall_ms:.3f}ms/b, gpu_sum={prof_sum:.3f}ms/b, gap={wall_ms - prof_sum:+.3f}ms/b)", flush=True)
        print(f"  {'Stage':<12} | {'ms/b':>7} | {'%':>6} | Details")
        print("  " + "-" * 86)
        for nm in _PROF_STAGES:
            v = sm[nm]
            print(f"  {nm:<12} | {v:7.3f} | {100.0 * v / max(prof_sum, 1e-9):5.1f}% | {meta[nm]}", flush=True)

        # Inspect compiled PTX/register pressure for the winner
        try:
            Vn_tmp = Vm[tail_ids[:n_neg]].unsqueeze(0).expand(n_chunks, -1, -1).contiguous()
            Vp_tmp = Vm[tb_time[0, :, 1:].reshape(-1)]
            ni_tmp = tail_ids[:n_neg].unsqueeze(0).expand(n_chunks, -1).contiguous()
            a_l2 = float(a_cur) * _LOG2E
            lt_l2 = float(log_tail_w) * _LOG2E
            ek = (eff_k_head % bn == 0) and (d_dim == BLOCK_D)
            et = (n_neg % bn == 0) and (d_dim == BLOCK_D)
            ck_f = _flash_hybrid_fwd_kernel[(triton.cdiv(chk_a, bm), n_chunks)](
                h_buf, Vhm, log_pi_head_log2, Vn_tmp, Vp_tmp, r_buf, lse_buf,
                N_b, eff_k_head, n_neg, d_dim, chk_a, a_l2, lt_l2,
                EVEN_KH=ek, EVEN_KT=et, USE_F16_ACC=f16a, PURE_F16_ACC=f16p,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=BLOCK_D, num_warps=nw, num_stages=ns,
            )
            ck_bh = _flash_is_bwd_kernel[(triton.cdiv(eff_k_head, bn), n_h_chunks)](
                h_buf, Vhm, head_ids, log_pi_head_log2, lse_buf, bufs[1], bufs[3],
                N_b, eff_k_head, d_dim, chk_h, a_l2, 0.0,
                IS_CHUNKED=False, HAS_LOG_PI=True, USE_SCALAR_BIAS=False, EVEN_KD=ek,
                USE_F16_ACC=f16a, PURE_F16_ACC=f16p,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=BLOCK_D, num_warps=nw, num_stages=ns,
            )
            ck_bt = _flash_is_bwd_kernel[(triton.cdiv(n_neg, bn), n_chunks)](
                h_buf, Vn_tmp, ni_tmp, g_seq, lse_buf, bufs[1], bufs[3],
                N_b, n_neg, d_dim, chk_a, a_l2, lt_l2,
                IS_CHUNKED=True, HAS_LOG_PI=False, USE_SCALAR_BIAS=True, EVEN_KD=et,
                USE_F16_ACC=f16a, PURE_F16_ACC=f16p,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=BLOCK_D, num_warps=nw, num_stages=ns,
            )
            print(f"\n[PTX] {lbl}:", flush=True)
            print(f"  flash_fwd : {_ck_stats(ck_f)}", flush=True)
            print(f"  bwd_head  : {_ck_stats(ck_bh)}", flush=True)
            print(f"  bwd_tail  : {_ck_stats(ck_bt)}", flush=True)
            del Vn_tmp, Vp_tmp, ni_tmp
        except Exception as ex:
            print(f"\n[PTX] inspect failed: {type(ex).__name__}: {ex}", flush=True)
        del h_buf, r_buf, bufs, ev_rows

    # Raw hardware tl.dot ceiling (64x64x128) on this GPU
    n_cta = props.multi_processor_count * 4
    iters_p = 256
    C_p = torch.empty((n_cta, 64, 64), device=dev, dtype=torch.float32)
    print(f"\n[TC PEAK] bare tl.dot (grid={n_cta}, iters={iters_p}, 64x64x128, w4):", flush=True)
    for tag, dt_in, f16_o in [("bf16->f32", torch.bfloat16, False), ("f16->f32", torch.float16, False), ("f16->f16", torch.float16, True)]:
        A_p = torch.randn((64, 128), device=dev, dtype=dt_in)
        B_p = torch.randn((64, 128), device=dev, dtype=dt_in)
        ck_p = _dot_peak_kernel[(n_cta,)](A_p, B_p, C_p, iters_p, F16_OUT=f16_o, BM=64, BN=64, BK=128, num_warps=4)
        torch.cuda.synchronize(dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            _dot_peak_kernel[(n_cta,)](A_p, B_p, C_p, iters_p, F16_OUT=f16_o, BM=64, BN=64, BK=128, num_warps=4)
        e1.record()
        torch.cuda.synchronize(dev)
        ms_p = e0.elapsed_time(e1) / 10.0
        tfs = (n_cta * iters_p * 2 * 64 * 64 * 128) / (ms_p * 1e9)
        print(f"  {tag:<10}: {tfs:6.1f} TF/s ({ms_p:.3f}ms) | {_ck_stats(ck_p)}", flush=True)
    del C_p, A_p, B_p

    # Arc EMA num_warps probe (zero-barrier warp shuffle vs cross-warp reduction)
    h_buf = torch.empty((N_buf, d_dim), device=dev, dtype=torch.float16)
    r_buf = torch.zeros((N_buf, d_dim), device=dev, dtype=torch.float16)
    bf_a = _fresh_bufs()
    beta_p = _surprisal_beta(tb_time[0], uni_p).clamp_(min=0.05).contiguous()
    print(f"\n[ARC PROBE] _arc_fwd/_arc_bwd num_warps sweep (B={bs}, T={block_size}, D={d_dim}):", flush=True)
    for nw_a in (1, 2, 4):
        _arc_fwd_ema_kernel[(bs,)](
            tb_time[0], U_f16, beta_p, bf_a[1], bf_a[5], h_buf, g_seq,
            bs, block_size, d_dim, float(alpha_arc), DO_POS_SCATTER=True, BLOCK_D=BLOCK_D, num_warps=nw_a,
        )
        _arc_bwd_ema_kernel[(bs,)](
            tb_time[0], g_seq, r_buf, bf_a[0], bf_a[2], bf_a[4],
            bs, block_size, d_dim, BLOCK_D=BLOCK_D, num_warps=nw_a,
        )
        torch.cuda.synchronize(dev)
        ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        eb0, eb1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ef0.record()
        for k in range(n_tb):
            _arc_fwd_ema_kernel[(bs,)](
                tb_time[k], U_f16, beta_p, bf_a[1], bf_a[5], h_buf, g_seq,
                bs, block_size, d_dim, float(alpha_arc), DO_POS_SCATTER=True, BLOCK_D=BLOCK_D, num_warps=nw_a,
            )
        ef1.record()
        eb0.record()
        for k in range(n_tb):
            _arc_bwd_ema_kernel[(bs,)](
                tb_time[k], g_seq, r_buf, bf_a[0], bf_a[2], bf_a[4],
                bs, block_size, d_dim, BLOCK_D=BLOCK_D, num_warps=nw_a,
            )
        eb1.record()
        torch.cuda.synchronize(dev)
        ms_f = ef0.elapsed_time(ef1) / n_tb
        ms_b = eb0.elapsed_time(eb1) / n_tb
        print(f"  num_warps={nw_a}: arc_fwd={ms_f:.3f}ms  arc_bwd={ms_b:.3f}ms  sum={ms_f + ms_b:.3f}ms", flush=True)
    del bf_a, beta_p

    # Algorithmic Pareto: (K_h, n_neg) with f16p_sh16_64x64_w4s1
    print(f"\n[PARETO] K_h / n_neg sweep (f16p_sh16_64x64_w4s1, B={bs}, c={chunk}):", flush=True)
    print(f"  {'Config':<20} | {'tok/s':>10} | {'cos(GU)':>7} | {'cos(GV)':>7} | {'cosGVr':>7} | {'|GV|/|r|':>8} | {'9.04B':>7}")
    print("  " + "-" * 84)
    for kh_p, nn_p in [(2048, 2048), (1024, 2048), (1024, 1024), (512, 1024)]:
        if kh_p + nn_p >= V_sz:
            continue
        hi_p = torch.topk(uni_p, kh_p, largest=True).indices
        Vhp = V_f16[hi_p].contiguous()
        lp_p = (log_pi[hi_p] * _LOG2E).contiguous()
        ish = torch.zeros((V_sz,), device=dev, dtype=torch.bool)
        ish[hi_p] = True
        ti_p = torch.nonzero(~ish, as_tuple=False).squeeze(1)
        pt_p = uni_p[ti_p]
        Pt_p = float(pt_p.sum().item())
        tc_p = (pt_p / Pt_p).cumsum(0); tc_p[-1] = 1.0
        lw_p = math.log(Pt_p / float(nn_p))

        def _rp(bx, b_arr):
            _accum_batch_hybrid(
                bx, U_f16, V_f16, hi_p, Vhp, lp_p, ti_p, tc_p, lw_p, uni_p, alpha_arc,
                *b_arr, None, h_buf, g_seq, lse_buf, r_buf,
                a_cur=a_cur, n_neg=nn_p, chunk=chunk,
                split_h=16, bm=64, bn=64, num_warps=4, num_stages=1,
                use_f16_acc=True, pure_f16_acc=True,
            )

        _rp(tb_ref[0], _fresh_bufs())
        torch.cuda.synchronize(dev)
        bf_p = _fresh_bufs()
        for k in range(n_rb):
            _rp(tb_ref[k], bf_p)
        torch.cuda.synchronize(dev)
        c_gu = _cos(bf_p[0], ref_gu)
        c_gv = _cos(bf_p[1], ref_gv)
        c_gvr = _cos(bf_p[1][rare_mask], ref_gv_r)
        n_rat = float(bf_p[1].norm().item()) / max(1e-8, ref_gv_n)
        t0 = time.perf_counter()
        for k in range(n_tb):
            _rp(tb_time[k], bf_p)
        torch.cuda.synchronize(dev)
        tps = (n_tb * bs * block_size) / (time.perf_counter() - t0)
        print(
            f"  {f'H{kh_p}_n{nn_p}':<20} | {tps:10,.0f} | {c_gu:7.4f} | {c_gv:7.4f} | {c_gvr:7.4f} | {n_rat:8.4f} | {_fmt_sec(9.04e9 / tps):>7}",
            flush=True,
        )
        del bf_p, hi_p, Vhp, lp_p, ish, ti_p, pt_p, tc_p
    del h_buf, r_buf, g_seq, lse_buf, U_f16, V_f16, V_head_f16


# ---------------------------------------------------------------------------
# Streaming Fresh-Token KL Refiner (Flash-Hybrid)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_streaming_kl(
    U_init: torch.Tensor,
    V_init: torch.Tensor,
    mm: np.memmap,
    uni_p: torch.Tensor,
    pass_tokens: int,
    snap_passes: tuple[int, ...],
    ell: float,
    kappa_kl: float,
    use_sandwich: bool,
    use_u_sandwich: bool,
    center_in_loop: bool,
    k_head: int,
    n_neg: int,
    batch_size: int,
    block_size: int,
    chunk: int,
    use_f16_acc: bool = True,
    pure_f16_acc: bool = True,
    split_h: int = 16,
    num_stages: int = 1,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, dict]]:
    dev = U_init.device
    V_sz, d_dim = U_init.shape
    alpha_arc = 1.0 / float(ell)
    log_pi = torch.log(uni_p.clamp(min=1e-12))
    mask_lt = torch.tril(torch.ones((block_size, block_size), device=dev, dtype=torch.bool), diagonal=-1)
    max_passes = max(snap_passes)
    snap_set = set(snap_passes)

    step = batch_size * block_size
    n_batches_per_pass = max(1, pass_tokens // step)
    actual_pass_toks = n_batches_per_pass * step
    tot_stream_toks = max_passes * actual_pass_toks

    # Disjoint train-tail slice for leak-free line search (NOT val.bin!)
    ls_bs = 64
    ls_need = ls_bs * block_size
    assert len(mm) > tot_stream_toks + ls_need, "Dataset too small for requested stream + tail line search"
    ls_x = torch.from_numpy(np.array(mm[-ls_need:], dtype=np.int32)).to(dev).view(ls_bs, block_size).long()
    ls_y_f = ls_x[:, 4:].reshape(-1)
    ls_sub = torch.arange(0, ls_y_f.numel(), max(1, ls_y_f.numel() // 8192), device=dev)[:8192]
    ls_y_s = ls_y_f[ls_sub]

    def _ls_h(U_cur: torch.Tensor) -> torch.Tensor:
        h_s, _ = _arc_h_seq_fast(ls_x, U_cur.bfloat16(), uni_p, alpha_arc, mask_lt)
        return h_s[:, 4:].reshape(-1, d_dim)[ls_sub]

    U_cur = F.normalize(U_init, dim=-1, eps=1e-12)
    V_cur = F.normalize(V_init, dim=-1, eps=1e-12)
    h_ls = _ls_h(U_cur)
    a_cur, ce_cur = _fit_1d_scale(h_ls, V_cur, log_pi, ls_y_s)

    eff_k_head = min(k_head, max(1, V_sz - max(1, n_neg)))
    head_ids = torch.topk(uni_p, eff_k_head, largest=True).indices
    log_pi_head_log2 = (log_pi[head_ids] * _LOG2E).contiguous()
    is_h = torch.zeros((V_sz,), device=dev, dtype=torch.bool)
    is_h[head_ids] = True
    tail_ids = torch.nonzero(~is_h, as_tuple=False).squeeze(1)
    pi_tail = uni_p[tail_ids]
    Pi_tail = float(pi_tail.sum().item())
    tail_cdf = (pi_tail / max(1e-12, Pi_tail)).cumsum(0); tail_cdf[-1] = 1.0
    log_tail_w = math.log(max(1e-12, Pi_tail) / float(n_neg))

    print(
        f"  [KL init] train-tail cal={ce_cur:.4f} a={a_cur:.2f} | hybrid "
        f"k_head={eff_k_head} n_neg={n_neg} sw=({use_sandwich},{use_u_sandwich}) "
        f"zlp={center_in_loop} B={batch_size} chunk={chunk} ({actual_pass_toks / 1e6:.2f}M/pass)",
        flush=True,
    )

    G_U = torch.zeros((V_sz, d_dim), device=dev, dtype=torch.float32)
    G_V = torch.zeros((V_sz, d_dim), device=dev, dtype=torch.float32)
    H_U = torch.zeros((V_sz,), device=dev, dtype=torch.float32)
    H_V = torch.zeros((V_sz,), device=dev, dtype=torch.float32)
    seen_u = torch.zeros((V_sz,), device=dev, dtype=torch.float32)
    seen_v = torch.zeros((V_sz,), device=dev, dtype=torch.float32)
    C_h = torch.zeros((d_dim, d_dim), device=dev, dtype=torch.float32) if use_sandwich else None
    C_r = torch.zeros((d_dim, d_dim), device=dev, dtype=torch.float32) if use_u_sandwich else None

    N_buf = batch_size * (block_size - 1)
    dt_m = torch.float16 if use_f16_acc else torch.bfloat16
    h_flat_m = torch.empty((N_buf, d_dim), device=dev, dtype=dt_m)
    g_seq = torch.empty((batch_size, block_size), device=dev, dtype=torch.float32)
    lse_buf = torch.empty((N_buf,), device=dev, dtype=torch.float32)
    r_flat_m = torch.empty((N_buf, d_dim), device=dev, dtype=dt_m)
    eta_grid = (0.05, 0.10, 0.20, 0.40, 0.80, 1.60)

    # Double-buffered pinned uint16 staging (half PCIe traffic, zero CPU widening)
    io_batches = max(1, (16_777_216) // step)
    pin_bufs = [torch.empty((io_batches * step,), dtype=torch.int16, pin_memory=True) for _ in range(2)]
    pin_nps = [b.numpy().view(np.uint16) for b in pin_bufs]
    copy_evs: list[torch.cuda.Event | None] = [None, None]
    pin_slot = 0
    cursor = 0
    snaps: dict[int, tuple[torch.Tensor, torch.Tensor, dict]] = {}
    t_all = time.perf_counter()

    for pk in range(max_passes):
        tp0 = time.perf_counter()
        G_U.zero_(); G_V.zero_(); H_U.zero_(); H_V.zero_()
        if C_h is not None:
            C_h.zero_()
        if C_r is not None:
            C_r.zero_()
        U_m = (U_cur.half() if use_f16_acc else U_cur.bfloat16()).contiguous()
        V_m = (V_cur.half() if use_f16_acc else V_cur.bfloat16()).contiguous()
        V_head_m = V_m[head_ids].contiguous()
        n_obs_cov = 0.0

        b_done = 0
        cov_per_batch = float(min(8192, N_buf))
        while b_done < n_batches_per_pass:
            nb = min(io_batches, n_batches_per_pass - b_done)
            n_tok = nb * step
            if copy_evs[pin_slot] is not None:
                copy_evs[pin_slot].synchronize()
            pin_nps[pin_slot][:n_tok] = mm[cursor : cursor + n_tok]
            toks_dev = pin_bufs[pin_slot][:n_tok].to(dev, non_blocking=True)
            ev_c = torch.cuda.Event()
            ev_c.record()
            copy_evs[pin_slot] = ev_c
            pin_slot ^= 1
            toks_buf = (toks_dev.long() & 0xFFFF).view(nb, batch_size, block_size)
            del toks_dev
            cursor += n_tok
            for j in range(nb):
                n_obs_cov += cov_per_batch
                _accum_batch_hybrid(
                    toks_buf[j], U_m, V_m,
                    head_ids, V_head_m, log_pi_head_log2,
                    tail_ids, tail_cdf, log_tail_w,
                    uni_p, alpha_arc,
                    G_U, G_V, H_U, H_V, seen_u, seen_v, C_h, C_r,
                    h_flat_m, g_seq, lse_buf, r_flat_m,
                    a_cur=a_cur, n_neg=n_neg, chunk=chunk,
                    split_h=split_h, num_stages=num_stages,
                    use_f16_acc=use_f16_acc, pure_f16_acc=pure_f16_acc,
                )
            b_done += nb
            del toks_buf

        # V-step (with optional C_h^-1 Fisher whitening)
        seen_v_m = seen_v > 0
        dV = G_V / (H_V.unsqueeze(1) + kappa_kl)
        if use_sandwich:
            Ch_inv, _ = _spd_inv_shrunk(C_h, n_obs_cov, damp=0.50)
            dV = dV @ Ch_inv
        if center_in_loop and seen_v_m.any():
            dV = torch.where(seen_v_m.unsqueeze(1), dV - dV[seen_v_m].mean(dim=0, keepdim=True), torch.zeros_like(dV))
        dV = dV - (dV * V_cur).sum(dim=-1, keepdim=True) * V_cur
        dV = torch.where(seen_v_m.unsqueeze(1), dV, torch.zeros_like(dV))
        if seen_v_m.any():
            dV.div_(dV[seen_v_m].norm(dim=-1).mean().clamp(min=1e-6))

        best_av, best_ce, best_V, best_a = 0.0, ce_cur, V_cur, a_cur
        for ev in eta_grid:
            if center_in_loop:
                Vc = _hypersphere_fixed_point_center_masked(V_cur + ev * dV, seen_v_m)
            else:
                Vc = torch.where(seen_v_m.unsqueeze(1), F.normalize(V_cur + ev * dV, dim=-1, eps=1e-12), V_cur)
            ac, cec = _fit_1d_scale(h_ls, Vc, log_pi, ls_y_s, a_init=a_cur)
            if cec < best_ce:
                best_av, best_ce, best_V, best_a = ev, cec, Vc, ac

        # U-step (with optional C_r^-1 Fisher whitening)
        seen_u_m = seen_u > 0
        dU = G_U / (H_U.unsqueeze(1) + kappa_kl)
        if C_r is not None:
            Cr_inv, _ = _spd_inv_shrunk(C_r, n_obs_cov, damp=0.50)
            dU = dU @ Cr_inv
        if center_in_loop and seen_u_m.any():
            dU = torch.where(seen_u_m.unsqueeze(1), dU - dU[seen_u_m].mean(dim=0, keepdim=True), torch.zeros_like(dU))
        dU = dU - (dU * U_cur).sum(dim=-1, keepdim=True) * U_cur
        dU = torch.where(seen_u_m.unsqueeze(1), dU, torch.zeros_like(dU))
        if seen_u_m.any():
            dU.div_(dU[seen_u_m].norm(dim=-1).mean().clamp(min=1e-6))

        best_au, best_U, best_h = 0.0, U_cur, h_ls
        for eu in eta_grid:
            if center_in_loop:
                Uc = _hypersphere_fixed_point_center_masked(U_cur + eu * dU, seen_u_m)
            else:
                Uc = torch.where(seen_u_m.unsqueeze(1), F.normalize(U_cur + eu * dU, dim=-1, eps=1e-12), U_cur)
            hc = _ls_h(Uc)
            ac, cec = _fit_1d_scale(hc, best_V, log_pi, ls_y_s, a_init=best_a)
            if cec < best_ce:
                best_au, best_ce, best_U, best_h, best_a = eu, cec, Uc, hc, ac

        torch.cuda.synchronize(dev)
        dt_p = time.perf_counter() - tp0
        tps = actual_pass_toks / dt_p
        mu_us = float(best_U[seen_u_m].mean(dim=0).norm().item()) if seen_u_m.any() else 0.0
        mu_vs = float(best_V[seen_v_m].mean(dim=0).norm().item()) if seen_v_m.any() else 0.0
        pass_i = pk + 1
        print(
            f"  [pass {pass_i:>2}/{max_passes} | {cursor / 1e6:6.1f}M] ce={ce_cur:.4f}->{best_ce:.4f} "
            f"ev={best_av} eu={best_au} a={best_a:.2f} | mu_s=({mu_us:.3f},{mu_vs:.3f}) "
            f"| {tps:,.0f} tok/s ({_fmt_sec(dt_p)})",
            flush=True,
        )
        U_cur, V_cur, h_ls, a_cur, ce_cur = best_U, best_V, best_h, best_a, best_ce

        if pass_i in snap_set:
            U_ctr = _hypersphere_fixed_point_center(U_cur)
            V_ctr = _hypersphere_fixed_point_center(V_cur)
            snaps[pass_i] = (U_ctr.clone(), V_ctr.clone(), {
                "tokens_seen": cursor,
                "time": time.perf_counter() - t_all,
                "tps": tps,
                "eff_rank": _effective_rank(U_ctr),
                "aniso": _cosine_anisotropy_exact(U_ctr),
                "cov_v": float(seen_v_m.float().mean().item() * 100.0),
                "a_cur": a_cur,
            })
    return snaps


# ---------------------------------------------------------------------------
# Evaluation (Exact match to ngramless_boost pipeline)
# ---------------------------------------------------------------------------

class _BasisHolder:
    def __init__(self, U_sem, V_sem, E_rand, E_val_extra):
        dr = U_sem.shape[1]
        eta_d, eta_val = 1.0 / math.sqrt(float(dr)), 0.25
        self.U_sem = U_sem
        self.V_sem = V_sem
        self.E_rand = E_rand
        self.E_base = F.normalize(math.sqrt(1.0 - eta_d) * U_sem + math.sqrt(eta_d) * E_rand, dim=-1)
        self.E_val_dmh = F.normalize(math.sqrt(eta_val) * V_sem + math.sqrt(1.0 - eta_val) * E_val_extra, dim=-1)


@torch.no_grad()
def _eval_direct_probes(U_sem, V_sem, uni_p, val_batches):
    dev = U_sem.device
    log_pi = torch.log(uni_p.clamp(min=1e-12))
    bx = torch.cat([x for x, _ in val_batches[:4]], dim=0)[:32]
    by = torch.cat([y for _, y in val_batches[:4]], dim=0)[:32]
    T = bx.shape[1]
    mask_lt = torch.tril(torch.ones((T, T), device=dev, dtype=torch.bool), diagonal=-1)
    y_f = by[:, 4:].reshape(-1)
    sub = torch.arange(0, y_f.numel(), max(1, y_f.numel() // 4096), device=dev)[:4096]
    _, ce_bi = _fit_1d_scale(U_sem[bx[:, 4:].reshape(-1)[sub]], V_sem, log_pi, y_f[sub])
    h_arc_seq, _ = _arc_h_seq_fast(bx, U_sem.bfloat16(), uni_p, 1.0 / 1.5, mask_lt)
    _, ce_arc = _fit_1d_scale(h_arc_seq[:, 4:].reshape(-1, U_sem.shape[1])[sub], V_sem, log_pi, bx[:, 4:].reshape(-1)[sub])
    return ce_bi, ce_arc


@torch.no_grad()
def _stack_h(res_nl, r_infos, vf, N, w_v):
    h = float(w_v[0].item()) * res_nl.delta_latent(vf, 0, N).float()
    off = 1
    for names, banks, view_fn in r_infos:
        pv = view_fn(vf)
        for i, nm in enumerate(names):
            wi = float(w_v[off + i].item())
            if wi != 0.0:
                h.add_(wi * banks[nm].hidden(pv[nm][0], pv[nm][1]))
        off += len(names)
    return h



def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Streaming Flash-Hybrid KL refiner & scaling curve")
    ap.add_argument("--sppmi-cache", type=str, default="data/SPPMI/sppmi_best.pt")
    ap.add_argument("--uni-tokens", type=int, default=200_000_000, help="Tokens used for fixed unigram prior (0=full corpus)")
    ap.add_argument("--pass-tokens", type=int, default=10_000_000, help="Fresh non-repeating tokens per KL pass")
    ap.add_argument("--snaps", type=str, default="1,2,4,8", help="Comma-separated pass indices to snapshot & eval (e.g. 1,2,4,8 -> 10,20,40,80M)")
    ap.add_argument("--k-head", type=int, default=2048, help="Exact head vocab size for hybrid mode")
    ap.add_argument("--n-neg", type=int, default=2048, help="Negatives for hybrid tail IS-SNIS")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--ell", type=float, default=1.0)
    ap.add_argument("--kappa-kl", type=float, default=8.0)
    ap.add_argument("--no-sandwich", action="store_true")
    ap.add_argument("--no-u-sandwich", action="store_true", help="Disable C_r^-1 Fisher whitening on dU")
    ap.add_argument("--no-zlp", action="store_true", help="Disable internal per-pass zeroing")
    ap.add_argument("--bench", action="store_true", help="Run throughput + gradient parity probe and exit")
    ap.add_argument("--compare", action="store_true", help="Compare streaming convergence/similarity against first entry in --compare-specs")
    ap.add_argument("--compare-specs", type=str, default="f16p:2048:2048,f16p:1024:2048,f16p:1024:1024,f16p:512:1024", help="Comma-separated mode:k_head:n_neg (mode in f16p,f16a,bf16)")
    ap.add_argument("--no-boost", action="store_true", help="Probe-only eval (skip ngramless_boost)")
    ap.add_argument("--fit-steps", type=int, default=1000)
    ap.add_argument("--fit-bs", type=int, default=32)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--d-out", type=int, default=192)
    ap.add_argument("--k-base", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--save-dir", type=str, default="", help="Optional dir to save each snapshot .pt")
    args = ap.parse_args()

    base_cfg = NonBPConfig()
    _, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(base_cfg, vocab_size=V_sz)
    dev = torch.device(cfg.device)
    dr = cfg.d_rand

    mm = _open_train_memmap(cfg.dataset)
    print(f"[DATA] Opened {cfg.dataset}/train.bin ({len(mm) / 1e9:.2f}B tokens)", flush=True)
    uni_cnt, uni_p = _compute_uni_from_memmap(mm, V_sz, args.uni_tokens, dev)

    print(f"[INIT] Loading {args.sppmi_cache}...", flush=True)
    ck = torch.load(args.sppmi_cache, map_location=dev, weights_only=False)
    U_init = ck["U_sem"].to(device=dev, dtype=torch.float32)
    V_init = ck["V_sem"].to(device=dev, dtype=torch.float32)
    meta_0 = ck.get("meta", {})
    del ck

    if args.bench:
        run_throughput_bench(U_init, V_init, mm, uni_p, V_sz, dr, args.batch_size, args.block_size, args.chunk, args.n_neg, args.k_head)
        return

    snap_passes = tuple(sorted({int(x.strip()) for x in args.snaps.split(",") if x.strip()}))
    if args.compare:
        mode_map = {
            "f16p": (True, True, 16, 1),
            "f16a": (True, False, 16, 1),
            "bf16": (False, False, 16, 2),
        }
        specs = []
        for raw in args.compare_specs.split(","):
            raw = raw.strip()
            if not raw:
                continue
            md, kh_s, nn_s = raw.split(":")
            assert md in mode_map, f"Unknown mode {md!r} in --compare-specs"
            specs.append((raw, md, int(kh_s), int(nn_s)))

        gb_val = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
        utils.seed_all(cfg.seed); val_batches = [gb_val("val", 512) for _ in range(8)]
        rare_mask = uni_p < 1e-4
        head_ref = torch.topk(uni_p, min(2048, V_sz), largest=True).indices

        all_snaps = {}
        for lbl, md, kh_c, nn_c in specs:
            f16a, f16p, sh, ns = mode_map[md]
            print(f"\n[COMPARE] Running {lbl} ({max(snap_passes) * args.pass_tokens / 1e6:.0f}M toks, snaps={snap_passes})...", flush=True)
            utils.seed_all(cfg.seed)
            sn = run_streaming_kl(
                U_init, V_init, mm, uni_p,
                pass_tokens=args.pass_tokens, snap_passes=snap_passes,
                ell=args.ell, kappa_kl=args.kappa_kl,
                use_sandwich=not args.no_sandwich,
                use_u_sandwich=not (args.no_sandwich or args.no_u_sandwich),
                center_in_loop=not args.no_zlp,
                k_head=kh_c, n_neg=nn_c,
                batch_size=args.batch_size, block_size=args.block_size, chunk=args.chunk,
                use_f16_acc=f16a, pure_f16_acc=f16p, split_h=sh, num_stages=ns,
            )
            all_snaps[lbl] = {pk: (u.cpu(), v.cpu(), st) for pk, (u, v, st) in sn.items()}
            del sn
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        ref_lbl = specs[0][0]
        def _rcos(a, b):
            return float(F.cosine_similarity(a, b, dim=-1, eps=1e-12).mean().item())

        print("\n" + "=" * 124)
        print(f"[COMPARE SUMMARY] ref={ref_lbl} | pass_tokens={args.pass_tokens / 1e6:.0f}M | rare=(uni_p<1e-4, n={int(rare_mask.sum().item())})")
        print(f"  {'Config':<18} | {'tok_M':>6} | {'time':>7} | {'cosU':>7} | {'cosUr':>7} | {'cosV':>7} | {'cosVr':>7} | {'cosVh':>7} | {'relL2V':>7} | {'p_bi':>7} | {'p_arc':>7} | {'d_arc':>7}")
        print("  " + "-" * 122)
        for pk in snap_passes:
            Ur_cpu, Vr_cpu, _ = all_snaps[ref_lbl][pk]
            Ur, Vr = Ur_cpu.to(dev), Vr_cpu.to(dev)
            ref_bi, ref_arc = _eval_direct_probes(Ur, Vr, uni_p, val_batches)
            for lbl, _, _, _ in specs:
                Uc_cpu, Vc_cpu, st = all_snaps[lbl][pk]
                Uc, Vc = Uc_cpu.to(dev), Vc_cpu.to(dev)
                bi, arc = (ref_bi, ref_arc) if lbl == ref_lbl else _eval_direct_probes(Uc, Vc, uni_p, val_batches)
                rel_v = float(((Vc - Vr).norm() / Vr.norm().clamp(min=1e-12)).item())
                print(
                    f"  {lbl:<18} | {st['tokens_seen'] / 1e6:6.1f} | {_fmt_sec(st['time']):>7} | "
                    f"{_rcos(Uc, Ur):7.4f} | {_rcos(Uc[rare_mask], Ur[rare_mask]):7.4f} | "
                    f"{_rcos(Vc, Vr):7.4f} | {_rcos(Vc[rare_mask], Vr[rare_mask]):7.4f} | "
                    f"{_rcos(Vc[head_ref], Vr[head_ref]):7.4f} | {rel_v:7.4f} | "
                    f"{bi:7.4f} | {arc:7.4f} | {arc - ref_arc:+7.4f}",
                    flush=True,
                )
            print("  " + "-" * 122)
        return
    snaps = run_streaming_kl(
        U_init, V_init, mm, uni_p,
        pass_tokens=args.pass_tokens, snap_passes=snap_passes,
        ell=args.ell, kappa_kl=args.kappa_kl,
        use_sandwich=not args.no_sandwich,
        use_u_sandwich=not (args.no_sandwich or args.no_u_sandwich),
        center_in_loop=not args.no_zlp,
        k_head=args.k_head, n_neg=args.n_neg,
        batch_size=args.batch_size, block_size=args.block_size, chunk=args.chunk,
    )

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        for pk, (Uc, Vc, st) in snaps.items():
            tag = f"hybrid_{'zlp' if not args.no_zlp else 'exp'}_{st['tokens_seen'] // 1_000_000}M"
            out_p = os.path.join(args.save_dir, f"sppmi_kl_{tag}.pt")
            torch.save({"U_sem": Uc.cpu(), "V_sem": Vc.cpu(), "meta": {**meta_0, **st, "mode": "hybrid", "kl_tag": tag}}, out_p)
            print(f"[SAVED] {out_p}", flush=True)

    gb_val = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb_fit = utils.get_get_batch(512, args.fit_bs, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); cal_batches = [gb_val("val", 512) for _ in range(8)]
    utils.seed_all(cfg.seed); val_batches = [gb_val("val", 512) for _ in range(8)]

    g_fix = torch.Generator(device=dev).manual_seed(cfg.seed)
    E_rand = F.normalize(torch.randn((V_sz, dr), generator=g_fix, device=dev), dim=-1)
    E_val_extra = F.normalize(torch.randn((V_sz, dr), generator=g_fix, device=dev), dim=-1)

    eval_items = []#[("0M_sppmi9b", U_init, V_init, {"tokens_seen": 0, "time": 0.0, "tps": 0.0, "eff_rank": _effective_rank(U_init), "aniso": _cosine_anisotropy_exact(U_init)})]
    for pk in snap_passes:
        Uc, Vc, st = snaps[pk]
        eval_items.append((f"{st['tokens_seen'] / 1e6:.0f}M_p{pk}", Uc, Vc, st))

    rows = []
    for nm, Uc, Vc, st in eval_items:
        ce_bi, ce_arc = _eval_direct_probes(Uc, Vc, uni_p, val_batches)
        if args.no_boost:
            rows.append((nm, st, ce_bi, ce_arc, None))
        else:
            print(f"\n--- Evaluating {nm} (probe bi={ce_bi:.4f}, arc={ce_arc:.4f}) ---", flush=True)
            br = _eval_boost(
                nm, Uc, Vc, E_rand, E_val_extra, uni_p, uni_cnt, gb_fit,
                cal_batches, val_batches, args.fit_steps, args.stride, args.d_out, args.k_base, args.rounds, cfg.seed,
            )
            rows.append((nm, st, ce_bi, ce_arc, br))

    ref_0 = rows[0][4]["val_ce"] if rows[0][4] is not None else 0.0
    print("\n" + "=" * 116)
    print(f"[SCALING SUMMARY] mode=hybrid zlp={not args.no_zlp} uni={args.uni_tokens / 1e6:.0f}M rounds={args.rounds} fit_steps={args.fit_steps}")
    if args.no_boost:
        print(f"{'Basis':<14} | {'tok_M':>6} | {'time':>7} | {'tok/s':>9} | {'rank':>5} | {'probe_bi':>8} | {'probe_arc':>9}")
        print("-" * 74)
        for nm, st, bi, arc, _ in rows:
            print(f"{nm:<14} | {st['tokens_seen'] / 1e6:6.1f} | {_fmt_sec(st['time']):>7} | {st['tps']:9,.0f} | {st['eff_rank']:5.1f} | {bi:8.4f} | {arc:9.4f}")
    else:
        print(f"{'Basis':<14} | {'tok_M':>6} | {'time':>7} | {'tok/s':>9} | {'p_arc':>6} | {'cal_ce':>6} | {'val_ce':>6} | {'d vs 0M':>7} | {'oov':>6} | {'1..9':>6} | {'10..99':>6} | {'100..999':>8} | {'>=1k':>6}")
        print("-" * 116)
        for nm, st, _, arc, br in rows:
            bk = br["buckets"]
            vc = br["val_ce"]
            print(
                f"{nm:<14} | {st['tokens_seen'] / 1e6:6.1f} | {_fmt_sec(st['time']):>7} | {st['tps']:9,.0f} | "
                f"{arc:6.3f} | {br['cal_ce']:6.4f} | {vc:6.4f} | {vc - ref_0:+7.4f} | "
                f"{bk['oov']:6.2f} | {bk['1..9']:6.2f} | {bk['10..99']:6.2f} | {bk['100..999']:8.2f} | {bk['>=1000']:6.4f}"
            )


if __name__ == "__main__":
    main()