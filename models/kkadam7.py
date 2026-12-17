# gzip_sieve_suite.py
from dataclasses import dataclass, replace
import math
import time
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kmeans_v11,
    kfinder_v11,
    kvars_fit,
    kvars_reproject_step,
    triton_reproject_engine_step,
)
import parts.utils as utils

PoincareSOAPOptimizer = None
_OPT_SOURCE = "builtin_fallback"
for _mod in (
    "models.non_ml.triton_poincare_soap3",
    "models.triton_poincare_soap3",
    "parts.triton_poincare_soap3",
    "optimizers.triton_poincare_soap3",
    "triton_poincare_soap3",
):
    try:
        PoincareSOAPOptimizer = getattr(__import__(_mod, fromlist=["PoincareSOAPOptimizer"]), "PoincareSOAPOptimizer")
        _OPT_SOURCE = _mod
        break
    except Exception:
        pass

if PoincareSOAPOptimizer is None:
    class PoincareSOAPOptimizer(torch.optim.Optimizer):
        def __init__(self, params, lr=2e-3, betas=(0.0, 0.95), eps=1e-8, weight_decay=0.01, gamma=1e-4, **kwargs):
            super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, gamma=gamma))

        @torch.no_grad()
        def step(self, closure=None):
            for group in self.param_groups:
                lr, wd, eps, gamma = group["lr"], group["weight_decay"], group["eps"], group["gamma"]
                b1, b2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        rms0 = max(float(p.data.float().pow(2).mean().sqrt().item()), 1e-2)
                        st["rt"] = 6.0 * rms0 + 1e-6
                        if p.ndim >= 2:
                            m, n = p.reshape(-1, p.shape[-1]).shape
                            st["vl"] = torch.zeros(m, device=p.device, dtype=torch.float32)
                            st["vr"] = torch.zeros(n, device=p.device, dtype=torch.float32)
                        else:
                            st["v"] = torch.zeros_like(p, dtype=torch.float32)
                        if b1 > 0.0:
                            st["m"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    t = st["step"]
                    if p.ndim >= 2:
                        g2 = g.reshape(-1, p.shape[-1])
                        g2 = g2 / torch.sqrt((g2 * g2).mean() + 1e-8)
                        r, c = (g2 * g2).mean(dim=1), (g2 * g2).mean(dim=0)
                        st["vl"].mul_(b2).add_(r, alpha=1.0 - b2)
                        st["vr"].mul_(b2).add_(c, alpha=1.0 - b2)
                        bc2 = 1.0 - (b2 ** t)
                        vl_h, vr_h = st["vl"] / bc2, st["vr"] / bc2
                        v_hat = (vl_h.unsqueeze(1) * vr_h.unsqueeze(0)) / vl_h.mean().clamp(min=1e-16)
                        m_use = g2 if b1 <= 0.0 else st["m"].mul_(b1).add_(g, alpha=1.0 - b1).reshape_as(g2) / (1.0 - b1 ** t)
                        upd = (m_use / (v_hat.sqrt() + eps)).reshape_as(p)
                    else:
                        g = g / torch.sqrt((g * g).mean() + 1e-8)
                        st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                        v_hat = st["v"] / (1.0 - b2 ** t)
                        m_use = g if b1 <= 0.0 else st["m"].mul_(b1).add_(g, alpha=1.0 - b1) / (1.0 - b1 ** t)
                        upd = m_use / (v_hat.sqrt() + eps)

                    pf = p.data.float()
                    x = pf / st["rt"]
                    s = torch.sqrt(x * x + 0.1)
                    k = x / (s + 1.0)
                    kp = (0.1 + s) / (s * (s + 1.0) ** 2 * st["rt"])
                    omk2 = 1.0 - k * k
                    f_ngd = gamma * (k * kp * omk2) / (kp * kp + omk2 * omk2 + 1e-12)
                    p.data.copy_((pf * (1.0 - lr * wd) - lr * (upd + f_ngd)).to(p.dtype))


@dataclass(frozen=True)
class Config:
    dataset: str = "openwebtext"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 1337
    batch_size: int = 64
    block_size: int = 64
    vocab_size: int = 50304
    always_byte: bool = False

    # Architecture Flags
    use_sppmi: bool = False
    use_soft_boundaries: bool = False
    use_sense_collapse: bool = False
    use_clusters: bool = True
    use_soap_sieve: bool = False
    use_tied_res32: bool = False

    # Dimensions & Capacities
    d_rand: int = 128
    d_sem: int = 64
    d_res: int = 32
    k_macro: int = 256
    k_flow: int = 96
    k_sem_flow: int = 64
    k_micro_max: int = 128
    k_hub: int = 16
    k_wcls: int = 256

    # Schedule
    max_iters: int = 10000
    eval_interval: int = 1000
    eval_iters: int = 16
    reproj_interval: int = 50
    v11_sub_n: int = 16384
    kvars_sub_n: int = 32768
    polish_steps: int = 3
    robust_cap_q: float | None = 0.95
    sppmi_batches: int = 256

    # Ring & Routing
    nonml_ring_tokens: int = 65536
    train_knn_cap: int = 16384
    nonml_tau_route: float = 0.08
    nonml_tau_knn: float = 0.07
    nonml_gzip_alpha: float = 1.25
    nonml_max_ngrams: int = 2_000_000

    # Semantics, Collapse & In-Context
    dist_head_scale: float = 8.0
    dist_head_mix: float = 0.20
    dist_shrinkage: float = 4.0
    wcls_init_step: int = 400
    sem_init_step: int = 500
    sense_lr: float = 0.03
    in_ctx_tau: float = 0.12
    in_ctx_val_mix: float = 0.35
    in_ctx_copy_mix: float = 0.25

    # SOAP Sieve Composer
    soap_lr: float = 2e-3
    soap_wd: float = 0.01
    soap_gamma: float = 1e-4
    soap_start_step: int = 120
    soap_b_sub: int = 16
    sieve_reg_w: float = 0.05


BASE_CFG = Config()

EXPERIMENTS = {
    "fixed_kvars_base": (
        True,
        replace(BASE_CFG),
    ),
    "nonml_soft_sieve": (
        True,
        replace(
            BASE_CFG,
            use_sppmi=True,
            use_soft_boundaries=True,
            use_sense_collapse=True,
            nonml_tau_route=0.16,
            nonml_tau_knn=0.10,
            sem_init_step=200,
        ),
    ),
    "hybrid_sieve_v2": (
        True,
        replace(
            BASE_CFG,
            use_sppmi=True,
            use_soft_boundaries=True,
            use_clusters=True,
            use_soap_sieve=True,
            use_tied_res32=False,
            nonml_tau_route=0.14,
            sem_init_step=200,
        ),
    ),
    "ml_sieve_no_clust": (
        True,
        replace(
            BASE_CFG,
            use_sppmi=True,
            use_soft_boundaries=True,
            use_clusters=False,
            use_soap_sieve=True,
            use_tied_res32=True,
        ),
    ),
}

decode, vocab_size = utils.get_meta(BASE_CFG.dataset, always_byte=BASE_CFG.always_byte)
get_batch = utils.get_get_batch(BASE_CFG.block_size, BASE_CFG.batch_size, BASE_CFG.dataset, BASE_CFG.device)


# =====================================================================
# Shared Math Primitives & SPPMI-SVD
# =====================================================================

def smooth_softsign(x: torch.Tensor, delta: float = 0.1) -> torch.Tensor:
    return x / (torch.sqrt(x * x + delta) + 1.0)


_SPIRAL_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
_CAUSAL_EXP_CACHE: dict[tuple[int, float, bool, torch.device], torch.Tensor] = {}


def _get_spiral_mats(T: int, n_pairs: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (T, n_pairs, device)
    cached = _SPIRAL_CACHE.get(key)
    if cached is not None:
        return cached
    n_fast = n_pairs // 2
    n_meso = n_pairs // 4
    n_slow = n_pairs - n_fast - n_meso
    alphas = torch.cat([
        torch.linspace(0.35, 0.70, n_fast, device=device),
        torch.linspace(0.12, 0.28, n_meso, device=device),
        torch.linspace(0.03, 0.09, n_slow, device=device),
    ])
    omegas = torch.cat([
        torch.linspace(0.30, 2.35, n_fast, device=device),
        torch.linspace(0.10, 0.65, n_meso, device=device),
        torch.linspace(0.02, 0.20, n_slow, device=device),
    ])
    idx = torch.arange(T, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    mask = (diff >= 0).float()
    d_pos = diff.clamp(min=0).float()
    env = torch.exp(-alphas[:, None, None] * d_pos[None, :, :]) * mask[None, :, :]
    ang = omegas[:, None, None] * d_pos[None, :, :]
    C_mat = (env * torch.cos(ang)).contiguous()
    S_mat = (env * torch.sin(ang)).contiguous()
    _SPIRAL_CACHE[key] = (C_mat, S_mat)
    return C_mat, S_mat


def _get_causal_exp_mat(T: int, gamma: float, strict: bool, device: torch.device) -> torch.Tensor:
    key = (T, gamma, strict, device)
    mat = _CAUSAL_EXP_CACHE.get(key)
    if mat is None:
        idx = torch.arange(T, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = (diff > 0) if strict else (diff >= 0)
        mat = torch.where(mask, gamma ** diff.clamp(min=0).float(), 0.0).contiguous()
        _CAUSAL_EXP_CACHE[key] = mat
    return mat


def apply_complex_spiral(x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    C_all, S_all = _get_spiral_mats(max(T, 64), D // 2, x.device)
    C = C_all[:, :T, :T].to(x.dtype)
    S = S_all[:, :T, :T].to(x.dtype)
    u, v = x[..., 0::2], x[..., 1::2]
    u_out = torch.einsum("ktj,bjk->btk", C, u) - torch.einsum("ktj,bjk->btk", S, v)
    v_out = torch.einsum("ktj,bjk->btk", S, u) + torch.einsum("ktj,bjk->btk", C, v)
    return torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)


def build_local_flow(s_seq: torch.Tensor, e_seq: torch.Tensor, include_macro: bool = True):
    _, _, D = s_seq.shape
    d_fast = D // 2 if include_macro else D
    e_prev = torch.cat([torch.zeros_like(e_seq[:, :1, :]), e_seq[:, :-1, :]], dim=1)
    pair_bind = smooth_softsign(e_seq * e_prev, delta=0.1)
    z_fast = F.normalize(s_seq[..., :d_fast] + 0.25 * pair_bind[..., :d_fast], dim=-1)
    v_fast = z_fast - torch.cat([torch.zeros_like(z_fast[:, :1, :]), z_fast[:, :-1, :]], dim=1)
    a_fast = v_fast - torch.cat([torch.zeros_like(v_fast[:, :1, :]), v_fast[:, :-1, :]], dim=1)
    tau_flow = F.normalize(torch.cat([0.60 * z_fast, 0.30 * v_fast, 0.10 * a_fast], dim=-1), dim=-1)
    if not include_macro:
        return tau_flow
    z_macro = F.normalize(s_seq + 0.20 * pair_bind, dim=-1)
    return z_macro, tau_flow, z_fast


@torch.no_grad()
def build_sppmi_basis(
    batches: list[tuple[torch.Tensor, torch.Tensor]], V_sz: int, d_dim: int, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-BP asymmetric Shifted-PPMI + Randomized SVD -> (U_left, V_right)."""
    t0 = time.perf_counter()
    g = torch.Generator(device=device).manual_seed(seed + 777)
    E_fallback = F.normalize(torch.randn((V_sz, d_dim), generator=g, device=device, dtype=torch.float32), dim=-1)

    keys_l, wts_l = [], []
    row_c = torch.zeros((V_sz,), device=device, dtype=torch.float32)
    col_c = torch.zeros((V_sz,), device=device, dtype=torch.float32)
    tot_w = 0.0

    for bx, _ in batches:
        B, T = bx.shape
        for off in range(1, 5):
            if T <= off:
                continue
            src = bx[:, :-off].reshape(-1)
            dst = bx[:, off:].reshape(-1)
            w = 1.0 / float(off)
            keys_l.append((src << 16) | dst)
            wts_l.append(torch.full((src.numel(),), w, device=device, dtype=torch.float32))
            row_c.index_add_(0, src, wts_l[-1])
            col_c.index_add_(0, dst, wts_l[-1])
            tot_w += w * float(src.numel())

    all_k = torch.cat(keys_l)
    all_w = torch.cat(wts_l)
    order = torch.argsort(all_k)
    sk, sw = all_k[order], all_w[order]
    uk, inv = torch.unique_consecutive(sk, return_inverse=True)
    uw = torch.zeros(uk.shape[0], device=device, dtype=torch.float32)
    uw.index_add_(0, inv, sw)

    rows = uk >> 16
    cols = uk & 0xFFFF
    denom = row_c[rows].clamp(min=1.0) * col_c[cols].clamp(min=1.0)
    pmi = torch.log((uw * tot_w) / denom) - math.log(2.0)
    keep = pmi > 0.0
    rows, cols, vals = rows[keep], cols[keep], pmi[keep]

    idx = torch.stack([rows, cols], dim=0)
    A_sp = torch.sparse_coo_tensor(idx, vals, size=(V_sz, V_sz), device=device).coalesce()
    A_t = torch.sparse_coo_tensor(torch.stack([cols, rows], dim=0), vals, size=(V_sz, V_sz), device=device).coalesce()

    q_ov = d_dim + 16
    Omega = torch.randn((V_sz, q_ov), generator=g, device=device, dtype=torch.float32)
    Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Omega))
    for _ in range(3):
        Z, _ = torch.linalg.qr(torch.sparse.mm(A_t, Y))
        Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Z))
    B_mat = torch.sparse.mm(A_t, Y).t()
    Ub, S, Vh = torch.linalg.svd(B_mat, full_matrices=False)
    s_sqrt = torch.sqrt(S[:d_dim].clamp(min=1e-6))
    U_raw = (Y @ Ub)[:, :d_dim] * s_sqrt.unsqueeze(0)
    V_raw = Vh[:d_dim, :].t() * s_sqrt.unsqueeze(0)

    U_sem = F.normalize(U_raw + 0.05 * E_fallback, dim=-1)
    V_sem = F.normalize(V_raw + 0.05 * E_fallback, dim=-1)
    print(f"[SPPMI-SVD] built ({V_sz}x{d_dim}, nnz={vals.numel():,}) in {time.perf_counter() - t0:.2f}s")
    return U_sem, V_sem


# =====================================================================
# GPU Sorted N-Gram Table
# =====================================================================

class _GPUSortedNGramTable:
    def __init__(self, device: torch.device, max_entries: int):
        self.dev = device
        self.max_entries = max_entries
        self.reset()

    def reset(self):
        self.full_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
        self.full_c = torch.empty((0,), dtype=torch.float32, device=self.dev)
        self.ctx_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
        self.ctx_tot = torch.empty((0,), dtype=torch.float32, device=self.dev)
        self._buf: list[torch.Tensor] = []

    def push(self, keys: torch.Tensor):
        if keys.numel() > 0:
            self._buf.append(keys)

    @torch.no_grad()
    def flush(self):
        if not self._buf:
            return
        new_k = torch.cat(self._buf, dim=0)
        self._buf.clear()
        uk, uc = torch.unique(new_k, return_counts=True)
        if self.full_k.numel() == 0:
            self.full_k, self.full_c = uk, uc.float()
        else:
            all_k = torch.cat([self.full_k, uk])
            all_c = torch.cat([self.full_c, uc.float()])
            order = torch.argsort(all_k)
            sk, sc = all_k[order], all_c[order]
            uniq_k, inv = torch.unique_consecutive(sk, return_inverse=True)
            uniq_c = torch.zeros(uniq_k.shape[0], device=self.dev, dtype=torch.float32)
            uniq_c.index_add_(0, inv, sc)
            self.full_k, self.full_c = uniq_k, uniq_c

        if self.full_k.shape[0] > self.max_entries:
            keep = self.full_c >= 2.0
            if int(keep.sum().item()) > self.max_entries:
                top_idx = torch.sort(torch.topk(self.full_c, k=self.max_entries, sorted=False).indices).values
                self.full_k, self.full_c = self.full_k[top_idx], self.full_c[top_idx]
            else:
                self.full_k, self.full_c = self.full_k[keep], self.full_c[keep]

        if self.full_k.numel() > 0:
            ctx_all = self.full_k >> 16
            ck, inv = torch.unique_consecutive(ctx_all, return_inverse=True)
            ct = torch.zeros(ck.shape[0], device=self.dev, dtype=torch.float32)
            ct.index_add_(0, inv, self.full_c)
            self.ctx_k, self.ctx_tot = ck, ct
        else:
            self.ctx_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
            self.ctx_tot = torch.empty((0,), dtype=torch.float32, device=self.dev)

    @torch.no_grad()
    def lookup_probs(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ctx_k.numel() == 0:
            z = torch.zeros_like(target, dtype=torch.float32)
            return z, z
        pos_c = torch.searchsorted(self.ctx_k, ctx_query).clamp(max=self.ctx_k.numel() - 1)
        tot = torch.where(valid_mask & (self.ctx_k[pos_c] == ctx_query), self.ctx_tot[pos_c], 0.0)
        full_q = (ctx_query << 16) | target
        pos_f = torch.searchsorted(self.full_k, full_q).clamp(max=self.full_k.numel() - 1)
        hit = torch.where(valid_mask & (self.full_k[pos_f] == full_q), self.full_c[pos_f], 0.0)
        p = torch.where(tot > 0.0, hit / tot.clamp(min=1.0), 0.0)
        return p, tot

    @torch.no_grad()
    def get_continuations(self, ctx_val: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.full_k.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=self.dev)
            return empty, empty.float(), 0.0
        lo = int(torch.searchsorted(self.full_k, ctx_val << 16, right=False).item())
        hi = int(torch.searchsorted(self.full_k, (ctx_val + 1) << 16, right=False).item())
        if hi <= lo:
            empty = torch.empty((0,), dtype=torch.long, device=self.dev)
            return empty, empty.float(), 0.0
        toks = self.full_k[lo:hi] & 0xFFFF
        cnts = self.full_c[lo:hi]
        return toks, cnts, float(cnts.sum().item())


# =====================================================================
# 2-Layer RoPE Context-Sieve Composer (+ Optional Rank-32 Weight-Tied Residual)
# =====================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, T, hd = q.shape
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=q.device, dtype=torch.float32) / float(hd)))
    freqs = torch.outer(torch.arange(T, device=q.device, dtype=torch.float32), inv_freq)
    cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    qr = torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)
    kr = torch.stack([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).flatten(-2)
    return qr, kr


class RoPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn_out = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 4 * d_model, bias=False)
        self.w3 = nn.Linear(2 * d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        hn = self.norm1(h)
        q, k, v = self.qkv(hn).view(B, T, 3, self.n_heads, D // self.n_heads).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope(q, k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.attn_out(attn.transpose(1, 2).reshape(B, T, D))
        g, u = self.w12(self.norm2(h)).chunk(2, dim=-1)
        return h + self.w3(F.silu(g) * u)


class SieveFlowComposer(nn.Module):
    """Context-observed superposition sieve + 2-layer RoPE transformer + expert gate."""

    def __init__(self, d_sem_in: int, d_flow_in: int, n_scalars: int, n_experts: int, vocab_sz: int, d_res: int, use_tied_res: bool, use_clusters: bool):
        super().__init__()
        self.use_tied_res = use_tied_res
        self.use_clusters = use_clusters

        # Superposition Sieve: incoming context observes & collapses token superposition
        self.sieve_net = nn.Linear(d_sem_in * 2, d_sem_in)
        d_tok_res = d_res if use_tied_res else 0
        if use_tied_res:
            self.E_res_tied = nn.Parameter(torch.randn(vocab_sz, d_res) * 0.02)
            self.to_q_res = nn.Linear(128, d_res)
        else:
            self.E_res_tied = None
            self.to_q_res = None

        d_in = d_sem_in + d_tok_res + d_sem_in + d_flow_in + d_sem_in + n_scalars
        self.in_proj = nn.Linear(d_in, 128)
        self.blocks = nn.ModuleList([RoPEBlock(128, n_heads=4), RoPEBlock(128, n_heads=4)])
        self.norm_f = RMSNorm(128)
        self.to_q = nn.Linear(128, d_sem_in)
        self.to_scale = nn.Linear(128, 1)
        self.to_alpha_clust = nn.Linear(128, 1) if use_clusters else None
        self.to_gate = nn.Linear(128, n_experts)

    def forward(
        self, bx: torch.Tensor, e_sem: torch.Tensor, zm: torch.Tensor, fl: torch.Tensor, v_ctx: torch.Tensor, scalars: torch.Tensor
    ):
        zm_prev = torch.cat([torch.zeros_like(zm[:, :1, :]), zm[:, :-1, :]], dim=1)
        sieve_mask = 2.0 * torch.sigmoid(self.sieve_net(torch.cat([zm_prev, v_ctx], dim=-1)))
        e_collapsed = F.normalize(e_sem * sieve_mask, dim=-1)

        parts = [e_collapsed, zm, fl, v_ctx, scalars]
        if self.use_tied_res:
            parts.insert(1, self.E_res_tied[bx])
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_f(h)

        q_ml = F.normalize(zm + 0.5 * self.to_q(h), dim=-1)
        q_res = self.to_q_res(h) if self.use_tied_res else None
        scale_ml = 8.0 * F.softplus(1.0 + self.to_scale(h).squeeze(-1))
        alpha_clust = torch.sigmoid(self.to_alpha_clust(h).squeeze(-1)) if self.use_clusters else None
        gate_logits = self.to_gate(h)
        return e_collapsed, q_ml, q_res, scale_ml, alpha_clust, gate_logits


# =====================================================================
# Unified Model
# =====================================================================

class SieveSuiteLM:
    def __init__(self, cfg: Config, sppmi_uv: tuple[torch.Tensor, torch.Tensor] | None = None):
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        V, dr = cfg.vocab_size, cfg.d_rand
        d_flow = 3 * (dr // 2)
        d_sem_flow = 3 * cfg.d_sem

        g = torch.Generator(device=self.dev).manual_seed(cfg.seed)
        self.E_rand = F.normalize(torch.randn((V, dr), generator=g, device=self.dev, dtype=torch.float32), dim=-1)
        self.C_portal = F.normalize(torch.randn((cfg.k_hub, d_flow), generator=g, device=self.dev, dtype=torch.float32), dim=-1)
        self.P_sem = torch.linalg.qr(torch.randn((dr, cfg.d_sem), generator=g, device=self.dev, dtype=torch.float32))[0]

        if sppmi_uv is not None and cfg.use_sppmi:
            self.U_sem, self.V_sem = sppmi_uv
            self.E_base = F.normalize(0.75 * self.U_sem + 0.25 * self.E_rand, dim=-1)
            self.W_dist = self.V_sem.clone()
        else:
            self.U_sem = None
            self.V_sem = None
            self.E_base = self.E_rand
            self.W_dist = self.E_rand.clone()

        # 2-Sense Superposition Collapse Bank
        if cfg.use_sense_collapse:
            src_64 = (self.U_sem if self.U_sem is not None else self.E_rand)[:, :cfg.d_sem]
            eps = F.normalize(torch.randn((V, cfg.d_sem), generator=g, device=self.dev, dtype=torch.float32), dim=-1)
            s0 = F.normalize(src_64 + 0.20 * eps, dim=-1)
            s1 = F.normalize(src_64 - 0.20 * eps, dim=-1)
            self.W_sense = torch.stack([s0, s1], dim=1)  # [V, 2, d_sem]
        else:
            self.W_sense = None

        # Cluster States
        self.C_macro: torch.Tensor | None = None
        self.macro_cnt = torch.zeros((cfg.k_macro, V), device=self.dev, dtype=torch.float32) if cfg.use_clusters else None
        self.macro_probs: torch.Tensor | None = None

        self.M_flow: torch.Tensor | None = None
        self.V_flow: torch.Tensor | None = None
        self.w_flow: torch.Tensor | None = None
        self.r1_flow = None
        self.flow_cnt = torch.zeros((cfg.k_flow, V), device=self.dev, dtype=torch.float32) if cfg.use_clusters else None
        self.flow_probs: torch.Tensor | None = None
        self._kvars_cache = None
        self.flow_d2_med = torch.tensor(float(d_flow), device=self.dev)
        self.flow_d2_scale = torch.tensor(math.sqrt(2.0 * d_flow), device=self.dev)

        self.C_micro: torch.Tensor | None = None
        self.micro_cnt: torch.Tensor | None = None
        self.micro_probs: torch.Tensor | None = None

        self.E_sem_chan: torch.Tensor | None = None
        self.M_sem: torch.Tensor | None = None
        self.V_sem_k: torch.Tensor | None = None
        self.w_sem: torch.Tensor | None = None
        self.r1_sem = None
        self.sem_cnt: torch.Tensor | None = None
        self.sem_probs: torch.Tensor | None = None
        self._sem_cache = None

        self.uni_cnt = torch.full((V,), 0.5, device=self.dev, dtype=torch.float32)
        self.tok_ctx_sum = torch.zeros((V, dr), device=self.dev, dtype=torch.float32)

        self.word_cls: torch.Tensor | None = None
        self.wcls_top_i: torch.Tensor | None = None
        self.wcls_top_w: torch.Tensor | None = None
        self.wcls_bi_cnt: torch.Tensor | None = None
        self.wcls_bi_tot: torch.Tensor | None = None
        self.wcls_bi_probs: torch.Tensor | None = None

        # 65K Ring Buffer
        cap = cfg.nonml_ring_tokens
        self.ring_zf = torch.empty((cap, dr), device=self.dev, dtype=torch.float16)
        self.ring_flow = torch.empty((cap, d_flow), device=self.dev, dtype=torch.float16)
        self.ring_micro = torch.empty((cap, dr // 2), device=self.dev, dtype=torch.float16)
        self.ring_sem = torch.empty((cap, d_sem_flow), device=self.dev, dtype=torch.float16) if (cfg.use_clusters and (cfg.use_sense_collapse or cfg.use_sppmi)) else None
        self.ring_y = torch.empty((cap,), device=self.dev, dtype=torch.long)
        self.ring_ctx16 = torch.empty((cap, 16), device=self.dev, dtype=torch.int32)
        self.ring_ptr = 0
        self.ring_len = 0

        # GPU Sorted N-Gram Tables
        self.t_bi = _GPUSortedNGramTable(self.dev, cfg.nonml_max_ngrams)
        self.t_tri = _GPUSortedNGramTable(self.dev, cfg.nonml_max_ngrams)
        self.t_quad = _GPUSortedNGramTable(self.dev, cfg.nonml_max_ngrams)
        self.t_skip = _GPUSortedNGramTable(self.dev, cfg.nonml_max_ngrams)
        self.t_cmbi = _GPUSortedNGramTable(self.dev, cfg.nonml_max_ngrams) if cfg.use_clusters else None
        self.t_wctri = _GPUSortedNGramTable(self.dev, cfg.nonml_max_ngrams)

        # Optional SOAP Sieve Composer
        if cfg.use_soap_sieve:
            n_exp = 10 if cfg.use_clusters else 7
            n_sc = 6 if cfg.use_clusters else 5
            self.composer = SieveFlowComposer(
                d_sem_in=dr,
                d_flow_in=d_flow,
                n_scalars=n_sc,
                n_experts=n_exp,
                vocab_sz=V,
                d_res=cfg.d_res,
                use_tied_res=cfg.use_tied_res32,
                use_clusters=cfg.use_clusters,
            ).to(self.dev)
            self.opt = PoincareSOAPOptimizer(
                self.composer.parameters(),
                lr=cfg.soap_lr,
                betas=(0.0, 0.95),
                weight_decay=cfg.soap_wd,
                gamma=cfg.soap_gamma,
                cov_freq=20,
                kron_freq=100,
                v_factor="soap",
                use_grms=True,
            )
            self.n_trainable = sum(p.numel() for p in self.composer.parameters())
        else:
            self.composer = None
            self.opt = None
            self.n_trainable = 0

        self._dirty_eval_cache = True
        if cfg.use_sppmi:
            self._build_word_classes()

    @staticmethod
    def _hash4(w_2: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
        mask46 = (1 << 46) - 1
        return ((w_2 * 1315423911) ^ (w0 * 2654435761) ^ (w1 * 2246822519)) & mask46

    @staticmethod
    def _krein_score(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        split = (A.shape[-1] * 3) // 4
        return A[..., :split] @ B[..., :split].T - 0.5 * F.relu(-(A[..., split:] @ B[..., split:].T))

    @staticmethod
    def _krein_pair_batch(A: torch.Tensor) -> torch.Tensor:
        split = (A.shape[-1] * 3) // 4
        return torch.bmm(A[..., :split], A[..., :split].transpose(1, 2)) - 0.5 * F.relu(
            -torch.bmm(A[..., split:], A[..., split:].transpose(1, 2))
        )

    @staticmethod
    def _build_cache_dict(M, V_diag, w, r1):
        Mf = M.float()
        Vs = V_diag.float().clamp(min=1e-4)
        inv_V = 1.0 / Vs
        log_det_diag = torch.log(Vs).sum(dim=1)
        log_prior = torch.log(w.float().clamp(min=1e-6))
        M_inv_V = Mf * inv_V
        M_sq_inv_V = (Mf * M_inv_V).sum(dim=1)
        if r1 is not None:
            tilde_U, lam1, lam_perp = r1
            tilde_U = tilde_U.float()
            lam1 = lam1.float().clamp(min=1e-4)
            lam_perp = lam_perp.float().clamp(min=1e-4)
            eta = (1.0 / lam_perp) - (1.0 / lam1)
            Q_r1 = torch.sqrt(eta.clamp(min=0.0)).unsqueeze(1) * tilde_U * torch.sqrt(inv_V)
            D = float(Mf.shape[1])
            log_det_r1 = torch.log(lam1) + (D - 1.0) * torch.log(lam_perp)
            M_Q_r1 = (Mf * Q_r1).sum(dim=1)
            const_term = -0.5 * (M_sq_inv_V - M_Q_r1 * M_Q_r1 + log_det_diag + log_det_r1) + log_prior
        else:
            Q_r1, M_Q_r1 = None, None
            const_term = -0.5 * (M_sq_inv_V + log_det_diag) + log_prior
        return {
            "inv_V": inv_V, "M_inv_V": M_inv_V, "M_sq_inv_V": M_sq_inv_V,
            "Q_r1": Q_r1, "M_Q_r1": M_Q_r1, "const_term": const_term,
        }

    @staticmethod
    def _kvars_topk_with(c, X: torch.Tensor, k_top: int = 4):
        inv_V = c["inv_V"]
        X_sq = (X * X) @ inv_V.T
        X_M = X @ c["M_inv_V"].T
        d2_diag = X_sq - 2.0 * X_M + c["M_sq_inv_V"].unsqueeze(0)
        if c["Q_r1"] is not None:
            proj = X @ c["Q_r1"].T - c["M_Q_r1"].unsqueeze(0)
            d2 = (d2_diag - proj * proj).clamp(min=0.0)
            scores = -0.5 * (X_sq - 2.0 * X_M - (X @ c["Q_r1"].T) ** 2 + 2.0 * (X @ c["Q_r1"].T) * c["M_Q_r1"].unsqueeze(0)) + c["const_term"].unsqueeze(0)
        else:
            d2 = d2_diag.clamp(min=0.0)
            scores = -0.5 * (X_sq - 2.0 * X_M) + c["const_term"].unsqueeze(0)
        top_v, top_i = torch.topk(scores, k=min(k_top, scores.shape[1]), dim=-1)
        min_d2 = d2.gather(1, top_i[:, :1]).squeeze(1)
        return top_v, top_i, min_d2

    @torch.no_grad()
    def _build_kvars_cache(self):
        if self.M_flow is None:
            return
        self._kvars_cache = self._build_cache_dict(self.M_flow, self.V_flow, self.w_flow, self.r1_flow)
        if self.ring_len >= 512:
            samp = self.ring_flow[:self.ring_len][-min(4096, self.ring_len):].float()
            _, _, min_d2 = self._kvars_topk_with(self._kvars_cache, samp, k_top=1)
            med = min_d2.median()
            self.flow_d2_med = med
            self.flow_d2_scale = (1.4826 * (min_d2 - med).abs().median()).clamp(min=1.0)

    @torch.no_grad()
    def _encode_coupled_flows(self, idx: torch.Tensor):
        e_seq = self.E_base[idx]
        s_seq = apply_complex_spiral(e_seq)
        z_macro, tau_flow, z_micro = build_local_flow(s_seq, e_seq, include_macro=True)

        B, T, _ = tau_flow.shape
        M_c = _get_causal_exp_mat(max(T, self.cfg.block_size), 0.93, strict=True, device=self.dev)[:T, :T]
        k_scores = self._krein_score(tau_flow.reshape(-1, tau_flow.shape[-1]), self.C_portal).view(B, T, -1)
        w_hub = F.softmax(k_scores / 0.12, dim=-1)
        hub_mem = torch.einsum("tj,bjk,bjd->btkd", M_c, w_hub, tau_flow)
        tau_coupled = F.normalize(tau_flow + 0.18 * (w_hub.unsqueeze(-1) * hub_mem).sum(dim=2), dim=-1)

        tau_sem = None
        p_col = None
        z_prev = None
        if self.W_sense is not None:
            z_prev = torch.cat([torch.zeros_like(z_macro[:, :1, :self.cfg.d_sem]), z_macro[:, :-1, :self.cfg.d_sem]], dim=1)
            senses = self.W_sense[idx]  # [B, T, 2, d_sem]
            sc_col = (z_prev.unsqueeze(2) * senses).sum(dim=-1)
            p_col = F.softmax(sc_col / 0.15, dim=-1)
            e_col = F.normalize((p_col.unsqueeze(-1) * senses).sum(dim=2), dim=-1)
            ss = apply_complex_spiral(e_col)
            tau_sem = build_local_flow(ss, e_col, include_macro=False)
        elif self.E_sem_chan is not None:
            es = self.E_sem_chan[idx]
            ss = apply_complex_spiral(es)
            tau_sem = build_local_flow(ss, es, include_macro=False)
        return z_macro, tau_coupled, z_micro, tau_sem, p_col, z_prev

    @torch.no_grad()
    def _in_ctx_attention(self, tau: torch.Tensor, tau_sem: torch.Tensor | None, bx: torch.Tensor, by: torch.Tensor | None = None):
        B, T, _ = tau.shape
        if T < 2:
            return torch.zeros((B, T, self.cfg.d_rand), device=self.dev), torch.zeros((B, T), device=self.dev), None
        raw_sim = self._krein_pair_batch(tau)
        if tau_sem is not None:
            raw_sim = 0.65 * raw_sim + 0.35 * self._krein_pair_batch(tau_sem)
        mask_lt = torch.tril(torch.ones((T, T), device=self.dev, dtype=torch.bool), diagonal=-1)
        scores = raw_sim.masked_fill(~mask_lt.unsqueeze(0), -1e4)
        A = F.softmax(scores / self.cfg.in_ctx_tau, dim=-1)
        A[:, 0, :] = 0.0
        max_sim = scores.max(dim=-1).values
        max_sim[:, 0] = -1e4
        gate = torch.sigmoid((max_sim - 0.55) * 8.0)
        next_tok = torch.cat([bx[:, 1:], bx[:, :1]], dim=1)
        v_ctx = torch.bmm(A, self.W_dist[next_tok])
        p_induct = None
        if by is not None:
            match = (next_tok.unsqueeze(1) == by.unsqueeze(2)) & mask_lt.unsqueeze(0)
            p_induct = (A * match.float()).sum(dim=-1)
        return v_ctx, gate, p_induct

    @torch.no_grad()
    def _push_ring(self, zf_f, fl_f, mi_f, sem_f, y_f, ctx16_f):
        n = y_f.shape[0]
        cap = self.ring_y.shape[0]
        zf_h, fl_h, mi_h = zf_f.half(), fl_f.half(), mi_f.half()
        sem_h = sem_f.half() if (self.ring_sem is not None and sem_f is not None) else None
        if n >= cap:
            self.ring_zf.copy_(zf_h[-cap:]); self.ring_flow.copy_(fl_h[-cap:]); self.ring_micro.copy_(mi_h[-cap:])
            if sem_h is not None: self.ring_sem.copy_(sem_h[-cap:])
            self.ring_y.copy_(y_f[-cap:]); self.ring_ctx16.copy_(ctx16_f[-cap:])
            self.ring_ptr, self.ring_len = 0, cap
            return
        end = self.ring_ptr + n
        if end <= cap:
            self.ring_zf[self.ring_ptr:end].copy_(zf_h); self.ring_flow[self.ring_ptr:end].copy_(fl_h)
            self.ring_micro[self.ring_ptr:end].copy_(mi_h)
            if sem_h is not None: self.ring_sem[self.ring_ptr:end].copy_(sem_h)
            self.ring_y[self.ring_ptr:end].copy_(y_f); self.ring_ctx16[self.ring_ptr:end].copy_(ctx16_f)
        else:
            first = cap - self.ring_ptr
            self.ring_zf[self.ring_ptr:].copy_(zf_h[:first]); self.ring_flow[self.ring_ptr:].copy_(fl_h[:first])
            self.ring_micro[self.ring_ptr:].copy_(mi_h[:first])
            if sem_h is not None: self.ring_sem[self.ring_ptr:].copy_(sem_h[:first])
            self.ring_y[self.ring_ptr:].copy_(y_f[:first]); self.ring_ctx16[self.ring_ptr:].copy_(ctx16_f[:first])
            rem = n - first
            self.ring_zf[:rem].copy_(zf_h[first:]); self.ring_flow[:rem].copy_(fl_h[first:])
            self.ring_micro[:rem].copy_(mi_h[first:])
            if sem_h is not None: self.ring_sem[:rem].copy_(sem_h[first:])
            self.ring_y[:rem].copy_(y_f[first:]); self.ring_ctx16[:rem].copy_(ctx16_f[first:])
        self.ring_ptr = end % cap
        self.ring_len = min(cap, self.ring_len + n)

    @torch.no_grad()
    def _refresh_dist_embeds(self):
        if self.cfg.use_sppmi:
            return
        counts = (self.uni_cnt - 0.5).clamp(min=0.0)
        tot_cnt = counts.sum()
        valid = (tot_cnt > 100.0).float()
        mu_ctx = self.tok_ctx_sum.sum(dim=0, keepdim=True) / tot_cnt.clamp(min=100.0)
        centered = self.tok_ctx_sum - counts.unsqueeze(1) * mu_ctx
        self.W_dist.copy_(F.normalize(valid * centered + self.cfg.dist_shrinkage * self.E_rand, dim=-1))

    @torch.no_grad()
    def _build_word_classes(self):
        self._refresh_dist_embeds()
        src = self.U_sem if self.U_sem is not None else self.W_dist
        V = self.cfg.vocab_size
        C_w, assign, _ = kmeans_v11(
            src, k=self.cfg.k_wcls, sub_n=min(self.cfg.v11_sub_n, V),
            metric="spherical", polish_steps=self.cfg.polish_steps,
            return_assign=True, half_x=True, use_graph=(self.dev.type == "cuda"),
        )
        K_w = C_w.shape[0]
        self.word_cls = assign.long()
        if self.cfg.use_soft_boundaries:
            sims = src @ F.normalize(C_w.float(), dim=-1).T
            tv, ti = torch.topk(sims, k=min(3, K_w), dim=-1)
            self.wcls_top_i = ti.long()
            self.wcls_top_w = F.softmax(tv / 0.15, dim=-1)
        self.wcls_bi_cnt = torch.zeros((K_w, V), device=self.dev, dtype=torch.float32)
        self.t_wctri.reset()

    @torch.no_grad()
    def _update_senses(self, bx_f: torch.Tensor, p_col_f: torch.Tensor, z_prev_f: torch.Tensor):
        lr = self.cfg.sense_lr
        # Pull each touched token's senses softly toward z_prev weighted by collapse posterior
        d0 = (lr * p_col_f[:, 0:1]) * (z_prev_f - self.W_sense[bx_f, 0])
        d1 = (lr * p_col_f[:, 1:2]) * (z_prev_f - self.W_sense[bx_f, 1])
        self.W_sense[:, 0].index_add_(0, bx_f, d0)
        self.W_sense[:, 1].index_add_(0, bx_f, d1)
        touched = torch.unique(bx_f)
        s0 = F.normalize(self.W_sense[touched, 0], dim=-1)
        s1 = F.normalize(self.W_sense[touched, 1], dim=-1)
        # Anti-singularity orthogonal sieve: keep senses from collapsing onto one vector
        ov = (s0 * s1).sum(dim=-1, keepdim=True)
        s1 = F.normalize(s1 - 0.15 * ov * s0, dim=-1)
        self.W_sense[touched, 0] = s0
        self.W_sense[touched, 1] = s1

    @torch.no_grad()
    def _init_sem_channel(self):
        n = self.ring_len
        if n < 512:
            return
        if self.W_sense is None:
            self.E_sem_chan = F.normalize(self.U_sem @ self.P_sem, dim=-1)
            for s in range(0, n, 4096):
                e = min(n, s + 4096)
                es = self.E_sem_chan[self.ring_ctx16[s:e].long()]
                ss = apply_complex_spiral(es)
                self.ring_sem[s:e].copy_(build_local_flow(ss, es, include_macro=False)[:, -1, :].half())
        sub_s = slice(max(0, n - self.cfg.kvars_sub_n), n)
        sem_fit = self.ring_sem[sub_s].float()
        yy_fit = self.ring_y[sub_s]
        Ms, Vs, ws, as_, info_s = kvars_fit(
            sem_fit, k_init=min(self.cfg.k_sem_flow, max(8, sem_fit.shape[0] // 16)),
            em_iters=10, auto_merge=False, use_rank1=True,
            rank1_shrink=16.0, robust_cap_q=self.cfg.robust_cap_q,
        )
        self.M_sem, self.V_sem_k, self.w_sem = Ms, Vs, ws
        self.r1_sem = info_s.get("rank1", None)
        self._sem_cache = self._build_cache_dict(Ms, Vs, ws, self.r1_sem)
        self.sem_cnt = torch.zeros((Ms.shape[0], self.cfg.vocab_size), device=self.dev, dtype=torch.float32)
        self.sem_cnt.index_put_((as_, yy_fit), torch.ones_like(yy_fit, dtype=torch.float32), accumulate=True)
        self._dirty_eval_cache = True

    @torch.no_grad()
    def rebuild_clusters_from_ring(self):
        if not self.cfg.use_clusters or self.ring_len < 512:
            return
        n = self.ring_len
        zf = self.ring_zf[:n].float()
        fl = self.ring_flow[:n].float()
        mi = self.ring_micro[:n].float()
        yy = self.ring_y[:n]
        sub_n = min(self.cfg.v11_sub_n, n)
        use_g = self.dev.type == "cuda"

        idx_sub = slice(max(0, n - self.cfg.kvars_sub_n), n)
        M, Vd, cw, af_fit, info = kvars_fit(
            fl[idx_sub], k_init=min(self.cfg.k_flow, max(8, fl[idx_sub].shape[0] // 8)),
            em_iters=10, auto_merge=False, use_rank1=True,
            rank1_shrink=16.0, robust_cap_q=self.cfg.robust_cap_q,
        )
        self.M_flow, self.V_flow, self.w_flow = M, Vd, cw
        self.r1_flow = info.get("rank1", None)
        self._build_kvars_cache()
        self.flow_cnt = torch.zeros((M.shape[0], self.cfg.vocab_size), device=self.dev, dtype=torch.float32)
        self.flow_cnt.index_put_((af_fit, yy[idx_sub]), torch.ones_like(yy[idx_sub], dtype=torch.float32), accumulate=True)

        _, as_, _ = kfinder_v11(
            mi, k_max=self.cfg.k_micro_max, sub_n=sub_n, metric="spherical",
            polish_steps=self.cfg.polish_steps, robust_cap_q=self.cfg.robust_cap_q,
            probe_mode="deterministic",
        )
        K_s = int(as_.max().item()) + 1
        Cs = torch.zeros((K_s, mi.shape[1]), device=self.dev)
        Cs.index_add_(0, as_, mi)
        self.C_micro = F.normalize(Cs, dim=-1)
        self.micro_cnt = torch.zeros((K_s, self.cfg.vocab_size), device=self.dev)
        self.micro_cnt.index_put_((as_, yy), torch.ones_like(yy, dtype=torch.float32), accumulate=True)

        Cm, am, _ = kmeans_v11(
            zf, k=min(self.cfg.k_macro, max(8, n // 16)), sub_n=sub_n,
            metric="spherical", polish_steps=self.cfg.polish_steps,
            return_assign=True, half_x=True, use_graph=use_g,
        )
        self.C_macro = F.normalize(Cm.float(), dim=-1)
        self.macro_cnt = torch.zeros((self.C_macro.shape[0], self.cfg.vocab_size), device=self.dev, dtype=torch.float32)
        self.macro_cnt.index_put_((am, yy), torch.ones_like(yy, dtype=torch.float32), accumulate=True)

        self.C_portal = triton_reproject_engine_step(fl, self.C_portal, sub_n=sub_n, steps=2, metric="spherical")
        self._dirty_eval_cache = True

    @torch.no_grad()
    def reproject_step(self):
        if self.ring_len < 512:
            return
        n = self.ring_len
        sub_n = min(self.cfg.v11_sub_n, n)
        fl = self.ring_flow[:n].float()
        self.C_portal = triton_reproject_engine_step(fl, self.C_portal, sub_n=sub_n, steps=1, metric="spherical")
        if not self.cfg.use_clusters:
            return
        zf = self.ring_zf[:n].float()
        if self.C_macro is not None:
            Cm_new = triton_reproject_engine_step(zf, self.C_macro, sub_n=sub_n, steps=1, metric="spherical")
            if Cm_new.shape[0] == self.C_macro.shape[0]:
                self.C_macro = Cm_new
        if self.M_flow is not None:
            M, Vd, cw, _, info = kvars_reproject_step(
                fl[-min(n, self.cfg.kvars_sub_n):], self.M_flow, self.V_flow, self.w_flow,
                em_iters=2, allow_split=False, auto_merge=False,
                use_rank1=True, rank1_prev=self.r1_flow,
                prior_weight=32.0, robust_cap_q=self.cfg.robust_cap_q,
            )
            if M.shape[0] == self.M_flow.shape[0]:
                self.M_flow, self.V_flow, self.w_flow = M, Vd, cw
                r1_n = info.get("rank1", None)
                self.r1_flow = r1_n if (r1_n is not None and r1_n[0].shape[0] == M.shape[0]) else None
                self._build_kvars_cache()
        if self.M_sem is not None and self.ring_sem is not None:
            Ms, Vs, ws, _, info_s = kvars_reproject_step(
                self.ring_sem[:n][-min(n, self.cfg.kvars_sub_n):].float(), self.M_sem, self.V_sem_k, self.w_sem,
                em_iters=2, allow_split=False, auto_merge=False,
                use_rank1=True, rank1_prev=self.r1_sem,
                prior_weight=32.0, robust_cap_q=self.cfg.robust_cap_q,
            )
            if Ms.shape[0] == self.M_sem.shape[0]:
                self.M_sem, self.V_sem_k, self.w_sem = Ms, Vs, ws
                r1_s = info_s.get("rank1", None)
                self.r1_sem = r1_s if (r1_s is not None and r1_s[0].shape[0] == Ms.shape[0]) else None
                self._sem_cache = self._build_cache_dict(Ms, Vs, ws, self.r1_sem)
        if self.C_micro is not None:
            self.C_micro = triton_reproject_engine_step(self.ring_micro[:n].float(), self.C_micro, sub_n=sub_n, steps=1, metric="spherical")
        self._dirty_eval_cache = True

    @torch.no_grad()
    def _prequential_sieve_features(
        self, bx: torch.Tensor, by: torch.Tensor, zm: torch.Tensor, fl: torch.Tensor, mi: torch.Tensor,
        v_ctx: torch.Tensor, gate_ctx: torch.Tensor, p_induct: torch.Tensor, knn_cap: int | None
    ):
        B, T = bx.shape
        N = B * T
        zm_f, fl_f, mi_f = zm.reshape(N, -1), fl.reshape(N, -1), mi.reshape(N, -1)
        yy_f = by.reshape(N)
        tau = self.cfg.nonml_tau_route
        uni_p = self.uni_cnt / self.uni_cnt.sum()
        uni_y = uni_p[yy_f]

        p_clust_bf = None
        z_ood = torch.zeros((N,), device=self.dev, dtype=torch.float32)
        cm_key = None

        if self.cfg.use_clusters:
            vm, im = torch.topk(self._krein_score(zm_f, self.C_macro), k=min(4, self.C_macro.shape[0]), dim=-1)
            wm = F.softmax(vm / tau, dim=-1).bfloat16()
            pm = (wm.unsqueeze(-1) * self.macro_probs[im]).sum(dim=1)
            cm_key = im[:, 0]

            vf, if_, min_d2 = self._kvars_topk_with(self._kvars_cache, fl_f, k_top=4)
            wf = F.softmax(vf, dim=-1).bfloat16()
            pf = (wf.unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1)
            z_ood = (min_d2 - self.flow_d2_med) / self.flow_d2_scale

            vs, is_ = torch.topk(mi_f @ self.C_micro.T, k=min(3, self.C_micro.shape[0]), dim=-1)
            ws = F.softmax(vs / tau, dim=-1).bfloat16()
            ps = (ws.unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1)

            p_clust_bf = (pm.clamp(min=1e-9) ** 0.35) * (pf.clamp(min=1e-9) ** 0.35) * (ps.clamp(min=1e-9) ** 0.30)
            p_clust_bf = p_clust_bf / p_clust_bf.sum(dim=-1, keepdim=True, dtype=torch.float32).bfloat16()

        # kNN
        n_ring = self.ring_len
        p_knn_y = uni_y.clone()
        knn_sim = torch.zeros((N,), device=self.dev, dtype=torch.float32)
        if n_ring >= 64:
            scan_n = min(n_ring, knn_cap) if knn_cap is not None else n_ring
            ring_h = self.ring_flow[:n_ring][-scan_n:]
            ring_y = self.ring_y[:n_ring][-scan_n:]
            fl_h = fl_f.half()
            for s in range(0, N, 1024):
                e = min(N, s + 1024)
                kv, ki = torch.topk(fl_h[s:e] @ ring_h.T, k=32, dim=-1)
                kw = F.softmax(kv.float() / self.cfg.nonml_tau_knn, dim=-1)
                hits = (ring_y[ki] == yy_f[s:e].unsqueeze(1)).float()
                p_knn_y[s:e] = (kw * hits).sum(dim=-1) * 0.98 + 0.02 * uni_y[s:e]
                knn_sim[s:e] = kv[:, 0].float()

        p_ind_y = p_induct.reshape(N) * 0.98 + 0.02 * uni_y
        pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
        has1, has2 = pos_t >= 1, pos_t >= 2
        w1 = bx.reshape(-1)
        w0 = torch.cat([bx[:, :1], bx[:, :-1]], dim=1).reshape(-1)
        w_2 = torch.cat([bx[:, :2], bx[:, :-2]], dim=1).reshape(-1)
        all_true = torch.ones_like(has1)

        if self.word_cls is not None and self.wcls_bi_probs is not None:
            if self.wcls_top_i is not None:
                cwi, cww = self.wcls_top_i[w1], self.wcls_top_w[w1]
                p_wb_y = (cww * self.wcls_bi_probs[cwi, yy_f.unsqueeze(1)]).sum(dim=-1)
                has_wb = (self.wcls_bi_tot[cwi[:, 0]] > 0.0)
            else:
                p_wb_y = self.wcls_bi_probs[self.word_cls[w1], yy_f]
                has_wb = (self.wcls_bi_tot[self.word_cls[w1]] > 0.0)
            cw1, cw0 = self.word_cls[w1], self.word_cls[w0]
            p_wt_raw, c_wt = self.t_wctri.lookup_probs((cw0 << 8) | cw1, yy_f, has1)
            p_wt_y = (p_wt_raw * c_wt + 0.5 * uni_y) / (c_wt + 0.5)
            has_wt = has1 & (c_wt > 0.0)
        else:
            p_wb_y, p_wt_y = uni_y, uni_y
            has_wb = torch.zeros_like(has1); has_wt = torch.zeros_like(has1)

        p_sk, c_sk = self.t_skip.lookup_probs(w0, yy_f, has1)
        p_sk_y = (p_sk * c_sk + 0.5 * uni_y) / (c_sk + 0.5)
        p_bi, c_bi = self.t_bi.lookup_probs(w1, yy_f, all_true)
        p_bi_y = (p_bi * c_bi + 0.5 * uni_y) / (c_bi + 0.5)
        p_tr, c_tr = self.t_tri.lookup_probs((w0 << 16) | w1, yy_f, has1)
        p_tr_y = (p_tr * c_tr + 0.5 * uni_y) / (c_tr + 0.5)
        p_qd, c_qd = self.t_quad.lookup_probs(self._hash4(w_2, w0, w1), yy_f, has2)
        p_qd_y = (p_qd * c_qd + 0.5 * uni_y) / (c_qd + 0.5)

        if self.cfg.use_clusters:
            p_cb, c_cb = self.t_cmbi.lookup_probs((cm_key << 16) | w1, yy_f, all_true)
            p_cb_y = (p_cb * c_cb + 0.5 * uni_y) / (c_cb + 0.5)
            p_exp_y = torch.stack([p_knn_y, p_ind_y, p_wb_y, p_wt_y, p_sk_y, p_bi_y, p_cb_y, p_tr_y, p_qd_y], dim=-1).view(B, T, 9)
            avail = torch.stack([
                all_true, torch.full_like(all_true, n_ring >= 64), (pos_t >= 1) & (gate_ctx.reshape(N) > 0.02),
                has_wb, has_wt, has1 & (c_sk > 0.0), (c_bi > 0.0), (c_cb > 0.0), has1 & (c_tr > 0.0), has2 & (c_qd > 0.0),
            ], dim=-1).view(B, T, 10)
            scalars = torch.stack([
                gate_ctx.reshape(N), z_ood.clamp(-3.0, 6.0) / 3.0,
                torch.log1p(c_bi) / 5.0, torch.log1p(c_tr) / 5.0, torch.log1p(c_qd) / 5.0, knn_sim,
            ], dim=-1).view(B, T, 6)
        else:
            p_exp_y = torch.stack([p_knn_y, p_ind_y, p_sk_y, p_bi_y, p_tr_y, p_qd_y], dim=-1).view(B, T, 6)
            avail = torch.stack([
                all_true, torch.full_like(all_true, n_ring >= 64), (pos_t >= 1) & (gate_ctx.reshape(N) > 0.02),
                has1 & (c_sk > 0.0), (c_bi > 0.0), has1 & (c_tr > 0.0), has2 & (c_qd > 0.0),
            ], dim=-1).view(B, T, 7)
            scalars = torch.stack([
                gate_ctx.reshape(N), torch.log1p(c_bi) / 5.0,
                torch.log1p(c_tr) / 5.0, torch.log1p(c_qd) / 5.0, knn_sim,
            ], dim=-1).view(B, T, 5)

        return p_clust_bf, p_exp_y, avail, scalars

    def observe_batch(self, bx: torch.Tensor, by: torch.Tensor, step: int):
        with torch.no_grad():
            zm, fl, mi, tau_sem, p_col, z_prev = self._encode_coupled_flows(bx)
            v_ctx, gate_ctx, p_induct = self._in_ctx_attention(fl, tau_sem, bx, by=by)

            ready_soap = self.cfg.use_soap_sieve and step >= self.cfg.soap_start_step and ((not self.cfg.use_clusters) or self.M_flow is not None)
            if ready_soap:
                if self.cfg.use_clusters and self.macro_probs is None:
                    self._refresh_eval_cache()
                b_sub = min(self.cfg.soap_b_sub, bx.shape[0])
                bx_s, by_s = bx[:b_sub], by[:b_sub]
                zm_s, fl_s, mi_s = zm[:b_sub], fl[:b_sub], mi[:b_sub]
                vc_s, gc_s, pi_s = v_ctx[:b_sub], gate_ctx[:b_sub], p_induct[:b_sub]
                p_clust_bf, p_exp_y, avail, scalars = self._prequential_sieve_features(
                    bx_s, by_s, zm_s, fl_s, mi_s, vc_s, gc_s, pi_s, knn_cap=self.cfg.train_knn_cap
                )
                e_sem_s = self.U_sem[bx_s]
                uni_p = self.uni_cnt / self.uni_cnt.sum()
                b_tok = torch.log(uni_p.clamp(min=1e-9))
                b_tok = (b_tok - b_tok.mean()).bfloat16()
            else:
                p_exp_y = None

        if p_exp_y is not None:
            self.composer.train()
            self.opt.zero_grad(set_to_none=True)
            e_col, q_ml, q_res, scale_ml, alpha_c, gate_logits = self.composer(bx_s, e_sem_s, zm_s, fl_s, vc_s, scalars)

            q_tr = q_ml[:, 4:].reshape(-1, q_ml.shape[-1])
            sc_tr = scale_ml[:, 4:].reshape(-1, 1)
            n_exp = gate_logits.shape[-1]
            gl_tr = gate_logits[:, 4:].reshape(-1, n_exp).masked_fill(~avail[:, 4:].reshape(-1, n_exp), -1e4)
            w_tr = F.softmax(gl_tr, dim=-1)
            yy_tr = by_s[:, 4:].reshape(-1)
            pe_tr = p_exp_y[:, 4:].reshape(-1, n_exp - 1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
                logits = sc_tr * (q_tr @ self.W_dist.detach().T) + b_tok
                if q_res is not None:
                    qr_tr = q_res[:, 4:].reshape(-1, q_res.shape[-1])
                    logits = logits + sc_tr * (qr_tr @ self.composer.E_res_tied.T)
                if p_clust_bf is not None and alpha_c is not None:
                    # Log-space multiplicative PoE between p_clust and continuous Sieve-ML head!
                    N_tr = q_tr.shape[0]
                    pc_tr = p_clust_bf.view(b_sub, bx.shape[1], -1)[:, 4:].reshape(N_tr, -1)
                    ac_tr = alpha_c[:, 4:].reshape(N_tr, 1)
                    logits = logits + ac_tr * torch.log(pc_tr.float().clamp(min=1e-6))

            p_main_y = torch.exp(-F.cross_entropy(logits, yy_tr, reduction="none").float())
            p_tot_y = w_tr[:, 0] * p_main_y + (w_tr[:, 1:] * pe_tr).sum(dim=-1)
            ce_loss = -torch.log(p_tot_y.clamp(min=1e-9)).mean()

            # Singularity-sieve regularizer: penalize collapse toward mean vector
            ec_tr = e_col[:, 4:].reshape(-1, e_col.shape[-1])
            mu_e = ec_tr.mean(dim=0)
            mu_q = q_tr.mean(dim=0)
            loss = ce_loss + self.cfg.sieve_reg_w * ((mu_e * mu_e).sum() + 0.5 * (mu_q * mu_q).sum())
            loss.backward()
            self.opt.step()

        with torch.no_grad():
            bx_pad = F.pad(bx, (15, 0), value=0)
            ctx16_f = bx_pad.unfold(1, 16, 1)[:, 4:, :].reshape(-1, 16).to(torch.int32)
            zm_f = zm[:, 4:].reshape(-1, zm.shape[-1])
            fl_f = fl[:, 4:].reshape(-1, fl.shape[-1])
            mi_f = mi[:, 4:].reshape(-1, mi.shape[-1])
            sem_f = tau_sem[:, 4:].reshape(-1, tau_sem.shape[-1]) if tau_sem is not None else None
            yy_f = by[:, 4:].reshape(-1)

            self._push_ring(zm_f, fl_f, mi_f, sem_f, yy_f, ctx16_f)
            self.uni_cnt.index_add_(0, by.reshape(-1), torch.ones(by.numel(), device=self.dev))
            if not self.cfg.use_sppmi:
                self.tok_ctx_sum.index_add_(0, yy_f, zm_f)

            if self.W_sense is not None and p_col is not None and step >= 20:
                self._update_senses(
                    bx[:, 4:].reshape(-1),
                    p_col[:, 4:].reshape(-1, 2),
                    z_prev[:, 4:].reshape(-1, self.cfg.d_sem),
                )

            self.t_bi.push((bx.reshape(-1) << 16) | by.reshape(-1))
            w0, w1, wt = bx[:, :-1].reshape(-1), bx[:, 1:].reshape(-1), by[:, 1:].reshape(-1)
            self.t_tri.push((w0 << 32) | (w1 << 16) | wt)
            self.t_skip.push((w0 << 16) | wt)
            w_2, w0_q, w1_q, wt_q = bx[:, :-2].reshape(-1), bx[:, 1:-1].reshape(-1), bx[:, 2:].reshape(-1), by[:, 2:].reshape(-1)
            self.t_quad.push((self._hash4(w_2, w0_q, w1_q) << 16) | wt_q)

            if self.cfg.use_clusters:
                if (not self.cfg.use_sppmi) and step == self.cfg.wcls_init_step:
                    self._build_word_classes()

                if self.word_cls is not None:
                    if self.wcls_top_i is not None:
                        cwt = self.wcls_top_i[bx].reshape(-1)
                        cww = self.wcls_top_w[bx].reshape(-1)
                        self.wcls_bi_cnt.index_put_((cwt, by.reshape(-1).repeat_interleave(3)), cww, accumulate=True)
                    else:
                        self.wcls_bi_cnt.index_put_(
                            (self.word_cls[bx].reshape(-1), by.reshape(-1)),
                            torch.ones(by.numel(), device=self.dev, dtype=torch.float32),
                            accumulate=True,
                        )
                    cw_all = self.word_cls[bx]
                    self.t_wctri.push((cw_all[:, :-1].reshape(-1) << 24) | (cw_all[:, 1:].reshape(-1) << 16) | by[:, 1:].reshape(-1))

                if (self.cfg.use_sense_collapse or self.cfg.use_sppmi) and step == self.cfg.sem_init_step and self.ring_len >= 512:
                    self._init_sem_channel()

                if self.M_flow is None or step == 100:
                    if self.ring_len >= 512:
                        self.rebuild_clusters_from_ring()
                else:
                    tau = self.cfg.nonml_tau_route
                    if self.cfg.use_soft_boundaries:
                        vf, if_, _ = self._kvars_topk_with(self._kvars_cache, fl_f, k_top=4)
                        wf = F.softmax(vf, dim=-1)
                        self.flow_cnt.index_put_((if_.reshape(-1), yy_f.repeat_interleave(4)), wf.reshape(-1), accumulate=True)

                        vm, im = torch.topk(self._krein_score(zm_f, self.C_macro), k=min(4, self.C_macro.shape[0]), dim=-1)
                        wm = F.softmax(vm / tau, dim=-1)
                        self.macro_cnt.index_put_((im.reshape(-1), yy_f.repeat_interleave(wm.shape[1])), wm.reshape(-1), accumulate=True)
                        am = im[:, 0]

                        vs, is_ = torch.topk(mi_f @ self.C_micro.T, k=min(3, self.C_micro.shape[0]), dim=-1)
                        ws = F.softmax(vs / tau, dim=-1)
                        self.micro_cnt.index_put_((is_.reshape(-1), yy_f.repeat_interleave(ws.shape[1])), ws.reshape(-1), accumulate=True)

                        if self.M_sem is not None and sem_f is not None:
                            vsm, ism, _ = self._kvars_topk_with(self._sem_cache, sem_f, k_top=4)
                            wsm = F.softmax(vsm, dim=-1)
                            self.sem_cnt.index_put_((ism.reshape(-1), yy_f.repeat_interleave(wsm.shape[1])), wsm.reshape(-1), accumulate=True)
                    else:
                        ones = torch.ones_like(yy_f, dtype=torch.float32)
                        _, top_i, _ = self._kvars_topk_with(self._kvars_cache, fl_f, k_top=1)
                        af = top_i[:, 0]
                        am = (zm_f @ self.C_macro.T).argmax(dim=-1)
                        as_ = (mi_f @ self.C_micro.T).argmax(dim=-1)
                        self.flow_cnt.index_put_((af, yy_f), ones, accumulate=True)
                        self.macro_cnt.index_put_((am, yy_f), ones, accumulate=True)
                        self.micro_cnt.index_put_((as_, yy_f), ones, accumulate=True)
                        if self.M_sem is not None and sem_f is not None:
                            _, top_s, _ = self._kvars_topk_with(self._sem_cache, sem_f, k_top=1)
                            self.sem_cnt.index_put_((top_s[:, 0], yy_f), ones, accumulate=True)

                    self.t_cmbi.push((am << 32) | (bx[:, 4:].reshape(-1) << 16) | yy_f)

            if (self.cfg.reproj_interval > 0 and step % self.cfg.reproj_interval == 0) or step in (10, 25, 50, 100):
                self._refresh_dist_embeds()
                if step % self.cfg.reproj_interval == 0:
                    self.reproject_step()
                    self._flush_all_ngrams()
                if self.cfg.use_soap_sieve and ((not self.cfg.use_clusters) or self.M_flow is not None):
                    self._refresh_eval_cache()
            elif self.cfg.use_soap_sieve and step == self.cfg.wcls_init_step and self.cfg.use_clusters and self.M_flow is not None:
                self._refresh_eval_cache()

            self._dirty_eval_cache = True

    @torch.no_grad()
    def _flush_all_ngrams(self):
        self.t_bi.flush(); self.t_tri.flush(); self.t_quad.flush()
        self.t_skip.flush(); self.t_wctri.flush()
        if self.t_cmbi is not None:
            self.t_cmbi.flush()

    @torch.no_grad()
    def _refresh_eval_cache(self):
        if not self._dirty_eval_cache:
            return
        self._refresh_dist_embeds()
        self._flush_all_ngrams()
        uni_p = self.uni_cnt / self.uni_cnt.sum()

        if self.cfg.use_clusters:
            if self.macro_cnt is not None:
                mp = self.macro_cnt + 3.0 * uni_p.unsqueeze(0)
                self.macro_probs = (mp / mp.sum(dim=-1, keepdim=True)).bfloat16()
            if self.flow_cnt is not None:
                fp = self.flow_cnt + 3.0 * uni_p.unsqueeze(0)
                self.flow_probs = (fp / fp.sum(dim=-1, keepdim=True)).bfloat16()
            if self.micro_cnt is not None:
                sp = self.micro_cnt + 3.0 * uni_p.unsqueeze(0)
                self.micro_probs = (sp / sp.sum(dim=-1, keepdim=True)).bfloat16()
            if self.sem_cnt is not None:
                smp = self.sem_cnt + 3.0 * uni_p.unsqueeze(0)
                self.sem_probs = (smp / smp.sum(dim=-1, keepdim=True)).bfloat16()
            if self.wcls_bi_cnt is not None:
                self.wcls_bi_tot = self.wcls_bi_cnt.sum(dim=-1)
                wp = self.wcls_bi_cnt + 2.0 * uni_p.unsqueeze(0)
                self.wcls_bi_probs = wp / wp.sum(dim=-1, keepdim=True)
        self._dirty_eval_cache = False

    @torch.no_grad()
    def eval_batches(self, val_batches) -> tuple[float, float, float]:
        self._refresh_eval_cache()
        if self.composer is not None:
            self.composer.eval()

        tot_base, tot_ce, tot_gen = 0.0, 0.0, 0.0
        tau = self.cfg.nonml_tau_route
        tau_k = self.cfg.nonml_tau_knn
        n_ring = self.ring_len
        ring_fl_act = self.ring_flow[:n_ring]
        ring_sem_act = self.ring_sem[:n_ring] if self.ring_sem is not None else None
        ring_y_act = self.ring_y[:n_ring]

        uni_p = self.uni_cnt / self.uni_cnt.sum()
        b_tok = torch.log(uni_p.clamp(min=1e-9))
        b_tok = (b_tok - b_tok.mean()).bfloat16()
        W_t_bf = self.W_dist.bfloat16().T
        scale = self.cfg.dist_head_scale
        lam_d = self.cfg.dist_head_mix

        for vx, vy in val_batches:
            B, T = vx.shape
            zm, fl, mi, tau_sem, _, _ = self._encode_coupled_flows(vx)
            v_ctx, gate_ctx, p_induct = self._in_ctx_attention(fl, tau_sem, vx, by=vy)

            if self.cfg.use_soap_sieve:
                p_clust_bf, p_exp_y, avail, scalars = self._prequential_sieve_features(
                    vx, vy, zm, fl, mi, v_ctx, gate_ctx, p_induct, knn_cap=None
                )
                _, q_ml, q_res, scale_ml, alpha_c, gate_logits = self.composer(vx, self.U_sem[vx], zm, fl, v_ctx, scalars)
                N = B * T
                q_f = q_ml.reshape(N, -1).bfloat16()
                qr_f = q_res.reshape(N, -1).bfloat16() if q_res is not None else None
                E_res_t = self.composer.E_res_tied.bfloat16().T if q_res is not None else None
                sc_f = scale_ml.reshape(N, 1).bfloat16()
                ac_f = alpha_c.reshape(N, 1) if alpha_c is not None else None
                vy_f = vy.reshape(N)

                p_main_y = torch.empty((N,), device=self.dev, dtype=torch.float32)
                for s in range(0, N, 1024):
                    e = min(N, s + 1024)
                    logits = sc_f[s:e] * (q_f[s:e] @ W_t_bf) + b_tok
                    if qr_f is not None:
                        logits = logits + sc_f[s:e] * (qr_f[s:e] @ E_res_t)
                    if p_clust_bf is not None and ac_f is not None:
                        logits = logits + ac_f[s:e] * torch.log(p_clust_bf[s:e].float().clamp(min=1e-6))
                    log_pd = F.log_softmax(logits.float(), dim=-1)
                    p_main_y[s:e] = torch.exp(log_pd.gather(1, vy_f[s:e].unsqueeze(1)).squeeze(1))

                n_exp = gate_logits.shape[-1]
                gl_f = gate_logits.reshape(N, n_exp).masked_fill(~avail.reshape(N, n_exp), -1e4)
                w_all = F.softmax(gl_f, dim=-1)
                pe_f = p_exp_y.reshape(N, n_exp - 1)
                p_tot = w_all[:, 0] * p_main_y + (w_all[:, 1:] * pe_f).sum(dim=-1)

                n_base_exp = 4 if self.cfg.use_clusters else 3
                gl_base = gl_f[:, :n_base_exp]
                w_base = F.softmax(gl_base, dim=-1)
                p_base = w_base[:, 0] * p_main_y + (w_base[:, 1:] * pe_f[:, :n_base_exp - 1]).sum(dim=-1)

                tot_base += float(-torch.log(p_base.clamp(min=1e-9)).mean().item())
                nll = -torch.log(p_tot.clamp(min=1e-9)).view(B, T)
                tot_ce += float(nll.mean().item())
                tot_gen += float(nll[:, -1].mean().item())
                continue

            zm_f, fl_f, mi_f = zm.reshape(-1, zm.shape[-1]), fl.reshape(-1, fl.shape[-1]), mi.reshape(-1, mi.shape[-1])
            sem_f = tau_sem.reshape(-1, tau_sem.shape[-1]) if tau_sem is not None else None
            vy_f = vy.reshape(-1)
            N = vy_f.numel()
            v_ctx_f, gate_f = v_ctx.reshape(-1, v_ctx.shape[-1]), gate_ctx.reshape(-1)
            p_ind_f = p_induct.reshape(-1) if p_induct is not None else None

            p_base_t = torch.empty((N,), device=self.dev, dtype=torch.float32)
            cm_key = torch.empty((N,), device=self.dev, dtype=torch.long)
            p_knn_t = torch.zeros((N,), device=self.dev, dtype=torch.float32)
            knn_max_sim = torch.zeros((N,), device=self.dev, dtype=torch.float32)

            fl_half = fl_f.half()
            sem_half = sem_f.half() if sem_f is not None else None
            for s in range(0, N, 1024):
                e = min(N, s + 1024)
                vf, if_, min_d2 = self._kvars_topk_with(self._kvars_cache, fl_f[s:e], k_top=4)
                wf = F.softmax(vf, dim=-1).bfloat16()
                pf = (wf.unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1)
                z_ood = (min_d2 - self.flow_d2_med) / self.flow_d2_scale
                ood_gate = torch.sigmoid(2.5 - z_ood)

                vs, is_ = torch.topk(mi_f[s:e] @ self.C_micro.T, k=min(3, self.C_micro.shape[0]), dim=-1)
                ws = F.softmax(vs / tau, dim=-1).bfloat16()
                ps = (ws.unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1)

                vm, im = torch.topk(self._krein_score(zm_f[s:e], self.C_macro), k=min(4, self.C_macro.shape[0]), dim=-1)
                wm = F.softmax(vm / tau, dim=-1).bfloat16()
                cm_key[s:e] = im[:, 0]
                pm = (wm.unsqueeze(-1) * self.macro_probs[im]).sum(dim=1)

                if self.M_sem is not None and sem_f is not None:
                    vsm, ism, _ = self._kvars_topk_with(self._sem_cache, sem_f[s:e], k_top=4)
                    wsm = F.softmax(vsm, dim=-1).bfloat16()
                    psem = (wsm.unsqueeze(-1) * self.sem_probs[ism]).sum(dim=1)
                    p_clust = (pm.clamp(min=1e-9) ** 0.30) * (pf.clamp(min=1e-9) ** 0.28) * (psem.clamp(min=1e-9) ** 0.18) * (ps.clamp(min=1e-9) ** 0.24)
                else:
                    p_clust = (pm.clamp(min=1e-9) ** 0.35) * (pf.clamp(min=1e-9) ** 0.35) * (ps.clamp(min=1e-9) ** 0.30)
                p_clust = p_clust / p_clust.sum(dim=-1, keepdim=True, dtype=torch.float32).bfloat16()

                q_chunk = F.normalize(zm_f[s:e] + self.cfg.in_ctx_val_mix * gate_f[s:e].unsqueeze(-1) * v_ctx_f[s:e], dim=-1).bfloat16()
                logits = scale * (q_chunk @ W_t_bf) + b_tok
                log_pd = F.log_softmax(logits, dim=-1, dtype=torch.float32)
                p_dist_g = torch.exp(log_pd.gather(1, vy_f[s:e].unsqueeze(1)).squeeze(1))
                p_c_g = p_clust.gather(1, vy_f[s:e].unsqueeze(1)).squeeze(1).float()
                eff_lam_d = lam_d + 0.15 * (1.0 - ood_gate)
                p_base_t[s:e] = (1.0 - eff_lam_d) * p_c_g + eff_lam_d * p_dist_g

                if n_ring >= 64:
                    if sem_half is not None and self.M_sem is not None:
                        ksim = 0.65 * (fl_half[s:e] @ ring_fl_act.T) + 0.35 * (sem_half[s:e] @ ring_sem_act.T)
                    else:
                        ksim = fl_half[s:e] @ ring_fl_act.T
                    kv, ki = torch.topk(ksim, k=32, dim=-1)
                    kw = F.softmax(kv.float() / tau_k, dim=-1)
                    hits = (ring_y_act[ki] == vy_f[s:e].unsqueeze(1)).float()
                    p_knn_t[s:e] = (kw * hits).sum(dim=-1)
                    knn_max_sim[s:e] = kv[:, 0].float()

            if self.cfg.use_soft_boundaries:
                lam_knn = 0.22 * torch.sigmoid((knn_max_sim - 0.60) * 6.0)
            else:
                lam_knn = 0.22 * torch.sigmoid((knn_max_sim - 0.68) * 10.0)
            p_base = (1.0 - lam_knn) * p_base_t + lam_knn * p_knn_t
            if p_ind_f is not None:
                lam_ind = self.cfg.in_ctx_copy_mix * gate_f
                p_base = (1.0 - lam_ind) * p_base + lam_ind * p_ind_f

            tot_base += float(-torch.log(p_base.clamp(min=1e-9)).mean().item())

            p = p_base
            pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
            has1, has2 = pos_t >= 1, pos_t >= 2
            w1 = vx.reshape(-1)
            w0 = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
            w_2 = torch.cat([vx[:, :2], vx[:, :-2]], dim=1).reshape(-1)
            all_true = torch.ones_like(has1)

            if self.word_cls is not None and self.wcls_bi_probs is not None:
                if self.wcls_top_i is not None:
                    cwi, cww = self.wcls_top_i[w1], self.wcls_top_w[w1]
                    c_wb = self.wcls_bi_tot[cwi[:, 0]]
                    p_wb = (cww * self.wcls_bi_probs[cwi, vy_f.unsqueeze(1)]).sum(dim=-1)
                else:
                    cw1 = self.word_cls[w1]
                    c_wb = self.wcls_bi_tot[cw1]
                    p_wb = self.wcls_bi_probs[cw1, vy_f]
                a_wb = 0.14 * (c_wb / (c_wb + 30.0))
                p = (1.0 - a_wb) * p + a_wb * p_wb
                p_wt, c_wt = self.t_wctri.lookup_probs((self.word_cls[w0] << 8) | self.word_cls[w1], vy_f, has1)
                a_wt = 0.18 * (c_wt / (c_wt + 20.0))
                p = (1.0 - a_wt) * p + a_wt * p_wt

            p_sk, c_sk = self.t_skip.lookup_probs(w0, vy_f, has1)
            p = (1.0 - 0.16 * (c_sk / (c_sk + 12.0))) * p + 0.16 * (c_sk / (c_sk + 12.0)) * p_sk
            p_bi, c_bi = self.t_bi.lookup_probs(w1, vy_f, all_true)
            p = (1.0 - 0.38 * (c_bi / (c_bi + 8.0))) * p + 0.38 * (c_bi / (c_bi + 8.0)) * p_bi
            p_cb, c_cb = self.t_cmbi.lookup_probs((cm_key << 16) | w1, vy_f, all_true)
            p = (1.0 - 0.25 * (c_cb / (c_cb + 6.0))) * p + 0.25 * (c_cb / (c_cb + 6.0)) * p_cb
            p_tr, c_tr = self.t_tri.lookup_probs((w0 << 16) | w1, vy_f, has1)
            p = (1.0 - 0.45 * (c_tr / (c_tr + 5.0))) * p + 0.45 * (c_tr / (c_tr + 5.0)) * p_tr
            p_qd, c_qd = self.t_quad.lookup_probs(self._hash4(w_2, w0, w1), vy_f, has2)
            p = (1.0 - 0.45 * (c_qd / (c_qd + 4.0))) * p + 0.45 * (c_qd / (c_qd + 4.0)) * p_qd

            nll = -torch.log(p.clamp(min=1e-9)).view(B, T)
            tot_ce += float(nll.mean().item())
            tot_gen += float(nll[:, -1].mean().item())

        n_b = float(len(val_batches))
        return tot_ce / n_b, tot_gen / n_b, tot_base / n_b

    @torch.no_grad()
    def _next_dist_single(self, ctx: list[int], need_rag: bool = False):
        win = ctx[-64:]
        t_in = torch.tensor(win, device=self.dev, dtype=torch.long).unsqueeze(0)
        zm, fl, mi, tau_sem, _, _ = self._encode_coupled_flows(t_in)
        zm1, fl1, mi1 = zm[0, -1:], fl[0, -1:], mi[0, -1:]
        sem1 = tau_sem[0, -1:] if tau_sem is not None else None
        tau = self.cfg.nonml_tau_route
        uni_p = self.uni_cnt / self.uni_cnt.sum()
        b_tok = torch.log(uni_p.clamp(min=1e-9))
        b_tok = b_tok - b_tok.mean()

        if self.cfg.use_clusters:
            vf, if_, min_d2 = self._kvars_topk_with(self._kvars_cache, fl1, k_top=4)
            p_f = (F.softmax(vf.squeeze(0), dim=-1).unsqueeze(1) * self.flow_probs[if_.squeeze(0)].float()).sum(dim=0)
            z_ood = (min_d2[0] - self.flow_d2_med) / self.flow_d2_scale
            ood_gate = float(torch.sigmoid(2.5 - z_ood).item())

            vs, is_ = torch.topk((mi1 @ self.C_micro.T).squeeze(0), k=min(3, self.C_micro.shape[0]))
            p_s = (F.softmax(vs / tau, dim=-1).unsqueeze(1) * self.micro_probs[is_].float()).sum(dim=0)

            vm, im = torch.topk(self._krein_score(zm1, self.C_macro).squeeze(0), k=min(4, self.C_macro.shape[0]))
            wm = F.softmax(vm / tau, dim=-1)
            cm_k = int(im[0].item())
            p_m = (wm.unsqueeze(1) * self.macro_probs[im].float()).sum(dim=0)
            p_clust = (p_m.clamp(min=1e-9) ** 0.35) * (p_f.clamp(min=1e-9) ** 0.35) * (p_s.clamp(min=1e-9) ** 0.30)
            p_clust /= p_clust.sum()
        else:
            p_clust = None
            z_ood = torch.tensor(0.0, device=self.dev)
            ood_gate = 1.0
            cm_k = 0

        n_ring = self.ring_len
        rag_snips = None
        p_knn = uni_p.clone()
        knn_sim_val = 0.0
        if n_ring >= 64:
            if sem1 is not None and self.M_sem is not None:
                ksim = 0.65 * (fl1.half() @ self.ring_flow[:n_ring].T) + 0.35 * (sem1.half() @ self.ring_sem[:n_ring].T)
            else:
                ksim = fl1.half() @ self.ring_flow[:n_ring].T
            kv, ki = torch.topk(ksim.squeeze(0), k=32)
            knn_sim_val = float(kv[0].item())
            if need_rag:
                rag_snips = self.ring_ctx16[ki[:16]]
            kw = F.softmax(kv.float() / self.cfg.nonml_tau_knn, dim=-1)
            p_knn = torch.zeros_like(uni_p)
            p_knn.index_add_(0, self.ring_y[ki], kw)

        v_ctx, gate_ctx, _ = self._in_ctx_attention(fl, tau_sem, t_in)
        A_last, gate_val = None, float(gate_ctx[0, -1].item())
        p_ind = torch.zeros_like(uni_p)
        if t_in.shape[1] >= 2:
            sim_j = self._krein_score(fl1, fl[0, :-1]).squeeze(0)
            if tau_sem is not None:
                sim_j = 0.65 * sim_j + 0.35 * self._krein_score(sem1, tau_sem[0, :-1]).squeeze(0)
            A_last = F.softmax(sim_j / self.cfg.in_ctx_tau, dim=-1)
            p_ind.index_add_(0, t_in[0, 1:], A_last)

        if self.cfg.use_soap_sieve:
            self.composer.eval()

            def _tbl_dist(tbl: _GPUSortedNGramTable, key_v: int):
                toks, cnts, tot = tbl.get_continuations(key_v)
                if tot <= 0.0:
                    return uni_p, 0.0
                out = (0.5 / (tot + 0.5)) * uni_p
                out.index_add_(0, toks, cnts / (tot + 0.5))
                return out, tot

            w1 = ctx[-1]
            p_sk, c_sk = _tbl_dist(self.t_skip, ctx[-2]) if len(ctx) >= 2 else (uni_p, 0.0)
            p_bi, c_bi = _tbl_dist(self.t_bi, w1)
            p_tr, c_tr = _tbl_dist(self.t_tri, (ctx[-2] << 16) | w1) if len(ctx) >= 2 else (uni_p, 0.0)
            if len(ctx) >= 3:
                h4 = int(self._hash4(
                    torch.tensor(ctx[-3], device=self.dev),
                    torch.tensor(ctx[-2], device=self.dev),
                    torch.tensor(w1, device=self.dev),
                ).item())
                p_qd, c_qd = _tbl_dist(self.t_quad, h4)
            else:
                p_qd, c_qd = uni_p, 0.0

            T_cur = t_in.shape[1]
            n_sc = 6 if self.cfg.use_clusters else 5
            scalars_seq = torch.zeros((1, T_cur, n_sc), device=self.dev, dtype=torch.float32)
            scalars_seq[0, :, 0] = gate_ctx[0]
            if self.cfg.use_clusters:
                scalars_seq[0, -1, 1] = float(z_ood.clamp(-3.0, 6.0).item()) / 3.0
                scalars_seq[0, -1, 2] = math.log1p(c_bi) / 5.0
                scalars_seq[0, -1, 3] = math.log1p(c_tr) / 5.0
                scalars_seq[0, -1, 4] = math.log1p(c_qd) / 5.0
                scalars_seq[0, -1, 5] = knn_sim_val
            else:
                scalars_seq[0, -1, 1] = math.log1p(c_bi) / 5.0
                scalars_seq[0, -1, 2] = math.log1p(c_tr) / 5.0
                scalars_seq[0, -1, 3] = math.log1p(c_qd) / 5.0
                scalars_seq[0, -1, 4] = knn_sim_val

            _, q_ml, q_res, sc_ml, ac_ml, gl_ml = self.composer(t_in, self.U_sem[t_in], zm, fl, v_ctx, scalars_seq)
            logits = sc_ml[0, -1] * (self.W_dist @ q_ml[0, -1]) + b_tok
            if q_res is not None:
                logits = logits + sc_ml[0, -1] * (self.composer.E_res_tied @ q_res[0, -1])
            if p_clust is not None and ac_ml is not None:
                logits = logits + ac_ml[0, -1] * torch.log(p_clust.clamp(min=1e-6))
            p_main = F.softmax(logits, dim=-1)

            if self.cfg.use_clusters:
                if self.word_cls is not None and self.wcls_bi_probs is not None:
                    if self.wcls_top_i is not None:
                        cwi, cww = self.wcls_top_i[w1], self.wcls_top_w[w1]
                        c_wb = float(self.wcls_bi_tot[cwi[0]].item())
                        p_wb = (cww.unsqueeze(1) * self.wcls_bi_probs[cwi]).sum(dim=0) if c_wb > 0.0 else uni_p
                    else:
                        cw1 = int(self.word_cls[w1].item())
                        c_wb = float(self.wcls_bi_tot[cw1].item())
                        p_wb = self.wcls_bi_probs[cw1] if c_wb > 0.0 else uni_p
                    p_wt, c_wt = _tbl_dist(self.t_wctri, (int(self.word_cls[ctx[-2]].item()) << 8) | int(self.word_cls[w1].item())) if len(ctx) >= 2 else (uni_p, 0.0)
                else:
                    p_wb, c_wb, p_wt, c_wt = uni_p, 0.0, uni_p, 0.0
                p_cb, c_cb = _tbl_dist(self.t_cmbi, (cm_k << 16) | w1)
                avail_1 = torch.tensor([
                    True, n_ring >= 64, (len(ctx) >= 2) and (gate_val > 0.02),
                    c_wb > 0.0, c_wt > 0.0, c_sk > 0.0, c_bi > 0.0, c_cb > 0.0, c_tr > 0.0, c_qd > 0.0,
                ], device=self.dev)
                exps = torch.stack([
                    p_main, p_knn * 0.98 + 0.02 * uni_p, p_ind * 0.98 + 0.02 * uni_p,
                    p_wb, p_wt, p_sk, p_bi, p_cb, p_tr, p_qd,
                ], dim=0)
            else:
                avail_1 = torch.tensor([
                    True, n_ring >= 64, (len(ctx) >= 2) and (gate_val > 0.02),
                    c_sk > 0.0, c_bi > 0.0, c_tr > 0.0, c_qd > 0.0,
                ], device=self.dev)
                exps = torch.stack([
                    p_main, p_knn * 0.98 + 0.02 * uni_p, p_ind * 0.98 + 0.02 * uni_p,
                    p_sk, p_bi, p_tr, p_qd,
                ], dim=0)
            w_all = F.softmax(gl_ml[0, -1].masked_fill(~avail_1, -1e4), dim=-1)
            return (w_all.unsqueeze(1) * exps).sum(dim=0), rag_snips

        if self.M_sem is not None and sem1 is not None:
            vsm, ism, _ = self._kvars_topk_with(self._sem_cache, sem1, k_top=4)
            p_sem = (F.softmax(vsm.squeeze(0), dim=-1).unsqueeze(1) * self.sem_probs[ism.squeeze(0)].float()).sum(dim=0)
            p_clust = (p_m.clamp(min=1e-9) ** 0.30) * (p_f.clamp(min=1e-9) ** 0.28) * (p_sem.clamp(min=1e-9) ** 0.18) * (p_s.clamp(min=1e-9) ** 0.24)
            p_clust /= p_clust.sum()

        q1 = F.normalize(zm1 + self.cfg.in_ctx_val_mix * gate_val * v_ctx[0, -1:], dim=-1)
        p_dist = F.softmax(self.cfg.dist_head_scale * (self.W_dist @ q1.squeeze(0)) + b_tok, dim=-1)
        eff_lam_d = self.cfg.dist_head_mix + 0.15 * (1.0 - ood_gate)
        p = (1.0 - eff_lam_d) * p_clust + eff_lam_d * p_dist

        if n_ring >= 64:
            thr = 0.60 if self.cfg.use_soft_boundaries else 0.68
            slp = 6.0 if self.cfg.use_soft_boundaries else 10.0
            lam_knn = float(0.22 * torch.sigmoid(torch.tensor(knn_sim_val - thr, device=self.dev) * slp))
            if lam_knn > 1e-4:
                p = (1.0 - lam_knn) * p + lam_knn * p_knn
        if A_last is not None and gate_val > 1e-4:
            lam_ind = self.cfg.in_ctx_copy_mix * gate_val
            p = (1.0 - lam_ind) * p + lam_ind * p_ind

        def _mix_table(p_cur: torch.Tensor, tbl: _GPUSortedNGramTable, ctx_val: int, amax: float, c0: float) -> torch.Tensor:
            toks, cnts, tot = tbl.get_continuations(ctx_val)
            if tot <= 0.0:
                return p_cur
            a = amax * (tot / (tot + c0))
            p_cur = p_cur * (1.0 - a)
            p_cur.index_add_(0, toks, a * (cnts / tot))
            return p_cur

        w1 = ctx[-1]
        if self.word_cls is not None and self.wcls_bi_probs is not None:
            if self.wcls_top_i is not None:
                cwi, cww = self.wcls_top_i[w1], self.wcls_top_w[w1]
                c_wb = float(self.wcls_bi_tot[cwi[0]].item())
                if c_wb > 0.0:
                    a_wb = 0.14 * (c_wb / (c_wb + 30.0))
                    p = (1.0 - a_wb) * p + a_wb * (cww.unsqueeze(1) * self.wcls_bi_probs[cwi]).sum(dim=0)
            else:
                cw1 = int(self.word_cls[w1].item())
                c_wb = float(self.wcls_bi_tot[cw1].item())
                if c_wb > 0.0:
                    a_wb = 0.14 * (c_wb / (c_wb + 30.0))
                    p = (1.0 - a_wb) * p + a_wb * self.wcls_bi_probs[cw1]
            if len(ctx) >= 2:
                p = _mix_table(p, self.t_wctri, (int(self.word_cls[ctx[-2]].item()) << 8) | int(self.word_cls[w1].item()), 0.18, 20.0)

        if len(ctx) >= 2:
            p = _mix_table(p, self.t_skip, ctx[-2], 0.16, 12.0)
        p = _mix_table(p, self.t_bi, w1, 0.38, 8.0)
        p = _mix_table(p, self.t_cmbi, (cm_k << 16) | w1, 0.25, 6.0)
        if len(ctx) >= 2:
            p = _mix_table(p, self.t_tri, (ctx[-2] << 16) | w1, 0.45, 5.0)
        if len(ctx) >= 3:
            h4 = int(self._hash4(
                torch.tensor(ctx[-3], device=self.dev),
                torch.tensor(ctx[-2], device=self.dev),
                torch.tensor(w1, device=self.dev),
            ).item())
            p = _mix_table(p, self.t_quad, h4, 0.45, 4.0)
        return p, rag_snips

    @torch.no_grad()
    def generate(self, ctx_ids: list[int], max_new_tokens: int = 48, mode: str = "clean") -> str:
        self._refresh_eval_cache()
        ctx = list(ctx_ids)
        eot_id = 50256 if self.cfg.vocab_size > 50256 else -1

        for _ in range(max_new_tokens):
            p_next, rag_snips = self._next_dist_single(ctx, need_rag=(mode == "zlib"))
            if eot_id >= 0:
                p_next[eot_id] = 0.0
            if len(ctx) > 0:
                recent = torch.tensor(ctx[-32:], device=self.dev, dtype=torch.long)
                p_next[recent] *= 0.72
            p_next = (p_next / p_next.sum().clamp(min=1e-12))

            if mode == "clean":
                # Low-temperature top-p sampling without noisy 3-step random rollout
                logits = torch.log(p_next.clamp(min=1e-12)) / 0.45
                probs = F.softmax(logits, dim=0)
                sv, si = torch.sort(probs, descending=True)
                keep = torch.cumsum(sv, dim=0) <= 0.90
                keep[0] = True
                sv, si = sv[keep], si[keep]
                sv = sv / sv.sum()
                pick = int(si[torch.multinomial(sv, 1)].item())
                ctx.append(pick)
                continue

            tv, ti = torch.topk(p_next, k=min(64, self.cfg.vocab_size))
            base_bad = decode(ctx[-3:]).count("\ufffd")
            ti_list, tv_list = ti.tolist(), tv.tolist()
            clean_ti, clean_tv = [], []
            for t_id, t_pr in zip(ti_list, tv_list):
                if decode(ctx[-3:] + [t_id]).count("\ufffd") <= base_bad:
                    clean_ti.append(t_id); clean_tv.append(t_pr)
            if len(clean_ti) < 10:
                clean_ti, clean_tv = ti_list, tv_list
            c_probs = torch.tensor(clean_tv, device=self.dev); c_probs /= c_probs.sum()
            picks = [clean_ti[j] for j in torch.multinomial(c_probs, num_samples=min(10, len(clean_ti)), replacement=False).tolist()]

            rollouts, logps = [], []
            for ft in picks:
                seq = [ft]; lp = math.log(max(float(p_next[ft].item()), 1e-9)); cur = ctx + [ft]
                for _r in range(3):
                    pr, _ = self._next_dist_single(cur, need_rag=False)
                    if eot_id >= 0: pr[eot_id] = 0.0
                    rv, ri = torch.topk(pr, k=4)
                    nxt = int(ri[torch.multinomial(rv / rv.sum(), 1)].item())
                    seq.append(nxt); lp += math.log(max(float(pr[nxt].item()), 1e-9)); cur.append(nxt)
                rollouts.append(seq); logps.append(lp / 4.0)

            zdict = b""
            if rag_snips is not None and rag_snips.numel() > 0:
                zdict = "\n".join([decode(row) for row in rag_snips.cpu().tolist()]).encode("utf-8", errors="ignore")[-32768:]
            tail_bytes = decode(ctx[-48:]).encode("utf-8", errors="ignore")
            base_c = zlib.compressobj(level=6, zdict=zdict) if zdict else zlib.compressobj(level=6)
            if tail_bytes:
                base_c.compress(tail_bytes); base_c.flush(zlib.Z_SYNC_FLUSH)

            scores = []
            for seq, lp in zip(rollouts, logps):
                bad_utf8 = max(0, decode(ctx[-3:] + seq).count("\ufffd") - base_bad)
                cb = decode(seq).encode("utf-8", errors="ignore")
                cc = base_c.copy()
                comp_len = max(1, len(cc.compress(cb) + cc.flush(zlib.Z_SYNC_FLUSH)) - 4)
                scores.append((lp - self.cfg.nonml_gzip_alpha * (comp_len / float(max(1, len(cb)))) - 8.0 * bad_utf8) / 0.80)
            pick = int(torch.multinomial(F.softmax(torch.tensor(scores), dim=0), 1).item())
            ctx.append(rollouts[pick][0])
        return decode(ctx)

    @torch.no_grad()
    def probe_bank_collapse(self, word_to_id: dict[str, int]) -> str:
        need = [" she", " sat", " by", " the", " muddy", " river", " bank", " they", " robbed", " federal", " reserve"]
        if any(w not in word_to_id for w in need):
            return "skipped (missing vocab tokens)"
        seq_riv = torch.tensor([[word_to_id[w] for w in [" she", " sat", " by", " the", " muddy", " river", " bank"]]], device=self.dev)
        seq_fin = torch.tensor([[word_to_id[w] for w in [" they", " robbed", " the", " federal", " reserve", " bank"]]], device=self.dev)
        zm_r, fl_r, _, _, pc_r, _ = self._encode_coupled_flows(seq_riv)
        zm_f, fl_f, _, _, pc_f, _ = self._encode_coupled_flows(seq_fin)
        if self.W_sense is not None and pc_r is not None:
            wr = pc_r[0, -1].tolist()
            wf = pc_f[0, -1].tolist()
            er = (pc_r[0, -1].unsqueeze(-1) * self.W_sense[word_to_id[" bank"]]).sum(dim=0)
            ef = (pc_f[0, -1].unsqueeze(-1) * self.W_sense[word_to_id[" bank"]]).sum(dim=0)
            cos_e = float(F.cosine_similarity(er.unsqueeze(0), ef.unsqueeze(0)).item())
            return f"sense_p(river)=[{wr[0]:.2f},{wr[1]:.2f}] sense_p(fin)=[{wf[0]:.2f},{wf[1]:.2f}] cos_collapsed={cos_e:.3f}"
        if self.composer is not None:
            self.composer.eval()
            vc_r, gc_r, _ = self._in_ctx_attention(fl_r, None, seq_riv)
            vc_f, gc_f, _ = self._in_ctx_attention(fl_f, None, seq_fin)
            n_sc = 6 if self.cfg.use_clusters else 5
            sr = torch.zeros((1, seq_riv.shape[1], n_sc), device=self.dev); sr[0, :, 0] = gc_r[0]
            sf = torch.zeros((1, seq_fin.shape[1], n_sc), device=self.dev); sf[0, :, 0] = gc_f[0]
            ec_r, qr, _, _, _, _ = self.composer(seq_riv, self.U_sem[seq_riv], zm_r, fl_r, vc_r, sr)
            ec_f, qf, _, _, _, _ = self.composer(seq_fin, self.U_sem[seq_fin], zm_f, fl_f, vc_f, sf)
            cos_e = float(F.cosine_similarity(ec_r[0, -1:], ec_f[0, -1:]).item())
            cos_q = float(F.cosine_similarity(qr[0, -1:], qf[0, -1:]).item())
            return f"cos(e_sieve_bank)={cos_e:.3f} cos(q_ml)={cos_q:.3f}"
        cos_z = float(F.cosine_similarity(zm_r[0, -1:], zm_f[0, -1:]).item())
        return f"static E_rand cos(e_bank)=1.000 cos(zm_bank)={cos_z:.3f}"

    def shape_summary(self) -> str:
        km = self.C_macro.shape[0] if self.C_macro is not None else 0
        kf = self.M_flow.shape[0] if self.M_flow is not None else 0
        ks = self.C_micro.shape[0] if self.C_micro is not None else 0
        ksem = self.M_sem.shape[0] if self.M_sem is not None else 0
        return f"K[mac={km},flw={kf},sem={ksem},mic={ks}] trainable={self.n_trainable}"


def _build_word_lookup(vocab_sz: int) -> dict[str, int]:
    targets = {" she", " sat", " by", " the", " muddy", " river", " bank", " they", " robbed", " federal", " reserve"}
    out = {}
    for i in range(vocab_sz):
        s = decode([i])
        if s in targets and s not in out:
            out[s] = i
            if len(out) == len(targets):
                break
    return out


def run_benchmarks():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    active = {k: replace(cfg, vocab_size=vocab_size) for k, (en, cfg) in EXPERIMENTS.items() if en}
    print(f"Device: {BASE_CFG.device} | Vocab: {vocab_size} | Opt: {_OPT_SOURCE} | Active: {list(active.keys())}")

    utils.seed_all(BASE_CFG.seed)
    val_batches = [get_batch("val", BASE_CFG.block_size) for _ in range(BASE_CFG.eval_iters)]

    utils.seed_all(BASE_CFG.seed + 1)
    sppmi_batches = [get_batch("train", BASE_CFG.block_size) for _ in range(BASE_CFG.sppmi_batches)]
    sppmi_uv = build_sppmi_basis(sppmi_batches, vocab_size, BASE_CFG.d_rand, torch.device(BASE_CFG.device), BASE_CFG.seed)
    del sppmi_batches

    utils.seed_all(BASE_CFG.seed + 2)
    warmup_batches = [get_batch("train", BASE_CFG.block_size) for _ in range(32)]
    data_rng_state = utils.capture_rng_state()

    models: dict[str, SieveSuiteLM] = {}
    cfgs = {}

    for name, cfg in active.items():
        utils.seed_all(cfg.seed)
        cfgs[name] = cfg
        m = SieveSuiteLM(cfg, sppmi_uv=sppmi_uv)
        t0 = time.perf_counter()
        for idx_w, (wbx, wby) in enumerate(warmup_batches):
            m.observe_batch(wbx, wby, step=idx_w + 1)
        models[name] = m
        print(f"  [READY] {name:<20} in {(time.perf_counter() - t0):.2f}s | {m.shape_summary()}")

    names = list(active.keys())
    col_widths = {n: max(len(n), 21) for n in names}
    print("-" * 136)
    print(f"{'Step':<6} | " + " | ".join([f"{n:<{col_widths[n]}}" for n in names]) + " | ms/step")
    print(f"{'':<6} | " + " | ".join([f"{'val_ce  gen   base_c':<{col_widths[n]}}" for n in names]) + " |")
    print("-" * 136)

    interval_timing = {n: 0.0 for n in names}
    utils.seed_all(BASE_CFG.seed + 3)

    for it in range(BASE_CFG.max_iters):
        model_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(data_rng_state)
        bx, by = get_batch("train", BASE_CFG.block_size)
        data_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(model_rng_state)

        step = it + 1
        is_eval = step % BASE_CFG.eval_interval == 0 or step == BASE_CFG.max_iters

        for name, m in models.items():
            cfg = cfgs[name]
            if cfg.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            m.observe_batch(bx, by, step=step)
            if cfg.device == "cuda":
                torch.cuda.synchronize()
            interval_timing[name] += (time.perf_counter() - t0) * 1000.0

        if is_eval:
            eval_cells, ms_cells = [], []
            for name in names:
                v_ce, v_gen, v_base = models[name].eval_batches(val_batches)
                eval_cells.append(f"{f'{v_ce:6.4f} {v_gen:6.4f} {v_base:6.4f}':<{col_widths[name]}}")
                ms_cells.append(f"{(interval_timing[name] / BASE_CFG.eval_interval):4.1f}")
                interval_timing[name] = 0.0
            print(f"{step:<6d} | " + " | ".join(eval_cells) + " | " + " / ".join(ms_cells))

    print("\n" + "=" * 80)
    w_map = _build_word_lookup(vocab_size)
    for name in names:
        print(f"[INFO] {name:<20} -> {models[name].shape_summary()} | BANK PROBE: {models[name].probe_bank_collapse(w_map)}")

    prompt_ids = val_batches[0][0][0, :24].cpu().tolist()
    print("\n" + "=" * 80)
    print(f"PROMPT: {decode(prompt_ids)!r}")
    for name in names:
        print("-" * 80)
        print(f"[{name} | clean T=0.45 top_p=0.90]")
        print(models[name].generate(prompt_ids, max_new_tokens=48, mode="clean"))
        print(f"[{name} | zlib rollout]")
        print(models[name].generate(prompt_ids, max_new_tokens=48, mode="zlib"))


if __name__ == "__main__":
    run_benchmarks()