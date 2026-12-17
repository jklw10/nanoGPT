"""
models/headbench3.py
Real-checkpoint benchmark for Zipf-routed heads:
  1. Trains (or loads from out/zipf_poinc_ckpt.pt) a 4L PoincareSOAP GPT checkpoint
     alongside its early step-25 tree.
  2. Measures gradient parity (vs full dot-product CE) AND Codex-style competitor metrics
     (tail softmax mass %, top-1 competitor miss %, missed-competitor catch %).
  3. Compares routing/sampling variants:
       - newbkw        : uniform w/ replacement (k_bank=4096)
       - newbkw_is     : centroid softmax IS w/ replacement (k_bank=4096)
       - newbkw_strat  : uniform systematic stratified w/o replacement (k_bank=4096)
       - newbkw_tiered : 3-tier systematic stratified w/o replacement (k_bank=4096)
       - newbkw_quad   : cluster log-mass (log n + mean + 0.5*top4_var) + strat (k_bank=4096)
       - newbkw_quad_is: cluster log-mass + IS tail (k_bank=4096)
       - newbkw_p13    : P=13 routed + strat tail (k_bank=4096)
       - newbkw_8k     : 2x bank (k_bank=8192, P=22) + uniform strat
       - dotproduct / cce / oldbkw
  4. Benchmarks v11 rebuild (poincare vs spherical) vs centroid reprojection (reproj).
"""

import argparse
import gc
import math
import os
import time
import cut_cross_entropy
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kmeans_v11,
    warmup_kmeans_graphs,
    warmup_polish_graphs,
)
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer
import parts.utils as utils

torch._inductor.config.disable_cpp_codegen = True
torch._inductor.config.triton.cudagraphs = False
torch._dynamo.config.force_parameter_static_shapes = False
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.accumulated_cache_size_limit = 1024

MIB = 1024.0 * 1024.0


# ---------------------------------------------------------------------------
# 1. Tree Builder, Leaf Stats (Centroid + Top-r Scatter), & Budget Helpers
# ---------------------------------------------------------------------------
def _principal_axis_order(sub: torch.Tensor) -> torch.Tensor:
    centered = sub - sub.mean(dim=0, keepdim=True)
    v = torch.randn(sub.shape[1], device=sub.device, dtype=sub.dtype)
    v = v / (torch.linalg.norm(v) + 1e-9)
    for _ in range(3):
        z = centered @ v
        v = centered.T @ z
        v = v / (torch.linalg.norm(v) + 1e-9)
    return torch.argsort(centered @ v)


def _split_into_m_leaves(W: torch.Tensor, idxs: torch.Tensor, m_leaves: int, out: list):
    if m_leaves <= 1:
        out.append(idxs)
        return
    n = idxs.shape[0]
    if n <= 1:
        out.append(idxs)
        for _ in range(m_leaves - 1):
            out.append(idxs.new_empty(0))
        return
    m_left = m_leaves // 2
    m_right = m_leaves - m_left
    order = _principal_axis_order(W[idxs])
    half = (n * m_left) // m_leaves
    _split_into_m_leaves(W, idxs[order[:half]], m_left, out)
    _split_into_m_leaves(W, idxs[order[half:]], m_right, out)


@torch.no_grad()
def build_v11_tree_buckets(
    W: torch.Tensor,
    depth: int,
    k_coarse: int = 32,
    slack: float = 1.10,
    sub_n: int = 16384,
    metric: str = "poincare",
    polish_steps: int = 3,
):
    V, _ = W.shape
    M = 1 << depth
    k_c = min(k_coarse, max(2, M // 2))
    S_bucket = math.ceil(slack * V / M)
    eff_sub_n = min(sub_n, V)
    use_g = W.device.type == "cuda"

    C_coarse, coarse_assign, _ = kmeans_v11(
        W,
        k=k_c,
        sub_n=eff_sub_n,
        metric=metric,
        polish_steps=polish_steps,
        return_assign=True,
        half_x=True,
        use_graph=use_g,
    )

    k_actual = C_coarse.shape[0]
    counts = torch.bincount(coarse_assign, minlength=k_actual).cpu().tolist()

    while True:
        m_alloc = [math.ceil(c / S_bucket) if c > 0 else 0 for c in counts]
        if sum(m_alloc) <= M:
            break
        S_bucket = math.ceil(S_bucket * 1.05)

    rem = M - sum(m_alloc)
    while rem > 0:
        best_c = max(
            (c for c in range(k_actual) if counts[c] > 0),
            key=lambda c: counts[c] / m_alloc[c],
        )
        m_alloc[best_c] += 1
        rem -= 1

    buckets = []
    for c in range(k_actual):
        if m_alloc[c] == 0:
            continue
        idxs = (coarse_assign == c).nonzero(as_tuple=True)[0]
        _split_into_m_leaves(W, idxs, m_alloc[c], buckets)

    leaf_tokens = torch.zeros((M, S_bucket), device=W.device, dtype=torch.long)
    leaf_valid = torch.zeros((M, S_bucket), device=W.device, dtype=torch.bool)
    for leaf_id, idxs in enumerate(buckets):
        cnt = idxs.shape[0]
        if cnt > 0:
            leaf_tokens[leaf_id, :cnt] = idxs
            leaf_valid[leaf_id, :cnt] = True
    return leaf_tokens, leaf_valid


@torch.no_grad()
def compute_leaf_stats(W: torch.Tensor, leaf_tokens: torch.Tensor, leaf_valid: torch.Tensor, r_quad: int = 4):
    """Computes leaf counts, centroids, log_n, and top-r scatter basis (M*r, D) via subspace iteration."""
    M, _ = leaf_tokens.shape
    D = W.shape[1]
    r = min(r_quad, D)
    leaf_counts = leaf_valid.sum(dim=1).long()
    cnt_f = leaf_counts.unsqueeze(1).clamp(min=1).float()
    valid_f = leaf_valid.unsqueeze(-1).float()

    w_leaf = W[leaf_tokens].float()
    leaf_centroids = (w_leaf * valid_f).sum(dim=1) / cnt_f
    log_n = torch.log(leaf_counts.float().clamp(min=1.0))

    centered = (w_leaf - leaf_centroids.unsqueeze(1)) * valid_f  # (M, S_bucket, D)
    active_leaf = leaf_counts > 1

    gen = torch.Generator(device=W.device).manual_seed(42)
    q_init = torch.randn((M, D, r), device=W.device, dtype=torch.float32, generator=gen)
    q_init, _ = torch.linalg.qr(q_init)
    Q = q_init

    for _ in range(6):
        Z = torch.bmm(centered, Q)                                         # (M, S, r)
        Y = torch.bmm(centered.transpose(1, 2), Z) / cnt_f.unsqueeze(-1)   # (M, D, r)
        Y = torch.where(active_leaf.view(M, 1, 1), Y, q_init)
        Q, _ = torch.linalg.qr(Y)

    Z = torch.bmm(centered, Q)
    var_r = (Z * Z).sum(dim=1) / cnt_f                                     # (M, r)
    var_r = torch.where(active_leaf.unsqueeze(1), var_r.clamp(min=0.0), 0.0)
    lb_flat = (Q.transpose(1, 2) * var_r.sqrt().unsqueeze(-1)).reshape(M * r, D)
    return leaf_counts, leaf_centroids, lb_flat, log_n


def rebudget_zipf_state(base_state, k_bank: int, tail_frac: float):
    W, heavy_idx, leaf_tokens, leaf_valid, leaf_counts, leaf_centroids, lb_flat, log_n, M, _, S_bucket, _, r_quad = base_state
    K_heavy = heavy_idx.shape[0]
    K_rem = max(1, k_bank - K_heavy)
    max_p = max(1, (K_rem - 1) // S_bucket)
    routed_frac = max(0.0, min(0.95, 1.0 - tail_frac))
    P = min(M - 1, max(1, min(int(routed_frac * K_rem) // S_bucket, max_p)))
    K_tail = max(1, k_bank - K_heavy - P * S_bucket)
    return (W, heavy_idx, leaf_tokens, leaf_valid, leaf_counts, leaf_centroids, lb_flat, log_n, M, P, S_bucket, K_tail, r_quad)


def build_strat_plan(M: int, P: int, K_tail: int, tiered: bool, dev: torch.device):
    U = M - P
    if K_tail < U:
        raise ValueError(f"Stratified tail requires K_tail ({K_tail}) >= M - P ({U}).")

    if not tiered:
        k_base = K_tail // U
        rem = K_tail % U
        counts_per_u = [k_base + (1 if idx < rem else 0) for idx in range(U)]
    else:
        n_warm = min(32, max(1, U // 6))
        n_mid = min(64, max(0, (U - n_warm) // 2))
        n_cold = U - n_warm - n_mid

        counts_per_u = [1] * U
        rem = K_tail - U
        if rem >= n_cold and n_cold > 0:
            for idx in range(n_warm + n_mid, U):
                counts_per_u[idx] += 1
            rem -= n_cold
        if n_mid > 0 and rem > 0:
            mid_add = min(rem // (n_warm + n_mid), max(1, rem // (3 * n_mid)))
            for idx in range(n_warm, n_warm + n_mid):
                counts_per_u[idx] += mid_add
            rem -= mid_add * n_mid
        if n_warm > 0 and rem > 0:
            warm_add = rem // n_warm
            rem_top = rem % n_warm
            for idx in range(n_warm):
                counts_per_u[idx] += warm_add + (1 if idx < rem_top else 0)

    assert sum(counts_per_u) == K_tail
    u_pos_l, j_l, k_l = [], [], []
    for u_idx, k_u in enumerate(counts_per_u):
        for j in range(k_u):
            u_pos_l.append(u_idx)
            j_l.append(float(j))
            k_l.append(float(k_u))

    return (
        torch.tensor(u_pos_l, dtype=torch.long, device=dev),
        torch.tensor(j_l, dtype=torch.float32, device=dev),
        torch.tensor(k_l, dtype=torch.float32, device=dev),
    )


# ---------------------------------------------------------------------------
# 2. Vectorized Routing Kernels & ZipfRoutedLossFn
# ---------------------------------------------------------------------------
def _route_batch_uniform_impl(
    h_chunks, lc_f, lb_flat, log_n, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int, r_quad: int,
):
    C = h_chunks.shape[0]
    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    cluster_scores = F.softmax(coarse_scores, dim=-1).amax(dim=1)
    sorted_clusters = torch.argsort(cluster_scores, dim=-1, descending=True)
    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]

    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    rand_u = torch.randint(0, M - P, (C, K_tail), device=h_chunks.device)
    rand_s = torch.randint(0, S_bucket, (C, K_tail), device=h_chunks.device)
    chosen_u = torch.gather(unrouted_c, 1, rand_u)
    tail_idx = leaf_tokens[chosen_u, rand_s]
    tail_valid = leaf_valid[chosen_u, rand_s]

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)

    w_val = float((M - P) * S_bucket) / float(K_tail)
    tail_weights = torch.full((C, K_tail), w_val, dtype=torch.float32, device=h_chunks.device)
    return bank_indices, bank_valids, tail_weights


def _route_batch_is_impl(
    h_chunks, lc_f, lb_flat, log_n, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int, r_quad: int,
):
    C = h_chunks.shape[0]
    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    cluster_scores = F.softmax(coarse_scores, dim=-1).amax(dim=1)
    sorted_scores, sorted_clusters = torch.sort(cluster_scores, dim=-1, descending=True)

    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]
    unrouted_scores = sorted_scores[:, P:]

    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    u_counts = leaf_counts[unrouted_c].float()
    active_u = u_counts > 0.0
    u_raw = torch.where(active_u, unrouted_scores.clamp(min=1e-9), 0.0)
    u_prob = u_raw / u_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    u_unif = active_u.float() / active_u.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    q = 0.85 * u_prob + 0.15 * u_unif

    cdf = torch.cumsum(q, dim=-1)
    cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
    u_draw = torch.rand((C, K_tail), device=h_chunks.device)
    rand_u = torch.searchsorted(cdf, u_draw, right=True).clamp(max=M - P - 1)

    chosen_u = torch.gather(unrouted_c, 1, rand_u)
    chosen_q = torch.gather(q, 1, rand_u).clamp(min=1e-9)
    chosen_cnt = leaf_counts[chosen_u]

    s_draw = torch.rand((C, K_tail), device=h_chunks.device)
    rand_s = torch.minimum(
        torch.floor(s_draw * chosen_cnt.float()).long(),
        (chosen_cnt - 1).clamp(min=0),
    )
    tail_idx = leaf_tokens[chosen_u, rand_s]
    tail_valid = (chosen_cnt > 0) & leaf_valid[chosen_u, rand_s]
    tail_weights = torch.where(chosen_cnt > 0, chosen_cnt.float() / (chosen_q * float(K_tail)), 0.0)

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)
    return bank_indices, bank_valids, tail_weights


def _route_batch_strat_impl(
    h_chunks, lc_f, lb_flat, log_n, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int, r_quad: int,
):
    C = h_chunks.shape[0]
    U = M - P
    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    cluster_scores = F.softmax(coarse_scores, dim=-1).amax(dim=1)
    sorted_clusters = torch.argsort(cluster_scores, dim=-1, descending=True)

    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]
    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    chosen_u = unrouted_c[:, slot_u_pos]
    chosen_cnt_l = leaf_counts[chosen_u]
    chosen_cnt = chosen_cnt_l.float()

    u_phase = torch.rand((C, U), device=h_chunks.device)[:, slot_u_pos]
    rand_s = torch.minimum(
        torch.floor((slot_j.unsqueeze(0) + u_phase) * chosen_cnt / slot_k.unsqueeze(0)).long(),
        (chosen_cnt_l - 1).clamp(min=0),
    )
    tail_idx = leaf_tokens[chosen_u, rand_s]
    tail_valid = (chosen_cnt_l > 0) & leaf_valid[chosen_u, rand_s]
    tail_weights = torch.where(chosen_cnt_l > 0, chosen_cnt / slot_k.unsqueeze(0), 0.0)

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)
    return bank_indices, bank_valids, tail_weights


def _route_batch_quad_strat_impl(
    h_chunks, lc_f, lb_flat, log_n, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int, r_quad: int,
):
    C, B_c, _ = h_chunks.shape
    U = M - P
    mean_scores = torch.matmul(h_chunks, lc_f.T)
    quad_proj = torch.matmul(h_chunks, lb_flat.T).view(C, B_c, M, r_quad)
    quad_var = quad_proj.square().sum(dim=-1)
    leaf_log_mass = log_n.view(1, 1, M) + mean_scores + 0.5 * quad_var

    cluster_scores = F.softmax(leaf_log_mass, dim=-1).amax(dim=1)
    sorted_clusters = torch.argsort(cluster_scores, dim=-1, descending=True)

    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]
    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    chosen_u = unrouted_c[:, slot_u_pos]
    chosen_cnt_l = leaf_counts[chosen_u]
    chosen_cnt = chosen_cnt_l.float()

    u_phase = torch.rand((C, U), device=h_chunks.device)[:, slot_u_pos]
    rand_s = torch.minimum(
        torch.floor((slot_j.unsqueeze(0) + u_phase) * chosen_cnt / slot_k.unsqueeze(0)).long(),
        (chosen_cnt_l - 1).clamp(min=0),
    )
    tail_idx = leaf_tokens[chosen_u, rand_s]
    tail_valid = (chosen_cnt_l > 0) & leaf_valid[chosen_u, rand_s]
    tail_weights = torch.where(chosen_cnt_l > 0, chosen_cnt / slot_k.unsqueeze(0), 0.0)

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)
    return bank_indices, bank_valids, tail_weights


def _route_batch_quad_is_impl(
    h_chunks, lc_f, lb_flat, log_n, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int, r_quad: int,
):
    C, B_c, _ = h_chunks.shape
    mean_scores = torch.matmul(h_chunks, lc_f.T)
    quad_proj = torch.matmul(h_chunks, lb_flat.T).view(C, B_c, M, r_quad)
    quad_var = quad_proj.square().sum(dim=-1)
    leaf_log_mass = log_n.view(1, 1, M) + mean_scores + 0.5 * quad_var

    cluster_scores = F.softmax(leaf_log_mass, dim=-1).amax(dim=1)
    sorted_scores, sorted_clusters = torch.sort(cluster_scores, dim=-1, descending=True)

    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]
    unrouted_scores = sorted_scores[:, P:]

    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    u_counts = leaf_counts[unrouted_c].float()
    active_u = u_counts > 0.0
    u_raw = torch.where(active_u, unrouted_scores.clamp(min=1e-9), 0.0)
    u_prob = u_raw / u_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    u_unif = active_u.float() / active_u.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    q = 0.85 * u_prob + 0.15 * u_unif

    cdf = torch.cumsum(q, dim=-1)
    cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
    u_draw = torch.rand((C, K_tail), device=h_chunks.device)
    rand_u = torch.searchsorted(cdf, u_draw, right=True).clamp(max=M - P - 1)

    chosen_u = torch.gather(unrouted_c, 1, rand_u)
    chosen_q = torch.gather(q, 1, rand_u).clamp(min=1e-9)
    chosen_cnt = leaf_counts[chosen_u]

    s_draw = torch.rand((C, K_tail), device=h_chunks.device)
    rand_s = torch.minimum(
        torch.floor(s_draw * chosen_cnt.float()).long(),
        (chosen_cnt - 1).clamp(min=0),
    )
    tail_idx = leaf_tokens[chosen_u, rand_s]
    tail_valid = (chosen_cnt > 0) & leaf_valid[chosen_u, rand_s]
    tail_weights = torch.where(chosen_cnt > 0, chosen_cnt.float() / (chosen_q * float(K_tail)), 0.0)

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)
    return bank_indices, bank_valids, tail_weights


def _fwd_chunk_impl(
    h_c: torch.Tensor, t_c: torch.Tensor, centroids: torch.Tensor,
    bank_idx: torch.Tensor, bank_valid: torch.Tensor, tail_weights_c: torch.Tensor, exact_cut: int,
):
    sub_c = centroids[bank_idx].float()
    pos_c = centroids[t_c].float()

    bank_logits = h_c @ sub_c.T
    pos_score = (h_c * pos_c).sum(dim=-1, keepdim=True)

    is_target = bank_idx.unsqueeze(0) == t_c.unsqueeze(1)
    active_mask = (~is_target) & bank_valid.unsqueeze(0)
    masked_logits = bank_logits.masked_fill(~active_mask, -1e9)

    overall_max = torch.maximum(pos_score, masked_logits.max(dim=1, keepdim=True).values)
    pos_exp = torch.exp(pos_score - overall_max)
    exact_exp = (torch.exp(masked_logits[:, :exact_cut] - overall_max) * active_mask[:, :exact_cut]).sum(
        dim=1, keepdim=True
    )
    tail_exp = (
        torch.exp(masked_logits[:, exact_cut:] - overall_max)
        * active_mask[:, exact_cut:]
        * tail_weights_c.unsqueeze(0)
    ).sum(dim=1, keepdim=True)

    lse = overall_max + torch.log(pos_exp + exact_exp + tail_exp)
    loss_sum = (-pos_score + lse).sum()
    return loss_sum, lse.squeeze(1)


def _bwd_chunk_impl(
    h_c: torch.Tensor, t_c: torch.Tensor, centroids: torch.Tensor,
    bank_idx: torch.Tensor, bank_valid: torch.Tensor, tail_weights_c: torch.Tensor,
    lse_c: torch.Tensor, scale_loss: torch.Tensor, exact_cut: int,
):
    sub_c = centroids[bank_idx].float()
    pos_c = centroids[t_c].float()

    bank_logits = h_c @ sub_c.T
    pos_score = (h_c * pos_c).sum(dim=-1, keepdim=True)
    lse_col = lse_c.unsqueeze(1)

    p_pos = torch.exp(pos_score - lse_col)
    d_pos_score = scale_loss * (p_pos - 1.0)

    is_target = bank_idx.unsqueeze(0) == t_c.unsqueeze(1)
    active_mask = (~is_target) & bank_valid.unsqueeze(0)

    masked_logits = torch.where(active_mask, bank_logits, lse_col - 100.0)
    p_bank = torch.where(active_mask, torch.exp(masked_logits - lse_col), 0.0)

    col_scale = torch.cat([scale_loss.expand(exact_cut), scale_loss * tail_weights_c], dim=0).unsqueeze(0)
    d_bank_logits = p_bank * col_scale

    d_h_c = d_pos_score * pos_c + d_bank_logits @ sub_c
    d_pos_c = d_pos_score * h_c
    d_sub_c = d_bank_logits.T @ h_c
    return d_h_c, d_pos_c, d_sub_c


_ROUTE_FNS = {
    "unif": _route_batch_uniform_impl,
    "is": _route_batch_is_impl,
    "strat": _route_batch_strat_impl,
    "quad_strat": _route_batch_quad_strat_impl,
    "quad_is": _route_batch_quad_is_impl,
}
_ROUTE_EAGER = dict(_ROUTE_FNS)
_FWD_CHUNK_FN = _fwd_chunk_impl
_BWD_CHUNK_FN = _bwd_chunk_impl


def configure_zipf_kernels(enable_compile: bool):
    global _FWD_CHUNK_FN, _BWD_CHUNK_FN
    if enable_compile:
        for k, fn in _ROUTE_EAGER.items():
            _ROUTE_FNS[k] = torch.compile(fn)
        _FWD_CHUNK_FN = torch.compile(_fwd_chunk_impl)
        _BWD_CHUNK_FN = torch.compile(_bwd_chunk_impl)
    else:
        for k, fn in _ROUTE_EAGER.items():
            _ROUTE_FNS[k] = fn
        _FWD_CHUNK_FN = _fwd_chunk_impl
        _BWD_CHUNK_FN = _bwd_chunk_impl


def compute_banks_for_batch(
    h_flat, leaf_centroids, lb_flat, log_n, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int, r_quad: int,
    chunk_sz: int, route_mode: str,
):
    N = h_flat.shape[0]
    route_fn = _ROUTE_FNS[route_mode]
    route_eager = _ROUTE_EAGER[route_mode]

    if N % chunk_sz == 0:
        num_chunks = N // chunk_sz
        return route_fn(
            h_flat.view(num_chunks, chunk_sz, -1).float(),
            leaf_centroids.float(), lb_flat.float(), log_n.float(),
            heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
            slot_u_pos, slot_j, slot_k, M, P, S_bucket, K_tail, r_quad,
        )
    n_full = N // chunk_sz
    b_l, v_l, w_l = [], [], []
    if n_full > 0:
        bi, bv, tw = route_fn(
            h_flat[: n_full * chunk_sz].view(n_full, chunk_sz, -1).float(),
            leaf_centroids.float(), lb_flat.float(), log_n.float(),
            heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
            slot_u_pos, slot_j, slot_k, M, P, S_bucket, K_tail, r_quad,
        )
        b_l.append(bi); v_l.append(bv); w_l.append(tw)
    bi_r, bv_r, tw_r = route_eager(
        h_flat[n_full * chunk_sz :].unsqueeze(0).float(),
        leaf_centroids.float(), lb_flat.float(), log_n.float(),
        heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
        slot_u_pos, slot_j, slot_k, M, P, S_bucket, K_tail, r_quad,
    )
    b_l.append(bi_r); v_l.append(bv_r); w_l.append(tw_r)
    return torch.cat(b_l, dim=0), torch.cat(v_l, dim=0), torch.cat(w_l, dim=0)


class ZipfRoutedLossFn(torch.autograd.Function):
    @staticmethod
    @torch._dynamo.disable(recursive=False)
    def forward(
        ctx,
        h_flat: torch.Tensor,
        targets: torch.Tensor,
        centroids: torch.Tensor,
        heavy_idx: torch.Tensor,
        leaf_tokens: torch.Tensor,
        leaf_valid: torch.Tensor,
        leaf_counts: torch.Tensor,
        leaf_centroids: torch.Tensor,
        lb_flat: torch.Tensor,
        log_n: torch.Tensor,
        slot_u_pos: torch.Tensor,
        slot_j: torch.Tensor,
        slot_k: torch.Tensor,
        M: int,
        P: int,
        S_bucket: int,
        K_tail: int,
        r_quad: int,
        chunk_sz: int,
        route_mode: str,
        fixed_banks: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        N = h_flat.shape[0]
        K_heavy = heavy_idx.shape[0]
        exact_cut = K_heavy + P * S_bucket

        with torch.no_grad():
            if fixed_banks is not None:
                bank_indices, bank_valids, tail_weights = fixed_banks
            else:
                bank_indices, bank_valids, tail_weights = compute_banks_for_batch(
                    h_flat, leaf_centroids, lb_flat, log_n,
                    heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
                    slot_u_pos, slot_j, slot_k, M, P, S_bucket, K_tail, r_quad,
                    chunk_sz, route_mode,
                )

            lse_all = torch.empty((N,), dtype=torch.float32, device=h_flat.device)
            tot_loss = h_flat.new_zeros((), dtype=torch.float32)

            for c_idx, i in enumerate(range(0, N, chunk_sz)):
                h_c = h_flat[i : i + chunk_sz].float()
                t_c = targets[i : i + chunk_sz]
                loss_sum, lse_c = _FWD_CHUNK_FN(
                    h_c, t_c, centroids,
                    bank_indices[c_idx], bank_valids[c_idx], tail_weights[c_idx], exact_cut,
                )
                tot_loss = tot_loss + loss_sum
                lse_all[i : i + chunk_sz].copy_(lse_c)

        ctx.save_for_backward(h_flat, targets, centroids, bank_indices, bank_valids, tail_weights, lse_all)
        ctx.chunk_sz = chunk_sz
        ctx.exact_cut = exact_cut
        return tot_loss / float(N)

    @staticmethod
    @torch._dynamo.disable(recursive=False)
    def backward(ctx, grad_out: torch.Tensor):
        h_flat, targets, centroids, bank_indices, bank_valids, tail_weights, lse_all = ctx.saved_tensors
        chunk_sz = ctx.chunk_sz
        exact_cut = ctx.exact_cut
        N = h_flat.shape[0]

        scale_loss = grad_out.float() / float(N)
        grad_h = torch.empty_like(h_flat) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(centroids) if ctx.needs_input_grad[2] else None

        for c_idx, i in enumerate(range(0, N, chunk_sz)):
            h_c = h_flat[i : i + chunk_sz].float()
            t_c = targets[i : i + chunk_sz]
            lse_c = lse_all[i : i + chunk_sz]
            b_idx = bank_indices[c_idx]

            d_h_c, d_pos_c, d_sub_c = _BWD_CHUNK_FN(
                h_c, t_c, centroids,
                b_idx, bank_valids[c_idx], tail_weights[c_idx],
                lse_c, scale_loss, exact_cut,
            )
            if grad_h is not None:
                grad_h[i : i + chunk_sz] = d_h_c.to(grad_h.dtype)
            if grad_w is not None:
                grad_w.index_add_(0, t_c, d_pos_c.to(grad_w.dtype))
                grad_w.index_add_(0, b_idx, d_sub_c.to(grad_w.dtype))

        return (
            grad_h, None, grad_w,
            None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None,
        )


def loss_zipf_oldbkw(
    h_flat, targets, centroids, heavy_idx, leaf_tokens, leaf_valid,
    M: int, P: int, S_bucket: int, K_tail: int, chunk_sz: int,
    cached_lc: torch.Tensor | None = None,
    fixed_banks: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if cached_lc is None:
        with torch.no_grad():
            leaf_embs = centroids[leaf_tokens] * leaf_valid.unsqueeze(-1).to(centroids.dtype)
            leaf_counts = leaf_valid.sum(dim=1, keepdim=True).clamp(min=1).to(centroids.dtype)
            leaf_centroids = leaf_embs.sum(dim=1) / leaf_counts
    else:
        leaf_centroids = cached_lc.to(centroids.dtype)

    N = h_flat.shape[0]
    tot = 0.0
    K_heavy = heavy_idx.shape[0]
    heavy_valid = torch.ones(K_heavy, dtype=torch.bool, device=h_flat.device)
    exact_cut = K_heavy + P * S_bucket
    default_tail_scale = float((M - P) * S_bucket) / float(K_tail)

    for c_idx, i in enumerate(range(0, N, chunk_sz)):
        h_c = h_flat[i : i + chunk_sz]
        t_c = targets[i : i + chunk_sz]
        with torch.no_grad():
            if fixed_banks is not None:
                bank_idx = fixed_banks[0][c_idx]
                bank_valid = fixed_banks[1][c_idx].unsqueeze(0)
                tail_w = fixed_banks[2][c_idx].unsqueeze(0)
            else:
                coarse_scores = h_c @ leaf_centroids.T
                cluster_scores = F.softmax(coarse_scores.float(), dim=-1).max(dim=0).values
                sorted_clusters = torch.argsort(cluster_scores, descending=True)
                routed_c, unrouted_c = sorted_clusters[:P], sorted_clusters[P:]
                routed_idx = leaf_tokens[routed_c].reshape(-1)
                routed_valid = leaf_valid[routed_c].reshape(-1)
                rand_u = torch.randint(0, M - P, (K_tail,), device=h_flat.device)
                rand_s = torch.randint(0, S_bucket, (K_tail,), device=h_flat.device)
                tail_idx = leaf_tokens[unrouted_c[rand_u], rand_s]
                tail_valid = leaf_valid[unrouted_c[rand_u], rand_s]
                bank_idx = torch.cat([heavy_idx, routed_idx, tail_idx], dim=0)
                bank_valid = torch.cat([heavy_valid, routed_valid, tail_valid], dim=0).unsqueeze(0)
                tail_w = default_tail_scale

        sub_c, pos_c = centroids[bank_idx], centroids[t_c]
        bank_logits = (h_c @ sub_c.T).float()
        pos_score = (h_c * pos_c).sum(dim=-1).float()
        is_target = bank_idx.unsqueeze(0) == t_c.unsqueeze(1)
        masked_logits = bank_logits.masked_fill(is_target | (~bank_valid), -1e9)

        overall_max = torch.maximum(pos_score.unsqueeze(1), masked_logits.max(dim=1, keepdim=True).values)
        pos_exp = torch.exp(pos_score.unsqueeze(1) - overall_max)
        exact_exp = torch.exp(masked_logits[:, :exact_cut] - overall_max).sum(dim=1, keepdim=True)
        tail_exp = (tail_w * torch.exp(masked_logits[:, exact_cut:] - overall_max)).sum(dim=1, keepdim=True)
        tot = tot + (-pos_score.unsqueeze(1) + overall_max + torch.log(pos_exp + exact_exp + tail_exp)).sum()
    return tot / N


# ---------------------------------------------------------------------------
# 3. 4L Training Model (Matches kkadam3.py) & Head-Only Benchmark Module
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, hidden_dim: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.c_fc = nn.Linear(n_embd, hidden_dim, bias=False)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden_dim, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.c_proj(self.gelu(self.c_fc(self.ln_2(x))))


class PoincTrainGPT(nn.Module):
    def __init__(self, V: int, T: int, D: int, n_layer: int, n_head: int, hidden_dim: int, args):
        super().__init__()
        self.D = D
        self.args = args
        self.wte = nn.Embedding(V, D)
        self.wpe = nn.Embedding(T, D)
        self.blocks = nn.ModuleList([Block(D, n_head, hidden_dim) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(D)
        self.lm_head = nn.Linear(D, V, bias=False)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.wte.weight = self.lm_head.weight

        self.K_heavy = min(args.k_heavy, max(0, V - args.k_bank))
        V_tail = max(1, V - self.K_heavy)
        self.depth = args.tree_depth if V_tail > 2048 else 4
        self.M = 1 << self.depth
        S_bucket = math.ceil(args.slack * V_tail / self.M)
        dev = self.wte.weight.device

        self.register_buffer("token_freq", torch.zeros(V, dtype=torch.float32, device=dev))
        self.register_buffer("heavy_idx", torch.arange(self.K_heavy, dtype=torch.long, device=dev))
        self.register_buffer("leaf_tokens", torch.zeros((self.M, S_bucket), dtype=torch.long, device=dev))
        self.register_buffer("leaf_valid", torch.zeros((self.M, S_bucket), dtype=torch.bool, device=dev))
        self.register_buffer("leaf_counts", torch.zeros((self.M,), dtype=torch.long, device=dev))
        self.register_buffer("leaf_centroids", torch.zeros((self.M, D), dtype=torch.float32, device=dev))
        self.register_buffer("lb_flat", torch.zeros((self.M * args.r_quad, D), dtype=torch.float32, device=dev))
        self.register_buffer("log_n", torch.zeros((self.M,), dtype=torch.float32, device=dev))
        self._update_budget(S_bucket)

    def _update_budget(self, S_bucket: int):
        self.S_bucket = S_bucket
        K_rem = max(1, self.args.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // S_bucket)
        self.P = min(self.M - 1, max(1, min((2 * K_rem) // (3 * S_bucket), max_p)))
        self.K_tail = max(1, self.args.k_bank - self.K_heavy - self.P * S_bucket)
        u_pos, sj, sk = build_strat_plan(self.M, self.P, self.K_tail, tiered=False, dev=self.wte.weight.device)
        self.register_buffer("slot_u_pos", u_pos)
        self.register_buffer("slot_j", sj)
        self.register_buffer("slot_k", sk)

    @torch.no_grad()
    def track_targets(self, targets: torch.Tensor):
        counts = torch.bincount(targets.reshape(-1), minlength=self.token_freq.shape[0]).float()
        self.token_freq.mul_(0.98).add_(counts)

    @torch.no_grad()
    def refresh_leaf_stats(self):
        lcnt, lc, lbf, ln = compute_leaf_stats(self.wte.weight, self.leaf_tokens, self.leaf_valid, self.args.r_quad)
        self.leaf_counts.copy_(lcnt)
        self.leaf_centroids.copy_(lc)
        self.lb_flat.copy_(lbf)
        self.log_n.copy_(ln)

    @torch.no_grad()
    def refresh_vocab_tree(self, metric: str = "poincare"):
        freq_order = torch.argsort(self.token_freq, descending=True)
        heavy, tail_vocab = freq_order[: self.K_heavy], freq_order[self.K_heavy :]
        lt, lv = build_v11_tree_buckets(
            self.wte.weight[tail_vocab], self.depth,
            k_coarse=self.args.k_coarse, slack=self.args.slack, sub_n=self.args.sub_n,
            metric=metric, polish_steps=self.args.polish_steps,
        )
        if lt.shape != self.leaf_tokens.shape:
            self.leaf_tokens = torch.zeros_like(lt)
            self.leaf_valid = torch.zeros_like(lv)
            self._update_budget(lt.shape[1])
        self.heavy_idx.copy_(heavy)
        self.leaf_tokens.copy_(tail_vocab[lt])
        self.leaf_valid.copy_(lv)
        self.refresh_leaf_stats()

    @torch.no_grad()
    def get_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x).view(-1, self.D)

    @torch._dynamo.disable(recursive=False)
    def _run_zipf(self, h_flat: torch.Tensor, t_flat: torch.Tensor) -> torch.Tensor:
        return ZipfRoutedLossFn.apply(
            h_flat, t_flat, self.wte.weight,
            self.heavy_idx, self.leaf_tokens, self.leaf_valid, self.leaf_counts,
            self.leaf_centroids, self.lb_flat, self.log_n,
            self.slot_u_pos, self.slot_j, self.slot_k,
            self.M, self.P, self.S_bucket, self.K_tail, self.args.r_quad,
            self.args.chunk, "strat",
        )

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        h = self.ln_f(x)
        if targets is None:
            return h
        return self._run_zipf(h.view(-1, self.D), targets.view(-1))


def evaluate_exact_ce(model: PoincTrainGPT, val_batches) -> float:
    model.eval()
    tot_ce = 0.0
    W_f = model.wte.weight.float()
    with torch.no_grad():
        for vx, vy in val_batches:
            h_flat = model.get_hidden(vx).float()
            t_flat = vy.reshape(-1)
            n_tok, chunk_loss = h_flat.shape[0], 0.0
            for i in range(0, n_tok, 1024):
                chunk_loss += F.cross_entropy(h_flat[i : i + 1024] @ W_f.T, t_flat[i : i + 1024], reduction="sum").item()
            tot_ce += chunk_loss / n_tok
    model.train()
    return tot_ce / len(val_batches)


def train_or_load_checkpoint(V: int, args, val_batches, dev: torch.device):
    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
    if os.path.exists(args.ckpt) and not args.retrain:
        ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
        print(f"[CKPT] Loaded {args.ckpt} (steps={ckpt['steps']}, val_ce={ckpt['val_ce']:.4f})")
        return ckpt

    print(f"[TRAIN] Training 4L PoincareSOAP GPT ({args.train_steps} steps) -> {args.ckpt} ...")
    get_batch = utils.get_get_batch(args.T, args.B, args.dataset, str(dev))
    utils.seed_all(args.seed)
    m = PoincTrainGPT(V, args.T, args.D, args.train_layers, args.n_head, args.train_hidden, args).to(dev)

    k_c = min(args.k_coarse, max(2, m.M // 2))
    eff_n = min(args.sub_n, max(1, V - m.K_heavy))
    warmup_kmeans_graphs([(k_c, args.D)], sub_n=eff_n, metric="poincare", half_x=True, device=str(dev))
    warmup_polish_graphs([(k_c, args.D)], sub_n=eff_n, steps=args.polish_steps, metric="poincare", half_x=True, device=str(dev))

    m.refresh_vocab_tree("poincare")
    opt = PoincareSOAPOptimizer(
        m.parameters(), lr=1e-3, beta1=0.9, beta2=0.999,
        weight_decay=0.01, use_grms=True, use_soap=True, kron_freq=50,
    )

    configure_zipf_kernels(True)
    compiled_m = torch.compile(m)
    bx_s, by_s = get_batch("train", args.T)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = compiled_m(bx_s, by_s)
        loss.backward()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    early_steps = (1, 2, 5, 25, 100)
    init_tree = None
    t0 = time.perf_counter()
    for it in range(args.train_steps):
        step = it + 1
        bx, by = get_batch("train", args.T)
        m.track_targets(by)
        if step in early_steps or step % 1000 == 0:
            m.refresh_vocab_tree("poincare")
        elif step % 50 == 0:
            m.refresh_leaf_stats()

        if step == 25:
            init_tree = {
                "heavy_idx": m.heavy_idx.detach().clone(),
                "leaf_tokens": m.leaf_tokens.detach().clone(),
                "leaf_valid": m.leaf_valid.detach().clone(),
                "leaf_counts": m.leaf_counts.detach().clone(),
                "leaf_centroids": m.leaf_centroids.detach().clone(),
                "lb_flat": m.lb_flat.detach().clone(),
                "log_n": m.log_n.detach().clone(),
            }

        # Cosine LR matching kkadam3
        if it < 100:
            lr = 1e-3 * (it + 1) / 101.0
        else:
            decay = (it - 100) / max(1, 30000 - 100)
            lr = 1e-4 + 0.5 * (1.0 + math.cos(math.pi * decay)) * (1e-3 - 1e-4)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss = compiled_m(bx, by)
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    val_ce = evaluate_exact_ce(m, val_batches)
    print(f"[TRAIN] Done in {elapsed:.1f}s ({elapsed * 1000.0 / args.train_steps:.1f} ms/step) | val_ce={val_ce:.4f}")

    if init_tree is None:
        init_tree = {
            "heavy_idx": m.heavy_idx.detach().clone(),
            "leaf_tokens": m.leaf_tokens.detach().clone(),
            "leaf_valid": m.leaf_valid.detach().clone(),
            "leaf_counts": m.leaf_counts.detach().clone(),
            "leaf_centroids": m.leaf_centroids.detach().clone(),
            "lb_flat": m.lb_flat.detach().clone(),
            "log_n": m.log_n.detach().clone(),
        }

    ckpt = {
        "steps": args.train_steps,
        "val_ce": val_ce,
        "V": V,
        "D": args.D,
        "T": args.T,
        "train_layers": args.train_layers,
        "n_head": args.n_head,
        "train_hidden": args.train_hidden,
        "M": m.M,
        "S_bucket": m.S_bucket,
        "r_quad": args.r_quad,
        "model_state": m.state_dict(),
        "init_tree": init_tree,
    }
    torch.save(ckpt, args.ckpt)
    del compiled_m, m, opt
    cleanup_cuda()
    return ckpt


# ---------------------------------------------------------------------------
# 4. Variant Specs & Real-Checkpoint Parity + Competitor Diagnostics
# ---------------------------------------------------------------------------
VARIANT_SPECS = {
    "newbkw":         ("zipf", "unif",       None, None, False),
    "newbkw_is":      ("zipf", "is",         None, None, False),
    "newbkw_strat":   ("zipf", "strat",      None, None, False),
    "newbkw_tiered":  ("zipf", "strat",      None, None, True),
    "newbkw_quad":    ("zipf", "quad_strat", None, None, False),
    "newbkw_quad_is": ("zipf", "quad_is",    None, None, False),
    "newbkw_p13":     ("zipf", "strat",      4096, 0.10, False),
    "newbkw_8k":      ("zipf", "strat",      8192, None, False),
    "oldbkw":         ("oldbkw", "",         None, None, False),
    "dotproduct":     ("dot", "",            None, None, False),
    "cce":            ("cce", "",            None, None, False),
}


def resolve_state_for_variant(name: str, base_state, default_k_bank: int, default_tail_frac: float):
    kind, route_mode, k_bank_ov, tail_frac_ov, tiered = VARIANT_SPECS[name]
    kb = default_k_bank if k_bank_ov is None else k_bank_ov
    tf = default_tail_frac if tail_frac_ov is None else tail_frac_ov
    st = rebudget_zipf_state(base_state, kb, tf)
    _, _, _, _, _, _, _, _, M, P, _, K_tail, _ = st
    dev = st[0].device
    if "strat" in route_mode:
        u_pos, sj, sk = build_strat_plan(M, P, K_tail, tiered=tiered, dev=dev)
    else:
        u_pos = torch.empty(0, dtype=torch.long, device=dev)
        sj = torch.empty(0, dtype=torch.float32, device=dev)
        sk = torch.empty(0, dtype=torch.float32, device=dev)
    return kind, route_mode, st, (u_pos, sj, sk)


@torch.no_grad()
def compute_competitor_metrics(
    h_flat: torch.Tensor,
    targets: torch.Tensor,
    W: torch.Tensor,
    bank_indices: torch.Tensor,
    bank_valids: torch.Tensor,
    exact_cut: int,
    chunk_sz: int,
):
    N, V = h_flat.shape[0], W.shape[0]
    tail_masses, missed_flags, caught_flags = [], [], []
    W_f = W.float()

    for c_idx, i in enumerate(range(0, N, chunk_sz)):
        h_c = h_flat[i : i + chunk_sz].float()
        t_c = targets[i : i + chunk_sz]
        B_c = h_c.shape[0]

        logits = h_c @ W_f.T
        probs = F.softmax(logits, dim=-1)

        exact_mask = torch.zeros((B_c, V), dtype=torch.bool, device=h_flat.device)
        exact_cols = bank_indices[c_idx, :exact_cut][bank_valids[c_idx, :exact_cut]]
        exact_mask[:, exact_cols] = True
        exact_mask.scatter_(1, t_c.unsqueeze(1), True)

        tm = probs.masked_fill(exact_mask, 0.0).sum(dim=-1)
        tail_masses.append(tm)

        comp_logits = logits.scatter(1, t_c.unsqueeze(1), -1e9)
        top_comp = comp_logits.argmax(dim=-1)
        is_missed = ~exact_mask.gather(1, top_comp.unsqueeze(1)).squeeze(1)
        missed_flags.append(is_missed)

        tail_idx = bank_indices[c_idx, exact_cut:]
        tail_v = bank_valids[c_idx, exact_cut:]
        in_tail = ((tail_idx.unsqueeze(0) == top_comp.unsqueeze(1)) & tail_v.unsqueeze(0)).any(dim=1)
        caught_flags.append(in_tail & is_missed)

    tm_all = torch.cat(tail_masses, dim=0)
    missed_all = torch.cat(missed_flags, dim=0)
    caught_all = torch.cat(caught_flags, dim=0)

    n_miss = int(missed_all.sum().item())
    n_caught = int(caught_all.sum().item())
    return {
        "tail_med": tm_all.median().item() * 100.0,
        "tail_mean": tm_all.mean().item() * 100.0,
        "miss_top1": missed_all.float().mean().item() * 100.0,
        "catch_pct": (100.0 * n_caught / n_miss) if n_miss > 0 else 100.0,
    }


def eval_state_on_real_batch(
    vname: str, base_state, h_real: torch.Tensor, t_real: torch.Tensor,
    gh_ref: torch.Tensor, gw_ref: torch.Tensor, l_ref_val: float, chunk_sz: int, args,
):
    kind, route_mode, st, (u_pos, sj, sk) = resolve_state_for_variant(
        vname, base_state, args.k_bank, args.tail_frac
    )
    W_trained, h_idx, lt, lv, lcnt, lc, lbf, ln, M, P, S_bucket, K_tail, r_quad = st

    h_m = h_real.detach().clone().requires_grad_(True)
    W_m = W_trained.detach().clone().requires_grad_(True)

    if kind == "cce":
        loss_m = cut_cross_entropy.linear_cross_entropy(
            h_m.unsqueeze(0).to(torch.bfloat16), W_m.to(torch.bfloat16), t_real.unsqueeze(0), impl="torch_compile"
        )
        p_str, kt_str = "all", "0"
        comp = {"tail_med": 0.0, "tail_mean": 0.0, "miss_top1": 0.0, "catch_pct": 100.0}
    else:
        with torch.no_grad():
            banks = compute_banks_for_batch(
                h_m, lc, lbf, ln, h_idx, lt, lv, lcnt, u_pos, sj, sk,
                M, P, S_bucket, K_tail, r_quad, chunk_sz, route_mode,
            )
            comp = compute_competitor_metrics(
                h_m, t_real, W_m, banks[0], banks[1], h_idx.shape[0] + P * S_bucket, chunk_sz
            )
        loss_m = ZipfRoutedLossFn.apply(
            h_m, t_real, W_m, h_idx, lt, lv, lcnt, lc, lbf, ln, u_pos, sj, sk,
            M, P, S_bucket, K_tail, r_quad, chunk_sz, route_mode, banks,
        )
        p_str, kt_str = str(P), str(K_tail)

    loss_m.backward()
    gh_m, gw_m = h_m.grad.detach(), W_m.grad.detach()
    return {
        "name": vname, "P": p_str, "K_tail": kt_str,
        "loss_err": loss_m.item() - l_ref_val,
        "cos_h": F.cosine_similarity(gh_m.reshape(1, -1), gh_ref.reshape(1, -1)).item(),
        "rel_h": (gh_m - gh_ref).norm().item() / (gh_ref.norm().item() + 1e-12),
        "cos_w": F.cosine_similarity(gw_m.reshape(1, -1), gw_ref.reshape(1, -1)).item(),
        "rel_w": (gw_m - gw_ref).norm().item() / (gw_ref.norm().item() + 1e-12),
        **comp,
    }


def run_v11_vs_reproj_bench(ckpt, h_real, t_real, gh_ref, gw_ref, l_ref_val, base_state, args, dev):
    W_trained = ckpt["model_state"]["wte.weight"].to(dev).float()
    token_freq = ckpt["model_state"]["token_freq"].to(dev).float()
    init_tree = ckpt["init_tree"]
    M, S_bucket, r_quad = ckpt["M"], ckpt["S_bucket"], ckpt["r_quad"]
    depth = int(round(math.log2(M)))
    K_heavy = init_tree["heavy_idx"].shape[0]

    k_c = min(args.k_coarse, max(2, M // 2))
    eff_n = min(args.sub_n, max(1, W_trained.shape[0] - K_heavy))
    warmup_kmeans_graphs([(k_c, args.D)], sub_n=eff_n, metric="poincare", half_x=True, device=str(dev))
    warmup_polish_graphs([(k_c, args.D)], sub_n=eff_n, steps=args.polish_steps, metric="poincare", half_x=True, device=str(dev))
    warmup_kmeans_graphs([(k_c, args.D)], sub_n=eff_n, metric="spherical", half_x=True, device=str(dev))
    warmup_polish_graphs([(k_c, args.D)], sub_n=eff_n, steps=args.polish_steps, metric="spherical", half_x=True, device=str(dev))

    tree_modes = []

    # 1. Stale step-25 tree & centroids
    st_stale = (
        W_trained, init_tree["heavy_idx"].to(dev), init_tree["leaf_tokens"].to(dev),
        init_tree["leaf_valid"].to(dev), init_tree["leaf_counts"].to(dev),
        init_tree["leaf_centroids"].to(dev), init_tree["lb_flat"].to(dev), init_tree["log_n"].to(dev),
        M, 1, S_bucket, 1, r_quad,
    )
    tree_modes.append(("stale_step25", 0.0, st_stale))

    # 2. Reproj (keep step-25 buckets, recompute centroids + top-4 scatter basis on trained W)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lcnt_r, lc_r, lbf_r, ln_r = compute_leaf_stats(
        W_trained, init_tree["leaf_tokens"].to(dev), init_tree["leaf_valid"].to(dev), r_quad
    )
    torch.cuda.synchronize()
    ms_reproj = (time.perf_counter() - t0) * 1000.0
    st_reproj = (
        W_trained, init_tree["heavy_idx"].to(dev), init_tree["leaf_tokens"].to(dev),
        init_tree["leaf_valid"].to(dev), lcnt_r, lc_r, lbf_r, ln_r, M, 1, S_bucket, 1, r_quad,
    )
    tree_modes.append(("reproj_cent", ms_reproj, st_reproj))

    # 3 & 4. Full v11 rebuild (poincare vs spherical)
    for metric_name, label in [("poincare", "v11_poinc"), ("spherical", "v11_sph")]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        freq_order = torch.argsort(token_freq, descending=True)
        heavy_n, tail_v = freq_order[:K_heavy], freq_order[K_heavy:]
        lt_rel, lv_n = build_v11_tree_buckets(
            W_trained[tail_v], depth, k_coarse=args.k_coarse, slack=args.slack,
            sub_n=args.sub_n, metric=metric_name, polish_steps=args.polish_steps,
        )
        lt_n = tail_v[lt_rel]
        lcnt_n, lc_n, lbf_n, ln_n = compute_leaf_stats(W_trained, lt_n, lv_n, r_quad)
        torch.cuda.synchronize()
        ms_v11 = (time.perf_counter() - t0) * 1000.0
        st_v11 = (W_trained, heavy_n, lt_n, lv_n, lcnt_n, lc_n, lbf_n, ln_n, M, 1, lt_n.shape[1], 1, r_quad)
        tree_modes.append((label, ms_v11, st_v11))

    print(f"\n=== TREE REFRESH: STALE vs REPROJ vs V11 (on trained ckpt, chunk={args.chunk}) ===")
    for head_var in ["newbkw_strat", "newbkw_quad"]:
        print(f"--- Using head={head_var} ---")
        hdr = (
            f"{'Tree':<13} | {'ref(ms)':>7} | {'loss_err':>8} | {'cos(gh)':>7} {'relL2(gh)':>9} | "
            f"{'cos(gW)':>7} {'relL2(gW)':>9} | {'tailMed%':>8} {'missTop1%':>9} {'catch%':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        for tname, ref_ms, st in tree_modes:
            r = eval_state_on_real_batch(head_var, st, h_real, t_real, gh_ref, gw_ref, l_ref_val, args.chunk, args)
            print(
                f"{tname:<13} | {ref_ms:7.2f} | {r['loss_err']:+8.4f} | {r['cos_h']:7.5f} {r['rel_h']:9.5f} | "
                f"{r['cos_w']:7.5f} {r['rel_w']:9.5f} | {r['tail_med']:7.2f}% {r['miss_top1']:8.2f}% {r['catch_pct']:6.2f}%"
            )


# ---------------------------------------------------------------------------
# 5. Head-Only Speed/VRAM Module & Benchmark Runner
# ---------------------------------------------------------------------------
class HeadOnlyModule(nn.Module):
    def __init__(self, name: str, base_state, default_k_bank: int, default_tail_frac: float, chunk_sz: int):
        super().__init__()
        kind, route_mode, st, (u_pos, sj, sk) = resolve_state_for_variant(
            name, base_state, default_k_bank, default_tail_frac
        )
        self.kind = kind
        self.route_mode = route_mode
        self.chunk_sz = chunk_sz
        W, h_idx, lt, lv, lcnt, lc, lbf, ln, M, P, S_bucket, K_tail, r_quad = st
        self.w = nn.Parameter(W.clone())
        self.register_buffer("heavy_idx", h_idx.clone())
        self.register_buffer("leaf_tokens", lt.clone())
        self.register_buffer("leaf_valid", lv.clone())
        self.register_buffer("leaf_counts", lcnt.clone())
        self.register_buffer("leaf_centroids", lc.clone())
        self.register_buffer("lb_flat", lbf.clone())
        self.register_buffer("log_n", ln.clone())
        self.register_buffer("slot_u_pos", u_pos)
        self.register_buffer("slot_j", sj)
        self.register_buffer("slot_k", sk)
        self.M, self.P, self.S_bucket, self.K_tail, self.r_quad = M, P, S_bucket, K_tail, r_quad

    @torch._dynamo.disable(recursive=False)
    def _run_zipf(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return ZipfRoutedLossFn.apply(
            h_flat, targets, self.w,
            self.heavy_idx, self.leaf_tokens, self.leaf_valid, self.leaf_counts,
            self.leaf_centroids, self.lb_flat, self.log_n,
            self.slot_u_pos, self.slot_j, self.slot_k,
            self.M, self.P, self.S_bucket, self.K_tail, self.r_quad,
            self.chunk_sz, self.route_mode,
        )

    def forward(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.kind == "zipf":
            return self._run_zipf(h_flat, targets)
        elif self.kind == "oldbkw":
            return loss_zipf_oldbkw(
                h_flat, targets, self.w, self.heavy_idx, self.leaf_tokens, self.leaf_valid,
                self.M, self.P, self.S_bucket, self.K_tail, self.chunk_sz,
            )
        elif self.kind == "cce":
            return cut_cross_entropy.linear_cross_entropy(
                h_flat.unsqueeze(0).to(torch.bfloat16),
                self.w.to(torch.bfloat16),
                targets.unsqueeze(0),
                impl="torch_compile",
            )
        else:
            return F.cross_entropy((h_flat @ self.w.T).float(), targets)


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch._dynamo.reset()


def bench_one(name: str, build_fn, step_inputs_fn, args, dev: torch.device, compile_outer: bool, compile_chunks: bool):
    cleanup_cuda()
    configure_zipf_kernels(compile_chunks)
    utils.seed_all(args.seed)
    model = build_fn().to(dev)
    run_model = torch.compile(model) if compile_outer else model

    t0 = time.perf_counter()
    for s in range(3):
        model.zero_grad(set_to_none=True)
        inp = step_inputs_fn(s)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            loss = run_model(*inp)
        loss.backward()
    torch.cuda.synchronize()
    t_comp = (time.perf_counter() - t0) if (compile_outer or compile_chunks) else 0.0

    model.zero_grad(set_to_none=True)
    inp = step_inputs_fn(0)
    gc.collect()
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
        loss = run_model(*inp)
    torch.cuda.synchronize()
    alloc_after_fwd = torch.cuda.memory_allocated(dev)
    fwd_peak = torch.cuda.max_memory_allocated(dev)

    torch.cuda.reset_peak_memory_stats(dev)
    loss.backward()
    torch.cuda.synchronize()
    alloc_after_bkw = torch.cuda.memory_allocated(dev)
    bkw_peak = torch.cuda.max_memory_allocated(dev)
    max_res = torch.cuda.max_memory_reserved(dev)

    del loss, inp
    model.zero_grad(set_to_none=True)

    fwd_total_ms = bkw_total_ms = 0.0
    ev0, ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for s in range(args.warmup):
        model.zero_grad(set_to_none=True)
        inp = step_inputs_fn(s)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            loss = run_model(*inp)
        loss.backward()
    torch.cuda.synchronize()

    for s in range(args.iters):
        model.zero_grad(set_to_none=True)
        inp = step_inputs_fn(s)
        torch.cuda.synchronize()
        ev0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            loss = run_model(*inp)
        ev1.record()
        loss.backward()
        ev2.record()
        torch.cuda.synchronize()
        fwd_total_ms += ev0.elapsed_time(ev1)
        bkw_total_ms += ev1.elapsed_time(ev2)

    res = {
        "name": name, "compile_s": t_comp,
        "fwd_ms": fwd_total_ms / args.iters, "bkw_ms": bkw_total_ms / args.iters,
        "tot_ms": (fwd_total_ms + bkw_total_ms) / args.iters,
        "base_MB": alloc_before / MIB,
        "saved_MB": (alloc_after_fwd - alloc_before) / MIB,
        "fwd_peak_delta_MB": (fwd_peak - alloc_before) / MIB,
        "bkw_peak_delta_MB": (bkw_peak - alloc_before) / MIB,
        "grad_end_delta_MB": (alloc_after_bkw - alloc_before) / MIB,
        "abs_peak_MB": max(fwd_peak, bkw_peak) / MIB,
        "max_res_MB": max_res / MIB,
    }
    del model, run_model
    cleanup_cuda()
    return res


def print_speed_table(title: str, rows: list[dict]):
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Variant':<15} | {'comp(s)':>7} | {'fwd(ms)':>7} {'bkw(ms)':>7} {'tot(ms)':>7} | "
        f"{'base':>7} {'saved':>7} {'fwdPk+':>7} {'bkwPk+':>7} {'gradEnd+':>8} {'absPeak':>8} {'maxRes':>8} (MiB)"
    )
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:<15} | {r['compile_s']:7.2f} | {r['fwd_ms']:7.2f} {r['bkw_ms']:7.2f} {r['tot_ms']:7.2f} | "
            f"{r['base_MB']:7.1f} {r['saved_MB']:7.1f} {r['fwd_peak_delta_MB']:7.1f} {r['bkw_peak_delta_MB']:7.1f} "
            f"{r['grad_end_delta_MB']:8.1f} {r['abs_peak_MB']:8.1f} {r['max_res_MB']:8.1f}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="openwebtext")
    p.add_argument("--always-byte", action="store_true")
    p.add_argument("--ckpt", type=str, default="out/zipf_poinc_ckpt.pt")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--train-steps", type=int, default=1500)
    p.add_argument("--train-layers", type=int, default=4)
    p.add_argument("--train-hidden", type=int, default=1024)
    p.add_argument("--B", type=int, default=64)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--D", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--tree-depth", type=int, default=8)
    p.add_argument("--k-coarse", type=int, default=32)
    p.add_argument("--sub-n", type=int, default=16384)
    p.add_argument("--polish-steps", type=int, default=3)
    p.add_argument("--k-bank", type=int, default=4096)
    p.add_argument("--k-heavy", type=int, default=1024)
    p.add_argument("--tail-frac", type=float, default=1.0 / 3.0)
    p.add_argument("--slack", type=float, default=1.10)
    p.add_argument("--r-quad", type=int, default=4)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--include-cce", action="store_true")
    p.add_argument("--skip-old", action="store_true")
    p.add_argument("--skip-speed", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=30)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    _, V = utils.get_meta(args.dataset, always_byte=args.always_byte)
    get_batch = utils.get_get_batch(args.T, args.B, args.dataset, str(dev))

    utils.seed_all(args.seed)
    val_batches = [get_batch("val", args.T) for _ in range(16)]
    ckpt = train_or_load_checkpoint(V, args, val_batches, dev)

    # Rebuild trained 4L GPT just to extract real hidden states h_real on held-out val batch
    m_eval = PoincTrainGPT(
        ckpt["V"], ckpt["T"], ckpt["D"], ckpt["train_layers"],
        ckpt["n_head"], ckpt["train_hidden"], args,
    ).to(dev)
    m_eval.load_state_dict(ckpt["model_state"])
    vx, vy = val_batches[0]
    with torch.no_grad():
        h_real = m_eval.get_hidden(vx).detach()
    t_real = vy.reshape(-1)
    W_trained = m_eval.wte.weight.detach().clone()

    lcnt, lc, lbf, ln = compute_leaf_stats(W_trained, m_eval.leaf_tokens, m_eval.leaf_valid, args.r_quad)
    base_state = (
        W_trained, m_eval.heavy_idx.detach().clone(), m_eval.leaf_tokens.detach().clone(),
        m_eval.leaf_valid.detach().clone(), lcnt, lc, lbf, ln,
        m_eval.M, m_eval.P, m_eval.S_bucket, m_eval.K_tail, args.r_quad,
    )
    del m_eval
    cleanup_cuda()

    print(
        f"\nGPU: {torch.cuda.get_device_name(dev)} | ckpt_steps={ckpt['steps']} val_ce={ckpt['val_ce']:.4f} | "
        f"B={args.B} T={args.T} (N={h_real.shape[0]}) D={args.D} | "
        f"M={base_state[8]} P={base_state[9]} S={base_state[10]} K_tail={base_state[11]} r_quad={args.r_quad} chunk={args.chunk}"
    )

    # Exact dot-product reference gradients on the real trained checkpoint
    h_ref = h_real.clone().requires_grad_(True)
    W_ref = W_trained.clone().requires_grad_(True)
    l_ref = F.cross_entropy((h_ref @ W_ref.T).float(), t_real)
    l_ref.backward()
    gh_ref, gw_ref, l_ref_val = h_ref.grad.detach(), W_ref.grad.detach(), l_ref.item()
    del h_ref, W_ref, l_ref

    variants = [
        "newbkw", "newbkw_is", "newbkw_strat", "newbkw_tiered",
        "newbkw_quad", "newbkw_quad_is", "newbkw_p13", "newbkw_8k",
    ]
    if args.include_cce:
        variants.append("cce")

    configure_zipf_kernels(False)
    print(f"\n=== REAL-CHECKPOINT GRADIENT PARITY & COMPETITOR DIAGNOSTICS (chunk={args.chunk}) ===")
    hdr = (
        f"{'Variant':<15} | {'P':>3} {'K_tail':>6} | {'loss_err':>8} | "
        f"{'cos(gh)':>7} {'relL2(gh)':>9} | {'cos(gW)':>7} {'relL2(gW)':>9} | "
        f"{'tailMed%':>8} {'tailAvg%':>8} {'missTop1%':>9} {'catch%':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for vname in variants:
        r = eval_state_on_real_batch(vname, base_state, h_real, t_real, gh_ref, gw_ref, l_ref_val, args.chunk, args)
        print(
            f"{r['name']:<15} | {r['P']:>3} {r['K_tail']:>6} | {r['loss_err']:+8.4f} | "
            f"{r['cos_h']:7.5f} {r['rel_h']:9.5f} | {r['cos_w']:7.5f} {r['rel_w']:9.5f} | "
            f"{r['tail_med']:7.2f}% {r['tail_mean']:7.2f}% {r['miss_top1']:8.2f}% {r['catch_pct']:6.2f}%"
        )

    # Test v11 (poincare vs spherical) vs stale vs reproj on the trained checkpoint
    run_v11_vs_reproj_bench(ckpt, h_real, t_real, gh_ref, gw_ref, l_ref_val, base_state, args, dev)

    # Head-only speed & VRAM benchmark
    if not args.skip_speed:
        speed_variants = list(variants)
        if not args.skip_old:
            speed_variants.append("oldbkw")
        speed_variants.append("dotproduct")

        use_compile = not args.no_compile
        N = h_real.shape[0]
        in_dtype = torch.bfloat16 if args.bf16 else torch.float32
        head_rows = []
        for mode in speed_variants:
            def build_head(m=mode):
                return HeadOnlyModule(m, base_state, args.k_bank, args.tail_frac, args.chunk)

            def make_head_inp(step: int):
                _, by = val_batches[step % len(val_batches)]
                h = h_real.to(in_dtype).detach().clone().requires_grad_(True)
                return (h, by.reshape(-1))

            is_custom = VARIANT_SPECS[mode][0] == "zipf"
            comp_outer = use_compile and (not is_custom)
            comp_chunks = use_compile and is_custom
            head_rows.append(bench_one(mode, build_head, make_head_inp, args, dev, comp_outer, comp_chunks))

        print_speed_table(f"HEAD-ONLY SPEED & VRAM (N={N}, chunk={args.chunk})", head_rows)


if __name__ == "__main__":
    main()