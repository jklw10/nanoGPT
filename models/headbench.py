"""
models/headbench.py
Standalone 1v1v1 benchmark using kkadam3 external libraries:
  - parts.utils (real dataset batches + vocab_size)
  - models.non_ml.triton_clusters (real Poincaré k-means tree + CUDA graph warmup)
  - cut_cross_entropy (optional 4th baseline via --include-cce)

Contenders:
  1. newbkw     : ZipfRoutedLossFn (batched routing + compiled chunk fwd/bkw + single grad_w)
  2. oldbkw     : Standard PyTorch autograd loop compiled with torch.compile
  3. dotproduct : Full exact dot-product cross-entropy (h @ W.T), compiled with torch.compile
"""

import argparse
import gc
import math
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
import parts.utils as utils

torch._inductor.config.disable_cpp_codegen = True
torch._inductor.config.triton.cudagraphs = False
torch._dynamo.config.force_parameter_static_shapes = False
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.accumulated_cache_size_limit = 1024

MIB = 1024.0 * 1024.0


# ---------------------------------------------------------------------------
# 1. Real Poincaré Tree Builder (identical to kkadam3.py)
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
        metric="poincare",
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
def build_shared_zipf_state(
    V: int,
    D: int,
    args,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    dev: torch.device,
):
    K_heavy = min(args.k_heavy, max(0, V - args.k_bank))
    V_tail = max(1, V - K_heavy)
    depth = args.tree_depth if V_tail > 2048 else 4
    M = 1 << depth
    k_c = min(args.k_coarse, max(2, M // 2))
    eff_n = min(args.sub_n, V_tail)

    if dev.type == "cuda":
        warmup_kmeans_graphs([(k_c, D)], sub_n=eff_n, metric="poincare", half_x=True, device=str(dev))
        warmup_polish_graphs([(k_c, D)], sub_n=eff_n, steps=args.polish_steps, metric="poincare", half_x=True, device=str(dev))

    token_freq = torch.zeros(V, dtype=torch.float32, device=dev)
    for _, by in batches:
        counts = torch.bincount(by.reshape(-1), minlength=V).float()
        token_freq.mul_(0.98).add_(counts)

    utils.seed_all(args.seed)
    W_init = torch.randn((V, D), device=dev, dtype=torch.float32) * 0.02

    freq_order = torch.argsort(token_freq, descending=True)
    heavy_idx = freq_order[:K_heavy]
    tail_vocab = freq_order[K_heavy:]

    lt_rel, lv = build_v11_tree_buckets(
        W_init[tail_vocab],
        depth=depth,
        k_coarse=args.k_coarse,
        slack=args.slack,
        sub_n=args.sub_n,
        polish_steps=args.polish_steps,
    )
    leaf_tokens = tail_vocab[lt_rel]
    leaf_valid = lv
    S_bucket = leaf_tokens.shape[1]

    K_rem = max(1, args.k_bank - K_heavy)
    max_p = max(1, (K_rem - 1) // S_bucket)
    P = min(M - 1, max(1, min((2 * K_rem) // (3 * S_bucket), max_p)))
    K_tail = max(1, args.k_bank - K_heavy - P * S_bucket)

    leaf_embs = W_init[leaf_tokens] * leaf_valid.unsqueeze(-1).to(W_init.dtype)
    leaf_counts = leaf_valid.sum(dim=1, keepdim=True).clamp(min=1).to(W_init.dtype)
    leaf_centroids = (leaf_embs.sum(dim=1) / leaf_counts).float()

    return W_init, heavy_idx, leaf_tokens, leaf_valid, leaf_centroids, M, P, S_bucket, K_tail


# ---------------------------------------------------------------------------
# 2. Vectorized Routing + Compiled Chunk Helpers for ZipfRoutedLossFn
# ---------------------------------------------------------------------------
def _route_batch_impl(
    h_chunks: torch.Tensor,      # (C, B_c, D) float32
    lc_f: torch.Tensor,          # (M, D) float32
    heavy_idx: torch.Tensor,     # (K_heavy,) long
    leaf_tokens: torch.Tensor,   # (M, S_bucket) long
    leaf_valid: torch.Tensor,    # (M, S_bucket) bool
    M: int,
    P: int,
    S_bucket: int,
    K_tail: int,
):
    C = h_chunks.shape[0]
    coarse_scores = torch.matmul(h_chunks, lc_f.T)                   # (C, B_c, M)
    cluster_scores = F.softmax(coarse_scores, dim=-1).amax(dim=1)    # (C, M)
    sorted_clusters = torch.argsort(cluster_scores, dim=-1, descending=True)
    routed_c = sorted_clusters[:, :P]
    unrouted_c = sorted_clusters[:, P:]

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
    return bank_indices, bank_valids


def _fwd_chunk_impl(
    h_c: torch.Tensor,          # (B_c, D) float32
    t_c: torch.Tensor,          # (B_c,) long
    centroids: torch.Tensor,    # (V, D)
    bank_idx: torch.Tensor,     # (K_bank,) long
    bank_valid: torch.Tensor,   # (K_bank,) bool
    tail_scale: float,
    exact_cut: int,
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
    tail_exp = tail_scale * (
        torch.exp(masked_logits[:, exact_cut:] - overall_max) * active_mask[:, exact_cut:]
    ).sum(dim=1, keepdim=True)

    lse = overall_max + torch.log(pos_exp + exact_exp + tail_exp)
    loss_sum = (-pos_score + lse).sum()
    return loss_sum, lse.squeeze(1)


def _bwd_chunk_impl(
    h_c: torch.Tensor,          # (B_c, D) float32
    t_c: torch.Tensor,          # (B_c,) long
    centroids: torch.Tensor,    # (V, D)
    bank_idx: torch.Tensor,     # (K_bank,) long
    bank_valid: torch.Tensor,   # (K_bank,) bool
    lse_c: torch.Tensor,        # (B_c,) float32
    scale_loss: torch.Tensor,   # scalar float32
    tail_scale: float,
    exact_cut: int,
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

    col_idx = torch.arange(bank_idx.shape[0], device=bank_idx.device)
    col_scale = torch.where(col_idx >= exact_cut, scale_loss * tail_scale, scale_loss).unsqueeze(0)
    d_bank_logits = p_bank * col_scale

    d_h_c = d_pos_score * pos_c + d_bank_logits @ sub_c
    d_pos_c = d_pos_score * h_c
    d_sub_c = d_bank_logits.T @ h_c
    return d_h_c, d_pos_c, d_sub_c


_ROUTE_BATCH_FN = _route_batch_impl
_FWD_CHUNK_FN = _fwd_chunk_impl
_BWD_CHUNK_FN = _bwd_chunk_impl


def configure_zipf_kernels(enable_compile: bool):
    global _ROUTE_BATCH_FN, _FWD_CHUNK_FN, _BWD_CHUNK_FN
    if enable_compile:
        _ROUTE_BATCH_FN = torch.compile(_route_batch_impl)
        _FWD_CHUNK_FN = torch.compile(_fwd_chunk_impl)
        _BWD_CHUNK_FN = torch.compile(_bwd_chunk_impl)
    else:
        _ROUTE_BATCH_FN = _route_batch_impl
        _FWD_CHUNK_FN = _fwd_chunk_impl
        _BWD_CHUNK_FN = _bwd_chunk_impl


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
        leaf_centroids: torch.Tensor,
        M: int,
        P: int,
        S_bucket: int,
        K_tail: int,
        chunk_sz: int,
        fixed_bank_indices: torch.Tensor | None = None,
        fixed_bank_valids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N = h_flat.shape[0]
        K_heavy = heavy_idx.shape[0]
        exact_cut = K_heavy + P * S_bucket
        tail_scale_val = float((M - P) * S_bucket) / float(K_tail)

        with torch.no_grad():
            if fixed_bank_indices is not None:
                bank_indices = fixed_bank_indices
                bank_valids = fixed_bank_valids
            elif N % chunk_sz == 0:
                num_chunks = N // chunk_sz
                bank_indices, bank_valids = _ROUTE_BATCH_FN(
                    h_flat.view(num_chunks, chunk_sz, -1).float(),
                    leaf_centroids.float(),
                    heavy_idx,
                    leaf_tokens,
                    leaf_valid,
                    M, P, S_bucket, K_tail,
                )
            else:
                n_full = N // chunk_sz
                b_list, v_list = [], []
                if n_full > 0:
                    bi, bv = _ROUTE_BATCH_FN(
                        h_flat[: n_full * chunk_sz].view(n_full, chunk_sz, -1).float(),
                        leaf_centroids.float(),
                        heavy_idx, leaf_tokens, leaf_valid, M, P, S_bucket, K_tail,
                    )
                    b_list.append(bi)
                    v_list.append(bv)
                bi_rem, bv_rem = _route_batch_impl(
                    h_flat[n_full * chunk_sz :].unsqueeze(0).float(),
                    leaf_centroids.float(),
                    heavy_idx, leaf_tokens, leaf_valid, M, P, S_bucket, K_tail,
                )
                b_list.append(bi_rem)
                v_list.append(bv_rem)
                bank_indices = torch.cat(b_list, dim=0)
                bank_valids = torch.cat(v_list, dim=0)

            lse_all = torch.empty((N,), dtype=torch.float32, device=h_flat.device)
            tot_loss = h_flat.new_zeros((), dtype=torch.float32)

            for c_idx, i in enumerate(range(0, N, chunk_sz)):
                h_c = h_flat[i : i + chunk_sz].float()
                t_c = targets[i : i + chunk_sz]
                loss_sum, lse_c = _FWD_CHUNK_FN(
                    h_c, t_c, centroids, bank_indices[c_idx], bank_valids[c_idx], tail_scale_val, exact_cut
                )
                tot_loss = tot_loss + loss_sum
                lse_all[i : i + chunk_sz].copy_(lse_c)

        ctx.save_for_backward(h_flat, targets, centroids, bank_indices, bank_valids, lse_all)
        ctx.chunk_sz = chunk_sz
        ctx.exact_cut = exact_cut
        ctx.tail_scale_val = tail_scale_val
        return tot_loss / float(N)

    @staticmethod
    @torch._dynamo.disable(recursive=False)
    def backward(ctx, grad_out: torch.Tensor):
        h_flat, targets, centroids, bank_indices, bank_valids, lse_all = ctx.saved_tensors
        chunk_sz = ctx.chunk_sz
        exact_cut = ctx.exact_cut
        tail_scale_val = ctx.tail_scale_val
        N = h_flat.shape[0]

        scale_loss = grad_out.float() / float(N)
        grad_h = torch.empty_like(h_flat) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(centroids) if ctx.needs_input_grad[2] else None

        for c_idx, i in enumerate(range(0, N, chunk_sz)):
            h_c = h_flat[i : i + chunk_sz].float()
            t_c = targets[i : i + chunk_sz]
            lse_c = lse_all[i : i + chunk_sz]
            b_idx = bank_indices[c_idx]
            b_val = bank_valids[c_idx]

            d_h_c, d_pos_c, d_sub_c = _BWD_CHUNK_FN(
                h_c, t_c, centroids, b_idx, b_val, lse_c, scale_loss, tail_scale_val, exact_cut
            )
            if grad_h is not None:
                grad_h[i : i + chunk_sz] = d_h_c.to(grad_h.dtype)
            if grad_w is not None:
                grad_w.index_add_(0, t_c, d_pos_c.to(grad_w.dtype))
                grad_w.index_add_(0, b_idx, d_sub_c.to(grad_w.dtype))

        return grad_h, None, grad_w, None, None, None, None, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# 3. Standard Autograd Zipf Head (oldbkw)
# ---------------------------------------------------------------------------
def loss_zipf_oldbkw(
    h_flat: torch.Tensor,
    targets: torch.Tensor,
    centroids: torch.Tensor,
    heavy_idx: torch.Tensor,
    leaf_tokens: torch.Tensor,
    leaf_valid: torch.Tensor,
    M: int,
    P: int,
    S_bucket: int,
    K_tail: int,
    chunk_sz: int,
    cached_lc: torch.Tensor | None = None,
    fixed_bank_indices: torch.Tensor | None = None,
    fixed_bank_valids: torch.Tensor | None = None,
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
    tail_scale = float((M - P) * S_bucket) / float(K_tail)

    for c_idx, i in enumerate(range(0, N, chunk_sz)):
        h_c = h_flat[i : i + chunk_sz]
        t_c = targets[i : i + chunk_sz]
        with torch.no_grad():
            if fixed_bank_indices is not None:
                bank_idx = fixed_bank_indices[c_idx]
                bank_valid = fixed_bank_valids[c_idx].unsqueeze(0)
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

        sub_c, pos_c = centroids[bank_idx], centroids[t_c]
        bank_logits = (h_c @ sub_c.T).float()
        pos_score = (h_c * pos_c).sum(dim=-1).float()
        is_target = bank_idx.unsqueeze(0) == t_c.unsqueeze(1)
        masked_logits = bank_logits.masked_fill(is_target | (~bank_valid), -1e9)

        overall_max = torch.maximum(pos_score.unsqueeze(1), masked_logits.max(dim=1, keepdim=True).values)
        pos_exp = torch.exp(pos_score.unsqueeze(1) - overall_max)
        exact_exp = torch.exp(masked_logits[:, :exact_cut] - overall_max).sum(dim=1, keepdim=True)
        tail_exp = tail_scale * torch.exp(masked_logits[:, exact_cut:] - overall_max).sum(dim=1, keepdim=True)
        tot = tot + (-pos_score.unsqueeze(1) + overall_max + torch.log(pos_exp + exact_exp + tail_exp)).sum()
    return tot / N


# ---------------------------------------------------------------------------
# 4. Head-Only Module & 1-Layer GPT Model (hidden_dim=256)
# ---------------------------------------------------------------------------
class HeadOnlyModule(nn.Module):
    def __init__(self, mode: str, zipf_state, chunk_sz: int):
        super().__init__()
        self.mode = mode
        self.chunk_sz = chunk_sz
        W_init, h_idx, lt, lv, lc, M, P, S_bucket, K_tail = zipf_state
        self.w = nn.Parameter(W_init.clone())
        self.register_buffer("heavy_idx", h_idx.clone())
        self.register_buffer("leaf_tokens", lt.clone())
        self.register_buffer("leaf_valid", lv.clone())
        self.register_buffer("leaf_centroids", lc.clone())
        self.M, self.P, self.S_bucket, self.K_tail = M, P, S_bucket, K_tail

    @torch._dynamo.disable(recursive=False)
    def _run_newbkw(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return ZipfRoutedLossFn.apply(
            h_flat, targets, self.w,
            self.heavy_idx, self.leaf_tokens, self.leaf_valid, self.leaf_centroids,
            self.M, self.P, self.S_bucket, self.K_tail, self.chunk_sz,
        )

    def forward(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.mode == "newbkw":
            return self._run_newbkw(h_flat, targets)
        elif self.mode == "oldbkw":
            return loss_zipf_oldbkw(
                h_flat, targets, self.w,
                self.heavy_idx, self.leaf_tokens, self.leaf_valid,
                self.M, self.P, self.S_bucket, self.K_tail, self.chunk_sz,
            )
        elif self.mode == "cce":
            return cut_cross_entropy.linear_cross_entropy(
                h_flat.unsqueeze(0).to(torch.bfloat16),
                self.w.to(torch.bfloat16),
                targets.unsqueeze(0),
                impl="torch_compile",
            )
        else:
            logits = h_flat @ self.w.T
            return F.cross_entropy(logits.float(), targets)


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


class GPTBench(nn.Module):
    def __init__(self, mode: str, zipf_state, T: int, n_layer: int, n_head: int, hidden_dim: int, chunk_sz: int):
        super().__init__()
        W_init, h_idx, lt, lv, lc, M, P, S_bucket, K_tail = zipf_state
        V, D = W_init.shape
        self.mode = mode
        self.D = D
        self.chunk_sz = chunk_sz

        self.wte = nn.Embedding(V, D)
        self.wpe = nn.Embedding(T, D)
        self.blocks = nn.ModuleList([Block(D, n_head, hidden_dim) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(D)
        self.lm_head = nn.Linear(D, V, bias=False)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        with torch.no_grad():
            self.wte.weight.copy_(W_init)
        self.lm_head.weight = self.wte.weight

        self.register_buffer("heavy_idx", h_idx.clone())
        self.register_buffer("leaf_tokens", lt.clone())
        self.register_buffer("leaf_valid", lv.clone())
        self.register_buffer("leaf_centroids", lc.clone())
        self.M, self.P, self.S_bucket, self.K_tail = M, P, S_bucket, K_tail

    @torch._dynamo.disable(recursive=False)
    def _run_newbkw(self, h_flat: torch.Tensor, t_flat: torch.Tensor) -> torch.Tensor:
        return ZipfRoutedLossFn.apply(
            h_flat, t_flat, self.wte.weight,
            self.heavy_idx, self.leaf_tokens, self.leaf_valid, self.leaf_centroids,
            self.M, self.P, self.S_bucket, self.K_tail, self.chunk_sz,
        )

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        h = self.ln_f(x)
        h_flat = h.view(-1, self.D)
        t_flat = targets.view(-1)

        if self.mode == "newbkw":
            return self._run_newbkw(h_flat, t_flat)
        elif self.mode == "oldbkw":
            return loss_zipf_oldbkw(
                h_flat, t_flat, self.wte.weight,
                self.heavy_idx, self.leaf_tokens, self.leaf_valid,
                self.M, self.P, self.S_bucket, self.K_tail, self.chunk_sz,
            )
        elif self.mode == "cce":
            return cut_cross_entropy.linear_cross_entropy(
                h.to(torch.bfloat16),
                self.lm_head.weight.to(torch.bfloat16),
                targets,
                impl="torch_compile",
            )
        else:
            logits = self.lm_head(h)
            return F.cross_entropy(logits.view(-1, logits.shape[-1]).float(), t_flat)


# ---------------------------------------------------------------------------
# 5. Gradient Parity Check
# ---------------------------------------------------------------------------
def verify_gradient_parity(zipf_state, real_targets: torch.Tensor, args, dev: torch.device):
    W_init, h_idx, lt, lv, lc, M, P, S_bucket, K_tail = zipf_state
    N = min(512, real_targets.shape[0])
    chunk_sz = min(args.chunk, N)
    if N % chunk_sz != 0:
        N = (N // chunk_sz) * chunk_sz
    t = real_targets[:N]

    h1 = torch.randn(N, args.D, device=dev, dtype=torch.float32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    W1 = W_init.detach().clone().requires_grad_(True)
    W2 = W_init.detach().clone().requires_grad_(True)

    with torch.no_grad():
        bi, bv = _route_batch_impl(
            h1.detach().view(N // chunk_sz, chunk_sz, args.D),
            lc, h_idx, lt, lv, M, P, S_bucket, K_tail,
        )

    l_old = loss_zipf_oldbkw(
        h1, t, W1, h_idx, lt, lv, M, P, S_bucket, K_tail, chunk_sz,
        cached_lc=lc, fixed_bank_indices=bi, fixed_bank_valids=bv,
    )
    l_old.backward()

    l_new = ZipfRoutedLossFn.apply(
        h2, t, W2, h_idx, lt, lv, lc, M, P, S_bucket, K_tail, chunk_sz, bi, bv,
    )
    l_new.backward()

    loss_diff = (l_old - l_new).abs().item()
    gh_diff = (h1.grad - h2.grad).abs().max().item()
    gw_diff = (W1.grad - W2.grad).abs().max().item()
    print(f"[PARITY CHECK] |d_loss|={loss_diff:.2e} | max|d_grad_h|={gh_diff:.2e} | max|d_grad_W|={gw_diff:.2e}")


# ---------------------------------------------------------------------------
# 6. Benchmark Runner
# ---------------------------------------------------------------------------
def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch._dynamo.reset()


def bench_one(
    name: str,
    build_fn,
    step_inputs_fn,
    args,
    dev: torch.device,
    compile_outer: bool,
    compile_zipf_chunks: bool,
):
    cleanup_cuda()
    configure_zipf_kernels(compile_zipf_chunks)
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
    t_comp = (time.perf_counter() - t0) if (compile_outer or compile_zipf_chunks) else 0.0

    # --- Pass A: Clean VRAM Profiling Step ---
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

    # --- Pass B: Timing Steps (CUDA Events) ---
    fwd_total_ms = 0.0
    bkw_total_ms = 0.0
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)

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

    fwd_ms = fwd_total_ms / args.iters
    bkw_ms = bkw_total_ms / args.iters

    res = {
        "name": name,
        "compile_s": t_comp,
        "fwd_ms": fwd_ms,
        "bkw_ms": bkw_ms,
        "tot_ms": fwd_ms + bkw_ms,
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


def print_table(title: str, rows: list[dict]):
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Variant':<12} | {'comp(s)':>7} | {'fwd(ms)':>7} {'bkw(ms)':>7} {'tot(ms)':>7} | "
        f"{'base':>7} {'saved':>7} {'fwdPk+':>7} {'bkwPk+':>7} {'gradEnd+':>8} {'absPeak':>8} {'maxRes':>8} (MiB)"
    )
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:<12} | {r['compile_s']:7.2f} | {r['fwd_ms']:7.2f} {r['bkw_ms']:7.2f} {r['tot_ms']:7.2f} | "
            f"{r['base_MB']:7.1f} {r['saved_MB']:7.1f} {r['fwd_peak_delta_MB']:7.1f} {r['bkw_peak_delta_MB']:7.1f} "
            f"{r['grad_end_delta_MB']:8.1f} {r['abs_peak_MB']:8.1f} {r['max_res_MB']:8.1f}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="openwebtext")
    p.add_argument("--always-byte", action="store_true")
    p.add_argument("--B", type=int, default=64)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--D", type=int, default=256)
    p.add_argument("--n-layer", type=int, default=1)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--tree-depth", type=int, default=8)
    p.add_argument("--k-coarse", type=int, default=32)
    p.add_argument("--sub-n", type=int, default=16384)
    p.add_argument("--polish-steps", type=int, default=3)
    p.add_argument("--k-bank", type=int, default=4096)
    p.add_argument("--k-heavy", type=int, default=1024)
    p.add_argument("--slack", type=float, default=1.10)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--include-cce", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--mode", choices=["head", "full", "both"], default="both")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    _, V = utils.get_meta(args.dataset, always_byte=args.always_byte)
    get_batch = utils.get_get_batch(args.T, args.B, args.dataset, str(dev))

    utils.seed_all(args.seed + 1)
    n_prefetch = 16
    real_batches = [get_batch("train", args.T) for _ in range(n_prefetch)]

    zipf_state = build_shared_zipf_state(V, args.D, args, real_batches, dev)
    _, _, _, _, _, M, P, S_bucket, K_tail = zipf_state

    print(
        f"GPU: {torch.cuda.get_device_name(dev)} | dataset={args.dataset} V={V} | "
        f"B={args.B} T={args.T} (N={args.B * args.T}) D={args.D} | "
        f"L={args.n_layer} H={args.n_head} MLP={args.hidden_dim} | "
        f"depth={args.tree_depth} (M={M}, P={P}, S={S_bucket}, K_tail={K_tail}) chunk={args.chunk} | "
        f"bf16={args.bf16} compile={not args.no_compile}"
    )

    configure_zipf_kernels(not args.no_compile)
    verify_gradient_parity(zipf_state, real_batches[0][1].reshape(-1), args, dev)

    variants = ["newbkw", "oldbkw", "dotproduct"]
    if args.include_cce:
        variants.append("cce")
    use_compile = not args.no_compile

    # --- 1. Head-Only Isolated Benchmark ---
    if args.mode in ("head", "both"):
        N = args.B * args.T
        in_dtype = torch.bfloat16 if args.bf16 else torch.float32
        head_rows = []
        for mode in variants:
            def build_head(m=mode):
                return HeadOnlyModule(m, zipf_state, args.chunk)

            def make_head_inp(step: int):
                _, by = real_batches[step % n_prefetch]
                h = torch.randn((N, args.D), device=dev, dtype=in_dtype, requires_grad=True)
                return (h, by.reshape(-1))

            comp_outer = use_compile and (mode != "newbkw")
            comp_chunks = use_compile and (mode == "newbkw")
            head_rows.append(bench_one(mode, build_head, make_head_inp, args, dev, comp_outer, comp_chunks))

        print_table(f"HEAD-ONLY (N={N}, chunk={args.chunk})", head_rows)

    # --- 2. Full 1-Layer GPT Benchmark ---
    if args.mode in ("full", "both"):
        full_rows = []
        for mode in variants:
            def build_gpt(m=mode):
                return GPTBench(m, zipf_state, args.T, args.n_layer, args.n_head, args.hidden_dim, args.chunk)

            def make_gpt_inp(step: int):
                return real_batches[step % n_prefetch]

            comp_chunks = use_compile and (mode == "newbkw")
            full_rows.append(bench_one(mode, build_gpt, make_gpt_inp, args, dev, use_compile, comp_chunks))

        print_table(f"FULL GPT ({args.n_layer}L, hidden={args.hidden_dim}, B={args.B}, T={args.T}, chunk={args.chunk})", full_rows)


if __name__ == "__main__":
    main()