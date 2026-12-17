"""
poincbench.py
Speed & GPU memory benchmark of kkadam's active pipeline (poinc_soap_50_zipf_8k_is_sum)
and PoincareSOAPOptimizer's pieces against fused AdamW.
"""

from dataclasses import dataclass
import gc
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from models.non_ml.triton_clusters import (
    kmeans_v11,
    warmup_kmeans_graphs,
    warmup_polish_graphs,
)
from optimizers.triton_poincare_soap import (
    PoincareSOAPOptimizer,
    _dtype_id,
    _fused_non_kron_large_kernel,
    _init_eigenbasis_batched,
    _multi_non_kron_small_kernel,
    _qr_step_basis_batched,
    _soap_permute_v_gather_kernel,
    _copy_3d_to_ptrs_kernel,
    _soap_stage1_batched_kernel,
    _soap_stage2_batched_kernel,
    _soap_stage3_batched_kernel,
    _sum_sq_reduce_batched_kernel,
    _sum_sq_reduce_kernel,
)
import parts.utils as utils

torch._inductor.config.disable_cpp_codegen = True
torch._inductor.config.triton.cudagraphs = False
torch._dynamo.config.force_parameter_static_shapes = False
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.accumulated_cache_size_limit = 1024


@dataclass(frozen=True)
class Config:
    dataset: str = "openwebtext"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 1337
    batch_size: int = 64
    block_size: int = 64
    vocab_size: int = 50304
    always_byte: bool = False

    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 256
    bias: bool = False
    use_bf16: bool = False
    hidden_dim: int = 1024

    learning_rate: float = 1e-3
    weight_decay: float = 0.01

    # Active Vocab Head (Zipf IS-worep + sum + kc256 + 8k bank)
    zipf_tau_q: float = 0.5
    zipf_eps_unif: float = 0.08
    v11_k_coarse: int = 256
    v11_slack: float = 1.10
    v11_sub_n: int = 16384
    tree_depth: int = 10
    k_bank: int = 8192
    k_heavy: int = 1024
    route_chunk_size: int = 512
    polish_steps: int = 3

    reproj_interval: int = 50
    v11_interval: int = 100

    # Active PoincareSOAP flags
    use_grms: bool = True
    use_soap: bool = True
    kron_freq: int = 50
    gamma: float = 1e-4


# =====================================================================
# Stripped Active Model & Zipf-IS-Worep Head
# =====================================================================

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
    k_coarse: int = 256,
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


class DenseMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = DenseMLP(config.n_embd, hidden=config.hidden_dim, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


def _route_is_worep_impl(
    h_chunks,
    lc_f,
    heavy_idx,
    leaf_tokens,
    leaf_valid,
    leaf_counts,
    M: int,
    P: int,
    K_tail: int,
    tau_q: float,
    eps_unif: float,
):
    C = h_chunks.shape[0]
    U = M - P
    dev = h_chunks.device

    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    route_scores = F.softmax(coarse_scores, dim=-1).sum(dim=1)
    sorted_clusters = torch.argsort(route_scores, dim=-1, descending=True)
    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]

    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    q_scores_all = F.softmax(coarse_scores / tau_q, dim=-1).amax(dim=1)
    unrouted_scores = torch.gather(q_scores_all, 1, unrouted_c)
    u_counts = leaf_counts[unrouted_c].float()
    active_u = u_counts > 0.0
    u_raw = torch.where(active_u, unrouted_scores.clamp(min=1e-9), 0.0)
    u_prob = u_raw / u_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    u_unif = active_u.float() / active_u.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    q = (1.0 - eps_unif) * u_prob + eps_unif * u_unif

    cap = u_counts / float(K_tail)
    for _ in range(3):
        over = (q - cap).clamp(min=0.0)
        q = torch.minimum(q, cap)
        rem_cap = (cap - q).clamp(min=0.0)
        rem_sum = rem_cap.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        q = q + over.sum(dim=-1, keepdim=True) * (rem_cap / rem_sum)

    cdf = torch.cumsum(q, dim=-1)
    cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
    u_draw = torch.rand((C, K_tail), device=dev)
    rand_u = torch.searchsorted(cdf, u_draw, right=True).clamp(max=U - 1)

    sorted_u, _ = torch.sort(rand_u, dim=1)
    ones_f = torch.ones((C, K_tail), dtype=torch.float32, device=dev)
    k_u = torch.zeros((C, U), dtype=torch.float32, device=dev).scatter_add_(1, sorted_u, ones_f).long()
    prefix = torch.cumsum(k_u, dim=1) - k_u
    pos_in_sorted = torch.arange(K_tail, dtype=torch.long, device=dev).unsqueeze(0)
    occ = pos_in_sorted - torch.gather(prefix, 1, sorted_u)

    chosen_u = torch.gather(unrouted_c, 1, sorted_u)
    chosen_q = torch.gather(q, 1, sorted_u).clamp(min=1e-9)
    chosen_k = torch.gather(k_u, 1, sorted_u)
    chosen_cnt = leaf_counts[chosen_u]

    u_shift = torch.floor(torch.rand((C, U), device=dev) * u_counts).long()
    chosen_shift = torch.gather(u_shift, 1, sorted_u)
    denom_u = torch.minimum(chosen_k, chosen_cnt).clamp(min=1)
    offset = (occ * chosen_cnt) // denom_u
    rand_s = (chosen_shift + offset) % chosen_cnt.clamp(min=1)

    tail_idx = leaf_tokens[chosen_u, rand_s]
    tail_valid = (chosen_cnt > 0) & (occ < chosen_cnt) & leaf_valid[chosen_u, rand_s]
    tail_weights = torch.where(
        chosen_cnt > 0,
        torch.maximum(chosen_k, chosen_cnt).float() / (chosen_q * float(K_tail)),
        0.0,
    )

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)
    return bank_indices, bank_valids, tail_weights


def _fwd_chunk_impl(
    h_c: torch.Tensor,
    t_c: torch.Tensor,
    centroids: torch.Tensor,
    bank_idx: torch.Tensor,
    bank_valid: torch.Tensor,
    tail_weights_c: torch.Tensor,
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
    tail_exp = (
        torch.exp(masked_logits[:, exact_cut:] - overall_max)
        * active_mask[:, exact_cut:]
        * tail_weights_c.unsqueeze(0)
    ).sum(dim=1, keepdim=True)

    lse = overall_max + torch.log(pos_exp + exact_exp + tail_exp)
    loss_sum = (-pos_score + lse).sum()
    return loss_sum, lse.squeeze(1)


def _bwd_chunk_impl(
    h_c: torch.Tensor,
    t_c: torch.Tensor,
    centroids: torch.Tensor,
    bank_idx: torch.Tensor,
    bank_valid: torch.Tensor,
    tail_weights_c: torch.Tensor,
    lse_c: torch.Tensor,
    scale_loss: torch.Tensor,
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

    col_scale = torch.cat([scale_loss.expand(exact_cut), scale_loss * tail_weights_c], dim=0).unsqueeze(0)
    d_bank_logits = p_bank * col_scale

    d_h_c = d_pos_score * pos_c + d_bank_logits @ sub_c
    d_pos_c = d_pos_score * h_c
    d_sub_c = d_bank_logits.T @ h_c
    return d_h_c, d_pos_c, d_sub_c


_ROUTE_FN = torch.compile(_route_is_worep_impl)
_FWD_CHUNK_FN = torch.compile(_fwd_chunk_impl)
_BWD_CHUNK_FN = torch.compile(_bwd_chunk_impl)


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
        M: int,
        P: int,
        S_bucket: int,
        K_tail: int,
        chunk_sz: int,
        tau_q: float,
        eps_unif: float,
    ) -> torch.Tensor:
        N = h_flat.shape[0]
        K_heavy = heavy_idx.shape[0]
        exact_cut = K_heavy + P * S_bucket

        with torch.no_grad():
            if N % chunk_sz == 0:
                num_chunks = N // chunk_sz
                bank_indices, bank_valids, tail_weights = _ROUTE_FN(
                    h_flat.view(num_chunks, chunk_sz, -1).float(),
                    leaf_centroids.float(),
                    heavy_idx,
                    leaf_tokens,
                    leaf_valid,
                    leaf_counts,
                    M,
                    P,
                    K_tail,
                    tau_q,
                    eps_unif,
                )
            else:
                n_full = N // chunk_sz
                b_l, v_l, w_l = [], [], []
                if n_full > 0:
                    bi, bv, tw = _ROUTE_FN(
                        h_flat[: n_full * chunk_sz].view(n_full, chunk_sz, -1).float(),
                        leaf_centroids.float(),
                        heavy_idx,
                        leaf_tokens,
                        leaf_valid,
                        leaf_counts,
                        M,
                        P,
                        K_tail,
                        tau_q,
                        eps_unif,
                    )
                    b_l.append(bi)
                    v_l.append(bv)
                    w_l.append(tw)
                bi_r, bv_r, tw_r = _route_is_worep_impl(
                    h_flat[n_full * chunk_sz :].unsqueeze(0).float(),
                    leaf_centroids.float(),
                    heavy_idx,
                    leaf_tokens,
                    leaf_valid,
                    leaf_counts,
                    M,
                    P,
                    K_tail,
                    tau_q,
                    eps_unif,
                )
                b_l.append(bi_r)
                v_l.append(bv_r)
                w_l.append(tw_r)
                bank_indices = torch.cat(b_l, dim=0)
                bank_valids = torch.cat(v_l, dim=0)
                tail_weights = torch.cat(w_l, dim=0)

            lse_all = torch.empty((N,), dtype=torch.float32, device=h_flat.device)
            tot_loss = h_flat.new_zeros((), dtype=torch.float32)

            for c_idx, i in enumerate(range(0, N, chunk_sz)):
                h_c = h_flat[i : i + chunk_sz].float()
                t_c = targets[i : i + chunk_sz]
                loss_sum, lse_c = _FWD_CHUNK_FN(
                    h_c,
                    t_c,
                    centroids,
                    bank_indices[c_idx],
                    bank_valids[c_idx],
                    tail_weights[c_idx],
                    exact_cut,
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
                h_c,
                t_c,
                centroids,
                b_idx,
                bank_valids[c_idx],
                tail_weights[c_idx],
                lse_c,
                scale_loss,
                exact_cut,
            )
            if grad_h is not None:
                grad_h[i : i + chunk_sz] = d_h_c.to(grad_h.dtype)
            if grad_w is not None:
                grad_w.index_add_(0, t_c, d_pos_c.to(grad_w.dtype))
                grad_w.index_add_(0, b_idx, d_sub_c.to(grad_w.dtype))

        return (
            grad_h, None, grad_w,
            None, None, None, None, None,
            None, None, None, None, None, None, None,
        )


class GPT(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight

        V = config.vocab_size
        self.K_heavy = min(config.k_heavy, max(0, V - config.k_bank))
        V_tail = max(1, V - self.K_heavy)
        self.depth = config.tree_depth if V_tail > 2048 else 4
        self.M = 1 << self.depth
        S_bucket = math.ceil(config.v11_slack * V_tail / self.M)
        dev = self.wte.weight.device
        self.register_buffer("token_freq", torch.zeros(V, dtype=torch.float32, device=dev))
        self.register_buffer("heavy_idx", torch.arange(self.K_heavy, dtype=torch.long, device=dev))
        self.register_buffer("leaf_tokens", torch.zeros((self.M, S_bucket), dtype=torch.long, device=dev))
        self.register_buffer("leaf_valid", torch.zeros((self.M, S_bucket), dtype=torch.bool, device=dev))
        self.register_buffer("leaf_counts", torch.zeros((self.M,), dtype=torch.long, device=dev))
        self.register_buffer("leaf_centroids", torch.zeros((self.M, config.n_embd), dtype=torch.float32, device=dev))
        self._update_zipf_budget(S_bucket)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _update_zipf_budget(self, S_bucket: int):
        self.S_bucket = S_bucket
        K_rem = max(1, self.cfg.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // self.S_bucket)
        self.P = min(self.M - 1, max(1, min((2 * K_rem) // (3 * self.S_bucket), max_p)))
        self.K_routed = self.P * self.S_bucket
        self.K_tail = max(1, self.cfg.k_bank - self.K_heavy - self.K_routed)

    @torch.no_grad()
    def track_targets(self, targets: torch.Tensor):
        counts = torch.bincount(targets.reshape(-1), minlength=self.token_freq.shape[0]).float()
        self.token_freq.mul_(0.98).add_(counts)

    @torch.no_grad()
    def refresh_leaf_centroids(self):
        W = self.wte.weight
        lcnt = self.leaf_valid.sum(dim=1).long()
        self.leaf_counts.copy_(lcnt)
        leaf_embs = W[self.leaf_tokens] * self.leaf_valid.unsqueeze(-1).to(W.dtype)
        denom = lcnt.unsqueeze(1).clamp(min=1).to(W.dtype)
        self.leaf_centroids.copy_((leaf_embs.sum(dim=1) / denom).float())

    @torch.no_grad()
    def refresh_vocab_tree(self):
        freq_order = torch.argsort(self.token_freq, descending=True)
        heavy, tail_vocab = freq_order[: self.K_heavy], freq_order[self.K_heavy :]
        lt, lv = build_v11_tree_buckets(
            self.wte.weight[tail_vocab],
            self.depth,
            k_coarse=self.cfg.v11_k_coarse,
            slack=self.cfg.v11_slack,
            sub_n=self.cfg.v11_sub_n,
            polish_steps=self.cfg.polish_steps,
        )
        if lt.shape != self.leaf_tokens.shape:
            self.leaf_tokens = torch.zeros_like(lt)
            self.leaf_valid = torch.zeros_like(lv)
            self._update_zipf_budget(lt.shape[1])
        self.heavy_idx.copy_(heavy)
        self.leaf_tokens.copy_(tail_vocab[lt])
        self.leaf_valid.copy_(lv)
        self.refresh_leaf_centroids()

    @torch._dynamo.disable(recursive=False)
    def _loss_zipf(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return ZipfRoutedLossFn.apply(
            h_flat,
            targets,
            self.wte.weight,
            self.heavy_idx,
            self.leaf_tokens,
            self.leaf_valid,
            self.leaf_counts,
            self.leaf_centroids,
            self.M,
            self.P,
            self.S_bucket,
            self.K_tail,
            self.cfg.route_chunk_size,
            self.cfg.zipf_tau_q,
            self.cfg.zipf_eps_unif,
        )

    def forward_backbone(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        h = self.forward_backbone(idx)
        if targets is None:
            return h, None
        h_flat = h.view(-1, self.cfg.n_embd)
        t_flat = targets.view(-1)
        logits = self.lm_head(h)
        ce_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        )
        #ce_loss = self._loss_zipf(h_flat, t_flat)
        return h, ce_loss


# =====================================================================
# Benchmark Utilities (Timing & Deduplicated CUDA Memory Accounting)
# =====================================================================

def _mb(nbytes: int) -> float:
    return nbytes / (1024.0 * 1024.0)


def _storage_nbytes(tensors) -> int:
    seen = set()
    total = 0
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            st = t.untyped_storage()
            ptr = st.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += st.nbytes()
    return total


def _collect_optimizer_memory_breakdown(opt) -> dict[str, int]:
    buckets: dict[str, list[torch.Tensor]] = {
        "exp_avg": [],
        "exp_avg_sq": [],
        "scale_ref": [],
        "L_R_ema": [],
        "Q_L_R": [],
        "step_or_other": [],
        "ptr_tables": [],
        "workspaces": [],
    }
    for st in opt.state.values():
        for k, v in st.items():
            if not isinstance(v, torch.Tensor):
                continue
            if k == "exp_avg":
                buckets["exp_avg"].append(v)
            elif k == "exp_avg_sq":
                buckets["exp_avg_sq"].append(v)
            elif k == "scale_ref":
                buckets["scale_ref"].append(v)
            elif k in ("L_ema", "R_ema"):
                buckets["L_R_ema"].append(v)
            elif k in ("Q_L", "Q_R"):
                buckets["Q_L_R"].append(v)
            else:
                buckets["step_or_other"].append(v)

    if isinstance(opt, PoincareSOAPOptimizer):
        for tbl in opt._small_tables.values():
            buckets["ptr_tables"].extend(
                [tbl.p_ptrs, tbl.m_ptrs, tbl.v_ptrs, tbl.sref_ptrs, tbl.numels, tbl.grad_ptrs_gpu]
            )
        for bkt in opt._soap_buckets.values():
            buckets["L_R_ema"].extend([bkt.L_ema, bkt.R_ema])
            buckets["Q_L_R"].extend([bkt.Q_L, bkt.Q_R])
            buckets["ptr_tables"].extend(
                [bkt.p_ptrs, bkt.m_ptrs, bkt.v_ptrs, bkt.sref_ptrs, bkt.numels, bkt.grad_ptrs_gpu]
            )
        for ws in opt._workspaces.values():
            buckets["workspaces"].extend(ws.values())

    seen = set()
    out = {}
    total = 0
    for name, tlist in buckets.items():
        b = 0
        for t in tlist:
            if isinstance(t, torch.Tensor) and t.is_cuda:
                st = t.untyped_storage()
                ptr = st.data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    b += st.nbytes()
        out[name] = b
        total += b
    out["total"] = total
    return out


def _bench_fn(fn, warmup: int = 5, iters: int = 40, reset_peak: bool = True) -> tuple[float, int]:
    """Returns (trimmed_mean_ms, peak_extra_bytes_above_baseline)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if reset_peak:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

    peak_extra = max(0, torch.cuda.max_memory_allocated() - base_alloc)
    times.sort()
    trim = max(0, len(times) // 10)
    core = times[trim : len(times) - trim] if trim > 0 else times
    return sum(core) / len(core), peak_extra


def _make_model_and_opt(cfg: Config, engine: str, **soap_overrides):
    utils.seed_all(cfg.seed)
    m = GPT(cfg).to(cfg.device)
    m.refresh_vocab_tree()
    if engine == "adamw":
        opt = torch.optim.AdamW(
            m.parameters(),
            lr=cfg.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=cfg.weight_decay,
            fused=True,
        )
    elif engine == "soap":
        kw = dict(
            lr=cfg.learning_rate,
            beta1=0.9,
            beta2=0.999,
            weight_decay=cfg.weight_decay,
            use_grms=cfg.use_grms,
            use_soap=cfg.use_soap,
            kron_freq=cfg.kron_freq,
            gamma=cfg.gamma,
        )
        kw.update(soap_overrides)
        opt = PoincareSOAPOptimizer(m.parameters(), **kw)
    else:
        raise ValueError(engine)
    return m, opt


def _cleanup(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def _advance_to_step(opt, m, compiled_m, bx, by, target_step: int):
    """Advances optimizer state cleanly to `target_step - 1` so the next step is `target_step`."""
    cur = int(next(iter(opt.state.values()))["step"]) if len(opt.state) > 0 else 0
    while cur < target_step - 1:
        opt.zero_grad(set_to_none=True)
        _, loss = compiled_m(bx, by)
        loss.backward()
        opt.step()
        cur += 1


def _set_synthetic_grads(params):
    for p in params:
        p.grad = torch.randn_like(p) * 0.01


# =====================================================================
# Benchmark Sections
# =====================================================================

def bench_memory_and_e2e(cfg: Config, bx: torch.Tensor, by: torch.Tensor):
    print("\n" + "=" * 100)
    print("1. MEMORY FOOTPRINT & END-TO-END STEP BENCHMARK (AdamW fused vs. PoincareSOAP)")
    print("=" * 100)

    results = {}

    for label, engine in [("AdamW (fused=True)", "adamw"), ("PoincareSOAP (active)", "soap")]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m, opt = _make_model_and_opt(cfg, engine)
        param_bytes = _storage_nbytes(m.parameters())
        buf_bytes = _storage_nbytes(m.buffers())
        compiled_m = torch.compile(m)

        # Warmup compile + step 1 (Q init)
        opt.zero_grad(set_to_none=True)
        _, loss = compiled_m(bx, by)
        loss.backward()
        del loss
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_init = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        init_step_ms = (time.perf_counter() - t0) * 1000.0
        init_peak_extra = max(0, torch.cuda.max_memory_allocated() - base_init)

        # Advance to step kron_freq - 1, then measure QR step (step == kron_freq)
        _advance_to_step(opt, m, compiled_m, bx, by, cfg.kron_freq)

        opt.zero_grad(set_to_none=True)
        _, loss = compiled_m(bx, by)
        loss.backward()
        del loss
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_qr = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        qr_step_ms = (time.perf_counter() - t0) * 1000.0
        qr_peak_extra = max(0, torch.cuda.max_memory_allocated() - base_qr)

        # Steady-state optimizer state memory AFTER QR step (captures grown qr_mat_buf)
        opt_mem = _collect_optimizer_memory_breakdown(opt)

        # Steady-state regular E2E step (steps kron_freq+1 .. kron_freq+30)
        def _run_e2e_step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, l = compiled_m(bx, by)
            l.backward()
            opt.step()

        e2e_ms, e2e_peak_extra = _bench_fn(_run_e2e_step, warmup=5, iters=30)

        # Separate fwd, bwd, regular opt.step timings (do not return l so graph frees each iter)
        def _run_fwd():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, l = compiled_m(bx, by)
            del l

        fwd_ms, fwd_peak = _bench_fn(_run_fwd, warmup=3, iters=25)

        def _run_fwd_bwd():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, l = compiled_m(bx, by)
            l.backward()

        fb_ms, fb_peak = _bench_fn(_run_fwd_bwd, warmup=3, iters=25)
        bwd_ms = max(0.0, fb_ms - fwd_ms)

        # Regular opt.step() only (stay clear of kron_freq)
        _run_fwd_bwd()
        cur_step = int(next(iter(opt.state.values()))["step"])
        rem_to_qr = cfg.kron_freq - (cur_step % cfg.kron_freq)
        if rem_to_qr < 35:
            _advance_to_step(opt, m, compiled_m, bx, by, cur_step + rem_to_qr + 1)
            _run_fwd_bwd()

        opt_reg_ms, opt_reg_peak = _bench_fn(opt.step, warmup=3, iters=25)

        # Tree & centroid refresh timings/memory
        m.track_targets(by)
        cent_ms, cent_peak = _bench_fn(m.refresh_leaf_centroids, warmup=3, iters=20)
        tree_ms, tree_peak = _bench_fn(m.refresh_vocab_tree, warmup=2, iters=10)

        amortized_opt_ms = ((cfg.kron_freq - 1) * opt_reg_ms + qr_step_ms) / cfg.kron_freq
        amortized_ref_ms = (cent_ms / cfg.reproj_interval) + (tree_ms / cfg.v11_interval)
        amortized_e2e_ms = fb_ms + amortized_opt_ms + amortized_ref_ms

        results[label] = {
            "param_mb": _mb(param_bytes),
            "buf_mb": _mb(buf_bytes),
            "opt_mem": {k: _mb(v) for k, v in opt_mem.items()},
            "init_step_ms": init_step_ms,
            "init_peak_mb": _mb(init_peak_extra),
            "qr_step_ms": qr_step_ms,
            "qr_peak_mb": _mb(qr_peak_extra),
            "opt_reg_ms": opt_reg_ms,
            "opt_reg_peak_mb": _mb(opt_reg_peak),
            "fwd_ms": fwd_ms,
            "fwd_peak_mb": _mb(fwd_peak),
            "bwd_ms": bwd_ms,
            "fb_peak_mb": _mb(fb_peak),
            "e2e_ms": e2e_ms,
            "e2e_peak_mb": _mb(e2e_peak_extra),
            "cent_ms": cent_ms,
            "cent_peak_mb": _mb(cent_peak),
            "tree_ms": tree_ms,
            "tree_peak_mb": _mb(tree_peak),
            "amort_opt_ms": amortized_opt_ms,
            "amort_e2e_ms": amortized_e2e_ms,
        }
        _cleanup(compiled_m, m, opt)

    a = results["AdamW (fused=True)"]
    s = results["PoincareSOAP (active)"]

    print(f"\nModel Params: {a['param_mb']:.2f} MB | Zipf Buffers: {a['buf_mb']:.2f} MB")
    print("\n--- Optimizer Persistent GPU Memory Breakdown (MB) ---")
    print(f"{'Component':<20} | {'AdamW (MB)':>12} | {'PoincSOAP (MB)':>14} | {'Delta (MB)':>12}")
    print("-" * 68)
    for k in ["exp_avg", "exp_avg_sq", "scale_ref", "L_R_ema", "Q_L_R", "ptr_tables", "workspaces", "step_or_other", "total"]:
        av = a["opt_mem"][k]
        sv = s["opt_mem"][k]
        print(f"{k:<20} | {av:12.3f} | {sv:14.3f} | {sv - av:+12.3f}")

    print("\n--- Step Timing & Peak Extra Allocation Breakdown ---")
    print(f"{'Phase':<30} | {'AdamW ms':>10} {'Peak MB':>9} | {'SOAP ms':>10} {'Peak MB':>9} | {'Ratio':>7}")
    print("-" * 88)
    rows = [
        ("Forward (compiled + Zipf)", a["fwd_ms"], a["fwd_peak_mb"], s["fwd_ms"], s["fwd_peak_mb"]),
        ("Backward (compiled + Zipf)", a["bwd_ms"], a["fb_peak_mb"], s["bwd_ms"], s["fb_peak_mb"]),
        ("Opt Step (regular)", a["opt_reg_ms"], a["opt_reg_peak_mb"], s["opt_reg_ms"], s["opt_reg_peak_mb"]),
        ("Opt Step (step=1 Q-init)", a["init_step_ms"], a["init_peak_mb"], s["init_step_ms"], s["init_peak_mb"]),
        ("Opt Step (QR step % 50)", a["qr_step_ms"], a["qr_peak_mb"], s["qr_step_ms"], s["qr_peak_mb"]),
        ("Opt Step (amortized / 50)", a["amort_opt_ms"], a["opt_reg_peak_mb"], s["amort_opt_ms"], s["qr_peak_mb"]),
        ("E2E Train Step (regular)", a["e2e_ms"], a["e2e_peak_mb"], s["e2e_ms"], s["e2e_peak_mb"]),
        ("Refresh Centroids (/50)", a["cent_ms"], a["cent_peak_mb"], s["cent_ms"], s["cent_peak_mb"]),
        ("Refresh Vocab Tree (/100)", a["tree_ms"], a["tree_peak_mb"], s["tree_ms"], s["tree_peak_mb"]),
        ("E2E Amortized (step+ref)", a["amort_e2e_ms"], a["e2e_peak_mb"], s["amort_e2e_ms"], s["e2e_peak_mb"]),
    ]
    for name, ams, amb, sms, smb in rows:
        ratio = sms / max(ams, 1e-6)
        print(f"{name:<30} | {ams:10.3f} {amb:9.2f} | {sms:10.3f} {smb:9.2f} | {ratio:6.2f}x")


def bench_model_zipf_pieces(cfg: Config, bx: torch.Tensor, by: torch.Tensor):
    print("\n" + "=" * 100)
    print("2. MODEL & ZIPF-HEAD PIECE-BY-PIECE BREAKDOWN (Backbone vs. Route vs. Fwd/Bwd Chunks)")
    print("=" * 100)

    m, _ = _make_model_and_opt(cfg, "adamw")
    compiled_backbone = torch.compile(m.forward_backbone)

    for _ in range(3):
        h = compiled_backbone(bx)
        h.sum().backward()
        m.zero_grad(set_to_none=True)

    def _run_bb_fwd():
        m.zero_grad(set_to_none=True)
        h_out = compiled_backbone(bx)
        del h_out

    bb_fwd_ms, bb_fwd_mb = _bench_fn(_run_bb_fwd, warmup=3, iters=30)

    def _run_bb_fb():
        m.zero_grad(set_to_none=True)
        h_out = compiled_backbone(bx)
        h_out.sum().backward()

    bb_fb_ms, bb_fb_mb = _bench_fn(_run_bb_fb, warmup=3, iters=30)
    bb_bwd_ms = max(0.0, bb_fb_ms - bb_fwd_ms)

    # Zipf sub-pieces run under torch.no_grad(), matching ZipfRoutedLossFn.forward/backward
    m.zero_grad(set_to_none=True)
    with torch.no_grad():
        h_flat = compiled_backbone(bx).view(-1, cfg.n_embd).float()
        t_flat = by.view(-1)
    N = h_flat.shape[0]
    chunk_sz = cfg.route_chunk_size
    num_chunks = N // chunk_sz
    exact_cut = m.K_heavy + m.P * m.S_bucket

    @torch.no_grad()
    def _run_route():
        return _ROUTE_FN(
            h_flat.view(num_chunks, chunk_sz, -1),
            m.leaf_centroids.float(),
            m.heavy_idx,
            m.leaf_tokens,
            m.leaf_valid,
            m.leaf_counts,
            m.M,
            m.P,
            m.K_tail,
            cfg.zipf_tau_q,
            cfg.zipf_eps_unif,
        )

    route_ms, route_mb = _bench_fn(_run_route, warmup=5, iters=40)
    bank_indices, bank_valids, tail_weights = _run_route()
    lse_all = torch.empty((N,), dtype=torch.float32, device=cfg.device)

    @torch.no_grad()
    def _run_zipf_fwd_chunks():
        tot = h_flat.new_zeros((), dtype=torch.float32)
        for c_idx, i in enumerate(range(0, N, chunk_sz)):
            ls, lse_c = _FWD_CHUNK_FN(
                h_flat[i : i + chunk_sz],
                t_flat[i : i + chunk_sz],
                m.wte.weight,
                bank_indices[c_idx],
                bank_valids[c_idx],
                tail_weights[c_idx],
                exact_cut,
            )
            tot = tot + ls
            lse_all[i : i + chunk_sz].copy_(lse_c)
        del tot

    zfwd_ms, zfwd_mb = _bench_fn(_run_zipf_fwd_chunks, warmup=5, iters=40)

    scale_loss = torch.tensor(1.0 / float(N), device=cfg.device, dtype=torch.float32)
    grad_h = torch.empty_like(h_flat)
    grad_w = torch.zeros_like(m.wte.weight)

    @torch.no_grad()
    def _run_zipf_bwd_chunks():
        grad_w.zero_()
        for c_idx, i in enumerate(range(0, N, chunk_sz)):
            b_idx = bank_indices[c_idx]
            d_h_c, d_pos_c, d_sub_c = _BWD_CHUNK_FN(
                h_flat[i : i + chunk_sz],
                t_flat[i : i + chunk_sz],
                m.wte.weight,
                b_idx,
                bank_valids[c_idx],
                tail_weights[c_idx],
                lse_all[i : i + chunk_sz],
                scale_loss,
                exact_cut,
            )
            grad_h[i : i + chunk_sz] = d_h_c
            grad_w.index_add_(0, t_flat[i : i + chunk_sz], d_pos_c)
            grad_w.index_add_(0, b_idx, d_sub_c)

    zbwd_ms, zbwd_mb = _bench_fn(_run_zipf_bwd_chunks, warmup=5, iters=40)

    print(f"{'Piece':<34} | {'Mean ms':>10} | {'Peak Extra MB':>14}")
    print("-" * 65)
    for name, ms, mb in [
        ("Backbone forward (compiled)", bb_fwd_ms, bb_fwd_mb),
        ("Backbone backward (compiled)", bb_bwd_ms, bb_fb_mb),
        ("Zipf _route_is_worep (compiled)", route_ms, route_mb),
        (f"Zipf _fwd_chunk x{num_chunks} (compiled)", zfwd_ms, zfwd_mb),
        (f"Zipf _bwd_chunk + index_add x{num_chunks}", zbwd_ms, zbwd_mb),
    ]:
        print(f"{name:<34} | {ms:10.3f} | {_mb(mb):14.2f}")

    _cleanup(compiled_backbone, m, h_flat, t_flat, bank_indices, bank_valids, tail_weights, lse_all, grad_h, grad_w)


def bench_soap_ablations(cfg: Config):
    print("\n" + "=" * 100)
    print("3. POINCARE-SOAP FEATURE ABLATIONS VS. ADAMW (Optimizer.step() Only on Model Params)")
    print("=" * 100)

    variants = [
        ("AdamW (fused=True)", "adamw", {}),
        ("Triton Base (no SOAP/GRMS/NGD)", "soap", dict(use_soap=False, use_grms=False, gamma=0.0)),
        ("Triton + GRMS", "soap", dict(use_soap=False, use_grms=True, gamma=0.0)),
        ("Triton + GRMS + PoincareNGD", "soap", dict(use_soap=False, use_grms=True, gamma=cfg.gamma)),
        ("SOAP + GRMS (no NGD)", "soap", dict(use_soap=True, use_grms=True, gamma=0.0)),
        ("SOAP + GRMS + NGD (ACTIVE)", "soap", dict(use_soap=True, use_grms=True, gamma=cfg.gamma)),
    ]

    print(f"{'Variant':<34} | {'Reg ms':>9} {'Peak MB':>9} | {'QR ms':>9} {'Peak MB':>9} | {'State MB':>9}")
    print("-" * 92)

    for label, engine, overrides in variants:
        m, opt = _make_model_and_opt(cfg, engine, **overrides)
        params = list(m.parameters())

        # Step 1 (init)
        _set_synthetic_grads(params)
        opt.step()

        # Advance to step kron_freq - 1, then measure QR step (step == kron_freq)
        for _ in range(cfg.kron_freq - 2):
            _set_synthetic_grads(params)
            opt.step()

        _set_synthetic_grads(params)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_qr = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        qr_ms = (time.perf_counter() - t0) * 1000.0
        qr_mb = _mb(max(0, torch.cuda.max_memory_allocated() - base_qr))

        state_mb = _mb(_collect_optimizer_memory_breakdown(opt)["total"])

        # Measure regular step (staying within steps kron_freq+1 .. 2*kron_freq-1)
        _set_synthetic_grads(params)
        reg_ms, reg_extra = _bench_fn(opt.step, warmup=5, iters=30)

        print(
            f"{label:<34} | {reg_ms:9.3f} {_mb(reg_extra):9.2f} | "
            f"{qr_ms:9.3f} {qr_mb:9.2f} | {state_mb:9.2f}"
        )
        _cleanup(m, opt)


def bench_soap_per_bucket_and_kernels(cfg: Config):
    print("\n" + "=" * 100)
    print("4. PER-BUCKET & PER-KERNEL BREAKDOWN (AdamW vs. PoincareSOAPOptimizer Pieces)")
    print("=" * 100)

    # Discover exact bucket parameter specs created on the GPT model, then free m_ref immediately
    m_ref = GPT(cfg).to(cfg.device)
    small_specs = []
    large_specs = []
    soap_bucket_specs: dict[tuple[int, int], list[tuple[tuple[int, ...], torch.dtype]]] = {}
    for p in m_ref.parameters():
        total = p.numel()
        spec = (tuple(p.shape), p.dtype)
        if p.ndim >= 2:
            m_dim, n_dim = p.shape[0], total // p.shape[0]
            if m_dim <= 2048 and n_dim <= 2048:
                soap_bucket_specs.setdefault((m_dim, n_dim), []).append(spec)
            else:
                large_specs.append(spec)
        elif total <= 4096:
            small_specs.append(spec)
        else:
            large_specs.append(spec)
    _cleanup(m_ref)

    bucket_specs = [
        ("small_non_soap (LayerNorms)", small_specs),
        ("large_non_soap (wte/lm_head)", large_specs),
    ] + [(f"soap_bucket {shape} x{len(slist)}", slist) for shape, slist in soap_bucket_specs.items()]

    print(f"\n{'Bucket':<34} | {'AdamW ms':>9} | {'SOAP Reg ms':>11} | {'SOAP QR ms':>10} | {'SOAP State MB':>13}")
    print("-" * 90)

    for bname, slist in bucket_specs:
        p_a = [nn.Parameter(torch.randn(sh, device=cfg.device, dtype=dt) * 0.02) for sh, dt in slist]
        opt_a = torch.optim.AdamW(p_a, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=True)
        _set_synthetic_grads(p_a)
        a_ms, _ = _bench_fn(opt_a.step, warmup=5, iters=30)
        _cleanup(opt_a, *p_a)

        p_s = [nn.Parameter(torch.randn(sh, device=cfg.device, dtype=dt) * 0.02) for sh, dt in slist]
        opt_s = PoincareSOAPOptimizer(
            p_s,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            use_grms=cfg.use_grms,
            use_soap=cfg.use_soap,
            kron_freq=cfg.kron_freq,
            gamma=cfg.gamma,
        )
        _set_synthetic_grads(p_s)
        opt_s.step()  # step 1 (init)
        for _ in range(cfg.kron_freq - 2):
            _set_synthetic_grads(p_s)
            opt_s.step()
        _set_synthetic_grads(p_s)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt_s.step()  # step == kron_freq (QR)
        torch.cuda.synchronize()
        qr_ms = (time.perf_counter() - t0) * 1000.0
        s_state_mb = _mb(_collect_optimizer_memory_breakdown(opt_s)["total"])
        reg_ms, _ = _bench_fn(opt_s.step, warmup=5, iters=30)
        print(f"{bname:<34} | {a_ms:9.3f} | {reg_ms:11.3f} | {qr_ms:10.3f} | {s_state_mb:13.2f}")
        _cleanup(opt_s, *p_s)

    # Kernel-by-kernel breakdown across ALL buckets (non-SOAP + SOAP) on a full PoincareSOAPOptimizer
    print("\n--- Kernel-by-Kernel Breakdown Across All Optimizer Pieces ---")
    m, opt = _make_model_and_opt(cfg, "soap")
    params = list(m.parameters())
    _set_synthetic_grads(params)
    opt.step()
    for _ in range(cfg.kron_freq - 1):
        _set_synthetic_grads(params)
        opt.step()
    _set_synthetic_grads(params)

    BLOCK_LARGE = 1024
    beta1, beta2, beta_cov = 0.9, 0.999, 0.95
    inv_bc1, inv_bc2, inv_bc_cov = 1.0, 1.0, 1.0
    eps, lr, wd, gamma, delta, lambda_ngd = 1e-8, cfg.learning_rate, cfg.weight_decay, cfg.gamma, 0.1, 1.0

    stage_totals = {
        "small_non_soap_kernel": 0.0,
        "large_non_soap_grms_reduce": 0.0,
        "large_non_soap_fused": 0.0,
        "soap_grms_reduce": 0.0,
        "soap_stage1_grad_mom": 0.0,
        "soap_cov_ema_baddbmm": 0.0,
        "soap_rot_in_bmm": 0.0,
        "soap_stage2_v_update": 0.0,
        "soap_rot_out_bmm": 0.0,
        "soap_stage3_ngd_write": 0.0,
        "soap_qr_basis_track": 0.0,
        "soap_init_eigenbasis": 0.0,
    }

    ws = opt._workspaces[params[0].device]

    # 1) Small non-SOAP multi-tensor kernel
    for tbl in opt._small_tables.values():
        grads_sm = [p.grad for p in tbl.params]
        grad_ptrs_sm = tbl.sync_grads(grads_sm)
        max_numel = max(tbl.numels_list)
        block_small = max(16, triton.next_power_of_2(max_numel))
        warps = 2 if block_small <= 128 else (4 if block_small <= 512 else 8)
        p_d_id = _dtype_id(tbl.params[0].dtype)
        g_d_id = _dtype_id(grads_sm[0].dtype)

        def k_small():
            _multi_non_kron_small_kernel[(tbl.K,)](
                tbl.p_ptrs, grad_ptrs_sm, tbl.m_ptrs, tbl.v_ptrs, tbl.sref_ptrs, tbl.numels,
                lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, gamma, delta, lambda_ngd,
                P_DTYPE_ID=p_d_id, G_DTYPE_ID=g_d_id, USE_GRMS=True, USE_BETA1=True,
                HAS_WD=True, HAS_GAMMA=True, BLOCK_SIZE=block_small, num_warps=warps,
            )

        ms, _ = _bench_fn(k_small, warmup=3, iters=25, reset_peak=False)
        stage_totals["small_non_soap_kernel"] += ms

    # 2) Large non-SOAP kernels (wte/lm_head)
    for p in params:
        total_numel = p.numel()
        is_multidim = p.ndim >= 2
        m_dim, n_dim = (p.shape[0], total_numel // p.shape[0]) if is_multidim else (total_numel, 1)
        do_soap = is_multidim and (m_dim <= 2048) and (n_dim <= 2048)
        inner_numel = (p.shape[-2] * p.shape[-1]) if is_multidim else total_numel
        outer = total_numel // inner_numel
        if do_soap or (outer == 1 and total_numel <= 4096):
            continue
        st = opt.state[p]
        grad_lg = p.grad
        sum_sq_lg = ws["scalar_buf"][:outer]

        def k_lg_grms():
            sum_sq_lg.zero_()
            _sum_sq_reduce_kernel[(outer, triton.cdiv(inner_numel, BLOCK_LARGE))](
                grad_lg, sum_sq_lg, inner_numel, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
            )

        def k_lg_fused():
            _fused_non_kron_large_kernel[(triton.cdiv(total_numel, BLOCK_LARGE),)](
                p.detach(), grad_lg, st["exp_avg"], st["exp_avg_sq"], sum_sq_lg, st["scale_ref"],
                total_numel, inner_numel, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd, gamma, delta, lambda_ngd,
                USE_GRMS=True, SINGLE_SLICE=(outer == 1), USE_BETA1=True, HAS_WD=True, HAS_GAMMA=True,
                BLOCK_SIZE=BLOCK_LARGE, num_warps=8,
            )

        ms1, _ = _bench_fn(k_lg_grms, warmup=3, iters=25, reset_peak=False)
        ms2, _ = _bench_fn(k_lg_fused, warmup=3, iters=25, reset_peak=False)
        stage_totals["large_non_soap_grms_reduce"] += ms1
        stage_totals["large_non_soap_fused"] += ms2

    # 3) SOAP bucket kernels
    for bucket in opt._soap_buckets.values():
        K, m_d, n_d = bucket.K, bucket.m, bucket.n
        mn = m_d * n_d
        grid_2d = (K, triton.cdiv(mn, BLOCK_LARGE))
        grads = [p.grad for p in bucket.params]
        grad_ptrs = bucket.sync_grads(grads)
        g_d_id = _dtype_id(grads[0].dtype)
        p_d_id = _dtype_id(bucket.params[0].dtype)

        sum_sq = ws["scalar_buf"][:K]
        soap_buf = ws["soap_buf"]
        buf0 = soap_buf[0 : K * mn].view(K, m_d, n_d)
        buf1 = soap_buf[K * mn : 2 * K * mn].view(K, m_d, n_d)
        buf2 = soap_buf[2 * K * mn : 3 * K * mn].view(K, m_d, n_d)
        Q_L, Q_R = bucket.Q_L, bucket.Q_R
        Q_L_T, Q_R_T = Q_L.transpose(1, 2), Q_R.transpose(1, 2)
        idx_L = ws["idx_buf"][: K * m_d].view(K, m_d)
        idx_R = ws["idx_buf"][K * m_d : K * (m_d + n_d)].view(K, n_d)

        def k_grms():
            sum_sq.zero_()
            _sum_sq_reduce_batched_kernel[(K, triton.cdiv(mn, BLOCK_LARGE))](
                grad_ptrs, sum_sq, mn, 1, G_DTYPE_ID=g_d_id, BLOCK_SIZE=BLOCK_LARGE, num_warps=8
            )

        def k_stage1():
            _soap_stage1_batched_kernel[grid_2d](
                grad_ptrs, bucket.m_ptrs, buf0, buf1, sum_sq, mn, mn, 1, beta1, inv_bc1,
                G_DTYPE_ID=g_d_id, USE_GRMS=True, SINGLE_SLICE=True, USE_BETA1=True,
                BLOCK_SIZE=BLOCK_LARGE, num_warps=8,
            )

        def k_cov():
            bucket.L_ema.baddbmm_(buf0, buf0.transpose(1, 2), beta=beta_cov, alpha=(1.0 - beta_cov) / n_d)
            bucket.R_ema.baddbmm_(buf0.transpose(1, 2), buf0, beta=beta_cov, alpha=(1.0 - beta_cov) / m_d)

        def k_rot_in():
            torch.bmm(buf0, Q_R, out=buf2)
            torch.bmm(Q_L_T, buf2, out=buf0)
            torch.bmm(buf1, Q_R, out=buf2)
            torch.bmm(Q_L_T, buf2, out=buf1)

        def k_stage2():
            _soap_stage2_batched_kernel[grid_2d](
                buf0, buf1, bucket.v_ptrs, buf2, mn, beta2, inv_bc2, eps,
                USE_BETA1=True, BLOCK_SIZE=BLOCK_LARGE, num_warps=8,
            )

        def k_rot_out():
            torch.bmm(buf2, Q_R_T, out=buf0)
            torch.bmm(Q_L, buf0, out=buf2)

        def k_stage3():
            _soap_stage3_batched_kernel[grid_2d](
                bucket.p_ptrs, buf2, bucket.sref_ptrs, mn, lr, wd, gamma, delta, lambda_ngd,
                P_DTYPE_ID=p_d_id, HAS_WD=True, HAS_GAMMA=True, BLOCK_SIZE=BLOCK_LARGE, num_warps=8,
            )

        def k_qr():
            _qr_step_basis_batched(bucket.L_ema, bucket.Q_L, inv_bc_cov, idx_L, ws["tr_buf"], ws["qr_mat_buf"], ws["eig_buf"])
            _qr_step_basis_batched(bucket.R_ema, bucket.Q_R, inv_bc_cov, idx_R, ws["tr_buf"], ws["qr_mat_buf"], ws["eig_buf"])
            _soap_permute_v_gather_kernel[grid_2d](bucket.v_ptrs, idx_L, idx_R, buf2, m_d, n_d, mn, BLOCK_SIZE=BLOCK_LARGE, num_warps=8)
            _copy_3d_to_ptrs_kernel[grid_2d](buf2, bucket.v_ptrs, mn, BLOCK_SIZE=BLOCK_LARGE, num_warps=8)

        def k_init():
            _init_eigenbasis_batched(bucket.L_ema, inv_bc_cov, bucket.Q_L, ws["tr_buf"], ws["qr_mat_buf"])
            _init_eigenbasis_batched(bucket.R_ema, inv_bc_cov, bucket.Q_R, ws["tr_buf"], ws["qr_mat_buf"])

        for sname, fn in [
            ("soap_grms_reduce", k_grms),
            ("soap_stage1_grad_mom", k_stage1),
            ("soap_cov_ema_baddbmm", k_cov),
            ("soap_rot_in_bmm", k_rot_in),
            ("soap_stage2_v_update", k_stage2),
            ("soap_rot_out_bmm", k_rot_out),
            ("soap_stage3_ngd_write", k_stage3),
            ("soap_qr_basis_track", k_qr),
            ("soap_init_eigenbasis", k_init),
        ]:
            ms, _ = _bench_fn(fn, warmup=3, iters=25, reset_peak=False)
            stage_totals[sname] += ms

    periodic_keys = {"soap_qr_basis_track", "soap_init_eigenbasis"}
    reg_sum = sum(ms for k, ms in stage_totals.items() if k not in periodic_keys)
    print(f"{'Optimizer Kernel / Stage':<38} | {'Time (ms)':>10} | {'Share of Reg':>12}")
    print("-" * 68)
    for k, ms in stage_totals.items():
        share = f"{100.0 * ms / max(reg_sum, 1e-9):6.1f}%" if k not in periodic_keys else "  (periodic)"
        print(f"{k:<38} | {ms:10.3f} | {share:>12}")
    print("-" * 68)
    print(f"{'Sum of regular step kernels':<38} | {reg_sum:10.3f} | {'100.0%':>12}")
    print(f"{'Amortized QR overhead (/50)':<38} | {stage_totals['soap_qr_basis_track'] / cfg.kron_freq:10.3f} |")

    _cleanup(m, opt)


def main():
    assert torch.cuda.is_available(), "CUDA is required for this benchmark."
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    base = Config()
    _, vocab_size = utils.get_meta(base.dataset, always_byte=base.always_byte)

    cfg = Config(vocab_size=vocab_size)
    print(f"Device: {torch.cuda.get_device_name(0)} | Vocab: {cfg.vocab_size} | "
          f"B={cfg.batch_size}, T={cfg.block_size}, D={cfg.n_embd}, L={cfg.n_layer}")

    k_heavy = min(cfg.k_heavy, max(0, cfg.vocab_size - cfg.k_bank))
    v_tail = max(1, cfg.vocab_size - k_heavy)
    depth = cfg.tree_depth if v_tail > 2048 else 4
    M = 1 << depth
    k_c = min(cfg.v11_k_coarse, max(2, M // 2))
    eff_n = min(cfg.v11_sub_n, v_tail)
    warmup_kmeans_graphs([(k_c, cfg.n_embd)], sub_n=eff_n, metric="poincare", half_x=True, device=cfg.device)
    warmup_polish_graphs([(k_c, cfg.n_embd)], sub_n=eff_n, steps=cfg.polish_steps, metric="poincare", half_x=True, device=cfg.device)

    get_batch = utils.get_get_batch(cfg.block_size, cfg.batch_size, cfg.dataset, cfg.device)
    bx, by = get_batch("train", cfg.block_size)

    bench_memory_and_e2e(cfg, bx, by)
    bench_model_zipf_pieces(cfg, bx, by)
    bench_soap_ablations(cfg)
    bench_soap_per_bucket_and_kernels(cfg)


if __name__ == "__main__":
    main()