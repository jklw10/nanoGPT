"""
kkadam.py
Head-to-head OpenWebText LM benchmark (dense_zipf_poinc) comparing:
  - AdamW baseline
  - poincare soap optimizer
  - CCE vs. Zipf-routed (orig / corr / is / tiered / is_worep + sum)
"""

from dataclasses import dataclass, replace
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
    kvars_fit,
    kvars_reproject_step,
    kvars_predict,
)
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer
from optimizers.triton_poincare_soap2 import PoincareSOAPV2Optimizer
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

    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    lr_decay_iters: int = 30000
    max_iters: int = 50000
    eval_interval: int = 1000
    eval_iters: int = 30

    # Vocab Head (Poincaré Zipf-Routed Head)
    loss_mode: str = "zipf_routed"  # "cce" | "zipf_routed" | "zipf_corrected" | "zipf_is" | "zipf_is_worep" | "zipf_tiered" | "full"
    zipf_cluster_algo: str = "kmeans_poinc"
    zipf_agg_mode: str = "amax"  # "amax" | "sum" | "csum"
    zipf_tau_q: float = 1.0
    zipf_eps_unif: float = 0.15
    v11_k_coarse: int = 64
    v11_slack: float = 1.10
    v11_sub_n: int = 16384
    tree_depth: int = 10
    k_bank: int = 4096
    k_heavy: int = 1024
    route_chunk_size: int = 512
    polish_steps: int = 3
    robust_cap_q: float | None = 0.95

    reproj_interval: int = 50
    v11_interval: int = 100
    early_warmup_steps: tuple[int, ...] = (1, 2, 5, 25, 100)

    mlp_type: str = "dense_base"
    hidden_dim: int = 1024

    # Optimizer & Regularization Flags
    optimizer_engine: str = "adamw"  # "adam" | "adamw" | "soap"
    weight_decay: float = 0.01

    use_grms: bool = True
    use_soap: bool = True
    kron_freq: int = 50

    soap2_one_sided_dim: int = 0
    soap2_cov_dtype: str = "bf16"   # "fp32" | "bf16"
    soap2_cov_freq: int = 1
    soap2_m_dtype: str = "fp32"     # "fp32" | "bf16"
    soap2_factored_v: bool = False
    factored_non_soap_v: bool = False
    soap2_beta1: float = 0.9        
    soap2_u_scale: float = 1.0      

BASE_CFG = Config()

EXPERIMENTS = {
    # 1. Exact Baselines (CCE)
    "adam_cce": (
        False,
        replace(
            BASE_CFG,
            optimizer_engine="adam",
            loss_mode="cce",
        ),
    ),
    "poinc_soap_50_zipf_8k_is_sum": (
        False,
        replace(
            BASE_CFG,
            optimizer_engine="soap",
            weight_decay=0.01,
            loss_mode="zipf_is_worep",
            v11_k_coarse=256,
            k_bank=8192,
            zipf_agg_mode="sum",
            zipf_tau_q=0.5,
            zipf_eps_unif=0.08,
        ),
    ),
    "poinc_soap2_vfac_2": (
        False,
        replace(
            BASE_CFG,
            optimizer_engine="soap2",
            weight_decay=0.01,
            loss_mode="zipf_is_worep",
            v11_k_coarse=256,
            k_bank=8192,
            zipf_agg_mode="sum",
            zipf_tau_q=0.5,
            zipf_eps_unif=0.08,
            factored_non_soap_v=True
        ),
    ),
    "poinc_soap2_adamless_2s": (
        True,
        replace(
            BASE_CFG,
            optimizer_engine="soap2",
            weight_decay=0.01,
            loss_mode="zipf_is_worep",
            v11_k_coarse=256,
            k_bank=8192,
            zipf_agg_mode="sum",
            zipf_tau_q=0.5,
            zipf_eps_unif=0.08,
            soap2_beta1=0.0,
            soap2_factored_v=True,
            soap2_one_sided_dim=0,
            soap2_cov_freq=1,
            soap2_u_scale=1.0,
        ),
    ),
    "poinc_soap2_adamless_2s_nsv2": (
        True,
        replace(
            BASE_CFG,
            optimizer_engine="soap2",
            weight_decay=0.01,
            loss_mode="zipf_is_worep",
            v11_k_coarse=256,
            k_bank=8192,
            zipf_agg_mode="sum",
            zipf_tau_q=0.5,
            zipf_eps_unif=0.08,
            soap2_beta1=0.0,
            factored_non_soap_v=True,
            soap2_one_sided_dim=0,
            soap2_cov_freq=1,
            soap2_u_scale=1.0,
        ),
    ),
}

decode, vocab_size = utils.get_meta(
    BASE_CFG.dataset, always_byte=BASE_CFG.always_byte
)
get_batch = utils.get_get_batch(
    BASE_CFG.block_size, BASE_CFG.batch_size, BASE_CFG.dataset, BASE_CFG.device
)


def get_lr(it: int, cfg: Config) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    decay = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (
        cfg.learning_rate - cfg.min_lr
    )


def _principal_axis_order(sub: torch.Tensor) -> torch.Tensor:
    centered = sub - sub.mean(dim=0, keepdim=True)
    v = torch.randn(sub.shape[1], device=sub.device, dtype=sub.dtype)
    v = v / (torch.linalg.norm(v) + 1e-9)
    for _ in range(3):
        z = centered @ v
        v = centered.T @ z
        v = v / (torch.linalg.norm(v) + 1e-9)
    return torch.argsort(centered @ v)


def _split_into_m_leaves(
    W: torch.Tensor, idxs: torch.Tensor, m_leaves: int, out: list
):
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
    cluster_algo: str = "kmeans_poinc",
    polish_steps: int = 3,
    robust_cap_q: float | None = 0.95,
):
    V, _ = W.shape
    M = 1 << depth
    k_c = min(k_coarse, max(2, M // 2))
    S_bucket = math.ceil(slack * V / M)
    eff_sub_n = min(sub_n, V)
    use_g = W.device.type == "cuda"

    if cluster_algo == "kmeans_poinc":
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
    elif cluster_algo == "kmeans_sph":
        C_coarse, coarse_assign, _ = kmeans_v11(
            W,
            k=k_c,
            sub_n=eff_sub_n,
            metric="spherical",
            polish_steps=polish_steps,
            return_assign=True,
            half_x=True,
            use_graph=use_g,
        )
    else:
        raise ValueError(f"Unknown zipf_cluster_algo: {cluster_algo}")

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


def build_tiered_plan(M: int, P: int, K_tail: int, dev: torch.device):
    """
    3-tier systematic stratified plan.
    - When K_tail >= 2*U (e.g. depth=8), every unrouted cluster gets >=1 deterministic draw.
    - When K_tail < 2*U (e.g. depth=10, U=986, K_tail=1058), warm/mid get deterministic
      stratified draws and the cold tier is subsampled with unbiased Horvitz-Thompson weights.
    """
    U = M - P
    if K_tail >= 2 * U:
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

        det_u_pos, det_j, det_k = [], [], []
        for u_idx, k_u in enumerate(counts_per_u):
            for j in range(k_u):
                det_u_pos.append(u_idx)
                det_j.append(float(j))
                det_k.append(float(k_u))
        cold_start = U
        K_cold = 0
    else:
        n_warm = min(32, max(1, U // 16))
        n_mid = min(64, max(0, U // 8))
        cold_start = n_warm + n_mid
        n_cold = U - cold_start

        k_warm_tot = min(max(n_warm, K_tail // 3), K_tail)
        k_mid_tot = min(max(n_mid, K_tail // 4), max(0, K_tail - k_warm_tot))
        if n_cold > 0 and (K_tail - k_warm_tot - k_mid_tot) < max(1, K_tail // 3):
            avail = max(1, (2 * K_tail) // 3)
            k_warm_tot = min(k_warm_tot, (avail * 3) // 5)
            k_mid_tot = min(k_mid_tot, avail - k_warm_tot)

        K_cold = max(0, K_tail - k_warm_tot - k_mid_tot)
        if n_cold == 0:
            K_cold = 0
            k_warm_tot = K_tail - k_mid_tot

        det_u_pos, det_j, det_k = [], [], []
        if n_warm > 0 and k_warm_tot > 0:
            kw, rw = divmod(k_warm_tot, n_warm)
            for u_idx in range(n_warm):
                k_u = kw + (1 if u_idx < rw else 0)
                for j in range(k_u):
                    det_u_pos.append(u_idx)
                    det_j.append(float(j))
                    det_k.append(float(k_u))
        if n_mid > 0 and k_mid_tot > 0:
            km, rm = divmod(k_mid_tot, n_mid)
            for off in range(n_mid):
                u_idx = n_warm + off
                k_u = km + (1 if off < rm else 0)
                for j in range(k_u):
                    det_u_pos.append(u_idx)
                    det_j.append(float(j))
                    det_k.append(float(k_u))

    assert len(det_u_pos) + K_cold == K_tail
    return (
        torch.tensor(det_u_pos, dtype=torch.long, device=dev),
        torch.tensor(det_j, dtype=torch.float32, device=dev),
        torch.tensor(det_k, dtype=torch.float32, device=dev),
        cold_start,
        K_cold,
    )


class DenseMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.gelu(self.c_fc(x))
        out = self.c_proj(h)
        h_pool = h.mean(dim=1)
        res_pool = out.mean(dim=1)
        return out, h_pool, res_pool


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(
            config.n_embd, 3 * config.n_embd, bias=config.bias
        )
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
        self.mlp = DenseMLP(
            config.n_embd, hidden=config.hidden_dim, bias=config.bias
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln_1(x))
        mlp_out, h_pool, res_pool = self.mlp(self.ln_2(x))
        return x + mlp_out, h_pool, res_pool


# ---------------------------------------------------------------------------
# 2. Vectorized Routing + Compiled Chunk Helpers for ZipfRoutedLossFn
# ---------------------------------------------------------------------------
def _agg_cluster_scores(coarse_scores: torch.Tensor, tau: float, agg_mode: str) -> torch.Tensor:
    probs = F.softmax(coarse_scores / tau, dim=-1)
    if agg_mode == "amax":
        return probs.amax(dim=1)
    elif agg_mode == "sum":
        return probs.sum(dim=1)
    elif agg_mode == "csum":
        return probs.clamp(max=0.25).sum(dim=1)
    raise ValueError(f"Unknown zipf_agg_mode: {agg_mode}")


def _route_orig_impl(
    h_chunks, lc_f, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int,
    cold_start: int, K_cold: int, agg_mode: str, tau_q: float, eps_unif: float,
):
    C = h_chunks.shape[0]
    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    cluster_scores = F.softmax(coarse_scores, dim=-1).sum(dim=1)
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

    tail_scale = leaf_valid[unrouted_c].sum(dim=(1, 2)).float().clamp(min=1.0) / float(K_tail)
    tail_weights = tail_scale.unsqueeze(1).expand(C, K_tail)
    return bank_indices, bank_valids, tail_weights


def _route_unif_impl(
    h_chunks, lc_f, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int,
    cold_start: int, K_cold: int, agg_mode: str, tau_q: float, eps_unif: float,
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


def _route_is_impl(
    h_chunks, lc_f, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int,
    cold_start: int, K_cold: int, agg_mode: str, tau_q: float, eps_unif: float,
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


def _route_is_worep_impl(
    h_chunks, lc_f, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int,
    cold_start: int, K_cold: int, agg_mode: str, tau_q: float, eps_unif: float,
):
    C = h_chunks.shape[0]
    U = M - P
    dev = h_chunks.device

    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    route_scores = _agg_cluster_scores(coarse_scores, 1.0, agg_mode)
    sorted_clusters = torch.argsort(route_scores, dim=-1, descending=True)
    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]

    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    q_scores_all = _agg_cluster_scores(coarse_scores, tau_q, "amax")
    unrouted_scores = torch.gather(q_scores_all, 1, unrouted_c)
    u_counts = leaf_counts[unrouted_c].float()
    active_u = u_counts > 0.0
    u_raw = torch.where(active_u, unrouted_scores.clamp(min=1e-9), 0.0)
    u_prob = u_raw / u_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    u_unif = active_u.float() / active_u.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    q = (1.0 - eps_unif) * u_prob + eps_unif * u_unif

    # 3-pass water-filling: cap E[k_u] <= u_counts and spill surplus to runner-up clusters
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

    # Sort rand_u to assign 0-based within-cluster occurrence index (zero duplicates)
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


def _route_tiered_impl(
    h_chunks, lc_f, heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
    slot_u_pos, slot_j, slot_k, M: int, P: int, S_bucket: int, K_tail: int,
    cold_start: int, K_cold: int, agg_mode: str, tau_q: float, eps_unif: float,
):
    C = h_chunks.shape[0]
    U = M - P
    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    cluster_scores = F.softmax(coarse_scores, dim=-1).amax(dim=1)
    sorted_clusters = torch.argsort(cluster_scores, dim=-1, descending=True)

    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]
    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    chosen_det = unrouted_c[:, slot_u_pos]
    cnt_det_l = leaf_counts[chosen_det]
    cnt_det = cnt_det_l.float()

    u_phase = torch.rand((C, cold_start), device=h_chunks.device)[:, slot_u_pos]
    s_det = torch.minimum(
        torch.floor((slot_j.unsqueeze(0) + u_phase) * cnt_det / slot_k.unsqueeze(0)).long(),
        (cnt_det_l - 1).clamp(min=0),
    )
    tail_idx = leaf_tokens[chosen_det, s_det]
    tail_valid = (cnt_det_l > 0) & leaf_valid[chosen_det, s_det]
    tail_weights = torch.where(cnt_det_l > 0, cnt_det / slot_k.unsqueeze(0), 0.0)

    if K_cold > 0:
        rand_c = torch.randint(cold_start, U, (C, K_cold), device=h_chunks.device)
        chosen_cold = torch.gather(unrouted_c, 1, rand_c)
        cnt_cold_l = leaf_counts[chosen_cold]
        cnt_cold = cnt_cold_l.float()
        s_cold = torch.minimum(
            torch.floor(torch.rand((C, K_cold), device=h_chunks.device) * cnt_cold).long(),
            (cnt_cold_l - 1).clamp(min=0),
        )
        cold_idx = leaf_tokens[chosen_cold, s_cold]
        cold_valid = (cnt_cold_l > 0) & leaf_valid[chosen_cold, s_cold]
        cold_scale = float(U - cold_start) / float(K_cold)
        cold_weights = torch.where(cnt_cold_l > 0, cnt_cold * cold_scale, 0.0)

        tail_idx = torch.cat([tail_idx, cold_idx], dim=1)
        tail_valid = torch.cat([tail_valid, cold_valid], dim=1)
        tail_weights = torch.cat([tail_weights, cold_weights], dim=1)

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)
    return bank_indices, bank_valids, tail_weights


def _fwd_chunk_impl(
    h_c: torch.Tensor,            # (B_c, D) float32
    t_c: torch.Tensor,            # (B_c,) long
    centroids: torch.Tensor,      # (V, D)
    bank_idx: torch.Tensor,       # (K_bank,) long
    bank_valid: torch.Tensor,     # (K_bank,) bool
    tail_weights_c: torch.Tensor, # (K_tail,) float32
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
    h_c: torch.Tensor,            # (B_c, D) float32
    t_c: torch.Tensor,            # (B_c,) long
    centroids: torch.Tensor,      # (V, D)
    bank_idx: torch.Tensor,       # (K_bank,) long
    bank_valid: torch.Tensor,     # (K_bank,) bool
    tail_weights_c: torch.Tensor, # (K_tail,) float32
    lse_c: torch.Tensor,          # (B_c,) float32
    scale_loss: torch.Tensor,     # scalar float32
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


_ROUTE_EAGER = {
    "orig": _route_orig_impl,
    "unif": _route_unif_impl,
    "is": _route_is_impl,
    "is_worep": _route_is_worep_impl,
    "tiered": _route_tiered_impl,
}
_ROUTE_FNS = dict(_ROUTE_EAGER)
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
        slot_u_pos: torch.Tensor,
        slot_j: torch.Tensor,
        slot_k: torch.Tensor,
        M: int,
        P: int,
        S_bucket: int,
        K_tail: int,
        cold_start: int,
        K_cold: int,
        chunk_sz: int,
        route_mode: str,
        agg_mode: str,
        tau_q: float,
        eps_unif: float,
    ) -> torch.Tensor:
        N = h_flat.shape[0]
        K_heavy = heavy_idx.shape[0]
        exact_cut = K_heavy + P * S_bucket
        route_fn = _ROUTE_FNS[route_mode]
        route_eager = _ROUTE_EAGER[route_mode]

        with torch.no_grad():
            if N % chunk_sz == 0:
                num_chunks = N // chunk_sz
                bank_indices, bank_valids, tail_weights = route_fn(
                    h_flat.view(num_chunks, chunk_sz, -1).float(),
                    leaf_centroids.float(),
                    heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
                    slot_u_pos, slot_j, slot_k,
                    M, P, S_bucket, K_tail, cold_start, K_cold,
                    agg_mode, tau_q, eps_unif,
                )
            else:
                n_full = N // chunk_sz
                b_l, v_l, w_l = [], [], []
                if n_full > 0:
                    bi, bv, tw = route_fn(
                        h_flat[: n_full * chunk_sz].view(n_full, chunk_sz, -1).float(),
                        leaf_centroids.float(),
                        heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
                        slot_u_pos, slot_j, slot_k,
                        M, P, S_bucket, K_tail, cold_start, K_cold,
                        agg_mode, tau_q, eps_unif,
                    )
                    b_l.append(bi); v_l.append(bv); w_l.append(tw)
                bi_r, bv_r, tw_r = route_eager(
                    h_flat[n_full * chunk_sz :].unsqueeze(0).float(),
                    leaf_centroids.float(),
                    heavy_idx, leaf_tokens, leaf_valid, leaf_counts,
                    slot_u_pos, slot_j, slot_k,
                    M, P, S_bucket, K_tail, cold_start, K_cold,
                    agg_mode, tau_q, eps_unif,
                )
                b_l.append(bi_r); v_l.append(bv_r); w_l.append(tw_r)
                bank_indices = torch.cat(b_l, dim=0)
                bank_valids = torch.cat(v_l, dim=0)
                tail_weights = torch.cat(w_l, dim=0)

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
                b_idx, bank_valids[c_idx], tail_weights[c_idx], lse_c, scale_loss, exact_cut,
            )
            if grad_h is not None:
                grad_h[i : i + chunk_sz] = d_h_c.to(grad_h.dtype)
            if grad_w is not None:
                grad_w.index_add_(0, t_c, d_pos_c.to(grad_w.dtype))
                grad_w.index_add_(0, b_idx, d_sub_c.to(grad_w.dtype))

        return (
            grad_h, None, grad_w,
            None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None,
            None, None, None,
        )


class GPT(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList(
            [Block(config) for _ in range(config.n_layer)]
        )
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
        self.register_buffer(
            "token_freq", torch.zeros(V, dtype=torch.float32, device=dev)
        )
        self.register_buffer(
            "heavy_idx", torch.arange(self.K_heavy, dtype=torch.long, device=dev)
        )
        self.register_buffer(
            "leaf_tokens",
            torch.zeros((self.M, S_bucket), dtype=torch.long, device=dev),
        )
        self.register_buffer(
            "leaf_valid",
            torch.zeros((self.M, S_bucket), dtype=torch.bool, device=dev),
        )
        self.register_buffer(
            "leaf_counts",
            torch.zeros((self.M,), dtype=torch.long, device=dev),
        )
        self.register_buffer(
            "leaf_centroids",
            torch.zeros((self.M, config.n_embd), dtype=torch.float32, device=dev),
        )
        self._update_zipf_budget(S_bucket)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _update_zipf_budget(self, S_bucket: int):
        self.S_bucket = S_bucket
        K_rem = max(1, self.cfg.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // self.S_bucket)
        self.P = min(
            self.M - 1, max(1, min((2 * K_rem) // (3 * self.S_bucket), max_p))
        )
        self.K_routed = self.P * self.S_bucket
        self.K_tail = max(1, self.cfg.k_bank - self.K_heavy - self.K_routed)
        dev = self.wte.weight.device
        if self.cfg.loss_mode == "zipf_tiered":
            u_pos, sj, sk, cold_start, K_cold = build_tiered_plan(
                self.M, self.P, self.K_tail, dev
            )
        else:
            u_pos = torch.empty(0, dtype=torch.long, device=dev)
            sj = torch.empty(0, dtype=torch.float32, device=dev)
            sk = torch.empty(0, dtype=torch.float32, device=dev)
            cold_start, K_cold = 0, 0
        self.register_buffer("slot_u_pos", u_pos)
        self.register_buffer("slot_j", sj)
        self.register_buffer("slot_k", sk)
        self.cold_start = cold_start
        self.K_cold = K_cold

    @torch.no_grad()
    def track_targets(self, targets: torch.Tensor):
        counts = torch.bincount(
            targets.reshape(-1), minlength=self.token_freq.shape[0]
        ).float()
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
        heavy, tail_vocab = (
            freq_order[: self.K_heavy],
            freq_order[self.K_heavy :],
        )
        lt, lv = build_v11_tree_buckets(
            self.wte.weight[tail_vocab],
            self.depth,
            k_coarse=self.cfg.v11_k_coarse,
            slack=self.cfg.v11_slack,
            sub_n=self.cfg.v11_sub_n,
            cluster_algo=self.cfg.zipf_cluster_algo,
            polish_steps=self.cfg.polish_steps,
            robust_cap_q=self.cfg.robust_cap_q,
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
    def _loss_zipf(self, h_flat: torch.Tensor, targets: torch.Tensor, route_mode: str) -> torch.Tensor:
        return ZipfRoutedLossFn.apply(
            h_flat, targets, self.wte.weight,
            self.heavy_idx, self.leaf_tokens, self.leaf_valid,
            self.leaf_counts, self.leaf_centroids,
            self.slot_u_pos, self.slot_j, self.slot_k,
            self.M, self.P, self.S_bucket, self.K_tail,
            self.cold_start, self.K_cold,
            self.cfg.route_chunk_size, route_mode,
            self.cfg.zipf_agg_mode, self.cfg.zipf_tau_q, self.cfg.zipf_eps_unif,
        )

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)

        mlp_acts_list = []
        res_acts_list = []
        for block in self.blocks:
            x, h_mlp, h_res = block(x)
            mlp_acts_list.append(h_mlp)
            res_acts_list.append(h_res)

        h = self.ln_f(x)
        if targets is None:
            return h, None, mlp_acts_list, res_acts_list

        h_flat = h.view(-1, self.cfg.n_embd)
        t_flat = targets.view(-1)
        if self.cfg.loss_mode == "zipf_routed":
            ce_loss = self._loss_zipf(h_flat, t_flat, "orig")
        elif self.cfg.loss_mode == "zipf_corrected":
            ce_loss = self._loss_zipf(h_flat, t_flat, "unif")
        elif self.cfg.loss_mode == "zipf_is":
            ce_loss = self._loss_zipf(h_flat, t_flat, "is")
        elif self.cfg.loss_mode == "zipf_is_worep":
            ce_loss = self._loss_zipf(h_flat, t_flat, "is_worep")
        elif self.cfg.loss_mode == "zipf_tiered":
            ce_loss = self._loss_zipf(h_flat, t_flat, "tiered")
        elif self.cfg.loss_mode == "cce":
            ce_loss = cut_cross_entropy.linear_cross_entropy(
                h.to(torch.bfloat16),
                self.lm_head.weight.to(torch.bfloat16),
                targets,
                impl="torch_compile",
            )
        else:
            logits = self.lm_head(h)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )

        return h, ce_loss, mlp_acts_list, res_acts_list


def evaluate_model(raw_model: GPT, val_batches):
    """Computes exact full cross-entropy over the entire vocabulary for uniform validation."""
    raw_model.eval()
    tot_ce, tot_gen = 0.0, 0.0
    W = raw_model.lm_head.weight
    with torch.no_grad():
        for vx, vy in val_batches:
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=raw_model.cfg.use_bf16
            ):
                h, _, _, _ = raw_model(vx)
            h_flat = h.view(-1, raw_model.cfg.n_embd).float()
            t_flat = vy.view(-1)
            W_f = W.float()
            n_tok, chunk_loss = h_flat.shape[0], 0.0
            for i in range(0, n_tok, 1024):
                chunk_loss += F.cross_entropy(
                    h_flat[i : i + 1024] @ W_f.T,
                    t_flat[i : i + 1024],
                    reduction="sum",
                ).item()
            tot_ce += chunk_loss / n_tok
            tot_gen += F.cross_entropy(
                h[:, -1, :].float() @ W_f.T, vy[:, -1]
            ).item()
    raw_model.train()
    return tot_ce / len(val_batches), tot_gen / len(val_batches)


def _warmup_vocab_graphs(active: dict[str, Config]):
    if BASE_CFG.device != "cuda":
        return
    zipf_specs = []
    for cfg in active.values():
        if "zipf" not in cfg.loss_mode:
            continue
        k_heavy = min(cfg.k_heavy, max(0, cfg.vocab_size - cfg.k_bank))
        v_tail = max(1, cfg.vocab_size - k_heavy)
        depth = cfg.tree_depth if v_tail > 2048 else 4
        M = 1 << depth
        k_c = min(cfg.v11_k_coarse, max(2, M // 2))
        eff_n = min(cfg.v11_sub_n, v_tail)
        metric = "poincare" if cfg.zipf_cluster_algo == "kmeans_poinc" else "spherical"
        zipf_specs.append(((k_c, cfg.n_embd), eff_n, metric, cfg.polish_steps))

    for dim, eff_n, metric, p_steps in set(zipf_specs):
        warmup_kmeans_graphs(
            [dim],
            sub_n=eff_n,
            metric=metric,
            half_x=True,
            device=BASE_CFG.device,
        )
        warmup_polish_graphs(
            [dim],
            sub_n=eff_n,
            steps=p_steps,
            metric=metric,
            half_x=True,
            device=BASE_CFG.device,
        )


def run_benchmarks():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    configure_zipf_kernels(True)
    active = {
        k: replace(cfg, vocab_size=vocab_size)
        for k, (enabled, cfg) in EXPERIMENTS.items()
        if enabled
    }
    print(
        f"Device: {BASE_CFG.device} | Vocab: {vocab_size} | Active: {list(active.keys())}"
    )

    utils.seed_all(BASE_CFG.seed)
    val_batches = [
        get_batch("val", BASE_CFG.block_size)
        for _ in range(BASE_CFG.eval_iters)
    ]

    utils.seed_all(BASE_CFG.seed + 1)
    data_rng_state = utils.capture_rng_state()
    bx_s, by_s = get_batch("train", BASE_CFG.block_size)

    _warmup_vocab_graphs(active)

    raw_models, models, optimizers, cfgs = {}, {}, {}, {}

    for name, cfg in active.items():
        utils.seed_all(cfg.seed)
        m = GPT(cfg).to(cfg.device)
        m.refresh_vocab_tree()

        if cfg.optimizer_engine == "soap":
            opt = PoincareSOAPOptimizer(
                m.parameters(),
                lr=cfg.learning_rate,
                beta1=0.9,
                beta2=0.999,
                weight_decay=cfg.weight_decay,
                use_grms=cfg.use_grms,
                use_soap=cfg.use_soap,
                kron_freq=cfg.kron_freq,
            )
        elif cfg.optimizer_engine == "soap2":
            opt = PoincareSOAPV2Optimizer(
                m.parameters(),
                lr=cfg.learning_rate,
                beta1=cfg.soap2_beta1, 
                beta2=0.999,
                weight_decay=cfg.weight_decay,
                use_grms=cfg.use_grms,
                use_soap=cfg.use_soap,
                kron_freq=cfg.kron_freq,
                one_sided_dim=cfg.soap2_one_sided_dim,
                cov_dtype=torch.bfloat16 if cfg.soap2_cov_dtype == "bf16" else torch.float32,
                cov_freq=cfg.soap2_cov_freq,
                m_dtype=torch.bfloat16 if cfg.soap2_m_dtype == "bf16" else torch.float32,
                factored_v=cfg.soap2_factored_v,
                factored_non_soap_v=cfg.factored_non_soap_v,
                u_scale=cfg.soap2_u_scale,   
            )
        else:
            opt = torch.optim.AdamW(
                m.parameters(),
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=cfg.weight_decay,
                fused=(cfg.device == "cuda"),
            )

        raw_models[name] = m
        cfgs[name] = cfg
        optimizers[name] = opt

        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        t0 = time.perf_counter()
        compiled_m = torch.compile(m)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16
            ):
                _, loss, _, _ = compiled_m(bx_s, by_s)
            loss.backward()
            opt.zero_grad(set_to_none=True)
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        models[name] = compiled_m
        print(
            f"  [COMPILED] {name:<28} ({n_params:5.2f}M params) in {(time.perf_counter() - t0):.2f} s"
        )

    col_widths = {n: max(len(n), 16) for n in models.keys()}
    print("-" * 175)
    print(
        f"{'Step':<6} | "
        + " | ".join([f"{n:<{col_widths[n]}}" for n in models.keys()])
        + " | step+ref=tot (ms/step)"
    )
    print(
        f"{'':<6} | "
        + " | ".join(
            [f"{' val_ce    gen':<{col_widths[n]}}" for n in models.keys()]
        )
        + " |"
    )
    print("-" * 175)
    interval_timing = {n: 0.0 for n in models.keys()}
    interval_ref_timing = {n: 0.0 for n in models.keys()}
    utils.seed_all(BASE_CFG.seed + 2)

    for it in range(BASE_CFG.max_iters):
        model_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(data_rng_state)
        bx, by = get_batch("train", BASE_CFG.block_size)
        data_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(model_rng_state)
        step = it + 1
        is_eval = (
            step % BASE_CFG.eval_interval == 0 or step == BASE_CFG.max_iters
        )

        for name, rm in raw_models.items():
            cfg = cfgs[name]
            if "zipf" not in cfg.loss_mode:
                continue
            rm.track_targets(by)
            do_v11 = (step in cfg.early_warmup_steps) or (
                cfg.v11_interval > 0 and step % cfg.v11_interval == 0
            )
            do_reproj = (
                not do_v11
                and cfg.reproj_interval > 0
                and step % cfg.reproj_interval == 0
            )
            if do_v11 or do_reproj:
                if cfg.device == "cuda":
                    torch.cuda.synchronize()
                tr0 = time.perf_counter()
                if do_v11:
                    rm.refresh_vocab_tree()
                else:
                    rm.refresh_leaf_centroids()
                if cfg.device == "cuda":
                    torch.cuda.synchronize()
                interval_ref_timing[name] += (time.perf_counter() - tr0) * 1000.0

        for name, model in models.items():
            cfg, opt = cfgs[name], optimizers[name]
            lr = get_lr(it, cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16
            ):
                _, loss, mlp_acts, res_acts = model(bx, by)

            loss.backward()
            opt.step()

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            interval_timing[name] += (time.perf_counter() - t0) * 1000.0

        if is_eval:
            eval_cells, ms_cells = [], []
            for name, rm in raw_models.items():
                v_ce, v_gen = evaluate_model(rm, val_batches)
                eval_cells.append(
                    f"{f'{v_ce:7.4f} {v_gen:7.4f}':<{col_widths[name]}}"
                )
                step_ms = interval_timing[name] / BASE_CFG.eval_interval
                ref_ms = interval_ref_timing[name] / BASE_CFG.eval_interval
                ms_cells.append(f"{step_ms:4.1f}+{ref_ms:3.1f}={step_ms + ref_ms:4.1f}")
                interval_timing[name] = 0.0
                interval_ref_timing[name] = 0.0
            print(
                f"{step:<6d} | "
                + " | ".join(eval_cells)
                + " | "
                + " / ".join(ms_cells)
            )


if __name__ == "__main__":
    run_benchmarks()