
"""
MoE + Head Benchmark for nanoGPT env:
  - Heads: dot_standard | dot_chunked | apple_cce | zipf_routed (v11)
  - MLPs : dense_base   | std_moe     | v11_proto_moe | v11_neuron_moe
  - Keeps the exact testing shape, compile flags, and table format of headless/linbench.
"""

from dataclasses import dataclass, replace
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from cut_cross_entropy import linear_cross_entropy
    

from models.non_ml.triton_kmeans import (
    run_engine_v11_triton,
    triton_reproject_lloyd_step,
    warmup_graphs,
)
import parts.utils as utils

torch._inductor.config.disable_cpp_codegen = True
torch._inductor.config.triton.cudagraphs = False
torch._dynamo.config.force_parameter_static_shapes = False
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.accumulated_cache_size_limit = 1024

# =====================================================================
# 1. Configuration & Experiment Registry
# =====================================================================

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
    use_bf16: bool = False             # True = native bf16 autocast; False = match fp32/tf32 baseline

    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    lr_decay_iters: int = 30000
    max_iters: int = 50000
    eval_interval: int = 1000
    eval_iters: int = 30

    # Alignment Cadence Knobs (for zipf_routed & v11 MoE variants)
    reproj_interval: int = 50
    v11_interval: int = 1000
    early_warmup_steps: tuple[int, ...] = (25, 100)

    # Vocab Head
    loss_mode: str = "dot_standard"    # "dot_standard" | "dot_chunked" | "apple_cce" | "zipf_routed"
    chunk_size: int = 1024
    cce_impl: str = "cce"              # "cce" | "cce_kahan_full_c" | "torch_compile"
    cce_dtype: str = "bfloat16"        # "bfloat16" | "float16" (CCE Triton kernel requires fp16/bf16)
    k_bank: int = 4096
    k_heavy: int = 1024
    route_chunk_size: int = 512
    v11_k_coarse: int = 16
    v11_slack: float = 1.10
    v11_sub_n: int = 16384
    tree_depth: int = 8

    # MLP / MoE Architecture Specs
    mlp_type: str = "dense_base"       # "dense_base" | "std_moe" | "v11_proto_moe" | "v11_neuron_moe"
    hidden_dim: int = 1024             # Dense width (1024) or total MoE pool width (e.g. 4096)
    heavy_dim: int = 0                 # Always-on shared MLP width (DeepSeek-style shared core)
    num_experts: int = 16              # E routed experts
    top_k: int = 2                     # Per-token active experts
    cap_factor: float = 1.25           # Static-capacity slack per expert for zero-sync bmm
    aux_loss_coef: float = 0.01        # Switch load-balancing loss (used by std_moe; optional for v11)
    voronoi_router: bool = False       # True = -0.5||c||^2 + x@c routing; False = dot routing


BASE_CFG = Config()

EXPERIMENTS = {
    # --- Head-to-Head Comparison (Dense 1024 Backbone) ---
    "dense_dot":          (True,  replace(BASE_CFG, mlp_type="dense_base", loss_mode="dot_standard")),
    "dense_chunked":      (False, replace(BASE_CFG, mlp_type="dense_base", loss_mode="dot_chunked")),
    "dense_cce":          (True,  replace(BASE_CFG, mlp_type="dense_base", loss_mode="apple_cce")),
    "dense_cce_bf16":     (False, replace(BASE_CFG, mlp_type="dense_base", loss_mode="apple_cce", use_bf16=True)),
    "dense_zipf_4k":      (True,  replace(BASE_CFG, mlp_type="dense_base", loss_mode="zipf_routed")),

    # --- Embed -> Unembed Head-Only Tests (n_layer=0) ---
    "head_only_cce":      (False, replace(BASE_CFG, n_layer=0, loss_mode="apple_cce")),
    "head_only_zipf_4k":  (False, replace(BASE_CFG, n_layer=0, loss_mode="zipf_routed")),

    # --- MoE Comparison (4096 total pool: 256 shared + 15/16 routed, ~512-768 active/token) ---
    # 1. Standard Top-k Softmax-Gated MoE
    "std_moe_cce":        (True,  replace(
        BASE_CFG, mlp_type="std_moe", loss_mode="apple_cce",
        hidden_dim=4096, heavy_dim=0, num_experts=16, top_k=2, cap_factor=1.25, aux_loss_coef=0.01
    )),
    "std_moe_zipf_4k":    (False, replace(
        BASE_CFG, mlp_type="std_moe", loss_mode="zipf_routed",
        hidden_dim=4096, heavy_dim=0, num_experts=16, top_k=2, cap_factor=1.25, aux_loss_coef=0.01
    )),

    # 2. Shared-Core + Prototype-Reprojected MoE (expert keys tracked by v11 + reproject, no aux loss needed)
    "v11_proto_moe_cce":  (False, replace(
        BASE_CFG, mlp_type="v11_proto_moe", loss_mode="apple_cce",
        hidden_dim=4096, heavy_dim=256, num_experts=15, top_k=2, cap_factor=1.25, aux_loss_coef=0.0, voronoi_router=False
    )),

    # 3. Fine-Grained Neuron-Clustered MoE (linbench v11 + balanced bins + opt-synced packing + per-token top-k bmm)
    "v11_neuron_moe_cce": (True,  replace(
        BASE_CFG, mlp_type="v11_neuron_moe", loss_mode="apple_cce",
        hidden_dim=4096, heavy_dim=256, num_experts=30, top_k=4, cap_factor=1.25, aux_loss_coef=0.0, voronoi_router=False
    )),
}

decode, vocab_size = utils.get_meta(BASE_CFG.dataset, always_byte=BASE_CFG.always_byte)
get_batch = utils.get_get_batch(BASE_CFG.block_size, BASE_CFG.batch_size, BASE_CFG.dataset, BASE_CFG.device)


def get_lr(it: int, cfg: Config) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    decay = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (cfg.learning_rate - cfg.min_lr)

# =====================================================================
# 2. Alignment & Vocab Tree Utilities
# =====================================================================

@torch.no_grad()
def _hungarian_align(C_old: torch.Tensor, C_new: torch.Tensor) -> torch.Tensor:
    sim = (F.normalize(C_old.float(), dim=-1) @ F.normalize(C_new.float(), dim=-1).T).cpu().numpy()
    _, col_ind = linear_sum_assignment(-sim)
    perm = torch.tensor(col_ind, device=C_new.device, dtype=torch.long)
    return C_new[perm]


@torch.no_grad()
def _quant_mse(X: torch.Tensor, C: torch.Tensor) -> float:
    c_half = 0.5 * (C * C).sum(dim=1)
    best = torch.addmm(-c_half, X, C.T).max(dim=1).values
    x_sq = (X * X).sum(dim=1)
    return torch.clamp(x_sq - 2.0 * best, min=0.0).mean().item()


@torch.no_grad()
def _reproject_with_revival(X: torch.Tensor, C_prev: torch.Tensor, sub_n: int) -> torch.Tensor:
    C_next = triton_reproject_lloyd_step(X, C_prev, sub_n=sub_n)
    c_half = 0.5 * (C_next * C_next).sum(dim=1)
    assign = torch.addmm(-c_half, X, C_next.T).argmax(dim=1)
    counts = torch.bincount(assign, minlength=C_next.shape[0])
    dead_mask = (counts == 0)
    num_dead = int(dead_mask.sum().item())

    if num_dead > 0:
        best_scores = torch.addmm(-c_half, X, C_next.T).max(dim=1).values
        x_sq = (X * X).sum(dim=1)
        residuals = torch.clamp(x_sq - 2.0 * best_scores, min=0.0)
        _, worst_pts = torch.topk(residuals, k=min(num_dead, X.shape[0]), largest=True)
        dead_indices = torch.where(dead_mask)[0]
        C_next = C_next.clone()
        for i, d_idx in enumerate(dead_indices[:len(worst_pts)]):
            C_next[d_idx] = X[worst_pts[i]]
    return C_next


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
def build_v11_tree_buckets(W: torch.Tensor, depth: int, k_coarse: int = 16, slack: float = 1.10, sub_n: int = 16384):
    V, _ = W.shape
    M = 1 << depth
    k_c = min(k_coarse, max(2, M // 4))
    S_bucket = math.ceil(slack * V / M)

    use_g = (V >= sub_n) and (W.device.type == "cuda")
    C_coarse = run_engine_v11_triton(W, k=k_c, sub_n=min(sub_n, V), half_x=True, use_graph=use_g)
    c_half = 0.5 * (C_coarse * C_coarse).sum(dim=1)
    coarse_assign = torch.argmax(torch.addmm(-c_half, W.float(), C_coarse.T), dim=1)
    counts = torch.bincount(coarse_assign, minlength=k_c).cpu().tolist()

    while True:
        m_alloc = [math.ceil(c / S_bucket) if c > 0 else 0 for c in counts]
        if sum(m_alloc) <= M:
            break
        S_bucket = math.ceil(S_bucket * 1.05)

    rem = M - sum(m_alloc)
    while rem > 0:
        best_c = max((c for c in range(k_c) if counts[c] > 0), key=lambda c: counts[c] / m_alloc[c])
        m_alloc[best_c] += 1
        rem -= 1

    buckets = []
    for c in range(k_c):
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

# =====================================================================
# 3. Dense & Static-Capacity Per-Token MoE Layers
# =====================================================================

class DenseMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor):
        return self.c_proj(self.gelu(self.c_fc(x))), None


def _static_bmm_moe_dispatch(
    x_flat: torch.Tensor,
    top_w: torch.Tensor,
    top_e: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    num_experts: int,
    cap_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-sync, torch.compile-friendly static-capacity MoE dispatch:
      1. Sort (N * top_k) token-expert pairs by expert id
      2. Compute within-expert slot via (arange - offsets[sorted_e])
      3. Scatter into [E * C_exp + 1, D] (extra scratch row prevents slot-collision overwrite)
      4. Single batched torch.bmm for up + down projections
      5. Weighted index_add back to [N, D]
    Returns (out_flat, counts).
    """
    N, D = x_flat.shape
    E = num_experts
    top_k = top_e.shape[1]
    M = N * top_k
    C_exp = max(1, math.ceil(cap_factor * M / E))

    flat_e = top_e.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, device=x_flat.device).unsqueeze(1).expand(N, top_k).reshape(-1)

    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]

    counts = torch.bincount(sorted_e, minlength=E)
    offsets = counts.cumsum(0) - counts
    pos_in_expert = torch.arange(M, device=x_flat.device) - offsets[sorted_e]

    valid = pos_in_expert < C_exp
    buf_idx = torch.where(valid, sorted_e * C_exp + pos_in_expert, E * C_exp)

    # Zero out dropped tokens before index_add_ so scratch row E*C_exp stays clean
    valid_f = valid.to(x_flat.dtype).unsqueeze(-1)
    x_buf = x_flat.new_zeros((E * C_exp + 1, D))
    x_buf.index_add_(0, buf_idx, x_flat[sorted_tok] * valid_f)
    x_in = x_buf[:-1].view(E, C_exp, D)

    h_exp = F.gelu(torch.bmm(x_in, w_up))
    y_exp = torch.bmm(h_exp, w_down)

    y_buf = torch.cat([y_exp.reshape(E * C_exp, D), y_exp.new_zeros((1, D))], dim=0)
    dispatch_w = sorted_w * valid.to(sorted_w.dtype)
    y_gathered = (y_buf[buf_idx] * dispatch_w.unsqueeze(-1)).to(x_flat.dtype)

    out_flat = x_flat.new_zeros((N, D)).index_add(0, sorted_tok, y_gathered)
    return out_flat, counts


class StandardMoEMLP(nn.Module):
    """
    Standard Token-Choice Top-k MoE (with optional always-on heavy/shared core).
    Uses static-capacity batched GEMM (torch.bmm) + Switch load-balancing aux loss.
    """
    def __init__(self, config: Config):
        super().__init__()
        D = config.n_embd
        self.dim = D
        self.heavy_dim = config.heavy_dim
        self.E = config.num_experts
        self.top_k = min(config.top_k, self.E)
        self.cap_factor = config.cap_factor
        self.aux_loss_coef = config.aux_loss_coef

        tail_dim = config.hidden_dim - self.heavy_dim
        assert tail_dim > 0 and tail_dim % self.E == 0, (
            f"hidden_dim - heavy_dim ({tail_dim}) must be divisible by num_experts ({self.E})"
        )
        self.expert_dim = tail_dim // self.E

        if self.heavy_dim > 0:
            self.heavy_fc = nn.Linear(D, self.heavy_dim, bias=config.bias)
            self.heavy_proj = nn.Linear(self.heavy_dim, D, bias=config.bias)

        self.gate = nn.Linear(D, self.E, bias=False)
        self.w_up = nn.Parameter(torch.randn(self.E, D, self.expert_dim) * 0.02)
        self.w_down = nn.Parameter(torch.randn(self.E, self.expert_dim, D) * 0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        probs = F.softmax(self.gate(x_flat).float(), dim=-1)
        top_w, top_e = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        out_tail, counts = _static_bmm_moe_dispatch(
            x_flat, top_w, top_e, self.w_up, self.w_down, self.E, self.cap_factor
        )

        if self.heavy_dim > 0:
            out_heavy = self.heavy_proj(F.gelu(self.heavy_fc(x_flat)))
            out = (out_heavy + out_tail).view(B, T, D)
        else:
            out = out_tail.view(B, T, D)

        aux_loss = None
        if self.training and self.aux_loss_coef > 0.0:
            f_i = counts.float() / float(N * self.top_k)
            P_i = probs.mean(dim=0)
            aux_loss = self.aux_loss_coef * float(self.E) * (f_i * P_i).sum()

        return out, aux_loss


class V11ProtoMoEMLP(nn.Module):
    """
    Shared-Core + Prototype-Clustered MoE:
      - Router centroids track expert neuron prototypes via fast warm reprojection + gated v11.
      - Experts stay contiguous [E, D, d_exp]; only the routing centroids re-sync & revive dead experts.
    """
    def __init__(self, config: Config):
        super().__init__()
        D = config.n_embd
        self.dim = D
        self.heavy_dim = config.heavy_dim
        self.E = config.num_experts
        self.top_k = min(config.top_k, self.E)
        self.cap_factor = config.cap_factor
        self.aux_loss_coef = config.aux_loss_coef
        self.voronoi_router = config.voronoi_router

        tail_dim = config.hidden_dim - self.heavy_dim
        assert tail_dim > 0 and tail_dim % self.E == 0
        self.expert_dim = tail_dim // self.E

        if self.heavy_dim > 0:
            self.heavy_fc = nn.Linear(D, self.heavy_dim, bias=config.bias)
            self.heavy_proj = nn.Linear(self.heavy_dim, D, bias=config.bias)

        self.w_up = nn.Parameter(torch.randn(self.E, D, self.expert_dim) * 0.02)
        self.w_down = nn.Parameter(torch.randn(self.E, self.expert_dim, D) * 0.02)
        self.router_scale = nn.Parameter(torch.tensor(1.0))

        self.register_buffer("centroids", torch.zeros(self.E, D))
        self.register_buffer("is_initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def refresh_clusters(self, use_v11: bool = False, optimizer: torch.optim.Optimizer | None = None):
        # Expert key vectors: [E * expert_dim, D]
        vectors = self.w_up.detach().transpose(1, 2).reshape(-1, self.dim).float()
        n_vec = vectors.shape[0]

        if not self.is_initialized or self.centroids.norm() < 1e-6:
            C_init = run_engine_v11_triton(vectors, k=self.E, sub_n=n_vec, half_x=True, use_graph=False)
            C_next = _reproject_with_revival(vectors, C_init, sub_n=n_vec)
            self.centroids.copy_(C_next)
            self.is_initialized.fill_(True)
            return

        C_reproj = _reproject_with_revival(vectors, self.centroids, sub_n=n_vec)
        c_half = 0.5 * (C_reproj * C_reproj).sum(dim=1)
        counts = torch.bincount(torch.addmm(-c_half, vectors, C_reproj.T).argmax(dim=1), minlength=self.E)
        has_dead = bool((counts == 0).any().item())

        if use_v11 or has_dead:
            C_v11 = run_engine_v11_triton(vectors, k=self.E, sub_n=n_vec, half_x=True, use_graph=False)
            C_v11_aligned = _hungarian_align(C_reproj, C_v11)
            C_v11_polished = _reproject_with_revival(vectors, C_v11_aligned, sub_n=n_vec)
            if has_dead or (_quant_mse(vectors, C_v11_polished) < 0.98 * _quant_mse(vectors, C_reproj)):
                C_reproj = C_v11_polished

        self.centroids.copy_(C_reproj)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        c_mat = self.centroids.to(x_flat.dtype)
        logits = F.linear(x_flat, c_mat).float()
        if self.voronoi_router:
            logits = logits - 0.5 * (c_mat.float() * c_mat.float()).sum(dim=1)
        logits = logits * self.router_scale.float()

        probs = F.softmax(logits, dim=-1)
        top_w, top_e = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        out_tail, counts = _static_bmm_moe_dispatch(
            x_flat, top_w, top_e, self.w_up, self.w_down, self.E, self.cap_factor
        )

        if self.heavy_dim > 0:
            out_heavy = self.heavy_proj(F.gelu(self.heavy_fc(x_flat)))
            out = (out_heavy + out_tail).view(B, T, D)
        else:
            out = out_tail.view(B, T, D)

        aux_loss = None
        if self.training and self.aux_loss_coef > 0.0:
            f_i = counts.float() / float(N * self.top_k)
            P_i = probs.mean(dim=0)
            aux_loss = self.aux_loss_coef * float(self.E) * (f_i * P_i).sum()

        return out, aux_loss


class V11NeuronMoEMLP(nn.Module):
    """
    Fine-Grained Neuron-Clustered MoE (linbench upgraded):
      - Groups tail neurons into E balanced clusters via v11 + warm reproject + confidence-ranked bin packing.
      - Re-packs w_up / w_down AND AdamW momentum buffers on refresh so forward() uses zero-gather torch.bmm.
      - Per-token Top-k routing instead of chunk-level max pooling.
    """
    def __init__(self, config: Config):
        super().__init__()
        D = config.n_embd
        self.dim = D
        self.heavy_dim = config.heavy_dim
        self.E = config.num_experts
        self.top_k = min(config.top_k, self.E)
        self.cap_factor = config.cap_factor
        self.aux_loss_coef = config.aux_loss_coef
        self.voronoi_router = config.voronoi_router

        self.tail_dim = config.hidden_dim - self.heavy_dim
        assert self.tail_dim > 0 and self.tail_dim % self.E == 0
        self.bucket_size = self.tail_dim // self.E

        if self.heavy_dim > 0:
            self.heavy_fc = nn.Linear(D, self.heavy_dim, bias=config.bias)
            self.heavy_proj = nn.Linear(self.heavy_dim, D, bias=config.bias)

        self.w_up = nn.Parameter(torch.randn(self.E, D, self.bucket_size) * 0.02)
        self.w_down = nn.Parameter(torch.randn(self.E, self.bucket_size, D) * 0.02)
        self.router_scale = nn.Parameter(torch.tensor(1.0))

        self.register_buffer("centroids", torch.zeros(self.E, D))
        self.register_buffer("is_initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def refresh_clusters(self, use_v11: bool = False, optimizer: torch.optim.Optimizer | None = None):
        # Current neuron vectors: [tail_dim, D]
        vectors = self.w_up.detach().transpose(1, 2).reshape(self.tail_dim, self.dim).float()
        n_vec = vectors.shape[0]

        if not self.is_initialized or self.centroids.norm() < 1e-6:
            C_init = run_engine_v11_triton(vectors, k=self.E, sub_n=n_vec, half_x=True, use_graph=False)
            C_next = _reproject_with_revival(vectors, C_init, sub_n=n_vec)
            self.centroids.copy_(C_next)
            self.is_initialized.fill_(True)
        else:
            C_reproj = _reproject_with_revival(vectors, self.centroids, sub_n=n_vec)
            c_half_r = 0.5 * (C_reproj * C_reproj).sum(dim=1)
            counts_r = torch.bincount(torch.addmm(-c_half_r, vectors, C_reproj.T).argmax(dim=1), minlength=self.E)
            has_dead = bool((counts_r == 0).any().item())

            if use_v11 or has_dead:
                C_v11 = run_engine_v11_triton(vectors, k=self.E, sub_n=n_vec, half_x=True, use_graph=False)
                C_v11_aligned = _hungarian_align(C_reproj, C_v11)
                C_v11_polished = _reproject_with_revival(vectors, C_v11_aligned, sub_n=n_vec)
                if has_dead or (_quant_mse(vectors, C_v11_polished) < 0.98 * _quant_mse(vectors, C_reproj)):
                    C_reproj = C_v11_polished

            self.centroids.copy_(C_reproj)

        # Confidence-ranked balanced bin packing (exact bucket_size per expert)
        c_half = 0.5 * (self.centroids * self.centroids).sum(dim=1)
        scores = torch.addmm(-c_half, vectors, self.centroids.T)

        top2 = torch.topk(scores, k=2, dim=1).values
        neuron_order = torch.argsort(top2[:, 0] - top2[:, 1], descending=True).tolist()
        best_c = torch.argmax(scores, dim=1)

        bins = [[] for _ in range(self.E)]
        full = set()
        unassigned = []
        for n_idx in neuron_order:
            c = best_c[n_idx].item()
            if len(bins[c]) < self.bucket_size:
                bins[c].append(n_idx)
                if len(bins[c]) == self.bucket_size:
                    full.add(c)
            else:
                unassigned.append(n_idx)

        if unassigned:
            scores_cpu = scores.cpu()
            for n_idx in unassigned:
                for alt in torch.argsort(scores_cpu[n_idx], descending=True).tolist():
                    if alt not in full:
                        bins[alt].append(n_idx)
                        if len(bins[alt]) == self.bucket_size:
                            full.add(alt)
                        break

        perm = torch.tensor([idx for b in bins for idx in b], device=vectors.device, dtype=torch.long)

        def _permute_up(t: torch.Tensor) -> torch.Tensor:
            return (
                t.transpose(1, 2)
                .reshape(self.tail_dim, self.dim)[perm]
                .view(self.E, self.bucket_size, self.dim)
                .transpose(1, 2)
                .contiguous()
            )

        def _permute_down(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(self.tail_dim, self.dim)[perm].view(self.E, self.bucket_size, self.dim).contiguous()

        self.w_up.data.copy_(_permute_up(self.w_up.data))
        self.w_down.data.copy_(_permute_down(self.w_down.data))

        if optimizer is not None:
            for p, fn in ((self.w_up, _permute_up), (self.w_down, _permute_down)):
                st = optimizer.state.get(p)
                if st:
                    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if key in st and isinstance(st[key], torch.Tensor):
                            st[key].copy_(fn(st[key]))

        # Keep centroids synced to exact cluster means after packing
        packed_means = self.w_up.detach().float().mean(dim=2)  # [E, D]
        self.centroids.copy_(packed_means)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        c_mat = self.centroids.to(x_flat.dtype)
        logits = F.linear(x_flat, c_mat).float()
        if self.voronoi_router:
            logits = logits - 0.5 * (c_mat.float() * c_mat.float()).sum(dim=1)
        logits = logits * self.router_scale.float()

        probs = F.softmax(logits, dim=-1)
        top_w, top_e = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        out_tail, counts = _static_bmm_moe_dispatch(
            x_flat, top_w, top_e, self.w_up, self.w_down, self.E, self.cap_factor
        )

        if self.heavy_dim > 0:
            out_heavy = self.heavy_proj(F.gelu(self.heavy_fc(x_flat)))
            out = (out_heavy + out_tail).view(B, T, D)
        else:
            out = out_tail.view(B, T, D)

        aux_loss = None
        if self.training and self.aux_loss_coef > 0.0:
            f_i = counts.float() / float(N * self.top_k)
            P_i = probs.mean(dim=0)
            aux_loss = self.aux_loss_coef * float(self.E) * (f_i * P_i).sum()

        return out, aux_loss

# =====================================================================
# 4. Backbone & Head Losses (including Apple CCE)
# =====================================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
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

        if config.mlp_type == "dense_base":
            self.mlp = DenseMLP(config.n_embd, hidden=config.hidden_dim, bias=config.bias)
        elif config.mlp_type == "std_moe":
            self.mlp = StandardMoEMLP(config)
        elif config.mlp_type == "v11_proto_moe":
            self.mlp = V11ProtoMoEMLP(config)
        elif config.mlp_type == "v11_neuron_moe":
            self.mlp = V11NeuronMoEMLP(config)
        else:
            raise ValueError(f"Unknown mlp_type: {config.mlp_type}")

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln_1(x))
        mlp_out, aux = self.mlp(self.ln_2(x))
        return x + mlp_out, aux


@torch.compiler.disable
def _apple_cce_call(h_flat: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, impl: str, dtype: torch.dtype) -> torch.Tensor:
    return linear_cross_entropy(
        h_flat.to(dtype),
        weight.to(dtype),
        targets,
        reduction="mean",
        shift=False,
        impl=impl,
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

        if config.loss_mode == "zipf_routed":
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
        if hasattr(self, "token_freq"):
            counts = torch.bincount(targets.reshape(-1), minlength=self.token_freq.shape[0]).float()
            self.token_freq.mul_(0.98).add_(counts)

    @torch.no_grad()
    def refresh_all(self, refresh_v11: bool = True, optimizer: torch.optim.Optimizer | None = None):
        for b in self.blocks:
            if hasattr(b.mlp, "refresh_clusters"):
                b.mlp.refresh_clusters(use_v11=refresh_v11, optimizer=optimizer)

        if refresh_v11 and self.cfg.loss_mode == "zipf_routed":
            freq_order = torch.argsort(self.token_freq, descending=True)
            heavy, tail_vocab = freq_order[:self.K_heavy], freq_order[self.K_heavy:]
            lt, lv = build_v11_tree_buckets(
                self.wte.weight[tail_vocab], self.depth,
                k_coarse=self.cfg.v11_k_coarse, slack=self.cfg.v11_slack, sub_n=self.cfg.v11_sub_n
            )
            if lt.shape != self.leaf_tokens.shape:
                self.leaf_tokens = torch.zeros_like(lt)
                self.leaf_valid = torch.zeros_like(lv)
                self._update_zipf_budget(lt.shape[1])
            self.heavy_idx.copy_(heavy)
            self.leaf_tokens.copy_(tail_vocab[lt])
            self.leaf_valid.copy_(lv)

    def _loss_dot_chunked(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        W = self.lm_head.weight
        N = h_flat.shape[0]
        tot = 0.0
        for i in range(0, N, self.cfg.chunk_size):
            hc = h_flat[i:i + self.cfg.chunk_size]
            tc = targets[i:i + self.cfg.chunk_size]
            tot = tot + F.cross_entropy(hc @ W.T, tc, reduction="sum")
        return tot / N

    def _loss_zipf_routed(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        centroids = self.wte.weight
        if centroids.shape[0] <= self.cfg.k_bank:
            return self._loss_dot_chunked(h_flat, targets)

        with torch.no_grad():
            leaf_embs = centroids[self.leaf_tokens] * self.leaf_valid.unsqueeze(-1).to(centroids.dtype)
            leaf_counts = self.leaf_valid.sum(dim=1, keepdim=True).clamp(min=1).to(centroids.dtype)
            leaf_centroids = leaf_embs.sum(dim=1) / leaf_counts

        N = h_flat.shape[0]
        tot = 0.0
        heavy_valid = torch.ones(self.K_heavy, dtype=torch.bool, device=h_flat.device)
        exact_cut = self.K_heavy + self.K_routed

        for i in range(0, N, self.cfg.route_chunk_size):
            h_c = h_flat[i:i + self.cfg.route_chunk_size]
            t_c = targets[i:i + self.cfg.route_chunk_size]
            with torch.no_grad():
                coarse_scores = h_c @ leaf_centroids.T
                sorted_clusters = torch.argsort(F.softmax(coarse_scores.float(), dim=-1).sum(dim=0), descending=True)
                routed_c, unrouted_c = sorted_clusters[:self.P], sorted_clusters[self.P:]
                routed_idx = self.leaf_tokens[routed_c].reshape(-1)
                routed_valid = self.leaf_valid[routed_c].reshape(-1)
                rand_u = torch.randint(0, self.M - self.P, (self.K_tail,), device=h_flat.device)
                rand_s = torch.randint(0, self.S_bucket, (self.K_tail,), device=h_flat.device)
                tail_idx = self.leaf_tokens[unrouted_c[rand_u], rand_s]
                tail_valid = self.leaf_valid[unrouted_c[rand_u], rand_s]
                bank_idx = torch.cat([self.heavy_idx, routed_idx, tail_idx], dim=0)
                bank_valid = torch.cat([heavy_valid, routed_valid, tail_valid], dim=0).unsqueeze(0)
                valid_unrouted = self.leaf_valid[unrouted_c].sum().float().clamp(min=1.0)
                tail_scale = valid_unrouted / float(self.K_tail)

            sub_c, pos_c = centroids[bank_idx], centroids[t_c]
            bank_logits = (h_c @ sub_c.T).float()
            pos_score = (h_c * pos_c).sum(dim=-1).float()
            is_target = (bank_idx.unsqueeze(0) == t_c.unsqueeze(1))
            masked_logits = bank_logits.masked_fill(is_target | (~bank_valid), -1e9)

            overall_max = torch.maximum(pos_score.unsqueeze(1), masked_logits.max(dim=1, keepdim=True).values)
            pos_exp = torch.exp(pos_score.unsqueeze(1) - overall_max)
            exact_exp = torch.exp(masked_logits[:, :exact_cut] - overall_max).sum(dim=1, keepdim=True)
            tail_exp = tail_scale * torch.exp(masked_logits[:, exact_cut:] - overall_max).sum(dim=1, keepdim=True)
            tot = tot + (-pos_score.unsqueeze(1) + overall_max + torch.log(pos_exp + exact_exp + tail_exp)).sum()
        return tot / N

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)

        aux_total = None
        for block in self.blocks:
            x, aux = block(x)
            if aux is not None:
                aux_total = aux if aux_total is None else (aux_total + aux)

        h = self.ln_f(x)
        if targets is None:
            return h, None

        h_flat = h.view(-1, self.cfg.n_embd)
        t_flat = targets.view(-1)

        if self.cfg.loss_mode == "dot_standard":
            ce_loss = F.cross_entropy(F.linear(h_flat, self.lm_head.weight), t_flat)
        elif self.cfg.loss_mode == "dot_chunked":
            ce_loss = self._loss_dot_chunked(h_flat, t_flat)
        elif self.cfg.loss_mode == "apple_cce":
            cce_dt = torch.bfloat16 if self.cfg.cce_dtype == "bfloat16" else torch.float16
            ce_loss = _apple_cce_call(h_flat, self.lm_head.weight, t_flat, self.cfg.cce_impl, cce_dt)
        elif self.cfg.loss_mode == "zipf_routed":
            ce_loss = self._loss_zipf_routed(h_flat, t_flat)
        else:
            raise ValueError(f"Unknown loss_mode: {self.cfg.loss_mode}")

        total_loss = ce_loss if aux_total is None else (ce_loss + aux_total)
        return h, total_loss

# =====================================================================
# 5. Benchmark Orchestration
# =====================================================================

def evaluate_model(raw_model: GPT, val_batches):
    raw_model.eval()
    tot_ce, tot_gen = 0.0, 0.0
    W = raw_model.lm_head.weight
    with torch.no_grad():
        for vx, vy in val_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=raw_model.cfg.use_bf16):
                h, _ = raw_model(vx)
            h_flat = h.view(-1, raw_model.cfg.n_embd).float()
            t_flat = vy.view(-1)
            W_f = W.float()
            n_tok, chunk_loss = h_flat.shape[0], 0.0
            for i in range(0, n_tok, 1024):
                chunk_loss += F.cross_entropy(h_flat[i:i + 1024] @ W_f.T, t_flat[i:i + 1024], reduction="sum").item()
            tot_ce += chunk_loss / n_tok
            tot_gen += F.cross_entropy(h[:, -1, :].float() @ W_f.T, vy[:, -1]).item()
    raw_model.train()
    return tot_ce / len(val_batches), tot_gen / len(val_batches)


def run_benchmarks():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    active = {k: replace(cfg, vocab_size=vocab_size) for k, (enabled, cfg) in EXPERIMENTS.items() if enabled}
    print(f"Device: {BASE_CFG.device} | Vocab: {vocab_size} | Active: {list(active.keys())}")
    val_batches = [get_batch("val", BASE_CFG.block_size) for _ in range(BASE_CFG.eval_iters)]

    if BASE_CFG.device == "cuda":
        zipf_cfgs = [cfg for cfg in active.values() if cfg.loss_mode == "zipf_routed" and vocab_size > cfg.k_bank]
        if zipf_cfgs:
            warmup_dims = sorted(list({(cfg.v11_k_coarse, cfg.n_embd) for cfg in zipf_cfgs}))
            warmup_graphs(warmup_dims, sub_n=min(BASE_CFG.v11_sub_n, vocab_size - BASE_CFG.k_heavy), half_x=True, device=BASE_CFG.device)

    raw_models, models, optimizers, cfgs = {}, {}, {}, {}
    bx_s, by_s = get_batch("train", BASE_CFG.block_size)

    for name, cfg in active.items():
        torch.manual_seed(cfg.seed)
        m = GPT(cfg).to(cfg.device)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.learning_rate)
        m.refresh_all(refresh_v11=True, optimizer=opt)

        raw_models[name] = m
        cfgs[name] = cfg
        optimizers[name] = opt

        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        t0 = time.perf_counter()
        compiled_m = torch.compile(m)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, loss = compiled_m(bx_s, by_s)
            loss.backward()
            opt.zero_grad(set_to_none=True)
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        models[name] = compiled_m
        print(f"  [COMPILED] {name:<20} ({n_params:5.2f}M params) in {(time.perf_counter() - t0):.2f} s")

    col_widths = {n: max(len(n), 16) for n in models.keys()}
    print("=" * 155)
    print(f"{'Step':<6} | " + " | ".join([f"{n:<{col_widths[n]}}" for n in models.keys()]) + " | ms/step")
    print(f"{'':<6} | " + " | ".join([f"{' val_ce    gen':<{col_widths[n]}}" for n in models.keys()]) + " |")
    print("-" * 155)

    interval_timing = {n: 0.0 for n in models.keys()}

    for it in range(BASE_CFG.max_iters):
        bx, by = get_batch("train", BASE_CFG.block_size)
        step = it + 1
        is_eval = (step % BASE_CFG.eval_interval == 0 or step == BASE_CFG.max_iters)

        for rm in raw_models.values():
            rm.track_targets(by)

        do_v11 = (step in BASE_CFG.early_warmup_steps) or (step % BASE_CFG.v11_interval == 0)
        do_reproj = (step % BASE_CFG.reproj_interval == 0)
        if do_v11 or do_reproj:
            for name, rm in raw_models.items():
                rm.refresh_all(refresh_v11=do_v11, optimizer=optimizers[name])

        for name, model in models.items():
            cfg, opt = cfgs[name], optimizers[name]
            lr = get_lr(it, cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, loss = model(bx, by)
            loss.backward()
            opt.step()

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            interval_timing[name] += (time.perf_counter() - t0) * 1000.0

        if is_eval:
            eval_cells, ms_cells = [], []
            for name, rm in raw_models.items():
                v_ce, v_gen = evaluate_model(rm, val_batches)
                eval_cells.append(f"{f'{v_ce:7.4f} {v_gen:7.4f}':<{col_widths[name]}}")
                ms_cells.append(f"{interval_timing[name] / BASE_CFG.eval_interval:5.1f}")
                interval_timing[name] = 0.0
            print(f"{step:<6d} | " + " | ".join(eval_cells) + " | " + " / ".join(ms_cells))


if __name__ == "__main__":
    run_benchmarks()