"""
LinBench: Unified Routing Ablation Suite
Parameterizes:
  - hidden_dim, heavy_dim, rank (rank=0 -> full-rank, rank>0 -> low-rank projection)
  - num_clusters, top_clusters, rand_clusters, chunk_size
  - hungry_bias, hungry_noise, noise scales, etc.
  - Frequent warm Triton reprojection + gated v11 rescue alignment
"""

from dataclasses import dataclass, replace
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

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

    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 256
    bias: bool = False

    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    lr_decay_iters: int = 30000
    max_iters: int = 50000
    eval_interval: int = 1000
    eval_iters: int = 30

    # Alignment Cadence Knobs
    reproj_interval: int = 50          # Frequent warm reprojection for MLPs (~0.6-1.2 ms)
    v11_interval: int = 1000           # Occasional gated v11 check & vocab tree rebuild
    early_warmup_steps: tuple[int, ...] = (25, 100)  # Early v11 steps during rapid initial drift

    # Vocab Head
    loss_mode: str = "zipf_routed"  # "zipf_routed" | "dense"
    k_bank: int = 4096
    k_heavy: int = 1024
    route_chunk_size: int = 512
    v11_k_coarse: int = 16
    v11_slack: float = 1.10
    v11_sub_n: int = 16384
    tree_depth: int = 8

    # MLP Architecture Specs
    mlp_type: str = "dense_base"      # "dense_base" | "clustered_mlp" | "patt_theta"
    hidden_dim: int = 1024            # Total MLP bank width (e.g. 1024, 3328, 4096)
    heavy_dim: int = 256              # Dense neurons/keys always active
    rank: int = 0                     # 0 = Full-Rank; >0 = Low-Rank bottleneck dimension (e.g. 64, 128)
    
    # Routing Knobs
    num_clusters: int = 64
    top_clusters: int = 4
    rand_clusters: int = 2
    chunk_size: int = 128

    # Exploration & Anti-Starvation Knobs
    hungry_bias: bool = False
    hungry_noise: bool = True
    hungry_alpha: float = 0.05
    hungry_noise_scale: float = 0.05
    hungry_grad_std_scale: float = 0.0


BASE_CFG = Config()

EXPERIMENTS = {
    # 1. Exact Reference
    "dense_base": (False, replace(BASE_CFG, mlp_type="dense_base")),

    # 2. Clustered Low-Rank 4k (The fast 32ms variant with rank-64 projection)
    "clustered_hlr_r64": (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=3328, heavy_dim=256, rank=64, num_clusters=64, top_clusters=4, rand_clusters=2, hungry_noise=True)),

    # 4. Full-Rank & Low-Rank Clustered Variants
    "half_rank_smallcore":  (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=64, top_clusters=4, rand_clusters=2, hungry_noise=True)),
    "fr_smallcore":         (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=0,   num_clusters=64, top_clusters=4, rand_clusters=2,  hungry_noise=True)),
    "hr_largecore":         (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=64, top_clusters=10, rand_clusters=2, hungry_noise=True)),
    "hr_largexplr":         (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=64, top_clusters=4, rand_clusters=4, hungry_noise=True)),
    "hr_LC_LX":             (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=64, top_clusters=10, rand_clusters=10, hungry_noise=True)),
    "hr_SC_LX":             (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=64, top_clusters=2, rand_clusters=10, hungry_noise=True)),
    "hr_SC_LX_half_heavy":  (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=128, rank=128, num_clusters=64, top_clusters=2, rand_clusters=10, hungry_noise=True)),
    "double_cluster":       (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=128, top_clusters=4, rand_clusters=20, hungry_noise=True)),
    "quad_cluster":         (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=256, top_clusters=8, rand_clusters=40, hungry_noise=True)),
    "fr_quad_cluster":      (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=0, num_clusters=256, top_clusters=8, rand_clusters=40, hungry_noise=True)),
    "qc_hh":                (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=256, top_clusters=16, rand_clusters=16, hungry_noise=True)),
    "qc_halftopk":          (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=256, top_clusters=4, rand_clusters=20, hungry_noise=True)),
    "fr_lc":                (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=0, num_clusters=64, top_clusters=10, rand_clusters=2, hungry_noise=True)),
    "fr_lc_qc":             (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=0, num_clusters=256, top_clusters=40, rand_clusters=8, hungry_noise=True)),
    "fr_qc_hh":             (False, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=0, num_clusters=256, top_clusters=16, rand_clusters=16, hungry_noise=True)),
    "hr_lc_qc":             (True, replace(BASE_CFG, mlp_type="clustered_mlp", hidden_dim=4096, heavy_dim=256, rank=128, num_clusters=256, top_clusters=40, rand_clusters=8, hungry_noise=True)),

    # 5. Tokenformer Pattention 4k
    "patt_theta_4k": (False, replace(BASE_CFG, mlp_type="patt_theta", hidden_dim=4096, heavy_dim=128, num_clusters=64, top_clusters=4, rand_clusters=2, hungry_noise=True)),
}

decode, vocab_size = utils.get_meta(BASE_CFG.dataset, always_byte=False)
get_batch = utils.get_get_batch(BASE_CFG.block_size, BASE_CFG.batch_size, BASE_CFG.dataset, BASE_CFG.device)


def get_lr(it: int, cfg: Config) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    decay = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (cfg.learning_rate - cfg.min_lr)

# =====================================================================
# 2. Alignment Utilities (Hungarian, Quant MSE & Safe Reproject)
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
    
    # Check for dead clusters before bucket allocation
    c_half = 0.5 * (C_next * C_next).sum(dim=1)
    assign = torch.addmm(-c_half, X, C_next.T).argmax(dim=1)
    counts = torch.bincount(assign, minlength=C_next.shape[0])
    dead_mask = (counts == 0)
    num_dead = int(dead_mask.sum().item())
    
    # Automatic revival: re-seed at worst residual error points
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

# =====================================================================
# 3. Tree Bucketing for Vocab Head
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
# 4. Unified MLPs & Routing Engine
# =====================================================================

class HungryBackwardNoiseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale_tensor: torch.Tensor, grad_std_scale: float):
        ctx.save_for_backward(scale_tensor)
        ctx.grad_std_scale = grad_std_scale
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (scale_tensor,) = ctx.saved_tensors
        noise = torch.randn_like(grad_output) * scale_tensor
        if ctx.grad_std_scale > 0.0:
            g_std = grad_output.std().clamp(min=1e-8)
            noise = noise + torch.randn_like(grad_output) * (g_std * ctx.grad_std_scale)
        return grad_output + noise, None, None


class HungryBackwardNoise(nn.Module):
    def __init__(self, noise_scale: float = 0.05, grad_std_scale: float = 0.0, ema_decay: float = 0.98):
        super().__init__()
        self.noise_scale = noise_scale
        self.grad_std_scale = grad_std_scale
        self.ema_decay = ema_decay
        self.register_buffer("act_sum_ema", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.noise_scale <= 0.0:
            return x
        with torch.no_grad():
            curr_sum = x.detach().abs().sum()
            self.act_sum_ema.mul_(self.ema_decay).add_(curr_sum * (1.0 - self.ema_decay))
        scale = self.noise_scale / (1.0 + self.act_sum_ema)
        return HungryBackwardNoiseFn.apply(x, scale, self.grad_std_scale)


def tokenformer_theta(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    n = scores.shape[dim]
    l2 = torch.linalg.norm(scores, ord=2, dim=dim, keepdim=True).clamp(min=1e-8)
    return F.gelu(scores * math.sqrt(n) / l2)


class DenseMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class ClusteredMLP(nn.Module):
    """
    Unified Clustered MLP:
      - Initial step 0: Cold Engine v11.
      - Periodic steps (50, 100...): Warm Triton Reprojection (preserves cluster IDs, 0 ms loss spike).
      - Periodic v11 check (1000): Gated adoption + Hungarian alignment rescue.
    """
    def __init__(self, config: Config):
        super().__init__()
        dim = config.n_embd
        self.dim = dim
        self.heavy_dim = config.heavy_dim
        self.tail_dim = config.hidden_dim - config.heavy_dim
        self.rank = config.rank
        self.num_clusters = config.num_clusters
        self.top_clusters = config.top_clusters
        self.rand_clusters = config.rand_clusters
        self.chunk_size = config.chunk_size
        self.bucket_size = self.tail_dim // config.num_clusters

        self.hungry_bias = config.hungry_bias
        self.hungry_alpha = config.hungry_alpha
        self.hungry_bkw = HungryBackwardNoise(
            noise_scale=config.hungry_noise_scale if config.hungry_noise else 0.0,
            grad_std_scale=config.hungry_grad_std_scale
        )

        # 1. Full-rank Heavy Core
        self.heavy_weight = nn.Parameter(torch.randn(self.heavy_dim, dim) * 0.02)
        self.c_proj_heavy = nn.Parameter(torch.randn(dim, self.heavy_dim) * 0.02)

        # 2. Tail Core (Rank-Parameterized)
        feat_dim = self.rank if self.rank > 0 else dim
        if self.rank > 0:
            self.tail_v = nn.Parameter(torch.randn(self.rank, dim) * 0.02)
            self.tail_u = nn.Parameter(torch.randn(self.tail_dim, self.rank) * 0.02)
        else:
            self.tail_fc = nn.Parameter(torch.randn(self.tail_dim, dim) * 0.02)
        self.c_proj_tail = nn.Parameter(torch.randn(self.tail_dim, dim) * 0.02)

        self.register_buffer(
            "leaf_tokens", 
            torch.arange(self.tail_dim, dtype=torch.long).view(self.num_clusters, self.bucket_size)
        )
        self.register_buffer("cluster_usage", torch.zeros(self.num_clusters))
        self.register_buffer("centroids", torch.zeros(self.num_clusters, feat_dim))
        self.register_buffer("is_initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def refresh_clusters(self, use_v11: bool = False):
        vectors = (self.tail_u if self.rank > 0 else self.tail_fc).float()
        n_vec = vectors.shape[0]

        # 1. Step 0 Cold Initialization
        if not self.is_initialized or self.centroids.norm() < 1e-6:
            C_init = run_engine_v11_triton(vectors, k=self.num_clusters, sub_n=n_vec, half_x=True, use_graph=False)
            C_next = _reproject_with_revival(vectors, C_init, sub_n=n_vec)
            self.centroids.copy_(C_next)
            self.is_initialized.fill_(True)
        else:
            # 2. Warm Reprojection (~0.6 ms, zero ID scrambling)
            C_reproj = _reproject_with_revival(vectors, self.centroids, sub_n=n_vec)

            c_half_r = 0.5 * (C_reproj * C_reproj).sum(dim=1)
            assign_r = torch.addmm(-c_half_r, vectors, C_reproj.T).argmax(dim=1)
            counts_r = torch.bincount(assign_r, minlength=self.num_clusters)
            has_dead = bool((counts_r == 0).any().item())

            # 3. Gated v11 Check / Rescue (runs on v11_interval or if a cluster is dead)
            if use_v11 or has_dead:
                C_v11 = run_engine_v11_triton(vectors, k=self.num_clusters, sub_n=n_vec, half_x=True, use_graph=False)
                C_v11_aligned = _hungarian_align(C_reproj, C_v11)
                C_v11_polished = _reproject_with_revival(vectors, C_v11_aligned, sub_n=n_vec)

                mse_reproj = _quant_mse(vectors, C_reproj)
                mse_v11 = _quant_mse(vectors, C_v11_polished)

                # Gate: adopt v11 only if rescuing dead clusters OR if v11 is strictly better
                if has_dead or (mse_v11 < 0.98 * mse_reproj):
                    C_reproj = C_v11_polished

            self.centroids.copy_(C_reproj)

        # 4. Confidence-Ranked Balanced Assignment (Guarantees exact bucket_size without spilling into alt=0)
        c_half = 0.5 * (self.centroids * self.centroids).sum(dim=1)
        scores = torch.addmm(-c_half, vectors, self.centroids.T)

        top2 = torch.topk(scores, k=2, dim=1).values
        confidence = top2[:, 0] - top2[:, 1]
        neuron_order = torch.argsort(confidence, descending=True).tolist()
        best_c = torch.argmax(scores, dim=1)

        bins = [[] for _ in range(self.num_clusters)]
        full = set()
        unassigned = []

        # Pass 1: Confident neurons get their primary choice
        for n_idx in neuron_order:
            c = best_c[n_idx].item()
            if len(bins[c]) < self.bucket_size:
                bins[c].append(n_idx)
                if len(bins[c]) == self.bucket_size:
                    full.add(c)
            else:
                unassigned.append(n_idx)

        # Pass 2: Overflow neurons fill their next highest scoring non-full cluster
        if unassigned:
            for n_idx in unassigned:
                c_rank = torch.argsort(scores[n_idx], descending=True).tolist()
                for alt in c_rank:
                    if alt not in full:
                        bins[alt].append(n_idx)
                        if len(bins[alt]) == self.bucket_size:
                            full.add(alt)
                        break

        for m, b in enumerate(bins):
            if len(b) == self.bucket_size:
                self.leaf_tokens[m].copy_(torch.tensor(b, device=vectors.device, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        if self.rank > 0:
            hz = F.linear(x_flat, torch.cat([self.heavy_weight, self.tail_v], dim=0))
            y_heavy, z = hz.split([self.heavy_dim, self.rank], dim=-1)
            work_repr = z
            feat_dim = self.rank
        else:
            y_heavy = F.linear(x_flat, self.heavy_weight)
            work_repr = x_flat
            feat_dim = D
        out_heavy = F.linear(F.gelu(y_heavy), self.c_proj_heavy)

        # Chunking Setup
        if N <= self.chunk_size:
            G, C_sz, pad_n, rep_work = 1, N, 0, work_repr
        else:
            rem = N % self.chunk_size
            pad_n = (self.chunk_size - rem) if rem != 0 else 0
            rep_work = F.pad(work_repr, (0, 0, 0, pad_n)) if pad_n > 0 else work_repr
            C_sz = self.chunk_size
            G = rep_work.shape[0] // C_sz

        # Coarse Cluster Routing
        with torch.no_grad():
            weights_bank = self.tail_u if self.rank > 0 else self.tail_fc
            centroids = weights_bank[self.leaf_tokens].mean(dim=1)
            coarse = (rep_work @ centroids.T).view(G, C_sz, self.num_clusters)
            if pad_n > 0:
                coarse[-1, -pad_n:, :] = -1e9
            heat = coarse.max(dim=1).values

            if self.training and self.hungry_bias:
                heat = heat - self.hungry_alpha * self.cluster_usage.unsqueeze(0)

            if self.training and self.rand_clusters > 0:
                sorted_c = torch.argsort(heat, dim=-1, descending=True)
                top_c = sorted_c[:, :self.top_clusters]
                unrouted_c = sorted_c[:, self.top_clusters:]
                rand_idx = torch.randint(0, unrouted_c.shape[1], (G, self.rand_clusters), device=heat.device)
                tail_c = torch.gather(unrouted_c, 1, rand_idx)
                active_c = torch.cat([top_c, tail_c], dim=-1)
            else:
                k_eval = self.top_clusters + self.rand_clusters
                active_c = torch.topk(heat, k=k_eval, dim=-1).indices

            bank_idx = self.leaf_tokens[active_c].reshape(G, -1)

            if self.training:
                ones = torch.ones_like(active_c, dtype=torch.float32)
                usage_accum = torch.zeros_like(self.cluster_usage)
                usage_accum.scatter_add_(0, active_c.reshape(-1), ones.reshape(-1))
                self.cluster_usage.mul_(0.98).add_(usage_accum / float(G))

        # Tail GEMM Execution
        W_sub = weights_bank[bank_idx]
        P_sub = self.c_proj_tail[bank_idx]
        act_tail = F.gelu(torch.bmm(rep_work.view(G, C_sz, feat_dim), W_sub.transpose(1, 2)))
        act_tail = self.hungry_bkw(act_tail)
        out_tail = torch.bmm(act_tail, P_sub).reshape(-1, D)

        if pad_n > 0:
            out_tail = out_tail[:N]

        return (out_heavy + out_tail).view(B, T, D)


class ClusteredThetaPattMLP(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        dim = config.n_embd
        self.dim = dim
        self.num_tokens = config.hidden_dim
        self.k_heavy = config.heavy_dim
        self.num_clusters = config.num_clusters
        self.top_clusters = config.top_clusters
        self.rand_clusters = config.rand_clusters
        self.chunk_size = config.chunk_size
        self.bucket_size = (self.num_tokens - self.k_heavy) // config.num_clusters

        self.hungry_bias = config.hungry_bias
        self.hungry_alpha = config.hungry_alpha
        self.hungry_bkw = HungryBackwardNoise(
            noise_scale=config.hungry_noise_scale if config.hungry_noise else 0.0,
            grad_std_scale=config.hungry_grad_std_scale
        )

        self.key_tokens = nn.Parameter(torch.randn(self.num_tokens, dim) * 0.02)
        self.val_tokens = nn.Parameter(torch.randn(self.num_tokens, dim) * 0.02)

        self.register_buffer("token_usage", torch.zeros(self.num_tokens))
        self.register_buffer("cluster_usage", torch.zeros(self.num_clusters))
        self.register_buffer("heavy_idx", torch.arange(self.k_heavy, dtype=torch.long))
        self.register_buffer(
            "leaf_tokens", 
            torch.arange(self.k_heavy, self.num_tokens, dtype=torch.long).view(self.num_clusters, self.bucket_size)
        )
        self.register_buffer("centroids", torch.zeros(self.num_clusters, dim))
        self.register_buffer("is_initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def refresh_clusters(self, use_v11: bool = False):
        order = torch.argsort(self.token_usage, descending=True)
        heavy, tail = order[:self.k_heavy], order[self.k_heavy:]
        self.heavy_idx.copy_(heavy)

        K_tail = self.key_tokens[tail].float()
        n_vec = K_tail.shape[0]

        if not self.is_initialized or self.centroids.norm() < 1e-6:
            C_init = run_engine_v11_triton(K_tail, k=self.num_clusters, sub_n=n_vec, half_x=True, use_graph=False)
            C_next = _reproject_with_revival(K_tail, C_init, sub_n=n_vec)
            self.centroids.copy_(C_next)
            self.is_initialized.fill_(True)
        else:
            C_reproj = _reproject_with_revival(K_tail, self.centroids, sub_n=n_vec)
            c_half_r = 0.5 * (C_reproj * C_reproj).sum(dim=1)
            assign_r = torch.addmm(-c_half_r, K_tail, C_reproj.T).argmax(dim=1)
            counts_r = torch.bincount(assign_r, minlength=self.num_clusters)
            has_dead = bool((counts_r == 0).any().item())

            if use_v11 or has_dead:
                C_v11 = run_engine_v11_triton(K_tail, k=self.num_clusters, sub_n=n_vec, half_x=True, use_graph=False)
                C_v11_aligned = _hungarian_align(C_reproj, C_v11)
                C_v11_polished = _reproject_with_revival(K_tail, C_v11_aligned, sub_n=n_vec)

                mse_reproj = _quant_mse(K_tail, C_reproj)
                mse_v11 = _quant_mse(K_tail, C_v11_polished)
                if has_dead or (mse_v11 < 0.98 * mse_reproj):
                    C_reproj = C_v11_polished

            self.centroids.copy_(C_reproj)

        # Confidence-ranked allocation for attention key tokens
        c_half = 0.5 * (self.centroids * self.centroids).sum(dim=1)
        scores = torch.addmm(-c_half, K_tail, self.centroids.T)

        top2 = torch.topk(scores, k=2, dim=1).values
        token_order = torch.argsort(top2[:, 0] - top2[:, 1], descending=True).tolist()
        best_c = torch.argmax(scores, dim=1)

        bins = [[] for _ in range(self.num_clusters)]
        full = set()
        unassigned = []

        for local_idx in token_order:
            c = best_c[local_idx].item()
            if len(bins[c]) < self.bucket_size:
                bins[c].append(local_idx)
                if len(bins[c]) == self.bucket_size:
                    full.add(c)
            else:
                unassigned.append(local_idx)

        if unassigned:
            for local_idx in unassigned:
                c_rank = torch.argsort(scores[local_idx], descending=True).tolist()
                for alt in c_rank:
                    if alt not in full:
                        bins[alt].append(local_idx)
                        if len(bins[alt]) == self.bucket_size:
                            full.add(alt)
                        break

        for m, b in enumerate(bins):
            if len(b) == self.bucket_size:
                self.leaf_tokens[m].copy_(tail[torch.tensor(b, device=self.key_tokens.device)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        if N <= self.chunk_size:
            G, C_sz, pad_n, x_work = 1, N, 0, x_flat
        else:
            rem = N % self.chunk_size
            pad_n = (self.chunk_size - rem) if rem != 0 else 0
            x_work = F.pad(x_flat, (0, 0, 0, pad_n)) if pad_n > 0 else x_flat
            C_sz = self.chunk_size
            G = x_work.shape[0] // C_sz

        with torch.no_grad():
            centroids = self.key_tokens[self.leaf_tokens].mean(dim=1)
            coarse = (x_work @ centroids.T).view(G, C_sz, self.num_clusters)
            if pad_n > 0:
                coarse[-1, -pad_n:, :] = -1e9
            heat = coarse.max(dim=1).values

            if self.training and self.hungry_bias:
                heat = heat - self.hungry_alpha * self.cluster_usage.unsqueeze(0)

            if self.training and self.rand_clusters > 0:
                sorted_c = torch.argsort(heat, dim=-1, descending=True)
                top_c = sorted_c[:, :self.top_clusters]
                unrouted_c = sorted_c[:, self.top_clusters:]
                rand_idx = torch.randint(0, unrouted_c.shape[1], (G, self.rand_clusters), device=heat.device)
                tail_c = torch.gather(unrouted_c, 1, rand_idx)
                active_c = torch.cat([top_c, tail_c], dim=-1)
            else:
                k_eval = self.top_clusters + self.rand_clusters
                active_c = torch.topk(heat, k=k_eval, dim=-1).indices

            routed_idx = self.leaf_tokens[active_c].reshape(G, -1)
            bank_idx = torch.cat([self.heavy_idx.unsqueeze(0).expand(G, -1), routed_idx], dim=-1)

            if self.training:
                ones = torch.ones_like(active_c, dtype=torch.float32)
                usage_accum = torch.zeros_like(self.cluster_usage)
                usage_accum.scatter_add_(0, active_c.reshape(-1), ones.reshape(-1))
                self.cluster_usage.mul_(0.98).add_(usage_accum / float(G))

        K_sub = self.key_tokens[bank_idx]
        V_sub = self.val_tokens[bank_idx]
        act = tokenformer_theta(torch.bmm(x_work.view(G, C_sz, D), K_sub.transpose(1, 2)), dim=-1)
        act = self.hungry_bkw(act)
        out = torch.bmm(act, V_sub).reshape(-1, D)

        if pad_n > 0:
            out = out[:N]

        if self.training:
            with torch.no_grad():
                act_u = act.clone() if pad_n > 0 else act
                if pad_n > 0:
                    act_u[-1, -pad_n:, :] = 0.0
                usage_accum = torch.zeros_like(self.token_usage)
                usage_accum.scatter_add_(0, bank_idx.reshape(-1), act_u.abs().sum(dim=1).reshape(-1))
                self.token_usage.mul_(0.98).add_(usage_accum / float(N))

        return out.view(B, T, D)

# =====================================================================
# 5. Backbone Architecture & Routing Loss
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
        elif config.mlp_type == "clustered_mlp":
            self.mlp = ClusteredMLP(config)
        elif config.mlp_type == "patt_theta":
            self.mlp = ClusteredThetaPattMLP(config)
        else:
            raise ValueError(f"Unknown mlp_type: {config.mlp_type}")

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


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
    def refresh_all(self, refresh_v11: bool = True):
        # 1. Refresh MLP clusters (reproject on reproj_interval, gated v11 on v11_interval)
        for b in self.blocks:
            if hasattr(b.mlp, "refresh_clusters"):
                b.mlp.refresh_clusters(use_v11=refresh_v11)

        # 2. Refresh vocab tree buckets on v11_interval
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

    def _loss_zipf_routed(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        centroids = self.wte.weight
        with torch.no_grad():
            leaf_embs = centroids[self.leaf_tokens] * self.leaf_valid.unsqueeze(-1).to(centroids.dtype)
            leaf_counts = self.leaf_valid.sum(dim=1, keepdim=True).clamp(min=1).to(centroids.dtype)
            leaf_centroids = leaf_embs.sum(dim=1) / leaf_counts

        N = h_flat.shape[0]
        tot = 0.0
        tail_scale = float((self.M - self.P) * self.S_bucket) / float(self.K_tail)
        heavy_valid = torch.ones(self.K_heavy, dtype=torch.bool, device=h_flat.device)
        exact_cut = self.K_heavy + self.K_routed

        for i in range(0, N, self.cfg.route_chunk_size):
            h_c = h_flat[i:i + self.cfg.route_chunk_size]
            t_c = targets[i:i + self.cfg.route_chunk_size]
            with torch.no_grad():
                coarse_scores = h_c @ leaf_centroids.T
                sorted_clusters = torch.argsort(F.softmax(coarse_scores, dim=-1).sum(dim=0), descending=True)
                routed_c, unrouted_c = sorted_clusters[:self.P], sorted_clusters[self.P:]
                routed_idx = self.leaf_tokens[routed_c].reshape(-1)
                routed_valid = self.leaf_valid[routed_c].reshape(-1)
                rand_u = torch.randint(0, self.M - self.P, (self.K_tail,), device=h_flat.device)
                rand_s = torch.randint(0, self.S_bucket, (self.K_tail,), device=h_flat.device)
                tail_idx = self.leaf_tokens[unrouted_c[rand_u], rand_s]
                tail_valid = self.leaf_valid[unrouted_c[rand_u], rand_s]
                bank_idx = torch.cat([self.heavy_idx, routed_idx, tail_idx], dim=0)
                bank_valid = torch.cat([heavy_valid, routed_valid, tail_valid], dim=0).unsqueeze(0)

            sub_c, pos_c = centroids[bank_idx], centroids[t_c]
            bank_logits = h_c @ sub_c.T
            pos_score = (h_c * pos_c).sum(dim=-1)
            is_target = (bank_idx.unsqueeze(0) == t_c.unsqueeze(1))
            masked_logits = bank_logits.masked_fill(is_target | (~bank_valid), -1e9)

            overall_max = torch.maximum(pos_score.unsqueeze(1), masked_logits.max(dim=1, keepdim=True).values)
            pos_exp = torch.exp(pos_score.unsqueeze(1) - overall_max)
            exact_exp = torch.exp(masked_logits[:, :exact_cut] - overall_max).sum(dim=1, keepdim=True)
            tail_exp = tail_scale * torch.exp(masked_logits[:, exact_cut:] - overall_max).sum(dim=1, keepdim=True)
            tot = tot + (-pos_score.unsqueeze(1) + overall_max + torch.log(pos_exp + exact_exp + tail_exp)).sum()
        return tot / N

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        h = self.ln_f(x)
        if targets is None:
            return h, None
        h_flat, t_flat = h.view(-1, self.cfg.n_embd), targets.view(-1)
        if self.cfg.loss_mode == "zipf_routed":
            return h, self._loss_zipf_routed(h_flat, t_flat)
        return h, F.cross_entropy(F.linear(h_flat, self.lm_head.weight), t_flat)

# =====================================================================
# 6. Benchmark Orchestration
# =====================================================================

def evaluate_model(raw_model: GPT, val_batches):
    raw_model.eval()
    tot_ce, tot_gen = 0.0, 0.0
    W = raw_model.lm_head.weight
    with torch.no_grad():
        for vx, vy in val_batches:
            h, _ = raw_model(vx)
            h_flat, t_flat = h.view(-1, raw_model.cfg.n_embd), vy.view(-1)
            n_tok, chunk_loss = h_flat.shape[0], 0.0
            for i in range(0, n_tok, 1024):
                chunk_loss += F.cross_entropy(h_flat[i:i + 1024] @ W.T, t_flat[i:i + 1024], reduction="sum").item()
            tot_ce += chunk_loss / n_tok
            tot_gen += F.cross_entropy(h[:, -1, :] @ W.T, vy[:, -1]).item()
    raw_model.train()
    return tot_ce / len(val_batches), tot_gen / len(val_batches)


def run_benchmarks():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    active = {k: replace(cfg, vocab_size=vocab_size) for k, (enabled, cfg) in EXPERIMENTS.items() if enabled}
    print(f"Device: {BASE_CFG.device} | Vocab: {vocab_size} | Loss: {BASE_CFG.loss_mode} | Active: {list(active.keys())}")
    val_batches = [get_batch("val", BASE_CFG.block_size) for _ in range(BASE_CFG.eval_iters)]

    if BASE_CFG.device == "cuda" and BASE_CFG.loss_mode == "zipf_routed":
        warmup_graphs([(BASE_CFG.v11_k_coarse, BASE_CFG.n_embd)], sub_n=min(BASE_CFG.v11_sub_n, vocab_size - BASE_CFG.k_heavy), half_x=True, device=BASE_CFG.device)

    raw_models, models, optimizers, cfgs = {}, {}, {}, {}
    bx_s, by_s = get_batch("train", BASE_CFG.block_size)

    for name, cfg in active.items():
        torch.manual_seed(cfg.seed)
        m = GPT(cfg).to(cfg.device)
        m.refresh_all(refresh_v11=True)  # Step 0 initial v11 fit
        raw_models[name] = m
        cfgs[name] = cfg
        optimizers[name] = torch.optim.AdamW(m.parameters(), lr=cfg.learning_rate)

        t0 = time.perf_counter()
        compiled_m = torch.compile(m)
        for _ in range(2):
            optimizers[name].zero_grad(set_to_none=True)
            _, loss = compiled_m(bx_s, by_s)
            loss.backward()
            optimizers[name].zero_grad(set_to_none=True)
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        models[name] = compiled_m
        print(f"  [COMPILED] {name:<20} in {(time.perf_counter() - t0):.2f} s")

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

        # Dynamic Alignment Cadence
        do_v11 = (step in BASE_CFG.early_warmup_steps) or (step % BASE_CFG.v11_interval == 0)
        do_reproj = (step % BASE_CFG.reproj_interval == 0)
        if do_v11 or do_reproj:
            for rm in raw_models.values():
                rm.refresh_all(refresh_v11=do_v11)

        for name, model in models.items():
            cfg, opt = cfgs[name], optimizers[name]
            lr = get_lr(it, cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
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