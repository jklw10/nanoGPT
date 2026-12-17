"""
benchmark_lm_combos.py
OpenWebText Language Model Benchmark with Composable Regularizers & Natural Gradients:
  - Backbone: dense_zipf_poinc_4k (Poincaré K-Means Zipf-routed vocab head)
  - Features: ANNA (attn graph), UFO (MLP bottleneck), PerpGrad, Krein-Adam (Kron disabled)
  - Full ablation matrix: isolate individual synergies and clashes in autoregressive LM
"""

from dataclasses import dataclass, replace
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from models.non_ml.triton_clusters import (
    kmeans_v11,
    warmup_kmeans_graphs,
    warmup_polish_graphs,
    kfinder_v11,
    kvars_fit,
)
from optimizers.kreinadam import UnifiedKreinEntropicOptimizer
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer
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
    use_bf16: bool = False

    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    lr_decay_iters: int = 30000
    max_iters: int = 50000
    eval_interval: int = 1000
    eval_iters: int = 30

    # Vocab Head (Default: Poincaré Zipf-Routed Head)
    loss_mode: str = "zipf_routed"
    zipf_cluster_algo: str = "kmeans_poinc"
    v11_k_coarse: int = 32
    v11_slack: float = 1.10
    v11_sub_n: int = 16384
    tree_depth: int = 8
    k_bank: int = 4096
    k_heavy: int = 1024
    route_chunk_size: int = 512
    polish_steps: int = 3
    robust_cap_q: float | None = 0.95

    # Alignment Cadence Knobs
    reproj_interval: int = 50
    v11_interval: int = 1000
    early_warmup_steps: tuple[int, ...] = (25, 100)

    # MLP Architecture Specs
    mlp_type: str = "dense_base"
    hidden_dim: int = 1024

    # -------------------------------------------------------------
    # Composable Optimizer & Regularization Flags
    # -------------------------------------------------------------
    optimizer_engine: str = "adamw"      # "adamw" | "krein_adam"
    weight_decay: float = 0.01

    # ANNA (Attention Graph Manifold Regularizer)
    use_anna: bool = False
    anna_lambda: float = 0.05
    anna_start: int = 0
    anna_ramp: int = 800

    # UFO (MLP Intercomponent Autoencoder Bottleneck)
    use_ufo_mlp: bool = False
    ufo_lambda: float = 0.05
    ufo_warmup: int = 00
    ufo_sel_decay: int = 10000

    # PerpGrad (Radial Gradient Stripping)
    use_perp_grad: bool = False

    # Krein-Adam 2nd-Order Engine Settings
    use_krein_space: bool = True
    use_krein_kron: bool = False         # Disabled based on empirical grokking discovery
    krein_gamma: float = 1e-4
    krein_beta_cov: float = 0.1
    krein_steps_ns: int = 2


BASE_CFG = Config()

# =====================================================================
# EXPERIMENTS REGISTRY: Testing Viability on OpenWebText
# =====================================================================
EXPERIMENTS = {
    # 1. Baseline Anchor: Pure AdamW on Poincaré Zipf-Routed Head
    "poinc_base":              (False, BASE_CFG),

    # 2. Individual Regularizer Isolation
    "poinc_anna_only":         (False, replace(BASE_CFG, use_anna=True)),
    "poinc_ufo_only":          (False, replace(BASE_CFG, use_ufo_mlp=True)),
    "poinc_perp_only":         (False, replace(BASE_CFG, use_perp_grad=True, weight_decay=0.0)),
    #"poinc_perp_wd":           (True, replace(BASE_CFG, use_perp_grad=True, weight_decay=0.01)),

    # 3. Combined Representation Stack (Winner from Modular Grokking)
    "poinc_rep_combo":         (False, replace(BASE_CFG, use_anna=True, use_ufo_mlp=True)),

    # 4. Krein-Adam 2nd-Order Alone (Kron disabled, pure Krein space)
    "poinc_krein_clean":       (False, replace(
        BASE_CFG, optimizer_engine="krein_adam", weight_decay=0.01
    )),

    "poinc_krein_perp":       (True, replace(
            BASE_CFG, optimizer_engine="krein_adam", weight_decay=0.0,
            use_perp_grad=True, 
    )),
    "poinc_krein_anna":       (True, replace(
            BASE_CFG, optimizer_engine="krein_adam", weight_decay=0.01,
            use_anna=True,
    )),
    # 5. The Ultimate Champion: Krein-Adam + Representation Stack
    "poinc_krein_combo":       (False, replace(
        BASE_CFG, optimizer_engine="krein_adam", weight_decay=0.01,
        use_anna=True, use_ufo_mlp=True
    )),

    # 6. Ablation: Representation Stack without Weight Decay
    "poinc_rep_no_wd":         (False, replace(
        BASE_CFG, use_anna=True, use_ufo_mlp=True, weight_decay=0.0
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
# 2. Auxiliary Math: ANNA, UFO, PerpGrad
# =====================================================================

@torch.no_grad()
def apply_perp_grad(model: nn.Module, eps: float = 1e-12) -> None:
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return
    dot = torch.zeros((), device=params[0].device, dtype=torch.float32)
    norm_sq = torch.zeros_like(dot)
    for p in params:
        dot += (p.grad.float() * p.data.float()).sum()
        norm_sq += (p.data.float() * p.data.float()).sum()
    scale = dot / (norm_sq + eps)
    for p in params:
        p.grad.sub_(p.data, alpha=scale)


class IntercomponentUFO(nn.Module):
    def __init__(self, rep_dim: int, n_layers: int, hidden_dim: int = 64, bottleneck_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(rep_dim + n_layers, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, rep_dim),
        )
        self.register_buffer("layer_eye", torch.eye(n_layers), persistent=False)

    def forward(self, r_norm: torch.Tensor, layer_idx: int) -> torch.Tensor:
        meta = self.layer_eye[layer_idx].unsqueeze(0).expand(r_norm.shape[0], -1)
        z = self.encoder(torch.cat([meta, r_norm], dim=-1))
        return self.decoder(z)


def zscore_columns(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    return (x - mean) / (std + eps)


def ufo_aux_loss(reps: list[torch.Tensor], ufo: IntercomponentUFO) -> torch.Tensor:
    for p in ufo.parameters():
        p.requires_grad_(False)
    losses = []
    for l_idx, h in enumerate(reps):
        r = zscore_columns(h.float())
        losses.append(F.mse_loss(ufo(r, l_idx), r))
    return torch.stack(losses).mean()


def ufo_selective_step(
    reps: list[torch.Tensor],
    ufo: IntercomponentUFO,
    ufo_opt: torch.optim.Optimizer,
    selectivity: float,
) -> None:
    for p in ufo.parameters():
        p.requires_grad_(True)
    layer_losses = []
    for l_idx, h in enumerate(reps):
        r = zscore_columns(h.detach().float())
        n_sel = max(1, int(round(selectivity * r.shape[0])))
        per_sample_mse = ((ufo(r, l_idx) - r) ** 2).mean(dim=-1)
        _, best_idx = torch.topk(per_sample_mse, k=n_sel, largest=False)
        layer_losses.append(per_sample_mse[best_idx].mean())

    ufo_opt.zero_grad(set_to_none=True)
    torch.stack(layer_losses).mean().backward()
    ufo_opt.step()


def anna_loss(reps: list[torch.Tensor], k_first: int = 32, k_last: int = 4, eps: float = 1e-6) -> torch.Tensor:
    L = len(reps)
    losses = []
    for l_idx, h in enumerate(reps):
        z = zscore_columns(h.float(), eps=eps)
        z_hat = F.normalize(z, p=2, dim=-1, eps=eps)
        k_l = k_first if L == 1 else int(round(k_first * (k_last / k_first) ** (l_idx / (L - 1))))
        k_l = min(max(1, k_l), z_hat.shape[0] - 1)
        with torch.no_grad():
            sim = z_hat @ z_hat.T
            sim.fill_diagonal_(-float("inf"))
            _, nn_idx = torch.topk(sim, k=k_l, dim=-1)
        diff = z_hat.unsqueeze(1) - z_hat[nn_idx]
        losses.append((diff * diff).sum(dim=-1).mean())
    return torch.stack(losses).mean()

# =====================================================================
# 3. Zipf Vocab Tree Construction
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
    use_g = (W.device.type == "cuda")

    if cluster_algo == "kmeans_poinc":
        C_coarse, coarse_assign, _ = kmeans_v11(
            W, k=k_c, sub_n=eff_sub_n, metric="poincare",
            polish_steps=polish_steps, return_assign=True, half_x=True, use_graph=use_g,
        )
    elif cluster_algo == "kmeans_sph":
        C_coarse, coarse_assign, _ = kmeans_v11(
            W, k=k_c, sub_n=eff_sub_n, metric="spherical",
            polish_steps=polish_steps, return_assign=True, half_x=True, use_graph=use_g,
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
        best_c = max((c for c in range(k_actual) if counts[c] > 0), key=lambda c: counts[c] / m_alloc[c])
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

# =====================================================================
# 4. Model Architecture: Attention, MLP, Transformer
# =====================================================================

class DenseMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.gelu(self.c_fc(x))
        out = self.c_proj(h)
        # Sequence-pooled activation for UFO representation bottleneck
        h_pool = h.mean(dim=1)
        return out, h_pool


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.use_anna = config.use_anna

        if self.use_anna:
            mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            self.register_buffer("causal_mask", mask, persistent=False)
            tril_r, tril_c = torch.tril_indices(config.block_size, config.block_size)
            self.register_buffer("tril_r", tril_r, persistent=False)
            self.register_buffer("tril_c", tril_c, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if not self.use_anna:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_edges = None
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
            attn = F.softmax(scores, dim=-1)
            y = attn @ v
            attn_edges = attn[:, :, self.tril_r, self.tril_c].reshape(B, -1)

        out = self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return out, attn_edges


class Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = DenseMLP(config.n_embd, hidden=config.hidden_dim, bias=config.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        attn_out, attn_edges = self.attn(self.ln_1(x))
        x = x + attn_out
        mlp_out, h_pool = self.mlp(self.ln_2(x))
        return x + mlp_out, attn_edges, h_pool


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
    def refresh_vocab_tree(self):
        freq_order = torch.argsort(self.token_freq, descending=True)
        heavy, tail_vocab = freq_order[:self.K_heavy], freq_order[self.K_heavy:]
        lt, lv = build_v11_tree_buckets(
            self.wte.weight[tail_vocab], self.depth,
            k_coarse=self.cfg.v11_k_coarse, slack=self.cfg.v11_slack, sub_n=self.cfg.v11_sub_n,
            cluster_algo=self.cfg.zipf_cluster_algo, polish_steps=self.cfg.polish_steps,
            robust_cap_q=self.cfg.robust_cap_q,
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

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], list[torch.Tensor]]:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)

        attn_edges_list = []
        mlp_acts_list = []
        for block in self.blocks:
            x, edges, h_mlp = block(x)
            if edges is not None:
                attn_edges_list.append(edges)
            mlp_acts_list.append(h_mlp)

        h = self.ln_f(x)
        if targets is None:
            return h, None, mlp_acts_list, attn_edges_list

        h_flat = h.view(-1, self.cfg.n_embd)
        t_flat = targets.view(-1)
        ce_loss = self._loss_zipf_routed(h_flat, t_flat)

        return h, ce_loss, mlp_acts_list, attn_edges_list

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
                h, _, _, _ = raw_model(vx)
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


def _warmup_vocab_graphs(active: dict[str, Config]):
    if BASE_CFG.device != "cuda":
        return
    zipf_specs = []
    for cfg in active.values():
        k_heavy = min(cfg.k_heavy, max(0, cfg.vocab_size - cfg.k_bank))
        v_tail = max(1, cfg.vocab_size - k_heavy)
        depth = cfg.tree_depth if v_tail > 2048 else 4
        M = 1 << depth
        k_c = min(cfg.v11_k_coarse, max(2, M // 2))
        eff_n = min(cfg.v11_sub_n, v_tail)
        zipf_specs.append(((k_c, cfg.n_embd), eff_n))

    for (dim, eff_n) in set(zipf_specs):
        warmup_kmeans_graphs([dim], sub_n=eff_n, metric="poincare", half_x=True, device=BASE_CFG.device)
        warmup_polish_graphs([dim], sub_n=eff_n, steps=3, metric="poincare", half_x=True, device=BASE_CFG.device)


def run_benchmarks():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    active = {k: replace(cfg, vocab_size=vocab_size) for k, (enabled, cfg) in EXPERIMENTS.items() if enabled}
    print(f"Device: {BASE_CFG.device} | Vocab: {vocab_size} | Active: {list(active.keys())}")
    val_batches = [get_batch("val", BASE_CFG.block_size) for _ in range(BASE_CFG.eval_iters)]

    _warmup_vocab_graphs(active)

    raw_models, models, optimizers, cfgs = {}, {}, {}, {}
    ufos, ufo_opts = {}, {}
    bx_s, by_s = get_batch("train", BASE_CFG.block_size)

    for name, cfg in active.items():
        torch.manual_seed(cfg.seed)
        m = GPT(cfg).to(cfg.device)
        m.refresh_vocab_tree()

        # Optimizer selection
        if cfg.optimizer_engine == "krein_adam":
            opt = UnifiedKreinEntropicOptimizer(
                m.parameters(),
                lr=cfg.learning_rate,
                beta1=0.9,
                beta2=0.999,
                beta_cov=cfg.krein_beta_cov,
                alpha=0.5,
                steps_ns=cfg.krein_steps_ns,
                gamma=cfg.krein_gamma,
                weight_decay=cfg.weight_decay,
                use_adam=True,
                use_kron=cfg.use_krein_kron,
                use_krein_space=cfg.use_krein_space,
                use_grms=True,
            )
        else:
            opt = torch.optim.AdamW(
                m.parameters(),
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=cfg.weight_decay,
                fused=(cfg.device == "cuda"),
            )

        # Optional UFO representation bottleneck
        if cfg.use_ufo_mlp:
            ufo = IntercomponentUFO(
                rep_dim=cfg.hidden_dim,
                n_layers=cfg.n_layer,
                hidden_dim=64,
                bottleneck_dim=8,
            ).to(cfg.device)
            ufo_opt = torch.optim.Adam(ufo.parameters(), lr=1e-3, fused=(cfg.device == "cuda"))
            ufos[name] = ufo
            ufo_opts[name] = ufo_opt

        raw_models[name] = m
        cfgs[name] = cfg
        optimizers[name] = opt

        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        t0 = time.perf_counter()
        compiled_m = torch.compile(m)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, loss, _, _ = compiled_m(bx_s, by_s)
            loss.backward()
            opt.zero_grad(set_to_none=True)
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        models[name] = compiled_m
        print(f"  [COMPILED] {name:<22} ({n_params:5.2f}M params) in {(time.perf_counter() - t0):.2f} s")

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
        if do_v11:
            for rm in raw_models.values():
                rm.refresh_vocab_tree()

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
                _, loss, mlp_acts, attn_edges = model(bx, by)

                # Aux loss 1: UFO MLP Representation Bottleneck
                if cfg.use_ufo_mlp and name in ufos:
                    lam_ufo = cfg.ufo_lambda * min(1.0, step / max(1, cfg.ufo_warmup))
                    if lam_ufo > 0.0:
                        loss = loss + lam_ufo * ufo_aux_loss(mlp_acts, ufos[name])

                # Aux loss 2: ANNA Attention Graph Regularization
                if cfg.use_anna and step > cfg.anna_start and attn_edges:
                    ramp_anna = min(1.0, (step - cfg.anna_start) / max(1, cfg.anna_ramp))
                    loss = loss + cfg.anna_lambda * ramp_anna * anna_loss(attn_edges)

            loss.backward()

            # Aux gradient modification: PerpGrad
            if cfg.use_perp_grad:
                apply_perp_grad(model)

            opt.step()

            # Step UFO autoencoder
            if cfg.use_ufo_mlp and name in ufos:
                sel = max(0.1, 1.0 - 0.9 * (step / max(1, cfg.ufo_sel_decay)))
                ufo_selective_step(mlp_acts, ufos[name], ufo_opts[name], selectivity=sel)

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