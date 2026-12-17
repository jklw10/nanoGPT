# =====================================================================
# chess_sweep12.py
# Anchor (ActDrop + DropGrad) vs. Composable Regularizers & Natural Gradients:
#   - Anchor: ActDrop(0.05) + DropGrad Bern(0.05) (Sweep 11 Champion)
#   - New Methods:
#       * ANNA (Attn Graph Manifold - original chess variant)
#       * KVarsANNA (Static-buffer in-graph K-VARS on residual-side MLP outputs)
#       * UFO (MLP Bottleneck), PerpGrad
#       * LeanKreinEntropicOptimizer (optimizers.tritonkkadam, GRMS on by default)
# =====================================================================

import argparse
import math
import os
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.chess_bot import (
    DialecticPattChessBot,
    FastStockfishEvalPool,
    GuardrailedTorchChess,
    ModernPattAttentionLayer,
    evaluate_model_elo,
)
from parts.sweep import (
    Leaderboard,
    ThroughputMeter,
    cleanup_compiled,
    compile_and_warmup,
    cosine_warmup_scheduler,
    cudagraph_step,
    seed_everything,
    select_arms,
    setup_torch,
    split_decay_params,
)

try:
    #from optimizers.tritonkkadam import LeanKreinEntropicOptimizer
    from optimizers.triton_poincare_soap import PoincareSOAPOptimizer 
    HAS_KREIN = True
except ImportError:
    HAS_KREIN = False

try:
    from models.non_ml.triton_clusters import (
        kvars_fit,
        kvars_reproject_step,
    )
    HAS_KVARS = True
except ImportError:
    HAS_KVARS = False


# =====================================================================
# 1. AUXILIARY REGULARIZERS: PerpGrad, UFO, ANNA (Graph), KVarsANNA (LM)
# =====================================================================
def wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    steps_per_epoch: int,
    warmup_frac: float = 0.04,
    decay_epochs: float = 2.0,
    min_lr_ratio: float = 0.02,
    decay_type: str = "cosine",  # "cosine" or "linear"
):
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))
    decay_steps = max(1, int(round(decay_epochs * steps_per_epoch)))
    stable_end = max(warmup_steps, total_steps - decay_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step < stable_end:
            return 1.0
        progress = min(1.0, float(step - stable_end) / float(max(1, total_steps - stable_end)))
        if decay_type == "linear":
            return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
@torch.no_grad()
def apply_perp_grad(model: nn.Module, eps: float = 1e-12) -> None:
    """Strip radial gradient components to keep trajectory on the spherical manifold."""
    params = [p for p in model.parameters() if p.grad is not None and p.ndim >= 2]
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


def zscore_columns(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    return (x - mean) / (std + eps)


class IntercomponentUFO(nn.Module):
    """Intercomponent Autoencoder Bottleneck across Transformer / PATT layers."""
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

    def forward_detached(self, r_norm: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Pure tensor-op forward using detached UFO weights for CUDA-graph compatibility."""
        meta = self.layer_eye[layer_idx].unsqueeze(0).expand(r_norm.shape[0], -1)
        h = torch.cat([meta, r_norm], dim=-1)
        h = F.relu(F.linear(h, self.encoder[0].weight.detach(), self.encoder[0].bias.detach()))
        z = F.linear(h, self.encoder[2].weight.detach(), self.encoder[2].bias.detach())
        h = F.relu(F.linear(z, self.decoder[0].weight.detach(), self.decoder[0].bias.detach()))
        return F.linear(h, self.decoder[2].weight.detach(), self.decoder[2].bias.detach())


def ufo_aux_loss(reps: list[torch.Tensor], ufo: IntercomponentUFO) -> torch.Tensor:
    """Compute autoencoder reconstruction penalty with detached UFO params."""
    losses = []
    for l_idx, h in enumerate(reps):
        r = zscore_columns(h.float())
        pred = ufo.forward_detached(r, l_idx)
        losses.append(F.mse_loss(pred, r))
    return torch.stack(losses).mean()


def ufo_selective_step(
    reps: list[torch.Tensor],
    ufo: IntercomponentUFO,
    ufo_opt: torch.optim.Optimizer,
    selectivity: float = 1.0,
) -> None:
    layer_losses = []
    for l_idx, h in enumerate(reps):
        r = zscore_columns(h.detach().float())
        n_sel = max(1, int(round(selectivity * r.shape[0])))
        per_sample_mse = ((ufo(r, l_idx) - r) ** 2).mean(dim=-1)
        if n_sel < r.shape[0]:
            _, best_idx = torch.topk(per_sample_mse, k=n_sel, largest=False)
            layer_losses.append(per_sample_mse[best_idx].mean())
        else:
            layer_losses.append(per_sample_mse.mean())

    ufo_opt.zero_grad(set_to_none=True)
    torch.stack(layer_losses).mean().backward()
    ufo_opt.step()


def anna_loss(reps: list[torch.Tensor], k_first: int = 32, k_last: int = 4, eps: float = 1e-6) -> torch.Tensor:
    """Attention graph manifold Dirichlet penalty (original chess ANNA variant)."""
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


class KVarsANNAManager:
    """Eager K-VARS ring-buffer & periodic refit manager feeding static CUDA-graph buffers."""

    def __init__(
        self,
        n_layers: int,
        dim: int,
        device: torch.device,
        start_step: int = 1000,
        buf_size: int = 4096,
        reproj_interval: int = 50,
        k_max: int = 128,
        k_init: tuple[int, ...] = (16, 32, 48, 64),
        robust_cap_q: float = 0.95,
        use_rank1: bool = False,
    ):
        if not HAS_KVARS:
            raise ImportError(
                "KVarsANNAManager requested but kvars_* could not be imported from models.non_ml.triton_clusters"
            )
        self.n_layers = n_layers
        self.dim = dim
        self.device = device
        self.start_step = start_step
        self.buf_size = buf_size
        self.reproj_interval = reproj_interval
        self.k_max = k_max
        self.robust_cap_q = robust_cap_q
        self.use_rank1 = use_rank1

        if len(k_init) == self.n_layers:
            raw_k_init = list(k_init)
        else:
            k_lo = k_init[0] if k_init else 16
            k_hi = k_init[-1] if k_init else 64
            if self.n_layers == 1:
                raw_k_init = [k_lo]
            else:
                raw_k_init = [
                    int(round(k_lo * (k_hi / k_lo) ** (l / (self.n_layers - 1))))
                    for l in range(self.n_layers)
                ]
        self.k_init = [min(self.k_max, max(2, k)) for k in raw_k_init]
        self.min_k = [max(8, k // 2) for k in self.k_init]

        self.buf = torch.empty(
            (self.n_layers, self.buf_size, self.dim),
            device=self.device,
            dtype=torch.float32,
        )
        self.ptr = [0] * self.n_layers
        self.filled = [0] * self.n_layers

        self.M: list[torch.Tensor | None] = [None] * self.n_layers
        self.V_diag: list[torch.Tensor | None] = [None] * self.n_layers
        self.cluster_w: list[torch.Tensor | None] = [None] * self.n_layers
        self.rank1: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers

    def is_ready(self) -> bool:
        return self.M[0] is not None

    @torch.no_grad()
    def _push_layer(self, l: int, x: torch.Tensor) -> None:
        n = x.shape[0]
        if n >= self.buf_size:
            self.buf[l].copy_(x[-self.buf_size:])
            self.ptr[l] = 0
            self.filled[l] = self.buf_size
            return
        p = self.ptr[l]
        end = p + n
        if end <= self.buf_size:
            self.buf[l, p:end].copy_(x)
        else:
            first = self.buf_size - p
            self.buf[l, p:].copy_(x[:first])
            self.buf[l, :n - first].copy_(x[first:])
        self.ptr[l] = end % self.buf_size
        self.filled[l] = min(self.buf_size, self.filled[l] + n)

    @torch.no_grad()
    def _fit_or_reproject_layer(self, l: int) -> None:
        x_buf = self.buf[l, :self.filled[l]]
        if not x_buf.is_cuda:
            raise RuntimeError("KVarsANNAManager requires CUDA tensors for kvars_* Triton kernels.")

        k_init_l = self.k_init[l]
        min_k_l = self.min_k[l]
        k_max_l = min(self.k_max, max(k_init_l, min_k_l * 2))

        if self.M[l] is None:
            M, V_diag, cluster_w, _, info = kvars_fit(
                x_buf,
                k_init=k_init_l,
                em_iters=10,
                auto_merge=True,
                collide_drop_thresh=0.11,
                sub_n=None,
                robust_cap_q=self.robust_cap_q,
                min_child_w=4.0,
                var_shrink=8.0,
                var_floor=1e-4,
                use_rank1=self.use_rank1,
            )
            if M.shape[0] < min_k_l and k_init_l >= min_k_l:
                M2, V2, w2, _, info2 = kvars_fit(
                    x_buf,
                    k_init=k_init_l,
                    em_iters=10,
                    auto_merge=False,
                    sub_n=None,
                    robust_cap_q=self.robust_cap_q,
                    min_child_w=4.0,
                    var_shrink=8.0,
                    var_floor=1e-4,
                    use_rank1=self.use_rank1,
                )
                if M2.shape[0] >= M.shape[0]:
                    M, V_diag, cluster_w, info = M2, V2, w2, info2
            self.M[l] = M[:self.k_max]
            self.V_diag[l] = V_diag[:self.k_max]
            self.cluster_w[l] = cluster_w[:self.k_max]
            self.rank1[l] = info.get("rank1") if self.use_rank1 else None
            return

        M_prev = self.M[l]
        V_prev = self.V_diag[l]
        w_prev = self.cluster_w[l]
        r1_prev = self.rank1[l]
        k_curr = M_prev.shape[0]

        M_new, V_new, w_new, _, info = kvars_reproject_step(
            x_buf,
            M_prev=M_prev,
            V_prev=V_prev,
            w_prev=w_prev,
            em_iters=3,
            auto_merge=(k_curr > min_k_l),
            allow_split=True,
            k_max=k_max_l,
            collide_drop_thresh=0.11,
            sub_n=None,
            robust_cap_q=self.robust_cap_q,
            min_child_w=4.0,
            var_shrink=8.0,
            var_floor=1e-4,
            use_rank1=self.use_rank1,
            rank1_prev=r1_prev,
            prior_weight=16.0,
            ood_z=3.0,
            min_ood_pts=12,
        )
        if M_new.shape[0] < min_k_l and k_curr >= min_k_l:
            M_new2, V_new2, w_new2, _, info2 = kvars_reproject_step(
                x_buf,
                M_prev=M_prev,
                V_prev=V_prev,
                w_prev=w_prev,
                em_iters=3,
                auto_merge=False,
                allow_split=True,
                k_max=k_max_l,
                sub_n=None,
                robust_cap_q=self.robust_cap_q,
                min_child_w=4.0,
                var_shrink=8.0,
                var_floor=1e-4,
                use_rank1=self.use_rank1,
                rank1_prev=r1_prev,
                prior_weight=16.0,
                ood_z=3.0,
                min_ood_pts=12,
            )
            if M_new2.shape[0] >= M_new.shape[0]:
                M_new, V_new, w_new, info = M_new2, V_new2, w_new2, info2

        if M_new.shape[0] >= min(min_k_l, k_curr):
            self.M[l] = M_new[:self.k_max]
            self.V_diag[l] = V_new[:self.k_max]
            self.cluster_w[l] = w_new[:self.k_max]
            self.rank1[l] = info.get("rank1") if self.use_rank1 else None

    @torch.no_grad()
    def step_update(self, detached_reps: list[torch.Tensor], step: int, engine: "DialecticPattTrainingEngine") -> None:
        for l, h in enumerate(detached_reps):
            self._push_layer(l, zscore_columns(h.float()))

        if step < self.start_step:
            return

        need_refresh = (
            self.M[0] is None
            or ((step - self.start_step) % max(1, self.reproj_interval) == 0)
        )
        if need_refresh:
            for l in range(self.n_layers):
                self._fit_or_reproject_layer(l)
                engine.update_kvars_layer(l, self.M[l], self.V_diag[l], self.cluster_w[l])

    def live_k_list(self) -> list[int] | None:
        if self.M[0] is None:
            return None
        return [int(m.shape[0]) for m in self.M if m is not None]


# =====================================================================
# 2. LAYER UPGRADES (Dropout, DropGrad, ANNA, UFO, KVarsANNA Hooks)
# =====================================================================
class ModernPattAttentionLayerAugmented(ModernPattAttentionLayer):
    """ModernPattAttentionLayer supporting Dropout, ANNA edge capturing, UFO & KVarsANNA pooling."""

    def __init__(
        self,
        dim: int = 128,
        num_patt_tokens: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        use_anna: bool = False,
        use_ufo: bool = False,
        use_kvars_anna: bool = False,
    ):
        super().__init__(dim=dim, num_patt_tokens=num_patt_tokens, num_heads=num_heads)
        self.dropout_p = float(dropout)
        self.resid_drop = nn.Dropout(self.dropout_p)
        self.use_anna = use_anna
        self.use_ufo = use_ufo
        self.use_kvars_anna = use_kvars_anna

    def _attn(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N, D = h.shape
        q = self.patt_q(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.patt_k(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.proj_v(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)

        if not self.use_anna:
            ctx = F.scaled_dot_product_attention(
                q, k, v, dropout_p=(self.dropout_p if self.training else 0.0)
            )
            attn_act = None
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn = F.softmax(scores, dim=-1)
            ctx = F.dropout(attn, p=self.dropout_p, training=self.training) @ v
            # Token attention reception distribution across heads
            attn_act = attn.mean(dim=2).reshape(B, -1)

        ctx = ctx.transpose(1, 2).reshape(B, N, D)
        return self.proj_o(ctx), attn_act

    def forward_with_acts(
        self, x: torch.Tensor, depth_token: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        h = (x + depth_token) if depth_token is not None else x
        attn_out, attn_act = self._attn(h)
        x = self.norm1(x + self.resid_drop(attn_out))

        mlp_out = self.mlp(x)
        mlp_act = mlp_out.mean(dim=1) if (self.use_ufo or self.use_kvars_anna) else None
        x = self.norm2(x + self.resid_drop(mlp_out))
        return x, mlp_act, attn_act

    def forward(self, x: torch.Tensor, depth_token: torch.Tensor = None) -> torch.Tensor:
        x, _, _ = self.forward_with_acts(x, depth_token=depth_token)
        return x


def get_model_layers(model: DialecticPattChessBot) -> list[nn.Module]:
    if model.untie_rollout:
        return list(model.rollout_layers)
    return [model.thesis_engine, model.antithesis_engine]


def upgrade_model_layers(
    model: DialecticPattChessBot,
    dropout: float,
    use_anna: bool,
    use_ufo: bool,
    device: torch.device,
    use_kvars_anna: bool = False,
):
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        def _upgrade_layer(layer: ModernPattAttentionLayer) -> ModernPattAttentionLayerAugmented:
            upgraded = ModernPattAttentionLayerAugmented(
                dim=model.dim,
                num_patt_tokens=layer.patt_q.key_tokens.shape[0],
                num_heads=layer.num_heads,
                dropout=dropout,
                use_anna=use_anna,
                use_ufo=use_ufo,
                use_kvars_anna=use_kvars_anna,
            ).to(device)
            upgraded.load_state_dict(layer.state_dict())
            return upgraded

        if model.untie_rollout:
            model.rollout_layers = nn.ModuleList([_upgrade_layer(l) for l in model.rollout_layers])
        else:
            model.thesis_engine = _upgrade_layer(model.thesis_engine)
            model.antithesis_engine = _upgrade_layer(model.antithesis_engine)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)


def build_grad_drop_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]


@torch.no_grad()
def apply_grad_dropout(params, mode: str, p_drop: float):
    if not mode or mode == "none" or p_drop <= 0.0:
        return
    if p_drop >= 1.0:
        raise ValueError(f"grad_drop_p must be in [0, 1), got {p_drop}")

    if mode == "bernoulli":
        keep_prob = 1.0 - p_drop
        inv_keep = 1.0 / keep_prob
        for param in params:
            g = param.grad
            if g is not None:
                mask = torch.empty_like(g).bernoulli_(keep_prob)
                g.mul_(mask).mul_(inv_keep)
    elif mode == "gaussian":
        std = math.sqrt(p_drop / (1.0 - p_drop))
        for param in params:
            g = param.grad
            if g is not None:
                noise = torch.empty_like(g).normal_(mean=1.0, std=std)
                g.mul_(noise)
    else:
        raise ValueError(f"Unknown grad_drop_mode: {mode!r}")


class DialecticPattTrainingEngine(nn.Module):
    """Unified engine to compute CE + UFO + Graph-ANNA + static-buffer KVarsANNA inside a single compiled graph."""

    def __init__(
        self,
        bot: DialecticPattChessBot,
        ufo: IntercomponentUFO | None = None,
        use_ufo: bool = False,
        ufo_lambda: float = 0.05,
        use_anna: bool = False,
        anna_lambda: float = 0.05,
        use_kvars_anna: bool = False,
        kvars_k_max: int = 128,
        kvars_var_floor: float = 0.05,
        kvars_prec_max: float = 10.0,
        kvars_dsq_cap_q: float = 0.95,
        kvars_min_cluster_w: float = 0.01,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.bot = bot
        self.ufo = ufo
        self.use_ufo = use_ufo
        self.ufo_lambda = ufo_lambda
        self.use_anna = use_anna
        self.anna_lambda = anna_lambda
        self.use_kvars_anna = use_kvars_anna
        self.kvars_k_max = kvars_k_max
        self.kvars_var_floor = kvars_var_floor
        self.kvars_prec_max = kvars_prec_max
        self.kvars_dsq_cap_q = kvars_dsq_cap_q
        self.kvars_min_cluster_w = kvars_min_cluster_w
        self.label_smoothing = label_smoothing

        if self.use_kvars_anna:
            dev = next(bot.parameters()).device
            L = bot.rollout_steps
            D = bot.dim
            self.register_buffer("kvars_M", torch.zeros((L, kvars_k_max, D), device=dev, dtype=torch.float32), persistent=False)
            self.register_buffer("kvars_invV", torch.ones((L, kvars_k_max, D), device=dev, dtype=torch.float32), persistent=False)
            self.register_buffer("kvars_M_invV", torch.zeros((L, kvars_k_max, D), device=dev, dtype=torch.float32), persistent=False)
            self.register_buffer("kvars_const", torch.full((L, kvars_k_max), -1e9, device=dev, dtype=torch.float32), persistent=False)
            self.register_buffer("kvars_invV_floored", torch.ones((L, kvars_k_max, D), device=dev, dtype=torch.float32), persistent=False)
            self.register_buffer("kvars_prec_clamped", torch.ones((L, kvars_k_max, D), device=dev, dtype=torch.float32), persistent=False)
            self.register_buffer("kvars_valid_w", torch.zeros((L, kvars_k_max), device=dev, dtype=torch.bool), persistent=False)
            self.register_buffer("kvars_coeff", torch.zeros((), device=dev, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def update_kvars_layer(
        self,
        layer_idx: int,
        M: torch.Tensor,
        V_diag: torch.Tensor,
        cluster_w: torch.Tensor,
    ) -> None:
        """In-place static buffer update (preserves CUDA-graph pointers)."""
        k_l = min(int(M.shape[0]), self.kvars_k_max)
        M_f = M[:k_l].float()
        V_f = V_diag[:k_l].float().clamp(min=1e-4)
        w_f = cluster_w[:k_l].float().clamp(min=1e-9)

        inv_v = 1.0 / V_f
        const_l = (
            torch.log(w_f)
            - 0.5 * torch.log(V_f).sum(dim=-1)
            - 0.5 * (M_f.square() * inv_v).sum(dim=-1)
        )
        inv_v_floored = 1.0 / (V_f + self.kvars_var_floor)
        prec_clamped = inv_v_floored.clamp(max=self.kvars_prec_max)

        valid_w = w_f >= self.kvars_min_cluster_w
        if not bool(valid_w.any().item()):
            valid_w = torch.ones_like(valid_w)

        self.kvars_M[layer_idx, :k_l].copy_(M_f)
        self.kvars_invV[layer_idx, :k_l].copy_(inv_v)
        self.kvars_M_invV[layer_idx, :k_l].copy_(M_f * inv_v)
        self.kvars_const[layer_idx, :k_l].copy_(const_l)
        self.kvars_invV_floored[layer_idx, :k_l].copy_(inv_v_floored)
        self.kvars_prec_clamped[layer_idx, :k_l].copy_(prec_clamped)
        self.kvars_valid_w[layer_idx, :k_l].copy_(valid_w)

        if k_l < self.kvars_k_max:
            self.kvars_M[layer_idx, k_l:].zero_()
            self.kvars_invV[layer_idx, k_l:].fill_(1.0)
            self.kvars_M_invV[layer_idx, k_l:].zero_()
            self.kvars_const[layer_idx, k_l:].fill_(-1e9)
            self.kvars_invV_floored[layer_idx, k_l:].fill_(1.0)
            self.kvars_prec_clamped[layer_idx, k_l:].fill_(1.0)
            self.kvars_valid_w[layer_idx, k_l:].zero_()

    def _kvars_anna_loss(self, reps: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        losses = []
        inlier_fracs = []
        mean_dsqs = []
        for l_idx, h in enumerate(reps):
            r_l = zscore_columns(h.float())
            r_det = r_l.detach()
            with torch.no_grad():
                r2_det = r_det * r_det
                scores = (
                    self.kvars_const[l_idx].unsqueeze(0)
                    + (r_det @ self.kvars_M_invV[l_idx].T)
                    - 0.5 * (r2_det @ self.kvars_invV[l_idx].T)
                )
                k_idx = torch.argmax(scores, dim=-1)

                mu_k = self.kvars_M[l_idx][k_idx]
                inv_v_f = self.kvars_invV_floored[l_idx][k_idx]
                prec_k = self.kvars_prec_clamped[l_idx][k_idx]
                valid_cluster = self.kvars_valid_w[l_idx][k_idx]

                d_sq = ((r_det - mu_k).square() * inv_v_f).mean(dim=-1)
                k_top = max(1, int(round((1.0 - self.kvars_dsq_cap_q) * r_det.shape[0])))
                q_cap = torch.topk(d_sq, k_top, largest=True).values[-1]
                inlier_mask = valid_cluster & (d_sq <= q_cap)
                inlier_f = inlier_mask.float()
                n_inliers = inlier_f.sum()
                n_inliers_safe = n_inliers.clamp(min=1.0)

                inlier_fracs.append(n_inliers / max(1, r_det.shape[0]))
                mean_dsqs.append(torch.where(n_inliers > 0, (d_sq * inlier_f).sum() / n_inliers_safe, d_sq.mean()))

            diff = r_l - mu_k
            per_sample = (diff.square() * prec_k).mean(dim=-1)
            layer_loss = (per_sample * inlier_f).sum() / n_inliers_safe
            losses.append(layer_loss)

        return (
            torch.stack(losses).mean(),
            torch.stack(inlier_fracs).mean(),
            torch.stack(mean_dsqs).mean(),
        )

    def _bot_forward_with_acts(
        self,
        boards: torch.Tensor,
        is_white: torch.Tensor,
        castling_rights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        bot = self.bot
        B = boards.shape[0]
        flat = boards.view(B, 64).long().clamp(0, 12)
        turn_idx = torch.where(is_white, 0, 1).long()

        pos_embed = bot.rank_embed(bot.sq_ranks) + bot.file_embed(bot.sq_files)
        tokens = bot.piece_embed(flat) + pos_embed.unsqueeze(0) + bot.turn_embed(turn_idx).unsqueeze(1)

        if castling_rights is not None:
            tokens = tokens + bot.castling_proj(castling_rights.float()).unsqueeze(1)

        mlp_acts: list[torch.Tensor] = []
        attn_acts: list[torch.Tensor] = []

        x = tokens
        for ply in range(bot.rollout_steps):
            depth_token = bot.ply_embed(bot.ply_indices[ply]).view(1, 1, bot.dim)
            engine = bot.rollout_layers[ply] if bot.untie_rollout else (
                bot.thesis_engine if (ply % 2 == 0) else bot.antithesis_engine
            )
            x, mlp_act, attn_act = engine.forward_with_acts(x, depth_token=depth_token)
            if mlp_act is not None:
                mlp_acts.append(mlp_act)
            if attn_act is not None:
                attn_acts.append(attn_act)

        x = bot.final_norm(x)
        q_fr = bot.proj_from(x)
        k_to = bot.proj_to(x)
        pairwise = torch.bmm(q_fr, k_to.transpose(1, 2)) * (1.0 / math.sqrt(bot.head_dim))

        if bot.use_linear_biases:
            pairwise = pairwise + bot.bias_from(x) + bot.bias_to(x).transpose(1, 2)
        if bot.use_geo_offset_bias:
            geo_bias = bot.geo_table.view(-1)[bot.offset_indices]
            pairwise = pairwise + geo_bias.unsqueeze(0)

        return pairwise.view(B, 4096), mlp_acts, attn_acts

    def forward(self, b: torch.Tensor, w: torch.Tensor, y: torch.Tensor, castling_rights: torch.Tensor | None = None):
        logits, mlp_acts, attn_acts = self._bot_forward_with_acts(b, w, castling_rights=castling_rights)
        loss = F.cross_entropy(logits, y, label_smoothing=self.label_smoothing)

        with torch.no_grad():
            batch_correct = (logits.detach().argmax(dim=-1) == y).sum()

        if self.use_ufo and self.ufo is not None and mlp_acts:
            loss = loss + self.ufo_lambda * ufo_aux_loss(mlp_acts, self.ufo)

        if self.use_anna and attn_acts:
            loss = loss + self.anna_lambda * anna_loss(attn_acts)

        if self.use_kvars_anna and mlp_acts:
            l_kvars, kvars_in_frac, kvars_dsq = self._kvars_anna_loss(mlp_acts)
            loss = loss + self.kvars_coeff * l_kvars
        else:
            kvars_in_frac = loss.new_zeros(())
            kvars_dsq = loss.new_zeros(())

        # Clone so detached_reps never aliases tensors saved for backward in cudagraph_trees
        need_detached = (self.use_ufo and self.ufo is not None) or self.use_kvars_anna
        detached_reps = [h.detach().clone() for h in mlp_acts] if need_detached else []
        return loss, batch_correct, detached_reps, kvars_in_frac, kvars_dsq


# =====================================================================
# 3. VALIDATION HELPERS
# =====================================================================
@torch.no_grad()
def compute_val_illegal_masks(val_data, device):
    boards = val_data["boards"]
    is_white = val_data["is_white"]
    targets = val_data["targets"]
    castling = val_data.get("castling_rights", None)

    N = targets.shape[0]
    chunk = min(8192, N)
    env = GuardrailedTorchChess(chunk, device=device)
    store_dev = device if (device.type == "cuda" and N <= 100_000) else torch.device("cpu")
    illegal = torch.empty((N, 4096), dtype=torch.bool, device=store_dev)

    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        m = end - start
        env.boards[:m] = boards[start:end]
        env.players[:m] = torch.where(is_white[start:end], 0, 1).to(torch.int8)
        env.castling_rights[:m] = castling[start:end] if castling is not None else False
        env.en_passant_sq[:m] = -1

        lm = env.compute_legal_masks()[:m]
        chunk_illegal = lm <= -1e8
        chunk_illegal[torch.arange(m, device=device), targets[start:end]] = False
        illegal[start:end] = chunk_illegal.to(store_dev)

    return illegal


@torch.no_grad()
def evaluate_validation(model, val_data, batch_size, amp_dtype, device):
    model.eval()
    boards = val_data["boards"]
    is_white = val_data["is_white"]
    targets = val_data["targets"]
    castling = val_data.get("castling_rights", None)
    illegal_masks = val_data["illegal_masks"]

    N = targets.shape[0]
    unmasked_loss_sum, masked_loss_sum = 0.0, 0.0
    unmasked_correct, masked_correct = 0, 0

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        vb, vw, vy = boards[start:end], is_white[start:end], targets[start:end]
        vc = castling[start:end] if castling is not None else None
        vill = illegal_masks[start:end].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            logits = model(vb, vw, castling_rights=vc)

        logits_f = logits.float()
        unmasked_loss_sum += F.cross_entropy(logits_f, vy, reduction="sum").item()
        unmasked_correct += int((logits_f.argmax(dim=-1) == vy).sum().item())

        masked_logits = logits_f.masked_fill(vill, -1e9)
        masked_loss_sum += F.cross_entropy(masked_logits, vy, reduction="sum").item()
        masked_correct += int((masked_logits.argmax(dim=-1) == vy).sum().item())

    return {
        "val_loss": unmasked_loss_sum / max(1, N),
        "val_top1": 100.0 * unmasked_correct / max(1, N),
        "val_mloss": masked_loss_sum / max(1, N),
        "val_mtop1": 100.0 * masked_correct / max(1, N),
    }


# =====================================================================
# 4. TRAINING & EVALUATION PER ARM
# =====================================================================
def train_and_eval_arm(
    arm_cfg,
    dataset,
    sf_pool: FastStockfishEvalPool,
    val_dataset=None,
    eval_best_val=False,
    warm_start_ckpt="",
    compile_mode="reduce-overhead",
    epochs=15,
    default_batch=2048,
    elos=(1350, 1600),
    eval_temps=(0.0, 0.7),
    games_per_elo=500,
    max_plies=400,
    amp_dtype=torch.bfloat16,
    device=torch.device("cuda"),
):
    dim = arm_cfg.get("dim", 128)
    num_tokens = arm_cfg.get("num_tokens", 256)
    rollout_steps = arm_cfg.get("rollout_steps", 6)
    num_heads = arm_cfg.get("num_heads", 8)
    head_dim = arm_cfg.get("head_dim", 32)
    untie_rollout = arm_cfg.get("untie_rollout", True)
    use_linear_biases = arm_cfg.get("use_linear_biases", False)
    use_geo_offset_bias = arm_cfg.get("use_geo_offset_bias", True)

    # Feature knobs
    dropout = arm_cfg.get("dropout", 0.0)
    grad_drop_mode = arm_cfg.get("grad_drop_mode", "none")
    grad_drop_p = arm_cfg.get("grad_drop_p", 0.0)
    use_perp_grad = arm_cfg.get("use_perp_grad", False)
    use_ufo = arm_cfg.get("use_ufo", False)
    ufo_lambda = arm_cfg.get("ufo_lambda", 0.05)
    use_anna = arm_cfg.get("use_anna", False)
    anna_lambda = arm_cfg.get("anna_lambda", 0.05)
    use_kvars_anna = arm_cfg.get("use_kvars_anna", False)
    kvars_anna_lambda = arm_cfg.get("kvars_anna_lambda", 0.02)
    kvars_k_max = arm_cfg.get("kvars_anna_k_max", 128)
    optimizer_engine = arm_cfg.get("optimizer_engine", "adamw")
    lean_use_grms = arm_cfg.get("lean_use_grms", True)

    lr = arm_cfg.get("lr", 1.0e-3)
    wd = arm_cfg.get("weight_decay", 1e-4)
    batch_size = arm_cfg.get("batch_size", default_batch)
    warmup_frac = arm_cfg.get("warmup_frac", 0.04)
    min_lr_ratio = arm_cfg.get("min_lr_ratio", 0.10)
    label_smoothing = arm_cfg.get("label_smoothing", 0.0)

    model = DialecticPattChessBot(
        dim=dim,
        num_patt_tokens=num_tokens,
        rollout_steps=rollout_steps,
        num_heads=num_heads,
        head_dim=head_dim,
        untie_rollout=untie_rollout,
        use_linear_biases=use_linear_biases,
        use_geo_offset_bias=use_geo_offset_bias,
    ).to(device)

    # Upgrade layers with dropout, ANNA hooks, UFO & KVarsANNA pooling
    upgrade_model_layers(
        model,
        dropout=dropout,
        use_anna=use_anna,
        use_ufo=use_ufo,
        device=device,
        use_kvars_anna=use_kvars_anna,
    )

    # Warm start
    has_warm_ckpt = bool(warm_start_ckpt and os.path.exists(warm_start_ckpt))
    if has_warm_ckpt:
        ckpt = torch.load(warm_start_ckpt, map_location=device, weights_only=False)
        raw_state = ckpt["model_state_dict"]
        state = {
            (k[len("policy_head."):] if k.startswith("policy_head.") else k): v
            for k, v in raw_state.items()
        }
        model_sd = model.state_dict()
        compatible = {k: v for k, v in state.items() if k in model_sd and v.shape == model_sd[k].shape}
        model.load_state_dict(compatible, strict=False)
        print(f"   [Warm-Start] Loaded {len(compatible)}/{len(model_sd)} matching tensors from {warm_start_ckpt}")
    else:
        print("   [Warm-Start] Training from scratch")

    # Optimizer engine selection
    param_groups = split_decay_params(model, lr=lr, weight_decay=wd)
    if optimizer_engine in ("krein_adam", "lean_krein"):
        
        optimizer = PoincareSOAPOptimizer(
            param_groups,
            lr=lr,
            beta1=0.9,
            beta2=0.999,
            gamma=arm_cfg.get("krein_gamma", 1e-4),
            delta=arm_cfg.get("lean_delta", 0.1),
            lambda_ngd=arm_cfg.get("lean_lambda_ngd", 1.0),
            weight_decay=wd,
            use_grms=lean_use_grms,
            use_soap=arm_cfg.get("use_soap", True),
        )
    else:
        optimizer = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))

    # UFO bottleneck autoencoder
    ufo, ufo_opt = None, None
    if use_ufo:
        n_layers = len(get_model_layers(model))
        ufo = IntercomponentUFO(rep_dim=dim, n_layers=n_layers, hidden_dim=64, bottleneck_dim=8).to(device)
        ufo_opt = torch.optim.Adam(ufo.parameters(), lr=1e-3, fused=(device.type == "cuda"))

    training_engine = DialecticPattTrainingEngine(
        bot=model,
        ufo=ufo,
        use_ufo=use_ufo,
        ufo_lambda=ufo_lambda,
        use_anna=use_anna,
        anna_lambda=anna_lambda,
        use_kvars_anna=use_kvars_anna,
        kvars_k_max=kvars_k_max,
        kvars_var_floor=arm_cfg.get("kvars_anna_var_floor", 0.05),
        kvars_prec_max=arm_cfg.get("kvars_anna_prec_max", 10.0),
        kvars_dsq_cap_q=arm_cfg.get("kvars_anna_dsq_cap_q", 0.95),
        kvars_min_cluster_w=arm_cfg.get("kvars_anna_min_cluster_w", 0.01),
        label_smoothing=label_smoothing,
    )

    grad_drop_params = build_grad_drop_params(model) if grad_drop_mode != "none" else []

    boards = dataset["boards"]
    is_white = dataset["is_white"]
    targets = dataset["targets"]
    castling = dataset.get("castling_rights", None)

    raw_dataset_size = targets.shape[0]
    effective_size = raw_dataset_size - (raw_dataset_size % batch_size)
    steps_per_epoch = effective_size // batch_size
    total_steps = steps_per_epoch * epochs
    total_positions = effective_size * epochs

    # KVarsANNA manager (LM variant on residual-side MLP outputs, static buffers inside graph)
    kvars_anna_mgr = None
    kvars_anna_start = arm_cfg.get("kvars_anna_start", max(10, int(round(0.04 * total_steps))))
    kvars_anna_ramp = arm_cfg.get("kvars_anna_ramp", max(10, int(round(0.04 * total_steps))))
    if use_kvars_anna:
        kvars_anna_mgr = KVarsANNAManager(
            n_layers=rollout_steps,
            dim=dim,
            device=device,
            start_step=kvars_anna_start,
            buf_size=arm_cfg.get("kvars_anna_buf_size", max(4096, batch_size * 2)),
            reproj_interval=arm_cfg.get("kvars_anna_reproj_interval", 50),
            k_max=kvars_k_max,
            k_init=arm_cfg.get("kvars_anna_k_init", (16, 32, 48, 64)),
            robust_cap_q=arm_cfg.get("kvars_anna_robust_cap_q", 0.95),
            use_rank1=arm_cfg.get("kvars_anna_use_rank1", False),
        )

    lr_schedule = arm_cfg.get("lr_schedule", "cosine")
    if lr_schedule == "wsd":
        scheduler = wsd_scheduler(
            optimizer,
            total_steps=total_steps,
            steps_per_epoch=steps_per_epoch,
            warmup_frac=warmup_frac,
            decay_epochs=arm_cfg.get("decay_epochs", 2.0),
            min_lr_ratio=arm_cfg.get("min_lr_ratio", 0.02),
            decay_type=arm_cfg.get("wsd_decay_type", "cosine"),
        )
    else:
        scheduler = cosine_warmup_scheduler(
            optimizer, total_steps, warmup_frac=warmup_frac, min_lr_ratio=min_lr_ratio
        )
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt_str = (
        f"LeanKrein(grms={'On' if lean_use_grms else 'Off'})"
        if optimizer_engine in ("krein_adam", "lean_krein")
        else "AdamW"
    )
    perp_str = "PerpGrad(On)" if use_perp_grad else "PerpGrad(Off)"
    ufo_str = f"UFO(λ={ufo_lambda:.2f})" if use_ufo else "UFO(Off)"
    anna_str = f"ANNA-Graph(λ={anna_lambda:.2f})" if use_anna else "ANNA-Graph(Off)"
    
    drop_str = f"ActDrop({dropout:.2f})" if dropout > 0.0 else "ActDrop(Off)"
    gdrop_str = f"DropGrad({grad_drop_mode}, {grad_drop_p:.2f})" if grad_drop_mode != "none" else "DropGrad(Off)"

    print(
        f"   [Config] Opt: {opt_str} | {drop_str} | {gdrop_str} | {perp_str} | {ufo_str} | {anna_str} | "
        f"Params: {param_count:,} | Peak LR: {lr:.1e} | Compile: {compile_mode}"
    )

    wb, ww, wy = boards[:batch_size], is_white[:batch_size], targets[:batch_size]
    wc = castling[:batch_size] if castling is not None else None

    def warmup_step(engine_m):
        cudagraph_step()
        optimizer.zero_grad(set_to_none=True)
        w_b, w_w, w_y = wb.clone(), ww.clone(), wy.clone()
        w_c = wc.clone() if wc is not None else None
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            w_loss, w_correct, w_reps, w_kin, w_kdsq = engine_m(w_b, w_w, w_y, castling_rights=w_c)
        w_loss.backward()
        del w_loss, w_correct, w_reps, w_kin, w_kdsq

    print(f"   [Warmup] Compiling training engine ({compile_mode})...", end="", flush=True)
    compiled_engine = compile_and_warmup(
        training_engine,
        warmup_step,
        mode=compile_mode,
        warmup_iters=2,
        optimizer=optimizer,
        restore_state=True,
        clear_opt_state=False,
        device=str(device),
    )
    print(" Ready.")

    meter = ThroughputMeter(total_positions)
    last_epoch_loss, last_epoch_correct, last_epoch_samples = 0.0, 0, 0
    global_step = 0

    best_val_mloss = float("inf")
    best_val_epoch = 0
    best_val_metrics, best_val_state, last_val_metrics = None, None, None

    compiled_engine.train()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(effective_size, device=device)
        is_last_epoch = epoch == epochs
        last_batch_loss = 0.0

        kvars_in_sum = torch.zeros((), device=device, dtype=torch.float32)
        kvars_dsq_sum = torch.zeros((), device=device, dtype=torch.float32)
        kvars_diag_steps = 0

        for i in range(0, effective_size, batch_size):
            global_step += 1
            idx = perm[i : i + batch_size]
            b, w, y = boards[idx], is_white[idx], targets[idx]
            c = castling[idx] if castling is not None else None

            if use_kvars_anna and kvars_anna_mgr is not None:
                if global_step > kvars_anna_start and kvars_anna_mgr.is_ready():
                    ramp_anna = min(1.0, (global_step - kvars_anna_start) / max(1, kvars_anna_ramp))
                    training_engine.kvars_coeff.fill_(kvars_anna_lambda * ramp_anna)
                else:
                    training_engine.kvars_coeff.zero_()

            cudagraph_step()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                loss, batch_correct, detached_reps, kvars_in_frac, kvars_dsq = compiled_engine(
                    b, w, y, castling_rights=c
                )

            loss.backward()

            if grad_drop_mode != "none":
                apply_grad_dropout(grad_drop_params, mode=grad_drop_mode, p_drop=grad_drop_p)

            if use_perp_grad:
                apply_perp_grad(model)

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if use_ufo and detached_reps and ufo is not None:
                ufo_selective_step(detached_reps, ufo, ufo_opt, selectivity=1.0)

            if use_kvars_anna and kvars_anna_mgr is not None and detached_reps:
                if global_step > kvars_anna_start and kvars_anna_mgr.is_ready():
                    kvars_in_sum += kvars_in_frac.detach()
                    kvars_dsq_sum += kvars_dsq.detach()
                    kvars_diag_steps += 1
                kvars_anna_mgr.step_update(detached_reps, global_step, training_engine)

            meter.update(batch_size)

            if is_last_epoch:
                loss_val = float(loss.item())
                last_batch_loss = loss_val
                last_epoch_loss += loss_val * batch_size
                last_epoch_correct += int(batch_correct.item())
                last_epoch_samples += batch_size
            elif i + batch_size >= effective_size:
                last_batch_loss = float(loss.item())

            del loss, batch_correct, detached_reps, kvars_in_frac, kvars_dsq

        rate, elapsed_str, eta_str = meter.stats()
        curr_lr = optimizer.param_groups[0]["lr"]

        val_str = ""
        if val_dataset is not None:
            vm = evaluate_validation(model, val_dataset, batch_size, amp_dtype, device)
            compiled_engine.train()
            last_val_metrics = vm
            is_best = vm["val_mloss"] < best_val_mloss
            if is_best:
                best_val_mloss = vm["val_mloss"]
                best_val_epoch = epoch
                best_val_metrics = dict(vm)
                best_val_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = "*" if is_best else ""
            val_str = f" | ValLoss: {vm['val_loss']:.4f} | ValM: {vm['val_mloss']:.4f} ({vm['val_mtop1']:4.1f}%){star}"

        
        print(
            f"     Epoch [{epoch:02d}/{epochs:02d}] Step [{global_step:04d}/{total_steps:04d}] | "
            f"Loss: {last_batch_loss:.4f} | LR: {curr_lr:.2e}{val_str} | Speed: {rate:7.0f} pos/s | "
            f"Elapsed: {elapsed_str} | ETA: {eta_str}"
        )

    train_rate, total_elapsed_str, _ = meter.stats()
    final_loss = last_epoch_loss / max(1, last_epoch_samples)
    final_top1 = (last_epoch_correct / max(1, last_epoch_samples)) * 100.0

    print(
        f"   [Arm Trained] {total_positions:,} pos in {total_elapsed_str} ({train_rate:7.0f} pos/s) | "
        f"Train Top-1: {final_top1:4.1f}% | Train Loss: {final_loss:.4f}"
    )

    if val_dataset is not None and best_val_metrics is not None:
        print(
            f"   [Val Summary] Final (Ep {epochs:02d}): Loss {last_val_metrics['val_loss']:.4f} / "
            f"MLoss {last_val_metrics['val_mloss']:.4f} / MTop1 {last_val_metrics['val_mtop1']:4.1f}% | "
            f"Best (Ep {best_val_epoch:02d}): Loss {best_val_metrics['val_loss']:.4f} / "
            f"MLoss {best_val_metrics['val_mloss']:.4f} / MTop1 {best_val_metrics['val_mtop1']:4.1f}%"
        )
        if eval_best_val and best_val_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_val_state.items()})
            print(f"   [Eval Select] Loaded best validation checkpoint (Epoch {best_val_epoch:02d}) for gauntlet.")

    print(
        f"   [Gauntlet] Running parallel SF pool ({sf_pool.num_workers} workers, "
        f"{games_per_elo} games/temp/elo, max_plies={max_plies})..."
    )

    orig_select = model.select_action
    elo_data = {}

    for temp in eval_temps:
        print(f"     -> Evaluating [T={temp:.1f}] ({'Deterministic Greedy' if temp == 0.0 else 'Stochastic Sampling'})...")

        def make_eval_wrapper(t_val):
            def eval_select_wrapper(boards, is_white, legal_mask, castling_rights=None, temperature=0.0):
                return orig_select(boards, is_white, legal_mask, castling_rights=castling_rights, temperature=t_val)
            return eval_select_wrapper

        model.select_action = make_eval_wrapper(temp)
        elo_data[temp] = {}

        for elo in elos:
            res_elo = evaluate_model_elo(
                model,
                sf_pool,
                elo=elo,
                games=games_per_elo,
                max_plies=max_plies,
                device=device,
            )
            elo_data[temp][elo] = res_elo
            print(f"        Elo {elo:<4d} | Score: {res_elo['score_str']:<16} | Mat: {res_elo['mat_str']}")

    model.select_action = orig_select
    cleanup_compiled()

    out_metrics = {
        "loss": final_loss,
        "top1": final_top1,
        "throughput": train_rate,
        "params": param_count,
        "elo": elo_data,
        "model": model,
        "cfg": arm_cfg,
        "best_val_epoch": best_val_epoch,
        "best_val_state": best_val_state,
        "best_val_metrics": best_val_metrics,
        "last_val_metrics": last_val_metrics,
    }
    if last_val_metrics is not None:
        reported_vm = best_val_metrics if (eval_best_val and best_val_metrics is not None) else last_val_metrics
        out_metrics["val_loss"] = reported_vm["val_loss"]
        out_metrics["val_mloss"] = reported_vm["val_mloss"]
        out_metrics["val_mtop1"] = reported_vm["val_mtop1"]

    return out_metrics


# =====================================================================
# 5. MAIN SWEEP RUNNER
# =====================================================================
def main():
    cpu_cores = os.cpu_count() or 8
    default_workers = max(2, min(cpu_cores - 2, 16))

    parser = argparse.ArgumentParser(description="Anchor vs Composable Regularizers & Natural Gradients Sweep")
    parser.add_argument("--dataset", type=str, default="data/chess/sf_dagger_3m.pt", help="Path to SF dataset")
    parser.add_argument("--val_data", type=str, default="data/chess/sf_dagger_3m_val_30k.pt", help="Optional held-out validation dataset path")
    parser.add_argument("--eval_best_val", action="store_true", help="Run SF gauntlet on best-val checkpoint instead of final epoch")
    parser.add_argument("--resume", type=str, default="", help="Pretrained bot checkpoint")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs per arm")
    parser.add_argument("--batch", type=int, default=2048, help="Batch size")
    parser.add_argument("--lr", type=float, default=1.0e-3, help="Peak learning rate")
    parser.add_argument("--compile_mode", type=str, default="reduce-overhead", choices=["reduce-overhead", "max-autotune", "default"], help="torch.compile mode")
    parser.add_argument("--games_per_elo", type=int, default=250, help="Eval games per Elo and Temperature")
    parser.add_argument("--max_plies", type=int, default=200, help="Max plies per eval game")
    parser.add_argument("--eval_workers", type=int, default=default_workers, help="Parallel SF workers")
    parser.add_argument("--eval_temps", type=float, nargs="+", default=[0.0, 0.7], help="Evaluation temperatures")
    parser.add_argument("--only", type=str, nargs="+", default=None, help="Run only matching arms")
    parser.add_argument("--skip", type=str, nargs="+", default=None, help="Skip matching arms")
    parser.add_argument("--champion_out", type=str, default="out/dialectic_patt_bot_sweep12_champion.pt", help="Champion output path")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    args = parser.parse_args()

    device, amp_dtype = setup_torch()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    seed_everything(args.seed)
    os.makedirs("out", exist_ok=True)

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset not found at '{args.dataset}'")

    print(f"\nLoading dataset from '{args.dataset}' into {device}...")
    sf_data = torch.load(args.dataset, map_location=device, weights_only=False)
    if "legal_masks" in sf_data:
        del sf_data["legal_masks"]
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sf_data["boards"] = sf_data["boards"].contiguous()
    sf_data["is_white"] = sf_data["is_white"].contiguous()
    sf_data["targets"] = sf_data["targets"].contiguous()
    if "castling_rights" in sf_data:
        sf_data["castling_rights"] = sf_data["castling_rights"].contiguous()

    print(f"Loaded {sf_data['targets'].shape[0]:,} training positions successfully.")

    val_data = None
    if args.val_data:
        if not os.path.exists(args.val_data):
            raise FileNotFoundError(f"Validation dataset not found at '{args.val_data}'")
        print(f"Loading validation dataset from '{args.val_data}' into {device}...")
        val_data = torch.load(args.val_data, map_location=device, weights_only=False)
        if "legal_masks" in val_data:
            del val_data["legal_masks"]
            if device.type == "cuda":
                torch.cuda.empty_cache()
        val_data["boards"] = val_data["boards"].contiguous()
        val_data["is_white"] = val_data["is_white"].contiguous()
        val_data["targets"] = val_data["targets"].contiguous()
        if "castling_rights" in val_data:
            val_data["castling_rights"] = val_data["castling_rights"].contiguous()
        val_data["illegal_masks"] = compute_val_illegal_masks(val_data, device)
        print(f"Loaded {val_data['targets'].shape[0]:,} validation positions (legal masks precomputed).")

    sf_exec = shutil.which("stockfish") or ("./stockfish.exe" if os.path.exists("stockfish.exe") else None)
    if not sf_exec:
        raise RuntimeError("Stockfish binary required for evaluation gauntlet.")

    test_elos = [1350, 1600]
    base_cfg = {
        "dim": 128,
        "num_tokens": 256,
        "rollout_steps": 6,
        "num_heads": 8,
        "head_dim": 32,
        "untie_rollout": True,
        "use_linear_biases": False,
        "use_geo_offset_bias": True,
        "lr": args.lr,
        "batch_size": args.batch,
        "weight_decay": 1e-4,
        "optimizer_engine": "adamw",
        "krein_gamma": 1e-4,
        "lean_delta": 0.1,
        "lean_lambda_ngd": 1.0,
        "lean_use_grms": True,
        "dropout": 0.0,
        "grad_drop_mode": "none",
        "grad_drop_p": 0.0,
        "use_perp_grad": False,
        "use_ufo": False,
        "ufo_lambda": 0.05,
        "use_anna": False,
        "anna_lambda": 0.05,
        "use_kvars_anna": False,
        "kvars_anna_lambda": 0.02,
        "kvars_anna_k_max": 128,
    }

    anchor_cfg = {
        **base_cfg,
        "dropout": 0.05,
        "grad_drop_mode": "bernoulli",
        "grad_drop_p": 0.05,
    }

    all_arms = [
        #{
        #    **anchor_cfg,
        #    "name": "1. Anchor (ActDrop 0.05 + DropGrad 0.05)",
        #},
        # --- Normal ANNA (Attn Graph) vs LM KVarsANNA (Res-MLP) on Anchor ---
        #{
        #    **anchor_cfg,
        #    "name": "2. Anchor + ANNA-Graph (Normal, λ=0.05)",
        #    "use_anna": True,
        #},
        
        #{
        #    **anchor_cfg,
        #    "name": "7. Anchor + krein5_soap ",
        #    "optimizer_engine": "lean_krein",
        #    #"use_kvars_anna": True,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "8. Anchor + krein5",
        #    "optimizer_engine": "lean_krein",
        #},
        #{
        #    **anchor_cfg,
        #    "name": "10. Anchor + krein5_soap + KVarsANNA + ufo + perp (LM, λ=0.02)",
        #    "optimizer_engine": "lean_krein",
        #    "use_kvars_anna": True,
        #    "use_perp_grad": True,
        #    "use_ufo": True,
        #    #"weight_decay": 1e-4,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "11. Anchor + krein5_soap  + ufo + perp",
        #    "optimizer_engine": "lean_krein",
        #    "use_perp_grad": True,
        #    "use_ufo": True,
        #    #"weight_decay": 1e-4,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "12. Anchor + krein5_soap  + ufo",
        #    "optimizer_engine": "lean_krein",
        #    "use_ufo": True,
        #    #"weight_decay": 1e-4,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "13. Anchor + krein5_soap + perp",
        #    "optimizer_engine": "lean_krein",
        #    "use_perp_grad": True,
        #    #"weight_decay": 1e-4,
        #},
        #{
        #    **base_cfg,
        #    "name": "14. Anchor + krein5_soap + ufo ",
        #    "optimizer_engine": "lean_krein",
        #    "use_ufo": True,
        #    #"weight_decay": 1e-4,
        #},
        {
            **base_cfg,
            "name": "15. Anchor + krein5_soap + ufo wsd ",
            "optimizer_engine": "lean_krein",
            "use_ufo": True,
            "lr_schedule":"wsd",
            #"weight_decay": 1e-4,
        },
        #{
        #    **anchor_cfg,
        #    "name": "9. Anchor + krein5_soap + KVarsANNA (LM, λ=0.02)",
        #    "optimizer_engine": "lean_krein",
        #    "use_kvars_anna": True,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "3. Anchor + KVarsANNA (LM, λ=0.02)",
        #    "use_kvars_anna": True,
        #},
        # --- UFO + PerpGrad + LeanKrein comparisons ---
        #{
        #    **anchor_cfg,
        #    "name": "20. Anchor + PerpGrad + UFO",
        #    "use_perp_grad": True,
        #    "use_ufo": True,
        #    "weight_decay": 1e-4,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "21. Anchor + LeanKrein + PerpGrad + UFO",
        #    "optimizer_engine": "lean_krein",
        #    "use_perp_grad": True,
        #    "use_ufo": True,
        #    "weight_decay": 1e-4,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "22. Anchor + LeanKrein + PerpGrad + UFO + ANNA-Graph",
        #    "optimizer_engine": "lean_krein",
        #    "use_perp_grad": True,
        #    "use_ufo": True,
        #    "use_anna": True,
        #    "weight_decay": 1e-4,
        #},
        #{
        #    **anchor_cfg,
        #    "name": "23. Anchor + LeanKrein + PerpGrad + UFO + KVarsANNA",
        #    "optimizer_engine": "lean_krein",
        #    "use_perp_grad": True,
        #    "use_ufo": True,
        #    "use_kvars_anna": True,
        #    "weight_decay": 1e-4,
        #},
    ]

    sweep_arms = select_arms(all_arms, only=args.only, skip=args.skip)
    if not sweep_arms:
        print("[Notice] No sweep arms matched filters.")
        return

    print(
        f" {len(sweep_arms)} Configs | {args.epochs} Epochs/Arm | LR: {args.lr:.1e} | Compile: {args.compile_mode} | "
        f"Eval Pool: {args.eval_workers} SF workers | Gauntlet: {args.games_per_elo} Games @ Elos {test_elos} across Temps {args.eval_temps} (Max Plies: {args.max_plies})"
    )
    print("=" * 145)

    def fmt_cell(t_dict, elo):
        if not t_dict or elo not in t_dict:
            return "N/A"
        cell = t_dict[elo]
        return f"{cell['score_str']} ({cell['mat_str'].strip()})"

    def _parse_mat(cell):
        if "mat_lead" in cell:
            return float(cell["mat_lead"])
        return float(cell.get("mat_str", "0").replace("cp", "").strip() or 0.0)

    def compute_composite_score(res):
        score = res.get("val_mtop1", res["top1"]) * 0.05
        weights = {0.0: 1.0, 0.7: 0.8}
        for temp, t_data in res["elo"].items():
            tw = weights.get(temp, 1.0)
            e13 = t_data.get(1350, {})
            e16 = t_data.get(1600, {})
            tot13 = max(1, e13.get("wins", 0) + e13.get("draws", 0) + e13.get("losses", 0))
            tot16 = max(1, e16.get("wins", 0) + e16.get("draws", 0) + e16.get("losses", 0))

            w13 = e13.get("wins", 0) / tot13
            w16 = e16.get("wins", 0) / tot16
            d13 = e13.get("draws", 0) / tot13
            d16 = e16.get("draws", 0) / tot16
            m13 = _parse_mat(e13)
            m16 = _parse_mat(e16)
            score += tw * ((w16 * 4.0) + (w13 * 2.0) + ((d13 + d16) * 0.75) + ((m13 + m16) / 1000.0 * 1.5))
        return score

    lb_cols = [
        ("Params", "params", 9, ",d"),
        ("Pos/s", "throughput", 6, ".0f"),
        ("Loss", "loss", 7, ".4f"),
        ("Top-1%", "top1", 6, ".1f"),
    ]
    if val_data is not None:
        lb_cols.extend([
            ("ValLoss", "val_loss", 7, ".4f"),
            ("ValMLoss", "val_mloss", 8, ".4f"),
            ("VMTop1%", "val_mtop1", 7, ".1f"),
            ("BestEp", "best_val_epoch", 6, "d"),
        ])
    for t in args.eval_temps:
        for e in test_elos:
            lb_cols.append((
                f"{e} (T={t:.1f})",
                lambda m, temp=t, elo=e: fmt_cell(m["elo"].get(temp, {}), elo),
                22,
                "<22",
            ))

    lb = Leaderboard(
        title="ANCHOR VS COMPOSABLE REGULARIZERS & NATURAL GRADIENTS LEADERBOARD",
        columns=lb_cols,
        name_width=52,
    )

    sf_pool = FastStockfishEvalPool(sf_exec, num_workers=args.eval_workers, hash_mb=32)
    try:
        for idx, arm in enumerate(sweep_arms):
            print(f"\n[Arm {idx + 1}/{len(sweep_arms)}] Running: {arm['name']} ...")
            seed_everything(args.seed)
            res = train_and_eval_arm(
                arm_cfg=arm,
                dataset=sf_data,
                sf_pool=sf_pool,
                val_dataset=val_data,
                eval_best_val=args.eval_best_val,
                warm_start_ckpt=args.resume,
                compile_mode=args.compile_mode,
                epochs=args.epochs,
                default_batch=args.batch,
                elos=test_elos,
                eval_temps=args.eval_temps,
                games_per_elo=args.games_per_elo,
                max_plies=args.max_plies,
                amp_dtype=amp_dtype,
                device=device,
            )

            arm_ckpt_path = f"out/sweep12_arm_{idx}.pt"
            torch.save(
                {
                    "model_state_dict": res["model"].state_dict(),
                    "config": arm,
                    "arm_name": arm["name"],
                    "results": {
                        "loss": res["loss"],
                        "top1": res["top1"],
                        "throughput": res["throughput"],
                        "best_val_epoch": res["best_val_epoch"],
                        "best_val_metrics": res["best_val_metrics"],
                        "last_val_metrics": res["last_val_metrics"],
                        "elo": res["elo"],
                    },
                },
                arm_ckpt_path,
            )

            if res["best_val_state"] is not None:
                best_arm_ckpt_path = f"out/sweep12_arm_{idx}_best_val.pt"
                torch.save(
                    {
                        "model_state_dict": res["best_val_state"],
                        "config": arm,
                        "arm_name": arm["name"],
                        "epoch": res["best_val_epoch"],
                        "val_metrics": res["best_val_metrics"],
                    },
                    best_arm_ckpt_path,
                )

            lb.add(
                name=arm["name"],
                metrics=res,
                score=compute_composite_score(res),
                payload={"arm": arm, "res": res},
            )
    finally:
        sf_pool.close()

    if not lb.rows:
        print("[Notice] No arms completed.")
        return

    ranked = lb.render()
    best = ranked[0]["payload"]
    best_model = best["res"]["model"]

    shape_metadata = {
        "dim": best_model.dim,
        "head_dim": best["arm"]["head_dim"],
        "num_heads": best["arm"]["num_heads"],
        "num_tokens": best["arm"]["num_tokens"],
        "rollout_steps": best["arm"]["rollout_steps"],
        "untie_rollout": best["arm"]["untie_rollout"],
        "use_linear_biases": best["arm"]["use_linear_biases"],
        "use_geo_offset_bias": best["arm"]["use_geo_offset_bias"],
        "dropout": best["arm"]["dropout"],
        "grad_drop_mode": best["arm"]["grad_drop_mode"],
        "grad_drop_p": best["arm"]["grad_drop_p"],
        "use_perp_grad": best["arm"]["use_perp_grad"],
        "use_ufo": best["arm"]["use_ufo"],
        "use_anna": best["arm"]["use_anna"],
        "use_kvars_anna": best["arm"]["use_kvars_anna"],
        "kvars_anna_lambda": best["arm"]["kvars_anna_lambda"],
        "kvars_anna_k_max": best["arm"]["kvars_anna_k_max"],
        "optimizer_engine": best["arm"]["optimizer_engine"],
        "lean_use_grms": best["arm"].get("lean_use_grms", True),
        "tensor_shapes": {k: list(v.shape) for k, v in best_model.state_dict().items()},
    }

    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "config": {**best["arm"], **shape_metadata},
            "arm_name": best["arm"]["name"],
            "base_checkpoint": args.resume,
        },
        args.champion_out,
    )
    print(f"\n[Champion Saved]     -> {args.champion_out} (from {best['arm']['name']})")
    if args.resume:
        print(f"[Pretrained Kept]    -> {args.resume} remains untouched.\n")


if __name__ == "__main__":
    main()