"""
benchmark_grokking.py
Live-interleaved Grokking Benchmark optimized for RTX 3060 (TF32 + Inductor).

Features:
  - Canonical modular addition: (a + b) mod 97 by default
  - Dict-based experiment configuration (comment out runs to disable)
  - WNLL (weight-norm learnable loss / memorizer attenuation)
  - UFO, ANNA, Grokfast, PerpGrad, StableMax, Krein/Kronecker optimizers
  - Cosine decay LR scheduling from parts.utils
  - Right-aligned live dashboard with mean ± std error bars
"""

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from parts.utils import cosine_decay

from optimizers.kreinadam import UnifiedKreinEntropicOptimizer

def configure_cuda_3060() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 128
        


def maybe_compile(module: nn.Module, use_compile: bool) -> nn.Module:
    if not use_compile:
        return module
    try:
        return torch.compile(
            module,
            backend="inductor",
            options={"triton.cudagraphs": False},
        )
    except Exception as e:
        print(f"[warn] torch.compile unavailable ({e}); falling back to eager.")
        return module


# ---------------------------------------------------------------------------
# Dataset: Canonical Modular Arithmetic
# ---------------------------------------------------------------------------

def make_modular_dataset(
    p: int = 97,
    op: str = "add",
    train_frac: float = 0.5,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    op_tok = p
    eq_tok = p + 1
    pairs = []
    for a in range(p):
        b_start = 1 if op == "div" else 0
        for b in range(b_start, p):
            if op == "add":
                c = (a + b) % p
            elif op == "sub":
                c = (a - b) % p
            elif op == "mul":
                c = (a * b) % p
            elif op == "div":
                c = (a * pow(b, p - 2, p)) % p
            else:
                raise ValueError(f"Unknown op: {op}")
            pairs.append(([a, op_tok, b, eq_tok], c))

    rng = random.Random(seed)
    rng.shuffle(pairs)
    split = int(len(pairs) * train_frac)

    x_all = torch.tensor([x for x, _ in pairs], dtype=torch.long)
    y_all = torch.tensor([y for _, y in pairs], dtype=torch.long)
    return x_all[:split], y_all[:split], x_all[split:], y_all[split:]


# ---------------------------------------------------------------------------
# Model Components: WNLL, Transformer, UFO
# ---------------------------------------------------------------------------

wn = torch.nn.utils.parametrizations.weight_norm

class WNormLearnLoss(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            wn(nn.Linear(embed_dim, embed_dim * 2, bias=False), dim=None),
            nn.GELU(),
            wn(nn.Linear(embed_dim * 2, 1, bias=False)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(x))

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        # Buffers only retained for when explicit weights are explicitly requested
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)
        tril_r, tril_c = torch.tril_indices(seq_len, seq_len)
        self.register_buffer("tril_r", tril_r, persistent=False)
        self.register_buffer("tril_c", tril_c, persistent=False)

    def forward(
        self, x: torch.Tensor, need_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, C = x.shape

        # Efficient single reshape & unbind for Q, K, V
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each: (B, n_heads, T, d_head)

        if not need_weights:
            # --- Fused SDPA Fast Path ---
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            causal_edges = None
        else:
            # --- Fallback for UFO/ANNA attention alignment ---
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
            scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out = attn @ v
            causal_edges = attn[:, :, self.tril_r, self.tril_c].reshape(B, -1)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        return out, causal_edges


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, seq_len: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, seq_len=seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d_model)

    def forward(
        self, x: torch.Tensor, need_weights: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        attn_out, causal_edges = self.attn(self.ln1(x), need_weights=need_weights)
        x = x + attn_out
        mlp_hidden = F.relu(self.fc1(self.ln2(x)))
        x = x + self.fc2(mlp_hidden)
        return x, mlp_hidden[:, -1, :], causal_edges


class GrokTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_mlp: int = 512,
        n_layers: int = 2,
        seq_len: int = 4,
        use_wnll: bool = False,
        need_attn_weights: bool = False,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_mlp, seq_len) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes, bias=False)
        self.wnll = WNormLearnLoss(d_model) if use_wnll else None
        self.need_attn_weights = need_attn_weights

    def forward(
        self, idx: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[Optional[torch.Tensor]], Optional[torch.Tensor]]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)

        mlp_acts, attn_edges = [], []
        for blk in self.blocks:
            x, h_mlp, edges = blk(x, need_weights=self.need_attn_weights)
            mlp_acts.append(h_mlp)
            attn_edges.append(edges)

        x_last = x[:, -1, :]
        wnl = self.wnll(x_last) if self.wnll is not None else None
        logits = self.head(self.ln_f(x_last))
        return logits, mlp_acts, attn_edges, wnl


# ---------------------------------------------------------------------------
# Auxiliary Representation Methods (UFO, ANNA, PerpGrad, Grokfast, StableMax)
# ---------------------------------------------------------------------------

def stablemax_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    logits_f32 = logits.float()
    s = torch.where(logits_f32 < 0, 1.0 / (1.0 - logits_f32 + eps), logits_f32 + 1.0)
    probs = s / s.sum(dim=-1, keepdim=True)
    target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    return -torch.log(target_probs.clamp_min(eps)).mean()


@torch.no_grad()
def apply_grokfast_ema(
    model: nn.Module,
    ema_grads: Optional[Dict[str, torch.Tensor]],
    alpha: float = 0.98,
    lamb: float = 2.0,
) -> Dict[str, torch.Tensor]:
    if ema_grads is None:
        ema_grads = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if name not in ema_grads:
            ema_grads[name] = p.grad.detach().clone()
        else:
            ema_grads[name].mul_(alpha).add_(p.grad, alpha=1.0 - alpha)
        p.grad.add_(ema_grads[name], alpha=lamb)
    return ema_grads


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
    def __init__(self, rep_dim: int, n_layers: int, hidden_dim: int = 64, bottleneck_dim: int = 4):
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


def ufo_aux_loss(reps: List[torch.Tensor], ufo: IntercomponentUFO) -> torch.Tensor:
    for p in ufo.parameters():
        p.requires_grad_(False)
    losses = []
    for l_idx, h in enumerate(reps):
        r = zscore_columns(h.float())
        losses.append(F.mse_loss(ufo(r, l_idx), r))
    return torch.stack(losses).mean()


def ufo_selective_step(
    reps: List[torch.Tensor],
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


def anna_loss(reps: List[torch.Tensor], k_first: int = 384, k_last: int = 5, eps: float = 1e-6) -> torch.Tensor:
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
# 1. Config & Experiment Registry
# =====================================================================

@dataclass(frozen=True)
class ExperimentConfig:
    method: str
    weight_decay: float = 0.0
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 200
    lr_decay_iters: int = 30000
    use_cosine_lr: bool = False
    # WNLL
    use_wnll: bool = False
    wnll_chaos_cap: float = 0.99
    # UFO
    ufo_lambda: float = 0.3
    ufo_warmup: int = 1000
    ufo_sel_decay: int = 20000
    # ANNA
    anna_lambda: float = 1.0
    anna_start: int = 1000
    anna_ramp: int = 1000
    # Krein
    krein_gamma: float = 1e-4
    krein_beta_cov: float = 0.9
    krein_steps_ns: int = 5


BASE_CFG = ExperimentConfig(method="baseline")

# Comment out any experiment you don't want to run
EXPERIMENTS: Dict[str, ExperimentConfig] = {
    # 1. Weight Decay Baselines
    #"no_wd":        replace(BASE_CFG, method="no_wd", weight_decay=0.0),
    #"wd_small":     replace(BASE_CFG, method="wd_small", weight_decay=0.03),
    #"wd_heavy":     replace(BASE_CFG, method="wd_heavy", weight_decay=1.0),
#
    ## 2. Learned Memorizer Attenuation (WNLL)
    ##"wnll":         replace(BASE_CFG, method="wnll", weight_decay=0.0, use_wnll=True),
#
    ## 3. Grokking & Gradient Geometries
    #"grokfast_ema": replace(BASE_CFG, method="grokfast_ema", weight_decay=0.01),
    #"perp_grad":    replace(BASE_CFG, method="perp_grad", weight_decay=0.0),
    #"stablemax":    replace(BASE_CFG, method="stablemax", weight_decay=0.0, lr=5e-4),

    # 4. Representation Compression & Alignment
    #"ufo_attn":     replace(BASE_CFG, method="ufo_attn", weight_decay=0.0),
    #"ufo_mlp":      replace(BASE_CFG, method="ufo_mlp", weight_decay=0.0),
    #"anna_attn":    replace(BASE_CFG, method="anna_attn", weight_decay=0.0),

    # 5. Natural Gradient / Matrix Whitening
    #"krein":        replace(BASE_CFG, method="krein", weight_decay=0.0, lr=1e-4),
    #"krein_only":        replace(BASE_CFG, method="krein_only", weight_decay=0.0, lr=1e-4),
    #"kk_adam":      replace(BASE_CFG, method="krein_adam", weight_decay=0.0),
    #"kron":         replace(BASE_CFG, method="kron", weight_decay=0.0, lr=1e-4),
}


# ---------------------------------------------------------------------------
# Interleaved Run Execution State
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    method: str
    seed: int
    steps_run: int
    grokked: bool
    sustained_grokked: bool
    memorize_step: Optional[int]
    grok_step: Optional[int]
    sustained_grok_step: Optional[int]
    final_train_acc: float
    final_val_acc: float
    peak_val_acc: float
    wall_time_s: float


class RunState:
    def __init__(
        self,
        exp_name: str,
        cfg: ExperimentConfig,
        seed: int,
        args: argparse.Namespace,
        device: torch.device,
        rep_dims: Dict[str, int],
    ):
        self.exp_name = exp_name
        self.cfg = cfg
        self.seed = seed
        self.args = args
        self.device = device
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        need_attn = cfg.method in {"ufo_attn", "anna_attn"}
        raw_model = GrokTransformer(
            vocab_size=args.p + 2,
            num_classes=args.p,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_mlp=args.d_mlp,
            n_layers=args.n_layers,
            seq_len=4,
            use_wnll=cfg.use_wnll,
            need_attn_weights=need_attn,
        ).to(device)
        self.model = maybe_compile(raw_model, args.compile)

        use_fused = device.type == "cuda"
        if cfg.method == "kron":
            self.optimizer = UnifiedKreinEntropicOptimizer(
                self.model.parameters(),
                lr=cfg.lr,
                beta1=0.9,
                beta_cov=cfg.krein_beta_cov,
                alpha=0.5,
                steps_ns=cfg.krein_steps_ns,
                gamma=cfg.krein_gamma,
                weight_decay=cfg.weight_decay,
                use_adam=False,
                use_kron=True,
                use_krein_space=False,
                use_grms=True,
            )
        elif cfg.method == "krein_adam":
            self.optimizer = UnifiedKreinEntropicOptimizer(
                self.model.parameters(),
                lr=cfg.lr,
                beta1=0.9,
                beta2=0.98,
                beta_cov=0.1,
                alpha=0.5,
                steps_ns=2,
                gamma=cfg.krein_gamma,
                weight_decay=cfg.weight_decay,
                use_adam=True,
                use_kron=True,
                use_krein_space=True,
                use_grms=True,
            )
        elif cfg.method == "krein":
            self.optimizer = UnifiedKreinEntropicOptimizer(
                self.model.parameters(),
                lr=cfg.lr,
                beta1=0.9,
                beta2=0.98,
                beta_cov=0.1,
                alpha=0.5,
                steps_ns=2,
                gamma=cfg.krein_gamma,
                weight_decay=cfg.weight_decay,
                use_adam=False,
                use_kron=True,
                use_krein_space=True,
                use_grms=True,
            )
        elif cfg.method == "krein_only":
            self.optimizer = UnifiedKreinEntropicOptimizer(
                self.model.parameters(),
                lr=cfg.lr,
                beta1=0.9,
                beta2=0.98,
                beta_cov=0.1,
                alpha=0.5,
                steps_ns=2,
                gamma=cfg.krein_gamma,
                weight_decay=cfg.weight_decay,
                use_adam=False,
                use_kron=False,
                use_krein_space=True,
                use_grms=True,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=cfg.lr,
                betas=(0.9, 0.98),
                weight_decay=cfg.weight_decay,
                fused=use_fused,
            )

        self.ema_grads = None
        self.ufo = None
        self.ufo_opt = None
        if cfg.method in {"ufo_attn", "ufo_mlp"}:
            key = "attn" if cfg.method == "ufo_attn" else "mlp"
            raw_ufo = IntercomponentUFO(
                rep_dim=rep_dims[key],
                n_layers=args.n_layers,
                hidden_dim=64,
                bottleneck_dim=4,
            ).to(device)
            self.ufo = maybe_compile(raw_ufo, args.compile)
            self.ufo_opt = torch.optim.Adam(self.ufo.parameters(), lr=1e-3, fused=use_fused)

        self.step = 0
        self.done = False
        self.memorize_step: Optional[int] = None
        self.grok_step: Optional[int] = None
        self.sustained_grok_step: Optional[int] = None
        self.sustained_hits = 0
        self.train_acc = 0.0
        self.val_acc = 0.0
        self.peak_val_acc = 0.0
        self.active_time_s = 0.0

    def step_chunk(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        batch_indices: torch.Tensor,
    ) -> None:
        if self.done:
            return
        t0 = time.perf_counter()
        self.model.train()
        cfg = self.cfg

        # Pre-slice chunk tensors in single GPU indexing op
        bx_all = train_x[batch_indices]
        by_all = train_y[batch_indices]

        for i in range(bx_all.shape[0]):
            self.step += 1
            bx = bx_all[i]
            by = by_all[i]

            if cfg.use_cosine_lr:
                cur_lr = cosine_decay(self.step, cfg.lr, cfg.min_lr, cfg.lr_decay_iters, cfg.warmup_iters)
                for g in self.optimizer.param_groups:
                    g["lr"] = cur_lr

            logits, mlp_acts, attn_edges, wnl = self.model(bx)

            if cfg.method == "stablemax":
                loss = stablemax_cross_entropy(logits, by)
            elif cfg.use_wnll and wnl is not None:
                ce_per_sample = F.cross_entropy(logits, by, reduction="none")
                chaos = ((1.0 - wnl.detach()) / 2.0).mean() * cfg.wnll_chaos_cap
                loss = (ce_per_sample / (1.0 + wnl.detach().squeeze(-1) * chaos)).mean() + wnl.mean()
            else:
                loss = F.cross_entropy(logits, by)

            if cfg.method in {"ufo_attn", "ufo_mlp"}:
                reps = attn_edges if cfg.method == "ufo_attn" else mlp_acts
                lam = cfg.ufo_lambda * min(1.0, self.step / max(1, cfg.ufo_warmup))
                if lam > 0.0:
                    loss = loss + lam * ufo_aux_loss(reps, self.ufo)
            elif cfg.method == "anna_attn" and self.step > cfg.anna_start:
                ramp = min(1.0, (self.step - cfg.anna_start) / max(1, cfg.anna_ramp))
                loss = loss + cfg.anna_lambda * ramp * anna_loss(attn_edges)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if cfg.method == "grokfast_ema":
                self.ema_grads = apply_grokfast_ema(self.model, self.ema_grads, alpha=0.98, lamb=2.0)
            elif cfg.method == "perp_grad":
                apply_perp_grad(self.model)

            self.optimizer.step()

            if cfg.method in {"ufo_attn", "ufo_mlp"}:
                reps = attn_edges if cfg.method == "ufo_attn" else mlp_acts
                sel = max(0.1, 1.0 - 0.9 * (self.step / max(1, cfg.ufo_sel_decay)))
                ufo_selective_step(reps, self.ufo, self.ufo_opt, selectivity=sel)

        self.active_time_s += time.perf_counter() - t0

    @torch.inference_mode()
    def evaluate(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        val_x: torch.Tensor,
        val_y: torch.Tensor,
    ) -> None:
        if self.done:
            return
        t0 = time.perf_counter()
        self.model.eval()

        def _acc(x: torch.Tensor, y: torch.Tensor) -> float:
            correct = 0
            for i in range(0, x.shape[0], 2048):
                logits, _, _, _ = self.model(x[i : i + 2048])
                correct += int((logits.argmax(dim=-1) == y[i : i + 2048]).sum().item())
            return correct / x.shape[0]

        self.train_acc = _acc(train_x, train_y)
        self.val_acc = _acc(val_x, val_y)
        self.peak_val_acc = max(self.peak_val_acc, self.val_acc)

        if self.memorize_step is None and self.train_acc >= 0.99:
            self.memorize_step = self.step

        if self.val_acc >= 0.99:
            if self.grok_step is None:
                self.grok_step = self.step
            self.sustained_hits += 1
            if self.sustained_hits >= self.args.sustained_k and self.sustained_grok_step is None:
                self.sustained_grok_step = self.step
                if not self.args.no_early_finish:
                    self.done = True
        else:
            self.sustained_hits = 0

        if self.step >= self.args.max_steps:
            self.done = True
        self.active_time_s += time.perf_counter() - t0

    def to_result(self) -> RunResult:
        return RunResult(
            method=self.exp_name,
            seed=self.seed,
            steps_run=self.step,
            grokked=self.grok_step is not None,
            sustained_grokked=self.sustained_grok_step is not None,
            memorize_step=self.memorize_step,
            grok_step=self.grok_step,
            sustained_grok_step=self.sustained_grok_step,
            final_train_acc=round(self.train_acc, 4),
            final_val_acc=round(self.val_acc, 4),
            peak_val_acc=round(self.peak_val_acc, 4),
            wall_time_s=round(self.active_time_s, 2),
        )


# ---------------------------------------------------------------------------
# Dashboard Formatting
# ---------------------------------------------------------------------------

def _mean_std(vals: List[float]) -> Tuple[float, float]:
    m = sum(vals) / len(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s

def fmt_pct_err(vals: List[float]) -> str:
    if not vals:
        return f"{'-':>13}"
    m, s = _mean_std(vals)
    return f"{m * 100:5.1f} ± {s * 100:4.1f}%"

def fmt_step_err(vals: List[int]) -> str:
    if not vals:
        return f"{'-':>14}"
    m, s = _mean_std([float(v) for v in vals])
    return f"{m:6.0f} ± {s:5.0f}"

def fmt_grok_err(vals: List[int], total_seeds: int) -> str:
    return f"{f'{len(vals)}/{total_seeds}':<4}{fmt_step_err(vals)}"

def render_dashboard(
    runs: List[RunState],
    exp_names: List[str],
    args: argparse.Namespace,
    device: torch.device,
    elapsed_total: float,
    clear_screen: bool,
) -> None:
    by_exp: Dict[str, List[RunState]] = {name: [] for name in exp_names}
    for r in runs:
        by_exp[r.exp_name].append(r)

    max_step = max((r.step for r in runs), default=0)
    active = sum(1 for r in runs if not r.done)

    lines = ["\033[2J\033[H"] if clear_screen else []
    lines.append(
        f"Grokking Benchmark | {device} | {args.op} mod {args.p} | "
        f"step {max_step}/{args.max_steps} | active {active}/{len(runs)} | "
        f"elapsed {elapsed_total:.1f}s  (Ctrl+C stops cleanly)"
    )
    lines.append(
        f"{'Experiment':<15} {'Step':>7} {'Train %':>13} {'Val %':>13} {'Peak Val %':>13} "
        f"{'Mem Step':>14} {'1st Grok':>18} {'Sust Grok':>18} {'ms/st':>6}"
    )

    for name in exp_names:
        rs = by_exp[name]
        n = len(rs)
        cur_step = max(r.step for r in rs)
        step_str = "done" if all(r.done for r in rs) else str(cur_step)

        tr_str = fmt_pct_err([r.train_acc for r in rs])
        va_str = fmt_pct_err([r.val_acc for r in rs])
        pk_str = fmt_pct_err([r.peak_val_acc for r in rs])
        mem_str = fmt_step_err([r.memorize_step for r in rs if r.memorize_step is not None])
        g1_str = fmt_grok_err([r.grok_step for r in rs if r.grok_step is not None], n)
        gs_str = fmt_grok_err([r.sustained_grok_step for r in rs if r.sustained_grok_step is not None], n)

        tot_steps = sum(r.step for r in rs)
        tot_ms = sum(r.active_time_s for r in rs) * 1000.0
        ms_per_step = tot_ms / max(1, tot_steps)

        lines.append(
            f"{name:<15} {step_str:>7} {tr_str} {va_str} {pk_str} "
            f"{mem_str} {g1_str} {gs_str} {ms_per_step:6.2f}"
        )

    lines.append("Per-seed status (val%@grok):")
    for name in exp_names:
        parts = []
        for r in by_exp[name]:
            tag = f"G{r.sustained_grok_step}" if r.sustained_grok_step else (
                f"g{r.grok_step}" if r.grok_step else ("D" if r.done else "")
            )
            suffix = f"[{tag}]" if tag else ""
            parts.append(f"s{r.seed}:{r.val_acc*100:5.1f}%{suffix}")
        lines.append(f"  {name:<15} | " + "  ".join(parts))
    

    out = "\n".join(lines)
    if clear_screen:
        sys.stdout.write(out + "\n")
        sys.stdout.flush()
    else:
        print(out, flush=True)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Grokking Benchmark (Canonical Modulo Addition).")
    p.add_argument("--op", type=str, default="add", choices=["add", "sub", "mul", "div"])
    p.add_argument("--p", type=int, default=97)
    p.add_argument("--train-frac", type=float, default=0.5)
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-mlp", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-steps", type=int, default=40000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--sustained-k", type=int, default=5)
    p.add_argument("--no-early-finish", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-clear", action="store_true")
    p.add_argument("--out-prefix", type=str, default="out/grok_benchmark")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.compile = not args.no_compile
    configure_cuda_3060()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    active_experiments = {}
    for name, cfg in EXPERIMENTS.items():
        active_experiments[name] = cfg

    train_x, train_y, val_x, val_y = make_modular_dataset(
        p=args.p, op=args.op, train_frac=args.train_frac, seed=args.data_seed
    )
    train_x, train_y = train_x.to(device), train_y.to(device)
    val_x, val_y = val_x.to(device), val_y.to(device)

    # Probe representation dims for UFO
    probe = GrokTransformer(
        vocab_size=args.p + 2,
        num_classes=args.p,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_mlp=args.d_mlp,
        n_layers=args.n_layers,
        seq_len=4,
        need_attn_weights=True,
    ).to(device)
    with torch.no_grad():
        _, p_mlp, p_attn, _ = probe(train_x[:2])
    rep_dims = {"mlp": p_mlp[0].shape[-1], "attn": p_attn[0].shape[-1]}
    del probe

    exp_names = list(active_experiments.keys())
    print(f"Initializing {len(exp_names) * len(args.seeds)} runs on {device} ({args.op} mod {args.p})...")

    runs: List[RunState] = [
        RunState(name, cfg, s, args, device, rep_dims)
        for name, cfg in active_experiments.items()
        for s in args.seeds
    ]

    n_train = train_x.shape[0]
    bs = min(args.batch_size, n_train)
    use_ansi_clear = (not args.no_clear) and sys.stdout.isatty()
    t_start = time.perf_counter()

    try:
        while any(not r.done for r in runs):
            cur_min = min(r.step for r in runs if not r.done)
            chunk = min(args.eval_every, args.max_steps - cur_min)
            if chunk <= 0:
                break

            seed_batches = {
                s: torch.randint(0, n_train, (chunk, bs), device=device)
                for s in args.seeds
            }

            for r in runs:
                if r.done:
                    continue
                rem = min(chunk, args.max_steps - r.step)
                r.step_chunk(train_x, train_y, seed_batches[r.seed][:rem])
                r.evaluate(train_x, train_y, val_x, val_y)

            render_dashboard(
                runs=runs,
                exp_names=exp_names,
                args=args,
                device=device,
                elapsed_total=time.perf_counter() - t_start,
                clear_screen=use_ansi_clear,
            )

    except KeyboardInterrupt:
        print("\n[Interrupted — writing current stats...]")
        render_dashboard(
            runs=runs,
            exp_names=exp_names,
            args=args,
            device=device,
            elapsed_total=time.perf_counter() - t_start,
            clear_screen=False,
        )

    results = [r.to_result() for r in runs]
    with open(f"{args.out_prefix}.json", "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    if results:
        with open(f"{args.out_prefix}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader()
            writer.writerows(asdict(r) for r in results)
    print(f"\nSaved {args.out_prefix}.json and {args.out_prefix}.csv")


if __name__ == "__main__":
    main()