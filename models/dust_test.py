from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kmeans_v11,
    warmup_kmeans_graphs,
    warmup_polish_graphs,
    kvars_fit,
    kvars_predict,
    kvars_reproject_step,
)
from optimizers.triton_poincare_soap import (
    PoincareSOAPOptimizer,
    lean_entropic_ngd_step,
    _init_eigenbasis,
    _qr_step_basis,
)
import parts.utils as utils

torch._inductor.config.disable_cpp_codegen = True
torch._inductor.config.triton.cudagraphs = False
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.accumulated_cache_size_limit = 1024


# ==========================================
# 0. LOG TEE (out/runs/{filename}_{date}.log)
# ==========================================
class _TeeStream:
    def __init__(self, stream, log_file):
        self._stream = stream
        self._log_file = log_file

    def write(self, data: str):
        self._stream.write(data)
        self._log_file.write(data)
        if "\n" in data:
            self._stream.flush()
            self._log_file.flush()

    def flush(self):
        self._stream.flush()
        self._log_file.flush()

    def isatty(self):
        return self._stream.isatty()

    def fileno(self):
        return self._stream.fileno()


def setup_run_logger(out_dir: str = "out/runs") -> tuple[Path, object]:
    os.makedirs(out_dir, exist_ok=True)
    stem = Path(__file__).stem
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(out_dir) / f"{stem}_{stamp}.log"
    log_fh = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.__stdout__, log_fh)
    sys.stderr = _TeeStream(sys.__stderr__, log_fh)
    return log_path, log_fh


# ==========================================
# 1. CONFIG & EXPERIMENTS
# ==========================================
@dataclass(frozen=True)
class Config:
    dataset: str = "owt"
    data_dir: str = "./data"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 1337
    use_bf16: bool = False
    use_compile: bool = True

    # GPT + ZipfHead
    block_size: int = 64
    owt_batch_size: int = 64
    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 256
    mlp_hidden_dim: int = 1024
    bias: bool = False
    pert_attn: bool = False
    pert_head: bool = True

    # Zipf-Routed Vocab Head
    zipf_cluster_algo: str = "kmeans_poinc"
    v11_k_coarse: int = 32
    v11_slack: float = 1.10
    v11_sub_n: int = 16384
    tree_depth: int = 8
    k_bank: int = 4096
    k_heavy: int = 1024
    route_chunk_size: int = 2048
    polish_steps: int = 3
    v11_interval: int = 1000
    early_warmup_steps: tuple[int, ...] = (1, 2, 5, 25, 100)
    head_slab_size: int = 256
    head_sel_slabs: int = 3

    # Training & Poincare-SOAP
    opt: str = "soap"
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 50
    beta1: float = 0.9
    beta2: float = 0.999
    beta_cov: float = 0.95
    weight_decay: float = 1e-4
    use_grms: bool = True
    use_soap: bool = True
    kron_freq: int = 20
    q_init_step: int = 10
    max_kron_dim: int = 2048
    gamma: float = 1e-4
    delta: float = 0.1
    lambda_ngd: float = 1.0
    max_iters: int = 5000
    eval_interval: int = 1000
    nan_check_step: int = 100
    eval_iters: int = 20
    chunk_steps: int = 1000

    # Stream emulation
    stream: str = "iid"
    continual_regimes: int = 4

    # DUST perturbation
    pop_pairs: int = 4
    sigma: float = 0.05
    sigma_head: float = 0.02
    credit_decay: float = 0.0
    max_downstream_blocks: int = 1

    # KVars Zipf + Spectral R^2 Engine
    zipf_buf_size: int = 2048
    zipf_k_init: int = 32
    zipf_k_max: int = 64
    zipf_reproj: int = 50
    zipf_proj_dim: int = 64
    r2_shrink_n0: float = 16.0
    r2_hist_decay: float = 0.15
    r2_max_blend: float = 0.50
    continual_replay_weight: float = 0.10
    ewc_lambda: float = 0.05

    # Variant mode
    mode: str = "reg_dust"


BASE_CFG = Config()

EXPERIMENTS: dict[str, tuple[bool, Config]] = {
    "backprop":  (True, replace(BASE_CFG, mode="backprop")),
    "reg_dust":  (True, replace(BASE_CFG, mode="reg_dust")),
    "r2_only":   (True, replace(BASE_CFG, mode="r2_only")),
    "zipf_only": (True, replace(BASE_CFG, mode="zipf_only")),
    "zipf_r2":   (True, replace(BASE_CFG, mode="zipf_r2")),
}


def get_lr(it: int, cfg: Config) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    if cfg.max_iters <= cfg.warmup_iters:
        return cfg.learning_rate
    decay = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (cfg.learning_rate - cfg.min_lr)


def zscore_columns(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    return (x - mean) / (std + eps)


# ==========================================
# 2. STATIC-SHAPE COMPILED KERNELS
# ==========================================
def _block_fwd_impl(
    x: torch.Tensor,
    ln1_w: torch.Tensor, ln1_b: torch.Tensor,
    qkv_w: torch.Tensor, qkv_b: torch.Tensor | None,
    aproj_w: torch.Tensor, aproj_b: torch.Tensor | None,
    ln2_w: torch.Tensor, ln2_b: torch.Tensor,
    fc_w: torch.Tensor, fc_b: torch.Tensor | None,
    mproj_w: torch.Tensor, mproj_b: torch.Tensor | None,
    n_head: int, head_dim: int,
) -> torch.Tensor:
    B, T, C = x.shape
    ln1_x = F.layer_norm(x, (C,), ln1_w, ln1_b)
    q, k, v = F.linear(ln1_x, qkv_w, qkv_b).chunk(3, dim=-1)
    y = F.scaled_dot_product_attention(
        q.view(B, T, n_head, head_dim).transpose(1, 2),
        k.view(B, T, n_head, head_dim).transpose(1, 2),
        v.view(B, T, n_head, head_dim).transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2).contiguous().view(B, T, C)
    x_mid = x + F.linear(y, aproj_w, aproj_b)
    ln2_x = F.layer_norm(x_mid, (C,), ln2_w, ln2_b)
    mlp_h = F.gelu(F.linear(ln2_x, fc_w, fc_b))
    return x_mid + F.linear(mlp_h, mproj_w, mproj_b)


def _block_cached_impl(
    x: torch.Tensor,
    ln1_w: torch.Tensor, ln1_b: torch.Tensor,
    qkv_w: torch.Tensor, qkv_b: torch.Tensor | None,
    aproj_w: torch.Tensor, aproj_b: torch.Tensor | None,
    ln2_w: torch.Tensor, ln2_b: torch.Tensor,
    fc_w: torch.Tensor, fc_b: torch.Tensor | None,
    mproj_w: torch.Tensor, mproj_b: torch.Tensor | None,
    n_head: int, head_dim: int,
):
    B, T, C = x.shape
    ln1_x = F.layer_norm(x, (C,), ln1_w, ln1_b)
    qkv = F.linear(ln1_x, qkv_w, qkv_b)
    q, k, v = qkv.chunk(3, dim=-1)
    attn_y = F.scaled_dot_product_attention(
        q.view(B, T, n_head, head_dim).transpose(1, 2),
        k.view(B, T, n_head, head_dim).transpose(1, 2),
        v.view(B, T, n_head, head_dim).transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2).contiguous().view(B, T, C)
    attn_proj_z = F.linear(attn_y, aproj_w, aproj_b)
    x_mid = x + attn_proj_z
    ln2_x = F.layer_norm(x_mid, (C,), ln2_w, ln2_b)
    fc_z = F.linear(ln2_x, fc_w, fc_b)
    mlp_h = F.gelu(fc_z)
    proj_z = F.linear(mlp_h, mproj_w, mproj_b)
    x_next = x_mid + proj_z
    return x_next, ln1_x, qkv, attn_y, attn_proj_z, x_mid, ln2_x, fc_z, mlp_h, proj_z


def _make_pert_isotropic_impl(z_clean: torch.Tensor, P: int, B: int, T: int, sigma: float):
    N, D = B * T, z_clean.shape[-1]
    zc = z_clean.reshape(1, N, D)
    xi = torch.randn(P, N, D, device=z_clean.device, dtype=torch.float32)
    qs = []
    for p in range(P):
        v = xi[p]
        for q in qs:
            v = v - (v * q).sum(dim=-1, keepdim=True) * q
        v = v * torch.rsqrt((v * v).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        qs.append(v)
    xi_orth = (torch.stack(qs, dim=0) * math.sqrt(float(D))).to(z_clean.dtype)
    delta = xi_orth * sigma
    zp = torch.stack((zc + delta, zc - delta), dim=0).reshape(2 * P * B, T, D)
    return zp, xi_orth


def _mlp_fc_res_impl(
    fc_p: torch.Tensor,
    x_mid: torch.Tensor,
    mproj_w: torch.Tensor,
    mproj_b: torch.Tensor | None,
    two_P: int, B: int, T: int,
) -> torch.Tensor:
    proj = F.linear(F.gelu(fc_p), mproj_w, mproj_b)
    return (x_mid.unsqueeze(0) + proj.view(two_P, B, T, -1)).reshape(two_P * B, T, -1)


def _attn_qkv_res_impl(
    qkv_p: torch.Tensor,
    x_in: torch.Tensor,
    aproj_w: torch.Tensor, aproj_b: torch.Tensor | None,
    ln2_w: torch.Tensor, ln2_b: torch.Tensor,
    fc_w: torch.Tensor, fc_b: torch.Tensor | None,
    mproj_w: torch.Tensor, mproj_b: torch.Tensor | None,
    n_head: int, head_dim: int, two_P: int, B: int, T: int,
) -> torch.Tensor:
    C = x_in.shape[-1]
    q, k, v = qkv_p.chunk(3, dim=-1)
    y = F.scaled_dot_product_attention(
        q.view(two_P * B, T, n_head, head_dim).transpose(1, 2),
        k.view(two_P * B, T, n_head, head_dim).transpose(1, 2),
        v.view(two_P * B, T, n_head, head_dim).transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2).contiguous().view(two_P * B, T, C)
    x_mid = (x_in.unsqueeze(0) + F.linear(y, aproj_w, aproj_b).view(two_P, B, T, C)).reshape(two_P * B, T, C)
    ln2_x = F.layer_norm(x_mid, (C,), ln2_w, ln2_b)
    return x_mid + F.linear(F.gelu(F.linear(ln2_x, fc_w, fc_b)), mproj_w, mproj_b)


def _attn_proj_res_impl(
    x_mid: torch.Tensor,
    ln2_w: torch.Tensor, ln2_b: torch.Tensor,
    fc_w: torch.Tensor, fc_b: torch.Tensor | None,
    mproj_w: torch.Tensor, mproj_b: torch.Tensor | None,
) -> torch.Tensor:
    C = x_mid.shape[-1]
    ln2_x = F.layer_norm(x_mid, (C,), ln2_w, ln2_b)
    return x_mid + F.linear(F.gelu(F.linear(ln2_x, fc_w, fc_b)), mproj_w, mproj_b)


def _eval_zipf_chunk_impl(
    h_slice: torch.Tensor,
    sub_c: torch.Tensor,
    pos_c: torch.Tensor,
    log_w: torch.Tensor,
) -> torch.Tensor:
    M_draws, c_len, C = h_slice.shape
    h_c = h_slice.reshape(M_draws * c_len, C)
    bank_logits = (h_c @ sub_c.T).float().view(M_draws, c_len, -1) + log_w.unsqueeze(0)
    bank_lse = torch.logsumexp(bank_logits, dim=-1)
    pos_score = torch.bmm(
        h_slice.transpose(0, 1).float(),
        pos_c.float().unsqueeze(-1),
    ).squeeze(-1).transpose(0, 1)
    return torch.logaddexp(pos_score, bank_lse) - pos_score


def _head_subchunk_sel_impl(
    z_w_sel: torch.Tensor,
    log_Z_rest_sel: torch.Tensor,
    h_c: torch.Tensor,
    xi_all: torch.Tensor,
    sel_idx: torch.Tensor,
    sel_w: torch.Tensor,
    n_full: int,
    sigma_head: float,
    inv_2sigma: float,
    inv_P_N: float,
) -> torch.Tensor:
    sc_len, m_sel, P, slab_size = xi_all.shape
    xr = xi_all.reshape(sc_len * m_sel, P, slab_size)
    qs = []
    for p in range(P):
        v = xr[:, p, :]
        for q in qs:
            v = v - (v * q).sum(dim=-1, keepdim=True) * q
        v = v * torch.rsqrt((v * v).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        qs.append(v)
    xi_orth = (torch.stack(qs, dim=1) * math.sqrt(float(slab_size))).reshape(sc_len, m_sel, P, slab_size)

    delta = sigma_head * xi_orth
    lse_p = torch.logsumexp(z_w_sel + delta, dim=-1)
    lse_m = torch.logsumexp(z_w_sel - delta, dim=-1)
    lzr = log_Z_rest_sel.squeeze(-1)
    dl = (torch.logaddexp(lzr, lse_p) - torch.logaddexp(lzr, lse_m)) * inv_2sigma

    e_hat_sel = torch.bmm(
        dl.reshape(sc_len * m_sel, 1, P),
        xi_orth.reshape(sc_len * m_sel, P, slab_size),
    ).reshape(sc_len, m_sel, slab_size) * sel_w.unsqueeze(-1)

    e_full = torch.zeros((sc_len, n_full, slab_size), device=h_c.device, dtype=torch.float32)
    e_full.scatter_add_(1, sel_idx.unsqueeze(-1).expand(-1, -1, slab_size), e_hat_sel)
    return (e_full.reshape(sc_len, n_full * slab_size).T @ h_c.float()) * inv_P_N


_block_fwd_comp = torch.compile(_block_fwd_impl)
_block_cached_comp = torch.compile(_block_cached_impl)
_make_pert_isotropic_comp = torch.compile(_make_pert_isotropic_impl)
_mlp_fc_res_comp = torch.compile(_mlp_fc_res_impl)
_attn_qkv_res_comp = torch.compile(_attn_qkv_res_impl)
_attn_proj_res_comp = torch.compile(_attn_proj_res_impl)
_eval_zipf_chunk_comp = torch.compile(_eval_zipf_chunk_impl)
_head_subchunk_sel_comp = torch.compile(_head_subchunk_sel_impl)


# ==========================================
# 3. KVars ZIPF + SPECTRAL R^2 HISTORY ENGINE
# ==========================================
class HeadSteinBank:
    """Historical positive-logit Stein CV for lm_head slabs."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.mu_pos = torch.tensor(0.0, device=self.dev)
        self.dot_ema = torch.tensor(0.0, device=self.dev)
        self.n2_ema = torch.tensor(0.0, device=self.dev)
        self._half_t = torch.tensor(0.5, device=self.dev)
        self.n_steps = 0

    @torch.no_grad()
    def get_beta_mu_tensors(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.n_steps < 2:
            return None, None
        if self.cfg.mode == "zipf_only":
            return self._half_t, self.mu_pos
        shrink = self.n_steps / (self.n_steps + self.cfg.r2_shrink_n0)
        beta = torch.clamp(self.dot_ema / (self.n2_ema + 1e-8), 0.0, 1.0) * shrink
        return beta, self.mu_pos

    @torch.no_grad()
    def update(self, mean_pos_grad: torch.Tensor):
        m = mean_pos_grad.float()
        if self.n_steps >= 1:
            a_stat = max(0.05, 1.0 / (self.n_steps + 1))
            self.dot_ema.mul_(1.0 - a_stat).add_(m * self.mu_pos, alpha=a_stat)
            self.n2_ema.mul_(1.0 - a_stat).add_(self.mu_pos.square(), alpha=a_stat)
        self.n_steps += 1
        a_mu = max(0.05, 1.0 / self.n_steps)
        self.mu_pos.mul_(1.0 - a_mu).add_(m, alpha=a_mu)


class WeightHistoryBank:
    """
    Spectral (SOAP-eigenbasis) History Engine + Poincare Damped Continual Anchor.
    - Tracks (Q_L, Q_R) via _init_eigenbasis / _qr_step_basis from triton_poincare_soap
      for per-mode R^2 denoising instead of a single noise-swamped matrix scalar.
    - Uses lean_entropic_ngd_step around W_anchor for singularity-free, boundary-decelerating EWC.
    """
    def __init__(self, in_dim: int, out_dim: int, cfg: Config, is_head: bool):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.cfg = cfg
        self.is_head = is_head
        self.dev = torch.device(cfg.device)

        self.use_continual_anchor = (cfg.stream == "continual") and (not is_head)
        self.use_spectral = (
            (not is_head)
            and (cfg.mode in ("r2_only", "zipf_r2"))
            and (max(in_dim, out_dim) <= cfg.max_kron_dim)
        )

        self.G_hist = None if is_head else torch.zeros((out_dim, in_dim), device=self.dev, dtype=torch.float32)

        if self.use_spectral:
            self.L_ema = torch.zeros((out_dim, out_dim), device=self.dev, dtype=torch.float32)
            self.R_ema = torch.zeros((in_dim, in_dim), device=self.dev, dtype=torch.float32)
            self.Q_L: torch.Tensor | None = None
            self.Q_R: torch.Tensor | None = None
            self.dot_mode_ema = torch.zeros((out_dim, in_dim), device=self.dev, dtype=torch.float32)
            self.e2_raw_ema = torch.zeros((out_dim, in_dim), device=self.dev, dtype=torch.float32)
            self.e2_hist_ema = torch.zeros((out_dim, in_dim), device=self.dev, dtype=torch.float32)
        else:
            self.L_ema = self.R_ema = self.Q_L = self.Q_R = None
            self.dot_mode_ema = self.e2_raw_ema = self.e2_hist_ema = None

        self.W_anchor = torch.zeros((out_dim, in_dim), device=self.dev, dtype=torch.float32) if self.use_continual_anchor else None
        self.F_anchor = torch.zeros((out_dim, in_dim), device=self.dev, dtype=torch.float32) if self.use_continual_anchor else None
        self.scale_ref = torch.tensor(0.02, device=self.dev, dtype=torch.float32)
        self.has_anchor = False
        self.shift_detected = torch.tensor(False, device=self.dev, dtype=torch.bool)
        self._false_t = torch.tensor(False, device=self.dev, dtype=torch.bool)

        self.r2_w_ema = torch.tensor(0.0, device=self.dev)
        self.cos_ema = torch.tensor(0.0, device=self.dev)
        self.dot_lin_ema = torch.tensor(0.0, device=self.dev)
        self.n2_lin_ema = torch.tensor(0.0, device=self.dev)
        self.steps = 0

    @torch.no_grad()
    def get_linear_mu(self, x_in: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | float]:
        if self.is_head or self.G_hist is None or self.steps < 2:
            return None, 0.0
        shrink = self.steps / (self.steps + self.cfg.r2_shrink_n0)
        beta = torch.clamp(self.dot_lin_ema / (self.n2_lin_ema + 1e-8), 0.0, 1.0) * shrink
        pred_e = x_in.float() @ self.G_hist.T
        return beta * pred_e, beta

    @torch.no_grad()
    def update_linear_stats(self, dW_raw: torch.Tensor, x_in: torch.Tensor):
        if self.is_head or self.G_hist is None or self.steps < 1:
            return
        pred_e = x_in.float() @ self.G_hist.T
        N = float(x_in.shape[0])
        dot_lin = (dW_raw.float() * self.G_hist).sum() * N
        n2_lin = pred_e.square().sum()
        a_stat = max(0.05, 1.0 / (self.steps + 1))
        self.dot_lin_ema.mul_(1.0 - a_stat).add_(dot_lin, alpha=a_stat)
        self.n2_lin_ema.mul_(1.0 - a_stat).add_(n2_lin, alpha=a_stat)

    @torch.no_grad()
    def _update_spectral_basis(self, dW_f: torch.Tensor):
        if not self.use_spectral:
            return
        L_b = (1.0 / float(self.in_dim)) * (dW_f @ dW_f.T)
        R_b = (1.0 / float(self.out_dim)) * (dW_f.T @ dW_f)
        self.L_ema.lerp_(L_b, 1.0 - self.cfg.beta_cov)
        self.R_ema.lerp_(R_b, 1.0 - self.cfg.beta_cov)
        bc_cov = 1.0 - (self.cfg.beta_cov ** self.steps)
        if self.Q_L is None:
            if self.steps >= self.cfg.q_init_step:
                self.Q_L = _init_eigenbasis(self.L_ema / bc_cov)
                self.Q_R = _init_eigenbasis(self.R_ema / bc_cov)
        elif self.steps % self.cfg.kron_freq == 0:
            self.Q_L, idx_L = _qr_step_basis(self.L_ema / bc_cov, self.Q_L)
            self.Q_R, idx_R = _qr_step_basis(self.R_ema / bc_cov, self.Q_R)
            self.dot_mode_ema.copy_(self.dot_mode_ema[idx_L, :][:, idx_R])
            self.e2_raw_ema.copy_(self.e2_raw_ema[idx_L, :][:, idx_R])
            self.e2_hist_ema.copy_(self.e2_hist_ema[idx_L, :][:, idx_R])

    @torch.no_grad()
    def denoise_and_consolidate(
        self,
        dW_raw: torch.Tensor,
        W_curr: torch.Tensor,
        use_r2_blend: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | float, torch.Tensor | None]:
        self.steps += 1
        dW_f = dW_raw.float()

        if self.is_head or self.G_hist is None:
            return dW_raw, 0.0, None

        if self.steps == 1:
            self.G_hist.copy_(dW_f)
            self._update_spectral_basis(dW_f)
            if self.use_continual_anchor:
                W_f = W_curr.float()
                self.W_anchor.copy_(W_f)
                self.F_anchor.copy_(dW_f.square())
                self.scale_ref.copy_(torch.sqrt(W_f.square().mean() + 1e-8).clamp(min=1e-4))
                self.has_anchor = True
            return dW_raw, 0.0, None

        self._update_spectral_basis(dW_f)

        norm_raw = torch.linalg.norm(dW_f)
        norm_hist = torch.linalg.norm(self.G_hist)
        dot = (dW_f * self.G_hist).sum()
        cos_step = dot / (norm_raw * norm_hist + 1e-8)
        r2_step = torch.clamp(cos_step, min=0.0)

        self.r2_w_ema = 0.80 * self.r2_w_ema + 0.20 * r2_step
        self.cos_ema = 0.90 * self.cos_ema + 0.10 * cos_step
        if self.steps > 200:
            regime_shift = self.cos_ema < -0.02
            self.shift_detected = self.shift_detected | regime_shift
        else:
            regime_shift = self._false_t

        dW_out = dW_f
        r2_report = self.r2_w_ema
        if use_r2_blend:
            shrink = self.steps / (self.steps + self.cfg.r2_shrink_n0)
            if self.use_spectral and self.Q_L is not None:
                dW_rot = self.Q_L.T @ dW_f @ self.Q_R
                G_rot = self.Q_L.T @ self.G_hist @ self.Q_R
                self.dot_mode_ema.lerp_(dW_rot * G_rot, 0.20)
                self.e2_raw_ema.lerp_(dW_rot.square(), 0.20)
                self.e2_hist_ema.lerp_(G_rot.square(), 0.20)

                cos_mode = torch.clamp(
                    self.dot_mode_ema / torch.sqrt(self.e2_raw_ema * self.e2_hist_ema + 1e-12),
                    0.0, 1.0,
                )
                r2_mode = cos_mode * shrink
                r2_report = r2_mode.mean()
                lam_mode = torch.clamp(
                    self.cfg.r2_max_blend * (r2_mode / (r2_mode + 0.05)),
                    max=self.cfg.r2_max_blend,
                )
                lam_mode = torch.where(regime_shift, 0.0, lam_mode)
                # Blend in eigenbasis using unbiased G_rot (no probe-noise norm inflation)
                dW_rot_out = (1.0 - lam_mode) * dW_rot + lam_mode * G_rot
                dW_out = self.Q_L @ dW_rot_out @ self.Q_R.T
            else:
                lam_val = torch.clamp(
                    self.cfg.r2_max_blend * (self.r2_w_ema / (self.r2_w_ema + 0.05)),
                    max=self.cfg.r2_max_blend,
                ) * shrink
                lam = torch.where((r2_step > 0.0) & (~regime_shift), lam_val, 0.0)
                g_hist_scaled = self.G_hist if self.cfg.use_grms else self.G_hist * (norm_raw / (norm_hist + 1e-8))
                dW_out = (1.0 - lam) * dW_f + lam * g_hist_scaled

        a_g = torch.where(regime_shift, 0.40, self.cfg.r2_hist_decay)
        self.G_hist.lerp_(dW_f, a_g)

        anchor_grad = None
        if self.use_continual_anchor:
            W_f = W_curr.float()
            if not self.has_anchor:
                self.W_anchor.copy_(W_f)
                self.F_anchor.copy_(dW_out.square())
                self.scale_ref.copy_(torch.sqrt(W_f.square().mean() + 1e-8).clamp(min=1e-4))
                self.has_anchor = True
            else:
                a_f = torch.where(self.shift_detected, 0.0, 0.02)
                a_w = torch.where(self.shift_detected, 0.0, 0.03)
                self.F_anchor.lerp_(dW_out.square(), a_f)
                self.W_anchor.lerp_(W_f, a_w)
            if self.cfg.ewc_lambda > 0.0:
                F_norm = torch.clamp(self.F_anchor / (self.F_anchor.mean() + 1e-8), max=3.0)
                p_disp = W_f - self.W_anchor
                w_next = lean_entropic_ngd_step(
                    p_disp,
                    torch.zeros_like(p_disp),
                    lr=1.0,
                    gamma=self.cfg.ewc_lambda,
                    delta=self.cfg.delta,
                    lambda_ngd=self.cfg.lambda_ngd,
                    scale_ref=self.scale_ref,
                )
                force_ngd = p_disp - w_next
                rms_dw = torch.sqrt(dW_out.square().mean() + 1e-8)
                pull = F_norm * force_ngd * rms_dw
                anchor_grad = torch.where(self.shift_detected, pull, 0.0).to(dW_raw.dtype)

        return dW_out.to(dW_raw.dtype), r2_report, anchor_grad


class ZipfLayerBank:
    """
    KVars Zipf Engine with QR-tracked input subspace projection:
    - Projects high-dim activations onto top QR-tracked eigenvectors of X^T X for fast KVars
    - Per-cluster shrunk R_k^2 and unbiased Stein Control Variate
    - Properly Frobenius-normalized continual replay anchor (only on regime deficit)
    """
    def __init__(self, in_dim: int, out_dim: int, cfg: Config, adaptive_r2: bool):
        self.in_dim, self.out_dim = in_dim, out_dim
        self.cfg = cfg
        self.adaptive_r2 = adaptive_r2
        self.dev = torch.device(cfg.device)
        self.k_max = cfg.zipf_k_max
        self.min_k = max(8, cfg.zipf_k_init // 2)

        self.proj_dim = min(cfg.zipf_proj_dim, in_dim) if (cfg.zipf_proj_dim > 0 and in_dim > cfg.zipf_proj_dim) else in_dim
        self.use_proj = self.proj_dim < in_dim
        if self.use_proj:
            self.X_cov_ema = torch.zeros((in_dim, in_dim), device=self.dev, dtype=torch.float32)
            self.Q_x_full: torch.Tensor | None = None
        else:
            self.X_cov_ema = self.Q_x_full = None

        self.buf = torch.empty((cfg.zipf_buf_size, in_dim), device=self.dev)
        self.ptr = self.filled = self.steps = 0
        self.M = self.V_diag = self.cluster_w = None

        self.e_mean_k = torch.zeros((self.k_max, out_dim), device=self.dev)
        self.x_mean_k = torch.zeros((self.k_max, in_dim), device=self.dev)
        self.w_hist_k = torch.zeros(self.k_max, device=self.dev)
        self.dot_ema_k = torch.zeros(self.k_max, device=self.dev)
        self.norm2_ema_k = torch.zeros(self.k_max, device=self.dev)
        self.n_k = torch.zeros(self.k_max, device=self.dev)

    @torch.no_grad()
    def assign(self, x_clean: torch.Tensor):
        r = zscore_columns(x_clean.float())
        n = r.shape[0]
        if n >= self.cfg.zipf_buf_size:
            self.buf.copy_(r[-self.cfg.zipf_buf_size:])
            self.ptr, self.filled = 0, self.cfg.zipf_buf_size
        else:
            end = self.ptr + n
            if end <= self.cfg.zipf_buf_size:
                self.buf[self.ptr:end].copy_(r)
            else:
                f = self.cfg.zipf_buf_size - self.ptr
                self.buf[self.ptr:].copy_(r[:f])
                self.buf[:n - f].copy_(r[f:])
            self.ptr = end % self.cfg.zipf_buf_size
            self.filled = min(self.cfg.zipf_buf_size, self.filled + n)

        self.steps += 1
        Q_prev_sub = None
        if self.use_proj:
            cov_b = (r.T @ r) / float(max(1, n))
            self.X_cov_ema.lerp_(cov_b, 1.0 - self.cfg.beta_cov)

        fit_thresh = min(self.cfg.zipf_buf_size, max(512, n))
        if self.filled >= fit_thresh and (self.M is None or self.steps % self.cfg.zipf_reproj == 0):
            if self.use_proj:
                bc = 1.0 - (self.cfg.beta_cov ** self.steps)
                if self.Q_x_full is None:
                    self.Q_x_full = _init_eigenbasis(self.X_cov_ema / bc)
                else:
                    Q_prev_sub = self.Q_x_full[:, :self.proj_dim]
                    self.Q_x_full, _ = _qr_step_basis(self.X_cov_ema / bc, self.Q_x_full)
                Q_sub = self.Q_x_full[:, :self.proj_dim]
                xb = self.buf[:self.filled] @ Q_sub
            else:
                xb = self.buf[:self.filled]

            if self.M is None:
                self.M, self.V_diag, self.cluster_w, _, _ = kvars_fit(
                    xb, k_init=self.cfg.zipf_k_init, em_iters=10, auto_merge=True,
                    collide_drop_thresh=0.11, sub_n=None, robust_cap_q=0.95,
                    min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                )
                if self.M.shape[0] < self.min_k:
                    M2, V2, w2, _, _ = kvars_fit(
                        xb, k_init=self.cfg.zipf_k_init, em_iters=10, auto_merge=False,
                        sub_n=None, robust_cap_q=0.95, min_child_w=4.0,
                        var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                    )
                    if M2.shape[0] >= self.M.shape[0]:
                        self.M, self.V_diag, self.cluster_w = M2, V2, w2
            else:
                Mp, Vp, wp = self.M, self.V_diag, self.cluster_w
                if Q_prev_sub is not None:
                    R_tr = Q_prev_sub.T @ self.Q_x_full[:, :self.proj_dim]
                    Mp = Mp @ R_tr
                    Vp = torch.clamp(Vp @ R_tr.square(), min=1e-4)
                Mn, Vn, wn, _, _ = kvars_reproject_step(
                    xb, M_prev=Mp, V_prev=Vp, w_prev=wp, em_iters=3,
                    auto_merge=(Mp.shape[0] > self.min_k), allow_split=True, k_max=self.k_max,
                    collide_drop_thresh=0.11, sub_n=None, robust_cap_q=0.95,
                    min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                    rank1_prev=None, prior_weight=16.0, ood_z=3.0, min_ood_pts=12,
                )
                if Mn.shape[0] >= min(self.min_k, Mp.shape[0]):
                    parent_idx = kvars_predict(Mn, Mp, Vp, wp)
                    kn = parent_idx.shape[0]
                    self.n_k[:kn] = self.n_k[parent_idx].clone()
                    self.e_mean_k[:kn] = self.e_mean_k[parent_idx].clone()
                    self.x_mean_k[:kn] = self.x_mean_k[parent_idx].clone()
                    self.w_hist_k[:kn] = self.w_hist_k[parent_idx].clone()
                    self.dot_ema_k[:kn] = self.dot_ema_k[parent_idx].clone()
                    self.norm2_ema_k[:kn] = self.norm2_ema_k[parent_idx].clone()
                    self.M, self.V_diag, self.cluster_w = Mn, Vn, wn

        if self.M is None:
            return None
        r_pred = (r @ self.Q_x_full[:, :self.proj_dim]) if self.use_proj else r
        return kvars_predict(r_pred, self.M, self.V_diag, self.cluster_w)

    @torch.no_grad()
    def get_r2_k(self, k_live: int) -> torch.Tensor:
        if not self.adaptive_r2:
            return torch.where(self.n_k[:k_live] > 0, 0.25, 0.0)
        prev_n = self.n_k[:k_live]
        shrink = prev_n / (prev_n + self.cfg.r2_shrink_n0)
        norm_prod = torch.sqrt(self.norm2_ema_k[:k_live] * self.e_mean_k[:k_live].square().sum(dim=-1) + 1e-8)
        cos_k = torch.clamp(self.dot_ema_k[:k_live] / norm_prod, 0.0, 1.0)
        return cos_k * shrink

    @torch.no_grad()
    def get_stein_cv(self, k_idx: torch.Tensor | None):
        if self.M is None or k_idx is None:
            return None, 0.0
        k_live = self.M.shape[0]
        r2_k = self.get_r2_k(k_live)
        sample_r2 = r2_k[k_idx]
        mu_n = sample_r2.unsqueeze(1) * self.e_mean_k[k_idx]
        return mu_n, sample_r2.mean()

    @torch.no_grad()
    def get_continual_replay_anchor(
        self,
        dW_curr: torch.Tensor,
        k_idx: torch.Tensor | None,
        force_active: bool = False,
    ) -> torch.Tensor | None:
        if self.M is None or k_idx is None or self.steps < 20 or self.cfg.stream != "continual":
            return None
        k_live = self.M.shape[0]
        cnt = torch.bincount(k_idx, minlength=k_live).float()
        batch_frac = cnt / max(1.0, float(k_idx.numel()))
        deficit = torch.clamp(self.w_hist_k[:k_live] - batch_frac, min=0.0)
        if (not force_active) and (deficit.sum() < 0.15):
            return None

        r2_k = self.get_r2_k(k_live)
        weights = deficit * torch.clamp(r2_k, min=0.05)
        if weights.sum() < 1e-6:
            return None

        w_e = weights.unsqueeze(1) * self.e_mean_k[:k_live]
        G_replay = w_e.T @ self.x_mean_k[:k_live]
        g_norm = torch.linalg.norm(G_replay.float())
        if g_norm < 1e-8:
            return None
        # Frobenius-to-Frobenius scaling (fixes 51x RMS-vs-Frobenius mismatch)
        anchor_pull = (G_replay.float() / g_norm) * (
            torch.linalg.norm(dW_curr.float()) * self.cfg.continual_replay_weight
        )
        return anchor_pull.to(dW_curr.dtype)

    @torch.no_grad()
    def update(self, e_hat: torch.Tensor, x_in: torch.Tensor, k_idx: torch.Tensor | None):
        if self.M is None or k_idx is None:
            return
        k_live = self.M.shape[0]
        cnt = torch.bincount(k_idx, minlength=k_live).float()
        has = cnt > 0
        e_f = e_hat.float()
        sum_e = torch.zeros((k_live, self.out_dim), device=self.dev)
        sum_x = torch.zeros((k_live, self.in_dim), device=self.dev)
        sum_e.index_add_(0, k_idx, e_f)
        sum_x.index_add_(0, k_idx, x_in.float())

        mean_e_batch = torch.zeros_like(sum_e)
        mean_x_batch = torch.zeros_like(sum_x)
        mean_e_batch[has] = sum_e[has] / cnt[has].unsqueeze(1)
        mean_x_batch[has] = sum_x[has] / cnt[has].unsqueeze(1)

        prev_n = self.n_k[:k_live]
        new_n = prev_n + cnt
        alpha = torch.where(has, torch.clamp(cnt / (new_n + 1e-6), min=0.05, max=1.0), 0.0)
        prev_m = self.e_mean_k[:k_live]

        if self.adaptive_r2:
            has_prev = has & (prev_n > 0)
            dot_b = (mean_e_batch * prev_m).sum(dim=-1)
            n2_b = mean_e_batch.square().sum(dim=-1)
            a_stat = torch.where(has_prev, torch.clamp(cnt / (new_n + 1e-6), min=0.05, max=1.0), 0.0)
            self.dot_ema_k[:k_live] = torch.where(has_prev, (1.0 - a_stat) * self.dot_ema_k[:k_live] + a_stat * dot_b, self.dot_ema_k[:k_live])
            self.norm2_ema_k[:k_live] = torch.where(has_prev, (1.0 - a_stat) * self.norm2_ema_k[:k_live] + a_stat * n2_b, self.norm2_ema_k[:k_live])

        a2 = alpha.unsqueeze(1)
        self.e_mean_k[:k_live] = torch.where(has.unsqueeze(1), (1.0 - a2) * prev_m + a2 * mean_e_batch, prev_m)
        self.x_mean_k[:k_live] = torch.where(has.unsqueeze(1), (1.0 - a2) * self.x_mean_k[:k_live] + a2 * mean_x_batch, self.x_mean_k[:k_live])
        self.n_k[:k_live] = new_n

        batch_frac = cnt / max(1.0, float(k_idx.numel()))
        self.w_hist_k[:k_live] = 0.95 * self.w_hist_k[:k_live] + 0.05 * batch_frac


class DUSTCreditEngine:
    def __init__(self, layer_specs: list[tuple[int, int, bool]], cfg: Config):
        self.cfg = cfg
        self.mode = cfg.mode
        self.dev = torch.device(cfg.device)

        use_hist = (cfg.mode in ("r2_only", "zipf_only", "zipf_r2"))
        self.hist_banks = [
            WeightHistoryBank(in_d, out_d, cfg, is_head=is_head) if use_hist else None
            for (in_d, out_d, is_head) in layer_specs
        ]
        self.head_cv = [
            HeadSteinBank(cfg) if (use_hist and is_head) else None
            for (_, _, is_head) in layer_specs
        ]
        self.zipf_banks = [
            ZipfLayerBank(in_d, out_d, cfg, adaptive_r2=(cfg.mode == "zipf_r2"))
            if (cfg.mode in ("zipf_only", "zipf_r2") and not is_head) else None
            for (in_d, out_d, is_head) in layer_specs
        ]

        self._decay_mats: dict[tuple[int, float], torch.Tensor] = {}
        self.last_r2 = 0.0
        self.last_r2_w = 0.0
        self.last_k_live: list[int] = []

    @torch.no_grad()
    def begin_step(self, layers: list[nn.Linear]):
        self._layers = layers
        self._dWs = [torch.zeros_like(lin.weight) for lin in layers]
        self._dWs_est = [torch.zeros_like(lin.weight) for lin in layers]
        self._dbs = [torch.zeros_like(lin.bias) if lin.bias is not None else None for lin in layers]
        self._beta_vals: list = []
        self._r2_w_vals: list = []
        self._head_pos_grads: list[torch.Tensor] = []

    @torch.no_grad()
    def prepare_layer_probes(self, l_idx: int, x_in: torch.Tensor):
        z_bank = self.zipf_banks[l_idx]
        if z_bank is None:
            return None
        return z_bank.assign(x_in)

    @torch.no_grad()
    def compute_layer_grad(
        self,
        l_idx: int,
        lin: nn.Linear,
        x_in: torch.Tensor,
        xi_l: torch.Tensor,
        loss_plus: torch.Tensor,
        loss_minus: torch.Tensor,
        sigma: float,
        k_l: torch.Tensor | None = None,
        B_seq: int = 0,
        T_seq: int = 0,
        credit_decay: float = 0.0,
    ):
        P, N = loss_plus.shape
        dl = (loss_plus - loss_minus) / (2.0 * sigma)

        if credit_decay > 0.0 and B_seq > 0 and T_seq > 1:
            key = (T_seq, credit_decay)
            D_mat = self._decay_mats.get(key)
            if D_mat is None:
                idx = torch.arange(T_seq, device=self.dev)
                diff = idx.unsqueeze(0) - idx.unsqueeze(1)
                D_mat = torch.where(diff >= 0, credit_decay ** diff.float(), 0.0)
                self._decay_mats[key] = D_mat
            dl = (dl.view(P, B_seq, T_seq) @ D_mat).reshape(P, N)

        h_bank = self.hist_banks[l_idx]
        z_bank = self.zipf_banks[l_idx]

        # 1. Hierarchical Stein CV: Global Linear-in-X Trend + Cluster Residual (no double-counting)
        mu_lin = None
        beta_lin = None
        if h_bank is not None and self.mode in ("r2_only", "zipf_r2"):
            mu_lin, beta_lin = h_bank.get_linear_mu(x_in)

        mu_z = None
        beta_z = None
        if z_bank is not None and k_l is not None:
            mu_z, beta_z = z_bank.get_stein_cv(k_l)

        mu_eff = None
        beta_val = None
        if mu_lin is not None and mu_z is not None:
            mu_eff = mu_lin + mu_z
            b_l = beta_lin if isinstance(beta_lin, torch.Tensor) else torch.tensor(beta_lin, device=self.dev)
            b_z = beta_z if isinstance(beta_z, torch.Tensor) else torch.tensor(beta_z, device=self.dev)
            beta_val = torch.maximum(b_l, b_z)
        elif mu_lin is not None:
            mu_eff = mu_lin
            beta_val = beta_lin
        elif mu_z is not None:
            mu_eff = mu_z
            beta_val = beta_z

        if beta_val is not None:
            self._beta_vals.append(beta_val)

        # 2. Unbiased Stein Control Variate Reconstruction: E[e_hat] = e_true exactly
        xi_f = xi_l.float().transpose(0, 1)  # (N, P, out_dim)
        if mu_eff is not None:
            proj = torch.bmm(xi_f, mu_eff.unsqueeze(-1)).squeeze(-1).t()  # (P, N)
            e_hat = mu_eff + torch.bmm((dl - proj).t().unsqueeze(1), xi_f).squeeze(1) / float(P)
        else:
            e_hat = torch.bmm(dl.t().unsqueeze(1), xi_f).squeeze(1) / float(P)

        dW_raw = (e_hat.T @ x_in.float()) / float(N)

        if h_bank is not None:
            h_bank.update_linear_stats(dW_raw, x_in)
        if z_bank is not None:
            # In zipf_r2, fit Zipf bank on residual after linear trend so mu_lin + mu_z doesn't double-count
            e_for_zipf = (e_hat - mu_lin) if (mu_lin is not None and self.mode == "zipf_r2") else e_hat
            z_bank.update(e_for_zipf, x_in, k_l)

        dW_est = dW_raw
        anchor_grad = None
        if h_bank is not None:
            use_r2 = self.mode in ("r2_only", "zipf_r2")
            dW_est, r2_w, anchor_grad = h_bank.denoise_and_consolidate(
                dW_raw, lin.weight, use_r2_blend=use_r2,
            )
            self._r2_w_vals.append(r2_w)

        # Keep pure gradient estimate in _dWs_est (for cos_bp) and add continual anchors to _dWs
        self._dWs_est[l_idx].copy_(dW_est)
        dW_total = dW_est if anchor_grad is None else (dW_est + anchor_grad)

        if z_bank is not None:
            shifted = bool(h_bank is not None and h_bank.shift_detected.item())
            replay_pull = z_bank.get_continual_replay_anchor(dW_est, k_l, force_active=shifted)
            if replay_pull is not None:
                dW_total = dW_total + replay_pull

        self._dWs[l_idx].copy_(dW_total)

        if lin.bias is not None:
            self._dbs[l_idx].copy_(e_hat.mean(dim=0))

    @torch.no_grad()
    def accumulate_head_slab(
        self,
        l_idx: int,
        vocab_idx: torch.Tensor,
        h_c: torch.Tensor,
        xi_slab: torch.Tensor,
        loss_plus: torch.Tensor,
        loss_minus: torch.Tensor,
        sigma_head: float,
        N_total: int,
    ):
        P = loss_plus.shape[0]
        dl = (loss_plus - loss_minus) / (2.0 * sigma_head)
        if xi_slab.ndim == 2:
            h_cv = self.head_cv[l_idx]
            if h_cv is not None:
                beta_p, mu_p = h_cv.get_beta_mu_tensors()
                if beta_p is not None:
                    mu_eff = beta_p * mu_p
                    e_hat = mu_eff + ((dl - mu_eff * xi_slab) * xi_slab).mean(dim=0)
                else:
                    e_hat = (dl * xi_slab).mean(dim=0)
                self._head_pos_grads.append(e_hat.mean())
            else:
                e_hat = (dl * xi_slab).mean(dim=0)
            contrib = (e_hat.float().unsqueeze(1) * h_c.float()) / float(N_total)
        else:
            e_hat = torch.bmm(dl.t().unsqueeze(1), xi_slab.permute(1, 0, 2)).squeeze(1) / float(P)
            contrib = (e_hat.float().T @ h_c.float()) / float(N_total)
        self._dWs_est[l_idx].index_add_(0, vocab_idx, contrib.to(self._dWs_est[l_idx].dtype))

    @torch.no_grad()
    def accumulate_head_contrib(self, l_idx: int, vocab_idx: torch.Tensor, contrib: torch.Tensor):
        self._dWs_est[l_idx].index_add_(0, vocab_idx, contrib.to(self._dWs_est[l_idx].dtype))

    @torch.no_grad()
    def finish_step(self, need_stats: bool = False):
        for l_idx, lin in enumerate(self._layers):
            h_cv = self.head_cv[l_idx]
            if h_cv is not None:
                if self._head_pos_grads:
                    h_cv.update(torch.stack(self._head_pos_grads).mean())
                b_h, _ = h_cv.get_beta_mu_tensors()
                if b_h is not None:
                    self._beta_vals.append(b_h)

            h_bank = self.hist_banks[l_idx]
            if h_bank is not None and h_bank.is_head:
                dW_raw = self._dWs_est[l_idx].clone()
                dW_est, _, anchor_grad = h_bank.denoise_and_consolidate(
                    dW_raw, lin.weight, use_r2_blend=False,
                )
                self._dWs_est[l_idx].copy_(dW_est)
                self._dWs[l_idx].copy_(dW_est if anchor_grad is None else (dW_est + anchor_grad))
            elif h_bank is None:
                self._dWs[l_idx].copy_(self._dWs_est[l_idx])

        if need_stats:
            if self._beta_vals:
                b_ts = [v if isinstance(v, torch.Tensor) else torch.tensor(v, device=self.dev) for v in self._beta_vals]
                self.last_r2 = float(torch.stack(b_ts).mean().item())
            else:
                self.last_r2 = 0.0

            if self._r2_w_vals:
                r_ts = [v if isinstance(v, torch.Tensor) else torch.tensor(v, device=self.dev) for v in self._r2_w_vals]
                self.last_r2_w = float(torch.stack(r_ts).mean().item())
            else:
                self.last_r2_w = 0.0

            active_zb = [zb for zb in self.zipf_banks if zb is not None and zb.M is not None]
            self.last_k_live = [int(zb.M.shape[0]) for zb in active_zb] if active_zb else []

        return self._dWs, self._dWs_est, self._dbs


# ==========================================
# 4. MODELS: GPT + ZIPF HEAD (TIED WEIGHTS)
# ==========================================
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
    W: torch.Tensor, depth: int, k_coarse: int = 32, slack: float = 1.10,
    sub_n: int = 16384, cluster_algo: str = "kmeans_poinc", polish_steps: int = 3,
):
    V, _ = W.shape
    M = 1 << depth
    k_c = min(k_coarse, max(2, M // 2))
    S_bucket = math.ceil(slack * V / M)
    eff_sub_n = min(sub_n, V)
    use_g = (W.device.type == "cuda")

    metric = "poincare" if cluster_algo == "kmeans_poinc" else "spherical"
    C_coarse, coarse_assign, _ = kmeans_v11(
        W, k=k_c, sub_n=eff_sub_n, metric=metric,
        polish_steps=polish_steps, return_assign=True, half_x=True, use_graph=use_g,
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
        self.mlp = DenseMLP(config.n_embd, hidden=config.mlp_hidden_dim, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPTZipfDUST(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.wte = nn.Embedding(vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight

        self.K_heavy = min(cfg.k_heavy, max(0, vocab_size - cfg.k_bank))
        V_tail = max(1, vocab_size - self.K_heavy)
        self.depth = cfg.tree_depth if V_tail > 2048 else 4
        self.M = 1 << self.depth
        S_bucket = math.ceil(cfg.v11_slack * V_tail / self.M)
        dev = self.lm_head.weight.device
        self.register_buffer("token_freq", torch.zeros(vocab_size, dtype=torch.float32, device=dev))
        self.register_buffer("heavy_idx", torch.arange(self.K_heavy, dtype=torch.long, device=dev))
        self.register_buffer("leaf_tokens", torch.zeros((self.M, S_bucket), dtype=torch.long, device=dev))
        self.register_buffer("leaf_valid", torch.zeros((self.M, S_bucket), dtype=torch.bool, device=dev))
        self._update_zipf_budget(S_bucket)

        self.apply(self._init_weights)

        self.pert_layers: list[nn.Linear] = []
        self.pert_meta: list[tuple[int, str, float]] = []
        for b_idx, blk in enumerate(self.blocks):
            has_downstream_attn = (b_idx < cfg.n_layer - 1)
            decay_mlp = cfg.credit_decay if has_downstream_attn else 0.0
            if cfg.pert_attn:
                self.pert_layers.append(blk.attn.c_attn)
                self.pert_meta.append((b_idx, "attn_qkv", cfg.credit_decay))
                self.pert_layers.append(blk.attn.c_proj)
                self.pert_meta.append((b_idx, "attn_proj", cfg.credit_decay))
            self.pert_layers.append(blk.mlp.c_fc)
            self.pert_meta.append((b_idx, "mlp_fc", decay_mlp))
            self.pert_layers.append(blk.mlp.c_proj)
            self.pert_meta.append((b_idx, "mlp_proj", decay_mlp))
        if cfg.pert_head:
            self.pert_layers.append(self.lm_head)
            self.pert_meta.append((cfg.n_layer, "lm_head", 0.0))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _update_zipf_budget(self, S_bucket: int):
        self.S_bucket = S_bucket
        K_rem = max(1, self.cfg.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // self.S_bucket)
        self.P_clusters = min(self.M - 1, max(1, min((2 * K_rem) // (3 * self.S_bucket), max_p)))
        self.K_routed = self.P_clusters * self.S_bucket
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
        )
        if lt.shape != self.leaf_tokens.shape:
            self.leaf_tokens = torch.zeros_like(lt)
            self.leaf_valid = torch.zeros_like(lv)
            self._update_zipf_budget(lt.shape[1])
        self.heavy_idx.copy_(heavy)
        self.leaf_tokens.copy_(tail_vocab[lt])
        self.leaf_valid.copy_(lv)

    @torch.no_grad()
    def build_zipf_cache(self, h_final: torch.Tensor, targets: torch.Tensor, cache_weights: bool = False):
        h_flat = h_final.reshape(-1, self.cfg.n_embd)
        t_flat = targets.reshape(-1)
        W = self.wte.weight
        leaf_embs = W[self.leaf_tokens] * self.leaf_valid.unsqueeze(-1).to(W.dtype)
        leaf_counts = self.leaf_valid.sum(dim=1, keepdim=True).clamp(min=1).to(W.dtype)
        leaf_centroids = leaf_embs.sum(dim=1) / leaf_counts

        N = h_flat.shape[0]
        heavy_valid = torch.ones(self.K_heavy, dtype=torch.bool, device=h_flat.device)
        exact_cut = self.K_heavy + self.K_routed
        chunks = []

        for s in range(0, N, self.cfg.route_chunk_size):
            e = min(N, s + self.cfg.route_chunk_size)
            h_c = h_flat[s:e]
            t_c = t_flat[s:e]
            coarse_scores = h_c @ leaf_centroids.T
            sorted_c = torch.argsort(F.softmax(coarse_scores.float(), dim=-1).sum(dim=0), descending=True)
            routed_c, unrouted_c = sorted_c[:self.P_clusters], sorted_c[self.P_clusters:]
            routed_idx = self.leaf_tokens[routed_c].reshape(-1)
            routed_valid = self.leaf_valid[routed_c].reshape(-1)
            rand_u = torch.randint(0, self.M - self.P_clusters, (self.K_tail,), device=h_flat.device)
            rand_s = torch.randint(0, self.S_bucket, (self.K_tail,), device=h_flat.device)
            tail_idx = self.leaf_tokens[unrouted_c[rand_u], rand_s]
            tail_valid = self.leaf_valid[unrouted_c[rand_u], rand_s]

            bank_idx = torch.cat([self.heavy_idx, routed_idx, tail_idx], dim=0)
            bank_valid = torch.cat([heavy_valid, routed_valid, tail_valid], dim=0).unsqueeze(0)
            valid_unrouted = self.leaf_valid[unrouted_c].sum().float().clamp(min=1.0)
            tail_scale = valid_unrouted / float(self.K_tail)

            is_target = (bank_idx.unsqueeze(0) == t_c.unsqueeze(1))
            active_mask = (~is_target) & bank_valid
            weights = torch.ones((1, bank_idx.shape[0]), device=h_flat.device, dtype=torch.float32)
            weights[:, exact_cut:] = tail_scale
            weights = weights * active_mask.float()
            log_w = torch.where(weights > 0, torch.log(weights.clamp(min=1e-30)), -1e9)

            sub_c = W[bank_idx]
            pos_c = W[t_c]
            clean_bank_logits = (h_c @ sub_c.T).float()
            clean_pos_score = (h_c * pos_c).sum(dim=-1).float()
            chunks.append((
                s, e, bank_idx, weights, log_w, t_c,
                sub_c if cache_weights else None,
                pos_c if cache_weights else None,
                clean_bank_logits, clean_pos_score,
            ))

        return chunks

    def eval_zipf_cached_loss(
        self, h_final: torch.Tensor, zipf_cache, reduce_mean: bool = True, use_cached_w: bool = False,
    ) -> torch.Tensor:
        W = self.wte.weight
        h_all = h_final.reshape(-1, self.cfg.n_embd)
        N_tok = zipf_cache[-1][1]
        M_draws = h_all.shape[0] // N_tok
        h_view = h_all.view(M_draws, N_tok, self.cfg.n_embd)
        fn = _eval_zipf_chunk_comp if self.cfg.use_compile else _eval_zipf_chunk_impl

        losses_chunks = []
        for s, e, bank_idx, _, log_w, t_c, sub_c, pos_c, _, _ in zipf_cache:
            sc = sub_c if (use_cached_w and sub_c is not None) else W[bank_idx]
            pc = pos_c if (use_cached_w and pos_c is not None) else W[t_c]
            l_chunk = fn(h_view[:, s:e, :], sc, pc, log_w)
            losses_chunks.append(l_chunk)

        losses = torch.cat(losses_chunks, dim=1)
        return losses.mean() if reduce_mean else losses

    def _run_block_fwd(self, x: torch.Tensor, blk: Block) -> torch.Tensor:
        fn = _block_fwd_comp if self.cfg.use_compile else _block_fwd_impl
        return fn(
            x,
            blk.ln_1.weight, blk.ln_1.bias,
            blk.attn.c_attn.weight, blk.attn.c_attn.bias,
            blk.attn.c_proj.weight, blk.attn.c_proj.bias,
            blk.ln_2.weight, blk.ln_2.bias,
            blk.mlp.c_fc.weight, blk.mlp.c_fc.bias,
            blk.mlp.c_proj.weight, blk.mlp.c_proj.bias,
            blk.attn.n_head, blk.attn.head_dim,
        )

    def forward_clean_only(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = self._run_block_fwd(x, blk)
        return self.ln_f(x)

    def forward_clean_cached(self, idx: torch.Tensor):
        T = idx.shape[1]
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        fn = _block_cached_comp if self.cfg.use_compile else _block_cached_impl
        cache = []
        for blk in self.blocks:
            x_next, ln1_x, qkv, attn_y, attn_proj_z, x_mid, ln2_x, fc_z, mlp_h, proj_z = fn(
                x,
                blk.ln_1.weight, blk.ln_1.bias,
                blk.attn.c_attn.weight, blk.attn.c_attn.bias,
                blk.attn.c_proj.weight, blk.attn.c_proj.bias,
                blk.ln_2.weight, blk.ln_2.bias,
                blk.mlp.c_fc.weight, blk.mlp.c_fc.bias,
                blk.mlp.c_proj.weight, blk.mlp.c_proj.bias,
                blk.attn.n_head, blk.attn.head_dim,
            )
            cache.append({
                "x_in": x, "ln1_x": ln1_x, "qkv": qkv, "attn_y": attn_y,
                "attn_proj_z": attn_proj_z, "x_mid": x_mid, "ln2_x": ln2_x,
                "fc_z": fc_z, "mlp_h": mlp_h, "proj_z": proj_z,
            })
            x = x_next
        h_final = self.ln_f(x)
        return h_final, cache

    @torch.no_grad()
    def forward_isolated_layer(
        self, cache, b_idx: int, kind: str, P: int, sigma: float, zipf_cache,
    ):
        blk_c = cache[b_idx]
        blk = self.blocks[b_idx]
        B, T, _ = blk_c["x_in"].shape
        two_P = 2 * P
        pfn = _make_pert_isotropic_comp if self.cfg.use_compile else _make_pert_isotropic_impl

        if kind == "attn_qkv":
            qkv_p, xi = pfn(blk_c["qkv"], P, B, T, sigma)
            fn = _attn_qkv_res_comp if self.cfg.use_compile else _attn_qkv_res_impl
            x = fn(
                qkv_p, blk_c["x_in"],
                blk.attn.c_proj.weight, blk.attn.c_proj.bias,
                blk.ln_2.weight, blk.ln_2.bias,
                blk.mlp.c_fc.weight, blk.mlp.c_fc.bias,
                blk.mlp.c_proj.weight, blk.mlp.c_proj.bias,
                blk.attn.n_head, blk.attn.head_dim, two_P, B, T,
            )
        elif kind == "attn_proj":
            x_mid, xi = pfn(blk_c["x_mid"], P, B, T, sigma)
            fn = _attn_proj_res_comp if self.cfg.use_compile else _attn_proj_res_impl
            x = fn(
                x_mid,
                blk.ln_2.weight, blk.ln_2.bias,
                blk.mlp.c_fc.weight, blk.mlp.c_fc.bias,
                blk.mlp.c_proj.weight, blk.mlp.c_proj.bias,
            )
        elif kind == "mlp_fc":
            fc_p, xi = pfn(blk_c["fc_z"], P, B, T, sigma)
            fn = _mlp_fc_res_comp if self.cfg.use_compile else _mlp_fc_res_impl
            x = fn(fc_p, blk_c["x_mid"], blk.mlp.c_proj.weight, blk.mlp.c_proj.bias, two_P, B, T)
        elif kind == "mlp_proj":
            x, xi = pfn(blk_c["x_mid"] + blk_c["proj_z"], P, B, T, sigma)
        else:
            raise ValueError(kind)

        end_blk = (
            len(self.blocks) if self.cfg.max_downstream_blocks < 0
            else min(len(self.blocks), b_idx + 1 + self.cfg.max_downstream_blocks)
        )
        for j in range(b_idx + 1, end_blk):
            x = self._run_block_fwd(x, self.blocks[j])
        h_final = self.ln_f(x)
        losses = self.eval_zipf_cached_loss(h_final, zipf_cache, reduce_mean=False, use_cached_w=True)
        return losses.view(2, P, B * T), xi


# ==========================================
# 5. STREAM EMULATION
# ==========================================
@torch.no_grad()
def _seq_unigram_signatures(seqs: torch.Tensor, sig_dim: int = 64) -> torch.Tensor:
    N, _ = seqs.shape
    sigs = torch.zeros((N, sig_dim), device=seqs.device, dtype=torch.float32)
    buckets = (seqs % (sig_dim - 2)).long()
    sigs.scatter_add_(1, buckets, torch.ones_like(buckets, dtype=torch.float32))
    sigs[:, sig_dim - 2] = torch.log1p(seqs.float()).mean(dim=1)
    sigs[:, sig_dim - 1] = seqs.float().std(dim=1) / 10000.0
    return F.normalize(sigs, dim=-1)


@torch.no_grad()
def build_stream_batches(cfg: Config, get_batch):
    utils.seed_all(cfg.seed)
    val_batches = [get_batch("val", cfg.block_size) for _ in range(cfg.eval_iters)]

    if cfg.stream == "iid":
        return None, val_batches, None

    utils.seed_all(cfg.seed + 1)
    pool_batches = [get_batch("train", cfg.block_size) for _ in range(cfg.max_iters)]
    all_x = torch.cat([bx for bx, _ in pool_batches], dim=0)
    all_y = torch.cat([by for _, by in pool_batches], dim=0)
    N_seq = all_x.shape[0]
    B = cfg.owt_batch_size

    if cfg.stream == "curriculum":
        score = torch.log1p(all_x.float()).mean(dim=1)
        order = torch.argsort(score, descending=False)
        sx, sy = all_x[order], all_y[order]
        train_batches = [(sx[i * B:(i + 1) * B], sy[i * B:(i + 1) * B]) for i in range(cfg.max_iters)]
        return train_batches, val_batches, None

    K_reg = cfg.continual_regimes if cfg.stream == "continual" else 8
    sigs = _seq_unigram_signatures(all_x)
    perm = torch.randperm(N_seq, device=sigs.device)
    centroids = sigs[perm[:K_reg]].clone()
    for _ in range(12):
        assign = torch.argmax(sigs @ centroids.T, dim=1)
        for k in range(K_reg):
            mask = (assign == k)
            if mask.any():
                centroids[k] = F.normalize(sigs[mask].mean(dim=0), dim=-1)
    assign = torch.argmax(sigs @ centroids.T, dim=1)

    val_x = torch.cat([vx for vx, _ in val_batches], dim=0)
    val_y = torch.cat([vy for _, vy in val_batches], dim=0)
    val_assign = torch.argmax(_seq_unigram_signatures(val_x) @ centroids.T, dim=1)
    reg0_mask = (val_assign == 0)
    if reg0_mask.sum() < B:
        reg0_val_batches = val_batches[:max(1, len(val_batches) // 4)]
    else:
        rx, ry = val_x[reg0_mask], val_y[reg0_mask]
        n_rv = rx.shape[0] // B
        reg0_val_batches = [(rx[i * B:(i + 1) * B], ry[i * B:(i + 1) * B]) for i in range(n_rv)]

    if cfg.stream == "continual":
        ordered_idx = [(assign == k).nonzero(as_tuple=True)[0] for k in range(K_reg)]
        order = torch.cat(ordered_idx, dim=0)
        sx, sy = all_x[order], all_y[order]
        train_batches = [(sx[i * B:(i + 1) * B], sy[i * B:(i + 1) * B]) for i in range(cfg.max_iters)]
        return train_batches, val_batches, reg0_val_batches

    buckets = [(assign == k).nonzero(as_tuple=True)[0] for k in range(K_reg)]
    ptrs = [0] * K_reg
    train_batches = []
    for it in range(cfg.max_iters):
        k_pick = 0 if (it % 10 < 7) else (1 + ((it // 10) % max(1, K_reg - 1)))
        pool_k = buckets[k_pick]
        if pool_k.numel() == 0:
            pool_k = torch.arange(N_seq, device=all_x.device)
        take = torch.arange(ptrs[k_pick], ptrs[k_pick] + B, device=all_x.device) % pool_k.numel()
        ptrs[k_pick] += B
        sel = pool_k[take]
        train_batches.append((all_x[sel], all_y[sel]))
    return train_batches, val_batches, reg0_val_batches


# ==========================================
# 6. DIAGNOSTICS & RUNNERS
# ==========================================
def compute_cos_bp(layers: list[nn.Linear], dWs: list[torch.Tensor], dbs: list[torch.Tensor | None], loss_fn) -> float:
    with torch.enable_grad():
        params = []
        for lin in layers:
            lin.weight.requires_grad_(True)
            params.append(lin.weight)
            if lin.bias is not None:
                lin.bias.requires_grad_(True)
                params.append(lin.bias)
        loss = loss_fn()
        bp_grads = torch.autograd.grad(loss, params, retain_graph=False)

    est_flat, bp_flat = [], []
    p_i = 0
    for l_idx, lin in enumerate(layers):
        est_flat.append(dWs[l_idx].reshape(-1))
        bp_flat.append(bp_grads[p_i].reshape(-1))
        p_i += 1
        if lin.bias is not None:
            est_flat.append(dbs[l_idx].reshape(-1))
            bp_flat.append(bp_grads[p_i].reshape(-1))
            p_i += 1
    return F.cosine_similarity(torch.cat(est_flat), torch.cat(bp_flat), dim=0).item()


def build_opt(params, cfg: Config):
    if cfg.opt == "soap" and cfg.device == "cuda":
        return PoincareSOAPOptimizer(
            params,
            lr=cfg.learning_rate,
            beta1=cfg.beta1,
            beta2=cfg.beta2,
            beta_cov=cfg.beta_cov,
            kron_freq=cfg.kron_freq,
            max_kron_dim=cfg.max_kron_dim,
            gamma=cfg.gamma,
            delta=cfg.delta,
            lambda_ngd=cfg.lambda_ngd,
            weight_decay=cfg.weight_decay,
            use_soap=cfg.use_soap,
            use_grms=cfg.use_grms,
            q_init_step=(1 if cfg.mode == "backprop" else cfg.q_init_step),
        )
    return torch.optim.AdamW(
        params,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
        fused=(cfg.device == "cuda"),
    )


def evaluate_gpt_full_vocab(model: GPTZipfDUST, val_batches) -> tuple[float, float]:
    model.eval()
    tot_ce, tot_gen = 0.0, 0.0
    W_f = model.wte.weight.float()
    with torch.no_grad():
        for vx, vy in val_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=model.cfg.use_bf16):
                h = model.forward_clean_only(vx)
            h_flat = h.reshape(-1, model.cfg.n_embd).float()
            t_flat = vy.reshape(-1)
            n_tok, chunk_loss = h_flat.shape[0], 0.0
            for i in range(0, n_tok, 1024):
                chunk_loss += F.cross_entropy(h_flat[i:i + 1024] @ W_f.T, t_flat[i:i + 1024], reduction="sum").item()
            tot_ce += chunk_loss / n_tok
            tot_gen += F.cross_entropy(h[:, -1, :].float() @ W_f.T, vy[:, -1]).item()
    model.train()
    return tot_ce / len(val_batches), tot_gen / len(val_batches)


@torch.no_grad()
def perturb_lm_head_slabs(
    credit: DUSTCreditEngine,
    l_idx: int,
    h_final: torch.Tensor,
    zipf_cache,
    P: int,
    sigma_head: float,
    slab_size: int,
    head_sel_slabs: int = 3,
    use_compile: bool = True,
):
    h_flat = h_final.reshape(-1, h_final.shape[-1])
    N_total = zipf_cache[-1][1]
    inv_2sigma = 1.0 / (2.0 * sigma_head)
    inv_P_N = 1.0 / float(P * N_total)
    subchunk_sel_fn = _head_subchunk_sel_comp if use_compile else _head_subchunk_sel_impl

    for s, e, bank_idx, weights, log_w, t_c, _, _, clean_bank_logits, clean_pos_score in zipf_cache:
        c_len = e - s
        h_c = h_flat[s:e]
        K_b = bank_idx.shape[0]

        z_bank_w = clean_bank_logits + log_w
        max_all = torch.maximum(clean_pos_score.unsqueeze(1), z_bank_w.max(dim=1, keepdim=True).values)
        pos_exp_clean = torch.exp(clean_pos_score.unsqueeze(1) - max_all)
        bank_exp_clean = weights * torch.exp(clean_bank_logits - max_all)
        Z_all_shifted = pos_exp_clean + bank_exp_clean.sum(dim=1, keepdim=True)

        xi_pos = torch.randn(P, c_len, device=h_c.device, dtype=torch.float32)
        delta_pos = sigma_head * xi_pos
        pos_p = clean_pos_score.unsqueeze(0) + delta_pos
        pos_m = clean_pos_score.unsqueeze(0) - delta_pos
        Z_rest_pos = (Z_all_shifted - pos_exp_clean).squeeze(1)
        log_Z_rest_pos = torch.where(
            Z_rest_pos > 0,
            max_all.squeeze(1) + torch.log(Z_rest_pos.clamp(min=1e-30)),
            -1e9,
        ).unsqueeze(0)
        lp_pos = -pos_p + torch.logaddexp(log_Z_rest_pos, pos_p)
        lm_pos = -pos_m + torch.logaddexp(log_Z_rest_pos, pos_m)
        credit.accumulate_head_slab(l_idx, t_c, h_c, xi_pos, lp_pos, lm_pos, sigma_head, N_total)

        n_full = K_b // slab_size
        k_vec = n_full * slab_size
        if n_full > 0:
            Z_slab_clean = bank_exp_clean[:, :k_vec].view(c_len, n_full, slab_size).sum(dim=-1)
            Z_rest_s = Z_all_shifted - Z_slab_clean
            log_Z_rest_all = max_all + torch.log(Z_rest_s.clamp(min=1e-30))
            z_w_all = z_bank_w[:, :k_vec].view(c_len, n_full, slab_size)

            m_sel = head_sel_slabs if (0 < head_sel_slabs < n_full) else n_full
            m_top = m_sel - 1
            _, top_idx = torch.topk(Z_slab_clean, m_top, dim=1, sorted=False)
            rand_u = torch.rand((c_len, n_full), device=h_c.device, dtype=torch.float32)
            rand_u.scatter_(1, top_idx, -1.0)
            rand_idx = rand_u.argmax(dim=1, keepdim=True)
            sel_idx = torch.cat((top_idx, rand_idx), dim=1)
            sel_w = torch.ones((c_len, m_sel), device=h_c.device, dtype=torch.float32)
            sel_w[:, m_top:] = float(n_full - m_top)
            z_w_sel = torch.gather(z_w_all, 1, sel_idx.unsqueeze(-1).expand(-1, -1, slab_size)).unsqueeze(2)
            log_Z_rest_sel = torch.gather(log_Z_rest_all, 1, sel_idx).unsqueeze(-1).unsqueeze(-1)

            contrib_sum = torch.zeros((k_vec, h_c.shape[-1]), device=h_c.device, dtype=torch.float32)
            sub_c = 256
            for cs in range(0, c_len, sub_c):
                ce = min(c_len, cs + sub_c)
                sc_len = ce - cs
                xi_all = torch.randn(sc_len, m_sel, P, slab_size, device=h_c.device, dtype=torch.float32)
                contrib_sum.add_(subchunk_sel_fn(
                    z_w_sel[cs:ce], log_Z_rest_sel[cs:ce], h_c[cs:ce], xi_all,
                    sel_idx[cs:ce], sel_w[cs:ce], n_full, sigma_head, inv_2sigma, inv_P_N,
                ))
            credit.accumulate_head_contrib(l_idx, bank_idx[:k_vec], contrib_sum)

        if k_vec < K_b:
            s_len = K_b - k_vec
            Z_rest_rem = (Z_all_shifted - bank_exp_clean[:, k_vec:].sum(dim=1, keepdim=True)).squeeze(1)
            log_Z_rest_rem = (max_all.squeeze(1) + torch.log(Z_rest_rem.clamp(min=1e-30))).unsqueeze(0)
            z_w_rem = z_bank_w[:, k_vec:].unsqueeze(0)

            xi_s = torch.randn(P, c_len, s_len, device=h_c.device, dtype=torch.float32)
            delta = xi_s * sigma_head
            zp = z_w_rem + delta
            lse_p = torch.logsumexp(zp, dim=-1)
            zp.sub_(2.0 * delta)
            lse_m = torch.logsumexp(zp, dim=-1)
            del zp, delta

            lp_s = torch.logaddexp(log_Z_rest_rem, lse_p) - clean_pos_score.unsqueeze(0)
            lm_s = torch.logaddexp(log_Z_rest_rem, lse_m) - clean_pos_score.unsqueeze(0)
            credit.accumulate_head_slab(l_idx, bank_idx[k_vec:], h_c, xi_s, lp_s, lm_s, sigma_head, N_total)


def _warmup_zipf_graphs(active: dict[str, Config], vocab_size: int):
    seen = set()
    for cfg in active.values():
        if cfg.device != "cuda":
            continue
        k_heavy = min(cfg.k_heavy, max(0, vocab_size - cfg.k_bank))
        v_tail = max(1, vocab_size - k_heavy)
        depth = cfg.tree_depth if v_tail > 2048 else 4
        M = 1 << depth
        k_c = min(cfg.v11_k_coarse, max(2, M // 2))
        eff_n = min(cfg.v11_sub_n, v_tail)
        metric = "poincare" if cfg.zipf_cluster_algo == "kmeans_poinc" else "spherical"
        key = (k_c, cfg.n_embd, eff_n, metric, cfg.polish_steps)
        if key in seen:
            continue
        seen.add(key)
        warmup_kmeans_graphs([(k_c, cfg.n_embd)], sub_n=eff_n, metric=metric, half_x=True, device=cfg.device)
        warmup_polish_graphs([(k_c, cfg.n_embd)], sub_n=eff_n, steps=cfg.polish_steps, metric=metric, half_x=True, device=cfg.device)


def _warmup_compiled_kernels(active: dict[str, Config], vocab_size: int):
    seen = set()
    has_bp = any(c.mode == "backprop" and c.use_compile for c in active.values())
    has_dust = any(c.mode != "backprop" and c.use_compile for c in active.values())
    for cfg in active.values():
        if not cfg.use_compile:
            continue
        key = (
            cfg.device, cfg.use_bf16, cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.mlp_hidden_dim,
            cfg.bias, cfg.block_size, cfg.owt_batch_size, cfg.pop_pairs, cfg.pert_attn,
            cfg.pert_head, cfg.k_bank, cfg.k_heavy, cfg.route_chunk_size, cfg.head_slab_size,
            cfg.head_sel_slabs, cfg.max_downstream_blocks,
        )
        if key in seen:
            continue
        seen.add(key)
        t0 = time.perf_counter()
        dev = cfg.device
        tmp_m = GPTZipfDUST(vocab_size, cfg).to(dev)
        tmp_m.leaf_tokens.copy_(
            torch.arange(tmp_m.M * tmp_m.S_bucket, device=dev).view(tmp_m.M, tmp_m.S_bucket) % vocab_size
        )
        tmp_m.leaf_valid.fill_(True)
        bx = torch.randint(0, vocab_size, (cfg.owt_batch_size, cfg.block_size), device=dev)
        by = torch.randint(0, vocab_size, (cfg.owt_batch_size, cfg.block_size), device=dev)

        if has_bp or has_dust:
            with torch.enable_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    hf = tmp_m.forward_clean_only(bx)
                zc = tmp_m.build_zipf_cache(hf.detach(), by, cache_weights=False)
                loss = tmp_m.eval_zipf_cached_loss(hf, zc, reduce_mean=True, use_cached_w=False)
                loss.backward()
                tmp_m.zero_grad(set_to_none=True)

        if has_dust:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    hf, blk_cache = tmp_m.forward_clean_cached(bx)
                zc = tmp_m.build_zipf_cache(hf, by, cache_weights=True)
                for l_idx, (lin, (b_idx, kind, _)) in enumerate(zip(tmp_m.pert_layers, tmp_m.pert_meta)):
                    if kind == "lm_head":
                        specs = [(l.in_features, l.out_features, k == "lm_head") for l, (_, k, _) in zip(tmp_m.pert_layers, tmp_m.pert_meta)]
                        tmp_credit = DUSTCreditEngine(specs, replace(cfg, mode="reg_dust"))
                        tmp_credit.begin_step(tmp_m.pert_layers)
                        perturb_lm_head_slabs(
                            tmp_credit, l_idx, hf, zc,
                            cfg.pop_pairs, cfg.sigma_head, cfg.head_slab_size,
                            head_sel_slabs=cfg.head_sel_slabs, use_compile=True,
                        )
                        del tmp_credit
                        break
                    elif b_idx == 0:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                            tmp_m.forward_isolated_layer(blk_cache, b_idx, kind, cfg.pop_pairs, cfg.sigma, zc)

            def _dummy_bp():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    hf_bp = tmp_m.forward_clean_only(bx)
                return tmp_m.eval_zipf_cached_loss(hf_bp, zc, reduce_mean=True, use_cached_w=False)

            dummy_dws = [torch.zeros_like(l.weight) for l in tmp_m.pert_layers]
            compute_cos_bp(tmp_m.pert_layers, dummy_dws, [None] * len(tmp_m.pert_layers), _dummy_bp)

        if dev == "cuda":
            torch.cuda.synchronize()
        del tmp_m
        if dev == "cuda":
            torch.cuda.empty_cache()
        print(f"  [WARMUP COMPILE] L={cfg.n_layer} C={cfg.n_embd} B={cfg.owt_batch_size} P={cfg.pop_pairs} in {(time.perf_counter() - t0):.2f}s")


def _step_model_once(
    cfg: Config,
    model: GPTZipfDUST,
    opt,
    credit: DUSTCreditEngine | None,
    bx: torch.Tensor,
    by: torch.Tensor,
    it: int,
    compute_cos: bool,
) -> float | None:
    step = it + 1
    lr = get_lr(it, cfg)
    for pg in opt.param_groups:
        pg["lr"] = lr

    model.track_targets(by)
    if (step in cfg.early_warmup_steps) or (step % cfg.v11_interval == 0):
        model.refresh_vocab_tree()

    opt.zero_grad(set_to_none=True)
    if cfg.mode == "backprop":
        with torch.enable_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                h_final = model.forward_clean_only(bx)
            zipf_cache = model.build_zipf_cache(h_final.detach(), by, cache_weights=False)
            loss = model.eval_zipf_cached_loss(h_final, zipf_cache, reduce_mean=True, use_cached_w=False)
            loss.backward()
        opt.step()
        return 1.0 if compute_cos else None

    layers = model.pert_layers
    cos_val = None
    with torch.no_grad():
        B, T = bx.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
            h_final, blk_cache = model.forward_clean_cached(bx)
        zipf_cache = model.build_zipf_cache(h_final, by, cache_weights=True)

        credit.begin_step(layers)
        for l_idx, (lin, (b_idx, kind, c_decay)) in enumerate(zip(layers, model.pert_meta)):
            if kind == "lm_head":
                perturb_lm_head_slabs(
                    credit, l_idx, h_final, zipf_cache,
                    cfg.pop_pairs, cfg.sigma_head, cfg.head_slab_size,
                    head_sel_slabs=cfg.head_sel_slabs, use_compile=cfg.use_compile,
                )
            else:
                if kind == "attn_qkv":
                    x_in = blk_cache[b_idx]["ln1_x"]
                elif kind == "attn_proj":
                    x_in = blk_cache[b_idx]["attn_y"]
                elif kind == "mlp_fc":
                    x_in = blk_cache[b_idx]["ln2_x"]
                else:
                    x_in = blk_cache[b_idx]["mlp_h"]
                x_in_flat = x_in.reshape(B * T, -1)

                k_l = credit.prepare_layer_probes(l_idx, x_in_flat)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    losses_p, xi_l = model.forward_isolated_layer(
                        blk_cache, b_idx, kind, cfg.pop_pairs, cfg.sigma, zipf_cache,
                    )
                credit.compute_layer_grad(
                    l_idx, lin, x_in_flat, xi_l, losses_p[0], losses_p[1],
                    cfg.sigma, k_l=k_l, B_seq=B, T_seq=T, credit_decay=c_decay,
                )

        dWs_total, dWs_est, _ = credit.finish_step(need_stats=compute_cos)

        if compute_cos:
            def bp_loss_fn():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    hf = model.forward_clean_only(bx)
                return model.eval_zipf_cached_loss(hf, zipf_cache, reduce_mean=True, use_cached_w=False)
            cos_val = compute_cos_bp(layers, dWs_est, [None] * len(layers), bp_loss_fn)

        for l_idx, lin in enumerate(layers):
            lin.weight.grad = dWs_total[l_idx]

        if not cfg.pert_head:
            h_flat = h_final.reshape(-1, cfg.n_embd).float()
            N_tok = h_flat.shape[0]
            dW_head = torch.zeros_like(model.lm_head.weight)
            for s, e, bank_idx, weights, _, t_c, _, _, z_bank, z_pos in zipf_cache:
                h_c = h_flat[s:e]
                m_all = torch.maximum(z_pos.unsqueeze(1), z_bank.masked_fill(weights == 0, -1e9).max(dim=1, keepdim=True).values)
                p_exp = torch.exp(z_pos.unsqueeze(1) - m_all)
                b_exp = weights * torch.exp(z_bank - m_all)
                Z = p_exp + b_exp.sum(dim=1, keepdim=True)
                g_pos = (p_exp / Z - 1.0) / float(N_tok)
                g_bank = (b_exp / Z) / float(N_tok)
                dW_head.index_add_(0, t_c, (g_pos * h_c).to(dW_head.dtype))
                dW_head.index_add_(0, bank_idx, (g_bank.T @ h_c).to(dW_head.dtype))
            model.lm_head.weight.grad = dW_head

    opt.step()
    return cos_val


def _build_chunk_bounds(max_iters: int, chunk_steps: int, nan_check_step: int) -> list[tuple[int, int]]:
    bounds = sorted(set(
        [0, max_iters]
        + list(range(chunk_steps, max_iters, chunk_steps))
        + ([nan_check_step] if 0 < nan_check_step < max_iters else [])
    ))
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def run_owt(active: dict[str, Config], base_cfg: Config, log_path: Path):
    _, vocab_size = utils.get_meta("openwebtext", always_byte=False)
    get_batch = utils.get_get_batch(base_cfg.block_size, base_cfg.owt_batch_size, "openwebtext", base_cfg.device)

    stream_batches, val_batches, reg0_val_batches = build_stream_batches(base_cfg, get_batch)
    _warmup_zipf_graphs(active, vocab_size)
    _warmup_compiled_kernels(active, vocab_size)

    utils.seed_all(base_cfg.seed + 1)
    data_rng_state = utils.capture_rng_state()

    names = list(active.keys())
    models, opts, credits = {}, {}, {}
    total_ms = {n: 0.0 for n in names}
    history: dict[str, dict[int, dict]] = {n: {} for n in names}
    eval_steps_seen: list[int] = []

    eval_desc = (
        f"{base_cfg.nan_check_step},every_{base_cfg.eval_interval}"
        if base_cfg.nan_check_step > 0 else f"every_{base_cfg.eval_interval}"
    )

    print(f"Log file: {log_path}")
    print(
        f"Device: {base_cfg.device} | Vocab: {vocab_size} | Stream: {base_cfg.stream} | "
        f"L={base_cfg.n_layer} C={base_cfg.n_embd} B={base_cfg.owt_batch_size} k_bank={base_cfg.k_bank} "
        f"opt={base_cfg.opt} (grms={base_cfg.use_grms},soap={base_cfg.use_soap},kf={base_cfg.kron_freq},qi={base_cfg.q_init_step}) "
        f"lr={base_cfg.learning_rate} P={base_cfg.pop_pairs} sigma={base_cfg.sigma} "
        f"bf16={base_cfg.use_bf16} compile={base_cfg.use_compile} slabs={base_cfg.head_sel_slabs} "
        f"dwn={base_cfg.max_downstream_blocks} proj={base_cfg.zipf_proj_dim} | chunk={base_cfg.chunk_steps} eval={eval_desc}"
    )
    print(f"Active ({len(names)}): {names}")

    for name, cfg in active.items():
        utils.seed_all(cfg.seed)
        model = GPTZipfDUST(vocab_size, cfg).to(cfg.device)
        model.refresh_vocab_tree()

        layers = model.pert_layers
        if cfg.mode == "backprop":
            params = list(model.parameters())
        else:
            params = [p for l in layers for p in l.parameters()]
            if not cfg.pert_head:
                params.extend(list(model.lm_head.parameters()))
        opt = build_opt(params, cfg)

        specs = [
            (l.in_features, l.out_features, kind == "lm_head")
            for l, (_, kind, _) in zip(layers, model.pert_meta)
        ]
        credit = DUSTCreditEngine(specs, cfg) if cfg.mode != "backprop" else None
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  [INIT] {name:<14} mode={cfg.mode:<9} ({n_params:5.2f}M params)")

        models[name] = model
        opts[name] = opt
        credits[name] = credit

    col_w = {n: max(len(n), 16) for n in names}

    def print_table_header(with_stat_hint: bool = True):
        print(f"{'Step':<6} | " + " | ".join(f"{n:<{col_w[n]}}" for n in names) + " | ms/step")
        hint = "cos_bp b/r2" if with_stat_hint else ""
        print(f"{'':<6} | " + " | ".join(f"{' val_ce    gen':<{col_w[n]}}" for n in names) + f" | {hint}")

    def print_step_loss_row(step: int):
        loss_cells, ms_cells = [], []
        for n in names:
            rec = history[n][step]
            val_str = f"{rec['val_ce']:7.4f} {rec['val_gen']:7.4f}"
            loss_cells.append(f"{val_str:<{col_w[n]}}")
            ms_cells.append(f"{rec['ms']:5.1f}")
        print(f"{step:<6d} | " + " | ".join(loss_cells) + " | " + " / ".join(ms_cells))

    def print_step_stat_rows(step: int):
        stat_cells, reg0_cells, k_strs = [], [], []
        for n in names:
            rec = history[n][step]
            stat_str = f"{rec['cos_bp']:+6.3f} {rec['beta']:4.2f}/{rec['r2_w']:4.2f}"
            stat_cells.append(f"{stat_str:<{col_w[n]}}")
            if rec["reg0_ce"] is not None:
                reg_str = f"{rec['reg0_ce']:7.4f}"
                reg0_cells.append(f"{reg_str:<{col_w[n]}}")
            if rec["k_live"]:
                k_strs.append(f"{n}={rec['k_live']}")
        k_tail = ("K: " + " ".join(k_strs)) if k_strs else "cos b/r2"
        print(f"{'  stat':<6} | " + " | ".join(stat_cells) + f" | {k_tail}")
        if reg0_cells:
            print(f"{'  reg0':<6} | " + " | ".join(reg0_cells) + " | reg0_ce")

    chunks = _build_chunk_bounds(base_cfg.max_iters, base_cfg.chunk_steps, base_cfg.nan_check_step)
    print_table_header(with_stat_hint=True)

    last_completed_chunk_end = 0
    try:
        for s_chunk, e_chunk in chunks:
            if stream_batches is None:
                utils.restore_rng_state(data_rng_state)
                chunk_batches = [get_batch("train", base_cfg.block_size) for _ in range(e_chunk - s_chunk)]
                data_rng_state = utils.capture_rng_state()
            else:
                chunk_batches = stream_batches[s_chunk:e_chunk]

            chunk_eval_steps: list[int] = []

            for name in names:
                cfg = active[name]
                model = models[name]
                opt = opts[name]
                credit = credits[name]

                utils.seed_all(cfg.seed + 1000 + s_chunk)
                if cfg.device == "cuda":
                    torch.cuda.synchronize()
                t_iv0 = time.perf_counter()
                iv_steps = 0
                last_cos = 1.0 if cfg.mode == "backprop" else 0.0

                for local_i, it in enumerate(range(s_chunk, e_chunk)):
                    step = it + 1
                    is_eval = (
                        (cfg.nan_check_step > 0 and step == cfg.nan_check_step)
                        or (step % cfg.eval_interval == 0)
                        or (step == cfg.max_iters)
                    )
                    bx, by = chunk_batches[local_i]

                    cos_v = _step_model_once(cfg, model, opt, credit, bx, by, it, compute_cos=is_eval)
                    if cos_v is not None:
                        last_cos = cos_v
                    iv_steps += 1

                    if is_eval:
                        if cfg.device == "cuda":
                            torch.cuda.synchronize()
                        iv_ms = (time.perf_counter() - t_iv0) * 1000.0
                        total_ms[name] += iv_ms
                        avg_ms = iv_ms / max(1, iv_steps)

                        v_ce, v_gen = evaluate_gpt_full_vocab(model, val_batches)
                        reg0_ce = evaluate_gpt_full_vocab(model, reg0_val_batches)[0] if reg0_val_batches is not None else None

                        r2_s = credit.last_r2 if credit is not None else 0.0
                        r2_w = credit.last_r2_w if credit is not None else 0.0
                        k_live = list(credit.last_k_live) if credit is not None else []

                        history[name][step] = {
                            "val_ce": v_ce,
                            "val_gen": v_gen,
                            "reg0_ce": reg0_ce,
                            "cos_bp": last_cos,
                            "beta": r2_s,
                            "r2_w": r2_w,
                            "k_live": k_live,
                            "ms": avg_ms,
                        }
                        if name == names[0]:
                            chunk_eval_steps.append(step)

                        if cfg.device == "cuda":
                            torch.cuda.synchronize()
                        t_iv0 = time.perf_counter()
                        iv_steps = 0

                if iv_steps > 0:
                    if cfg.device == "cuda":
                        torch.cuda.synchronize()
                    total_ms[name] += (time.perf_counter() - t_iv0) * 1000.0

            for step in chunk_eval_steps:
                eval_steps_seen.append(step)
                print_step_loss_row(step)
                print_step_stat_rows(step)

            last_completed_chunk_end = e_chunk
            del chunk_batches

    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED at chunk <= {last_completed_chunk_end}] Printing completed summary...")

    if eval_steps_seen:
        print("\n--- SHEET LOSS TABLE (copy-paste) ---")
        print_table_header(with_stat_hint=False)
        for step in eval_steps_seen:
            print_step_loss_row(step)

        last_step = eval_steps_seen[-1]
        first_step = eval_steps_seen[0]
        print(f"\n  --- OWT SUMMARY (step {last_step}) ---")
        for n in names:
            if last_step not in history[n]:
                continue
            rec = history[n][last_step]
            first_reg0 = history[n][first_step]["reg0_ce"]
            reg0 = rec["reg0_ce"]
            fgt = (reg0 - first_reg0) if (first_reg0 is not None and reg0 is not None) else None
            ret_s = f" | reg0_ce: {reg0:.4f} (d={fgt:+.4f})" if reg0 is not None else ""
            avg_ms = total_ms[n] / max(1, last_step)
            ppl = math.exp(min(20.0, rec["val_ce"]))
            print(
                f"  {n:<12} | val_ce: {rec['val_ce']:.4f} | val_gen: {rec['val_gen']:.4f} | "
                f"ppl: {ppl:7.2f} | cos_bp: {rec['cos_bp']:+.3f} | beta: {rec['beta']:.3f} | "
                f"r2_w: {rec['r2_w']:.3f}{ret_s} | {avg_ms:6.2f} ms/step"
            )
    print(f"Saved full run log to: {log_path}")

    del models, opts, credits
    if base_cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default=None, choices=["owt"])
    p.add_argument("--opt", type=str, default=None, choices=["adamw", "soap"])
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--beta2", type=float, default=None)
    p.add_argument("--kron_freq", type=int, default=None)
    p.add_argument("--q_init_step", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--no_grms", action="store_true")
    p.add_argument("--no_soap", action="store_true")
    p.add_argument("--zipf_proj_dim", type=int, default=None)
    p.add_argument("--pop_pairs", type=int, default=None)
    p.add_argument("--sigma", type=float, default=None)
    p.add_argument("--sigma_head", type=float, default=None)
    p.add_argument("--route_chunk_size", type=int, default=None)
    p.add_argument("--head_sel_slabs", type=int, default=None)
    p.add_argument("--max_downstream_blocks", type=int, default=None)
    p.add_argument("--max_iters", type=int, default=None)
    p.add_argument("--eval_interval", type=int, default=None)
    p.add_argument("--nan_check_step", type=int, default=None)
    p.add_argument("--chunk_steps", type=int, default=None)
    p.add_argument("--n_layer", type=int, default=None)
    p.add_argument("--n_embd", type=int, default=None)
    p.add_argument("--owt_batch_size", type=int, default=None)
    p.add_argument("--pert_attn", action="store_true")
    p.add_argument("--no_pert_head", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--stream", type=str, default=None, choices=["iid", "continual", "curriculum", "sparse"])
    p.add_argument("--modes", nargs="+", default=None)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    cli_overrides: dict = {}
    if args.dataset is not None:
        cli_overrides["dataset"] = args.dataset
    if args.opt is not None:
        cli_overrides["opt"] = args.opt
    if args.lr is not None:
        cli_overrides["learning_rate"] = args.lr
        cli_overrides["min_lr"] = args.lr * 0.1
    if args.beta2 is not None:
        cli_overrides["beta2"] = args.beta2
    if args.kron_freq is not None:
        cli_overrides["kron_freq"] = args.kron_freq
    if args.q_init_step is not None:
        cli_overrides["q_init_step"] = args.q_init_step
    if args.gamma is not None:
        cli_overrides["gamma"] = args.gamma
    if args.no_grms:
        cli_overrides["use_grms"] = False
    if args.no_soap:
        cli_overrides["use_soap"] = False
    if args.zipf_proj_dim is not None:
        cli_overrides["zipf_proj_dim"] = args.zipf_proj_dim
    if args.pop_pairs is not None:
        cli_overrides["pop_pairs"] = args.pop_pairs
    if args.sigma is not None:
        cli_overrides["sigma"] = args.sigma
    if args.sigma_head is not None:
        cli_overrides["sigma_head"] = args.sigma_head
    if args.route_chunk_size is not None:
        cli_overrides["route_chunk_size"] = args.route_chunk_size
    if args.head_sel_slabs is not None:
        cli_overrides["head_sel_slabs"] = args.head_sel_slabs
    if args.max_downstream_blocks is not None:
        cli_overrides["max_downstream_blocks"] = args.max_downstream_blocks
    if args.max_iters is not None:
        cli_overrides["max_iters"] = args.max_iters
    if args.eval_interval is not None:
        cli_overrides["eval_interval"] = args.eval_interval
    if args.nan_check_step is not None:
        cli_overrides["nan_check_step"] = args.nan_check_step
    if args.chunk_steps is not None:
        cli_overrides["chunk_steps"] = args.chunk_steps
    if args.n_layer is not None:
        cli_overrides["n_layer"] = args.n_layer
    if args.n_embd is not None:
        cli_overrides["n_embd"] = args.n_embd
        cli_overrides["mlp_hidden_dim"] = 4 * args.n_embd
    if args.owt_batch_size is not None:
        cli_overrides["owt_batch_size"] = args.owt_batch_size
    if args.pert_attn:
        cli_overrides["pert_attn"] = True
    if args.no_pert_head:
        cli_overrides["pert_head"] = False
    if args.bf16:
        cli_overrides["use_bf16"] = True
    if args.no_compile:
        cli_overrides["use_compile"] = False
    if args.stream is not None:
        cli_overrides["stream"] = args.stream

    base_cfg = replace(BASE_CFG, **cli_overrides) if cli_overrides else BASE_CFG

    if args.modes is not None:
        active = {}
        for m in args.modes:
            cfg = EXPERIMENTS[m][1] if m in EXPERIMENTS else replace(BASE_CFG, mode=m)
            active[m] = replace(cfg, **cli_overrides) if cli_overrides else cfg
    else:
        active = {
            name: (replace(cfg, **cli_overrides) if cli_overrides else cfg)
            for name, (enabled, cfg) in EXPERIMENTS.items()
            if enabled
        }

    log_path, log_fh = setup_run_logger("out/runs")
    try:
        run_owt(active, base_cfg, log_path)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_fh.close()


if __name__ == "__main__":
    main()