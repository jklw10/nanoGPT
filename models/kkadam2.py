"""
kkadam.py
Head-to-head OpenWebText LM benchmark (dense_zipf_poinc_4k) comparing:
  - AdamW baseline
  - UnifiedKreinEntropicOptimizer (original)
  - LeanKreinEntropicOptimizer (curl-free Sherman-Morrison sandwich + smooth NGD)
  - Plus UFO + PerpGrad + KVarsANNA combos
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
from optimizers.kreinadam import UnifiedKreinEntropicOptimizer
from optimizers.tritonkkadam import LeanKreinEntropicOptimizer
from optimizers.kkadam3 import UncollapsedKreinOptimizer
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer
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

    reproj_interval: int = 50
    v11_interval: int = 1000
    early_warmup_steps: tuple[int, ...] = (25, 100)

    mlp_type: str = "dense_base"
    hidden_dim: int = 1024

    # Optimizer & Regularization Flags
    optimizer_engine: str = "adamw"  # "adamw" | "krein_adam" | "lean_krein"
    weight_decay: float = 0.01

    # KVarsANNA (Live K-VARS on residual-side MLP outputs)
    use_anna: bool = False
    anna_lambda: float = 0.02
    anna_start: int = 1000
    anna_ramp: int = 1000
    anna_buf_size: int = 4096
    anna_reproj_interval: int = 50
    anna_k_init: tuple[int, ...] = (16, 32, 48, 64)
    anna_var_floor: float = 0.05
    anna_prec_max: float = 10.0
    anna_dsq_cap_q: float = 0.95
    anna_min_cluster_w: float = 0.01
    anna_robust_cap_q: float = 0.95
    anna_use_rank1: bool = False

    use_ufo_mlp: bool = False
    ufo_lambda: float = 0.05
    ufo_warmup: int = 0
    ufo_sel_decay: int = 10000

    use_perp_grad: bool = False

    # Original Krein-Adam flags
    use_krein_space: bool = True
    use_krein_kron: bool = False
    krein_gamma: float = 1e-4
    krein_beta_cov: float = 0.1
    krein_steps_ns: int = 2

    # Lean-Krein flags
    lean_sm_alpha: float = 0.5
    lean_beta_sm: float = 0.95
    lean_delta: float = 0.1
    lean_lambda_ngd: float = 1.0
    lean_use_sm: bool = True
    lean_use_grms: bool = False
    use_soap: bool = False
    kron_freq: int = 10


BASE_CFG = Config()

EXPERIMENTS = {
    # 1. Baseline AdamW
    "poinc_adamw": (False, BASE_CFG),

    "poinc_krein_orig": (False, replace(
        BASE_CFG, optimizer_engine="krein_adam", weight_decay=0.01
    )),

    "poinc_lean_clean": (False, replace(
        BASE_CFG, optimizer_engine="lean_krein", weight_decay=0.01,
        lean_use_sm=True, lean_use_grms=False,
    )),
    "poinc_true_krein": (False, replace(
        BASE_CFG, optimizer_engine="true_krein", weight_decay=0.01,
        lean_use_sm=True, lean_use_grms=True,
    )),
    "adam_cce": (True, replace(
        BASE_CFG, optimizer_engine="adam", weight_decay=0.01,
        loss_mode = "cce"
    )),
    "poinc_soap_50_cce": (True, replace(
        BASE_CFG, optimizer_engine="krein5", weight_decay=0.01,
        lean_use_grms=True,
        use_soap = True,
        kron_freq = 50,
        loss_mode = "cce"
    )),
    "poinc_soap_50": (True, replace(
        BASE_CFG, optimizer_engine="krein5", weight_decay=0.01,
        lean_use_grms=True,
        use_soap = True,
        kron_freq = 50,
    )),
    "poinc_soap_10": (False, replace(
        BASE_CFG, optimizer_engine="krein5", weight_decay=0.01,
        lean_use_grms=True,
        use_soap = True,
    )),
    "poinc_krein5_soapless": (False, replace(
        BASE_CFG, optimizer_engine="krein5", weight_decay=0.01,
        lean_use_grms=True,
        use_soap = False,
    )),
    "poinc_lean_grms": (False, replace(
        BASE_CFG, optimizer_engine="lean_krein", weight_decay=0.01,
        lean_use_sm=True, lean_use_grms=True,
    )),
# 5. LeanKrein + GRMS + KVarsANNA A/B verification
    "poinc_adam_anna": (False, replace(
        BASE_CFG, optimizer_engine="adam", weight_decay=0.01,
        use_anna=True,
    )),
    # 5. LeanKrein + GRMS + KVarsANNA A/B verification
    "poinc_lean_grms_anna": (False, replace(
        BASE_CFG, optimizer_engine="lean_krein", weight_decay=0.01,
        lean_use_sm=True, lean_use_grms=True,
        use_anna=True,
    )),

    # 6. Chess Arm 21 Port: Original Krein + PerpGrad + UFO
    "poinc_krein_ufo_p": (False, replace(
        BASE_CFG, optimizer_engine="krein_adam", weight_decay=0.01,
        use_ufo_mlp=True, use_perp_grad=True,
    )),

    # 7. Lean Arm 21 Port: LeanKrein + PerpGrad + UFO
    "poinc_lean_ufo_p": (False, replace(
        BASE_CFG, optimizer_engine="lean_krein", weight_decay=0.01,
        use_ufo_mlp=True, use_perp_grad=True,
        lean_use_sm=True, lean_use_grms=False,
    )),

    # 8. Lean Arm 21 Port + KVarsANNA
    "poinc_lean_ufo_p_anna": (False, replace(
        BASE_CFG, optimizer_engine="lean_krein", weight_decay=0.01,
        use_ufo_mlp=True, use_perp_grad=True,
        lean_use_sm=True, lean_use_grms=False,
        use_anna=True,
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


class KVarsANNAManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.n_layers = cfg.n_layer
        self.dim = cfg.n_embd
        self.buf_size = cfg.anna_buf_size
        self.device = torch.device(cfg.device)

        if len(cfg.anna_k_init) == self.n_layers:
            self.k_init = list(cfg.anna_k_init)
        else:
            k_lo = cfg.anna_k_init[0] if cfg.anna_k_init else 16
            k_hi = cfg.anna_k_init[-1] if cfg.anna_k_init else 64
            if self.n_layers == 1:
                self.k_init = [k_lo]
            else:
                self.k_init = [
                    int(round(k_lo * (k_hi / k_lo) ** (l / (self.n_layers - 1))))
                    for l in range(self.n_layers)
                ]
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

        self._diag_steps = 0
        self._diag_inlier_frac_sum = 0.0
        self._diag_dsq_sum = 0.0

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
        k_max_l = max(k_init_l, min_k_l * 2)

        if self.M[l] is None:
            M, V_diag, cluster_w, _, info = kvars_fit(
                x_buf,
                k_init=k_init_l,
                em_iters=10,
                auto_merge=True,
                collide_drop_thresh=0.11,
                sub_n=None,
                robust_cap_q=self.cfg.anna_robust_cap_q,
                min_child_w=4.0,
                var_shrink=8.0,
                var_floor=1e-4,
                use_rank1=self.cfg.anna_use_rank1,
            )
            if M.shape[0] < min_k_l and k_init_l >= min_k_l:
                M2, V2, w2, _, info2 = kvars_fit(
                    x_buf,
                    k_init=k_init_l,
                    em_iters=10,
                    auto_merge=False,
                    sub_n=None,
                    robust_cap_q=self.cfg.anna_robust_cap_q,
                    min_child_w=4.0,
                    var_shrink=8.0,
                    var_floor=1e-4,
                    use_rank1=self.cfg.anna_use_rank1,
                )
                if M2.shape[0] >= M.shape[0]:
                    M, V_diag, cluster_w, info = M2, V2, w2, info2
            self.M[l] = M
            self.V_diag[l] = V_diag
            self.cluster_w[l] = cluster_w
            self.rank1[l] = info.get("rank1") if self.cfg.anna_use_rank1 else None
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
            robust_cap_q=self.cfg.anna_robust_cap_q,
            min_child_w=4.0,
            var_shrink=8.0,
            var_floor=1e-4,
            use_rank1=self.cfg.anna_use_rank1,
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
                robust_cap_q=self.cfg.anna_robust_cap_q,
                min_child_w=4.0,
                var_shrink=8.0,
                var_floor=1e-4,
                use_rank1=self.cfg.anna_use_rank1,
                rank1_prev=r1_prev,
                prior_weight=16.0,
                ood_z=3.0,
                min_ood_pts=12,
            )
            if M_new2.shape[0] >= M_new.shape[0]:
                M_new, V_new, w_new, info = M_new2, V_new2, w_new2, info2

        if M_new.shape[0] >= min(min_k_l, k_curr):
            self.M[l] = M_new
            self.V_diag[l] = V_new
            self.cluster_w[l] = w_new
            self.rank1[l] = info.get("rank1") if self.cfg.anna_use_rank1 else None

    def step_loss(self, reps: list[torch.Tensor], step: int) -> torch.Tensor | None:
        if step < self.cfg.anna_start:
            with torch.no_grad():
                for l, h in enumerate(reps):
                    self._push_layer(l, zscore_columns(h.detach().float()))
            return None

        need_refresh = (
            self.M[0] is None
            or ((step - self.cfg.anna_start) % max(1, self.cfg.anna_reproj_interval) == 0)
        )

        layer_losses = []
        inlier_frac_acc = 0.0
        dsq_acc = 0.0

        for l, h in enumerate(reps):
            r_l = zscore_columns(h.float())
            r_det = r_l.detach()
            with torch.no_grad():
                self._push_layer(l, r_det)
                if need_refresh or self.M[l] is None:
                    self._fit_or_reproject_layer(l)

                M_l = self.M[l]
                V_l = self.V_diag[l]
                w_l = self.cluster_w[l]
                k_idx = kvars_predict(r_det, M_l, V_l, w_l, rank1=self.rank1[l])

                mu_k = M_l[k_idx]
                var_k = V_l[k_idx]
                d_sq = ((r_det - mu_k).pow(2) / (var_k + self.cfg.anna_var_floor)).mean(dim=-1)

                valid_w = w_l >= self.cfg.anna_min_cluster_w
                if valid_w.any():
                    valid_cluster = valid_w[k_idx]
                else:
                    valid_cluster = torch.ones_like(k_idx, dtype=torch.bool)

                q_cap = torch.quantile(d_sq, self.cfg.anna_dsq_cap_q)
                inlier_mask = valid_cluster & (d_sq <= q_cap)
                inlier_f = inlier_mask.float()
                n_inliers = inlier_f.sum()

                inlier_frac_acc += (n_inliers / max(1, r_det.shape[0])).item()
                if n_inliers > 0:
                    dsq_acc += ((d_sq * inlier_f).sum() / n_inliers).item()
                else:
                    dsq_acc += d_sq.mean().item()

                prec_k = (1.0 / (var_k + self.cfg.anna_var_floor)).clamp(max=self.cfg.anna_prec_max)

            diff = r_l - mu_k
            per_sample = (diff.pow(2) * prec_k).mean(dim=-1)
            layer_loss = (per_sample * inlier_f).sum() / n_inliers.clamp(min=1.0)
            layer_losses.append(layer_loss)

        self._diag_steps += 1
        self._diag_inlier_frac_sum += inlier_frac_acc / self.n_layers
        self._diag_dsq_sum += dsq_acc / self.n_layers

        return torch.stack(layer_losses).mean()

    def pop_diagnostics(self) -> str | None:
        if self._diag_steps == 0 or self.M[0] is None:
            return None
        k_live = [int(m.shape[0]) for m in self.M if m is not None]
        pct_in = 100.0 * (self._diag_inlier_frac_sum / self._diag_steps)
        mean_dsq = self._diag_dsq_sum / self._diag_steps
        self._diag_steps = 0
        self._diag_inlier_frac_sum = 0.0
        self._diag_dsq_sum = 0.0
        return f"K={k_live} | inliers={pct_in:.1f}% | d_sq={mean_dsq:.3f}"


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


class DenseMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln_1(x))
        mlp_out, h_pool, res_pool = self.mlp(self.ln_2(x))
        return x + mlp_out, h_pool, res_pool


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
            ce_loss = self._loss_zipf_routed(h_flat, t_flat)
        elif self.cfg.loss_mode == "cce":
            ce_loss = cut_cross_entropy.linear_cross_entropy(h.to(torch.bfloat16), 
                                        self.lm_head.weight.to(torch.bfloat16), 
                                        targets, 
                                        impl='torch_compile')
        else:
            logits = self.lm_head(h)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        return h, ce_loss, mlp_acts_list, res_acts_list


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

    # Deterministic validation set from BASE_CFG.seed
    utils.seed_all(BASE_CFG.seed)
    val_batches = [get_batch("val", BASE_CFG.block_size) for _ in range(BASE_CFG.eval_iters)]

    # Deterministic, isolated RNG stream for training batches (independent of eval_iters & active models)
    utils.seed_all(BASE_CFG.seed + 1)
    data_rng_state = utils.capture_rng_state()
    bx_s, by_s = get_batch("train", BASE_CFG.block_size)

    _warmup_vocab_graphs(active)

    raw_models, models, optimizers, cfgs = {}, {}, {}, {}
    ufos, ufo_opts, anna_mgrs = {}, {}, {}

    for name, cfg in active.items():
        utils.seed_all(cfg.seed)
        m = GPT(cfg).to(cfg.device)
        m.refresh_vocab_tree()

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
        elif cfg.optimizer_engine == "true_krein":
            opt = UncollapsedKreinOptimizer(
                m.parameters(),
                lr=cfg.learning_rate,
                beta1=0.9,
                beta2=0.999,
                weight_decay=cfg.weight_decay,
                tension_decay=0.5,
                slack_ratio=1.0,
                gamma=cfg.krein_gamma,
                delta=cfg.lean_delta,
                lambda_ngd=cfg.lean_lambda_ngd,
                use_grms=cfg.lean_use_grms,

            )
        elif cfg.optimizer_engine == "krein5":
            opt = PoincareSOAPOptimizer(
                m.parameters(),
                lr=cfg.learning_rate,
                beta1=0.9,
                beta2=0.999,
                weight_decay=cfg.weight_decay,
                use_grms=cfg.lean_use_grms,
                use_soap=cfg.use_soap,
                kron_freq=cfg.kron_freq,
            )
        elif cfg.optimizer_engine == "lean_krein":
            opt = LeanKreinEntropicOptimizer(
                m.parameters(),
                lr=cfg.learning_rate,
                beta1=0.9,
                beta2=0.999,
                gamma=cfg.krein_gamma,
                delta=cfg.lean_delta,
                lambda_ngd=cfg.lean_lambda_ngd,
                weight_decay=cfg.weight_decay,
                use_grms=cfg.lean_use_grms,
            )
        else:
            opt = torch.optim.AdamW(
                m.parameters(),
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=cfg.weight_decay,
                fused=(cfg.device == "cuda"),
            )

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

        if cfg.use_anna:
            anna_mgrs[name] = KVarsANNAManager(cfg)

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
    utils.seed_all(BASE_CFG.seed + 2)

    for it in range(BASE_CFG.max_iters):
        model_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(data_rng_state)
        bx, by = get_batch("train", BASE_CFG.block_size)
        data_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(model_rng_state)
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
                _, loss, mlp_acts, res_acts = model(bx, by)

                if cfg.use_ufo_mlp and name in ufos:
                    lam_ufo = cfg.ufo_lambda * min(1.0, step / max(1, cfg.ufo_warmup))
                    if lam_ufo > 0.0:
                        loss = loss + lam_ufo * ufo_aux_loss(mlp_acts, ufos[name])

                if cfg.use_anna and name in anna_mgrs:
                    l_anna = anna_mgrs[name].step_loss(res_acts, step)
                    if l_anna is not None and step > cfg.anna_start:
                        ramp_anna = min(1.0, (step - cfg.anna_start) / max(1, cfg.anna_ramp))
                        loss = loss + cfg.anna_lambda * ramp_anna * l_anna

            loss.backward()

            if cfg.use_perp_grad:
                apply_perp_grad(model)

            opt.step()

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
            for name, mgr in anna_mgrs.items():
                diag = mgr.pop_diagnostics()
                if diag is not None:
                    print(f"       | [KVarsANNA {name}] {diag}")


if __name__ == "__main__":
    run_benchmarks()