from dataclasses import dataclass, replace
import argparse
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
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


# ==========================================
# 1. CONFIG & ABLATIONS
# ==========================================
@dataclass(frozen=True)
class Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 2026
    use_bf16: bool = False

    # Env
    batch_size: int = 256
    maze_size: int = 10
    hunger_rate: float = 0.025
    fast_steps: int = 40
    starve_steps: int = 120
    stream: str = "interleaved"  # interleaved | sparse | continual
    remap_shift: bool = False

    # Standard Model
    obs_dim: int = 32
    spatial_dim: int = 22
    hidden_dim: int = 128
    num_actions: int = 4
    mem_decay: float = 0.60

    # Optimizer (Poincare-SOAP or AdamW)
    opt: str = "soap"
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    beta_cov: float = 0.95
    weight_decay: float = 1e-4
    use_grms: bool = False
    use_soap: bool = True
    kron_freq: int = 20
    q_init_step: int = 10
    max_kron_dim: int = 2048
    gamma: float = 1e-4
    delta: float = 0.1
    lambda_ngd: float = 1.0

    # Trunk DUST + Motor RL
    pop_pairs: int = 4
    sigma: float = 0.05
    max_downstream_layers: int = 1
    motor_lr_scale: float = 4.0
    act_noise_mult: float = 5.0
    r2_shrink_n0: float = 16.0
    r2_hist_decay: float = 0.15
    r2_max_blend: float = 0.50
    ewc_lambda: float = 0.05

    # Zipf KVars Bank
    zipf_k_init: int = 64
    zipf_k_max: int = 128
    zipf_buf_size: int = 2048
    zipf_reproj: int = 50

    # Run schedule
    total_steps: int = 4000
    eval_interval: int = 500
    eval_episodes: int = 256
    mode: str = "reg_dust"


BASE_CFG = Config()

EXPERIMENTS: dict[str, Config] = {
    "oracle_ac": replace(BASE_CFG, mode="oracle_ac"),
    "reg_dust":  replace(BASE_CFG, mode="reg_dust"),
    "r2_only":   replace(BASE_CFG, mode="r2_only"),
    "zipf_only": replace(BASE_CFG, mode="zipf_only"),
    "zipf_r2":   replace(BASE_CFG, mode="zipf_r2"),
}

# (name, wall_density, obs_noise_scale, action_perm)
MAZE_REGIMES = (
    ("MazeStd",   0.20, 1.00, (0, 1, 2, 3)),
    ("MazeDense", 0.28, 1.00, (0, 1, 2, 3)),
    ("MazeNoisy", 0.20, 1.60, (0, 1, 2, 3)),
    ("MazeShift", 0.24, 1.20, (1, 0, 3, 2)),
)


def apply_spectral_filter(x: torch.Tensor, center_offset: float = 1.0, sigma_val: float = 0.5) -> torch.Tensor:
    _, D = x.shape
    freqs = torch.fft.rfftfreq(D, device=x.device)
    weights = torch.exp(-0.5 * ((freqs - 0.25 * center_offset) / max(1e-4, sigma_val)).square())
    xf = torch.fft.rfft(x, dim=-1)
    return torch.fft.irfft(xf * weights.unsqueeze(0), n=D, dim=-1)


# ==========================================
# 2. VECTORIZED MAZE ENVIRONMENT
# ==========================================
class ProxyMazeEnv:
    _pools: dict[tuple[int, float, str], torch.Tensor] = {}

    def __init__(self, batch_size: int, size: int = 10, hunger_rate: float = 0.025,
                 pool_size: int = 1000, device: str = "cuda"):
        self.B = batch_size
        self.size = size
        self.hunger_rate = hunger_rate
        self.pool_size = pool_size
        self.device = torch.device(device)

        self.grid = torch.zeros((batch_size, size, size), device=self.device)
        self.agent_pos = torch.full((batch_size, 2), size // 2, dtype=torch.long, device=self.device)
        self.hunger = torch.zeros(batch_size, device=self.device)
        self.steps = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        self.obs_noise_scale = torch.ones(batch_size, device=self.device)
        self.wall_pool_ids = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        self.action_perms = torch.arange(4, device=self.device).unsqueeze(0).expand(batch_size, 4).clone()

        self.wall_densities = sorted({r[1] for r in MAZE_REGIMES})
        for wd in self.wall_densities:
            key = (size, wd, str(self.device))
            if key not in ProxyMazeEnv._pools:
                ProxyMazeEnv._pools[key] = torch.stack(
                    [self._gen_maze_cpu(wd) for _ in range(pool_size)]
                ).to(self.device)

    def _gen_maze_cpu(self, wall_density: float) -> torch.Tensor:
        start = (self.size // 2, self.size // 2)
        while True:
            goal = (random.randint(0, self.size - 1), random.randint(0, self.size - 1))
            if goal == start or (abs(goal[0] - start[0]) + abs(goal[1] - start[1])) < 3:
                continue
            g = torch.zeros((self.size, self.size))
            for r in range(self.size):
                for c in range(self.size):
                    if (r, c) != start and (r, c) != goal and random.random() < wall_density:
                        g[r, c] = 1.0
            q, vis = [start], {start}
            ok = False
            while q:
                r, c = q.pop(0)
                if (r, c) == goal:
                    ok = True
                    break
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.size and 0 <= nc < self.size and g[nr, nc] != 1.0 and (nr, nc) not in vis:
                        vis.add((nr, nc))
                        q.append((nr, nc))
            if ok:
                g[goal[0], goal[1]] = 2.0
                return g

    @torch.no_grad()
    def set_regimes(self, mode_ids: torch.Tensor, mask: torch.Tensor | None = None, remap_shift: bool = False):
        w_ids = torch.tensor([self.wall_densities.index(r[1]) for r in MAZE_REGIMES], dtype=torch.long, device=self.device)[mode_ids]
        n_sc = torch.tensor([r[2] for r in MAZE_REGIMES], dtype=torch.float32, device=self.device)[mode_ids]
        perms = torch.tensor([r[3] if remap_shift else (0, 1, 2, 3) for r in MAZE_REGIMES], dtype=torch.long, device=self.device)[mode_ids]
        if mask is None:
            self.wall_pool_ids.copy_(w_ids)
            self.obs_noise_scale.copy_(n_sc)
            self.action_perms.copy_(perms)
        else:
            self.wall_pool_ids = torch.where(mask, w_ids, self.wall_pool_ids)
            self.obs_noise_scale = torch.where(mask, n_sc, self.obs_noise_scale)
            self.action_perms = torch.where(mask.unsqueeze(1), perms, self.action_perms)

    @torch.no_grad()
    def reset(self, mask: torch.Tensor | None = None):
        idx = torch.arange(self.B, device=self.device) if mask is None else torch.nonzero(mask, as_tuple=True)[0]
        if idx.numel() == 0:
            return
        self.agent_pos[idx] = self.size // 2
        self.hunger[idx] = 0.0
        self.steps[idx] = 0
        for w_i, wd in enumerate(self.wall_densities):
            sub = idx[self.wall_pool_ids[idx] == w_i]
            if sub.numel() > 0:
                pool = ProxyMazeEnv._pools[(self.size, wd, str(self.device))]
                pick = torch.randint(0, self.pool_size, (sub.numel(),), device=self.device)
                self.grid[sub] = pool[pick]

    @torch.no_grad()
    def get_obs(self, stress: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
        B, S = self.B, self.size
        b_idx = torch.arange(B, device=self.device)
        x, y = self.agent_pos[:, 0], self.agent_pos[:, 1]

        dirs = torch.tensor([
            [-1, 0], [1, 0], [0, -1], [0, 1],
            [-1, -1], [-1, 1], [1, -1], [1, 1],
        ], dtype=torch.long, device=self.device)
        steps = torch.arange(1, S + 1, device=self.device)
        cx = x.view(B, 1, 1) + dirs[:, 0].view(1, 8, 1) * steps.view(1, 1, -1)
        cy = y.view(B, 1, 1) + dirs[:, 1].view(1, 8, 1) * steps.view(1, 1, -1)
        oob = (cx < 0) | (cx >= S) | (cy < 0) | (cy >= S)
        gvals = self.grid[b_idx.view(B, 1, 1), cx.clamp(0, S - 1), cy.clamp(0, S - 1)]

        is_w = (gvals == 1.0) | oob
        is_g = (gvals == 2.0) & ~oob
        any_h = is_w | is_g
        has_h = any_h.any(dim=-1)
        h_idx = torch.argmax(any_h.float(), dim=-1)
        h_dist = torch.where(has_h, h_idx.float() + 1.0, float(S)) / float(S)
        g_hit = torch.gather(is_g, dim=-1, index=h_idx.unsqueeze(-1)).squeeze(-1)
        w_hit = torch.gather(is_w, dim=-1, index=h_idx.unsqueeze(-1)).squeeze(-1)
        h_type = torch.where(has_h, torch.where(g_hit, 2.0, torch.where(w_hit, 1.0, 0.0)), 0.0) / 3.0

        up_w = torch.where(x == 0, 1.0, self.grid[b_idx, (x - 1).clamp(0, S - 1), y])
        dn_w = torch.where(x == S - 1, 1.0, self.grid[b_idx, (x + 1).clamp(0, S - 1), y])
        lf_w = torch.where(y == 0, 1.0, self.grid[b_idx, x, (y - 1).clamp(0, S - 1)])
        rt_w = torch.where(y == S - 1, 1.0, self.grid[b_idx, x, (y + 1).clamp(0, S - 1)])

        spatial = torch.cat([
            (x.float() / (S - 1)).unsqueeze(1),
            (y.float() / (S - 1)).unsqueeze(1),
            (up_w == 1.0).float().unsqueeze(1),
            (dn_w == 1.0).float().unsqueeze(1),
            (lf_w == 1.0).float().unsqueeze(1),
            (rt_w == 1.0).float().unsqueeze(1),
            h_dist,
            h_type,
        ], dim=1)  # (B, 22)

        h = self.hunger.unsqueeze(1)
        ns = self.obs_noise_scale.unsqueeze(1)
        clarity = (1.0 - 0.4 * h).clamp(min=0.2)
        sp_noise = apply_spectral_filter(torch.randn_like(spatial), 1.0, 0.5) * ((0.6 * h.square() + stress) * ns)
        spatial_noisy = spatial * clarity + sp_noise

        somatic = apply_spectral_filter(torch.randn((B, 10), device=self.device), 1.0, 0.5) * ((h ** 1.5) * ns + stress)
        return torch.cat([spatial_noisy, somatic], dim=1), self.hunger

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b_idx = torch.arange(self.B, device=self.device)
        mapped = self.action_perms[b_idx, actions]
        dx = torch.tensor([-1, 1, 0, 0], device=self.device)
        dy = torch.tensor([0, 0, -1, 1], device=self.device)

        nx = (self.agent_pos[:, 0] + dx[mapped]).clamp(0, self.size - 1)
        ny = (self.agent_pos[:, 1] + dy[mapped]).clamp(0, self.size - 1)
        bumped = (self.grid[b_idx, nx, ny] == 1.0) | ((nx == self.agent_pos[:, 0]) & (ny == self.agent_pos[:, 1]))
        fx = torch.where(self.grid[b_idx, nx, ny] == 1.0, self.agent_pos[:, 0], nx)
        fy = torch.where(self.grid[b_idx, nx, ny] == 1.0, self.agent_pos[:, 1], ny)

        is_goal = (self.grid[b_idx, fx, fy] == 2.0)
        self.agent_pos = torch.stack([fx, fy], dim=1)
        self.hunger = torch.where(is_goal, torch.zeros_like(self.hunger), (self.hunger + self.hunger_rate).clamp(0.0, 1.0))
        self.steps += 1
        return is_goal, bumped


# ==========================================
# 3. STANDARD PYTORCH AGENT MODEL (NO EXOTIC BUS)
# ==========================================
class StandardMazeNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        H = cfg.hidden_dim
        self.cfg = cfg
        self.fc_in = nn.Linear(cfg.obs_dim, H)
        self.ln_1 = nn.LayerNorm(H)
        self.fc_h1 = nn.Linear(H, H)
        self.ln_2 = nn.LayerNorm(H)
        self.fc_h2 = nn.Linear(H, H)
        # Action-conditioned world predictor so exploratory moves don't cause false MSE spikes
        self.pred_head = nn.Linear(H + cfg.num_actions, cfg.spatial_dim)
        self.motor_head = nn.Linear(H, cfg.num_actions)
        self.value_head = nn.Linear(H, 1) if cfg.mode == "oracle_ac" else None

        self.trunk_layers: list[nn.Linear] = [self.fc_in, self.fc_h1, self.fc_h2, self.pred_head]
        self.trunk_kinds: list[str] = ["fc_in", "fc_h1", "fc_h2", "pred_head"]

    def forward_policy(self, obs: torch.Tensor, mem: torch.Tensor):
        z_in = self.fc_in(obs)
        h_in = F.gelu(z_in)
        mem_next = self.cfg.mem_decay * mem + (1.0 - self.cfg.mem_decay) * h_in
        ln1_x = self.ln_1(mem_next)
        z1 = self.fc_h1(ln1_x)
        h1 = mem_next + F.gelu(z1)
        ln2_x = self.ln_2(h1)
        z2 = self.fc_h2(ln2_x)
        h2 = h1 + F.gelu(z2)
        h2_norm = F.normalize(h2, p=2, dim=-1) * 2.5
        logits = self.motor_head(h2_norm)
        val = self.value_head(h2_norm).squeeze(-1) if self.value_head is not None else None
        cache = {
            "obs": obs, "z_in": z_in, "mem": mem, "mem_next": mem_next,
            "ln1_x": ln1_x, "z1": z1, "h1": h1, "ln2_x": ln2_x, "z2": z2, "h2": h2,
        }
        return logits, val, mem_next, cache

    def predict_next(self, h2: torch.Tensor, act_oh: torch.Tensor) -> torch.Tensor:
        if h2.ndim == 4:
            act_exp = act_oh.view(1, 1, h2.shape[2], -1).expand(h2.shape[0], h2.shape[1], -1, -1)
        else:
            act_exp = act_oh
        return self.pred_head(torch.cat([h2, act_exp], dim=-1))

    @torch.no_grad()
    def perturb_trunk_layer(self, cache: dict, kind: str, act_oh: torch.Tensor,
                            tgt_next: torch.Tensor, P: int, sigma: float):
        B = tgt_next.shape[0]
        if kind == "pred_head":
            x_in = torch.cat([cache["h2"], act_oh], dim=-1)
            z_pred = self.pred_head(x_in)
            D = z_pred.shape[-1]
            xi = _orth_probes(P, B, D, x_in.device, x_in.dtype)
            zp = torch.stack((z_pred.unsqueeze(0) + sigma * xi, z_pred.unsqueeze(0) - sigma * xi), dim=0)
            loss_pm = 0.5 * (zp - tgt_next.view(1, 1, B, D)).square().mean(dim=-1)
            return loss_pm[0], loss_pm[1], xi, x_in

        if kind == "fc_h2":
            z, x_in = cache["z2"], cache["ln2_x"]
            D = z.shape[-1]
            xi = _orth_probes(P, B, D, z.device, z.dtype)
            zp = torch.stack((z.unsqueeze(0) + sigma * xi, z.unsqueeze(0) - sigma * xi), dim=0)
            h2_p = cache["h1"].view(1, 1, B, D) + F.gelu(zp)
            pred_p = self.predict_next(h2_p, act_oh)
            loss_pm = 0.5 * (pred_p - tgt_next.view(1, 1, B, -1)).square().mean(dim=-1)
            return loss_pm[0], loss_pm[1], xi, x_in

        if kind == "fc_h1":
            z, x_in = cache["z1"], cache["ln1_x"]
            D = z.shape[-1]
            xi = _orth_probes(P, B, D, z.device, z.dtype)
            zp = torch.stack((z.unsqueeze(0) + sigma * xi, z.unsqueeze(0) - sigma * xi), dim=0)
            h1_p = cache["mem_next"].view(1, 1, B, D) + F.gelu(zp)
            if self.cfg.max_downstream_layers != 0:
                h2_p = h1_p + F.gelu(self.fc_h2(self.ln_2(h1_p)))
            else:
                h2_p = h1_p
            pred_p = self.predict_next(h2_p, act_oh)
            loss_pm = 0.5 * (pred_p - tgt_next.view(1, 1, B, -1)).square().mean(dim=-1)
            return loss_pm[0], loss_pm[1], xi, x_in

        if kind == "fc_in":
            z, x_in = cache["z_in"], cache["obs"]
            D = z.shape[-1]
            xi = _orth_probes(P, B, D, z.device, z.dtype)
            zp = torch.stack((z.unsqueeze(0) + sigma * xi, z.unsqueeze(0) - sigma * xi), dim=0)
            mem_p = self.cfg.mem_decay * cache["mem"].view(1, 1, B, D) + (1.0 - self.cfg.mem_decay) * F.gelu(zp)
            if self.cfg.max_downstream_layers >= 1 or self.cfg.max_downstream_layers < 0:
                h1_p = mem_p + F.gelu(self.fc_h1(self.ln_1(mem_p)))
                if self.cfg.max_downstream_layers >= 2 or self.cfg.max_downstream_layers < 0:
                    h2_p = h1_p + F.gelu(self.fc_h2(self.ln_2(h1_p)))
                else:
                    h2_p = h1_p
            else:
                h2_p = mem_p
            pred_p = self.predict_next(h2_p, act_oh)
            loss_pm = 0.5 * (pred_p - tgt_next.view(1, 1, B, -1)).square().mean(dim=-1)
            return loss_pm[0], loss_pm[1], xi, x_in

        raise ValueError(kind)


def _orth_probes(P: int, B: int, D: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xi = torch.randn((P, B, D), device=device, dtype=torch.float32)
    qs = []
    for p in range(P):
        v = xi[p]
        for q in qs:
            v = v - (v * q).sum(dim=-1, keepdim=True) * q
        v = v * torch.rsqrt((v * v).sum(dim=-1, keepdim=True).clamp(min=1e-12))
        qs.append(v)
    return (torch.stack(qs, dim=0) * math.sqrt(float(D))).to(dtype)


# ==========================================
# 4. ZIPF MOTIF BANK + SPECTRAL R^2 + MOTOR RL
# ==========================================
class ZipfMotifBank:
    """Clusters spatial channels obs[:, :22] via Triton kvars_* (CPU fallback included)."""
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dim = cfg.spatial_dim
        self.device = torch.device(cfg.device)
        self.k_init = cfg.zipf_k_init
        self.min_k = max(12, self.k_init // 2)
        self.k_max = cfg.zipf_k_max
        self.buf_size = cfg.zipf_buf_size

        self.buf = torch.empty((self.buf_size, self.dim), device=self.device, dtype=torch.float32)
        self.ptr = self.filled = self.step_count = 0
        self.obs_mean = torch.zeros((1, self.dim), device=self.device)
        self.obs_var = torch.ones((1, self.dim), device=self.device)
        self.obs_n = 0

        self.M: torch.Tensor | None = None
        self.V_diag: torch.Tensor | None = None
        self.cluster_w: torch.Tensor | None = None

    @torch.no_grad()
    def _norm(self, obs: torch.Tensor, update: bool) -> torch.Tensor:
        x = obs[:, :self.dim].float()
        if update:
            self.obs_n += 1
            a = max(0.02, 1.0 / self.obs_n)
            bm = x.mean(dim=0, keepdim=True)
            bv = (x - bm).square().mean(dim=0, keepdim=True)
            self.obs_mean.lerp_(bm, a)
            self.obs_var.lerp_(bv, a)
        return (x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-4)

    @torch.no_grad()
    def _push(self, r: torch.Tensor):
        n = r.shape[0]
        if n >= self.buf_size:
            self.buf.copy_(r[-self.buf_size:])
            self.ptr, self.filled = 0, self.buf_size
            return
        end = self.ptr + n
        if end <= self.buf_size:
            self.buf[self.ptr:end].copy_(r)
        else:
            f = self.buf_size - self.ptr
            self.buf[self.ptr:].copy_(r[:f])
            self.buf[:n - f].copy_(r[f:])
        self.ptr = end % self.buf_size
        self.filled = min(self.buf_size, self.filled + n)

    @torch.no_grad()
    def predict(self, obs: torch.Tensor, update_bank: bool = True):
        r = self._norm(obs, update=update_bank)
        parent_idx, old_to_new = None, None
        if update_bank:
            self.step_count += 1
            self._push(r)
            fit_thresh = min(self.buf_size, max(512, obs.shape[0]))
            if self.filled >= fit_thresh and (self.M is None or self.step_count % self.cfg.zipf_reproj == 0):
                xb = self.buf[:self.filled]
                if self.device.type == "cuda":
                    if self.M is None:
                        self.M, self.V_diag, self.cluster_w, _, _ = kvars_fit(
                            xb, k_init=self.k_init, em_iters=10, auto_merge=True,
                            collide_drop_thresh=0.11, sub_n=None, robust_cap_q=0.95,
                            min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                        )
                    else:
                        Mp, Vp, wp = self.M, self.V_diag, self.cluster_w
                        Mn, Vn, wn, _, _ = kvars_reproject_step(
                            xb, M_prev=Mp, V_prev=Vp, w_prev=wp, em_iters=3,
                            auto_merge=(Mp.shape[0] > self.min_k), allow_split=True, k_max=self.k_max,
                            collide_drop_thresh=0.11, sub_n=None, robust_cap_q=0.95,
                            min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                            rank1_prev=None, prior_weight=16.0, ood_z=3.0, min_ood_pts=12,
                        )
                        if Mn.shape[0] >= min(self.min_k, Mp.shape[0]):
                            parent_idx = kvars_predict(Mn, Mp, Vp, wp)
                            old_to_new = kvars_predict(Mp, Mn, Vn, wn)
                            self.M, self.V_diag, self.cluster_w = Mn, Vn, wn
                else:
                    if self.M is None:
                        perm = torch.randperm(xb.shape[0], device=self.device)[:self.k_init]
                        self.M = xb[perm].clone()
                        self.V_diag = torch.ones_like(self.M)
                        self.cluster_w = torch.full((self.k_init,), 1.0 / self.k_init, device=self.device)

        if self.M is None:
            B = obs.shape[0]
            return (
                torch.zeros(B, dtype=torch.long, device=self.device),
                torch.zeros(B, device=self.device),
                torch.ones(B, device=self.device),
                None, None,
            )

        if self.device.type == "cuda":
            k_idx = kvars_predict(r, self.M, self.V_diag, self.cluster_w)
        else:
            k_idx = torch.argmin(((r.unsqueeze(1) - self.M.unsqueeze(0)).square() / (self.V_diag.unsqueeze(0) + 0.05)).sum(-1), dim=-1)
        d_sq = ((r - self.M[k_idx]).square() / (self.V_diag[k_idx] + 0.05)).mean(dim=-1)
        k_live = float(self.M.shape[0])
        rarity = torch.clamp(1.0 / torch.sqrt(self.cluster_w[k_idx] * k_live + 0.25), 0.5, 2.0)
        return k_idx, d_sq, rarity, parent_idx, old_to_new


class WeightHistoryBank:
    """Spectral (Q_L, Q_R) R^2 denoising + floored Wiener shrinkage + Poincare EWC anchor."""
    def __init__(self, in_dim: int, out_dim: int, cfg: Config):
        self.in_dim, self.out_dim = in_dim, out_dim
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.use_spectral = (cfg.mode in ("r2_only", "zipf_r2")) and (max(in_dim, out_dim) <= cfg.max_kron_dim)
        self.use_continual = (cfg.stream == "continual")

        self.G_hist = torch.zeros((out_dim, in_dim), device=self.dev)
        if self.use_spectral:
            self.L_ema = torch.zeros((out_dim, out_dim), device=self.dev)
            self.R_ema = torch.zeros((in_dim, in_dim), device=self.dev)
            self.Q_L = self.Q_R = None
            self.dot_m = torch.zeros((out_dim, in_dim), device=self.dev)
            self.e2_raw = torch.zeros((out_dim, in_dim), device=self.dev)
            self.e2_hist = torch.zeros((out_dim, in_dim), device=self.dev)

        self.W_anchor = torch.zeros((out_dim, in_dim), device=self.dev) if self.use_continual else None
        self.F_anchor = torch.zeros((out_dim, in_dim), device=self.dev) if self.use_continual else None
        self.scale_ref = torch.tensor(0.02, device=self.dev)
        self.shift_detected = torch.tensor(False, device=self.dev, dtype=torch.bool)
        self._false_t = torch.tensor(False, device=self.dev, dtype=torch.bool)
        self.cos_ema = torch.tensor(0.0, device=self.dev)
        self.dot_lin = torch.tensor(0.0, device=self.dev)
        self.n2_lin = torch.tensor(0.0, device=self.dev)
        self.steps = 0

    @torch.no_grad()
    def get_linear_mu(self, x_in: torch.Tensor) -> torch.Tensor | None:
        if self.steps < 2:
            return None
        shrink = self.steps / (self.steps + self.cfg.r2_shrink_n0)
        beta = torch.clamp(self.dot_lin / (self.n2_lin + 1e-8), 0.0, 1.0) * shrink
        return beta * (x_in.float() @ self.G_hist.T)

    @torch.no_grad()
    def update_linear_stats(self, dW_raw: torch.Tensor, x_in: torch.Tensor):
        if self.steps < 1:
            return
        pred_e = x_in.float() @ self.G_hist.T
        dot_l = (dW_raw.float() * self.G_hist).sum() * float(x_in.shape[0])
        n2_l = pred_e.square().sum()
        a = max(0.05, 1.0 / (self.steps + 1))
        self.dot_lin.lerp_(dot_l, a)
        self.n2_lin.lerp_(n2_l, a)

    @torch.no_grad()
    def denoise(self, dW_raw: torch.Tensor, W_curr: torch.Tensor, use_blend: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.steps += 1
        dW_f = dW_raw.float()
        if self.steps == 1:
            self.G_hist.copy_(dW_f)
            if self.use_continual:
                self.W_anchor.copy_(W_curr.float())
                self.F_anchor.copy_(dW_f.square())
                self.scale_ref.copy_(torch.sqrt(W_curr.float().square().mean() + 1e-8).clamp(min=1e-4))
            return dW_raw, None

        if self.use_spectral:
            self.L_ema.lerp_((1.0 / self.in_dim) * (dW_f @ dW_f.T), 1.0 - self.cfg.beta_cov)
            self.R_ema.lerp_((1.0 / self.out_dim) * (dW_f.T @ dW_f), 1.0 - self.cfg.beta_cov)
            bc = 1.0 - (self.cfg.beta_cov ** self.steps)
            if self.Q_L is None and self.steps >= self.cfg.q_init_step:
                self.Q_L = _init_eigenbasis(self.L_ema / bc)
                self.Q_R = _init_eigenbasis(self.R_ema / bc)
            elif self.Q_L is not None and self.steps % self.cfg.kron_freq == 0:
                self.Q_L, idx_L = _qr_step_basis(self.L_ema / bc, self.Q_L)
                self.Q_R, idx_R = _qr_step_basis(self.R_ema / bc, self.Q_R)
                self.dot_m.copy_(self.dot_m[idx_L, :][:, idx_R])
                self.e2_raw.copy_(self.e2_raw[idx_L, :][:, idx_R])
                self.e2_hist.copy_(self.e2_hist[idx_L, :][:, idx_R])

        cos_step = (dW_f * self.G_hist).sum() / (torch.linalg.norm(dW_f) * torch.linalg.norm(self.G_hist) + 1e-8)
        self.cos_ema = 0.90 * self.cos_ema + 0.10 * cos_step
        regime_shift = (self.cos_ema < -0.02) if self.steps > 100 else self._false_t
        if self.steps > 100:
            self.shift_detected = self.shift_detected | regime_shift

        dW_out = dW_f
        if use_blend and self.use_spectral and self.Q_L is not None:
            dW_rot = self.Q_L.T @ dW_f @ self.Q_R
            G_rot = self.Q_L.T @ self.G_hist @ self.Q_R
            self.dot_m.lerp_(dW_rot * G_rot, 0.20)
            self.e2_raw.lerp_(dW_rot.square(), 0.20)
            self.e2_hist.lerp_(G_rot.square(), 0.20)

            shrink = self.steps / (self.steps + self.cfg.r2_shrink_n0)
            cos_m = torch.clamp(self.dot_m / torch.sqrt(self.e2_raw * self.e2_hist + 1e-12), 0.0, 1.0)
            r2_m = cos_m * shrink
            lam_m = torch.where(regime_shift, 0.0, torch.clamp(self.cfg.r2_max_blend * (r2_m / (r2_m + 0.05)), max=self.cfg.r2_max_blend))
            w_wiener = torch.where(regime_shift, 1.0, torch.clamp(self.dot_m / (self.e2_raw + 1e-12), 0.25, 1.0))
            dW_rot_out = (1.0 - lam_m) * (w_wiener * dW_rot) + lam_m * G_rot
            dW_out = self.Q_L @ dW_rot_out @ self.Q_R.T

        self.G_hist.lerp_(dW_f, torch.where(regime_shift, 0.40, self.cfg.r2_hist_decay))

        anchor_grad = None
        if self.use_continual and self.cfg.ewc_lambda > 0.0:
            W_f = W_curr.float()
            self.F_anchor.lerp_(dW_out.square(), torch.where(self.shift_detected, 0.0, 0.02))
            self.W_anchor.lerp_(W_f, torch.where(self.shift_detected, 0.0, 0.03))
            F_norm = torch.clamp(self.F_anchor / (self.F_anchor.mean() + 1e-8), max=3.0)
            p_disp = W_f - self.W_anchor
            w_next = lean_entropic_ngd_step(
                p_disp, torch.zeros_like(p_disp), lr=1.0,
                gamma=self.cfg.ewc_lambda, delta=self.cfg.delta,
                lambda_ngd=self.cfg.lambda_ngd, scale_ref=self.scale_ref,
            )
            pull = F_norm * (p_disp - w_next) * torch.sqrt(dW_out.square().mean() + 1e-8)
            anchor_grad = torch.where(self.shift_detected, pull, 0.0).to(dW_raw.dtype)

        return dW_out.to(dW_raw.dtype), anchor_grad


class MazeCreditSystem:
    def __init__(self, model: StandardMazeNet, cfg: Config):
        self.cfg = cfg
        self.mode = cfg.mode
        self.dev = torch.device(cfg.device)
        B, H, A = cfg.batch_size, cfg.hidden_dim, cfg.num_actions
        K = cfg.zipf_k_max if cfg.mode in ("zipf_only", "zipf_r2") else 1

        self.m_fast = torch.zeros((B, H, A), device=self.dev)
        self.m_slow = torch.zeros((B, H, A), device=self.dev)
        self.last_v_eff = torch.zeros((B, A), device=self.dev)
        self.prev_k = torch.full((B,), -1, dtype=torch.long, device=self.dev)
        self.visit_decay = torch.zeros((B, K), device=self.dev)
        self.maze_step = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.tgt_mean = torch.zeros((B, cfg.spatial_dim), device=self.dev)
        self.tgt_var = torch.zeros(B, device=self.dev)
        self.pest = torch.zeros(B, device=self.dev)
        self.last_revisit = torch.zeros(B, device=self.dev)
        self.last_peak_r2 = torch.zeros(B, device=self.dev)

        self.v_k = torch.zeros(K, device=self.dev)
        self.v_k_init = torch.zeros(K, dtype=torch.bool, device=self.dev)
        self.v_mean_k = torch.zeros((K, A), device=self.dev)
        self.v_var_k = torch.zeros((K, A), device=self.dev)
        self.cov_vy_k = torch.zeros((K, A), device=self.dev)
        self.y_mean_k = torch.zeros(K, device=self.dev)
        self.y_var_k = torch.zeros(K, device=self.dev)
        self.n_k = torch.zeros(K, device=self.dev)

        use_hist = cfg.mode in ("r2_only", "zipf_r2")
        use_zipf = cfg.mode in ("zipf_only", "zipf_r2")
        self.hist_banks = [
            WeightHistoryBank(lin.in_features, lin.out_features, cfg) if use_hist else None
            for lin in model.trunk_layers
        ]
        self.e_mean_k = [
            torch.zeros((K, lin.out_features), device=self.dev) if use_zipf else None
            for lin in model.trunk_layers
        ]
        self.dot_zk = [
            torch.zeros(K, device=self.dev) if (use_zipf and cfg.mode == "zipf_r2") else None
            for _ in model.trunk_layers
        ]
        self.n2_zk = [
            torch.zeros(K, device=self.dev) if (use_zipf and cfg.mode == "zipf_r2") else None
            for _ in model.trunk_layers
        ]
        self.n_zk = [
            torch.zeros(K, device=self.dev) if use_zipf else None
            for _ in model.trunk_layers
        ]

    @torch.no_grad()
    def remap_clusters(self, parent_idx: torch.Tensor | None, old_to_new: torch.Tensor | None):
        if parent_idx is None:
            return
        kn = parent_idx.shape[0]
        for buf in (self.v_k, self.v_k_init, self.y_mean_k, self.y_var_k, self.n_k):
            buf[:kn] = buf[parent_idx].clone()
        for buf2 in (self.v_mean_k, self.v_var_k, self.cov_vy_k):
            buf2[:kn] = buf2[parent_idx].clone()
        self.visit_decay[:, :kn] = self.visit_decay[:, parent_idx].clone()
        for i in range(len(self.e_mean_k)):
            if self.e_mean_k[i] is not None:
                self.e_mean_k[i][:kn] = self.e_mean_k[i][parent_idx].clone()
                self.n_zk[i][:kn] = self.n_zk[i][parent_idx].clone()
            if self.dot_zk[i] is not None:
                self.dot_zk[i][:kn] = self.dot_zk[i][parent_idx].clone()
                self.n2_zk[i][:kn] = self.n2_zk[i][parent_idx].clone()
        has_prev = self.prev_k >= 0
        if old_to_new is not None and has_prev.any():
            self.prev_k[has_prev] = old_to_new[self.prev_k[has_prev].clamp(max=old_to_new.shape[0] - 1)]

    @torch.no_grad()
    def reset_maze(self, mask: torch.Tensor):
        self.m_fast[mask] = 0.0
        self.m_slow[mask] = 0.0
        self.last_v_eff[mask] = 0.0
        self.prev_k[mask] = -1
        self.visit_decay[mask] = 0.0
        self.maze_step[mask] = 0
        self.tgt_mean[mask] = 0.0
        self.tgt_var[mask] = 0.0
        self.pest[mask] = 0.0
        self.last_revisit[mask] = 0.0

    @torch.no_grad()
    def step_motor_surprise(self, raw_mse: torch.Tensor, tgt_cur: torch.Tensor, h2: torch.Tensor,
                            th: torch.Tensor, k_cur: torch.Tensor, k_next: torch.Tensor,
                            d_sq: torch.Tensor, bumped: torch.Tensor,
                            goal: torch.Tensor, starved: torch.Tensor) -> torch.Tensor:
        B = raw_mse.shape[0]
        b_ar = torch.arange(B, device=self.dev)
        ms = self.maze_step
        is_s0, is_s1, can_upd = (ms == 0), (ms == 1), (ms >= 1)
        done = goal | starved

        alpha_t = torch.clamp(1.0 / (ms.float() + 1.0), min=0.08)
        diff_sq = (tgt_cur - self.tgt_mean).square().mean(dim=-1)
        self.tgt_mean = torch.where(is_s0.unsqueeze(1), tgt_cur, (1.0 - alpha_t.unsqueeze(1)) * self.tgt_mean + alpha_t.unsqueeze(1) * tgt_cur)
        self.tgt_var = torch.where(is_s0, torch.zeros_like(self.tgt_var), (1.0 - alpha_t) * self.tgt_var + alpha_t * diff_sq)

        use_zipf = self.mode in ("zipf_only", "zipf_r2")
        if use_zipf:
            self.visit_decay = (self.visit_decay * 0.80).scatter_add(
                1, k_cur.unsqueeze(1), torch.full((B, 1), 0.20, device=self.dev)
            ).clamp(max=1.0)
            revisit_pen = torch.clamp((self.visit_decay[b_ar, k_cur] - 0.35) / 0.65, 0.0, 1.0)
            self.last_revisit.copy_(revisit_pen)
            novelty_bonus = 0.08 * torch.log1p(d_sq.clamp(max=10.0))
        else:
            revisit_pen = torch.zeros(B, device=self.dev)
            novelty_bonus = 0.0

        cur_fvu = torch.clamp(raw_mse / (self.tgt_var + 1e-3), max=5.0)
        cur_eff_fvu = torch.clamp(cur_fvu * (1.0 + 2.0 * th) * (1.0 + 0.8 * revisit_pen) - novelty_bonus, min=0.0)
        step_cost = 0.20 * cur_eff_fvu + 0.40 * bumped.float() + 1.00 * starved.float() - 2.00 * goal.float()

        if use_zipf:
            if (~self.v_k_init[k_cur]).any():
                u_k, inv = torch.unique(k_cur[~self.v_k_init[k_cur]], return_inverse=True)
                v_sum = torch.zeros_like(u_k, dtype=torch.float32).scatter_add_(0, inv, step_cost[~self.v_k_init[k_cur]])
                v_cnt = torch.zeros_like(u_k, dtype=torch.float32).scatter_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
                self.v_k[u_k] = v_sum / v_cnt
                self.v_k_init[u_k] = True

            v_cur = self.v_k[k_cur]
            v_nxt = self.v_k[k_next]
            td_tgt = step_cost + 0.90 * v_nxt * (~done).float()
            td_err = torch.where(can_upd, td_tgt - v_cur, 0.0)

            if can_upd.any():
                uk, inv = torch.unique(k_cur[can_upd], return_inverse=True)
                td_m = torch.zeros_like(uk, dtype=torch.float32).scatter_add_(0, inv, td_err[can_upd])
                cnt = torch.zeros_like(uk, dtype=torch.float32).scatter_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
                self.v_k[uk] += 0.15 * (td_m / cnt)

            surprise = 0.35 * (step_cost - self.pest) + 0.65 * td_err
        else:
            surprise = step_cost - self.pest

        y = torch.where(can_upd, torch.clamp(0.50 * surprise, -2.0, 2.0), 0.0)
        self.pest = torch.where(is_s0, step_cost, 0.90 * self.pest + 0.10 * step_cost)
        self.maze_step += 1

        # Correlate executed action v_eff_t in k_cur with its own transition outcome y_t
        if self.mode in ("r2_only", "zipf_r2") and can_upd.any():
            pk_act = k_cur[can_upd] if use_zipf else torch.zeros(int(can_upd.sum().item()), dtype=torch.long, device=self.dev)
            y_act = y[can_upd]
            v_act = self.last_v_eff[can_upd]
            K_live = self.n_k.shape[0]
            cnt_k = torch.bincount(pk_act, minlength=K_live).float()
            has_k = cnt_k > 0
            sum_y = torch.zeros(K_live, device=self.dev).scatter_add_(0, pk_act, y_act)
            sum_v = torch.zeros((K_live, self.cfg.num_actions), device=self.dev).index_add_(0, pk_act, v_act)
            ym_b = torch.zeros_like(sum_y)
            vm_b = torch.zeros_like(sum_v)
            ym_b[has_k] = sum_y[has_k] / cnt_k[has_k]
            vm_b[has_k] = sum_v[has_k] / cnt_k[has_k].unsqueeze(1)

            new_n = self.n_k + cnt_k
            ak = torch.where(has_k, torch.clamp(cnt_k / (new_n + 1e-6), min=0.03, max=1.0), 0.0)
            dy_act = y_act - self.y_mean_k[pk_act]
            dv_act = v_act - self.v_mean_k[pk_act]
            sum_dy2 = torch.zeros(K_live, device=self.dev).scatter_add_(0, pk_act, dy_act.square())
            sum_dv2 = torch.zeros_like(sum_v).index_add_(0, pk_act, dv_act.square())
            sum_cov = torch.zeros_like(sum_v).index_add_(0, pk_act, dv_act * dy_act.unsqueeze(1))

            self.y_mean_k = torch.where(has_k, (1.0 - ak) * self.y_mean_k + ak * ym_b, self.y_mean_k)
            self.y_var_k = torch.where(has_k, (1.0 - ak) * self.y_var_k + ak * (sum_dy2 / cnt_k.clamp(min=1.0)), self.y_var_k)
            ak2 = ak.unsqueeze(1)
            self.v_mean_k = torch.where(has_k.unsqueeze(1), (1.0 - ak2) * self.v_mean_k + ak2 * vm_b, self.v_mean_k)
            self.v_var_k = torch.where(has_k.unsqueeze(1), (1.0 - ak2) * self.v_var_k + ak2 * (sum_dv2 / cnt_k.clamp(min=1.0).unsqueeze(1)), self.v_var_k)
            self.cov_vy_k = torch.where(has_k.unsqueeze(1), (1.0 - ak2) * self.cov_vy_k + ak2 * (sum_cov / cnt_k.clamp(min=1.0).unsqueeze(1)), self.cov_vy_k)
            self.n_k = new_n

        nm = F.normalize(h2, p=2, dim=-1)
        m_eff = 0.65 * self.m_fast + 0.35 * self.m_slow if use_zipf else self.m_fast
        # Normalize m_eff ONLY, preserving y's signed magnitude so quiet steps don't equal bumps/goals
        m_norm = m_eff / torch.sqrt(m_eff.square().mean(dim=(1, 2), keepdim=True) + 1e-6)
        g_inst = y.view(B, 1, 1) * m_norm

        if self.mode in ("r2_only", "zipf_r2"):
            k_read = k_cur if use_zipf else torch.zeros_like(k_cur)
            r_k = torch.clamp(self.cov_vy_k[k_read] / torch.sqrt(self.v_var_k[k_read] * self.y_var_k[k_read].unsqueeze(1) + 1e-8), -1.0, 1.0)
            nk = self.n_k[k_read]
            r2_k = (r_k * r_k) * (nk / (nk + self.cfg.r2_shrink_n0)).unsqueeze(1)
            r2_peak = r2_k.amax(dim=-1)
            self.last_peak_r2.copy_(torch.where(can_upd, r2_peak, self.last_peak_r2))

            g_corr = nm.unsqueeze(-1) * (torch.sign(r_k) * r2_k).unsqueeze(1)
            g_corr = (g_corr / torch.sqrt(g_corr.square().mean(dim=(1, 2), keepdim=True) + 1e-6)) * r2_peak.view(B, 1, 1)
            mix = (0.65 * torch.clamp(nk / 64.0, 0.0, 1.0) * torch.clamp(r2_peak / 0.10, 0.0, 1.0)).view(B, 1, 1)
            g_blend = (1.0 - mix) * g_inst + mix * g_corr
            gate = torch.clamp(1.0 + 0.5 * torch.sqrt(r2_peak.clamp(min=0.0)), 1.0, 1.5)
        else:
            g_blend = g_inst
            gate = torch.ones(B, device=self.dev)

        weighted = torch.where(can_upd, gate, 0.0).view(B, 1, 1) * g_blend
        return (weighted.mean(dim=0) * self.cfg.motor_lr_scale).T
    @torch.no_grad()
    def terminal_motor_grad(self, done_mask: torch.Tensor, goal_mask: torch.Tensor) -> torch.Tensor:
        if not done_mask.any():
            return torch.zeros((self.cfg.num_actions, self.cfg.hidden_dim), device=self.dev)
        use_zipf = self.mode in ("zipf_only", "zipf_r2")
        m_eff = 0.65 * self.m_fast + 0.35 * self.m_slow if use_zipf else self.m_fast
        m_sub = m_eff[done_mask]
        m_sub = m_sub / torch.sqrt(m_sub.square().mean(dim=(1, 2), keepdim=True) + 1e-6)
        sig = torch.where(goal_mask[done_mask], -1.0, 0.5).view(-1, 1, 1)
        return ((sig * m_sub).sum(dim=0) / float(self.cfg.batch_size) * self.cfg.motor_lr_scale).T

    @torch.no_grad()
    def update_traces(self, h2: torch.Tensor, v_eff: torch.Tensor, k_idx: torch.Tensor, rarity: torch.Tensor):
        nm = F.normalize(h2, p=2, dim=-1)
        d_m = nm.unsqueeze(-1) * v_eff.unsqueeze(1)
        self.m_fast = 0.85 * self.m_fast + d_m
        if self.mode in ("zipf_only", "zipf_r2"):
            is_trans = (self.prev_k >= 0) & (k_idx != self.prev_k)
            gain = torch.where(is_trans, rarity, torch.zeros_like(rarity)).view(-1, 1, 1)
            self.m_slow = 0.97 * self.m_slow + gain * d_m
        self.last_v_eff.copy_(v_eff)
        self.prev_k.copy_(k_idx)

    @torch.no_grad()
    def compute_trunk_grad(self, l_idx: int, lin: nn.Linear, x_in: torch.Tensor, xi: torch.Tensor,
                           lp: torch.Tensor, lm: torch.Tensor, k_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        P, B = lp.shape
        dl = (lp - lm) / (2.0 * self.cfg.sigma)
        h_bank = self.hist_banks[l_idx]
        em_k = self.e_mean_k[l_idx]

        mu_lin = h_bank.get_linear_mu(x_in) if (h_bank is not None and self.mode in ("r2_only", "zipf_r2")) else None
        mu_z = None
        if em_k is not None:
            if self.mode == "zipf_only":
                r2_k = torch.where(self.n_zk[l_idx] > 0, 0.25, 0.0)
            else:
                nk = self.n_zk[l_idx]
                shrink = nk / (nk + self.cfg.r2_shrink_n0)
                cos_k = torch.clamp(self.dot_zk[l_idx] / torch.sqrt(self.n2_zk[l_idx] * em_k.square().sum(-1) + 1e-8), 0.0, 1.0)
                r2_k = cos_k * shrink
            mu_z = r2_k[k_idx].unsqueeze(1) * em_k[k_idx]

        mu_eff = (mu_lin + mu_z) if (mu_lin is not None and mu_z is not None) else (mu_lin if mu_lin is not None else mu_z)
        xi_f = xi.float().transpose(0, 1)
        if mu_eff is not None:
            proj = torch.bmm(xi_f, mu_eff.unsqueeze(-1)).squeeze(-1).t()
            e_hat = mu_eff + torch.bmm((dl - proj).t().unsqueeze(1), xi_f).squeeze(1) / float(P)
        else:
            e_hat = torch.bmm(dl.t().unsqueeze(1), xi_f).squeeze(1) / float(P)

        dW_raw = (e_hat.T @ x_in.float()) / float(B)
        db_raw = e_hat.mean(dim=0)

        if h_bank is not None:
            h_bank.update_linear_stats(dW_raw, x_in)
        if em_k is not None:
            e_tgt = (e_hat - mu_lin) if (mu_lin is not None and self.mode == "zipf_r2") else e_hat
            K_live = em_k.shape[0]
            cnt = torch.bincount(k_idx, minlength=K_live).float()
            has = cnt > 0
            sum_e = torch.zeros_like(em_k).index_add_(0, k_idx, e_tgt.float())
            mean_e = torch.zeros_like(em_k)
            mean_e[has] = sum_e[has] / cnt[has].unsqueeze(1)
            new_n = self.n_zk[l_idx] + cnt
            a = torch.where(has, torch.clamp(cnt / (new_n + 1e-6), min=0.05, max=1.0), 0.0)
            if self.dot_zk[l_idx] is not None:
                has_p = has & (self.n_zk[l_idx] > 0)
                self.dot_zk[l_idx] = torch.where(has_p, (1.0 - a) * self.dot_zk[l_idx] + a * (mean_e * em_k).sum(-1), self.dot_zk[l_idx])
                self.n2_zk[l_idx] = torch.where(has_p, (1.0 - a) * self.n2_zk[l_idx] + a * mean_e.square().sum(-1), self.n2_zk[l_idx])
            em_k.copy_(torch.where(has.unsqueeze(1), (1.0 - a.unsqueeze(1)) * em_k + a.unsqueeze(1) * mean_e, em_k))
            self.n_zk[l_idx].copy_(new_n)

        if h_bank is not None:
            dW_est, anchor = h_bank.denoise(dW_raw, lin.weight, use_blend=True)
            dW_tot = dW_est if anchor is None else (dW_est + anchor)
            return dW_tot.to(lin.weight.dtype), db_raw.to(lin.bias.dtype), dW_est.to(lin.weight.dtype)
        return dW_raw.to(lin.weight.dtype), db_raw.to(lin.bias.dtype), dW_raw.to(lin.weight.dtype)


# ==========================================
# 5. EVALUATION & RUNNER
# ==========================================
def build_opt(params, cfg: Config):
    if cfg.opt == "soap" and cfg.device == "cuda":
        return PoincareSOAPOptimizer(
            params, lr=cfg.lr, beta1=cfg.beta1, beta2=cfg.beta2, beta_cov=cfg.beta_cov,
            kron_freq=cfg.kron_freq, max_kron_dim=cfg.max_kron_dim,
            gamma=cfg.gamma, delta=cfg.delta, lambda_ngd=cfg.lambda_ngd,
            weight_decay=cfg.weight_decay, use_soap=cfg.use_soap, use_grms=cfg.use_grms,
            q_init_step=(1 if cfg.mode == "oracle_ac" else cfg.q_init_step),
        )
    return torch.optim.AdamW(params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)


@torch.no_grad()
def evaluate_reg0(model: StandardMazeNet, cfg: Config) -> tuple[float, float, float]:
    env = ProxyMazeEnv(cfg.eval_episodes, size=cfg.maze_size, hunger_rate=cfg.hunger_rate, device=cfg.device)
    env.set_regimes(torch.zeros(cfg.eval_episodes, dtype=torch.long, device=cfg.device), remap_shift=False)
    env.reset()
    mem = torch.zeros((cfg.eval_episodes, cfg.hidden_dim), device=cfg.device)
    dones = torch.zeros(cfg.eval_episodes, dtype=torch.bool, device=cfg.device)
    fin_steps = torch.full((cfg.eval_episodes,), float(cfg.starve_steps), device=cfg.device)

    for _ in range(cfg.starve_steps):
        if dones.all():
            break
        obs, _ = env.get_obs()
        logits, _, mem_next, _ = model.forward_policy(obs, mem)
        mem = torch.where((~dones).unsqueeze(1), mem_next, mem)
        acts = torch.argmax(logits, dim=-1)
        goal, _ = env.step(acts)
        newly = (~dones) & goal
        dones |= newly
        fin_steps = torch.where(newly, env.steps.float(), fin_steps)

    solve_rate = dones.float().mean().item() * 100.0
    fast_rate = (dones & (fin_steps <= cfg.fast_steps)).float().mean().item() * 100.0
    avg_st = fin_steps.mean().item()
    return solve_rate, fast_rate, avg_st


def compute_trunk_cos_bp(model: StandardMazeNet, obs: torch.Tensor, mem: torch.Tensor,
                         act_oh: torch.Tensor, tgt_next: torch.Tensor, dWs: list[torch.Tensor]) -> float:
    with torch.enable_grad():
        params = [l.weight for l in model.trunk_layers]
        for p in params:
            p.requires_grad_(True)
        _, _, _, cache = model.forward_policy(obs, mem)
        pred_next = model.predict_next(cache["h2"], act_oh)
        loss = 0.5 * (pred_next - tgt_next).square().mean()
        grads = torch.autograd.grad(loss, params, retain_graph=False)
    est = torch.cat([d.reshape(-1) for d in dWs])
    bp = torch.cat([g.reshape(-1) for g in grads])
    return F.cosine_similarity(est, bp, dim=0).item()


def run_benchmark(active: dict[str, Config], base_cfg: Config):
    names = list(active.keys())
    print(
        f"Device: {base_cfg.device} | Stream: {base_cfg.stream} (remap={base_cfg.remap_shift}) | "
        f"B={base_cfg.batch_size} H={base_cfg.hidden_dim} P={base_cfg.pop_pairs} opt={base_cfg.opt} "
        f"starve={base_cfg.starve_steps} fast<={base_cfg.fast_steps}"
    )

    state = {}
    for n, cfg in active.items():
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        model = StandardMazeNet(cfg).to(cfg.device)
        opt = build_opt(list(model.parameters()), cfg)
        env = ProxyMazeEnv(cfg.batch_size, size=cfg.maze_size, hunger_rate=cfg.hunger_rate, device=cfg.device)
        modes = torch.zeros(cfg.batch_size, dtype=torch.long, device=cfg.device)
        if cfg.stream == "interleaved":
            modes = torch.arange(cfg.batch_size, device=cfg.device) % 3
        elif cfg.stream == "sparse":
            modes = torch.where(torch.rand(cfg.batch_size, device=cfg.device) < 0.80, 0, torch.randint(1, 3, (cfg.batch_size,), device=cfg.device))
        env.set_regimes(modes, remap_shift=cfg.remap_shift)
        env.reset()

        state[n] = {
            "cfg": cfg, "model": model, "opt": opt, "env": env, "modes": modes,
            "mem": torch.zeros((cfg.batch_size, cfg.hidden_dim), device=cfg.device),
            "zipf": ZipfMotifBank(cfg) if cfg.mode in ("zipf_only", "zipf_r2") else None,
            "credit": MazeCreditSystem(model, cfg) if cfg.mode != "oracle_ac" else None,
            "ep_cnt": 0, "solve_cnt": 0, "fast_cnt": 0, "step_sum": 0.0,
            "fvu_sum": 0.0, "rev_sum": 0.0, "r2_sum": 0.0, "cos_last": 1.0, "ms": 0.0,
        }

    col_w = {n: max(len(n), 21) for n in names}
    print(f"{'Step':<6} | " + " | ".join(f"{n:<{col_w[n]}}" for n in names) + " | ms/step")
    print(f"{'':<6} | " + " | ".join(f"{'slv%  fst%  avg_st':<{col_w[n]}}" for n in names) + " | mse/r2/rev/cos_bp")

    num_blocks = math.ceil(base_cfg.total_steps / base_cfg.eval_interval)
    for b_idx in range(num_blocks):
        s_step = b_idx * base_cfg.eval_interval
        e_step = min(base_cfg.total_steps, s_step + base_cfg.eval_interval)

        for n in names:
            st = state[n]
            cfg, model, opt, env = st["cfg"], st["model"], st["opt"], st["env"]
            zipf, credit = st["zipf"], st["credit"]
            if cfg.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            for step in range(s_step, e_step):
                if cfg.stream == "continual":
                    reg = min(3, (step * 4) // max(1, cfg.total_steps))
                    if (st["modes"] != reg).any():
                        st["modes"].fill_(reg)
                        env.set_regimes(st["modes"], remap_shift=cfg.remap_shift)

                obs, th = env.get_obs()
                if zipf is not None:
                    k_idx, d_sq, rar, p_idx, o2n = zipf.predict(obs, update_bank=True)
                    credit.remap_clusters(p_idx, o2n)
                else:
                    k_idx = torch.zeros(cfg.batch_size, dtype=torch.long, device=cfg.device)
                    d_sq = torch.zeros(cfg.batch_size, device=cfg.device)
                    rar = torch.ones(cfg.batch_size, device=cfg.device)

                opt.zero_grad(set_to_none=True)

                if cfg.mode == "oracle_ac":
                    with torch.enable_grad():
                        logits, val, mem_next, cache = model.forward_policy(obs, st["mem"])
                        probs = F.softmax(logits, dim=-1)
                        dist = torch.distributions.Categorical(probs=probs)
                        acts = dist.sample()
                        logp = dist.log_prob(acts)
                        ent = dist.entropy()
                        act_oh = F.one_hot(acts, cfg.num_actions).float()
                        pred_next = model.predict_next(cache["h2"], act_oh)

                        goal, bumped = env.step(acts)
                        obs_next, _ = env.get_obs()
                        starved = (~goal) & (env.steps >= cfg.starve_steps)
                        done = goal | starved

                        with torch.no_grad():
                            _, val_next, _, _ = model.forward_policy(obs_next, mem_next)
                            rew = torch.where(goal, 1.0, torch.where(starved, -0.5, -0.01 - 0.02 * bumped.float()))
                            td_tgt = rew + 0.95 * val_next * (~done).float()
                            adv = td_tgt - val.detach()
                            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

                        raw_mse_ac = (pred_next - obs_next[:, :cfg.spatial_dim]).square().mean()
                        loss = -(logp * adv).mean() + 0.5 * (val - td_tgt).square().mean() - 0.01 * ent.mean() + 0.25 * raw_mse_ac
                        loss.backward()
                    opt.step()
                    st["fvu_sum"] += float(raw_mse_ac.item())
                else:
                    with torch.no_grad():
                        logits, _, mem_next, cache = model.forward_policy(obs, st["mem"])
                        rev_boost = 2.0 * credit.last_revisit.unsqueeze(1) if cfg.mode in ("zipf_only", "zipf_r2") else 0.0
                        drive = 1.0 + 2.0 * th.unsqueeze(1) + rev_boost
                        rb = torch.clamp(0.75 + 0.25 * rar.unsqueeze(1), 0.75, 1.5)
                        tau = (cfg.sigma * cfg.act_noise_mult) * drive * rb
                        tau_eff = tau * torch.clamp(logits.std(dim=-1, keepdim=True) * 1.5, min=1.0, max=4.0)
                        v = torch.randn((cfg.batch_size, cfg.num_actions), device=cfg.device)
                        acts = torch.argmax(logits + tau_eff * v, dim=-1)
                        act_oh = F.one_hot(acts, cfg.num_actions).float()
                        pred_next = model.predict_next(cache["h2"], act_oh)

                        probs = F.softmax(logits / tau_eff.clamp(min=0.1), dim=-1)
                        v_eff = act_oh - probs

                        goal, bumped = env.step(acts)
                        obs_next, _ = env.get_obs()
                        tgt_next = obs_next[:, :cfg.spatial_dim]
                        raw_mse = (pred_next - tgt_next).square().mean(dim=-1)
                        starved = (~goal) & (env.steps >= cfg.starve_steps)
                        done = goal | starved

                        if zipf is not None:
                            k_next, _, _, _, _ = zipf.predict(obs_next, update_bank=False)
                        else:
                            k_next = torch.zeros_like(k_idx)

                        credit.update_traces(cache["h2"], v_eff, k_idx, rar)
                        g_motor_surp = credit.step_motor_surprise(
                            raw_mse, obs[:, :cfg.spatial_dim], cache["h2"], th,
                            k_idx, k_next, d_sq, bumped, goal, starved
                        )
                        credit.update_traces(cache["h2"], v_eff, k_idx, rar)

                        dWs_tot, dbs, dWs_est = [], [], []
                        for l_i, (lin, kind) in enumerate(zip(model.trunk_layers, model.trunk_kinds)):
                            lp, lm, xi, x_in = model.perturb_trunk_layer(cache, kind, act_oh, tgt_next, cfg.pop_pairs, cfg.sigma)
                            dW_t, db_t, dW_e = credit.compute_trunk_grad(l_i, lin, x_in, xi, lp, lm, k_idx)
                            dWs_tot.append(dW_t)
                            dbs.append(db_t)
                            dWs_est.append(dW_e)

                        if step == e_step - 1:
                            st["cos_last"] = compute_trunk_cos_bp(model, obs, st["mem"], act_oh, tgt_next, dWs_est)

                        g_motor_term = credit.terminal_motor_grad(done, goal)

                        for lin, dW_t, db_t in zip(model.trunk_layers, dWs_tot, dbs):
                            lin.weight.grad = dW_t
                            lin.bias.grad = db_t
                        model.motor_head.weight.grad = (g_motor_surp + g_motor_term).to(model.motor_head.weight.dtype)
                        model.motor_head.bias.grad = torch.zeros_like(model.motor_head.bias)

                    opt.step()
                    st["fvu_sum"] += float(raw_mse.mean().item())
                    st["rev_sum"] += float(credit.last_revisit.mean().item())
                    st["r2_sum"] += float(credit.last_peak_r2.mean().item())

                st["mem"] = torch.where(done.unsqueeze(1), 0.0, mem_next.detach())
                if done.any():
                    st["ep_cnt"] += int(done.sum().item())
                    st["solve_cnt"] += int(goal.sum().item())
                    st["fast_cnt"] += int((goal & (env.steps <= cfg.fast_steps)).sum().item())
                    st["step_sum"] += float(env.steps[done].sum().item())
                    if cfg.stream == "interleaved":
                        st["modes"][done] = (st["modes"][done] + 1) % 3
                        env.set_regimes(st["modes"], mask=done, remap_shift=cfg.remap_shift)
                    elif cfg.stream == "sparse":
                        new_m = torch.where(torch.rand(cfg.batch_size, device=cfg.device) < 0.80, 0, torch.randint(1, 3, (cfg.batch_size,), device=cfg.device))
                        st["modes"] = torch.where(done, new_m, st["modes"])
                        env.set_regimes(st["modes"], mask=done, remap_shift=cfg.remap_shift)
                    env.reset(mask=done)
                    if credit is not None:
                        credit.reset_maze(done)

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            st["ms"] = ((time.perf_counter() - t0) * 1000.0) / max(1, e_step - s_step)

        main_cells, stat_cells, reg0_cells, ms_cells = [], [], [], []
        n_iv = max(1, e_step - s_step)
        for n in names:
            st = state[n]
            ep = max(1, st["ep_cnt"])
            slv = 100.0 * st["solve_cnt"] / ep
            fst = 100.0 * st["fast_cnt"] / ep
            avg_s = st["step_sum"] / ep
            main_str = f"{slv:4.1f}% {fst:4.1f}% {avg_s:5.1f}"
            main_cells.append(f"{main_str:<{col_w[n]}}")

            fvu = st["fvu_sum"] / n_iv
            r2 = st["r2_sum"] / n_iv
            rev = st["rev_sum"] / n_iv
            cos_v = st["cos_last"]
            stat_str = f"{fvu:.3f}/{r2:.2f}/{rev:.2f}/{cos_v:+.2f}"
            stat_cells.append(f"{stat_str:<{col_w[n]}}")
            if base_cfg.stream == "continual":
                _, r0_f, _ = evaluate_reg0(st["model"], st["cfg"])
                reg0_cells.append(f"{f'reg0_fst={r0_f:4.1f}%':<{col_w[n]}}")
            ms_cells.append(f"{st['ms']:4.1f}")
            st["ep_cnt"] = st["solve_cnt"] = st["fast_cnt"] = 0
            st["step_sum"] = st["fvu_sum"] = st["rev_sum"] = st["r2_sum"] = 0.0

        print(f"{e_step:<6d} | " + " | ".join(main_cells) + " | " + "/".join(ms_cells))
        print(f"{'  stat':<6} | " + " | ".join(stat_cells) + " | mse/r2/rev/cos")
        if reg0_cells:
            print(f"{'  reg0':<6} | " + " | ".join(reg0_cells) + " | continual retention")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stream", type=str, default=None, choices=["interleaved", "sparse", "continual"])
    p.add_argument("--remap_shift", action="store_true")
    p.add_argument("--opt", type=str, default=None, choices=["soap", "adamw"])
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--pop_pairs", type=int, default=None)
    p.add_argument("--total_steps", type=int, default=None)
    p.add_argument("--eval_interval", type=int, default=None)
    p.add_argument("--modes", nargs="+", default=None)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    ov = {}
    for k in ("stream", "opt", "batch_size", "hidden_dim", "pop_pairs", "total_steps", "eval_interval"):
        v = getattr(args, k)
        if v is not None:
            ov[k] = v
    if args.remap_shift:
        ov["remap_shift"] = True

    base = replace(BASE_CFG, **ov) if ov else BASE_CFG
    if args.modes is not None:
        active = {m: replace(EXPERIMENTS[m], **ov) for m in args.modes}
    else:
        active = {k: replace(v, **ov) for k, v in EXPERIMENTS.items()}

    run_benchmark(active, base)


if __name__ == "__main__":
    main()