"""
mazenode7.py - Timeout-Free Seamless Split-Weight Hyperparameter Sweep (nc26 + KVars Zipf Engine + PBT Evolution)
- Step 1: Temporal FVU (1 - R^2) + Per-Zipf-Cluster shrunk perturbation-to-outcome R^2 correlation
- Step 2: Live Triton KVars Zipf Motif Bank over spatial obs channels (s_in[:, :22])
  * Persistent cross-maze cluster value table V_k (TD surprise over Zipf motifs)
  * Per-cluster (B, K_max, 4) Cov(v, y) & R^2 tracking (fixes global cancellation)
  * Within-maze Zipf revisit penalty + revisit/hunger exploration scaling (breaks argmax wall-banging)
  * Starvation culling + PBT HP evolution with fresh weight re-init (fast HP search, zero golden ticketing)
"""

from dataclasses import dataclass
import argparse
import glob
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kvars_fit,
    kvars_predict,
    kvars_reproject_step,
)
import models.nodenet.nodechess26 as nc26
from models.nodenet.nodechess26 import (
    HP_SHORT_KEYS,
    HP_SPECS,
    AgentBuffers,
    MultiBotStabilityTracker,
    SplitChessNodeNet,
    dust_update_ply_full,
    update_agent_somatic_noise,
)
from parts.utils import (
    HyperParamBank,
    apply_spectral_filter,
    clean_state_dict,
    crust_normalize,
    project_to_sphere_tangent,
    rms_norm_delta,
    unwrap_model,
    weight_decay_shrink,
)


# ==========================================
# 1. TRACKER, KVars ZIPF BANK & ELIGIBILITY
# ==========================================
class UnbiasedStabilityTracker(MultiBotStabilityTracker):
    """Exact running mean during warmup + faster-goal-solving rank preference."""
    def record_games(self, bot_id: int, agent_idx: torch.Tensor, won: torch.Tensor,
                     drew: torch.Tensor, lost: torch.Tensor, plies: torch.Tensor):
        if agent_idx.numel() == 0:
            return
        g_idx, k_idx = agent_idx // self.K, agent_idx % self.K
        w_f, d_f, l_f, p_f = won.float(), drew.float(), lost.float(), plies.float()
        s_f = w_f + 0.5 * d_f

        prev_cnt = self.games[bot_id, g_idx, k_idx]
        eff_a = torch.clamp(1.0 / (prev_cnt.float() + 1.0), min=self.alpha)
        old_s = self.ema_s[bot_id, g_idx, k_idx]
        new_s = (1.0 - eff_a) * old_s + eff_a * s_f

        self.ema_w[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_w[bot_id, g_idx, k_idx] + eff_a * w_f
        self.ema_d[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_d[bot_id, g_idx, k_idx] + eff_a * d_f
        self.ema_l[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_l[bot_id, g_idx, k_idx] + eff_a * l_f
        self.ema_s[bot_id, g_idx, k_idx] = new_s
        self.ema_plies[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_plies[bot_id, g_idx, k_idx] + eff_a * p_f

        self.emv_s[bot_id, g_idx, k_idx] = torch.where(
            prev_cnt == 0, torch.zeros_like(s_f),
            (1.0 - eff_a) * (self.emv_s[bot_id, g_idx, k_idx] + eff_a * (s_f - old_s).square())
        )
        self.games[bot_id, g_idx, k_idx] = prev_cnt + 1

    def _compute_bot_metrics(self, bot_id: int):
        m = super()._compute_bot_metrics(bot_id)
        adj_rank = m["raw_rank"] - 0.05 * m["robust_plies"]
        m["raw_rank"] = adj_rank
        m["rank"] = torch.where(m["mature"], adj_rank, torch.full_like(adj_rank, -1.0))
        return m

    def reset_hps(self, hp_idx: torch.Tensor):
        if hp_idx.numel() == 0:
            return
        for buf in (self.ema_w, self.ema_d, self.ema_l, self.ema_s, self.ema_plies, self.emv_s, self.games,
                    self.score_hist, self.hist_ptr, self.hist_cnt):
            buf[:, hp_idx] = 0
        for buf in (self.fvu_games, self.mirror_fvu_games, self.mirror_acc_games, self.think_games,
                    self.ema_mirror_acc, self.ema_think):
            buf[hp_idx] = 0
        self.ema_fvu[hp_idx] = 1.0
        self.ema_mirror_fvu[hp_idx] = 1.0


class ZipfMotifBank:
    """
    Live Triton KVars Zipf clusterer over spatial observation channels (s_in[:, :obs_dim]).
    Auto-merges frequent head corridors and splits rare OOD bottleneck states.
    """
    def __init__(self, dim: int, device: torch.device, k_init: int = 64, k_max: int = 128,
                 buf_size: int = 2048, reproj_interval: int = 50, robust_cap_q: float = 0.95):
        self.dim = dim
        self.device = device
        self.k_init = k_init
        self.min_k = max(16, k_init // 2)
        self.k_max = k_max
        self.buf_size = buf_size
        self.reproj_interval = reproj_interval
        self.robust_cap_q = robust_cap_q

        self.buf = torch.empty((buf_size, dim), device=device, dtype=torch.float32)
        self.ptr = 0
        self.filled = 0
        self.step_count = 0

        self.obs_mean = torch.zeros((1, dim), device=device, dtype=torch.float32)
        self.obs_var = torch.ones((1, dim), device=device, dtype=torch.float32)
        self.obs_norm_n = 0

        self.M: torch.Tensor | None = None
        self.V_diag: torch.Tensor | None = None
        self.cluster_w: torch.Tensor | None = None

    @torch.no_grad()
    def _normalize_obs(self, s_in: torch.Tensor, update_stats: bool) -> torch.Tensor:
        x = s_in[:, :self.dim].float()
        if update_stats:
            self.obs_norm_n += 1
            alpha = max(0.02, 1.0 / self.obs_norm_n)
            b_mean = x.mean(dim=0, keepdim=True)
            b_var = (x - b_mean).square().mean(dim=0, keepdim=True)
            self.obs_mean.mul_(1.0 - alpha).add_(b_mean, alpha=alpha)
            self.obs_var.mul_(1.0 - alpha).add_(b_var, alpha=alpha)
        return (x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-4)

    @torch.no_grad()
    def _push(self, x: torch.Tensor):
        n = x.shape[0]
        if n >= self.buf_size:
            self.buf.copy_(x[-self.buf_size:])
            self.ptr = 0
            self.filled = self.buf_size
            return
        end = self.ptr + n
        if end <= self.buf_size:
            self.buf[self.ptr:end].copy_(x)
        else:
            first = self.buf_size - self.ptr
            self.buf[self.ptr:].copy_(x[:first])
            self.buf[:n - first].copy_(x[first:])
        self.ptr = end % self.buf_size
        self.filled = min(self.buf_size, self.filled + n)

    @torch.no_grad()
    def _fit_or_reproject(self):
        if self.device.type != "cuda":
            raise RuntimeError("ZipfMotifBank requires CUDA tensors for kvars_* Triton kernels.")
        x_buf = self.buf[:self.filled]

        if self.M is None:
            M, V_diag, cluster_w, _, _ = kvars_fit(
                x_buf, k_init=self.k_init, em_iters=10, auto_merge=True,
                collide_drop_thresh=0.11, sub_n=2048, robust_cap_q=self.robust_cap_q,
                min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
            )
            if M.shape[0] < self.min_k and self.k_init >= self.min_k:
                M2, V2, w2, _, _ = kvars_fit(
                    x_buf, k_init=self.k_init, em_iters=10, auto_merge=False,
                    sub_n=2048, robust_cap_q=self.robust_cap_q,
                    min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                )
                if M2.shape[0] >= M.shape[0]:
                    M, V_diag, cluster_w = M2, V2, w2
            self.M, self.V_diag, self.cluster_w = M, V_diag, cluster_w
            return None, None

        M_prev, V_prev, w_prev = self.M, self.V_diag, self.cluster_w
        k_curr = M_prev.shape[0]

        M_new, V_new, w_new, _, _ = kvars_reproject_step(
            x_buf, M_prev=M_prev, V_prev=V_prev, w_prev=w_prev, em_iters=3,
            auto_merge=(k_curr > self.min_k), allow_split=True, k_max=self.k_max,
            collide_drop_thresh=0.11, sub_n=2048, robust_cap_q=self.robust_cap_q,
            min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
            rank1_prev=None, prior_weight=16.0, ood_z=3.0, min_ood_pts=12,
        )
        if M_new.shape[0] < self.min_k and k_curr >= self.min_k:
            M_new2, V_new2, w_new2, _, _ = kvars_reproject_step(
                x_buf, M_prev=M_prev, V_prev=V_prev, w_prev=w_prev, em_iters=3,
                auto_merge=False, allow_split=True, k_max=self.k_max,
                sub_n=2048, robust_cap_q=self.robust_cap_q,
                min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                rank1_prev=None, prior_weight=16.0, ood_z=3.0, min_ood_pts=12,
            )
            if M_new2.shape[0] >= M_new.shape[0]:
                M_new, V_new, w_new = M_new2, V_new2, w_new2

        if M_new.shape[0] >= min(self.min_k, k_curr):
            parent_idx = kvars_predict(M_new, M_prev, V_prev, w_prev)
            old_to_new = kvars_predict(M_prev, M_new, V_new, w_new)
            self.M, self.V_diag, self.cluster_w = M_new, V_new, w_new
            return parent_idx, old_to_new
        return None, None

    @torch.no_grad()
    def predict(self, s_in: torch.Tensor, update_bank: bool = True):
        r = self._normalize_obs(s_in, update_stats=update_bank)
        parent_idx, old_to_new = None, None
        if update_bank:
            self.step_count += 1
            self._push(r)
            if self.filled >= self.buf_size and (
                self.M is None or (self.step_count % self.reproj_interval == 0)
            ):
                parent_idx, old_to_new = self._fit_or_reproject()

        if self.M is None:
            B = s_in.shape[0]
            return (
                torch.zeros(B, dtype=torch.long, device=self.device),
                torch.zeros(B, device=self.device),
                torch.ones(B, device=self.device),
                None,
                None,
            )

        k_idx = kvars_predict(r, self.M, self.V_diag, self.cluster_w)
        mu_k = self.M[k_idx]
        var_k = self.V_diag[k_idx]
        d_sq = ((r - mu_k).pow(2) / (var_k + 0.05)).mean(dim=-1)
        k_live = float(self.M.shape[0])
        zipf_rarity = torch.clamp(1.0 / torch.sqrt(self.cluster_w[k_idx] * k_live + 0.25), 0.5, 2.0)
        return k_idx, d_sq, zipf_rarity, parent_idx, old_to_new

    def state_dict(self):
        return {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in self.__dict__.items()}

    def load_state_dict(self, sd: dict):
        for k, v in sd.items():
            if hasattr(self, k):
                setattr(self, k, v.to(self.device) if isinstance(v, torch.Tensor) else v)


@dataclass
class MazeEligBuffers:
    # Dual-timescale within-maze action traces (reset per maze)
    m_fast: torch.Tensor
    m_slow: torch.Tensor
    last_v: torch.Tensor
    visit_decay: torch.Tensor
    prev_k: torch.Tensor
    maze_step: torch.Tensor
    tgt_mean: torch.Tensor
    tgt_var: torch.Tensor
    mse_ema: torch.Tensor
    pest: torch.Tensor

    # Persistent cross-maze Zipf cluster baselines & PER-CLUSTER R^2 correlation stats
    v_k: torch.Tensor
    v_k_init: torch.Tensor
    v_mean_k: torch.Tensor
    v_var_k: torch.Tensor
    cov_vy_k: torch.Tensor
    y_mean_k: torch.Tensor
    y_var_k: torch.Tensor
    n_k: torch.Tensor

    # Live diagnostics
    last_r2: torch.Tensor
    last_peak_r2: torch.Tensor
    last_revisit: torch.Tensor

    @classmethod
    def zeros(cls, B: int, num_nodes: int, dim: int, motor_dim: int, num_actions: int, k_max: int, device: torch.device):
        return cls(
            m_fast=torch.zeros((B, motor_dim, num_actions), device=device),
            m_slow=torch.zeros((B, motor_dim, num_actions), device=device),
            last_v=torch.zeros((B, num_actions), device=device),
            visit_decay=torch.zeros((B, k_max), device=device),
            prev_k=torch.full((B,), -1, dtype=torch.long, device=device),
            maze_step=torch.zeros(B, dtype=torch.long, device=device),
            tgt_mean=torch.zeros((num_nodes, B, dim), device=device),
            tgt_var=torch.zeros(B, device=device),
            mse_ema=torch.zeros(B, device=device),
            pest=torch.zeros(B, device=device),
            v_k=torch.zeros((B, k_max), device=device),
            v_k_init=torch.zeros((B, k_max), dtype=torch.bool, device=device),
            v_mean_k=torch.zeros((B, k_max, num_actions), device=device),
            v_var_k=torch.zeros((B, k_max, num_actions), device=device),
            cov_vy_k=torch.zeros((B, k_max, num_actions), device=device),
            y_mean_k=torch.zeros((B, k_max), device=device),
            y_var_k=torch.zeros((B, k_max), device=device),
            n_k=torch.zeros((B, k_max), device=device),
            last_r2=torch.zeros(B, device=device),
            last_peak_r2=torch.zeros(B, device=device),
            last_revisit=torch.zeros(B, device=device),
        )

    def remap_clusters_(self, parent_idx: torch.Tensor | None, old_to_new: torch.Tensor | None):
        if parent_idx is None:
            return
        k_new = parent_idx.shape[0]
        for buf in (self.v_k, self.v_k_init, self.visit_decay, self.y_mean_k, self.y_var_k, self.n_k):
            buf[:, :k_new] = buf[:, parent_idx].clone()
        for buf3 in (self.v_mean_k, self.v_var_k, self.cov_vy_k):
            buf3[:, :k_new] = buf3[:, parent_idx].clone()
        has_prev = self.prev_k >= 0
        if old_to_new is not None and has_prev.any():
            self.prev_k[has_prev] = old_to_new[self.prev_k[has_prev].clamp(max=old_to_new.shape[0] - 1)]

    def reset_maze_(self, mask: torch.Tensor):
        """Reset ONLY within-maze traces; keep v_k and per-cluster R^2 correlation moments persistent across mazes."""
        self.m_fast[mask] = 0.0
        self.m_slow[mask] = 0.0
        self.last_v[mask] = 0.0
        self.visit_decay[mask] = 0.0
        self.prev_k[mask] = -1
        self.maze_step[mask] = 0
        self.tgt_mean[:, mask, :] = 0.0
        self.tgt_var[mask] = 0.0
        self.mse_ema[mask] = 0.0
        self.pest[mask] = 0.0
        self.last_revisit[mask] = 0.0

    def reset_hps_(self, slot_mask: torch.Tensor):
        self.reset_maze_(slot_mask)
        for buf in (self.v_k, self.y_mean_k, self.y_var_k, self.n_k):
            buf[slot_mask] = 0.0
        self.v_k_init[slot_mask] = False
        for buf3 in (self.v_mean_k, self.v_var_k, self.cov_vy_k):
            buf3[slot_mask] = 0.0
        self.last_r2[slot_mask] = 0.0
        self.last_peak_r2[slot_mask] = 0.0

    def m_eff(self) -> torch.Tensor:
        return 0.65 * self.m_fast + 0.35 * self.m_slow

    def update_(self, nm: torch.Tensor, v: torch.Tensor, k_idx: torch.Tensor,
                zipf_rarity: torch.Tensor, active_mask: torch.Tensor | None = None):
        d_m = nm.unsqueeze(-1) * v.unsqueeze(1)
        is_trans = (self.prev_k >= 0) & (k_idx != self.prev_k)
        slow_gain = torch.where(is_trans, zipf_rarity, torch.zeros_like(zipf_rarity)).view(-1, 1, 1)
        next_fast = 0.85 * self.m_fast + d_m
        next_slow = 0.97 * self.m_slow + slow_gain * d_m

        if active_mask is None:
            self.m_fast.copy_(next_fast)
            self.m_slow.copy_(next_slow)
            self.last_v.copy_(v)
            self.prev_k.copy_(k_idx)
        else:
            m3 = active_mask.view(-1, 1, 1)
            self.m_fast.copy_(torch.where(m3, next_fast, self.m_fast))
            self.m_slow.copy_(torch.where(m3, next_slow, self.m_slow))
            self.last_v.copy_(torch.where(active_mask.view(-1, 1), v, self.last_v))
            self.prev_k.copy_(torch.where(active_mask, k_idx, self.prev_k))


MAZE_REGIMES = (
    ("MazeStd",   0.20, 1.00),
    ("MazeDense", 0.28, 1.00),
    ("MazeNoisy", 0.20, 1.50),
)


# ==========================================
# 2. SEAMLESS VECTORIZED MAZE ENV (NO TIMEOUT)
# ==========================================
def step_kernel(agent_pos, food_grid, hunger, steps, actions, grid, size, hunger_rate=0.025):
    dx = torch.tensor([-1, 1, 0, 0], device=agent_pos.device)
    dy = torch.tensor([0, 0, -1, 1], device=agent_pos.device)

    new_x = (agent_pos[:, 0] + dx[actions]).clamp(0, size - 1)
    new_y = (agent_pos[:, 1] + dy[actions]).clamp(0, size - 1)

    batch_size = agent_pos.shape[0]
    batch_idx = torch.arange(batch_size, device=agent_pos.device)

    is_wall = (grid[batch_idx, new_x, new_y] == 1.0)
    next_x = torch.where(is_wall, agent_pos[:, 0], new_x)
    next_y = torch.where(is_wall, agent_pos[:, 1], new_y)

    is_goal = (grid[batch_idx, next_x, next_y] == 2.0)
    next_hunger = (hunger + hunger_rate).clamp(0.0, 1.0)
    next_hunger = torch.where(is_goal, torch.zeros_like(next_hunger), next_hunger)

    next_steps = steps + 1
    next_pos = torch.stack([next_x, next_y], dim=1)
    return next_pos, food_grid, next_hunger, next_steps, is_wall, is_goal


def raymarch_grid(agent_pos, grid, food_grid, size, max_dist=10):
    B = agent_pos.shape[0]
    dirs = torch.tensor([
        [-1, 0], [1, 0], [0, -1], [0, 1],
        [-1, -1], [-1, 1], [1, -1], [1, 1],
    ], dtype=torch.long, device=agent_pos.device)

    steps = torch.arange(1, max_dist + 1, device=agent_pos.device)
    cur_x = agent_pos[:, 0].view(B, 1, 1) + dirs[:, 0].view(1, 8, 1) * steps.view(1, 1, -1)
    cur_y = agent_pos[:, 1].view(B, 1, 1) + dirs[:, 1].view(1, 8, 1) * steps.view(1, 1, -1)

    out_of_bounds = (cur_x < 0) | (cur_x >= size) | (cur_y < 0) | (cur_y >= size)
    safe_x = cur_x.clamp(0, size - 1)
    safe_y = cur_y.clamp(0, size - 1)

    batch_idx = torch.arange(B, device=agent_pos.device).view(B, 1, 1)
    grid_vals = grid[batch_idx, safe_x, safe_y]
    food_vals = food_grid[batch_idx, safe_x, safe_y]

    is_wall = (grid_vals == 1.0) | out_of_bounds
    is_goal = (grid_vals == 2.0) & ~out_of_bounds
    is_food = (food_vals == 1.0) & ~out_of_bounds

    any_hit = is_wall | is_goal | is_food
    has_hit = any_hit.any(dim=-1)

    hit_idx = torch.argmax(any_hit.float(), dim=-1)
    hit_dist = torch.where(has_hit, hit_idx.float() + 1.0, float(max_dist))

    gather_idx = hit_idx.unsqueeze(-1)
    hit_wall = torch.gather(is_wall, dim=-1, index=gather_idx).squeeze(-1)
    hit_goal = torch.gather(is_goal, dim=-1, index=gather_idx).squeeze(-1)
    hit_food = torch.gather(is_food, dim=-1, index=gather_idx).squeeze(-1)

    hit_type = torch.zeros(B, 8, device=agent_pos.device)
    hit_type = torch.where(hit_wall, 1.0, hit_type)
    hit_type = torch.where(hit_goal, 2.0, hit_type)
    hit_type = torch.where(hit_food, 3.0, hit_type)
    hit_type = torch.where(has_hit, hit_type, 0.0)

    return hit_dist / float(max_dist), hit_type / 3.0


def get_obs_kernel(agent_pos, hunger, grid, food_grid, size, obs_noise_scale, somatic_stress):
    B = agent_pos.shape[0]
    batch_idx = torch.arange(B, device=agent_pos.device)
    x, y = agent_pos[:, 0], agent_pos[:, 1]

    norm_x = x.float() / (size - 1)
    norm_y = y.float() / (size - 1)

    up_wall = torch.where(x == 0, 1.0, grid[batch_idx, (x - 1).clamp(0, size - 1), y])
    down_wall = torch.where(x == size - 1, 1.0, grid[batch_idx, (x + 1).clamp(0, size - 1), y])
    left_wall = torch.where(y == 0, 1.0, grid[batch_idx, x, (y - 1).clamp(0, size - 1)])
    right_wall = torch.where(y == size - 1, 1.0, grid[batch_idx, x, (y + 1).clamp(0, size - 1)])

    base_obs = torch.cat([
        norm_x.unsqueeze(1), norm_y.unsqueeze(1),
        (up_wall == 1.0).float().unsqueeze(1),
        (down_wall == 1.0).float().unsqueeze(1),
        (left_wall == 1.0).float().unsqueeze(1),
        (right_wall == 1.0).float().unsqueeze(1),
        *raymarch_grid(agent_pos, grid, food_grid, size, max_dist=size),
    ], dim=1)  # (B, 22)

    h = hunger.unsqueeze(1)
    ns = obs_noise_scale.unsqueeze(1)
    stress = somatic_stress.unsqueeze(1)

    spectral_noise = apply_spectral_filter(torch.randn_like(base_obs), center_offset=1.0, sigma_val=0.5)
    signal_clarity = (1.0 - 0.4 * h).clamp(min=0.2)
    noise_amplitude = (0.6 * (h ** 2) + stress) * ns
    obs_distorted = base_obs * signal_clarity + spectral_noise * noise_amplitude

    somatic_raw = torch.randn(B, 10, device=agent_pos.device)
    somatic_noise = apply_spectral_filter(somatic_raw, center_offset=1.0, sigma_val=0.5) * ((h ** 1.5) * ns + stress)

    return torch.cat([obs_distorted, somatic_noise], dim=1)  # (B, 32)


class MazeEnvTensor:
    _maze_pools = {}

    def __init__(self, batch_size, size=10, hunger_rate=0.025, pool_size=1000, device="cuda"):
        self.batch_size = batch_size
        self.size = size
        self.hunger_rate = hunger_rate
        self.pool_size = pool_size
        self.device = device

        self.grid = torch.zeros(batch_size, size, size, device=device)
        self.food_grid = torch.zeros(batch_size, size, size, device=device)
        self.agent_pos = torch.full((batch_size, 2), size // 2, dtype=torch.long, device=device)
        self.hunger = torch.zeros(batch_size, device=device)
        self.steps = torch.zeros(batch_size, dtype=torch.long, device=device)

        self.obs_noise_scale = torch.full((batch_size,), 1.0, device=device)
        self.wall_pool_ids = torch.zeros(batch_size, dtype=torch.long, device=device)

        self.last_at_goal = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.last_bump = torch.zeros(batch_size, dtype=torch.bool, device=device)

        self.wall_densities = sorted({r[1] for r in MAZE_REGIMES})
        for wd in self.wall_densities:
            key = (self.size, wd, str(self.device))
            if key not in MazeEnvTensor._maze_pools:
                pool_tensors = [self._generate_solvable_maze_cpu(wd) for _ in range(self.pool_size)]
                MazeEnvTensor._maze_pools[key] = torch.stack(pool_tensors).to(self.device)

    def _generate_solvable_maze_cpu(self, wall_density: float):
        start_pos = (self.size // 2, self.size // 2)
        while True:
            goal_pos = (random.randint(0, self.size - 1), random.randint(0, self.size - 1))
            if goal_pos == start_pos or (abs(goal_pos[0] - start_pos[0]) + abs(goal_pos[1] - start_pos[1])) < 3:
                continue

            temp_grid = torch.zeros(self.size, self.size)
            for r in range(self.size):
                for c in range(self.size):
                    if (r, c) == start_pos or (r, c) == goal_pos:
                        continue
                    if random.random() < wall_density:
                        temp_grid[r, c] = 1.0

            queue, visited = [start_pos], {start_pos}
            solvable = False
            while queue:
                r, c = queue.pop(0)
                if (r, c) == goal_pos:
                    solvable = True
                    break
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.size and 0 <= nc < self.size:
                        if temp_grid[nr, nc] != 1.0 and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            queue.append((nr, nc))
            if solvable:
                temp_grid[goal_pos[0], goal_pos[1]] = 2.0
                return temp_grid

    def set_regimes(self, mode_ids: torch.Tensor, mask: torch.Tensor | None = None):
        r_wall_idx = torch.tensor([self.wall_densities.index(r[1]) for r in MAZE_REGIMES], dtype=torch.long, device=self.device)[mode_ids]
        r_noise = torch.tensor([r[2] for r in MAZE_REGIMES], device=self.device)[mode_ids]
        if mask is None:
            self.wall_pool_ids.copy_(r_wall_idx)
            self.obs_noise_scale.copy_(r_noise)
        else:
            self.wall_pool_ids = torch.where(mask, r_wall_idx, self.wall_pool_ids)
            self.obs_noise_scale = torch.where(mask, r_noise, self.obs_noise_scale)

    def reset(self, mask: torch.Tensor | None = None):
        indices = torch.arange(self.batch_size, device=self.device) if mask is None else torch.nonzero(mask, as_tuple=True)[0]
        if indices.numel() == 0:
            return

        self.agent_pos[indices] = self.size // 2
        self.hunger[indices] = 0.0
        self.steps[indices] = 0
        self.last_at_goal[indices] = False
        self.last_bump[indices] = False

        for w_idx, wd in enumerate(self.wall_densities):
            sub_mask = (self.wall_pool_ids[indices] == w_idx)
            if sub_mask.any():
                sub_idx = indices[sub_mask]
                pool = MazeEnvTensor._maze_pools[(self.size, wd, str(self.device))]
                pool_idx = torch.randint(0, self.pool_size, (sub_idx.numel(),), device=self.device)
                self.grid[sub_idx] = pool[pool_idx]

    def get_obs(self, agent_noise: torch.Tensor):
        s_in = get_obs_kernel(
            self.agent_pos, self.hunger, self.grid, self.food_grid,
            self.size, self.obs_noise_scale, agent_noise
        )
        return s_in, self.hunger

    def step(self, actions):
        self.agent_pos, self.food_grid, self.hunger, self.steps, self.last_bump, self.last_at_goal = step_kernel(
            self.agent_pos, self.food_grid, self.hunger, self.steps, actions, self.grid, self.size, self.hunger_rate
        )
        return self.last_at_goal


# ==========================================
# 3. SPLIT-WEIGHT MAZE SWARM (SUBCLASSING NC26)
# ==========================================
class SplitMazeNodeNet(SplitChessNodeNet):
    def __init__(self, batch_size: int, agents_per_hp: int, hp_bank: HyperParamBank,
                 num_nodes=32, dim=32, input_dim=32, num_actions=4,
                 min_thinking_steps=2, settled_patience=2, crust_min_ratio: float = 0.25, device="cuda"):
        super().__init__(
            batch_size=batch_size, agents_per_hp=agents_per_hp, hp_bank=hp_bank,
            num_nodes=num_nodes, dim=dim, input_dim=input_dim,
            min_thinking_steps=min_thinking_steps, settled_patience=settled_patience,
            crust_min_ratio=crust_min_ratio, device=device
        )
        del self.motor_enc_from, self.motor_enc_to, self.spatial_affinity
        if self.sensory_weight.shape[-1] != self.num_input_nodes * dim:
            q_s, _ = torch.linalg.qr(torch.randn(batch_size, self.num_input_nodes * dim, input_dim, device=device))
            self.sensory_weight = nn.Parameter(q_s.transpose(-1, -2).contiguous(), requires_grad=False)
            self.normalize_sensory_weight()

        self.num_actions = num_actions
        self.motor_dim = self.motor_nodes_count * dim
        q_m, _ = torch.linalg.qr(torch.randn(batch_size, self.motor_dim, num_actions, device=device))
        self.motor_proj = nn.Parameter(q_m, requires_grad=False)
        self.normalize_motor_heads()

    def enable_step_compile(self):
        """Compile single-step kernels with mode='default' (avoids 16x unroll & CUDA-graph stalls)."""
        try:
            self._compiled_step_p = torch.compile(self._step_p, mode="default", dynamic=False)
            self._think_step = torch.compile(self._think_step, mode="default", dynamic=False)
            self._compiled_dust_loss = torch.compile(self._dust_loss_p, mode="default", dynamic=False)
            self._compiled_dust_upd_w1 = torch.compile(self._dust_upd_w1, mode="default", dynamic=False)
            self._compiled_dust_upd_router = torch.compile(self._dust_upd_router, mode="default", dynamic=False)
            self._reduce_overhead = False
        except Exception:
            self._reduce_overhead = False

    def normalize_motor_heads(self, idx=None):
        if not hasattr(self, "motor_proj"):
            return
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            self.motor_proj.data[sl] = crust_normalize(
                self.motor_proj.data[sl], 1.0, min_ratio=self.crust_min_ratio, dim=-2
            )

    def reinit_slots(self, slot_idx: torch.Tensor):
        """Re-initialize completely fresh independent weights for evolved HPs (no golden ticketing)."""
        if slot_idx.numel() == 0:
            return
        n = slot_idx.numel()
        h_idx = self.hp_ids[slot_idx]
        with torch.no_grad():
            q_s, _ = torch.linalg.qr(torch.randn(n, self.num_input_nodes * self.D, self.input_dim, device=self.device))
            self.sensory_weight.data[slot_idx] = q_s.transpose(-1, -2).contiguous()
            self.normalize_sensory_weight(slot_idx)

            w_sc = self.hp.w1_scale[h_idx]
            eye_part = torch.eye(self.D, device=self.device).view(1, 1, self.D, self.D).expand(n, self.N, -1, -1) * w_sc.view(n, 1, 1, 1)
            self.w1.weight.data[slot_idx] = torch.cat(
                [eye_part, torch.randn(n, self.N, self.D, self.D, device=self.device) * 0.01], dim=-1
            )
            self.w1.normalize_weight(w_sc, idx=slot_idx)

            bsc = self.hp.bus_w_scale[h_idx]
            dft_norm = F.normalize(torch.fft.fft(torch.eye(self.D, device=self.device)).real, p=2, dim=-1).view(1, 1, self.D, self.D).expand(n, self.N, -1, -1)
            self.router.w_rx.data[slot_idx] = dft_norm * bsc.view(n, 1, 1, 1) + torch.randn(n, self.N, self.D, self.D, device=self.device) * 1e-3
            self.router.w_tx.data[slot_idx] = dft_norm * bsc.view(n, 1, 1, 1) + torch.randn(n, self.N, self.D, self.D, device=self.device) * 1e-3
            self.router.normalize_weights(bsc, idx=slot_idx)

            q_m, _ = torch.linalg.qr(torch.randn(n, self.motor_dim, self.num_actions, device=self.device))
            self.motor_proj.data[slot_idx] = q_m
            self.normalize_motor_heads(slot_idx)

    def _project_maze_motor(self, state, agent_idx=None):
        PB = self.B if agent_idx is None else agent_idx.shape[0]
        h_idx = self.hp_ids if agent_idx is None else self.hp_ids[agent_idx]
        mp = self.motor_proj if agent_idx is None else self.motor_proj[agent_idx]
        motor = state[-self.motor_nodes_count:, :, :].permute(1, 0, 2).reshape(PB, self.motor_dim)
        nm = F.normalize(motor, p=2, dim=-1)
        raw_logits = torch.bmm(nm.unsqueeze(1), mp).squeeze(1)
        logit_sc = self.hp.action_logit_scale[h_idx].view(PB, 1)
        return nm, raw_logits, logit_sc

    def get_action_logits(self, state, agent_idx=None):
        _, raw_logits, logit_sc = self._project_maze_motor(state, agent_idx)
        return raw_logits * logit_sc

    def sample_perturbed_motor_actions(self, state, agent_noise, hunger, revisit_pen=None,
                                       zipf_rarity=None, act_noise_mult=8.0,
                                       agent_idx=None, compute_clean=False):
        nm, raw_logits, logit_sc = self._project_maze_motor(state, agent_idx)
        PB = nm.shape[0]
        h_idx = self.hp_ids if agent_idx is None else self.hp_ids[agent_idx]
        ds = self.hp.dust_sigma[h_idx]
        stress_ratio = agent_noise / (self.hp.noise_cap[h_idx] + 1e-6)
        rarity_boost = 1.0 if zipf_rarity is None else torch.clamp(0.75 + 0.25 * zipf_rarity.view(PB, 1), 0.75, 1.5)
        rev_boost = 0.0 if revisit_pen is None else 2.5 * revisit_pen.view(PB, 1)
        drive_boost = 1.0 + 2.0 * hunger.view(PB, 1) + 2.0 * stress_ratio.view(PB, 1) + rev_boost

        clean_actions = torch.argmax(raw_logits * logit_sc, dim=-1) if compute_clean else None
        v = torch.randn(PB, self.num_actions, device=state.device)
        pert_scale = (ds.view(PB, 1) * act_noise_mult) * drive_boost * rarity_boost
        pert_logits = (raw_logits + pert_scale * v) * logit_sc
        return torch.argmax(pert_logits, dim=-1), clean_actions, nm, v


def apply_maze_motor_update(raw_m: SplitMazeNodeNet, idx, signal_3d, elig_m_sub, m_lr,
                            rms_eps=1e-3, dust_wd=0.1, pre_normalized=False):
    g_m = signal_3d * (elig_m_sub if pre_normalized else rms_norm_delta(elig_m_sub, floor=rms_eps))
    lr = m_lr.view(-1, 1, 1)
    wd_shrink = weight_decay_shrink(lr, dust_wd)

    if idx is None:
        m_cur = raw_m.motor_proj.data
        m_new = crust_normalize(
            m_cur * wd_shrink - lr * project_to_sphere_tangent(g_m, m_cur, dim=-2),
            1.0, min_ratio=raw_m.crust_min_ratio, dim=-2
        )
        upd_mask = (m_lr > 0).view(-1, 1, 1)
        raw_m.motor_proj.data.copy_(torch.where(upd_mask, m_new, m_cur))
    else:
        m_cur = raw_m.motor_proj.data[idx]
        raw_m.motor_proj.data[idx] = crust_normalize(
            m_cur * wd_shrink - lr * project_to_sphere_tangent(g_m, m_cur, dim=-2),
            1.0, min_ratio=raw_m.crust_min_ratio, dim=-2
        )


def maybe_apply_maze_motor_surprise(raw_m: SplitMazeNodeNet, raw_mse, cur_tgt, nm: torch.Tensor, th,
                                    k_idx: torch.Tensor, d_sq: torch.Tensor,
                                    eligs: MazeEligBuffers, m_lr,
                                    lp_mean=None, lp_coef=0.02,
                                    active_mask: torch.Tensor | None = None,
                                    r2_shrink_n0: float = 12.0):
    """
    Per-Zipf-Cluster Temporal R^2 Surprise & Action Correlation:
      1. Normalizes raw_mse by running temporal target variance (FVU = 1 - R^2).
      2. Adds within-maze Zipf revisit penalty & OOD novelty bonus.
      3. Computes TD surprise over persistent cross-maze Zipf cluster value baseline V_k.
      4. Tracks PER-CLUSTER (B, k_max, 4) Cov(v_prev, y | k_prev) -> R^2_k, avoiding global cancellation.
    """
    B = raw_mse.shape[0]
    dev = raw_mse.device
    b_arange = torch.arange(B, device=dev)
    act = torch.ones(B, dtype=torch.bool, device=dev) if active_mask is None else active_mask
    act_3d = act.view(1, B, 1)

    ms = eligs.maze_step
    is_s0 = act & (ms == 0)
    is_s1 = act & (ms == 1)
    can_upd = act & (ms >= 2)

    # 1. Temporal target mean/variance & mse_ema (within-maze)
    alpha_t = torch.clamp(1.0 / (ms.float() + 1.0), min=0.08)
    diff_sq = (cur_tgt - eligs.tgt_mean).square().mean(dim=(0, 2))
    new_tgt_mean = torch.where(
        is_s0.view(1, B, 1), cur_tgt,
        (1.0 - alpha_t.view(1, B, 1)) * eligs.tgt_mean + alpha_t.view(1, B, 1) * cur_tgt
    )
    new_tgt_var = torch.where(is_s0, torch.zeros_like(eligs.tgt_var), (1.0 - alpha_t) * eligs.tgt_var + alpha_t * diff_sq)
    new_mse_ema = torch.where(is_s0, raw_mse, (1.0 - alpha_t) * eligs.mse_ema + alpha_t * raw_mse)
    eligs.tgt_mean.copy_(torch.where(act_3d, new_tgt_mean, eligs.tgt_mean))
    eligs.tgt_var.copy_(torch.where(act, new_tgt_var, eligs.tgt_var))
    eligs.mse_ema.copy_(torch.where(act, new_mse_ema, eligs.mse_ema))

    # 2. Within-maze Zipf cluster revisit penalty & OOD novelty
    revisit_pen = eligs.visit_decay[b_arange, k_idx]
    bumped_vd = (eligs.visit_decay * 0.92).scatter_add(
        1, k_idx.unsqueeze(1), torch.where(act, 0.35, 0.0).unsqueeze(1)
    ).clamp(max=1.0)
    eligs.visit_decay.copy_(torch.where(act.view(B, 1), bumped_vd, eligs.visit_decay))
    eligs.last_revisit.copy_(torch.where(act, revisit_pen, eligs.last_revisit))

    cur_fvu = torch.clamp(raw_mse / (eligs.tgt_var + 1e-3), max=5.0)
    novelty_bonus = 0.08 * torch.log1p(d_sq.clamp(max=10.0))
    cur_eff_fvu = torch.clamp(cur_fvu * (1.0 + 2.0 * th) * (1.0 + 0.8 * revisit_pen) - novelty_bonus, min=0.0)

    # 3. Persistent Zipf Cluster Value TD Error
    prev_k_safe = eligs.prev_k.clamp(min=0)
    has_prev_k = can_upd & (eligs.prev_k >= 0)

    cur_vk_at_k = eligs.v_k[b_arange, k_idx]
    cur_init_at_k = eligs.v_k_init[b_arange, k_idx]
    eligs.v_k.scatter_(1, k_idx.unsqueeze(1), torch.where(act & (~cur_init_at_k), cur_eff_fvu, cur_vk_at_k).unsqueeze(1))
    eligs.v_k_init.scatter_(1, k_idx.unsqueeze(1), (cur_init_at_k | act).unsqueeze(1))

    v_curr = eligs.v_k[b_arange, k_idx]
    v_prev = eligs.v_k[b_arange, prev_k_safe]
    td_target = cur_eff_fvu + 0.90 * v_curr
    td_err = torch.where(has_prev_k, td_target - v_prev, 0.0)

    eligs.v_k.scatter_(1, prev_k_safe.unsqueeze(1), torch.where(has_prev_k, 0.85 * v_prev + 0.15 * td_target, v_prev).unsqueeze(1))
    eligs.v_k_init.scatter_(1, prev_k_safe.unsqueeze(1), (eligs.v_k_init[b_arange, prev_k_safe] | has_prev_k).unsqueeze(1))

    base_surp = (cur_eff_fvu - eligs.pest) / (eligs.pest + 0.05)
    td_surp = td_err / (v_prev + 0.05)
    surprise = 0.5 * base_surp + 0.5 * td_surp
    if lp_mean is not None and lp_coef > 0.0:
        surprise = surprise - lp_coef * torch.clamp(lp_mean, -1.0, 1.0)
    y = torch.where(has_prev_k, torch.clamp(0.25 * surprise, -2.0, 2.0), 0.0)

    new_pest = torch.where(is_s1, cur_eff_fvu, torch.where(can_upd, 0.90 * eligs.pest + 0.10 * cur_eff_fvu, eligs.pest))
    eligs.pest.copy_(torch.where(act, new_pest, eligs.pest))
    eligs.maze_step.copy_(torch.where(act, ms + 1, ms))

    # 4. Per-Cluster Persistent Cov(last_v, y | prev_k) -> R^2_k
    n_k_prev = eligs.n_k[b_arange, prev_k_safe]
    alpha_k = torch.clamp(1.0 / (n_k_prev + 1.0), min=0.03)
    y_m_prev = eligs.y_mean_k[b_arange, prev_k_safe]
    y_v_prev = eligs.y_var_k[b_arange, prev_k_safe]
    dy_k = y - y_m_prev

    eligs.y_mean_k.scatter_(1, prev_k_safe.unsqueeze(1), torch.where(has_prev_k, (1.0 - alpha_k) * y_m_prev + alpha_k * y, y_m_prev).unsqueeze(1))
    eligs.y_var_k.scatter_(1, prev_k_safe.unsqueeze(1), torch.where(has_prev_k, (1.0 - alpha_k) * y_v_prev + alpha_k * dy_k.square(), y_v_prev).unsqueeze(1))
    eligs.n_k.scatter_(1, prev_k_safe.unsqueeze(1), torch.where(has_prev_k, n_k_prev + 1.0, n_k_prev).unsqueeze(1))

    ak_2d = alpha_k.unsqueeze(1)
    upd_k2 = has_prev_k.unsqueeze(1)
    vm_prev = eligs.v_mean_k[b_arange, prev_k_safe]
    vv_prev = eligs.v_var_k[b_arange, prev_k_safe]
    cov_prev = eligs.cov_vy_k[b_arange, prev_k_safe]
    dv_k = eligs.last_v - vm_prev

    vm_new = torch.where(upd_k2, (1.0 - ak_2d) * vm_prev + ak_2d * eligs.last_v, vm_prev)
    vv_new = torch.where(upd_k2, (1.0 - ak_2d) * vv_prev + ak_2d * dv_k.square(), vv_prev)
    cov_new = torch.where(upd_k2, (1.0 - ak_2d) * cov_prev + ak_2d * (dv_k * dy_k.unsqueeze(1)), cov_prev)

    pk_idx3 = prev_k_safe.view(B, 1, 1).expand(B, 1, 4)
    eligs.v_mean_k.scatter_(1, pk_idx3, vm_new.unsqueeze(1))
    eligs.v_var_k.scatter_(1, pk_idx3, vv_new.unsqueeze(1))
    eligs.cov_vy_k.scatter_(1, pk_idx3, cov_new.unsqueeze(1))

    # Read R^2 for CURRENT cluster k_idx to guide current motor projection via nm
    cov_cur = eligs.cov_vy_k[b_arange, k_idx]
    vv_cur = eligs.v_var_k[b_arange, k_idx]
    yv_cur = eligs.y_var_k[b_arange, k_idx].unsqueeze(1)
    nk_cur = eligs.n_k[b_arange, k_idx]

    r_k = torch.clamp(cov_cur / torch.sqrt(vv_cur * yv_cur + 1e-8), -1.0, 1.0)
    shrink = (nk_cur / (nk_cur + r2_shrink_n0)).unsqueeze(1)
    r2_k = (r_k * r_k) * shrink
    r2_peak = r2_k.amax(dim=-1)
    eligs.last_r2.copy_(torch.where(has_prev_k, r2_k.mean(dim=-1), eligs.last_r2))
    eligs.last_peak_r2.copy_(torch.where(has_prev_k, r2_peak, eligs.last_peak_r2))

    # Blend immediate dual-timescale trace gradient + per-motif R^2 action direction
    g_inst = rms_norm_delta(y.view(B, 1, 1) * eligs.m_eff(), floor=1e-3)
    g_corr = rms_norm_delta(nm.unsqueeze(-1) * (torch.sign(r_k) * r2_k).unsqueeze(1), floor=1e-3)
    r2_mix = torch.clamp(nk_cur / 32.0, 0.0, 0.65).view(B, 1, 1)
    g_blend = (1.0 - r2_mix) * g_inst + r2_mix * g_corr

    gate = torch.clamp(0.35 + 0.65 * torch.sqrt(r2_peak.clamp(min=0.0)), 0.35, 1.0)
    sig_gate = torch.where(has_prev_k, gate, 0.0).view(B, 1, 1)
    apply_maze_motor_update(raw_m, None, sig_gate, g_blend, torch.where(has_prev_k, m_lr, 0.0), pre_normalized=True)


def _push_tracker_history(tracker: MultiBotStabilityTracker, b_id: int, g_idx: torch.Tensor, scores: torch.Tensor):
    if g_idx.numel() == 0:
        return
    ptr = tracker.hist_ptr[b_id, g_idx]
    tracker.score_hist[b_id, g_idx, ptr] = scores
    tracker.hist_ptr[b_id, g_idx] = (ptr + 1) % tracker.window_len
    tracker.hist_cnt[b_id, g_idx] = torch.clamp(tracker.hist_cnt[b_id, g_idx] + 1, max=tracker.window_len)


def evolve_hp_population(hp_bank: HyperParamBank, raw_m: SplitMazeNodeNet, tracker: UnbiasedStabilityTracker,
                         eligs: MazeEligBuffers, agent_bufs: AgentBuffers, agent_noise: torch.Tensor,
                         env: "MazeEnvTensor", prev_tgt: torch.Tensor,
                         accum_losses, accum_fvu, accum_thinks, accum_peak_r2, loss_steps, fvu_steps,
                         cull_frac: float = 0.25, mut_scale: float = 0.15):
    """
    Population-Based Training over HP configs (never copying weights across agents):
    Bottom `cull_frac` worst HPs are replaced with mutated top-`cull_frac` HPs and
    given completely fresh random weights across all 8 independent agents.
    """
    G = raw_m.G
    if G < 8:
        return None
    _, ov = tracker.get_overall_best_hp(allow_immature=True)
    if ov is None:
        return None

    agg_rank = ov["agg_rank"].clone()
    has_data = (tracker.games.sum(dim=0) > 0).any(dim=-1)
    if has_data.sum().item() < max(4, G // 2):
        return None

    n_swap = max(1, int(G * cull_frac))
    # Keep HP#000 protected as baseline anchor
    rank_for_cull = agg_rank.clone()
    rank_for_cull[0] = 1e9
    bad_hps = torch.topk(rank_for_cull, k=n_swap, largest=False).indices
    elite_hps = torch.topk(agg_rank, k=n_swap, largest=True).indices
    src_hps = elite_hps[torch.randint(0, n_swap, (n_swap,), device=agg_rank.device)]

    for spec in HP_SPECS:
        name, lo, hi, mode = spec[0], spec[1], spec[2], spec[3]
        buf = getattr(hp_bank, name)
        src_vals = buf[src_hps].float()
        if mode == "log":
            log_lo, log_hi = math.log(float(lo)), math.log(float(hi))
            mut = torch.exp(torch.clamp(torch.log(src_vals.clamp(min=1e-12)) + torch.randn_like(src_vals) * mut_scale * (log_hi - log_lo), log_lo, log_hi))
            buf[bad_hps] = mut.to(buf.dtype)
        elif mode == "int":
            span = max(1.0, float(hi - lo))
            mut = torch.round(src_vals + torch.randn_like(src_vals) * mut_scale * span).clamp(lo, hi)
            buf[bad_hps] = mut.to(buf.dtype)
        else:
            mut = (src_vals + torch.randn_like(src_vals) * mut_scale * float(hi - lo)).clamp(lo, hi)
            buf[bad_hps] = mut.to(buf.dtype)

    bad_hp_mask = torch.zeros(G, dtype=torch.bool, device=agg_rank.device)
    bad_hp_mask[bad_hps] = True
    slot_mask = bad_hp_mask[raw_m.hp_ids]
    slot_idx = torch.nonzero(slot_mask, as_tuple=True)[0]

    raw_m.reinit_slots(slot_idx)
    tracker.reset_hps(bad_hps)
    eligs.reset_hps_(slot_mask)
    fresh_bufs = raw_m.init_states(raw_m.B)
    agent_bufs.masked_copy_from_(fresh_bufs, slot_mask)
    agent_noise[slot_mask] = hp_bank.noise_cap[raw_m.hp_ids[slot_mask]] * 0.55
    env.reset(mask=slot_mask)
    prev_tgt[:, slot_mask, :] = 0.0
    accum_losses[slot_mask] = 0.0
    accum_fvu[slot_mask] = 0.0
    accum_thinks[slot_mask] = 0.0
    accum_peak_r2[slot_mask] = 0.0
    loss_steps[slot_mask] = 0.0
    fvu_steps[slot_mask] = 0.0
    return bad_hps, elite_hps


# ==========================================
# 4. CHECKPOINTING
# ==========================================
def resolve_checkpoint_path(resume_arg: str) -> str | None:
    if not resume_arg:
        return None
    if resume_arg.lower() == "latest":
        ckpt_files = glob.glob(os.path.join("out", "maze_ckpt(*).pt"))
        return max(ckpt_files, key=lambda p: int(re.search(r"maze_ckpt\((\d+)\)\.pt", p).group(1))) if ckpt_files else None
    if resume_arg.lower() == "champion":
        p = os.path.join("out", "maze_champion.pt")
        return p if os.path.exists(p) else None
    return resume_arg


def save_checkpoint(path, batch_idx, completed_goals, model, tracker, agent_noise, bufs: AgentBuffers,
                    zipf_bank: ZipfMotifBank | None = None, **extra):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "batch_idx": batch_idx,
        "completed_goals": completed_goals,
        "model_state_dict": model.state_dict(),
        "tracker_state_dict": tracker.state_dict(),
        "agent_noise": agent_noise.cpu(),
        "agent_state": bufs.s.cpu(),
        "agent_output": bufs.o.cpu(),
        "agent_error": bufs.e.cpu(),
        "agent_lp": bufs.l.cpu(),
        **extra,
    }
    if zipf_bank is not None:
        payload["zipf_bank"] = zipf_bank.state_dict()
    torch.save(payload, path)


def load_checkpoint(model, tracker, resume_path, agent_noise, bufs: AgentBuffers,
                    zipf_bank: ZipfMotifBank | None, device):
    resolved = resolve_checkpoint_path(resume_path)
    if not resolved or not os.path.exists(resolved):
        print(f"[Resume] Checkpoint '{resume_path}' not found. Starting fresh maze sweep.")
        return 0, 1
    ckpt = torch.load(resolved, map_location=device, weights_only=False)
    raw_m = unwrap_model(model)
    if "model_state_dict" in ckpt:
        raw_m.load_state_dict(clean_state_dict(ckpt["model_state_dict"]), strict=False)
        raw_m.sync_fp16_weights()
    if "tracker_state_dict" in ckpt and tracker is not None:
        for k, v in ckpt["tracker_state_dict"].items():
            cur = getattr(tracker, k, None)
            if isinstance(cur, torch.Tensor) and isinstance(v, torch.Tensor) and cur.shape == v.shape:
                cur.copy_(v.to(device))
    if zipf_bank is not None and "zipf_bank" in ckpt:
        zipf_bank.load_state_dict(ckpt["zipf_bank"])
    for key, target in [
        ("agent_noise", agent_noise),
        ("agent_state", bufs.s),
        ("agent_output", bufs.o),
        ("agent_error", bufs.e),
        ("agent_lp", bufs.l),
    ]:
        if key in ckpt and ckpt[key] is not None and ckpt[key].shape == target.shape:
            target.copy_(ckpt[key].to(device))
    cg = ckpt.get("completed_goals", ckpt.get("completed_episodes", 0))
    print(f"[Resumed] {resolved} | Goals: {cg:,} | Batch: {ckpt.get('batch_idx', 1)}")
    return cg, ckpt.get("batch_idx", 1)


# ==========================================
# 5. HELD-OUT DUST-ACTIVE MEDOID VERIFICATION
# ==========================================
def run_stable_champion_verification(model, tracker: MultiBotStabilityTracker, hp_bank: HyperParamBank,
                                     bufs: AgentBuffers, agent_noise: torch.Tensor,
                                     zipf_bank: ZipfMotifBank,
                                     top_hps=4, verify_episodes=1024, thinking_steps=12,
                                     verify_max_steps=200, fast_steps=40, maze_size=10,
                                     hunger_rate=0.025, dust_grad_clip=1.0, motor_lr_scale=8.0,
                                     act_noise_mult=8.0, zero_reward=False, device="cuda"):
    raw_m = unwrap_model(model)
    _, ov = tracker.get_overall_best_hp(allow_immature=True)
    top_hp_list = torch.topk(ov["agg_rank"], k=min(top_hps, raw_m.G)).indices.tolist() if ov is not None else list(range(min(top_hps, raw_m.G)))
    if 0 not in top_hp_list:
        top_hp_list.append(0)

    m0 = tracker._compute_bot_metrics(0)
    cand_list, cand_hp_map = [], []
    for g in top_hp_list:
        start = g * raw_m.K
        feats = torch.stack([tracker.ema_s[0, g], tracker.ema_plies[0, g] / 100.0], dim=-1)
        med_feat = feats[m0["medoid_k"][g]].unsqueeze(0)
        dist_to_med = torch.norm(feats - med_feat, dim=-1)
        for loc in torch.topk(dist_to_med, k=min(4, raw_m.K), largest=False).indices.tolist():
            if len(cand_list) < raw_m.B:
                cand_list.append(start + loc)
                cand_hp_map.append(g)

    C = len(cand_list)
    n_rep = max(1, raw_m.B // C)
    used_B = C * n_rep
    pad_B = raw_m.B - used_B
    num_rounds = max(1, math.ceil(verify_episodes / used_B))
    total_eval_eps = used_B * num_rounds

    cand_idx_t = torch.cat([
        torch.tensor(cand_list, device=device).repeat_interleave(n_rep),
        torch.full((pad_B,), cand_list[0], dtype=torch.long, device=device),
    ])
    cand_idx_cpu = cand_idx_t.cpu()

    print(f"\n---> Running DUST-Active Held-Out Verification ({len(top_hp_list)} HPs -> {C} Medoid Agents -> {total_eval_eps} Fresh Mazes, weights discarded after)...")

    saved_hp_ids = raw_m.hp_ids.clone()
    saved_w1 = raw_m.w1.weight.data.cpu().clone()
    saved_rx = raw_m.router.w_rx.data.cpu().clone()
    saved_tx = raw_m.router.w_tx.data.cpu().clone()
    saved_sw = raw_m.sensory_weight.data.cpu().clone()
    saved_mp = raw_m.motor_proj.data.cpu().clone()

    fast_sum = torch.zeros(C, device=device)
    solved_sum = torch.zeros(C, device=device)
    steps_sum = torch.zeros(C, device=device)
    thk_sum = torch.zeros(C, device=device)

    env = MazeEnvTensor(raw_m.B, size=maze_size, hunger_rate=hunger_rate, device=device)
    all_true = torch.ones(raw_m.B, dtype=torch.bool, device=device)

    try:
        raw_m.hp_ids.copy_(saved_hp_ids[cand_idx_t])
        eval_m_lr = hp_bank.motor_dust_lr[raw_m.hp_ids] * motor_lr_scale

        for r_idx in range(num_rounds):
            raw_m.w1.weight.data.copy_(saved_w1[cand_idx_cpu].to(device))
            raw_m.router.w_rx.data.copy_(saved_rx[cand_idx_cpu].to(device))
            raw_m.router.w_tx.data.copy_(saved_tx[cand_idx_cpu].to(device))
            raw_m.sensory_weight.data.copy_(saved_sw[cand_idx_cpu].to(device))
            raw_m.motor_proj.data.copy_(saved_mp[cand_idx_cpu].to(device))
            raw_m.sync_fp16_weights()

            eval_bufs = bufs.slice(cand_idx_t).clone()
            eval_noise = agent_noise[cand_idx_t].clone()
            eval_eligs = MazeEligBuffers.zeros(raw_m.B, raw_m.N, raw_m.D, raw_m.motor_dim, 4, zipf_bank.k_max, device)

            modes = (torch.arange(raw_m.B, device=device) + r_idx) % len(MAZE_REGIMES)
            env.set_regimes(modes)
            env.reset()

            dones = torch.zeros(raw_m.B, dtype=torch.bool, device=device)
            fin_steps = torch.full((raw_m.B,), float(verify_max_steps), device=device)
            think_acc = torch.zeros(raw_m.B, device=device)
            think_cnt = torch.zeros(raw_m.B, device=device)

            for _ in range(verify_max_steps):
                if dones.all():
                    break
                active = ~dones
                s_in, th = env.get_obs(eval_noise)
                k_idx, d_sq, rar, _, _ = zipf_bank.predict(s_in, update_bank=False)
                lat = raw_m.project_sensory(s_in)

                _, ns, no, ne, nl, _, s_traj, tc, raw_mse, cur_tgt, _ = model(
                    s_in, th, eval_bufs.s, eval_bufs.o, eval_bufs.e, eval_bufs.l,
                    agent_idx=None, thinking_steps=thinking_steps, precomputed_latents=lat
                )
                eval_bufs = AgentBuffers.where(active, AgentBuffers(ns, no, ne, nl), eval_bufs)
                think_acc += tc.float() * active.float()
                think_cnt += active.float()

                nm, _, _ = raw_m._project_maze_motor(ns)
                maybe_apply_maze_motor_surprise(
                    raw_m, raw_mse, cur_tgt, nm, th, k_idx, d_sq, eval_eligs, eval_m_lr,
                    lp_mean=nl.mean(dim=0), active_mask=active
                )
                acts, _, nm, v = raw_m.sample_perturbed_motor_actions(
                    ns, eval_noise, th, revisit_pen=eval_eligs.last_revisit,
                    zipf_rarity=rar, act_noise_mult=act_noise_mult
                )
                eval_eligs.update_(nm, v, k_idx, rar, active_mask=active)

                goal_hit = env.step(acts)
                nc26.PLY_STEP_COUNTER += 2
                dust_update_ply_full(
                    model, s_in, lat, th, s_traj, ne, nl,
                    dust_active_mask=active, sw_active_mask=active,
                    dust_grad_clip=dust_grad_clip
                )

                newly_done = active & goal_hit
                if newly_done.any():
                    if not zero_reward:
                        gi = torch.where(newly_done)[0]
                        apply_maze_motor_update(
                            raw_m, gi, torch.full((gi.numel(), 1, 1), -1.0, device=device),
                            eval_eligs.m_eff()[gi], eval_m_lr[gi]
                        )
                        nd_winners = torch.zeros(raw_m.B, dtype=torch.int8, device=device)
                        nd_winners[newly_done] = torch.where(env.steps[newly_done] <= fast_steps, 1, 3).to(torch.int8)
                        update_agent_somatic_noise(
                            eval_noise, newly_done, nd_winners,
                            torch.zeros(raw_m.B, dtype=torch.bool, device=device),
                            all_true, hp_bank.noise_cap, raw_m.hp_ids
                        )

                    dones |= newly_done
                    fin_steps = torch.where(newly_done, env.steps.float(), fin_steps)

            solved_sum += dones[:used_B].float().view(C, n_rep).sum(dim=1)
            fast_sum += (dones[:used_B] & (fin_steps[:used_B] <= fast_steps)).float().view(C, n_rep).sum(dim=1)
            steps_sum += fin_steps[:used_B].view(C, n_rep).sum(dim=1)
            thk_sum += (think_acc / think_cnt.clamp(min=1.0))[:used_B].view(C, n_rep).sum(dim=1)
    finally:
        raw_m.hp_ids.copy_(saved_hp_ids)
        raw_m.w1.weight.data.copy_(saved_w1.to(device))
        raw_m.router.w_rx.data.copy_(saved_rx.to(device))
        raw_m.router.w_tx.data.copy_(saved_tx.to(device))
        raw_m.sensory_weight.data.copy_(saved_sw.to(device))
        raw_m.motor_proj.data.copy_(saved_mp.to(device))
        raw_m.sync_fp16_weights()

    denom = float(n_rep * num_rounds)
    fast_2d, solved_2d, steps_2d, thk_2d = fast_sum / denom, solved_sum / denom, steps_sum / denom, thk_sum / denom

    print(f"  --- Held-Out Medoid Consistency per Top HP (Active DUST | <= {verify_max_steps} steps) ---")
    hp_verified_score = {}
    for g in top_hp_list:
        mask_g = torch.tensor([hp == g for hp in cand_hp_map], dtype=torch.bool, device=device)
        if not mask_g.any():
            continue
        f_g, sv_g, s_g, t_g = fast_2d[mask_g], solved_2d[mask_g], steps_2d[mask_g], thk_2d[mask_g]
        mean_f, std_f = f_g.mean().item(), f_g.std(unbiased=False).item()
        mean_s = s_g.mean().item()
        hp_verified_score[g] = (mean_f / (1.0 + std_f)) + 0.1 * sv_g.mean().item() - 0.001 * mean_s

        tag = " (Base)" if g == 0 else ""
        print(
            f"  [HP#{g:03d}{tag}] <={fast_steps}st: {mean_f*100:5.1f}% ± {std_f*100:4.1f}% | "
            f"Solved: {sv_g.mean().item()*100:5.1f}% | Steps: {mean_s:5.1f} | "
            f"Thk: {t_g.mean().item():4.1f} | {hp_bank.format_short(g, HP_SHORT_KEYS)}"
        )

    best_hp = max(hp_verified_score, key=hp_verified_score.get)
    best_hp_slots = [i for i, hp in enumerate(cand_hp_map) if hp == best_hp]
    champ_local = max(best_hp_slots, key=lambda li: (fast_2d[li].item(), -steps_2d[li].item()))
    champ_slot = cand_list[champ_local]

    print(f"\n[Verification Complete] ★ Verified Champion: Slot #{champ_slot} (HP#{best_hp:03d}) ★ | "
          f"<={fast_steps}st: {fast_2d[champ_local].item()*100:5.1f}% | Solved: {solved_2d[champ_local].item()*100:5.1f}% | Steps: {steps_2d[champ_local].item():5.1f}")
    print(f"[Stable HP#{best_hp:03d} FULL CONFIG] {hp_bank.get_dict(best_hp)}\n")

    return {
        "slot_id": champ_slot,
        "hp_id": best_hp,
        "hp_config": hp_bank.get_dict(best_hp),
        "verified_score": hp_verified_score[best_hp],
        "state": bufs.s[:, champ_slot:champ_slot+1, :].clone(),
        "output": bufs.o[:, champ_slot:champ_slot+1, :].clone(),
        "error_ema": bufs.e[:, champ_slot:champ_slot+1].clone(),
        "lp_ema": bufs.l[:, champ_slot:champ_slot+1].clone(),
    }


# ==========================================
# 6. LIFELONG SWEEP + PBT EVOLUTION LOOP
# ==========================================
def run_maze_experiment(args):
    assert args.batch_size % args.agents_per_hp == 0, "--batch_size must be divisible by --agents_per_hp"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    random.seed(args.hp_seed)
    torch.manual_seed(args.hp_seed)

    B = args.batch_size
    num_hps = B // args.agents_per_hp
    regime_names = [r[0] for r in MAZE_REGIMES]
    num_regimes = len(MAZE_REGIMES)

    hp_bank = HyperParamBank(HP_SPECS, num_hps=num_hps, seed=args.hp_seed, device=device)
    model = SplitMazeNodeNet(
        batch_size=B, agents_per_hp=args.agents_per_hp, hp_bank=hp_bank,
        num_nodes=args.num_nodes, dim=args.dim, input_dim=args.input_dim, num_actions=4,
        min_thinking_steps=args.min_thinking_steps, settled_patience=args.settled_patience,
        crust_min_ratio=args.crust_min_ratio, device=device,
    ).to(device)

    if args.compile:
        model.enable_step_compile()

    tracker = UnbiasedStabilityTracker(
        bot_names=regime_names, num_hps=num_hps, agents_per_hp=args.agents_per_hp,
        ema_alpha=args.ema_alpha, window_len=args.var_window, var_penalty=args.stability_var_penalty,
        min_games_per_agent=args.min_episodes_per_agent, device=device,
    )

    zipf_bank = ZipfMotifBank(
        dim=args.zipf_obs_dim, device=device, k_init=args.zipf_k_init, k_max=args.zipf_k_max,
        buf_size=args.zipf_buf_size, reproj_interval=args.zipf_reproj_interval,
    )

    env = MazeEnvTensor(B, size=args.maze_size, hunger_rate=args.hunger_rate, device=device)
    match_modes = torch.arange(B, dtype=torch.long, device=device) % num_regimes
    env.set_regimes(match_modes)
    env.reset()

    agent_bufs = model.init_states(B)
    agent_noise = hp_bank.noise_cap[model.hp_ids] * 0.55
    completed_goals, batch_idx = (
        load_checkpoint(model, tracker, args.resume, agent_noise, agent_bufs, zipf_bank, device)
        if args.resume else (0, 1)
    )

    eligs = MazeEligBuffers.zeros(B, args.num_nodes, args.dim, model.motor_dim, 4, args.zipf_k_max, device)
    prev_tgt = torch.zeros((args.num_nodes, B, args.dim), device=device)

    accum_losses = torch.zeros(B, device=device)
    accum_fvu = torch.zeros(B, device=device)
    accum_thinks = torch.zeros(B, device=device)
    accum_peak_r2 = torch.zeros(B, device=device)
    loss_steps = torch.zeros(B, device=device)
    fvu_steps = torch.zeros(B, device=device)

    batch_start = time.time()
    batch_ep_cnt = 0
    batch_goal_cnt = 0
    batch_starve_cnt = 0
    batch_fast_wins = 0
    batch_steps_sum = 0.0
    batch_loss_sum = 0.0
    batch_think_sum = 0.0
    batch_fvu_sum = 0.0
    batch_r2_sum = 0.0
    batch_fvu_cnt = 0
    env_step_cnt = 0

    print("=" * 100)
    print(" MAZENODE 7: SEAMLESS SWEEP + PER-CLUSTER R^2 + PBT EVOLUTION (FRESH-WEIGHT VERIFIED)")
    print(f" Batch: {B} ({num_hps} HPs x {args.agents_per_hp} agents/HP) | Target Goals: {args.total_goals:,} | MaxThink: {args.thinking_steps} | HungerRate: {args.hunger_rate} | Starve: {args.starve_steps}st | ZeroReward: {args.zero_reward}")
    print(f" MotorLRScale: {args.motor_lr_scale}x | ActNoiseMult: {args.act_noise_mult}x | EvoInterval: {args.evo_interval}b (cull={args.evo_cull_frac:.0%})")
    print(f" ZipfBank(spatial[:{args.zipf_obs_dim}]): K={args.zipf_k_init}->{args.zipf_k_max} (Buf={args.zipf_buf_size}) | Regimes: {regime_names}")
    print("=" * 100)

    raw_m = unwrap_model(model)
    m_lr = hp_bank.motor_dust_lr[raw_m.hp_ids] * args.motor_lr_scale
    all_true = torch.ones(B, dtype=torch.bool, device=device)

    if not args.eval_only:
        while completed_goals < args.total_goals:
            env_step_cnt += 1
            s_in, th = env.get_obs(agent_noise)
            k_idx, d_sq, rar, parent_idx, old_to_new = zipf_bank.predict(s_in, update_bank=True)
            eligs.remap_clusters_(parent_idx, old_to_new)

            lat = raw_m.project_sensory(s_in)
            cur_loss, ns, no, ne, nl, _, s_traj, tc, raw_mse, cur_tgt, _ = model(
                s_in, th, agent_bufs.s, agent_bufs.o, agent_bufs.e, agent_bufs.l,
                agent_idx=None, thinking_steps=args.thinking_steps, precomputed_latents=lat
            )
            agent_bufs = AgentBuffers(ns, no, ne, nl)

            nm_cur, _, _ = raw_m._project_maze_motor(ns)
            maybe_apply_maze_motor_surprise(
                raw_m, raw_mse, cur_tgt, nm_cur, th, k_idx, d_sq, eligs, m_lr, lp_mean=nl.mean(dim=0)
            )
            actions, _, nm, v = raw_m.sample_perturbed_motor_actions(
                ns, agent_noise, th, revisit_pen=eligs.last_revisit,
                zipf_rarity=rar, act_noise_mult=args.act_noise_mult
            )
            eligs.update_(nm, v, k_idx, rar)

            has_prev_f = (loss_steps > 0).float()
            tgt_delta = (cur_tgt - prev_tgt).square().mean(dim=(0, 2)) + 1e-6
            accum_fvu += torch.clamp(raw_mse / tgt_delta, max=10.0) * has_prev_f
            fvu_steps += has_prev_f
            prev_tgt.copy_(cur_tgt)
            accum_losses += cur_loss.detach()
            accum_thinks += tc.float()
            accum_peak_r2 += eligs.last_peak_r2
            loss_steps += 1.0

            goal_mask = env.step(actions)
            nc26.PLY_STEP_COUNTER += 2
            dust_update_ply_full(
                model, s_in, lat, th, s_traj, ne, nl,
                dust_active_mask=all_true, sw_active_mask=all_true,
                dust_grad_clip=args.dust_grad_clip
            )

            starved_mask = (~goal_mask) & (env.steps >= args.starve_steps) if args.starve_steps > 0 else torch.zeros_like(goal_mask)
            done_mask = goal_mask | starved_mask

            if done_mask.any():
                fin_i = torch.where(done_mask)[0]
                is_goal_fin = goal_mask[fin_i]
                is_starve_fin = starved_mask[fin_i]

                fin_steps = env.steps[fin_i]
                won = is_goal_fin & (fin_steps <= args.fast_steps)
                drew = is_goal_fin & (fin_steps > args.fast_steps) & (fin_steps <= args.ok_steps)
                lost = (~is_goal_fin) | (fin_steps > args.ok_steps)

                if not args.zero_reward:
                    term_sig = torch.where(is_goal_fin, -1.0, 0.5).view(-1, 1, 1)
                    apply_maze_motor_update(raw_m, fin_i, term_sig, eligs.m_eff()[fin_i], m_lr[fin_i])
                    fin_winners = torch.zeros(B, dtype=torch.int8, device=device)
                    fin_winners[fin_i] = torch.where(won, 1, torch.where(lost, 2, 3)).to(torch.int8)
                    update_agent_somatic_noise(
                        agent_noise, done_mask, fin_winners,
                        torch.zeros(B, dtype=torch.bool, device=device),
                        all_true, hp_bank.noise_cap, raw_m.hp_ids
                    )

                fin_modes = match_modes[fin_i]
                steps_fin_f = torch.clamp(loss_steps[fin_i], min=1.0)
                fin_thinks = accum_thinks[fin_i] / steps_fin_f
                tracker.record_think(fin_i, fin_thinks)

                fin_fvu_mask = fvu_steps[fin_i] > 0
                if fin_fvu_mask.any():
                    f_idx = fin_i[fin_fvu_mask]
                    fin_fvu = accum_fvu[f_idx] / fvu_steps[f_idx]
                    tracker.record_fvu(f_idx, fin_fvu)
                    batch_fvu_sum += fin_fvu.sum().item()
                    batch_fvu_cnt += fin_fvu.numel()

                for r_id in range(num_regimes):
                    rm = (fin_modes == r_id)
                    if not rm.any():
                        continue
                    r_idx = fin_i[rm]
                    tracker.record_games(r_id, r_idx, won[rm], drew[rm], lost[rm], fin_steps[rm])

                    g_r = r_idx // args.agents_per_hp
                    s_r = won[rm].float() + 0.5 * drew[rm].float()
                    uniq_g, inv_g = torch.unique(g_r, return_inverse=True)
                    g_sum = torch.zeros(uniq_g.shape[0], device=device).scatter_add_(0, inv_g, s_r)
                    g_cnt = torch.zeros(uniq_g.shape[0], device=device).scatter_add_(0, inv_g, torch.ones_like(s_r))
                    _push_tracker_history(tracker, r_id, uniq_g, g_sum / g_cnt)

                batch_ep_cnt += fin_i.numel()
                batch_goal_cnt += int(is_goal_fin.sum().item())
                batch_starve_cnt += int(is_starve_fin.sum().item())
                batch_fast_wins += int(won.sum().item())
                batch_steps_sum += float(fin_steps.sum().item())
                batch_loss_sum += float((accum_losses[fin_i] / steps_fin_f).sum().item())
                batch_think_sum += float(fin_thinks.sum().item())
                batch_r2_sum += float((accum_peak_r2[fin_i] / steps_fin_f).sum().item())

                prev_completed = completed_goals
                completed_goals += int(is_goal_fin.sum().item())

                # Reset finished mazes (state buffers & persistent Zipf V_k / R^2 remain intact)
                match_modes[done_mask] = (match_modes[done_mask] + 1) % num_regimes
                env.set_regimes(match_modes, mask=done_mask)
                env.reset(mask=done_mask)
                prev_tgt[:, done_mask, :] = 0.0
                eligs.reset_maze_(done_mask)
                accum_losses[done_mask] = 0.0
                accum_fvu[done_mask] = 0.0
                accum_thinks[done_mask] = 0.0
                accum_peak_r2[done_mask] = 0.0
                loss_steps[done_mask] = 0.0
                fvu_steps[done_mask] = 0.0

                if (completed_goals // B > prev_completed // B) or completed_goals >= args.total_goals:
                    dt = time.time() - batch_start
                    n_ep = max(1, batch_ep_cnt)
                    k_live = zipf_bank.M.shape[0] if zipf_bank.M is not None else 0
                    print(
                        f"[BATCH {batch_idx:03d} | Goals: {completed_goals:06d}/{args.total_goals:,}] "
                        f"{batch_goal_cnt / max(1e-3, dt):5.1f} goal/s | <={args.fast_steps}st: {(batch_fast_wins / n_ep) * 100:5.1f}% | "
                        f"Starve: {(batch_starve_cnt / n_ep) * 100:4.1f}% | AvgSt: {batch_steps_sum / n_ep:5.1f} | "
                        f"Hunger: {env.hunger.mean().item():.2f} | Think: {batch_think_sum / n_ep:4.1f}/{args.thinking_steps} | "
                        f"Loss: {batch_loss_sum / n_ep:.4f} | FVU: {batch_fvu_sum / max(1, batch_fvu_cnt):.3f} | "
                        f"PeakR2: {batch_r2_sum / n_ep:.3f} | K_zipf: {k_live:3d} | Stress: {agent_noise.mean().item():.4f}"
                    )
                    batch_ep_cnt = batch_goal_cnt = batch_starve_cnt = batch_fast_wins = 0
                    batch_steps_sum = batch_loss_sum = batch_think_sum = batch_fvu_sum = batch_r2_sum = 0.0
                    batch_fvu_cnt = 0

                    tracker.print_leaderboard(hp_bank, print_full_best=(batch_idx % args.ckpt_interval == 0))

                    if args.evo_interval > 0 and batch_idx >= args.evo_start_batch and (batch_idx % args.evo_interval == 0):
                        evo_res = evolve_hp_population(
                            hp_bank, raw_m, tracker, eligs, agent_bufs, agent_noise, env, prev_tgt,
                            accum_losses, accum_fvu, accum_thinks, accum_peak_r2, loss_steps, fvu_steps,
                            cull_frac=args.evo_cull_frac, mut_scale=args.evo_mut_scale,
                        )
                        if evo_res is not None:
                            bad_hps, elite_hps = evo_res
                            m_lr = hp_bank.motor_dust_lr[raw_m.hp_ids] * args.motor_lr_scale
                            print(f"  [PBT Evolution] Replaced {bad_hps.numel()} worst HPs with mutated elites (fresh weights) | Top Elites: {elite_hps[:4].tolist()}")

                    if batch_idx % args.ckpt_interval == 0:
                        save_file = os.path.join("out", f"maze_ckpt({batch_idx}).pt")
                        best_hp, _ = tracker.get_overall_best_hp(allow_immature=True)
                        save_checkpoint(
                            save_file, batch_idx + 1, completed_goals, model, tracker,
                            agent_noise, agent_bufs, zipf_bank=zipf_bank,
                            best_hp_id=best_hp, best_hp_config=hp_bank.get_dict(best_hp)
                        )
                        print(f"  [Checkpoint Saved] -> {save_file}")

                    batch_idx += 1
                    batch_start = time.time()

            if env_step_cnt % 50 == 0:
                k_live = zipf_bank.M.shape[0] if zipf_bank.M is not None else 0
                print(
                    f"  [Step {env_step_cnt:05d} | Goals: {completed_goals:06d}] "
                    f"ActiveStepsMean: {env.steps.float().mean().item():5.1f} | "
                    f"Hunger: {env.hunger.mean().item():.2f} | Loss: {cur_loss.mean().item():.4f} | "
                    f"PeakR2: {eligs.last_peak_r2.mean().item():.3f} | Revisit: {eligs.last_revisit.mean().item():.2f} | "
                    f"K_zipf: {k_live:3d} | Think: {tc.float().mean().item():4.1f}/{args.thinking_steps}"
                )

    champion = run_stable_champion_verification(
        model, tracker, hp_bank, agent_bufs, agent_noise, zipf_bank,
        top_hps=args.top_hps_verify, verify_episodes=args.verify_episodes,
        thinking_steps=args.thinking_steps, verify_max_steps=args.verify_max_steps,
        fast_steps=args.fast_steps, maze_size=args.maze_size, hunger_rate=args.hunger_rate,
        dust_grad_clip=args.dust_grad_clip, motor_lr_scale=args.motor_lr_scale,
        act_noise_mult=args.act_noise_mult, zero_reward=args.zero_reward, device=device,
    )

    champ_file = os.path.join("out", "maze_champion.pt")
    save_checkpoint(
        champ_file, batch_idx, completed_goals, model, tracker,
        agent_noise, agent_bufs, zipf_bank=zipf_bank, champion=champion
    )
    print(f"[Champion Checkpoint Saved] -> {champ_file} (Completed Goals: {completed_goals:,})")


# ==========================================
# 7. ARGPARSE CONFIGURATION
# ==========================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MazeNode 7: Seamless Split-Weight Sweep + Per-Cluster R^2 + PBT")

    parser.add_argument("--total_goals", type=int, default=32768)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--agents_per_hp", type=int, default=8)
    parser.add_argument("--hp_seed", type=int, default=2026)
    parser.add_argument("--maze_size", type=int, default=10)
    parser.add_argument("--fast_steps", type=int, default=40, help="Measurement bracket for Trim W")
    parser.add_argument("--ok_steps", type=int, default=80, help="Measurement bracket for Trim D")
    parser.add_argument("--starve_steps", type=int, default=120, help="Starvation life cap per maze (0=disabled)")
    parser.add_argument("--verify_max_steps", type=int, default=200)
    parser.add_argument("--hunger_rate", type=float, default=0.025)
    parser.add_argument("--motor_lr_scale", type=float, default=8.0)
    parser.add_argument("--act_noise_mult", type=float, default=8.0)
    parser.add_argument("--zero_reward", action="store_true")
    parser.add_argument("--thinking_steps", type=int, default=12)
    parser.add_argument("--min_thinking_steps", type=int, default=2)
    parser.add_argument("--settled_patience", type=int, default=2)
    parser.add_argument("--top_hps_verify", type=int, default=4)
    parser.add_argument("--verify_episodes", type=int, default=1024)
    parser.add_argument("--ckpt_interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--compile", action="store_true")

    parser.add_argument("--evo_interval", type=int, default=2, help="PBT HP evolution every N batches (0=off)")
    parser.add_argument("--evo_start_batch", type=int, default=2)
    parser.add_argument("--evo_cull_frac", type=float, default=0.25)
    parser.add_argument("--evo_mut_scale", type=float, default=0.15)

    parser.add_argument("--zipf_obs_dim", type=int, default=22, help="Cluster only spatial obs channels (exclude 10 somatic noise dims)")
    parser.add_argument("--zipf_k_init", type=int, default=64)
    parser.add_argument("--zipf_k_max", type=int, default=128)
    parser.add_argument("--zipf_buf_size", type=int, default=2048)
    parser.add_argument("--zipf_reproj_interval", type=int, default=50)

    parser.add_argument("--ema_alpha", type=float, default=0.05)
    parser.add_argument("--var_window", type=int, default=16)
    parser.add_argument("--stability_var_penalty", type=float, default=1.0)
    parser.add_argument("--min_episodes_per_agent", type=int, default=8)

    parser.add_argument("--num_nodes", type=int, default=32)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--input_dim", type=int, default=32)
    parser.add_argument("--dust_grad_clip", type=float, default=1.0)
    parser.add_argument("--crust_min_ratio", type=float, default=0.25)

    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if torch.cuda.is_available():
        torch.cuda.init()
    torch.set_float32_matmul_precision("high")
    run_maze_experiment(args)