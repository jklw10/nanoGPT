"""
mazenode7.py - Timeout-Free Seamless Split-Weight Hyperparameter Sweep (nc26 Engine)
- Zero timeouts: agents stay in each maze seamlessly until they reach the goal
- Goal-only hunger reset (hunger rises slowly until goal is reached)
- UnbiasedStabilityTracker + DUST-active held-out medoid verification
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

import models.nodenet.nodechess26 as nc26
from   models.nodenet.nodechess26 import (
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
# 1. TRACKER & MOTOR ELIGIBILITY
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
        adj_rank = m["raw_rank"] - 0.02 * m["robust_plies"]
        m["raw_rank"] = adj_rank
        m["rank"] = torch.where(m["mature"], adj_rank, torch.full_like(adj_rank, -1.0))
        return m


@dataclass
class MazeEligBuffers:
    m: torch.Tensor
    pest: torch.Tensor

    @classmethod
    def zeros(cls, B: int, motor_dim: int, num_actions: int, device: torch.device):
        return cls(
            torch.zeros((B, motor_dim, num_actions), device=device),
            torch.zeros(B, device=device),
        )

    def reset_(self, mask: torch.Tensor):
        self.m[mask] = 0.0
        self.pest[mask] = 0.0

    def update_(self, nm: torch.Tensor, v: torch.Tensor, cur_est_loss: torch.Tensor,
                th: torch.Tensor, active_mask: torch.Tensor | None = None):
        d_m = nm.unsqueeze(-1) * v.unsqueeze(1)
        scaled_est = (cur_est_loss * (1.0 + 2.0 * th)).detach()
        if active_mask is None:
            self.m.mul_(0.90).add_(d_m)
            self.pest.copy_(scaled_est)
        else:
            m3 = active_mask.view(-1, 1, 1)
            self.m.copy_(torch.where(m3, 0.90 * self.m + d_m, self.m))
            self.pest.copy_(torch.where(active_mask, scaled_est, self.pest))


MAZE_REGIMES = (
    # (name, wall_density, obs_noise_scale)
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

    def normalize_motor_heads(self, idx=None):
        if not hasattr(self, "motor_proj"):
            return
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            self.motor_proj.data[sl] = crust_normalize(
                self.motor_proj.data[sl], 1.0, min_ratio=self.crust_min_ratio, dim=-2
            )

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

    def sample_perturbed_motor_actions(self, state, agent_noise, agent_idx=None, compute_clean=False):
        nm, raw_logits, logit_sc = self._project_maze_motor(state, agent_idx)
        PB = nm.shape[0]
        h_idx = self.hp_ids if agent_idx is None else self.hp_ids[agent_idx]
        ds = self.hp.dust_sigma[h_idx]
        stress_ratio = agent_noise / (self.hp.noise_cap[h_idx] + 1e-6)

        clean_actions = torch.argmax(raw_logits * logit_sc, dim=-1) if compute_clean else None
        v = torch.randn(PB, self.num_actions, device=state.device)
        pert_scale = ds.view(PB, 1) * (1.0 + 4.0 * stress_ratio.view(PB, 1))
        pert_logits = (raw_logits + pert_scale * v) * logit_sc
        return torch.argmax(pert_logits, dim=-1), clean_actions, nm, v


def apply_maze_motor_update(raw_m: SplitMazeNodeNet, idx, signal_3d, elig_m_sub, m_lr,
                            rms_eps=1e-3, dust_wd=0.1):
    g_m = signal_3d * rms_norm_delta(elig_m_sub, floor=rms_eps)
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


def maybe_apply_maze_motor_surprise(raw_m: SplitMazeNodeNet, raw_mse, th, eligs: MazeEligBuffers, m_lr,
                                    lp_mean=None, lp_coef=0.02, active_mask: torch.Tensor | None = None):
    has_prev = (eligs.pest > 0) if active_mask is None else (active_mask & (eligs.pest > 0))
    scaled_mse = raw_mse * (1.0 + 2.0 * th)
    surprise = (scaled_mse - eligs.pest) / (eligs.pest + 1e-4)
    if lp_mean is not None and lp_coef > 0.0:
        surprise = surprise - lp_coef * torch.clamp(lp_mean, -1.0, 1.0)
    sig = torch.where(has_prev, torch.clamp(0.25 * surprise, -2.0, 2.0), 0.0).view(-1, 1, 1)
    apply_maze_motor_update(raw_m, None, sig, eligs.m, torch.where(has_prev, m_lr, 0.0))


def _push_tracker_history(tracker: MultiBotStabilityTracker, b_id: int, g_idx: torch.Tensor, scores: torch.Tensor):
    if g_idx.numel() == 0:
        return
    ptr = tracker.hist_ptr[b_id, g_idx]
    tracker.score_hist[b_id, g_idx, ptr] = scores
    tracker.hist_ptr[b_id, g_idx] = (ptr + 1) % tracker.window_len
    tracker.hist_cnt[b_id, g_idx] = torch.clamp(tracker.hist_cnt[b_id, g_idx] + 1, max=tracker.window_len)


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


def save_checkpoint(path, batch_idx, completed_goals, model, tracker, agent_noise, bufs: AgentBuffers, **extra):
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
    torch.save(payload, path)


def load_checkpoint(model, tracker, resume_path, agent_noise, bufs: AgentBuffers, device):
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
                                     top_hps=4, verify_episodes=1024, thinking_steps=16,
                                     verify_max_steps=200, fast_steps=40, maze_size=10,
                                     hunger_rate=0.025, dust_grad_clip=1.0, motor_lr_scale=1.0,
                                     zero_reward=False, device="cuda"):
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
            eval_eligs = MazeEligBuffers.zeros(raw_m.B, raw_m.motor_dim, 4, device)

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
                lat = raw_m.project_sensory(s_in)

                _, ns, no, ne, nl, _, s_traj, tc, raw_mse, _, cur_est_loss = model(
                    s_in, th, eval_bufs.s, eval_bufs.o, eval_bufs.e, eval_bufs.l,
                    agent_idx=None, thinking_steps=thinking_steps, precomputed_latents=lat
                )
                eval_bufs = AgentBuffers.where(active, AgentBuffers(ns, no, ne, nl), eval_bufs)
                think_acc += tc.float() * active.float()
                think_cnt += active.float()

                maybe_apply_maze_motor_surprise(
                    raw_m, raw_mse, th, eval_eligs, eval_m_lr,
                    lp_mean=nl.mean(dim=0), active_mask=active
                )
                acts, _, nm, v = raw_m.sample_perturbed_motor_actions(ns, eval_noise)
                eval_eligs.update_(nm, v, cur_est_loss, th, active_mask=active)

                goal_hit = env.step(acts)
                nc26.PLY_STEP_COUNTER += 2
                dust_update_ply_full(
                    model, s_in, lat, th, s_traj, ne, nl,
                    dust_active_mask=active, sw_active_mask=active,
                    dust_grad_clip=dust_grad_clip
                )

                newly_done = active & goal_hit
                if newly_done.any():
                    s_post, th_post = env.get_obs(eval_noise)
                    lat_post = raw_m.project_sensory(s_post)
                    _, _, _, _, nl_p, _, _, _, mse_post, _, _ = model(
                        s_post, th_post, eval_bufs.s, eval_bufs.o, eval_bufs.e, eval_bufs.l,
                        agent_idx=None, thinking_steps=1, precomputed_latents=lat_post
                    )
                    maybe_apply_maze_motor_surprise(
                        raw_m, mse_post, th_post, eval_eligs, eval_m_lr,
                        lp_mean=nl_p.mean(dim=0), active_mask=newly_done
                    )
                    if not zero_reward:
                        gi = torch.where(newly_done)[0]
                        apply_maze_motor_update(
                            raw_m, gi, torch.full((gi.numel(), 1, 1), -1.0, device=device),
                            eval_eligs.m[gi], eval_m_lr[gi]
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
# 6. LIFELONG TIMEOUT-FREE SWEEP LOOP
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

    env = MazeEnvTensor(B, size=args.maze_size, hunger_rate=args.hunger_rate, device=device)
    match_modes = torch.arange(B, dtype=torch.long, device=device) % num_regimes
    env.set_regimes(match_modes)
    env.reset()

    agent_bufs = model.init_states(B)
    agent_noise = hp_bank.noise_cap[model.hp_ids] * 0.55
    completed_goals, batch_idx = (
        load_checkpoint(model, tracker, args.resume, agent_noise, agent_bufs, device)
        if args.resume else (0, 1)
    )

    eligs = MazeEligBuffers.zeros(B, model.motor_dim, 4, device)
    prev_tgt = torch.zeros((args.num_nodes, B, args.dim), device=device)

    accum_losses = torch.zeros(B, device=device)
    accum_fvu = torch.zeros(B, device=device)
    accum_thinks = torch.zeros(B, device=device)
    loss_steps = torch.zeros(B, device=device)
    fvu_steps = torch.zeros(B, device=device)

    batch_start = time.time()
    batch_goal_cnt = 0
    batch_fast_wins = 0
    batch_steps_sum = 0.0
    batch_loss_sum = 0.0
    batch_think_sum = 0.0
    batch_fvu_sum = 0.0
    batch_fvu_cnt = 0
    env_step_cnt = 0

    print("=" * 100)
    print(" MAZENODE 7: TIMEOUT-FREE SEAMLESS SWEEP (SOLVE UNTIL GOAL | GOAL-ONLY HUNGER RESET)")
    print(f" Batch: {B} ({num_hps} HPs x {args.agents_per_hp} agents/HP) | Target Goals: {args.total_goals:,} | MaxThink: {args.thinking_steps} | HungerRate: {args.hunger_rate} | ZeroReward: {args.zero_reward}")
    print(f" Regimes: {regime_names} | Score Brackets: <={args.fast_steps}st (W) / <={args.ok_steps}st (D) / >{args.ok_steps}st (L) | MinGoals/Agent: {args.min_episodes_per_agent}")
    print("=" * 100)

    raw_m = unwrap_model(model)
    m_lr = hp_bank.motor_dust_lr[raw_m.hp_ids] * args.motor_lr_scale
    all_true = torch.ones(B, dtype=torch.bool, device=device)

    if not args.eval_only:
        while completed_goals < args.total_goals:
            env_step_cnt += 1
            s_in, th = env.get_obs(agent_noise)
            lat = raw_m.project_sensory(s_in)

            cur_loss, ns, no, ne, nl, _, s_traj, tc, raw_mse, cur_tgt, cur_est_loss = model(
                s_in, th, agent_bufs.s, agent_bufs.o, agent_bufs.e, agent_bufs.l,
                agent_idx=None, thinking_steps=args.thinking_steps, precomputed_latents=lat
            )
            agent_bufs = AgentBuffers(ns, no, ne, nl)

            maybe_apply_maze_motor_surprise(raw_m, raw_mse, th, eligs, m_lr, lp_mean=nl.mean(dim=0))
            actions, _, nm, v = raw_m.sample_perturbed_motor_actions(ns, agent_noise)
            eligs.update_(nm, v, cur_est_loss, th)

            has_prev_f = (loss_steps > 0).float()
            tgt_delta = (cur_tgt - prev_tgt).square().mean(dim=(0, 2)) + 1e-6
            accum_fvu += torch.clamp(raw_mse / tgt_delta, max=10.0) * has_prev_f
            fvu_steps += has_prev_f
            prev_tgt.copy_(cur_tgt)
            accum_losses += cur_loss.detach()
            accum_thinks += tc.float()
            loss_steps += 1.0

            # Seamless step: only terminates for an agent when it reaches the goal
            goal_mask = env.step(actions)
            nc26.PLY_STEP_COUNTER += 2
            dust_update_ply_full(
                model, s_in, lat, th, s_traj, ne, nl,
                dust_active_mask=all_true, sw_active_mask=all_true,
                dust_grad_clip=args.dust_grad_clip
            )

            if goal_mask.any():
                fin_i = torch.where(goal_mask)[0]

                # Observe post-goal hunger=0.0 relief frame BEFORE spawning next maze
                s_post, th_post = env.get_obs(agent_noise)
                lat_post = raw_m.project_sensory(s_post)
                _, ns_p, no_p, ne_p, nl_p, _, _, _, mse_post, _, _ = model(
                    s_post, th_post, agent_bufs.s, agent_bufs.o, agent_bufs.e, agent_bufs.l,
                    agent_idx=None, thinking_steps=1, precomputed_latents=lat_post
                )
                agent_bufs = AgentBuffers.where(goal_mask, AgentBuffers(ns_p, no_p, ne_p, nl_p), agent_bufs)
                maybe_apply_maze_motor_surprise(
                    raw_m, mse_post, th_post, eligs, m_lr,
                    lp_mean=nl_p.mean(dim=0), active_mask=goal_mask
                )

                fin_steps = env.steps[fin_i]
                won = fin_steps <= args.fast_steps
                drew = (fin_steps > args.fast_steps) & (fin_steps <= args.ok_steps)
                lost = fin_steps > args.ok_steps

                if not args.zero_reward:
                    apply_maze_motor_update(
                        raw_m, fin_i, torch.full((fin_i.numel(), 1, 1), -1.0, device=device),
                        eligs.m[fin_i], m_lr[fin_i]
                    )
                    fin_winners = torch.zeros(B, dtype=torch.int8, device=device)
                    fin_winners[fin_i] = torch.where(won, 1, torch.where(lost, 2, 3)).to(torch.int8)
                    update_agent_somatic_noise(
                        agent_noise, goal_mask, fin_winners,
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

                batch_goal_cnt += fin_i.numel()
                batch_fast_wins += int(won.sum().item())
                batch_steps_sum += float(fin_steps.sum().item())
                batch_loss_sum += float((accum_losses[fin_i] / steps_fin_f).sum().item())
                batch_think_sum += float(fin_thinks.sum().item())

                prev_completed = completed_goals
                completed_goals += fin_i.numel()

                if (completed_goals // B > prev_completed // B) or completed_goals >= args.total_goals:
                    dt = time.time() - batch_start
                    n_g = max(1, batch_goal_cnt)
                    print(
                        f"[BATCH {batch_idx:03d} | Goals: {completed_goals:06d}/{args.total_goals:,}] "
                        f"{n_g / max(1e-3, dt):5.1f} goal/s | <={args.fast_steps}st: {(batch_fast_wins / n_g) * 100:5.1f}% | "
                        f"StepsToGoal: {batch_steps_sum / n_g:5.1f} | Hunger: {env.hunger.mean().item():.2f} | "
                        f"Think: {batch_think_sum / n_g:4.1f}/{args.thinking_steps} | "
                        f"Loss: {batch_loss_sum / n_g:.4f} | FVU: {batch_fvu_sum / max(1, batch_fvu_cnt):.3f} | "
                        f"Stress: {agent_noise.mean().item():.4f}"
                    )
                    batch_goal_cnt = 0
                    batch_fast_wins = 0
                    batch_steps_sum = batch_loss_sum = batch_think_sum = batch_fvu_sum = 0.0
                    batch_fvu_cnt = 0

                    tracker.print_leaderboard(hp_bank, print_full_best=(batch_idx % args.ckpt_interval == 0))

                    if batch_idx % args.ckpt_interval == 0:
                        save_file = os.path.join("out", f"maze_ckpt({batch_idx}).pt")
                        best_hp, _ = tracker.get_overall_best_hp(allow_immature=True)
                        save_checkpoint(
                            save_file, batch_idx + 1, completed_goals, model, tracker,
                            agent_noise, agent_bufs,
                            best_hp_id=best_hp, best_hp_config=hp_bank.get_dict(best_hp)
                        )
                        print(f"  [Checkpoint Saved] -> {save_file}")

                    batch_idx += 1
                    batch_start = time.time()

                # Spawn next maze only for agents that reached the goal (agent_bufs kept seamless)
                match_modes[goal_mask] = (match_modes[goal_mask] + 1) % num_regimes
                env.set_regimes(match_modes, mask=goal_mask)
                env.reset(mask=goal_mask)
                prev_tgt[:, goal_mask, :] = 0.0
                eligs.reset_(goal_mask)
                accum_losses[goal_mask] = 0.0
                accum_fvu[goal_mask] = 0.0
                accum_thinks[goal_mask] = 0.0
                loss_steps[goal_mask] = 0.0
                fvu_steps[goal_mask] = 0.0

            if env_step_cnt % 50 == 0:
                print(
                    f"  [Step {env_step_cnt:05d} | Goals: {completed_goals:06d}] "
                    f"ActiveStepsMean: {env.steps.float().mean().item():5.1f} | "
                    f"Hunger: {env.hunger.mean().item():.2f} | Loss: {cur_loss.mean().item():.4f} | "
                    f"Think: {tc.float().mean().item():4.1f}/{args.thinking_steps}"
                )

    champion = run_stable_champion_verification(
        model, tracker, hp_bank, agent_bufs, agent_noise,
        top_hps=args.top_hps_verify, verify_episodes=args.verify_episodes,
        thinking_steps=args.thinking_steps, verify_max_steps=args.verify_max_steps,
        fast_steps=args.fast_steps, maze_size=args.maze_size, hunger_rate=args.hunger_rate,
        dust_grad_clip=args.dust_grad_clip, motor_lr_scale=args.motor_lr_scale,
        zero_reward=args.zero_reward, device=device,
    )

    champ_file = os.path.join("out", "maze_champion.pt")
    save_checkpoint(
        champ_file, batch_idx, completed_goals, model, tracker,
        agent_noise, agent_bufs, champion=champion
    )
    print(f"[Champion Checkpoint Saved] -> {champ_file} (Completed Goals: {completed_goals:,})")


# ==========================================
# 7. ARGPARSE CONFIGURATION
# ==========================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MazeNode 7: Timeout-Free Seamless Split-Weight Sweep")

    parser.add_argument("--total_goals", type=int, default=32768)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--agents_per_hp", type=int, default=8)
    parser.add_argument("--hp_seed", type=int, default=2026)
    parser.add_argument("--maze_size", type=int, default=10)
    parser.add_argument("--fast_steps", type=int, default=40, help="Measurement bracket for Trim W")
    parser.add_argument("--ok_steps", type=int, default=80, help="Measurement bracket for Trim D")
    parser.add_argument("--verify_max_steps", type=int, default=200, help="Upper step bound during held-out verification")
    parser.add_argument("--hunger_rate", type=float, default=0.025)
    parser.add_argument("--motor_lr_scale", type=float, default=1.0)
    parser.add_argument("--zero_reward", action="store_true", help="Cut off all external goal rewards (purely internal LP + hunger*mse)")
    parser.add_argument("--thinking_steps", type=int, default=16)
    parser.add_argument("--min_thinking_steps", type=int, default=2)
    parser.add_argument("--settled_patience", type=int, default=2)
    parser.add_argument("--top_hps_verify", type=int, default=4)
    parser.add_argument("--verify_episodes", type=int, default=1024)
    parser.add_argument("--ckpt_interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--compile", action="store_true")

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