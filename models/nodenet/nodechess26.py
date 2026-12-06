from dataclasses import dataclass
import argparse
import glob
import math
import os
import re
import time

import torch
import torch._dynamo as dynamo
import torch._inductor.config as inductor_config
import torch.nn as nn
import torch.nn.functional as F

from models.chess_bot import PattBotSparringPartner
from parts.chess_utils import (
    FastStockfishEvalPool,
    GuardrailedTorchChess,
    StockfishAgent,
    compute_wdl_masks,
    find_stockfish_exe,
    gpu_random_bot_action,
    step_chess_with_max_plies,
)
from parts.utils import (
    HyperParamBank,
    apply_spectral_filter,
    ball_normalize,
    buntanh,
    clean_state_dict,
    crust_normalize,
    dust_symmetric_grad,
    fourier_spatial_basis_2d,
    make_circulant_matrix,
    masked_inplace_copy,
    pad_replicated_batch,
    project_to_sphere_tangent,
    rbf_spatial_affinity_2d,
    rms_norm_delta,
    somatic_hunger_switch,
    unpad_replicated_batch,
    unwrap_model,
    weight_decay_shrink,
)

dynamo.config.recompile_limit = 32
dynamo.config.accumulated_recompile_limit = 256
inductor_config.disable_cpp_codegen = True
PLY_STEP_COUNTER = 0


# ==========================================
# 1. CORE DATA CONTAINERS & HELPERS
# ==========================================
@dataclass
class AgentBuffers:
    s: torch.Tensor
    o: torch.Tensor
    e: torch.Tensor
    l: torch.Tensor

    def clone(self):
        return AgentBuffers(self.s.clone(), self.o.clone(), self.e.clone(), self.l.clone())

    def slice(self, idx):
        return AgentBuffers(self.s[:, idx, :], self.o[:, idx, :], self.e[:, idx], self.l[:, idx])

    def scatter_(self, idx, src: "AgentBuffers"):
        self.s[:, idx, :] = src.s
        self.o[:, idx, :] = src.o
        self.e[:, idx] = src.e
        self.l[:, idx] = src.l

    def as_list(self):
        return [self.s, self.o, self.e, self.l]

    @staticmethod
    def where(cond_b: torch.Tensor, a: "AgentBuffers", b: "AgentBuffers") -> "AgentBuffers":
        c3, c2 = cond_b.view(1, -1, 1), cond_b.view(1, -1)
        return AgentBuffers(
            torch.where(c3, a.s, b.s),
            torch.where(c3, a.o, b.o),
            torch.where(c2, a.e, b.e),
            torch.where(c2, a.l, b.l),
        )

    def masked_copy_from_(self, src: "AgentBuffers", mask: torch.Tensor):
        c3, c2 = mask.view(1, -1, 1), mask.view(1, -1)
        self.s.copy_(torch.where(c3, src.s, self.s))
        self.o.copy_(torch.where(c3, src.o, self.o))
        self.e.copy_(torch.where(c2, src.e, self.e))
        self.l.copy_(torch.where(c2, src.l, self.l))

    
    def __iter__(self):
        return iter((self.s, self.o, self.e, self.l))


@dataclass
class EligBuffers:
    mf: torch.Tensor
    mt: torch.Tensor
    pest: torch.Tensor

    @classmethod
    def zeros(cls, B: int, device: torch.device):
        return cls(
            torch.zeros((B, 64, 64), device=device),
            torch.zeros((B, 64, 64), device=device),
            torch.zeros(B, device=device),
        )

    def reset_(self, mask: torch.Tensor):
        self.mf[mask] = 0.0
        self.mt[mask] = 0.0
        self.pest[mask] = 0.0

    def update_(self, idx, nf_h, nt_h, vf, vt, cur_est_loss):
        pb = idx.shape[0] if isinstance(idx, torch.Tensor) else self.pest.shape[0]
        d_mf = (nf_h.unsqueeze(-1) * vf.unsqueeze(2)).reshape(pb, 64, 64)
        d_mt = (nt_h.unsqueeze(-1) * vt.unsqueeze(2)).reshape(pb, 64, 64)
        if idx is None:
            self.mf.mul_(0.90).add_(d_mf)
            self.mt.mul_(0.90).add_(d_mt)
            self.pest.copy_(cur_est_loss.detach())
        else:
            self.mf[idx] = 0.90 * self.mf[idx] + d_mf
            self.mt[idx] = 0.90 * self.mt[idx] + d_mt
            self.pest[idx] = cur_est_loss.detach()


@dataclass
class BatchMetrics:
    plies_sum: torch.Tensor
    losses_sum: torch.Tensor
    thinks_sum: torch.Tensor
    games_cnt: torch.Tensor
    fvus_sum: torch.Tensor
    fvus_cnt: torch.Tensor
    mir_fvu_sum: torch.Tensor
    mir_fvu_cnt: torch.Tensor
    mir_acc_sum: torch.Tensor
    mir_acc_cnt: torch.Tensor
    sp_games: torch.Tensor
    sp_draws: torch.Tensor
    bot_stats: torch.Tensor

    @classmethod
    def init(cls, num_bots: int, device: torch.device):
        return cls(
            plies_sum=torch.tensor(0.0, device=device),
            losses_sum=torch.tensor(0.0, device=device),
            thinks_sum=torch.tensor(0.0, device=device),
            games_cnt=torch.tensor(0.0, device=device),
            fvus_sum=torch.tensor(0.0, device=device),
            fvus_cnt=torch.tensor(0.0, device=device),
            mir_fvu_sum=torch.tensor(0.0, device=device),
            mir_fvu_cnt=torch.tensor(0.0, device=device),
            mir_acc_sum=torch.tensor(0.0, device=device),
            mir_acc_cnt=torch.tensor(0.0, device=device),
            sp_games=torch.tensor(0, dtype=torch.long, device=device),
            sp_draws=torch.tensor(0, dtype=torch.long, device=device),
            bot_stats=torch.zeros((max(1, num_bots), 3), dtype=torch.long, device=device),
        )

    def zero_(self):
        for field in self.__dict__.values():
            field.zero_()


def _sync(enabled: bool, device: torch.device):
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)


def _tic(timing_acc, device: torch.device):
    if timing_acc is None:
        return None
    _sync(True, device)
    return time.perf_counter()


def _toc(timing_acc, key: str, t0: float | None, device: torch.device):
    if timing_acc is None or t0 is None:
        return None
    _sync(True, device)
    t1 = time.perf_counter()
    timing_acc[key] += t1 - t0
    return t1


# ==========================================
# 2. 4K HYPERPARAMETER BANK SPECS
# ==========================================
HP_SPECS = [
    # 1. Swarm Dynamics & BunTanh Nonlinearity
    # HP#246 w1_sc=1.06, HP#043 w1_sc=1.13 | w1_bound wanted med: 2.009
    ("w1_slope",               0.24,   0.34,  "lin", 0.27435),  # HP#043 exact
    ("w1_bound",               1.90,   2.25,  "lin", 2.19351),  # HP#043 exact
    ("w1_scale",               0.95,   1.15,  "lin", 1.06000),  # HP#246 exact
    ("rx_slope",               0.35,   0.65,  "lin", 0.40515),  # HP#043 exact
    ("rx_bound",               1.25,   1.65,  "lin", 1.32269),  # HP#043 exact
    ("tx_slope",               0.65,   1.05,  "lin", 1.02174),  # HP#043 exact
    ("tx_bound",               1.80,   2.35,  "lin", 2.22309),  # HP#043 exact
    ("bus_w_scale",            1.05,   1.25,  "lin", 1.10946),  # HP#043 exact

    # 2. Sensory Grounding & Active Inference
    # bus_sens_ratio wanted med: 0.627, bus_blend wanted med: 0.577
    ("bus_sens_ratio",         0.55,   0.72,  "lin", 0.70671),  # HP#043 exact
    ("bus_blend",              0.48,   0.62,  "lin", 0.49216),  # HP#043 exact
    ("state_blend",            0.22,   0.32,  "lin", 0.28159),  # HP#043 exact
    ("lp_alpha",               0.32,   0.44,  "lin", 0.33571),  # HP#043 exact
    ("gamma_coupling",         2.00,   3.20,  "lin", 2.66117),  # HP#043 exact
    ("a_variance",             0.05,   0.09,  "lin", 0.07693),  # HP#043 exact
    ("entropic_coef",          0.020,  0.030, "lin", 0.02889),  # HP#043 exact
    ("firing_thresh",          0.025,  0.035, "lin", 0.02929),  # HP#043 exact

    # 3. Deliberation Self-Timing & Quorum
    # HP#246: v_lat=0.0184, quor=0.63, pat=5 | HP#043: v_lat=0.0183, quor=0.60, pat=4
    ("min_thinking_steps",     4,      6,     "int", 4),        # HP#043 exact
    ("settled_vel_thresh",     0.020,  0.029, "lin", 0.02886),  # HP#043 exact
    ("v_latch",                0.016,  0.021, "lin", 0.01831),  # HP#043 exact
    ("commit_quorum",          0.58,   0.68,  "lin", 0.60375),  # HP#043 exact
    ("commit_margin_thresh",   0.20,   0.35,  "lin", 0.27943),  # HP#043 exact
    ("commit_action_patience", 4,      6,     "int", 5),        # HP#246 exact
    ("cooldown_steps",         4,      6,     "int", 4),        # HP#043 exact
    ("coasting_vel_thresh",    0.032,  0.045, "lin", 0.03653),  # HP#043 exact
    ("poisson_tick_prob",      0.80,   0.90,  "lin", 0.87760),  # HP#043 exact
    ("dirac_pulse_sigma",      0.09,   0.15,  "lin", 0.10549),  # HP#043 exact

    # 4. Learning Rates & Exploration Noise
    # Top performers clustered around m_lr ~ 2e-4 .. 4e-4 and dust_sigma < 0.017
    ("dust_lr",                4e-4,   1.5e-3,"log", 0.00141),  # HP#043 exact
    ("motor_dust_lr",          1.5e-4, 5e-4,  "log", 0.00019),  # HP#043 exact
    ("dust_sigma",             0.010,  0.018, "lin", 0.01686),  # HP#043 exact
    ("noise_cap",              0.042,  0.058, "lin", 0.05117),  # HP#043 exact
    ("spatial_sigma",          1.60,   2.50,  "lin", 1.89171),  # HP#043 exact
    ("action_logit_scale",     4.80,   5.60,  "lin", 5.14717),  # HP#043 exact
]
HP_SHORT_KEYS = (
    "dirac_pulse_sigma", "commit_quorum", "dust_sigma", "motor_dust_lr",
    "tx_bound", "rx_bound", "settled_vel_thresh", "w1_slope", "v_latch",
)


# ==========================================
# 3. INTRA-HP ALLOSTASIS & SOMATIC STRESS
# ==========================================
def resolve_fittest_agent_states(finished_mask, winners, is_selfplay, state_pool: AgentBuffers,
                                 states_w: AgentBuffers, states_b: AgentBuffers,
                                 agents_per_hp=8, agent_noise=None, agent_loss=None):
    B, K = finished_mask.shape[0], agents_per_hp
    G = B // K
    sp_draw = finished_mask & is_selfplay & (winners == 3)
    w_surv = finished_mask & (((~is_selfplay) & (winners != 2)) | (is_selfplay & (winners == 1)))
    b_surv = finished_mask & (((~is_selfplay) & (winners != 1)) | (is_selfplay & (winners == 2)))
    masked_inplace_copy(state_pool.as_list(), states_w.as_list(), w_surv)
    masked_inplace_copy(state_pool.as_list(), states_b.as_list(), b_surv)

    high_draw = sp_draw.float().mean() >= 0.85
    keep_draw = torch.rand_like(sp_draw.float()) >= 0.10
    sp_draw = sp_draw & ((~high_draw) | keep_draw)

    loss_2d = (agent_loss if agent_loss is not None else state_pool.e.mean(dim=0)).view(G, K)
    sp_draw_2d = sp_draw.view(G, K)
    alive_loss = torch.where(~sp_draw_2d, loss_2d, torch.full_like(loss_2d, 1e9))
    has_alive = (~sp_draw_2d).any(dim=1, keepdim=True)
    best_global = (torch.arange(G, device=finished_mask.device) * K + alive_loss.argmin(dim=1)).unsqueeze(1).expand(G, K)

    rep_mask = (sp_draw_2d & has_alive).reshape(B)
    donors = best_global.reshape(B)
    state_pool.masked_copy_from_(state_pool.slice(donors), rep_mask)
    if agent_noise is not None:
        agent_noise.copy_(torch.where(rep_mask, agent_noise[donors], agent_noise))


##todo: nuke
def update_agent_somatic_noise(agent_noise, finished_mask, winners, is_selfplay, agent_is_white,
                               hp_noise_caps, hp_ids):
    valid_mask = finished_mask & (~is_selfplay)
    cap = hp_noise_caps[hp_ids]
    floor = cap * 0.10
    mid, half = 0.5 * (cap + floor), torch.clamp(0.5 * (cap - floor), min=1e-6)

    won, _, lost = compute_wdl_masks(winners, agent_is_white)
    dz = torch.where(won, -0.25, torch.where(lost, 0.25, 0.0))

    u = torch.clamp((agent_noise - mid) / half, min=-0.9995, max=0.9995)
    z = torch.atanh(u) * 0.92 + dz
    agent_noise.copy_(torch.where(valid_mask, mid + half * torch.tanh(z), agent_noise))


# ==========================================
# 4. MEDOID / TRIMMED-MEAN STABILITY TRACKER
# ==========================================
class MultiBotStabilityTracker:
    def __init__(self, bot_names, num_hps, agents_per_hp, ema_alpha=0.05, window_len=16,
                 var_penalty=1.0, min_games_per_agent=8, device="cuda"):
        self.bot_names, self.num_bots = list(bot_names), len(bot_names)
        self.G, self.K = num_hps, agents_per_hp
        self.alpha, self.window_len, self.var_penalty = ema_alpha, window_len, var_penalty
        self.min_games_per_agent, self.device = min_games_per_agent, device

        shape = (self.num_bots, self.G, self.K)
        self.ema_w = torch.zeros(shape, device=device)
        self.ema_d = torch.zeros(shape, device=device)
        self.ema_l = torch.zeros(shape, device=device)
        self.ema_s = torch.zeros(shape, device=device)
        self.ema_plies = torch.zeros(shape, device=device)
        self.emv_s = torch.zeros(shape, device=device)
        self.games = torch.zeros(shape, dtype=torch.long, device=device)

        self.score_hist = torch.zeros((self.num_bots, self.G, window_len), device=device)
        self.hist_ptr = torch.zeros((self.num_bots, self.G), dtype=torch.long, device=device)
        self.hist_cnt = torch.zeros((self.num_bots, self.G), dtype=torch.long, device=device)

        self.ema_fvu = torch.ones((self.G, self.K), device=device)
        self.fvu_games = torch.zeros((self.G, self.K), dtype=torch.long, device=device)
        self.ema_mirror_fvu = torch.ones((self.G, self.K), device=device)
        self.mirror_fvu_games = torch.zeros((self.G, self.K), dtype=torch.long, device=device)
        self.ema_mirror_acc = torch.zeros((self.G, self.K), device=device)
        self.mirror_acc_games = torch.zeros((self.G, self.K), dtype=torch.long, device=device)
        self.ema_think = torch.zeros((self.G, self.K), device=device)
        self.think_games = torch.zeros((self.G, self.K), dtype=torch.long, device=device)

    def state_dict(self):
        return {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in self.__dict__.items()}

    def _trimmed_slice(self):
        q = self.K // 4 if self.K >= 4 else 0
        return slice(q, self.K - q)

    def _record_ema_gk(self, buf: torch.Tensor, cnt_buf: torch.Tensor, agent_idx: torch.Tensor, vals: torch.Tensor, alpha: float):
        if agent_idx.numel() == 0:
            return
        g_idx, k_idx = agent_idx // self.K, agent_idx % self.K
        cnt = cnt_buf[g_idx, k_idx]
        eff_a = torch.where(cnt == 0, torch.ones_like(vals), torch.full_like(vals, alpha))
        buf[g_idx, k_idx] = (1.0 - eff_a) * buf[g_idx, k_idx] + eff_a * vals
        cnt_buf[g_idx, k_idx] = cnt + 1

    def record_fvu(self, agent_idx, vals): self._record_ema_gk(self.ema_fvu, self.fvu_games, agent_idx, vals, self.alpha)
    def record_mirror_fvu(self, agent_idx, vals): self._record_ema_gk(self.ema_mirror_fvu, self.mirror_fvu_games, agent_idx, vals, 0.02)
    def record_mirror_acc(self, agent_idx, vals): self._record_ema_gk(self.ema_mirror_acc, self.mirror_acc_games, agent_idx, vals, 0.02)
    def record_think(self, agent_idx, vals): self._record_ema_gk(self.ema_think, self.think_games, agent_idx, vals, self.alpha)

    def record_games(self, bot_id: int, agent_idx: torch.Tensor, won: torch.Tensor, drew: torch.Tensor, lost: torch.Tensor, plies: torch.Tensor):
        if agent_idx.numel() == 0:
            return
        g_idx, k_idx = agent_idx // self.K, agent_idx % self.K
        w_f, d_f, l_f, p_f = won.float(), drew.float(), lost.float(), plies.float()
        s_f = w_f + 0.5 * d_f

        prev_cnt = self.games[bot_id, g_idx, k_idx]
        eff_a = torch.where(prev_cnt == 0, torch.ones_like(w_f), torch.full_like(w_f, self.alpha))
        old_s = self.ema_s[bot_id, g_idx, k_idx]
        new_s = (1.0 - eff_a) * old_s + eff_a * s_f

        # Explicit assignment avoids advanced indexing copy-drop
        self.ema_w[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_w[bot_id, g_idx, k_idx] + eff_a * w_f
        self.ema_d[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_d[bot_id, g_idx, k_idx] + eff_a * d_f
        self.ema_l[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_l[bot_id, g_idx, k_idx] + eff_a * l_f
        self.ema_s[bot_id, g_idx, k_idx] = new_s
        self.ema_plies[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_plies[bot_id, g_idx, k_idx] + eff_a * p_f

        self.emv_s[bot_id, g_idx, k_idx] = torch.where(
            prev_cnt == 0, torch.zeros_like(s_f),
            (1.0 - self.alpha) * (self.emv_s[bot_id, g_idx, k_idx] + self.alpha * (s_f - old_s).square())
        )
        self.games[bot_id, g_idx, k_idx] = prev_cnt + 1

    def _compute_bot_metrics(self, bot_id: int):
        played = self.games[bot_id] > 0
        played_f = played.float()
        cnt_agents = played_f.sum(dim=-1).clamp(min=1.0)
        mature = (self.games[bot_id] >= self.min_games_per_agent).all(dim=-1)

        mid = self._trimmed_slice()
        vals_s, order = torch.sort(self.ema_s[bot_id], dim=-1)
        trim_s = vals_s[:, mid].mean(dim=-1)
        trim_w = self.ema_w[bot_id].gather(1, order[:, mid]).mean(dim=-1)
        trim_d = self.ema_d[bot_id].gather(1, order[:, mid]).mean(dim=-1)
        trim_l = self.ema_l[bot_id].gather(1, order[:, mid]).mean(dim=-1)
        trim_plies = torch.sort(self.ema_plies[bot_id], dim=-1).values[:, mid].mean(dim=-1)

        feats = torch.stack([self.ema_s[bot_id], self.ema_plies[bot_id] / 100.0], dim=-1)
        medoid_k = torch.cdist(feats, feats, p=2).sum(dim=-1).argmin(dim=-1)
        med_s = self.ema_s[bot_id].gather(1, medoid_k.unsqueeze(1)).squeeze(1)
        med_w = self.ema_w[bot_id].gather(1, medoid_k.unsqueeze(1)).squeeze(1)
        med_plies = self.ema_plies[bot_id].gather(1, medoid_k.unsqueeze(1)).squeeze(1)

        robust_s = 0.5 * (trim_s + med_s)
        robust_w = 0.5 * (trim_w + med_w)
        robust_plies = 0.5 * (trim_plies + med_plies)

        mean_s = (self.ema_s[bot_id] * played_f).sum(dim=-1) / cnt_agents
        agent_std_s = torch.sqrt((((self.ema_s[bot_id] - mean_s.unsqueeze(-1)) * played_f).square()).sum(dim=-1) / cnt_agents + 1e-8) * (played_f.sum(dim=-1) > 0).float()

        cnt_hist = self.hist_cnt[bot_id]
        mask_h = (torch.arange(self.window_len, device=self.device).unsqueeze(0) < cnt_hist.unsqueeze(1)).float()
        denom_h = cnt_hist.clamp(min=1).float()
        s_mean_h = (self.score_hist[bot_id] * mask_h).sum(dim=-1) / denom_h
        temp_var_s = (((self.score_hist[bot_id] - s_mean_h.unsqueeze(1)).square()) * mask_h).sum(dim=-1) / denom_h
        emv_s_mean = (self.emv_s[bot_id] * played_f).sum(dim=-1) / cnt_agents
        temp_std_s = torch.sqrt(0.5 * temp_var_s + 0.5 * emv_s_mean + 1e-8) * (played_f.sum(dim=-1) > 0).float()

        cv_s = (temp_std_s + agent_std_s) / (robust_s + 0.05)
        raw_rank = (robust_w / (1.0 + self.var_penalty * (temp_std_s + agent_std_s) / (robust_w + 0.05))) * 100.0 + (robust_s / (1.0 + self.var_penalty * cv_s)) * 10.0 + 0.01 * robust_plies

        return {
            'trim_w': trim_w, 'trim_d': trim_d, 'trim_l': trim_l,
            'robust_s': robust_s, 'robust_plies': robust_plies,
            'temp_std_s': temp_std_s, 'agent_std_s': agent_std_s,
            'raw_rank': raw_rank, 'rank': torch.where(mature, raw_rank, torch.full_like(raw_rank, -1.0)),
            'mature': mature, 'medoid_k': medoid_k,
        }

    def _robust_gk(self, buf: torch.Tensor):
        return torch.sort(buf, dim=-1).values[:, self._trimmed_slice()].mean(dim=-1)

    def get_robust_fvu(self): return self._robust_gk(self.ema_fvu)
    def get_robust_mirror_fvu(self): return self._robust_gk(self.ema_mirror_fvu)
    def get_robust_mirror_acc(self): return self._robust_gk(self.ema_mirror_acc)
    def get_robust_think(self): return self._robust_gk(self.ema_think)

    def get_overall_best_hp(self, allow_immature=False):
        agg_rank = torch.zeros(self.G, device=self.device)
        agg_score = torch.zeros(self.G, device=self.device)
        agg_std = torch.zeros(self.G, device=self.device)
        agg_plies = torch.zeros(self.G, device=self.device)
        active_bots = 0

        for b_id in range(self.num_bots):
            m = self._compute_bot_metrics(b_id)
            has_data = (self.games[b_id] > 0).any(dim=-1)
            use_bot = m['mature'].any() or (allow_immature and has_data.any())
            if use_bot:
                active_bots += 1
                mask = m['mature'] if m['mature'].any() else has_data
                agg_rank += torch.where(mask, m['raw_rank'], torch.zeros_like(m['raw_rank']))
                agg_score += m['robust_s']
                agg_std += 0.5 * (m['temp_std_s'] + m['agent_std_s'])
                agg_plies += m['robust_plies']

        if active_bots == 0:
            return 0, None
        return int(agg_rank.argmax().item()), {
            'agg_rank': agg_rank / active_bots, 'agg_score': agg_score / active_bots,
            'agg_std': agg_std / active_bots, 'agg_plies': agg_plies / active_bots,
        }

    def print_leaderboard(self, hp_bank: HyperParamBank, print_full_best=False):
        print(f"  --- Per-Bot Robust HPs (Medoid + Mid-Half Trimmed Mean | MinGames/Agent: {self.min_games_per_agent}) ---")
        fvu_g, mfvu_g, macc_g, thk_g = self.get_robust_fvu(), self.get_robust_mirror_fvu(), self.get_robust_mirror_acc(), self.get_robust_think()
        for b_id, name in enumerate(self.bot_names):
            m = self._compute_bot_metrics(b_id)
            if not m['mature'].any():
                min_per_hp = self.games[b_id].min(dim=-1).values.max().item()
                print(f"  [{name:<11}] [Warming up: max {int(min_per_hp)}/{self.min_games_per_agent} min-games/agent]")
                continue
            g = int(m['rank'].argmax().item())
            print(
                f"  [{name:<11}] Best HP#{g:03d} | Trim W/D/L: {m['trim_w'][g]*100:5.1f}%/{m['trim_d'][g]*100:4.1f}%/{m['trim_l'][g]*100:5.1f}% | "
                f"RobS: {m['robust_s'][g]*100:5.1f}% | StdS(T/A): {m['temp_std_s'][g]:.3f}/{m['agent_std_s'][g]:.3f} | "
                f"Plies: {m['robust_plies'][g]:4.1f} | Thk: {thk_g[g]:4.1f} | FVU: {fvu_g[g]:.3f} | MirFVU: {mfvu_g[g]:.3f} | MirAcc: {macc_g[g]*100:4.1f}% | {hp_bank.format_short(g, HP_SHORT_KEYS)}"
            )

        best_hp, ov = self.get_overall_best_hp()
        if ov is not None:
            top3 = torch.topk(ov['agg_rank'], k=min(3, self.G)).indices.tolist()
            top3_str = " | ".join(f"HP#{g:03d}(S:{ov['agg_score'][g]*100:4.1f}%,P:{ov['agg_plies'][g]:4.1f},Thk:{thk_g[g]:4.1f},FVU:{fvu_g[g]:.3f},MirA:{macc_g[g]*100:4.1f}%)" for g in top3)
            print(f"  [OVERALL TOP3] {top3_str} || Base HP#000(S:{ov['agg_score'][0]*100:4.1f}%,P:{ov['agg_plies'][0]:4.1f},Thk:{thk_g[0]:4.1f},FVU:{fvu_g[0]:.3f})")
            if print_full_best:
                print(f"  [BEST HP#{best_hp:03d} FULL CONFIG] {hp_bank.get_dict(best_hp)}")


# ==========================================
# 5. SPLIT-WEIGHT ASYNCHRONOUS STIGMERGIC SWARM
# ==========================================
def _nodewise_linear_buntanh(x_p, w_h, slopes, bounds, num_nodes: int, in_dim: int, out_dim: int,
                             jitter_p=None, k_rep: int = 1):
    PB = w_h.shape[0]
    w_flat = w_h.reshape(PB * num_nodes, in_dim, out_dim)
    if k_rep == 1:
        raw = torch.bmm(x_p.half().reshape(PB * num_nodes, 1, in_dim), w_flat).view(PB, num_nodes, out_dim).float()
        sl, bd = slopes.view(PB, 1, 1), bounds.view(PB, 1, 1)
    else:
        x_4d = x_p.half().view(k_rep, PB, num_nodes, in_dim).permute(1, 2, 0, 3).reshape(PB * num_nodes, k_rep, in_dim)
        raw = torch.bmm(x_4d, w_flat).view(PB, num_nodes, k_rep, out_dim).permute(2, 0, 1, 3).reshape(k_rep * PB, num_nodes, out_dim).float()
        sl, bd = slopes.repeat(k_rep).view(k_rep * PB, 1, 1), bounds.repeat(k_rep).view(k_rep * PB, 1, 1)
    if jitter_p is not None:
        raw = raw + jitter_p
    return buntanh(raw, sl, bd)


class SplitNodeParams3(nn.Module):
    def __init__(self, batch_size, num_nodes, in_dim, out_dim, w_scales, crust_min_ratio: float = 0.25, device="cuda"):
        super().__init__()
        self.B, self.N, self.D, self.crust_min_ratio = batch_size, num_nodes, in_dim, crust_min_ratio
        eye_part = torch.eye(in_dim, device=device).view(1, 1, in_dim, in_dim).expand(batch_size, num_nodes, -1, -1) * w_scales.view(batch_size, 1, 1, 1)
        self.weight = nn.Parameter(torch.cat([eye_part, torch.randn(batch_size, num_nodes, in_dim, in_dim, device=device) * 0.01], dim=-1), requires_grad=False)
        self.register_buffer("weight_fp16", torch.empty_like(self.weight, dtype=torch.float16), persistent=False)
        self.normalize_weight(w_scales)

    def sync_fp16(self, idx=None):
        with torch.no_grad():
            if idx is None:
                self.weight_fp16.copy_(self.weight.data.half())
            else:
                self.weight_fp16[idx] = self.weight.data[idx].half()

    def normalize_weight(self, w_scales, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            sc = w_scales.view(-1, 1, 1, 1)
            self.weight.data[sl, :, :, :self.D] = crust_normalize(self.weight.data[sl, :, :, :self.D], sc, min_ratio=self.crust_min_ratio, dim=-2)
            self.weight.data[sl, :, :, self.D:] = ball_normalize(self.weight.data[sl, :, :, self.D:], sc, dim=-2)
            self.sync_fp16(idx)

    def forward_p(self, x_p, slopes, bounds, w_sub_h, act_jitter_p=None, k_rep: int = 1):
        return _nodewise_linear_buntanh(x_p, w_sub_h, slopes, bounds, self.N, self.D, self.D * 2, act_jitter_p, k_rep)


class SplitStigmergicFieldBus(nn.Module):
    def __init__(self, batch_size: int, num_nodes: int, dim: int, bus_w_scales: torch.Tensor,
                 crust_min_ratio: float = 0.25, device="cuda"):
        super().__init__()
        self.B, self.N, self.D, self.crust_min_ratio, self.device = batch_size, num_nodes, dim, crust_min_ratio, device
        dft_norm = F.normalize(torch.fft.fft(torch.eye(dim, device=device)).real, p=2, dim=-1).view(1, 1, dim, dim).expand(batch_size, num_nodes, -1, -1)
        sc = bus_w_scales.view(batch_size, 1, 1, 1)
        self.w_rx = nn.Parameter(dft_norm * sc + torch.randn(batch_size, num_nodes, dim, dim, device=device) * 1e-3, requires_grad=False)
        self.w_tx = nn.Parameter(dft_norm * sc + torch.randn(batch_size, num_nodes, dim, dim, device=device) * 1e-3, requires_grad=False)
        self.register_buffer("w_rx_flat_fp16", torch.empty((batch_size, dim, num_nodes * dim), dtype=torch.float16, device=device), persistent=False)
        self.register_buffer("w_tx_fp16", torch.empty_like(self.w_tx, dtype=torch.float16), persistent=False)
        self.normalize_weights(bus_w_scales)

    def sync_fp16(self, idx=None):
        with torch.no_grad():
            if idx is None:
                self.w_rx_flat_fp16.copy_(self.w_rx.data.permute(0, 2, 1, 3).reshape(self.B, self.D, self.N * self.D).half())
                self.w_tx_fp16.copy_(self.w_tx.data.half())
            else:
                pb = idx.shape[0] if isinstance(idx, torch.Tensor) else len(idx)
                self.w_rx_flat_fp16[idx] = self.w_rx.data[idx].permute(0, 2, 1, 3).reshape(pb, self.D, self.N * self.D).half()
                self.w_tx_fp16[idx] = self.w_tx.data[idx].half()

    def normalize_weights(self, bus_w_scales, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            sc = bus_w_scales.view(-1, 1, 1, 1)
            self.w_rx.data[sl] = crust_normalize(self.w_rx.data[sl], sc, min_ratio=self.crust_min_ratio, dim=-2)
            self.w_tx.data[sl] = crust_normalize(self.w_tx.data[sl], sc, min_ratio=self.crust_min_ratio, dim=-2)
            self.sync_fp16(idx)

    def read_p(self, bus, rx_slopes, rx_bounds, w_rx_flat_h, rx_jitter_p=None, k_rep: int = 1):
        PB = w_rx_flat_h.shape[0]
        if k_rep == 1:
            raw = torch.bmm(bus.half().unsqueeze(1), w_rx_flat_h).view(PB, self.N, self.D).float()
            sl, bd = rx_slopes.view(PB, 1, 1), rx_bounds.view(PB, 1, 1)
        else:
            b_3d = bus.half().view(k_rep, PB, self.D).permute(1, 0, 2).contiguous()
            raw = torch.bmm(b_3d, w_rx_flat_h).view(PB, k_rep, self.N, self.D).permute(1, 0, 2, 3).reshape(k_rep * PB, self.N, self.D).float()
            sl, bd = rx_slopes.repeat(k_rep).view(k_rep * PB, 1, 1), rx_bounds.repeat(k_rep).view(k_rep * PB, 1, 1)
        if rx_jitter_p is not None:
            raw = raw + rx_jitter_p
        return buntanh(raw, sl, bd)

    def emit_p(self, s_p, tx_slopes, tx_bounds, w_tx_h, tx_jitter_p=None, k_rep: int = 1):
        return _nodewise_linear_buntanh(s_p, w_tx_h, tx_slopes, tx_bounds, self.N, self.D, self.D, tx_jitter_p, k_rep)


class SplitChessNodeNet(nn.Module):
    def __init__(self, batch_size: int, agents_per_hp: int, hp_bank: HyperParamBank,
                 num_nodes=32, dim=32, input_dim=64, min_thinking_steps=2, settled_patience=2,
                 crust_min_ratio: float = 0.25, device="cuda"):
        super().__init__()
        self.B, self.K, self.G = batch_size, agents_per_hp, batch_size // agents_per_hp
        self.N, self.D, self.input_dim, self.device = num_nodes, dim, input_dim, device
        self.num_input_nodes, self.motor_nodes_count = 2, 4
        self.commit_node_idx = num_nodes - self.motor_nodes_count - 1
        self.min_thinking_steps, self.settled_patience, self.hp = min_thinking_steps, settled_patience, hp_bank
        self.crust_min_ratio = crust_min_ratio
        self.register_buffer("hp_ids", torch.arange(batch_size, device=device) // agents_per_hp)

        q_s, _ = torch.linalg.qr(torch.randn(batch_size, input_dim, self.num_input_nodes * dim, device=device))
        self.sensory_weight = nn.Parameter(q_s, requires_grad=False)
        self.w1 = SplitNodeParams3(batch_size, num_nodes, dim, dim * 2, self.hp.w1_scale[self.hp_ids], crust_min_ratio, device)
        self.router = SplitStigmergicFieldBus(batch_size, num_nodes, dim, self.hp.bus_w_scale[self.hp_ids], crust_min_ratio, device=device)

        geom_motor = fourier_spatial_basis_2d(dim=64, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        self.motor_enc_from = nn.Parameter(geom_motor.clone() + torch.randn_like(geom_motor) * 1e-3, requires_grad=False)
        self.motor_enc_to = nn.Parameter(geom_motor.clone() + torch.randn_like(geom_motor) * 1e-3, requires_grad=False)

        self.register_buffer("circ_1_0", make_circulant_matrix(dim, 1.0, 1.0, device=device))
        self.register_buffer("circ_0_25", make_circulant_matrix(dim, 1.0, 0.25, device=device))
        self.register_buffer("spatial_affinity", rbf_spatial_affinity_2d(self.hp.spatial_sigma, device=device))
        self.normalize_sensory_weight()
        self.normalize_motor_heads()
        self.sync_fp16_weights()

        self._compiled_step_p = self._step_p
        self._compiled_think_loop = self._think_loop
        self._compiled_dust_loss = self._dust_loss_p
        self._compiled_dust_upd_w1 = self._dust_upd_w1
        self._compiled_dust_upd_router = self._dust_upd_router
        self._reduce_overhead = False

    def sync_fp16_weights(self, idx=None):
        self.w1.sync_fp16(idx)
        self.router.sync_fp16(idx)

    def enable_step_compile(self):
        try:
            self._compiled_step_p = torch.compile(self._step_p, mode="reduce-overhead", dynamic=False)
            self._compiled_think_loop = torch.compile(self._think_loop, mode="reduce-overhead", dynamic=False)
            self._compiled_dust_loss = torch.compile(self._dust_loss_p, mode="reduce-overhead", dynamic=False)
            self._compiled_dust_upd_w1 = torch.compile(self._dust_upd_w1, mode="default", dynamic=False)
            self._compiled_dust_upd_router = torch.compile(self._dust_upd_router, mode="default", dynamic=False)
            self._reduce_overhead = True
        except Exception:
            self._reduce_overhead = False

    def normalize_sensory_weight(self, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            self.sensory_weight.data[sl] = crust_normalize(self.sensory_weight.data[sl], 1.0, min_ratio=self.crust_min_ratio, dim=-1)

    def normalize_motor_heads(self, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            self.motor_enc_from.data[sl] = crust_normalize(self.motor_enc_from.data[sl], 1.0, min_ratio=self.crust_min_ratio, dim=-2)
            self.motor_enc_to.data[sl] = crust_normalize(self.motor_enc_to.data[sl], 1.0, min_ratio=self.crust_min_ratio, dim=-2)

    def init_states(self, batch_size) -> AgentBuffers:
        return AgentBuffers(
            1e-4 * apply_spectral_filter(torch.randn(self.N, batch_size, self.D, device=self.device), 1.0, 1.0),
            1e-4 * apply_spectral_filter(torch.randn(self.N, batch_size, self.D, device=self.device), 1.0, 1.0),
            torch.full((self.N, batch_size), 0.05, device=self.device),
            torch.zeros((self.N, batch_size), device=self.device),
        )

    def project_sensory(self, env_in, agent_idx=None, sensory_jitter=None, k_rep: int = 1):
        sw = self.sensory_weight if agent_idx is None else self.sensory_weight[agent_idx]
        PB = sw.shape[0]
        raw_s = torch.bmm(env_in.view(k_rep, PB, self.input_dim).transpose(0, 1), sw).transpose(0, 1).reshape(k_rep * PB, self.num_input_nodes * self.D)
        if sensory_jitter is not None:
            raw_s = raw_s + sensory_jitter
        return F.softsign(raw_s.view(k_rep * PB, self.num_input_nodes, self.D).permute(1, 0, 2))

    def _project_motor_heads(self, state, agent_idx=None):
        PB, h_idx = (self.B, self.hp_ids) if agent_idx is None else (agent_idx.shape[0], self.hp_ids[agent_idx])
        mf, mt = (self.motor_enc_from, self.motor_enc_to) if agent_idx is None else (self.motor_enc_from[agent_idx], self.motor_enc_to[agent_idx])

        motor = state[-self.motor_nodes_count:, :, :].permute(1, 0, 2).reshape(PB, self.motor_nodes_count * self.D)
        nf, nt = F.normalize(motor[:, :64], p=2, dim=-1), F.normalize(motor[:, 64:128], p=2, dim=-1)
        nf_h, nt_h = nf.view(PB, 8, 8), nt.view(PB, 8, 8)
        hf = torch.bmm(nf_h.reshape(PB * 8, 1, 8), mf.view(PB * 8, 8, 64)).view(PB, 8, 64)
        ht = torch.bmm(nt_h.reshape(PB * 8, 1, 8), mt.view(PB * 8, 8, 64)).view(PB, 8, 64)
        aff_term = torch.sum(nf * nt, dim=-1, keepdim=True).unsqueeze(-1) * self.spatial_affinity[h_idx]
        logit_sc = self.hp.action_logit_scale[h_idx].view(PB, 1, 1)
        return nf_h, nt_h, hf, ht, aff_term, logit_sc

    @staticmethod
    def _logits_from_heads(hf, ht, aff_term, logit_sc):
        PB = hf.shape[0]
        lf, lt = hf.sum(dim=1), ht.sum(dim=1)
        pair = torch.bmm(hf.transpose(1, 2), ht) * (1.0 / math.sqrt(8.0))
        return ((lf.unsqueeze(2) + lt.unsqueeze(1) + pair + aff_term) * logit_sc).view(PB, 4096)

    def get_action_logits(self, state, agent_idx=None):
        _, _, hf, ht, aff_term, logit_sc = self._project_motor_heads(state, agent_idx)
        return self._logits_from_heads(hf, ht, aff_term, logit_sc)

    def _build_step_const(self, h_idx, PB: int, k_rep: int = 1):
        gamma_c = self.hp.gamma_coupling[h_idx].view(PB, 1)
        a_var = self.hp.a_variance[h_idx].view(PB, 1, 1)
        ent_coef = self.hp.entropic_coef[h_idx].view(PB, 1, 1)
        lp_alpha = self.hp.lp_alpha[h_idx].view(PB, 1)
        s_blend = self.hp.state_blend[h_idx].view(PB, 1, 1)
        b_blend = self.hp.bus_blend[h_idx].view(PB, 1)
        b_sens = self.hp.bus_sens_ratio[h_idx].view(PB, 1)
        f_thresh = self.hp.firing_thresh[h_idx].view(PB, 1, 1)

        if k_rep > 1:
            gamma_c, a_var, ent_coef = gamma_c.repeat(k_rep, 1), a_var.repeat(k_rep, 1, 1), ent_coef.repeat(k_rep, 1, 1)
            lp_alpha, s_blend, b_blend = lp_alpha.repeat(k_rep, 1), s_blend.repeat(k_rep, 1, 1), b_blend.repeat(k_rep, 1)
            b_sens, f_thresh = b_sens.repeat(k_rep, 1), f_thresh.repeat(k_rep, 1, 1)

        return (
            gamma_c * 0.5, torch.sqrt(a_var), gamma_c.unsqueeze(-1) * ent_coef,
            lp_alpha, 1.0 - lp_alpha, s_blend, b_blend, 1.0 - b_blend, b_sens, 1.0 - b_sens, f_thresh
        )

    def _broadcast_bus(self, emissions, bus, s_lat_p, step_const):
        _, _, _, _, _, _, b_blend, one_m_bb, b_sens, one_m_bs, f_thresh = step_const
        f_mask = (emissions.abs().mean(dim=-1, keepdim=True) > f_thresh).float()
        swarm_bc = (
            (emissions[:, self.num_input_nodes:, :] * f_mask[:, self.num_input_nodes:, :]).sum(dim=1)
            / (f_mask[:, self.num_input_nodes:, :].sum(dim=1) + 1.0)
        )
        return F.softsign(one_m_bb * bus + b_blend * (b_sens * s_lat_p.mean(dim=1) + one_m_bs * swarm_bc))

    def _eval_w1_loss(self, h_scale, s_lat_p, s_p, e_p, l_p, bus, eps,
                      w1_sub_h, w_rx_flat_h, rx_sl, rx_bd, w1_sl, w1_bd, step_const,
                      act_j_p=None, rx_j_p=None, noise_gate=1.0, k_rep: int = 1):
        gamma_half, std_a, ent_term, *_ = step_const
        perceived = self.router.read_p(bus, rx_sl, rx_bd, w_rx_flat_h, rx_jitter_p=rx_j_p, k_rep=k_rep)
        boredom = torch.pow(1.0 - torch.clamp(F.relu(l_p) / (e_p + 1e-6), 0.0, 1.0), gamma_half).unsqueeze(-1) * noise_gate
        tgt = perceived + std_a * torch.matmul(eps, self.circ_1_0) * boredom - ent_term * s_p * (1.0 - boredom)
        tgt = torch.cat([s_lat_p, F.softsign(tgt)[:, self.num_input_nodes:, :]], dim=1)
        mean, err_p = torch.chunk(self.w1.forward_p(s_p, w1_sl, w1_bd, w1_sub_h, act_jitter_p=act_j_p, k_rep=k_rep), 2, dim=-1)
        raw_mse_el = (mean - tgt).square()
        loss_w1 = (raw_mse_el + 0.1 * (err_p - torch.abs(tgt - mean)).square()) * h_scale
        return tgt, mean, err_p, raw_mse_el, loss_w1

    def _step_p(self, h_scale, s_lat_p, s_p, o_p, e_p, l_p, bus, w1_sub_h, w_rx_flat_h, w_tx_h,
                rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
                latched_emissions=None, act_j_p=None, rx_j_p=None, tx_j_p=None,
                noise_gate=1.0, tick_mask=None, v_latch_3d=1e9, k_rep: int = 1, has_j: bool = False):
        gamma_half, _, _, lp_alpha, one_m_lp, s_blend, *_ = step_const

        tgt, mean, err_p, raw_mse_el, loss_w1 = self._eval_w1_loss(
            h_scale, s_lat_p, s_p, e_p, l_p, bus, torch.randn_like(o_p),
            w1_sub_h, w_rx_flat_h, rx_sl, rx_bd, w1_sl, w1_bd, step_const,
            act_j_p=act_j_p, rx_j_p=rx_j_p, noise_gate=noise_gate, k_rep=k_rep
        )
        est_loss = err_p.square().mean(dim=(1, 2))
        cur_err = loss_w1.mean(dim=-1)
        n_err = e_p * one_m_lp + cur_err * lp_alpha
        n_lp = l_p * one_m_lp + torch.log((e_p + 1e-6) / (cur_err + 1e-6)) * lp_alpha

        omega = (h_scale - 1.0) * 0.5 * torch.pow(1.0 - torch.clamp(F.relu(n_lp) / (n_err + 1e-6), 0.0, 1.0), gamma_half).unsqueeze(-1) * noise_gate
        settled = F.softsign(s_p + s_blend * (tgt - s_p) + 0.05 * torch.matmul(torch.randn_like(tgt), self.circ_0_25) * omega)
        n_s_cand = torch.cat([s_lat_p, settled[:, self.num_input_nodes:, :]], dim=1)

        if tick_mask is not None:
            tm2 = tick_mask.squeeze(-1) > 0.5
            n_s = torch.where(tick_mask > 0.5, n_s_cand, s_p)
            n_err = torch.where(tm2, n_err, e_p)
            n_lp = torch.where(tm2, n_lp, l_p)
            latch_gate = tm2.unsqueeze(-1)
        else:
            n_s, latch_gate = n_s_cand, True

        raw_emissions = self.router.emit_p(n_s, tx_sl, tx_bd, w_tx_h, tx_jitter_p=tx_j_p, k_rep=k_rep)
        update_latch = (torch.norm(n_s - s_p, dim=-1, keepdim=True) < v_latch_3d) & latch_gate
        new_latched_emissions = raw_emissions if latched_emissions is None else torch.where(update_latch, raw_emissions, latched_emissions)
        new_bus = self._broadcast_bus(new_latched_emissions, bus, s_lat_p, step_const)

        v_out = loss_w1.mean(dim=-1, keepdim=True) if has_j else omega.squeeze(-1)
        return loss_w1.mean(dim=(1, 2)), n_s, mean, n_err, n_lp, v_out, new_bus, new_latched_emissions, raw_mse_el.mean(dim=(1, 2)), tgt, est_loss

    def _dust_loss_p(self, h_scale, s_lat_p, s_p, e_p, l_p, bus, w1_sub_h, w_rx_flat_h, w_tx_h,
                     rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
                     act_j_p=None, rx_j_p=None, tx_j_p=None, k_rep: int = 2):
        bus_eff = self._broadcast_bus(self.router.emit_p(s_p, tx_sl, tx_bd, w_tx_h, tx_jitter_p=tx_j_p, k_rep=k_rep), bus, s_lat_p, step_const) if tx_j_p is not None else bus
        pb = s_p.shape[0] // k_rep
        eps = torch.randn((pb, self.N, self.D), device=s_p.device, dtype=s_p.dtype)
        if k_rep > 1:
            eps = eps.repeat(k_rep, 1, 1)
        _, _, _, _, loss_w1 = self._eval_w1_loss(
            h_scale, s_lat_p, s_p, e_p, l_p, bus_eff, eps,
            w1_sub_h, w_rx_flat_h, rx_sl, rx_bd, w1_sl, w1_bd, step_const,
            act_j_p=act_j_p, rx_j_p=rx_j_p, noise_gate=1.0, k_rep=k_rep
        )
        return loss_w1.mean(dim=-1, keepdim=True).permute(1, 0, 2).contiguous()

    def _dust_upd_w1(self, w1_w, w1_h, s_traj, l_both, ds_w, xi, d_lr, w1_scale, active_mask,
                     dust_grad_clip: float, crust_min_ratio: float,
                     rms_eps: float = 1e-3, dust_wd: float = 0.1):
        lp, ln = l_both.chunk(2, dim=1)
        gh = dust_symmetric_grad(lp, ln, ds_w, xi, spike_guard=max(dust_grad_clip, 10.0))
        s_hungry = s_traj + somatic_hunger_switch(s_traj) + (torch.randn_like(s_traj) * gh.std(dim=-1, keepdim=True, correction=0) * 0.10)
        delta = rms_norm_delta(s_hungry.permute(1, 0, 2).unsqueeze(-1) * gh.permute(1, 0, 2).unsqueeze(-2), floor=rms_eps)

        lr4 = d_lr.view(-1, 1, 1, 1)
        w_new = w1_w * weight_decay_shrink(lr4, dust_wd) - lr4 * delta
        w_sc = w1_scale.view(-1, 1, 1, 1)
        w_upd = torch.cat([
            crust_normalize(w_new[..., :self.D], w_sc, min_ratio=crust_min_ratio, dim=-2),
            ball_normalize(w_new[..., self.D:], w_sc, dim=-2),
        ], dim=-1)
        w_final = torch.where(active_mask.view(-1, 1, 1, 1), w_upd, w1_w)
        w1_w.copy_(w_final)
        w1_h.copy_(w_final.half())

    def _dust_upd_router(self, sw_w, w_rx_w, w_rx_flat_h, w_tx_w, w_tx_h, s_in, lat, s_traj, l_both,
                         ds_s, ds_r, xi_s, xi_rx, xi_tx, d_lr, bsc, active_mask, sw_active_mask,
                         dust_grad_clip: float, crust_min_ratio: float,
                         rms_eps: float = 1e-3, dust_wd: float = 0.1):
        PB, N, D, _ = w_rx_w.shape
        num_in = lat.shape[0]
        spike_guard = max(dust_grad_clip, 10.0)
        lp, ln = l_both.chunk(2, dim=1)
        d_tgt = lp - ln
        sw_m3, am4 = sw_active_mask.view(PB, 1, 1), active_mask.view(PB, 1, 1, 1)
        lr3, lr4 = d_lr.view(PB, 1, 1), d_lr.view(PB, 1, 1, 1)
        wd_shrink_3d, wd_shrink_4d = weight_decay_shrink(lr3, dust_wd), weight_decay_shrink(lr4, dust_wd)
        bsc4 = bsc.view(PB, 1, 1, 1)

        d_tgt_s = d_tgt[:num_in].permute(1, 0, 2).expand(PB, num_in, D).reshape(PB, num_in * D)
        g_s = dust_symmetric_grad(d_tgt_s, 0.0, ds_s, xi_s, spike_guard=spike_guard)
        sw_delta = rms_norm_delta(torch.bmm(s_in.unsqueeze(2), g_s.unsqueeze(1)), floor=rms_eps)
        sw_new = sw_w * wd_shrink_3d - lr3 * sw_delta
        sw_w.copy_(torch.where(sw_m3, crust_normalize(sw_new, 1.0, min_ratio=crust_min_ratio, dim=-1), sw_w))

        bus_2d = lat.mean(dim=0)
        g_rx = dust_symmetric_grad(d_tgt, 0.0, ds_r, xi_rx, spike_guard=spike_guard)
        g_tx = dust_symmetric_grad(d_tgt, 0.0, ds_r, xi_tx, spike_guard=spike_guard)
        s_hungry_tx = s_traj + somatic_hunger_switch(s_traj) + (torch.randn_like(s_traj) * d_tgt.abs() * 0.10)

        rx_node_mask = (torch.arange(N, device=w_rx_w.device) >= num_in).view(1, N, 1, 1)
        rx_delta_raw = (bus_2d.view(PB, 1, D, 1) * g_rx.permute(1, 0, 2).unsqueeze(-2)) * rx_node_mask
        rx_new = crust_normalize(w_rx_w * wd_shrink_4d - lr4 * (rms_norm_delta(rx_delta_raw, floor=rms_eps) * rx_node_mask), bsc4, min_ratio=crust_min_ratio, dim=-2)
        rx_final = torch.where(am4, rx_new, w_rx_w)
        w_rx_w.copy_(rx_final)
        w_rx_flat_h.copy_(rx_final.permute(0, 2, 1, 3).reshape(PB, D, N * D).half())

        tx_delta = rms_norm_delta(s_hungry_tx.permute(1, 0, 2).unsqueeze(-1) * g_tx.permute(1, 0, 2).unsqueeze(-2), floor=rms_eps)
        tx_new = crust_normalize(w_tx_w * wd_shrink_4d - lr4 * tx_delta, bsc4, min_ratio=crust_min_ratio, dim=-2)
        tx_final = torch.where(am4, tx_new, w_tx_w)
        w_tx_w.copy_(tx_final)
        w_tx_h.copy_(tx_final.half())

    def _think_step(self, is_first_step: bool, can_commit: bool, h_scale, s_lat_p, c_s, c_o, c_e, c_p, bus, latched_em,
                    latched_s, prev_s, last_tgt, acc_l, acc_est_l, acc_raw_mse, acc_v, acc_s,
                    committed, has_settled, best_cert, think_counts, cooldown, settled_counter, motor_streak,
                    w1_sub_h, w_rx_flat_h, w_tx_h, rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
                    tick_mask, settled_vel_thresh, dirac_pulse_sigma_3d, cooldown_steps_hp,
                    coasting_vel_thresh, v_latch, v_latch_3d, commit_quorum, commit_action_patience, firing_thresh):
        active_mask = ~committed
        active_3d, active_2d = active_mask.view(-1, 1, 1), active_mask.view(-1, 1)

        overall_vel = torch.norm(c_s - prev_s, dim=-1).mean(dim=1)
        if not is_first_step:
            settled_counter = torch.where(
                active_mask & (overall_vel < settled_vel_thresh) & (cooldown == 0),
                settled_counter + 1, torch.zeros_like(settled_counter)
            )

        noise_gate = torch.where((cooldown > 0) | ((not is_first_step) & (overall_vel > coasting_vel_thresh)), 0.0, 1.0).view(-1, 1, 1)
        cooldown = torch.clamp(cooldown - 1, min=0)
        prev_s_out = c_s.clone()

        sl_b, next_s, next_o, next_e, next_p, sv_b, next_bus, next_latched_em, raw_mse_b, tgt_b, est_l_b = self._step_p(
            h_scale, s_lat_p, c_s, c_o, c_e, c_p, bus, w1_sub_h, w_rx_flat_h, w_tx_h,
            rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
            latched_emissions=latched_em, noise_gate=noise_gate, tick_mask=tick_mask, v_latch_3d=v_latch_3d, k_rep=1, has_j=False
        )

        c_s = torch.where(active_3d, next_s, c_s)
        c_o = torch.where(active_3d, next_o, c_o)
        c_e = torch.where(active_2d, next_e, c_e)
        c_p = torch.where(active_2d, next_p, c_p)
        bus = torch.where(active_2d, next_bus, bus)
        latched_em = torch.where(active_3d, next_latched_em, latched_em)

        af = active_mask.float()
        think_counts = think_counts + active_mask.long()
        acc_l = acc_l + sl_b * af
        acc_est_l = acc_est_l + est_l_b * af
        acc_raw_mse = acc_raw_mse + raw_mse_b * af
        acc_v = acc_v + sv_b * active_2d
        acc_s = acc_s + c_s * active_3d
        last_tgt = torch.where(active_3d, tgt_b, last_tgt)

        node_vel = torch.norm(c_s - prev_s_out, dim=-1)
        motor_vel = node_vel[:, -self.motor_nodes_count:].mean(dim=1)
        commit_vel = node_vel[:, self.commit_node_idx]
        quorum_ratio = (node_vel[:, self.num_input_nodes:] < v_latch.view(-1, 1)).float().mean(dim=1)
        cur_cert = quorum_ratio / (1.0 + raw_mse_b)

        motor_settled = active_mask & (motor_vel < v_latch) & (cooldown == 0)
        motor_streak = torch.where(motor_settled, motor_streak + 1, torch.where(active_mask, torch.zeros_like(motor_streak), motor_streak))
        save_settled = motor_settled & ((~has_settled) | (cur_cert >= best_cert))
        latched_s = torch.where(save_settled.view(-1, 1, 1), c_s, latched_s)
        best_cert = torch.where(save_settled, cur_cert, best_cert)
        has_settled = has_settled | motor_settled

        nodes_ready = (quorum_ratio >= commit_quorum) & (motor_vel < v_latch) & (commit_vel < v_latch) & (cooldown == 0)
        if can_commit:
            should_commit = active_mask & nodes_ready & (motor_streak >= commit_action_patience)
            latched_s = torch.where(should_commit.view(-1, 1, 1), c_s, latched_s)
            best_cert = torch.where(should_commit, cur_cert, best_cert)
            has_settled = has_settled | should_commit
            committed = committed | should_commit
        else:
            committed = committed.clone()

        trigger_pulse = (~committed) & (settled_counter >= self.settled_patience) & (~nodes_ready)
        save_pre_kick = trigger_pulse & (~has_settled)
        latched_s = torch.where(save_pre_kick.view(-1, 1, 1), c_s, latched_s)
        best_cert = torch.where(save_pre_kick, cur_cert, best_cert)
        has_settled = has_settled | trigger_pulse

        c_s = torch.where(trigger_pulse.view(-1, 1, 1), F.softsign(c_s + torch.randn_like(c_s) * dirac_pulse_sigma_3d), c_s)
        cooldown = torch.where(trigger_pulse, cooldown_steps_hp, cooldown)
        settled_counter = torch.where(trigger_pulse, torch.zeros_like(settled_counter), settled_counter)
        motor_streak = torch.where(trigger_pulse, torch.zeros_like(motor_streak), motor_streak)

        return (c_s, c_o, c_e, c_p, bus, latched_em, latched_s, prev_s_out, last_tgt,
                acc_l, acc_est_l, acc_raw_mse, acc_v, acc_s,
                committed, has_settled, best_cert, think_counts, cooldown, settled_counter, motor_streak)

    def _think_loop(self, thinking_steps: int, h_scale, s_lat_p, s_p, o_p, e_p, l_p, bus,
                    w1_sub_h, w_rx_flat_h, w_tx_h, rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
                    settled_vel_thresh, dirac_pulse_sigma_3d, cooldown_steps_hp,
                    coasting_vel_thresh, poisson_tick_prob, v_latch, v_latch_3d,
                    commit_quorum, commit_action_patience, firing_thresh):
        PB = s_p.shape[0]
        c_s, c_o, c_e, c_p = s_p.clone(), o_p.clone(), e_p.clone(), l_p.clone()
        latched_s, prev_s, last_tgt = c_s.clone(), c_s.clone(), c_s.clone()
        latched_em = self.router.emit_p(c_s, tx_sl, tx_bd, w_tx_h, k_rep=1)

        acc_l, acc_est_l, acc_raw_mse = torch.zeros(PB, device=s_p.device), torch.zeros(PB, device=s_p.device), torch.zeros(PB, device=s_p.device)
        acc_v, acc_s = torch.zeros((PB, self.N), device=s_p.device), torch.zeros_like(c_s)
        committed, has_settled = torch.zeros(PB, dtype=torch.bool, device=s_p.device), torch.zeros(PB, dtype=torch.bool, device=s_p.device)
        best_cert = torch.full((PB,), -1e9, device=s_p.device)
        think_counts, cooldown, settled_counter, motor_streak = (
            torch.zeros(PB, dtype=torch.long, device=s_p.device),
            torch.zeros(PB, dtype=torch.long, device=s_p.device),
            torch.zeros(PB, dtype=torch.long, device=s_p.device),
            torch.zeros(PB, dtype=torch.long, device=s_p.device),
        )

        n_hidden_async = self.N - self.num_input_nodes - self.motor_nodes_count - 1
        ones_in = torch.ones((thinking_steps, PB, self.num_input_nodes, 1), device=s_p.device)
        ones_out = torch.ones((thinking_steps, PB, self.motor_nodes_count + 1, 1), device=s_p.device)
        hid_ticks = (torch.rand((thinking_steps, PB, n_hidden_async, 1), device=s_p.device) < poisson_tick_prob.view(1, PB, 1, 1)).float()
        all_ticks = torch.cat([ones_in, hid_ticks, ones_out], dim=2)

        state_tup = (c_s, c_o, c_e, c_p, bus, latched_em, latched_s, prev_s, last_tgt,
                     acc_l, acc_est_l, acc_raw_mse, acc_v, acc_s,
                     committed, has_settled, best_cert, think_counts, cooldown, settled_counter, motor_streak)

        for step in range(thinking_steps):
            state_tup = self._think_step(
                step == 0, (step + 1) >= self.min_thinking_steps,
                h_scale, s_lat_p, *state_tup,
                w1_sub_h, w_rx_flat_h, w_tx_h, rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
                all_ticks[step], settled_vel_thresh, dirac_pulse_sigma_3d, cooldown_steps_hp,
                coasting_vel_thresh, v_latch, v_latch_3d, commit_quorum, commit_action_patience, firing_thresh
            )

        (c_s, c_o, c_e, c_p, bus, latched_em, latched_s, prev_s, last_tgt,
         acc_l, acc_est_l, acc_raw_mse, acc_v, acc_s,
         committed, has_settled, best_cert, think_counts, cooldown, settled_counter, motor_streak) = state_tup

        latched_s = torch.where((~committed & ~has_settled).view(PB, 1, 1), c_s, latched_s)
        tc_f = think_counts.clamp(min=1).float()
        return (
            acc_l / tc_f,
            latched_s.permute(1, 0, 2).contiguous(),
            c_o.permute(1, 0, 2).contiguous(),
            c_e.permute(1, 0).contiguous(),
            c_p.permute(1, 0).contiguous(),
            (acc_v.permute(1, 0) / tc_f.view(1, PB)).contiguous(),
            (acc_s.permute(1, 0, 2) / tc_f.view(1, PB, 1)).contiguous(),
            think_counts,
            acc_raw_mse / tc_f,
            last_tgt.permute(1, 0, 2).contiguous(),
            acc_est_l / tc_f,
        )

    def _prepare_step_inputs(self, env_in, threat, state, err_ema, lp_ema, out=None, agent_idx=None,
                             act_jitter=None, rx_jitter=None, tx_jitter=None, sensory_jitter=None,
                             precomputed_latents=None, pre_weights=None):
        is_full = agent_idx is None
        PB_orig = self.B if is_full else agent_idx.shape[0]
        k_rep = env_in.shape[0] // PB_orig
        PB = self.B
        pad_n = PB - PB_orig

        if pre_weights is None:
            w1_sub_h = self.w1.weight_fp16 if is_full else self.w1.weight_fp16[agent_idx]
            w_rx_flat_h = self.router.w_rx_flat_fp16 if is_full else self.router.w_rx_flat_fp16[agent_idx]
            w_tx_h = self.router.w_tx_fp16 if is_full else self.router.w_tx_fp16[agent_idx]
        else:
            w1_sub_h, w_rx_flat_h, w_tx_h = pre_weights

        if pad_n > 0:
            if is_full:
                agent_idx = torch.arange(self.B, device=self.device)
            agent_idx = pad_replicated_batch(agent_idx, 0, PB_orig, pad_n, 1)
            w1_sub_h = pad_replicated_batch(w1_sub_h, 0, PB_orig, pad_n, 1)
            w_rx_flat_h = pad_replicated_batch(w_rx_flat_h, 0, PB_orig, pad_n, 1)
            w_tx_h = pad_replicated_batch(w_tx_h, 0, PB_orig, pad_n, 1)
            env_in = pad_replicated_batch(env_in, 0, PB_orig, pad_n, k_rep)
            threat = pad_replicated_batch(threat, 0, PB_orig, pad_n, k_rep)
            state = pad_replicated_batch(state, 1, PB_orig, pad_n, k_rep)
            err_ema = pad_replicated_batch(err_ema, 1, PB_orig, pad_n, k_rep)
            lp_ema = pad_replicated_batch(lp_ema, 1, PB_orig, pad_n, k_rep)
            if out is not None:
                out = pad_replicated_batch(out, 1, PB_orig, pad_n, k_rep)
            if precomputed_latents is not None:
                precomputed_latents = pad_replicated_batch(precomputed_latents, 1, PB_orig, pad_n, k_rep)
            if act_jitter is not None:
                act_jitter = pad_replicated_batch(act_jitter, 1, PB_orig, pad_n, k_rep)
            if rx_jitter is not None:
                rx_jitter = pad_replicated_batch(rx_jitter, 1, PB_orig, pad_n, k_rep)
            if tx_jitter is not None:
                tx_jitter = pad_replicated_batch(tx_jitter, 1, PB_orig, pad_n, k_rep)
            if sensory_jitter is not None:
                sensory_jitter = pad_replicated_batch(sensory_jitter, 0, PB_orig, pad_n, k_rep)

        h_idx = self.hp_ids if (is_full and pad_n == 0) else self.hp_ids[agent_idx]
        rx_sl, rx_bd = self.hp.rx_slope[h_idx], self.hp.rx_bound[h_idx]
        w1_sl, w1_bd = self.hp.w1_slope[h_idx], self.hp.w1_bound[h_idx]
        tx_sl, tx_bd = self.hp.tx_slope[h_idx], self.hp.tx_bound[h_idx]
        step_const = self._build_step_const(h_idx, PB, k_rep=k_rep)
        h_scale = (1.0 + 2.0 * threat).view(k_rep * PB, 1, 1)

        lat_n = precomputed_latents if precomputed_latents is not None else self.project_sensory(
            env_in, None if (is_full and pad_n == 0) else agent_idx, sensory_jitter=sensory_jitter, k_rep=k_rep
        )
        s_lat_p = lat_n.permute(1, 0, 2).contiguous()
        s_p = state.permute(1, 0, 2).contiguous()
        o_p = None if out is None else out.permute(1, 0, 2).contiguous()
        e_p = err_ema.permute(1, 0).contiguous()
        l_p = lp_ema.permute(1, 0).contiguous()
        bus = s_lat_p.mean(dim=1)
        act_j_p = None if act_jitter is None else act_jitter.permute(1, 0, 2).contiguous()
        rx_j_p = None if rx_jitter is None else rx_jitter.permute(1, 0, 2).contiguous()
        tx_j_p = None if tx_jitter is None else tx_jitter.permute(1, 0, 2).contiguous()

        return (
            PB_orig, PB, k_rep, h_idx, h_scale, s_lat_p, s_p, o_p, e_p, l_p, bus,
            w1_sub_h, w_rx_flat_h, w_tx_h, rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd,
            step_const, act_j_p, rx_j_p, tx_j_p,
        )

    def dust_loss(self, env_in, threat, state, err_ema, lp_ema, agent_idx=None,
                  act_jitter=None, rx_jitter=None, tx_jitter=None, sensory_jitter=None, precomputed_latents=None):
        (
            PB_orig, PB, k_rep, _, h_scale, s_lat_p, s_p, _, e_p, l_p, bus,
            w1_sub_h, w_rx_flat_h, w_tx_h, rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd,
            step_const, act_j_p, rx_j_p, tx_j_p,
        ) = self._prepare_step_inputs(
            env_in, threat, state, err_ema, lp_ema, agent_idx=agent_idx,
            act_jitter=act_jitter, rx_jitter=rx_jitter, tx_jitter=tx_jitter,
            sensory_jitter=sensory_jitter, precomputed_latents=precomputed_latents
        )
        if self._reduce_overhead:
            torch.compiler.cudagraph_mark_step_begin()
        l_both = self._compiled_dust_loss(
            h_scale, s_lat_p, s_p, e_p, l_p, bus, w1_sub_h, w_rx_flat_h, w_tx_h,
            rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
            act_j_p=act_j_p, rx_j_p=rx_j_p, tx_j_p=tx_j_p, k_rep=k_rep
        )
        return unpad_replicated_batch(l_both, 1, PB_orig, PB, k_rep).clone()

    def forward(self, env_in, threat, state, out, err_ema, lp_ema, agent_idx=None, thinking_steps=1,
                act_jitter=None, rx_jitter=None, tx_jitter=None, sensory_jitter=None,
                precomputed_latents=None, pre_weights=None):
        (
            PB_orig, PB, k_rep, h_idx, h_scale, s_lat_p, s_p, o_p, e_p, l_p, bus,
            w1_sub_h, w_rx_flat_h, w_tx_h, rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd,
            step_const, act_j_p, rx_j_p, tx_j_p,
        ) = self._prepare_step_inputs(
            env_in, threat, state, err_ema, lp_ema, out=out, agent_idx=agent_idx,
            act_jitter=act_jitter, rx_jitter=rx_jitter, tx_jitter=tx_jitter,
            sensory_jitter=sensory_jitter, precomputed_latents=precomputed_latents,
            pre_weights=pre_weights
        )

        if thinking_steps <= 1:
            has_j = any(x is not None for x in (act_jitter, rx_jitter, tx_jitter, sensory_jitter))
            if self._reduce_overhead:
                torch.compiler.cudagraph_mark_step_begin()
            l, s, o, e, p, v, _, _, raw_mse, cur_tgt, est_l = self._compiled_step_p(
                h_scale, s_lat_p, s_p, o_p, e_p, l_p, bus, w1_sub_h, w_rx_flat_h, w_tx_h,
                rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
                act_j_p=act_j_p, rx_j_p=rx_j_p, tx_j_p=tx_j_p,
                noise_gate=1.0, tick_mask=None, v_latch_3d=1e9, k_rep=k_rep, has_j=has_j
            )
            v_ret = v.permute(1, 0, 2).contiguous() if has_j else v.permute(1, 0).contiguous()
            return (
                unpad_replicated_batch(l, 0, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(s.permute(1, 0, 2).contiguous(), 1, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(o.permute(1, 0, 2).contiguous(), 1, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(e.permute(1, 0).contiguous(), 1, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(p.permute(1, 0).contiguous(), 1, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(v_ret, 1, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(s.permute(1, 0, 2).contiguous(), 1, PB_orig, PB, k_rep).clone(),
                torch.ones(PB_orig, dtype=torch.long, device=self.device),
                unpad_replicated_batch(raw_mse, 0, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(cur_tgt.permute(1, 0, 2).contiguous(), 1, PB_orig, PB, k_rep).clone(),
                unpad_replicated_batch(est_l, 0, PB_orig, PB, k_rep).clone(),
            )

        if self._reduce_overhead:
            torch.compiler.cudagraph_mark_step_begin()
        ret = self._compiled_think_loop(
            thinking_steps, h_scale, s_lat_p, s_p, o_p, e_p, l_p, bus,
            w1_sub_h, w_rx_flat_h, w_tx_h, rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
            self.hp.settled_vel_thresh[h_idx], self.hp.dirac_pulse_sigma[h_idx].view(PB, 1, 1), self.hp.cooldown_steps[h_idx],
            self.hp.coasting_vel_thresh[h_idx], self.hp.poisson_tick_prob[h_idx], self.hp.v_latch[h_idx], self.hp.v_latch[h_idx].view(PB, 1, 1),
            self.hp.commit_quorum[h_idx], self.hp.commit_action_patience[h_idx], self.hp.firing_thresh[h_idx]
        )
        (l_avg, s_latched, o_out, e_out, p_out, v_avg, s_traj, tc_out, raw_mse_avg, t_out, est_l_avg) = ret
        return (
            l_avg[:PB_orig].clone(),
            s_latched[:, :PB_orig, :].clone(),
            o_out[:, :PB_orig, :].clone(),
            e_out[:, :PB_orig].clone(),
            p_out[:, :PB_orig].clone(),
            v_avg[:, :PB_orig].clone(),
            s_traj[:, :PB_orig, :].clone(),
            tc_out[:PB_orig].clone(),
            raw_mse_avg[:PB_orig].clone(),
            t_out[:, :PB_orig, :].clone(),
            est_l_avg[:PB_orig].clone(),
        )


# ==========================================
# 6. SPLIT-WEIGHT DUST PLY OPTIMIZER
# ==========================================
def _apply_motor_update(raw_m, idx, signal_3d, elig_mf_sub, elig_mt_sub, m_lr, dust_grad_clip,
                        rms_eps=1e-3, dust_wd=0.1):
    g_mf = rms_norm_delta(signal_3d * elig_mf_sub, floor=rms_eps)
    g_mt = rms_norm_delta(signal_3d * elig_mt_sub, floor=rms_eps)
    lr = m_lr.view(-1, 1, 1)
    wd_shrink = weight_decay_shrink(lr, dust_wd)

    if idx is None:
        mf_cur, mt_cur = raw_m.motor_enc_from.data, raw_m.motor_enc_to.data
        mf_new = crust_normalize(mf_cur * wd_shrink - lr * project_to_sphere_tangent(g_mf, mf_cur, dim=-2), 1.0, min_ratio=raw_m.crust_min_ratio, dim=-2)
        mt_new = crust_normalize(mt_cur * wd_shrink - lr * project_to_sphere_tangent(g_mt, mt_cur, dim=-2), 1.0, min_ratio=raw_m.crust_min_ratio, dim=-2)
        upd_mask = (m_lr > 0).view(-1, 1, 1)
        raw_m.motor_enc_from.data.copy_(torch.where(upd_mask, mf_new, mf_cur))
        raw_m.motor_enc_to.data.copy_(torch.where(upd_mask, mt_new, mt_cur))
    else:
        mf_cur, mt_cur = raw_m.motor_enc_from.data[idx], raw_m.motor_enc_to.data[idx]
        raw_m.motor_enc_from.data[idx] = crust_normalize(mf_cur * wd_shrink - lr * project_to_sphere_tangent(g_mf, mf_cur, dim=-2), 1.0, min_ratio=raw_m.crust_min_ratio, dim=-2)
        raw_m.motor_enc_to.data[idx] = crust_normalize(mt_cur * wd_shrink - lr * project_to_sphere_tangent(g_mt, mt_cur, dim=-2), 1.0, min_ratio=raw_m.crust_min_ratio, dim=-2)


def _maybe_apply_motor_surprise(raw_m, idx, raw_mse, prev_est, motor_mask, elig_mf_sub, elig_mt_sub, m_lr, dust_grad_clip):
    if elig_mf_sub is None or prev_est is None:
        return
    has_prev = (prev_est > 0) if motor_mask is None else (motor_mask & (prev_est > 0))
    surprise = torch.where(has_prev, torch.clamp(0.05 * (raw_mse - prev_est) / (prev_est + 1e-4), -2.0, 2.0), 0.0).view(-1, 1, 1)
    _apply_motor_update(raw_m, idx, surprise, elig_mf_sub, elig_mt_sub, torch.where(has_prev, m_lr, 0.0), dust_grad_clip)


def _sample_perturbed_motor_actions(raw_m, state, th, legal_mask, agent_idx=None, compute_clean: bool = False):
    dev = state.device
    nf_h, nt_h, hf, ht, aff_term, logit_sc = raw_m._project_motor_heads(state, agent_idx)
    PB = hf.shape[0]
    h_idx = raw_m.hp_ids if agent_idx is None else raw_m.hp_ids[agent_idx]
    ds = raw_m.hp.dust_sigma[h_idx]

    clean_actions = torch.argmax(raw_m._logits_from_heads(hf, ht, aff_term, logit_sc) + legal_mask, dim=-1) if compute_clean else None
    vf, vt = torch.randn(PB, 8, 64, device=dev), torch.randn(PB, 8, 64, device=dev)
    pert_scale = (ds.view(PB, 1, 1) * (1.0 + 4.0 * (th / (raw_m.hp.noise_cap[h_idx] + 1e-6)).view(PB, 1, 1))) * (1.0 / math.sqrt(8.0))
    pert_logits = raw_m._logits_from_heads(hf + pert_scale * vf, ht + pert_scale * vt, aff_term, logit_sc)
    return torch.argmax(pert_logits + legal_mask, dim=-1), clean_actions, nf_h, nt_h, vf, vt


def think_and_act_ply_full(model, s_in, th, bufs: AgentBuffers, legal_mask, motor_mask,
                           thinking_steps=32, dust_grad_clip=1.0,
                           eligs: EligBuffers | None = None, timing_acc=None):
    """Phase 1: think + motor surprise + action sampling."""
    global PLY_STEP_COUNTER
    PLY_STEP_COUNTER += 1
    dev = s_in.device
    raw_m = unwrap_model(model)
    m_lr = raw_m.hp.motor_dust_lr[raw_m.hp_ids]

    t0 = _tic(timing_acc, dev)
    with torch.no_grad():
        lat = raw_m.project_sensory(s_in)

    cur_loss, n_s, n_o, n_e, n_l, omgs, s_traj, think_counts, raw_mse, last_tgt, cur_est_loss = model(
        s_in, th, bufs.s, bufs.o, bufs.e, bufs.l, agent_idx=None,
        thinking_steps=thinking_steps, precomputed_latents=lat
    )
    t0 = _toc(timing_acc, "think", t0, dev)

    _maybe_apply_motor_surprise(
        raw_m, None, raw_mse, None if eligs is None else eligs.pest, motor_mask,
        None if eligs is None else eligs.mf, None if eligs is None else eligs.mt,
        m_lr, dust_grad_clip
    )
    t0 = _toc(timing_acc, "motor", t0, dev)

    actions, clean_actions, nf_h, nt_h, vf, vt = _sample_perturbed_motor_actions(
        raw_m, n_s, th, legal_mask, agent_idx=None, compute_clean=True
    )
    if eligs is not None:
        eligs.update_(None, nf_h, nt_h, vf, vt, cur_est_loss)
    _toc(timing_acc, "act", t0, dev)

    next_bufs = AgentBuffers(n_s, n_o, n_e, n_l)
    return actions, clean_actions, next_bufs, cur_loss.detach(), omgs.mean(dim=0), s_traj, think_counts, raw_mse.detach(), last_tgt.detach(), lat


def dust_update_ply_full(model, s_in_dust, lat_dust, th, s_traj, n_e, n_l,
                         dust_active_mask, sw_active_mask, dust_grad_clip=1.0, timing_acc=None,
                         agent_idx=None):
    """Phase 2: DUST weight update, optionally localized to agent_idx."""
    dev = s_in_dust.device
    raw_m = unwrap_model(model)
    is_full = agent_idx is None
    PB = raw_m.B if is_full else agent_idx.shape[0]
    h_idx = raw_m.hp_ids if is_full else raw_m.hp_ids[agent_idx]
    ds, d_lr = raw_m.hp.dust_sigma[h_idx], raw_m.hp.dust_lr[h_idx]

    t0 = _tic(timing_acc, dev)
    in2, th2, s2, e2, l2 = s_in_dust.repeat(2, 1), th.repeat(2), s_traj.repeat(1, 2, 1), n_e.repeat(1, 2), n_l.repeat(1, 2)

    if ((PLY_STEP_COUNTER - 1) // 2) % 2 == 0:
        xi = torch.randn(raw_m.N, PB, raw_m.D * 2, device=dev)
        ds_w = ds.view(1, PB, 1)
        l_both = raw_m.dust_loss(
            in2, th2, s2, e2, l2, agent_idx=agent_idx,
            act_jitter=torch.cat([ds_w * xi, -ds_w * xi], dim=1),
            precomputed_latents=lat_dust.repeat(1, 2, 1),
        )
        if is_full:
            raw_m._compiled_dust_upd_w1(
                raw_m.w1.weight.data, raw_m.w1.weight_fp16, s_traj, l_both, ds_w, xi,
                d_lr, raw_m.hp.w1_scale[h_idx], dust_active_mask, dust_grad_clip, raw_m.crust_min_ratio
            )
        else:
            w_w, w_h = raw_m.w1.weight.data[agent_idx], raw_m.w1.weight_fp16[agent_idx]
            raw_m._compiled_dust_upd_w1(
                w_w, w_h, s_traj, l_both, ds_w, xi,
                d_lr, raw_m.hp.w1_scale[h_idx], dust_active_mask, dust_grad_clip, raw_m.crust_min_ratio
            )
            raw_m.w1.weight.data[agent_idx] = w_w
            raw_m.w1.sync_fp16(agent_idx)
    else:
        xi_s = torch.randn(PB, raw_m.num_input_nodes * raw_m.D, device=dev)
        xi_rx = torch.randn(raw_m.N, PB, raw_m.D, device=dev)
        xi_tx = torch.randn(raw_m.N, PB, raw_m.D, device=dev)
        ds_s, ds_r = ds.view(PB, 1), ds.view(1, PB, 1)

        l_both = raw_m.dust_loss(
            in2, th2, s2, e2, l2, agent_idx=agent_idx,
            sensory_jitter=torch.cat([ds_s * xi_s, -ds_s * xi_s], dim=0),
            rx_jitter=torch.cat([ds_r * xi_rx, -ds_r * xi_rx], dim=1),
            tx_jitter=torch.cat([ds_r * xi_tx, -ds_r * xi_tx], dim=1),
        )
        if is_full:
            raw_m._compiled_dust_upd_router(
                raw_m.sensory_weight.data, raw_m.router.w_rx.data, raw_m.router.w_rx_flat_fp16,
                raw_m.router.w_tx.data, raw_m.router.w_tx_fp16,
                s_in_dust, lat_dust, s_traj, l_both, ds_s, ds_r, xi_s, xi_rx, xi_tx,
                d_lr, raw_m.hp.bus_w_scale[h_idx], dust_active_mask, sw_active_mask, dust_grad_clip, raw_m.crust_min_ratio
            )
        else:
            sw_w = raw_m.sensory_weight.data[agent_idx]
            rx_w, rx_h = raw_m.router.w_rx.data[agent_idx], raw_m.router.w_rx_flat_fp16[agent_idx]
            tx_w, tx_h = raw_m.router.w_tx.data[agent_idx], raw_m.router.w_tx_fp16[agent_idx]
            raw_m._compiled_dust_upd_router(
                sw_w, rx_w, rx_h, tx_w, tx_h,
                s_in_dust, lat_dust, s_traj, l_both, ds_s, ds_r, xi_s, xi_rx, xi_tx,
                d_lr, raw_m.hp.bus_w_scale[h_idx], dust_active_mask, sw_active_mask, dust_grad_clip, raw_m.crust_min_ratio
            )
            raw_m.sensory_weight.data[agent_idx] = sw_w
            raw_m.router.w_rx.data[agent_idx] = rx_w
            raw_m.router.w_tx.data[agent_idx] = tx_w
            raw_m.router.sync_fp16(agent_idx)

    _toc(timing_acc, "dust", t0, dev)


def deliberate_and_train_ply(model, s_in, th, full_bufs: AgentBuffers, active_idx, legal_mask_sub,
                             thinking_steps=32, dust_grad_clip=1.0, eligs: EligBuffers | None = None,
                             timing_acc=None):
    """Subset-indexed path delegating DUST updates directly to compiled kernels."""
    global PLY_STEP_COUNTER
    PLY_STEP_COUNTER += 1
    dev = s_in.device
    raw_m = unwrap_model(model)
    PB = active_idx.shape[0]
    h_idx = raw_m.hp_ids[active_idx]
    m_lr = raw_m.hp.motor_dust_lr[h_idx]

    sub_bufs = full_bufs.slice(active_idx)
    with torch.no_grad():
        lat = raw_m.project_sensory(s_in, active_idx)

    t0 = _tic(timing_acc, dev)
    cur_loss, n_s, n_o, n_e, n_l, omgs, s_traj, think_counts, raw_mse, last_tgt, cur_est_loss = model(
        s_in, th, sub_bufs.s, sub_bufs.o, sub_bufs.e, sub_bufs.l, agent_idx=active_idx,
        thinking_steps=thinking_steps, precomputed_latents=lat
    )
    t0 = _toc(timing_acc, "think", t0, dev)

    dust_update_ply_full(
        model, s_in, lat, th, s_traj, n_e, n_l,
        dust_active_mask=torch.ones(PB, dtype=torch.bool, device=dev),
        sw_active_mask=torch.ones(PB, dtype=torch.bool, device=dev),
        dust_grad_clip=dust_grad_clip, timing_acc=timing_acc, agent_idx=active_idx
    )

    t0 = _tic(timing_acc, dev)
    _maybe_apply_motor_surprise(
        raw_m, active_idx, raw_mse,
        None if eligs is None else eligs.pest[active_idx], None,
        None if eligs is None else eligs.mf[active_idx],
        None if eligs is None else eligs.mt[active_idx],
        m_lr, dust_grad_clip
    )
    t0 = _toc(timing_acc, "motor", t0, dev)

    actions, _, nf_h, nt_h, vf, vt = _sample_perturbed_motor_actions(
        raw_m, n_s, th, legal_mask_sub, agent_idx=active_idx, compute_clean=False
    )
    if eligs is not None:
        eligs.update_(active_idx, nf_h, nt_h, vf, vt, cur_est_loss)
    _toc(timing_acc, "act", t0, dev)

    return actions, AgentBuffers(n_s, n_o, n_e, n_l), cur_loss.detach(), omgs.mean(dim=0), think_counts, raw_mse.detach(), last_tgt.detach()


# ==========================================
# 7. STOCKFISH ROLLOUT, SWEEP & TOURNAMENT
# ==========================================
def run_stockfish_sweep_batch(model, tracker, sf_bot_id, agent_indices, agent_noise,
                              agent_bufs: AgentBuffers, sf_elo=800, sf_round=0, sf_mode="eval",
                              dust_grad_clip=1.0, thinking_steps=32, max_plies=250, num_workers=8, device="cuda"):
    sf_exec = find_stockfish_exe()
    if sf_exec is None or sf_bot_id is None:
        return

    num_games = agent_indices.numel()
    sf_pool = FastStockfishEvalPool(sf_exec, num_workers=min(num_workers, num_games, os.cpu_count() or 4), hash_mb=32)
    sf_agent = StockfishAgent(sf_pool, elo=sf_elo)
    raw_m = unwrap_model(model)
    env = GuardrailedTorchChess(num_games, device)

    b_noise = agent_noise[agent_indices].clone()
    cur_bufs = agent_bufs.slice(agent_indices).clone()
    full_bufs = agent_bufs.clone() if sf_mode == "train" else None
    sf_eligs = EligBuffers.zeros(agent_noise.shape[0], device) if sf_mode == "train" else None

    ag_is_white = ((torch.arange(num_games, device=device) + sf_round) % 2) == 0
    dones = torch.zeros(num_games, dtype=torch.bool, device=device)
    winners = torch.zeros(num_games, dtype=torch.int8, device=device)
    plies = torch.zeros(num_games, dtype=torch.long, device=device)
    think_acc_t, think_cnt = torch.tensor(0.0, device=device), 0

    try:
        while not dones.all() and (plies < max_plies).any():
            active = ~dones
            l_masks = env.compute_legal_masks()
            is_ag = active & ((env.players == 0) == ag_is_white)
            actions = torch.zeros(num_games, dtype=torch.long, device=device)

            if is_ag.any():
                loc = torch.nonzero(is_ag, as_tuple=True)[0]
                g_idx = agent_indices[loc]
                s_in, th = env.get_obs(b_noise, idx=loc)
                if sf_mode == "train":
                    full_bufs.scatter_(g_idx, cur_bufs.slice(loc))
                    acts, next_sub, _, _, tc, _, _ = deliberate_and_train_ply(
                        model, s_in, th, full_bufs, g_idx, l_masks[loc],
                        thinking_steps=thinking_steps, dust_grad_clip=dust_grad_clip, eligs=sf_eligs
                    )
                    actions[loc] = acts
                else:
                    sub = cur_bufs.slice(loc)
                    _, ns, no, ne, nl, _, _, tc, _, _, _ = model(
                        s_in, th, sub.s, sub.o, sub.e, sub.l, agent_idx=g_idx, thinking_steps=thinking_steps
                    )
                    actions[loc] = torch.argmax(raw_m.get_action_logits(ns, g_idx) + l_masks[loc], dim=-1)
                    next_sub = AgentBuffers(ns, no, ne, nl)

                cur_bufs.scatter_(loc, next_sub)
                think_acc_t += tc.float().sum()
                think_cnt += tc.numel()

            is_sf = active & (~is_ag)
            if is_sf.any():
                actions[is_sf] = sf_agent.get_actions(env, is_sf, l_masks, plies=plies)

            dones, winners, plies = step_chess_with_max_plies(env, actions, dones, winners, plies, max_plies, legal_mask=l_masks)
    finally:
        sf_pool.close()

    ag_won, ag_drew, ag_lost = compute_wdl_masks(winners, ag_is_white)
    tracker.record_games(sf_bot_id, agent_indices, ag_won, ag_drew, ag_lost, plies)

    if sf_mode == "train":
        term_sig = torch.where(ag_won, -1.0, torch.where(ag_lost, 1.0, 0.0))
        eff_lr = torch.where(term_sig != 0, raw_m.hp.motor_dust_lr[raw_m.hp_ids[agent_indices]], 0.0)
        _apply_motor_update(raw_m, agent_indices, term_sig.view(-1, 1, 1), sf_eligs.mf[agent_indices], sf_eligs.mt[agent_indices], eff_lr, dust_grad_clip)

    if sf_mode in ("state", "train"):
        update_agent_somatic_noise(b_noise, dones, winners, torch.zeros(num_games, dtype=torch.bool, device=device), ag_is_white, raw_m.hp.noise_cap, raw_m.hp_ids[agent_indices])
        agent_noise[agent_indices] = b_noise
        agent_bufs.scatter_(agent_indices, cur_bufs)

    print(f"[SF Elo {sf_elo} ({sf_mode}) ({num_games} g)] W: {ag_won.sum().item()} | L: {ag_lost.sum().item()} | D: {ag_drew.sum().item()} | "
          f"Think: {think_acc_t.item() / max(1, think_cnt):4.1f}/{thinking_steps} | Stress: {b_noise.mean().item():.4f}")


def _run_split_rollout(model, env, w_agent_idx, b_agent_idx, bufs_w: AgentBuffers, bufs_b: AgentBuffers,
                       noise, max_plies=300, thinking_steps=32, sf_agent=None, sf_pool=None, sf_elo=1350,
                       sf_is_black_mask=None, return_snapshot=False, snapshot_ply=24):
    B, raw_m = env.B, unwrap_model(model)
    if sf_agent is None and sf_pool is not None:
        sf_agent = StockfishAgent(sf_pool, elo=sf_elo)

    dones = torch.zeros(B, dtype=torch.bool, device=env.device)
    winners = torch.zeros(B, dtype=torch.int8, device=env.device)
    plies = torch.zeros(B, dtype=torch.long, device=env.device)
    think_sum_t, think_cnt = torch.tensor(0.0, device=env.device), 0

    if return_snapshot:
        snapped = torch.zeros(B, dtype=torch.bool, device=env.device)
        snap_env = (env.boards.clone(), env.players.clone(), env.castling_rights.clone(),
                    env.en_passant_sq.clone(), env.halfmove_clock.clone(), plies.clone())

    while not dones.all() and (plies < max_plies).any():
        active = ~dones
        l_masks = env.compute_legal_masks()
        actions = torch.zeros(B, dtype=torch.long, device=env.device)

        for turn_mask, is_white, ag_pool_idx, cur_b in [
            (active & (env.players == 0), True, w_agent_idx, bufs_w),
            (active & (env.players == 1), False, b_agent_idx, bufs_b),
        ]:
            if not turn_mask.any():
                continue
            sf_turn = (
                ((~sf_is_black_mask) if is_white else sf_is_black_mask)
                if (sf_agent is not None and sf_is_black_mask is not None)
                else torch.zeros(B, dtype=torch.bool, device=env.device)
            )
            active_sf, active_agent = turn_mask & sf_turn, turn_mask & (~sf_turn)

            if active_sf.any():
                actions[active_sf] = sf_agent.get_actions(env, active_sf, l_masks, plies=plies)
            if active_agent.any():
                a_loc = torch.nonzero(active_agent, as_tuple=True)[0]
                g_idx = ag_pool_idx[a_loc]
                e_in, th = env.get_obs(noise, idx=a_loc)
                sub = cur_b.slice(a_loc)
                _, ns, no, ne, nl, _, _, tc, _, _, _ = model(
                    e_in, th, sub.s, sub.o, sub.e, sub.l, agent_idx=g_idx, thinking_steps=thinking_steps
                )
                cur_b.scatter_(a_loc, AgentBuffers(ns, no, ne, nl))
                actions[a_loc] = torch.argmax(raw_m.get_action_logits(ns, g_idx) + l_masks[a_loc], dim=-1)
                think_sum_t += tc.float().sum()
                think_cnt += tc.numel()

        dones, winners, plies = step_chess_with_max_plies(env, actions, dones, winners, plies, max_plies, legal_mask=l_masks)

        if return_snapshot:
            take = (~snapped) & (dones | (plies >= snapshot_ply))
            if take.any():
                for buf_dest, buf_src in zip(snap_env, (env.boards, env.players, env.castling_rights, env.en_passant_sq, env.halfmove_clock, plies)):
                    buf_dest[take] = buf_src[take]
                snapped |= take

    avg_think = think_sum_t.item() / max(1, think_cnt)
    if not return_snapshot:
        return winners, avg_think
    if (~snapped).any():
        rem = ~snapped
        for buf_dest, buf_src in zip(snap_env, (env.boards, env.players, env.castling_rights, env.en_passant_sq, env.halfmove_clock, plies)):
            buf_dest[rem] = buf_src[rem]
    return winners, avg_think, snap_env


def run_stockfish_gauntlet(model, champ, thinking_steps=32, elo_levels=[400, 800, 1600, 2000],
                           games_per_tier=250, num_workers=8, device="cuda"):
    try:
        sf_exec = find_stockfish_exe()
    except FileNotFoundError:
        return print("[Gauntlet] Stockfish binary not found. Skipping.")

    workers = min(num_workers, games_per_tier, os.cpu_count() or 4)
    slot_id = champ['slot_id']
    print(f"\n---> Stockfish Gauntlet for Slot #{slot_id} (HP#{champ['hp_id']:03d}) ({games_per_tier} g/tier | {workers} Workers)")
    sf_pool = FastStockfishEvalPool(sf_exec, num_workers=workers, hash_mb=32)
    sf_agent = StockfishAgent(sf_pool, elo=elo_levels[0] if elo_levels else 1350)

    try:
        slot_vec = torch.full((games_per_tier,), slot_id, dtype=torch.long, device=device)
        champ_bufs = AgentBuffers(
            champ['state'].expand(-1, games_per_tier, -1).clone(),
            champ['output'].expand(-1, games_per_tier, -1).clone(),
            champ['error_ema'].expand(-1, games_per_tier).clone(),
            champ['lp_ema'].expand(-1, games_per_tier).clone(),
        )

        for elo in elo_levels:
            sf_agent.set_elo(elo)
            env = GuardrailedTorchChess(games_per_tier, device)
            sf_is_black = torch.arange(games_per_tier, device=device) < (games_per_tier // 2)
            winners, avg_think, snap = _run_split_rollout(
                model, env, slot_vec, slot_vec, champ_bufs.clone(), champ_bufs.clone(),
                torch.full((games_per_tier,), 0.001, device=device),
                thinking_steps=thinking_steps, sf_agent=sf_agent, sf_is_black_mask=sf_is_black,
                return_snapshot=True, snapshot_ply=24
            )
            ag_won, ag_drew, ag_lost = compute_wdl_masks(winners, sf_is_black)
            ag_w, draws, sf_w = ag_won.sum().item(), ag_drew.sum().item(), ag_lost.sum().item()

            sb, sp, sr, sep, sh, spl = snap
            mid_cp_w, _, _ = sf_pool.eval_env(env, boards=sb, players=sp, castling_rights=sr,
                                              en_passant_sq=sep, halfmove_clock=sh, plies=spl, nodes=4000, mate_cp=2000)
            end_cp_w, _, _ = sf_pool.eval_env(env, nodes=4000, mate_cp=2000)
            sf_mid = torch.where(sf_is_black, mid_cp_w, -mid_cp_w).mean().item()
            sf_end = torch.where(sf_is_black, end_cp_w, -end_cp_w).mean().item()

            print(f"  SF @ Elo {elo:5d} => Ag WINS: {ag_w:3d} | Draws: {draws:3d} | Ag Losses: {sf_w:3d} | "
                  f"Score: {((ag_w + 0.5 * draws) / games_per_tier) * 100.0:5.1f}% | "
                  f"SF@24p: {sf_mid:+5.0f} cp | SF End: {sf_end:+5.0f} cp | Think: {avg_think:4.1f}/{thinking_steps}")
    finally:
        sf_pool.close()


def _make_agent_snapshot(slot_id, hp_id, hp_bank, bufs: AgentBuffers, **extra):
    return {
        'slot_id': slot_id, 'hp_id': hp_id, 'hp_config': hp_bank.get_dict(hp_id),
        'state': bufs.s[:, slot_id:slot_id+1, :].clone(),
        'output': bufs.o[:, slot_id:slot_id+1, :].clone(),
        'error_ema': bufs.e[:, slot_id:slot_id+1].clone(),
        'lp_ema': bufs.l[:, slot_id:slot_id+1].clone(),
        **extra,
    }


def run_stable_champion_tournament(model, tracker, hp_bank, bufs: AgentBuffers, agent_noise,
                                   top_hps=4, thinking_steps=32, device="cuda", batch_size=4096):
    raw_m = unwrap_model(model)
    _, ov = tracker.get_overall_best_hp()
    top_hp_list = torch.topk(ov['agg_rank'], k=min(top_hps, raw_m.G)).indices.tolist() if ov is not None else list(range(min(top_hps, raw_m.G)))

    m0 = tracker._compute_bot_metrics(0)
    cand_list = []
    for g in top_hp_list:
        start = g * raw_m.K
        feats = torch.stack([tracker.ema_s[0, g], tracker.ema_plies[0, g] / 100.0], dim=-1)
        med_feat = feats[m0['medoid_k'][g]].unsqueeze(0)
        dist_to_med = torch.norm(feats - med_feat, dim=-1)
        for loc in torch.topk(dist_to_med, k=min(4, raw_m.K), largest=False).indices.tolist():
            cand_list.append(start + loc)

    eff_k = len(cand_list)
    cand_t = torch.tensor(cand_list, device=device)
    grid_i, grid_j = torch.meshgrid(cand_t, cand_t, indexing="ij")
    non_diag = grid_i != grid_j
    pairs = torch.stack([grid_i[non_diag], grid_j[non_diag]], dim=-1)

    idx_mod = torch.arange(batch_size, device=device) % pairs.shape[0]
    w_cand, b_cand = pairs[idx_mod, 0], pairs[idx_mod, 1]

    print(f"\n---> Running Static {batch_size} Tournament (Top {len(top_hp_list)} HPs -> {eff_k} Candidates -> {batch_size} Matches)...")
    env = GuardrailedTorchChess(batch_size, device=device)
    winners, avg_think = _run_split_rollout(
        model, env, w_cand, b_cand, bufs.slice(w_cand).clone(), bufs.slice(b_cand).clone(),
        torch.full((batch_size,), 0.001, device=device), thinking_steps=thinking_steps
    )

    scores = torch.zeros(raw_m.B, device=device)
    scores.scatter_add_(0, w_cand, torch.where(winners == 1, 1.0, torch.where(winners == 3, 0.5, 0.0)))
    scores.scatter_add_(0, b_cand, torch.where(winners == 2, 1.0, torch.where(winners == 3, 0.5, 0.0)))
# Count actual games played per candidate
    cand_games = torch.zeros(raw_m.B, device=device)
    cand_games.scatter_add_(0, w_cand, torch.ones_like(w_cand, dtype=torch.float))
    cand_games.scatter_add_(0, b_cand, torch.ones_like(b_cand, dtype=torch.float))

    best = max(cand_list, key=lambda c: (scores[c].item(), -tracker.ema_fvu[c // raw_m.K, c % raw_m.K].item()))
    best_hp_id = best // raw_m.K
    total_g = int(cand_games[best].item())
    pct = (scores[best].item() / max(1, total_g)) * 100.0
    print(f"\n[Tournament Complete] ★ Champion: Slot #{best} (HP#{best_hp_id:03d}) ★ | "
          f"Score: {scores[best].item():.1f}/{total_g} ({pct:.1f}%) | "
          f"Think: {avg_think:4.1f}/{thinking_steps} | FVU: {tracker.ema_fvu[best_hp_id, best % raw_m.K].item():.3f} | Noise: {agent_noise[best].item():.4f}")
    print(f"[Champion HP#{best_hp_id:03d}] {hp_bank.get_dict(best_hp_id)}\n")

    return _make_agent_snapshot(
        best, best_hp_id, hp_bank, bufs,
        score=scores[best].item(), loss=bufs.e[:, best].mean().item(), noise=agent_noise[best:best+1].clone()
    )


# ==========================================
# 8. CHECKPOINTING
# ==========================================
def resolve_checkpoint_path(resume_arg: str) -> str | None:
    if not resume_arg:
        return None
    if resume_arg.lower() == "latest":
        ckpt_files = glob.glob(os.path.join("out", "ckpt24(*).pt"))
        return max(ckpt_files, key=lambda p: int(re.search(r"ckpt24\((\d+)\)\.pt", p).group(1))) if ckpt_files else None
    if resume_arg.lower() == "champion":
        p = os.path.join("out", "champion24_agent.pt")
        return p if os.path.exists(p) else None
    return resume_arg


def save_checkpoint(path, batch_idx, completed_games, model, tracker, agent_noise, bufs: AgentBuffers, **extra):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        'batch_idx': batch_idx, 'completed_games': completed_games,
        'model_state_dict': model.state_dict(),
        'tracker_state_dict': tracker.state_dict(),
        'agent_noise': agent_noise.cpu(), 'agent_state': bufs.s.cpu(),
        'agent_output': bufs.o.cpu(), 'agent_error': bufs.e.cpu(), 'agent_lp': bufs.l.cpu(),
        **extra,
    }
    torch.save(payload, path)


def load_checkpoint(model, resume_path, agent_noise, bufs: AgentBuffers, device):
    resolved = resolve_checkpoint_path(resume_path)
    if not resolved or not os.path.exists(resolved):
        print(f"[Resume] Checkpoint '{resume_path}' not found. Starting fresh 4k sweep.")
        return 0, 1
    ckpt = torch.load(resolved, map_location=device, weights_only=False)
    raw_m = unwrap_model(model)
    if 'model_state_dict' in ckpt:
        raw_m.load_state_dict(clean_state_dict(ckpt['model_state_dict']), strict=False)
        raw_m.spatial_affinity.copy_(rbf_spatial_affinity_2d(raw_m.hp.spatial_sigma, device=device))
        raw_m.sync_fp16_weights()
    for key, target in [('agent_noise', agent_noise), ('agent_state', bufs.s),
                        ('agent_output', bufs.o), ('agent_error', bufs.e), ('agent_lp', bufs.l)]:
        if key in ckpt and ckpt[key] is not None and ckpt[key].shape == target.shape:
            target.copy_(ckpt[key].to(device))
    print(f"[Resumed] {resolved} | Games: {ckpt.get('completed_games', 0):,} | Batch: {ckpt.get('batch_idx', 1)}")
    return ckpt.get('completed_games', 0), ckpt.get('batch_idx', 1)


# ==========================================
# 9. LIFELONG 4K HYPERPARAMETER SWEEP LOOP
# ==========================================
def run_agent_experiment(args):
    assert args.batch_size % args.agents_per_hp == 0, "--batch_size must be divisible by --agents_per_hp"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    B = args.batch_size
    num_hps = B // args.agents_per_hp
    hp_bank = HyperParamBank(HP_SPECS, num_hps=num_hps, seed=args.hp_seed, device=device)
    model = SplitChessNodeNet(
        batch_size=B, agents_per_hp=args.agents_per_hp, hp_bank=hp_bank,
        num_nodes=args.num_nodes, dim=args.dim, input_dim=args.input_dim,
        min_thinking_steps=args.min_thinking_steps, settled_patience=args.settled_patience,
        crust_min_ratio=args.crust_min_ratio, device=device
    ).to(device)

    model.enable_step_compile()

    bot_entries = []
    if not args.eval_only:
        opp_tokens = [t.strip().lower() for t in args.opponents.split(",") if t.strip()]
        if "pattbot" in opp_tokens:
            for p in [x.strip() for x in args.bot_ckpt.split(",") if x.strip()]:
                if os.path.exists(p):
                    partner = PattBotSparringPartner(ckpt_path=p, device=device)
                    partner.model = torch.compile(partner.model, mode="default", dynamic=True)
                    bot_entries.append((os.path.splitext(os.path.basename(p))[0][:11], "pattbot", partner))
        if "random" in opp_tokens:
            bot_entries.append(("RandomBot", "random", None))

    sf_bot_id = None
    tracker_bot_names = [b[0] for b in bot_entries]
    sf_exec = find_stockfish_exe()
    if args.sf_interval > 0 and sf_exec:
        sf_bot_id = len(tracker_bot_names)
        tracker_bot_names.append(f"SF@{args.sf_train_elo}")
    if not tracker_bot_names:
        tracker_bot_names = ["SelfPlay"]

    tracker = MultiBotStabilityTracker(
        bot_names=tracker_bot_names, num_hps=num_hps, agents_per_hp=args.agents_per_hp,
        ema_alpha=args.ema_alpha, window_len=args.var_window, var_penalty=args.stability_var_penalty,
        min_games_per_agent=args.min_games_per_agent, device=device
    )

    num_bots = len(bot_entries)
    schedule = [("sp", -1, True)] + [x for b_id in range(num_bots) for x in (("bot", b_id, False), ("bot", b_id, True))]
    num_modes = len(schedule)
    mode_is_sp = torch.tensor([s[0] == "sp" for s in schedule], dtype=torch.bool, device=device)
    mode_bot_id = torch.tensor([s[1] for s in schedule], dtype=torch.long, device=device)
    mode_ag_white = torch.tensor([s[2] for s in schedule], dtype=torch.bool, device=device)

    env = GuardrailedTorchChess(B, device, halfmove_limit=args.halfmove_limit)
    dones = torch.zeros(B, dtype=torch.bool, device=device)
    winners = torch.zeros(B, dtype=torch.int8, device=device)
    match_modes = (torch.arange(B, device=device) % num_modes).to(torch.long)

    agent_bufs = model.init_states(B)
    agent_noise = hp_bank.noise_cap[model.hp_ids] * 0.55
    completed_games, batch_idx = (
        load_checkpoint(model, args.resume, agent_noise, agent_bufs, device)
        if args.resume else (0, 1)
    )

    bufs_w, bufs_b = agent_bufs.clone(), agent_bufs.clone()
    prev_tgt_w, prev_tgt_b = torch.zeros((args.num_nodes, B, args.dim), device=device), torch.zeros((args.num_nodes, B, args.dim), device=device)
    eligs_w, eligs_b = EligBuffers.zeros(B, device), EligBuffers.zeros(B, device)

    plies = torch.zeros(B, dtype=torch.long, device=device)
    accum_losses = torch.zeros(B, device=device)
    accum_variances = torch.zeros(B, device=device)
    accum_fvu = torch.zeros(B, device=device)
    fvu_steps = torch.zeros(B, device=device)
    accum_thinks = torch.zeros(B, device=device)
    loss_steps = torch.zeros(B, device=device)
    b_metrics = BatchMetrics.init(num_bots, device)

    sf_round = 0
    batch_start = time.time()
    t_acc = {"mask": 0.0, "obs": 0.0, "think": 0.0, "dust": 0.0, "motor": 0.0, "act": 0.0, "bots": 0.0, "step": 0.0, "dones": 0.0} if args.timing_log else None
    ply_loop_cnt = 0

    print("=" * 100)
    print(" NODECHESS 26: 4096-WIDE SPLIT-WEIGHT HYPERPARAMETER SWEEP (SPARSE ACTIVE INFERENCE)")
    print(f" Batch: {B} ({num_hps} HPs x {args.agents_per_hp} agents/HP) | Target: {args.total_games:,} | MaxThink: {args.thinking_steps} | CrustMin: {args.crust_min_ratio:.2f} | Mirror: {'ON' if args.mirror_learning else 'OFF'} | Device: {device}")
    print(f" Opponents: {[b[0] for b in bot_entries]}" + (f" + [SF@{args.sf_train_elo} ({args.sf_mode})]" if sf_bot_id is not None else ""))
    print(f" Stability Lambda: {args.stability_var_penalty} | EMA Alpha: {args.ema_alpha} | MinGames/Agent: {args.min_games_per_agent}")
    print("=" * 100)

    if not args.eval_only:
        raw_m = unwrap_model(model)
        while completed_games < args.total_games:
            ply_loop_cnt += 1

            t_a = _tic(t_acc, device)
            l_mask = env.compute_legal_masks()
            _toc(t_acc, "mask", t_a, device)

            active = ~dones
            actions = torch.zeros(B, dtype=torch.long, device=device)

            slot_is_sp, slot_bot_id, slot_ag_white = mode_is_sp[match_modes], mode_bot_id[match_modes], mode_ag_white[match_modes]
            w_turn, b_turn = active & (env.players == 0), active & (env.players == 1)
            w_agent, b_agent = w_turn & (slot_is_sp | slot_ag_white), b_turn & (slot_is_sp | (~slot_ag_white))
            w_bot, b_bot = w_turn & (~slot_is_sp) & (~slot_ag_white), b_turn & (~slot_is_sp) & slot_ag_white

            agent_mask = w_agent | b_agent
            mirror_mask = (w_bot | b_bot) if args.mirror_learning else torch.zeros_like(agent_mask)
            eval_mask = agent_mask | mirror_mask

            use_w = w_agent | (mirror_mask & (~slot_ag_white))
            use_b = b_agent | (mirror_mask & slot_ag_white)
            obs_players = env.players.clone()

            s_in_pre = lat_pre = th = s_traj = next_bufs = cur_tgt = mirror_pred_acts = None

            if eval_mask.any():
                t_o0 = _tic(t_acc, device)
                s_in_pre, th = env.get_obs(agent_noise, players_override=obs_players)
                accum_variances += torch.where(agent_mask, (s_in_pre - s_in_pre.mean(dim=-1, keepdim=True)).square().mean(dim=-1), 0.0)

                active_bufs = AgentBuffers.where(use_w, bufs_w, bufs_b)
                wa_e3 = w_agent.view(B, 1, 1)
                active_eligs = EligBuffers(
                    torch.where(wa_e3, eligs_w.mf, eligs_b.mf),
                    torch.where(wa_e3, eligs_w.mt, eligs_b.mt),
                    torch.where(use_w, eligs_w.pest, eligs_b.pest),
                )
                _toc(t_acc, "obs", t_o0, device)

                acts, clean_acts, next_bufs, loss, _, s_traj, tc, raw_mse, cur_tgt, lat_pre = think_and_act_ply_full(
                    model, s_in_pre, th, active_bufs, l_mask, agent_mask,
                    thinking_steps=args.thinking_steps, dust_grad_clip=args.dust_grad_clip,
                    eligs=active_eligs, timing_acc=t_acc
                )
                actions = torch.where(agent_mask, acts, actions)
                mirror_pred_acts = clean_acts

                bufs_w.masked_copy_from_(next_bufs, use_w)
                bufs_b.masked_copy_from_(next_bufs, use_b)
                eligs_w.mf.copy_(torch.where(wa_e3, active_eligs.mf, eligs_w.mf))
                eligs_b.mf.copy_(torch.where(wa_e3, eligs_b.mf, active_eligs.mf))
                eligs_w.mt.copy_(torch.where(wa_e3, active_eligs.mt, eligs_w.mt))
                eligs_b.mt.copy_(torch.where(wa_e3, eligs_b.mt, active_eligs.mt))
                eligs_w.pest.copy_(torch.where(use_w, active_eligs.pest, eligs_w.pest))
                eligs_b.pest.copy_(torch.where(use_b, active_eligs.pest, eligs_b.pest))

                pt_cur = torch.where(w_agent.view(1, B, 1), prev_tgt_w, prev_tgt_b)
                has_prev_f = (agent_mask & (loss_steps > 0)).float()
                tgt_delta = (cur_tgt - pt_cur).square().mean(dim=(0, 2)) + 1e-6
                accum_fvu += torch.clamp(raw_mse / tgt_delta, max=10.0) * has_prev_f
                fvu_steps += has_prev_f
                prev_tgt_w.copy_(torch.where(w_agent.view(1, B, 1), cur_tgt, prev_tgt_w))
                prev_tgt_b.copy_(torch.where(b_agent.view(1, B, 1), cur_tgt, prev_tgt_b))
                am_f = agent_mask.float()
                accum_losses += loss * am_f
                accum_thinks += tc.float() * am_f
                loss_steps += am_f

            t_bot0 = _tic(t_acc, device)
            for bot_turn_mask, is_white in [(w_bot, True), (b_bot, False)]:
                if not bot_turn_mask.any():
                    continue
                for b_id, (_, kind, obj) in enumerate(bot_entries):
                    sub_mask = bot_turn_mask & (slot_bot_id == b_id)
                    if not sub_mask.any():
                        continue
                    if kind == "pattbot":
                        bot_acts = obj.get_action(
                            env.boards, torch.full((B,), is_white, dtype=torch.bool, device=device),
                            l_mask, castling_rights=env.castling_rights, temperature=args.bot_temp
                        )
                        actions = torch.where(sub_mask, bot_acts, actions)
                    else:
                        actions = torch.where(sub_mask, gpu_random_bot_action(l_mask), actions)

            t_step0 = _toc(t_acc, "bots", t_bot0, device)
            dones, winners, plies = step_chess_with_max_plies(env, actions, dones, winners, plies, args.max_plies, legal_mask=l_mask)
            _toc(t_acc, "step", t_step0, device)

            if eval_mask.any():
                mirror_valid = mirror_mask & (~dones)
                dust_active = agent_mask | mirror_valid
                if args.mirror_learning and mirror_valid.any():
                    s_in_post, _ = env.get_obs(agent_noise, players_override=obs_players)
                    with torch.no_grad():
                        lat_post = raw_m.project_sensory(s_in_post)
                        read_post = raw_m.router.read_p(
                            lat_post.permute(1, 0, 2).mean(dim=1),
                            raw_m.hp.rx_slope[raw_m.hp_ids], raw_m.hp.rx_bound[raw_m.hp_ids],
                            raw_m.router.w_rx_flat_fp16
                        )
                    tgt_post_sw = F.softsign(read_post)[:, raw_m.num_input_nodes:, :].permute(1, 0, 2).contiguous()
                    m_mse = (next_bufs.o[raw_m.num_input_nodes:] - tgt_post_sw).square().mean(dim=(0, 2))
                    m_del = (tgt_post_sw - cur_tgt[raw_m.num_input_nodes:]).square().mean(dim=(0, 2)) + 1e-6
                    m_fvu_vals = torch.clamp(m_mse / m_del, max=10.0)

                    mir_idx = torch.where(mirror_valid)[0]
                    mir_hit = (mirror_pred_acts[mir_idx] == actions[mir_idx]).float()
                    tracker.record_mirror_fvu(mir_idx, m_fvu_vals[mir_idx])
                    tracker.record_mirror_acc(mir_idx, mir_hit)

                    b_metrics.mir_fvu_sum += m_fvu_vals[mir_idx].sum()
                    b_metrics.mir_fvu_cnt += mir_idx.numel()
                    b_metrics.mir_acc_sum += mir_hit.sum()
                    b_metrics.mir_acc_cnt += mir_idx.numel()

                    s_in_dust = torch.where(mirror_valid.view(B, 1), s_in_post, s_in_pre)
                    lat_dust = torch.where(mirror_valid.view(1, B, 1), lat_post, lat_pre)
                else:
                    s_in_dust, lat_dust = s_in_pre, lat_pre

                dust_update_ply_full(
                    model, s_in_dust, lat_dust, th, s_traj, next_bufs.e, next_bufs.l,
                    dust_active, agent_mask, dust_grad_clip=args.dust_grad_clip, timing_acc=t_acc
                )

            t_done0 = _tic(t_acc, device)
            if dones.any():
                fin_i = torch.where(dones)[0]
                live_r2_loss = (accum_losses / torch.clamp(loss_steps, min=1.0)) / (accum_variances / torch.clamp(loss_steps, min=2.0) + 1e-4)
                agent_loss = torch.where(loss_steps > 0, live_r2_loss, agent_bufs.e.mean(dim=0))

                agent_bufs.masked_copy_from_(bufs_w, dones & (~slot_is_sp) & slot_ag_white)
                agent_bufs.masked_copy_from_(bufs_b, dones & (~slot_is_sp) & (~slot_ag_white))

                if (dones & slot_is_sp).any():
                    resolve_fittest_agent_states(
                        dones & slot_is_sp, winners, slot_is_sp, agent_bufs,
                        bufs_w, bufs_b,
                        agents_per_hp=args.agents_per_hp, agent_noise=agent_noise, agent_loss=agent_loss
                    )

                fin_bot = dones & (~slot_is_sp)
                if fin_bot.any():
                    bi = torch.where(fin_bot)[0]
                    bw, bagw = winners[bi], slot_ag_white[bi]
                    bot_won, bot_drew, bot_lost = compute_wdl_masks(bw, bagw)
                    term_sig = torch.where(bot_won, -1.0, torch.where(bot_lost, 1.0, 0.0))
                    eff_lr = torch.where(term_sig != 0, hp_bank.motor_dust_lr[model.hp_ids[bi]], 0.0)
                    ag_w_3d = bagw.view(-1, 1, 1)
                    emf_sel = torch.where(ag_w_3d, eligs_w.mf[bi], eligs_b.mf[bi])
                    emt_sel = torch.where(ag_w_3d, eligs_w.mt[bi], eligs_b.mt[bi])
                    _apply_motor_update(raw_m, bi, term_sig.view(-1, 1, 1), emf_sel, emt_sel, eff_lr, args.dust_grad_clip)

                    fin_bot_id = slot_bot_id[bi]
                    for b_id in range(num_bots):
                        bm = fin_bot_id == b_id
                        if not bm.any():
                            continue
                        tracker.record_games(b_id, bi[bm], bot_won[bm], bot_drew[bm], bot_lost[bm], plies[bi[bm]])
                        b_metrics.bot_stats[b_id, 0] += bot_won[bm].sum()
                        b_metrics.bot_stats[b_id, 1] += bot_lost[bm].sum()
                        b_metrics.bot_stats[b_id, 2] += bot_drew[bm].sum()

                update_agent_somatic_noise(agent_noise, dones, winners, slot_is_sp, slot_ag_white, hp_bank.noise_cap, model.hp_ids)

                steps_fin = torch.clamp(loss_steps[fin_i], min=1.0)
                fin_thinks = accum_thinks[fin_i] / steps_fin
                has_ls = loss_steps[fin_i] > 0
                if has_ls.any():
                    tracker.record_think(fin_i[has_ls], fin_thinks[has_ls])

                fin_fvu_mask = fvu_steps[fin_i] > 0
                if fin_fvu_mask.any():
                    f_idx = fin_i[fin_fvu_mask]
                    fin_fvu = accum_fvu[f_idx] / fvu_steps[f_idx]
                    tracker.record_fvu(f_idx, fin_fvu)
                    b_metrics.fvus_sum += fin_fvu.sum()
                    b_metrics.fvus_cnt += fin_fvu.numel()

                fin_is_sp, fin_win = slot_is_sp[fin_i], winners[fin_i]
                b_metrics.sp_games += fin_is_sp.sum()
                b_metrics.sp_draws += (fin_is_sp & (fin_win == 3)).sum()

                b_metrics.plies_sum += plies[fin_i].sum().float()
                b_metrics.losses_sum += (accum_losses[fin_i] / steps_fin).sum()
                b_metrics.thinks_sum += fin_thinks.sum()
                b_metrics.games_cnt += fin_i.numel()

                prev_completed = completed_games
                completed_games += fin_i.numel()

                if (completed_games // B > prev_completed // B) or completed_games >= args.total_games:
                    dt = time.time() - batch_start
                    bs_cpu = b_metrics.bot_stats[:num_bots].tolist() if num_bots > 0 else []
                    bot_summary = " | ".join(
                        f"{bot_entries[b][0]}[W:{bs_cpu[b][0]/max(1,sum(bs_cpu[b]))*100:4.1f}% D:{bs_cpu[b][2]/max(1,sum(bs_cpu[b]))*100:4.1f}%]"
                        for b in range(num_bots)
                    )
                    n_g = max(1.0, b_metrics.games_cnt.item())
                    n_f = max(1.0, b_metrics.fvus_cnt.item())
                    sp_g_i, sp_d_i = b_metrics.sp_games.item(), b_metrics.sp_draws.item()
                    mirror_str = (
                        f" | MirFVU: {b_metrics.mir_fvu_sum.item() / max(1.0, b_metrics.mir_fvu_cnt.item()):.3f}"
                        f" | MirAcc: {(b_metrics.mir_acc_sum.item() / max(1.0, b_metrics.mir_acc_cnt.item()))*100:4.1f}%"
                    ) if args.mirror_learning else ""
                    print(
                        f"[BATCH {batch_idx:03d} | Games: {completed_games:06d}/{args.total_games:,}] "
                        f"{n_g/max(1e-3, dt):5.1f} g/s | {bot_summary} | "
                        f"SP-D: {(sp_d_i/max(1,sp_g_i))*100:4.1f}% | Plies: {b_metrics.plies_sum.item()/n_g:4.1f} | "
                        f"Think: {b_metrics.thinks_sum.item()/n_g:4.1f}/{args.thinking_steps} | "
                        f"Loss: {b_metrics.losses_sum.item()/n_g:.4f} | FVU: {b_metrics.fvus_sum.item()/n_f:.3f}{mirror_str}"
                    )
                    b_metrics.zero_()

                    if sf_bot_id is not None and batch_idx > 0 and (batch_idx % args.sf_interval == 0):
                        sf_idx = (torch.arange(num_hps, device=device) * args.agents_per_hp + ((sf_round + torch.arange(num_hps, device=device)) % args.agents_per_hp))[:args.sf_train_games]
                        run_stockfish_sweep_batch(
                            model, tracker, sf_bot_id, sf_idx, agent_noise, agent_bufs,
                            sf_elo=args.sf_train_elo, sf_round=sf_round, sf_mode=args.sf_mode,
                            dust_grad_clip=args.dust_grad_clip, thinking_steps=args.thinking_steps,
                            num_workers=args.sf_workers, device=device
                        )
                        sf_round += 1

                    tracker.print_leaderboard(hp_bank, print_full_best=(batch_idx % args.sf_interval == 0))

                    if batch_idx % args.sf_interval == 0:
                        save_file = os.path.join("out", f"ckpt24({batch_idx}).pt")
                        best_hp, _ = tracker.get_overall_best_hp(allow_immature=True)
                        save_checkpoint(
                            save_file, batch_idx + 1, completed_games, model, tracker,
                            agent_noise, agent_bufs,
                            best_hp_id=best_hp, best_hp_config=hp_bank.get_dict(best_hp)
                        )
                        print(f"  [Checkpoint Saved] -> {save_file}")

                    batch_idx += 1
                    batch_start = time.time()

                match_modes[dones] = (match_modes[dones] + 1) % num_modes
                env.reset(mask=dones)
                bufs_w.scatter_(fin_i, agent_bufs.slice(fin_i))
                bufs_b.scatter_(fin_i, agent_bufs.slice(fin_i))
                prev_tgt_w[:, dones, :] = 0.0
                prev_tgt_b[:, dones, :] = 0.0
                eligs_w.reset_(dones)
                eligs_b.reset_(dones)
                plies[dones], accum_losses[dones], accum_variances[dones], accum_fvu[dones], fvu_steps[dones], accum_thinks[dones], loss_steps[dones], dones[dones], winners[dones] = 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0

            _toc(t_acc, "dones", t_done0, device)
            if t_acc is not None and ply_loop_cnt % 25 == 0:
                avg_ms = (sum(t_acc.values()) / 25.0) * 1000.0
                parts = " | ".join(f"{k}={t_acc[k] / 25.0 * 1000.0:.2f}ms" for k in ("mask", "obs", "think", "dust", "motor", "act", "bots", "step", "dones"))
                print(f"  [TIMING ply={ply_loop_cnt:04d} | completed={completed_games}] total={avg_ms:.2f}ms/ply | {parts}")
                for k in t_acc:
                    t_acc[k] = 0.0

    champion = run_stable_champion_tournament(
        model, tracker, hp_bank, agent_bufs, agent_noise,
        top_hps=args.top_hps_tourney, thinking_steps=args.thinking_steps, batch_size=args.batch_size, device=device
    )

    champ_file = os.path.join("out", "champion24_agent.pt")
    save_checkpoint(
        champ_file, batch_idx, completed_games, model, tracker,
        agent_noise, agent_bufs, champion=champion
    )
    print(f"[Champion Checkpoint Saved] -> {champ_file} (Completed Games: {completed_games:,})")

    sf_elos = [int(x.strip()) for x in args.sf_gauntlet_elo.split(",") if x.strip()]
    run_stockfish_gauntlet(model, champion, thinking_steps=args.thinking_steps, elo_levels=sf_elos,
                           games_per_tier=args.sf_gauntlet_games, num_workers=args.sf_workers, device=device)

    best_hp, ov = tracker.get_overall_best_hp(allow_immature=True)
    if ov is not None and best_hp != champion['hp_id']:
        m0 = tracker._compute_bot_metrics(0)
        med_slot = best_hp * args.agents_per_hp + int(m0['medoid_k'][best_hp].item())
        med_champ = _make_agent_snapshot(med_slot, best_hp, hp_bank, agent_bufs)
        print(f"\n[Also Testing Tracker #1 Medoid: Slot #{med_slot} (HP#{best_hp:03d})]")
        run_stockfish_gauntlet(model, med_champ, thinking_steps=args.thinking_steps, elo_levels=sf_elos,
                               games_per_tier=args.sf_gauntlet_games, num_workers=args.sf_workers, device=device)


# ==========================================
# 10. ARGPARSE CONFIGURATION
# ==========================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="NodeChess 26: 4K Split-Weight Hyperparameter Sweep")

    parser.add_argument("--total_games", type=int, default=100000)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--agents_per_hp", type=int, default=8, help="Independent-weight agents per hyperparameter config")
    parser.add_argument("--hp_seed", type=int, default=2026)
    parser.add_argument("--max_plies", type=int, default=300)
    parser.add_argument("--thinking_steps", type=int, default=32)
    parser.add_argument("--min_thinking_steps", type=int, default=2)
    parser.add_argument("--settled_patience", type=int, default=2)
    parser.add_argument("--top_hps_tourney", type=int, default=4)
    parser.add_argument("--sf_interval", type=int, default=10)
    parser.add_argument("--sf_train_games", type=int, default=512, help="Games per Stockfish sweep evaluation")
    parser.add_argument("--sf_train_elo", type=int, default=600)
    parser.add_argument("--sf_mode", type=str, default="eval", choices=["eval", "state", "train"],
                        help="eval=read-only SF probe, state=update stress/state only, train=full DUST updates on SF")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true")

    parser.add_argument("--ema_alpha", type=float, default=0.05, help="EMA smoothing rate per bot outcome")
    parser.add_argument("--var_window", type=int, default=16, help="Recent history window size for temporal variance")
    parser.add_argument("--stability_var_penalty", type=float, default=1.0, help="CV damping multiplier on (TemporalStd + AgentStd)")
    parser.add_argument("--min_games_per_agent", type=int, default=8, help="Min games per agent before an HP is ranked as mature")

    parser.add_argument("--opponents", type=str, default="pattbot,random", help="Comma-separated bots: pattbot,random")
    parser.add_argument("--bot_ckpt", type=str, default="out/3m_drop_20e_bestval.pt", help="Comma-separated PattBot checkpoint path(s)")
    parser.add_argument("--bot_temp", type=float, default=0.0)

    parser.add_argument("--num_nodes", type=int, default=32)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--input_dim", type=int, default=64)
    parser.add_argument("--dust_grad_clip", type=float, default=1.0)
    parser.add_argument("--crust_min_ratio", type=float, default=0.25,
                        help="Min norm ratio for crust normalization (1.0=sphere, 0.0=ball)")

    parser.add_argument("--halfmove_limit", type=int, default=200)
    parser.add_argument("--sf_gauntlet_elo", type=str, default="400,800,1600,2000")
    parser.add_argument("--sf_gauntlet_games", type=int, default=250)
    parser.add_argument("--sf_workers", type=int, default=8)

    parser.add_argument("--timing_log", action="store_true", help="Log per-stage GPU timing breakdown every 25 plies")
    parser.add_argument("--mirror_learning", action="store_true",
                        help="Observe opponent turns in own perspective and learn cross-ply transition predictions via DUST")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    torch.cuda.init()
    torch.set_float32_matmul_precision('high')
    run_agent_experiment(args)


