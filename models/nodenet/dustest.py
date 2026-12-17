"""
bench_dust_optimizers.py - Head-to-Head Optimizer Sanity Benchmark
Compares: reg_dust vs r2_only vs zipf_only vs zipf_r2
on identical initial weights, HP configs, and environment streams:
  1. Noise-Reduction Compass (ZERO external reward | Random=25.0%, Optimal=100.0%)
  2. 6x6 Mini-Maze (Sparse terminal reward | Random~38 steps, Optimal~5-6 steps)
"""

import argparse
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import kvars_fit, kvars_predict, kvars_reproject_step
import models.nodenet.nodechess26 as nc26
from   models.nodenet.nodechess26 import (
    HP_SPECS,
    AgentBuffers,
    SplitChessNodeNet,
    dust_update_ply_full,
)
from parts.utils import (
    HyperParamBank,
    apply_spectral_filter,
    crust_normalize,
    project_to_sphere_tangent,
    rms_norm_delta,
    unwrap_model,
    weight_decay_shrink,
)

VARIANTS = ("reg_dust", "r2_only", "zipf_only", "zipf_r2")


# ==========================================
# 1. MODEL & SHARED MOTOR UPDATE
# ==========================================
class BenchMazeNet(SplitChessNodeNet):
    def __init__(self, batch_size: int, agents_per_hp: int, hp_bank: HyperParamBank,
                 num_nodes=24, dim=32, input_dim=32, num_actions=4,
                 min_thinking_steps=2, settled_patience=2, crust_min_ratio=0.25, device="cuda"):
        super().__init__(
            batch_size=batch_size, agents_per_hp=agents_per_hp, hp_bank=hp_bank,
            num_nodes=num_nodes, dim=dim, input_dim=input_dim,
            min_thinking_steps=min_thinking_steps, settled_patience=settled_patience,
            crust_min_ratio=crust_min_ratio, device=device,
        )
        del self.motor_enc_from, self.motor_enc_to, self.spatial_affinity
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

    def _project_motor(self, state):
        h_idx = self.hp_ids
        motor = state[-self.motor_nodes_count:, :, :].permute(1, 0, 2).reshape(self.B, self.motor_dim)
        nm = F.normalize(motor, p=2, dim=-1)
        raw_logits = torch.bmm(nm.unsqueeze(1), self.motor_proj).squeeze(1)
        logit_sc = self.hp.action_logit_scale[h_idx].view(self.B, 1)
        return nm, raw_logits, logit_sc

    def sample_actions(self, state, stress, drive_vec=None, act_noise_mult=8.0):
        nm, raw_logits, logit_sc = self._project_motor(state)
        ds = self.hp.dust_sigma[self.hp_ids]
        stress_ratio = stress / (self.hp.noise_cap[self.hp_ids] + 1e-6)
        drive = 1.0 + 2.0 * stress_ratio.view(self.B, 1)
        if drive_vec is not None:
            drive = drive + drive_vec.view(self.B, 1)

        clean_acts = torch.argmax(raw_logits * logit_sc, dim=-1)
        v = torch.randn(self.B, self.num_actions, device=state.device)
        pert_scale = (ds.view(self.B, 1) * act_noise_mult) * drive
        pert_acts = torch.argmax((raw_logits + pert_scale * v) * logit_sc, dim=-1)
        return pert_acts, clean_acts, nm, v


def apply_motor_update(raw_m: BenchMazeNet, idx, delta_raw_or_norm, m_lr,
                       rms_eps=1e-3, dust_wd=0.1, pre_normalized=False):
    g_m = delta_raw_or_norm if pre_normalized else rms_norm_delta(delta_raw_or_norm, floor=rms_eps)
    lr = m_lr.view(-1, 1, 1)
    wd_shrink = weight_decay_shrink(lr, dust_wd)
    if idx is None:
        m_cur = raw_m.motor_proj.data
        m_new = crust_normalize(
            m_cur * wd_shrink - lr * project_to_sphere_tangent(g_m, m_cur, dim=-2),
            1.0, min_ratio=raw_m.crust_min_ratio, dim=-2
        )
        raw_m.motor_proj.data.copy_(torch.where((m_lr > 0).view(-1, 1, 1), m_new, m_cur))
    else:
        m_cur = raw_m.motor_proj.data[idx]
        raw_m.motor_proj.data[idx] = crust_normalize(
            m_cur * wd_shrink - lr * project_to_sphere_tangent(g_m, m_cur, dim=-2),
            1.0, min_ratio=raw_m.crust_min_ratio, dim=-2
        )


# ==========================================
# 2. LIGHTWEIGHT KVars ZIPF BANK & STATE
# ==========================================
class ZipfBank:
    def __init__(self, dim: int, device: torch.device, k_init=32, k_max=64, buf_size=1024, reproj=50):
        self.dim, self.device = dim, device
        self.k_init, self.min_k, self.k_max = k_init, max(8, k_init // 2), k_max
        self.buf_size, self.reproj = buf_size, reproj
        self.buf = torch.empty((buf_size, dim), device=device)
        self.ptr = self.filled = self.step_count = 0
        self.obs_mean = torch.zeros((1, dim), device=device)
        self.obs_var = torch.ones((1, dim), device=device)
        self.norm_n = 0
        self.M = self.V_diag = self.cluster_w = None

    @torch.no_grad()
    def predict(self, s_in: torch.Tensor):
        x = s_in[:, :self.dim].float()
        self.norm_n += 1
        a = max(0.02, 1.0 / self.norm_n)
        bm = x.mean(dim=0, keepdim=True)
        bv = (x - bm).square().mean(dim=0, keepdim=True)
        self.obs_mean.mul_(1.0 - a).add_(bm, alpha=a)
        self.obs_var.mul_(1.0 - a).add_(bv, alpha=a)
        r = (x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-4)

        n = r.shape[0]
        end = self.ptr + n
        if end <= self.buf_size:
            self.buf[self.ptr:end].copy_(r)
        else:
            f = self.buf_size - self.ptr
            self.buf[self.ptr:].copy_(r[:f])
            self.buf[:n - f].copy_(r[f:])
        self.ptr = end % self.buf_size
        self.filled = min(self.buf_size, self.filled + n)
        self.step_count += 1

        parent_idx = old_to_new = None
        if self.filled >= self.buf_size and (self.M is None or self.step_count % self.reproj == 0):
            xb = self.buf[:self.filled]
            if self.M is None:
                self.M, self.V_diag, self.cluster_w, _, _ = kvars_fit(
                    xb, k_init=self.k_init, em_iters=10, auto_merge=False,
                    sub_n=min(1024, self.filled), robust_cap_q=0.95,
                    min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                )
            else:
                Mp, Vp, wp = self.M, self.V_diag, self.cluster_w
                Mn, Vn, wn, _, _ = kvars_reproject_step(
                    xb, M_prev=Mp, V_prev=Vp, w_prev=wp, em_iters=3,
                    auto_merge=(Mp.shape[0] > self.min_k), allow_split=True, k_max=self.k_max,
                    collide_drop_thresh=0.11, sub_n=min(1024, self.filled), robust_cap_q=0.95,
                    min_child_w=4.0, var_shrink=8.0, var_floor=1e-4, use_rank1=False,
                    rank1_prev=None, prior_weight=16.0, ood_z=3.0, min_ood_pts=10,
                )
                if Mn.shape[0] >= min(self.min_k, Mp.shape[0]):
                    parent_idx = kvars_predict(Mn, Mp, Vp, wp)
                    old_to_new = kvars_predict(Mp, Mn, Vn, wn)
                    self.M, self.V_diag, self.cluster_w = Mn, Vn, wn

        if self.M is None:
            B = s_in.shape[0]
            return torch.zeros(B, dtype=torch.long, device=self.device), torch.zeros(B, device=self.device), torch.ones(B, device=self.device), None, None

        k_idx = kvars_predict(r, self.M, self.V_diag, self.cluster_w)
        d_sq = ((r - self.M[k_idx]).pow(2) / (self.V_diag[k_idx] + 0.05)).mean(dim=-1)
        rar = torch.clamp(1.0 / torch.sqrt(self.cluster_w[k_idx] * float(self.M.shape[0]) + 0.25), 0.5, 2.0)
        return k_idx, d_sq, rar, parent_idx, old_to_new


class HeadToHeadCredit:
    """Implements all 4 motor-credit optimizers on top of identical core state."""
    def __init__(self, variant: str, B: int, N: int, D: int, motor_dim: int, k_max: int, device: torch.device):
        assert variant in VARIANTS
        self.variant = variant
        self.B, self.device = B, device
        self.use_r2 = variant in ("r2_only", "zipf_r2")
        self.use_zipf = variant in ("zipf_only", "zipf_r2")

        self.m_fast = torch.zeros((B, motor_dim, 4), device=device)
        self.m_slow = torch.zeros((B, motor_dim, 4), device=device)
        self.last_v = torch.zeros((B, 4), device=device)
        self.pest = torch.zeros(B, device=device)
        self.ep_step = torch.zeros(B, dtype=torch.long, device=device)

        # Temporal FVU (r2_only / zipf_r2)
        self.tgt_mean = torch.zeros((N, B, D), device=device)
        self.tgt_var = torch.zeros(B, device=device)

        # Global Cov(m, y) for r2_only
        self.g_m_mean = torch.zeros((B, motor_dim, 4), device=device)
        self.g_m_var = torch.zeros((B, motor_dim, 4), device=device)
        self.g_cov_my = torch.zeros((B, motor_dim, 4), device=device)
        self.g_y_mean = torch.zeros(B, device=device)
        self.g_y_var = torch.zeros(B, device=device)
        self.g_n = torch.zeros(B, device=device)

        # Zipf persistent V_k + revisit + per-cluster Cov(v, y | k)
        self.prev_k = torch.full((B,), -1, dtype=torch.long, device=device)
        self.visit_decay = torch.zeros((B, k_max), device=device)
        self.v_k = torch.zeros((B, k_max), device=device)
        self.v_k_init = torch.zeros((B, k_max), dtype=torch.bool, device=device)
        self.v_mean_k = torch.zeros((B, k_max, 4), device=device)
        self.v_var_k = torch.zeros((B, k_max, 4), device=device)
        self.cov_vy_k = torch.zeros((B, k_max, 4), device=device)
        self.y_mean_k = torch.zeros((B, k_max), device=device)
        self.y_var_k = torch.zeros((B, k_max), device=device)
        self.n_k = torch.zeros((B, k_max), device=device)

        self.last_r2 = torch.zeros(B, device=device)
        self.last_revisit = torch.zeros(B, device=device)

    def remap(self, parent_idx, old_to_new):
        if parent_idx is None or not self.use_zipf:
            return
        kn = parent_idx.shape[0]
        for b in (self.v_k, self.v_k_init, self.visit_decay, self.y_mean_k, self.y_var_k, self.n_k):
            b[:, :kn] = b[:, parent_idx].clone()
        for b3 in (self.v_mean_k, self.v_var_k, self.cov_vy_k):
            b3[:, :kn] = b3[:, parent_idx].clone()
        hp = self.prev_k >= 0
        if old_to_new is not None and hp.any():
            self.prev_k[hp] = old_to_new[self.prev_k[hp].clamp(max=old_to_new.shape[0] - 1)]

    def reset_ep(self, mask: torch.Tensor):
        self.m_fast[mask] = 0.0
        self.m_slow[mask] = 0.0
        self.last_v[mask] = 0.0
        self.pest[mask] = 0.0
        self.ep_step[mask] = 0
        self.tgt_mean[:, mask, :] = 0.0
        self.tgt_var[mask] = 0.0
        self.prev_k[mask] = -1
        self.visit_decay[mask] = 0.0
        self.last_revisit[mask] = 0.0

    def m_eff(self):
        return (0.65 * self.m_fast + 0.35 * self.m_slow) if self.use_zipf else self.m_fast

    def step_update(self, raw_m: BenchMazeNet, raw_mse, cur_tgt, nm, th, k_idx, d_sq, m_lr):
        B = self.B
        ba = torch.arange(B, device=self.device)
        ms = self.ep_step
        is_s0, is_s1, can_upd = (ms == 0), (ms == 1), (ms >= 2)

        # ---- A. Error/Surprise Signal ----
        if self.variant == "reg_dust":
            # Exact NC26 motor surprise
            has_prev = can_upd & (self.pest > 0)
            y = torch.where(has_prev, torch.clamp(0.05 * (raw_mse - self.pest) / (self.pest + 1e-4), -2.0, 2.0), 0.0)
            self.pest.copy_(torch.where(is_s0 | is_s1, raw_mse, 0.90 * self.pest + 0.10 * raw_mse))
            self.ep_step.add_(1)
            apply_motor_update(raw_m, None, y.view(B, 1, 1) * self.m_fast, torch.where(has_prev, m_lr, 0.0))
            return

        # Temporal target variance for FVU (1 - R^2)
        at = torch.clamp(1.0 / (ms.float() + 1.0), min=0.08)
        diff_sq = (cur_tgt - self.tgt_mean).square().mean(dim=(0, 2))
        self.tgt_mean.copy_(torch.where(is_s0.view(1, B, 1), cur_tgt, (1.0 - at.view(1, B, 1)) * self.tgt_mean + at.view(1, B, 1) * cur_tgt))
        self.tgt_var.copy_(torch.where(is_s0, torch.zeros_like(self.tgt_var), (1.0 - at) * self.tgt_var + at * diff_sq))
        cur_fvu = torch.clamp(raw_mse / (self.tgt_var + 1e-3), max=5.0)

        if self.variant == "r2_only":
            cur_err = cur_fvu * (1.0 + 2.0 * th)
            has_prev = can_upd & (self.pest > 0)
            y = torch.where(has_prev, torch.clamp(0.10 * (cur_err - self.pest) / (self.pest + 0.05), -2.0, 2.0), 0.0)
            self.pest.copy_(torch.where(is_s1, cur_err, torch.where(can_upd, 0.90 * self.pest + 0.10 * cur_err, self.pest)))
            self.ep_step.add_(1)

            # Global Cov(m_fast, y)
            self.g_n += has_prev.float()
            ak = torch.clamp(1.0 / (self.g_n + 1.0), min=0.02)
            dy = y - self.g_y_mean
            self.g_y_mean.copy_(torch.where(has_prev, (1.0 - ak) * self.g_y_mean + ak * y, self.g_y_mean))
            self.g_y_var.copy_(torch.where(has_prev, (1.0 - ak) * self.g_y_var + ak * dy.square(), self.g_y_var))
            ak3, hp3 = ak.view(B, 1, 1), has_prev.view(B, 1, 1)
            dm = self.m_fast - self.g_m_mean
            self.g_m_mean.copy_(torch.where(hp3, (1.0 - ak3) * self.g_m_mean + ak3 * self.m_fast, self.g_m_mean))
            self.g_m_var.copy_(torch.where(hp3, (1.0 - ak3) * self.g_m_var + ak3 * dm.square(), self.g_m_var))
            self.g_cov_my.copy_(torch.where(hp3, (1.0 - ak3) * self.g_cov_my + ak3 * (dm * dy.view(B, 1, 1)), self.g_cov_my))

            r = torch.clamp(self.g_cov_my / torch.sqrt(self.g_m_var * self.g_y_var.view(B, 1, 1) + 1e-8), -1.0, 1.0)
            r2 = (r * r) * (self.g_n / (self.g_n + 16.0)).view(B, 1, 1)
            r2_peak = r2.amax(dim=(1, 2))
            self.last_r2.copy_(torch.where(has_prev, r2_peak, self.last_r2))

            # Blend weighted by ACTUAL r2_peak BEFORE rms_norm_delta
            mix = torch.clamp(r2_peak, 0.0, 0.65).view(B, 1, 1)
            raw_delta = (1.0 - mix) * (y.view(B, 1, 1) * self.m_fast) + mix * (torch.sign(r) * r2)
            apply_motor_update(raw_m, None, raw_delta, torch.where(has_prev, m_lr, 0.0))
            return

        # ---- Zipf V_k TD (zipf_only and zipf_r2) ----
        rev = self.visit_decay[ba, k_idx]
        self.visit_decay.copy_((self.visit_decay * 0.92).scatter_add(1, k_idx.unsqueeze(1), torch.full((B, 1), 0.35, device=self.device)).clamp(max=1.0))
        self.last_revisit.copy_(rev)

        cur_eff = torch.clamp(cur_fvu * (1.0 + 2.0 * th) * (1.0 + 0.6 * rev) - 0.05 * torch.log1p(d_sq.clamp(max=10.0)), min=0.0)
        pks = self.prev_k.clamp(min=0)
        hpk = can_upd & (self.prev_k >= 0)

        cvk, cinit = self.v_k[ba, k_idx], self.v_k_init[ba, k_idx]
        self.v_k.scatter_(1, k_idx.unsqueeze(1), torch.where(~cinit, cur_eff, cvk).unsqueeze(1))
        self.v_k_init.scatter_(1, k_idx.unsqueeze(1), torch.ones((B, 1), dtype=torch.bool, device=self.device))

        v_curr, v_prev = self.v_k[ba, k_idx], self.v_k[ba, pks]
        td_tgt = cur_eff + 0.90 * v_curr
        td_err = torch.where(hpk, td_tgt - v_prev, 0.0)
        self.v_k.scatter_(1, pks.unsqueeze(1), torch.where(hpk, 0.85 * v_prev + 0.15 * td_tgt, v_prev).unsqueeze(1))

        base_surp = (cur_eff - self.pest) / (self.pest + 0.05)
        td_surp = td_err / (v_prev + 0.05)
        y = torch.where(hpk, torch.clamp(0.10 * (0.5 * base_surp + 0.5 * td_surp), -2.0, 2.0), 0.0)
        self.pest.copy_(torch.where(is_s1, cur_eff, torch.where(can_upd, 0.90 * self.pest + 0.10 * cur_eff, self.pest)))
        self.ep_step.add_(1)

        if self.variant == "zipf_only":
            apply_motor_update(raw_m, None, y.view(B, 1, 1) * self.m_eff(), torch.where(hpk, m_lr, 0.0))
            return

        # ---- zipf_r2: Per-Cluster (B, k_max, 4) Cov(last_v, y | prev_k) ----
        nk_p = self.n_k[ba, pks]
        ak = torch.clamp(1.0 / (nk_p + 1.0), min=0.03)
        ym_p, yv_p = self.y_mean_k[ba, pks], self.y_var_k[ba, pks]
        dy_k = y - ym_p
        self.y_mean_k.scatter_(1, pks.unsqueeze(1), torch.where(hpk, (1.0 - ak) * ym_p + ak * y, ym_p).unsqueeze(1))
        self.y_var_k.scatter_(1, pks.unsqueeze(1), torch.where(hpk, (1.0 - ak) * yv_p + ak * dy_k.square(), yv_p).unsqueeze(1))
        self.n_k.scatter_(1, pks.unsqueeze(1), torch.where(hpk, nk_p + 1.0, nk_p).unsqueeze(1))

        ak2, upd2 = ak.unsqueeze(1), hpk.unsqueeze(1)
        vm_p, vv_p, cov_p = self.v_mean_k[ba, pks], self.v_var_k[ba, pks], self.cov_vy_k[ba, pks]
        dv_k = self.last_v - vm_p
        pk3 = pks.view(B, 1, 1).expand(B, 1, 4)
        self.v_mean_k.scatter_(1, pk3, torch.where(upd2, (1.0 - ak2) * vm_p + ak2 * self.last_v, vm_p).unsqueeze(1))
        self.v_var_k.scatter_(1, pk3, torch.where(upd2, (1.0 - ak2) * vv_p + ak2 * dv_k.square(), vv_p).unsqueeze(1))
        self.cov_vy_k.scatter_(1, pk3, torch.where(upd2, (1.0 - ak2) * cov_p + ak2 * (dv_k * dy_k.unsqueeze(1)), cov_p).unsqueeze(1))

        cov_c = self.cov_vy_k[ba, k_idx]
        vv_c, yv_c = self.v_var_k[ba, k_idx], self.y_var_k[ba, k_idx].unsqueeze(1)
        nk_c = self.n_k[ba, k_idx]
        r_k = torch.clamp(cov_c / torch.sqrt(vv_c * yv_c + 1e-8), -1.0, 1.0)
        r2_k = (r_k * r_k) * (nk_c / (nk_c + 12.0)).unsqueeze(1)
        r2_peak = r2_k.amax(dim=-1)
        self.last_r2.copy_(torch.where(hpk, r2_peak, self.last_r2))

        # Key fix: mix gated by actual r2_peak, blended BEFORE rms_norm_delta
        mix = torch.clamp(r2_peak, 0.0, 0.65).view(B, 1, 1)
        g_corr_raw = nm.unsqueeze(-1) * (torch.sign(r_k) * r2_k).unsqueeze(1)
        raw_delta = (1.0 - mix) * (y.view(B, 1, 1) * self.m_eff()) + mix * g_corr_raw
        apply_motor_update(raw_m, None, raw_delta, torch.where(hpk, m_lr, 0.0))

    def record_action(self, nm, v, k_idx, rar):
        dm = nm.unsqueeze(-1) * v.unsqueeze(1)
        self.m_fast.mul_(0.85 if self.use_zipf else 0.90).add_(dm)
        if self.use_zipf:
            is_trans = (self.prev_k >= 0) & (k_idx != self.prev_k)
            sg = torch.where(is_trans, rar, 0.0).view(-1, 1, 1)
            self.m_slow.mul_(0.97).add_(sg * dm)
        self.last_v.copy_(v)
        self.prev_k.copy_(k_idx)


# ==========================================
# 3. BENCHMARK TASKS (KNOWN OPTIMA)
# ==========================================
class NoiseReductionCompassEnv:
    """
    Task 1 (Zero External Reward):
      4 clean orthogonal cues in dims 0..21.
      Action == cue -> predictable low-noise transition (std=0.02) & cue advances.
      Action != cue -> high stochastic noise (std=0.80) & cue stays stuck.
      Known Random = 25.0%, Known Optimal = 100.0%.
    """
    def __init__(self, B: int, device: torch.device):
        self.B, self.device = B, device
        # 4 distinct sensory patterns across 22 dims
        patterns = torch.zeros(4, 22, device=device)
        for c in range(4):
            patterns[c, c * 5 : c * 5 + 5] = 1.0
        self.patterns = patterns
        self.cue = torch.randint(0, 4, (B,), device=device)
        self.last_noise = torch.full((B,), 0.2, device=device)
        self.hunger = torch.zeros(B, device=device)

    def get_obs(self, stress: torch.Tensor):
        base = self.patterns[self.cue]
        s_spatial = base + torch.randn_like(base) * self.last_noise.unsqueeze(1)
        s_som = torch.randn(self.B, 10, device=self.device) * (self.last_noise.unsqueeze(1) + stress.unsqueeze(1))
        return torch.cat([s_spatial, s_som], dim=1), self.hunger

    def step(self, actions: torch.Tensor):
        correct = (actions == self.cue)
        self.last_noise = torch.where(correct, torch.full_like(self.last_noise, 0.02), torch.full_like(self.last_noise, 0.80))
        self.hunger = torch.where(correct, torch.zeros_like(self.hunger), (self.hunger + 0.05).clamp(max=1.0))
        # Deterministic predictable advance on correct, stuck on wrong
        next_cue = (self.cue + 1) % 4
        self.cue = torch.where(correct, next_cue, self.cue)
        return correct


class MiniMaze6x6Env:
    """
    Task 2 (Sparse Goal 6x6 Solvable Maze):
      Known Random Walk ~ 35-42 steps (~30-40% <=20st).
      Known Optimal ~ 5-6 steps (100% <=20st).
    """
    def __init__(self, B: int, size=6, wall_density=0.18, hunger_rate=0.04, pool_size=500, device="cuda"):
        self.B, self.size, self.hunger_rate, self.device = B, size, hunger_rate, device
        self.pool = torch.stack([self._gen_maze(size, wall_density) for _ in range(pool_size)]).to(device)
        self.grid = torch.zeros(B, size, size, device=device)
        self.pos = torch.full((B, 2), size // 2, dtype=torch.long, device=device)
        self.hunger = torch.zeros(B, device=device)
        self.steps = torch.zeros(B, dtype=torch.long, device=device)
        self.reset()

    @staticmethod
    def _gen_maze(size, wd):
        sp = (size // 2, size // 2)
        while True:
            gp = (random.randint(0, size - 1), random.randint(0, size - 1))
            if gp == sp or abs(gp[0] - sp[0]) + abs(gp[1] - sp[1]) < 2:
                continue
            g = torch.zeros(size, size)
            for r in range(size):
                for c in range(size):
                    if (r, c) not in (sp, gp) and random.random() < wd:
                        g[r, c] = 1.0
            q, vis = [sp], {sp}
            while q:
                r, c = q.pop(0)
                if (r, c) == gp:
                    g[gp] = 2.0
                    return g
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < size and 0 <= nc < size and g[nr, nc] != 1.0 and (nr, nc) not in vis:
                        vis.add((nr, nc))
                        q.append((nr, nc))

    def reset(self, mask=None):
        idx = torch.arange(self.B, device=self.device) if mask is None else torch.nonzero(mask, as_tuple=True)[0]
        if idx.numel() == 0:
            return
        self.pos[idx] = self.size // 2
        self.hunger[idx] = 0.0
        self.steps[idx] = 0
        self.grid[idx] = self.pool[torch.randint(0, self.pool.shape[0], (idx.numel(),), device=self.device)]

    def get_obs(self, stress: torch.Tensor):
        ba = torch.arange(self.B, device=self.device)
        x, y = self.pos[:, 0], self.pos[:, 1]
        dirs = torch.tensor([[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[-1,1],[1,-1],[1,1]], device=self.device)
        st = torch.arange(1, self.size + 1, device=self.device)
        cx = x.view(self.B, 1, 1) + dirs[:, 0].view(1, 8, 1) * st.view(1, 1, -1)
        cy = y.view(self.B, 1, 1) + dirs[:, 1].view(1, 8, 1) * st.view(1, 1, -1)
        oob = (cx < 0) | (cx >= self.size) | (cy < 0) | (cy >= self.size)
        gv = self.grid[ba.view(self.B, 1, 1), cx.clamp(0, self.size - 1), cy.clamp(0, self.size - 1)]
        iw, ig = (gv == 1.0) | oob, (gv == 2.0) & ~oob
        any_h = iw | ig
        h_idx = torch.argmax(any_h.float(), dim=-1)
        has_h = any_h.any(dim=-1)
        dist = torch.where(has_h, h_idx.float() + 1.0, float(self.size)) / float(self.size)
        ht = torch.where(torch.gather(iw, -1, h_idx.unsqueeze(-1)).squeeze(-1), 1.0,
                         torch.where(torch.gather(ig, -1, h_idx.unsqueeze(-1)).squeeze(-1), 2.0, 0.0)) / 3.0
        base = torch.cat([
            (x.float() / (self.size - 1)).unsqueeze(1),
            (y.float() / (self.size - 1)).unsqueeze(1),
            (torch.where(x == 0, 1.0, self.grid[ba, (x - 1).clamp(0), y]) == 1.0).float().unsqueeze(1),
            (torch.where(x == self.size - 1, 1.0, self.grid[ba, (x + 1).clamp(max=self.size-1), y]) == 1.0).float().unsqueeze(1),
            (torch.where(y == 0, 1.0, self.grid[ba, x, (y - 1).clamp(0)]) == 1.0).float().unsqueeze(1),
            (torch.where(y == self.size - 1, 1.0, self.grid[ba, x, (y + 1).clamp(max=self.size-1)]) == 1.0).float().unsqueeze(1),
            dist, ht,
        ], dim=1)
        h = self.hunger.unsqueeze(1)
        noise = apply_spectral_filter(torch.randn_like(base), 1.0, 0.5) * (0.5 * (h ** 2) + stress.unsqueeze(1))
        som = apply_spectral_filter(torch.randn(self.B, 10, device=self.device), 1.0, 0.5) * (h ** 1.5 + stress.unsqueeze(1))
        return torch.cat([base * (1.0 - 0.35 * h).clamp(min=0.25) + noise, som], dim=1), self.hunger

    def step(self, actions: torch.Tensor):
        dx = torch.tensor([-1, 1, 0, 0], device=self.device)
        dy = torch.tensor([0, 0, -1, 1], device=self.device)
        nx = (self.pos[:, 0] + dx[actions]).clamp(0, self.size - 1)
        ny = (self.pos[:, 1] + dy[actions]).clamp(0, self.size - 1)
        ba = torch.arange(self.B, device=self.device)
        wall = (self.grid[ba, nx, ny] == 1.0)
        fx = torch.where(wall, self.pos[:, 0], nx)
        fy = torch.where(wall, self.pos[:, 1], ny)
        goal = (self.grid[ba, fx, fy] == 2.0)
        self.pos = torch.stack([fx, fy], dim=1)
        self.hunger = torch.where(goal, torch.zeros_like(self.hunger), (self.hunger + self.hunger_rate).clamp(max=1.0))
        self.steps += 1
        return goal


# ==========================================
# 4. RUNNERS
# ==========================================
def run_compass_variant(variant: str, args, device: torch.device):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    B, G, K = args.batch_size, args.batch_size // args.agents_per_hp, args.agents_per_hp
    hp_bank = HyperParamBank(HP_SPECS, num_hps=G, seed=args.seed, device=device)
    model = BenchMazeNet(B, K, hp_bank, num_nodes=args.num_nodes, dim=32, input_dim=32,
                         min_thinking_steps=2, settled_patience=1, device=device).to(device)
    raw_m = unwrap_model(model)
    m_lr = hp_bank.motor_dust_lr[raw_m.hp_ids] * args.motor_lr_scale
    env = NoiseReductionCompassEnv(B, device)
    bufs = model.init_states(B)
    stress = hp_bank.noise_cap[raw_m.hp_ids] * 0.55
    credit = HeadToHeadCredit(variant, B, args.num_nodes, 32, raw_m.motor_dim, 64, device)
    zipf = ZipfBank(22, device, k_init=16, k_max=64, buf_size=512, reproj=50) if credit.use_zipf else None
    all_true = torch.ones(B, dtype=torch.bool, device=device)

    acc_hist, clean_hist = [], []
    t0 = time.time()
    for step in range(1, args.compass_steps + 1):
        s_in, th = env.get_obs(stress)
        if zipf is not None:
            k_idx, d_sq, rar, p_idx, o2n = zipf.predict(s_in)
            credit.remap(p_idx, o2n)
        else:
            k_idx = torch.zeros(B, dtype=torch.long, device=device)
            d_sq = torch.zeros(B, device=device)
            rar = torch.ones(B, device=device)

        lat = raw_m.project_sensory(s_in)
        cur_loss, ns, no, ne, nl, _, s_traj, _, raw_mse, cur_tgt, _ = model(
            s_in, th, bufs.s, bufs.o, bufs.e, bufs.l, thinking_steps=args.compass_think, precomputed_latents=lat
        )
        bufs = AgentBuffers(ns, no, ne, nl)
        nm_c, _, _ = raw_m._project_motor(ns)
        credit.step_update(raw_m, raw_mse, cur_tgt, nm_c, th, k_idx, d_sq, m_lr)

        acts, clean_acts, nm, v = raw_m.sample_actions(ns, stress, act_noise_mult=args.act_noise_mult)
        credit.record_action(nm, v, k_idx, rar)

        correct = env.step(acts)
        clean_ok = (clean_acts == env.cue)
        nc26.PLY_STEP_COUNTER += 2
        dust_update_ply_full(model, s_in, lat, th, s_traj, ne, nl, all_true, all_true, dust_grad_clip=1.0)

        acc_hist.append(correct.float())
        clean_hist.append(clean_ok.float())
        if step % 150 == 0 or step == args.compass_steps:
            w_acc = torch.stack(acc_hist[-50:]).mean().item() * 100.0
            w_cln = torch.stack(clean_hist[-50:]).mean().item() * 100.0
            print(f"    [{variant:<9} | step {step:04d}] ExplAcc: {w_acc:5.1f}% | CleanAcc: {w_cln:5.1f}% | Loss: {cur_loss.mean().item():.4f} | R2: {credit.last_r2.mean().item():.3f}")

    dt = time.time() - t0
    final_slot_acc = torch.stack(clean_hist[-100:]).mean(dim=0).view(G, K).mean(dim=1) * 100.0
    return {
        "variant": variant,
        "mean_acc": final_slot_acc.mean().item(),
        "best_hp_acc": final_slot_acc.max().item(),
        "hp0_acc": final_slot_acc[0].item(),
        "r2": credit.last_r2.mean().item(),
        "dt": dt,
    }


def run_maze_variant(variant: str, args, device: torch.device):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    B, G, K = args.batch_size, args.batch_size // args.agents_per_hp, args.agents_per_hp
    hp_bank = HyperParamBank(HP_SPECS, num_hps=G, seed=args.seed, device=device)
    model = BenchMazeNet(B, K, hp_bank, num_nodes=args.num_nodes, dim=32, input_dim=32,
                         min_thinking_steps=2, settled_patience=2, device=device).to(device)
    raw_m = unwrap_model(model)
    m_lr = hp_bank.motor_dust_lr[raw_m.hp_ids] * args.motor_lr_scale
    env = MiniMaze6x6Env(B, size=6, wall_density=0.18, hunger_rate=0.04, device=device)
    bufs = model.init_states(B)
    stress = hp_bank.noise_cap[raw_m.hp_ids] * 0.55
    credit = HeadToHeadCredit(variant, B, args.num_nodes, 32, raw_m.motor_dim, 64, device)
    zipf = ZipfBank(22, device, k_init=32, k_max=64, buf_size=512, reproj=50) if credit.use_zipf else None
    all_true = torch.ones(B, dtype=torch.bool, device=device)

    tot_eps = torch.zeros(B, device=device)
    fast_wins = torch.zeros(B, device=device)
    steps_sum = torch.zeros(B, device=device)
    goals_cnt = 0

    t0 = time.time()
    for step in range(1, args.maze_steps + 1):
        s_in, th = env.get_obs(stress)
        if zipf is not None:
            k_idx, d_sq, rar, p_idx, o2n = zipf.predict(s_in)
            credit.remap(p_idx, o2n)
        else:
            k_idx = torch.zeros(B, dtype=torch.long, device=device)
            d_sq = torch.zeros(B, device=device)
            rar = torch.ones(B, device=device)

        lat = raw_m.project_sensory(s_in)
        cur_loss, ns, no, ne, nl, _, s_traj, _, raw_mse, cur_tgt, _ = model(
            s_in, th, bufs.s, bufs.o, bufs.e, bufs.l, thinking_steps=args.maze_think, precomputed_latents=lat
        )
        bufs = AgentBuffers(ns, no, ne, nl)
        nm_c, _, _ = raw_m._project_motor(ns)
        credit.step_update(raw_m, raw_mse, cur_tgt, nm_c, th, k_idx, d_sq, m_lr)

        drive = 2.0 * th + (2.5 * credit.last_revisit if credit.use_zipf else 0.0)
        acts, _, nm, v = raw_m.sample_actions(ns, stress, drive_vec=drive, act_noise_mult=args.act_noise_mult)
        credit.record_action(nm, v, k_idx, rar)

        goal = env.step(acts)
        nc26.PLY_STEP_COUNTER += 2
        dust_update_ply_full(model, s_in, lat, th, s_traj, ne, nl, all_true, all_true, dust_grad_clip=1.0)

        starved = (~goal) & (env.steps >= 60)
        done = goal | starved
        if done.any():
            di = torch.where(done)[0]
            gi = torch.where(goal)[0]
            if gi.numel() > 0:
                apply_motor_update(raw_m, gi, -credit.m_eff()[gi], m_lr[gi])
            tot_eps[di] += 1.0
            fast_wins[di] += (goal[di] & (env.steps[di] <= 20)).float()
            steps_sum[di] += env.steps[di].float()
            goals_cnt += int(goal.sum().item())
            env.reset(mask=done)
            credit.reset_ep(done)

        if step % 200 == 0 or step == args.maze_steps:
            rate = (fast_wins / tot_eps.clamp(min=1.0)).mean().item() * 100.0
            avg_st = (steps_sum / tot_eps.clamp(min=1.0)).mean().item()
            print(f"    [{variant:<9} | step {step:04d}] Goals: {goals_cnt:5d} | <=20st: {rate:5.1f}% | AvgSt: {avg_st:4.1f} | Hunger: {env.hunger.mean().item():.2f} | R2: {credit.last_r2.mean().item():.3f}")

    dt = time.time() - t0
    hp_fast = ((fast_wins / tot_eps.clamp(min=1.0)) * 100.0).view(G, K).mean(dim=1)
    hp_st = (steps_sum / tot_eps.clamp(min=1.0)).view(G, K).mean(dim=1)
    return {
        "variant": variant,
        "goals": goals_cnt,
        "mean_fast": hp_fast.mean().item(),
        "best_hp_fast": hp_fast.max().item(),
        "mean_steps": hp_st.mean().item(),
        "r2": credit.last_r2.mean().item(),
        "dt": dt,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="both", choices=["compass", "maze", "both"])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--agents_per_hp", type=int, default=8)
    p.add_argument("--num_nodes", type=int, default=24)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--motor_lr_scale", type=float, default=8.0)
    p.add_argument("--act_noise_mult", type=float, default=8.0)
    p.add_argument("--compass_steps", type=int, default=600)
    p.add_argument("--compass_think", type=int, default=4)
    p.add_argument("--maze_steps", type=int, default=800)
    p.add_argument("--maze_think", type=int, default=8)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")

    print("=" * 90)
    print(f" DUST OPTIMIZER HEAD-TO-HEAD (B={args.batch_size}, MotorLR={args.motor_lr_scale}x, Noise={args.act_noise_mult}x, Device={device})")
    print("=" * 90)

    if args.task in ("compass", "both"):
        print("\n[TASK 1] Noise-Reduction Compass (ZERO external reward | Random=25.0%, Optimal=100.0%)")
        res1 = [run_compass_variant(v, args, device) for v in VARIANTS]
        print("\n  --- TASK 1 SUMMARY ---")
        for r in res1:
            print(f"  {r['variant']:<10} | MeanCleanAcc: {r['mean_acc']:5.1f}% | BestHP: {r['best_hp_acc']:5.1f}% | HP#0: {r['hp0_acc']:5.1f}% | R2: {r['r2']:.3f} | {r['dt']:.1f}s")

    if args.task in ("maze", "both"):
        print("\n[TASK 2] 6x6 Mini-Maze (Sparse Goal | Random~38st / ~35% <=20st, Optimal~5.5st / 100%)")
        res2 = [run_maze_variant(v, args, device) for v in VARIANTS]
        print("\n  --- TASK 2 SUMMARY ---")
        for r in res2:
            print(f"  {r['variant']:<10} | Goals: {r['goals']:5d} | <=20st: {r['mean_fast']:5.1f}% (BestHP: {r['best_hp_fast']:5.1f}%) | AvgSt: {r['mean_steps']:4.1f} | R2: {r['r2']:.3f} | {r['dt']:.1f}s")


if __name__ == "__main__":
    main()