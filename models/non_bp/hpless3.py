# models/non_bp/test_adjustments.py
from dataclasses import replace
import math
import os
import sys
import time as _time
import tiktoken
import torch
import torch.nn.functional as F

import parts.utils as utils
import models.non_bp.core as core
from models.non_bp.core import (
    DecodeState,
    EXPERT_IDX,
    EXPERT_NAMES,
    FastDecodeState,
    META_IDX,
    META_NAMES,
    NonBPConfig,
    NonBPLM,
    _get_fast_fit_table,
    evaluate_real_niah,
    fit_regime_em,
    generate_text,
    load_or_build_sppmi,
    lookup_dists_multi,
    predict_from_fit,
    train_nonbp_model,
)


# Runtime overrides used ONLY during --sweep diagnostic mode
_SWEEP_OVERRIDE: dict = {}


# ---------------------------------------------------------------------------
# Derived Category 1 + Category 2 + Category 5 + Krein Helpers
# ---------------------------------------------------------------------------

def smooth_softsign_derived(x: torch.Tensor, delta: float | None = None) -> torch.Tensor:
    d = (1.0 / float(x.shape[-1])) if delta is None else delta
    return x / (torch.sqrt(x * x + d) + 1.0)


def get_spiral_freqs_derived(n_pairs: int, device: torch.device, block_size: int = 512):
    key = (n_pairs, device, block_size)
    cached = core._SPIRAL_FREQ_CACHE.get(key)
    if cached is None:
        T_ref = float(max(4, block_size))
        u = torch.linspace(0.0, 1.0, n_pairs, device=device, dtype=torch.float32) if n_pairs > 1 else torch.zeros((1,), device=device)
        u2 = u * u
        alphas = math.log(2.0) * torch.pow(T_ref, -0.5 * u2)
        omega_max = 0.75 * math.pi
        omega_min = (2.0 * math.pi) / T_ref
        omegas = omega_max * torch.pow(torch.tensor(omega_min / omega_max, device=device, dtype=torch.float32), u2)
        env = torch.exp(-alphas)
        a = (env * torch.cos(omegas)).unsqueeze(0)
        b = (env * torch.sin(omegas)).unsqueeze(0)
        cached = (alphas, omegas, a, b)
        core._SPIRAL_FREQ_CACHE[key] = cached
    return cached


def build_local_flow_derived(s_seq: torch.Tensor, e_seq: torch.Tensor):
    D = s_seq.shape[-1]
    d_fast = D // 2
    delta = 1.0 / float(D)
    w_bind_fast = 2.0 / math.sqrt(float(d_fast))
    w_bind_macro = 2.0 / math.sqrt(float(D))

    t_norm = 1.0 + 0.5 + (1.0 / 6.0)
    w_z, w_v, w_a = 1.0 / t_norm, 0.5 / t_norm, (1.0 / 6.0) / t_norm

    e_prev = torch.cat([torch.zeros_like(e_seq[:, :1, :]), e_seq[:, :-1, :]], dim=1)
    pair_bind = smooth_softsign_derived(e_seq * e_prev, delta=delta)
    z_fast = F.normalize(s_seq[..., :d_fast] + w_bind_fast * pair_bind[..., :d_fast], dim=-1)
    v_fast = z_fast - torch.cat([torch.zeros_like(z_fast[:, :1, :]), z_fast[:, :-1, :]], dim=1)
    a_fast = v_fast - torch.cat([torch.zeros_like(v_fast[:, :1, :]), v_fast[:, :-1, :]], dim=1)
    tau_flow = F.normalize(torch.cat([w_z * z_fast, w_v * v_fast, w_a * a_fast], dim=-1), dim=-1)
    z_macro = F.normalize(s_seq + w_bind_macro * pair_bind, dim=-1)
    return z_macro, tau_flow, z_fast, v_fast


def _krein_split_for_dim(d: int) -> int | None:
    """Returns split index, or None for full spherical cosine."""
    mode = _SWEEP_OVERRIDE.get("krein_mode", "default")
    if mode == "cosine":
        return None
    if mode == "cosine_fl" and d % 3 == 0:
        return None
    if mode == "kinematic_fl" and d % 3 == 0:
        return (d * 2) // 3  # [z_fast, v_fast] positive, [a_fast] inhibitory
    return (d * 3) // 4


def _krein_score_derived(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    split = _krein_split_for_dim(A.shape[-1])
    if split is None:
        return A @ B.T
    return A[..., :split] @ B[..., :split].T - 0.5 * F.relu(-(A[..., split:] @ B[..., split:].T))


def _krein_pair_batch_derived(A: torch.Tensor) -> torch.Tensor:
    split = _krein_split_for_dim(A.shape[-1])
    if split is None:
        return torch.bmm(A, A.transpose(1, 2))
    return torch.bmm(A[..., :split], A[..., :split].transpose(1, 2)) - 0.5 * F.relu(-torch.bmm(A[..., split:], A[..., split:].transpose(1, 2)))


def _krein_fl_hist(fl_curr: torch.Tensor, fl_hist: torch.Tensor) -> torch.Tensor:
    split = _krein_split_for_dim(fl_curr.shape[-1])
    q = fl_curr.unsqueeze(1)
    if split is None:
        return torch.bmm(q, fl_hist.transpose(1, 2)).squeeze(1)
    return torch.bmm(q[:, :, :split], fl_hist[:, :, :split].transpose(1, 2)).squeeze(1) - 0.5 * F.relu(
        -torch.bmm(q[:, :, split:], fl_hist[:, :, split:].transpose(1, 2)).squeeze(1)
    )


def _krein_fl_mat_T(fl_curr: torch.Tensor, p_fl_T: torch.Tensor) -> torch.Tensor:
    split = _krein_split_for_dim(fl_curr.shape[-1])
    if split is None:
        return fl_curr @ p_fl_T
    return (fl_curr[:, :split] @ p_fl_T[:split, :]) - 0.5 * F.relu(-(fl_curr[:, split:] @ p_fl_T[split:, :]))


def _portal_params(K_hub: int, d_fl: int) -> tuple[float, float, float]:
    tau_portal = math.sqrt(math.log(max(2, K_hub)) / float(d_fl))
    hub_decay = 1.0 - 1.0 / float(max(2, K_hub))
    hub_couple = math.sqrt(2.0 * math.log(max(2, K_hub)) / float(d_fl))
    return tau_portal, hub_decay, hub_couple


def _eval_flow_params(d_rand: int, d_fl: int, T_cur: int) -> tuple[float, float, float, float, float]:
    T_fl = float(max(2, T_cur))
    # Under 3/4 Krein signature, positive-cone std is sqrt(3 / (4 * D)) = 0.0765 (vs 1/sqrt(D) = 0.0884 for cosine)
    default_tau_route = math.sqrt(3.0 / (4.0 * float(d_rand)))
    tau_route = _SWEEP_OVERRIDE.get("tau_route", default_tau_route)
    tau_fl_sharp = _SWEEP_OVERRIDE.get("tau_fl_sharp", 1.0 / (2.0 * math.sqrt(float(d_fl))))
    tau_fl_soft = _SWEEP_OVERRIDE.get("tau_fl_soft", 2.0 / math.sqrt(float(d_fl)))
    tau_fl_topic = _SWEEP_OVERRIDE.get("tau_fl_topic", math.sqrt(2.0 * math.log(T_fl) / float(d_fl)))
    doc_decay = _SWEEP_OVERRIDE.get("doc_decay", 1.0 - 1.0 / (math.sqrt(T_fl) * math.log(T_fl)))
    return tau_route, tau_fl_sharp, tau_fl_soft, tau_fl_topic, doc_decay


def _train_encode_pure_fp32_derived(
    E_base: torch.Tensor, C_portal: torch.Tensor, idx: torch.Tensor,
    C_sp: torch.Tensor, S_sp: torch.Tensor, M_c: torch.Tensor,
):
    e_seq = E_base[idx]
    B, T, D = e_seq.shape
    u = e_seq[..., 0::2].permute(2, 1, 0)
    v = e_seq[..., 1::2].permute(2, 1, 0)
    u_out = (torch.bmm(C_sp, u) - torch.bmm(S_sp, v)).permute(2, 1, 0)
    v_out = (torch.bmm(S_sp, u) + torch.bmm(C_sp, v)).permute(2, 1, 0)
    s_seq = torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

    z_macro, tau_flow, z_micro, _ = build_local_flow_derived(s_seq, e_seq)
    d_fl = tau_flow.shape[-1]
    K_hub = C_portal.shape[0]
    tau_portal, _, hub_couple = _portal_params(K_hub, d_fl)
    split = (d_fl * 3) // 4
    tf_flat = tau_flow.reshape(-1, d_fl)
    ks = tf_flat[:, :split] @ C_portal[:, :split].T - 0.5 * F.relu(-(tf_flat[:, split:] @ C_portal[:, split:].T))
    w_hub = F.softmax(ks.view(B, T, K_hub) / tau_portal, dim=-1)
    A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
    coupled = torch.bmm(A_hub, tau_flow)
    tau_coupled = F.normalize(tau_flow + hub_couple * coupled, dim=-1)
    return z_macro, tau_coupled, z_micro


def _train_encode_pure_bf16_derived(
    E_base: torch.Tensor, C_portal: torch.Tensor, idx: torch.Tensor,
    C_sp: torch.Tensor, S_sp: torch.Tensor, M_c: torch.Tensor,
):
    e_seq = E_base[idx]
    B, T, D = e_seq.shape
    ub = e_seq[..., 0::2].permute(2, 1, 0).bfloat16()
    vb = e_seq[..., 1::2].permute(2, 1, 0).bfloat16()
    u_out = (torch.bmm(C_sp, ub) - torch.bmm(S_sp, vb)).float().permute(2, 1, 0)
    v_out = (torch.bmm(S_sp, ub) + torch.bmm(C_sp, vb)).float().permute(2, 1, 0)
    s_seq = torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

    z_macro, tau_flow, z_micro, _ = build_local_flow_derived(s_seq, e_seq)
    d_fl = tau_flow.shape[-1]
    K_hub = C_portal.shape[0]
    tau_portal, _, hub_couple = _portal_params(K_hub, d_fl)
    split = (d_fl * 3) // 4
    tf_flat = tau_flow.reshape(-1, d_fl)
    ks = tf_flat[:, :split] @ C_portal[:, :split].T - 0.5 * F.relu(-(tf_flat[:, split:] @ C_portal[:, split:].T))
    w_hub = F.softmax(ks.view(B, T, K_hub) / tau_portal, dim=-1).bfloat16()
    A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
    coupled = torch.bmm(A_hub, tau_flow.bfloat16()).float()
    tau_coupled = F.normalize(tau_flow + hub_couple * coupled, dim=-1)
    return z_macro, tau_coupled, z_micro


_ORIG_INIT = NonBPLM.__init__


def init_adjusted(self: NonBPLM, cfg: NonBPConfig, sppmi_uv: tuple[torch.Tensor, torch.Tensor]):
    _ORIG_INIT(self, cfg, sppmi_uv)
    dr = float(cfg.d_rand)
    eta_d = 1.0 / math.sqrt(dr)
    eta_val = 0.25  # (1/4, 3/4) semantic/random energy equipartition for DMH values
    self.E_base = F.normalize(math.sqrt(1.0 - eta_d) * self.U_sem + math.sqrt(eta_d) * self.E_rand, dim=-1)
    self.E_val_dmh = F.normalize(math.sqrt(eta_val) * self.V_sem + math.sqrt(1.0 - eta_val) * self.E_val_extra, dim=-1)


@torch.no_grad()
def encode_coupled_flows_derived(self: NonBPLM, idx: torch.Tensor, return_state: bool = False):
    e_seq = self.E_base[idx]
    s_seq = core.apply_complex_spiral(e_seq)
    z_macro, tau_flow, z_micro, v_fast = build_local_flow_derived(s_seq, e_seq)
    B, T, d_fl = tau_flow.shape
    K_hub = self.C_portal.shape[0]
    tau_portal, hub_decay, hub_couple = _portal_params(K_hub, d_fl)

    w_hub = F.softmax(self._krein_score(tau_flow.reshape(-1, d_fl), self.C_portal).view(B, T, -1) / tau_portal, dim=-1)
    if T <= 512:
        M_c = core._get_causal_exp_mat(max(T, 512), hub_decay, strict=True, device=self.dev)[:T, :T]
        A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
        coupled = torch.bmm(A_hub, tau_flow)
        tau_coupled = F.normalize(tau_flow + hub_couple * coupled, dim=-1)
        if return_state:
            hub_after_last = (M_c[-1].view(1, T, 1, 1) * (w_hub.unsqueeze(-1) * tau_flow.unsqueeze(2))).sum(dim=1) + (
                w_hub[:, -1].unsqueeze(-1) * tau_flow[:, -1].unsqueeze(1)
            )
    else:
        d_pos = torch.arange(T, device=self.dev, dtype=torch.float32)
        h_hub = torch.where(d_pos > 0, hub_decay ** d_pos, 0.0)
        n_fft = 1 << (2 * T - 1).bit_length()
        H_f = torch.fft.rfft(h_hub, n=n_fft)
        hub_mem = torch.empty((B, T, K_hub, d_fl), device=self.dev, dtype=torch.float32)
        for bs in range(0, B, 4):
            be = min(B, bs + 4)
            inp = (w_hub[bs:be].unsqueeze(-1) * tau_flow[bs:be].unsqueeze(2)).float()
            I_f = torch.fft.rfft(inp, n=n_fft, dim=1)
            hub_mem[bs:be] = torch.fft.irfft(I_f * H_f.view(1, -1, 1, 1), n=n_fft, dim=1)[:, :T]
        tau_coupled = F.normalize(tau_flow + hub_couple * (w_hub.unsqueeze(-1) * hub_mem).sum(dim=2), dim=-1)
        if return_state:
            hub_after_last = hub_mem[:, -1] + w_hub[:, -1].unsqueeze(-1) * tau_flow[:, -1].unsqueeze(1)
    if not return_state:
        return z_macro, tau_coupled, z_micro, e_seq
    return z_macro, tau_coupled, z_micro, e_seq, (
        s_seq[:, -1].clone(), z_micro[:, -1].clone(), v_fast[:, -1].clone(), hub_after_last.clone(), e_seq[:, -1].clone()
    )


@torch.no_grad()
def observe_batch_derived(self: NonBPLM, bx: torch.Tensor, by: torch.Tensor, step: int):
    T = bx.shape[1]
    use_bf16 = self.cfg.train_bf16 and (self.dev.type == "cuda")
    if T <= 512:
        n_pairs = self.cfg.d_rand // 2
        d_fl = 3 * n_pairs
        _, hub_decay, _ = _portal_params(self.C_portal.shape[0], d_fl)
        if use_bf16:
            C_sp, S_sp = core._get_spiral_bf16(T, n_pairs, self.dev)
            M_c = core._get_causal_exp_bf16(T, hub_decay, strict=True, device=self.dev)
        else:
            C_sp, S_sp = core._get_spiral_f32(T, n_pairs, self.dev)
            M_c = core._get_causal_exp_mat(max(T, 512), hub_decay, strict=True, device=self.dev)[:T, :T]
        if self.cfg.compile_train and self.dev.type == "cuda":
            encode_fn, assign_fn = core._get_compiled_train_fns(use_bf16)
        else:
            encode_fn = core._train_encode_pure_bf16 if use_bf16 else core._train_encode_pure_fp32
            assign_fn = core._train_assign_pure_bf16 if use_bf16 else core._train_assign_pure_fp32
        zm, fl, mi = encode_fn(self.E_base, self.C_portal, bx, C_sp, S_sp, M_c)
    else:
        zm, fl, mi, _ = self.encode_coupled_flows(bx)
        assign_fn = core._train_assign_pure_bf16 if use_bf16 else core._train_assign_pure_fp32

    off = min(self.causal_off, T - 1)
    zm_f = zm[:, off:].reshape(-1, zm.shape[-1])
    fl_f = fl[:, off:].reshape(-1, fl.shape[-1])
    mi_f = mi[:, off:].reshape(-1, mi.shape[-1])
    yy_f = by[:, off:].reshape(-1)
    self._push_ring(zm_f, fl_f, mi_f, yy_f)

    V = self.cfg.vocab_size
    by_flat = by.reshape(-1)
    self.uni_cnt.index_add_(0, by_flat, torch.ones(by_flat.numel(), device=self.dev))

    cls_bx = self.word_cls[bx]
    cls64_bx = self.word_cls64[bx]
    self.wcls_bi_cnt.view(-1).index_add_(
        0, cls_bx.reshape(-1) * V + by_flat, torch.ones(by_flat.numel(), device=self.dev)
    )

    self.t_bi.push((bx.reshape(-1) << 16) | by_flat)
    if T >= 2:
        w0, w1, wt = bx[:, :-1].reshape(-1), bx[:, 1:].reshape(-1), by[:, 1:].reshape(-1)
        c0, c1 = cls_bx[:, :-1].reshape(-1), cls_bx[:, 1:].reshape(-1)
        c64_0 = cls64_bx[:, :-1].reshape(-1)
        self.t_tri.push((w0 << 32) | (w1 << 16) | wt)
        self.t_skip.push((w0 << 16) | wt)
        self.t_cls_tri.push((c0 << 32) | (w1 << 16) | wt)
        self.t_cls_tri_sym.push((w0 << 32) | (c1 << 16) | wt)
        self.t_cls64_tri.push((c64_0 << 32) | (w1 << 16) | wt)
        self.t_cls_bi2.push((c0 << 32) | (c1 << 16) | wt)
    if T >= 3:
        w_2, w0_q, w1_q, wt_q = bx[:, :-2].reshape(-1), bx[:, 1:-1].reshape(-1), bx[:, 2:].reshape(-1), by[:, 2:].reshape(-1)
        c_2 = cls_bx[:, :-2].reshape(-1)
        c64_2 = cls64_bx[:, :-2].reshape(-1)
        self.t_quad.push((self._hash4(w_2, w0_q, w1_q) << 16) | wt_q)
        self.t_cls_quad.push((c_2 << 48) | (w0_q << 32) | (w1_q << 16) | wt_q)
        self.t_cls64_quad.push((c64_2 << 48) | (w0_q << 32) | (w1_q << 16) | wt_q)
        self.t_skip_tr.push((w_2 << 32) | (w1_q << 16) | wt_q)

    if self.M_flow is None:
        if self.ring_len >= self.ring_init_trigger:
            self.rebuild_clusters_from_ring()
    else:
        ones = torch.ones_like(yy_f, dtype=torch.float32)
        kc, mc = self._kvars_cache, self._micro_cache
        top_i, am, top_mi = assign_fn(
            fl_f, mi_f, zm_f, self.C_macro,
            kc["inv_V"], kc["M_inv_V"], kc["const_term"], kc["Q_r1"], kc["M_Q_r1"],
            mc["inv_V"], mc["M_inv_V"], mc["const_term"], mc["Q_r1"], mc["M_Q_r1"],
        )
        self.flow_cnt.view(-1).index_add_(0, top_i * V + yy_f, ones)
        self.macro_cnt.view(-1).index_add_(0, am * V + yy_f, ones)
        self.micro_cnt.view(-1).index_add_(0, top_mi * V + yy_f, ones)

    if step % self.reproj_interval == 0:
        self.reproject_step()

    flush_interval = max(1, self.cfg.nonbp_max_ngrams // max(1, self.cfg.batch_size * self.cfg.block_size))
    if step % flush_interval == 0:
        for tbl in (
            self.t_bi, self.t_tri, self.t_quad, self.t_skip,
            self.t_cls_tri, self.t_cls_tri_sym, self.t_cls64_tri,
            self.t_cls_quad, self.t_cls64_quad, self.t_cls_bi2, self.t_skip_tr,
        ):
            tbl.flush(prune=False)
    self._dirty_eval_cache = True
    self._fast_eval_cache = None


@torch.no_grad()
def collect_all_derived(self: NonBPLM, batches):
    fc = self._get_eval_cache()
    uni_p, b_tok_bf, W_t_bf, E_val_t_bf = fc.uni_p, fc.b_tok_bf, fc.W_t_bf, fc.E_val_t_bf

    P_list, M_list = [], []
    for vx, vy in batches:
        B, T = vx.shape
        zm, fl, mi, e_seq = self.encode_coupled_flows(vx)
        tau, tau_sharp, tau_soft, tau_topic, doc_decay = _eval_flow_params(self.cfg.d_rand, fl.shape[-1], T)

        A_base, A_ctx, mask_lt = self._tok_attention_mats(e_seq, fl)
        next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
        match = ((next_tok.unsqueeze(1) == vy.unsqueeze(2)) & mask_lt.unsqueeze(0)).float()

        sim_fl = self._krein_pair_batch(fl).masked_fill(~mask_lt.unsqueeze(0), -1e4)
        A_soft = F.softmax(sim_fl / tau_soft, dim=-1); A_soft[:, 0, :] = 0.0
        A_sharp = F.softmax(sim_fl / tau_sharp, dim=-1); A_sharp[:, 0, :] = 0.0
        A_topic = F.softmax(sim_fl / tau_topic, dim=-1); A_topic[:, 0, :] = 0.0
        p_fl_soft = (A_soft * match).sum(dim=-1).reshape(-1)
        p_fl_sharp = (A_sharp * match).sum(dim=-1).reshape(-1)
        p_fl_topic = (A_topic * match).sum(dim=-1).reshape(-1)
        W_doc = core._get_causal_exp_mat(max(T, 512), doc_decay, strict=True, device=self.dev)[:T, :T]
        p_doc_uni = ((W_doc.unsqueeze(0) * match).sum(dim=-1) / W_doc.sum(dim=-1).clamp(min=1e-6).unsqueeze(0)).reshape(-1)

        p_tf_base = (A_base * match).sum(dim=-1).reshape(-1)
        p_tok_rec = (A_ctx * match).sum(dim=-1).reshape(-1)
        max_att_ctx = A_ctx.max(dim=-1).values.reshape(-1)

        p_d1, ag1_c, ag1_b, d1_norm = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, A_base, bigram=False)
        p_dbi, agbi_c, _, _ = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, None, bigram=True)

        zm_f, fl_f, mi_f, vy_f = zm.reshape(-1, zm.shape[-1]), fl.reshape(-1, fl.shape[-1]), mi.reshape(-1, mi.shape[-1]), vy.reshape(-1)
        N = vy_f.numel()
        pm_y = torch.empty((N,), device=self.dev)
        pf_y = torch.empty((N,), device=self.dev)
        ps_y = torch.empty((N,), device=self.dev)
        p_dist_y = torch.empty((N,), device=self.dev)
        for s in range(0, N, 1024):
            e = min(N, s + 1024)
            yy_c = vy_f[s:e].unsqueeze(1)
            vf, if_, _ = self._kvars_topk_with(self._kvars_cache, fl_f[s:e], k_top=4)
            pf = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1)
            vs, is_, _ = self._kvars_topk_with(self._micro_cache, mi_f[s:e], k_top=4)
            ps = (F.softmax(vs, dim=-1).bfloat16().unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1)
            vm, im = torch.topk(self._krein_score(zm_f[s:e], self.C_macro), k=4, dim=-1)
            pm = (F.softmax(vm / tau, dim=-1).bfloat16().unsqueeze(-1) * self.macro_probs[im]).sum(dim=1)
            pm_y[s:e] = pm.gather(1, yy_c).squeeze(1).float()
            pf_y[s:e] = pf.gather(1, yy_c).squeeze(1).float()
            ps_y[s:e] = ps.gather(1, yy_c).squeeze(1).float()
            q_c = F.normalize(zm_f[s:e], dim=-1).bfloat16()
            p_dist_y[s:e] = torch.exp(F.log_softmax(self.dist_scale * (q_c @ W_t_bf) + b_tok_bf, dim=-1, dtype=torch.float32).gather(1, yy_c).squeeze(1))

        pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
        has1, has2 = pos_t >= 1, pos_t >= 2
        w1 = vx.reshape(-1)
        w0 = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
        w_2 = torch.cat([vx[:, :2], vx[:, :-2]], dim=1).reshape(-1)
        all_true = torch.ones_like(has1)

        c0_256, c1_256 = self.word_cls[w0], self.word_cls[w1]
        p_wb = self.wcls_bi_probs[self.word_cls[w1], vy_f]
        p_sk, _ = self.t_skip.lookup_probs(w0, vy_f, has1)
        p_bi, c_bi = self.t_bi.lookup_probs(w1, vy_f, all_true)
        p_tr, c_tr = self.t_tri.lookup_probs((w0 << 16) | w1, vy_f, has1)
        p_qd, c_qd = self.t_quad.lookup_probs(self._hash4(w_2, w0, w1), vy_f, has2)
        p_uni = uni_p[vy_f]

        p_ct, _ = self.t_cls_tri.lookup_probs((c0_256 << 16) | w1, vy_f, has1)
        p_cts, _ = self.t_cls_tri_sym.lookup_probs((w0 << 16) | c1_256, vy_f, has1)
        p_c64t, _ = self.t_cls64_tri.lookup_probs((self.word_cls64[w0] << 16) | w1, vy_f, has1)
        p_cq, _ = self.t_cls_quad.lookup_probs((self.word_cls[w_2] << 32) | (w0 << 16) | w1, vy_f, has2)
        p_c64q, _ = self.t_cls64_quad.lookup_probs((self.word_cls64[w_2] << 32) | (w0 << 16) | w1, vy_f, has2)
        p_cb2, _ = self.t_cls_bi2.lookup_probs((c0_256 << 16) | c1_256, vy_f, has1)
        p_skt, _ = self.t_skip_tr.lookup_probs((w_2 << 16) | w1, vy_f, has2)

        p_bi_sm = (p_bi * c_bi + p_uni) / (c_bi + 1.0)
        p_tr_sm = (p_tr * c_tr + p_uni) / (c_tr + 1.0)
        p_qd_sm = (p_qd * c_qd + p_uni) / (c_qd + 1.0)
        p_tr_hb = (p_tr * c_tr + p_bi_sm) / (c_tr + 1.0)
        p_qd_hb = (p_qd * c_qd + p_tr_hb) / (c_qd + 1.0)

        expert_map = {
            "uni": p_uni, "macro": pm_y, "flow": pf_y, "micro": ps_y, "dist": p_dist_y,
            "wcls_bi": p_wb, "skip": p_sk, "bi": p_bi, "tri": p_tr, "quad": p_qd,
            "flow_soft_0.12": p_fl_soft, "flow_sharp_0.035": p_fl_sharp,
            "tok_flow_0.035": p_tf_base, "tok_rec": p_tok_rec,
            "dmh32": p_d1, "dmh64_bi": p_dbi,
            "cls_tri": p_ct, "cls_tri_sym": p_cts, "cls64_tri": p_c64t,
            "cls_quad": p_cq, "cls64_quad": p_c64q, "cls_bi2": p_cb2, "skip_tr": p_skt,
            "bi_sm": p_bi_sm, "tri_sm": p_tr_sm, "quad_sm": p_qd_sm,
            "flow_topic": p_fl_topic, "doc_uni": p_doc_uni, "tri_hb": p_tr_hb, "quad_hb": p_qd_hb,
        }
        meta_map = {
            "pos": pos_t.float(), "c_bi": c_bi, "c_tr": c_tr, "c_qd": c_qd,
            "agree_1_ctx": ag1_c, "agree_bi_ctx": agbi_c, "agree_1_base": ag1_b,
            "max_att_ctx": max_att_ctx, "dmh1_norm": d1_norm,
        }

        P_list.append(torch.stack([expert_map[k] for k in EXPERT_NAMES], dim=1))
        M_list.append(torch.stack([meta_map[k] for k in META_NAMES], dim=1))
    return torch.cat(P_list, dim=0), torch.cat(M_list, dim=0)


@torch.no_grad()
def _eval_last_head_outputs_derived(
    self: NonBPLM, zm1, fl1, mi1, w_2, w0, w1,
    fl_hist, rep_base_hist, rep_ctx_hist, tok_next_hist,
    e_curr, fl_curr, e_prev,
    p_d1, d1_norm, p_dbi, T_cur: int,
):
    fc = self._get_eval_cache()
    B = zm1.shape[0]
    V = fc.V
    T_fl = float(T_cur)
    d_fl = float(fl_curr.shape[-1])
    tau, tau_sharp, tau_soft, tau_topic, doc_decay = _eval_flow_params(self.cfg.d_rand, fl_curr.shape[-1], T_cur)
    uni_p, b_tok_bf, W_t_bf = fc.uni_p, fc.b_tok_bf, fc.W_t_bf

    rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
    alpha = max(0.51, 1.0 - rho)
    rep_base_curr = F.normalize(torch.cat([math.sqrt(alpha) * e_curr, math.sqrt(1.0 - alpha) * fl_curr], dim=-1), dim=-1)
    temp_b = 1.0 / math.sqrt(rep_base_curr.shape[-1])

    w_curr = math.sqrt(alpha / 2.0)
    w_prev = math.sqrt(alpha / 2.0)
    w_fl_ctx = math.sqrt(1.0 - alpha)
    rep_ctx_curr = F.normalize(torch.cat([w_curr * e_curr, w_prev * e_prev, w_fl_ctx * fl_curr], dim=-1), dim=-1)
    temp_c = 1.0 / math.sqrt(rep_ctx_curr.shape[-1])

    m_alibi = temp_c * math.sqrt(math.log(max(2.0, T_fl)))
    j_ramp = m_alibi * (torch.arange(T_cur - 1, device=self.dev, dtype=torch.float32) / max(1.0, float(T_cur - 1))).unsqueeze(0)

    P_all = torch.zeros((B, len(EXPERT_NAMES), V), device=self.dev, dtype=torch.float32)
    P_all[:, EXPERT_IDX["uni"], :] = uni_p.unsqueeze(0)

    vm, im = torch.topk(self._krein_score(zm1, self.C_macro), k=4, dim=-1)
    P_all[:, EXPERT_IDX["macro"], :] = (F.softmax(vm / tau, dim=-1).bfloat16().unsqueeze(-1) * self.macro_probs[im]).sum(dim=1).float()

    vf, if_, min_d2 = self._kvars_topk_with(self._kvars_cache, fl1, k_top=4)
    P_all[:, EXPERT_IDX["flow"], :] = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).float()

    vs, is_, _ = self._kvars_topk_with(self._micro_cache, mi1, k_top=4)
    P_all[:, EXPERT_IDX["micro"], :] = (F.softmax(vs, dim=-1).bfloat16().unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1).float()

    q_c = F.normalize(zm1, dim=-1).bfloat16()
    P_all[:, EXPERT_IDX["dist"], :] = F.softmax(self.dist_scale * (q_c @ W_t_bf) + b_tok_bf, dim=-1, dtype=torch.float32)
    P_all[:, EXPERT_IDX["wcls_bi"], :] = self.wcls_bi_probs[self.word_cls[w1]]

    meta_c = torch.zeros((B, len(META_NAMES)), device=self.dev, dtype=torch.float32)
    meta_c[:, META_IDX["pos"]] = float(T_cur - 1)

    h4 = self._hash4(w_2, w0, w1)
    c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]
    c0_64, c_2_64 = self.word_cls64[w0], self.word_cls64[w_2]

    keys_l = [
        w0, w1, (w0 << 16) | w1, h4,
        (c0_256 << 16) | w1, (w0 << 16) | c1_256, (c0_64 << 16) | w1,
        (c_2_256 << 32) | (w0 << 16) | w1, (c_2_64 << 32) | (w0 << 16) | w1,
        (c0_256 << 16) | c1_256, (w_2 << 16) | w1,
    ]
    dists, tots = lookup_dists_multi(fc.tbls, keys_l, V)
    for i, name in enumerate(fc.tbl_names):
        P_all[:, EXPERT_IDX[name], :] = dists[i]

    meta_c[:, META_IDX["c_bi"]] = tots[1]
    meta_c[:, META_IDX["c_tr"]] = tots[2]
    meta_c[:, META_IDX["c_qd"]] = tots[3]

    c_bi_v = meta_c[:, META_IDX["c_bi"]:META_IDX["c_bi"] + 1]
    c_tr_v = meta_c[:, META_IDX["c_tr"]:META_IDX["c_tr"] + 1]
    c_qd_v = meta_c[:, META_IDX["c_qd"]:META_IDX["c_qd"] + 1]

    P_all[:, EXPERT_IDX["bi_sm"], :] = (P_all[:, EXPERT_IDX["bi"], :] * c_bi_v + uni_p.unsqueeze(0)) / (c_bi_v + 1.0)
    P_all[:, EXPERT_IDX["tri_sm"], :] = (P_all[:, EXPERT_IDX["tri"], :] * c_tr_v + uni_p.unsqueeze(0)) / (c_tr_v + 1.0)
    P_all[:, EXPERT_IDX["quad_sm"], :] = (P_all[:, EXPERT_IDX["quad"], :] * c_qd_v + uni_p.unsqueeze(0)) / (c_qd_v + 1.0)
    P_all[:, EXPERT_IDX["tri_hb"], :] = (P_all[:, EXPERT_IDX["tri"], :] * c_tr_v + P_all[:, EXPERT_IDX["bi_sm"], :]) / (c_tr_v + 1.0)
    P_all[:, EXPERT_IDX["quad_hb"], :] = (P_all[:, EXPERT_IDX["quad"], :] * c_qd_v + P_all[:, EXPERT_IDX["tri_hb"], :]) / (c_qd_v + 1.0)

    sim_fl = _krein_fl_hist(fl_curr, fl_hist)
    P_all[:, EXPERT_IDX["flow_soft_0.12"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_soft, dim=-1))
    P_all[:, EXPERT_IDX["flow_sharp_0.035"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_sharp, dim=-1))
    P_all[:, EXPERT_IDX["flow_topic"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_topic, dim=-1))

    d_doc = torch.arange(T_cur - 1, 0, -1, device=self.dev, dtype=torch.float32)
    w_doc = (doc_decay ** d_doc)
    w_doc = (w_doc / w_doc.sum().clamp(min=1e-6)).unsqueeze(0).expand(B, -1)
    P_all[:, EXPERT_IDX["doc_uni"], :].scatter_add_(1, tok_next_hist, w_doc)

    sim_b = torch.bmm(rep_base_curr.unsqueeze(1), rep_base_hist.transpose(1, 2)).squeeze(1)
    A_base = F.softmax(sim_b / temp_b, dim=-1)
    P_all[:, EXPERT_IDX["tok_flow_0.035"], :].scatter_add_(1, tok_next_hist, A_base)

    sim_c = torch.bmm(rep_ctx_curr.unsqueeze(1), rep_ctx_hist.transpose(1, 2)).squeeze(1) + j_ramp
    A_ctx = F.softmax(sim_c / temp_c, dim=-1)
    P_all[:, EXPERT_IDX["tok_rec"], :].scatter_add_(1, tok_next_hist, A_ctx)
    meta_c[:, META_IDX["max_att_ctx"]] = A_ctx.max(dim=-1).values

    P_all[:, EXPERT_IDX["dmh32"], :] = p_d1
    P_all[:, EXPERT_IDX["dmh64_bi"], :] = p_dbi
    p_d1_hist = p_d1.gather(1, tok_next_hist)
    meta_c[:, META_IDX["agree_1_ctx"]] = (A_ctx * p_d1_hist).sum(dim=-1)
    meta_c[:, META_IDX["agree_bi_ctx"]] = (A_ctx * p_dbi.gather(1, tok_next_hist)).sum(dim=-1)
    meta_c[:, META_IDX["agree_1_base"]] = (A_base * p_d1_hist).sum(dim=-1)
    meta_c[:, META_IDX["dmh1_norm"]] = d1_norm
    return P_all, meta_c, min_d2


@torch.no_grad()
def _fast_eval_and_predict_derived(
    self: NonBPLM,
    fc, ff,
    zm1, fl1, mi1, w_2, w0, w1,
    p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
    g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
    e_curr, fl_curr, e_prev,
    p_d1, d1_norm, p_dbi, T_cur: int,
):
    dev = self.dev
    B = zm1.shape[0]
    V = fc.V
    T_fl = float(T_cur)
    d_fl = float(fl_curr.shape[-1])
    tau, tau_sharp, tau_soft, tau_topic, doc_decay = _eval_flow_params(self.cfg.d_rand, fl_curr.shape[-1], T_cur)

    rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
    alpha = max(0.51, 1.0 - rho)
    rep_base_curr = F.normalize(torch.cat([math.sqrt(alpha) * e_curr, math.sqrt(1.0 - alpha) * fl_curr], dim=-1), dim=-1)
    temp_b = 1.0 / math.sqrt(rep_base_curr.shape[-1])

    w_curr = math.sqrt(alpha / 2.0)
    w_prev = math.sqrt(alpha / 2.0)
    w_fl_ctx = math.sqrt(1.0 - alpha)
    rep_ctx_curr = F.normalize(torch.cat([w_curr * e_curr, w_prev * e_prev, w_fl_ctx * fl_curr], dim=-1), dim=-1)
    temp_c = 1.0 / math.sqrt(rep_ctx_curr.shape[-1])

    m_alibi = temp_c * math.sqrt(math.log(max(2.0, T_fl)))
    j_ramp = m_alibi * (torch.arange(T_cur - 1, device=dev, dtype=torch.float32) / max(1.0, float(T_cur - 1))).unsqueeze(0)

    sim_fl_p = _krein_fl_mat_T(fl_curr, p_fl_T)
    sim_b_p = rep_base_curr @ p_rep_base_T
    sim_c_p = rep_ctx_curr @ p_rep_ctx_T

    if g_fl_hist.shape[1] > 0:
        sim_fl_g = _krein_fl_hist(fl_curr, g_fl_hist)
        sim_fl = torch.cat([sim_fl_p, sim_fl_g], dim=-1)
        sim_b = torch.cat([sim_b_p, torch.bmm(rep_base_curr.unsqueeze(1), g_rep_base_hist.transpose(1, 2)).squeeze(1)], dim=-1)
        sim_c = torch.cat([sim_c_p, torch.bmm(rep_ctx_curr.unsqueeze(1), g_rep_ctx_hist.transpose(1, 2)).squeeze(1)], dim=-1) + j_ramp
        tok_next_hist = torch.cat([p_tok_next.expand(B, -1), g_tok_next_hist], dim=1)
    else:
        sim_fl = sim_fl_p
        sim_b = sim_b_p
        sim_c = sim_c_p + j_ramp
        tok_next_hist = p_tok_next.expand(B, -1)

    A_soft = F.softmax(sim_fl / tau_soft, dim=-1)
    A_sharp = F.softmax(sim_fl / tau_sharp, dim=-1)
    A_topic = F.softmax(sim_fl / tau_topic, dim=-1)
    A_base = F.softmax(sim_b / temp_b, dim=-1)
    A_ctx = F.softmax(sim_c / temp_c, dim=-1)

    d_doc = torch.arange(T_cur - 1, 0, -1, device=dev, dtype=torch.float32)
    w_doc = doc_decay ** d_doc
    w_doc = (w_doc / w_doc.sum().clamp(min=1e-6)).unsqueeze(0).expand(B, -1)

    p_d1_hist = p_d1.gather(1, tok_next_hist)
    ag1_ctx = (A_ctx * p_d1_hist).sum(dim=-1)
    agbi_ctx = (A_ctx * p_dbi.gather(1, tok_next_hist)).sum(dim=-1)
    ag1_base = (A_base * p_d1_hist).sum(dim=-1)

    h4 = self._hash4(w_2, w0, w1)
    c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]
    c0_64, c_2_64 = self.word_cls64[w0], self.word_cls64[w_2]
    keys_l = [
        w0, w1, (w0 << 16) | w1, h4,
        (c0_256 << 16) | w1, (w0 << 16) | c1_256, (c0_64 << 16) | w1,
        (c_2_256 << 32) | (w0 << 16) | w1, (c_2_64 << 32) | (w0 << 16) | w1,
        (c0_256 << 16) | c1_256, (w_2 << 16) | w1,
    ]

    M_tbl = len(fc.tbls)
    tots = torch.zeros((M_tbl, B), device=dev, dtype=torch.float32)
    lo_l, cnt_l = [], []
    z_b = torch.zeros((B,), device=dev, dtype=torch.int64)
    for i, (tbl, ctx_keys) in enumerate(zip(fc.tbls, keys_l)):
        ctx_keys = ctx_keys.contiguous()
        if tbl.ctx_k.numel() == 0:
            lo_l.append(z_b); cnt_l.append(z_b)
            continue
        pos_c = torch.searchsorted(tbl.ctx_k, ctx_keys).clamp(max=tbl.ctx_k.numel() - 1)
        hit_c = tbl.ctx_k[pos_c] == ctx_keys
        tots[i] = torch.where(hit_c, tbl.ctx_tot[pos_c], 0.0)
        lh = torch.searchsorted(tbl.full_k, torch.cat([ctx_keys << 16, (ctx_keys + 1) << 16]).contiguous())
        lo, hi = lh[:B], lh[B:]
        cnt = torch.where(hit_c, (hi - lo).clamp(min=0), 0)
        lo_l.append(lo); cnt_l.append(cnt)

    meta_c = torch.zeros((B, len(META_NAMES)), device=dev, dtype=torch.float32)
    meta_c[:, META_IDX["pos"]] = float(T_cur - 1)
    meta_c[:, META_IDX["c_bi"]] = tots[1]
    meta_c[:, META_IDX["c_tr"]] = tots[2]
    meta_c[:, META_IDX["c_qd"]] = tots[3]
    meta_c[:, META_IDX["agree_1_ctx"]] = ag1_ctx
    meta_c[:, META_IDX["agree_bi_ctx"]] = agbi_ctx
    meta_c[:, META_IDX["agree_1_base"]] = ag1_base
    meta_c[:, META_IDX["max_att_ctx"]] = A_ctx.max(dim=-1).values
    meta_c[:, META_IDX["dmh1_norm"]] = d1_norm

    W_30, ag = ff.regime_weights_30(meta_c)
    c_bi_v, c_tr_v, c_qd_v = tots[1], tots[2], tots[3]
    a_bi = c_bi_v / (c_bi_v + 1.0)
    a_tr = c_tr_v / (c_tr_v + 1.0)
    a_qd = c_qd_v / (c_qd_v + 1.0)
    om_bi, om_tr, om_qd = 1.0 - a_bi, 1.0 - a_tr, 1.0 - a_qd

    w_bi_sm = W_30[:, EXPERT_IDX["bi_sm"]]
    w_tr_sm = W_30[:, EXPERT_IDX["tri_sm"]]
    w_qd_sm = W_30[:, EXPERT_IDX["quad_sm"]]
    w_tr_hb = W_30[:, EXPERT_IDX["tri_hb"]]
    w_qd_hb = W_30[:, EXPERT_IDX["quad_hb"]]

    w_uni_eff = (
        W_30[:, EXPERT_IDX["uni"]]
        + om_bi * w_bi_sm + om_tr * w_tr_sm + om_qd * w_qd_sm
        + om_tr * om_bi * w_tr_hb + om_qd * om_tr * om_bi * w_qd_hb
    )
    w_bi_eff = W_30[:, EXPERT_IDX["bi"]] + a_bi * (w_bi_sm + om_tr * w_tr_hb + om_qd * om_tr * w_qd_hb)
    w_tr_eff = W_30[:, EXPERT_IDX["tri"]] + a_tr * (w_tr_sm + w_tr_hb + om_qd * w_qd_hb)
    w_qd_eff = W_30[:, EXPERT_IDX["quad"]] + a_qd * (w_qd_sm + w_qd_hb)

    q_c = F.normalize(zm1, dim=-1).bfloat16()
    p_dist = F.softmax(self.dist_scale * (q_c @ fc.W_t_bf) + fc.b_tok_bf, dim=-1, dtype=torch.float32)

    vm, im = torch.topk(self._krein_score(zm1, self.C_macro), k=4, dim=-1)
    p_macro = (F.softmax(vm / tau, dim=-1).bfloat16().unsqueeze(-1) * self.macro_probs[im]).sum(dim=1).float()

    vf, if_, min_d2 = self._kvars_topk_with(self._kvars_cache, fl1, k_top=4)
    p_flow = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).float()

    vs, is_, _ = self._kvars_topk_with(self._micro_cache, mi1, k_top=4)
    p_micro = (F.softmax(vs, dim=-1).bfloat16().unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1).float()

    p_wcls = self.wcls_bi_probs[self.word_cls[w1]]

    p_mix = (
        w_uni_eff.unsqueeze(1) * fc.uni_p.unsqueeze(0)
        + W_30[:, EXPERT_IDX["macro"]].unsqueeze(1) * p_macro
        + W_30[:, EXPERT_IDX["flow"]].unsqueeze(1) * p_flow
        + W_30[:, EXPERT_IDX["micro"]].unsqueeze(1) * p_micro
        + W_30[:, EXPERT_IDX["dist"]].unsqueeze(1) * p_dist
        + W_30[:, EXPERT_IDX["wcls_bi"]].unsqueeze(1) * p_wcls
        + W_30[:, EXPERT_IDX["dmh32"]].unsqueeze(1) * p_d1
        + W_30[:, EXPERT_IDX["dmh64_bi"]].unsqueeze(1) * p_dbi
    )

    w_att_comb = (
        W_30[:, EXPERT_IDX["flow_soft_0.12"]].unsqueeze(1) * A_soft
        + W_30[:, EXPERT_IDX["flow_sharp_0.035"]].unsqueeze(1) * A_sharp
        + W_30[:, EXPERT_IDX["flow_topic"]].unsqueeze(1) * A_topic
        + W_30[:, EXPERT_IDX["doc_uni"]].unsqueeze(1) * w_doc
        + W_30[:, EXPERT_IDX["tok_flow_0.035"]].unsqueeze(1) * A_base
        + W_30[:, EXPERT_IDX["tok_rec"]].unsqueeze(1) * A_ctx
    )
    p_mix.scatter_add_(1, tok_next_hist, w_att_comb)

    w_tbl = torch.stack([
        W_30[:, EXPERT_IDX["skip"]],
        w_bi_eff,
        w_tr_eff,
        w_qd_eff,
        W_30[:, EXPERT_IDX["cls_tri"]],
        W_30[:, EXPERT_IDX["cls_tri_sym"]],
        W_30[:, EXPERT_IDX["cls64_tri"]],
        W_30[:, EXPERT_IDX["cls_quad"]],
        W_30[:, EXPERT_IDX["cls64_quad"]],
        W_30[:, EXPERT_IDX["cls_bi2"]],
        W_30[:, EXPERT_IDX["skip_tr"]],
    ], dim=0)

    stacked = torch.stack([torch.stack(cnt_l, dim=0), torch.stack(lo_l, dim=0)], dim=0).tolist()
    cnt_cpu, lo_cpu = stacked[0], stacked[1]
    ar_B = torch.arange(B, device=dev) if B > 1 else None
    scale_tbl = w_tbl / tots.clamp(min=1.0)
    for i, tbl in enumerate(fc.tbls):
        tot_n = sum(cnt_cpu[i])
        if tot_n == 0:
            continue
        if B == 1:
            lo0 = lo_cpu[i][0]
            hi0 = lo0 + cnt_cpu[i][0]
            toks = tbl.full_k[lo0:hi0] & 0xFFFF
            p_mix[0].index_add_(0, toks, tbl.full_c[lo0:hi0] * scale_tbl[i, 0])
        else:
            cnt_i, lo_i = cnt_l[i], lo_l[i]
            b_idx = torch.repeat_interleave(ar_B, cnt_i, output_size=tot_n)
            starts = torch.cumsum(cnt_i, dim=0) - cnt_i
            idx_in_tbl = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(
                starts - lo_i, cnt_i, output_size=tot_n
            )
            toks = tbl.full_k[idx_in_tbl] & 0xFFFF
            p_mix.index_put_((b_idx, toks), tbl.full_c[idx_in_tbl] * scale_tbl[i, b_idx], accumulate=True)

    hit = (ag > 0.50) & (c_qd_v < ff.q_cut)
    if hit.any():
        ag1 = ag1_ctx[hit].unsqueeze(1)
        ag_bi = agbi_ctx[hit].unsqueeze(1)
        ag_base_h = ag1_base[hit].unsqueeze(1)

        n_hit = int(hit.sum().item())
        tok_h = tok_next_hist[hit]
        p_tok_base = torch.zeros((n_hit, V), device=dev, dtype=torch.float32)
        p_tok_base.scatter_add_(1, tok_h, A_base[hit])
        p_tok_rec = torch.zeros((n_hit, V), device=dev, dtype=torch.float32)
        p_tok_rec.scatter_add_(1, tok_h, A_ctx[hit])
        p_d32_h = p_d1[hit]
        p_d64_h = p_dbi[hit]

        pi_base = (p_tok_base ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pi_rec = (p_tok_rec ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pi_d32 = (p_d32_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pi_d64 = (p_d64_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)

        w_base = pi_base * ((ag_base_h >= 0.50).float() if ff.has_base else 0.0)
        w_rec = pi_rec * ((torch.max(ag1, ag_bi) >= 0.50).float() if ff.has_rec else 0.0)
        w_d32 = pi_d32 * ((torch.max(ag1, ag_base_h) >= 0.50).float() if ff.has_d32 else 0.0)
        w_d64 = pi_d64 * ((ag_bi >= 0.50).float() if ff.has_d64 else 0.0)

        w_tot = w_base + w_rec + w_d32 + w_d64
        valid_overlay = w_tot.squeeze(1) > 1e-5
        if valid_overlay.any():
            w_norm = w_tot[valid_overlay]
            m_mem = (
                (w_base[valid_overlay] / w_norm) * p_tok_base[valid_overlay]
                + (w_rec[valid_overlay] / w_norm) * p_tok_rec[valid_overlay]
                + (w_d32[valid_overlay] / w_norm) * p_d32_h[valid_overlay]
                + (w_d64[valid_overlay] / w_norm) * p_d64_h[valid_overlay]
            )
            tau_v = 1.0 / float(V)
            hit_sub = hit.clone()
            hit_sub[hit] = valid_overlay
            delta_mem = (2.0 * ag[hit_sub] - 1.0).clamp(min=tau_v)
            m_mix = p_mix[hit_sub].max(dim=-1).values
            g_floor = ((m_mix + tau_v) / (m_mix + delta_mem)).clamp(max=1.0).unsqueeze(1)
            p_mix[hit_sub] = (1.0 - g_floor) * p_mix[hit_sub] + g_floor * m_mem

    return p_mix, meta_c, min_d2, rep_base_curr, rep_ctx_curr


def _step_flow_derived(self: NonBPLM, fc, s_prev, zf_prev, vf_prev, hub_acc, e_last, tok_new: torch.Tensor):
    B = tok_new.shape[0]
    dr = fc.dr
    d_fast = fc.d_fast
    e_new = self.E_base[tok_new]
    u_in, v_in = e_new[:, 0::2], e_new[:, 1::2]
    u_p, v_p = s_prev[:, 0::2], s_prev[:, 1::2]
    uc = u_in + fc.spiral_a * u_p - fc.spiral_b * v_p
    vc = v_in + fc.spiral_b * u_p + fc.spiral_a * v_p
    s_new = torch.stack([uc, vc], dim=-1).reshape(B, dr)

    delta = 1.0 / float(dr)
    w_bind_fast = 2.0 / math.sqrt(float(d_fast))
    w_bind_macro = 2.0 / math.sqrt(float(dr))
    t_norm = 1.0 + 0.5 + (1.0 / 6.0)
    w_z, w_v, w_a = 1.0 / t_norm, 0.5 / t_norm, (1.0 / 6.0) / t_norm

    pair_bind = smooth_softsign_derived(e_new * e_last, delta=delta)
    zf_new = F.normalize(s_new[:, :d_fast] + w_bind_fast * pair_bind[:, :d_fast], dim=-1)
    vf_new = zf_new - zf_prev
    af_new = vf_new - vf_prev
    tau_flow = F.normalize(torch.cat([w_z * zf_new, w_v * vf_new, w_a * af_new], dim=-1), dim=-1)
    zm_new = F.normalize(s_new + w_bind_macro * pair_bind, dim=-1)
    mi_new = zf_new

    K_hub = self.C_portal.shape[0]
    d_fl = tau_flow.shape[-1]
    tau_portal, hub_decay, hub_couple = _portal_params(K_hub, d_fl)
    hub_dec = hub_decay * hub_acc
    w_hub = F.softmax(self._krein_score(tau_flow, self.C_portal) / tau_portal, dim=-1)
    fl_new = F.normalize(tau_flow + hub_couple * (w_hub.unsqueeze(-1) * hub_dec).sum(dim=1), dim=-1)
    hub_acc_new = hub_dec + w_hub.unsqueeze(-1) * tau_flow.unsqueeze(1)
    return e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new


@torch.no_grad()
def step_state_derived(self: NonBPLM, st: DecodeState, tok_new: torch.Tensor) -> DecodeState:
    fc = self._get_eval_cache()
    B = tok_new.shape[0]
    b_ar = torch.arange(B, device=self.dev)

    decay1 = (1.0 - 1.0 / float(st.t_cur)) if (self.cfg.dmh_decay is None) else self.cfg.dmh_decay
    decay_bi = (1.0 - 0.5 / float(st.t_cur)) if (self.cfg.dmh_bi_decay is None) else self.cfg.dmh_bi_decay

    V_next = fc.E_val_dmh[tok_new]
    S_1 = st.S_1.clone()
    S_h1 = S_1[b_ar, st.hid_last_1]
    pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
    S_1[b_ar, st.hid_last_1] = decay1 * S_h1 + st.beta_last_1.view(B, 1, 1) * torch.bmm(
        (V_next - pred1).unsqueeze(-1), st.k_last_1.unsqueeze(1)
    )
    S_bi = st.S_bi.clone()
    S_hbi = S_bi[b_ar, st.hid_last_bi]
    pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
    S_bi[b_ar, st.hid_last_bi] = decay_bi * S_hbi + st.beta_last_bi.view(B, 1, 1) * torch.bmm(
        (V_next - pred_bi).unsqueeze(-1), st.k_last_bi.unsqueeze(1)
    )

    e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new = _step_flow_derived(
        self, fc, st.s_prev, st.zf_prev, st.vf_prev, st.hub_acc, st.e_last, tok_new
    )

    fl_hist = torch.cat([st.fl_hist, st.fl_curr.unsqueeze(1)], dim=1)
    rep_base_hist = torch.cat([st.rep_base_hist, st.rep_base_curr.unsqueeze(1)], dim=1)
    rep_ctx_hist = torch.cat([st.rep_ctx_hist, st.rep_ctx_curr.unsqueeze(1)], dim=1)
    tok_next_hist = torch.cat([st.tok_next_hist, tok_new.unsqueeze(1)], dim=1)

    b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)

    H1 = self.cfg.dmh_heads
    k_new_1 = self.E_rand[tok_new]
    h_new_1 = ((tok_new * 2654435761) >> 16) & (H1 - 1)
    rt1 = torch.bmm(S_1[b_ar, h_new_1], k_new_1.unsqueeze(-1)).squeeze(-1)
    p_d1 = F.softmax(self.dmh_scale * (rt1.bfloat16() @ fc.E_val_t_bf) + 0.5 * fc.b_tok_bf, dim=-1, dtype=torch.float32)

    Hbi = self.cfg.dmh_bi_heads
    k_new_bi = F.normalize(self.E_rand[tok_new] * self.E_rand_prev[st.w1], dim=-1)
    h_new_bi = (((tok_new * 2654435761) ^ (st.w1 * 2246822519)) >> 16) & (Hbi - 1)
    rtbi = torch.bmm(S_bi[b_ar, h_new_bi], k_new_bi.unsqueeze(-1)).squeeze(-1)
    p_dbi = F.softmax(self.dmh_scale * (rtbi.bfloat16() @ fc.E_val_t_bf) + 0.5 * fc.b_tok_bf, dim=-1, dtype=torch.float32)

    t_new = st.t_cur + 1
    w_2_new, w0_new, w1_new = st.w0, st.w1, tok_new
    P_all, meta_c, min_d2 = self._eval_last_head_outputs(
        zm_new, fl_new, mi_new, w_2_new, w0_new, w1_new,
        fl_hist, rep_base_hist, rep_ctx_hist, tok_next_hist,
        e_new, fl_new, st.e_last,
        p_d1, rt1.norm(dim=-1), p_dbi, t_new,
    )

    T_fl = float(t_new)
    d_fl = float(fl_new.shape[-1])
    rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
    alpha = max(0.51, 1.0 - rho)
    rep_base_curr = F.normalize(torch.cat([math.sqrt(alpha) * e_new, math.sqrt(1.0 - alpha) * fl_new], dim=-1), dim=-1)

    w_curr = math.sqrt(alpha / 2.0)
    w_prev = math.sqrt(alpha / 2.0)
    w_fl_ctx = math.sqrt(1.0 - alpha)
    rep_ctx_curr = F.normalize(torch.cat([w_curr * e_new, w_prev * st.e_last, w_fl_ctx * fl_new], dim=-1), dim=-1)

    return DecodeState(
        t_cur=t_new,
        s_prev=s_new, zf_prev=zf_new, vf_prev=vf_new, hub_acc=hub_acc_new, e_last=e_new,
        w_2=w_2_new, w0=w0_new, w1=w1_new,
        fl_hist=fl_hist, rep_base_hist=rep_base_hist, rep_ctx_hist=rep_ctx_hist, tok_next_hist=tok_next_hist,
        fl_curr=fl_new, rep_base_curr=rep_base_curr, rep_ctx_curr=rep_ctx_curr,
        S_1=S_1, k_last_1=k_new_1, hid_last_1=h_new_1, beta_last_1=b_new,
        S_bi=S_bi, k_last_bi=k_new_bi, hid_last_bi=h_new_bi, beta_last_bi=b_new,
        P_all=P_all, meta_c=meta_c, min_d2=min_d2,
    )


@torch.no_grad()
def fast_step_state_derived(self: NonBPLM, fc, ff, st: FastDecodeState, tok_new: torch.Tensor) -> FastDecodeState:
    B = tok_new.shape[0]
    b_ar = torch.arange(B, device=self.dev)

    decay1 = (1.0 - 1.0 / float(st.t_cur)) if (self.cfg.dmh_decay is None) else self.cfg.dmh_decay
    decay_bi = (1.0 - 0.5 / float(st.t_cur)) if (self.cfg.dmh_bi_decay is None) else self.cfg.dmh_bi_decay

    V_next = fc.E_val_dmh[tok_new]
    in_lookahead = st.mod_h1 is not None

    if not in_lookahead:
        S_1_base = st.S_1_base
        S_h1 = S_1_base[b_ar, st.hid_last_1]
        pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
        S_1_base[b_ar, st.hid_last_1] = decay1 * S_h1 + st.beta_last_1.view(B, 1, 1) * torch.bmm(
            (V_next - pred1).unsqueeze(-1), st.k_last_1.unsqueeze(1)
        )

        S_bi_base = st.S_bi_base
        S_hbi = S_bi_base[b_ar, st.hid_last_bi]
        pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
        S_bi_base[b_ar, st.hid_last_bi] = decay_bi * S_hbi + st.beta_last_bi.view(B, 1, 1) * torch.bmm(
            (V_next - pred_bi).unsqueeze(-1), st.k_last_bi.unsqueeze(1)
        )
        mod_h1 = mod_S1 = mod_hbi = mod_Sbi = None
        mod_step = 0
    else:
        S_1_base = st.S_1_base
        S_bi_base = st.S_bi_base
        mod_h1 = st.mod_h1.clone()
        mod_S1 = st.mod_S1.clone()
        mod_hbi = st.mod_hbi.clone()
        mod_Sbi = st.mod_Sbi.clone()
        mod_step = st.mod_step

        S_h1 = self._read_overlay_head(S_1_base, mod_h1, mod_S1, st.hid_last_1, b_ar)
        pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
        S_1_upd = decay1 * S_h1 + st.beta_last_1.view(B, 1, 1) * torch.bmm(
            (V_next - pred1).unsqueeze(-1), st.k_last_1.unsqueeze(1)
        )
        self._write_overlay_head(mod_h1, mod_S1, mod_step, st.hid_last_1, S_1_upd, b_ar)

        S_hbi = self._read_overlay_head(S_bi_base, mod_hbi, mod_Sbi, st.hid_last_bi, b_ar)
        pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
        S_bi_upd = decay_bi * S_hbi + st.beta_last_bi.view(B, 1, 1) * torch.bmm(
            (V_next - pred_bi).unsqueeze(-1), st.k_last_bi.unsqueeze(1)
        )
        self._write_overlay_head(mod_hbi, mod_Sbi, mod_step, st.hid_last_bi, S_bi_upd, b_ar)
        mod_step += 1

    e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new = _step_flow_derived(
        self, fc, st.s_prev, st.zf_prev, st.vf_prev, st.hub_acc, st.e_last, tok_new
    )

    g_fl_hist = torch.cat([st.g_fl_hist, st.fl_curr.unsqueeze(1)], dim=1)
    g_rep_base_hist = torch.cat([st.g_rep_base_hist, st.rep_base_curr.unsqueeze(1)], dim=1)
    g_rep_ctx_hist = torch.cat([st.g_rep_ctx_hist, st.rep_ctx_curr.unsqueeze(1)], dim=1)
    g_tok_next_hist = torch.cat([st.g_tok_next_hist, tok_new.unsqueeze(1)], dim=1)

    b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)

    H1 = self.cfg.dmh_heads
    k_new_1 = self.E_rand[tok_new]
    h_new_1 = ((tok_new * 2654435761) >> 16) & (H1 - 1)
    S_read_1 = self._read_overlay_head(S_1_base, mod_h1, mod_S1, h_new_1, b_ar)
    rt1 = torch.bmm(S_read_1, k_new_1.unsqueeze(-1)).squeeze(-1)
    p_d1 = F.softmax(self.dmh_scale * (rt1.bfloat16() @ fc.E_val_t_bf) + 0.5 * fc.b_tok_bf, dim=-1, dtype=torch.float32)

    Hbi = self.cfg.dmh_bi_heads
    k_new_bi = F.normalize(self.E_rand[tok_new] * self.E_rand_prev[st.w1], dim=-1)
    h_new_bi = (((tok_new * 2654435761) ^ (st.w1 * 2246822519)) >> 16) & (Hbi - 1)
    S_read_bi = self._read_overlay_head(S_bi_base, mod_hbi, mod_Sbi, h_new_bi, b_ar)
    rtbi = torch.bmm(S_read_bi, k_new_bi.unsqueeze(-1)).squeeze(-1)
    p_dbi = F.softmax(self.dmh_scale * (rtbi.bfloat16() @ fc.E_val_t_bf) + 0.5 * fc.b_tok_bf, dim=-1, dtype=torch.float32)

    t_new = st.t_cur + 1
    w_2_new, w0_new, w1_new = st.w0, st.w1, tok_new
    p_mix, meta_c, min_d2, rep_base_curr, rep_ctx_curr = self._fast_eval_and_predict(
        fc, ff, zm_new, fl_new, mi_new, w_2_new, w0_new, w1_new,
        st.p_fl_T, st.p_rep_base_T, st.p_rep_ctx_T, st.p_tok_next,
        g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
        e_new, fl_new, st.e_last,
        p_d1, rt1.norm(dim=-1), p_dbi, t_new,
    )

    return FastDecodeState(
        t_cur=t_new,
        s_prev=s_new, zf_prev=zf_new, vf_prev=vf_new, hub_acc=hub_acc_new, e_last=e_new,
        w_2=w_2_new, w0=w0_new, w1=w1_new,
        p_fl_T=st.p_fl_T, p_rep_base_T=st.p_rep_base_T, p_rep_ctx_T=st.p_rep_ctx_T,
        p_tok_next=st.p_tok_next, p_len=st.p_len,
        g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist,
        g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
        fl_curr=fl_new, rep_base_curr=rep_base_curr, rep_ctx_curr=rep_ctx_curr,
        S_1_base=S_1_base, S_bi_base=S_bi_base,
        mod_h1=mod_h1, mod_S1=mod_S1, mod_hbi=mod_hbi, mod_Sbi=mod_Sbi, mod_step=mod_step,
        k_last_1=k_new_1, hid_last_1=h_new_1, beta_last_1=b_new,
        k_last_bi=k_new_bi, hid_last_bi=h_new_bi, beta_last_bi=b_new,
        p_mix=p_mix, meta_c=meta_c, min_d2=min_d2,
    )


def apply_adjusted_patches(block_size: int = 512):
    core._SPIRAL_FREQ_CACHE.clear()
    core._SPIRAL_CACHE.clear()
    core._SPIRAL_F32_CACHE.clear()
    core._SPIRAL_BF16_CACHE.clear()
    core._CAUSAL_EXP_CACHE.clear()
    core._CAUSAL_EXP_BF16_CACHE.clear()
    core._COMPILED_TRAIN_CACHE.clear()

    core.smooth_softsign = smooth_softsign_derived
    core._get_spiral_freqs = lambda n_pairs, device: get_spiral_freqs_derived(n_pairs, device, block_size=block_size)
    core.build_local_flow = build_local_flow_derived
    core._train_encode_pure_fp32 = _train_encode_pure_fp32_derived
    core._train_encode_pure_bf16 = _train_encode_pure_bf16_derived

    NonBPLM._krein_score = staticmethod(_krein_score_derived)
    NonBPLM._krein_pair_batch = staticmethod(_krein_pair_batch_derived)
    NonBPLM.__init__ = init_adjusted
    NonBPLM.encode_coupled_flows = encode_coupled_flows_derived
    NonBPLM.observe_batch = observe_batch_derived
    NonBPLM.collect_all = collect_all_derived
    NonBPLM._eval_last_head_outputs = _eval_last_head_outputs_derived
    NonBPLM._fast_eval_and_predict = _fast_eval_and_predict_derived
    NonBPLM.step_state = step_state_derived
    NonBPLM._fast_step_state = fast_step_state_derived


# ---------------------------------------------------------------------------
# Unit & Mathematical Parity Tests
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_unit_tests(cfg: NonBPConfig, sppmi_uv):
    print("\n[UNIT TESTS] Verifying Adjusted Cat 1 + Cat 2 + Cat 5 + Krein parity...")
    _SWEEP_OVERRIDE.clear()
    dev = torch.device(cfg.device)
    dr = cfg.d_rand
    n_pairs = dr // 2
    d_fl = 3 * n_pairs
    tau_p, gam_h, lam_c = _portal_params(cfg.k_hub, d_fl)
    tau_r, tau_sh, tau_so, tau_tp, doc_dec = _eval_flow_params(dr, d_fl, cfg.block_size)

    eta_d = 1.0 / math.sqrt(float(dr))
    eta_val = 0.25
    assert abs(tau_r - math.sqrt(3.0 / (4.0 * float(dr)))) < 1e-9
    assert abs(tau_so - 2.0 / math.sqrt(float(d_fl))) < 1e-9
    print(f"  [Adj Cat1] E_base=(sem={math.sqrt(1-eta_d):.4f}, rand={math.sqrt(eta_d):.4f}) | "
          f"E_val=(sem={math.sqrt(eta_val):.4f}, extra={math.sqrt(1-eta_val):.4f})")
    print(f"  [Cat2]     portal=(tau={tau_p:.4f}, decay={gam_h:.4f}, couple={lam_c:.4f})")
    print(f"  [Adj Cat5] krein_tau_route={tau_r:.4f} | flow=(sharp={tau_sh:.4f}, soft={tau_so:.4f}, topic={tau_tp:.4f}) | doc_decay={doc_dec:.4f}")

    gb = utils.get_get_batch(cfg.block_size, 16, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed)
    m = NonBPLM(cfg, sppmi_uv)

    assert (m.E_base.norm(dim=-1) - 1.0).abs().max().item() < 1e-5
    assert (m.E_val_dmh.norm(dim=-1) - 1.0).abs().max().item() < 1e-5

    for it in range(3):
        bx, by = gb("train", cfg.block_size)
        m.observe_batch(bx, by, step=it + 1)
    m.rebuild_clusters_from_ring()
    m._refresh_eval_cache()

    vx_512 = bx[:2, :512].clone()
    zm_b, fl_b, mi_b, _ = m.encode_coupled_flows(vx_512)
    C_f32, S_f32 = core._get_spiral_f32(512, n_pairs, dev)
    M_f32 = core._get_causal_exp_mat(512, gam_h, strict=True, device=dev)
    zm_p, fl_p, mi_p = core._train_encode_pure_fp32(m.E_base, m.C_portal, vx_512, C_f32, S_f32, M_f32)
    err_fp32 = max((zm_b - zm_p).abs().max().item(), (fl_b - fl_p).abs().max().item(), (mi_b - mi_p).abs().max().item())
    print(f"  [Parity] encode_coupled_flows vs train_pure_fp32 = {err_fp32:.2e}")
    assert err_fp32 < 1e-4

    vx_1024 = torch.cat([vx_512, vx_512], dim=1)
    zm_1024, fl_1024, mi_1024, _ = m.encode_coupled_flows(vx_1024)
    err_fft = max(
        (zm_b - zm_1024[:, :512]).abs().max().item(),
        (fl_b - fl_1024[:, :512]).abs().max().item(),
        (mi_b - mi_1024[:, :512]).abs().max().item(),
    )
    print(f"  [Parity] T=512 matmul vs T=1024 FFT prefix     = {err_fft:.2e}")
    assert err_fft < 1e-3

    vx_1 = vx_512[:1, :64]
    vy_1 = by[:1, :64]
    P_col, M_col = m.collect_all([(vx_1, vy_1)])
    P_ref, M_ref = m.full_dist_at_last(vx_1)
    P_ref_y = P_ref[0, :, vy_1[0, -1]]
    err_col_P = (P_col[-1] - P_ref_y).abs().max().item()
    err_col_M = (M_col[-1] - M_ref[0]).abs().max().item()
    print(f"  [Parity] collect_all vs full_dist_at_last        = P:{err_col_P:.2e}, M:{err_col_M:.2e}")
    assert err_col_P < 1e-3 and err_col_M < 1e-3

    st_slow = m.prefill_state(vx_1[:, :-1])
    st_slow = m.step_state(st_slow, vx_1[:, -1])
    err_step_P = (P_ref - st_slow.P_all).abs().max().item()
    err_step_M = (M_ref - st_slow.meta_c).abs().max().item()
    print(f"  [Parity] full_dist_at_last vs step_state         = P:{err_step_P:.2e}, M:{err_step_M:.2e}")
    assert err_step_P < 1e-3 and err_step_M < 1e-3

    cols = list(range(16))
    fake_fit = {
        "cols": cols,
        "regimes_fn": type("R", (), {"q_cut": 1.0, "t_cut": 1.0, "b_cut": 1.0, "ag_med_hi": 0.75})(),
        "w": {nm: torch.full((len(cols),), 1.0 / len(cols), device=dev) for nm in (
            "ag_hi_qd", "ag_hi_tr", "ag_hi_top", "ag_hi_mid", "qd_hi", "qd_lo", "tr_hi", "tr_lo", "bi_hi", "bi_lo"
        )},
        "agree_meta_cols": [4, 5, 6],
        "q_cut": 1.0,
        "t_cut": 1.0,
    }
    p_ref_mix = predict_from_fit(P_ref, M_ref, fake_fit)
    fc = m._get_eval_cache()
    ff = _get_fast_fit_table(fake_fit, dev)
    st_fast, _ = m._fast_prefill_state(fc, ff, vx_1[:, :-1])
    st_fast = m._fast_step_state(fc, ff, st_fast, vx_1[:, -1])
    err_fast_mix = (p_ref_mix - st_fast.p_mix).abs().max().item()
    print(f"  [Parity] predict_from_fit vs _fast_step_state    = {err_fast_mix:.2e}")
    assert err_fast_mix < 1e-3
    print("[UNIT TESTS] ALL PASSED.\n")


# ---------------------------------------------------------------------------
# Fast Eval-Only Diagnostic Sweep (Zero Retraining)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_eval_sweep(cfg: NonBPConfig, sppmi_uv, calib512, val512, rows512):
    ckpt_all = f"out/nonbp_test_all_derived_B{cfg.batch_size}_2500.pt"
    ckpt_cat2 = f"out/nonbp_test_cat2_B{cfg.batch_size}_2500.pt"
    d_fl = 3 * (cfg.d_rand // 2)
    tau_kr = math.sqrt(3.0 / (4.0 * float(cfg.d_rand)))   # 0.0765
    tau_sp = 1.0 / math.sqrt(float(cfg.d_rand))           # 0.0884
    ts_2s = 2.0 / math.sqrt(float(d_fl))                  # 0.1443
    ts_hub = math.sqrt(math.log(cfg.k_hub) / float(d_fl)) # 0.1202
    ts_s2 = math.sqrt(2.0 / float(d_fl))                  # 0.1021

    base = list(range(10))
    hier = list(range(16, 30))
    specs = {
        "1_bb":    dict(cols=base),
        "2_+flow": dict(cols=base + [10]),
        "3_+dual": dict(cols=base + [10, 12]),
        "6_full":  dict(cols=base + [10, 11, 12, 13, 14, 15], agree_meta_cols=[4, 5, 6]),
        "7_hier":  dict(cols=base + [10, 11, 12, 13, 14, 15] + hier, agree_meta_cols=[4, 5, 6]),
    }

    sweep_configs = []
    if os.path.exists(ckpt_all):
        sweep_configs += [
            ("all | hpless2 (tr=0.0884, ts=0.1021, eta=0.177)",   ckpt_all, True,  0.1768,
             dict(tau_route=tau_sp, tau_fl_soft=ts_s2, krein_mode="default")),
            ("all | +krein tr=0.0765 (sqrt(3/4D))",               ckpt_all, True,  0.1768,
             dict(tau_route=tau_kr, tau_fl_soft=ts_s2, krein_mode="default")),
            ("all | +eta_val=0.25 (0.50*V_sem), tr=0.0765",       ckpt_all, True,  0.2500,
             dict(tau_route=tau_kr, tau_fl_soft=ts_s2, krein_mode="default")),
            ("all | +adj (tr=0.0765, ts=0.1443, eta=0.25)",       ckpt_all, True,  0.2500,
             dict(tau_route=tau_kr, tau_fl_soft=ts_2s, krein_mode="default")),
            ("all | +hub (tr=0.0765, ts=0.1202, eta=0.25)",       ckpt_all, True,  0.2500,
             dict(tau_route=tau_kr, tau_fl_soft=ts_hub, krein_mode="default")),
            ("all | krein=kinematic_fl (2/3 fl, 3/4 macro)",      ckpt_all, True,  0.2500,
             dict(tau_route=tau_kr, tau_fl_soft=ts_2s, krein_mode="kinematic_fl")),
            ("all | krein=cosine_fl (cos fl, 3/4 macro)",         ckpt_all, True,  0.2500,
             dict(tau_route=tau_kr, tau_fl_soft=ts_2s, krein_mode="cosine_fl")),
            ("all | krein=full_cosine (cos all, tr=0.0884)",      ckpt_all, True,  0.2500,
             dict(tau_route=tau_sp, tau_fl_soft=ts_2s, krein_mode="cosine")),
        ]
    if os.path.exists(ckpt_cat2):
        sweep_configs.append(
            ("cat2| +adj (tr=0.0765, ts=0.1443, eta=0.25)",       ckpt_cat2, False, 0.2500,
             dict(tau_route=tau_kr, tau_fl_soft=ts_2s, krein_mode="default"))
        )

    if not sweep_configs:
        print(f"[SWEEP] No saved checkpoints found at {ckpt_all} or {ckpt_cat2}. Run without --sweep first.")
        return

    print("\n[EVAL SWEEP] Zero-retrain Krein + tau_route + tau_soft + eta_val diagnostic")
    print(f"{'Config':<50} | {'1_bb':>6} | {'2_+fl':>6} | {'3_+du':>6} | {'6_ful':>6} | {'7_hie':>6} | {'2+fl NIAH':>9} | {'7 NIAH':>6}")
    print("-" * 116)

    loaded_models: dict[str, NonBPLM] = {}
    for label, ckpt_p, use_der_ebase, eta_val, ov in sweep_configs:
        m_key = f"{ckpt_p}:{use_der_ebase}"
        if m_key not in loaded_models:
            m = NonBPLM(cfg, sppmi_uv)
            m.load_checkpoint(ckpt_p)
            if use_der_ebase:
                eta_d = 1.0 / math.sqrt(float(cfg.d_rand))
                m.E_base = F.normalize(math.sqrt(1.0 - eta_d) * m.U_sem + math.sqrt(eta_d) * m.E_rand, dim=-1)
            else:
                m.E_base = F.normalize(0.75 * m.U_sem + 0.25 * m.E_rand, dim=-1)
            loaded_models[m_key] = m
        m = loaded_models[m_key]
        m.E_val_dmh = F.normalize(math.sqrt(eta_val) * m.V_sem + math.sqrt(1.0 - eta_val) * m.E_val_extra, dim=-1)
        m._dirty_eval_cache = True
        m._fast_eval_cache = None

        _SWEEP_OVERRIDE.clear()
        _SWEEP_OVERRIDE.update(ov)

        Pc, Mc = m.collect_all(calib512)
        Pv, Mv = m.collect_all(val512)
        fits = {k: fit_regime_em(Pc, Mc, Pv, Mv, **kw) for k, kw in specs.items()}

        utils.seed_all(cfg.seed + 702)
        n_2t = evaluate_real_niah(m, rows512, {"2_+flow": fits["2_+flow"], "7_hier": fits["7_hier"]}, 0.10, contextual=True)
        print(
            f"{label:<50} | {fits['1_bb']['val_ce']:6.4f} | {fits['2_+flow']['val_ce']:6.4f} | "
            f"{fits['3_+dual']['val_ce']:6.4f} | {fits['6_full']['val_ce']:6.4f} | {fits['7_hier']['val_ce']:6.4f} | "
            f"{n_2t['2_+flow'][0]:8.1f}% | {n_2t['7_hier'][0]:5.1f}%"
        )

    _SWEEP_OVERRIDE.clear()


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    args = sys.argv[1:]
    unit_only = "--unit-only" in args
    sweep_only = "--sweep" in args
    quick = "--quick" in args
    use_cached = "--use-ckpt" in args

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    max_iters = 500 if quick else 2500
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=max_iters)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)

    apply_adjusted_patches(block_size=cfg.block_size)

    run_unit_tests(cfg, sppmi_uv)
    if unit_only:
        return

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(12)]
    rows512 = torch.cat([vx for vx, _ in val512[:2]], dim=0)

    if sweep_only:
        run_eval_sweep(cfg, sppmi_uv, calib512, val512, rows512)
        return

    gb1024 = utils.get_get_batch(1024, 8, cfg.dataset, cfg.device)
    gb2048 = utils.get_get_batch(2048, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 101); calib1024 = [gb1024("val", 1024) for _ in range(6)]
    utils.seed_all(cfg.seed + 102); val1024 = [gb1024("val", 1024) for _ in range(8)]
    utils.seed_all(cfg.seed + 901); rows2048 = torch.cat([gb2048("val", 2048)[0] for _ in range(2)], dim=0)

    ckpt_path = f"out/nonbp_test_adj_B{cfg.batch_size}_{cfg.max_iters}.pt"
    if use_cached:
        m = NonBPLM(cfg, sppmi_uv)
        m.load_checkpoint(ckpt_path)
    else:
        m, _ = train_nonbp_model(cfg, sppmi_uv, label=f"adj_B{cfg.batch_size}_{cfg.max_iters}")
        m.save_checkpoint(ckpt_path)

    if m.dev.type == "cuda":
        torch.cuda.empty_cache()
        print(f"[MEM] post-train alloc={torch.cuda.memory_allocated()/1e9:.2f}GB reserved={torch.cuda.memory_reserved()/1e9:.2f}GB", flush=True)

    t_c = _time.perf_counter()
    print("[STAGE] collect_all(calib512)...", end=" ", flush=True)
    Pc5, Mc5 = m.collect_all(calib512)
    print(f"{_time.perf_counter()-t_c:.1f}s | collect_all(val512)...", end=" ", flush=True)
    t_c = _time.perf_counter()
    Pv5, Mv5 = m.collect_all(val512)
    print(f"{_time.perf_counter()-t_c:.1f}s", flush=True)

    base = list(range(10))
    hier = list(range(16, 30))
    ablation_specs = {
        "1_backbone_only":       dict(cols=base),
        "2_+flow_soft_0.12":     dict(cols=base + [10]),
        "3_+dual_flow(base)":    dict(cols=base + [10, 12]),
        "4_+dmh32 (quant)":      dict(cols=base + [10, 12, 14]),
        "5_+dmh32 (ag3_em)":     dict(cols=base + [10, 12, 14], agree_meta_cols=[6]),
        "6_full (ctx+dmh64bi)":  dict(cols=base + [10, 11, 12, 13, 14, 15], agree_meta_cols=[4, 5, 6]),
        "7_full+hier_ng":        dict(cols=base + [10, 11, 12, 13, 14, 15] + hier, agree_meta_cols=[4, 5, 6]),
    }

    print("\n[1] T=512 COMPONENT ABLATION (ADJUSTED DERIVED): OPENWEBTEXT CE")
    print(f"{'Variant':<22} | {'val_ce':>7} | {'16..63':>7} | {'64..255':>7} | {'256..511':>8} | {'gen@511':>7}")
    print("-" * 74)
    fits5 = {}
    for nm, kw in ablation_specs.items():
        r = fit_regime_em(Pc5, Mc5, Pv5, Mv5, **kw)
        fits5[nm] = r
        print(f"{nm:<22} | {r['val_ce']:7.4f} | {r['b_16_63']:7.4f} | {r['b_64_255']:7.4f} | {r['b_256_511']:8.4f} | {r['gen']:7.4f}")

    utils.seed_all(cfg.seed + 701); n_1t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 702); n_2t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 703); n_ow = evaluate_real_niah(m, rows512, fits5, 0.75, contextual=True, overwrite=True, rare_only=False)
    utils.seed_all(cfg.seed + 704); n_2tr = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=True)

    print("\n[2] T=512 COMPONENT ABLATION (ADJUSTED DERIVED): REAL-TEXT NIAH")
    print(f"{'Variant':<22} | {'1tok@10%':>8} | {'2tok@10%':>8} | {'2tok_OW (New>Old)':>18} | {'Rare 2tok@10%':>13}")
    print("-" * 80)
    for nm in ablation_specs:
        print(f"{nm:<22} | {n_1t[nm][0]:7.1f}% | {n_2t[nm][0]:7.1f}% | {n_ow[nm][0]:6.1f}% ({n_ow[nm][2]:5.1f}%) | {n_2tr[nm][0]:12.1f}%")

    Pc10, Mc10 = m.collect_all(calib1024)
    Pv10, Mv10 = m.collect_all(val1024)
    print("\n[3] ZERO-SHOT LENGTH EXTRAPOLATION (ADJUSTED DERIVED: T_train=512 -> T_eval=1024 & 2048)")
    print(f"{'Variant':<22} | {'1024_ce':>7} | {'256..511':>8} | {'512..1023':>9} | {'T=2048 1tok':>11} | {'T=2048 2tok':>11}")
    print("-" * 82)
    extrap_keys = ("1_backbone_only", "2_+flow_soft_0.12", "6_full (ctx+dmh64bi)", "7_full+hier_ng")
    fits10 = {nm: fit_regime_em(Pc10, Mc10, Pv10, Mv10, **ablation_specs[nm]) for nm in extrap_keys}
    utils.seed_all(cfg.seed + 911); e2048_1t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=False, rare_only=False)
    utils.seed_all(cfg.seed + 912); e2048_2t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=True, rare_only=False)
    for nm in extrap_keys:
        r = fits10[nm]
        print(f"{nm:<22} | {r['val_ce']:7.4f} | {r['b_256_511']:8.4f} | {r['b_512p']:9.4f} | {e2048_1t[nm][0]:10.1f}% | {e2048_2t[nm][0]:10.1f}%")

    enc = tiktoken.get_encoding("gpt2")
    filler = " The regional committee reviewed quarterly logistics across several warehouses before publishing its annual operational report on Tuesday morning." * 12
    p_recall = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler + " Later that night the inspector opened the vault where Detective Mara Vance had locked the emerald")
    p_ow = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler[:400] + " Wait, updated order: Detective Mara Vance locked the emerald crown inside Vault 92K." + filler[:400] + " Finally, the inspector checked what Detective Mara Vance had locked inside the emerald")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")

    fr_best = fits5["7_full+hier_ng"]
    print("\n[4] GENERATION & INCREMENTAL BEAM CHECK (ADJUSTED DERIVED: 7_full+hier_ng)")
    print("  [Recall Beam ]:", repr(generate_text(m, fr_best, p_recall, decode, n_tokens=24, mode="beam")))
    print("  [OW     Beam ]:", repr(generate_text(m, fr_best, p_ow, decode, n_tokens=24, mode="beam")))
    print("  [Open   Clean]:", repr(generate_text(m, fr_best, p_open, decode, n_tokens=40, mode="clean")))
    print("  [Open   Beam ]:", repr(generate_text(m, fr_best, p_open, decode, n_tokens=40, mode="beam")))

    p2048 = rows2048[0, :2048].tolist()
    for dm in ("clean", "beam"):
        utils.seed_all(cfg.seed + 1)
        _ = generate_text(m, fr_best, p2048, decode, n_tokens=2, mode=dm)
        utils.seed_all(cfg.seed + 1)
        _, stats = generate_text(m, fr_best, p2048, decode, n_tokens=16, mode=dm, return_stats=True)
        dt = stats["total"]
        print(
            f"  [Speed T=2048 {dm:<5}]: {1000.0*dt/16:6.1f} ms/tok ({16/dt:5.1f} tok/s) | "
            f"prefill={1000.0*stats['prefill']:5.1f}ms, decode-only={1000.0*stats['decode']/16:5.1f} ms/tok ({16/stats['decode']:5.1f} tok/s)"
        )


if __name__ == "__main__":
    main()