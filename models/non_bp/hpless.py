# models/non_bp/test_category2.py
from dataclasses import replace
import math
import sys
import time as _time
import tiktoken
import torch
import torch.nn.functional as F

import parts.utils as utils
import models.non_bp.core as core
from models.non_bp.core import (
    DecodeState,
    FastDecodeState,
    NonBPConfig,
    NonBPLM,
    evaluate_real_niah,
    fit_regime_em,
    generate_text,
    load_or_build_sppmi,
    predict_from_fit,
    train_nonbp_model,
)


# ---------------------------------------------------------------------------
# Derived Category 2 Implementations
# ---------------------------------------------------------------------------

def smooth_softsign_cat2(x: torch.Tensor, delta: float | None = None) -> torch.Tensor:
    d = (1.0 / float(x.shape[-1])) if delta is None else delta
    return x / (torch.sqrt(x * x + d) + 1.0)


def get_spiral_freqs_cat2(n_pairs: int, device: torch.device, block_size: int = 512):
    key = (n_pairs, device, block_size)
    cached = core._SPIRAL_FREQ_CACHE.get(key)
    if cached is None:
        T_ref = float(max(4, block_size))
        u = torch.linspace(0.0, 1.0, n_pairs, device=device, dtype=torch.float32) if n_pairs > 1 else torch.zeros((1,), device=device)
        u2 = u * u

        # Half-life spans [1, sqrt(T_ref)] tokens in fast-to-slow order:
        # alpha_max = ln(2), alpha_min = ln(2) / sqrt(T_ref)
        alphas = math.log(2.0) * torch.pow(T_ref, -0.5 * u2)

        # Angular frequency spans [2*pi/T_ref, 3*pi/4] (3/4 Nyquist down to fundamental block mode)
        omega_max = 0.75 * math.pi
        omega_min = (2.0 * math.pi) / T_ref
        omegas = omega_max * torch.pow(torch.tensor(omega_min / omega_max, device=device, dtype=torch.float32), u2)

        env = torch.exp(-alphas)
        a = (env * torch.cos(omegas)).unsqueeze(0)
        b = (env * torch.sin(omegas)).unsqueeze(0)
        cached = (alphas, omegas, a, b)
        core._SPIRAL_FREQ_CACHE[key] = cached
    return cached


def build_local_flow_cat2(s_seq: torch.Tensor, e_seq: torch.Tensor):
    D = s_seq.shape[-1]
    d_fast = D // 2
    delta = 1.0 / float(D)
    w_bind_fast = 2.0 / math.sqrt(float(d_fast))
    w_bind_macro = 2.0 / math.sqrt(float(D))

    # Normalized inverse-factorial Taylor weights: (1/1!, 1/2!, 1/3!) / sum
    t_norm = 1.0 + 0.5 + (1.0 / 6.0)
    w_z, w_v, w_a = 1.0 / t_norm, 0.5 / t_norm, (1.0 / 6.0) / t_norm

    e_prev = torch.cat([torch.zeros_like(e_seq[:, :1, :]), e_seq[:, :-1, :]], dim=1)
    pair_bind = smooth_softsign_cat2(e_seq * e_prev, delta=delta)
    z_fast = F.normalize(s_seq[..., :d_fast] + w_bind_fast * pair_bind[..., :d_fast], dim=-1)
    v_fast = z_fast - torch.cat([torch.zeros_like(z_fast[:, :1, :]), z_fast[:, :-1, :]], dim=1)
    a_fast = v_fast - torch.cat([torch.zeros_like(v_fast[:, :1, :]), v_fast[:, :-1, :]], dim=1)
    tau_flow = F.normalize(torch.cat([w_z * z_fast, w_v * v_fast, w_a * a_fast], dim=-1), dim=-1)
    z_macro = F.normalize(s_seq + w_bind_macro * pair_bind, dim=-1)
    return z_macro, tau_flow, z_fast, v_fast


def _portal_params(K_hub: int, d_fl: int) -> tuple[float, float, float]:
    tau_portal = math.sqrt(math.log(max(2, K_hub)) / float(d_fl))
    hub_decay = 1.0 - 1.0 / float(max(2, K_hub))
    hub_couple = math.sqrt(2.0 * math.log(max(2, K_hub)) / float(d_fl))
    return tau_portal, hub_decay, hub_couple


def _train_encode_pure_fp32_cat2(
    E_base: torch.Tensor,
    C_portal: torch.Tensor,
    idx: torch.Tensor,
    C_sp: torch.Tensor,
    S_sp: torch.Tensor,
    M_c: torch.Tensor,
):
    e_seq = E_base[idx]
    B, T, D = e_seq.shape
    u = e_seq[..., 0::2].permute(2, 1, 0)
    v = e_seq[..., 1::2].permute(2, 1, 0)
    u_out = (torch.bmm(C_sp, u) - torch.bmm(S_sp, v)).permute(2, 1, 0)
    v_out = (torch.bmm(S_sp, u) + torch.bmm(C_sp, v)).permute(2, 1, 0)
    s_seq = torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

    z_macro, tau_flow, z_micro, _ = build_local_flow_cat2(s_seq, e_seq)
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


def _train_encode_pure_bf16_cat2(
    E_base: torch.Tensor,
    C_portal: torch.Tensor,
    idx: torch.Tensor,
    C_sp: torch.Tensor,
    S_sp: torch.Tensor,
    M_c: torch.Tensor,
):
    e_seq = E_base[idx]
    B, T, D = e_seq.shape
    ub = e_seq[..., 0::2].permute(2, 1, 0).bfloat16()
    vb = e_seq[..., 1::2].permute(2, 1, 0).bfloat16()
    u_out = (torch.bmm(C_sp, ub) - torch.bmm(S_sp, vb)).float().permute(2, 1, 0)
    v_out = (torch.bmm(S_sp, ub) + torch.bmm(C_sp, vb)).float().permute(2, 1, 0)
    s_seq = torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

    z_macro, tau_flow, z_micro, _ = build_local_flow_cat2(s_seq, e_seq)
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


@torch.no_grad()
def encode_coupled_flows_cat2(self: NonBPLM, idx: torch.Tensor, return_state: bool = False):
    e_seq = self.E_base[idx]
    s_seq = core.apply_complex_spiral(e_seq)
    z_macro, tau_flow, z_micro, v_fast = build_local_flow_cat2(s_seq, e_seq)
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
def observe_batch_cat2(self: NonBPLM, bx: torch.Tensor, by: torch.Tensor, step: int):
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
    if step % 250 == 0:
        for tbl in (
            self.t_bi, self.t_tri, self.t_quad, self.t_skip,
            self.t_cls_tri, self.t_cls_tri_sym, self.t_cls64_tri,
            self.t_cls_quad, self.t_cls64_quad, self.t_cls_bi2, self.t_skip_tr,
        ):
            tbl.flush(prune=False)
    self._dirty_eval_cache = True
    self._fast_eval_cache = None


def _step_flow_cat2(self: NonBPLM, fc, s_prev, zf_prev, vf_prev, hub_acc, e_last, tok_new: torch.Tensor):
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

    pair_bind = smooth_softsign_cat2(e_new * e_last, delta=delta)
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
def step_state_cat2(self: NonBPLM, st: DecodeState, tok_new: torch.Tensor) -> DecodeState:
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

    e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new = _step_flow_cat2(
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
def fast_step_state_cat2(self: NonBPLM, fc, ff, st: FastDecodeState, tok_new: torch.Tensor) -> FastDecodeState:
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

    e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new = _step_flow_cat2(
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


def apply_category2_patch(block_size: int = 512):
    core._SPIRAL_FREQ_CACHE.clear()
    core._SPIRAL_CACHE.clear()
    core._SPIRAL_F32_CACHE.clear()
    core._SPIRAL_BF16_CACHE.clear()
    core._CAUSAL_EXP_CACHE.clear()
    core._CAUSAL_EXP_BF16_CACHE.clear()
    core._COMPILED_TRAIN_CACHE.clear()

    core.smooth_softsign = smooth_softsign_cat2
    core._get_spiral_freqs = lambda n_pairs, device: get_spiral_freqs_cat2(n_pairs, device, block_size=block_size)
    core.build_local_flow = build_local_flow_cat2
    core._train_encode_pure_fp32 = _train_encode_pure_fp32_cat2
    core._train_encode_pure_bf16 = _train_encode_pure_bf16_cat2

    NonBPLM.encode_coupled_flows = encode_coupled_flows_cat2
    NonBPLM.observe_batch = observe_batch_cat2
    NonBPLM.step_state = step_state_cat2
    NonBPLM._fast_step_state = fast_step_state_cat2


# ---------------------------------------------------------------------------
# Unit & Mathematical Parity Tests (runs in ~1-2s before full benchmark)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_unit_tests(cfg: NonBPConfig, sppmi_uv):
    print("\n[UNIT TESTS] Verifying Category 2 derivations & multi-path parity...")
    dev = torch.device(cfg.device)
    n_pairs = cfg.d_rand // 2
    d_fl = 3 * n_pairs
    tau_p, gam_h, lam_c = _portal_params(cfg.k_hub, d_fl)
    alphas, omegas, _, _ = core._get_spiral_freqs(n_pairs, dev)

    print(
        f"  [Derived Params] alpha=[{alphas[0]:.4f} .. {alphas[n_pairs//2]:.4f} .. {alphas[-1]:.4f}] | "
        f"omega=[{omegas[0]:.4f} .. {omegas[n_pairs//2]:.4f} .. {omegas[-1]:.4f}]"
    )
    print(
        f"  [Derived Params] softsign_delta={1.0/cfg.d_rand:.6f}, w_bind=(fast={2/math.sqrt(n_pairs):.4f}, macro={2/math.sqrt(cfg.d_rand):.4f}), "
        f"portal=(tau={tau_p:.4f}, decay={gam_h:.4f}, couple={lam_c:.4f})"
    )

    # 1. Monotonicity, bounds, Nyquist margin
    assert torch.all(torch.isfinite(alphas)) and torch.all(torch.isfinite(omegas))
    assert torch.all(alphas[:-1] > alphas[1:]), "Alphas must be strictly fast-to-slow so z_fast gets fast half"
    assert torch.all(omegas[:-1] > omegas[1:]), "Omegas must be strictly descending"
    assert float(omegas.max()) < math.pi and float(omegas.min()) > 0.0, "Omegas must stay strictly in (0, pi)"
    assert float(alphas.min()) > 0.0 and float(alphas.max()) <= math.log(2.0) + 1e-6

    # Build a small model and populate clusters from 2 batches for parity testing
    gb = utils.get_get_batch(cfg.block_size, 16, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed)
    m = NonBPLM(cfg, sppmi_uv)
    for it in range(3):
        bx, by = gb("train", cfg.block_size)
        m.observe_batch(bx, by, step=it + 1)
    m.rebuild_clusters_from_ring()
    m._refresh_eval_cache()

    vx_long = bx[:2, :cfg.block_size].clone()
    vx_512 = vx_long[:, :512]

    # 2. Batch encode vs pure fp32 & bf16 train encoders
    zm_b, fl_b, mi_b, _ = m.encode_coupled_flows(vx_512)
    C_f32, S_f32 = core._get_spiral_f32(512, n_pairs, dev)
    M_f32 = core._get_causal_exp_mat(512, gam_h, strict=True, device=dev)
    zm_p, fl_p, mi_p = core._train_encode_pure_fp32(m.E_base, m.C_portal, vx_512, C_f32, S_f32, M_f32)
    err_fp32 = max((zm_b - zm_p).abs().max().item(), (fl_b - fl_p).abs().max().item(), (mi_b - mi_p).abs().max().item())
    print(f"  [Parity] encode_coupled_flows vs train_pure_fp32 max_abs_err = {err_fp32:.2e}")
    assert err_fp32 < 1e-4, f"FP32 train/eval mismatch: {err_fp32}"

    if dev.type == "cuda":
        C_bf, S_bf = core._get_spiral_bf16(512, n_pairs, dev)
        M_bf = core._get_causal_exp_bf16(512, gam_h, strict=True, device=dev)
        zm_bf, fl_bf, mi_bf = core._train_encode_pure_bf16(m.E_base, m.C_portal, vx_512, C_bf, S_bf, M_bf)
        err_bf16 = max((zm_b - zm_bf).abs().max().item(), (fl_b - fl_bf).abs().max().item(), (mi_b - mi_bf).abs().max().item())
        print(f"  [Parity] encode_coupled_flows vs train_pure_bf16 max_abs_err = {err_bf16:.2e}")
        assert err_bf16 < 2e-2, f"BF16 train/eval mismatch: {err_bf16}"

    # 3. Matmul (T<=512) vs FFT (T>512) prefix invariance
    vx_1024 = torch.cat([vx_512, vx_512], dim=1)
    zm_1024, fl_1024, mi_1024, _ = m.encode_coupled_flows(vx_1024)
    err_fft = max(
        (zm_b - zm_1024[:, :512]).abs().max().item(),
        (fl_b - fl_1024[:, :512]).abs().max().item(),
        (mi_b - mi_1024[:, :512]).abs().max().item(),
    )
    print(f"  [Parity] T=512 matmul vs T=1024 FFT prefix max_abs_err      = {err_fft:.2e}")
    assert err_fft < 1e-3, f"FFT vs matmul prefix mismatch: {err_fft}"

    # 4. Full batch vs prefill+step_state vs fast_prefill+fast_step_state parity
    vx_1 = vx_512[:1, :64]
    P_ref, M_ref = m.full_dist_at_last(vx_1)
    st_slow = m.prefill_state(vx_1[:, :-1])
    st_slow = m.step_state(st_slow, vx_1[:, -1])
    err_step_P = (P_ref - st_slow.P_all).abs().max().item()
    err_step_M = (M_ref - st_slow.meta_c).abs().max().item()
    print(f"  [Parity] full_dist_at_last vs step_state: P_err={err_step_P:.2e}, M_err={err_step_M:.2e}")
    assert err_step_P < 1e-3 and err_step_M < 1e-3

    # Dummy fit_res to test _fast_prefill_state / _fast_step_state exactness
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
    ff = core._get_fast_fit_table(fake_fit, dev)
    st_fast, _ = m._fast_prefill_state(fc, ff, vx_1[:, :-1])
    st_fast = m._fast_step_state(fc, ff, st_fast, vx_1[:, -1])
    err_fast_mix = (p_ref_mix - st_fast.p_mix).abs().max().item()
    print(f"  [Parity] predict_from_fit vs _fast_step_state p_mix_err    = {err_fast_mix:.2e}")
    assert err_fast_mix < 1e-3
    print("[UNIT TESTS] ALL PASSED.\n")


# ---------------------------------------------------------------------------
# Full Ablation & Benchmark (mirrors ablation.py without touching core.py)
# ---------------------------------------------------------------------------

def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    args = sys.argv[1:]
    unit_only = "--unit-only" in args
    quick = "--quick" in args
    use_cached = "--use-ckpt" in args

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    max_iters = 500 if quick else 2500
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=max_iters)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)

    # Patch Category 2 in memory ONLY (core.py remains untouched on disk)
    apply_category2_patch(block_size=cfg.block_size)

    run_unit_tests(cfg, sppmi_uv)
    if unit_only:
        return

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb1024 = utils.get_get_batch(1024, 8, cfg.dataset, cfg.device)
    gb2048 = utils.get_get_batch(2048, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(12)]
    utils.seed_all(cfg.seed + 101); calib1024 = [gb1024("val", 1024) for _ in range(6)]
    utils.seed_all(cfg.seed + 102); val1024 = [gb1024("val", 1024) for _ in range(8)]
    utils.seed_all(cfg.seed + 901); rows2048 = torch.cat([gb2048("val", 2048)[0] for _ in range(2)], dim=0)
    rows512 = torch.cat([vx for vx, _ in val512[:2]], dim=0)

    ckpt_path = f"out/nonbp_test_cat2_B{cfg.batch_size}_{cfg.max_iters}.pt"
    if use_cached:
        m = NonBPLM(cfg, sppmi_uv)
        m.load_checkpoint(ckpt_path)
    else:
        m, _ = train_nonbp_model(cfg, sppmi_uv, label=f"cat2_B{cfg.batch_size}_{cfg.max_iters}")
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

    print("\n[1] T=512 COMPONENT ABLATION (CAT2 DERIVED): OPENWEBTEXT CE")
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

    print("\n[2] T=512 COMPONENT ABLATION (CAT2 DERIVED): REAL-TEXT NIAH")
    print(f"{'Variant':<22} | {'1tok@10%':>8} | {'2tok@10%':>8} | {'2tok_OW (New>Old)':>18} | {'Rare 2tok@10%':>13}")
    print("-" * 80)
    for nm in ablation_specs:
        print(f"{nm:<22} | {n_1t[nm][0]:7.1f}% | {n_2t[nm][0]:7.1f}% | {n_ow[nm][0]:6.1f}% ({n_ow[nm][2]:5.1f}%) | {n_2tr[nm][0]:12.1f}%")

    Pc10, Mc10 = m.collect_all(calib1024)
    Pv10, Mv10 = m.collect_all(val1024)
    print("\n[3] ZERO-SHOT LENGTH EXTRAPOLATION (CAT2 DERIVED: T_train=512 -> T_eval=1024 & 2048)")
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
    print("\n[4] GENERATION & INCREMENTAL BEAM CHECK (CAT2 DERIVED: 7_full+hier_ng)")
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