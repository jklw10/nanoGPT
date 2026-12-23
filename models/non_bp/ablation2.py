# models/non_bp/ablation2.py
import argparse
from dataclasses import dataclass, replace
import time as _time
import torch
import torch.nn.functional as F

import parts.utils as utils
from models.non_bp.archelpers import _surprisal_beta
from models.non_bp.backbone import NonBPConfig, _load_or_train_backbone, load_or_build_sppmi
from models.non_bp.infer import (
    EXPERT_IDX,
    EXPERT_NAMES,
    FastEvalCache,
    FastFitTable,
    META_IDX,
    NonBPLM,
    _agree_triple,
    _arc_predict_with_poe,
    _build_meta_c,
    _doc_decay_weights,
    _eval_flow_params,
    _get_fast_fit_table,
    _krein_query,
    _mpoe_log4,
    _summarize_nll_metrics,
    evaluate_ebm_vs_clean,
    fit_mpoe,
    fit_regime_em,
)


@dataclass(frozen=True)
class OverlayPolicy:
    name: str
    gate_mode: str = "r2_or_ag"   # "none" | "orig" | "ag_only" | "r2_or_ag"
    ag_thresh: float = 0.50
    ag_hi_thresh: float = 0.65
    floor_mode: str = "peak"      # "orig" (2*ag - 1) | "peak" (peak_mult * m_mem_top)
    peak_mult: float = 0.88
    min_mem_peak: float = 0.0     # min m_mem.max() required to apply overlay
    terms_mode: str = "tok+dmh"   # "tok+dmh" | "tok_only"
    flip_only: bool = False       # only apply overlay when m_mem.argmax != p_mix.argmax


@dataclass(frozen=True)
class DMHBackendSpec:
    name: str
    dmh_heads: int
    dmh_beta_div: float
    dmh_prior_lam: float


BACKEND_CATALOG: dict[str, DMHBackendSpec] = {
    "base_h32_b2": DMHBackendSpec("base_h32_b2", dmh_heads=32, dmh_beta_div=2.0, dmh_prior_lam=0.50),
    "h64_b2": DMHBackendSpec("h64_b2", dmh_heads=64, dmh_beta_div=2.0, dmh_prior_lam=0.50),
    "h128_b2": DMHBackendSpec("h128_b2", dmh_heads=128, dmh_beta_div=2.0, dmh_prior_lam=0.50),
    "h64_b1": DMHBackendSpec("h64_b1", dmh_heads=64, dmh_beta_div=1.0, dmh_prior_lam=0.50),
}

OVERLAY_POLICIES: tuple[OverlayPolicy, ...] = (
    OverlayPolicy("none", gate_mode="none"),
    OverlayPolicy("orig", gate_mode="orig", floor_mode="orig"),
    OverlayPolicy("hyb65_pk88", gate_mode="r2_or_ag", ag_thresh=0.50, ag_hi_thresh=0.65, peak_mult=0.88),
    OverlayPolicy("hyb65_pk94", gate_mode="r2_or_ag", ag_thresh=0.50, ag_hi_thresh=0.65, peak_mult=0.94),
    OverlayPolicy("hyb65_pk97", gate_mode="r2_or_ag", ag_thresh=0.50, ag_hi_thresh=0.65, peak_mult=0.97),
    OverlayPolicy("hyb65_pk94_m55", gate_mode="r2_or_ag", ag_thresh=0.50, ag_hi_thresh=0.65, peak_mult=0.94, min_mem_peak=0.55),
    OverlayPolicy("hyb65_pk94_flip", gate_mode="r2_or_ag", ag_thresh=0.50, ag_hi_thresh=0.65, peak_mult=0.94, flip_only=True),
    OverlayPolicy("hyb65_pk97_flip", gate_mode="r2_or_ag", ag_thresh=0.50, ag_hi_thresh=0.65, peak_mult=0.97, flip_only=True),
    OverlayPolicy("ag58_hy65_pk94", gate_mode="r2_or_ag", ag_thresh=0.58, ag_hi_thresh=0.65, peak_mult=0.94),
    OverlayPolicy("ag62_hy68_pk94", gate_mode="r2_or_ag", ag_thresh=0.62, ag_hi_thresh=0.68, peak_mult=0.94),
    OverlayPolicy("ag60_pk94", gate_mode="ag_only", ag_thresh=0.60, peak_mult=0.94),
    OverlayPolicy("ag65_pk94", gate_mode="ag_only", ag_thresh=0.65, peak_mult=0.94),
    OverlayPolicy("ag70_pk94", gate_mode="ag_only", ag_thresh=0.70, peak_mult=0.94),
    OverlayPolicy("ag65_pk97_flip", gate_mode="ag_only", ag_thresh=0.65, peak_mult=0.97, flip_only=True),
    OverlayPolicy("ag65_pk94_m60_f", gate_mode="ag_only", ag_thresh=0.65, peak_mult=0.94, min_mem_peak=0.60, flip_only=True),
    OverlayPolicy("hyb65_pk94_tok_f", gate_mode="r2_or_ag", ag_thresh=0.50, ag_hi_thresh=0.65, peak_mult=0.94, terms_mode="tok_only", flip_only=True),
)


def _compute_hit_mask(policy: OverlayPolicy, ag: torch.Tensor, r2e_sc: torch.Tensor, q_r2e: float) -> torch.Tensor:
    if policy.gate_mode == "none":
        return torch.zeros_like(ag, dtype=torch.bool)
    if policy.gate_mode == "orig":
        return (ag > policy.ag_thresh) & (r2e_sc < q_r2e)
    if policy.gate_mode == "ag_only":
        return ag > policy.ag_thresh
    if policy.gate_mode == "r2_or_ag":
        return (ag > policy.ag_thresh) & ((r2e_sc < q_r2e) | (ag > policy.ag_hi_thresh))
    raise ValueError(f"Unknown gate_mode: {policy.gate_mode}")


@torch.no_grad()
def apply_overlay_policy(
    p_mix: torch.Tensor,
    ag: torch.Tensor,
    r2e_sc: torch.Tensor,
    ag1: torch.Tensor,
    ag_bi: torch.Tensor,
    ag_base: torch.Tensor,
    p_tok_base: torch.Tensor,
    p_tok_rec: torch.Tensor,
    p_dmh32: torch.Tensor,
    p_dmh64: torch.Tensor,
    ff: FastFitTable,
    policy: OverlayPolicy,
) -> torch.Tensor:
    if policy.gate_mode == "none":
        return p_mix
    hit = _compute_hit_mask(policy, ag, r2e_sc, ff.q_r2e)
    if not hit.any():
        return p_mix

    ag1_h = ag1[hit].unsqueeze(1)
    ag_bi_h = ag_bi[hit].unsqueeze(1)
    ag_base_h = ag_base[hit].unsqueeze(1)
    p_tb, p_tr, p_d1, p_db = p_tok_base[hit], p_tok_rec[hit], p_dmh32[hit], p_dmh64[hit]

    if policy.terms_mode == "tok_only" and (ff.has_base or ff.has_rec):
        terms = (
            (p_tb, (ag_base_h >= 0.50).float() if ff.has_base else 0.0),
            (p_tr, (torch.max(ag1_h, ag_bi_h) >= 0.50).float() if ff.has_rec else 0.0),
        )
    else:
        terms = (
            (p_tb, (ag_base_h >= 0.50).float() if ff.has_base else 0.0),
            (p_tr, (torch.max(ag1_h, ag_bi_h) >= 0.50).float() if ff.has_rec else 0.0),
            (p_d1, (torch.max(ag1_h, ag_base_h) >= 0.50).float() if ff.has_d32 else 0.0),
            (p_db, (ag_bi_h >= 0.50).float() if ff.has_d64 else 0.0),
        )

    ws = [(p ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6) * g for p, g in terms]
    w_tot = sum(ws)
    valid_overlay = w_tot.squeeze(1) > 1e-5
    if not valid_overlay.any():
        return p_mix

    w_norm = w_tot[valid_overlay]
    m_mem = sum((w[valid_overlay] / w_norm) * p[valid_overlay] for w, (p, _) in zip(ws, terms))
    hit_sub = hit.clone()
    hit_sub[hit] = valid_overlay
    hit_idx = hit_sub.nonzero(as_tuple=True)[0]

    m_mem_top = m_mem.max(dim=-1).values
    if policy.min_mem_peak > 0.0:
        keep2 = m_mem_top >= policy.min_mem_peak
        if not keep2.any():
            return p_mix
        m_mem, m_mem_top, hit_idx = m_mem[keep2], m_mem_top[keep2], hit_idx[keep2]

    if policy.flip_only:
        disagree = m_mem.argmax(dim=-1) != p_mix[hit_idx].argmax(dim=-1)
        if not disagree.any():
            return p_mix
        m_mem, m_mem_top, hit_idx = m_mem[disagree], m_mem_top[disagree], hit_idx[disagree]

    tau = 1.0 / float(p_mix.shape[-1])
    if policy.floor_mode == "orig":
        delta_mem = (2.0 * ag[hit_idx] - 1.0).clamp(min=tau)
    elif policy.floor_mode == "peak":
        delta_mem = (policy.peak_mult * m_mem_top).clamp(min=tau)
    else:
        raise ValueError(f"Unknown floor_mode: {policy.floor_mode}")

    m_mix = p_mix[hit_idx].max(dim=-1).values
    g_floor = ((m_mix + tau) / (m_mix + delta_mem)).clamp(max=1.0).unsqueeze(1)
    p_out = p_mix.clone()
    p_out[hit_idx] = (1.0 - g_floor) * p_mix[hit_idx] + g_floor * m_mem
    return p_out


class TunedNonBPLM(NonBPLM):
    """NonBPLM with eval-time configurable DMH beta sharpness and overlay policy."""

    def __init__(self, cfg: NonBPConfig, sppmi_uv):
        super().__init__(cfg, sppmi_uv)
        self.dmh_beta_div: float = 2.0
        self.overlay_policy: OverlayPolicy | None = None

    def set_backend(self, spec: DMHBackendSpec):
        self.cfg = replace(self.cfg, dmh_heads=spec.dmh_heads)
        self.dmh_beta_div = spec.dmh_beta_div
        self.dmh_prior_lam = spec.dmh_prior_lam

    def _dmh_params(self, vx: torch.Tensor, uni_p: torch.Tensor, bigram: bool):
        if bigram:
            H = self.cfg.dmh_bi_heads
            prev = torch.cat([vx[:, :1], vx[:, :-1]], dim=1)
            K = self._dmh_bigram_key(vx, prev)
            head_ids = self._dmh_head_id(vx, prev, H, True)
        else:
            H = self.cfg.dmh_heads
            K = self.E_rand[vx]
            head_ids = self._dmh_head_id(vx, None, H, False)
        if abs(self.dmh_beta_div - 2.0) < 1e-6:
            beta = _surprisal_beta(vx, uni_p)
        else:
            lp = -torch.log(uni_p.clamp(min=1e-9))
            beta = (lp[vx] / (self.dmh_beta_div * (uni_p * lp).sum())).clamp(min=0.0, max=1.0)
        return K, head_ids, beta

    @torch.no_grad()
    def _fast_step_state(self, fc: FastEvalCache, ff: FastFitTable, st, tok_new: torch.Tensor, lookahead: bool = False):
        if abs(self.dmh_beta_div - 2.0) < 1e-6:
            return super()._fast_step_state(fc, ff, st, tok_new, lookahead=lookahead)
        orig_mu = fc.lp_mu
        fc.lp_mu = orig_mu * (self.dmh_beta_div / 2.0)
        try:
            return super()._fast_step_state(fc, ff, st, tok_new, lookahead=lookahead)
        finally:
            fc.lp_mu = orig_mu

    @torch.no_grad()
    def _fast_eval_and_predict(
        self, fc: FastEvalCache, ff: FastFitTable,
        p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
        g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
        e_curr, fl_curr, e_prev, p_d1, p_dbi, vf_arc: dict[str, torch.Tensor], T_cur: int,
    ):
        if self.overlay_policy is None:
            return super()._fast_eval_and_predict(
                fc, ff,
                p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
                g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
                e_curr, fl_curr, e_prev, p_d1, p_dbi, vf_arc, T_cur,
            )

        dev, B, V = self.dev, fl_curr.shape[0], fc.V
        rep_base_curr, rep_ctx_curr, temp_b, temp_c, m_alibi = self._build_tok_reps(e_curr, e_prev, fl_curr, T_cur)
        tau_soft, doc_decay = _eval_flow_params(fl_curr.shape[-1], T_cur)
        j_ramp = m_alibi * (torch.arange(T_cur - 1, device=dev, dtype=torch.float32) / max(1.0, float(T_cur - 1))).unsqueeze(0)

        sim_fl_p = _krein_query(fl_curr, p_fl_T)
        sim_b_p, sim_c_p = rep_base_curr @ p_rep_base_T, rep_ctx_curr @ p_rep_ctx_T

        if g_fl_hist.shape[1] > 0:
            if g_fl_hist.shape[0] == 1 and B > 1:
                sim_fl_g = _krein_query(fl_curr, g_fl_hist[0].T)
                sim_b_g, sim_c_g = rep_base_curr @ g_rep_base_hist[0].T, rep_ctx_curr @ g_rep_ctx_hist[0].T
            else:
                sim_fl_g = _krein_query(fl_curr, g_fl_hist)
                sim_b_g = torch.bmm(rep_base_curr.unsqueeze(1), g_rep_base_hist.transpose(1, 2)).squeeze(1)
                sim_c_g = torch.bmm(rep_ctx_curr.unsqueeze(1), g_rep_ctx_hist.transpose(1, 2)).squeeze(1)
            sim_fl = torch.cat([sim_fl_p, sim_fl_g], dim=-1)
            sim_b = torch.cat([sim_b_p, sim_b_g], dim=-1)
            sim_c = torch.cat([sim_c_p, sim_c_g], dim=-1) + j_ramp
            tok_next_hist = torch.cat([p_tok_next.expand(B, -1), g_tok_next_hist.expand(B, -1)], dim=1)
        else:
            sim_fl, sim_b, sim_c = sim_fl_p, sim_b_p, sim_c_p + j_ramp
            tok_next_hist = p_tok_next.expand(B, -1)

        A_soft = F.softmax(sim_fl / tau_soft, dim=-1)
        A_base, A_ctx = F.softmax(sim_b / temp_b, dim=-1), F.softmax(sim_c / temp_c, dim=-1)
        w_doc = _doc_decay_weights(doc_decay, T_cur, B, dev)

        fd = fc.arc_suite.make_batch_feats(vf_arc)
        pvs = fc.boost_suite.prep_views(vf_arc) if fc.boost_suite is not None else None
        p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(fc.arc_suite, fc.boost_suite, fd, vf_arc, pvs, 0, B)
        end_sc = fd["Cone_End"]["top1_sc"]
        seq_sc = fd["Cone_Seq"]["top1_sc"]
        r2e_sc = fc.boost_suite.r2e_score(pvs) if pvs is not None else torch.zeros_like(end_sc)

        meta_c = _build_meta_c(
            dev, B, float(T_cur - 1), end_sc, seq_sc, r2e_sc,
            A_ctx, A_base, p_d1, p_dbi, tok_next_hist,
        )
        W_all, reg_id = ff.regime_weights_and_ids(meta_c)
        p_flow = self._flow_cluster_probs(fl_curr)
        eps_fls = ff.mpoe_eps if ff.mpoe_weights is not None else None
        p_mix, L_4 = self._combine_experts_vec(
            fc, W_all,
            p_flow, p_d1, p_dbi,
            p_seq, p_cls, p_skp, p_all, p_poe,
            tok_next_hist, A_soft, w_doc, A_base, A_ctx,
            eps_fls=eps_fls,
        )
        if ff.mpoe_weights is not None:
            p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1)

        ag = meta_c[:, ff.agree_cols].max(dim=1).values if ff.has_agree else torch.zeros_like(end_sc)
        hit = _compute_hit_mask(self.overlay_policy, ag, r2e_sc, ff.q_r2e)
        if hit.any():
            p_tok_base = torch.zeros((B, V), device=dev, dtype=torch.float32)
            p_tok_base[hit] = torch.zeros((int(hit.sum().item()), V), device=dev, dtype=torch.float32).scatter_add_(1, tok_next_hist[hit], A_base[hit])
            p_tok_rec = torch.zeros((B, V), device=dev, dtype=torch.float32)
            p_tok_rec[hit] = torch.zeros((int(hit.sum().item()), V), device=dev, dtype=torch.float32).scatter_add_(1, tok_next_hist[hit], A_ctx[hit])
            p_mix = apply_overlay_policy(
                p_mix, ag, r2e_sc,
                meta_c[:, META_IDX["agree_1_ctx"]],
                meta_c[:, META_IDX["agree_bi_ctx"]],
                meta_c[:, META_IDX["agree_1_base"]],
                p_tok_base, p_tok_rec, p_d1, p_dbi, ff, self.overlay_policy,
            )
        return p_mix, meta_c, rep_base_curr, rep_ctx_curr


@torch.no_grad()
def eval_post_overlay_ce(
    m: TunedNonBPLM,
    batches,
    fits: dict[str, dict],
    policies: tuple[OverlayPolicy, ...],
    chunk: int = 256,
) -> dict[tuple[str, str], dict]:
    """Single-pass exact post-overlay CE evaluation across all (fit, overlay_policy) pairs."""
    fc = m._get_eval_cache()
    dev, V = m.dev, fc.V
    suite, boost = fc.arc_suite, fc.boost_suite
    fit_items = [(fnm, fr, _get_fast_fit_table(fr, dev)) for fnm, fr in fits.items()]
    ag_thresh_min = min((p.ag_thresh for p in policies if p.gate_mode != "none"), default=1.0)

    nll_acc: dict[tuple[str, str], list[torch.Tensor]] = {
        (fnm, pol.name): [] for fnm, _, _ in fit_items for pol in policies
    }
    pos_acc: list[torch.Tensor] = []

    for vx, vy in batches:
        (
            B, T, A_base, A_ctx, A_soft, W_doc, next_tok,
            ret1, retbi, fl_f, vy_f, pos_t,
            vf_arc, fd, pvs, end_all, seq_all, r2e_all,
        ) = m._prep_batch_ctx(fc, vx, vy)
        N = vy_f.numel()

        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            B_m = e - s
            idx_pos = torch.arange(s, e, device=dev)
            b_ix, t_ix = idx_pos // T, idx_pos % T
            nxt_c = next_tok[b_ix]
            vy_c = vy_f[s:e]
            ar_m = torch.arange(B_m, device=dev)
            pos_acc.append(pos_t[s:e])

            p_d1 = m._dmh_probs(ret1[s:e], fc.E_val_t_bf, fc.b_tok_bf)
            p_dbi = m._dmh_probs(retbi[s:e], fc.E_val_t_bf, fc.b_tok_bf)
            A_c_sub, A_b_sub = A_ctx[b_ix, t_ix], A_base[b_ix, t_ix]
            ag_triple = _agree_triple(A_c_sub, A_b_sub, p_d1, p_dbi, nxt_c)

            p_flow = m._flow_cluster_probs(fl_f[s:e])
            p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s, e)
            end_s, seq_s, r2e_s = end_all[s:e], seq_all[s:e], r2e_all[s:e]
            A_soft_c, W_doc_c = A_soft[b_ix, t_ix], W_doc[t_ix]

            hit_any = ag_triple.max(dim=1).values > ag_thresh_min
            has_any = bool(hit_any.any().item())
            if has_any:
                n_any = int(hit_any.sum().item())
                ar_any = torch.arange(n_any, device=dev)
                nxt_any = nxt_c[hit_any]
                vy_any = vy_c[hit_any]
                p_tb_any = torch.zeros((n_any, V), device=dev, dtype=torch.float32).scatter_add_(1, nxt_any, A_b_sub[hit_any])
                p_tr_any = torch.zeros((n_any, V), device=dev, dtype=torch.float32).scatter_add_(1, nxt_any, A_c_sub[hit_any])
                ag_t_any = ag_triple[hit_any]
                r2e_any = r2e_s[hit_any]
                p_d1_any, p_dbi_any = p_d1[hit_any], p_dbi[hit_any]

            for fnm, _, ff in fit_items:
                ag_cols_local = [c - META_IDX["agree_1_ctx"] for c in ff.agree_cols]
                ag = ag_triple[:, ag_cols_local].max(dim=1).values if ff.has_agree else torch.zeros_like(end_s)
                masks = ff.masks_from_cols(end_s, seq_s, r2e_s, ag)
                reg_id, W = masks.argmax(dim=1), masks @ ff.W_table
                eps_fls = ff.mpoe_eps if ff.mpoe_weights is not None else None
                p_mix, L_4 = m._combine_experts_vec(
                    fc, W, p_flow, p_d1, p_dbi, p_seq, p_cls, p_skp, p_all, p_poe,
                    nxt_c, A_soft_c, W_doc_c, A_b_sub, A_c_sub, eps_fls=eps_fls,
                )
                if ff.mpoe_weights is not None:
                    p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1)

                nll_base = -torch.log(p_mix[ar_m, vy_c].clamp(min=1e-9))
                if not has_any:
                    for pol in policies:
                        nll_acc[(fnm, pol.name)].append(nll_base)
                    continue

                p_mix_any = p_mix[hit_any]
                ag_any = ag[hit_any]
                for pol in policies:
                    if pol.gate_mode == "none":
                        nll_acc[(fnm, pol.name)].append(nll_base)
                        continue
                    p_ov = apply_overlay_policy(
                        p_mix_any, ag_any, r2e_any,
                        ag_t_any[:, 0], ag_t_any[:, 1], ag_t_any[:, 2],
                        p_tb_any, p_tr_any, p_d1_any, p_dbi_any, ff, pol,
                    )
                    nll_p = nll_base.clone()
                    nll_p[hit_any] = -torch.log(p_ov[ar_any, vy_any].clamp(min=1e-9))
                    nll_acc[(fnm, pol.name)].append(nll_p)

    pos_all = torch.cat(pos_acc)
    return {k: _summarize_nll_metrics(torch.cat(v), pos_all) for k, v in nll_acc.items()}


@torch.no_grad()
def build_niah_batch(
    m: NonBPLM,
    val_rows: torch.Tensor,
    depth_ratio: float,
    contextual: bool = False,
    overwrite: bool = False,
    rare_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, rows = m.dev, val_rows.clone()
    B, T = rows.shape
    pool = torch.arange(1000, m.cfg.vocab_size, device=dev)
    pool = pool[m.uni_cnt[pool] <= 20.0] if rare_only else torch.arange(25000, 48000, device=dev)
    tgts = torch.empty((B,), device=dev, dtype=torch.long)
    comp = torch.empty((B,), device=dev, dtype=torch.long)
    np1 = max(6, min(T - 14, int(round(depth_ratio * (T - 12)))))
    for b in range(B):
        used = torch.zeros((m.cfg.vocab_size,), device=dev, dtype=torch.bool)
        used[rows[b]] = True
        avail = pool[~used[pool]]
        picks = avail[torch.randperm(avail.shape[0], device=dev)[:12]]
        if not contextual:
            keys, vals, stale_v = picks[:4], picks[4:8], picks[8]
            others = [max(6, min(T - 14, int(round(r * (T - 12))))) for r in (0.20, 0.45, 0.70, 0.85) if abs(r - depth_ratio) > 0.12][:3]
            for i, p in enumerate([np1] + others):
                rows[b, p], rows[b, p + 1] = keys[i], vals[i]
            if overwrite:
                sp = max(2, min(np1 - 6, int(round(0.08 * T))))
                rows[b, sp], rows[b, sp + 1] = keys[0], stale_v
            rows[b, -1], tgts[b], comp[b] = keys[0], vals[0], stale_v
        else:
            A1, A2, N, V1, V2, V_stale = picks[:6]
            p_other = max(6, min(T - 14, int(round((0.45 if abs(depth_ratio - 0.45) > 0.15 else 0.25) * (T - 12)))))
            if abs(p_other - np1) < 4:
                p_other = (np1 + 6) if np1 + 10 < T - 14 else max(6, np1 - 6)
            rows[b, np1], rows[b, np1 + 1], rows[b, np1 + 2] = A1, N, V1
            rows[b, p_other], rows[b, p_other + 1], rows[b, p_other + 2] = A2, N, V2
            if overwrite:
                sp = max(2, min(np1 - 6, int(round(0.08 * T))))
                rows[b, sp], rows[b, sp + 1], rows[b, sp + 2] = A1, N, V_stale
            rows[b, -2], rows[b, -1], tgts[b], comp[b] = A1, N, V1, (V_stale if overwrite else V2)
    return rows, tgts, comp


@torch.no_grad()
def _full_dist_chunked(m: TunedNonBPLM, rows: torch.Tensor, b_chk: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    P_l, M_l = [], []
    for s in range(0, rows.shape[0], b_chk):
        P_c, M_c = m.full_dist_at_last(rows[s : s + b_chk])
        P_l.append(P_c)
        M_l.append(M_c)
    return torch.cat(P_l, dim=0), torch.cat(M_l, dim=0)


@torch.no_grad()
def eval_niah_grid(
    m: TunedNonBPLM,
    val_rows: torch.Tensor,
    fits: dict[str, dict],
    policies: tuple[OverlayPolicy, ...],
    tasks: tuple[tuple[str, float, bool, bool, bool, int], ...],
    seed_base: int,
) -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    fc = m._get_eval_cache()
    uni_b = fc.uni_p.unsqueeze(0)
    dev = m.dev
    fit_items = [(fnm, _get_fast_fit_table(fr, dev)) for fnm, fr in fits.items()]
    out: dict[tuple[str, str], dict[str, tuple[float, float]]] = {
        (fnm, pol.name): {} for fnm, _ in fit_items for pol in policies
    }

    for t_i, (tname, depth, ctx, ow, rare, n_rows) in enumerate(tasks):
        utils.seed_all(seed_base + t_i)
        rows, tgts, comp = build_niah_batch(m, val_rows[:n_rows], depth, contextual=ctx, overwrite=ow, rare_only=rare)
        P_all, M_all = _full_dist_chunked(m, rows, b_chk=16)

        ag1 = M_all[:, META_IDX["agree_1_ctx"]]
        ag_bi = M_all[:, META_IDX["agree_bi_ctx"]]
        ag_base = M_all[:, META_IDX["agree_1_base"]]
        r2e = M_all[:, META_IDX["r2e_sc"]]
        p_tb = P_all[:, EXPERT_IDX["tok_base"], :]
        p_tr = P_all[:, EXPERT_IDX["tok_rec"], :]
        p_d1 = P_all[:, EXPERT_IDX["dmh_uni"], :]
        p_db = P_all[:, EXPERT_IDX["dmh_bi"], :]

        for fnm, ff in fit_items:
            w_cols, reg_id = ff.regime_weights_cols_and_ids(M_all)
            p_mix = (P_all[:, ff.cols, :] * w_cols.unsqueeze(-1)).sum(dim=1)
            if ff.mpoe_weights is not None:
                L_4 = _mpoe_log4(
                    p_mix,
                    P_all[:, EXPERT_IDX["flow_soft"], :],
                    p_tr,
                    P_all[:, EXPERT_IDX["arc_all"], :],
                    uni_b,
                    ff.mpoe_eps,
                )
                p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1)
            ag = M_all[:, ff.agree_cols].max(dim=1).values if ff.has_agree else torch.zeros_like(r2e)

            for pol in policies:
                pm = apply_overlay_policy(
                    p_mix, ag, r2e, ag1, ag_bi, ag_base, p_tb, p_tr, p_d1, p_db, ff, pol,
                )
                acc = float(((pm.argmax(dim=-1) == tgts).float().mean() * 100.0).item())
                pt = pm.gather(1, tgts.unsqueeze(1)).squeeze(1)
                pc = pm.gather(1, comp.unsqueeze(1)).squeeze(1)
                new_gt_old = float(((pt > pc).float().mean() * 100.0).item())
                out[(fnm, pol.name)][tname] = (acc, new_gt_old)
    return out


def _keep_experts(names) -> list[int]:
    return [EXPERT_IDX[n] for n in names]


def _keep_agree(names) -> list[int]:
    return [META_IDX[n] for n in names]


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Pareto ablation: lowest post-overlay CE while maintaining 100% NIAH")
    ap.add_argument("--steps", type=int, default=1000, help="Checkpoint training steps")
    ap.add_argument("--ckpt", type=str, default=None, help="Explicit checkpoint path (optional)")
    ap.add_argument("--retrain", action="store_true", help="Force retrain checkpoint")
    ap.add_argument("--sppmi", type=str, default="data/SPPMI/sppmi_best.pt", help="Path to SPPMI cache file")
    ap.add_argument("--backends", type=str, default="base_h32_b2,h64_b2", help="Comma-separated DMH backends")
    ap.add_argument("--niah-n512", type=int, default=48, help="Number of prompts per T=512 NIAH task")
    ap.add_argument("--niah-n2048", type=int, default=32, help="Number of prompts per T=2048 NIAH task")
    ap.add_argument("--top-k", type=int, default=4, help="How many 100%%-NIAH winners to run on T=1024/T=2048/EBM")
    args = ap.parse_args()

    base_cfg = NonBPConfig()
    _, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=args.steps, sppmi_cache_path=args.sppmi)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)
    ckpt_path = args.ckpt or f"out/nonbp_trained_B{cfg.batch_size}_{cfg.max_iters}.pt"

    m, _ = _load_or_train_backbone(
        cfg, sppmi_uv, ckpt_path=ckpt_path, force_retrain=args.retrain,
        label=f"nonbp_B{cfg.batch_size}_{cfg.max_iters}", model_cls=TunedNonBPLM,
    )
    assert isinstance(m, TunedNonBPLM)

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb1024 = utils.get_get_batch(1024, 8, cfg.dataset, cfg.device)
    gb2048 = utils.get_get_batch(2048, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(12)]
    utils.seed_all(cfg.seed + 102); val1024 = [gb1024("val", 1024) for _ in range(8)]
    utils.seed_all(cfg.seed + 901)
    n20_batches = max(2, (args.niah_n2048 + 7) // 8)
    rows2048 = torch.cat([gb2048("val", 2048)[0] for _ in range(n20_batches)], dim=0)[: args.niah_n2048]
    rows512 = torch.cat([vx for vx, _ in val512[: max(3, (args.niah_n512 + 15) // 16)]], dim=0)[: args.niah_n512]

    all_cols = list(range(len(EXPERT_NAMES)))
    ag_all = _keep_agree(("agree_1_ctx", "agree_bi_ctx", "agree_1_base"))
    lean6_cols = _keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "tok_base", "tok_rec"))

    tasks_512 = (
        ("1t@10%", 0.10, False, False, False, rows512.shape[0]),
        ("1t@50%", 0.50, False, False, False, rows512.shape[0]),
        ("2t@10%", 0.10, True, False, False, rows512.shape[0]),
        ("2t@50%", 0.50, True, False, False, rows512.shape[0]),
        ("OW", 0.75, True, True, False, rows512.shape[0]),
        ("Rare2t", 0.10, True, False, True, rows512.shape[0]),
    )
    tasks_2048 = (
        ("1t@10%", 0.10, False, False, False, rows2048.shape[0]),
        ("1t@50%", 0.50, False, False, False, rows2048.shape[0]),
        ("2t@10%", 0.10, True, False, False, rows2048.shape[0]),
        ("OW", 0.75, True, True, False, rows2048.shape[0]),
    )

    backend_names = [b.strip() for b in args.backends.split(",") if b.strip()]
    for b_nm in backend_names:
        if b_nm not in BACKEND_CATALOG:
            raise ValueError(f"Unknown backend {b_nm!r}; available: {list(BACKEND_CATALOG.keys())}")

    policy_map = {p.name: p for p in OVERLAY_POLICIES}
    records = []
    fit_cache: dict[tuple[str, str], dict] = {}

    for b_nm in backend_names:
        spec = BACKEND_CATALOG[b_nm]
        m.set_backend(spec)
        t0 = _time.perf_counter()
        print(
            f"\n[BACKEND {spec.name}] heads={spec.dmh_heads} beta_div={spec.dmh_beta_div} prior_lam={spec.dmh_prior_lam}",
            flush=True,
        )
        Pc5, Mc5 = m.collect_all(calib512)
        Pv5, Mv5 = m.collect_all(val512)

        fits_b = {
            "full": fit_regime_em(Pc5, Mc5, Pv5, Mv5, cols=all_cols, agree_meta_cols=ag_all),
            "lean_6h": fit_regime_em(Pc5, Mc5, Pv5, Mv5, cols=lean6_cols, agree_meta_cols=ag_all),
        }
        fits_b["full+mpoe"] = fit_mpoe(m, calib512, val512, fits_b["full"])
        fits_b["lean_6h+mpoe"] = fit_mpoe(m, calib512, val512, fits_b["lean_6h"])
        for fnm, fr in fits_b.items():
            fit_cache[(b_nm, fnm)] = fr

        print(
            f"  [Pre-overlay CE ({_time.perf_counter()-t0:.1f}s)] "
            + " | ".join(f"{fnm}={fits_b[fnm]['val_ce']:.4f}" for fnm in ("full", "lean_6h", "full+mpoe", "lean_6h+mpoe")),
            flush=True,
        )

        ce_grid = eval_post_overlay_ce(m, val512, fits_b, OVERLAY_POLICIES)
        niah_grid = eval_niah_grid(m, rows512, fits_b, OVERLAY_POLICIES, tasks_512, seed_base=cfg.seed + 801)

        for fnm in ("full", "lean_6h", "full+mpoe", "lean_6h+mpoe"):
            for pol in OVERLAY_POLICIES:
                ce_m = ce_grid[(fnm, pol.name)]
                ni = niah_grid[(fnm, pol.name)]
                min_niah = min(ni[tn][0] for tn, *_ in tasks_512)
                records.append({
                    "backend": b_nm,
                    "fit": fnm,
                    "policy": pol.name,
                    "val_ce": ce_m["val_ce"],
                    "gen": ce_m["gen"],
                    "b_256_511": ce_m["b_256_511"],
                    "min_niah": min_niah,
                    "niah": ni,
                })

    records.sort(key=lambda r: r["val_ce"])
    base_orig = next((r for r in records if r["backend"] == backend_names[0] and r["fit"] == "full+mpoe" and r["policy"] == "orig"), records[0])
    winners_100 = [r for r in records if r["min_niah"] >= 99.99]

    print(f"\n[PARETO @ T=512 | NIAH N={rows512.shape[0]}] Sorted by true post-overlay val_ce")
    print(
        f"{'Flag':<6} | {'Backend':<13} | {'Fit':<12} | {'Policy':<17} | {'val_ce (Δorig)':>16} | {'gen@511':>7} | "
        f"{'1t@10':>6} | {'1t@50':>6} | {'2t@10':>6} | {'2t@50':>6} | {'OW':>6} | {'Rare':>6}"
    )
    print("-" * 134)

    to_show = list(records[:20])
    for w in winners_100[:12]:
        if id(w) not in {id(x) for x in to_show}:
            to_show.append(w)
    if id(base_orig) not in {id(x) for x in to_show}:
        to_show.append(base_orig)
    to_show.sort(key=lambda r: r["val_ce"])

    shown = set()
    for r in to_show[:36]:
        k = (r["backend"], r["fit"], r["policy"])
        if k in shown:
            continue
        shown.add(k)
        flag = "100%*" if (winners_100 and r is winners_100[0]) else ("100%" if r["min_niah"] >= 99.99 else ("ORIG" if r is base_orig else ""))
        ni = r["niah"]
        d_ce = r["val_ce"] - base_orig["val_ce"]
        print(
            f"{flag:<6} | {r['backend']:<13} | {r['fit']:<12} | {r['policy']:<17} | "
            f"{r['val_ce']:7.4f} ({d_ce:+6.4f}) | {r['gen']:7.4f} | "
            f"{ni['1t@10%'][0]:5.1f}% | {ni['1t@50%'][0]:5.1f}% | {ni['2t@10%'][0]:5.1f}% | "
            f"{ni['2t@50%'][0]:5.1f}% | {ni['OW'][0]:5.1f}% | {ni['Rare2t'][0]:5.1f}%"
        )

    final_cands = []
    for c in [base_orig, records[0]] + winners_100[: args.top_k]:
        ck = (c["backend"], c["fit"], c["policy"])
        if ck not in {(x["backend"], x["fit"], x["policy"]) for x in final_cands}:
            final_cands.append(c)

    print(f"\n[ZERO-SHOT T=1024 CE, T=2048 NIAH (N={rows2048.shape[0]}), AND VAL512 CLEAN/EBM CHECK]")
    print(
        f"{'Tag':<6} | {'Backend':<13} | {'Fit':<12} | {'Policy':<17} | {'512_ce':>7} | {'1024_ce':>7} | "
        f"{'2048:1t10':>9} | {'1t50':>6} | {'2t10':>6} | {'OW':>6} | {'gen_c':>7} | {'gen_e':>7} | {'roll_c':>7}"
    )
    print("-" * 143)

    best_2048_100 = None
    for c in final_cands:
        spec = BACKEND_CATALOG[c["backend"]]
        pol = policy_map[c["policy"]]
        m.set_backend(spec)
        m.overlay_policy = pol
        fr = fit_cache[(c["backend"], c["fit"])]

        ce10 = eval_post_overlay_ce(m, val1024, {c["fit"]: fr}, (pol,))[(c["fit"], pol.name)]
        ni20 = eval_niah_grid(m, rows2048, {c["fit"]: fr}, (pol,), tasks_2048, seed_base=cfg.seed + 921)[(c["fit"], pol.name)]
        ebm_s = evaluate_ebm_vs_clean(m, val512, fr, ebm_k=4, disc=0.50)
        g_key = next(k for k in ebm_s if k.startswith("gen@"))
        r_key = next(k for k in ebm_s if k.startswith("roll@"))

        min20 = min(ni20[tn][0] for tn, *_ in tasks_2048)
        all_100 = (c["min_niah"] >= 99.99) and (min20 >= 99.99)
        if all_100 and (best_2048_100 is None or c["val_ce"] < best_2048_100["val_ce"]):
            best_2048_100 = c

        tag = "100%**" if all_100 else ("100%" if c["min_niah"] >= 99.99 else ("ORIG" if c is base_orig else "MINCE"))
        print(
            f"{tag:<6} | {c['backend']:<13} | {c['fit']:<12} | {c['policy']:<17} | "
            f"{c['val_ce']:7.4f} | {ce10['val_ce']:7.4f} | "
            f"{ni20['1t@10%'][0]:8.1f}% | {ni20['1t@50%'][0]:5.1f}% | {ni20['2t@10%'][0]:5.1f}% | {ni20['OW'][0]:5.1f}% | "
            f"{ebm_s[g_key]['ce_clean']:7.4f} | {ebm_s[g_key]['ce_ebm']:7.4f} | {ebm_s[r_key]['ce_clean']:7.4f}"
        )

    winner = best_2048_100 or (winners_100[0] if winners_100 else None)
    if winner:
        print(
            f"\n[BEST 100%-NIAH CONFIG] backend={winner['backend']} ({BACKEND_CATALOG[winner['backend']]}) | "
            f"fit={winner['fit']} | policy={winner['policy']} ({policy_map[winner['policy']]}) | "
            f"val_ce={winner['val_ce']:.4f} (Δ vs orig={winner['val_ce'] - base_orig['val_ce']:+.4f})"
        )


if __name__ == "__main__":
    main()