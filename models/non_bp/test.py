# models/non_bp/test_ideas.py
import argparse
from dataclasses import replace
import time as _time
import tiktoken
import torch
import torch.nn.functional as F

import parts.utils as utils
from models.non_bp.archelpers import arc_prefill_states, arc_step_views, extract_multi_views
from models.non_bp.infer import (
    DEFAULT_AGREE_COLS,
    EXPERT_IDX,
    EXPERT_NAMES,
    META_IDX,
    FastDecodeState,
    FastEvalCache,
    FastFitTable,
    NonBPConfig,
    NonBPLM,
    _agree_triple,
    _arc_predict_with_poe,
    _build_meta_c,
    _doc_decay_weights,
    _eval_flow_params,
    _get_fast_fit_table,
    _krein_query,
    _mpoe_eps_float,
    _mpoe_log4,
    _solve_nnqp,
    _summarize_nll_metrics,
    _tok_rep_params,
    eval_mpoe,
    fit_mpoe,
    fit_regime_em,
    generate_text,
    load_or_build_sppmi,
    load_or_train_nonbp_model,
)


def _keep_experts(names) -> list[int]:
    return [EXPERT_IDX[n] for n in names]


def _without_experts(names) -> list[int]:
    drop = set(names)
    return [i for i, n in enumerate(EXPERT_NAMES) if n not in drop]


def _keep_agree(names) -> list[int]:
    return [META_IDX[n] for n in names]


# ---------------------------------------------------------------------------
# 1. Per-slot _apply_mem_overlay fix + overlay CE diagnostic
# ---------------------------------------------------------------------------
def apply_mem_overlay_perslot(
    p_mix: torch.Tensor,
    hit: torch.Tensor,
    ag: torch.Tensor,
    ag1_h: torch.Tensor,
    ag_bi_h: torch.Tensor,
    ag_base_h: torch.Tensor,
    p_tok_base_h: torch.Tensor,
    p_tok_rec_h: torch.Tensor,
    p_dmh32_h: torch.Tensor,
    p_dmh64_h: torch.Tensor,
    ff: FastFitTable,
) -> torch.Tensor:
    ag1_h = ag1_h.unsqueeze(1)
    ag_bi_h = ag_bi_h.unsqueeze(1)
    ag_base_h = ag_base_h.unsqueeze(1)

    if ff.has_base:
        term1 = (p_tok_base_h, (ag_base_h >= 0.50).float())
    elif ff.has_d32:
        term1 = (p_dmh32_h, (torch.max(ag1_h, ag_base_h) >= 0.50).float())
    else:
        term1 = (p_tok_base_h, 0.0)

    if ff.has_rec:
        term2 = (p_tok_rec_h, (torch.max(ag1_h, ag_bi_h) >= 0.50).float())
    elif ff.has_d64:
        term2 = (p_dmh64_h, (ag_bi_h >= 0.50).float())
    else:
        term2 = (p_tok_rec_h, 0.0)

    terms = (term1, term2)
    ws = [(p ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6) * g for p, g in terms]
    w_tot = sum(ws)
    valid_overlay = w_tot.squeeze(1) > 1e-5
    if not valid_overlay.any():
        return p_mix

    w_norm = w_tot[valid_overlay]
    m_mem = sum((w[valid_overlay] / w_norm) * p[valid_overlay] for w, (p, _) in zip(ws, terms))
    tau = 1.0 / float(p_mix.shape[-1])
    hit_sub = hit.clone()
    hit_sub[hit] = valid_overlay
    hit_idx = hit_sub.nonzero(as_tuple=True)[0]
    y_mem = m_mem.argmax(dim=-1)
    p_sub = p_mix[hit_idx]
    p_top2 = p_sub.topk(2, dim=-1).values
    p_mix_y = p_sub.gather(1, y_mem.unsqueeze(1)).squeeze(1)
    m_other = torch.where(y_mem != p_sub.argmax(dim=-1), p_top2[:, 0], p_top2[:, 1])

    kappa = 3.0
    need = (kappa * m_other + tau) > p_mix_y
    if not need.any():
        return p_mix
    hit_idx = hit_idx[need]
    m_mem = m_mem[need]
    p_mix_y = p_mix_y[need]
    m_other = m_other[need]

    top2 = m_mem.topk(2, dim=-1).values
    delta_mem = top2[:, 0] - top2[:, 1]
    delta_mix = (m_other - p_mix_y).clamp(min=0.0)
    keep = delta_mem >= 0.5 * (delta_mix + 3.0 * tau)
    if not keep.any():
        return p_mix
    hit_idx = hit_idx[keep]
    m_mem = m_mem[keep]
    top2 = top2[keep]
    delta_mem = delta_mem[keep]
    p_mix_y = p_mix_y[keep]
    m_other = m_other[keep]
    delta_mix = delta_mix[keep]

    g_1 = (delta_mix + tau) / (delta_mix + delta_mem)
    delta_mem_k = top2[:, 0] - kappa * top2[:, 1]
    delta_mix_k = (kappa * m_other - p_mix_y).clamp(min=0.0)
    g_k = ((delta_mix_k + tau) / (delta_mix_k + delta_mem_k.clamp(min=tau))).clamp(max=2.0 / 3.0)
    g_floor = torch.where(delta_mem_k > tau, torch.maximum(g_1, g_k), g_1).clamp(max=1.0).unsqueeze(1)
    p_mix = p_mix.clone()
    p_mix[hit_idx] = (1.0 - g_floor) * p_mix[hit_idx] + g_floor * m_mem
    return p_mix


@torch.no_grad()
def eval_niah_with_overlay(
    m: NonBPLM,
    val_rows: torch.Tensor,
    fits: dict,
    depth_ratio: float,
    overlay_fn,
    contextual: bool = False,
    overwrite: bool = False,
    rare_only: bool = False,
):
    import models.non_bp.infer as infer_mod

    orig_fn = infer_mod._apply_mem_overlay
    infer_mod._apply_mem_overlay = overlay_fn
    try:
        return infer_mod.evaluate_real_niah(
            m, val_rows, fits, depth_ratio, contextual=contextual, overwrite=overwrite, rare_only=rare_only
        )
    finally:
        infer_mod._apply_mem_overlay = orig_fn


@torch.no_grad()
def eval_ce_overlay_impact(m: NonBPLM, val_batches, fit_res: dict, overlay_fn, chunk: int = 256) -> dict:
    fc = m._get_eval_cache()
    ff = _get_fast_fit_table(fit_res, m.dev)
    ag_cols_local = [c - META_IDX["agree_1_ctx"] for c in ff.agree_cols]
    suite, boost = fc.arc_suite, fc.boost_suite
    has_mpoe = ff.mpoe_weights is not None
    eps_fls = ff.mpoe_eps if has_mpoe else None

    nll_raw_l, nll_ov_l, pos_l = [], [], []
    n_tot, n_hit, n_mod = 0, 0, 0

    for vx, vy in val_batches:
        (
            B, T, A_base, A_ctx, A_soft, W_doc, next_tok,
            ret1, retbi, fl_f, vy_f, pos_t,
            vf_arc, fd, pvs, end_all, seq_all, r2e_all,
        ) = m._prep_batch_ctx(fc, vx, vy)
        N = vy_f.numel()

        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            idx_pos = torch.arange(s, e, device=m.dev)
            b_ix, t_ix = idx_pos // T, idx_pos % T
            nxt_c = next_tok[b_ix]

            p_d1 = m._dmh_probs(ret1[s:e], fc.E_val_t_bf, fc.b_tok_bf)
            p_dbi = m._dmh_probs(retbi[s:e], fc.E_val_t_bf, fc.b_tok_bf)
            A_c_sub, A_b_sub = A_ctx[b_ix, t_ix], A_base[b_ix, t_ix]
            ag_sel = _agree_triple(A_c_sub, A_b_sub, p_d1, p_dbi, nxt_c)

            end_s, seq_s, r2e_s = end_all[s:e], seq_all[s:e], r2e_all[s:e]
            ag = ag_sel[:, ag_cols_local].max(dim=1).values if ff.has_agree else torch.zeros_like(end_s)
            masks = ff.masks_from_cols(end_s, seq_s, r2e_s, ag)
            reg_id, W = masks.argmax(dim=1), masks @ ff.W_table

            p_flow = m._flow_cluster_probs(fl_f[s:e])
            p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s, e)
            p_em, L_4 = m._combine_experts_vec(
                fc, W, p_flow, p_d1, p_dbi, p_seq, p_cls, p_skp, p_all, p_poe,
                nxt_c, A_soft[b_ix, t_ix], W_doc[t_ix], A_b_sub, A_c_sub, eps_fls=eps_fls,
            )
            if has_mpoe:
                p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1)
            else:
                p_mix = p_em

            yy_1 = vy_f[s:e].unsqueeze(1)
            nll_raw_l.append(-torch.log(p_mix.gather(1, yy_1).squeeze(1).clamp(min=1e-9)))

            p_mix_ov = p_mix
            hit = ag > 0.50
            mask_p4 = pos_t[s:e] >= 4
            n_tot += int(mask_p4.sum().item())
            n_hit += int((hit & mask_p4).sum().item())
            if hit.any():
                n_h = int(hit.sum().item())
                tok_h = nxt_c[hit]
                p_tok_base_h = torch.zeros((n_h, fc.V), device=m.dev, dtype=torch.float32)
                p_tok_base_h.scatter_add_(1, tok_h, A_b_sub[hit])
                p_tok_rec_h = torch.zeros((n_h, fc.V), device=m.dev, dtype=torch.float32)
                p_tok_rec_h.scatter_add_(1, tok_h, A_c_sub[hit])
                p_mix_ov = overlay_fn(
                    p_mix, hit, ag,
                    ag_sel[hit, 0], ag_sel[hit, 1], ag_sel[hit, 2],
                    p_tok_base_h, p_tok_rec_h, p_d1[hit], p_dbi[hit], ff,
                )
                changed = (p_mix_ov - p_mix).abs().max(dim=-1).values > 1e-7
                n_mod += int((changed & mask_p4).sum().item())

            nll_ov_l.append(-torch.log(p_mix_ov.gather(1, yy_1).squeeze(1).clamp(min=1e-9)))
            pos_l.append(pos_t[s:e])

    pos_all = torch.cat(pos_l)
    m_raw = _summarize_nll_metrics(torch.cat(nll_raw_l), pos_all)
    m_ov = _summarize_nll_metrics(torch.cat(nll_ov_l), pos_all)
    return {
        "raw": m_raw,
        "ov": m_ov,
        "hit_pct": 100.0 * n_hit / max(1, n_tot),
        "mod_pct": 100.0 * n_mod / max(1, n_tot),
    }


# ---------------------------------------------------------------------------
# 2. Exact Full-Vocab MPoE / Temperature-Only / eps_fls Sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_exact_mpoe_subset(
    m: NonBPLM,
    calib_batches,
    val_batches,
    fit_res_em: dict,
    channels: tuple[int, ...] = (0, 1, 2, 3),
    eps_fls: float = 0.9375,
    per_regime: bool = True,
    n_passes: int = 2,
    chunk_size: int = 256,
) -> dict:
    """
    Exact full-vocab Newton fit on a chosen subset of _mpoe_log4 channels:
      0=p_em, 1=p_fls_sm, 2=p_tok_rec_sm, 3=p_all_cones_sm
    """
    dev = m.dev
    ff = _get_fast_fit_table(fit_res_em, dev)
    n_reg = ff.W_table.shape[0]
    K = len(channels)
    ch_t = torch.tensor(channels, device=dev, dtype=torch.long)

    w0 = torch.zeros((K,), device=dev, dtype=torch.float64)
    w0[0] = 1.0  # channel 0 must be p_em
    W_fit = w0.unsqueeze(0).expand(n_reg, -1).clone()
    w_glob = w0.clone()

    for n_pass in range(n_passes):
        N_r = torch.zeros((n_reg,), device=dev, dtype=torch.int64)
        G_r = torch.zeros((n_reg, K), device=dev, dtype=torch.float64)
        H_r = torch.zeros((n_reg, K, K), device=dev, dtype=torch.float64)

        for L_4, vy_c, reg_id, pos_c in m.stream_em_and_poe_chunks(
            calib_batches, fit_res_em, eps_fls=eps_fls, chunk=chunk_size
        ):
            mask = pos_c >= 4
            if not mask.any():
                continue
            L_m = L_4[ch_t][:, mask, :]  # (K, M, V)
            vy_m = vy_c[mask]
            reg_m = reg_id[mask]
            M = vy_m.numel()

            N_r.index_add_(0, reg_m, torch.ones_like(reg_m, dtype=torch.int64))
            w_tok = W_fit[reg_m].float()  # (M, K)
            logits = (w_tok.T.unsqueeze(-1) * L_m).sum(dim=0)  # (M, V)
            p_s = F.softmax(logits, dim=-1, dtype=torch.float32)

            ar_m = torch.arange(M, device=dev)
            L_vy = L_m[:, ar_m, vy_m].T  # (M, K)
            Lp = L_m * p_s.unsqueeze(0)  # (K, M, V)
            mu = Lp.sum(dim=-1).T  # (M, K)
            H_tok = torch.bmm(Lp.permute(1, 0, 2), L_m.permute(1, 2, 0)) - mu.unsqueeze(2) * mu.unsqueeze(1)

            G_r.index_add_(0, reg_m, (mu - L_vy).double())
            H_r.index_add_(0, reg_m, H_tok.double())

        N_tot = max(1, int(N_r.sum().item()))
        w_glob = _solve_nnqp(H_r.sum(dim=0) / float(N_tot), G_r.sum(dim=0) / float(N_tot), w_glob, iters=250)
        if not per_regime:
            W_fit = w_glob.unsqueeze(0).expand(n_reg, -1).clone()
        else:
            W_new = torch.empty_like(W_fit)
            for r in range(n_reg):
                n_c = float(N_r[r].item())
                if n_c <= float(K):
                    W_new[r] = w_glob
                    continue
                g_bar, H_bar = G_r[r] / n_c, H_r[r] / n_c
                w_cur = W_fit[r]
                w_mle = _solve_nnqp(H_bar, g_bar, w_cur, iters=250)
                dw_g, dw_m = w_glob - w_cur, w_mle - w_cur
                q_glob = float((dw_g @ g_bar + 0.5 * (dw_g @ H_bar @ dw_g)).item())
                q_mle = float((dw_m @ g_bar + 0.5 * (dw_m @ H_bar @ dw_m)).item())
                noise = float(K) / (2.0 * n_c)
                signal = max(0.0, max(0.0, q_glob - q_mle) - noise)
                lam = (signal / (signal + noise)) if signal > 0.0 else 0.0
                W_new[r] = lam * w_mle + (1.0 - lam) * w_glob
            W_fit = W_new

    W_full = torch.zeros((n_reg, 4), device=dev, dtype=torch.float32)
    W_full[:, ch_t] = W_fit.float()
    res = eval_mpoe(
        m,
        val_batches,
        fit_res_em,
        {"mpoe_weights": W_full.cpu().tolist(), "mpoe_eps": eps_fls},
        chunk_size=chunk_size,
    )
    res["w_mean4"] = W_full.mean(dim=0).cpu().tolist()
    return res


# ---------------------------------------------------------------------------
# 3. Per-stage decode profiler + lean fast decoder
# ---------------------------------------------------------------------------
def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def profile_decode_step(m: NonBPLM, fit_res: dict, prompt_ids: list[int], n_steps: int = 16):
    dev, fc = m.dev, m._get_eval_cache()
    ff = _get_fast_fit_table(fit_res, dev)
    prompt_t = torch.tensor(prompt_ids, device=dev, dtype=torch.long).unsqueeze(0)
    st = m._fast_prefill_state(fc, ff, prompt_t)

    # Warmup 2 steps
    for _ in range(2):
        tok_t = st.p_mix[0].argmax().view(1)
        st = m._fast_step_state(fc, ff, st, tok_t)

    timings = {
        "dmh": 0.0,
        "flow": 0.0,
        "arc_views_feats": 0.0,
        "boost_hidden": 0.0,
        "vocab_proj": 0.0,
        "tok_attn_hist": 0.0,
        "combine_overlay": 0.0,
    }

    for _ in range(n_steps):
        tok_new = st.p_mix[0].argmax().view(1)
        B = 1
        _sync(dev); t0 = _time.perf_counter()

        # 1. DMH
        decay1, decay_bi = m._dmh_decay(st.t_cur, False), m._dmh_decay(st.t_cur, True)
        V_next = fc.E_val_dmh[tok_new]
        S_h1 = st.S_1_base[0, st.hid_last_1]
        pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
        S_1_upd = m._dmh_update(S_h1, st.k_last_1, pred1, V_next, st.beta_last_1, decay1)
        S_hbi = st.S_bi_base[0, st.hid_last_bi]
        pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
        S_bi_upd = m._dmh_update(S_hbi, st.k_last_bi, pred_bi, V_next, st.beta_last_bi, decay_bi)
        h_new_1 = m._dmh_head_id(tok_new, None, m.cfg.dmh_heads, False)
        h_new_bi = m._dmh_head_id(tok_new, st.w1, m.cfg.dmh_bi_heads, True)
        b_ar = torch.arange(B, device=dev)
        st.S_1_base[b_ar, st.hid_last_1], st.S_bi_base[b_ar, st.hid_last_bi] = S_1_upd, S_bi_upd
        S_read_1, S_read_bi = st.S_1_base[b_ar, h_new_1], st.S_bi_base[b_ar, h_new_bi]
        k_new_1 = m.E_rand[tok_new]
        rt1 = torch.bmm(S_read_1, k_new_1.unsqueeze(-1)).squeeze(-1)
        p_d1 = m._dmh_probs(rt1, fc.E_val_t_bf, fc.b_tok_bf)
        k_new_bi = m._dmh_bigram_key(tok_new, st.w1)
        rtbi = torch.bmm(S_read_bi, k_new_bi.unsqueeze(-1)).squeeze(-1)
        p_dbi = m._dmh_probs(rtbi, fc.E_val_t_bf, fc.b_tok_bf)
        _sync(dev); t1 = _time.perf_counter()
        timings["dmh"] += t1 - t0

        # 2. Flow
        e_new, s_new, zf_new, vf_new, fl_new, hub_acc_new = m._step_flow(
            fc, st.s_prev, st.zf_prev, st.vf_prev, st.hub_acc, st.e_last, tok_new, update_hub=True
        )
        _sync(dev); t2 = _time.perf_counter()
        timings["flow"] += t2 - t1

        # 3. Arc views + make_batch_feats
        b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)
        vf_arc_step, h_raw_step, hs_raw_step, ds_ema_step, s_arc_step = arc_step_views(
            m, st.arc_h_raw, st.arc_hs_raw, st.arc_ds_ema, st.arc_s, st.e_last, tok_new, b_new
        )
        fd = fc.arc_suite.make_batch_feats(vf_arc_step)
        _sync(dev); t3 = _time.perf_counter()
        timings["arc_views_feats"] += t3 - t2

        # 4. Boost hidden
        h_cones = [fc.arc_suite.hidden_for(nm, fd, 0, B) for nm in fc.arc_suite.active_names]
        h_all = fc.arc_suite.all_w[0] * h_cones[0]
        for i in range(1, len(h_cones)):
            h_all = h_all + fc.arc_suite.all_w[i] * h_cones[i]
        pvs = fc.boost_suite.prep_views(vf_arc_step) if fc.boost_suite is not None else None
        h_poe = fc.boost_suite.hidden_from_parts(h_cones, vf_arc_step, 0, B, pvs=pvs) if fc.boost_suite is not None else h_all
        _sync(dev); t4 = _time.perf_counter()
        timings["boost_hidden"] += t4 - t3

        # 5. Vocab projections (5 arc/poe + flow)
        U_t_bf = fc.arc_suite.basis.U_c_bf.T
        log_pi = fc.arc_suite.basis.log_pi_f.unsqueeze(0)
        p_seq = F.softmax((h_cones[1].bfloat16() @ U_t_bf).float() + log_pi, dim=-1)
        p_cls = F.softmax((h_cones[2].bfloat16() @ U_t_bf).float() + log_pi, dim=-1)
        p_skp = F.softmax((h_cones[3].bfloat16() @ U_t_bf).float() + log_pi, dim=-1)
        p_all = F.softmax((h_all.bfloat16() @ U_t_bf).float() + log_pi, dim=-1)
        p_poe = F.softmax((h_poe.bfloat16() @ U_t_bf).float() + log_pi, dim=-1)
        p_flow = m._flow_cluster_probs(fl_new)
        _sync(dev); t5 = _time.perf_counter()
        timings["vocab_proj"] += t5 - t4

        # 6. Token attention + history cat
        g_fl_hist = torch.cat([st.g_fl_hist, st.fl_curr.unsqueeze(1)], dim=1)
        g_rep_base_hist = torch.cat([st.g_rep_base_hist, st.rep_base_curr.unsqueeze(1)], dim=1)
        g_rep_ctx_hist = torch.cat([st.g_rep_ctx_hist, st.rep_ctx_curr.unsqueeze(1)], dim=1)
        g_tok_next_hist = torch.cat([st.g_tok_next_hist, tok_new.unsqueeze(1)], dim=1)
        t_new = st.t_cur + 1
        rep_base_curr, rep_ctx_curr, temp_b, temp_c, m_alibi = m._build_tok_reps(e_new, st.e_last, fl_new, t_new)
        tau_soft, doc_decay = _eval_flow_params(fl_new.shape[-1], t_new)
        j_ramp = m_alibi * (torch.arange(t_new - 1, device=dev, dtype=torch.float32) / max(1.0, float(t_new - 1))).unsqueeze(0)
        sim_fl = torch.cat([_krein_query(fl_new, st.p_fl_T), _krein_query(fl_new, g_fl_hist[0].T)], dim=-1)
        sim_b = torch.cat([rep_base_curr @ st.p_rep_base_T, rep_base_curr @ g_rep_base_hist[0].T], dim=-1)
        sim_c = torch.cat([rep_ctx_curr @ st.p_rep_ctx_T, rep_ctx_curr @ g_rep_ctx_hist[0].T], dim=-1) + j_ramp
        tok_next_hist = torch.cat([st.p_tok_next, g_tok_next_hist], dim=1)
        A_soft = F.softmax(sim_fl / tau_soft, dim=-1)
        A_base = F.softmax(sim_b / temp_b, dim=-1)
        A_ctx = F.softmax(sim_c / temp_c, dim=-1)
        w_doc = _doc_decay_weights(doc_decay, t_new, B, dev)
        _sync(dev); t6 = _time.perf_counter()
        timings["tok_attn_hist"] += t6 - t5

        # 7. Combine + overlay
        end_sc = fd["Cone_End"]["top1_sc"]
        seq_sc = fd["Cone_Seq"]["top1_sc"]
        r2e_sc = fc.boost_suite.r2e_score(pvs) if pvs is not None else torch.zeros_like(end_sc)
        meta_c = _build_meta_c(dev, B, float(t_new - 1), end_sc, seq_sc, r2e_sc, A_ctx, A_base, p_d1, p_dbi, tok_next_hist)
        W_all, reg_id = ff.regime_weights_and_ids(meta_c)
        eps_fls = ff.mpoe_eps if ff.mpoe_weights is not None else None
        p_mix, L_4 = m._combine_experts_vec(
            fc, W_all, p_flow, p_d1, p_dbi, p_seq, p_cls, p_skp, p_all, p_poe,
            tok_next_hist, A_soft, w_doc, A_base, A_ctx, eps_fls=eps_fls,
        )
        if ff.mpoe_weights is not None:
            p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1)
        ag = meta_c[:, ff.agree_cols].max(dim=1).values if ff.has_agree else torch.zeros_like(end_sc)
        hit = ag > 0.50
        if hit.any():
            tok_h = tok_next_hist[hit]
            p_tok_base_h = torch.zeros((1, fc.V), device=dev, dtype=torch.float32).scatter_add_(1, tok_h, A_base[hit])
            p_tok_rec_h = torch.zeros((1, fc.V), device=dev, dtype=torch.float32).scatter_add_(1, tok_h, A_ctx[hit])
            p_mix = apply_mem_overlay_perslot(
                p_mix, hit, ag, meta_c[hit, META_IDX["agree_1_ctx"]], meta_c[hit, META_IDX["agree_bi_ctx"]],
                meta_c[hit, META_IDX["agree_1_base"]], p_tok_base_h, p_tok_rec_h, p_d1[hit], p_dbi[hit], ff,
            )
        _sync(dev); t7 = _time.perf_counter()
        timings["combine_overlay"] += t7 - t6

        st = FastDecodeState(
            t_cur=t_new, s_prev=s_new, zf_prev=zf_new, vf_prev=vf_new, hub_acc=hub_acc_new, e_last=e_new, w1=tok_new,
            p_fl_T=st.p_fl_T, p_rep_base_T=st.p_rep_base_T, p_rep_ctx_T=st.p_rep_ctx_T, p_tok_next=st.p_tok_next,
            g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist, g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
            fl_curr=fl_new, rep_base_curr=rep_base_curr, rep_ctx_curr=rep_ctx_curr,
            S_1_base=st.S_1_base, S_bi_base=st.S_bi_base, k_last_1=k_new_1, hid_last_1=h_new_1, beta_last_1=b_new,
            k_last_bi=k_new_bi, hid_last_bi=h_new_bi, beta_last_bi=b_new,
            arc_h_raw=h_raw_step, arc_hs_raw=hs_raw_step, arc_ds_ema=ds_ema_step, arc_s=s_arc_step,
            p_mix=p_mix, meta_c=meta_c,
        )

    tot = sum(timings.values())
    print(f"  [PROFILE {n_steps} steps @ T={len(prompt_ids)}] total={1000.0*tot/n_steps:.2f} ms/tok")
    for k, v in timings.items():
        print(f"    {k:<18}: {1000.0*v/n_steps:6.2f} ms/tok ({100.0*v/max(1e-9, tot):5.1f}%)")


class LeanFastDecoder:
    """Skips zero-weight vocab projections/expert additions and pre-allocates generated history buffers."""

    def __init__(self, m: NonBPLM, fit_res: dict, max_gen: int = 128):
        self.m = m
        self.dev = m.dev
        self.fc = m._get_eval_cache()
        self.ff = _get_fast_fit_table(fit_res, self.dev)
        self.max_gen = max_gen

        cols_set = set(self.ff.cols)
        has_mpoe = self.ff.mpoe_weights is not None
        mpoe_nonzero = (self.ff.mpoe_weights.abs().max(dim=0).values > 0).tolist() if has_mpoe else [False] * 4

        self.need_flow = EXPERT_IDX["flow"] in cols_set
        self.need_d1_em = EXPERT_IDX["dmh_uni"] in cols_set
        self.need_dbi_em = EXPERT_IDX["dmh_bi"] in cols_set
        self.need_seq = EXPERT_IDX["arc_seq"] in cols_set
        self.need_cls = EXPERT_IDX["arc_class"] in cols_set
        self.need_skp = EXPERT_IDX["arc_skip"] in cols_set
        self.need_all = (EXPERT_IDX["arc_all"] in cols_set) or (has_mpoe and mpoe_nonzero[3])
        self.need_poe = EXPERT_IDX["poe_final"] in cols_set
        self.need_fls_em = EXPERT_IDX["flow_soft"] in cols_set
        self.need_doc_em = EXPERT_IDX["doc_uni"] in cols_set
        self.need_base_em = EXPERT_IDX["tok_base"] in cols_set
        self.need_rec_em = EXPERT_IDX["tok_rec"] in cols_set
        self.has_mpoe = has_mpoe
        self.mpoe_nonzero = mpoe_nonzero

    @torch.no_grad()
    def _eval_step(
        self,
        p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
        g_fl_buf, g_base_buf, g_ctx_buf, g_tok_buf, g_len: int,
        e_curr, fl_curr, e_prev, p_d1, p_dbi, vf_arc, T_cur: int,
    ):
        m, fc, ff, dev = self.m, self.fc, self.ff, self.dev
        V = fc.V
        rep_base_curr, rep_ctx_curr, temp_b, temp_c, m_alibi = m._build_tok_reps(e_curr, e_prev, fl_curr, T_cur)
        tau_soft, doc_decay = _eval_flow_params(fl_curr.shape[-1], T_cur)
        j_ramp = m_alibi * (torch.arange(T_cur - 1, device=dev, dtype=torch.float32) / max(1.0, float(T_cur - 1))).unsqueeze(0)

        sim_fl_p = _krein_query(fl_curr, p_fl_T)
        sim_b_p, sim_c_p = rep_base_curr @ p_rep_base_T, rep_ctx_curr @ p_rep_ctx_T
        if g_len > 0:
            sim_fl = torch.cat([sim_fl_p, _krein_query(fl_curr, g_fl_buf[0, :g_len].T)], dim=-1)
            sim_b = torch.cat([sim_b_p, rep_base_curr @ g_base_buf[0, :g_len].T], dim=-1)
            sim_c = torch.cat([sim_c_p, rep_ctx_curr @ g_ctx_buf[0, :g_len].T], dim=-1) + j_ramp
            tok_next_hist = torch.cat([p_tok_next, g_tok_buf[:, :g_len]], dim=1)
        else:
            sim_fl, sim_b, sim_c = sim_fl_p, sim_b_p, sim_c_p + j_ramp
            tok_next_hist = p_tok_next

        A_soft = F.softmax(sim_fl / tau_soft, dim=-1)
        A_base, A_ctx = F.softmax(sim_b / temp_b, dim=-1), F.softmax(sim_c / temp_c, dim=-1)
        w_doc = _doc_decay_weights(doc_decay, T_cur, 1, dev)

        suite, boost = fc.arc_suite, fc.boost_suite
        fd = suite.make_batch_feats(vf_arc)
        pvs = boost.prep_views(vf_arc) if boost is not None else None
        h_cones = [suite.hidden_for(nm, fd, 0, 1) for nm in suite.active_names]

        U_t_bf = suite.basis.U_c_bf.T
        log_pi = suite.basis.log_pi_f.unsqueeze(0)
        _sm = lambda h: F.softmax((h.bfloat16() @ U_t_bf).float() + log_pi, dim=-1)

        if self.need_all:
            h_all = suite.all_w[0] * h_cones[0]
            for i in range(1, len(h_cones)):
                h_all = h_all + suite.all_w[i] * h_cones[i]
            p_all = _sm(h_all)
        else:
            p_all = None

        if self.need_poe:
            if boost is not None:
                p_poe = _sm(boost.hidden_from_parts(h_cones, vf_arc, 0, 1, pvs=pvs))
            elif p_all is not None:
                p_poe = p_all
            else:
                h_all = suite.all_w[0] * h_cones[0]
                for i in range(1, len(h_cones)):
                    h_all = h_all + suite.all_w[i] * h_cones[i]
                p_poe = _sm(h_all)
        else:
            p_poe = None

        p_seq = _sm(h_cones[1]) if self.need_seq else None
        p_cls = _sm(h_cones[2]) if self.need_cls else None
        p_skp = _sm(h_cones[3]) if self.need_skp else None
        p_flow = m._flow_cluster_probs(fl_curr) if self.need_flow else None

        end_sc = fd["Cone_End"]["top1_sc"]
        seq_sc = fd["Cone_Seq"]["top1_sc"]
        r2e_sc = boost.r2e_score(pvs) if pvs is not None else torch.zeros_like(end_sc)
        meta_c = _build_meta_c(dev, 1, float(T_cur - 1), end_sc, seq_sc, r2e_sc, A_ctx, A_base, p_d1, p_dbi, tok_next_hist)
        W, reg_id = ff.regime_weights_and_ids(meta_c)

        p_em = torch.zeros((1, V), device=dev, dtype=torch.float32)
        if p_poe is not None:
            p_em.add_(W[:, EXPERT_IDX["poe_final"]].unsqueeze(1) * p_poe)
        if p_flow is not None:
            p_em.add_(W[:, EXPERT_IDX["flow"]].unsqueeze(1) * p_flow)
        if self.need_d1_em:
            p_em.add_(W[:, EXPERT_IDX["dmh_uni"]].unsqueeze(1) * p_d1)
        if self.need_dbi_em:
            p_em.add_(W[:, EXPERT_IDX["dmh_bi"]].unsqueeze(1) * p_dbi)
        if p_seq is not None:
            p_em.add_(W[:, EXPERT_IDX["arc_seq"]].unsqueeze(1) * p_seq)
        if p_cls is not None:
            p_em.add_(W[:, EXPERT_IDX["arc_class"]].unsqueeze(1) * p_cls)
        if p_skp is not None:
            p_em.add_(W[:, EXPERT_IDX["arc_skip"]].unsqueeze(1) * p_skp)
        if (EXPERT_IDX["arc_all"] in ff.cols) and p_all is not None:
            p_em.add_(W[:, EXPERT_IDX["arc_all"]].unsqueeze(1) * p_all)

        scat_w = None
        for flag, col_nm, mat in (
            (self.need_fls_em, "flow_soft", A_soft),
            (self.need_doc_em, "doc_uni", w_doc),
            (self.need_base_em, "tok_base", A_base),
            (self.need_rec_em, "tok_rec", A_ctx),
        ):
            if flag:
                term = W[:, EXPERT_IDX[col_nm]].unsqueeze(1) * mat
                scat_w = term if scat_w is None else (scat_w + term)
        if scat_w is not None:
            p_em.scatter_add_(1, tok_next_hist, scat_w)

        if self.has_mpoe:
            wm = ff.mpoe_weights[reg_id]
            logits_m = wm[:, 0:1] * torch.log(p_em.clamp(min=1e-9))
            if self.mpoe_nonzero[1]:
                p_fls = torch.zeros((1, V), device=dev, dtype=torch.float32).scatter_add_(1, tok_next_hist, A_soft)
                logits_m = logits_m + wm[:, 1:2] * torch.log(((1.0 - ff.mpoe_eps) * p_fls + ff.mpoe_eps * fc.uni_p).clamp(min=1e-9))
            if self.mpoe_nonzero[2]:
                p_tr = torch.zeros((1, V), device=dev, dtype=torch.float32).scatter_add_(1, tok_next_hist, A_ctx)
                logits_m = logits_m + wm[:, 2:3] * torch.log((0.75 * p_tr + 0.25 * fc.uni_p).clamp(min=1e-9))
            if self.mpoe_nonzero[3] and p_all is not None:
                logits_m = logits_m + wm[:, 3:4] * torch.log((0.98 * p_all + 0.02 * fc.uni_p).clamp(min=1e-9))
            p_mix = F.softmax(logits_m, dim=-1)
        else:
            p_mix = p_em

        ag = meta_c[:, ff.agree_cols].max(dim=1).values if ff.has_agree else torch.zeros_like(end_sc)
        hit = ag > 0.50
        if hit.any():
            tok_h = tok_next_hist[hit]
            p_tok_base_h = torch.zeros((1, V), device=dev, dtype=torch.float32).scatter_add_(1, tok_h, A_base[hit])
            p_tok_rec_h = torch.zeros((1, V), device=dev, dtype=torch.float32).scatter_add_(1, tok_h, A_ctx[hit])
            p_mix = apply_mem_overlay_perslot(
                p_mix, hit, ag, meta_c[hit, META_IDX["agree_1_ctx"]], meta_c[hit, META_IDX["agree_bi_ctx"]],
                meta_c[hit, META_IDX["agree_1_base"]], p_tok_base_h, p_tok_rec_h, p_d1[hit], p_dbi[hit], ff,
            )
        return p_mix, meta_c, rep_base_curr, rep_ctx_curr

    @torch.no_grad()
    def prefill(self, vx: torch.Tensor):
        m, fc = self.m, self.fc
        _, T = vx.shape
        _, fl, e_seq, (s_last, zf_last, vf_last, hub_acc, e_last) = m.encode_coupled_flows(vx, return_state=True)
        S_1, p_d1, k1, h1, b1 = m._fast_dmh_scan_last(fc, vx, bigram=False)
        S_bi, p_dbi, kbi, hbi, bbi = m._fast_dmh_scan_last(fc, vx, bigram=True)
        e_prev_seq = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        rep_base, rep_ctx, *_ = m._build_tok_reps(e_seq, e_prev_seq, fl, T)

        p_fl_T = fl[0, :-1].T.contiguous()
        p_rep_base_T = rep_base[0, :-1].T.contiguous()
        p_rep_ctx_T = rep_ctx[0, :-1].T.contiguous()
        p_tok_next = vx[:, 1:].clone()

        g_fl_buf = torch.empty((1, self.max_gen, fl.shape[-1]), device=self.dev, dtype=torch.float32)
        g_base_buf = torch.empty((1, self.max_gen, rep_base.shape[-1]), device=self.dev, dtype=torch.float32)
        g_ctx_buf = torch.empty((1, self.max_gen, rep_ctx.shape[-1]), device=self.dev, dtype=torch.float32)
        g_tok_buf = torch.empty((1, self.max_gen), device=self.dev, dtype=torch.long)

        vf_arc, h_raw_l, hs_raw_l, ds_ema_l, s_arc_l = arc_prefill_states(m, vx, fc.uni_p)
        p_mix, meta_c, _, _ = self._eval_step(
            p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
            g_fl_buf, g_base_buf, g_ctx_buf, g_tok_buf, 0,
            e_seq[:, -1], fl[:, -1], e_seq[:, -2], p_d1, p_dbi, vf_arc, T,
        )
        return {
            "t_cur": T, "s_prev": s_last, "zf_prev": zf_last, "vf_prev": vf_last, "hub_acc": hub_acc, "e_last": e_last,
            "w1": vx[:, -1].clone(), "p_fl_T": p_fl_T, "p_rep_base_T": p_rep_base_T, "p_rep_ctx_T": p_rep_ctx_T,
            "p_tok_next": p_tok_next, "g_fl_buf": g_fl_buf, "g_base_buf": g_base_buf, "g_ctx_buf": g_ctx_buf,
            "g_tok_buf": g_tok_buf, "g_len": 0, "fl_curr": fl[:, -1].clone(), "rep_base_curr": rep_base[:, -1].clone(),
            "rep_ctx_curr": rep_ctx[:, -1].clone(), "S_1_base": S_1, "S_bi_base": S_bi,
            "k_last_1": k1, "hid_last_1": h1, "beta_last_1": b1, "k_last_bi": kbi, "hid_last_bi": hbi, "beta_last_bi": bbi,
            "arc_h_raw": h_raw_l, "arc_hs_raw": hs_raw_l, "arc_ds_ema": ds_ema_l, "arc_s": s_arc_l,
            "p_mix": p_mix, "meta_c": meta_c,
        }

    @torch.no_grad()
    def step(self, st: dict, tok_new: torch.Tensor):
        m, fc = self.m, self.fc
        decay1, decay_bi = m._dmh_decay(st["t_cur"], False), m._dmh_decay(st["t_cur"], True)
        V_next = fc.E_val_dmh[tok_new]

        S_h1 = st["S_1_base"][0, st["hid_last_1"]]
        pred1 = torch.bmm(S_h1, st["k_last_1"].unsqueeze(-1)).squeeze(-1)
        st["S_1_base"][0, st["hid_last_1"]] = m._dmh_update(S_h1, st["k_last_1"], pred1, V_next, st["beta_last_1"], decay1)

        S_hbi = st["S_bi_base"][0, st["hid_last_bi"]]
        pred_bi = torch.bmm(S_hbi, st["k_last_bi"].unsqueeze(-1)).squeeze(-1)
        st["S_bi_base"][0, st["hid_last_bi"]] = m._dmh_update(S_hbi, st["k_last_bi"], pred_bi, V_next, st["beta_last_bi"], decay_bi)

        h_new_1 = m._dmh_head_id(tok_new, None, m.cfg.dmh_heads, False)
        h_new_bi = m._dmh_head_id(tok_new, st["w1"], m.cfg.dmh_bi_heads, True)
        S_read_1, S_read_bi = st["S_1_base"][0, h_new_1], st["S_bi_base"][0, h_new_bi]

        e_new, s_new, zf_new, vf_new, fl_new, hub_acc_new = m._step_flow(
            fc, st["s_prev"], st["zf_prev"], st["vf_prev"], st["hub_acc"], st["e_last"], tok_new, update_hub=True
        )
        k_new_1 = m.E_rand[tok_new]
        p_d1 = m._dmh_probs(torch.bmm(S_read_1, k_new_1.unsqueeze(-1)).squeeze(-1), fc.E_val_t_bf, fc.b_tok_bf)
        k_new_bi = m._dmh_bigram_key(tok_new, st["w1"])
        p_dbi = m._dmh_probs(torch.bmm(S_read_bi, k_new_bi.unsqueeze(-1)).squeeze(-1), fc.E_val_t_bf, fc.b_tok_bf)

        b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)
        vf_arc_step, h_raw_step, hs_raw_step, ds_ema_step, s_arc_step = arc_step_views(
            m, st["arc_h_raw"], st["arc_hs_raw"], st["arc_ds_ema"], st["arc_s"], st["e_last"], tok_new, b_new
        )

        gl = st["g_len"]
        st["g_fl_buf"][:, gl] = st["fl_curr"]
        st["g_base_buf"][:, gl] = st["rep_base_curr"]
        st["g_ctx_buf"][:, gl] = st["rep_ctx_curr"]
        st["g_tok_buf"][:, gl] = tok_new
        gl += 1
        t_new = st["t_cur"] + 1

        p_mix, meta_c, rep_base_curr, rep_ctx_curr = self._eval_step(
            st["p_fl_T"], st["p_rep_base_T"], st["p_rep_ctx_T"], st["p_tok_next"],
            st["g_fl_buf"], st["g_base_buf"], st["g_ctx_buf"], st["g_tok_buf"], gl,
            e_new, fl_new, st["e_last"], p_d1, p_dbi, vf_arc_step, t_new,
        )
        st.update({
            "t_cur": t_new, "s_prev": s_new, "zf_prev": zf_new, "vf_prev": vf_new, "hub_acc": hub_acc_new,
            "e_last": e_new, "w1": tok_new, "g_len": gl, "fl_curr": fl_new,
            "rep_base_curr": rep_base_curr, "rep_ctx_curr": rep_ctx_curr,
            "k_last_1": k_new_1, "hid_last_1": h_new_1, "beta_last_1": b_new,
            "k_last_bi": k_new_bi, "hid_last_bi": h_new_bi, "beta_last_bi": b_new,
            "arc_h_raw": h_raw_step, "arc_hs_raw": hs_raw_step, "arc_ds_ema": ds_ema_step, "arc_s": s_arc_step,
            "p_mix": p_mix, "meta_c": meta_c,
        })
        return st


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Targeted diagnostic tests for NonBPLM findings")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--sppmi", type=str, default="data/SPPMI/sppmi_best.pt")
    ap.add_argument("--fast", action="store_true", help="Use fewer calib/val batches for quick iteration")
    args = ap.parse_args()

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=args.steps, sppmi_cache_path=args.sppmi)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)

    m, _ = load_or_train_nonbp_model(
        cfg, sppmi_uv,
        ckpt_path=f"out/nonbp_trained_B{cfg.batch_size}_{cfg.max_iters}.pt",
        force_retrain=False,
    )

    n_cal = 4 if args.fast else 10
    n_val = 4 if args.fast else 12
    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb2048 = utils.get_get_batch(2048, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(n_cal)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(n_val)]
    utils.seed_all(cfg.seed + 901); rows2048 = gb2048("val", 2048)[0]
    rows512 = torch.cat([vx for vx, _ in val512[:2]], dim=0)

    Pc5, Mc5 = m.collect_all(calib512)
    Pv5, Mv5 = m.collect_all(val512)

    all_cols = list(range(len(EXPERT_NAMES)))
    ag_all = list(DEFAULT_AGREE_COLS)
    ag_min = _keep_agree(("agree_bi_ctx", "agree_1_base"))

    specs = {
        "full": dict(cols=all_cols, agree_meta_cols=ag_all),
        "-tok_base": dict(cols=_without_experts(("tok_base",)), agree_meta_cols=ag_all),
        "-tok_rec": dict(cols=_without_experts(("tok_rec",)), agree_meta_cols=ag_all),
        "-grp_tok_attn": dict(cols=_without_experts(("tok_base", "tok_rec")), agree_meta_cols=ag_all),
        "lean_6h": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "tok_base", "tok_rec")), agree_meta_cols=ag_all),
        "lean_6h_ag2": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "tok_base", "tok_rec")), agree_meta_cols=ag_min),
        "lean_dmh": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "dmh_uni", "dmh_bi")), agree_meta_cols=ag_min),
    }
    fits = {nm: fit_regime_em(Pc5, Mc5, Pv5, Mv5, **kw) for nm, kw in specs.items()}

    # -----------------------------------------------------------------------
    # TEST 1: Per-slot overlay fix on NIAH + CE impact on OWT
    # -----------------------------------------------------------------------
    print("\n[TEST 1] PER-SLOT _apply_mem_overlay FIX ON NIAH (orig vs per-slot)")
    import models.non_bp.infer as infer_mod
    for tag, ov_fn in (("orig_overlay", infer_mod._apply_mem_overlay), ("perslot_overlay", apply_mem_overlay_perslot)):
        utils.seed_all(cfg.seed + 701); n1 = eval_niah_with_overlay(m, rows512, fits, 0.10, ov_fn, contextual=False, overwrite=False)
        utils.seed_all(cfg.seed + 702); n2 = eval_niah_with_overlay(m, rows512, fits, 0.10, ov_fn, contextual=True, overwrite=False)
        utils.seed_all(cfg.seed + 703); now = eval_niah_with_overlay(m, rows512, fits, 0.75, ov_fn, contextual=True, overwrite=True)
        print(f"  -- {tag} --")
        for nm in fits:
            print(f"    {nm:<16} | 1t@10%={n1[nm][0]:5.1f}% | 2t@10%={n2[nm][0]:5.1f}% | 2t_OW={now[nm][0]:5.1f}% ({now[nm][2]:5.1f}%)")

    ov_ce_full = eval_ce_overlay_impact(m, val512, fits["full"], apply_mem_overlay_perslot)
    print(
        f"\n  [OVERLAY CE IMPACT on full val512] raw_ce={ov_ce_full['raw']['val_ce']:.4f} -> ov_ce={ov_ce_full['ov']['val_ce']:.4f} "
        f"(Δ={ov_ce_full['ov']['val_ce'] - ov_ce_full['raw']['val_ce']:+.4f}) | "
        f"gen@511: {ov_ce_full['raw']['gen']:.4f} -> {ov_ce_full['ov']['gen']:.4f} | "
        f"hit={ov_ce_full['hit_pct']:.2f}% modified={ov_ce_full['mod_pct']:.2f}%"
    )

    # -----------------------------------------------------------------------
    # TEST 2: Temperature-only vs exact MPoE vs eps_fls sweep
    # -----------------------------------------------------------------------
    print("\n[TEST 2] TEMPERATURE-ONLY VS EXACT FULL-VOCAB MPOE & eps_fls SWEEP")
    r_zipf_mpoe = fit_mpoe(m, calib512, val512, fits["full"])
    t_glob = fit_exact_mpoe_subset(m, calib512, val512, fits["full"], channels=(0,), per_regime=False)
    t_reg = fit_exact_mpoe_subset(m, calib512, val512, fits["full"], channels=(0,), per_regime=True)
    m_no_tr = fit_exact_mpoe_subset(m, calib512, val512, fits["full"], channels=(0, 1, 3), eps_fls=0.9375, per_regime=True)

    eps_results = {}
    for eps in (0.0625, 0.25, 0.50, 0.9375):
        eps_results[eps] = fit_exact_mpoe_subset(m, calib512, val512, fits["full"], channels=(0, 1, 2, 3), eps_fls=eps, per_regime=True)

    lean6_t = fit_exact_mpoe_subset(m, calib512, val512, fits["lean_6h_ag2"], channels=(0,), per_regime=True)
    lean6_strict_mpoe = fit_exact_mpoe_subset(m, calib512, val512, fits["lean_6h_ag2"], channels=(0, 1, 2), eps_fls=0.9375, per_regime=True)

    base_ce = fits["full"]["val_ce"]
    rows_t2 = [
        ("full (EM baseline)", fits["full"], [1.0, 0.0, 0.0, 0.0]),
        ("full + temp_only (global)", t_glob, t_glob["w_mean4"]),
        ("full + temp_only (regime)", t_reg, t_reg["w_mean4"]),
        ("full + zipf_mpoe (eps=0.938)", r_zipf_mpoe, [sum(x) / len(r_zipf_mpoe["mpoe_weights"]) for x in zip(*r_zipf_mpoe["mpoe_weights"])]),
        ("full + exact_mpoe (no tok_rec)", m_no_tr, m_no_tr["w_mean4"]),
    ] + [
        (f"full + exact_mpoe (eps={eps:.4f})", eps_results[eps], eps_results[eps]["w_mean4"])
        for eps in (0.0625, 0.25, 0.50, 0.9375)
    ] + [
        ("lean_6h_ag2 (EM)", fits["lean_6h_ag2"], [1.0, 0.0, 0.0, 0.0]),
        ("lean_6h_ag2 + temp_only", lean6_t, lean6_t["w_mean4"]),
        ("lean_6h_ag2 + strict_mpoe", lean6_strict_mpoe, lean6_strict_mpoe["w_mean4"]),
    ]
    print(f"  {'Variant':<32} | {'val_ce (Δfull)':>17} | {'gen@511':>7} | {'mean w [em, fls, rec, arc_all]'}")
    print("  " + "-" * 96)
    for lbl, r, wm in rows_t2:
        print(f"  {lbl:<32} | {r['val_ce']:7.4f} ({r['val_ce']-base_ce:+7.4f}) | {r['gen']:7.4f} | [{wm[0]:.4f}, {wm[1]:.4f}, {wm[2]:.4f}, {wm[3]:.4f}]")

    # -----------------------------------------------------------------------
    # TEST 3: Per-stage profiler + Lean decoder equivalence & speed @ T=2048
    # -----------------------------------------------------------------------
    print("\n[TEST 3] PER-STAGE DECODE PROFILER & LEAN DECODER SPEEDUP")
    p512 = rows512[0, :512].tolist()
    p2048 = rows2048[0, :2048].tolist()
    profile_decode_step(m, r_zipf_mpoe, p2048, n_steps=16)

    for nm, fr in (("full+mpoe", r_zipf_mpoe), ("lean_6h_ag2", fits["lean_6h_ag2"]), ("lean_6h_ag2+temp", lean6_t)):
        # 3a. Numerical equivalence check on T=512 over 16 greedy steps
        fc = m._get_eval_cache()
        ff = _get_fast_fit_table(fr, m.dev)
        dec = LeanFastDecoder(m, fr, max_gen=32)
        px = torch.tensor(p512, device=m.dev, dtype=torch.long).unsqueeze(0)
        st_ref = m._fast_prefill_state(fc, ff, px)
        st_new = dec.prefill(px)
        max_diff = float((st_ref.p_mix - st_new["p_mix"]).abs().max().item())
        for _ in range(16):
            tok = st_ref.p_mix[0].argmax().view(1)
            st_ref = m._fast_step_state(fc, ff, st_ref, tok)
            st_new = dec.step(st_new, tok)
            max_diff = max(max_diff, float((st_ref.p_mix - st_new["p_mix"]).abs().max().item()))

        # 3b. Speed comparison @ T=2048 (16 tokens after warmup)
        px2k = torch.tensor(p2048, device=m.dev, dtype=torch.long).unsqueeze(0)
        # Warmup both
        sr = m._fast_prefill_state(fc, ff, px2k)
        _ = m._fast_step_state(fc, ff, sr, sr.p_mix[0].argmax().view(1))
        sn = dec.prefill(px2k)
        _ = dec.step(sn, sn["p_mix"][0].argmax().view(1))

        _sync(m.dev); t0 = _time.perf_counter()
        sr = m._fast_prefill_state(fc, ff, px2k)
        _sync(m.dev); tp_ref = _time.perf_counter() - t0
        _sync(m.dev); t1 = _time.perf_counter()
        for _ in range(16):
            sr = m._fast_step_state(fc, ff, sr, sr.p_mix[0].argmax().view(1))
        _sync(m.dev); td_ref = _time.perf_counter() - t1

        _sync(m.dev); t0 = _time.perf_counter()
        sn = dec.prefill(px2k)
        _sync(m.dev); tp_new = _time.perf_counter() - t0
        _sync(m.dev); t1 = _time.perf_counter()
        for _ in range(16):
            sn = dec.step(sn, sn["p_mix"][0].argmax().view(1))
        _sync(m.dev); td_new = _time.perf_counter() - t1

        print(
            f"  [{nm:<16}] max_diff={max_diff:.2e} | "
            f"orig: pre={1000*tp_ref:5.1f}ms dec={1000*td_ref/16:5.1f}ms/tok ({16/td_ref:5.1f} tok/s) | "
            f"lean: pre={1000*tp_new:5.1f}ms dec={1000*td_new/16:5.1f}ms/tok ({16/td_new:5.1f} tok/s)"
        )

    # -----------------------------------------------------------------------
    # TEST 4: Generation sanity check (temp_only vs mpoe, matched ebm_temp=0.70)
    # -----------------------------------------------------------------------
    print("\n[TEST 4] GENERATION CHECK: temp_only vs mpoe & matched ebm_temp=0.70")
    enc = tiktoken.get_encoding("gpt2")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")
    for lbl, fr, dm, et in (
        ("full+mpoe clean", r_zipf_mpoe, "clean", 0.70),
        ("full+mpoe ebm(0.33)", r_zipf_mpoe, "ebm", 1.0 / 3.0),
        ("full+mpoe ebm(0.70)", r_zipf_mpoe, "ebm", 0.70),
        ("full+temp_only clean", t_reg, "clean", 0.70),
        ("lean6+temp_only clean", lean6_t, "clean", 0.70),
    ):
        utils.seed_all(cfg.seed + 55)
        txt, st_g = generate_text(m, fr, p_open, decode, n_tokens=40, mode=dm, ebm_temp=et, return_stats=True)
        print(f"  [{lbl:<22} | nll_raw={st_g['nll_raw']:.3f} nll_pen={st_g['nll_pen']:.3f}]: {txt!r}")


if __name__ == "__main__":
    main()