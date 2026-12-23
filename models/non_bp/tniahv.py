# models/non_bp/test_variants.py
import argparse
from dataclasses import replace
import time as _time
import tiktoken
import torch
import torch.nn.functional as F

import models.non_bp.infer as infer_mod
import parts.utils as utils
from models.non_bp.infer import (
    DEFAULT_AGREE_COLS,
    EXPERT_IDX,
    EXPERT_NAMES,
    META_IDX,
    FastFitTable,
    NonBPConfig,
    NonBPLM,
    _agree_triple,
    _arc_predict_with_poe,
    _get_fast_fit_table,
    _mpoe_log4,
    _solve_nnqp,
    _summarize_nll_metrics,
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


def _without_agree(names) -> list[int]:
    drop = {META_IDX[n] for n in names}
    return [c for c in DEFAULT_AGREE_COLS if c not in drop]


def apply_mem_overlay_variant(
    p_mix: torch.Tensor,
    hit: torch.Tensor,
    ag1_h: torch.Tensor,
    ag_bi_h: torch.Tensor,
    ag_base_h: torch.Tensor,
    p_tok_base_h: torch.Tensor,
    p_tok_rec_h: torch.Tensor,
    p_dmh32_h: torch.Tensor,
    p_dmh64_h: torch.Tensor,
    ff: FastFitTable,
    mode: str = "perslot",
    ag_thresh: float = 0.50,
    kappa: float = 1.15,
) -> torch.Tensor:
    if mode == "none" or kappa <= 0.0:
        return p_mix

    ag1_h = ag1_h.unsqueeze(1)
    ag_bi_h = ag_bi_h.unsqueeze(1)
    ag_base_h = ag_base_h.unsqueeze(1)

    if mode == "orig":
        if ff.has_base or ff.has_rec:
            terms = (
                (p_tok_base_h, (ag_base_h >= ag_thresh).float() if ff.has_base else 0.0),
                (p_tok_rec_h, (torch.max(ag1_h, ag_bi_h) >= ag_thresh).float() if ff.has_rec else 0.0),
            )
        else:
            terms = (
                (p_dmh32_h, (torch.max(ag1_h, ag_base_h) >= ag_thresh).float() if ff.has_d32 else 0.0),
                (p_dmh64_h, (ag_bi_h >= ag_thresh).float() if ff.has_d64 else 0.0),
            )
    else:  # "perslot"
        if ff.has_base:
            term1 = (p_tok_base_h, (ag_base_h >= ag_thresh).float())
        elif ff.has_d32:
            term1 = (p_dmh32_h, (torch.max(ag1_h, ag_base_h) >= ag_thresh).float())
        else:
            term1 = (p_tok_base_h, 0.0)

        if ff.has_rec:
            term2 = (p_tok_rec_h, (torch.max(ag1_h, ag_bi_h) >= ag_thresh).float())
        elif ff.has_d64:
            term2 = (p_dmh64_h, (ag_bi_h >= ag_thresh).float())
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
def fit_exact_mpoe_multi(
    m: NonBPLM,
    calib_batches,
    val_batches,
    specs: list[tuple[str, dict, tuple[int, ...], float, bool]],
    n_passes: int = 2,
    chunk_size: int = 256,
    verbose: bool = True,
) -> dict[str, dict]:
    """
    Fit and evaluate multiple exact MPoE / temperature-scaling specs in shared
    calib/val passes (1x backbone/Arc/DMH/flow forward per pass instead of Nx).
    Each spec is (name, fit_res_em, channels, eps_fls, per_regime).
    """
    dev = m.dev
    fc = m._get_eval_cache()
    suite, boost = fc.arc_suite, fc.boost_suite
    uni_b = fc.uni_p.unsqueeze(0)
    n_specs = len(specs)

    parent_map: dict[int, tuple[FastFitTable, list[int]]] = {}
    for _, fr_p, _, _, _ in specs:
        pid = id(fr_p)
        if pid not in parent_map:
            ff_p = _get_fast_fit_table(fr_p, dev)
            ag_loc = [c - META_IDX["agree_1_ctx"] for c in ff_p.agree_cols]
            parent_map[pid] = (ff_p, ag_loc)

    unique_eps = sorted({eps for _, _, ch, eps, _ in specs if 1 in ch})
    need_tr = any(2 in ch for _, _, ch, _, _ in specs)
    need_all = any(3 in ch for _, _, ch, _, _ in specs)

    W_fits: list[torch.Tensor] = []
    w_globs: list[torch.Tensor] = []
    for _, fr_p, ch, _, _ in specs:
        K = len(ch)
        n_reg = parent_map[id(fr_p)][0].W_table.shape[0]
        w0 = torch.zeros((K,), device=dev, dtype=torch.float64)
        w0[0] = 1.0
        W_fits.append(w0.unsqueeze(0).expand(n_reg, -1).clone())
        w_globs.append(w0.clone())

    for pass_i in range(n_passes):
        t_p = _time.perf_counter()
        N_rs, G_rs, H_rs = [], [], []
        for si, (_, fr_p, ch, _, _) in enumerate(specs):
            K = len(ch)
            n_reg = parent_map[id(fr_p)][0].W_table.shape[0]
            N_rs.append(torch.zeros((n_reg,), device=dev, dtype=torch.int64))
            G_rs.append(torch.zeros((n_reg, K), device=dev, dtype=torch.float64))
            H_rs.append(torch.zeros((n_reg, K, K), device=dev, dtype=torch.float64))

        for vx, vy in calib_batches:
            (
                B, T, A_base, A_ctx, A_soft, W_doc, next_tok,
                ret1, retbi, fl_f, vy_f, pos_t,
                vf_arc, fd, pvs, end_all, seq_all, r2e_all,
            ) = m._prep_batch_ctx(fc, vx, vy)
            N = vy_f.numel()

            for s in range(0, N, chunk_size):
                e = min(N, s + chunk_size)
                mask = pos_t[s:e] >= 4
                if not mask.any():
                    continue
                idx_pos = torch.arange(s, e, device=dev)[mask]
                M = idx_pos.numel()
                b_ix, t_ix = idx_pos // T, idx_pos % T
                nxt_m = next_tok[b_ix]
                vy_m = vy_f[idx_pos]
                ar_m = torch.arange(M, device=dev)

                p_d1 = m._dmh_probs(ret1[idx_pos], fc.E_val_t_bf, fc.b_tok_bf)
                p_dbi = m._dmh_probs(retbi[idx_pos], fc.E_val_t_bf, fc.b_tok_bf)
                A_c_m, A_b_m = A_ctx[b_ix, t_ix], A_base[b_ix, t_ix]
                ag_sel = _agree_triple(A_c_m, A_b_m, p_d1, p_dbi, nxt_m)
                end_m, seq_m, r2e_m = end_all[idx_pos], seq_all[idx_pos], r2e_all[idx_pos]

                p_flow = m._flow_cluster_probs(fl_f[idx_pos])
                p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s, e)
                if M < (e - s):
                    p_seq, p_cls, p_skp, p_all, p_poe = (
                        p_seq[mask], p_cls[mask], p_skp[mask], p_all[mask], p_poe[mask]
                    )
                A_soft_m, W_doc_m = A_soft[b_ix, t_ix], W_doc[t_ix]

                log_fls_map = {}
                if unique_eps:
                    p_fls_0 = torch.zeros((M, fc.V), device=dev, dtype=torch.float32).scatter_add_(1, nxt_m, A_soft_m)
                    for eps in unique_eps:
                        log_fls_map[eps] = torch.log(((1.0 - eps) * p_fls_0 + eps * uni_b).clamp(min=1e-9))
                    del p_fls_0

                log_tr = None
                if need_tr:
                    p_tr_0 = torch.zeros((M, fc.V), device=dev, dtype=torch.float32).scatter_add_(1, nxt_m, A_c_m)
                    log_tr = torch.log((0.75 * p_tr_0 + 0.25 * uni_b).clamp(min=1e-9))
                    del p_tr_0

                log_all = torch.log((0.98 * p_all + 0.02 * uni_b).clamp(min=1e-9)) if need_all else None

                reg_map, log_em_map = {}, {}
                for pid, (ff_p, ag_loc) in parent_map.items():
                    ag = ag_sel[:, ag_loc].max(dim=1).values if ff_p.has_agree else torch.zeros_like(end_m)
                    masks = ff_p.masks_from_cols(end_m, seq_m, r2e_m, ag)
                    reg_m, W = masks.argmax(dim=1), masks @ ff_p.W_table
                    p_em, _ = m._combine_experts_vec(
                        fc, W, p_flow, p_d1, p_dbi, p_seq, p_cls, p_skp, p_all, p_poe,
                        nxt_m, A_soft_m, W_doc_m, A_b_m, A_c_m, eps_fls=None,
                    )
                    reg_map[pid] = reg_m
                    log_em_map[pid] = torch.log(p_em.clamp(min=1e-9))

                for si, (_, fr_p, ch, eps_fls, _) in enumerate(specs):
                    pid = id(fr_p)
                    reg_m = reg_map[pid]
                    log_em = log_em_map[pid]
                    N_rs[si].index_add_(0, reg_m, torch.ones_like(reg_m, dtype=torch.int64))

                    if ch == (0,):
                        w_tok = W_fits[si][reg_m, 0:1].float()
                        p_s = F.softmax(w_tok * log_em, dim=-1, dtype=torch.float32)
                        mu = (p_s * log_em).sum(dim=-1, keepdim=True)
                        diff = log_em - mu
                        H_tok = ((p_s * diff) * diff).sum(dim=-1).view(M, 1, 1)
                        L_vy = log_em.gather(1, vy_m.unsqueeze(1))
                        G_rs[si].index_add_(0, reg_m, (mu - L_vy).double())
                        H_rs[si].index_add_(0, reg_m, H_tok.double())
                    else:
                        K = len(ch)
                        ch_map = {0: log_em, 1: log_fls_map.get(eps_fls), 2: log_tr, 3: log_all}
                        L_m = torch.stack([ch_map[c] for c in ch], dim=1)  # (M, K, V)
                        w_tok = W_fits[si][reg_m].float()
                        logits = torch.bmm(w_tok.unsqueeze(1), L_m).squeeze(1)
                        p_s = F.softmax(logits, dim=-1, dtype=torch.float32)
                        Lp = L_m * p_s.unsqueeze(1)
                        mu = Lp.sum(dim=-1)
                        H_tok = torch.bmm(Lp, L_m.transpose(1, 2)) - mu.unsqueeze(2) * mu.unsqueeze(1)
                        L_vy = L_m.gather(2, vy_m.view(M, 1, 1).expand(-1, K, 1)).squeeze(2)
                        G_rs[si].index_add_(0, reg_m, (mu - L_vy).double())
                        H_rs[si].index_add_(0, reg_m, H_tok.double())
                        del L_m, logits, p_s, Lp, mu, H_tok, L_vy

        for si, (_, fr_p, ch, _, per_regime) in enumerate(specs):
            K = len(ch)
            n_reg = parent_map[id(fr_p)][0].W_table.shape[0]
            N_r, G_r, H_r = N_rs[si], G_rs[si], H_rs[si]
            N_tot = max(1, int(N_r.sum().item()))
            if pass_i == 0:
                w_globs[si] = _solve_nnqp(H_r.sum(dim=0) / float(N_tot), G_r.sum(dim=0) / float(N_tot), w_globs[si], iters=250)
            w_glob = w_globs[si]
            if not per_regime:
                W_fits[si] = w_glob.unsqueeze(0).expand(n_reg, -1).clone()
            else:
                W_new = torch.empty_like(W_fits[si])
                for r in range(n_reg):
                    n_c = float(N_r[r].item())
                    if n_c <= float(K):
                        W_new[r] = w_glob
                        continue
                    g_bar, H_bar = G_r[r] / n_c, H_r[r] / n_c
                    w_cur = W_fits[si][r]
                    w_mle = _solve_nnqp(H_bar, g_bar, w_cur, iters=250)
                    dw_g, dw_m = w_glob - w_cur, w_mle - w_cur
                    q_glob = float((dw_g @ g_bar + 0.5 * (dw_g @ H_bar @ dw_g)).item())
                    q_mle = float((dw_m @ g_bar + 0.5 * (dw_m @ H_bar @ dw_m)).item())
                    noise = float(K) / (2.0 * n_c)
                    signal = max(0.0, max(0.0, q_glob - q_mle) - noise)
                    lam = (signal / (signal + noise)) if signal > 0.0 else 0.0
                    W_new[r] = lam * w_mle + (1.0 - lam) * w_glob
                W_fits[si] = W_new

        if verbose:
            print(f"pass {pass_i + 1}/{n_passes} ({_time.perf_counter() - t_p:.1f}s)", end=" | ", flush=True)

    # Single shared validation pass for val_ce across all specs
    t_v = _time.perf_counter()
    W_full_list = []
    for si, (_, fr_p, ch, _, _) in enumerate(specs):
        n_reg = parent_map[id(fr_p)][0].W_table.shape[0]
        W_full = torch.zeros((n_reg, 4), device=dev, dtype=torch.float32)
        W_full[:, torch.tensor(ch, device=dev, dtype=torch.long)] = W_fits[si].float()
        W_full_list.append(W_full)

    nll_lists = [[] for _ in range(n_specs)]
    pos_list = []
    for vx, vy in val_batches:
        (
            B, T, A_base, A_ctx, A_soft, W_doc, next_tok,
            ret1, retbi, fl_f, vy_f, pos_t,
            vf_arc, fd, pvs, end_all, seq_all, r2e_all,
        ) = m._prep_batch_ctx(fc, vx, vy)
        N = vy_f.numel()
        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            C = e - s
            idx_pos = torch.arange(s, e, device=dev)
            b_ix, t_ix = idx_pos // T, idx_pos % T
            nxt_c = next_tok[b_ix]

            p_d1 = m._dmh_probs(ret1[s:e], fc.E_val_t_bf, fc.b_tok_bf)
            p_dbi = m._dmh_probs(retbi[s:e], fc.E_val_t_bf, fc.b_tok_bf)
            A_c_sub, A_b_sub = A_ctx[b_ix, t_ix], A_base[b_ix, t_ix]
            ag_sel = _agree_triple(A_c_sub, A_b_sub, p_d1, p_dbi, nxt_c)
            end_s, seq_s, r2e_s = end_all[s:e], seq_all[s:e], r2e_all[s:e]

            p_flow = m._flow_cluster_probs(fl_f[s:e])
            p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s, e)
            A_soft_c, W_doc_c = A_soft[b_ix, t_ix], W_doc[t_ix]
            vy_c = vy_f[s:e]
            pos_list.append(pos_t[s:e])

            log_fls_map = {}
            if unique_eps:
                p_fls_0 = torch.zeros((C, fc.V), device=dev, dtype=torch.float32).scatter_add_(1, nxt_c, A_soft_c)
                for eps in unique_eps:
                    log_fls_map[eps] = torch.log(((1.0 - eps) * p_fls_0 + eps * uni_b).clamp(min=1e-9))
                del p_fls_0

            log_tr = None
            if need_tr:
                p_tr_0 = torch.zeros((C, fc.V), device=dev, dtype=torch.float32).scatter_add_(1, nxt_c, A_c_sub)
                log_tr = torch.log((0.75 * p_tr_0 + 0.25 * uni_b).clamp(min=1e-9))
                del p_tr_0

            log_all = torch.log((0.98 * p_all + 0.02 * uni_b).clamp(min=1e-9)) if need_all else None

            reg_map, log_em_map = {}, {}
            for pid, (ff_p, ag_loc) in parent_map.items():
                ag = ag_sel[:, ag_loc].max(dim=1).values if ff_p.has_agree else torch.zeros_like(end_s)
                masks = ff_p.masks_from_cols(end_s, seq_s, r2e_s, ag)
                reg_id, W = masks.argmax(dim=1), masks @ ff_p.W_table
                p_em, _ = m._combine_experts_vec(
                    fc, W, p_flow, p_d1, p_dbi, p_seq, p_cls, p_skp, p_all, p_poe,
                    nxt_c, A_soft_c, W_doc_c, A_b_sub, A_c_sub, eps_fls=None,
                )
                reg_map[pid] = reg_id
                log_em_map[pid] = torch.log(p_em.clamp(min=1e-9))

            for si, (_, fr_p, ch, eps_fls, _) in enumerate(specs):
                pid = id(fr_p)
                reg_id = reg_map[pid]
                log_em = log_em_map[pid]
                W_full = W_full_list[si]
                if ch == (0,):
                    logits = W_full[reg_id, 0:1] * log_em
                else:
                    ch_map = {0: log_em, 1: log_fls_map.get(eps_fls), 2: log_tr, 3: log_all}
                    L_m = torch.stack([ch_map[c] for c in ch], dim=1)
                    w_tok = W_full[reg_id][:, list(ch)]
                    logits = torch.bmm(w_tok.unsqueeze(1), L_m).squeeze(1)
                nll_lists[si].append(F.cross_entropy(logits, vy_c, reduction="none"))

    pos_all = torch.cat(pos_list)
    results = {}
    for si, (nm, fr_p, _, eps_fls, _) in enumerate(specs):
        res = {k: v for k, v in fr_p.items() if k != "_fast_fit_table"}
        res.update(_summarize_nll_metrics(torch.cat(nll_lists[si]), pos_all))
        res.update({"mpoe_weights": W_full_list[si].cpu().tolist(), "mpoe_eps": eps_fls})
        results[nm] = res

    if verbose:
        print(f"val ({_time.perf_counter() - t_v:.1f}s)", flush=True)
    return results


@torch.no_grad()
def fit_exact_mpoe_subset(
    m: NonBPLM,
    calib_batches,
    val_batches,
    fit_res_em: dict,
    channels: tuple[int, ...] = (0, 1, 2, 3),
    eps_fls: float = 0.0625,
    per_regime: bool = True,
    n_passes: int = 2,
    chunk_size: int = 256,
) -> dict:
    return fit_exact_mpoe_multi(
        m, calib_batches, val_batches,
        [("single", fit_res_em, channels, eps_fls, per_regime)],
        n_passes=n_passes, chunk_size=chunk_size, verbose=False,
    )["single"]


@torch.no_grad()
def build_niah_suite(
    m: NonBPLM,
    val_rows: torch.Tensor,
    depth_ratio: float,
    contextual: bool = False,
    overwrite: bool = False,
    stale_ratio: float = 0.08,
    key_mode: str = "unseen_hi",
    val_mode: str = "unseen_hi",
    n_rows: int = 64,
    batch_eval: int = 16,
):
    dev = m.dev
    rows = val_rows[:n_rows].clone()
    B, T = rows.shape
    V = m.cfg.vocab_size
    uni_p = m._get_eval_cache().uni_p

    hi_pool = torch.arange(25000, min(48000, V), device=dev)
    rare_pool = torch.arange(1000, V, device=dev)
    rare_pool = rare_pool[m.uni_cnt[rare_pool] <= 20.0]
    com_pool = torch.arange(500, min(3000, V), device=dev)

    def _pick(mode: str, used: torch.Tensor, count: int) -> torch.Tensor:
        if mode == "common":
            return com_pool[torch.randperm(com_pool.shape[0], device=dev)[:count]]
        pool = rare_pool if mode == "rare" else hi_pool
        avail = pool[~used[pool]]
        return avail[torch.randperm(avail.shape[0], device=dev)[:count]]

    tgts = torch.empty((B,), device=dev, dtype=torch.long)
    comp = torch.empty((B,), device=dev, dtype=torch.long)
    np1 = max(6, min(T - 14, int(round(depth_ratio * (T - 12)))))

    for b in range(B):
        used = torch.zeros((V,), device=dev, dtype=torch.bool)
        used[rows[b]] = True
        k_picks = _pick(key_mode, used, 6)
        used[k_picks] = True
        v_picks = _pick(val_mode, used, 6)

        if not contextual:
            keys, vals, stale_v = k_picks[:4], v_picks[:4], v_picks[4]
            others = [
                max(6, min(T - 14, int(round(r * (T - 12)))))
                for r in (0.20, 0.45, 0.70, 0.85) if abs(r - depth_ratio) > 0.12
            ][:3]
            for i, p in enumerate([np1] + others):
                rows[b, p], rows[b, p + 1] = keys[i], vals[i]
            if overwrite:
                sp = max(2, min(np1 - 6, int(round(stale_ratio * T))))
                rows[b, sp], rows[b, sp + 1] = keys[0], stale_v
            rows[b, -1], tgts[b], comp[b] = keys[0], vals[0], stale_v
        else:
            A1, A2, N = k_picks[:3]
            V1, V2, V_stale = v_picks[:3]
            p_other = max(6, min(T - 14, int(round((0.45 if abs(depth_ratio - 0.45) > 0.15 else 0.25) * (T - 12)))))
            if abs(p_other - np1) < 4:
                p_other = (np1 + 6) if np1 + 10 < T - 14 else max(6, np1 - 6)
            rows[b, np1], rows[b, np1 + 1], rows[b, np1 + 2] = A1, N, V1
            rows[b, p_other], rows[b, p_other + 1], rows[b, p_other + 2] = A2, N, V2
            if overwrite:
                sp = max(2, min(np1 - 6, int(round(stale_ratio * T))))
                rows[b, sp], rows[b, sp + 1], rows[b, sp + 2] = A1, N, V_stale
            rows[b, -2], rows[b, -1], tgts[b], comp[b] = A1, N, V1, (V_stale if overwrite else V2)

    P_l, M_l = [], []
    for s in range(0, B, batch_eval):
        P_c, M_c = m.full_dist_at_last(rows[s : s + batch_eval])
        P_l.append(P_c)
        M_l.append(M_c)
    return torch.cat(P_l, dim=0), torch.cat(M_l, dim=0), tgts, comp, uni_p


@torch.no_grad()
def predict_variant(
    P_all: torch.Tensor,
    M_all: torch.Tensor,
    fit_res: dict,
    uni_p: torch.Tensor,
    ov_mode: str,
    ag_thresh: float,
    kappa: float,
) -> torch.Tensor:
    ff = _get_fast_fit_table(fit_res, P_all.device)
    w_cols, reg_id = ff.regime_weights_cols_and_ids(M_all)
    p_mix = (P_all[:, ff.cols, :] * w_cols.unsqueeze(-1)).sum(dim=1)
    if ff.mpoe_weights is not None:
        uni_b = uni_p.unsqueeze(0) if uni_p.ndim == 1 else uni_p
        L_4 = _mpoe_log4(
            p_mix,
            P_all[:, EXPERT_IDX["flow_soft"], :],
            P_all[:, EXPERT_IDX["tok_rec"], :],
            P_all[:, EXPERT_IDX["arc_all"], :],
            uni_b,
            ff.mpoe_eps,
        )
        p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1)
    ag = M_all[:, ff.agree_cols].max(dim=1).values if ff.has_agree else torch.zeros_like(M_all[:, META_IDX["r2e_sc"]])
    hit = ag > ag_thresh
    if hit.any() and ov_mode != "none" and kappa > 0.0:
        p_mix = apply_mem_overlay_variant(
            p_mix, hit,
            M_all[hit, META_IDX["agree_1_ctx"]],
            M_all[hit, META_IDX["agree_bi_ctx"]],
            M_all[hit, META_IDX["agree_1_base"]],
            P_all[hit, EXPERT_IDX["tok_base"], :],
            P_all[hit, EXPERT_IDX["tok_rec"], :],
            P_all[hit, EXPERT_IDX["dmh_uni"], :],
            P_all[hit, EXPERT_IDX["dmh_bi"], :],
            ff,
            mode=ov_mode,
            ag_thresh=ag_thresh,
            kappa=kappa,
        )
    return p_mix


@torch.no_grad()
def score_niah_cached(P_all, M_all, tgts, comp, uni_p, fit_res: dict, ov_mode: str, ag_thresh: float, kappa: float):
    pm = predict_variant(P_all, M_all, fit_res, uni_p, ov_mode=ov_mode, ag_thresh=ag_thresh, kappa=kappa)
    p_t = pm.gather(1, tgts.unsqueeze(1)).squeeze(1)
    p_c = pm.gather(1, comp.unsqueeze(1)).squeeze(1)
    acc = float((pm.argmax(dim=-1) == tgts).float().mean().item() * 100.0)
    win = float((p_t > p_c).float().mean().item() * 100.0)
    return acc, win


@torch.no_grad()
def eval_infer_ce_batch(
    m: NonBPLM,
    val_batches,
    variant_list: list[tuple[str, dict, str, float, float]],
    chunk: int = 256,
) -> dict[str, dict]:
    """Single-pass exact OWT val_ce (raw and post-overlay) for a list of (name, fit_res, ov_mode, ag_th, kappa)."""
    fc = m._get_eval_cache()
    suite, boost = fc.arc_suite, fc.boost_suite
    K_v = len(variant_list)
    ff_list = [_get_fast_fit_table(fr, m.dev) for _, fr, _, _, _ in variant_list]
    ag_locals = [[c - META_IDX["agree_1_ctx"] for c in ff.agree_cols] for ff in ff_list]

    nll_raw = [[] for _ in range(K_v)]
    nll_ov = [[] for _ in range(K_v)]
    mod_cnt = [0 for _ in range(K_v)]
    n_tot = 0
    pos_l = []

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

            p_flow = m._flow_cluster_probs(fl_f[s:e])
            p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s, e)
            A_soft_c, W_doc_c = A_soft[b_ix, t_ix], W_doc[t_ix]
            yy_1 = vy_f[s:e].unsqueeze(1)
            mask_p4 = pos_t[s:e] >= 4
            n_tot += int(mask_p4.sum().item())
            pos_l.append(pos_t[s:e])

            for vi, ((_, _, ov_mode, ag_th, kap), ff, ag_loc) in enumerate(zip(variant_list, ff_list, ag_locals)):
                ag = ag_sel[:, ag_loc].max(dim=1).values if ff.has_agree else torch.zeros_like(end_s)
                masks = ff.masks_from_cols(end_s, seq_s, r2e_s, ag)
                reg_id, W = masks.argmax(dim=1), masks @ ff.W_table
                eps_fls = ff.mpoe_eps if ff.mpoe_weights is not None else None
                p_em, L_4 = m._combine_experts_vec(
                    fc, W, p_flow, p_d1, p_dbi, p_seq, p_cls, p_skp, p_all, p_poe,
                    nxt_c, A_soft_c, W_doc_c, A_b_sub, A_c_sub, eps_fls=eps_fls,
                )
                p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1) if ff.mpoe_weights is not None else p_em
                nll_raw[vi].append(-torch.log(p_mix.gather(1, yy_1).squeeze(1).clamp(min=1e-9)))

                hit = ag > ag_th
                p_ov = p_mix
                if hit.any() and ov_mode != "none" and kap > 0.0:
                    n_h = int(hit.sum().item())
                    tok_h = nxt_c[hit]
                    p_tok_base_h = torch.zeros((n_h, fc.V), device=m.dev, dtype=torch.float32).scatter_add_(1, tok_h, A_b_sub[hit])
                    p_tok_rec_h = torch.zeros((n_h, fc.V), device=m.dev, dtype=torch.float32).scatter_add_(1, tok_h, A_c_sub[hit])
                    p_ov = apply_mem_overlay_variant(
                        p_mix, hit,
                        ag_sel[hit, 0], ag_sel[hit, 1], ag_sel[hit, 2],
                        p_tok_base_h, p_tok_rec_h, p_d1[hit], p_dbi[hit], ff,
                        mode=ov_mode, ag_thresh=ag_th, kappa=kap,
                    )
                    changed = (p_ov - p_mix).abs().max(dim=-1).values > 1e-7
                    mod_cnt[vi] += int((changed & mask_p4).sum().item())
                nll_ov[vi].append(-torch.log(p_ov.gather(1, yy_1).squeeze(1).clamp(min=1e-9)))

    pos_all = torch.cat(pos_l)
    res = {}
    for vi, (nm, _, _, _, _) in enumerate(variant_list):
        mr = _summarize_nll_metrics(torch.cat(nll_raw[vi]), pos_all)
        mo = _summarize_nll_metrics(torch.cat(nll_ov[vi]), pos_all)
        res[nm] = {
            "raw_ce": mr["val_ce"],
            "ov_ce": mo["val_ce"],
            "gen_ov": mo["gen"],
            "mod_pct": 100.0 * mod_cnt[vi] / max(1, n_tot),
        }
    return res


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="All-variants NIAH success %, CE, and demo generation")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--sppmi", type=str, default="data/SPPMI/sppmi_best.pt")
    ap.add_argument("--n-rows", type=int, default=64, help="Rows per T=512 NIAH test")
    ap.add_argument("--fast", action="store_true", help="Fewer calib/val batches & 24/16 NIAH rows for quick run")
    args = ap.parse_args()

    if args.fast:
        args.n_rows = min(args.n_rows, 24)
        n_cal, n_val, n_2k = 4, 4, 16
    else:
        n_cal, n_val, n_2k = 10, 12, 32

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=args.steps, sppmi_cache_path=args.sppmi)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)
    m, _ = load_or_train_nonbp_model(
        cfg, sppmi_uv,
        ckpt_path=f"out/nonbp_trained_B{cfg.batch_size}_{cfg.max_iters}.pt",
        force_retrain=False,
    )
    if m.dev.type == "cuda":
        torch.cuda.empty_cache()
        print(
            f"[MEM] post-load alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
            f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB",
            flush=True,
        )

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb2048 = utils.get_get_batch(2048, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(n_cal)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(n_val)]
    rows512 = torch.cat([vx for vx, _ in val512[: max(1, (args.n_rows + 15) // 16)]], dim=0)
    utils.seed_all(cfg.seed + 901)
    rows2048 = torch.cat([gb2048("val", 2048)[0] for _ in range(max(1, (n_2k + 7) // 8))], dim=0)

    t0 = _time.perf_counter()
    print(f"[STAGE] collect_all(calib512 x{n_cal})...", end=" ", flush=True)
    Pc5, Mc5 = m.collect_all(calib512)
    print(f"{_time.perf_counter() - t0:.1f}s | collect_all(val512 x{n_val})...", end=" ", flush=True)
    t0 = _time.perf_counter()
    Pv5, Mv5 = m.collect_all(val512)
    print(f"{_time.perf_counter() - t0:.1f}s", flush=True)

    all_cols = list(range(len(EXPERT_NAMES)))
    ag_all = list(DEFAULT_AGREE_COLS)
    ag_min = _keep_agree(("agree_bi_ctx", "agree_1_base"))

    em_specs = {
        "full": dict(cols=all_cols, agree_meta_cols=ag_all),
        "-tok_base": dict(cols=_without_experts(("tok_base",)), agree_meta_cols=ag_all),
        "-tok_rec": dict(cols=_without_experts(("tok_rec",)), agree_meta_cols=ag_all),
        "-grp_tok_attn": dict(cols=_without_experts(("tok_base", "tok_rec")), agree_meta_cols=ag_all),
        "-grp_dmh": dict(cols=_without_experts(("dmh_uni", "dmh_bi")), agree_meta_cols=ag_all),
        "-agree_gate": dict(cols=all_cols, agree_meta_cols=[]),
        "-ag_bi_ctx": dict(cols=all_cols, agree_meta_cols=_without_agree(("agree_bi_ctx",))),
        "-ag_1_base": dict(cols=all_cols, agree_meta_cols=_without_agree(("agree_1_base",))),
        "lean_4h": dict(cols=_keep_experts(("poe_final", "flow", "tok_base", "tok_rec")), agree_meta_cols=ag_min),
        "lean_5h": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "tok_base", "tok_rec")), agree_meta_cols=ag_min),
        "lean_6h": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "tok_base", "tok_rec")), agree_meta_cols=ag_all),
        "lean_6h_ag2": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "tok_base", "tok_rec")), agree_meta_cols=ag_min),
        "lean_dmh": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "dmh_uni", "dmh_bi")), agree_meta_cols=ag_min),
    }
    t0 = _time.perf_counter()
    fits = {nm: fit_regime_em(Pc5, Mc5, Pv5, Mv5, **kw) for nm, kw in em_specs.items()}
    print(f"[STAGE] fit_regime_em ({len(fits)} specs): {_time.perf_counter() - t0:.1f}s", flush=True)

    # Shared exact MPoE / Temp fits
    print("[STAGE] fit_exact_mpoe_multi (5 specs): ", end="", flush=True)
    mpoe_res = fit_exact_mpoe_multi(
        m, calib512, val512,
        [
            ("full+temp",   fits["full"],        (0,),         0.0625, True),
            ("full+m938",   fits["full"],        (0, 1, 2, 3), 0.9375, True),
            ("full+m0625",  fits["full"],        (0, 1, 2, 3), 0.0625, True),
            ("lean6+temp",  fits["lean_6h_ag2"], (0,),         0.0625, True),
            ("lean6+m0625", fits["lean_6h_ag2"], (0, 1, 2),    0.0625, True),
        ],
    )
    r_full_temp = mpoe_res["full+temp"]
    r_full_m938 = mpoe_res["full+m938"]
    r_full_m0625 = mpoe_res["full+m0625"]
    r_lean6_temp = mpoe_res["lean6+temp"]
    r_lean6_m0625 = mpoe_res["lean6+m0625"]
    if m.dev.type == "cuda":
        torch.cuda.empty_cache()

    # All variants to evaluate: (display_name, fit_res, ov_mode, ag_thresh, kappa)
    variants = [
        ("full (orig k=3.0)",       fits["full"],          "orig",    0.50, 3.00),
        ("full (perslot k=1.15)",   fits["full"],          "perslot", 0.50, 1.15),
        ("-tok_base (orig k=3.0)",  fits["-tok_base"],     "orig",    0.50, 3.00),
        ("-tok_base (perslot 1.15)",fits["-tok_base"],     "perslot", 0.50, 1.15),
        ("-tok_rec (orig k=3.0)",   fits["-tok_rec"],      "orig",    0.50, 3.00),
        ("-tok_rec (perslot 1.15)", fits["-tok_rec"],      "perslot", 0.50, 1.15),
        ("-grp_tok_attn (1.15)",    fits["-grp_tok_attn"], "perslot", 0.50, 1.15),
        ("-grp_dmh (1.15)",         fits["-grp_dmh"],      "perslot", 0.50, 1.15),
        ("-agree_gate",             fits["-agree_gate"],   "none",    0.50, 0.00),
        ("-ag_bi_ctx (1.15)",       fits["-ag_bi_ctx"],    "perslot", 0.50, 1.15),
        ("-ag_1_base (1.15)",       fits["-ag_1_base"],    "perslot", 0.50, 1.15),
        ("lean_4h (1.15)",          fits["lean_4h"],       "perslot", 0.50, 1.15),
        ("lean_5h (1.15)",          fits["lean_5h"],       "perslot", 0.50, 1.15),
        ("lean_6h (1.15)",          fits["lean_6h"],       "perslot", 0.50, 1.15),
        ("lean_6h_ag2 (1.15)",      fits["lean_6h_ag2"],   "perslot", 0.50, 1.15),
        ("lean_dmh (1.15)",         fits["lean_dmh"],      "perslot", 0.50, 1.15),
        ("full+temp (1.15)",        r_full_temp,           "perslot", 0.50, 1.15),
        ("full+mpoe(.938) k=3.0",   r_full_m938,           "orig",    0.50, 3.00),
        ("full+mpoe(.0625) k=3.0",  r_full_m0625,          "perslot", 0.50, 3.00),
        ("full+mpoe(.0625) k=1.15", r_full_m0625,          "perslot", 0.50, 1.15),
        ("full+mpoe(.0625) no_ov",  r_full_m0625,          "none",    0.50, 0.00),
        ("lean6_ag2+temp (1.15)",   r_lean6_temp,          "perslot", 0.50, 1.15),
        ("lean6_ag2+mpoe(.0625)",   r_lean6_m0625,         "perslot", 0.50, 1.15),
    ]

    # 1. Build NIAH T=512 caches
    cases_512 = [
        ("1t@10%",     dict(depth_ratio=0.10, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("1t@50%",     dict(depth_ratio=0.50, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("2t@10%",     dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("2t@50%",     dict(depth_ratio=0.50, contextual=True,  overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("OW(8->75)",  dict(depth_ratio=0.75, contextual=True,  overwrite=True,  stale_ratio=0.08, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("Rare2t@10%", dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="rare",      val_mode="rare")),
        ("lateOW",     dict(depth_ratio=0.80, contextual=True,  overwrite=True,  stale_ratio=0.50, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("comKey2t",   dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="common",    val_mode="unseen_hi")),
        ("comVal1t",   dict(depth_ratio=0.10, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="common")),
        ("comBoth2t",  dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="common",    val_mode="common")),
    ]
    t0 = _time.perf_counter()
    print(f"[STAGE] build_niah_suite T=512 ({len(cases_512)} cases x {args.n_rows} rows)...", end=" ", flush=True)
    c512 = {}
    for i, (cnm, kw) in enumerate(cases_512):
        utils.seed_all(cfg.seed + 1200 + i)
        c512[cnm] = build_niah_suite(m, rows512, n_rows=args.n_rows, **kw)
    print(f"{_time.perf_counter() - t0:.1f}s", flush=True)

    print(f"\n[1] ALL VARIANTS: NIAH SUCCESS % @ T=512 (N={args.n_rows} rows/test)")
    print(
        f"  {'Variant':<25} | {'raw_ce':>6} | "
        + " | ".join(f"{cnm:>9}" for cnm, _ in cases_512)
        + f" | {'AvgStd':>6} | {'AvgAll':>6}"
    )
    print("  " + "-" * 172)
    for vnm, fr, ov_m, ag_th, kap in variants:
        accs = []
        for cnm, _ in cases_512:
            acc, _ = score_niah_cached(*c512[cnm], fr, ov_m, ag_th, kap)
            accs.append(acc)
        avg_std = sum(accs[:6]) / 6.0
        avg_all = sum(accs) / float(len(accs))
        cols_str = " | ".join(f"{a:8.1f}%" for a in accs)
        print(f"  {vnm:<25} | {fr['val_ce']:6.4f} | {cols_str} | {avg_std:5.1f}% | {avg_all:5.1f}%")

    del c512
    if m.dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. T=2048 zero-shot NIAH across key variants
    cases_2048 = [
        ("1t@10%",    dict(depth_ratio=0.10, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("1t@50%",    dict(depth_ratio=0.50, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("2t@10%",    dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("OW(8->75)", dict(depth_ratio=0.75, contextual=True,  overwrite=True,  stale_ratio=0.08, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("lateOW",    dict(depth_ratio=0.80, contextual=True,  overwrite=True,  stale_ratio=0.50, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("comKey2t",  dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="common",    val_mode="unseen_hi")),
    ]
    t0 = _time.perf_counter()
    print(f"\n[STAGE] build_niah_suite T=2048 ({len(cases_2048)} cases x {n_2k} rows)...", end=" ", flush=True)
    c2048 = {}
    for i, (cnm, kw) in enumerate(cases_2048):
        utils.seed_all(cfg.seed + 2200 + i)
        c2048[cnm] = build_niah_suite(m, rows2048, n_rows=n_2k, batch_eval=8, **kw)
    print(f"{_time.perf_counter() - t0:.1f}s", flush=True)

    print(f"\n[2] ZERO-SHOT NIAH SUCCESS % @ T=2048 (N={n_2k} rows/test)")
    print(f"  {'Variant':<25} | " + " | ".join(f"{cnm:>9}" for cnm, _ in cases_2048) + f" | {'Avg2k':>6}")
    print("  " + "-" * 105)
    for vnm, fr, ov_m, ag_th, kap in variants:
        accs = [score_niah_cached(*c2048[cnm], fr, ov_m, ag_th, kap)[0] for cnm, _ in cases_2048]
        avg_2k = sum(accs) / float(len(accs))
        print(f"  {vnm:<25} | " + " | ".join(f"{a:8.1f}%" for a in accs) + f" | {avg_2k:5.1f}%")

    del c2048
    if m.dev.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Exact inference OWT CE (raw vs post-overlay) on top variants
    ce_cands = [
        v for v in variants if v[0] in (
            "full (orig k=3.0)",
            "full (perslot k=1.15)",
            "lean_6h_ag2 (1.15)",
            "lean_dmh (1.15)",
            "full+temp (1.15)",
            "full+mpoe(.938) k=3.0",
            "full+mpoe(.0625) k=3.0",
            "full+mpoe(.0625) k=1.15",
            "full+mpoe(.0625) no_ov",
            "lean6_ag2+mpoe(.0625)",
        )
    ]
    t0 = _time.perf_counter()
    print(f"\n[STAGE] eval_infer_ce_batch ({len(ce_cands)} variants)...", end=" ", flush=True)
    ce_stats = eval_infer_ce_batch(m, val512, ce_cands)
    print(f"{_time.perf_counter() - t0:.1f}s", flush=True)

    print("\n[3] OPENWEBTEXT VAL512 CE: RAW VS ACTUAL INFERENCE (WITH OVERLAY)")
    print(f"  {'Variant':<25} | {'raw_ce':>7} | {'infer_ce':>8} | {'ov_tax':>8} | {'gen@511':>7} | {'mod%':>6}")
    print("  " + "-" * 78)
    for vnm, _, _, _, _ in ce_cands:
        st = ce_stats[vnm]
        print(
            f"  {vnm:<25} | {st['raw_ce']:7.4f} | {st['ov_ce']:8.4f} | {st['ov_ce']-st['raw_ce']:+8.4f} | "
            f"{st['gen_ov']:7.4f} | {st['mod_pct']:5.2f}%"
        )

    # 4. Demo Generation (Recall, OW, Open)
    enc = tiktoken.get_encoding("gpt2")
    filler = " The regional committee reviewed quarterly logistics across several warehouses before publishing its annual operational report on Tuesday morning." * 12
    p_recall = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler + " Later that night the inspector opened the vault where Detective Mara Vance had locked the emerald")
    p_ow = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler[:400] + " Wait, updated order: Detective Mara Vance locked the emerald crown inside Vault 92K." + filler[:400] + " Finally, the inspector checked what Detective Mara Vance had locked inside the emerald")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")

    demo_variants = [
        ("full (orig k=3.0)",       fits["full"],    "orig",    0.50, 3.00),
        ("full+mpoe(.0625) k=1.15", r_full_m0625,    "perslot", 0.50, 1.15),
        ("lean6_ag2+mpoe(.0625)",   r_lean6_m0625,   "perslot", 0.50, 1.15),
        ("full+mpoe(.0625) no_ov",  r_full_m0625,    "none",    0.50, 0.00),
    ]
    print("\n[4] DEMO GENERATION (clean decoding)")
    orig_overlay = infer_mod._apply_mem_overlay
    try:
        for vnm, fr, ov_m, ag_th, kap in demo_variants:
            def _ov_wrap(
                p_mix, hit, ag, ag1_h, ag_bi_h, ag_base_h,
                p_tok_base_h, p_tok_rec_h, p_dmh32_h, p_dmh64_h, ff,
                _m=ov_m, _ag=ag_th, _kap=kap,
            ):
                return apply_mem_overlay_variant(
                    p_mix, hit, ag1_h, ag_bi_h, ag_base_h,
                    p_tok_base_h, p_tok_rec_h, p_dmh32_h, p_dmh64_h, ff,
                    mode=_m, ag_thresh=_ag, kappa=_kap,
                )

            infer_mod._apply_mem_overlay = _ov_wrap
            print(f"  === {vnm} ===")
            for pnm, prompt, nt, expect in (
                ("Recall", p_recall, 24, "Vault 47B"),
                ("OW",     p_ow,     24, "Vault 92K"),
                ("Open",   p_open,   40, None),
            ):
                utils.seed_all(cfg.seed + 55)
                txt, st_g = generate_text(m, fr, prompt, decode, n_tokens=nt, mode="clean", return_stats=True)
                ok_tag = "" if expect is None else (" [PASS]" if expect in txt else " [FAIL]")
                tok_s = nt / max(1e-6, st_g["total"])
                print(
                    f"    [{pnm:<6}{ok_tag} | nll={st_g['nll_raw']:.3f} | {tok_s:4.1f} tok/s]: {txt!r}"
                )
    finally:
        infer_mod._apply_mem_overlay = orig_overlay


if __name__ == "__main__":
    main()