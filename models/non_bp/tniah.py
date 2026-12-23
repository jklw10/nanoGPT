# models/non_bp/test_niah.py
import argparse
from dataclasses import replace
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
    _summarize_nll_metrics,
    fit_regime_em,
    generate_text,
    load_or_build_sppmi,
    load_or_train_nonbp_model,
)
from models.non_bp.test import fit_exact_mpoe_subset


def _keep_experts(names) -> list[int]:
    return [EXPERT_IDX[n] for n in names]


def _keep_agree(names) -> list[int]:
    return [META_IDX[n] for n in names]


def apply_mem_overlay_tuned(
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
    ag_thresh: float = 0.50,
    kappa: float = 3.0,
) -> torch.Tensor:
    ag1_h = ag1_h.unsqueeze(1)
    ag_bi_h = ag_bi_h.unsqueeze(1)
    ag_base_h = ag_base_h.unsqueeze(1)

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
def predict_from_fit_tuned(
    P_all: torch.Tensor,
    M_all: torch.Tensor,
    fit_res: dict,
    uni_p: torch.Tensor,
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
    if hit.any():
        p_mix = apply_mem_overlay_tuned(
            p_mix, hit,
            M_all[hit, META_IDX["agree_1_ctx"]],
            M_all[hit, META_IDX["agree_bi_ctx"]],
            M_all[hit, META_IDX["agree_1_base"]],
            P_all[hit, EXPERT_IDX["tok_base"], :],
            P_all[hit, EXPERT_IDX["tok_rec"], :],
            P_all[hit, EXPERT_IDX["dmh_uni"], :],
            P_all[hit, EXPERT_IDX["dmh_bi"], :],
            ff,
            ag_thresh=ag_thresh,
            kappa=kappa,
        )
    return p_mix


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
    """
    key_mode / val_mode:
      - 'unseen_hi': 25000..48000 excluding tokens already in row
      - 'rare': uni_cnt <= 20 excluding tokens already in row
      - 'common': 500..3000 (allowed to collide with prose!)
    """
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
def score_niah_cached(P_all, M_all, tgts, comp, uni_p, fit_res: dict, ag_thresh: float, kappa: float):
    pm = predict_from_fit_tuned(P_all, M_all, fit_res, uni_p, ag_thresh=ag_thresh, kappa=kappa)
    p_t = pm.gather(1, tgts.unsqueeze(1)).squeeze(1)
    p_c = pm.gather(1, comp.unsqueeze(1)).squeeze(1)
    acc = float((pm.argmax(dim=-1) == tgts).float().mean().item() * 100.0)
    win = float((p_t > p_c).float().mean().item() * 100.0)
    return acc, win


@torch.no_grad()
def sweep_overlay_ce(m: NonBPLM, val_batches, fit_res: dict, configs: list[tuple[float, float]], chunk: int = 256):
    fc = m._get_eval_cache()
    ff = _get_fast_fit_table(fit_res, m.dev)
    ag_cols_local = [c - META_IDX["agree_1_ctx"] for c in ff.agree_cols]
    suite, boost = fc.arc_suite, fc.boost_suite
    has_mpoe = ff.mpoe_weights is not None
    eps_fls = ff.mpoe_eps if has_mpoe else None

    nll_raw_l, pos_l = [], []
    nll_cfg_l = [[] for _ in configs]
    mod_cnt = [0 for _ in configs]
    hit_cnt = [0 for _ in configs]
    n_tot = 0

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
            p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), dim=-1) if has_mpoe else p_em

            yy_1 = vy_f[s:e].unsqueeze(1)
            mask_p4 = pos_t[s:e] >= 4
            n_tot += int(mask_p4.sum().item())
            nll_raw_l.append(-torch.log(p_mix.gather(1, yy_1).squeeze(1).clamp(min=1e-9)))
            pos_l.append(pos_t[s:e])

            for ci, (ag_th, kap) in enumerate(configs):
                hit = ag > ag_th
                hit_cnt[ci] += int((hit & mask_p4).sum().item())
                p_ov = p_mix
                if hit.any() and kap > 0.0:
                    n_h = int(hit.sum().item())
                    tok_h = nxt_c[hit]
                    p_tok_base_h = torch.zeros((n_h, fc.V), device=m.dev, dtype=torch.float32).scatter_add_(1, tok_h, A_b_sub[hit])
                    p_tok_rec_h = torch.zeros((n_h, fc.V), device=m.dev, dtype=torch.float32).scatter_add_(1, tok_h, A_c_sub[hit])
                    p_ov = apply_mem_overlay_tuned(
                        p_mix, hit,
                        ag_sel[hit, 0], ag_sel[hit, 1], ag_sel[hit, 2],
                        p_tok_base_h, p_tok_rec_h, p_d1[hit], p_dbi[hit], ff,
                        ag_thresh=ag_th, kappa=kap,
                    )
                    changed = (p_ov - p_mix).abs().max(dim=-1).values > 1e-7
                    mod_cnt[ci] += int((changed & mask_p4).sum().item())
                nll_cfg_l[ci].append(-torch.log(p_ov.gather(1, yy_1).squeeze(1).clamp(min=1e-9)))

    pos_all = torch.cat(pos_l)
    m_raw = _summarize_nll_metrics(torch.cat(nll_raw_l), pos_all)
    out = []
    for ci, (ag_th, kap) in enumerate(configs):
        mc = _summarize_nll_metrics(torch.cat(nll_cfg_l[ci]), pos_all)
        out.append({
            "ag_thresh": ag_th,
            "kappa": kap,
            "val_ce": mc["val_ce"],
            "delta_ce": mc["val_ce"] - m_raw["val_ce"],
            "gen": mc["gen"],
            "hit_pct": 100.0 * hit_cnt[ci] / max(1, n_tot),
            "mod_pct": 100.0 * mod_cnt[ci] / max(1, n_tot),
        })
    return m_raw, out


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Hard NIAH + Overlay CE Pareto Sweep")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--sppmi", type=str, default="data/SPPMI/sppmi_best.pt")
    ap.add_argument("--n-rows", type=int, default=64, help="Rows per NIAH test (multiple of 16)")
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

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb2048 = utils.get_get_batch(2048, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(12)]
    n_b512 = max(1, (args.n_rows + 15) // 16)
    rows512 = torch.cat([vx for vx, _ in val512[:n_b512]], dim=0)
    utils.seed_all(cfg.seed + 901)
    n_b2048 = max(1, (min(32, args.n_rows) + 7) // 8)
    rows2048 = torch.cat([gb2048("val", 2048)[0] for _ in range(n_b2048)], dim=0)

    Pc5, Mc5 = m.collect_all(calib512)
    Pv5, Mv5 = m.collect_all(val512)
    ag_all = list(DEFAULT_AGREE_COLS)
    ag_min = _keep_agree(("agree_bi_ctx", "agree_1_base"))

    r_full = fit_regime_em(Pc5, Mc5, Pv5, Mv5, cols=list(range(len(EXPERT_NAMES))), agree_meta_cols=ag_all)
    r_lean6 = fit_regime_em(
        Pc5, Mc5, Pv5, Mv5,
        cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "tok_base", "tok_rec")),
        agree_meta_cols=ag_min,
    )
    r_mpoe_0625 = fit_exact_mpoe_subset(m, calib512, val512, r_full, channels=(0, 1, 2, 3), eps_fls=0.0625, per_regime=True)
    r_lean6_mpoe = fit_exact_mpoe_subset(m, calib512, val512, r_lean6, channels=(0, 1, 2), eps_fls=0.0625, per_regime=True)

    # 1. Ablation-aligned + Hard NIAH suite @ T=512
    niah_cases_512 = [
        ("1t@10%",         dict(depth_ratio=0.10, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("1t@50%",         dict(depth_ratio=0.50, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("2t@10%",         dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("2t@50%",         dict(depth_ratio=0.50, contextual=True,  overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("OW(8->75)",      dict(depth_ratio=0.75, contextual=True,  overwrite=True,  stale_ratio=0.08, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("Rare_2t@10%",    dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="rare",      val_mode="rare")),
        ("late_OW(50->80)",dict(depth_ratio=0.80, contextual=True,  overwrite=True,  stale_ratio=0.50, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("comKey_2t@10%",  dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="common",    val_mode="unseen_hi")),
        ("comVal_1t@10%",  dict(depth_ratio=0.10, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="common")),
        ("comBoth_2t@10%", dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="common",    val_mode="common")),
    ]

    cached_512 = {}
    for i, (cnm, kw) in enumerate(niah_cases_512):
        utils.seed_all(cfg.seed + 1200 + i)
        cached_512[cnm] = build_niah_suite(m, rows512, n_rows=args.n_rows, **kw)

    print(f"\n[A] NIAH @ T=512 (N={args.n_rows} rows, ablation.py cases + hard cases | ag>0.50, kappa=1.15)")
    hdr = " | ".join(f"{cnm:>15}" for cnm, _ in niah_cases_512)
    print(f"  {'Model':<22} | {hdr}")
    print("  " + "-" * (25 + 18 * len(niah_cases_512)))
    for mnm, fr in (
        ("full (EM)", r_full),
        ("full+mpoe(0.0625)", r_mpoe_0625),
        ("lean_6h_ag2", r_lean6),
        ("lean6+mpoe(0.0625)", r_lean6_mpoe),
    ):
        vals = []
        for cnm, _ in niah_cases_512:
            acc, win = score_niah_cached(*cached_512[cnm], fr, ag_thresh=0.50, kappa=1.15)
            vals.append(f"{acc:5.1f}% ({win:5.1f}%)" if "OW" in cnm else f"{acc:14.1f}%")
        print(f"  {mnm:<22} | " + " | ".join(vals))

    # 2. Pareto Sweep of (ag_thresh, kappa) on OWT val512 CE vs NIAH
    ov_configs = [
        (0.50, 0.0),   # no overlay (raw)
        (0.50, 3.0),   # current default
        (0.50, 1.5),
        (0.50, 1.15),
        (0.65, 3.0),
        (0.65, 1.5),
        (0.65, 1.15),
        (0.75, 1.5),
    ]
    m_raw, ce_sweep = sweep_overlay_ce(m, val512, r_mpoe_0625, ov_configs)

    print(f"\n[B] OVERLAY PARETO SWEEP ON full+mpoe(0.0625) (raw val_ce={m_raw['val_ce']:.4f})")
    print(
        f"  {'ag_th':>5} | {'kappa':>5} | {'val_ce (Δraw)':>17} | {'hit%':>6} | {'mod%':>6} | "
        f"{'1t@50':>6} | {'2t@50':>6} | {'Rare2t':>6} | {'late_OW':>14} | {'comKey':>7}"
    )
    print("  " + "-" * 107)
    for row in ce_sweep:
        ag_th, kap = row["ag_thresh"], row["kappa"]
        a_1t50, _ = score_niah_cached(*cached_512["1t@50%"], r_mpoe_0625, ag_th, kap)
        a_2t50, _ = score_niah_cached(*cached_512["2t@50%"], r_mpoe_0625, ag_th, kap)
        a_rare, _ = score_niah_cached(*cached_512["Rare_2t@10%"], r_mpoe_0625, ag_th, kap)
        l_ow, l_w = score_niah_cached(*cached_512["late_OW(50->80)"], r_mpoe_0625, ag_th, kap)
        c_k, _ = score_niah_cached(*cached_512["comKey_2t@10%"], r_mpoe_0625, ag_th, kap)
        print(
            f"  {ag_th:5.2f} | {kap:5.2f} | {row['val_ce']:7.4f} ({row['delta_ce']:+7.4f}) | "
            f"{row['hit_pct']:5.2f}% | {row['mod_pct']:5.2f}% | "
            f"{a_1t50:5.1f}% | {a_2t50:5.1f}% | {a_rare:5.1f}% | {l_ow:5.1f}% ({l_w:5.1f}%) | {c_k:6.1f}%"
        )

    # 3. T=2048 zero-shot check matching ablation.py [6b] + hard cases
    n2k = rows2048.shape[0]
    niah_cases_2048 = [
        ("1t@10%",         dict(depth_ratio=0.10, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("1t@50%",         dict(depth_ratio=0.50, contextual=False, overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("2t@10%",         dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("OW(8->75)",      dict(depth_ratio=0.75, contextual=True,  overwrite=True,  stale_ratio=0.08, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("late_OW(50->80)",dict(depth_ratio=0.80, contextual=True,  overwrite=True,  stale_ratio=0.50, key_mode="unseen_hi", val_mode="unseen_hi")),
        ("comKey_2t@10%",  dict(depth_ratio=0.10, contextual=True,  overwrite=False, key_mode="common",    val_mode="unseen_hi")),
    ]
    cached_2048 = {}
    for i, (cnm, kw) in enumerate(niah_cases_2048):
        utils.seed_all(cfg.seed + 2200 + i)
        cached_2048[cnm] = build_niah_suite(m, rows2048, n_rows=n2k, batch_eval=8, **kw)

    print(f"\n[C] NIAH @ T=2048 ZERO-SHOT (N={n2k} rows) on full+mpoe(0.0625)")
    for ag_th, kap in ((0.50, 0.0), (0.50, 3.0), (0.50, 1.15), (0.65, 1.5)):
        vals = []
        for cnm, _ in niah_cases_2048:
            acc, win = score_niah_cached(*cached_2048[cnm], r_mpoe_0625, ag_th, kap)
            vals.append(f"{cnm}={acc:5.1f}%" + (f"({win:4.1f}%)" if "OW" in cnm else ""))
        print(f"  ag>{ag_th:.2f}, kappa={kap:4.2f} | " + " | ".join(vals))

    # 4. Generation check matching ablation.py [4] (Recall, OW, Open)
    enc = tiktoken.get_encoding("gpt2")
    filler = " The regional committee reviewed quarterly logistics across several warehouses before publishing its annual operational report on Tuesday morning." * 12
    p_recall = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler + " Later that night the inspector opened the vault where Detective Mara Vance had locked the emerald")
    p_ow = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler[:400] + " Wait, updated order: Detective Mara Vance locked the emerald crown inside Vault 92K." + filler[:400] + " Finally, the inspector checked what Detective Mara Vance had locked inside the emerald")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")

    print("\n[D] GENERATION CHECK (ablation.py prompts | clean decoding)")
    orig_overlay = infer_mod._apply_mem_overlay
    try:
        for lbl, fr, ag_th, kap in (
            ("full+mpoe k=3.00", r_mpoe_0625, 0.50, 3.0),
            ("full+mpoe k=1.15", r_mpoe_0625, 0.50, 1.15),
            ("full+mpoe no_ov",  r_mpoe_0625, 0.50, 0.0),
            ("lean6+mpoe k=1.15", r_lean6_mpoe, 0.50, 1.15),
        ):
            def _ov_wrap(
                p_mix, hit, ag, ag1_h, ag_bi_h, ag_base_h,
                p_tok_base_h, p_tok_rec_h, p_dmh32_h, p_dmh64_h, ff,
                _ag=ag_th, _kap=kap,
            ):
                if _kap <= 0.0:
                    return p_mix
                return apply_mem_overlay_tuned(
                    p_mix, hit, ag1_h, ag_bi_h, ag_base_h,
                    p_tok_base_h, p_tok_rec_h, p_dmh32_h, p_dmh64_h, ff,
                    ag_thresh=_ag, kappa=_kap,
                )

            infer_mod._apply_mem_overlay = _ov_wrap
            print(f"  -- {lbl} --")
            for pnm, prompt, nt in (("Recall", p_recall, 24), ("OW", p_ow, 24), ("Open", p_open, 40)):
                utils.seed_all(cfg.seed + 55)
                txt, st_g = generate_text(m, fr, prompt, decode, n_tokens=nt, mode="clean", return_stats=True)
                print(f"    [{pnm:<6} | nll_raw={st_g['nll_raw']:.3f} nll_pen={st_g['nll_pen']:.3f}]: {txt!r}")
    finally:
        infer_mod._apply_mem_overlay = orig_overlay


if __name__ == "__main__":
    main()