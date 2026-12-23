# models/non_bp/infer.py
from dataclasses import dataclass
import math
import os
import time
import torch
import torch.nn.functional as F

from models.non_bp.archelpers import (
    _surprisal_beta,
    arc_prefill_states,
    arc_step_views,
    extract_multi_views,
    _smooth_softsign,
)
from models.non_bp.backbone import (
    NonBPBackbone,
    NonBPConfig,
    _get_causal_exp_mat,
    _get_spiral_freqs,
    _portal_params,
    load_or_build_sppmi,
    _load_or_train_backbone,
    _train_backbone,
)
from models.non_bp.triton_utils import HAS_TRITON, flash_lse

# 12 pure-continuous experts: 7 base/mem + 4 arc-cone heads + 1 boosted continuous PoE
EXPERT_NAMES = (
    "flow",
    "flow_soft",
    "tok_base",
    "tok_rec",
    "dmh_uni",
    "dmh_bi",
    "doc_uni",
    "arc_seq",
    "arc_class",
    "arc_skip",
    "arc_all",
    "poe_final",
)
EXPERT_IDX: dict[str, int] = {name: i for i, name in enumerate(EXPERT_NAMES)}

META_NAMES = (
    "pos",
    "end_sc",
    "seq_sc",
    "r2e_sc",
    "agree_1_ctx",
    "agree_bi_ctx",
    "agree_1_base",
)
META_IDX: dict[str, int] = {name: i for i, name in enumerate(META_NAMES)}

DEFAULT_AGREE_COLS: list[int] = [
    META_IDX["agree_1_ctx"],
    META_IDX["agree_bi_ctx"],
    META_IDX["agree_1_base"],
]


@dataclass
class FastDecodeState:
    t_cur: int
    s_prev: torch.Tensor
    zf_prev: torch.Tensor
    vf_prev: torch.Tensor
    hub_acc: torch.Tensor
    e_last: torch.Tensor
    w1: torch.Tensor

    p_fl_T: torch.Tensor
    p_rep_base_T: torch.Tensor
    p_rep_ctx_T: torch.Tensor
    p_tok_next: torch.Tensor

    g_fl_hist: torch.Tensor
    g_rep_base_hist: torch.Tensor
    g_rep_ctx_hist: torch.Tensor
    g_tok_next_hist: torch.Tensor

    fl_curr: torch.Tensor
    rep_base_curr: torch.Tensor
    rep_ctx_curr: torch.Tensor

    S_1_base: torch.Tensor
    S_bi_base: torch.Tensor
    k_last_1: torch.Tensor
    hid_last_1: torch.Tensor
    beta_last_1: torch.Tensor
    k_last_bi: torch.Tensor
    hid_last_bi: torch.Tensor
    beta_last_bi: torch.Tensor

    arc_h_raw: torch.Tensor
    arc_hs_raw: torch.Tensor
    arc_ds_ema: torch.Tensor
    arc_s: torch.Tensor

    p_mix: torch.Tensor
    meta_c: torch.Tensor


def _eval_flow_params(d_fl: int, T_cur: int) -> tuple[float, float]:
    T_fl = float(max(2, T_cur))
    tau_soft = math.sqrt(2.0 * math.log(T_fl) / float(d_fl))
    doc_decay = 1.0 - 1.0 / (math.sqrt(T_fl) * math.log(T_fl))
    return tau_soft, doc_decay


def _tok_rep_params(T_cur: int, d_fl: int):
    T_fl = float(max(2, T_cur))
    alpha = max(0.5 + 0.5 / math.sqrt(float(d_fl)), 1.0 - math.sqrt(2.0 * math.log(T_fl) / float(d_fl)))
    d_base = (d_fl // 3) * 2 + d_fl
    d_ctx = (d_fl // 3) * 4 + d_fl
    temp_b = 1.0 / math.sqrt(float(d_base))
    temp_c = 1.0 / math.sqrt(float(d_ctx))
    m_alibi = temp_c * math.sqrt(math.log(T_fl))
    return alpha, temp_b, temp_c, m_alibi


def em_simplex(P: torch.Tensor, max_iters: int = 500, kl_tol: float = 1e-7) -> torch.Tensor:
    E = P.shape[1]
    P64 = P.double().clamp(min=0.0)
    w = torch.full((E,), 1.0 / E, device=P.device, dtype=torch.float64)
    for it in range(max_iters):
        mix = (P64 @ w).clamp(min=1e-12)
        w_next = w * (P64 / mix.unsqueeze(1)).mean(dim=0)
        w_next = w_next / w_next.sum().clamp(min=1e-12)
        if it > 5 and (w_next * torch.log((w_next / w.clamp(min=1e-12)).clamp(min=1e-12))).sum().item() < kl_tol:
            return w_next.float()
        w = w_next
    return w.float()


def empirical_dirichlet_precision(cnt: torch.Tensor, prior_p: torch.Tensor) -> float:
    p_mle = cnt / cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)
    d2 = ((p_mle - prior_p.unsqueeze(0)) ** 2).sum(dim=-1).mean().item()
    return float((1.0 - (prior_p ** 2).sum().item()) / max(1e-4, d2))


def _regime_masks(
    end_sc: torch.Tensor,
    seq_sc: torch.Tensor,
    r2e_sc: torch.Tensor,
    ag: torch.Tensor | None,
    q_end: float,
    q_seq: float,
    q_r2e: float,
) -> list[torch.Tensor]:
    end_hi = end_sc >= q_end
    seq_hi = seq_sc >= q_seq
    r2e_hi = r2e_sc >= q_r2e
    base = [
        seq_hi & end_hi,
        seq_hi & (~end_hi),
        (~seq_hi) & end_hi & r2e_hi,
        (~seq_hi) & end_hi & (~r2e_hi),
        (~seq_hi) & (~end_hi) & r2e_hi,
        (~seq_hi) & (~end_hi) & (~r2e_hi),
    ]
    if ag is None:
        return base
    ag_hi = ag >= 0.50
    ag_lo = ~ag_hi
    return [ag_hi & r2e_hi, ag_hi & (~r2e_hi)] + [ag_lo & msk for msk in base]


def make_quantile_regimes(M_ref: torch.Tensor, agree_meta_cols: list[int] | None = None):
    agree_cols = list(DEFAULT_AGREE_COLS) if agree_meta_cols is None else list(agree_meta_cols)
    end_c, seq_c, r2e_c = META_IDX["end_sc"], META_IDX["seq_sc"], META_IDX["r2e_sc"]
    q_end = float(M_ref[:, end_c].median().item()) if M_ref.shape[0] else 0.0
    q_seq = float(M_ref[:, seq_c].median().item()) if M_ref.shape[0] else 0.0
    q_r2e = float(M_ref[:, r2e_c].median().item()) if M_ref.shape[0] else 0.0
    names = FastFitTable.REGIME_ORDER_AG if agree_cols else FastFitTable.REGIME_ORDER_BASE

    def fn(M: torch.Tensor):
        ag = M[:, agree_cols].max(dim=1).values if agree_cols else None
        return list(zip(names, _regime_masks(M[:, end_c], M[:, seq_c], M[:, r2e_c], ag, q_end, q_seq, q_r2e)))

    fn.q_end, fn.q_seq, fn.q_r2e = q_end, q_seq, q_r2e
    return fn


def _mpoe_eps_float(eps_raw) -> float:
    return float(eps_raw[0] if isinstance(eps_raw, (tuple, list)) else eps_raw)


def _summarize_nll_metrics(nll: torch.Tensor, pos: torch.Tensor) -> dict:
    m_vals = torch.stack([
        nll[pos >= 4].mean(),
        nll[(pos >= 16) & (pos < 64)].mean(),
        nll[(pos >= 64) & (pos < 256)].mean(),
        nll[(pos >= 256) & (pos < 512)].mean(),
        nll[pos >= 512].mean() if (pos >= 512).any() else torch.tensor(float("nan"), device=nll.device),
    ]).tolist()
    t_max = int(pos.max().item())
    return {
        "val_ce": m_vals[0], "b_16_63": m_vals[1], "b_64_255": m_vals[2], "b_256_511": m_vals[3], "b_512p": m_vals[4],
        "gen": float(nll[pos == t_max].mean().item()),
        "t_max": t_max,
    }


def _build_meta_c(
    dev: torch.device,
    B: int,
    pos_val: float,
    end_sc: torch.Tensor,
    seq_sc: torch.Tensor,
    r2e_sc: torch.Tensor,
    A_ctx: torch.Tensor,
    A_base: torch.Tensor,
    p_d1: torch.Tensor,
    p_dbi: torch.Tensor,
    tok_next_hist: torch.Tensor,
) -> torch.Tensor:
    p_d1_hist = p_d1.gather(1, tok_next_hist)
    meta_c = torch.zeros((B, len(META_NAMES)), device=dev, dtype=torch.float32)
    meta_c[:, META_IDX["pos"]] = pos_val
    meta_c[:, META_IDX["end_sc"]], meta_c[:, META_IDX["seq_sc"]], meta_c[:, META_IDX["r2e_sc"]] = end_sc, seq_sc, r2e_sc
    meta_c[:, META_IDX["agree_1_ctx"]] = (A_ctx * p_d1_hist).sum(dim=-1)
    meta_c[:, META_IDX["agree_bi_ctx"]] = (A_ctx * p_dbi.gather(1, tok_next_hist)).sum(dim=-1)
    meta_c[:, META_IDX["agree_1_base"]] = (A_base * p_d1_hist).sum(dim=-1)
    return meta_c


class FastEvalCache:
    def __init__(self, m: "NonBPLM"):
        self.dev = m.dev
        self.V, self.dr, self.d_fast = m.cfg.vocab_size, m.cfg.d_rand, m.cfg.d_rand // 2
        self.uni_p = (m.uni_cnt / m.uni_cnt.sum()).contiguous()
        b_tok = torch.log(self.uni_p.clamp(min=1e-9))
        self.b_tok_bf = (b_tok - b_tok.mean()).bfloat16().contiguous()
        self.E_val_dmh = m.E_val_dmh
        self.E_val_bf = m.E_val_dmh.bfloat16().contiguous()
        self.E_val_t_bf = self.E_val_bf.T.contiguous()
        self.lp_vec = -torch.log(self.uni_p.clamp(min=1e-9))
        self.lp_mu = (self.uni_p * self.lp_vec).sum()
        _, _, self.spiral_a, self.spiral_b = _get_spiral_freqs(self.d_fast, self.dev, block_size=m.cfg.block_size)
        self.arc_suite = m.arc_suite
        self.boost_suite = m.boost_suite


class FastFitTable:
    REGIME_ORDER_AG = (
        "ag_hi_r2_hi",
        "ag_hi_r2_lo",
        "ag_lo_seq_hi_end_hi",
        "ag_lo_seq_hi_end_lo",
        "ag_lo_seq_lo_end_hi_r2_hi",
        "ag_lo_seq_lo_end_hi_r2_lo",
        "ag_lo_seq_lo_end_lo_r2_hi",
        "ag_lo_seq_lo_end_lo_r2_lo",
    )
    REGIME_ORDER_BASE = (
        "seq_hi_end_hi",
        "seq_hi_end_lo",
        "seq_lo_end_hi_r2_hi",
        "seq_lo_end_hi_r2_lo",
        "seq_lo_end_lo_r2_hi",
        "seq_lo_end_lo_r2_lo",
    )

    def __init__(self, fit_res: dict, dev: torch.device):
        self.cols = fit_res["cols"]
        raw_ag = fit_res.get("agree_meta_cols")
        self.agree_cols = list(DEFAULT_AGREE_COLS) if raw_ag is None else list(raw_ag)
        self.has_agree = len(self.agree_cols) > 0
        reg_fn = fit_res["regimes_fn"]
        self.q_end = float(fit_res.get("q_end", getattr(reg_fn, "q_end", 0.0)))
        self.q_seq = float(fit_res.get("q_seq", getattr(reg_fn, "q_seq", 0.0)))
        self.q_r2e = float(fit_res.get("q_r2e", getattr(reg_fn, "q_r2e", 0.0)))

        order = self.REGIME_ORDER_AG if self.has_agree else self.REGIME_ORDER_BASE
        W_tab = torch.zeros((len(order), len(EXPERT_NAMES)), device=dev, dtype=torch.float32)
        cols_t = torch.tensor(self.cols, device=dev, dtype=torch.long)
        for r_i, rnm in enumerate(order):
            W_tab[r_i, cols_t] = fit_res["w"][rnm].to(dev)
        self.W_table = W_tab
        self.W_table_cols = W_tab[:, cols_t].contiguous()
        mw = fit_res.get("mpoe_weights")
        self.mpoe_weights = torch.tensor(mw, device=dev, dtype=torch.float32) if mw is not None else None
        self.mpoe_eps = _mpoe_eps_float(fit_res.get("mpoe_eps", 0.5))
        cols_set = set(self.cols)
        self.has_base = EXPERT_IDX["tok_base"] in cols_set
        self.has_rec = EXPERT_IDX["tok_rec"] in cols_set
        self.has_d32 = EXPERT_IDX["dmh_uni"] in cols_set
        self.has_d64 = EXPERT_IDX["dmh_bi"] in cols_set

    def masks_from_cols(self, end_sc: torch.Tensor, seq_sc: torch.Tensor, r2e_sc: torch.Tensor, ag: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            _regime_masks(end_sc, seq_sc, r2e_sc, ag if self.has_agree else None, self.q_end, self.q_seq, self.q_r2e),
            dim=1,
        ).float()

    def _regime_masks(self, M_all: torch.Tensor) -> torch.Tensor:
        end_sc, seq_sc, r2e_sc = M_all[:, META_IDX["end_sc"]], M_all[:, META_IDX["seq_sc"]], M_all[:, META_IDX["r2e_sc"]]
        ag = M_all[:, self.agree_cols].max(dim=1).values if self.has_agree else torch.zeros_like(end_sc)
        return self.masks_from_cols(end_sc, seq_sc, r2e_sc, ag)

    def regime_weights_and_ids(self, M_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masks = self._regime_masks(M_all)
        return masks @ self.W_table, masks.argmax(dim=1)

    def regime_weights_cols_and_ids(self, M_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masks = self._regime_masks(M_all)
        return masks @ self.W_table_cols, masks.argmax(dim=1)


def _get_fast_fit_table(fit_res: dict, dev: torch.device) -> FastFitTable:
    fft = fit_res.get("_fast_fit_table")
    if fft is None or fft.W_table.device != dev:
        fft = FastFitTable(fit_res, dev)
        fit_res["_fast_fit_table"] = fft
    return fft


def _apply_ngram_block(pm: torch.Tensor, ctx_t: torch.Tensor, n: int) -> torch.Tensor:
    if n < 2 or ctx_t.shape[1] < n:
        return pm
    V, k = pm.shape[-1], n - 1
    match = (ctx_t[:, :-1].unfold(1, k, 1) == ctx_t[:, -k:].unsqueeze(1)).all(dim=-1)
    if not match.any():
        return pm
    buf = F.pad(pm, (0, 1))
    buf.scatter_(1, torch.where(match, ctx_t[:, k:], V), 0.0)
    out = buf[:, :V]
    bad = out.sum(dim=-1) <= 1e-12
    if bad.any():
        out[bad] = pm[bad]
    return out


def _apply_decode_penalties(pm: torch.Tensor, gen_hist_t: torch.Tensor, prompt_t: torch.Tensor, rep_penalty: float, ngram_all_not_mem: int, is_mem: bool) -> torch.Tensor:
    pm = pm.clone()
    L = gen_hist_t.shape[1]
    if L > 0 and rep_penalty != 1.0:
        tail = gen_hist_t[:, max(0, L - 24):]
        pm.scatter_(1, tail, pm.gather(1, tail) * rep_penalty)
    pm = _apply_ngram_block(pm, gen_hist_t, 3)
    if not is_mem and ngram_all_not_mem >= 2:
        pm = _apply_ngram_block(pm, torch.cat([prompt_t.expand(pm.shape[0], -1), gen_hist_t], dim=1), ngram_all_not_mem)
    return pm / pm.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def _apply_mem_overlay(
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

    kappa = 1.15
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


def _mpoe_log4(
    p_em: torch.Tensor,
    p_fls: torch.Tensor,
    p_tr: torch.Tensor,
    p_all: torch.Tensor,
    uni_p: torch.Tensor,
    eps_fls: float,
) -> torch.Tensor:
    # 4-channel MPoE: [p_em, p_fls_sm, p_tok_rec_sm, p_all_cones_sm]
    return torch.stack([
        torch.log(p_em.clamp(min=1e-9)),
        torch.log(((1.0 - eps_fls) * p_fls + eps_fls * uni_p).clamp(min=1e-9)),
        torch.log((0.75 * p_tr + 0.25 * uni_p).clamp(min=1e-9)),
        torch.log((0.98 * p_all + 0.02 * uni_p).clamp(min=1e-9)),
    ], dim=0)


def _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s: int, e: int):
    h_cones = [suite.hidden_for(nm, fd, s, e) for nm in suite.active_names]
    h_all = suite.all_w[0] * h_cones[0]
    for i in range(1, len(h_cones)):
        h_all = h_all + suite.all_w[i] * h_cones[i]
    U_t_bf = suite.basis.U_c_bf.T
    log_pi = suite.basis.log_pi_f.unsqueeze(0)

    def _sm(h: torch.Tensor) -> torch.Tensor:
        return F.softmax((h.bfloat16() @ U_t_bf).float() + log_pi, dim=-1)

    p_seq, p_cls, p_skp, p_all = _sm(h_cones[1]), _sm(h_cones[2]), _sm(h_cones[3]), _sm(h_all)
    if boost is not None:
        p_poe = _sm(boost.hidden_from_parts(h_cones, vf_arc, s, e, pvs=pvs))
    else:
        p_poe = p_all
    return p_seq, p_cls, p_skp, p_all, p_poe


@torch.no_grad()
def _bank_probs_arc_and_poe(
    suite,
    boost,
    fd: dict,
    vf_arc: dict[str, torch.Tensor],
    pvs,
    idx_pos,
    bank_idx: torch.Tensor,
    bank_valid: torch.Tensor,
    log_mult: torch.Tensor,
    vy_m: torch.Tensor,
    vy_slot_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    sub_fd = {nm: {k: v[idx_pos] for k, v in d.items()} for nm, d in fd.items()}
    B_m = vy_m.shape[0]
    K_b = bank_idx.numel()
    h_cones = [suite.hidden_for(nm, sub_fd, 0, B_m) for nm in suite.active_names]
    h_all = suite.all_w[0] * h_cones[0]
    for i in range(1, len(h_cones)):
        h_all = h_all + suite.all_w[i] * h_cones[i]
    if boost is not None:
        vf_m = {k: v[idx_pos] for k, v in vf_arc.items()}
        pvs_m = [{nm: (a[idx_pos], b[idx_pos]) for nm, (a, b) in pv.items()} for pv in pvs]
        h_poe = boost.hidden_from_parts(h_cones, vf_m, 0, B_m, pvs=pvs_m)
    else:
        h_poe = h_all

    h_list = (h_cones[1], h_cones[2], h_cones[3], h_all, h_poe)
    p_m_b = torch.empty((5, B_m, K_b), device=vy_m.device, dtype=torch.float32)
    p_m_vy = torch.empty((5, B_m), device=vy_m.device, dtype=torch.float32)
    U_b = suite.basis.U_c_bf[bank_idx]
    U_v = suite.basis.U_c_bf[vy_m]
    log_pi_b = suite.basis.log_pi_f[bank_idx].unsqueeze(0)
    log_pi_vy = suite.basis.log_pi_f[vy_m]
    for m_i, h in enumerate(h_list):
        log_b = (h.bfloat16() @ U_b.T).float() + log_pi_b
        log_vy = (h * U_v.float()).sum(dim=-1) + log_pi_vy
        lse_b = torch.logsumexp(log_b + log_mult.unsqueeze(0), dim=-1, keepdim=True)
        p_m_b[m_i] = (log_b - lse_b).masked_fill(~bank_valid.unsqueeze(0), -1e9).exp()
        lse_vy = torch.where(vy_slot_pos, lse_b[:, 0], torch.logaddexp(lse_b[:, 0], log_vy))
        p_m_vy[m_i] = torch.exp(log_vy - lse_vy)
    return p_m_b, p_m_vy


def _krein_query(q: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    split = (q.shape[-1] * 3) // 4
    if h.ndim == 2:
        return (q[:, :split] @ h[:split, :]) - 0.5 * F.relu(-(q[:, split:] @ h[split:, :]))
    return torch.bmm(q.unsqueeze(1)[:, :, :split], h[:, :, :split].transpose(1, 2)).squeeze(1) - 0.5 * F.relu(
        -torch.bmm(q.unsqueeze(1)[:, :, split:], h[:, :, split:].transpose(1, 2)).squeeze(1)
    )


def _doc_decay_weights(doc_decay: float, T_cur: int, B: int, dev: torch.device) -> torch.Tensor:
    w_doc = doc_decay ** torch.arange(T_cur - 1, 0, -1, device=dev, dtype=torch.float32)
    return (w_doc / w_doc.sum().clamp(min=1e-6)).unsqueeze(0).expand(B, -1)


def _agree_triple(A_c: torch.Tensor, A_b: torch.Tensor, p_d1: torch.Tensor, p_dbi: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    p_d1_nxt = p_d1.gather(1, nxt)
    return torch.stack([
        (A_c * p_d1_nxt).sum(dim=-1),
        (A_c * p_dbi.gather(1, nxt)).sum(dim=-1),
        (A_b * p_d1_nxt).sum(dim=-1),
    ], dim=1)


class NonBPLM(NonBPBackbone):
    """Pure-continuous NonBPLM: arc cones + multi-round PosTan boost, single flow pipeline, dual-head DMH memory."""

    @torch.no_grad()
    def _refresh_eval_cache(self):
        if not self._dirty_eval_cache:
            return
        if self.M_flow is None:
            self.rebuild_clusters_from_ring()
        uni_p = self.uni_cnt / self.uni_cnt.sum()

        p_fl = self.flow_cnt + empirical_dirichlet_precision(self.flow_cnt, uni_p) * uni_p.unsqueeze(0)
        self.flow_probs = (p_fl / p_fl.sum(dim=-1, keepdim=True)).bfloat16()

        self._dirty_eval_cache = False
        self._fast_eval_cache = FastEvalCache(self)

    def _get_eval_cache(self) -> FastEvalCache:
        self._refresh_eval_cache()
        if self._fast_eval_cache is None:
            self._fast_eval_cache = FastEvalCache(self)
        return self._fast_eval_cache

    def _build_tok_reps(self, e_seq: torch.Tensor, e_prev: torch.Tensor, fl: torch.Tensor, T_cur: int):
        alpha, temp_b, temp_c, m_alibi = _tok_rep_params(T_cur, fl.shape[-1])
        rep_base = F.normalize(torch.cat([math.sqrt(alpha) * e_seq, math.sqrt(1.0 - alpha) * fl], dim=-1), dim=-1)
        w_e = math.sqrt(alpha / 2.0)
        rep_ctx = F.normalize(torch.cat([w_e * e_seq, w_e * e_prev, math.sqrt(1.0 - alpha) * fl], dim=-1), dim=-1)
        return rep_base, rep_ctx, temp_b, temp_c, m_alibi

    def _tok_attention_mats(self, e_seq: torch.Tensor, fl: torch.Tensor):
        T = e_seq.shape[1]
        e_prev = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        rep_base, rep_ctx, temp_b, temp_c, m_alibi = self._build_tok_reps(e_seq, e_prev, fl, T)
        mask_lt = torch.tril(torch.ones((T, T), device=self.dev, dtype=torch.bool), diagonal=-1)
        j_ramp = m_alibi * (torch.arange(T, device=self.dev, dtype=torch.float32) / max(1.0, float(T))).unsqueeze(0)
        sim_b = torch.bmm(rep_base, rep_base.transpose(1, 2)).masked_fill(~mask_lt.unsqueeze(0), -1e4)
        sim_c = (torch.bmm(rep_ctx, rep_ctx.transpose(1, 2)) + j_ramp).masked_fill(~mask_lt.unsqueeze(0), -1e4)
        A_base = F.softmax(sim_b / temp_b, dim=-1); A_base[:, 0, :] = 0.0
        A_ctx = F.softmax(sim_c / temp_c, dim=-1); A_ctx[:, 0, :] = 0.0
        return A_base, A_ctx, mask_lt

    def _dmh_decay(self, T: int, bigram: bool) -> float:
        if self.cfg.dmh_decay is None:
            return 1.0 - (0.5 if bigram else 1.0) / float(T)
        return self.cfg.dmh_bi_decay if bigram else self.cfg.dmh_decay

    @staticmethod
    def _dmh_head_id(tok: torch.Tensor, prev: torch.Tensor | None, H: int, bigram: bool) -> torch.Tensor:
        h = tok * 2654435761
        if bigram:
            h = h ^ (prev * 2246822519)
        return (h >> 16) & (H - 1)

    @staticmethod
    def _dmh_update(S: torch.Tensor, k: torch.Tensor, pred: torch.Tensor, V_next: torch.Tensor, beta: torch.Tensor, decay: float) -> torch.Tensor:
        return decay * S + beta.view(-1, 1, 1) * ((V_next - pred).unsqueeze(-1) * k.unsqueeze(1))

    def _dmh_bigram_key(self, tok: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.E_rand[tok] * torch.roll(self.E_rand[prev], 1, dims=-1), dim=-1)

    def _dmh_probs(self, rt: torch.Tensor, E_val_t_bf: torch.Tensor, b_tok_bf: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.dmh_scale * (rt.bfloat16() @ E_val_t_bf) + self.dmh_prior_lam * b_tok_bf, dim=-1, dtype=torch.float32)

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
        return K, head_ids, _surprisal_beta(vx, uni_p)

    def _dmh_bucket_indices(self, head_ids: torch.Tensor, B: int, H: int):
        b_off = (torch.arange(B, device=self.dev) * H).unsqueeze(1)
        flat_h = (b_off + head_ids).reshape(-1)
        order = torch.argsort(flat_h, stable=True)
        counts = torch.bincount(flat_h, minlength=B * H)
        L_max = int(counts.max().item())
        if L_max == 0:
            return None, None, 0
        offsets = torch.cumsum(counts, dim=0) - counts
        pos_in_h = torch.arange(flat_h.numel(), device=self.dev) - torch.repeat_interleave(offsets, counts, output_size=flat_h.numel())
        idx_mat = torch.full((B * H, L_max), -1, device=self.dev, dtype=torch.long)
        idx_mat[flat_h[order], pos_in_h] = order
        return idx_mat, idx_mat >= 0, L_max

    @torch.no_grad()
    def _fast_dmh_scan_last(self, fc: FastEvalCache, vx: torch.Tensor, bigram: bool):
        B, T = vx.shape
        H = self.cfg.dmh_bi_heads if bigram else self.cfg.dmh_heads
        decay, dh = self._dmh_decay(T, bigram), self.cfg.d_rand
        K, head_ids, write_beta = self._dmh_params(vx, fc.uni_p, bigram)
        V_seq = fc.E_val_dmh[vx]
        S = torch.zeros((B, H, dh, dh), device=self.dev, dtype=torch.float32)
        if T > 1:
            idx_mat, valid, L_max = self._dmh_bucket_indices(head_ids[:, :-1], B, H)
            if L_max > 0:
                idx_safe = idx_mat.clamp(min=0)
                b_idx, t_idx = idx_safe // (T - 1), idx_safe % (T - 1)
                K_pad, V_pad, beta_pad = K[b_idx, t_idx], V_seq[b_idx, t_idx + 1], write_beta[b_idx, t_idx]
                S_flat = S.view(B * H, dh, dh)
                for l in range(L_max):
                    kl = K_pad[:, l, :]
                    pred = torch.bmm(S_flat, kl.unsqueeze(-1)).squeeze(-1)
                    S_next = self._dmh_update(S_flat, kl, pred, V_pad[:, l, :], beta_pad[:, l], decay)
                    S_flat.copy_(torch.where(valid[:, l].view(-1, 1, 1), S_next, S_flat))
        rt = torch.bmm(S[torch.arange(B, device=self.dev), head_ids[:, -1]], K[:, -1, :].unsqueeze(-1)).squeeze(-1)
        p_d = self._dmh_probs(rt, fc.E_val_t_bf, fc.b_tok_bf)
        return S, p_d, K[:, -1].clone(), head_ids[:, -1].clone(), write_beta[:, -1].clone()

    @torch.no_grad()
    def _dmh_scan_ret(self, vx: torch.Tensor, uni_p: torch.Tensor, bigram: bool) -> torch.Tensor:
        B, T = vx.shape
        H = self.cfg.dmh_bi_heads if bigram else self.cfg.dmh_heads
        decay, dh = self._dmh_decay(T, bigram), self.cfg.d_rand
        K, head_ids, write_beta = self._dmh_params(vx, uni_p, bigram)
        if T <= 1:
            return torch.zeros((B, T, dh), device=self.dev, dtype=torch.float32)
        idx_mat, valid, L_max = self._dmh_bucket_indices(head_ids, B, H)
        if L_max == 0:
            return torch.zeros((B, T, dh), device=self.dev, dtype=torch.float32)
        V_seq = self.E_val_dmh[vx]
        idx_safe = idx_mat.clamp(min=0)
        K_pad = K.reshape(B * T, dh)[idx_safe]
        V_pad = torch.cat([V_seq[:, 1:], V_seq[:, :1]], dim=1).reshape(B * T, dh)[idx_safe]
        beta_pad = write_beta.reshape(B * T)[idx_safe]
        S_flat = torch.zeros((B * H, dh, dh), device=self.dev, dtype=torch.float32)
        ret_pad = torch.empty((B * H, L_max, dh), device=self.dev, dtype=torch.float32)
        for l in range(L_max):
            kl = K_pad[:, l, :]
            rt = torch.bmm(S_flat, kl.unsqueeze(-1)).squeeze(-1)
            ret_pad[:, l, :] = rt
            if l < L_max - 1:
                S_flat = self._dmh_update(S_flat, kl, rt, V_pad[:, l, :], beta_pad[:, l], decay)
        ret_flat = torch.empty((B * T, dh), device=self.dev, dtype=torch.float32)
        ret_flat[idx_mat[valid]] = ret_pad[valid]
        return ret_flat.view(B, T, dh)

    @torch.no_grad()
    def _dmh_scan_batch(self, vx, vy, uni_p, b_tok_bf, E_val_bf, A_ctx, A_base, bigram: bool):
        B, T = vx.shape
        ret_f = self._dmh_scan_ret(vx, uni_p, bigram).reshape(-1, self.cfg.d_rand)
        yy_f = vy.reshape(-1)
        next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
        N = B * T
        if ret_f.is_cuda and HAS_TRITON:
            ret_bf = ret_f.bfloat16().contiguous()
            lse = flash_lse(ret_bf, E_val_bf, b_tok_bf, scale=self.dmh_scale, bias_scale=self.dmh_prior_lam)
            logit_y = self.dmh_scale * (ret_bf.float() * E_val_bf[yy_f].float()).sum(dim=-1) + self.dmh_prior_lam * b_tok_bf[yy_f].float()
            p_y = torch.exp(logit_y - lse)

            ag_ctx = torch.empty((N,), device=self.dev, dtype=torch.float32)
            ag_base = torch.empty((N,), device=self.dev, dtype=torch.float32) if A_base is not None else None
            b_chk = max(1, (16 * 512 * 512) // max(1, T * T))
            ret_3d = ret_bf.view(B, T, -1)
            lse_2d = lse.view(B, T)
            for bs in range(0, B, b_chk):
                be = min(B, bs + b_chk)
                nt_c = next_tok[bs:be]
                logits_c = self.dmh_scale * torch.bmm(ret_3d[bs:be].float(), E_val_bf[nt_c].float().transpose(1, 2))
                logits_c.add_(self.dmh_prior_lam * b_tok_bf[nt_c].float().unsqueeze(1))
                p_ctx = torch.exp(logits_c - lse_2d[bs:be].unsqueeze(-1))
                ag_ctx[bs * T : be * T] = (A_ctx[bs:be] * p_ctx).sum(dim=-1).reshape(-1)
                if ag_base is not None:
                    ag_base[bs * T : be * T] = (A_base[bs:be] * p_ctx).sum(dim=-1).reshape(-1)
            return p_y, ag_ctx, ag_base

        E_val_t_bf = E_val_bf.T.contiguous()
        A_c_flat = A_ctx.reshape(N, T)
        A_b_flat = A_base.reshape(N, T) if A_base is not None else None
        p_y = torch.empty((N,), device=self.dev, dtype=torch.float32)
        ag_ctx = torch.empty((N,), device=self.dev, dtype=torch.float32)
        ag_base = torch.empty((N,), device=self.dev, dtype=torch.float32) if A_base is not None else None
        for s in range(0, N, 1024):
            e = min(N, s + 1024)
            p_d = self._dmh_probs(ret_f[s:e], E_val_t_bf, b_tok_bf)
            p_y[s:e] = p_d.gather(1, yy_f[s:e].unsqueeze(1)).squeeze(1)
            p_ctx = p_d.gather(1, next_tok[torch.arange(s, e, device=self.dev) // T])
            ag_ctx[s:e] = (A_c_flat[s:e] * p_ctx).sum(dim=-1)
            if ag_base is not None:
                ag_base[s:e] = (A_b_flat[s:e] * p_ctx).sum(dim=-1)
        return p_y, ag_ctx, ag_base

    def _combine_experts_vec(
        self, fc: FastEvalCache, W: torch.Tensor,
        p_flow, p_d1, p_dbi,
        p_arc_seq, p_arc_cls, p_arc_skp, p_arc_all, p_poe,
        tok_next_hist, A_soft, w_doc, A_base, A_ctx,
        eps_fls: float | None = None,
    ):
        B, V, dev = W.shape[0], fc.V, self.dev

        p_em = (
            W[:, EXPERT_IDX["flow"]].unsqueeze(1) * p_flow
            + W[:, EXPERT_IDX["dmh_uni"]].unsqueeze(1) * p_d1
            + W[:, EXPERT_IDX["dmh_bi"]].unsqueeze(1) * p_dbi
            + W[:, EXPERT_IDX["arc_seq"]].unsqueeze(1) * p_arc_seq
            + W[:, EXPERT_IDX["arc_class"]].unsqueeze(1) * p_arc_cls
            + W[:, EXPERT_IDX["arc_skip"]].unsqueeze(1) * p_arc_skp
            + W[:, EXPERT_IDX["arc_all"]].unsqueeze(1) * p_arc_all
            + W[:, EXPERT_IDX["poe_final"]].unsqueeze(1) * p_poe
        )
        p_em.scatter_add_(1, tok_next_hist, (
            W[:, EXPERT_IDX["flow_soft"]].unsqueeze(1) * A_soft
            + W[:, EXPERT_IDX["doc_uni"]].unsqueeze(1) * w_doc
            + W[:, EXPERT_IDX["tok_base"]].unsqueeze(1) * A_base
            + W[:, EXPERT_IDX["tok_rec"]].unsqueeze(1) * A_ctx
        ))

        if eps_fls is None:
            return p_em, None

        p_fls = torch.zeros((B, V), device=dev, dtype=torch.float32)
        p_fls.scatter_add_(1, tok_next_hist, A_soft)
        p_tr = torch.zeros((B, V), device=dev, dtype=torch.float32)
        p_tr.scatter_add_(1, tok_next_hist, A_ctx)
        return p_em, _mpoe_log4(p_em, p_fls, p_tr, p_arc_all, fc.uni_p.unsqueeze(0), eps_fls)

    @torch.no_grad()
    def _flow_cluster_probs(self, fl):
        vf, if_ = self._kvars_topk_with(self._kvars_cache, fl, k_top=4)
        return (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).float()

    @torch.no_grad()
    def collect_all(self, batches):
        fc = self._get_eval_cache()
        if fc.arc_suite is None or fc.boost_suite is None:
            raise RuntimeError("Checkpoint has no arc_suite/boost_suite; retrain backbone with use_arc_cones=True and use_boost=True.")
        uni_p, b_tok_bf, E_val_bf = fc.uni_p, fc.b_tok_bf, fc.E_val_bf
        suite, boost = fc.arc_suite, fc.boost_suite
        P_list, M_list = [], []
        for vx, vy in batches:
            B, T = vx.shape
            _, fl, e_seq = self.encode_coupled_flows(vx)
            A_base, A_ctx, A_soft, W_doc, next_tok, mask_lt = self._prep_chunk_attn(vx, fl, e_seq)
            match = ((next_tok.unsqueeze(1) == vy.unsqueeze(2)) & mask_lt.unsqueeze(0)).float()
            p_fl_soft = (A_soft * match).sum(dim=-1).reshape(-1)
            p_doc_uni = (W_doc.unsqueeze(0) * match).sum(dim=-1).reshape(-1)
            p_tf_base = (A_base * match).sum(dim=-1).reshape(-1)
            p_tok_rec = (A_ctx * match).sum(dim=-1).reshape(-1)

            p_d1, ag1_c, ag1_b = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_bf, A_ctx, A_base, bigram=False)
            p_dbi, agbi_c, _ = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_bf, A_ctx, None, bigram=True)

            fl_f, vy_f = fl.reshape(-1, fl.shape[-1]), vy.reshape(-1)
            N = vy_f.numel()
            pf_y = torch.empty((N,), device=self.dev)
            for s in range(0, N, 1024):
                e = min(N, s + 1024)
                yy_c = vy_f[s:e].unsqueeze(1)
                vf, if_ = self._kvars_topk_with(self._kvars_cache, fl_f[s:e], k_top=4)
                pf_y[s:e] = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).gather(1, yy_c).squeeze(1).float()

            vw = extract_multi_views(self, vx, uni_p)
            vf_arc = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
            fd = suite.make_batch_feats(vf_arc)
            pvs = boost.prep_views(vf_arc)
            end_sc = fd["Cone_End"]["top1_sc"]
            seq_sc = fd["Cone_Seq"]["top1_sc"]
            r2e_sc = boost.r2e_score(pvs)

            p_arc_seq = torch.empty((N,), device=self.dev)
            p_arc_cls = torch.empty((N,), device=self.dev)
            p_arc_skp = torch.empty((N,), device=self.dev)
            p_arc_all = torch.empty((N,), device=self.dev)
            p_poe = torch.empty((N,), device=self.dev)
            for s in range(0, N, 256):
                e = min(N, s + 256)
                yy_c = vy_f[s:e].unsqueeze(1)
                ps, pc, pk, pa, pp = _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s, e)
                p_arc_seq[s:e] = ps.gather(1, yy_c).squeeze(1)
                p_arc_cls[s:e] = pc.gather(1, yy_c).squeeze(1)
                p_arc_skp[s:e] = pk.gather(1, yy_c).squeeze(1)
                p_arc_all[s:e] = pa.gather(1, yy_c).squeeze(1)
                p_poe[s:e] = pp.gather(1, yy_c).squeeze(1)

            pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
            expert_map = {
                "flow": pf_y, "flow_soft": p_fl_soft,
                "tok_base": p_tf_base, "tok_rec": p_tok_rec,
                "dmh_uni": p_d1, "dmh_bi": p_dbi, "doc_uni": p_doc_uni,
                "arc_seq": p_arc_seq, "arc_class": p_arc_cls,
                "arc_skip": p_arc_skp, "arc_all": p_arc_all,
                "poe_final": p_poe,
            }
            meta_map = {
                "pos": pos_t.float(),
                "end_sc": end_sc,
                "seq_sc": seq_sc,
                "r2e_sc": r2e_sc,
                "agree_1_ctx": ag1_c,
                "agree_bi_ctx": agbi_c,
                "agree_1_base": ag1_b,
            }
            P_list.append(torch.stack([expert_map[k] for k in EXPERT_NAMES], dim=1))
            M_list.append(torch.stack([meta_map[k] for k in META_NAMES], dim=1))
        return torch.cat(P_list, dim=0), torch.cat(M_list, dim=0)

    @torch.no_grad()
    def full_dist_at_last(self, vx: torch.Tensor):
        fc = self._get_eval_cache()
        if fc.arc_suite is None or fc.boost_suite is None:
            raise RuntimeError("Checkpoint has no arc_suite/boost_suite; retrain backbone with use_arc_cones=True and use_boost=True.")
        B, T = vx.shape
        assert T >= 4, "Need at least 4 context tokens"
        _, fl, e_seq = self.encode_coupled_flows(vx)
        _, p_d1, _, _, _ = self._fast_dmh_scan_last(fc, vx, bigram=False)
        _, p_dbi, _, _, _ = self._fast_dmh_scan_last(fc, vx, bigram=True)
        e_prev = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        rep_base, rep_ctx, temp_b, temp_c, m_alibi = self._build_tok_reps(e_seq, e_prev, fl, T)
        tau_soft, doc_decay = _eval_flow_params(fl.shape[-1], T)
        j_ramp = m_alibi * (torch.arange(T - 1, device=self.dev, dtype=torch.float32) / max(1.0, float(T - 1))).unsqueeze(0)

        fl_curr, fl_hist = fl[:, -1], fl[:, :-1]
        tok_next_hist = vx[:, 1:]
        V = fc.V

        P_all = torch.zeros((B, len(EXPERT_NAMES), V), device=self.dev, dtype=torch.float32)
        P_all[:, EXPERT_IDX["flow"], :] = self._flow_cluster_probs(fl_curr)

        t_last = torch.tensor([T - 1], device=self.dev, dtype=torch.long)
        vw = extract_multi_views(self, vx, fc.uni_p, t_idx=t_last)
        vf_arc = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
        fd = fc.arc_suite.make_batch_feats(vf_arc)
        pvs = fc.boost_suite.prep_views(vf_arc)
        p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(fc.arc_suite, fc.boost_suite, fd, vf_arc, pvs, 0, B)
        P_all[:, EXPERT_IDX["arc_seq"], :] = p_seq
        P_all[:, EXPERT_IDX["arc_class"], :] = p_cls
        P_all[:, EXPERT_IDX["arc_skip"], :] = p_skp
        P_all[:, EXPERT_IDX["arc_all"], :] = p_all
        P_all[:, EXPERT_IDX["poe_final"], :] = p_poe

        sim_fl = _krein_query(fl_curr, fl_hist)
        P_all[:, EXPERT_IDX["flow_soft"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_soft, dim=-1))
        P_all[:, EXPERT_IDX["doc_uni"], :].scatter_add_(1, tok_next_hist, _doc_decay_weights(doc_decay, T, B, self.dev))

        A_base = F.softmax(torch.bmm(rep_base[:, -1].unsqueeze(1), rep_base[:, :-1].transpose(1, 2)).squeeze(1) / temp_b, dim=-1)
        A_ctx = F.softmax((torch.bmm(rep_ctx[:, -1].unsqueeze(1), rep_ctx[:, :-1].transpose(1, 2)).squeeze(1) + j_ramp) / temp_c, dim=-1)
        P_all[:, EXPERT_IDX["tok_base"], :].scatter_add_(1, tok_next_hist, A_base)
        P_all[:, EXPERT_IDX["tok_rec"], :].scatter_add_(1, tok_next_hist, A_ctx)
        P_all[:, EXPERT_IDX["dmh_uni"], :], P_all[:, EXPERT_IDX["dmh_bi"], :] = p_d1, p_dbi

        end_sc = fd["Cone_End"]["top1_sc"]
        seq_sc = fd["Cone_Seq"]["top1_sc"]
        r2e_sc = fc.boost_suite.r2e_score(pvs)
        meta_c = _build_meta_c(
            self.dev, B, float(T - 1), end_sc, seq_sc, r2e_sc,
            A_ctx, A_base, p_d1, p_dbi, tok_next_hist,
        )
        return P_all, meta_c

    def _step_flow(self, fc: FastEvalCache, s_prev, zf_prev, vf_prev, hub_acc, e_last, tok_new: torch.Tensor, update_hub: bool = True):
        B, dr, d_fast = tok_new.shape[0], fc.dr, fc.d_fast
        e_new = self.E_base[tok_new]
        u_p, v_p = s_prev[:, 0::2], s_prev[:, 1::2]
        uc = e_new[:, 0::2] + fc.spiral_a * u_p - fc.spiral_b * v_p
        vc = e_new[:, 1::2] + fc.spiral_b * u_p + fc.spiral_a * v_p
        s_new = torch.stack([uc, vc], dim=-1).reshape(B, dr)

        t_norm = 1.0 + 0.5 + (1.0 / 6.0)
        pair_bind = _smooth_softsign(e_new * e_last, delta=1.0 / float(dr))
        zf_new = F.normalize(s_new[:, :d_fast] + (2.0 / math.sqrt(float(d_fast))) * pair_bind[:, :d_fast], dim=-1)
        vf_new = zf_new - zf_prev
        af_new = vf_new - vf_prev
        tau_flow = F.normalize(torch.cat([(1.0 / t_norm) * zf_new, (0.5 / t_norm) * vf_new, ((1.0 / 6.0) / t_norm) * af_new], dim=-1), dim=-1)

        tau_portal, hub_decay, hub_couple = _portal_params(self.C_portal.shape[0], tau_flow.shape[-1])
        hub_dec = hub_decay * hub_acc
        w_hub = F.softmax(self._krein_score(tau_flow, self.C_portal) / tau_portal, dim=-1)
        fl_new = F.normalize(tau_flow + hub_couple * (w_hub.unsqueeze(-1) * hub_dec).sum(dim=1), dim=-1)
        hub_acc_new = (hub_dec + w_hub.unsqueeze(-1) * tau_flow.unsqueeze(1)) if update_hub else None
        return e_new, s_new, zf_new, vf_new, fl_new, hub_acc_new

    def _prep_chunk_attn(self, vx: torch.Tensor, fl: torch.Tensor, e_seq: torch.Tensor):
        T = vx.shape[1]
        tau_soft, doc_decay = _eval_flow_params(fl.shape[-1], T)
        A_base, A_ctx, mask_lt = self._tok_attention_mats(e_seq, fl)
        next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
        sim_fl = self._krein_pair_batch(fl).masked_fill(~mask_lt.unsqueeze(0), -1e4)
        A_soft = F.softmax(sim_fl / tau_soft, dim=-1); A_soft[:, 0, :] = 0.0
        W_doc = _get_causal_exp_mat(max(T, 512), doc_decay, strict=True, device=self.dev)[:T, :T]
        W_doc = W_doc / W_doc.sum(dim=-1).clamp(min=1e-6).unsqueeze(1)
        W_doc[0] = 0.0
        return A_base, A_ctx, A_soft, W_doc, next_tok, mask_lt

    def _prep_batch_ctx(self, fc: FastEvalCache, vx: torch.Tensor, vy: torch.Tensor):
        B, T = vx.shape
        suite, boost = fc.arc_suite, fc.boost_suite
        _, fl, e_seq = self.encode_coupled_flows(vx)
        A_base, A_ctx, A_soft, W_doc, next_tok, _ = self._prep_chunk_attn(vx, fl, e_seq)
        ret1 = self._dmh_scan_ret(vx, fc.uni_p, bigram=False).reshape(-1, self.cfg.d_rand)
        retbi = self._dmh_scan_ret(vx, fc.uni_p, bigram=True).reshape(-1, self.cfg.d_rand)
        fl_f, vy_f = fl.reshape(-1, fl.shape[-1]), vy.reshape(-1)
        pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
        vw = extract_multi_views(self, vx, fc.uni_p)
        vf_arc = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
        fd = suite.make_batch_feats(vf_arc)
        pvs = boost.prep_views(vf_arc) if boost is not None else None
        end_all = fd["Cone_End"]["top1_sc"]
        seq_all = fd["Cone_Seq"]["top1_sc"]
        r2e_all = boost.r2e_score(pvs) if pvs is not None else torch.zeros_like(end_all)
        return (
            B, T, A_base, A_ctx, A_soft, W_doc, next_tok,
            ret1, retbi, fl_f, vy_f, pos_t,
            vf_arc, fd, pvs, end_all, seq_all, r2e_all,
        )

    @torch.no_grad()
    def stream_em_and_poe_chunks(self, batches, fit_res: dict, eps_fls: float = 0.5, chunk: int = 256):
        fc = self._get_eval_cache()
        ff = _get_fast_fit_table(fit_res, self.dev)
        ag_cols_local = [c - META_IDX["agree_1_ctx"] for c in ff.agree_cols]
        suite, boost = fc.arc_suite, fc.boost_suite

        for vx, vy in batches:
            (
                B, T, A_base, A_ctx, A_soft, W_doc, next_tok,
                ret1, retbi, fl_f, vy_f, pos_t,
                vf_arc, fd, pvs, end_all, seq_all, r2e_all,
            ) = self._prep_batch_ctx(fc, vx, vy)
            N = vy_f.numel()

            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                idx_pos = torch.arange(s, e, device=self.dev)
                b_ix, t_ix = idx_pos // T, idx_pos % T
                nxt_c = next_tok[b_ix]

                p_d1 = self._dmh_probs(ret1[s:e], fc.E_val_t_bf, fc.b_tok_bf)
                p_dbi = self._dmh_probs(retbi[s:e], fc.E_val_t_bf, fc.b_tok_bf)

                A_c_sub, A_b_sub = A_ctx[b_ix, t_ix], A_base[b_ix, t_ix]
                ag_sel = _agree_triple(A_c_sub, A_b_sub, p_d1, p_dbi, nxt_c)

                end_s, seq_s, r2e_s = end_all[s:e], seq_all[s:e], r2e_all[s:e]
                ag = ag_sel[:, ag_cols_local].max(dim=1).values if ff.has_agree else torch.zeros_like(end_s)
                masks = ff.masks_from_cols(end_s, seq_s, r2e_s, ag)
                reg_id, W = masks.argmax(dim=1), masks @ ff.W_table

                p_flow = self._flow_cluster_probs(fl_f[s:e])
                p_seq, p_cls, p_skp, p_all, p_poe = _arc_predict_with_poe(suite, boost, fd, vf_arc, pvs, s, e)

                _, L_4 = self._combine_experts_vec(
                    fc, W,
                    p_flow, p_d1, p_dbi,
                    p_seq, p_cls, p_skp, p_all, p_poe,
                    nxt_c, A_soft[b_ix, t_ix], W_doc[t_ix],
                    A_b_sub, A_c_sub, eps_fls=eps_fls,
                )
                yield L_4, vy_f[s:e], reg_id, pos_t[s:e]

    @torch.no_grad()
    def _fast_eval_and_predict(
        self, fc: FastEvalCache, ff: FastFitTable,
        p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
        g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
        e_curr, fl_curr, e_prev, p_d1, p_dbi, vf_arc: dict[str, torch.Tensor], T_cur: int,
    ):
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
        hit = ag > 0.50
        if hit.any():
            n_hit = int(hit.sum().item())
            tok_h = tok_next_hist[hit]
            p_tok_base_h = torch.zeros((n_hit, V), device=dev, dtype=torch.float32)
            p_tok_base_h.scatter_add_(1, tok_h, A_base[hit])
            p_tok_rec_h = torch.zeros((n_hit, V), device=dev, dtype=torch.float32)
            p_tok_rec_h.scatter_add_(1, tok_h, A_ctx[hit])
            p_mix = _apply_mem_overlay(
                p_mix, hit, ag,
                meta_c[hit, META_IDX["agree_1_ctx"]],
                meta_c[hit, META_IDX["agree_bi_ctx"]],
                meta_c[hit, META_IDX["agree_1_base"]],
                p_tok_base_h, p_tok_rec_h, p_d1[hit], p_dbi[hit], ff,
            )
        return p_mix, meta_c, rep_base_curr, rep_ctx_curr

    @torch.no_grad()
    def _fast_prefill_state(self, fc: FastEvalCache, ff: FastFitTable, vx: torch.Tensor) -> FastDecodeState:
        B, T = vx.shape
        assert B == 1 and T >= 4
        _, fl, e_seq, (s_last, zf_last, vf_last, hub_acc, e_last) = self.encode_coupled_flows(vx, return_state=True)
        S_1, p_d1, k1, h1, b1 = self._fast_dmh_scan_last(fc, vx, bigram=False)
        S_bi, p_dbi, kbi, hbi, bbi = self._fast_dmh_scan_last(fc, vx, bigram=True)
        e_prev_seq = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        rep_base, rep_ctx, *_ = self._build_tok_reps(e_seq, e_prev_seq, fl, T)

        p_fl_T, p_rep_base_T, p_rep_ctx_T = fl[0, :-1].T.contiguous(), rep_base[0, :-1].T.contiguous(), rep_ctx[0, :-1].T.contiguous()
        p_tok_next = vx[:, 1:].clone()
        g_fl_hist = torch.empty((1, 0, fl.shape[-1]), device=self.dev, dtype=torch.float32)
        g_rep_base_hist = torch.empty((1, 0, rep_base.shape[-1]), device=self.dev, dtype=torch.float32)
        g_rep_ctx_hist = torch.empty((1, 0, rep_ctx.shape[-1]), device=self.dev, dtype=torch.float32)
        g_tok_next_hist = torch.empty((1, 0), device=self.dev, dtype=torch.long)

        vf_arc, h_raw_l, hs_raw_l, ds_ema_l, s_arc_l = arc_prefill_states(self, vx, fc.uni_p)

        p_mix, meta_c, _, _ = self._fast_eval_and_predict(
            fc, ff,
            p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
            g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
            e_seq[:, -1], fl[:, -1], e_seq[:, -2], p_d1, p_dbi, vf_arc, T,
        )
        return FastDecodeState(
            t_cur=T, s_prev=s_last, zf_prev=zf_last, vf_prev=vf_last, hub_acc=hub_acc, e_last=e_last,
            w1=vx[:, -1].clone(),
            p_fl_T=p_fl_T, p_rep_base_T=p_rep_base_T, p_rep_ctx_T=p_rep_ctx_T, p_tok_next=p_tok_next,
            g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist, g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
            fl_curr=fl[:, -1].clone(), rep_base_curr=rep_base[:, -1].clone(), rep_ctx_curr=rep_ctx[:, -1].clone(),
            S_1_base=S_1, S_bi_base=S_bi, k_last_1=k1, hid_last_1=h1, beta_last_1=b1,
            k_last_bi=kbi, hid_last_bi=hbi, beta_last_bi=bbi,
            arc_h_raw=h_raw_l, arc_hs_raw=hs_raw_l, arc_ds_ema=ds_ema_l, arc_s=s_arc_l,
            p_mix=p_mix, meta_c=meta_c,
        )

    @torch.no_grad()
    def _fast_step_state(self, fc: FastEvalCache, ff: FastFitTable, st: FastDecodeState, tok_new: torch.Tensor, lookahead: bool = False):
        B = tok_new.shape[0]
        decay1, decay_bi = self._dmh_decay(st.t_cur, False), self._dmh_decay(st.t_cur, True)
        V_next = fc.E_val_dmh[tok_new]

        S_h1 = st.S_1_base[0, st.hid_last_1]
        pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
        S_1_upd = self._dmh_update(S_h1, st.k_last_1, pred1, V_next, st.beta_last_1, decay1)

        S_hbi = st.S_bi_base[0, st.hid_last_bi]
        pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
        S_bi_upd = self._dmh_update(S_hbi, st.k_last_bi, pred_bi, V_next, st.beta_last_bi, decay_bi)

        h_new_1 = self._dmh_head_id(tok_new, None, self.cfg.dmh_heads, False)
        h_new_bi = self._dmh_head_id(tok_new, st.w1, self.cfg.dmh_bi_heads, True)
        if lookahead:
            S_read_1 = torch.where((h_new_1 == st.hid_last_1).view(B, 1, 1), S_1_upd, st.S_1_base[0, h_new_1])
            S_read_bi = torch.where((h_new_bi == st.hid_last_bi).view(B, 1, 1), S_bi_upd, st.S_bi_base[0, h_new_bi])
        else:
            b_ar = torch.arange(B, device=self.dev)
            st.S_1_base[b_ar, st.hid_last_1], st.S_bi_base[b_ar, st.hid_last_bi] = S_1_upd, S_bi_upd
            S_read_1, S_read_bi = st.S_1_base[b_ar, h_new_1], st.S_bi_base[b_ar, h_new_bi]

        e_new, s_new, zf_new, vf_new, fl_new, hub_acc_new = self._step_flow(
            fc, st.s_prev, st.zf_prev, st.vf_prev, st.hub_acc, st.e_last, tok_new, update_hub=(not lookahead)
        )

        k_new_1 = self.E_rand[tok_new]
        rt1 = torch.bmm(S_read_1, k_new_1.unsqueeze(-1)).squeeze(-1)
        p_d1 = self._dmh_probs(rt1, fc.E_val_t_bf, fc.b_tok_bf)

        k_new_bi = self._dmh_bigram_key(tok_new, st.w1)
        rtbi = torch.bmm(S_read_bi, k_new_bi.unsqueeze(-1)).squeeze(-1)
        p_dbi = self._dmh_probs(rtbi, fc.E_val_t_bf, fc.b_tok_bf)

        b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)
        vf_arc_step, h_raw_step, hs_raw_step, ds_ema_step, s_arc_step = arc_step_views(
            self, st.arc_h_raw, st.arc_hs_raw, st.arc_ds_ema, st.arc_s, st.e_last, tok_new, b_new
        )

        g_fl_hist = torch.cat([st.g_fl_hist, st.fl_curr.unsqueeze(1)], dim=1)
        g_rep_base_hist = torch.cat([st.g_rep_base_hist, st.rep_base_curr.unsqueeze(1)], dim=1)
        g_rep_ctx_hist = torch.cat([st.g_rep_ctx_hist, st.rep_ctx_curr.unsqueeze(1)], dim=1)
        g_tok_next_hist = torch.cat([st.g_tok_next_hist.expand(B, -1), tok_new.unsqueeze(1)], dim=1)

        t_new = st.t_cur + 1
        p_mix, meta_c, rep_base_curr, rep_ctx_curr = self._fast_eval_and_predict(
            fc, ff,
            st.p_fl_T, st.p_rep_base_T, st.p_rep_ctx_T, st.p_tok_next,
            g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
            e_new, fl_new, st.e_last.expand(B, -1), p_d1, p_dbi, vf_arc_step, t_new,
        )
        if lookahead:
            return p_mix

        return FastDecodeState(
            t_cur=t_new, s_prev=s_new, zf_prev=zf_new, vf_prev=vf_new, hub_acc=hub_acc_new, e_last=e_new,
            w1=tok_new,
            p_fl_T=st.p_fl_T, p_rep_base_T=st.p_rep_base_T, p_rep_ctx_T=st.p_rep_ctx_T, p_tok_next=st.p_tok_next,
            g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist, g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
            fl_curr=fl_new, rep_base_curr=rep_base_curr, rep_ctx_curr=rep_ctx_curr,
            S_1_base=st.S_1_base, S_bi_base=st.S_bi_base, k_last_1=k_new_1, hid_last_1=h_new_1, beta_last_1=b_new,
            k_last_bi=k_new_bi, hid_last_bi=h_new_bi, beta_last_bi=b_new,
            arc_h_raw=h_raw_step, arc_hs_raw=hs_raw_step, arc_ds_ema=ds_ema_step, arc_s=s_arc_step,
            p_mix=p_mix, meta_c=meta_c,
        )


def train_nonbp_model(
    cfg: NonBPConfig,
    sppmi_uv,
    block_train: int | None = None,
    batch_train: int | None = None,
    max_iters: int | None = None,
    label: str = "model",
) -> tuple[NonBPLM, float]:
    return _train_backbone(cfg, sppmi_uv, block_train=block_train, batch_train=batch_train, max_iters=max_iters, label=label, model_cls=NonBPLM)


def load_or_train_nonbp_model(
    cfg: NonBPConfig,
    sppmi_uv,
    ckpt_path: str = "out/nonbp_trained_B64_2500.pt",
    force_retrain: bool = False,
    label: str = "model",
) -> tuple[NonBPLM, float]:
    return _load_or_train_backbone(cfg, sppmi_uv, ckpt_path=ckpt_path, force_retrain=force_retrain, label=label, model_cls=NonBPLM)


def fit_regime_em(
    Pc: torch.Tensor, Mc: torch.Tensor, Pv: torch.Tensor, Mv: torch.Tensor,
    cols: list[int] | None = None, agree_meta_cols: list[int] | None = None,
):
    cols = list(range(len(EXPERT_NAMES))) if cols is None else list(cols)
    agree_cols = list(DEFAULT_AGREE_COLS) if agree_meta_cols is None else list(agree_meta_cols)
    reg_fn = make_quantile_regimes(Mc, agree_meta_cols=agree_cols)
    Pc_s, Pv_s, E = Pc[:, cols], Pv[:, cols], len(cols)
    w_global = em_simplex(Pc_s)

    def shrink(cm_mask: torch.Tensor, w_parent: torch.Tensor) -> torch.Tensor:
        n_c = float(cm_mask.sum().item())
        if n_c <= 1.0:
            return w_parent
        P_sub = Pc_s[cm_mask]
        w_mle = em_simplex(P_sub)
        delta_emp = float((torch.log((P_sub @ w_mle).clamp(min=1e-12)).mean() - torch.log((P_sub @ w_parent).clamp(min=1e-12)).mean()).item())
        noise = float(E - 1) / (2.0 * n_c)
        signal = max(0.0, delta_emp - noise)
        if signal <= 0.0:
            return w_parent
        lam = signal / (signal + noise)
        return lam * w_mle + (1.0 - lam) * w_parent

    w_ag = shrink(Mc[:, agree_cols].max(dim=1).values >= 0.50, w_global) if agree_cols else w_global
    pv_mix = torch.empty((Pv.shape[0],), device=Pv.device, dtype=torch.float32)
    w_dict = {}
    for (rnm, cm), (_, vm) in zip(reg_fn(Mc), reg_fn(Mv)):
        wr = shrink(cm, w_ag if rnm.startswith("ag_hi_") else w_global)
        if vm.any():
            pv_mix[vm] = Pv_s[vm] @ wr
        w_dict[rnm] = wr

    out = _summarize_nll_metrics(-torch.log(pv_mix.clamp(min=1e-9)), Mv[:, META_IDX["pos"]])
    out.update({
        "cols": list(cols), "regimes_fn": reg_fn, "w": w_dict,
        "agree_meta_cols": list(agree_cols),
        "q_end": reg_fn.q_end, "q_seq": reg_fn.q_seq, "q_r2e": reg_fn.q_r2e,
    })
    return out


def _solve_nnqp(H_bar: torch.Tensor, g_bar: torch.Tensor, w0: torch.Tensor, iters: int = 250) -> torch.Tensor:
    H_reg = 0.5 * (H_bar + H_bar.T) + 1e-6 * torch.eye(w0.shape[0], device=H_bar.device, dtype=torch.float64)
    eta = 1.0 / float(torch.linalg.eigvalsh(H_reg)[-1].clamp(min=1e-6).item())
    w = w0.clone()
    for _ in range(iters):
        w = (w - eta * (g_bar + H_reg @ (w - w0))).clamp(min=0.0)
    return w


@torch.no_grad()
def eval_mpoe(m: NonBPLM, val_batches, fit_res_em: dict, mpoe_fit: dict, chunk_size: int = 256) -> dict:
    W_t = torch.tensor(mpoe_fit["mpoe_weights"], device=m.dev, dtype=torch.float32)
    eps_fls = _mpoe_eps_float(mpoe_fit["mpoe_eps"])
    nll_list, pos_list = [], []
    for L_4, vy_c, reg_id, pos_c in m.stream_em_and_poe_chunks(val_batches, fit_res_em, eps_fls=eps_fls, chunk=chunk_size):
        nll_list.append(F.cross_entropy((W_t[reg_id].T.unsqueeze(-1) * L_4).sum(dim=0), vy_c, reduction="none"))
        pos_list.append(pos_c)

    res = {k: v for k, v in fit_res_em.items() if k != "_fast_fit_table"}
    res.update(_summarize_nll_metrics(torch.cat(nll_list), torch.cat(pos_list)))
    res.update({"mpoe_weights": mpoe_fit["mpoe_weights"], "mpoe_eps": eps_fls})
    return res


def _agg_cluster_scores(coarse_scores: torch.Tensor, tau: float, agg_mode: str) -> torch.Tensor:
    probs = F.softmax(coarse_scores if tau == 1.0 else coarse_scores / tau, dim=-1)
    if agg_mode == "amax":
        return probs.amax(dim=1)
    if agg_mode == "sum":
        return probs.sum(dim=1)
    raise ValueError(f"Unknown zipf_agg_mode: {agg_mode}")


def _fast_spherical_kmeans(X: torch.Tensor, k: int, n_iters: int = 8) -> torch.Tensor:
    N = X.shape[0]
    if N <= k:
        return F.normalize(X.float(), dim=-1)
    C = F.normalize(X[torch.randperm(N, device=X.device)[:k]].float(), dim=-1)
    X_bf = X.bfloat16()
    for _ in range(n_iters):
        asg = (X_bf @ C.bfloat16().T).argmax(dim=-1)
        C_new = torch.zeros_like(C)
        C_new.index_add_(0, asg, X.float())
        empty = C_new.norm(dim=-1) < 1e-8
        if empty.any():
            n_e = int(empty.sum().item())
            C_new[empty] = X[torch.randperm(N, device=X.device)[:n_e]].float()
        C = F.normalize(C_new, dim=-1)
    return C


def _principal_axis_order(sub: torch.Tensor) -> torch.Tensor:
    centered = sub - sub.mean(dim=0, keepdim=True)
    v = torch.randn(sub.shape[1], device=sub.device, dtype=sub.dtype)
    v = v / (torch.linalg.norm(v) + 1e-9)
    for _ in range(3):
        v = centered.T @ (centered @ v)
        v = v / (torch.linalg.norm(v) + 1e-9)
    return torch.argsort(centered @ v)


def _split_into_m_leaves(W: torch.Tensor, idxs: torch.Tensor, m_leaves: int, out: list):
    if m_leaves <= 1:
        out.append(idxs)
        return
    n = idxs.shape[0]
    if n <= 1:
        out.append(idxs)
        for _ in range(m_leaves - 1):
            out.append(idxs.new_empty(0))
        return
    m_left = m_leaves // 2
    order = _principal_axis_order(W[idxs])
    half = (n * m_left) // m_leaves
    _split_into_m_leaves(W, idxs[order[:half]], m_left, out)
    _split_into_m_leaves(W, idxs[order[half:]], m_leaves - m_left, out)


class ZipfBiasRouter:
    """Balanced tree router + stratified w/o-rep IS, with offline cache support."""

    @torch.no_grad()
    def __init__(
        self,
        W_tok: torch.Tensor,
        uni_p: torch.Tensor,
        k_bank: int = 8192,
        k_heavy: int = 1024,
        depth: int = 10,
        k_coarse: int = 256,
        slack: float = 1.10,
        agg_mode: str = "sum",
        tau_q: float = 0.5,
        eps_unif: float = 0.08,
        cache_dir: str = "data/SPPMI",
        cache_tag: str = "dmh",
    ):
        self.dev = W_tok.device
        self.V = W_tok.shape[0]
        self.k_bank = min(k_bank, self.V)
        self.K_heavy = min(k_heavy, max(0, self.V - self.k_bank))
        self.agg_mode = agg_mode
        self.tau_q = tau_q
        self.eps_unif = eps_unif

        W_tok_n = F.normalize(W_tok.float(), dim=-1)
        bias = torch.log(uni_p.clamp(min=1e-9)).float()

        order = torch.argsort(uni_p, descending=True)
        self.heavy_idx = order[: self.K_heavy].contiguous()
        tail_vocab = order[self.K_heavy :].contiguous()
        V_tail = max(1, tail_vocab.numel())

        self.depth = depth if V_tail > 2048 else 4
        self.M = 1 << self.depth
        k_c = min(k_coarse, max(2, self.M // 2))

        cache_path = os.path.join(
            cache_dir,
            f"zipf_tree_{cache_tag}_d{self.depth}_k{self.k_bank}_c{k_c}_v{self.V}_dim{W_tok.shape[1]}.pt",
        )
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, map_location=self.dev, weights_only=True)
            self.S_bucket = int(cached["S_bucket"])
            self.leaf_tokens = cached["leaf_tokens"]
            self.leaf_valid = cached["leaf_valid"]
            self.leaf_counts = cached["leaf_counts"]
            self.leaf_centroids = cached["leaf_centroids"]
            self.leaf_bias_mean = cached["leaf_bias_mean"]
        else:
            W_tail = W_tok_n[tail_vocab]
            C_coarse = _fast_spherical_kmeans(W_tail, k=k_c)
            coarse_assign = (W_tail.bfloat16() @ C_coarse.bfloat16().T).argmax(dim=-1)
            k_actual = C_coarse.shape[0]
            counts = torch.bincount(coarse_assign, minlength=k_actual).cpu().tolist()

            S_bucket = math.ceil(slack * V_tail / self.M)
            while True:
                m_alloc = [math.ceil(c / S_bucket) if c > 0 else 0 for c in counts]
                if sum(m_alloc) <= self.M:
                    break
                S_bucket = math.ceil(S_bucket * 1.05)
            rem = self.M - sum(m_alloc)
            while rem > 0:
                best_c = max((c for c in range(k_actual) if counts[c] > 0), key=lambda c: counts[c] / m_alloc[c])
                m_alloc[best_c] += 1
                rem -= 1

            buckets = []
            for c in range(k_actual):
                if m_alloc[c] == 0:
                    continue
                idxs = (coarse_assign == c).nonzero(as_tuple=True)[0]
                _split_into_m_leaves(W_tail, idxs, m_alloc[c], buckets)

            self.S_bucket = S_bucket
            self.leaf_tokens = torch.zeros((self.M, S_bucket), device=self.dev, dtype=torch.long)
            self.leaf_valid = torch.zeros((self.M, S_bucket), device=self.dev, dtype=torch.bool)
            for lid, idxs in enumerate(buckets):
                cnt = idxs.shape[0]
                if cnt > 0:
                    self.leaf_tokens[lid, :cnt] = tail_vocab[idxs]
                    self.leaf_valid[lid, :cnt] = True

            self.leaf_counts = self.leaf_valid.sum(dim=1).long()
            mask_f = self.leaf_valid.unsqueeze(-1).float()
            denom = self.leaf_counts.unsqueeze(1).clamp(min=1).float()
            self.leaf_centroids = ((W_tok_n[self.leaf_tokens] * mask_f).sum(dim=1) / denom).float()
            self.leaf_bias_mean = ((bias[self.leaf_tokens] * mask_f.squeeze(-1)).sum(dim=1) / denom.squeeze(-1)).float()

            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save({
                "S_bucket": self.S_bucket,
                "leaf_tokens": self.leaf_tokens,
                "leaf_valid": self.leaf_valid,
                "leaf_counts": self.leaf_counts,
                "leaf_centroids": self.leaf_centroids,
                "leaf_bias_mean": self.leaf_bias_mean,
            }, cache_path)

        self.leaf_centroids_bf = self.leaf_centroids.T.bfloat16().contiguous()
        del self.leaf_centroids
        self.heavy_v = torch.ones_like(self.heavy_idx, dtype=torch.bool)
        self._in_ER = torch.zeros((self.V,), device=self.dev, dtype=torch.bool)
        self._in_A = torch.zeros((self.V,), device=self.dev, dtype=torch.bool)
        self._tok_to_bank = torch.full((self.V + 1,), -1, device=self.dev, dtype=torch.long)
        K_rem = max(1, self.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // self.S_bucket)
        self.P = min(self.M - 1, max(1, min((2 * K_rem) // (3 * self.S_bucket), max_p)))
        self.K_tail = max(1, self.k_bank - self.K_heavy - self.P * self.S_bucket)

    @torch.no_grad()
    def _route_core(self, h_chunks: torch.Tensor):
        P_routed, K_tail = self.P, self.K_tail
        C = h_chunks.shape[0]
        U = self.M - P_routed
        dev = self.dev

        coarse_scores = (h_chunks.bfloat16() @ self.leaf_centroids_bf).float() + self.leaf_bias_mean.view(1, 1, -1)
        route_scores = _agg_cluster_scores(coarse_scores, 1.0, self.agg_mode)
        sorted_c = torch.argsort(route_scores, dim=-1, descending=True)
        routed_c, unrouted_c = sorted_c[:, : P_routed], sorted_c[:, P_routed :]

        routed_idx = self.leaf_tokens[routed_c].reshape(C, -1)
        routed_valid = self.leaf_valid[routed_c].reshape(C, -1)

        q_scores_all = _agg_cluster_scores(coarse_scores, self.tau_q, "amax")
        unrouted_scores = torch.gather(q_scores_all, 1, unrouted_c)
        u_counts = self.leaf_counts[unrouted_c].float()
        active_u = u_counts > 0.0
        u_raw = torch.where(active_u, unrouted_scores.clamp(min=1e-9), 0.0)
        u_prob = u_raw / u_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        u_unif = active_u.float() / active_u.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        q = (1.0 - self.eps_unif) * u_prob + self.eps_unif * u_unif

        cap = u_counts / float(max(1, K_tail))
        for _ in range(3):
            over = (q - cap).clamp(min=0.0)
            q = torch.minimum(q, cap)
            rem_cap = (cap - q).clamp(min=0.0)
            rem_sum = rem_cap.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            q = q + over.sum(dim=-1, keepdim=True) * (rem_cap / rem_sum)

        cdf = torch.cumsum(q, dim=-1)
        cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
        u_draw = torch.rand((C, K_tail), device=dev)
        rand_u = torch.searchsorted(cdf, u_draw, right=True).clamp(max=U - 1)
        sorted_u, _ = torch.sort(rand_u, dim=1)
        ones_f = torch.ones((C, K_tail), dtype=torch.float32, device=dev)
        k_u = torch.zeros((C, U), dtype=torch.float32, device=dev).scatter_add_(1, sorted_u, ones_f).long()
        prefix = torch.cumsum(k_u, dim=1) - k_u
        pos_in_sorted = torch.arange(K_tail, dtype=torch.long, device=dev).unsqueeze(0)
        occ = pos_in_sorted - torch.gather(prefix, 1, sorted_u)

        chosen_u = torch.gather(unrouted_c, 1, sorted_u)
        chosen_q = torch.gather(q, 1, sorted_u).clamp(min=1e-9)
        chosen_k = torch.gather(k_u, 1, sorted_u)
        chosen_cnt = self.leaf_counts[chosen_u]

        u_shift = torch.floor(torch.rand((C, U), device=dev) * u_counts).long()
        chosen_shift = torch.gather(u_shift, 1, sorted_u)
        denom_u = torch.minimum(chosen_k, chosen_cnt).clamp(min=1)
        offset = (occ * chosen_cnt) // denom_u
        rand_s = (chosen_shift + offset) % chosen_cnt.clamp(min=1)

        tail_idx = self.leaf_tokens[chosen_u, rand_s]
        tail_valid = (chosen_cnt > 0) & (occ < chosen_cnt) & self.leaf_valid[chosen_u, rand_s]
        tail_weights = torch.where(
            chosen_cnt > 0,
            torch.maximum(chosen_k, chosen_cnt).float() / (chosen_q * float(max(1, K_tail))),
            0.0,
        )
        return routed_idx, routed_valid, tail_idx, tail_valid, tail_weights

    @torch.no_grad()
    def assemble_chunk_with_active(
        self,
        r_idx: torch.Tensor,
        r_val: torch.Tensor,
        t_idx: torch.Tensor,
        t_val: torch.Tensor,
        t_w: torch.Tensor,
        act_toks: torch.Tensor,
        pad_mult: int = 128,
    ):
        """Deduped 1D bank assembly from pre-routed batch tensors + input-side act_toks."""
        self._in_ER.zero_()
        self._in_ER[self.heavy_idx] = True
        self._in_ER[r_idx[r_val]] = True
        act_u = act_toks[~self._in_ER[act_toks]]
        act_v = torch.ones_like(act_u, dtype=torch.bool)

        self._in_A.zero_()
        self._in_A[act_u] = True
        t_val_clean = t_val & (~self._in_A[t_idx])

        bank_idx = torch.cat([self.heavy_idx, r_idx, act_u, t_idx], dim=0)
        bank_valid = torch.cat([self.heavy_v, r_val, act_v, t_val_clean], dim=0)
        exact_cut = self.heavy_idx.numel() + r_idx.numel() + act_u.numel()
        K_raw = bank_idx.numel()
        K_pad = ((K_raw + pad_mult - 1) // pad_mult) * pad_mult if pad_mult > 1 else K_raw
        if K_pad > K_raw:
            pad_n = K_pad - K_raw
            bank_idx = F.pad(bank_idx, (0, pad_n), value=0)
            bank_valid = F.pad(bank_valid, (0, pad_n), value=False)

        log_mult = torch.zeros((K_pad,), device=self.dev, dtype=torch.float32)
        log_mult[exact_cut:K_raw] = torch.log(t_w.clamp(min=1e-30))
        log_mult.masked_fill_(~bank_valid, -1e9)

        self._tok_to_bank.fill_(-1)
        pos_all = torch.arange(K_pad, device=self.dev, dtype=torch.long)
        safe_idx = torch.where(bank_valid, bank_idx, self.V)
        self._tok_to_bank[safe_idx] = pos_all
        return bank_idx, bank_valid, log_mult, self._tok_to_bank


@torch.no_grad()
def fit_mpoe(
    m: NonBPLM,
    calib_batches,
    val_batches,
    fit_res_em: dict,
    chunk_size: int = 256,
    n_passes: int = 2,
    k_bank: int = 8192,
    k_heavy: int = 1024,
) -> dict:
    """4-channel PoE [p_em, p_fls_sm, p_tok_rec_sm, p_all_cones_sm]: 2-pass Zipf-bank Newton fit."""
    fc = m._get_eval_cache()
    suite, boost = fc.arc_suite, fc.boost_suite
    if suite is None or boost is None:
        raise RuntimeError("Checkpoint has no arc_suite/boost_suite; retrain backbone with use_arc_cones=True and use_boost=True.")

    dev, K = m.dev, 4
    uni_p = fc.uni_p
    eps_fls = 1.0 / float(max(2, m.cfg.k_hub))

    ff = _get_fast_fit_table(fit_res_em, dev)
    n_reg = ff.W_table.shape[0]
    ag_cols_local = [c - META_IDX["agree_1_ctx"] for c in ff.agree_cols]

    flow_probs_T = m.flow_probs.T.contiguous()
    E_val_bf = fc.E_val_dmh.bfloat16().contiguous()
    dmh_norm = fc.E_val_dmh.norm(dim=-1).mean().clamp(min=1e-6)
    router = ZipfBiasRouter(
        fc.E_val_dmh,
        uni_p,
        k_bank=k_bank,
        k_heavy=k_heavy,
        depth=10,
        k_coarse=256,
        slack=1.10,
        agg_mode="sum",
        tau_q=0.5,
        eps_unif=0.08,
    )

    w0 = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float64)
    W_fit = w0.unsqueeze(0).expand(n_reg, -1).clone()
    w_glob = w0.clone()

    for n_pass in range(n_passes):
        N_r = torch.zeros((n_reg,), device=dev, dtype=torch.int64)
        G_r = torch.zeros((n_reg, K), device=dev, dtype=torch.float64)
        H_r = torch.zeros((n_reg, K, K), device=dev, dtype=torch.float64)

        for vx, vy in calib_batches:
            (
                B, T, A_base, A_ctx, A_soft, W_doc, next_tok,
                ret1, retbi, fl_f, vy_f, pos_t,
                vf_arc, fd, pvs, end_all, seq_all, r2e_all,
            ) = m._prep_batch_ctx(fc, vx, vy)
            N = vy_f.numel()

            h_route = (m.dmh_scale * dmh_norm) * ret1
            n_full = N // chunk_size
            r_parts = []
            if n_full > 0:
                r_parts.append(router._route_core(h_route[: n_full * chunk_size].view(n_full, chunk_size, -1)))
            if n_full * chunk_size < N:
                r_parts.append(router._route_core(h_route[n_full * chunk_size :].unsqueeze(0)))
            if len(r_parts) == 1:
                r_idx_all, r_val_all, t_idx_all, t_val_all, t_w_all = r_parts[0]
            else:
                r_idx_all, r_val_all, t_idx_all, t_val_all, t_w_all = [torch.cat([p[j] for p in r_parts], dim=0) for j in range(5)]

            ar_chunk = torch.arange(chunk_size, device=dev)
            for c_idx, s in enumerate(range(0, N, chunk_size)):
                e = min(N, s + chunk_size)
                s_t, e_t = s % T, (e - 1) % T
                same_row = (s // T) == ((e - 1) // T)
                if same_row and e_t < 4:
                    continue
                if same_row:
                    s_eff = s + max(0, 4 - s_t)
                    idx_pos = slice(s_eff, e)
                    B_m = e - s_eff
                    ar_M = ar_chunk[:B_m]
                    b_ix = torch.full((B_m,), s // T, device=dev, dtype=torch.long)
                    t_ix = torch.arange(s_eff % T, e_t + 1, device=dev, dtype=torch.long)
                else:
                    if not any((p % T) >= 4 for p in range(s, e)):
                        continue
                    mask = pos_t[s:e] >= 4
                    idx_pos = torch.arange(s, e, device=dev)[mask]
                    B_m = idx_pos.numel()
                    ar_M = torch.arange(B_m, device=dev)
                    b_ix, t_ix = idx_pos // T, idx_pos % T

                vy_m = vy_f[idx_pos]
                vy_1 = vy_m.unsqueeze(1)
                nxt_c = next_tok[b_ix]

                b0, b1 = s // T, (e - 1) // T
                act_toks = torch.unique(next_tok[b0 : b1 + 1].reshape(-1))
                bank_idx, bank_valid, log_mult, tok_to_bank = router.assemble_chunk_with_active(
                    r_idx_all[c_idx], r_val_all[c_idx], t_idx_all[c_idx], t_val_all[c_idx], t_w_all[c_idx], act_toks, pad_mult=128
                )
                K_b = bank_idx.numel()
                vy_slot = tok_to_bank[vy_m]
                vy_slot_pos = vy_slot >= 0
                vy_slot_cl = vy_slot.clamp(min=0)
                nxt_loc = tok_to_bank[nxt_c]

                A_c_sub, A_b_sub = A_ctx[b_ix, t_ix], A_base[b_ix, t_ix]
                E_val_sub_bf = E_val_bf[bank_idx]
                b_tok_sub = fc.b_tok_bf[bank_idx].float()
                ret_2 = torch.cat([ret1[idx_pos], retbi[idx_pos]], dim=0).bfloat16()
                d_log_2 = m.dmh_scale * (ret_2 @ E_val_sub_bf.T).float()
                d_log_2.add_(m.dmh_prior_lam * b_tok_sub.unsqueeze(0))
                lse_d_2 = torch.logsumexp(d_log_2 + log_mult.unsqueeze(0), dim=-1, keepdim=True)
                d_log_2.sub_(lse_d_2)
                d_log_2.masked_fill_(~bank_valid.unsqueeze(0), -1e9)
                p_d_2 = d_log_2.exp_()
                p_d1_b, p_dbi_b = p_d_2[:B_m], p_d_2[B_m:]
                del d_log_2, E_val_sub_bf, b_tok_sub

                E_val_vy = fc.E_val_dmh[vy_m].float()
                b_tok_vy = fc.b_tok_bf[vy_m].float()
                d1_log_vy = m.dmh_scale * (ret1[idx_pos].float() * E_val_vy).sum(dim=-1) + m.dmh_prior_lam * b_tok_vy
                dbi_log_vy = m.dmh_scale * (retbi[idx_pos].float() * E_val_vy).sum(dim=-1) + m.dmh_prior_lam * b_tok_vy
                lse_d1_vy = torch.where(vy_slot_pos, lse_d_2[:B_m, 0], torch.logaddexp(lse_d_2[:B_m, 0], d1_log_vy))
                lse_dbi_vy = torch.where(vy_slot_pos, lse_d_2[B_m:, 0], torch.logaddexp(lse_d_2[B_m:, 0], dbi_log_vy))
                p_d1_vy = torch.exp(d1_log_vy - lse_d1_vy)
                p_dbi_vy = torch.exp(dbi_log_vy - lse_dbi_vy)
                del ret_2, lse_d_2, E_val_vy, b_tok_vy, d1_log_vy, dbi_log_vy, lse_d1_vy, lse_dbi_vy

                ag_sel = _agree_triple(A_c_sub, A_b_sub, p_d1_b, p_dbi_b, nxt_loc)

                end_s, seq_s, r2e_s = end_all[idx_pos], seq_all[idx_pos], r2e_all[idx_pos]
                ag = ag_sel[:, ag_cols_local].max(dim=1).values if ff.has_agree else torch.zeros_like(end_s)
                del ag_sel
                reg_m = ff.masks_from_cols(end_s, seq_s, r2e_s, ag).argmax(dim=1)
                N_r.index_add_(0, reg_m, torch.ones_like(reg_m, dtype=torch.int64))

                vf, if_ = m._kvars_topk_with(m._kvars_cache, fl_f[idx_pos], k_top=4)
                w_fl = F.softmax(vf, dim=-1).bfloat16()
                fp_bank = flow_probs_T[bank_idx].T
                p_flow_b = w_fl[:, 0:1] * fp_bank[if_[:, 0]]
                for k in range(1, if_.shape[1]):
                    p_flow_b.addcmul_(w_fl[:, k : k + 1], fp_bank[if_[:, k]])
                p_flow_b = p_flow_b.float()
                p_flow_vy = (w_fl.float() * m.flow_probs[if_, vy_1].float()).sum(dim=1)
                del vf, if_, w_fl, fp_bank

                uni_b, uni_vy = uni_p[bank_idx], uni_p[vy_m]

                A_soft_c, W_doc_c = A_soft[b_ix, t_ix], W_doc[t_ix]
                p_fls_b = torch.zeros((B_m, K_b), device=dev, dtype=torch.float32)
                p_fls_b.scatter_add_(1, nxt_loc, A_soft_c)
                p_fls_b.mul_(1.0 - eps_fls).add_(eps_fls * uni_b.unsqueeze(0))
                p_fls_vy = torch.where(vy_slot_pos, p_fls_b[ar_M, vy_slot_cl], eps_fls * uni_vy)

                p_tr_b = torch.zeros((B_m, K_b), device=dev, dtype=torch.float32)
                p_tr_b.scatter_add_(1, nxt_loc, A_c_sub)
                p_tr_b.mul_(0.75).add_(0.25 * uni_b.unsqueeze(0))
                p_tr_vy = torch.where(vy_slot_pos, p_tr_b[ar_M, vy_slot_cl], 0.25 * uni_vy)

                p_arc_b, p_arc_vy = _bank_probs_arc_and_poe(
                    suite, boost, fd, vf_arc, pvs, idx_pos, bank_idx, bank_valid, log_mult, vy_m, vy_slot_pos
                )
                p_all_sm_b = 0.98 * p_arc_b[3] + 0.02 * uni_b.unsqueeze(0)
                p_all_sm_vy = 0.98 * p_arc_vy[3] + 0.02 * uni_vy

                W_f = ff.W_table[reg_m]
                p_em_b = torch.zeros((B_m, K_b), device=dev, dtype=torch.float32)
                p_em_dense_vy = torch.zeros((B_m,), device=dev, dtype=torch.float32)
                for nm, tb, tv in (
                    ("flow", p_flow_b, p_flow_vy),
                    ("dmh_uni", p_d1_b, p_d1_vy),
                    ("dmh_bi", p_dbi_b, p_dbi_vy),
                    ("arc_seq", p_arc_b[0], p_arc_vy[0]),
                    ("arc_class", p_arc_b[1], p_arc_vy[1]),
                    ("arc_skip", p_arc_b[2], p_arc_vy[2]),
                    ("arc_all", p_arc_b[3], p_arc_vy[3]),
                    ("poe_final", p_arc_b[4], p_arc_vy[4]),
                ):
                    wc = W_f[:, EXPERT_IDX[nm]]
                    p_em_b.add_(wc.unsqueeze(1) * tb)
                    p_em_dense_vy.add_(wc * tv)
                p_em_b.scatter_add_(1, nxt_loc, (
                    W_f[:, EXPERT_IDX["flow_soft"]].unsqueeze(1) * A_soft_c
                    + W_f[:, EXPERT_IDX["doc_uni"]].unsqueeze(1) * W_doc_c
                    + W_f[:, EXPERT_IDX["tok_base"]].unsqueeze(1) * A_b_sub
                    + W_f[:, EXPERT_IDX["tok_rec"]].unsqueeze(1) * A_c_sub
                ))
                del p_flow_b, p_d_2, p_d1_b, p_dbi_b, p_arc_b, p_arc_vy

                p_em_vy = torch.where(vy_slot_pos, p_em_b[ar_M, vy_slot_cl], p_em_dense_vy)
                L_s = torch.empty((B_m, K, K_b), device=dev, dtype=torch.float16)
                L_s[:, 0] = p_em_b.clamp_(min=1e-9).log_().half()
                L_s[:, 1] = p_fls_b.clamp_(min=1e-9).log_().half()
                L_s[:, 2] = p_tr_b.clamp_(min=1e-9).log_().half()
                L_s[:, 3] = p_all_sm_b.clamp_(min=1e-9).log_().half()
                del p_fls_b, p_tr_b, p_all_sm_b, p_em_b, p_em_dense_vy, uni_b

                L_vy = torch.stack([
                    torch.log(p_em_vy.clamp(min=1e-9)),
                    torch.log(p_fls_vy.clamp(min=1e-9)),
                    torch.log(p_tr_vy.clamp(min=1e-9)),
                    torch.log(p_all_sm_vy.clamp(min=1e-9)),
                ], dim=1)

                if n_pass == 0:
                    logits_s = L_s[:, 0].float() + log_mult.unsqueeze(0)
                else:
                    w_tok = W_fit[reg_m].half()
                    logits_s = torch.bmm(w_tok.unsqueeze(1), L_s).squeeze(1).float() + log_mult.unsqueeze(0)

                L_f = L_s.float()
                p_s = F.softmax(logits_s, dim=-1, dtype=torch.float32)
                Lp = L_f * p_s.unsqueeze(1)
                mu = Lp.sum(dim=-1)
                H_tok = torch.bmm(Lp, L_f.transpose(1, 2)) - mu.unsqueeze(2) * mu.unsqueeze(1)
                G_r.index_add_(0, reg_m, (mu - L_vy).double())
                H_r.index_add_(0, reg_m, H_tok.double())
                del L_s, L_f, L_vy, logits_s, p_s, Lp, mu, H_tok

        N_tot = max(1, int(N_r.sum().item()))
        if n_pass == 0:
            w_glob = _solve_nnqp(H_r.sum(dim=0) / float(N_tot), G_r.sum(dim=0) / float(N_tot), w0, iters=250)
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

    w_avg = W_fit.float().mean(dim=0)
    print(f"  [MPOE-FIT] eps_fls={eps_fls:.3f} | mean w: em={w_avg[0]:.4f} fls={w_avg[1]:.4f} tok_rec={w_avg[2]:.4f} all_cones={w_avg[3]:.4f}")
    return eval_mpoe(m, val_batches, fit_res_em, {"mpoe_weights": W_fit.float().cpu().tolist(), "mpoe_eps": eps_fls}, chunk_size=chunk_size)


@torch.no_grad()
def predict_from_fit(
    P_all: torch.Tensor,
    M_all: torch.Tensor,
    fit_res: dict,
    uni_p: torch.Tensor | None = None,
) -> torch.Tensor:
    ff = _get_fast_fit_table(fit_res, P_all.device)
    w_cols, reg_id = ff.regime_weights_cols_and_ids(M_all)
    p_mix = (P_all[:, ff.cols, :] * w_cols.unsqueeze(-1)).sum(dim=1)
    if ff.mpoe_weights is not None:
        if uni_p is None:
            raise ValueError("predict_from_fit with mpoe_weights requires uni_p")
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
    hit = ag > 0.50
    if hit.any():
        p_mix = _apply_mem_overlay(
            p_mix, hit, ag,
            M_all[hit, META_IDX["agree_1_ctx"]],
            M_all[hit, META_IDX["agree_bi_ctx"]],
            M_all[hit, META_IDX["agree_1_base"]],
            P_all[hit, EXPERT_IDX["tok_base"], :],
            P_all[hit, EXPERT_IDX["tok_rec"], :],
            P_all[hit, EXPERT_IDX["dmh_uni"], :],
            P_all[hit, EXPERT_IDX["dmh_bi"], :],
            ff,
        )
    return p_mix


@torch.no_grad()
def evaluate_real_niah(m: NonBPLM, val_rows: torch.Tensor, fits: dict, depth_ratio: float, contextual: bool = False, overwrite: bool = False, rare_only: bool = False):
    dev, rows = m.dev, val_rows[:24].clone()
    B, T = rows.shape
    pool = torch.arange(1000, m.cfg.vocab_size, device=dev)
    pool = pool[m.uni_cnt[pool] <= 20.0] if rare_only else torch.arange(25000, 48000, device=dev)
    tgts, comp = torch.empty((B,), device=dev, dtype=torch.long), torch.empty((B,), device=dev, dtype=torch.long)
    np1 = max(6, min(T - 14, int(round(depth_ratio * (T - 12)))))
    for b in range(B):
        used = torch.zeros((m.cfg.vocab_size,), device=dev, dtype=torch.bool); used[rows[b]] = True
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

    P_all, M_all = m.full_dist_at_last(rows)
    uni_p = m._get_eval_cache().uni_p
    out = {}
    for nm, fr in fits.items():
        pm = predict_from_fit(P_all, M_all, fr, uni_p=uni_p)
        p_t, p_c = pm.gather(1, tgts.unsqueeze(1)).squeeze(1), pm.gather(1, comp.unsqueeze(1)).squeeze(1)
        out[nm] = tuple(torch.stack([
            (pm.argmax(dim=-1) == tgts).float().mean() * 100.0,
            -torch.log(p_t.clamp(min=1e-9)).mean(),
            (p_t > p_c).float().mean() * 100.0,
        ]).tolist())
    return out

@torch.no_grad()
def evaluate_ebm_vs_clean(
    m: NonBPLM,
    batches,
    fit_res: dict,
    ebm_k: int = 4,
    disc: float = 0.50,
    ebm_temp: float = 1.0 / 3.0,
    clean_temp: float = 0.70,
    fut_cap: float = 0.15,
    n_gen_seqs: int = 192,
    n_roll_seqs: int = 16,
    roll_start: int = 256,
    roll_steps: int = 64,
) -> dict[str, dict[str, float]]:
    dev, fc = m.dev, m._get_eval_cache()
    ff = _get_fast_fit_table(fit_res, dev)
    vx_all = torch.cat([vx for vx, _ in batches], dim=0)
    vy_all = torch.cat([vy for _, vy in batches], dim=0)
    N_seqs, T = vx_all.shape

    def _new_acc():
        return {
            "n": 0, "n_in_k": 0,
            "ce_clean": 0.0, "ce_ebm": 0.0,
            "cond_ce_clean": 0.0, "cond_ce_ebm": 0.0,
            "cond_ce_clean_t": 0.0, "cond_ce_ebm_t": 0.0,
            "acc1_clean": 0, "acc1_ebm": 0,
            "flips": 0, "ebm_wins": 0, "clean_wins": 0,
        }

    def _score_step(acc: dict, st: FastDecodeState, tgt: int):
        pm = st.p_mix[0]
        nll_clean = -math.log(max(1e-9, float(pm[tgt].item())))
        top_p_vals, top_i = torch.topk(pm, k=ebm_k)
        p_mix2 = m._fast_step_state(fc, ff, st, top_i, lookahead=True)
        fut_max = p_mix2.max(dim=-1).values.clamp(min=1e-9, max=fut_cap)

        log_p_k = torch.log(top_p_vals.clamp(min=1e-9))
        log_q_k = log_p_k + disc * torch.log(fut_max)
        M_k = top_p_vals.sum().clamp(min=1e-12, max=1.0)
        log_Mk = torch.log(M_k)

        log_pi_clean_1 = log_p_k - log_Mk
        log_pi_ebm_1 = F.log_softmax(log_q_k, dim=0)
        log_pi_clean_t = F.log_softmax(log_p_k / clean_temp, dim=0)
        log_pi_ebm_t = F.log_softmax(log_q_k / ebm_temp, dim=0)

        hit = top_i == tgt
        acc["n"] += 1
        acc["ce_clean"] += nll_clean
        if hit.any():
            acc["n_in_k"] += 1
            acc["ce_ebm"] += float(-(log_Mk + log_pi_ebm_1[hit][0]).item())
            acc["cond_ce_clean"] += float(-log_pi_clean_1[hit][0].item())
            acc["cond_ce_ebm"] += float(-log_pi_ebm_1[hit][0].item())
            acc["cond_ce_clean_t"] += float(-log_pi_clean_t[hit][0].item())
            acc["cond_ce_ebm_t"] += float(-log_pi_ebm_t[hit][0].item())
        else:
            acc["ce_ebm"] += nll_clean

        pick_clean = int(top_i[0].item())
        pick_ebm = int(top_i[log_q_k.argmax()].item())
        hit_c, hit_e = (pick_clean == tgt), (pick_ebm == tgt)
        acc["acc1_clean"] += int(hit_c)
        acc["acc1_ebm"] += int(hit_e)
        if pick_clean != pick_ebm:
            acc["flips"] += 1
            acc["ebm_wins"] += int(hit_e and not hit_c)
            acc["clean_wins"] += int(hit_c and not hit_e)

    def _summarize(acc: dict) -> dict[str, float]:
        n = max(1, acc["n"])
        nk = max(1, acc["n_in_k"])
        return {
            "n": float(acc["n"]),
            "ce_clean": acc["ce_clean"] / n,
            "ce_ebm": acc["ce_ebm"] / n,
            "in_topk_pct": 100.0 * acc["n_in_k"] / n,
            "cond_ce_clean": acc["cond_ce_clean"] / nk,
            "cond_ce_ebm": acc["cond_ce_ebm"] / nk,
            "cond_ce_clean_t": acc["cond_ce_clean_t"] / nk,
            "cond_ce_ebm_t": acc["cond_ce_ebm_t"] / nk,
            "acc1_clean_pct": 100.0 * acc["acc1_clean"] / n,
            "acc1_ebm_pct": 100.0 * acc["acc1_ebm"] / n,
            "flips": float(acc["flips"]),
            "ebm_wins": float(acc["ebm_wins"]),
            "clean_wins": float(acc["clean_wins"]),
        }

    # 1. Final position across sequences (e.g. gen@511)
    acc_gen = _new_acc()
    for b in range(min(n_gen_seqs, N_seqs)):
        st = m._fast_prefill_state(fc, ff, vx_all[b:b + 1])
        _score_step(acc_gen, st, int(vy_all[b, -1].item()))

    # 2. Incremental rollout slice (e.g. pos 256..319)
    acc_roll = _new_acc()
    r_start = max(3, min(roll_start, T - 1))
    r_end = min(T, r_start + roll_steps)
    for b in range(min(n_roll_seqs, N_seqs)):
        st = m._fast_prefill_state(fc, ff, vx_all[b:b + 1, :r_start + 1])
        for t in range(r_start, r_end):
            _score_step(acc_roll, st, int(vy_all[b, t].item()))
            if t + 1 < r_end:
                st = m._fast_step_state(fc, ff, st, vy_all[b, t:t + 1], lookahead=False)

    return {
        f"gen@{T - 1}": _summarize(acc_gen),
        f"roll@{r_start}..{r_end - 1}": _summarize(acc_roll),
    }

@torch.no_grad()
def generate_text(
    m: NonBPLM, fit_res: dict, prompt_ids: list[int], decode_fn, n_tokens: int = 40,
    mode: str = "clean", temp: float = 0.70, min_p: float = 0.03, top_p: float = 1.0,
    mem_greedy: bool = True, tail_pen: float = 0.55, rep_penalty: float = 0.50,
    ngram_all_not_mem: int = 4, ebm_k: int = 4, ebm_temp: float = 1.0 / 3.0,
    disc: float = 0.50, fut_cap: float = 0.15, return_stats: bool = False,
) -> str | tuple[str, dict[str, float]]:
    dev, fc = m.dev, m._get_eval_cache()
    ff = _get_fast_fit_table(fit_res, dev)

    t_start = time.perf_counter()
    prompt_t = torch.tensor(prompt_ids, device=dev, dtype=torch.long).unsqueeze(0)
    st = m._fast_prefill_state(fc, ff, prompt_t)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t_start

    p_tail_t = torch.tensor(list(set(prompt_ids[-64:])), device=dev, dtype=torch.long) if prompt_ids else None
    gen_ids: list[int] = []
    gen_hist_t = torch.empty((1, 0), device=dev, dtype=torch.long)
    nll_raw_sum = torch.zeros((), device=dev, dtype=torch.float32)
    nll_pen_sum = torch.zeros((), device=dev, dtype=torch.float32)

    t_dec0 = time.perf_counter()
    for _ in range(n_tokens):
        ag_init = float(st.meta_c[0, ff.agree_cols].max().item()) if ff.agree_cols else 0.0
        is_mem = ag_init >= 0.50
        pm = st.p_mix.clone()
        if not is_mem and p_tail_t is not None and tail_pen != 1.0:
            pm[0, p_tail_t] *= tail_pen
        pm = _apply_decode_penalties(pm, gen_hist_t, prompt_t, rep_penalty, ngram_all_not_mem, is_mem)[0]

        if mode == "clean":
            t_cur = 0.0 if (mem_greedy and is_mem) else temp
            if t_cur <= 1e-4:
                tok = int(pm.argmax().item())
            else:
                valid = pm > 0.0
                probs = torch.where(valid, F.softmax(torch.where(valid, torch.log(pm.clamp(min=1e-30)) / t_cur, -1e9), dim=-1), 0.0)
                probs = probs / probs.sum().clamp(min=1e-12)
                if min_p > 0.0:
                    probs = torch.where(probs >= min_p * probs.max(), probs, 0.0)
                    probs = probs / probs.sum().clamp(min=1e-12)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    keep = (torch.cumsum(sp, dim=0) - sp) <= top_p
                    keep[0] = True
                    sp = (sp * keep.float())
                    tok = int(si[torch.multinomial(sp / sp.sum().clamp(min=1e-12), 1)].item())
                else:
                    tok = int(torch.multinomial(probs, 1).item())
            tok_t = torch.tensor([tok], device=dev, dtype=torch.long)
        else:
            t_ebm = 0.0 if (mem_greedy and is_mem) else ebm_temp
            top_p_vals, top_i = torch.topk(pm, k=ebm_k)
            p_mix2 = m._fast_step_state(fc, ff, st, top_i, lookahead=True)
            pm2 = _apply_decode_penalties(p_mix2, torch.cat([gen_hist_t.expand(ebm_k, -1), top_i.unsqueeze(1)], dim=1), prompt_t, rep_penalty, ngram_all_not_mem, is_mem)
            fut_max = pm2.max(dim=-1).values.clamp(min=1e-9, max=fut_cap)
            energies = -torch.log(top_p_vals.clamp(min=1e-9)) - disc * torch.log(fut_max)
            idx_pick = energies.argmin() if t_ebm <= 1e-4 else torch.multinomial(F.softmax(-energies / t_ebm, dim=0), 1)[0]
            tok = int(top_i[idx_pick].item())
            tok_t = top_i[idx_pick].unsqueeze(0)

        if return_stats:
            tok_idx = tok_t[0]
            nll_raw_sum = nll_raw_sum - torch.log(st.p_mix[0, tok_idx].clamp(min=1e-9))
            nll_pen_sum = nll_pen_sum - torch.log(pm[tok_idx].clamp(min=1e-9))

        gen_ids.append(tok)
        gen_hist_t = torch.cat([gen_hist_t, tok_t.view(1, 1)], dim=1)
        st = m._fast_step_state(fc, ff, st, tok_t)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_decode = time.perf_counter() - t_dec0
    txt = decode_fn(gen_ids)
    if not return_stats:
        return txt
    n_gen = max(1, len(gen_ids))
    return txt, {
        "prefill": t_prefill,
        "decode": t_decode,
        "total": t_prefill + t_decode,
        "nll_raw": float(nll_raw_sum.item()) / n_gen,
        "nll_pen": float(nll_pen_sum.item()) / n_gen,
    }

