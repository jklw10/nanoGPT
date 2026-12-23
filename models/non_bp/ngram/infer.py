# models/non_bp/infer.py
from dataclasses import dataclass
import math
import os
import torch
import torch.nn.functional as F

from models.non_bp.ngram.backbone import (
    GPUSortedNGramTable,
    NonBPBackbone,
    NonBPConfig,
    _get_causal_exp_mat,
    _portal_params,
    load_or_build_sppmi,
    load_or_train_nonbp_model as _load_or_train_backbone,
    smooth_softsign,
    train_nonbp_model as _train_backbone,
)

# 22 active load-bearing experts: cwb, clusters, and deadweight tables pruned
EXPERT_NAMES = (
    "uni",
    "flow",
    "flow_soft_0.12",
    "tok_flow_0.035",
    "tok_rec",
    "dmh32",
    "dmh64_bi",
    "cls_tri",
    "cls_quad",
    "cls_bi2",
    "skip_tr",
    "doc_uni",
    "p_cont",
    "bi_kn",
    "tri_kn",
    "quad_kn",
    "cls_tri_kn",
    "cls_quad_kn",
    "cls_quad_mid_kn",
    "skip_tr_kn",
    "skip_tr_end_kn",
    "five_kn_c2",
)
EXPERT_IDX: dict[str, int] = {name: i for i, name in enumerate(EXPERT_NAMES)}

META_NAMES = (
    "pos",
    "c_bi",
    "c_tr",
    "c_qd",
    "agree_1_ctx",
    "agree_bi_ctx",
    "agree_1_base",
    "max_att_ctx",
    "dmh1_norm",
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
    w_3: torch.Tensor
    w_2: torch.Tensor
    w0: torch.Tensor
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


def _mkn_prob_scalar(c_hit, tot, f1, f2, f3, mkn_D: tuple[float, float, float], p_low: torch.Tensor):
    D1, D2, D3 = mkn_D
    seen = tot > 0.0
    tot_safe = tot.clamp(min=1.0)
    lam = torch.where(seen, (D1 * f1 + D2 * f2 + D3 * f3) / tot_safe, 1.0).clamp(max=1.0)
    disc = torch.where(c_hit == 1.0, D1, torch.where(c_hit == 2.0, D2, torch.where(c_hit >= 3.0, D3, 0.0)))
    main = torch.where(seen & (c_hit > 0.0), (c_hit - disc).clamp(min=0.0) / tot_safe, 0.0)
    return main + lam * p_low, lam


def _mkn_dist_vec(p_mle: torch.Tensor, tot: torch.Tensor, f1, f2, f3, mkn_D: tuple[float, float, float], p_low: torch.Tensor) -> torch.Tensor:
    D1, D2, D3 = mkn_D
    tot_safe = tot.clamp(min=1.0).unsqueeze(1)
    lam = torch.where((tot > 0.0).unsqueeze(1), (D1 * f1 + D2 * f2 + D3 * f3).unsqueeze(1) / tot_safe, 1.0).clamp(max=1.0)
    c_hit = p_mle * tot_safe
    disc = torch.where(c_hit < 1.5, D1, torch.where(c_hit < 2.5, D2, D3))
    return torch.where(p_mle > 0.0, (p_mle - (disc / tot_safe)).clamp(min=0.0), 0.0) + lam * p_low


def _kn_prob_scalar(c_hit: torch.Tensor, tot: torch.Tensor, n_fert: torch.Tensor, D: float, p_low: torch.Tensor) -> torch.Tensor:
    seen = tot > 0.0
    tot_safe = tot.clamp(min=1.0)
    lam = torch.where(seen, (D * n_fert) / tot_safe, 1.0).clamp(max=1.0)
    return torch.where(seen, (c_hit - D).clamp(min=0.0) / tot_safe, 0.0) + lam * p_low


def _kn_dist_vec(p_mle: torch.Tensor, tot: torch.Tensor, n_fert: torch.Tensor, D: float, p_low: torch.Tensor) -> torch.Tensor:
    tot_safe = tot.clamp(min=1.0).unsqueeze(1)
    lam = torch.where((tot > 0.0).unsqueeze(1), (D * n_fert.unsqueeze(1)) / tot_safe, 1.0).clamp(max=1.0)
    return torch.where(p_mle > 0.0, (p_mle - (D / tot_safe)).clamp(min=0.0), 0.0) + lam * p_low


# 10 active tables in exact order:
# 0: bi (MKN), 1: tri (MKN), 2: quad (MKN), 3: cls_tri (KN), 4: cls_quad (KN),
# 5: cls_bi2 (MLE), 6: skip_tr (KN), 7: cls_quad_mid (KN), 8: skip_tr_end (KN), 9: five (MKN)
_MKN_SLOTS = {0: 0, 1: 1, 2: 2, 9: 3}


@torch.no_grad()
def _lookup_tables_csr(
    tables: list[GPUSortedNGramTable] | tuple[GPUSortedNGramTable, ...],
    keys_list: list[torch.Tensor],
    masks_list: list[torch.Tensor] | None = None,
):
    N = keys_list[0].shape[0]
    M = len(tables)
    dev = keys_list[0].device
    tots = torch.zeros((M, N), device=dev, dtype=torch.float32)
    ferts = torch.zeros((M, N), device=dev, dtype=torch.float32)
    f1 = torch.zeros((4, N), device=dev, dtype=torch.float32)
    f2 = torch.zeros((4, N), device=dev, dtype=torch.float32)
    f3 = torch.zeros((4, N), device=dev, dtype=torch.float32)
    lo_l, cnt_l = [], []
    z_n = torch.zeros((N,), device=dev, dtype=torch.int64)
    for i, tbl in enumerate(tables):
        if N == 0 or tbl.ctx_k.numel() == 0:
            lo_l.append(z_n); cnt_l.append(z_n)
            continue
        ctx_k = keys_list[i].contiguous()
        pos_c = torch.searchsorted(tbl.ctx_k, ctx_k).clamp(max=tbl.ctx_k.numel() - 1)
        hit_c = tbl.ctx_k[pos_c] == ctx_k
        if masks_list is not None:
            hit_c = hit_c & masks_list[i]
        tots[i] = torch.where(hit_c, tbl.ctx_tot[pos_c], 0.0)
        lh = torch.searchsorted(tbl.full_k, torch.cat([ctx_k << 16, (ctx_k + 1) << 16]).contiguous())
        lo, hi = lh[:N], lh[N:]
        cnt = torch.where(hit_c, (hi - lo).clamp(min=0), 0)
        ferts[i] = cnt.float()
        if i in _MKN_SLOTS and tbl.ps1 is not None:
            ms = _MKN_SLOTS[i]
            f1[ms] = torch.where(hit_c, (tbl.ps1[hi] - tbl.ps1[lo]).float(), 0.0)
            f2[ms] = torch.where(hit_c, (tbl.ps2[hi] - tbl.ps2[lo]).float(), 0.0)
            f3[ms] = torch.where(hit_c, (tbl.ps3[hi] - tbl.ps3[lo]).float(), 0.0)
        lo_l.append(lo); cnt_l.append(cnt)
    return tots, ferts, f1, f2, f3, lo_l, cnt_l


@torch.no_grad()
def lookup_dists_and_mkn_multi(tables: list[GPUSortedNGramTable], keys_list: list[torch.Tensor], V_sz: int):
    B = keys_list[0].shape[0]
    dev = keys_list[0].device
    tots, ferts, f1, f2, f3, lo_l, cnt_l = _lookup_tables_csr(tables, keys_list)
    out = torch.zeros((len(tables), B, V_sz), device=dev, dtype=torch.float32)
    if B == 0:
        return out, tots, ferts, f1, f2, f3
    stacked = torch.stack([torch.stack(cnt_l, dim=0), torch.stack(lo_l, dim=0)], dim=0).tolist()
    cnt_cpu, lo_cpu = stacked[0], stacked[1]
    ar_B = torch.arange(B, device=dev) if B > 1 else None
    for i, tbl in enumerate(tables):
        tot_n = sum(cnt_cpu[i])
        if tot_n == 0:
            continue
        if B == 1:
            lo0 = lo_cpu[i][0]
            toks = tbl.full_k[lo0:lo0 + cnt_cpu[i][0]] & 0xFFFF
            out[i, 0, toks] = tbl.full_c[lo0:lo0 + cnt_cpu[i][0]] / tots[i, 0].clamp(min=1.0)
        else:
            cnt_i, lo_i = cnt_l[i], lo_l[i]
            b_idx = torch.repeat_interleave(ar_B, cnt_i, output_size=tot_n)
            starts = torch.cumsum(cnt_i, dim=0) - cnt_i
            idx_in_tbl = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(starts - lo_i, cnt_i, output_size=tot_n)
            toks = tbl.full_k[idx_in_tbl] & 0xFFFF
            out[i, b_idx, toks] = tbl.full_c[idx_in_tbl] / tots[i, b_idx].clamp(min=1.0)
    return out, tots, ferts, f1, f2, f3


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


def make_quantile_regimes(M_ref: torch.Tensor, agree_meta_cols: list[int] | None = None):
    agree_cols = list(DEFAULT_AGREE_COLS) if agree_meta_cols is None else list(agree_meta_cols)
    c_bi_c, c_tr_c, c_qd_c = META_IDX["c_bi"], META_IDX["c_tr"], META_IDX["c_qd"]
    qd_nz = M_ref[M_ref[:, c_qd_c] > 0, c_qd_c]
    tr_nz = M_ref[(M_ref[:, c_qd_c] == 0) & (M_ref[:, c_tr_c] > 0), c_tr_c]
    bi_nz = M_ref[(M_ref[:, c_qd_c] == 0) & (M_ref[:, c_tr_c] == 0) & (M_ref[:, c_bi_c] > 0), c_bi_c]
    q_cut = float(qd_nz.median().item()) if qd_nz.numel() else 1.0
    t_cut = float(tr_nz.median().item()) if tr_nz.numel() else 1.0
    b_cut = float(bi_nz.median().item()) if bi_nz.numel() else 1.0

    ag_med_hi = None
    if agree_cols:
        ag_c = M_ref[:, agree_cols].max(dim=1).values
        ag_free = ag_c[(ag_c >= 0.50) & (M_ref[:, c_qd_c] == 0) & (M_ref[:, c_tr_c] < t_cut)]
        ag_med_hi = float(ag_free.median().item()) if ag_free.numel() else 0.75

    def fn(M: torch.Tensor):
        c_bi, c_tr, c_qd = M[:, c_bi_c], M[:, c_tr_c], M[:, c_qd_c]
        base = [
            ("qd_hi", c_qd >= q_cut), ("qd_lo", (c_qd > 0) & (c_qd < q_cut)),
            ("tr_hi", (c_qd == 0) & (c_tr >= t_cut)), ("tr_lo", (c_qd == 0) & (c_tr > 0) & (c_tr < t_cut)),
            ("bi_hi", (c_qd == 0) & (c_tr == 0) & (c_bi >= b_cut)), ("bi_lo", (c_qd == 0) & (c_tr == 0) & (c_bi < b_cut)),
        ]
        if not agree_cols:
            return base
        ag_hi = M[:, agree_cols].max(dim=1).values >= 0.50
        ag_lo = ~ag_hi
        out = [
            ("ag_hi_qd", ag_hi & (c_qd > 0)),
            ("ag_hi_tr", ag_hi & (c_qd == 0) & (c_tr >= t_cut)),
            ("ag_hi_top", ag_hi & (c_qd == 0) & (c_tr < t_cut) & (M[:, agree_cols].max(dim=1).values >= ag_med_hi)),
            ("ag_hi_mid", ag_hi & (c_qd == 0) & (c_tr < t_cut) & (M[:, agree_cols].max(dim=1).values < ag_med_hi)),
        ]
        return out + [(nm, ag_lo & msk) for nm, msk in base]

    fn.q_cut, fn.t_cut, fn.b_cut, fn.ag_med_hi = q_cut, t_cut, b_cut, ag_med_hi
    return fn


class FastEvalCache:
    def __init__(self, m: "NonBPLM"):
        self.m, self.dev = m, m.dev
        self.V, self.dr, self.d_fast = m.cfg.vocab_size, m.cfg.d_rand, m.cfg.d_rand // 2
        self.uni_p = (m.uni_cnt / m.uni_cnt.sum()).contiguous()
        self.p_cont = m.p_cont.contiguous()
        b_tok = torch.log(self.uni_p.clamp(min=1e-9))
        self.b_tok_bf = (b_tok - b_tok.mean()).bfloat16().contiguous()
        self.E_val_dmh = m.E_val_dmh
        self.E_val_t_bf = m.E_val_dmh.bfloat16().T.contiguous()
        self.lp_vec = -torch.log(self.uni_p.clamp(min=1e-9))
        self.lp_mu = (self.uni_p * self.lp_vec).sum()
        from models.non_bp.backbone import _get_spiral_freqs
        _, _, self.spiral_a, self.spiral_b = _get_spiral_freqs(self.d_fast, self.dev, block_size=m.cfg.block_size)
        self.tbl_names = [
            "bi", "tri", "quad",
            "cls_tri", "cls_quad", "cls_bi2", "skip_tr",
            "cls_quad_mid", "skip_tr_end", "five",
        ]
        self.tbls = list(m._all_tables())


class FastFitTable:
    REGIME_ORDER_AG = ("ag_hi_qd", "ag_hi_tr", "ag_hi_top", "ag_hi_mid", "qd_hi", "qd_lo", "tr_hi", "tr_lo", "bi_hi", "bi_lo")
    REGIME_ORDER_BASE = ("qd_hi", "qd_lo", "tr_hi", "tr_lo", "bi_hi", "bi_lo")

    def __init__(self, fit_res: dict, dev: torch.device):
        self.cols = fit_res["cols"]
        raw_ag = fit_res.get("agree_meta_cols")
        self.agree_cols = list(DEFAULT_AGREE_COLS) if raw_ag is None else list(raw_ag)
        self.has_agree = len(self.agree_cols) > 0
        reg_fn = fit_res["regimes_fn"]
        self.q_cut = float(fit_res.get("q_cut", getattr(reg_fn, "q_cut", 1.0)))
        self.t_cut = float(fit_res.get("t_cut", getattr(reg_fn, "t_cut", 1.0)))
        self.b_cut = float(getattr(reg_fn, "b_cut", 1.0))
        self.ag_med_hi = float(getattr(reg_fn, "ag_med_hi", 0.75) or 0.75)

        order = self.REGIME_ORDER_AG if self.has_agree else self.REGIME_ORDER_BASE
        W_tab = torch.zeros((len(order), len(EXPERT_NAMES)), device=dev, dtype=torch.float32)
        cols_t = torch.tensor(self.cols, device=dev, dtype=torch.long)
        for r_i, rnm in enumerate(order):
            W_tab[r_i, cols_t] = fit_res["w"][rnm].to(dev)
        self.W_table = W_tab
        self.W_table_cols = W_tab[:, cols_t].contiguous()
        mw = fit_res.get("mpoe_weights")
        self.mpoe_weights = torch.tensor(mw, device=dev, dtype=torch.float32) if mw is not None else None
        eps_raw = fit_res.get("mpoe_eps", 0.5)
        self.mpoe_eps = float(eps_raw[0] if isinstance(eps_raw, (tuple, list)) else eps_raw)
        cols_set = set(self.cols)
        self.has_base = EXPERT_IDX["tok_flow_0.035"] in cols_set
        self.has_rec = EXPERT_IDX["tok_rec"] in cols_set
        self.has_d32 = EXPERT_IDX["dmh32"] in cols_set
        self.has_d64 = EXPERT_IDX["dmh64_bi"] in cols_set

    def masks_from_cols(self, c_bi: torch.Tensor, c_tr: torch.Tensor, c_qd: torch.Tensor, ag: torch.Tensor) -> torch.Tensor:
        if not self.has_agree:
            return torch.stack([
                c_qd >= self.q_cut, (c_qd > 0) & (c_qd < self.q_cut),
                (c_qd == 0) & (c_tr >= self.t_cut), (c_qd == 0) & (c_tr > 0) & (c_tr < self.t_cut),
                (c_qd == 0) & (c_tr == 0) & (c_bi >= self.b_cut), (c_qd == 0) & (c_tr == 0) & (c_bi < self.b_cut),
            ], dim=1).float()
        ag_hi = ag >= 0.50
        ag_lo = ~ag_hi
        return torch.stack([
            ag_hi & (c_qd > 0), ag_hi & (c_qd == 0) & (c_tr >= self.t_cut),
            ag_hi & (c_qd == 0) & (c_tr < self.t_cut) & (ag >= self.ag_med_hi),
            ag_hi & (c_qd == 0) & (c_tr < self.t_cut) & (ag < self.ag_med_hi),
            ag_lo & (c_qd >= self.q_cut), ag_lo & (c_qd > 0) & (c_qd < self.q_cut),
            ag_lo & (c_qd == 0) & (c_tr >= self.t_cut), ag_lo & (c_qd == 0) & (c_tr > 0) & (c_tr < self.t_cut),
            ag_lo & (c_qd == 0) & (c_tr == 0) & (c_bi >= self.b_cut), ag_lo & (c_qd == 0) & (c_tr == 0) & (c_bi < self.b_cut),
        ], dim=1).float()

    def _regime_masks(self, M_all: torch.Tensor) -> torch.Tensor:
        c_bi, c_tr, c_qd = M_all[:, META_IDX["c_bi"]], M_all[:, META_IDX["c_tr"]], M_all[:, META_IDX["c_qd"]]
        ag = M_all[:, self.agree_cols].max(dim=1).values if self.has_agree else torch.zeros_like(c_bi)
        return self.masks_from_cols(c_bi, c_tr, c_qd, ag)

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

    w_base = (p_tok_base_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6) * ((ag_base_h >= 0.50).float() if ff.has_base else 0.0)
    w_rec = (p_tok_rec_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6) * ((torch.max(ag1_h, ag_bi_h) >= 0.50).float() if ff.has_rec else 0.0)
    w_d32 = (p_dmh32_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6) * ((torch.max(ag1_h, ag_base_h) >= 0.50).float() if ff.has_d32 else 0.0)
    w_d64 = (p_dmh64_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6) * ((ag_bi_h >= 0.50).float() if ff.has_d64 else 0.0)

    w_tot = w_base + w_rec + w_d32 + w_d64
    valid_overlay = w_tot.squeeze(1) > 1e-5
    if not valid_overlay.any():
        return p_mix

    w_norm = w_tot[valid_overlay]
    m_mem = (
        (w_base[valid_overlay] / w_norm) * p_tok_base_h[valid_overlay]
        + (w_rec[valid_overlay] / w_norm) * p_tok_rec_h[valid_overlay]
        + (w_d32[valid_overlay] / w_norm) * p_dmh32_h[valid_overlay]
        + (w_d64[valid_overlay] / w_norm) * p_dmh64_h[valid_overlay]
    )
    tau = 1.0 / float(p_mix.shape[-1])
    hit_sub = hit.clone()
    hit_sub[hit] = valid_overlay
    delta_mem = (2.0 * ag[hit_sub] - 1.0).clamp(min=tau)
    m_mix = p_mix[hit_sub].max(dim=-1).values
    g_floor = ((m_mix + tau) / (m_mix + delta_mem)).clamp(max=1.0).unsqueeze(1)
    p_mix = p_mix.clone()
    p_mix[hit_sub] = (1.0 - g_floor) * p_mix[hit_sub] + g_floor * m_mem
    return p_mix


class NonBPLM(NonBPBackbone):
    """Pruned NonBPLM: 10 n-gram tables, single flow cluster pipeline, dual-head DMH memory."""

    @torch.no_grad()
    def _refresh_eval_cache(self):
        if not self._dirty_eval_cache:
            return
        self.flush_all_ngrams()
        if self.M_flow is None:
            self.rebuild_clusters_from_ring()
        V = self.cfg.vocab_size
        uni_p = self.uni_cnt / self.uni_cnt.sum()

        p_fl = self.flow_cnt + empirical_dirichlet_precision(self.flow_cnt, uni_p) * uni_p.unsqueeze(0)
        self.flow_probs = (p_fl / p_fl.sum(dim=-1, keepdim=True)).bfloat16()

        if self.t_bi.full_k.numel() > 0:
            cont_cnt = torch.bincount(self.t_bi.full_k & 0xFFFF, minlength=V).float()
            p_c = cont_cnt + empirical_dirichlet_precision(cont_cnt.unsqueeze(0), uni_p) * uni_p
            self.p_cont = (p_c / p_c.sum().clamp(min=1e-12)).contiguous()
        else:
            self.p_cont = uni_p.contiguous()

        kn_tbls = {
            "bi": self.t_bi, "tri": self.t_tri, "quad": self.t_quad,
            "cls_tri": self.t_cls_tri, "cls_quad": self.t_cls_quad,
            "cls_quad_mid": self.t_cls_quad_mid, "skip_tr": self.t_skip_tr, "skip_tr_end": self.t_skip_tr_end,
        }
        for nm, tbl in kn_tbls.items():
            if hasattr(tbl, "kn_D_est") and tbl.full_c.numel() > 0:
                self.kn_D[nm] = tbl.kn_D_est
            elif tbl.full_c.numel() > 0:
                n1, n2 = float((tbl.full_c == 1.0).sum().item()), float((tbl.full_c == 2.0).sum().item())
                self.kn_D[nm] = max(1e-3, min(1.0 - 1e-3, (n1 / (n1 + 2.0 * n2)) if (n1 > 0.0 and n2 > 0.0) else 0.5))
            else:
                self.kn_D[nm] = 0.5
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

    @staticmethod
    def _dmh_surprisal_beta(tok_ids: torch.Tensor, uni_p: torch.Tensor) -> torch.Tensor:
        lp = -torch.log(uni_p.clamp(min=1e-9))
        return (lp[tok_ids] / (2.0 * (uni_p * lp).sum())).clamp(min=0.0, max=1.0)

    def _dmh_decay(self, T: int, bigram: bool) -> float:
        if self.cfg.dmh_decay is None:
            return 1.0 - (0.5 if bigram else 1.0) / float(T)
        return self.cfg.dmh_bi_decay if bigram else self.cfg.dmh_decay

    def _dmh_params(self, vx: torch.Tensor, uni_p: torch.Tensor, bigram: bool):
        if bigram:
            H = self.cfg.dmh_bi_heads
            prev = torch.cat([vx[:, :1], vx[:, :-1]], dim=1)
            K = F.normalize(self.E_rand[vx] * self.E_rand_prev[prev], dim=-1)
            head_ids = (((vx * 2654435761) ^ (prev * 2246822519)) >> 16) & (H - 1)
        else:
            H = self.cfg.dmh_heads
            K = self.E_rand[vx]
            head_ids = ((vx * 2654435761) >> 16) & (H - 1)
        return K, head_ids, self._dmh_surprisal_beta(vx, uni_p)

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
                    S_next = decay * S_flat + beta_pad[:, l].view(-1, 1, 1) * ((V_pad[:, l, :] - pred).unsqueeze(-1) * kl.unsqueeze(1))
                    S_flat.copy_(torch.where(valid[:, l].view(-1, 1, 1), S_next, S_flat))
        rt = torch.bmm(S[torch.arange(B, device=self.dev), head_ids[:, -1]], K[:, -1, :].unsqueeze(-1)).squeeze(-1)
        p_d = F.softmax(self.dmh_scale * (rt.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)
        return S, p_d, rt.norm(dim=-1), K[:, -1].clone(), head_ids[:, -1].clone(), write_beta[:, -1].clone()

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
                S_flat = decay * S_flat + beta_pad[:, l].view(-1, 1, 1) * ((V_pad[:, l, :] - rt).unsqueeze(-1) * kl.unsqueeze(1))
        ret_flat = torch.empty((B * T, dh), device=self.dev, dtype=torch.float32)
        ret_flat[idx_mat[valid]] = ret_pad[valid]
        return ret_flat.view(B, T, dh)

    @torch.no_grad()
    def _dmh_scan_batch(self, vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, A_base, bigram: bool):
        B, T = vx.shape
        ret_f = self._dmh_scan_ret(vx, uni_p, bigram).reshape(-1, self.cfg.d_rand)
        yy_f, d_norm = vy.reshape(-1), ret_f.norm(dim=-1)
        next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
        A_c_flat = A_ctx.reshape(B * T, T)
        A_b_flat = A_base.reshape(B * T, T) if A_base is not None else None
        p_y = torch.empty((B * T,), device=self.dev, dtype=torch.float32)
        ag_ctx = torch.empty((B * T,), device=self.dev, dtype=torch.float32)
        ag_base = torch.empty((B * T,), device=self.dev, dtype=torch.float32) if A_base is not None else None
        for s in range(0, B * T, 1024):
            e = min(B * T, s + 1024)
            p_d = F.softmax(self.dmh_scale * (ret_f[s:e].bfloat16() @ E_val_t_bf) + self.dmh_prior_lam * b_tok_bf, dim=-1, dtype=torch.float32)
            p_y[s:e] = p_d.gather(1, yy_f[s:e].unsqueeze(1)).squeeze(1)
            p_ctx = p_d.gather(1, next_tok[torch.arange(s, e, device=self.dev) // T])
            ag_ctx[s:e] = (A_c_flat[s:e] * p_ctx).sum(dim=-1)
            if ag_base is not None:
                ag_base[s:e] = (A_b_flat[s:e] * p_ctx).sum(dim=-1)
        return p_y, ag_ctx, ag_base, d_norm

    def _combine_experts_vec(
        self, fc: FastEvalCache, W: torch.Tensor,
        tots, ferts, f1_mkn, f2_mkn, f3_mkn, lo_l, cnt_l,
        p_flow, p_d1, p_dbi,
        tok_next_hist, A_soft, w_doc, A_base, A_ctx,
        eps_fls: float | None = None,
        cnt_cpu: list[list[int]] | None = None,
        lo_cpu: list[list[int]] | None = None,
    ):
        B, V, dev = W.shape[0], fc.V, self.dev

        def _lam_kn(ti, D_k):
            return torch.where(tots[ti] > 0.0, (D_k * ferts[ti]) / tots[ti].clamp(min=1.0), 1.0).clamp(max=1.0)

        def _lam_mkn(ti, ms):
            D1, D2, D3 = fc.tbls[ti].mkn_D
            return torch.where(tots[ti] > 0.0, (D1 * f1_mkn[ms] + D2 * f2_mkn[ms] + D3 * f3_mkn[ms]) / tots[ti].clamp(min=1.0), 1.0).clamp(max=1.0)

        lam_bi, lam_tr, lam_qd, lam_5 = _lam_mkn(0, 0), _lam_mkn(1, 1), _lam_mkn(2, 2), _lam_mkn(9, 3)
        lam_ct, lam_cq, lam_skt, lam_cqm, lam_ske = (
            _lam_kn(3, self.kn_D["cls_tri"]),
            _lam_kn(4, self.kn_D["cls_quad"]),
            _lam_kn(6, self.kn_D["skip_tr"]),
            _lam_kn(7, self.kn_D["cls_quad_mid"]),
            _lam_kn(8, self.kn_D["skip_tr_end"]),
        )

        t5_v = tots[9]
        w_5_kn = W[:, EXPERT_IDX["five_kn_c2"]] * (t5_v >= 2.0).float()
        w_qd_kn = W[:, EXPERT_IDX["quad_kn"]] + W[:, EXPERT_IDX["five_kn_c2"]] * torch.where(t5_v >= 2.0, lam_5, 1.0)
        w_tr_kn = W[:, EXPERT_IDX["tri_kn"]] + w_qd_kn * lam_qd
        w_cq_kn = W[:, EXPERT_IDX["cls_quad_kn"]]
        w_ct_kn = W[:, EXPERT_IDX["cls_tri_kn"]] + w_cq_kn * lam_cq
        w_cqm_kn, w_skt_kn, w_ske_kn = W[:, EXPERT_IDX["cls_quad_mid_kn"]], W[:, EXPERT_IDX["skip_tr_kn"]], W[:, EXPERT_IDX["skip_tr_end_kn"]]
        w_bi_kn = W[:, EXPERT_IDX["bi_kn"]] + w_tr_kn * lam_tr + w_ct_kn * lam_ct + w_cqm_kn * lam_cqm + w_skt_kn * lam_skt + w_ske_kn * lam_ske
        w_pcont_eff = W[:, EXPERT_IDX["p_cont"]] + w_bi_kn * lam_bi

        p_em = (
            W[:, EXPERT_IDX["uni"]].unsqueeze(1) * fc.uni_p.unsqueeze(0)
            + w_pcont_eff.unsqueeze(1) * fc.p_cont.unsqueeze(0)
            + W[:, EXPERT_IDX["flow"]].unsqueeze(1) * p_flow
            + W[:, EXPERT_IDX["dmh32"]].unsqueeze(1) * p_d1
            + W[:, EXPERT_IDX["dmh64_bi"]].unsqueeze(1) * p_dbi
        )
        p_em.scatter_add_(1, tok_next_hist, (
            W[:, EXPERT_IDX["flow_soft_0.12"]].unsqueeze(1) * A_soft
            + W[:, EXPERT_IDX["doc_uni"]].unsqueeze(1) * w_doc
            + W[:, EXPERT_IDX["tok_flow_0.035"]].unsqueeze(1) * A_base
            + W[:, EXPERT_IDX["tok_rec"]].unsqueeze(1) * A_ctx
        ))

        z_w = torch.zeros_like(W[:, 0])
        w_mle_list = [z_w, z_w, z_w, W[:, EXPERT_IDX["cls_tri"]], W[:, EXPERT_IDX["cls_quad"]], W[:, EXPERT_IDX["cls_bi2"]], W[:, EXPERT_IDX["skip_tr"]], z_w, z_w, z_w]
        w_kn_list = [
            w_bi_kn, w_tr_kn, w_qd_kn,
            w_ct_kn, w_cq_kn, z_w,
            w_skt_kn, w_cqm_kn, w_ske_kn, w_5_kn,
        ]
        D_list = [0.0, 0.0, 0.0, self.kn_D["cls_tri"], self.kn_D["cls_quad"], 0.0, self.kn_D["skip_tr"], self.kn_D["cls_quad_mid"], self.kn_D["skip_tr_end"], 0.0]

        need_mpoe = eps_fls is not None
        main_mkn = torch.zeros((4, B, V), device=dev, dtype=torch.float32) if need_mpoe else None
        if cnt_cpu is None or lo_cpu is None:
            stacked = torch.stack([torch.stack(cnt_l, dim=0), torch.stack(lo_l, dim=0)], dim=0).tolist()
            cnt_cpu, lo_cpu = stacked[0], stacked[1]
        ar_B = torch.arange(B, device=dev) if B > 1 else None

        for i, tbl in enumerate(fc.tbls):
            tot_n = sum(cnt_cpu[i])
            if tot_n == 0:
                continue
            if B == 1:
                lo0 = lo_cpu[i][0]
                hi0 = lo0 + cnt_cpu[i][0]
                toks, c_hits, tot0 = tbl.full_k[lo0:hi0] & 0xFFFF, tbl.full_c[lo0:hi0], tots[i, 0].clamp(min=1.0)
                if i in _MKN_SLOTS:
                    D1, D2, D3 = tbl.mkn_D
                    kn_num = (c_hits - torch.where(c_hits == 1.0, D1, torch.where(c_hits == 2.0, D2, D3))).clamp(min=0.0)
                    if need_mpoe:
                        main_mkn[_MKN_SLOTS[i], 0].index_add_(0, toks, kn_num / tot0)
                else:
                    kn_num = (c_hits - D_list[i]).clamp(min=0.0)
                p_em[0].index_add_(0, toks, (w_mle_list[i][0] * c_hits + w_kn_list[i][0] * kn_num) / tot0)
            else:
                cnt_i, lo_i = cnt_l[i], lo_l[i]
                b_idx = torch.repeat_interleave(ar_B, cnt_i, output_size=tot_n)
                starts = torch.cumsum(cnt_i, dim=0) - cnt_i
                idx_in_tbl = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(starts - lo_i, cnt_i, output_size=tot_n)
                toks, c_hits, tot_sub = tbl.full_k[idx_in_tbl] & 0xFFFF, tbl.full_c[idx_in_tbl], tots[i, b_idx].clamp(min=1.0)
                if i in _MKN_SLOTS:
                    D1, D2, D3 = tbl.mkn_D
                    kn_num = (c_hits - torch.where(c_hits == 1.0, D1, torch.where(c_hits == 2.0, D2, D3))).clamp(min=0.0)
                    if need_mpoe:
                        main_mkn[_MKN_SLOTS[i]].index_put_((b_idx, toks), kn_num / tot_sub, accumulate=True)
                else:
                    kn_num = (c_hits - D_list[i]).clamp(min=0.0)
                p_em.index_put_((b_idx, toks), (w_mle_list[i][b_idx] * c_hits + w_kn_list[i][b_idx] * kn_num) / tot_sub, accumulate=True)

        if not need_mpoe:
            return p_em, None
        p_bi_kn_v = main_mkn[0] + lam_bi.unsqueeze(1) * fc.p_cont.unsqueeze(0)
        p_tr_kn_v = main_mkn[1] + lam_tr.unsqueeze(1) * p_bi_kn_v
        p_qd_kn_v = main_mkn[2] + lam_qd.unsqueeze(1) * p_tr_kn_v
        p_5_kn_v = main_mkn[3] + lam_5.unsqueeze(1) * p_qd_kn_v
        p_5c2 = torch.where((t5_v >= 2.0).unsqueeze(1), p_5_kn_v, p_qd_kn_v)

        p_fls = torch.zeros((B, V), device=dev, dtype=torch.float32)
        p_fls.scatter_add_(1, tok_next_hist, A_soft)
        p_fls_sm = (1.0 - eps_fls) * p_fls + eps_fls * fc.uni_p.unsqueeze(0)

        # 3-channel MPoE: [p_em, p_5c2, p_fls_sm]
        L_3 = torch.stack([
            torch.log(p_em.clamp(min=1e-9)),
            torch.log(p_5c2.clamp(min=1e-9)),
            torch.log(p_fls_sm.clamp(min=1e-9)),
        ], dim=0)
        return p_em, L_3

    @torch.no_grad()
    def _flow_cluster_probs(self, fl):
        vf, if_ = self._kvars_topk_with(self._kvars_cache, fl, k_top=4)
        return (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).float()

    @torch.no_grad()
    def collect_all(self, batches):
        fc = self._get_eval_cache()
        uni_p, p_cont_vec, b_tok_bf, E_val_t_bf = fc.uni_p, fc.p_cont, fc.b_tok_bf, fc.E_val_t_bf
        P_list, M_list = [], []
        for vx, vy in batches:
            B, T = vx.shape
            _, fl, e_seq = self.encode_coupled_flows(vx)
            tau_soft, doc_decay = _eval_flow_params(fl.shape[-1], T)
            A_base, A_ctx, mask_lt = self._tok_attention_mats(e_seq, fl)
            next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
            match = ((next_tok.unsqueeze(1) == vy.unsqueeze(2)) & mask_lt.unsqueeze(0)).float()

            sim_fl = self._krein_pair_batch(fl).masked_fill(~mask_lt.unsqueeze(0), -1e4)
            A_soft = F.softmax(sim_fl / tau_soft, dim=-1); A_soft[:, 0, :] = 0.0
            p_fl_soft = (A_soft * match).sum(dim=-1).reshape(-1)

            W_doc = _get_causal_exp_mat(max(T, 512), doc_decay, strict=True, device=self.dev)[:T, :T]
            p_doc_uni = ((W_doc.unsqueeze(0) * match).sum(dim=-1) / W_doc.sum(dim=-1).clamp(min=1e-6).unsqueeze(0)).reshape(-1)
            p_tf_base = (A_base * match).sum(dim=-1).reshape(-1)
            p_tok_rec = (A_ctx * match).sum(dim=-1).reshape(-1)
            max_att_ctx = A_ctx.max(dim=-1).values.reshape(-1)

            p_d1, ag1_c, ag1_b, d1_norm = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, A_base, bigram=False)
            p_dbi, agbi_c, _, _ = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, None, bigram=True)

            fl_f, vy_f = fl.reshape(-1, fl.shape[-1]), vy.reshape(-1)
            N = vy_f.numel()
            pf_y = torch.empty((N,), device=self.dev)
            for s in range(0, N, 1024):
                e = min(N, s + 1024)
                yy_c = vy_f[s:e].unsqueeze(1)
                vf, if_ = self._kvars_topk_with(self._kvars_cache, fl_f[s:e], k_top=4)
                pf_y[s:e] = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).gather(1, yy_c).squeeze(1).float()

            pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
            has1, has2, has3, all_true = pos_t >= 1, pos_t >= 2, pos_t >= 3, torch.ones_like(pos_t, dtype=torch.bool)
            w1 = vx.reshape(-1)
            w0 = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
            w_2 = torch.cat([vx[:, :2], vx[:, :-2]], dim=1).reshape(-1)
            w_3 = torch.cat([vx[:, :3], vx[:, :-3]], dim=1).reshape(-1)
            c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]

            c_bi_hit, c_bi, fb1, fb2, fb3 = self.t_bi.lookup_probs_and_mkn_fert(w1, vy_f, all_true)
            c_tr_hit, c_tr, ft1, ft2, ft3 = self.t_tri.lookup_probs_and_mkn_fert((w0 << 16) | w1, vy_f, has1)
            c_qd_hit, c_qd, fq1, fq2, fq3 = self.t_quad.lookup_probs_and_mkn_fert(self._hash4(w_2, w0, w1), vy_f, has2)
            c_5_hit, c_5, f51, f52, f53 = self.t_five.lookup_probs_and_mkn_fert(self._hash5(w_3, w_2, w0, w1), vy_f, has3)

            p_uni = uni_p[vy_f]
            c_ct_hit, c_ct, f_ct = self.t_cls_tri.lookup_probs_and_fert((c0_256 << 16) | w1, vy_f, has1)
            p_ct = torch.where(c_ct > 0.0, c_ct_hit / c_ct.clamp(min=1.0), 0.0)
            c_cq_hit, c_cq, f_cq = self.t_cls_quad.lookup_probs_and_fert((c_2_256 << 32) | (w0 << 16) | w1, vy_f, has2)
            p_cq = torch.where(c_cq > 0.0, c_cq_hit / c_cq.clamp(min=1.0), 0.0)
            p_cb2, _ = self.t_cls_bi2.lookup_probs((c0_256 << 16) | c1_256, vy_f, has1)
            c_skt_hit, c_skt, f_skt = self.t_skip_tr.lookup_probs_and_fert((w_2 << 16) | w1, vy_f, has2)
            p_skt = torch.where(c_skt > 0.0, c_skt_hit / c_skt.clamp(min=1.0), 0.0)
            c_cqm_hit, c_cqm, f_cqm = self.t_cls_quad_mid.lookup_probs_and_fert((w_2 << 24) | (c0_256 << 16) | w1, vy_f, has2)
            c_ske_hit, c_ske, f_ske = self.t_skip_tr_end.lookup_probs_and_fert((w_2 << 16) | w0, vy_f, has2)

            p_cont_y = p_cont_vec[vy_f]
            p_bi_kn, _ = _mkn_prob_scalar(c_bi_hit, c_bi, fb1, fb2, fb3, self.t_bi.mkn_D, p_cont_y)
            p_tr_kn, _ = _mkn_prob_scalar(c_tr_hit, c_tr, ft1, ft2, ft3, self.t_tri.mkn_D, p_bi_kn)
            p_qd_kn, _ = _mkn_prob_scalar(c_qd_hit, c_qd, fq1, fq2, fq3, self.t_quad.mkn_D, p_tr_kn)
            p_5_kn, _ = _mkn_prob_scalar(c_5_hit, c_5, f51, f52, f53, self.t_five.mkn_D, p_qd_kn)
            p_5_c2 = torch.where(c_5 >= 2.0, p_5_kn, p_qd_kn)

            p_ct_kn = _kn_prob_scalar(c_ct_hit, c_ct, f_ct, self.kn_D["cls_tri"], p_bi_kn)
            p_cq_kn = _kn_prob_scalar(c_cq_hit, c_cq, f_cq, self.kn_D["cls_quad"], p_ct_kn)
            p_cqm_kn = _kn_prob_scalar(c_cqm_hit, c_cqm, f_cqm, self.kn_D["cls_quad_mid"], p_bi_kn)
            p_skt_kn = _kn_prob_scalar(c_skt_hit, c_skt, f_skt, self.kn_D["skip_tr"], p_bi_kn)
            p_ske_kn = _kn_prob_scalar(c_ske_hit, c_ske, f_ske, self.kn_D["skip_tr_end"], p_bi_kn)

            expert_map = {
                "uni": p_uni,
                "flow": pf_y,
                "flow_soft_0.12": p_fl_soft,
                "tok_flow_0.035": p_tf_base,
                "tok_rec": p_tok_rec,
                "dmh32": p_d1,
                "dmh64_bi": p_dbi,
                "cls_tri": p_ct,
                "cls_quad": p_cq,
                "cls_bi2": p_cb2,
                "skip_tr": p_skt,
                "doc_uni": p_doc_uni,
                "p_cont": p_cont_y,
                "bi_kn": p_bi_kn,
                "tri_kn": p_tr_kn,
                "quad_kn": p_qd_kn,
                "cls_tri_kn": p_ct_kn,
                "cls_quad_kn": p_cq_kn,
                "cls_quad_mid_kn": p_cqm_kn,
                "skip_tr_kn": p_skt_kn,
                "skip_tr_end_kn": p_ske_kn,
                "five_kn_c2": p_5_c2,
            }
            meta_map = {
                "pos": pos_t.float(),
                "c_bi": c_bi,
                "c_tr": c_tr,
                "c_qd": c_qd,
                "agree_1_ctx": ag1_c,
                "agree_bi_ctx": agbi_c,
                "agree_1_base": ag1_b,
                "max_att_ctx": max_att_ctx,
                "dmh1_norm": d1_norm,
            }
            P_list.append(torch.stack([expert_map[k] for k in EXPERT_NAMES], dim=1))
            M_list.append(torch.stack([meta_map[k] for k in META_NAMES], dim=1))
        return torch.cat(P_list, dim=0), torch.cat(M_list, dim=0)

    @torch.no_grad()
    def full_dist_at_last(self, vx: torch.Tensor):
        fc = self._get_eval_cache()
        B, T = vx.shape
        assert T >= 4, "Need at least 4 context tokens"
        _, fl, e_seq = self.encode_coupled_flows(vx)
        _, p_d1, d1_norm, _, _, _ = self._fast_dmh_scan_last(fc, vx, bigram=False)
        _, p_dbi, _, _, _, _ = self._fast_dmh_scan_last(fc, vx, bigram=True)
        e_prev = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        rep_base, rep_ctx, temp_b, temp_c, m_alibi = self._build_tok_reps(e_seq, e_prev, fl, T)
        tau_soft, doc_decay = _eval_flow_params(fl.shape[-1], T)
        j_ramp = m_alibi * (torch.arange(T - 1, device=self.dev, dtype=torch.float32) / max(1.0, float(T - 1))).unsqueeze(0)

        w_3, w_2, w0, w1 = vx[:, -4], vx[:, -3], vx[:, -2], vx[:, -1]
        fl_curr, fl_hist = fl[:, -1], fl[:, :-1]
        tok_next_hist = vx[:, 1:]
        V = fc.V

        P_all = torch.zeros((B, len(EXPERT_NAMES), V), device=self.dev, dtype=torch.float32)
        P_all[:, EXPERT_IDX["uni"], :] = fc.uni_p.unsqueeze(0)
        P_all[:, EXPERT_IDX["flow"], :] = self._flow_cluster_probs(fl_curr)

        # 10 tables: [bi, tri, quad, cls_tri, cls_quad, cls_bi2, skip_tr, cls_quad_mid, skip_tr_end, five]
        dists, tots, ferts, f1, f2, f3 = lookup_dists_and_mkn_multi(fc.tbls, self._build_ngram_keys(w_3, w_2, w0, w1), V)
        P_all[:, EXPERT_IDX["cls_tri"], :] = dists[3]
        P_all[:, EXPERT_IDX["cls_quad"], :] = dists[4]
        P_all[:, EXPERT_IDX["cls_bi2"], :] = dists[5]
        P_all[:, EXPERT_IDX["skip_tr"], :] = dists[6]

        p_cont_b = fc.p_cont.unsqueeze(0).expand(B, -1)
        p_bi_kn = _mkn_dist_vec(dists[0], tots[0], f1[0], f2[0], f3[0], self.t_bi.mkn_D, p_cont_b)
        p_tr_kn = _mkn_dist_vec(dists[1], tots[1], f1[1], f2[1], f3[1], self.t_tri.mkn_D, p_bi_kn)
        p_qd_kn = _mkn_dist_vec(dists[2], tots[2], f1[2], f2[2], f3[2], self.t_quad.mkn_D, p_tr_kn)
        p_5_kn = _mkn_dist_vec(dists[9], tots[9], f1[3], f2[3], f3[3], self.t_five.mkn_D, p_qd_kn)

        P_all[:, EXPERT_IDX["p_cont"], :] = p_cont_b
        P_all[:, EXPERT_IDX["bi_kn"], :] = p_bi_kn
        P_all[:, EXPERT_IDX["tri_kn"], :] = p_tr_kn
        P_all[:, EXPERT_IDX["quad_kn"], :] = p_qd_kn
        P_all[:, EXPERT_IDX["five_kn_c2"], :] = torch.where((tots[9] >= 2.0).unsqueeze(1), p_5_kn, p_qd_kn)
        P_all[:, EXPERT_IDX["cls_tri_kn"], :] = _kn_dist_vec(dists[3], tots[3], ferts[3], self.kn_D["cls_tri"], p_bi_kn)
        P_all[:, EXPERT_IDX["cls_quad_kn"], :] = _kn_dist_vec(dists[4], tots[4], ferts[4], self.kn_D["cls_quad"], P_all[:, EXPERT_IDX["cls_tri_kn"], :])
        P_all[:, EXPERT_IDX["cls_quad_mid_kn"], :] = _kn_dist_vec(dists[7], tots[7], ferts[7], self.kn_D["cls_quad_mid"], p_bi_kn)
        P_all[:, EXPERT_IDX["skip_tr_kn"], :] = _kn_dist_vec(dists[6], tots[6], ferts[6], self.kn_D["skip_tr"], p_bi_kn)
        P_all[:, EXPERT_IDX["skip_tr_end_kn"], :] = _kn_dist_vec(dists[8], tots[8], ferts[8], self.kn_D["skip_tr_end"], p_bi_kn)

        split = (fl_curr.shape[-1] * 3) // 4
        sim_fl = torch.bmm(fl_curr.unsqueeze(1)[:, :, :split], fl_hist[:, :, :split].transpose(1, 2)).squeeze(1) - 0.5 * F.relu(
            -torch.bmm(fl_curr.unsqueeze(1)[:, :, split:], fl_hist[:, :, split:].transpose(1, 2)).squeeze(1)
        )
        P_all[:, EXPERT_IDX["flow_soft_0.12"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_soft, dim=-1))

        d_doc = torch.arange(T - 1, 0, -1, device=self.dev, dtype=torch.float32)
        w_doc = doc_decay ** d_doc
        P_all[:, EXPERT_IDX["doc_uni"], :].scatter_add_(1, tok_next_hist, (w_doc / w_doc.sum().clamp(min=1e-6)).unsqueeze(0).expand(B, -1))

        A_base = F.softmax(torch.bmm(rep_base[:, -1].unsqueeze(1), rep_base[:, :-1].transpose(1, 2)).squeeze(1) / temp_b, dim=-1)
        sim_c = torch.bmm(rep_ctx[:, -1].unsqueeze(1), rep_ctx[:, :-1].transpose(1, 2)).squeeze(1) + j_ramp
        A_ctx = F.softmax(sim_c / temp_c, dim=-1)
        P_all[:, EXPERT_IDX["tok_flow_0.035"], :].scatter_add_(1, tok_next_hist, A_base)
        P_all[:, EXPERT_IDX["tok_rec"], :].scatter_add_(1, tok_next_hist, A_ctx)
        P_all[:, EXPERT_IDX["dmh32"], :], P_all[:, EXPERT_IDX["dmh64_bi"], :] = p_d1, p_dbi

        p_d1_hist = p_d1.gather(1, tok_next_hist)
        meta_c = torch.zeros((B, len(META_NAMES)), device=self.dev, dtype=torch.float32)
        meta_c[:, META_IDX["pos"]] = float(T - 1)
        meta_c[:, META_IDX["c_bi"]], meta_c[:, META_IDX["c_tr"]], meta_c[:, META_IDX["c_qd"]] = tots[0], tots[1], tots[2]
        meta_c[:, META_IDX["agree_1_ctx"]] = (A_ctx * p_d1_hist).sum(dim=-1)
        meta_c[:, META_IDX["agree_bi_ctx"]] = (A_ctx * p_dbi.gather(1, tok_next_hist)).sum(dim=-1)
        meta_c[:, META_IDX["agree_1_base"]] = (A_base * p_d1_hist).sum(dim=-1)
        meta_c[:, META_IDX["max_att_ctx"]] = A_ctx.max(dim=-1).values
        meta_c[:, META_IDX["dmh1_norm"]] = d1_norm
        return P_all, meta_c

    def _step_flow(self, fc: FastEvalCache, s_prev, zf_prev, vf_prev, hub_acc, e_last, tok_new: torch.Tensor, update_hub: bool = True):
        B, dr, d_fast = tok_new.shape[0], fc.dr, fc.d_fast
        e_new = self.E_base[tok_new]
        u_p, v_p = s_prev[:, 0::2], s_prev[:, 1::2]
        uc = e_new[:, 0::2] + fc.spiral_a * u_p - fc.spiral_b * v_p
        vc = e_new[:, 1::2] + fc.spiral_b * u_p + fc.spiral_a * v_p
        s_new = torch.stack([uc, vc], dim=-1).reshape(B, dr)

        t_norm = 1.0 + 0.5 + (1.0 / 6.0)
        pair_bind = smooth_softsign(e_new * e_last, delta=1.0 / float(dr))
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

    @torch.no_grad()
    def stream_em_and_poe_chunks(self, batches, fit_res: dict, eps_fls: float = 0.5, chunk: int = 256):
        fc = self._get_eval_cache()
        ff = _get_fast_fit_table(fit_res, self.dev)
        ag_cols_local = [c - 4 for c in ff.agree_cols]

        for vx, vy in batches:
            B, T = vx.shape
            _, fl, e_seq = self.encode_coupled_flows(vx)
            tau_soft, doc_decay = _eval_flow_params(fl.shape[-1], T)
            A_base, A_ctx, mask_lt = self._tok_attention_mats(e_seq, fl)
            next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)

            sim_fl = self._krein_pair_batch(fl).masked_fill(~mask_lt.unsqueeze(0), -1e4)
            A_soft = F.softmax(sim_fl / tau_soft, dim=-1); A_soft[:, 0, :] = 0.0
            W_doc = _get_causal_exp_mat(max(T, 512), doc_decay, strict=True, device=self.dev)[:T, :T]
            W_doc = W_doc / W_doc.sum(dim=-1).clamp(min=1e-6).unsqueeze(1)
            W_doc[0] = 0.0

            ret1 = self._dmh_scan_ret(vx, fc.uni_p, bigram=False).reshape(-1, self.cfg.d_rand)
            retbi = self._dmh_scan_ret(vx, fc.uni_p, bigram=True).reshape(-1, self.cfg.d_rand)

            fl_f, vy_f = fl.reshape(-1, fl.shape[-1]), vy.reshape(-1)
            N = vy_f.numel()
            pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
            has1, has2, has3, all_true = pos_t >= 1, pos_t >= 2, pos_t >= 3, torch.ones_like(pos_t, dtype=torch.bool)
            w1 = vx.reshape(-1)
            w0 = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
            w_2 = torch.cat([vx[:, :min(2, T)], vx[:, :max(0, T - 2)]], dim=1).reshape(-1)
            w_3 = torch.cat([vx[:, :min(3, T)], vx[:, :max(0, T - 3)]], dim=1).reshape(-1)

            keys_all = self._build_ngram_keys(w_3, w_2, w0, w1)
            masks_all = [all_true, has1, has2, has1, has2, has1, has2, has2, has2, has3]
            tots, ferts, f1_mkn, f2_mkn, f3_mkn, lo_l, cnt_l = _lookup_tables_csr(fc.tbls, keys_all, masks_all)
            stacked_b = torch.stack([torch.stack(cnt_l, dim=0), torch.stack(lo_l, dim=0)], dim=0).tolist()
            cnt_b_cpu, lo_b_cpu = stacked_b[0], stacked_b[1]

            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                idx_pos = torch.arange(s, e, device=self.dev)
                b_ix, t_ix = idx_pos // T, idx_pos % T
                nxt_c = next_tok[b_ix]

                p_d1 = F.softmax(self.dmh_scale * (ret1[s:e].bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)
                p_dbi = F.softmax(self.dmh_scale * (retbi[s:e].bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)

                A_c_sub, A_b_sub = A_ctx[b_ix, t_ix], A_base[b_ix, t_ix]
                p_d1_nxt = p_d1.gather(1, nxt_c)
                ag_sel = torch.stack([
                    (A_c_sub * p_d1_nxt).sum(dim=-1),
                    (A_c_sub * p_dbi.gather(1, nxt_c)).sum(dim=-1),
                    (A_b_sub * p_d1_nxt).sum(dim=-1),
                ], dim=1)

                c_bi_s, c_tr_s, c_qd_s = tots[0, s:e], tots[1, s:e], tots[2, s:e]
                ag = ag_sel[:, ag_cols_local].max(dim=1).values if ff.has_agree else torch.zeros_like(c_bi_s)
                masks = ff.masks_from_cols(c_bi_s, c_tr_s, c_qd_s, ag)
                reg_id, W = masks.argmax(dim=1), masks @ ff.W_table

                p_flow = self._flow_cluster_probs(fl_f[s:e])

                _, L_3 = self._combine_experts_vec(
                    fc, W, tots[:, s:e], ferts[:, s:e], f1_mkn[:, s:e], f2_mkn[:, s:e], f3_mkn[:, s:e],
                    [t[s:e] for t in lo_l], [t[s:e] for t in cnt_l],
                    p_flow, p_d1, p_dbi,
                    nxt_c, A_soft[b_ix, t_ix], W_doc[t_ix],
                    A_b_sub, A_c_sub, eps_fls=eps_fls,
                    cnt_cpu=[c[s:e] for c in cnt_b_cpu], lo_cpu=[l[s:e] for l in lo_b_cpu],
                )
                yield L_3, vy_f[s:e], reg_id, pos_t[s:e]

    @torch.no_grad()
    def _fast_eval_and_predict(
        self, fc: FastEvalCache, ff: FastFitTable,
        fl1, w_3, w_2, w0, w1,
        p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
        g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
        e_curr, fl_curr, e_prev, p_d1, d1_norm, p_dbi, T_cur: int,
    ):
        dev, B, V = self.dev, fl1.shape[0], fc.V
        rep_base_curr, rep_ctx_curr, temp_b, temp_c, m_alibi = self._build_tok_reps(e_curr, e_prev, fl_curr, T_cur)
        tau_soft, doc_decay = _eval_flow_params(fl_curr.shape[-1], T_cur)
        j_ramp = m_alibi * (torch.arange(T_cur - 1, device=dev, dtype=torch.float32) / max(1.0, float(T_cur - 1))).unsqueeze(0)

        split = (fl_curr.shape[-1] * 3) // 4
        sim_fl_p = (fl_curr[:, :split] @ p_fl_T[:split, :]) - 0.5 * F.relu(-(fl_curr[:, split:] @ p_fl_T[split:, :]))
        sim_b_p, sim_c_p = rep_base_curr @ p_rep_base_T, rep_ctx_curr @ p_rep_ctx_T

        if g_fl_hist.shape[1] > 0:
            if g_fl_hist.shape[0] == 1 and B > 1:
                sim_fl_g = (fl_curr[:, :split] @ g_fl_hist[0, :, :split].T) - 0.5 * F.relu(-(fl_curr[:, split:] @ g_fl_hist[0, :, split:].T))
                sim_b_g, sim_c_g = rep_base_curr @ g_rep_base_hist[0].T, rep_ctx_curr @ g_rep_ctx_hist[0].T
            else:
                sim_fl_g = torch.bmm(fl_curr.unsqueeze(1)[:, :, :split], g_fl_hist[:, :, :split].transpose(1, 2)).squeeze(1) - 0.5 * F.relu(
                    -torch.bmm(fl_curr.unsqueeze(1)[:, :, split:], g_fl_hist[:, :, split:].transpose(1, 2)).squeeze(1)
                )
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

        d_doc = torch.arange(T_cur - 1, 0, -1, device=dev, dtype=torch.float32)
        w_doc = doc_decay ** d_doc
        w_doc = (w_doc / w_doc.sum().clamp(min=1e-6)).unsqueeze(0).expand(B, -1)

        tots, ferts, f1_mkn, f2_mkn, f3_mkn, lo_l, cnt_l = _lookup_tables_csr(fc.tbls, self._build_ngram_keys(w_3, w_2, w0, w1))

        p_d1_hist = p_d1.gather(1, tok_next_hist)
        meta_c = torch.zeros((B, len(META_NAMES)), device=dev, dtype=torch.float32)
        meta_c[:, META_IDX["pos"]] = float(T_cur - 1)
        meta_c[:, META_IDX["c_bi"]], meta_c[:, META_IDX["c_tr"]], meta_c[:, META_IDX["c_qd"]] = tots[0], tots[1], tots[2]
        meta_c[:, META_IDX["agree_1_ctx"]] = (A_ctx * p_d1_hist).sum(dim=-1)
        meta_c[:, META_IDX["agree_bi_ctx"]] = (A_ctx * p_dbi.gather(1, tok_next_hist)).sum(dim=-1)
        meta_c[:, META_IDX["agree_1_base"]] = (A_base * p_d1_hist).sum(dim=-1)
        meta_c[:, META_IDX["max_att_ctx"]] = A_ctx.max(dim=-1).values
        meta_c[:, META_IDX["dmh1_norm"]] = d1_norm

        W_all, reg_id = ff.regime_weights_and_ids(meta_c)
        p_flow = self._flow_cluster_probs(fl1)

        eps_fls = ff.mpoe_eps if ff.mpoe_weights is not None else None
        p_mix, L_3 = self._combine_experts_vec(
            fc, W_all, tots, ferts, f1_mkn, f2_mkn, f3_mkn, lo_l, cnt_l,
            p_flow, p_d1, p_dbi,
            tok_next_hist, A_soft, w_doc, A_base, A_ctx,
            eps_fls=eps_fls,
        )
        if ff.mpoe_weights is not None:
            p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_3).sum(dim=0), dim=-1)

        ag = meta_c[:, ff.agree_cols].max(dim=1).values if ff.has_agree else torch.zeros_like(tots[2])
        hit = (ag > 0.50) & (tots[2] < ff.q_cut)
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
        S_1, p_d1, d1_norm, k1, h1, b1 = self._fast_dmh_scan_last(fc, vx, bigram=False)
        S_bi, p_dbi, _, kbi, hbi, bbi = self._fast_dmh_scan_last(fc, vx, bigram=True)
        e_prev_seq = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        rep_base, rep_ctx, *_ = self._build_tok_reps(e_seq, e_prev_seq, fl, T)

        p_fl_T, p_rep_base_T, p_rep_ctx_T = fl[0, :-1].T.contiguous(), rep_base[0, :-1].T.contiguous(), rep_ctx[0, :-1].T.contiguous()
        p_tok_next = vx[:, 1:].clone()
        g_fl_hist = torch.empty((1, 0, fl.shape[-1]), device=self.dev, dtype=torch.float32)
        g_rep_base_hist = torch.empty((1, 0, rep_base.shape[-1]), device=self.dev, dtype=torch.float32)
        g_rep_ctx_hist = torch.empty((1, 0, rep_ctx.shape[-1]), device=self.dev, dtype=torch.float32)
        g_tok_next_hist = torch.empty((1, 0), device=self.dev, dtype=torch.long)

        p_mix, meta_c, _, _ = self._fast_eval_and_predict(
            fc, ff, fl[:, -1], vx[:, -4], vx[:, -3], vx[:, -2], vx[:, -1],
            p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok_next,
            g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
            e_seq[:, -1], fl[:, -1], e_seq[:, -2], p_d1, d1_norm, p_dbi, T,
        )
        return FastDecodeState(
            t_cur=T, s_prev=s_last, zf_prev=zf_last, vf_prev=vf_last, hub_acc=hub_acc, e_last=e_last,
            w_3=vx[:, -4].clone(), w_2=vx[:, -3].clone(), w0=vx[:, -2].clone(), w1=vx[:, -1].clone(),
            p_fl_T=p_fl_T, p_rep_base_T=p_rep_base_T, p_rep_ctx_T=p_rep_ctx_T, p_tok_next=p_tok_next,
            g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist, g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
            fl_curr=fl[:, -1].clone(), rep_base_curr=rep_base[:, -1].clone(), rep_ctx_curr=rep_ctx[:, -1].clone(),
            S_1_base=S_1, S_bi_base=S_bi, k_last_1=k1, hid_last_1=h1, beta_last_1=b1,
            k_last_bi=kbi, hid_last_bi=hbi, beta_last_bi=bbi, p_mix=p_mix, meta_c=meta_c,
        )

    @torch.no_grad()
    def _fast_step_state(self, fc: FastEvalCache, ff: FastFitTable, st: FastDecodeState, tok_new: torch.Tensor, lookahead: bool = False):
        B = tok_new.shape[0]
        decay1, decay_bi = self._dmh_decay(st.t_cur, False), self._dmh_decay(st.t_cur, True)
        V_next = fc.E_val_dmh[tok_new]

        S_h1 = st.S_1_base[0, st.hid_last_1]
        pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
        S_1_upd = decay1 * S_h1 + st.beta_last_1.view(-1, 1, 1) * ((V_next - pred1).unsqueeze(-1) * st.k_last_1.unsqueeze(1))

        S_hbi = st.S_bi_base[0, st.hid_last_bi]
        pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
        S_bi_upd = decay_bi * S_hbi + st.beta_last_bi.view(-1, 1, 1) * ((V_next - pred_bi).unsqueeze(-1) * st.k_last_bi.unsqueeze(1))

        h_new_1 = ((tok_new * 2654435761) >> 16) & (self.cfg.dmh_heads - 1)
        h_new_bi = (((tok_new * 2654435761) ^ (st.w1 * 2246822519)) >> 16) & (self.cfg.dmh_bi_heads - 1)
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
        p_d1 = F.softmax(self.dmh_scale * (rt1.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)

        k_new_bi = F.normalize(self.E_rand[tok_new] * self.E_rand_prev[st.w1], dim=-1)
        rtbi = torch.bmm(S_read_bi, k_new_bi.unsqueeze(-1)).squeeze(-1)
        p_dbi = F.softmax(self.dmh_scale * (rtbi.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)

        g_fl_hist = torch.cat([st.g_fl_hist, st.fl_curr.unsqueeze(1)], dim=1)
        g_rep_base_hist = torch.cat([st.g_rep_base_hist, st.rep_base_curr.unsqueeze(1)], dim=1)
        g_rep_ctx_hist = torch.cat([st.g_rep_ctx_hist, st.rep_ctx_curr.unsqueeze(1)], dim=1)
        g_tok_next_hist = torch.cat([st.g_tok_next_hist.expand(B, -1), tok_new.unsqueeze(1)], dim=1)

        t_new = st.t_cur + 1
        w_3_new, w_2_new, w0_new, w1_new = st.w_2.expand(B), st.w0.expand(B), st.w1.expand(B), tok_new
        p_mix, meta_c, rep_base_curr, rep_ctx_curr = self._fast_eval_and_predict(
            fc, ff, fl_new, w_3_new, w_2_new, w0_new, w1_new,
            st.p_fl_T, st.p_rep_base_T, st.p_rep_ctx_T, st.p_tok_next,
            g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
            e_new, fl_new, st.e_last.expand(B, -1), p_d1, rt1.norm(dim=-1), p_dbi, t_new,
        )
        if lookahead:
            return p_mix

        b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)
        return FastDecodeState(
            t_cur=t_new, s_prev=s_new, zf_prev=zf_new, vf_prev=vf_new, hub_acc=hub_acc_new, e_last=e_new,
            w_3=w_3_new, w_2=w_2_new, w0=w0_new, w1=w1_new,
            p_fl_T=st.p_fl_T, p_rep_base_T=st.p_rep_base_T, p_rep_ctx_T=st.p_rep_ctx_T, p_tok_next=st.p_tok_next,
            g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist, g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
            fl_curr=fl_new, rep_base_curr=rep_base_curr, rep_ctx_curr=rep_ctx_curr,
            S_1_base=st.S_1_base, S_bi_base=st.S_bi_base, k_last_1=k_new_1, hid_last_1=h_new_1, beta_last_1=b_new,
            k_last_bi=k_new_bi, hid_last_bi=h_new_bi, beta_last_bi=b_new, p_mix=p_mix, meta_c=meta_c,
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

    if agree_cols:
        m_ag = Mc[:, agree_cols].max(dim=1).values >= 0.50
        w_ag_all = shrink(m_ag, w_global)
        w_ag_free = shrink(m_ag & (Mc[:, META_IDX["c_qd"]] == 0) & (Mc[:, META_IDX["c_tr"]] == 0), w_ag_all)
    else:
        w_ag_all = w_ag_free = w_global

    pv_mix = torch.empty((Pv.shape[0],), device=Pv.device, dtype=torch.float32)
    w_dict = {}
    for (rnm, cm), (_, vm) in zip(reg_fn(Mc), reg_fn(Mv)):
        parent = w_ag_free if rnm in ("ag_hi_top", "ag_hi_mid") else (w_ag_all if rnm.startswith("ag_hi_") else w_global)
        wr = shrink(cm, parent)
        if vm.any():
            pv_mix[vm] = Pv_s[vm] @ wr
        w_dict[rnm] = wr

    nll, pos = -torch.log(pv_mix.clamp(min=1e-9)), Mv[:, META_IDX["pos"]]
    m_vals = torch.stack([
        nll[pos >= 4].mean(), nll[(pos >= 16) & (pos < 64)].mean(),
        nll[(pos >= 64) & (pos < 256)].mean(), nll[(pos >= 256) & (pos < 512)].mean(),
        nll[pos >= 512].mean() if (pos >= 512).any() else torch.tensor(float("nan"), device=nll.device),
    ]).tolist()
    t_max = int(pos.max().item())
    return {
        "val_ce": m_vals[0], "b_16_63": m_vals[1], "b_64_255": m_vals[2], "b_256_511": m_vals[3], "b_512p": m_vals[4],
        "gen": float(nll[pos == t_max].mean().item()), "t_max": t_max,
        "cols": list(cols), "regimes_fn": reg_fn, "w": w_dict,
        "agree_meta_cols": list(agree_cols), "q_cut": reg_fn.q_cut, "t_cut": reg_fn.t_cut,
    }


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
    eps_fls = float(mpoe_fit["mpoe_eps"][0] if isinstance(mpoe_fit["mpoe_eps"], (tuple, list)) else mpoe_fit["mpoe_eps"])
    nll_list, pos_list = [], []
    for L_3, vy_c, reg_id, pos_c in m.stream_em_and_poe_chunks(val_batches, fit_res_em, eps_fls=eps_fls, chunk=chunk_size):
        nll_list.append(F.cross_entropy((W_t[reg_id].T.unsqueeze(-1) * L_3).sum(dim=0), vy_c, reduction="none"))
        pos_list.append(pos_c)

    all_nll, all_pos = torch.cat(nll_list), torch.cat(pos_list)
    metrics = torch.stack([
        all_nll[all_pos >= 4].mean(), all_nll[(all_pos >= 16) & (all_pos < 64)].mean(),
        all_nll[(all_pos >= 64) & (all_pos < 256)].mean(), all_nll[(all_pos >= 256) & (all_pos < 512)].mean(),
        all_nll[all_pos >= 512].mean() if (all_pos >= 512).any() else torch.tensor(float("nan"), device=all_nll.device),
    ]).tolist()
    res = {k: v for k, v in fit_res_em.items() if k != "_fast_fit_table"}
    res.update({
        "val_ce": metrics[0], "b_16_63": metrics[1], "b_64_255": metrics[2], "b_256_511": metrics[3], "b_512p": metrics[4],
        "gen": float(all_nll[all_pos == int(all_pos.max().item())].mean().item()),
        "mpoe_weights": mpoe_fit["mpoe_weights"], "mpoe_eps": eps_fls,
    })
    return res


def _agg_cluster_scores(coarse_scores: torch.Tensor, tau: float, agg_mode: str) -> torch.Tensor:
    probs = F.softmax(coarse_scores if tau == 1.0 else coarse_scores / tau, dim=-1)
    if agg_mode == "amax":
        return probs.amax(dim=1)
    if agg_mode == "sum":
        return probs.sum(dim=1)
    if agg_mode == "csum":
        return probs.clamp(max=0.25).sum(dim=1)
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

        self.W_tok = F.normalize(W_tok.float(), dim=-1)
        self.bias = torch.log(uni_p.clamp(min=1e-9)).float()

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
            self.was_cached = True
        else:
            self.was_cached = False
            W_tail = self.W_tok[tail_vocab]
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
            self.leaf_centroids = ((self.W_tok[self.leaf_tokens] * mask_f).sum(dim=1) / denom).float()
            self.leaf_bias_mean = ((self.bias[self.leaf_tokens] * mask_f.squeeze(-1)).sum(dim=1) / denom.squeeze(-1)).float()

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
        self.heavy_v = torch.ones_like(self.heavy_idx, dtype=torch.bool)
        self._in_ER = torch.zeros((self.V,), device=self.dev, dtype=torch.bool)
        self._in_A = torch.zeros((self.V,), device=self.dev, dtype=torch.bool)
        self._tok_to_bank = torch.full((self.V + 1,), -1, device=self.dev, dtype=torch.long)
        self._update_zipf_budget(self.S_bucket)

    def _update_zipf_budget(self, S_bucket: int):
        self.S_bucket = S_bucket
        K_rem = max(1, self.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // self.S_bucket)
        self.P = min(self.M - 1, max(1, min((2 * K_rem) // (3 * self.S_bucket), max_p)))
        self.K_routed = self.P * self.S_bucket
        self.K_tail = max(1, self.k_bank - self.K_heavy - self.K_routed)

    @torch.no_grad()
    def _route_core(self, h_chunks: torch.Tensor, K_tail: int | None = None, P_routed: int | None = None):
        if P_routed is None:
            P_routed = self.P
        if K_tail is None:
            K_tail = max(1, self.k_bank - self.K_heavy - P_routed * self.S_bucket)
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
        return bank_idx, bank_valid, log_mult, exact_cut, self._tok_to_bank


@torch.no_grad()
def fit_mpoe(
    m: NonBPLM,
    calib_batches,
    val_batches,
    fit_res_em: dict,
    Pc_calib: torch.Tensor | None = None,
    chunk_size: int = 256,
    n_passes: int = 2,
    k_bank: int = 8192,
    k_heavy: int = 1024,
) -> dict:
    """3-channel PoE (V9): 2-pass zero-(B_c, V) Zipf-bank Newton fit with target isolation."""
    fc = m._get_eval_cache()
    dev, K = m.dev, 3
    uni_p, p_cont = fc.uni_p, fc.p_cont
    eps_fls = float(em_simplex(Pc_calib[:, [EXPERT_IDX["uni"], EXPERT_IDX["flow_soft_0.12"]]])[0].item()) if Pc_calib is not None else (1.0 - 1.0 / float(max(2, m.cfg.k_hub)))

    ff = _get_fast_fit_table(fit_res_em, dev)
    n_reg = ff.W_table.shape[0]
    ag_cols_local = [c - 4 for c in ff.agree_cols]
    D_list = [0.0, 0.0, 0.0, m.kn_D["cls_tri"], m.kn_D["cls_quad"], 0.0, m.kn_D["skip_tr"], m.kn_D["cls_quad_mid"], m.kn_D["skip_tr_end"], 0.0]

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

    w0 = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64)
    W_fit = w0.unsqueeze(0).expand(n_reg, -1).clone()
    w_glob = w0.clone()

    for n_pass in range(n_passes):
        N_r = torch.zeros((n_reg,), device=dev, dtype=torch.int64)
        G_r = torch.zeros((n_reg, K), device=dev, dtype=torch.float64)
        H_r = torch.zeros((n_reg, K, K), device=dev, dtype=torch.float64)

        for vx, vy in calib_batches:
            B, T = vx.shape
            _, fl, e_seq = m.encode_coupled_flows(vx)
            tau_soft, doc_decay = _eval_flow_params(fl.shape[-1], T)
            A_base, A_ctx, mask_lt = m._tok_attention_mats(e_seq, fl)
            next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
            sim_fl = m._krein_pair_batch(fl).masked_fill(~mask_lt.unsqueeze(0), -1e4)
            A_soft = F.softmax(sim_fl / tau_soft, dim=-1); A_soft[:, 0, :] = 0.0
            W_doc = _get_causal_exp_mat(max(T, 512), doc_decay, strict=True, device=dev)[:T, :T]
            W_doc = W_doc / W_doc.sum(dim=-1).clamp(min=1e-6).unsqueeze(1); W_doc[0] = 0.0

            ret1 = m._dmh_scan_ret(vx, uni_p, bigram=False).reshape(-1, m.cfg.d_rand)
            retbi = m._dmh_scan_ret(vx, uni_p, bigram=True).reshape(-1, m.cfg.d_rand)
            fl_f, vy_f = fl.reshape(-1, fl.shape[-1]), vy.reshape(-1)
            N = vy_f.numel()

            h_route = (m.dmh_scale * dmh_norm) * ret1
            n_full = N // chunk_size
            r_parts = []
            if n_full > 0:
                r_parts.append(router._route_core(h_route[: n_full * chunk_size].view(n_full, chunk_size, -1), K_tail=router.K_tail))
            if n_full * chunk_size < N:
                r_parts.append(router._route_core(h_route[n_full * chunk_size :].unsqueeze(0), K_tail=router.K_tail))
            if len(r_parts) == 1:
                r_idx_all, r_val_all, t_idx_all, t_val_all, t_w_all = r_parts[0]
            else:
                r_idx_all, r_val_all, t_idx_all, t_val_all, t_w_all = [torch.cat([p[j] for p in r_parts], dim=0) for j in range(5)]

            pos_t = torch.arange(T, device=dev).unsqueeze(0).expand(B, T).reshape(-1)
            has1, has2, has3, all_true = pos_t >= 1, pos_t >= 2, pos_t >= 3, torch.ones_like(pos_t, dtype=torch.bool)
            w1 = vx.reshape(-1)
            w0_tok = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
            w_2 = torch.cat([vx[:, :min(2, T)], vx[:, :max(0, T - 2)]], dim=1).reshape(-1)
            w_3 = torch.cat([vx[:, :min(3, T)], vx[:, :max(0, T - 3)]], dim=1).reshape(-1)
            keys_all = m._build_ngram_keys(w_3, w_2, w0_tok, w1)
            masks_all = [all_true, has1, has2, has1, has2, has1, has2, has2, has2, has3]
            tots, ferts, f1_mkn, f2_mkn, f3_mkn, lo_l, cnt_l = _lookup_tables_csr(fc.tbls, keys_all, masks_all)
            cnt_b_cpu = torch.stack(cnt_l, dim=0).tolist()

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
                    csr_s, csr_e = s_eff, e
                    use_slice_csr = True
                else:
                    if not any((p % T) >= 4 for p in range(s, e)):
                        continue
                    mask = pos_t[s:e] >= 4
                    idx_pos = torch.arange(s, e, device=dev)[mask]
                    B_m = idx_pos.numel()
                    ar_M = torch.arange(B_m, device=dev)
                    b_ix, t_ix = idx_pos // T, idx_pos % T
                    loc_to_m = torch.full((e - s,), -1, device=dev, dtype=torch.long)
                    loc_to_m[mask] = ar_M
                    csr_s, csr_e = s, e
                    use_slice_csr = False

                vy_m = vy_f[idx_pos]
                vy_1 = vy_m.unsqueeze(1)
                nxt_c = next_tok[b_ix]

                tots_s, ferts_s = tots[:, idx_pos], ferts[:, idx_pos]
                f1_s, f2_s, f3_s = f1_mkn[:, idx_pos], f2_mkn[:, idx_pos], f3_mkn[:, idx_pos]

                csr_items = []
                b0, b1 = s // T, (e - 1) // T
                csr_tok_parts = [next_tok[b0 : b1 + 1].reshape(-1)]
                ar_csr = ar_M if use_slice_csr else ar_chunk[: csr_e - csr_s]
                for i, tbl in enumerate(fc.tbls):
                    tot_n = sum(cnt_b_cpu[i][csr_s:csr_e])
                    if tot_n == 0:
                        csr_items.append(None)
                        continue
                    cnt_i, lo_i = cnt_l[i][csr_s:csr_e], lo_l[i][csr_s:csr_e]
                    b_loc = torch.repeat_interleave(ar_csr, cnt_i, output_size=tot_n)
                    starts = torch.cumsum(cnt_i, dim=0) - cnt_i
                    idx_in_tbl = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(starts - lo_i, cnt_i, output_size=tot_n)
                    toks = tbl.full_k[idx_in_tbl] & 0xFFFF
                    c_hits = tbl.full_c[idx_in_tbl]
                    if use_slice_csr:
                        b_m = b_loc
                    else:
                        b_m = loc_to_m[b_loc]
                        keep_m = b_m >= 0
                        toks, c_hits, b_m = toks[keep_m], c_hits[keep_m], b_m[keep_m]
                    tot_sub = tots_s[i, b_m].clamp(min=1.0)
                    csr_items.append((b_m, toks, c_hits, tot_sub))
                    csr_tok_parts.append(toks[c_hits >= (5e-4 * tot_sub)])

                act_toks = torch.unique(torch.cat(csr_tok_parts, dim=0))
                bank_idx, bank_valid, log_mult, _, tok_to_bank = router.assemble_chunk_with_active(
                    r_idx_all[c_idx], r_val_all[c_idx], t_idx_all[c_idx], t_val_all[c_idx], t_w_all[c_idx], act_toks, pad_mult=128
                )
                K_b = bank_idx.numel()
                vy_slot = tok_to_bank[vy_m]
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
                lse_d1_vy = torch.where(vy_slot >= 0, lse_d_2[:B_m, 0], torch.logaddexp(lse_d_2[:B_m, 0], d1_log_vy))
                lse_dbi_vy = torch.where(vy_slot >= 0, lse_d_2[B_m:, 0], torch.logaddexp(lse_d_2[B_m:, 0], dbi_log_vy))
                p_d1_vy = torch.exp(d1_log_vy - lse_d1_vy)
                p_dbi_vy = torch.exp(dbi_log_vy - lse_dbi_vy)
                del ret_2, lse_d_2, E_val_vy, b_tok_vy, d1_log_vy, dbi_log_vy, lse_d1_vy, lse_dbi_vy

                p_d1_nxt = p_d1_b.gather(1, nxt_loc)
                ag_sel = torch.stack([
                    (A_c_sub * p_d1_nxt).sum(dim=-1),
                    (A_c_sub * p_dbi_b.gather(1, nxt_loc)).sum(dim=-1),
                    (A_b_sub * p_d1_nxt).sum(dim=-1),
                ], dim=1)
                del p_d1_nxt

                ag = ag_sel[:, ag_cols_local].max(dim=1).values if ff.has_agree else torch.zeros_like(tots_s[0])
                del ag_sel
                reg_m = ff.masks_from_cols(tots_s[0], tots_s[1], tots_s[2], ag).argmax(dim=1)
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

                uni_b, p_cont_b = uni_p[bank_idx], p_cont[bank_idx]
                uni_vy, p_cont_vy = uni_p[vy_m], p_cont[vy_m]

                A_soft_c, W_doc_c = A_soft[b_ix, t_ix], W_doc[t_ix]
                p_fls_b = torch.zeros((B_m, K_b), device=dev, dtype=torch.float32)
                p_fls_b.scatter_add_(1, nxt_loc, A_soft_c)
                p_fls_b.mul_(1.0 - eps_fls).add_(eps_fls * uni_b.unsqueeze(0))
                p_fls_vy = torch.where(vy_slot >= 0, p_fls_b[ar_M, vy_slot.clamp(min=0)], eps_fls * uni_vy)

                def _lam_kn(ti, D_k):
                    return torch.where(tots_s[ti] > 0.0, (D_k * ferts_s[ti]) / tots_s[ti].clamp(min=1.0), 1.0).clamp(max=1.0)

                def _lam_mkn(ti, ms):
                    D1, D2, D3 = fc.tbls[ti].mkn_D
                    return torch.where(tots_s[ti] > 0.0, (D1 * f1_s[ms] + D2 * f2_s[ms] + D3 * f3_s[ms]) / tots_s[ti].clamp(min=1.0), 1.0).clamp(max=1.0)

                lam_bi, lam_tr, lam_qd, lam_5 = _lam_mkn(0, 0), _lam_mkn(1, 1), _lam_mkn(2, 2), _lam_mkn(9, 3)
                lam_ct, lam_cq, lam_skt, lam_cqm, lam_ske = (
                    _lam_kn(3, m.kn_D["cls_tri"]), _lam_kn(4, m.kn_D["cls_quad"]),
                    _lam_kn(6, m.kn_D["skip_tr"]), _lam_kn(7, m.kn_D["cls_quad_mid"]), _lam_kn(8, m.kn_D["skip_tr_end"]),
                )
                t5_v = tots_s[9]

                W_f = ff.W_table[reg_m]
                w_5_kn = W_f[:, EXPERT_IDX["five_kn_c2"]] * (t5_v >= 2.0).float()
                w_qd_kn = W_f[:, EXPERT_IDX["quad_kn"]] + W_f[:, EXPERT_IDX["five_kn_c2"]] * torch.where(t5_v >= 2.0, lam_5, 1.0)
                w_tr_kn = W_f[:, EXPERT_IDX["tri_kn"]] + w_qd_kn * lam_qd
                w_cq_kn = W_f[:, EXPERT_IDX["cls_quad_kn"]]
                w_ct_kn = W_f[:, EXPERT_IDX["cls_tri_kn"]] + w_cq_kn * lam_cq
                w_cqm_kn, w_skt_kn, w_ske_kn = (
                    W_f[:, EXPERT_IDX["cls_quad_mid_kn"]],
                    W_f[:, EXPERT_IDX["skip_tr_kn"]],
                    W_f[:, EXPERT_IDX["skip_tr_end_kn"]],
                )
                w_bi_kn = (
                    W_f[:, EXPERT_IDX["bi_kn"]] + w_tr_kn * lam_tr + w_ct_kn * lam_ct
                    + w_cqm_kn * lam_cqm + w_skt_kn * lam_skt + w_ske_kn * lam_ske
                )
                w_pcont_eff = W_f[:, EXPERT_IDX["p_cont"]] + w_bi_kn * lam_bi

                p_em_b = (
                    W_f[:, EXPERT_IDX["uni"]].unsqueeze(1) * uni_b.unsqueeze(0)
                    + w_pcont_eff.unsqueeze(1) * p_cont_b.unsqueeze(0)
                    + W_f[:, EXPERT_IDX["flow"]].unsqueeze(1) * p_flow_b
                    + W_f[:, EXPERT_IDX["dmh32"]].unsqueeze(1) * p_d1_b
                    + W_f[:, EXPERT_IDX["dmh64_bi"]].unsqueeze(1) * p_dbi_b
                )
                p_em_b.scatter_add_(1, nxt_loc, (
                    W_f[:, EXPERT_IDX["flow_soft_0.12"]].unsqueeze(1) * A_soft_c
                    + W_f[:, EXPERT_IDX["doc_uni"]].unsqueeze(1) * W_doc_c
                    + W_f[:, EXPERT_IDX["tok_flow_0.035"]].unsqueeze(1) * A_b_sub
                    + W_f[:, EXPERT_IDX["tok_rec"]].unsqueeze(1) * A_c_sub
                ))
                p_em_dense_vy = (
                    W_f[:, EXPERT_IDX["uni"]] * uni_vy
                    + w_pcont_eff * p_cont_vy
                    + W_f[:, EXPERT_IDX["flow"]] * p_flow_vy
                    + W_f[:, EXPERT_IDX["dmh32"]] * p_d1_vy
                    + W_f[:, EXPERT_IDX["dmh64_bi"]] * p_dbi_vy
                )
                del p_flow_b, p_d_2, p_d1_b, p_dbi_b

                z_w = torch.zeros_like(w_bi_kn)
                w_mle_tbl = [z_w, z_w, z_w, W_f[:, EXPERT_IDX["cls_tri"]], W_f[:, EXPERT_IDX["cls_quad"]], W_f[:, EXPERT_IDX["cls_bi2"]], W_f[:, EXPERT_IDX["skip_tr"]], z_w, z_w, z_w]
                w_kn_tbl = [w_bi_kn, w_tr_kn, w_qd_kn, w_ct_kn, w_cq_kn, z_w, w_skt_kn, w_cqm_kn, w_ske_kn, w_5_kn]

                main_mkn_b = torch.zeros((4, B_m, K_b), device=dev, dtype=torch.float32)
                main_mkn_vy = torch.zeros((4, B_m), device=dev, dtype=torch.float32)
                p_em_b_flat = p_em_b.view(B_m * K_b)
                vy_slot_neg = vy_slot < 0
                for i, item in enumerate(csr_items):
                    if item is None:
                        continue
                    b_m, toks, c_hits, tot_sub = item
                    t_loc = tok_to_bank[toks]
                    keep_b = t_loc >= 0
                    is_vy = (toks == vy_m[b_m]) & vy_slot_neg[b_m]
                    b_k, loc_k = b_m[keep_b], t_loc[keep_b]
                    b_v = b_m[is_vy]
                    flat_k = b_k * K_b + loc_k
                    if i in _MKN_SLOTS:
                        D1, D2, D3 = fc.tbls[i].mkn_D
                        kn_all = (c_hits - torch.where(c_hits == 1.0, D1, torch.where(c_hits == 2.0, D2, D3))).clamp(min=0.0) / tot_sub
                        kn_k, kn_v = kn_all[keep_b], kn_all[is_vy]
                        main_mkn_b[_MKN_SLOTS[i]].view(-1).index_add_(0, flat_k, kn_k)
                        p_em_b_flat.index_add_(0, flat_k, w_kn_tbl[i][b_k] * kn_k)
                        main_mkn_vy[_MKN_SLOTS[i]].index_add_(0, b_v, kn_v)
                        p_em_dense_vy.index_add_(0, b_v, w_kn_tbl[i][b_v] * kn_v)
                    else:
                        kn_all = (c_hits - D_list[i]).clamp(min=0.0) / tot_sub
                        mle_all = c_hits / tot_sub
                        kn_k, mle_k = kn_all[keep_b], mle_all[keep_b]
                        kn_v, mle_v = kn_all[is_vy], mle_all[is_vy]
                        p_em_b_flat.index_add_(0, flat_k, w_mle_tbl[i][b_k] * mle_k + w_kn_tbl[i][b_k] * kn_k)
                        p_em_dense_vy.index_add_(0, b_v, w_mle_tbl[i][b_v] * mle_v + w_kn_tbl[i][b_v] * kn_v)

                main_mkn_b[0].add_(lam_bi.unsqueeze(1) * p_cont_b.unsqueeze(0))
                main_mkn_b[1].addcmul_(lam_tr.unsqueeze(1), main_mkn_b[0])
                main_mkn_b[2].addcmul_(lam_qd.unsqueeze(1), main_mkn_b[1])
                main_mkn_b[3].addcmul_(lam_5.unsqueeze(1), main_mkn_b[2])
                p_5c2_b = torch.where((t5_v >= 2.0).unsqueeze(1), main_mkn_b[3], main_mkn_b[2])
                del main_mkn_b, p_cont_b

                p_bi_vy = main_mkn_vy[0] + lam_bi * p_cont_vy
                p_tr_vy = main_mkn_vy[1] + lam_tr * p_bi_vy
                p_qd_vy = main_mkn_vy[2] + lam_qd * p_tr_vy
                p_5_vy = main_mkn_vy[3] + lam_5 * p_qd_vy
                p_5c2_vy = torch.where(
                    vy_slot >= 0,
                    p_5c2_b[ar_M, vy_slot.clamp(min=0)],
                    torch.where(t5_v >= 2.0, p_5_vy, p_qd_vy),
                )
                del main_mkn_vy

                p_em_vy = torch.where(vy_slot >= 0, p_em_b[ar_M, vy_slot.clamp(min=0)], p_em_dense_vy)
                L_s = torch.empty((B_m, K, K_b), device=dev, dtype=torch.float16)
                L_s[:, 0] = p_em_b.clamp_(min=1e-9).log_().half()
                L_s[:, 1] = p_5c2_b.clamp_(min=1e-9).log_().half()
                L_s[:, 2] = p_fls_b.clamp_(min=1e-9).log_().half()
                del p_5c2_b, p_fls_b, p_em_b, p_em_dense_vy, uni_b

                L_vy = torch.stack([
                    torch.log(p_em_vy.clamp(min=1e-9)),
                    torch.log(p_5c2_vy.clamp(min=1e-9)),
                    torch.log(p_fls_vy.clamp(min=1e-9)),
                ], dim=1)

                if n_pass == 0:
                    logits_s = L_s[:, 0].float() + log_mult.unsqueeze(0)
                else:
                    w_tok = W_fit[reg_m].half()
                    logits_s = torch.bmm(w_tok.unsqueeze(1), L_s).squeeze(1).float() + log_mult.unsqueeze(0)

                p_s = F.softmax(logits_s, dim=-1, dtype=torch.float32).half()
                Lp = L_s * p_s.unsqueeze(1)
                mu = Lp.sum(dim=-1)
                H_tok = torch.bmm(Lp, L_s.transpose(1, 2)) - mu.unsqueeze(2) * mu.unsqueeze(1)
                G_r.index_add_(0, reg_m, (mu.float() - L_vy).double())
                H_r.index_add_(0, reg_m, H_tok.double())
                del L_s, L_vy, logits_s, p_s, Lp, mu, H_tok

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
    print(f"  [MPOE-FIT] eps_fls={eps_fls:.3f} | mean w: em={w_avg[0]:.4f} 5c2={w_avg[1]:.4f} fls={w_avg[2]:.4f}")
    return eval_mpoe(m, val_batches, fit_res_em, {"mpoe_weights": W_fit.float().cpu().tolist(), "mpoe_eps": eps_fls}, chunk_size=chunk_size)


@torch.no_grad()
def predict_from_fit(P_all: torch.Tensor, M_all: torch.Tensor, fit_res: dict) -> torch.Tensor:
    ff = _get_fast_fit_table(fit_res, P_all.device)
    w_cols, reg_id = ff.regime_weights_cols_and_ids(M_all)
    p_mix = (P_all[:, ff.cols, :] * w_cols.unsqueeze(-1)).sum(dim=1)
    if ff.mpoe_weights is not None:
        p_fls_sm = (1.0 - ff.mpoe_eps) * P_all[:, EXPERT_IDX["flow_soft_0.12"], :] + ff.mpoe_eps * P_all[:, EXPERT_IDX["uni"], :]
        L_3 = torch.stack([
            torch.log(p_mix.clamp(min=1e-9)),
            torch.log(P_all[:, EXPERT_IDX["five_kn_c2"], :].clamp(min=1e-9)),
            torch.log(p_fls_sm.clamp(min=1e-9)),
        ], dim=0)
        p_mix = F.softmax((ff.mpoe_weights[reg_id].T.unsqueeze(-1) * L_3).sum(dim=0), dim=-1)
    ag = M_all[:, ff.agree_cols].max(dim=1).values if ff.has_agree else torch.zeros_like(M_all[:, META_IDX["c_qd"]])
    hit = (ag > 0.50) & (M_all[:, META_IDX["c_qd"]] < ff.q_cut)
    if hit.any():
        p_mix = _apply_mem_overlay(
            p_mix, hit, ag,
            M_all[hit, META_IDX["agree_1_ctx"]],
            M_all[hit, META_IDX["agree_bi_ctx"]],
            M_all[hit, META_IDX["agree_1_base"]],
            P_all[hit, EXPERT_IDX["tok_flow_0.035"], :],
            P_all[hit, EXPERT_IDX["tok_rec"], :],
            P_all[hit, EXPERT_IDX["dmh32"], :],
            P_all[hit, EXPERT_IDX["dmh64_bi"], :],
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
    out = {}
    for nm, fr in fits.items():
        pm = predict_from_fit(P_all, M_all, fr)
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
    import time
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
            t_cur = max(0.0, temp * (1.0 - ag_init)) if (mem_greedy and is_mem) else temp
            if t_cur <= 1e-4:
                tok = int(pm.argmax().item())
                tok_t = torch.tensor([tok], device=dev, dtype=torch.long)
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
            t_ebm = max(0.0, ebm_temp * (1.0 - ag_init)) if (mem_greedy and is_mem) else ebm_temp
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

