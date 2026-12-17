# models/non_bp/gen_ablation.py
import argparse
from dataclasses import dataclass, replace
import math
import time
import zlib
import tiktoken
import torch
import torch.nn.functional as F

import parts.utils as utils
from models.non_bp.core import (
    EXPERT_IDX,
    EXPERT_NAMES,
    META_IDX,
    FastFitTable,
    NonBPConfig,
    _get_fast_fit_table,
    fit_mpoe,
    fit_regime_em,
    load_or_build_sppmi,
    load_or_train_nonbp_model,
)


@dataclass(frozen=True)
class GenSpec:
    mode: str = "clean"              # "greedy" | "clean" | "ebm" | "beam"
    # Sampling / truncation (clean)
    temp: float = 2.0 / 3.0
    top_p: float = 0.92
    min_p: float = 0.0
    top_k: int = 0
    typical_p: float = 0.0
    mem_greedy: bool = False         # if True and is_mem, scale temp by (1 - ag_init)
    # Repetition / prompt-tail / n-gram blocking
    tail_pen: float = 0.55           # multiplier on prompt[-64:]
    tail_mode: str = "not_mem"       # "off" | "not_mem" | "always" | "adaptive"
    rep_pen: float = 0.50
    rep_win: int = 24
    rep_mode: str = "once"           # "once" | "freq"
    rep_incl_prompt: bool = False
    ngram_gen: int = 3               # 0 = off, else block n-grams in generated tokens
    ngram_all: int = 0               # 0 = off, else block n-grams across prompt + gen
    ngram_all_not_mem: int = 0       # block prompt+gen n-grams only when not is_mem
    # Search / EBM / Beam
    k_root: int = 5
    beam_w: int = 2
    depth: int = 3
    branch_k: int = 2
    disc: float = 0.50
    disc_norm: bool = False          # divide elm by sum of discounts if True
    beam_tau: float | None = None
    ebm_temp: float | None = None    # None -> core adaptive (1/3 * (1-ag) if is_mem)
    beta_ood: float = 1.0 / 3.0
    alpha_mdl: float | None = None
    gamma_mdl: float = 1.00
    mdl_mode: str = "orig_if_mem"    # "off" | "orig_if_mem" | "orig_always" | "zcond_if_mem" | "zcond_always"
    ebm_k: int = 6
    # Fit variant tag
    fit_tag: str = "mpoe"


def make_fit_variant(
    fit_res: dict,
    *,
    overlay: bool = True,
    zero_mpoe_cols: tuple[int, ...] = (),
    zero_em_experts: tuple[str, ...] = (),
) -> dict:
    fr = {k: v for k, v in fit_res.items() if k != "_fast_fit_table"}
    dev = fit_res["w"][next(iter(fit_res["w"]))].device
    if zero_mpoe_cols and fr.get("mpoe_weights") is not None:
        mw = [list(row) for row in fr["mpoe_weights"]]
        for row in mw:
            for c in zero_mpoe_cols:
                row[c] = 0.0
            s = sum(row)
            if s > 0:
                for i in range(len(row)):
                    row[i] /= s
        fr["mpoe_weights"] = mw

    ff = FastFitTable(fr, dev)
    if zero_em_experts:
        for nm in zero_em_experts:
            ff.W_table[:, EXPERT_IDX[nm]] = 0.0
        row_sums = ff.W_table.sum(dim=1, keepdim=True).clamp(min=1e-12)
        ff.W_table = ff.W_table / row_sums
        cols_t = torch.tensor(ff.cols, device=dev, dtype=torch.long)
        ff.W_table_cols = ff.W_table[:, cols_t].contiguous()
    if not overlay:
        ff.has_base = ff.has_rec = ff.has_d32 = ff.has_d64 = False
    fr["_fast_fit_table"] = ff
    return fr


def _apply_ngram_block(pm: torch.Tensor, ctx_t: torch.Tensor, n: int) -> torch.Tensor:
    if n < 2 or ctx_t.shape[1] < n:
        return pm
    V = pm.shape[-1]
    k = n - 1
    suffix = ctx_t[:, -k:]
    windows = ctx_t[:, :-1].unfold(1, k, 1)
    match = (windows == suffix.unsqueeze(1)).all(dim=-1)
    if not match.any():
        return pm
    blk_toks = ctx_t[:, k:]
    buf = F.pad(pm, (0, 1))
    idx = torch.where(match, blk_toks, V)
    buf.scatter_(1, idx, 0.0)
    out = buf[:, :V]
    bad = out.sum(dim=-1) <= 1e-12
    if bad.any():
        out[bad] = pm[bad]
    return out


def _apply_penalties(
    pm: torch.Tensor,
    gen_hist_t: torch.Tensor,
    prompt_t: torch.Tensor,
    spec: GenSpec,
    is_mem: bool,
) -> torch.Tensor:
    pm = pm.clone()
    rep_src = torch.cat([prompt_t.expand(pm.shape[0], -1), gen_hist_t], dim=1) if spec.rep_incl_prompt else gen_hist_t
    L = rep_src.shape[1]
    if L > 0 and spec.rep_pen != 1.0:
        tail = rep_src[:, max(0, L - spec.rep_win):]
        if spec.rep_mode == "once":
            pm.scatter_(1, tail, pm.gather(1, tail) * spec.rep_pen)
        else:  # "freq"
            for col in range(tail.shape[1]):
                toks = tail[:, col:col + 1]
                pm.scatter_(1, toks, pm.gather(1, toks) * spec.rep_pen)

    if spec.ngram_gen >= 2:
        pm = _apply_ngram_block(pm, gen_hist_t, spec.ngram_gen)

    all_n = spec.ngram_all if spec.ngram_all >= 2 else (spec.ngram_all_not_mem if (not is_mem and spec.ngram_all_not_mem >= 2) else 0)
    if all_n >= 2:
        all_t = torch.cat([prompt_t.expand(pm.shape[0], -1), gen_hist_t], dim=1)
        pm = _apply_ngram_block(pm, all_t, all_n)

    return pm / pm.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def _sample_from_probs(pm_1d: torch.Tensor, spec: GenSpec, ag_init: float, is_mem: bool) -> int:
    if spec.mode == "greedy":
        return int(pm_1d.argmax().item())

    temp = spec.temp
    if spec.mem_greedy and is_mem:
        temp = max(0.0, temp * (1.0 - ag_init))
    if temp <= 1e-4:
        return int(pm_1d.argmax().item())

    probs = pm_1d.clamp(min=1e-12).pow(1.0 / temp)
    probs = probs / probs.sum().clamp(min=1e-12)

    if spec.min_p > 0.0:
        p_max = probs.max()
        probs = torch.where(probs >= spec.min_p * p_max, probs, 0.0)
        probs = probs / probs.sum().clamp(min=1e-12)

    if spec.top_k > 0:
        tp, ti = torch.topk(probs, k=min(spec.top_k, probs.numel()))
        tp = tp / tp.sum().clamp(min=1e-12)
        return int(ti[torch.multinomial(tp, 1)].item())

    if spec.typical_p > 0.0:
        log_p = torch.log(probs.clamp(min=1e-12))
        H = -(probs * log_p).sum()
        _, order = torch.sort(torch.abs(-log_p - H), descending=False)
        sp = probs[order]
        cs = torch.cumsum(sp, dim=0)
        keep = (cs - sp) <= spec.typical_p
        keep[0] = True
        sp = sp * keep.float()
        sp = sp / sp.sum().clamp(min=1e-12)
        return int(order[torch.multinomial(sp, 1)].item())

    if spec.top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cs = torch.cumsum(sp, dim=0)
        keep = (cs - sp) <= spec.top_p
        keep[0] = True
        sp = sp * keep.float()
        sp = sp / sp.sum().clamp(min=1e-12)
        return int(si[torch.multinomial(sp, 1)].item())

    return int(torch.multinomial(probs, 1).item())


@torch.no_grad()
def ablate_generate(
    m,
    fit_res: dict,
    prompt_ids: list[int],
    decode_fn,
    n_tokens: int,
    spec: GenSpec,
) -> tuple[str, list[int], dict[str, float]]:
    dev = m.dev
    fc = m._get_eval_cache()
    ff = _get_fast_fit_table(fit_res, dev)
    a_mdl = (math.log(2.0) / float(max(1, spec.depth))) if spec.alpha_mdl is None else spec.alpha_mdl

    t0 = time.perf_counter()
    prompt_t = torch.tensor(prompt_ids, device=dev, dtype=torch.long).unsqueeze(0)
    st, fl_p = m._fast_prefill_state(fc, ff, prompt_t)
    ag_cols = ff.agree_cols

    chi2_sd = math.sqrt(2.0 * float(fl_p.shape[-1]))
    _, _, d2_p = m._kvars_topk_with(m._kvars_cache, fl_p[0, min(m.causal_off, fl_p.shape[1] - 1):], k_top=1)
    d2_mu = d2_p.mean().item()
    d2_sd = max(chi2_sd, d2_p.std().item())

    need_bytes = (spec.mode == "ebm") or (spec.mode == "beam" and spec.mdl_mode != "off")
    prompt_bytes = decode_fn(prompt_ids).encode("utf-8", errors="ignore") if need_bytes else b""
    base_z = len(zlib.compress(prompt_bytes, 6)) if spec.mode == "ebm" and spec.mdl_mode != "off" else 0
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    p_tail_t = torch.tensor(list(set(prompt_ids[-64:])), device=dev, dtype=torch.long) if prompt_ids else None
    gen_ids: list[int] = []
    gen_hist_t = torch.empty((1, 0), device=dev, dtype=torch.long)

    t_dec0 = time.perf_counter()
    for _ in range(n_tokens):
        ag_init = float(st.meta_c[0, ag_cols].max().item())
        is_mem = ag_init >= 0.50

        pm = st.p_mix.clone()
        if p_tail_t is not None and spec.tail_mode != "off" and spec.tail_pen != 1.0:
            if spec.tail_mode == "always":
                pm[0, p_tail_t] *= spec.tail_pen
            elif spec.tail_mode == "not_mem":
                if not is_mem:
                    pm[0, p_tail_t] *= spec.tail_pen
            elif spec.tail_mode == "adaptive":
                pen = 1.0 - (1.0 - spec.tail_pen) * max(0.0, 1.0 - ag_init)
                pm[0, p_tail_t] *= pen

        pm = _apply_penalties(pm, gen_hist_t, prompt_t, spec, is_mem)[0]

        if spec.mode in ("greedy", "clean"):
            tok = _sample_from_probs(pm, spec, ag_init, is_mem)
            tok_t = torch.tensor([tok], device=dev, dtype=torch.long)

        elif spec.mode == "ebm":
            temp_e = (1.0 / 3.0) if spec.ebm_temp is None else spec.ebm_temp
            K_e = spec.ebm_k
            top_p, top_i = torch.topk(pm, k=K_e)
            top_list = top_i.tolist()
            st_c = m._fast_step_state(fc, ff, st.init_lookahead(K_e, 1, m.cfg.d_rand), top_i)
            hist_c = torch.cat([gen_hist_t.expand(K_e, -1), top_i.unsqueeze(1)], dim=1)
            pm2 = _apply_penalties(st_c.p_mix, hist_c, prompt_t, spec, is_mem)
            max_p2, next2 = pm2.max(dim=-1)
            next2_list = next2.tolist()
            e_lm = -torch.log(top_p.clamp(min=1e-9)) - spec.disc * torch.log(max_p2.clamp(min=1e-9))
            e_ood = spec.beta_ood * ((st_c.min_d2 - d2_mu) / d2_sd).clamp(min=0.0)
            if spec.mdl_mode != "off":
                z_pen = []
                for k in range(K_e):
                    c_bytes = decode_fn(gen_ids + [top_list[k], next2_list[k]]).encode("utf-8", errors="ignore")
                    z_pen.append(a_mdl * (len(zlib.compress(prompt_bytes + c_bytes, 6)) - base_z) / max(1, len(c_bytes)))
                mdl_e = torch.tensor(z_pen, device=dev, dtype=torch.float32)
            else:
                mdl_e = 0.0
            energies = e_lm + e_ood + mdl_e
            idx_pick = energies.argmin() if temp_e <= 1e-4 else torch.multinomial(F.softmax(-energies / temp_e, dim=0), 1)[0]
            tok = top_list[int(idx_pick.item())]
            tok_t = top_i[idx_pick].unsqueeze(0)

        else:  # "beam"
            k_root, beam_w, depth, br = spec.k_root, spec.beam_w, spec.depth, spec.branch_k
            top_p, top_i = torch.topk(pm, k=k_root)
            top_list = top_i.tolist()
            st_b = m._fast_step_state(fc, ff, st.init_lookahead(k_root, depth, m.cfg.d_rand), top_i)
            beam_elm = -torch.log(top_p.clamp(min=1e-9))
            beam_eood = torch.zeros((k_root,), device=dev)
            beam_toks_t = top_i.unsqueeze(1)
            disc_sum = 1.0

            for d in range(depth):
                pm_b = st_b.p_mix
                step_eood = spec.beta_ood * ((st_b.min_d2 - d2_mu) / d2_sd).clamp(min=0.0)
                hist_b = torch.cat([gen_hist_t.expand(pm_b.shape[0], -1), beam_toks_t], dim=1)
                pm_b = _apply_penalties(pm_b, hist_b, prompt_t, spec, is_mem)
                tp, ti = torch.topk(pm_b, k=br, dim=-1)

                disc = spec.disc ** (d + 1)
                disc_sum += disc
                cand_elm = beam_elm.unsqueeze(1) - disc * torch.log(tp.clamp(min=1e-9))
                cand_eood = (beam_eood + step_eood).unsqueeze(1).expand(-1, br)
                cand_toks_t = torch.cat([beam_toks_t.unsqueeze(1).expand(-1, br, -1), ti.unsqueeze(-1)], dim=-1).reshape(-1, d + 2)

                flat_score = (cand_elm + cand_eood).reshape(-1)
                n_per_r = flat_score.numel() // k_root
                _, keep_local = torch.topk(-flat_score.view(k_root, n_per_r), k=min(beam_w, n_per_r), dim=1)
                chosen = (torch.arange(k_root, device=dev).unsqueeze(1) * n_per_r + keep_local).reshape(-1)

                beam_elm = cand_elm.reshape(-1)[chosen]
                beam_eood = cand_eood.reshape(-1)[chosen]
                beam_toks_t = cand_toks_t[chosen]

                if d < depth - 1:
                    st_b = m._fast_step_state(fc, ff, st_b.select_lookahead(chosen // br), ti.reshape(-1)[chosen])

            if spec.disc_norm:
                beam_elm = beam_elm / disc_sum

            use_mdl = (
                spec.mdl_mode == "orig_always"
                or spec.mdl_mode == "zcond_always"
                or (is_mem and spec.mdl_mode in ("orig_if_mem", "zcond_if_mem"))
            )
            if use_mdl:
                prefix_bytes = prompt_bytes + decode_fn(gen_ids).encode("utf-8", errors="ignore")
                cur_z = len(zlib.compress(prefix_bytes, 6))
                mdl_pen = []
                is_zcond = spec.mdl_mode.startswith("zcond")
                for toks_b in beam_toks_t.tolist():
                    span_b = decode_fn(toks_b).encode("utf-8", errors="ignore")
                    z_cond = len(zlib.compress(prefix_bytes + span_b, 6)) - cur_z
                    if is_zcond:
                        mdl_pen.append(a_mdl * z_cond / max(1, len(span_b)))
                    else:
                        z_marg = len(zlib.compress(span_b, 6))
                        mdl_pen.append(a_mdl * (z_cond - spec.gamma_mdl * z_marg) / max(1, len(span_b)))
                mdl_t = torch.tensor(mdl_pen, device=dev, dtype=torch.float32)
            else:
                mdl_t = 0.0

            leaf_E = beam_elm + (beam_eood / float(max(1, depth))) + mdl_t
            if spec.beam_tau is None or spec.beam_tau <= 0.0:
                root_fe = leaf_E.view(k_root, -1).min(dim=1).values
            else:
                root_fe = -spec.beam_tau * torch.logsumexp(-leaf_E.view(k_root, -1) / spec.beam_tau, dim=1)

            t_base = 1.0 / 3.0
            temp_b = (max(0.0, t_base * (1.0 - ag_init)) if is_mem else t_base) if spec.ebm_temp is None else spec.ebm_temp
            if temp_b <= 1e-4:
                idx_pick = root_fe.argmin()
            else:
                idx_pick = torch.multinomial(F.softmax(-root_fe / temp_b, dim=0), 1)[0]
            tok = top_list[int(idx_pick.item())]
            tok_t = top_i[idx_pick].unsqueeze(0)

        gen_ids.append(tok)
        gen_hist_t = torch.cat([gen_hist_t, tok_t.view(1, 1)], dim=1)
        st = m._fast_step_state(fc, ff, st, tok_t)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_decode = time.perf_counter() - t_dec0
    return decode_fn(gen_ids), gen_ids, {"prefill": t_prefill, "decode": t_decode, "total": t_prefill + t_decode}


@torch.no_grad()
def forensic_trace(m, fr_mpoe, fr_no_ov, prompts: list[tuple[str, list[int]]], decode_fn):
    dev = m.dev
    fc = m._get_eval_cache()
    ff_ov = _get_fast_fit_table(fr_mpoe, dev)
    ff_no = _get_fast_fit_table(fr_no_ov, dev)

    print("\n[0] FORENSIC 1-STEP DIAGNOSTIC ON CANONICAL PROMPTS")
    for label, pids in prompts:
        seq = torch.tensor(pids, device=dev, dtype=torch.long).unsqueeze(0)
        st_ov, fl_p = m._fast_prefill_state(fc, ff_ov, seq)
        st_no, _ = m._fast_prefill_state(fc, ff_no, seq)
        mc = st_ov.meta_c[0]
        ag1_c = float(mc[META_IDX["agree_1_ctx"]].item())
        agbi_c = float(mc[META_IDX["agree_bi_ctx"]].item())
        ag1_b = float(mc[META_IDX["agree_1_base"]].item())
        ag_max = max(ag1_c, agbi_c, ag1_b)
        c_bi, c_tr, c_qd = int(mc[META_IDX["c_bi"]].item()), int(mc[META_IDX["c_tr"]].item()), int(mc[META_IDX["c_qd"]].item())
        _, _, reg_id = ff_ov.regime_weights_and_ids(st_ov.meta_c)
        reg_nm = FastFitTable.REGIME_ORDER_AG[int(reg_id.item())]
        ov_fired = (ag_max > 0.50) and (c_qd < ff_ov.q_cut)

        def _top5(p1d):
            tp, ti = torch.topk(p1d, k=5)
            return ", ".join(f"{decode_fn([int(i)])!r}:{float(p):.3f}" for p, i in zip(tp.tolist(), ti.tolist()))

        pm_tail = st_ov.p_mix[0].clone()
        p_tail_t = torch.tensor(list(set(pids[-64:])), device=dev, dtype=torch.long)
        pm_tail[p_tail_t] *= 0.55
        pm_tail = pm_tail / pm_tail.sum().clamp(min=1e-12)

        print(f"  -- {label} (T={len(pids)}) --")
        print(f"     reg={reg_nm} c=[{c_bi},{c_tr},{c_qd}] ag=[1c:{ag1_c:.3f}, bic:{agbi_c:.3f}, 1b:{ag1_b:.3f}] is_mem={ag_max>=0.50} ov_fired={ov_fired}")
        print(f"     MPoE (no ov): {_top5(st_no.p_mix[0])}")
        print(f"     MPoE (+ov)  : {_top5(st_ov.p_mix[0])}")
        print(f"     +tail(0.55) : {_top5(pm_tail)}")

        # Root breakdown for beam (k=5, w=2, d=3) comparing mdl=orig vs mdl=off
        _, _, d2_p = m._kvars_topk_with(m._kvars_cache, fl_p[0, min(m.causal_off, fl_p.shape[1] - 1):], k_top=1)
        d2_mu = d2_p.mean().item()
        d2_sd = max(math.sqrt(2.0 * fl_p.shape[-1]), d2_p.std().item())
        pm_cur = st_ov.p_mix[0] if (ag_max >= 0.50) else pm_tail
        top_p, top_i = torch.topk(pm_cur, k=5)
        st_b = m._fast_step_state(fc, ff_ov, st_ov.init_lookahead(5, 3, m.cfg.d_rand), top_i)
        beam_elm = -torch.log(top_p.clamp(min=1e-9))
        beam_eood = torch.zeros((5,), device=dev)
        beam_toks_t = top_i.unsqueeze(1)
        for d in range(3):
            step_eood = (1.0 / 3.0) * ((st_b.min_d2 - d2_mu) / d2_sd).clamp(min=0.0)
            tp, ti = torch.topk(st_b.p_mix, k=2, dim=-1)
            disc = 0.5 ** (d + 1)
            cand_elm = beam_elm.unsqueeze(1) - disc * torch.log(tp.clamp(min=1e-9))
            cand_eood = (beam_eood + step_eood).unsqueeze(1).expand(-1, 2)
            cand_toks_t = torch.cat([beam_toks_t.unsqueeze(1).expand(-1, 2, -1), ti.unsqueeze(-1)], dim=-1).reshape(-1, d + 2)
            flat = (cand_elm + cand_eood).reshape(-1)
            n_per_r = flat.numel() // 5
            _, kl = torch.topk(-flat.view(5, n_per_r), k=2, dim=1)
            ch = (torch.arange(5, device=dev).unsqueeze(1) * n_per_r + kl).reshape(-1)
            beam_elm, beam_eood, beam_toks_t = cand_elm.reshape(-1)[ch], cand_eood.reshape(-1)[ch], cand_toks_t[ch]
            if d < 2:
                st_b = m._fast_step_state(fc, ff_ov, st_b.select_lookahead(ch // 2), ti.reshape(-1)[ch])

        p_bytes = decode_fn(pids).encode("utf-8", errors="ignore")
        cur_z = len(zlib.compress(p_bytes, 6))
        a_mdl = math.log(2.0) / 3.0
        mdl_l = []
        for tb in beam_toks_t.tolist():
            sb = decode_fn(tb).encode("utf-8", errors="ignore")
            zc = len(zlib.compress(p_bytes + sb, 6)) - cur_z
            zm = len(zlib.compress(sb, 6))
            mdl_l.append(a_mdl * (zc - zm) / max(1, len(sb)))
        mdl_t = torch.tensor(mdl_l, device=dev)
        fe_no_mdl = (beam_elm + beam_eood / 3.0).view(5, -1).min(dim=1).values
        fe_mdl = (beam_elm + beam_eood / 3.0 + mdl_t).view(5, -1).min(dim=1).values
        print("     Beam roots  : " + " | ".join(
            f"{decode_fn([int(top_i[r])])!r}(p={float(top_p[r]):.2f},fe0={float(fe_no_mdl[r]):.2f},feM={float(fe_mdl[r]):.2f},dM={float(fe_mdl[r]-fe_no_mdl[r]):+.2f})"
            for r in range(5)
        ))


@torch.no_grad()
def score_owt_sequences(m, fr_eval: dict, seqs: torch.Tensor, prompt_len: int) -> float:
    W_t = torch.tensor(fr_eval["mpoe_weights"], device=m.dev, dtype=torch.float32)
    eps_fls, eps_trs = fr_eval["mpoe_eps"]
    vx, vy = seqs[:, :-1], seqs[:, 1:]
    nll_l = []
    for L_5, vy_c, reg_id, pos_c in m.stream_em_and_poe_chunks(
        [(vx, vy)], fr_eval, eps_fls=eps_fls, eps_trs=eps_trs, chunk=256
    ):
        mask = pos_c >= (prompt_len - 1)
        if not mask.any():
            continue
        logits = (W_t[reg_id[mask]].T.unsqueeze(-1) * L_5[:, mask, :]).sum(dim=0)
        nll_l.append(F.cross_entropy(logits, vy_c[mask], reduction="none"))
    return float(torch.cat(nll_l).mean().item())


def _ngram_rep_and_echo(prompt_ids: list[int], gen_ids: list[int]) -> tuple[float, float]:
    if len(gen_ids) >= 3:
        g3 = [tuple(gen_ids[i:i + 3]) for i in range(len(gen_ids) - 2)]
        rep3 = 100.0 * (1.0 - len(set(g3)) / len(g3))
    else:
        rep3 = 0.0
    if len(gen_ids) >= 4 and len(prompt_ids) >= 4:
        p4 = {tuple(prompt_ids[i:i + 4]) for i in range(len(prompt_ids) - 3)}
        g4 = [tuple(gen_ids[i:i + 4]) for i in range(len(gen_ids) - 3)]
        echo4 = 100.0 * sum(1 for x in g4 if x in p4) / len(g4)
    else:
        echo4 = 0.0
    return rep3, echo4


def build_gen_niah_prompts(enc, rows512, n_each: int = 4):
    filler_txt = (
        " The regional committee reviewed quarterly logistics across several warehouses before "
        "publishing its annual operational report on Tuesday morning."
    )
    needles = [
        ("ledger", "47B", "crown", "92K"),
        ("dossier", "83M", "cipher", "51R"),
        ("blueprint", "19X", "keycard", "38T"),
        ("manifest", "64P", "passport", "75D"),
        ("archive", "26H", "diamond", "44J"),
        ("notebook", "58C", "bracelet", "97W"),
    ][:n_each]

    rec_cases, ow_cases = [], []
    for i, (o1, c1, o2, c2) in enumerate(needles):
        bg1 = enc.decode(rows512[i % rows512.shape[0], :80].tolist()) + filler_txt
        p_rec = enc.encode(
            f"Detective Mara Vance locked the {o1} inside Vault {c1}."
            + bg1
            + " Later that night the inspector opened the vault where Detective Mara Vance had locked the"
        )
        rec_cases.append((p_rec, o1, c1))

        bg2a = enc.decode(rows512[(i + 2) % rows512.shape[0], :45].tolist())
        bg2b = enc.decode(rows512[(i + 4) % rows512.shape[0], :45].tolist())
        p_ow = enc.encode(
            f"Detective Mara Vance locked the {o1} inside Vault {c1}."
            + bg2a
            + f" Wait, updated order: Detective Mara Vance locked the {o2} inside Vault {c2}."
            + bg2b
            + " Finally, the inspector checked what Detective Mara Vance had locked inside the"
        )
        ow_cases.append((p_ow, o2, c2, o1, c1))
    return rec_cases, ow_cases


def evaluate_spec(m, fits_map: dict[str, dict], spec: GenSpec, owt_prompts: list[list[int]], rec_cases, ow_cases, decode_fn, seed: int, owt_ntok: int = 48, niah_ntok: int = 20):
    utils.seed_all(seed)
    fr = fits_map[spec.fit_tag]
    fr_eval = fits_map["mpoe"]

    seqs = []
    rep3_l, echo4_l, all_bg, all_bytes = [], [], [], bytearray()
    dt_dec = 0.0
    n_toks_tot = 0

    for pids in owt_prompts:
        txt, gids, st = ablate_generate(m, fr, pids, decode_fn, n_tokens=owt_ntok, spec=spec)
        dt_dec += st["decode"]
        n_toks_tot += len(gids)
        r3, e4 = _ngram_rep_and_echo(pids, gids)
        rep3_l.append(r3)
        echo4_l.append(e4)
        all_bg.extend((gids[j], gids[j + 1]) for j in range(len(gids) - 1))
        all_bytes.extend(txt.encode("utf-8", errors="ignore"))
        seqs.append(torch.tensor(pids + gids, device=m.dev, dtype=torch.long))

    seqs_t = torch.stack(seqs, dim=0)
    mpoe_ce = score_owt_sequences(m, fr_eval, seqs_t, prompt_len=len(owt_prompts[0]))
    dist2 = 100.0 * (len(set(all_bg)) / max(1, len(all_bg)))
    zip_r = len(zlib.compress(bytes(all_bytes), 6)) / max(1, len(all_bytes))

    rec_pass, rec_rep = 0, []
    for pids, obj, code in rec_cases:
        txt, gids, st = ablate_generate(m, fr, pids, decode_fn, n_tokens=niah_ntok, spec=spec)
        dt_dec += st["decode"]
        n_toks_tot += len(gids)
        if (obj in txt) and (code in txt):
            rec_pass += 1
        r3, _ = _ngram_rep_and_echo(pids, gids)
        rec_rep.append(r3)

    ow_pass, ow_rep = 0, []
    for pids, o_new, c_new, o_old, c_old in ow_cases:
        txt, gids, st = ablate_generate(m, fr, pids, decode_fn, n_tokens=niah_ntok, spec=spec)
        dt_dec += st["decode"]
        n_toks_tot += len(gids)
        if (o_new in txt) and (c_new in txt) and (o_old not in txt) and (c_old not in txt):
            ow_pass += 1
        r3, _ = _ngram_rep_and_echo(pids, gids)
        ow_rep.append(r3)

    return {
        "mpoe_ce": mpoe_ce,
        "rep3": sum(rep3_l) / len(rep3_l),
        "echo4": sum(echo4_l) / len(echo4_l),
        "dist2": dist2,
        "zip_r": zip_r,
        "rec_acc": 100.0 * rec_pass / len(rec_cases),
        "ow_acc": 100.0 * ow_pass / len(ow_cases),
        "niah_rep": 0.5 * (sum(rec_rep) / len(rec_rep) + sum(ow_rep) / len(ow_rep)),
        "ms_tok": 1000.0 * dt_dec / max(1, n_toks_tot),
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Comprehensive generation ablation for Non-BP LM")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--owt_n", type=int, default=6, help="Number of OWT continuation prompts")
    ap.add_argument("--owt_len", type=int, default=128, help="Prompt length for OWT")
    ap.add_argument("--owt_gen", type=int, default=48, help="Generated tokens for OWT")
    ap.add_argument("--niah_n", type=int, default=4, help="Cases each for generative Recall & Overwrite")
    args = ap.parse_args()

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=args.steps)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(12)]
    rows512 = torch.cat([vx for vx, _ in val512[:2]], dim=0)

    ckpt = f"out/nonbp_trained_B{cfg.batch_size}_{cfg.max_iters}.pt"
    m, _ = load_or_train_nonbp_model(cfg, sppmi_uv, ckpt_path=ckpt, force_retrain=False, label="gen_abl")

    Pc5, Mc5 = m.collect_all(calib512)
    Pv5, Mv5 = m.collect_all(val512)
    all_cols = list(range(len(EXPERT_NAMES)))
    fit_em = fit_regime_em(Pc5, Mc5, Pv5, Mv5, cols=all_cols, agree_meta_cols=[4, 5, 6])
    fr_mpoe = fit_mpoe(m, calib512, val512, fit_em, Pc_calib=Pc5)
    print(f"[CALIB] EM={fit_em['val_ce']:.4f} | MPoE={fr_mpoe['val_ce']:.4f}")

    fits_map = {
        "mpoe": fr_mpoe,
        "em": fit_em,
        "mpoe_no_ov": make_fit_variant(fr_mpoe, overlay=False),
        "mpoe_no_cwb": make_fit_variant(fr_mpoe, zero_mpoe_cols=(3,), zero_em_experts=("tok_ctx_wb_rec",)),
        "mpoe_no_fls": make_fit_variant(fr_mpoe, zero_mpoe_cols=(2,)),
        "mpoe_no_5c2": make_fit_variant(fr_mpoe, zero_mpoe_cols=(1,), zero_em_experts=("five_kn_c2",)),
    }

    enc = tiktoken.get_encoding("gpt2")
    filler = " The regional committee reviewed quarterly logistics across several warehouses before publishing its annual operational report on Tuesday morning." * 12
    p_recall = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler + " Later that night the inspector opened the vault where Detective Mara Vance had locked the emerald")
    p_ow = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler[:400] + " Wait, updated order: Detective Mara Vance locked the emerald crown inside Vault 92K." + filler[:400] + " Finally, the inspector checked what Detective Mara Vance had locked inside the emerald")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")
    p_story = enc.encode("On the morning of the third expedition, the surveyors found a rusted iron hatch half-buried in the cedar roots near the old")

    forensic_trace(m, fr_mpoe, fits_map["mpoe_no_ov"], [("Recall", p_recall), ("OW", p_ow), ("Open", p_open)], decode)

    owt_prompts = [rows512[i, :args.owt_len].tolist() for i in range(args.owt_n)]
    rec_cases, ow_cases = build_gen_niah_prompts(enc, rows512[args.owt_n:], n_each=args.niah_n)

    groups: list[tuple[str, list[tuple[str, GenSpec]]]] = [
        ("1. PREDICTOR & OVERLAY (clean vs beam)", [
            ("clean_mpoe (base)",      GenSpec(mode="clean", fit_tag="mpoe")),
            ("clean_em_only",          GenSpec(mode="clean", fit_tag="em")),
            ("clean_no_overlay",       GenSpec(mode="clean", fit_tag="mpoe_no_ov")),
            ("clean_no_cwb",           GenSpec(mode="clean", fit_tag="mpoe_no_cwb")),
            ("clean_no_fls",           GenSpec(mode="clean", fit_tag="mpoe_no_fls")),
            ("clean_no_5c2",           GenSpec(mode="clean", fit_tag="mpoe_no_5c2")),
            ("beam_mpoe (base)",       GenSpec(mode="beam", fit_tag="mpoe")),
            ("beam_em_only",           GenSpec(mode="beam", fit_tag="em")),
            ("beam_no_overlay",        GenSpec(mode="beam", fit_tag="mpoe_no_ov")),
            ("beam_no_cwb",            GenSpec(mode="beam", fit_tag="mpoe_no_cwb")),
        ]),
        ("2. PROMPT-TAIL, REPETITION & N-GRAM BLOCKING", [
            ("clean_tail_off",         GenSpec(mode="clean", tail_mode="off")),
            ("clean_tail_0.55_all",    GenSpec(mode="clean", tail_mode="always", tail_pen=0.55)),
            ("clean_tail_0.75_all",    GenSpec(mode="clean", tail_mode="always", tail_pen=0.75)),
            ("clean_tail_adapt",       GenSpec(mode="clean", tail_mode="adaptive", tail_pen=0.55)),
            ("clean_rep_off",          GenSpec(mode="clean", rep_pen=1.0)),
            ("clean_rep_0.30",         GenSpec(mode="clean", rep_pen=0.30)),
            ("clean_rep_freq",         GenSpec(mode="clean", rep_mode="freq")),
            ("clean_rep_win64",        GenSpec(mode="clean", rep_win=64)),
            ("clean_ngram_off",        GenSpec(mode="clean", ngram_gen=0)),
            ("clean_all_3gram",        GenSpec(mode="clean", ngram_gen=3, ngram_all=3)),
            ("clean_all_4gram",        GenSpec(mode="clean", ngram_gen=3, ngram_all=4)),
            ("clean_all_5gram",        GenSpec(mode="clean", ngram_gen=3, ngram_all=5)),
            ("clean_4g_not_mem",       GenSpec(mode="clean", ngram_gen=3, ngram_all_not_mem=4)),
            ("beam_tail_0.55_all",     GenSpec(mode="beam", tail_mode="always", tail_pen=0.55)),
            ("beam_all_4gram",         GenSpec(mode="beam", ngram_gen=3, ngram_all=4)),
            ("beam_all_5gram",         GenSpec(mode="beam", ngram_gen=3, ngram_all=5)),
            ("beam_rep_off",           GenSpec(mode="beam", rep_pen=1.0)),
            ("beam_ngram_off",         GenSpec(mode="beam", ngram_gen=0)),
        ]),
        ("3. SAMPLING & TRUNCATION (clean / greedy)", [
            ("greedy (argmax)",        GenSpec(mode="greedy")),
            ("ancestral (T=1,p=1)",    GenSpec(mode="clean", temp=1.0, top_p=1.0)),
            ("clean_T0.80_p0.95",      GenSpec(mode="clean", temp=0.80, top_p=0.95)),
            ("clean_T0.67_p0.92",      GenSpec(mode="clean", temp=2/3, top_p=0.92)),
            ("clean_T0.50_p0.90",      GenSpec(mode="clean", temp=0.50, top_p=0.90)),
            ("clean_T0.80_minp0.05",   GenSpec(mode="clean", temp=0.80, top_p=1.0, min_p=0.05)),
            ("clean_T0.70_minp0.03",   GenSpec(mode="clean", temp=0.70, top_p=1.0, min_p=0.03)),
            ("clean_T0.70_topk40",     GenSpec(mode="clean", temp=0.70, top_p=1.0, top_k=40)),
            ("clean_T0.80_typ0.90",    GenSpec(mode="clean", temp=0.80, top_p=1.0, typical_p=0.90)),
            ("clean_mem_greedy",       GenSpec(mode="clean", temp=2/3, top_p=0.92, mem_greedy=True)),
        ]),
        ("4. EBM (1-STEP) & BEAM SEARCH INTERNALS", [
            ("ebm_default",            GenSpec(mode="ebm")),
            ("ebm_no_mdl",             GenSpec(mode="ebm", mdl_mode="off")),
            ("ebm_no_ood",             GenSpec(mode="ebm", beta_ood=0.0)),
            ("ebm_pure_lm",            GenSpec(mode="ebm", mdl_mode="off", beta_ood=0.0)),
            ("ebm_pure_greedy",        GenSpec(mode="ebm", mdl_mode="off", beta_ood=0.0, ebm_temp=0.0)),
            ("beam_mdl_off",           GenSpec(mode="beam", mdl_mode="off")),
            ("beam_mdl_zcond_mem",     GenSpec(mode="beam", mdl_mode="zcond_if_mem")),
            ("beam_mdl_zcond_all",     GenSpec(mode="beam", mdl_mode="zcond_always")),
            ("beam_ood_0.0",           GenSpec(mode="beam", beta_ood=0.0)),
            ("beam_ood_1.0",           GenSpec(mode="beam", beta_ood=1.0)),
            ("beam_pure_lm (noMO)",    GenSpec(mode="beam", mdl_mode="off", beta_ood=0.0)),
            ("beam_disc_0.7",          GenSpec(mode="beam", disc=0.70)),
            ("beam_disc_1.0_norm",     GenSpec(mode="beam", disc=1.00, disc_norm=True)),
            ("beam_tau_0.25",          GenSpec(mode="beam", beam_tau=0.25)),
            ("beam_tau_0.50",          GenSpec(mode="beam", beam_tau=0.50)),
            ("beam_temp_0.0 (grd)",    GenSpec(mode="beam", ebm_temp=0.0)),
            ("beam_temp_0.333",        GenSpec(mode="beam", ebm_temp=1/3)),
            ("beam_temp_0.667",        GenSpec(mode="beam", ebm_temp=2/3)),
            ("beam_d1",                GenSpec(mode="beam", depth=1)),
            ("beam_d2",                GenSpec(mode="beam", depth=2)),
            ("beam_d4",                GenSpec(mode="beam", depth=4)),
            ("beam_k3_w1_d2",          GenSpec(mode="beam", k_root=3, beam_w=1, depth=2)),
            ("beam_k5_w1_d3",          GenSpec(mode="beam", k_root=5, beam_w=1, depth=3)),
            ("beam_k8_w2_d3",          GenSpec(mode="beam", k_root=8, beam_w=2, depth=3)),
        ]),
        ("5. SYNTHESIZED CANDIDATE WINNERS", [
            ("cand_clean_minp_4g",     GenSpec(mode="clean", temp=0.70, top_p=1.0, min_p=0.03, mem_greedy=True, tail_mode="adaptive", ngram_all=4)),
            ("cand_clean_p92_4g",      GenSpec(mode="clean", temp=0.65, top_p=0.92, mem_greedy=True, tail_mode="always", tail_pen=0.65, ngram_all=4)),
            ("cand_beam_noM_d2_4g",    GenSpec(mode="beam", depth=2, beam_w=1, mdl_mode="off", beta_ood=0.0, tail_mode="adaptive", ngram_all=4)),
            ("cand_beam_noM_d3_4g",    GenSpec(mode="beam", depth=3, beam_w=2, mdl_mode="off", tail_mode="always", tail_pen=0.65, ngram_all=4)),
            ("cand_ebm_noM_4g",        GenSpec(mode="ebm", mdl_mode="off", beta_ood=0.0, ebm_temp=0.333, tail_mode="adaptive", ngram_all=4)),
        ]),
    ]

    all_results: dict[str, tuple[GenSpec, dict]] = {}
    t_all = time.perf_counter()
    for gname, specs in groups:
        print(f"\n=== {gname} ===")
        print(f"{'Variant':<24} | {'mpoe_ce':>7} | {'rep3%':>5} | {'echo4%':>6} | {'dist2%':>6} | {'zip_r':>5} | {'Rec%':>5} | {'OW%':>5} | {'N_rep%':>6} | {'ms/tok':>6}")
        print("-" * 101)
        for nm, sp in specs:
            r = evaluate_spec(
                m, fits_map, sp, owt_prompts, rec_cases, ow_cases, decode,
                seed=cfg.seed + 500, owt_ntok=args.owt_gen, niah_ntok=20,
            )
            all_results[nm] = (sp, r)
            print(
                f"{nm:<24} | {r['mpoe_ce']:7.4f} | {r['rep3']:5.1f} | {r['echo4']:6.1f} | "
                f"{r['dist2']:6.1f} | {r['zip_r']:5.3f} | {r['rec_acc']:5.1f} | {r['ow_acc']:5.1f} | "
                f"{r['niah_rep']:6.1f} | {r['ms_tok']:6.1f}"
            )

    print(f"\n[TOTAL ABLATION TIME] {time.perf_counter() - t_all:.1f}s")

    print("\n=== QUALITATIVE SPOT CHECK (Recall / OW / Open / Story) ===")
    spot = [
        "clean_mpoe (base)",
        "beam_mpoe (base)",
        "beam_mdl_off",
        "beam_pure_lm (noMO)",
        "clean_all_4gram",
        "cand_clean_minp_4g",
        "cand_beam_noM_d2_4g",
        "cand_beam_noM_d3_4g",
    ]
    for nm in spot:
        sp, _ = all_results[nm]
        fr = fits_map[sp.fit_tag]
        print(f"\n--- {nm} ---")
        for plab, pids, nt in [("Recall", p_recall, 24), ("OW", p_ow, 24), ("Open", p_open, 48), ("Story", p_story, 48)]:
            utils.seed_all(cfg.seed + 777)
            txt, _, _ = ablate_generate(m, fr, pids, decode, nt, sp)
            print(f"  [{plab:<6}]: {txt!r}")


if __name__ == "__main__":
    main()