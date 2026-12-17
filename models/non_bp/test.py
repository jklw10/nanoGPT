# models/non_bp/test.py
import argparse
from dataclasses import replace
import math
import os
import time
import torch
import torch.nn.functional as F

import parts.utils as utils
from models.non_bp.core import (
    EXPERT_NAMES,
    FastFitTable,
    GPUSortedNGramTable,
    NonBPConfig,
    NonBPLM,
    _solve_nnqp,
    fit_regime_em,
    load_or_build_sppmi,
    load_or_train_nonbp_model,
)


def hash5(w_3: torch.Tensor, w_2: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    return ((w_3 * 2654435761) ^ (w_2 * 2246822519) ^ (w0 * 3266489917) ^ (w1 * 668265263)) & ((1 << 46) - 1)


@torch.no_grad()
def build_mkn_stats(tbl: GPUSortedNGramTable) -> dict | None:
    c = tbl.full_c
    if c.numel() == 0:
        return None
    n1 = float((c == 1.0).sum().item())
    n2 = float((c == 2.0).sum().item())
    n3 = float((c == 3.0).sum().item())
    n4 = float((c == 4.0).sum().item())
    Y = max(1e-3, min(1.0 - 1e-3, (n1 / (n1 + 2.0 * n2)) if (n1 > 0.0 and n2 > 0.0) else 0.5))
    D1 = max(1e-3, min(0.99, (1.0 - 2.0 * Y * (n2 / max(1.0, n1))) if n1 > 0 else Y))
    D2 = max(1e-3, min(1.99, (2.0 - 3.0 * Y * (n3 / max(1.0, n2))) if n2 > 0 else min(1.5, 2.0 * Y)))
    D3 = max(1e-3, min(2.99, (3.0 - 4.0 * Y * (n4 / max(1.0, n3))) if n3 > 0 else min(2.5, 3.0 * Y)))
    z = torch.zeros((1,), device=c.device, dtype=torch.int32)
    return {
        "D1": D1, "D2": D2, "D3": D3,
        "ps1": torch.cat([z, torch.cumsum((c == 1.0).int(), dim=0)]),
        "ps2": torch.cat([z, torch.cumsum((c == 2.0).int(), dim=0)]),
        "ps3": torch.cat([z, torch.cumsum((c >= 3.0).int(), dim=0)]),
    }


@torch.no_grad()
def prep_mkn_batch(tbl: GPUSortedNGramTable, stats: dict | None, ctx_keys: torch.Tensor):
    N = ctx_keys.shape[0]
    ctx_keys = ctx_keys.contiguous()
    if stats is None or tbl.ctx_k.numel() == 0:
        z_f = torch.zeros((N,), device=ctx_keys.device, dtype=torch.float32)
        z_i = torch.zeros((N,), device=ctx_keys.device, dtype=torch.int64)
        return z_f, z_i, z_i, z_f, z_f, z_f
    pos_c = torch.searchsorted(tbl.ctx_k, ctx_keys).clamp(max=tbl.ctx_k.numel() - 1)
    hit_c = tbl.ctx_k[pos_c] == ctx_keys
    tot = torch.where(hit_c, tbl.ctx_tot[pos_c], 0.0)
    lh = torch.searchsorted(tbl.full_k, torch.cat([ctx_keys << 16, (ctx_keys + 1) << 16]).contiguous())
    lo, hi = lh[:N], lh[N:]
    cnt = torch.where(hit_c, (hi - lo).clamp(min=0), 0)
    f1 = torch.where(hit_c, (stats["ps1"][hi] - stats["ps1"][lo]).float(), 0.0)
    f2 = torch.where(hit_c, (stats["ps2"][hi] - stats["ps2"][lo]).float(), 0.0)
    f3 = torch.where(hit_c, (stats["ps3"][hi] - stats["ps3"][lo]).float(), 0.0)
    return tot, lo, cnt, f1, f2, f3


@torch.no_grad()
def eval_mkn_slice(tbl: GPUSortedNGramTable, stats: dict | None, prep, s: int, e: int, p_low: torch.Tensor):
    nc, _ = p_low.shape
    if stats is None:
        return p_low
    tot, lo, cnt, f1, f2, f3 = (x[s:e] for x in prep)
    seen = (tot > 0.0).unsqueeze(1)
    tot_safe = tot.clamp(min=1.0).unsqueeze(1)
    lam = torch.where(seen, ((stats["D1"] * f1 + stats["D2"] * f2 + stats["D3"] * f3).unsqueeze(1)) / tot_safe, 1.0).clamp(max=1.0)
    out = lam * p_low
    tot_n = int(cnt.sum().item())
    if tot_n > 0:
        ar_B = torch.arange(nc, device=p_low.device)
        b_idx = torch.repeat_interleave(ar_B, cnt, output_size=tot_n)
        starts = torch.cumsum(cnt, dim=0) - cnt
        idx_in_tbl = torch.arange(tot_n, device=p_low.device, dtype=torch.int64) - torch.repeat_interleave(starts - lo, cnt, output_size=tot_n)
        toks = tbl.full_k[idx_in_tbl] & 0xFFFF
        c_hits = tbl.full_c[idx_in_tbl]
        disc = torch.where(c_hits == 1.0, stats["D1"], torch.where(c_hits == 2.0, stats["D2"], stats["D3"]))
        out.index_put_((b_idx, toks), (c_hits - disc).clamp(min=0.0) / tot[b_idx].clamp(min=1.0), accumulate=True)
    return out


@torch.no_grad()
def fit_ridge_suite(m: NonBPLM, n_train_batches: int, calib_batches: list, val_batches: list):
    """Fits closed-form ridge heads on [zm, fl, e_seq, 1] and [zm, 1] using centered residuals."""
    dev, V, dr = m.dev, m.cfg.vocab_size, m.cfg.d_rand
    d_fl = 3 * (dr // 2)
    D_rich = dr + d_fl + dr + 1
    fc = m._get_eval_cache()
    uni_p = fc.uni_p
    log_uni = torch.log(uni_p.clamp(min=1e-9))

    gb = utils.get_get_batch(m.cfg.block_size, m.cfg.batch_size, m.cfg.dataset, m.cfg.device)
    utils.seed_all(m.cfg.seed + 555)

    XtX = torch.zeros((D_rich, D_rich), device=dev, dtype=torch.float32)
    XtY = torch.zeros((D_rich, V), device=dev, dtype=torch.float32)
    XtD = torch.zeros((D_rich, V), device=dev, dtype=torch.float32)
    X_sum = torch.zeros((D_rich,), device=dev, dtype=torch.float32)

    for _ in range(n_train_batches):
        bx, by = gb("train", m.cfg.block_size)
        zm, fl, _, e_seq = m.encode_coupled_flows(bx)
        zm_n = F.normalize(zm[:, 4:], dim=-1).reshape(-1, dr)
        X = torch.cat([
            zm_n, fl[:, 4:].reshape(-1, d_fl), e_seq[:, 4:].reshape(-1, dr),
            torch.ones((zm_n.shape[0], 1), device=dev),
        ], dim=-1)
        XtX += X.T @ X
        X_sum += X.sum(dim=0)
        XtY.T.index_add_(0, by[:, 4:].reshape(-1), X)
        for s in range(0, X.shape[0], 2048):
            e = min(X.shape[0], s + 2048)
            pd = F.softmax(m.dist_scale * (zm_n[s:e].bfloat16() @ fc.W_t_bf) + fc.b_tok_bf, dim=-1, dtype=torch.float32)
            XtD += X[s:e].T @ pd

    XtU = X_sum.unsqueeze(1) * uni_p.unsqueeze(0)
    reg_rich = XtX + float(D_rich) * torch.eye(D_rich, device=dev)
    W_raw = torch.linalg.solve(reg_rich, XtY).bfloat16()
    W_res_u = torch.linalg.solve(reg_rich, XtY - XtU).bfloat16()
    W_res_d = torch.linalg.solve(reg_rich, XtY - XtD).bfloat16()

    idx_zm = torch.cat([torch.arange(dr, device=dev), torch.tensor([D_rich - 1], device=dev)])
    reg_zm = XtX[idx_zm][:, idx_zm] + float(dr + 1) * torch.eye(dr + 1, device=dev)
    W_zm_d = torch.linalg.solve(reg_zm, (XtY - XtD)[idx_zm]).bfloat16()

    def _feat(vx):
        zm, fl, _, e_seq = m.encode_coupled_flows(vx)
        zm_n = F.normalize(zm, dim=-1).reshape(-1, dr)
        Xr = torch.cat([zm_n, fl.reshape(-1, d_fl), e_seq.reshape(-1, dr), torch.ones((zm_n.shape[0], 1), device=dev)], dim=-1).bfloat16()
        return Xr, zm_n

    betas = [10.0, 25.0, 50.0, 80.0, 120.0, 180.0]
    acc_u = {b: [] for b in betas}
    acc_d = {b: [] for b in betas}
    acc_zd = {b: [] for b in betas}
    for vx, vy in calib_batches[:4]:
        Xr, zm_n = _feat(vx)
        Xzm = Xr[:, idx_zm]
        yf = vy.reshape(-1)
        pos4 = torch.arange(vx.shape[1], device=dev).repeat(vx.shape[0]) >= 4
        Xr, Xzm, zm_n, yf = Xr[pos4], Xzm[pos4], zm_n[pos4], yf[pos4]
        for s in range(0, yf.numel(), 1024):
            e = min(yf.numel(), s + 1024)
            ld = F.log_softmax(m.dist_scale * (zm_n[s:e].bfloat16() @ fc.W_t_bf) + fc.b_tok_bf, dim=-1, dtype=torch.float32)
            su = (Xr[s:e] @ W_res_u).float()
            sd = (Xr[s:e] @ W_res_d).float()
            sz = (Xzm[s:e] @ W_zm_d).float()
            yy = yf[s:e]
            for b in betas:
                acc_u[b].append(F.cross_entropy(log_uni + b * su, yy, reduction="none"))
                acc_d[b].append(F.cross_entropy(ld + b * sd, yy, reduction="none"))
                acc_zd[b].append(F.cross_entropy(ld + b * sz, yy, reduction="none"))

    b_u = min(betas, key=lambda b: float(torch.cat(acc_u[b]).mean()))
    b_d = min(betas, key=lambda b: float(torch.cat(acc_d[b]).mean()))
    b_zd = min(betas, key=lambda b: float(torch.cat(acc_zd[b]).mean()))

    # Standalone val CE check
    val_ce = {k: [] for k in ("dist", "ridge_raw_lin", "ridge_res_uni", "ridge_res_dist", "ridge_zm_dist")}
    for vx, vy in val_batches:
        Xr, zm_n = _feat(vx)
        Xzm = Xr[:, idx_zm]
        yf = vy.reshape(-1)
        pos4 = torch.arange(vx.shape[1], device=dev).repeat(vx.shape[0]) >= 4
        Xr, Xzm, zm_n, yf = Xr[pos4], Xzm[pos4], zm_n[pos4], yf[pos4]
        for s in range(0, yf.numel(), 1024):
            e = min(yf.numel(), s + 1024)
            yy = yf[s:e]
            ld = F.log_softmax(m.dist_scale * (zm_n[s:e].bfloat16() @ fc.W_t_bf) + fc.b_tok_bf, dim=-1, dtype=torch.float32)
            prl = (Xr[s:e] @ W_raw).float().clamp(min=1e-7); prl = prl / prl.sum(dim=-1, keepdim=True)
            val_ce["dist"].append(-ld.gather(1, yy.unsqueeze(1)).squeeze(1))
            val_ce["ridge_raw_lin"].append(-torch.log(prl.gather(1, yy.unsqueeze(1)).squeeze(1).clamp(min=1e-9)))
            val_ce["ridge_res_uni"].append(F.cross_entropy(log_uni + b_u * (Xr[s:e] @ W_res_u).float(), yy, reduction="none"))
            val_ce["ridge_res_dist"].append(F.cross_entropy(ld + b_d * (Xr[s:e] @ W_res_d).float(), yy, reduction="none"))
            val_ce["ridge_zm_dist"].append(F.cross_entropy(ld + b_zd * (Xzm[s:e] @ W_zm_d).float(), yy, reduction="none"))

    print("\n[1] STANDALONE RIDGE SUITE (T=512, pos>=4, 0-BP)")
    for k, v in val_ce.items():
        print(f"  {k:<18}: {torch.cat(v).mean().item():.4f}")
    print(f"  (calibrated betas: res_uni={b_u:.0f}, res_dist={b_d:.0f}, zm_dist={b_zd:.0f})")
    return {"W_raw": W_raw, "W_res_u": W_res_u, "W_res_d": W_res_d, "b_u": b_u, "b_d": b_d, "log_uni": log_uni}


@torch.no_grad()
def stream_candidates(m: NonBPLM, t_five, s_mkn: dict, ridge: dict, batches, fit_em: dict, chunk: int = 256):
    """Yields L_all [9, nc, V] = [0:em, 1:qkn, 2:fls, 3:trs, 4:flow, 5:qmkn, 6:5c2, 7:ridge_res_dist, 8:ctx_wb_rec]."""
    fc = m._get_eval_cache()
    uni_p, p_cont_b = fc.uni_p, fc.p_cont.unsqueeze(0)
    V, dr = m.cfg.vocab_size, m.cfg.d_rand
    d_fl = 3 * (dr // 2)

    for vx, vy in batches:
        B, T = vx.shape
        T_fl = float(T)
        mask_lt = torch.tril(torch.ones((T, T), device=m.dev, dtype=torch.bool), diagonal=-1)
        zm, fl, _, e_seq = m.encode_coupled_flows(vx)
        zm_n = F.normalize(zm, dim=-1).reshape(-1, dr)
        X_bf = torch.cat([zm_n, fl.reshape(-1, d_fl), e_seq.reshape(-1, dr), torch.ones((B * T, 1), device=m.dev)], dim=-1).bfloat16()

        eq0 = (vx.unsqueeze(2) == vx.unsqueeze(1)) & mask_lt.unsqueeze(0)
        eq1 = torch.zeros_like(eq0); eq1[:, 1:, 1:] = eq0[:, 1:, 1:] & eq0[:, :-1, :-1]
        eq2 = torch.zeros_like(eq0); eq2[:, 2:, 2:] = eq1[:, 2:, 2:] & eq0[:, :-2, :-2]
        idx_t = torch.arange(T, device=m.dev, dtype=torch.float32)
        rec = (torch.exp(-(idx_t.unsqueeze(1) - idx_t.unsqueeze(0)).clamp(min=0.0) / T_fl) * mask_lt.float()).unsqueeze(0)
        eq0_r, eq1_r, eq2_r = eq0.float() * rec, eq1.float() * rec, eq2.float() * rec
        next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)

        w1 = vx.reshape(-1)
        w0 = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
        w_2 = torch.cat([vx[:, :2], vx[:, :-2]], dim=1).reshape(-1)
        w_3 = torch.cat([vx[:, :3], vx[:, :-3]], dim=1).reshape(-1)
        p_bi = prep_mkn_batch(m.t_bi, s_mkn["bi"], w1)
        p_tr = prep_mkn_batch(m.t_tri, s_mkn["tri"], (w0 << 16) | w1)
        p_qd = prep_mkn_batch(m.t_quad, s_mkn["quad"], m._hash4(w_2, w0, w1))
        p_5 = prep_mkn_batch(t_five, s_mkn["five"], hash5(w_3, w_2, w0, w1))

        for s_idx, (L_5, vy_c, reg_id, pos_c) in enumerate(
            m.stream_em_and_poe_chunks([(vx, vy)], fit_em, eps_fls=0.720, eps_trs=0.758, chunk=chunk)
        ):
            s = s_idx * chunk
            e = s + vy_c.shape[0]
            nc = vy_c.shape[0]
            idx_pos = torch.arange(s, e, device=m.dev)
            b_ix, t_ix = idx_pos // T, idx_pos % T
            nxt_c = next_tok[b_ix]

            p1 = eval_mkn_slice(m.t_bi, s_mkn["bi"], p_bi, s, e, p_cont_b.expand(nc, -1))
            p2 = eval_mkn_slice(m.t_tri, s_mkn["tri"], p_tr, s, e, p1)
            p3 = eval_mkn_slice(m.t_quad, s_mkn["quad"], p_qd, s, e, p2)
            p4 = eval_mkn_slice(t_five, s_mkn["five"], p_5, s, e, p3)
            p_5c2 = torch.where(((pos_c >= 3) & (p_5[0][s:e] >= 2.0)).unsqueeze(1), p4, p3)

            ld = F.log_softmax(m.dist_scale * (zm_n[s:e].bfloat16() @ fc.W_t_bf) + fc.b_tok_bf, dim=-1, dtype=torch.float32)
            l_rdg = F.log_softmax(ld + ridge["b_d"] * (X_bf[s:e] @ ridge["W_res_d"]).float(), dim=-1)

            e0, e1, e2 = eq0_r[b_ix, t_ix], eq1_r[b_ix, t_ix], eq2_r[b_ix, t_ix]
            pw0 = torch.zeros((nc, V), device=m.dev); pw0.scatter_add_(1, nxt_c, e0)
            pw1 = torch.zeros((nc, V), device=m.dev); pw1.scatter_add_(1, nxt_c, e1)
            pw2 = torch.zeros((nc, V), device=m.dev); pw2.scatter_add_(1, nxt_c, e2)
            pb1 = (pw0 + uni_p.unsqueeze(0)) / (e0.sum(dim=-1, keepdim=True) + 1.0)
            pb2 = (pw1 + pb1) / (e1.sum(dim=-1, keepdim=True) + 1.0)
            p_cwb = (pw2 + pb2) / (e2.sum(dim=-1, keepdim=True) + 1.0)

            yield torch.cat([
                L_5,
                torch.log(p3.clamp(min=1e-9)).unsqueeze(0),
                torch.log(p_5c2.clamp(min=1e-9)).unsqueeze(0),
                l_rdg.unsqueeze(0),
                torch.log(p_cwb.clamp(min=1e-9)).unsqueeze(0),
            ], dim=0), vy_c, reg_id, pos_c


@torch.no_grad()
def fast_mpoe_bench(m, t_five, s_mkn, ridge, calib_batches, val_batches, fit_em, specs: list, label: str):
    M, n_reg = 9, 10
    anchors = sorted(set(c_idx[0] for _, c_idx, _ in specs))
    acc = {
        a: (
            torch.zeros((n_reg,), device=m.dev, dtype=torch.int64),
            torch.zeros((n_reg, M), device=m.dev, dtype=torch.float64),
            torch.zeros((n_reg, M, M), device=m.dev, dtype=torch.float64),
        )
        for a in anchors
    }

    t0 = time.perf_counter()
    for L_all, vy_c, reg_id, pos_c in stream_candidates(m, t_five, s_mkn, ridge, calib_batches, fit_em):
        mask = pos_c >= 4
        if not mask.any():
            continue
        L_m = L_all[:, mask, :].transpose(0, 1)  # [M_tok, 9, V]
        vy_m, reg_m = vy_c[mask], reg_id[mask]
        L_vy = L_m.gather(2, vy_m.view(-1, 1, 1).expand(-1, M, 1)).squeeze(2)
        ones = torch.ones_like(reg_m, dtype=torch.int64)
        for a in anchors:
            N_r, G_full, H_full = acc[a]
            p0 = F.softmax(L_m[:, a, :], dim=-1)
            mu = torch.bmm(L_m, p0.unsqueeze(-1)).squeeze(-1)
            L_c = L_m - mu.unsqueeze(-1)
            H_tok = torch.bmm(L_c, (L_c * p0.unsqueeze(1)).transpose(1, 2))
            N_r.index_add_(0, reg_m, ones)
            G_full.index_add_(0, reg_m, (mu - L_vy).double())
            H_full.index_add_(0, reg_m, H_tok.double())

    W_fits = {}
    for nm, cols_idx, _ in specs:
        N_r, G_full, H_full = acc[cols_idx[0]]
        K = len(cols_idx)
        idx_t = torch.tensor(cols_idx, device=m.dev, dtype=torch.long)
        N_tot = float(max(1, int(N_r.sum().item())))
        G_tot = G_full.sum(dim=0)[idx_t] / N_tot
        H_tot = H_full.sum(dim=0)[idx_t][:, idx_t] / N_tot
        w0 = torch.zeros((K,), device=m.dev, dtype=torch.float64); w0[0] = 1.0
        w_glob = _solve_nnqp(H_tot, G_tot, w0)
        W_fit = torch.empty((n_reg, K), device=m.dev, dtype=torch.float32)
        for r in range(n_reg):
            n_c = float(N_r[r].item())
            if n_c <= float(K):
                W_fit[r] = w_glob.float()
                continue
            g_bar = G_full[r, idx_t] / n_c
            H_bar = H_full[r, idx_t][:, idx_t] / n_c
            w_mle = _solve_nnqp(H_bar, g_bar, w0)
            def _q(wv): d = wv - w0; return float((g_bar @ d + 0.5 * (d @ H_bar @ d)).item())
            delta = max(0.0, _q(w_glob) - _q(w_mle))
            noise = float(K) / (2.0 * n_c)
            sig = max(0.0, delta - noise)
            lam = (sig / (sig + noise)) if sig > 0.0 else 0.0
            W_fit[r] = (lam * w_mle + (1.0 - lam) * w_glob).float()
        W_fits[nm] = (W_fit, cols_idx)

    nll_acc = {nm: [] for nm, _, _ in specs}
    pos_l = []
    for L_all, vy_c, reg_id, pos_c in stream_candidates(m, t_five, s_mkn, ridge, val_batches, fit_em):
        pos_l.append(pos_c)
        L_t = L_all.transpose(0, 1)  # [nc, 9, V]
        for nm, _, _ in specs:
            W_fit, cols_idx = W_fits[nm]
            logits = torch.bmm(W_fit[reg_id].unsqueeze(1), L_t[:, cols_idx, :]).squeeze(1)
            nll_acc[nm].append(F.cross_entropy(logits, vy_c, reduction="none"))

    all_pos = torch.cat(pos_l)
    m4 = all_pos >= 4
    m_gen = all_pos == int(all_pos.max().item())
    m512p = all_pos >= 512

    print(f"\n[2] FAST SINGLE-PASS MPOE ({label}, {time.perf_counter()-t0:.1f}s)")
    for nm, _, col_nms in specs:
        nll = torch.cat(nll_acc[nm])
        W_fit, _ = W_fits[nm]
        w_avg = " ".join(f"{c}={W_fit.mean(dim=0)[i]:.3f}" for i, c in enumerate(col_nms))
        ex = f" | 512p={nll[m512p].mean().item():.4f}" if m512p.any() else ""
        print(f"  {nm:<20}: val_ce={nll[m4].mean().item():.4f} | gen={nll[m_gen].mean().item():.4f}{ex} | {w_avg}")

    # Per-regime weights for Ridge-bearing specs
    reg_nms = FastFitTable.REGIME_ORDER_AG
    for nm, _, col_nms in specs:
        if "rdg" in col_nms:
            W_fit, _ = W_fits[nm]
            print(f"\n  [Per-regime w: {nm}]")
            print("    " + f"{'regime':<10} | " + " ".join(f"{c:>6}" for c in col_nms))
            for r, rnm in enumerate(reg_nms):
                print("    " + f"{rnm:<10} | " + " ".join(f"{W_fit[r, i].item():6.3f}" for i in range(len(col_nms))))


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Fast Ridge + MKN + 5-gram + CWB MPoE test")
    ap.add_argument("--steps", type=int, default=10000)
    args = ap.parse_args()

    cfg = replace(NonBPConfig(), max_iters=args.steps)
    _, V_sz = utils.get_meta(cfg.dataset, always_byte=cfg.always_byte)
    cfg = replace(cfg, vocab_size=V_sz)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb1024 = utils.get_get_batch(1024, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(12)]
    utils.seed_all(cfg.seed + 101); calib1024 = [gb1024("val", 1024) for _ in range(6)]
    utils.seed_all(cfg.seed + 102); val1024 = [gb1024("val", 1024) for _ in range(8)]

    ckpt_path = f"out/nonbp_trained_B{cfg.batch_size}_{cfg.max_iters}.pt"
    five_path = f"out/five_tbl_B{cfg.batch_size}_{cfg.max_iters}.pt"
    m, _ = load_or_train_nonbp_model(cfg, sppmi_uv, ckpt_path=ckpt_path, label=f"nonbp_{args.steps}")

    t_five = GPUSortedNGramTable(m.dev, cfg.nonbp_max_ngrams)
    if os.path.exists(five_path):
        t_five.load_state_dict(torch.load(five_path, map_location=m.dev, weights_only=False))
    else:
        gb_tr = utils.get_get_batch(cfg.block_size, cfg.batch_size, cfg.dataset, cfg.device)
        utils.seed_all(cfg.seed + 2)
        flush_int = min(128, max(1, cfg.nonbp_max_ngrams // max(1, cfg.batch_size * cfg.block_size)))
        for it in range(cfg.max_iters):
            bx, by = gb_tr("train", cfg.block_size)
            if bx.shape[1] >= 4:
                t_five.push((hash5(bx[:, :-3].reshape(-1), bx[:, 1:-2].reshape(-1), bx[:, 2:-1].reshape(-1), bx[:, 3:].reshape(-1)) << 16) | by[:, 3:].reshape(-1))
            if (it + 1) % flush_int == 0:
                t_five.flush(prune=(t_five.full_k.shape[0] > int(1.20 * t_five.max_entries)), build_ctx=False)
        t_five.flush(prune=True, build_ctx=True)
        torch.save(t_five.state_dict(), five_path)

    s_mkn = {nm: build_mkn_stats(tbl) for nm, tbl in [("bi", m.t_bi), ("tri", m.t_tri), ("quad", m.t_quad), ("five", t_five)]}
    ridge = fit_ridge_suite(m, n_train_batches=128, calib_batches=calib512, val_batches=val512)

    Pc5, Mc5 = m.collect_all(calib512)
    Pv5, Mv5 = m.collect_all(val512)
    r_em5 = fit_regime_em(Pc5, Mc5, Pv5, Mv5, cols=list(range(len(EXPERT_NAMES))), agree_meta_cols=[4, 5, 6])

    # L_all: 0=em, 1=qkn, 2=fls, 3=trs, 4=flow, 5=qmkn, 6=5c2, 7=ridge_res_dist, 8=ctx_wb_rec
    specs = [
        ("poe no_em (no rdg)", [5, 2, 8],             ["qmkn", "fls", "cwb"]),
        ("poe no_em +rdg",     [5, 7, 2, 8],          ["qmkn", "rdg", "fls", "cwb"]),
        ("core_mpoe (qkn)",    [0, 1, 2, 3, 4],       ["em", "qkn", "fls", "trs", "flow"]),
        ("mpoe +5c2",          [0, 6, 2, 3, 4],       ["em", "5c2", "fls", "trs", "flow"]),
        ("mpoe +5c2+cwb",      [0, 6, 2, 4, 8],       ["em", "5c2", "fls", "flow", "cwb"]),
        ("mpoe +5c2+cwb+rdg",  [0, 6, 2, 4, 8, 7],    ["em", "5c2", "fls", "flow", "cwb", "rdg"]),
        ("mpoe ALL (9h)",      [0, 5, 6, 2, 3, 4, 7, 8], ["em", "qmkn", "5c2", "fls", "trs", "flow", "rdg", "cwb"]),
    ]
    fast_mpoe_bench(m, t_five, s_mkn, ridge, calib512, val512, r_em5, specs, label="T=512")

    Pc10, Mc10 = m.collect_all(calib1024)
    Pv10, Mv10 = m.collect_all(val1024)
    r_em10 = fit_regime_em(Pc10, Mc10, Pv10, Mv10, cols=list(range(len(EXPERT_NAMES))), agree_meta_cols=[4, 5, 6])
    fast_mpoe_bench(m, t_five, s_mkn, ridge, calib1024, val1024, r_em10, specs[2:6], label="T=1024")


if __name__ == "__main__":
    main()