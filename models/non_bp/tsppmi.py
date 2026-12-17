# models/non_bp/tsppmi.py
import argparse
import math
import os
import time
import torch
import torch.nn.functional as F

from models.non_ml.triton_clusters import kmeans_v11
import parts.utils as utils


def _merge_pairs(k_list: list[torch.Tensor], w_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    all_k = torch.cat(k_list)
    all_w = torch.cat(w_list)
    order = torch.argsort(all_k)
    uk, inv = torch.unique_consecutive(all_k[order], return_inverse=True)
    uw = torch.zeros(uk.shape[0], device=all_k.device, dtype=torch.float32)
    uw.index_add_(0, inv, all_w[order])
    return uk, uw


@torch.no_grad()
def collect_per_offset_cooc(
    get_batch_64,
    device: torch.device,
    n_batches: int,
    max_off: int,
    seed: int,
    chunk_batches: int = 256,
):
    """Collect raw unweighted co-occurrence counts separately per offset off in [1..max_off]."""
    t0 = time.perf_counter()
    utils.seed_all(seed + 777)

    buf_k: dict[int, list[torch.Tensor]] = {o: [] for o in range(1, max_off + 1)}
    acc_k: dict[int, torch.Tensor] = {
        o: torch.empty((0,), device=device, dtype=torch.int64) for o in range(1, max_off + 1)
    }
    acc_c: dict[int, torch.Tensor] = {
        o: torch.empty((0,), device=device, dtype=torch.float32) for o in range(1, max_off + 1)
    }

    for b in range(1, n_batches + 1):
        bx, _ = get_batch_64("train", 64)
        for o in range(1, max_off + 1):
            src = bx[:, :-o].reshape(-1)
            dst = bx[:, o:].reshape(-1)
            buf_k[o].append((src << 16) | dst)

        if b % chunk_batches == 0 or b == n_batches:
            for o in range(1, max_off + 1):
                if not buf_k[o]:
                    continue
                new_k = torch.cat(buf_k[o])
                buf_k[o].clear()
                ck, cc = torch.unique(new_k, return_counts=True)
                cc = cc.float()
                if acc_k[o].numel() == 0:
                    acc_k[o], acc_c[o] = ck, cc
                else:
                    acc_k[o], acc_c[o] = _merge_pairs([acc_k[o], ck], [acc_c[o], cc])
            if b % 1024 == 0 or b == n_batches:
                tot_u = sum(acc_k[o].numel() for o in range(1, max_off + 1))
                print(f"  cooc {b}/{n_batches} | sum_unique_per_off={tot_u:,} | {time.perf_counter() - t0:.1f}s")

    return acc_k, acc_c


@torch.no_grad()
def build_weighted_cooc(
    acc_k: dict[int, torch.Tensor],
    acc_c: dict[int, torch.Tensor],
    off_weights: dict[int, float],
    vocab_size: int,
    device: torch.device,
    symmetrize: bool = False,
):
    """Combine per-offset tables using derived weights without re-reading data."""
    k_list, w_list = [], []
    for o, w in off_weights.items():
        if w <= 0.0 or acc_k[o].numel() == 0:
            continue
        k_list.append(acc_k[o])
        w_list.append(acc_c[o] * float(w))

    uk, uw = _merge_pairs(k_list, w_list)
    if symmetrize:
        rows_u, cols_u = uk >> 16, uk & 0xFFFF
        uk_rev = (cols_u << 16) | rows_u
        uk, uw = _merge_pairs([uk, uk_rev], [0.5 * uw, 0.5 * uw])

    rows, cols = uk >> 16, uk & 0xFFFF
    row_c = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
    col_c = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
    row_c.index_add_(0, rows, uw)
    col_c.index_add_(0, cols, uw)
    return uk, uw, row_c, col_c


def estimate_zipf_exponent(col_c: torch.Tensor) -> float:
    """Estimate empirical Zipf slope s in f(rank) ~ rank^(-s) on observed tokens."""
    c_pos = torch.sort(col_c[col_c >= 1.0], descending=True).values
    if c_pos.numel() < 16:
        return 1.0
    ranks = torch.arange(1, c_pos.numel() + 1, device=c_pos.device, dtype=torch.float32)
    x = torch.log(ranks)
    y = torch.log(c_pos)
    xm = x - x.mean()
    ym = y - y.mean()
    s_hat = float(-(xm * ym).sum().item() / max(1e-12, float((xm * xm).sum().item())))
    return max(0.5, s_hat)


def empirical_dirichlet_precision(cnt: torch.Tensor, prior_p: torch.Tensor) -> float:
    """Theorem 9 (optimal_empirical_bayes_precision): alpha* = sigma^2 / d^2."""
    n_k = cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)
    p_mle = cnt / n_k
    d2 = ((p_mle - prior_p.unsqueeze(0)) ** 2).sum(dim=-1).mean().item()
    sigma2 = 1.0 - (prior_p ** 2).sum().item()
    return float(sigma2 / max(1e-4, d2))


def _cosine_anisotropy_exact(X: torch.Tensor) -> float:
    """Exact mean off-diagonal cosine similarity over the entire vocabulary."""
    Xn = F.normalize(X, dim=-1, eps=1e-12)
    v = float(Xn.shape[0])
    s_vec = Xn.sum(dim=0)
    return float(((s_vec * s_vec).sum().item() - v) / max(1.0, v * (v - 1.0)))


def _effective_rank(X: torch.Tensor) -> float:
    """Spectral entropy effective rank exp(H(lambda_norm)) of centered representation."""
    Xc = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(Xc, full_matrices=False)
    eigs = (S * S).clamp(min=1e-12)
    p = eigs / eigs.sum()
    ent = -(p * torch.log(p)).sum().item()
    return float(math.exp(ent))


def _apply_fallback(
    U_raw: torch.Tensor,
    V_raw: torch.Tensor,
    E_fb_u: torch.Tensor,
    E_fb_v: torch.Tensor,
    row_c: torch.Tensor,
    col_c: torch.Tensor,
    d_dim: int,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine SVD factors with random fallback without arbitrary constants."""
    if mode == "legacy_0.02":
        return U_raw + 0.02 * E_fb_u, V_raw + 0.02 * E_fb_v

    u_norms = U_raw.norm(dim=-1)
    v_norms = V_raw.norm(dim=-1)
    u_active = u_norms > 1e-8
    v_active = v_norms > 1e-8
    u_rms = float(u_norms[u_active].pow(2).mean().sqrt().item()) if u_active.any() else 1.0
    v_rms = float(v_norms[v_active].pow(2).mean().sqrt().item()) if v_active.any() else 1.0

    if mode == "zero_only":
        U_out = torch.where(u_active.unsqueeze(1), U_raw, u_rms * E_fb_u)
        V_out = torch.where(v_active.unsqueeze(1), V_raw, v_rms * E_fb_v)
        return U_out, V_out

    if mode == "floor_inv_d":
        # Theorem 31 finite-dimensional 1/d floor
        eta = 1.0 / float(d_dim)
        U_out = (1.0 - eta) * U_raw + eta * u_rms * E_fb_u
        V_out = (1.0 - eta) * V_raw + eta * v_rms * E_fb_v
        U_out = torch.where(u_active.unsqueeze(1), U_out, u_rms * E_fb_u)
        V_out = torch.where(v_active.unsqueeze(1), V_out, v_rms * E_fb_v)
        return U_out, V_out

    if mode == "eb_unit":
        # Theorems 6a, 6b, 9: unit-sphere prior alpha* = sigma^2 / d^2 ~= 1.0
        n0 = 1.0
    elif mode == "eb_sqrt_d":
        n0 = math.sqrt(float(d_dim))
    else:
        raise ValueError(f"Unknown fallback_mode: {mode}")

    wu = (row_c / (row_c + n0)).unsqueeze(1)
    wv = (col_c / (col_c + n0)).unsqueeze(1)
    wu = torch.where(u_active.unsqueeze(1), wu, torch.zeros_like(wu))
    wv = torch.where(v_active.unsqueeze(1), wv, torch.zeros_like(wv))
    U_out = wu * U_raw + (1.0 - wu) * u_rms * E_fb_u
    V_out = wv * V_raw + (1.0 - wv) * v_rms * E_fb_v
    return U_out, V_out


def _postprocess(X: torch.Tensor, mode: str) -> tuple[torch.Tensor, int]:
    """Post-process raw embeddings using Lean-derived centering / zero-HP ABTT. Returns (X_norm, n_pc_removed)."""
    V_sz, d_dim = X.shape
    if mode == "none":
        return F.normalize(X, dim=-1, eps=1e-12), 0

    if mode == "thm43_center":
        # Theorem 43: exact orthogonal centroid nullification
        Xc = X - X.mean(dim=0, keepdim=True)
        return F.normalize(Xc, dim=-1, eps=1e-12), 0

    if mode == "thm43_sph_fp":
        # Theorem 43 fixed-point on hypersphere until ||mean||^2 <= 1/V
        Xn = F.normalize(X - X.mean(dim=0, keepdim=True), dim=-1, eps=1e-12)
        target = 1.0 / float(V_sz)
        for _ in range(16):
            mu = Xn.mean(dim=0, keepdim=True)
            if float((mu * mu).sum().item()) <= target:
                break
            Xn = F.normalize(Xn - mu, dim=-1, eps=1e-12)
        return Xn, 0

    # Spectral ABTT modes (start with Theorem 43 centering)
    Xc = X - X.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    eigs = (S * S) / float(V_sz)
    floor_v = 1.0 / float(V_sz)  # Finite-sample random hypersphere floor 1/V

    if mode == "cantelli_abtt":
        # Theorem 33: Cantelli 3-sigma outlier check on eigenvalue bulk (lower half)
        bulk = eigs[d_dim // 2:]
        mu_b = float(bulk.mean().item())
        sd_b = float(bulk.std(unbiased=False).item())
        thresh = mu_b + 3.0 * sd_b
        k_rem = 0
        X_cur = Xc
        for j in range(d_dim // 4):
            if float(eigs[j].item()) <= thresh:
                break
            X_cur = X_cur - (X_cur @ Vh[j:j + 1].T) @ Vh[j:j + 1]
            k_rem += 1
        return F.normalize(X_cur, dim=-1, eps=1e-12), k_rem

    if mode == "mp_aniso_abtt":
        # Marchenko-Pastur spike (lambda_j > lambda_+) AND residual mean alignment > 1/V
        gamma = float(d_dim) / float(V_sz)
        mp_factor = (1.0 + math.sqrt(gamma)) ** 2
        bulk = eigs[d_dim // 2:]
        thresh = float(bulk.mean().item()) * mp_factor
        k_rem = 0
        X_cur = Xc
        for j in range(d_dim // 4):
            if float(eigs[j].item()) <= thresh:
                break
            mu_norm = F.normalize(X_cur, dim=-1, eps=1e-12).mean(dim=0)
            align_j = float((mu_norm @ Vh[j]).item()) ** 2
            if align_j <= floor_v:
                break
            X_cur = X_cur - (X_cur @ Vh[j:j + 1].T) @ Vh[j:j + 1]
            k_rem += 1
        return F.normalize(X_cur, dim=-1, eps=1e-12), k_rem

    if mode == "iso_v_abtt":
        # Remove top PCs until exact cosine anisotropy <= 1/V
        k_rem = 0
        X_cur = Xc
        for j in range(d_dim // 4):
            if abs(_cosine_anisotropy_exact(X_cur)) <= floor_v:
                break
            X_cur = X_cur - (X_cur @ Vh[j:j + 1].T) @ Vh[j:j + 1]
            k_rem += 1
        return F.normalize(X_cur, dim=-1, eps=1e-12), k_rem

    raise ValueError(f"Unknown postprocess mode: {mode}")


@torch.no_grad()
def factorize_sppmi_recipe(
    uk: torch.Tensor,
    uw: torch.Tensor,
    row_c: torch.Tensor,
    col_c: torch.Tensor,
    vocab_size: int,
    d_dim: int,
    device: torch.device,
    seed: int,
    *,
    shift_k: float = 2.0,          # Theorem 42: 1-bit cutoff
    cds: float = 0.75,             # Theorem 44: Zipfian variance stabilization
    eig_pow: float = 0.50,         # Theorem 41: symmetric energy isometry
    matrix_mode: str = "sppmi",    # sppmi | bhattacharyya_sqrt | mi_weighted | laplacian_norm | krein_signed | wiener_svd
    fallback_mode: str = "eb_unit",
    post_u: str = "thm43_center",
    post_v: str = "thm43_center",
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    g = torch.Generator(device=device).manual_seed(seed + 777)
    E_fb_u = F.normalize(torch.randn((vocab_size, d_dim), generator=g, device=device), dim=-1)
    E_fb_v = F.normalize(torch.randn((vocab_size, d_dim), generator=g, device=device), dim=-1)

    rows, cols = uk >> 16, uk & 0xFFFF
    col_smooth = col_c.clamp(min=1.0).pow(cds)
    tot_smooth = float(col_smooth.sum().item())
    pmi = torch.log((uw * tot_smooth) / (row_c[rows].clamp(min=1.0) * col_smooth[cols])) - math.log(shift_k)

    if matrix_mode == "krein_signed":
        # Theorem 30: keep > +1 bit and < -1 bit associations with lambda = 1/2
        pos = pmi.clamp(min=0.0)
        neg = (-pmi - 2.0 * math.log(max(1.0 + 1e-6, shift_k))).clamp(min=0.0)
        signed_v = pos - 0.5 * neg
        keep = signed_v != 0.0
        rows, cols, vals = rows[keep], cols[keep], signed_v[keep]
    else:
        keep = pmi > 0.0
        rows, cols, vals = rows[keep], cols[keep], pmi[keep]
        if matrix_mode == "bhattacharyya_sqrt":
            # Theorem 26: sublinear Hellinger / square-root compression of SPPMI
            vals = torch.sqrt(vals)
        elif matrix_mode == "mi_weighted":
            # Mutual-information density: sqrt(prob) * SPPMI
            p_ij = uw[keep] / max(1.0, float(uw.sum().item()))
            vals = torch.sqrt(p_ij) * vals
        elif matrix_mode == "laplacian_norm":
            # Symmetric degree normalization D_r^(-1/2) A D_c^(-1/2) on SPPMI
            dr_sp = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
            dc_sp = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
            dr_sp.index_add_(0, rows, vals)
            dc_sp.index_add_(0, cols, vals)
            vals = vals / (torch.sqrt(dr_sp[rows].clamp(min=1e-6)) * torch.sqrt(dc_sp[cols].clamp(min=1e-6)))

    nnz = int(vals.numel())
    if nnz == 0:
        return E_fb_u, E_fb_v, {"nnz": 0, "cov_pct": 0.0, "pc_u": 0, "pc_v": 0}

    frob_sq = float((vals * vals).sum().item())
    sp_row_deg = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
    sp_row_deg.index_add_(0, rows, torch.ones_like(vals))
    cov_pct = float((sp_row_deg > 0).float().mean().item() * 100.0)

    A_sp = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, size=(vocab_size, vocab_size), device=device).coalesce()
    A_t = torch.sparse_coo_tensor(torch.stack([cols, rows]), vals, size=(vocab_size, vocab_size), device=device).coalesce()

    # Derived randomized SVD parameters (Halko-Martinsson-Tropp):
    oversample = int(math.ceil(math.log2(vocab_size)))
    n_power = max(2, int(math.ceil(math.log(max(2, d_dim)))))

    Omega = torch.randn((vocab_size, d_dim + oversample), generator=g, device=device)
    Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Omega))
    for _ in range(n_power):
        Z, _ = torch.linalg.qr(torch.sparse.mm(A_t, Y))
        Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Z))
    Ub, S, Vh = torch.linalg.svd(torch.sparse.mm(A_t, Y).t(), full_matrices=False)

    s_top = S[:d_dim].clamp(min=1e-6)
    if matrix_mode == "wiener_svd":
        # Frobenius-residual Wiener / Empirical Bayes shrinkage (Theorems 9 & 25)
        tail_energy = max(0.0, frob_sq - float((s_top * s_top).sum().item()))
        sigma_tail_sq = tail_energy / float(max(1, vocab_size - d_dim))
        s_shrunk = torch.sqrt((s_top * s_top - sigma_tail_sq).clamp(min=1e-12))
        s_pow = s_shrunk.pow(eig_pow)
    else:
        s_pow = s_top.pow(eig_pow)

    U_svd = (Y @ Ub)[:, :d_dim] * s_pow.unsqueeze(0)
    V_svd = Vh[:d_dim, :].t() * s_pow.unsqueeze(0)

    U_fb, V_fb = _apply_fallback(U_svd, V_svd, E_fb_u, E_fb_v, row_c, col_c, d_dim, fallback_mode)
    U_sem, pc_u = _postprocess(U_fb, post_u)
    V_sem, pc_v = _postprocess(V_fb, post_v)
    return U_sem, V_sem, {"nnz": nnz, "cov_pct": cov_pct, "pc_u": pc_u, "pc_v": pc_v}


@torch.no_grad()
def _calibrate_dist_scales(
    E_base: torch.Tensor,
    W_t: torch.Tensor,
    b_tok: torch.Tensor,
    calib_batches,
    s_init: float,
    use_bf16: bool,
) -> tuple[float, float]:
    """Return (s_unit_var, s_opt) via leak-free empirical dot-product std & damped convex Newton."""
    # 1. Unit-variance logit scale s_std = 1 / std(dots)
    dot_sum = 0.0
    dot_sq_sum = 0.0
    n_el = 0
    bx0, _ = calib_batches[0]
    q0 = E_base[bx0].reshape(-1, E_base.shape[1])
    q0 = q0.bfloat16() if use_bf16 else q0.float()
    for st in range(0, q0.shape[0], 1024):
        d = (q0[st:min(q0.shape[0], st + 1024)] @ W_t).float()
        dot_sum += float(d.sum().item())
        dot_sq_sum += float((d * d).sum().item())
        n_el += d.numel()
    mu_d = dot_sum / max(1, n_el)
    var_d = max(1e-8, dot_sq_sum / max(1, n_el) - mu_d * mu_d)
    s_std = 1.0 / math.sqrt(var_d)

    def eval_nll_grad_hess(s_val: float, need_gh: bool = True):
        nll = 0.0
        grad_sum = 0.0
        hess_sum = 0.0
        n_tok = 0
        for bx, by in calib_batches:
            q_all = E_base[bx].reshape(-1, E_base.shape[1])
            yy_all = by.reshape(-1)
            q_all = q_all.bfloat16() if use_bf16 else q_all.float()
            N = yy_all.numel()
            for st in range(0, N, 1024):
                en = min(N, st + 1024)
                dots = (q_all[st:en] @ W_t).float()
                logits = s_val * dots + b_tok
                lse = torch.logsumexp(logits, dim=-1)
                dy = dots.gather(1, yy_all[st:en].unsqueeze(1)).squeeze(1)
                by_tok = b_tok[yy_all[st:en]]
                nll += float((lse - (s_val * dy + by_tok)).sum().item())
                if need_gh:
                    p = torch.exp(logits - lse.unsqueeze(1))
                    ed = (p * dots).sum(dim=-1)
                    ed2 = (p * dots * dots).sum(dim=-1)
                    grad_sum += float((ed - dy).sum().item())
                    hess_sum += float((ed2 - ed * ed).clamp(min=0.0).sum().item())
                n_tok += (en - st)
        return nll / max(1, n_tok), grad_sum / max(1, n_tok), hess_sum / max(1, n_tok)

    # 2. Damped convex Newton starting from s_std
    s = max(0.25, min(64.0, s_std))
    cur_nll, g, h = eval_nll_grad_hess(s, need_gh=True)
    for _ in range(6):
        if h < 1e-8:
            break
        raw_step = g / h
        if abs(raw_step) < 1e-3:
            break
        alpha = 1.0
        accepted = False
        for _ in range(5):
            cand = max(0.25, min(64.0, s - alpha * raw_step))
            cand_nll, _, _ = eval_nll_grad_hess(cand, need_gh=False)
            if cand_nll <= cur_nll:
                s, cur_nll = cand, cand_nll
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        cur_nll, g, h = eval_nll_grad_hess(s, need_gh=True)

    return s_std, s


@torch.no_grad()
def score_basis(
    U_sem: torch.Tensor,
    V_sem: torch.Tensor,
    train_probe,
    val_probe,
    vocab_size: int,
    device: torch.device,
    seed: int,
):
    """Parameter-free screening aligned 1:1 with NonBPLM."""
    d_dim = U_sem.shape[1]
    use_bf16 = device.type == "cuda"
    g = torch.Generator(device=device).manual_seed(seed)
    E_rand = F.normalize(torch.randn((vocab_size, d_dim), generator=g, device=device), dim=-1)

    # Exact NonBPLM.E_base formula (Theorem 31 finite-dimensional floor)
    eta_d = 1.0 / math.sqrt(float(d_dim))
    E_base = F.normalize(math.sqrt(1.0 - eta_d) * U_sem + math.sqrt(eta_d) * E_rand, dim=-1)

    _, wcls, _ = kmeans_v11(
        U_sem, k=256, sub_n=min(16384, vocab_size), metric="spherical",
        polish_steps=3, return_assign=True, half_x=use_bf16, use_graph=use_bf16,
    )
    wcls = wcls.long()

    uni_cnt = torch.full((vocab_size,), 0.5, device=device)
    wcb_cnt = torch.zeros((256, vocab_size), device=device)
    for bx, by in train_probe:
        uni_cnt.index_add_(0, by.reshape(-1), torch.ones(by.numel(), device=device))
        wcb_cnt.index_put_((wcls[bx].reshape(-1), by.reshape(-1)), torch.ones(by.numel(), device=device), accumulate=True)

    uni_p = uni_cnt / uni_cnt.sum()
    b_tok = torch.log(uni_p.clamp(min=1e-9))
    b_tok = (b_tok - b_tok.mean()).float()

    # Theorem 9: Empirical Bayes prior precision alpha*
    alpha_wcls = empirical_dirichlet_precision(wcb_cnt, uni_p)
    wcb_p = wcb_cnt + alpha_wcls * uni_p.unsqueeze(0)
    wcb_p = wcb_p / wcb_p.sum(dim=-1, keepdim=True)

    W_t = (V_sem.bfloat16() if use_bf16 else V_sem.float()).T.contiguous()

    s_model = math.sqrt(float(d_dim))
    s_std, s_opt = _calibrate_dist_scales(E_base, W_t, b_tok, train_probe[:16], s_model, use_bf16)

    nll_model = 0.0
    nll_std = 0.0
    nll_opt = 0.0
    wcb_nll = 0.0
    tot = 0
    for vx, vy in val_probe:
        q_all = E_base[vx].reshape(-1, d_dim)
        q_all = q_all.bfloat16() if use_bf16 else q_all.float()
        yy = vy.reshape(-1)
        wcb_nll += float(-torch.log(wcb_p[wcls[vx].reshape(-1), yy].clamp(min=1e-9)).sum().item())
        N = yy.numel()
        for st in range(0, N, 1024):
            en = min(N, st + 1024)
            dots = (q_all[st:en] @ W_t).float()
            yy_c = yy[st:en].unsqueeze(1)
            nll_model += float(-F.log_softmax(s_model * dots + b_tok, dim=-1).gather(1, yy_c).squeeze(1).sum().item())
            nll_std += float(-F.log_softmax(s_std * dots + b_tok, dim=-1).gather(1, yy_c).squeeze(1).sum().item())
            nll_opt += float(-F.log_softmax(s_opt * dots + b_tok, dim=-1).gather(1, yy_c).squeeze(1).sum().item())
        tot += N

    return {
        "dist_ce_sqrt": nll_model / tot,
        "dist_ce_std": nll_std / tot,
        "dist_ce_opt": nll_opt / tot,
        "s_std": s_std,
        "s_opt": s_opt,
        "wcls_ce": wcb_nll / tot,
        "aniso_u": _cosine_anisotropy_exact(U_sem),
        "aniso_v": _cosine_anisotropy_exact(V_sem),
        "eff_rank": _effective_rank(U_sem),
    }


def main():
    ap = argparse.ArgumentParser(description="Test Lean-derived hyperparameter-free SPPMI basis generators")
    ap.add_argument("--dataset", type=str, default="openwebtext")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--d-dim", type=int, default=128)
    ap.add_argument("--n-batches", type=int, default=4096)
    ap.add_argument("--out-path", type=str, default="data/SPPMI/sppmi_best.pt")
    ap.add_argument("--rank-by", choices=("opt", "std", "sqrt"), default="opt")
    ap.add_argument("--save-best", action="store_true", default=True)
    ap.add_argument("--no-save", action="store_false", dest="save_best")
    args = ap.parse_args()

    dev = torch.device(args.device)
    _, vocab_size = utils.get_meta(args.dataset, always_byte=False)
    get_batch_64 = utils.get_get_batch(64, 64, args.dataset, args.device)
    get_batch_512 = utils.get_get_batch(512, 16, args.dataset, args.device)

    utils.seed_all(args.seed + 10)
    train_probe = [get_batch_64("train", 64) for _ in range(256)]
    utils.seed_all(args.seed)
    val_probe = [get_batch_512("val", 512) for _ in range(8)]

    max_off = max(4, int(math.ceil(math.log2(args.d_dim))))
    print(f"[1] Collecting {args.n_batches}-batch co-occurrence (derived max_off={max_off} = ceil(log2({args.d_dim})))...")
    acc_k, acc_c = collect_per_offset_cooc(get_batch_64, dev, args.n_batches, max_off, args.seed)

    w_harm_4 = {o: 1.0 / o for o in range(1, 5)}
    w_harm_d = {o: 1.0 / o for o in range(1, max_off + 1)}
    w_dyad_d = {o: 0.5 ** (o - 1) for o in range(1, max_off + 1)}  # Theorem 17 & 34

    cooc_views = {
        "harm4":     build_weighted_cooc(acc_k, acc_c, w_harm_4, vocab_size, dev, symmetrize=False),
        "harm_d":    build_weighted_cooc(acc_k, acc_c, w_harm_d, vocab_size, dev, symmetrize=False),
        "dyad_d":    build_weighted_cooc(acc_k, acc_c, w_dyad_d, vocab_size, dev, symmetrize=False),
        "dyad_sym":  build_weighted_cooc(acc_k, acc_c, w_dyad_d, vocab_size, dev, symmetrize=True),
    }
    del acc_k, acc_c
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    s_hat_dyad = estimate_zipf_exponent(cooc_views["dyad_d"][3])
    cds_emp_dyad = min(0.75, 0.75 / max(1.0, s_hat_dyad))
    print(f"    Empirical Zipf exponent: dyad_d s_hat={s_hat_dyad:.3f} -> cds={cds_emp_dyad:.3f}")

    recipes = [
        # --- Legacy baseline ---
        ("ref_old_levy",              "harm4",    dict(shift_k=1.5, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="legacy_0.02", post_u="none",           post_v="none")),
        # --- Group A: Exact Lean Theorems 41-44 with N0=1 EB vs 1/d vs zero_only ---
        ("lean_exact_h4_eb1",         "harm4",    dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="eb_unit",     post_u="thm43_center",   post_v="thm43_center")),
        ("lean_exact_hd_eb1",         "harm_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="eb_unit",     post_u="thm43_center",   post_v="thm43_center")),
        ("lean_dyadic_eb1",           "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="eb_unit",     post_u="thm43_center",   post_v="thm43_center")),
        ("lean_dyadic_eb_sqrtd",      "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="eb_sqrt_d",   post_u="thm43_center",   post_v="thm43_center")),
        ("lean_dyadic_inv_d",         "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="thm43_center",   post_v="thm43_center")),
        ("lean_dyadic_zero_only",     "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="zero_only",   post_u="thm43_center",   post_v="thm43_center")),
        # --- Group B: Zero-HP ABTT & Spherical Centering (Thms 43, 33, 31) ---
        ("lean_dyad_sph_fp",          "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="thm43_sph_fp",   post_v="thm43_sph_fp")),
        ("lean_dyad_cantelli",        "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_dyad_mp_aniso",        "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="mp_aniso_abtt",  post_v="mp_aniso_abtt")),
        ("lean_dyad_iso_v",           "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="iso_v_abtt",     post_v="iso_v_abtt")),
        # --- Group C: Shift, Spectral Power & Kernel Variants ---
        ("lean_ppmi_k1_cant",         "dyad_d",   dict(shift_k=1.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_whitened_p0",          "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.00, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_emp_zipf_cds",         "dyad_d",   dict(shift_k=2.0, cds=cds_emp_dyad, eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_bhattacharyya_sqrt",   "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="bhattacharyya_sqrt", fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_mi_weighted",          "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="mi_weighted",        fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_laplacian_cds1",       "dyad_d",   dict(shift_k=2.0, cds=1.00,         eig_pow=0.50, matrix_mode="laplacian_norm",     fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_wiener_svd",           "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="wiener_svd",         fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_krein_signed",         "dyad_d",   dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="krein_signed",       fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
        ("lean_dyadic_sym",           "dyad_sym", dict(shift_k=2.0, cds=0.75,         eig_pow=0.50, matrix_mode="sppmi",              fallback_mode="floor_inv_d", post_u="cantelli_abtt",  post_v="cantelli_abtt")),
    ]

    print(f"\n[2] Screening {len(recipes)} SPPMI recipes (rank_by={args.rank_by}, s_model=√{args.d_dim}={math.sqrt(args.d_dim):.2f}):")
    hdr = (
        f"{'Recipe':<24} | {'nnz':>9} | {'pc':>5} | {'dist(√d)':>8} | {'dist(std)':>9} | {'s_std':>5} | "
        f"{'dist(s*)':>8} | {'s*':>5} | {'wcls_CE':>7} | {'anisoU':>7} | {'rank':>5}"
    )
    print(hdr)
    print("-" * len(hdr))

    dist_key = {"opt": "dist_ce_opt", "std": "dist_ce_std", "sqrt": "dist_ce_sqrt"}[args.rank_by]
    best_score = 1e9
    best_pack = None
    best_by_sqrt = (1e9, None)

    for name, view_nm, kw in recipes:
        uk, uw, row_c, col_c = cooc_views[view_nm]
        U_sem, V_sem, info = factorize_sppmi_recipe(
            uk, uw, row_c, col_c, vocab_size, args.d_dim, dev, args.seed, **kw
        )
        sc = score_basis(U_sem, V_sem, train_probe, val_probe, vocab_size, dev, args.seed)
        pc_str = f"{info['pc_u']}/{info['pc_v']}"
        print(
            f"{name:<24} | {info['nnz']:9,} | {pc_str:>5} | {sc['dist_ce_sqrt']:8.4f} | "
            f"{sc['dist_ce_std']:9.4f} | {sc['s_std']:5.2f} | {sc['dist_ce_opt']:8.4f} | "
            f"{sc['s_opt']:5.2f} | {sc['wcls_ce']:7.4f} | {sc['aniso_u']:7.4f} | {sc['eff_rank']:5.1f}"
        )
        combo = sc[dist_key] + sc["wcls_ce"]
        if combo < best_score:
            best_score = combo
            best_pack = (name, view_nm, U_sem, V_sem, kw, sc, info)
        combo_sq = sc["dist_ce_sqrt"] + sc["wcls_ce"]
        if combo_sq < best_by_sqrt[0]:
            best_by_sqrt = (combo_sq, name)

    print(f"\nBest under √d (zero-config NonBP): {best_by_sqrt[1]} (combo={best_by_sqrt[0]:.4f})")
    if args.save_best and best_pack is not None:
        os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
        name, view_nm, U_best, V_best, kw, sc, info = best_pack
        torch.save({
            "U_sem": U_best.cpu(),
            "V_sem": V_best.cpu(),
            "meta": {
                "dataset": args.dataset,
                "vocab_size": int(vocab_size),
                "d_dim": int(args.d_dim),
                "n_batches": int(args.n_batches),
                "recipe": str(name),
                "cooc_view": str(view_nm),
                "best_dist_scale": float(sc["s_opt"]),
                "unit_var_scale": float(sc["s_std"]),
                "sqrt_d_scale": float(math.sqrt(args.d_dim)),
                "pc_removed_u": int(info["pc_u"]),
                "pc_removed_v": int(info["pc_v"]),
                **{k: (float(v) if isinstance(v, float) else str(v)) for k, v in kw.items()},
            },
        }, args.out_path)
        print(
            f"Saved best ({args.rank_by}) SPPMI ({name}, view={view_nm}) -> {args.out_path} | "
            f"dist_CE(s*)={sc['dist_ce_opt']:.4f}, dist_CE(std)={sc['dist_ce_std']:.4f}, "
            f"wcls_CE={sc['wcls_ce']:.4f}, s*={sc['s_opt']:.2f}"
        )


if __name__ == "__main__":
    main()