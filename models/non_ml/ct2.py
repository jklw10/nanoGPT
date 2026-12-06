import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
import models.non_ml.triton_utils as tu
from models.non_ml.cluster_test import load_real_sc_dataset, eval_metrics  # or paste loader


def _finish_kde_from_pos(
    raw_pos, edge_idx, w_ie, isB_ie, E, num_bins, dist2, bw_scale,
    min_valley_w, valley_rel_thresh, agree_thresh, w_e, std_bins, cnt_e, v_norm,
    drop_oob: bool = True,
):
    dev = raw_pos.device
    max_bin = float(num_bins - 1)
    if drop_oob:
        in_bounds = (raw_pos >= 0.0) & (raw_pos <= max_bin)
        w_use = torch.where(in_bounds, w_ie, 0.0)
    else:
        w_use = w_ie

    pos = torch.clamp(raw_pos, 0.0, max_bin - 1e-4)
    b0 = pos.long()
    b1 = torch.clamp(b0 + 1, max=num_bins - 1)
    frac = pos - b0.float()
    w0, w1 = w_use * (1.0 - frac), w_use * frac

    hist_A = torch.zeros(E * num_bins, device=dev).scatter_add_(
        0, edge_idx * num_bins + b0, w0 * (1.0 - isB_ie)
    ).scatter_add_(0, edge_idx * num_bins + b1, w1 * (1.0 - isB_ie)).view(E, num_bins)

    hist_B = torch.zeros(E * num_bins, device=dev).scatter_add_(
        0, edge_idx * num_bins + b0, w0 * isB_ie
    ).scatter_add_(0, edge_idx * num_bins + b1, w1 * isB_ie).view(E, num_bins)

    h_bins = torch.clamp(bw_scale * std_bins * (0.5 * cnt_e).clamp(min=2.0).pow(-0.2), min=0.75)
    K_kernel = torch.exp(-0.5 * dist2.unsqueeze(0) / (h_bins * h_bins).view(E, 1, 1))
    K_kernel /= K_kernel.sum(dim=1, keepdim=True).clamp(min=1e-6)
    dens_ab = torch.bmm(K_kernel, torch.stack([hist_A, hist_B], dim=2))

    p_A = dens_ab[:, :, 0] / dens_ab[:, :, 0].sum(dim=1, keepdim=True).clamp(min=1e-6)
    p_B = dens_ab[:, :, 1] / dens_ab[:, :, 1].sum(dim=1, keepdim=True).clamp(min=1e-6)

    peak_A = torch.minimum(torch.cummax(p_A, 1).values, torch.cummax(p_A.flip(1), 1).values.flip(1))
    peak_B = torch.minimum(torch.cummax(p_B, 1).values, torch.cummax(p_B.flip(1), 1).values.flip(1))
    drop_A = (peak_A - p_A).clamp(min=0.0)
    drop_B = (peak_B - p_B).clamp(min=0.0)

    rel_drop = torch.minimum(drop_A / peak_A.clamp(min=1e-9), drop_B / peak_B.clamp(min=1e-9))
    abs_drop = torch.minimum(drop_A, drop_B)
    global_drop = abs_drop / torch.minimum(p_A.max(1).values, p_B.max(1).values).clamp(min=1e-9).unsqueeze(1)
    mA, mB = torch.cumsum(p_A, 1) - 0.5 * p_A, torch.cumsum(p_B, 1) - 0.5 * p_B
    min_side_w = torch.minimum(torch.minimum(mA, 1.0 - mA), torch.minimum(mB, 1.0 - mB)).clamp(min=0.0) * w_e.unsqueeze(1)
    valid_bin = (
        (min_side_w >= min_valley_w)
        & (rel_drop >= torch.clamp(1.20 / torch.sqrt(min_side_w.clamp(min=1.0)), min=valley_rel_thresh))
        & (global_drop >= 0.015)
    )

    cdf = torch.cumsum(0.5 * (p_A + p_B), 1).clamp(0.0, 1.0)
    best_score = torch.where(valid_bin, abs_drop * torch.sqrt((4.0 * cdf * (1.0 - cdf)).clamp(min=0.0)), -1.0).max(1).values
    df_A, df_B = p_A[:, 1:] - p_A[:, :-1], p_B[:, 1:] - p_B[:, :-1]
    agree = (df_A * df_B).sum(1) / ((df_A.norm(dim=1) * df_B.norm(dim=1)) + 1e-8)
    return (best_score > 0.0) & (agree > agree_thresh) & (w_e >= 2.0 * min_valley_w), v_norm


def _edge_setup(X_work, assign, w_pt, is_B, M, a_ids, b_ids):
    dev = X_work.device
    m, E = M.shape[0], a_ids.numel()
    diff = M[b_ids] - M[a_ids]
    v_norm = diff.norm(dim=1)
    v_cent = diff / v_norm.clamp(min=1e-9).unsqueeze(1)
    P_all = X_work @ v_cent.T

    inc = torch.zeros((m, E), device=dev, dtype=torch.bool)
    e_ar = torch.arange(E, device=dev)
    inc[a_ids, e_ar] = True
    inc[b_ids, e_ar] = True
    pt_idx, edge_idx = torch.nonzero(inc[assign], as_tuple=True)
    if pt_idx.numel() == 0:
        return None, v_norm
    proj_ie, w_ie, isB_ie = P_all[pt_idx, edge_idx], w_pt[pt_idx], is_B[pt_idx]
    w_e = torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_ie)
    w_e_safe = w_e.clamp(min=1e-6)
    cnt_e = torch.bincount(edge_idx, minlength=E).float()
    mu_e = torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_ie * proj_ie) / w_e_safe
    var_e = torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_ie * (proj_ie - mu_e[edge_idx]).square()) / w_e_safe
    std_e = torch.sqrt(var_e.clamp(min=1e-12))

    # Centroid projections & 2-pass outlier-trimmed intra-cluster std
    p_a = (M[a_ids] * v_cent).sum(dim=1)
    p_b = (M[b_ids] * v_cent).sum(dim=1)
    p_own = (M[assign[pt_idx]] * v_cent[edge_idx]).sum(dim=1)
    res = proj_ie - p_own
    s0 = torch.sqrt((torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_ie * res.square()) / w_e_safe).clamp(min=1e-12))
    in_c = (w_ie >= 0.5) & (res.abs() <= 3.5 * s0[edge_idx])
    w_c = torch.where(in_c, w_ie, 0.0)
    wc_sum = torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_c).clamp(min=1e-6)
    std_intra = torch.sqrt((torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_c * res.square()) / wc_sum).clamp(min=1e-12))
    std_intra = torch.where(wc_sum > 1.0, std_intra, s0)

    return (pt_idx, edge_idx, proj_ie, w_ie, isB_ie, w_e, cnt_e, mu_e, std_e, p_a, p_b, std_intra, E, v_norm), v_norm

@torch.no_grad()
def eval_edge_softsign_noclamp(
    X_work, assign, w_pt, is_B, M, a_ids, b_ids,
    num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh,
):
    dev = X_work.device
    m, E = M.shape[0], a_ids.numel()
    diff = M[b_ids] - M[a_ids]
    v_norm = diff.norm(dim=1)
    v_cent = diff / (v_norm + 1e-9).unsqueeze(1)
    P_all = X_work @ v_cent.T

    inc = torch.zeros((m, E), device=dev, dtype=torch.bool)
    e_ar = torch.arange(E, device=dev)
    inc[a_ids, e_ar] = True
    inc[b_ids, e_ar] = True
    pt_idx, edge_idx = torch.nonzero(inc[assign], as_tuple=True)
    if pt_idx.numel() == 0:
        return torch.zeros(E, device=dev, dtype=torch.bool), v_norm

    proj_ie, w_ie, isB_ie = P_all[pt_idx, edge_idx], w_pt[pt_idx], is_B[pt_idx]
    w_e = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(0, edge_idx, w_ie)
    w_e_safe = w_e + 1e-6
    cnt_e = torch.bincount(edge_idx, minlength=E).float()

    mu_e = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(0, edge_idx, w_ie * proj_ie) / w_e_safe
    var_e = torch.zeros(E, device=dev, dtype=torch.float32).scatter_add_(
        0, edge_idx, w_ie * (proj_ie - mu_e[edge_idx]).square()
    ) / w_e_safe

    # Zero-clamp 1D softsign projection strictly inside (0, num_bins - 1)
    dp = proj_ie - mu_e[edge_idx]
    s = 3.5 * torch.sqrt(var_e[edge_idx] + 1e-10)
    y = (1.0 - 1e-5) * dp / (torch.sqrt(dp * dp + 0.05 * s * s) + s)

    max_bin = float(num_bins - 1)
    pos = 0.5 * (y + 1.0) * max_bin
    b0 = pos.long()
    b1 = b0 + 1
    frac = pos - b0.float()

    w0, w1 = w_ie * (1.0 - frac), w_ie * frac
    flat_0, flat_1 = edge_idx * num_bins + b0, edge_idx * num_bins + b1

    hist_A = torch.zeros(E * num_bins, device=dev, dtype=torch.float32).scatter_add_(
        0, flat_0, w0 * (1.0 - isB_ie)
    ).scatter_add_(0, flat_1, w1 * (1.0 - isB_ie)).view(E, num_bins)

    hist_B = torch.zeros(E * num_bins, device=dev, dtype=torch.float32).scatter_add_(
        0, flat_0, w0 * isB_ie
    ).scatter_add_(0, flat_1, w1 * isB_ie).view(E, num_bins)

    std_bins = max(1.0, (0.8173 / 7.0) * max_bin)
    h_bins = torch.clamp(bw_scale * std_bins * (0.5 * cnt_e).clamp(min=2.0).pow(-0.2), min=0.75)
    K_kernel = torch.exp(-0.5 * dist2.unsqueeze(0) / (h_bins * h_bins).view(E, 1, 1))
    K_kernel = K_kernel / (K_kernel.sum(dim=1, keepdim=True) + 1e-6)
    dens_ab = torch.bmm(K_kernel, torch.stack([hist_A, hist_B], dim=2))

    p_A = dens_ab[:, :, 0] / (dens_ab[:, :, 0].sum(dim=1, keepdim=True) + 1e-6)
    p_B = dens_ab[:, :, 1] / (dens_ab[:, :, 1].sum(dim=1, keepdim=True) + 1e-6)

    peak_A = torch.minimum(torch.cummax(p_A, 1).values, torch.cummax(p_A.flip(1), 1).values.flip(1))
    peak_B = torch.minimum(torch.cummax(p_B, 1).values, torch.cummax(p_B.flip(1), 1).values.flip(1))
    drop_A = (peak_A - p_A).clamp(min=0.0)
    drop_B = (peak_B - p_B).clamp(min=0.0)

    rel_drop = torch.minimum(drop_A / peak_A.clamp(min=1e-9), drop_B / peak_B.clamp(min=1e-9))
    abs_drop = torch.minimum(drop_A, drop_B)
    global_drop = abs_drop / torch.minimum(p_A.max(1).values, p_B.max(1).values).clamp(min=1e-9).unsqueeze(1)
    mA, mB = torch.cumsum(p_A, 1) - 0.5 * p_A, torch.cumsum(p_B, 1) - 0.5 * p_B
    min_side_w = torch.minimum(torch.minimum(mA, 1.0 - mA), torch.minimum(mB, 1.0 - mB)).clamp(min=0.0) * w_e.unsqueeze(1)
    valid_bin = (
        (min_side_w >= min_valley_w)
        & (rel_drop >= torch.clamp(1.20 / torch.sqrt(min_side_w.clamp(min=1.0)), min=valley_rel_thresh))
        & (global_drop >= 0.015)
    )

    cdf = torch.cumsum(0.5 * (p_A + p_B), 1).clamp(0.0, 1.0)
    best_score = torch.where(valid_bin, abs_drop * torch.sqrt((4.0 * cdf * (1.0 - cdf)).clamp(min=0.0)), -1.0).max(1).values
    df_A, df_B = p_A[:, 1:] - p_A[:, :-1], p_B[:, 1:] - p_B[:, :-1]
    agree = (df_A * df_B).sum(1) / ((df_A.norm(dim=1) * df_B.norm(dim=1)) + 1e-8)
    return (best_score > 0.0) & (agree > agree_thresh) & (w_e >= 2.0 * min_valley_w), v_norm


def make_edge_variant(mode: str):
    @torch.no_grad()
    def _fn(X_work, assign, w_pt, is_B, M, a_ids, b_ids, num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh):
        prep, v_norm = _edge_setup(X_work, assign, w_pt, is_B, M, a_ids, b_ids)
        if prep is None:
            return torch.zeros(a_ids.numel(), device=X_work.device, dtype=torch.bool), v_norm
        _, edge_idx, proj_ie, w_ie, isB_ie, w_e, cnt_e, mu_e, std_e, p_a, p_b, std_intra, E, v_norm = prep
        max_bin = float(num_bins - 1)

        if mode == "1_OLD_clamp3p5":
            half = torch.clamp(3.5 * std_e, min=1e-4)
            lo_e, hi_e = mu_e - half, mu_e + half
            span_e = hi_e - lo_e
            raw_pos = (proj_ie - lo_e[edge_idx]) / span_e[edge_idx] * max_bin
            std_bins = torch.clamp((std_e / span_e) * max_bin, min=1.0)
            return _finish_kde_from_pos(raw_pos, edge_idx, w_ie, isB_ie, E, num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh, w_e, std_bins, cnt_e, v_norm, drop_oob=False)

        if mode == "3_SOFTCLIP_3p5":
            half = torch.clamp(3.5 * std_e, min=1e-4)
            lo_e, hi_e = mu_e - half, mu_e + half
            span_e = hi_e - lo_e
            t = (proj_ie - lo_e[edge_idx]) / span_e[edge_idx]
            t_sc = t - F.softplus(t - 1.0, beta=8.0) + F.softplus(-t, beta=8.0)
            raw_pos = t_sc * max_bin
            std_bins = torch.clamp((std_e / span_e) * max_bin, min=1.0)
            return _finish_kde_from_pos(raw_pos, edge_idx, w_ie, isB_ie, E, num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh, w_e, std_bins, cnt_e, v_norm, drop_oob=False)

        # Centroid-anchored core bounds
        lo_c = torch.minimum(p_a, p_b) - 3.5 * std_intra
        hi_c = torch.maximum(p_a, p_b) + 3.5 * std_intra
        span_c = torch.clamp(hi_c - lo_c, min=2e-4)

        if mode == "4_CENTROID_ANCHOR_drop":
            raw_pos = (proj_ie - lo_c[edge_idx]) / span_c[edge_idx] * max_bin
            std_bins = torch.clamp((std_intra / span_c) * max_bin, min=1.0)
            return _finish_kde_from_pos(raw_pos, edge_idx, w_ie, isB_ie, E, num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh, w_e, std_bins, cnt_e, v_norm, drop_oob=True)

        if mode == "5_SOFTPLUS_LOG_TAIL":
            # Core [lo_c, hi_c] maps linearly to [0.12, 0.88]; tails compress logarithmically via softplus
            t = (proj_ie - lo_c[edge_idx]) / span_c[edge_idx]
            s_edge = std_intra[edge_idx]
            ex_hi = (proj_ie - hi_c[edge_idx]) / s_edge
            ex_lo = (lo_c[edge_idx] - proj_ie) / s_edge
            scale_tail = 0.12 / math.log1p(18.0)
            tail_hi = scale_tail * torch.log1p(F.softplus(ex_hi, beta=4.0))
            tail_lo = scale_tail * torch.log1p(F.softplus(ex_lo, beta=4.0))
            u = 0.12 + 0.76 * t.clamp(0.0, 1.0) + torch.where(ex_hi > 0.0, tail_hi, 0.0) - torch.where(ex_lo > 0.0, tail_lo, 0.0)
            # Drop only extreme >18 sigma outliers beyond centroid bounds
            in_b = (ex_hi <= 18.0) & (ex_lo <= 18.0)
            raw_pos = torch.where(in_b, u * max_bin, -1.0)
            std_bins = torch.clamp((std_intra / span_c) * (0.76 * max_bin), min=1.0)
            return _finish_kde_from_pos(raw_pos, edge_idx, w_ie, isB_ie, E, num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh, w_e, std_bins, cnt_e, v_norm, drop_oob=True)
        if mode == "6_SOFTSIGN_3p5":
            z = (proj_ie - mu_e[edge_idx]) / torch.clamp(3.5 * std_e[edge_idx], min=1e-4)
            y = z / (torch.sqrt(z * z + 0.05) + 1.0)
            raw_pos = 0.5 * (y + 1.0) * max_bin
            std_bins = torch.full((E,), max(1.0, (0.817 / 7.0) * max_bin), device=X_work.device)
            return _finish_kde_from_pos(raw_pos, edge_idx, w_ie, isB_ie, E, num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh, w_e, std_bins, cnt_e, v_norm, drop_oob=False)
        if mode == "7_SOFTSIGN_NC":
            z = (proj_ie - mu_e[edge_idx]) / torch.clamp(3.5 * std_e[edge_idx], min=1e-4)
            y = z / (torch.sqrt(z * z + 0.05) + 1.0)
            raw_pos = 0.5 * (y + 1.0) * max_bin
            std_bins = torch.full((E,), max(1.0, (0.817 / 7.0) * max_bin), device=X_work.device)
            return _finish_kde_from_pos(raw_pos, edge_idx, w_ie, isB_ie, E, num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh, w_e, std_bins, cnt_e, v_norm, drop_oob=False)
    return _fn


@torch.no_grad()
def run_kfinder_real(X_gpu, y_true_np, rare_ids, metric: str):
    t0 = time.perf_counter()
    X_w, x_sq, is_B, _, eff_scale = tu.prepare_workspace(X_gpu, sub_n=16384, metric=metric, deterministic=True)
    C_sp, _ = tu.divisive_kde_loop(
        X_w, x_sq, is_B, k_limit=64, metric=metric,
        bw_scale=0.85, min_child_w=12.0, valley_rel_thresh=0.08, agree_thresh=0.30,
        num_probes=2, probe_mode="deterministic",
    )
    C_mg = tu.merge_unimodal_pairs(
        X_w, x_sq, is_B, C_sp, bw_scale=0.85, min_valley_w=6.0,
        valley_rel_thresh=0.08, agree_thresh=0.30, metric=metric, min_keep_w=3.0,
    )
    if metric == "spherical":
        X_all = F.normalize(X_gpu, p=2, dim=-1).contiguous()
        x_all_sq = torch.ones(X_all.shape[0], device=X_gpu.device, dtype=torch.float32)
    elif metric == "poincare":
        X_all, _ = tu.to_softsign_ball(X_gpu, ball_scale=eff_scale)
        x_all_sq = X_all.square().sum(dim=1)
    else:
        X_all = X_gpu
        x_all_sq = X_all.square().sum(dim=1)
    _, _, _, a_end, _ = tu.lloyd_refine(X_all, x_all_sq, C_mg, steps=5, metric=metric, return_assign=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    ari, nmi, f1, rr = eval_metrics(y_true_np, a_end.cpu().numpy(), rare_ids)
    return ms, C_sp.shape[0], C_mg.shape[0], ari, nmi, f1, rr


@torch.no_grad()
def run_kvars_task7_outliers(seed=42, dev="cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)
    n_core = int(0.95 * 16384)
    n_out = 16384 - n_core
    centers = torch.randn((16, 128), generator=g, device=dev) * 3.0
    y_core = torch.arange(n_core, device=dev) % 16
    X_core = centers[y_core] + torch.randn((n_core, 128), generator=g, device=dev)
    X_out = torch.randn((n_out, 128), generator=g, device=dev) * 25.0
    X = torch.cat([X_core, X_out], dim=0)
    y = torch.cat([y_core, torch.full((n_out,), -1, device=dev, dtype=torch.int64)])

    t0 = time.perf_counter()
    X_w, _, is_B, _, _ = tu.prepare_workspace(X, sub_n=16384, metric="euclidean", deterministic=True)
    X_c = X_w - X_w.mean(dim=0, keepdim=True)
    x_c_sq = X_c.square().sum(dim=1)
    C0, _ = tu.divisive_kde_loop(X_c, x_c_sq, is_B, k_limit=32, metric="euclidean", force_to_k=True, min_child_w=8.0, num_probes=1)
    a0, w0, _ = tu.assign_and_weights(X_c, x_c_sq, C0, None, metric="euclidean", compute_dist2=False)
    _, _, _, _, _, _, _, w_sum, _, M, V_diag = tu.sort_and_cluster_stats(X_c, a0, w0, None, C0.shape[0], C_fallback=C0, compute_var=True)
    cw = w_sum / w_sum.sum().clamp(min=1e-9)
    M, V_diag, cw, _, r1 = tu.lloyd_refine(X_c, x_c_sq, M, steps=10, min_child_w=8.0, V_diag=V_diag, cluster_w=cw, use_rank1=True)
    M, V_diag, cw, r1 = tu.merge_colliding_gaussians(X_c, x_c_sq, M, V_diag, cw, collide_drop_thresh=0.11, em_steps_per_round=1, min_child_w=8.0, rank1=r1)
    M, V_diag, cw, a_end, _ = tu.lloyd_refine(X_c, x_c_sq, M, steps=5, min_child_w=8.0, V_diag=V_diag, cluster_w=cw, rank1=r1, use_rank1=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    ari = adjusted_rand_score(y[:n_core].cpu().numpy(), a_end[:n_core].cpu().numpy())
    return ms, M.shape[0], ari


def main():
    X_pan, y_pan, rare_pan = load_real_sc_dataset("pancreas", Path("data"), pca_dim=64, n_hvg=2000)
    X_imm, y_imm, rare_imm = load_real_sc_dataset("immune", Path("data"), pca_dim=64, n_hvg=2000)
    X_pan_g, X_imm_g = torch.from_numpy(X_pan).cuda(), torch.from_numpy(X_imm).cuda()

    orig_edge = tu._eval_edge_valleys_cent
    edge_modes = {
        "1_OLD_clamp3p5":        make_edge_variant("1_OLD_clamp3p5"),
        "2_NEW_18sigma_drop":    orig_edge,
        "3_SOFTCLIP_3p5":        make_edge_variant("3_SOFTCLIP_3p5"),
        "4_CENTROID_ANCHOR_drop": make_edge_variant("4_CENTROID_ANCHOR_drop"),
        "5_SOFTPLUS_LOG_TAIL":   make_edge_variant("5_SOFTPLUS_LOG_TAIL"),
        "6_SOFTSIGN_3p5":   make_edge_variant("6_SOFTSIGN_3p5"),
        "7_SOFTSIGN_NC":   eval_edge_softsign_noclamp,
    }

    try:
        for cname, X_g, y_np, rare_ids, metric in [
            ("Pancreas (spherical)", X_pan_g, y_pan, rare_pan, "spherical"),
            ("Immune (poincare)",    X_imm_g, y_imm, rare_imm, "poincare"),
            ("Immune (euclidean)",   X_imm_g, y_imm, rare_imm, "euclidean"),
        ]:
            print(f"\n=== {cname} ===")
            print(f"{'Edge Variant':<24} | {'ms':>6} | {'K_sp->end':>10} | {'ARI':>5} | {'NMI':>5} | {'F1':>5} | {'Rare':>5}")
            print("-" * 74)
            for name, fn in edge_modes.items():
                tu._eval_edge_valleys_cent = fn
                ms, ksp, kmg, ari, nmi, f1, rr = run_kfinder_real(X_g, y_np, rare_ids, metric)
                print(f"{name:<24} | {ms:6.1f} | {ksp:4d} -> {kmg:<3d} | {ari:.3f} | {nmi:.3f} | {f1:.3f} | {rr:.3f}")

        print(f"\n=== Synthetic K-Vars Task 7 (25sigma Outliers, K*=16) ===")
        print(f"{'Edge Variant':<24} | {'ms':>6} | {'K_end':>5} | {'CoreARI':>7}")
        print("-" * 52)
        for name, fn in edge_modes.items():
            tu._eval_edge_valleys_cent = fn
            rows = [run_kvars_task7_outliers(s) for s in (42, 43, 44)]
            print(f"{name:<24} | {np.mean([r[0] for r in rows]):6.1f} | {np.mean([r[1] for r in rows]):5.1f} | {np.mean([r[2] for r in rows]):7.4f}")
    finally:
        tu._eval_edge_valleys_cent = orig_edge


if __name__ == "__main__":
    main()