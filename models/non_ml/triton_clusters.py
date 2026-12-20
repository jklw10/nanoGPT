from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import math
import torch
import torch.nn.functional as F

import gc
from models.non_ml.triton_utils import (
    assign_and_weights,
    sort_and_cluster_stats,
    lloyd_refine,
    propose_vstar,
    eval_axis_kde_valley,
    detect_valleys_multiprobe,
    prepare_workspace,
    divisive_kde_loop,
    merge_colliding_gaussians,
    merge_unimodal_pairs,
    to_softsign_ball,
    einstein_midpoint_from_klein,
    estimate_rank1_whitened,
    coprime_weyl_indices,
)


# =====================================================================
# 1. Algorithm A: Fixed-K K-Means (CUDA Graph Baking & Unpolished Core)
# =====================================================================

def _kmeans_v11_core(
    X_sub: torch.Tensor,
    k: int,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    bw_scale: float = 0.65,
    half_x: bool = False,
) -> torch.Tensor:
    """
    Zero-sync static-shape Fixed-K divisive init core (CUDA-graph capture safe).
    Guarantees 100% deterministic initialization without generator allocations.
    """
    sub_n, d = X_sub.shape
    dev = X_sub.device
    eff_robust = None if metric == "spherical" else robust_cap_q

    if metric == "spherical":
        X_work = F.normalize(X_sub.float(), p=2, dim=-1)
        x_sq = torch.ones(sub_n, device=dev, dtype=torch.float32)
    elif metric == "poincare":
        X_work = X_sub.float()
        x_sq = X_work.square().sum(dim=1)
    else:
        X_work = X_sub.float()
        x_sq = torch.linalg.vector_norm(X_work, dim=1).square()

    X_mat = (X_work.half() if half_x else X_work).contiguous()
    m_vec = X_work.mean(dim=0, keepdim=True)

    if metric == "spherical":
        mv_norm = torch.linalg.vector_norm(m_vec, dim=-1, keepdim=True)
        C0_norm = m_vec / (mv_norm + 1e-9)
        v0 = F.one_hot(torch.zeros(1, device=dev, dtype=torch.int64), num_classes=d).float()
        for _ in range(4):
            v0 = (X_work @ v0.T).T @ X_work
            v0 = F.normalize(v0, p=2, dim=-1)
        C0 = torch.where(mv_norm >= 1e-3, C0_norm, v0)
    elif metric == "poincare":
        one_minus_x2 = (1.0 - x_sq).clamp(min=1e-2)
        w_ein = (1.0 + x_sq) / one_minus_x2
        k_mean = (X_work * (2.0 / one_minus_x2).unsqueeze(1)).sum(dim=0, keepdim=True) / w_ein.sum().clamp(min=1e-6)
        C0 = einstein_midpoint_from_klein(k_mean)
    else:
        C0 = m_vec

    if k <= 1:
        return C0

    C_buf = torch.cat([C0, torch.zeros((k - 1, d), device=dev, dtype=torch.float32)], dim=0)
    prev_V = torch.zeros((k, d), device=dev, dtype=torch.float32)
    active = (torch.arange(k, device=dev) == 0)

    num_bins = 64
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()

    idx_h = torch.arange(sub_n, device=dev, dtype=torch.int64)
    idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
    idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
    idx_h = idx_h ^ (idx_h >> 16)
    is_B = (idx_h & 1).float()

    ones_n = torch.ones(sub_n, device=dev, dtype=torch.float32)
    zeros_1 = torch.zeros(1, device=dev, dtype=torch.float32)
    proj_buf = torch.empty(sub_n, device=dev, dtype=torch.float32)

    vstar_buf1 = torch.empty(sub_n, device=dev, dtype=torch.float32)
    vstar_buf2 = torch.empty(sub_n, device=dev, dtype=torch.float32)

    b_max = min(48, max(16, k // 6))
    schedule = []
    m_hi = 1
    while m_hi < k:
        b = min(m_hi, max(1, (2 * m_hi + 2) // 3), b_max, k - m_hi)
        schedule.append((m_hi, b, True))
        m_hi += b
    if k > 2:
        b_tail = min(32, max(12, k // 4))
        schedule.append((k, b_tail, True))
        schedule.append((k, b_tail, True))
        schedule.append((k, b_tail, False))

    min_child_w = 1.0
    valley_rel_thresh = 0.06
    agree_thresh = 0.25

    for m, b_step, use_gate in schedule:
        m_next = min(k, m + b_step)
        C_curr = C_buf[:m]
        pv_curr = prev_V[:m]
        act_m = active[:m]

        if metric == "spherical":
            C_eval = F.normalize(C_curr, p=2, dim=-1)
            scores = (X_mat @ C_eval.half().T).float() if half_x else (X_work @ C_eval.T)
            scores = scores.masked_fill(~act_m.unsqueeze(0), -1e9)
            _, assign = torch.max(scores, dim=1)
            w_pt = ones_n
        elif metric == "poincare":
            m_sq = C_curr.square().sum(dim=1).clamp(max=1.0 - 1e-4)
            gamma_m = 1.0 / (1.0 - m_sq).clamp(min=1e-2)
            M_sc = C_curr * gamma_m.unsqueeze(1)
            scores = (X_mat @ M_sc.half().T).float() if half_x else (X_work @ M_sc.T)
            scores = scores - (0.5 * m_sq * gamma_m) - 0.5 * x_sq.unsqueeze(1) * gamma_m.unsqueeze(0)
            scores = scores.masked_fill(~act_m.unsqueeze(0), -1e9)
            max_score, assign = torch.max(scores, dim=1)
            if eff_robust is not None:
                arg = torch.clamp((-4.0 * max_score) / (1.0 - x_sq).clamp(min=1e-2), min=0.0)
                raw_d2 = torch.acosh(1.0 + arg).square()
                k_top = max(1, int(round((1.0 - eff_robust) * sub_n)))
                cap = torch.topk(raw_d2, k_top, largest=True).values[-1:].clamp(min=1e-6)
                w_pt = torch.clamp(cap / torch.clamp(raw_d2, min=1e-6), max=1.0)
            else:
                w_pt = ones_n
        else:
            c_half = 0.5 * torch.linalg.vector_norm(C_curr, dim=1).square()
            scores = ((X_mat @ C_curr.half().T).float() if half_x else (X_work @ C_curr.T)) - c_half
            scores = scores.masked_fill(~act_m.unsqueeze(0), -1e9)
            max_score, assign = torch.max(scores, dim=1)
            if eff_robust is not None:
                raw_d2 = torch.clamp(x_sq - 2.0 * max_score, min=0.0)
                k_top = max(1, int(round((1.0 - eff_robust) * sub_n)))
                cap = torch.topk(raw_d2, k_top, largest=True).values[-1:].clamp(min=1e-6)
                w_pt = torch.clamp(cap / torch.clamp(raw_d2, min=1e-6), max=1.0)
            else:
                w_pt = ones_n

        X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, M_raw, _ = sort_and_cluster_stats(
            X_mat, assign, w_pt, is_B, m, C_fallback=C_curr, metric=metric,
            compute_var=False, return_raw_mean=True,
        )

        V_star, _ = propose_vstar(
            X_ord, assign_i32, w_ord, w_sum_safe, M_raw,
            prev_V=pv_curr, power_iters=3,
            starts=starts, ends=ends, buf1=vstar_buf1, buf2=vstar_buf2,
        )
        valid_sp, can_bisect, _, delta_sse, C_left, C_right = eval_axis_kde_valley(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, V_star, num_bins, dist2, bw_scale,
            min_child_w, valley_rel_thresh, agree_thresh,
            allow_bisect_fallback=True, compute_split_centroids=True, proj_buf=proj_buf,
        )
        if metric == "spherical":
            C_left = F.normalize(C_left, p=2, dim=-1)
            C_right = F.normalize(C_right, p=2, dim=-1)
        elif metric == "poincare":
            nl = torch.linalg.vector_norm(C_left, dim=1, keepdim=True)
            nr = torch.linalg.vector_norm(C_right, dim=1, keepdim=True)
            C_left = torch.where(nl > (1.0 - 1e-4), C_left * ((1.0 - 1e-4) / nl.clamp(min=1e-9)), C_left)
            C_right = torch.where(nr > (1.0 - 1e-4), C_right * ((1.0 - 1e-4) / nr.clamp(min=1e-9)), C_right)
            m2 = M.square().sum(dim=1).clamp(max=1.0 - 1e-4)
            one_minus_m2_sq = (1.0 - m2).square() + 1e-3
            delta_sse = delta_sse / one_minus_m2_sq

        elig = act_m & (valid_sp | can_bisect)
        rank_score = torch.where(
            elig, delta_sse * torch.where(valid_sp, 2.5, 1.0), -1.0
        )
        b_pick = min(b_step, m)
        top_vals, top_ids = torch.topk(rank_score, b_pick, largest=True)
        free_mask = ~active[:m_next]
        _, free_ids = torch.topk(free_mask.float(), b_pick, largest=True)

        thresh_gate = (0.05 * top_vals[:1]) if use_gate else zeros_1
        ok = elig[top_ids] & free_mask[free_ids] & (top_vals > 0.0) & (top_vals >= thresh_gate)
        ok_2d = ok.unsqueeze(1)

        C_buf = C_buf.scatter(0, top_ids.unsqueeze(1).expand(-1, d), torch.where(ok_2d, C_left[top_ids], C_buf[top_ids]))
        C_buf = C_buf.scatter(0, free_ids.unsqueeze(1).expand(-1, d), torch.where(ok_2d, C_right[top_ids], C_buf[free_ids]))
        active = active.scatter(0, free_ids, active[free_ids] | ok)

        V_pick = V_star[top_ids]
        prev_V = prev_V.scatter(0, top_ids.unsqueeze(1).expand(-1, d), torch.where(ok_2d, V_pick, prev_V[top_ids]))
        prev_V = prev_V.scatter(0, free_ids.unsqueeze(1).expand(-1, d), torch.where(ok_2d, V_pick, prev_V[free_ids]))

    return C_buf


@dataclass
class _KmeansGraphEntry:
    graph: torch.cuda.CUDAGraph
    static_in: torch.Tensor
    static_out: torch.Tensor


_KMEANS_GRAPH_CACHE: dict[tuple, _KmeansGraphEntry] = {}


def _get_or_capture_kmeans_graph(
    k: int,
    d: int,
    sub_n: int,
    metric: Literal["euclidean", "spherical", "poincare"],
    robust_cap_q: float | None,
    bw_scale: float,
    half_x: bool,
    dev: torch.device,
) -> _KmeansGraphEntry:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (k, d, sub_n, metric, robust_cap_q, bw_scale, half_x, dev_idx)
    entry = _KMEANS_GRAPH_CACHE.get(key)
    if entry is not None:
        return entry

    in_dtype = torch.float16 if half_x else torch.float32
    static_in = torch.randn(sub_n, d, device=dev, dtype=in_dtype)
    if metric == "poincare":
        static_in, _ = to_softsign_ball(static_in, ball_scale=1.0)
        if half_x:
            static_in = static_in.half()
    elif metric == "spherical":
        static_in = F.normalize(static_in.float(), p=2, dim=-1)
        if half_x:
            static_in = static_in.half()

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(device=dev))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = _kmeans_v11_core(
                static_in, k=k, metric=metric,
                robust_cap_q=robust_cap_q, bw_scale=bw_scale, half_x=half_x,
            )
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_out = _kmeans_v11_core(
                static_in, k=k, metric=metric,
                robust_cap_q=robust_cap_q, bw_scale=bw_scale, half_x=half_x,
            )
    torch.cuda.current_stream(device=dev).wait_stream(s)

    entry = _KmeansGraphEntry(graph=g, static_in=static_in, static_out=static_out)
    _KMEANS_GRAPH_CACHE[key] = entry
    return entry


def warmup_kmeans_graphs(
    specs: list[tuple[int, int]],
    sub_n: int = 16384,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    bw_scale: float = 0.65,
    half_x: bool = False,
    device: str = "cuda",
):
    dev = torch.device(device)
    eff_robust = None if metric == "spherical" else robust_cap_q
    for (k, d) in specs:
        _ = _get_or_capture_kmeans_graph(
            k=k, d=d, sub_n=sub_n, metric=metric,
            robust_cap_q=eff_robust, bw_scale=bw_scale, half_x=half_x, dev=dev,
        )
    torch.cuda.synchronize(dev)


@torch.no_grad()
def kmeans_v11(
    X: torch.Tensor,
    k: int,
    sub_n: int | None = 16384,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    bw_scale: float = 0.65,
    return_assign: bool = True,
    half_x: bool = False,
    use_graph: bool = True,
    ball_scale: float | None = None,
    polish_steps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
    """
    Fixed-K divisive KDE clustering (100% deterministic).
    Returns uniform 3-tuple: (centroids, assign, info).
    """
    assert X.is_cuda, "kmeans_v11 requires CUDA tensor"
    n, d = X.shape
    dev = X.device
    eff_robust = None if metric == "spherical" else robust_cap_q
    eff_n = n if sub_n is None else min(n, sub_n)

    X_sub = X[coprime_weyl_indices(n, eff_n, dev)] if eff_n < n else X
    X_sub_f = torch.nan_to_num(X_sub.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    eff_ball_scale = ball_scale

    if metric == "spherical":
        X_sub_f = F.normalize(X_sub_f, p=2, dim=-1)
    elif metric == "poincare":
        X_sub_f, eff_ball_scale = to_softsign_ball(X_sub_f, ball_scale=ball_scale)
    X_sub_in = X_sub_f.half() if half_x else X_sub_f

    if use_graph:
        entry = _get_or_capture_kmeans_graph(
            k=k, d=d, sub_n=eff_n, metric=metric,
            robust_cap_q=eff_robust, bw_scale=bw_scale, half_x=half_x, dev=dev,
        )
        entry.static_in.copy_(X_sub_in)
        entry.graph.replay()
        C = entry.static_out.clone()
    else:
        C = _kmeans_v11_core(
            X_sub_in, k=k, metric=metric,
            robust_cap_q=eff_robust, bw_scale=bw_scale, half_x=half_x,
        )

    if polish_steps > 0:
        C, _ = kmeans_polish(
            X, C, steps=polish_steps, sub_n=sub_n, metric=metric,
            robust_cap_q=eff_robust, return_assign=False,
            half_x=half_x, use_graph=use_graph, ball_scale=eff_ball_scale,
        )

    split_rounds = max(1, int(math.ceil(math.log2(max(2, k)))))
    assign = None
    if return_assign:
        if metric == "spherical":
            X_full = F.normalize(X.float(), p=2, dim=-1)
        elif metric == "poincare":
            X_full, _ = to_softsign_ball(X.float(), ball_scale=eff_ball_scale)
        else:
            X_full = X.float()
        assign, _, _ = assign_and_weights(X_full, None, C, None, metric=metric, compute_dist2=False)

    info = {
        "k": int(C.shape[0]),
        "metric": metric,
        "split_rounds": int(split_rounds),
        "eff_n": int(eff_n),
    }
    if metric == "poincare":
        info["ball_scale"] = eff_ball_scale
    return C.to(X.dtype), assign, info


# =====================================================================
# 2. Algorithm B: K-Vars (Sandwiched Diagonal + Rank-1 Sherman-Morrison)
# =====================================================================

@torch.no_grad()
def kvars_fit(
    X: torch.Tensor,
    k_init: int = 48,
    em_iters: int = 10,
    auto_merge: bool = True,
    collide_drop_thresh: float = 0.11,
    sub_n: int | None = 24576,
    robust_cap_q: float | None = None,
    min_child_w: float = 8.0,
    var_shrink: float = 8.0,
    var_floor: float = 1e-4,
    use_rank1: bool = True,
    rank1_shrink: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """K-Vars fit with Sandwiched Diagonal + Rank-1 Sherman-Morrison covariance."""
    assert X.is_cuda, "kvars_fit requires CUDA tensor"
    X_work, _, is_B, eff_n, _ = prepare_workspace(X, sub_n, metric="euclidean", deterministic=True)

    g_mean = X_work.mean(dim=0, keepdim=True)
    X_c = (X_work - g_mean).contiguous()
    x_c_sq = X_c.square().sum(dim=1)

    C_init, _ = divisive_kde_loop(
        X_c, x_c_sq, is_B, k_limit=k_init, metric="euclidean",
        robust_cap_q=robust_cap_q, bw_scale=0.65, min_child_w=min_child_w,
        valley_rel_thresh=0.05, agree_thresh=0.20, num_probes=1, force_to_k=True,
        valley_boost=2.5, probe_mode="deterministic",
    )

    assign0, w_pt0, _ = assign_and_weights(
        X_c, x_c_sq, C_init, robust_cap_q, metric="euclidean",
        compute_dist2=(robust_cap_q is not None),
    )
    X_ord0, assign_i32_0, w_ord0, _, _, _, _, w_sum0, w_safe0, M, V_diag = sort_and_cluster_stats(
        X_c, assign0, w_pt0, None, C_init.shape[0], C_fallback=C_init, metric="euclidean",
        compute_var=True, var_shrink=var_shrink, var_floor=var_floor,
    )
    cluster_w = w_sum0 / w_sum0.sum().clamp(min=1e-9)
    k_start = M.shape[0]

    rank1 = None
    if use_rank1:
        rank1 = estimate_rank1_whitened(
            X_ord0, assign_i32_0, w_ord0, w_safe0, M, V_diag,
            power_iters=4, rank1_shrink=rank1_shrink,
        )

    M, V_diag, cluster_w, _, rank1 = lloyd_refine(
        X_c, x_c_sq, M, steps=em_iters, robust_cap_q=robust_cap_q, metric="euclidean",
        min_child_w=min_child_w, V_diag=V_diag, cluster_w=cluster_w,
        var_shrink=var_shrink, var_floor=var_floor, return_assign=False,
        rank1=rank1, use_rank1=use_rank1, rank1_shrink=rank1_shrink,
    )

    if auto_merge and M.shape[0] > 1:
        M, V_diag, cluster_w, rank1 = merge_colliding_gaussians(
            X_c, x_c_sq, M, V_diag, cluster_w,
            collide_drop_thresh=collide_drop_thresh, em_steps_per_round=1,
            robust_cap_q=robust_cap_q, min_child_w=min_child_w,
            var_shrink=var_shrink, var_floor=var_floor,
            rank1=rank1, rank1_shrink=rank1_shrink,
        )

    M_out = M + g_mean
    assign_full, _, _ = assign_and_weights(
        X.float(), None, M_out, None, metric="euclidean",
        V_diag=V_diag, cluster_w=cluster_w, compute_dist2=False, rank1=rank1,
    )
    info = {"k_init": int(k_start), "k_final": int(M_out.shape[0]), "eff_n": int(eff_n)}
    if rank1 is not None:
        info["rank1"] = (rank1[0].to(X.dtype), rank1[1], rank1[2])
    return M_out.to(X.dtype), V_diag.to(X.dtype), cluster_w, assign_full, info


@torch.no_grad()
def kvars_reproject_step(
    X: torch.Tensor,
    M_prev: torch.Tensor,
    V_prev: torch.Tensor,
    w_prev: torch.Tensor,
    em_iters: int = 3,
    auto_merge: bool = True,
    allow_split: bool = True,
    k_max: int | None = None,
    collide_drop_thresh: float = 0.11,
    sub_n: int | None = 24576,
    robust_cap_q: float | None = None,
    min_child_w: float = 8.0,
    var_shrink: float = 8.0,
    var_floor: float = 1e-4,
    use_rank1: bool = True,
    rank1_shrink: float = 16.0,
    rank1_prev: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    prior_weight: float = 16.0,
    ood_z: float | None = 3.0,
    min_ood_pts: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Warm-started ISS-bounded Sandwiched Rank-1 K-Vars reprojection."""
    assert X.is_cuda, "kvars_reproject_step requires CUDA tensor"
    X_work, _, is_B, eff_n, _ = prepare_workspace(X, sub_n, metric="euclidean", deterministic=True)
    dev = X_work.device

    g_mean = X_work.mean(dim=0, keepdim=True)
    X_c = (X_work - g_mean).contiguous()
    x_c_sq = X_c.square().sum(dim=1)
    X2_c = X_c * X_c

    M_ref = M_prev.float() - g_mean
    V_ref = V_prev.float().clamp(min=var_floor)
    w_ref = w_prev.float().clamp(min=1e-9)
    w_ref = w_ref / w_ref.sum()

    curr_rank1 = None
    if use_rank1:
        if rank1_prev is not None:
            curr_rank1 = (rank1_prev[0].float(), rank1_prev[1].float(), rank1_prev[2].float())
        else:
            a0, wp0, _ = assign_and_weights(
                X_c, x_c_sq, M_ref, robust_cap_q, metric="euclidean",
                V_diag=V_ref, cluster_w=w_ref, X_sq_elem=X2_c, compute_dist2=False,
            )
            Xo0, ai0, wo0, _, _, _, _, _, ws0, _, _ = sort_and_cluster_stats(
                X_c, a0, wp0, None, M_ref.shape[0], C_fallback=M_ref, metric="euclidean", compute_var=False
            )
            curr_rank1 = estimate_rank1_whitened(
                Xo0, ai0, wo0, ws0, M_ref, V_ref, power_iters=3, rank1_shrink=rank1_shrink,
            )

    eff_k_max = max(M_prev.shape[0] * 2, 64) if k_max is None else k_max
    M = M_ref.clone()
    V_diag = V_ref.clone()
    cluster_w = w_ref.clone()

    if allow_split and ood_z is not None and M.shape[0] < eff_k_max:
        _, _, raw_d2 = assign_and_weights(
            X_c, x_c_sq, M, None, metric="euclidean",
            V_diag=V_diag, cluster_w=cluster_w, X_sq_elem=X2_c,
            compute_dist2=True, rank1=curr_rank1,
        )
        med_d2 = torch.median(raw_d2)
        mad_d2 = torch.median((raw_d2 - med_d2).abs()).clamp(min=1e-6)
        ood_mask = raw_d2 > (med_d2 + ood_z * 1.4826 * mad_d2)
        if int(ood_mask.sum().item()) >= min_ood_pts:
            ood_budget = min(16, eff_k_max - M.shape[0])
            X_ood = X_c[ood_mask]
            x_ood_sq = x_c_sq[ood_mask]
            is_B_ood = is_B[ood_mask]
            C_ood, _ = divisive_kde_loop(
                X_ood, x_ood_sq, is_B_ood, k_limit=ood_budget, metric="euclidean",
                robust_cap_q=robust_cap_q, bw_scale=0.80,
                min_child_w=max(4.0, 0.5 * min_child_w),
                valley_rel_thresh=0.07, agree_thresh=0.25, num_probes=1,
                force_to_k=False, probe_mode="deterministic",
            )
            a_ood, wp_ood, _ = assign_and_weights(
                X_ood, x_ood_sq, C_ood, None, metric="euclidean", compute_dist2=False
            )
            w_ood = torch.zeros(C_ood.shape[0], device=dev, dtype=torch.float32).scatter_add_(0, a_ood, wp_ood)
            keep_ood = w_ood >= max(4.0, 0.5 * min_child_w)
            if keep_ood.any():
                C_ood = C_ood[keep_ood]
                k_ood = C_ood.shape[0]
                v_iso_med = torch.median(V_diag, dim=0, keepdim=True).values.expand(k_ood, -1)
                M = torch.cat([M, C_ood], dim=0)
                V_diag = torch.cat([V_diag, v_iso_med], dim=0)
                w_new_ood = w_ood[keep_ood] / float(eff_n)
                cluster_w = torch.cat([cluster_w * (1.0 - w_new_ood.sum().clamp(max=0.5)), w_new_ood], dim=0)
                cluster_w = cluster_w / cluster_w.sum().clamp(min=1e-9)
                if curr_rank1 is not None:
                    d_dim = X_c.shape[1]
                    u_ood = torch.zeros((k_ood, d_dim), device=dev, dtype=torch.float32)
                    u_ood[:, 0] = 1.0
                    ones_ood = torch.ones(k_ood, device=dev, dtype=torch.float32)
                    curr_rank1 = (
                        torch.cat([curr_rank1[0], u_ood], dim=0),
                        torch.cat([curr_rank1[1], ones_ood], dim=0),
                        torch.cat([curr_rank1[2], ones_ood], dim=0),
                    )

    m_curr = M.shape[0]
    assign1, w_pt1, _ = assign_and_weights(
        X_c, x_c_sq, M, robust_cap_q, metric="euclidean",
        V_diag=V_diag, cluster_w=cluster_w, X_sq_elem=X2_c,
        compute_dist2=False, rank1=curr_rank1,
    )
    Xo1, ai1, wo1, is_B_o1, starts1, ends1, cnt_f1, w_sum1, w_safe1, M_q, V_q = sort_and_cluster_stats(
        X_c, assign1, w_pt1, is_B, m_curr, C_fallback=M, metric="euclidean", compute_var=True,
        var_shrink=var_shrink, var_floor=var_floor,
    )
    alpha_iss = (w_sum1 / (w_sum1 + prior_weight)).unsqueeze(1)
    M = (1.0 - alpha_iss) * M + alpha_iss * M_q
    V_diag = ((1.0 - alpha_iss) * V_diag + alpha_iss * V_q).clamp(min=var_floor)
    w_q_norm = w_sum1 / w_sum1.sum().clamp(min=1e-9)
    alpha_w = w_sum1 / (w_sum1 + prior_weight)
    cluster_w = (1.0 - alpha_w) * cluster_w + alpha_w * w_q_norm
    cluster_w = cluster_w / cluster_w.sum().clamp(min=1e-9)

    if use_rank1:
        curr_rank1 = estimate_rank1_whitened(
            Xo1, ai1, wo1, w_safe1, M, V_diag,
            prev_U=(curr_rank1[0] if curr_rank1 is not None else None),
            power_iters=3, rank1_shrink=rank1_shrink,
        )

    did_split = False
    if allow_split and M.shape[0] < eff_k_max:
        num_bins = 64
        idx_b = torch.arange(num_bins, device=dev, dtype=torch.float32)
        dist2 = (idx_b.unsqueeze(0) - idx_b.unsqueeze(1)).square()
        valid_sp, _, _, delta_sse, C_left, C_right, _ = detect_valleys_multiprobe(
            Xo1, ai1, wo1, is_B_o1, starts1, ends1, cnt_f1,
            w_sum1, w_safe1, M, torch.zeros_like(M), num_bins, dist2, bw_scale=0.80,
            min_child_w=max(4.0, 0.5 * min_child_w), valley_rel_thresh=0.07, agree_thresh=0.28,
            num_probes=1, metric="euclidean", allow_bisect_fallback=False,
            probe_mode="deterministic",
        )
        if valid_sp.any():
            budget = eff_k_max - M.shape[0]
            b_pick = min(int(valid_sp.sum().item()), budget)
            rank_score = torch.where(valid_sp, delta_sse, torch.zeros_like(delta_sse))
            _, top_ids = torch.topk(rank_score, b_pick, largest=True)
            top_ids = top_ids[valid_sp[top_ids]]
            if top_ids.numel() > 0:
                did_split = True
                split_mask = torch.zeros(M.shape[0], device=dev, dtype=torch.bool)
                split_mask[top_ids] = True
                M = torch.cat([M[~split_mask], C_left[top_ids], C_right[top_ids]], dim=0)
                V_diag = torch.cat([V_diag[~split_mask], V_diag[top_ids], V_diag[top_ids]], dim=0)
                half_w = 0.5 * cluster_w[top_ids]
                cluster_w = torch.cat([cluster_w[~split_mask], half_w, half_w], dim=0)
                cluster_w = cluster_w / cluster_w.sum().clamp(min=1e-9)
                if curr_rank1 is not None:
                    curr_rank1 = (
                        torch.cat([curr_rank1[0][~split_mask], curr_rank1[0][top_ids], curr_rank1[0][top_ids]], dim=0),
                        torch.cat([curr_rank1[1][~split_mask], curr_rank1[1][top_ids], curr_rank1[1][top_ids]], dim=0),
                        torch.cat([curr_rank1[2][~split_mask], curr_rank1[2][top_ids], curr_rank1[2][top_ids]], dim=0),
                    )

    min_keep_reproj = min(min_child_w, 3.0)
    rem_steps = max(2, em_iters - 1) if did_split else max(0, em_iters - 1)
    if rem_steps > 0:
        M, V_diag, cluster_w, _, curr_rank1 = lloyd_refine(
            X_c, x_c_sq, M, steps=rem_steps,
            robust_cap_q=robust_cap_q, metric="euclidean", min_child_w=min_keep_reproj,
            V_diag=V_diag, cluster_w=cluster_w,
            var_shrink=var_shrink, var_floor=var_floor, return_assign=False,
            rank1=curr_rank1, use_rank1=use_rank1, rank1_shrink=rank1_shrink,
        )

    if auto_merge and M.shape[0] > 1:
        M, V_diag, cluster_w, curr_rank1 = merge_colliding_gaussians(
            X_c, x_c_sq, M, V_diag, cluster_w,
            collide_drop_thresh=collide_drop_thresh, em_steps_per_round=1,
            robust_cap_q=robust_cap_q, min_child_w=min_keep_reproj,
            var_shrink=var_shrink, var_floor=var_floor,
            rank1=curr_rank1, rank1_shrink=rank1_shrink,
        )

    M_out = M + g_mean
    assign_full, _, _ = assign_and_weights(
        X.float(), None, M_out, None, metric="euclidean",
        V_diag=V_diag, cluster_w=cluster_w, compute_dist2=False, rank1=curr_rank1,
    )
    info = {"k_in": int(M_prev.shape[0]), "k_final": int(M_out.shape[0]), "eff_n": int(eff_n)}
    if curr_rank1 is not None:
        info["rank1"] = (curr_rank1[0].to(X.dtype), curr_rank1[1], curr_rank1[2])
    return M_out.to(X.dtype), V_diag.to(X.dtype), cluster_w, assign_full, info


@torch.no_grad()
def kvars_predict(
    X: torch.Tensor,
    M: torch.Tensor,
    V_diag: torch.Tensor,
    cluster_w: torch.Tensor,
    rank1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    r1_f = (rank1[0].float(), rank1[1].float(), rank1[2].float()) if rank1 is not None else None
    assign, _, _ = assign_and_weights(
        X.float(), None, M.float(), None, metric="euclidean",
        V_diag=V_diag.float(), cluster_w=cluster_w, compute_dist2=False, rank1=r1_f,
    )
    return assign


# =====================================================================
# 3. Algorithm C: K-Finder (Adaptive Split & Unimodal Valley Validation)
# =====================================================================

@torch.no_grad()
def kfinder_v11(
    X: torch.Tensor,
    k_max: int = 128,
    sub_n: int = 16384,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = 0.95,
    bw_scale: float = 0.85,
    min_child_w: float = 12.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    num_probes: int = 2,
    merge_check: bool = True,
    probe_mode: Literal["tangent_noise", "deterministic"] = "deterministic",
    ball_scale: float | None = None,
    polish_steps: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
    """
    Automatic K-Finder supporting both Deterministic and Tangent-Noise Probing.
    Returns uniform 3-tuple: (centroids, assign, info).
    """
    assert X.is_cuda, "kfinder_v11 requires CUDA tensor"
    eff_robust = None if metric == "spherical" else robust_cap_q
    is_det = (probe_mode == "deterministic")

    X_work, x_sq, is_B, eff_n, eff_ball_scale = prepare_workspace(
        X, sub_n, metric=metric, ball_scale=ball_scale, deterministic=is_det,
    )

    C, split_rounds = divisive_kde_loop(
        X_work, x_sq, is_B, k_limit=k_max, metric=metric,
        robust_cap_q=eff_robust, bw_scale=bw_scale, min_child_w=min_child_w,
        valley_rel_thresh=valley_rel_thresh, agree_thresh=agree_thresh,
        num_probes=num_probes, force_to_k=False, probe_mode=probe_mode,
    )

    k_pre_merge = C.shape[0]
    min_valley_w = max(3.0, 0.5 * min_child_w) if C.shape[0] > 1 else min_child_w
    if merge_check and C.shape[0] > 1:
        C = merge_unimodal_pairs(
            X_work, x_sq, is_B, C, bw_scale=bw_scale,
            min_valley_w=min_valley_w, valley_rel_thresh=valley_rel_thresh,
            agree_thresh=agree_thresh, robust_cap_q=eff_robust, metric=metric,
            min_keep_w=min(min_child_w, 3.0),
        )

    if polish_steps > 0:
        C, _ = kfinder_polish(
            X, C, steps=polish_steps, sub_n=sub_n, metric=metric,
            robust_cap_q=eff_robust, min_child_w=min_child_w,
            return_assign=False, ball_scale=eff_ball_scale, deterministic=is_det,
        )

    if metric == "spherical":
        X_full = F.normalize(X.float(), p=2, dim=-1)
    elif metric == "poincare":
        X_full, _ = to_softsign_ball(X.float(), ball_scale=eff_ball_scale)
    else:
        X_full = X.float()
    assign_full, _, _ = assign_and_weights(X_full, None, C, None, metric=metric, compute_dist2=False)

    info = {
        "k": int(C.shape[0]),
        "k_pre_merge": int(k_pre_merge),
        "metric": metric,
        "split_rounds": int(split_rounds),
        "eff_n": int(eff_n),
        "probe_mode": probe_mode,
    }
    if metric == "poincare":
        info["ball_scale"] = eff_ball_scale
    return C.to(X.dtype), assign_full, info


@torch.no_grad()
def kfinder_reproject_step(
    X: torch.Tensor,
    C_prev: torch.Tensor,
    k_max: int = 128,
    sub_n: int = 16384,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = 0.95,
    bw_scale: float = 0.85,
    min_child_w: float = 12.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    num_probes: int = 2,
    split_rounds: int = 2,
    merge_check: bool = True,
    probe_mode: Literal["tangent_noise", "deterministic"] = "deterministic",
    ball_scale: float | None = None,
    prior_weight: float = 16.0,
    ood_z: float | None = 3.0,
    min_ood_pts: int = 16,
) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
    """
    Warm-started holonomy-aware ISS-damped K-Finder reprojection.
    Prunes reference clusters absent in query data to prevent ghost-cluster over-splitting.
    """
    assert X.is_cuda, "kfinder_reproject_step requires CUDA tensor"
    eff_robust = None if metric == "spherical" else robust_cap_q
    is_det = (probe_mode == "deterministic")

    X_work, x_sq, is_B, eff_n, eff_ball_scale = prepare_workspace(
        X, sub_n, metric=metric, ball_scale=ball_scale, deterministic=is_det,
    )
    dev = X_work.device

    num_bins = 64
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()

    C = F.normalize(C_prev.float(), p=2, dim=-1) if metric == "spherical" else C_prev.float().clone()
    prev_V = torch.zeros_like(C)

    # 1. OOD discovery for novel emerging clusters
    if ood_z is not None and C.shape[0] < k_max:
        _, _, raw_d2 = assign_and_weights(
            X_work, x_sq, C, None, metric=metric, compute_dist2=True
        )
        med_d2 = torch.median(raw_d2)
        mad_d2 = torch.median((raw_d2 - med_d2).abs()).clamp(min=1e-6)
        ood_mask = raw_d2 > (med_d2 + ood_z * 1.4826 * mad_d2)
        n_ood = int(ood_mask.sum().item())
        if n_ood >= min_ood_pts:
            X_ood = X_work[ood_mask]
            ood_budget = min(8, k_max - C.shape[0], max(1, n_ood // int(min_child_w)))
            if is_det:
                first_id = torch.argmax(raw_d2[ood_mask]).view(1)
                c_ood_list = [X_ood[first_id]]
                for _ in range(1, ood_budget):
                    d_sq = torch.cdist(X_ood, torch.cat(c_ood_list, dim=0)).min(dim=1).values.square()
                    if d_sq.max() < 1e-4:
                        break
                    next_id = torch.argmax(d_sq).view(1)
                    c_ood_list.append(X_ood[next_id])
            else:
                init_idx = torch.randint(0, n_ood, (1,), device=dev)
                c_ood_list = [X_ood[init_idx]]
                for _ in range(1, ood_budget):
                    d_sq = torch.cdist(X_ood, torch.cat(c_ood_list, dim=0)).min(dim=1).values.square()
                    if d_sq.max() < 1e-4:
                        break
                    next_id = torch.multinomial(d_sq.clamp(min=1e-8), 1)
                    c_ood_list.append(X_ood[next_id])
            C_ood = torch.cat(c_ood_list, dim=0)
            if metric == "spherical":
                C_ood = F.normalize(C_ood, p=2, dim=-1)
            C = torch.cat([C, C_ood], dim=0)
            prev_V = torch.cat([prev_V, torch.zeros_like(C_ood)], dim=0)

    # 2. Adaptation and splitting loop
    performed_splits = 0
    for _ in range(max(1, split_rounds)):
        m = C.shape[0]
        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, C, eff_robust, metric=metric, compute_dist2=(eff_robust is not None)
        )
        X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, M_raw, _ = sort_and_cluster_stats(
            X_work, assign, w_pt, is_B, m, C_fallback=C, metric=metric,
            compute_var=False, return_raw_mean=True,
        )

        alpha = (w_sum / (w_sum + prior_weight)).unsqueeze(1)
        if metric == "spherical":
            r = (C * M).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
            t_tan = M - r * C
            decel = (1.0 - r.square()).clamp(min=0.0)
            C_adapt = F.normalize(C + (alpha * decel) * t_tan, p=2, dim=-1)
        elif metric == "poincare":
            c_sq = C.square().sum(dim=1, keepdim=True).clamp(max=1.0 - 1e-4)
            m_sq = M.square().sum(dim=1, keepdim=True).clamp(max=1.0 - 1e-4)
            C_k = (2.0 * C) / (1.0 + c_sq)
            M_k = (2.0 * M) / (1.0 + m_sq)
            C_adapt = einstein_midpoint_from_klein((1.0 - alpha) * C_k + alpha * M_k)
        else:
            C_adapt = (1.0 - alpha) * C + alpha * M

        if m >= k_max or split_rounds <= 0:
            C = C_adapt
            break

        valid_sp, _, _, delta_sse, C_left, C_right, V_star = detect_valleys_multiprobe(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, prev_V, num_bins, dist2, bw_scale,
            min_child_w=min_child_w, valley_rel_thresh=valley_rel_thresh, agree_thresh=agree_thresh,
            num_probes=num_probes, metric=metric, allow_bisect_fallback=False,
            probe_mode=probe_mode,
        )
        if metric == "poincare":
            nl = torch.linalg.vector_norm(C_left, dim=1, keepdim=True)
            nr = torch.linalg.vector_norm(C_right, dim=1, keepdim=True)
            C_left = torch.where(nl > (1.0 - 1e-4), C_left * ((1.0 - 1e-4) / nl.clamp(min=1e-9)), C_left)
            C_right = torch.where(nr > (1.0 - 1e-4), C_right * ((1.0 - 1e-4) / nr.clamp(min=1e-9)), C_right)
            m2 = M.square().sum(dim=1).clamp(max=1.0 - 1e-4)
            one_minus_m2_sq = (1.0 - m2).square() + 1e-3
            delta_sse = delta_sse / one_minus_m2_sq

        if not valid_sp.any():
            C = C_adapt
            break

        performed_splits += 1
        budget = k_max - m
        b_pick = min(int(valid_sp.sum().item()), budget, max(1, min(16, m)))
        rank_score = torch.where(valid_sp, delta_sse, torch.zeros_like(delta_sse))
        _, top_ids = torch.topk(rank_score, b_pick, largest=True)
        top_ids = top_ids[valid_sp[top_ids]]
        if top_ids.numel() == 0:
            C = C_adapt
            break

        split_mask = torch.zeros(m, device=dev, dtype=torch.bool)
        split_mask[top_ids] = True
        C = torch.cat([C_adapt[~split_mask], C_left[top_ids], C_right[top_ids]], dim=0)
        prev_V = torch.cat([prev_V[~split_mask], V_star[top_ids], V_star[top_ids]], dim=0)

    # 3. Unimodal validation and query ghost-cluster pruning
    min_valley_w = max(4.0, 0.5 * min_child_w) if C.shape[0] > 1 else min_child_w
    if merge_check and C.shape[0] > 1:
        C = merge_unimodal_pairs(
            X_work, x_sq, is_B, C, bw_scale=bw_scale,
            min_valley_w=min_valley_w, valley_rel_thresh=valley_rel_thresh,
            agree_thresh=agree_thresh, robust_cap_q=eff_robust, metric=metric,
            min_keep_w=min(min_child_w, 3.0),
        )

    if metric == "spherical":
        X_full = F.normalize(X.float(), p=2, dim=-1)
    elif metric == "poincare":
        X_full, _ = to_softsign_ball(X.float(), ball_scale=eff_ball_scale)
    else:
        X_full = X.float()
    assign_full, _, _ = assign_and_weights(X_full, None, C, None, metric=metric, compute_dist2=False)

    info = {
        "k": int(C.shape[0]),
        "k_in": int(C_prev.shape[0]),
        "metric": metric,
        "split_rounds": int(performed_splits),
        "eff_n": int(eff_n),
        "probe_mode": probe_mode,
    }
    if metric == "poincare":
        info["ball_scale"] = eff_ball_scale
    return C.to(X.dtype), assign_full, info


# =====================================================================
# 4. Ward Merge-and-Split Reprojection Core (CUDA Graph Safe)
# =====================================================================

def _engine_reproject_core(
    X_sub: torch.Tensor,
    C_prev: torch.Tensor,
    steps: int = 1,
    use_sse: bool = True,
    valley_boost: float = 2.5,
    rebal_valley_bonus: float = 1.25,
    split_margin: float = 1.05,
    robust_cap_q: float | None = 0.95,
    bw_scale: float = 0.85,
    metric: Literal["euclidean", "spherical"] = "euclidean",
    half_x: bool = False,
    prior_weight: float = 8.0,
) -> torch.Tensor:
    """Zero-sync fixed-shape Ward Merge-and-Split reprojection core (CUDA-graph safe, no polish)."""
    sub_n, d = X_sub.shape
    k = C_prev.shape[0]
    dev = X_sub.device
    is_sph = (metric == "spherical")
    eff_robust = None if is_sph else robust_cap_q

    X_work = F.normalize(X_sub.float(), p=2, dim=-1) if is_sph else X_sub.float()
    X_mat = (X_work.half() if half_x else X_work).contiguous()
    x_sub_sq = (
        torch.ones(sub_n, device=dev, dtype=torch.float32)
        if is_sph
        else torch.linalg.vector_norm(X_work, dim=1).square()
    )

    C_curr = F.normalize(C_prev.float(), p=2, dim=-1) if is_sph else C_prev.float().clone()
    prev_V = torch.zeros((k, d), device=dev, dtype=torch.float32)

    num_bins = 64
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()

    idx_h = torch.arange(sub_n, device=dev, dtype=torch.int64)
    idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
    idx_h = (idx_h ^ (idx_h >> 16)) * 0x45d9f3b
    idx_h = idx_h ^ (idx_h >> 16)
    is_B = (idx_h & 1).float()

    eye_k = torch.eye(k, device=dev, dtype=torch.bool)
    ar_k = torch.arange(k, device=dev)
    ones_n = torch.ones(sub_n, device=dev, dtype=torch.float32)

    for _ in range(steps):
        if is_sph:
            C_eval = F.normalize(C_curr, p=2, dim=-1)
            scores = (X_mat @ C_eval.half().T).float() if half_x else (X_work @ C_eval.T)
            assign = torch.argmax(scores, dim=1)
            w_pt = ones_n
        else:
            c_half = 0.5 * torch.linalg.vector_norm(C_curr, dim=1).square()
            scores = ((X_mat @ C_curr.half().T).float() if half_x else (X_work @ C_curr.T)) - c_half
            max_score, assign = torch.max(scores, dim=1)
            if eff_robust is not None:
                raw_d2 = torch.clamp(x_sub_sq - 2.0 * max_score, min=0.0)
                k_top = max(1, int(round((1.0 - eff_robust) * sub_n)))
                cap = torch.topk(raw_d2, k_top, largest=True).values[-1:].clamp(min=1e-6)
                w_pt = torch.clamp(cap / torch.clamp(raw_d2, min=1e-6), max=1.0)
            else:
                w_pt = ones_n

        X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, M_raw, _ = sort_and_cluster_stats(
            X_mat, assign, w_pt, is_B, k, C_fallback=C_curr, metric=metric,
            compute_var=False, return_raw_mean=True,
        )
        has_pts = cnt_f >= 1.0

        alpha = (w_sum / (w_sum + prior_weight)).unsqueeze(1)
        if is_sph:
            r = (C_curr * M).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
            t_tan = M - r * C_curr
            decel = (1.0 - r * r).clamp(min=0.0)
            M_adapt = F.normalize(C_curr + (alpha * decel) * t_tan, p=2, dim=-1)
        else:
            M_adapt = (1.0 - alpha) * C_curr + alpha * M

        V_star, _ = propose_vstar(
            X_ord, assign_i32, w_ord, w_sum_safe, M_raw,
            prev_V=prev_V, power_iters=3, starts=starts, ends=ends,
        )

        has_valley, can_split, best_score, delta_sse, C_left, C_right = eval_axis_kde_valley(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, V_star,
            num_bins, dist2, bw_scale, min_child_w=1.0,
            valley_rel_thresh=0.05, agree_thresh=0.25,
            allow_bisect_fallback=True,
        )
        if is_sph:
            C_left = F.normalize(C_left, p=2, dim=-1)
            C_right = F.normalize(C_right, p=2, dim=-1)

        valid = has_pts & can_split
        delta_sse = torch.where(valid, delta_sse, torch.zeros_like(delta_sse))

        if use_sse:
            ranking_score = delta_sse * torch.where(has_valley, valley_boost, 1.0)
        else:
            ranking_score = torch.where(has_valley & valid, best_score.clamp(min=0.0), torch.zeros_like(best_score))
            fallback = torch.where(valid, cnt_f, torch.zeros_like(cnt_f))
            ranking_score = torch.where(ranking_score.max() > 0, ranking_score, fallback)

        i_split = torch.argmax(ranking_score).view(1)

        m_sq = (M_adapt * M_adapt).sum(dim=1)
        d2_mm = (m_sq.unsqueeze(1) + m_sq.unsqueeze(0) - 2.0 * (M_adapt @ M_adapt.T)).clamp(min=0.0)
        w_prod = (w_sum.unsqueeze(1) * w_sum.unsqueeze(0)) / (w_sum.unsqueeze(1) + w_sum.unsqueeze(0)).clamp(min=1e-6)
        mask_split = (ar_k == i_split)
        ward_mat = (w_prod * d2_mm).masked_fill(eye_k | mask_split.unsqueeze(0), 1e30)
        pair_costs, partners = ward_mat.min(dim=1)
        pair_costs = pair_costs.masked_fill(mask_split, 1e30)

        j_victim = torch.argmin(pair_costs).view(1)
        j_partner = partners.gather(0, j_victim)

        wv = w_sum.gather(0, j_victim).view(1, 1)
        wp = w_sum.gather(0, j_partner).view(1, 1)
        idx_split = i_split.view(1, 1).expand(1, d)
        idx_victim = j_victim.view(1, 1).expand(1, d)
        idx_partner = j_partner.view(1, 1).expand(1, d)

        cur_partner = M_adapt.gather(0, idx_partner)
        cur_victim = M_adapt.gather(0, idx_victim)
        cur_split = M_adapt.gather(0, idx_split)

        C_merged = (wp * cur_partner + wv * cur_victim) / (wp + wv).clamp(min=1e-6)
        if is_sph:
            C_merged = F.normalize(C_merged, p=2, dim=-1)

        is_dead = cnt_f.gather(0, j_victim) < 1.0
        ds_split = delta_sse.gather(0, i_split)
        hv_split = has_valley.gather(0, i_split)
        pc_victim = pair_costs.gather(0, j_victim)
        val_split = valid.gather(0, i_split)

        eff_gain = ds_split * torch.where(hv_split, rebal_valley_bonus, 1.0)
        do_rebal = (
            val_split
            & (ds_split > 0.0)
            & (is_dead | (eff_gain > pc_victim * split_margin))
            & (j_victim != i_split)
            & (j_partner != i_split)
        )
        do_merge = do_rebal & (~is_dead) & (wp.view(1) > 0.0)

        cand_left = C_left.gather(0, idx_split)
        cand_right = C_right.gather(0, idx_split)
        cand_v = V_star.gather(0, idx_split)

        C_curr = M_adapt.scatter(0, idx_partner, torch.where(do_merge.view(1, 1), C_merged, cur_partner))
        C_curr = C_curr.scatter(0, idx_split, torch.where(do_rebal.view(1, 1), cand_left, cur_split))
        C_curr = C_curr.scatter(0, idx_victim, torch.where(do_rebal.view(1, 1), cand_right, cur_victim))

        prev_V = prev_V.scatter(0, idx_split, torch.where(do_rebal.view(1, 1), cand_v, prev_V.gather(0, idx_split)))
        prev_V = prev_V.scatter(0, idx_victim, torch.where(do_rebal.view(1, 1), cand_v, prev_V.gather(0, idx_victim)))

    return C_curr


@dataclass
class _ReprojGraphEntry:
    graph: torch.cuda.CUDAGraph
    static_x: torch.Tensor
    static_c_in: torch.Tensor
    static_c_out: torch.Tensor


_REPROJ_GRAPH_CACHE: dict[tuple, _ReprojGraphEntry] = {}


def _get_or_capture_reproj_graph(
    k: int,
    d: int,
    sub_n: int,
    steps: int,
    use_sse: bool,
    valley_boost: float,
    rebal_valley_bonus: float,
    split_margin: float,
    robust_cap_q: float | None,
    bw_scale: float,
    metric: Literal["euclidean", "spherical"],
    half_x: bool,
    dev: torch.device,
) -> _ReprojGraphEntry:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (
        k, d, sub_n, steps, use_sse, valley_boost, rebal_valley_bonus,
        split_margin, robust_cap_q, bw_scale, metric, half_x, dev_idx,
    )
    entry = _REPROJ_GRAPH_CACHE.get(key)
    if entry is not None:
        return entry

    in_dtype = torch.float16 if half_x else torch.float32
    static_x = torch.randn(sub_n, d, device=dev, dtype=in_dtype)
    static_c_in = torch.randn(k, d, device=dev, dtype=torch.float32)

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(device=dev))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = _engine_reproject_core(
                static_x, static_c_in, steps=steps, use_sse=use_sse,
                valley_boost=valley_boost, rebal_valley_bonus=rebal_valley_bonus,
                split_margin=split_margin, robust_cap_q=robust_cap_q,
                bw_scale=bw_scale, metric=metric, half_x=half_x,
            )
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_c_out = _engine_reproject_core(
                static_x, static_c_in, steps=steps, use_sse=use_sse,
                valley_boost=valley_boost, rebal_valley_bonus=rebal_valley_bonus,
                split_margin=split_margin, robust_cap_q=robust_cap_q,
                bw_scale=bw_scale, metric=metric, half_x=half_x,
            )
    torch.cuda.current_stream(device=dev).wait_stream(s)

    entry = _ReprojGraphEntry(graph=g, static_x=static_x, static_c_in=static_c_in, static_c_out=static_c_out)
    _REPROJ_GRAPH_CACHE[key] = entry
    return entry


def warmup_reproj_graphs(
    specs: list[tuple[int, int]],
    sub_n: int = 16384,
    steps: int = 1,
    metric: Literal["euclidean", "spherical"] = "euclidean",
    half_x: bool = False,
    device: str = "cuda",
):
    dev = torch.device(device)
    for (k, d) in specs:
        _ = _get_or_capture_reproj_graph(
            k=k, d=d, sub_n=sub_n, steps=steps, use_sse=True,
            valley_boost=2.5, rebal_valley_bonus=1.25, split_margin=1.05,
            robust_cap_q=0.95, bw_scale=0.85, metric=metric, half_x=half_x, dev=dev,
        )
    torch.cuda.synchronize(dev)


@torch.no_grad()
def triton_reproject_engine_step(
    X: torch.Tensor,
    C_prev: torch.Tensor,
    sub_n: int = 16384,
    steps: int = 1,
    use_sse: bool = True,
    valley_boost: float = 2.5,
    rebal_valley_bonus: float = 1.25,
    split_margin: float = 1.05,
    robust_cap_q: float | None = 0.95,
    bw_scale: float = 0.85,
    metric: Literal["euclidean", "spherical"] = "euclidean",
    half_x: bool = False,
    use_graph: bool = True,
) -> torch.Tensor:
    """Zero-sync Ward merge-and-split reprojection step."""
    n, d = X.shape
    k = C_prev.shape[0]
    dev = X.device
    eff_robust = None if metric == "spherical" else robust_cap_q

    if n > sub_n:
        X_sub_f = X[coprime_weyl_indices(n, sub_n, dev)]
    else:
        sub_n = n
        X_sub_f = X
    X_sub_f = torch.nan_to_num(X_sub_f.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    C_in = torch.nan_to_num(C_prev.float(), nan=0.0, posinf=1e4, neginf=-1e4)

    if not use_graph:
        X_sub = X_sub_f.half() if half_x else X_sub_f
        out = _engine_reproject_core(
            X_sub, C_in, steps=steps, use_sse=use_sse,
            valley_boost=valley_boost, rebal_valley_bonus=rebal_valley_bonus,
            split_margin=split_margin, robust_cap_q=eff_robust,
            bw_scale=bw_scale, metric=metric, half_x=half_x,
        )
        return out.to(X.dtype)

    entry = _get_or_capture_reproj_graph(
        k=k, d=d, sub_n=sub_n, steps=steps, use_sse=use_sse,
        valley_boost=valley_boost, rebal_valley_bonus=rebal_valley_bonus,
        split_margin=split_margin, robust_cap_q=eff_robust,
        bw_scale=bw_scale, metric=metric, half_x=half_x, dev=dev,
    )
    entry.static_x.copy_(X_sub_f.half() if half_x else X_sub_f)
    entry.static_c_in.copy_(C_in)
    entry.graph.replay()
    return entry.static_c_out.clone().to(X.dtype)


# =====================================================================
# 5. Standalone Public Polish Functions (with CUDA Graph Baking)
# =====================================================================

def _lloyd_polish_core(
    X_sub: torch.Tensor,
    C_init: torch.Tensor,
    steps: int = 3,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    half_x: bool = False,
) -> torch.Tensor:
    """Zero-sync fixed-shape weighted Lloyd polish core (CUDA-graph safe)."""
    sub_n, _ = X_sub.shape
    k = C_init.shape[0]
    dev = X_sub.device
    eff_robust = None if metric == "spherical" else robust_cap_q

    if metric == "spherical":
        X_work = F.normalize(X_sub.float(), p=2, dim=-1)
        x_sq = torch.ones(sub_n, device=dev, dtype=torch.float32)
        C_buf = F.normalize(C_init.float(), p=2, dim=-1)
    elif metric == "poincare":
        X_work = X_sub.float()
        x_sq = X_work.square().sum(dim=1)
        C_buf = C_init.float().clone()
    else:
        X_work = X_sub.float()
        x_sq = torch.linalg.vector_norm(X_work, dim=1).square()
        C_buf = C_init.float().clone()

    X_mat = (X_work.half() if half_x else X_work).contiguous()
    ones_n = torch.ones(sub_n, device=dev, dtype=torch.float32)

    for _ in range(steps):
        if metric == "spherical":
            C_eval = F.normalize(C_buf, p=2, dim=-1)
            scores = (X_mat @ C_eval.half().T).float() if half_x else (X_work @ C_eval.T)
            assign = torch.argmax(scores, dim=1)
            w_pt = ones_n
        elif metric == "poincare":
            m_sq = C_buf.square().sum(dim=1).clamp(max=1.0 - 1e-4)
            gamma_m = 1.0 / (1.0 - m_sq).clamp(min=1e-2)
            M_sc = C_buf * gamma_m.unsqueeze(1)
            scores = (X_mat @ M_sc.half().T).float() if half_x else (X_work @ M_sc.T)
            scores = scores - (0.5 * m_sq * gamma_m) - 0.5 * x_sq.unsqueeze(1) * gamma_m.unsqueeze(0)
            max_score, assign = torch.max(scores, dim=1)
            if eff_robust is not None:
                arg = torch.clamp((-4.0 * max_score) / (1.0 - x_sq).clamp(min=1e-2), min=0.0)
                raw_d2 = torch.acosh(1.0 + arg).square()
                k_top = max(1, int(round((1.0 - eff_robust) * sub_n)))
                cap = torch.topk(raw_d2, k_top, largest=True).values[-1:].clamp(min=1e-6)
                w_pt = torch.clamp(cap / torch.clamp(raw_d2, min=1e-6), max=1.0)
            else:
                w_pt = ones_n
        else:
            c_half = 0.5 * torch.linalg.vector_norm(C_buf, dim=1).square()
            scores = ((X_mat @ C_buf.half().T).float() if half_x else (X_work @ C_buf.T)) - c_half
            max_score, assign = torch.max(scores, dim=1)
            if eff_robust is not None:
                raw_d2 = torch.clamp(x_sq - 2.0 * max_score, min=0.0)
                k_top = max(1, int(round((1.0 - eff_robust) * sub_n)))
                cap = torch.topk(raw_d2, k_top, largest=True).values[-1:].clamp(min=1e-6)
                w_pt = torch.clamp(cap / torch.clamp(raw_d2, min=1e-6), max=1.0)
            else:
                w_pt = ones_n

        _, _, _, _, _, _, _, w_sum, _, M_new, _ = sort_and_cluster_stats(
            X_mat, assign, w_pt, None, k, C_fallback=C_buf, metric=metric, compute_var=False
        )
        C_buf = torch.where((w_sum >= 1.0).unsqueeze(1), M_new, C_buf)

    return C_buf


@dataclass
class _PolishGraphEntry:
    graph: torch.cuda.CUDAGraph
    static_x: torch.Tensor
    static_c_in: torch.Tensor
    static_c_out: torch.Tensor


_POLISH_GRAPH_CACHE: dict[tuple, _PolishGraphEntry] = {}


def _get_or_capture_polish_graph(
    k: int,
    d: int,
    sub_n: int,
    steps: int,
    metric: Literal["euclidean", "spherical", "poincare"],
    robust_cap_q: float | None,
    half_x: bool,
    dev: torch.device,
) -> _PolishGraphEntry:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (k, d, sub_n, steps, metric, robust_cap_q, half_x, dev_idx)
    entry = _POLISH_GRAPH_CACHE.get(key)
    if entry is not None:
        return entry

    in_dtype = torch.float16 if half_x else torch.float32
    static_x = torch.randn(sub_n, d, device=dev, dtype=in_dtype)
    static_c_in = torch.randn(k, d, device=dev, dtype=torch.float32)
    if metric == "poincare":
        static_x, _ = to_softsign_ball(static_x, ball_scale=1.0)
        static_c_in, _ = to_softsign_ball(static_c_in, ball_scale=1.0)
        if half_x:
            static_x = static_x.half()
    elif metric == "spherical":
        static_x = F.normalize(static_x.float(), p=2, dim=-1)
        static_c_in = F.normalize(static_c_in.float(), p=2, dim=-1)
        if half_x:
            static_x = static_x.half()

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(device=dev))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = _lloyd_polish_core(
                static_x, static_c_in, steps=steps,
                metric=metric, robust_cap_q=robust_cap_q, half_x=half_x,
            )
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_c_out = _lloyd_polish_core(
                static_x, static_c_in, steps=steps,
                metric=metric, robust_cap_q=robust_cap_q, half_x=half_x,
            )
    torch.cuda.current_stream(device=dev).wait_stream(s)

    entry = _PolishGraphEntry(graph=g, static_x=static_x, static_c_in=static_c_in, static_c_out=static_c_out)
    _POLISH_GRAPH_CACHE[key] = entry
    return entry


def warmup_polish_graphs(
    specs: list[tuple[int, int]],
    sub_n: int = 16384,
    steps: int = 3,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    half_x: bool = False,
    device: str = "cuda",
):
    dev = torch.device(device)
    eff_robust = None if metric == "spherical" else robust_cap_q
    for (k, d) in specs:
        _ = _get_or_capture_polish_graph(
            k=k, d=d, sub_n=sub_n, steps=steps,
            metric=metric, robust_cap_q=eff_robust, half_x=half_x, dev=dev,
        )
    torch.cuda.synchronize(dev)


@torch.no_grad()
def kmeans_polish(
    X: torch.Tensor,
    C: torch.Tensor,
    steps: int = 3,
    sub_n: int | None = 16384,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    return_assign: bool = True,
    half_x: bool = False,
    use_graph: bool = True,
    ball_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Standalone weighted Lloyd polish for Fixed-K centroids."""
    assert X.is_cuda, "kmeans_polish requires CUDA tensor"
    n, d = X.shape
    k = C.shape[0]
    dev = X.device
    eff_robust = None if metric == "spherical" else robust_cap_q
    eff_n = n if sub_n is None else min(n, sub_n)
    C_f = F.normalize(C.float(), p=2, dim=-1) if metric == "spherical" else C.float()
    eff_ball_scale = ball_scale

    if steps > 0:
        if use_graph:
            X_sub = X[coprime_weyl_indices(n, eff_n, dev)] if eff_n < n else X
            X_sub_f = torch.nan_to_num(X_sub.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            if metric == "spherical":
                X_sub_f = F.normalize(X_sub_f, p=2, dim=-1)
            elif metric == "poincare":
                X_sub_f, eff_ball_scale = to_softsign_ball(X_sub_f, ball_scale=ball_scale)

            entry = _get_or_capture_polish_graph(
                k=k, d=d, sub_n=eff_n, steps=steps,
                metric=metric, robust_cap_q=eff_robust, half_x=half_x, dev=dev,
            )
            entry.static_x.copy_(X_sub_f.half() if half_x else X_sub_f)
            entry.static_c_in.copy_(C_f)
            entry.graph.replay()
            C_f = entry.static_c_out.clone()
        else:
            X_work, x_sq, _, eff_n, eff_ball_scale = prepare_workspace(
                X, sub_n, metric=metric, ball_scale=ball_scale, deterministic=True,
            )
            C_f, _, _, _, _ = lloyd_refine(
                X_work, x_sq, C_f, steps=steps, robust_cap_q=eff_robust,
                metric=metric, min_child_w=1.0, return_assign=False,
            )

    assign = None
    if return_assign:
        if metric == "spherical":
            X_full = F.normalize(X.float(), p=2, dim=-1)
        elif metric == "poincare":
            X_full, _ = to_softsign_ball(X.float(), ball_scale=eff_ball_scale)
        else:
            X_full = X.float()
        assign, _, _ = assign_and_weights(X_full, None, C_f, None, metric=metric, compute_dist2=False)

    return C_f.to(X.dtype), assign


@torch.no_grad()
def kfinder_polish(
    X: torch.Tensor,
    C: torch.Tensor,
    steps: int = 5,
    sub_n: int | None = 16384,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = 0.95,
    min_child_w: float = 12.0,
    return_assign: bool = True,
    ball_scale: float | None = None,
    deterministic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Standalone weighted Lloyd polish for K-Finder (supports dead/tiny cluster pruning)."""
    assert X.is_cuda, "kfinder_polish requires CUDA tensor"
    eff_robust = None if metric == "spherical" else robust_cap_q
    C_f = F.normalize(C.float(), p=2, dim=-1) if metric == "spherical" else C.float()
    eff_ball_scale = ball_scale

    if steps > 0:
        X_work, x_sq, _, _, eff_ball_scale = prepare_workspace(
            X, sub_n, metric=metric, ball_scale=ball_scale, deterministic=deterministic,
        )
        C_f, _, _, _, _ = lloyd_refine(
            X_work, x_sq, C_f, steps=steps, robust_cap_q=eff_robust,
            metric=metric, min_child_w=min_child_w, return_assign=False,
        )

    assign = None
    if return_assign:
        if metric == "spherical":
            X_full = F.normalize(X.float(), p=2, dim=-1)
        elif metric == "poincare":
            X_full, _ = to_softsign_ball(X.float(), ball_scale=eff_ball_scale)
        else:
            X_full = X.float()
        assign, _, _ = assign_and_weights(X_full, None, C_f, None, metric=metric, compute_dist2=False)

    return C_f.to(X.dtype), assign


@torch.no_grad()
def kvars_polish(
    X: torch.Tensor,
    M: torch.Tensor,
    V_diag: torch.Tensor,
    cluster_w: torch.Tensor,
    steps: int = 5,
    sub_n: int | None = 24576,
    robust_cap_q: float | None = None,
    min_child_w: float = 8.0,
    var_shrink: float = 8.0,
    var_floor: float = 1e-4,
    return_assign: bool = True,
    use_rank1: bool = True,
    rank1_shrink: float = 16.0,
    rank1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Standalone Sandwiched Diagonal + Rank-1 Hard-EM polish for K-Vars."""
    assert X.is_cuda, "kvars_polish requires CUDA tensor"
    M_f = M.float()
    V_f = V_diag.float()
    w_f = cluster_w.float()
    curr_r1 = (rank1[0].float(), rank1[1].float(), rank1[2].float()) if rank1 is not None else None

    if steps > 0:
        X_work, _, _, _, _ = prepare_workspace(X, sub_n, metric="euclidean", deterministic=True)
        g_mean = X_work.mean(dim=0, keepdim=True)
        X_c = (X_work - g_mean).contiguous()
        x_c_sq = X_c.square().sum(dim=1)
        M_c = M_f - g_mean

        if use_rank1 and curr_r1 is None:
            X2_c = X_c * X_c
            a0, wp0, _ = assign_and_weights(
                X_c, x_c_sq, M_c, robust_cap_q, metric="euclidean",
                V_diag=V_f, cluster_w=w_f, X_sq_elem=X2_c, compute_dist2=False,
            )
            Xo0, ai0, wo0, _, _, _, _, _, ws0, _, _ = sort_and_cluster_stats(
                X_c, a0, wp0, None, M_c.shape[0], C_fallback=M_c, metric="euclidean", compute_var=False
            )
            curr_r1 = estimate_rank1_whitened(
                Xo0, ai0, wo0, ws0, M_c, V_f, power_iters=3, rank1_shrink=rank1_shrink,
            )

        M_c, V_f, w_f, _, curr_r1 = lloyd_refine(
            X_c, x_c_sq, M_c, steps=steps, robust_cap_q=robust_cap_q,
            metric="euclidean", min_child_w=min_child_w, V_diag=V_f, cluster_w=w_f,
            var_shrink=var_shrink, var_floor=var_floor, return_assign=False,
            rank1=curr_r1, use_rank1=use_rank1, rank1_shrink=rank1_shrink,
        )
        M_f = M_c + g_mean

    assign = None
    if return_assign:
        assign, _, _ = assign_and_weights(
            X.float(), None, M_f, None, metric="euclidean",
            V_diag=V_f, cluster_w=w_f, compute_dist2=False, rank1=curr_r1,
        )

    return M_f.to(X.dtype), V_f.to(X.dtype), w_f, assign


@torch.no_grad()
def triton_reproject_lloyd_step(
    X: torch.Tensor,
    C_prev: torch.Tensor,
    sub_n: int = 16384,
    steps: int = 1,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    robust_cap_q: float | None = None,
    half_x: bool = False,
    use_graph: bool = True,
    ball_scale: float | None = None,
) -> torch.Tensor:
    """Slot-preserving weighted Lloyd reprojection/polish step."""
    eff_robust = None if metric == "spherical" else robust_cap_q

    C_pol, _ = kmeans_polish(
        X, C_prev, steps=max(1, steps), sub_n=sub_n, metric=metric,
        robust_cap_q=eff_robust, return_assign=False, half_x=half_x, use_graph=use_graph,
        ball_scale=ball_scale,
    )
    return C_pol

def clear_graph_caches(device: str | torch.device | None = None) -> None:
    """Drop all cached CUDA graphs and release their private memory pools."""
    
    torch.cuda.synchronize(device)
    _KMEANS_GRAPH_CACHE.clear()
    _REPROJ_GRAPH_CACHE.clear()
    _POLISH_GRAPH_CACHE.clear()
    gc.collect()
    torch.cuda.empty_cache()

# =====================================================================
# 6. Self-Test & Validation Harness
# =====================================================================


if __name__ == "__main__":
    import time
    assert torch.cuda.is_available(), "CUDA GPU required"

    def ari(yt, yp):
        kt, kp = int(yt.max()) + 1, int(yp.max()) + 1
        C = torch.bincount(yt * kp + yp, minlength=kt * kp).view(kt, kp).double()
        c2 = lambda x: x * (x - 1.0) * 0.5
        sc, sa, sb, cn = c2(C).sum().item(), c2(C.sum(1)).sum().item(), c2(C.sum(0)).sum().item(), c2(C.sum()).item()
        ex = (sa * sb) / cn
        return (sc - ex) / (0.5 * (sa + sb) - ex + 1e-12)

    g = torch.Generator(device="cuda").manual_seed(7)
    N, D, K_true = 24000, 128, 24

    Q, _ = torch.linalg.qr(torch.randn(D, D, generator=g, device="cuda"))
    eig = 8.0 * (0.98 ** torch.arange(D, device="cuda", dtype=torch.float32)) + 0.2
    centers = (torch.randn(K_true, D, generator=g, device="cuda") * eig) @ Q
    y = torch.arange(N, device="cuda") % K_true
    X = (torch.randn(N, D, generator=g, device="cuda") * (eig * 0.25)) @ Q + centers[y]

    # Warmup
    _, _, _ = kmeans_v11(X, k=K_true)
    _, _, _ = kmeans_v11(X, k=K_true, polish_steps=3)
    _, _, _ = kmeans_v11(X, k=K_true, metric="poincare")
    _, _, _, _, _ = kvars_fit(X, k_init=48)
    _, _, _ = kfinder_v11(X, k_max=64, probe_mode="deterministic")
    _, _, _ = kfinder_v11(X, k_max=64, probe_mode="tangent_noise")
    _, _, _ = kfinder_v11(X, k_max=64, polish_steps=5)
    torch.cuda.synchronize()

    for name, fn in [
        ("kmeans_v11 (unpolished)", lambda: kmeans_v11(X, k=K_true)),
        ("kmeans_v11 + polish(3)", lambda: kmeans_v11(X, k=K_true, polish_steps=3)),
        ("kmeans_v11 (poincare) + pol", lambda: kmeans_v11(X, k=K_true, metric="poincare", polish_steps=3)),
        ("kvars_fit (rank1, unpol)", lambda: kvars_fit(X, k_init=48, use_rank1=True)),
        ("kvars_fit (rank1) + pol(5)", lambda: (lambda out: (*kvars_polish(X, out[0], out[1], out[2], steps=5, rank1=out[4].get("rank1")), out[4]))(kvars_fit(X, k_init=48, use_rank1=True))),
        ("kvars_fit (diag-only)", lambda: kvars_fit(X, k_init=48, use_rank1=False)),
        ("kfinder_v11 (det)", lambda: kfinder_v11(X, k_max=64, probe_mode="deterministic")),
        ("kfinder_v11 (tangent_noise)", lambda: kfinder_v11(X, k_max=64, probe_mode="tangent_noise")),
        ("kfinder_v11 (det) + pol(5)", lambda: kfinder_v11(X, k_max=64, probe_mode="deterministic", polish_steps=5)),
        ("kfinder_v11 (poincare) + pol", lambda: kfinder_v11(X, k_max=64, metric="poincare", polish_steps=5)),
        ("kfinder_v11 (spherical) + pol", lambda: kfinder_v11(X, k_max=64, metric="spherical", polish_steps=5)),
    ]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        if name.startswith("kvars"):
            *_, yp, info = out
            kf = info["k_final"]
        else:
            _, yp, info = out
            kf = info["k"]
        print(f"{name:<30} | K*={K_true} K_found={kf:<2} | ARI={ari(y, yp):.4f} | {ms:6.2f} ms")