# =====================================================================
# manifold_engine.py: ISS Manifold Damping & Non-Deadlocking Merger
# =====================================================================
from __future__ import annotations
import math
from typing import Literal
import torch
import torch.nn.functional as F
import models.non_ml.triton_utils as tu


# ---------------------------------------------------------------------
# 1. Manifold Geodesic Updates with Boundary Deceleration
# ---------------------------------------------------------------------

@torch.no_grad()
def manifold_reproject_step(
    C: torch.Tensor,
    M: torch.Tensor,
    w_sum: torch.Tensor,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    prior_weight: float = 4.0,
) -> torch.Tensor:
    """
    Implements Lean 4 proven updates from relevantmath.md:
      1. ISS-damping: alpha = w_sum / (w_sum + prior_weight) (Theorem 2.3)
      2. Spherical Boundary Deceleration: decel = (1 - r^2), step = alpha * decel * t_tan (Theorem 1.3)
      3. Poincare Einstein Geodesic Interpolation in Klein coordinates (Theorem 4.1)
    """
    dev = C.device
    m, d = C.shape
    alpha = (w_sum / (w_sum + prior_weight).clamp(min=1e-6)).unsqueeze(1)  # ISS contraction weight

    if metric == "spherical":
        # r = <C, M>, strictly in [-1, 1]
        r = (C * M).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
        # Pullback Fisher cancellation: decel = (1 - r^2) suppresses boundary blow-up
        decel = (1.0 - r.square()).clamp(min=1e-5)
        # Tangent vector orthogonal to C: t_tan = M - <C, M> C
        t_tan = M - r * C
        # Natural gradient step on S^{D-1}
        C_step = C + (alpha * decel) * t_tan
        return F.normalize(C_step, p=2, dim=-1)

    elif metric == "poincare":
        # Transform both C and M to Klein model for exact projective linear geodesics
        def to_klein(p: torch.Tensor) -> torch.Tensor:
            p_sq = p.square().sum(dim=1, keepdim=True).clamp(max=1.0 - 1e-5)
            return (2.0 / (1.0 + p_sq)) * p

        C_k = to_klein(C)
        M_k = to_klein(M)
        # Convex combination in Klein space is exact hyperbolic barycenter
        K_new = (1.0 - alpha) * C_k + alpha * M_k
        return tu.einstein_midpoint_from_klein(K_new)

    else:
        # Euclidean affine update
        return (1.0 - alpha) * C + alpha * M


@torch.no_grad()
def lloyd_refine_manifold(
    X: torch.Tensor,
    x_sq: torch.Tensor | None,
    C_init: torch.Tensor,
    steps: int = 5,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    min_child_w: float = 2.0,
    prior_weight: float = 3.0,
    return_assign: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Lloyd iteration governed by ISS manifold damping & boundary deceleration."""
    C_curr = C_init.clone()
    k = C_curr.shape[0]

    for _ in range(max(1, steps)):
        if k == 0:
            break
        assign, w_pt, _ = tu.assign_and_weights(X, x_sq, C_curr, metric=metric, compute_dist2=False)
        X_ord, assign_i32, w_ord, _, _, _, _, w_sum, w_sum_safe, M_new, _ = tu.sort_and_cluster_stats(
            X, assign, w_pt, None, k, C_fallback=C_curr, metric=metric, compute_var=False
        )

        dead_mask = (w_sum < min_child_w)
        if dead_mask.any() and (~dead_mask).any():
            keep = ~dead_mask
            C_curr = manifold_reproject_step(C_curr[keep], M_new[keep], w_sum[keep], metric=metric, prior_weight=prior_weight)
            k = C_curr.shape[0]
        else:
            C_curr = manifold_reproject_step(C_curr, M_new, w_sum, metric=metric, prior_weight=prior_weight)

    assign_out = None
    if return_assign and k > 0:
        assign_out, _, _ = tu.assign_and_weights(X, x_sq, C_curr, metric=metric, compute_dist2=False)

    return C_curr, assign_out


# ---------------------------------------------------------------------
# 2. Greedy Non-Deadlocking Merging Engine
# ---------------------------------------------------------------------

@torch.no_grad()
def merge_unimodal_pairs_greedy(
    X_work: torch.Tensor,
    x_sq: torch.Tensor,
    is_B: torch.Tensor,
    C: torch.Tensor,
    bw_scale: float = 0.85,
    min_valley_w: float = 6.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    min_keep_w: float = 3.0,
    num_bins: int = 64,
    max_rounds: int = 24,          # Elevated from 4 to allow real collapse
    k_target_hint: int | None = None,
) -> torch.Tensor:
    """
    Replaces mutual-NN lock with greedy independent-set matching:
    Permits multiple contiguous chain merges per round and scales rounds up to 24.
    """
    dev = X_work.device
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()
    curr_C = C.clone()

    for r in range(max_rounds):
        m = curr_C.shape[0]
        if m <= 1 or (k_target_hint is not None and m <= k_target_hint):
            break

        assign, w_pt, _ = tu.assign_and_weights(X_work, x_sq, curr_C, metric=metric, compute_dist2=False)
        w_sum = torch.zeros(m, device=dev, dtype=torch.float32).scatter_add_(0, assign, w_pt)
        counts = torch.bincount(assign, minlength=m)
        alive = (counts >= 2) & (w_sum >= min_keep_w)
        if not alive.all():
            if not alive.any():
                alive[w_sum.argmax()] = True
            curr_C = curr_C[alive]
            continue

        # Compute empirical centroids
        sums = torch.zeros_like(curr_C)
        sums.index_add_(0, assign, X_work * w_pt.unsqueeze(1))
        M = sums / w_sum.clamp(min=1e-6).unsqueeze(1)
        if metric == "spherical":
            M = F.normalize(M, p=2, dim=-1)

        # Pairwise Ward distance matrix
        m_sq = (M * M).sum(dim=1)
        d2_mm = (m_sq.unsqueeze(1) + m_sq.unsqueeze(0) - 2.0 * (M @ M.T)).clamp(min=0.0)
        if metric == "poincare":
            cf = 1.0 / (1.0 - m_sq.clamp(max=1.0 - 1e-4)).clamp(min=1e-2)
            d2_mm = d2_mm * (cf.unsqueeze(1) * cf.unsqueeze(0))
        w_prod = (w_sum.unsqueeze(1) * w_sum.unsqueeze(0)) / (w_sum.unsqueeze(1) + w_sum.unsqueeze(0)).clamp(min=1e-6)
        ward_mat = (w_prod * d2_mm).masked_fill(torch.eye(m, device=dev, dtype=torch.bool), 1e30)

        # Candidate edge selection: top-3 neighbors per cluster
        top_k = min(3, m - 1)
        nb_vals, nb_idx = torch.topk(ward_mat, top_k, dim=1, largest=False)
        src_i = torch.arange(m, device=dev).unsqueeze(1).expand_as(nb_idx).reshape(-1)
        dst_j = nb_idx.reshape(-1)
        costs = nb_vals.reshape(-1)

        valid_edges = costs < 1e29
        src_i, dst_j, costs = src_i[valid_edges], dst_j[valid_edges], costs[valid_edges]
        u_e = torch.minimum(src_i, dst_j)
        v_e = torch.maximum(src_i, dst_j)
        edges, unique_map = torch.unique(torch.stack([u_e, v_e], dim=1), dim=0, return_inverse=True)
        a_ids, b_ids = edges[:, 0], edges[:, 1]

        # Evaluate valleys using softsign/clamped KDE
        val_cent, v_norm = tu._eval_edge_valleys_cent(
            X_work, assign, w_pt, is_B, M, a_ids, b_ids,
            num_bins, dist2, bw_scale=bw_scale, min_valley_w=min_valley_w,
            valley_rel_thresh=valley_rel_thresh, agree_thresh=agree_thresh,
        )
        mergeable = (~val_cent) | (v_norm < 1e-6)
        if not mergeable.any():
            curr_C = M
            break

        cand_a, cand_b = a_ids[mergeable], b_ids[mergeable]
        edge_costs = ward_mat[cand_a, cand_b]
        order = torch.argsort(edge_costs)

        # Greedy independent-set matching (no mutual-NN lock!)
        used = [False] * m
        pick_a, pick_b = [], []
        for ea, eb in zip(cand_a[order].tolist(), cand_b[order].tolist()):
            if not used[ea] and not used[eb]:
                used[ea] = used[eb] = True
                pick_a.append(ea)
                pick_b.append(eb)

        if len(pick_a) == 0:
            curr_C = M
            break

        a_m = torch.tensor(pick_a, device=dev, dtype=torch.int64)
        b_m = torch.tensor(pick_b, device=dev, dtype=torch.int64)
        wa = w_sum[a_m].unsqueeze(1)
        wb = w_sum[b_m].unsqueeze(1)
        merged = (wa * M[a_m] + wb * M[b_m]) / (wa + wb).clamp(min=1e-6)
        if metric == "spherical":
            merged = F.normalize(merged, p=2, dim=-1)
        elif metric == "poincare":
            merged = tu.einstein_midpoint_from_klein(
                (wa * tu.to_softsign_ball(M[a_m])[0] + wb * tu.to_softsign_ball(M[b_m])[0]) / (wa + wb)
            )

        keep = torch.ones(m, device=dev, dtype=torch.bool)
        keep[b_m] = False
        M[a_m] = merged
        curr_C = M[keep]

    return curr_C


# ---------------------------------------------------------------------
# 3. Complete End-to-End Manifold Pipeline
# ---------------------------------------------------------------------

@torch.no_grad()
def run_manifold_pipeline(
    X_gpu: torch.Tensor,
    metric: Literal["euclidean", "spherical", "poincare"],
    k_limit: int = 48,
    valley_rel_thresh: float = 0.08,
    bw_scale: float = 0.85,
    min_valley_w: float = 6.0,
    lloyd_steps: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    X_w, x_sq, is_B, _, eff_scale = tu.prepare_workspace(X_gpu, sub_n=16384, metric=metric, deterministic=True)

    # 1. Divisive pass
    C_sp, _ = tu.divisive_kde_loop(
        X_w, x_sq, is_B, k_limit=k_limit, metric=metric,
        bw_scale=bw_scale, min_child_w=12.0, valley_rel_thresh=valley_rel_thresh,
        num_probes=2, probe_mode="deterministic",
    )

    # 2. Non-deadlocking greedy merge
    C_mg = merge_unimodal_pairs_greedy(
        X_w, x_sq, is_B, C_sp, bw_scale=bw_scale, min_valley_w=min_valley_w,
        valley_rel_thresh=valley_rel_thresh, agree_thresh=0.30, metric=metric,
        min_keep_w=3.0, max_rounds=24,
    )

    # 3. Full-sample Manifold Reprojection Polish
    if metric == "spherical":
        X_all = F.normalize(X_gpu, p=2, dim=-1).contiguous()
        x_all_sq = torch.ones(X_all.shape[0], device=X_gpu.device, dtype=torch.float32)
    elif metric == "poincare":
        X_all, _ = tu.to_softsign_ball(X_gpu, ball_scale=eff_scale)
        x_all_sq = X_all.square().sum(dim=1)
    else:
        X_all = X_gpu
        x_all_sq = X_all.square().sum(dim=1)

    C_end, a_end = lloyd_refine_manifold(
        X_all, x_all_sq, C_mg, steps=lloyd_steps, metric=metric, prior_weight=3.0
    )
    return C_end, a_end, C_sp.shape[0], C_mg.shape[0]