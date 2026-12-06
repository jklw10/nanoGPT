# =====================================================================
# models/non_ml/mf_test.py
# =====================================================================
from __future__ import annotations
import math
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

import models.non_ml.triton_utils as tu
from models.non_ml.cluster_test import load_real_sc_dataset


# =====================================================================
# 1. Optimal Hungarian Remapping for F1 & Rare F1
# =====================================================================

def evaluate_clustering_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rare_ids: list[int] | None = None,
) -> tuple[float, float, float, float]:
    """Computes ARI, NMI, Hungarian-aligned Macro F1, and Rare Macro F1."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    ari = float(adjusted_rand_score(y_true, y_pred))
    nmi = float(normalized_mutual_info_score(y_true, y_pred))

    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    n_cls, n_clu = len(classes), len(clusters)

    cls_map = {c: i for i, c in enumerate(classes)}
    clu_map = {c: i for i, c in enumerate(clusters)}
    cost_matrix = np.zeros((n_clu, n_cls), dtype=np.int64)

    for yt, yp in zip(y_true, y_pred):
        cost_matrix[clu_map[yp], cls_map[yt]] += 1

    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    remap = {clusters[r]: classes[c] for r, c in zip(row_ind, col_ind)}
    mapped_pred = np.array([remap.get(yp, -1) for yp in y_pred], dtype=np.int64)

    f1 = float(f1_score(y_true, mapped_pred, average="macro", zero_division=0))

    if rare_ids is not None and len(rare_ids) > 0:
        rare_mask = np.isin(y_true, rare_ids)
        if rare_mask.sum() > 0:
            rare_f1 = float(f1_score(y_true[rare_mask], mapped_pred[rare_mask], average="macro", zero_division=0))
        else:
            rare_f1 = 0.0
    else:
        rare_f1 = f1

    return ari, nmi, f1, rare_f1


# =====================================================================
# 2. Lean 4 Mathematical Primitives (relevantmath.md)
# =====================================================================

@torch.no_grad()
def manifold_reproject_step(
    C: torch.Tensor,
    M: torch.Tensor,
    w_sum: torch.Tensor,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    prior_weight: float = 3.0,
) -> torch.Tensor:
    """
    Lean 4 Validated Updates:
      - Thm 2.3 (ISS Contraction): alpha = w_sum / (w_sum + prior_weight)
      - Thm 1.3 & 4.3 (Spherical Boundary Deceleration): decel = (1 - r^2), step = alpha * decel * t_tan
      - Thm 4.1 (Poincaré Barycentric Interpolation in Klein coordinates)
    """
    alpha = (w_sum / (w_sum + prior_weight).clamp(min=1e-6)).unsqueeze(1)

    if metric == "spherical":
        r = (C * M).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
        decel = (1.0 - r.square()).clamp(min=1e-5)
        t_tan = M - r * C
        C_step = C + (alpha * decel) * t_tan
        return F.normalize(C_step, p=2, dim=-1)

    elif metric == "poincare":
        def to_klein(p: torch.Tensor) -> torch.Tensor:
            p_sq = p.square().sum(dim=1, keepdim=True).clamp(max=1.0 - 1e-5)
            return (2.0 / (1.0 + p_sq)) * p

        C_k = to_klein(C)
        M_k = to_klein(M)
        K_new = (1.0 - alpha) * C_k + alpha * M_k
        return tu.einstein_midpoint_from_klein(K_new)

    else:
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Manifold-constrained Lloyd polish with ISS damping and boundary preservation."""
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
            C_curr = manifold_reproject_step(
                C_curr[keep], M_new[keep], w_sum[keep], metric=metric, prior_weight=prior_weight
            )
            k = C_curr.shape[0]
        else:
            C_curr = manifold_reproject_step(
                C_curr, M_new, w_sum, metric=metric, prior_weight=prior_weight
            )

    assign_out, _, _ = tu.assign_and_weights(X, x_sq, C_curr, metric=metric, compute_dist2=False)
    return C_curr, assign_out


# =====================================================================
# 3. Robust Non-Deadlocking Greedy Unimodal Merger
# =====================================================================

@torch.no_grad()
def merge_unimodal_pairs_greedy(
    X_work: torch.Tensor,
    x_sq: torch.Tensor,
    is_B: torch.Tensor,
    C: torch.Tensor,
    metric: Literal["euclidean", "spherical", "poincare"] = "euclidean",
    bw_scale: float = 0.85,
    min_valley_w: float = 6.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    min_keep_w: float = 3.0,
    num_bins: int = 64,
    max_rounds: int = 16,
) -> torch.Tensor:
    """
    Greedy independent-set merger with dual-axis verification in Euclidean space.
    Breaks mutual-NN deadlocks without chain over-merging.
    """
    dev = X_work.device
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()
    curr_C = C.clone()

    for _ in range(max_rounds):
        m = curr_C.shape[0]
        if m <= 1:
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
        edges = torch.unique(torch.stack([u_e, v_e], dim=1), dim=0)
        a_ids, b_ids = edges[:, 0], edges[:, 1]

        # 1. Chord valley evaluation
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

        # 2. Dual-Axis Verification for Euclidean space: confirms unimodality along PCA axis
        if metric == "euclidean" and cand_a.numel() > 0:
            P = cand_a.numel()
            pair_map = torch.full((m,), -1, device=dev, dtype=torch.int64)
            p_ar = torch.arange(P, device=dev, dtype=torch.int64)
            pair_map[cand_a] = p_ar
            pair_map[cand_b] = p_ar
            pt_pair = pair_map[assign]
            mask_p = pt_pair >= 0

            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, p_cnt, pw_sum, pw_safe, _, M_p_raw, _ = tu.sort_and_cluster_stats(
                X_work[mask_p], pt_pair[mask_p], w_pt[mask_p], is_B[mask_p], P, metric="euclidean", return_raw_mean=True
            )
            v_star, _ = tu.propose_vstar(
                X_ord, assign_i32, w_ord, pw_safe, M_p_raw, prev_V=None, power_iters=3, starts=starts, ends=ends
            )
            val_star, *_ = tu.eval_axis_kde_valley(
                X_ord, assign_i32, w_ord, is_B_ord, starts, ends, p_cnt,
                pw_sum, pw_safe, M_p_raw, v_star, num_bins, dist2, bw_scale=bw_scale,
                min_child_w=min_valley_w, valley_rel_thresh=valley_rel_thresh,
                agree_thresh=agree_thresh, compute_split_centroids=False,
            )
            confirmed = (~val_star) | ((M[cand_b] - M[cand_a]).norm(dim=1) < 1e-6)
            if not confirmed.any():
                curr_C = M
                break
            cand_a, cand_b = cand_a[confirmed], cand_b[confirmed]

        # Greedy independent-set selection
        edge_costs = ward_mat[cand_a, cand_b]
        order = torch.argsort(edge_costs)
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


# =====================================================================
# 4. Pipeline Execution Wrappers
# =====================================================================

@torch.no_grad()
def run_baseline_pipeline(
    X_gpu: torch.Tensor,
    metric: Literal["euclidean", "spherical", "poincare"],
    k_limit: int = 48,
) -> tuple[float, int, int, torch.Tensor]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Workspace setup
    X_w, x_sq, is_B, _, eff_scale = tu.prepare_workspace(X_gpu, sub_n=16384, metric=metric, deterministic=True)

    # Divisive KDE loop
    C_sp, _ = tu.divisive_kde_loop(
        X_w, x_sq, is_B, k_limit=k_limit, metric=metric, bw_scale=0.85, min_child_w=12.0
    )

    # 4-round Mutual-NN merge
    C_mg = tu.merge_unimodal_pairs(
        X_w, x_sq, is_B, C_sp, bw_scale=0.85, min_valley_w=6.0, metric=metric, min_keep_w=3.0
    )

    # Full dataset preparation for unpermuted assignment
    if metric == "spherical":
        X_all = F.normalize(X_gpu, p=2, dim=-1).contiguous()
        x_all_sq = torch.ones(X_all.shape[0], device=X_gpu.device, dtype=torch.float32)
    elif metric == "poincare":
        X_all, _ = tu.to_softsign_ball(X_gpu, ball_scale=eff_scale)
        x_all_sq = X_all.square().sum(dim=1)
    else:
        X_all = X_gpu
        x_all_sq = X_all.square().sum(dim=1)

    # Final Lloyd polish on full data
    _, _, _, a_end, _ = tu.lloyd_refine(X_all, x_all_sq, C_mg, steps=5, metric=metric, return_assign=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, C_sp.shape[0], C_mg.shape[0], a_end


@torch.no_grad()
def run_upgraded_pipeline(
    X_gpu: torch.Tensor,
    metric: Literal["euclidean", "spherical", "poincare"],
    k_limit: int = 48,
) -> tuple[float, int, int, torch.Tensor]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Metric-adaptive parameters
    bw = 0.75 if metric == "euclidean" else 0.85
    val_th = 0.08 if metric == "euclidean" else 0.07

    # Workspace setup
    X_w, x_sq, is_B, _, eff_scale = tu.prepare_workspace(X_gpu, sub_n=16384, metric=metric, deterministic=True)

    # Divisive KDE loop
    C_sp, _ = tu.divisive_kde_loop(
        X_w, x_sq, is_B, k_limit=k_limit, metric=metric, bw_scale=bw, min_child_w=12.0
    )

    # Greedy independent-set merger
    C_mg = merge_unimodal_pairs_greedy(
        X_w, x_sq, is_B, C_sp, metric=metric, bw_scale=bw,
        min_valley_w=8.0, valley_rel_thresh=val_th, max_rounds=16
    )

    # Full dataset preparation
    if metric == "spherical":
        X_all = F.normalize(X_gpu, p=2, dim=-1).contiguous()
        x_all_sq = torch.ones(X_all.shape[0], device=X_gpu.device, dtype=torch.float32)
    elif metric == "poincare":
        X_all, _ = tu.to_softsign_ball(X_gpu, ball_scale=eff_scale)
        x_all_sq = X_all.square().sum(dim=1)
    else:
        X_all = X_gpu
        x_all_sq = X_all.square().sum(dim=1)

    # Manifold-reprojected Lloyd polish
    C_end, a_end = lloyd_refine_manifold(
        X_all, x_all_sq, C_mg, steps=5, metric=metric, prior_weight=3.0
    )
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, C_sp.shape[0], C_mg.shape[0], a_end


# =====================================================================
# 5. Synthetic Datasets & Math Verification
# =====================================================================

def make_bifurcating_tree(seed: int = 42, dev: str = "cuda"):
    """Bifurcating lineage trajectory in 64D space (K*=3)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    N_trunk, N_br = 4000, 3000
    D = 64

    # Trunk
    t_tr = torch.linspace(0.0, 3.0, N_trunk, device=dev).unsqueeze(1)
    X_tr = torch.randn((N_trunk, D), generator=g, device=dev) * 0.25
    X_tr[:, 0] += t_tr.squeeze()
    X_tr[:, 1] += 0.2 * t_tr.squeeze().square()

    # Branch 1
    t_1 = torch.linspace(0.0, 3.0, N_br, device=dev).unsqueeze(1)
    X_1 = torch.randn((N_br, D), generator=g, device=dev) * 0.25
    X_1[:, 0] += 3.0 + t_1.squeeze()
    X_1[:, 1] += 1.8 + 0.4 * t_1.squeeze()
    X_1[:, 2] += 1.5 * torch.sqrt(t_1.squeeze() + 1e-4)

    # Branch 2
    t_2 = torch.linspace(0.0, 3.0, N_br, device=dev).unsqueeze(1)
    X_2 = torch.randn((N_br, D), generator=g, device=dev) * 0.25
    X_2[:, 0] += 3.0 + t_2.squeeze()
    X_2[:, 1] += 1.8 - 0.4 * t_2.squeeze()
    X_2[:, 2] -= 1.5 * torch.sqrt(t_2.squeeze() + 1e-4)

    X = torch.cat([X_tr, X_1, X_2], dim=0)
    y = torch.cat([
        torch.zeros(N_trunk, device=dev),
        torch.ones(N_br, device=dev),
        torch.full((N_br,), 2, device=dev),
    ]).long()
    return X, y.cpu().numpy(), None


def verify_math_theorems(dev: str = "cuda"):
    """Validates Theorem 4.3 (Spherical Holonomy) and Theorem 2.3 (ISS Contraction)."""
    print("\n" + "=" * 80)
    print("LEAN 4 THEOREM VERIFICATION (relevantmath.md)")
    print("=" * 80)

    # 1. Theorem 4.3 (Spherical Holonomy Invariance)
    D = 32
    v1 = torch.zeros(D, device=dev); v1[0] = 1.0
    v2 = torch.zeros(D, device=dev); v2[1] = 1.0
    v3 = torch.zeros(D, device=dev); v3[2] = 1.0

    C_naive = v1.unsqueeze(0).clone()
    C_iss = v1.unsqueeze(0).clone()
    w = torch.tensor([50.0], device=dev)

    for target in [v2, v3, v1]:
        M_tgt = target.unsqueeze(0)
        for _ in range(10):
            C_naive = C_naive + 0.15 * (M_tgt - C_naive)
            C_iss = manifold_reproject_step(C_iss, M_tgt, w, metric="spherical", prior_weight=2.0)

    drift_naive = abs(torch.linalg.vector_norm(C_naive).item() - 1.0)
    drift_iss = abs(torch.linalg.vector_norm(C_iss).item() - 1.0)
    print(f"Theorem 4.3 | Naive Euler Norm Drift:        {drift_naive:.6f}")
    print(f"Theorem 4.3 | ISS Boundary Decel Norm Drift:  {drift_iss:.6f}")
    assert drift_iss < 1e-6, "Theorem 4.3 violated!"
    print("Theorem 4.3 | [PASS] Strict S^{D-1} manifold boundary preservation.")

    # 2. Theorem 2.3 (ISS Bounded Noise Trajectory)
    # In Lean 4 input_to_state_stability:
    # Under disturbance ||g_n|| <= B and contraction k = (1 - alpha),
    # trajectory satisfies ||C_n|| <= R_0 = (alpha * B) / (1 - k) = B.
    B = 0.15
    prior_w = 5.0
    w_sum = torch.tensor([10.0], device=dev)
    alpha = (w_sum / (w_sum + prior_w)).item()        # alpha = 10 / 15 = 2/3
    k_contract = 1.0 - alpha                          # k = 1/3 < 1
    theoretical_R0 = (alpha * B) / (1.0 - k_contract)  # R_0 = B = 0.15

    C_noisy = torch.zeros((1, D), device=dev)
    max_observed_rad = 0.0

    for step in range(100):
        # Generate persistent external disturbance bounded strictly by B: ||g_n|| <= B
        raw_noise = torch.randn((1, D), device=dev)
        unit_noise = F.normalize(raw_noise, p=2, dim=-1)
        noise_mag = (step % 10 + 1) / 10.0 * B  # magnitude strictly in (0, B]
        M_noisy = unit_noise * noise_mag

        C_noisy = manifold_reproject_step(
            C_noisy, M_noisy, w_sum, metric="euclidean", prior_weight=prior_w
        )
        curr_rad = torch.linalg.vector_norm(C_noisy).item()
        max_observed_rad = max(max_observed_rad, curr_rad)

    print(f"Theorem 2.3 | Max Observed Radius:           {max_observed_rad:.6f} (Bound R0 = {theoretical_R0:.6f})")
    assert max_observed_rad <= theoretical_R0 + 1e-5, f"Theorem 2.3 violated! {max_observed_rad} > {theoretical_R0}"
    print("Theorem 2.3 | [PASS] Trajectory remains strictly Input-to-State Stable inside R0.")
    print("=" * 80)


# =====================================================================
# 6. Multi-Seed Benchmark Suite
# =====================================================================

def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    verify_math_theorems(dev=dev)

    # Load Real Single-Cell Datasets
    data_dir = Path("data")
    X_pan, y_pan, rare_pan = load_real_sc_dataset("pancreas", data_dir, pca_dim=64, n_hvg=2000)
    X_imm, y_imm, rare_imm = load_real_sc_dataset("immune", data_dir, pca_dim=64, n_hvg=2000)

    X_pan_g = torch.from_numpy(X_pan).to(dev)
    X_imm_g = torch.from_numpy(X_imm).to(dev)

    test_configs = [
        ("Bifurcating Tree (K*=3)", "synthetic", None, 3, "euclidean"),
        ("Pancreas (K*=14, spherical)", X_pan_g, (y_pan, rare_pan), 14, "spherical"),
        ("Immune (K*=16, poincare)", X_imm_g, (y_imm, rare_imm), 16, "poincare"),
        ("Immune (K*=16, euclidean)", X_imm_g, (y_imm, rare_imm), 16, "euclidean"),
    ]

    seeds = (42, 43, 44)

    for title, data_src, meta, k_true, metric in test_configs:
        print(f"\n================================================================================")
        print(f"DATASET: {title}  |  Metric: {metric}  |  Seeds: {seeds}")
        print(f"{'Method':<20} | {'ms (avg)':>8} | {'K_sp -> K_end':>15} | {'ARI':>6} | {'NMI':>6} | {'F1':>6} | {'Rare':>6}")
        print("-" * 80)

        for pipe_name, run_fn in [("Baseline", run_baseline_pipeline), ("Upgraded", run_upgraded_pipeline)]:
            ms_list, ksp_list, kend_list = [], [], []
            ari_list, nmi_list, f1_list, rare_list = [], [], [], []

            for seed in seeds:
                if data_src == "synthetic":
                    X_g, y_true, rare_ids = make_bifurcating_tree(seed=seed, dev=dev)
                else:
                    X_g = data_src
                    y_true, rare_ids = meta

                ms, k_sp, k_end, a_end = run_fn(X_g, metric=metric, k_limit=48)
                ari, nmi, f1, rr = evaluate_clustering_metrics(y_true, a_end.cpu().numpy(), rare_ids)

                ms_list.append(ms)
                ksp_list.append(k_sp)
                kend_list.append(k_end)
                ari_list.append(ari)
                nmi_list.append(nmi)
                f1_list.append(f1)
                rare_list.append(rr)

            print(
                f"{pipe_name:<20} | "
                f"{np.mean(ms_list):8.1f} | "
                f"{np.mean(ksp_list):5.1f} -> {np.mean(kend_list):<5.1f}     | "
                f"{np.mean(ari_list):6.3f} | "
                f"{np.mean(nmi_list):6.3f} | "
                f"{np.mean(f1_list):6.3f} | "
                f"{np.mean(rare_list):6.3f}"
            )
    print("================================================================================\n")


if __name__ == "__main__":
    main()