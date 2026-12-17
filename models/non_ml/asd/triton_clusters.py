from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from triton_utils import (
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
)


# =====================================================================
# 1. Algorithm A: Fixed-K K-Means (Unpolished + CUDA Graph Baking)
# =====================================================================
def _kmeans_v11_core(
    X_sub: torch.Tensor,
    k: int,
    spherical: bool = False,
    robust_cap_q: float | None = None,
    bw_scale: float = 0.65,
    half_x: bool = False,
) -> torch.Tensor:
    """Zero-sync static-shape Fixed-K divisive init core (CUDA-graph safe, no Lloyd polish)."""
    sub_n, d = X_sub.shape
    dev = X_sub.device
    eff_robust = None if spherical else robust_cap_q

    X_work = F.normalize(X_sub.float(), p=2, dim=-1) if spherical else X_sub.float()
    X_mat = (X_work.half() if half_x else X_work).contiguous()
    x_sq = (
        torch.ones(sub_n, device=dev, dtype=torch.float32)
        if spherical
        else torch.linalg.vector_norm(X_work, dim=1).square()
    )

    m_vec = X_work.mean(dim=0, keepdim=True)
    if spherical:
        v = torch.randn((1, d), device=dev, dtype=torch.float32)
        v = v / (v.norm() + 1e-9)
        for _ in range(4):
            v = (X_work @ v.T).T @ X_work
            v = v / (v.norm() + 1e-9)
        C0 = torch.where(m_vec.norm() < 1e-3, v, F.normalize(m_vec, p=2, dim=-1))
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
    is_B = ((torch.arange(sub_n, device=dev) & 1) == 1).float()

    ones_n = torch.ones(sub_n, device=dev, dtype=torch.float32)
    zeros_1 = torch.zeros(1, device=dev, dtype=torch.float32)
    buf1 = torch.empty(sub_n, device=dev, dtype=torch.float32)
    buf2 = torch.empty(sub_n, device=dev, dtype=torch.float32)
    proj_buf = torch.empty(sub_n, device=dev, dtype=torch.float32)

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

        if spherical:
            C_eval = F.normalize(C_curr, p=2, dim=-1)
            scores = (X_mat @ C_eval.half().T).float() if half_x else (X_work @ C_eval.T)
            scores = scores.masked_fill(~act_m.unsqueeze(0), -1e9)
            _, assign = torch.max(scores, dim=1)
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
            X_mat, assign, w_pt, is_B, m, C_fallback=C_curr, spherical=spherical, compute_var=False, return_raw_mean=True
        )

        V_star, _ = propose_vstar(
            X_ord, assign_i32, w_ord, starts, ends, w_sum_safe, M_raw,
            prev_V=pv_curr, power_iters=3, gen=None, buf1=buf1, buf2=buf2,
        )
        valid_sp, can_bisect, _, delta_sse, C_left, C_right = eval_axis_kde_valley(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, V_star, num_bins, dist2, bw_scale,
            min_child_w, valley_rel_thresh, agree_thresh,
            allow_bisect_fallback=True, compute_split_centroids=True, proj_buf=proj_buf,
        )
        if spherical:
            C_left = F.normalize(C_left, p=2, dim=-1)
            C_right = F.normalize(C_right, p=2, dim=-1)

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
    spherical: bool,
    robust_cap_q: float | None,
    bw_scale: float,
    half_x: bool,
    dev: torch.device,
) -> _KmeansGraphEntry:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (k, d, sub_n, spherical, robust_cap_q, bw_scale, half_x, dev_idx)
    entry = _KMEANS_GRAPH_CACHE.get(key)
    if entry is not None:
        return entry

    in_dtype = torch.float16 if half_x else torch.float32
    static_in = torch.randn(sub_n, d, device=dev, dtype=in_dtype)

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(device=dev))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = _kmeans_v11_core(
                static_in, k=k, spherical=spherical,
                robust_cap_q=robust_cap_q, bw_scale=bw_scale, half_x=half_x,
            )
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_out = _kmeans_v11_core(
                static_in, k=k, spherical=spherical,
                robust_cap_q=robust_cap_q, bw_scale=bw_scale, half_x=half_x,
            )
    torch.cuda.current_stream(device=dev).wait_stream(s)

    entry = _KmeansGraphEntry(graph=g, static_in=static_in, static_out=static_out)
    _KMEANS_GRAPH_CACHE[key] = entry
    return entry


def warmup_kmeans_graphs(
    specs: list[tuple[int, int]],
    sub_n: int = 16384,
    spherical: bool = False,
    robust_cap_q: float | None = None,
    bw_scale: float = 0.65,
    half_x: bool = False,
    device: str = "cuda",
):
    dev = torch.device(device)
    eff_robust = None if spherical else robust_cap_q
    for (k, d) in specs:
        _ = _get_or_capture_kmeans_graph(
            k=k, d=d, sub_n=sub_n, spherical=spherical,
            robust_cap_q=eff_robust, bw_scale=bw_scale, half_x=half_x, dev=dev,
        )
    torch.cuda.synchronize(dev)



@torch.no_grad()
def kmeans_v11(
    X: torch.Tensor,
    k: int,
    sub_n: int | None = 16384,
    spherical: bool = False,
    robust_cap_q: float | None = None,
    bw_scale: float = 0.65,
    seed: int = 0,
    return_assign: bool = True,
    half_x: bool = False,
    use_graph: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
    """Fixed-K divisive KDE clustering (unpolished; call kmeans_polish separately if desired)."""
    assert X.is_cuda, "kmeans_v11 requires CUDA tensor"
    n, d = X.shape
    dev = X.device
    eff_robust = None if spherical else robust_cap_q
    eff_n = n if sub_n is None else min(n, sub_n)

    gen = torch.Generator(device=dev).manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=dev)[:eff_n]
    X_sub_f = torch.nan_to_num(X[perm].float(), nan=0.0, posinf=1e4, neginf=-1e4)
    if spherical:
        X_sub_f = F.normalize(X_sub_f, p=2, dim=-1)
    X_sub_in = X_sub_f.half() if half_x else X_sub_f

    if use_graph:
        entry = _get_or_capture_kmeans_graph(
            k=k, d=d, sub_n=eff_n, spherical=spherical,
            robust_cap_q=eff_robust, bw_scale=bw_scale, half_x=half_x, dev=dev,
        )
        entry.static_in.copy_(X_sub_in)
        entry.graph.replay()
        C = entry.static_out.clone()
    else:
        C = _kmeans_v11_core(
            X_sub_in, k=k, spherical=spherical,
            robust_cap_q=eff_robust, bw_scale=bw_scale, half_x=half_x,
        )

    split_rounds = max(1, int(math.ceil(math.log2(max(2, k)))))
    assign = None
    if return_assign:
        X_full = F.normalize(X.float(), p=2, dim=-1) if spherical else X.float()
        assign, _, _ = assign_and_weights(X_full, None, C, None, spherical, compute_dist2=False)

    return C.to(X.dtype), assign, {"split_rounds": int(split_rounds), "k": int(C.shape[0])}


# =====================================================================
# 2. Algorithm B: K-Vars (Unpolished)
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
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """K-Vars fit (unpolished post-merge; call kvars_polish separately if desired)."""
    assert X.is_cuda, "kvars_fit requires CUDA tensor"
    X_work, x_sq, is_B, eff_n = prepare_workspace(X, sub_n, spherical=False, seed=seed)

    C_init, _, _, _ = divisive_kde_loop(
        X_work, x_sq, is_B, k_limit=k_init, spherical=False,
        robust_cap_q=robust_cap_q, bw_scale=0.65, min_child_w=min_child_w,
        valley_rel_thresh=0.05, agree_thresh=0.20, num_probes=1, force_to_k=True,
        valley_boost=2.5, seed=seed,
    )

    assign0, w_pt0, _ = assign_and_weights(
        X_work, x_sq, C_init, robust_cap_q, spherical=False,
        compute_dist2=(robust_cap_q is not None),
    )
    _, _, _, _, _, _, _, w_sum0, _, M, V_diag = sort_and_cluster_stats(
        X_work, assign0, w_pt0, None, C_init.shape[0], C_fallback=C_init,
        compute_var=True, var_shrink=var_shrink, var_floor=var_floor,
    )
    cluster_w = w_sum0 / w_sum0.sum().clamp(min=1e-9)
    k_start = M.shape[0]

    g_mean = X_work.mean(dim=0, keepdim=True)
    X_shift = X_work - g_mean
    X2_shift = X_shift * X_shift
    X2_raw = X_work * X_work
    precomp = (g_mean, X_shift, X2_shift, X2_raw)

    M, V_diag, cluster_w, _ = lloyd_refine(
        X_work, x_sq, M, steps=em_iters, robust_cap_q=robust_cap_q, spherical=False,
        min_child_w=min_child_w, V_diag=V_diag, cluster_w=cluster_w,
        var_shrink=var_shrink, var_floor=var_floor, precomp=precomp, return_assign=False,
    )

    if auto_merge and M.shape[0] > 1:
        M, V_diag, cluster_w = merge_colliding_gaussians(
            X_work, x_sq, M, V_diag, cluster_w,
            collide_drop_thresh=collide_drop_thresh, em_steps_per_round=1,
            robust_cap_q=robust_cap_q, min_child_w=min_child_w,
            var_shrink=var_shrink, var_floor=var_floor, precomp=precomp,
        )

    assign_full, _, _ = assign_and_weights(
        X.float(), None, M, None, False, V_diag=V_diag, cluster_w=cluster_w, compute_dist2=False
    )
    info = {"k_init": int(k_start), "k_final": int(M.shape[0]), "eff_n": int(eff_n)}
    return M.to(X.dtype), V_diag.to(X.dtype), cluster_w, assign_full, info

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
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Warm-started K-Vars reprojection: adapts (M, V_diag, weights) and K to drifted data."""
    assert X.is_cuda, "kvars_reproject_step requires CUDA tensor"
    X_work, x_sq, is_B, eff_n = prepare_workspace(X, sub_n, spherical=False, seed=seed)
    dev = X_work.device

    g_mean = X_work.mean(dim=0, keepdim=True)
    X_shift = X_work - g_mean
    X2_shift = X_shift * X_shift
    X2_raw = X_work * X_work
    precomp = (g_mean, X_shift, X2_shift, X2_raw)

    total_steps = max(1, em_iters)
    M, V_diag, cluster_w, _ = lloyd_refine(
        X_work, x_sq, M_prev.float(), steps=1,
        robust_cap_q=robust_cap_q, spherical=False, min_child_w=min_child_w,
        V_diag=V_prev.float(), cluster_w=w_prev.float(),
        var_shrink=var_shrink, var_floor=var_floor, precomp=precomp, return_assign=False,
    )

    did_split = False
    eff_k_max = max(M_prev.shape[0] * 2, 64) if k_max is None else k_max
    if allow_split and M.shape[0] < eff_k_max:
        m = M.shape[0]
        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, M, robust_cap_q, spherical=False,
            V_diag=V_diag, cluster_w=cluster_w, X_sq_elem=X2_raw,
            compute_dist2=(robust_cap_q is not None),
        )
        X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, _, M_raw, _ = sort_and_cluster_stats(
            X_work, assign, w_pt, is_B, m, C_fallback=M, spherical=False, compute_var=False, return_raw_mean=True
        )
        num_bins = 64
        idx_b = torch.arange(num_bins, device=dev, dtype=torch.float32)
        dist2 = (idx_b.unsqueeze(0) - idx_b.unsqueeze(1)).square()
        gen_split = torch.Generator(device=dev).manual_seed(seed + 101)

        valid_sp, _, _, delta_sse, C_left, C_right, _ = detect_valleys_multiprobe(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, torch.zeros_like(M), num_bins, dist2, bw_scale=0.80,
            min_child_w=max(min_child_w, 12.0), valley_rel_thresh=0.08, agree_thresh=0.30,
            num_probes=1, spherical=False, gen=gen_split, allow_bisect_fallback=False,
        )
        if valid_sp.any():
            budget = eff_k_max - m
            b_pick = min(int(valid_sp.sum().item()), budget)
            rank_score = torch.where(valid_sp, delta_sse, torch.zeros_like(delta_sse))
            _, top_ids = torch.topk(rank_score, b_pick, largest=True)
            top_ids = top_ids[valid_sp[top_ids]]
            if top_ids.numel() > 0:
                did_split = True
                split_mask = torch.zeros(m, device=dev, dtype=torch.bool)
                split_mask[top_ids] = True
                M = torch.cat([M[~split_mask], C_left[top_ids], C_right[top_ids]], dim=0)
                V_diag = torch.cat([V_diag[~split_mask], V_diag[top_ids], V_diag[top_ids]], dim=0)
                half_w = 0.5 * cluster_w[top_ids]
                cluster_w = torch.cat([cluster_w[~split_mask], half_w, half_w], dim=0)
                cluster_w = cluster_w / cluster_w.sum().clamp(min=1e-9)

    rem_steps = max(2, total_steps - 1) if did_split else max(0, total_steps - 1)
    if rem_steps > 0:
        M, V_diag, cluster_w, _ = lloyd_refine(
            X_work, x_sq, M, steps=rem_steps,
            robust_cap_q=robust_cap_q, spherical=False, min_child_w=min_child_w,
            V_diag=V_diag, cluster_w=cluster_w,
            var_shrink=var_shrink, var_floor=var_floor, precomp=precomp, return_assign=False,
        )

    if auto_merge and M.shape[0] > 1:
        M, V_diag, cluster_w = merge_colliding_gaussians(
            X_work, x_sq, M, V_diag, cluster_w,
            collide_drop_thresh=collide_drop_thresh, em_steps_per_round=1,
            robust_cap_q=robust_cap_q, min_child_w=min_child_w,
            var_shrink=var_shrink, var_floor=var_floor, precomp=precomp,
        )

    assign_full, _, _ = assign_and_weights(
        X.float(), None, M, None, False, V_diag=V_diag, cluster_w=cluster_w, compute_dist2=False
    )
    info = {"k_in": int(M_prev.shape[0]), "k_final": int(M.shape[0]), "eff_n": int(eff_n)}
    return M.to(X.dtype), V_diag.to(X.dtype), cluster_w, assign_full, info
@torch.no_grad()
def kvars_predict(X: torch.Tensor, M: torch.Tensor, V_diag: torch.Tensor, cluster_w: torch.Tensor) -> torch.Tensor:
    assign, _, _ = assign_and_weights(
        X.float(), None, M.float(), None, False, V_diag=V_diag.float(), cluster_w=cluster_w, compute_dist2=False
    )
    return assign


# =====================================================================
# 3. Algorithm C: K-Finder (Unpolished)
# =====================================================================

@torch.no_grad()
def kfinder_v11(
    X: torch.Tensor,
    k_max: int = 128,
    sub_n: int = 16384,
    spherical: bool = False,
    robust_cap_q: float | None = 0.95,
    bw_scale: float = 0.85,
    min_child_w: float = 12.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    num_probes: int = 2,
    merge_check: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, int, torch.Tensor, dict]:
    """Automatic K-Finder (unpolished; call kfinder_polish separately if desired)."""
    assert X.is_cuda, "kfinder_v11 requires CUDA tensor"
    if spherical:
        robust_cap_q = None

    X_work, x_sq, is_B, eff_n = prepare_workspace(X, sub_n, spherical, seed)

    C, split_rounds, num_bins, dist2 = divisive_kde_loop(
        X_work, x_sq, is_B, k_limit=k_max, spherical=spherical,
        robust_cap_q=robust_cap_q, bw_scale=bw_scale, min_child_w=min_child_w,
        valley_rel_thresh=valley_rel_thresh, agree_thresh=agree_thresh,
        num_probes=num_probes, force_to_k=False, seed=seed,
    )

    k_pre_merge = C.shape[0]
    if merge_check and C.shape[0] > 1:
        gen_merge = torch.Generator(device=X_work.device).manual_seed(seed + 202)
        C = merge_unimodal_pairs(
            X_work, x_sq, is_B, C, num_bins, dist2, bw_scale,
            min_child_w, valley_rel_thresh, agree_thresh, robust_cap_q, spherical,
            gen=gen_merge,
        )

    X_full = F.normalize(X.float(), p=2, dim=-1) if spherical else X.float()
    assign_full, _, _ = assign_and_weights(X_full, None, C, None, spherical, compute_dist2=False)

    info = {
        "k_pre_merge": int(k_pre_merge),
        "k_final": int(C.shape[0]),
        "split_rounds": int(split_rounds),
        "eff_n": int(eff_n),
    }
    return C.to(X.dtype), int(C.shape[0]), assign_full, info


@torch.no_grad()
def kfinder_reproject_step(
    X: torch.Tensor,
    C_prev: torch.Tensor,
    k_max: int = 128,
    sub_n: int = 16384,
    spherical: bool = False,
    robust_cap_q: float | None = 0.95,
    bw_scale: float = 0.85,
    min_child_w: float = 12.0,
    valley_rel_thresh: float = 0.08,
    agree_thresh: float = 0.30,
    num_probes: int = 2,
    split_rounds: int = 2,
    merge_check: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, int, torch.Tensor, dict]:
    """Warm-started K-Finder reprojection (unpolished; call kfinder_polish separately if desired)."""
    assert X.is_cuda, "kfinder_reproject_step requires CUDA tensor"
    if spherical:
        robust_cap_q = None

    X_work, x_sq, is_B, eff_n = prepare_workspace(X, sub_n, spherical, seed)
    dev = X_work.device

    num_bins = 64
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()

    C = F.normalize(C_prev.float(), p=2, dim=-1) if spherical else C_prev.float().clone()
    prev_V = torch.zeros_like(C)

    performed_splits = 0
    for _ in range(split_rounds):
        m = C.shape[0]
        if m >= k_max:
            break
        assign, w_pt, _ = assign_and_weights(
            X_work, x_sq, C, robust_cap_q, spherical, compute_dist2=(robust_cap_q is not None)
        )
        X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f, w_sum, w_sum_safe, M, M_raw, _ = sort_and_cluster_stats(
            X_work, assign, w_pt, is_B, m, C_fallback=C, spherical=spherical, compute_var=False, return_raw_mean=True
        )
        gen_split = torch.Generator(device=dev).manual_seed(seed + 101)
        valid_sp, _, _, delta_sse, C_left, C_right, V_star = detect_valleys_multiprobe(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, prev_V, num_bins, dist2, bw_scale,
            min_child_w, valley_rel_thresh, agree_thresh, num_probes, spherical,
            gen=gen_split, allow_bisect_fallback=False,
        )
        if not valid_sp.any():
            C = M
            break

        performed_splits += 1
        budget = k_max - m
        b_pick = min(int(valid_sp.sum().item()), budget, max(1, min(16, m)))
        rank_score = torch.where(valid_sp, delta_sse, torch.zeros_like(delta_sse))
        _, top_ids = torch.topk(rank_score, b_pick, largest=True)
        top_ids = top_ids[valid_sp[top_ids]]
        if top_ids.numel() == 0:
            C = M
            break

        split_mask = torch.zeros(m, device=dev, dtype=torch.bool)
        split_mask[top_ids] = True
        C = torch.cat([M[~split_mask], C_left[top_ids], C_right[top_ids]], dim=0)
        prev_V = torch.cat([prev_V[~split_mask], V_star[top_ids], V_star[top_ids]], dim=0)

    if merge_check and C.shape[0] > 1:
        gen_merge = torch.Generator(device=dev).manual_seed(seed + 202)
        C = merge_unimodal_pairs(
            X_work, x_sq, is_B, C, num_bins, dist2, bw_scale,
            min_child_w, valley_rel_thresh, agree_thresh, robust_cap_q, spherical,
            gen=gen_merge,
        )

    X_full = F.normalize(X.float(), p=2, dim=-1) if spherical else X.float()
    assign_full, _, _ = assign_and_weights(X_full, None, C, None, spherical, compute_dist2=False)

    info = {
        "k_in": int(C_prev.shape[0]),
        "k_final": int(C.shape[0]),
        "split_rounds": int(performed_splits),
        "eff_n": int(eff_n),
    }
    return C.to(X.dtype), int(C.shape[0]), assign_full, info


# =====================================================================
# 4. Ward Merge-and-Split Reprojection (Unpolished + CUDA Graph Baking)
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
    spherical: bool = False,
    half_x: bool = False,
) -> torch.Tensor:
    """Zero-sync fixed-shape Ward Merge-and-Split reprojection core (CUDA-graph safe, no polish)."""
    sub_n, d = X_sub.shape
    k = C_prev.shape[0]
    dev = X_sub.device
    eff_robust = None if spherical else robust_cap_q

    X_work = F.normalize(X_sub.float(), p=2, dim=-1) if spherical else X_sub.float()
    X_mat = (X_work.half() if half_x else X_work).contiguous()
    x_sub_sq = (
        torch.ones(sub_n, device=dev, dtype=torch.float32)
        if spherical
        else torch.linalg.vector_norm(X_work, dim=1).square()
    )

    C_curr = F.normalize(C_prev.float(), p=2, dim=-1) if spherical else C_prev.float().clone()
    prev_V = torch.zeros((k, d), device=dev, dtype=torch.float32)

    num_bins = 64
    idx = torch.arange(num_bins, device=dev, dtype=torch.float32)
    dist2 = (idx.unsqueeze(0) - idx.unsqueeze(1)).square()
    is_B = ((torch.arange(sub_n, device=dev) & 1) == 1).float()

    eye_k = torch.eye(k, device=dev, dtype=torch.bool)
    ar_k = torch.arange(k, device=dev)
    ones_n = torch.ones(sub_n, device=dev, dtype=torch.float32)

    for _ in range(steps):
        if spherical:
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
            X_mat, assign, w_pt, is_B, k, C_fallback=C_curr, spherical=spherical, compute_var=False, return_raw_mean=True
        )
        has_pts = cnt_f >= 1.0

        V_star, _ = propose_vstar(
            X_ord, assign_i32, w_ord, starts, ends, w_sum_safe, M_raw,
            prev_V=prev_V, power_iters=3,
        )

        has_valley, can_split, best_score, delta_sse, C_left, C_right = eval_axis_kde_valley(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, cnt_f,
            w_sum, w_sum_safe, M_raw, V_star,
            num_bins, dist2, bw_scale, min_child_w=1.0,
            valley_rel_thresh=0.05, agree_thresh=0.25,
            allow_bisect_fallback=True,
        )
        if spherical:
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

        m_sq = (M * M).sum(dim=1)
        d2_mm = (m_sq.unsqueeze(1) + m_sq.unsqueeze(0) - 2.0 * (M @ M.T)).clamp(min=0.0)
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

        cur_partner = M.gather(0, idx_partner)
        cur_victim = M.gather(0, idx_victim)
        cur_split = M.gather(0, idx_split)

        C_merged = (wp * cur_partner + wv * cur_victim) / (wp + wv).clamp(min=1e-6)
        if spherical:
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

        C_curr = M.scatter(0, idx_partner, torch.where(do_merge.view(1, 1), C_merged, cur_partner))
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
    spherical: bool,
    half_x: bool,
    dev: torch.device,
) -> _ReprojGraphEntry:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (
        k, d, sub_n, steps, use_sse, valley_boost, rebal_valley_bonus,
        split_margin, robust_cap_q, bw_scale, spherical, half_x, dev_idx,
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
                bw_scale=bw_scale, spherical=spherical, half_x=half_x,
            )
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_c_out = _engine_reproject_core(
                static_x, static_c_in, steps=steps, use_sse=use_sse,
                valley_boost=valley_boost, rebal_valley_bonus=rebal_valley_bonus,
                split_margin=split_margin, robust_cap_q=robust_cap_q,
                bw_scale=bw_scale, spherical=spherical, half_x=half_x,
            )
    torch.cuda.current_stream(device=dev).wait_stream(s)

    entry = _ReprojGraphEntry(graph=g, static_x=static_x, static_c_in=static_c_in, static_c_out=static_c_out)
    _REPROJ_GRAPH_CACHE[key] = entry
    return entry


def warmup_reproj_graphs(
    specs: list[tuple[int, int]],
    sub_n: int = 16384,
    steps: int = 1,
    spherical: bool = False,
    half_x: bool = False,
    device: str = "cuda",
):
    dev = torch.device(device)
    for (k, d) in specs:
        _ = _get_or_capture_reproj_graph(
            k=k, d=d, sub_n=sub_n, steps=steps, use_sse=True,
            valley_boost=2.5, rebal_valley_bonus=1.25, split_margin=1.05,
            robust_cap_q=0.95, bw_scale=0.85, spherical=spherical, half_x=half_x, dev=dev,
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
    spherical: bool = False,
    half_x: bool = False,
    use_graph: bool = True,
) -> torch.Tensor:
    """Zero-sync Ward merge-and-split reprojection step (unpolished; call kmeans_polish if desired)."""
    n, d = X.shape
    k = C_prev.shape[0]
    dev = X.device
    eff_robust = None if spherical else robust_cap_q

    if n > sub_n:
        X_sub_f = X[torch.randint(0, n, (sub_n,), device=dev)]
    else:
        sub_n = n
        X_sub_f = X[torch.randperm(n, device=dev)]
    X_sub_f = torch.nan_to_num(X_sub_f.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    C_in = torch.nan_to_num(C_prev.float(), nan=0.0, posinf=1e4, neginf=-1e4)

    if not use_graph:
        X_sub = X_sub_f.half() if half_x else X_sub_f
        out = _engine_reproject_core(
            X_sub, C_in, steps=steps, use_sse=use_sse,
            valley_boost=valley_boost, rebal_valley_bonus=rebal_valley_bonus,
            split_margin=split_margin, robust_cap_q=eff_robust,
            bw_scale=bw_scale, spherical=spherical, half_x=half_x,
        )
        return out.to(X.dtype)

    entry = _get_or_capture_reproj_graph(
        k=k, d=d, sub_n=sub_n, steps=steps, use_sse=use_sse,
        valley_boost=valley_boost, rebal_valley_bonus=rebal_valley_bonus,
        split_margin=split_margin, robust_cap_q=eff_robust,
        bw_scale=bw_scale, spherical=spherical, half_x=half_x, dev=dev,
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
    spherical: bool = False,
    robust_cap_q: float | None = None,
    half_x: bool = False,
) -> torch.Tensor:
    """Zero-sync fixed-shape weighted Lloyd polish core (CUDA-graph safe)."""
    sub_n, _ = X_sub.shape
    k = C_init.shape[0]
    dev = X_sub.device
    eff_robust = None if spherical else robust_cap_q

    X_work = F.normalize(X_sub.float(), p=2, dim=-1) if spherical else X_sub.float()
    X_mat = (X_work.half() if half_x else X_work).contiguous()
    x_sq = (
        torch.ones(sub_n, device=dev, dtype=torch.float32)
        if spherical
        else torch.linalg.vector_norm(X_work, dim=1).square()
    )
    C_buf = F.normalize(C_init.float(), p=2, dim=-1) if spherical else C_init.float().clone()
    ones_n = torch.ones(sub_n, device=dev, dtype=torch.float32)

    for _ in range(steps):
        if spherical:
            C_eval = F.normalize(C_buf, p=2, dim=-1)
            scores = (X_mat @ C_eval.half().T).float() if half_x else (X_work @ C_eval.T)
            assign = torch.argmax(scores, dim=1)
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
            X_mat, assign, w_pt, None, k, C_fallback=C_buf, spherical=spherical, compute_var=False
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
    spherical: bool,
    robust_cap_q: float | None,
    half_x: bool,
    dev: torch.device,
) -> _PolishGraphEntry:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (k, d, sub_n, steps, spherical, robust_cap_q, half_x, dev_idx)
    entry = _POLISH_GRAPH_CACHE.get(key)
    if entry is not None:
        return entry

    in_dtype = torch.float16 if half_x else torch.float32
    static_x = torch.randn(sub_n, d, device=dev, dtype=in_dtype)
    static_c_in = torch.randn(k, d, device=dev, dtype=torch.float32)

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(device=dev))
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = _lloyd_polish_core(
                static_x, static_c_in, steps=steps,
                spherical=spherical, robust_cap_q=robust_cap_q, half_x=half_x,
            )
        s.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            static_c_out = _lloyd_polish_core(
                static_x, static_c_in, steps=steps,
                spherical=spherical, robust_cap_q=robust_cap_q, half_x=half_x,
            )
    torch.cuda.current_stream(device=dev).wait_stream(s)

    entry = _PolishGraphEntry(graph=g, static_x=static_x, static_c_in=static_c_in, static_c_out=static_c_out)
    _POLISH_GRAPH_CACHE[key] = entry
    return entry


def warmup_polish_graphs(
    specs: list[tuple[int, int]],
    sub_n: int = 16384,
    steps: int = 3,
    spherical: bool = False,
    robust_cap_q: float | None = None,
    half_x: bool = False,
    device: str = "cuda",
):
    dev = torch.device(device)
    eff_robust = None if spherical else robust_cap_q
    for (k, d) in specs:
        _ = _get_or_capture_polish_graph(
            k=k, d=d, sub_n=sub_n, steps=steps,
            spherical=spherical, robust_cap_q=eff_robust, half_x=half_x, dev=dev,
        )
    torch.cuda.synchronize(dev)


@torch.no_grad()
def kmeans_polish(
    X: torch.Tensor,
    C: torch.Tensor,
    steps: int = 3,
    sub_n: int | None = 16384,
    spherical: bool = False,
    robust_cap_q: float | None = None,
    seed: int = 0,
    return_assign: bool = True,
    half_x: bool = False,
    use_graph: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Standalone weighted Lloyd polish for Fixed-K centroids (with optional CUDA graph baking)."""
    assert X.is_cuda, "kmeans_polish requires CUDA tensor"
    n, d = X.shape
    k = C.shape[0]
    dev = X.device
    eff_robust = None if spherical else robust_cap_q
    eff_n = n if sub_n is None else min(n, sub_n)
    C_f = F.normalize(C.float(), p=2, dim=-1) if spherical else C.float()

    if steps > 0:
        if use_graph:
            gen = torch.Generator(device=dev).manual_seed(seed)
            perm = torch.randperm(n, generator=gen, device=dev)[:eff_n]
            X_sub_f = torch.nan_to_num(X[perm].float(), nan=0.0, posinf=1e4, neginf=-1e4)
            if spherical:
                X_sub_f = F.normalize(X_sub_f, p=2, dim=-1)

            entry = _get_or_capture_polish_graph(
                k=k, d=d, sub_n=eff_n, steps=steps,
                spherical=spherical, robust_cap_q=eff_robust, half_x=half_x, dev=dev,
            )
            entry.static_x.copy_(X_sub_f.half() if half_x else X_sub_f)
            entry.static_c_in.copy_(C_f)
            entry.graph.replay()
            C_f = entry.static_c_out.clone()
        else:
            X_work, x_sq, _, eff_n = prepare_workspace(X, sub_n, spherical, seed)
            C_f, _, _, _ = lloyd_refine(
                X_work, x_sq, C_f, steps=steps, robust_cap_q=eff_robust,
                spherical=spherical, min_child_w=1.0, return_assign=False,
            )

    assign = None
    if return_assign:
        X_full = F.normalize(X.float(), p=2, dim=-1) if spherical else X.float()
        assign, _, _ = assign_and_weights(X_full, None, C_f, None, spherical, compute_dist2=False)

    return C_f.to(X.dtype), assign


@torch.no_grad()
def kfinder_polish(
    X: torch.Tensor,
    C: torch.Tensor,
    steps: int = 5,
    sub_n: int | None = 16384,
    spherical: bool = False,
    robust_cap_q: float | None = 0.95,
    min_child_w: float = 12.0,
    seed: int = 0,
    return_assign: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Standalone weighted Lloyd polish for K-Finder (supports dead/tiny cluster pruning)."""
    assert X.is_cuda, "kfinder_polish requires CUDA tensor"
    eff_robust = None if spherical else robust_cap_q
    C_f = F.normalize(C.float(), p=2, dim=-1) if spherical else C.float()

    if steps > 0:
        X_work, x_sq, _, _ = prepare_workspace(X, sub_n, spherical, seed)
        C_f, _, _, _ = lloyd_refine(
            X_work, x_sq, C_f, steps=steps, robust_cap_q=eff_robust,
            spherical=spherical, min_child_w=min_child_w, return_assign=False,
        )

    assign = None
    if return_assign:
        X_full = F.normalize(X.float(), p=2, dim=-1) if spherical else X.float()
        assign, _, _ = assign_and_weights(X_full, None, C_f, None, spherical, compute_dist2=False)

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
    seed: int = 0,
    return_assign: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Standalone Diagonal-Gaussian Hard-EM polish for K-Vars."""
    assert X.is_cuda, "kvars_polish requires CUDA tensor"
    M_f = M.float()
    V_f = V_diag.float()
    w_f = cluster_w.float()

    if steps > 0:
        X_work, x_sq, _, _ = prepare_workspace(X, sub_n, spherical=False, seed=seed)
        M_f, V_f, w_f, _ = lloyd_refine(
            X_work, x_sq, M_f, steps=steps, robust_cap_q=robust_cap_q,
            spherical=False, min_child_w=min_child_w, V_diag=V_f, cluster_w=w_f,
            var_shrink=var_shrink, var_floor=var_floor, return_assign=False,
        )

    assign = None
    if return_assign:
        assign, _, _ = assign_and_weights(
            X.float(), None, M_f, None, False, V_diag=V_f, cluster_w=w_f, compute_dist2=False
        )

    return M_f.to(X.dtype), V_f.to(X.dtype), w_f, assign


@torch.no_grad()
def triton_reproject_lloyd_step(
    X: torch.Tensor,
    C_prev: torch.Tensor,
    sub_n: int = 16384,
    steps: int = 1,
    spherical: bool = False,
    robust_cap_q: float | None = None,
    half_x: bool = False,
    use_graph: bool = True,
) -> torch.Tensor:
    """Slot-preserving weighted Lloyd reprojection/polish step."""
    n, _ = X.shape
    dev = X.device
    eff_robust = None if spherical else robust_cap_q
    eff_n = min(n, sub_n)

    if use_graph:
        C_pol, _ = kmeans_polish(
            X, C_prev, steps=max(1, steps), sub_n=eff_n, spherical=spherical,
            robust_cap_q=eff_robust, return_assign=False, half_x=half_x, use_graph=True,
        )
        return C_pol

    X_sub = (X[torch.randint(0, n, (sub_n,), device=dev)] if n > sub_n else X).float()
    X_sub = torch.nan_to_num(X_sub, nan=0.0, posinf=1e4, neginf=-1e4)
    if spherical:
        X_sub = F.normalize(X_sub, p=2, dim=-1).contiguous()
        C_curr = F.normalize(C_prev.float(), p=2, dim=-1)
        x_sq = None
    else:
        X_sub = X_sub.contiguous()
        C_curr = C_prev.float()
        x_sq = torch.linalg.vector_norm(X_sub, dim=1).square() if eff_robust is not None else None

    C_curr, _, _, _ = lloyd_refine(
        X_sub, x_sq, C_curr, steps=max(1, steps),
        robust_cap_q=eff_robust, spherical=spherical, min_child_w=0.0, return_assign=False,
    )
    return C_curr.to(X.dtype)


# =====================================================================
# 6. Self-Test & Timing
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
    C_km, yp_km, _ = kmeans_v11(X, k=K_true)
    kmeans_polish(X, C_km, steps=3)
    M_kv, V_kv, w_kv, _, _ = kvars_fit(X, k_init=48)
    kvars_polish(X, M_kv, V_kv, w_kv, steps=5)
    C_kf, _, _, _ = kfinder_v11(X, k_max=64)
    kfinder_polish(X, C_kf, steps=5)
    torch.cuda.synchronize()

    for name, fn in [
        ("kmeans_v11 (unpolished)", lambda: kmeans_v11(X, k=K_true)),
        ("kmeans_v11 + polish(3)", lambda: (lambda c: (*kmeans_polish(X, c[0], steps=3), c[2]))(kmeans_v11(X, k=K_true, return_assign=False))),
        ("kvars_fit (unpolished)", lambda: kvars_fit(X, k_init=48)),
        ("kvars_fit + polish(5)", lambda: (lambda out: (*kvars_polish(X, out[0], out[1], out[2], steps=5), out[4]))(kvars_fit(X, k_init=48))),
        ("kfinder_v11 (unpolished)", lambda: kfinder_v11(X, k_max=64)),
        ("kfinder_v11 + polish(5)", lambda: (lambda out: (lambda c, a: (c, c.shape[0], a, out[3]))(*kfinder_polish(X, out[0], steps=5)))(kfinder_v11(X, k_max=64))),
    ]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        if name.startswith("kmeans"):
            _, yp, info = out
            kf = info["k"]
        elif name.startswith("kvars"):
            *_, yp, info = out
            kf = info["k_final"]
        else:
            _, kf, yp, info = out
        print(f"{name:<28} | K*={K_true} K_found={kf:<2} | ARI={ari(y, yp):.4f} | {ms:6.2f} ms")
