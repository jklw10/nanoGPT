# cluster_bench.py
"""
Harness for Multi-Task Drift Reprojection, Fixed-K, K-Vars, and K-Finder Benchmarks.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import math
import time
import torch
import torch.nn.functional as F

from triton_clusters import (
    kmeans_v11,
    kvars_fit,
    kvars_predict,
    kvars_reproject_step,
    kfinder_v11,
    kfinder_reproject_step,
    triton_reproject_lloyd_step,
    triton_reproject_engine_step,
)

from cluster_baselines import (
    adjusted_rand_index,
    normalized_mutual_info,
    diag_gmm_nll,
    compute_token_overlap,
    evaluate_quantization,
    assign_euclidean,
    unscramble_hungarian_cosine,
    unscramble_greedy_bipartite,
    kmeans_pp_init,
    run_lloyd_cublas,
    run_original_emeans,
    run_diag_gmm_em,
    run_diag_gmm_bic,
    run_xmeans_bic,
    run_gmeans,
    run_silhouette_sweep,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")


# =====================================================================
# Aggregation & Formatting Helpers
# =====================================================================

def _resolve_seeds(args) -> list[int]:
    if args.seeds:
        return list(args.seeds)
    return [args.seed + i for i in range(max(1, args.num_seeds))]


def _mean_err(vals: list[float], err_mode: str = "std") -> tuple[float, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    mean = float(t.mean().item())
    if len(vals) <= 1:
        return mean, 0.0
    std = float(t.std(unbiased=True).item())
    err = std / math.sqrt(len(vals)) if err_mode == "sem" else std
    return mean, err
def _fmt_stat(
    vals: list[float],
    fmt: str = ".4f",
    err_mode: str = "std",
    mean_w: int = 0,
    err_w: int = 0,
    suffix: str = "",
) -> str:
    mean, err = _mean_err(vals, err_mode)
    mean_s = f"{mean:{fmt}}"
    if mean_w > 0:
        mean_s = f"{mean_s:>{mean_w}}"
    if len(vals) <= 1:
        return f"{mean_s}{suffix}"
    err_fmt = fmt.lstrip("+- ")
    err_s = f"{err:{err_fmt}}"
    if err_w > 0:
        err_s = f"{err_s:>{err_w}}"
    return f"{mean_s} ± {err_s}{suffix}"

def _fmt_k(
    vals: list[float],
    err_mode: str = "std",
    mean_w: int = 4,
    err_w: int = 4,
) -> str:
    if len(vals) <= 1:
        return f"{int(round(vals[0]))}"
    if all(v == vals[0] for v in vals):
        return f"{int(round(vals[0])):>{mean_w}d}" + " " * (3 + err_w)
    mean, err = _mean_err(vals, err_mode)
    return f"{mean:>{mean_w}.1f} ± {err:>{err_w}.1f}"


def _fmt_cos_match(cos_vals: list[float], ms_vals: list[float], err_mode: str = "std") -> str:
    c_mean, c_err = _mean_err(cos_vals, err_mode)
    t_mean, _ = _mean_err(ms_vals, err_mode)
    if len(cos_vals) <= 1:
        return f"{c_mean:+.3f} ({t_mean:4.2f}ms)"
    return f"{c_mean:+.3f} ± {c_err:.3f} ({t_mean:4.2f}ms)"

def _seed_desc(seeds: list[int], err_mode: str) -> str:
    if len(seeds) == 1:
        return f"Seed: {seeds[0]}"
    return f"Seeds: {len(seeds)} {seeds} | Stats: mean±{err_mode}"


# =====================================================================
# Synthetic Task Generators
# =====================================================================

def generate_task_base_and_drift(task_id: int, N: int, D: int, K: int, drift_scale: float = 0.05, seed: int = 42):
    torch.manual_seed(seed)

    if task_id == 1:
        centers = torch.randn(K, D, device=device) * 4.0
        centers_drifted = centers + torch.randn_like(centers) * (drift_scale * 4.0)
        y = torch.arange(N, device=device) % K
        noise = torch.randn(N, D, device=device)

        X_base = torch.empty((N + 20, D), device=device, dtype=torch.float32)
        X_drift = torch.empty((N + 20, D), device=device, dtype=torch.float32)
        X_base[:N] = noise + centers[y]
        X_drift[:N] = noise + centers_drifted[y] + torch.randn_like(noise) * 0.05

        torch.randn(20, D, device=device, out=X_base[N:]).mul_(35.0)
        torch.randn(20, D, device=device, out=X_drift[N:]).mul_(35.0)
        return "Task 1: Isolated Blobs + 20 Outliers", X_base, X_drift

    elif task_id == 2:
        latent_rank, num_topics = min(64, D), 256
        Q, _ = torch.linalg.qr(torch.randn(D, latent_rank, device=device))
        topic_centers = F.normalize(torch.randn(num_topics, latent_rank, device=device), dim=1)
        probs = (torch.arange(num_topics, device=device, dtype=torch.float32) + 2.0) ** -1.1
        probs /= probs.sum()

        R = torch.eye(latent_rank, device=device)
        if latent_rank >= 2:
            c, s = math.cos(drift_scale * 1.5), math.sin(drift_scale * 1.5)
            R[0, 0], R[0, 1] = c, -s
            R[1, 0], R[1, 1] = s, c

        ids = torch.multinomial(probs, N, replacement=True)
        noise = torch.randn(N, latent_rank, device=device) * 0.42

        Z_base = topic_centers[ids] + noise
        X_base = F.normalize(Z_base @ Q.T + torch.randn(N, D, device=device) * 0.015, dim=-1)

        Z_drift = (topic_centers @ R)[ids] + noise + torch.randn_like(noise) * 0.02
        X_drift = F.normalize(Z_drift @ Q.T + torch.randn(N, D, device=device) * 0.015, dim=-1)
        return "Task 2: L2-Normalized Manifold (Zipfian Hubs)", X_base, X_drift

    elif task_id == 3:
        Q, _ = torch.linalg.qr(torch.randn(D, D, device=device))
        eig_scales = 10.0 * (0.985 ** torch.arange(D, device=device, dtype=torch.float32)) + 0.15
        centers = (torch.randn(K, D, device=device) * eig_scales) @ Q
        centers_drifted = centers + (torch.randn_like(centers) * eig_scales * drift_scale) @ Q

        y = torch.arange(N, device=device) % K
        local_scales = eig_scales * 0.25
        noise = (torch.randn(N, D, device=device) * local_scales) @ Q
        X_base = noise + centers[y]
        X_drift = noise + centers_drifted[y]
        return "Task 3: Rotated Anisotropic Subspace", X_base, X_drift

    elif task_id == 4:
        pts_per_k = int(0.96 * N) // K
        n_core = pts_per_k * K
        n_noise = N - n_core
        centers = torch.randn(K, D, device=device) * 3.0
        centers_drifted = centers + torch.randn_like(centers) * (drift_scale * 3.0)

        y_core = torch.arange(n_core, device=device) % K
        noise = torch.randn(n_core, D, device=device)
        X_base = torch.empty((N, D), device=device, dtype=torch.float32)
        X_drift = torch.empty((N, D), device=device, dtype=torch.float32)
        X_base[:n_core] = noise + centers[y_core]
        X_drift[:n_core] = noise + centers_drifted[y_core]

        torch.randn(n_noise, D, device=device, out=X_base[n_core:]).mul_(10.0)
        torch.randn(n_noise, D, device=device, out=X_drift[n_core:]).mul_(10.0)
        return "Task 4: 96% Core + 4% Heavy-Tail Clutter", X_base, X_drift

    else:
        n_giants = int(0.75 * N)
        n_dwarfs = N - n_giants
        num_dwarfs = max(1, K - 2)
        g_pts = n_giants // 2
        d_pts = n_dwarfs // num_dwarfs

        centers_g = torch.randn(2, D, device=device) * 4.0
        centers_d = torch.randn(num_dwarfs, D, device=device) * 4.0
        cg_drift = centers_g + torch.randn_like(centers_g) * (drift_scale * 4.0)
        cd_drift = centers_d + torch.randn_like(centers_d) * (drift_scale * 4.0)

        X_base = torch.empty((N, D), device=device, dtype=torch.float32)
        X_drift = torch.empty((N, D), device=device, dtype=torch.float32)

        for g in range(2):
            s = g * g_pts
            e = (g + 1) * g_pts if g == 0 else n_giants
            noise = torch.randn(e - s, D, device=device) * 3.2
            X_base[s:e] = noise + centers_g[g]
            X_drift[s:e] = noise + cg_drift[g]

        for d_idx in range(num_dwarfs):
            s = n_giants + d_idx * d_pts
            e = n_giants + (d_idx + 1) * d_pts if d_idx < num_dwarfs - 1 else N
            noise = torch.randn(e - s, D, device=device) * 0.6
            X_base[s:e] = noise + centers_d[d_idx]
            X_drift[s:e] = noise + cd_drift[d_idx]

        return "Task 5: Extreme Imbalance (2 Giants + Dwarfs)", X_base, X_drift


def generate_labeled_task(task_id: int, N: int, D: int, K: int, drift_scale: float = 0.06, seed: int = 42):
    torch.manual_seed(seed)

    if task_id == 1:
        centers = torch.randn(K, D, device=device) * 3.5
        c_drift = centers + torch.randn_like(centers) * (drift_scale * 3.5)
        y = torch.arange(N, device=device) % K
        noise = torch.randn(N, D, device=device)
        X_base = noise + centers[y]
        X_drift = noise + c_drift[y] + torch.randn_like(noise) * 0.05
        return f"Task 1: Isotropic Blobs (K*={K})", X_base, y, X_drift, y, K, K, {"spherical": False, "outliers": False}

    elif task_id == 2:
        Q, _ = torch.linalg.qr(torch.randn(D, D, device=device))
        eig = 8.0 * (0.97 ** torch.arange(D, device=device, dtype=torch.float32)) + 0.2
        centers = (torch.randn(K, D, device=device) * eig) @ Q
        c_drift = centers + (torch.randn_like(centers) * eig * drift_scale) @ Q
        y = torch.arange(N, device=device) % K
        noise = (torch.randn(N, D, device=device) * (eig * 0.25)) @ Q
        X_base = noise + centers[y]
        X_drift = noise + c_drift[y]
        return f"Task 2: Rotated Anisotropic Subspace (K*={K})", X_base, y, X_drift, y, K, K, {"spherical": False, "outliers": False}

    elif task_id == 3:
        centers = torch.randn(K, D, device=device) * 2.5
        c_drift = centers + torch.randn_like(centers) * (drift_scale * 2.5)
        sigmas = torch.exp(torch.empty(K, D, device=device).uniform_(-1.1, 0.7))
        y = torch.arange(N, device=device) % K
        noise = torch.randn(N, D, device=device) * sigmas[y]
        X_base = noise + centers[y]
        X_drift = noise + c_drift[y]
        return f"Task 3: Heteroscedastic Diag-Gaussians (K*={K})", X_base, y, X_drift, y, K, K, {"spherical": False, "outliers": False}

    elif task_id == 4:
        n_giants = int(0.65 * N)
        n_dwarfs = N - n_giants
        num_dwarfs = max(1, K - 2)
        centers_g = torch.randn(2, D, device=device) * 4.0
        centers_d = torch.randn(num_dwarfs, D, device=device) * 4.0
        cg_drift = centers_g + torch.randn_like(centers_g) * (drift_scale * 4.0)
        cd_drift = centers_d + torch.randn_like(centers_d) * (drift_scale * 4.0)

        y = torch.empty(N, device=device, dtype=torch.int64)
        y[:n_giants] = torch.arange(n_giants, device=device) % 2
        y[n_giants:] = 2 + (torch.arange(n_dwarfs, device=device) % num_dwarfs)

        X_base = torch.empty((N, D), device=device, dtype=torch.float32)
        X_drift = torch.empty((N, D), device=device, dtype=torch.float32)

        ng_noise = torch.randn(n_giants, D, device=device) * 2.4
        nd_noise = torch.randn(n_dwarfs, D, device=device) * 0.55
        X_base[:n_giants] = ng_noise + centers_g[y[:n_giants]]
        X_drift[:n_giants] = ng_noise + cg_drift[y[:n_giants]]
        X_base[n_giants:] = nd_noise + centers_d[y[n_giants:] - 2]
        X_drift[n_giants:] = nd_noise + cd_drift[y[n_giants:] - 2]
        return f"Task 4: Extreme Imbalance (2 Giants + {num_dwarfs} Dwarfs, K*={K})", X_base, y, X_drift, y, K, K, {"spherical": False, "outliers": False}

    elif task_id == 5:
        centers = torch.randn(K, D, device=device) * 3.8
        y_base = torch.arange(N, device=device) % K
        noise = torch.randn(N, D, device=device) * 0.9
        X_base = noise + centers[y_base]

        c_drift = centers.clone() + torch.randn_like(centers) * (drift_scale * 3.0)
        y_drift = y_base.clone()
        X_drift = noise + c_drift[y_base]

        idx0 = torch.where(y_base == 0)[0]
        half0 = idx0.numel() // 2
        off0 = F.normalize(torch.randn(D, device=device), dim=0) * 6.5
        y_drift[idx0[half0:]] = K
        X_drift[idx0[:half0]] -= off0
        X_drift[idx0[half0:]] += off0

        if K >= 4:
            c_drift[2] = c_drift[1]
            X_drift = noise + c_drift[y_base]
            X_drift[idx0[:half0]] -= off0
            X_drift[idx0[half0:]] += off0

            idx3 = torch.where(y_base == 3)[0]
            half3 = idx3.numel() // 2
            off3 = F.normalize(torch.randn(D, device=device), dim=0) * 6.5
            y_drift[idx3[half3:]] = K + 1
            X_drift[idx3[:half3]] -= off3
            X_drift[idx3[half3:]] += off3
            y_drift[y_drift == 2] = 1

        _, y_drift_contig = torch.unique(y_drift, return_inverse=True)
        k_drift = int(y_drift_contig.max().item()) + 1
        return f"Task 5: Dynamic-K Drift (K*={K} -> {k_drift})", X_base, y_base, X_drift, y_drift_contig, K, k_drift, {"spherical": False, "outliers": False}

    elif task_id == 6:
        centers = F.normalize(torch.randn(K, D, device=device), dim=-1)
        probs = (torch.arange(K, device=device, dtype=torch.float32) + 1.5) ** -0.6
        probs /= probs.sum()
        y = torch.multinomial(probs, N, replacement=True)

        R = torch.eye(D, device=device)
        if D >= 2:
            ang = drift_scale * 2.0
            R[0, 0], R[0, 1] = math.cos(ang), -math.sin(ang)
            R[1, 0], R[1, 1] = math.sin(ang), math.cos(ang)

        sigma = 0.22 / math.sqrt(D / 64.0)
        noise = torch.randn(N, D, device=device) * sigma
        X_base = F.normalize(centers[y] + noise, dim=-1)
        X_drift = F.normalize((centers @ R)[y] + noise + torch.randn_like(noise) * (sigma * 0.1), dim=-1)
        return f"Task 6: L2-Normalized Spherical Manifold (K*={K})", X_base, y, X_drift, y, K, K, {"spherical": True, "outliers": False}

    else:
        n_core = int(0.95 * N)
        n_out = N - n_core
        centers = torch.randn(K, D, device=device) * 3.5
        c_drift = centers + torch.randn_like(centers) * (drift_scale * 3.5)

        y_core = torch.arange(n_core, device=device) % K
        noise_core = torch.randn(n_core, D, device=device)
        X_base = torch.empty((N, D), device=device, dtype=torch.float32)
        X_drift = torch.empty((N, D), device=device, dtype=torch.float32)

        X_base[:n_core] = noise_core + centers[y_core]
        X_drift[:n_core] = noise_core + c_drift[y_core] + torch.randn_like(noise_core) * 0.05
        torch.randn(n_out, D, device=device, out=X_base[n_core:]).mul_(25.0)
        torch.randn(n_out, D, device=device, out=X_drift[n_core:]).mul_(25.0)

        y_full = torch.full((N,), -1, device=device, dtype=torch.int64)
        y_full[:n_core] = y_core
        return f"Task 7: 95% Core + 5% Heavy Outliers (25σ, K*={K})", X_base, y_full, X_drift, y_full, K, K, {"spherical": False, "outliers": True, "n_core": n_core}


# =====================================================================
# Benchmark Suites
# =====================================================================
def benchmark_reproj(args):
    N, D, K, SUB_N = args.n, args.d, args.k, args.sub_n
    tasks = args.tasks or [1, 2, 3, 4, 5]
    seeds = _resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1

    base_cold_fn = (
        lambda x, k, sph, s: kmeans_v11(x, k=k, sub_n=SUB_N, spherical=sph, use_graph=True, seed=s)[0]
    )

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    dummy_sph = F.normalize(dummy, dim=-1)
    c_dum = torch.randn(K, D, device=device)
    c_dum_sph = F.normalize(c_dum, dim=-1)

    _ = base_cold_fn(dummy, K, False, args.seed)
    _ = kmeans_v11(dummy, k=K, sub_n=SUB_N, spherical=False, use_graph=True, seed=args.seed)
    _ = kmeans_v11(dummy, k=K, sub_n=SUB_N, spherical=False, use_graph=False, seed=args.seed)
    if 2 in tasks:
        _ = kmeans_v11(dummy_sph, k=K, sub_n=SUB_N, spherical=True, use_graph=True, seed=args.seed)
        _ = kmeans_v11(dummy_sph, k=K, sub_n=SUB_N, spherical=True, use_graph=False, seed=args.seed)
    for st in (1, 2):
        _ = triton_reproject_lloyd_step(dummy, c_dum, steps=st, sub_n=SUB_N, spherical=False)
        _ = triton_reproject_engine_step(dummy, c_dum, sub_n=SUB_N, steps=st, spherical=False)
        if 2 in tasks:
            _ = triton_reproject_lloyd_step(dummy_sph, c_dum_sph, steps=st, sub_n=SUB_N, spherical=True)
            _ = triton_reproject_engine_step(dummy_sph, c_dum_sph, sub_n=SUB_N, steps=st, spherical=True)
    _ = run_lloyd_cublas(dummy, K, iters=1)
    _ = unscramble_hungarian_cosine(c_dum, c_dum)
    _ = unscramble_greedy_bipartite(c_dum, c_dum)
    torch.cuda.synchronize()

    w_ms = 16 if multi else 8
    w_mse = 20 if multi else 10
    w_sph = 15 if multi else 9
    w_cos = 14 if multi else 9
    w_ovr = 13 if multi else 8
    w_match = 23 if multi else 16
    line_w = 38 + 4 + w_ms + w_mse + w_sph + w_cos + w_ovr + 2 * w_match + 24

    print("=" * line_w)
    print(f" ENGINE V11 MULTI-TASK DRIFT & REPROJECTION BENCHMARK (N={N:,} | D={D} | K={K} | sub_n={SUB_N:,})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | Base Fitter: 'kmeans_v11' | {_seed_desc(seeds, err_mode)}")
    print("=" * line_w)

    for task_id in tasks:
        is_sph = (task_id == 2)
        methods = [
            ("Triton Lloyd Reproj (1 pass)",       "Warm", False, lambda x, c, s: triton_reproject_lloyd_step(x, c, steps=1, sub_n=SUB_N, spherical=False)),
            ("Triton Lloyd Reproj (2 passes)",     "Warm", False, lambda x, c, s: triton_reproject_lloyd_step(x, c, steps=2, sub_n=SUB_N, spherical=False)),
            ("Triton Engine Reproj (1 step)",      "Warm", False, lambda x, c, s: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=1, spherical=False)),
            ("Triton Engine Reproj (2 passes)",    "Warm", False, lambda x, c, s: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=2, spherical=False)),
            ("CuBLAS Lloyd Warm (1 pass, full)",   "Warm", False, lambda x, c, s: run_lloyd_cublas(x, K, iters=1, init_C=c)),
            ("kmeans_v11 Cold (CUDA Graph)",       "Cold", False, lambda x, c, s: kmeans_v11(x, k=K, sub_n=SUB_N, spherical=False, use_graph=True, seed=s)[0]),
            ("kmeans_v11 Cold (eager)",            "Cold", False, lambda x, c, s: kmeans_v11(x, k=K, sub_n=SUB_N, spherical=False, use_graph=False, seed=s)[0]),
            ("e-means Cold (1.0 ep)",              "Cold", False, lambda x, c, s: run_original_emeans(x, K, epochs=1.0, init_C=None)),
            ("CuBLAS Lloyd Cold (15 iters)",       "Cold", False, lambda x, c, s: run_lloyd_cublas(x, K, iters=15, init_C=None)),
        ]
        if is_sph:
            methods.insert(4, ("Triton Lloyd Reproj (sph=True, 2p)",  "Warm", True, lambda x, c, s: triton_reproject_lloyd_step(x, c, steps=2, sub_n=SUB_N, spherical=True)))
            methods.insert(5, ("Triton Engine Reproj (sph=True, 1s)", "Warm", True, lambda x, c, s: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=1, spherical=True)))
            methods.insert(6, ("Triton Engine Reproj (sph=True, 2p)", "Warm", True, lambda x, c, s: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=2, spherical=True)))
            methods.insert(7, ("kmeans_v11 Cold (sph=True, Graph)",   "Cold", True, lambda x, c, s: kmeans_v11(x, k=K, sub_n=SUB_N, spherical=True, use_graph=True, seed=s)[0]))

        title = ""
        base_stats = defaultdict(list)
        m_stats = {name: defaultdict(list) for name, _, _, _ in methods}

        for s in seeds:
            title, X_base, X_drift = generate_task_base_and_drift(task_id, N, D, K, drift_scale=args.drift_scale, seed=s)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            C_base = base_cold_fn(X_base, K, is_sph, s)
            torch.cuda.synchronize()
            base_stats["time"].append((time.perf_counter() - t0) * 1000.0)
            base_stats["base_mse"].append(evaluate_quantization(X_base, C_base, spherical=False))
            base_stats["base_sph"].append(evaluate_quantization(X_base, C_base, spherical=True))
            base_stats["frz_mse"].append(evaluate_quantization(X_drift, C_base, spherical=False))
            base_stats["frz_sph"].append(evaluate_quantization(X_drift, C_base, spherical=True))

            if X_drift.shape[0] > SUB_N:
                audit_gen = torch.Generator(device=device).manual_seed(s)
                audit_sub = X_drift[torch.randperm(X_drift.shape[0], generator=audit_gen, device=device)[:SUB_N]]
            else:
                audit_sub = X_drift

            for name, m_type, m_sph, fn in methods:
                torch.manual_seed(s)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                C_cand = fn(X_drift, C_base, s)
                torch.cuda.synchronize()
                fit_ms = (time.perf_counter() - t0) * 1000.0

                mse = evaluate_quantization(X_drift, C_cand, spherical=False)
                sph_mse = evaluate_quantization(X_drift, C_cand, spherical=True)
                raw_cos = float(F.cosine_similarity(C_base, C_cand, dim=-1).mean().item())
                raw_ovr = compute_token_overlap(audit_sub, C_base, C_cand, spherical_ref=is_sph, spherical_cand=m_sph)

                C_hung_cos, t_hung_cos = unscramble_hungarian_cosine(C_base, C_cand)
                hung_cos = float(F.cosine_similarity(C_base, C_hung_cos, dim=-1).mean().item())

                C_greedy, t_greedy = unscramble_greedy_bipartite(C_base, C_cand)
                greedy_cos = float(F.cosine_similarity(C_base, C_greedy, dim=-1).mean().item())

                st = m_stats[name]
                st["fit_ms"].append(fit_ms)
                st["mse"].append(mse)
                st["sph_mse"].append(sph_mse)
                st["raw_cos"].append(raw_cos)
                st["raw_ovr"].append(raw_ovr)
                st["hung_cos"].append(hung_cos)
                st["t_hung"].append(t_hung_cos)
                st["greedy_cos"].append(greedy_cos)
                st["t_greedy"].append(t_greedy)

            del X_base, X_drift
            torch.cuda.empty_cache()

        print(f"\n>>> {title}")
        print(
            f"    Initial Fit (t=0): {_fmt_stat(base_stats['time'], '.1f', err_mode)} ms | "
            f"Base MSE: {_fmt_stat(base_stats['base_mse'], '.4f', err_mode)} | "
            f"Base Sph-MSE: {_fmt_stat(base_stats['base_sph'], '.4f', err_mode)}"
        )
        print(
            f"    Frozen Codebook on X_drift: "
            f"MSE = {_fmt_stat(base_stats['frz_mse'], '.4f', err_mode)} | "
            f"Sph-MSE = {_fmt_stat(base_stats['frz_sph'], '.4f', err_mode)} (No update)"
        )
        print("-" * line_w)
        print(
            f"{'Method':<38} | {'Type':<4} | {'Fit ms':<{w_ms}} | {'MSE':<{w_mse}} | {'Sph-MSE':<{w_sph}} | "
            f"{'Raw Cos':<{w_cos}} | {'Raw Ovr%':<{w_ovr}} | {'Hung Cos (ms)':<{w_match}} | {'Greedy (ms)'}"
        )
        print("-" * line_w)

        for name, m_type, _, _ in methods:
            st = m_stats[name]
            rc_mean, _ = _mean_err(st["raw_cos"], err_mode)
            if m_type == "Warm" or rc_mean > 0.3:
                raw_cos_str = _fmt_stat(st["raw_cos"], "+.3f", err_mode, 6 if multi else 0, 5 if multi else 0)
            else:
                raw_cos_str = "SCRAMBLED"
            print(
                f"{name:<38} | {m_type:<4} | "
                f"{_fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{_fmt_stat(st['mse'], '.4f', err_mode, 9 if multi else 0, 8 if multi else 0):<{w_mse}} | "
                f"{_fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}} | "
                f"{raw_cos_str:<{w_cos}} | "
                f"{_fmt_stat(st['raw_ovr'], '.1f', err_mode, 5 if multi else 0, 4 if multi else 0, '%'):<{w_ovr}} | "
                f"{_fmt_cos_match(st['hung_cos'], st['t_hung'], err_mode):<{w_match}} | "
                f"{_fmt_cos_match(st['greedy_cos'], st['t_greedy'], err_mode)}"
            )


def benchmark_kmeans(args):
    N, D, K, SUB_N = args.n, args.d, args.k, args.sub_n
    tasks = args.tasks or [1, 2, 3, 4, 6, 7]
    seeds = _resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    dummy_sph = F.normalize(dummy, dim=-1)
    for use_g in (True, False):
        kmeans_v11(dummy, k=K, sub_n=SUB_N, use_graph=use_g, seed=args.seed)
        kmeans_v11(dummy, k=K, sub_n=SUB_N, robust_cap_q=0.95, use_graph=use_g, seed=args.seed)
        kmeans_v11(dummy_sph, k=K, sub_n=SUB_N, spherical=True, use_graph=use_g, seed=args.seed)
    
    _ = run_lloyd_cublas(dummy, K, iters=1)
    _ = kmeans_pp_init(dummy, K, seed=args.seed)
    torch.cuda.synchronize()

    w_ms = 16 if multi else 8
    w_mse = 20 if multi else 13
    w_sph = 15 if multi else 9
    w_sc = 15 if multi else 7
    line_w = 38 + w_ms + w_mse + w_sph + 2 * w_sc + 15

    print("=" * line_w)
    print(f" FIXED-K CLUSTERING BENCHMARK (N={N:,} | D={D} | K={K} | sub_n={SUB_N:,})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | {_seed_desc(seeds, err_mode)}")
    print("=" * line_w)

    for tid in tasks:
        is_sph = (tid == 6)
        methods = [
            ("kmeans_v11 (CUDA Graph)",            lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, spherical=False, robust_cap_q=None, use_graph=True, seed=s)[:2]),
            ("kmeans_v11 (graph, cap=0.95)",       lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, spherical=False, robust_cap_q=0.95, use_graph=True, seed=s)[:2]),
            ("kmeans_v11 (eager)",                 lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, spherical=False, robust_cap_q=None, use_graph=False, seed=s)[:2]),
            ("K-Means++ + CuBLAS Lloyd (15 it)",   lambda x, s: (lambda c: (c, assign_euclidean(x, c)))(run_lloyd_cublas(x, K, iters=15, init_C=kmeans_pp_init(x, K, seed=s)))),
            ("CuBLAS Lloyd Random Init (15 it)",   lambda x, s: (lambda c: (c, assign_euclidean(x, c)))(run_lloyd_cublas(x, K, iters=15))),
            ("e-means (1.0 ep)",                   lambda x, s: (lambda c: (c, assign_euclidean(x, c)))(run_original_emeans(x, K, epochs=1.0))),
        ]
        if is_sph:
            methods.insert(1, ("kmeans_v11 (graph, sph=True)", lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, spherical=True, use_graph=True, seed=s)[:2]))
        if args.sklearn:
            from sklearn.cluster import MiniBatchKMeans
            def _sk_mbk(x, s):
                x_np = x[:min(x.shape[0], SUB_N)].cpu().numpy()
                km = MiniBatchKMeans(n_clusters=K, batch_size=2048, n_init=3, random_state=s).fit(x_np)
                C = torch.tensor(km.cluster_centers_, device=x.device, dtype=x.dtype)
                return C, assign_euclidean(x, C)
            methods.append(("sklearn MiniBatchKMeans (CPU)", _sk_mbk))

        title = ""
        m_stats = {name: defaultdict(list) for name, _ in methods}

        for s in seeds:
            title, X_base, y_base, _, _, _, _, meta = generate_labeled_task(
                tid, N, D, K, drift_scale=args.drift_scale, seed=s
            )
            eval_slice = slice(0, meta["n_core"]) if meta["outliers"] else slice(None)

            for name, fn in methods:
                torch.manual_seed(s)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                C, yp = fn(X_base, s)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0

                st = m_stats[name]
                st["fit_ms"].append(ms)
                st["mse"].append(evaluate_quantization(X_base[eval_slice], C, spherical=False))
                st["sph_mse"].append(evaluate_quantization(X_base[eval_slice], C, spherical=True))
                st["ari"].append(adjusted_rand_index(y_base[eval_slice], yp[eval_slice]))
                st["nmi"].append(normalized_mutual_info(y_base[eval_slice], yp[eval_slice]))

            del X_base, y_base
            torch.cuda.empty_cache()

        print(f"\n>>> {title}")
        print("-" * line_w)
        print(
            f"{'Method':<38} | {'Fit ms':<{w_ms}} | {'Core/Full MSE':<{w_mse}} | "
            f"{'Sph-MSE':<{w_sph}} | {'ARI':<{w_sc}} | {'NMI':<{w_sc}}"
        )
        print("-" * line_w)

        for name, _ in methods:
            st = m_stats[name]
            print(
                f"{name:<38} | "
                f"{_fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{_fmt_stat(st['mse'], '.4f', err_mode, 9 if multi else 0, 8 if multi else 0):<{w_mse}} | "
                f"{_fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}} | "
                f"{_fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{_fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}}"
            )


def benchmark_kvars(args):
    N, D, K, SUB_N = args.n, args.d, args.k, args.sub_n
    tasks = args.tasks or [1, 2, 3, 4, 5, 7]
    seeds = _resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1
    k_init = max(K * 2, 32)
    k_grid = sorted({max(2, K // 2), max(2, (3 * K) // 4), K, min(k_init, K + max(4, K // 2)), k_init})

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    M0, V0, w0, _, _ = kvars_fit(dummy, k_init=k_init, sub_n=SUB_N, seed=args.seed)
    kvars_reproject_step(dummy, M0, V0, w0, sub_n=SUB_N, seed=args.seed)
    torch.cuda.synchronize()

    w_ms = 16 if multi else 8
    w_k = 11 if multi else 4
    w_sc = 15 if multi else 7
    w_nll = 16 if multi else 10
    w_mse = 18 if multi else 10
    w_sph = 15 if multi else 9
    line_w = 44 + 6 + w_ms + w_k + 2 * w_sc + w_nll + w_mse + w_sph + 24

    print("=" * line_w)
    print(f" K-VARS (DIAGONAL GAUSSIAN + COLLISION MERGE) BENCHMARK (N={N:,} | D={D} | K*={K} | k_init={k_init})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | {_seed_desc(seeds, err_mode)}")
    print("=" * line_w)

    row_specs = [
        ("kvars_fit (auto_merge=True)",             "AutoK"),
        ("kvars_fit (auto_merge=True, cap=0.95)",   "AutoK"),
        (f"kvars_fit (auto_merge=False, K={K})",    "FixedK"),
        (f"Diag-GMM Soft-EM (Fixed K={K})",         "FixedK"),
        ("Diag-GMM + BIC Sweep (Auto-K)",           "AutoK"),
        ("  -> kvars_predict on X_drift (Frozen)",  "Drift"),
        ("  -> kvars_reproject_step on X_drift",    "Warm"),
    ]

    for tid in tasks:
        title = ""
        m_stats = {label: defaultdict(list) for label, _ in row_specs}

        def _record(label, ms, X_ev, y_ev, eval_slice, M, V, w, assign):
            sl = eval_slice
            st = m_stats[label]
            st["fit_ms"].append(ms)
            st["kf"].append(float(M.shape[0]))
            st["ari"].append(adjusted_rand_index(y_ev[sl], assign[sl]))
            st["nmi"].append(normalized_mutual_info(y_ev[sl], assign[sl]))
            st["nll"].append(diag_gmm_nll(X_ev[sl], M, V, w))
            st["mse"].append(evaluate_quantization(X_ev[sl], M, spherical=False))
            st["sph_mse"].append(evaluate_quantization(X_ev[sl], M, spherical=True))

        for s in seeds:
            title, X_base, y_base, X_drift, y_drift, k_base, _, meta = generate_labeled_task(
                tid, N, D, K, drift_scale=args.drift_scale, seed=s
            )
            eval_slice = slice(0, meta["n_core"]) if meta["outliers"] else slice(None)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Mk, Vk, wk, yk, _ = kvars_fit(X_base, k_init=k_init, em_iters=10, auto_merge=True, sub_n=SUB_N, seed=s)
            torch.cuda.synchronize()
            _record("kvars_fit (auto_merge=True)", (time.perf_counter() - t0) * 1000.0, X_base, y_base, eval_slice, Mk, Vk, wk, yk)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Mr, Vr, wr, yr, _ = kvars_fit(X_base, k_init=k_init, em_iters=10, auto_merge=True, robust_cap_q=0.95, sub_n=SUB_N, seed=s)
            torch.cuda.synchronize()
            _record("kvars_fit (auto_merge=True, cap=0.95)", (time.perf_counter() - t0) * 1000.0, X_base, y_base, eval_slice, Mr, Vr, wr, yr)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Mf, Vf, wf, yf, _ = kvars_fit(X_base, k_init=k_base, em_iters=10, auto_merge=False, sub_n=SUB_N, seed=s)
            torch.cuda.synchronize()
            _record(f"kvars_fit (auto_merge=False, K={K})", (time.perf_counter() - t0) * 1000.0, X_base, y_base, eval_slice, Mf, Vf, wf, yf)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Mg, Vg, wg, yg, _ = run_diag_gmm_em(X_base, k=k_base, max_iters=20, sub_n=SUB_N, seed=s)
            torch.cuda.synchronize()
            _record(f"Diag-GMM Soft-EM (Fixed K={K})", (time.perf_counter() - t0) * 1000.0, X_base, y_base, eval_slice, Mg, Vg, wg, yg)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Mb, Vb, wb, yb, _ = run_diag_gmm_bic(X_base, k_candidates=k_grid, max_iters=18, sub_n=SUB_N, seed=s)
            torch.cuda.synchronize()
            _record("Diag-GMM + BIC Sweep (Auto-K)", (time.perf_counter() - t0) * 1000.0, X_base, y_base, eval_slice, Mb, Vb, wb, yb)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y_frozen = kvars_predict(X_drift, Mk, Vk, wk)
            torch.cuda.synchronize()
            _record("  -> kvars_predict on X_drift (Frozen)", (time.perf_counter() - t0) * 1000.0, X_drift, y_drift, eval_slice, Mk, Vk, wk, y_frozen)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            M_re, V_re, w_re, y_re, _ = kvars_reproject_step(X_drift, Mk, Vk, wk, em_iters=4, auto_merge=True, sub_n=SUB_N, seed=s)
            torch.cuda.synchronize()
            _record("  -> kvars_reproject_step on X_drift", (time.perf_counter() - t0) * 1000.0, X_drift, y_drift, eval_slice, M_re, V_re, w_re, y_re)

            del X_base, y_base, X_drift, y_drift
            torch.cuda.empty_cache()

        print(f"\n>>> {title}")
        print("-" * line_w)
        print(
            f"{'Method (Base -> Drift)':<44} | {'Type':<6} | {'Fit ms':<{w_ms}} | "
            f"{'K_f':<{w_k}} | {'ARI':<{w_sc}} | {'NMI':<{w_sc}} | "
            f"{'Diag-NLL':<{w_nll}} | {'MSE':<{w_mse}} | {'Sph-MSE':<{w_sph}}"
        )
        print("-" * line_w)

        for label, mtype in row_specs:
            st = m_stats[label]
            print(
                f"{label:<44} | {mtype:<6} | "
                f"{_fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{_fmt_k(st['kf'], err_mode):<{w_k}} | "
                f"{_fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{_fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{_fmt_stat(st['nll'], '.3f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_nll}} | "
                f"{_fmt_stat(st['mse'], '.3f', err_mode, 8 if multi else 0, 7 if multi else 0):<{w_mse}} | "
                f"{_fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}}"
            )


def benchmark_kfinder(args):
    N, D, K, SUB_N = args.n, args.d, args.k, args.sub_n
    tasks = args.tasks or [1, 2, 3, 4, 5, 6, 7]
    seeds = _resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1
    k_max = max(K * 2, 64)
    k_grid = sorted({max(2, K // 2), max(2, (3 * K) // 4), K, min(k_max, K + max(4, K // 2)), min(k_max, K * 2)})

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    C0, _, _, _ = kfinder_v11(dummy, k_max=k_max, sub_n=min(SUB_N, 16384), seed=args.seed)
    kfinder_reproject_step(dummy, C0, k_max=k_max, sub_n=min(SUB_N, 16384), seed=args.seed)
    torch.cuda.synchronize()

    w_ms = 16 if multi else 8
    w_k = 11 if multi else 4
    w_sc = 15 if multi else 7
    w_mse = 20 if multi else 10
    w_sph = 15 if multi else 9
    line_w = 44 + w_ms + 4 + w_k + 2 * w_sc + w_mse + w_sph + 21

    print("=" * line_w)
    print(f" K-FINDER (AUTO-K SPLIT-HALF KDE CONSENSUS) BENCHMARK (N={N:,} | D={D} | K*={K} | k_max={k_max})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | {_seed_desc(seeds, err_mode)}")
    print("=" * line_w)

    for tid in tasks:
        is_sph = (tid == 6)
        row_names = [
            f"kfinder_v11 (merge=True, sph={is_sph})",
            "kfinder_v11 (merge=False, probes=1)",
            "kfinder_v11 (robust_cap_q=None)",
            "X-Means (BIC, Pelleg & Moore)",
            "G-Means (Anderson-Darling)",
            "Silhouette Sweep (K-Means++)",
            "  -> kfinder_reproject_step on X_drift",
        ]
        if tid == 5:
            row_names.append("  -> kfinder_v11 Cold on X_drift")

        title = ""
        m_stats = {name: defaultdict(list) for name in row_names}

        def _rec(name, ms, k_star, k_f, X_ev, y_ev, eval_slice, C, assign):
            sl = eval_slice
            st = m_stats[name]
            st["fit_ms"].append(ms)
            st["k_star"].append(float(k_star))
            st["kf"].append(float(k_f))
            st["ari"].append(adjusted_rand_index(y_ev[sl], assign[sl]))
            st["nmi"].append(normalized_mutual_info(y_ev[sl], assign[sl]))
            st["mse"].append(evaluate_quantization(X_ev[sl], C, spherical=False))
            st["sph_mse"].append(evaluate_quantization(X_ev[sl], C, spherical=True))

        for s in seeds:
            title, X_base, y_base, X_drift, y_drift, k_base, k_drift, meta = generate_labeled_task(
                tid, N, D, K, drift_scale=args.drift_scale, seed=s
            )
            eval_slice = slice(0, meta["n_core"]) if meta["outliers"] else slice(None)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Ck, kf, yk, _ = kfinder_v11(
                X_base, k_max=k_max, sub_n=min(SUB_N, 16384), spherical=is_sph,
                robust_cap_q=0.95, num_probes=2, merge_check=True, seed=s,
            )
            torch.cuda.synchronize()
            _rec(row_names[0], (time.perf_counter() - t0) * 1000.0, k_base, kf, X_base, y_base, eval_slice, Ck, yk)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Cnm, k_nm, y_nm, _ = kfinder_v11(
                X_base, k_max=k_max, sub_n=min(SUB_N, 16384), spherical=is_sph,
                robust_cap_q=0.95, num_probes=1, merge_check=False, seed=s,
            )
            torch.cuda.synchronize()
            _rec(row_names[1], (time.perf_counter() - t0) * 1000.0, k_base, k_nm, X_base, y_base, eval_slice, Cnm, y_nm)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Cnc, k_nc, y_nc, _ = kfinder_v11(
                X_base, k_max=k_max, sub_n=min(SUB_N, 16384), spherical=is_sph,
                robust_cap_q=None, num_probes=2, merge_check=True, seed=s,
            )
            torch.cuda.synchronize()
            _rec(row_names[2], (time.perf_counter() - t0) * 1000.0, k_base, k_nc, X_base, y_base, eval_slice, Cnc, y_nc)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Cx, kx, yx = run_xmeans_bic(X_base, k_max=k_max, sub_n=min(SUB_N, 16384), seed=s)
            torch.cuda.synchronize()
            _rec(row_names[3], (time.perf_counter() - t0) * 1000.0, k_base, kx, X_base, y_base, eval_slice, Cx, yx)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Cg, kg, yg = run_gmeans(X_base, k_max=k_max, sub_n=min(SUB_N, 16384), seed=s)
            torch.cuda.synchronize()
            _rec(row_names[4], (time.perf_counter() - t0) * 1000.0, k_base, kg, X_base, y_base, eval_slice, Cg, yg)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Cs, ks, ys = run_silhouette_sweep(X_base, k_candidates=k_grid, sub_n=min(SUB_N, 16384), seed=s)
            torch.cuda.synchronize()
            _rec(row_names[5], (time.perf_counter() - t0) * 1000.0, k_base, ks, X_base, y_base, eval_slice, Cs, ys)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Cr, kr, yr, _ = kfinder_reproject_step(
                X_drift, Ck, k_max=k_max, sub_n=min(SUB_N, 16384),
                spherical=is_sph, robust_cap_q=0.95, seed=s,
            )
            torch.cuda.synchronize()
            _rec(row_names[6], (time.perf_counter() - t0) * 1000.0, k_drift, kr, X_drift, y_drift, eval_slice, Cr, yr)

            if tid == 5:
                torch.manual_seed(s)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                Cdc, kdc, ydc, _ = kfinder_v11(
                    X_drift, k_max=k_max, sub_n=min(SUB_N, 16384),
                    spherical=is_sph, robust_cap_q=0.95, seed=s,
                )
                torch.cuda.synchronize()
                _rec(row_names[7], (time.perf_counter() - t0) * 1000.0, k_drift, kdc, X_drift, y_drift, eval_slice, Cdc, ydc)

            del X_base, y_base, X_drift, y_drift
            torch.cuda.empty_cache()

        print(f"\n>>> {title}")
        print("-" * line_w)
        print(
            f"{'Method':<44} | {'Fit ms':<{w_ms}} | {'K*':<4} | {'K_f':<{w_k}} | "
            f"{'ARI':<{w_sc}} | {'NMI':<{w_sc}} | {'MSE':<{w_mse}} | {'Sph-MSE':<{w_sph}}"
        )
        print("-" * line_w)

        for name in row_names:
            st = m_stats[name]
            k_star_str = f"{int(round(st['k_star'][0]))}"
            print(
                f"{name:<44} | "
                f"{_fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{k_star_str:<4} | "
                f"{_fmt_k(st['kf'], err_mode):<{w_k}} | "
                f"{_fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{_fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{_fmt_stat(st['mse'], '.4f', err_mode, 9 if multi else 0, 8 if multi else 0):<{w_mse}} | "
                f"{_fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}}"
            )

# =====================================================================
# CLI Entrypoint
# =====================================================================

def main():
    assert torch.cuda.is_available(), "CUDA GPU required for Triton cluster benchmarks"

    parser = argparse.ArgumentParser(description="Complete Benchmark Suite for triton_clusters.py")
    parser.add_argument("--suite", choices=["all", "reproj", "kmeans", "kvars", "kfinder"], default="all")
    parser.add_argument("--n", type=int, default=65536, help="Number of data points")
    parser.add_argument("--d", type=int, default=128, help="Feature dimension")
    parser.add_argument("--k", type=int, default=16, help="True number of clusters")
    parser.add_argument("--sub-n", type=int, default=16384, help="Subsample size for Triton engines")
    parser.add_argument("--drift-scale", type=float, default=0.06, help="Drift magnitude")
    parser.add_argument("--seed", type=int, default=42, help="Base seed")
    parser.add_argument("--num-seeds", type=int, default=3, help="Number of consecutive seeds starting at --seed")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Explicit list of seeds (overrides --seed/--num-seeds)")
    parser.add_argument("--err", choices=["std", "sem"], default="std", help="Error bar metric across seeds")
    parser.add_argument("--tasks", type=int, nargs="*", default=None, help="Specific task IDs to run")
    parser.add_argument("--sklearn", action="store_true", help="Include CPU sklearn MiniBatchKMeans baseline")
    args = parser.parse_args()

    if args.suite in ("all", "reproj"):
        benchmark_reproj(args)
    if args.suite in ("all", "kmeans"):
        benchmark_kmeans(args)
    if args.suite in ("all", "kvars"):
        benchmark_kvars(args)
    if args.suite in ("all", "kfinder"):
        benchmark_kfinder(args)


if __name__ == "__main__":
    main()