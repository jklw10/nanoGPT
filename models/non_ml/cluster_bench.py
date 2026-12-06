# cluster_bench.py
"""
Harness for Multi-Task Drift Reprojection, Fixed-K, K-Vars, and K-Finder Benchmarks.
Features:
- Complete Poincaré and Spherical geometry support across all suites.
- Declarative dependency-aware filtering (--filter / --match / -m).
- Deterministic vs Tangent-Noise probing comparison with data_seed x algo_seed stability checks.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import math
import re
import time
import torch
import torch.nn.functional as F

try:
    from models.non_ml.triton_kmeans import run_engine_v11_triton
except ImportError:
    run_engine_v11_triton = None

from models.non_ml.triton_utils import to_softsign_ball
from models.non_ml.triton_clusters import (
    kmeans_v11,
    kvars_fit,
    kvars_predict,
    kvars_reproject_step,
    kfinder_v11,
    kfinder_reproject_step,
    triton_reproject_lloyd_step,
    triton_reproject_engine_step,
)

from models.non_ml.cluster_baselines import (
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
from parts.bench_utils import (
    adjusted_rand_index,
    normalized_mutual_info,
    add_seed_args,
    resolve_seeds,
    mean_err,
    fmt_stat,
    fmt_k,
    fmt_cos_match,
    seed_desc,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")


def _matches_filter(name: str, pattern: str | None) -> bool:
    if not pattern:
        return True
    try:
        return bool(re.search(pattern, name, re.IGNORECASE))
    except re.error:
        return pattern.lower() in name.lower()


def _resolve_active(
    labels: list[str],
    pattern: str | None,
    deps: dict[str, tuple[str, ...]] | None = None,
) -> tuple[list[str], set[str]]:
    """Returns (visible_labels_to_print, full_run_set_including_transitive_deps)."""
    visible = [lbl for lbl in labels if _matches_filter(lbl, pattern)]
    run_set = set(visible)
    if deps:
        changed = True
        while changed:
            changed = False
            for lbl in list(run_set):
                for req in deps.get(lbl, ()):
                    if req not in run_set:
                        run_set.add(req)
                        changed = True
    return visible, run_set


def _pairwise_seed_ari(preds: list[torch.Tensor]) -> float | None:
    if len(preds) < 2:
        return None
    vals = [
        adjusted_rand_index(preds[i], preds[j])
        for i in range(len(preds))
        for j in range(i + 1, len(preds))
    ]
    return sum(vals) / len(vals)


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
    seeds = resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1

    base_cold_fn = (
        (lambda x, k, sph: run_engine_v11_triton(x, k, sub_n=SUB_N) if not sph else kmeans_v11(x, k=k, sub_n=SUB_N, metric="spherical", use_graph=True)[0])
        if run_engine_v11_triton is not None
        else (lambda x, k, sph: kmeans_v11(x, k=k, sub_n=SUB_N, metric=("spherical" if sph else "euclidean"), use_graph=True)[0])
    )

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    dummy_sph = F.normalize(dummy, dim=-1)
    c_dum = torch.randn(K, D, device=device)
    c_dum_sph = F.normalize(c_dum, dim=-1)

    _ = base_cold_fn(dummy, K, False)
    _ = kmeans_v11(dummy, k=K, sub_n=SUB_N, metric="euclidean", use_graph=True)[0]
    _ = kmeans_v11(dummy, k=K, sub_n=SUB_N, metric="poincare", use_graph=True)[0]
    if 2 in tasks:
        _ = kmeans_v11(dummy_sph, k=K, sub_n=SUB_N, metric="spherical", use_graph=True)[0]
    for st in (1, 2):
        _ = triton_reproject_lloyd_step(dummy, c_dum, steps=st, sub_n=SUB_N, metric="euclidean")
        _ = triton_reproject_lloyd_step(dummy, c_dum, steps=st, sub_n=SUB_N, metric="poincare")
        _ = triton_reproject_engine_step(dummy, c_dum, sub_n=SUB_N, steps=st, metric="euclidean")
        if 2 in tasks:
            _ = triton_reproject_lloyd_step(dummy_sph, c_dum_sph, steps=st, sub_n=SUB_N, metric="spherical")
            _ = triton_reproject_engine_step(dummy_sph, c_dum_sph, sub_n=SUB_N, steps=st, metric="spherical")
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
    line_w = 40 + 4 + w_ms + w_mse + w_sph + w_cos + w_ovr + 2 * w_match + 24

    print(f" MULTI-TASK DRIFT & REPROJECTION BENCHMARK (N={N:,} | D={D} | K={K} | sub_n={SUB_N:,})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | Filter: {args.filter or 'ALL'} | {seed_desc(seeds, err_mode)}")
  

    for task_id in tasks:
        is_sph = (task_id == 2)
        all_methods = [
            ("Triton Lloyd Reproj (1 pass)",       "Warm", False, lambda x, c: triton_reproject_lloyd_step(x, c, steps=1, sub_n=SUB_N, metric="euclidean")),
            ("Triton Lloyd Reproj (2 passes)",     "Warm", False, lambda x, c: triton_reproject_lloyd_step(x, c, steps=2, sub_n=SUB_N, metric="euclidean")),
            ("Triton Lloyd Reproj (poincare, 2p)", "Warm", False, lambda x, c: triton_reproject_lloyd_step(x, c, steps=2, sub_n=SUB_N, metric="poincare")),
            ("Triton Engine Reproj (1 step)",      "Warm", False, lambda x, c: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=1, metric="euclidean")),
            ("Triton Engine Reproj (2 passes)",    "Warm", False, lambda x, c: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=2, metric="euclidean")),
            ("CuBLAS Lloyd Warm (1 pass, full)",   "Warm", False, lambda x, c: run_lloyd_cublas(x, K, iters=1, init_C=c)),
            ("kmeans_v11 Cold (CUDA Graph)",       "Cold", False, lambda x, c: kmeans_v11(x, k=K, sub_n=SUB_N, metric="euclidean", use_graph=True)[0]),
            ("kmeans_v11 Cold (poincare, Graph)",  "Cold", False, lambda x, c: kmeans_v11(x, k=K, sub_n=SUB_N, metric="poincare", use_graph=True)[0]),
            ("kmeans_v11 Cold (eager)",            "Cold", False, lambda x, c: kmeans_v11(x, k=K, sub_n=SUB_N, metric="euclidean", use_graph=False)[0]),
            ("e-means Cold (1.0 ep)",              "Cold", False, lambda x, c: run_original_emeans(x, K, epochs=1.0, init_C=None)),
            ("CuBLAS Lloyd Cold (15 iters)",       "Cold", False, lambda x, c: run_lloyd_cublas(x, K, iters=15, init_C=None)),
        ]
        if run_engine_v11_triton is not None:
            all_methods.insert(6, ("Engine v11 Cold (CUDA Graph)", "Cold", False, lambda x, c: run_engine_v11_triton(x, K, sub_n=SUB_N)))
        if is_sph:
            all_methods.insert(4, ("Triton Lloyd Reproj (sph=True, 2p)",  "Warm", True, lambda x, c: triton_reproject_lloyd_step(x, c, steps=2, sub_n=SUB_N, metric="spherical")))
            all_methods.insert(5, ("Triton Engine Reproj (sph=True, 1s)", "Warm", True, lambda x, c: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=1, metric="spherical")))
            all_methods.insert(6, ("Triton Engine Reproj (sph=True, 2p)", "Warm", True, lambda x, c: triton_reproject_engine_step(x, c, sub_n=SUB_N, steps=2, metric="spherical")))
            all_methods.insert(7, ("kmeans_v11 Cold (sph=True, Graph)",   "Cold", True, lambda x, c: kmeans_v11(x, k=K, sub_n=SUB_N, metric="spherical", use_graph=True)[0]))

        methods = [m for m in all_methods if _matches_filter(m[0], args.filter)]
        if not methods:
            continue

        title = ""
        base_stats = defaultdict(list)
        m_stats = {name: defaultdict(list) for name, _, _, _ in methods}

        for s in seeds:
            title, X_base, X_drift = generate_task_base_and_drift(task_id, N, D, K, drift_scale=args.drift_scale, seed=s)

            torch.manual_seed(s)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            C_base = base_cold_fn(X_base, K, is_sph)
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
                C_cand = fn(X_drift, C_base)
                torch.cuda.synchronize()
                fit_ms = (time.perf_counter() - t0) * 1000.0

                is_poinc = "poincare" in name.lower()
                X_ev_mse = to_softsign_ball(X_drift, ball_scale=1.0)[0] if is_poinc else X_drift

                mse = evaluate_quantization(X_ev_mse, C_cand, spherical=False)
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
            f"    Initial Fit (t=0): {fmt_stat(base_stats['time'], '.1f', err_mode)} ms | "
            f"Base MSE: {fmt_stat(base_stats['base_mse'], '.4f', err_mode)} | "
            f"Base Sph-MSE: {fmt_stat(base_stats['base_sph'], '.4f', err_mode)}"
        )
        print(
            f"    Frozen Codebook on X_drift: "
            f"MSE = {fmt_stat(base_stats['frz_mse'], '.4f', err_mode)} | "
            f"Sph-MSE = {fmt_stat(base_stats['frz_sph'], '.4f', err_mode)} (No update)"
        )
        print("-" * line_w)
        print(
            f"{'Method':<40} | {'Type':<4} | {'Fit ms':<{w_ms}} | {'MSE':<{w_mse}} | {'Sph-MSE':<{w_sph}} | "
            f"{'Raw Cos':<{w_cos}} | {'Raw Ovr%':<{w_ovr}} | {'Hung Cos (ms)':<{w_match}} | {'Greedy (ms)'}"
        )
        print("-" * line_w)

        for name, m_type, _, _ in methods:
            st = m_stats[name]
            rc_mean, _ = mean_err(st["raw_cos"], err_mode)
            if m_type == "Warm" or rc_mean > 0.3:
                raw_cos_str = fmt_stat(st["raw_cos"], "+.3f", err_mode, 6 if multi else 0, 5 if multi else 0)
            else:
                raw_cos_str = "SCRAMBLED"
            print(
                f"{name:<40} | {m_type:<4} | "
                f"{fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{fmt_stat(st['mse'], '.4f', err_mode, 9 if multi else 0, 8 if multi else 0):<{w_mse}} | "
                f"{fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}} | "
                f"{raw_cos_str:<{w_cos}} | "
                f"{fmt_stat(st['raw_ovr'], '.1f', err_mode, 5 if multi else 0, 4 if multi else 0, '%'):<{w_ovr}} | "
                f"{fmt_cos_match(st['hung_cos'], st['t_hung'], err_mode):<{w_match}} | "
                f"{fmt_cos_match(st['greedy_cos'], st['t_greedy'], err_mode)}"
            )


def benchmark_kmeans(args):
    N, D, K, SUB_N = args.n, args.d, args.k, args.sub_n
    tasks = args.tasks or [1, 2, 3, 4, 6, 7]
    seeds = resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    dummy_sph = F.normalize(dummy, dim=-1)
    for use_g in (True, False):
        _ = kmeans_v11(dummy, k=K, sub_n=SUB_N, metric="euclidean", use_graph=use_g)
        _ = kmeans_v11(dummy, k=K, sub_n=SUB_N, metric="poincare", use_graph=use_g)
        _ = kmeans_v11(dummy_sph, k=K, sub_n=SUB_N, metric="spherical", use_graph=use_g)
    if run_engine_v11_triton is not None:
        _ = run_engine_v11_triton(dummy, k=K, sub_n=SUB_N)
    _ = run_lloyd_cublas(dummy, K, iters=1)
    _ = kmeans_pp_init(dummy, K, seed=args.seed)
    torch.cuda.synchronize()

    w_ms = 16 if multi else 8
    w_mse = 20 if multi else 13
    w_sph = 15 if multi else 9
    w_sc = 15 if multi else 7
    line_w = 40 + w_ms + w_mse + w_sph + 2 * w_sc + 15

    print(f" FIXED-K CLUSTERING BENCHMARK (N={N:,} | D={D} | K={K} | sub_n={SUB_N:,})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | Filter: {args.filter or 'ALL'} | {seed_desc(seeds, err_mode)}")


    for tid in tasks:
        is_sph = (tid == 6)
        all_methods = [
            ("kmeans_v11 (CUDA Graph)",            lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="euclidean", robust_cap_q=None, use_graph=True)),
            ("kmeans_v11 + polish(3)",             lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="euclidean", polish_steps=3, use_graph=True)),
            ("kmeans_v11 (graph, cap=0.95)",       lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="euclidean", robust_cap_q=0.95, use_graph=True)),
            ("kmeans_v11 (eager)",                 lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="euclidean", robust_cap_q=None, use_graph=False)),
            ("kmeans_v11 (graph, poincare)",       lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="poincare", use_graph=True)),
            ("kmeans_v11 (poincare) + pol(3)",     lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="poincare", polish_steps=3, use_graph=True)),
            ("K-Means++ + CuBLAS Lloyd (15 it)",   lambda x, s: (lambda c: (c, assign_euclidean(x, c), {}))(run_lloyd_cublas(x, K, iters=15, init_C=kmeans_pp_init(x, K, seed=s)))),
            ("CuBLAS Lloyd Random Init (15 it)",   lambda x, s: (lambda c: (c, assign_euclidean(x, c), {}))(run_lloyd_cublas(x, K, iters=15))),
            ("e-means (1.0 ep)",                   lambda x, s: (lambda c: (c, assign_euclidean(x, c), {}))(run_original_emeans(x, K, epochs=1.0))),
        ]
        if is_sph:
            all_methods.insert(4, ("kmeans_v11 (graph, sph=True)", lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="spherical", use_graph=True)))
            all_methods.insert(5, ("kmeans_v11 (sph=True) + pol(3)", lambda x, s: kmeans_v11(x, k=K, sub_n=SUB_N, metric="spherical", polish_steps=3, use_graph=True)))
        if run_engine_v11_triton is not None:
            all_methods.insert(1, ("run_engine_v11_triton (CUDA Graph)", lambda x, s: (lambda c: (c, assign_euclidean(x, c), {}))(run_engine_v11_triton(x, k=K, sub_n=SUB_N))))
        if args.sklearn:
            from sklearn.cluster import MiniBatchKMeans
            def _sk_mbk(x, s):
                x_np = x[:min(x.shape[0], SUB_N)].cpu().numpy()
                km = MiniBatchKMeans(n_clusters=K, batch_size=2048, n_init=3, random_state=s).fit(x_np)
                C = torch.tensor(km.cluster_centers_, device=x.device, dtype=x.dtype)
                return C, assign_euclidean(x, C), {}
            all_methods.append(("sklearn MiniBatchKMeans (CPU)", _sk_mbk))

        methods = [m for m in all_methods if _matches_filter(m[0], args.filter)]
        if not methods:
            continue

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
                res = fn(X_base, s)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0

                C, yp = res[0], res[1]
                info = res[2] if len(res) > 2 and isinstance(res[2], dict) else {}

                is_poinc = "poincare" in name.lower() or info.get("metric") == "poincare"
                X_ev_mse = to_softsign_ball(X_base[eval_slice], ball_scale=info.get("ball_scale"))[0] if is_poinc else X_base[eval_slice]

                st = m_stats[name]
                st["fit_ms"].append(ms)
                st["mse"].append(evaluate_quantization(X_ev_mse, C, spherical=False))
                st["sph_mse"].append(evaluate_quantization(X_base[eval_slice], C, spherical=True))
                st["ari"].append(adjusted_rand_index(y_base[eval_slice], yp[eval_slice]))
                st["nmi"].append(normalized_mutual_info(y_base[eval_slice], yp[eval_slice]))

            del X_base, y_base
            torch.cuda.empty_cache()

        print(f"\n>>> {title}")
        print("-" * line_w)
        print(
            f"{'Method':<40} | {'Fit ms':<{w_ms}} | {'Core/Full MSE':<{w_mse}} | "
            f"{'Sph-MSE':<{w_sph}} | {'ARI':<{w_sc}} | {'NMI':<{w_sc}}"
        )
        print("-" * line_w)

        for name, _ in methods:
            st = m_stats[name]
            print(
                f"{name:<40} | "
                f"{fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{fmt_stat(st['mse'], '.4f', err_mode, 9 if multi else 0, 8 if multi else 0):<{w_mse}} | "
                f"{fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}} | "
                f"{fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}}"
            )

def benchmark_kvars(args):
    N, D, K, SUB_N = args.n, args.d, args.k, args.sub_n
    tasks = args.tasks or [1, 2, 3, 4, 5, 7]
    seeds = resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1
    k_init = max(K * 2, 32)
    k_grid = sorted({max(2, K // 2), max(2, (3 * K) // 4), K, min(k_init, K + max(4, K // 2)), k_init})

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    M0, V0, w0, _, info0 = kvars_fit(dummy, k_init=k_init, sub_n=SUB_N)
    _ = kvars_reproject_step(dummy, M0, V0, w0, sub_n=SUB_N, rank1_prev=info0.get("rank1"))
    torch.cuda.synchronize()

    w_ms = 16 if multi else 8
    w_k = 11 if multi else 4
    w_sc = 15 if multi else 7
    w_nll = 16 if multi else 10
    w_mse = 18 if multi else 10
    w_sph = 15 if multi else 9
    line_w = 44 + 6 + w_ms + w_k + 2 * w_sc + w_nll + w_mse + w_sph + 24

    LBL_BASE   = "kvars_fit (auto_merge=True)"
    LBL_CAP    = "kvars_fit (auto_merge=True, cap=0.95)"
    LBL_FIXED  = f"kvars_fit (auto_merge=False, K={K})"
    LBL_GMM    = f"Diag-GMM Soft-EM (Fixed K={K})"
    LBL_BIC    = "Diag-GMM + BIC Sweep (Auto-K)"
    LBL_PRED   = "  -> kvars_predict on X_drift (Frozen)"
    LBL_REPROJ = "  -> kvars_reproject_step on X_drift"

    all_specs = [
        (LBL_BASE,   "AutoK"),
        (LBL_CAP,    "AutoK"),
        (LBL_FIXED,  "FixedK"),
        (LBL_GMM,    "FixedK"),
        (LBL_BIC,    "AutoK"),
        (LBL_PRED,   "Drift"),
        (LBL_REPROJ, "Warm"),
    ]
    deps = {LBL_PRED: (LBL_BASE,), LBL_REPROJ: (LBL_BASE,)}
    visible, run_set = _resolve_active([lbl for lbl, _ in all_specs], args.filter, deps)
    row_specs = [(lbl, typ) for (lbl, typ) in all_specs if lbl in visible]
    if not row_specs:
        return

    def _run_base(Xb, yb, _Xd, _yd, _kb, _s, ctx):
        Mk, Vk, wk, yk, infok = kvars_fit(Xb, k_init=k_init, em_iters=10, auto_merge=True, sub_n=SUB_N)
        ctx["base"] = (Mk, Vk, wk, infok.get("rank1"))
        return Xb, yb, Mk, Vk, wk, yk

    runners = [
        (LBL_BASE,   _run_base),
        (LBL_CAP,    lambda Xb, yb, _Xd, _yd, _kb, _s, _c: (Xb, yb, *kvars_fit(Xb, k_init=k_init, em_iters=10, auto_merge=True, robust_cap_q=0.95, sub_n=SUB_N)[:4])),
        (LBL_FIXED,  lambda Xb, yb, _Xd, _yd, kb, _s, _c: (Xb, yb, *kvars_fit(Xb, k_init=kb, em_iters=10, auto_merge=False, sub_n=SUB_N)[:4])),
        (LBL_GMM,    lambda Xb, yb, _Xd, _yd, kb, s, _c: (Xb, yb, *run_diag_gmm_em(Xb, k=kb, max_iters=20, sub_n=SUB_N, seed=s)[:4])),
        (LBL_BIC,    lambda Xb, yb, _Xd, _yd, _kb, s, _c: (Xb, yb, *run_diag_gmm_bic(Xb, k_candidates=k_grid, max_iters=18, sub_n=SUB_N, seed=s)[:4])),
        (LBL_PRED,   lambda _Xb, _yb, Xd, yd, _kb, _s, ctx: (Xd, yd, ctx["base"][0], ctx["base"][1], ctx["base"][2], kvars_predict(Xd, ctx["base"][0], ctx["base"][1], ctx["base"][2], rank1=ctx["base"][3]))),
        (LBL_REPROJ, lambda _Xb, _yb, Xd, yd, _kb, _s, ctx: (Xd, yd, *kvars_reproject_step(Xd, ctx["base"][0], ctx["base"][1], ctx["base"][2], em_iters=4, auto_merge=True, sub_n=SUB_N, rank1_prev=ctx["base"][3])[:4])),
    ]

    print(f" K-VARS (DIAGONAL GAUSSIAN + COLLISION MERGE) BENCHMARK (N={N:,} | D={D} | K*={K} | k_init={k_init})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | Filter: {args.filter or 'ALL'} | {seed_desc(seeds, err_mode)}")
 

    for tid in tasks:
        title = ""
        m_stats = {label: defaultdict(list) for label, _ in row_specs}

        for s in seeds:
            title, X_base, y_base, X_drift, y_drift, k_base, _, meta = generate_labeled_task(
                tid, N, D, K, drift_scale=args.drift_scale, seed=s
            )
            eval_slice = slice(0, meta["n_core"]) if meta["outliers"] else slice(None)
            ctx: dict = {}

            for label, fn in runners:
                if label not in run_set:
                    continue
                torch.manual_seed(s)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                X_ev, y_ev, M, V, w, assign = fn(X_base, y_base, X_drift, y_drift, k_base, s, ctx)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0

                if label in m_stats:
                    st = m_stats[label]
                    st["fit_ms"].append(ms)
                    st["kf"].append(float(M.shape[0]))
                    st["ari"].append(adjusted_rand_index(y_ev[eval_slice], assign[eval_slice]))
                    st["nmi"].append(normalized_mutual_info(y_ev[eval_slice], assign[eval_slice]))
                    st["nll"].append(diag_gmm_nll(X_ev[eval_slice], M, V, w))
                    st["mse"].append(evaluate_quantization(X_ev[eval_slice], M, spherical=False))
                    st["sph_mse"].append(evaluate_quantization(X_ev[eval_slice], M, spherical=True))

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
                f"{fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{fmt_k(st['kf'], err_mode):<{w_k}} | "
                f"{fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{fmt_stat(st['nll'], '.3f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_nll}} | "
                f"{fmt_stat(st['mse'], '.3f', err_mode, 8 if multi else 0, 7 if multi else 0):<{w_mse}} | "
                f"{fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}}"
            )


def benchmark_kfinder(args):
    N, D, K, SUB_N = args.n, args.d, args.k, args.sub_n
    tasks = args.tasks or [1, 2, 3, 4, 5, 6, 7]
    data_seeds = resolve_seeds(args)
    algo_seeds = list(range(max(1, args.num_algo_seeds)))
    err_mode = args.err
    multi_algo = len(algo_seeds) > 1
    multi = (len(data_seeds) * len(algo_seeds)) > 1
    k_max = max(K * 2, 64)
    k_grid = sorted({max(2, K // 2), max(2, (3 * K) // 4), K, min(k_max, K + max(4, K // 2)), min(k_max, K * 2)})
    sub_kf = min(SUB_N, 16384)

    dummy = torch.randn(min(N, SUB_N), D, device=device)
    for pm in ("deterministic", "tangent_noise"):
        C0, _, _ = kfinder_v11(dummy, k_max=k_max, sub_n=sub_kf, probe_mode=pm)
        _ = kfinder_reproject_step(dummy, C0, k_max=k_max, sub_n=sub_kf, probe_mode=pm)
    torch.cuda.synchronize()

    w_ms = 16 if multi else 8
    w_k = 11 if multi else 4
    w_sc = 15 if multi else 7
    w_mse = 20 if multi else 10
    w_sph = 15 if multi else 9
    w_sari = 7
    line_w = 50 + w_ms + 4 + w_k + 2 * w_sc + w_mse + w_sph + 21 + (w_sari + 3 if multi_algo else 0)

    def _make_kf(pm, met, merge=True, cap=0.95, probes=2, pol=0, ctx_key=None):
        def _fn(Xb, yb, _Xd, _yd, kb, _kd, _a_s, ctx):
            C, y, info = kfinder_v11(
                Xb, k_max=k_max, sub_n=sub_kf, metric=met,
                polish_steps=pol, robust_cap_q=cap, num_probes=probes,
                merge_check=merge, probe_mode=pm,
            )
            if ctx_key is not None:
                ctx[ctx_key] = (C, info)
            return kb, info["k"], Xb, yb, C, y, info
        return _fn

    def _make_reproj(pm, met, ctx_key):
        def _fn(_Xb, _yb, Xd, yd, _kb, kd, _a_s, ctx):
            C_ref, info_ref = ctx[ctx_key]
            C, y, info = kfinder_reproject_step(
                Xd, C_ref, k_max=k_max, sub_n=sub_kf, metric=met,
                robust_cap_q=0.95, probe_mode=pm,
                ball_scale=info_ref.get("ball_scale"),
            )
            return kd, info["k"], Xd, yd, C, y, info
        return _fn

    def _make_cold(pm, met):
        def _fn(_Xb, _yb, Xd, yd, _kb, kd, _a_s, _ctx):
            C, y, info = kfinder_v11(
                Xd, k_max=k_max, sub_n=sub_kf, metric=met,
                robust_cap_q=0.95, probe_mode=pm,
            )
            return kd, info["k"], Xd, yd, C, y, info
        return _fn

    print(f" K-FINDER (AUTO-K DET vs TANGENT-NOISE) BENCHMARK (N={N:,} | D={D} | K*={K} | k_max={k_max})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | Filter: {args.filter or 'ALL'} | "
          f"Data={seed_desc(data_seeds, err_mode)} x AlgoSeeds={len(algo_seeds)}")
    

    probe_modes = [("det", "deterministic"), ("rng", "tangent_noise")]

    for tid in tasks:
        eff_metric = "spherical" if tid == 6 else "euclidean"
        m_tag = "sph" if tid == 6 else "euc"

        runners = []
        for p_tag, p_mode in probe_modes:
            runners.extend([
                (f"kfinder_v11 ({p_tag}, merge=True, {m_tag})",   _make_kf(p_mode, eff_metric, merge=True, cap=0.95, probes=2, ctx_key=(p_tag, "main"))),
                (f"kfinder_v11 ({p_tag}, merge=False, probes=1)", _make_kf(p_mode, eff_metric, merge=False, cap=0.95, probes=1)),
                (f"kfinder_v11 ({p_tag}, robust_cap_q=None)",     _make_kf(p_mode, eff_metric, merge=True, cap=None, probes=2)),
                (f"kfinder_v11 ({p_tag}, poincare, merge=True)",  _make_kf(p_mode, "poincare", merge=True, cap=0.95, probes=2, ctx_key=(p_tag, "poinc"))),
                (f"kfinder_v11 ({p_tag}, poincare) + pol(3)",     _make_kf(p_mode, "poincare", merge=True, cap=0.95, probes=2, pol=3)),
            ])
        runners.extend([
            ("X-Means (BIC, Pelleg & Moore)", lambda Xb, yb, _Xd, _yd, kb, _kd, a_s, _c: (lambda C, k, y: (kb, k, Xb, yb, C, y, None))(*run_xmeans_bic(Xb, k_max=k_max, sub_n=sub_kf, seed=a_s))),
            ("G-Means (Anderson-Darling)",    lambda Xb, yb, _Xd, _yd, kb, _kd, a_s, _c: (lambda C, k, y: (kb, k, Xb, yb, C, y, None))(*run_gmeans(Xb, k_max=k_max, sub_n=sub_kf, seed=a_s))),
            ("Silhouette Sweep (K-Means++)",  lambda Xb, yb, _Xd, _yd, kb, _kd, a_s, _c: (lambda C, k, y: (kb, k, Xb, yb, C, y, None))(*run_silhouette_sweep(Xb, k_candidates=k_grid, sub_n=sub_kf, seed=a_s))),
        ])
        for p_tag, p_mode in probe_modes:
            runners.extend([
                (f"  -> kfinder_reproject_step ({p_tag}) on X_drift",        _make_reproj(p_mode, eff_metric, (p_tag, "main"))),
                (f"  -> kfinder_reproject_step ({p_tag}, poinc) on X_drift", _make_reproj(p_mode, "poincare", (p_tag, "poinc"))),
            ])
        if tid == 5:
            for p_tag, p_mode in probe_modes:
                runners.extend([
                    (f"  -> kfinder_v11 Cold ({p_tag}) on X_drift",        _make_cold(p_mode, eff_metric)),
                    (f"  -> kfinder_v11 Cold ({p_tag}, poinc) on X_drift", _make_cold(p_mode, "poincare")),
                ])

        candidate_labels = [lbl for lbl, _ in runners]
        deps = {}
        for p_tag, _ in probe_modes:
            deps[f"  -> kfinder_reproject_step ({p_tag}) on X_drift"] = (f"kfinder_v11 ({p_tag}, merge=True, {m_tag})",)
            deps[f"  -> kfinder_reproject_step ({p_tag}, poinc) on X_drift"] = (f"kfinder_v11 ({p_tag}, poincare, merge=True)",)

        row_names, run_set = _resolve_active(candidate_labels, args.filter, deps)
        if not row_names:
            continue

        exec_map = dict(runners)
        ordered_exec = [lbl for lbl in candidate_labels if lbl in run_set]
        for p_tag, _ in probe_modes:
            for dep_lbl, base_lbl in [
                (f"  -> kfinder_reproject_step ({p_tag}) on X_drift", f"kfinder_v11 ({p_tag}, merge=True, {m_tag})"),
                (f"  -> kfinder_reproject_step ({p_tag}, poinc) on X_drift", f"kfinder_v11 ({p_tag}, poincare, merge=True)"),
            ]:
                if dep_lbl in ordered_exec and ordered_exec.index(base_lbl) > ordered_exec.index(dep_lbl):
                    ordered_exec.remove(base_lbl)
                    ordered_exec.insert(ordered_exec.index(dep_lbl), base_lbl)

        title = ""
        m_stats = {name: defaultdict(list) for name in row_names}

        for ds in data_seeds:
            title, X_base, y_base, X_drift, y_drift, k_base, k_drift, meta = generate_labeled_task(
                tid, N, D, K, drift_scale=args.drift_scale, seed=ds
            )
            eval_slice = slice(0, meta["n_core"]) if meta["outliers"] else slice(None)
            ds_preds: dict[str, list[torch.Tensor]] = defaultdict(list)

            for a_s in algo_seeds:
                ctx: dict = {}
                for name in ordered_exec:
                    torch.manual_seed(a_s)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    k_star, k_f, X_ev, y_ev, C, assign, info = exec_map[name](
                        X_base, y_base, X_drift, y_drift, k_base, k_drift, a_s, ctx
                    )
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) * 1000.0

                    if name in m_stats:
                        sl = eval_slice
                        st = m_stats[name]
                        st["fit_ms"].append(ms)
                        st["k_star"].append(float(k_star))
                        st["kf"].append(float(k_f))
                        st["ari"].append(adjusted_rand_index(y_ev[sl], assign[sl]))
                        st["nmi"].append(normalized_mutual_info(y_ev[sl], assign[sl]))

                        is_poinc = "poinc" in name.lower() or (info and info.get("metric") == "poincare")
                        X_ev_mse = to_softsign_ball(X_ev[sl], ball_scale=(info.get("ball_scale") if info else None))[0] if is_poinc else X_ev[sl]
                        st["mse"].append(evaluate_quantization(X_ev_mse, C, spherical=False))
                        st["sph_mse"].append(evaluate_quantization(X_ev[sl], C, spherical=True))
                        if multi_algo:
                            ds_preds[name].append(assign[sl])

            if multi_algo:
                for name in row_names:
                    sari = _pairwise_seed_ari(ds_preds[name])
                    if sari is not None:
                        m_stats[name]["seed_ari"].append(sari)

            del X_base, y_base, X_drift, y_drift, ds_preds
            torch.cuda.empty_cache()

        print(f"\n>>> {title}")
        print("-" * line_w)
        print(
            f"{'Method':<50} | {'Fit ms':<{w_ms}} | {'K*':<4} | {'K_f':<{w_k}} | "
            f"{'ARI':<{w_sc}} | {'NMI':<{w_sc}} | {'MSE':<{w_mse}} | {'Sph-MSE':<{w_sph}}"
            + (f" | {'SeedARI':<{w_sari}}" if multi_algo else "")
        )
        print("-" * line_w)

        for name in row_names:
            st = m_stats[name]
            k_star_str = f"{int(round(st['k_star'][0]))}"
            sari_str = ""
            if multi_algo:
                sari_val = sum(st["seed_ari"]) / len(st["seed_ari"]) if st["seed_ari"] else None
                sari_str = f" | {(f'{sari_val:.4f}' if sari_val is not None else '-'):>{w_sari}}"
            print(
                f"{name:<50} | "
                f"{fmt_stat(st['fit_ms'], '.2f', err_mode, 7 if multi else 0, 6 if multi else 0):<{w_ms}} | "
                f"{k_star_str:<4} | "
                f"{fmt_k(st['kf'], err_mode):<{w_k}} | "
                f"{fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sc}} | "
                f"{fmt_stat(st['mse'], '.4f', err_mode, 9 if multi else 0, 8 if multi else 0):<{w_mse}} | "
                f"{fmt_stat(st['sph_mse'], '.4f', err_mode, 6 if multi else 0, 6 if multi else 0):<{w_sph}}"
                + sari_str
            )

# =====================================================================
# CLI Entrypoint
# =====================================================================

def main():
    assert torch.cuda.is_available(), "CUDA GPU required for Triton cluster benchmarks"

    parser = argparse.ArgumentParser(description="Complete Benchmark Suite for triton_clusters.py")
    parser.add_argument("--suite", choices=["all", "reproj", "kmeans", "kvars", "kfinder"], default="all")
    parser.add_argument("-m", "--match", "--filter", dest="filter", type=str, default=None,
                        help="Regex or substring pattern to filter methods by name (case-insensitive)")
    parser.add_argument("--n", type=int, default=65536, help="Number of data points")
    parser.add_argument("--d", type=int, default=128, help="Feature dimension")
    parser.add_argument("--k", type=int, default=16, help="True number of clusters")
    parser.add_argument("--sub-n", type=int, default=16384, help="Subsample size for Triton engines")
    parser.add_argument("--drift-scale", type=float, default=0.06, help="Drift magnitude")
    parser.add_argument("--seed", type=int, default=42, help="Base data seed")
    parser.add_argument("--num-seeds", type=int, default=3, help="Number of consecutive data seeds starting at --seed")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Explicit list of data seeds (overrides --seed/--num-seeds)")
    parser.add_argument("--num-algo-seeds", type=int, default=3, help="Algorithm seeds per data seed for seed^2 stability in kfinder")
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