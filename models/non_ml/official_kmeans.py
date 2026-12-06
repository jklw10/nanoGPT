"""
bench_official_datasets.py
Official Embedding & Vector Search Benchmark for Engine v11.
Evaluates: Fit Time, Train MSE, Held-out Test MSE, Dead Clusters, Imbalance,
and exact IVF-Flat Recall@10 (nprobe=4, 16) directly on GPU without needing faiss.
"""

from __future__ import annotations
import argparse
import math
import os
import time
import urllib.request
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from models.non_ml.triton_kmeans import (
    run_engine_v11_triton,
    triton_reproject_lloyd_step,
    warmup_graphs,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")


# =====================================================================
# 1. Official Dataset Registry & Downloader
# =====================================================================

DATASETS = {
    "sift1m": {
        "urls": [
            "https://huggingface.co/datasets/hhy3/ann-datasets/resolve/main/sift-128-euclidean.hdf5",
            "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
        ],
        "filename": "sift-128-euclidean.hdf5",
        "desc": "SIFT-1M (1M x 128, L2)",
    },
    "agnews1024": {
        "urls": [
            "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/agnews-mxbai-1024-euclidean.hdf5",
        ],
        "filename": "agnews-mxbai-1024-euclidean.hdf5",
        "desc": "VIBE AGNews-mxbai (769k x 1024, L2)",
    },
    "clip512": {
        "urls": [
            "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/imagenet-clip-512-normalized.hdf5",
        ],
        "filename": "imagenet-clip-512-normalized.hdf5",
        "desc": "VIBE ImageNet-CLIP (1.28M x 512, Norm)",
    },
    "gist960": {
        "urls": [
            "https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-assets/resolve/main/ann-benchmarks/gist-960-euclidean.hdf5",
            "https://ann-benchmarks.com/gist-960-euclidean.hdf5",
        ],
        "filename": "gist-960-euclidean.hdf5",
        "desc": "GIST-1M (1M x 960, L2)",
    },
}


def _download_with_headers(urls: list[str], dst_path: str):
    tmp_path = dst_path + ".tmp"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    last_err = None

    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                chunk_sz = 1024 * 1024  # 1 MB
                with open(tmp_path, "wb") as f:
                    while True:
                        buf = resp.read(chunk_sz)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total > 0:
                            pct = 100.0 * done / total
                            print(
                                f"\r    Downloading: {pct:5.1f}% ({done / 1048576:,.1f} / {total / 1048576:,.1f} MB)",
                                end="",
                                flush=True,
                            )
                        else:
                            print(f"\r    Downloading: {done / 1048576:,.1f} MB", end="", flush=True)
            print()
            os.replace(tmp_path, dst_path)
            return
        except Exception as e:
            last_err = e
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            print(f"\n    [!] Mirror failed ({e}), trying next...")

    raise RuntimeError(f"All mirrors failed for {dst_path}: {last_err}")


def load_official_dataset(key: str, cache_dir: str = "./data/cluster"):
    os.makedirs(cache_dir, exist_ok=True)
    meta = DATASETS[key]
    fpath = os.path.join(cache_dir, meta["filename"])

    if not os.path.exists(fpath):
        print(f"[+] Fetching {meta['desc']} -> {fpath}")
        _download_with_headers(meta["urls"], fpath)

    with h5py.File(fpath, "r") as f:
        train_np = np.asarray(f["train"], dtype=np.float32)
        test_np = np.asarray(f["test"], dtype=np.float32)
        gt_np = np.asarray(f["neighbors"][:, :10], dtype=np.int64) if "neighbors" in f else None

    X_train = torch.from_numpy(train_np).to(device, non_blocking=True)
    X_test = torch.from_numpy(test_np).to(device, non_blocking=True)
    gt = torch.from_numpy(gt_np).to(device, non_blocking=True) if gt_np is not None else None
    torch.cuda.synchronize()
    return meta["desc"], X_train, X_test, gt


# =====================================================================
# 2. GPU Baselines: k-means++, CuBLAS Lloyd, and CuBLAS e-means
# =====================================================================

@torch.no_grad()
def init_kmeans_pp_gpu(X: torch.Tensor, k: int, chunk_size: int = 131072) -> torch.Tensor:
    """Exact chunked GPU k-means++ initialization."""
    n, d = X.shape
    C = torch.empty((k, d), device=X.device, dtype=torch.float32)
    idx0 = int(torch.randint(0, n, (1,), device=X.device).item())
    C[0] = X[idx0]

    x_sq = (X * X).sum(dim=1)
    min_d2 = torch.empty(n, device=X.device, dtype=torch.float32)

    c0 = C[0]
    c0_sq = float((c0 * c0).sum().item())
    for i in range(0, n, chunk_size):
        chunk = X[i : i + chunk_size]
        d2 = x_sq[i : i + chunk_size] + c0_sq - 2.0 * (chunk @ c0)
        min_d2[i : i + chunk_size] = torch.clamp(d2, min=0.0)

    for j in range(1, k):
        # torch.multinomial handles up to 2^24 categories (16.7M)
        total = min_d2.sum()
        if total <= 1e-12:
            idx = int(torch.randint(0, n, (1,), device=X.device).item())
        else:
            idx = int(torch.multinomial(min_d2, 1).item())
        cj = X[idx]
        C[j] = cj
        cj_sq = float((cj * cj).sum().item())
        for i in range(0, n, chunk_size):
            chunk = X[i : i + chunk_size]
            d2 = x_sq[i : i + chunk_size] + cj_sq - 2.0 * (chunk @ cj)
            min_d2[i : i + chunk_size] = torch.minimum(min_d2[i : i + chunk_size], torch.clamp(d2, min=0.0))

    return C


@torch.no_grad()
def run_lloyd_cublas(
    X: torch.Tensor,
    k: int,
    iters: int = 15,
    init_mode: str = "kmeans++",
    init_C: torch.Tensor | None = None,
) -> torch.Tensor:
    n, _ = X.shape
    if init_C is not None:
        C = init_C.clone()
    elif init_mode == "kmeans++":
        C = init_kmeans_pp_gpu(X, k)
    else:
        C = X[torch.randperm(n, device=X.device)[:k]].clone()

    chunk_size = 65536
    for _ in range(iters):
        c_half = 0.5 * (C * C).sum(dim=1)
        new_C = torch.zeros_like(C)
        counts = torch.zeros(k, 1, device=X.device, dtype=X.dtype)

        for i in range(0, n, chunk_size):
            X_chunk = X[i : i + chunk_size]
            scores = torch.addmm(-c_half, X_chunk, C.T)
            assign = torch.argmax(scores, dim=1)
            O = torch.zeros(X_chunk.shape[0], k, device=X.device, dtype=X.dtype)
            O.scatter_(1, assign.unsqueeze(1), 1.0)
            new_C += O.T @ X_chunk
            counts += O.sum(dim=0, keepdim=True).T

        dead = counts == 0
        C = torch.where(dead, C, new_C / torch.clamp(counts, min=1.0))
    return C


def _emeans_step_cublas(B_X: torch.Tensor, C: torch.Tensor, S: torch.Tensor, N_stat: torch.Tensor, alpha: float):
    c_half_norm = 0.5 * (C * C).sum(dim=1)
    scores = torch.addmm(-c_half_norm, B_X, C.T)
    assign = torch.argmax(scores, dim=1)

    k = C.shape[0]
    O = torch.zeros(B_X.shape[0], k, device=B_X.device, dtype=torch.float32)
    O.scatter_(1, assign.unsqueeze(1), 1.0)

    s_batch = O.T @ B_X.to(torch.float32)
    n_batch = O.sum(dim=0, keepdim=True).T

    S = (1.0 - alpha) * S + alpha * s_batch
    N_stat = (1.0 - alpha) * N_stat + alpha * n_batch

    valid = N_stat.squeeze(1) > 1e-6
    new_C = (S / torch.clamp(N_stat, min=1e-6)).to(C.dtype)
    return torch.where(valid.unsqueeze(1), new_C, C), S, N_stat


@torch.no_grad()
def run_emeans_cublas(X: torch.Tensor, k: int, epochs: float = 1.5, final_polish: bool = False) -> torch.Tensor:
    n, d = X.shape
    B = 0.035 * (k ** 0.13) * (n ** 0.88) * (epochs ** 0.81)
    B = max(k * 2, min(int(round(B)), n))
    B = min(((B + 127) // 128) * 128, n)

    a0 = min(max(float(0.824 * (k ** -0.46) * (B ** 0.90) * (n ** -0.45) * (epochs ** -0.11)), 0.01), 1.0)
    n_batches = max(1, int((n * epochs) // B))

    C = X[torch.randperm(n, device=X.device)[:k]].clone()
    N_stat = torch.full((k, 1), 1e-10, device=X.device, dtype=torch.float32)
    S = C.to(torch.float32) * 1e-10

    fac = torch.ones(d, device=X.device, dtype=torch.float32)
    fac[::2] += 1.0 / 1024.0
    fac[1::2] -= 1.0 / 1024.0

    for step in range(n_batches):
        progress = float(step) / float(n_batches)
        alpha = a0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
        B_X = X[torch.randint(0, n, (B,), device=X.device)]
        C, S, N_stat = _emeans_step_cublas(B_X, C, S, N_stat, alpha)

        if (step + 1) % 5 == 0:
            dead_mask = N_stat.squeeze(1) < 0.1 * N_stat.mean().item()
            dead_indices = torch.where(dead_mask)[0]
            if len(dead_indices) > 0:
                active_weights = torch.clamp(N_stat.squeeze(1), min=0.0).clone()
                active_weights[dead_mask] = 0.0
                num_active = int((active_weights > 0).sum().item())
                if num_active > 0:
                    num_revive = min(len(dead_indices), num_active)
                    donors = torch.multinomial(active_weights, num_revive, replacement=False)
                    target_dead = dead_indices[:num_revive]
                    half_n = 0.5 * N_stat[donors]
                    c_donor = C[donors].to(torch.float32)
                    c1, c2 = c_donor * fac, c_donor * (2.0 - fac)
                    N_stat[donors], N_stat[target_dead] = half_n, half_n
                    S[donors], S[target_dead] = c1 * half_n, c2 * half_n
                    C[donors], C[target_dead] = c1.to(X.dtype), c2.to(X.dtype)

    if final_polish:
        return run_lloyd_cublas(X, k, iters=1, init_C=C)
    return C


# =====================================================================
# 3. FAISS-Standard Evaluation Metrics (MSE, Dead, Imbalance, IVF R@10)
# =====================================================================

@torch.no_grad()
def evaluate_clustering_stats(X: torch.Tensor, C: torch.Tensor):
    """Returns (mse, dead_clusters, imbalance_factor, train_assign)."""
    n = X.shape[0]
    k = C.shape[0]
    chunk_size = 65536
    c_half = 0.5 * (C * C).sum(dim=1)
    total_sq = 0.0
    counts = torch.zeros(k, device=X.device, dtype=torch.int64)
    assign_all = torch.empty(n, device=X.device, dtype=torch.int32)

    for i in range(0, n, chunk_size):
        chunk = X[i : i + chunk_size]
        scores = torch.addmm(-c_half, chunk, C.T)
        best, assign = torch.max(scores, dim=1)
        x_sq = (chunk * chunk).sum(dim=1)
        total_sq += torch.clamp(x_sq - 2.0 * best, min=0.0).sum().item()
        assign_all[i : i + chunk_size] = assign.to(torch.int32)
        counts.scatter_add_(0, assign, torch.ones(chunk.shape[0], device=X.device, dtype=torch.int64))

    mse = total_sq / n
    dead = int((counts == 0).sum().item())
    # FAISS imbalance: k * sum(n_j^2) / n^2  (1.0 = perfectly balanced)
    imbalance = float(k) * float((counts.double() ** 2).sum().item()) / (float(n) ** 2)
    return mse, dead, imbalance, assign_all


@torch.no_grad()
def evaluate_mse_only(X: torch.Tensor, C: torch.Tensor) -> float:
    n = X.shape[0]
    chunk_size = 65536
    c_half = 0.5 * (C * C).sum(dim=1)
    total_sq = 0.0
    for i in range(0, n, chunk_size):
        chunk = X[i : i + chunk_size]
        scores = torch.addmm(-c_half, chunk, C.T)
        best = torch.max(scores, dim=1).values
        x_sq = (chunk * chunk).sum(dim=1)
        total_sq += torch.clamp(x_sq - 2.0 * best, min=0.0).sum().item()
    return total_sq / n


@torch.no_grad()
def evaluate_ivf_recall10(
    X_train: torch.Tensor,
    train_assign: torch.Tensor,
    C: torch.Tensor,
    X_test: torch.Tensor,
    gt: torch.Tensor | None,
    nprobes: tuple[int, ...] = (4, 16),
    max_queries: int = 1000,
) -> dict[int, float]:
    """Exact GPU simulation of faiss.IndexIVFFlat Recall@10."""
    if gt is None:
        return {np: float("nan") for np in nprobes}

    k = C.shape[0]
    Q = min(X_test.shape[0], max_queries)
    X_q = X_test[:Q]
    gt_q = gt[:Q, :10]

    # Build inverted lists sorted by centroid ID
    order = torch.argsort(train_assign.long())
    X_sorted = X_train[order]
    counts = torch.bincount(train_assign.long(), minlength=k)
    ends = torch.cumsum(counts, dim=0)
    starts = ends - counts

    q_sq = (X_q * X_q).sum(dim=1)
    c_half = 0.5 * (C * C).sum(dim=1)
    q_scores = torch.addmm(-c_half, X_q, C.T)

    results = {}
    max_np = max(nprobes)
    _, top_clusters = torch.topk(q_scores, k=min(max_np, k), dim=1, largest=True)

    for nprobe in nprobes:
        probes = top_clusters[:, :nprobe]
        cand_d2 = torch.full((Q, 10), float("inf"), device=X_train.device, dtype=torch.float32)
        cand_id = torch.full((Q, 10), -1, device=X_train.device, dtype=torch.int64)

        for c in range(k):
            cnt = int(counts[c].item())
            if cnt == 0:
                continue
            q_idx = torch.where((probes == c).any(dim=1))[0]
            if len(q_idx) == 0:
                continue

            s, e = int(starts[c].item()), int(ends[c].item())
            X_c = X_sorted[s:e]
            orig_c = order[s:e]
            x_c_sq = (X_c * X_c).sum(dim=1)

            # Chunk list if a giant cluster is huge
            list_chunk = 65536
            for j in range(0, cnt, list_chunk):
                xc_part = X_c[j : j + list_chunk]
                xc_sq_part = x_c_sq[j : j + list_chunk]
                ids_part = orig_c[j : j + list_chunk]

                d2 = q_sq[q_idx].unsqueeze(1) + xc_sq_part.unsqueeze(0) - 2.0 * (X_q[q_idx] @ xc_part.T)
                top_k = min(10, xc_part.shape[0])
                td, tl = torch.topk(d2, k=top_k, dim=1, largest=False)
                tg = ids_part[tl]

                merged_d = torch.cat([cand_d2[q_idx], td], dim=1)
                merged_id = torch.cat([cand_id[q_idx], tg], dim=1)
                best_d, best_pos = torch.topk(merged_d, k=10, dim=1, largest=False)
                cand_d2[q_idx] = best_d
                cand_id[q_idx] = torch.gather(merged_id, 1, best_pos)

        # Compute exact Recall@10 vs ground truth
        hits = (cand_id.unsqueeze(2) == gt_q.unsqueeze(1)).any(dim=2).float().sum(dim=1)
        results[nprobe] = float((hits / 10.0).mean().item()) * 100.0

    del X_sorted, order
    return results


# =====================================================================
# 4. Main Benchmark Runner
# =====================================================================

def run_official_benchmark(dataset_keys: list[str], k: int, sub_n: int | None, cache_dir: str):
    if sub_n is None:
        sub_n = max(16384, 128 * k)

    print("=" * 118)
    print(f" OFFICIAL EMBEDDING & VECTOR SEARCH BENCHMARK (K={k} | sub_n={sub_n:,})")
    print(f" Hardware: {torch.cuda.get_device_name(0)}")
    print("=" * 118)

    for key in dataset_keys:
        desc, X_train, X_test, gt = load_official_dataset(key, cache_dir=cache_dir)
        n, d = X_train.shape
        eff_sub_n = min(sub_n, n)

        # Proper warmup for exact (k, d, eff_sub_n) BEFORE timing!
        warmup_graphs([(k, d)], sub_n=eff_sub_n, half_x=False, device=str(device))
        _ = triton_reproject_lloyd_step(X_train[:4096], X_train[:k], sub_n=min(2048, n))
        torch.cuda.synchronize()

        def v11_plus_reproject(x):
            c = run_engine_v11_triton(x, k=k, sub_n=eff_sub_n, use_graph=True)
            c = triton_reproject_lloyd_step(x, c, sub_n=1024*128)
            c = triton_reproject_lloyd_step(x, c, sub_n=1024*128)
            return c

        methods = [
            (f"Engine v11 (sub={eff_sub_n//1024}k)",         lambda x: run_engine_v11_triton(x, k=k, sub_n=eff_sub_n, use_graph=True)),
            (f"Engine v11 + 2x Reproject",                   v11_plus_reproject),
            ("e-means (1.5 ep, CuBLAS)",                     lambda x: run_emeans_cublas(x, k=k, epochs=1.5, final_polish=False)),
            ("k-means++ + Lloyd (15 iters)",                 lambda x: run_lloyd_cublas(x, k=k, iters=15, init_mode="kmeans++")),
            ("Uniform + Lloyd (15 iters)",                   lambda x: run_lloyd_cublas(x, k=k, iters=15, init_mode="uniform")),
        ]

        print(f"\n>>> {desc} | Train: {n:,} x {d} | Test: {X_test.shape[0]:,} | K={k}")
        print("-" * 118)
        print(
            f"{'Method':<30} | {'Fit ms':>8} | {'Train MSE':>11} | {'Test MSE':>11} | "
            f"{'Dead':>6} | {'Imbal':>6} | {'R@10 np=4':>9} | {'R@10 np=16':>10}"
        )
        print("-" * 118)

        for name, fn in methods:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            C = fn(X_train)
            torch.cuda.synchronize()
            fit_ms = (time.perf_counter() - t0) * 1000.0

            train_mse, dead, imbal, train_assign = evaluate_clustering_stats(X_train, C)
            test_mse = evaluate_mse_only(X_test, C)
            recalls = evaluate_ivf_recall10(X_train, train_assign, C, X_test, gt, nprobes=(4, 16), max_queries=1000)

            print(
                f"{name:<30} | {fit_ms:8.2f} | {train_mse:11.4f} | {test_mse:11.4f} | "
                f"{dead:>3}/{k:<2} | {imbal:6.2f} | {recalls[4]:8.2f}% | {recalls[16]:9.2f}%"
            )

        del X_train, X_test, gt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["sift1m", "agnews1024"],
        choices=list(DATASETS.keys()) + ["all"],
        help="Which official datasets to benchmark (default: sift1m agnews1024)",
    )
    parser.add_argument("--k", type=int, default=64, help="Number of clusters")
    parser.add_argument("--sub-n", type=int, default=None, help="Subsample size for Engine v11")
    parser.add_argument("--cache-dir", type=str, default="./data/cluster", help="Download cache directory")
    args = parser.parse_args()

    keys = list(DATASETS.keys()) if "all" in args.datasets else args.datasets
    run_official_benchmark(keys, k=args.k, sub_n=args.sub_n, cache_dir=args.cache_dir)