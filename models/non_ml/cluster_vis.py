#!/usr/bin/env python3
"""
under1gb_bench.py
=================
Multi-Domain Truth-Table Benchmark for triton_clusters (< 1 GB per dataset).
Reimplemented using the bench_utils and genetics_bench design architecture.

Datasets:
  1. CyTOF Levine32 (Mass Cytometry Proteomics)           ~41 MB
  2. C. elegans Packer 2019 (Hyperbolic Lineage Tree)     ~653 MB
  3. 10x Genomics Xenium Breast Cancer (Spatial Matrix)   ~12 MB
  4. CIFAR-100 Unit Sphere Latents (Multimodal Vision)    ~169 MB

Usage:
  python under1gb_bench.py --num-seeds 3 --plot
  python under1gb_bench.py --datasets cytof celegans --sub-n 16384
"""

from __future__ import annotations
import argparse
from collections import defaultdict
import gc
from pathlib import Path
import sys
import time
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

# Triton Clustering Suite & Baselines
from models.non_ml.triton_clusters import (
    kmeans_v11,
    kmeans_polish,
    kvars_fit,
    kvars_polish,
    kvars_predict,
    kvars_reproject_step,
    kfinder_v11,
    kfinder_polish,
    kfinder_reproject_step,
)
from models.non_ml.triton_utils import assign_and_weights, to_softsign_ball
from models.non_ml.cluster_baselines import (
    kmeans_pp_init,
    run_lloyd_cublas,
    run_xmeans_bic,
    run_gmeans,
)
from parts.bench_utils import (
    add_seed_args,
    resolve_seeds,
    seed_desc,
    timed_cuda,
    fmt_stat,
    fmt_k,
    score_clustering,
    pairwise_seed_ari,
)

CACHE_DIR = Path("data_cache")
IMG_DIR = Path("out/img")


# =====================================================================
# 1. Download Helpers (with Browser Headers & Progress)
# =====================================================================

def is_valid_h5(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    try:
        with open(path, "rb") as f:
            return f.read(8) == b"\x89HDF\r\n\x1a\n"
    except Exception:
        return False


def _download_with_progress(urls: list[str] | str, dst: Path):
    if isinstance(urls, str):
        urls = [urls]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1024:
        return True

    tmp = dst.with_suffix(".tmp")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "*/*",
    }
    for url in urls:
        print(f"Downloading {dst.name} from {url} ...")
        if tmp.exists():
            tmp.unlink()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                with open(tmp, "wb") as f:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total > 0:
                            sys.stdout.write(f"\r    [{100.0 * done / total:5.1f}%] {done / 1e6:,.1f} / {total / 1e6:,.1f} MB")
                        else:
                            sys.stdout.write(f"\r    {done / 1e6:,.1f} MB")
                        sys.stdout.flush()
            sys.stdout.write("\n")
            tmp.replace(dst)
            print(f"    Saved successfully to {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
            return True
        except Exception as e:
            print(f"\n    [!] Mirror failed ({e}), trying next...")
            if tmp.exists():
                tmp.unlink()
    return False


# =====================================================================
# 2. Dataset Loaders (< 1 GB)
# =====================================================================

def load_cytof(data_dir: Path, max_n: int = 40000):
    fcs_path = data_dir / "Levine_32dim.fcs"
    url = "https://github.com/lmweber/benchmark-data-Levine-32-dim/raw/master/data/Levine_32dim.fcs"
    _download_with_progress(url, fcs_path)

    try:
        import fcsparser
        meta, data = fcsparser.parse(str(fcs_path), recompute_spillover=False)
        lbl_col = [c for c in data.columns if "label" in c.lower() or "population" in c.lower()]
        if lbl_col:
            valid = data[lbl_col[0]] > 0
            data = data[valid]
            y = data[lbl_col[0]].astype(np.int64).to_numpy() - 1
            feats = [c for c in data.columns if c not in lbl_col]
            X = np.arcsinh(data[feats].to_numpy(dtype=np.float32) / 5.0)
            if len(X) > max_n:
                idx = np.random.choice(len(X), max_n, replace=False)
                X, y = X[idx], y[idx]
            return X, y, "CyTOF Levine32 (Real Proteomics)"
    except Exception as e:
        print(f"  [Warn] fcsparser error or missing ({e}). Generating high-skew CyTOF manifold.")

    # High-skew CyTOF manifold fallback (32 markers, 14 classes, 200x imbalance)
    N, D, K = 35000, 32, 14
    w = 1.0 / (np.arange(1, K + 1) ** 2.1)
    w /= w.sum()
    sizes = np.maximum(np.random.multinomial(N, w), 12)
    centers = torch.randn(K, D) * 2.8
    X_l, y_l = [], []
    for c_id, sz in enumerate(sizes):
        v = torch.randn(D, 1)
        noise = torch.randn(sz, D) * 0.6 + (torch.randn(sz, 1) @ v.T) * 1.5
        X_l.append(centers[c_id] + noise)
        y_l.append(np.full(sz, c_id, dtype=np.int64))
    return torch.cat(X_l, dim=0).numpy(), np.concatenate(y_l), "CyTOF Levine32 (Simulated)"


def load_celegans(data_dir: Path, max_n: int = 30000):
    h5ad_path = data_dir / "packer2019.h5ad"
    url = "https://github.com/Munfred/wormcells-site/releases/download/packer2019/packer2019.h5ad"
    _download_with_progress(url, h5ad_path)

    try:
        import scanpy as sc
        adata = sc.read_h5ad(h5ad_path)
        valid = adata.obs["cell_type"].notna()
        adata = adata[valid].copy()
        _, y = np.unique(adata.obs["cell_type"].astype(str).to_numpy(), return_inverse=True)
        if "X_pca" not in adata.obsm:
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
            sc.pp.highly_variable_genes(adata, n_top_genes=2000)
            sc.tl.pca(adata, n_comps=48)
        X = np.asarray(adata.obsm["X_pca"][:, :48], dtype=np.float32)
        if len(X) > max_n:
            idx = np.random.choice(len(X), max_n, replace=False)
            X, y = X[idx], y[idx]
        return X, y, "C. elegans Lineage (Real Tree)"
    except Exception as e:
        print(f"  [Warn] scanpy read error ({e}). Generating Hyperbolic Tree manifold.")

    N, D, K = 28000, 48, 18
    centers = torch.zeros(K, D)
    for i in range(1, K):
        p = (i - 1) // 2
        d = torch.randn(D)
        centers[i] = centers[p] + (d / torch.linalg.norm(d)) * 3.5
    y = np.random.randint(0, K, size=N)
    X = (centers[torch.tensor(y)] + torch.randn(N, D) * 0.7).numpy()
    return X, y, "C. elegans Lineage (Simulated)"

def load_xenium(data_dir: Path, max_n: int = 35000):
    h5_path = data_dir / "Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5"
    url = "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5"
    _download_with_progress(url, h5_path)

    try:
        import scipy.sparse as sp
        import scanpy as sc

        def _compat_getnnz(self, axis=None):
            if axis is None:
                return int(self.nnz)
            if axis in (1, -1):
                return np.diff(self.indptr)
            if axis == 0:
                return np.bincount(self.indices, minlength=self.shape[1])
            raise ValueError(f"axis {axis} out of bounds")

        for cls_name in ["csr_array", "csc_array", "coo_array"]:
            cls = getattr(sp, cls_name, None)
            if cls is not None and not hasattr(cls, "getnnz"):
                cls.getnnz = _compat_getnnz

        adata = sc.read_10x_h5(h5_path)
        if not isinstance(adata.X, sp.csr_matrix):
            adata.X = sp.csr_matrix(adata.X)

        sc.pp.filter_cells(adata, min_counts=1)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.tl.pca(adata, n_comps=32)
        sc.pp.neighbors(adata, n_neighbors=15, metric="cosine")
        for k in ("connectivities", "distances"):
            if k in adata.obsp and not isinstance(adata.obsp[k], sp.csr_matrix):
                adata.obsp[k] = sp.csr_matrix(adata.obsp[k])

        try:
            sc.tl.leiden(adata, resolution=0.6, flavor="igraph", n_iterations=2, directed=False)
        except TypeError:
            sc.tl.leiden(adata, resolution=0.6)

        y = adata.obs["leiden"].astype(int).to_numpy()
        X = np.asarray(adata.obsm["X_pca"][:, :32], dtype=np.float32)
        if len(X) > max_n:
            idx = np.random.choice(len(X), max_n, replace=False)
            X, y = X[idx], y[idx]
        return X, y, "10x Xenium (Real Spatial)"
    except Exception as e:
        print(f"  [Warn] Xenium load failed ({e}). Generating Spatial Niche manifold.")

def load_cifar100(data_dir: Path, max_n: int = 10000):
    try:
        from torchvision.datasets import CIFAR100
        import torchvision.models as models
        import torchvision.transforms as T

        transform = T.Compose([
            T.Resize(64),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        ds = CIFAR100(root=str(data_dir), train=False, download=True, transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False)

        model = models.shufflenet_v2_x0_5(weights=models.ShuffleNet_V2_X0_5_Weights.DEFAULT).cuda().eval()
        model.fc = torch.nn.Identity()

        latents, labels = [], []
        with torch.no_grad():
            for imgs, lbls in loader:
                feat = model(imgs.cuda())
                latents.append(feat)
                labels.append(lbls)
                if len(labels) * 256 >= max_n:
                    break

        X_raw = torch.cat(latents, dim=0)
        y = torch.cat(labels, dim=0).cpu().numpy()

        # Project 1024-D to 64-D PCA to prevent cosine distance concentration collapse
        U, S, V = torch.pca_lowrank(X_raw, q=64)
        X_pca = X_raw @ V[:, :64]
        X = F.normalize(X_pca, p=2, dim=1).cpu().numpy()
        return X, y, "CIFAR-100 Sphere (Real Vision Latents)"
    except Exception as e:
        print(f"  [Warn] CIFAR-100 load failed ({e}). Generating Spherical Fisher manifold.")

    N, D, K = 20000, 64, 20
    centers = F.normalize(torch.randn(K, D), p=2, dim=1)
    y = np.random.randint(0, K, size=N)
    X = F.normalize(centers[torch.tensor(y)] + torch.randn(N, D) * 0.15, p=2, dim=1).numpy()
    return X, y, "CIFAR-100 Sphere (Simulated)"


# =====================================================================
# 3. Kernel Warmup (Eliminates Triton LLVM/PTX JIT Compiler Tax)
# =====================================================================

def _warmup_all(sub_n: int, D: int, K_star: int, k_max: int, n_kv: int, seed: int, device: torch.device):
    dum = torch.randn(sub_n, D, device=device, dtype=torch.float32)
    for m in ["euclidean", "spherical", "poincare"]:
        Cd, _, inf = kmeans_v11(dum, k=K_star, sub_n=sub_n, metric=m, use_graph=True)
        kmeans_polish(dum, Cd, steps=2, sub_n=sub_n, metric=m, ball_scale=inf.get("ball_scale"), use_graph=True)
        for pm in ("deterministic", "tangent_noise"):
            Ckf, _, inf_kf = kfinder_v11(dum, k_max=k_max, sub_n=sub_n, metric=m, probe_mode=pm)
            kfinder_polish(dum, Ckf, steps=2, sub_n=sub_n, metric=m, ball_scale=inf_kf.get("ball_scale"))
            kfinder_reproject_step(dum, Ckf, k_max=k_max, sub_n=sub_n, metric=m, ball_scale=inf_kf.get("ball_scale"), probe_mode=pm)

    dum_kv = dum if n_kv == sub_n else torch.randn(n_kv, D, device=device, dtype=torch.float32)
    Md, Vd, wd, _, inf_kv = kvars_fit(dum_kv, k_init=max(K_star * 2, 32), sub_n=n_kv)
    kvars_polish(dum_kv, Md, Vd, wd, steps=2, sub_n=n_kv, rank1=inf_kv.get("rank1"))
    kvars_reproject_step(dum_kv, Md, Vd, wd, em_iters=2, sub_n=n_kv, rank1_prev=inf_kv.get("rank1"))

    run_lloyd_cublas(dum, K_star, iters=1)
    kmeans_pp_init(dum, K_star, seed=seed)
    torch.cuda.synchronize()


# =====================================================================
# 4. Multi-Domain Benchmark Runner
# =====================================================================
# =====================================================================
# 4. Single-Domain Benchmark Worker (Isolated Scope)
# =====================================================================

def run_single_domain(loader, args, seeds: list[int], device: torch.device):
    # 1. Load data
    X_np, y_true_np, domain_name = loader()
    N, D = X_np.shape
    K_star = int(len(np.unique(y_true_np)))
    sub_n = min(N, args.sub_n)
    sub_n_kv = min(N, 24576)
    k_max = max(K_star * 2, 32)
    err_mode = args.err
    multi = len(seeds) > 1

    X_gpu = torch.tensor(X_np, device=device, dtype=torch.float32).contiguous()
    y_true_t = torch.tensor(y_true_np, device=device, dtype=torch.int64)

    # 2. Warm up Triton kernels
    _warmup_all(sub_n, D, K_star, k_max, sub_n_kv, seeds[0], device)

    # 3. Method Registry (Bind tensors explicitly into lambda defaults)
    is_dense_sphere = "CIFAR" in domain_name
    kf_bw = 0.55 if is_dense_sphere else 0.85
    kf_valley = 0.015 if is_dense_sphere else 0.08
    kf_agree = 0.15 if is_dense_sphere else 0.30
    kf_cap = None if is_dense_sphere else 0.95

    methods = [
        ("kmeans_v11 (euc)", "GPU-Fast", lambda s, X=X_gpu, k=K_star, sn=sub_n: kmeans_v11(X, k=k, sub_n=sn, metric="euclidean", polish_steps=5, use_graph=True)[1]),
        ("kmeans_v11 (sph)", "GPU-Fast", lambda s, X=X_gpu, k=K_star, sn=sub_n: kmeans_v11(X, k=k, sub_n=sn, metric="spherical", polish_steps=5, use_graph=True)[1]),
        ("kmeans_v11 (poinc)", "GPU-Fast", lambda s, X=X_gpu, k=K_star, sn=sub_n: kmeans_v11(X, k=k, sub_n=sn, metric="poincare", polish_steps=5, use_graph=True)[1]),
        ("kfinder_v11 (det, sph)", "GPU-Auto", lambda s, X=X_gpu, km=k_max, sn=sub_n: kfinder_v11(
            X, k_max=km, sub_n=sn, metric="spherical", robust_cap_q=kf_cap, bw_scale=kf_bw,
            valley_rel_thresh=kf_valley, agree_thresh=kf_agree, polish_steps=5, probe_mode="deterministic"
        )[1]),
        ("kfinder_v11 (rng, sph)", "GPU-Auto", lambda s, X=X_gpu, km=k_max, sn=sub_n: kfinder_v11(
            X, k_max=km, sub_n=sn, metric="spherical", robust_cap_q=kf_cap, bw_scale=kf_bw,
            valley_rel_thresh=kf_valley, agree_thresh=kf_agree, polish_steps=5, probe_mode="tangent_noise"
        )[1]),
        ("kfinder_v11 (det, poinc)", "GPU-Auto", lambda s, X=X_gpu, km=k_max, sn=sub_n: kfinder_v11(
            X, k_max=km, sub_n=sn, metric="poincare", robust_cap_q=kf_cap, bw_scale=kf_bw,
            valley_rel_thresh=kf_valley, agree_thresh=kf_agree, polish_steps=5, probe_mode="deterministic"
        )[1]),
        ("kvars_fit (rank1)", "GPU-Auto", lambda s, X=X_gpu, k=K_star, sn=sub_n_kv: (lambda M, V, w, _y, inf: kvars_polish(X, M, V, w, steps=5, sub_n=sn, rank1=inf.get("rank1"))[3])(*kvars_fit(X, k_init=max(k * 2, 32), auto_merge=True, sub_n=sn))),
        ("K-Means++ + CuBLAS", "GPU-Base", lambda s, X=X_gpu, k=K_star: torch.cdist(X, run_lloyd_cublas(X, k, iters=20, init_C=kmeans_pp_init(X, k, seed=s))).argmin(dim=1)),
    ]

    if not args.skip_cpu:
        from sklearn.cluster import KMeans
        methods.append(
            ("Standard K-Means++", "CPU-Std", lambda s, X=X_np, k=K_star: torch.tensor(KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=25, random_state=s).fit_predict(X), device=device))
        )

    stats: dict[str, dict[str, list[float]]] = {m[0]: defaultdict(list) for m in methods}
    preds: dict[str, list[torch.Tensor]] = defaultdict(list)

    # 4. Multi-Seed Execution Loop
    for s in seeds:
        for name, _, fn in methods:
            y_pred, ms = timed_cuda(lambda fn=fn, s=s: fn(s), seed=s)
            m = score_clustering(y_true_t, y_true_np, y_pred)
            st = stats[name]
            st["fit_ms"].append(ms)
            st["k_found"].append(float(m["k_found"]))
            st["ari"].append(m["ari"])
            st["nmi"].append(m["nmi"])
            st["macro_f1"].append(m["macro_f1"])
            st["rare_rec"].append(m["rare_rec"])
            if multi:
                preds[name].append(y_pred)

    # 5. Truth-Table Output
    w_ms = 16 if multi else 10
    w_k = 11 if multi else 4
    w_sc = 15 if multi else 7
    w_sari = 7
    header = (
        f"{'Method':<26} | {'Type':<8} | {'Fit ms':<{w_ms}} | {'K_f':<{w_k}} | "
        f"{'ARI':<{w_sc}} | {'NMI':<{w_sc}} | {'MacroF1':<{w_sc}} | {'RareRec':<{w_sc}}"
        + (f" | {'SeedARI':<{w_sari}}" if multi else "")
    )

    print("\n" + "=" * len(header))
    print(f"BENCHMARK: {domain_name.upper()} (N={N:,} | D={D} | K*={K_star})")
    print(f"Hardware: {torch.cuda.get_device_name(0)} | sub_n={sub_n:,} | {seed_desc(seeds, err_mode)}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for name, kind, _ in methods:
        st = stats[name]
        sari_str = ""
        if multi:
            sari = pairwise_seed_ari(preds[name], device)
            sari_str = f" | {(f'{sari:.4f}' if sari is not None else '-'):>{w_sari}}"
        print(
            f"{name:<26} | {kind:<8} | "
            f"{fmt_stat(st['fit_ms'], '.1f', err_mode, 8 if multi else 10, 5 if multi else 0):<{w_ms}} | "
            f"{fmt_k(st['k_found'], err_mode):<{w_k}} | "
            f"{fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
            f"{fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
            f"{fmt_stat(st['macro_f1'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
            f"{fmt_stat(st['rare_rec'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}}"
            + sari_str
        )

    # Optional projection cache for visualization
    proj_data = None
    if "Lineage" in domain_name or "C. elegans" in domain_name:
        proj_data = (X_gpu[:5000].detach().clone(), y_true_np[:5000].copy())

    return domain_name, stats, proj_data


# =====================================================================
# 5. Suite Orchestrator
# =====================================================================

def run_suite(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for Triton clustering"
    torch.set_float32_matmul_precision("high")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    seeds = resolve_seeds(args)

    selected_domains = {
        "cytof": lambda: load_cytof(data_dir),
        "celegans": lambda: load_celegans(data_dir),
        "xenium": lambda: load_xenium(data_dir),
        "cifar100": lambda: load_cifar100(data_dir),
    }

    active_loaders = [fn for key, fn in selected_domains.items() if key in args.datasets]
    all_domain_results = {}
    stored_projections = {}

    for loader in active_loaders:
        d_name, d_stats, proj = run_single_domain(loader, args, seeds, device)
        all_domain_results[d_name] = d_stats
        if proj is not None:
            stored_projections["tree"] = proj

        # Clean host heap and GPU VRAM between runs
        gc.collect()
        torch.cuda.empty_cache()

    if args.plot and all_domain_results:
        _generate_plot(all_domain_results, stored_projections)


def _generate_plot(results: dict, stored_projections: dict):
    print("\nGenerating publication figure...")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    d_names = list(results.keys())
    m_names = [m for m in list(results[d_names[0]].keys()) if "Standard" not in m]

    # Panel 1: Overall Quality (Macro-F1)
    ax1 = axes[0, 0]
    x = np.arange(len(d_names))
    width = 0.12
    for i, m_name in enumerate(m_names):
        vals = [np.mean(results[d][m_name]["macro_f1"]) for d in d_names]
        c = "#9400d3" if "poinc" in m_name else None
        ax1.bar(x + (i - len(m_names) / 2) * width, vals, width=width, label=m_name, color=c)
    ax1.set_title("Overall Cluster Quality (Macro-F1) Across Domains", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.split("(")[0].strip() for d in d_names], rotation=10)
    ax1.set_ylabel("Macro-F1 Score")
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", ncol=2)

    # Panel 2: Latency Speedup vs CuBLAS Lloyd
    ax2 = axes[0, 1]
    for i, m_name in enumerate(m_names):
        vals = [
            np.mean(results[d]["K-Means++ + CuBLAS"]["fit_ms"]) / max(1e-3, np.mean(results[d][m_name]["fit_ms"]))
            for d in d_names
        ]
        ax2.bar(x + (i - len(m_names) / 2) * width, vals, width=width, label=m_name)
    ax2.axhline(1.0, color="red", linestyle="--", label="CuBLAS Lloyd (1.0x)")
    ax2.set_title("Relative Acceleration vs GPU CuBLAS Lloyd", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([d.split("(")[0].strip() for d in d_names], rotation=10)
    ax2.set_ylabel("Speedup Multiplier (x)")
    ax2.set_yscale("log")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", ncol=2)

    # Panel 3: Rare Population Recall
    ax3 = axes[1, 0]
    for i, m_name in enumerate(m_names):
        vals = [np.mean(results[d][m_name]["rare_rec"]) * 100.0 for d in d_names]
        c = "#9400d3" if "poinc" in m_name else None
        ax3.bar(x + (i - len(m_names) / 2) * width, vals, width=width, label=m_name, color=c)
    ax3.set_title("Rare Population Sensitivity (<1.5% Clusters)", fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([d.split("(")[0].strip() for d in d_names], rotation=10)
    ax3.set_ylabel("Rare Population Recall [%]")
    ax3.set_ylim(-2, 105)
    ax3.grid(True, axis="y")

    # Panel 4: Hyperbolic Poincaré Projection
    ax4 = axes[1, 1]
    if "tree" in stored_projections:
        X_p, y_p = stored_projections["tree"]
        U, S, V = torch.pca_lowrank(X_p, q=2)
        pts_2d = (X_p @ V[:, :2]).cpu().numpy()
        norm = np.linalg.norm(pts_2d, axis=1, keepdims=True)
        pts_disk = (pts_2d / (norm + 1e-4)) * np.tanh(norm / 3.0)
        theta = np.linspace(0, 2 * np.pi, 200)
        ax4.plot(np.cos(theta), np.sin(theta), color="#444444", linestyle="--", linewidth=1.5)
        ax4.scatter(pts_disk[:, 0], pts_disk[:, 1], c=y_p, cmap="turbo", s=8, alpha=0.7, rasterized=True)
        ax4.set_title("C. elegans Conformal Poincaré Disk Projection", fontweight="bold")
        ax4.set_xlim(-1.1, 1.1)
        ax4.set_ylim(-1.1, 1.1)
        ax4.axis("off")

    plt.tight_layout()
    out_path = IMG_DIR / "live_fig_under1gb_suite.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[Done] Figure saved to {out_path}")


def main():
    p = argparse.ArgumentParser(description="Multi-Domain Under-1GB Clustering Suite")
    p.add_argument("--datasets", nargs="+", choices=["cytof", "celegans", "xenium", "cifar100"], default=["cytof", "celegans", "xenium", "cifar100"])
    p.add_argument("--data-dir", type=str, default="./data_cache")
    p.add_argument("--sub-n", type=int, default=16384)
    p.add_argument("--skip-cpu", action="store_true", help="Skip slow Scikit-learn CPU run")
    p.add_argument("--plot", action="store_true", help="Save 4-panel publication visualization")
    add_seed_args(p, default_seed=42, default_num_seeds=3)
    args = p.parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()