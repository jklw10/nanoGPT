from __future__ import annotations
import argparse
from pathlib import Path
import time
import urllib.request
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from triton_clusters import (
    kmeans_v11,
    kmeans_polish,
    kvars_fit,
    kvars_polish,
    kvars_reproject_step,
    kfinder_v11,
    kfinder_polish,
    kfinder_reproject_step,
)
from cluster_baselines import (
    adjusted_rand_index,
    normalized_mutual_info,
    kmeans_pp_init,
    run_lloyd_cublas,
    run_xmeans_bic,
    run_gmeans,
)

DATASETS = {
    "pancreas": {
        "urls": [
            # Direct Figshare CDN endpoint (bypasses WAF challenge)
            "https://ndownloader.figshare.com/files/24539828",
            # Official Zenodo Mirror
            "https://zenodo.org/records/18336458/files/human_pancreas_norm_complexBatch.h5ad?download=1",
        ],
        "filename": "human_pancreas_norm_complexBatch.h5ad",
        "label_key": "celltype",
        "batch_key": "tech",
    },
    "immune": {
        "urls": [
            # Direct Hugging Face LFS mirror (1.92 GB, bypasses Figshare WAF)
            "https://huggingface.co/ctcatlas/BioMod/resolve/main/data/downstream/final_data/Immune_ALL_human.h5ad",
            "https://ndownloader.figshare.com/files/25717328",
        ],
        "filename": "Immune_ALL_human.h5ad",
        "label_key": "final_annotation",
        "batch_key": "batch",
    },
}

# =====================================================================
# Evaluation Metrics (ARI, NMI, Hungarian Macro-F1 & Rare-Class Recall)
# =====================================================================

def hungarian_f1_and_rare_recall(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """
    Optimal 1-to-1 Hungarian matching from predicted clusters to ground-truth cell types.
    Noise labels (y_pred < 0, e.g. from HDBSCAN) count as false negatives for recall/F1.
    """
    k_true = int(y_true.max()) + 1
    valid = y_pred >= 0
    if not valid.any():
        return 0.0, 0.0

    yp_valid = y_pred[valid]
    yt_valid = y_true[valid]
    uniq_p, yp_remap = np.unique(yp_valid, return_inverse=True)
    k_pred = len(uniq_p)

    cont = np.zeros((k_pred, k_true), dtype=np.int64)
    np.add.at(cont, (yp_remap, yt_valid), 1)
    row_ind, col_ind = linear_sum_assignment(-cont)

    true_counts = np.bincount(y_true, minlength=k_true)
    pred_counts = np.bincount(yp_remap, minlength=k_pred)

    f1s = np.zeros(k_true, dtype=np.float64)
    recalls = np.zeros(k_true, dtype=np.float64)
    for r, c in zip(row_ind, col_ind):
        tp = float(cont[r, c])
        fn = float(true_counts[c] - tp)
        fp = float(pred_counts[r] - tp)
        rec = tp / max(1.0, tp + fn)
        prec = tp / max(1.0, tp + fp)
        recalls[c] = rec
        f1s[c] = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    n_rare = max(1, k_true // 4)
    rare_ids = np.argsort(true_counts)[:n_rare]
    return float(f1s.mean()), float(recalls[rare_ids].mean())


def score_clustering(
    y_true_t: torch.Tensor,
    y_true_np: np.ndarray,
    y_pred: torch.Tensor | np.ndarray,
) -> dict[str, float]:
    if isinstance(y_pred, np.ndarray):
        yp_np = y_pred.astype(np.int64)
        # Map noise (-1) to unique singleton/extra bucket for ARI/NMI or single bucket
        yp_t = torch.tensor(np.where(yp_np < 0, yp_np.max() + 1 if yp_np.max() >= 0 else 0, yp_np),
                            device=y_true_t.device, dtype=torch.int64)
    else:
        yp_t = y_pred.to(torch.int64)
        yp_np = yp_t.detach().cpu().numpy()

    k_found = int(len(np.unique(yp_np[yp_np >= 0])))
    ari = float(adjusted_rand_index(y_true_t, yp_t))
    nmi = float(normalized_mutual_info(y_true_t, yp_t))
    macro_f1, rare_rec = hungarian_f1_and_rare_recall(y_true_np, yp_np)
    return {
        "k_found": k_found,
        "ari": ari,
        "nmi": nmi,
        "macro_f1": macro_f1,
        "rare_rec": rare_rec,
    }


# =====================================================================
# Data Download & Single-Cell Preprocessing
# =====================================================================


def is_valid_h5(path: Path) -> bool:
    """Verify file exists, is reasonably sized, and begins with HDF5 magic bytes."""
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
    if is_valid_h5(dst):
        return

    # Delete broken / partial file if it exists
    if dst.exists():
        dst.unlink()

    tmp = dst.with_suffix(".tmp")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
    }
    last_err = None

    for url in urls:
        print(f"Downloading {dst.name} from {url} ...")
        if tmp.exists():
            tmp.unlink()

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                chunk_sz = 1024 * 1024  # 1 MB

                with open(tmp, "wb") as f:
                    while True:
                        buf = resp.read(chunk_sz)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total > 0:
                            pct = 100.0 * done / total
                            print(
                                f"\r    Downloading: {pct:5.1f}% ({done / 1e6:,.1f} / {total / 1e6:,.1f} MB)",
                                end="",
                                flush=True,
                            )
                        else:
                            print(f"\r    Downloading: {done / 1e6:,.1f} MB", end="", flush=True)

            print()

            # Verify that the downloaded file is actually a valid HDF5 file
            if not is_valid_h5(tmp):
                with open(tmp, "r", errors="ignore") as f:
                    snippet = f.read(200).replace("\n", " ")
                raise RuntimeError(f"Server returned non-HDF5 payload (e.g. HTML challenge): '{snippet[:120]}...'")

            tmp.replace(dst)
            print(f"    Saved successfully to {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
            return

        except Exception as e:
            last_err = e
            if tmp.exists():
                tmp.unlink()
            print(f"\n    [!] Mirror failed ({e}), trying next mirror...")

    raise RuntimeError(f"All mirrors failed for {dst}: {last_err}")

def load_real_sc_dataset(
    dataset_name: str,
    data_dir: Path,
    h5ad_path: str | None,
    label_key: str | None,
    batch_key: str | None,
    pca_dim: int,
    n_hvg: int,
    use_existing_pca: bool,
):
    try:
        import scanpy as sc
    except ImportError as e:
        raise ImportError(
            "This benchmark requires scanpy + anndata. Install with:\n"
            "  pip install scanpy anndata leidenalg python-igraph scikit-learn scipy"
        ) from e

    if h5ad_path is not None:
        fpath = Path(h5ad_path)
        lbl_col = label_key or "celltype"
        bch_col = batch_key or "batch"
    else:
        spec = DATASETS[dataset_name]
        fpath = data_dir / spec["filename"]
        _download_with_progress(spec["urls"], fpath)
        lbl_col = label_key or spec["label_key"]
        bch_col = batch_key or spec["batch_key"]

    print(f"Loading {fpath} ...")
    adata = sc.read_h5ad(fpath)

    if lbl_col not in adata.obs.columns:
        raise KeyError(f"Label column '{lbl_col}' not in adata.obs: {list(adata.obs.columns)}")

    # Drop unlabeled / NaN cells if present
    valid_mask = adata.obs[lbl_col].notna() & (adata.obs[lbl_col].astype(str) != "nan")
    if not bool(valid_mask.all()):
        adata = adata[valid_mask].copy()

    labels_str = adata.obs[lbl_col].astype(str).to_numpy()
    uniq_labels, y_true = np.unique(labels_str, return_inverse=True)

    if bch_col in adata.obs.columns:
        batches_str = adata.obs[bch_col].astype(str).to_numpy()
        uniq_batches, batch_ids = np.unique(batches_str, return_inverse=True)
    else:
        uniq_batches = np.array(["batch0"])
        batch_ids = np.zeros(adata.n_obs, dtype=np.int64)

    if use_existing_pca and "X_pca" in adata.obsm and adata.obsm["X_pca"].shape[1] >= pca_dim:
        X_pca = np.asarray(adata.obsm["X_pca"][:, :pca_dim], dtype=np.float32)
        adata_pca = adata.copy()
        adata_pca.obsm["X_pca"] = X_pca
    else:
        work = adata.copy()
        # Normalize if raw integer-like counts appear in .X
        x_sample = work.X[:min(500, work.n_obs)]
        x_max = float(x_sample.max()) if hasattr(x_sample, "max") else float(np.max(x_sample))
        if x_max > 50.0:
            sc.pp.normalize_total(work, target_sum=1e4)
            sc.pp.log1p(work)

        try:
            sc.pp.highly_variable_genes(work, n_top_genes=min(n_hvg, work.n_vars), flavor="seurat")
            work = work[:, work.var["highly_variable"]].copy()
        except Exception:
            # Variance fallback if .X already z-scored/non-standard
            X_dense = work.X.toarray() if hasattr(work.X, "toarray") else np.asarray(work.X)
            top_idx = np.argsort(np.var(X_dense, axis=0))[-min(n_hvg, work.n_vars):]
            work = work[:, top_idx].copy()

        sc.pp.scale(work, max_value=10.0)
        sc.tl.pca(work, n_comps=pca_dim, svd_solver="arpack")
        X_pca = np.asarray(work.obsm["X_pca"], dtype=np.float32)
        adata_pca = work

    counts = np.bincount(y_true)
    print(
        f"Dataset ready: N={X_pca.shape[0]:,} cells | D={X_pca.shape[1]} PCs | "
        f"K*={len(uniq_labels)} cell types | Batches={len(uniq_batches)}\n"
        f"  Class size range: min={counts.min()} ({uniq_labels[counts.argmin()]}), "
        f"median={int(np.median(counts))}, max={counts.max()} ({uniq_labels[counts.argmax()]}) "
        f"[Imbalance {counts.max() / max(1, counts.min()):.1f}x]"
    )
    return X_pca, y_true, uniq_labels, batch_ids, uniq_batches, adata_pca


# =====================================================================
# Scanpy / Sklearn Slow Gold-Standard Runners
# =====================================================================

def _run_leiden(adata_pca, res: float):
    import scanpy as sc
    try:
        sc.tl.leiden(adata_pca, resolution=res, flavor="igraph", n_iterations=2, directed=False, key_added="leiden_tmp")
    except TypeError:
        sc.tl.leiden(adata_pca, resolution=res, key_added="leiden_tmp")
    return adata_pca.obs["leiden_tmp"].astype(int).to_numpy()


def run_benchmark(args):
    import scanpy as sc
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.mixture import GaussianMixture

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for Triton clustering benchmarks"
    torch.set_float32_matmul_precision("high")

    X_pca, y_true_np, label_names, batch_ids, batch_names, adata_pca = load_real_sc_dataset(
        dataset_name=args.dataset,
        data_dir=Path(args.data_dir),
        h5ad_path=args.h5ad,
        label_key=args.label_key,
        batch_key=args.batch_key,
        pca_dim=args.pca_dim,
        n_hvg=args.n_hvg,
        use_existing_pca=args.use_existing_pca,
    )

    N, D = X_pca.shape
    K_star = len(label_names)
    sub_n = min(N, args.sub_n)
    seed = args.seed

    X_gpu = torch.tensor(X_pca, device=device, dtype=torch.float32).contiguous()
    y_true_t = torch.tensor(y_true_np, device=device, dtype=torch.int64)

    # Warmup Triton CUDA graphs / kernels before timing
    dum = torch.randn(sub_n, D, device=device, dtype=torch.float32)
    C_d, _, _ = kmeans_v11(dum, k=K_star, sub_n=sub_n, spherical=False, use_graph=True, seed=seed)
    kmeans_polish(dum, C_d, steps=5, sub_n=sub_n, spherical=False, use_graph=True, seed=seed)
    C_ds, _, _ = kmeans_v11(dum, k=K_star, sub_n=sub_n, spherical=True, use_graph=True, seed=seed)
    kmeans_polish(dum, C_ds, steps=5, sub_n=sub_n, spherical=True, use_graph=True, seed=seed)
    kfinder_v11(dum, k_max=max(K_star * 2, 48), sub_n=sub_n, seed=seed)
    M_d, V_d, w_d, _, _ = kvars_fit(dum, k_init=max(K_star * 2, 32), sub_n=min(N, 24576), seed=seed)
    kvars_polish(dum, M_d, V_d, w_d, steps=5, sub_n=min(N, 24576))
    run_lloyd_cublas(dum, K_star, iters=1)
    kmeans_pp_init(dum, K_star, seed=seed)
    torch.cuda.synchronize()

    results = []

    def _record(name: str, kind: str, fit_ms: float, y_pred):
        m = score_clustering(y_true_t, y_true_np, y_pred)
        results.append((name, kind, fit_ms, m))

    # -----------------------------------------------------------------
    # 1. Fast GPU Triton Methods
    # -----------------------------------------------------------------
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    C_km, y_km, _ = kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, spherical=False, use_graph=True, seed=seed)
    torch.cuda.synchronize()
    _record("kmeans_v11 (Graph, unpolished)", "GPU-Fast", (time.perf_counter() - t0) * 1000.0, y_km)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    C_km2, _, _ = kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, spherical=False, use_graph=True, seed=seed, return_assign=False)
    _, y_kmp = kmeans_polish(X_gpu, C_km2, steps=5, sub_n=sub_n, spherical=False, use_graph=True, seed=seed)
    torch.cuda.synchronize()
    _record("kmeans_v11 + polish(5)", "GPU-Fast", (time.perf_counter() - t0) * 1000.0, y_kmp)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    C_kms, _, _ = kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, spherical=True, use_graph=True, seed=seed, return_assign=False)
    _, y_kmsp = kmeans_polish(X_gpu, C_kms, steps=5, sub_n=sub_n, spherical=True, use_graph=True, seed=seed)
    torch.cuda.synchronize()
    _record("kmeans_v11 (sph=True) + polish(5)", "GPU-Fast", (time.perf_counter() - t0) * 1000.0, y_kmsp)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    Ckf, _, y_kf, _ = kfinder_v11(X_gpu, k_max=max(K_star * 3, 64), sub_n=sub_n, spherical=False, robust_cap_q=0.95, seed=seed)
    _, y_kfp = kfinder_polish(X_gpu, Ckf, steps=5, sub_n=sub_n, spherical=False, robust_cap_q=0.95, seed=seed)
    torch.cuda.synchronize()
    _record("kfinder_v11 (AutoK) + polish(5)", "GPU-Auto", (time.perf_counter() - t0) * 1000.0, y_kfp)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    Ckfs, _, _, _ = kfinder_v11(X_gpu, k_max=max(K_star * 3, 64), sub_n=sub_n, spherical=True, seed=seed)
    _, y_kfsp = kfinder_polish(X_gpu, Ckfs, steps=5, sub_n=sub_n, spherical=True, seed=seed)
    torch.cuda.synchronize()
    _record("kfinder_v11 (AutoK, sph=True)+pol", "GPU-Auto", (time.perf_counter() - t0) * 1000.0, y_kfsp)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    M_kv, V_kv, w_kv, _, _ = kvars_fit(X_gpu, k_init=max(K_star * 2, 32), auto_merge=True, sub_n=min(N, 24576), seed=seed)
    _, _, _, y_kvp = kvars_polish(X_gpu, M_kv, V_kv, w_kv, steps=5, sub_n=min(N, 24576), seed=seed)
    torch.cuda.synchronize()
    _record("kvars_fit (AutoK) + polish(5)", "GPU-Auto", (time.perf_counter() - t0) * 1000.0, y_kvp)

    # -----------------------------------------------------------------
    # 2. Standard GPU K-Means++ / Auto-K Baselines
    # -----------------------------------------------------------------
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    C_pp = run_lloyd_cublas(X_gpu, K_star, iters=20, init_C=kmeans_pp_init(X_gpu, K_star, seed=seed))
    dist_pp = torch.cdist(X_gpu, C_pp)
    y_pp = dist_pp.argmin(dim=1)
    torch.cuda.synchronize()
    _record("K-Means++ + CuBLAS Lloyd (20 it)", "GPU-Base", (time.perf_counter() - t0) * 1000.0, y_pp)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, _, y_xm = run_xmeans_bic(X_gpu, k_max=max(K_star * 3, 64), sub_n=sub_n, seed=seed)
    torch.cuda.synchronize()
    _record("X-Means (BIC)", "GPU-Base", (time.perf_counter() - t0) * 1000.0, y_xm)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, _, y_gm = run_gmeans(X_gpu, k_max=max(K_star * 3, 64), sub_n=sub_n, seed=seed)
    torch.cuda.synchronize()
    _record("G-Means (Anderson-Darling)", "GPU-Base", (time.perf_counter() - t0) * 1000.0, y_gm)

    # -----------------------------------------------------------------
    # 3. Slow Industry Gold Standards (Scanpy Leiden, Full GMM, Ward, HDBSCAN)
    # -----------------------------------------------------------------
    # 3a. Scanpy kNN Graph + Leiden
    if not args.skip_scanpy:
        try:
            import scipy.sparse as sp

            # Monkey-patch getnnz onto SciPy sparse arrays so scanpy/pynndescent doesn't crash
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

            t0 = time.perf_counter()
            sc.pp.neighbors(adata_pca, use_rep="X_pca", n_neighbors=15, metric="cosine")

            # Convert obsp matrices to csr_matrix for igraph / leidenalg C-extensions
            for k in ("connectivities", "distances"):
                if k in adata_pca.obsp and not isinstance(adata_pca.obsp[k], sp.csr_matrix):
                    adata_pca.obsp[k] = sp.csr_matrix(adata_pca.obsp[k])

            knn_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            y_leid_05 = _run_leiden(adata_pca, 0.5)
            leid_05_ms = (time.perf_counter() - t1) * 1000.0
            _record("Scanpy Cosine-kNN + Leiden(0.5)", "Slow-Std", knn_ms + leid_05_ms, y_leid_05)

            # Typical bioinformatician resolution sweep to tune K / clusters
            t_sw0 = time.perf_counter()
            best_ari, best_y = -1.0, y_leid_05
            for res in [0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]:
                y_cand = _run_leiden(adata_pca, res)
                sc_ari = score_clustering(y_true_t, y_true_np, y_cand)["ari"]
                if sc_ari > best_ari:
                    best_ari, best_y = sc_ari, y_cand
            sweep_ms = (time.perf_counter() - t_sw0) * 1000.0
            _record("Scanpy Leiden Sweep (oracle best)", "Slow-Std", knn_ms + sweep_ms, best_y)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[Warn] Skipping Scanpy Leiden ({e})")

    # 3b. CPU Full-Covariance GMM (captures full rotated gene-gene covariances)
    if not args.skip_full_gmm:
        try:
            t0 = time.perf_counter()
            # Cast to float64 and increase reg_covar from default 1e-6 to 1e-3
            # to guarantee positive-definite Cholesky decomposition in 64-D space
            gmm = GaussianMixture(
                n_components=K_star,
                covariance_type="full",
                reg_covar=1e-3,
                max_iter=100,
                random_state=seed,
            )
            y_gmm_full = gmm.fit_predict(X_pca.astype(np.float64))
            _record("CPU Full-Cov GMM (K=K*)", "Slow-Std", (time.perf_counter() - t0) * 1000.0, y_gmm_full)
        except Exception as e:
            print(f"[Warn] Skipping CPU Full-Cov GMM due to numerical instability: {e}")

    # 3c. CPU Ward Hierarchical Clustering
    if not args.skip_ward and N <= 40000:
        t0 = time.perf_counter()
        y_ward = AgglomerativeClustering(n_clusters=K_star, linkage="ward").fit_predict(X_pca)
        _record("CPU Ward Hierarchical (K=K*)", "Slow-Std", (time.perf_counter() - t0) * 1000.0, y_ward)

    # 3d. CPU HDBSCAN (density-based Auto-K)
    try:
        from sklearn.cluster import HDBSCAN
        t0 = time.perf_counter()
        y_hdb = HDBSCAN(min_cluster_size=30, min_samples=10, n_jobs=-1).fit_predict(X_pca)
        _record("CPU HDBSCAN (AutoK, all cores)", "Slow-Std", (time.perf_counter() - t0) * 1000.0, y_hdb)
    except Exception:
        pass

    # -----------------------------------------------------------------
    # Print Main Truth-Table Results
    # -----------------------------------------------------------------
    w = 114
    print("\n" + "=" * w)
    print(f" REAL GENETICS TRUTH-TABLE BENCHMARK: {args.dataset.upper()} (N={N:,} | D={D} | K*={K_star})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | sub_n={sub_n:,}")
    print("=" * w)
    print(f"{'Method':<36} | {'Type':<8} | {'Fit ms':>10} | {'K_f':>4} | {'ARI':>7} | {'NMI':>7} | {'MacroF1':>7} | {'RareRec':>7}")
    print("-" * w)
    for name, kind, ms, m in results:
        print(
            f"{name:<36} | {kind:<8} | {ms:>10.1f} | {m['k_found']:>4d} | "
            f"{m['ari']:>7.4f} | {m['nmi']:>7.4f} | {m['macro_f1']:>7.4f} | {m['rare_rec']:>7.4f}"
        )

    # -----------------------------------------------------------------
    # 4. Cross-Batch / New-Technology Drift Reprojection (if >= 2 batches)
    # -----------------------------------------------------------------
    if len(batch_names) >= 2:
        order_b = np.argsort(np.bincount(batch_ids))[::-1]
        n_ref_b = max(1, (len(batch_names) * 2) // 3)
        ref_batches = set(order_b[:n_ref_b].tolist())
        is_ref = np.isin(batch_ids, list(ref_batches))
        is_qry = ~is_ref

        if is_ref.sum() >= 500 and is_qry.sum() >= 500:
            X_ref = X_gpu[is_ref]
            X_qry = X_gpu[is_qry]
            y_ref_np, y_qry_np = y_true_np[is_ref], y_true_np[is_qry]
            y_ref_t, y_qry_t = y_true_t[is_ref], y_true_t[is_qry]

            # Fit K-Finder and K-Vars on reference technologies
            Ckf_ref, _, ykf_ref, _ = kfinder_v11(X_ref, k_max=max(K_star * 3, 64), sub_n=min(X_ref.shape[0], sub_n), seed=seed)
            Ckf_ref, ykf_ref = kfinder_polish(X_ref, Ckf_ref, steps=5, sub_n=min(X_ref.shape[0], sub_n), seed=seed)

            Mkv_ref, Vkv_ref, wkv_ref, ykv_ref, _ = kvars_fit(X_ref, k_init=max(K_star * 2, 32), sub_n=min(X_ref.shape[0], 24576), seed=seed)

            # Frozen transfer on unseen batches vs Warm Reprojection
            y_kf_frozen = torch.cdist(X_qry, Ckf_ref).argmin(dim=1)
            t0 = time.perf_counter()
            Ckf_rep, _, y_kf_rep, _ = kfinder_reproject_step(X_qry, Ckf_ref, k_max=max(K_star * 3, 64), sub_n=min(X_qry.shape[0], sub_n), seed=seed)
            torch.cuda.synchronize()
            kf_rep_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            _, _, _, y_kv_rep, _ = kvars_reproject_step(X_qry, Mkv_ref, Vkv_ref, wkv_ref, em_iters=4, sub_n=min(X_qry.shape[0], 24576), seed=seed)
            torch.cuda.synchronize()
            kv_rep_ms = (time.perf_counter() - t0) * 1000.0

            print("\n" + "=" * w)
            print(f" CROSS-BATCH DRIFT TEST: Fit on {n_ref_b} ref batches ({is_ref.sum():,} cells) -> Unseen {len(batch_names) - n_ref_b} batches ({is_qry.sum():,} cells)")
            print("=" * w)
            print(f"{'Method':<36} | {'Split':<8} | {'Fit ms':>10} | {'K_f':>4} | {'ARI':>7} | {'NMI':>7} | {'MacroF1':>7} | {'RareRec':>7}")
            print("-" * w)
            for label, sp, ms, yt_t, yt_np, yp in [
                ("kfinder_v11 (Ref Fit)",       "Ref",   0.0,       y_ref_t, y_ref_np, ykf_ref),
                ("  -> Frozen on Held-out",     "Query", 0.0,       y_qry_t, y_qry_np, y_kf_frozen),
                ("  -> kfinder_reproject_step", "Query", kf_rep_ms, y_qry_t, y_qry_np, y_kf_rep),
                ("kvars_fit (Ref Fit)",         "Ref",   0.0,       y_ref_t, y_ref_np, ykv_ref),
                ("  -> kvars_reproject_step",   "Query", kv_rep_ms, y_qry_t, y_qry_np, y_kv_rep),
            ]:
                m = score_clustering(yt_t, yt_np, yp)
                print(
                    f"{label:<36} | {sp:<8} | {ms:>10.1f} | {m['k_found']:>4d} | "
                    f"{m['ari']:>7.4f} | {m['nmi']:>7.4f} | {m['macro_f1']:>7.4f} | {m['rare_rec']:>7.4f}"
                )


def main():
    p = argparse.ArgumentParser(description="Real Single-Cell Genetics Truth-Table Benchmark")
    p.add_argument("--dataset", choices=["pancreas", "immune"], default="pancreas")
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--h5ad", type=str, default=None, help="Optional custom .h5ad path")
    p.add_argument("--label-key", type=str, default=None, help="Ground-truth column in adata.obs")
    p.add_argument("--batch-key", type=str, default=None, help="Batch column in adata.obs")
    p.add_argument("--pca-dim", type=int, default=64)
    p.add_argument("--n-hvg", type=int, default=2000)
    p.add_argument("--sub-n", type=int, default=16384)
    p.add_argument("--use-existing-pca", action="store_true")
    p.add_argument("--skip-full-gmm", action="store_true")
    p.add_argument("--skip-ward", action="store_true")
    p.add_argument("--skip-scanpy", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()