from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import time
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F

from models.non_ml.triton_kmeans import run_engine_v11_triton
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

DATASETS = {
    "pancreas": {
        "urls": [
            "https://ndownloader.figshare.com/files/24539828",
            "https://zenodo.org/records/18336458/files/human_pancreas_norm_complexBatch.h5ad?download=1",
        ],
        "filename": "human_pancreas_norm_complexBatch.h5ad",
        "label_key": "celltype",
        "batch_key": "tech",
    },
    "immune": {
        "urls": [
            "https://huggingface.co/ctcatlas/BioMod/resolve/main/data/downstream/final_data/Immune_ALL_human.h5ad",
            "https://ndownloader.figshare.com/files/25717328",
        ],
        "filename": "Immune_ALL_human.h5ad",
        "label_key": "final_annotation",
        "batch_key": "batch",
    },
}


# =====================================================================
# Data Download & Single-Cell Preprocessing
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
    if is_valid_h5(dst):
        return
    if dst.exists():
        dst.unlink()

    tmp = dst.with_suffix(".tmp")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36",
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
                with open(tmp, "wb") as f:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total > 0:
                            print(f"\r    Downloading: {100.0 * done / total:5.1f}% ({done / 1e6:,.1f} / {total / 1e6:,.1f} MB)", end="", flush=True)
                        else:
                            print(f"\r    Downloading: {done / 1e6:,.1f} MB", end="", flush=True)
            print()
            if not is_valid_h5(tmp):
                with open(tmp, "r", errors="ignore") as f:
                    snippet = f.read(200).replace("\n", " ")
                raise RuntimeError(f"Non-HDF5 payload: '{snippet[:120]}...'")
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
    import scanpy as sc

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
        x_sample = work.X[:min(500, work.n_obs)]
        x_max = float(x_sample.max()) if hasattr(x_sample, "max") else float(np.max(x_sample))
        if x_max > 50.0:
            sc.pp.normalize_total(work, target_sum=1e4)
            sc.pp.log1p(work)
        try:
            sc.pp.highly_variable_genes(work, n_top_genes=min(n_hvg, work.n_vars), flavor="seurat")
            work = work[:, work.var["highly_variable"]].copy()
        except Exception:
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


def _run_leiden(adata_pca, res: float):
    import scanpy as sc
    try:
        sc.tl.leiden(adata_pca, resolution=res, flavor="igraph", n_iterations=2, directed=False, key_added="leiden_tmp")
    except TypeError:
        sc.tl.leiden(adata_pca, resolution=res, key_added="leiden_tmp")
    return adata_pca.obs["leiden_tmp"].astype(int).to_numpy()
def _warmup_all(sub_n: int, D: int, K_star: int, k_max: int, n_kv: int, seed: int, device: torch.device):
    dum = torch.randn(sub_n, D, device=device, dtype=torch.float32)
    for m in ["euclidean", "spherical", "poincare"]:
        Cd, _, inf = kmeans_v11(dum, k=K_star, sub_n=sub_n, metric=m, use_graph=True)
        kmeans_polish(dum, Cd, steps=5, sub_n=sub_n, metric=m, ball_scale=inf.get("ball_scale"), use_graph=True)
        for pm in ("deterministic", "tangent_noise"):
            Ckf, _, inf_kf = kfinder_v11(dum, k_max=k_max, sub_n=sub_n, metric=m, probe_mode=pm)
            kfinder_polish(dum, Ckf, steps=5, sub_n=sub_n, metric=m, ball_scale=inf_kf.get("ball_scale"))
            kfinder_reproject_step(dum, Ckf, k_max=k_max, sub_n=sub_n, metric=m, ball_scale=inf_kf.get("ball_scale"), probe_mode=pm)

    dum_kv = dum if n_kv == sub_n else torch.randn(n_kv, D, device=device, dtype=torch.float32)
    Md, Vd, wd, _, inf_kv = kvars_fit(dum_kv, k_init=max(K_star * 2, 32), sub_n=n_kv)
    kvars_polish(dum_kv, Md, Vd, wd, steps=5, sub_n=n_kv, rank1=inf_kv.get("rank1"))
    kvars_reproject_step(dum_kv, Md, Vd, wd, em_iters=4, sub_n=n_kv, rank1_prev=inf_kv.get("rank1"))

    run_lloyd_cublas(dum, K_star, iters=1)
    kmeans_pp_init(dum, K_star, seed=seed)
    torch.cuda.synchronize()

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
    sub_n_kv = min(N, 24576)
    k_max = max(K_star * 3, 64)
    seeds = resolve_seeds(args)
    err_mode = args.err
    multi = len(seeds) > 1

    X_gpu = torch.tensor(X_pca, device=device, dtype=torch.float32).contiguous()
    y_true_t = torch.tensor(y_true_np, device=device, dtype=torch.int64)

    _warmup_all(sub_n, D, K_star, k_max, sub_n_kv, seeds[0], device)

    # -----------------------------------------------------------------
    # 1. GPU Methods (evaluated across all seeds)
    # -----------------------------------------------------------------
    gpu_specs = [
        ("kmeans_v11 (Graph, unpolished)",      "GPU-Fast", lambda s: kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, metric="euclidean", use_graph=True)[1]),
        ("kmeans_v11 (Graph, poincare)",        "GPU-Fast", lambda s: kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, metric="poincare", use_graph=True)[1]),
        ("kmeans_v11 + polish(5)",              "GPU-Fast", lambda s: kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, metric="euclidean", polish_steps=5, use_graph=True)[1]),
        ("kmeans_v11 (poincare) + pol(5)",      "GPU-Fast", lambda s: kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, metric="poincare", polish_steps=5, use_graph=True)[1]),
        ("kmeans_v11 (sph=True) + pol(5)",      "GPU-Fast", lambda s: kmeans_v11(X_gpu, k=K_star, sub_n=sub_n, metric="spherical", polish_steps=5, use_graph=True)[1]),
        ("kfinder_v11 (det, euc) + pol(5)",     "GPU-Auto", lambda s: kfinder_v11(X_gpu, k_max=k_max, sub_n=sub_n, metric="euclidean", polish_steps=5, robust_cap_q=0.95, probe_mode="deterministic")[1]),
        ("kfinder_v11 (rng, euc) + pol(5)",     "GPU-Auto", lambda s: kfinder_v11(X_gpu, k_max=k_max, sub_n=sub_n, metric="euclidean", polish_steps=5, robust_cap_q=0.95, probe_mode="tangent_noise")[1]),
        ("kfinder_v11 (det, poinc) + pol(5)",   "GPU-Auto", lambda s: kfinder_v11(X_gpu, k_max=k_max, sub_n=sub_n, metric="poincare", polish_steps=5, robust_cap_q=0.95, probe_mode="deterministic")[1]),
        ("kfinder_v11 (rng, poinc) + pol(5)",   "GPU-Auto", lambda s: kfinder_v11(X_gpu, k_max=k_max, sub_n=sub_n, metric="poincare", polish_steps=5, robust_cap_q=0.95, probe_mode="tangent_noise")[1]),
        ("kfinder_v11 (det, sph) + pol(5)",     "GPU-Auto", lambda s: kfinder_v11(X_gpu, k_max=k_max, sub_n=sub_n, metric="spherical", polish_steps=5, probe_mode="deterministic")[1]),
        ("kfinder_v11 (rng, sph) + pol(5)",     "GPU-Auto", lambda s: kfinder_v11(X_gpu, k_max=k_max, sub_n=sub_n, metric="spherical", polish_steps=5, probe_mode="tangent_noise")[1]),
        ("kvars_fit (AutoK) + polish(5)",       "GPU-Auto", lambda s: (lambda M, V, w, _y, inf: kvars_polish(X_gpu, M, V, w, steps=5, sub_n=sub_n_kv, rank1=inf.get("rank1"))[3])(*kvars_fit(X_gpu, k_init=max(K_star * 2, 32), auto_merge=True, sub_n=sub_n_kv))),
        ("K-Means++ + CuBLAS Lloyd (20it)",     "GPU-Base", lambda s: torch.cdist(X_gpu, run_lloyd_cublas(X_gpu, K_star, iters=20, init_C=kmeans_pp_init(X_gpu, K_star, seed=s))).argmin(dim=1)),
        ("X-Means (BIC)",                       "GPU-Base", lambda s: run_xmeans_bic(X_gpu, k_max=k_max, sub_n=sub_n, seed=s)[2]),
        ("G-Means (Anderson-Darling)",          "GPU-Base", lambda s: run_gmeans(X_gpu, k_max=k_max, sub_n=sub_n, seed=s)[2]),
    ]

    stats: dict[str, dict[str, list[float]]] = {name: defaultdict(list) for name, _, _ in gpu_specs}
    preds_by_method: dict[str, list[torch.Tensor | np.ndarray]] = defaultdict(list)
    meta_kind = {name: kind for name, kind, _ in gpu_specs}
    ordered_names = [name for name, _, _ in gpu_specs]

    for s in seeds:
        for name, _, fn in gpu_specs:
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
                preds_by_method[name].append(y_pred)

    # -----------------------------------------------------------------
    # 2. Slow CPU Industry Standards (run once on seeds[0] unless --repeat-slow)
    # -----------------------------------------------------------------
    slow_seeds = seeds if args.repeat_slow else [seeds[0]]

    def _rec_slow(name: str, ms: float, y_pred):
        if name not in stats:
            ordered_names.append(name)
            meta_kind[name] = "Slow-Std"
            stats[name] = defaultdict(list)
        m = score_clustering(y_true_t, y_true_np, y_pred)
        stats[name]["fit_ms"].append(ms)
        stats[name]["k_found"].append(float(m["k_found"]))
        stats[name]["ari"].append(m["ari"])
        stats[name]["nmi"].append(m["nmi"])
        stats[name]["macro_f1"].append(m["macro_f1"])
        stats[name]["rare_rec"].append(m["rare_rec"])
        if multi:
            preds_by_method[name].append(y_pred)

    if not args.skip_scanpy:
        try:
            import scipy.sparse as sp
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
            for k in ("connectivities", "distances"):
                if k in adata_pca.obsp and not isinstance(adata_pca.obsp[k], sp.csr_matrix):
                    adata_pca.obsp[k] = sp.csr_matrix(adata_pca.obsp[k])
            knn_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            y_leid_05 = _run_leiden(adata_pca, 0.5)
            _rec_slow("Scanpy Cosine-kNN + Leiden(0.5)", knn_ms + (time.perf_counter() - t1) * 1000.0, y_leid_05)

            t_sw = time.perf_counter()
            best_ari, best_y = -1.0, y_leid_05
            for res in [0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]:
                y_cand = _run_leiden(adata_pca, res)
                sc_ari = score_clustering(y_true_t, y_true_np, y_cand)["ari"]
                if sc_ari > best_ari:
                    best_ari, best_y = sc_ari, y_cand
            _rec_slow("Scanpy Leiden Sweep (oracle best)", knn_ms + (time.perf_counter() - t_sw) * 1000.0, best_y)
        except Exception as e:
            print(f"[Warn] Skipping Scanpy Leiden ({e})")

    if not args.skip_full_gmm:
        for s in slow_seeds:
            try:
                t0 = time.perf_counter()
                y_gmm = GaussianMixture(n_components=K_star, covariance_type="full", reg_covar=1e-3, max_iter=100, random_state=s).fit_predict(X_pca.astype(np.float64))
                _rec_slow("CPU Full-Cov GMM (K=K*)", (time.perf_counter() - t0) * 1000.0, y_gmm)
            except Exception as e:
                print(f"[Warn] Skipping CPU Full-Cov GMM: {e}")
                break

    if not args.skip_ward and N <= 40000:
        t0 = time.perf_counter()
        y_ward = AgglomerativeClustering(n_clusters=K_star, linkage="ward").fit_predict(X_pca)
        _rec_slow("CPU Ward Hierarchical (K=K*)", (time.perf_counter() - t0) * 1000.0, y_ward)

    try:
        from sklearn.cluster import HDBSCAN
        t0 = time.perf_counter()
        y_hdb = HDBSCAN(min_cluster_size=30, min_samples=10, n_jobs=-1).fit_predict(X_pca)
        _rec_slow("CPU HDBSCAN (AutoK, all cores)", (time.perf_counter() - t0) * 1000.0, y_hdb)
    except Exception:
        pass

    # -----------------------------------------------------------------
    # Print Main Truth-Table Results
    # -----------------------------------------------------------------
    w_ms = 16 if multi else 10
    w_k = 11 if multi else 4
    w_sc = 15 if multi else 7
    w_sari = 7
    header = (
        f"{'Method':<36} | {'Type':<8} | {'Fit ms':<{w_ms}} | {'K_f':<{w_k}} | "
        f"{'ARI':<{w_sc}} | {'NMI':<{w_sc}} | {'MacroF1':<{w_sc}} | {'RareRec':<{w_sc}}"
        + (f" | {'SeedARI':<{w_sari}}" if multi else "")
    )
    line_w = len(header)

    print(f" REAL GENETICS TRUTH-TABLE BENCHMARK: {args.dataset.upper()} (N={N:,} | D={D} | K*={K_star})")
    print(f" Hardware: {torch.cuda.get_device_name(0)} | sub_n={sub_n:,} | {seed_desc(seeds, err_mode)}")
    
    print(header)
    print("-" * line_w)

    for name in ordered_names:
        st = stats[name]
        sari_str = ""
        if multi:
            sari = pairwise_seed_ari(preds_by_method[name], device)
            sari_str = f" | {(f'{sari:.4f}' if sari is not None else '-'):>{w_sari}}"
        print(
            f"{name:<36} | {meta_kind[name]:<8} | "
            f"{fmt_stat(st['fit_ms'], '.1f', err_mode, 8 if multi else 10, 5 if multi else 0):<{w_ms}} | "
            f"{fmt_k(st['k_found'], err_mode):<{w_k}} | "
            f"{fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
            f"{fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
            f"{fmt_stat(st['macro_f1'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
            f"{fmt_stat(st['rare_rec'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}}"
            + sari_str
        )
    preds_by_method.clear()

    # -----------------------------------------------------------------
    # 3. Cross-Batch / New-Technology Drift Reprojection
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

            q_counts = np.bincount(y_qry_np, minlength=K_star)
            present_q = np.where(q_counts > 0)[0]
            n_rare_q = max(1, len(present_q) // 4)
            q_rare_ids = present_q[np.argsort(q_counts[present_q])[:n_rare_q]]
            q_rare_summary = ", ".join(f"{label_names[i]}:{q_counts[i]}" for i in q_rare_ids)
            n_absent_q = int((q_counts == 0).sum())

            drift_rows = []
            for p_tag in ("det", "rng"):
                drift_rows.extend([
                    (f"kfinder_v11 ({p_tag}, euc)",         "Ref"),
                    (f"  -> Frozen ({p_tag}, euc)",         "Query"),
                    (f"  -> kfinder_reproj ({p_tag}, euc)", "Query"),
                    (f"kfinder_v11 ({p_tag}, poinc)",       "Ref"),
                    (f"  -> Frozen ({p_tag}, poinc)",       "Query"),
                    (f"  -> kfinder_reproj ({p_tag}, poinc)", "Query"),
                    (f"kfinder_v11 ({p_tag}, sph)",         "Ref"),
                    (f"  -> Frozen ({p_tag}, sph)",         "Query"),
                    (f"  -> kfinder_reproj ({p_tag}, sph)", "Query"),
                ])
            drift_rows.extend([
                ("kvars_fit (Ref Fit)",         "Ref"),
                ("  -> kvars_predict (Frozen)", "Query"),
                ("  -> kvars_reproject_step",   "Query"),
            ])
            d_stats = {lbl: defaultdict(list) for lbl, _ in drift_rows}
            d_preds: dict[str, list[torch.Tensor]] = defaultdict(list)

            def _rec_drift(lbl: str, ms: float, yt_t, yt_np, yp):
                m = score_clustering(yt_t, yt_np, yp)
                st = d_stats[lbl]
                st["fit_ms"].append(ms)
                st["k_found"].append(float(m["k_found"]))
                st["ari"].append(m["ari"])
                st["nmi"].append(m["nmi"])
                st["macro_f1"].append(m["macro_f1"])
                st["rare_rec"].append(m["rare_rec"])
                if multi:
                    d_preds[lbl].append(yp)

            sub_ref = min(X_ref.shape[0], sub_n)
            sub_qry = min(X_qry.shape[0], sub_n)
            sub_ref_kv = min(X_ref.shape[0], 24576)
            sub_qry_kv = min(X_qry.shape[0], 24576)
            for s in seeds:
                for p_tag, p_mode in [("det", "deterministic"), ("rng", "tangent_noise")]:
                    torch.manual_seed(s)
                    Ckf_e, ykf_e, _ = kfinder_v11(X_ref, k_max=k_max, sub_n=sub_ref, metric="euclidean", polish_steps=5, probe_mode=p_mode)
                    _rec_drift(f"kfinder_v11 ({p_tag}, euc)", 0.0, y_ref_t, y_ref_np, ykf_e)

                    y_frz_e, frz_e_ms = timed_cuda(lambda: torch.cdist(X_qry, Ckf_e).argmin(dim=1))
                    _rec_drift(f"  -> Frozen ({p_tag}, euc)", frz_e_ms, y_qry_t, y_qry_np, y_frz_e)

                    (_, y_rep_e, _), rep_e_ms = timed_cuda(
                        lambda: kfinder_reproject_step(X_qry, Ckf_e, k_max=k_max, sub_n=sub_qry, metric="euclidean", probe_mode=p_mode), seed=s
                    )
                    _rec_drift(f"  -> kfinder_reproj ({p_tag}, euc)", rep_e_ms, y_qry_t, y_qry_np, y_rep_e)

                    torch.manual_seed(s)
                    Ckf_p, ykf_p, inf_kp = kfinder_v11(X_ref, k_max=k_max, sub_n=sub_ref, metric="poincare", polish_steps=5, probe_mode=p_mode)
                    bs_p = inf_kp["ball_scale"]
                    _rec_drift(f"kfinder_v11 ({p_tag}, poinc)", 0.0, y_ref_t, y_ref_np, ykf_p)

                    y_frz_p, frz_p_ms = timed_cuda(
                        lambda: assign_and_weights(to_softsign_ball(X_qry, ball_scale=bs_p)[0], None, Ckf_p, None, metric="poincare", compute_dist2=False)[0]
                    )
                    _rec_drift(f"  -> Frozen ({p_tag}, poinc)", frz_p_ms, y_qry_t, y_qry_np, y_frz_p)

                    (_, y_rep_p, _), rep_p_ms = timed_cuda(
                        lambda: kfinder_reproject_step(X_qry, Ckf_p, k_max=k_max, sub_n=sub_qry, metric="poincare", ball_scale=bs_p, probe_mode=p_mode), seed=s
                    )
                    _rec_drift(f"  -> kfinder_reproj ({p_tag}, poinc)", rep_p_ms, y_qry_t, y_qry_np, y_rep_p)

                    torch.manual_seed(s)
                    Ckf_s, ykf_s, _ = kfinder_v11(X_ref, k_max=k_max, sub_n=sub_ref, metric="spherical", polish_steps=5, probe_mode=p_mode)
                    _rec_drift(f"kfinder_v11 ({p_tag}, sph)", 0.0, y_ref_t, y_ref_np, ykf_s)

                    y_frz_s, frz_s_ms = timed_cuda(lambda: (F.normalize(X_qry, dim=-1) @ F.normalize(Ckf_s, dim=-1).T).argmax(dim=1))
                    _rec_drift(f"  -> Frozen ({p_tag}, sph)", frz_s_ms, y_qry_t, y_qry_np, y_frz_s)

                    (_, y_rep_s, _), rep_s_ms = timed_cuda(
                        lambda: kfinder_reproject_step(X_qry, Ckf_s, k_max=k_max, sub_n=sub_qry, metric="spherical", probe_mode=p_mode), seed=s
                    )
                    _rec_drift(f"  -> kfinder_reproj ({p_tag}, sph)", rep_s_ms, y_qry_t, y_qry_np, y_rep_s)

                torch.manual_seed(s)
                Mkv_r, Vkv_r, wkv_r, _, inf_kv = kvars_fit(X_ref, k_init=max(K_star * 2, 32), sub_n=sub_ref_kv)
                Mkv_r, Vkv_r, wkv_r, ykv_r = kvars_polish(X_ref, Mkv_r, Vkv_r, wkv_r, steps=5, sub_n=sub_ref_kv, rank1=inf_kv.get("rank1"))
                _rec_drift("kvars_fit (Ref Fit)", 0.0, y_ref_t, y_ref_np, ykv_r)

                y_kv_frz, kv_frz_ms = timed_cuda(
                    lambda: kvars_predict(X_qry, Mkv_r, Vkv_r, wkv_r, rank1=inf_kv.get("rank1"))
                )
                _rec_drift("  -> kvars_predict (Frozen)", kv_frz_ms, y_qry_t, y_qry_np, y_kv_frz)

                (_, _, _, y_kv_rep, _), kv_rep_ms = timed_cuda(
                    lambda: kvars_reproject_step(X_qry, Mkv_r, Vkv_r, wkv_r, em_iters=4, sub_n=sub_qry_kv, rank1_prev=inf_kv.get("rank1")),
                    seed=s,
                )
                _rec_drift("  -> kvars_reproject_step", kv_rep_ms, y_qry_t, y_qry_np, y_kv_rep)

            d_header = (
                f"{'Method':<36} | {'Split':<8} | {'Fit ms':<{w_ms}} | {'K_f':<{w_k}} | "
                f"{'ARI':<{w_sc}} | {'NMI':<{w_sc}} | {'MacroF1':<{w_sc}} | {'RareRec':<{w_sc}}"
                + (f" | {'SeedARI':<{w_sari}}" if multi else "")
            )
            
            print(f" CROSS-BATCH DRIFT TEST: {n_ref_b} ref batches ({is_ref.sum():,} cells) -> {len(batch_names) - n_ref_b} unseen ({is_qry.sum():,} cells)")
            print(f" Query present={len(present_q)}/{K_star} (absent={n_absent_q}) | Rarest present: [{q_rare_summary}]")
            
            print(d_header)
            print("-" * len(d_header))
            for lbl, sp in drift_rows:
                st = d_stats[lbl]
                sari_str = ""
                if multi:
                    sari = pairwise_seed_ari(d_preds[lbl], device)
                    sari_str = f" | {(f'{sari:.4f}' if sari is not None else '-'):>{w_sari}}"
                print(
                    f"{lbl:<36} | {sp:<8} | "
                    f"{fmt_stat(st['fit_ms'], '.1f', err_mode, 8 if multi else 10, 5 if multi else 0):<{w_ms}} | "
                    f"{fmt_k(st['k_found'], err_mode):<{w_k}} | "
                    f"{fmt_stat(st['ari'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
                    f"{fmt_stat(st['nmi'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
                    f"{fmt_stat(st['macro_f1'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}} | "
                    f"{fmt_stat(st['rare_rec'], '.4f', err_mode, 6 if multi else 7, 6 if multi else 0):<{w_sc}}"
                    + sari_str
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
    p.add_argument("--repeat-slow", action="store_true", help="Re-run slow CPU baselines for every seed")
    add_seed_args(p, default_seed=42, default_num_seeds=5)
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()