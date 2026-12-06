import argparse
import time
import urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
import models.non_ml.triton_utils as tu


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


def _download_with_progress(urls, fpath: Path):
    if fpath.exists():
        return
    fpath.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            print(f"Downloading {url} -> {fpath} ...")
            urllib.request.urlretrieve(url, fpath)
            return
        except Exception as e:
            print(f"  failed ({e}), trying next url...")
    raise RuntimeError(f"Could not download {fpath.name}")


def _find_cached_h5ad(filename: str, fallback_dir: Path) -> Path:
    for root in [fallback_dir, Path("."), Path("data"), Path("models/non_ml"), Path("models/non_ml/data"), Path.home() / ".cache"]:
        if root.exists():
            hits = list(root.rglob(filename))
            if hits:
                return hits[0]
    return fallback_dir / filename


def load_real_sc_dataset(
    dataset_name: str,
    data_dir: Path,
    h5ad_path: str | None = None,
    label_key: str | None = None,
    batch_key: str | None = None,
    pca_dim: int = 64,
    n_hvg: int = 2000,
    use_existing_pca: bool = False,
):
    import scanpy as sc

    if h5ad_path is not None:
        fpath = Path(h5ad_path)
        lbl_col = label_key or "celltype"
        bch_col = batch_key or "batch"
    else:
        spec = DATASETS[dataset_name]
        fpath = _find_cached_h5ad(spec["filename"], data_dir)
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

    if use_existing_pca and "X_pca" in adata.obsm and adata.obsm["X_pca"].shape[1] >= pca_dim:
        X_pca = np.asarray(adata.obsm["X_pca"][:, :pca_dim], dtype=np.float32)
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

    counts = np.bincount(y_true)
    rare_ids = [i for i, c in enumerate(counts) if c < 0.01 * len(y_true)]
    if not rare_ids:
        rare_ids = list(np.argsort(counts)[:3])
    print(
        f"Dataset ready: N={X_pca.shape[0]:,} | D={X_pca.shape[1]} | K*={len(uniq_labels)} | "
        f"min={counts.min()} ({uniq_labels[counts.argmin()]}) | rare(<1%)={len(rare_ids)} classes"
    )
    return X_pca, y_true, rare_ids


# ---------------------------------------------------------------------
# Exact OLD functions + 2048-rescue variant for controlled ablation
# ---------------------------------------------------------------------
@torch.no_grad()
def detect_valleys_OLD(
    X_ord, assign_i32, w_ord, is_B_ord, starts, ends, total_cnt, w_sum, w_sum_safe,
    M, prev_V, num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
    num_probes, metric="euclidean", allow_bisect_fallback=False,
    probe_mode="deterministic", tau=0.25, proj_buf=None,
):
    m, d = M.shape
    dev = M.device
    best_valid = torch.zeros(m, device=dev, dtype=torch.bool)
    best_bisect = torch.zeros(m, device=dev, dtype=torch.bool)
    best_score = torch.full((m,), -1.0, device=dev, dtype=torch.float32)
    best_dsse = torch.zeros(m, device=dev, dtype=torch.float32)
    best_Cl, best_Cr = M.clone(), M.clone()
    best_V = torch.zeros((m, d), device=dev, dtype=torch.float32)

    V_star, V1 = tu.propose_vstar(
        X_ord, assign_i32, w_ord, w_sum_safe, M, prev_V=prev_V, power_iters=3, starts=starts, ends=ends
    )
    cand_axes = [V_star, V1]
    if m <= 4:
        for seed_idx in range(3):
            V_loc = torch.empty((m, d), device=dev, dtype=torch.float32)
            has_loc = False
            for c in range(m):
                s, e = int(starts[c].item()), int(ends[c].item())
                if e - s >= 32:
                    has_loc = True
                    Xc = X_ord[s:min(e, s + 2048)].float()
                    x0 = Xc[seed_idx % Xc.shape[0]]
                    nn = torch.topk((Xc - x0).square().sum(dim=1), min(64, max(8, Xc.shape[0] // 16)), largest=False).indices
                    dv = Xc[nn].mean(dim=0) - M[c]
                    V_loc[c] = dv / (dv.norm() + 1e-9)
                else:
                    V_loc[c] = V_star[c]
            if has_loc:
                cand_axes.append(V_loc)

    for probe_idx in range(1, num_probes):
        if probe_mode == "tangent_noise":
            cand_axes.append(tu.project_tangent_sphere(V_star, torch.randn_like(V_star), tau=tau))
        else:
            dim_idx = (torch.arange(m, device=dev) + probe_idx) % d
            e_can = torch.zeros((m, d), device=dev, dtype=torch.float32).scatter_(1, dim_idx.unsqueeze(1), 1.0)
            cand_axes.append(tu.project_tangent_sphere(V_star, e_can, tau=tau))

    for V_ax in cand_axes:
        valid_sp, can_sp, sc, dsse, Cl, Cr = tu.eval_axis_kde_valley(
            X_ord, assign_i32, w_ord, is_B_ord, starts, ends, total_cnt, w_sum, w_sum_safe,
            M, V_ax, num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
            allow_bisect_fallback=allow_bisect_fallback, compute_split_centroids=True, proj_buf=proj_buf,
        )
        if metric == "spherical":
            Cl, Cr = F.normalize(Cl, p=2, dim=-1), F.normalize(Cr, p=2, dim=-1)
        imp_v = valid_sp & ((~best_valid) | (sc > best_score))
        imp_b = allow_bisect_fallback & (~best_valid) & can_sp & (dsse > best_dsse)
        imp = imp_v | imp_b
        best_valid |= valid_sp; best_bisect |= can_sp
        best_score = torch.where(imp_v, sc, best_score)
        best_dsse = torch.where(imp, dsse, best_dsse)
        best_Cl = torch.where(imp.unsqueeze(1), Cl, best_Cl)
        best_Cr = torch.where(imp.unsqueeze(1), Cr, best_Cr)
        best_V = torch.where(imp.unsqueeze(1), V_ax, best_V)
        if (best_valid | (w_sum < 2.0 * min_child_w)).all():
            break

    return best_valid, best_bisect, best_score, best_dsse, best_Cl, best_Cr, best_V


@torch.no_grad()
def detect_valleys_RESCUE_2048(
    X_ord, assign_i32, w_ord, is_B_ord, starts, ends, total_cnt, w_sum, w_sum_safe,
    M, prev_V, num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
    num_probes, metric="euclidean", allow_bisect_fallback=False,
    probe_mode="deterministic", tau=0.25, proj_buf=None,
):
    m, d = M.shape
    dev = M.device
    best_valid = torch.zeros(m, device=dev, dtype=torch.bool)
    best_bisect = torch.zeros(m, device=dev, dtype=torch.bool)
    best_score = torch.full((m,), -1.0, device=dev, dtype=torch.float32)
    best_dsse = torch.zeros(m, device=dev, dtype=torch.float32)
    best_Cl, best_Cr = M.clone(), M.clone()
    best_V = torch.zeros((m, d), device=dev, dtype=torch.float32)

    V_star, V1 = tu.propose_vstar(
        X_ord, assign_i32, w_ord, w_sum_safe, M, prev_V=prev_V, power_iters=3, starts=starts, ends=ends
    )
    cand_axes = [V_star, V1]
    for probe_idx in range(1, num_probes):
        if probe_mode == "tangent_noise":
            cand_axes.append(tu.project_tangent_sphere(V_star, torch.randn_like(V_star), tau=tau))
        else:
            dim_idx = (torch.arange(m, device=dev) + probe_idx) % d
            e_can = torch.zeros((m, d), device=dev, dtype=torch.float32).scatter_(1, dim_idx.unsqueeze(1), 1.0)
            cand_axes.append(tu.project_tangent_sphere(V_star, e_can, tau=tau))

    for ax_group in (0, 1):
        if ax_group == 0:
            axes_list = cand_axes
        else:
            if best_valid.any() or m > 12:
                break
            e0 = torch.zeros((m, d), device=dev, dtype=torch.float32).scatter_(1, (torch.arange(m, device=dev) % d).unsqueeze(1), 1.0)
            axes_list = [tu.project_tangent_sphere(V_star, e0, tau=0.75)]
            for seed_idx in range(3):
                V_loc = torch.empty((m, d), device=dev, dtype=torch.float32)
                has_loc = False
                for c in range(m):
                    s, e = int(starts[c].item()), int(ends[c].item())
                    if e - s >= 32:
                        has_loc = True
                        Xc = X_ord[s:min(e, s + 2048)].float()
                        x0 = Xc[seed_idx % Xc.shape[0]]
                        nn = torch.topk((Xc - x0).square().sum(dim=1), min(64, max(8, Xc.shape[0] // 16)), largest=False).indices
                        dv = Xc[nn].mean(dim=0) - M[c]
                        V_loc[c] = dv / (dv.norm() + 1e-9)
                    else:
                        V_loc[c] = V_star[c]
                if has_loc:
                    axes_list.append(V_loc)

        for V_ax in axes_list:
            valid_sp, can_sp, sc, dsse, Cl, Cr = tu.eval_axis_kde_valley(
                X_ord, assign_i32, w_ord, is_B_ord, starts, ends, total_cnt, w_sum, w_sum_safe,
                M, V_ax, num_bins, dist2, bw_scale, min_child_w, valley_rel_thresh, agree_thresh,
                allow_bisect_fallback=allow_bisect_fallback, compute_split_centroids=True, proj_buf=proj_buf,
            )
            if metric == "spherical":
                Cl, Cr = F.normalize(Cl, p=2, dim=-1), F.normalize(Cr, p=2, dim=-1)
            imp_v = valid_sp & ((~best_valid) | (sc > best_score))
            imp_b = allow_bisect_fallback & (~best_valid) & can_sp & (dsse > best_dsse)
            imp = imp_v | imp_b
            best_valid |= valid_sp; best_bisect |= can_sp
            best_score = torch.where(imp_v, sc, best_score)
            best_dsse = torch.where(imp, dsse, best_dsse)
            best_Cl = torch.where(imp.unsqueeze(1), Cl, best_Cl)
            best_Cr = torch.where(imp.unsqueeze(1), Cr, best_Cr)
            best_V = torch.where(imp.unsqueeze(1), V_ax, best_V)
            if (best_valid | (w_sum < 2.0 * min_child_w)).all():
                break
    return best_valid, best_bisect, best_score, best_dsse, best_Cl, best_Cr, best_V


@torch.no_grad()
def eval_edge_OLD_3p5sigma(
    X_work, assign, w_pt, is_B, M, a_ids, b_ids,
    num_bins, dist2, bw_scale, min_valley_w, valley_rel_thresh, agree_thresh,
):
    dev = X_work.device
    m, E = M.shape[0], a_ids.numel()
    diff = M[b_ids] - M[a_ids]
    v_norm = diff.norm(dim=1)
    P_all = X_work @ (diff / v_norm.clamp(min=1e-9).unsqueeze(1)).T

    inc = torch.zeros((m, E), device=dev, dtype=torch.bool)
    e_ar = torch.arange(E, device=dev)
    inc[a_ids, e_ar] = True
    inc[b_ids, e_ar] = True
    pt_idx, edge_idx = torch.nonzero(inc[assign], as_tuple=True)
    if pt_idx.numel() == 0:
        return torch.zeros(E, device=dev, dtype=torch.bool), v_norm

    proj_ie, w_ie, isB_ie = P_all[pt_idx, edge_idx], w_pt[pt_idx], is_B[pt_idx]
    w_e = torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_ie)
    w_e_safe = w_e.clamp(min=1e-6)
    cnt_e = torch.bincount(edge_idx, minlength=E).float()
    mu_e = torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_ie * proj_ie) / w_e_safe
    var_e = torch.zeros(E, device=dev).scatter_add_(0, edge_idx, w_ie * (proj_ie - mu_e[edge_idx]).square()) / w_e_safe
    std_e = torch.sqrt(var_e.clamp(min=1e-12))

    half_span_e = torch.clamp(3.5 * std_e, min=1e-4)
    lo_e, hi_e = mu_e - half_span_e, mu_e + half_span_e
    span_e = hi_e - lo_e

    max_bin = float(num_bins - 1)
    pos = torch.clamp((proj_ie - lo_e[edge_idx]) / span_e[edge_idx] * max_bin, 0.0, max_bin - 1e-4)
    b0, b1 = pos.long(), torch.clamp(pos.long() + 1, max=num_bins - 1)
    frac = pos - b0.float()
    w0, w1 = w_ie * (1.0 - frac), w_ie * frac

    hist_A = torch.zeros(E * num_bins, device=dev).scatter_add_(0, edge_idx * num_bins + b0, w0 * (1 - isB_ie)).scatter_add_(0, edge_idx * num_bins + b1, w1 * (1 - isB_ie)).view(E, num_bins)
    hist_B = torch.zeros(E * num_bins, device=dev).scatter_add_(0, edge_idx * num_bins + b0, w0 * isB_ie).scatter_add_(0, edge_idx * num_bins + b1, w1 * isB_ie).view(E, num_bins)

    std_bins = torch.clamp((std_e / span_e) * max_bin, min=1.0)
    h_bins = torch.clamp(bw_scale * std_bins * (0.5 * cnt_e).clamp(min=2.0).pow(-0.2), min=0.75)
    K_kernel = torch.exp(-0.5 * dist2.unsqueeze(0) / (h_bins * h_bins).view(E, 1, 1))
    K_kernel /= K_kernel.sum(dim=1, keepdim=True).clamp(min=1e-6)
    dens_ab = torch.bmm(K_kernel, torch.stack([hist_A, hist_B], dim=2))

    p_A = dens_ab[:, :, 0] / dens_ab[:, :, 0].sum(dim=1, keepdim=True).clamp(min=1e-6)
    p_B = dens_ab[:, :, 1] / dens_ab[:, :, 1].sum(dim=1, keepdim=True).clamp(min=1e-6)
    peak_A = torch.minimum(torch.cummax(p_A, 1).values, torch.cummax(p_A.flip(1), 1).values.flip(1))
    peak_B = torch.minimum(torch.cummax(p_B, 1).values, torch.cummax(p_B.flip(1), 1).values.flip(1))
    drop_A = (peak_A - p_A).clamp(min=0.0)
    drop_B = (peak_B - p_B).clamp(min=0.0)

    rel_drop = torch.minimum(drop_A / peak_A.clamp(min=1e-9), drop_B / peak_B.clamp(min=1e-9))
    abs_drop = torch.minimum(drop_A, drop_B)
    global_drop = abs_drop / torch.minimum(p_A.max(1).values, p_B.max(1).values).clamp(min=1e-9).unsqueeze(1)
    mA, mB = torch.cumsum(p_A, 1) - 0.5 * p_A, torch.cumsum(p_B, 1) - 0.5 * p_B
    min_side_w = torch.minimum(torch.minimum(mA, 1 - mA), torch.minimum(mB, 1 - mB)).clamp(min=0.0) * w_e.unsqueeze(1)
    valid_bin = (min_side_w >= min_valley_w) & (rel_drop >= torch.clamp(1.20 / torch.sqrt(min_side_w.clamp(min=1.0)), min=valley_rel_thresh)) & (global_drop >= 0.015)

    cdf = torch.cumsum(0.5 * (p_A + p_B), 1).clamp(0.0, 1.0)
    best_score = torch.where(valid_bin, abs_drop * torch.sqrt((4 * cdf * (1 - cdf)).clamp(min=0.0)), -1.0).max(1).values
    df_A, df_B = p_A[:, 1:] - p_A[:, :-1], p_B[:, 1:] - p_B[:, :-1]
    agree = (df_A * df_B).sum(1) / ((df_A.norm(dim=1) * df_B.norm(dim=1)) + 1e-8)
    return (best_score > 0.0) & (agree > agree_thresh) & (w_e >= 2.0 * min_valley_w), v_norm


def eval_metrics(y_true_np, y_pred_np, rare_ids):
    ari = adjusted_rand_score(y_true_np, y_pred_np)
    nmi = normalized_mutual_info_score(y_true_np, y_pred_np)
    mapped = np.zeros_like(y_pred_np)
    for c in np.unique(y_pred_np):
        m = (y_pred_np == c)
        vals, cnts = np.unique(y_true_np[m], return_counts=True)
        mapped[m] = vals[cnts.argmax()]
    f1 = f1_score(y_true_np, mapped, average="macro", zero_division=0)
    rare_rec = float(np.mean([(mapped[y_true_np == r] == r).mean() for r in rare_ids]))
    return ari, nmi, f1, rare_rec


@torch.no_grad()
def run_real_instrumented(X_gpu, y_true_np, rare_ids, metric: str):
    t0 = time.perf_counter()
    X_w, x_sq, is_B, _, eff_scale = tu.prepare_workspace(X_gpu, sub_n=16384, metric=metric, deterministic=True)
    C_split, _ = tu.divisive_kde_loop(
        X_w, x_sq, is_B, k_limit=64, metric=metric,
        bw_scale=0.85, min_child_w=12.0, valley_rel_thresh=0.08, agree_thresh=0.30,
        num_probes=2, probe_mode="deterministic",
    )
    C_merged = tu.merge_unimodal_pairs(
        X_w, x_sq, is_B, C_split, bw_scale=0.85, min_valley_w=6.0,
        valley_rel_thresh=0.08, agree_thresh=0.30, metric=metric, min_keep_w=3.0,
    )

    if metric == "spherical":
        X_all = F.normalize(X_gpu, p=2, dim=-1).contiguous()
        x_all_sq = torch.ones(X_all.shape[0], device=X_gpu.device, dtype=torch.float32)
    elif metric == "poincare":
        X_all, _ = tu.to_softsign_ball(X_gpu, ball_scale=eff_scale)
        x_all_sq = X_all.square().sum(dim=1)
    else:
        X_all = X_gpu
        x_all_sq = X_all.square().sum(dim=1)

    a_split, _, _ = tu.assign_and_weights(X_all, x_all_sq, C_split, None, metric=metric, compute_dist2=False)
    _, _, _, a_end, _ = tu.lloyd_refine(X_all, x_all_sq, C_merged, steps=5, metric=metric, return_assign=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    ari_s, _, f1_s, rr_s = eval_metrics(y_true_np, a_split.cpu().numpy(), rare_ids)
    ari_e, nmi_e, f1_e, rr_e = eval_metrics(y_true_np, a_end.cpu().numpy(), rare_ids)
    return ms, C_split.shape[0], C_merged.shape[0], ari_s, ari_e, nmi_e, f1_s, f1_e, rr_s, rr_e


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--pca-dim", type=int, default=64)
    parser.add_argument("--n-hvg", type=int, default=2000)
    args = parser.parse_args()

    X_pan, y_pan, rare_pan = load_real_sc_dataset("pancreas", args.data_dir, pca_dim=args.pca_dim, n_hvg=args.n_hvg)
    X_imm, y_imm, rare_imm = load_real_sc_dataset("immune", args.data_dir, pca_dim=args.pca_dim, n_hvg=args.n_hvg)

    X_pan_g = torch.from_numpy(X_pan).cuda()
    X_imm_g = torch.from_numpy(X_imm).cuda()

    orig_detect = tu.detect_valleys_multiprobe
    orig_edge = tu._eval_edge_valleys_cent

    variants = {
        "1_OLD_BOTH":          (detect_valleys_OLD,         eval_edge_OLD_3p5sigma),
        "2_NEW_DET+OLD_EDGE":  (orig_detect,                eval_edge_OLD_3p5sigma),
        "3_OLD_DET+NEW_EDGE":  (detect_valleys_OLD,         orig_edge),
        "4_NEW_BOTH (curr)":   (orig_detect,                orig_edge),
        "5_RESC2048+OLD_EDGE": (detect_valleys_RESCUE_2048, eval_edge_OLD_3p5sigma),
    }

    cases = [
        ("Pancreas (spherical)", X_pan_g, y_pan, rare_pan, "spherical"),
        ("Immune (poincare)",    X_imm_g, y_imm, rare_imm, "poincare"),
        ("Immune (euclidean)",   X_imm_g, y_imm, rare_imm, "euclidean"),
    ]

    try:
        for cname, X_g, y_np, rare_ids, metric in cases:
            print(f"\n=== {cname} ===")
            print(f"{'Variant':<21} | {'ms':>6} | {'K_sp->end':>10} | {'ARI_sp->end':>13} | {'NMI':>5} | {'F1_sp->end':>13} | {'Rare_sp->end':>13}")
            print("-" * 98)
            for vname, (det_fn, edge_fn) in variants.items():
                tu.detect_valleys_multiprobe = det_fn
                tu._eval_edge_valleys_cent = edge_fn
                ms, ks, ke, a_s, a_e, nmi, f_s, f_e, r_s, r_e = run_real_instrumented(X_g, y_np, rare_ids, metric)
                print(f"{vname:<21} | {ms:6.1f} | {ks:4d} -> {ke:<3d} | {a_s:.3f}->{a_e:.3f}   | {nmi:.3f} | {f_s:.3f}->{f_e:.3f}   | {r_s:.3f}->{r_e:.3f}")
    finally:
        tu.detect_valleys_multiprobe = orig_detect
        tu._eval_edge_valleys_cent = orig_edge


if __name__ == "__main__":
    main()