from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# Import loaders and alignment routines from the previous script
from models.non_ml.bullshit import (
    align_clusters_aniso,
    load_openwebtext_word_and_pair_spaces,
    load_cifar100_raw_pca,
    SHOW_CLASSES,
)

from models.non_ml.triton_clusters import kmeans_v11, kmeans_polish

def load_cifar100_128d(data_dir: str, dim: int = 128, device=torch.device("cuda")):
    return load_cifar100_raw_pca(data_dir=data_dir, dim=dim, device=device)

@torch.no_grad()
def run_and_visualize(
    data_dir: str = "./data",
    dim: int = 128,
    k: int = 192,
    owt_batches: int = 250,
    seed: int = 0,
    output_png: str = "spherical_alignment_diagnostics.png",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    print(f"[Visualizer] Running spherical hyperball alignment on {device}...")

    # 1. Load data constrained to the S^127 unit hyperball
    X_img_tr, _, X_img_te, y_img_te, class_names = load_cifar100_128d(
        data_dir, dim=dim, spherical=True, device=device
    )
    owt = load_openwebtext_word_and_pair_spaces(
        n_train_batches=owt_batches,
        dim=dim,
        spherical=True,
        device=device,
    )

    # 2. Spherical K-Means (k=192)
    C_img, _, _ = kmeans_v11(X_img_tr, k=k, spherical=True, seed=seed, use_graph=True)
    C_img, _ = kmeans_polish(X_img_tr, C_img, steps=5, spherical=True, seed=seed, use_graph=True)

    C_pair, _, _ = kmeans_v11(owt["X_pairs"], k=k, spherical=True, seed=seed + 1, use_graph=True)
    C_pair, _ = kmeans_polish(owt["X_pairs"], C_pair, steps=5, spherical=True, seed=seed + 1, use_graph=True)

    # 3. Fit SO(128) Procrustes Rotor
    align = align_clusters_aniso(C_img, C_pair, n_restarts=16, seed=seed)
    perm = align["perm"].cpu().numpy()
    R = align["R"]

    # Rotated image centroids on the hyperball
    C_img_rot = F.normalize(C_img @ R, p=2, dim=-1)

    # -------------------------------------------------------------------------
    # DIAGNOSTIC 1: Intrinsic Pairwise Geodesic Distance Correlation
    # -------------------------------------------------------------------------
    # Pairwise angular distance on the sphere: arccos(clamp(u . v, -1, 1))
    D_img = torch.arccos(torch.clamp(C_img @ C_img.T, -1.0, 1.0)).cpu().numpy()
    D_pair = torch.arccos(torch.clamp(C_pair @ C_pair.T, -1.0, 1.0)).cpu().numpy()

    # Reorder text centroids to match the Hungarian assignment
    D_pair_matched = D_pair[np.ix_(perm, perm)]

    # Upper triangular elements
    triu_idx = np.triu_indices(k, k=1)
    dist_img_flat = D_img[triu_idx]
    dist_pair_flat = D_pair_matched[triu_idx]

    # Pearson & Spearman correlation of intrinsic pairwise shapes
    corr = np.corrcoef(dist_img_flat, dist_pair_flat)[0, 1]

    # -------------------------------------------------------------------------
    # DIAGNOSTIC 2: Matched Cosine Sim vs Random Haar Rotation
    # -------------------------------------------------------------------------
    matched_cos = (C_img_rot * C_pair[align["perm"]]).sum(dim=-1).cpu().numpy()

    # Haar random SO(128) rotation
    Q, _ = torch.linalg.qr(torch.randn(dim, dim, device=device))
    if torch.linalg.det(Q) < 0:
        Q[:, -1] *= -1.0
    rand_cos = (F.normalize(C_img @ Q, p=2, dim=-1) * C_pair[align["perm"]]).sum(dim=-1).cpu().numpy()

    # -------------------------------------------------------------------------
    # DIAGNOSTIC 3: 2D Joint Projection via PCA
    # -------------------------------------------------------------------------
    # Stack target text centroids and rotated image centroids to build a shared 2D basis
    stacked = torch.cat([C_pair, C_img_rot], dim=0)
    mu_stack = stacked.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(stacked - mu_stack, full_matrices=False)
    proj2d = Vh[:2].T

    pts_pair_2d = ((C_pair - mu_stack) @ proj2d).cpu().numpy()
    pts_rot_2d = ((C_img_rot - mu_stack) @ proj2d).cpu().numpy()

    # -------------------------------------------------------------------------
    # DIAGNOSTIC 4: Class to Cluster Occupancy
    # -------------------------------------------------------------------------
    Z_mapped = F.normalize(X_img_te @ R, p=2, dim=-1)
    cluster_assign = torch.argmax(Z_mapped @ C_pair.T, dim=-1)  # (N_test,)

    show_indices = [class_names.index(c) for c in SHOW_CLASSES if c in class_names]
    # Count occurrences of (class, cluster)
    occupancy = np.zeros((len(show_indices), k), dtype=np.int32)
    y_cpu = y_img_te.cpu().numpy()
    c_cpu = cluster_assign.cpu().numpy()

    for row_idx, cls_idx in enumerate(show_indices):
        mask = y_cpu == cls_idx
        assigned_clusters = c_cpu[mask]
        counts = np.bincount(assigned_clusters, minlength=k)
        occupancy[row_idx] = counts

    # Keep the top 30 most active clusters across these classes for a clear heatmap
    top_clusters = np.argsort(-occupancy.sum(axis=0))[:30]
    sub_occupancy = occupancy[:, top_clusters]

    # -------------------------------------------------------------------------
    # RENDER FIGURE
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=150)
    fig.suptitle(
        f"Spherical Procrustes Alignment Diagnostics (CIFAR-100 PCA vs OpenWebText Pairs in $S^{{127}}$)\n"
        f"Intrinsic Shape Correlation: r = {corr:.4f} | Mean Matched Cosine: {matched_cos.mean():.4f}",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Plot A: The Intrinsic Shape Test
    ax_a = axes[0, 0]
    # Subsample points for a fast, legible density scatter
    sample_sub = np.random.choice(len(dist_img_flat), size=min(4000, len(dist_img_flat)), replace=False)
    ax_a.scatter(dist_img_flat[sample_sub], dist_pair_flat[sample_sub], alpha=0.25, c="#1f77b4", edgecolors="none", s=18)
    # Regression line
    m, b_val = np.polyfit(dist_img_flat, dist_pair_flat, 1)
    x_line = np.linspace(dist_img_flat.min(), dist_img_flat.max(), 100)
    ax_a.plot(x_line, m * x_line + b_val, color="red", linestyle="--", linewidth=2, label=f"Fit (slope={m:.3f}, r={corr:.3f})")
    ax_a.plot(x_line, x_line, color="green", linestyle=":", linewidth=1.5, label="Ideal Isomorphic Line (r=1.0)")
    ax_a.set_title("A. Intrinsic Shape Test: Pairwise Angular Distances\n(If shapes matched, points would lie along the dotted green line)", fontsize=11)
    ax_a.set_xlabel("Pairwise Geodesic Distance in CIFAR-100 (radians)")
    ax_a.set_ylabel("Pairwise Geodesic Distance in Text Pairs (radians)")
    ax_a.legend(loc="upper left")
    ax_a.grid(True, alpha=0.3)

    # Plot B: 2D Projection of Centroid Alignments
    ax_b = axes[0, 1]
    # Draw displacement lines connecting matched pairs
    for i in range(k):
        j = perm[i]
        ax_b.plot(
            [pts_rot_2d[i, 0], pts_pair_2d[j, 0]],
            [pts_rot_2d[i, 1], pts_pair_2d[j, 1]],
            color="gray", alpha=0.35, linewidth=0.8,
        )
    ax_b.scatter(pts_pair_2d[:, 0], pts_pair_2d[:, 1], c="#ff7f0e", marker="o", s=45, label="Target: Text-Pair Centroids ($C_{pair}$)", zorder=3)
    ax_b.scatter(pts_rot_2d[:, 0], pts_rot_2d[:, 1], c="#1f77b4", marker="^", s=45, label="Rotated Image Centroids ($C_{img} R$)", zorder=3)
    ax_b.set_title("B. 2D Hyperball Projection of Centroids & Hungarian Matchings\n(Gray lines connect matched pairs after optimal rotation)", fontsize=11)
    ax_b.set_xlabel("Principal Dimension 1")
    ax_b.set_ylabel("Principal Dimension 2")
    ax_b.legend(loc="upper right")
    ax_b.grid(True, alpha=0.3)

    # Plot C: Cosine Similarity Distribution
    ax_c = axes[1, 0]
    ax_c.hist(matched_cos, bins=25, alpha=0.7, color="#2ca02c", edgecolor="black", label=f"Procrustes Rotor (Mean = {matched_cos.mean():.3f})")
    ax_c.hist(rand_cos, bins=25, alpha=0.4, color="#d62728", edgecolor="black", label=f"Random Haar SO(128) (Mean = {rand_cos.mean():.3f})")
    ax_c.axvline(matched_cos.mean(), color="darkgreen", linestyle="--", linewidth=2)
    ax_c.axvline(rand_cos.mean(), color="darkred", linestyle="--", linewidth=2)
    ax_c.set_title("C. Alignment Cosine Distribution vs Random SO(128) Baseline", fontsize=11)
    ax_c.set_xlabel(r"Cosine Similarity $\cos(C_{img, i} R, \; C_{pair, \pi(i)})$")
    ax_c.set_ylabel("Number of Clusters")
    ax_c.legend(loc="upper left")
    ax_c.grid(True, alpha=0.3)

    # Plot D: Class to Cluster Occupancy Heatmap
    ax_d = axes[1, 1]
    im = ax_d.imshow(sub_occupancy, aspect="auto", cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=ax_d, orientation="vertical", pad=0.02, label="Number of Images")
    ax_d.set_yticks(np.arange(len(show_indices)))
    ax_d.set_yticklabels([SHOW_CLASSES[i] for i in range(len(show_indices))], fontsize=8)
    ax_d.set_xticks(np.arange(len(top_clusters)))
    # Label each column with the top collocation assigned to that text cluster
    col_labels = [owt["pair_labels"][top_clusters[i]][:14] for i in range(len(top_clusters))]
    ax_d.set_xticklabels(col_labels, rotation=90, fontsize=7)
    ax_d.set_title("D. CIFAR-100 Class to Text-Pair Cluster Mapping\n(Columns are the top text collocations of matched clusters)", fontsize=11)
    ax_d.set_xlabel("Assigned Text-Pair Cluster (Top Collocation)")
    ax_d.set_ylabel("CIFAR-100 Visual Class")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_png)
    print(f"\n[Visualizer] Diagnostic figure successfully generated and saved to: {output_png}")


if __name__ == "__main__":
    run_and_visualize()