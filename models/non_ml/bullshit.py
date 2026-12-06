from __future__ import annotations

import argparse
import math
import os
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import Subset

try:
    from models.non_ml.triton_clusters import kmeans_v11, kmeans_polish
except ImportError:
    from triton_clusters import kmeans_v11, kmeans_polish

from parts.utils import get_get_batch, get_cifar100_loaders

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "are", "was", "you", "from",
    "have", "not", "but", "they", "his", "her", "she", "all", "can", "had",
    "one", "our", "out", "has", "were", "been", "their", "what", "when", "who",
    "will", "more", "would", "could", "should", "about", "into", "than", "them",
    "then", "these", "those", "some", "such", "only", "other", "also", "just",
    "like", "very", "much", "even", "any", "because", "which", "where", "while",
    "after", "before", "over", "under", "between", "through", "during", "without",
    "within", "against", "how", "why", "its", "there", "here", "being", "does",
    "did", "doing", "said", "says", "say", "get", "got", "make", "made", "way",
    "new", "now", "use", "used", "using", "see", "two", "first", "may", "well",
    "many", "most", "still", "back", "year", "years", "time", "people", "know",
    "take", "good", "going", "want", "think", "look", "come", "don", "didn",
    "isn", "wasn", "aren", "doesn", "won", "wouldn", "couldn", "instead", "another",
    "taking", "already", "yet", "course", "given", "added", "longer", "either",
    "although", "however", "despite", "least", "rather", "example", "itself",
    "making", "coming", "called", "earlier", "today", "close", "further", "goes",
    "seen", "means", "part", "far", "nearly", "according", "possible", "entire",
    "since", "much", "same", "must", "might", "every", "last", "next", "three",
    "four", "five", "high", "less", "both", "each", "own", "keep", "put", "set",
}

SHOW_CLASSES = [
    "apple", "aquarium_fish", "bear", "bicycle", "bottle", "bus", "butterfly",
    "camel", "castle", "cloud", "elephant", "forest", "lion", "mountain",
    "orange", "rocket", "rose", "shark", "skyscraper", "train", "whale", "wolf",
]


def _get_gpt2_decoder():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return enc.n_vocab, lambda tid: enc.decode([tid])
    except ImportError:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        return len(tok), lambda tid: tok.decode([tid])


# =====================================================================
# 1. Load Data
# =====================================================================

@torch.no_grad()
def load_cifar100_raw_pca(
    data_dir: str,
    dim: int = 128,
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    train_loader, test_loader, _, _ = get_cifar100_loaders(
        data_dir=data_dir, batch_size=512, test_batch_size=512, flatten=True, num_workers=0
    )
    base_ds = train_loader.dataset.dataset if isinstance(train_loader.dataset, Subset) else train_loader.dataset
    class_names = list(base_ds.classes)

    def _collect(loader):
        xs, ys = [], []
        for xb, yb in loader:
            xs.append(xb)
            ys.append(yb)
        return torch.cat(xs, dim=0).to(device=device, dtype=torch.float32), torch.cat(ys, dim=0).to(device=device, dtype=torch.long)

    X_tr, y_tr = _collect(train_loader)
    X_te, y_te = _collect(test_loader)

    mu = X_tr.mean(dim=0, keepdim=True)
    X_tr_c = X_tr - mu
    X_te_c = X_te - mu

    cov = (X_tr_c.T @ X_tr_c) / float(X_tr_c.shape[0])
    _, eigvecs = torch.linalg.eigh(cov)
    proj = eigvecs[:, -dim:].flip(dims=[1]).contiguous()

    Z_tr = X_tr_c @ proj
    Z_te = X_te_c @ proj
    return Z_tr, y_tr, Z_te, y_te, class_names


def load_openwebtext_word_and_pair_spaces(
    block_size: int = 128,
    batch_size: int = 256,
    n_train_batches: int = 250,
    vocab_size: int = 10000,
    n_top_pairs: int = 20000,
    dim: int = 128,
    window: int = 5,
    device: torch.device = torch.device("cuda"),
) -> dict:
    get_batch = get_get_batch(block_size, batch_size, "openwebtext", device="cpu", single=True)

    print(f"[OpenWebText] Sampling {n_train_batches}x{batch_size}x{block_size} tokens from data/openwebtext/train.bin...")
    train_seqs = torch.cat([get_batch("train") for _ in range(n_train_batches)], dim=0).numpy()

    n_vocab, decode_one = _get_gpt2_decoder()
    tok_counts = np.bincount(train_seqs.ravel(), minlength=n_vocab)

    candidates = []
    for tid in range(n_vocab):
        if tok_counts[tid] < 15:
            continue
        s = decode_one(int(tid))
        if s.startswith(" "):
            w = s[1:]
            if w.isalpha() and w.islower() and len(w) >= 3 and w not in STOPWORDS:
                candidates.append((int(tok_counts[tid]), tid, w))

    candidates.sort(reverse=True)
    candidates = candidates[:vocab_size]
    V = len(candidates)
    vocab = [w for _, _, w in candidates]
    kept_tids = np.array([tid for _, tid, _ in candidates], dtype=np.int64)
    print(f"[OpenWebText] Filtered {V} content words from GPT-2 BPE.")

    tid_to_vid = np.full(n_vocab, -1, dtype=np.int32)
    tid_to_vid[kept_tids] = np.arange(V, dtype=np.int32)
    train_vids = tid_to_vid[train_seqs]

    rows_list, cols_list = [], []
    for off in range(1, window + 1):
        a = train_vids[:, :-off].ravel()
        b = train_vids[:, off:].ravel()
        valid = (a >= 0) & (b >= 0)
        rows_list.append(a[valid])
        cols_list.append(b[valid])
        rows_list.append(b[valid])
        cols_list.append(a[valid])

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    cooc = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(V, V)).tocsr()
    cooc.sum_duplicates()

    total = float(cooc.sum())
    row_sum = np.asarray(cooc.sum(axis=1)).ravel().clip(min=1.0)
    col_sum = np.asarray(cooc.sum(axis=0)).ravel().clip(min=1.0)
    cooc_coo = cooc.tocoo()
    pmi = np.log((cooc_coo.data * total) / (row_sum[cooc_coo.row] * col_sum[cooc_coo.col]) + 1e-12)
    keep = pmi > 0.0
    ppmi = sp.csr_matrix(
        (pmi[keep].astype(np.float32), (cooc_coo.row[keep], cooc_coo.col[keep])),
        shape=(V, V),
    )

    print(f"[OpenWebText] Computing rank-{dim + 1} SVD on PPMI ({V}x{V}, nnz={ppmi.nnz})...")
    u, s, _ = spla.svds(ppmi, k=dim + 1)
    order = np.argsort(-s)
    u = u[:, order]
    s = np.maximum(s[order], 1e-9)

    W_np = (u[:, 1:dim + 1] * np.sqrt(s[1:dim + 1])[None, :]).astype(np.float32)
    W_np -= W_np.mean(axis=0, keepdims=True)
    W_norm_np = W_np / (np.linalg.norm(W_np, axis=1, keepdims=True) + 1e-9)

    print("[OpenWebText] Mining bigrams & high-PMI collocations...")
    b_u = train_vids[:, :-1].ravel()
    b_v = train_vids[:, 1:].ravel()
    b_valid = (b_u >= 0) & (b_v >= 0) & (b_u != b_v)
    bigram_cooc = sp.coo_matrix(
        (np.ones(b_valid.sum(), dtype=np.float32), (b_u[b_valid], b_v[b_valid])),
        shape=(V, V),
    ).tocsr()
    bigram_cooc.sum_duplicates()

    bg_total = float(bigram_cooc.sum())
    bg_u_sum = np.asarray(bigram_cooc.sum(axis=1)).ravel().clip(min=1.0)
    bg_v_sum = np.asarray(bigram_cooc.sum(axis=0)).ravel().clip(min=1.0)
    bg_coo = bigram_cooc.tocoo()

    bg_pmi = np.log((bg_coo.data * bg_total) / (bg_u_sum[bg_coo.row] * bg_v_sum[bg_coo.col]) + 1e-12)
    trans_p = bg_coo.data / bg_u_sum[bg_coo.row]

    pair_mask = (bg_coo.data >= 4.0) & (bg_pmi >= 1.0)
    pair_u = bg_coo.row[pair_mask]
    pair_v = bg_coo.col[pair_mask]
    pair_scores = (bg_pmi[pair_mask] * np.log1p(bg_coo.data[pair_mask])).astype(np.float32)

    top_pair_order = np.argsort(-pair_scores)[:n_top_pairs]
    p_u = pair_u[top_pair_order]
    p_v = pair_v[top_pair_order]

    pair_vecs = W_norm_np[p_u] + W_norm_np[p_v]
    pair_vecs = pair_vecs / (np.linalg.norm(pair_vecs, axis=1, keepdims=True) + 1e-9)
    pair_labels = [f"{vocab[u]}_{vocab[v]}" for u, v in zip(p_u, p_v)]

    ppmi_csr = sp.csr_matrix((bg_pmi[pair_mask].astype(np.float32), (pair_u, pair_v)), shape=(V, V))
    trans_csr = sp.csr_matrix((trans_p[pair_mask].astype(np.float32), (pair_u, pair_v)), shape=(V, V))

    return {
        "W_vocab": torch.from_numpy(W_norm_np).to(device=device, dtype=torch.float32),
        "vocab": vocab,
        "X_pairs": torch.from_numpy(pair_vecs).to(device=device, dtype=torch.float32),
        "pair_labels": pair_labels,
        "ppmi_csr": ppmi_csr,
        "trans_csr": trans_csr,
    }


# =====================================================================
# 2. Anisotropic Scaling & Alignment (R in SO(d), D in R^d_+)
# =====================================================================

@torch.no_grad()
def align_clusters_aniso(
    C_src: torch.Tensor,
    C_tgt: torch.Tensor,
    n_restarts: int = 16,
    max_iters: int = 40,
    seed: int = 0,
) -> dict:
    """
    Solves min_{D in R^d_+, R in SO(d), pi} || (A * D) @ R - B_pi ||_F^2
    Alternates:
      1. R = Umeyama_SO(d)(A * D, B_pi)
      2. d_j = <A_{:, j}, (B_pi @ R^T)_{:, j}> / ||A_{:, j}||^2
      3. pi = Hungarian( (A * D) @ R, B )
    """
    K, d = C_src.shape
    dev = C_src.device

    C_src64 = C_src.double()
    C_tgt64 = C_tgt.double()
    mu_src = C_src64.mean(dim=0, keepdim=True)
    mu_tgt = C_tgt64.mean(dim=0, keepdim=True)
    A = C_src64 - mu_src
    B = C_tgt64 - mu_tgt

    b_norm_sq = float(B.pow(2).sum().item()) + 1e-12

    # Initial diagonal scale vector based on marginal variance matching
    d_init = torch.sqrt((B.pow(2).sum(dim=0) + 1e-8) / (A.pow(2).sum(dim=0) + 1e-8))

    _, _, Vh_A = torch.linalg.svd(A * d_init.unsqueeze(0), full_matrices=True)
    _, _, Vh_B = torch.linalg.svd(B, full_matrices=True)
    V_A, V_B = Vh_A.T, Vh_B.T

    gen = torch.Generator(device=dev).manual_seed(seed)
    best = None

    for r_idx in range(n_restarts):
        if r_idx == 0:
            R = V_A @ V_B.T
        elif r_idx < n_restarts - 4:
            signs = torch.where(torch.rand(d, generator=gen, device=dev) > 0.5, 1.0, -1.0).double()
            R = (V_A * signs.unsqueeze(0)) @ V_B.T
        else:
            Q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, device=dev, dtype=torch.float64))
            R = Q

        if torch.linalg.det(R) < 0:
            R = R.clone()
            R[:, -1] *= -1.0

        D = d_init.clone()
        prev_perm = None

        for _ in range(max_iters):
            # Step 1: Hungarian assignment given current D and R
            A_mapped = (A * D.unsqueeze(0)) @ R
            dist2 = torch.cdist(A_mapped, B, p=2.0).square().cpu().numpy()
            _, col_ind = linear_sum_assignment(dist2)
            perm = torch.from_numpy(col_ind).to(device=dev, dtype=torch.long)
            B_perm = B[perm]

            # Step 2: Optimal rotation R in SO(d) given D
            H = (A * D.unsqueeze(0)).T @ B_perm
            U, _, Vh = torch.linalg.svd(H, full_matrices=True)
            det_sign = 1.0 if torch.linalg.det(U @ Vh) >= 0.0 else -1.0
            d_vec = torch.ones(d, device=dev, dtype=torch.float64)
            d_vec[-1] = det_sign
            R = (U * d_vec.unsqueeze(0)) @ Vh

            # Step 3: Optimal diagonal scale D given R
            B_proj = B_perm @ R.T  # (K, d)
            num = (A * B_proj).sum(dim=0)
            den = A.pow(2).sum(dim=0).clamp(min=1e-8)
            D = torch.clamp(num / den, min=1e-4)

            if prev_perm is not None and torch.equal(perm, prev_perm):
                break
            prev_perm = perm

        A_final = (A * D.unsqueeze(0)) @ R
        err_sq = float((A_final - B[prev_perm]).pow(2).sum().item())
        rel_err = math.sqrt(err_sq / b_norm_sq)
        cos_sim = float(F.cosine_similarity(A_final, B[prev_perm], dim=-1).mean().item())

        if best is None or rel_err < best["rel_err"]:
            best = {
                "R": R.float(),
                "D": D.float(),
                "mu_src": mu_src.float(),
                "mu_tgt": mu_tgt.float(),
                "perm": prev_perm,
                "rel_err": rel_err,
                "mean_cos": cos_sim,
                "R64": R,
            }

    # Baseline comparison with a Haar random SO(d) rotation + same D
    Q_rand, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, device=dev, dtype=torch.float64))
    if torch.linalg.det(Q_rand) < 0:
        Q_rand[:, -1] *= -1.0
    A_rand = (A * d_init.unsqueeze(0)) @ Q_rand
    d_rand = torch.cdist(A_rand, B, p=2.0).square().cpu().numpy()
    _, col_rand = linear_sum_assignment(d_rand)
    perm_rand = torch.from_numpy(col_rand).to(device=dev, dtype=torch.long)
    best["rand_rel_err"] = math.sqrt(float((A_rand - B[perm_rand]).pow(2).sum().item()) / b_norm_sq)
    best["rand_mean_cos"] = float(F.cosine_similarity(A_rand, B[perm_rand], dim=-1).mean().item())
    return best


@torch.no_grad()
def apply_aniso_rotor(X: torch.Tensor, align_info: dict) -> torch.Tensor:
    # x_mapped = ((x - mu_src) * D) @ R + mu_tgt
    return ((X - align_info["mu_src"]) * align_info["D"].unsqueeze(0)) @ align_info["R"] + align_info["mu_tgt"]


# =====================================================================
# 3. Decoding Utilities
# =====================================================================

@torch.no_grad()
def csls_scores(Z_query: torch.Tensor, W_target: torch.Tensor, Z_ref_bank: torch.Tensor, csls_k: int = 10):
    w_mu = W_target.mean(dim=0, keepdim=True)
    z_mu = Z_ref_bank.mean(dim=0, keepdim=True)
    W_n = F.normalize(W_target - w_mu, p=2, dim=-1)
    Z_n = F.normalize(Z_query - z_mu, p=2, dim=-1)
    R_n = F.normalize(Z_ref_bank - z_mu, p=2, dim=-1)

    V = W_n.shape[0]
    r_T = torch.empty(V, device=W_n.device, dtype=torch.float32)
    for start in range(0, V, 2048):
        sim_chunk = W_n[start:start + 2048] @ R_n.T
        r_T[start:start + 2048] = torch.topk(sim_chunk, k=csls_k, dim=1).values.mean(dim=1)

    raw_cos = Z_n @ W_n.T
    csls = 2.0 * raw_cos - r_T.unsqueeze(0)
    return csls, raw_cos


@torch.no_grad()
def decode_joint_pmi_pairs(proto_vec, W_vocab, vocab, ppmi_csr, Z_ref_bank, candidate_k=40, top_pairs=3, lam=0.5):
    csls_vec, _ = csls_scores(proto_vec, W_vocab, Z_ref_bank)
    top_u_vals, top_u_ids = torch.topk(csls_vec.squeeze(0), k=candidate_k)
    top_u_ids = top_u_ids.cpu().numpy()
    top_u_vals = top_u_vals.cpu().numpy()

    pairs_scored = []
    for i in range(candidate_k):
        u = top_u_ids[i]
        for j in range(i + 1, candidate_k):
            v = top_u_ids[j]
            pmi_val = ppmi_csr[u, v]
            if pmi_val <= 0.0:
                pmi_val = ppmi_csr[v, u]
            if pmi_val <= 0.0:
                continue
            score = float((top_u_vals[i] + top_u_vals[j]) + lam * pmi_val)
            pairs_scored.append((f"{vocab[u]}_{vocab[v]}", score))

    pairs_scored.sort(key=lambda x: -x[1])
    return pairs_scored[:top_pairs]


@torch.no_grad()
def decode_markov_transition_chain(proto_vec, W_vocab, vocab, trans_csr, Z_ref_bank, beta=0.55):
    csls_vec, _ = csls_scores(proto_vec, W_vocab, Z_ref_bank)
    csls_arr = csls_vec.squeeze(0).cpu().numpy()
    w1_id = int(np.argmax(csls_arr))

    row = trans_csr.getrow(w1_id)
    if row.nnz == 0:
        w2_id = int(np.argsort(-csls_arr)[1])
        return f"{vocab[w1_id]} -> {vocab[w2_id]}"

    cand_w2 = row.indices
    log_trans = np.log(row.data + 1e-12)
    combined = beta * csls_arr[cand_w2] + (1.0 - beta) * (log_trans / 10.0)
    return f"{vocab[w1_id]} -> {vocab[cand_w2[np.argmax(combined)]]}"


# =====================================================================
# 4. Main Experiment & Visualization
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Test 3: Anisotropic Scaled Alignment")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--k", type=int, default=192)
    parser.add_argument("--sub_n", type=int, default=16384)
    parser.add_argument("--polish_steps", type=int, default=5)
    parser.add_argument("--owt_batches", type=int, default=250)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--n_top_pairs", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_png", type=str, default="aniso_alignment_diagnostics.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # 1. Load Raw Datasets
    Z_img_tr, _, Z_img_te, y_img_te, class_names = load_cifar100_raw_pca(args.data_dir, dim=args.dim, device=device)
    owt = load_openwebtext_word_and_pair_spaces(
        n_train_batches=args.owt_batches,
        vocab_size=args.vocab_size,
        n_top_pairs=args.n_top_pairs,
        dim=args.dim,
        device=device,
    )
    X_pairs = owt["X_pairs"]

    # 2. Compute Anisotropic Pre-Scaling Factor (per-axis variance matching)
    std_img = Z_img_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
    std_pair = X_pairs.std(dim=0, keepdim=True).clamp(min=1e-5)
    pre_scale = std_pair / std_img  # (1, 128)

    print(
        f"[Anisotropic Scaling] Applied per-axis scale vector: "
        f"min={pre_scale.min().item():.4f}, median={pre_scale.median().item():.4f}, max={pre_scale.max().item():.4f}"
    )

    X_img_tr = Z_img_tr * pre_scale
    X_img_te = Z_img_te * pre_scale

    print("\n" + "=" * 80)
    print("STAGE: TEST 3 - Anisotropic Scaled Word Pair Probability & Collocations")
    print("=" * 80)

    # 3. K-Means Clustering on Anisotropically Balanced Spaces
    C_img, _, act_img = kmeans_v11(X_img_tr, k=args.k, sub_n=args.sub_n, spherical=False, seed=args.seed, use_graph=True)
    C_img, _ = kmeans_polish(X_img_tr, C_img, steps=args.polish_steps, sub_n=args.sub_n, spherical=False, seed=args.seed, use_graph=True)

    C_pair, _, act_pair = kmeans_v11(X_pairs, k=args.k, sub_n=args.sub_n, spherical=False, seed=args.seed + 1, use_graph=True)
    C_pair, _ = kmeans_polish(X_pairs, C_pair, steps=args.polish_steps, sub_n=args.sub_n, spherical=False, seed=args.seed + 1, use_graph=True)

    print(f"K-Means (k={args.k}): active_img={act_img}/{args.k}, active_pairs={act_pair}/{args.k}")

    # 4. Alternating Anisotropic Procrustes Alignment (D in R^128_+, R in SO(128))
    align = align_clusters_aniso(C_img, C_pair, n_restarts=16, max_iters=40, seed=args.seed)
    R64 = align["R64"]
    D = align["D"]
    ortho_err = float((R64.T @ R64 - torch.eye(R64.shape[0], device=R64.device, dtype=torch.float64)).norm().item())
    det_R = float(torch.linalg.det(R64).item())

    print(
        f"Aniso Rotor     : D_range=[{D.min():.4f}, {D.max():.4f}] (mean={D.mean():.4f}) | "
        f"det(R)={det_R:+.6f} | ||R^TR-I||={ortho_err:.2e}\n"
        f"Cluster Fit     : rel_err={align['rel_err']:.4f} (random: {align['rand_rel_err']:.4f}) | "
        f"matched_cos={align['mean_cos']:.4f} (random: {align['rand_mean_cos']:.4f})"
    )

    # 5. Map Test Images and Measure Occupancy / Purity
    Z_mapped = apply_aniso_rotor(X_img_te, align)
    d2 = torch.cdist(Z_mapped, C_pair, p=2.0).square()
    mapped_c = torch.argmin(d2, dim=1)
    unique_mapped = int(mapped_c.unique().numel())

    correct_maj = sum(
        int(torch.bincount(y_img_te[mapped_c == cid], minlength=len(class_names)).max().item())
        for cid in mapped_c.unique()
    )
    purity = correct_maj / float(len(y_img_te))

    # 6. Collocation Decoding
    protos = torch.stack([Z_mapped[y_img_te == c].mean(dim=0) for c in range(len(class_names))], dim=0)
    csls_pairs, raw_cos_pairs = csls_scores(protos, X_pairs, Z_mapped)
    top1_pairs = [owt["pair_labels"][i] for i in torch.argmax(csls_pairs, dim=1).tolist()]
    unique_top1 = len(set(top1_pairs))

    print(f"CIFAR-100 Map   : occupied_clusters={unique_mapped}/{args.k} | purity={purity:.4f} | unique_top1_pairs={unique_top1}/100")

    print("\n--- TEST 3A: Decoded Word-Pair Collocations (Aniso Rotor -> Nearest Pairs) ---")
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    for cname in SHOW_CLASSES:
        if cname not in name_to_idx:
            continue
        c_idx = name_to_idx[cname]
        _, top_ids = torch.topk(csls_pairs[c_idx], k=4)
        pairs_str = ", ".join(f"{owt['pair_labels'][i]}({raw_cos_pairs[c_idx, i]:.2f})" for i in top_ids.tolist())
        print(f"  {cname:<14} | {pairs_str}")

    print("\n--- TEST 3B: Joint Visual-Linguistic Coherence (Visual CSLS + lambda * PPMI(w1, w2)) ---")
    for cname in SHOW_CLASSES:
        if cname not in name_to_idx:
            continue
        c_idx = name_to_idx[cname]
        top_coherent = decode_joint_pmi_pairs(
            protos[c_idx:c_idx + 1], owt["W_vocab"], owt["vocab"], owt["ppmi_csr"], Z_mapped,
            candidate_k=40, top_pairs=3, lam=0.5,
        )
        coherent_str = ", ".join(f"{p}({s:.2f})" for p, s in top_coherent) if top_coherent else "no valid pairs"
        print(f"  {cname:<14} | {coherent_str}")

    print("\n--- TEST 3C: Image-Conditioned Markov Transition (w1 ~ Image -> w2 ~ P(w2|w1, z)) ---")
    for cname in SHOW_CLASSES:
        if cname not in name_to_idx:
            continue
        c_idx = name_to_idx[cname]
        markov_chain = decode_markov_transition_chain(
            protos[c_idx:c_idx + 1], owt["W_vocab"], owt["vocab"], owt["trans_csr"], Z_mapped, beta=0.55
        )
        print(f"  {cname:<14} | {markov_chain}")

    # =====================================================================
    # 5. Generate Anisotropic Diagnostic Visualization
    # =====================================================================
    print(f"\n[Visualizer] Rendering diagnostic figure: {args.output_png}...")
    perm = align["perm"].cpu().numpy()
    R = align["R"]
    D = align["D"]
    mu_src = align["mu_src"]
    mu_tgt = align["mu_tgt"]

    # Aligned image centroids
    C_img_mapped = ((C_img - mu_src) * D.unsqueeze(0)) @ R + mu_tgt

    # Intrinsic Pairwise Distance Correlation
    D_img = torch.cdist(C_img, C_img, p=2.0).cpu().numpy()
    D_pair = torch.cdist(C_pair, C_pair, p=2.0).cpu().numpy()
    D_pair_matched = D_pair[np.ix_(perm, perm)]

    triu_idx = np.triu_indices(args.k, k=1)
    dist_img_flat = D_img[triu_idx]
    dist_pair_flat = D_pair_matched[triu_idx]
    corr = np.corrcoef(dist_img_flat, dist_pair_flat)[0, 1]

    # Matched Cosine Sim vs Random Haar
    matched_cos = F.cosine_similarity(C_img_mapped - mu_tgt, C_pair[align["perm"]] - mu_tgt, dim=-1).cpu().numpy()

    Q_rand, _ = torch.linalg.qr(torch.randn(args.dim, args.dim, device=device))
    if torch.linalg.det(Q_rand) < 0:
        Q_rand[:, -1] *= -1.0
    rand_mapped = ((C_img - mu_src) * D.unsqueeze(0)) @ Q_rand
    rand_cos = F.cosine_similarity(rand_mapped, C_pair[align["perm"]] - mu_tgt, dim=-1).cpu().numpy()

    # 2D Joint Projection
    stacked = torch.cat([C_pair, C_img_mapped], dim=0)
    mu_stack = stacked.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(stacked - mu_stack, full_matrices=False)
    proj2d = Vh[:2].T

    pts_pair_2d = ((C_pair - mu_stack) @ proj2d).cpu().numpy()
    pts_rot_2d = ((C_img_mapped - mu_stack) @ proj2d).cpu().numpy()

    # Class to Cluster Occupancy
    occupancy = np.zeros((len(SHOW_CLASSES), args.k), dtype=np.int32)
    y_cpu = y_img_te.cpu().numpy()
    c_cpu = mapped_c.cpu().numpy()
    show_indices = [class_names.index(c) for c in SHOW_CLASSES if c in class_names]

    for row_idx, cls_idx in enumerate(show_indices):
        mask = y_cpu == cls_idx
        occupancy[row_idx] = np.bincount(c_cpu[mask], minlength=args.k)

    top_clusters = np.argsort(-occupancy.sum(axis=0))[:30]
    sub_occupancy = occupancy[:, top_clusters]

    fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=150)
    fig.suptitle(
        f"Anisotropic Procrustes Diagnostics (CIFAR-100 PCA vs OpenWebText Pairs in $\\mathbb{{R}}^{{128}}$)\n"
        f"Intrinsic Shape Correlation: r = {corr:.4f} | Mean Matched Cosine: {matched_cos.mean():.4f}",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Pairwise Distance Scatter
    ax_a = axes[0, 0]
    sample_sub = np.random.choice(len(dist_img_flat), size=min(4000, len(dist_img_flat)), replace=False)
    ax_a.scatter(dist_img_flat[sample_sub], dist_pair_flat[sample_sub], alpha=0.25, c="#1f77b4", edgecolors="none", s=18)
    m, b_val = np.polyfit(dist_img_flat, dist_pair_flat, 1)
    x_line = np.linspace(dist_img_flat.min(), dist_img_flat.max(), 100)
    ax_a.plot(x_line, m * x_line + b_val, color="red", linestyle="--", linewidth=2, label=f"Fit (slope={m:.3f}, r={corr:.3f})")
    ax_a.plot(x_line, x_line, color="green", linestyle=":", linewidth=1.5, label="Ideal Isomorphic Line (r=1.0)")
    ax_a.set_title("A. Intrinsic Shape Test: Pairwise Euclidean Distances", fontsize=11)
    ax_a.set_xlabel("Pairwise Distance in Aniso-Scaled CIFAR-100")
    ax_a.set_ylabel("Pairwise Distance in Text Pairs")
    ax_a.legend(loc="upper left")
    ax_a.grid(True, alpha=0.3)

    # Panel B: 2D Projection
    ax_b = axes[0, 1]
    for i in range(args.k):
        j = perm[i]
        ax_b.plot([pts_rot_2d[i, 0], pts_pair_2d[j, 0]], [pts_rot_2d[i, 1], pts_pair_2d[j, 1]], color="gray", alpha=0.35, linewidth=0.8)
    ax_b.scatter(pts_pair_2d[:, 0], pts_pair_2d[:, 1], c="#ff7f0e", marker="o", s=45, label="Target: Text-Pair Centroids ($C_{pair}$)", zorder=3)
    ax_b.scatter(pts_rot_2d[:, 0], pts_rot_2d[:, 1], c="#1f77b4", marker="^", s=45, label="Aniso-Aligned Image Centroids ($A D R$)", zorder=3)
    ax_b.set_title("B. 2D Joint Projection of Centroids & Hungarian Matchings\n(Both clouds now share the exact same scale and footprint)", fontsize=11)
    ax_b.set_xlabel("Principal Dimension 1")
    ax_b.set_ylabel("Principal Dimension 2")
    ax_b.legend(loc="upper right")
    ax_b.grid(True, alpha=0.3)

    # Panel C: Cosine Similarity
    ax_c = axes[1, 0]
    ax_c.hist(matched_cos, bins=25, alpha=0.7, color="#2ca02c", edgecolor="black", label=f"Aniso Rotor (Mean = {matched_cos.mean():.3f})")
    ax_c.hist(rand_cos, bins=25, alpha=0.4, color="#d62728", edgecolor="black", label=f"Random SO(128) (Mean = {rand_cos.mean():.3f})")
    ax_c.axvline(matched_cos.mean(), color="darkgreen", linestyle="--", linewidth=2)
    ax_c.axvline(rand_cos.mean(), color="darkred", linestyle="--", linewidth=2)
    ax_c.set_title("C. Alignment Cosine Distribution vs Random SO(128) Baseline", fontsize=11)
    ax_c.set_xlabel(r"Cosine Similarity $\cos((C_{img} \cdot D) R, \; C_{pair, \pi(i)})$")
    ax_c.set_ylabel("Number of Clusters")
    ax_c.legend(loc="upper left")
    ax_c.grid(True, alpha=0.3)

    # Panel D: Heatmap
    ax_d = axes[1, 1]
    im = ax_d.imshow(sub_occupancy, aspect="auto", cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=ax_d, orientation="vertical", pad=0.02, label="Number of Images")
    ax_d.set_yticks(np.arange(len(show_indices)))
    ax_d.set_yticklabels([SHOW_CLASSES[i] for i in range(len(show_indices))], fontsize=8)
    ax_d.set_xticks(np.arange(len(top_clusters)))
    col_labels = [owt["pair_labels"][top_clusters[i]][:14] for i in range(len(top_clusters))]
    ax_d.set_xticklabels(col_labels, rotation=90, fontsize=7)
    ax_d.set_title("D. CIFAR-100 Class to Text-Pair Cluster Mapping", fontsize=11)
    ax_d.set_xlabel("Assigned Text-Pair Cluster (Top Collocation)")
    ax_d.set_ylabel("CIFAR-100 Visual Class")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(args.output_png)
    print(f"[Visualizer] Diagnostic figure successfully saved to: {args.output_png}")


if __name__ == "__main__":
    main()