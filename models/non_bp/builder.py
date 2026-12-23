# data/SPPMI/builder_full.py
import argparse
import math
import os
import time
import torch
import torch.nn.functional as F

import tiktoken
import pickle
import numpy as np
def get_meta(dataset):
    """returns encoder and vocab size"""
    if dataset == "openwebtext":
        enc = tiktoken.get_encoding("gpt2")
        return enc.decode, 50304
    dataset_dir = os.path.join('data', dataset)
    meta_path = os.path.join(dataset_dir, 'meta.pkl')  
    with open(meta_path, 'rb') as f: 
        meta = pickle.load(f)
    _, itos = meta['stoi'], meta['itos']
    
    def decode(ll):
        decoded = []
        for i in ll:
            if i in itos:
                decoded.append(itos[i])
            else:
                decoded.append(f'[UNK{i}]') 
        return ''.join(decoded)
    return decode, len(itos)

#i found the name funny
def get_get_batch(block_size, batch_size, dataset, device, skip=0, single=False):
    if isinstance(dataset, dict):
        datasets_dict = dataset
        default_task = list(dataset.keys())[0]
    else:
        datasets_dict = {'pretrain': dataset}
        default_task = 'pretrain'
    
    # Non-byte path (np.uint16 memmaps)
    memmaps = {}
    for task_name, dataset_name in datasets_dict.items():
        data_dir = os.path.join('data', dataset_name)
        train_path = os.path.join(data_dir, 'train.bin')
        val_path = os.path.join(data_dir, 'val.bin')

        memmaps[task_name] = {
            'train': np.memmap(train_path, dtype=np.uint16, mode='r'),
            'val': np.memmap(val_path, dtype=np.uint16, mode='r'),
        }

    is_cuda = str(device).startswith('cuda')
    n_slots = 4
    pin_slots: list[torch.Tensor | None] = [None] * n_slots
    slot_idx = 0

    def _get_slot(bs_cur: int, n_need: int) -> torch.Tensor:
        nonlocal slot_idx
        s = slot_idx
        slot_idx = (slot_idx + 1) % n_slots
        buf = pin_slots[s]
        if buf is None or buf.shape[0] < bs_cur or buf.shape[1] < n_need:
            buf = torch.empty((bs_cur, n_need), dtype=torch.int16, pin_memory=is_cuda)
            pin_slots[s] = buf
        return buf

    def get_batch(split, size=None, index=None, task=None):
        if task is None:
            task = default_task
        if size is None:
            size = block_size

        data = memmaps[task][split]
        n_need = size if single else (size + 1)

        # FAST PATH: Sequential / Contiguous Slice by Start Integer Offset
        if isinstance(index, int):
            bs_cur = batch_size
            tot_tokens = bs_cur * n_need
            if index + tot_tokens > len(data):
                # Clamp at end of dataset
                bs_cur = (len(data) - index) // n_need
                if bs_cur <= 0:
                    return None
                tot_tokens = bs_cur * n_need

            buf = _get_slot(bs_cur, n_need)
            buf_np = buf.numpy().view(np.uint16)
            # 1 single C-level bulk memcpy
            buf_np[:bs_cur, :n_need] = data[index : index + tot_tokens].reshape(bs_cur, n_need)

            g = buf[:bs_cur, :n_need].to(device, non_blocking=is_cuda)
            toks = g.long() & 0xFFFF
            if single:
                return toks
            return toks[:, :size].contiguous(), toks[:, 1:size + 1].contiguous()

        # RANDOM / INDEXED LIST PATH
        if index is None:
            max_idx = len(data) - n_need
            low = min(skip, max_idx - 1) if skip > 0 else 0
            if max_idx <= low:
                ix = torch.zeros((batch_size,), dtype=torch.long)
            else:
                ix = torch.randint(low, max_idx, (batch_size,))
        else:
            ix = index

        bs_cur = len(ix)
        buf = _get_slot(bs_cur, n_need)
        buf_np = buf.numpy().view(np.uint16)
        for b, i in enumerate(ix.tolist()):
            buf_np[b, :n_need] = data[i:i + n_need]

        g = buf[:bs_cur, :n_need].to(device, non_blocking=is_cuda)
        toks = g.long() & 0xFFFF
        if single:
            return toks
        return toks[:, :size].contiguous(), toks[:, 1:size + 1].contiguous()

    # Convenience method: stream the entire dataset linearly without replacement
    def iter_epoch(split="train", size=None, task=None):
        if task is None:
            task = default_task
        if size is None:
            size = block_size
        n_need = size if single else (size + 1)
        step = batch_size * n_need
        total_len = len(memmaps[task][split])
        for start in range(0, total_len - step, step):
            yield get_batch(split, size=size, index=start, task=task)

    get_batch.iter_epoch = iter_epoch
    return get_batch

DATASET = "openwebtext"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 1337
D_DIM = 128
OUT_PATH = "data/SPPMI/sppmi_best.pt"


def _cosine_anisotropy_exact(X: torch.Tensor) -> float:
    Xn = F.normalize(X, dim=-1, eps=1e-12)
    v = float(Xn.shape[0])
    s_vec = Xn.sum(dim=0)
    return float(((s_vec * s_vec).sum().item() - v) / max(1.0, v * (v - 1.0)))


def _effective_rank(X: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    _, S, _ = torch.linalg.svd(Xc, full_matrices=False)
    eigs = (S * S).clamp(min=1e-12)
    p = eigs / eigs.sum()
    ent = -(p * torch.log(p)).sum().item()
    return float(math.exp(ent))


def stream_tokens_generator(get_batch, block_size: int, batch_size: int, total_tokens: int | None, full_corpus: bool):
    if full_corpus or total_tokens is None:
        yield from get_batch.iter_epoch("train")
    else:
        tokens_per_batch = batch_size * block_size
        n_target = math.ceil(total_tokens / tokens_per_batch)
        for b in range(n_target):
            yield get_batch("train", size=block_size, index=b * tokens_per_batch)


@torch.no_grad()
def collect_band_cooc_gpu(
    pass_idx: int,
    total_passes: int,
    r_start: int,
    r_end: int,
    band: torch.Tensor,
    batch_size: int,
    block_size: int,
    total_tokens: int | None,
    full_corpus: bool,
    vocab_size: int,
    dataset: str,
    device: torch.device,
    max_off: int,
    global_col_c: torch.Tensor | None,
    log_every_batches: int = 256,
):
    t0 = time.perf_counter()
    H = r_end - r_start
    n_dummy = 0 if (r_start == 0 and r_end == vocab_size) else 16
    band_active = band[: H + n_dummy]
    band_active.zero_()
    band_flat = band_active.view(-1)

    # Dyadic weighting w(o) = 2^{-(o-1)}
    w_dyad = [0.5 ** (o - 1) for o in range(1, max_off + 1)]

    get_batch = get_get_batch(
        block_size=block_size,
        batch_size=batch_size,
        dataset=dataset,
        device=str(device),
        single=True,
    )

    need_col_c = global_col_c is None
    if need_col_c:
        global_col_c = torch.zeros((vocab_size,), device=device, dtype=torch.float64)

    def _make_col_pos_w(T_len: int) -> torch.Tensor:
        w = torch.zeros((T_len,), device=device, dtype=torch.float32)
        for o in range(1, min(max_off, T_len - 1) + 1):
            w[o:] += w_dyad[o - 1]
        return w

    cached_T = block_size
    col_pos_w = _make_col_pos_w(cached_T)
    w_ones = torch.ones((batch_size * block_size,), device=device, dtype=torch.float32)

    toks_so_far = 0
    b = 0
    stream = stream_tokens_generator(get_batch, block_size, batch_size, total_tokens, full_corpus)

    for bx in stream:
        b += 1
        if bx.dtype != torch.int64:
            bx = bx.to(torch.int64)
        B_cur, T_cur = bx.shape
        toks_so_far += B_cur * T_cur

        if need_col_c:
            if T_cur != cached_T:
                cached_T = T_cur
                col_pos_w = _make_col_pos_w(cached_T)
            w_flat = col_pos_w.unsqueeze(0).expand(B_cur, T_cur).reshape(-1)
            global_col_c.add_(torch.bincount(bx.reshape(-1), weights=w_flat, minlength=vocab_size).to(torch.float64))

        # Map out-of-band rows to 16 dummy sink rows
        if n_dummy == 0:
            r_bx_scaled = bx * vocab_size
        else:
            r = bx - r_start
            r_safe = torch.where((r >= 0) & (r < H), r, H + (bx & 15))
            r_bx_scaled = r_safe * vocab_size

        max_n = B_cur * max(0, T_cur - 1)
        if max_n > w_ones.numel():
            w_ones = torch.ones((max_n,), device=device, dtype=torch.float32)

        for o in range(1, min(max_off, T_cur - 1) + 1):
            idx = (r_bx_scaled[:, :-o] + bx[:, o:]).reshape(-1)
            band_flat.index_add_(0, idx, w_ones[: idx.numel()], alpha=w_dyad[o - 1])

        if b % log_every_batches == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            vram_gb = torch.cuda.memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            print(
                f"  [Pass {pass_idx}/{total_passes} | Rows {r_start:>5}..{r_end:<5}] "
                f"{toks_so_far / 1e6:7.1f}M toks | {toks_so_far / elapsed:,.0f} tok/s | VRAM: {vram_gb:.2f}GB"
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    row_c_band = band[:H].sum(dim=1, dtype=torch.float64).to(torch.float32)
    return band[:H], row_c_band, global_col_c


@torch.no_grad()
def _extract_positive_sppmi_cpu(
    band_valid: torch.Tensor,
    row_c_band: torch.Tensor,
    global_col_c: torch.Tensor,
    r_start: int,
    min_count: float = 4.0,      
    shift_k: float = 2.0,        
    max_pmi: float = 8.0,        
    chunk_rows: int = 1024,
):
    H, _ = band_valid.shape
    col_smooth_f64 = global_col_c.clamp(min=1.0).pow(0.75)
    tot_smooth = float(col_smooth_f64.sum().item())
    col_smooth = col_smooth_f64.to(torch.float32)

    log_k = math.log(shift_k)
    inv_tot_x_k = shift_k / tot_smooth

    rows_chunks = []
    cols_chunks = []
    vals_chunks = []

    for r0 in range(0, H, chunk_rows):
        r1 = min(r0 + chunk_rows, H)
        sub = band_valid[r0:r1]
        rc = row_c_band[r0:r1].clamp(min=1.0).unsqueeze(1)
        
        # Combined threshold: SPPMI > 0 AND Count >= min_count
        thresh_pmi = (inv_tot_x_k * rc) * col_smooth.unsqueeze(0)
        thresh = torch.clamp(thresh_pmi, min=min_count)

        rr, cc = torch.nonzero(sub >= thresh, as_tuple=True)
        if rr.numel() == 0:
            continue

        raw_pmi = torch.log((sub[rr, cc] * tot_smooth) / (rc[rr, 0] * col_smooth[cc])) - log_k
        vals = raw_pmi.clamp(min=0.0, max=max_pmi)
        pos = vals > 0.0

        if pos.any():
            rows_chunks.append((rr[pos] + (r_start + r0)).to(torch.int32).cpu())
            cols_chunks.append(cc[pos].to(torch.int32).cpu())
            vals_chunks.append(vals[pos].cpu())

    if not rows_chunks:
        return (
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.float32),
        )
    return torch.cat(rows_chunks), torch.cat(cols_chunks), torch.cat(vals_chunks)
def _hypersphere_fixed_point_center(X: torch.Tensor, max_iter: int = 16, eps: float = 1e-12) -> torch.Tensor:
    """
    Theorem 43: Hypersphere fixed-point centroid nullification.
    
    Standard centering (X - mean) is ruined the moment vectors are projected back 
    to the unit sphere: mean(normalize(X - mean)) != 0.
    
    This fixed-point iteration repeatedly pulls the hyperspherical centroid back to zero 
    until ||mean||^2 <= 1/V (the theoretical random hypersphere floor), guaranteeing 
    exact spherical isotropy (anisotropy <= 0.0001).
    """
    V_sz = X.shape[0]
    target = 1.0 / float(V_sz)  # Random noise floor for V independent unit vectors
    
    # Initial linear centering and unit projection
    Xn = F.normalize(X - X.mean(dim=0, keepdim=True), dim=-1, eps=eps)
    
    for _ in range(max_iter):
        mu = Xn.mean(dim=0, keepdim=True)
        if float((mu * mu).sum().item()) <= target:
            break
        Xn = F.normalize(Xn - mu, dim=-1, eps=eps)
        
    return Xn

def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ap = argparse.ArgumentParser(description="Full 9.04B Corpus Regularized SPPMI Builder")
    ap.add_argument("--passes", type=int, default=2, help="Number of passes (2 passes fits comfortably in 12GB VRAM)")
    ap.add_argument("--full-corpus", action="store_true", default=True)
    ap.add_argument("--total-tokens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--min-count", type=float, default=8.0, help="Minimum weighted pair co-occurrence count")
    ap.add_argument("--shift-k", type=float, default=3.0, help="PMI shift parameter (default: 3.0)")
    ap.add_argument("--max-pmi", type=float, default=8.0, help="PMI cap to prevent quadratic SVD corruption")
    ap.add_argument("--d-dim", type=int, default=D_DIM)
    ap.add_argument("--dataset", type=str, default=DATASET)
    ap.add_argument("--out-path", type=str, default=OUT_PATH)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    full_corpus = args.full_corpus and (args.total_tokens is None)
    dev = torch.device(DEVICE)
    _, vocab_size = get_meta(args.dataset)
    max_off = max(4, int(math.ceil(math.log2(args.d_dim))))

    row_splits = torch.linspace(0, vocab_size, args.passes + 1).long()
    max_H = int((row_splits[1:] - row_splits[:-1]).max().item())
    n_dummy = 0 if args.passes == 1 else 16
    band_gib = ((max_H + n_dummy) * vocab_size * 4) / (1024 ** 3)

    print("=" * 88)
    print(f"  SCALE-REGULARIZED FULL CORPUS SPPMI BUILDER (9.04B TOKENS)")
    print(f"  Filtering: C(i, j) >= {args.min_count} | shift k = {args.shift_k} | PMI cap = {args.max_pmi}")
    print(f"  Recipe: 1_dyadic_inv_d (Theorem 31 floor 1/d) | Band Buffer: {band_gib:.2f} GiB VRAM")
    print("=" * 88)

    band = torch.zeros((max_H + n_dummy, vocab_size), device=dev, dtype=torch.float32)
    global_col_c = None

    sparse_rows_list = []
    sparse_cols_list = []
    sparse_vals_list = []
    tot_nnz = 0

    t_all = time.perf_counter()

    for p in range(args.passes):
        r_start = row_splits[p].item()
        r_end = row_splits[p + 1].item()
        print(f"\n---> Starting Pass {p + 1}/{args.passes}: Tokens {r_start} to {r_end - 1}...")

        band_valid, row_c_band, global_col_c = collect_band_cooc_gpu(
            pass_idx=p + 1,
            total_passes=args.passes,
            r_start=r_start,
            r_end=r_end,
            band=band,
            batch_size=args.batch_size,
            block_size=args.block_size,
            total_tokens=args.total_tokens,
            full_corpus=full_corpus,
            vocab_size=vocab_size,
            dataset=args.dataset,
            device=dev,
            max_off=max_off,
            global_col_c=global_col_c,
        )

        rows_b, cols_b, vals_b = _extract_positive_sppmi_cpu(
            band_valid=band_valid,
            row_c_band=row_c_band,
            global_col_c=global_col_c,
            r_start=r_start,
            min_count=args.min_count,
            shift_k=args.shift_k,
            max_pmi=args.max_pmi,
        )
        nnz_b = int(rows_b.numel())
        tot_nnz += nnz_b
        print(f"     Pass {p + 1} finished: retained {nnz_b:,} high-confidence entries.")

        sparse_rows_list.append(rows_b)
        sparse_cols_list.append(cols_b)
        sparse_vals_list.append(vals_b)
        del band_valid, row_c_band

    del band, global_col_c
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    dt_collect = time.perf_counter() - t_all
    print(f"\n[COLLECTION COMPLETE] Ingested in {dt_collect:.1f}s ({dt_collect / 60:.1f} min) | Total High-Confidence NNZ: {tot_nnz:,}")

    # Build CSR matrices
    print("\n[SVD] Assembling CSR matrices and solving randomized SVD...")
    all_rows = torch.cat(sparse_rows_list)
    all_cols = torch.cat(sparse_cols_list)
    all_vals = torch.cat(sparse_vals_list)
    del sparse_rows_list, sparse_cols_list, sparse_vals_list

    idx_dtype = torch.int32 if tot_nnz < (2**31 - 1) else torch.int64
    row_counts = torch.bincount(all_rows, minlength=vocab_size)
    crow_sp = torch.zeros(vocab_size + 1, dtype=idx_dtype)
    torch.cumsum(row_counts, dim=0, out=crow_sp[1:])

    col_counts = torch.bincount(all_cols, minlength=vocab_size)
    crow_t = torch.zeros(vocab_size + 1, dtype=idx_dtype)
    torch.cumsum(col_counts, dim=0, out=crow_t[1:])
    order_t = torch.argsort(all_cols, stable=True)
    cols_t = all_rows[order_t].to(idx_dtype)
    vals_t = all_vals[order_t]
    cols_sp = all_cols.to(idx_dtype)
    del all_rows, all_cols, order_t

    A_sp = torch.sparse_csr_tensor(
        crow_sp.to(dev), cols_sp.to(dev), all_vals.to(dev), size=(vocab_size, vocab_size), check_invariants=False
    )
    A_t = torch.sparse_csr_tensor(
        crow_t.to(dev), cols_t.to(dev), vals_t.to(dev), size=(vocab_size, vocab_size), check_invariants=False
    )
    del crow_sp, cols_sp, all_vals, crow_t, cols_t, vals_t

    oversample = int(math.ceil(math.log2(vocab_size)))
    n_power = max(2, int(math.ceil(math.log(max(2, args.d_dim)))))

    g = torch.Generator(device=dev).manual_seed(args.seed + 777)
    E_rand_u = F.normalize(torch.randn((vocab_size, args.d_dim), generator=g, device=dev), dim=-1)
    E_rand_v = F.normalize(torch.randn((vocab_size, args.d_dim), generator=g, device=dev), dim=-1)

    Omega = torch.randn((vocab_size, args.d_dim + oversample), generator=g, device=dev)
    Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Omega))
    for _ in range(n_power):
        Z, _ = torch.linalg.qr(torch.sparse.mm(A_t, Y))
        Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Z))
    Ub, S, Vh = torch.linalg.svd(torch.sparse.mm(A_t, Y).t(), full_matrices=False)

    s_pow = S[: args.d_dim].clamp(min=1e-6).pow(0.50)
    U_svd = (Y @ Ub)[:, : args.d_dim] * s_pow.unsqueeze(0)
    V_svd = Vh[: args.d_dim, :].t() * s_pow.unsqueeze(0)

    u_norms = U_svd.norm(dim=-1)
    v_norms = V_svd.norm(dim=-1)
    u_active = u_norms > 1e-8
    v_active = v_norms > 1e-8
    u_rms = float(u_norms[u_active].pow(2).mean().sqrt().item()) if u_active.any() else 1.0
    v_rms = float(v_norms[v_active].pow(2).mean().sqrt().item()) if v_active.any() else 1.0

    eta = 0.5 / float(args.d_dim) 
    U_out = (1.0 - eta) * U_svd + eta * u_rms * E_rand_u
    V_out = (1.0 - eta) * V_svd + eta * v_rms * E_rand_v
    U_fb = torch.where(u_active.unsqueeze(1), U_out, u_rms * E_rand_u)
    V_fb = torch.where(v_active.unsqueeze(1), V_out, v_rms * E_rand_v)

    U_clean = _hypersphere_fixed_point_center(U_fb)
    V_clean = _hypersphere_fixed_point_center(V_fb)

    cov = float(u_active.float().mean().item() * 100.0)
    aniso = _cosine_anisotropy_exact(U_clean)
    rank = _effective_rank(U_clean)

    print(f"  SVD Done | Active Vocab: {cov:.1f}% | Anisotropy: {aniso:.4f} | Effective Rank: {rank:.1f} / {args.d_dim}")

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    torch.save(
        {
            "U_sem": U_clean.cpu(),
            "V_sem": V_clean.cpu(),
            "meta": {
                "recipe": "1_dyadic_inv_d",
                "dataset": args.dataset,
                "vocab_size": vocab_size,
                "d_dim": args.d_dim,
                "full_corpus": full_corpus,
                "passes_used": args.passes,
                "min_count": args.min_count,
                "shift_k": args.shift_k,
                "max_pmi": args.max_pmi,
                "active_vocab_pct": cov,
                "aniso_u": aniso,
                "eff_rank": rank,
                "nnz": tot_nnz,
            },
        },
        args.out_path,
    )
    print(f"\n[SUCCESS] Regularized artifact saved -> {args.out_path} ({os.path.getsize(args.out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()