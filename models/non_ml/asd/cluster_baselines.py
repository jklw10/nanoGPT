# cluster_baselines.py
"""
Shared metrics, baseline clustering algorithms, and bipartite unscramblers
for benchmark comparison against Triton clustering engines.
"""
from __future__ import annotations
import math
import time
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

# =====================================================================
# 1. Validation Metrics
# =====================================================================

@torch.no_grad()
def adjusted_rand_index(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    _, yt = torch.unique(y_true, return_inverse=True)
    _, yp = torch.unique(y_pred, return_inverse=True)
    kt = int(yt.max().item()) + 1
    kp = int(yp.max().item()) + 1
    C = torch.bincount(yt * kp + yp, minlength=kt * kp).view(kt, kp).double()
    comb2 = lambda x: x * (x - 1.0) * 0.5
    sum_c = comb2(C).sum().item()
    sum_a = comb2(C.sum(dim=1)).sum().item()
    sum_b = comb2(C.sum(dim=0)).sum().item()
    tot = comb2(C.sum()).item()
    if tot <= 0.0:
        return 1.0
    expected = (sum_a * sum_b) / tot
    denom = 0.5 * (sum_a + sum_b) - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_c - expected) < 1e-12 else 0.0
    return float((sum_c - expected) / denom)


@torch.no_grad()
def normalized_mutual_info(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    _, yt = torch.unique(y_true, return_inverse=True)
    _, yp = torch.unique(y_pred, return_inverse=True)
    kt = int(yt.max().item()) + 1
    kp = int(yp.max().item()) + 1
    C = torch.bincount(yt * kp + yp, minlength=kt * kp).view(kt, kp).double()
    n = C.sum().clamp(min=1.0)
    p_ij = C / n
    p_i = p_ij.sum(dim=1, keepdim=True)
    p_j = p_ij.sum(dim=0, keepdim=True)
    nz = p_ij > 0
    mi = (p_ij[nz] * torch.log(p_ij[nz] / (p_i * p_j)[nz])).sum().item()
    h_t = -(p_i[p_i > 0] * torch.log(p_i[p_i > 0])).sum().item()
    h_p = -(p_j[p_j > 0] * torch.log(p_j[p_j > 0])).sum().item()
    denom = 0.5 * (h_t + h_p)
    return float(mi / denom) if denom > 1e-12 else 1.0


@torch.no_grad()
def diag_gmm_nll(X: torch.Tensor, M: torch.Tensor, V_diag: torch.Tensor, weights: torch.Tensor) -> float:
    n, d = X.shape
    M_f = M.float()
    V_f = V_diag.float().clamp(min=1e-5)
    inv_v = 1.0 / V_f
    mu_inv_v_T = (M_f * inv_v).T.contiguous()
    inv_v_T = inv_v.T.contiguous()
    log_det = torch.log(V_f).sum(dim=1)
    log_pi = torch.log(weights.float().clamp(min=1e-9))
    const = -0.5 * (d * math.log(2.0 * math.pi) + log_det + (M_f * M_f * inv_v).sum(dim=1)) + log_pi

    total_ll = 0.0
    chunk = 8192
    for s in range(0, n, chunk):
        Xc = X[s : s + chunk].float()
        lp = torch.addmm(const, Xc, mu_inv_v_T)
        lp.addmm_(Xc * Xc, inv_v_T, beta=1.0, alpha=-0.5)
        total_ll += torch.logsumexp(lp, dim=1).sum().item()
    return float(-total_ll / n)


@torch.no_grad()
def compute_token_overlap(
    X_sub: torch.Tensor,
    C_ref: torch.Tensor,
    C_cand: torch.Tensor,
    spherical_ref: bool = False,
    spherical_cand: bool = False,
) -> float:
    Xs_r = F.normalize(X_sub.float(), p=2, dim=-1) if spherical_ref else X_sub.float()
    Cr = F.normalize(C_ref.float(), p=2, dim=-1) if spherical_ref else C_ref.float()
    if spherical_ref:
        a_ref = torch.argmax(Xs_r @ Cr.T, dim=1)
    else:
        cr_half = 0.5 * (Cr * Cr).sum(dim=1)
        a_ref = torch.argmax(torch.addmm(-cr_half, Xs_r, Cr.T), dim=1)

    Xs_c = F.normalize(X_sub.float(), p=2, dim=-1) if spherical_cand else X_sub.float()
    Cc = F.normalize(C_cand.float(), p=2, dim=-1) if spherical_cand else C_cand.float()
    if spherical_cand:
        a_cand = torch.argmax(Xs_c @ Cc.T, dim=1)
    else:
        cc_half = 0.5 * (Cc * Cc).sum(dim=1)
        a_cand = torch.argmax(torch.addmm(-cc_half, Xs_c, Cc.T), dim=1)

    return float((a_ref == a_cand).float().mean().item()) * 100.0


@torch.no_grad()
def evaluate_quantization(X: torch.Tensor, C: torch.Tensor, spherical: bool = False) -> float:
    chunk_size = 65536
    total_sq = 0.0
    C_f = F.normalize(C.float(), p=2, dim=-1) if spherical else C.float()
    c_half = 0.5 * (C_f * C_f).sum(dim=1)
    n = X.shape[0]
    for i in range(0, n, chunk_size):
        chunk = F.normalize(X[i : i + chunk_size].float(), p=2, dim=-1) if spherical else X[i : i + chunk_size].float()
        scores = torch.addmm(-c_half, chunk, C_f.T)
        best = torch.max(scores, dim=1).values
        x_sq = (chunk * chunk).sum(dim=1)
        total_sq += torch.clamp(x_sq - 2.0 * best, min=0.0).sum().item()
    return total_sq / n


@torch.no_grad()
def assign_euclidean(X: torch.Tensor, C: torch.Tensor, spherical: bool = False) -> torch.Tensor:
    n = X.shape[0]
    C_f = F.normalize(C.float(), p=2, dim=-1) if spherical else C.float()
    c_half = None if spherical else 0.5 * (C_f * C_f).sum(dim=1)
    out = torch.empty(n, device=X.device, dtype=torch.int64)
    for i in range(0, n, 32768):
        Xc = F.normalize(X[i : i + 32768].float(), p=2, dim=-1) if spherical else X[i : i + 32768].float()
        scores = torch.mm(Xc, C_f.T) if spherical else torch.addmm(-c_half, Xc, C_f.T)
        out[i : i + 32768] = torch.argmax(scores, dim=1)
    return out


# =====================================================================
# 2. Hungarian & Greedy Centroid Matchers
# =====================================================================

@torch.no_grad()
def unscramble_hungarian_cosine(C_old: torch.Tensor, C_new: torch.Tensor) -> tuple[torch.Tensor, float]:
    t0 = time.perf_counter()
    sim = (F.normalize(C_old.float(), dim=-1) @ F.normalize(C_new.float(), dim=-1).T).cpu().numpy()
    _, col_ind = linear_sum_assignment(-sim)
    cost_ms = (time.perf_counter() - t0) * 1000.0
    perm = torch.tensor(col_ind, device=C_new.device, dtype=torch.long)
    return C_new[perm], cost_ms


@torch.no_grad()
def unscramble_greedy_bipartite(C_old: torch.Tensor, C_new: torch.Tensor) -> tuple[torch.Tensor, float]:
    t0 = time.perf_counter()
    M = C_old.shape[0]
    sim = (F.normalize(C_old.float(), dim=-1) @ F.normalize(C_new.float(), dim=-1).T).cpu().tolist()
    pairs = sorted(((sim[i][j], i, j) for i in range(M) for j in range(M)), reverse=True)
    used_r, used_c = set(), set()
    perm = [0] * M
    for _, i, j in pairs:
        if i not in used_r and j not in used_c:
            perm[i] = j
            used_r.add(i)
            used_c.add(j)
            if len(used_r) == M:
                break
    cost_ms = (time.perf_counter() - t0) * 1000.0
    perm_t = torch.tensor(perm, device=C_new.device, dtype=torch.long)
    return C_new[perm_t], cost_ms


# =====================================================================
# 3. Baseline Fitters
# =====================================================================

@torch.no_grad()
def kmeans_pp_init(X: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    n = X.shape[0]
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    sub_n = min(n, 16384)
    Xw = X[torch.randperm(n, generator=gen, device=dev)[:sub_n]].float() if sub_n < n else X.float()
    x_sq = (Xw * Xw).sum(dim=1)

    idx0 = int(torch.randint(0, sub_n, (1,), generator=gen, device=dev).item())
    centers = [Xw[idx0 : idx0 + 1]]
    min_d2 = (x_sq + x_sq[idx0] - 2.0 * (Xw @ centers[0].T).squeeze(1)).clamp(min=0.0)

    for _ in range(1, k):
        probs = min_d2.clamp(min=1e-12)
        nxt = int(torch.multinomial(probs, 1, generator=gen).item())
        c_new = Xw[nxt : nxt + 1]
        centers.append(c_new)
        c_sq = float((c_new * c_new).sum().item())
        d2_new = (x_sq + c_sq - 2.0 * (Xw @ c_new.T).squeeze(1)).clamp(min=0.0)
        min_d2 = torch.minimum(min_d2, d2_new)

    return torch.cat(centers, dim=0).to(X.dtype)


@torch.no_grad()
def run_lloyd_cublas(X: torch.Tensor, k: int, iters: int = 10, init_C: torch.Tensor | None = None) -> torch.Tensor:
    n, _ = X.shape
    C = init_C.clone() if init_C is not None else X[torch.randint(0, n, (k,), device=X.device)].clone()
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
def run_original_emeans(X: torch.Tensor, k: int, epochs: float = 1.0, init_C: torch.Tensor | None = None) -> torch.Tensor:
    n, d = X.shape
    dev = X.device
    B = 0.035 * (k ** 0.13) * (n ** 0.88) * (epochs ** 0.81)
    B = max(k * 2, min(int(round(B)), n))
    B = min(((B + 127) // 128) * 128, n)

    a0 = min(max(float(0.824 * (k ** -0.46) * (B ** 0.90) * (n ** -0.45) * (epochs ** -0.11)), 0.01), 1.0)
    n_batches = max(1, int((n * epochs) // B))

    C = init_C.clone() if init_C is not None else X[torch.randperm(n, device=dev)[:k]].clone()
    N_stat = torch.full((k, 1), 1e-10, device=dev, dtype=torch.float32)
    S = C.to(torch.float32) * 1e-10

    fac = torch.ones(d, device=dev, dtype=torch.float32)
    fac[::2] += 1.0 / 1024.0
    fac[1::2] -= 1.0 / 1024.0

    for step in range(n_batches):
        progress = float(step) / float(n_batches)
        alpha = a0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
        B_X = X[torch.randint(0, n, (B,), device=dev)]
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

    return run_lloyd_cublas(X, k, iters=1, init_C=C)


@torch.no_grad()
def run_diag_gmm_em(
    X: torch.Tensor,
    k: int,
    max_iters: int = 25,
    tol: float = 1e-4,
    var_floor: float = 1e-4,
    sub_n: int | None = 24576,
    init_M: torch.Tensor | None = None,
    init_V: torch.Tensor | None = None,
    init_w: torch.Tensor | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    n, d = X.shape
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    eff_n = n if sub_n is None else min(n, sub_n)
    Xw = X[torch.randperm(n, generator=gen, device=dev)[:eff_n]].float() if eff_n < n else X.float()

    if init_M is None:
        M = kmeans_pp_init(Xw, k, seed=seed).float()
        M = run_lloyd_cublas(Xw, k, iters=3, init_C=M)
    else:
        M = init_M.float().clone()

    if init_V is None:
        a0 = assign_euclidean(Xw, M)
        V = torch.empty((k, d), device=dev, dtype=torch.float32)
        global_var = Xw.var(dim=0, unbiased=False).clamp(min=var_floor)
        pi = torch.empty(k, device=dev, dtype=torch.float32)
        for j in range(k):
            mask = a0 == j
            cnt = int(mask.sum().item())
            if cnt >= 2:
                V[j] = Xw[mask].var(dim=0, unbiased=False).clamp(min=var_floor)
                pi[j] = cnt / eff_n
            else:
                V[j] = global_var
                pi[j] = 1.0 / k
        pi = pi / pi.sum().clamp(min=1e-9)
    else:
        V = init_V.float().clamp(min=var_floor).clone()
        pi = (init_w.float() if init_w is not None else torch.full((k,), 1.0 / k, device=dev)).clone()
        pi = pi / pi.sum().clamp(min=1e-9)

    Xw2 = Xw * Xw
    prev_ll = -1e30
    chunk = 8192

    for _ in range(max_iters):
        inv_v = 1.0 / V.clamp(min=var_floor)
        mu_inv_v_T = (M * inv_v).T.contiguous()
        inv_v_T = inv_v.T.contiguous()
        log_det = torch.log(V.clamp(min=var_floor)).sum(dim=1)
        log_pi = torch.log(pi.clamp(min=1e-9))
        const = -0.5 * (d * math.log(2.0 * math.pi) + log_det + (M * M * inv_v).sum(dim=1)) + log_pi

        nk = torch.zeros(k, device=dev, dtype=torch.float32)
        sum_x = torch.zeros((k, d), device=dev, dtype=torch.float32)
        sum_x2 = torch.zeros((k, d), device=dev, dtype=torch.float32)
        total_ll = 0.0

        for s in range(0, eff_n, chunk):
            e = min(eff_n, s + chunk)
            Xc = Xw[s:e]
            Xc2 = Xw2[s:e]
            lp = torch.addmm(const, Xc, mu_inv_v_T)
            lp.addmm_(Xc2, inv_v_T, beta=1.0, alpha=-0.5)
            lse = torch.logsumexp(lp, dim=1, keepdim=True)
            total_ll += float(lse.sum().item())
            resp = torch.exp(lp - lse)

            nk += resp.sum(dim=0)
            sum_x += resp.T @ Xc
            sum_x2 += resp.T @ Xc2

        alive = nk > 1.0
        nk_safe = nk.clamp(min=1e-6).unsqueeze(1)
        M_new = sum_x / nk_safe
        V_new = (sum_x2 / nk_safe - M_new * M_new).clamp(min=var_floor)
        M = torch.where(alive.unsqueeze(1), M_new, M)
        V = torch.where(alive.unsqueeze(1), V_new, V)
        pi = (nk / eff_n).clamp(min=1e-6)
        pi = pi / pi.sum()

        if abs(total_ll - prev_ll) / max(1.0, abs(prev_ll)) < tol:
            break
        prev_ll = total_ll

    num_params = k * (2 * d + 1) - 1
    bic = -2.0 * total_ll + num_params * math.log(eff_n)
    
    # Predict assignments across full dataset
    assign_full = assign_euclidean(X, M)
    return M.to(X.dtype), V.to(X.dtype), pi, assign_full, float(bic)


@torch.no_grad()
def run_diag_gmm_bic(
    X: torch.Tensor,
    k_candidates: list[int],
    max_iters: int = 20,
    sub_n: int = 24576,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    best = None
    best_bic = float("inf")
    for k in k_candidates:
        M, V, pi, assign, bic = run_diag_gmm_em(X, k=k, max_iters=max_iters, sub_n=sub_n, seed=seed)
        if bic < best_bic:
            best_bic = bic
            best = (M, V, pi, assign, k)
    return best


@torch.no_grad()
def _local_2means_split(Xc: torch.Tensor, steps: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nc, _ = Xc.shape
    mu = Xc.mean(dim=0, keepdim=True)
    Z = Xc - mu
    v = torch.randn(Xc.shape[1], device=Xc.device, dtype=torch.float32)
    v = v / v.norm().clamp(min=1e-9)
    for _ in range(4):
        v = Z.T @ (Z @ v)
        nrm = v.norm()
        if nrm > 1e-8:
            v = v / nrm
    proj = Z @ v
    std_p = proj.std().clamp(min=1e-6)
    c1 = mu.squeeze(0) - 0.5 * std_p * v
    c2 = mu.squeeze(0) + 0.5 * std_p * v
    C2 = torch.stack([c1, c2], dim=0)

    for _ in range(steps):
        d2 = torch.cdist(Xc, C2).square()
        lbl = torch.argmin(d2, dim=1)
        n0 = int((lbl == 0).sum().item())
        n1 = nc - n0
        if n0 == 0 or n1 == 0:
            break
        C2[0] = Xc[lbl == 0].mean(dim=0)
        C2[1] = Xc[lbl == 1].mean(dim=0)
    lbl = torch.argmin(torch.cdist(Xc, C2).square(), dim=1)
    return C2[0], C2[1], lbl


@torch.no_grad()
def run_xmeans_bic(
    X: torch.Tensor,
    k_max: int = 64,
    sub_n: int = 16384,
    min_pts: int = 12,
    seed: int = 0,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    n, d = X.shape
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    eff_n = min(n, sub_n)
    Xw = X[torch.randperm(n, generator=gen, device=dev)[:eff_n]].float() if eff_n < n else X.float()

    C = Xw.mean(dim=0, keepdim=True)
    for _ in range(k_max):
        m = C.shape[0]
        if m >= k_max:
            break
        C = run_lloyd_cublas(Xw, m, iters=5, init_C=C)
        assign = assign_euclidean(Xw, C)

        candidates: list[tuple[float, int, torch.Tensor, torch.Tensor]] = []
        keep_centers: list[torch.Tensor] = []

        for j in range(m):
            Xc = Xw[assign == j]
            nc = Xc.shape[0]
            if nc < min_pts:
                continue
            keep_centers.append(Xc.mean(dim=0))
            if nc < 2 * min_pts:
                continue

            mu_p = keep_centers[-1]
            sse1 = float((Xc - mu_p).square().sum().item())
            var1 = max(sse1 / (d * max(1, nc - 1)), 1e-8)
            ll1 = -0.5 * nc * math.log(2.0 * math.pi) - 0.5 * nc * d * math.log(var1) - 0.5 * d * (nc - 1)
            bic1 = ll1 - 0.5 * (d + 1) * math.log(nc)

            cL, cR, lbl = _local_2means_split(Xc, steps=5)
            nL = int((lbl == 0).sum().item())
            nR = nc - nL
            if nL < min_pts or nR < min_pts:
                continue

            sse2 = float((Xc[lbl == 0] - cL).square().sum().item() + (Xc[lbl == 1] - cR).square().sum().item())
            var2 = max(sse2 / (d * max(1, nc - 2)), 1e-8)
            ll2 = (
                nL * math.log(nL / nc) + nR * math.log(nR / nc)
                - 0.5 * nc * math.log(2.0 * math.pi)
                - 0.5 * nc * d * math.log(var2)
                - 0.5 * d * (nc - 2)
            )
            bic2 = ll2 - 0.5 * (2 * d + 2) * math.log(nc)

            gain = bic2 - bic1
            if gain > 0.0:
                candidates.append((gain, len(keep_centers) - 1, cL, cR))

        if not candidates:
            if keep_centers:
                C = torch.stack(keep_centers, dim=0)
            break

        candidates.sort(key=lambda t: t[0], reverse=True)
        budget = k_max - len(keep_centers)
        chosen = candidates[:budget]
        replace_map = {idx_k: (cL, cR) for _, idx_k, cL, cR in chosen}

        new_C = []
        for idx_k, c_old in enumerate(keep_centers):
            if idx_k in replace_map:
                cL, cR = replace_map[idx_k]
                new_C.extend([cL, cR])
            else:
                new_C.append(c_old)
        C = torch.stack(new_C, dim=0)

    C = run_lloyd_cublas(Xw, C.shape[0], iters=8, init_C=C)
    assign_full = assign_euclidean(X, C)
    return C.to(X.dtype), int(C.shape[0]), assign_full


@torch.no_grad()
def run_gmeans(
    X: torch.Tensor,
    k_max: int = 64,
    sub_n: int = 16384,
    min_pts: int = 12,
    ad_crit: float = 1.8692,
    seed: int = 0,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    n, _ = X.shape
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    eff_n = min(n, sub_n)
    Xw = X[torch.randperm(n, generator=gen, device=dev)[:eff_n]].float() if eff_n < n else X.float()

    C = Xw.mean(dim=0, keepdim=True)
    for _ in range(k_max):
        m = C.shape[0]
        if m >= k_max:
            break
        C = run_lloyd_cublas(Xw, m, iters=5, init_C=C)
        assign = assign_euclidean(Xw, C)

        candidates: list[tuple[float, int, torch.Tensor, torch.Tensor]] = []
        keep_centers: list[torch.Tensor] = []

        for j in range(m):
            Xc = Xw[assign == j]
            nc = Xc.shape[0]
            if nc < min_pts:
                continue
            keep_centers.append(Xc.mean(dim=0))
            if nc < 2 * min_pts:
                continue

            cL, cR, lbl = _local_2means_split(Xc, steps=5)
            nL = int((lbl == 0).sum().item())
            nR = nc - nL
            if nL < min_pts or nR < min_pts:
                continue

            axis = cR - cL
            axis = axis / axis.norm().clamp(min=1e-9)
            z = Xc @ axis
            z = (z - z.mean()) / z.std(unbiased=True).clamp(min=1e-9)
            z_sorted, _ = torch.sort(z)
            u = (0.5 * (1.0 + torch.erf(z_sorted / math.sqrt(2.0)))).clamp(1e-7, 1.0 - 1e-7)
            idx_i = 2.0 * torch.arange(1, nc + 1, device=dev, dtype=torch.float32) - 1.0
            a2 = -nc - float((idx_i * (torch.log(u) + torch.log(1.0 - u.flip(0)))).mean().item())
            a2_star = a2 * (1.0 + 4.0 / nc - 25.0 / (nc * nc))

            if a2_star > ad_crit:
                candidates.append((a2_star, len(keep_centers) - 1, cL, cR))

        if not candidates:
            if keep_centers:
                C = torch.stack(keep_centers, dim=0)
            break

        candidates.sort(key=lambda t: t[0], reverse=True)
        budget = k_max - len(keep_centers)
        chosen = candidates[:budget]
        replace_map = {idx_k: (cL, cR) for _, idx_k, cL, cR in chosen}

        new_C = []
        for idx_k, c_old in enumerate(keep_centers):
            if idx_k in replace_map:
                cL, cR = replace_map[idx_k]
                new_C.extend([cL, cR])
            else:
                new_C.append(c_old)
        C = torch.stack(new_C, dim=0)

    C = run_lloyd_cublas(Xw, C.shape[0], iters=8, init_C=C)
    assign_full = assign_euclidean(X, C)
    return C.to(X.dtype), int(C.shape[0]), assign_full


@torch.no_grad()
def run_silhouette_sweep(
    X: torch.Tensor,
    k_candidates: list[int],
    sub_n: int = 16384,
    eval_n: int = 3072,
    seed: int = 0,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    n = X.shape[0]
    dev = X.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    eff_n = min(n, sub_n)
    Xw = X[torch.randperm(n, generator=gen, device=dev)[:eff_n]].float() if eff_n < n else X.float()
    ev_n = min(eff_n, eval_n)
    X_ev = Xw[:ev_n]
    D_mat = torch.cdist(X_ev, X_ev)

    best_sil = -2.0
    best_C = None
    best_k = k_candidates[0]

    for k in k_candidates:
        if k < 2 or k >= ev_n:
            continue
        init_C = kmeans_pp_init(Xw, k, seed=seed)
        C = run_lloyd_cublas(Xw, k, iters=12, init_C=init_C)
        lbl = assign_euclidean(X_ev, C)
        M_oh = F.one_hot(lbl, num_classes=k).float()
        cnts = M_oh.sum(dim=0)
        dist_sum = D_mat @ M_oh
        a_i = dist_sum[torch.arange(ev_n, device=dev), lbl] / (cnts[lbl] - 1.0).clamp(min=1.0)
        mean_other = dist_sum / cnts.clamp(min=1.0).unsqueeze(0)
        invalid_c = F.one_hot(lbl, num_classes=k).bool() | (cnts == 0).unsqueeze(0)
        mean_other = mean_other.masked_fill(invalid_c, 1e30)
        b_i = mean_other.min(dim=1).values
        sil_i = (b_i - a_i) / torch.maximum(a_i, b_i).clamp(min=1e-9)
        sil_i = torch.where(cnts[lbl] > 1.0, sil_i, torch.zeros_like(sil_i))
        score = float(sil_i.mean().item())
        if score > best_sil:
            best_sil = score
            best_C = C
            best_k = k

    assign_full = assign_euclidean(X, best_C)
    return best_C.to(X.dtype), int(best_k), assign_full