import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kmeans_v11,
    warmup_kmeans_graphs,
    warmup_polish_graphs,
)


def _principal_axis_order(sub: torch.Tensor) -> torch.Tensor:
    centered = sub - sub.mean(dim=0, keepdim=True)
    v = torch.randn(sub.shape[1], device=sub.device, dtype=sub.dtype)
    v = v / (torch.linalg.norm(v) + 1e-9)
    for _ in range(3):
        z = centered @ v
        v = centered.T @ z
        v = v / (torch.linalg.norm(v) + 1e-9)
    return torch.argsort(centered @ v)


def _split_into_m_leaves(
    W: torch.Tensor, idxs: torch.Tensor, m_leaves: int, out: list
):
    if m_leaves <= 1:
        out.append(idxs)
        return
    n = idxs.shape[0]
    if n <= 1:
        out.append(idxs)
        for _ in range(m_leaves - 1):
            out.append(idxs.new_empty(0))
        return
    m_left = m_leaves // 2
    m_right = m_leaves - m_left
    order = _principal_axis_order(W[idxs])
    half = (n * m_left) // m_leaves
    _split_into_m_leaves(W, idxs[order[:half]], m_left, out)
    _split_into_m_leaves(W, idxs[order[half:]], m_right, out)


@torch.no_grad()
def build_v11_tree_buckets(
    W: torch.Tensor,
    depth: int,
    k_coarse: int = 32,
    slack: float = 1.10,
    sub_n: int = 16384,
    cluster_algo: str = "kmeans_poinc",
    polish_steps: int = 3,
    robust_cap_q: float | None = 0.95,
):
    V, _ = W.shape
    M = 1 << depth
    k_c = min(k_coarse, max(2, M // 2))
    S_bucket = math.ceil(slack * V / M)
    eff_sub_n = min(sub_n, V)
    use_g = W.device.type == "cuda"

    if cluster_algo == "kmeans_poinc":
        C_coarse, coarse_assign, _ = kmeans_v11(
            W,
            k=k_c,
            sub_n=eff_sub_n,
            metric="poincare",
            polish_steps=polish_steps,
            return_assign=True,
            half_x=True,
            use_graph=use_g,
        )
    elif cluster_algo == "kmeans_sph":
        C_coarse, coarse_assign, _ = kmeans_v11(
            W,
            k=k_c,
            sub_n=eff_sub_n,
            metric="spherical",
            polish_steps=polish_steps,
            return_assign=True,
            half_x=True,
            use_graph=use_g,
        )
    else:
        raise ValueError(f"Unknown zipf_cluster_algo: {cluster_algo}")

    k_actual = C_coarse.shape[0]
    counts = torch.bincount(coarse_assign, minlength=k_actual).cpu().tolist()

    while True:
        m_alloc = [math.ceil(c / S_bucket) if c > 0 else 0 for c in counts]
        if sum(m_alloc) <= M:
            break
        S_bucket = math.ceil(S_bucket * 1.05)

    rem = M - sum(m_alloc)
    while rem > 0:
        best_c = max(
            (c for c in range(k_actual) if counts[c] > 0),
            key=lambda c: counts[c] / m_alloc[c],
        )
        m_alloc[best_c] += 1
        rem -= 1

    buckets = []
    for c in range(k_actual):
        if m_alloc[c] == 0:
            continue
        idxs = (coarse_assign == c).nonzero(as_tuple=True)[0]
        _split_into_m_leaves(W, idxs, m_alloc[c], buckets)

    leaf_tokens = torch.zeros((M, S_bucket), device=W.device, dtype=torch.long)
    leaf_valid = torch.zeros((M, S_bucket), device=W.device, dtype=torch.bool)
    for leaf_id, idxs in enumerate(buckets):
        cnt = idxs.shape[0]
        if cnt > 0:
            leaf_tokens[leaf_id, :cnt] = idxs
            leaf_valid[leaf_id, :cnt] = True
    return leaf_tokens, leaf_valid


def _agg_cluster_scores(
    coarse_scores: torch.Tensor, tau: float, agg_mode: str
) -> torch.Tensor:
    probs = F.softmax(coarse_scores / tau, dim=-1)
    if agg_mode == "amax":
        return probs.amax(dim=1)
    elif agg_mode == "sum":
        return probs.sum(dim=1)
    elif agg_mode == "csum":
        return probs.clamp(max=0.25).sum(dim=1)
    raise ValueError(f"Unknown zipf_agg_mode: {agg_mode}")


def _route_is_worep_impl(
    h_chunks,
    lc_f,
    heavy_idx,
    leaf_tokens,
    leaf_valid,
    leaf_counts,
    M: int,
    P: int,
    K_tail: int,
    agg_mode: str,
    tau_q: float,
    eps_unif: float,
):
    C = h_chunks.shape[0]
    U = M - P
    dev = h_chunks.device

    coarse_scores = torch.matmul(h_chunks, lc_f.T)
    route_scores = _agg_cluster_scores(coarse_scores, 1.0, agg_mode)
    sorted_clusters = torch.argsort(route_scores, dim=-1, descending=True)
    routed_c, unrouted_c = sorted_clusters[:, :P], sorted_clusters[:, P:]

    routed_idx = leaf_tokens[routed_c].reshape(C, -1)
    routed_valid = leaf_valid[routed_c].reshape(C, -1)

    q_scores_all = _agg_cluster_scores(coarse_scores, tau_q, "amax")
    unrouted_scores = torch.gather(q_scores_all, 1, unrouted_c)
    u_counts = leaf_counts[unrouted_c].float()
    active_u = u_counts > 0.0
    u_raw = torch.where(active_u, unrouted_scores.clamp(min=1e-9), 0.0)
    u_prob = u_raw / u_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    u_unif = active_u.float() / active_u.float().sum(
        dim=-1, keepdim=True
    ).clamp(min=1.0)
    q = (1.0 - eps_unif) * u_prob + eps_unif * u_unif

    # 3-pass water-filling: cap E[k_u] <= u_counts and spill surplus to runner-up clusters
    cap = u_counts / float(K_tail)
    for _ in range(3):
        over = (q - cap).clamp(min=0.0)
        q = torch.minimum(q, cap)
        rem_cap = (cap - q).clamp(min=0.0)
        rem_sum = rem_cap.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        q = q + over.sum(dim=-1, keepdim=True) * (rem_cap / rem_sum)

    cdf = torch.cumsum(q, dim=-1)
    cdf = cdf / cdf[:, -1:].clamp(min=1e-12)
    u_draw = torch.rand((C, K_tail), device=dev)
    rand_u = torch.searchsorted(cdf, u_draw, right=True).clamp(max=U - 1)

    sorted_u, _ = torch.sort(rand_u, dim=1)
    ones_f = torch.ones((C, K_tail), dtype=torch.float32, device=dev)
    k_u = (
        torch.zeros((C, U), dtype=torch.float32, device=dev)
        .scatter_add_(1, sorted_u, ones_f)
        .long()
    )
    prefix = torch.cumsum(k_u, dim=1) - k_u
    pos_in_sorted = torch.arange(
        K_tail, dtype=torch.long, device=dev
    ).unsqueeze(0)
    occ = pos_in_sorted - torch.gather(prefix, 1, sorted_u)

    chosen_u = torch.gather(unrouted_c, 1, sorted_u)
    chosen_q = torch.gather(q, 1, sorted_u).clamp(min=1e-9)
    chosen_k = torch.gather(k_u, 1, sorted_u)
    chosen_cnt = leaf_counts[chosen_u]

    u_shift = torch.floor(torch.rand((C, U), device=dev) * u_counts).long()
    chosen_shift = torch.gather(u_shift, 1, sorted_u)
    denom_u = torch.minimum(chosen_k, chosen_cnt).clamp(min=1)
    offset = (occ * chosen_cnt) // denom_u
    rand_s = (chosen_shift + offset) % chosen_cnt.clamp(min=1)

    tail_idx = leaf_tokens[chosen_u, rand_s]
    tail_valid = (
        (chosen_cnt > 0) & (occ < chosen_cnt) & leaf_valid[chosen_u, rand_s]
    )
    tail_weights = torch.where(
        chosen_cnt > 0,
        torch.maximum(chosen_k, chosen_cnt).float()
        / (chosen_q * float(K_tail)),
        0.0,
    )

    heavy_exp = heavy_idx.unsqueeze(0).expand(C, -1)
    heavy_v = torch.ones_like(heavy_exp, dtype=torch.bool)
    bank_indices = torch.cat([heavy_exp, routed_idx, tail_idx], dim=1)
    bank_valids = torch.cat([heavy_v, routed_valid, tail_valid], dim=1)
    return bank_indices, bank_valids, tail_weights


def _fwd_chunk_impl(
    h_c: torch.Tensor,
    t_c: torch.Tensor,
    centroids: torch.Tensor,
    bank_idx: torch.Tensor,
    bank_valid: torch.Tensor,
    tail_weights_c: torch.Tensor,
    exact_cut: int,
):
    sub_c = centroids[bank_idx].float()
    pos_c = centroids[t_c].float()

    bank_logits = h_c @ sub_c.T
    pos_score = (h_c * pos_c).sum(dim=-1, keepdim=True)

    is_target = bank_idx.unsqueeze(0) == t_c.unsqueeze(1)
    active_mask = (~is_target) & bank_valid.unsqueeze(0)
    masked_logits = bank_logits.masked_fill(~active_mask, -1e9)

    overall_max = torch.maximum(
        pos_score, masked_logits.max(dim=1, keepdim=True).values
    )
    pos_exp = torch.exp(pos_score - overall_max)
    exact_exp = (
        torch.exp(masked_logits[:, :exact_cut] - overall_max)
        * active_mask[:, :exact_cut]
    ).sum(dim=1, keepdim=True)
    tail_exp = (
        torch.exp(masked_logits[:, exact_cut:] - overall_max)
        * active_mask[:, exact_cut:]
        * tail_weights_c.unsqueeze(0)
    ).sum(dim=1, keepdim=True)

    lse = overall_max + torch.log(pos_exp + exact_exp + tail_exp)
    loss_sum = (-pos_score + lse).sum()
    return loss_sum, lse.squeeze(1)


def _bwd_chunk_impl(
    h_c: torch.Tensor,
    t_c: torch.Tensor,
    centroids: torch.Tensor,
    bank_idx: torch.Tensor,
    bank_valid: torch.Tensor,
    tail_weights_c: torch.Tensor,
    lse_c: torch.Tensor,
    scale_loss: torch.Tensor,
    exact_cut: int,
):
    sub_c = centroids[bank_idx].float()
    pos_c = centroids[t_c].float()

    bank_logits = h_c @ sub_c.T
    pos_score = (h_c * pos_c).sum(dim=-1, keepdim=True)
    lse_col = lse_c.unsqueeze(1)

    p_pos = torch.exp(pos_score - lse_col)
    d_pos_score = scale_loss * (p_pos - 1.0)

    is_target = bank_idx.unsqueeze(0) == t_c.unsqueeze(1)
    active_mask = (~is_target) & bank_valid.unsqueeze(0)

    masked_logits = torch.where(active_mask, bank_logits, lse_col - 100.0)
    p_bank = torch.where(active_mask, torch.exp(masked_logits - lse_col), 0.0)

    col_scale = torch.cat(
        [scale_loss.expand(exact_cut), scale_loss * tail_weights_c], dim=0
    ).unsqueeze(0)
    d_bank_logits = p_bank * col_scale

    d_h_c = d_pos_score * pos_c + d_bank_logits @ sub_c
    d_pos_c = d_pos_score * h_c
    d_sub_c = d_bank_logits.T @ h_c
    return d_h_c, d_pos_c, d_sub_c


_ROUTE_FN = _route_is_worep_impl
_FWD_CHUNK_FN = _fwd_chunk_impl
_BWD_CHUNK_FN = _bwd_chunk_impl


def configure_zipf_kernels(enable_compile: bool):
    global _ROUTE_FN, _FWD_CHUNK_FN, _BWD_CHUNK_FN
    if enable_compile:
        _ROUTE_FN = torch.compile(_route_is_worep_impl)
        _FWD_CHUNK_FN = torch.compile(_fwd_chunk_impl)
        _BWD_CHUNK_FN = torch.compile(_bwd_chunk_impl)
    else:
        _ROUTE_FN = _route_is_worep_impl
        _FWD_CHUNK_FN = _fwd_chunk_impl
        _BWD_CHUNK_FN = _bwd_chunk_impl


class ZipfRoutedLossFn(torch.autograd.Function):
    @staticmethod
    @torch._dynamo.disable(recursive=False)
    def forward(
        ctx,
        h_flat: torch.Tensor,
        targets: torch.Tensor,
        centroids: torch.Tensor,
        heavy_idx: torch.Tensor,
        leaf_tokens: torch.Tensor,
        leaf_valid: torch.Tensor,
        leaf_counts: torch.Tensor,
        leaf_centroids: torch.Tensor,
        M: int,
        P: int,
        S_bucket: int,
        K_tail: int,
        chunk_sz: int,
        agg_mode: str,
        tau_q: float,
        eps_unif: float,
    ) -> torch.Tensor:
        N = h_flat.shape[0]
        K_heavy = heavy_idx.shape[0]
        exact_cut = K_heavy + P * S_bucket

        with torch.no_grad():
            if N % chunk_sz == 0:
                num_chunks = N // chunk_sz
                bank_indices, bank_valids, tail_weights = _ROUTE_FN(
                    h_flat.view(num_chunks, chunk_sz, -1).float(),
                    leaf_centroids.float(),
                    heavy_idx,
                    leaf_tokens,
                    leaf_valid,
                    leaf_counts,
                    M,
                    P,
                    K_tail,
                    agg_mode,
                    tau_q,
                    eps_unif,
                )
            else:
                n_full = N // chunk_sz
                b_l, v_l, w_l = [], [], []
                if n_full > 0:
                    bi, bv, tw = _ROUTE_FN(
                        h_flat[: n_full * chunk_sz]
                        .view(n_full, chunk_sz, -1)
                        .float(),
                        leaf_centroids.float(),
                        heavy_idx,
                        leaf_tokens,
                        leaf_valid,
                        leaf_counts,
                        M,
                        P,
                        K_tail,
                        agg_mode,
                        tau_q,
                        eps_unif,
                    )
                    b_l.append(bi)
                    v_l.append(bv)
                    w_l.append(tw)
                bi_r, bv_r, tw_r = _route_is_worep_impl(
                    h_flat[n_full * chunk_sz :].unsqueeze(0).float(),
                    leaf_centroids.float(),
                    heavy_idx,
                    leaf_tokens,
                    leaf_valid,
                    leaf_counts,
                    M,
                    P,
                    K_tail,
                    agg_mode,
                    tau_q,
                    eps_unif,
                )
                b_l.append(bi_r)
                v_l.append(bv_r)
                w_l.append(tw_r)
                bank_indices = torch.cat(b_l, dim=0)
                bank_valids = torch.cat(v_l, dim=0)
                tail_weights = torch.cat(w_l, dim=0)

            lse_all = torch.empty((N,), dtype=torch.float32, device=h_flat.device)
            tot_loss = h_flat.new_zeros((), dtype=torch.float32)

            for c_idx, i in enumerate(range(0, N, chunk_sz)):
                h_c = h_flat[i : i + chunk_sz].float()
                t_c = targets[i : i + chunk_sz]
                loss_sum, lse_c = _FWD_CHUNK_FN(
                    h_c,
                    t_c,
                    centroids,
                    bank_indices[c_idx],
                    bank_valids[c_idx],
                    tail_weights[c_idx],
                    exact_cut,
                )
                tot_loss = tot_loss + loss_sum
                lse_all[i : i + chunk_sz].copy_(lse_c)

        ctx.save_for_backward(
            h_flat,
            targets,
            centroids,
            bank_indices,
            bank_valids,
            tail_weights,
            lse_all,
        )
        ctx.chunk_sz = chunk_sz
        ctx.exact_cut = exact_cut
        return tot_loss / float(N)

    @staticmethod
    @torch._dynamo.disable(recursive=False)
    def backward(ctx, grad_out: torch.Tensor):
        (
            h_flat,
            targets,
            centroids,
            bank_indices,
            bank_valids,
            tail_weights,
            lse_all,
        ) = ctx.saved_tensors
        chunk_sz = ctx.chunk_sz
        exact_cut = ctx.exact_cut
        N = h_flat.shape[0]

        scale_loss = grad_out.float() / float(N)
        grad_h = torch.empty_like(h_flat) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(centroids) if ctx.needs_input_grad[2] else None

        for c_idx, i in enumerate(range(0, N, chunk_sz)):
            h_c = h_flat[i : i + chunk_sz].float()
            t_c = targets[i : i + chunk_sz]
            lse_c = lse_all[i : i + chunk_sz]
            b_idx = bank_indices[c_idx]

            d_h_c, d_pos_c, d_sub_c = _BWD_CHUNK_FN(
                h_c,
                t_c,
                centroids,
                b_idx,
                bank_valids[c_idx],
                tail_weights[c_idx],
                lse_c,
                scale_loss,
                exact_cut,
            )
            if grad_h is not None:
                grad_h[i : i + chunk_sz] = d_h_c.to(grad_h.dtype)
            if grad_w is not None:
                grad_w.index_add_(0, t_c, d_pos_c.to(grad_w.dtype))
                grad_w.index_add_(0, b_idx, d_sub_c.to(grad_w.dtype))

        return (
            grad_h,
            None,
            grad_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class ZipfRoutedHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        k_bank: int = 8192,
        k_heavy: int = 1024,
        tree_depth: int = 10,
        v11_k_coarse: int = 256,
        v11_slack: float = 1.10,
        v11_sub_n: int = 16384,
        zipf_cluster_algo: str = "kmeans_poinc",
        zipf_agg_mode: str = "sum",
        zipf_tau_q: float = 0.5,
        zipf_eps_unif: float = 0.08,
        route_chunk_size: int = 512,
        polish_steps: int = 3,
        robust_cap_q: float | None = 0.95,
        device=None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.k_bank = k_bank
        self.v11_k_coarse = v11_k_coarse
        self.v11_slack = v11_slack
        self.v11_sub_n = v11_sub_n
        self.zipf_cluster_algo = zipf_cluster_algo
        self.zipf_agg_mode = zipf_agg_mode
        self.zipf_tau_q = zipf_tau_q
        self.zipf_eps_unif = zipf_eps_unif
        self.route_chunk_size = route_chunk_size
        self.polish_steps = polish_steps
        self.robust_cap_q = robust_cap_q

        self.K_heavy = min(k_heavy, max(0, vocab_size - k_bank))
        V_tail = max(1, vocab_size - self.K_heavy)
        self.depth = tree_depth if V_tail > 2048 else 4
        self.M = 1 << self.depth
        S_bucket = math.ceil(v11_slack * V_tail / self.M)

        self.register_buffer(
            "token_freq",
            torch.zeros(vocab_size, dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "heavy_idx",
            torch.arange(self.K_heavy, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "leaf_tokens",
            torch.zeros((self.M, S_bucket), dtype=torch.long, device=device),
        )
        self.register_buffer(
            "leaf_valid",
            torch.zeros((self.M, S_bucket), dtype=torch.bool, device=device),
        )
        self.register_buffer(
            "leaf_counts",
            torch.zeros((self.M,), dtype=torch.long, device=device),
        )
        self.register_buffer(
            "leaf_centroids",
            torch.zeros((self.M, n_embd), dtype=torch.float32, device=device),
        )
        self._update_budget(S_bucket)

    @classmethod
    def from_config(cls, config, device=None) -> "ZipfRoutedHead":
        return cls(
            vocab_size=config.vocab_size,
            n_embd=config.n_embd,
            k_bank=config.k_bank,
            k_heavy=config.k_heavy,
            tree_depth=config.tree_depth,
            v11_k_coarse=config.v11_k_coarse,
            v11_slack=config.v11_slack,
            v11_sub_n=config.v11_sub_n,
            zipf_cluster_algo=config.zipf_cluster_algo,
            zipf_agg_mode=config.zipf_agg_mode,
            zipf_tau_q=config.zipf_tau_q,
            zipf_eps_unif=config.zipf_eps_unif,
            route_chunk_size=config.route_chunk_size,
            polish_steps=config.polish_steps,
            robust_cap_q=config.robust_cap_q,
            device=device,
        )

    def _update_budget(self, S_bucket: int):
        self.S_bucket = S_bucket
        K_rem = max(1, self.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // self.S_bucket)
        self.P = min(
            self.M - 1, max(1, min((2 * K_rem) // (3 * self.S_bucket), max_p))
        )
        self.K_routed = self.P * self.S_bucket
        self.K_tail = max(1, self.k_bank - self.K_heavy - self.K_routed)

    @torch.no_grad()
    def track_targets(self, targets: torch.Tensor):
        counts = torch.bincount(
            targets.reshape(-1), minlength=self.token_freq.shape[0]
        ).float()
        self.token_freq.mul_(0.98).add_(counts)

    @torch.no_grad()
    def refresh_leaf_centroids(self, weight: torch.Tensor):
        lcnt = self.leaf_valid.sum(dim=1).long()
        self.leaf_counts.copy_(lcnt)
        leaf_embs = weight[self.leaf_tokens] * self.leaf_valid.unsqueeze(-1).to(
            weight.dtype
        )
        denom = lcnt.unsqueeze(1).clamp(min=1).to(weight.dtype)
        self.leaf_centroids.copy_((leaf_embs.sum(dim=1) / denom).float())

    @torch.no_grad()
    def refresh_vocab_tree(self, weight: torch.Tensor):
        freq_order = torch.argsort(self.token_freq, descending=True)
        heavy, tail_vocab = (
            freq_order[: self.K_heavy],
            freq_order[self.K_heavy :],
        )
        lt, lv = build_v11_tree_buckets(
            weight[tail_vocab],
            self.depth,
            k_coarse=self.v11_k_coarse,
            slack=self.v11_slack,
            sub_n=self.v11_sub_n,
            cluster_algo=self.zipf_cluster_algo,
            polish_steps=self.polish_steps,
            robust_cap_q=self.robust_cap_q,
        )
        if lt.shape != self.leaf_tokens.shape:
            self.leaf_tokens = torch.zeros_like(lt)
            self.leaf_valid = torch.zeros_like(lv)
            self._update_budget(lt.shape[1])
        self.heavy_idx.copy_(heavy)
        self.leaf_tokens.copy_(tail_vocab[lt])
        self.leaf_valid.copy_(lv)
        self.refresh_leaf_centroids(weight)

    @torch._dynamo.disable(recursive=False)
    def forward(
        self, h_flat: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return ZipfRoutedLossFn.apply(
            h_flat,
            targets,
            weight,
            self.heavy_idx,
            self.leaf_tokens,
            self.leaf_valid,
            self.leaf_counts,
            self.leaf_centroids,
            self.M,
            self.P,
            self.S_bucket,
            self.K_tail,
            self.route_chunk_size,
            self.zipf_agg_mode,
            self.zipf_tau_q,
            self.zipf_eps_unif,
        )


def warmup_zipf_graphs(configs, device: str = "cuda"):
    if device != "cuda":
        return
    zipf_specs = []
    for cfg in configs:
        if "zipf" not in cfg.loss_mode:
            continue
        k_heavy = min(cfg.k_heavy, max(0, cfg.vocab_size - cfg.k_bank))
        v_tail = max(1, cfg.vocab_size - k_heavy)
        depth = cfg.tree_depth if v_tail > 2048 else 4
        M = 1 << depth
        k_c = min(cfg.v11_k_coarse, max(2, M // 2))
        eff_n = min(cfg.v11_sub_n, v_tail)
        metric = (
            "poincare"
            if cfg.zipf_cluster_algo == "kmeans_poinc"
            else "spherical"
        )
        zipf_specs.append(((k_c, cfg.n_embd), eff_n, metric, cfg.polish_steps))

    for dim, eff_n, metric, p_steps in set(zipf_specs):
        warmup_kmeans_graphs(
            [dim],
            sub_n=eff_n,
            metric=metric,
            half_x=True,
            device=device,
        )
        warmup_polish_graphs(
            [dim],
            sub_n=eff_n,
            steps=p_steps,
            metric=metric,
            half_x=True,
            device=device,
        )