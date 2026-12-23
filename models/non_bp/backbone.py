# models/non_bp/backbone.py
from dataclasses import dataclass
from functools import partial
import math
import os
import time
import torch
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kvars_fit,
    kvars_reproject_step,
    triton_reproject_engine_step,
)
from models.non_bp.archelpers import (
    ARC_SCALES,
    BOOST_ROUND_SPECS,
    ArcConeSuite,
    BoostSuite,
    ResidualGlobalNLHead,
    ResidualPosTanBank,
    VocabTargetBasis,
    _arc_ds_base,
    _arc_states_full,
    _build_views_from_states,
    _estimate_h_bar,
    _expected_u_from_h,
    _fast_nfeat_eval,
    _newton_calib_features,
    _relu_rff_phi,
    _shift_zeros,
    _smooth_softsign,
    extract_multi_views,
)
import parts.utils as utils


def _maybe_compile(fn, enabled: bool):
    if not enabled:
        return fn
    try:
        return torch.compile(fn, mode="default")
    except Exception:
        return fn


def _fmt_eta(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


VIEW_KEYS: tuple[str, ...] = (
    "e_0", "v_0", "u_0", "s_arc", "g_arc",
    "h0_prev", "h_0", "h_1", "h_2", "h_3",
    "T_0", "T_1", "T_2", "N_1", "N_2",
    "B_pt", "B_tn", "B_et",
    "hs0_prev", "hs_0", "hs_1", "hs_2",
    "Ts_0", "Ts_1", "Bs_pt",
)


def _build_views_flat(
    e_0: torch.Tensor,
    v_0: torch.Tensor,
    u_0: torch.Tensor,
    h0_prev: torch.Tensor,
    h_0: torch.Tensor,
    h_1: torch.Tensor,
    h_2: torch.Tensor,
    h_3: torch.Tensor,
    hs0_prev: torch.Tensor,
    hs_0: torch.Tensor,
    hs_1: torch.Tensor,
    hs_2: torch.Tensor,
    s_arc: torch.Tensor,
    ds_v: torch.Tensor,
    ds_geo_v: torch.Tensor,
    ds_ema_v: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    views = _build_views_from_states(
        e_0, v_0, u_0, h0_prev,
        [h_0, h_1, h_2, h_3],
        hs0_prev, [hs_0, hs_1, hs_2],
        s_arc, ds_v, ds_geo_v, ds_ema_v,
    )
    return tuple(views[k].reshape(-1, views[k].shape[-1]) for k in VIEW_KEYS)


def _extract_views_tidx_pure(
    E_base: torch.Tensor,
    U_sem: torch.Tensor,
    E_val_dmh: torch.Tensor,
    bx: torch.Tensor,
    uni_p: torch.Tensor,
    t_idx: torch.Tensor,
    t_prev_idx: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    e_0_full = E_base[bx]
    u_0_full = F.normalize(U_sem[bx].float(), dim=-1)
    _, T, dr = e_0_full.shape
    dev = e_0_full.device
    ds, ds_geo = _arc_ds_base(e_0_full, bx, uni_p)

    s_c = torch.cumsum(ds, dim=1)
    j_idx = torch.arange(T, device=dev)
    D_sub = (s_c[:, t_idx].unsqueeze(2) - s_c.unsqueeze(1)).clamp(min=0.0)
    m_sub = (j_idx.unsqueeze(0) <= t_idx.unsqueeze(1)).unsqueeze(0)
    D_prev = (s_c[:, t_prev_idx].unsqueeze(2) - s_c.unsqueeze(1)).clamp(min=0.0)
    m_prev = (j_idx.unsqueeze(0) <= t_prev_idx.unsqueeze(1)).unsqueeze(0)

    def _arc_w(D_mat: torch.Tensor, mask: torch.Tensor, a: float) -> torch.Tensor:
        return torch.exp((-a * D_mat).masked_fill(~mask, -1e4)) * (1.0 - torch.exp(-a * ds)).unsqueeze(1)

    W_c = _arc_w(D_sub, m_sub, 0.4)
    ds_ema_v = torch.bmm(W_c.bfloat16(), ds.unsqueeze(-1).bfloat16()).float().squeeze(-1)

    e_bf = e_0_full.bfloat16()
    eu_bf = torch.cat([e_bf, u_0_full.bfloat16()], dim=-1)
    h_list = []
    hs_list = []
    for m_i, l_sc in enumerate(ARC_SCALES):
        W = _arc_w(D_sub, m_sub, 1.0 / l_sc)
        if m_i < 3:
            eu_m = torch.bmm(W.bfloat16(), eu_bf).float()
            h_list.append(F.normalize(eu_m[..., :dr], dim=-1))
            hs_list.append(F.normalize(eu_m[..., dr:], dim=-1))
        else:
            h_list.append(F.normalize(torch.bmm(W.bfloat16(), e_bf).float(), dim=-1))

    W0p = _arc_w(D_prev, m_prev, 1.0 / ARC_SCALES[0])
    prev_mask = (t_idx > 0).view(1, -1, 1).float()
    eu_prev = torch.bmm(W0p.bfloat16(), eu_bf).float()
    h0_prev = F.normalize(eu_prev[..., :dr], dim=-1) * prev_mask
    hs0_prev = F.normalize(eu_prev[..., dr:], dim=-1) * prev_mask

    views = _build_views_from_states(
        e_0_full[:, t_idx],
        F.normalize(E_val_dmh[bx[:, t_idx]].float(), dim=-1),
        u_0_full[:, t_idx],
        h0_prev,
        h_list,
        hs0_prev,
        hs_list,
        s_c[:, t_idx].unsqueeze(-1),
        ds[:, t_idx],
        ds_geo[:, t_idx],
        ds_ema_v,
    )
    return tuple(views[k].reshape(-1, views[k].shape[-1]) for k in VIEW_KEYS)


def _make_head_feat_fns(name: str, compile_it: bool):
    full_fn = ArcConeSuite.INPUT_FNS[name]
    nolin_fn = ArcConeSuite.NOLIN_INPUT_FNS[name]

    def _obs_nolin(v_tuple, W_cone_bf, bias_f, tau: float):
        vf = {k: v_tuple[i] for i, k in enumerate(VIEW_KEYS)}
        x_cone, x_tan = nolin_fn(vf)
        xb = x_cone.bfloat16()
        sc = (torch.cat([xb, xb.square()], dim=1) @ W_cone_bf.T).float() + bias_f.unsqueeze(0)
        tv, idx_k = torch.topk(sc, k=4, dim=-1)
        w_k = F.softmax(tau * tv, dim=-1)
        return x_tan.bfloat16(), w_k, idx_k

    def _obs_nl_only(v_tuple, W_nl_bf):
        vf = {k: v_tuple[i] for i, k in enumerate(VIEW_KEYS)}
        _, _, x_lin = full_fn(vf)
        return _relu_rff_phi(x_lin, W_nl_bf, as_bf16=True, use_triton=not compile_it)

    return _maybe_compile(_obs_nolin, compile_it), _maybe_compile(_obs_nl_only, compile_it)


@dataclass(frozen=True)
class NonBPConfig:
    dataset: str = "openwebtext"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 1337
    batch_size: int = 64
    block_size: int = 512
    vocab_size: int = 50304
    always_byte: bool = False

    d_rand: int = 128
    sppmi_cache_path: str = "data/SPPMI/sppmi_best.pt"
    sppmi_batches: int = 512
    nonbp_ring_tokens: int = 65536

    k_flow: int = 384
    k_hub: int = 16

    max_iters: int = 2500
    reproj_interval: int | None = None
    ring_init_trigger: int | None = None
    v11_sub_n: int = 16384
    kvars_sub_n: int = 32768

    dmh_heads: int = 32
    dmh_decay: float | None = None
    dmh_bi_heads: int = 64
    dmh_bi_decay: float | None = None
    dmh_scale: float | None = None

    use_arc_cones: bool = True
    use_boost: bool = True
    arc_embed_dim: int = 1024
    arc_fit_steps: int | None = None
    arc_fit_stride: int = 2
    arc_cov_every: int | None = None
    arc_nl_every: int = 1
    arc_nl_stride: int = 1

    boost_fit_steps: int | None = None
    boost_fit_bs: int = 32
    boost_stride: int = 2
    boost_d_out: int = 192
    boost_k_base: int = 1024
    boost_rounds: int = 3

    train_bf16: bool = True
    compile_train: bool = True


_SPIRAL_FREQ_CACHE: dict[tuple[int, torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SPIRAL_CACHE: dict[tuple[int, int, torch.device, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_CAUSAL_EXP_CACHE: dict[tuple[int, float, bool, torch.device, torch.dtype], torch.Tensor] = {}


def _get_spiral_freqs(n_pairs: int, device: torch.device, block_size: int = 512):
    key = (n_pairs, device, block_size)
    cached = _SPIRAL_FREQ_CACHE.get(key)
    if cached is None:
        T_ref = float(max(4, block_size))
        u = torch.linspace(0.0, 1.0, n_pairs, device=device, dtype=torch.float32) if n_pairs > 1 else torch.zeros((1,), device=device)
        u2 = u * u
        alphas = math.log(2.0) * torch.pow(T_ref, -0.5 * u2)
        omega_max = 0.75 * math.pi
        omega_min = (2.0 * math.pi) / T_ref
        omegas = omega_max * torch.pow(torch.tensor(omega_min / omega_max, device=device, dtype=torch.float32), u2)
        env = torch.exp(-alphas)
        cached = (alphas, omegas, (env * torch.cos(omegas)).unsqueeze(0), (env * torch.sin(omegas)).unsqueeze(0))
        _SPIRAL_FREQ_CACHE[key] = cached
    return cached


def _get_spiral_mats(
    T: int, n_pairs: int, device: torch.device, block_size: int = 512, dtype: torch.dtype = torch.float16
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (T, n_pairs, device, block_size, dtype)
    cached = _SPIRAL_CACHE.get(key)
    if cached is not None:
        return cached
    if dtype != torch.float16 and T <= block_size:
        C_h, S_h = _get_spiral_mats(max(T, block_size), n_pairs, device, block_size=block_size, dtype=torch.float16)
        res = (C_h[:, :T, :T].to(dtype).contiguous(), S_h[:, :T, :T].to(dtype).contiguous())
    else:
        alphas, omegas, _, _ = _get_spiral_freqs(n_pairs, device, block_size=block_size)
        idx = torch.arange(T, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        d_pos = diff.clamp(min=0).float()
        env = torch.exp(-alphas[:, None, None] * d_pos[None, :, :]) * (diff >= 0).float()[None, :, :]
        ang = omegas[:, None, None] * d_pos[None, :, :]
        res = ((env * torch.cos(ang)).to(dtype).contiguous(), (env * torch.sin(ang)).to(dtype).contiguous())
    _SPIRAL_CACHE[key] = res
    return res


def _get_causal_exp_mat(
    T: int, gamma: float, strict: bool, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    key = (T, gamma, strict, device, dtype)
    mat = _CAUSAL_EXP_CACHE.get(key)
    if mat is None:
        if dtype != torch.float32:
            mat = _get_causal_exp_mat(max(T, 512), gamma, strict, device, torch.float32)[:T, :T].to(dtype).contiguous()
        else:
            idx = torch.arange(T, device=device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            mask = (diff > 0) if strict else (diff >= 0)
            mat = torch.where(mask, gamma ** diff.clamp(min=0).float(), 0.0).contiguous()
        _CAUSAL_EXP_CACHE[key] = mat
    return mat


def _krein_score(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    split = (A.shape[-1] * 3) // 4
    return A[..., :split] @ B[..., :split].T - 0.5 * F.relu(-(A[..., split:] @ B[..., split:].T))


def _spiral_bmm(x: torch.Tensor, C: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    dt = C.dtype
    u, v = x[..., 0::2].permute(2, 1, 0).to(dt), x[..., 1::2].permute(2, 1, 0).to(dt)
    u_out = (torch.bmm(C, u) - torch.bmm(S, v)).float().permute(2, 1, 0)
    v_out = (torch.bmm(S, u) + torch.bmm(C, v)).float().permute(2, 1, 0)
    return torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)


def apply_complex_spiral(x: torch.Tensor, block_size: int = 512) -> torch.Tensor:
    B, T, D = x.shape
    n_pairs = D // 2
    if T <= 512:
        C, S = _get_spiral_mats(T, n_pairs, x.device, block_size=block_size, dtype=torch.float32)
        return _spiral_bmm(x, C, S)

    alphas, omegas, _, _ = _get_spiral_freqs(n_pairs, x.device, block_size=block_size)
    d_pos = torch.arange(T, device=x.device, dtype=torch.float32)
    env = torch.exp(-alphas[:, None] * d_pos[None, :])
    ang = omegas[:, None] * d_pos[None, :]
    h_c = torch.complex(env * torch.cos(ang), env * torch.sin(ang))
    x_c = torch.complex(x[..., 0::2].float().transpose(1, 2), x[..., 1::2].float().transpose(1, 2))
    n_fft = 1 << (2 * T - 1).bit_length()
    y_c = torch.fft.ifft(
        torch.fft.fft(x_c, n=n_fft, dim=-1) * torch.fft.fft(h_c, n=n_fft, dim=-1).unsqueeze(0),
        n=n_fft, dim=-1,
    )[..., :T]
    return torch.stack([y_c.real.transpose(1, 2), y_c.imag.transpose(1, 2)], dim=-1).reshape(B, T, D).to(x.dtype)


def build_local_flow(s_seq: torch.Tensor, e_seq: torch.Tensor):
    D = s_seq.shape[-1]
    d_fast = D // 2
    t_norm = 1.0 + 0.5 + (1.0 / 6.0)
    e_prev = _shift_zeros(e_seq, 1)
    pair_bind = _smooth_softsign(e_seq * e_prev, delta=1.0 / float(D))
    z_fast = F.normalize(s_seq[..., :d_fast] + (2.0 / math.sqrt(float(d_fast))) * pair_bind[..., :d_fast], dim=-1)
    v_fast = z_fast - _shift_zeros(z_fast, 1)
    a_fast = v_fast - _shift_zeros(v_fast, 1)
    tau_flow = F.normalize(torch.cat([(1.0 / t_norm) * z_fast, (0.5 / t_norm) * v_fast, ((1.0 / 6.0) / t_norm) * a_fast], dim=-1), dim=-1)
    return tau_flow, z_fast, v_fast


def _portal_params(k_hub: int, d_fl: int) -> tuple[float, float, float]:
    kh = float(max(2, k_hub))
    return math.sqrt(math.log(kh) / float(d_fl)), 1.0 - 1.0 / kh, math.sqrt(2.0 * math.log(kh) / float(d_fl))


# Pure-tensor training encoder & flow cluster assigner (safe for torch.compile mode="default")
def _train_encode_pure(
    E_base: torch.Tensor,
    C_portal: torch.Tensor,
    idx: torch.Tensor,
    C_sp: torch.Tensor,
    S_sp: torch.Tensor,
    M_c: torch.Tensor,
) -> torch.Tensor:
    e_seq = E_base[idx]
    B, T, _ = e_seq.shape
    s_seq = _spiral_bmm(e_seq, C_sp, S_sp)
    tau_flow, _, _ = build_local_flow(s_seq, e_seq)
    d_fl, K_hub = tau_flow.shape[-1], C_portal.shape[0]
    tau_portal, _, hub_couple = _portal_params(K_hub, d_fl)
    ks = _krein_score(tau_flow.reshape(-1, d_fl), C_portal)
    w_hub = F.softmax(ks.view(B, T, K_hub) / tau_portal, dim=-1).to(M_c.dtype)
    A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
    coupled = torch.bmm(A_hub, tau_flow.to(M_c.dtype)).float()
    return F.normalize(tau_flow + hub_couple * coupled, dim=-1)


def _kvars_scores(
    X: torch.Tensor,
    inv_V: torch.Tensor,
    M_inv_V: torch.Tensor,
    const_term: torch.Tensor,
    Q_r1: torch.Tensor | None,
    M_Q_r1: torch.Tensor | None,
    use_bf16: bool = False,
) -> torch.Tensor:
    if use_bf16:
        Xb = X.bfloat16()
        X_sq = ((Xb * Xb) @ inv_V.bfloat16().T).float()
        X_M = (Xb @ M_inv_V.bfloat16().T).float()
        XQ = (Xb @ Q_r1.bfloat16().T).float() if Q_r1 is not None else None
    else:
        X_sq = (X * X) @ inv_V.T
        X_M = X @ M_inv_V.T
        XQ = (X @ Q_r1.T) if Q_r1 is not None else None
    quad = (X_sq - 2.0 * X_M - XQ * XQ + 2.0 * XQ * M_Q_r1.unsqueeze(0)) if XQ is not None else (X_sq - 2.0 * X_M)
    return -0.5 * quad + const_term.unsqueeze(0)


def _train_assign_pure(
    fl_f: torch.Tensor,
    inv_V: torch.Tensor,
    M_inv_V: torch.Tensor,
    const_term: torch.Tensor,
    Q_r1: torch.Tensor | None,
    M_Q_r1: torch.Tensor | None,
    use_bf16: bool,
) -> torch.Tensor:
    return _kvars_scores(fl_f, inv_V, M_inv_V, const_term, Q_r1, M_Q_r1, use_bf16=use_bf16).argmax(dim=-1)


_COMPILED_TRAIN_CACHE: dict[bool, tuple] = {}


def _get_compiled_train_fns(use_bf16: bool):
    cached = _COMPILED_TRAIN_CACHE.get(use_bf16)
    if cached is not None:
        return cached
    asg_fn = lambda *a: _train_assign_pure(*a, use_bf16=use_bf16)
    res = (_maybe_compile(_train_encode_pure, True), _maybe_compile(asg_fn, True))
    _COMPILED_TRAIN_CACHE[use_bf16] = res
    return res


@torch.no_grad()
def build_sppmi_basis(cfg: NonBPConfig, V_sz: int, cds: float = 0.75, shift_k: float = 1.5, eig_pow: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    t0 = time.perf_counter()
    dev = torch.device(cfg.device)
    gb64 = utils.get_get_batch(64, 64, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 777)
    g = torch.Generator(device=dev).manual_seed(cfg.seed + 777)
    E_fallback = F.normalize(torch.randn((V_sz, cfg.d_rand), generator=g, device=dev), dim=-1)
    keys_l, wts_l = [], []
    row_c = torch.zeros((V_sz,), device=dev, dtype=torch.float32)
    col_c = torch.zeros((V_sz,), device=dev, dtype=torch.float32)
    for _ in range(cfg.sppmi_batches):
        bx, _ = gb64("train", 64)
        for off in range(1, 5):
            src, dst = bx[:, :-off].reshape(-1), bx[:, off:].reshape(-1)
            wt = torch.full((src.numel(),), 1.0 / float(off), device=dev, dtype=torch.float32)
            keys_l.append((src << 16) | dst)
            wts_l.append(wt)
            row_c.index_add_(0, src, wt)
            col_c.index_add_(0, dst, wt)
    all_k, all_w = torch.cat(keys_l), torch.cat(wts_l)
    order = torch.argsort(all_k)
    uk, inv = torch.unique_consecutive(all_k[order], return_inverse=True)
    uw = torch.zeros(uk.shape[0], device=dev, dtype=torch.float32)
    uw.index_add_(0, inv, all_w[order])
    rows, cols = uk >> 16, uk & 0xFFFF
    col_smooth = col_c.clamp(min=1.0).pow(cds)
    pmi = torch.log((uw * col_smooth.sum()) / (row_c[rows].clamp(min=1.0) * col_smooth[cols])) - math.log(shift_k)
    keep = pmi > 0.0
    rows, cols, vals = rows[keep], cols[keep], pmi[keep]
    A_sp = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, size=(V_sz, V_sz), device=dev).coalesce()
    A_t = torch.sparse_coo_tensor(torch.stack([cols, rows]), vals, size=(V_sz, V_sz), device=dev).coalesce()
    Omega = torch.randn((V_sz, cfg.d_rand + 16), generator=g, device=dev)
    Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Omega))
    for _ in range(3):
        Z, _ = torch.linalg.qr(torch.sparse.mm(A_t, Y))
        Y, _ = torch.linalg.qr(torch.sparse.mm(A_sp, Z))
    Ub, S, Vh = torch.linalg.svd(torch.sparse.mm(A_t, Y).t(), full_matrices=False)
    s_p = S[:cfg.d_rand].clamp(min=1e-6).pow(eig_pow)
    U_sem = F.normalize((Y @ Ub)[:, :cfg.d_rand] * s_p.unsqueeze(0) + 0.02 * E_fallback, dim=-1)
    V_sem = F.normalize(Vh[:cfg.d_rand, :].t() * s_p.unsqueeze(0) + 0.02 * E_fallback, dim=-1)
    print(f"[SPPMI-SVD] batches={cfg.sppmi_batches} nnz={vals.numel():,} in {time.perf_counter() - t0:.2f}s")
    return U_sem, V_sem


def load_or_build_sppmi(cfg: NonBPConfig, V_sz: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(cfg.device)
    if cfg.sppmi_cache_path and os.path.exists(cfg.sppmi_cache_path):
        ckpt = torch.load(cfg.sppmi_cache_path, map_location=dev, weights_only=True)
        m = ckpt.get("meta", {})
        if m.get("dataset") == cfg.dataset and m.get("vocab_size") == V_sz and m.get("d_dim") == cfg.d_rand:
            print(f"[SPPMI-CACHE] loaded {cfg.sppmi_cache_path} ({m.get('recipe', 'cached')}, {m.get('n_batches', '?')} batches)")
            return ckpt["U_sem"].to(dev), ckpt["V_sem"].to(dev)
    return build_sppmi_basis(cfg, V_sz)


def _transport_counts_if_changed(M_old, M_new, V_new, cnt_old, sub_n: int = 16384):
    inv_V = 1.0 / V_new.float().clamp(min=1e-4)
    Mo, Mn = M_old.float(), M_new.float()
    d2 = (((Mo * Mo) @ inv_V.T) - 2.0 * (Mo @ (Mn * inv_V).T) + (Mn * Mn * inv_V).sum(dim=1).unsqueeze(0)).clamp(min=0.0)
    if Mo.shape[0] == Mn.shape[0]:
        ar = torch.arange(Mo.shape[0], device=Mo.device)
        if torch.equal(d2.argmin(dim=1), ar) and torch.equal(d2.argmin(dim=0), ar):
            return cnt_old
    D, K = float(Mn.shape[1]), float(Mn.shape[0])
    T = F.softmax(-d2 / (2.0 * D * (K / max(1.0, float(sub_n)))), dim=1) * (d2.min(dim=0).values < D + 3.0 * math.sqrt(2.0 * D)).float().unsqueeze(0)
    return T.T @ cnt_old


class NonBPBackbone:
    """Pruned 0-BP backbone state, online training, single flow clustering, and checkpointing."""

    def __init__(self, cfg: NonBPConfig, sppmi_uv: tuple[torch.Tensor, torch.Tensor]):
        assert cfg.vocab_size <= 65535, "16-bit SPPMI pair packing requires vocab_size <= 65535"
        self.cfg, self.dev = cfg, torch.device(cfg.device)
        V, dr = cfg.vocab_size, cfg.d_rand
        d_flow = 3 * (dr // 2)
        self.dmh_scale = (2.0 * math.log(max(2, V - 1))) if cfg.dmh_scale is None else cfg.dmh_scale

        self.causal_off = 3
        self.ring_init_trigger = math.ceil(2.0 * cfg.k_flow * math.log(max(2, cfg.k_flow))) if cfg.ring_init_trigger is None else cfg.ring_init_trigger
        valid_per_step = cfg.batch_size * max(1, cfg.block_size - self.causal_off)
        self.reproj_interval = max(1, (4 * cfg.kvars_sub_n) // valid_per_step) if cfg.reproj_interval is None else cfg.reproj_interval

        g = torch.Generator(device=self.dev).manual_seed(cfg.seed)
        self.E_rand = F.normalize(torch.randn((V, dr), generator=g, device=self.dev), dim=-1)
        self.E_val_extra = F.normalize(torch.randn((V, dr), generator=g, device=self.dev), dim=-1)
        self.C_portal = F.normalize(torch.randn((cfg.k_hub, d_flow), generator=g, device=self.dev), dim=-1)

        self.U_sem, self.V_sem = sppmi_uv
        eta_d, eta_val = 1.0 / math.sqrt(float(dr)), 0.25
        self.dmh_prior_lam = 1.0 - 2.0 * eta_val
        self.E_base = F.normalize(math.sqrt(1.0 - eta_d) * self.U_sem + math.sqrt(eta_d) * self.E_rand, dim=-1)
        self.E_val_dmh = F.normalize(math.sqrt(eta_val) * self.V_sem + math.sqrt(1.0 - eta_val) * self.E_val_extra, dim=-1)

        self.M_flow = self.V_flow = self.w_flow = self.r1_flow = self._kvars_cache = None
        self.flow_cnt = self.flow_probs = None

        self.uni_cnt = torch.full((V,), 0.5, device=self.dev)

        cap = cfg.nonbp_ring_tokens
        self.ring_flow = torch.empty((cap, d_flow), device=self.dev, dtype=torch.float16)
        self.ring_y = torch.empty((cap,), device=self.dev, dtype=torch.long)
        self.ring_ptr = self.ring_len = 0

        self.arc_suite = None
        self.boost_suite: BoostSuite | None = None
        self._dirty_eval_cache = True
        self._fast_eval_cache = None

    def state_dict(self) -> dict:
        return {
            "cfg": self.cfg, "uni_cnt": self.uni_cnt.cpu(),
            "M_flow": self.M_flow.cpu() if self.M_flow is not None else None,
            "V_flow": self.V_flow.cpu() if self.V_flow is not None else None,
            "w_flow": self.w_flow.cpu() if self.w_flow is not None else None,
            "r1_flow": tuple(t.cpu() for t in self.r1_flow) if self.r1_flow is not None else None,
            "flow_cnt": self.flow_cnt.cpu() if self.flow_cnt is not None else None,
            "C_portal": self.C_portal.cpu(),
            "ring_flow": self.ring_flow[:self.ring_len].cpu(), "ring_y": self.ring_y[:self.ring_len].cpu(),
            "ring_ptr": self.ring_ptr, "ring_len": self.ring_len,
            "arc_suite": self.arc_suite.state_dict() if self.arc_suite is not None else None,
            "boost_suite": self.boost_suite.state_dict() if self.boost_suite is not None else None,
        }

    def load_state_dict(self, state: dict):
        self.uni_cnt.copy_(state["uni_cnt"].to(self.dev))
        if state.get("M_flow") is not None:
            M, Vd, w = state["M_flow"].to(self.dev), state["V_flow"].to(self.dev), state["w_flow"].to(self.dev)
            r1 = tuple(t.to(self.dev) for t in state["r1_flow"]) if state.get("r1_flow") is not None else None
            self.M_flow, self.V_flow, self.w_flow, self.r1_flow = M, Vd, w, r1
            self._kvars_cache = self._build_cache_dict(M, Vd, w, r1)
            self.flow_cnt = state["flow_cnt"].to(self.dev)
        self.C_portal = state["C_portal"].to(self.dev)
        rlen = self.ring_len = state["ring_len"]
        self.ring_ptr = state["ring_ptr"]
        if rlen > 0:
            self.ring_flow[:rlen].copy_(state["ring_flow"].to(self.dev))
            self.ring_y[:rlen].copy_(state["ring_y"].to(self.dev))
        uni_p = self.uni_cnt / self.uni_cnt.sum().clamp(min=1.0)
        arc_sd = state.get("arc_suite")
        if arc_sd is not None:
            self.arc_suite = ArcConeSuite.from_state_dict(self.U_sem, self.V_sem, self.E_rand, uni_p, arc_sd)
        else:
            self.arc_suite = None
        boost_sd = state.get("boost_suite")
        if boost_sd is not None and self.arc_suite is not None:
            self.boost_suite = BoostSuite.from_state_dict(self.arc_suite.basis, boost_sd)
        else:
            self.boost_suite = None
        self.flow_probs = None
        self._dirty_eval_cache, self._fast_eval_cache = True, None

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"[CHECKPOINT] Saved NonBP model state to {path} ({os.path.getsize(path)/1e6:.1f} MB)")

    def load_checkpoint(self, path: str):
        self.load_state_dict(torch.load(path, map_location=self.dev, weights_only=False))
        print(f"[CHECKPOINT] Loaded NonBP model state from {path}")

    _krein_score = staticmethod(_krein_score)

    @staticmethod
    def _krein_pair_batch(A):
        split = (A.shape[-1] * 3) // 4
        return torch.bmm(A[..., :split], A[..., :split].transpose(1, 2)) - 0.5 * F.relu(-torch.bmm(A[..., split:], A[..., split:].transpose(1, 2)))

    @staticmethod
    def _build_cache_dict(M, V_diag, w, r1):
        Mf, Vs = M.float(), V_diag.float().clamp(min=1e-4)
        inv_V = 1.0 / Vs
        log_det_diag, log_prior = torch.log(Vs).sum(dim=1), torch.log(w.float().clamp(min=1e-6))
        M_inv_V = Mf * inv_V
        M_sq_inv_V = (Mf * M_inv_V).sum(dim=1)
        if r1 is not None:
            tilde_U, lam1, lam_perp = r1[0].float(), r1[1].float().clamp(min=1e-4), r1[2].float().clamp(min=1e-4)
            Q_r1 = torch.sqrt(((1.0 / lam_perp) - (1.0 / lam1)).clamp(min=0.0)).unsqueeze(1) * tilde_U * torch.sqrt(inv_V)
            M_Q_r1 = (Mf * Q_r1).sum(dim=1)
            const_term = -0.5 * (M_sq_inv_V - M_Q_r1 * M_Q_r1 + log_det_diag + torch.log(lam1) + (Mf.shape[1] - 1.0) * torch.log(lam_perp)) + log_prior
        else:
            Q_r1 = M_Q_r1 = None
            const_term = -0.5 * (M_sq_inv_V + log_det_diag) + log_prior
        return {"inv_V": inv_V, "M_inv_V": M_inv_V, "Q_r1": Q_r1, "M_Q_r1": M_Q_r1, "const_term": const_term}

    @staticmethod
    def _kvars_topk_with(c, X, k_top=4):
        scores = _kvars_scores(X, c["inv_V"], c["M_inv_V"], c["const_term"], c["Q_r1"], c["M_Q_r1"])
        return torch.topk(scores, k=min(k_top, scores.shape[1]), dim=-1)

    @torch.no_grad()
    def encode_coupled_flows(self, idx: torch.Tensor, return_state: bool = False):
        e_seq = self.E_base[idx]
        s_seq = apply_complex_spiral(e_seq, block_size=self.cfg.block_size)
        tau_flow, z_fast, v_fast = build_local_flow(s_seq, e_seq)
        B, T, d_fl = tau_flow.shape
        K_hub = self.C_portal.shape[0]
        tau_portal, hub_decay, hub_couple = _portal_params(K_hub, d_fl)
        w_hub = F.softmax(self._krein_score(tau_flow.reshape(-1, d_fl), self.C_portal).view(B, T, -1) / tau_portal, dim=-1)
        if T <= 512:
            M_c = _get_causal_exp_mat(max(T, 512), hub_decay, strict=True, device=self.dev)[:T, :T]
            tau_coupled = F.normalize(tau_flow + hub_couple * torch.bmm(torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0), tau_flow), dim=-1)
            if return_state:
                hub_after_last = (M_c[-1].view(1, T, 1, 1) * (w_hub.unsqueeze(-1) * tau_flow.unsqueeze(2))).sum(dim=1) + (
                    w_hub[:, -1].unsqueeze(-1) * tau_flow[:, -1].unsqueeze(1)
                )
        else:
            d_pos = torch.arange(T, device=self.dev, dtype=torch.float32)
            h_hub = torch.where(d_pos > 0, hub_decay ** d_pos, 0.0)
            n_fft = 1 << (2 * T - 1).bit_length()
            H_f = torch.fft.rfft(h_hub, n=n_fft)
            hub_mem = torch.empty((B, T, K_hub, d_fl), device=self.dev, dtype=torch.float32)
            for bs in range(0, B, 4):
                be = min(B, bs + 4)
                I_f = torch.fft.rfft((w_hub[bs:be].unsqueeze(-1) * tau_flow[bs:be].unsqueeze(2)).float(), n=n_fft, dim=1)
                hub_mem[bs:be] = torch.fft.irfft(I_f * H_f.view(1, -1, 1, 1), n=n_fft, dim=1)[:, :T]
            tau_coupled = F.normalize(tau_flow + hub_couple * (w_hub.unsqueeze(-1) * hub_mem).sum(dim=2), dim=-1)
            if return_state:
                hub_after_last = hub_mem[:, -1] + w_hub[:, -1].unsqueeze(-1) * tau_flow[:, -1].unsqueeze(1)
        if not return_state:
            return z_fast, tau_coupled, e_seq
        return z_fast, tau_coupled, e_seq, (
            s_seq[:, -1].clone(), z_fast[:, -1].clone(), v_fast[:, -1].clone(), hub_after_last.clone(), e_seq[:, -1].clone()
        )

    @torch.no_grad()
    def _push_ring(self, fl_f, y_f):
        n, cap = y_f.shape[0], self.ring_y.shape[0]
        fl_h = fl_f.half()
        if n >= cap:
            self.ring_flow.copy_(fl_h[-cap:])
            self.ring_y.copy_(y_f[-cap:])
            self.ring_ptr, self.ring_len = 0, cap
            return
        end = self.ring_ptr + n
        if end <= cap:
            self.ring_flow[self.ring_ptr:end].copy_(fl_h)
            self.ring_y[self.ring_ptr:end].copy_(y_f)
        else:
            first, rem = cap - self.ring_ptr, n - (cap - self.ring_ptr)
            self.ring_flow[self.ring_ptr:].copy_(fl_h[:first])
            self.ring_y[self.ring_ptr:].copy_(y_f[:first])
            self.ring_flow[:rem].copy_(fl_h[first:])
            self.ring_y[:rem].copy_(y_f[first:])
        self.ring_ptr, self.ring_len = end % cap, min(cap, self.ring_len + n)

    @torch.no_grad()
    def rebuild_clusters_from_ring(self):
        n = self.ring_len
        if n < 64:
            return
        fl, yy = self.ring_flow[:n].float(), self.ring_y[:n]
        sub_n = min(self.cfg.v11_sub_n, n)
        idx_sub = slice(max(0, n - self.cfg.kvars_sub_n), n)
        sub_len = float(min(self.cfg.kvars_sub_n, n))
        x_k = fl[idx_sub]
        d_x = float(x_k.shape[-1])
        M, Vd, cw, af, info = kvars_fit(
            x_k, k_init=min(self.cfg.k_flow, n), em_iters=1, auto_merge=True,
            collide_drop_thresh=2.0 / d_x, use_rank1=True,
            rank1_shrink=d_x / math.log(max(2.0, sub_len)), robust_cap_q=0.9987,
        )
        r1 = info.get("rank1", None)
        self.M_flow, self.V_flow, self.w_flow, self.r1_flow = M, Vd, cw, r1
        self._kvars_cache = self._build_cache_dict(M, Vd, cw, r1)
        cnt = torch.zeros((M.shape[0], self.cfg.vocab_size), device=self.dev)
        cnt.index_put_((af, yy[idx_sub]), torch.ones_like(yy[idx_sub], dtype=torch.float32), accumulate=True)
        self.flow_cnt = cnt

        self.C_portal = triton_reproject_engine_step(
            fl, self.C_portal, sub_n=sub_n, steps=2, metric="spherical",
            half_x=(self.dev.type == "cuda"), use_graph=(self.dev.type == "cuda"),
        ).float()
        self._dirty_eval_cache, self._fast_eval_cache = True, None

    @torch.no_grad()
    def reproject_step(self):
        n = self.ring_len
        if n < 64:
            return
        sub_n, sub_k, on_cuda = min(self.cfg.v11_sub_n, n), min(n, self.cfg.kvars_sub_n), self.dev.type == "cuda"
        self.C_portal = triton_reproject_engine_step(
            self.ring_flow[:n] if on_cuda else self.ring_flow[:n].float(),
            self.C_portal, sub_n=sub_n, steps=1, metric="spherical", half_x=on_cuda, use_graph=on_cuda,
        ).float()
        if self.M_flow is not None:
            x_k = self.ring_flow[n - sub_k:n].float()
            M, Vd, cw, _, info = kvars_reproject_step(
                x_k, self.M_flow, self.V_flow, self.w_flow,
                em_iters=1, auto_merge=False, allow_split=False, use_rank1=True,
                rank1_prev=self.r1_flow,
                prior_weight=2.0 * math.sqrt(float(x_k.shape[-1])), robust_cap_q=0.9987,
            )
            self.flow_cnt = _transport_counts_if_changed(self.M_flow, M, Vd, self.flow_cnt, sub_n=sub_k)
            r1_n = info.get("rank1", None)
            r1 = r1_n if (r1_n is not None and r1_n[0].shape[0] == M.shape[0]) else None
            self.M_flow, self.V_flow, self.w_flow, self.r1_flow = M, Vd, cw, r1
            self._kvars_cache = self._build_cache_dict(M, Vd, cw, r1)
        self._dirty_eval_cache, self._fast_eval_cache = True, None

    @torch.no_grad()
    def observe_batch(self, bx: torch.Tensor, by: torch.Tensor, step: int):
        T = bx.shape[1]
        use_bf16 = self.cfg.train_bf16 and (self.dev.type == "cuda")
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if T <= 512:
            n_pairs = self.cfg.d_rand // 2
            _, hub_decay, _ = _portal_params(self.C_portal.shape[0], 3 * n_pairs)
            C_sp, S_sp = _get_spiral_mats(T, n_pairs, self.dev, block_size=self.cfg.block_size, dtype=dt)
            M_c = _get_causal_exp_mat(T, hub_decay, strict=True, device=self.dev, dtype=dt)
            if self.cfg.compile_train and self.dev.type == "cuda":
                encode_fn, assign_fn = _get_compiled_train_fns(use_bf16)
            else:
                encode_fn = _train_encode_pure
                assign_fn = lambda *a: _train_assign_pure(*a, use_bf16=use_bf16)
            fl = encode_fn(self.E_base, self.C_portal, bx, C_sp, S_sp, M_c)
        else:
            _, fl, _ = self.encode_coupled_flows(bx)
            assign_fn = lambda *a: _train_assign_pure(*a, use_bf16=use_bf16)

        off = min(self.causal_off, T - 1)
        fl_f, yy_f = fl[:, off:].reshape(-1, fl.shape[-1]), by[:, off:].reshape(-1)
        self._push_ring(fl_f, yy_f)

        V = self.cfg.vocab_size
        by_flat = by.reshape(-1)
        self.uni_cnt.index_add_(0, by_flat, torch.ones(by_flat.numel(), device=self.dev))

        if self.M_flow is None:
            if self.ring_len >= self.ring_init_trigger:
                self.rebuild_clusters_from_ring()
        else:
            kc = self._kvars_cache
            top_i = assign_fn(fl_f, kc["inv_V"], kc["M_inv_V"], kc["const_term"], kc["Q_r1"], kc["M_Q_r1"])
            self.flow_cnt.view(-1).index_add_(0, top_i * V + yy_f, torch.ones_like(yy_f, dtype=torch.float32))

        if step % self.reproj_interval == 0:
            self.reproject_step()
        self._dirty_eval_cache, self._fast_eval_cache = True, None

    @torch.no_grad()
    def fit_arc_cones(self, gb_train, block_train: int | None = None, fit_steps: int | None = None):
        bt = block_train or self.cfg.block_size
        steps = fit_steps or self.cfg.arc_fit_steps or self.cfg.max_iters
        stride = max(1, int(self.cfg.arc_fit_stride))
        off = min(3, bt - 1)
        cov_every = self.cfg.arc_cov_every if self.cfg.arc_cov_every is not None else (8 if steps >= 4000 else (4 if steps >= 1500 else 1))
        nl_every = max(1, self.cfg.arc_nl_every)
        nl_stride = max(1, self.cfg.arc_nl_stride)
        uni_p = (self.uni_cnt / self.uni_cnt.sum().clamp(min=1.0)).contiguous()

        basis_seed = self.cfg.seed + 11
        basis = VocabTargetBasis(self.U_sem, self.V_sem, self.E_rand, uni_p, embed_dim=self.cfg.arc_embed_dim, seed=basis_seed)

        g_end = torch.Generator(device=self.dev).manual_seed(self.cfg.seed + 13)
        ev_all = F.normalize(torch.cat([self.E_base, F.normalize(self.E_val_dmh.float(), dim=-1)], dim=-1), dim=-1)
        ord_v = torch.argsort(uni_p, descending=True)
        n_top = min(24576, ord_v.numel())
        n_tail = min(8192, max(0, ord_v.numel() - n_top))
        if n_tail > 0:
            tail_sel = ord_v[n_top:][torch.randperm(ord_v.numel() - n_top, generator=g_end, device=self.dev)[:n_tail]]
            idx_ev = torch.cat([ord_v[:n_top], tail_sel], dim=0)
        else:
            idx_ev = ord_v[:n_top]
        vocab_end_ev = ev_all[idx_ev].contiguous()
        del ev_all, ord_v, idx_ev

        utils.seed_all(self.cfg.seed + 1)
        kv_list = []
        for it_kv in range(8):
            bx, _ = gb_train("train", bt)
            t_idx = torch.arange(off + (it_kv % stride), bx.shape[1], stride, device=self.dev)
            vw = extract_multi_views(self, bx, uni_p, t_idx=t_idx)
            kv_list.append({k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()})
        kv_vf = {k: torch.cat([d[k] for d in kv_list], dim=0)[:65536] for k in kv_list[0]}
        del kv_list

        suite = ArcConeSuite(
            basis, kv_vf, seed=self.cfg.seed + 42, basis_seed=basis_seed, vocab_end_ev=vocab_end_ev
        )
        del vocab_end_ev
        if not self.cfg.use_boost:
            del kv_vf
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        use_compile = self.cfg.compile_train and (self.dev.type == "cuda") and (bt <= 512)
        build_views_fn = _maybe_compile(_build_views_flat, use_compile)

        def _get_v_tuple(bx: torch.Tensor, t_sel) -> tuple[torch.Tensor, ...]:
            e_0_full, u_0_full, ds, ds_geo, ds_ema_full, s_arc_full, h_list, h0_prev_full, _, hs_list, hs0_prev_full, _ = _arc_states_full(self, bx, uni_p)
            return build_views_fn(
                e_0_full[:, t_sel],
                F.normalize(self.E_val_dmh[bx[:, t_sel]].float(), dim=-1),
                u_0_full[:, t_sel],
                h0_prev_full[:, t_sel],
                h_list[0][:, t_sel],
                h_list[1][:, t_sel],
                h_list[2][:, t_sel],
                h_list[3][:, t_sel],
                hs0_prev_full[:, t_sel],
                hs_list[0][:, t_sel],
                hs_list[1][:, t_sel],
                hs_list[2][:, t_sel],
                s_arc_full[:, t_sel],
                ds[:, t_sel],
                ds_geo[:, t_sel],
                ds_ema_full[:, t_sel],
            )

        def _get_vf_dict(bx: torch.Tensor, t_sel) -> dict[str, torch.Tensor]:
            vt = _get_v_tuple(bx, t_sel)
            return {k: vt[i] for i, k in enumerate(VIEW_KEYS)}

        head_fns = {nm: _make_head_feat_fns(nm, use_compile) for nm in suite.NAMES}
        w_cones = {
            nm: torch.cat([suite.heads[nm].lin_bf, -0.5 * suite.heads[nm].prec_bf], dim=1).contiguous()
            for nm in suite.NAMES
        }

        # Pre-gather disjoint val subset for calibration
        utils.seed_all(self.cfg.seed + 199)
        cal_vf_l, cal_y_l = [], []
        for _ in range(10):
            bx, by = gb_train("val", bt)
            vw = extract_multi_views(self, bx, uni_p)
            sc_cal = max(1, (bx.shape[0] * (bx.shape[1] - 4)) // 2048)
            cal_vf_l.append({k: v[:, 4:].reshape(-1, v.shape[-1])[::sc_cal][:2048] for k, v in vw.items()})
            cal_y_l.append(by[:, 4:].reshape(-1)[::sc_cal][:2048])
        cal_vf = {k: torch.cat([d[k] for d in cal_vf_l], dim=0) for k in cal_vf_l[0]}
        cal_y_sub = torch.cat(cal_y_l, dim=0)
        del cal_vf_l, cal_y_l

        # Stage 1: Base ArcConeSuite streaming fit pass
        t0 = time.perf_counter()
        utils.seed_all(self.cfg.seed + 2)
        log_interval = max(1, steps // 10)
        cov_alias = (stride > 1) and (math.gcd(cov_every, stride) > 1)
        nl_step = 0
        print(f"[STAGE 1] Streaming ArcConeSuite fit pass: {steps} steps (stride={stride}, cov_every={cov_every})...", flush=True)
        for it in range(steps):
            bx, by = gb_train("train", bt)
            T_cur = bx.shape[1]
            t_phase = ((it + (it // cov_every)) % stride) if cov_alias else (it % stride)
            t_sl = slice(off + t_phase, T_cur, stride)
            v_tuple = _get_v_tuple(bx, t_sl)
            y = by[:, t_sl].reshape(-1)
            obs_cov = (it % cov_every) == 0

            u_bf = suite.basis.U_c_bf[y]
            suite.N_u += y.numel()
            suite.sum_u_buf.add_(u_bf.sum(dim=0, dtype=torch.float32))
            suite.sum_u2_buf.add_(u_bf.square().sum(dim=0, dtype=torch.float32))
            suite.UT_U_buf.add_((u_bf.T @ u_bf).float())
            suite._u_steps += 1
            if suite._u_steps >= 50:
                suite._flush_u()

            obs_nl = (it % nl_every) == 0
            if obs_nl and nl_stride > 1:
                nl_phase = (nl_step // stride) % nl_stride
                nl_step += 1
                v_nl = tuple(t[nl_phase :: nl_stride] for t in v_tuple)
                u_nl = u_bf[nl_phase :: nl_stride]
            elif obs_nl:
                nl_step += 1
                v_nl, u_nl = v_tuple, u_bf
            else:
                v_nl = u_nl = None

            for nm in suite.NAMES:
                head = suite.heads[nm]
                fn_nolin, fn_nl_only = head_fns[nm]
                x_tan_bf, w_k, idx_k = fn_nolin(v_tuple, w_cones[nm], head.bias_f, head.tau)
                if obs_nl:
                    phi_bf = fn_nl_only(v_nl, head.W_nl_bf)
                    head.nl_head.observe(phi_bf, u_nl)
                    del phi_bf
                u_out_bf = head.bank.U_out_bf[y]
                head.bank.observe(w_k, idx_k, u_bf, u_out_bf, x_tan_bf, obs_cov=obs_cov)
                del x_tan_bf, w_k, idx_k, u_out_bf
            del v_tuple, v_nl, u_nl, y, u_bf

            if (it + 1) % log_interval == 0 or (it + 1) == steps:
                el = time.perf_counter() - t0
                eta_str = f" | ETA {_fmt_eta((el / (it + 1)) * (steps - (it + 1)))}" if (it + 1) < steps else ""
                print(f"  [FIT {it + 1}/{steps}] {el:.1f}s ({1000.0 * el / (it + 1):.2f} ms/step){eta_str}", flush=True)

        suite.solve_all(cal_vf, cal_y_sub)
        self.arc_suite = suite

        # Stage 2+: Pure-continuous multi-round ResidualPosTan boosting
        if self.cfg.use_boost:
            U_bf = basis.U_c_bf
            log_pi = basis.log_pi_f
            N_cal = cal_y_sub.shape[0]
            cal_fd = suite.make_batch_feats(cal_vf)
            h_ce_cal = suite.hidden_for("Cone_End", cal_fd, 0, N_cal).bfloat16()
            h_cs_cal = suite.hidden_for("Cone_Seq", cal_fd, 0, N_cal).bfloat16()
            h_cc_cal = suite.hidden_for("Cone_Class", cal_fd, 0, N_cal).bfloat16()
            h_ck_cal = suite.hidden_for("Cone_Skip", cal_fd, 0, N_cal).bfloat16()
            del cal_fd
            base_pi_fn = lambda s, e: log_pi.unsqueeze(0).expand(e - s, -1).clone()

            print("\n[ANCHOR 0] Unpinned convex Newton PoE of base arc cones...", flush=True)
            eval_p0 = partial(
                _fast_nfeat_eval, H_cals=[h_ce_cal, h_cs_cal, h_cc_cal, h_ck_cal], U_bf=[U_bf] * 4,
                base_fn=base_pi_fn, cal_y=cal_y_sub, N_cal=N_cal, dev=self.dev, chunk=512,
                base_bias=log_pi, base_U=U_bf,
            )
            w_ex, ce_p0 = _newton_calib_features(eval_p0, 4, self.dev, w_init=[0.3, 0.6, 0.2, 0.2], nonneg=[True] * 4, steps=14)
            print(f"  [PoE_p0_exist  ] w=[end={float(w_ex[0]):.3f}, seq={float(w_ex[1]):.3f}, cls={float(w_ex[2]):.3f}, skp={float(w_ex[3]):.3f}] | cal CE={ce_p0:.4f}", flush=True)

            def _exist_h(vf_b, N_b, x_lin_seq: torch.Tensor | None = None):
                h_s = torch.zeros((N_b, basis.d_u), device=self.dev, dtype=torch.float32)
                for i_c, nm_c in enumerate(suite.NAMES):
                    wc = float(w_ex[i_c])
                    if wc != 0.0:
                        xl_c = x_lin_seq if nm_c == "Cone_Seq" else None
                        fc = suite.heads[nm_c].make_feats(vf_b, as_bf16=True, x_lin=xl_c)
                        h_s.add_(suite.heads[nm_c].hidden_from_feats(fc, 0, N_b), alpha=wc)
                return h_s

            gb_fit = utils.get_get_batch(bt, self.cfg.boost_fit_bs, self.cfg.dataset, self.cfg.device)
            b_steps = self.cfg.boost_fit_steps or steps
            b_stride = max(1, int(self.cfg.boost_stride))
            b_log_int = max(1, b_steps // 10)

            print("\n[BOOST S0] Estimating H_bar_0 & fitting ResidualGlobalNLHead...", flush=True)
            Qr0, lam_r0, _, _, _, _, _ = _estimate_h_bar(
                self, gb_fit, uni_p, basis, _exist_h,
                d_out=self.cfg.boost_d_out, n_batches=6, seed=self.cfg.seed + 700, tag="H_bar_S0",
            )
            dr = cal_vf["e_0"].shape[-1]
            dg = cal_vf["g_arc"].shape[-1]
            res_nl = ResidualGlobalNLHead(
                "Res_NL_cont", d_lin=15 * dr + dg, d_nl=2048,
                U_c_bf=U_bf, H_evals=lam_r0, H_evecs=Qr0, seed=self.cfg.seed + 302,
            )
            del Qr0, lam_r0

            t0_s0 = time.perf_counter()
            utils.seed_all(self.cfg.seed + 751)
            for it in range(b_steps):
                bx, by = gb_fit("train", bt)
                t_sl = slice(off + (it % b_stride), bx.shape[1], b_stride)
                vf = _get_vf_dict(bx, t_sl)
                y = by[:, t_sl].reshape(-1)
                _, _, x_lin_seq = suite.heads["Cone_Seq"].input_fn(vf)
                h_p0 = _exist_h(vf, y.numel(), x_lin_seq=x_lin_seq)
                mu_0 = _expected_u_from_h(h_p0, basis)
                r_bf = (U_bf[y].float() - mu_0.float()).bfloat16()
                res_nl.observe(vf, r_bf, x_lin=x_lin_seq)
                if (it + 1) == 10 or (it + 1) % b_log_int == 0 or (it + 1) == b_steps:
                    el = time.perf_counter() - t0_s0
                    eta = f" | ETA {_fmt_eta((el / (it + 1)) * (b_steps - (it + 1)))}" if (it + 1) < b_steps else ""
                    print(f"  [BOOST S0 {it + 1}/{b_steps}] {el:.1f}s ({1000.0 * el / (it + 1):.1f} ms/step){eta}", flush=True)

            h_p0_cal = (
                float(w_ex[0]) * h_ce_cal.float()
                + float(w_ex[1]) * h_cs_cal.float()
                + float(w_ex[2]) * h_cc_cal.float()
                + float(w_ex[3]) * h_ck_cal.float()
            ).bfloat16()
            anchor_p0_fn = lambda s, e: (h_p0_cal[s:e] @ U_bf.T).float() + log_pi.unsqueeze(0)
            res_nl.solve(cal_vf, cal_y_sub, anchor_p0_fn, base_h=h_p0_cal, base_bias=log_pi)
            del h_p0_cal

            h_nl_cal = res_nl.delta_latent(cal_vf, 0, N_cal).bfloat16()
            all_H = [h_ce_cal, h_cs_cal, h_cc_cal, h_ck_cal, h_nl_cal]
            all_names = ["end", "seq", "cls", "skp", "nl_rich"]
            eval_nl = partial(
                _fast_nfeat_eval, H_cals=all_H, U_bf=[U_bf] * 5,
                base_fn=base_pi_fn, cal_y=cal_y_sub, N_cal=N_cal, dev=self.dev, chunk=512,
                base_bias=log_pi, base_U=U_bf,
            )
            w_cur, ce_nl = _newton_calib_features(
                eval_nl, 5, self.dev,
                w_init=[float(w_ex[0]), float(w_ex[1]), float(w_ex[2]), float(w_ex[3]), 0.8],
                nonneg=[True] * 5, steps=14,
            )
            print(
                f"  [PoE_p0_nl     ] spec_w={[round(x, 3) for x in res_nl.spec_w]} "
                f"w=[end={float(w_cur[0]):.3f}, seq={float(w_cur[1]):.3f}, cls={float(w_cur[2]):.3f}, skp={float(w_cur[3]):.3f}, nl={float(w_cur[4]):.3f}] "
                f"| cal CE={ce_nl:.4f}",
                flush=True,
            )

            kv_b = {k: v[:49152] for k, v in kv_vf.items()}
            del kv_vf

            def _stack_h(vf_b, N_b, w_v, infos_prev):
                w_nl = float(w_v[4].item())
                need_seq_lin = (float(w_v[1].item()) != 0.0) and (w_nl != 0.0)
                x_lin_seq = suite.heads["Cone_Seq"].input_fn(vf_b)[2] if need_seq_lin else None
                h_s = torch.zeros((N_b, basis.d_u), device=self.dev, dtype=torch.float32)
                for i_c, nm_c in enumerate(suite.NAMES):
                    wc = float(w_v[i_c].item())
                    if wc != 0.0:
                        xl_c = x_lin_seq if nm_c == "Cone_Seq" else None
                        fc = suite.heads[nm_c].make_feats(vf_b, as_bf16=True, x_lin=xl_c)
                        h_s.add_(suite.heads[nm_c].hidden_from_feats(fc, 0, N_b), alpha=wc)
                if w_nl != 0.0:
                    h_s.add_(res_nl.delta_latent(vf_b, 0, N_b, x_lin=x_lin_seq).float(), alpha=w_nl)
                off_w = 5
                for _, nms_p, bks_p, vfn_p in infos_prev:
                    active_p = [
                        (nm_p, float(w_v[off_w + i_p].item()))
                        for i_p, nm_p in enumerate(nms_p)
                        if float(w_v[off_w + i_p].item()) != 0.0
                    ]
                    if active_p:
                        pv_p = vfn_p(vf_b)
                        for nm_p, wp in active_p:
                            h_s.add_(bks_p[nm_p].hidden(pv_p[nm_p][0], pv_p[nm_p][1]), alpha=wp)
                    off_w += len(nms_p)
                return h_s

            r_infos = []
            for r_id, r_names, view_fn, bank_meta in BOOST_ROUND_SPECS[: self.cfg.boost_rounds]:
                print(f"\n[BOOST R{r_id}] Estimating H_bar_{r_id} & error-aligned Q_out...", flush=True)
                prev_infos = list(r_infos)
                prev_w = w_cur
                Qr, lam_r, tr_r, Q_o, Uo, lam_o, tr_o = _estimate_h_bar(
                    self, gb_fit, uni_p, basis,
                    lambda vf_b, N_b, _w=prev_w, _pi=prev_infos: _stack_h(vf_b, N_b, _w, _pi),
                    d_out=self.cfg.boost_d_out, n_batches=6, seed=self.cfg.seed + 700 + r_id, tag=f"H_bar_R{r_id}",
                )
                kv_pv = view_fn(kv_b)
                banks = {}
                for nm in r_names:
                    lbl, top1_t, s_off = bank_meta[nm]
                    banks[nm] = ResidualPosTanBank(
                        lbl, basis, Q_o, Uo, kv_pv[nm][0], k_cones=self.cfg.boost_k_base,
                        d_tan=kv_pv[nm][1].shape[1], top1_target=top1_t, seed=self.cfg.seed + s_off,
                    )
                del kv_pv
                if self.dev.type == "cuda":
                    torch.cuda.empty_cache()

                t0_r = time.perf_counter()
                utils.seed_all(self.cfg.seed + 700 + 100 * r_id)
                for it in range(b_steps):
                    bx, by = gb_fit("train", bt)
                    t_sl = slice(off + (it % b_stride), bx.shape[1], b_stride)
                    vf = _get_vf_dict(bx, t_sl)
                    y = by[:, t_sl].reshape(-1)
                    h_anc = _stack_h(vf, y.numel(), prev_w, prev_infos)
                    mu_anc = _expected_u_from_h(h_anc, basis)
                    r_bf = (U_bf[y].float() - mu_anc.float()).bfloat16()
                    ro_bf = (r_bf.float() @ Q_o).bfloat16()
                    pv = view_fn(vf)
                    for nm in r_names:
                        banks[nm].observe(pv[nm][0], pv[nm][1], r_bf, ro_bf)
                    if (it + 1) == 10 or (it + 1) % b_log_int == 0 or (it + 1) == b_steps:
                        el = time.perf_counter() - t0_r
                        eta = f" | ETA {_fmt_eta((el / (it + 1)) * (b_steps - (it + 1)))}" if (it + 1) < b_steps else ""
                        print(f"  [BOOST R{r_id} {it + 1}/{b_steps}] {el:.1f}s ({1000.0 * el / (it + 1):.1f} ms/step){eta}", flush=True)

                h_anc_cal = torch.zeros_like(h_ce_cal, dtype=torch.float32)
                for j, hh in enumerate(all_H):
                    wj = float(prev_w[j].item())
                    if wj != 0.0:
                        h_anc_cal.add_(wj * hh.float())
                h_anc_cal_bf = h_anc_cal.bfloat16()
                anchor_fn = lambda s, e, _ha=h_anc_cal_bf: (_ha[s:e] @ U_bf.T).float() + log_pi.unsqueeze(0)
                cal_pv = view_fn(cal_vf)
                for nm in r_names:
                    banks[nm].solve(
                        Qr, lam_r, tr_r, lam_o, tr_o, cal_pv[nm][0], cal_pv[nm][1], cal_y_sub, anchor_fn,
                        base_h=h_anc_cal_bf, base_bias=log_pi,
                    )
                del Qr, lam_r, Q_o, Uo, lam_o, h_anc_cal, h_anc_cal_bf

                for nm in r_names:
                    all_H.append(banks[nm].hidden(cal_pv[nm][0], cal_pv[nm][1]).bfloat16())
                    all_names.append(nm)
                del cal_pv
                r_infos.append((r_id, list(r_names), banks, view_fn))

                chk = 512 if len(all_H) <= 8 else 256
                eval_r = partial(
                    _fast_nfeat_eval, H_cals=all_H, U_bf=[U_bf] * len(all_H),
                    base_fn=base_pi_fn, cal_y=cal_y_sub, N_cal=N_cal, dev=self.dev, chunk=chk,
                    base_bias=log_pi, base_U=U_bf,
                )
                w_cur, ce_r = _newton_calib_features(
                    eval_r, len(all_H), self.dev,
                    w_init=[float(x) for x in prev_w] + [0.45] * len(r_names),
                    nonneg=[True] * len(all_H), steps=14,
                )
                ws = ", ".join(f"{nm}={float(w_cur[i]):.3f}" for i, nm in enumerate(all_names))
                print(f"  [PoE_p{r_id}_r{r_id}     ] w=[{ws}] | cal CE={ce_r:.4f}", flush=True)
                if self.dev.type == "cuda":
                    torch.cuda.empty_cache()

            self.boost_suite = BoostSuite(
                basis=basis,
                res_nl=res_nl,
                r_infos=r_infos,
                w_final=w_cur.float().contiguous(),
                d_out=self.cfg.boost_d_out,
                k_base=self.cfg.boost_k_base,
            )
            del kv_b, h_ce_cal, h_cs_cal, h_cc_cal, h_ck_cal, h_nl_cal, all_H
        else:
            self.boost_suite = None

        del cal_vf, cal_y_sub
        self._dirty_eval_cache, self._fast_eval_cache = True, None
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

def _train_backbone(
    cfg: NonBPConfig,
    sppmi_uv,
    block_train: int | None = None,
    batch_train: int | None = None,
    max_iters: int | None = None,
    label: str = "model",
    model_cls: type[NonBPBackbone] = NonBPBackbone,
):
    bt, bs, iters, dev = block_train or cfg.block_size, batch_train or cfg.batch_size, max_iters or cfg.max_iters, torch.device(cfg.device)
    gb = utils.get_get_batch(bt, bs, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 2)
    data_rng = utils.capture_rng_state()
    utils.seed_all(cfg.seed)
    m = model_cls(cfg, sppmi_uv)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = t_steady0 = time.perf_counter()
    warmup_n = min(10, iters)
    for it in range(iters):
        if it == warmup_n and iters > warmup_n:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_steady0 = time.perf_counter()
        mr = utils.capture_rng_state(); utils.restore_rng_state(data_rng)
        bx, by = gb("train", bt)
        data_rng = utils.capture_rng_state(); utils.restore_rng_state(mr)
        m.observe_batch(bx, by, step=it + 1)
        if it == 99 and iters > 100:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt_100 = time.perf_counter() - t_steady0
            done_steady = (it + 1) - warmup_n
            sec_per_step = dt_100 / max(1, done_steady)
            eta_sec = sec_per_step * (iters - (it + 1))
            print(
                f"[{label}] step {it + 1}/{iters} | steady={1000.0 * sec_per_step:.2f}ms/step | "
                f"ETA {_fmt_eta(eta_sec)}",
                flush=True,
            )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_end = time.perf_counter()
    dt, dt_warmup, dt_steady = t_end - t0, t_steady0 - t0, t_end - t_steady0
    steady_steps = max(1, iters - warmup_n) if iters > warmup_n else iters
    use_dt = dt_steady if iters > warmup_n else dt
    k_fl = m.M_flow.shape[0] if m.M_flow is not None else 0
    print(
        f"[{label}] {iters} steps ({bs}x{bt} = {iters*bs*bt/1e6:.2f}M toks) in {dt:.1f}s "
        f"(compile+init={dt_warmup:.1f}s, steady={1000.0*use_dt/steady_steps:.2f}ms/step, {(steady_steps*bs*bt)/max(1e-6, use_dt)/1e6:.2f}M tok/s) | "
        f"K_flow={k_fl}"
    )
    _SPIRAL_CACHE.clear()
    _CAUSAL_EXP_CACHE.clear()
    if cfg.use_arc_cones:
        m.fit_arc_cones(gb, block_train=bt)
    return m, dt


def _load_or_train_backbone(
    cfg: NonBPConfig,
    sppmi_uv,
    ckpt_path: str = "out/nonbp_trained_B64_2500.pt",
    force_retrain: bool = False,
    label: str = "model",
    model_cls: type[NonBPBackbone] = NonBPBackbone,
) -> tuple[NonBPBackbone, float]:
    m = model_cls(cfg, sppmi_uv)
    if not force_retrain and os.path.exists(ckpt_path):
        m.load_checkpoint(ckpt_path)
        return m, 0.0
    m, dt = _train_backbone(cfg, sppmi_uv, label=label, model_cls=model_cls)
    m.save_checkpoint(ckpt_path)
    return m, dt