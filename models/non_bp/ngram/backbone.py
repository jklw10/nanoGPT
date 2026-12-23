# models/non_bp/backbone.py
from dataclasses import dataclass
import math
import os
import time
import torch
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kmeans_v11,
    kvars_fit,
    kvars_reproject_step,
    triton_reproject_engine_step,
)
import parts.utils as utils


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
    nonbp_max_ngrams: int = 8_000_000

    k_flow: int = 384
    k_hub: int = 16
    k_wcls: int = 256
    # Kept for config/checkpoint compatibility
    k_macro: int = 256
    k_micro_max: int = 256

    max_iters: int = 2500
    reproj_interval: int | None = None
    ring_init_trigger: int | None = None
    v11_sub_n: int = 16384
    kvars_sub_n: int = 32768
    polish_steps: int = 3

    nonbp_tau_route: float | None = None
    dist_head_scale: float | None = None
    dmh_heads: int = 32
    dmh_decay: float | None = None
    dmh_bi_heads: int = 64
    dmh_bi_decay: float | None = None
    dmh_scale: float | None = None

    train_bf16: bool = True
    compile_train: bool = True


def smooth_softsign(x: torch.Tensor, delta: float | None = None) -> torch.Tensor:
    d = (1.0 / float(x.shape[-1])) if delta is None else delta
    return x / (torch.sqrt(x * x + d) + 1.0)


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


def apply_complex_spiral(x: torch.Tensor, block_size: int = 512) -> torch.Tensor:
    B, T, D = x.shape
    n_pairs = D // 2
    if T <= 512:
        C, S = _get_spiral_mats(T, n_pairs, x.device, block_size=block_size, dtype=torch.float32)
        u = x[..., 0::2].permute(2, 1, 0)
        v = x[..., 1::2].permute(2, 1, 0)
        u_out = (torch.bmm(C, u) - torch.bmm(S, v)).permute(2, 1, 0)
        v_out = (torch.bmm(S, u) + torch.bmm(C, v)).permute(2, 1, 0)
        return torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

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
    e_prev = torch.cat([torch.zeros_like(e_seq[:, :1, :]), e_seq[:, :-1, :]], dim=1)
    pair_bind = smooth_softsign(e_seq * e_prev, delta=1.0 / float(D))
    z_fast = F.normalize(s_seq[..., :d_fast] + (2.0 / math.sqrt(float(d_fast))) * pair_bind[..., :d_fast], dim=-1)
    v_fast = z_fast - torch.cat([torch.zeros_like(z_fast[:, :1, :]), z_fast[:, :-1, :]], dim=1)
    a_fast = v_fast - torch.cat([torch.zeros_like(v_fast[:, :1, :]), v_fast[:, :-1, :]], dim=1)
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
    B, T, D = e_seq.shape
    dt = C_sp.dtype
    u, v = e_seq[..., 0::2].permute(2, 1, 0).to(dt), e_seq[..., 1::2].permute(2, 1, 0).to(dt)
    u_out = (torch.bmm(C_sp, u) - torch.bmm(S_sp, v)).float().permute(2, 1, 0)
    v_out = (torch.bmm(S_sp, u) + torch.bmm(C_sp, v)).float().permute(2, 1, 0)
    s_seq = torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

    tau_flow, _, _ = build_local_flow(s_seq, e_seq)
    d_fl, K_hub = tau_flow.shape[-1], C_portal.shape[0]
    tau_portal, _, hub_couple = _portal_params(K_hub, d_fl)
    split = (d_fl * 3) // 4
    tf_flat = tau_flow.reshape(-1, d_fl)
    ks = tf_flat[:, :split] @ C_portal[:, :split].T - 0.5 * F.relu(-(tf_flat[:, split:] @ C_portal[:, split:].T))
    w_hub = F.softmax(ks.view(B, T, K_hub) / tau_portal, dim=-1).to(M_c.dtype)
    A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
    coupled = torch.bmm(A_hub, tau_flow.to(M_c.dtype)).float()
    return F.normalize(tau_flow + hub_couple * coupled, dim=-1)


def _train_assign_pure(
    fl_f: torch.Tensor,
    inv_V: torch.Tensor,
    M_inv_V: torch.Tensor,
    const_term: torch.Tensor,
    Q_r1: torch.Tensor | None,
    M_Q_r1: torch.Tensor | None,
    use_bf16: bool,
) -> torch.Tensor:
    if use_bf16:
        Xb = fl_f.bfloat16()
        X_sq = ((Xb * Xb) @ inv_V.bfloat16().T).float()
        X_M = (Xb @ M_inv_V.bfloat16().T).float()
        if Q_r1 is not None:
            XQ = (Xb @ Q_r1.bfloat16().T).float()
            scores = -0.5 * (X_sq - 2.0 * X_M - XQ * XQ + 2.0 * XQ * M_Q_r1.unsqueeze(0)) + const_term.unsqueeze(0)
        else:
            scores = -0.5 * (X_sq - 2.0 * X_M) + const_term.unsqueeze(0)
    else:
        X_sq = (fl_f * fl_f) @ inv_V.T
        X_M = fl_f @ M_inv_V.T
        if Q_r1 is not None:
            XQ = fl_f @ Q_r1.T
            scores = -0.5 * (X_sq - 2.0 * X_M - XQ * XQ + 2.0 * XQ * M_Q_r1.unsqueeze(0)) + const_term.unsqueeze(0)
        else:
            scores = -0.5 * (X_sq - 2.0 * X_M) + const_term.unsqueeze(0)
    return scores.argmax(dim=-1)


_COMPILED_TRAIN_CACHE: dict[bool, tuple] = {}


def _get_compiled_train_fns(use_bf16: bool):
    cached = _COMPILED_TRAIN_CACHE.get(use_bf16)
    if cached is not None:
        return cached
    asg_fn = lambda *a: _train_assign_pure(*a, use_bf16=use_bf16)
    try:
        res = (torch.compile(_train_encode_pure, mode="default"), torch.compile(asg_fn, mode="default"))
    except Exception:
        res = (_train_encode_pure, asg_fn)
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


_HASH_SEEDS: tuple[tuple[int, int], ...] = (
    (-4658895280553007687, -7723592293110705685),
    (-7046029254386353131, -4417276706812531889),
    (5871781006564002453, 2862933555777941757),
)


class GPU2BitAdmissionFilter:
    """Race-free 2-bit packed conservative Count-Min admission filter."""

    def __init__(self, num_slots_pow2: int = 28, num_hashes: int = 2, device: torch.device | None = None):
        assert 1 <= num_hashes <= len(_HASH_SEEDS)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_slots_pow2 = num_slots_pow2
        self.num_hashes = num_hashes
        self.num_slots = 1 << num_slots_pow2
        self.slot_mask = self.num_slots - 1
        self.table = torch.zeros((max(1, self.num_slots >> 2),), dtype=torch.uint8, device=self.device)
        self.pending_singletons = 0

    def reset(self):
        self.table.zero_()
        self.pending_singletons = 0

    def _hash(self, keys: torch.Tensor, h_idx: int) -> torch.Tensor:
        c1, c2 = _HASH_SEEDS[h_idx]
        k = keys.to(torch.int64)
        k = (k ^ ((k >> 30) & 0x3FFFFFFFF)) * c1
        k = (k ^ ((k >> 27) & 0x7FFFFFFFF)) * c2
        k = k ^ ((k >> 31) & 0x1FFFFFFFF)
        return (k & self.slot_mask).to(torch.int64)

    @torch.no_grad()
    def _write_lane_max(self, slots: torch.Tensor, vals: torch.Tensor):
        vals_i32 = vals.to(torch.int32)
        for lane in range(4):
            m = (slots & 3) == lane
            if not m.any():
                continue
            b_idx = slots[m] >> 2
            v_lane = vals_i32[m]
            ub, inv = torch.unique(b_idx, return_inverse=True)
            shift = lane << 1
            cur_bytes = self.table[ub].to(torch.int32)
            lane_max = ((cur_bytes >> shift) & 0x03).to(torch.int32)
            lane_max.scatter_reduce_(0, inv, v_lane, reduce="amax", include_self=True)
            mask_clr = (~(0x03 << shift)) & 0xFF
            self.table[ub] = ((cur_bytes & mask_clr) | ((lane_max & 0x03) << shift)).to(torch.uint8)

    @torch.no_grad()
    def query_and_admit(self, unique_keys: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if unique_keys.numel() == 0:
            return torch.empty((0,), dtype=torch.bool, device=self.device), counts.to(torch.int32)

        h_slots = [self._hash(unique_keys, j) for j in range(self.num_hashes)]
        cur_vals = [
            ((self.table[s >> 2].to(torch.int32) >> ((s & 3).to(torch.int32) << 1)) & 0x03).to(torch.int32)
            for s in h_slots
        ]
        cur_min = cur_vals[0]
        for cv in cur_vals[1:]:
            cur_min = torch.minimum(cur_min, cv)

        cnt_i = counts.to(torch.int32)
        new_min = torch.clamp(cur_min + cnt_i, max=2).to(torch.int32)
        need_upd = new_min > cur_min
        if need_upd.any():
            for j in range(self.num_hashes):
                upd_j = need_upd & (cur_vals[j] < new_min)
                if upd_j.any():
                    self._write_lane_max(h_slots[j][upd_j], new_min[upd_j])

        n_0_to_1 = int(((cur_min == 0) & (new_min == 1)).sum().item())
        was_1_to_2 = (cur_min == 1) & (new_min >= 2)
        n_1_to_2 = int(was_1_to_2.sum().item())
        self.pending_singletons = max(0, self.pending_singletons + n_0_to_1 - n_1_to_2)
        return new_min >= 2, torch.where(was_1_to_2, cnt_i + 1, cnt_i)


class GPUSortedNGramTable:
    def __init__(
        self,
        device: torch.device,
        max_entries: int,
        track_mkn: bool = False,
        use_admission: bool = False,
        num_slots_pow2: int = 28,
        num_hashes: int = 2,
    ):
        self.dev = device
        self.max_entries = max_entries
        self.track_mkn = track_mkn
        self.use_admission = use_admission
        self.filter = (
            GPU2BitAdmissionFilter(num_slots_pow2=num_slots_pow2, num_hashes=num_hashes, device=device)
            if use_admission
            else None
        )
        self.full_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
        self.full_c = torch.empty((0,), dtype=torch.float32, device=self.dev)
        self.ctx_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
        self.ctx_tot = torch.empty((0,), dtype=torch.float32, device=self.dev)
        self.mkn_D = (0.5, 1.0, 1.5)
        self.kn_D_est = 0.5
        self._pre_prune_kn_D: float | None = None
        self.ps1 = self.ps2 = self.ps3 = None
        self._buf: list[torch.Tensor] = []

    def state_dict(self) -> dict:
        self.flush()
        return {
            "full_k": self.full_k.cpu(),
            "full_c": self.full_c.cpu(),
            "ctx_k": self.ctx_k.cpu(),
            "ctx_tot": self.ctx_tot.cpu(),
            "pending_singletons": self.filter.pending_singletons if self.filter is not None else 0,
            "pre_prune_kn_D": self._pre_prune_kn_D,
        }

    def load_state_dict(self, sd: dict):
        self._buf.clear()
        self.full_k, self.full_c = sd["full_k"].to(self.dev), sd["full_c"].to(self.dev)
        self.ctx_k, self.ctx_tot = sd["ctx_k"].to(self.dev), sd["ctx_tot"].to(self.dev)
        self._pre_prune_kn_D = sd.get("pre_prune_kn_D", None)
        if self.filter is not None:
            self.filter.reset()
            self.filter.pending_singletons = int(sd.get("pending_singletons", 0))
        self._build_mkn_cache()

    def push(self, keys: torch.Tensor):
        if keys.numel() > 0:
            self._buf.append(keys)

    @torch.no_grad()
    def _build_mkn_cache(self):
        c = self.full_c
        if c.numel() > 0:
            pending = float(self.filter.pending_singletons) if self.filter is not None else 0.0
            n1 = float((c == 1.0).sum().item()) + pending
            n2 = float((c == 2.0).sum().item())
            if not self.use_admission and self._pre_prune_kn_D is not None:
                self.kn_D_est = self._pre_prune_kn_D
            else:
                self.kn_D_est = max(1e-3, min(1.0 - 1e-3, (n1 / (n1 + 2.0 * n2)) if (n1 > 0.0 and n2 > 0.0) else 0.5))
        else:
            n1 = n2 = 0.0
            self.kn_D_est = 0.5

        if not self.track_mkn or c.numel() == 0:
            self.ps1 = self.ps2 = self.ps3 = None
            self.mkn_D = (0.5, 1.0, 1.5)
            return
        n3, n4 = float((c == 3.0).sum().item()), float((c == 4.0).sum().item())
        Y = max(1e-3, min(1.0 - 1e-3, (n1 / (n1 + 2.0 * n2)) if (n1 > 0.0 and n2 > 0.0) else 0.5))
        D1 = max(1e-3, min(0.99, (1.0 - 2.0 * Y * (n2 / max(1.0, n1))) if n1 > 0 else Y))
        D2 = max(1e-3, min(1.99, (2.0 - 3.0 * Y * (n3 / max(1.0, n2))) if n2 > 0 else min(1.5, 2.0 * Y)))
        D3 = max(1e-3, min(2.99, (3.0 - 4.0 * Y * (n4 / max(1.0, n3))) if n3 > 0 else min(2.5, 3.0 * Y)))
        self.mkn_D = (D1, D2, D3)
        z = torch.zeros((1,), device=self.dev, dtype=torch.int32)
        self.ps1 = torch.cat([z, torch.cumsum((c == 1.0).int(), dim=0)])
        self.ps2 = torch.cat([z, torch.cumsum((c == 2.0).int(), dim=0)])
        self.ps3 = torch.cat([z, torch.cumsum((c >= 3.0).int(), dim=0)])

    @torch.no_grad()
    def flush(self, prune: bool = True, build_ctx: bool = True):
        if self._buf:
            new_k = torch.cat(self._buf, dim=0)
            self._buf.clear()
            uk, uc = torch.unique(new_k, return_counts=True)
            del new_k
            if self.use_admission:
                admit_mask, eff_c = self.filter.query_and_admit(uk, uc)
                uk = uk[admit_mask]
                uc_f = eff_c[admit_mask].float()
            else:
                uc_f = uc.float()
            if uk.numel() > 0:
                if self.full_k.numel() == 0:
                    self.full_k, self.full_c = uk, uc_f
                else:
                    all_k, all_c = torch.cat([self.full_k, uk]), torch.cat([self.full_c, uc_f])
                    self.full_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
                    self.full_c = torch.empty((0,), dtype=torch.float32, device=self.dev)
                    order = torch.argsort(all_k)
                    all_k_s, all_c_s = all_k[order], all_c[order]
                    del all_k, all_c, order
                    uniq_k, inv = torch.unique_consecutive(all_k_s, return_inverse=True)
                    uniq_c = torch.zeros(uniq_k.shape[0], device=self.dev, dtype=torch.float32)
                    uniq_c.index_add_(0, inv, all_c_s)
                    self.full_k, self.full_c = uniq_k, uniq_c

        if prune and self.full_k.shape[0] > self.max_entries:
            if not self.use_admission and self._pre_prune_kn_D is None and self.full_c.numel() > 0:
                n1_p = float((self.full_c == 1.0).sum().item())
                n2_p = float((self.full_c == 2.0).sum().item())
                if n1_p > 0.0 and n2_p > 0.0:
                    self._pre_prune_kn_D = max(1e-3, min(1.0 - 1e-3, n1_p / (n1_p + 2.0 * n2_p)))
            _, top_idx = torch.topk(self.full_c, k=self.max_entries, sorted=False)
            order = torch.sort(top_idx).values
            self.full_k, self.full_c = self.full_k[order], self.full_c[order]

        if build_ctx and self.full_k.numel() > 0:
            ck, inv = torch.unique_consecutive(self.full_k >> 16, return_inverse=True)
            ct = torch.zeros(ck.shape[0], device=self.dev, dtype=torch.float32)
            ct.index_add_(0, inv, self.full_c)
            self.ctx_k, self.ctx_tot = ck, ct
            self._build_mkn_cache()

    @torch.no_grad()
    def _lookup_range(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        ctx_query = ctx_query.contiguous()
        N = ctx_query.shape[0]
        pos_c = torch.searchsorted(self.ctx_k, ctx_query).clamp(max=self.ctx_k.numel() - 1)
        hit_c = valid_mask & (self.ctx_k[pos_c] == ctx_query)
        tot = torch.where(hit_c, self.ctx_tot[pos_c], 0.0)
        lh = torch.searchsorted(self.full_k, torch.cat([ctx_query << 16, (ctx_query + 1) << 16]).contiguous())
        lo, hi = lh[:N], lh[N:]
        full_q = ((ctx_query << 16) | target).contiguous()
        pos_f = torch.searchsorted(self.full_k, full_q).clamp(max=self.full_k.numel() - 1)
        c_hit = torch.where(hit_c & (self.full_k[pos_f] == full_q), self.full_c[pos_f], 0.0)
        return c_hit, tot, hit_c, lo, hi

    @torch.no_grad()
    def lookup_probs_and_fert(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        if self.ctx_k.numel() == 0:
            z = torch.zeros_like(target, dtype=torch.float32)
            return z, z, z
        c_hit, tot, hit_c, lo, hi = self._lookup_range(ctx_query, target, valid_mask)
        return c_hit, tot, torch.where(hit_c, (hi - lo).clamp(min=0).float(), 0.0)

    @torch.no_grad()
    def lookup_probs_and_mkn_fert(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        if self.ctx_k.numel() == 0 or self.ps1 is None:
            z = torch.zeros_like(target, dtype=torch.float32)
            return z, z, z, z, z
        c_hit, tot, hit_c, lo, hi = self._lookup_range(ctx_query, target, valid_mask)
        return (
            c_hit, tot,
            torch.where(hit_c, (self.ps1[hi] - self.ps1[lo]).float(), 0.0),
            torch.where(hit_c, (self.ps2[hi] - self.ps2[lo]).float(), 0.0),
            torch.where(hit_c, (self.ps3[hi] - self.ps3[lo]).float(), 0.0),
        )

    @torch.no_grad()
    def lookup_probs(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        c_hit, tot, _ = self.lookup_probs_and_fert(ctx_query, target, valid_mask)
        return torch.where(tot > 0.0, c_hit / tot.clamp(min=1.0), 0.0), tot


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
        assert cfg.vocab_size <= 65535, "16-bit n-gram packing requires vocab_size <= 65535"
        self.cfg, self.dev = cfg, torch.device(cfg.device)
        V, dr = cfg.vocab_size, cfg.d_rand
        d_flow = 3 * (dr // 2)
        self.dmh_scale = (2.0 * math.log(max(2, V - 1))) if cfg.dmh_scale is None else cfg.dmh_scale
        self.tau_route = math.sqrt(3.0 / (4.0 * float(dr))) if cfg.nonbp_tau_route is None else cfg.nonbp_tau_route

        self.causal_off = 3
        self.ring_init_trigger = math.ceil(2.0 * cfg.k_flow * math.log(max(2, cfg.k_flow))) if cfg.ring_init_trigger is None else cfg.ring_init_trigger
        valid_per_step = cfg.batch_size * max(1, cfg.block_size - self.causal_off)
        self.reproj_interval = max(1, (4 * cfg.kvars_sub_n) // valid_per_step) if cfg.reproj_interval is None else cfg.reproj_interval

        g = torch.Generator(device=self.dev).manual_seed(cfg.seed)
        self.E_rand = F.normalize(torch.randn((V, dr), generator=g, device=self.dev), dim=-1)
        self.E_val_extra = F.normalize(torch.randn((V, dr), generator=g, device=self.dev), dim=-1)
        self.C_portal = F.normalize(torch.randn((cfg.k_hub, d_flow), generator=g, device=self.dev), dim=-1)
        g_prev = torch.Generator(device=self.dev).manual_seed(cfg.seed + 313)
        self.E_rand_prev = F.normalize(torch.randn((V, dr), generator=g_prev, device=self.dev), dim=-1)

        self.U_sem, self.V_sem = sppmi_uv
        eta_d, eta_val = 1.0 / math.sqrt(float(dr)), 0.25
        self.dmh_prior_lam = 1.0 - 2.0 * eta_val
        self.E_base = F.normalize(math.sqrt(1.0 - eta_d) * self.U_sem + math.sqrt(eta_d) * self.E_rand, dim=-1)
        self.E_val_dmh = F.normalize(math.sqrt(eta_val) * self.V_sem + math.sqrt(1.0 - eta_val) * self.E_val_extra, dim=-1)

        self.M_flow = self.V_flow = self.w_flow = self.r1_flow = self._kvars_cache = None
        self.flow_cnt = self.flow_probs = None

        self.uni_cnt = torch.full((V,), 0.5, device=self.dev)
        _, assign, _ = kmeans_v11(
            self.U_sem, k=cfg.k_wcls, sub_n=min(cfg.v11_sub_n, V), metric="spherical",
            polish_steps=cfg.polish_steps, return_assign=True, half_x=True, use_graph=(self.dev.type == "cuda"),
        )
        self.word_cls = assign.long()

        cap = cfg.nonbp_ring_tokens
        self.ring_flow = torch.empty((cap, d_flow), device=self.dev, dtype=torch.float16)
        self.ring_y = torch.empty((cap,), device=self.dev, dtype=torch.long)
        self.ring_ptr = self.ring_len = 0

        mx = cfg.nonbp_max_ngrams
        self.t_bi = GPUSortedNGramTable(self.dev, max(mx, 16_000_000), track_mkn=True)
        self.t_tri = GPUSortedNGramTable(self.dev, max(mx, 16_000_000), track_mkn=True)
        self.t_quad = GPUSortedNGramTable(self.dev, max(mx, 12_000_000), track_mkn=True, use_admission=True)
        self.t_cls_tri = GPUSortedNGramTable(self.dev, mx)
        self.t_cls_quad = GPUSortedNGramTable(self.dev, max(mx, 12_000_000))
        self.t_cls_bi2 = GPUSortedNGramTable(self.dev, min(mx, 4_000_000))
        self.t_skip_tr = GPUSortedNGramTable(self.dev, max(mx, 12_000_000))
        self.t_cls_quad_mid = GPUSortedNGramTable(self.dev, max(mx, 12_000_000))
        self.t_skip_tr_end = GPUSortedNGramTable(self.dev, max(mx, 12_000_000))
        self.t_five = GPUSortedNGramTable(self.dev, max(mx, 12_000_000), track_mkn=True, use_admission=True)

        self.p_cont: torch.Tensor | None = None
        self.kn_D: dict[str, float] = {}
        self._dirty_eval_cache = True
        self._fast_eval_cache = None

    def _all_tables(self) -> tuple[GPUSortedNGramTable, ...]:
        return (
            self.t_bi, self.t_tri, self.t_quad,
            self.t_cls_tri, self.t_cls_quad, self.t_cls_bi2, self.t_skip_tr,
            self.t_cls_quad_mid, self.t_skip_tr_end, self.t_five,
        )

    def _ngram_dict(self) -> dict[str, GPUSortedNGramTable]:
        return {
            "t_bi": self.t_bi, "t_tri": self.t_tri, "t_quad": self.t_quad,
            "t_cls_tri": self.t_cls_tri, "t_cls_quad": self.t_cls_quad, "t_cls_bi2": self.t_cls_bi2,
            "t_skip_tr": self.t_skip_tr, "t_cls_quad_mid": self.t_cls_quad_mid, "t_skip_tr_end": self.t_skip_tr_end,
            "t_five": self.t_five,
        }

    @staticmethod
    def _hash4(w_2, w0, w1):
        return ((w_2 * 1315423911) ^ (w0 * 2654435761) ^ (w1 * 2246822519)) & ((1 << 46) - 1)

    @staticmethod
    def _hash5(w_3, w_2, w0, w1):
        return ((w_3 * 2654435761) ^ (w_2 * 2246822519) ^ (w0 * 3266489917) ^ (w1 * 668265263)) & ((1 << 46) - 1)

    def _build_ngram_keys(self, w_3, w_2, w0, w1):
        c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]
        return [
            w1, (w0 << 16) | w1, self._hash4(w_2, w0, w1),
            (c0_256 << 16) | w1, (c_2_256 << 32) | (w0 << 16) | w1,
            (c0_256 << 16) | c1_256, (w_2 << 16) | w1,
            (w_2 << 24) | (c0_256 << 16) | w1, (w_2 << 16) | w0,
            self._hash5(w_3, w_2, w0, w1),
        ]

    def state_dict(self) -> dict:
        self.flush_all_ngrams()
        return {
            "cfg": self.cfg, "uni_cnt": self.uni_cnt.cpu(),
            "M_flow": self.M_flow.cpu() if self.M_flow is not None else None,
            "V_flow": self.V_flow.cpu() if self.V_flow is not None else None,
            "w_flow": self.w_flow.cpu() if self.w_flow is not None else None,
            "r1_flow": tuple(t.cpu() for t in self.r1_flow) if self.r1_flow is not None else None,
            "flow_cnt": self.flow_cnt.cpu() if self.flow_cnt is not None else None,
            "C_portal": self.C_portal.cpu(), "word_cls": self.word_cls.cpu(),
            "ring_flow": self.ring_flow[:self.ring_len].cpu(), "ring_y": self.ring_y[:self.ring_len].cpu(),
            "ring_ptr": self.ring_ptr, "ring_len": self.ring_len,
            "ngrams": {k: tbl.state_dict() for k, tbl in self._ngram_dict().items()},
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
        self.word_cls = state["word_cls"].to(self.dev)
        rlen = self.ring_len = state["ring_len"]
        self.ring_ptr = state["ring_ptr"]
        if rlen > 0:
            self.ring_flow[:rlen].copy_(state["ring_flow"].to(self.dev))
            self.ring_y[:rlen].copy_(state["ring_y"].to(self.dev))
        for name, tbl in self._ngram_dict().items():
            if name in state.get("ngrams", {}):
                tbl.load_state_dict(state["ngrams"][name])
        self.flow_probs = self.p_cont = None
        self.kn_D = {}
        self._dirty_eval_cache, self._fast_eval_cache = True, None

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"[CHECKPOINT] Saved NonBP model state to {path} ({os.path.getsize(path)/1e6:.1f} MB)")

    def load_checkpoint(self, path: str):
        self.load_state_dict(torch.load(path, map_location=self.dev, weights_only=False))
        print(f"[CHECKPOINT] Loaded NonBP model state from {path}")

    @staticmethod
    def _krein_score(A, B):
        split = (A.shape[-1] * 3) // 4
        return A[..., :split] @ B[..., :split].T - 0.5 * F.relu(-(A[..., split:] @ B[..., split:].T))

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
        X_sq = (X * X) @ c["inv_V"].T
        X_M = X @ c["M_inv_V"].T
        if c["Q_r1"] is not None:
            XQ = X @ c["Q_r1"].T
            scores = -0.5 * (X_sq - 2.0 * X_M - XQ * XQ + 2.0 * XQ * c["M_Q_r1"].unsqueeze(0)) + c["const_term"].unsqueeze(0)
        else:
            scores = -0.5 * (X_sq - 2.0 * X_M) + c["const_term"].unsqueeze(0)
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
        cls_bx = self.word_cls[bx]

        self.t_bi.push((bx.reshape(-1) << 16) | by_flat)
        if T >= 2:
            w0, w1, wt = bx[:, :-1].reshape(-1), bx[:, 1:].reshape(-1), by[:, 1:].reshape(-1)
            c0, c1 = cls_bx[:, :-1].reshape(-1), cls_bx[:, 1:].reshape(-1)
            self.t_tri.push((w0 << 32) | (w1 << 16) | wt)
            self.t_cls_tri.push((c0 << 32) | (w1 << 16) | wt)
            self.t_cls_bi2.push((c0 << 32) | (c1 << 16) | wt)
        if T >= 3:
            w_2, w0_q, w1_q, wt_q = bx[:, :-2].reshape(-1), bx[:, 1:-1].reshape(-1), bx[:, 2:].reshape(-1), by[:, 2:].reshape(-1)
            c_2, c0_q = cls_bx[:, :-2].reshape(-1), cls_bx[:, 1:-1].reshape(-1)
            self.t_quad.push((self._hash4(w_2, w0_q, w1_q) << 16) | wt_q)
            self.t_cls_quad.push((c_2 << 48) | (w0_q << 32) | (w1_q << 16) | wt_q)
            self.t_skip_tr.push((w_2 << 32) | (w1_q << 16) | wt_q)
            self.t_cls_quad_mid.push((w_2 << 40) | (c0_q << 32) | (w1_q << 16) | wt_q)
            self.t_skip_tr_end.push((w_2 << 32) | (w0_q << 16) | wt_q)
        if T >= 4:
            self.t_five.push((self._hash5(bx[:, :-3].reshape(-1), bx[:, 1:-2].reshape(-1), bx[:, 2:-1].reshape(-1), bx[:, 3:].reshape(-1)) << 16) | by[:, 3:].reshape(-1))

        if self.M_flow is None:
            if self.ring_len >= self.ring_init_trigger:
                self.rebuild_clusters_from_ring()
        else:
            kc = self._kvars_cache
            top_i = assign_fn(fl_f, kc["inv_V"], kc["M_inv_V"], kc["const_term"], kc["Q_r1"], kc["M_Q_r1"])
            self.flow_cnt.view(-1).index_add_(0, top_i * V + yy_f, torch.ones_like(yy_f, dtype=torch.float32))

        if step % self.reproj_interval == 0:
            self.reproject_step()

        flush_interval = min(128, max(1, self.cfg.nonbp_max_ngrams // max(1, self.cfg.batch_size * self.cfg.block_size)))
        if step % flush_interval == 0:
            for tbl in self._all_tables():
                tbl.flush(prune=(tbl.full_k.shape[0] > int(1.20 * tbl.max_entries)), build_ctx=False)
        self._dirty_eval_cache, self._fast_eval_cache = True, None

    @torch.no_grad()
    def flush_all_ngrams(self):
        for tbl in self._all_tables():
            tbl.flush(prune=True, build_ctx=True)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()


def train_nonbp_model(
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
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return m, dt


def load_or_train_nonbp_model(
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
    m, dt = train_nonbp_model(cfg, sppmi_uv, label=label, model_cls=model_cls)
    m.save_checkpoint(ckpt_path)
    return m, dt