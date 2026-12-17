from dataclasses import dataclass
import math
import os
import time
import zlib
import torch
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kmeans_v11,
    kvars_fit,
    kvars_reproject_step,
    triton_reproject_engine_step,
)
import parts.utils as utils


EXPERT_NAMES = (
    "uni", "macro", "flow", "micro", "dist", "wcls_bi", "skip", "bi", "tri", "quad",
    "flow_soft_0.12", "flow_sharp_0.035", "tok_flow_0.035", "tok_rec", "dmh32", "dmh64_bi",
    "cls_tri", "cls_tri_sym", "cls64_tri", "cls_quad", "cls64_quad", "cls_bi2", "skip_tr",
    "bi_sm", "tri_sm", "quad_sm", "flow_topic", "doc_uni", "tri_hb", "quad_hb",
    "p_cont",
    "bi_kn", "tri_kn", "quad_kn",
    "cls_tri_kn", "cls_quad_kn", "cls_quad_mid_kn", "skip_tr_kn", "skip_tr_end_kn",
    "tok_rec_soft",
    "five_kn_c2", "tok_ctx_wb_rec",
)
EXPERT_IDX: dict[str, int] = {name: i for i, name in enumerate(EXPERT_NAMES)}

META_NAMES = (
    "pos", "c_bi", "c_tr", "c_qd",
    "agree_1_ctx", "agree_bi_ctx", "agree_1_base", "max_att_ctx", "dmh1_norm",
)
META_IDX: dict[str, int] = {name: i for i, name in enumerate(META_NAMES)}

DEFAULT_AGREE_COLS: list[int] = [
    META_IDX["agree_1_ctx"],
    META_IDX["agree_bi_ctx"],
    META_IDX["agree_1_base"],
]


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

    k_macro: int = 256
    k_flow: int = 384
    k_micro_max: int = 256
    k_hub: int = 16
    k_wcls: int = 256

    max_iters: int = 2500
    eval_interval: int = 500
    calib_iters: int = 8
    eval_iters: int = 16
    reproj_interval: int | None = None   # None -> Theorem 36 Subsample horizon 4 * N_sub / (B * (T - off))
    ring_init_trigger: int | None = None # None -> Theorem 34 Occupancy bound ceil(2 * K_max * ln(K_max))
    v11_sub_n: int = 16384
    kvars_sub_n: int = 32768
    polish_steps: int = 3

    nonbp_tau_route: float | None = None # None -> sqrt(3 / (4 * d_rand))
    dist_head_scale: float | None = None
    dmh_heads: int = 32
    dmh_decay: float | None = None       # None -> Theorem 23 horizon decay 1 - 1/T
    dmh_bi_heads: int = 64
    dmh_bi_decay: float | None = None    # None -> Theorem 23 horizon decay 1 - 1/(2T)
    dmh_scale: float | None = None       # None -> Theorem 12 scale 2 * ln(V - 1)

    train_bf16: bool = True
    compile_train: bool = True


@dataclass
class DecodeState:
    t_cur: int
    s_prev: torch.Tensor
    zf_prev: torch.Tensor
    vf_prev: torch.Tensor
    hub_acc: torch.Tensor
    e_last: torch.Tensor
    w_3: torch.Tensor
    w_2: torch.Tensor
    w0: torch.Tensor
    w1: torch.Tensor
    tok_0: torch.Tensor
    fl_hist: torch.Tensor
    rep_base_hist: torch.Tensor
    rep_ctx_hist: torch.Tensor
    tok_next_hist: torch.Tensor
    fl_curr: torch.Tensor
    rep_base_curr: torch.Tensor
    rep_ctx_curr: torch.Tensor
    S_1: torch.Tensor
    k_last_1: torch.Tensor
    hid_last_1: torch.Tensor
    beta_last_1: torch.Tensor
    S_bi: torch.Tensor
    k_last_bi: torch.Tensor
    hid_last_bi: torch.Tensor
    beta_last_bi: torch.Tensor
    P_all: torch.Tensor
    meta_c: torch.Tensor
    min_d2: torch.Tensor

    def expand(self, k: int) -> "DecodeState":
        def rep(t: torch.Tensor) -> torch.Tensor:
            return t.repeat(k, *([1] * (t.ndim - 1)))
        return DecodeState(
            t_cur=self.t_cur,
            s_prev=rep(self.s_prev), zf_prev=rep(self.zf_prev), vf_prev=rep(self.vf_prev),
            hub_acc=rep(self.hub_acc), e_last=rep(self.e_last),
            w_3=rep(self.w_3), w_2=rep(self.w_2), w0=rep(self.w0), w1=rep(self.w1), tok_0=rep(self.tok_0),
            fl_hist=rep(self.fl_hist), rep_base_hist=rep(self.rep_base_hist),
            rep_ctx_hist=rep(self.rep_ctx_hist), tok_next_hist=rep(self.tok_next_hist),
            fl_curr=rep(self.fl_curr), rep_base_curr=rep(self.rep_base_curr), rep_ctx_curr=rep(self.rep_ctx_curr),
            S_1=rep(self.S_1), k_last_1=rep(self.k_last_1), hid_last_1=rep(self.hid_last_1), beta_last_1=rep(self.beta_last_1),
            S_bi=rep(self.S_bi), k_last_bi=rep(self.k_last_bi), hid_last_bi=rep(self.hid_last_bi), beta_last_bi=rep(self.beta_last_bi),
            P_all=rep(self.P_all), meta_c=rep(self.meta_c), min_d2=rep(self.min_d2),
        )

    def select(self, idx: torch.Tensor) -> "DecodeState":
        return DecodeState(
            t_cur=self.t_cur,
            s_prev=self.s_prev[idx], zf_prev=self.zf_prev[idx], vf_prev=self.vf_prev[idx],
            hub_acc=self.hub_acc[idx], e_last=self.e_last[idx],
            w_3=self.w_3[idx], w_2=self.w_2[idx], w0=self.w0[idx], w1=self.w1[idx], tok_0=self.tok_0[idx],
            fl_hist=self.fl_hist[idx], rep_base_hist=self.rep_base_hist[idx],
            rep_ctx_hist=self.rep_ctx_hist[idx], tok_next_hist=self.tok_next_hist[idx],
            fl_curr=self.fl_curr[idx], rep_base_curr=self.rep_base_curr[idx], rep_ctx_curr=self.rep_ctx_curr[idx],
            S_1=self.S_1[idx].clone(), k_last_1=self.k_last_1[idx], hid_last_1=self.hid_last_1[idx], beta_last_1=self.beta_last_1[idx],
            S_bi=self.S_bi[idx].clone(), k_last_bi=self.k_last_bi[idx], hid_last_bi=self.hid_last_bi[idx], beta_last_bi=self.beta_last_bi[idx],
            P_all=self.P_all[idx], meta_c=self.meta_c[idx], min_d2=self.min_d2[idx],
        )


@dataclass
class FastDecodeState:
    t_cur: int
    s_prev: torch.Tensor
    zf_prev: torch.Tensor
    vf_prev: torch.Tensor
    hub_acc: torch.Tensor
    e_last: torch.Tensor
    w_3: torch.Tensor
    w_2: torch.Tensor
    w0: torch.Tensor
    w1: torch.Tensor

    p_fl_T: torch.Tensor
    p_rep_base_T: torch.Tensor
    p_rep_ctx_T: torch.Tensor
    p_tok0: torch.Tensor
    p_tok_next: torch.Tensor
    p_len: int

    g_fl_hist: torch.Tensor
    g_rep_base_hist: torch.Tensor
    g_rep_ctx_hist: torch.Tensor
    g_tok_next_hist: torch.Tensor

    fl_curr: torch.Tensor
    rep_base_curr: torch.Tensor
    rep_ctx_curr: torch.Tensor

    S_1_base: torch.Tensor
    S_bi_base: torch.Tensor
    mod_h1: torch.Tensor | None
    mod_S1: torch.Tensor | None
    mod_hbi: torch.Tensor | None
    mod_Sbi: torch.Tensor | None
    mod_step: int

    k_last_1: torch.Tensor
    hid_last_1: torch.Tensor
    beta_last_1: torch.Tensor
    k_last_bi: torch.Tensor
    hid_last_bi: torch.Tensor
    beta_last_bi: torch.Tensor

    p_mix: torch.Tensor
    meta_c: torch.Tensor
    min_d2: torch.Tensor

    def init_lookahead(self, k_root: int, max_steps: int, dh: int) -> "FastDecodeState":
        def rep(t: torch.Tensor) -> torch.Tensor:
            return t.repeat(k_root, *([1] * (t.ndim - 1)))

        dev = self.s_prev.device
        return FastDecodeState(
            t_cur=self.t_cur,
            s_prev=rep(self.s_prev), zf_prev=rep(self.zf_prev), vf_prev=rep(self.vf_prev),
            hub_acc=rep(self.hub_acc), e_last=rep(self.e_last),
            w_3=rep(self.w_3), w_2=rep(self.w_2), w0=rep(self.w0), w1=rep(self.w1),
            p_fl_T=self.p_fl_T, p_rep_base_T=self.p_rep_base_T,
            p_rep_ctx_T=self.p_rep_ctx_T, p_tok0=self.p_tok0, p_tok_next=self.p_tok_next, p_len=self.p_len,
            g_fl_hist=rep(self.g_fl_hist), g_rep_base_hist=rep(self.g_rep_base_hist),
            g_rep_ctx_hist=rep(self.g_rep_ctx_hist), g_tok_next_hist=rep(self.g_tok_next_hist),
            fl_curr=rep(self.fl_curr), rep_base_curr=rep(self.rep_base_curr), rep_ctx_curr=rep(self.rep_ctx_curr),
            S_1_base=self.S_1_base, S_bi_base=self.S_bi_base,
            mod_h1=torch.full((k_root, max_steps), -1, device=dev, dtype=torch.long),
            mod_S1=torch.empty((k_root, max_steps, dh, dh), device=dev, dtype=torch.float32),
            mod_hbi=torch.full((k_root, max_steps), -1, device=dev, dtype=torch.long),
            mod_Sbi=torch.empty((k_root, max_steps, dh, dh), device=dev, dtype=torch.float32),
            mod_step=0,
            k_last_1=rep(self.k_last_1), hid_last_1=rep(self.hid_last_1), beta_last_1=rep(self.beta_last_1),
            k_last_bi=rep(self.k_last_bi), hid_last_bi=rep(self.hid_last_bi), beta_last_bi=rep(self.beta_last_bi),
            p_mix=rep(self.p_mix), meta_c=rep(self.meta_c), min_d2=rep(self.min_d2),
        )

    def select_lookahead(self, idx: torch.Tensor) -> "FastDecodeState":
        return FastDecodeState(
            t_cur=self.t_cur,
            s_prev=self.s_prev[idx], zf_prev=self.zf_prev[idx], vf_prev=self.vf_prev[idx],
            hub_acc=self.hub_acc[idx], e_last=self.e_last[idx],
            w_3=self.w_3[idx], w_2=self.w_2[idx], w0=self.w0[idx], w1=self.w1[idx],
            p_fl_T=self.p_fl_T, p_rep_base_T=self.p_rep_base_T,
            p_rep_ctx_T=self.p_rep_ctx_T, p_tok0=self.p_tok0, p_tok_next=self.p_tok_next, p_len=self.p_len,
            g_fl_hist=self.g_fl_hist[idx], g_rep_base_hist=self.g_rep_base_hist[idx],
            g_rep_ctx_hist=self.g_rep_ctx_hist[idx], g_tok_next_hist=self.g_tok_next_hist[idx],
            fl_curr=self.fl_curr[idx], rep_base_curr=self.rep_base_curr[idx], rep_ctx_curr=self.rep_ctx_curr[idx],
            S_1_base=self.S_1_base, S_bi_base=self.S_bi_base,
            mod_h1=self.mod_h1[idx].clone(), mod_S1=self.mod_S1[idx].clone(),
            mod_hbi=self.mod_hbi[idx].clone(), mod_Sbi=self.mod_Sbi[idx].clone(),
            mod_step=self.mod_step,
            k_last_1=self.k_last_1[idx], hid_last_1=self.hid_last_1[idx], beta_last_1=self.beta_last_1[idx],
            k_last_bi=self.k_last_bi[idx], hid_last_bi=self.hid_last_bi[idx], beta_last_bi=self.beta_last_bi[idx],
            p_mix=self.p_mix[idx], meta_c=self.meta_c[idx], min_d2=self.min_d2[idx],
        )

def smooth_softsign(x: torch.Tensor, delta: float | None = None) -> torch.Tensor:
    d = (1.0 / float(x.shape[-1])) if delta is None else delta
    return x / (torch.sqrt(x * x + d) + 1.0)


_SPIRAL_FREQ_CACHE: dict[tuple[int, torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SPIRAL_CACHE: dict[tuple[int, int, torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
_SPIRAL_F32_CACHE: dict[tuple[int, int, torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
_SPIRAL_BF16_CACHE: dict[tuple[int, int, torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
_CAUSAL_EXP_CACHE: dict[tuple[int, float, bool, torch.device], torch.Tensor] = {}
_CAUSAL_EXP_BF16_CACHE: dict[tuple[int, float, bool, torch.device], torch.Tensor] = {}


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
        a = (env * torch.cos(omegas)).unsqueeze(0)
        b = (env * torch.sin(omegas)).unsqueeze(0)
        cached = (alphas, omegas, a, b)
        _SPIRAL_FREQ_CACHE[key] = cached
    return cached


def _get_spiral_mats(T: int, n_pairs: int, device: torch.device, block_size: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    key = (T, n_pairs, device, block_size)
    cached = _SPIRAL_CACHE.get(key)
    if cached is not None:
        return cached
    alphas, omegas, _, _ = _get_spiral_freqs(n_pairs, device, block_size=block_size)
    idx = torch.arange(T, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    mask = (diff >= 0).float()
    d_pos = diff.clamp(min=0).float()
    env = torch.exp(-alphas[:, None, None] * d_pos[None, :, :]) * mask[None, :, :]
    ang = omegas[:, None, None] * d_pos[None, :, :]
    C_mat = (env * torch.cos(ang)).half().contiguous()
    S_mat = (env * torch.sin(ang)).half().contiguous()
    _SPIRAL_CACHE[key] = (C_mat, S_mat)
    return C_mat, S_mat


def _get_spiral_f32(T: int, n_pairs: int, device: torch.device, block_size: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    key = (T, n_pairs, device, block_size)
    res = _SPIRAL_F32_CACHE.get(key)
    if res is None:
        C_h, S_h = _get_spiral_mats(max(T, block_size), n_pairs, device, block_size=block_size)
        res = (C_h[:, :T, :T].float().contiguous(), S_h[:, :T, :T].float().contiguous())
        _SPIRAL_F32_CACHE[key] = res
    return res


def _get_spiral_bf16(T: int, n_pairs: int, device: torch.device, block_size: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    key = (T, n_pairs, device, block_size)
    res = _SPIRAL_BF16_CACHE.get(key)
    if res is None:
        C_h, S_h = _get_spiral_mats(max(T, block_size), n_pairs, device, block_size=block_size)
        res = (C_h[:, :T, :T].bfloat16().contiguous(), S_h[:, :T, :T].bfloat16().contiguous())
        _SPIRAL_BF16_CACHE[key] = res
    return res


def _get_causal_exp_mat(T: int, gamma: float, strict: bool, device: torch.device) -> torch.Tensor:
    key = (T, gamma, strict, device)
    mat = _CAUSAL_EXP_CACHE.get(key)
    if mat is None:
        idx = torch.arange(T, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = (diff > 0) if strict else (diff >= 0)
        mat = torch.where(mask, gamma ** diff.clamp(min=0).float(), 0.0).contiguous()
        _CAUSAL_EXP_CACHE[key] = mat
    return mat


def _get_causal_exp_bf16(T: int, gamma: float, strict: bool, device: torch.device) -> torch.Tensor:
    key = (T, gamma, strict, device)
    mat = _CAUSAL_EXP_BF16_CACHE.get(key)
    if mat is None:
        mat = _get_causal_exp_mat(max(T, 512), gamma, strict=strict, device=device)[:T, :T].bfloat16().contiguous()
        _CAUSAL_EXP_BF16_CACHE[key] = mat
    return mat


def apply_complex_spiral(x: torch.Tensor, block_size: int = 512) -> torch.Tensor:
    B, T, D = x.shape
    n_pairs = D // 2
    if T <= 512:
        C_h, S_h = _get_spiral_mats(max(T, block_size), n_pairs, x.device, block_size=block_size)
        C = C_h[:, :T, :T].float()
        S = S_h[:, :T, :T].float()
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
    u = x[..., 0::2].float().transpose(1, 2)
    v = x[..., 1::2].float().transpose(1, 2)
    x_c = torch.complex(u, v)
    n_fft = 1 << (2 * T - 1).bit_length()
    y_c = torch.fft.ifft(
        torch.fft.fft(x_c, n=n_fft, dim=-1) * torch.fft.fft(h_c, n=n_fft, dim=-1).unsqueeze(0),
        n=n_fft, dim=-1,
    )[..., :T]
    return torch.stack([y_c.real.transpose(1, 2), y_c.imag.transpose(1, 2)], dim=-1).reshape(B, T, D).to(x.dtype)


def build_local_flow(s_seq: torch.Tensor, e_seq: torch.Tensor):
    D = s_seq.shape[-1]
    d_fast = D // 2
    delta = 1.0 / float(D)
    w_bind_fast = 2.0 / math.sqrt(float(d_fast))
    w_bind_macro = 2.0 / math.sqrt(float(D))

    t_norm = 1.0 + 0.5 + (1.0 / 6.0)
    w_z, w_v, w_a = 1.0 / t_norm, 0.5 / t_norm, (1.0 / 6.0) / t_norm

    e_prev = torch.cat([torch.zeros_like(e_seq[:, :1, :]), e_seq[:, :-1, :]], dim=1)
    pair_bind = smooth_softsign(e_seq * e_prev, delta=delta)
    z_fast = F.normalize(s_seq[..., :d_fast] + w_bind_fast * pair_bind[..., :d_fast], dim=-1)
    v_fast = z_fast - torch.cat([torch.zeros_like(z_fast[:, :1, :]), z_fast[:, :-1, :]], dim=1)
    a_fast = v_fast - torch.cat([torch.zeros_like(v_fast[:, :1, :]), v_fast[:, :-1, :]], dim=1)
    tau_flow = F.normalize(torch.cat([w_z * z_fast, w_v * v_fast, w_a * a_fast], dim=-1), dim=-1)
    z_macro = F.normalize(s_seq + w_bind_macro * pair_bind, dim=-1)
    return z_macro, tau_flow, z_fast, v_fast


def _portal_params(k_hub: int, d_fl: int) -> tuple[float, float, float]:
    tau_portal = math.sqrt(math.log(max(2, k_hub)) / float(d_fl))
    hub_decay = 1.0 - 1.0 / float(max(2, k_hub))
    hub_couple = math.sqrt(2.0 * math.log(max(2, k_hub)) / float(d_fl))
    return tau_portal, hub_decay, hub_couple


def _eval_flow_params(d_fl: int, k_hub: int, T_cur: int) -> tuple[float, float, float, float]:
    T_fl = float(max(2, T_cur))
    tau_fl_sharp = 1.0 / (2.0 * math.sqrt(float(d_fl)))
    tau_fl_soft = math.sqrt(math.log(max(2, k_hub)) / float(d_fl))
    tau_fl_topic = math.sqrt(2.0 * math.log(T_fl) / float(d_fl))
    doc_decay = 1.0 - 1.0 / (math.sqrt(T_fl) * math.log(T_fl))
    return tau_fl_sharp, tau_fl_soft, tau_fl_topic, doc_decay


# Pure-tensor training encoder & cluster assigners (safe for torch.compile mode="default")
def _train_encode_pure_fp32(
    E_base: torch.Tensor,
    C_portal: torch.Tensor,
    idx: torch.Tensor,
    C_sp: torch.Tensor,
    S_sp: torch.Tensor,
    M_c: torch.Tensor,
):
    e_seq = E_base[idx]
    B, T, D = e_seq.shape
    u = e_seq[..., 0::2].permute(2, 1, 0)
    v = e_seq[..., 1::2].permute(2, 1, 0)
    u_out = (torch.bmm(C_sp, u) - torch.bmm(S_sp, v)).permute(2, 1, 0)
    v_out = (torch.bmm(S_sp, u) + torch.bmm(C_sp, v)).permute(2, 1, 0)
    s_seq = torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

    z_macro, tau_flow, z_micro, _ = build_local_flow(s_seq, e_seq)
    d_fl = tau_flow.shape[-1]
    K_hub = C_portal.shape[0]
    tau_portal, _, hub_couple = _portal_params(K_hub, d_fl)
    split = (d_fl * 3) // 4
    tf_flat = tau_flow.reshape(-1, d_fl)
    ks = tf_flat[:, :split] @ C_portal[:, :split].T - 0.5 * F.relu(-(tf_flat[:, split:] @ C_portal[:, split:].T))
    w_hub = F.softmax(ks.view(B, T, K_hub) / tau_portal, dim=-1)
    A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
    coupled = torch.bmm(A_hub, tau_flow)
    tau_coupled = F.normalize(tau_flow + hub_couple * coupled, dim=-1)
    return z_macro, tau_coupled, z_micro


def _train_encode_pure_bf16(
    E_base: torch.Tensor,
    C_portal: torch.Tensor,
    idx: torch.Tensor,
    C_sp: torch.Tensor,
    S_sp: torch.Tensor,
    M_c: torch.Tensor,
):
    e_seq = E_base[idx]
    B, T, D = e_seq.shape
    ub = e_seq[..., 0::2].permute(2, 1, 0).bfloat16()
    vb = e_seq[..., 1::2].permute(2, 1, 0).bfloat16()
    u_out = (torch.bmm(C_sp, ub) - torch.bmm(S_sp, vb)).float().permute(2, 1, 0)
    v_out = (torch.bmm(S_sp, ub) + torch.bmm(C_sp, vb)).float().permute(2, 1, 0)
    s_seq = torch.stack([u_out, v_out], dim=-1).reshape(B, T, D)

    z_macro, tau_flow, z_micro, _ = build_local_flow(s_seq, e_seq)
    d_fl = tau_flow.shape[-1]
    K_hub = C_portal.shape[0]
    tau_portal, _, hub_couple = _portal_params(K_hub, d_fl)
    split = (d_fl * 3) // 4
    tf_flat = tau_flow.reshape(-1, d_fl)
    ks = tf_flat[:, :split] @ C_portal[:, :split].T - 0.5 * F.relu(-(tf_flat[:, split:] @ C_portal[:, split:].T))
    w_hub = F.softmax(ks.view(B, T, K_hub) / tau_portal, dim=-1).bfloat16()
    A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
    coupled = torch.bmm(A_hub, tau_flow.bfloat16()).float()
    tau_coupled = F.normalize(tau_flow + hub_couple * coupled, dim=-1)
    return z_macro, tau_coupled, z_micro


def _kvars_argmax_fp32(
    X: torch.Tensor,
    inv_V: torch.Tensor,
    M_inv_V: torch.Tensor,
    const_term: torch.Tensor,
    Q_r1: torch.Tensor | None,
    M_Q_r1: torch.Tensor | None,
) -> torch.Tensor:
    X_sq = (X * X) @ inv_V.T
    X_M = X @ M_inv_V.T
    if Q_r1 is not None:
        XQ = X @ Q_r1.T
        scores = -0.5 * (X_sq - 2.0 * X_M - XQ * XQ + 2.0 * XQ * M_Q_r1.unsqueeze(0)) + const_term.unsqueeze(0)
    else:
        scores = -0.5 * (X_sq - 2.0 * X_M) + const_term.unsqueeze(0)
    return scores.argmax(dim=-1)


def _kvars_argmax_bf16(
    X: torch.Tensor,
    inv_V: torch.Tensor,
    M_inv_V: torch.Tensor,
    const_term: torch.Tensor,
    Q_r1: torch.Tensor | None,
    M_Q_r1: torch.Tensor | None,
) -> torch.Tensor:
    Xb = X.bfloat16()
    X_sq = ((Xb * Xb) @ inv_V.bfloat16().T).float()
    X_M = (Xb @ M_inv_V.bfloat16().T).float()
    if Q_r1 is not None:
        XQ = (Xb @ Q_r1.bfloat16().T).float()
        scores = -0.5 * (X_sq - 2.0 * X_M - XQ * XQ + 2.0 * XQ * M_Q_r1.unsqueeze(0)) + const_term.unsqueeze(0)
    else:
        scores = -0.5 * (X_sq - 2.0 * X_M) + const_term.unsqueeze(0)
    return scores.argmax(dim=-1)


def _train_assign_pure_fp32(
    fl_f: torch.Tensor, mi_f: torch.Tensor, zm_f: torch.Tensor, C_macro: torch.Tensor,
    f_inv_V: torch.Tensor, f_M_inv_V: torch.Tensor, f_const: torch.Tensor, f_Q_r1: torch.Tensor | None, f_M_Q_r1: torch.Tensor | None,
    m_inv_V: torch.Tensor, m_M_inv_V: torch.Tensor, m_const: torch.Tensor, m_Q_r1: torch.Tensor | None, m_M_Q_r1: torch.Tensor | None,
):
    top_i = _kvars_argmax_fp32(fl_f, f_inv_V, f_M_inv_V, f_const, f_Q_r1, f_M_Q_r1)
    am = (zm_f @ C_macro.T).argmax(dim=-1)
    top_mi = _kvars_argmax_fp32(mi_f, m_inv_V, m_M_inv_V, m_const, m_Q_r1, m_M_Q_r1)
    return top_i, am, top_mi


def _train_assign_pure_bf16(
    fl_f: torch.Tensor, mi_f: torch.Tensor, zm_f: torch.Tensor, C_macro: torch.Tensor,
    f_inv_V: torch.Tensor, f_M_inv_V: torch.Tensor, f_const: torch.Tensor, f_Q_r1: torch.Tensor | None, f_M_Q_r1: torch.Tensor | None,
    m_inv_V: torch.Tensor, m_M_inv_V: torch.Tensor, m_const: torch.Tensor, m_Q_r1: torch.Tensor | None, m_M_Q_r1: torch.Tensor | None,
):
    top_i = _kvars_argmax_bf16(fl_f, f_inv_V, f_M_inv_V, f_const, f_Q_r1, f_M_Q_r1)
    am = (zm_f.bfloat16() @ C_macro.bfloat16().T).argmax(dim=-1)
    top_mi = _kvars_argmax_bf16(mi_f, m_inv_V, m_M_inv_V, m_const, m_Q_r1, m_M_Q_r1)
    return top_i, am, top_mi


_COMPILED_TRAIN_CACHE: dict[bool, tuple] = {}


def _get_compiled_train_fns(use_bf16: bool):
    cached = _COMPILED_TRAIN_CACHE.get(use_bf16)
    if cached is not None:
        return cached
    enc = _train_encode_pure_bf16 if use_bf16 else _train_encode_pure_fp32
    asg = _train_assign_pure_bf16 if use_bf16 else _train_assign_pure_fp32
    try:
        enc_c = torch.compile(enc, mode="default")
        asg_c = torch.compile(asg, mode="default")
        res = (enc_c, asg_c)
    except Exception:
        res = (enc, asg)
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
            w = 1.0 / float(off)
            wt = torch.full((src.numel(),), w, device=dev, dtype=torch.float32)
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


class GPUSortedNGramTable:
    def __init__(self, device: torch.device, max_entries: int, track_mkn: bool = False):
        self.dev = device
        self.max_entries = max_entries
        self.track_mkn = track_mkn
        self.full_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
        self.full_c = torch.empty((0,), dtype=torch.float32, device=self.dev)
        self.ctx_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
        self.ctx_tot = torch.empty((0,), dtype=torch.float32, device=self.dev)
        self.mkn_D = (0.5, 1.0, 1.5)
        self.ps1 = self.ps2 = self.ps3 = None
        self._buf: list[torch.Tensor] = []

    def state_dict(self) -> dict:
        self.flush()
        return {
            "full_k": self.full_k.cpu(),
            "full_c": self.full_c.cpu(),
            "ctx_k": self.ctx_k.cpu(),
            "ctx_tot": self.ctx_tot.cpu(),
        }

    def load_state_dict(self, sd: dict):
        self._buf.clear()
        self.full_k = sd["full_k"].to(self.dev)
        self.full_c = sd["full_c"].to(self.dev)
        self.ctx_k = sd["ctx_k"].to(self.dev)
        self.ctx_tot = sd["ctx_tot"].to(self.dev)
        self._build_mkn_cache()

    def push(self, keys: torch.Tensor):
        if keys.numel() > 0:
            self._buf.append(keys)

    @torch.no_grad()
    def _build_mkn_cache(self):
        if not self.track_mkn or self.full_c.numel() == 0:
            self.ps1 = self.ps2 = self.ps3 = None
            self.mkn_D = (0.5, 1.0, 1.5)
            return
        c = self.full_c
        n1 = float((c == 1.0).sum().item())
        n2 = float((c == 2.0).sum().item())
        n3 = float((c == 3.0).sum().item())
        n4 = float((c == 4.0).sum().item())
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
            if self.full_k.numel() == 0:
                self.full_k, self.full_c = uk, uc.float()
                del uc
            else:
                all_k = torch.cat([self.full_k, uk])
                all_c = torch.cat([self.full_c, uc.float()])
                del uk, uc
                self.full_k = torch.empty((0,), dtype=torch.int64, device=self.dev)
                self.full_c = torch.empty((0,), dtype=torch.float32, device=self.dev)
                order = torch.argsort(all_k)
                all_k_s, all_c_s = all_k[order], all_c[order]
                del all_k, all_c, order
                uniq_k, inv = torch.unique_consecutive(all_k_s, return_inverse=True)
                del all_k_s
                uniq_c = torch.zeros(uniq_k.shape[0], device=self.dev, dtype=torch.float32)
                uniq_c.index_add_(0, inv, all_c_s)
                del inv, all_c_s
                self.full_k, self.full_c = uniq_k, uniq_c

        if prune and self.full_k.shape[0] > self.max_entries:
            _, top_idx = torch.topk(self.full_c, k=self.max_entries, sorted=False)
            order = torch.sort(top_idx).values
            del top_idx
            self.full_k = self.full_k[order]
            self.full_c = self.full_c[order]
            del order

        if build_ctx and self.full_k.numel() > 0:
            ck, inv = torch.unique_consecutive(self.full_k >> 16, return_inverse=True)
            ct = torch.zeros(ck.shape[0], device=self.dev, dtype=torch.float32)
            ct.index_add_(0, inv, self.full_c)
            self.ctx_k, self.ctx_tot = ck, ct
            self._build_mkn_cache()

    @torch.no_grad()
    def lookup_probs_and_fert(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        if self.ctx_k.numel() == 0:
            z = torch.zeros_like(target, dtype=torch.float32)
            return z, z, z
        ctx_query = ctx_query.contiguous()
        N = ctx_query.shape[0]
        pos_c = torch.searchsorted(self.ctx_k, ctx_query).clamp(max=self.ctx_k.numel() - 1)
        hit_c = valid_mask & (self.ctx_k[pos_c] == ctx_query)
        tot = torch.where(hit_c, self.ctx_tot[pos_c], 0.0)
        lh = torch.searchsorted(self.full_k, torch.cat([ctx_query << 16, (ctx_query + 1) << 16]).contiguous())
        n_fert = torch.where(hit_c, (lh[N:] - lh[:N]).clamp(min=0).float(), 0.0)
        full_q = ((ctx_query << 16) | target).contiguous()
        pos_f = torch.searchsorted(self.full_k, full_q).clamp(max=self.full_k.numel() - 1)
        c_hit = torch.where(hit_c & (self.full_k[pos_f] == full_q), self.full_c[pos_f], 0.0)
        return c_hit, tot, n_fert

    @torch.no_grad()
    def lookup_probs_and_mkn_fert(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        if self.ctx_k.numel() == 0 or self.ps1 is None:
            z = torch.zeros_like(target, dtype=torch.float32)
            return z, z, z, z, z
        ctx_query = ctx_query.contiguous()
        N = ctx_query.shape[0]
        pos_c = torch.searchsorted(self.ctx_k, ctx_query).clamp(max=self.ctx_k.numel() - 1)
        hit_c = valid_mask & (self.ctx_k[pos_c] == ctx_query)
        tot = torch.where(hit_c, self.ctx_tot[pos_c], 0.0)
        lh = torch.searchsorted(self.full_k, torch.cat([ctx_query << 16, (ctx_query + 1) << 16]).contiguous())
        lo, hi = lh[:N], lh[N:]
        f1 = torch.where(hit_c, (self.ps1[hi] - self.ps1[lo]).float(), 0.0)
        f2 = torch.where(hit_c, (self.ps2[hi] - self.ps2[lo]).float(), 0.0)
        f3 = torch.where(hit_c, (self.ps3[hi] - self.ps3[lo]).float(), 0.0)
        full_q = ((ctx_query << 16) | target).contiguous()
        pos_f = torch.searchsorted(self.full_k, full_q).clamp(max=self.full_k.numel() - 1)
        c_hit = torch.where(hit_c & (self.full_k[pos_f] == full_q), self.full_c[pos_f], 0.0)
        return c_hit, tot, f1, f2, f3

    @torch.no_grad()
    def lookup_probs(self, ctx_query: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        c_hit, tot, _ = self.lookup_probs_and_fert(ctx_query, target, valid_mask)
        return torch.where(tot > 0.0, c_hit / tot.clamp(min=1.0), 0.0), tot


def _mkn_prob_scalar(c_hit, tot, f1, f2, f3, mkn_D: tuple[float, float, float], p_low: torch.Tensor):
    D1, D2, D3 = mkn_D
    seen = tot > 0.0
    tot_safe = tot.clamp(min=1.0)
    lam = torch.where(seen, (D1 * f1 + D2 * f2 + D3 * f3) / tot_safe, 1.0).clamp(max=1.0)
    disc = torch.where(c_hit == 1.0, D1, torch.where(c_hit == 2.0, D2, torch.where(c_hit >= 3.0, D3, 0.0)))
    main = torch.where(seen & (c_hit > 0.0), (c_hit - disc).clamp(min=0.0) / tot_safe, 0.0)
    return main + lam * p_low, lam

@torch.no_grad()
def lookup_dists_and_fert_multi(tables: list[GPUSortedNGramTable], keys_list: list[torch.Tensor], V_sz: int):
    B = keys_list[0].shape[0]
    M = len(tables)
    dev = keys_list[0].device
    out = torch.zeros((M, B, V_sz), device=dev, dtype=torch.float32)
    tots = torch.zeros((M, B), device=dev, dtype=torch.float32)
    ferts = torch.zeros((M, B), device=dev, dtype=torch.float32)
    if B == 0:
        return out, tots, ferts

    lo_l, cnt_l = [], []
    z_b = torch.zeros((B,), device=dev, dtype=torch.int64)
    for i, (tbl, ctx_keys) in enumerate(zip(tables, keys_list)):
        ctx_keys = ctx_keys.contiguous()
        if tbl.ctx_k.numel() == 0:
            lo_l.append(z_b); cnt_l.append(z_b)
            continue
        pos_c = torch.searchsorted(tbl.ctx_k, ctx_keys).clamp(max=tbl.ctx_k.numel() - 1)
        hit_c = tbl.ctx_k[pos_c] == ctx_keys
        tots[i] = torch.where(hit_c, tbl.ctx_tot[pos_c], 0.0)
        lh = torch.searchsorted(tbl.full_k, torch.cat([ctx_keys << 16, (ctx_keys + 1) << 16]).contiguous())
        lo, hi = lh[:B], lh[B:]
        cnt = torch.where(hit_c, (hi - lo).clamp(min=0), 0)
        ferts[i] = cnt.float()
        lo_l.append(lo); cnt_l.append(cnt)

    stacked = torch.stack([torch.stack(cnt_l, dim=0), torch.stack(lo_l, dim=0)], dim=0).tolist()
    cnt_cpu, lo_cpu = stacked[0], stacked[1]

    ar_B = torch.arange(B, device=dev) if B > 1 else None
    for i, tbl in enumerate(tables):
        tot_n = sum(cnt_cpu[i])
        if tot_n == 0:
            continue
        if B == 1:
            lo0 = lo_cpu[i][0]
            hi0 = lo0 + cnt_cpu[i][0]
            toks = tbl.full_k[lo0:hi0] & 0xFFFF
            out[i, 0, toks] = tbl.full_c[lo0:hi0] / tots[i, 0].clamp(min=1.0)
        else:
            cnt_i, lo_i = cnt_l[i], lo_l[i]
            b_idx = torch.repeat_interleave(ar_B, cnt_i, output_size=tot_n)
            starts = torch.cumsum(cnt_i, dim=0) - cnt_i
            idx_in_tbl = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(
                starts - lo_i, cnt_i, output_size=tot_n
            )
            toks = tbl.full_k[idx_in_tbl] & 0xFFFF
            out[i, b_idx, toks] = tbl.full_c[idx_in_tbl] / tots[i, b_idx].clamp(min=1.0)
    return out, tots, ferts

def _mkn_dist_vec(
    p_mle: torch.Tensor,
    tot: torch.Tensor,
    f1: torch.Tensor,
    f2: torch.Tensor,
    f3: torch.Tensor,
    mkn_D: tuple[float, float, float],
    p_low: torch.Tensor,
) -> torch.Tensor:
    D1, D2, D3 = mkn_D
    seen = (tot > 0.0).unsqueeze(1)
    tot_safe = tot.clamp(min=1.0).unsqueeze(1)
    lam = torch.where(seen, (D1 * f1 + D2 * f2 + D3 * f3).unsqueeze(1) / tot_safe, 1.0).clamp(max=1.0)
    c_hit = p_mle * tot_safe
    disc = torch.where(c_hit < 1.5, D1, torch.where(c_hit < 2.5, D2, D3))
    main = torch.where(p_mle > 0.0, (p_mle - (disc / tot_safe)).clamp(min=0.0), 0.0)
    return main + lam * p_low


@torch.no_grad()
def lookup_dists_and_mkn_multi(tables: list[GPUSortedNGramTable], keys_list: list[torch.Tensor], V_sz: int):
    B = keys_list[0].shape[0]
    M = len(tables)
    dev = keys_list[0].device
    out = torch.zeros((M, B, V_sz), device=dev, dtype=torch.float32)
    tots = torch.zeros((M, B), device=dev, dtype=torch.float32)
    ferts = torch.zeros((M, B), device=dev, dtype=torch.float32)
    f1 = torch.zeros((M, B), device=dev, dtype=torch.float32)
    f2 = torch.zeros((M, B), device=dev, dtype=torch.float32)
    f3 = torch.zeros((M, B), device=dev, dtype=torch.float32)
    if B == 0:
        return out, tots, ferts, f1, f2, f3

    lo_l, cnt_l = [], []
    z_b = torch.zeros((B,), device=dev, dtype=torch.int64)
    for i, (tbl, ctx_keys) in enumerate(zip(tables, keys_list)):
        ctx_keys = ctx_keys.contiguous()
        if tbl.ctx_k.numel() == 0:
            lo_l.append(z_b); cnt_l.append(z_b)
            continue
        pos_c = torch.searchsorted(tbl.ctx_k, ctx_keys).clamp(max=tbl.ctx_k.numel() - 1)
        hit_c = tbl.ctx_k[pos_c] == ctx_keys
        tots[i] = torch.where(hit_c, tbl.ctx_tot[pos_c], 0.0)
        lh = torch.searchsorted(tbl.full_k, torch.cat([ctx_keys << 16, (ctx_keys + 1) << 16]).contiguous())
        lo, hi = lh[:B], lh[B:]
        cnt = torch.where(hit_c, (hi - lo).clamp(min=0), 0)
        ferts[i] = cnt.float()
        if tbl.track_mkn and tbl.ps1 is not None:
            f1[i] = torch.where(hit_c, (tbl.ps1[hi] - tbl.ps1[lo]).float(), 0.0)
            f2[i] = torch.where(hit_c, (tbl.ps2[hi] - tbl.ps2[lo]).float(), 0.0)
            f3[i] = torch.where(hit_c, (tbl.ps3[hi] - tbl.ps3[lo]).float(), 0.0)
        lo_l.append(lo); cnt_l.append(cnt)

    stacked = torch.stack([torch.stack(cnt_l, dim=0), torch.stack(lo_l, dim=0)], dim=0).tolist()
    cnt_cpu, lo_cpu = stacked[0], stacked[1]

    ar_B = torch.arange(B, device=dev) if B > 1 else None
    for i, tbl in enumerate(tables):
        tot_n = sum(cnt_cpu[i])
        if tot_n == 0:
            continue
        if B == 1:
            lo0 = lo_cpu[i][0]
            hi0 = lo0 + cnt_cpu[i][0]
            toks = tbl.full_k[lo0:hi0] & 0xFFFF
            out[i, 0, toks] = tbl.full_c[lo0:hi0] / tots[i, 0].clamp(min=1.0)
        else:
            cnt_i, lo_i = cnt_l[i], lo_l[i]
            b_idx = torch.repeat_interleave(ar_B, cnt_i, output_size=tot_n)
            starts = torch.cumsum(cnt_i, dim=0) - cnt_i
            idx_in_tbl = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(
                starts - lo_i, cnt_i, output_size=tot_n
            )
            toks = tbl.full_k[idx_in_tbl] & 0xFFFF
            out[i, b_idx, toks] = tbl.full_c[idx_in_tbl] / tots[i, b_idx].clamp(min=1.0)
    return out, tots, ferts, f1, f2, f3

def _kn_prob_scalar(c_hit: torch.Tensor, tot: torch.Tensor, n_fert: torch.Tensor, D: float, p_low: torch.Tensor) -> torch.Tensor:
    seen = tot > 0.0
    tot_safe = tot.clamp(min=1.0)
    lam = torch.where(seen, (D * n_fert) / tot_safe, 1.0).clamp(max=1.0)
    main = torch.where(seen, (c_hit - D).clamp(min=0.0) / tot_safe, 0.0)
    return main + lam * p_low


def _kn_dist_vec(p_mle: torch.Tensor, tot: torch.Tensor, n_fert: torch.Tensor, D: float, p_low: torch.Tensor) -> torch.Tensor:
    seen = (tot > 0.0).unsqueeze(1)
    tot_safe = tot.clamp(min=1.0).unsqueeze(1)
    lam = torch.where(seen, (D * n_fert.unsqueeze(1)) / tot_safe, 1.0).clamp(max=1.0)
    main = torch.where(p_mle > 0.0, (p_mle - (D / tot_safe)).clamp(min=0.0), 0.0)
    return main + lam * p_low


def _transport_counts_if_changed(M_old, M_new, V_new, cnt_old, sub_n: int = 16384):
    """Theorem 34: Optimal transport count relabeling via 3-sigma Chi-sq bound and CLT centroid variance."""
    inv_V = 1.0 / V_new.float().clamp(min=1e-4)
    Mo, Mn = M_old.float(), M_new.float()
    d2 = ((Mo * Mo) @ inv_V.T) - 2.0 * (Mo @ (Mn * inv_V).T) + (Mn * Mn * inv_V).sum(dim=1).unsqueeze(0)
    d2 = d2.clamp(min=0.0)
    if Mo.shape[0] == Mn.shape[0]:
        ar = torch.arange(Mo.shape[0], device=Mo.device)
        if torch.equal(d2.argmin(dim=1), ar) and torch.equal(d2.argmin(dim=0), ar):
            return cnt_old

    D = float(Mn.shape[1])
    K = float(Mn.shape[0])
    d_cutoff = D + 3.0 * math.sqrt(2.0 * D)
    tau_ot = 2.0 * D * (K / max(1.0, float(sub_n)))

    T = F.softmax(-d2 / tau_ot, dim=1) * (d2.min(dim=0).values < d_cutoff).float().unsqueeze(0)
    return T.T @ cnt_old


def em_simplex(P: torch.Tensor, max_iters: int = 500, kl_tol: float = 1e-7) -> torch.Tensor:
    """Theorem 3b & Theorem 16: Adaptive EM simplex optimization via monotonic KL convergence."""
    E = P.shape[1]
    P64 = P.double().clamp(min=0.0)
    w = torch.full((E,), 1.0 / E, device=P.device, dtype=torch.float64)
    for it in range(max_iters):
        mix = (P64 @ w).clamp(min=1e-12)
        w_next = w * (P64 / mix.unsqueeze(1)).mean(dim=0)
        w_next = w_next / w_next.sum().clamp(min=1e-12)
        if it > 5:
            kl = (w_next * torch.log((w_next / w.clamp(min=1e-12)).clamp(min=1e-12))).sum().item()
            if kl < kl_tol:
                w = w_next
                break
        w = w_next
    return w.float()


def empirical_dirichlet_precision(cnt: torch.Tensor, prior_p: torch.Tensor) -> float:
    """Theorem 10: Optimal empirical Bayes prior precision alpha* = sigma^2 / d^2."""
    N_k = cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)
    p_mle = cnt / N_k
    d2 = ((p_mle - prior_p.unsqueeze(0)) ** 2).sum(dim=-1).mean().item()
    sigma2 = (1.0 - (prior_p ** 2).sum().item())
    return float(sigma2 / max(1e-4, d2))


def make_quantile_regimes(M_ref: torch.Tensor, agree_meta_cols: list[int] | None = None):
    agree_cols = agree_meta_cols or DEFAULT_AGREE_COLS
    c_bi_col = META_IDX["c_bi"]
    c_tr_col = META_IDX["c_tr"]
    c_qd_col = META_IDX["c_qd"]

    qd_nz = M_ref[M_ref[:, c_qd_col] > 0, c_qd_col]
    tr_nz = M_ref[(M_ref[:, c_qd_col] == 0) & (M_ref[:, c_tr_col] > 0), c_tr_col]
    bi_nz = M_ref[(M_ref[:, c_qd_col] == 0) & (M_ref[:, c_tr_col] == 0) & (M_ref[:, c_bi_col] > 0), c_bi_col]
    q_cut = float(qd_nz.median().item()) if qd_nz.numel() else 1.0
    t_cut = float(tr_nz.median().item()) if tr_nz.numel() else 1.0
    b_cut = float(bi_nz.median().item()) if bi_nz.numel() else 1.0

    ag_med_hi = None
    if agree_cols:
        ag_c = M_ref[:, agree_cols].max(dim=1).values
        ag_free = ag_c[(ag_c >= 0.50) & (M_ref[:, c_qd_col] == 0) & (M_ref[:, c_tr_col] < t_cut)]
        ag_med_hi = float(ag_free.median().item()) if ag_free.numel() else 0.75

    def fn(M: torch.Tensor):
        c_bi, c_tr, c_qd = M[:, c_bi_col], M[:, c_tr_col], M[:, c_qd_col]
        base = [
            ("qd_hi", c_qd >= q_cut),
            ("qd_lo", (c_qd > 0) & (c_qd < q_cut)),
            ("tr_hi", (c_qd == 0) & (c_tr >= t_cut)),
            ("tr_lo", (c_qd == 0) & (c_tr > 0) & (c_tr < t_cut)),
            ("bi_hi", (c_qd == 0) & (c_tr == 0) & (c_bi >= b_cut)),
            ("bi_lo", (c_qd == 0) & (c_tr == 0) & (c_bi < b_cut)),
        ]
        if not agree_cols:
            return base
        ag = M[:, agree_cols].max(dim=1).values
        ag_hi = ag >= 0.50
        ag_lo = ~ag_hi
        out = [
            ("ag_hi_qd",  ag_hi & (c_qd > 0)),
            ("ag_hi_tr",  ag_hi & (c_qd == 0) & (c_tr >= t_cut)),
            ("ag_hi_top", ag_hi & (c_qd == 0) & (c_tr < t_cut) & (ag >= ag_med_hi)),
            ("ag_hi_mid", ag_hi & (c_qd == 0) & (c_tr < t_cut) & (ag < ag_med_hi)),
        ]
        for nm, msk in base:
            out.append((nm, ag_lo & msk))
        return out

    fn.q_cut = q_cut
    fn.t_cut = t_cut
    fn.b_cut = b_cut
    fn.ag_med_hi = ag_med_hi
    return fn


class FastEvalCache:
    def __init__(self, m: "NonBPLM"):
        self.m = m
        self.dev = m.dev
        self.V = m.cfg.vocab_size
        self.dr = m.cfg.d_rand
        self.d_fast = self.dr // 2
        self.uni_p = (m.uni_cnt / m.uni_cnt.sum()).contiguous()
        self.p_cont = m.p_cont.contiguous()
        b_tok = torch.log(self.uni_p.clamp(min=1e-9))
        self.b_tok_bf = (b_tok - b_tok.mean()).bfloat16().contiguous()
        self.W_t_bf = m.W_dist.bfloat16().T.contiguous()
        self.E_val_t_bf = m.E_val_dmh.bfloat16().T.contiguous()
        self.E_val_dmh = m.E_val_dmh
        self.lp_vec = -torch.log(self.uni_p.clamp(min=1e-9))
        self.lp_mu = (self.uni_p * self.lp_vec).sum()
        _, _, a, b = _get_spiral_freqs(self.d_fast, self.dev, block_size=m.cfg.block_size)
        self.spiral_a = a
        self.spiral_b = b
        self.tbl_names = [
            "bi", "tri", "quad", "skip",
            "cls_tri", "cls_tri_sym", "cls64_tri",
            "cls_quad", "cls64_quad", "cls_bi2", "skip_tr",
            "cls_quad_mid", "skip_tr_end", "five",
        ]
        self.tbls = list(m._all_tables())


class FastFitTable:
    REGIME_ORDER_AG = (
        "ag_hi_qd", "ag_hi_tr", "ag_hi_top", "ag_hi_mid",
        "qd_hi", "qd_lo", "tr_hi", "tr_lo", "bi_hi", "bi_lo",
    )
    REGIME_ORDER_BASE = ("qd_hi", "qd_lo", "tr_hi", "tr_lo", "bi_hi", "bi_lo")

    def __init__(self, fit_res: dict, dev: torch.device):
        self.fit_res = fit_res
        self.cols = fit_res["cols"]
        self.cols_set = set(self.cols)
        self.agree_cols = fit_res.get("agree_meta_cols") or DEFAULT_AGREE_COLS
        self.has_agree = len(self.agree_cols) > 0
        reg_fn = fit_res["regimes_fn"]
        self.q_cut = float(fit_res.get("q_cut", getattr(reg_fn, "q_cut", 1.0)))
        self.t_cut = float(fit_res.get("t_cut", getattr(reg_fn, "t_cut", 1.0)))
        self.b_cut = float(getattr(reg_fn, "b_cut", 1.0))
        self.ag_med_hi = float(getattr(reg_fn, "ag_med_hi", 0.75) or 0.75)

        order = self.REGIME_ORDER_AG if self.has_agree else self.REGIME_ORDER_BASE
        W_tab = torch.zeros((len(order), len(EXPERT_NAMES)), device=dev, dtype=torch.float32)
        cols_t = torch.tensor(self.cols, device=dev, dtype=torch.long)
        for r_i, rnm in enumerate(order):
            W_tab[r_i, cols_t] = fit_res["w"][rnm].to(dev)
        self.W_table = W_tab
        self.W_table_cols = W_tab[:, cols_t].contiguous()

        mw = fit_res.get("mpoe_weights")
        self.mpoe_weights = torch.tensor(mw, device=dev, dtype=torch.float32) if mw is not None else None
        self.mpoe_eps = fit_res.get("mpoe_eps", (0.5, 0.5))

        self.has_base = EXPERT_IDX["tok_flow_0.035"] in self.cols_set
        self.has_rec = EXPERT_IDX["tok_rec"] in self.cols_set
        self.has_d32 = EXPERT_IDX["dmh32"] in self.cols_set
        self.has_d64 = EXPERT_IDX["dmh64_bi"] in self.cols_set

    def _regime_masks(self, M_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_bi = M_all[:, META_IDX["c_bi"]]
        c_tr = M_all[:, META_IDX["c_tr"]]
        c_qd = M_all[:, META_IDX["c_qd"]]
        ag = M_all[:, self.agree_cols].max(dim=1).values if self.has_agree else torch.zeros_like(c_bi)
        if not self.has_agree:
            masks = torch.stack([
                c_qd >= self.q_cut,
                (c_qd > 0) & (c_qd < self.q_cut),
                (c_qd == 0) & (c_tr >= self.t_cut),
                (c_qd == 0) & (c_tr > 0) & (c_tr < self.t_cut),
                (c_qd == 0) & (c_tr == 0) & (c_bi >= self.b_cut),
                (c_qd == 0) & (c_tr == 0) & (c_bi < self.b_cut),
            ], dim=1).float()
            return masks, ag

        ag_hi = ag >= 0.50
        ag_lo = ~ag_hi
        masks = torch.stack([
            ag_hi & (c_qd > 0),
            ag_hi & (c_qd == 0) & (c_tr >= self.t_cut),
            ag_hi & (c_qd == 0) & (c_tr < self.t_cut) & (ag >= self.ag_med_hi),
            ag_hi & (c_qd == 0) & (c_tr < self.t_cut) & (ag < self.ag_med_hi),
            ag_lo & (c_qd >= self.q_cut),
            ag_lo & (c_qd > 0) & (c_qd < self.q_cut),
            ag_lo & (c_qd == 0) & (c_tr >= self.t_cut),
            ag_lo & (c_qd == 0) & (c_tr > 0) & (c_tr < self.t_cut),
            ag_lo & (c_qd == 0) & (c_tr == 0) & (c_bi >= self.b_cut),
            ag_lo & (c_qd == 0) & (c_tr == 0) & (c_bi < self.b_cut),
        ], dim=1).float()
        return masks, ag

    def regime_weights_and_ids(self, M_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        masks, ag = self._regime_masks(M_all)
        return masks @ self.W_table, ag, masks.argmax(dim=1)

    def regime_weights_cols_and_ids(self, M_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        masks, ag = self._regime_masks(M_all)
        return masks @ self.W_table_cols, ag, masks.argmax(dim=1)


def _get_fast_fit_table(fit_res: dict, dev: torch.device) -> FastFitTable:
    fft = fit_res.get("_fast_fit_table")
    if fft is None or fft.W_table.device != dev:
        fft = FastFitTable(fit_res, dev)
        fit_res["_fast_fit_table"] = fft
    return fft


def _fast_rep_and_trigram_block_batch(pm: torch.Tensor, hist_t: torch.Tensor, rep_penalty: float) -> torch.Tensor:
    B, V = pm.shape
    L = hist_t.shape[1]
    if L > 0:
        tail = hist_t[:, max(0, L - 24):]
        pm.scatter_(1, tail, pm.gather(1, tail) * rep_penalty)
        if L >= 2:
            bg0 = hist_t[:, -2:-1]
            bg1 = hist_t[:, -1:]
            match_bg = (hist_t[:, :-2] == bg0) & (hist_t[:, 1:-1] == bg1)
            blk_toks = hist_t[:, 2:]
            buf = F.pad(pm, (0, 1))
            idx = torch.where(match_bg, blk_toks, V)
            buf.scatter_(1, idx, 0.0)
            pm = buf[:, :V]
    return pm / pm.sum(dim=-1, keepdim=True).clamp(min=1e-12)


class NonBPLM:
    """0-BP backbone + MKN hierarchical cluster/backoff n-grams + Hadamard DMH64 + Fisher-Newton MPoE."""

    def __init__(self, cfg: NonBPConfig, sppmi_uv: tuple[torch.Tensor, torch.Tensor]):
        assert cfg.vocab_size <= 65535, "16-bit n-gram packing requires vocab_size <= 65535"
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        V, dr = cfg.vocab_size, cfg.d_rand
        d_flow = 3 * (dr // 2)
        self.dist_scale = math.sqrt(dr) if cfg.dist_head_scale is None else cfg.dist_head_scale
        self.dmh_scale = (2.0 * math.log(max(2, V - 1))) if cfg.dmh_scale is None else cfg.dmh_scale
        self.tau_route = math.sqrt(3.0 / (4.0 * float(dr))) if cfg.nonbp_tau_route is None else cfg.nonbp_tau_route

        self.causal_off = 3
        k_max = max(cfg.k_macro, cfg.k_flow)
        self.ring_init_trigger = math.ceil(2.0 * k_max * math.log(max(2, k_max))) if cfg.ring_init_trigger is None else cfg.ring_init_trigger
        valid_per_step = cfg.batch_size * max(1, cfg.block_size - self.causal_off)
        self.reproj_interval = max(1, (4 * cfg.kvars_sub_n) // valid_per_step) if cfg.reproj_interval is None else cfg.reproj_interval

        g = torch.Generator(device=self.dev).manual_seed(cfg.seed)
        self.E_rand = F.normalize(torch.randn((V, dr), generator=g, device=self.dev), dim=-1)
        self.E_val_extra = F.normalize(torch.randn((V, dr), generator=g, device=self.dev), dim=-1)
        self.C_portal = F.normalize(torch.randn((cfg.k_hub, d_flow), generator=g, device=self.dev), dim=-1)

        g_prev = torch.Generator(device=self.dev).manual_seed(cfg.seed + 313)
        self.E_rand_prev = F.normalize(torch.randn((V, dr), generator=g_prev, device=self.dev), dim=-1)

        self.U_sem, self.V_sem = sppmi_uv
        eta_d = 1.0 / math.sqrt(float(dr))
        # Theorem 33: minimax midpoint of admissible semantic interval [0, 1/2]
        eta_val = 0.25
        # Theorem 34: exact rare-needle survival prior bias weight lambda* = 1 - 2*eta_val
        self.dmh_prior_lam = 1.0 - 2.0 * eta_val

        self.E_base = F.normalize(math.sqrt(1.0 - eta_d) * self.U_sem + math.sqrt(eta_d) * self.E_rand, dim=-1)
        self.W_dist = self.V_sem
        self.E_val_dmh = F.normalize(math.sqrt(eta_val) * self.V_sem + math.sqrt(1.0 - eta_val) * self.E_val_extra, dim=-1)

        self.C_macro = None
        self.macro_cnt = torch.zeros((cfg.k_macro, V), device=self.dev)
        self.macro_probs = None
        self.M_flow = self.V_flow = self.w_flow = self.r1_flow = self._kvars_cache = None
        self.flow_cnt = self.flow_probs = None
        self.M_micro = self.V_micro = self.w_micro = self.r1_micro = self._micro_cache = None
        self.micro_cnt = self.micro_probs = None

        self.uni_cnt = torch.full((V,), 0.5, device=self.dev)
        C_w, assign, _ = kmeans_v11(
            self.U_sem, k=cfg.k_wcls, sub_n=min(cfg.v11_sub_n, V),
            metric="spherical", polish_steps=cfg.polish_steps,
            return_assign=True, half_x=True, use_graph=(self.dev.type == "cuda"),
        )
        self.word_cls = assign.long()
        _, assign64, _ = kmeans_v11(
            self.U_sem, k=64, sub_n=min(cfg.v11_sub_n, V),
            metric="spherical", polish_steps=cfg.polish_steps,
            return_assign=True, half_x=True, use_graph=(self.dev.type == "cuda"),
        )
        self.word_cls64 = assign64.long()
        self.wcls_bi_cnt = torch.zeros((C_w.shape[0], V), device=self.dev)
        self.wcls_bi_probs = None

        cap = cfg.nonbp_ring_tokens
        self.ring_zf = torch.empty((cap, dr), device=self.dev, dtype=torch.float16)
        self.ring_flow = torch.empty((cap, d_flow), device=self.dev, dtype=torch.float16)
        self.ring_micro = torch.empty((cap, dr // 2), device=self.dev, dtype=torch.float16)
        self.ring_y = torch.empty((cap,), device=self.dev, dtype=torch.long)
        self.ring_ptr = 0
        self.ring_len = 0

        self.t_bi = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams, track_mkn=True)
        self.t_tri = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams, track_mkn=True)
        self.t_quad = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams, track_mkn=True)
        self.t_skip = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_cls_tri = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_cls_tri_sym = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_cls64_tri = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_cls_quad = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_cls64_quad = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_cls_bi2 = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_skip_tr = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_cls_quad_mid = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_skip_tr_end = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams)
        self.t_five = GPUSortedNGramTable(self.dev, cfg.nonbp_max_ngrams, track_mkn=True)

        self.p_cont: torch.Tensor | None = None
        self.kn_D: dict[str, float] = {}
        self._dirty_eval_cache = True
        self._fast_eval_cache: FastEvalCache | None = None

    def _all_tables(self) -> tuple[GPUSortedNGramTable, ...]:
        return (
            self.t_bi, self.t_tri, self.t_quad, self.t_skip,
            self.t_cls_tri, self.t_cls_tri_sym, self.t_cls64_tri,
            self.t_cls_quad, self.t_cls64_quad, self.t_cls_bi2, self.t_skip_tr,
            self.t_cls_quad_mid, self.t_skip_tr_end, self.t_five,
        )

    def _ngram_dict(self) -> dict[str, GPUSortedNGramTable]:
        return {
            "t_bi": self.t_bi, "t_tri": self.t_tri, "t_quad": self.t_quad, "t_skip": self.t_skip,
            "t_cls_tri": self.t_cls_tri, "t_cls_tri_sym": self.t_cls_tri_sym, "t_cls64_tri": self.t_cls64_tri,
            "t_cls_quad": self.t_cls_quad, "t_cls64_quad": self.t_cls64_quad, "t_cls_bi2": self.t_cls_bi2,
            "t_skip_tr": self.t_skip_tr, "t_cls_quad_mid": self.t_cls_quad_mid, "t_skip_tr_end": self.t_skip_tr_end,
            "t_five": self.t_five,
        }

    @staticmethod
    def _hash5(w_3, w_2, w0, w1):
        return ((w_3 * 2654435761) ^ (w_2 * 2246822519) ^ (w0 * 3266489917) ^ (w1 * 668265263)) & ((1 << 46) - 1)

    def state_dict(self) -> dict:
        self.flush_all_ngrams()
        return {
            "cfg": self.cfg,
            "uni_cnt": self.uni_cnt.cpu(),
            "macro_cnt": self.macro_cnt.cpu(),
            "C_macro": self.C_macro.cpu() if self.C_macro is not None else None,
            "M_flow": self.M_flow.cpu() if self.M_flow is not None else None,
            "V_flow": self.V_flow.cpu() if self.V_flow is not None else None,
            "w_flow": self.w_flow.cpu() if self.w_flow is not None else None,
            "r1_flow": tuple(t.cpu() for t in self.r1_flow) if self.r1_flow is not None else None,
            "flow_cnt": self.flow_cnt.cpu() if self.flow_cnt is not None else None,
            "M_micro": self.M_micro.cpu() if self.M_micro is not None else None,
            "V_micro": self.V_micro.cpu() if self.V_micro is not None else None,
            "w_micro": self.w_micro.cpu() if self.w_micro is not None else None,
            "r1_micro": tuple(t.cpu() for t in self.r1_micro) if self.r1_micro is not None else None,
            "micro_cnt": self.micro_cnt.cpu() if self.micro_cnt is not None else None,
            "C_portal": self.C_portal.cpu(),
            "word_cls": self.word_cls.cpu(),
            "word_cls64": self.word_cls64.cpu(),
            "wcls_bi_cnt": self.wcls_bi_cnt.cpu(),
            "ring_zf": self.ring_zf[:self.ring_len].cpu(),
            "ring_flow": self.ring_flow[:self.ring_len].cpu(),
            "ring_micro": self.ring_micro[:self.ring_len].cpu(),
            "ring_y": self.ring_y[:self.ring_len].cpu(),
            "ring_ptr": self.ring_ptr,
            "ring_len": self.ring_len,
            "ngrams": {k: tbl.state_dict() for k, tbl in self._ngram_dict().items()},
        }

    def load_state_dict(self, state: dict):
        self.uni_cnt.copy_(state["uni_cnt"].to(self.dev))
        self.macro_cnt.copy_(state["macro_cnt"].to(self.dev))
        if state["C_macro"] is not None:
            self.C_macro = state["C_macro"].to(self.dev)
        if state["M_flow"] is not None:
            self.M_flow = state["M_flow"].to(self.dev)
            self.V_flow = state["V_flow"].to(self.dev)
            self.w_flow = state["w_flow"].to(self.dev)
            self.r1_flow = tuple(t.to(self.dev) for t in state["r1_flow"]) if state["r1_flow"] is not None else None
            self._kvars_cache = self._build_cache_dict(self.M_flow, self.V_flow, self.w_flow, self.r1_flow)
            self.flow_cnt = state["flow_cnt"].to(self.dev)
        if state["M_micro"] is not None:
            self.M_micro = state["M_micro"].to(self.dev)
            self.V_micro = state["V_micro"].to(self.dev)
            self.w_micro = state["w_micro"].to(self.dev)
            self.r1_micro = tuple(t.to(self.dev) for t in state["r1_micro"]) if state["r1_micro"] is not None else None
            self._micro_cache = self._build_cache_dict(self.M_micro, self.V_micro, self.w_micro, self.r1_micro)
            self.micro_cnt = state["micro_cnt"].to(self.dev)
        self.C_portal = state["C_portal"].to(self.dev)
        self.word_cls = state["word_cls"].to(self.dev)
        self.word_cls64 = state["word_cls64"].to(self.dev)
        self.wcls_bi_cnt = state["wcls_bi_cnt"].to(self.dev)

        rlen = state["ring_len"]
        self.ring_len = rlen
        self.ring_ptr = state["ring_ptr"]
        if rlen > 0:
            self.ring_zf[:rlen].copy_(state["ring_zf"].to(self.dev))
            self.ring_flow[:rlen].copy_(state["ring_flow"].to(self.dev))
            self.ring_micro[:rlen].copy_(state["ring_micro"].to(self.dev))
            self.ring_y[:rlen].copy_(state["ring_y"].to(self.dev))

        ng_sd = state.get("ngrams", {})
        for name, tbl in self._ngram_dict().items():
            if name in ng_sd:
                tbl.load_state_dict(ng_sd[name])

        self._dirty_eval_cache = True
        self._fast_eval_cache = None
        self._refresh_eval_cache()

    def save_checkpoint(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"[CHECKPOINT] Saved NonBP model state to {path} ({os.path.getsize(path)/1e6:.1f} MB)")

    def load_checkpoint(self, path: str):
        state = torch.load(path, map_location=self.dev, weights_only=False)
        self.load_state_dict(state)
        print(f"[CHECKPOINT] Loaded NonBP model state from {path}")

    @staticmethod
    def _hash4(w_2, w0, w1):
        return ((w_2 * 1315423911) ^ (w0 * 2654435761) ^ (w1 * 2246822519)) & ((1 << 46) - 1)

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
        log_det_diag = torch.log(Vs).sum(dim=1)
        log_prior = torch.log(w.float().clamp(min=1e-6))
        M_inv_V = Mf * inv_V
        M_sq_inv_V = (Mf * M_inv_V).sum(dim=1)
        if r1 is not None:
            tilde_U, lam1, lam_perp = r1[0].float(), r1[1].float().clamp(min=1e-4), r1[2].float().clamp(min=1e-4)
            Q_r1 = torch.sqrt(((1.0 / lam_perp) - (1.0 / lam1)).clamp(min=0.0)).unsqueeze(1) * tilde_U * torch.sqrt(inv_V)
            D = float(Mf.shape[1])
            log_det_r1 = torch.log(lam1) + (D - 1.0) * torch.log(lam_perp)
            M_Q_r1 = (Mf * Q_r1).sum(dim=1)
            const_term = -0.5 * (M_sq_inv_V - M_Q_r1 * M_Q_r1 + log_det_diag + log_det_r1) + log_prior
        else:
            Q_r1 = M_Q_r1 = None
            const_term = -0.5 * (M_sq_inv_V + log_det_diag) + log_prior
        return {"inv_V": inv_V, "M_inv_V": M_inv_V, "M_sq_inv_V": M_sq_inv_V, "Q_r1": Q_r1, "M_Q_r1": M_Q_r1, "const_term": const_term}

    @staticmethod
    def _kvars_topk_with(c, X, k_top=4):
        inv_V = c["inv_V"]
        X_sq = (X * X) @ inv_V.T
        X_M = X @ c["M_inv_V"].T
        d2_diag = X_sq - 2.0 * X_M + c["M_sq_inv_V"].unsqueeze(0)
        if c["Q_r1"] is not None:
            XQ = X @ c["Q_r1"].T
            M_Q = c["M_Q_r1"].unsqueeze(0)
            proj = XQ - M_Q
            d2 = (d2_diag - proj * proj).clamp(min=0.0)
            scores = -0.5 * (X_sq - 2.0 * X_M - XQ * XQ + 2.0 * XQ * M_Q) + c["const_term"].unsqueeze(0)
        else:
            d2 = d2_diag.clamp(min=0.0)
            scores = -0.5 * (X_sq - 2.0 * X_M) + c["const_term"].unsqueeze(0)
        top_v, top_i = torch.topk(scores, k=min(k_top, scores.shape[1]), dim=-1)
        return top_v, top_i, d2.gather(1, top_i[:, :1]).squeeze(1)

    @torch.no_grad()
    def encode_coupled_flows(self, idx: torch.Tensor, return_state: bool = False):
        e_seq = self.E_base[idx]
        s_seq = apply_complex_spiral(e_seq, block_size=self.cfg.block_size)
        z_macro, tau_flow, z_micro, v_fast = build_local_flow(s_seq, e_seq)
        B, T, d_fl = tau_flow.shape
        K_hub = self.C_portal.shape[0]
        tau_portal, hub_decay, hub_couple = _portal_params(K_hub, d_fl)
        w_hub = F.softmax(self._krein_score(tau_flow.reshape(-1, d_fl), self.C_portal).view(B, T, -1) / tau_portal, dim=-1)
        if T <= 512:
            M_c = _get_causal_exp_mat(max(T, 512), hub_decay, strict=True, device=self.dev)[:T, :T]
            A_hub = torch.bmm(w_hub, w_hub.transpose(1, 2)) * M_c.unsqueeze(0)
            coupled = torch.bmm(A_hub, tau_flow)
            tau_coupled = F.normalize(tau_flow + hub_couple * coupled, dim=-1)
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
                inp = (w_hub[bs:be].unsqueeze(-1) * tau_flow[bs:be].unsqueeze(2)).float()
                I_f = torch.fft.rfft(inp, n=n_fft, dim=1)
                hub_mem[bs:be] = torch.fft.irfft(I_f * H_f.view(1, -1, 1, 1), n=n_fft, dim=1)[:, :T]
            tau_coupled = F.normalize(tau_flow + hub_couple * (w_hub.unsqueeze(-1) * hub_mem).sum(dim=2), dim=-1)
            if return_state:
                hub_after_last = hub_mem[:, -1] + w_hub[:, -1].unsqueeze(-1) * tau_flow[:, -1].unsqueeze(1)
        if not return_state:
            return z_macro, tau_coupled, z_micro, e_seq
        return z_macro, tau_coupled, z_micro, e_seq, (
            s_seq[:, -1].clone(), z_micro[:, -1].clone(), v_fast[:, -1].clone(), hub_after_last.clone(), e_seq[:, -1].clone()
        )

    @torch.no_grad()
    def _push_ring(self, zf_f, fl_f, mi_f, y_f):
        n, cap = y_f.shape[0], self.ring_y.shape[0]
        zf_h, fl_h, mi_h = zf_f.half(), fl_f.half(), mi_f.half()
        if n >= cap:
            self.ring_zf.copy_(zf_h[-cap:]); self.ring_flow.copy_(fl_h[-cap:])
            self.ring_micro.copy_(mi_h[-cap:]); self.ring_y.copy_(y_f[-cap:])
            self.ring_ptr, self.ring_len = 0, cap
            return
        end = self.ring_ptr + n
        if end <= cap:
            self.ring_zf[self.ring_ptr:end].copy_(zf_h); self.ring_flow[self.ring_ptr:end].copy_(fl_h)
            self.ring_micro[self.ring_ptr:end].copy_(mi_h); self.ring_y[self.ring_ptr:end].copy_(y_f)
        else:
            first = cap - self.ring_ptr
            self.ring_zf[self.ring_ptr:].copy_(zf_h[:first]); self.ring_flow[self.ring_ptr:].copy_(fl_h[:first])
            self.ring_micro[self.ring_ptr:].copy_(mi_h[:first]); self.ring_y[self.ring_ptr:].copy_(y_f[:first])
            rem = n - first
            self.ring_zf[:rem].copy_(zf_h[first:]); self.ring_flow[:rem].copy_(fl_h[first:])
            self.ring_micro[:rem].copy_(mi_h[first:]); self.ring_y[:rem].copy_(y_f[first:])
        self.ring_ptr = end % cap
        self.ring_len = min(cap, self.ring_len + n)

    @torch.no_grad()
    def rebuild_clusters_from_ring(self):
        n = self.ring_len
        if n < 64:
            return
        zf = self.ring_zf[:n].float()
        fl = self.ring_flow[:n].float()
        mi = self.ring_micro[:n].float()
        yy = self.ring_y[:n]

        sub_n = min(self.cfg.v11_sub_n, n)
        idx_sub = slice(max(0, n - self.cfg.kvars_sub_n), n)
        sub_len = float(min(self.cfg.kvars_sub_n, n))

        d_flow = float(fl.shape[-1])
        d_micro = float(mi.shape[-1])

        lw_shrink_flow = d_flow / math.log(max(2.0, sub_len))
        lw_shrink_micro = d_micro / math.log(max(2.0, sub_len))
        fisher_collide_flow = 2.0 / d_flow
        fisher_collide_micro = 2.0 / d_micro
        mp_robust_q = 0.9987
        em_iters_opt = 1

        M, Vd, cw, af, info = kvars_fit(
            fl[idx_sub],
            k_init=min(self.cfg.k_flow, n),
            em_iters=em_iters_opt,
            auto_merge=True,
            collide_drop_thresh=fisher_collide_flow,
            use_rank1=True,
            rank1_shrink=lw_shrink_flow,
            robust_cap_q=mp_robust_q,
        )
        self.M_flow, self.V_flow, self.w_flow, self.r1_flow = M, Vd, cw, info.get("rank1", None)
        self._kvars_cache = self._build_cache_dict(M, Vd, cw, self.r1_flow)
        self.flow_cnt = torch.zeros((M.shape[0], self.cfg.vocab_size), device=self.dev)
        self.flow_cnt.index_put_((af, yy[idx_sub]), torch.ones_like(yy[idx_sub], dtype=torch.float32), accumulate=True)

        Mm, Vm, wm, am_fit, info_m = kvars_fit(
            mi[idx_sub],
            k_init=min(self.cfg.k_micro_max, n),
            em_iters=em_iters_opt,
            auto_merge=True,
            collide_drop_thresh=fisher_collide_micro,
            use_rank1=True,
            rank1_shrink=lw_shrink_micro,
            robust_cap_q=mp_robust_q,
        )
        self.M_micro, self.V_micro, self.w_micro, self.r1_micro = Mm, Vm, wm, info_m.get("rank1", None)
        self._micro_cache = self._build_cache_dict(Mm, Vm, wm, self.r1_micro)
        self.micro_cnt = torch.zeros((Mm.shape[0], self.cfg.vocab_size), device=self.dev)
        self.micro_cnt.index_put_((am_fit, yy[idx_sub]), torch.ones_like(yy[idx_sub], dtype=torch.float32), accumulate=True)

        Cm, am, _ = kmeans_v11(
            zf,
            k=min(self.cfg.k_macro, n),
            sub_n=sub_n,
            metric="spherical",
            polish_steps=self.cfg.polish_steps,
            return_assign=True,
            half_x=True,
            use_graph=(self.dev.type == "cuda"),
        )
        self.C_macro = F.normalize(Cm.float(), dim=-1)
        self.macro_cnt = torch.zeros((self.C_macro.shape[0], self.cfg.vocab_size), device=self.dev)
        self.macro_cnt.index_put_((am, yy), torch.ones_like(yy, dtype=torch.float32), accumulate=True)

        self.C_portal = triton_reproject_engine_step(
            fl, self.C_portal, sub_n=sub_n, steps=2, metric="spherical",
            half_x=(self.dev.type == "cuda"), use_graph=(self.dev.type == "cuda"),
        ).float()
        self._dirty_eval_cache = True
        self._fast_eval_cache = None

    @torch.no_grad()
    def reproject_step(self):
        n = self.ring_len
        if n < 64:
            return
        sub_n = min(self.cfg.v11_sub_n, n)
        sub_k = min(n, self.cfg.kvars_sub_n)
        on_cuda = self.dev.type == "cuda"

        fl_in = self.ring_flow[:n] if on_cuda else self.ring_flow[:n].float()
        zf_in = self.ring_zf[:n] if on_cuda else self.ring_zf[:n].float()
        self.C_portal = triton_reproject_engine_step(
            fl_in, self.C_portal, sub_n=sub_n, steps=1, metric="spherical", half_x=on_cuda, use_graph=on_cuda
        ).float()
        if self.C_macro is not None:
            Cm_new = triton_reproject_engine_step(
                zf_in, self.C_macro, sub_n=sub_n, steps=1, metric="spherical", half_x=on_cuda, use_graph=on_cuda
            ).float()
            if Cm_new.shape[0] == self.C_macro.shape[0]:
                self.C_macro = Cm_new

        fl_k = self.ring_flow[n - sub_k:n].float()
        mi_k = self.ring_micro[n - sub_k:n].float()
        d_flow = float(fl_k.shape[-1])
        d_micro = float(mi_k.shape[-1])
        prior_w_flow = 2.0 * math.sqrt(d_flow)
        prior_w_micro = 2.0 * math.sqrt(d_micro)
        mp_robust_q = 0.9987

        if self.M_flow is not None:
            M_old = self.M_flow
            M, Vd, cw, _, info = kvars_reproject_step(
                fl_k, M_old, self.V_flow, self.w_flow,
                em_iters=1, auto_merge=False, allow_split=False,
                use_rank1=True, rank1_prev=self.r1_flow,
                prior_weight=prior_w_flow, robust_cap_q=mp_robust_q,
            )
            self.flow_cnt = _transport_counts_if_changed(M_old, M, Vd, self.flow_cnt, sub_n=sub_k)
            self.M_flow, self.V_flow, self.w_flow = M, Vd, cw
            r1_n = info.get("rank1", None)
            self.r1_flow = r1_n if (r1_n is not None and r1_n[0].shape[0] == M.shape[0]) else None
            self._kvars_cache = self._build_cache_dict(M, Vd, cw, self.r1_flow)
        if self.M_micro is not None:
            Mm_old = self.M_micro
            Mm, Vm, wm, _, info_m = kvars_reproject_step(
                mi_k, Mm_old, self.V_micro, self.w_micro,
                em_iters=1, auto_merge=False, allow_split=False,
                use_rank1=True, rank1_prev=self.r1_micro,
                prior_weight=prior_w_micro, robust_cap_q=mp_robust_q,
            )
            self.micro_cnt = _transport_counts_if_changed(Mm_old, Mm, Vm, self.micro_cnt, sub_n=sub_k)
            self.M_micro, self.V_micro, self.w_micro = Mm, Vm, wm
            r1_m = info_m.get("rank1", None)
            self.r1_micro = r1_m if (r1_m is not None and r1_m[0].shape[0] == Mm.shape[0]) else None
            self._micro_cache = self._build_cache_dict(Mm, Vm, wm, self.r1_micro)
        self._dirty_eval_cache = True
        self._fast_eval_cache = None

    @torch.no_grad()
    def observe_batch(self, bx: torch.Tensor, by: torch.Tensor, step: int):
        T = bx.shape[1]
        use_bf16 = self.cfg.train_bf16 and (self.dev.type == "cuda")
        if T <= 512:
            n_pairs = self.cfg.d_rand // 2
            d_fl = 3 * n_pairs
            _, hub_decay, _ = _portal_params(self.C_portal.shape[0], d_fl)
            if use_bf16:
                C_sp, S_sp = _get_spiral_bf16(T, n_pairs, self.dev, block_size=self.cfg.block_size)
                M_c = _get_causal_exp_bf16(T, hub_decay, strict=True, device=self.dev)
            else:
                C_sp, S_sp = _get_spiral_f32(T, n_pairs, self.dev, block_size=self.cfg.block_size)
                M_c = _get_causal_exp_mat(max(T, 512), hub_decay, strict=True, device=self.dev)[:T, :T]
            if self.cfg.compile_train and self.dev.type == "cuda":
                encode_fn, assign_fn = _get_compiled_train_fns(use_bf16)
            else:
                encode_fn = _train_encode_pure_bf16 if use_bf16 else _train_encode_pure_fp32
                assign_fn = _train_assign_pure_bf16 if use_bf16 else _train_assign_pure_fp32
            zm, fl, mi = encode_fn(self.E_base, self.C_portal, bx, C_sp, S_sp, M_c)
        else:
            zm, fl, mi, _ = self.encode_coupled_flows(bx)
            assign_fn = _train_assign_pure_bf16 if use_bf16 else _train_assign_pure_fp32

        off = min(self.causal_off, T - 1)
        zm_f = zm[:, off:].reshape(-1, zm.shape[-1])
        fl_f = fl[:, off:].reshape(-1, fl.shape[-1])
        mi_f = mi[:, off:].reshape(-1, mi.shape[-1])
        yy_f = by[:, off:].reshape(-1)
        self._push_ring(zm_f, fl_f, mi_f, yy_f)

        V = self.cfg.vocab_size
        by_flat = by.reshape(-1)
        self.uni_cnt.index_add_(0, by_flat, torch.ones(by_flat.numel(), device=self.dev))

        cls_bx = self.word_cls[bx]
        cls64_bx = self.word_cls64[bx]
        self.wcls_bi_cnt.view(-1).index_add_(
            0, cls_bx.reshape(-1) * V + by_flat, torch.ones(by_flat.numel(), device=self.dev)
        )

        self.t_bi.push((bx.reshape(-1) << 16) | by_flat)
        if T >= 2:
            w0, w1, wt = bx[:, :-1].reshape(-1), bx[:, 1:].reshape(-1), by[:, 1:].reshape(-1)
            c0, c1 = cls_bx[:, :-1].reshape(-1), cls_bx[:, 1:].reshape(-1)
            c64_0 = cls64_bx[:, :-1].reshape(-1)
            self.t_tri.push((w0 << 32) | (w1 << 16) | wt)
            self.t_skip.push((w0 << 16) | wt)
            self.t_cls_tri.push((c0 << 32) | (w1 << 16) | wt)
            self.t_cls_tri_sym.push((w0 << 32) | (c1 << 16) | wt)
            self.t_cls64_tri.push((c64_0 << 32) | (w1 << 16) | wt)
            self.t_cls_bi2.push((c0 << 32) | (c1 << 16) | wt)
        if T >= 3:
            w_2, w0_q, w1_q, wt_q = bx[:, :-2].reshape(-1), bx[:, 1:-1].reshape(-1), bx[:, 2:].reshape(-1), by[:, 2:].reshape(-1)
            c_2 = cls_bx[:, :-2].reshape(-1)
            c0_q = cls_bx[:, 1:-1].reshape(-1)
            c64_2 = cls64_bx[:, :-2].reshape(-1)
            self.t_quad.push((self._hash4(w_2, w0_q, w1_q) << 16) | wt_q)
            self.t_cls_quad.push((c_2 << 48) | (w0_q << 32) | (w1_q << 16) | wt_q)
            self.t_cls64_quad.push((c64_2 << 48) | (w0_q << 32) | (w1_q << 16) | wt_q)
            self.t_skip_tr.push((w_2 << 32) | (w1_q << 16) | wt_q)
            self.t_cls_quad_mid.push((w_2 << 40) | (c0_q << 32) | (w1_q << 16) | wt_q)
            self.t_skip_tr_end.push((w_2 << 32) | (w0_q << 16) | wt_q)
        if T >= 4:
            self.t_five.push((self._hash5(bx[:, :-3].reshape(-1), bx[:, 1:-2].reshape(-1), bx[:, 2:-1].reshape(-1), bx[:, 3:].reshape(-1)) << 16) | by[:, 3:].reshape(-1))
        if self.M_flow is None:
            if self.ring_len >= self.ring_init_trigger:
                self.rebuild_clusters_from_ring()
        else:
            ones = torch.ones_like(yy_f, dtype=torch.float32)
            kc, mc = self._kvars_cache, self._micro_cache
            top_i, am, top_mi = assign_fn(
                fl_f, mi_f, zm_f, self.C_macro,
                kc["inv_V"], kc["M_inv_V"], kc["const_term"], kc["Q_r1"], kc["M_Q_r1"],
                mc["inv_V"], mc["M_inv_V"], mc["const_term"], mc["Q_r1"], mc["M_Q_r1"],
            )
            self.flow_cnt.view(-1).index_add_(0, top_i * V + yy_f, ones)
            self.macro_cnt.view(-1).index_add_(0, am * V + yy_f, ones)
            self.micro_cnt.view(-1).index_add_(0, top_mi * V + yy_f, ones)

        if step % self.reproj_interval == 0:
            self.reproject_step()

        flush_interval = min(128, max(1, self.cfg.nonbp_max_ngrams // max(1, self.cfg.batch_size * self.cfg.block_size)))
        if step % flush_interval == 0:
            for tbl in self._all_tables():
                over = tbl.full_k.shape[0] > int(1.20 * tbl.max_entries)
                tbl.flush(prune=over, build_ctx=False)
        self._dirty_eval_cache = True
        self._fast_eval_cache = None

    @torch.no_grad()
    def flush_all_ngrams(self):
        for tbl in self._all_tables():
            tbl.flush(prune=True, build_ctx=True)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _refresh_eval_cache(self):
        if not self._dirty_eval_cache:
            return
        self.flush_all_ngrams()
        if self.M_flow is None:
            self.rebuild_clusters_from_ring()

        V = self.cfg.vocab_size
        uni_p = self.uni_cnt / self.uni_cnt.sum()
        a_macro = empirical_dirichlet_precision(self.macro_cnt, uni_p)
        a_flow  = empirical_dirichlet_precision(self.flow_cnt, uni_p)
        a_micro = empirical_dirichlet_precision(self.micro_cnt, uni_p)
        a_wcls  = empirical_dirichlet_precision(self.wcls_bi_cnt, uni_p)

        mp = self.macro_cnt + a_macro * uni_p.unsqueeze(0)
        self.macro_probs = (mp / mp.sum(dim=-1, keepdim=True)).bfloat16()

        fp = self.flow_cnt + a_flow * uni_p.unsqueeze(0)
        self.flow_probs = (fp / fp.sum(dim=-1, keepdim=True)).bfloat16()

        sp = self.micro_cnt + a_micro * uni_p.unsqueeze(0)
        self.micro_probs = (sp / sp.sum(dim=-1, keepdim=True)).bfloat16()

        wp = self.wcls_bi_cnt + a_wcls * uni_p.unsqueeze(0)
        self.wcls_bi_probs = wp / wp.sum(dim=-1, keepdim=True)

        if self.t_bi.full_k.numel() > 0:
            cont_cnt = torch.bincount(self.t_bi.full_k & 0xFFFF, minlength=V).float()
            a_cont = empirical_dirichlet_precision(cont_cnt.unsqueeze(0), uni_p)
            p_c = cont_cnt + a_cont * uni_p
            self.p_cont = (p_c / p_c.sum().clamp(min=1e-12)).contiguous()
        else:
            self.p_cont = uni_p.contiguous()

        kn_tbls = {
            "bi": self.t_bi, "tri": self.t_tri, "quad": self.t_quad,
            "cls_tri": self.t_cls_tri, "cls_quad": self.t_cls_quad,
            "cls_quad_mid": self.t_cls_quad_mid, "skip_tr": self.t_skip_tr, "skip_tr_end": self.t_skip_tr_end,
        }
        for nm, tbl in kn_tbls.items():
            if tbl.full_c.numel() > 0:
                c = tbl.full_c
                n1 = float((c == 1.0).sum().item())
                n2 = float((c == 2.0).sum().item())
                d_val = (n1 / (n1 + 2.0 * n2)) if (n1 > 0.0 and n2 > 0.0) else 0.5
                self.kn_D[nm] = max(1e-3, min(1.0 - 1e-3, d_val))
            else:
                self.kn_D[nm] = 0.5

        self._dirty_eval_cache = False
        self._fast_eval_cache = FastEvalCache(self)

    def _get_eval_cache(self) -> FastEvalCache:
        self._refresh_eval_cache()
        if self._fast_eval_cache is None:
            self._fast_eval_cache = FastEvalCache(self)
        return self._fast_eval_cache

    def _tok_attention_mats(self, e_seq: torch.Tensor, fl: torch.Tensor):
        B, T, _ = e_seq.shape
        T_fl = float(T)
        d_fl = float(fl.shape[-1])
        mask_lt = torch.tril(torch.ones((T, T), device=self.dev, dtype=torch.bool), diagonal=-1)

        rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
        alpha_floor = 0.5 + 0.5 / math.sqrt(d_fl)  # Theorem 36 (~0.536 at d_fl=192)
        alpha = max(alpha_floor, 1.0 - rho)
        rep_base = F.normalize(torch.cat([math.sqrt(alpha) * e_seq, math.sqrt(1.0 - alpha) * fl], dim=-1), dim=-1)
        temp_b = 1.0 / math.sqrt(rep_base.shape[-1])

        w_curr = math.sqrt(alpha / 2.0)
        w_prev = math.sqrt(alpha / 2.0)
        w_fl_ctx = math.sqrt(1.0 - alpha)
        e_prev = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        rep_ctx = F.normalize(torch.cat([w_curr * e_seq, w_prev * e_prev, w_fl_ctx * fl], dim=-1), dim=-1)
        temp_c = 1.0 / math.sqrt(rep_ctx.shape[-1])
        tau_rec_soft = math.sqrt(math.log(max(2, self.cfg.k_hub)) / float(rep_ctx.shape[-1]))

        m_alibi = temp_c * math.sqrt(math.log(max(2.0, T_fl)))
        j_ramp = m_alibi * (torch.arange(T, device=self.dev, dtype=torch.float32) / max(1.0, T_fl)).unsqueeze(0)

        sim_b = torch.bmm(rep_base, rep_base.transpose(1, 2)).masked_fill(~mask_lt.unsqueeze(0), -1e4)
        A_base = F.softmax(sim_b / temp_b, dim=-1)
        A_base[:, 0, :] = 0.0

        sim_c = (torch.bmm(rep_ctx, rep_ctx.transpose(1, 2)) + j_ramp).masked_fill(~mask_lt.unsqueeze(0), -1e4)
        A_ctx = F.softmax(sim_c / temp_c, dim=-1)
        A_ctx[:, 0, :] = 0.0

        A_ctx_soft = F.softmax(sim_c / tau_rec_soft, dim=-1)
        A_ctx_soft[:, 0, :] = 0.0
        return A_base, A_ctx, A_ctx_soft, mask_lt

    @staticmethod
    def _dmh_surprisal_beta(tok_ids: torch.Tensor, uni_p: torch.Tensor) -> torch.Tensor:
        lp = -torch.log(uni_p.clamp(min=1e-9))
        mu = (uni_p * lp).sum()
        return (lp[tok_ids] / (2.0 * mu)).clamp(min=0.0, max=1.0)

    def _dmh_params(self, vx: torch.Tensor, uni_p: torch.Tensor, bigram: bool):
        if bigram:
            H = self.cfg.dmh_bi_heads
            prev = torch.cat([vx[:, :1], vx[:, :-1]], dim=1)
            K = F.normalize(self.E_rand[vx] * self.E_rand_prev[prev], dim=-1)
            head_ids = (((vx * 2654435761) ^ (prev * 2246822519)) >> 16) & (H - 1)
        else:
            H = self.cfg.dmh_heads
            K = self.E_rand[vx]
            head_ids = ((vx * 2654435761) >> 16) & (H - 1)
        return K, head_ids, self._dmh_surprisal_beta(vx, uni_p)

    @torch.no_grad()
    def _fast_dmh_scan_last(self, fc: FastEvalCache, vx: torch.Tensor, bigram: bool):
        B, T = vx.shape
        H = self.cfg.dmh_bi_heads if bigram else self.cfg.dmh_heads
        decay = (1.0 - (0.5 if bigram else 1.0) / float(T)) if (self.cfg.dmh_decay is None) else (
            self.cfg.dmh_bi_decay if bigram else self.cfg.dmh_decay
        )
        dh = self.cfg.d_rand
        K, head_ids, write_beta = self._dmh_params(vx, fc.uni_p, bigram)
        V_seq = fc.E_val_dmh[vx]

        S = torch.zeros((B, H, dh, dh), device=self.dev, dtype=torch.float32)
        if T > 1:
            h_pre = head_ids[:, :-1]
            b_off = (torch.arange(B, device=self.dev) * H).unsqueeze(1)
            flat_h = (b_off + h_pre).reshape(-1)
            order = torch.argsort(flat_h, stable=True)
            counts = torch.bincount(flat_h, minlength=B * H)
            L_max = int(counts.max().item())
            if L_max > 0:
                offsets = torch.cumsum(counts, dim=0) - counts
                pos_in_h = torch.arange(flat_h.numel(), device=self.dev) - torch.repeat_interleave(
                    offsets, counts, output_size=flat_h.numel()
                )
                idx_mat = torch.full((B * H, L_max), -1, device=self.dev, dtype=torch.long)
                idx_mat[flat_h[order], pos_in_h] = order
                valid = idx_mat >= 0
                idx_safe = idx_mat.clamp(min=0)
                b_idx = idx_safe // (T - 1)
                t_idx = idx_safe % (T - 1)

                K_pad = K[b_idx, t_idx]
                V_pad = V_seq[b_idx, t_idx + 1]
                beta_pad = write_beta[b_idx, t_idx]
                S_flat = S.view(B * H, dh, dh)

                for l in range(L_max):
                    kl = K_pad[:, l, :]
                    pred = torch.bmm(S_flat, kl.unsqueeze(-1)).squeeze(-1)
                    S_next = decay * S_flat + beta_pad[:, l].view(-1, 1, 1) * torch.bmm(
                        (V_pad[:, l, :] - pred).unsqueeze(-1), kl.unsqueeze(1)
                    )
                    S_flat.copy_(torch.where(valid[:, l].view(-1, 1, 1), S_next, S_flat))

        b_ar = torch.arange(B, device=self.dev)
        rt = torch.bmm(S[b_ar, head_ids[:, -1]], K[:, -1, :].unsqueeze(-1)).squeeze(-1)
        p_d = F.softmax(self.dmh_scale * (rt.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)
        return S, p_d, rt.norm(dim=-1), K[:, -1].clone(), head_ids[:, -1].clone(), write_beta[:, -1].clone()

    @torch.no_grad()
    def _dmh_scan_ret(self, vx: torch.Tensor, uni_p: torch.Tensor, bigram: bool) -> torch.Tensor:
        B, T = vx.shape
        H = self.cfg.dmh_bi_heads if bigram else self.cfg.dmh_heads
        decay = (1.0 - (0.5 if bigram else 1.0) / float(T)) if (self.cfg.dmh_decay is None) else (
            self.cfg.dmh_bi_decay if bigram else self.cfg.dmh_decay
        )
        dh = self.cfg.d_rand
        K, head_ids, write_beta = self._dmh_params(vx, uni_p, bigram)
        V_seq = self.E_val_dmh[vx]
        if T <= 1:
            return torch.zeros((B, T, dh), device=self.dev, dtype=torch.float32)

        b_off = (torch.arange(B, device=self.dev) * H).unsqueeze(1)
        flat_h = (b_off + head_ids).reshape(-1)
        order = torch.argsort(flat_h, stable=True)
        counts = torch.bincount(flat_h, minlength=B * H)
        L_max = int(counts.max().item())
        if L_max == 0:
            return torch.zeros((B, T, dh), device=self.dev, dtype=torch.float32)

        S_flat = torch.zeros((B * H, dh, dh), device=self.dev, dtype=torch.float32)
        offsets = torch.cumsum(counts, dim=0) - counts
        pos_in_h = torch.arange(B * T, device=self.dev) - torch.repeat_interleave(
            offsets, counts, output_size=B * T
        )
        idx_mat = torch.full((B * H, L_max), -1, device=self.dev, dtype=torch.long)
        idx_mat[flat_h[order], pos_in_h] = order
        valid = idx_mat >= 0
        idx_safe = idx_mat.clamp(min=0)

        V_next_seq = torch.cat([V_seq[:, 1:], V_seq[:, :1]], dim=1)
        K_pad = K.reshape(B * T, dh)[idx_safe]
        V_pad = V_next_seq.reshape(B * T, dh)[idx_safe]
        beta_pad = write_beta.reshape(B * T)[idx_safe]

        ret_pad = torch.empty((B * H, L_max, dh), device=self.dev, dtype=torch.float32)
        for l in range(L_max):
            kl = K_pad[:, l, :]
            rt = torch.bmm(S_flat, kl.unsqueeze(-1)).squeeze(-1)
            ret_pad[:, l, :] = rt
            if l < L_max - 1:
                S_flat = decay * S_flat + beta_pad[:, l].view(-1, 1, 1) * torch.bmm(
                    (V_pad[:, l, :] - rt).unsqueeze(-1), kl.unsqueeze(1)
                )

        ret_flat = torch.empty((B * T, dh), device=self.dev, dtype=torch.float32)
        ret_flat[idx_mat[valid]] = ret_pad[valid]
        return ret_flat.view(B, T, dh)

    @torch.no_grad()
    def _dmh_scan_batch(self, vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, A_base, bigram: bool):
        B, T = vx.shape
        dh = self.cfg.d_rand
        ret_f = self._dmh_scan_ret(vx, uni_p, bigram).reshape(-1, dh)
        yy_f = vy.reshape(-1)
        d_norm = ret_f.norm(dim=-1)
        next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
        A_c_flat = A_ctx.reshape(B * T, T)
        A_b_flat = A_base.reshape(B * T, T) if A_base is not None else None

        p_y = torch.empty((B * T,), device=self.dev, dtype=torch.float32)
        ag_ctx = torch.empty((B * T,), device=self.dev, dtype=torch.float32)
        ag_base = torch.empty((B * T,), device=self.dev, dtype=torch.float32) if A_base is not None else None
        for s in range(0, B * T, 1024):
            e = min(B * T, s + 1024)
            p_d = F.softmax(self.dmh_scale * (ret_f[s:e].bfloat16() @ E_val_t_bf) + self.dmh_prior_lam * b_tok_bf, dim=-1, dtype=torch.float32)
            p_y[s:e] = p_d.gather(1, yy_f[s:e].unsqueeze(1)).squeeze(1)
            b_idx = torch.arange(s, e, device=self.dev) // T
            p_ctx = p_d.gather(1, next_tok[b_idx])
            ag_ctx[s:e] = (A_c_flat[s:e] * p_ctx).sum(dim=-1)
            if ag_base is not None:
                ag_base[s:e] = (A_b_flat[s:e] * p_ctx).sum(dim=-1)
        return p_y, ag_ctx, ag_base, d_norm

    @torch.no_grad()
    def collect_all(self, batches):
        fc = self._get_eval_cache()
        tau = self.tau_route
        uni_p, p_cont_vec, b_tok_bf, W_t_bf, E_val_t_bf = fc.uni_p, fc.p_cont, fc.b_tok_bf, fc.W_t_bf, fc.E_val_t_bf

        P_list, M_list = [], []
        for vx, vy in batches:
            B, T = vx.shape
            zm, fl, mi, e_seq = self.encode_coupled_flows(vx)
            tau_sharp, tau_soft, tau_topic, doc_decay = _eval_flow_params(fl.shape[-1], self.cfg.k_hub, T)

            A_base, A_ctx, A_ctx_soft, mask_lt = self._tok_attention_mats(e_seq, fl)
            next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)
            match = ((next_tok.unsqueeze(1) == vy.unsqueeze(2)) & mask_lt.unsqueeze(0)).float()

            sim_fl = self._krein_pair_batch(fl).masked_fill(~mask_lt.unsqueeze(0), -1e4)
            A_soft = F.softmax(sim_fl / tau_soft, dim=-1); A_soft[:, 0, :] = 0.0
            A_sharp = F.softmax(sim_fl / tau_sharp, dim=-1); A_sharp[:, 0, :] = 0.0
            A_topic = F.softmax(sim_fl / tau_topic, dim=-1); A_topic[:, 0, :] = 0.0
            p_fl_soft = (A_soft * match).sum(dim=-1).reshape(-1)
            p_fl_sharp = (A_sharp * match).sum(dim=-1).reshape(-1)
            p_fl_topic = (A_topic * match).sum(dim=-1).reshape(-1)
            W_doc = _get_causal_exp_mat(max(T, 512), doc_decay, strict=True, device=self.dev)[:T, :T]
            p_doc_uni = ((W_doc.unsqueeze(0) * match).sum(dim=-1) / W_doc.sum(dim=-1).clamp(min=1e-6).unsqueeze(0)).reshape(-1)

            p_tf_base = (A_base * match).sum(dim=-1).reshape(-1)
            p_tok_rec = (A_ctx * match).sum(dim=-1).reshape(-1)
            p_tok_rec_soft = (A_ctx_soft * match).sum(dim=-1).reshape(-1)
            max_att_ctx = A_ctx.max(dim=-1).values.reshape(-1)

            p_d1, ag1_c, ag1_b, d1_norm = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, A_base, bigram=False)
            p_dbi, agbi_c, _, _ = self._dmh_scan_batch(vx, vy, uni_p, b_tok_bf, E_val_t_bf, A_ctx, None, bigram=True)

            zm_f, fl_f, mi_f, vy_f = zm.reshape(-1, zm.shape[-1]), fl.reshape(-1, fl.shape[-1]), mi.reshape(-1, mi.shape[-1]), vy.reshape(-1)
            N = vy_f.numel()
            pm_y = torch.empty((N,), device=self.dev)
            pf_y = torch.empty((N,), device=self.dev)
            ps_y = torch.empty((N,), device=self.dev)
            p_dist_y = torch.empty((N,), device=self.dev)
            for s in range(0, N, 1024):
                e = min(N, s + 1024)
                yy_c = vy_f[s:e].unsqueeze(1)
                vf, if_, _ = self._kvars_topk_with(self._kvars_cache, fl_f[s:e], k_top=4)
                pf = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1)
                vs, is_, _ = self._kvars_topk_with(self._micro_cache, mi_f[s:e], k_top=4)
                ps = (F.softmax(vs, dim=-1).bfloat16().unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1)
                vm, im = torch.topk(self._krein_score(zm_f[s:e], self.C_macro), k=4, dim=-1)
                pm = (F.softmax(vm / tau, dim=-1).bfloat16().unsqueeze(-1) * self.macro_probs[im]).sum(dim=1)
                pm_y[s:e] = pm.gather(1, yy_c).squeeze(1).float()
                pf_y[s:e] = pf.gather(1, yy_c).squeeze(1).float()
                ps_y[s:e] = ps.gather(1, yy_c).squeeze(1).float()
                q_c = F.normalize(zm_f[s:e], dim=-1).bfloat16()
                p_dist_y[s:e] = torch.exp(F.log_softmax(self.dist_scale * (q_c @ W_t_bf) + b_tok_bf, dim=-1, dtype=torch.float32).gather(1, yy_c).squeeze(1))

            pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
            has1, has2, has3 = pos_t >= 1, pos_t >= 2, pos_t >= 3
            w1 = vx.reshape(-1)
            w0 = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
            w_2 = torch.cat([vx[:, :2], vx[:, :-2]], dim=1).reshape(-1)
            w_3 = torch.cat([vx[:, :3], vx[:, :-3]], dim=1).reshape(-1)
            all_true = torch.ones_like(has1)

            c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]
            p_wb = self.wcls_bi_probs[c1_256, vy_f]
            p_sk, _ = self.t_skip.lookup_probs(w0, vy_f, has1)

            c_bi_hit, c_bi, fb1, fb2, fb3 = self.t_bi.lookup_probs_and_mkn_fert(w1, vy_f, all_true)
            c_tr_hit, c_tr, ft1, ft2, ft3 = self.t_tri.lookup_probs_and_mkn_fert((w0 << 16) | w1, vy_f, has1)
            c_qd_hit, c_qd, fq1, fq2, fq3 = self.t_quad.lookup_probs_and_mkn_fert(self._hash4(w_2, w0, w1), vy_f, has2)
            c_5_hit, c_5, f51, f52, f53 = self.t_five.lookup_probs_and_mkn_fert(self._hash5(w_3, w_2, w0, w1), vy_f, has3)
            p_bi = torch.where(c_bi > 0.0, c_bi_hit / c_bi.clamp(min=1.0), 0.0)
            p_tr = torch.where(c_tr > 0.0, c_tr_hit / c_tr.clamp(min=1.0), 0.0)
            p_qd = torch.where(c_qd > 0.0, c_qd_hit / c_qd.clamp(min=1.0), 0.0)
            p_uni = uni_p[vy_f]

            c_ct_hit, c_ct, f_ct = self.t_cls_tri.lookup_probs_and_fert((c0_256 << 16) | w1, vy_f, has1)
            p_ct = torch.where(c_ct > 0.0, c_ct_hit / c_ct.clamp(min=1.0), 0.0)
            p_cts, _ = self.t_cls_tri_sym.lookup_probs((w0 << 16) | c1_256, vy_f, has1)
            p_c64t, _ = self.t_cls64_tri.lookup_probs((self.word_cls64[w0] << 16) | w1, vy_f, has1)
            c_cq_hit, c_cq, f_cq = self.t_cls_quad.lookup_probs_and_fert((c_2_256 << 32) | (w0 << 16) | w1, vy_f, has2)
            p_cq = torch.where(c_cq > 0.0, c_cq_hit / c_cq.clamp(min=1.0), 0.0)
            p_c64q, _ = self.t_cls64_quad.lookup_probs((self.word_cls64[w_2] << 32) | (w0 << 16) | w1, vy_f, has2)
            p_cb2, _ = self.t_cls_bi2.lookup_probs((c0_256 << 16) | c1_256, vy_f, has1)
            c_skt_hit, c_skt, f_skt = self.t_skip_tr.lookup_probs_and_fert((w_2 << 16) | w1, vy_f, has2)
            p_skt = torch.where(c_skt > 0.0, c_skt_hit / c_skt.clamp(min=1.0), 0.0)
            c_cqm_hit, c_cqm, f_cqm = self.t_cls_quad_mid.lookup_probs_and_fert((w_2 << 24) | (c0_256 << 16) | w1, vy_f, has2)
            c_ske_hit, c_ske, f_ske = self.t_skip_tr_end.lookup_probs_and_fert((w_2 << 16) | w0, vy_f, has2)

            p_bi_sm = (p_bi * c_bi + p_uni) / (c_bi + 1.0)
            p_tr_sm = (p_tr * c_tr + p_uni) / (c_tr + 1.0)
            p_qd_sm = (p_qd * c_qd + p_uni) / (c_qd + 1.0)
            p_tr_hb = (p_tr * c_tr + p_bi_sm) / (c_tr + 1.0)
            p_qd_hb = (p_qd * c_qd + p_tr_hb) / (c_qd + 1.0)

            p_cont_y = p_cont_vec[vy_f]
            p_bi_kn, _ = _mkn_prob_scalar(c_bi_hit, c_bi, fb1, fb2, fb3, self.t_bi.mkn_D, p_cont_y)
            p_tr_kn, _ = _mkn_prob_scalar(c_tr_hit, c_tr, ft1, ft2, ft3, self.t_tri.mkn_D, p_bi_kn)
            p_qd_kn, _ = _mkn_prob_scalar(c_qd_hit, c_qd, fq1, fq2, fq3, self.t_quad.mkn_D, p_tr_kn)
            p_5_kn, _ = _mkn_prob_scalar(c_5_hit, c_5, f51, f52, f53, self.t_five.mkn_D, p_qd_kn)
            p_5_c2 = torch.where(c_5 >= 2.0, p_5_kn, p_qd_kn)

            p_ct_kn = _kn_prob_scalar(c_ct_hit, c_ct, f_ct, self.kn_D["cls_tri"], p_bi_kn)
            p_cq_kn = _kn_prob_scalar(c_cq_hit, c_cq, f_cq, self.kn_D["cls_quad"], p_ct_kn)
            p_cqm_kn = _kn_prob_scalar(c_cqm_hit, c_cqm, f_cqm, self.kn_D["cls_quad_mid"], p_bi_kn)
            p_skt_kn = _kn_prob_scalar(c_skt_hit, c_skt, f_skt, self.kn_D["skip_tr"], p_bi_kn)
            p_ske_kn = _kn_prob_scalar(c_ske_hit, c_ske, f_ske, self.kn_D["skip_tr_end"], p_bi_kn)

            eq0 = (vx.unsqueeze(2) == vx.unsqueeze(1)) & mask_lt.unsqueeze(0)
            eq1 = torch.zeros_like(eq0); eq1[:, 1:, 1:] = eq0[:, 1:, 1:] & eq0[:, :-1, :-1]
            eq2 = torch.zeros_like(eq0); eq2[:, 2:, 2:] = eq1[:, 2:, 2:] & eq0[:, :-2, :-2]
            idx_t = torch.arange(T, device=self.dev, dtype=torch.float32)
            rec = (torch.exp(-(idx_t.unsqueeze(1) - idx_t.unsqueeze(0)).clamp(min=0.0) / float(T)) * mask_lt.float()).unsqueeze(0)
            e0_r, e1_r, e2_r = eq0.float() * rec, eq1.float() * rec, eq2.float() * rec
            pb1 = ((e0_r * match).sum(dim=-1) + p_uni.view(B, T)) / (e0_r.sum(dim=-1) + 1.0)
            pb2 = ((e1_r * match).sum(dim=-1) + pb1) / (e1_r.sum(dim=-1) + 1.0)
            p_cwb = (((e2_r * match).sum(dim=-1) + pb2) / (e2_r.sum(dim=-1) + 1.0)).reshape(-1)

            expert_map = {
                "uni": p_uni, "macro": pm_y, "flow": pf_y, "micro": ps_y, "dist": p_dist_y,
                "wcls_bi": p_wb, "skip": p_sk, "bi": p_bi, "tri": p_tr, "quad": p_qd,
                "flow_soft_0.12": p_fl_soft, "flow_sharp_0.035": p_fl_sharp,
                "tok_flow_0.035": p_tf_base, "tok_rec": p_tok_rec,
                "dmh32": p_d1, "dmh64_bi": p_dbi,
                "cls_tri": p_ct, "cls_tri_sym": p_cts, "cls64_tri": p_c64t,
                "cls_quad": p_cq, "cls64_quad": p_c64q, "cls_bi2": p_cb2, "skip_tr": p_skt,
                "bi_sm": p_bi_sm, "tri_sm": p_tr_sm, "quad_sm": p_qd_sm,
                "flow_topic": p_fl_topic, "doc_uni": p_doc_uni, "tri_hb": p_tr_hb, "quad_hb": p_qd_hb,
                "p_cont": p_cont_y,
                "bi_kn": p_bi_kn, "tri_kn": p_tr_kn, "quad_kn": p_qd_kn,
                "cls_tri_kn": p_ct_kn, "cls_quad_kn": p_cq_kn, "cls_quad_mid_kn": p_cqm_kn,
                "skip_tr_kn": p_skt_kn, "skip_tr_end_kn": p_ske_kn,
                "tok_rec_soft": p_tok_rec_soft,
                "five_kn_c2": p_5_c2, "tok_ctx_wb_rec": p_cwb
            }
            meta_map = {
                "pos": pos_t.float(), "c_bi": c_bi, "c_tr": c_tr, "c_qd": c_qd,
                "agree_1_ctx": ag1_c, "agree_bi_ctx": agbi_c, "agree_1_base": ag1_b,
                "max_att_ctx": max_att_ctx, "dmh1_norm": d1_norm,
            }

            P_list.append(torch.stack([expert_map[k] for k in EXPERT_NAMES], dim=1))
            M_list.append(torch.stack([meta_map[k] for k in META_NAMES], dim=1))
        return torch.cat(P_list, dim=0), torch.cat(M_list, dim=0)
    @staticmethod
    def _scatter_mkn_chain(
        tbls: tuple[GPUSortedNGramTable, ...],
        lo_l: list[torch.Tensor], cnt_l: list[torch.Tensor],
        tots: torch.Tensor, f1_l: list[torch.Tensor], f2_l: list[torch.Tensor], f3_l: list[torch.Tensor],
        p_cont_b: torch.Tensor, ar_use: torch.Tensor,
    ):
        nc, V = p_cont_b.shape
        dev = p_cont_b.device
        p_cur = p_cont_b
        lams = []
        outs = []
        for idx_t in (0, 1, 2, 13):
            tbl = tbls[idx_t]
            D1, D2, D3 = tbl.mkn_D
            tot_k = tots[idx_t]
            lam = torch.where(tot_k > 0.0, (D1 * f1_l[idx_t] + D2 * f2_l[idx_t] + D3 * f3_l[idx_t]) / tot_k.clamp(min=1.0), 1.0).clamp(max=1.0)
            lams.append(lam)
            p_next = lam.unsqueeze(1) * p_cur
            cnt_c = cnt_l[idx_t]
            tot_n = int(cnt_c.sum().item())
            if tot_n > 0:
                lo_c = lo_l[idx_t]
                b_sub = torch.repeat_interleave(ar_use, cnt_c, output_size=tot_n)
                starts = torch.cumsum(cnt_c, dim=0) - cnt_c
                idx_in = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(starts - lo_c, cnt_c, output_size=tot_n)
                toks = tbl.full_k[idx_in] & 0xFFFF
                c_hits = tbl.full_c[idx_in]
                disc = torch.where(c_hits == 1.0, D1, torch.where(c_hits == 2.0, D2, D3))
                p_next.index_put_((b_sub, toks), (c_hits - disc).clamp(min=0.0) / tot_k[b_sub].clamp(min=1.0), accumulate=True)
            outs.append(p_next)
            p_cur = p_next
        p_5c2 = torch.where((tots[13] >= 2.0).unsqueeze(1), outs[3], outs[2])
        return p_5c2, outs[2], lams  # (p_5c2, p_quad_mkn, [lam_bi, lam_tri, lam_qd, lam_5])
    
    @torch.no_grad()
    def _eval_last_head_outputs(
        self, zm1, fl1, mi1, w_3, w_2, w0, w1, tok_0,
        fl_hist, rep_base_hist, rep_ctx_hist, tok_next_hist,
        e_curr, fl_curr, e_prev,
        p_d1, d1_norm, p_dbi, T_cur: int,
    ):
        fc = self._get_eval_cache()
        B = zm1.shape[0]
        V = fc.V
        T_fl = float(T_cur)
        d_fl = float(fl_curr.shape[-1])
        tau = self.tau_route
        tau_sharp, tau_soft, tau_topic, doc_decay = _eval_flow_params(fl_curr.shape[-1], self.cfg.k_hub, T_cur)
        uni_p, b_tok_bf, W_t_bf = fc.uni_p, fc.b_tok_bf, fc.W_t_bf

        rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
        alpha_floor = 0.5 + 0.5 / math.sqrt(d_fl)
        alpha = max(alpha_floor, 1.0 - rho)
        rep_base_curr = F.normalize(torch.cat([math.sqrt(alpha) * e_curr, math.sqrt(1.0 - alpha) * fl_curr], dim=-1), dim=-1)
        temp_b = 1.0 / math.sqrt(rep_base_curr.shape[-1])

        w_curr = math.sqrt(alpha / 2.0)
        w_prev = math.sqrt(alpha / 2.0)
        w_fl_ctx = math.sqrt(1.0 - alpha)
        rep_ctx_curr = F.normalize(torch.cat([w_curr * e_curr, w_prev * e_prev, w_fl_ctx * fl_curr], dim=-1), dim=-1)
        temp_c = 1.0 / math.sqrt(rep_ctx_curr.shape[-1])
        tau_rec_soft = math.sqrt(math.log(max(2, self.cfg.k_hub)) / float(rep_ctx_curr.shape[-1]))

        m_alibi = temp_c * math.sqrt(math.log(max(2.0, T_fl)))
        j_ramp = m_alibi * (torch.arange(T_cur - 1, device=self.dev, dtype=torch.float32) / max(1.0, float(T_cur - 1))).unsqueeze(0)

        P_all = torch.zeros((B, len(EXPERT_NAMES), V), device=self.dev, dtype=torch.float32)
        P_all[:, EXPERT_IDX["uni"], :] = uni_p.unsqueeze(0)

        vm, im = torch.topk(self._krein_score(zm1, self.C_macro), k=4, dim=-1)
        P_all[:, EXPERT_IDX["macro"], :] = (F.softmax(vm / tau, dim=-1).bfloat16().unsqueeze(-1) * self.macro_probs[im]).sum(dim=1).float()

        vf, if_, min_d2 = self._kvars_topk_with(self._kvars_cache, fl1, k_top=4)
        P_all[:, EXPERT_IDX["flow"], :] = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).float()

        vs, is_, _ = self._kvars_topk_with(self._micro_cache, mi1, k_top=4)
        P_all[:, EXPERT_IDX["micro"], :] = (F.softmax(vs, dim=-1).bfloat16().unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1).float()

        q_c = F.normalize(zm1, dim=-1).bfloat16()
        P_all[:, EXPERT_IDX["dist"], :] = F.softmax(self.dist_scale * (q_c @ W_t_bf) + b_tok_bf, dim=-1, dtype=torch.float32)
        P_all[:, EXPERT_IDX["wcls_bi"], :] = self.wcls_bi_probs[self.word_cls[w1]]

        meta_c = torch.zeros((B, len(META_NAMES)), device=self.dev, dtype=torch.float32)
        meta_c[:, META_IDX["pos"]] = float(T_cur - 1)

        h4 = self._hash4(w_2, w0, w1)
        h5 = self._hash5(w_3, w_2, w0, w1)
        c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]
        c0_64, c_2_64 = self.word_cls64[w0], self.word_cls64[w_2]

        keys_l = [
            w1, (w0 << 16) | w1, h4, w0,
            (c0_256 << 16) | w1, (w0 << 16) | c1_256, (c0_64 << 16) | w1,
            (c_2_256 << 32) | (w0 << 16) | w1, (c_2_64 << 32) | (w0 << 16) | w1,
            (c0_256 << 16) | c1_256, (w_2 << 16) | w1,
            (w_2 << 24) | (c0_256 << 16) | w1, (w_2 << 16) | w0,
            h5,
        ]
        dists, tots, ferts, f1, f2, f3 = lookup_dists_and_mkn_multi(fc.tbls, keys_l, V)
        for i in range(11):
            P_all[:, EXPERT_IDX[fc.tbl_names[i]], :] = dists[i]

        meta_c[:, META_IDX["c_bi"]] = tots[0]
        meta_c[:, META_IDX["c_tr"]] = tots[1]
        meta_c[:, META_IDX["c_qd"]] = tots[2]

        c_bi_v = tots[0:1].T
        c_tr_v = tots[1:2].T
        c_qd_v = tots[2:3].T

        P_all[:, EXPERT_IDX["bi_sm"], :] = (P_all[:, EXPERT_IDX["bi"], :] * c_bi_v + uni_p.unsqueeze(0)) / (c_bi_v + 1.0)
        P_all[:, EXPERT_IDX["tri_sm"], :] = (P_all[:, EXPERT_IDX["tri"], :] * c_tr_v + uni_p.unsqueeze(0)) / (c_tr_v + 1.0)
        P_all[:, EXPERT_IDX["quad_sm"], :] = (P_all[:, EXPERT_IDX["quad"], :] * c_qd_v + uni_p.unsqueeze(0)) / (c_qd_v + 1.0)
        P_all[:, EXPERT_IDX["tri_hb"], :] = (P_all[:, EXPERT_IDX["tri"], :] * c_tr_v + P_all[:, EXPERT_IDX["bi_sm"], :]) / (c_tr_v + 1.0)
        P_all[:, EXPERT_IDX["quad_hb"], :] = (P_all[:, EXPERT_IDX["quad"], :] * c_qd_v + P_all[:, EXPERT_IDX["tri_hb"], :]) / (c_qd_v + 1.0)

        p_cont_b = fc.p_cont.unsqueeze(0).expand(B, -1)
        p_bi_kn = _mkn_dist_vec(dists[0], tots[0], f1[0], f2[0], f3[0], self.t_bi.mkn_D, p_cont_b)
        p_tr_kn = _mkn_dist_vec(dists[1], tots[1], f1[1], f2[1], f3[1], self.t_tri.mkn_D, p_bi_kn)
        p_qd_kn = _mkn_dist_vec(dists[2], tots[2], f1[2], f2[2], f3[2], self.t_quad.mkn_D, p_tr_kn)
        p_5_kn = _mkn_dist_vec(dists[13], tots[13], f1[13], f2[13], f3[13], self.t_five.mkn_D, p_qd_kn)
        p_5_c2 = torch.where((tots[13] >= 2.0).unsqueeze(1), p_5_kn, p_qd_kn)

        p_ct_kn = _kn_dist_vec(dists[4], tots[4], ferts[4], self.kn_D["cls_tri"], p_bi_kn)
        p_cq_kn = _kn_dist_vec(dists[7], tots[7], ferts[7], self.kn_D["cls_quad"], p_ct_kn)
        p_cqm_kn = _kn_dist_vec(dists[11], tots[11], ferts[11], self.kn_D["cls_quad_mid"], p_bi_kn)
        p_skt_kn = _kn_dist_vec(dists[10], tots[10], ferts[10], self.kn_D["skip_tr"], p_bi_kn)
        p_ske_kn = _kn_dist_vec(dists[12], tots[12], ferts[12], self.kn_D["skip_tr_end"], p_bi_kn)

        P_all[:, EXPERT_IDX["p_cont"], :] = p_cont_b
        P_all[:, EXPERT_IDX["bi_kn"], :] = p_bi_kn
        P_all[:, EXPERT_IDX["tri_kn"], :] = p_tr_kn
        P_all[:, EXPERT_IDX["quad_kn"], :] = p_qd_kn
        P_all[:, EXPERT_IDX["five_kn_c2"], :] = p_5_c2
        P_all[:, EXPERT_IDX["cls_tri_kn"], :] = p_ct_kn
        P_all[:, EXPERT_IDX["cls_quad_kn"], :] = p_cq_kn
        P_all[:, EXPERT_IDX["cls_quad_mid_kn"], :] = p_cqm_kn
        P_all[:, EXPERT_IDX["skip_tr_kn"], :] = p_skt_kn
        P_all[:, EXPERT_IDX["skip_tr_end_kn"], :] = p_ske_kn

        split = (fl_curr.shape[-1] * 3) // 4
        sim_fl = torch.bmm(fl_curr.unsqueeze(1)[:, :, :split], fl_hist[:, :, :split].transpose(1, 2)).squeeze(1) - 0.5 * F.relu(
            -torch.bmm(fl_curr.unsqueeze(1)[:, :, split:], fl_hist[:, :, split:].transpose(1, 2)).squeeze(1)
        )
        P_all[:, EXPERT_IDX["flow_soft_0.12"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_soft, dim=-1))
        P_all[:, EXPERT_IDX["flow_sharp_0.035"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_sharp, dim=-1))
        P_all[:, EXPERT_IDX["flow_topic"], :].scatter_add_(1, tok_next_hist, F.softmax(sim_fl / tau_topic, dim=-1))

        d_doc = torch.arange(T_cur - 1, 0, -1, device=self.dev, dtype=torch.float32)
        w_doc = (doc_decay ** d_doc)
        w_doc = (w_doc / w_doc.sum().clamp(min=1e-6)).unsqueeze(0).expand(B, -1)
        P_all[:, EXPERT_IDX["doc_uni"], :].scatter_add_(1, tok_next_hist, w_doc)

        hist_in = torch.cat([tok_0.expand(B, -1), tok_next_hist[:, :-1]], dim=1)
        eq0 = hist_in == w1.unsqueeze(1)
        eq1 = torch.zeros_like(eq0)
        eq1[:, 1:] = eq0[:, 1:] & (hist_in[:, :-1] == w0.unsqueeze(1))
        eq2 = torch.zeros_like(eq0)
        eq2[:, 2:] = eq1[:, 2:] & (hist_in[:, :-2] == w_2.unsqueeze(1))
        rec_cwb = torch.exp(-d_doc / T_fl).unsqueeze(0)
        e0_r, e1_r, e2_r = eq0.float() * rec_cwb, eq1.float() * rec_cwb, eq2.float() * rec_cwb
        cwb_buf = torch.zeros((B, V), device=self.dev, dtype=torch.float32)
        cwb_buf.scatter_add_(1, tok_next_hist, e0_r)
        pb1 = (cwb_buf + uni_p.unsqueeze(0)) / (e0_r.sum(dim=-1, keepdim=True) + 1.0)
        cwb_buf.zero_()
        cwb_buf.scatter_add_(1, tok_next_hist, e1_r)
        pb2 = (cwb_buf + pb1) / (e1_r.sum(dim=-1, keepdim=True) + 1.0)
        cwb_buf.zero_()
        cwb_buf.scatter_add_(1, tok_next_hist, e2_r)
        P_all[:, EXPERT_IDX["tok_ctx_wb_rec"], :] = (cwb_buf + pb2) / (e2_r.sum(dim=-1, keepdim=True) + 1.0)

        sim_b = torch.bmm(rep_base_curr.unsqueeze(1), rep_base_hist.transpose(1, 2)).squeeze(1)
        A_base = F.softmax(sim_b / temp_b, dim=-1)
        P_all[:, EXPERT_IDX["tok_flow_0.035"], :].scatter_add_(1, tok_next_hist, A_base)

        sim_c = torch.bmm(rep_ctx_curr.unsqueeze(1), rep_ctx_hist.transpose(1, 2)).squeeze(1) + j_ramp
        A_ctx = F.softmax(sim_c / temp_c, dim=-1)
        A_ctx_soft = F.softmax(sim_c / tau_rec_soft, dim=-1)
        P_all[:, EXPERT_IDX["tok_rec"], :].scatter_add_(1, tok_next_hist, A_ctx)
        P_all[:, EXPERT_IDX["tok_rec_soft"], :].scatter_add_(1, tok_next_hist, A_ctx_soft)
        meta_c[:, META_IDX["max_att_ctx"]] = A_ctx.max(dim=-1).values

        P_all[:, EXPERT_IDX["dmh32"], :] = p_d1
        P_all[:, EXPERT_IDX["dmh64_bi"], :] = p_dbi
        p_d1_hist = p_d1.gather(1, tok_next_hist)
        meta_c[:, META_IDX["agree_1_ctx"]] = (A_ctx * p_d1_hist).sum(dim=-1)
        meta_c[:, META_IDX["agree_bi_ctx"]] = (A_ctx * p_dbi.gather(1, tok_next_hist)).sum(dim=-1)
        meta_c[:, META_IDX["agree_1_base"]] = (A_base * p_d1_hist).sum(dim=-1)
        meta_c[:, META_IDX["dmh1_norm"]] = d1_norm
        return P_all, meta_c, min_d2

    @torch.no_grad()
    def full_dist_at_last(self, vx: torch.Tensor, return_zood: bool = False):
        fc = self._get_eval_cache()
        B, T = vx.shape
        assert T >= 4, "Need at least 4 context tokens"

        zm, fl, mi, e_seq = self.encode_coupled_flows(vx)
        _, p_d1, d1_norm, _, _, _ = self._fast_dmh_scan_last(fc, vx, bigram=False)
        _, p_dbi, _, _, _, _ = self._fast_dmh_scan_last(fc, vx, bigram=True)

        e_prev_seq = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        T_fl = float(T)
        d_fl = float(fl.shape[-1])
        rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
        alpha_floor = 0.5 + 0.5 / math.sqrt(d_fl)
        alpha = max(alpha_floor, 1.0 - rho)
        rep_base = F.normalize(torch.cat([math.sqrt(alpha) * e_seq, math.sqrt(1.0 - alpha) * fl], dim=-1), dim=-1)

        w_curr = math.sqrt(alpha / 2.0)
        w_prev = math.sqrt(alpha / 2.0)
        w_fl_ctx = math.sqrt(1.0 - alpha)
        rep_ctx = F.normalize(torch.cat([w_curr * e_seq, w_prev * e_prev_seq, w_fl_ctx * fl], dim=-1), dim=-1)

        P_all, meta_c, min_d2 = self._eval_last_head_outputs(
            zm[:, -1], fl[:, -1], mi[:, -1], vx[:, -4], vx[:, -3], vx[:, -2], vx[:, -1], vx[:, :1],
            fl[:, :-1], rep_base[:, :-1], rep_ctx[:, :-1], vx[:, 1:],
            e_seq[:, -1], fl[:, -1], e_seq[:, -2],
            p_d1, d1_norm, p_dbi, T,
        )
        if return_zood:
            return P_all, meta_c, min_d2
        return P_all, meta_c

    @torch.no_grad()
    def prefill_state(self, vx: torch.Tensor) -> DecodeState:
        fc = self._get_eval_cache()
        B, T = vx.shape
        assert T >= 4, "Need at least 4 context tokens"

        zm, fl, mi, e_seq, (s_last, zf_last, vf_last, hub_acc, e_last) = self.encode_coupled_flows(vx, return_state=True)
        S_1, p_d1, d1_norm, k1, h1, b1 = self._fast_dmh_scan_last(fc, vx, bigram=False)
        S_bi, p_dbi, _, kbi, hbi, bbi = self._fast_dmh_scan_last(fc, vx, bigram=True)

        e_prev_seq = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        T_fl = float(T)
        d_fl = float(fl.shape[-1])
        rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
        alpha_floor = 0.5 + 0.5 / math.sqrt(d_fl)
        alpha = max(alpha_floor, 1.0 - rho)
        rep_base = F.normalize(torch.cat([math.sqrt(alpha) * e_seq, math.sqrt(1.0 - alpha) * fl], dim=-1), dim=-1)

        w_curr = math.sqrt(alpha / 2.0)
        w_prev = math.sqrt(alpha / 2.0)
        w_fl_ctx = math.sqrt(1.0 - alpha)
        rep_ctx = F.normalize(torch.cat([w_curr * e_seq, w_prev * e_prev_seq, w_fl_ctx * fl], dim=-1), dim=-1)

        tok_0 = vx[:, :1].clone()
        P_all, meta_c, min_d2 = self._eval_last_head_outputs(
            zm[:, -1], fl[:, -1], mi[:, -1], vx[:, -4], vx[:, -3], vx[:, -2], vx[:, -1], tok_0,
            fl[:, :-1], rep_base[:, :-1], rep_ctx[:, :-1], vx[:, 1:],
            e_seq[:, -1], fl[:, -1], e_seq[:, -2],
            p_d1, d1_norm, p_dbi, T,
        )
        return DecodeState(
            t_cur=T,
            s_prev=s_last, zf_prev=zf_last, vf_prev=vf_last, hub_acc=hub_acc, e_last=e_last,
            w_3=vx[:, -4].clone(), w_2=vx[:, -3].clone(), w0=vx[:, -2].clone(), w1=vx[:, -1].clone(), tok_0=tok_0,
            fl_hist=fl[:, :-1].clone(), rep_base_hist=rep_base[:, :-1].clone(),
            rep_ctx_hist=rep_ctx[:, :-1].clone(), tok_next_hist=vx[:, 1:].clone(),
            fl_curr=fl[:, -1].clone(), rep_base_curr=rep_base[:, -1].clone(), rep_ctx_curr=rep_ctx[:, -1].clone(),
            S_1=S_1, k_last_1=k1, hid_last_1=h1, beta_last_1=b1,
            S_bi=S_bi, k_last_bi=kbi, hid_last_bi=hbi, beta_last_bi=bbi,
            P_all=P_all, meta_c=meta_c, min_d2=min_d2,
        )
    @torch.no_grad()
    def step_state(self, st: DecodeState, tok_new: torch.Tensor) -> DecodeState:
        fc = self._get_eval_cache()
        B = tok_new.shape[0]
        b_ar = torch.arange(B, device=self.dev)

        decay1 = (1.0 - 1.0 / float(st.t_cur)) if (self.cfg.dmh_decay is None) else self.cfg.dmh_decay
        decay_bi = (1.0 - 0.5 / float(st.t_cur)) if (self.cfg.dmh_bi_decay is None) else self.cfg.dmh_bi_decay

        V_next = fc.E_val_dmh[tok_new]
        S_1 = st.S_1.clone()
        S_h1 = S_1[b_ar, st.hid_last_1]
        pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
        S_1[b_ar, st.hid_last_1] = decay1 * S_h1 + st.beta_last_1.view(B, 1, 1) * torch.bmm(
            (V_next - pred1).unsqueeze(-1), st.k_last_1.unsqueeze(1)
        )
        S_bi = st.S_bi.clone()
        S_hbi = S_bi[b_ar, st.hid_last_bi]
        pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
        S_bi[b_ar, st.hid_last_bi] = decay_bi * S_hbi + st.beta_last_bi.view(B, 1, 1) * torch.bmm(
            (V_next - pred_bi).unsqueeze(-1), st.k_last_bi.unsqueeze(1)
        )

        e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new = self._step_flow(
            fc, st.s_prev, st.zf_prev, st.vf_prev, st.hub_acc, st.e_last, tok_new
        )

        fl_hist = torch.cat([st.fl_hist, st.fl_curr.unsqueeze(1)], dim=1)
        rep_base_hist = torch.cat([st.rep_base_hist, st.rep_base_curr.unsqueeze(1)], dim=1)
        rep_ctx_hist = torch.cat([st.rep_ctx_hist, st.rep_ctx_curr.unsqueeze(1)], dim=1)
        tok_next_hist = torch.cat([st.tok_next_hist, tok_new.unsqueeze(1)], dim=1)

        b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)

        H1 = self.cfg.dmh_heads
        k_new_1 = self.E_rand[tok_new]
        h_new_1 = ((tok_new * 2654435761) >> 16) & (H1 - 1)
        rt1 = torch.bmm(S_1[b_ar, h_new_1], k_new_1.unsqueeze(-1)).squeeze(-1)
        p_d1 = F.softmax(self.dmh_scale * (rt1.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)

        Hbi = self.cfg.dmh_bi_heads
        k_new_bi = F.normalize(self.E_rand[tok_new] * self.E_rand_prev[st.w1], dim=-1)
        h_new_bi = (((tok_new * 2654435761) ^ (st.w1 * 2246822519)) >> 16) & (Hbi - 1)
        rtbi = torch.bmm(S_bi[b_ar, h_new_bi], k_new_bi.unsqueeze(-1)).squeeze(-1)
        p_dbi = F.softmax(self.dmh_scale * (rtbi.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)

        t_new = st.t_cur + 1
        w_3_new, w_2_new, w0_new, w1_new = st.w_2, st.w0, st.w1, tok_new
        P_all, meta_c, min_d2 = self._eval_last_head_outputs(
            zm_new, fl_new, mi_new, w_3_new, w_2_new, w0_new, w1_new, st.tok_0,
            fl_hist, rep_base_hist, rep_ctx_hist, tok_next_hist,
            e_new, fl_new, st.e_last,
            p_d1, rt1.norm(dim=-1), p_dbi, t_new,
        )

        T_fl = float(t_new)
        d_fl = float(fl_new.shape[-1])
        rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
        alpha_floor = 0.5 + 0.5 / math.sqrt(d_fl)
        alpha = max(alpha_floor, 1.0 - rho)
        rep_base_curr = F.normalize(torch.cat([math.sqrt(alpha) * e_new, math.sqrt(1.0 - alpha) * fl_new], dim=-1), dim=-1)

        w_curr = math.sqrt(alpha / 2.0)
        w_prev = math.sqrt(alpha / 2.0)
        w_fl_ctx = math.sqrt(1.0 - alpha)
        rep_ctx_curr = F.normalize(torch.cat([w_curr * e_new, w_prev * st.e_last, w_fl_ctx * fl_new], dim=-1), dim=-1)

        return DecodeState(
            t_cur=t_new,
            s_prev=s_new, zf_prev=zf_new, vf_prev=vf_new, hub_acc=hub_acc_new, e_last=e_new,
            w_3=w_3_new, w_2=w_2_new, w0=w0_new, w1=w1_new, tok_0=st.tok_0,
            fl_hist=fl_hist, rep_base_hist=rep_base_hist, rep_ctx_hist=rep_ctx_hist, tok_next_hist=tok_next_hist,
            fl_curr=fl_new, rep_base_curr=rep_base_curr, rep_ctx_curr=rep_ctx_curr,
            S_1=S_1, k_last_1=k_new_1, hid_last_1=h_new_1, beta_last_1=b_new,
            S_bi=S_bi, k_last_bi=k_new_bi, hid_last_bi=h_new_bi, beta_last_bi=b_new,
            P_all=P_all, meta_c=meta_c, min_d2=min_d2,
        )
    def _step_flow(self, fc: FastEvalCache, s_prev, zf_prev, vf_prev, hub_acc, e_last, tok_new: torch.Tensor):
        B = tok_new.shape[0]
        dr = fc.dr
        d_fast = fc.d_fast
        e_new = self.E_base[tok_new]
        u_in, v_in = e_new[:, 0::2], e_new[:, 1::2]
        u_p, v_p = s_prev[:, 0::2], s_prev[:, 1::2]
        uc = u_in + fc.spiral_a * u_p - fc.spiral_b * v_p
        vc = v_in + fc.spiral_b * u_p + fc.spiral_a * v_p
        s_new = torch.stack([uc, vc], dim=-1).reshape(B, dr)

        delta = 1.0 / float(dr)
        w_bind_fast = 2.0 / math.sqrt(float(d_fast))
        w_bind_macro = 2.0 / math.sqrt(float(dr))
        t_norm = 1.0 + 0.5 + (1.0 / 6.0)
        w_z, w_v, w_a = 1.0 / t_norm, 0.5 / t_norm, (1.0 / 6.0) / t_norm

        pair_bind = smooth_softsign(e_new * e_last, delta=delta)
        zf_new = F.normalize(s_new[:, :d_fast] + w_bind_fast * pair_bind[:, :d_fast], dim=-1)
        vf_new = zf_new - zf_prev
        af_new = vf_new - vf_prev
        tau_flow = F.normalize(torch.cat([w_z * zf_new, w_v * vf_new, w_a * af_new], dim=-1), dim=-1)
        zm_new = F.normalize(s_new + w_bind_macro * pair_bind, dim=-1)
        mi_new = zf_new

        K_hub = self.C_portal.shape[0]
        d_fl = tau_flow.shape[-1]
        tau_portal, hub_decay, hub_couple = _portal_params(K_hub, d_fl)
        hub_dec = hub_decay * hub_acc
        w_hub = F.softmax(self._krein_score(tau_flow, self.C_portal) / tau_portal, dim=-1)
        fl_new = F.normalize(tau_flow + hub_couple * (w_hub.unsqueeze(-1) * hub_dec).sum(dim=1), dim=-1)
        hub_acc_new = hub_dec + w_hub.unsqueeze(-1) * tau_flow.unsqueeze(1)
        return e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new

    # ------------------------------------------------------------------
    # Streaming Fisher-Newton MPoE & Lossless Fast Decode Path
    # ------------------------------------------------------------------
    
    @staticmethod
    def _read_overlay_head(S_base, mod_h, mod_S, hid, b_ar):
        S_h = S_base[0, hid]
        if mod_h is None:
            return S_h
        match = mod_h == hid.unsqueeze(1)
        has = match.any(dim=1)
        slot = match.float().argmax(dim=1)
        return torch.where(has.view(-1, 1, 1), mod_S[b_ar, slot], S_h)

    @staticmethod
    def _write_overlay_head(mod_h, mod_S, step_idx, hid, S_new, b_ar):
        match = mod_h == hid.unsqueeze(1)
        has = match.any(dim=1)
        slot = match.float().argmax(dim=1)
        if has.any():
            mod_h[b_ar[has], slot[has]] = -1
        mod_h[:, step_idx] = hid
        mod_S[:, step_idx] = S_new
    @torch.no_grad()
    def stream_em_and_poe_chunks(
        self, batches, fit_res: dict, eps_fls: float = 0.5, eps_trs: float = 0.0, chunk: int = 256
    ):
        """Yields (L_5 [5, nc, V], yy_c [nc], reg_id [nc], pos_c [nc]) with exact p_em (no NIAH overlay)."""
        fc = self._get_eval_cache()
        tau = self.tau_route
        V = fc.V
        uni_p, p_cont_vec, b_tok_bf, W_t_bf, E_val_t_bf = fc.uni_p, fc.p_cont, fc.b_tok_bf, fc.W_t_bf, fc.E_val_t_bf

        agree_cols = fit_res.get("agree_meta_cols") or DEFAULT_AGREE_COLS
        has_agree = len(agree_cols) > 0
        reg_fn = fit_res["regimes_fn"]
        q_cut = float(fit_res.get("q_cut", getattr(reg_fn, "q_cut", 1.0)))
        t_cut = float(fit_res.get("t_cut", getattr(reg_fn, "t_cut", 1.0)))
        b_cut = float(getattr(reg_fn, "b_cut", 1.0))
        ag_med_hi = float(getattr(reg_fn, "ag_med_hi", 0.75) or 0.75)

        order = FastFitTable.REGIME_ORDER_AG if has_agree else FastFitTable.REGIME_ORDER_BASE
        W_tab = torch.zeros((len(order), len(EXPERT_NAMES)), device=self.dev, dtype=torch.float32)
        cols_t = torch.tensor(fit_res["cols"], device=self.dev, dtype=torch.long)
        for r_i, rnm in enumerate(order):
            W_tab[r_i, cols_t] = fit_res["w"][rnm].to(self.dev)

        tbls = fc.tbls
        D_ct, D_cq, D_skt = self.kn_D["cls_tri"], self.kn_D["cls_quad"], self.kn_D["skip_tr"]
        D_cqm, D_ske = self.kn_D["cls_quad_mid"], self.kn_D["skip_tr_end"]
        D_list = [0.0, 0.0, 0.0, 0.0, D_ct, 0.0, 0.0, D_cq, 0.0, 0.0, D_skt, D_cqm, D_ske, 0.0]
        mkn_slots = {0: 0, 1: 1, 2: 2, 13: 3}

        I_uni = EXPERT_IDX["uni"]
        I_pcont = EXPERT_IDX["p_cont"]
        I_macro = EXPERT_IDX["macro"]
        I_flow = EXPERT_IDX["flow"]
        I_micro = EXPERT_IDX["micro"]
        I_dist = EXPERT_IDX["dist"]
        I_wcls = EXPERT_IDX["wcls_bi"]
        I_d32 = EXPERT_IDX["dmh32"]
        I_d64 = EXPERT_IDX["dmh64_bi"]
        I_fls = EXPERT_IDX["flow_soft_0.12"]
        I_flsh = EXPERT_IDX["flow_sharp_0.035"]
        I_flt = EXPERT_IDX["flow_topic"]
        I_doc = EXPERT_IDX["doc_uni"]
        I_tfb = EXPERT_IDX["tok_flow_0.035"]
        I_tr = EXPERT_IDX["tok_rec"]
        I_trs = EXPERT_IDX["tok_rec_soft"]
        I_cwb = EXPERT_IDX["tok_ctx_wb_rec"]

        ar_c = torch.arange(chunk, device=self.dev)
        ag_cols_local = [c - 4 for c in agree_cols]

        for vx, vy in batches:
            B, T = vx.shape
            zm, fl, mi, e_seq = self.encode_coupled_flows(vx)
            tau_sharp, tau_soft, tau_topic, doc_decay = _eval_flow_params(fl.shape[-1], self.cfg.k_hub, T)
            A_base, A_ctx, A_ctx_soft, mask_lt = self._tok_attention_mats(e_seq, fl)
            next_tok = torch.cat([vx[:, 1:], vx[:, :1]], dim=1)

            eq0 = (vx.unsqueeze(2) == vx.unsqueeze(1)) & mask_lt.unsqueeze(0)
            eq1 = torch.zeros_like(eq0); eq1[:, 1:, 1:] = eq0[:, 1:, 1:] & eq0[:, :-1, :-1]
            eq2 = torch.zeros_like(eq0); eq2[:, 2:, 2:] = eq1[:, 2:, 2:] & eq0[:, :-2, :-2]
            idx_t = torch.arange(T, device=self.dev, dtype=torch.float32)
            rec_cwb = (torch.exp(-(idx_t.unsqueeze(1) - idx_t.unsqueeze(0)).clamp(min=0.0) / float(T)) * mask_lt.float()).unsqueeze(0)
            e0_r, e1_r, e2_r = eq0.float() * rec_cwb, eq1.float() * rec_cwb, eq2.float() * rec_cwb

            sim_fl = self._krein_pair_batch(fl).masked_fill(~mask_lt.unsqueeze(0), -1e4)
            A_soft = F.softmax(sim_fl / tau_soft, dim=-1); A_soft[:, 0, :] = 0.0
            A_sharp = F.softmax(sim_fl / tau_sharp, dim=-1); A_sharp[:, 0, :] = 0.0
            A_topic = F.softmax(sim_fl / tau_topic, dim=-1); A_topic[:, 0, :] = 0.0
            W_doc = _get_causal_exp_mat(max(T, 512), doc_decay, strict=True, device=self.dev)[:T, :T]
            W_doc = W_doc / W_doc.sum(dim=-1).clamp(min=1e-6).unsqueeze(1)
            W_doc[0] = 0.0

            ret1 = self._dmh_scan_ret(vx, uni_p, bigram=False).reshape(-1, self.cfg.d_rand)
            retbi = self._dmh_scan_ret(vx, uni_p, bigram=True).reshape(-1, self.cfg.d_rand)

            zm_f, fl_f, mi_f, vy_f = zm.reshape(-1, zm.shape[-1]), fl.reshape(-1, fl.shape[-1]), mi.reshape(-1, mi.shape[-1]), vy.reshape(-1)
            N = vy_f.numel()

            pos_t = torch.arange(T, device=self.dev).unsqueeze(0).expand(B, T).reshape(-1)
            has1, has2, has3 = pos_t >= 1, pos_t >= 2, pos_t >= 3
            w1 = vx.reshape(-1)
            w0 = torch.cat([vx[:, :1], vx[:, :-1]], dim=1).reshape(-1)
            w_2 = torch.cat([vx[:, :min(2, T)], vx[:, :max(0, T - 2)]], dim=1).reshape(-1)
            w_3 = torch.cat([vx[:, :min(3, T)], vx[:, :max(0, T - 3)]], dim=1).reshape(-1)
            all_true = torch.ones_like(has1)

            c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]
            c0_64, c_2_64 = self.word_cls64[w0], self.word_cls64[w_2]
            keys_all = [
                w1, (w0 << 16) | w1, self._hash4(w_2, w0, w1), w0,
                (c0_256 << 16) | w1, (w0 << 16) | c1_256, (c0_64 << 16) | w1,
                (c_2_256 << 32) | (w0 << 16) | w1, (c_2_64 << 32) | (w0 << 16) | w1,
                (c0_256 << 16) | c1_256, (w_2 << 16) | w1,
                (w_2 << 24) | (c0_256 << 16) | w1, (w_2 << 16) | w0,
                self._hash5(w_3, w_2, w0, w1),
            ]
            masks_all = [
                all_true, has1, has2, has1,
                has1, has1, has1,
                has2, has2,
                has1, has2,
                has2, has2,
                has3,
            ]

            tots = torch.zeros((len(tbls), N), device=self.dev, dtype=torch.float32)
            ferts = torch.zeros((len(tbls), N), device=self.dev, dtype=torch.float32)
            f1_mkn = torch.zeros((4, N), device=self.dev, dtype=torch.float32)
            f2_mkn = torch.zeros((4, N), device=self.dev, dtype=torch.float32)
            f3_mkn = torch.zeros((4, N), device=self.dev, dtype=torch.float32)
            lo_l, cnt_l = [], []
            for ti, (tbl, ctx_k, m_k) in enumerate(zip(tbls, keys_all, masks_all)):
                ctx_k = ctx_k.contiguous()
                if tbl.ctx_k.numel() == 0:
                    z_n = torch.zeros((N,), device=self.dev, dtype=torch.int64)
                    lo_l.append(z_n); cnt_l.append(z_n)
                    continue
                pos_c = torch.searchsorted(tbl.ctx_k, ctx_k).clamp(max=tbl.ctx_k.numel() - 1)
                hit_c = m_k & (tbl.ctx_k[pos_c] == ctx_k)
                tots[ti] = torch.where(hit_c, tbl.ctx_tot[pos_c], 0.0)
                lh = torch.searchsorted(tbl.full_k, torch.cat([ctx_k << 16, (ctx_k + 1) << 16]).contiguous())
                lo_t, hi_t = lh[:N], lh[N:]
                cnt_t = torch.where(hit_c, (hi_t - lo_t).clamp(min=0), 0)
                ferts[ti] = cnt_t.float()
                if ti in mkn_slots and tbl.ps1 is not None:
                    ms = mkn_slots[ti]
                    f1_mkn[ms] = torch.where(hit_c, (tbl.ps1[hi_t] - tbl.ps1[lo_t]).float(), 0.0)
                    f2_mkn[ms] = torch.where(hit_c, (tbl.ps2[hi_t] - tbl.ps2[lo_t]).float(), 0.0)
                    f3_mkn[ms] = torch.where(hit_c, (tbl.ps3[hi_t] - tbl.ps3[lo_t]).float(), 0.0)
                lo_l.append(lo_t); cnt_l.append(cnt_t)

            c_bi_all, c_tr_all, c_qd_all = tots[0], tots[1], tots[2]

            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                nc = e - s
                ar_use = ar_c[:nc]
                idx_pos = torch.arange(s, e, device=self.dev)
                b_ix, t_ix = idx_pos // T, idx_pos % T
                nxt_c = next_tok[b_ix]

                p_d1 = F.softmax(self.dmh_scale * (ret1[s:e].bfloat16() @ E_val_t_bf) + self.dmh_prior_lam * b_tok_bf, dim=-1, dtype=torch.float32)
                p_dbi = F.softmax(self.dmh_scale * (retbi[s:e].bfloat16() @ E_val_t_bf) + self.dmh_prior_lam * b_tok_bf, dim=-1, dtype=torch.float32)

                A_c_sub = A_ctx[b_ix, t_ix]
                A_b_sub = A_base[b_ix, t_ix]
                p_d1_nxt = p_d1.gather(1, nxt_c)
                ag1_c = (A_c_sub * p_d1_nxt).sum(dim=-1)
                agbi_c = (A_c_sub * p_dbi.gather(1, nxt_c)).sum(dim=-1)
                ag1_b = (A_b_sub * p_d1_nxt).sum(dim=-1)

                c_bi_s, c_tr_s, c_qd_s = c_bi_all[s:e], c_tr_all[s:e], c_qd_all[s:e]
                ag_sel = torch.stack([ag1_c, agbi_c, ag1_b], dim=1)
                ag = ag_sel[:, ag_cols_local].max(dim=1).values if has_agree else torch.zeros_like(c_bi_s)

                if not has_agree:
                    masks = torch.stack([
                        c_qd_s >= q_cut,
                        (c_qd_s > 0) & (c_qd_s < q_cut),
                        (c_qd_s == 0) & (c_tr_s >= t_cut),
                        (c_qd_s == 0) & (c_tr_s > 0) & (c_tr_s < t_cut),
                        (c_qd_s == 0) & (c_tr_s == 0) & (c_bi_s >= b_cut),
                        (c_qd_s == 0) & (c_tr_s == 0) & (c_bi_s < b_cut),
                    ], dim=1).float()
                else:
                    ag_hi = ag >= 0.50
                    ag_lo = ~ag_hi
                    masks = torch.stack([
                        ag_hi & (c_qd_s > 0),
                        ag_hi & (c_qd_s == 0) & (c_tr_s >= t_cut),
                        ag_hi & (c_qd_s == 0) & (c_tr_s < t_cut) & (ag >= ag_med_hi),
                        ag_hi & (c_qd_s == 0) & (c_tr_s < t_cut) & (ag < ag_med_hi),
                        ag_lo & (c_qd_s >= q_cut),
                        ag_lo & (c_qd_s > 0) & (c_qd_s < q_cut),
                        ag_lo & (c_qd_s == 0) & (c_tr_s >= t_cut),
                        ag_lo & (c_qd_s == 0) & (c_tr_s > 0) & (c_tr_s < t_cut),
                        ag_lo & (c_qd_s == 0) & (c_tr_s == 0) & (c_bi_s >= b_cut),
                        ag_lo & (c_qd_s == 0) & (c_tr_s == 0) & (c_bi_s < b_cut),
                    ], dim=1).float()

                reg_id = masks.argmax(dim=1)
                W = masks @ W_tab

                vf, if_, _ = self._kvars_topk_with(self._kvars_cache, fl_f[s:e], k_top=4)
                p_flow = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).float()
                vs, is_, _ = self._kvars_topk_with(self._micro_cache, mi_f[s:e], k_top=4)
                p_micro = (F.softmax(vs, dim=-1).bfloat16().unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1).float()
                vm, im = torch.topk(self._krein_score(zm_f[s:e], self.C_macro), k=4, dim=-1)
                p_macro = (F.softmax(vm / tau, dim=-1).bfloat16().unsqueeze(-1) * self.macro_probs[im]).sum(dim=1).float()

                q_c = F.normalize(zm_f[s:e], dim=-1).bfloat16()
                p_dist = F.softmax(self.dist_scale * (q_c @ W_t_bf) + b_tok_bf, dim=-1, dtype=torch.float32)
                p_wcls = self.wcls_bi_probs[self.word_cls[w1[s:e]]]

                e0_r_s, e1_r_s, e2_r_s = e0_r[b_ix, t_ix], e1_r[b_ix, t_ix], e2_r[b_ix, t_ix]
                cwb_buf = torch.zeros((nc, V), device=self.dev, dtype=torch.float32)
                cwb_buf.scatter_add_(1, nxt_c, e0_r_s)
                p_cwb = (cwb_buf + uni_p.unsqueeze(0)) / (e0_r_s.sum(dim=-1, keepdim=True) + 1.0)
                cwb_buf.zero_()
                cwb_buf.scatter_add_(1, nxt_c, e1_r_s)
                p_cwb = (cwb_buf + p_cwb) / (e1_r_s.sum(dim=-1, keepdim=True) + 1.0)
                cwb_buf.zero_()
                cwb_buf.scatter_add_(1, nxt_c, e2_r_s)
                p_cwb = (cwb_buf + p_cwb) / (e2_r_s.sum(dim=-1, keepdim=True) + 1.0)

                a_bi = c_bi_s / (c_bi_s + 1.0); om_bi = 1.0 - a_bi
                a_tr = c_tr_s / (c_tr_s + 1.0); om_tr = 1.0 - a_tr
                a_qd = c_qd_s / (c_qd_s + 1.0); om_qd = 1.0 - a_qd

                w_bi_sm = W[:, EXPERT_IDX["bi_sm"]]
                w_tr_sm = W[:, EXPERT_IDX["tri_sm"]]
                w_qd_sm = W[:, EXPERT_IDX["quad_sm"]]
                w_tr_hb = W[:, EXPERT_IDX["tri_hb"]]
                w_qd_hb = W[:, EXPERT_IDX["quad_hb"]]

                w_uni_eff = (
                    W[:, I_uni]
                    + om_bi * w_bi_sm + om_tr * w_tr_sm + om_qd * w_qd_sm
                    + om_tr * om_bi * w_tr_hb + om_qd * om_tr * om_bi * w_qd_hb
                )
                w_bi_mle = W[:, EXPERT_IDX["bi"]] + a_bi * (w_bi_sm + om_tr * w_tr_hb + om_qd * om_tr * w_qd_hb)
                w_tr_mle = W[:, EXPERT_IDX["tri"]] + a_tr * (w_tr_sm + w_tr_hb + om_qd * w_qd_hb)
                w_qd_mle = W[:, EXPERT_IDX["quad"]] + a_qd * (w_qd_sm + w_qd_hb)

                def _lam_kn(ti, D_k):
                    tot_k = tots[ti, s:e]
                    return torch.where(tot_k > 0.0, (D_k * ferts[ti, s:e]) / tot_k.clamp(min=1.0), 1.0).clamp(max=1.0)

                def _lam_mkn(ti, ms, tbl):
                    D1, D2, D3 = tbl.mkn_D
                    tot_k = tots[ti, s:e]
                    return torch.where(tot_k > 0.0, (D1 * f1_mkn[ms, s:e] + D2 * f2_mkn[ms, s:e] + D3 * f3_mkn[ms, s:e]) / tot_k.clamp(min=1.0), 1.0).clamp(max=1.0)

                lam_bi = _lam_mkn(0, 0, tbls[0])
                lam_tr = _lam_mkn(1, 1, tbls[1])
                lam_qd = _lam_mkn(2, 2, tbls[2])
                lam_5  = _lam_mkn(13, 3, tbls[13])
                lam_ct = _lam_kn(4, D_ct); lam_cq = _lam_kn(7, D_cq); lam_skt = _lam_kn(10, D_skt)
                lam_cqm = _lam_kn(11, D_cqm); lam_ske = _lam_kn(12, D_ske)

                t5_s = tots[13, s:e]
                w_5_kn = W[:, EXPERT_IDX["five_kn_c2"]] * (t5_s >= 2.0).float()
                w_qd_kn = W[:, EXPERT_IDX["quad_kn"]] + W[:, EXPERT_IDX["five_kn_c2"]] * torch.where(t5_s >= 2.0, lam_5, 1.0)
                w_tr_kn = W[:, EXPERT_IDX["tri_kn"]] + w_qd_kn * lam_qd
                w_cq_kn = W[:, EXPERT_IDX["cls_quad_kn"]]
                w_ct_kn = W[:, EXPERT_IDX["cls_tri_kn"]] + w_cq_kn * lam_cq
                w_cqm_kn = W[:, EXPERT_IDX["cls_quad_mid_kn"]]
                w_skt_kn = W[:, EXPERT_IDX["skip_tr_kn"]]
                w_ske_kn = W[:, EXPERT_IDX["skip_tr_end_kn"]]
                w_bi_kn = (
                    W[:, EXPERT_IDX["bi_kn"]]
                    + w_tr_kn * lam_tr + w_ct_kn * lam_ct
                    + w_cqm_kn * lam_cqm + w_skt_kn * lam_skt + w_ske_kn * lam_ske
                )
                w_pcont_eff = W[:, I_pcont] + w_bi_kn * lam_bi

                p_em = (
                    w_uni_eff.unsqueeze(1) * uni_p.unsqueeze(0)
                    + w_pcont_eff.unsqueeze(1) * p_cont_vec.unsqueeze(0)
                    + W[:, I_macro].unsqueeze(1) * p_macro
                    + W[:, I_flow].unsqueeze(1) * p_flow
                    + W[:, I_micro].unsqueeze(1) * p_micro
                    + W[:, I_dist].unsqueeze(1) * p_dist
                    + W[:, I_wcls].unsqueeze(1) * p_wcls
                    + W[:, I_d32].unsqueeze(1) * p_d1
                    + W[:, I_d64].unsqueeze(1) * p_dbi
                    + W[:, I_cwb].unsqueeze(1) * p_cwb
                )

                w_att_comb = (
                    W[:, I_fls].unsqueeze(1) * A_soft[b_ix, t_ix]
                    + W[:, I_flsh].unsqueeze(1) * A_sharp[b_ix, t_ix]
                    + W[:, I_flt].unsqueeze(1) * A_topic[b_ix, t_ix]
                    + W[:, I_doc].unsqueeze(1) * W_doc[t_ix]
                    + W[:, I_tfb].unsqueeze(1) * A_b_sub
                    + W[:, I_tr].unsqueeze(1) * A_c_sub
                    + W[:, I_trs].unsqueeze(1) * A_ctx_soft[b_ix, t_ix]
                )
                p_em.scatter_add_(1, nxt_c, w_att_comb)

                z_w = torch.zeros_like(w_bi_mle)
                w_mle_list = [
                    w_bi_mle, w_tr_mle, w_qd_mle, W[:, EXPERT_IDX["skip"]],
                    W[:, EXPERT_IDX["cls_tri"]], W[:, EXPERT_IDX["cls_tri_sym"]], W[:, EXPERT_IDX["cls64_tri"]],
                    W[:, EXPERT_IDX["cls_quad"]], W[:, EXPERT_IDX["cls64_quad"]], W[:, EXPERT_IDX["cls_bi2"]],
                    W[:, EXPERT_IDX["skip_tr"]], z_w, z_w, z_w,
                ]
                w_kn_list = [
                    w_bi_kn, w_tr_kn, w_qd_kn, z_w,
                    w_ct_kn, z_w, z_w,
                    w_cq_kn, z_w, z_w,
                    w_skt_kn, w_cqm_kn, w_ske_kn, w_5_kn,
                ]

                main_mkn = torch.zeros((4, nc, V), device=self.dev, dtype=torch.float32)
                for ti, tbl in enumerate(tbls):
                    cnt_c = cnt_l[ti][s:e]
                    tot_n = int(cnt_c.sum().item())
                    if tot_n == 0:
                        continue
                    lo_c = lo_l[ti][s:e]
                    b_sub = torch.repeat_interleave(ar_use, cnt_c, output_size=tot_n)
                    starts = torch.cumsum(cnt_c, dim=0) - cnt_c
                    idx_in_tbl = torch.arange(tot_n, device=self.dev, dtype=torch.int64) - torch.repeat_interleave(
                        starts - lo_c, cnt_c, output_size=tot_n
                    )
                    toks = tbl.full_k[idx_in_tbl] & 0xFFFF
                    c_hits = tbl.full_c[idx_in_tbl]
                    tot_sub = tots[ti, s:e][b_sub].clamp(min=1.0)
                    if ti in mkn_slots:
                        D1, D2, D3 = tbl.mkn_D
                        disc = torch.where(c_hits == 1.0, D1, torch.where(c_hits == 2.0, D2, D3))
                        kn_num = (c_hits - disc).clamp(min=0.0)
                        main_mkn[mkn_slots[ti]].index_put_((b_sub, toks), kn_num / tot_sub, accumulate=True)
                    else:
                        kn_num = (c_hits - D_list[ti]).clamp(min=0.0)
                    val = (w_mle_list[ti][b_sub] * c_hits + w_kn_list[ti][b_sub] * kn_num) / tot_sub
                    p_em.index_put_((b_sub, toks), val, accumulate=True)

                p_bi_kn_v = main_mkn[0] + lam_bi.unsqueeze(1) * p_cont_vec.unsqueeze(0)
                p_tr_kn_v = main_mkn[1] + lam_tr.unsqueeze(1) * p_bi_kn_v
                p_qd_kn_v = main_mkn[2] + lam_qd.unsqueeze(1) * p_tr_kn_v
                p_5_kn_v  = main_mkn[3] + lam_5.unsqueeze(1) * p_qd_kn_v
                p_5c2     = torch.where((t5_s >= 2.0).unsqueeze(1), p_5_kn_v, p_qd_kn_v)

                p_fls = torch.zeros((nc, V), device=self.dev, dtype=torch.float32)
                p_fls.scatter_add_(1, nxt_c, A_soft[b_ix, t_ix])
                p_fls_sm = (1.0 - eps_fls) * p_fls + eps_fls * uni_p.unsqueeze(0)

                L_5 = torch.stack([
                    torch.log(p_em.clamp(min=1e-9)),
                    torch.log(p_5c2.clamp(min=1e-9)),
                    torch.log(p_fls_sm.clamp(min=1e-9)),
                    torch.log(p_cwb.clamp(min=1e-9)),
                    torch.log(p_flow.clamp(min=1e-9)),
                ], dim=0)

                yield L_5, vy_f[s:e], reg_id, pos_t[s:e]

    @torch.no_grad()
    def _fast_eval_and_predict(
        self,
        fc: FastEvalCache,
        ff: FastFitTable,
        zm1, fl1, mi1, w_3, w_2, w0, w1,
        p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok0, p_tok_next,
        g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
        e_curr, fl_curr, e_prev,
        p_d1, d1_norm, p_dbi, T_cur: int,
    ):
        dev = self.dev
        B = zm1.shape[0]
        V = fc.V
        T_fl = float(T_cur)
        d_fl = float(fl_curr.shape[-1])
        tau = self.tau_route
        tau_sharp, tau_soft, tau_topic, doc_decay = _eval_flow_params(fl_curr.shape[-1], self.cfg.k_hub, T_cur)

        rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
        alpha_floor = 0.5 + 0.5 / math.sqrt(d_fl)
        alpha = max(alpha_floor, 1.0 - rho)
        rep_base_curr = F.normalize(torch.cat([math.sqrt(alpha) * e_curr, math.sqrt(1.0 - alpha) * fl_curr], dim=-1), dim=-1)
        temp_b = 1.0 / math.sqrt(rep_base_curr.shape[-1])

        w_curr = math.sqrt(alpha / 2.0)
        w_prev = math.sqrt(alpha / 2.0)
        w_fl_ctx = math.sqrt(1.0 - alpha)
        rep_ctx_curr = F.normalize(torch.cat([w_curr * e_curr, w_prev * e_prev, w_fl_ctx * fl_curr], dim=-1), dim=-1)
        temp_c = 1.0 / math.sqrt(rep_ctx_curr.shape[-1])
        tau_rec_soft = math.sqrt(math.log(max(2, self.cfg.k_hub)) / float(rep_ctx_curr.shape[-1]))

        m_alibi = temp_c * math.sqrt(math.log(max(2.0, T_fl)))
        j_ramp = m_alibi * (torch.arange(T_cur - 1, device=dev, dtype=torch.float32) / max(1.0, float(T_cur - 1))).unsqueeze(0)

        split = (fl_curr.shape[-1] * 3) // 4
        sim_fl_p = (fl_curr[:, :split] @ p_fl_T[:split, :]) - 0.5 * F.relu(-(fl_curr[:, split:] @ p_fl_T[split:, :]))
        sim_b_p = rep_base_curr @ p_rep_base_T
        sim_c_p = rep_ctx_curr @ p_rep_ctx_T

        if g_fl_hist.shape[1] > 0:
            sim_fl_g = torch.bmm(fl_curr.unsqueeze(1)[:, :, :split], g_fl_hist[:, :, :split].transpose(1, 2)).squeeze(1) - 0.5 * F.relu(
                -torch.bmm(fl_curr.unsqueeze(1)[:, :, split:], g_fl_hist[:, :, split:].transpose(1, 2)).squeeze(1)
            )
            sim_fl = torch.cat([sim_fl_p, sim_fl_g], dim=-1)
            sim_b = torch.cat([sim_b_p, torch.bmm(rep_base_curr.unsqueeze(1), g_rep_base_hist.transpose(1, 2)).squeeze(1)], dim=-1)
            sim_c = torch.cat([sim_c_p, torch.bmm(rep_ctx_curr.unsqueeze(1), g_rep_ctx_hist.transpose(1, 2)).squeeze(1)], dim=-1) + j_ramp
            tok_next_hist = torch.cat([p_tok_next.expand(B, -1), g_tok_next_hist], dim=1)
        else:
            sim_fl = sim_fl_p
            sim_b = sim_b_p
            sim_c = sim_c_p + j_ramp
            tok_next_hist = p_tok_next.expand(B, -1)

        A_soft = F.softmax(sim_fl / tau_soft, dim=-1)
        A_sharp = F.softmax(sim_fl / tau_sharp, dim=-1)
        A_topic = F.softmax(sim_fl / tau_topic, dim=-1)
        A_base = F.softmax(sim_b / temp_b, dim=-1)
        A_ctx = F.softmax(sim_c / temp_c, dim=-1)
        A_ctx_soft = F.softmax(sim_c / tau_rec_soft, dim=-1)

        d_doc = torch.arange(T_cur - 1, 0, -1, device=dev, dtype=torch.float32)
        w_doc = doc_decay ** d_doc
        w_doc = (w_doc / w_doc.sum().clamp(min=1e-6)).unsqueeze(0).expand(B, -1)

        hist_in = torch.cat([p_tok0.expand(B, -1), tok_next_hist[:, :-1]], dim=1)
        eq0 = hist_in == w1.unsqueeze(1)
        eq1 = torch.zeros_like(eq0)
        eq1[:, 1:] = eq0[:, 1:] & (hist_in[:, :-1] == w0.unsqueeze(1))
        eq2 = torch.zeros_like(eq0)
        eq2[:, 2:] = eq1[:, 2:] & (hist_in[:, :-2] == w_2.unsqueeze(1))
        rec_cwb = torch.exp(-d_doc / T_fl).unsqueeze(0)
        e0_r, e1_r, e2_r = eq0.float() * rec_cwb, eq1.float() * rec_cwb, eq2.float() * rec_cwb
        cwb_buf = torch.zeros((B, V), device=dev, dtype=torch.float32)
        cwb_buf.scatter_add_(1, tok_next_hist, e0_r)
        p_cwb = (cwb_buf + fc.uni_p.unsqueeze(0)) / (e0_r.sum(dim=-1, keepdim=True) + 1.0)
        cwb_buf.zero_()
        cwb_buf.scatter_add_(1, tok_next_hist, e1_r)
        p_cwb = (cwb_buf + p_cwb) / (e1_r.sum(dim=-1, keepdim=True) + 1.0)
        cwb_buf.zero_()
        cwb_buf.scatter_add_(1, tok_next_hist, e2_r)
        p_cwb = (cwb_buf + p_cwb) / (e2_r.sum(dim=-1, keepdim=True) + 1.0)

        p_d1_hist = p_d1.gather(1, tok_next_hist)
        ag1_ctx = (A_ctx * p_d1_hist).sum(dim=-1)
        agbi_ctx = (A_ctx * p_dbi.gather(1, tok_next_hist)).sum(dim=-1)
        ag1_base = (A_base * p_d1_hist).sum(dim=-1)

        h4 = self._hash4(w_2, w0, w1)
        h5 = self._hash5(w_3, w_2, w0, w1)
        c0_256, c1_256, c_2_256 = self.word_cls[w0], self.word_cls[w1], self.word_cls[w_2]
        c0_64, c_2_64 = self.word_cls64[w0], self.word_cls64[w_2]
        keys_l = [
            w1, (w0 << 16) | w1, h4, w0,
            (c0_256 << 16) | w1, (w0 << 16) | c1_256, (c0_64 << 16) | w1,
            (c_2_256 << 32) | (w0 << 16) | w1, (c_2_64 << 32) | (w0 << 16) | w1,
            (c0_256 << 16) | c1_256, (w_2 << 16) | w1,
            (w_2 << 24) | (c0_256 << 16) | w1, (w_2 << 16) | w0,
            h5,
        ]

        M_tbl = len(fc.tbls)
        tots = torch.zeros((M_tbl, B), device=dev, dtype=torch.float32)
        ferts = torch.zeros((M_tbl, B), device=dev, dtype=torch.float32)
        f1_mkn = torch.zeros((4, B), device=dev, dtype=torch.float32)
        f2_mkn = torch.zeros((4, B), device=dev, dtype=torch.float32)
        f3_mkn = torch.zeros((4, B), device=dev, dtype=torch.float32)
        mkn_slots = {0: 0, 1: 1, 2: 2, 13: 3}
        lo_l, cnt_l = [], []
        z_b = torch.zeros((B,), device=dev, dtype=torch.int64)
        for i, (tbl, ctx_keys) in enumerate(zip(fc.tbls, keys_l)):
            ctx_keys = ctx_keys.contiguous()
            if tbl.ctx_k.numel() == 0:
                lo_l.append(z_b); cnt_l.append(z_b)
                continue
            pos_c = torch.searchsorted(tbl.ctx_k, ctx_keys).clamp(max=tbl.ctx_k.numel() - 1)
            hit_c = tbl.ctx_k[pos_c] == ctx_keys
            tots[i] = torch.where(hit_c, tbl.ctx_tot[pos_c], 0.0)
            lh = torch.searchsorted(tbl.full_k, torch.cat([ctx_keys << 16, (ctx_keys + 1) << 16]).contiguous())
            lo, hi = lh[:B], lh[B:]
            cnt = torch.where(hit_c, (hi - lo).clamp(min=0), 0)
            ferts[i] = cnt.float()
            if i in mkn_slots and tbl.ps1 is not None:
                ms = mkn_slots[i]
                f1_mkn[ms] = torch.where(hit_c, (tbl.ps1[hi] - tbl.ps1[lo]).float(), 0.0)
                f2_mkn[ms] = torch.where(hit_c, (tbl.ps2[hi] - tbl.ps2[lo]).float(), 0.0)
                f3_mkn[ms] = torch.where(hit_c, (tbl.ps3[hi] - tbl.ps3[lo]).float(), 0.0)
            lo_l.append(lo); cnt_l.append(cnt)

        meta_c = torch.zeros((B, len(META_NAMES)), device=dev, dtype=torch.float32)
        meta_c[:, META_IDX["pos"]] = float(T_cur - 1)
        meta_c[:, META_IDX["c_bi"]] = tots[0]
        meta_c[:, META_IDX["c_tr"]] = tots[1]
        meta_c[:, META_IDX["c_qd"]] = tots[2]
        meta_c[:, META_IDX["agree_1_ctx"]] = ag1_ctx
        meta_c[:, META_IDX["agree_bi_ctx"]] = agbi_ctx
        meta_c[:, META_IDX["agree_1_base"]] = ag1_base
        meta_c[:, META_IDX["max_att_ctx"]] = A_ctx.max(dim=-1).values
        meta_c[:, META_IDX["dmh1_norm"]] = d1_norm

        W_all, ag, reg_id = ff.regime_weights_and_ids(meta_c)
        c_bi_v, c_tr_v, c_qd_v = tots[0], tots[1], tots[2]
        a_bi = c_bi_v / (c_bi_v + 1.0); om_bi = 1.0 - a_bi
        a_tr = c_tr_v / (c_tr_v + 1.0); om_tr = 1.0 - a_tr
        a_qd = c_qd_v / (c_qd_v + 1.0); om_qd = 1.0 - a_qd

        w_bi_sm = W_all[:, EXPERT_IDX["bi_sm"]]
        w_tr_sm = W_all[:, EXPERT_IDX["tri_sm"]]
        w_qd_sm = W_all[:, EXPERT_IDX["quad_sm"]]
        w_tr_hb = W_all[:, EXPERT_IDX["tri_hb"]]
        w_qd_hb = W_all[:, EXPERT_IDX["quad_hb"]]

        w_uni_eff = (
            W_all[:, EXPERT_IDX["uni"]]
            + om_bi * w_bi_sm + om_tr * w_tr_sm + om_qd * w_qd_sm
            + om_tr * om_bi * w_tr_hb + om_qd * om_tr * om_bi * w_qd_hb
        )
        w_bi_mle = W_all[:, EXPERT_IDX["bi"]] + a_bi * (w_bi_sm + om_tr * w_tr_hb + om_qd * om_tr * w_qd_hb)
        w_tr_mle = W_all[:, EXPERT_IDX["tri"]] + a_tr * (w_tr_sm + w_tr_hb + om_qd * w_qd_hb)
        w_qd_mle = W_all[:, EXPERT_IDX["quad"]] + a_qd * (w_qd_sm + w_qd_hb)

        D_ct, D_cq, D_skt = self.kn_D["cls_tri"], self.kn_D["cls_quad"], self.kn_D["skip_tr"]
        D_cqm, D_ske = self.kn_D["cls_quad_mid"], self.kn_D["skip_tr_end"]
        D_list = [0.0, 0.0, 0.0, 0.0, D_ct, 0.0, 0.0, D_cq, 0.0, 0.0, D_skt, D_cqm, D_ske, 0.0]

        def _lam_kn(ti, D_k):
            tot_k = tots[ti]
            return torch.where(tot_k > 0.0, (D_k * ferts[ti]) / tot_k.clamp(min=1.0), 1.0).clamp(max=1.0)

        def _lam_mkn(ti, ms, tbl):
            D1, D2, D3 = tbl.mkn_D
            tot_k = tots[ti]
            return torch.where(tot_k > 0.0, (D1 * f1_mkn[ms] + D2 * f2_mkn[ms] + D3 * f3_mkn[ms]) / tot_k.clamp(min=1.0), 1.0).clamp(max=1.0)

        lam_bi = _lam_mkn(0, 0, fc.tbls[0])
        lam_tr = _lam_mkn(1, 1, fc.tbls[1])
        lam_qd = _lam_mkn(2, 2, fc.tbls[2])
        lam_5  = _lam_mkn(13, 3, fc.tbls[13])
        lam_ct = _lam_kn(4, D_ct); lam_cq = _lam_kn(7, D_cq); lam_skt = _lam_kn(10, D_skt)
        lam_cqm = _lam_kn(11, D_cqm); lam_ske = _lam_kn(12, D_ske)

        t5_v = tots[13]
        w_5_kn = W_all[:, EXPERT_IDX["five_kn_c2"]] * (t5_v >= 2.0).float()
        w_qd_kn = W_all[:, EXPERT_IDX["quad_kn"]] + W_all[:, EXPERT_IDX["five_kn_c2"]] * torch.where(t5_v >= 2.0, lam_5, 1.0)
        w_tr_kn = W_all[:, EXPERT_IDX["tri_kn"]] + w_qd_kn * lam_qd
        w_cq_kn = W_all[:, EXPERT_IDX["cls_quad_kn"]]
        w_ct_kn = W_all[:, EXPERT_IDX["cls_tri_kn"]] + w_cq_kn * lam_cq
        w_cqm_kn = W_all[:, EXPERT_IDX["cls_quad_mid_kn"]]
        w_skt_kn = W_all[:, EXPERT_IDX["skip_tr_kn"]]
        w_ske_kn = W_all[:, EXPERT_IDX["skip_tr_end_kn"]]
        w_bi_kn = (
            W_all[:, EXPERT_IDX["bi_kn"]]
            + w_tr_kn * lam_tr + w_ct_kn * lam_ct
            + w_cqm_kn * lam_cqm + w_skt_kn * lam_skt + w_ske_kn * lam_ske
        )
        w_pcont_eff = W_all[:, EXPERT_IDX["p_cont"]] + w_bi_kn * lam_bi

        q_c = F.normalize(zm1, dim=-1).bfloat16()
        p_dist = F.softmax(self.dist_scale * (q_c @ fc.W_t_bf) + fc.b_tok_bf, dim=-1, dtype=torch.float32)

        vm, im = torch.topk(self._krein_score(zm1, self.C_macro), k=4, dim=-1)
        p_macro = (F.softmax(vm / tau, dim=-1).bfloat16().unsqueeze(-1) * self.macro_probs[im]).sum(dim=1).float()

        vf, if_, min_d2 = self._kvars_topk_with(self._kvars_cache, fl1, k_top=4)
        p_flow = (F.softmax(vf, dim=-1).bfloat16().unsqueeze(-1) * self.flow_probs[if_]).sum(dim=1).float()

        vs, is_, _ = self._kvars_topk_with(self._micro_cache, mi1, k_top=4)
        p_micro = (F.softmax(vs, dim=-1).bfloat16().unsqueeze(-1) * self.micro_probs[is_]).sum(dim=1).float()

        p_wcls = self.wcls_bi_probs[self.word_cls[w1]]

        p_mix = (
            w_uni_eff.unsqueeze(1) * fc.uni_p.unsqueeze(0)
            + w_pcont_eff.unsqueeze(1) * fc.p_cont.unsqueeze(0)
            + W_all[:, EXPERT_IDX["macro"]].unsqueeze(1) * p_macro
            + W_all[:, EXPERT_IDX["flow"]].unsqueeze(1) * p_flow
            + W_all[:, EXPERT_IDX["micro"]].unsqueeze(1) * p_micro
            + W_all[:, EXPERT_IDX["dist"]].unsqueeze(1) * p_dist
            + W_all[:, EXPERT_IDX["wcls_bi"]].unsqueeze(1) * p_wcls
            + W_all[:, EXPERT_IDX["dmh32"]].unsqueeze(1) * p_d1
            + W_all[:, EXPERT_IDX["dmh64_bi"]].unsqueeze(1) * p_dbi
            + W_all[:, EXPERT_IDX["tok_ctx_wb_rec"]].unsqueeze(1) * p_cwb
        )

        w_att_comb = (
            W_all[:, EXPERT_IDX["flow_soft_0.12"]].unsqueeze(1) * A_soft
            + W_all[:, EXPERT_IDX["flow_sharp_0.035"]].unsqueeze(1) * A_sharp
            + W_all[:, EXPERT_IDX["flow_topic"]].unsqueeze(1) * A_topic
            + W_all[:, EXPERT_IDX["doc_uni"]].unsqueeze(1) * w_doc
            + W_all[:, EXPERT_IDX["tok_flow_0.035"]].unsqueeze(1) * A_base
            + W_all[:, EXPERT_IDX["tok_rec"]].unsqueeze(1) * A_ctx
            + W_all[:, EXPERT_IDX["tok_rec_soft"]].unsqueeze(1) * A_ctx_soft
        )
        p_mix.scatter_add_(1, tok_next_hist, w_att_comb)

        z_w = torch.zeros_like(w_bi_mle)
        w_mle_list = [
            w_bi_mle, w_tr_mle, w_qd_mle, W_all[:, EXPERT_IDX["skip"]],
            W_all[:, EXPERT_IDX["cls_tri"]], W_all[:, EXPERT_IDX["cls_tri_sym"]], W_all[:, EXPERT_IDX["cls64_tri"]],
            W_all[:, EXPERT_IDX["cls_quad"]], W_all[:, EXPERT_IDX["cls64_quad"]], W_all[:, EXPERT_IDX["cls_bi2"]],
            W_all[:, EXPERT_IDX["skip_tr"]], z_w, z_w, z_w,
        ]
        w_kn_list = [
            w_bi_kn, w_tr_kn, w_qd_kn, z_w,
            w_ct_kn, z_w, z_w,
            w_cq_kn, z_w, z_w,
            w_skt_kn, w_cqm_kn, w_ske_kn, w_5_kn,
        ]

        use_mpoe = ff.mpoe_weights is not None
        main_mkn = torch.zeros((4, B, V), device=dev, dtype=torch.float32) if use_mpoe else None

        stacked = torch.stack([torch.stack(cnt_l, dim=0), torch.stack(lo_l, dim=0)], dim=0).tolist()
        cnt_cpu, lo_cpu = stacked[0], stacked[1]
        ar_B = torch.arange(B, device=dev) if B > 1 else None
        for i, tbl in enumerate(fc.tbls):
            tot_n = sum(cnt_cpu[i])
            if tot_n == 0:
                continue
            if B == 1:
                lo0 = lo_cpu[i][0]
                hi0 = lo0 + cnt_cpu[i][0]
                toks = tbl.full_k[lo0:hi0] & 0xFFFF
                c_hits = tbl.full_c[lo0:hi0]
                tot0 = tots[i, 0].clamp(min=1.0)
                if i in mkn_slots:
                    D1, D2, D3 = tbl.mkn_D
                    disc = torch.where(c_hits == 1.0, D1, torch.where(c_hits == 2.0, D2, D3))
                    kn_num = (c_hits - disc).clamp(min=0.0)
                    if use_mpoe:
                        main_mkn[mkn_slots[i], 0].index_add_(0, toks, kn_num / tot0)
                else:
                    kn_num = (c_hits - D_list[i]).clamp(min=0.0)
                val = (w_mle_list[i][0] * c_hits + w_kn_list[i][0] * kn_num) / tot0
                p_mix[0].index_add_(0, toks, val)
            else:
                cnt_i, lo_i = cnt_l[i], lo_l[i]
                b_idx = torch.repeat_interleave(ar_B, cnt_i, output_size=tot_n)
                starts = torch.cumsum(cnt_i, dim=0) - cnt_i
                idx_in_tbl = torch.arange(tot_n, device=dev, dtype=torch.int64) - torch.repeat_interleave(
                    starts - lo_i, cnt_i, output_size=tot_n
                )
                toks = tbl.full_k[idx_in_tbl] & 0xFFFF
                c_hits = tbl.full_c[idx_in_tbl]
                tot_sub = tots[i, b_idx].clamp(min=1.0)
                if i in mkn_slots:
                    D1, D2, D3 = tbl.mkn_D
                    disc = torch.where(c_hits == 1.0, D1, torch.where(c_hits == 2.0, D2, D3))
                    kn_num = (c_hits - disc).clamp(min=0.0)
                    if use_mpoe:
                        main_mkn[mkn_slots[i]].index_put_((b_idx, toks), kn_num / tot_sub, accumulate=True)
                else:
                    kn_num = (c_hits - D_list[i]).clamp(min=0.0)
                val = (w_mle_list[i][b_idx] * c_hits + w_kn_list[i][b_idx] * kn_num) / tot_sub
                p_mix.index_put_((b_idx, toks), val, accumulate=True)

        if use_mpoe:
            eps_fls, _ = ff.mpoe_eps
            p_bi_kn_v = main_mkn[0] + lam_bi.unsqueeze(1) * fc.p_cont.unsqueeze(0)
            p_tr_kn_v = main_mkn[1] + lam_tr.unsqueeze(1) * p_bi_kn_v
            p_qd_kn_v = main_mkn[2] + lam_qd.unsqueeze(1) * p_tr_kn_v
            p_5_kn_v  = main_mkn[3] + lam_5.unsqueeze(1) * p_qd_kn_v
            p_5c2     = torch.where((t5_v >= 2.0).unsqueeze(1), p_5_kn_v, p_qd_kn_v)

            p_fls = torch.zeros((B, V), device=dev, dtype=torch.float32)
            p_fls.scatter_add_(1, tok_next_hist, A_soft)
            p_fls_sm = (1.0 - eps_fls) * p_fls + eps_fls * fc.uni_p.unsqueeze(0)

            L_5 = torch.stack([
                torch.log(p_mix.clamp(min=1e-9)),
                torch.log(p_5c2.clamp(min=1e-9)),
                torch.log(p_fls_sm.clamp(min=1e-9)),
                torch.log(p_cwb.clamp(min=1e-9)),
                torch.log(p_flow.clamp(min=1e-9)),
            ], dim=0)
            w_m = ff.mpoe_weights[reg_id].T.unsqueeze(-1)
            p_mix = F.softmax((w_m * L_5).sum(dim=0), dim=-1)

        hit = (ag > 0.50) & (c_qd_v < ff.q_cut)
        if hit.any():
            ag1 = ag1_ctx[hit].unsqueeze(1)
            ag_bi = agbi_ctx[hit].unsqueeze(1)
            ag_base_h = ag1_base[hit].unsqueeze(1)

            n_hit = int(hit.sum().item())
            tok_h = tok_next_hist[hit]
            p_tok_base = torch.zeros((n_hit, V), device=dev, dtype=torch.float32)
            p_tok_base.scatter_add_(1, tok_h, A_base[hit])
            p_tok_rec = torch.zeros((n_hit, V), device=dev, dtype=torch.float32)
            p_tok_rec.scatter_add_(1, tok_h, A_ctx[hit])
            p_d32_h = p_d1[hit]
            p_d64_h = p_dbi[hit]

            pi_base = (p_tok_base ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pi_rec = (p_tok_rec ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pi_d32 = (p_d32_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pi_d64 = (p_d64_h ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)

            w_base = pi_base * ((ag_base_h >= 0.50).float() if ff.has_base else 0.0)
            w_rec = pi_rec * ((torch.max(ag1, ag_bi) >= 0.50).float() if ff.has_rec else 0.0)
            w_d32 = pi_d32 * ((torch.max(ag1, ag_base_h) >= 0.50).float() if ff.has_d32 else 0.0)
            w_d64 = pi_d64 * ((ag_bi >= 0.50).float() if ff.has_d64 else 0.0)

            w_tot = w_base + w_rec + w_d32 + w_d64
            valid_overlay = w_tot.squeeze(1) > 1e-5
            if valid_overlay.any():
                w_norm = w_tot[valid_overlay]
                m_mem = (
                    (w_base[valid_overlay] / w_norm) * p_tok_base[valid_overlay]
                    + (w_rec[valid_overlay] / w_norm) * p_tok_rec[valid_overlay]
                    + (w_d32[valid_overlay] / w_norm) * p_d32_h[valid_overlay]
                    + (w_d64[valid_overlay] / w_norm) * p_d64_h[valid_overlay]
                )
                tau_v = 1.0 / float(V)
                hit_sub = hit.clone()
                hit_sub[hit] = valid_overlay
                delta_mem = (2.0 * ag[hit_sub] - 1.0).clamp(min=tau_v)
                m_mix = p_mix[hit_sub].max(dim=-1).values
                g_floor = ((m_mix + tau_v) / (m_mix + delta_mem)).clamp(max=1.0).unsqueeze(1)
                p_mix[hit_sub] = (1.0 - g_floor) * p_mix[hit_sub] + g_floor * m_mem

        return p_mix, meta_c, min_d2, rep_base_curr, rep_ctx_curr

    @torch.no_grad()
    def _fast_prefill_state(self, fc: FastEvalCache, ff: FastFitTable, vx: torch.Tensor) -> tuple[FastDecodeState, torch.Tensor]:
        B, T = vx.shape
        assert B == 1 and T >= 4
        zm, fl, mi, e_seq, (s_last, zf_last, vf_last, hub_acc, e_last) = self.encode_coupled_flows(vx, return_state=True)

        S_1, p_d1, d1_norm, k1, h1, b1 = self._fast_dmh_scan_last(fc, vx, bigram=False)
        S_bi, p_dbi, _, kbi, hbi, bbi = self._fast_dmh_scan_last(fc, vx, bigram=True)

        e_prev_seq = torch.cat([e_seq[:, :1, :], e_seq[:, :-1, :]], dim=1)
        T_fl = float(T)
        d_fl = float(fl.shape[-1])
        rho = math.sqrt(2.0 * math.log(max(2.0, T_fl)) / d_fl)
        alpha_floor = 0.5 + 0.5 / math.sqrt(d_fl)
        alpha = max(alpha_floor, 1.0 - rho)
        rep_base = F.normalize(torch.cat([math.sqrt(alpha) * e_seq, math.sqrt(1.0 - alpha) * fl], dim=-1), dim=-1)
        w_curr = math.sqrt(alpha / 2.0)
        w_prev = math.sqrt(alpha / 2.0)
        w_fl_ctx = math.sqrt(1.0 - alpha)
        rep_ctx = F.normalize(torch.cat([w_curr * e_seq, w_prev * e_prev_seq, w_fl_ctx * fl], dim=-1), dim=-1)

        p_fl_T = fl[0, :-1].T.contiguous()
        p_rep_base_T = rep_base[0, :-1].T.contiguous()
        p_rep_ctx_T = rep_ctx[0, :-1].T.contiguous()
        p_tok0 = vx[:, :1].clone()
        p_tok_next = vx[:, 1:].clone()

        g_fl_hist = torch.empty((1, 0, fl.shape[-1]), device=self.dev, dtype=torch.float32)
        g_rep_base_hist = torch.empty((1, 0, rep_base.shape[-1]), device=self.dev, dtype=torch.float32)
        g_rep_ctx_hist = torch.empty((1, 0, rep_ctx.shape[-1]), device=self.dev, dtype=torch.float32)
        g_tok_next_hist = torch.empty((1, 0), device=self.dev, dtype=torch.long)

        p_mix, meta_c, min_d2, _, _ = self._fast_eval_and_predict(
            fc, ff, zm[:, -1], fl[:, -1], mi[:, -1], vx[:, -4], vx[:, -3], vx[:, -2], vx[:, -1],
            p_fl_T, p_rep_base_T, p_rep_ctx_T, p_tok0, p_tok_next,
            g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
            e_seq[:, -1], fl[:, -1], e_seq[:, -2],
            p_d1, d1_norm, p_dbi, T,
        )

        st = FastDecodeState(
            t_cur=T,
            s_prev=s_last, zf_prev=zf_last, vf_prev=vf_last, hub_acc=hub_acc, e_last=e_last,
            w_3=vx[:, -4].clone(), w_2=vx[:, -3].clone(), w0=vx[:, -2].clone(), w1=vx[:, -1].clone(),
            p_fl_T=p_fl_T, p_rep_base_T=p_rep_base_T, p_rep_ctx_T=p_rep_ctx_T,
            p_tok0=p_tok0, p_tok_next=p_tok_next, p_len=T - 1,
            g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist,
            g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
            fl_curr=fl[:, -1].clone(), rep_base_curr=rep_base[:, -1].clone(), rep_ctx_curr=rep_ctx[:, -1].clone(),
            S_1_base=S_1, S_bi_base=S_bi,
            mod_h1=None, mod_S1=None, mod_hbi=None, mod_Sbi=None, mod_step=0,
            k_last_1=k1, hid_last_1=h1, beta_last_1=b1,
            k_last_bi=kbi, hid_last_bi=hbi, beta_last_bi=bbi,
            p_mix=p_mix, meta_c=meta_c, min_d2=min_d2,
        )
        return st, fl

    @torch.no_grad()
    def _fast_step_state(self, fc: FastEvalCache, ff: FastFitTable, st: FastDecodeState, tok_new: torch.Tensor) -> FastDecodeState:
        B = tok_new.shape[0]
        b_ar = torch.arange(B, device=self.dev)

        decay1 = (1.0 - 1.0 / float(st.t_cur)) if (self.cfg.dmh_decay is None) else self.cfg.dmh_decay
        decay_bi = (1.0 - 0.5 / float(st.t_cur)) if (self.cfg.dmh_bi_decay is None) else self.cfg.dmh_bi_decay

        V_next = fc.E_val_dmh[tok_new]
        in_lookahead = st.mod_h1 is not None

        if not in_lookahead:
            S_1_base = st.S_1_base
            S_h1 = S_1_base[b_ar, st.hid_last_1]
            pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
            S_1_base[b_ar, st.hid_last_1] = decay1 * S_h1 + st.beta_last_1.view(B, 1, 1) * torch.bmm(
                (V_next - pred1).unsqueeze(-1), st.k_last_1.unsqueeze(1)
            )

            S_bi_base = st.S_bi_base
            S_hbi = S_bi_base[b_ar, st.hid_last_bi]
            pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
            S_bi_base[b_ar, st.hid_last_bi] = decay_bi * S_hbi + st.beta_last_bi.view(B, 1, 1) * torch.bmm(
                (V_next - pred_bi).unsqueeze(-1), st.k_last_bi.unsqueeze(1)
            )
            mod_h1 = mod_S1 = mod_hbi = mod_Sbi = None
            mod_step = 0
        else:
            S_1_base = st.S_1_base
            S_bi_base = st.S_bi_base
            mod_h1 = st.mod_h1.clone()
            mod_S1 = st.mod_S1.clone()
            mod_hbi = st.mod_hbi.clone()
            mod_Sbi = st.mod_Sbi.clone()
            mod_step = st.mod_step

            S_h1 = self._read_overlay_head(S_1_base, mod_h1, mod_S1, st.hid_last_1, b_ar)
            pred1 = torch.bmm(S_h1, st.k_last_1.unsqueeze(-1)).squeeze(-1)
            S_1_upd = decay1 * S_h1 + st.beta_last_1.view(B, 1, 1) * torch.bmm(
                (V_next - pred1).unsqueeze(-1), st.k_last_1.unsqueeze(1)
            )
            self._write_overlay_head(mod_h1, mod_S1, mod_step, st.hid_last_1, S_1_upd, b_ar)

            S_hbi = self._read_overlay_head(S_bi_base, mod_hbi, mod_Sbi, st.hid_last_bi, b_ar)
            pred_bi = torch.bmm(S_hbi, st.k_last_bi.unsqueeze(-1)).squeeze(-1)
            S_bi_upd = decay_bi * S_hbi + st.beta_last_bi.view(B, 1, 1) * torch.bmm(
                (V_next - pred_bi).unsqueeze(-1), st.k_last_bi.unsqueeze(1)
            )
            self._write_overlay_head(mod_hbi, mod_Sbi, mod_step, st.hid_last_bi, S_bi_upd, b_ar)
            mod_step += 1

        e_new, s_new, zf_new, vf_new, zm_new, fl_new, mi_new, hub_acc_new = self._step_flow(
            fc, st.s_prev, st.zf_prev, st.vf_prev, st.hub_acc, st.e_last, tok_new
        )

        g_fl_hist = torch.cat([st.g_fl_hist, st.fl_curr.unsqueeze(1)], dim=1)
        g_rep_base_hist = torch.cat([st.g_rep_base_hist, st.rep_base_curr.unsqueeze(1)], dim=1)
        g_rep_ctx_hist = torch.cat([st.g_rep_ctx_hist, st.rep_ctx_curr.unsqueeze(1)], dim=1)
        g_tok_next_hist = torch.cat([st.g_tok_next_hist, tok_new.unsqueeze(1)], dim=1)

        b_new = (fc.lp_vec[tok_new] / (2.0 * fc.lp_mu)).clamp(min=0.0, max=1.0)

        H1 = self.cfg.dmh_heads
        k_new_1 = self.E_rand[tok_new]
        h_new_1 = ((tok_new * 2654435761) >> 16) & (H1 - 1)
        S_read_1 = self._read_overlay_head(S_1_base, mod_h1, mod_S1, h_new_1, b_ar)
        rt1 = torch.bmm(S_read_1, k_new_1.unsqueeze(-1)).squeeze(-1)
        p_d1 = F.softmax(self.dmh_scale * (rt1.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)

        Hbi = self.cfg.dmh_bi_heads
        k_new_bi = F.normalize(self.E_rand[tok_new] * self.E_rand_prev[st.w1], dim=-1)
        h_new_bi = (((tok_new * 2654435761) ^ (st.w1 * 2246822519)) >> 16) & (Hbi - 1)
        S_read_bi = self._read_overlay_head(S_bi_base, mod_hbi, mod_Sbi, h_new_bi, b_ar)
        rtbi = torch.bmm(S_read_bi, k_new_bi.unsqueeze(-1)).squeeze(-1)
        p_dbi = F.softmax(self.dmh_scale * (rtbi.bfloat16() @ fc.E_val_t_bf) + self.dmh_prior_lam * fc.b_tok_bf, dim=-1, dtype=torch.float32)

        t_new = st.t_cur + 1
        w_3_new, w_2_new, w0_new, w1_new = st.w_2, st.w0, st.w1, tok_new
        p_mix, meta_c, min_d2, rep_base_curr, rep_ctx_curr = self._fast_eval_and_predict(
            fc, ff, zm_new, fl_new, mi_new, w_3_new, w_2_new, w0_new, w1_new,
            st.p_fl_T, st.p_rep_base_T, st.p_rep_ctx_T, st.p_tok0, st.p_tok_next,
            g_fl_hist, g_rep_base_hist, g_rep_ctx_hist, g_tok_next_hist,
            e_new, fl_new, st.e_last,
            p_d1, rt1.norm(dim=-1), p_dbi, t_new,
        )

        return FastDecodeState(
            t_cur=t_new,
            s_prev=s_new, zf_prev=zf_new, vf_prev=vf_new, hub_acc=hub_acc_new, e_last=e_new,
            w_3=w_3_new, w_2=w_2_new, w0=w0_new, w1=w1_new,
            p_fl_T=st.p_fl_T, p_rep_base_T=st.p_rep_base_T, p_rep_ctx_T=st.p_rep_ctx_T,
            p_tok0=st.p_tok0, p_tok_next=st.p_tok_next, p_len=st.p_len,
            g_fl_hist=g_fl_hist, g_rep_base_hist=g_rep_base_hist,
            g_rep_ctx_hist=g_rep_ctx_hist, g_tok_next_hist=g_tok_next_hist,
            fl_curr=fl_new, rep_base_curr=rep_base_curr, rep_ctx_curr=rep_ctx_curr,
            S_1_base=S_1_base, S_bi_base=S_bi_base,
            mod_h1=mod_h1, mod_S1=mod_S1, mod_hbi=mod_hbi, mod_Sbi=mod_Sbi, mod_step=mod_step,
            k_last_1=k_new_1, hid_last_1=h_new_1, beta_last_1=b_new,
            k_last_bi=k_new_bi, hid_last_bi=h_new_bi, beta_last_bi=b_new,
            p_mix=p_mix, meta_c=meta_c, min_d2=min_d2,
        )

def load_or_train_nonbp_model(
    cfg: NonBPConfig,
    sppmi_uv,
    ckpt_path: str = "out/nonbp_trained_B64_2500.pt",
    force_retrain: bool = False,
    label: str = "model",
) -> tuple[NonBPLM, float]:
    m = NonBPLM(cfg, sppmi_uv)
    if not force_retrain and os.path.exists(ckpt_path):
        m.load_checkpoint(ckpt_path)
        return m, 0.0
    m, dt = train_nonbp_model(cfg, sppmi_uv, label=label)
    m.save_checkpoint(ckpt_path)
    return m, dt


def fit_regime_em(
    Pc: torch.Tensor,
    Mc: torch.Tensor,
    Pv: torch.Tensor,
    Mv: torch.Tensor,
    cols: list[int],
    agree_meta_cols: list[int] | None = None,
):
    agree_cols = agree_meta_cols or DEFAULT_AGREE_COLS
    reg_fn = make_quantile_regimes(Mc, agree_meta_cols=agree_cols)
    Pc_s, Pv_s = Pc[:, cols], Pv[:, cols]
    E = len(cols)

    w_global = em_simplex(Pc_s)

    def shrink(cm_mask: torch.Tensor, w_parent: torch.Tensor) -> torch.Tensor:
        n_c = float(cm_mask.sum().item())
        if n_c <= 1.0:
            return w_parent

        P_sub = Pc_s[cm_mask]
        w_mle = em_simplex(P_sub)

        ll_parent = torch.log((P_sub @ w_parent).clamp(min=1e-12)).mean()
        ll_mle = torch.log((P_sub @ w_mle).clamp(min=1e-12)).mean()
        delta_emp = float((ll_mle - ll_parent).item())

        noise = float(E - 1) / (2.0 * n_c)
        signal = max(0.0, delta_emp - noise)

        if signal <= 0.0:
            return w_parent

        lam = signal / (signal + noise)
        return lam * w_mle + (1.0 - lam) * w_parent

    if agree_cols:
        ag_c = Mc[:, agree_cols].max(dim=1).values
        m_ag = ag_c >= 0.50
        m_free = m_ag & (Mc[:, META_IDX["c_qd"]] == 0) & (Mc[:, META_IDX["c_tr"]] == 0)
        w_ag_all = shrink(m_ag, w_global)
        w_ag_free = shrink(m_free, w_ag_all)
    else:
        w_ag_all = w_ag_free = w_global

    pv_mix = torch.empty((Pv.shape[0],), device=Pv.device, dtype=torch.float32)
    w_dict = {}
    for (rnm, cm), (_, vm) in zip(reg_fn(Mc), reg_fn(Mv)):
        if rnm in ("ag_hi_top", "ag_hi_mid"):
            parent = w_ag_free
        elif rnm.startswith("ag_hi_"):
            parent = w_ag_all
        else:
            parent = w_global
        wr = shrink(cm, parent)
        if vm.any():
            pv_mix[vm] = Pv_s[vm] @ wr
        w_dict[rnm] = wr

    nll = -torch.log(pv_mix.clamp(min=1e-9))
    pos = Mv[:, META_IDX["pos"]]
    pos_ge4 = pos >= 4
    metrics = torch.stack([
        nll[pos_ge4].mean(),
        nll[(pos >= 16) & (pos < 64)].mean(),
        nll[(pos >= 64) & (pos < 256)].mean(),
        nll[(pos >= 256) & (pos < 512)].mean(),
        nll[pos >= 512].mean() if (pos >= 512).any() else torch.tensor(float("nan"), device=nll.device),
    ])
    t_max = int(pos.max().item())
    gen_ce = float(nll[pos == t_max].mean().item())
    m_vals = metrics.tolist()
    return {
        "val_ce": m_vals[0],
        "b_16_63": m_vals[1],
        "b_64_255": m_vals[2],
        "b_256_511": m_vals[3],
        "b_512p": m_vals[4],
        "gen": gen_ce,
        "t_max": t_max,
        "cols": list(cols),
        "regimes_fn": reg_fn,
        "w": w_dict,
        "agree_meta_cols": list(agree_cols),
        "q_cut": reg_fn.q_cut,
        "t_cut": reg_fn.t_cut,
    }


def _solve_nnqp(H_bar: torch.Tensor, g_bar: torch.Tensor, w0: torch.Tensor, iters: int = 250) -> torch.Tensor:
    K = w0.shape[0]
    H_reg = 0.5 * (H_bar + H_bar.T) + 1e-6 * torch.eye(K, device=H_bar.device, dtype=torch.float64)
    L_max = float(torch.linalg.eigvalsh(H_reg)[-1].clamp(min=1e-6).item())
    eta = 1.0 / L_max
    w = w0.clone()
    for _ in range(iters):
        grad = g_bar + H_reg @ (w - w0)
        w = (w - eta * grad).clamp(min=0.0)
    return w


@torch.no_grad()
def eval_mpoe(m: NonBPLM, val_batches, fit_res_em: dict, mpoe_fit: dict, chunk_size: int = 256) -> dict:
    W_t = torch.tensor(mpoe_fit["mpoe_weights"], device=m.dev, dtype=torch.float32)
    eps_fls, eps_trs = mpoe_fit["mpoe_eps"]
    nll_list, pos_list = [], []
    for L_5, vy_c, reg_id, pos_c in m.stream_em_and_poe_chunks(
        val_batches, fit_res_em, eps_fls=eps_fls, eps_trs=eps_trs, chunk=chunk_size
    ):
        logits = (W_t[reg_id].T.unsqueeze(-1) * L_5).sum(dim=0)
        nll_list.append(F.cross_entropy(logits, vy_c, reduction="none"))
        pos_list.append(pos_c)

    all_nll = torch.cat(nll_list)
    all_pos = torch.cat(pos_list)
    pos_ge4 = all_pos >= 4
    metrics = torch.stack([
        all_nll[pos_ge4].mean(),
        all_nll[(all_pos >= 16) & (all_pos < 64)].mean(),
        all_nll[(all_pos >= 64) & (all_pos < 256)].mean(),
        all_nll[(all_pos >= 256) & (all_pos < 512)].mean(),
        all_nll[all_pos >= 512].mean() if (all_pos >= 512).any() else torch.tensor(float("nan"), device=all_nll.device),
    ]).tolist()
    gen_ce = float(all_nll[all_pos == int(all_pos.max().item())].mean().item())

    res = dict(fit_res_em)
    res.pop("_fast_fit_table", None)
    res.update({
        "val_ce": metrics[0],
        "b_16_63": metrics[1],
        "b_64_255": metrics[2],
        "b_256_511": metrics[3],
        "b_512p": metrics[4],
        "gen": gen_ce,
        "mpoe_weights": mpoe_fit["mpoe_weights"],
        "mpoe_eps": mpoe_fit["mpoe_eps"],
    })
    return res

@torch.no_grad()
def fit_mpoe(
    m: NonBPLM,
    calib_batches,
    val_batches,
    fit_res_em: dict,
    Pc_calib: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> dict:
    """Parameter-free 1-pass Fisher-Newton MPoE with em_simplex tail floor and Stein shrinkage."""
    dev = m.dev
    K = 5  # [p_em, five_kn_c2, flow_soft_sm, tok_ctx_wb_rec, flow]
    if Pc_calib is not None:
        eps_fls = float(em_simplex(Pc_calib[:, [EXPERT_IDX["uni"], EXPERT_IDX["flow_soft_0.12"]]])[0].item())
    else:
        eps_fls = 1.0 - 1.0 / float(max(2, m.cfg.k_hub))

    agree_cols = fit_res_em.get("agree_meta_cols") or DEFAULT_AGREE_COLS
    reg_names = FastFitTable.REGIME_ORDER_AG if len(agree_cols) > 0 else FastFitTable.REGIME_ORDER_BASE
    n_reg = len(reg_names)

    N_r = torch.zeros((n_reg,), device=dev, dtype=torch.int64)
    G_r = torch.zeros((n_reg, K), device=dev, dtype=torch.float64)
    H_r = torch.zeros((n_reg, K, K), device=dev, dtype=torch.float64)

    for L_5, vy_c, reg_id, pos_c in m.stream_em_and_poe_chunks(
        calib_batches, fit_res_em, eps_fls=eps_fls, eps_trs=0.0, chunk=chunk_size
    ):
        mask = pos_c >= 4
        if not mask.any():
            continue
        L_m = L_5[:, mask, :].transpose(0, 1)  # [M, K, V]
        vy_m = vy_c[mask]
        reg_m = reg_id[mask]

        p0 = F.softmax(L_m[:, 0, :], dim=-1)
        mu = torch.bmm(L_m, p0.unsqueeze(-1)).squeeze(-1)
        L_vy = L_m.gather(2, vy_m.view(-1, 1, 1).expand(-1, K, 1)).squeeze(2)
        g_tok = mu - L_vy

        L_c = L_m - mu.unsqueeze(-1)
        L_w = L_c * p0.unsqueeze(1)
        H_tok = torch.bmm(L_c, L_w.transpose(1, 2))

        N_r.index_add_(0, reg_m, torch.ones_like(reg_m, dtype=torch.int64))
        G_r.index_add_(0, reg_m, g_tok.double())
        H_r.index_add_(0, reg_m, H_tok.double())

    w0 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float64)
    N_tot = max(1, int(N_r.sum().item()))
    w_glob = _solve_nnqp(H_r.sum(dim=0) / float(N_tot), G_r.sum(dim=0) / float(N_tot), w0)

    W_fit = torch.empty((n_reg, K), device=dev, dtype=torch.float32)
    for r in range(n_reg):
        n_c = float(N_r[r].item())
        if n_c <= float(K):
            W_fit[r] = w_glob.float()
            continue
        g_bar = G_r[r] / n_c
        H_bar = H_r[r] / n_c
        w_mle = _solve_nnqp(H_bar, g_bar, w0)

        def _q(wv):
            d = wv - w0
            return float((g_bar @ d + 0.5 * (d @ H_bar @ d)).item())

        delta_emp = max(0.0, _q(w_glob) - _q(w_mle))
        noise = float(K) / (2.0 * n_c)
        signal = max(0.0, delta_emp - noise)
        lam = (signal / (signal + noise)) if signal > 0.0 else 0.0
        W_fit[r] = (lam * w_mle + (1.0 - lam) * w_glob).float()

    w_avg = W_fit.mean(dim=0)
    print(
        f"  [MPOE-FIT] eps_fls={eps_fls:.3f} | "
        f"mean w: em={w_avg[0]:.4f} 5c2={w_avg[1]:.4f} fls={w_avg[2]:.4f} cwb={w_avg[3]:.4f} flow={w_avg[4]:.4f}"
    )

    mpoe_info = {"mpoe_weights": W_fit.cpu().tolist(), "mpoe_eps": (eps_fls, 0.0)}
    return eval_mpoe(m, val_batches, fit_res_em, mpoe_info, chunk_size=chunk_size)


@torch.no_grad()
def predict_from_fit(P_all: torch.Tensor, M_all: torch.Tensor, fit_res: dict) -> torch.Tensor:
    ff = _get_fast_fit_table(fit_res, P_all.device)
    w_cols, ag, reg_id = ff.regime_weights_cols_and_ids(M_all)
    p_mix = (P_all[:, ff.cols, :] * w_cols.unsqueeze(-1)).sum(dim=1)

    if ff.mpoe_weights is not None:
        eps_fls, _ = ff.mpoe_eps
        uni_p_b = P_all[:, EXPERT_IDX["uni"], :]
        p_fls_sm = (1.0 - eps_fls) * P_all[:, EXPERT_IDX["flow_soft_0.12"], :] + eps_fls * uni_p_b
       
        L_5 = torch.stack([
            torch.log(p_mix.clamp(min=1e-9)),
            torch.log(P_all[:, EXPERT_IDX["five_kn_c2"], :].clamp(min=1e-9)),
            torch.log(p_fls_sm.clamp(min=1e-9)),
            torch.log(P_all[:, EXPERT_IDX["tok_ctx_wb_rec"], :].clamp(min=1e-9)),
            torch.log(P_all[:, EXPERT_IDX["flow"], :].clamp(min=1e-9)),
        ], dim=0)
        w_m = ff.mpoe_weights[reg_id].T.unsqueeze(-1)
        p_mix = F.softmax((w_m * L_5).sum(dim=0), dim=-1)

    hit = (ag > 0.50) & (M_all[:, META_IDX["c_qd"]] < ff.q_cut)
    if hit.any():
        ag1 = M_all[hit, META_IDX["agree_1_ctx"]].unsqueeze(1)
        ag_bi = M_all[hit, META_IDX["agree_bi_ctx"]].unsqueeze(1)
        ag_base = M_all[hit, META_IDX["agree_1_base"]].unsqueeze(1)

        p_tok_base = P_all[hit, EXPERT_IDX["tok_flow_0.035"], :]
        p_tok_rec  = P_all[hit, EXPERT_IDX["tok_rec"], :]
        p_dmh32    = P_all[hit, EXPERT_IDX["dmh32"], :]
        p_dmh64    = P_all[hit, EXPERT_IDX["dmh64_bi"], :]

        pi_base = (p_tok_base ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pi_rec  = (p_tok_rec ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pi_d32  = (p_dmh32 ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        pi_d64  = (p_dmh64 ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-6)

        w_base = pi_base * ((ag_base >= 0.50).float() if ff.has_base else 0.0)
        w_rec  = pi_rec  * ((torch.max(ag1, ag_bi) >= 0.50).float() if ff.has_rec else 0.0)
        w_d32  = pi_d32  * ((torch.max(ag1, ag_base) >= 0.50).float() if ff.has_d32 else 0.0)
        w_d64  = pi_d64  * ((ag_bi >= 0.50).float() if ff.has_d64 else 0.0)

        w_tot = w_base + w_rec + w_d32 + w_d64
        valid_overlay = w_tot.squeeze(1) > 1e-5

        if valid_overlay.any():
            w_norm = w_tot[valid_overlay]
            m_mem = (
                (w_base[valid_overlay] / w_norm) * p_tok_base[valid_overlay]
                + (w_rec[valid_overlay] / w_norm) * p_tok_rec[valid_overlay]
                + (w_d32[valid_overlay] / w_norm) * p_dmh32[valid_overlay]
                + (w_d64[valid_overlay] / w_norm) * p_dmh64[valid_overlay]
            )

            V_sz = P_all.shape[-1]
            tau = 1.0 / float(V_sz)

            hit_sub = hit.clone()
            hit_sub[hit] = valid_overlay

            delta_mem = (2.0 * ag[hit_sub] - 1.0).clamp(min=tau)
            m_mix = p_mix[hit_sub].max(dim=-1).values

            g_floor = ((m_mix + tau) / (m_mix + delta_mem)).clamp(max=1.0).unsqueeze(1)
            p_mix[hit_sub] = (1.0 - g_floor) * p_mix[hit_sub] + g_floor * m_mem

    return p_mix


def train_nonbp_model(cfg: NonBPConfig, sppmi_uv, block_train: int | None = None, batch_train: int | None = None, max_iters: int | None = None, label: str = "model"):
    bt = block_train or cfg.block_size
    bs = batch_train or cfg.batch_size
    iters = max_iters or cfg.max_iters
    dev = torch.device(cfg.device)
    gb = utils.get_get_batch(bt, bs, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 2)
    data_rng = utils.capture_rng_state()
    utils.seed_all(cfg.seed)
    m = NonBPLM(cfg, sppmi_uv)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_steady0 = t0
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
    dt = t_end - t0
    dt_warmup = t_steady0 - t0
    dt_steady = t_end - t_steady0
    steady_steps = max(1, iters - warmup_n) if iters > warmup_n else iters
    ms_step = 1000.0 * (dt_steady if iters > warmup_n else dt) / steady_steps
    toks_s = (steady_steps * bs * bt) / max(1e-6, dt_steady if iters > warmup_n else dt)
    print(
        f"[{label}] {iters} steps ({bs}x{bt} = {iters*bs*bt/1e6:.2f}M toks) in {dt:.1f}s "
        f"(compile+init={dt_warmup:.1f}s, steady={ms_step:.2f}ms/step, {toks_s/1e6:.2f}M tok/s) | "
        f"K[{m.C_macro.shape[0]},{m.M_flow.shape[0]},{m.M_micro.shape[0]}]"
    )
    _SPIRAL_BF16_CACHE.clear()
    _SPIRAL_F32_CACHE.clear()
    _CAUSAL_EXP_BF16_CACHE.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return m, dt


@torch.no_grad()
def evaluate_real_niah(m: NonBPLM, val_rows: torch.Tensor, fits: dict, depth_ratio: float, contextual: bool = False, overwrite: bool = False, rare_only: bool = False):
    dev = m.dev
    rows = val_rows[:24].clone()
    B, T = rows.shape
    pool = torch.arange(1000, m.cfg.vocab_size, device=dev)
    pool = pool[m.uni_cnt[pool] <= 20.0] if rare_only else torch.arange(25000, 48000, device=dev)

    tgts = torch.empty((B,), device=dev, dtype=torch.long)
    comp = torch.empty((B,), device=dev, dtype=torch.long)
    np1 = max(6, min(T - 14, int(round(depth_ratio * (T - 12)))))
    for b in range(B):
        used = torch.zeros((m.cfg.vocab_size,), device=dev, dtype=torch.bool); used[rows[b]] = True
        avail = pool[~used[pool]]
        picks = avail[torch.randperm(avail.shape[0], device=dev)[:12]]
        if not contextual:
            keys, vals, stale_v = picks[:4], picks[4:8], picks[8]
            others = [max(6, min(T - 14, int(round(r * (T - 12))))) for r in (0.20, 0.45, 0.70, 0.85) if abs(r - depth_ratio) > 0.12][:3]
            for i, p in enumerate([np1] + others):
                rows[b, p] = keys[i]; rows[b, p + 1] = vals[i]
            if overwrite:
                sp = max(2, min(np1 - 6, int(round(0.08 * T))))
                rows[b, sp] = keys[0]; rows[b, sp + 1] = stale_v
            rows[b, -1] = keys[0]
            tgts[b], comp[b] = vals[0], stale_v
        else:
            A1, A2, N, V1, V2, V_stale = picks[0], picks[1], picks[2], picks[3], picks[4], picks[5]
            p_other = max(6, min(T - 14, int(round((0.45 if abs(depth_ratio - 0.45) > 0.15 else 0.25) * (T - 12)))))
            if abs(p_other - np1) < 4:
                p_other = (np1 + 6) if np1 + 10 < T - 14 else max(6, np1 - 6)
            rows[b, np1] = A1; rows[b, np1 + 1] = N; rows[b, np1 + 2] = V1
            rows[b, p_other] = A2; rows[b, p_other + 1] = N; rows[b, p_other + 2] = V2
            if overwrite:
                sp = max(2, min(np1 - 6, int(round(0.08 * T))))
                rows[b, sp] = A1; rows[b, sp + 1] = N; rows[b, sp + 2] = V_stale
            rows[b, -2] = A1; rows[b, -1] = N
            tgts[b], comp[b] = V1, (V_stale if overwrite else V2)

    P_all, M_all = m.full_dist_at_last(rows)
    out = {}
    for nm, fr in fits.items():
        pm = predict_from_fit(P_all, M_all, fr)
        p_t = pm.gather(1, tgts.unsqueeze(1)).squeeze(1)
        p_c = pm.gather(1, comp.unsqueeze(1)).squeeze(1)
        stats = torch.stack([
            (pm.argmax(dim=-1) == tgts).float().mean() * 100.0,
            -torch.log(p_t.clamp(min=1e-9)).mean(),
            (p_t > p_c).float().mean() * 100.0,
        ]).tolist()
        out[nm] = (stats[0], stats[1], stats[2])
    return out


def _apply_rep_and_trigram_block(pm: torch.Tensor, hist: list[int], rep_penalty: float) -> torch.Tensor:
    if hist:
        rep_ids = list(set(hist[-24:]))
        pm[torch.tensor(rep_ids, device=pm.device, dtype=torch.long)] *= rep_penalty
        if len(hist) >= 2:
            bg0, bg1 = hist[-2], hist[-1]
            blk = [hist[i + 2] for i in range(len(hist) - 2) if hist[i] == bg0 and hist[i + 1] == bg1]
            if blk:
                pm[torch.tensor(blk, device=pm.device, dtype=torch.long)] = 0.0
    return pm / pm.sum().clamp(min=1e-12)


@torch.no_grad()
def generate_text(
    m: NonBPLM,
    fit_res: dict,
    prompt_ids: list[int],
    decode_fn,
    n_tokens: int = 40,
    mode: str = "beam",
    ebm_temp: float | None = None,
    rep_penalty: float = 0.50,          # Theorem 37: 1-bit loop breaker (breaks 2:1 odds)
    k_root: int = 5,
    beam_w: int = 2,
    depth: int = 3,
    beam_tau: float | None = None,
    beta_ood: float = 1.0 / 3.0,        # Theorem 38: Cantelli 3-sigma unit-nat energy
    alpha_mdl: float | None = None,     # Theorem 39: None -> ln(2) / depth
    gamma_mdl: float = 1.00,            # Theorem 19: Kolmogorov NID mutual information
    return_stats: bool = False,
) -> str | tuple[str, dict[str, float]]:
    dev = m.dev
    fc = m._get_eval_cache()
    ff = _get_fast_fit_table(fit_res, dev)

    a_mdl = (math.log(2.0) / float(depth)) if alpha_mdl is None else alpha_mdl

    t_start = time.perf_counter()
    seq = torch.tensor(prompt_ids, device=dev, dtype=torch.long).unsqueeze(0)
    prompt_bytes = decode_fn(prompt_ids).encode("utf-8", errors="ignore")
    st, fl_p = m._fast_prefill_state(fc, ff, seq)
    ag_cols = ff.agree_cols

    chi2_sd = math.sqrt(2.0 * float(fl_p.shape[-1]))
    _, _, d2_p = m._kvars_topk_with(m._kvars_cache, fl_p[0, min(m.causal_off, fl_p.shape[1] - 1):], k_top=1)
    d2_mu = d2_p.mean().item()
    d2_sd = max(chi2_sd, d2_p.std().item())

    base_z = len(zlib.compress(prompt_bytes, 6)) if mode == "ebm" else 0
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t_start

    p_tail_t = torch.tensor(list(set(prompt_ids[-64:])), device=dev, dtype=torch.long) if prompt_ids else None
    gen_ids: list[int] = []
    gen_hist_t = torch.empty((1, 0), device=dev, dtype=torch.long)

    t_dec0 = time.perf_counter()
    for _ in range(n_tokens):
        ag_init = float(st.meta_c[0, ag_cols].max().item())
        is_mem = ag_init >= 0.50

        pm = st.p_mix.clone()
        if not is_mem and p_tail_t is not None:
            pm[0, p_tail_t] *= 0.55
        pm = _fast_rep_and_trigram_block_batch(pm, gen_hist_t, rep_penalty)[0]

        if mode == "clean":
            t_clean = 2.0 / 3.0
            probs = (pm.clamp(min=1e-12)).pow(1.0 / t_clean)
            probs = probs / probs.sum()
            sp, si = torch.sort(probs, descending=True)
            cs = torch.cumsum(sp, dim=0)
            sp[cs - sp > 0.92] = 0.0
            sp = sp / sp.sum().clamp(min=1e-12)
            tok_t = si[torch.multinomial(sp, 1)]
            tok = int(tok_t.item())

        elif mode == "ebm":
            temp_e = (1.0 / 3.0) if ebm_temp is None else ebm_temp
            top_p, top_i = torch.topk(pm, k=6)
            top_list = top_i.tolist()
            st_c = m._fast_step_state(fc, ff, st.init_lookahead(6, 1, m.cfg.d_rand), top_i)
            hist_c = torch.cat([gen_hist_t.expand(6, -1), top_i.unsqueeze(1)], dim=1)
            pm2 = _fast_rep_and_trigram_block_batch(st_c.p_mix.clone(), hist_c, rep_penalty)
            max_p2, next2 = pm2.max(dim=-1)
            next2_list = next2.tolist()
            e_lm = -torch.log(top_p.clamp(min=1e-9)) - 0.5 * torch.log(max_p2.clamp(min=1e-9))
            e_ood = beta_ood * ((st_c.min_d2 - d2_mu) / d2_sd).clamp(min=0.0)
            z_pen = []
            for k in range(6):
                c_bytes = decode_fn(gen_ids + [top_list[k], next2_list[k]]).encode("utf-8", errors="ignore")
                z_pen.append(a_mdl * (len(zlib.compress(prompt_bytes + c_bytes, 6)) - base_z) / max(1, len(c_bytes)))
            energies = e_lm + e_ood + torch.tensor(z_pen, device=dev, dtype=torch.float32)
            idx_pick = energies.argmin() if temp_e <= 0.0 else torch.multinomial(F.softmax(-energies / temp_e, dim=0), 1)[0]
            tok_t = top_i[idx_pick].unsqueeze(0)
            tok = top_list[int(idx_pick.item())]

        else:  # mode == "beam"
            top_p, top_i = torch.topk(pm, k=k_root)
            top_list = top_i.tolist()
            st_b = m._fast_step_state(fc, ff, st.init_lookahead(k_root, depth, m.cfg.d_rand), top_i)
            beam_elm = -torch.log(top_p.clamp(min=1e-9))
            beam_eood = torch.zeros((k_root,), device=dev)
            beam_toks_t = top_i.unsqueeze(1)

            for d in range(depth):
                pm_b = st_b.p_mix.clone()
                step_eood = beta_ood * ((st_b.min_d2 - d2_mu) / d2_sd).clamp(min=0.0)
                hist_b = torch.cat([gen_hist_t.expand(pm_b.shape[0], -1), beam_toks_t], dim=1)
                pm_b = _fast_rep_and_trigram_block_batch(pm_b, hist_b, rep_penalty)
                tp, ti = torch.topk(pm_b, k=2, dim=-1)

                disc = (0.50) ** (d + 1)
                cand_elm = beam_elm.unsqueeze(1) - disc * torch.log(tp.clamp(min=1e-9))
                cand_eood = (beam_eood + step_eood).unsqueeze(1).expand(-1, 2)
                cand_toks_t = torch.cat([beam_toks_t.unsqueeze(1).expand(-1, 2, -1), ti.unsqueeze(-1)], dim=-1).reshape(-1, d + 2)

                flat_score = (cand_elm + cand_eood).reshape(-1)
                n_per_r = flat_score.numel() // k_root
                _, keep_local = torch.topk(-flat_score.view(k_root, n_per_r), k=min(beam_w, n_per_r), dim=1)
                chosen = (torch.arange(k_root, device=dev).unsqueeze(1) * n_per_r + keep_local).reshape(-1)

                beam_elm = cand_elm.reshape(-1)[chosen]
                beam_eood = cand_eood.reshape(-1)[chosen]
                beam_toks_t = cand_toks_t[chosen]

                if d < depth - 1:
                    st_b = m._fast_step_state(fc, ff, st_b.select_lookahead(chosen // 2), ti.reshape(-1)[chosen])

            if is_mem:
                prefix_bytes = prompt_bytes + decode_fn(gen_ids).encode("utf-8", errors="ignore")
                cur_z = len(zlib.compress(prefix_bytes, 6))
                mdl_pen = []
                for toks_b in beam_toks_t.tolist():
                    span_b = decode_fn(toks_b).encode("utf-8", errors="ignore")
                    z_cond = len(zlib.compress(prefix_bytes + span_b, 6)) - cur_z
                    z_marg = len(zlib.compress(span_b, 6))
                    mdl_pen.append(a_mdl * (z_cond - gamma_mdl * z_marg) / max(1, len(span_b)))
                mdl_t = torch.tensor(mdl_pen, device=dev, dtype=torch.float32)
            else:
                mdl_t = 0.0

            leaf_E = beam_elm + (beam_eood / float(depth)) + mdl_t
            if beam_tau is None or beam_tau <= 0.0:
                root_fe = leaf_E.view(k_root, -1).min(dim=1).values
            else:
                root_fe = -beam_tau * torch.logsumexp(-leaf_E.view(k_root, -1) / beam_tau, dim=1)

            t_base = 1.0 / 3.0
            temp_b = (max(0.0, t_base * (1.0 - ag_init)) if is_mem else t_base) if ebm_temp is None else ebm_temp
            if temp_b <= 1e-4:
                idx_pick = root_fe.argmin()
            else:
                idx_pick = torch.multinomial(F.softmax(-root_fe / temp_b, dim=0), 1)[0]

            tok_t = top_i[idx_pick].unsqueeze(0)
            tok = top_list[int(idx_pick.item())]

        gen_ids.append(tok)
        gen_hist_t = torch.cat([gen_hist_t, tok_t.view(1, 1)], dim=1)
        st = m._fast_step_state(fc, ff, st, tok_t)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_decode = time.perf_counter() - t_dec0
    txt = decode_fn(gen_ids)
    if return_stats:
        return txt, {"prefill": t_prefill, "decode": t_decode, "total": t_prefill + t_decode}
    return txt