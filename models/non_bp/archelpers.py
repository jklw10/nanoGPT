# models/non_bp/archelpers.py
import math
import torch
import torch.nn.functional as F

import time
from functools import partial
from models.non_ml.triton_clusters import kvars_fit
from models.non_bp.triton_utils import (
    HAS_TRITON,
    arc_ds_ema_fast,
    arc_ema_inclusive_fast,
    bias_softmax_bf16_inplace,
    fused_nfeat_ce_bf16,
    fused_nfeat_gh,
    grouped_jac_delta,
    pack_relu_rff_bf16,
    scatter_triu_add,
    weighted_gather_sum,
    weighted_gram_bf16,
)
import parts.utils as utils

ARC_SCALES: tuple[float, ...] = (1.0, 2.5, 6.0, 15.0)


def _smooth_softsign(x: torch.Tensor, delta: float | None = None) -> torch.Tensor:
    d = (1.0 / float(x.shape[-1])) if delta is None else delta
    return x / (torch.sqrt(x * x + d) + 1.0)


def _bind_norm(a: torch.Tensor, b: torch.Tensor, shift: int = 1) -> torch.Tensor:
    return F.normalize(_smooth_softsign(a * torch.roll(b, shift, dims=-1)), dim=-1)


def _relu_rff_phi(
    x_lin: torch.Tensor,
    W_nl_bf: torch.Tensor,
    as_bf16: bool = False,
    use_triton: bool = True,
) -> torch.Tensor:
    x_in = x_lin.bfloat16()
    if use_triton and as_bf16 and x_in.is_cuda and HAS_TRITON and W_nl_bf.shape[0] <= 4096:
        return pack_relu_rff_bf16(x_in, x_in @ W_nl_bf.T, s_lin=math.sqrt(0.75), s_nl=math.sqrt(0.25))
    nl = F.normalize(F.relu((x_in @ W_nl_bf.T).float()), dim=-1)
    if as_bf16:
        return torch.cat([math.sqrt(0.75) * x_in, math.sqrt(0.25) * nl.bfloat16()], dim=-1)
    return torch.cat([math.sqrt(0.75) * x_lin, math.sqrt(0.25) * nl], dim=-1)


# ---------------------------------------------------------------------------
# Continuous Feature & Centroid Helpers
# ---------------------------------------------------------------------------

def _seq_cone_tan(vf: dict[str, torch.Tensor]):
    x_cone = F.normalize(torch.cat([vf["e_0"], vf["h_0"], vf["h_1"], vf["T_0"], vf["T_1"], vf["N_1"], vf["g_arc"]], dim=-1), dim=-1)
    x_tan = F.normalize(torch.cat([vf["e_0"], vf["v_0"], vf["T_0"], vf["T_1"], vf["B_pt"], vf["g_arc"]], dim=-1), dim=-1)
    return x_cone, x_tan


def _clamp_box(v: torch.Tensor, lo_t: torch.Tensor, hi_t: torch.Tensor) -> torch.Tensor:
    return torch.maximum(lo_t, torch.minimum(hi_t, v))


# ---------------------------------------------------------------------------
# Arc-Length EMA & General Utilities
# ---------------------------------------------------------------------------

def _shift_zeros(t: torch.Tensor, k: int) -> torch.Tensor:
    T = t.shape[1]
    if k <= 0:
        return t
    k_eff = min(k, T)
    return torch.cat([torch.zeros_like(t[:, :k_eff]), t[:, : max(0, T - k)]], dim=1)


def _oas_rho(S: torch.Tensor, N_eff: float) -> float:
    """Analytical Oracle Approximating Shrinkage (Chen et al. 2010)."""
    D = float(S.shape[0])
    tr_s = float(torch.trace(S).item())
    tr_s2 = float((S * S).sum().item())
    num = (1.0 - 2.0 / D) * tr_s2 + tr_s * tr_s
    den = (N_eff + 1.0 - 2.0 / D) * max(1e-12, tr_s2 - (tr_s * tr_s) / D)
    return float(max(1e-3, min(0.95, num / max(1e-12, den))))


# ---------------------------------------------------------------------------
# Shared Vocab-Free Target Basis & Analytic Pos/Tan/Ridge Heads
# ---------------------------------------------------------------------------

class VocabTargetBasis:
    """
    Shared deterministic target embeddings built from backbone embeddings & uni_p:
      - U_c_bf: centered (V, d_u)
      - Q_cv:   top d_cv=128 uni_p-SVD directions of U_c
      - inv_H0: KL preconditioner (U_c^T diag(uni_p) U_c + 0.02*tr*I)^{-1}
    """
    D_CV = 128

    def __init__(
        self,
        U_sem: torch.Tensor,
        V_sem: torch.Tensor,
        E_rand: torch.Tensor,
        uni_p: torch.Tensor,
        embed_dim: int = 1024,
        seed: int = 42,
    ):
        dev = U_sem.device
        self.dev = dev
        _, dr = U_sem.shape
        uni_p_f = uni_p.float().contiguous()
        self.log_pi_f = torch.log(uni_p_f.clamp(min=1e-12)).contiguous()

        u_sem = F.normalize(U_sem.float(), dim=-1)
        v_sem = F.normalize(V_sem.float(), dim=-1)
        er = F.normalize(E_rand.float(), dim=-1)

        if embed_dim <= dr:
            U_raw = u_sem[:, :embed_dim]
        elif embed_dim <= 2 * dr:
            U_raw = torch.cat([u_sem, v_sem[:, : embed_dim - dr]], dim=-1)
        elif embed_dim <= 3 * dr:
            U_raw = torch.cat([u_sem, v_sem, er[:, : embed_dim - 2 * dr]], dim=-1)
        else:
            z_freq = (self.log_pi_f - self.log_pi_f.mean()) / self.log_pi_f.std().clamp(min=1e-6)
            g = torch.Generator(device=dev).manual_seed(seed)
            raw_sem = F.normalize(torch.cat([u_sem, v_sem, z_freq.unsqueeze(1)], dim=-1), dim=-1)
            raw_all = F.normalize(torch.cat([u_sem, v_sem, er, z_freq.unsqueeze(1)], dim=-1), dim=-1)
            d_nl = embed_dim - 3 * dr
            d_sem = d_nl // 2
            d_id = d_nl - d_sem
            parts = [u_sem, v_sem, er]
            if d_sem > 0:
                W_s = F.normalize(torch.randn((d_sem, raw_sem.shape[1]), generator=g, device=dev), dim=-1)
                parts.append(F.normalize(F.relu(raw_sem @ W_s.T), dim=-1) * math.sqrt(float(d_sem) / float(dr)))
            if d_id > 0:
                W_i = F.normalize(torch.randn((d_id, raw_all.shape[1]), generator=g, device=dev), dim=-1)
                parts.append(F.normalize(F.relu(raw_all @ W_i.T), dim=-1) * math.sqrt(float(d_id) / float(dr)))
            U_raw = torch.cat(parts, dim=-1)

        mu_u = (uni_p_f.unsqueeze(1) * U_raw).sum(dim=0)
        U_c = (U_raw - mu_u.unsqueeze(0)).contiguous()
        self.U_c_bf = U_c.bfloat16().contiguous()
        self.d_u = self.U_c_bf.shape[1]

        C_u = U_c.T @ (uni_p_f.unsqueeze(1) * U_c)
        C_u = 0.5 * (C_u + C_u.T)
        lam_cu, Q_all = torch.linalg.eigh(C_u.double())
        lam_cu = lam_cu.clamp(min=0.0)
        tr_cu = max(1e-8, float(lam_cu.mean().item()))
        inv_cu = (1.0 / (lam_cu + 0.02 * tr_cu).clamp(min=1e-10)).float()
        self.inv_H0 = ((Q_all.float() * inv_cu.unsqueeze(0)) @ Q_all.float().T).contiguous()
        self.d_cv = min(self.D_CV, self.d_u)
        self.Q_cv = Q_all[:, -self.d_cv :].float().contiguous()


@torch.no_grad()
def _build_tan_out_basis(basis: VocabTargetBasis, d_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    Q_cv = basis.Q_cv.float()
    U_f = basis.U_c_bf.float()
    if d_out <= basis.d_cv:
        Q_out = Q_cv[:, :d_out].contiguous()
        return Q_out, (U_f @ Q_out).bfloat16().contiguous()

    pi = basis.log_pi_f.exp()
    mu_pi = pi @ U_f
    Cov_pi = (U_f * pi.unsqueeze(1)).T @ U_f - mu_pi.unsqueeze(1) @ mu_pi.unsqueeze(0)
    Cov_pi = 0.5 * (Cov_pi + Cov_pi.T)

    proj = Cov_pi @ Q_cv
    H_perp = Cov_pi - Q_cv @ proj.T - proj @ Q_cv.T + Q_cv @ (Q_cv.T @ proj) @ Q_cv.T
    H_perp = 0.5 * (H_perp + H_perp.T)
    _, V_perp = torch.linalg.eigh(H_perp)
    Q_extra = V_perp[:, -(d_out - basis.d_cv) :]
    Q_extra = Q_extra - Q_cv @ (Q_cv.T @ Q_extra)
    Q_extra, _ = torch.linalg.qr(Q_extra, mode="reduced")
    Q_out = torch.cat([Q_cv, Q_extra], dim=1).contiguous()
    return Q_out, (U_f @ Q_out).bfloat16().contiguous()


class KvarsPosTanBank:
    """
    V-free local Position + Tangent bank over K kvars cones:
      - Position: mu_k = E[u | k] -> exact KL solver inside span(U_c)
      - Tangent:  J_k mapping (x_tan - mu_tan_k) -> U_out (projected into U_c via Q_out)
    """

    def __init__(self, K: int, basis: VocabTargetBasis, d_tan: int = 512, d_out: int = 128):
        self.K = K
        self.basis = basis
        self.d_u = basis.d_u
        self.d_tan = d_tan
        self.d_out = d_out
        self.dev = basis.dev

        self.Q_out_f, self.U_out_bf = _build_tan_out_basis(basis, d_out)

        self.cnt_buf = torch.zeros((K,), device=self.dev, dtype=torch.float32)
        self.cnt = torch.zeros((K,), device=self.dev, dtype=torch.float64)
        self.cnt_cov = torch.zeros((K,), device=self.dev, dtype=torch.float64)
        self.sum_u_buf = torch.zeros((K, self.d_u), device=self.dev, dtype=torch.float32)
        self.sum_u = torch.zeros((K, self.d_u), device=self.dev, dtype=torch.float64)
        self.sum_u_out_cov = torch.zeros((K, d_out), device=self.dev, dtype=torch.float64)

        self.sum_tan_buf = torch.zeros((K, d_tan), device=self.dev, dtype=torch.float32)
        self.sum_tan = torch.zeros((K, d_tan), device=self.dev, dtype=torch.float64)
        self.sum_tan_cov = torch.zeros((K, d_tan), device=self.dev, dtype=torch.float64)
        triu_r, triu_c = torch.triu_indices(d_tan, d_tan, device=self.dev)
        self.triu_r, self.triu_c = triu_r, triu_c
        self.triu_flat = (triu_r * d_tan + triu_c).contiguous()
        self.triu_diag_idx = torch.nonzero(triu_r == triu_c, as_tuple=False).squeeze(1)
        self.sum_tt_k = torch.zeros((K, self.triu_flat.numel()), device=self.dev, dtype=torch.float32)
        self.sum_tu = torch.zeros((K, d_tan, d_out), device=self.dev, dtype=torch.float32)
        self._buf_steps = 0

        self._cov_buf_x: list[torch.Tensor] = []
        self._cov_buf_u: list[torch.Tensor] = []
        self._cov_buf_idx: list[torch.Tensor] = []
        self._cov_buf_w: list[torch.Tensor] = []
        self._cov_buf_toks = 0

        self.W_tan_lin_bf: torch.Tensor | None = None
        self.mu_tan_bf: torch.Tensor | None = None
        self.J_tan_bf: torch.Tensor | None = None
        self.a_tan: float = 0.0

    @torch.no_grad()
    def _unpack_tt(self, cs: int, ce: int) -> torch.Tensor:
        tt_c = torch.empty((ce - cs, self.d_tan, self.d_tan), device=self.dev, dtype=torch.float32)
        tt_c[:, self.triu_r, self.triu_c] = self.sum_tt_k[cs:ce]
        tt_c[:, self.triu_c, self.triu_r] = self.sum_tt_k[cs:ce]
        return tt_c

    @torch.no_grad()
    def _flush_cov_buf(self):
        if self._cov_buf_x:
            _flush_cov_grouped(
                self.sum_tt_k,
                self.sum_tu,
                (self._cov_buf_x, self._cov_buf_u, self._cov_buf_idx, self._cov_buf_w),
                self.K,
                self.d_tan,
                self.dev,
                triu_flat=self.triu_flat,
            )
            self._cov_buf_toks = 0

    def _flush(self):
        if self._buf_steps > 0:
            self.cnt.add_(self.cnt_buf.double()); self.cnt_buf.zero_()
            self.sum_u.add_(self.sum_u_buf.double()); self.sum_u_buf.zero_()
            self.sum_tan.add_(self.sum_tan_buf.double()); self.sum_tan_buf.zero_()
            self._buf_steps = 0
        self._flush_cov_buf()

    @torch.no_grad()
    def observe(
        self,
        top_w: torch.Tensor,
        top_idx: torch.Tensor,
        u_bf: torch.Tensor,
        u_out_bf: torch.Tensor,
        x_tan_bf: torch.Tensor,
        obs_cov: bool = True,
    ) -> None:
        N = top_w.shape[0]
        W_k = torch.zeros((N, self.K), device=self.dev, dtype=torch.bfloat16)
        W_k.scatter_(1, top_idx, top_w.bfloat16())

        cnt_step = W_k.sum(dim=0, dtype=torch.float32)
        self.cnt_buf.add_(cnt_step)
        self.sum_u_buf.add_((W_k.T @ u_bf).float())
        tan_step = (W_k.T @ x_tan_bf).float()
        self.sum_tan_buf.add_(tan_step)

        if obs_cov:
            self.cnt_cov.add_(cnt_step.double())
            self.sum_u_out_cov.add_((W_k.T @ u_out_bf).double())
            self.sum_tan_cov.add_(tan_step.double())
            self._cov_buf_x.append(x_tan_bf)
            self._cov_buf_u.append(u_out_bf)
            self._cov_buf_idx.append(top_idx)
            self._cov_buf_w.append(top_w)
            self._cov_buf_toks += N
            if len(self._cov_buf_x) >= 2 or self._cov_buf_toks >= 40000:
                self._flush_cov_buf()

        self._buf_steps += 1
        if self._buf_steps >= 50:
            self._flush()

    @staticmethod
    def _kl_loss_and_grad(
        W_cur: torch.Tensor,
        mu_c: torch.Tensor,
        reg_c: torch.Tensor,
        U_bf: torch.Tensor,
        log_pi: torch.Tensor,
        need_grad: bool,
    ):
        logits = (W_cur.bfloat16() @ U_bf.T).float() + log_pi.unsqueeze(0)
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        kl = lse.squeeze(1) - (W_cur * mu_c).sum(dim=-1) + 0.5 * (reg_c * W_cur.square()).sum(dim=-1)
        if not need_grad:
            return kl, None
        logits.sub_(lse).exp_()
        return kl, (logits.bfloat16() @ U_bf).float() - mu_c + reg_c * W_cur

    @torch.no_grad()
    def _solve_kl_pos(
        self,
        mu_k: torch.Tensor,
        cnt_f: torch.Tensor,
        l2_base: float = 1e-4,
        n_iters: int = 30,
        m_hist: int = 8,
        k_chunk: int = 128,
    ) -> torch.Tensor:
        U_bf, log_pi, inv_H0 = self.basis.U_c_bf, self.basis.log_pi_f, self.basis.inv_H0
        reg_all = (l2_base + 0.05 / cnt_f.float()).unsqueeze(1)
        W_out = torch.empty((self.K, self.d_u), device=self.dev, dtype=torch.float32)

        for cs in range(0, self.K, k_chunk):
            ce = min(self.K, cs + k_chunk)
            mu_c, reg_c = mu_k[cs:ce], reg_all[cs:ce]
            W = torch.zeros((ce - cs, self.d_u), device=self.dev, dtype=torch.float32)
            hist: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

            kl, G = self._kl_loss_and_grad(W, mu_c, reg_c, U_bf, log_pi, need_grad=True)
            W_prev = G_prev = None

            for _ in range(n_iters):
                if W_prev is not None:
                    s_k, y_k = W - W_prev, G - G_prev
                    sy = (s_k * y_k).sum(dim=-1)
                    rho = torch.where(sy > 1e-10 * s_k.norm(dim=-1) * y_k.norm(dim=-1), 1.0 / sy.clamp(min=1e-12), 0.0)
                    hist.append((s_k, y_k, rho))
                    if len(hist) > m_hist:
                        hist.pop(0)

                q = G.clone()
                a_list = []
                for s_i, y_i, rho_i in reversed(hist):
                    a_i = rho_i * (s_i * q).sum(dim=-1)
                    a_list.append(a_i)
                    q = q - a_i.unsqueeze(1) * y_i
                r = q @ inv_H0
                for (s_i, y_i, rho_i), a_i in zip(hist, reversed(a_list)):
                    b_i = rho_i * (y_i * r).sum(dim=-1)
                    r = r + (a_i - b_i).unsqueeze(1) * s_i
                d = -r

                gd = (G * d).sum(dim=-1)
                bad = gd >= 0.0
                d_fb = -(G @ inv_H0)
                d = torch.where(bad.unsqueeze(1), d_fb, d)
                gd = torch.where(bad, (G * d_fb).sum(dim=-1), gd)

                cand = W + d
                kl_c, _ = self._kl_loss_and_grad(cand, mu_c, reg_c, U_bf, log_pi, need_grad=False)
                accepted = kl_c <= kl + 1e-4 * gd
                W_next = torch.where(accepted.unsqueeze(1), cand, W)
                kl_next = torch.where(accepted, kl_c, kl)

                if not accepted.all():
                    alpha = 0.5
                    for _ in range(6):
                        cand = W + alpha * d
                        kl_c, _ = self._kl_loss_and_grad(cand, mu_c, reg_c, U_bf, log_pi, need_grad=False)
                        ok = (~accepted) & (kl_c <= kl + 1e-4 * alpha * gd)
                        W_next = torch.where(ok.unsqueeze(1), cand, W_next)
                        kl_next = torch.where(ok, kl_c, kl_next)
                        accepted = accepted | ok
                        alpha *= 0.5
                    better = (~accepted) & (kl_c < kl_next)
                    W_next = torch.where(better.unsqueeze(1), cand, W_next)
                    kl_next = torch.where(better, kl_c, kl_next)

                W_prev, G_prev = W, G
                W, kl = W_next, kl_next
                _, G = self._kl_loss_and_grad(W, mu_c, reg_c, U_bf, log_pi, need_grad=True)

            W_out[cs:ce] = W

        return W_out

    @staticmethod
    @torch.no_grad()
    def _tan_delta_with(
        J_bf: torch.Tensor,
        mu_tan_bf: torch.Tensor,
        w_m: torch.Tensor,
        idx_m: torch.Tensor,
        x_tan: torch.Tensor,
        chunk: int = 1024,
    ) -> torch.Tensor:
        if x_tan.is_cuda and HAS_TRITON and x_tan.shape[0] >= 128:
            return grouped_jac_delta(J_bf, mu_tan_bf, w_m, idx_m, x_tan)
        B_s = x_tan.shape[0]
        d_o = J_bf.shape[-1]
        out = torch.empty((B_s, d_o), device=x_tan.device, dtype=torch.float32)
        for s in range(0, B_s, chunk):
            e = min(B_s, s + chunk)
            ix = idx_m[s:e]
            dx = (x_tan[s:e].unsqueeze(1) - mu_tan_bf[ix].float()).bfloat16()
            b_c, M_s, d_t = dx.shape
            J_sel = J_bf[ix].reshape(b_c * M_s, d_t, d_o)
            dj = torch.bmm(dx.reshape(b_c * M_s, 1, d_t), J_sel).reshape(b_c, M_s, d_o).float()
            out[s:e] = (w_m[s:e].unsqueeze(2) * dj).sum(dim=1)
        return out

    @torch.no_grad()
    def solve(
        self,
        cal_w: torch.Tensor,
        cal_idx: torch.Tensor,
        cal_tan: torch.Tensor,
        cal_y: torch.Tensor,
        glob_u2_mean: torch.Tensor,
        S_uu: torch.Tensor,
    ):
        self._flush()
        N_tot = self.cnt.sum().clamp(min=1.0)
        cnt_f = self.cnt.clamp(min=1.0)
        mu_0 = self.sum_u.sum(dim=0) / N_tot
        v_0 = (glob_u2_mean.double() - mu_0.square()).clamp(min=1e-4)

        mu_raw = self.sum_u / cnt_f.unsqueeze(1)
        tr_between = float(((self.cnt / N_tot).unsqueeze(1) * (mu_raw - mu_0.unsqueeze(0)).square()).sum().item())
        kappa_mu = max(1.0, float(v_0.sum().item()) / max(1e-6, tr_between))
        alpha_mu = (self.cnt / (self.cnt + kappa_mu)).unsqueeze(1)
        mu_k_f = (mu_0.unsqueeze(0) + alpha_mu * (mu_raw - mu_0.unsqueeze(0))).float().contiguous()

        N_cov = self.cnt_cov.sum().clamp(min=1.0)
        cnt_cov_f = self.cnt_cov.clamp(min=1.0)
        Q_out_d = self.Q_out_f.double()
        S_out0 = Q_out_d.T @ S_uu @ Q_out_d
        S_out0 = 0.5 * (S_out0 + S_out0.T)
        tr_out = max(1e-6, float(torch.trace(S_out0).item()) / float(self.d_out))
        L_out0_f = torch.linalg.inv(S_out0 + 0.05 * tr_out * torch.eye(self.d_out, device=self.dev, dtype=torch.float64)).float()

        mu_out_cov = (self.sum_u_out_cov / cnt_cov_f.unsqueeze(1)).float()
        mu_tan = (self.sum_tan / cnt_f.unsqueeze(1)).float()
        mu_tan_cov = (self.sum_tan_cov / cnt_cov_f.unsqueeze(1)).float()

        lam_c = (2.0 * kappa_mu / (self.cnt_cov + 2.0 * kappa_mu)).view(self.K, 1, 1).float()
        one_m_lam = 1.0 - lam_c
        w_cov = (self.cnt_cov / N_cov).float().view(self.K, 1, 1)

        cnt_cov_f32 = cnt_cov_f.float()
        S_tt0_f = torch.zeros((self.d_tan, self.d_tan), device=self.dev, dtype=torch.float32)
        for cs in range(0, self.K, 64):
            ce = min(self.K, cs + 64)
            inv_c = cnt_cov_f32[cs:ce].view(-1, 1, 1)
            mt_c = mu_tan_cov[cs:ce]
            tt_c = self._unpack_tt(cs, ce)
            tt_c.div_(inv_c).sub_(mt_c.unsqueeze(2) * mt_c.unsqueeze(1))
            tt_c.copy_(0.5 * (tt_c + tt_c.transpose(1, 2)))
            self.sum_tt_k[cs:ce] = tt_c[:, self.triu_r, self.triu_c]
            S_tt0_f.add_((tt_c * w_cov[cs:ce]).sum(dim=0))
        S_tt0_f = 0.5 * (S_tt0_f + S_tt0_f.T)
        S_tt0_triu = S_tt0_f[self.triu_r, self.triu_c].unsqueeze(0)
        del S_tt0_f
        for cs in range(0, self.K, 64):
            ce = min(self.K, cs + 64)
            lc = lam_c[cs:ce].squeeze(-1)
            self.sum_tt_k[cs:ce].mul_(1.0 - lc).add_(lc * S_tt0_triu)
        del S_tt0_triu

        self.sum_tu.div_(cnt_cov_f.float().view(self.K, 1, 1))
        self.sum_tu.sub_(mu_tan_cov.unsqueeze(2) * mu_out_cov.unsqueeze(1))
        S_tu0 = torch.zeros((self.d_tan, self.d_out), device=self.dev, dtype=torch.float32)
        for cs in range(0, self.K, 128):
            ce = min(self.K, cs + 128)
            S_tu0.add_((self.sum_tu[cs:ce] * w_cov[cs:ce]).sum(dim=0))
        self.sum_tu.mul_(one_m_lam).add_(lam_c * S_tu0.unsqueeze(0))
        S_tu_k_f = self.sum_tu
        del S_tu0, w_cov

        self.mu_tan_bf = mu_tan.bfloat16().contiguous()
        del self.cnt_buf, self.cnt, self.cnt_cov
        del self.sum_u_buf, self.sum_u, self.sum_u_out_cov
        del self.sum_tan_buf, self.sum_tan, self.sum_tan_cov
        del self.sum_tu
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        W_pos_raw = self._solve_kl_pos(mu_k_f, cnt_f)

        N_cal = cal_y.shape[0]
        U_bf, U_out_bf, log_pi = self.basis.U_c_bf, self.U_out_bf, self.basis.log_pi_f

        h_pos_cal = torch.empty((N_cal, self.d_u), device=self.dev, dtype=torch.bfloat16)
        for s in range(0, N_cal, 2048):
            e = min(N_cal, s + 2048)
            h_pos_cal[s:e] = (cal_w[s:e].unsqueeze(2) * W_pos_raw[cal_idx[s:e]]).sum(dim=1).bfloat16()
        base_fn_pi = lambda s, e: log_pi.unsqueeze(0).repeat(e - s, 1)
        base_fn_1 = lambda s, e: log_pi.unsqueeze(0)

        eval_pos = partial(
            _fast_1feat_eval, H0_cal=h_pos_cal, U0_bf=U_bf,
            base_fn=base_fn_1, cal_y=cal_y, N_cal=N_cal, dev=self.dev, chunk=2048,
        )
        w_pos_s, ce_pos = _newton_calib_features(eval_pos, 1, self.dev, w_init=[1.0], nonneg=[True], steps=8)
        print(f"  [{'ArcKvarsPos':<18}] K={self.K} kap={kappa_mu:.1f} a={float(w_pos_s[0].item()):.3f} | calib_sub CE: {ce_pos:.4f} (V-free)")

        S_tuL_k = torch.matmul(S_tu_k_f, L_out0_f)
        del S_tu_k_f, L_out0_f
        tr_loc = self.sum_tt_k[:, self.triu_diag_idx].clamp(min=0.0).mean(dim=-1).clamp(min=1e-6)

        def _solve_j_for_ridge(
            base_r: float, cnt_r: float, S_tuL_k: torch.Tensor
        ) -> torch.Tensor:
            dr = ((base_r + cnt_r * float(self.d_tan) / cnt_cov_f32) * tr_loc).view(self.K, 1)
            J_out = torch.empty_like(S_tuL_k, dtype=torch.bfloat16)
            for cs in range(0, self.K, 64):
                ce = min(self.K, cs + 64)
                A_c = self._unpack_tt(cs, ce)
                A_c.diagonal(dim1=-2, dim2=-1).add_(dr[cs:ce])
                J_out[cs:ce] = torch.linalg.solve(A_c, S_tuL_k[cs:ce]).bfloat16()
            return J_out.contiguous()

        def _tan_eval_fn(J_bf: torch.Tensor, n_eval: int):
            h_tan_c = self._tan_delta_with(J_bf, self.mu_tan_bf, cal_w[:n_eval], cal_idx[:n_eval], cal_tan[:n_eval]).bfloat16()
            return partial(
                _fast_nfeat_eval, H_cals=[h_pos_cal[:n_eval], h_tan_c], U_bf=[U_bf, U_out_bf],
                base_fn=base_fn_pi, cal_y=cal_y, N_cal=n_eval, dev=self.dev, chunk=512,
                base_bias=log_pi, base_U=U_bf,
            )

        N_sub = min(N_cal, 4096)
        best_ce, best_r, best_J, best_w = 1e9, (0.02, 0.5), None, [float(w_pos_s[0].item()), 0.5]
        for cand_r in ((0.001, 0.08), (0.005, 0.25), (0.02, 0.5), (0.08, 1.5), (0.25, 3.0), (0.8, 6.0)):
            J_cand = _solve_j_for_ridge(cand_r[0], cand_r[1], S_tuL_k)
            w_cand, ce_cand = _newton_calib_features(
                _tan_eval_fn(J_cand, N_sub), 2, self.dev, w_init=[float(w_pos_s[0].item()), 0.5], nonneg=[True, True], steps=8
            )
            if ce_cand < best_ce:
                best_ce, best_r, best_J = ce_cand, cand_r, J_cand
                best_w = [float(w_cand[0].item()), float(w_cand[1].item())]
            else:
                del J_cand

        del S_tuL_k, self.sum_tt_k
        self.triu_r = self.triu_c = self.triu_flat = self.triu_diag_idx = None
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        self.J_tan_bf = best_J.contiguous()
        w_tan_s, ce_tan = _newton_calib_features(
            _tan_eval_fn(self.J_tan_bf, N_cal), 2, self.dev, w_init=best_w, nonneg=[True, True], steps=8
        )
        a_l, a_t = float(w_tan_s[0].item()), float(w_tan_s[1].item())
        self.a_tan = a_t
        self.W_tan_lin_bf = (a_l * W_pos_raw).bfloat16().contiguous()
        del h_pos_cal, self.U_out_bf
        self.U_out_bf = None
        print(
            f"  [{'ArcKvarsTan':<18}] d_tan={self.d_tan} d_out={self.d_out} ridge={best_r} "
            f"a=[lin={a_l:.3f}, tan={a_t:.3f}] | calib_sub CE: {ce_tan:.4f} ({self.size_mb_tan():.2f}MB, V-free)"
        )

    @torch.no_grad()
    def hidden_tan(self, w_m: torch.Tensor, idx_m: torch.Tensor, x_tan: torch.Tensor) -> torch.Tensor:
        if self.W_tan_lin_bf.is_cuda and HAS_TRITON and idx_m.shape[0] >= 64:
            h = weighted_gather_sum(self.W_tan_lin_bf, w_m, idx_m)
        else:
            h = (w_m.unsqueeze(2) * self.W_tan_lin_bf[idx_m].float()).sum(dim=1)
        if self.a_tan != 0.0:
            h.add_(self.a_tan * (self._tan_delta_with(self.J_tan_bf, self.mu_tan_bf, w_m, idx_m, x_tan) @ self.Q_out_f.T))
        return h

    def size_mb_tan(self) -> float:
        return (self.W_tan_lin_bf.numel() + self.mu_tan_bf.numel() + self.J_tan_bf.numel()) * 2 / 1e6 + (self.Q_out_f.numel() * 4) / 1e6


class _OASRidgeAccum:
    """Online float32-buffered / float64-accumulated second moments for OAS whitened ridge."""

    def __init__(self, d_in: int, d_out: int, dev: torch.device, track_y_mean: bool = False):
        self.N_obs = 0
        self._steps = 0
        self.sum_x_buf = torch.zeros((d_in,), device=dev, dtype=torch.float32)
        self.sum_x = torch.zeros((d_in,), device=dev, dtype=torch.float64)
        self.XX_buf = torch.zeros((d_in, d_in), device=dev, dtype=torch.float32)
        self.XX = torch.zeros((d_in, d_in), device=dev, dtype=torch.float64)
        self.XY_buf = torch.zeros((d_in, d_out), device=dev, dtype=torch.float32)
        self.XY = torch.zeros((d_in, d_out), device=dev, dtype=torch.float64)
        self.sum_y_buf = torch.zeros((d_out,), device=dev, dtype=torch.float32) if track_y_mean else None
        self.sum_y = torch.zeros((d_out,), device=dev, dtype=torch.float64) if track_y_mean else None

    def _flush(self):
        if self._steps > 0:
            self.sum_x.add_(self.sum_x_buf.double()); self.sum_x_buf.zero_()
            if self.sum_y is not None:
                self.sum_y.add_(self.sum_y_buf.double()); self.sum_y_buf.zero_()
            self.XX.add_(self.XX_buf.double()); self.XX_buf.zero_()
            self.XY.add_(self.XY_buf.double()); self.XY_buf.zero_()
            self._steps = 0

    @torch.no_grad()
    def observe(self, x_bf: torch.Tensor, y_bf: torch.Tensor):
        self.N_obs += x_bf.shape[0]
        self.sum_x_buf.add_(x_bf.sum(dim=0, dtype=torch.float32))
        if self.sum_y_buf is not None:
            self.sum_y_buf.add_(y_bf.sum(dim=0, dtype=torch.float32))
        self.XX_buf.add_((x_bf.T @ x_bf).float())
        self.XY_buf.add_((x_bf.T @ y_bf).float())
        self._steps += 1
        if self._steps >= 50:
            self._flush()

    @torch.no_grad()
    def whiten(self, Q_y: torch.Tensor, mu_y: torch.Tensor | None = None):
        self._flush()
        N_tot = float(max(1, self.N_obs))
        mu_x = self.sum_x / N_tot
        if mu_y is None:
            mu_y = self.sum_y / N_tot
        S_xx = self.XX / N_tot - mu_x.unsqueeze(1) @ mu_x.unsqueeze(0)
        S_xx = 0.5 * (S_xx + S_xx.T)
        S_xy = self.XY / N_tot - mu_x.unsqueeze(1) @ mu_y.unsqueeze(0)
        rho_x = _oas_rho(S_xx, N_tot)
        lam_x, Q_x = torch.linalg.eigh(S_xx)
        lam_x = lam_x.clamp(min=0.0)
        tr_x = max(1e-8, float(lam_x.mean().item()))
        inv_x = (1.0 / ((1.0 - rho_x) * lam_x + rho_x * tr_x).clamp(min=1e-10)).float()
        return mu_x.float(), Q_x.float() * inv_x.unsqueeze(0), (Q_x.T @ S_xy @ Q_y).float(), rho_x


class _GlobalRidgeHead:
    """Analytic OAS whitened ridge solver + 1D convex Newton calibration."""

    def __init__(self, d_in: int, d_u: int, dev: torch.device):
        self.d_in, self.d_u, self.dev = d_in, d_u, dev
        self._acc: _OASRidgeAccum | None = _OASRidgeAccum(d_in, d_u, dev, track_y_mean=False)
        self.M_bf: torch.Tensor | None = None
        self.mu_x_f: torch.Tensor | None = None

    @torch.no_grad()
    def observe(self, x_bf: torch.Tensor, u_bf: torch.Tensor):
        self._acc.observe(x_bf, u_bf)

    @torch.no_grad()
    def solve(
        self,
        name: str,
        mu_u: torch.Tensor,
        Q_u: torch.Tensor,
        lam_u: torch.Tensor,
        tr_u: float,
        cal_x: torch.Tensor,
        cal_y: torch.Tensor,
        U_bf: torch.Tensor,
        log_pi: torch.Tensor,
    ):
        mu_x_f, QX_inv, Z_xu, rho_x = self._acc.whiten(Q_u, mu_y=mu_u)
        Q_u_fT = Q_u.float().T
        N_cal = cal_y.shape[0]
        N_sub = min(N_cal, 6144)

        base_fn_pi = lambda s, e: log_pi.unsqueeze(0)
        best_ce, best_u, best_M, best_a = 1e9, 0.5, None, 0.25
        cal_x_sub = cal_x[:N_sub] - mu_x_f.unsqueeze(0)
        for u_mult in (0.15, 0.50, 1.25, 2.50, 5.00, 10.0, 25.0, 50.0):
            inv_u = (1.0 / (lam_u + u_mult * tr_u).clamp(min=1e-10)).float()
            M_cand = (QX_inv @ (Z_xu * inv_u.unsqueeze(0))) @ Q_u_fT
            eval_c = partial(
                _fast_1feat_eval, H0_cal=(cal_x_sub @ M_cand).bfloat16(), U0_bf=U_bf,
                base_fn=base_fn_pi, cal_y=cal_y, N_cal=N_sub, dev=self.dev, chunk=2048,
            )
            w_c, ce_c = _newton_calib_features(eval_c, 1, self.dev, w_init=[0.25], nonneg=[True], steps=8)
            if ce_c < best_ce:
                best_ce, best_u, best_M, best_a = ce_c, u_mult, M_cand, float(w_c[0].item())

        h_cal = ((cal_x - mu_x_f.unsqueeze(0)) @ best_M).bfloat16()
        eval_f = partial(
            _fast_1feat_eval, H0_cal=h_cal, U0_bf=U_bf,
            base_fn=base_fn_pi, cal_y=cal_y, N_cal=N_cal, dev=self.dev, chunk=2048,
        )
        w_s, ce_s = _newton_calib_features(eval_f, 1, self.dev, w_init=[best_a], nonneg=[True], steps=8)
        self.M_bf = (float(w_s[0].item()) * best_M).bfloat16().contiguous()
        self.mu_x_f = mu_x_f
        print(f"  [{name:<18}] oas_x={rho_x:.4f} u_reg={best_u:.2f} a={float(w_s[0].item()):.3f} | calib_sub CE: {ce_s:.4f} ({self.size_mb():.2f}MB, V-free)")
        self._acc = None

    @torch.no_grad()
    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.bfloat16:
            return ((x - self.mu_x_f.bfloat16().unsqueeze(0)) @ self.M_bf).float()
        return ((x - self.mu_x_f.unsqueeze(0)).bfloat16() @ self.M_bf).float()

    def size_mb(self) -> float:
        return (self.M_bf.numel() * 2) / 1e6


# ---------------------------------------------------------------------------
# Multi-Role Arc-Length Trajectory Views & Role-Specialized Cone Suite
# ---------------------------------------------------------------------------

def _surprisal_beta(tok_ids: torch.Tensor, uni_p: torch.Tensor) -> torch.Tensor:
    lp = -torch.log(uni_p.clamp(min=1e-9))
    return (lp[tok_ids] / (2.0 * (uni_p * lp).sum())).clamp(min=0.0, max=1.0)


@torch.no_grad()
def _arc_ema_with_raw(
    e_seq: torch.Tensor,
    ds: torch.Tensor,
    scales: tuple[float, ...],
    D_mat: torch.Tensor | None = None,
    mask_le: torch.Tensor | None = None,
    W_buf: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    B, T, D = e_seq.shape
    dev = e_seq.device
    alphas = [1.0 / float(l) for l in scales]
    states: list[torch.Tensor] = []
    raw_last = torch.empty((B, len(scales), D), device=dev, dtype=torch.float32)

    if e_seq.is_cuda and HAS_TRITON and T > 0:
        states, raw_last = arc_ema_inclusive_fast(e_seq, ds, scales)
        return states, _shift_zeros(states[0], 1), raw_last

    if T <= 512:
        if D_mat is None:
            s = torch.cumsum(ds, dim=1)
            D_mat = (s.unsqueeze(2) - s.unsqueeze(1)).clamp(min=0.0)
        if mask_le is None:
            mask_le = torch.tril(torch.ones((T, T), device=dev, dtype=torch.bool), diagonal=0)
        if W_buf is None:
            W_buf = torch.empty_like(D_mat)
        e_bf = e_seq.bfloat16()
        for m_i, a in enumerate(alphas):
            gamma = torch.exp(-a * ds)
            torch.mul(D_mat, -a, out=W_buf)
            W_buf.masked_fill_(~mask_le.unsqueeze(0), -1e9)
            W_buf.exp_()
            W_buf.mul_((1.0 - gamma).unsqueeze(1))
            h_raw = torch.bmm(W_buf.bfloat16(), e_bf).float()
            raw_last[:, m_i] = h_raw[:, -1]
            states.append(F.normalize(h_raw, dim=-1))
    else:
        for m_i, a in enumerate(alphas):
            gamma = torch.exp(-a * ds)
            one_m_g = 1.0 - gamma
            h_buf = torch.empty_like(e_seq)
            h_cur = torch.zeros((B, D), device=dev, dtype=torch.float32)
            for t in range(T):
                h_cur = gamma[:, t : t + 1] * h_cur + one_m_g[:, t : t + 1] * e_seq[:, t]
                h_buf[:, t] = h_cur
            raw_last[:, m_i] = h_cur
            states.append(F.normalize(h_buf, dim=-1))

    return states, _shift_zeros(states[0], 1), raw_last


def _build_views_from_states(
    e_0: torch.Tensor,
    v_0: torch.Tensor,
    u_0: torch.Tensor,
    h0_prev: torch.Tensor,
    h_list: list[torch.Tensor],
    hs0_prev: torch.Tensor,
    hs_list: list[torch.Tensor],
    s_arc: torch.Tensor,
    ds_v: torch.Tensor,
    ds_geo_v: torch.Tensor,
    ds_ema_v: torch.Tensor,
) -> dict[str, torch.Tensor]:
    h_0, h_1, h_2, h_3 = h_list
    hs_0, hs_1, hs_2 = hs_list

    T_0 = F.normalize(e_0 - h0_prev, dim=-1)
    T_1 = F.normalize(h_0 - h_1, dim=-1)
    T_2 = F.normalize(h_1 - h_2, dim=-1)
    N_1_raw = T_0 - (T_0 * T_1).sum(dim=-1, keepdim=True) * T_1
    N_2_raw = T_1 - (T_1 * T_2).sum(dim=-1, keepdim=True) * T_2
    N_1 = N_1_raw / N_1_raw.norm(dim=-1, keepdim=True).clamp(min=0.15)
    N_2 = N_2_raw / N_2_raw.norm(dim=-1, keepdim=True).clamp(min=0.15)

    B_pt = _bind_norm(h_1, T_0, 1)
    B_tn = _bind_norm(T_1, N_1, 1)
    B_et = _bind_norm(e_0, T_1, 2)

    Ts_0 = F.normalize(u_0 - hs0_prev, dim=-1)
    Ts_1 = F.normalize(hs_0 - hs_1, dim=-1)
    Bs_pt = _bind_norm(hs_1, Ts_0, 1)

    k1 = N_1_raw.norm(dim=-1)
    k2 = N_2_raw.norm(dim=-1)
    g_arc = torch.stack([
        torch.tanh(0.5 * torch.log(ds_v.clamp(min=1e-3))),
        torch.tanh(torch.log(ds_geo_v.clamp(min=1e-3))),
        torch.tanh(0.5 * (ds_v - 1.0)),
        torch.tanh(0.5 * torch.log((ds_v / ds_geo_v.clamp(min=1e-4)).clamp(min=1e-3))),
        torch.tanh(0.5 * torch.log(ds_ema_v.clamp(min=1e-3))),
        torch.tanh(torch.log((ds_v / ds_ema_v.clamp(min=1e-3)).clamp(min=1e-3))),
        (e_0 * h0_prev).sum(dim=-1),
        (e_0 * h_1).sum(dim=-1),
        (e_0 * h_2).sum(dim=-1),
        (T_0 * T_1).sum(dim=-1),
        (T_1 * T_2).sum(dim=-1),
        k1.clamp(max=1.5) - 0.7,
        k2.clamp(max=1.5) - 0.7,
        (u_0 * hs0_prev).sum(dim=-1),
        (Ts_0 * Ts_1).sum(dim=-1),
        torch.tanh(0.5 * torch.log((ds_v * k1.clamp(min=0.05)).clamp(min=1e-3))),
    ], dim=-1) * 0.25

    return {
        "e_0": e_0, "v_0": v_0, "u_0": u_0, "s_arc": s_arc, "g_arc": g_arc,
        "h0_prev": h0_prev, "h_0": h_0, "h_1": h_1, "h_2": h_2, "h_3": h_3,
        "T_0": T_0, "T_1": T_1, "T_2": T_2, "N_1": N_1, "N_2": N_2,
        "B_pt": B_pt, "B_tn": B_tn, "B_et": B_et,
        "hs0_prev": hs0_prev, "hs_0": hs_0, "hs_1": hs_1, "hs_2": hs_2,
        "Ts_0": Ts_0, "Ts_1": Ts_1, "Bs_pt": Bs_pt,
    }


@torch.no_grad()
def _arc_ds_base(e_0_full: torch.Tensor, vx: torch.Tensor, uni_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = e_0_full.shape
    dev = e_0_full.device
    de = e_0_full[:, 1:] - e_0_full[:, :-1]
    ds_geo = torch.cat(
        [torch.ones((B, 1), device=dev, dtype=torch.float32), de.norm(dim=-1) / math.sqrt(2.0)],
        dim=1,
    ).clamp(min=1e-4)
    beta = _surprisal_beta(vx, uni_p).clamp(min=0.05)
    ds_raw = (ds_geo * beta).clamp(min=1e-4)
    return torch.cat([beta[:, :1].clamp(min=0.10), ds_raw[:, 1:]], dim=1), ds_geo


@torch.no_grad()
def _compute_arc_ds(e_0_full: torch.Tensor, vx: torch.Tensor, uni_p: torch.Tensor):
    B, T, _ = e_0_full.shape
    dev = e_0_full.device
    ds, ds_geo = _arc_ds_base(e_0_full, vx, uni_p)

    if ds.is_cuda and HAS_TRITON and T > 0:
        ds_ema_full, s_arc_1d = arc_ds_ema_fast(ds, alpha=0.4)
        return ds, ds_geo, ds_ema_full, s_arc_1d.unsqueeze(-1), None, None, None

    s_arc_full = torch.cumsum(ds, dim=1).unsqueeze(-1)
    D_mat = m_le = W_buf = None
    g_c = torch.exp(-0.4 * ds)
    if T <= 512:
        s_c = s_arc_full.squeeze(-1)
        D_mat = (s_c.unsqueeze(2) - s_c.unsqueeze(1)).clamp_(min=0.0)
        m_le = torch.tril(torch.ones((T, T), device=dev, dtype=torch.bool), diagonal=0)
        W_buf = torch.empty_like(D_mat)
        torch.mul(D_mat, -0.4, out=W_buf)
        W_buf.masked_fill_(~m_le.unsqueeze(0), -1e4).exp_()
        W_buf.mul_((1.0 - g_c).unsqueeze(1))
        ds_ema_full = torch.bmm(W_buf.bfloat16(), ds.unsqueeze(-1).bfloat16()).float().squeeze(-1)
    else:
        one_m_gc = 1.0 - g_c
        ds_ema_full = torch.empty_like(ds)
        d_cur = torch.zeros((B,), device=dev, dtype=torch.float32)
        for t in range(T):
            d_cur = g_c[:, t] * d_cur + one_m_gc[:, t] * ds[:, t]
            ds_ema_full[:, t] = d_cur
    return ds, ds_geo, ds_ema_full, s_arc_full, D_mat, m_le, W_buf


@torch.no_grad()
def _arc_states_full(m, vx: torch.Tensor, uni_p: torch.Tensor):
    e_0_full = m.E_base[vx]
    u_0_full = F.normalize(m.U_sem[vx].float(), dim=-1)
    ds, ds_geo, ds_ema_full, s_arc_full, D_mat, m_le, W_buf = _compute_arc_ds(e_0_full, vx, uni_p)
    h_list, h0_prev_full, h_raw_last = _arc_ema_with_raw(e_0_full, ds, ARC_SCALES, D_mat=D_mat, mask_le=m_le, W_buf=W_buf)
    hs_list, hs0_prev_full, hs_raw_last = _arc_ema_with_raw(u_0_full, ds, ARC_SCALES[:3], D_mat=D_mat, mask_le=m_le, W_buf=W_buf)
    del D_mat, m_le, W_buf
    return e_0_full, u_0_full, ds, ds_geo, ds_ema_full, s_arc_full, h_list, h0_prev_full, h_raw_last, hs_list, hs0_prev_full, hs_raw_last


@torch.no_grad()
def extract_multi_views(
    m,
    vx: torch.Tensor,
    uni_p: torch.Tensor,
    t_idx: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    e_0_full, u_0_full, ds, ds_geo, ds_ema_full, s_arc_full, h_list, h0_prev_full, _, hs_list, hs0_prev_full, _ = _arc_states_full(m, vx, uni_p)
    if t_idx is not None:
        return _build_views_from_states(
            e_0_full[:, t_idx],
            F.normalize(m.E_val_dmh[vx[:, t_idx]].float(), dim=-1),
            u_0_full[:, t_idx],
            h0_prev_full[:, t_idx],
            [h[:, t_idx] for h in h_list],
            hs0_prev_full[:, t_idx],
            [h[:, t_idx] for h in hs_list],
            s_arc_full[:, t_idx],
            ds[:, t_idx],
            ds_geo[:, t_idx],
            ds_ema_full[:, t_idx],
        )
    return _build_views_from_states(
        e_0_full,
        F.normalize(m.E_val_dmh[vx].float(), dim=-1),
        u_0_full,
        h0_prev_full,
        h_list,
        hs0_prev_full,
        hs_list,
        s_arc_full,
        ds,
        ds_geo,
        ds_ema_full,
    )


@torch.no_grad()
def arc_prefill_states(m, vx: torch.Tensor, uni_p: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e_0_full, u_0_full, ds, ds_geo, ds_ema_full, s_arc_full, h_list, h0_prev_full, h_raw_last, hs_list, hs0_prev_full, hs_raw_last = _arc_states_full(m, vx, uni_p)
    vf = _build_views_from_states(
        e_0_full[:, -1],
        F.normalize(m.E_val_dmh[vx[:, -1]].float(), dim=-1),
        u_0_full[:, -1],
        h0_prev_full[:, -1],
        [h[:, -1] for h in h_list],
        hs0_prev_full[:, -1],
        [h[:, -1] for h in hs_list],
        s_arc_full[:, -1],
        ds[:, -1],
        ds_geo[:, -1],
        ds_ema_full[:, -1],
    )
    return vf, h_raw_last, hs_raw_last, ds_ema_full[:, -1], s_arc_full[:, -1]


@torch.no_grad()
def arc_step_views(
    m,
    h_raw: torch.Tensor,
    hs_raw: torch.Tensor,
    ds_ema: torch.Tensor,
    s_arc: torch.Tensor,
    e_last: torch.Tensor,
    tok_new: torch.Tensor,
    beta_new: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = tok_new.device
    e_new = m.E_base[tok_new]
    u_new = F.normalize(m.U_sem[tok_new].float(), dim=-1)
    v_new = F.normalize(m.E_val_dmh[tok_new].float(), dim=-1)

    ds_geo = ((e_new - e_last).norm(dim=-1) / math.sqrt(2.0)).clamp(min=1e-4)
    ds = (ds_geo * beta_new.clamp(min=0.05)).clamp(min=1e-4)

    h0_prev = F.normalize(h_raw[:, 0], dim=-1)
    hs0_prev = F.normalize(hs_raw[:, 0], dim=-1)
    if h0_prev.shape[0] == 1 and e_new.shape[0] > 1:
        h0_prev = h0_prev.expand(e_new.shape[0], -1)
        hs0_prev = hs0_prev.expand(e_new.shape[0], -1)

    a_h = (1.0 / torch.tensor(ARC_SCALES, device=dev, dtype=torch.float32)).view(1, 4, 1)
    g_h = torch.exp(-a_h * ds.view(-1, 1, 1))
    h_raw_new = g_h * h_raw + (1.0 - g_h) * e_new.unsqueeze(1)
    h_list = [F.normalize(h_raw_new[:, i], dim=-1) for i in range(4)]

    g_hs = g_h[:, :3]
    hs_raw_new = g_hs * hs_raw + (1.0 - g_hs) * u_new.unsqueeze(1)
    hs_list = [F.normalize(hs_raw_new[:, i], dim=-1) for i in range(3)]

    g_d = torch.exp(-0.4 * ds)
    ds_ema_new = g_d * ds_ema + (1.0 - g_d) * ds
    s_arc_new = s_arc + ds.unsqueeze(-1)

    vf = _build_views_from_states(
        e_new, v_new, u_new, h0_prev, h_list, hs0_prev, hs_list, s_arc_new, ds, ds_geo, ds_ema_new
    )
    return vf, h_raw_new, hs_raw_new, ds_ema_new, s_arc_new


def _cone_end_cone_tan(vf: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    x_end = F.normalize(torch.cat([vf["e_0"], vf["v_0"]], dim=-1), dim=-1)
    return x_end, x_end


def _cone_class_cone_tan(vf: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    x_cone = F.normalize(torch.cat([vf["u_0"], vf["hs_0"], vf["Ts_0"], vf["g_arc"]], dim=-1), dim=-1)
    return x_cone, x_cone


def _cone_skip_cone_tan(vf: dict[str, torch.Tensor], B_skip: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if B_skip is None:
        B_skip = _bind_norm(vf["h_1"], vf["e_0"], 1)
    x_cone = F.normalize(torch.cat([vf["e_0"], vf["h_1"], vf["h_2"], B_skip, vf["g_arc"]], dim=-1), dim=-1)
    x_tan = F.normalize(torch.cat([vf["e_0"], vf["h_1"], B_skip, vf["g_arc"]], dim=-1), dim=-1)
    return x_cone, x_tan


def _cone_end_inputs(vf: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_end, x_tan = _cone_end_cone_tan(vf)
    return x_end, x_tan, x_end


def _cone_seq_inputs(vf: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B_tr = _bind_norm(vf["h0_prev"], vf["e_0"], 1)
    x_cone, x_tan = _seq_cone_tan(vf)
    end_v = F.normalize(torch.cat([vf["e_0"], vf["v_0"]], dim=-1), dim=-1)
    pos_v = F.normalize(torch.cat([vf["h_0"], vf["h_1"], vf["h_2"], vf["h_3"]], dim=-1), dim=-1)
    tan_v = F.normalize(torch.cat([vf["T_0"], vf["T_1"], vf["T_2"]], dim=-1), dim=-1)
    curv_v = F.normalize(torch.cat([vf["N_1"], vf["N_2"]], dim=-1), dim=-1)
    frm_v = F.normalize(torch.cat([B_tr, vf["B_pt"], vf["B_tn"], vf["B_et"]], dim=-1), dim=-1)
    x_lin = F.normalize(
        torch.cat([
            math.sqrt(0.28) * end_v, math.sqrt(0.24) * pos_v, math.sqrt(0.18) * tan_v,
            math.sqrt(0.10) * curv_v, math.sqrt(0.15) * frm_v, math.sqrt(0.05) * F.normalize(vf["g_arc"], dim=-1),
        ], dim=-1),
        dim=-1,
    )
    return x_cone, x_tan, x_lin


def _cone_class_inputs(vf: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B_cu = _bind_norm(vf["hs0_prev"], vf["u_0"], 1)
    B_ce = _bind_norm(vf["hs0_prev"], vf["e_0"], 1)
    x_cone, x_tan = _cone_class_cone_tan(vf)
    x_lin = F.normalize(
        torch.cat([
            math.sqrt(0.24) * vf["u_0"],
            math.sqrt(0.24) * F.normalize(torch.cat([vf["hs0_prev"], vf["hs_0"], vf["hs_1"], vf["hs_2"]], dim=-1), dim=-1),
            math.sqrt(0.23) * F.normalize(torch.cat([vf["Ts_0"], vf["Ts_1"]], dim=-1), dim=-1),
            math.sqrt(0.24) * F.normalize(torch.cat([vf["Bs_pt"], B_cu, B_ce], dim=-1), dim=-1),
            math.sqrt(0.05) * F.normalize(vf["g_arc"], dim=-1),
        ], dim=-1),
        dim=-1,
    )
    return x_cone, x_tan, x_lin


def _cone_skip_inputs(vf: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B_skip = _bind_norm(vf["h_1"], vf["e_0"], 1)
    B_skip2 = _bind_norm(vf["h_2"], vf["e_0"], 2)
    x_cone, x_tan = _cone_skip_cone_tan(vf, B_skip=B_skip)
    x_lin = F.normalize(
        torch.cat([
            math.sqrt(0.24) * F.normalize(torch.cat([vf["e_0"], vf["v_0"]], dim=-1), dim=-1),
            math.sqrt(0.24) * F.normalize(torch.cat([vf["h0_prev"], vf["h_1"], vf["h_2"]], dim=-1), dim=-1),
            math.sqrt(0.23) * F.normalize(torch.cat([vf["T_1"], vf["T_2"], vf["N_2"]], dim=-1), dim=-1),
            math.sqrt(0.24) * F.normalize(torch.cat([vf["B_pt"], vf["B_tn"], B_skip, B_skip2], dim=-1), dim=-1),
            math.sqrt(0.05) * F.normalize(vf["g_arc"], dim=-1),
        ], dim=-1),
        dim=-1,
    )
    return x_cone, x_tan, x_lin


def _fit_softmax_tau(sc_sub: torch.Tensor, lo: float, hi: float, n_iters: int, target_top1: float = 0.65) -> float:
    tv_sub = sc_sub.topk(4, dim=-1).values
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        if float(F.softmax(mid * tv_sub, dim=-1)[:, 0].mean().item()) < target_top1:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


class SpecializedConeHead:
    """V-free continuous sequence head (kvars Pos+Tan + Global OAS Ridge)."""

    def __init__(
        self,
        name: str,
        basis: VocabTargetBasis,
        input_fn,
        x_kv: torch.Tensor,
        d_tan: int,
        d_out: int,
        d_lin: int,
        d_nl: int,
        k_init: int,
        seed: int,
        collide_thresh: float | None = None,
        target_top1: float = 0.65,
        defer_bank: bool = False,
    ):
        self.name = name
        self.basis = basis
        self.input_fn = input_fn
        self.dev = basis.dev
        self.d_u = basis.d_u
        self.d_tan = d_tan
        self.d_out = d_out
        self.d_lin = d_lin
        self.d_nl = d_nl
        self.seed = seed

        g = torch.Generator(device=self.dev).manual_seed(seed)
        self.W_nl_bf = F.normalize(torch.randn((d_nl, d_lin), generator=g, device=self.dev), dim=-1).bfloat16().contiguous()
        self.nl_head = _GlobalRidgeHead(d_lin + d_nl, self.d_u, self.dev)

        d_x = float(x_kv.shape[-1])
        sub_len = float(x_kv.shape[0])
        c_thresh = (2.0 / d_x) if collide_thresh is None else float(collide_thresh)
        M_t, _, cw_t, af_t, _ = kvars_fit(
            x_kv, k_init=min(k_init, x_kv.shape[0] // 8), em_iters=1, auto_merge=True,
            collide_drop_thresh=c_thresh, use_rank1=True,
            rank1_shrink=d_x / math.log(max(2.0, sub_len)), robust_cap_q=0.9987,
        )
        K_k = M_t.shape[0]
        cnt_t = torch.bincount(af_t, minlength=K_k).float().clamp(min=1.0).unsqueeze(1)
        m_emp = torch.zeros_like(M_t); m_emp.index_add_(0, af_t, x_kv); m_emp = m_emp / cnt_t
        v_emp = torch.zeros_like(M_t); v_emp.index_add_(0, af_t, (x_kv - m_emp[af_t]).square()); v_emp = v_emp / cnt_t
        v_glob = x_kv.var(dim=0, unbiased=False).clamp(min=1e-4)
        lam_t = 32.0 / (cnt_t + 32.0)
        var_t = ((1.0 - lam_t) * v_emp + lam_t * v_glob.unsqueeze(0)).clamp(min=1e-4)
        prec_t = 1.0 / var_t

        self.lin_bf = (M_t * prec_t).bfloat16().contiguous()
        self.prec_bf = prec_t.bfloat16().contiguous()
        self.bias_f = (
            torch.log(cw_t.clamp(min=1e-12))
            - 0.5 * ((M_t.square() * prec_t).sum(dim=-1) + torch.log(var_t).sum(dim=-1))
        ).float().contiguous()

        if x_kv.shape[0] > 2048:
            tau_idx = torch.randperm(x_kv.shape[0], generator=g, device=self.dev)[:2048]
            sc_sub = self._raw_scores(x_kv[tau_idx])
        else:
            sc_sub = self._raw_scores(x_kv)
        self.tau = _fit_softmax_tau(sc_sub, 1e-4, 8.0, 16, target_top1=target_top1)
        del sc_sub, M_t, cw_t, af_t, cnt_t, m_emp, v_emp, v_glob, lam_t, var_t, prec_t
        self._bank_cfg = (K_k, basis, d_tan, d_out)
        self.bank = None if defer_bank else KvarsPosTanBank(K_k, basis, d_tan=d_tan, d_out=d_out)
        self.blend_w = (0.5, 0.5)

    def init_bank(self):
        if self.bank is None:
            K_k, basis, d_tan, d_out = self._bank_cfg
            self.bank = KvarsPosTanBank(K_k, basis, d_tan=d_tan, d_out=d_out)
            self._bank_cfg = None

    def _raw_scores(self, x_cone: torch.Tensor) -> torch.Tensor:
        xb = x_cone.bfloat16()
        x2b = xb.square()
        sc = (xb @ self.lin_bf.T).float()
        sc.add_(self.bias_f.unsqueeze(0))
        sc.add_((x2b @ self.prec_bf.T).float(), alpha=-0.5)
        return sc

    @torch.no_grad()
    def make_feats(
        self,
        vf: dict[str, torch.Tensor],
        as_bf16: bool = False,
        x_lin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x_cone, x_tan, x_lin_c = self.input_fn(vf) if x_lin is None else (*self.input_fn(vf)[:2], x_lin)
        phi = _relu_rff_phi(x_lin_c, self.W_nl_bf, as_bf16=as_bf16)
        tv, idx_k = torch.topk(self._raw_scores(x_cone), k=4, dim=-1)
        del x_cone
        w_k = F.softmax(self.tau * tv, dim=-1)
        return {"phi": phi, "x_tan": x_tan, "w_k": w_k, "idx_k": idx_k, "top1_sc": tv[:, 0]}

    @torch.no_grad()
    def solve(
        self,
        cal_vf: dict[str, torch.Tensor],
        cal_y: torch.Tensor,
        mu_u: torch.Tensor,
        Q_u: torch.Tensor,
        lam_u: torch.Tensor,
        tr_u: float,
        glob_u2_mean: torch.Tensor,
        S_uu: torch.Tensor,
    ):
        U_bf = self.basis.U_c_bf
        log_pi = self.basis.log_pi_f
        cal_f = self.make_feats(cal_vf)
        N_cal = cal_y.shape[0]

        self.nl_head.solve(f"{self.name}_NL", mu_u, Q_u, lam_u, tr_u, cal_f["phi"], cal_y, U_bf, log_pi)
        self.bank.solve(cal_f["w_k"], cal_f["idx_k"], cal_f["x_tan"], cal_y, glob_u2_mean, S_uu)

        h_nl_cal = self.nl_head.hidden(cal_f["phi"]).bfloat16()
        h_tan_cal = self.bank.hidden_tan(cal_f["w_k"], cal_f["idx_k"], cal_f["x_tan"]).bfloat16()
        base_fn_pi = lambda s, e: log_pi.unsqueeze(0).repeat(e - s, 1)
        eval_bl = partial(
            _fast_nfeat_eval, H_cals=[h_nl_cal, h_tan_cal], U_bf=[U_bf, U_bf],
            base_fn=base_fn_pi, cal_y=cal_y, N_cal=N_cal, dev=self.dev, chunk=512,
            base_bias=log_pi, base_U=U_bf,
        )
        w_bl, ce_bl = _newton_calib_features(eval_bl, 2, self.dev, w_init=[0.5, 0.7], nonneg=[True, True], steps=8)
        self.blend_w = (float(w_bl[0].item()), float(w_bl[1].item()))
        print(
            f"  [{self.name:<18}] w=[nl={self.blend_w[0]:.3f}, tan={self.blend_w[1]:.3f}] "
            f"| calib_sub CE: {ce_bl:.4f} ({self.size_mb():.2f}MB, V-free)"
        )
        del cal_f, h_nl_cal, h_tan_cal

    @torch.no_grad()
    def hidden_from_feats(self, feats: dict[str, torch.Tensor], s: int, e: int) -> torch.Tensor:
        w0, w1 = self.blend_w
        return w0 * self.nl_head.hidden(feats["phi"][s:e]) + w1 * self.bank.hidden_tan(
            feats["w_k"][s:e], feats["idx_k"][s:e], feats["x_tan"][s:e]
        )

    def size_mb(self) -> float:
        mb_cone = (self.lin_bf.numel() + self.prec_bf.numel()) * 2 / 1e6
        return mb_cone + self.nl_head.size_mb() + self.bank.size_mb_tan()

    def state_dict(self) -> dict:
        return {
            "name": self.name, "K": self.bank.K,
            "d_tan": self.d_tan, "d_out": self.d_out, "d_lin": self.d_lin, "d_nl": self.d_nl, "seed": self.seed,
            "tau": self.tau, "blend_w": self.blend_w,
            "lin_bf": self.lin_bf.cpu(), "prec_bf": self.prec_bf.cpu(), "bias_f": self.bias_f.cpu(),
            "W_nl_bf": self.W_nl_bf.cpu(),
            "nl_M_bf": self.nl_head.M_bf.cpu(), "nl_mu_x_f": self.nl_head.mu_x_f.cpu(),
            "W_tan_lin_bf": self.bank.W_tan_lin_bf.cpu(),
            "mu_tan_bf": self.bank.mu_tan_bf.cpu(), "J_tan_bf": self.bank.J_tan_bf.cpu(),
            "Q_out_f": self.bank.Q_out_f.cpu(), "a_tan": self.bank.a_tan,
        }

    @classmethod
    def from_state_dict(cls, basis: VocabTargetBasis, input_fn, sd: dict) -> "SpecializedConeHead":
        dev = basis.dev
        h = cls.__new__(cls)
        h.name = sd["name"]
        h.basis = basis
        h.input_fn = input_fn
        h.dev = dev
        h.d_u = basis.d_u
        h.d_tan = sd["d_tan"]
        h.d_out = sd["d_out"]
        h.d_lin = sd["d_lin"]
        h.d_nl = sd["d_nl"]
        h.seed = sd["seed"]
        h.tau = float(sd["tau"])
        h.blend_w = tuple(float(x) for x in sd["blend_w"])
        h.lin_bf = sd["lin_bf"].to(dev)
        h.prec_bf = sd["prec_bf"].to(dev)
        h.bias_f = sd["bias_f"].to(dev)
        h.W_nl_bf = sd["W_nl_bf"].to(dev)

        nl = _GlobalRidgeHead.__new__(_GlobalRidgeHead)
        nl.d_in, nl.d_u, nl.dev = h.d_lin + h.d_nl, h.d_u, dev
        nl.M_bf = sd["nl_M_bf"].to(dev)
        nl.mu_x_f = sd["nl_mu_x_f"].to(dev)
        h.nl_head = nl

        bank = KvarsPosTanBank.__new__(KvarsPosTanBank)
        bank.K, bank.basis, bank.d_u, bank.d_tan, bank.d_out, bank.dev = sd["K"], basis, h.d_u, h.d_tan, h.d_out, dev
        bank.W_tan_lin_bf = sd["W_tan_lin_bf"].to(dev)
        bank.mu_tan_bf = sd["mu_tan_bf"].to(dev)
        bank.J_tan_bf = sd["J_tan_bf"].to(dev)
        bank.Q_out_f = sd["Q_out_f"].to(dev)
        bank.a_tan = float(sd["a_tan"])
        bank.U_out_bf = None
        h.bank = bank
        return h


class ArcConeSuite:
    """4-head continuous arc-cone suite (Cone_End, Cone_Seq, Cone_Class, Cone_Skip) + AllCones logit blend."""

    NAMES = ("Cone_End", "Cone_Seq", "Cone_Class", "Cone_Skip")
    INPUT_FNS = {
        "Cone_End": _cone_end_inputs,
        "Cone_Seq": _cone_seq_inputs,
        "Cone_Class": _cone_class_inputs,
        "Cone_Skip": _cone_skip_inputs,
    }
    NOLIN_INPUT_FNS = {
        "Cone_End": _cone_end_cone_tan,
        "Cone_Seq": _seq_cone_tan,
        "Cone_Class": _cone_class_cone_tan,
        "Cone_Skip": _cone_skip_cone_tan,
    }

    def __init__(
        self,
        basis: VocabTargetBasis,
        kv_vf: dict[str, torch.Tensor] | None,
        seed: int = 42,
        basis_seed: int = 0,
        vocab_end_ev: torch.Tensor | None = None,
    ):
        self.basis = basis
        self.d_u = basis.d_u
        self.dev = basis.dev
        self.seed = seed
        self.basis_seed = basis_seed
        self.active_names: tuple[str, ...] = self.NAMES
        self.heads: dict[str, SpecializedConeHead] = {}
        self.all_w: tuple[float, ...] = tuple(1.0 / len(self.NAMES) for _ in self.NAMES)
        if kv_vf is None:
            return

        self.N_u = 0
        self.sum_u_buf = torch.zeros((self.d_u,), device=self.dev, dtype=torch.float32)
        self.sum_u = torch.zeros((self.d_u,), device=self.dev, dtype=torch.float64)
        self.sum_u2_buf = torch.zeros((self.d_u,), device=self.dev, dtype=torch.float32)
        self.sum_u2 = torch.zeros((self.d_u,), device=self.dev, dtype=torch.float64)
        self.UT_U_buf = torch.zeros((self.d_u, self.d_u), device=self.dev, dtype=torch.float32)
        self.UT_U = torch.zeros((self.d_u, self.d_u), device=self.dev, dtype=torch.float64)
        self._u_steps = 0

        dr = kv_vf["e_0"].shape[-1]
        dg = kv_vf["g_arc"].shape[-1]

        kv_end_s, _, _ = _cone_end_inputs(kv_vf)
        if vocab_end_ev is not None:
            kv_end = torch.cat([vocab_end_ev, kv_end_s[:32768]], dim=0)
        else:
            kv_end = kv_end_s[:65536]
        del kv_end_s
        h_end = SpecializedConeHead(
            "Cone_End", basis, _cone_end_inputs, kv_end,
            d_tan=2 * dr, d_out=128, d_lin=2 * dr, d_nl=1024, k_init=1536, seed=seed + 1,
            collide_thresh=0.50 / float(2 * dr), target_top1=0.85,
            defer_bank=True,
        )
        del kv_end

        kv_seq, _, _ = _cone_seq_inputs(kv_vf)
        h_seq = SpecializedConeHead(
            "Cone_Seq", basis, _cone_seq_inputs, kv_seq,
            d_tan=5 * dr + dg, d_out=128, d_lin=15 * dr + dg, d_nl=1024, k_init=768, seed=seed + 2,
            defer_bank=True,
        )
        del kv_seq

        kv_cls, _, _ = _cone_class_inputs(kv_vf)
        h_cls = SpecializedConeHead(
            "Cone_Class", basis, _cone_class_inputs, kv_cls,
            d_tan=3 * dr + dg, d_out=128, d_lin=10 * dr + dg, d_nl=768, k_init=384, seed=seed + 3,
            defer_bank=True,
        )
        del kv_cls

        kv_skp, _, _ = _cone_skip_inputs(kv_vf)
        h_skp = SpecializedConeHead(
            "Cone_Skip", basis, _cone_skip_inputs, kv_skp,
            d_tan=3 * dr + dg, d_out=128, d_lin=12 * dr + dg, d_nl=768, k_init=512, seed=seed + 4,
            defer_bank=True,
        )
        del kv_skp

        self.heads = {"Cone_End": h_end, "Cone_Seq": h_seq, "Cone_Class": h_cls, "Cone_Skip": h_skp}
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        for nm in self.NAMES:
            self.heads[nm].init_bank()

    def _flush_u(self):
        if self._u_steps > 0:
            self.sum_u.add_(self.sum_u_buf.double()); self.sum_u_buf.zero_()
            self.sum_u2.add_(self.sum_u2_buf.double()); self.sum_u2_buf.zero_()
            self.UT_U.add_(self.UT_U_buf.double()); self.UT_U_buf.zero_()
            self._u_steps = 0

    @torch.no_grad()
    def solve_all(self, cal_vf: dict[str, torch.Tensor], cal_y: torch.Tensor):
        self._flush_u()
        N_tot = float(max(1, self.N_u))
        mu_u = self.sum_u / N_tot
        glob_u2_mean = (self.sum_u2 / N_tot).float()
        S_uu = self.UT_U / N_tot - mu_u.unsqueeze(1) @ mu_u.unsqueeze(0)
        S_uu = 0.5 * (S_uu + S_uu.T)
        lam_u, Q_u = torch.linalg.eigh(S_uu)
        lam_u = lam_u.clamp(min=0.0)
        tr_u = max(1e-8, float(lam_u.mean().item()))

        del self.sum_u_buf, self.sum_u, self.sum_u2_buf, self.sum_u2, self.UT_U_buf, self.UT_U
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        for nm in self.NAMES:
            self.heads[nm].solve(cal_vf, cal_y, mu_u, Q_u, lam_u, tr_u, glob_u2_mean, S_uu)
            if self.dev.type == "cuda":
                torch.cuda.empty_cache()

        cal_fd = self.make_batch_feats(cal_vf)
        N_cal = cal_y.shape[0]
        h_cals = [self.heads[nm].hidden_from_feats(cal_fd[nm], 0, N_cal).bfloat16() for nm in self.NAMES]
        U_bf, log_pi = self.basis.U_c_bf, self.basis.log_pi_f
        n_h = len(self.NAMES)
        base_fn_pi = lambda s, e: log_pi.unsqueeze(0).repeat(e - s, 1)
        eval_all = partial(
            _fast_nfeat_eval, H_cals=h_cals, U_bf=[U_bf] * n_h,
            base_fn=base_fn_pi, cal_y=cal_y, N_cal=N_cal, dev=self.dev, chunk=512,
            base_bias=log_pi, base_U=U_bf,
        )
        w_all, ce_all = _newton_calib_features(eval_all, n_h, self.dev, w_init=[1.0 / n_h] * n_h, nonneg=[True] * n_h, steps=8)
        self.all_w = tuple(float(x) for x in w_all.tolist())
        w_str = ", ".join(f"{nm.replace('Cone_', '').lower()}={self.all_w[i]:.3f}" for i, nm in enumerate(self.NAMES))
        print(f"  [{'AllCones':<18}] w=[{w_str}] | calib_sub CE: {ce_all:.4f} (V-free)")
        del cal_fd, h_cals

    @torch.no_grad()
    def make_batch_feats(self, vf: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
        return {nm: self.heads[nm].make_feats(vf) for nm in self.active_names}

    @torch.no_grad()
    def hidden_for(self, method_name: str, feats_dict: dict[str, dict[str, torch.Tensor]], s: int, e: int) -> torch.Tensor:
        if method_name == "AllCones":
            h = self.all_w[0] * self.heads[self.active_names[0]].hidden_from_feats(feats_dict[self.active_names[0]], s, e)
            for i in range(1, len(self.active_names)):
                nm = self.active_names[i]
                h.add_(self.heads[nm].hidden_from_feats(feats_dict[nm], s, e), alpha=self.all_w[i])
            return h
        return self.heads[method_name].hidden_from_feats(feats_dict[method_name], s, e)

    def state_dict(self) -> dict:
        return {
            "embed_dim": self.d_u,
            "basis_seed": self.basis_seed,
            "seed": self.seed,
            "all_w": list(self.all_w),
            "heads": {nm: self.heads[nm].state_dict() for nm in self.active_names},
        }

    @classmethod
    def from_state_dict(cls, U_sem: torch.Tensor, V_sem: torch.Tensor, E_rand: torch.Tensor, uni_p: torch.Tensor, sd: dict) -> "ArcConeSuite":
        basis = VocabTargetBasis(U_sem, V_sem, E_rand, uni_p, embed_dim=sd["embed_dim"], seed=sd["basis_seed"])
        suite = cls(basis, None, seed=sd["seed"], basis_seed=sd["basis_seed"])
        head_names = tuple(nm for nm in cls.NAMES if nm in sd["heads"])
        suite.active_names = head_names
        raw_w = sd.get("all_w")
        if raw_w is not None and len(raw_w) == len(head_names):
            suite.all_w = tuple(float(x) for x in raw_w)
        else:
            suite.all_w = tuple(1.0 / max(1, len(head_names)) for _ in head_names)
        for nm in head_names:
            suite.heads[nm] = SpecializedConeHead.from_state_dict(basis, cls.INPUT_FNS[nm], sd["heads"][nm])
        return suite



@torch.no_grad()
def _newton_calib_features(
    eval_fn,
    n_feat: int,
    dev: torch.device,
    w_init=None,
    nonneg: list[bool] | None = None,
    steps: int = 25,
    hi_pos: float = 16.0,
    hi_free: float = 8.0,
):
    if nonneg is None:
        nonneg = [True] * n_feat
    lo_t = torch.tensor([0.0 if nn else -hi_free for nn in nonneg], device=dev, dtype=torch.float64)
    hi_t = torch.tensor([hi_pos if nn else hi_free for nn in nonneg], device=dev, dtype=torch.float64)
    if w_init is None:
        w = torch.zeros((n_feat,), device=dev, dtype=torch.float64)
        w[0] = 0.5
    else:
        w = torch.tensor(w_init, device=dev, dtype=torch.float64)

    w = _clamp_box(w, lo_t, hi_t)
    ce_cur, g_cur, H_cur = eval_fn(w, need_gh=True)
    for _ in range(steps):
        pg = _clamp_box(w - 1e-3 * g_cur, lo_t, hi_t) - w
        if float(pg.norm().item()) < 1e-7:
            break

        free = ~(((w <= lo_t + 1e-12) & (g_cur >= 0.0)) | ((w >= hi_t - 1e-12) & (g_cur <= 0.0)))
        accepted = False
        if bool(free.any().item()):
            H_sym = 0.5 * (H_cur + H_cur.T)
            idx_f = torch.nonzero(free, as_tuple=False).squeeze(1)
            H_ff = H_sym[idx_f][:, idx_f]
            g_f = g_cur[idx_f]
            eye_f = torch.eye(idx_f.numel(), device=dev, dtype=torch.float64)
            for mu in (1e-5, 1e-3, 1e-2, 0.1, 1.0, 10.0):
                try:
                    d_f = torch.linalg.solve(H_ff + mu * eye_f, g_f)
                except Exception:
                    continue
                if float(g_f.dot(d_f).item()) <= 0.0:
                    continue
                step = torch.zeros((n_feat,), device=dev, dtype=torch.float64)
                step[idx_f] = d_f
                alpha = 1.0
                while alpha >= 1e-3:
                    w_try = _clamp_box(w - alpha * step, lo_t, hi_t)
                    if float((w_try - w).norm().item()) < 1e-12:
                        break
                    ce_try = eval_fn(w_try, need_gh=False)[0]
                    if ce_try < ce_cur - 1e-8:
                        w, ce_cur = w_try, ce_try
                        ce_cur, g_cur, H_cur = eval_fn(w, need_gh=True)
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    break

        if not accepted:
            eta = 1.0
            while eta >= 1e-10:
                w_try = _clamp_box(w - eta * g_cur, lo_t, hi_t)
                if float((w_try - w).norm().item()) < 1e-12:
                    break
                ce_try = eval_fn(w_try, need_gh=False)[0]
                if ce_try < ce_cur - 1e-9:
                    w, ce_cur = w_try, ce_try
                    ce_cur, g_cur, H_cur = eval_fn(w, need_gh=True)
                    accepted = True
                    break
                eta *= 0.5
        if not accepted:
            break
    return w, ce_cur


@torch.no_grad()
def _flush_cov_grouped(
    sum_tt: torch.Tensor,
    sum_tr: torch.Tensor,
    bufs: tuple[list, list, list, list],
    K: int,
    d_tan: int,
    dev: torch.device,
    triu_flat: torch.Tensor | None = None,
):
    bx, br, bi, bw = bufs
    if not bx:
        return
    X_buf = bx[0] if len(bx) == 1 else torch.cat(bx, dim=0)
    R_buf = br[0] if len(br) == 1 else torch.cat(br, dim=0)
    idx_buf = bi[0] if len(bi) == 1 else torch.cat(bi, dim=0)
    w_buf = bw[0] if len(bw) == 1 else torch.cat(bw, dim=0)
    bx.clear(); br.clear(); bi.clear(); bw.clear()

    N_b, M_top = idx_buf.shape
    k_flat = idx_buf.reshape(-1)
    sw_flat = w_buf.reshape(-1).clamp(min=0.0).sqrt().bfloat16()
    n_flat = torch.arange(N_b, device=dev, dtype=torch.long).repeat_interleave(M_top)
    order = torch.argsort(k_flat)
    k_s, n_s, sw_s = k_flat[order], n_flat[order], sw_flat[order]
    X_s = X_buf[n_s] * sw_s.unsqueeze(1)
    R_s = R_buf[n_s] * sw_s.unsqueeze(1)
    del order, n_s, sw_s, k_flat, sw_flat, n_flat

    counts = torch.bincount(k_s, minlength=K)
    starts = torch.cumsum(counts, dim=0) - counts
    active_k = torch.nonzero(counts > 0, as_tuple=False).squeeze(1)
    if active_k.numel() == 0:
        return
    c_act = counts[active_k]
    perm = torch.argsort(c_act, descending=True)
    active_k, c_act = active_k[perm], c_act[perm]
    c_list = c_act.tolist()
    n_act, M_tot = len(c_list), k_s.numel()

    gs = 0
    while gs < n_act:
        L_raw = c_list[gs]
        if L_raw <= 256:
            L_max = max(32, ((L_raw + 31) // 32) * 32)
        elif L_raw <= 1024:
            L_max = ((L_raw + 63) // 64) * 64
        else:
            L_max = ((L_raw + 255) // 256) * 256
        ge = min(n_act, gs + max(1, min(128, 32768 // max(1, L_max))))
        ks_sub, cnts_sub = active_k[gs:ge], c_act[gs:ge]
        ar_l = torch.arange(L_max, device=dev)
        valid = ar_l.unsqueeze(0) < cnts_sub.unsqueeze(1)
        src_pos = (starts[ks_sub].unsqueeze(1) + ar_l.unsqueeze(0)).clamp(max=M_tot - 1)
        m_v = valid.unsqueeze(2).to(X_s.dtype)
        X_pad = X_s[src_pos] * m_v
        X_T = X_pad.transpose(1, 2)
        tt_blk = torch.bmm(X_T, X_pad)
        if triu_flat is not None:
            if tt_blk.is_cuda and HAS_TRITON:
                scatter_triu_add(sum_tt, ks_sub, tt_blk, triu_flat)
            else:
                sum_tt.index_add_(0, ks_sub, tt_blk.float().reshape(ks_sub.numel(), d_tan * d_tan)[:, triu_flat])
        else:
            sum_tt.index_add_(0, ks_sub, tt_blk.float())
        sum_tr.index_add_(0, ks_sub, torch.bmm(X_T, R_s[src_pos] * m_v).float())
        gs = ge


@torch.no_grad()
def _fast_1feat_eval(w_v, *, H0_cal, U0_bf, base_fn, cal_y, N_cal, dev, need_gh=False, chunk=256):
    a = float(w_v[0].item())
    if not need_gh:
        ce_s = 0.0
        for s in range(0, N_cal, chunk):
            e = min(N_cal, s + chunk)
            lp = (H0_cal[s:e] @ U0_bf.T).float()
            ce_s += float(F.cross_entropy(base_fn(s, e) + a * lp, cal_y[s:e], reduction="sum").item())
        return ce_s / float(N_cal), None, None

    ce_s = g_s = h_s = 0.0
    for s in range(0, N_cal, chunk):
        e = min(N_cal, s + chunk)
        ar_b = torch.arange(e - s, device=dev)
        y_sub = cal_y[s:e]
        lp = (H0_cal[s:e] @ U0_bf.T).float()
        lsm = F.log_softmax(base_fn(s, e) + a * lp, dim=-1)
        ce_s += float(-lsm[ar_b, y_sub].sum().item())
        p = lsm.exp()
        p_lp = p * lp
        mu_l = p_lp.sum(dim=-1)
        g_s += float((mu_l - lp[ar_b, y_sub]).sum().item())
        h_s += float(((p_lp * lp).sum(dim=-1) - mu_l.square()).sum().item())
    n = float(N_cal)
    return ce_s / n, torch.tensor([g_s / n], device=dev, dtype=torch.float64), torch.tensor([[h_s / n]], device=dev, dtype=torch.float64)


def _accum_softmax_gh(
    logits: torch.Tensor,
    L_bf: torch.Tensor,
    y_sub: torch.Tensor,
    ar_b: torch.Tensor,
    g_s: torch.Tensor,
    h_s: torch.Tensor,
) -> float:
    b_len, n_f, _ = L_bf.shape
    lsm = F.log_softmax(logits, dim=-1)
    ce_val = float(-lsm[ar_b, y_sub].sum().item())
    p = lsm.exp()
    mu = torch.empty((b_len, n_f), device=logits.device, dtype=torch.float32)
    g_y = torch.empty((b_len, n_f), device=logits.device, dtype=torch.float32)
    for i in range(n_f):
        Li_f = L_bf[:, i].float()
        mu[:, i] = (p * Li_f).sum(dim=-1)
        g_y[:, i] = Li_f[ar_b, y_sub]
    g_s.add_((mu - g_y).sum(dim=0).double())
    Lp_bf = L_bf * p.sqrt().bfloat16().unsqueeze(1)
    h_s.add_((torch.bmm(Lp_bf, Lp_bf.transpose(1, 2)).float().sum(dim=0) - (mu.T @ mu)).double())
    return ce_val


@torch.no_grad()
def _fast_nfeat_eval(
    w_v,
    *,
    H_cals,
    U_bf,
    base_fn,
    cal_y,
    N_cal,
    dev,
    need_gh=False,
    chunk=256,
    base_h=None,
    base_bias=None,
    base_U=None,
):
    n_f = len(H_cals)
    w_list = [float(w_v[i].item()) for i in range(n_f)]

    # Group features sharing the same embedding matrix U_bf[i]
    group_map: dict[int, tuple[torch.Tensor, list[int]]] = {}
    for i in range(n_f):
        uid = id(U_bf[i])
        if uid not in group_map:
            group_map[uid] = (U_bf[i], [i])
        else:
            group_map[uid][1].append(i)
    all_groups = list(group_map.values())

    use_base_linear = (base_bias is not None) and (base_U is not None)
    base_uid = id(base_U) if use_base_linear else -1
    base_idxs = group_map[base_uid][1] if (use_base_linear and base_uid in group_map) else []
    other_groups = [(u_t, idxs) for uid, (u_t, idxs) in group_map.items() if uid != base_uid]
    has_base_h = use_base_linear and (base_h is not None)

    if not need_gh:
        if use_base_linear and base_U.is_cuda and HAS_TRITON:
            V = base_U.shape[0]
            max_b = min(chunk, N_cal)
            lg_buf = torch.empty((max_b, V), device=dev, dtype=torch.bfloat16)
            n_oth = len(other_groups)
            L_oth_buf = torch.empty((n_oth, max_b, V), device=dev, dtype=torch.bfloat16) if n_oth > 0 else None
            ones_w = torch.ones((n_oth,), device=dev, dtype=torch.float32) if n_oth > 0 else None
            ce_acc = torch.zeros((), device=dev, dtype=torch.float64)
            for s in range(0, N_cal, chunk):
                e = min(N_cal, s + chunk)
                b_len = e - s
                h_tot = base_h[s:e].float() if has_base_h else None
                for i in base_idxs:
                    wi = w_list[i]
                    if wi != 0.0:
                        if h_tot is None:
                            h_tot = wi * H_cals[i][s:e].float()
                        else:
                            h_tot.add_(H_cals[i][s:e].float(), alpha=wi)
                lg_cur = None
                if h_tot is not None:
                    lg_cur = lg_buf[:b_len]
                    torch.mm(h_tot.bfloat16(), base_U.T, out=lg_cur)
                n_act_oth = 0
                if n_oth > 0:
                    for u_t, idxs in other_groups:
                        h_g = None
                        for i in idxs:
                            wi = w_list[i]
                            if wi != 0.0:
                                if h_g is None:
                                    h_g = wi * H_cals[i][s:e].float()
                                else:
                                    h_g.add_(H_cals[i][s:e].float(), alpha=wi)
                        if h_g is not None:
                            torch.mm(h_g.bfloat16(), u_t.T, out=L_oth_buf[n_act_oth, :b_len])
                            n_act_oth += 1
                ce_acc.add_(
                    fused_nfeat_ce_bf16(
                        L_oth_buf[:n_act_oth, :b_len] if n_act_oth > 0 else None,
                        lg_cur,
                        base_bias,
                        ones_w[:n_act_oth] if n_act_oth > 0 else None,
                        cal_y[s:e],
                    ).sum(dtype=torch.float64)
                )
            return float(ce_acc.item()) / float(N_cal), None, None

        ce_s = 0.0
        for s in range(0, N_cal, chunk):
            e = min(N_cal, s + chunk)
            if use_base_linear:
                h_tot = base_h[s:e].float() if has_base_h else None
                for i in base_idxs:
                    wi = w_list[i]
                    if wi != 0.0:
                        if h_tot is None:
                            h_tot = wi * H_cals[i][s:e].float()
                        else:
                            h_tot.add_(H_cals[i][s:e].float(), alpha=wi)
                if h_tot is not None:
                    logits = (h_tot.bfloat16() @ base_U.T).float()
                    logits.add_(base_bias.unsqueeze(0))
                else:
                    logits = base_bias.unsqueeze(0).expand(e - s, -1).clone()
                for u_t, idxs in other_groups:
                    h_g = None
                    for i in idxs:
                        wi = w_list[i]
                        if wi != 0.0:
                            if h_g is None:
                                h_g = wi * H_cals[i][s:e].float()
                            else:
                                h_g.add_(H_cals[i][s:e].float(), alpha=wi)
                    if h_g is not None:
                        logits.add_((h_g.bfloat16() @ u_t.T).float())
            else:
                logits = base_fn(s, e)
                for u_t, idxs in all_groups:
                    h_g = None
                    for i in idxs:
                        wi = w_list[i]
                        if wi != 0.0:
                            if h_g is None:
                                h_g = wi * H_cals[i][s:e].float()
                            else:
                                h_g.add_(H_cals[i][s:e].float(), alpha=wi)
                    if h_g is not None:
                        logits.add_((h_g.bfloat16() @ u_t.T).float())
            ce_s += float(F.cross_entropy(logits, cal_y[s:e], reduction="sum").item())
        return ce_s / float(N_cal), None, None

    V = U_bf[0].shape[0]
    g_s = torch.zeros((n_f,), device=dev, dtype=torch.float64)
    h_s = torch.zeros((n_f, n_f), device=dev, dtype=torch.float64)
    max_b = min(chunk, N_cal)
    L_buf = torch.empty((n_f, max_b, V), device=dev, dtype=torch.bfloat16)
    lg_buf = torch.empty((max_b, V), device=dev, dtype=torch.bfloat16) if has_base_h else None

    use_fused_gh = (
        use_base_linear
        and L_buf.is_cuda
        and HAS_TRITON
        and n_f <= 16
        and L_buf.stride(1) == V
        and L_buf.stride(2) == 1
    )
    if use_fused_gh:
        w_t = torch.tensor(w_list, device=dev, dtype=torch.float32)
        ce_acc = torch.zeros((), device=dev, dtype=torch.float64)
        for s in range(0, N_cal, chunk):
            e = min(N_cal, s + chunk)
            b_len = e - s
            L_cur = L_buf[:, :b_len]
            for i in range(n_f):
                torch.mm(H_cals[i][s:e], U_bf[i].T, out=L_cur[i])
            lg_cur = None
            if has_base_h:
                lg_cur = lg_buf[:b_len]
                torch.mm(base_h[s:e], base_U.T, out=lg_cur)
            ce_b, mu_b, gy_b, H_b = fused_nfeat_gh(L_cur, lg_cur, base_bias, w_t, cal_y[s:e])
            ce_acc.add_(ce_b.sum(dtype=torch.float64))
            g_s.add_((mu_b - gy_b).sum(dim=0, dtype=torch.float64))
            h_s.add_(H_b.sum(dim=0, dtype=torch.float64) - (mu_b.T @ mu_b).double())
        n = float(N_cal)
        return float(ce_acc.item()) / n, g_s / n, h_s / n

    ce_s = 0.0
    for s in range(0, N_cal, chunk):
        e = min(N_cal, s + chunk)
        b_len = e - s
        y_sub = cal_y[s:e]
        ar_b = torch.arange(b_len, device=dev)
        L_cur = L_buf[:, :b_len]
        for i in range(n_f):
            torch.mm(H_cals[i][s:e], U_bf[i].T, out=L_cur[i])

        if use_base_linear:
            if has_base_h:
                torch.mm(base_h[s:e], base_U.T, out=lg_buf[:b_len])
                logits = lg_buf[:b_len].float()
                logits.add_(base_bias.unsqueeze(0))
            else:
                logits = base_bias.unsqueeze(0).expand(b_len, -1).clone()
        else:
            logits = base_fn(s, e)
        for i in range(n_f):
            wi = w_list[i]
            if wi != 0.0:
                logits.add_(L_cur[i], alpha=wi)

        # In-place softmax & CE (avoids extra lsm and p (b_len, V) fp32 tensors)
        m_row = logits.max(dim=-1, keepdim=True).values
        logits.sub_(m_row)
        y_shift = logits[ar_b, y_sub]
        logits.exp_()
        z_sum = logits.sum(dim=-1, keepdim=True)
        ce_s += float((torch.log(z_sum.squeeze(1)) - y_shift).sum().item())
        logits.div_(z_sum)

        # Exact gradient via 1 GEMM (p_bf @ U) per unique U_bf
        p_bf = logits.bfloat16()
        mu = torch.empty((b_len, n_f), device=dev, dtype=torch.float32)
        g_y = torch.empty((b_len, n_f), device=dev, dtype=torch.float32)
        for u_t, idxs in all_groups:
            pu = (p_bf @ u_t).float()
            uy = u_t[y_sub].float()
            for i in idxs:
                hi = H_cals[i][s:e].float()
                mu[:, i] = (hi * pu).sum(dim=-1)
                g_y[:, i] = (hi * uy).sum(dim=-1)
        g_s.add_((mu - g_y).sum(dim=0).double())

        # TF32-tensor-core / fp32-accumulated Hessian in 1 DRAM pass
        if L_cur.is_cuda and HAS_TRITON and L_cur.stride(1) == V and L_cur.stride(2) == 1:
            h_s.add_(weighted_gram_bf16(L_cur, logits) - (mu.T @ mu).double())
        else:
            logits.sqrt_()
            p_sqrt_bf = logits.bfloat16()
            Lp_bf = L_cur.transpose(0, 1) * p_sqrt_bf.unsqueeze(1)
            h_s.add_((torch.bmm(Lp_bf, Lp_bf.transpose(1, 2)).float().sum(dim=0) - (mu.T @ mu)).double())

    n = float(N_cal)
    return ce_s / n, g_s / n, h_s / n


class ResidualGlobalNLHead:
    """Stage 0 OAS ridge + ReLU residual head with 4-band spectral shrinkage."""

    @torch.no_grad()
    def __init__(self, name: str, d_lin: int, d_nl: int, U_c_bf: torch.Tensor, H_evals: torch.Tensor, H_evecs: torch.Tensor, seed: int = 302):
        self.name = name
        self.dev = U_c_bf.device
        self.d_lin, self.d_nl = d_lin, d_nl
        self.d_in = d_lin + d_nl
        self.d_u = U_c_bf.shape[1]
        self.U_c_bf, self.H_evals, self.H_evecs = U_c_bf, H_evals, H_evecs

        g = torch.Generator(device=self.dev).manual_seed(seed)
        self.W_nl_bf = F.normalize(torch.randn((d_nl, d_lin), generator=g, device=self.dev), dim=-1).bfloat16().contiguous()
        self._acc: _OASRidgeAccum | None = _OASRidgeAccum(self.d_in, self.d_u, self.dev, track_y_mean=True)

        self.M_spec_bf: torch.Tensor | None = None
        self.mu_x_f: torch.Tensor | None = None
        self.spec_w: tuple[float, ...] | None = None

    @torch.no_grad()
    def make_phi(
        self,
        vf: dict[str, torch.Tensor],
        as_bf16: bool = True,
        x_lin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_lin is None:
            _, _, x_lin = _cone_seq_inputs(vf)
        return _relu_rff_phi(x_lin, self.W_nl_bf, as_bf16=as_bf16)

    @torch.no_grad()
    def observe(self, vf: dict[str, torch.Tensor], r_bf: torch.Tensor, x_lin: torch.Tensor | None = None):
        self._acc.observe(self.make_phi(vf, as_bf16=True, x_lin=x_lin), r_bf)

    @torch.no_grad()
    def solve(
        self,
        cal_vf: dict[str, torch.Tensor],
        cal_y: torch.Tensor,
        base_fn,
        base_h: torch.Tensor | None = None,
        base_bias: torch.Tensor | None = None,
    ):
        if self._acc is None or self.M_spec_bf is not None:
            raise RuntimeError(f"{self.name}.solve() was already called and its accumulators were freed.")
        mu_x_f, QX_inv, Z_xr, _ = self._acc.whiten(self.H_evecs.double())
        H_ev_T = self.H_evecs.float().T
        self._acc = None
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        cal_phi = self.make_phi(cal_vf, as_bf16=False)
        cal_xc = cal_phi - mu_x_f.unsqueeze(0)
        N_cal = cal_y.shape[0]

        d = self.d_u
        bands = [
            (max(0, d - 64), d),
            (max(0, d - 256), max(0, d - 64)),
            (max(0, d - 512), max(0, d - 256)),
            (0, max(0, d - 512)),
        ]
        bands = [(lo, hi) for lo, hi in bands if hi > lo]
        C_bands, H_bands, U_bfs = [], [], []
        for lo, hi in bands:
            ev_b = self.H_evals[lo:hi]
            reg_b = float(max(1e-3, float(ev_b.median().item())))
            inv_b = (1.0 / (ev_b + reg_b).clamp(min=1e-8)).float()
            C_b = QX_inv @ (Z_xr[:, lo:hi] * inv_b.unsqueeze(0))
            U_b = (self.U_c_bf.float() @ self.H_evecs[:, lo:hi].float()).bfloat16().contiguous()
            C_bands.append(C_b)
            H_bands.append((cal_xc @ C_b).bfloat16())
            U_bfs.append(U_b)
        eval_spec_fn = partial(
            _fast_nfeat_eval,
            H_cals=H_bands, U_bf=U_bfs,
            base_fn=base_fn, cal_y=cal_y, N_cal=N_cal, dev=self.dev,
            chunk=512,
            base_h=base_h,
            base_bias=base_bias,
            base_U=self.U_c_bf if (base_h is not None and base_bias is not None) else None,
        )
        ws_sp, _ = _newton_calib_features(
            eval_spec_fn, len(bands), self.dev, w_init=[0.5] * len(bands), nonneg=[True] * len(bands)
        )
        self.spec_w = tuple(float(x.item()) for x in ws_sp)
        M_spec = torch.zeros((self.d_in, self.d_u), device=self.dev, dtype=torch.float32)
        for wi, C_b, (lo, hi) in zip(self.spec_w, C_bands, bands):
            M_spec.add_(C_b @ H_ev_T[lo:hi, :], alpha=wi)
        self.M_spec_bf = M_spec.bfloat16().contiguous()
        self.mu_x_f = mu_x_f
        del C_bands, H_bands, U_bfs, M_spec

    @torch.no_grad()
    def delta_latent(
        self,
        vf: dict[str, torch.Tensor],
        s: int,
        e: int,
        x_lin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_lin is not None:
            phi_bf = self.make_phi(vf, as_bf16=True, x_lin=x_lin[s:e])
        else:
            sub_vf = {k: v[s:e] for k, v in vf.items()}
            phi_bf = self.make_phi(sub_vf, as_bf16=True)
        return ((phi_bf - self.mu_x_f.bfloat16().unsqueeze(0)) @ self.M_spec_bf).contiguous()

    def state_dict(self) -> dict:
        return {
            "name": self.name, "d_lin": self.d_lin, "d_nl": self.d_nl,
            "W_nl_bf": self.W_nl_bf.cpu(), "M_spec_bf": self.M_spec_bf.cpu(),
            "mu_x_f": self.mu_x_f.cpu(), "spec_w": self.spec_w,
        }

    @classmethod
    def from_state_dict(cls, U_c_bf: torch.Tensor, sd: dict):
        dev = U_c_bf.device
        h = cls.__new__(cls)
        h.name = sd["name"]
        h.dev = dev
        h.d_lin, h.d_nl = sd["d_lin"], sd["d_nl"]
        h.d_in = h.d_lin + h.d_nl
        h.d_u = U_c_bf.shape[1]
        h.U_c_bf, h.H_evals, h.H_evecs = U_c_bf, None, None
        h.W_nl_bf = sd["W_nl_bf"].to(dev)
        h.M_spec_bf = sd["M_spec_bf"].to(dev)
        h.mu_x_f = sd["mu_x_f"].to(dev)
        h.spec_w = tuple(float(x) for x in sd["spec_w"])
        h._acc = None
        return h


# ---------------------------------------------------------------------------
# Pure-Continuous Multi-Round Residual PosTan Boosting Suite
# ---------------------------------------------------------------------------

def _fmt_sec(sec: float) -> str:
    return f"{sec:.1f}s" if sec < 60.0 else f"{int(sec // 60)}m{int(sec % 60):02d}s"


@torch.no_grad()
def _traj_mix(vf: dict[str, torch.Tensor]) -> torch.Tensor:
    return F.normalize((vf["h_1"] + vf["h0_prev"] + vf["T_0"]) / 3.0, dim=-1)


@torch.no_grad()
def _make_r1_views(vf: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    e_0, g = vf["e_0"], vf["g_arc"]
    h0p, hsp, T_0, h_1, b_et = vf["h0_prev"], vf["hs0_prev"], vf["T_0"], vf["h_1"], vf["B_et"]
    b_eh = _bind_norm(e_0, h0p, 1)
    b_eT0 = _bind_norm(e_0, T_0, 1)
    return {
        "r1_tight": (
            F.normalize(torch.cat([e_0, h0p, T_0, b_et, g], dim=-1), dim=-1),
            F.normalize(torch.cat([e_0, h0p, g], dim=-1), dim=-1),
        ),
        "r1_hsp_cls": (
            F.normalize(torch.cat([e_0, hsp, h_1, g], dim=-1), dim=-1),
            F.normalize(torch.cat([e_0, hsp, g], dim=-1), dim=-1),
        ),
        "r1_bind_eT": (
            F.normalize(torch.cat([e_0, b_eh, b_eT0, g], dim=-1), dim=-1),
            F.normalize(torch.cat([b_eh, b_eT0, g], dim=-1), dim=-1),
        ),
    }


@torch.no_grad()
def _make_r2_views(vf: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    e_0, g = vf["e_0"], vf["g_arc"]
    h0p, h_0, h_1, h_2 = vf["h0_prev"], vf["h_0"], vf["h_1"], vf["h_2"]
    hsp, T_0, T_1, N_1, b_et = vf["hs0_prev"], vf["T_0"], vf["T_1"], vf["N_1"], vf["B_et"]
    b_ehs = _bind_norm(e_0, hsp, 1)
    b_etraj = _bind_norm(e_0, _traj_mix(vf), 1)
    return {
        "r2_seq_full": (
            F.normalize(torch.cat([e_0, h_0, h_1, T_0, T_1, N_1, g], dim=-1), dim=-1),
            F.normalize(torch.cat([T_0, T_1, g], dim=-1), dim=-1),
        ),
        "r2_bind_slow": (
            F.normalize(torch.cat([e_0, b_ehs, b_etraj, g], dim=-1), dim=-1),
            F.normalize(torch.cat([b_ehs, b_et, g], dim=-1), dim=-1),
        ),
        "r2_deep_traj": (
            F.normalize(torch.cat([h0p, hsp, h_1, h_2, g], dim=-1), dim=-1),
            F.normalize(torch.cat([h0p, h_2, g], dim=-1), dim=-1),
        ),
    }


@torch.no_grad()
def _make_r3_views(vf: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    e_0, v_0, g = vf["e_0"], vf["v_0"], vf["g_arc"]
    h_0, h_2, h_3, Ts_0, b_pt, N_1 = vf["h_0"], vf["h_2"], vf["h_3"], vf["Ts_0"], vf["B_pt"], vf["N_1"]
    return {
        "r3_end_sharp": (
            F.normalize(torch.cat([e_0, v_0, Ts_0, g], dim=-1), dim=-1),
            F.normalize(torch.cat([e_0, v_0, g], dim=-1), dim=-1),
        ),
        "r3_ctx_lag": (
            F.normalize(torch.cat([e_0, h_0, h_2, h_3, g], dim=-1), dim=-1),
            F.normalize(torch.cat([b_pt, N_1, g], dim=-1), dim=-1),
        ),
    }


BOOST_ROUND_SPECS = (
    (
        1, ["r1_tight", "r1_hsp_cls", "r1_bind_eT"], _make_r1_views,
        {"r1_tight": ("R1_Tight", 0.70, 611), "r1_hsp_cls": ("R1_HspCls", 0.70, 612), "r1_bind_eT": ("R1_BindET", 0.70, 613)},
    ),
    (
        2, ["r2_seq_full", "r2_bind_slow", "r2_deep_traj"], _make_r2_views,
        {"r2_seq_full": ("R2_SeqFull", 0.70, 621), "r2_bind_slow": ("R2_BindSlow", 0.70, 622), "r2_deep_traj": ("R2_DeepTraj", 0.70, 623)},
    ),
    (
        3, ["r3_end_sharp", "r3_ctx_lag"], _make_r3_views,
        {"r3_end_sharp": ("R3_EndSharp", 0.78, 631), "r3_ctx_lag": ("R3_CtxLag", 0.70, 632)},
    ),
)
BOOST_VIEW_FNS = {r_id: vfn for r_id, _, vfn, _ in BOOST_ROUND_SPECS}


class ResidualPosTanBank:
    """
    Pure continuous residual cone bank with exact H_bar-aligned position +
    local tangent Jacobian J_k trained on r_t = u_y - E_{p_anchor}[u].
    """

    @torch.no_grad()
    def __init__(
        self,
        name: str,
        basis: VocabTargetBasis,
        Q_out_f: torch.Tensor,
        U_out_bf: torch.Tensor,
        route_src: torch.Tensor,
        k_cones: int = 1024,
        d_tan: int = 256,
        top1_target: float = 0.72,
        seed: int = 42,
    ):
        self.name = name
        self.basis = basis
        self.dev = basis.dev
        self.d_u = basis.d_u
        self.d_tan = d_tan
        self.d_out = Q_out_f.shape[1]
        self.Q_out_f = Q_out_f
        self.U_out_bf = U_out_bf
        self.m_top = 4

        d_r = route_src.shape[1]
        v_floor = 0.25 / float(max(1, d_r))
        shrink_d = max(64.0, float(d_r))
        M_kv, V_kv, _, _, kv_info = kvars_fit(
            route_src,
            k_init=k_cones,
            em_iters=1,
            auto_merge=False,
            sub_n=min(49152, route_src.shape[0]),
            min_child_w=0.5,
            var_shrink=shrink_d,
            var_floor=v_floor,
            use_rank1=True,
            rank1_shrink=shrink_d,
        )
        self.K = M_kv.shape[0]
        M_f = M_kv.float()
        V_f = V_kv.float().clamp(min=v_floor)
        r1 = kv_info.get("rank1")
        if r1 is not None:
            tilde_U, lam1, lam_perp = r1[0].float(), r1[1].float(), r1[2].float()
            log_det = (
                torch.log(V_f.clamp(min=1e-7)).sum(dim=1)
                + torch.log(lam1.clamp(min=1.0))
                + float(max(0, d_r - 1)) * torch.log(lam_perp.clamp(min=1e-7))
            )
            det_scale = torch.exp(((log_det - log_det.mean()) / float(d_r)).clamp(-2.0, 2.0))
            V_eff = V_f * lam_perp.unsqueeze(1)
            inv_v = det_scale.unsqueeze(1) / V_eff.clamp(min=1e-7)
            eta = det_scale * ((1.0 / lam_perp.clamp(min=1e-7)) - (1.0 / lam1.clamp(min=1.0))).clamp(min=0.0)
            Q_r1 = torch.sqrt(eta).unsqueeze(1) * tilde_U * torch.rsqrt(V_f.clamp(min=1e-7))
            mq = (M_f * Q_r1).sum(dim=1)
            self.kv_Q_r1_T_f = Q_r1.T.contiguous()
            self.kv_mq = mq.unsqueeze(0).contiguous()
        else:
            log_det = torch.log(V_f.clamp(min=1e-7)).sum(dim=1)
            det_scale = torch.exp(((log_det - log_det.mean()) / float(d_r)).clamp(-2.0, 2.0))
            inv_v = det_scale.unsqueeze(1) / V_f.clamp(min=1e-7)
            self.kv_Q_r1_T_f = None
            self.kv_mq = None
        mu_inv_v = M_f * inv_v
        c_bias = (M_f * mu_inv_v).sum(dim=1)
        self.kv_mu_inv_v_T_f = mu_inv_v.T.contiguous()
        self.kv_inv_v_T_f = inv_v.T.contiguous()
        self.kv_half_bias = (-0.5 * c_bias).unsqueeze(0).contiguous()

        g = torch.Generator(device=self.dev).manual_seed(seed + 5)
        perm = torch.randperm(route_src.shape[0], generator=g, device=self.dev)[: min(2048, route_src.shape[0])]
        sc_sub = self._route_scores(F.normalize(route_src[perm].float(), dim=-1))
        tv = sc_sub.topk(self.m_top, dim=-1).values
        lo, hi = 1e-4, 100.0
        for _ in range(20):
            mid = math.sqrt(lo * hi)
            if float(F.softmax(mid * tv, dim=-1)[:, 0].mean().item()) < top1_target:
                lo = mid
            else:
                hi = mid
        self.tau = float(math.sqrt(lo * hi))

        triu_r, triu_c = torch.triu_indices(self.d_tan, self.d_tan, device=self.dev)
        self.triu_r, self.triu_c = triu_r, triu_c
        self.triu_flat = (triu_r * self.d_tan + triu_c).contiguous()
        self.triu_diag_idx = torch.nonzero(triu_r == triu_c, as_tuple=False).squeeze(1)

        self.cnt = torch.zeros((self.K,), device=self.dev, dtype=torch.float32)
        self.cnt2 = torch.zeros((self.K,), device=self.dev, dtype=torch.float32)
        self.cnt_cov = torch.zeros((self.K,), device=self.dev, dtype=torch.float32)
        self.sum_u = torch.zeros((self.K, self.d_u), device=self.dev, dtype=torch.float32)
        self.sum_x = torch.zeros((self.K, self.d_tan), device=self.dev, dtype=torch.float32)
        self.sum_uo = torch.zeros((self.K, self.d_out), device=self.dev, dtype=torch.float32)
        self.sum_xx = torch.zeros((self.K, self.triu_flat.numel()), device=self.dev, dtype=torch.float32)
        self.sum_xu = torch.zeros((self.K, self.d_tan, self.d_out), device=self.dev, dtype=torch.float32)
        self._bx, self._bu, self._bi, self._bw = [], [], [], []
        self._buf_toks = 0

        self.W_pos_bf = None
        self.mu_x_bf = None
        self.J_bf = None
        self.a_pos = 0.0
        self.a_jac = 0.0

    @torch.no_grad()
    def _route_scores(self, x_route: torch.Tensor) -> torch.Tensor:
        x_f = x_route.float()
        if x_f.is_cuda:
            w_bf = getattr(self, "_kv_mu_iv_bf", None)
            if w_bf is None:
                w_bf = torch.cat(
                    [self.kv_mu_inv_v_T_f, -0.5 * self.kv_inv_v_T_f], dim=0
                ).bfloat16().contiguous()
                self._kv_mu_iv_bf = w_bf
                self._kv_Q_r1_bf = (
                    self.kv_Q_r1_T_f.bfloat16().contiguous()
                    if self.kv_Q_r1_T_f is not None
                    else None
                )
            xc_bf = torch.cat([x_f, x_f.square()], dim=1).bfloat16()
            sc = (xc_bf @ w_bf).float()
            sc.add_(self.kv_half_bias)
            q_bf = self._kv_Q_r1_bf
            if q_bf is not None:
                qp = (xc_bf[:, : x_f.shape[1]] @ q_bf).float()
                qp.sub_(self.kv_mq)
                sc.addcmul_(qp, qp, value=0.5)
            return sc
        x2_f = x_f * x_f
        sc = x_f @ self.kv_mu_inv_v_T_f
        sc.sub_(0.5 * (x2_f @ self.kv_inv_v_T_f))
        sc.add_(self.kv_half_bias)
        if self.kv_Q_r1_T_f is not None:
            qp = (x_f @ self.kv_Q_r1_T_f) - self.kv_mq
            sc.add_(0.5 * (qp * qp))
        return sc

    @torch.no_grad()
    def route(self, x_route: torch.Tensor):
        sc = self._route_scores(x_route)
        tv, idx_k = torch.topk(sc, k=self.m_top, dim=-1)
        w_k = F.softmax(self.tau * tv, dim=-1)
        return w_k, idx_k, tv[:, 0]

    @torch.no_grad()
    def _flush_cov(self):
        if self._buf_toks > 0:
            _flush_cov_grouped(
                self.sum_xx, self.sum_xu,
                (self._bx, self._bu, self._bi, self._bw),
                self.K, self.d_tan, self.dev, triu_flat=self.triu_flat,
            )
            self._buf_toks = 0

    @torch.no_grad()
    def _unpack_xx(self, cs: int, ce: int) -> torch.Tensor:
        xx_c = torch.empty((ce - cs, self.d_tan, self.d_tan), device=self.dev, dtype=torch.float32)
        xx_c[:, self.triu_r, self.triu_c] = self.sum_xx[cs:ce]
        xx_c[:, self.triu_c, self.triu_r] = self.sum_xx[cs:ce]
        return xx_c

    @torch.no_grad()
    def observe(self, x_route: torch.Tensor, x_tan: torch.Tensor, r_bf: torch.Tensor, ro_bf: torch.Tensor, obs_cov: bool = True):
        w_k, idx_k, _ = self.route(x_route)
        N = x_tan.shape[0]
        W_k = torch.zeros((N, self.K), device=self.dev, dtype=torch.bfloat16)
        W_k.scatter_(1, idx_k, w_k.bfloat16())
        w_sum = W_k.sum(dim=0, dtype=torch.float32)
        self.cnt.add_(w_sum)
        self.cnt2.scatter_add_(0, idx_k.reshape(-1), w_k.reshape(-1).square())
        self.sum_u.add_((W_k.T @ r_bf).float())
        if obs_cov:
            xt_bf = x_tan.bfloat16()
            self.cnt_cov.add_(w_sum)
            self.sum_x.add_((W_k.T @ xt_bf).float())
            self.sum_uo.add_((W_k.T @ ro_bf).float())
            self._bx.append(xt_bf)
            self._bu.append(ro_bf)
            self._bi.append(idx_k)
            self._bw.append(w_k)
            self._buf_toks += N
            if len(self._bx) >= 4 or self._buf_toks >= 32000:
                self._flush_cov()

    @staticmethod
    @torch.no_grad()
    def _jac_delta(J_bf, mu_x_bf, w_k, idx_k, x_tan, chunk: int = 384):
        if x_tan.is_cuda and HAS_TRITON and x_tan.shape[0] >= 128:
            return grouped_jac_delta(J_bf, mu_x_bf, w_k, idx_k, x_tan)
        B_s = x_tan.shape[0]
        d_o = J_bf.shape[-1]
        xt_bf = x_tan.bfloat16()
        out = torch.empty((B_s, d_o), device=x_tan.device, dtype=torch.float32)
        for s in range(0, B_s, chunk):
            e = min(B_s, s + chunk)
            ix = idx_k[s:e]
            dx = xt_bf[s:e].unsqueeze(1) - mu_x_bf[ix]
            b_c, M_s, d_x = dx.shape
            dj = torch.bmm(dx.reshape(b_c * M_s, 1, d_x), J_bf[ix].reshape(b_c * M_s, d_x, d_o)).reshape(b_c, M_s, d_o).float()
            out[s:e] = (w_k[s:e].unsqueeze(2) * dj).sum(dim=1)
        return out

    @torch.no_grad()
    def solve(
        self,
        Q_r_f: torch.Tensor,
        lam_r_f: torch.Tensor,
        tr_r: float,
        lam_out_f: torch.Tensor,
        tr_out: float,
        cal_route: torch.Tensor,
        cal_tan: torch.Tensor,
        cal_y: torch.Tensor,
        base_fn,
        base_h: torch.Tensor | None = None,
        base_bias: torch.Tensor | None = None,
    ):
        t0 = time.perf_counter()
        self._flush_cov()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        N_tot = max(1.0, float(self.cnt.sum().item()))
        cnt_f = self.cnt.clamp(min=1.0)
        kappa_mu = max(16.0, float(self.d_tan) * 0.15)
        alpha_mu = (self.cnt / (self.cnt + kappa_mu)).unsqueeze(1)
        kish_fac = float((self.cnt2 / (N_tot * cnt_f)).sum().item())

        raw_mu_k = self.sum_u / cnt_f.unsqueeze(1)
        mu_eig = raw_mu_k @ Q_r_f
        tot_u = ((self.cnt / N_tot).unsqueeze(1) * mu_eig.square()).sum(dim=0)
        noise_u = kish_fac * lam_r_f
        gamma_u = ((tot_u - noise_u).clamp(min=0.0) / (tot_u + 1e-10)).clamp(0.0, 1.0)

        N_cov = max(1.0, float(self.cnt_cov.sum().item()))
        cnt_cov_f = self.cnt_cov.clamp(min=1.0)
        mu_x = self.sum_x / cnt_cov_f.unsqueeze(1)
        mu_uo = self.sum_uo / cnt_cov_f.unsqueeze(1)
        tot_o = ((self.cnt_cov / N_cov).unsqueeze(1) * mu_uo.square()).sum(dim=0)
        noise_o = kish_fac * (N_tot / N_cov) * lam_out_f
        gamma_o = ((tot_o - noise_o).clamp(min=0.0) / (tot_o + 1e-10)).clamp(0.0, 1.0)
        inv_lam_out_w = (gamma_o / (lam_out_f + 0.02 * tr_out).clamp(min=1e-10)).contiguous()

        w_cov = (self.cnt_cov / N_cov).view(self.K, 1, 1)
        S_xx0 = torch.zeros((self.d_tan, self.d_tan), device=self.dev, dtype=torch.float32)
        S_xu0 = torch.zeros((self.d_tan, self.d_out), device=self.dev, dtype=torch.float32)
        for cs in range(0, self.K, 64):
            ce = min(self.K, cs + 64)
            inv_c = cnt_cov_f[cs:ce].view(-1, 1, 1)
            mx_c, mo_c = mu_x[cs:ce], mu_uo[cs:ce]
            xx_c = self._unpack_xx(cs, ce)
            xx_c.div_(inv_c).sub_(mx_c.unsqueeze(2) * mx_c.unsqueeze(1))
            xx_c.copy_(0.5 * (xx_c + xx_c.transpose(1, 2)))
            self.sum_xx[cs:ce] = xx_c[:, self.triu_r, self.triu_c]
            xu_c = self.sum_xu[cs:ce]
            xu_c.div_(inv_c).sub_(mx_c.unsqueeze(2) * mo_c.unsqueeze(1))
            wc = w_cov[cs:ce]
            S_xx0.add_((wc * xx_c).sum(dim=0))
            S_xu0.add_((wc * xu_c).sum(dim=0))

        lam_c = (2.0 * kappa_mu / (self.cnt_cov + 2.0 * kappa_mu)).view(self.K, 1, 1)
        S_xx0_triu = S_xx0[self.triu_r, self.triu_c].unsqueeze(0)
        for cs in range(0, self.K, 64):
            ce = min(self.K, cs + 64)
            lc = lam_c[cs:ce]
            self.sum_xx[cs:ce].mul_(1.0 - lc.squeeze(-1)).add_(lc.squeeze(-1) * S_xx0_triu)
            self.sum_xu[cs:ce].mul_(1.0 - lc).add_(lc * S_xu0.unsqueeze(0))

        S_xuL = self.sum_xu * inv_lam_out_w.view(1, 1, -1)
        tr_loc = self.sum_xx[:, self.triu_diag_idx].clamp(min=0.0).mean(dim=-1).clamp(min=1e-6)
        del self.sum_xu, self.sum_u, self.sum_x, self.sum_uo, S_xx0, S_xx0_triu, S_xu0, raw_mu_k

        self.mu_x_bf = mu_x.bfloat16().contiguous()
        cal_w, cal_idx, _ = self.route(cal_route)
        N_cal = cal_y.shape[0]
        N_sub = min(N_cal, 4096)
        U_bf = self.basis.U_c_bf

        d_o = self.d_out
        inv_lam_top = gamma_u[-d_o:] / (lam_r_f[-d_o:] + 0.02 * tr_out).clamp(min=1e-10)
        W_pos_out = (((alpha_mu * mu_eig[:, -d_o:]) * inv_lam_top.unsqueeze(0)) @ self.Q_out_f.T).contiguous()
        h_pos_out_cal = torch.empty((N_cal, self.d_u), device=self.dev, dtype=torch.bfloat16)
        for s in range(0, N_cal, 2048):
            e = min(N_cal, s + 2048)
            h_pos_out_cal[s:e] = (cal_w[s:e].unsqueeze(2) * W_pos_out[cal_idx[s:e]]).sum(dim=1).bfloat16()

        use_bh = (base_h is not None) and (base_bias is not None)
        bh_sub = base_h[:N_sub] if use_bh else None
        b_u = U_bf if use_bh else None
        b_bias = base_bias if use_bh else None

        has_tail = Q_r_f.shape[1] > d_o
        best_pt_ce, best_pr, W_pos_tail = 1e9, 0.50, None
        if has_tail:
            for pr in (0.01, 0.10, 0.50, 2.00):
                inv_lam_tail = gamma_u[:-d_o] / (lam_r_f[:-d_o] + pr * tr_r).clamp(min=1e-10)
                W_cand = (((alpha_mu * mu_eig[:, :-d_o]) * inv_lam_tail.unsqueeze(0)) @ Q_r_f[:, :-d_o].T).contiguous()
                ht_sub = torch.empty((N_sub, self.d_u), device=self.dev, dtype=torch.bfloat16)
                for s in range(0, N_sub, 2048):
                    e = min(N_sub, s + 2048)
                    ht_sub[s:e] = (cal_w[s:e].unsqueeze(2) * W_cand[cal_idx[s:e]]).sum(dim=1).bfloat16()
                eval_pt = partial(
                    _fast_nfeat_eval, H_cals=[h_pos_out_cal[:N_sub], ht_sub], U_bf=[U_bf, U_bf],
                    base_fn=base_fn, cal_y=cal_y, N_cal=N_sub, dev=self.dev, chunk=512,
                    base_h=bh_sub, base_bias=b_bias, base_U=b_u,
                )
                _, ce_pt = _newton_calib_features(eval_pt, 2, self.dev, w_init=[0.2, 0.05], nonneg=[True, True], steps=6)
                if ce_pt < best_pt_ce:
                    best_pt_ce, best_pr, W_pos_tail = ce_pt, pr, W_cand
                else:
                    del W_cand
                del ht_sub
            h_pos_tail_cal = torch.empty((N_cal, self.d_u), device=self.dev, dtype=torch.bfloat16)
            for s in range(0, N_cal, 2048):
                e = min(N_cal, s + 2048)
                h_pos_tail_cal[s:e] = (cal_w[s:e].unsqueeze(2) * W_pos_tail[cal_idx[s:e]]).sum(dim=1).bfloat16()
        del mu_eig

        best_ce, best_r, best_J = 1e9, (0.002, 0.1), None
        best_w = [0.2, 0.05, 0.5] if has_tail else [0.2, 0.5]
        for base_r, cnt_r in ((0.0005, 0.04), (0.002, 0.10), (0.01, 0.30), (0.04, 1.0)):
            dr = ((base_r + cnt_r * float(self.d_tan) / cnt_cov_f) * tr_loc).view(self.K, 1)
            J_c = torch.empty_like(S_xuL, dtype=torch.bfloat16)
            for cs in range(0, self.K, 256):
                ce = min(self.K, cs + 256)
                A_c = self._unpack_xx(cs, ce)
                A_c.diagonal(dim1=-2, dim2=-1).add_(dr[cs:ce])
                J_c[cs:ce] = torch.linalg.solve(A_c, S_xuL[cs:ce]).bfloat16()
            h_j_sub = self._jac_delta(J_c, self.mu_x_bf, cal_w[:N_sub], cal_idx[:N_sub], cal_tan[:N_sub]).bfloat16()
            if has_tail:
                eval_c = partial(
                    _fast_nfeat_eval,
                    H_cals=[h_pos_out_cal[:N_sub], h_pos_tail_cal[:N_sub], h_j_sub],
                    U_bf=[U_bf, U_bf, self.U_out_bf],
                    base_fn=base_fn, cal_y=cal_y, N_cal=N_sub, dev=self.dev, chunk=512,
                    base_h=bh_sub, base_bias=b_bias, base_U=b_u,
                )
                wc, cec = _newton_calib_features(eval_c, 3, self.dev, w_init=[0.2, 0.05, 0.5], nonneg=[True, True, True], steps=8)
            else:
                eval_c = partial(
                    _fast_nfeat_eval, H_cals=[h_pos_out_cal[:N_sub], h_j_sub], U_bf=[U_bf, self.U_out_bf],
                    base_fn=base_fn, cal_y=cal_y, N_cal=N_sub, dev=self.dev, chunk=512,
                    base_h=bh_sub, base_bias=b_bias, base_U=b_u,
                )
                wc, cec = _newton_calib_features(eval_c, 2, self.dev, w_init=[0.2, 0.5], nonneg=[True, True], steps=8)
            if cec < best_ce:
                best_ce, best_r, best_J = cec, (base_r, cnt_r), J_c.contiguous()
                best_w = [float(x.item()) for x in wc]
            else:
                del J_c

        del self.sum_xx, S_xuL, self.cnt, self.cnt2, self.cnt_cov
        self.triu_r = self.triu_c = self.triu_flat = self.triu_diag_idx = None
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        self.J_bf = best_J
        h_j_cal = self._jac_delta(self.J_bf, self.mu_x_bf, cal_w, cal_idx, cal_tan).bfloat16()
        if has_tail:
            eval_f = partial(
                _fast_nfeat_eval,
                H_cals=[h_pos_out_cal, h_pos_tail_cal, h_j_cal],
                U_bf=[U_bf, U_bf, self.U_out_bf],
                base_fn=base_fn, cal_y=cal_y, N_cal=N_cal, dev=self.dev, chunk=512,
                base_h=base_h if use_bh else None, base_bias=b_bias, base_U=b_u,
            )
            wf, cef = _newton_calib_features(eval_f, 3, self.dev, w_init=best_w, nonneg=[True, True, True], steps=8)
            a_out, a_tail, self.a_jac = float(wf[0].item()), float(wf[1].item()), float(wf[2].item())
            self.a_pos = a_out
            self.W_pos_bf = (a_out * W_pos_out + a_tail * W_pos_tail).bfloat16().contiguous()
            del h_pos_out_cal, h_pos_tail_cal, h_j_cal, W_pos_out, W_pos_tail
            pos_str = f"pos=({a_out:.3f},{a_tail:.3f})"
        else:
            eval_f = partial(
                _fast_nfeat_eval, H_cals=[h_pos_out_cal, h_j_cal], U_bf=[U_bf, self.U_out_bf],
                base_fn=base_fn, cal_y=cal_y, N_cal=N_cal, dev=self.dev, chunk=512,
                base_h=base_h if use_bh else None, base_bias=b_bias, base_U=b_u,
            )
            wf, cef = _newton_calib_features(eval_f, 2, self.dev, w_init=best_w, nonneg=[True, True], steps=8)
            self.a_pos, self.a_jac = float(wf[0].item()), float(wf[1].item())
            self.W_pos_bf = (self.a_pos * W_pos_out).bfloat16().contiguous()
            del h_pos_out_cal, h_j_cal, W_pos_out
            pos_str = f"pos={self.a_pos:.3f}"
        self.U_out_bf = None
        print(
            f"  [{self.name:<14}] kvars K={self.K} d_t={self.d_tan} d_o={self.d_out} tau={self.tau:.2f} rp={best_pr} rj={best_r} "
            f"w_o=[{float(gamma_o.min()):.2f},{float(gamma_o.median()):.2f},{float(gamma_o.max()):.2f}] "
            f"a=[{pos_str}, jac={self.a_jac:.3f}] | cal CE={cef:.4f} ({_fmt_sec(time.perf_counter()-t0)})",
            flush=True,
        )

    @torch.no_grad()
    def hidden(self, x_route: torch.Tensor, x_tan: torch.Tensor) -> torch.Tensor:
        w_k, idx_k, _ = self.route(x_route)
        if self.W_pos_bf.is_cuda and HAS_TRITON and idx_k.shape[0] >= 64:
            h = weighted_gather_sum(self.W_pos_bf, w_k, idx_k)
        else:
            h = (w_k.unsqueeze(2) * self.W_pos_bf[idx_k].float()).sum(dim=1)
        if self.a_jac != 0.0:
            h.add_(self.a_jac * (self._jac_delta(self.J_bf, self.mu_x_bf, w_k, idx_k, x_tan) @ self.Q_out_f.T))
        return h

    def state_dict(self) -> dict:
        return {
            "name": self.name,
            "K": self.K,
            "d_tan": self.d_tan,
            "d_out": self.d_out,
            "m_top": self.m_top,
            "tau": self.tau,
            "a_pos": self.a_pos,
            "a_jac": self.a_jac,
            "W_pos_bf": self.W_pos_bf.cpu(),
            "mu_x_bf": self.mu_x_bf.cpu(),
            "J_bf": self.J_bf.cpu(),
            "Q_out_f": self.Q_out_f.cpu(),
            "kv_mu_inv_v_T_f": self.kv_mu_inv_v_T_f.cpu(),
            "kv_inv_v_T_f": self.kv_inv_v_T_f.cpu(),
            "kv_half_bias": self.kv_half_bias.cpu(),
            "kv_Q_r1_T_f": self.kv_Q_r1_T_f.cpu() if self.kv_Q_r1_T_f is not None else None,
            "kv_mq": self.kv_mq.cpu() if self.kv_mq is not None else None,
        }

    @classmethod
    def from_state_dict(cls, basis: VocabTargetBasis, sd: dict) -> "ResidualPosTanBank":
        dev = basis.dev
        b = cls.__new__(cls)
        b.name = sd["name"]
        b.basis = basis
        b.dev = dev
        b.d_u = basis.d_u
        b.K = int(sd["K"])
        b.d_tan = int(sd["d_tan"])
        b.d_out = int(sd["d_out"])
        b.m_top = int(sd["m_top"])
        b.tau = float(sd["tau"])
        b.a_pos = float(sd["a_pos"])
        b.a_jac = float(sd["a_jac"])
        b.W_pos_bf = sd["W_pos_bf"].to(dev)
        b.mu_x_bf = sd["mu_x_bf"].to(dev)
        b.J_bf = sd["J_bf"].to(dev)
        b.Q_out_f = sd["Q_out_f"].to(dev)
        b.U_out_bf = None
        b.kv_mu_inv_v_T_f = sd["kv_mu_inv_v_T_f"].to(dev)
        b.kv_inv_v_T_f = sd["kv_inv_v_T_f"].to(dev)
        b.kv_half_bias = sd["kv_half_bias"].to(dev)
        q_r1 = sd.get("kv_Q_r1_T_f")
        mq = sd.get("kv_mq")
        b.kv_Q_r1_T_f = q_r1.to(dev) if q_r1 is not None else None
        b.kv_mq = mq.to(dev) if mq is not None else None
        return b


@torch.no_grad()
def _expected_u_from_h(h_f: torch.Tensor, basis: VocabTargetBasis, chunk: int = 1024) -> torch.Tensor:
    U_bf = basis.U_c_bf
    U_t = U_bf.T
    log_pi = basis.log_pi_f
    N = h_f.shape[0]
    V = U_bf.shape[0]
    use_triton = U_bf.is_cuda and HAS_TRITON and N > 0
    out = torch.empty((N, U_bf.shape[1]), device=U_bf.device, dtype=torch.bfloat16)
    lg_buf = torch.empty((min(chunk, N), V), device=U_bf.device, dtype=torch.bfloat16) if use_triton else None
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        if use_triton:
            lg = lg_buf[: e - s]
            torch.mm(h_f[s:e].bfloat16(), U_t, out=lg)
            bias_softmax_bf16_inplace(lg, log_pi)
            torch.mm(lg, U_bf, out=out[s:e])
        else:
            p = F.softmax((h_f[s:e].bfloat16() @ U_t).float() + log_pi.unsqueeze(0), dim=-1)
            out[s:e] = p.bfloat16() @ U_bf
    return out


@torch.no_grad()
def _estimate_h_bar(
    m,
    gb_fit,
    uni_p: torch.Tensor,
    basis: VocabTargetBasis,
    h_fn,
    d_out: int,
    n_batches: int = 6,
    stride: int = 4,
    seed: int = 777,
    tag: str = "H_bar",
):
    t0 = time.perf_counter()
    dev = basis.dev
    d_u = basis.d_u
    U_bf = basis.U_c_bf
    H_acc = torch.zeros((d_u, d_u), device=dev, dtype=torch.float64)
    N_tot = 0
    utils.seed_all(seed)
    for it in range(n_batches):
        bx, by = gb_fit("train", 512)
        t_idx = torch.arange(3 + (it % stride), bx.shape[1], stride, device=dev)
        vw = extract_multi_views(m, bx, uni_p, t_idx=t_idx)
        vf = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
        y = by[:, t_idx].reshape(-1)
        h_anc = h_fn(vf, y.numel())
        mu_anc = _expected_u_from_h(h_anc, basis)
        r_bf = (U_bf[y].float() - mu_anc.float()).bfloat16()
        H_acc.add_((r_bf.T @ r_bf).double())
        N_tot += y.numel()

    H_acc.div_(float(max(1, N_tot)))
    H_acc = 0.5 * (H_acc + H_acc.T)
    lam_r, Q_r = torch.linalg.eigh(H_acc)
    lam_r_f = lam_r.clamp(min=0.0).float().contiguous()
    tr_r = max(1e-8, float(lam_r_f.mean().item()))
    Q_f = Q_r.float().contiguous()

    d_o = min(d_out, d_u)
    Q_out_f = Q_f[:, -d_o:].contiguous()
    U_out_bf = (U_bf.float() @ Q_out_f).bfloat16().contiguous()
    lam_out = lam_r_f[-d_o:].contiguous()
    tr_out = max(1e-6, float(lam_out.mean().item()))
    print(
        f"  [{tag:<14}] N={N_tot:,} trace={float(lam_r_f.sum()):.3f} top1={float(lam_r_f[-1]):.3f} "
        f"eig[-{d_o}]={float(lam_out[0]):.4f} ({_fmt_sec(time.perf_counter()-t0)})",
        flush=True,
    )
    return Q_f, lam_r_f, tr_r, Q_out_f, U_out_bf, lam_out, tr_out


class BoostSuite:
    """Pure-continuous Stage-0 NL + multi-round ResidualPosTanBank PoE suite."""

    def __init__(
        self,
        basis: VocabTargetBasis,
        res_nl: ResidualGlobalNLHead,
        r_infos: list[tuple[int, list[str], dict[str, ResidualPosTanBank], object]],
        w_final: torch.Tensor,
        d_out: int = 192,
        k_base: int = 1024,
    ):
        self.basis = basis
        self.dev = basis.dev
        self.res_nl = res_nl
        self.r_infos = r_infos
        self.w_final = w_final.float().contiguous()
        self.d_out = int(d_out)
        self.k_base = int(k_base)

    @torch.no_grad()
    def prep_views(self, vf: dict[str, torch.Tensor]):
        return [vfn(vf) for _, _, _, vfn in self.r_infos]

    @torch.no_grad()
    def r2e_score(self, pvs) -> torch.Tensor:
        r2_idx = min(1, len(self.r_infos) - 1)
        r2_nm = self.r_infos[r2_idx][1][-1]
        _, _, sc = self.r_infos[r2_idx][2][r2_nm].route(pvs[r2_idx][r2_nm][0])
        return sc

    @torch.no_grad()
    def hidden_from_parts(
        self,
        h_cones: list[torch.Tensor] | tuple[torch.Tensor, ...],
        vf: dict[str, torch.Tensor],
        s: int,
        e: int,
        pvs=None,
    ) -> torch.Tensor:
        if pvs is None:
            pvs = self.prep_views(vf)
        hs = torch.zeros_like(h_cones[0], dtype=torch.float32)
        for j in range(4):
            wj = float(self.w_final[j].item())
            if wj != 0.0:
                hs.add_(wj * h_cones[j].float())
        w_nl = float(self.w_final[4].item())
        if w_nl != 0.0:
            hs.add_(w_nl * self.res_nl.delta_latent(vf, s, e).float())
        off = 5
        for (_, names, banks, _), pv in zip(self.r_infos, pvs):
            for i, nm in enumerate(names):
                wi = float(self.w_final[off + i].item())
                if wi != 0.0:
                    hs.add_(wi * banks[nm].hidden(pv[nm][0][s:e], pv[nm][1][s:e]))
            off += len(names)
        return hs

    def state_dict(self) -> dict:
        return {
            "d_out": self.d_out,
            "k_base": self.k_base,
            "w_final": self.w_final.cpu(),
            "res_nl": self.res_nl.state_dict(),
            "rounds": [
                {
                    "id": int(r_id),
                    "names": list(names),
                    "banks": {nm: banks[nm].state_dict() for nm in names},
                }
                for r_id, names, banks, _ in self.r_infos
            ],
        }

    @classmethod
    def from_state_dict(cls, basis: VocabTargetBasis, sd: dict) -> "BoostSuite":
        res_nl = ResidualGlobalNLHead.from_state_dict(basis.U_c_bf, sd["res_nl"])
        r_infos = []
        for rd in sd["rounds"]:
            r_id = int(rd["id"])
            names = list(rd["names"])
            banks = {nm: ResidualPosTanBank.from_state_dict(basis, rd["banks"][nm]) for nm in names}
            r_infos.append((r_id, names, banks, BOOST_VIEW_FNS[r_id]))
        return cls(
            basis=basis,
            res_nl=res_nl,
            r_infos=r_infos,
            w_final=sd["w_final"].to(basis.dev),
            d_out=sd.get("d_out", 192),
            k_base=sd.get("k_base", 1024),
        )
