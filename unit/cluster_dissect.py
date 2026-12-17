
from dataclasses import replace
import torch
import torch.nn.functional as F

from models.kkadam7 import (
    CausalSelfAttention,
    Config,
    FocusedLinearMetricSimplexAttention,
    GPT,
)
from parts.cluster_attn import (
    ClusteredInterFn,
    ClusteredLinearMetricSimplexAttention,
    FusedIntraFn,
    LocalInterFn,
    _compute_u_rel_op,
)
import parts.utils as utils


def _ref_full_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ck: torch.Tensor,
    cq: torch.Tensor,
    gq: torch.Tensor,
    w_loc: torch.Tensor,
    w_cls: torch.Tensor,
    cls_rates: torch.Tensor,
    loc_rates: torch.Tensor,
    H: int,
):
    """Pure-PyTorch token-by-token oracle for fused local + clustered attention."""
    BH, T, F_dim = q.shape
    D_dim = v.shape[-1]
    B = BH // H
    C = cls_rates.shape[1]
    M_loc = loc_rates.shape[1]
    cls_r_bh = cls_rates.unsqueeze(0).expand(B, H, C).reshape(BH, C)
    loc_r_bh = loc_rates.unsqueeze(0).expand(B, H, M_loc).reshape(BH, M_loc)

    S_cls = torch.zeros(BH, C, F_dim, D_dim, device=q.device, dtype=torch.float32)
    z_cls = torch.zeros(BH, C, F_dim, device=q.device, dtype=torch.float32)
    S_loc = torch.zeros(
        BH, M_loc, F_dim, D_dim, device=q.device, dtype=torch.float32
    )
    z_loc = torch.zeros(BH, M_loc, F_dim, device=q.device, dtype=torch.float32)

    gamma_cls = torch.exp(-cls_r_bh)
    gamma_loc = torch.exp(-loc_r_bh)

    nums, dens = [], []
    for t in range(T):
        kv_t = k[:, t, :, None] * v[:, t, None, :]

        S_loc = gamma_loc[:, :, None, None] * S_loc + kv_t[:, None]
        z_loc = gamma_loc[:, :, None] * z_loc + k[:, t, None, :]
        n_loc = (
            w_loc[:, t, :, None]
            * (q[:, t, None, :, None] * S_loc).sum(dim=2)
        ).sum(dim=1)
        d_loc = (w_loc[:, t] * (q[:, t, None, :] * z_loc).sum(dim=2)).sum(dim=1)

        ck_t = ck[:, t].long()
        w_mask = F.one_hot(ck_t, C).float()
        eff_g = torch.where(w_mask > 0.5, gamma_cls, 1.0)
        S_cls = eff_g[:, :, None, None] * S_cls + w_mask[:, :, None, None] * kv_t[:, None]
        z_cls = eff_g[:, :, None] * z_cls + w_mask[:, :, None] * k[:, t, None, :]

        cq_t = cq[:, t, :].long()
        S_sel = torch.take_along_dim(S_cls, cq_t[:, :, None, None], dim=1)
        z_sel = torch.take_along_dim(z_cls, cq_t[:, :, None], dim=1)
        o_p = (q[:, t, None, :, None] * S_sel).sum(dim=2)
        d_p = (q[:, t, None, :] * z_sel).sum(dim=2)
        n_cls = (gq[:, t, :, None] * o_p).sum(dim=1)
        d_cls = (gq[:, t, :] * d_p).sum(dim=1)

        nums.append(n_loc + w_cls[:, t, None] * n_cls)
        dens.append(d_loc + w_cls[:, t] * d_cls)

    return (
        torch.stack(nums, dim=1),
        torch.stack(dens, dim=1),
        S_cls,
        z_cls,
        S_loc,
        z_loc,
    )


def _triton_full_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ck: torch.Tensor,
    cq: torch.Tensor,
    gq: torch.Tensor,
    w_loc: torch.Tensor,
    w_cls: torch.Tensor,
    cls_rates: torch.Tensor,
    loc_rates: torch.Tensor,
    H: int,
    chunk_sz: int,
    save_final: bool = True,
):
    BH, T, F_dim = q.shape
    D_dim = v.shape[-1]
    C = cls_rates.shape[1]
    M_loc = loc_rates.shape[1]
    P = cq.shape[-1]

    pad_T = (chunk_sz - (T % chunk_sz)) % chunk_sz
    T_pad = T + pad_T
    nc = T_pad // chunk_sz

    if pad_T > 0:
        q_p = F.pad(q, (0, 0, 0, pad_T))
        k_p = F.pad(k, (0, 0, 0, pad_T))
        v_p = F.pad(v, (0, 0, 0, pad_T))
        ck_p = F.pad(ck, (0, pad_T), value=-1)
        cq_p = F.pad(cq, (0, 0, 0, pad_T), value=-1)
        gq_p = F.pad(gq, (0, 0, 0, pad_T), value=0.0)
        w_loc_p = F.pad(w_loc, (0, 0, 0, pad_T), value=0.0)
        w_cls_p = F.pad(w_cls, (0, pad_T), value=0.0)
    else:
        q_p, k_p, v_p, ck_p, cq_p, gq_p, w_loc_p, w_cls_p = (
            q, k, v, ck, cq, gq, w_loc, w_cls
        )

    q_ch = q_p.view(BH * nc, chunk_sz, F_dim)
    k_ch = k_p.view(BH * nc, chunk_sz, F_dim)
    v_ch = v_p.view(BH * nc, chunk_sz, D_dim)

    W_base = torch.bmm(q_ch, k_ch.transpose(1, 2))
    u_rel = _compute_u_rel_op(ck_p, nc, chunk_sz, C)

    W_tot = FusedIntraFn.apply(
        W_base,
        ck_p.view(BH * nc, chunk_sz),
        cq_p.view(BH * nc, chunk_sz, P),
        gq_p.view(BH * nc, chunk_sz, P),
        u_rel.view(BH * nc, chunk_sz, C),
        w_loc_p.view(BH * nc, chunk_sz, M_loc),
        w_cls_p.view(BH * nc, chunk_sz),
        cls_rates,
        loc_rates,
        nc,
        H,
        C,
        P,
        M_loc,
    )
    num_intra = torch.bmm(W_tot, v_ch).view(BH, T_pad, D_dim)
    den_intra = W_tot.sum(dim=-1).view(BH, T_pad)

    num_cls, den_cls, S_cls_fin, z_cls_fin = ClusteredInterFn.apply(
        q_p, k_p, v_p, ck_p, cq_p, gq_p, u_rel, cls_rates,
        T, H, P, save_final, False, True,
    )
    num_loc, den_loc, S_loc_fin, z_loc_fin = LocalInterFn.apply(
        q_p, k_p, v_p, w_loc_p, loc_rates,
        T, chunk_sz, H, M_loc, save_final, False, True,
    )
    num_tot = (num_intra + num_cls * w_cls_p.unsqueeze(-1) + num_loc)[:, :T]
    den_tot = (den_intra + den_cls * w_cls_p + den_loc)[:, :T]
    return num_tot, den_tot, S_cls_fin, z_cls_fin, S_loc_fin, z_loc_fin


def test_triton_unit_and_grads(device: str):
    print("=" * 96)
    print("[1] TRITON KERNEL UNIT + AUTOGRAD ORACLE (non-aligned T=96, chunk_sz=64)")
    print("=" * 96)
    torch.manual_seed(42)
    B, H, T, F_dim, D_dim, C, P, M_loc, chunk_sz = 2, 4, 96, 32, 16, 6, 2, 2, 64
    BH = B * H

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        q = torch.randn(BH, T, F_dim, device=device, requires_grad=True)
        k = torch.randn(BH, T, F_dim, device=device, requires_grad=True)
        v = torch.randn(BH, T, D_dim, device=device, requires_grad=True)
        ck = torch.randint(0, C, (BH, T), device=device, dtype=torch.int32)
        cq = torch.argsort(torch.rand(BH, T, C, device=device), dim=-1)[
            ..., :P
        ].to(torch.int32)
        gq = F.softmax(
            torch.randn(BH, T, P, device=device), dim=-1
        ).requires_grad_(True)
        bw = F.softmax(torch.randn(BH, T, M_loc + 1, device=device), dim=-1)
        w_loc = bw[..., :M_loc].detach().clone().requires_grad_(True)
        w_cls = bw[..., M_loc].detach().clone().requires_grad_(True)
        cls_r = (
            torch.rand(H, C, device=device) * 0.25 + 0.01
        ).requires_grad_(True)
        loc_r = (
            torch.rand(H, M_loc, device=device) * 0.4 + 0.05
        ).requires_grad_(True)

        clones = tuple(
            t.detach().clone().requires_grad_(True)
            for t in (q, k, v, gq, w_loc, w_cls, cls_r, loc_r)
        )
        q_r, k_r, v_r, gq_r, wl_r, wc_r, cr_r, lr_r = clones

        num_t, den_t, Sc_t, zc_t, Sl_t, zl_t = _triton_full_scan(
            q, k, v, ck, cq, gq, w_loc, w_cls, cls_r, loc_r, H, chunk_sz, True
        )
        num_r, den_r, Sc_r, zc_r, Sl_r, zl_r = _ref_full_scan(
            q_r, k_r, v_r, ck, cq, gq_r, wl_r, wc_r, cr_r, lr_r, H
        )

        w_n = torch.randn_like(num_t)
        w_d = torch.randn_like(den_t)
        grads_t = torch.autograd.grad(
            (num_t * w_n).sum() + (den_t * w_d).sum(),
            (q, k, v, gq, w_loc, w_cls, cls_r, loc_r),
        )
        grads_r = torch.autograd.grad(
            (num_r * w_n).sum() + (den_r * w_d).sum(),
            clones,
        )

        print(f"  fwd num_diff   : {(num_t - num_r).abs().max().item():.3e}")
        print(f"  fwd den_diff   : {(den_t - den_r).abs().max().item():.3e}")
        print(f"  S_cls_diff     : {(Sc_t - Sc_r).abs().max().item():.3e}")
        print(f"  z_cls_diff     : {(zc_t - zc_r).abs().max().item():.3e}")
        print(f"  S_loc_diff     : {(Sl_t - Sl_r).abs().max().item():.3e}")
        print(f"  z_loc_diff     : {(zl_t - zl_r).abs().max().item():.3e}")
        names = (
            "dq", "dk", "dv", "dgq", "dw_loc", "dw_cls", "dcls_r", "dloc_r"
        )
        for gname, gt, gr in zip(names, grads_t, grads_r):
            print(f"  bwd {gname:<10} : {(gt - gr).abs().max().item():.3e}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def test_routing_flips_and_equivalence(device: str):
    print("=" * 96)
    print("[2] TF32 vs FP32 DISSECTION (Routing Flips + Step Equivalence)")
    print("=" * 96)
    cfg = replace(
        Config(),
        attn_type="clustered_linear_simplex",
        block_size=256,
        vocab_size=50304,
    )
    utils.seed_all(cfg.seed)
    m = GPT(cfg).to(device).eval()
    attn = m.blocks[0].attn

    B, T = 2, 256
    x = torch.randn(B, T, cfg.n_embd, device=device)
    prompt = torch.randint(0, cfg.vocab_size, (B, 16), device=device)

    for label, allow_tf32 in (("TF32=True ", True), ("TF32=False", False)):
        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_prec = torch.get_float32_matmul_precision()
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        try:
            *_, ck_f, cq_f, _ = attn._prepare_all(x, torch.float32)
            ck_steps, cq_steps, ys = [], [], []
            st = attn.init_recurrent_state(B, device)
            for t in range(T):
                xt = x[:, t : t + 1, :]
                *_, ck_t, cq_t, _ = attn._prepare_all(xt, torch.float32)
                ck_steps.append(ck_t)
                cq_steps.append(cq_t)
                yt, st = attn.step(xt, st)
                ys.append(yt)
            ck_s = torch.cat(ck_steps, dim=2)
            cq_s = torch.cat(cq_steps, dim=2)
            y_fwd = attn(x, causal=True)
            y_rec = torch.cat(ys, dim=1)

            ck_flips = int((ck_f != ck_s).sum().item())
            cq_flips = int((cq_f != cq_s).any(dim=-1).sum().item())
            layer_diff = (y_fwd - y_rec).abs().max().item()

            y_pre, st_pre = attn.prefill(x[:, :16])
            st_step = attn.init_recurrent_state(B, device)
            ys_pre = []
            for t in range(16):
                yt, st_step = attn.step(x[:, t : t + 1], st_step)
                ys_pre.append(yt)
            pre_out_diff = (y_pre - torch.cat(ys_pre, dim=1)).abs().max().item()
            pre_state_diff = max(
                (st_pre[k] - st_step[k]).abs().max().item()
                for k in st_pre.keys()
            )

            seq = torch.randint(0, cfg.vocab_size, (B, 32), device=device)
            h_fwd, _, _, _ = m(seq)
            st_m = m.init_recurrent_state(B, device)
            hs = []
            for t in range(32):
                ht, st_m = m.step(seq[:, t : t + 1], t, st_m)
                hs.append(ht)
            hidden_diff = (h_fwd - torch.cat(hs, dim=1)).abs().max().item()

            g_fwd, l_fwd = m.generate_forward(prompt, 16, greedy=True)
            g_rec, l_rec = m.generate_recurrent(
                prompt, 16, greedy=True, use_compiled_step=False
            )
            g_match = torch.equal(g_fwd, g_rec)
            g_ldiff = (l_fwd - l_rec).abs().max().item()

            print(
                f"  [{label}] ck_flips={ck_flips}/{B*cfg.n_head*T} | "
                f"cq_flips={cq_flips}/{B*cfg.n_head*T} | "
                f"layer_diff={layer_diff:.2e} | prefill_out={pre_out_diff:.2e} | "
                f"prefill_state={pre_state_diff:.2e} | hidden_diff={hidden_diff:.2e} | "
                f"greedy_match={g_match} (logit_diff={g_ldiff:.2e})"
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.set_float32_matmul_precision(prev_prec)


def _cuda_time_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def test_clustered_stage_breakdown(device: str):
    print("=" * 96)
    print("[3] CLUSTERED ATTENTION STAGE BREAKDOWN & CONTEXT SCALING (fwd | bwd | tot)")
    print("=" * 96)
    base = Config()
    B, T = 64, 256
    cfg = replace(base, attn_type="clustered_linear_simplex", block_size=256)
    attn = ClusteredLinearMetricSimplexAttention(cfg).to(device)
    attn.train()
    x = torch.randn(B, T, cfg.n_embd, device=device, requires_grad=True)

    H, d_k, F_dim = attn.n_head, attn.head_dim, attn.feat_dim
    BH, L_c = B * H, attn.chunk_size
    nc = T // L_c

    def _time_fwd_bwd_eager(fwd_fn, inputs):
        fwd_ms = _cuda_time_ms(fwd_fn)
        loss = fwd_fn()
        bwd_ms = _cuda_time_ms(
            lambda loss=loss: torch.autograd.grad(
                loss, inputs, retain_graph=True, allow_unused=True
            )
        )
        del loss
        return fwd_ms, bwd_ms, fwd_ms + bwd_ms

    prep_fwd, prep_bwd, prep_tot = _time_fwd_bwd_eager(
        lambda: sum(
            t.float().sum() for t in attn._prepare_all(x, torch.float32)[:6]
        ),
        (x,),
    )

    with torch.no_grad():
        q, k, v, _, w_loc, w_cls, loc_rates, cls_rates, ck, cq, gq = (
            attn._prepare_all(x, torch.float32)
        )
    q_bh = q.reshape(BH, T, F_dim).detach().requires_grad_(True)
    k_bh = k.reshape(BH, T, F_dim).detach().requires_grad_(True)
    v_bh = v.reshape(BH, T, d_k).detach().requires_grad_(True)
    gq_bh = gq.reshape(BH, T, attn.P).detach().requires_grad_(True)
    w_loc_bh = w_loc.reshape(BH, T, attn.M_loc).detach().requires_grad_(True)
    w_cls_bh = w_cls.reshape(BH, T).detach().requires_grad_(True)
    loc_r = loc_rates.detach().requires_grad_(True)
    cls_r = cls_rates.detach().requires_grad_(True)
    ck_bh = ck.reshape(BH, T)
    cq_bh = cq.reshape(BH, T, attn.P)

    q_16 = q_bh.to(torch.bfloat16).detach().requires_grad_(True)
    k_16 = k_bh.to(torch.bfloat16).detach().requires_grad_(True)
    v_16 = v_bh.to(torch.bfloat16).detach().requires_grad_(True)

    q_ch = q_bh.view(BH * nc, L_c, F_dim)
    k_ch = k_bh.view(BH * nc, L_c, F_dim)
    wb_fwd, wb_bwd, wb_tot = _time_fwd_bwd_eager(
        lambda: torch.bmm(q_ch, k_ch.transpose(1, 2)).sum(), (q_bh, k_bh)
    )

    urel_ms = _cuda_time_ms(lambda: _compute_u_rel_op(ck_bh, nc, L_c, attn.C))
    u_rel = _compute_u_rel_op(ck_bh, nc, L_c, attn.C)
    W_base = torch.bmm(q_ch, k_ch.transpose(1, 2)).detach().requires_grad_(True)

    intra_fwd, intra_bwd, intra_tot = _time_fwd_bwd_eager(
        lambda: FusedIntraFn.apply(
            W_base,
            ck_bh.view(BH * nc, L_c),
            cq_bh.view(BH * nc, L_c, attn.P),
            gq_bh.view(BH * nc, L_c, attn.P),
            u_rel.view(BH * nc, L_c, attn.C),
            w_loc_bh.view(BH * nc, L_c, attn.M_loc),
            w_cls_bh.view(BH * nc, L_c),
            cls_r,
            loc_r,
            nc,
            H,
            attn.C,
            attn.P,
            attn.M_loc,
        ).sum(),
        (W_base, gq_bh, w_loc_bh, w_cls_bh, cls_r, loc_r),
    )

    loc_fwd, loc_bwd, loc_tot = _time_fwd_bwd_eager(
        lambda: sum(
            t.sum()
            for t in LocalInterFn.apply(
                q_16, k_16, v_16, w_loc_bh, loc_r,
                T, L_c, H, attn.M_loc, False, True, True,
            )[:2]
        ),
        (q_16, k_16, v_16, w_loc_bh, loc_r),
    )

    inter32_fwd, inter32_bwd, inter32_tot = _time_fwd_bwd_eager(
        lambda: sum(
            t.sum()
            for t in ClusteredInterFn.apply(
                q_bh, k_bh, v_bh, ck_bh, cq_bh, gq_bh, u_rel, cls_r,
                T, H, attn.P, False, False, True,
            )[:2]
        ),
        (q_bh, k_bh, v_bh, gq_bh, cls_r),
    )
    inter16_fwd, inter16_bwd, inter16_tot = _time_fwd_bwd_eager(
        lambda: sum(
            t.sum()
            for t in ClusteredInterFn.apply(
                q_16, k_16, v_16, ck_bh, cq_bh, gq_bh, u_rel, cls_r,
                T, H, attn.P, False, True, True,
            )[:2]
        ),
        (q_16, k_16, v_16, gq_bh, cls_r),
    )
    inter16_nd_fwd, inter16_nd_bwd, inter16_nd_tot = _time_fwd_bwd_eager(
        lambda: ClusteredInterFn.apply(
            q_16, k_16, v_16, ck_bh, cq_bh, gq_bh, u_rel, cls_r,
            T, H, attn.P, False, True, False,
        )[0].sum(),
        (q_16, k_16, v_16, gq_bh, cls_r),
    )

    print(f"  Sub-stage @ B={B}, T={T} (single layer eager):")
    print(f"    {'stage':<30} | {'fwd':>7} | {'bwd':>7} | {'tot':>7}")
    print(f"    {'-'*30}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}")
    print(f"    {'compute_u_rel (Triton)':<30} | {urel_ms:5.2f}ms |    n/a  | {urel_ms:5.2f}ms")
    for name, f_ms, b_ms, t_ms in (
        ("_prepare_all", prep_fwd, prep_bwd, prep_tot),
        ("W_base Q@K^T", wb_fwd, wb_bwd, wb_tot),
        ("FusedIntraFn (cls+loc)", intra_fwd, intra_bwd, intra_tot),
        ("LocalInterFn (BF16)", loc_fwd, loc_bwd, loc_tot),
        ("ClusteredInterFn (FP32)", inter32_fwd, inter32_bwd, inter32_tot),
        ("ClusteredInterFn (BF16)", inter16_fwd, inter16_bwd, inter16_tot),
        ("ClusteredInterFn (BF16 no-den)", inter16_nd_fwd, inter16_nd_bwd, inter16_nd_tot),
    ):
        print(f"    {name:<30} | {f_ms:5.2f}ms | {b_ms:5.2f}ms | {t_ms:5.2f}ms")

    print("-" * 108)
    print(
        f"  {'T (B*T=16384)':<14} | {'sdpa (f/b/t)':<16} | "
        f"{'focused (f/b/t)':<16} | {'cls_bf16 (f/b/t)':<16} | "
        f"{'cls_fast (f/b/t)':<16}"
    )
    print("-" * 108)
    for T_len in (64, 256, 512, 1024):
        B_len = 16384 // T_len
        x_t = torch.randn(B_len, T_len, base.n_embd, device=device)
        res = {}
        variants = (
            ("sdpa", CausalSelfAttention, False, False, 2, True),
            ("focused", FocusedLinearMetricSimplexAttention, False, False, 2, True),
            ("cls16", ClusteredLinearMetricSimplexAttention, True, True, 2, True),
            ("cls_fast", ClusteredLinearMetricSimplexAttention, True, True, 0, False),
        )
        for key, cls, use_amp, inter_bf16, m_loc, use_den in variants:
            c_t = replace(
                base,
                block_size=T_len,
                attn_type=key,
                use_bf16=use_amp,
                cls_inter_bf16=inter_bf16,
                attn_local_branches=m_loc,
                cls_use_denom=use_den,
            )
            mod_raw = cls(c_t).to(device)
            mod_raw.train()
            mod = torch.compile(mod_raw)

            def _fwd(m=mod, inp=x_t, amp=use_amp):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    return m(inp)

            def _step(m=mod, m_raw=mod_raw, inp=x_t, amp=use_amp):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    y = m(inp)
                y.sum().backward()
                m_raw.zero_grad(set_to_none=True)

            for _ in range(3):
                _step()
            torch.cuda.synchronize()

            tot_ms = _cuda_time_ms(_step, warmup=2, iters=12)
            fwd_ms = _cuda_time_ms(_fwd, warmup=2, iters=12)
            bwd_ms = max(0.0, tot_ms - fwd_ms)
            res[key] = (fwd_ms, bwd_ms, tot_ms)
            del mod, mod_raw

        def _fmt(t3):
            return f"{t3[0]:4.1f}/{t3[1]:4.1f}/{t3[2]:5.1f}"

        print(
            f"  T={T_len:<4} B={B_len:<4} | "
            f"{_fmt(res['sdpa']):<16} | {_fmt(res['focused']):<16} | "
            f"{_fmt(res['cls16']):<16} | {_fmt(res['cls_fast']):<16}"
        )


def test_long_distance_jacobian(device: str):
    print("=" * 96)
    print("[4] LONG-DISTANCE RECALL SIGNAL (Jacobian ||dy_{T-1} / dx_4|| with distractors)")
    print("=" * 96)
    B, T = 4, 256
    configs = (
        ("focused_linear_simplex", FocusedLinearMetricSimplexAttention, {}),
        ("clustered_denom_M2", ClusteredLinearMetricSimplexAttention, {}),
        (
            "clustered_nodenom_M0",
            ClusteredLinearMetricSimplexAttention,
            {"attn_local_branches": 0, "cls_use_denom": False},
        ),
    )
    for label, cls, extra in configs:
        cfg = replace(Config(), attn_type=label, block_size=T, **extra)
        utils.seed_all(123)
        mod = cls(cfg).to(device).eval()

        x = torch.randn(B, T, cfg.n_embd, device=device) * 0.5
        x[:, T - 1] = x[:, 4]
        x.requires_grad_(True)
        y = mod(x)
        loss = y[:, T - 1].pow(2).sum()
        gx = torch.autograd.grad(loss, x)[0]
        j_early = gx[:, 4].norm(dim=-1).mean().item()
        j_mid = gx[:, T // 2].norm(dim=-1).mean().item()
        j_near = gx[:, T - 2].norm(dim=-1).mean().item()
        print(
            f"  {label:<26} | grad@t=4 (needle): {j_early:.4e} | "
            f"grad@mid: {j_mid:.4e} | grad@near: {j_near:.4e} | "
            f"ratio(needle/mid): {j_early / max(j_mid, 1e-12):.2f}x"
        )


@torch.no_grad()
def test_generation_scaling(device: str):
    print("=" * 96)
    print("[5] GENERATION SCALING (fwd vs compiled rec across prompt+gen lengths)")
    print("=" * 96)
    base = replace(Config(), block_size=512, vocab_size=50304)
    models = {}
    for attn_type in (
        "causal_sdpa",
        "focused_linear_simplex",
        "clustered_linear_simplex",
    ):
        utils.seed_all(base.seed)
        models[attn_type] = GPT(replace(base, attn_type=attn_type)).to(device).eval()

    for B, T_p, G in ((64, 16, 48), (32, 128, 128), (16, 256, 256)):
        prompt = torch.randint(0, base.vocab_size, (B, T_p), device=device)
        print(f"  Config: B={B}, prompt={T_p}, gen={G} (total={T_p + G})")
        for name, m in models.items():
            fwd_ms = _cuda_time_ms(
                lambda m=m, p=prompt, g=G: m.generate_forward(p, g, greedy=True),
                warmup=2,
                iters=4,
            )
            if m.supports_recurrent_step():
                rec_ms = _cuda_time_ms(
                    lambda m=m, p=prompt, g=G: m.generate_recurrent(
                        p, g, greedy=True, use_compiled_step=True
                    ),
                    warmup=2,
                    iters=4,
                )
                print(
                    f"    {name:<26} | fwd={fwd_ms:6.1f} ms | "
                    f"rec={rec_ms:6.1f} ms | speedup={fwd_ms / rec_ms:5.2f}x"
                )
            else:
                print(f"    {name:<26} | fwd={fwd_ms:6.1f} ms | rec=n/a")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"Running Clustered LMSA Dissection Benchmark on {device}")
    test_triton_unit_and_grads(device)
    test_routing_flips_and_equivalence(device)
    test_clustered_stage_breakdown(device)
    test_long_distance_jacobian(device)
    test_generation_scaling(device)


if __name__ == "__main__":
    main()
