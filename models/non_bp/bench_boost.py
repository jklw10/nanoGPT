# models/non_bp/bench_boost.py
"""
Detailed profiler & micro-benchmark for Non-BP Boost stages (S0, R1, R2, R3).

Measures GPU (CUDA event) time, wall time (sync gaps), achieved TFLOP/s & GB/s
vs measured GPU roofline, peak VRAM, cluster padding efficiency, and optimization
opportunity probes (dtype/chunk/fusion/sparse/compile/zero-weight skipping).

Usage:
  python -m models.non_bp.bench_boost
  python -m models.non_bp.bench_boost --ckpt out/nonbp_trained_B64_1000.pt --bench-hbar --bench-solve --profile
  python -m models.non_bp.bench_boost --synthetic --iters 8
"""
import argparse
from dataclasses import replace
from functools import partial
import math
import os
import time

import torch
import torch.nn.functional as F

from models.non_bp.archelpers import (
    ARC_SCALES,
    BOOST_ROUND_SPECS,
    ArcConeSuite,
    BoostSuite,
    KvarsPosTanBank,
    ResidualGlobalNLHead,
    ResidualPosTanBank,
    VocabTargetBasis,
    _arc_ema_with_raw,
    _arc_states_full,
    _build_tan_out_basis,
    _build_views_from_states,
    _compute_arc_ds,
    _cone_seq_inputs,
    _estimate_h_bar,
    _expected_u_from_h,
    _fast_nfeat_eval,
    _flush_cov_grouped,
    _newton_calib_features,
    _relu_rff_phi,
    extract_multi_views,
)
from models.non_bp.backbone import (
    NonBPBackbone,
    NonBPConfig,
    VIEW_KEYS,
    _build_views_flat,
    _extract_views_tidx_pure,
    _maybe_compile,
    load_or_build_sppmi,
)
from models.non_bp.triton_utils import (
    HAS_TRITON,
    bias_softmax_bf16_inplace,
    flash_lse,
    fused_nfeat_ce_bf16,
    fused_nfeat_gh,
    grouped_jac_delta,
    pack_relu_rff_bf16,
    scatter_triu_add,
    weighted_gather_sum,
    weighted_gram_bf16,
)
import parts.utils as utils


# ---------------------------------------------------------------------------
# Timing & Stats Helpers
# ---------------------------------------------------------------------------

def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _stat_dict(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    n = len(s)
    if n == 0:
        return {"med": 0.0, "mean": 0.0, "min": 0.0, "p90": 0.0, "max": 0.0}
    mid = n // 2
    med = s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
    p90 = s[min(n - 1, int(0.9 * (n - 1) + 0.5))]
    return {
        "med": med,
        "mean": sum(s) / n,
        "min": s[0],
        "p90": p90,
        "max": s[-1],
    }


@torch.no_grad()
def _bench(
    fn,
    dev: torch.device,
    warmup: int = 3,
    iters: int = 12,
    setup_fn=None,
) -> dict[str, float]:
    """Returns median/mean/min/p90/max CUDA ms + wall ms + sync gap."""
    for _ in range(warmup):
        if setup_fn is not None:
            setup_fn()
        fn()
    _sync(dev)

    if dev.type != "cuda":
        ws = []
        for _ in range(iters):
            if setup_fn is not None:
                setup_fn()
            t0 = time.perf_counter()
            fn()
            ws.append((time.perf_counter() - t0) * 1000.0)
        st = _stat_dict(ws)
        return {
            "cuda_ms": st["med"],
            "wall_ms": st["med"],
            "gap_ms": 0.0,
            "min_ms": st["min"],
            "p90_ms": st["p90"],
            "max_ms": st["max"],
        }

    cuda_ts = []
    wall_ts = []
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        if setup_fn is not None:
            setup_fn()
        _sync(dev)
        t0 = time.perf_counter()
        ev_s.record()
        fn()
        ev_e.record()
        _sync(dev)
        wall_ts.append((time.perf_counter() - t0) * 1000.0)
        cuda_ts.append(float(ev_s.elapsed_time(ev_e)))

    cs = _stat_dict(cuda_ts)
    ws = _stat_dict(wall_ts)
    return {
        "cuda_ms": cs["med"],
        "wall_ms": ws["med"],
        "gap_ms": ws["med"] - cs["med"],
        "min_ms": cs["min"],
        "p90_ms": cs["p90"],
        "max_ms": cs["max"],
    }


def _fmt_tflops(flops: float, ms: float) -> str:
    if ms <= 0.0 or flops <= 0.0:
        return "   --  "
    tf = (flops / (ms * 1e-3)) / 1e12
    return f"{tf:6.1f}T"


def _fmt_gbps(nbytes: float, ms: float) -> str:
    if ms <= 0.0 or nbytes <= 0.0:
        return "   --  "
    gbps = (nbytes / (ms * 1e-3)) / 1e9
    return f"{gbps:6.0f}G"


def _print_header(title: str):
    print(f"\n{'=' * 100}")
    print(f" {title}")
    print(f"{'=' * 100}")


def _print_timing_table(rows: list[dict], total_ms: float | None = None):
    print(
        f"{'Stage / Op':<40} | {'cuda_ms':>8} | {'wall_ms':>8} | {'gap':>6} | "
        f"{'p90':>7} | {'%tot':>6} | {'FLOP/s':>7} | {'BW':>7}"
    )
    print("-" * 100)
    for r in rows:
        if r.get("sep"):
            print("-" * 100)
            continue
        pct = f"{100.0 * r['cuda_ms'] / total_ms:5.1f}%" if (total_ms and total_ms > 0) else "  --  "
        print(
            f"{r['name']:<40} | {r['cuda_ms']:8.3f} | {r['wall_ms']:8.3f} | {r['gap_ms']:6.2f} | "
            f"{r['p90_ms']:7.3f} | {pct:>6} | {_fmt_tflops(r.get('flops', 0.0), r['cuda_ms']):>7} | "
            f"{_fmt_gbps(r.get('bytes', 0.0), r['cuda_ms']):>7}"
        )


def _peak_mem_str(dev: torch.device) -> str:
    if dev.type != "cuda":
        return "cpu"
    return (
        f"alloc={torch.cuda.memory_allocated(dev) / 1e9:.2f}GB "
        f"peak={torch.cuda.max_memory_allocated(dev) / 1e9:.2f}GB "
        f"reserved={torch.cuda.memory_reserved(dev) / 1e9:.2f}GB"
    )


# ---------------------------------------------------------------------------
# GPU Info & Empirical Roofline Probe
# ---------------------------------------------------------------------------

@torch.no_grad()
def _probe_roofline(dev: torch.device) -> dict[str, float]:
    _print_header("ENVIRONMENT & GPU ROOFLINE PROBE")
    triton_ver = "none"
    if HAS_TRITON:
        try:
            import triton
            triton_ver = triton.__version__
        except Exception:
            triton_ver = "installed"
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Triton: {triton_ver} (HAS_TRITON={HAS_TRITON})")
    print(
        f"TF32 matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"cudnn={torch.backends.cudnn.allow_tf32} "
        f"precision={torch.get_float32_matmul_precision()}"
    )
    if dev.type != "cuda":
        print("Device: CPU (skipping GPU roofline)")
        return {"bf16_tflops": 0.0, "fp32_tflops": 0.0, "gbps": 0.0}

    prop = torch.cuda.get_device_properties(dev)
    print(
        f"GPU: {prop.name} | SMs={prop.multi_processor_count} | "
        f"VRAM={prop.total_memory / 1e9:.2f}GB | cc={prop.major}.{prop.minor}"
    )

    M = 4096
    A_bf = torch.randn((M, M), device=dev, dtype=torch.bfloat16)
    B_bf = torch.randn((M, M), device=dev, dtype=torch.bfloat16)
    r_bf = _bench(lambda: A_bf @ B_bf, dev, warmup=4, iters=12)
    bf16_tflops = (2.0 * M * M * M / (r_bf["cuda_ms"] * 1e-3)) / 1e12

    A_fp = torch.randn((M, M), device=dev, dtype=torch.float32)
    B_fp = torch.randn((M, M), device=dev, dtype=torch.float32)
    r_fp = _bench(lambda: A_fp @ B_fp, dev, warmup=4, iters=12)
    fp32_tflops = (2.0 * M * M * M / (r_fp["cuda_ms"] * 1e-3)) / 1e12

    del A_bf, B_bf, A_fp, B_fp
    n_bytes = 256 * 1024 * 1024
    x_bw = torch.empty((n_bytes // 4,), device=dev, dtype=torch.float32)
    y_bw = torch.empty_like(x_bw)
    r_bw = _bench(lambda: y_bw.copy_(x_bw), dev, warmup=4, iters=16)
    gbps = ((2.0 * n_bytes) / (r_bw["cuda_ms"] * 1e-3)) / 1e9
    del x_bw, y_bw
    torch.cuda.empty_cache()

    print(
        f"Measured roofline: bf16_gemm={bf16_tflops:.1f} TFLOP/s ({r_bf['cuda_ms']:.2f}ms) | "
        f"fp32/tf32_gemm={fp32_tflops:.1f} TFLOP/s ({r_fp['cuda_ms']:.2f}ms) | "
        f"copy_bw={gbps:.0f} GB/s ({r_bw['cuda_ms']:.2f}ms)"
    )
    return {"bf16_tflops": bf16_tflops, "fp32_tflops": fp32_tflops, "gbps": gbps}


# ---------------------------------------------------------------------------
# Model / Fixture Setup (Real Checkpoint OR Fast Synthetic Fallback)
# ---------------------------------------------------------------------------

def _make_synthetic_cone_head(
    name: str,
    basis: VocabTargetBasis,
    input_fn,
    d_cone: int,
    d_tan: int,
    d_out: int,
    d_lin: int,
    d_nl: int,
    K: int,
    seed: int,
):
    from models.non_bp.archelpers import SpecializedConeHead, _GlobalRidgeHead

    dev = basis.dev
    g = torch.Generator(device=dev).manual_seed(seed)
    h = SpecializedConeHead.__new__(SpecializedConeHead)
    h.name = name
    h.basis = basis
    h.input_fn = input_fn
    h.dev = dev
    h.d_u = basis.d_u
    h.d_tan = d_tan
    h.d_out = d_out
    h.d_lin = d_lin
    h.d_nl = d_nl
    h.seed = seed
    h.tau = 0.05
    h.blend_w = (0.15, 0.90)
    h.lin_bf = torch.randn((K, d_cone), generator=g, device=dev).bfloat16().contiguous()
    h.prec_bf = torch.rand((K, d_cone), generator=g, device=dev).bfloat16().contiguous()
    h.bias_f = torch.zeros((K,), device=dev, dtype=torch.float32)
    h.W_nl_bf = F.normalize(torch.randn((d_nl, d_lin), generator=g, device=dev), dim=-1).bfloat16().contiguous()

    nl = _GlobalRidgeHead.__new__(_GlobalRidgeHead)
    nl.d_in, nl.d_u, nl.dev = d_lin + d_nl, h.d_u, dev
    nl.M_bf = (torch.randn((d_lin + d_nl, h.d_u), generator=g, device=dev) * 0.01).bfloat16().contiguous()
    nl.mu_x_f = torch.zeros((d_lin + d_nl,), device=dev, dtype=torch.float32)
    h.nl_head = nl

    bank = KvarsPosTanBank.__new__(KvarsPosTanBank)
    bank.K, bank.basis, bank.d_u, bank.d_tan, bank.d_out, bank.dev = K, basis, h.d_u, d_tan, d_out, dev
    bank.W_tan_lin_bf = (torch.randn((K, h.d_u), generator=g, device=dev) * 0.05).bfloat16().contiguous()
    bank.mu_tan_bf = torch.zeros((K, d_tan), device=dev, dtype=torch.bfloat16)
    bank.J_tan_bf = (torch.randn((K, d_tan, d_out), generator=g, device=dev) * 0.01).bfloat16().contiguous()
    bank.Q_out_f = F.normalize(torch.randn((h.d_u, d_out), generator=g, device=dev), dim=0).contiguous()
    bank.a_tan = 0.15
    bank.U_out_bf = None
    h.bank = bank
    return h


def _clone_bank_fresh_acc(src: ResidualPosTanBank, U_out_bf: torch.Tensor) -> ResidualPosTanBank:
    """Clone routing weights from a solved bank with fresh observation accumulators."""
    dev = src.dev
    b = ResidualPosTanBank.__new__(ResidualPosTanBank)
    b.name = src.name
    b.basis = src.basis
    b.dev = dev
    b.d_u = src.d_u
    b.K = src.K
    b.d_tan = src.d_tan
    b.d_out = src.d_out
    b.m_top = src.m_top
    b.tau = src.tau
    b.Q_out_f = src.Q_out_f
    b.U_out_bf = U_out_bf
    b.kv_mu_inv_v_T_f = src.kv_mu_inv_v_T_f
    b.kv_inv_v_T_f = src.kv_inv_v_T_f
    b.kv_half_bias = src.kv_half_bias
    b.kv_Q_r1_T_f = src.kv_Q_r1_T_f
    b.kv_mq = src.kv_mq

    triu_r, triu_c = torch.triu_indices(b.d_tan, b.d_tan, device=dev)
    b.triu_r, b.triu_c = triu_r, triu_c
    b.triu_flat = (triu_r * b.d_tan + triu_c).contiguous()
    b.triu_diag_idx = torch.nonzero(triu_r == triu_c, as_tuple=False).squeeze(1)

    b.cnt = torch.zeros((b.K,), device=dev, dtype=torch.float32)
    b.cnt2 = torch.zeros((b.K,), device=dev, dtype=torch.float32)
    b.cnt_cov = torch.zeros((b.K,), device=dev, dtype=torch.float32)
    b.sum_u = torch.zeros((b.K, b.d_u), device=dev, dtype=torch.float32)
    b.sum_x = torch.zeros((b.K, b.d_tan), device=dev, dtype=torch.float32)
    b.sum_uo = torch.zeros((b.K, b.d_out), device=dev, dtype=torch.float32)
    b.sum_xx = torch.zeros((b.K, b.triu_flat.numel()), device=dev, dtype=torch.float32)
    b.sum_xu = torch.zeros((b.K, b.d_tan, b.d_out), device=dev, dtype=torch.float32)
    b._bx, b._bu, b._bi, b._bw = [], [], [], []
    b._buf_toks = 0

    b.W_pos_bf = src.W_pos_bf
    b.mu_x_bf = src.mu_x_bf
    b.J_bf = src.J_bf
    b.a_pos = src.a_pos
    b.a_jac = src.a_jac
    return b


def _make_synthetic_r_bank(
    name: str,
    basis: VocabTargetBasis,
    Q_out_f: torch.Tensor,
    U_out_bf: torch.Tensor,
    d_route: int,
    d_tan: int,
    K: int,
    seed: int,
    with_rank1: bool = True,
) -> ResidualPosTanBank:
    dev = basis.dev
    g = torch.Generator(device=dev).manual_seed(seed)
    b = ResidualPosTanBank.__new__(ResidualPosTanBank)
    b.name = name
    b.basis = basis
    b.dev = dev
    b.d_u = basis.d_u
    b.K = K
    b.d_tan = d_tan
    b.d_out = Q_out_f.shape[1]
    b.m_top = 4
    b.tau = 0.04
    b.Q_out_f = Q_out_f
    b.U_out_bf = U_out_bf

    b.kv_mu_inv_v_T_f = torch.randn((d_route, K), generator=g, device=dev).contiguous()
    b.kv_inv_v_T_f = torch.rand((d_route, K), generator=g, device=dev).contiguous()
    b.kv_half_bias = torch.zeros((1, K), device=dev, dtype=torch.float32)
    if with_rank1:
        b.kv_Q_r1_T_f = torch.randn((d_route, K), generator=g, device=dev).contiguous()
        b.kv_mq = torch.zeros((1, K), device=dev, dtype=torch.float32)
    else:
        b.kv_Q_r1_T_f = None
        b.kv_mq = None

    triu_r, triu_c = torch.triu_indices(d_tan, d_tan, device=dev)
    b.triu_r, b.triu_c = triu_r, triu_c
    b.triu_flat = (triu_r * d_tan + triu_c).contiguous()
    b.triu_diag_idx = torch.nonzero(triu_r == triu_c, as_tuple=False).squeeze(1)

    b.cnt = torch.zeros((K,), device=dev, dtype=torch.float32)
    b.cnt2 = torch.zeros((K,), device=dev, dtype=torch.float32)
    b.cnt_cov = torch.zeros((K,), device=dev, dtype=torch.float32)
    b.sum_u = torch.zeros((K, b.d_u), device=dev, dtype=torch.float32)
    b.sum_x = torch.zeros((K, d_tan), device=dev, dtype=torch.float32)
    b.sum_uo = torch.zeros((K, b.d_out), device=dev, dtype=torch.float32)
    b.sum_xx = torch.zeros((K, b.triu_flat.numel()), device=dev, dtype=torch.float32)
    b.sum_xu = torch.zeros((K, d_tan, b.d_out), device=dev, dtype=torch.float32)
    b._bx, b._bu, b._bi, b._bw = [], [], [], []
    b._buf_toks = 0

    b.W_pos_bf = (torch.randn((K, b.d_u), generator=g, device=dev) * 0.02).bfloat16().contiguous()
    b.mu_x_bf = torch.zeros((K, d_tan), device=dev, dtype=torch.bfloat16)
    b.J_bf = (torch.randn((K, d_tan, b.d_out), generator=g, device=dev) * 0.01).bfloat16().contiguous()
    b.a_pos = 0.08
    b.a_jac = 0.10
    return b


def _load_fixture(args):
    base_cfg = NonBPConfig()
    dev = torch.device(base_cfg.device)
    use_synth = args.synthetic or (not os.path.exists(args.ckpt))
    if not args.synthetic and not os.path.exists(args.ckpt):
        print(f"[WARN] Checkpoint {args.ckpt} not found; falling back to --synthetic mode.")

    if not use_synth:
        _, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
        cfg = replace(
            base_cfg,
            vocab_size=V_sz,
            block_size=args.block_size or base_cfg.block_size,
            boost_fit_bs=args.batch_size or base_cfg.boost_fit_bs,
            boost_stride=args.stride or base_cfg.boost_stride,
            sppmi_cache_path=args.sppmi,
        )
        sppmi_uv = load_or_build_sppmi(cfg, V_sz)
        m = NonBPBackbone(cfg, sppmi_uv)
        m.load_checkpoint(args.ckpt)
        uni_p = (m.uni_cnt / m.uni_cnt.sum().clamp(min=1.0)).contiguous()
        gb_fit = utils.get_get_batch(cfg.block_size, cfg.boost_fit_bs, cfg.dataset, cfg.device)
        utils.seed_all(cfg.seed + 777)
        if m.arc_suite is not None:
            print(
                f"[FIXTURE] Loaded real checkpoint: V={V_sz}, d_u={m.arc_suite.basis.d_u}, "
                f"has_boost_suite={m.boost_suite is not None}"
            )
        if m.boost_suite is not None:
            ws = [round(float(x), 3) for x in m.boost_suite.w_final.tolist()]
            print(f"[FIXTURE] BoostSuite w_final={ws}")
        return cfg, m, uni_p, gb_fit, False

    # Fast synthetic fixture matching exact production shapes
    V_sz = base_cfg.vocab_size
    cfg = replace(
        base_cfg,
        vocab_size=V_sz,
        block_size=args.block_size or base_cfg.block_size,
        boost_fit_bs=args.batch_size or base_cfg.boost_fit_bs,
        boost_stride=args.stride or base_cfg.boost_stride,
    )
    g = torch.Generator(device=dev).manual_seed(cfg.seed)
    U_sem = F.normalize(torch.randn((V_sz, cfg.d_rand), generator=g, device=dev), dim=-1)
    V_sem = F.normalize(torch.randn((V_sz, cfg.d_rand), generator=g, device=dev), dim=-1)
    m = NonBPBackbone(cfg, (U_sem, V_sem))
    m.uni_cnt = torch.rand((V_sz,), generator=g, device=dev) * 100.0 + 1.0
    uni_p = (m.uni_cnt / m.uni_cnt.sum().clamp(min=1.0)).contiguous()

    basis = VocabTargetBasis(m.U_sem, m.V_sem, m.E_rand, uni_p, embed_dim=cfg.arc_embed_dim, seed=cfg.seed + 11)
    dr, dg = cfg.d_rand, 16
    suite = ArcConeSuite(basis, None, seed=cfg.seed + 42, basis_seed=cfg.seed + 11)
    suite.heads = {
        "Cone_End": _make_synthetic_cone_head("Cone_End", basis, ArcConeSuite.INPUT_FNS["Cone_End"], 2 * dr, 2 * dr, 128, 2 * dr, 1024, 1494, 1),
        "Cone_Seq": _make_synthetic_cone_head("Cone_Seq", basis, ArcConeSuite.INPUT_FNS["Cone_Seq"], 6 * dr + dg, 5 * dr + dg, 128, 15 * dr + dg, 1024, 767, 2),
        "Cone_Class": _make_synthetic_cone_head("Cone_Class", basis, ArcConeSuite.INPUT_FNS["Cone_Class"], 3 * dr + dg, 3 * dr + dg, 128, 10 * dr + dg, 768, 384, 3),
        "Cone_Skip": _make_synthetic_cone_head("Cone_Skip", basis, ArcConeSuite.INPUT_FNS["Cone_Skip"], 4 * dr + dg, 3 * dr + dg, 128, 12 * dr + dg, 768, 505, 4),
    }
    suite.all_w = (0.185, 0.861, 0.0, 0.0)
    m.arc_suite = suite
    m.boost_suite = None

    def _synth_gb(split: str, block_t: int):
        bx = torch.randint(0, V_sz, (cfg.boost_fit_bs, block_t), device=dev, dtype=torch.long)
        by = torch.randint(0, V_sz, (cfg.boost_fit_bs, block_t), device=dev, dtype=torch.long)
        return bx, by

    print(f"[FIXTURE] Synthetic fixture: V={V_sz}, d_u={basis.d_u}, B={cfg.boost_fit_bs}, T={cfg.block_size}, stride={cfg.boost_stride}")
    return cfg, m, uni_p, _synth_gb, True


# ---------------------------------------------------------------------------
# Detailed _flush_cov_grouped Decomposition & Padding Stats
# ---------------------------------------------------------------------------

@torch.no_grad()
def _analyze_flush_cov(bank: ResidualPosTanBank, dev: torch.device, warmup: int, iters: int):
    bx0, bu0, bi0, bw0 = list(bank._bx), list(bank._bu), list(bank._bi), list(bank._bw)
    K, d_tan = bank.K, bank.d_tan
    triu_flat = bank.triu_flat

    # Stats on cluster balance and padding waste
    idx_all = torch.cat(bi0, dim=0)
    k_flat = idx_all.reshape(-1)
    counts = torch.bincount(k_flat, minlength=K)
    active_k = torch.nonzero(counts > 0, as_tuple=False).squeeze(1)
    c_act = counts[active_k]
    perm = torch.argsort(c_act, descending=True)
    c_list = c_act[perm].tolist()
    n_act = len(c_list)
    useful = sum(c_list)
    padded = 0
    n_loops = 0
    gs = 0
    while gs < n_act:
        L_raw = c_list[gs]
        L_max = max(32, 1 << (L_raw - 1).bit_length()) if L_raw <= 4096 else ((L_raw + 511) // 512) * 512
        ge = min(n_act, gs + max(1, min(128, 32768 // max(1, L_max))))
        padded += (ge - gs) * L_max
        n_loops += 1
        gs = ge
    eff = 100.0 * useful / max(1, padded)
    c_sorted = sorted(c_list)
    print(
        f"  [flush_cov stats] toks={idx_all.shape[0]} m_top={idx_all.shape[1]} active_K={n_act}/{K} "
        f"cnt=[min={c_sorted[0]}, med={c_sorted[n_act // 2]}, p90={c_sorted[int(0.9 * (n_act - 1))]}, max={c_sorted[-1]}] "
        f"bmm_iters={n_loops} pad_eff={eff:.1f}% ({useful:,}/{padded:,})"
    )

    def _run_full():
        _flush_cov_grouped(
            bank.sum_xx, bank.sum_xu,
            (list(bx0), list(bu0), list(bi0), list(bw0)),
            K, d_tan, dev, triu_flat=triu_flat,
        )

    r_full = _bench(_run_full, dev, warmup=warmup, iters=iters)

    # Fine-grained breakdown (single pass averaged across `iters`)
    parts = {
        "cat_prep": [],
        "argsort_k": [],
        "gather_XR": [],
        "bincount_sync_sort": [],
        "bmm_xx_xu": [],
        "index_add_triu": [],
    }
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)] if dev.type == "cuda" else None
    t_marks = [0.0] * 7

    for it in range(warmup + iters):
        _sync(dev)
        if ev is not None:
            ev[0].record()
        else:
            t_marks[0] = time.perf_counter()

        X_buf = bx0[0] if len(bx0) == 1 else torch.cat(bx0, dim=0)
        R_buf = bu0[0] if len(bu0) == 1 else torch.cat(bu0, dim=0)
        idx_buf = bi0[0] if len(bi0) == 1 else torch.cat(bi0, dim=0)
        w_buf = bw0[0] if len(bw0) == 1 else torch.cat(bw0, dim=0)
        N_b, M_top = idx_buf.shape
        k_fl = idx_buf.reshape(-1)
        sw_fl = w_buf.reshape(-1).clamp(min=0.0).sqrt().bfloat16()
        n_fl = torch.arange(N_b, device=dev, dtype=torch.long).repeat_interleave(M_top)

        if ev is not None:
            ev[1].record()
        else:
            t_marks[1] = time.perf_counter()

        order = torch.argsort(k_fl)
        k_s, n_s, sw_s = k_fl[order], n_fl[order], sw_fl[order]

        if ev is not None:
            ev[2].record()
        else:
            t_marks[2] = time.perf_counter()

        X_s = X_buf[n_s] * sw_s.unsqueeze(1)
        R_s = R_buf[n_s] * sw_s.unsqueeze(1)

        if ev is not None:
            ev[3].record()
        else:
            t_marks[3] = time.perf_counter()

        cnts = torch.bincount(k_s, minlength=K)
        starts = torch.cumsum(cnts, dim=0) - cnts
        act_k = torch.nonzero(cnts > 0, as_tuple=False).squeeze(1)
        ca = cnts[act_k]
        pm = torch.argsort(ca, descending=True)
        act_k, ca = act_k[pm], ca[pm]
        cl = ca.tolist()
        na, M_tot = len(cl), k_s.numel()

        if ev is not None:
            ev[4].record()
        else:
            t_marks[4] = time.perf_counter()

        t_bmm = 0.0
        t_idx = 0.0
        gs_i = 0
        while gs_i < na:
            Lr = cl[gs_i]
            Lm = max(32, 1 << (Lr - 1).bit_length()) if Lr <= 4096 else ((Lr + 511) // 512) * 512
            ge_i = min(na, gs_i + max(1, min(128, 32768 // max(1, Lm))))
            ks_sub, cnts_sub = act_k[gs_i:ge_i], ca[gs_i:ge_i]
            ar_l = torch.arange(Lm, device=dev)
            valid = ar_l.unsqueeze(0) < cnts_sub.unsqueeze(1)
            src_pos = (starts[ks_sub].unsqueeze(1) + ar_l.unsqueeze(0)).clamp(max=M_tot - 1)
            m_v = valid.unsqueeze(2).to(X_s.dtype)

            e0 = torch.cuda.Event(enable_timing=True) if ev is not None else None
            e1 = torch.cuda.Event(enable_timing=True) if ev is not None else None
            e2 = torch.cuda.Event(enable_timing=True) if ev is not None else None
            if e0 is not None:
                e0.record()
            else:
                tt0 = time.perf_counter()
            X_pad = X_s[src_pos] * m_v
            X_T = X_pad.transpose(1, 2)
            tt_blk = torch.bmm(X_T, X_pad).float()
            tr_blk = torch.bmm(X_T, R_s[src_pos] * m_v).float()
            if e1 is not None:
                e1.record()
            else:
                tt1 = time.perf_counter()
            if tt_blk.is_cuda and HAS_TRITON:
                scatter_triu_add(bank.sum_xx, ks_sub, tt_blk, triu_flat)
            else:
                bank.sum_xx.index_add_(0, ks_sub, tt_blk.reshape(ks_sub.numel(), d_tan * d_tan)[:, triu_flat])
            bank.sum_xu.index_add_(0, ks_sub, tr_blk)
            if e2 is not None:
                e2.record()
                _sync(dev)
                t_bmm += float(e0.elapsed_time(e1))
                t_idx += float(e1.elapsed_time(e2))
            else:
                tt2 = time.perf_counter()
                t_bmm += (tt1 - tt0) * 1000.0
                t_idx += (tt2 - tt1) * 1000.0
            gs_i = ge_i

        if it >= warmup:
            if ev is not None:
                parts["cat_prep"].append(float(ev[0].elapsed_time(ev[1])))
                parts["argsort_k"].append(float(ev[1].elapsed_time(ev[2])))
                parts["gather_XR"].append(float(ev[2].elapsed_time(ev[3])))
                parts["bincount_sync_sort"].append(float(ev[3].elapsed_time(ev[4])))
            else:
                parts["cat_prep"].append((t_marks[1] - t_marks[0]) * 1000.0)
                parts["argsort_k"].append((t_marks[2] - t_marks[1]) * 1000.0)
                parts["gather_XR"].append((t_marks[3] - t_marks[2]) * 1000.0)
                parts["bincount_sync_sort"].append((t_marks[4] - t_marks[3]) * 1000.0)
            parts["bmm_xx_xu"].append(t_bmm)
            parts["index_add_triu"].append(t_idx)

    rows = []
    for k, v in parts.items():
        st = _stat_dict(v)
        rows.append({"name": f"  flush.{k}", "cuda_ms": st["med"], "wall_ms": st["med"], "gap_ms": 0.0, "p90_ms": st["p90"]})
    rows.append({"sep": True})
    rows.append({"name": "  flush_cov TOTAL (1 flush / 4 steps)", **r_full})
    rows.append({
        "name": "  flush_cov AMORTIZED (/4 steps)",
        "cuda_ms": r_full["cuda_ms"] / 4.0,
        "wall_ms": r_full["wall_ms"] / 4.0,
        "gap_ms": r_full["gap_ms"] / 4.0,
        "p90_ms": r_full["p90_ms"] / 4.0,
    })
    _print_timing_table(rows, total_ms=r_full["cuda_ms"])
    return r_full


# ---------------------------------------------------------------------------
# Main Boost Breakdown Benchmarks
# ---------------------------------------------------------------------------

@torch.no_grad()
def _bench_shared_front(m, cfg, uni_p, gb_fit, bx, by, t_idx, dev, warmup, iters):
    _print_header("A. SHARED FRONT-END: DATA + VIEWS + BASE ARC CONE SUITE")
    B, T = bx.shape
    N = B * t_idx.numel()
    suite = m.arc_suite
    basis = suite.basis
    d_u = basis.d_u
    V = basis.U_c_bf.shape[0]
    print(f"Shape: B={B}, T={T}, stride={cfg.boost_stride} -> N={N} tokens/step | d_u={d_u}, V={V}")

    rows = []
    r_gb = _bench(lambda: gb_fit("train", T), dev, warmup=warmup, iters=iters)
    rows.append({"name": "gb_fit('train', T)", **r_gb})

    # extract_multi_views breakdown
    e_0_full = m.E_base[bx]
    u_0_full = F.normalize(m.U_sem[bx].float(), dim=-1)
    r_emv = _bench(lambda: extract_multi_views(m, bx, uni_p, t_idx=t_idx), dev, warmup=warmup, iters=iters)
    rows.append({"name": "extract_multi_views (full)", **r_emv})

    r_ds = _bench(lambda: _compute_arc_ds(e_0_full, bx, uni_p), dev, warmup=warmup, iters=iters)
    ds, ds_geo, ds_ema, s_arc, Dm, ml, Wb = _compute_arc_ds(e_0_full, bx, uni_p)
    r_ema_e = _bench(lambda: _arc_ema_with_raw(e_0_full, ds, ARC_SCALES, D_mat=Dm, mask_le=ml, W_buf=Wb), dev, warmup=warmup, iters=iters)
    r_ema_u = _bench(lambda: _arc_ema_with_raw(u_0_full, ds, ARC_SCALES[:3], D_mat=Dm, mask_le=ml, W_buf=Wb), dev, warmup=warmup, iters=iters)
    hl, h0p, _ = _arc_ema_with_raw(e_0_full, ds, ARC_SCALES, D_mat=Dm, mask_le=ml, W_buf=Wb)
    hsl, hs0p, _ = _arc_ema_with_raw(u_0_full, ds, ARC_SCALES[:3], D_mat=Dm, mask_le=ml, W_buf=Wb)
    v_0_sub = F.normalize(m.E_val_dmh[bx[:, t_idx]].float(), dim=-1)
    r_bv = _bench(
        lambda: _build_views_from_states(
            e_0_full[:, t_idx], v_0_sub, u_0_full[:, t_idx], h0p[:, t_idx],
            [h[:, t_idx] for h in hl], hs0p[:, t_idx], [h[:, t_idx] for h in hsl],
            s_arc[:, t_idx], ds[:, t_idx], ds_geo[:, t_idx], ds_ema[:, t_idx],
        ),
        dev, warmup=warmup, iters=iters,
    )
    rows.append({"name": "  ├─ _compute_arc_ds", **r_ds})
    rows.append({"name": "  ├─ _arc_ema_with_raw(e_0, 4 scales)", **r_ema_e})
    rows.append({"name": "  ├─ _arc_ema_with_raw(u_0, 3 scales)", **r_ema_u})
    rows.append({"name": "  └─ _build_views_from_states", **r_bv})

    vw = extract_multi_views(m, bx, uni_p, t_idx=t_idx)
    vf = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
    y = by[:, t_idx].reshape(-1)
    rows.append({"sep": True})

    # Base ArcConeSuite breakdown
    r_mbf = _bench(lambda: suite.make_batch_feats(vf), dev, warmup=warmup, iters=iters)
    rows.append({"name": "suite.make_batch_feats (all 4 cones)", **r_mbf})
    fd = suite.make_batch_feats(vf)
    for nm in suite.NAMES:
        head = suite.heads[nm]
        r_hc_f = _bench(lambda _h=head: _h.make_feats(vf), dev, warmup=warmup, iters=iters)
        xc, xt, xl = head.input_fn(vf)
        r_inp = _bench(lambda _h=head: _h.input_fn(vf), dev, warmup=warmup, iters=iters)
        r_rff = _bench(lambda _xl=xl, _h=head: _relu_rff_phi(_xl, _h.W_nl_bf, as_bf16=False), dev, warmup=warmup, iters=iters)
        r_sc = _bench(lambda _xc=xc, _h=head: _h._raw_scores(_xc), dev, warmup=warmup, iters=iters)
        sc = head._raw_scores(xc)
        r_tk = _bench(lambda _sc=sc, _h=head: F.softmax(_h.tau * torch.topk(_sc, k=4, dim=-1).values, dim=-1), dev, warmup=warmup, iters=iters)
        rows.append({"name": f"  ├─ {nm}.make_feats", **r_hc_f})
        rows.append({"name": f"  │   inp={r_inp['cuda_ms']:.2f} rff={r_rff['cuda_ms']:.2f} sc={r_sc['cuda_ms']:.2f} topk={r_tk['cuda_ms']:.2f}", "cuda_ms": 0.0, "wall_ms": 0.0, "gap_ms": 0.0, "p90_ms": 0.0})

    rows.append({"sep": True})
    w_ex = [0.217, 0.940, 0.0, 0.0]
    if m.boost_suite is not None:
        w_ex = [float(x) for x in m.boost_suite.w_final[:4].tolist()]
    tot_h_ms = 0.0
    for i, nm in enumerate(suite.NAMES):
        head = suite.heads[nm]
        f_nm = fd[nm]
        r_hid = _bench(lambda _s=suite, _nm=nm, _fd=fd: _s.hidden_for(_nm, _fd, 0, N), dev, warmup=warmup, iters=iters)
        r_nl = _bench(lambda _h=head, _f=f_nm: _h.nl_head.hidden(_f["phi"]), dev, warmup=warmup, iters=iters)
        r_tn = _bench(lambda _h=head, _f=f_nm: _h.bank.hidden_tan(_f["w_k"], _f["idx_k"], _f["x_tan"]), dev, warmup=warmup, iters=iters)
        tag = f" [w={w_ex[i]:.3f}]" if w_ex[i] == 0.0 else ""
        rows.append({"name": f"hidden_for({nm}){tag}", **r_hid})
        rows.append({"name": f"  ├─ nl_head={r_nl['cuda_ms']:.2f}ms  tan={r_tn['cuda_ms']:.2f}ms", "cuda_ms": 0.0, "wall_ms": 0.0, "gap_ms": 0.0, "p90_ms": 0.0})
        tot_h_ms += r_hid["cuda_ms"]

    rows.append({"sep": True})
    # _expected_u_from_h breakdown
    h_anc = suite.hidden_for("Cone_Seq", fd, 0, N)
    U_bf = basis.U_c_bf
    U_t_bf = U_bf.T.contiguous()
    log_pi = basis.log_pi_f
    r_eu = _bench(lambda: _expected_u_from_h(h_anc, basis, chunk=1024), dev, warmup=warmup, iters=iters)
    # Break down 1 chunk * 8
    n_chk = (N + 1023) // 1024
    h_c = h_anc[:1024].bfloat16()
    r_mm1 = _bench(lambda: (h_c @ U_t_bf).float(), dev, warmup=warmup, iters=iters)
    lg_c = (h_c @ U_t_bf).float() + log_pi.unsqueeze(0)
    r_sm = _bench(lambda: F.softmax(lg_c, dim=-1), dev, warmup=warmup, iters=iters)
    p_c = F.softmax(lg_c, dim=-1)
    r_mm2 = _bench(lambda: p_c.bfloat16() @ U_bf, dev, warmup=warmup, iters=iters)
    fl_eu = 4.0 * N * d_u * V
    by_sm = N * V * (4.0 + 4.0 + 2.0)
    rows.append({"name": "_expected_u_from_h (chunk=1024)", **r_eu, "flops": fl_eu})
    rows.append({
        "name": f"  ├─ mm1(H@U.T).f32 x{n_chk}",
        "cuda_ms": r_mm1["cuda_ms"] * n_chk, "wall_ms": r_mm1["wall_ms"] * n_chk,
        "gap_ms": r_mm1["gap_ms"] * n_chk, "p90_ms": r_mm1["p90_ms"] * n_chk,
        "flops": 2.0 * N * d_u * V,
    })
    rows.append({
        "name": f"  ├─ softmax(fp32) x{n_chk}",
        "cuda_ms": r_sm["cuda_ms"] * n_chk, "wall_ms": r_sm["wall_ms"] * n_chk,
        "gap_ms": r_sm["gap_ms"] * n_chk, "p90_ms": r_sm["p90_ms"] * n_chk,
        "bytes": by_sm,
    })
    rows.append({
        "name": f"  └─ mm2(p.bf16@U) x{n_chk}",
        "cuda_ms": r_mm2["cuda_ms"] * n_chk, "wall_ms": r_mm2["wall_ms"] * n_chk,
        "gap_ms": r_mm2["gap_ms"] * n_chk, "p90_ms": r_mm2["p90_ms"] * n_chk,
        "flops": 2.0 * N * d_u * V,
    })

    mu_anc = _expected_u_from_h(h_anc, basis, chunk=1024)
    r_res = _bench(lambda: (U_bf[y].float() - mu_anc.float()).bfloat16(), dev, warmup=warmup, iters=iters)
    rows.append({"name": "r_bf = (U_bf[y]-mu).bf16", **r_res, "bytes": N * d_u * 6.0})

    front_sum = r_gb["cuda_ms"] + r_emv["cuda_ms"] + r_mbf["cuda_ms"] + tot_h_ms + r_eu["cuda_ms"] + r_res["cuda_ms"]
    _print_timing_table(rows, total_ms=front_sum)
    print(f"Sum of front-end (S0 base before res_nl.observe): {front_sum:.2f} ms/step | {_peak_mem_str(dev)}")
    return vf, y, h_anc, mu_anc, (U_bf[y].float() - mu_anc.float()).bfloat16(), front_sum, {
        "gb": r_gb["cuda_ms"],
        "extract_views": r_emv["cuda_ms"],
        "make_batch_feats": r_mbf["cuda_ms"],
        "arc_hidden_all4": tot_h_ms,
        "expected_u": r_eu["cuda_ms"],
        "residual_sub": r_res["cuda_ms"],
    }


@torch.no_grad()
def _bench_res_nl(m, cfg, vf, r_bf, dev, warmup, iters):
    _print_header("B. BOOST S0: ResidualGlobalNLHead (make_phi, observe, delta_latent)")
    basis = m.arc_suite.basis
    dr, dg = vf["e_0"].shape[-1], vf["g_arc"].shape[-1]
    N, d_u = r_bf.shape
    d_lin = 15 * dr + dg
    d_nl = 2048
    d_in = d_lin + d_nl

    if m.boost_suite is not None:
        res_nl_eval = m.boost_suite.res_nl
    else:
        res_nl_eval = ResidualGlobalNLHead("Res_NL_eval", d_lin, d_nl, basis.U_c_bf, None, None, seed=cfg.seed + 302)
        res_nl_eval.M_spec_bf = (torch.randn((d_in, d_u), device=dev) * 0.01).bfloat16().contiguous()
        res_nl_eval.mu_x_f = torch.zeros((d_in,), device=dev, dtype=torch.float32)

    res_nl_acc = ResidualGlobalNLHead("Res_NL_acc", d_lin, d_nl, basis.U_c_bf, None, None, seed=cfg.seed + 302)
    phi_bf = res_nl_acc.make_phi(vf, as_bf16=True)

    r_cs = _bench(lambda: _cone_seq_inputs(vf), dev, warmup=warmup, iters=iters)
    _, _, xl = _cone_seq_inputs(vf)
    r_rff = _bench(lambda: _relu_rff_phi(xl, res_nl_acc.W_nl_bf, as_bf16=True), dev, warmup=warmup, iters=iters)
    r_phi = _bench(lambda: res_nl_acc.make_phi(vf, as_bf16=True), dev, warmup=warmup, iters=iters)

    def _obs_no_flush():
        res_nl_acc._acc._steps = 0
        res_nl_acc._acc.observe(phi_bf, r_bf)

    r_acc = _bench(_obs_no_flush, dev, warmup=warmup, iters=iters)
    r_xx = _bench(lambda: res_nl_acc._acc.XX_buf.add_((phi_bf.T @ phi_bf).float()), dev, warmup=warmup, iters=iters)
    r_xy = _bench(lambda: res_nl_acc._acc.XY_buf.add_((phi_bf.T @ r_bf).float()), dev, warmup=warmup, iters=iters)
    r_sx = _bench(lambda: (res_nl_acc._acc.sum_x_buf.add_(phi_bf.sum(dim=0, dtype=torch.float32)), res_nl_acc._acc.sum_y_buf.add_(r_bf.sum(dim=0, dtype=torch.float32))), dev, warmup=warmup, iters=iters)
    r_fl = _bench(lambda: (setattr(res_nl_acc._acc, "_steps", 1), res_nl_acc._acc._flush()), dev, warmup=warmup, iters=iters)

    r_dl = _bench(lambda: res_nl_eval.delta_latent(vf, 0, N), dev, warmup=warmup, iters=iters)
    phi_f = res_nl_eval.make_phi(vf, as_bf16=False)
    r_dl_mm = _bench(lambda: ((phi_f - res_nl_eval.mu_x_f.unsqueeze(0)).bfloat16() @ res_nl_eval.M_spec_bf).contiguous(), dev, warmup=warmup, iters=iters)

    fl_xx = 2.0 * d_in * d_in * N
    fl_xy = 2.0 * d_in * d_u * N
    rows = [
        {"name": "res_nl.make_phi (bf16)", **r_phi, "flops": 2.0 * N * d_lin * d_nl},
        {"name": "  ├─ _cone_seq_inputs", **r_cs},
        {"name": "  └─ _relu_rff_phi", **r_rff, "flops": 2.0 * N * d_lin * d_nl},
        {"sep": True},
        {"name": "res_nl._acc.observe (no flush)", **r_acc, "flops": fl_xx + fl_xy},
        {"name": "  ├─ XX_buf.add_((phi.T@phi).f32)", **r_xx, "flops": fl_xx},
        {"name": "  ├─ XY_buf.add_((phi.T@r).f32)", **r_xy, "flops": fl_xy},
        {"name": "  └─ sum_x + sum_y", **r_sx, "bytes": N * (d_in + d_u) * 2.0},
        {"name": "res_nl._acc._flush() (raw, /50)", **r_fl, "bytes": (d_in * d_in + d_in * d_u) * 20.0},
        {"name": "res_nl._acc._flush() AMORT (/50)", "cuda_ms": r_fl["cuda_ms"] / 50.0, "wall_ms": r_fl["wall_ms"] / 50.0, "gap_ms": r_fl["gap_ms"] / 50.0, "p90_ms": r_fl["p90_ms"] / 50.0},
        {"sep": True},
        {"name": "res_nl.delta_latent (R1+ anchor)", **r_dl, "flops": 2.0 * N * (d_lin * d_nl + d_in * d_u)},
        {"name": "  └─ (phi-mu).bf16 @ M_spec_bf", **r_dl_mm, "flops": 2.0 * N * d_in * d_u},
    ]
    _print_timing_table(rows, total_ms=r_phi["cuda_ms"] + r_acc["cuda_ms"])
    return res_nl_eval, {
        "make_phi": r_phi["cuda_ms"],
        "acc_observe": r_acc["cuda_ms"],
        "acc_flush_amort": r_fl["cuda_ms"] / 50.0,
        "delta_latent": r_dl["cuda_ms"],
    }


@torch.no_grad()
def _build_round_banks(m, cfg, vf, r_id, r_names, view_fn, bank_meta, Q_o, U_o):
    basis = m.arc_suite.basis
    if m.boost_suite is not None:
        for rd_id, rd_names, rd_banks, _ in m.boost_suite.r_infos:
            if rd_id == r_id:
                return {nm: _clone_bank_fresh_acc(rd_banks[nm], U_o) for nm in r_names}, True
    pv = view_fn(vf)
    banks = {}
    for nm in r_names:
        lbl, _, s_off = bank_meta[nm]
        banks[nm] = _make_synthetic_r_bank(
            lbl, basis, Q_o, U_o,
            d_route=pv[nm][0].shape[1],
            d_tan=pv[nm][1].shape[1],
            K=cfg.boost_k_base,
            seed=cfg.seed + s_off,
        )
    return banks, False


@torch.no_grad()
def _bench_boost_round(m, cfg, vf, r_bf, r_id, r_names, view_fn, bank_meta, Q_o, U_o, dev, warmup, iters):
    _print_header(f"C{r_id}. BOOST R{r_id}: view_fn + {len(r_names)}x ResidualPosTanBank (observe + flush + hidden)")
    banks, from_ckpt = _build_round_banks(m, cfg, vf, r_id, r_names, view_fn, bank_meta, Q_o, U_o)
    print(f"Banks source: {'checkpoint routing weights (real cluster balance)' if from_ckpt else 'synthetic routing weights'}")

    r_vf = _bench(lambda: view_fn(vf), dev, warmup=warmup, iters=iters)
    pv = view_fn(vf)
    r_ro = _bench(lambda: (r_bf.float() @ Q_o).bfloat16(), dev, warmup=warmup, iters=iters)
    ro_bf = (r_bf.float() @ Q_o).bfloat16()
    N, d_u = r_bf.shape
    d_o = Q_o.shape[1]

    rows = [
        {"name": f"R{r_id} view_fn(vf)", **r_vf},
        {"name": "ro_bf = (r_bf.f32 @ Q_o).bf16", **r_ro, "flops": 2.0 * N * d_u * d_o},
        {"sep": True},
    ]

    tot_obs_ms = 0.0
    tot_flush_amort_ms = 0.0
    tot_hid_ms = 0.0
    first_bank_flush_info = None

    for i_nm, nm in enumerate(r_names):
        b = banks[nm]
        xr, xt = pv[nm]
        d_r, d_t, K = xr.shape[1], xt.shape[1], b.K

        def _obs_step(_b=b, _xr=xr, _xt=xt):
            _b._bx.clear(); _b._bu.clear(); _b._bi.clear(); _b._bw.clear(); _b._buf_toks = 0
            _b.observe(_xr, _xt, r_bf, ro_bf, obs_cov=True)

        r_obs = _bench(_obs_step, dev, warmup=warmup, iters=iters)
        tot_obs_ms += r_obs["cuda_ms"]
        rows.append({"name": f"{nm}.observe (no flush)", **r_obs})

        # Detailed breakdown on first bank of each round
        if i_nm == 0:
            r_rt_sc = _bench(lambda _b=b, _xr=xr: _b._route_scores(_xr), dev, warmup=warmup, iters=iters)
            r_rt = _bench(lambda _b=b, _xr=xr: _b.route(_xr), dev, warmup=warmup, iters=iters)
            w_k, idx_k, _ = b.route(xr)

            def _scat():
                Wk = torch.zeros((N, K), device=dev, dtype=torch.bfloat16)
                Wk.scatter_(1, idx_k, w_k.bfloat16())
                return Wk

            r_scat = _bench(_scat, dev, warmup=warmup, iters=iters)
            Wk = _scat()
            r_cnt2 = _bench(lambda: b.cnt2.scatter_add_(0, idx_k.reshape(-1), w_k.reshape(-1).square()), dev, warmup=warmup, iters=iters)
            r_wu = _bench(lambda: (Wk.T @ r_bf).float(), dev, warmup=warmup, iters=iters)
            xt_bf = xt.bfloat16()
            r_wx = _bench(lambda: (Wk.T @ xt_bf).float(), dev, warmup=warmup, iters=iters)
            r_wo = _bench(lambda: (Wk.T @ ro_bf).float(), dev, warmup=warmup, iters=iters)
            rows.append({"name": f"  ├─ route (d_r={d_r}, K={K})", **r_rt, "flops": 6.0 * N * d_r * K})
            rows.append({"name": "  │   └─ _route_scores (3 fp32 GEMMs)", **r_rt_sc, "flops": 6.0 * N * d_r * K})
            rows.append({"name": "  ├─ W_k zeros + scatter_", **r_scat, "bytes": N * K * 2.0})
            rows.append({"name": "  ├─ cnt2 scatter_add_", **r_cnt2})
            rows.append({"name": f"  ├─ W_k.T @ r_bf ({K}x{N}x{d_u})", **r_wu, "flops": 2.0 * K * N * d_u})
            rows.append({"name": f"  ├─ W_k.T @ xt_bf ({K}x{N}x{d_t})", **r_wx, "flops": 2.0 * K * N * d_t})
            rows.append({"name": f"  └─ W_k.T @ ro_bf ({K}x{N}x{d_o})", **r_wo, "flops": 2.0 * K * N * d_o})

        # Simulate 4 buffered steps for realistic _flush_cov
        b._bx.clear(); b._bu.clear(); b._bi.clear(); b._bw.clear(); b._buf_toks = 0
        w_k, idx_k, _ = b.route(xr)
        xt_bf = xt.bfloat16()
        for _ in range(4):
            b._bx.append(xt_bf); b._bu.append(ro_bf); b._bi.append(idx_k); b._bw.append(w_k)
        b._buf_toks = 4 * N
        bx0, bu0, bi0, bw0 = list(b._bx), list(b._bu), list(b._bi), list(b._bw)
        r_fl = _bench(
            lambda _b=b, _bx0=bx0, _bu0=bu0, _bi0=bi0, _bw0=bw0: _flush_cov_grouped(
                _b.sum_xx, _b.sum_xu, (list(_bx0), list(_bu0), list(_bi0), list(_bw0)),
                _b.K, _b.d_tan, dev, triu_flat=_b.triu_flat,
            ),
            dev, warmup=max(1, warmup // 2), iters=max(4, iters // 2),
        )
        tot_flush_amort_ms += r_fl["cuda_ms"] / 4.0
        rows.append({
            "name": f"  [flush_cov /4] {nm}",
            "cuda_ms": r_fl["cuda_ms"] / 4.0, "wall_ms": r_fl["wall_ms"] / 4.0,
            "gap_ms": r_fl["gap_ms"] / 4.0, "p90_ms": r_fl["p90_ms"] / 4.0,
        })
        if i_nm == 0:
            first_bank_flush_info = (b, r_fl)

        # Hidden (used in subsequent rounds!)
        r_hid = _bench(lambda _b=b, _xr=xr, _xt=xt: _b.hidden(_xr, _xt), dev, warmup=warmup, iters=iters)
        tot_hid_ms += r_hid["cuda_ms"]
        rows.append({"name": f"{nm}.hidden (next round anchor)", **r_hid})
        if i_nm == 0:
            if dev.type == "cuda" and HAS_TRITON:
                r_pos = _bench(lambda _b=b: weighted_gather_sum(_b.W_pos_bf, w_k, idx_k), dev, warmup=warmup, iters=iters)
            else:
                r_pos = _bench(lambda _b=b: (w_k.unsqueeze(2) * _b.W_pos_bf[idx_k].float()).sum(dim=1), dev, warmup=warmup, iters=iters)
            r_jac = _bench(lambda _b=b, _xt=xt: _b._jac_delta(_b.J_bf, _b.mu_x_bf, w_k, idx_k, _xt), dev, warmup=warmup, iters=iters)
            jd = b._jac_delta(b.J_bf, b.mu_x_bf, w_k, idx_k, xt)
            r_proj = _bench(lambda _b=b, _jd=jd: _jd @ _b.Q_out_f.T, dev, warmup=warmup, iters=iters)
            rows.append({"name": f"  ├─ W_pos gather={r_pos['cuda_ms']:.2f}  jac_384={r_jac['cuda_ms']:.2f}  @Q.T={r_proj['cuda_ms']:.2f}", "cuda_ms": 0.0, "wall_ms": 0.0, "gap_ms": 0.0, "p90_ms": 0.0})

    round_obs_tot = r_vf["cuda_ms"] + r_ro["cuda_ms"] + tot_obs_ms + tot_flush_amort_ms
    _print_timing_table(rows, total_ms=round_obs_tot)
    if first_bank_flush_info is not None:
        print(f"\n  Detailed _flush_cov_grouped breakdown for {first_bank_flush_info[0].name}:")
        _analyze_flush_cov(first_bank_flush_info[0], dev, warmup=1, iters=max(3, iters // 2))

    return banks, {
        "view_fn": r_vf["cuda_ms"],
        "ro_proj": r_ro["cuda_ms"],
        "observe_no_flush": tot_obs_ms,
        "flush_cov_amort": tot_flush_amort_ms,
        "hidden_for_next": tot_hid_ms,
    }


# ---------------------------------------------------------------------------
# Optimization Opportunity Probes
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_opportunity_probes(m, cfg, bx, uni_p, t_idx, vf, h_anc, r_bf, res_nl_eval, r1_bank, pv1, r1_name, dev, roofline, warmup, iters):
    _print_header("D. OPTIMIZATION OPPORTUNITY PROBES (what-if speedups)")
    B, T = bx.shape
    N, d_u = r_bf.shape
    basis = m.arc_suite.basis
    V = basis.U_c_bf.shape[0]

    # 1. Exact O(T) Triton EMAs + compiled _build_views_flat vs eager extract_multi_views
    if T <= 512:
        r_eager = _bench(lambda: extract_multi_views(m, bx, uni_p, t_idx=t_idx), dev, warmup=warmup, iters=iters)
        print(f"\n[1] View extraction: eager extract_multi_views={r_eager['cuda_ms']:.2f}ms")
        if dev.type == "cuda":
            try:
                bv_c = _maybe_compile(_build_views_flat, True)
                def _exact_fast():
                    e0f, u0f, ds_, dsg_, dse_, sa_, hl_, h0p_, _, hsl_, hs0p_, _ = _arc_states_full(m, bx, uni_p)
                    return bv_c(
                        e0f[:, t_idx], F.normalize(m.E_val_dmh[bx[:, t_idx]].float(), dim=-1), u0f[:, t_idx],
                        h0p_[:, t_idx], hl_[0][:, t_idx], hl_[1][:, t_idx], hl_[2][:, t_idx], hl_[3][:, t_idx],
                        hs0p_[:, t_idx], hsl_[0][:, t_idx], hsl_[1][:, t_idx], hsl_[2][:, t_idx],
                        sa_[:, t_idx], ds_[:, t_idx], dsg_[:, t_idx], dse_[:, t_idx],
                    )
                r_comp = _bench(_exact_fast, dev, warmup=3, iters=iters)
                print(f"    exact O(T) + compiled _build_views_flat={r_comp['cuda_ms']:.2f}ms  (speedup vs eager: {r_eager['cuda_ms']/max(1e-6, r_comp['cuda_ms']):.2f}x)")
            except Exception as ex:
                print(f"    exact O(T) + compiled _build_views_flat failed: {ex}")

    # 2. _expected_u_from_h chunk sweep + bf16 softmax
    print(f"\n[2] _expected_u_from_h chunk sweep (N={N}, d_u={d_u}, V={V}, FLOPs={4.0*N*d_u*V/1e12:.2f} TF):")
    U_bf = basis.U_c_bf
    U_t_bf = U_bf.T.contiguous()
    log_pi = basis.log_pi_f
    for chk in (512, 1024, 2048, 4096):
        if chk > N:
            continue
        r_c = _bench(lambda _c=chk: _expected_u_from_h(h_anc, basis, chunk=_c), dev, warmup=warmup, iters=iters)
        tf = (4.0 * N * d_u * V / (r_c["cuda_ms"] * 1e-3)) / 1e12
        pct_pk = f" ({100.0 * tf / roofline['bf16_tflops']:.0f}% bf16 peak)" if roofline["bf16_tflops"] > 0 else ""
        print(f"    chunk={chk:<4}: {r_c['cuda_ms']:6.2f} ms | {tf:5.1f} TFLOP/s{pct_pk}")

    # Compare pure matmul floor (no softmax, no fp32 cast)
    def _eu_mm_only():
        for s in range(0, N, 2048):
            e = min(N, s + 2048)
            lg = h_anc[s:e].bfloat16() @ U_t_bf
            _ = lg @ U_bf
    r_mmo = _bench(_eu_mm_only, dev, warmup=warmup, iters=iters)
    print(f"    GEMM-only floor (bf16, chunk=2048, no softmax/cast): {r_mmo['cuda_ms']:6.2f} ms  -> softmax+fp32 overhead ≈ max(0, cur - {r_mmo['cuda_ms']:.2f})ms")

    # 3. res_nl XX_buf / XY_buf cast + add overhead vs raw GEMM
    print("\n[3] res_nl.observe GEMM vs fp32 cast + add_:")
    phi_bf = res_nl_eval.make_phi(vf, as_bf16=True)
    d_in = phi_bf.shape[1]
    XX_buf = torch.zeros((d_in, d_in), device=dev, dtype=torch.float32)
    XX_bf = torch.zeros((d_in, d_in), device=dev, dtype=torch.bfloat16)
    r_xx_cur = _bench(lambda: XX_buf.add_((phi_bf.T @ phi_bf).float()), dev, warmup=warmup, iters=iters)
    r_xx_raw = _bench(lambda: phi_bf.T @ phi_bf, dev, warmup=warmup, iters=iters)
    r_xx_bfadd = _bench(lambda: XX_bf.add_(phi_bf.T @ phi_bf), dev, warmup=warmup, iters=iters)
    tf_raw = (2.0 * d_in * d_in * N / (r_xx_raw["cuda_ms"] * 1e-3)) / 1e12
    print(f"    XX current (.float()+.add_): {r_xx_cur['cuda_ms']:.2f}ms | raw bf16 GEMM: {r_xx_raw['cuda_ms']:.2f}ms ({tf_raw:.1f} TFLOP/s) | bf16 .add_: {r_xx_bfadd['cuda_ms']:.2f}ms")
    print(f"    Symmetric half-FLOP bound (Triton SYRK opportunity): ~{r_xx_raw['cuda_ms'] * 0.5:.2f}ms")
    del XX_buf, XX_bf

    # 4. _route_scores: fp32 vs bf16 vs fused single GEMM
    if r1_bank is not None:
        xr, xt = pv1[r1_name]
        d_r, K = xr.shape[1], r1_bank.K
        print(f"\n[4] ResidualPosTanBank._route_scores (N={N}, d_r={d_r}, K={K}, rank1={r1_bank.kv_Q_r1_T_f is not None}):")
        r_rs_cur = _bench(lambda: r1_bank._route_scores(xr), dev, warmup=warmup, iters=iters)

        # Fused bf16 GEMM: [x, -0.5*x^2, x] @ [mu_inv_v; inv_v; Q_r1]
        W_parts = [r1_bank.kv_mu_inv_v_T_f.bfloat16(), (-0.5 * r1_bank.kv_inv_v_T_f).bfloat16()]
        W_mu_iv_bf = torch.cat(W_parts, dim=0).contiguous()
        q_bf = r1_bank.kv_Q_r1_T_f.bfloat16().contiguous() if r1_bank.kv_Q_r1_T_f is not None else None
        hb = r1_bank.kv_half_bias
        mq = r1_bank.kv_mq

        mu_iv_f = r1_bank.kv_mu_inv_v_T_f
        iv_f = r1_bank.kv_inv_v_T_f
        q_f = r1_bank.kv_Q_r1_T_f

        def _rs_fp32_tf32():
            x_f = xr.float()
            sc = x_f @ mu_iv_f
            sc.sub_(0.5 * ((x_f * x_f) @ iv_f))
            sc.add_(hb)
            if q_f is not None:
                qp = (x_f @ q_f) - mq
                sc.add_(0.5 * (qp * qp))
            return sc

        r_rs_fp32 = _bench(_rs_fp32_tf32, dev, warmup=warmup, iters=iters)
        sc_cur = r1_bank._route_scores(xr)
        sc_fp32 = _rs_fp32_tf32()
        max_err = float((sc_fp32 - sc_cur).abs().max().item())
        print(f"    current (bf16 fused): {r_rs_cur['cuda_ms']:.2f}ms | 3 fp32/tf32 GEMMs: {r_rs_fp32['cuda_ms']:.2f}ms ({r_rs_fp32['cuda_ms']/max(1e-6, r_rs_cur['cuda_ms']):.2f}x) | max_abs_err={max_err:.4f}")

        # 5. Sparse W_k.T @ r_bf vs dense GEMM
        print(f"\n[5] ResidualPosTanBank W_k.T @ r_bf (density={r1_bank.m_top}/{K}={100.0*r1_bank.m_top/K:.2f}%):")
        w_k, idx_k, _ = r1_bank.route(xr)
        Wk = torch.zeros((N, K), device=dev, dtype=torch.bfloat16)
        Wk.scatter_(1, idx_k, w_k.bfloat16())
        r_dense = _bench(lambda: (Wk.T @ r_bf).float(), dev, warmup=warmup, iters=iters)
        r_dense_tot = _bench(
            lambda: (lambda _W: _W.T @ r_bf)(torch.zeros((N, K), device=dev, dtype=torch.bfloat16).scatter_(1, idx_k, w_k.bfloat16())),
            dev, warmup=warmup, iters=iters,
        )
        out_sp = torch.zeros((K, d_u), device=dev, dtype=torch.float32)
        idx_f = idx_k.reshape(-1)
        w_f = w_k.reshape(-1, 1).bfloat16()
        n_rep = torch.arange(N, device=dev).repeat_interleave(r1_bank.m_top)

        def _sp_idx_add():
            out_sp.zero_()
            out_sp.index_add_(0, idx_f, (r_bf[n_rep] * w_f).float())

        r_sp = _bench(_sp_idx_add, dev, warmup=warmup, iters=iters)
        min_bytes = (N * d_u * 2.0) + (N * r1_bank.m_top * d_u * 2.0) + (K * d_u * 4.0)
        print(f"    dense (zeros+scatter+GEMM): {r_dense_tot['cuda_ms']:.2f}ms (GEMM only: {r_dense['cuda_ms']:.2f}ms)")
        print(f"    PyTorch index_add_ (sparse): {r_sp['cuda_ms']:.2f}ms (note: atomic fp32; Triton gather-loop avoids full W_k alloc)")
        if roofline["gbps"] > 0:
            print(f"    DRAM floor @ {roofline['gbps']:.0f}GB/s: {min_bytes / (roofline['gbps'] * 1e6):.2f}ms")

        # 6. _jac_delta chunk sweep
        print(f"\n[6] ResidualPosTanBank._jac_delta chunk sweep (N={N}, d_t={r1_bank.d_tan}, d_o={r1_bank.d_out}):")
        for chk in (384, 1024, 2048, 4096):
            r_j = _bench(lambda _c=chk: r1_bank._jac_delta(r1_bank.J_bf, r1_bank.mu_x_bf, w_k, idx_k, xt, chunk=_c), dev, warmup=warmup, iters=iters)
            print(f"    chunk={chk:<4}: {r_j['cuda_ms']:6.2f} ms")


# ---------------------------------------------------------------------------
# Optional H_bar & Solve Benchmarks
# ---------------------------------------------------------------------------

@torch.no_grad()
def _bench_hbar(m, cfg, uni_p, gb_fit, dev):
    _print_header("E. H_bar ESTIMATION MICRO-BENCHMARK (_estimate_h_bar, n_batches=6)")
    basis = m.arc_suite.basis
    suite = m.arc_suite
    t0 = time.perf_counter()

    def _h_fn(vf_b, N_b):
        fd_b = suite.make_batch_feats(vf_b)
        return 0.217 * suite.hidden_for("Cone_End", fd_b, 0, N_b) + 0.940 * suite.hidden_for("Cone_Seq", fd_b, 0, N_b)

    t_view = t_h = t_eu = t_acc = t_eigh = 0.0
    U_bf = basis.U_c_bf
    d_u = basis.d_u
    H_acc = torch.zeros((d_u, d_u), device=dev, dtype=torch.float64)
    N_tot = 0
    for it in range(6):
        bx, by = gb_fit("train", cfg.block_size)
        t_idx = torch.arange(3 + (it % 4), bx.shape[1], 4, device=dev)
        _sync(dev); s = time.perf_counter()
        vw = extract_multi_views(m, bx, uni_p, t_idx=t_idx)
        vf = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
        y = by[:, t_idx].reshape(-1)
        _sync(dev); t_view += (time.perf_counter() - s) * 1000.0

        s = time.perf_counter()
        h_anc = _h_fn(vf, y.numel())
        _sync(dev); t_h += (time.perf_counter() - s) * 1000.0

        s = time.perf_counter()
        mu_anc = _expected_u_from_h(h_anc, basis)
        r_bf = (U_bf[y].float() - mu_anc.float()).bfloat16()
        _sync(dev); t_eu += (time.perf_counter() - s) * 1000.0

        s = time.perf_counter()
        H_acc.add_((r_bf.T @ r_bf).double())
        N_tot += y.numel()
        _sync(dev); t_acc += (time.perf_counter() - s) * 1000.0

    H_acc.div_(float(max(1, N_tot)))
    H_acc = 0.5 * (H_acc + H_acc.T)
    _sync(dev); s = time.perf_counter()
    _ = torch.linalg.eigh(H_acc)
    _sync(dev); t_eigh = (time.perf_counter() - s) * 1000.0
    tot = t_view + t_h + t_eu + t_acc + t_eigh
    print(
        f"N={N_tot:,} | total={tot:.1f}ms (wall={(time.perf_counter()-t0)*1000:.1f}ms) | "
        f"views={t_view:.1f}ms h_fn={t_h:.1f}ms expected_u={t_eu:.1f}ms r.T@r={t_acc:.1f}ms eigh={t_eigh:.1f}ms"
    )


@torch.no_grad()
def _bench_solve(m, cfg, uni_p, gb_fit, r1_bank: ResidualPosTanBank, pv1, r1_name, vf, r_bf, ro_bf, dev, solve_obs: int):
    _print_header(f"F. SOLVE MICRO-BENCHMARK (ResidualPosTanBank {r1_bank.name}, populated with {solve_obs} steps)")
    b = _clone_bank_fresh_acc(r1_bank, r1_bank.U_out_bf)
    xr, xt = pv1[r1_name]
    for _ in range(solve_obs):
        b.observe(xr, xt, r_bf, ro_bf, obs_cov=True)
    b._flush_cov()
    _sync(dev)

    basis = m.arc_suite.basis
    d_u = basis.d_u
    d_o = b.d_out
    U_bf = basis.U_c_bf
    log_pi = basis.log_pi_f
    K, d_t = b.K, b.d_tan

    # Realistic calibration tensor sizes (10 * 2048 = 20,480)
    N_cal = 20480
    N_sub = 4096
    cal_w, cal_idx, _ = b.route(xr)
    rep = (N_cal + cal_w.shape[0] - 1) // cal_w.shape[0]
    cal_w = cal_w.repeat(rep, 1)[:N_cal].contiguous()
    cal_idx = cal_idx.repeat(rep, 1)[:N_cal].contiguous()
    cal_tan = xt.repeat(rep, 1)[:N_cal].contiguous()
    cal_y = torch.randint(0, U_bf.shape[0], (N_cal,), device=dev, dtype=torch.long)
    base_fn = lambda s, e: log_pi.unsqueeze(0).expand(e - s, -1).clone()

    # 1. Unpack, center, pool sum_xx / sum_xu
    _sync(dev); t0 = time.perf_counter()
    cnt_cov_f = b.cnt_cov.clamp(min=1.0)
    mu_x = b.sum_x / cnt_cov_f.unsqueeze(1)
    mu_uo = b.sum_uo / cnt_cov_f.unsqueeze(1)
    S_xx0 = torch.zeros((d_t, d_t), device=dev, dtype=torch.float32)
    S_xu0 = torch.zeros((d_t, d_o), device=dev, dtype=torch.float32)
    N_cov = max(1.0, float(b.cnt_cov.sum().item()))
    w_cov = (b.cnt_cov / N_cov).view(K, 1, 1)
    for cs in range(0, K, 64):
        ce = min(K, cs + 64)
        inv_c = cnt_cov_f[cs:ce].view(-1, 1, 1)
        mx_c, mo_c = mu_x[cs:ce], mu_uo[cs:ce]
        xx_c = b._unpack_xx(cs, ce)
        xx_c.div_(inv_c).sub_(mx_c.unsqueeze(2) * mx_c.unsqueeze(1))
        xx_c.copy_(0.5 * (xx_c + xx_c.transpose(1, 2)))
        b.sum_xx[cs:ce] = xx_c[:, b.triu_r, b.triu_c]
        xu_c = b.sum_xu[cs:ce]
        xu_c.div_(inv_c).sub_(mx_c.unsqueeze(2) * mo_c.unsqueeze(1))
        S_xx0.add_((w_cov[cs:ce] * xx_c).sum(dim=0))
        S_xu0.add_((w_cov[cs:ce] * xu_c).sum(dim=0))
    _sync(dev); t_unpack = (time.perf_counter() - t0) * 1000.0

    # 2. One ridge config batched torch.linalg.solve (K/64 calls of d_t x d_t)
    S_xuL = b.sum_xu.clone()
    tr_loc = b.sum_xx[:, b.triu_diag_idx].clamp(min=0.0).mean(dim=-1).clamp(min=1e-6)
    dr = ((0.01 + 0.30 * float(d_t) / cnt_cov_f) * tr_loc).view(K, 1)

    def _linalg_grid(bs_k: int):
        J_c = torch.empty_like(S_xuL, dtype=torch.bfloat16)
        for cs in range(0, K, bs_k):
            ce = min(K, cs + bs_k)
            A_c = b._unpack_xx(cs, ce)
            A_c.diagonal(dim1=-2, dim2=-1).add_(dr[cs:ce])
            J_c[cs:ce] = torch.linalg.solve(A_c, S_xuL[cs:ce]).bfloat16()
        return J_c

    r_lin64 = _bench(lambda: _linalg_grid(64), dev, warmup=1, iters=3)
    r_lin256 = _bench(lambda: _linalg_grid(256), dev, warmup=1, iters=3)
    J_c = _linalg_grid(64)

    # 3. _jac_delta on cal_tan (N_sub=4096 and N_cal=20480)
    r_jd_sub = _bench(lambda: b._jac_delta(J_c, b.mu_x_bf, cal_w[:N_sub], cal_idx[:N_sub], cal_tan[:N_sub]), dev, warmup=1, iters=4)
    r_jd_full = _bench(lambda: b._jac_delta(J_c, b.mu_x_bf, cal_w, cal_idx, cal_tan), dev, warmup=1, iters=3)

    # 4. _fast_nfeat_eval (the hidden bottleneck of solve!)
    h_anc = torch.randn((N_cal, d_u), device=dev, dtype=torch.bfloat16) * 0.05
    h_p0 = torch.randn((N_cal, d_u), device=dev, dtype=torch.bfloat16) * 0.05
    h_p1 = torch.randn((N_cal, d_u), device=dev, dtype=torch.bfloat16) * 0.02
    h_j = torch.randn((N_cal, d_o), device=dev, dtype=torch.bfloat16) * 0.02
    w3 = torch.tensor([0.2, 0.05, 0.5], device=dev, dtype=torch.float64)
    anc_fn = lambda s, e: (h_anc[s:e] @ U_bf.T).float() + log_pi.unsqueeze(0)

    # Exact correctness check: fused base_h vs legacy base_fn path
    ce_ref, g_ref, H_ref = _fast_nfeat_eval(
        w3, H_cals=[h_p0[:1024], h_p1[:1024], h_j[:1024]], U_bf=[U_bf, U_bf, b.U_out_bf],
        base_fn=anc_fn, cal_y=cal_y[:1024], N_cal=1024, dev=dev, need_gh=True, chunk=256,
    )
    ce_new, g_new, H_new = _fast_nfeat_eval(
        w3, H_cals=[h_p0[:1024], h_p1[:1024], h_j[:1024]], U_bf=[U_bf, U_bf, b.U_out_bf],
        base_fn=anc_fn, cal_y=cal_y[:1024], N_cal=1024, dev=dev, need_gh=True, chunk=512,
        base_h=h_anc[:1024], base_bias=log_pi, base_U=U_bf,
    )
    ce_f_new = _fast_nfeat_eval(
        w3, H_cals=[h_p0[:1024], h_p1[:1024], h_j[:1024]], U_bf=[U_bf, U_bf, b.U_out_bf],
        base_fn=anc_fn, cal_y=cal_y[:1024], N_cal=1024, dev=dev, need_gh=False, chunk=512,
        base_h=h_anc[:1024], base_bias=log_pi, base_U=U_bf,
    )[0]
    _, _, g_rl = _err_stats(g_ref, g_new)
    _, _, h_rl = _err_stats(H_ref, H_new)
    print(
        f"  [CHECK _fast_nfeat_eval] |ce_new-ce_ref|={abs(ce_new - ce_ref):.6f} "
        f"|ce_f-ce_ref|={abs(ce_f_new - ce_ref):.6f} g_rel={g_rl:.6f} H_rel={h_rl:.6f}"
    )

    r_nf_sub_f_old = _bench(
        lambda: _fast_nfeat_eval(w3, H_cals=[h_p0[:N_sub], h_p1[:N_sub], h_j[:N_sub]], U_bf=[U_bf, U_bf, b.U_out_bf], base_fn=anc_fn, cal_y=cal_y, N_cal=N_sub, dev=dev, need_gh=False, chunk=256),
        dev, warmup=1, iters=3,
    )
    r_nf_sub_f_new = _bench(
        lambda: _fast_nfeat_eval(w3, H_cals=[h_p0[:N_sub], h_p1[:N_sub], h_j[:N_sub]], U_bf=[U_bf, U_bf, b.U_out_bf], base_fn=anc_fn, cal_y=cal_y, N_cal=N_sub, dev=dev, need_gh=False, chunk=512, base_h=h_anc[:N_sub], base_bias=log_pi, base_U=U_bf),
        dev, warmup=1, iters=3,
    )
    r_nf_sub_t_old = _bench(
        lambda: _fast_nfeat_eval(w3, H_cals=[h_p0[:N_sub], h_p1[:N_sub], h_j[:N_sub]], U_bf=[U_bf, U_bf, b.U_out_bf], base_fn=anc_fn, cal_y=cal_y, N_cal=N_sub, dev=dev, need_gh=True, chunk=256),
        dev, warmup=1, iters=3,
    )
    r_nf_sub_t_new = _bench(
        lambda: _fast_nfeat_eval(w3, H_cals=[h_p0[:N_sub], h_p1[:N_sub], h_j[:N_sub]], U_bf=[U_bf, U_bf, b.U_out_bf], base_fn=anc_fn, cal_y=cal_y, N_cal=N_sub, dev=dev, need_gh=True, chunk=512, base_h=h_anc[:N_sub], base_bias=log_pi, base_U=U_bf),
        dev, warmup=1, iters=3,
    )
    r_nf_full_f_new = _bench(
        lambda: _fast_nfeat_eval(w3, H_cals=[h_p0, h_p1, h_j], U_bf=[U_bf, U_bf, b.U_out_bf], base_fn=anc_fn, cal_y=cal_y, N_cal=N_cal, dev=dev, need_gh=False, chunk=512, base_h=h_anc, base_bias=log_pi, base_U=U_bf),
        dev, warmup=1, iters=2,
    )
    r_nf_full_t_new = _bench(
        lambda: _fast_nfeat_eval(w3, H_cals=[h_p0, h_p1, h_j], U_bf=[U_bf, U_bf, b.U_out_bf], base_fn=anc_fn, cal_y=cal_y, N_cal=N_cal, dev=dev, need_gh=True, chunk=512, base_h=h_anc, base_bias=log_pi, base_U=U_bf),
        dev, warmup=1, iters=2,
    )
    # Sub-step breakdown of _fast_nfeat_eval(N_sub=4096, gh=True, chunk=512 -> x8 chunks)
    chk_p, V_p = 512, U_bf.shape[0]
    n_chk_p = N_sub // chk_p
    L_cur_p = torch.empty((3, chk_p, V_p), device=dev, dtype=torch.bfloat16)
    lg_p = torch.empty((chk_p, V_p), device=dev, dtype=torch.bfloat16)
    def _step_mm():
        torch.mm(h_p0[:chk_p], U_bf.T, out=L_cur_p[0])
        torch.mm(h_p1[:chk_p], U_bf.T, out=L_cur_p[1])
        torch.mm(h_j[:chk_p], b.U_out_bf.T, out=L_cur_p[2])
        torch.mm(h_anc[:chk_p], U_bf.T, out=lg_p)
    _step_mm()
    def _step_sm():
        lg = lg_p.float()
        lg.add_(log_pi.unsqueeze(0))
        lg.add_(L_cur_p[0], alpha=0.2)
        lg.add_(L_cur_p[1], alpha=0.05)
        lg.add_(L_cur_p[2], alpha=0.5)
        m_r = lg.max(dim=-1, keepdim=True).values
        lg.sub_(m_r).exp_()
        z_s = lg.sum(dim=-1, keepdim=True)
        lg.div_(z_s)
        return lg
    p_fp32_p = _step_sm()
    p_bf_p = p_fp32_p.bfloat16()
    r_p_mm = _bench(_step_mm, dev, warmup=2, iters=5)
    r_p_sm = _bench(_step_sm, dev, warmup=2, iters=5)
    r_p_pu = _bench(lambda: (p_bf_p @ U_bf, p_bf_p @ b.U_out_bf), dev, warmup=2, iters=5)
    w3_f = w3.float().contiguous()
    y_chk_p = cal_y[:chk_p].contiguous()
    r_p_wg = _bench(lambda: weighted_gram_bf16(L_cur_p, p_fp32_p), dev, warmup=2, iters=5) if (dev.type == "cuda" and HAS_TRITON) else {"cuda_ms": 0.0, "wall_ms": 0.0, "gap_ms": 0.0, "p90_ms": 0.0}
    r_p_fce = _bench(lambda: fused_nfeat_ce_bf16(L_cur_p, lg_p, log_pi, w3_f, y_chk_p), dev, warmup=2, iters=5) if (dev.type == "cuda" and HAS_TRITON) else {"cuda_ms": 0.0, "wall_ms": 0.0, "gap_ms": 0.0, "p90_ms": 0.0}
    r_p_fgh = _bench(lambda: fused_nfeat_gh(L_cur_p, lg_p, log_pi, w3_f, y_chk_p), dev, warmup=2, iters=5) if (dev.type == "cuda" and HAS_TRITON) else {"cuda_ms": 0.0, "wall_ms": 0.0, "gap_ms": 0.0, "p90_ms": 0.0}
    def _step_bmm():
        ps = p_fp32_p.sqrt().bfloat16()
        Lp = L_cur_p.transpose(0, 1) * ps.unsqueeze(1)
        return torch.bmm(Lp, Lp.transpose(1, 2)).float().sum(dim=0)
    r_p_bmm = _bench(_step_bmm, dev, warmup=2, iters=5)

    def _scale_chk(r):
        return {k: (v * n_chk_p if k in ("cuda_ms", "wall_ms", "gap_ms", "p90_ms") else v) for k, v in r.items()}

    rows = [
        {"name": "unpack + center + pool sum_xx/xu", "cuda_ms": t_unpack, "wall_ms": t_unpack, "gap_ms": 0.0, "p90_ms": t_unpack},
        {"name": "linalg.solve 1 ridge (bs_k=64)", **r_lin64},
        {"name": "linalg.solve 1 ridge (bs_k=256)", **r_lin256},
        {"name": "_jac_delta (N_sub=4096)", **r_jd_sub},
        {"name": "_jac_delta (N_cal=20480)", **r_jd_full},
        {"sep": True},
        {"name": "_fast_nfeat N=4096  gh=F old (anc_fn)", **r_nf_sub_f_old},
        {"name": "_fast_nfeat N=4096  gh=F NEW (base_h)", **r_nf_sub_f_new},
        {"name": "_fast_nfeat N=4096  gh=T old (anc_fn)", **r_nf_sub_t_old},
        {"name": "_fast_nfeat N=4096  gh=T NEW (base_h)", **r_nf_sub_t_new},
        {"name": "_fast_nfeat N=20480 gh=F NEW (base_h)", **r_nf_full_f_new},
        {"name": "_fast_nfeat N=20480 gh=T NEW (base_h)", **r_nf_full_t_new},
        {"sep": True},
        {"name": f"  sub: mm(L+base)       x{n_chk_p}", **_scale_chk(r_p_mm)},
        {"name": f"  sub: fused_nfeat_ce   x{n_chk_p}", **_scale_chk(r_p_fce)},
        {"name": f"  sub: fused_nfeat_gh   x{n_chk_p}", **_scale_chk(r_p_fgh)},
        {"name": f"  sub: add+softmax      x{n_chk_p}", **_scale_chk(r_p_sm)},
        {"name": f"  sub: p_bf @ U         x{n_chk_p}", **_scale_chk(r_p_pu)},
        {"name": f"  sub: weighted_gram    x{n_chk_p}", **_scale_chk(r_p_wg)},
        {"name": f"  sub: sqrt+bmm         x{n_chk_p}", **_scale_chk(r_p_bmm)},
    ]
    _print_timing_table(rows)
    est_s = (
        t_unpack
        + 4 * r_lin256["cuda_ms"]
        + 4 * r_jd_sub["cuda_ms"]
        + 4 * (8 * r_nf_sub_t_new["cuda_ms"] + 8 * r_nf_sub_f_new["cuda_ms"])
        + r_jd_full["cuda_ms"]
        + (8 * r_nf_full_t_new["cuda_ms"] + 8 * r_nf_full_f_new["cuda_ms"])
    ) / 1000.0
    print(f"Rough solve() total (4 ridge + full Newton, ~16 evals each): ~{est_s:.1f}s  (was ~26.8s; actual runs were 14s..83s)")


# ---------------------------------------------------------------------------
# Optional torch.profiler Dump
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_torch_profiler(m, cfg, uni_p, gb_fit, res_nl_eval, all_round_banks, round_id: int, dev: torch.device):
    _print_header(f"G. TORCH.PROFILER TOP OPS (Boost R{round_id}, 2 steps)")
    suite = m.arc_suite
    basis = suite.basis
    U_bf = basis.U_c_bf
    dr, dg = cfg.d_rand, 16
    res_nl_acc = ResidualGlobalNLHead("Res_NL_prof", 15 * dr + dg, 2048, U_bf, None, None, seed=cfg.seed + 302)
    Q_o = F.normalize(torch.randn((basis.d_u, cfg.boost_d_out), device=dev), dim=0).contiguous()

    def _one_step(it: int):
        bx, by = gb_fit("train", cfg.block_size)
        t_idx = torch.arange(3 + (it % cfg.boost_stride), bx.shape[1], cfg.boost_stride, device=dev)
        vw = extract_multi_views(m, bx, uni_p, t_idx=t_idx)
        vf = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
        y = by[:, t_idx].reshape(-1)
        N = y.numel()
        fd = suite.make_batch_feats(vf)
        h_anc = 0.25 * suite.hidden_for("Cone_End", fd, 0, N) + 0.95 * suite.hidden_for("Cone_Seq", fd, 0, N)
        h_anc = h_anc + 0.0 * suite.hidden_for("Cone_Class", fd, 0, N) + 0.0 * suite.hidden_for("Cone_Skip", fd, 0, N)
        if round_id >= 1:
            h_anc.add_(1.4 * res_nl_eval.delta_latent(vf, 0, N).float())
        for prev_r in range(1, round_id):
            if prev_r in all_round_banks:
                p_banks, p_vfn = all_round_banks[prev_r]
                ppv = p_vfn(vf)
                for nm, bk in p_banks.items():
                    h_anc.add_(0.5 * bk.hidden(ppv[nm][0], ppv[nm][1]))
        mu_anc = _expected_u_from_h(h_anc, basis)
        r_bf = (U_bf[y].float() - mu_anc.float()).bfloat16()
        if round_id == 0:
            res_nl_acc.observe(vf, r_bf)
        else:
            ro_bf = (r_bf.float() @ Q_o).bfloat16()
            c_banks, c_vfn = all_round_banks[round_id]
            cpv = c_vfn(vf)
            for nm, bk in c_banks.items():
                bk.observe(cpv[nm][0], cpv[nm][1], r_bf, ro_bf, obs_cov=True)

    _one_step(0)
    _sync(dev)
    acts = [torch.profiler.ProfilerActivity.CPU]
    if dev.type == "cuda":
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=acts, record_shapes=False, profile_memory=False) as prof:
        _one_step(1)
        _one_step(2)
        _sync(dev)
    sort_key = "self_cuda_time_total" if dev.type == "cuda" else "self_cpu_time_total"
    print(prof.key_averages().table(sort_by=sort_key, row_limit=22))


# ---------------------------------------------------------------------------
# End-to-End Summary Table
# ---------------------------------------------------------------------------

def _print_e2e_summary(front_parts: dict, res_nl_parts: dict, round_parts: dict, selected_rounds: list[int], steps_ref: int = 1000):
    _print_header(f"END-TO-END ESTIMATED STEP TIME SUMMARY (S0..R3, ref={steps_ref} steps)")
    print(
        f"{'Round':<6} | {'Total':>8} | {'front':>7} | {'exp_u':>7} | {'res_nl':>7} | "
        f"{'prev_hid':>8} | {'cur_obs':>8} | {'cur_fl/4':>8} | {f'ETA@{steps_ref}':>9}"
    )
    print("-" * 100)

    cum_prev_hid = 0.0
    for r_id in (0, 1, 2, 3):
        if r_id not in selected_rounds:
            if r_id in round_parts:
                cum_prev_hid += round_parts[r_id]["hidden_for_next"]
            continue
        front_no_eu = front_parts["gb"] + front_parts["extract_views"] + front_parts["make_batch_feats"] + front_parts["arc_hidden_all4"] + front_parts["residual_sub"]
        exp_u = front_parts["expected_u"]
        if r_id == 0:
            res_nl_ms = res_nl_parts["make_phi"] + res_nl_parts["acc_observe"] + res_nl_parts["acc_flush_amort"]
            prev_hid = 0.0
            cur_obs = 0.0
            cur_fl = 0.0
        else:
            res_nl_ms = res_nl_parts["delta_latent"]
            prev_hid = cum_prev_hid
            rp = round_parts[r_id]
            cur_obs = rp["view_fn"] + rp["ro_proj"] + rp["observe_no_flush"]
            cur_fl = rp["flush_cov_amort"]
            cum_prev_hid += rp["hidden_for_next"]

        tot = front_no_eu + exp_u + res_nl_ms + prev_hid + cur_obs + cur_fl
        eta_s = (tot * steps_ref) / 1000.0
        eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s"
        lbl = "S0" if r_id == 0 else f"R{r_id}"
        print(
            f"{lbl:<6} | {tot:7.1f}ms | {front_no_eu:6.1f}ms | {exp_u:6.1f}ms | {res_nl_ms:6.1f}ms | "
            f"{prev_hid:7.1f}ms | {cur_obs:7.1f}ms | {cur_fl:7.1f}ms | {eta_str:>9}"
        )


def _print_top_suspects(front_parts: dict, res_nl_parts: dict, round_parts: dict):
    items = [
        ("extract_multi_views (eager, full B*T)", front_parts["extract_views"], "compile _extract_views_tidx_pure (already in backbone.py!)"),
        ("suite.make_batch_feats (all 4 cones)", front_parts["make_batch_feats"], "skip zero-weight cones + compile"),
        ("suite.hidden_for (all 4 cones)", front_parts["arc_hidden_all4"], "skip zero-weight cones + fuse/larger chunk _tan_delta_with"),
        ("_expected_u_from_h (GEMM+softmax+GEMM)", front_parts["expected_u"], "larger chunk / Triton fused softmax+bf16 GEMM"),
        ("S0 res_nl.make_phi", res_nl_parts["make_phi"], "compile / bf16 RFF"),
        ("S0 res_nl._acc.observe (XX+XY)", res_nl_parts["acc_observe"], "symmetric SYRK / avoid fp32 cast+add alloc"),
        ("R1+ res_nl.delta_latent", res_nl_parts["delta_latent"], "fuse make_phi + matmul, skip extra .float()/.contiguous()"),
    ]
    for r_id, rp in round_parts.items():
        items.append((f"R{r_id} observe (route+scatter+Wk.T@X)", rp["observe_no_flush"], "sparse W_k.T@X Triton + bf16 fused _route_scores"))
        items.append((f"R{r_id} _flush_cov_grouped (/4 amort)", rp["flush_cov_amort"], "drop .tolist() sync / Triton grouped outer product"))
        items.append((f"R{r_id} bank.hidden (for later rounds)", rp["hidden_for_next"], "larger _jac_delta chunk / Triton gather+gemv"))

    items.sort(key=lambda x: x[1], reverse=True)
    _print_header("TOP SUSPECTS RANKED BY ms/step (where to optimize / tritonize)")
    for i, (nm, ms, hint) in enumerate(items[:10], 1):
        print(f"  {i:>2}. {ms:7.2f} ms | {nm:<40} -> {hint}")


# ---------------------------------------------------------------------------
# Correctness Verification (Triton kernels & compiled views vs PyTorch refs)
# ---------------------------------------------------------------------------

def _err_stats(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float]:
    rf, gf = ref.float(), got.float()
    diff = (rf - gf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rel_l2 = float((rf - gf).norm().item() / rf.norm().clamp(min=1e-12).item())
    return max_abs, mean_abs, rel_l2


@torch.no_grad()
def _verify_correctness(m, bx: torch.Tensor, uni_p: torch.Tensor, t_idx: torch.Tensor, dev: torch.device):
    _print_header("CORRECTNESS VERIFICATION (Triton / compiled vs PyTorch references)")
    if dev.type != "cuda" or not HAS_TRITON:
        print("Skipping Triton verification (CUDA or Triton unavailable).")
        return

    all_ok = True

    def _report(name: str, ref: torch.Tensor, got: torch.Tensor, rel_tol: float, abs_tol: float):
        nonlocal all_ok
        mx, mn, rl = _err_stats(ref, got)
        ok = (rl <= rel_tol) and (mx <= abs_tol)
        all_ok = all_ok and ok
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:<44} | max_abs={mx:.6f} mean_abs={mn:.6f} rel_l2={rl:.6f}")

    # 1. bias_softmax_bf16_inplace (including tail slice of a larger buffer)
    basis = m.arc_suite.basis
    V = basis.U_c_bf.shape[0]
    g = torch.Generator(device=dev).manual_seed(123)
    L_full = torch.randn((1024, V), generator=g, device=dev, dtype=torch.bfloat16) * 2.0
    lg_buf = L_full.clone()
    lg_slice = lg_buf[:992]
    ref_sm = F.softmax(lg_slice.float() + basis.log_pi_f.unsqueeze(0), dim=-1).bfloat16()
    bias_softmax_bf16_inplace(lg_slice, basis.log_pi_f)
    row_sum_err = float((lg_slice.float().sum(dim=-1) - 1.0).abs().max().item())
    _report("bias_softmax_bf16_inplace (992xV slice)", ref_sm, lg_slice, rel_tol=1e-2, abs_tol=1e-2)
    print(f"         row_sum max |sum - 1.0| = {row_sum_err:.6f}")

    # 2. _expected_u_from_h (exact tail chunk 8160 = 7*1024 + 992)
    N_eu = 2048 + 137
    h_test = torch.randn((N_eu, basis.d_u), generator=g, device=dev, dtype=torch.float32) * 0.1
    U_bf = basis.U_c_bf
    ref_eu = torch.empty((N_eu, basis.d_u), device=dev, dtype=torch.bfloat16)
    for s in range(0, N_eu, 1024):
        e = min(N_eu, s + 1024)
        p = F.softmax((h_test[s:e].bfloat16() @ U_bf.T).float() + basis.log_pi_f.unsqueeze(0), dim=-1)
        ref_eu[s:e] = p.bfloat16() @ U_bf
    got_eu = _expected_u_from_h(h_test, basis, chunk=1024)
    _report("_expected_u_from_h (N=2185, chunk=1024)", ref_eu, got_eu, rel_tol=2e-2, abs_tol=2e-2)

    # 3. grouped_jac_delta (skewed clusters incl. empty=0, tiny=1, large>BLOCK_M)
    for label, K, d_t, d_o, N_t, x_dtype in (
        ("grouped_jac_delta Cone_Seq (fp32 x_tan)", 767, 656, 128, 1024, torch.float32),
        ("grouped_jac_delta R1_Bank  (bf16 x_tan)", 1024, 272, 192, 1024, torch.bfloat16),
    ):
        J_bf = (torch.randn((K, d_t, d_o), generator=g, device=dev) * 0.05).bfloat16().contiguous()
        mu_bf = (torch.randn((K, d_t), generator=g, device=dev) * 0.1).bfloat16().contiguous()
        x_tan = F.normalize(torch.randn((N_t, d_t), generator=g, device=dev), dim=-1).to(x_dtype)
        # Skew: half into cluster 0..15, rest spread over 16..K-20 (leaving empty clusters at tail)
        raw_i = torch.randint(0, K - 20, (N_t, 4), generator=g, device=dev)
        skew_m = torch.rand((N_t, 4), generator=g, device=dev) < 0.5
        raw_i = torch.where(skew_m, raw_i % 16, raw_i)
        raw_i[0, 0] = K - 1  # single-entry cluster
        w_m = F.softmax(torch.randn((N_t, 4), generator=g, device=dev), dim=-1)

        # Reference chunked bmm (exact original logic)
        ref_j = torch.empty((N_t, d_o), device=dev, dtype=torch.float32)
        for s in range(0, N_t, 256):
            e = min(N_t, s + 256)
            ix = raw_i[s:e]
            if x_dtype == torch.float32:
                dx = (x_tan[s:e].unsqueeze(1) - mu_bf[ix].float()).bfloat16()
            else:
                dx = x_tan[s:e].unsqueeze(1) - mu_bf[ix]
            bc, ms, dt = dx.shape
            dj = torch.bmm(dx.reshape(bc * ms, 1, dt), J_bf[ix].reshape(bc * ms, dt, d_o)).reshape(bc, ms, d_o).float()
            ref_j[s:e] = (w_m[s:e].unsqueeze(2) * dj).sum(dim=1)
        got_j = grouped_jac_delta(J_bf, mu_bf, w_m, raw_i, x_tan)
        _report(label, ref_j, got_j, rel_tol=2e-2, abs_tol=5e-2)

    # 4. scatter_triu_add (exact fp32 check on distinct cluster IDs)
    K_s, d_s, G_s = 128, 272, 37
    triu_r, triu_c = torch.triu_indices(d_s, d_s, device=dev)
    triu_flat = (triu_r * d_s + triu_c).contiguous()
    sum_ref = torch.randn((K_s, triu_flat.numel()), generator=g, device=dev, dtype=torch.float32)
    sum_got = sum_ref.clone()
    tt_blk = torch.randn((G_s, d_s, d_s), generator=g, device=dev, dtype=torch.float32)
    ks_sub = torch.randperm(K_s, generator=g, device=dev)[:G_s]
    sum_ref.index_add_(0, ks_sub, tt_blk.reshape(G_s, d_s * d_s)[:, triu_flat])
    scatter_triu_add(sum_got, ks_sub, tt_blk, triu_flat)
    _report("scatter_triu_add (G=37, d=272)", sum_ref, sum_got, rel_tol=1e-6, abs_tol=1e-5)

    # 4b. weighted_gather_sum vs PyTorch gather + sum
    W_pos = (torch.randn((1024, 1024), generator=g, device=dev) * 0.1).bfloat16().contiguous()
    idx_wg = torch.randint(0, 1024, (1024, 4), generator=g, device=dev)
    w_wg = F.softmax(torch.randn((1024, 4), generator=g, device=dev), dim=-1)
    ref_wg = (w_wg.unsqueeze(2) * W_pos[idx_wg].float()).sum(dim=1)
    got_wg = weighted_gather_sum(W_pos, w_wg, idx_wg)
    _report("weighted_gather_sum (1024x4x1024)", ref_wg, got_wg, rel_tol=1e-6, abs_tol=1e-5)

    # 4c. pack_relu_rff_bf16 vs PyTorch relu + normalize + cat
    d_lin_p, d_nl_p = 1936, 2048
    x_lin_p = F.normalize(torch.randn((512, d_lin_p), generator=g, device=dev), dim=-1)
    W_nl_p = F.normalize(torch.randn((d_nl_p, d_lin_p), generator=g, device=dev), dim=-1).bfloat16().contiguous()
    x_in_p = x_lin_p.bfloat16()
    nl_ref = F.normalize(F.relu((x_in_p @ W_nl_p.T).float()), dim=-1)
    ref_rff = torch.cat([math.sqrt(0.75) * x_in_p, math.sqrt(0.25) * nl_ref.bfloat16()], dim=-1)
    got_rff = pack_relu_rff_bf16(x_in_p, x_in_p @ W_nl_p.T, s_lin=math.sqrt(0.75), s_nl=math.sqrt(0.25))
    _report("pack_relu_rff_bf16 (512, 1936+2048)", ref_rff, got_rff, rel_tol=5e-3, abs_tol=5e-3)

    # 4d. fused_nfeat_ce_bf16 vs exact FP32 PyTorch cross-entropy
    def _ref_nfeat_ce(L_t, base_t, bias_t, w_t, y_t):
        b_l = y_t.shape[0]
        Vt = bias_t.shape[0] if bias_t is not None else (base_t.shape[1] if base_t is not None else L_t.shape[2])
        lg = torch.zeros((b_l, Vt), device=dev, dtype=torch.float32)
        if base_t is not None:
            lg.add_(base_t.float())
        if bias_t is not None:
            lg.add_(bias_t.unsqueeze(0).float())
        if L_t is not None:
            for i in range(L_t.shape[0]):
                lg.add_(L_t[i].float(), alpha=float(w_t[i].item()))
        return F.cross_entropy(lg, y_t, reduction="none")

    V_tail = min(V, 50003)  # non-multiple of BLOCK_V (1024/2048)
    b_t, b_max = 64, 96
    base_t = (torch.randn((b_t, V_tail), generator=g, device=dev) * 0.5).bfloat16().contiguous()
    bias_t = basis.log_pi_f[:V_tail].contiguous()
    y_t = torch.randint(0, V_tail, (b_t,), generator=g, device=dev)
    L_pad = (torch.randn((3, b_max, V_tail), generator=g, device=dev) * 0.5).bfloat16()
    L_sl = L_pad[:, :b_t]  # non-contiguous stride(0) > b_t * V_tail
    w_sl = torch.tensor([0.4, 0.0, 0.7], device=dev, dtype=torch.float32)
    _report(
        "fused_nfeat_ce (n_f=0, bias only)",
        _ref_nfeat_ce(None, None, bias_t, None, y_t),
        fused_nfeat_ce_bf16(None, None, bias_t, None, y_t),
        rel_tol=1e-5, abs_tol=1e-4,
    )
    _report(
        "fused_nfeat_ce (n_f=0, base+bias)",
        _ref_nfeat_ce(None, base_t, bias_t, None, y_t),
        fused_nfeat_ce_bf16(None, base_t, bias_t, None, y_t),
        rel_tol=1e-5, abs_tol=1e-4,
    )
    _report(
        "fused_nfeat_ce (n_f=3, w=0, tail V)",
        _ref_nfeat_ce(L_sl, base_t, bias_t, w_sl, y_t),
        fused_nfeat_ce_bf16(L_sl, base_t, bias_t, w_sl, y_t),
        rel_tol=1e-5, abs_tol=1e-4,
    )

    # 4e. fused_nfeat_gh (both 1..4 exact 1D path & 5..13 bf16-dot path) vs exact FP32 PyTorch
    def _ref_nfeat_gh(L_t, base_t, bias_t, w_t, y_t):
        nf, b_l, _ = L_t.shape
        ar = torch.arange(b_l, device=dev)
        lg = torch.zeros((b_l, L_t.shape[2]), device=dev, dtype=torch.float32)
        if base_t is not None:
            lg.add_(base_t.float())
        if bias_t is not None:
            lg.add_(bias_t.unsqueeze(0).float())
        for i in range(nf):
            lg.add_(L_t[i].float(), alpha=float(w_t[i].item()))
        lsm = F.log_softmax(lg, dim=-1)
        ce_r = -lsm[ar, y_t]
        p = lsm.exp()
        mu_r = torch.empty((b_l, nf), device=dev, dtype=torch.float32)
        gy_r = torch.empty((b_l, nf), device=dev, dtype=torch.float32)
        for i in range(nf):
            Li = L_t[i].float()
            mu_r[:, i] = (p * Li).sum(dim=-1)
            gy_r[:, i] = Li[ar, y_t]
        H_r = torch.zeros((nf, nf), device=dev, dtype=torch.float64)
        for i in range(nf):
            pLi = p * L_t[i].float()
            for j in range(i, nf):
                v = (pLi * L_t[j].float()).sum(dtype=torch.float64)
                H_r[i, j] = v
                H_r[j, i] = v
        return ce_r, mu_r, gy_r, H_r

    b_g, b_gmax = 32, 48
    base_g = (torch.randn((b_g, V_tail), generator=g, device=dev) * 0.5).bfloat16().contiguous()
    y_g = torch.randint(0, V_tail, (b_g,), generator=g, device=dev)
    for nf_t, has_b, rel_h, abs_h in (
        (1, True, 1e-5, 1e-3),
        (2, True, 1e-5, 1e-3),
        (3, True, 1e-5, 1e-3),
        (4, False, 1e-5, 1e-3),
        (5, False, 5e-3, 1.0),
        (8, True, 5e-3, 1.0),
        (13, True, 5e-3, 1.0),
    ):
        Lg_pad = (torch.randn((nf_t, b_gmax, V_tail), generator=g, device=dev) * 0.5).bfloat16()
        Lg_sl = Lg_pad[:, :b_g]  # non-contiguous stride(0)
        wg = torch.rand((nf_t,), generator=g, device=dev, dtype=torch.float32) * 0.5
        if nf_t in (3, 8, 13):
            wg[1] = 0.0  # ensure zero-weight feature still gets exact grad/Hessian
        bg_arg = base_g if has_b else None
        ce_r, mu_r, gy_r, H_r = _ref_nfeat_gh(Lg_sl, bg_arg, bias_t, wg, y_g)
        ce_g, mu_g, gy_g, H_g = fused_nfeat_gh(Lg_sl, bg_arg, bias_t, wg, y_g)
        H_sum = H_g.sum(dim=0, dtype=torch.float64)
        sym_err = float((H_sum - H_sum.T).abs().max().item())
        tag_b = "base" if has_b else "nob "
        _report(f"fused_nfeat_gh n_f={nf_t:<2} {tag_b} ce", ce_r, ce_g, rel_tol=1e-5, abs_tol=1e-4)
        _report(f"fused_nfeat_gh n_f={nf_t:<2} {tag_b} mu", mu_r, mu_g, rel_tol=1e-5, abs_tol=1e-4)
        _report(f"fused_nfeat_gh n_f={nf_t:<2} {tag_b} gy", gy_r, gy_g, rel_tol=1e-6, abs_tol=1e-6)
        _report(f"fused_nfeat_gh n_f={nf_t:<2} {tag_b} H  (sym={sym_err:.1e})", H_r, H_sum, rel_tol=rel_h, abs_tol=abs_h)

    # 4f. weighted_gram_bf16 (bf16 tensor-core fallback) vs exact FP32 PyTorch
    p_wg = F.softmax(torch.randn((b_g, V_tail), generator=g, device=dev, dtype=torch.float32), dim=-1)
    for nf_t in (3, 13):
        Lg_pad = (torch.randn((nf_t, b_gmax, V_tail), generator=g, device=dev) * 0.5).bfloat16()
        Lg_sl = Lg_pad[:, :b_g]
        H_ref_wg = torch.zeros((nf_t, nf_t), device=dev, dtype=torch.float64)
        for i in range(nf_t):
            pLi = p_wg * Lg_sl[i].float()
            for j in range(i, nf_t):
                v = (pLi * Lg_sl[j].float()).sum(dtype=torch.float64)
                H_ref_wg[i, j] = v
                H_ref_wg[j, i] = v
        _report(f"weighted_gram_bf16 (n_f={nf_t:<2}, tail V)", H_ref_wg, weighted_gram_bf16(Lg_sl, p_wg), rel_tol=5e-3, abs_tol=1.0)

    # 5. Exact O(T) Triton EMAs + compiled _build_views_flat vs eager extract_multi_views
    if bx.shape[1] <= 512:
        vw_ref = extract_multi_views(m, bx, uni_p, t_idx=t_idx)
        vf_ref = {k: v.reshape(-1, v.shape[-1]) for k, v in vw_ref.items()}
        bv_c = _maybe_compile(_build_views_flat, True)
        e0f, u0f, ds_, dsg_, dse_, sa_, hl_, h0p_, _, hsl_, hs0p_, _ = _arc_states_full(m, bx, uni_p)
        vt_got = bv_c(
            e0f[:, t_idx], F.normalize(m.E_val_dmh[bx[:, t_idx]].float(), dim=-1), u0f[:, t_idx],
            h0p_[:, t_idx], hl_[0][:, t_idx], hl_[1][:, t_idx], hl_[2][:, t_idx], hl_[3][:, t_idx],
            hs0p_[:, t_idx], hsl_[0][:, t_idx], hsl_[1][:, t_idx], hsl_[2][:, t_idx],
            sa_[:, t_idx], ds_[:, t_idx], dsg_[:, t_idx], dse_[:, t_idx],
        )
        worst_mx, worst_rl, worst_k = 0.0, 0.0, ""
        bad_keys = []
        for i, k in enumerate(VIEW_KEYS):
            mx, _, rl = _err_stats(vf_ref[k], vt_got[i])
            if rl > 1e-4:
                bad_keys.append((k, mx, rl))
            if rl > worst_rl:
                worst_mx, worst_rl, worst_k = mx, rl, k
        ok_v = worst_rl <= 1e-4
        all_ok = all_ok and ok_v
        print(
            f"  [{'PASS' if ok_v else 'FAIL'}] {'O(T) Triton + compiled _build_views_flat':<44} | "
            f"worst={worst_k} max_abs={worst_mx:.6f} rel_l2={worst_rl:.6f}"
        )
        for k, mx, rl in bad_keys:
            print(f"         key={k:<10} max_abs={mx:.6f} rel_l2={rl:.6f}")

    print(f"  => Verification overall: {'ALL PASSED' if all_ok else 'SOME FAILED'}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Benchmark Non-BP Boost steps (S0, R1, R2, R3)")
    ap.add_argument("--ckpt", type=str, default="out/nonbp_trained_B64_1000.pt", help="Path to trained checkpoint")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic tensors instead of loading checkpoint")
    ap.add_argument("--sppmi", type=str, default="data/SPPMI/sppmi_best.pt", help="Path to SPPMI cache file")
    ap.add_argument("--batch-size", type=int, default=None, help="Override boost_fit_bs (default: 32)")
    ap.add_argument("--block-size", type=int, default=None, help="Override block_size (default: 512)")
    ap.add_argument("--stride", type=int, default=None, help="Override boost_stride (default: 2)")
    ap.add_argument("--rounds", type=str, default="0,1,2,3", help="Comma-separated rounds to benchmark")
    ap.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    ap.add_argument("--iters", type=int, default=12, help="Timed iterations")
    ap.add_argument("--bench-hbar", action="store_true", help="Also benchmark _estimate_h_bar")
    ap.add_argument("--bench-solve", action="store_true", help="Also benchmark ResidualPosTanBank.solve internals")
    ap.add_argument("--solve-obs", type=int, default=16, help="Observe steps before --bench-solve")
    ap.add_argument("--profile", action="store_true", help="Run torch.profiler on --profile-round")
    ap.add_argument("--profile-round", type=int, default=1, help="Round id to profile (0..3)")
    ap.add_argument("--skip-probes", action="store_true", help="Skip optimization opportunity probes")
    ap.add_argument("--skip-verify", action="store_true", help="Skip Triton/compiled correctness verification")
    ap.add_argument("--only-solve", action="store_true", help="Skip A-D timing loops and run Section F solve benchmark only")
    args = ap.parse_args()

    selected_rounds = [int(x.strip()) for x in args.rounds.split(",") if x.strip() != ""]
    cfg, m, uni_p, gb_fit, _ = _load_fixture(args)
    dev = m.dev
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    roofline = _probe_roofline(dev)

    bx, by = gb_fit("train", cfg.block_size)
    off = min(3, cfg.block_size - 1)
    t_idx = torch.arange(off, bx.shape[1], max(1, cfg.boost_stride), device=dev)

    if not args.skip_verify:
        _verify_correctness(m, bx, uni_p, t_idx, dev)

    basis = m.arc_suite.basis
    Q_o, U_o = _build_tan_out_basis(basis, cfg.boost_d_out)
    Q_o, U_o = Q_o.contiguous(), U_o.contiguous()

    if args.only_solve:
        with torch.no_grad():
            vw = extract_multi_views(m, bx, uni_p, t_idx=t_idx)
            vf = {k: v.reshape(-1, v.shape[-1]) for k, v in vw.items()}
            y = by[:, t_idx].reshape(-1)
            fd = m.arc_suite.make_batch_feats(vf)
            h_anc = m.arc_suite.hidden_for("Cone_Seq", fd, 0, y.numel())
            mu_anc = _expected_u_from_h(h_anc, basis, chunk=1024)
            r_bf = (basis.U_c_bf[y].float() - mu_anc.float()).bfloat16()
            ro_bf = (r_bf.float() @ Q_o).bfloat16()
            r_id, r_names, view_fn, bank_meta = BOOST_ROUND_SPECS[0]
            banks, _ = _build_round_banks(m, cfg, vf, r_id, r_names, view_fn, bank_meta, Q_o, U_o)
            r1_first_name = r_names[0]
            r1_first_bank = banks[r1_first_name]
            r1_pv = view_fn(vf)
            all_round_banks = {r_id: (banks, view_fn)}
            res_nl_eval = m.boost_suite.res_nl if m.boost_suite is not None else None
        _bench_solve(
            m, cfg, uni_p, gb_fit, r1_first_bank, r1_pv, r1_first_name, vf, r_bf, ro_bf, dev, args.solve_obs
        )
    else:
        vf, y, h_anc, _, r_bf, _, front_parts = _bench_shared_front(
            m, cfg, uni_p, gb_fit, bx, by, t_idx, dev, args.warmup, args.iters
        )

        res_nl_eval, res_nl_parts = _bench_res_nl(m, cfg, vf, r_bf, dev, args.warmup, args.iters)

        round_parts: dict[int, dict] = {}
        all_round_banks: dict[int, tuple[dict[str, ResidualPosTanBank], object]] = {}
        r1_first_bank = None
        r1_pv = None
        r1_first_name = None

        for r_id, r_names, view_fn, bank_meta in BOOST_ROUND_SPECS[: cfg.boost_rounds]:
            if r_id not in selected_rounds and r_id >= max(selected_rounds, default=0):
                continue
            banks, rp = _bench_boost_round(
                m, cfg, vf, r_bf, r_id, r_names, view_fn, bank_meta, Q_o, U_o, dev, args.warmup, args.iters
            )
            round_parts[r_id] = rp
            all_round_banks[r_id] = (banks, view_fn)
            if r_id == 1:
                r1_first_name = r_names[0]
                r1_first_bank = banks[r1_first_name]
                r1_pv = view_fn(vf)

        _print_e2e_summary(front_parts, res_nl_parts, round_parts, selected_rounds, steps_ref=1000)
        _print_top_suspects(front_parts, res_nl_parts, round_parts)

        if not args.skip_probes:
            _run_opportunity_probes(
                m, cfg, bx, uni_p, t_idx, vf, h_anc, r_bf, res_nl_eval,
                r1_first_bank, r1_pv, r1_first_name, dev, roofline, args.warmup, args.iters,
            )

        if args.bench_hbar:
            _bench_hbar(m, cfg, uni_p, gb_fit, dev)

        if args.bench_solve and r1_first_bank is not None:
            ro_bf = (r_bf.float() @ Q_o).bfloat16()
            _bench_solve(
                m, cfg, uni_p, gb_fit, r1_first_bank, r1_pv, r1_first_name, vf, r_bf, ro_bf, dev, args.solve_obs
            )

    if args.profile:
        _run_torch_profiler(m, cfg, uni_p, gb_fit, res_nl_eval, all_round_banks, args.profile_round, dev)

    print(f"\n[DONE] {_peak_mem_str(dev)}")


if __name__ == "__main__":
    main()
