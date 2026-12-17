"""
poincv2bench.py
Benchmarks PoincareSOAPV2Optimizer variants (FastSOAP, 1-sided, vless, Adamless)
against fused AdamW and PoincareSOAP (v1) on:
  1) Current GPT (speed + persistent state + peak extra VRAM)
  2) Big-Model Optimizer Scaling (12L, D=1536, MLP=4096, V=50304 in bf16)
  3) Real openwebtext training + val loss curves (Zipf-IS-Worep GPT)
"""

import argparse
import gc
import time
import torch
import torch.nn as nn

from models.non_ml.triton_clusters import warmup_kmeans_graphs, warmup_polish_graphs
from models.poincbench import Config, GPT, _bench_fn, _cleanup, _mb, _set_synthetic_grads
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer
from optimizers.triton_poincare_soap2 import PoincareSOAPV2Optimizer
import parts.utils as utils


def _v2_mem_breakdown(opt) -> float:
    seen = set()
    total = 0

    def _add(t):
        nonlocal total
        if isinstance(t, torch.Tensor) and t.is_cuda:
            st = t.untyped_storage()
            if st.data_ptr() not in seen:
                seen.add(st.data_ptr())
                total += st.nbytes()

    for st in opt.state.values():
        for v in st.values():
            _add(v)
    if hasattr(opt, "_small_tables"):
        for tbl in opt._small_tables.values():
            for t in (tbl.p_ptrs, tbl.m_ptrs, tbl.v_ptrs, tbl.sref_ptrs, tbl.numels, tbl.grad_ptrs_gpu):
                _add(t)
    if hasattr(opt, "_soap_buckets"):
        for bkt in opt._soap_buckets.values():
            for t in (
                bkt.p_ptrs, bkt.m_ptrs, bkt.v_ptrs, bkt.sref_ptrs, bkt.numels, bkt.grad_ptrs_gpu,
                bkt.L_ema, bkt.R_ema, bkt.Q_L, bkt.Q_R,
                getattr(bkt, "v_L", None), getattr(bkt, "v_R", None),
            ):
                _add(t)
    if hasattr(opt, "_workspaces"):
        for ws in opt._workspaces.values():
            for t in ws.values():
                _add(t)
    return _mb(total)


def _build_variants(cfg: Config):
    return [
        ("AdamW (fused=True)", "adamw", {}),
        ("PoincSOAP v1 (baseline)", "v1", {}),
        (
            "FastSOAP (m_rot+bf16Q)",
            "v2",
            dict(q_dtype=torch.bfloat16, cov_dtype=torch.float32, one_sided_dim=0, cov_freq=1, factored_v=False),
        ),
        (
            "FastSOAP-1S (512+bf16+cov2)",
            "v2",
            dict(q_dtype=torch.bfloat16, cov_dtype=torch.bfloat16, one_sided_dim=512, cov_freq=2, factored_v=False),
        ),
        (
            "SOAP-vless (bf16 m, 1D v)",
            "v2",
            dict(q_dtype=torch.bfloat16, cov_dtype=torch.bfloat16, m_dtype=torch.bfloat16, one_sided_dim=512, cov_freq=2, factored_v=True),
        ),
        (
            "SOAP-vless2 (bf16 m)",
            "v2",
            dict(q_dtype=torch.bfloat16, cov_dtype=torch.bfloat16, m_dtype=torch.bfloat16, one_sided_dim=0, cov_freq=1, factored_non_soap_v=True),
        ),
        (
            "Adamless (no m/v, u=1.0)",
            "v2",
            dict(beta1=0.0, q_dtype=torch.bfloat16, cov_dtype=torch.bfloat16, one_sided_dim=512, cov_freq=2, factored_v=True, u_scale=1.0),
        ),
        (
            "Adamless (no m/v, u=0.35)",
            "v2",
            dict(beta1=0.0, q_dtype=torch.bfloat16, cov_dtype=torch.bfloat16, one_sided_dim=512, cov_freq=2, factored_v=True, u_scale=0.35),
        ),
    ]


def _make_opt(params, cfg: Config, kind: str, kw: dict):
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate, betas=(0.9, 0.999), weight_decay=cfg.weight_decay, fused=True)
    if kind == "v1":
        return PoincareSOAPOptimizer(
            params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
            use_grms=cfg.use_grms, use_soap=cfg.use_soap, kron_freq=cfg.kron_freq, gamma=cfg.gamma,
        )
    if kind == "v2":
        return PoincareSOAPV2Optimizer(
            params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
            use_grms=cfg.use_grms, use_soap=cfg.use_soap, kron_freq=cfg.kron_freq, gamma=cfg.gamma, **kw
        )
    raise ValueError(kind)


def bench_opt_speed_and_mem(title: str, param_specs: list[tuple[tuple[int, ...], torch.dtype]], cfg: Config):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(f"{'Variant':<28} | {'Reg ms':>8} {'QR ms':>9} {'Amort ms':>9} | {'State MB':>9} {'QR Peak MB':>10}")
    print("-" * 88)

    for name, kind, kw in _build_variants(cfg):
        gc.collect()
        torch.cuda.empty_cache()
        params = [nn.Parameter(torch.randn(sh, device=cfg.device, dtype=dt) * 0.02) for sh, dt in param_specs]
        opt = _make_opt(params, cfg, kind, kw)

        _set_synthetic_grads(params)
        opt.step()  # step 1 (init)
        for _ in range(2 * cfg.kron_freq - 2):
            _set_synthetic_grads(params)
            opt.step()  # warms up step kron_freq QR kernels + cuSOLVER

        _set_synthetic_grads(params)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_qr = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        opt.step()  # step == 2 * kron_freq (warmed-up QR)
        torch.cuda.synchronize()
        qr_ms = (time.perf_counter() - t0) * 1000.0
        qr_peak_mb = _mb(max(0, torch.cuda.max_memory_allocated() - base_qr))

        state_mb = _v2_mem_breakdown(opt)
        _set_synthetic_grads(params)
        reg_ms, _ = _bench_fn(opt.step, warmup=3, iters=20)
        amort_ms = ((cfg.kron_freq - 1) * reg_ms + qr_ms) / cfg.kron_freq

        print(f"{name:<28} | {reg_ms:8.3f} {qr_ms:9.3f} {amort_ms:9.3f} | {state_mb:9.2f} {qr_peak_mb:10.2f}")
        _cleanup(opt, *params)


@torch.no_grad()
def _eval_loss(compiled_m, get_batch, cfg: Config, eval_iters: int = 20) -> float:
    compiled_m.eval()
    tot = 0.0
    for _ in range(eval_iters):
        x, y = get_batch("val", cfg.block_size)
        _, loss = compiled_m(x, y)
        tot += float(loss.item())
    compiled_m.train()
    return tot / eval_iters


def bench_training_loss(cfg: Config, get_batch, steps: int = 600):
    print("\n" + "=" * 100)
    print(f"3. REAL OPENWEBTEXT LOSS COMPARISON ({steps} steps, Zipf-IS-Worep GPT)")
    print("=" * 100)

    for name, kind, kw in _build_variants(cfg):
        gc.collect()
        torch.cuda.empty_cache()
        utils.seed_all(cfg.seed)
        m = GPT(cfg).to(cfg.device)
        m.refresh_vocab_tree()
        opt = _make_opt(list(m.parameters()), cfg, kind, kw)
        compiled_m = torch.compile(m)

        torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()
        loss_hist = []

        for step_idx in range(1, steps + 1):
            bx, by = get_batch("train", cfg.block_size)
            m.track_targets(by)
            opt.zero_grad(set_to_none=True)
            _, loss = compiled_m(bx, by)
            loss.backward()
            opt.step()

            if step_idx % cfg.v11_interval == 0:
                m.refresh_vocab_tree()
            elif step_idx % cfg.reproj_interval == 0:
                m.refresh_leaf_centroids()

            if step_idx % 100 == 0 or step_idx == steps:
                loss_hist.append(f"{step_idx}:{loss.item():.3f}")

        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t_start
        val_loss = _eval_loss(compiled_m, get_batch, cfg, eval_iters=20)
        state_mb = _v2_mem_breakdown(opt)
        peak_mb = _mb(torch.cuda.max_memory_allocated())
        print(
            f"{name:<28} | val={val_loss:.4f} | wall={wall_s:6.2f}s | "
            f"state={state_mb:6.1f}MB | peak={peak_mb:6.1f}MB | {' '.join(loss_hist)}"
        )
        _cleanup(compiled_m, m, opt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is required."
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    base = Config()
    _, vocab_size = utils.get_meta(base.dataset, always_byte=base.always_byte)
    cfg = Config(vocab_size=vocab_size)

    k_heavy = min(cfg.k_heavy, max(0, cfg.vocab_size - cfg.k_bank))
    v_tail = max(1, cfg.vocab_size - k_heavy)
    depth = cfg.tree_depth if v_tail > 2048 else 4
    M = 1 << depth
    k_c = min(cfg.v11_k_coarse, max(2, M // 2))
    eff_n = min(cfg.v11_sub_n, v_tail)
    warmup_kmeans_graphs([(k_c, cfg.n_embd)], sub_n=eff_n, metric="poincare", half_x=True, device=cfg.device)
    warmup_polish_graphs([(k_c, cfg.n_embd)], sub_n=eff_n, steps=cfg.polish_steps, metric="poincare", half_x=True, device=cfg.device)

    # 1) Small GPT optimizer benchmark
    m_small = GPT(cfg).to(cfg.device)
    small_specs = [(tuple(p.shape), p.dtype) for p in m_small.parameters()]
    _cleanup(m_small)
    bench_opt_speed_and_mem("1. SMALL GPT OPTIMIZER BENCHMARK (L=4, D=256, MLP=1024, fp32)", small_specs, cfg)

    # 2) Big-model optimizer scaling simulation (~380M params in bf16: L=12, D=1536, MLP=4096)
    big_specs = [((cfg.vocab_size, 1536), torch.bfloat16)]
    for _ in range(12):
        big_specs.extend([
            ((1536,), torch.float32),
            ((4608, 1536), torch.bfloat16),
            ((1536, 1536), torch.bfloat16),
            ((1536,), torch.float32),
            ((4096, 1536), torch.bfloat16),
            ((1536, 4096), torch.bfloat16),
        ])
    big_specs.append(((1536,), torch.float32))
    bench_opt_speed_and_mem("2. BIG-MODEL OPTIMIZER SCALING (L=12, D=1536, MLP=4096, V=50304, bf16)", big_specs, cfg)

    # 3) Real openwebtext loss comparison
    if not args.skip_train:
        get_batch = utils.get_get_batch(cfg.block_size, cfg.batch_size, cfg.dataset, cfg.device)
        bench_training_loss(cfg, get_batch, steps=args.steps)


if __name__ == "__main__":
    main()