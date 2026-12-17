# models/non_bp/ablation.py
import argparse
from dataclasses import replace
import tiktoken
import torch

import time as _time
import parts.utils as utils
from models.non_bp.core import (
    EXPERT_NAMES,
    NonBPConfig,
    eval_mpoe,
    evaluate_real_niah,
    fit_mpoe,
    fit_regime_em,
    generate_text,
    load_or_build_sppmi,
    load_or_train_nonbp_model,
)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Head-to-head benchmark for Non-BP recipes")
    ap.add_argument("--steps", type=int, default=2500, help="Training steps per model (e.g. 500, 2500, or 10000)")
    ap.add_argument("--retrain", action="store_true", help="Force retrain checkpoint")
    args = ap.parse_args()

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=args.steps)
    sppmi_uv = load_or_build_sppmi(cfg, V_sz)

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    gb1024 = utils.get_get_batch(1024, 8, cfg.dataset, cfg.device)
    gb2048 = utils.get_get_batch(2048, 8, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99); calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed); val512 = [gb512("val", 512) for _ in range(12)]
    utils.seed_all(cfg.seed + 101); calib1024 = [gb1024("val", 1024) for _ in range(6)]
    utils.seed_all(cfg.seed + 102); val1024 = [gb1024("val", 1024) for _ in range(8)]
    utils.seed_all(cfg.seed + 901); rows2048 = torch.cat([gb2048("val", 2048)[0] for _ in range(2)], dim=0)
    rows512 = torch.cat([vx for vx, _ in val512[:2]], dim=0)

    m, _ = load_or_train_nonbp_model(
        cfg,
        sppmi_uv,
        ckpt_path=f"out/nonbp_trained_B{cfg.batch_size}_{cfg.max_iters}.pt",
        force_retrain=args.retrain,
        label=f"nonbp_B{cfg.batch_size}_{cfg.max_iters}",
    )
    if m.dev.type == "cuda":
        torch.cuda.empty_cache()
        print(f"[MEM] post-train alloc={torch.cuda.memory_allocated()/1e9:.2f}GB reserved={torch.cuda.memory_reserved()/1e9:.2f}GB", flush=True)

    t_c = _time.perf_counter()
    print("[STAGE] collect_all(calib512)...", end=" ", flush=True)
    Pc5, Mc5 = m.collect_all(calib512)
    print(f"{_time.perf_counter()-t_c:.1f}s | collect_all(val512)...", end=" ", flush=True)
    t_c = _time.perf_counter()
    Pv5, Mv5 = m.collect_all(val512)
    print(f"{_time.perf_counter()-t_c:.1f}s", flush=True)

    base = list(range(10))
    hier = list(range(16, 30))
    all_cols = list(range(len(EXPERT_NAMES)))

    ablation_specs = {
        "1_backbone_only":       dict(cols=base),
        "2_+flow_soft_0.12":     dict(cols=base + [10]),
        "3_+dual_flow(base)":    dict(cols=base + [10, 12]),
        "4_+dmh32 (quant)":      dict(cols=base + [10, 12, 14]),
        "5_+dmh32 (ag3_em)":     dict(cols=base + [10, 12, 14], agree_meta_cols=[6]),
        "6_full (ctx+dmh64bi)":  dict(cols=base + [10, 11, 12, 13, 14, 15], agree_meta_cols=[4, 5, 6]),
        "7_full+hier_ng":        dict(cols=base + [10, 11, 12, 13, 14, 15] + hier, agree_meta_cols=[4, 5, 6]),
        "8_full+mkn+toks":       dict(cols=all_cols, agree_meta_cols=[4, 5, 6]),
    }

    print("\n[1] T=512 COMPONENT ABLATION: OPENWEBTEXT CE")
    print(f"{'Variant':<22} | {'val_ce':>7} | {'16..63':>7} | {'64..255':>7} | {'256..511':>8} | {'gen@511':>7}")
    print("-" * 74)
    fits5 = {}
    for nm, kw in ablation_specs.items():
        r = fit_regime_em(Pc5, Mc5, Pv5, Mv5, **kw)
        fits5[nm] = r
        print(f"{nm:<22} | {r['val_ce']:7.4f} | {r['b_16_63']:7.4f} | {r['b_64_255']:7.4f} | {r['b_256_511']:8.4f} | {r['gen']:7.4f}")

    r_mpoe = fit_mpoe(m, calib512, val512, fits5["8_full+mkn+toks"], Pc_calib=Pc5)
    fits5["9_+mpoe"] = r_mpoe
    print(f"{'9_+mpoe':<22} | {r_mpoe['val_ce']:7.4f} | {r_mpoe['b_16_63']:7.4f} | {r_mpoe['b_64_255']:7.4f} | {r_mpoe['b_256_511']:8.4f} | {r_mpoe['gen']:7.4f}")

    utils.seed_all(cfg.seed + 701); n_1t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 702); n_2t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 703); n_ow = evaluate_real_niah(m, rows512, fits5, 0.75, contextual=True, overwrite=True, rare_only=False)
    utils.seed_all(cfg.seed + 704); n_2tr = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=True)

    print("\n[2] T=512 COMPONENT ABLATION: REAL-TEXT NIAH (Unfiltered 25k..48k & Rare)")
    print(f"{'Variant':<22} | {'1tok@10%':>8} | {'2tok@10%':>8} | {'2tok_OW (New>Old)':>18} | {'Rare 2tok@10%':>13}")
    print("-" * 80)
    for nm in fits5:
        print(f"{nm:<22} | {n_1t[nm][0]:7.1f}% | {n_2t[nm][0]:7.1f}% | {n_ow[nm][0]:6.1f}% ({n_ow[nm][2]:5.1f}%) | {n_2tr[nm][0]:12.1f}%")

    Pc10, Mc10 = m.collect_all(calib1024)
    Pv10, Mv10 = m.collect_all(val1024)
    print("\n[3] ZERO-SHOT LENGTH EXTRAPOLATION (T_train=512 -> T_eval=1024 & 2048)")
    print(f"{'Variant':<22} | {'1024_ce':>7} | {'256..511':>8} | {'512..1023':>9} | {'T=2048 1tok':>11} | {'T=2048 2tok':>11}")
    print("-" * 82)
    extrap_em = ("1_backbone_only", "2_+flow_soft_0.12", "6_full (ctx+dmh64bi)", "7_full+hier_ng", "8_full+mkn+toks")
    fits10 = {nm: fit_regime_em(Pc10, Mc10, Pv10, Mv10, **ablation_specs[nm]) for nm in extrap_em}
    fits10["9_+mpoe"] = eval_mpoe(m, val1024, fits10["8_full+mkn+toks"], r_mpoe)

    utils.seed_all(cfg.seed + 911); e2048_1t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=False, rare_only=False)
    utils.seed_all(cfg.seed + 912); e2048_2t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=True, rare_only=False)
    for nm in extrap_em + ("9_+mpoe",):
        r = fits10[nm]
        print(f"{nm:<22} | {r['val_ce']:7.4f} | {r['b_256_511']:8.4f} | {r['b_512p']:9.4f} | {e2048_1t[nm][0]:10.1f}% | {e2048_2t[nm][0]:10.1f}%")

    enc = tiktoken.get_encoding("gpt2")
    filler = " The regional committee reviewed quarterly logistics across several warehouses before publishing its annual operational report on Tuesday morning." * 12
    p_recall = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler + " Later that night the inspector opened the vault where Detective Mara Vance had locked the emerald")
    p_ow = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler[:400] + " Wait, updated order: Detective Mara Vance locked the emerald crown inside Vault 92K." + filler[:400] + " Finally, the inspector checked what Detective Mara Vance had locked inside the emerald")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")

    fr_best = fits5["9_+mpoe"]
    print("\n[4] GENERATION & INCREMENTAL BEAM CHECK (9_+mpoe)")
    print("  [Recall Beam ]:", repr(generate_text(m, fr_best, p_recall, decode, n_tokens=24, mode="beam")))
    print("  [OW     Beam ]:", repr(generate_text(m, fr_best, p_ow, decode, n_tokens=24, mode="beam")))
    print("  [Open   Clean]:", repr(generate_text(m, fr_best, p_open, decode, n_tokens=40, mode="clean")))
    print("  [Open   Beam ]:", repr(generate_text(m, fr_best, p_open, decode, n_tokens=40, mode="beam")))

    p2048 = rows2048[0, :2048].tolist()
    for dm in ("clean", "beam"):
        utils.seed_all(cfg.seed + 1)
        _ = generate_text(m, fr_best, p2048, decode, n_tokens=2, mode=dm)
        utils.seed_all(cfg.seed + 1)
        _, stats = generate_text(m, fr_best, p2048, decode, n_tokens=16, mode=dm, return_stats=True)
        dt = stats["total"]
        print(
            f"  [Speed T=2048 {dm:<5}]: {1000.0*dt/16:6.1f} ms/tok ({16/dt:5.1f} tok/s) | "
            f"prefill={1000.0*stats['prefill']:5.1f}ms, decode-only={1000.0*stats['decode']/16:5.1f} ms/tok ({16/stats['decode']:5.1f} tok/s)"
        )


if __name__ == "__main__":
    main()