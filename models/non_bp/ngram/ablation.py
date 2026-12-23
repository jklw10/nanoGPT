# models/non_bp/ablation.py
import argparse
from dataclasses import replace
import time as _time
import tiktoken
import torch

import parts.utils as utils
from models.non_bp.ngram.infer import (
    DEFAULT_AGREE_COLS,
    EXPERT_IDX,
    EXPERT_NAMES,
    META_IDX,
    NonBPConfig,
    eval_mpoe,
    evaluate_real_niah,
    fit_mpoe,
    fit_regime_em,
    generate_text,
    load_or_build_sppmi,
    load_or_train_nonbp_model,
    evaluate_ebm_vs_clean,
)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Head-to-head ablation benchmark for Pruned Non-BP architecture")
    ap.add_argument("--steps", type=int, default=2500, help="Training steps per model (e.g. 500, 2500, or 10000)")
    ap.add_argument("--retrain", action="store_true", help="Force retrain checkpoint")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile during training")
    ap.add_argument("--no-bf16", action="store_true", help="Disable bf16 during training")
    args = ap.parse_args()

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(
        base_cfg,
        vocab_size=V_sz,
        max_iters=args.steps,
        compile_train=not args.no_compile,
        train_bf16=not args.no_bf16,
    )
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
        print(
            f"[MEM] post-train alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
            f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB",
            flush=True,
        )

    t_c = _time.perf_counter()
    print("[STAGE] collect_all(calib512)...", end=" ", flush=True)
    Pc5, Mc5 = m.collect_all(calib512)
    print(f"{_time.perf_counter()-t_c:.1f}s | collect_all(val512)...", end=" ", flush=True)
    t_c = _time.perf_counter()
    Pv5, Mv5 = m.collect_all(val512)
    print(f"{_time.perf_counter()-t_c:.1f}s", flush=True)

    # Core base experts: non-parametric flow and standard MKN hierarchy
    base_core = [
        EXPERT_IDX[n]
        for n in ("uni", "flow", "p_cont", "bi_kn", "tri_kn", "quad_kn")
    ]
    flow_doc = [EXPERT_IDX["flow_soft_0.12"], EXPERT_IDX["doc_uni"]]
    tok_att = [EXPERT_IDX["tok_flow_0.035"], EXPERT_IDX["tok_rec"]]
    cls_skip_mle = [
        EXPERT_IDX[n]
        for n in ("cls_tri", "cls_quad", "cls_bi2", "skip_tr")
    ]
    all_cols = list(range(len(EXPERT_NAMES)))

    ag1_base = [META_IDX["agree_1_base"]]
    ag_all = list(DEFAULT_AGREE_COLS)

    ablation_specs = {
        "1_base_ng+flow":       dict(cols=base_core, agree_meta_cols=[]),
        "2_+flow_soft_doc":     dict(cols=base_core + flow_doc, agree_meta_cols=[]),
        "3_+tok_attention":     dict(cols=base_core + flow_doc + tok_att, agree_meta_cols=[]),
        "4_+dmh32 (quant)":     dict(cols=base_core + flow_doc + tok_att + [EXPERT_IDX["dmh32"]], agree_meta_cols=[]),
        "5_+dmh32 (ag1_base)":  dict(cols=base_core + flow_doc + tok_att + [EXPERT_IDX["dmh32"]], agree_meta_cols=ag1_base),
        "6_+dmh64_bi":          dict(cols=base_core + flow_doc + tok_att + [EXPERT_IDX["dmh32"], EXPERT_IDX["dmh64_bi"]], agree_meta_cols=ag_all),
        "7_+cls_skip_mle":      dict(cols=base_core + flow_doc + tok_att + [EXPERT_IDX["dmh32"], EXPERT_IDX["dmh64_bi"]] + cls_skip_mle, agree_meta_cols=ag_all),
        "8_full_pruned":        dict(cols=all_cols, agree_meta_cols=ag_all),
    }

    print("\n[1] T=512 COMPONENT ABLATION: OPENWEBTEXT CE")
    print(f"{'Variant':<24} | {'val_ce':>7} | {'16..63':>7} | {'64..255':>7} | {'256..511':>8} | {'gen@511':>7}")
    print("-" * 76)
    fits5 = {}
    for nm, kw in ablation_specs.items():
        r = fit_regime_em(Pc5, Mc5, Pv5, Mv5, **kw)
        fits5[nm] = r
        print(f"{nm:<24} | {r['val_ce']:7.4f} | {r['b_16_63']:7.4f} | {r['b_64_255']:7.4f} | {r['b_256_511']:8.4f} | {r['gen']:7.4f}")

    r_mpoe = fit_mpoe(m, calib512, val512, fits5["8_full_pruned"], Pc_calib=Pc5)
    fits5["9_+mpoe"] = r_mpoe
    print(
        f"{'9_+mpoe':<24} | {r_mpoe['val_ce']:7.4f} | {r_mpoe['b_16_63']:7.4f} | "
        f"{r_mpoe['b_64_255']:7.4f} | {r_mpoe['b_256_511']:8.4f} | {r_mpoe['gen']:7.4f}"
    )

    utils.seed_all(cfg.seed + 701); n_1t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 702); n_2t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 703); n_ow = evaluate_real_niah(m, rows512, fits5, 0.75, contextual=True, overwrite=True, rare_only=False)
    utils.seed_all(cfg.seed + 704); n_2tr = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=True)

    print("\n[2] T=512 COMPONENT ABLATION: REAL-TEXT NIAH (Unfiltered 25k..48k & Rare)")
    print(f"{'Variant':<24} | {'1tok@10%':>8} | {'2tok@10%':>8} | {'2tok_OW (New>Old)':>18} | {'Rare 2tok@10%':>13}")
    print("-" * 82)
    for nm in fits5:
        print(f"{nm:<24} | {n_1t[nm][0]:7.1f}% | {n_2t[nm][0]:7.1f}% | {n_ow[nm][0]:6.1f}% ({n_ow[nm][2]:5.1f}%) | {n_2tr[nm][0]:12.1f}%")

    Pc10, Mc10 = m.collect_all(calib1024)
    Pv10, Mv10 = m.collect_all(val1024)
    print("\n[3] ZERO-SHOT LENGTH EXTRAPOLATION (T_train=512 -> T_eval=1024 & 2048)")
    print(f"{'Variant':<24} | {'1024_ce':>7} | {'256..511':>8} | {'512..1023':>9} | {'T=2048 1tok':>11} | {'T=2048 2tok':>11}")
    print("-" * 84)
    extrap_em = ("1_base_ng+flow", "2_+flow_soft_doc", "6_+dmh64_bi", "7_+cls_skip_mle", "8_full_pruned")
    fits10 = {nm: fit_regime_em(Pc10, Mc10, Pv10, Mv10, **ablation_specs[nm]) for nm in extrap_em}
    fits10["9_+mpoe"] = eval_mpoe(m, val1024, fits10["8_full_pruned"], r_mpoe)

    utils.seed_all(cfg.seed + 911); e2048_1t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=False, rare_only=False)
    utils.seed_all(cfg.seed + 912); e2048_2t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=True, rare_only=False)
    for nm in extrap_em + ("9_+mpoe",):
        r = fits10[nm]
        print(f"{nm:<24} | {r['val_ce']:7.4f} | {r['b_256_511']:8.4f} | {r['b_512p']:9.4f} | {e2048_1t[nm][0]:10.1f}% | {e2048_2t[nm][0]:10.1f}%")

    enc = tiktoken.get_encoding("gpt2")
    filler = " The regional committee reviewed quarterly logistics across several warehouses before publishing its annual operational report on Tuesday morning." * 12
    p_recall = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler + " Later that night the inspector opened the vault where Detective Mara Vance had locked the emerald")
    p_ow = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler[:400] + " Wait, updated order: Detective Mara Vance locked the emerald crown inside Vault 92K." + filler[:400] + " Finally, the inspector checked what Detective Mara Vance had locked inside the emerald")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")

    fr_best = fits5["9_+mpoe"]
    print("\n[4] GENERATION & INCREMENTAL DECODER CHECK (9_+mpoe)")
    for name, prompt, nt in (("Recall", p_recall, 24), ("OW", p_ow, 24), ("Open", p_open, 40)):
        for dm in ("clean", "ebm"):
            txt, st_g = generate_text(m, fr_best, prompt, decode, n_tokens=nt, mode=dm, return_stats=True)
            print(f"  [{name:<6} {dm:<5} | nll_raw={st_g['nll_raw']:.3f} nll_pen={st_g['nll_pen']:.3f}]: {txt!r}")

    p2048 = rows2048[0, :2048].tolist()
    for dm in ("clean", "ebm"):
        utils.seed_all(cfg.seed + 1)
        _ = generate_text(m, fr_best, p2048, decode, n_tokens=2, mode=dm)
        utils.seed_all(cfg.seed + 1)
        _, stats = generate_text(m, fr_best, p2048, decode, n_tokens=16, mode=dm, return_stats=True)
        dt = stats["total"]
        print(
            f"  [Speed T=2048 {dm:<5}]: {1000.0*dt/16:6.1f} ms/tok ({16/dt:5.1f} tok/s) | "
            f"prefill={1000.0*stats['prefill']:5.1f}ms, decode-only={1000.0*stats['decode']/16:5.1f} ms/tok ({16/stats['decode']:5.1f} tok/s)"
        )

    print("\n[5] CLEAN VS EBM TEACHER-FORCED LOSSES ON VAL512 (9_+mpoe, k=4, disc=0.50)")
    ebm_stats = evaluate_ebm_vs_clean(m, val512, fr_best, ebm_k=4, disc=0.50)
    print(
        f"{'Slice':<15} | {'clean_ce':>8} | {'ebm_ce':>8} | {'in_k%':>6} | "
        f"{'k_clean':>7} | {'k_ebm':>7} | {'kt_clean':>8} | {'kt_ebm':>8} | "
        f"{'acc1_c':>7} | {'acc1_e':>7} | {'flips (E/C win)':>15}"
    )
    print("-" * 120)
    for sl, s in ebm_stats.items():
        print(
            f"{sl:<15} | {s['ce_clean']:8.4f} | {s['ce_ebm']:8.4f} | {s['in_topk_pct']:5.1f}% | "
            f"{s['cond_ce_clean']:7.4f} | {s['cond_ce_ebm']:7.4f} | {s['cond_ce_clean_t']:8.4f} | {s['cond_ce_ebm_t']:8.4f} | "
            f"{s['acc1_clean_pct']:6.2f}% | {s['acc1_ebm_pct']:6.2f}% | "
            f"{int(s['flips']):>4} ({int(s['ebm_wins']):>3}/{int(s['clean_wins']):<3})"
        )


if __name__ == "__main__":
    main()