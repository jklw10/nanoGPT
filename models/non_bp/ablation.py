# models/non_bp/ablation.py
import argparse
from dataclasses import replace
import time as _time
import tiktoken
import torch

import parts.utils as utils
from models.non_bp.infer import (
    DEFAULT_AGREE_COLS,
    EXPERT_IDX,
    EXPERT_NAMES,
    META_IDX,
    NonBPConfig,
    eval_mpoe,
    evaluate_ebm_vs_clean,
    evaluate_real_niah,
    fit_mpoe,
    fit_regime_em,
    generate_text,
    load_or_build_sppmi,
    load_or_train_nonbp_model,
)


def _without_experts(drop_names) -> list[int]:
    drop = set(drop_names)
    return [i for i, n in enumerate(EXPERT_NAMES) if n not in drop]


def _keep_experts(keep_names) -> list[int]:
    return [EXPERT_IDX[n] for n in keep_names]


def _without_agree(drop_meta_names) -> list[int]:
    drop = {META_IDX[n] for n in drop_meta_names}
    return [c for c in DEFAULT_AGREE_COLS if c not in drop]


def _keep_agree(keep_meta_names) -> list[int]:
    return [META_IDX[n] for n in keep_meta_names]


def _mean_expert_weights(fit_res: dict, M: torch.Tensor) -> dict[str, float]:
    cols = fit_res["cols"]
    w_tot = torch.zeros(len(cols), device=M.device, dtype=torch.float64)
    n_tot = 0.0
    for rnm, vm in fit_res["regimes_fn"](M):
        cnt = float(vm.sum().item())
        if cnt > 0.0:
            w_tot += fit_res["w"][rnm].to(M.device, dtype=torch.float64) * cnt
            n_tot += cnt
    w_avg = (w_tot / max(1.0, n_tot)).tolist()
    return {EXPERT_NAMES[c]: w for c, w in zip(cols, w_avg)}


def _head_tag(fit_res: dict, is_mpoe: bool = False) -> str:
    tag = f"{len(fit_res['cols'])}/{len(fit_res['agree_meta_cols'])}"
    return f"{tag}+M" if is_mpoe else tag


def _variant_label(nm: str, best_lean: str, best_overall: str) -> str:
    marks = []
    if nm == best_lean:
        marks.append("L")
    if nm == best_overall:
        marks.append("*")
    return f"{nm}{' [' + ','.join(marks) + ']' if marks else ''}"


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Leave-one-out ablation benchmark for Non-BP architecture")
    ap.add_argument("--steps", type=int, default=2500, help="Training steps per model (e.g. 500, 2500, or 10000)")
    ap.add_argument("--retrain", action="store_true", help="Force retrain checkpoint")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile during training")
    ap.add_argument("--no-bf16", action="store_true", help="Disable bf16 during training")
    ap.add_argument("--sppmi", type=str, default="data/SPPMI/sppmi_best.pt", help="Path to SPPMI cache file")
    args = ap.parse_args()
    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(
        base_cfg,
        vocab_size=V_sz,
        max_iters=args.steps,
        compile_train=not args.no_compile,
        train_bf16=not args.no_bf16,
        sppmi_cache_path=args.sppmi,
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

    all_cols = list(range(len(EXPERT_NAMES)))
    ag_all = list(DEFAULT_AGREE_COLS)
    ag_min = _keep_agree(("agree_bi_ctx", "agree_1_base"))

    expert_loo = {
        f"-{nm}": dict(cols=_without_experts((nm,)), agree_meta_cols=ag_all)
        for nm in EXPERT_NAMES
    }
    group_loo = {
        "-grp_flow_doc": dict(cols=_without_experts(("flow", "flow_soft", "doc_uni")), agree_meta_cols=ag_all),
        "-grp_tok_attn": dict(cols=_without_experts(("tok_base", "tok_rec")), agree_meta_cols=ag_all),
        "-grp_dmh": dict(cols=_without_experts(("dmh_uni", "dmh_bi")), agree_meta_cols=ag_all),
        "-grp_arc_cones": dict(cols=_without_experts(("arc_seq", "arc_class", "arc_skip", "arc_all")), agree_meta_cols=ag_all),
        "-grp_arc+poe": dict(cols=_without_experts(("arc_seq", "arc_class", "arc_skip", "arc_all", "poe_final")), agree_meta_cols=ag_all),
        "-grp_mem_all": dict(cols=_without_experts(("tok_base", "tok_rec", "dmh_uni", "dmh_bi")), agree_meta_cols=ag_all),
    }
    agree_loo = {
        "-agree_gate": dict(cols=all_cols, agree_meta_cols=[]),
        "-ag_1_ctx": dict(cols=all_cols, agree_meta_cols=_without_agree(("agree_1_ctx",))),
        "-ag_bi_ctx": dict(cols=all_cols, agree_meta_cols=_without_agree(("agree_bi_ctx",))),
        "-ag_1_base": dict(cols=all_cols, agree_meta_cols=_without_agree(("agree_1_base",))),
    }
    combo_specs = {
        "lean_4h": dict(cols=_keep_experts(("poe_final", "flow", "tok_base", "tok_rec")), agree_meta_cols=ag_min),
        "lean_5h": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "tok_base", "tok_rec")), agree_meta_cols=ag_min),
        "lean_6h": dict(cols=_keep_experts(("poe_final", "flow", "flow_soft", "doc_uni", "tok_base", "tok_rec")), agree_meta_cols=ag_all),
    }

    ablation_specs = {
        "full": dict(cols=all_cols, agree_meta_cols=ag_all),
        **expert_loo,
        **group_loo,
        **agree_loo,
        **combo_specs,
    }

    fits5 = {nm: fit_regime_em(Pc5, Mc5, Pv5, Mv5, **kw) for nm, kw in ablation_specs.items()}
    r_full = fits5["full"]
    w_full = _mean_expert_weights(r_full, Mv5)

    mpoe_parents = ("full", "lean_6h", "lean_5h")
    mpoe_fits = {}
    for p_nm in mpoe_parents:
        k_nm = f"{p_nm}+mpoe"
        print(f"  -> fit_mpoe({p_nm})")
        r_m = fit_mpoe(m, calib512, val512, fits5[p_nm])
        mpoe_fits[k_nm] = r_m
        fits5[k_nm] = r_m

    lean_names = tuple(combo_specs.keys())
    overall_cands = ("full",) + lean_names + tuple(mpoe_fits.keys())
    best_lean = min(lean_names, key=lambda k: fits5[k]["val_ce"])
    best_overall = min(overall_cands, key=lambda k: fits5[k]["val_ce"])

    def _print_ce_row(nm: str, r: dict, h_str: str, w_str: str = ""):
        d_ce = r["val_ce"] - r_full["val_ce"]
        d_gen = r["gen"] - r_full["gen"]
        lbl = _variant_label(nm, best_lean, best_overall)
        print(
            f"{lbl:<21} | {h_str:>6} | {w_str:>6} | {r['val_ce']:7.4f} ({d_ce:+7.4f}) | "
            f"{r['b_16_63']:7.4f} | {r['b_64_255']:7.4f} | {r['b_256_511']:8.4f} | "
            f"{r['gen']:7.4f} ({d_gen:+7.4f})"
        )

    print("\n[1] T=512 LEAVE-ONE-OUT & PRUNED COMBOS: OPENWEBTEXT CE  (Δ > 0 worse | +M uses flow_soft/tok_rec/arc_all in _mpoe_log4)")
    print(f"{'Variant':<21} | {'exp/ag':>6} | {'w_full':>6} | {'val_ce (Δce)':>17} | {'16..63':>7} | {'64..255':>7} | {'256..511':>8} | {'gen@511 (Δgen)':>17}")
    print("-" * 112)
    _print_ce_row("full", r_full, _head_tag(r_full), f"{sum(w_full.values()):6.3f}")
    print("-" * 112)
    for nm in expert_loo:
        _print_ce_row(nm, fits5[nm], _head_tag(fits5[nm]), f"{w_full[nm[1:]]:6.4f}")
    print("-" * 112)
    for nm in group_loo:
        _print_ce_row(nm, fits5[nm], _head_tag(fits5[nm]), "  --  ")
    print("-" * 112)
    for nm in agree_loo:
        _print_ce_row(nm, fits5[nm], _head_tag(fits5[nm]), "  --  ")
    print("-" * 112)
    for nm in combo_specs:
        _print_ce_row(nm, fits5[nm], _head_tag(fits5[nm]), "  --  ")
    print("-" * 112)
    for nm in mpoe_fits:
        _print_ce_row(nm, fits5[nm], _head_tag(fits5[nm], is_mpoe=True), "  --  ")
    print(f"  [SELECTED] best_lean={best_lean} ({_head_tag(fits5[best_lean])}) | best_overall={best_overall} ({_head_tag(fits5[best_overall], is_mpoe=best_overall in mpoe_fits)})")

    utils.seed_all(cfg.seed + 701); n_1t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 702); n_2t = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 703); n_ow = evaluate_real_niah(m, rows512, fits5, 0.75, contextual=True, overwrite=True, rare_only=False)
    utils.seed_all(cfg.seed + 704); n_2tr = evaluate_real_niah(m, rows512, fits5, 0.10, contextual=True, overwrite=False, rare_only=True)

    print("\n[2] T=512 LEAVE-ONE-OUT & PRUNED COMBOS: REAL-TEXT NIAH (Unfiltered 25k..48k & Rare)")
    print(f"{'Variant':<21} | {'1tok@10%':>8} | {'2tok@10%':>8} | {'2tok_OW (New>Old)':>18} | {'Rare 2tok@10%':>13}")
    print("-" * 79)
    for nm in fits5:
        if nm in ("-flow", "-grp_flow_doc", "-agree_gate", "lean_4h", "full+mpoe"):
            print("-" * 79)
        lbl = _variant_label(nm, best_lean, best_overall)
        print(f"{lbl:<21} | {n_1t[nm][0]:7.1f}% | {n_2t[nm][0]:7.1f}% | {n_ow[nm][0]:6.1f}% ({n_ow[nm][2]:5.1f}%) | {n_2tr[nm][0]:12.1f}%")

    Pc10, Mc10 = m.collect_all(calib1024)
    Pv10, Mv10 = m.collect_all(val1024)
    print("\n[3] ZERO-SHOT LENGTH EXTRAPOLATION (T_train=512 -> T_eval=1024 & 2048)")
    print(f"{'Variant':<21} | {'exp/ag':>6} | {'1024_ce (Δce)':>17} | {'256..511':>8} | {'512..1023':>9} | {'T=2048 1tok':>11} | {'T=2048 2tok':>11}")
    print("-" * 100)
    extrap_em = (
        "full",
        "-grp_flow_doc",
        "-grp_tok_attn",
        "-grp_dmh",
        "-grp_arc+poe",
        "-agree_gate",
        "lean_4h",
        "lean_5h",
        "lean_6h",
    )
    fits10 = {nm: fit_regime_em(Pc10, Mc10, Pv10, Mv10, **ablation_specs[nm]) for nm in extrap_em}
    for p_nm in mpoe_parents:
        k_nm = f"{p_nm}+mpoe"
        fits10[k_nm] = eval_mpoe(m, val1024, fits10[p_nm], mpoe_fits[k_nm])

    utils.seed_all(cfg.seed + 911); e2048_1t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=False, rare_only=False)
    utils.seed_all(cfg.seed + 912); e2048_2t = evaluate_real_niah(m, rows2048, fits10, 0.10, contextual=True, rare_only=False)
    base10_ce = fits10["full"]["val_ce"]
    for nm in extrap_em + tuple(mpoe_fits.keys()):
        if nm in ("lean_4h", "full+mpoe"):
            print("-" * 100)
        r = fits10[nm]
        d10 = r["val_ce"] - base10_ce
        lbl = _variant_label(nm, best_lean, best_overall)
        print(
            f"{lbl:<21} | {_head_tag(r, is_mpoe=nm in mpoe_fits):>6} | {r['val_ce']:7.4f} ({d10:+7.4f}) | "
            f"{r['b_256_511']:8.4f} | {r['b_512p']:9.4f} | {e2048_1t[nm][0]:10.1f}% | {e2048_2t[nm][0]:10.1f}%"
        )

    enc = tiktoken.get_encoding("gpt2")
    filler = " The regional committee reviewed quarterly logistics across several warehouses before publishing its annual operational report on Tuesday morning." * 12
    p_recall = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler + " Later that night the inspector opened the vault where Detective Mara Vance had locked the emerald")
    p_ow = enc.encode("Detective Mara Vance locked the emerald ledger inside Vault 47B." + filler[:400] + " Wait, updated order: Detective Mara Vance locked the emerald crown inside Vault 92K." + filler[:400] + " Finally, the inspector checked what Detective Mara Vance had locked inside the emerald")
    p_open = enc.encode(" she was snatched, drugged and held hostage for six days by a group calling itself Black Death after being lured to a")

    fr_best = fits5[best_overall]
    print(f"\n[4] GENERATION & INCREMENTAL DECODER CHECK (best_overall={best_overall})")
    for name, prompt, nt in (("Recall", p_recall, 24), ("OW", p_ow, 24), ("Open", p_open, 40)):
        for dm in ("clean", "ebm"):
            txt, st_g = generate_text(m, fr_best, prompt, decode, n_tokens=nt, mode=dm, return_stats=True)
            print(f"  [{name:<6} {dm:<5} | nll_raw={st_g['nll_raw']:.3f} nll_pen={st_g['nll_pen']:.3f}]: {txt!r}")

    if best_lean != best_overall:
        fr_lean = fits5[best_lean]
        print(f"\n  [best_lean={best_lean} clean sanity check]")
        for name, prompt, nt in (("Recall", p_recall, 24), ("OW", p_ow, 24), ("Open", p_open, 40)):
            txt, st_g = generate_text(m, fr_lean, prompt, decode, n_tokens=nt, mode="clean", return_stats=True)
            print(f"  [{name:<6} clean | nll_raw={st_g['nll_raw']:.3f} nll_pen={st_g['nll_pen']:.3f}]: {txt!r}")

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

    print(f"\n[5] CLEAN VS EBM TEACHER-FORCED LOSSES ON VAL512 ({best_overall}, k=4, disc=0.50)")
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

    final_keys = []
    for k in ("full", best_lean, "full+mpoe", best_overall):
        if k not in final_keys:
            final_keys.append(k)
    final_fits5 = {k: fits5[k] for k in final_keys}
    final_fits10 = {k: fits10[k] for k in final_keys}

    utils.seed_all(cfg.seed + 801); f5_1t10 = evaluate_real_niah(m, rows512, final_fits5, 0.10, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 802); f5_1t50 = evaluate_real_niah(m, rows512, final_fits5, 0.50, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 803); f5_2t10 = evaluate_real_niah(m, rows512, final_fits5, 0.10, contextual=True, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 804); f5_2t50 = evaluate_real_niah(m, rows512, final_fits5, 0.50, contextual=True, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 805); f5_ow = evaluate_real_niah(m, rows512, final_fits5, 0.75, contextual=True, overwrite=True, rare_only=False)
    utils.seed_all(cfg.seed + 806); f5_rare = evaluate_real_niah(m, rows512, final_fits5, 0.10, contextual=True, overwrite=False, rare_only=True)

    print("\n[6a] FINAL NIAH CHECKS @ T=512 (full vs best_lean vs best_overall)")
    print(f"{'Variant':<21} | {'exp/ag':>6} | {'1t@10%':>7} | {'1t@50%':>7} | {'2t@10%':>7} | {'2t@50%':>7} | {'OW (New>Old)':>16} | {'Rare 2t':>7}")
    print("-" * 100)
    for k in final_keys:
        lbl = _variant_label(k, best_lean, best_overall)
        print(
            f"{lbl:<21} | {_head_tag(final_fits5[k], is_mpoe=k in mpoe_fits):>6} | "
            f"{f5_1t10[k][0]:6.1f}% | {f5_1t50[k][0]:6.1f}% | {f5_2t10[k][0]:6.1f}% | {f5_2t50[k][0]:6.1f}% | "
            f"{f5_ow[k][0]:5.1f}% ({f5_ow[k][2]:5.1f}%) | {f5_rare[k][0]:6.1f}%"
        )

    utils.seed_all(cfg.seed + 921); f20_1t10 = evaluate_real_niah(m, rows2048, final_fits10, 0.10, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 922); f20_1t50 = evaluate_real_niah(m, rows2048, final_fits10, 0.50, contextual=False, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 923); f20_2t10 = evaluate_real_niah(m, rows2048, final_fits10, 0.10, contextual=True, overwrite=False, rare_only=False)
    utils.seed_all(cfg.seed + 924); f20_ow = evaluate_real_niah(m, rows2048, final_fits10, 0.75, contextual=True, overwrite=True, rare_only=False)

    print("\n[6b] FINAL NIAH CHECKS @ T=2048 (zero-shot, full vs best_lean vs best_overall)")
    print(f"{'Variant':<21} | {'exp/ag':>6} | {'1t@10%':>7} | {'1t@50%':>7} | {'2t@10%':>7} | {'OW (New>Old)':>16}")
    print("-" * 79)
    for k in final_keys:
        lbl = _variant_label(k, best_lean, best_overall)
        print(
            f"{lbl:<21} | {_head_tag(final_fits10[k], is_mpoe=k in mpoe_fits):>6} | "
            f"{f20_1t10[k][0]:6.1f}% | {f20_1t50[k][0]:6.1f}% | {f20_2t10[k][0]:6.1f}% | "
            f"{f20_ow[k][0]:5.1f}% ({f20_ow[k][2]:5.1f}%)"
        )


if __name__ == "__main__":
    main()