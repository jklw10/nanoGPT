# models/non_bp/benchmark_top5_sppmi.py
import argparse
from dataclasses import replace
import math
import os
import time
import torch

import parts.utils as utils
from models.non_bp.core import (
    NonBPConfig,
    evaluate_real_niah,
    fit_regime_em,
    load_or_train_nonbp_model,
)
from models.non_bp.tsppmi import (
    build_weighted_cooc,
    collect_per_offset_cooc,
    factorize_sppmi_recipe,
)

TOP5_RECIPES = {
    "1_dyadic_inv_d": dict(
        shift_k=2.0, cds=0.75, eig_pow=0.50, matrix_mode="sppmi",
        fallback_mode="floor_inv_d", post_u="thm43_center", post_v="thm43_center",
    ),
    "2_dyadic_eb1": dict(
        shift_k=2.0, cds=0.75, eig_pow=0.50, matrix_mode="sppmi",
        fallback_mode="eb_unit", post_u="thm43_center", post_v="thm43_center",
    ),
    "3_dyadic_eb_sqrtd": dict(
        shift_k=2.0, cds=0.75, eig_pow=0.50, matrix_mode="sppmi",
        fallback_mode="eb_sqrt_d", post_u="thm43_center", post_v="thm43_center",
    ),
    "4_dyadic_zero_only": dict(
        shift_k=2.0, cds=0.75, eig_pow=0.50, matrix_mode="sppmi",
        fallback_mode="zero_only", post_u="thm43_center", post_v="thm43_center",
    ),
    "5_dyad_sph_fp": dict(
        shift_k=2.0, cds=0.75, eig_pow=0.50, matrix_mode="sppmi",
        fallback_mode="floor_inv_d", post_u="thm43_sph_fp", post_v="thm43_sph_fp",
    ),
}


def load_or_factor_top5(cfg: NonBPConfig, force_rebuild: bool = False, n_batches: int = 4096):
    os.makedirs("data/SPPMI/top5", exist_ok=True)
    dev = torch.device(cfg.device)

    all_cached = all(
        os.path.exists(f"data/SPPMI/top5/{name}.pt") for name in TOP5_RECIPES
    )

    bases = {}
    if all_cached and not force_rebuild:
        print("[SPPMI] Loading all 5 cached bases from data/SPPMI/top5/...")
        for name in TOP5_RECIPES:
            ck = torch.load(f"data/SPPMI/top5/{name}.pt", map_location=dev, weights_only=True)
            bases[name] = (ck["U_sem"].to(dev), ck["V_sem"].to(dev), ck.get("info", {}))
        return bases

    print(f"[SPPMI] Collecting {n_batches}-batch co-occurrence matrix for dyadic factoring...")
    get_batch_64 = utils.get_get_batch(64, 64, cfg.dataset, cfg.device)
    max_off = max(4, int(math.ceil(math.log2(cfg.d_rand))))
    acc_k, acc_c = collect_per_offset_cooc(get_batch_64, dev, n_batches, max_off, cfg.seed)

    w_dyad_d = {o: 0.5 ** (o - 1) for o in range(1, max_off + 1)}
    uk, uw, rc, cc = build_weighted_cooc(acc_k, acc_c, w_dyad_d, cfg.vocab_size, dev, symmetrize=False)
    del acc_k, acc_c
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    for name, kw in TOP5_RECIPES.items():
        ck_path = f"data/SPPMI/top5/{name}.pt"
        if os.path.exists(ck_path) and not force_rebuild:
            ck = torch.load(ck_path, map_location=dev, weights_only=True)
            bases[name] = (ck["U_sem"].to(dev), ck["V_sem"].to(dev), ck.get("info", {}))
            continue

        print(f"  Factoring recipe '{name}'...")
        U_sem, V_sem, info = factorize_sppmi_recipe(
            uk, uw, rc, cc, cfg.vocab_size, cfg.d_rand, dev, cfg.seed, **kw
        )
        torch.save({"U_sem": U_sem.cpu(), "V_sem": V_sem.cpu(), "info": info}, ck_path)
        bases[name] = (U_sem, V_sem, info)

    return bases


def evaluate_candidate(m, calib512, val512, rows512, cfg: NonBPConfig):
    Pc, Mc = m.collect_all(calib512)
    Pv, Mv = m.collect_all(val512)

    base = list(range(10))
    hier = list(range(16, 30))
    specs = {
        "1_backbone": dict(cols=base),
        "6_full":     dict(cols=base + [10, 11, 12, 13, 14, 15], agree_meta_cols=[4, 5, 6]),
        "7_hier":     dict(cols=base + [10, 11, 12, 13, 14, 15] + hier, agree_meta_cols=[4, 5, 6]),
    }
    fits = {nm: fit_regime_em(Pc, Mc, Pv, Mv, **kw) for nm, kw in specs.items()}

    utils.seed_all(cfg.seed + 701)
    n_1t = evaluate_real_niah(m, rows512, fits, 0.10, contextual=False, overwrite=False)
    utils.seed_all(cfg.seed + 702)
    n_2t = evaluate_real_niah(m, rows512, fits, 0.10, contextual=True, overwrite=False)
    utils.seed_all(cfg.seed + 703)
    n_ow = evaluate_real_niah(m, rows512, fits, 0.75, contextual=True, overwrite=True)

    return {
        "bb_ce":   fits["1_backbone"]["val_ce"],
        "full_ce": fits["6_full"]["val_ce"],
        "hier_ce": fits["7_hier"]["val_ce"],
        "gen_511": fits["7_hier"]["gen"],
        "niah_1t": n_1t["7_hier"][0],
        "niah_2t": n_2t["7_hier"][0],
        "niah_ow": n_ow["7_hier"][0],
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser(description="Head-to-head benchmark for Top-5 SPPMI recipes")
    ap.add_argument("--steps", type=int, default=500, help="Training steps per model (e.g. 500 or 2500)")
    ap.add_argument("--retrain", action="store_true", help="Force retrain all checkpoints")
    ap.add_argument("--rebuild-sppmi", action="store_true", help="Force recompute SVD bases")
    ap.add_argument("--save-winner", action="store_true", default=True, help="Copy winner to data/SPPMI/sppmi_best.pt")
    args = ap.parse_args()

    base_cfg = NonBPConfig()
    decode, V_sz = utils.get_meta(base_cfg.dataset, always_byte=base_cfg.always_byte)
    cfg = replace(base_cfg, vocab_size=V_sz, max_iters=args.steps)

    gb512 = utils.get_get_batch(512, 16, cfg.dataset, cfg.device)
    utils.seed_all(cfg.seed + 99)
    calib512 = [gb512("val", 512) for _ in range(10)]
    utils.seed_all(cfg.seed)
    val512 = [gb512("val", 512) for _ in range(12)]
    rows512 = torch.cat([vx for vx, _ in val512[:2]], dim=0)

    bases = load_or_factor_top5(cfg, force_rebuild=args.rebuild_sppmi)

    results = {}
    print(f"\n[BENCHMARK] Evaluating Top 5 Recipes at {args.steps} steps ({args.steps * 64 * 512 / 1e6:.1f}M tokens):")

    for name, (U_sem, V_sem, info) in bases.items():
        tag = f"top5_{name}_{args.steps}"
        ckpt_path = f"out/benchmark_{tag}.pt"
        print(f"\n---> Training / Evaluating {name}...")

        m, dt_train = load_or_train_nonbp_model(
            cfg,
            (U_sem, V_sem),
            ckpt_path=ckpt_path,
            force_retrain=args.retrain,
            label=tag,
        )

        res = evaluate_candidate(m, calib512, val512, rows512, cfg)
        res["train_dt"] = dt_train
        results[name] = res

        print(f"     Backbone CE: {res['bb_ce']:.4f} | Full CE: {res['full_ce']:.4f} | Hier CE: {res['hier_ce']:.4f} | NIAH 2tok: {res['niah_2t']:.1f}%")

        del m
        if cfg.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ------------------ PRINT LEADERBOARD ------------------
    print("\n" + "=" * 105)
    print(f"                     TOP 5 SPPMI HEAD-TO-HEAD LEADERBOARD ({args.steps} STEPS)")
    print("=" * 105)
    hdr = f"{'Rank':<4} | {'Recipe Name':<20} | {'Hier CE':>8} | {'Full CE':>8} | {'BB CE':>8} | {'gen@511':>8} | {'NIAH 1t':>7} | {'NIAH 2t':>7} | {'NIAH OW':>7}"
    print(hdr)
    print("-" * len(hdr))

    sorted_results = sorted(results.items(), key=lambda x: x[1]["hier_ce"])
    for rank_idx, (name, r) in enumerate(sorted_results, 1):
        print(
            f"#{rank_idx:<3} | {name:<20} | {r['hier_ce']:8.4f} | {r['full_ce']:8.4f} | {r['bb_ce']:8.4f} | "
            f"{r['gen_511']:8.4f} | {r['niah_1t']:6.1f}% | {r['niah_2t']:6.1f}% | {r['niah_ow']:6.1f}%"
        )
    print("=" * 105)

    winner_name, win_r = sorted_results[0]
    print(f"\nWinner: {winner_name} (Hier CE: {win_r['hier_ce']:.4f}, NIAH 2tok: {win_r['niah_2t']:.1f}%)")

    if args.save_winner:
        out_path = "data/SPPMI/sppmi_best.pt"
        u_win, v_win, _ = bases[winner_name]
        torch.save({
            "U_sem": u_win.cpu(),
            "V_sem": v_win.cpu(),
            "meta": {
                "dataset": cfg.dataset,
                "vocab_size": cfg.vocab_size,
                "d_dim": cfg.d_rand,
                "recipe": winner_name,
                "steps_benchmarked": args.steps,
                "val_hier_ce": win_r["hier_ce"],
                **TOP5_RECIPES[winner_name],
            },
        }, out_path)
        print(f"Saved winning basis ({winner_name}) -> {out_path}")


if __name__ == "__main__":
    main()