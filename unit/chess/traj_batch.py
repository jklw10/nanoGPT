# traj_batch.py

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

import models.nodenet.nodechess26 as nc
from parts.chess_utils import compute_tracker_bot_metrics_offline, trimmed_mean_k
from parts.utils import rank_biserial_effect, safe_eval_mask, spearman_rank_corr


def format_hp_val(v: float, scale: str) -> str:
    if scale == "int":
        return f"{int(round(v))}"
    if scale == "log" or abs(v) < 0.05:
        return f"{v:.5f}"
    return f"{v:.3f}"


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def to_tensor(x, device="cpu"):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return torch.as_tensor(x, device=device)


def safe_trimmed_mean(val, k: int):
    t = to_tensor(val)
    return trimmed_mean_k(t, k=k)


def summarize_param_drivers(hp_specs, hp_vals, want_mask, avoid_mask, title: str, top_n: int = 14):
    n_w, n_a = int(want_mask.sum()), int(avoid_mask.sum())
    print(f"\n[{title}] (Wanted={n_w} HPs vs Unwanted={n_a} HPs)")
    if n_w == 0 or n_a == 0:
        print("  (Skipped: need at least 1 HP in both Wanted and Unwanted groups.)")
        return []
    if n_w < 5:
        print(f"  [Notice] Only {n_w} HPs in Wanted. Rank-biserial effect (r_rb) will have higher variance.")

    rows = []
    for name, lo, hi, scale, _ in hp_specs:
        if name not in hp_vals:
            continue
        vals = hp_vals[name]
        r_rb = rank_biserial_effect(vals, want_mask, avoid_mask)
        w25, w50, w75 = np.percentile(vals[want_mask], [25, 50, 75])
        a25, a50, a75 = np.percentile(vals[avoid_mask], [25, 50, 75])
        all25, all75 = np.percentile(vals, [25, 75])
        iqr_ratio = (w75 - w25) / max(1e-9, (all75 - all25))
        rows.append((abs(r_rb), r_rb, iqr_ratio, name, scale, (w25, w50, w75), (a25, a50, a75), (lo, hi)))

    rows.sort(key=lambda x: (-x[0], x[2]))
    print(f"  {'Param':<22} | {'r_rb':>6} | {'Dir':<7} | {'Wanted [p25..p75] (med)':<28} | {'Unwanted [p25..p75] (med)':<28} | {'IQR%':>5}")
    print("  " + "-" * 108)
    for _, r_rb, iqr_ratio, name, scale, (w25, w50, w75), (a25, a50, a75), _ in rows[:top_n]:
        direction = "HIGHER" if r_rb > 0.05 else ("LOWER" if r_rb < -0.05 else "NEUTRAL")
        w_str = f"[{format_hp_val(w25, scale)}..{format_hp_val(w75, scale)}] ({format_hp_val(w50, scale)})"
        a_str = f"[{format_hp_val(a25, scale)}..{format_hp_val(a75, scale)}] ({format_hp_val(a50, scale)})"
        print(f"  {name:<22} | {r_rb:+6.2f} | {direction:<7} | {w_str:<28} | {a_str:<28} | {iqr_ratio*100:4.0f}%")

    shown = {r[3] for r in rows[:top_n]}
    sweet = [r for r in rows if r[3] not in shown and r[2] < 0.65]
    sweet.sort(key=lambda x: x[2])
    if sweet:
        print("  Sweet-spot constraints (narrow IQR in Wanted despite small linear shift):")
        for _, r_rb, iqr_ratio, name, scale, (w25, w50, w75), (a25, a50, a75), _ in sweet[:5]:
            w_str = f"[{format_hp_val(w25, scale)}..{format_hp_val(w75, scale)}] (med {format_hp_val(w50, scale)})"
            a_str = f"[{format_hp_val(a25, scale)}..{format_hp_val(a75, scale)}]"
            print(f"    - {name:<22}: Wanted {w_str} vs Unwanted {a_str} (IQR={iqr_ratio*100:.0f}% of full)")
    return rows


def print_hp_rows(label: str, idxs, bm: dict, think, fvu, mir_fvu, mir_acc, hp_vals, K: int,
                  stress_pct=None, s_norm=None, s_sat=None, kicks=None):
    print(f"\n[{label}]")
    if len(idxs) == 0:
        print("  (No HPs matched.)")
        return
    has_k = kicks is not None and np.any(kicks > 0)
    for g in idxs:
        g = int(g)
        med_slot = g * K + int(bm["medoid_k"][g])
        kick_str = f"Kicks:{kicks[g]:4.2f} | " if has_k else ""
        s_str = f"Stg:{stress_pct[g]:4.1f}% | Norm:{s_norm[g]:.2f} Sat:{s_sat[g]*100:4.1f}% | " if stress_pct is not None else ""
        print(
            f"  HP#{g:03d} (med slot#{med_slot:04d}) | Sc:{bm['score'][g]:5.1f}% (W:{bm['win'][g]:4.1f}% D:{bm['draw'][g]:4.1f}%) | "
            f"Std:{bm['std'][g]:.3f} | Plies:{bm['plies'][g]:4.1f} | Thk:{think[g]:4.1f} | {s_str}{kick_str}"
            f"FVU:{fvu[g]:.3f} | MirFVU:{mir_fvu[g]:.3f} | MirAcc:{mir_acc[g]:4.1f}% | "
            f"v_lat={hp_vals['v_latch'][g]:.4f} quor={hp_vals['commit_quorum'][g]:.2f} pat={int(round(hp_vals['commit_action_patience'][g]))} "
            f"w1_sc={hp_vals['w1_scale'][g]:.2f} dust_lr={hp_vals['dust_lr'][g]:.4f} m_lr={hp_vals['motor_dust_lr'][g]:.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="NodeChess 26 Gigabatch Behavior Seeker & HP Attribution")
    parser.add_argument("--ckpt", type=str, default="out/champion24_agent.pt", help="Path or 'latest' / 'champion'")
    parser.add_argument("--bot", type=str, default=None, help="Bot name to evaluate against")
    parser.add_argument("--output", type=str, default="out/img/gigabatch_landscape.png")
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--include_immature", action="store_true")
    parser.add_argument("--want", type=str, default=None)
    parser.add_argument("--avoid", type=str, default=None)
    parser.add_argument("--min_think", type=float, default=None)
    parser.add_argument("--max_think", type=float, default=None)
    parser.add_argument("--min_score", type=float, default=None)
    parser.add_argument("--max_fvu", type=float, default=None)
    parser.add_argument("--max_stress", type=float, default=None)
    args = parser.parse_args()

    resolved_ckpt = nc.resolve_checkpoint_path(args.ckpt) or args.ckpt
    ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
    if "tracker_state_dict" not in ckpt:
        raise ValueError("Checkpoint missing 'tracker_state_dict'.")

    ts = ckpt["tracker_state_dict"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    bot_names = ts["bot_names"]
    G, K = int(ts["G"]), int(ts["K"])

    hp_names = [s[0] for s in nc.HP_SPECS]
    hp_vals = {n: to_np(sd[f"hp.{n}"]) for n in hp_names if f"hp.{n}" in sd}

    # Pass Torch Tensors into trimmed_mean_k to prevent sort() errors
    fvu = safe_trimmed_mean(ts["ema_fvu"], k=K)
    mir_fvu = safe_trimmed_mean(ts["ema_mirror_fvu"], k=K)
    mir_acc = safe_trimmed_mean(ts["ema_mirror_acc"], k=K) * 100.0
    think = safe_trimmed_mean(ts["ema_think"], k=K)
    kicks = safe_trimmed_mean(ts["ema_kicks"], k=K) if "ema_kicks" in ts else np.zeros(G, dtype=np.float32)

    if "agent_noise" in ckpt and ckpt["agent_noise"] is not None:
        raw_noise = to_np(ckpt["agent_noise"]).reshape(G, K)
        noise_med = np.median(raw_noise, axis=1)
        noise_caps = hp_vals["noise_cap"]
        stress_pct = np.clip((noise_med / np.maximum(1e-6, noise_caps)) * 100.0, 0.0, 100.0)
    else:
        noise_med = np.zeros(G, dtype=np.float32)
        stress_pct = np.zeros(G, dtype=np.float32)

    if "agent_state" in ckpt and ckpt["agent_state"] is not None:
        st = to_np(ckpt["agent_state"].permute(1, 0, 2)).reshape(G, K, -1)
        s_norm = np.linalg.norm(st, axis=-1).mean(axis=1)
        s_sat = (np.abs(st) > 0.90).mean(axis=(1, 2))
    else:
        s_norm = np.zeros(G, dtype=np.float32)
        s_sat = np.zeros(G, dtype=np.float32)

    bot_metrics = [compute_tracker_bot_metrics_offline(ts, b_id) for b_id in range(len(bot_names))]
    if args.bot is not None:
        if args.bot not in bot_names:
            raise ValueError(f"--bot '{args.bot}' not found in {bot_names}")
        primary_id = bot_names.index(args.bot)
    else:
        mature_bots = [i for i, m in enumerate(bot_metrics) if to_np(m["mature"]).any()]
        primary_id = mature_bots[0] if mature_bots else 0

    primary_bot = bot_names[primary_id]
    bm = {k: to_np(v) if isinstance(v, (torch.Tensor, np.ndarray)) else v for k, v in bot_metrics[primary_id].items()}
    eligible = to_np(bm["has_data"] if (args.include_immature or not bm["mature"].any()) else bm["mature"]).astype(bool)

    print("=" * 112)
    print(f" GIGABATCH BEHAVIOR SEEKER ({G} HPs x {K} agents) | Ckpt: {resolved_ckpt} | Games: {ckpt.get('completed_games', '?'):,}")
    print(f" Bots: {bot_names} | Primary: {primary_bot} | Eligible HPs: {int(eligible.sum())}/{G} (mature={int(bm['mature'].sum())})")
    print(f" Batch Global Metrics: Mean Stress: {stress_pct[eligible].mean():.1f}% | State Norm: {s_norm[eligible].mean():.2f} | Saturation: {s_sat[eligible].mean()*100:.1f}%")
    print("=" * 112)

    expr_env = {
        "score": bm["score"],
        "win": bm["win"],
        "draw": bm["draw"],
        "loss": bm["loss"],
        "plies": bm["plies"],
        "std": bm["std"],
        "rank": bm["rank"],
        "think": think,
        "kicks": kicks,
        "fvu": fvu,
        "mir_fvu": mir_fvu,
        "mir_acc": mir_acc,
        "noise": noise_med,
        "stress": stress_pct,
        "stress_pct": stress_pct,
        "state_norm": s_norm,
        "state_sat": s_sat,
        **hp_vals,
    }

    has_explicit_want = any(v is not None for v in (args.want, args.min_think, args.max_think, args.min_score, args.max_fvu, args.max_stress))
    if has_explicit_want:
        want_mask = eligible.copy()
        desc_parts = []
        if args.want:
            want_mask &= safe_eval_mask(args.want, expr_env)
            desc_parts.append(args.want)
        if args.min_think is not None:
            want_mask &= (think >= args.min_think)
            desc_parts.append(f"think>={args.min_think}")
        if args.max_think is not None:
            want_mask &= (think <= args.max_think)
            desc_parts.append(f"think<={args.max_think}")
        if args.min_score is not None:
            want_mask &= (bm["score"] >= args.min_score)
            desc_parts.append(f"score>={args.min_score}%")
        if args.max_fvu is not None:
            want_mask &= (fvu <= args.max_fvu)
            desc_parts.append(f"fvu<={args.max_fvu}")
        if args.max_stress is not None:
            want_mask &= (stress_pct <= args.max_stress)
            desc_parts.append(f"stress<={args.max_stress}%")
        want_desc = " & ".join(desc_parts)
    else:
        healthy = eligible & (think >= 3.0) & (fvu <= 3.0)
        thresh_rank = np.percentile(bm["rank"][healthy], 75) if healthy.any() else 0
        want_mask = healthy & (bm["rank"] >= thresh_rank)
        want_desc = f"Auto-Wanted (think>=3.0, fvu<=3.0, top 25% RobRank >= {thresh_rank:.2f})"

    avoid_mask = eligible & (~want_mask) if not args.avoid else eligible & safe_eval_mask(args.avoid, expr_env) & (~want_mask)
    avoid_desc = "Complement (~Wanted)" if not args.avoid else args.avoid

    want_idxs = np.where(want_mask)[0]
    want_idxs = want_idxs[np.argsort(-bm["rank"][want_idxs])]
    print_hp_rows(f"MATCHING WANTED BEHAVIOR ({len(want_idxs)} HPs | {want_desc})",
                  want_idxs[:args.top_k], bm, think, fvu, mir_fvu, mir_acc, hp_vals, K,
                  stress_pct=stress_pct, s_norm=s_norm, s_sat=s_sat, kicks=kicks)

    el_idxs = np.where(eligible)[0]
    for title, key_arr in [
        (f"Top {primary_bot} RobRank", -bm["rank"][el_idxs]),
        (f"Top {primary_bot} Score%", -bm["score"][el_idxs]),
        ("Lowest Internal FVU (think>=3.0)", np.where(think[el_idxs] >= 3.0, fvu[el_idxs], fvu[el_idxs] + 100.0)),
        ("Lowest Stress % (Calmest Swarms)", stress_pct[el_idxs]),
    ]:
        top_sub = el_idxs[np.argsort(key_arr)[:min(args.top_k, 5)]]
        print_hp_rows(title, top_sub, bm, think, fvu, mir_fvu, mir_acc, hp_vals, K,
                      stress_pct=stress_pct, s_norm=s_norm, s_sat=s_sat, kicks=kicks)

    rows_main = summarize_param_drivers(nc.HP_SPECS, hp_vals, want_mask, avoid_mask, f"PARAM ATTRIBUTION: Wanted vs {avoid_desc}", top_n=14)

    perf_name = f"Score({primary_bot})"
    targets = {
        perf_name: bm["score"][el_idxs],
        "Plies": bm["plies"][el_idxs],
        "Think": think[el_idxs],
        "FVU": -fvu[el_idxs],
        "MirFVU": -mir_fvu[el_idxs],
        "Stress%": -stress_pct[el_idxs],
        "Sat%": -s_sat[el_idxs],
    }

    print(f"\n[Top HP Spearman Correlations (Eligible n={len(el_idxs)})]")
    for t_name, t_arr in targets.items():
        corrs = sorted([(spearman_rank_corr(hp_vals[h][el_idxs], t_arr), h) for h in hp_vals], key=lambda x: -abs(x[0]))[:6]
        c_str = " | ".join(f"{h}:{r:+.2f}" for r, h in corrs)
        print(f"  {t_name:<18} => {c_str}")

    if len(want_idxs) > 0:
        best_g = int(want_idxs[0])
        best_slot = best_g * K + int(bm["medoid_k"][best_g])
        print(f"\n[Inspect Top Wanted HP] python -m unit.chess.traj_img_m2 --ckpt {resolved_ckpt} --hp {best_g} --slot {best_slot}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Gigabatch {G}-HP Landscape & Attribution ({os.path.basename(resolved_ckpt)} | {primary_bot})", fontsize=14, fontweight="bold")

    def _overlay_groups(ax, x, y):
        if want_mask.any():
            ax.scatter(x[want_mask], y[want_mask], marker="*", s=95, edgecolors="black", linewidths=0.6, color="lime", zorder=5, label="Wanted")

    sc1 = axes[0, 0].scatter(fvu[eligible], bm["score"][eligible], c=think[eligible], cmap="viridis", s=22, alpha=0.75)
    _overlay_groups(axes[0, 0], fvu, bm["score"])
    axes[0, 0].set_xlabel("Internal FVU (lower better)")
    axes[0, 0].set_ylabel(f"{perf_name} %")
    axes[0, 0].set_title(f"{perf_name}% vs FVU (color = Think)")
    fig.colorbar(sc1, ax=axes[0, 0])

    sc2 = axes[0, 1].scatter(stress_pct[eligible], bm["score"][eligible], c=fvu[eligible], cmap="coolwarm", s=22, alpha=0.75)
    _overlay_groups(axes[0, 1], stress_pct, bm["score"])
    axes[0, 1].set_xlabel("Somatic Stress (% of Noise Cap)")
    axes[0, 1].set_ylabel(f"{perf_name} %")
    axes[0, 1].set_title(f"Score% vs Stress% (color = FVU)")
    fig.colorbar(sc2, ax=axes[0, 1])

    sc3 = axes[0, 2].scatter(think[eligible], bm["score"][eligible], c=np.clip(fvu[eligible], 0, 6), cmap="coolwarm", s=22, alpha=0.75)
    _overlay_groups(axes[0, 2], think, bm["score"])
    axes[0, 2].set_xlabel("Mean Think Steps")
    axes[0, 2].set_ylabel(f"{perf_name} %")
    axes[0, 2].set_title("Commit Depth vs Score% (color = clipped FVU)")
    fig.colorbar(sc3, ax=axes[0, 2])

    sc4 = axes[1, 0].scatter(bm["plies"][eligible], bm["score"][eligible], c=s_norm[eligible], cmap="cividis", s=22, alpha=0.75)
    _overlay_groups(axes[1, 0], bm["plies"], bm["score"])
    axes[1, 0].set_xlabel(f"Robust Plies ({primary_bot})")
    axes[1, 0].set_ylabel(f"{perf_name} %")
    axes[1, 0].set_title("Survival Plies vs Score% (color = State Norm)")
    fig.colorbar(sc4, ax=axes[1, 0])

    ax_bar = axes[1, 1]
    if rows_main:
        top_b = rows_main[:14][::-1]
        names_b = [r[3] for r in top_b]
        vals_b = [r[1] for r in top_b]
        colors_b = ["tab:green" if v > 0 else "tab:red" for v in vals_b]
        ax_bar.barh(range(len(names_b)), vals_b, color=colors_b, alpha=0.85)
        ax_bar.axvline(0.0, color="black", linewidth=0.9)
        ax_bar.set_yticks(range(len(names_b)))
        ax_bar.set_yticklabels(names_b, fontsize=8)
        ax_bar.set_xlim(-1.0, 1.0)
        ax_bar.set_xlabel("Rank-Biserial Effect (r_rb: + higher in Wanted)")
        ax_bar.set_title("Params Separating Wanted vs Unwanted")
        ax_bar.grid(True, axis="x", linestyle=":", alpha=0.5)

    corr_mat = np.array([[spearman_rank_corr(hp_vals[h][el_idxs], targets[t]) for t in targets] for h in hp_names])
    im = axes[1, 2].imshow(corr_mat, aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    axes[1, 2].set_xticks(range(len(targets)))
    axes[1, 2].set_xticklabels(list(targets.keys()), rotation=25, ha="right", fontsize=8)
    axes[1, 2].set_yticks(range(len(hp_names)))
    axes[1, 2].set_yticklabels(hp_names, fontsize=6.5)
    axes[1, 2].set_title("HP Sensitivity (Spearman r)")
    fig.colorbar(im, ax=axes[1, 2])

    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]):
        ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(args.output, dpi=150)
    print(f"\n[Saved Landscape] -> {args.output}")
    plt.close()


if __name__ == "__main__":
    main()