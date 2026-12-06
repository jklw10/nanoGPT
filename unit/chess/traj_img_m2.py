# traj_img_m2.py

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import models.nodenet.nodechess26 as nc
from models.chess_bot import PattBotSparringPartner
from parts.chess_utils import (
    FastStockfishEvalPool,
    GuardrailedTorchChess,
    action_to_str,
    eval_turn_with_sf,
    fast_board_to_fen,
    find_stockfish_exe,
    format_sf_score,
    gpu_random_bot_action,
    sq_to_name,
    uci_to_pretty,
)


def extract_motor_from_to(model, state: torch.Tensor, slot_id: int):
    motor = state[-model.motor_nodes_count:, 0, :].reshape(1, model.motor_nodes_count * model.D)
    nf = F.normalize(motor[:, :64], p=2, dim=-1)
    nt = F.normalize(motor[:, 64:128], p=2, dim=-1)
    mf = model.motor_enc_from[slot_id]
    mt = model.motor_enc_to[slot_id]
    hf = torch.bmm(nf.view(8, 1, 8), mf.view(8, 8, 64)).view(8, 64)
    ht = torch.bmm(nt.view(8, 1, 8), mt.view(8, 8, 64)).view(8, 64)
    scale = float(model.hp.action_logit_scale[model.hp_ids[slot_id]].item())
    return (hf.sum(dim=0) * scale).detach().cpu().numpy(), (ht.sum(dim=0) * scale).detach().cpu().numpy()


def record_nodechess_trajectory(
    model,
    env,
    slot_id: int,
    agent_noise: torch.Tensor,
    thinking_steps: int = 32,
    init_states=None,
    players_override=None,
    sample_motor: bool = True,
    elig_mf=None,
    elig_mt=None,
    prev_est_loss=None,
    dust_grad_clip: float = 1.0,
):
    device = env.device
    slot_t = torch.tensor([slot_id], dtype=torch.long, device=device)
    h_idx = model.hp_ids[slot_t]
    m_lr = model.hp.motor_dust_lr[h_idx]

    if init_states is not None:
        state, out, err_ema, lp_ema = (t.clone() for t in init_states)
    else:
        state, out, err_ema, lp_ema = model.init_states(1)

    env_in, threat = env.get_obs(agent_noise, players_override=players_override)
    legal_mask = env.compute_legal_masks()
    num_legal = int((legal_mask > -1e8).sum(dim=-1).item())

    lat = model.project_sensory(env_in, agent_idx=slot_t)
    s_lat_p = lat.permute(1, 0, 2).contiguous()
    bus = s_lat_p.mean(dim=1)

    w1_sub_h = model.w1.weight_fp16[slot_t]
    w_rx_flat_h = model.router.w_rx_flat_fp16[slot_t]
    w_tx_h = model.router.w_tx_fp16[slot_t]
    rx_sl, rx_bd = model.hp.rx_slope[h_idx], model.hp.rx_bound[h_idx]
    w1_sl, w1_bd = model.hp.w1_slope[h_idx], model.hp.w1_bound[h_idx]
    tx_sl, tx_bd = model.hp.tx_slope[h_idx], model.hp.tx_bound[h_idx]
    step_const = model._build_step_const(h_idx, 1, k_rep=1)
    h_scale = (1.0 + 2.0 * threat).view(1, 1, 1)

    settled_vel_thresh = float(model.hp.settled_vel_thresh[h_idx].item())
    dirac_pulse_sigma = float(model.hp.dirac_pulse_sigma[h_idx].item())
    cooldown_steps_hp = int(model.hp.cooldown_steps[h_idx].item())
    coasting_vel_thresh = float(model.hp.coasting_vel_thresh[h_idx].item())
    poisson_tick_prob = float(model.hp.poisson_tick_prob[h_idx].item())
    v_latch = float(model.hp.v_latch[h_idx].item())
    v_latch_3d = torch.tensor([[[v_latch]]], device=device)
    commit_quorum = float(model.hp.commit_quorum[h_idx].item())
    commit_action_patience = int(model.hp.commit_action_patience[h_idx].item())

    c_s = state.permute(1, 0, 2).contiguous()
    c_o = out.permute(1, 0, 2).contiguous()
    c_e = err_ema.permute(1, 0).contiguous()
    c_p = lp_ema.permute(1, 0).contiguous()
    latched_s, prev_s = c_s.clone(), c_s.clone()
    latched_em = model.router.emit_p(c_s, tx_sl, tx_bd, w_tx_h, k_rep=1)

    s_history = [c_s.squeeze(0).cpu().numpy()]
    vel_history, motor_vel_history, commit_vel_history = [], [], []
    quorum_history, streak_ratio_history, logit_history = [], [], []

    cooldown, settled_counter, motor_streak = 0, 0, 0
    has_settled, committed = False, False
    best_cert = -1e9
    kick_steps, latch_step, commit_step = [], 0, 0

    n_hidden_async = model.N - model.num_input_nodes - model.motor_nodes_count - 1

    for step in range(thinking_steps):
        is_first_step = (step == 0)
        can_commit = (step + 1) >= model.min_thinking_steps

        overall_vel = torch.norm(c_s - prev_s, dim=-1).mean().item()
        vel_history.append(overall_vel)

        if not is_first_step:
            settled_counter = (settled_counter + 1) if ((overall_vel < settled_vel_thresh) and (cooldown == 0)) else 0

        noise_gate = 0.0 if (cooldown > 0 or ((not is_first_step) and (overall_vel > coasting_vel_thresh))) else 1.0
        cooldown = max(0, cooldown - 1)
        prev_s_before = c_s.clone()

        h_mask = (torch.rand((1, n_hidden_async, 1), device=device) < poisson_tick_prob).float()
        tick_mask = torch.cat([
            torch.ones((1, model.num_input_nodes, 1), device=device),
            h_mask,
            torch.ones((1, 1 + model.motor_nodes_count, 1), device=device),
        ], dim=1)

        _, next_s, next_o, next_e, next_p, _, next_bus, next_latched_em, raw_mse_b, last_tgt_b, cur_est_loss = model._step_p(
            h_scale, s_lat_p, c_s, c_o, c_e, c_p, bus,
            w1_sub_h, w_rx_flat_h, w_tx_h,
            rx_sl, rx_bd, w1_sl, w1_bd, tx_sl, tx_bd, step_const,
            latched_emissions=latched_em, noise_gate=noise_gate,
            tick_mask=tick_mask, v_latch_3d=v_latch_3d, k_rep=1, has_j=False
        )

        c_s, c_o, c_e, c_p = next_s, next_o, next_e, next_p
        bus, latched_em = next_bus, next_latched_em

        node_vel = torch.norm(c_s - prev_s_before, dim=-1).squeeze(0)
        motor_vel = node_vel[-model.motor_nodes_count:].mean().item()
        commit_vel = node_vel[model.commit_node_idx].item()
        quorum_ratio = (node_vel[model.num_input_nodes:] < v_latch).float().mean().item()
        raw_mse_val = float(raw_mse_b.item())
        cur_cert = quorum_ratio / (1.0 + raw_mse_val)

        motor_settled = (motor_vel < v_latch) and (cooldown == 0)
        motor_streak = (motor_streak + 1) if motor_settled else 0
        save_settled = motor_settled and ((not has_settled) or (cur_cert >= best_cert))
        if save_settled:
            latched_s = c_s.clone()
            best_cert = cur_cert
            has_settled = True
            latch_step = step + 1
        has_settled = has_settled or motor_settled

        nodes_ready = (quorum_ratio >= commit_quorum) and (motor_vel < v_latch) and (commit_vel < v_latch) and (cooldown == 0)
        if can_commit and nodes_ready and (motor_streak >= commit_action_patience):
            latched_s = c_s.clone()
            best_cert = cur_cert
            has_settled = True
            committed = True
            commit_step = step + 1

        c_s_n = c_s.permute(1, 0, 2).contiguous()
        masked_logits = model.get_action_logits(c_s_n, agent_idx=slot_t) + legal_mask

        motor_vel_history.append(motor_vel)
        commit_vel_history.append(commit_vel)
        quorum_history.append(quorum_ratio)
        streak_ratio_history.append(min(1.0, motor_streak / max(1, commit_action_patience)))
        logit_history.append(masked_logits.squeeze(0).cpu().numpy())
        s_history.append(c_s.squeeze(0).cpu().numpy())

        if committed:
            break

        trigger_pulse = (not committed) and (settled_counter >= model.settled_patience) and (not nodes_ready)
        if trigger_pulse:
            if not has_settled:
                latched_s = c_s.clone()
                best_cert = cur_cert
                has_settled = True
                latch_step = step + 1
            c_s = F.softsign(c_s + torch.randn_like(c_s) * dirac_pulse_sigma)
            cooldown = cooldown_steps_hp
            settled_counter, motor_streak = 0, 0
            kick_steps.append(step + 1)
            has_settled = True

        prev_s = prev_s_before

    if not committed and not has_settled:
        latched_s = c_s.clone()
        if latch_step == 0:
            latch_step = len(vel_history)

    latched_s_n = latched_s.permute(1, 0, 2).contiguous()
    latched_logits = (model.get_action_logits(latched_s_n, agent_idx=slot_t) + legal_mask).squeeze(0).cpu().numpy()
    lf_drive, lt_drive = extract_motor_from_to(model, latched_s_n, slot_id)

    nc._maybe_apply_motor_surprise(
        model, slot_t, raw_mse_b, prev_est_loss,
        None, elig_mf, elig_mt, m_lr, dust_grad_clip
    )

    if sample_motor:
        chosen_tensor, clean_tensor, nf_h, nt_h, vf, vt = nc._sample_perturbed_motor_actions(
            model, latched_s_n, threat, legal_mask, agent_idx=slot_t, compute_clean=True
        )
        selected_action = int(chosen_tensor[0].item())
        new_emf = 0.90 * elig_mf + (nf_h.unsqueeze(-1) * vf.unsqueeze(2)).reshape(1, 64, 64) if elig_mf is not None else None
        new_emt = 0.90 * elig_mt + (nt_h.unsqueeze(-1) * vt.unsqueeze(2)).reshape(1, 64, 64) if elig_mt is not None else None
    else:
        selected_action = int(np.argmax(latched_logits))
        new_emf, new_emt = elig_mf, elig_mt

    new_pest = cur_est_loss.detach()

    next_states = (
        latched_s_n,
        c_o.permute(1, 0, 2).contiguous(),
        c_e.permute(1, 0).contiguous(),
        c_p.permute(1, 0).contiguous(),
    )

    # (Nodes, Batch=1, Dim) shape guarantees compatibility with pad_replicated_batch
    s_traj_mean = torch.tensor(np.mean(s_history, axis=0), device=device, dtype=torch.float32).unsqueeze(1).contiguous()

    return {
        "states": np.array(s_history),
        "velocities": np.array(vel_history),
        "motor_velocities": np.array(motor_vel_history),
        "commit_velocities": np.array(commit_vel_history),
        "quorum": np.array(quorum_history),
        "streak_ratios": np.array(streak_ratio_history),
        "logits": np.array(logit_history),
        "latched_logits": latched_logits,
        "selected_action": selected_action,
        "lf_drive": lf_drive,
        "lt_drive": lt_drive,
        "legal_mask": legal_mask.squeeze(0).cpu().numpy(),
        "num_legal": num_legal,
        "env_in_pre": env_in,
        "lat_pre": lat,
        "threat": threat,
        "s_traj": s_traj_mean,
        "next_err": c_e.permute(1, 0).contiguous(),
        "next_lp": c_p.permute(1, 0).contiguous(),
        "kick_steps": kick_steps,
        "latch_step": latch_step,
        "commit_step": commit_step,
        "thinking_budget": thinking_steps,
        "num_input_nodes": model.num_input_nodes,
        "commit_node_idx": model.commit_node_idx,
        "motor_nodes_count": model.motor_nodes_count,
        "v_latch": v_latch,
        "commit_quorum": commit_quorum,
        "commit_action_patience": commit_action_patience,
        "next_states": next_states,
        "new_emf": new_emf,
        "new_emt": new_emt,
        "new_pest": new_pest,
    }


def _plot_shared_rows_1_to_3(fig, axes, col, traj, title_prefix, mat, sf_info=None):
    states = traj["states"]
    vels = traj["velocities"]
    m_vels = traj["motor_velocities"]
    c_vels = traj["commit_velocities"]
    quorum = traj["quorum"]
    s_ratios = traj["streak_ratios"]
    kicks = traj["kick_steps"]
    l_step = traj["latch_step"]
    c_step = traj["commit_step"]
    budget = traj["thinking_budget"]
    steps = len(vels)
    step_x = range(1, steps + 1)

    n_in = traj["num_input_nodes"]
    c_idx = traj["commit_node_idx"]
    m_cnt = traj["motor_nodes_count"]
    num_nodes = states.shape[1]

    ax1 = axes[0, col]
    energies = np.linalg.norm(states[1:], axis=-1).T
    im1 = ax1.imshow(energies, aspect="auto", cmap="magma", origin="lower")
    eval_lbl = f"SF: {sf_info['str']} | Δ:{sf_info['delta'] / 100.0:+.2f} | Best:{uci_to_pretty(sf_info.get('best'))}" if sf_info and sf_info.get("has_sf") else f"Mat W:{mat[0]:.0f}/B:{mat[1]:.0f}"
    k_tag = f" (Kicks: {len(kicks)})" if kicks else ""
    ax1.set_title(f"{title_prefix} | Steps: {steps}/{budget}{k_tag}\n{eval_lbl}", fontsize=10)
    if col == 0:
        ax1.set_ylabel(f"Node (0-{n_in-1}:Sens, {c_idx}:Commit, {num_nodes-m_cnt}-{num_nodes-1}:Motor)")
    ax1.set_xlabel("Thinking Step")
    ax1.axhline(n_in - 0.5, color="cyan", linestyle="--", linewidth=1.1)
    ax1.axhline(c_idx - 0.5, color="gold", linestyle="--", linewidth=1.1)
    ax1.axhline(num_nodes - m_cnt - 0.5, color="lime", linestyle="--", linewidth=1.1)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = axes[1, col]
    ax2.plot(step_x, vels, color="tab:blue", marker="o", markersize=2.5, linewidth=1.8, label="Swarm Vel")
    ax2.plot(step_x, m_vels, color="tab:cyan", linestyle="--", linewidth=1.4, label="Motor Vel")
    ax2.plot(step_x, c_vels, color="tab:orange", linestyle="-.", linewidth=1.2, label="Commit Vel")
    ax2.axhline(traj["v_latch"], color="gray", linestyle=":", alpha=0.8, label=f"v_latch ({traj['v_latch']:.3f})")
    for idx_k, k in enumerate(kicks):
        ax2.axvline(k, color="red", linestyle=":", alpha=0.8, linewidth=1.5, label="Dirac Kick" if idx_k == 0 else None)
    if l_step > 0:
        ax2.axvline(l_step, color="lime", linestyle="--", alpha=0.85, label=f"Latch t={l_step}")
    if c_step > 0:
        ax2.axvline(c_step, color="gold", linestyle="-", linewidth=1.8, alpha=0.9, label=f"Commit t={c_step}")
    ax2.set_title(f"Velocity (Swarm: {vels[-1]:.3f} | Motor: {m_vels[-1]:.3f} | Kicks: {len(kicks)})")
    if col == 0:
        ax2.set_ylabel("||S_t - S_{t-1}||")
    ax2.set_xlabel("Thinking Step")
    ax2.set_ylim(0, max(0.15, float(max(vels.max(), m_vels.max(), c_vels.max())) * 1.15))
    ax2.legend(loc="upper right", fontsize=6.8)
    ax2.grid(True, linestyle=":", alpha=0.6)

    ax3 = axes[2, col]
    ax3.plot(step_x, quorum, color="tab:purple", marker="s", markersize=2.5, linewidth=1.8, label="Quorum")
    ax3.plot(step_x, s_ratios, color="tab:green", marker="^", markersize=2.5, linewidth=1.5, label=f"Patience ({traj['commit_action_patience']})")
    ax3.axhline(traj["commit_quorum"], color="tab:purple", linestyle="--", alpha=0.5, label=f"Quorum Th ({traj['commit_quorum']:.2f})")
    ax3.axhline(1.0, color="tab:green", linestyle=":", alpha=0.4)
    for idx_k, k in enumerate(kicks):
        ax3.axvline(k, color="red", linestyle=":", alpha=0.6, linewidth=1.3)
    if c_step > 0:
        ax3.axvline(c_step, color="gold", linestyle="-", linewidth=1.8, alpha=0.9)
    ax3.set_title(f"Self-Timing (Quorum: {quorum[-1]:.2f} | Streak: {s_ratios[-1]:.2f} | Kicks: {len(kicks)})")
    if col == 0:
        ax3.set_ylabel("Quorum / Patience Ratio")
    ax3.set_xlabel("Thinking Step")
    ax3.set_ylim(-0.05, 1.08)
    ax3.legend(loc="best", fontsize=7)
    ax3.grid(True, linestyle=":", alpha=0.6)


def _mark_square(ax, sq: int, x_offset: int, marker: str, color: str, label: str = None):
    ax.scatter([sq % 8 + x_offset], [sq // 8], marker=marker, s=110, edgecolors="black", linewidths=0.8, c=color, zorder=5, label=label)


def _plot_motor_panel(fig, axes, col, traj, title_prefix, mat, chosen_act, opp_act=None, sf_info=None):
    _plot_shared_rows_1_to_3(fig, axes, col, traj, title_prefix, mat, sf_info=sf_info)

    ax4 = axes[3, col]
    logits = traj["logits"]
    step_x = range(1, len(traj["velocities"]) + 1)
    legal_indices = np.where(traj["legal_mask"] > -1e8)[0]
    track_act = opp_act if opp_act is not None else chosen_act

    if len(legal_indices) > 0:
        max_logits = logits[:, legal_indices].max(axis=0)
        top_moves = list(legal_indices[np.argsort(max_logits)[-5:]])
        if chosen_act not in top_moves:
            top_moves.append(chosen_act)
        if track_act not in top_moves:
            top_moves.append(track_act)
        for mv in top_moves:
            is_track = (mv == track_act)
            is_pred = (mv == chosen_act)
            tag = " ★" if is_track else (" (Selected)" if is_pred else "")
            ax4.plot(step_x, logits[:, mv], linewidth=2.4 if is_track else (1.9 if is_pred else 1.3), label=f"{action_to_str(mv)}{tag}")

    if opp_act is None:
        ax4.set_title(f"Own Motor Logits (Move: {action_to_str(chosen_act)})")
    else:
        ax4.set_title(f"Mirror Motor Logits (Pred: {action_to_str(chosen_act)} | Opp: {action_to_str(opp_act)})")
    if col == 0:
        ax4.set_ylabel("Legal Action Logit")
    ax4.set_xlabel("Thinking Step")
    ax4.legend(loc="best", fontsize=7.2)
    ax4.grid(True, linestyle=":", alpha=0.6)

    ax5 = axes[4, col]
    lf_8x8 = traj["lf_drive"].reshape(8, 8)
    lt_8x8 = traj["lt_drive"].reshape(8, 8)
    both_motor = np.concatenate([lf_8x8, np.full((8, 1), np.nan), lt_8x8], axis=1)
    vmax_m = max(1e-3, float(np.nanmax(np.abs(both_motor))))
    im5 = ax5.imshow(both_motor, cmap="coolwarm", vmin=-vmax_m, vmax=vmax_m, origin="lower")

    _mark_square(ax5, chosen_act // 64, 0, "o", "lime", f"SelFr {sq_to_name(chosen_act // 64)}")
    _mark_square(ax5, chosen_act % 64, 9, "*", "gold", f"SelTo {sq_to_name(chosen_act % 64)}")
    if opp_act is not None:
        _mark_square(ax5, opp_act // 64, 0, "X", "cyan", f"OppFr {sq_to_name(opp_act // 64)}")
        _mark_square(ax5, opp_act % 64, 9, "X", "magenta", f"OppTo {sq_to_name(opp_act % 64)}")

    ax5.axvline(8, color="black", linewidth=2.0)
    ax5.set_xticks([0, 3.5, 7, 9, 12.5, 16])
    ax5.set_xticklabels(["a", "FROM", "h", "a", "TO", "h"], fontsize=8)
    ax5.set_yticks([0, 7])
    ax5.set_yticklabels(["1", "8"], fontsize=8)
    ax5.set_title(("Own Motor Drive" if opp_act is None else "Mirror Motor Drive") + " (From | To)")
    ax5.legend(loc="upper center", ncol=2, fontsize=6.8)
    fig.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)


def capture_champion_game(
    model,
    slot_id: int,
    target_plies=[1, 15, 35],
    thinking_steps: int = 32,
    halfmove_limit: int = 200,
    agent_color: str = "white",
    device: str = "cuda",
    champ_states=None,
    bot_partner=None,
    bot_temp: float = 0.0,
    sample_motor: bool = True,
    sf_pool=None,
    sf_nodes: int = 10000,
    enable_dust: bool = True,
):
    env = GuardrailedTorchChess(1, device=device, halfmove_limit=halfmove_limit)
    agent_is_white = (agent_color.lower() == "white")
    bot_is_white_t = torch.tensor([not agent_is_white], dtype=torch.bool, device=device)
    slot_t = torch.tensor([slot_id], dtype=torch.long, device=device)

    if champ_states is not None:
        state, out, err_ema, lp_ema, agent_noise = champ_states
    else:
        state, out, err_ema, lp_ema = model.init_states(1)
        agent_noise = torch.tensor([0.01], device=device)

    mir_states = model.init_states(1)
    dones = torch.zeros(1, dtype=torch.bool, device=device)
    winners = torch.zeros(1, dtype=torch.int8, device=device)

    elig_mf = torch.zeros((1, 64, 64), device=device)
    elig_mt = torch.zeros((1, 64, 64), device=device)
    prev_est_loss = torch.zeros(1, device=device)

    captured_pairs = []
    max_target = max(target_plies)
    target_set = set(target_plies)
    ply = 0

    print(f"\n[Rollout] Slot #{slot_id} (HP#{model.hp_ids[slot_id].item():03d}) as {agent_color.upper()} | Plies: {target_plies} (budget {thinking_steps} | DUST={enable_dust})...")

    while (not dones.all()) and (ply < max_target):
        current_ply = ply + 1
        white_to_move = bool((env.players[0] == 0).item())
        is_agent_turn = (white_to_move == agent_is_white)
        l_masks = env.compute_legal_masks()
        legals = torch.nonzero(l_masks[0] > -1e8).squeeze(-1)

        if legals.numel() == 0:
            fen_str = fast_board_to_fen(env.boards[0], env.players[0], env.castling_rights[0], env.en_passant_sq[0], env.halfmove_clock[0], ply)
            print(f"[Game Terminated] Game finished at ply {current_ply}. Winner={winners[0].item()} | FEN: {fen_str}")
            break

        capture_this = current_ply in target_set

        if is_agent_turn:
            wm, bm = env.get_material()
            fen_own, own_sf = None, None
            if capture_this and sf_pool is not None:
                fen_own, cp_pre, mate_pre, sf_best = eval_turn_with_sf(sf_pool, env, current_ply, white_to_move, nodes=sf_nodes)

            traj_own = record_nodechess_trajectory(
                model, env, slot_id, agent_noise,
                thinking_steps=thinking_steps,
                init_states=(state, out, err_ema, lp_ema),
                players_override=env.players.clone(),
                sample_motor=sample_motor,
                elig_mf=elig_mf, elig_mt=elig_mt, prev_est_loss=prev_est_loss,
            )
            state, out, err_ema, lp_ema = traj_own["next_states"]
            elig_mf, elig_mt = traj_own["new_emf"], traj_own["new_emt"]
            prev_est_loss = traj_own["new_pest"]
            chosen_act = traj_own["selected_action"]
            traj_own["chosen_act"] = chosen_act

            # Synaptically consistent online DUST update through nodechess26
            if enable_dust:
                nc.dust_update_ply_full(
                    model,
                    traj_own["env_in_pre"], traj_own["lat_pre"], traj_own["threat"],
                    traj_own["s_traj"], traj_own["next_err"], traj_own["next_lp"],
                    dust_active_mask=torch.ones(1, dtype=torch.bool, device=device),
                    sw_active_mask=torch.ones(1, dtype=torch.bool, device=device),
                    dust_grad_clip=1.0,
                    agent_idx=slot_t
                )

            dones, winners = env.step(torch.tensor([chosen_act], dtype=torch.long, device=device), dones, winners, legal_mask=l_masks)
            ply += 1

            if capture_this:
                delta_cp = 0
                if sf_pool is not None and not dones.all():
                    _, cp_post, _, _ = eval_turn_with_sf(sf_pool, env, ply + 1, not white_to_move, nodes=sf_nodes)
                    delta_cp = (cp_post - cp_pre) * (1 if white_to_move else -1)
                own_sf = {
                    "str": format_sf_score(cp_pre, mate_pre, for_white=white_to_move) if sf_pool else f"W:{wm[0].item():.0f}/B:{bm[0].item():.0f}",
                    "delta": delta_cp,
                    "best": sf_best if sf_pool else 0,
                    "has_sf": sf_pool is not None,
                }

                if dones.all():
                    captured_pairs.append({
                        "own_ply": current_ply, "mir_ply": current_ply,
                        "own_traj": traj_own, "mir_traj": traj_own,
                        "own_mat": (wm[0].item(), bm[0].item()), "mir_mat": env.get_material(),
                        "own_sf": own_sf, "mir_sf": own_sf, "fen": fen_own,
                    })
                    break

                opp_ply = ply + 1
                l_masks_opp = env.compute_legal_masks()
                traj_mir = record_nodechess_trajectory(
                    model, env, slot_id, agent_noise,
                    thinking_steps=thinking_steps,
                    init_states=mir_states,
                    players_override=env.players.clone(),
                    sample_motor=False,
                )
                mir_states = traj_mir["next_states"]
                pred_opp_act = int(np.argmax(traj_mir["latched_logits"]))

                opp_act_t = bot_partner.get_action(env.boards, bot_is_white_t, l_masks_opp, castling_rights=env.castling_rights, temperature=bot_temp) if bot_partner else gpu_random_bot_action(l_masks_opp)
                opp_act = int(opp_act_t[0].item())
                traj_mir["pred_opp_act"] = pred_opp_act
                traj_mir["opp_act"] = opp_act

                captured_pairs.append({
                    "own_ply": current_ply, "mir_ply": opp_ply,
                    "own_traj": traj_own, "mir_traj": traj_mir,
                    "own_mat": (wm[0].item(), bm[0].item()), "mir_mat": env.get_material(),
                    "own_sf": own_sf, "mir_sf": own_sf, "fen": fen_own,
                })

                dones, winners = env.step(opp_act_t, dones, winners, legal_mask=l_masks_opp)
                ply += 1
                if dones.all():
                    break
        else:
            opp_act_t = bot_partner.get_action(env.boards, bot_is_white_t, l_masks, castling_rights=env.castling_rights, temperature=bot_temp) if bot_partner else gpu_random_bot_action(l_masks)
            dones, winners = env.step(opp_act_t, dones, winners, legal_mask=l_masks)
            ply += 1
            if dones.all():
                break

    return captured_pairs


def plot_dashboard(captured_pairs, slot_id: int, hp_id: int, output_path="out/img/champion26_deliberation.png"):
    if not captured_pairs:
        print("[Warning] No plies were captured before game ended.")
        return

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    n_cols = len(captured_pairs) * 2
    fig, axes = plt.subplots(5, n_cols, figsize=(5.0 * n_cols, 21))
    if n_cols == 1:
        axes = axes[:, None]

    title_str = f"NodeChess 26 Deliberation (Slot #{slot_id} | HP#{hp_id:03d}): Own Motor vs Mirror Motor"
    fig.suptitle(title_str, fontsize=15, fontweight="bold")

    for pair_idx, entry in enumerate(captured_pairs):
        col_own = pair_idx * 2
        col_mir = pair_idx * 2 + 1
        _plot_motor_panel(fig, axes, col_own, entry["own_traj"], f"Ply {entry['own_ply']} [OWN TURN]", entry["own_mat"], entry["own_traj"]["chosen_act"], sf_info=entry["own_sf"])
        _plot_motor_panel(fig, axes, col_mir, entry["mir_traj"], f"Ply {entry['mir_ply']} [MIRROR MOTOR]", entry["mir_mat"], entry["mir_traj"]["pred_opp_act"], opp_act=entry["mir_traj"]["opp_act"], sf_info=entry["mir_sf"])

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(output_path, dpi=150)
    print(f"\n[Saved Dashboard] -> {output_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NodeChess 26 Trajectory Visualizer")
    parser.add_argument("--ckpt", type=str, default="out/champion24_agent.pt")
    parser.add_argument("--output", type=str, default="out/img/champion26_deliberation.png")
    parser.add_argument("--thinking_steps", type=int, default=32)
    parser.add_argument("--plies", type=int, nargs="+", default=[1, 15, 35])
    parser.add_argument("--slot", type=int, default=None)
    parser.add_argument("--hp", type=int, default=None)
    parser.add_argument("--agent_color", type=str, default="white", choices=["white", "black"])
    parser.add_argument("--bot_ckpt", type=str, default="out/3m_drop_20e_bestval.pt")
    parser.add_argument("--bot_temp", type=float, default=0.0)
    parser.add_argument("--no_sample_motor", action="store_true")
    parser.add_argument("--no_dust", action="store_true")
    parser.add_argument("--sf_nodes", type=int, default=10000)
    parser.add_argument("--no_sf", action="store_true")
    parsed_vis = parser.parse_args()

    args = nc.parse_args([])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    resolved_ckpt = nc.resolve_checkpoint_path(parsed_vis.ckpt) or parsed_vis.ckpt
    ckpt = torch.load(resolved_ckpt, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    clean_sd = nc.clean_state_dict(sd)

    ckpt_B = int(clean_sd["w1.weight"].shape[0])
    ckpt_N = int(clean_sd["w1.weight"].shape[1])
    ckpt_D = int(clean_sd["w1.weight"].shape[2])
    ckpt_num_hps = int(clean_sd["hp.w1_slope"].shape[0])
    ckpt_k = max(1, ckpt_B // ckpt_num_hps)
    ckpt_in = int(clean_sd["sensory_weight"].shape[1])

    hp_bank = nc.HyperParamBank(nc.HP_SPECS, num_hps=ckpt_num_hps, seed=args.hp_seed, device=device)
    model = nc.SplitChessNodeNet(
        batch_size=ckpt_B, agents_per_hp=ckpt_k, hp_bank=hp_bank,
        num_nodes=ckpt_N, dim=ckpt_D, input_dim=ckpt_in,
        min_thinking_steps=args.min_thinking_steps, settled_patience=args.settled_patience,
        crust_min_ratio=args.crust_min_ratio, device=device,
    ).to(device)

    model.load_state_dict(clean_sd, strict=False)
    model.spatial_affinity.copy_(nc.rbf_spatial_affinity_2d(model.hp.spatial_sigma, device=device))
    model.sync_fp16_weights()

    slot_id = parsed_vis.slot if parsed_vis.slot is not None else (
        (parsed_vis.hp * ckpt_k) if parsed_vis.hp is not None else int(ckpt.get("champion", {}).get("slot_id", 0))
    )

    champ_states = None
    if "agent_state" in ckpt and slot_id < ckpt["agent_state"].shape[1]:
        champ_states = (
            ckpt["agent_state"][:, slot_id:slot_id + 1, :].to(device),
            ckpt["agent_output"][:, slot_id:slot_id + 1, :].to(device),
            ckpt["agent_error"][:, slot_id:slot_id + 1].to(device),
            ckpt["agent_lp"][:, slot_id:slot_id + 1].to(device),
            ckpt["agent_noise"][slot_id:slot_id + 1].to(device),
        )
        print(f"[State] Restored equilibrium states & noise ({champ_states[4].item():.4f}) for Slot #{slot_id}")

    bot_partner = PattBotSparringPartner(ckpt_path=parsed_vis.bot_ckpt, device=device) if parsed_vis.bot_ckpt and os.path.exists(parsed_vis.bot_ckpt) else None
    sf_pool = None if parsed_vis.no_sf else FastStockfishEvalPool(find_stockfish_exe(), num_workers=1, hash_mb=32)

    model.eval()
    try:
        captured = capture_champion_game(
            model, slot_id=slot_id, target_plies=parsed_vis.plies,
            thinking_steps=parsed_vis.thinking_steps, halfmove_limit=args.halfmove_limit,
            agent_color=parsed_vis.agent_color, device=device,
            champ_states=champ_states, bot_partner=bot_partner, bot_temp=parsed_vis.bot_temp,
            sample_motor=not parsed_vis.no_sample_motor, sf_pool=sf_pool, sf_nodes=parsed_vis.sf_nodes,
            enable_dust=not parsed_vis.no_dust,
        )
        plot_dashboard(captured, slot_id=slot_id, hp_id=int(model.hp_ids[slot_id].item()), output_path=parsed_vis.output)
    finally:
        if sf_pool:
            sf_pool.close()