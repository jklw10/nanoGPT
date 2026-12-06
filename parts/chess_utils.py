# =====================================================================
# parts/chess_utils.py
# Pure CUDA FIDE Engine, Stockfish Pool, and Agent Interface
# =====================================================================

import os
import queue
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

try:
    from parts.utils import apply_spectral_filter
except ImportError:
    apply_spectral_filter = None


import os
import torch
import numpy as np


def trimmed_mean_k(t: torch.Tensor, k) -> np.ndarray:
    """Robust mid-half trimmed mean across the agent axis (K)."""
    q = k // 4 if k >= 4 else 0
    return torch.sort(t, dim=-1).values[:, q:k - q].mean(dim=-1).cpu().numpy()


def find_hp_medoid_slot(ema_s: torch.Tensor, ema_plies: torch.Tensor, hp_id: int, agents_per_hp: int) -> int:
    """Find the single most representative agent slot for an HP using 2D L2 distance on (Score, Plies/100)."""
    s_k = ema_s[hp_id].float()
    p_k = ema_plies[hp_id].float() / 100.0
    feats = torch.stack([s_k, p_k], dim=-1)
    med_k = int(torch.cdist(feats, feats, p=2).sum(dim=-1).argmin().item())
    return hp_id * agents_per_hp + med_k


def compute_tracker_bot_metrics_offline(ts: dict, b_id: int) -> dict:
    """Exact CPU/NumPy offline evaluator for MultiBotStabilityTracker state dicts."""
    ema_w = ts["ema_w"][b_id].float()
    ema_d = ts["ema_d"][b_id].float()
    ema_l = ts["ema_l"][b_id].float()
    ema_s = ts["ema_s"][b_id].float()
    ema_plies = ts["ema_plies"][b_id].float()
    emv_s = ts["emv_s"][b_id].float()
    games = ts["games"][b_id]
    score_hist = ts["score_hist"][b_id].float()
    hist_cnt = ts["hist_cnt"][b_id]

    G, K = games.shape
    W = score_hist.shape[1]
    min_games = int(ts.get("min_games_per_agent", 8))
    var_pen = float(ts.get("var_penalty", 1.0))

    played = games > 0
    played_f = played.float()
    cnt_agents = played_f.sum(dim=-1).clamp(min=1.0)
    mature = (games >= min_games).all(dim=-1)

    q = K // 4 if K >= 4 else 0
    mid = slice(q, K - q)
    vals_s, order = torch.sort(ema_s, dim=-1)
    trim_s = vals_s[:, mid].mean(dim=-1)
    trim_w = ema_w.gather(1, order[:, mid]).mean(dim=-1)
    trim_d = ema_d.gather(1, order[:, mid]).mean(dim=-1)
    trim_l = ema_l.gather(1, order[:, mid]).mean(dim=-1)
    trim_plies = torch.sort(ema_plies, dim=-1).values[:, mid].mean(dim=-1)

    feats = torch.stack([ema_s, ema_plies / 100.0], dim=-1)
    medoid_k = torch.cdist(feats, feats, p=2).sum(dim=-1).argmin(dim=-1)
    med_s = ema_s.gather(1, medoid_k.unsqueeze(1)).squeeze(1)
    med_w = ema_w.gather(1, medoid_k.unsqueeze(1)).squeeze(1)
    med_plies = ema_plies.gather(1, medoid_k.unsqueeze(1)).squeeze(1)

    robust_s = 0.5 * trim_s + 0.5 * med_s
    robust_w = 0.5 * trim_w + 0.5 * med_w
    robust_plies = 0.5 * trim_plies + 0.5 * med_plies

    mean_s = (ema_s * played_f).sum(dim=-1) / cnt_agents
    agent_std_s = torch.sqrt((((ema_s - mean_s.unsqueeze(-1)) * played_f) ** 2).sum(dim=-1) / cnt_agents + 1e-8) * (played_f.sum(dim=-1) > 0).float()

    mask_h = (torch.arange(W).unsqueeze(0) < hist_cnt.unsqueeze(1)).float()
    denom_h = hist_cnt.clamp(min=1).float()
    s_mean_h = (score_hist * mask_h).sum(dim=-1) / denom_h
    temp_var_s = (((score_hist - s_mean_h.unsqueeze(1)) ** 2) * mask_h).sum(dim=-1) / denom_h
    emv_s_mean = (emv_s * played_f).sum(dim=-1) / cnt_agents
    temp_std_s = torch.sqrt(0.5 * temp_var_s + 0.5 * emv_s_mean + 1e-8) * (played_f.sum(dim=-1) > 0).float()

    cv_s = (temp_std_s + agent_std_s) / (robust_s + 0.05)
    stab_s = robust_s / (1.0 + var_pen * cv_s)
    stab_w = robust_w / (1.0 + var_pen * (temp_std_s + agent_std_s) / (robust_w + 0.05))
    raw_rank = stab_w * 100.0 + stab_s * 10.0 + 0.01 * robust_plies

    return {
        "has_data": played.any(dim=-1).numpy(),
        "mature": mature.numpy(),
        "min_games": games.min(dim=-1).values.numpy(),
        "total_games": games.sum(dim=-1).numpy(),
        "win": (trim_w * 100.0).numpy(),
        "draw": (trim_d * 100.0).numpy(),
        "loss": (trim_l * 100.0).numpy(),
        "score": (robust_s * 100.0).numpy(),
        "plies": robust_plies.numpy(),
        "std_t": temp_std_s.numpy(),
        "std_a": agent_std_s.numpy(),
        "std": (0.5 * (temp_std_s + agent_std_s)).numpy(),
        "rank": raw_rank.numpy(),
        "medoid_k": medoid_k.numpy(),
    }


def inspect_checkpoint_dims(ckpt_path: str, default_args):
    """
    Inspects checkpoint weights and returns (resolved_path, ckpt_dict, clean_sd, dims_tuple).
    dims_tuple: (batch_size, num_hps, agents_per_hp, num_nodes, dim, input_dim)
    """
    ckpt_B = default_args.batch_size
    ckpt_k = default_args.agents_per_hp
    ckpt_num_hps = ckpt_B // ckpt_k
    ckpt_N, ckpt_D, ckpt_in = default_args.num_nodes, default_args.dim, default_args.input_dim

    if not os.path.exists(ckpt_path):
        return ckpt_path, None, None, (ckpt_B, ckpt_num_hps, ckpt_k, ckpt_N, ckpt_D, ckpt_in)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("model_state_dict", ckpt)
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}

    if "w1.weight" in clean_sd and "hp.w1_slope" in clean_sd:
        ckpt_B = int(clean_sd["w1.weight"].shape[0])
        ckpt_N = int(clean_sd["w1.weight"].shape[1])
        ckpt_D = int(clean_sd["w1.weight"].shape[2])
        ckpt_num_hps = int(clean_sd["hp.w1_slope"].shape[0])
        ckpt_k = max(1, ckpt_B // ckpt_num_hps)
    if "sensory_weight" in clean_sd:
        ckpt_in = int(clean_sd["sensory_weight"].shape[1])

    return ckpt_path, ckpt, clean_sd, (ckpt_B, ckpt_num_hps, ckpt_k, ckpt_N, ckpt_D, ckpt_in)

# ==========================================
# 0. FEN & MOVE SERIALIZATION / UTILITIES
# ==========================================
PIECE_CHARS = ["", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]


def sq_to_name(sq: int) -> str:
    """Convert square index [0..63] to algebraic notation (e.g. 0 -> 'a1', 63 -> 'h8')."""
    return f"{chr(ord('a') + (sq % 8))}{(sq // 8) + 1}"


def action_to_str(act: int) -> str:
    """Format action index [0..4095] as arrow move string 'e2->e4'."""
    return f"{sq_to_name(act // 64)}->{sq_to_name(act % 64)}"


def act_to_uci(a: int | None) -> str:
    """Format action index [0..4095] as UCI string 'e2e4'."""
    if a is None:
        return "None"
    return f"{sq_to_name(a // 64)}{sq_to_name(a % 64)}"


def uci_to_pretty(uci: str | None) -> str:
    """Convert raw UCI string 'e2e4' or 'e7e8q' to readable 'e2->e4' / 'e7->e8q'."""
    if not uci or len(uci) < 4:
        return "-"
    promo = uci[4:] if len(uci) > 4 else ""
    return f"{uci[:2]}->{uci[2:4]}{promo}"


def fast_board_to_fen(board_np, is_w: bool, rights_np, ep: int, halfc: int, fulln: int) -> str:
    rows = []
    for r in range(7, -1, -1):
        empty = 0
        r_chars = []
        for c in range(8):
            p = board_np[r, c]
            if p == 0:
                empty += 1
            else:
                if empty:
                    r_chars.append(str(empty))
                    empty = 0
                r_chars.append(PIECE_CHARS[p])
        if empty:
            r_chars.append(str(empty))
        rows.append("".join(r_chars))
    c_s = "".join([c for c, has in zip("KQkq", rights_np) if has]) or "-"
    ep_s = f"{chr(ord('a') + (ep % 8))}{(ep // 8) + 1}" if ep >= 0 else "-"
    return f"{'/'.join(rows)} {'w' if is_w else 'b'} {c_s} {ep_s} {halfc} {fulln}"


def uci_to_action(uci_str: str) -> int | None:
    if not uci_str or len(uci_str) < 4:
        return None
    try:
        fr = (int(uci_str[1]) - 1) * 8 + (ord(uci_str[0]) - ord('a'))
        to = (int(uci_str[3]) - 1) * 8 + (ord(uci_str[2]) - ord('a'))
        return fr * 64 + to
    except Exception:
        return None


def eval_turn_with_sf(sf_pool, env, current_ply: int, white_to_move: bool, nodes: int = 10000):
    """Evaluate position for env.boards[0] via Stockfish, falling back to material score if sf_pool is None."""
    fen = fast_board_to_fen(
        env.boards[0].cpu().numpy(),
        white_to_move,
        env.castling_rights[0].cpu().numpy(),
        int(env.en_passant_sq[0].item()),
        int(env.halfmove_clock[0].item()),
        (current_ply // 2) + 1,
    )
    if sf_pool is None:
        wm, bm = env.get_material()
        cp_w = int((wm[0] - bm[0]).item())
        return fen, cp_w, None, None
    cp_w, mate_w, best_uci = sf_pool.eval_batch([fen], nodes=nodes, mate_cp=2000)[0]
    return fen, cp_w, mate_w, best_uci


def format_sf_score(cp_white: int, mate_white: int | None, for_white: bool = True) -> str:
    s = 1 if for_white else -1
    if mate_white is not None:
        if mate_white == 0:
            return "#0(W)" if (cp_white * s) > 0 else "#0(L)"
        m = mate_white * s
        return f"#+{m}" if m > 0 else f"#-{abs(m)}"
    return f"{(cp_white * s) / 100.0:+.2f}"


def find_stockfish_exe():
    sf_exec = shutil.which("stockfish") or "./stockfish.exe"
    if not sf_exec or not os.path.exists(sf_exec):
        raise FileNotFoundError("[Error] Stockfish binary not found.")
    return sf_exec


def gpu_random_bot_action(legal_mask: torch.Tensor) -> torch.Tensor:
    """Uniformly samples random legal actions across batch on CUDA."""
    return torch.argmax(legal_mask + torch.rand_like(legal_mask), dim=-1)


# ==========================================
# 1. PURE CUDA FIDE CHESS SIMULATOR
# ==========================================
class GuardrailedTorchChess:
    """
    Batched, pure-CUDA Chess Simulator.
    - fast_termination=False (default): Pure FIDE rules (checkmate, stalemate,
      3-fold repetition, 50-move rule, insufficient material).
    - fast_termination=True: Adds material adjudication (delta >= 1200 cp or
      wipeout) for accelerated RL/IL training.
    Hard-crashes immediately if any active game attempts an illegal move.
    """
    def __init__(self, batch_size: int, device="cuda", halfmove_limit: int = 100, fast_termination: bool = False):
        self.B = batch_size
        self.device = device
        self.halfmove_limit = halfmove_limit
        self.fast_termination = fast_termination
        self.max_history_len = 128

        self.boards = torch.zeros((batch_size, 8, 8), dtype=torch.int8, device=device)
        self.players = torch.zeros(batch_size, dtype=torch.int8, device=device)
        self.piece_vals = torch.tensor(
            [0, 100, 320, 330, 500, 900, 20000, 100, 320, 330, 500, 900, 20000],
            dtype=torch.float32, device=device
        )
        self.castling_rights = torch.ones((batch_size, 4), dtype=torch.bool, device=device)
        self.en_passant_sq = torch.full((batch_size,), -1, dtype=torch.int8, device=device)
        self.halfmove_clock = torch.zeros(batch_size, dtype=torch.int16, device=device)
        self.history_len = torch.zeros(batch_size, dtype=torch.int16, device=device)
        self.history_hashes = torch.zeros((batch_size, self.max_history_len), dtype=torch.int64, device=device)

        self.pseudo_mask = torch.full((batch_size, 4096), -1e9, device=device)
        self.legal_mask = torch.full((batch_size, 4096), -1e9, device=device)
        self.sq_range = torch.arange(64, device=device).unsqueeze(0)
        self.hist_col_range = torch.arange(self.max_history_len, device=device).unsqueeze(0)

        dirs = torch.tensor(
            [[1,0], [-1,0], [0,1], [0,-1], [1,1], [1,-1], [-1,1], [-1,-1]],
            dtype=torch.long, device=device
        )
        self._r_dr, self._r_dc = dirs[:, 0].view(1, 8, 1), dirs[:, 1].view(1, 8, 1)
        self._r_st = torch.arange(1, 8, dtype=torch.long, device=device).view(1, 1, 7)
        self._k_d = torch.tensor(
            [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]],
            dtype=torch.long, device=device
        )
        self._kg_d = torch.tensor(
            [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]],
            dtype=torch.long, device=device
        )
        self._pawn_dc = torch.tensor([[-1, 1]], device=device)
        self._castle_sqs = torch.tensor([5, 3, 61, 59], dtype=torch.long, device=device).repeat_interleave(batch_size)
        self._castle_atk = torch.tensor([1, 1, 0, 0], dtype=torch.int8, device=device).repeat_interleave(batch_size)

        g = torch.Generator(device=device).manual_seed(42)
        self.zobrist_pieces = torch.randint(-2**62, 2**62, (64, 13), generator=g, dtype=torch.int64, device=device)
        self.zobrist_turn = torch.randint(-2**62, 2**62, (1,), generator=g, dtype=torch.int64, device=device)

        self._init_board = torch.tensor([
            [4,2,3,5,6,3,2,4], [1,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0], [0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0], [0,0,0,0,0,0,0,0], [7,7,7,7,7,7,7,7], [10,8,9,11,12,9,8,10]
        ], dtype=torch.int8, device=device)
        self._init_hash = self.compute_hash(
            self._init_board.unsqueeze(0), torch.zeros(1, dtype=torch.int8, device=device)
        )[0]
        self.reset()

    def compute_hash(self, boards: torch.Tensor, players: torch.Tensor) -> torch.Tensor:
        B_curr = boards.shape[0]
        flat = boards.view(B_curr, 64).long().clamp(0, 12)
        return (
            self.zobrist_pieces[self.sq_range.expand(B_curr, -1), flat].sum(dim=-1)
            + self.zobrist_turn * players.to(torch.int64)
        )

    def reset(self, mask: torch.Tensor | None = None):
        if mask is None:
            self.boards.copy_(self._init_board.unsqueeze(0).expand(self.B, -1, -1))
            self.players.zero_()
            self.castling_rights.fill_(True)
            self.en_passant_sq.fill_(-1)
            self.halfmove_clock.zero_()
            self.history_len.fill_(1)
            self.history_hashes[:, 0] = self._init_hash
            self.history_hashes[:, 1:] = 0
            return
        m1 = mask
        m3 = mask.view(self.B, 1, 1)
        m2 = mask.view(self.B, 1)
        self.boards.copy_(torch.where(m3, self._init_board.unsqueeze(0), self.boards))
        self.players.copy_(torch.where(m1, torch.zeros_like(self.players), self.players))
        self.castling_rights.copy_(torch.where(m2, torch.ones_like(self.castling_rights), self.castling_rights))
        self.en_passant_sq.copy_(torch.where(m1, torch.full_like(self.en_passant_sq, -1), self.en_passant_sq))
        self.halfmove_clock.copy_(torch.where(m1, torch.zeros_like(self.halfmove_clock), self.halfmove_clock))
        self.history_len.copy_(torch.where(m1, torch.ones_like(self.history_len), self.history_len))
        self.history_hashes[:, 0] = torch.where(m1, self._init_hash, self.history_hashes[:, 0])
        self.history_hashes[:, 1:] = torch.where(m2, torch.zeros_like(self.history_hashes[:, 1:]), self.history_hashes[:, 1:])

    def get_material(self) -> tuple[torch.Tensor, torch.Tensor]:
        flat = self.boards.view(self.B, 64).long().clamp(0, 12)
        vals = self.piece_vals[flat]
        white_mat = (vals * ((flat >= 1) & (flat <= 5)).float()).sum(dim=-1)
        black_mat = (vals * ((flat >= 7) & (flat <= 11)).float()).sum(dim=-1)
        return white_mat, black_mat

    def is_insufficient_material(self) -> torch.Tensor:
        """FIDE Article 9.6: King vs King, King+Bishop vs King, King+Knight vs King."""
        flat = self.boards.view(self.B, 64).long()
        p_maj = ((flat == 1) | (flat == 7) | (flat == 4) | (flat == 10) | (flat == 5) | (flat == 11)).sum(dim=-1)
        wm, bm = ((flat == 2) | (flat == 3)).sum(dim=-1), ((flat == 8) | (flat == 9)).sum(dim=-1)
        return (p_maj == 0) & (((wm == 0) & (bm == 0)) | (((wm <= 1) & (bm == 0)) | ((bm <= 1) & (wm == 0))))

    def get_obs(self, agent_noise: torch.Tensor, idx=None, players_override=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Egocentric 64-square observation (+piece/6 own, -piece/6 opponent) with somatic spectral noise."""
        boards = self.boards if idx is None else self.boards[idx]
        p_src = self.players if players_override is None else players_override
        players = p_src if idx is None else p_src[idx]
        noise = agent_noise if idx is None else agent_noise[idx]

        flat = boards.view(boards.shape[0], 64).float()
        is_w = (players == 0).unsqueeze(1)
        p_val = torch.where((flat >= 1) & (flat <= 6), flat, torch.where((flat >= 7) & (flat <= 12), flat - 6, 0.0))
        is_own = torch.where(is_w, (flat >= 1) & (flat <= 6), (flat >= 7) & (flat <= 12))
        is_opp = torch.where(is_w, (flat >= 7) & (flat <= 12), (flat >= 1) & (flat <= 6))
        board_signal = torch.where(is_own, p_val / 6.0, torch.where(is_opp, -p_val / 6.0, 0.0))

        n_sig = noise.unsqueeze(1)
        if apply_spectral_filter is not None:
            s_nse = apply_spectral_filter(torch.randn_like(board_signal), 1.0, 0.5)
        else:
            s_nse = torch.randn_like(board_signal) * 0.1
        return board_signal * torch.clamp(1.0 - n_sig, min=0.05, max=1.0) + s_nse * n_sig, noise

    def _is_square_attacked(self, target_sq, attacking_player, boards: torch.Tensor) -> torch.Tensor:
        B = boards.shape[0]
        flat = boards.view(B, 64)
        target_sq = (
            torch.full((B,), target_sq, dtype=torch.long, device=self.device)
            if not isinstance(target_sq, torch.Tensor)
            else (target_sq.expand(B) if target_sq.dim() == 0 else target_sq)
        )
        attacking_player = (
            torch.full((B,), attacking_player, dtype=torch.int8, device=self.device)
            if not isinstance(attacking_player, torch.Tensor)
            else (attacking_player.expand(B) if attacking_player.dim() == 0 else attacking_player)
        )

        rt, ct = target_sq // 8, target_sq % 8
        is_w = (attacking_player == 0).view(B, 1)
        off = torch.where(is_w, 0, 6).to(torch.int8)

        pr = torch.where(is_w, rt.view(-1, 1) - 1, rt.view(-1, 1) + 1)
        pc = ct.view(-1, 1) + self._pawn_dc
        p_att = (
            (pr >= 0) & (pr < 8) & (pc >= 0) & (pc < 8) &
            (flat.gather(1, (pr.clamp(0, 7) * 8 + pc.clamp(0, 7)).long()) == 1 + off)
        ).any(dim=1)

        def step_att(deltas, p_val):
            dr = rt.view(-1, 1) + deltas[:, 0].view(1, 8)
            dc = ct.view(-1, 1) + deltas[:, 1].view(1, 8)
            return (
                (dr >= 0) & (dr < 8) & (dc >= 0) & (dc < 8) &
                (flat.gather(1, (dr.clamp(0, 7) * 8 + dc.clamp(0, 7)).long()) == p_val)
            ).any(dim=1)

        sr = rt.view(-1, 1, 1) + self._r_dr * self._r_st
        sc = ct.view(-1, 1, 1) + self._r_dc * self._r_st
        p_sl = flat.gather(1, (sr.clamp(0, 7) * 8 + sc.clamp(0, 7)).long().view(B, 56)).view(B, 8, 7)
        occ = (sr >= 0) & (sr < 8) & (sc >= 0) & (sc < 8) & (p_sl > 0)
        fb = (torch.cumsum(occ.to(torch.int32), dim=2) == 1) & occ
        threat = torch.cat([
            (p_sl[:, :4, :] == 5 + off.unsqueeze(2)) | (p_sl[:, :4, :] == 4 + off.unsqueeze(2)),
            (p_sl[:, 4:, :] == 5 + off.unsqueeze(2)) | (p_sl[:, 4:, :] == 3 + off.unsqueeze(2)),
        ], dim=1)
        return p_att | step_att(self._k_d, 2 + off) | step_att(self._kg_d, 6 + off) | (fb & threat).any(dim=2).any(dim=1)

    def is_in_check(self, player, boards: torch.Tensor | None = None) -> torch.Tensor:
        b = self.boards if boards is None else boards
        p_t = player if isinstance(player, torch.Tensor) else torch.full((b.shape[0],), player, device=self.device)
        k_val = torch.where(p_t == 0, 6, 12).to(torch.int8).unsqueeze(1)
        return self._is_square_attacked((b.view(b.shape[0], 64) == k_val).max(dim=1).indices, 1 - p_t, b)

    def compute_pseudo_legal_masks(self) -> torch.Tensor:
        self.pseudo_mask.fill_(-1e9)
        sq_f = torch.arange(64, device=self.device)
        rf, cf = sq_f // 8, sq_f % 8
        pieces = self.boards.view(self.B, 64)
        is_w = (self.players == 0).unsqueeze(1)
        b_idx, f_idx = torch.nonzero(
            torch.where(is_w, (pieces >= 1) & (pieces <= 6), (pieces >= 7) & (pieces <= 12)),
            as_tuple=True
        )
        if b_idx.numel() == 0:
            return self.pseudo_mask

        pt = torch.where(pieces[b_idx, f_idx] <= 6, pieces[b_idx, f_idx], pieces[b_idx, f_idx] - 6)
        is_pw, r_f, c_f = is_w.squeeze(1)[b_idx], rf[f_idx], cf[f_idx]

        r1 = torch.where(is_pw, r_f + 1, r_f - 1)
        d1_sq = (r1 * 8 + c_f).clamp(0, 63)
        pf1 = (pt == 1) & (r1 >= 0) & (r1 < 8) & (pieces[b_idx, d1_sq] == 0)
        self.pseudo_mask[b_idx[pf1], f_idx[pf1] * 64 + d1_sq[pf1]] = 0.0

        r2 = torch.where(is_pw, r_f + 2, r_f - 2)
        d2 = (r2 * 8 + c_f).clamp(0, 63)
        pf2 = (pt == 1) & torch.where(is_pw, r_f == 1, r_f == 6) & (pieces[b_idx, d1_sq] == 0) & (pieces[b_idx, d2] == 0)
        self.pseudo_mask[b_idx[pf2], f_idx[pf2] * 64 + d2[pf2]] = 0.0

        for dc in [-1, 1]:
            ct = c_f + dc
            dc_sq = (r1 * 8 + ct).clamp(0, 63)
            d_p = pieces[b_idx, dc_sq]
            enemy = torch.where(is_pw, (d_p >= 7) & (d_p <= 12), (d_p >= 1) & (d_p <= 6))
            pc = (pt == 1) & (r1 >= 0) & (r1 < 8) & (ct >= 0) & (ct < 8) & (
                enemy | ((self.en_passant_sq[b_idx] == dc_sq) & (self.en_passant_sq[b_idx] >= 0))
            )
            self.pseudo_mask[b_idx[pc], f_idx[pc] * 64 + dc_sq[pc]] = 0.0

        for deltas, piece_target in [(self._k_d, 2), (self._kg_d, 6)]:
            dr = r_f.view(-1, 1) + deltas[:, 0].view(1, 8)
            dc = c_f.view(-1, 1) + deltas[:, 1].view(1, 8)
            to_sq = (dr.clamp(0, 7) * 8 + dc.clamp(0, 7)).long()
            b_exp, f_exp = b_idx.view(-1, 1).expand_as(to_sq), f_idx.view(-1, 1).expand_as(to_sq)
            dp = pieces[b_exp, to_sq]
            own = torch.where(is_pw.view(-1, 1), (dp >= 1) & (dp <= 6), (dp >= 7) & (dp <= 12))
            val = (pt.view(-1, 1) == piece_target) & (dr >= 0) & (dr < 8) & (dc >= 0) & (dc < 8) & (~own)
            self.pseudo_mask[b_exp[val], f_exp[val] * 64 + to_sq[val]] = 0.0

        in_chk = self.is_in_check(self.players)
        f1, d1, f8, d8 = self._is_square_attacked(self._castle_sqs, self._castle_atk, self.boards.repeat(4, 1, 1)).view(4, self.B)
        for cnd, act in [
            ((self.players == 0) & self.castling_rights[:, 0] & (pieces[:, 5:7] == 0).all(1) & (~in_chk) & (~f1), 4 * 64 + 6),
            ((self.players == 0) & self.castling_rights[:, 1] & (pieces[:, 1:4] == 0).all(1) & (~in_chk) & (~d1), 4 * 64 + 2),
            ((self.players == 1) & self.castling_rights[:, 2] & (pieces[:, 61:63] == 0).all(1) & (~in_chk) & (~f8), 60 * 64 + 62),
            ((self.players == 1) & self.castling_rights[:, 3] & (pieces[:, 57:60] == 0).all(1) & (~in_chk) & (~d8), 60 * 64 + 58),
        ]:
            self.pseudo_mask[cnd, act] = 0.0

        sr = r_f.view(-1, 1, 1) + self._r_dr * self._r_st
        sc = c_f.view(-1, 1, 1) + self._r_dc * self._r_st
        in_b = (sr >= 0) & (sr < 8) & (sc >= 0) & (sc < 8)
        to_sq = (sr.clamp(0, 7) * 8 + sc.clamp(0, 7)).long()
        b_exp, f_exp = b_idx.view(-1, 1, 1).expand_as(to_sq), f_idx.view(-1, 1, 1).expand_as(to_sq)
        dp = pieces[b_exp, to_sq]
        d_own = torch.where(is_pw.view(-1, 1, 1), (dp >= 1) & (dp <= 6), (dp >= 7) & (dp <= 12))
        d_val = torch.zeros(b_idx.shape[0], 8, 1, dtype=torch.bool, device=self.device)
        d_val[:, :4, 0] = ((pt == 4) | (pt == 5)).unsqueeze(1)
        d_val[:, 4:, 0] = ((pt == 3) | (pt == 5)).unsqueeze(1)
        can_reach = in_b & (torch.cumsum(F.pad((in_b & (dp > 0))[:, :, :-1], (1, 0), value=0).to(torch.int32), dim=2) == 0) & d_val & (~d_own)
        self.pseudo_mask[b_exp[can_reach], f_exp[can_reach] * 64 + to_sq[can_reach]] = 0.0
        return self.pseudo_mask

    def compute_legal_masks(self) -> torch.Tensor:
        p_mask = self.compute_pseudo_legal_masks()
        self.legal_mask.fill_(-1e9)
        b_idx, act_idx = torch.nonzero(p_mask > -1e8, as_tuple=True)
        if b_idx.numel() == 0:
            return self.legal_mask

        from_sqs, to_sqs, turn = act_idx // 64, act_idx % 64, self.players[b_idx]
        N = b_idx.shape[0]
        sub = self.boards[b_idx].view(N, 64)
        rows = torch.arange(N, device=self.device)
        moving = sub[rows, from_sqs]

        is_ep = ((moving == 1) | (moving == 7)) & (to_sqs == self.en_passant_sq[b_idx]) & (self.en_passant_sq[b_idx] >= 0)
        ep_cap_sq = torch.where(turn == 0, to_sqs - 8, to_sqs + 8).clamp(0, 63)
        sub[rows, ep_cap_sq] = torch.where(is_ep, torch.zeros(N, dtype=torch.int8, device=self.device), sub[rows, ep_cap_sq])

        sub[rows, to_sqs] = moving
        sub[rows, from_sqs] = 0
        p_k_sqs = (self.boards.view(self.B, 64) == torch.where(self.players == 0, 6, 12).to(torch.int8).unsqueeze(1)).max(dim=1).indices
        k_sqs = torch.where((moving == 6) | (moving == 12), to_sqs, p_k_sqs[b_idx])
        valid = ~self._is_square_attacked(k_sqs, 1 - turn, sub.view(N, 8, 8))
        self.legal_mask[b_idx[valid], act_idx[valid]] = 0.0
        return self.legal_mask

    def step(self, action_indices: torch.Tensor, dones: torch.Tensor, winners: torch.Tensor,
             legal_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if legal_mask is None:
            legal_mask = self.compute_legal_masks()

        active = ~dones

        has_legal = (legal_mask > -1e8).any(dim=-1)
        no_legal = active & (~has_legal)
        if no_legal.any():
            in_chk = self.is_in_check(self.players)
            w_loss = no_legal & (self.players == 0) & in_chk
            b_loss = no_legal & (self.players == 1) & in_chk
            stales = no_legal & ~(w_loss | b_loss)
            winners = torch.where(w_loss, torch.tensor(2, dtype=torch.int8, device=self.device), winners)
            winners = torch.where(b_loss, torch.tensor(1, dtype=torch.int8, device=self.device), winners)
            winners = torch.where(stales, torch.tensor(3, dtype=torch.int8, device=self.device), winners)
            dones = dones | w_loss | b_loss | stales
            active = active & (~dones)

        oob = (action_indices < 0) | (action_indices >= 4096)
        safe_actions = action_indices.clamp(0, 4095)
        chosen_scores = legal_mask.gather(1, safe_actions.unsqueeze(1)).squeeze(1)
        bad = active & (oob | (chosen_scores <= -1e8))
        if bad.any():
            bad_idx = torch.nonzero(bad, as_tuple=True)[0][0].item()
            bad_act = action_indices[bad_idx].item()
            if oob[bad_idx].item():
                raise RuntimeError(
                    f"[FATAL: OUT-OF-BOUNDS ACTION] Batch index {bad_idx} attempted action {bad_act}"
                )
            fr_sq, to_sq = bad_act // 64, bad_act % 64
            player_str = "White" if self.players[bad_idx].item() == 0 else "Black"
            legal_acts = torch.nonzero(legal_mask[bad_idx] > -1e8, as_tuple=True)[0].tolist()
            fen = fast_board_to_fen(
                self.boards[bad_idx].cpu().numpy(),
                self.players[bad_idx].item() == 0,
                self.castling_rights[bad_idx].cpu().numpy(),
                self.en_passant_sq[bad_idx].item(),
                self.halfmove_clock[bad_idx].item(),
                1
            )
            raise RuntimeError(
                f"\n{'=' * 75}\n"
                f"[FATAL CHESS ENGINE CRASH: ILLEGAL MOVE EXECUTED]\n"
                f"  Batch Index:     {bad_idx}\n"
                f"  Player:          {player_str}\n"
                f"  Attempted Move:  action {bad_act} (from sq {fr_sq} -> sq {to_sq})\n"
                f"  Board FEN:       {fen}\n"
                f"  Legal Moves ({len(legal_acts)}): {legal_acts}\n"
                f"{'=' * 75}"
            )

        from_sq, to_sq = safe_actions // 64, safe_actions % 64
        fr_r, to_r = from_sq // 8, to_sq // 8
        flat_b = self.boards.view(self.B, 64)
        piece = flat_b.gather(1, from_sq.unsqueeze(1)).squeeze(1)
        dest_piece = flat_b.gather(1, to_sq.unsqueeze(1)).squeeze(1)

        is_pawn = active & ((piece == 1) | (piece == 7))
        is_irrev = is_pawn | (active & (dest_piece != 0))
        is_ep = is_pawn & (to_sq == self.en_passant_sq) & (self.en_passant_sq >= 0)

        ep_cap_sq = torch.where(self.players == 0, to_sq - 8, to_sq + 8).clamp(0, 63)
        ep_cur = flat_b.gather(1, ep_cap_sq.unsqueeze(1)).squeeze(1)
        flat_b.scatter_(1, ep_cap_sq.unsqueeze(1), torch.where(is_ep, torch.zeros_like(ep_cur), ep_cur).unsqueeze(1))

        wk_s = active & (piece == 6) & (from_sq == 4) & (to_sq == 6)
        wq_s = active & (piece == 6) & (from_sq == 4) & (to_sq == 2)
        bk_s = active & (piece == 12) & (from_sq == 60) & (to_sq == 62)
        bq_s = active & (piece == 12) & (from_sq == 60) & (to_sq == 58)
        flat_b[:, 7] = torch.where(wk_s, torch.zeros_like(flat_b[:, 7]), flat_b[:, 7])
        flat_b[:, 5] = torch.where(wk_s, torch.full_like(flat_b[:, 5], 4), flat_b[:, 5])
        flat_b[:, 0] = torch.where(wq_s, torch.zeros_like(flat_b[:, 0]), flat_b[:, 0])
        flat_b[:, 3] = torch.where(wq_s, torch.full_like(flat_b[:, 3], 4), flat_b[:, 3])
        flat_b[:, 63] = torch.where(bk_s, torch.zeros_like(flat_b[:, 63]), flat_b[:, 63])
        flat_b[:, 61] = torch.where(bk_s, torch.full_like(flat_b[:, 61], 10), flat_b[:, 61])
        flat_b[:, 56] = torch.where(bq_s, torch.zeros_like(flat_b[:, 56]), flat_b[:, 56])
        flat_b[:, 59] = torch.where(bq_s, torch.full_like(flat_b[:, 59], 10), flat_b[:, 59])

        moved_p = torch.where(
            active & (piece == 1) & (to_r == 7), torch.full_like(piece, 5),
            torch.where(active & (piece == 7) & (to_r == 0), torch.full_like(piece, 11), piece)
        )
        dest_cur = flat_b.gather(1, to_sq.unsqueeze(1)).squeeze(1)
        from_cur = flat_b.gather(1, from_sq.unsqueeze(1)).squeeze(1)
        flat_b.scatter_(1, to_sq.unsqueeze(1), torch.where(active, moved_p, dest_cur).unsqueeze(1))
        flat_b.scatter_(1, from_sq.unsqueeze(1), torch.where(active, torch.zeros_like(from_cur), from_cur).unsqueeze(1))

        for sq, rights_slice in [
            (4, slice(0, 2)), (7, slice(0, 1)), (0, slice(1, 2)),
            (60, slice(2, 4)), (63, slice(2, 3)), (56, slice(3, 4))
        ]:
            clr = active & ((from_sq == sq) | (to_sq == sq))
            self.castling_rights[:, rights_slice] = self.castling_rights[:, rights_slice] & (~clr.unsqueeze(1))

        ep_new = torch.full_like(self.en_passant_sq, -1)
        ep_new = torch.where(is_pawn & (fr_r == 1) & (to_r == 3), (from_sq + 8).to(torch.int8), ep_new)
        ep_new = torch.where(is_pawn & (fr_r == 6) & (to_r == 4), (from_sq - 8).to(torch.int8), ep_new)
        self.en_passant_sq = torch.where(active, ep_new, self.en_passant_sq)

        self.players = torch.where(active, 1 - self.players, self.players)
        self.halfmove_clock = torch.where(
            is_irrev, torch.zeros_like(self.halfmove_clock),
            torch.where(active, self.halfmove_clock + 1, self.halfmove_clock)
        )

        if self.fast_termination:
            wm, bm = self.get_material()
            w_res = active & ((wm >= bm + 1200) | ((bm == 0) & (wm > 300)))
            b_res = active & ((bm >= wm + 1200) | ((wm == 0) & (bm > 300)))
            winners = torch.where(w_res, torch.tensor(1, dtype=torch.int8, device=self.device), winners)
            winners = torch.where(b_res, torch.tensor(2, dtype=torch.int8, device=self.device), winners)
            dones = dones | w_res | b_res
            active = active & (~(w_res | b_res))

        self.history_len = torch.where(is_irrev, torch.zeros_like(self.history_len), self.history_len)
        c_hashes = self.compute_hash(self.boards, self.players)
        c_lens = self.history_len.clamp(max=self.max_history_len - 1).long()
        cur_slot = self.history_hashes.gather(1, c_lens.unsqueeze(1)).squeeze(1)
        self.history_hashes.scatter_(1, c_lens.unsqueeze(1), torch.where(active, c_hashes, cur_slot).unsqueeze(1))
        self.history_len = torch.where(active, (c_lens + 1).to(torch.int16), self.history_len)

        rep = ((self.history_hashes == c_hashes.unsqueeze(1)) & (self.hist_col_range < self.history_len.unsqueeze(1))).sum(dim=-1)
        draws = active & ((rep >= 3) | (self.halfmove_clock >= self.halfmove_limit) | self.is_insufficient_material())
        winners = torch.where(draws, torch.tensor(3, dtype=torch.int8, device=self.device), winners)
        return dones | draws, winners


# ==========================================
# 2. STOCKFISH ENGINE & POOL
# ==========================================
class StockfishEngine:
    def __init__(self, stockfish_path="stockfish", threads: int = 1, hash_mb: int = 32):
        self.path = stockfish_path
        self.threads = threads
        self.hash_mb = hash_mb
        self.proc = None
        self.current_mode = None
        self._spawn()

    def _wait_ready(self, context="isready"):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Stockfish EOF during {context} (exit_code={rc})")
            if "readyok" in line:
                return

    def _spawn(self):
        if self.proc:
            try:
                self.proc.terminate()
            except Exception:
                pass
        self.proc = subprocess.Popen(
            [self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send([
            "uci",
            f"setoption name Threads value {self.threads}",
            f"setoption name Hash value {self.hash_mb}",
            "isready",
        ])
        self._wait_ready("_spawn")

    def _send(self, commands: list[str]):
        if self.proc is None or self.proc.poll() is not None:
            rc = None if self.proc is None else self.proc.poll()
            raise RuntimeError(f"Cannot send to dead Stockfish process (exit_code={rc})")
        try:
            self.proc.stdin.write("\n".join(commands) + "\n")
            self.proc.stdin.flush()
        except Exception as e:
            raise RuntimeError(f"Stockfish stdin write failed ({commands}): {e}") from e

    def _read_bestmove(self, fen: str = "") -> str:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Stockfish EOF in _read_bestmove (exit_code={rc}, fen={fen!r})")
            line = line.strip()
            if line.startswith("bestmove"):
                parts = line.split()
                bm = parts[1] if len(parts) > 1 else None
                if not bm or bm in ("(none)", "0000"):
                    raise RuntimeError(f"Stockfish returned empty bestmove={bm!r} for FEN={fen!r}")
                return bm

    def _validate_fen_kings(self, fen: str):
        board_part = fen.split()[0]
        if "K" not in board_part or "k" not in board_part:
            raise RuntimeError(f"Corrupted FEN (missing King): {fen!r}")

    def set_elo(self, elo: int):
        elo = int(elo)
        mode_key = f"elo_{elo}"
        if self.current_mode == mode_key:
            return
        self._send([
            "setoption name UCI_LimitStrength value true",
            f"setoption name UCI_Elo value {elo}",
            "isready",
        ])
        self._wait_ready(f"set_elo({elo})")
        self.current_mode = mode_key

    def get_elo_move(self, fen: str, elo: int = 1350) -> str:
        self._validate_fen_kings(fen)
        elo = int(elo)
        if self.current_mode != f"elo_{elo}":
            self.set_elo(elo)
            if elo > 2000:
                print(
                    f"[Warning] Elo {elo} > 2000: Skill::pick_best may require depth > 8 "
                    f"(playing at capped depth 8 instead)."
                )
        self._send([f"position fen {fen}", "go depth 8"])
        return self._read_bestmove(fen=fen)

    def get_teacher_move(self, fen: str, nodes: int = 10000) -> str:
        self._validate_fen_kings(fen)
        if self.current_mode != "teacher":
            self._send(["setoption name UCI_LimitStrength value false", "isready"])
            self._wait_ready("get_teacher_move")
            self.current_mode = "teacher"
        self._send([f"position fen {fen}", f"go nodes {nodes}"])
        return self._read_bestmove(fen=fen)

    def get_move(self, fen: str, nodes: int | None = None, elo: int | None = None, **kwargs) -> str:
        if nodes is not None:
            return self.get_teacher_move(fen, nodes=nodes)
        return self.get_elo_move(fen, elo=elo or 1350)

    def eval_position(self, fen: str, nodes: int = 8000, mate_cp: int = 2000) -> tuple[int, int | None, str | None]:
        """Return (cp_white, mate_white, bestmove_uci) via full-strength Stockfish search."""
        self._validate_fen_kings(fen)
        if self.current_mode != "teacher":
            self._send(["setoption name UCI_LimitStrength value false", "isready"])
            self._wait_ready("eval_position")
            self.current_mode = "teacher"
        self._send([f"position fen {fen}", f"go nodes {nodes}"])

        cp_stm = 0
        mate_stm = None
        bestmove = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Stockfish EOF in eval_position (exit_code={rc}, fen={fen!r})")
            parts = line.strip().split()
            if not parts:
                continue
            if "score" in parts:
                idx = parts.index("score")
                if idx + 2 < len(parts):
                    kind, val_s = parts[idx + 1], parts[idx + 2]
                    if kind == "cp":
                        cp_stm = int(val_s)
                        mate_stm = None
                    elif kind == "mate":
                        mate_stm = int(val_s)
            if parts[0] == "bestmove":
                bm = parts[1] if len(parts) > 1 else None
                bestmove = None if (not bm or bm in ("(none)", "0000")) else bm
                break

        side_is_white = (fen.split()[1] == "w")
        sign = 1 if side_is_white else -1
        if mate_stm is not None:
            if mate_stm == 0:
                cp_white = -sign * mate_cp
                mate_white = 0
            else:
                mate_white = sign * mate_stm
                cp_white = (1 if mate_white > 0 else -1) * max(1, mate_cp - min(99, abs(mate_stm)) * 10)
        else:
            mate_white = None
            cp_white = sign * cp_stm
        return cp_white, mate_white, bestmove

    def close(self):
        if self.proc:
            try:
                if self.proc.poll() is None:
                    self.proc.stdin.write("quit\n")
                    self.proc.stdin.flush()
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None


class FastStockfishEvalPool:
    """Thread-safe CPU process pool managing StockfishEngine workers (fail-loud by default)."""
    def __init__(self, sf_path: str, num_workers: int = 8, hash_mb: int = 32):
        self.num_workers = num_workers
        self.engine_queue = queue.Queue()
        self.engines = [StockfishEngine(sf_path, threads=1, hash_mb=hash_mb) for _ in range(num_workers)]
        for eng in self.engines:
            self.engine_queue.put(eng)
        self.pool = ThreadPoolExecutor(max_workers=num_workers)

    def play_batch(
        self,
        tasks: list[tuple[int, str, list[int] | set[int]]],
        elo: int,
        strict: bool = True,
    ) -> dict[int, int]:
        if not tasks:
            return {}
        elo = int(elo)

        def query(task):
            idx, fen, legals = task
            legals_set = legals if isinstance(legals, set) else set(legals)
            eng = self.engine_queue.get()
            try:
                bm = eng.get_elo_move(fen, elo=elo)
                act = uci_to_action(bm)
                if act is None or act not in legals_set:
                    if not strict:
                        return idx, next(iter(legals_set))
                    raise RuntimeError(
                        f"\n{'=' * 75}\n"
                        f"[FATAL STOCKFISH ILLEGAL MOVE]\n"
                        f"  Stockfish Move:  {bm!r} (action {act})\n"
                        f"  FEN:             {fen}\n"
                        f"  Allowed Legals:  {sorted(legals_set)}\n"
                        f"  Engine Elo:      {elo}\n"
                        f"{'=' * 75}"
                    )
                return idx, act
            finally:
                self.engine_queue.put(eng)

        return dict(self.pool.map(query, tasks))

    def annotate_teacher_batch(
        self,
        fens: list[str | None],
        legals_list: list[list[int] | set[int]],
        nodes: int = 4000,
        strict: bool = True,
    ) -> dict[int, int]:
        tasks = [
            (i, f, l if isinstance(l, set) else set(l))
            for i, (f, l) in enumerate(zip(fens, legals_list))
            if f is not None and l
        ]
        if not tasks:
            return {}

        def query_teacher(task):
            idx, fen, legals_set = task
            eng = self.engine_queue.get()
            try:
                bm = eng.get_teacher_move(fen, nodes=nodes)
                act = uci_to_action(bm)
                if act is None or act not in legals_set:
                    if not strict:
                        return idx, next(iter(legals_set))
                    raise RuntimeError(
                        f"Stockfish teacher returned illegal/unparseable move "
                        f"{bm!r} (act={act}) for FEN={fen!r}"
                    )
                return idx, act
            finally:
                self.engine_queue.put(eng)

        return dict(self.pool.map(query_teacher, tasks))

    def verify_samples(
        self,
        boards: torch.Tensor,
        is_white: torch.Tensor,
        targets: torch.Tensor,
        rights: torch.Tensor,
        nodes: int = 4000,
        n_samples: int = 64,
    ) -> tuple[int, int, int, list]:
        N = targets.shape[0]
        idx = torch.randperm(N)[:min(n_samples, N)].tolist()
        tasks = []
        for k in idx:
            fen = fast_board_to_fen(
                boards[k].cpu().numpy(),
                bool(is_white[k].item()),
                rights[k].cpu().numpy(),
                -1, 0, 1,
            )
            tasks.append((int(targets[k].item()), fen))

        def check_one(item):
            ds_act, fen = item
            eng = self.engine_queue.get()
            try:
                if eng.current_mode != "teacher":
                    eng._send(["setoption name UCI_LimitStrength value false", "isready"])
                    eng._wait_ready("verify_samples")
                    eng.current_mode = "teacher"
                eng._send([
                    "setoption name MultiPV value 3",
                    f"position fen {fen}",
                    f"go nodes {max(nodes, 10000)}",
                ])
                pvs = {}
                while True:
                    line = eng.proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"Stockfish EOF during verify_samples on {fen!r}")
                    s = line.strip()
                    if " pv " in s and " multipv " in s:
                        parts = s.split()
                        mpv = int(parts[parts.index("multipv") + 1])
                        mv = parts[parts.index("pv") + 1]
                        pvs[mpv] = uci_to_action(mv)
                    elif s.startswith("bestmove"):
                        break
                eng._send(["setoption name MultiPV value 1", "isready"])
                eng._wait_ready("verify_samples_reset")
                top1 = (pvs.get(1) == ds_act)
                top3 = (ds_act in pvs.values())
                return top1, top3, fen, ds_act, pvs.get(1)
            finally:
                self.engine_queue.put(eng)

        res = list(self.pool.map(check_one, tasks))
        top1_hits = sum(1 for r in res if r[0])
        top3_hits = sum(1 for r in res if r[1])
        misses = [r for r in res if not r[1]][:5]
        return top1_hits, top3_hits, len(tasks), misses

    def eval_batch(
        self,
        fens: list[str],
        nodes: int = 8000,
        mate_cp: int = 2000,
    ) -> list[tuple[int, int | None, str | None]]:
        if not fens:
            return []

        def query_eval(fen: str):
            eng = self.engine_queue.get()
            try:
                return eng.eval_position(fen, nodes=nodes, mate_cp=mate_cp)
            finally:
                self.engine_queue.put(eng)

        return list(self.pool.map(query_eval, fens))

    def eval_env(
        self,
        env: GuardrailedTorchChess,
        boards: torch.Tensor | None = None,
        players: torch.Tensor | None = None,
        castling_rights: torch.Tensor | None = None,
        en_passant_sq: torch.Tensor | None = None,
        halfmove_clock: torch.Tensor | None = None,
        plies: torch.Tensor | None = None,
        nodes: int = 4000,
        mate_cp: int = 2000,
    ) -> tuple[torch.Tensor, list[int | None], list[str | None]]:
        b_np = (env.boards if boards is None else boards).cpu().numpy()
        p_w = ((env.players if players is None else players) == 0).cpu().tolist()
        r_np = (env.castling_rights if castling_rights is None else castling_rights).cpu().numpy()
        ep_l = (env.en_passant_sq if en_passant_sq is None else en_passant_sq).cpu().tolist()
        hm_l = (env.halfmove_clock if halfmove_clock is None else halfmove_clock).cpu().tolist()
        pl_l = [0] * len(p_w) if plies is None else plies.cpu().tolist()

        fens = [
            fast_board_to_fen(b_np[i], p_w[i], r_np[i], ep_l[i], hm_l[i], (pl_l[i] // 2) + 1)
            for i in range(len(p_w))
        ]
        res = self.eval_batch(fens, nodes=nodes, mate_cp=mate_cp)
        cp_t = torch.tensor([r[0] for r in res], dtype=torch.float32, device=env.device)
        mates = [r[1] for r in res]
        bms = [r[2] for r in res]
        return cp_t, mates, bms

    def close(self):
        self.pool.shutdown(wait=True)
        for eng in self.engines:
            eng.close()


# ==========================================
# 3. STOCKFISH AGENT ADAPTER
# ==========================================
class StockfishAgent:
    """
    Autonomous Stockfish Agent wrapping FastStockfishEvalPool.
    Usage: actions[active_mask] = sf_agent.get_actions(env, active_mask, legal_mask, plies)
    """
    def __init__(self, pool_or_path: FastStockfishEvalPool | str, elo: int = 1350,
                 num_workers: int = 8, hash_mb: int = 32):
        if isinstance(pool_or_path, FastStockfishEvalPool):
            self.pool = pool_or_path
            self._owns_pool = False
        else:
            self.pool = FastStockfishEvalPool(pool_or_path, num_workers=num_workers, hash_mb=hash_mb)
            self._owns_pool = True
        self.elo = int(elo)

    def set_elo(self, elo: int):
        self.elo = int(elo)

    def get_actions(
        self,
        env: GuardrailedTorchChess,
        active_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        plies: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not active_mask.any():
            return torch.empty(0, dtype=torch.long, device=env.device)

        indices = torch.nonzero(active_mask, as_tuple=True)[0].tolist()
        num_sf = len(indices)

        sub_boards = env.boards[active_mask].cpu().numpy()
        sub_rights = env.castling_rights[active_mask].cpu().numpy()
        sub_is_w = (env.players[active_mask] == 0).cpu().tolist()
        sub_ep = env.en_passant_sq[active_mask].cpu().tolist()
        sub_half = env.halfmove_clock[active_mask].cpu().tolist()
        sub_plies = plies[active_mask].cpu().tolist() if plies is not None else [0] * num_sf

        sub_lmask = legal_mask[active_mask]
        nz_local = torch.nonzero(sub_lmask > -1e8).cpu()

        legals_map = {pos: [] for pos in range(num_sf)}
        for local_idx, act in nz_local.tolist():
            legals_map[local_idx].append(act)

        tasks = []
        for pos, g_idx in enumerate(indices):
            legals = legals_map[pos]
            if legals:
                fen = fast_board_to_fen(
                    sub_boards[pos], sub_is_w[pos], sub_rights[pos],
                    sub_ep[pos], sub_half[pos], (sub_plies[pos] // 2) + 1
                )
                tasks.append((g_idx, fen, legals))

        res_dict = self.pool.play_batch(tasks, elo=self.elo)

        out = torch.zeros(num_sf, dtype=torch.long, device=env.device)
        for pos, g_idx in enumerate(indices):
            if legals_map[pos]:
                if g_idx not in res_dict:
                    raise RuntimeError(f"[StockfishAgent Failure] Engine dropped move for active game {g_idx}!")
                out[pos] = res_dict[g_idx]
        return out

    def close(self):
        if self._owns_pool:
            self.pool.close()


def compute_wdl_masks(
    winners: torch.Tensor,
    agent_is_white: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    won = (agent_is_white & (winners == 1)) | ((~agent_is_white) & (winners == 2))
    lost = (agent_is_white & (winners == 2)) | ((~agent_is_white) & (winners == 1))
    drew = winners == 3
    return won, drew, lost


def step_chess_with_max_plies(
    env: GuardrailedTorchChess,
    actions: torch.Tensor,
    dones: torch.Tensor,
    winners: torch.Tensor,
    plies: torch.Tensor,
    max_plies: int,
    legal_mask: torch.Tensor | None = None,
    adjudicate_cp: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    active = ~dones
    dones, winners = env.step(actions, dones, winners, legal_mask=legal_mask)
    plies = plies + active.long()
    over = (plies >= max_plies) & (~dones)
    if over.any():
        dones = dones | over
        if adjudicate_cp is None:
            winners = torch.where(over, torch.tensor(3, dtype=torch.int8, device=env.device), winners)
        else:
            wm, bm = env.get_material()
            diff = wm - bm
            winners = torch.where(over & (diff >= adjudicate_cp), torch.tensor(1, dtype=torch.int8, device=env.device), winners)
            winners = torch.where(over & (diff <= -adjudicate_cp), torch.tensor(2, dtype=torch.int8, device=env.device), winners)
            winners = torch.where(over & (diff.abs() < adjudicate_cp), torch.tensor(3, dtype=torch.int8, device=env.device), winners)
    return dones, winners, plies


def stagger_reset(
    env: GuardrailedTorchChess,
    reset_mask: torch.Tensor,
    plies: torch.Tensor,
    max_rand_plies: int = 4,
    keep_start_prob: float = 0.10,
):
    if not reset_mask.any():
        return
    env.reset(mask=reset_mask)
    plies[reset_mask] = 0
    if max_rand_plies <= 0:
        return

    B, device = env.B, env.device
    raw_rand = torch.randint(1, max_rand_plies + 1, (B,), device=device)
    keep_start = torch.rand(B, device=device) < keep_start_prob
    target_plies = torch.where(reset_mask, torch.where(keep_start, 0, raw_rand), 0)

    winners_buf = torch.zeros(B, dtype=torch.int8, device=device)
    for step_idx in range(max_rand_plies):
        need = reset_mask & (target_plies > step_idx)
        if not need.any():
            break
        lm = env.compute_legal_masks()
        has_legals = (lm > -1e8).any(dim=-1)
        still_alive = need & has_legals
        if not still_alive.any():
            break
        actions = torch.zeros(B, dtype=torch.long, device=device)
        actions[still_alive] = gpu_random_bot_action(lm[still_alive])
        dones_out, _ = env.step(actions, ~still_alive, winners_buf, legal_mask=lm)
        plies[still_alive] += 1
        target_plies = torch.where(dones_out & still_alive, 0, target_plies)


def audit_legals0_rate(
    boards: torch.Tensor,
    is_white: torch.Tensor,
    targets: torch.Tensor,
    rights: torch.Tensor,
    device: str | torch.device,
) -> float:
    N = targets.shape[0]
    chunk = min(25000, N)
    env = GuardrailedTorchChess(chunk, device=device)
    total_hits = 0

    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        m = end - start
        if m != env.B:
            env = GuardrailedTorchChess(m, device=device)
        env.boards[:] = boards[start:end].to(device)
        env.players[:] = torch.where(is_white[start:end].to(device), 0, 1).to(torch.int8)
        env.castling_rights[:] = rights[start:end].to(device)
        env.en_passant_sq[:] = -1
        lm = env.compute_legal_masks()
        first_legal = (lm > -1e8).float().argmax(dim=-1)
        total_hits += int((first_legal == targets[start:end].to(device)).sum().item())

    return 100.0 * total_hits / max(1, N)