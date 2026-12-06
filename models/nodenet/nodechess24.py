# ==========================================
# nodechess24.py
# 4096-Wide Split-Weight GPU Hyperparameter Sweep
# Medoid/Trimmed-Mean Anti-Golden-Ticket Stability & HP-Invariant FVU Loss
# ==========================================

import argparse
import glob
import math
import os
import re
import shutil
import time

import torch
import torch._inductor.config as inductor_config
import torch.nn as nn
import torch.nn.functional as F

from models.chess_bot import (
    FastStockfishEvalPool,
    PattBotSparringPartner,
    fast_board_to_fen,
)

inductor_config.disable_cpp_codegen = True
PLY_STEP_COUNTER = 0

# ==========================================
# 0. SPECTRAL GABOR FILTER & GEOMETRIC HARMONICS
# ==========================================
_CIRC_CACHE = {}

def make_circulant_matrix(dim: int, center_offset=1.0, sigma_val=0.5, device="cuda", dtype=torch.float32):
    k_sz = min(31, dim if dim % 2 == 1 else dim - 1)
    if k_sz < 3:
        return torch.eye(dim, device=device, dtype=dtype)
    half_k = k_sz // 2
    t = torch.arange(-half_k, half_k + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (t * max(sigma_val * math.pi, 1e-4)) ** 2) * torch.cos(center_offset * math.pi * t)
    kernel = (kernel / (torch.norm(kernel, p=2) + 1e-8)).view(1, 1, k_sz)
    eye = torch.eye(dim, device=device, dtype=dtype).unsqueeze(1)
    return F.conv1d(F.pad(eye, (half_k, half_k), mode='circular'), kernel).squeeze(1)

def apply_spectral_filter(noise: torch.Tensor, center_offset=1.0, sigma_val=0.5) -> torch.Tensor:
    dim = noise.shape[-1]
    if dim < 3:
        return noise
    key = (dim, round(float(center_offset), 4), round(float(sigma_val), 4), str(noise.device), noise.dtype)
    if key not in _CIRC_CACHE:
        _CIRC_CACHE[key] = make_circulant_matrix(dim, center_offset, sigma_val, noise.device, noise.dtype)
    return torch.matmul(noise, _CIRC_CACHE[key])

def buntanh(x, slope, bound):
    return torch.tanh(x - torch.tanh(x) * slope) * bound

def compute_batched_chessboard_affinity(sigmas: torch.Tensor, device="cuda"):
    r = torch.arange(8, device=device).unsqueeze(1).expand(8, 8).reshape(64)
    c = torch.arange(8, device=device).unsqueeze(0).expand(8, 8).reshape(64)
    coords = torch.stack([r, c], dim=-1).float()
    dist = torch.cdist(coords, coords, p=2).unsqueeze(0)
    affinity = torch.exp(-dist / sigmas.view(-1, 1, 1).clamp(min=1e-3))
    return affinity.masked_fill(torch.eye(64, device=device, dtype=torch.bool).unsqueeze(0), 0.0)

def compute_geometric_motor_basis(dim=64, device="cuda"):
    r = torch.arange(8, device=device).float() - 3.5
    c = torch.arange(8, device=device).float() - 3.5
    grid_r, grid_c = torch.meshgrid(r, c, indexing='ij')
    coords = torch.stack([grid_r.flatten(), grid_c.flatten()], dim=-1)
    features = [
        coords[:, 0:1] / 3.5, coords[:, 1:2] / 3.5,
        coords.norm(p=2, dim=-1, keepdim=True) / 4.95,
        coords.abs() / 3.5,
        (coords[:, 0:1] + coords[:, 1:2]) / 7.0,
        (coords[:, 0:1] - coords[:, 1:2]) / 7.0,
    ]
    for freq in [1.0, 2.0, 3.0]:
        features.append(torch.cos(coords * math.pi * freq / 4.0))
        features.append(torch.sin(coords * math.pi * freq / 4.0))
    harmonics = torch.cat(features, dim=-1)
    g = torch.Generator(device=device).manual_seed(42)
    proj = torch.randn(harmonics.shape[1], dim, generator=g, device=device)
    return F.normalize(torch.matmul(harmonics, proj), p=2, dim=0)

def batched_newtonschulz5(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) + eps)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    for _ in range(steps):
        A = torch.matmul(X, X.transpose(-2, -1))
        X = a * X + torch.matmul(b * A + c * torch.matmul(A, A), X)
    return (X.transpose(-2, -1) if transposed else X).type_as(G)

def project_to_sphere_tangent(G, W, dim=-2):
    dot_prod = (G * W).sum(dim=dim, keepdim=True)
    w_norm_sq = (W * W).sum(dim=dim, keepdim=True) + 1e-8
    return G - (dot_prod / w_norm_sq) * W

def _copy_pool(pool_list, src_list, mask):
    if not mask.any():
        return
    for dst, src in zip(pool_list, src_list):
        if dst.dim() == 3:
            dst[:, mask, :] = src[:, mask, :]
        else:
            dst[:, mask] = src[:, mask]

# ==========================================
# 1. CUDA FIDE CHESS SIMULATOR
# ==========================================
class GuardrailedTorchChess:
    def __init__(self, batch_size, device="cuda", halfmove_limit=100):
        self.B, self.device, self.halfmove_limit, self.max_history_len = batch_size, device, halfmove_limit, 128
        self.boards = torch.zeros((batch_size, 8, 8), dtype=torch.int8, device=device)
        self.players = torch.zeros(batch_size, dtype=torch.int8, device=device)
        self.piece_vals = torch.tensor([0, 100, 320, 330, 500, 900, 20000, 100, 320, 330, 500, 900, 20000], dtype=torch.float32, device=device)
        self.castling_rights = torch.ones((batch_size, 4), dtype=torch.bool, device=device)
        self.en_passant_sq = torch.full((batch_size,), -1, dtype=torch.int8, device=device)
        self.halfmove_clock = torch.zeros(batch_size, dtype=torch.int16, device=device)
        self.history_len = torch.zeros(batch_size, dtype=torch.int16, device=device)
        self.history_hashes = torch.zeros((batch_size, 128), dtype=torch.int64, device=device)
        self.pseudo_mask = torch.full((batch_size, 4096), -1e9, device=device)
        self.legal_mask = torch.full((batch_size, 4096), -1e9, device=device)
        self.sq_range = torch.arange(64, device=device).unsqueeze(0)

        dirs = torch.tensor([[1,0], [-1,0], [0,1], [0,-1], [1,1], [1,-1], [-1,1], [-1,-1]], dtype=torch.long, device=device)
        self._r_dr, self._r_dc = dirs[:, 0].view(1, 8, 1), dirs[:, 1].view(1, 8, 1)
        self._r_st = torch.arange(1, 8, dtype=torch.long, device=device).view(1, 1, 7)
        self._k_d = torch.tensor([[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]], dtype=torch.long, device=device)
        self._kg_d = torch.tensor([[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]], dtype=torch.long, device=device)

        g = torch.Generator(device=device).manual_seed(42)
        self.zobrist_pieces = torch.randint(-2**62, 2**62, (64, 13), generator=g, dtype=torch.int64, device=device)
        self.zobrist_turn = torch.randint(-2**62, 2**62, (1,), generator=g, dtype=torch.int64, device=device)
        self.reset()

    def compute_hash(self, boards, players):
        flat = boards.view(boards.shape[0], 64).long().clamp(0, 12)
        return self.zobrist_pieces[self.sq_range.expand(boards.shape[0], -1), flat].sum(dim=-1) + self.zobrist_turn * players.to(torch.int64)

    def reset(self, mask=None):
        idx = torch.nonzero(mask if mask is not None else torch.ones(self.B, dtype=torch.bool, device=self.device)).squeeze(-1)
        if idx.numel() == 0:
            return
        self.boards[idx] = torch.tensor([
            [4,2,3,5,6,3,2,4], [1,1,1,1,1,1,1,1], [0,0,0,0,0,0,0,0], [0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,0], [0,0,0,0,0,0,0,0], [7,7,7,7,7,7,7,7], [10,8,9,11,12,9,8,10]
        ], dtype=torch.int8, device=self.device)
        self.players[idx], self.castling_rights[idx], self.en_passant_sq[idx], self.halfmove_clock[idx], self.history_len[idx] = 0, True, -1, 0, 1
        self.history_hashes[idx, 0] = self.compute_hash(self.boards[idx], self.players[idx])
        self.history_hashes[idx, 1:] = 0

    def get_material(self):
        flat = self.boards.view(self.B, 64).long().clamp(0, 12)
        vals = self.piece_vals[flat]
        return (vals * ((flat >= 1) & (flat <= 5)).float()).sum(dim=-1), (vals * ((flat >= 7) & (flat <= 11)).float()).sum(dim=-1)

    def is_insufficient_material(self):
        flat = self.boards.view(self.B, 64).long()
        p_maj = ((flat == 1) | (flat == 7) | (flat == 4) | (flat == 10) | (flat == 5) | (flat == 11)).sum(dim=-1)
        wm, bm = ((flat == 2) | (flat == 3)).sum(dim=-1), ((flat == 8) | (flat == 9)).sum(dim=-1)
        return (p_maj == 0) & ((wm == 0) & (bm == 0) | (((wm <= 1) & (bm == 0)) | ((bm <= 1) & (wm == 0))))

    def get_obs(self, agent_noise):
        flat = self.boards.view(self.B, 64).float()
        is_w = (self.players == 0).unsqueeze(1)
        p_val = torch.where((flat >= 1) & (flat <= 6), flat, torch.where((flat >= 7) & (flat <= 12), flat - 6, 0.0))
        is_own = torch.where(is_w, (flat >= 1) & (flat <= 6), (flat >= 7) & (flat <= 12))
        is_opp = torch.where(is_w, (flat >= 7) & (flat <= 12), (flat >= 1) & (flat <= 6))
        board_signal = torch.where(is_own, p_val / 6.0, torch.where(is_opp, -p_val / 6.0, 0.0))
        n_sig = agent_noise.unsqueeze(1)
        s_nse = apply_spectral_filter(torch.randn_like(board_signal), 1.0, 0.5)
        return board_signal * torch.clamp(1.0 - n_sig, min=0.05, max=1.0) + s_nse * n_sig, agent_noise

    def _is_square_attacked(self, target_sq, attacking_player, boards):
        B = boards.shape[0]
        flat = boards.view(B, 64)
        target_sq = torch.full((B,), target_sq, dtype=torch.long, device=self.device) if not isinstance(target_sq, torch.Tensor) else (target_sq.expand(B) if target_sq.dim() == 0 else target_sq)
        attacking_player = torch.full((B,), attacking_player, dtype=torch.int8, device=self.device) if not isinstance(attacking_player, torch.Tensor) else (attacking_player.expand(B) if attacking_player.dim() == 0 else attacking_player)

        rt, ct = target_sq // 8, target_sq % 8
        is_w = (attacking_player == 0).view(B, 1)
        off = torch.where(is_w, 0, 6).to(torch.int8)

        pr = torch.where(is_w, rt.view(-1, 1) - 1, rt.view(-1, 1) + 1)
        pc = ct.view(-1, 1) + torch.tensor([[-1, 1]], device=self.device)
        p_att = ((pr >= 0) & (pr < 8) & (pc >= 0) & (pc < 8) & (flat.gather(1, (pr.clamp(0, 7) * 8 + pc.clamp(0, 7)).long()) == 1 + off)).any(dim=1)

        def step_att(deltas, p_val):
            dr, dc = rt.view(-1, 1) + deltas[:, 0].view(1, 8), ct.view(-1, 1) + deltas[:, 1].view(1, 8)
            return ((dr >= 0) & (dr < 8) & (dc >= 0) & (dc < 8) & (flat.gather(1, (dr.clamp(0, 7) * 8 + dc.clamp(0, 7)).long()) == p_val)).any(dim=1)

        sr, sc = rt.view(-1, 1, 1) + self._r_dr * self._r_st, ct.view(-1, 1, 1) + self._r_dc * self._r_st
        p_sl = flat.gather(1, (sr.clamp(0, 7) * 8 + sc.clamp(0, 7)).long().view(B, 56)).view(B, 8, 7)
        occ = (sr >= 0) & (sr < 8) & (sc >= 0) & (sc < 8) & (p_sl > 0)
        fb = (torch.cumsum(occ.to(torch.int32), dim=2) == 1) & occ
        threat = torch.cat([
            (p_sl[:, :4, :] == 5 + off.unsqueeze(2)) | (p_sl[:, :4, :] == 4 + off.unsqueeze(2)),
            (p_sl[:, 4:, :] == 5 + off.unsqueeze(2)) | (p_sl[:, 4:, :] == 3 + off.unsqueeze(2)),
        ], dim=1)
        return p_att | step_att(self._k_d, 2 + off) | step_att(self._kg_d, 6 + off) | (fb & threat).any(dim=2).any(dim=1)

    def is_in_check(self, player, boards=None):
        b = self.boards if boards is None else boards
        p_t = player if isinstance(player, torch.Tensor) else torch.full((b.shape[0],), player, device=self.device)
        k_val = torch.where(p_t == 0, 6, 12).to(torch.int8).unsqueeze(1)
        return self._is_square_attacked((b.view(b.shape[0], 64) == k_val).max(dim=1).indices, 1 - p_t, b)

    def compute_pseudo_legal_masks(self):
        self.pseudo_mask.fill_(-1e9)
        sq_f = torch.arange(64, device=self.device)
        rf, cf = sq_f // 8, sq_f % 8
        pieces = self.boards.view(self.B, 64)
        is_w = (self.players == 0).unsqueeze(1)
        b_idx, f_idx = torch.nonzero(torch.where(is_w, (pieces >= 1) & (pieces <= 6), (pieces >= 7) & (pieces <= 12)), as_tuple=True)
        if b_idx.numel() == 0:
            return self.pseudo_mask

        pt = torch.where(pieces[b_idx, f_idx] <= 6, pieces[b_idx, f_idx], pieces[b_idx, f_idx] - 6)
        is_pw, r_f, c_f = is_w.squeeze(1)[b_idx], rf[f_idx], cf[f_idx]

        r1 = torch.where(is_pw, r_f + 1, r_f - 1)
        d1 = (r1 * 8 + c_f).clamp(0, 63)
        pf1 = (pt == 1) & (r1 >= 0) & (r1 < 8) & (pieces[b_idx, d1] == 0)
        self.pseudo_mask[b_idx[pf1], f_idx[pf1] * 64 + d1[pf1]] = 0.0

        r2 = torch.where(is_pw, r_f + 2, r_f - 2)
        d2 = (r2 * 8 + c_f).clamp(0, 63)
        pf2 = (pt == 1) & torch.where(is_pw, r_f == 1, r_f == 6) & (pieces[b_idx, d1] == 0) & (pieces[b_idx, d2] == 0)
        self.pseudo_mask[b_idx[pf2], f_idx[pf2] * 64 + d2[pf2]] = 0.0

        for dc in [-1, 1]:
            ct = c_f + dc
            dc_sq = (r1 * 8 + ct).clamp(0, 63)
            d_p = pieces[b_idx, dc_sq]
            enemy = torch.where(is_pw, (d_p >= 7) & (d_p <= 12), (d_p >= 1) & (d_p <= 6))
            pc = (pt == 1) & (r1 >= 0) & (r1 < 8) & (ct >= 0) & (ct < 8) & (enemy | ((self.en_passant_sq[b_idx] == dc_sq) & (self.en_passant_sq[b_idx] >= 0)))
            self.pseudo_mask[b_idx[pc], f_idx[pc] * 64 + dc_sq[pc]] = 0.0

        for deltas, piece_target in [(self._k_d, 2), (self._kg_d, 6)]:
            dr, dc = r_f.view(-1, 1) + deltas[:, 0].view(1, 8), c_f.view(-1, 1) + deltas[:, 1].view(1, 8)
            to_sq = (dr.clamp(0, 7) * 8 + dc.clamp(0, 7)).long()
            b_exp, f_exp = b_idx.view(-1, 1).expand_as(to_sq), f_idx.view(-1, 1).expand_as(to_sq)
            dp = pieces[b_exp, to_sq]
            own = torch.where(is_pw.view(-1, 1), (dp >= 1) & (dp <= 6), (dp >= 7) & (dp <= 12))
            val = (pt.view(-1, 1) == piece_target) & (dr >= 0) & (dr < 8) & (dc >= 0) & (dc < 8) & (~own)
            self.pseudo_mask[b_exp[val], f_exp[val] * 64 + to_sq[val]] = 0.0

        wc, bc = self.is_in_check(0), self.is_in_check(1)
        f1, d1, f8, d8 = [self._is_square_attacked(sq, p, self.boards) for sq, p in [(5,1), (3,1), (61,0), (59,0)]]
        for cnd, act in [
            ((self.players == 0) & self.castling_rights[:, 0] & (pieces[:, 5:7] == 0).all(1) & (~wc) & (~f1), 4 * 64 + 6),
            ((self.players == 0) & self.castling_rights[:, 1] & (pieces[:, 1:4] == 0).all(1) & (~wc) & (~d1), 4 * 64 + 2),
            ((self.players == 1) & self.castling_rights[:, 2] & (pieces[:, 61:63] == 0).all(1) & (~bc) & (~f8), 60 * 64 + 62),
            ((self.players == 1) & self.castling_rights[:, 3] & (pieces[:, 57:60] == 0).all(1) & (~bc) & (~d8), 60 * 64 + 58),
        ]:
            self.pseudo_mask[cnd, act] = 0.0

        sr, sc = r_f.view(-1, 1, 1) + self._r_dr * self._r_st, c_f.view(-1, 1, 1) + self._r_dc * self._r_st
        in_b = (sr >= 0) & (sr < 8) & (sc >= 0) & (sc < 8)
        to_sq = (sr.clamp(0, 7) * 8 + sc.clamp(0, 7)).long()
        b_exp, f_exp = b_idx.view(-1, 1, 1).expand_as(to_sq), f_idx.view(-1, 1, 1).expand_as(to_sq)
        dp = pieces[b_exp, to_sq]
        d_own = torch.where(is_pw.view(-1, 1, 1), (dp >= 1) & (dp <= 6), (dp >= 7) & (dp <= 12))
        d_val = torch.zeros(b_idx.shape[0], 8, 1, dtype=torch.bool, device=self.device)
        d_val[:, :4, 0], d_val[:, 4:, 0] = ((pt == 4) | (pt == 5)).unsqueeze(1), ((pt == 3) | (pt == 5)).unsqueeze(1)
        can_reach = in_b & (torch.cumsum(F.pad((in_b & (dp > 0))[:, :, :-1], (1, 0), value=0).to(torch.int32), dim=2) == 0) & d_val & (~d_own)
        self.pseudo_mask[b_exp[can_reach], f_exp[can_reach] * 64 + to_sq[can_reach]] = 0.0
        return self.pseudo_mask

    def compute_legal_masks(self):
        p_mask = self.compute_pseudo_legal_masks()
        self.legal_mask.fill_(-1e9)
        b_idx, act_idx = torch.nonzero(p_mask > -1e8, as_tuple=True)
        if b_idx.numel() == 0:
            return self.legal_mask

        from_sqs, to_sqs, turn = act_idx // 64, act_idx % 64, self.players[b_idx]
        N = b_idx.shape[0]
        sub = self.boards[b_idx].view(N, 64)
        moving = sub[torch.arange(N, device=self.device), from_sqs]

        is_ep = ((moving == 1) | (moving == 7)) & (to_sqs == self.en_passant_sq[b_idx]) & (self.en_passant_sq[b_idx] >= 0)
        if is_ep.any():
            ep_i = torch.nonzero(is_ep).squeeze(-1)
            sub[ep_i, torch.where(turn[ep_i] == 0, to_sqs[ep_i] - 8, to_sqs[ep_i] + 8)] = 0

        sub[torch.arange(N, device=self.device), to_sqs] = moving
        sub[torch.arange(N, device=self.device), from_sqs] = 0
        p_k_sqs = (self.boards.view(self.B, 64) == torch.where(self.players == 0, 6, 12).to(torch.int8).unsqueeze(1)).max(dim=1).indices
        k_sqs = torch.where((moving == 6) | (moving == 12), to_sqs, p_k_sqs[b_idx])
        valid = ~self._is_square_attacked(k_sqs, 1 - turn, sub.view(N, 8, 8))
        self.legal_mask[b_idx[valid], act_idx[valid]] = 0.0
        return self.legal_mask

    def step(self, action_indices, dones, winners, legal_mask=None):
        B_idx = torch.arange(self.B, device=self.device)
        from_sq, to_sq = action_indices // 64, action_indices % 64
        fr_r, fr_c, to_r, to_c = from_sq // 8, from_sq % 8, to_sq // 8, to_sq % 8
        piece, dest_piece, active = self.boards[B_idx, fr_r, fr_c], self.boards[B_idx, to_r, to_c], ~dones

        if legal_mask is not None:
            no_legal = active & (~(legal_mask > -1e8).any(dim=-1))
            if no_legal.any():
                w_loss, b_loss = no_legal & (self.players == 0) & self.is_in_check(0), no_legal & (self.players == 1) & self.is_in_check(1)
                stales = no_legal & ~(w_loss | b_loss)
                winners = torch.where(w_loss, torch.tensor(2, dtype=torch.int8, device=self.device), winners)
                winners = torch.where(b_loss, torch.tensor(1, dtype=torch.int8, device=self.device), winners)
                winners = torch.where(stales, torch.tensor(3, dtype=torch.int8, device=self.device), winners)
                dones = dones | w_loss | b_loss | stales
                active = active & (~dones)

        is_pawn = active & ((piece == 1) | (piece == 7))
        is_irrev = is_pawn | (active & (dest_piece != 0))
        is_ep = is_pawn & (to_sq == self.en_passant_sq) & (self.en_passant_sq >= 0)
        self.boards[B_idx[is_ep], torch.where(self.players == 0, to_r - 1, to_r + 1)[is_ep], to_c[is_ep]] = 0

        for cnd, r, f_c, t_c, p_val in [
            (active & (piece == 6) & (from_sq == 4) & (to_sq == 6), 0, 7, 5, 4),
            (active & (piece == 6) & (from_sq == 4) & (to_sq == 2), 0, 0, 3, 4),
            (active & (piece == 12) & (from_sq == 60) & (to_sq == 62), 7, 7, 5, 10),
            (active & (piece == 12) & (from_sq == 60) & (to_sq == 58), 7, 0, 3, 10),
        ]:
            self.boards[B_idx[cnd], r, f_c], self.boards[B_idx[cnd], r, t_c] = 0, p_val

        self.boards[B_idx[active], to_r[active], to_c[active]] = piece[active]
        self.boards[B_idx[active], fr_r[active], fr_c[active]] = 0
        self.boards[B_idx[active & (piece == 1) & (to_r == 7)], to_r[active & (piece == 1) & (to_r == 7)], to_c[active & (piece == 1) & (to_r == 7)]] = 5
        self.boards[B_idx[active & (piece == 7) & (to_r == 0)], to_r[active & (piece == 7) & (to_r == 0)], to_c[active & (piece == 7) & (to_r == 0)]] = 11

        for sq, rights_slice in [(4, slice(0, 2)), (7, 0), (0, 1), (60, slice(2, 4)), (63, 2), (56, 3)]:
            self.castling_rights[active & ((from_sq == sq) | (to_sq == sq)), rights_slice] = False

        self.en_passant_sq[active] = -1
        self.en_passant_sq[is_pawn & (fr_r == 1) & (to_r == 3)] = (from_sq[is_pawn & (fr_r == 1) & (to_r == 3)] + 8).to(torch.int8)
        self.en_passant_sq[is_pawn & (fr_r == 6) & (to_r == 4)] = (from_sq[is_pawn & (fr_r == 6) & (to_r == 4)] - 8).to(torch.int8)

        self.players[active] = 1 - self.players[active]
        self.halfmove_clock[active] += 1
        self.halfmove_clock[is_irrev] = 0
        self.history_len[is_irrev] = 0

        c_hashes = self.compute_hash(self.boards, self.players)
        act_i = torch.nonzero(active).squeeze(-1)
        if act_i.numel() > 0:
            c_lens = self.history_len[act_i].clamp(max=127).long()
            self.history_hashes[act_i, c_lens] = c_hashes[act_i]
            self.history_len[act_i] = (c_lens + 1).to(torch.int16)

        wm, bm = self.get_material()
        w_res = active & ((bm >= wm + 1200) | ((wm == 0) & (bm > 300)))
        b_res = active & ((wm >= bm + 1200) | ((bm == 0) & (wm > 300)))
        winners = torch.where(b_res, torch.tensor(1, dtype=torch.int8, device=self.device), winners)
        winners = torch.where(w_res, torch.tensor(2, dtype=torch.int8, device=self.device), winners)
        active = active & ~(w_res | b_res)

        rep = ((self.history_hashes == c_hashes.unsqueeze(1)) & (torch.arange(128, device=self.device).unsqueeze(0) < self.history_len.unsqueeze(1))).sum(dim=-1)
        lead = torch.where(self.players == 0, wm - bm, bm - wm)
        draws = active & (((rep >= 3) & (lead <= 150)) | (rep >= 5) | (self.halfmove_clock >= self.halfmove_limit) | self.is_insufficient_material())
        winners = torch.where(draws, torch.tensor(3, dtype=torch.int8, device=self.device), winners)
        return dones | w_res | b_res | draws, winners

def gpu_random_bot_action(legal_mask):
    return torch.argmax(legal_mask + torch.rand_like(legal_mask), dim=-1)

# ==========================================
# 2. 4K HYPERPARAMETER BANK
# ==========================================
HP_SPECS = [
    ("w1_slope",               0.00,   0.95,  "lin", math.sqrt(0.0) + 0.5),
    ("w1_bound",               1.00,   2.50,  "lin", math.sqrt(2.0 + math.sqrt(2.0))),
    ("w1_scale",               0.50,   1.25,  "lin", 0.80),
    ("rx_slope",               0.00,   0.95,  "lin", 0.50),
    ("rx_bound",               1.00,   2.50,  "lin", math.sqrt(2.0 + math.sqrt(2.0))),
    ("tx_slope",               0.00,   0.95,  "lin", 0.50),
    ("tx_bound",               0.80,   2.20,  "lin", 1.00),
    ("bus_w_scale",            0.50,   1.25,  "lin", 0.80),
    ("spatial_sigma",          1.00,   5.00,  "lin", 2.50),
    ("action_logit_scale",     1.50,   6.00,  "lin", 3.00),
    ("lp_alpha",               0.15,   0.75,  "lin", 0.45),
    ("gamma_coupling",         0.50,   4.00,  "lin", 2.00),
    ("a_variance",             0.01,   0.15,  "lin", 0.05),
    ("entropic_coef",          0.00,   0.03,  "lin", 0.01),
    ("state_blend",            0.10,   0.50,  "lin", 0.25),
    ("bus_blend",              0.15,   0.65,  "lin", 0.35),
    ("bus_sens_ratio",         0.25,   0.85,  "lin", 0.60),
    ("firing_thresh",          0.008,  0.08,  "lin", 0.05),
    ("settled_vel_thresh",     0.008,  0.040, "lin", 0.018),
    ("dirac_pulse_sigma",      0.10,   0.60,  "lin", 0.35),
    ("cooldown_steps",         2,      12,    "int", 8),
    ("coasting_vel_thresh",    0.012,  0.060, "lin", 0.025),
    ("poisson_tick_prob",      0.40,   1.00,  "lin", 0.75),
    ("v_latch",                0.010,  0.060, "lin", 0.025),
    ("commit_quorum",          0.45,   0.90,  "lin", 0.70),
    ("commit_margin_thresh",   0.05,   0.45,  "lin", 0.15),
    ("commit_action_patience", 1,      4,     "int", 2),
    ("dust_lr",                2e-4,   5e-3,  "log", 0.001),
    ("motor_dust_lr",          3e-3,   5e-2,  "log", 0.015),
    ("dust_sigma",             0.015,  0.080, "lin", 0.040),
    ("noise_cap",              0.010,  0.060, "lin", 0.030),
]

class HyperParamBank(nn.Module):
    def __init__(self, num_hps: int, seed: int = 2026, device="cuda"):
        super().__init__()
        self.num_hps, self.names = num_hps, [s[0] for s in HP_SPECS]
        g = torch.Generator(device=device).manual_seed(seed)
        for name, lo, hi, mode, default in HP_SPECS:
            u = torch.rand(num_hps, generator=g, device=device)
            if mode == "int":
                vals = torch.randint(int(lo), int(hi) + 1, (num_hps,), generator=g, device=device, dtype=torch.long)
                vals[0] = int(default)
            elif mode == "log":
                vals = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
                vals[0] = float(default)
            else:
                vals = lo + u * (hi - lo)
                vals[0] = float(default)
            self.register_buffer(name, vals)

    def get_dict(self, hp_idx: int):
        return {n: (int(v) if isinstance(v, int) else round(float(v), 5)) for n in self.names for v in [getattr(self, n)[hp_idx].item()]}

    def format_short(self, hp_idx: int):
        keys = ["w1_slope", "tx_bound", "firing_thresh", "w1_scale", "gamma_coupling", "dust_lr", "motor_dust_lr", "commit_quorum", "v_latch"]
        return " ".join(f"{k}={getattr(self, k)[hp_idx].item():.4g}" for k in keys)

# ==========================================
# 3. INTRA-HP ALLOSTASIS & SOMATIC NOISE
# ==========================================
def resolve_fittest_agent_states(finished_mask, winners, is_selfplay, state_pool, states_w, states_b,
                                 agents_per_hp=8, agent_noise=None, agent_loss=None):
    if not finished_mask.any():
        return
    B, K = finished_mask.shape[0], agents_per_hp
    G = B // K
    sp_draw = finished_mask & is_selfplay & (winners == 3)
    w_surv = finished_mask & (((~is_selfplay) & (winners != 2)) | (is_selfplay & (winners == 1)))
    b_surv = finished_mask & (((~is_selfplay) & (winners != 1)) | (is_selfplay & (winners == 2)))
    _copy_pool(state_pool, states_w, w_surv)
    _copy_pool(state_pool, states_b, b_surv)
    if not sp_draw.any():
        return

    if sp_draw.float().mean().item() >= 0.85:
        draw_idx = torch.nonzero(sp_draw).squeeze(-1)
        perm = torch.randperm(draw_idx.numel(), device=finished_mask.device)[:max(1, int(draw_idx.numel() * 0.10))]
        sp_draw[draw_idx[perm]] = False
    if not sp_draw.any():
        return

    loss_2d = (agent_loss if agent_loss is not None else state_pool[2].mean(dim=0)).view(G, K)
    sp_draw_2d = sp_draw.view(G, K)
    alive_loss = torch.where(~sp_draw_2d, loss_2d, torch.full_like(loss_2d, 1e9))
    has_alive = (~sp_draw_2d).any(dim=1, keepdim=True)
    best_global = (torch.arange(G, device=finished_mask.device) * K + alive_loss.argmin(dim=1)).unsqueeze(1).expand(G, K)
    replace_mask = (sp_draw_2d & has_alive).reshape(B)
    if replace_mask.any():
        dead_idx = torch.nonzero(replace_mask).squeeze(-1)
        donors = best_global.reshape(B)[dead_idx]
        for pool in state_pool:
            if pool.dim() == 3:
                pool[:, dead_idx, :] = pool[:, donors, :].clone()
            else:
                pool[:, dead_idx] = pool[:, donors].clone()
        if agent_noise is not None:
            agent_noise[dead_idx] = agent_noise[donors].clone()

def update_agent_somatic_noise(agent_noise, finished_mask, winners, is_selfplay, agent_is_white,
                               hp_noise_caps, hp_ids, plies=None):
    valid_mask = finished_mask & ~(is_selfplay & (winners == 3))
    if not valid_mask.any():
        return
    idx = torch.nonzero(valid_mask).squeeze(-1)
    cap = hp_noise_caps[hp_ids[idx]]
    floor, step = cap * 0.10, cap * 0.08
    span = torch.clamp(cap - floor, min=1e-6)
    wins, is_bot, ag_w = winners[idx], ~is_selfplay[idx], agent_is_white[idx]
    p = plies[idx].float() if plies is not None else torch.full((idx.numel(),), 40.0, device=agent_noise.device)

    agent_won = (is_bot & ((ag_w & (wins == 1)) | ((~ag_w) & (wins == 2)))) | ((~is_bot) & ((wins == 1) | (wins == 2)))
    agent_lost = is_bot & ((ag_w & (wins == 2)) | ((~ag_w) & (wins == 1)))
    is_draw = is_bot & (wins == 3)

    delta = torch.zeros_like(p)
    if agent_won.any():
        delta[agent_won] = -step[agent_won] * (0.80 + 0.60 * torch.exp(-p[agent_won] / 30.0))
    if agent_lost.any():
        delta[agent_lost] = step[agent_lost] * (0.30 - 0.70 * torch.clamp((p[agent_lost] - 42.0) / 22.0, -1.0, 1.0))
    if is_draw.any():
        delta[is_draw] = torch.where(p[is_draw] >= 40.0, -step[is_draw] * 0.80, step[is_draw] * 0.20)

    curr = agent_noise[idx]
    scaled_delta = torch.where(delta > 0, delta * torch.clamp((cap - curr) / span, 0.02, 1.0), delta * torch.clamp((curr - floor) / span, 0.02, 1.0))
    agent_noise[idx] = torch.clamp(curr + scaled_delta, min=floor, max=cap)

# ==========================================
# 4. MEDOID / TRIMMED-MEAN STABILITY & INVARIANT FVU TRACKER
# ==========================================
class MultiBotStabilityTracker:
    def __init__(self, bot_names, num_hps, agents_per_hp, ema_alpha=0.05, window_len=16,
                 var_penalty=1.0, min_games_per_agent=8, device="cuda"):
        self.bot_names, self.num_bots = list(bot_names), len(bot_names)
        self.G, self.K = num_hps, agents_per_hp
        self.alpha, self.window_len, self.var_penalty = ema_alpha, window_len, var_penalty
        self.min_games_per_agent, self.device = min_games_per_agent, device

        shape = (self.num_bots, self.G, self.K)
        self.ema_w = torch.zeros(shape, device=device)
        self.ema_d = torch.zeros(shape, device=device)
        self.ema_l = torch.zeros(shape, device=device)
        self.ema_s = torch.zeros(shape, device=device)
        self.ema_plies = torch.zeros(shape, device=device)
        self.emv_s = torch.zeros(shape, device=device)
        self.games = torch.zeros(shape, dtype=torch.long, device=device)

        self.score_hist = torch.zeros((self.num_bots, self.G, window_len), device=device)
        self.hist_ptr = torch.zeros((self.num_bots, self.G), dtype=torch.long, device=device)
        self.hist_cnt = torch.zeros((self.num_bots, self.G), dtype=torch.long, device=device)

        self.ema_fvu = torch.ones((self.G, self.K), device=device)
        self.fvu_games = torch.zeros((self.G, self.K), dtype=torch.long, device=device)

    def _trimmed_slice(self):
        q = self.K // 4 if self.K >= 4 else 0
        return slice(q, self.K - q)

    def record_fvu(self, agent_idx: torch.Tensor, fvu_vals: torch.Tensor):
        if agent_idx.numel() == 0:
            return
        g_idx, k_idx = agent_idx // self.K, agent_idx % self.K
        cnt = self.fvu_games[g_idx, k_idx]
        eff_a = torch.where(cnt == 0, torch.ones_like(fvu_vals), torch.full_like(fvu_vals, self.alpha))
        self.ema_fvu[g_idx, k_idx] = (1.0 - eff_a) * self.ema_fvu[g_idx, k_idx] + eff_a * fvu_vals
        self.fvu_games[g_idx, k_idx] = cnt + 1

    def record_games(self, bot_id: int, agent_idx: torch.Tensor, won: torch.Tensor, drew: torch.Tensor, lost: torch.Tensor, plies: torch.Tensor):
        if agent_idx.numel() == 0:
            return
        g_idx, k_idx = agent_idx // self.K, agent_idx % self.K
        w_f, d_f, l_f, p_f = won.float(), drew.float(), lost.float(), plies.float()
        s_f = w_f + 0.5 * d_f

        prev_cnt = self.games[bot_id, g_idx, k_idx]
        eff_a = torch.where(prev_cnt == 0, torch.ones_like(w_f), torch.full_like(w_f, self.alpha))
        old_s = self.ema_s[bot_id, g_idx, k_idx]
        new_s = (1.0 - eff_a) * old_s + eff_a * s_f
        diff_s = s_f - old_s

        self.ema_w[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_w[bot_id, g_idx, k_idx] + eff_a * w_f
        self.ema_d[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_d[bot_id, g_idx, k_idx] + eff_a * d_f
        self.ema_l[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_l[bot_id, g_idx, k_idx] + eff_a * l_f
        self.ema_s[bot_id, g_idx, k_idx] = new_s
        self.ema_plies[bot_id, g_idx, k_idx] = (1.0 - eff_a) * self.ema_plies[bot_id, g_idx, k_idx] + eff_a * p_f
        self.emv_s[bot_id, g_idx, k_idx] = torch.where(
            prev_cnt == 0, torch.zeros_like(s_f),
            (1.0 - self.alpha) * (self.emv_s[bot_id, g_idx, k_idx] + self.alpha * diff_s * diff_s)
        )
        self.games[bot_id, g_idx, k_idx] = prev_cnt + 1

        # Push trimmed-mean score snapshot strictly after all K agents have played
        unique_g = torch.unique(g_idx)
        ready_g = unique_g[(self.games[bot_id, unique_g, :] > 0).all(dim=-1)]
        if ready_g.numel() > 0:
            mid = self._trimmed_slice()
            trim_s = torch.sort(self.ema_s[bot_id, ready_g, :], dim=-1).values[:, mid].mean(dim=-1)
            ptrs = self.hist_ptr[bot_id, ready_g] % self.window_len
            self.score_hist[bot_id, ready_g, ptrs] = trim_s
            self.hist_ptr[bot_id, ready_g] += 1
            self.hist_cnt[bot_id, ready_g] = torch.clamp(self.hist_cnt[bot_id, ready_g] + 1, max=self.window_len)

    def _compute_bot_metrics(self, bot_id: int):
        played = self.games[bot_id] > 0
        played_f = played.float()
        cnt_agents = played_f.sum(dim=-1).clamp(min=1.0)
        mature = (self.games[bot_id] >= self.min_games_per_agent).all(dim=-1)

        mid = self._trimmed_slice()
        vals_s, order = torch.sort(self.ema_s[bot_id], dim=-1)
        trim_s = vals_s[:, mid].mean(dim=-1)
        trim_w = self.ema_w[bot_id].gather(1, order[:, mid]).mean(dim=-1)
        trim_d = self.ema_d[bot_id].gather(1, order[:, mid]).mean(dim=-1)
        trim_l = self.ema_l[bot_id].gather(1, order[:, mid]).mean(dim=-1)
        trim_plies = torch.sort(self.ema_plies[bot_id], dim=-1).values[:, mid].mean(dim=-1)

        # 2D Medoid over (ScoreEMA, PliesEMA/100) kills single-agent outliers
        feats = torch.stack([self.ema_s[bot_id], self.ema_plies[bot_id] / 100.0], dim=-1)
        medoid_k = torch.cdist(feats, feats, p=2).sum(dim=-1).argmin(dim=-1)
        med_s = self.ema_s[bot_id].gather(1, medoid_k.unsqueeze(1)).squeeze(1)
        med_w = self.ema_w[bot_id].gather(1, medoid_k.unsqueeze(1)).squeeze(1)
        med_plies = self.ema_plies[bot_id].gather(1, medoid_k.unsqueeze(1)).squeeze(1)

        robust_s = 0.5 * trim_s + 0.5 * med_s
        robust_w = 0.5 * trim_w + 0.5 * med_w
        robust_plies = 0.5 * trim_plies + 0.5 * med_plies

        mean_s = (self.ema_s[bot_id] * played_f).sum(dim=-1) / cnt_agents
        agent_std_s = torch.sqrt((((self.ema_s[bot_id] - mean_s.unsqueeze(-1)) * played_f) ** 2).sum(dim=-1) / cnt_agents + 1e-8) * (played_f.sum(dim=-1) > 0).float()

        cnt_hist = self.hist_cnt[bot_id]
        mask_h = (torch.arange(self.window_len, device=self.device).unsqueeze(0) < cnt_hist.unsqueeze(1)).float()
        denom_h = cnt_hist.clamp(min=1).float()
        s_mean_h = (self.score_hist[bot_id] * mask_h).sum(dim=-1) / denom_h
        temp_var_s = (((self.score_hist[bot_id] - s_mean_h.unsqueeze(1)) ** 2) * mask_h).sum(dim=-1) / denom_h
        emv_s_mean = (self.emv_s[bot_id] * played_f).sum(dim=-1) / cnt_agents
        temp_std_s = torch.sqrt(0.5 * temp_var_s + 0.5 * emv_s_mean + 1e-8) * (played_f.sum(dim=-1) > 0).float()

        cv_s = (temp_std_s + agent_std_s) / (robust_s + 0.05)
        stab_s = robust_s / (1.0 + self.var_penalty * cv_s)
        stab_w = robust_w / (1.0 + self.var_penalty * (temp_std_s + agent_std_s) / (robust_w + 0.05))
        raw_rank = stab_w * 100.0 + stab_s * 10.0 + 0.01 * robust_plies

        return {
            'trim_w': trim_w, 'trim_d': trim_d, 'trim_l': trim_l,
            'robust_s': robust_s, 'robust_plies': robust_plies,
            'temp_std_s': temp_std_s, 'agent_std_s': agent_std_s,
            'stab_s': stab_s, 'raw_rank': raw_rank,
            'rank': torch.where(mature, raw_rank, torch.full_like(raw_rank, -1.0)),
            'mature': mature, 'medoid_k': medoid_k,
        }

    def get_robust_fvu(self):
        mid = self._trimmed_slice()
        return torch.sort(self.ema_fvu, dim=-1).values[:, mid].mean(dim=-1)

    def get_overall_best_hp(self):
        agg_rank = torch.zeros(self.G, device=self.device)
        agg_score = torch.zeros(self.G, device=self.device)
        agg_std = torch.zeros(self.G, device=self.device)
        agg_plies = torch.zeros(self.G, device=self.device)
        active_bots = 0

        for b_id in range(self.num_bots):
            m = self._compute_bot_metrics(b_id)
            if m['mature'].any():
                active_bots += 1
                agg_rank += torch.where(m['mature'], m['raw_rank'], torch.zeros_like(m['raw_rank']))
                agg_score += m['robust_s']
                agg_std += 0.5 * (m['temp_std_s'] + m['agent_std_s'])
                agg_plies += m['robust_plies']

        if active_bots == 0:
            return 0, None
        return int(agg_rank.argmax().item()), {
            'agg_rank': agg_rank / active_bots, 'agg_score': agg_score / active_bots,
            'agg_std': agg_std / active_bots, 'agg_plies': agg_plies / active_bots,
        }

    def print_leaderboard(self, hp_bank: HyperParamBank, print_full_best=False):
        print(f"  --- Per-Bot Robust HPs (Medoid + Mid-Half Trimmed Mean | MinGames/Agent: {self.min_games_per_agent}) ---")
        fvu_g = self.get_robust_fvu()
        for b_id, name in enumerate(self.bot_names):
            m = self._compute_bot_metrics(b_id)
            if not m['mature'].any():
                min_per_hp = self.games[b_id].min(dim=-1).values.max().item()
                print(f"  [{name:<11}] [Warming up: max {int(min_per_hp)}/{self.min_games_per_agent} min-games/agent]")
                continue
            g = int(m['rank'].argmax().item())
            print(
                f"  [{name:<11}] Best HP#{g:03d} | Trim W/D/L: {m['trim_w'][g]*100:5.1f}%/{m['trim_d'][g]*100:4.1f}%/{m['trim_l'][g]*100:5.1f}% | "
                f"RobS: {m['robust_s'][g]*100:5.1f}% | StdS(T/A): {m['temp_std_s'][g]:.3f}/{m['agent_std_s'][g]:.3f} | "
                f"Plies: {m['robust_plies'][g]:4.1f} | FVU: {fvu_g[g]:.3f} | {hp_bank.format_short(g)}"
            )

        best_hp, ov = self.get_overall_best_hp()
        if ov is not None:
            top3 = torch.topk(ov['agg_rank'], k=min(3, self.G)).indices.tolist()
            top3_str = " | ".join(
                f"HP#{g:03d}(S:{ov['agg_score'][g]*100:4.1f}%,P:{ov['agg_plies'][g]:4.1f},Std:{ov['agg_std'][g]:.3f},FVU:{fvu_g[g]:.3f})"
                for g in top3
            )
            base_str = f"HP#000(S:{ov['agg_score'][0]*100:4.1f}%,P:{ov['agg_plies'][0]:4.1f},FVU:{fvu_g[0]:.3f})"
            print(f"  [OVERALL TOP3] {top3_str} || Base {base_str}")
            if print_full_best:
                print(f"  [BEST HP#{best_hp:03d} FULL CONFIG] {hp_bank.get_dict(best_hp)}")

# ==========================================
# 5. SPLIT-WEIGHT ASYNCHRONOUS STIGMERGIC SWARM
# ==========================================
class SplitNodeParams3(nn.Module):
    def __init__(self, batch_size, num_nodes, in_dim, out_dim, w_scales, device):
        super().__init__()
        self.B, self.N, self.D = batch_size, num_nodes, in_dim
        eye_part = torch.eye(in_dim, device=device).view(1, 1, in_dim, in_dim).expand(batch_size, num_nodes, -1, -1) * w_scales.view(batch_size, 1, 1, 1)
        self.weight = nn.Parameter(torch.cat([eye_part, torch.randn(batch_size, num_nodes, in_dim, in_dim, device=device) * 0.01], dim=-1), requires_grad=False)
        self.normalize_weight(w_scales)

    def normalize_weight(self, w_scales, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            self.weight.data[sl, :, :, :self.D] = F.normalize(self.weight.data[sl, :, :, :self.D], p=2, dim=-2) * w_scales.view(-1, 1, 1, 1)

    def forward(self, x, agent_idx, slopes, bounds, act_jitter=None):
        PB = agent_idx.shape[0]
        K_rep = x.shape[1] // PB
        x_4d = x.view(self.N, K_rep, PB, self.D).permute(2, 0, 1, 3)
        raw = torch.matmul(x_4d, self.weight[agent_idx]).permute(1, 2, 0, 3).reshape(self.N, K_rep * PB, self.D * 2)
        if act_jitter is not None:
            raw = raw + act_jitter
        return buntanh(raw, slopes.view(1, PB, 1).repeat(1, K_rep, 1), bounds.view(1, PB, 1).repeat(1, K_rep, 1))

class SplitStigmergicFieldBus(nn.Module):
    def __init__(self, batch_size: int, num_nodes: int, dim: int, bus_w_scales: torch.Tensor, device="cuda"):
        super().__init__()
        self.B, self.N, self.D, self.device = batch_size, num_nodes, dim, device
        dft_norm = F.normalize(torch.fft.fft(torch.eye(dim, device=device)).real, p=2, dim=-1).view(1, 1, dim, dim).expand(batch_size, num_nodes, -1, -1)
        sc = bus_w_scales.view(batch_size, 1, 1, 1)
        self.w_rx = nn.Parameter(dft_norm * sc + torch.randn(batch_size, num_nodes, dim, dim, device=device) * 1e-3, requires_grad=False)
        self.w_tx = nn.Parameter(dft_norm * sc + torch.randn(batch_size, num_nodes, dim, dim, device=device) * 1e-3, requires_grad=False)
        self.normalize_weights(bus_w_scales)

    def normalize_weights(self, bus_w_scales, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            sc = bus_w_scales.view(-1, 1, 1, 1)
            self.w_rx.data[sl] = F.normalize(self.w_rx.data[sl], p=2, dim=-2) * sc
            self.w_tx.data[sl] = F.normalize(self.w_tx.data[sl], p=2, dim=-2) * sc

    def read(self, bus, agent_idx, rx_slopes, rx_bounds, rx_jitter=None):
        PB = agent_idx.shape[0]
        K_rep = bus.shape[0] // PB
        b_4d = bus.view(K_rep, PB, self.D).permute(1, 0, 2).unsqueeze(1)
        raw = torch.matmul(b_4d, self.w_rx[agent_idx]).permute(1, 2, 0, 3).reshape(self.N, K_rep * PB, self.D)
        if rx_jitter is not None:
            raw = raw + rx_jitter
        return buntanh(raw, rx_slopes.view(1, PB, 1).repeat(1, K_rep, 1), rx_bounds.view(1, PB, 1).repeat(1, K_rep, 1))

    def emit(self, state, agent_idx, tx_slopes, tx_bounds, tx_jitter=None):
        PB = agent_idx.shape[0]
        K_rep = state.shape[1] // PB
        s_4d = state.view(self.N, K_rep, PB, self.D).permute(2, 0, 1, 3)
        raw = torch.matmul(s_4d, self.w_tx[agent_idx]).permute(1, 2, 0, 3).reshape(self.N, K_rep * PB, self.D)
        if tx_jitter is not None:
            raw = raw + tx_jitter
        return buntanh(raw, tx_slopes.view(1, PB, 1).repeat(1, K_rep, 1), tx_bounds.view(1, PB, 1).repeat(1, K_rep, 1))

class SplitChessNodeNet(nn.Module):
    def __init__(self, batch_size: int, agents_per_hp: int, hp_bank: HyperParamBank,
                 num_nodes=32, dim=32, input_dim=64, min_thinking_steps=2, settled_patience=2, device="cuda"):
        super().__init__()
        self.B, self.K, self.G = batch_size, agents_per_hp, batch_size // agents_per_hp
        self.N, self.D, self.input_dim, self.device = num_nodes, dim, input_dim, device
        self.num_input_nodes, self.motor_nodes_count = 2, 4
        self.commit_node_idx = num_nodes - self.motor_nodes_count - 1
        self.min_thinking_steps, self.settled_patience, self.hp = min_thinking_steps, settled_patience, hp_bank
        self.register_buffer("hp_ids", torch.arange(batch_size, device=device) // agents_per_hp)

        q_s, _ = torch.linalg.qr(torch.randn(batch_size, input_dim, self.num_input_nodes * dim, device=device))
        self.sensory_weight = nn.Parameter(q_s, requires_grad=False)
        self.w1 = SplitNodeParams3(batch_size, num_nodes, dim, dim * 2, self.hp.w1_scale[self.hp_ids], device)
        self.router = SplitStigmergicFieldBus(batch_size, num_nodes, dim, self.hp.bus_w_scale[self.hp_ids], device=device)

        geom_motor = compute_geometric_motor_basis(dim=64, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        self.motor_enc_from = nn.Parameter(geom_motor.clone() + torch.randn_like(geom_motor) * 1e-3, requires_grad=False)
        self.motor_enc_to = nn.Parameter(geom_motor.clone() + torch.randn_like(geom_motor) * 1e-3, requires_grad=False)

        self.register_buffer("circ_1_0", make_circulant_matrix(dim, 1.0, 1.0, device=device))
        self.register_buffer("circ_0_25", make_circulant_matrix(dim, 1.0, 0.25, device=device))
        self.register_buffer("spatial_affinity", compute_batched_chessboard_affinity(self.hp.spatial_sigma, device=device))
        self.normalize_sensory_weight()
        self.normalize_motor_heads()

    def normalize_sensory_weight(self, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            self.sensory_weight.data[sl] = F.normalize(self.sensory_weight.data[sl], p=2, dim=-1)

    def normalize_motor_heads(self, idx=None):
        with torch.no_grad():
            sl = slice(None) if idx is None else idx
            self.motor_enc_from.data[sl] = F.normalize(self.motor_enc_from.data[sl], p=2, dim=-2)
            self.motor_enc_to.data[sl] = F.normalize(self.motor_enc_to.data[sl], p=2, dim=-2)

    def init_states(self, batch_size):
        return (
            1e-4 * apply_spectral_filter(torch.randn(self.N, batch_size, self.D, device=self.device), 1.0, 1.0),
            1e-4 * apply_spectral_filter(torch.randn(self.N, batch_size, self.D, device=self.device), 1.0, 1.0),
            torch.full((self.N, batch_size), 0.05, device=self.device),
            torch.zeros((self.N, batch_size), device=self.device),
        )

    def project_sensory(self, env_in, agent_idx, sensory_jitter=None):
        PB = agent_idx.shape[0]
        K_rep = env_in.shape[0] // PB
        raw_s = torch.bmm(env_in.view(K_rep, PB, self.input_dim).transpose(0, 1), self.sensory_weight[agent_idx]).transpose(0, 1).reshape(K_rep * PB, self.num_input_nodes * self.D)
        if sensory_jitter is not None:
            raw_s = raw_s + sensory_jitter
        return F.softsign(raw_s.view(K_rep * PB, self.num_input_nodes, self.D).permute(1, 0, 2))

    def get_action_logits(self, state, agent_idx):
        PB = agent_idx.shape[0]
        h_idx = self.hp_ids[agent_idx]
        motor = state[-self.motor_nodes_count:, :, :].permute(1, 0, 2).reshape(PB, self.motor_nodes_count * self.D)
        nf, nt = F.normalize(motor[:, :64], p=2, dim=-1), F.normalize(motor[:, 64:128], p=2, dim=-1)
        lf = torch.bmm(nf.unsqueeze(1), self.motor_enc_from[agent_idx]).squeeze(1)
        lt = torch.bmm(nt.unsqueeze(1), self.motor_enc_to[agent_idx]).squeeze(1)
        cohere = torch.sum(nf * nt, dim=-1, keepdim=True).unsqueeze(-1)
        return ((lf.unsqueeze(2) + lt.unsqueeze(1) + cohere * self.spatial_affinity[h_idx]) * self.hp.action_logit_scale[h_idx].view(PB, 1, 1)).view(PB, 4096)

    def forward(self, env_in, threat, state, out, err_ema, lp_ema, agent_idx=None, thinking_steps=1,
                act_jitter=None, rx_jitter=None, tx_jitter=None, sensory_jitter=None,
                precomputed_latents=None, legal_mask=None):
        if agent_idx is None:
            agent_idx = torch.arange(self.B, device=self.device)
        PB, h_idx = agent_idx.shape[0], self.hp_ids[agent_idx]
        lat = precomputed_latents if precomputed_latents is not None else self.project_sensory(env_in, agent_idx, sensory_jitter=sensory_jitter)
        bus = lat.mean(dim=0)

        if thinking_steps <= 1:
            l, s, o, e, p, v, _, _, raw_mse, cur_tgt = self._step(
                env_in, threat, state, out, err_ema, lp_ema, bus, agent_idx, h_idx,
                act_j=act_jitter, rx_j=rx_jitter, tx_j=tx_jitter, sens_j=sensory_jitter,
                precomputed=lat, noise_gate=1.0, tick_mask=None, v_latch=1e9
            )
            return l.mean(), s, o, e, p, v, s, torch.ones(PB, dtype=torch.long, device=self.device), raw_mse, cur_tgt

        settled_vel_thresh, dirac_pulse_sigma = self.hp.settled_vel_thresh[h_idx], self.hp.dirac_pulse_sigma[h_idx]
        cooldown_steps_hp, coasting_vel_thresh = self.hp.cooldown_steps[h_idx], self.hp.coasting_vel_thresh[h_idx]
        poisson_tick_prob, v_latch = self.hp.poisson_tick_prob[h_idx], self.hp.v_latch[h_idx]
        commit_quorum, commit_margin_thresh = self.hp.commit_quorum[h_idx], self.hp.commit_margin_thresh[h_idx]
        commit_action_patience, firing_thresh = self.hp.commit_action_patience[h_idx], self.hp.firing_thresh[h_idx]

        c_s, c_o, c_e, c_p = state.clone(), out.clone(), err_ema.clone(), lp_ema.clone()
        latched_s, prev_s = c_s.clone(), c_s.clone()
        latched_em = self.router.emit(c_s, agent_idx, self.hp.tx_slope[h_idx], self.hp.tx_bound[h_idx])

        acc_l, acc_raw_mse = torch.zeros(PB, device=self.device), torch.zeros(PB, device=self.device)
        acc_v, acc_s, acc_tgt = torch.zeros((self.N, PB), device=self.device), torch.zeros_like(state), torch.zeros_like(state)

        committed = torch.zeros(PB, dtype=torch.bool, device=self.device)
        think_counts = torch.zeros(PB, dtype=torch.long, device=self.device)
        cooldown = torch.zeros(PB, dtype=torch.long, device=self.device)
        settled_counter = torch.zeros(PB, dtype=torch.long, device=self.device)
        action_streak = torch.zeros(PB, dtype=torch.long, device=self.device)
        prev_best_act = torch.full((PB,), -1, dtype=torch.long, device=self.device)
        best_score = torch.full((PB,), -1e9, device=self.device)

        forced_move = ((legal_mask > -1e8).sum(dim=-1) <= 1) if legal_mask is not None else torch.zeros(PB, dtype=torch.bool, device=self.device)
        n_hidden_async, half_d = self.N - self.num_input_nodes - self.motor_nodes_count - 1, self.D // 2

        for step in range(thinking_steps):
            if committed.all():
                break
            active_mask = ~committed
            active_3d, active_2d, active_bus = active_mask.view(1, PB, 1), active_mask.view(1, PB), active_mask.view(PB, 1)

            overall_vel = torch.norm(c_s - prev_s, dim=-1).mean(dim=0)
            if step > 0:
                settled_counter = torch.where(active_mask & (overall_vel < settled_vel_thresh) & (cooldown == 0), settled_counter + 1, torch.zeros_like(settled_counter))

            noise_gate = torch.where((cooldown > 0) | ((step > 0) & (overall_vel > coasting_vel_thresh)), 0.0, 1.0).view(1, PB, 1)
            cooldown = torch.clamp(cooldown - 1, min=0)
            prev_s_before_step = c_s.clone()

            tick_mask = torch.cat([
                torch.ones(self.num_input_nodes, PB, 1, device=self.device),
                (torch.rand(n_hidden_async, PB, 1, device=self.device) < poisson_tick_prob.view(1, PB, 1)).float(),
                torch.ones(1 + self.motor_nodes_count, PB, 1, device=self.device),
            ], dim=0)

            sl_b, next_s, next_o, next_e, next_p, sv_b, next_bus, next_latched_em, raw_mse_b, tgt_b = self._step(
                env_in, threat, c_s, c_o, c_e, c_p, bus, agent_idx, h_idx,
                latched_emissions=latched_em, act_j=act_jitter, rx_j=rx_jitter, tx_j=tx_jitter, sens_j=sensory_jitter,
                precomputed=lat, noise_gate=noise_gate, tick_mask=tick_mask, v_latch=v_latch
            )

            c_s, c_o = torch.where(active_3d, next_s, c_s), torch.where(active_3d, next_o, c_o)
            c_e, c_p = torch.where(active_2d, next_e, c_e), torch.where(active_2d, next_p, c_p)
            bus, latched_em = torch.where(active_bus, next_bus, bus), torch.where(active_3d, next_latched_em, latched_em)

            think_counts = think_counts + active_mask.long()
            acc_l = acc_l + sl_b * active_mask.float()
            acc_raw_mse = acc_raw_mse + raw_mse_b * active_mask.float()
            acc_v = acc_v + sv_b * active_2d.float()
            acc_s = acc_s + c_s * active_3d.float()
            acc_tgt = acc_tgt + tgt_b * active_3d.float()

            node_vel = torch.norm(c_s - prev_s_before_step, dim=-1)
            motor_vel, commit_vel = node_vel[-self.motor_nodes_count:].mean(dim=0), node_vel[self.commit_node_idx]
            quorum_ratio = (node_vel[self.num_input_nodes:] < v_latch.view(1, PB)).float().mean(dim=0)

            c_em = latched_em[self.commit_node_idx]
            commit_vote = c_em[:, :half_d].mean(dim=-1) - c_em[:, half_d:].mean(dim=-1)
            commit_firing = c_em.abs().mean(dim=-1) > firing_thresh

            raw_logits = self.get_action_logits(c_s, agent_idx)
            masked_logits = raw_logits + legal_mask if legal_mask is not None else raw_logits
            top2 = torch.topk(masked_logits, k=2, dim=-1).values
            best_act, margin = masked_logits.argmax(dim=-1), top2[:, 0] - top2[:, 1]
            move_score = top2[:, 0] + margin

            action_streak = torch.where(active_mask & (best_act == prev_best_act), action_streak + 1, torch.where(active_mask, torch.ones_like(action_streak), action_streak))
            prev_best_act = torch.where(active_mask, best_act, prev_best_act)

            can_latch = active_mask & (motor_vel < v_latch) & (cooldown == 0) & ((move_score > best_score) | (best_score < -1e8))
            latched_s = torch.where(can_latch.view(1, PB, 1), c_s, latched_s)
            best_score = torch.where(can_latch, move_score, best_score)

            if step + 1 >= self.min_thinking_steps:
                nodes_ready = (quorum_ratio >= commit_quorum) & (motor_vel < v_latch) & (commit_vel < v_latch) & (cooldown == 0)
                should_commit = active_mask & (forced_move | (nodes_ready & (action_streak >= commit_action_patience) & (((commit_vote > 0.0) & commit_firing) | (margin >= commit_margin_thresh))))
            else:
                should_commit = active_mask & forced_move

            commit_latch = should_commit & ((move_score >= best_score) | (best_score < -1e8))
            latched_s = torch.where(commit_latch.view(1, PB, 1), c_s, latched_s)
            best_score = torch.where(commit_latch, move_score, best_score)
            committed = committed | should_commit

            trigger_pulse = (~committed) & (settled_counter >= self.settled_patience)
            if trigger_pulse.any():
                c_s = torch.where(trigger_pulse.view(1, PB, 1), F.softsign(c_s + torch.randn_like(c_s) * dirac_pulse_sigma.view(1, PB, 1)), c_s)
                cooldown = torch.where(trigger_pulse, cooldown_steps_hp, cooldown)
                settled_counter = torch.where(trigger_pulse, torch.zeros_like(settled_counter), settled_counter)
                action_streak = torch.where(trigger_pulse, torch.zeros_like(action_streak), action_streak)

            prev_s = prev_s_before_step

        latched_s = torch.where(((~committed) & (best_score < -1e8)).view(1, PB, 1), c_s, latched_s)
        tc_f = think_counts.clamp(min=1).float()
        return (acc_l / tc_f).mean(), latched_s, c_o, c_e, c_p, acc_v / tc_f.view(1, PB), acc_s / tc_f.view(1, PB, 1), think_counts, acc_raw_mse / tc_f, acc_tgt / tc_f.view(1, PB, 1)

    def _step(self, env_in, threat, state, out, err_ema, lp_ema, bus, agent_idx, h_idx,
              latched_emissions=None, act_j=None, rx_j=None, tx_j=None, sens_j=None,
              precomputed=None, noise_gate=1.0, tick_mask=None, v_latch=0.025):
        PB = agent_idx.shape[0]
        K_rep = env_in.shape[0] // PB
        h = threat.view(1, K_rep * PB, 1)
        s_lat = precomputed if (precomputed is not None and sens_j is None) else self.project_sensory(env_in, agent_idx, sensory_jitter=sens_j)
        perceived = self.router.read(bus, agent_idx, self.hp.rx_slope[h_idx], self.hp.rx_bound[h_idx], rx_jitter=rx_j)

        gamma_c = self.hp.gamma_coupling[h_idx].view(1, PB).repeat(1, K_rep)
        a_var = self.hp.a_variance[h_idx].view(1, PB, 1).repeat(1, K_rep, 1)
        ent_coef = self.hp.entropic_coef[h_idx].view(1, PB, 1).repeat(1, K_rep, 1)
        lp_alpha = self.hp.lp_alpha[h_idx].view(1, PB).repeat(1, K_rep)
        s_blend = self.hp.state_blend[h_idx].view(1, PB, 1).repeat(1, K_rep, 1)
        b_blend = self.hp.bus_blend[h_idx].view(PB, 1).repeat(K_rep, 1)
        b_sens = self.hp.bus_sens_ratio[h_idx].view(PB, 1).repeat(K_rep, 1)
        f_thresh = self.hp.firing_thresh[h_idx].view(1, PB, 1).repeat(1, K_rep, 1)

        boredom = torch.pow(1.0 - torch.clamp(F.relu(lp_ema) / (err_ema + 1e-6), 0.0, 1.0), gamma_c / 2.0).unsqueeze(-1) * noise_gate
        tgt = perceived + torch.sqrt(a_var) * torch.matmul(torch.randn_like(out), self.circ_1_0) * boredom - (gamma_c.unsqueeze(-1) * ent_coef) * state * (1.0 - boredom)
        tgt = torch.cat([s_lat, F.softsign(tgt)[self.num_input_nodes:]], dim=0)

        mean, err_p = torch.chunk(self.w1(state, agent_idx, self.hp.w1_slope[h_idx], self.hp.w1_bound[h_idx], act_jitter=act_j), 2, dim=-1)
        raw_mse_el = F.mse_loss(mean, tgt, reduction='none')
        loss_w1 = (raw_mse_el + 0.1 * F.mse_loss(err_p, torch.abs(tgt - mean), reduction='none')) * (1.0 + 2.0 * h)
        cur_err = loss_w1.mean(dim=-1)
        n_err = err_ema * (1.0 - lp_alpha) + cur_err * lp_alpha
        n_lp = lp_ema * (1.0 - lp_alpha) + torch.log((err_ema + 1e-6) / (cur_err + 1e-6)) * lp_alpha

        omega = h * torch.pow(1.0 - torch.clamp(F.relu(n_lp) / (n_err + 1e-6), 0.0, 1.0), gamma_c / 2.0).unsqueeze(-1) * noise_gate
        settled = F.softsign(state + s_blend * (tgt - state) + 0.125 * torch.matmul(torch.randn_like(tgt), self.circ_0_25) * omega * 0.40)
        n_s_cand = torch.cat([s_lat, settled[self.num_input_nodes:]], dim=0)

        if tick_mask is not None:
            n_s = torch.where(tick_mask > 0.5, n_s_cand, state)
            n_err = torch.where(tick_mask.squeeze(-1) > 0.5, n_err, err_ema)
            n_lp = torch.where(tick_mask.squeeze(-1) > 0.5, n_lp, lp_ema)
        else:
            n_s = n_s_cand

        raw_emissions = self.router.emit(n_s, agent_idx, self.hp.tx_slope[h_idx], self.hp.tx_bound[h_idx], tx_jitter=tx_j)
        v_l = v_latch.view(1, PB, 1).repeat(1, K_rep, 1) if isinstance(v_latch, torch.Tensor) else v_latch
        update_latch = (torch.norm(n_s - state, dim=-1, keepdim=True) < v_l) & ((tick_mask > 0.5) if tick_mask is not None else True)
        new_latched_emissions = raw_emissions if latched_emissions is None else torch.where(update_latch, raw_emissions, latched_emissions)

        firing_mask = (new_latched_emissions.abs().mean(dim=-1, keepdim=True) > f_thresh).float()
        swarm_broadcast = (new_latched_emissions[self.num_input_nodes:] * firing_mask[self.num_input_nodes:]).sum(dim=0) / (firing_mask[self.num_input_nodes:].sum(dim=0) + 1.0)
        new_bus = F.softsign((1.0 - b_blend) * bus + b_blend * (b_sens * s_lat.mean(dim=0) + (1.0 - b_sens) * swarm_broadcast))

        has_j = any(x is not None for x in (act_j, rx_j, tx_j, sens_j))
        return loss_w1.mean(dim=(0, 2)), n_s, mean, n_err, n_lp, (loss_w1.mean(dim=-1, keepdim=True) if has_j else omega.squeeze(-1)), new_bus, new_latched_emissions, raw_mse_el.mean(dim=(0, 2)), tgt

# ==========================================
# 6. SPLIT-WEIGHT DUST PLY OPTIMIZER
# ==========================================
def deliberate_and_train_ply(model, env_input, threat, state_buf, out_buf, err_buf, lp_buf, active_idx, legal_mask,
                             thinking_steps=32, dust_grad_clip=1.0):
    global PLY_STEP_COUNTER
    PLY_STEP_COUNTER += 1

    s_in, th = env_input[active_idx], threat[active_idx]
    s_s, s_o, s_e, s_l = state_buf[:, active_idx, :], out_buf[:, active_idx, :], err_buf[:, active_idx], lp_buf[:, active_idx]
    PB, raw_m = active_idx.shape[0], model._orig_mod if hasattr(model, "_orig_mod") else model
    h_idx = raw_m.hp_ids[active_idx]
    ds, d_lr, m_lr = raw_m.hp.dust_sigma[h_idx], raw_m.hp.dust_lr[h_idx], raw_m.hp.motor_dust_lr[h_idx]

    with torch.no_grad():
        lat = raw_m.project_sensory(s_in, active_idx)

    traj_l, n_s, n_o, n_e, n_l, omgs, s_traj, think_counts, raw_mse, mean_tgt = model(
        s_in, th, s_s, s_o, s_e, s_l, agent_idx=active_idx,
        thinking_steps=thinking_steps, precomputed_latents=lat, legal_mask=legal_mask[active_idx]
    )

    in2, th2, s2, o2, e2, l2 = s_in.repeat(2, 1), th.repeat(2), s_traj.repeat(1, 2, 1), n_o.repeat(1, 2, 1), n_e.repeat(1, 2), n_l.repeat(1, 2)
    hunger_switch = torch.randn_like(s_traj) / (1.0 + s_traj.abs().sum(dim=(1, 2), keepdim=True))

    if PLY_STEP_COUNTER % 2 == 0:
        xi = torch.randn(raw_m.N, PB, raw_m.D * 2, device=s_in.device)
        ds_w = ds.view(1, PB, 1)
        _, _, _, _, _, l_both, _, _, _, _ = model(
            in2, th2, s2, o2, e2, l2, agent_idx=active_idx,
            act_jitter=torch.cat([ds_w * xi, -ds_w * xi], dim=1), precomputed_latents=lat.repeat(1, 2, 1), thinking_steps=1
        )
        lp, ln = l_both.chunk(2, dim=1)
        gh = torch.clamp(((lp - ln) / (2.0 * ds_w)) * xi, -dust_grad_clip, dust_grad_clip)
        s_hungry_w1 = s_traj + hunger_switch + (torch.randn_like(s_traj) * gh.std(dim=-1, keepdim=True, correction=0) * 0.10)
        raw_m.w1.weight.data[active_idx] -= d_lr.view(PB, 1, 1, 1) * torch.einsum('npi,npj->pnij', s_hungry_w1, gh).clamp_(-1.0, 1.0)
        raw_m.w1.normalize_weight(raw_m.hp.w1_scale[h_idx], idx=active_idx)
    else:
        xi_s = torch.randn(PB, raw_m.num_input_nodes * raw_m.D, device=s_in.device)
        xi_rx = torch.randn(raw_m.N, PB, raw_m.D, device=s_in.device)
        xi_tx = torch.randn(raw_m.N, PB, raw_m.D, device=s_in.device)
        ds_s, ds_r = ds.view(PB, 1), ds.view(1, PB, 1)

        _, _, _, _, _, l_both, _, _, _, _ = model(
            in2, th2, s2, o2, e2, l2, agent_idx=active_idx,
            sensory_jitter=torch.cat([ds_s * xi_s, -ds_s * xi_s], dim=0),
            rx_jitter=torch.cat([ds_r * xi_rx, -ds_r * xi_rx], dim=1),
            tx_jitter=torch.cat([ds_r * xi_tx, -ds_r * xi_tx], dim=1),
            thinking_steps=1
        )
        lp, ln = l_both.chunk(2, dim=1)
        d_tgt = lp - ln

        g_s = torch.clamp((d_tgt[:raw_m.num_input_nodes].permute(1, 0, 2).expand(-1, -1, raw_m.D).reshape(PB, -1) / (2.0 * ds_s)) * xi_s, -dust_grad_clip, dust_grad_clip)
        raw_m.sensory_weight.data[active_idx] -= d_lr.view(PB, 1, 1) * torch.bmm(s_in.unsqueeze(2), g_s.unsqueeze(1)).clamp_(-1.0, 1.0)
        raw_m.normalize_sensory_weight(idx=active_idx)

        bus_in = lat.mean(dim=0).unsqueeze(0).expand(raw_m.N, -1, -1)
        g_rx = torch.clamp((d_tgt / (2.0 * ds_r)) * xi_rx, -dust_grad_clip, dust_grad_clip)
        raw_m.router.w_rx.data[active_idx] -= d_lr.view(PB, 1, 1, 1) * torch.einsum('npi,npj->pnij', bus_in, g_rx).clamp_(-1.0, 1.0)

        s_hungry_tx = s_traj + hunger_switch + (torch.randn_like(s_traj) * d_tgt.abs() * 0.10)
        g_tx = torch.clamp((d_tgt / (2.0 * ds_r)) * xi_tx, -dust_grad_clip, dust_grad_clip)
        raw_m.router.w_tx.data[active_idx] -= d_lr.view(PB, 1, 1, 1) * torch.einsum('npi,npj->pnij', s_hungry_tx, g_tx).clamp_(-1.0, 1.0)
        raw_m.router.normalize_weights(raw_m.hp.bus_w_scale[h_idx], idx=active_idx)

        xi_mf, xi_mt = torch.randn(PB, 64, 64, device=s_in.device), torch.randn(PB, 64, 64, device=s_in.device)
        motor = n_s[-raw_m.motor_nodes_count:, :, :].permute(1, 0, 2).reshape(PB, raw_m.motor_nodes_count * raw_m.D)
        nf, nt = F.normalize(motor[:, :64], p=2, dim=-1), F.normalize(motor[:, 64:], p=2, dim=-1)
        ds_m, mf_base, mt_base = ds.view(PB, 1, 1), raw_m.motor_enc_from[active_idx], raw_m.motor_enc_to[active_idx]

        lf_p, lt_p = torch.bmm(nf.unsqueeze(1), mf_base + ds_m * xi_mf).squeeze(1), torch.bmm(nt.unsqueeze(1), mt_base + ds_m * xi_mt).squeeze(1)
        lf_n, lt_n = torch.bmm(nf.unsqueeze(1), mf_base - ds_m * xi_mf).squeeze(1), torch.bmm(nt.unsqueeze(1), mt_base - ds_m * xi_mt).squeeze(1)
        cohere = torch.sum(nf * nt, dim=-1, keepdim=True).unsqueeze(-1)
        aff, scale = raw_m.spatial_affinity[h_idx], raw_m.hp.action_logit_scale[h_idx].view(PB, 1, 1)

        lm_sub = legal_mask[active_idx]
        p_log = F.log_softmax(((lf_p.unsqueeze(2) + lt_p.unsqueeze(1) + cohere * aff) * scale).view(PB, 4096) + lm_sub, dim=-1)
        n_log = F.log_softmax(((lf_n.unsqueeze(2) + lt_n.unsqueeze(1) + cohere * aff) * scale).view(PB, 4096) + lm_sub, dim=-1)
        d_obj = ((-(p_log.exp() * p_log).sum(dim=-1) + (n_log.exp() * n_log).sum(dim=-1)) / (2.0 * ds)).view(PB, 1, 1)

        g_mf, g_mt = torch.clamp(d_obj * xi_mf, -dust_grad_clip, dust_grad_clip), torch.clamp(d_obj * xi_mt, -dust_grad_clip, dust_grad_clip)
        raw_m.motor_enc_from.data[active_idx] -= m_lr.view(PB, 1, 1) * project_to_sphere_tangent(batched_newtonschulz5(g_mf), mf_base, dim=-2)
        raw_m.motor_enc_to.data[active_idx] -= m_lr.view(PB, 1, 1) * project_to_sphere_tangent(batched_newtonschulz5(g_mt), mt_base, dim=-2)
        raw_m.normalize_motor_heads(idx=active_idx)

    actions = torch.argmax(raw_m.get_action_logits(n_s, active_idx) + legal_mask[active_idx], dim=-1)
    return actions, n_s, n_o, n_e, n_l, traj_l.detach(), omgs.mean(dim=0), think_counts, raw_mse.detach(), mean_tgt.detach()

# ==========================================
# 7. STOCKFISH HELPER, ROLLOUT, TOURNAMENT & GAUNTLET
# ==========================================
def _query_stockfish_actions(sf_pool, env, active_sf, l_masks, plies, sf_elo, dones, winners):
    sf_indices = torch.nonzero(active_sf).squeeze(-1).tolist()
    boards_np, rights_np = env.boards.cpu().numpy(), env.castling_rights.cpu().numpy()
    ep_list, half_list, plies_list = env.en_passant_sq.cpu().tolist(), env.halfmove_clock.cpu().tolist(), plies.cpu().tolist()
    chk_list = env.is_in_check(env.players, env.boards).cpu().tolist()

    nz_cpu = torch.nonzero(l_masks > -1e8).cpu()
    legals_map = {i: [] for i in sf_indices}
    sf_set = set(sf_indices)
    for b_i, act in nz_cpu.tolist():
        if b_i in sf_set:
            legals_map[b_i].append(act)

    sf_tasks = []
    for i in sf_indices:
        legals = legals_map[i]
        if not legals:
            dones[i] = True
            winners[i] = (2 if env.players[i].item() == 0 else 1) if chk_list[i] else 3
        else:
            fen = fast_board_to_fen(boards_np[i], env.players[i].item() == 0, rights_np[i], ep_list[i], half_list[i], (plies_list[i] // 2) + 1)
            sf_tasks.append((i, fen, legals))
    return sf_pool.play_batch(sf_tasks, elo=sf_elo) if sf_tasks else {}

def _run_split_rollout(model, env, w_agent_idx, b_agent_idx, s_w, o_w, e_w, l_w, s_b, o_b, e_b, l_b,
                       noise, max_plies=300, thinking_steps=32, sf_pool=None, sf_elo=1350, sf_is_black_mask=None):
    B, raw_m = env.B, model._orig_mod if hasattr(model, "_orig_mod") else model
    dones = torch.zeros(B, dtype=torch.bool, device=env.device)
    winners = torch.zeros(B, dtype=torch.int8, device=env.device)
    plies = torch.zeros(B, dtype=torch.long, device=env.device)
    think_sum, think_cnt = 0.0, 0

    while not dones.all() and (plies < max_plies).any():
        active = ~dones
        l_masks = env.compute_legal_masks()
        actions = torch.zeros(B, dtype=torch.long, device=env.device)

        for turn_mask, is_white, ag_pool_idx, s_cur, o_cur, e_cur, l_cur in [
            (active & (env.players == 0), True, w_agent_idx, s_w, o_w, e_w, l_w),
            (active & (env.players == 1), False, b_agent_idx, s_b, o_b, e_b, l_b),
        ]:
            if not turn_mask.any():
                continue
            sf_turn = ((~sf_is_black_mask) if is_white else sf_is_black_mask) if (sf_pool is not None and sf_is_black_mask is not None) else torch.zeros(B, dtype=torch.bool, device=env.device)
            active_sf, active_agent = turn_mask & sf_turn, turn_mask & (~sf_turn)

            if active_sf.any():
                for idx_g, act in _query_stockfish_actions(sf_pool, env, active_sf, l_masks, plies, sf_elo, dones, winners).items():
                    actions[idx_g] = act
            if active_agent.any():
                a_loc = torch.nonzero(active_agent).squeeze(-1)
                g_idx = ag_pool_idx[a_loc]
                e_in, th = env.get_obs(noise)
                _, ns, no, ne, nl, _, _, tc, _, _ = model(
                    e_in[a_loc], th[a_loc], s_cur[:, a_loc, :], o_cur[:, a_loc, :], e_cur[:, a_loc], l_cur[:, a_loc],
                    agent_idx=g_idx, thinking_steps=thinking_steps, legal_mask=l_masks[a_loc]
                )
                s_cur[:, a_loc, :], o_cur[:, a_loc, :], e_cur[:, a_loc], l_cur[:, a_loc] = ns, no, ne, nl
                actions[a_loc] = torch.argmax(raw_m.get_action_logits(ns, g_idx) + l_masks[a_loc], dim=-1)
                think_sum += tc.float().sum().item()
                think_cnt += tc.numel()

        dones, winners = env.step(actions, dones, winners, legal_mask=l_masks)
        plies[active] += 1
        over = (plies >= max_plies) & (~dones)
        if over.any():
            dones, winners = dones | over, torch.where(over, torch.tensor(3, dtype=torch.int8, device=env.device), winners)

    return winners, (think_sum / max(1, think_cnt))

def run_stockfish_sweep_batch(model, tracker, sf_bot_id, agent_indices, agent_noise, state_b, out_b, err_b, lp_b,
                              sf_elo=800, sf_round=0, thinking_steps=32, max_plies=250, num_workers=8, device="cuda"):
    sf_exec = shutil.which("stockfish") or ("./stockfish.exe" if os.path.exists("stockfish.exe") else None)
    if sf_exec is None or sf_bot_id is None:
        return agent_noise, state_b, out_b, err_b, lp_b

    num_games = agent_indices.numel()
    sf_pool = FastStockfishEvalPool(sf_exec, num_workers=min(num_workers, num_games, os.cpu_count() or 4), hash_mb=32)
    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    env = GuardrailedTorchChess(num_games, device)
    b_noise, s_cur, o_cur, e_cur, l_cur = agent_noise.clone(), state_b.clone(), out_b.clone(), err_b.clone(), lp_b.clone()

    ag_is_white = ((torch.arange(num_games, device=device) + sf_round) % 2) == 0
    dones, winners = torch.zeros(num_games, dtype=torch.bool, device=device), torch.zeros(num_games, dtype=torch.int8, device=device)
    plies = torch.zeros(num_games, dtype=torch.long, device=device)
    think_acc, think_cnt = 0.0, 0

    try:
        while not dones.all() and (plies < max_plies).any():
            active = ~dones
            l_masks = env.compute_legal_masks()
            is_ag = active & ((env.players == 0) == ag_is_white)
            actions = torch.zeros(num_games, dtype=torch.long, device=device)

            if is_ag.any():
                loc = torch.nonzero(is_ag).squeeze(-1)
                g_idx = agent_indices[loc]
                e_in, th = env.get_obs(b_noise)
                _, ns, no, ne, nl, _, _, tc, _, _ = model(
                    e_in[loc], th[loc], s_cur[:, loc, :], o_cur[:, loc, :], e_cur[:, loc], l_cur[:, loc],
                    agent_idx=g_idx, thinking_steps=thinking_steps, legal_mask=l_masks[loc]
                )
                actions[loc] = torch.argmax(raw_m.get_action_logits(ns, g_idx) + l_masks[loc], dim=-1)
                s_cur[:, loc, :], o_cur[:, loc, :], e_cur[:, loc], l_cur[:, loc] = ns, no, ne, nl
                think_acc += tc.float().sum().item()
                think_cnt += tc.numel()

            is_sf = active & (~is_ag)
            if is_sf.any():
                for idx_g, act in _query_stockfish_actions(sf_pool, env, is_sf, l_masks, plies, sf_elo, dones, winners).items():
                    actions[idx_g] = act

            dones, winners = env.step(actions, dones, winners, legal_mask=l_masks)
            plies[active] += 1
            over = (plies >= max_plies) & (~dones)
            if over.any():
                dones, winners = dones | over, torch.where(over, torch.tensor(3, dtype=torch.int8, device=device), winners)
    finally:
        sf_pool.close()

    ag_won = ((winners == 1) & ag_is_white) | ((winners == 2) & (~ag_is_white))
    ag_lost = ((winners == 2) & ag_is_white) | ((winners == 1) & (~ag_is_white))
    ag_drew = winners == 3
    tracker.record_games(sf_bot_id, agent_indices, ag_won, ag_drew, ag_lost, plies)
    update_agent_somatic_noise(b_noise, dones, winners, torch.zeros(num_games, dtype=torch.bool, device=device), ag_is_white, raw_m.hp.noise_cap, raw_m.hp_ids[agent_indices], plies=plies)

    print(f"[SF Elo {sf_elo} Sweep ({num_games} g)] W: {ag_won.sum().item()} | L: {ag_lost.sum().item()} | D: {ag_drew.sum().item()} | "
          f"Think: {think_acc / max(1, think_cnt):4.1f}/{thinking_steps} | Stress: {b_noise.mean().item():.4f}")
    return b_noise, s_cur, o_cur, e_cur, l_cur

def run_stable_champion_tournament(model, tracker, hp_bank, agent_state, agent_output, agent_error, agent_lp, agent_noise,
                                   top_hps=4, thinking_steps=32, device="cuda"):
    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    _, ov = tracker.get_overall_best_hp()
    top_hp_list = torch.topk(ov['agg_rank'], k=min(top_hps, raw_m.G)).indices.tolist() if ov is not None else list(range(min(top_hps, raw_m.G)))

    # Select middle-representative (non-outlier) agents closest to each HP's primary-bot medoid
    m0 = tracker._compute_bot_metrics(0)
    cand_list = []
    for g in top_hp_list:
        start = g * raw_m.K
        feats = torch.stack([tracker.ema_s[0, g], tracker.ema_plies[0, g] / 100.0], dim=-1)
        med_feat = feats[m0['medoid_k'][g]].unsqueeze(0)
        dist_to_med = torch.norm(feats - med_feat, dim=-1)
        for loc in torch.topk(dist_to_med, k=min(4, raw_m.K), largest=False).indices.tolist():
            cand_list.append(start + loc)

    eff_k = len(cand_list)
    matchups = [(cand_list[i], cand_list[j]) for i in range(eff_k) for j in range(eff_k) if i != j]
    N = len(matchups)
    w_cand, b_cand = torch.tensor([m[0] for m in matchups], device=device), torch.tensor([m[1] for m in matchups], device=device)

    print(f"\n---> Running Medoid-Selected Tournament (Top {len(top_hp_list)} HPs -> {eff_k} Candidates -> {N} Matches)...")
    env = GuardrailedTorchChess(N, device=device)
    winners, avg_think = _run_split_rollout(
        model, env, w_cand, b_cand,
        agent_state[:, w_cand, :].clone(), agent_output[:, w_cand, :].clone(), agent_error[:, w_cand].clone(), agent_lp[:, w_cand].clone(),
        agent_state[:, b_cand, :].clone(), agent_output[:, b_cand, :].clone(), agent_error[:, b_cand].clone(), agent_lp[:, b_cand].clone(),
        torch.full((N,), 0.001, device=device), thinking_steps=thinking_steps
    )

    scores = {c: 0.0 for c in cand_list}
    for (wc, bc), win in zip(matchups, winners.tolist()):
        scores[wc] += 1.0 if win == 1 else (0.5 if win == 3 else 0.0)
        scores[bc] += 1.0 if win == 2 else (0.5 if win == 3 else 0.0)

    best = max(cand_list, key=lambda c: (scores[c], -tracker.ema_fvu[c // raw_m.K, c % raw_m.K].item()))
    best_hp_id = best // raw_m.K
    print(f"\n[Tournament Complete] ★ Champion: Slot #{best} (HP#{best_hp_id:03d}) ★ | Score: {scores[best]:.1f}/{(eff_k - 1) * 2} | "
          f"Think: {avg_think:4.1f}/{thinking_steps} | FVU: {tracker.ema_fvu[best_hp_id, best % raw_m.K].item():.3f} | Noise: {agent_noise[best].item():.4f}")
    print(f"[Champion HP#{best_hp_id:03d}] {hp_bank.get_dict(best_hp_id)}\n")

    return {
        'slot_id': best, 'hp_id': best_hp_id, 'hp_config': hp_bank.get_dict(best_hp_id),
        'score': scores[best], 'loss': agent_error[:, best].mean().item(),
        'state': agent_state[:, best:best+1, :].clone(), 'output': agent_output[:, best:best+1, :].clone(),
        'error_ema': agent_error[:, best:best+1].clone(), 'lp_ema': agent_lp[:, best:best+1].clone(),
        'noise': agent_noise[best:best+1].clone(),
    }

def run_stockfish_gauntlet(model, champ, thinking_steps=32, elo_levels=[400, 800, 1600, 2000],
                           games_per_tier=250, num_workers=8, device="cuda"):
    sf_exec = shutil.which("stockfish") or ("./stockfish.exe" if os.path.exists("stockfish.exe") else None)
    if sf_exec is None:
        return print("[Gauntlet] Stockfish binary not found. Skipping.")

    workers = min(num_workers, games_per_tier, os.cpu_count() or 4)
    slot_id = champ['slot_id']
    print(f"\n---> Stockfish Gauntlet for Slot #{slot_id} (HP#{champ['hp_id']:03d}) ({games_per_tier} g/tier | {workers} Workers)")
    sf_pool = FastStockfishEvalPool(sf_exec, num_workers=workers, hash_mb=32)

    try:
        slot_vec = torch.full((games_per_tier,), slot_id, dtype=torch.long, device=device)
        for elo in elo_levels:
            env = GuardrailedTorchChess(games_per_tier, device)
            sf_is_black = torch.arange(games_per_tier, device=device) < (games_per_tier // 2)
            winners, avg_think = _run_split_rollout(
                model, env, slot_vec, slot_vec,
                champ['state'].expand(-1, games_per_tier, -1).clone(), champ['output'].expand(-1, games_per_tier, -1).clone(),
                champ['error_ema'].expand(-1, games_per_tier).clone(), champ['lp_ema'].expand(-1, games_per_tier).clone(),
                champ['state'].expand(-1, games_per_tier, -1).clone(), champ['output'].expand(-1, games_per_tier, -1).clone(),
                champ['error_ema'].expand(-1, games_per_tier).clone(), champ['lp_ema'].expand(-1, games_per_tier).clone(),
                torch.full((games_per_tier,), 0.001, device=device),
                thinking_steps=thinking_steps, sf_pool=sf_pool, sf_elo=elo, sf_is_black_mask=sf_is_black
            )
            ag_w = (((winners == 1) & sf_is_black) | ((winners == 2) & (~sf_is_black))).sum().item()
            sf_w = (((winners == 2) & sf_is_black) | ((winners == 1) & (~sf_is_black))).sum().item()
            draws = (winners == 3).sum().item()
            wm, bm = env.get_material()
            mat_lead = torch.where(sf_is_black, wm - bm, bm - wm).float().mean().item()
            print(f"  SF @ Elo {elo:5d} => Ag WINS: {ag_w:3d} | Draws: {draws:3d} | Ag Losses: {sf_w:3d} | "
                  f"Score: {((ag_w + 0.5 * draws) / games_per_tier) * 100.0:5.1f}% | Mat Lead: {mat_lead:+5.0f} cp | Think: {avg_think:4.1f}/{thinking_steps}")
    finally:
        sf_pool.close()

# ==========================================
# 8. CHECKPOINTING
# ==========================================
def resolve_checkpoint_path(resume_arg: str) -> str:
    if not resume_arg:
        return None
    if resume_arg.lower() == "latest":
        ckpt_files = glob.glob(os.path.join("out", "ckpt24(*).pt"))
        return max(ckpt_files, key=lambda p: int(re.search(r"ckpt24\((\d+)\)\.pt", p).group(1))) if ckpt_files else None
    if resume_arg.lower() == "champion":
        p = os.path.join("out", "champion24_agent.pt")
        return p if os.path.exists(p) else None
    return resume_arg

def load_checkpoint(model, resume_path, agent_noise, agent_state, agent_output, agent_error, agent_lp, device):
    resolved = resolve_checkpoint_path(resume_path)
    if not resolved or not os.path.exists(resolved):
        print(f"[Resume] Checkpoint '{resume_path}' not found. Starting fresh 4k sweep.")
        return 1, 0
    ckpt = torch.load(resolved, map_location=device, weights_only=False)
    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    if 'model_state_dict' in ckpt:
        raw_m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt['model_state_dict'].items()}, strict=False)
        raw_m.spatial_affinity.copy_(compute_batched_chessboard_affinity(raw_m.hp.spatial_sigma, device=device))
    for key, target in [('agent_noise', agent_noise), ('agent_state', agent_state),
                        ('agent_output', agent_output), ('agent_error', agent_error), ('agent_lp', agent_lp)]:
        if key in ckpt and ckpt[key] is not None and ckpt[key].shape == target.shape:
            target.copy_(ckpt[key].to(device))
    print(f"[Resumed] {resolved} | Games: {ckpt.get('completed_games', 0):,} | Batch: {ckpt.get('batch_idx', 1)}")
    return ckpt.get('batch_idx', 1), ckpt.get('completed_games', 0)

# ==========================================
# 9. LIFELONG 4K HYPERPARAMETER SWEEP LOOP
# ==========================================
def run_agent_experiment(args):
    assert args.batch_size % args.agents_per_hp == 0, "--batch_size must be divisible by --agents_per_hp"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    num_hps = args.batch_size // args.agents_per_hp
    hp_bank = HyperParamBank(num_hps=num_hps, seed=args.hp_seed, device=device)
    model = SplitChessNodeNet(
        batch_size=args.batch_size, agents_per_hp=args.agents_per_hp, hp_bank=hp_bank,
        num_nodes=args.num_nodes, dim=args.dim, input_dim=args.input_dim,
        min_thinking_steps=args.min_thinking_steps, settled_patience=args.settled_patience, device=device
    ).to(device)

    try:
        compiled_model = torch.compile(model, dynamic=True)
    except Exception:
        compiled_model = model

    bot_entries = []
    if not args.eval_only:
        opp_tokens = [t.strip().lower() for t in args.opponents.split(",") if t.strip()]
        if "pattbot" in opp_tokens:
            for p in [x.strip() for x in args.bot_ckpt.split(",") if x.strip()]:
                if os.path.exists(p):
                    bot_entries.append((os.path.splitext(os.path.basename(p))[0][:11], "pattbot", PattBotSparringPartner(ckpt_path=p, device=device)))
                else:
                    print(f"[Warning] Bot ckpt '{p}' not found, skipping.")
        if "random" in opp_tokens:
            bot_entries.append(("RandomBot", "random", None))

    sf_bot_id = None
    tracker_bot_names = [b[0] for b in bot_entries]
    if args.sf_interval > 0 and (shutil.which("stockfish") or os.path.exists("stockfish.exe")):
        sf_bot_id = len(tracker_bot_names)
        tracker_bot_names.append(f"SF@{args.sf_train_elo}")
    if not tracker_bot_names:
        tracker_bot_names = ["SelfPlay"]

    tracker = MultiBotStabilityTracker(
        bot_names=tracker_bot_names, num_hps=num_hps, agents_per_hp=args.agents_per_hp,
        ema_alpha=args.ema_alpha, window_len=args.var_window, var_penalty=args.stability_var_penalty,
        min_games_per_agent=args.min_games_per_agent, device=device
    )

    num_bots = len(bot_entries)
    schedule = [("sp", -1, True)] + [x for b_id in range(num_bots) for x in (("bot", b_id, False), ("bot", b_id, True))]
    num_modes = len(schedule)
    mode_is_sp = torch.tensor([s[0] == "sp" for s in schedule], dtype=torch.bool, device=device)
    mode_bot_id = torch.tensor([s[1] for s in schedule], dtype=torch.long, device=device)
    mode_ag_white = torch.tensor([s[2] for s in schedule], dtype=torch.bool, device=device)

    env = GuardrailedTorchChess(args.batch_size, device, halfmove_limit=args.halfmove_limit)
    dones, winners = torch.zeros(args.batch_size, dtype=torch.bool, device=device), torch.zeros(args.batch_size, dtype=torch.int8, device=device)
    match_modes = (torch.arange(args.batch_size, device=device) % num_modes).to(torch.long)

    agent_state, agent_output, agent_error, agent_lp = model.init_states(args.batch_size)
    agent_noise = hp_bank.noise_cap[model.hp_ids] * 0.50
    completed_games, batch_idx = (load_checkpoint(model, args.resume, agent_noise, agent_state, agent_output, agent_error, agent_lp, device) if args.resume else (1, 0))

    state_w, output_w, error_w, lp_w = agent_state.clone(), agent_output.clone(), agent_error.clone(), agent_lp.clone()
    state_b, output_b, error_b, lp_b = agent_state.clone(), agent_output.clone(), agent_error.clone(), agent_lp.clone()
    prev_tgt_w = torch.zeros((args.num_nodes, args.batch_size, args.dim), device=device)
    prev_tgt_b = torch.zeros((args.num_nodes, args.batch_size, args.dim), device=device)

    plies = torch.zeros(args.batch_size, dtype=torch.long, device=device)
    accum_losses = torch.zeros(args.batch_size, device=device)
    accum_variances = torch.zeros(args.batch_size, device=device)
    accum_fvu = torch.zeros(args.batch_size, device=device)
    fvu_steps = torch.zeros(args.batch_size, device=device)
    accum_thinks = torch.zeros(args.batch_size, device=device)
    loss_steps = torch.zeros(args.batch_size, device=device)

    sp_games = sp_draws = sf_round = 0
    bot_stats = [[0, 0, 0] for _ in range(num_bots)]
    b_plies, b_losses, b_fvus, b_thinks = [], [], [], []
    batch_start = time.time()

    print("=" * 100)
    print(" NODECHESS 24: 4096-WIDE SPLIT-WEIGHT HYPERPARAMETER SWEEP (MEDOID STABILITY & INVARIANT FVU)")
    print(f" Batch: {args.batch_size} ({num_hps} HPs x {args.agents_per_hp} agents/HP) | Target: {args.total_games:,} | MaxThink: {args.thinking_steps} | Device: {device}")
    print(f" Opponents: {[b[0] for b in bot_entries]}" + (f" + [SF@{args.sf_train_elo}]" if sf_bot_id is not None else ""))
    print(f" Stability Lambda: {args.stability_var_penalty} | EMA Alpha: {args.ema_alpha} | MinGames/Agent: {args.min_games_per_agent}")
    print("=" * 100)

    if not args.eval_only:
        while completed_games < args.total_games:
            active = ~dones
            l_mask = env.compute_legal_masks()
            actions = torch.zeros(args.batch_size, dtype=torch.long, device=device)

            slot_is_sp, slot_bot_id, slot_ag_white = mode_is_sp[match_modes], mode_bot_id[match_modes], mode_ag_white[match_modes]
            w_turn, b_turn = active & (env.players == 0), active & (env.players == 1)
            w_agent, b_agent = w_turn & (slot_is_sp | slot_ag_white), b_turn & (slot_is_sp | (~slot_ag_white))
            w_bot, b_bot = w_turn & (~slot_is_sp) & (~slot_ag_white), b_turn & (~slot_is_sp) & slot_ag_white

            for mask, sb, ob, eb, lb, pt_buf in [
                (w_agent, state_w, output_w, error_w, lp_w, prev_tgt_w),
                (b_agent, state_b, output_b, error_b, lp_b, prev_tgt_b),
            ]:
                if not mask.any():
                    continue
                idx = torch.where(mask)[0]
                e_in, th = env.get_obs(agent_noise)
                accum_variances[idx] += ((e_in[idx] - e_in[idx].mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1)

                acts, ns, no, ne, nl, loss, _, tc, raw_mse, cur_tgt = deliberate_and_train_ply(
                    compiled_model, e_in, th, sb, ob, eb, lb, idx, l_mask,
                    thinking_steps=args.thinking_steps, dust_grad_clip=args.dust_grad_clip
                )
                actions[idx] = acts
                sb[:, idx, :], ob[:, idx, :], eb[:, idx], lb[:, idx] = ns, no, ne, nl
                has_prev = loss_steps[idx] > 0
                if has_prev.any():
                    h_i = idx[has_prev]
                    tgt_delta = ((cur_tgt[:, has_prev, :] - pt_buf[:, h_i, :]) ** 2).mean(dim=(0, 2)) + 1e-6
                    accum_fvu[h_i] += torch.clamp(raw_mse[has_prev] / tgt_delta, max=10.0)
                    fvu_steps[h_i] += 1.0
                pt_buf[:, idx, :] = cur_tgt
                accum_losses[idx] += loss
                accum_thinks[idx] += tc.float()
                loss_steps[idx] += 1

            for bot_turn_mask, is_white in [(w_bot, True), (b_bot, False)]:
                if not bot_turn_mask.any():
                    continue
                for b_id, (_, kind, obj) in enumerate(bot_entries):
                    sub_mask = bot_turn_mask & (slot_bot_id == b_id)
                    if not sub_mask.any():
                        continue
                    idx = torch.where(sub_mask)[0]
                    actions[idx] = obj.get_action(
                        env.boards[idx], torch.full((len(idx),), is_white, dtype=torch.bool, device=device),
                        l_mask[idx], castling_rights=env.castling_rights[idx], temperature=args.bot_temp
                    ) if kind == "pattbot" else gpu_random_bot_action(l_mask[idx])

            dones, winners = env.step(actions, dones, winners, legal_mask=l_mask)
            plies[active] += 1
            over = (plies >= args.max_plies) & (~dones)
            if over.any():
                dones, winners = dones | over, torch.where(over, torch.tensor(3, dtype=torch.int8, device=device), winners)

            if dones.any():
                fin_i = torch.where(dones)[0]
                live_r2_loss = (accum_losses / torch.clamp(loss_steps, min=1.0)) / (accum_variances / torch.clamp(loss_steps, min=2.0) + 1e-4)
                agent_loss = torch.where(loss_steps > 0, live_r2_loss, agent_error.mean(dim=0))

                pools = [agent_state, agent_output, agent_error, agent_lp]
                _copy_pool(pools, [state_w, output_w, error_w, lp_w], dones & (~slot_is_sp) & slot_ag_white)
                _copy_pool(pools, [state_b, output_b, error_b, lp_b], dones & (~slot_is_sp) & (~slot_ag_white))

                sp_dones = dones & slot_is_sp
                if sp_dones.any():
                    resolve_fittest_agent_states(
                        sp_dones, winners, slot_is_sp, pools,
                        [state_w, output_w, error_w, lp_w], [state_b, output_b, error_b, lp_b],
                        agents_per_hp=args.agents_per_hp, agent_noise=agent_noise, agent_loss=agent_loss
                    )

                update_agent_somatic_noise(agent_noise, dones, winners, slot_is_sp, slot_ag_white, hp_bank.noise_cap, model.hp_ids, plies=plies)

                has_fvu = fvu_steps[fin_i] > 0
                if has_fvu.any():
                    fin_fvu = accum_fvu[fin_i[has_fvu]] / fvu_steps[fin_i[has_fvu]]
                    tracker.record_fvu(fin_i[has_fvu], fin_fvu)
                    b_fvus.extend(fin_fvu.tolist())

                fin_is_sp, fin_bot_id, fin_ag_w, fin_win = slot_is_sp[fin_i], slot_bot_id[fin_i], slot_ag_white[fin_i], winners[fin_i]
                for b_id in range(num_bots):
                    bm = (~fin_is_sp) & (fin_bot_id == b_id)
                    if not bm.any():
                        continue
                    bw, bagw = fin_win[bm], fin_ag_w[bm]
                    won = (bagw & (bw == 1)) | ((~bagw) & (bw == 2))
                    lost = (bagw & (bw == 2)) | ((~bagw) & (bw == 1))
                    drew = bw == 3
                    tracker.record_games(b_id, fin_i[bm], won, drew, lost, plies[fin_i[bm]])
                    bot_stats[b_id][0] += int(won.sum().item())
                    bot_stats[b_id][1] += int(lost.sum().item())
                    bot_stats[b_id][2] += int(drew.sum().item())

                if fin_is_sp.any():
                    sp_games += int(fin_is_sp.sum().item())
                    sp_draws += int((fin_win[fin_is_sp] == 3).sum().item())

                steps_fin = torch.clamp(loss_steps[fin_i], min=1.0)
                b_plies.extend(plies[fin_i].tolist())
                b_losses.extend((accum_losses[fin_i] / steps_fin).tolist())
                b_thinks.extend((accum_thinks[fin_i] / steps_fin).tolist())
                prev_completed = completed_games
                completed_games += fin_i.numel()

                if (completed_games // args.batch_size > prev_completed // args.batch_size) or completed_games >= args.total_games:
                    dt = time.time() - batch_start
                    bot_summary = " | ".join(
                        f"{bot_entries[b][0]}[W:{bot_stats[b][0]/max(1,sum(bot_stats[b]))*100:4.1f}% D:{bot_stats[b][2]/max(1,sum(bot_stats[b]))*100:4.1f}%]"
                        for b in range(num_bots)
                    )
                    print(
                        f"[BATCH {batch_idx:03d} | Games: {completed_games:06d}/{args.total_games:,}] "
                        f"{len(b_plies)/max(1e-3, dt):5.1f} g/s | {bot_summary} | "
                        f"SP-D: {(sp_draws/max(1,sp_games))*100:4.1f}% | Plies: {sum(b_plies)/max(1,len(b_plies)):4.1f} | "
                        f"Think: {sum(b_thinks)/max(1,len(b_thinks)):4.1f}/{args.thinking_steps} | "
                        f"Loss: {sum(b_losses)/max(1,len(b_losses)):.4f} | FVU: {sum(b_fvus)/max(1,len(b_fvus)):.3f}"
                    )
                    sp_games = sp_draws = 0
                    bot_stats = [[0, 0, 0] for _ in range(num_bots)]

                    if sf_bot_id is not None and (batch_idx % args.sf_interval == 0):
                        sf_idx = (torch.arange(num_hps, device=device) * args.agents_per_hp + ((sf_round + torch.arange(num_hps, device=device)) % args.agents_per_hp))[:args.sf_train_games]
                        sfn, sfs, sfo, sfe, sfl = run_stockfish_sweep_batch(
                            compiled_model, tracker, sf_bot_id, sf_idx,
                            agent_noise[sf_idx], agent_state[:, sf_idx, :], agent_output[:, sf_idx, :], agent_error[:, sf_idx], agent_lp[:, sf_idx],
                            sf_elo=args.sf_train_elo, sf_round=sf_round, thinking_steps=args.thinking_steps, num_workers=args.sf_workers, device=device
                        )
                        agent_noise[sf_idx], agent_state[:, sf_idx, :], agent_output[:, sf_idx, :], agent_error[:, sf_idx], agent_lp[:, sf_idx] = sfn, sfs, sfo, sfe, sfl
                        sf_round += 1

                    tracker.print_leaderboard(hp_bank, print_full_best=(batch_idx % args.sf_interval == 0))

                    if batch_idx % args.sf_interval == 0:
                        os.makedirs("out", exist_ok=True)
                        save_file = os.path.join("out", f"ckpt24({batch_idx}).pt")
                        raw_save_m = model._orig_mod if hasattr(model, "_orig_mod") else model
                        best_hp, _ = tracker.get_overall_best_hp()
                        torch.save({
                            'batch_idx': batch_idx + 1, 'completed_games': completed_games,
                            'model_state_dict': raw_save_m.state_dict(), 'best_hp_id': best_hp, 'best_hp_config': hp_bank.get_dict(best_hp),
                            'agent_noise': agent_noise.cpu(), 'agent_state': agent_state.cpu(),
                            'agent_output': agent_output.cpu(), 'agent_error': agent_error.cpu(), 'agent_lp': agent_lp.cpu(),
                        }, save_file)
                        print(f"  [Checkpoint Saved] -> {save_file}")

                    batch_idx += 1
                    b_plies, b_losses, b_fvus, b_thinks = [], [], [], []
                    batch_start = time.time()

                match_modes[dones] = (match_modes[dones] + 1) % num_modes
                env.reset(mask=dones)
                for sb, ob, eb, lb in [(state_w, output_w, error_w, lp_w), (state_b, output_b, error_b, lp_b)]:
                    sb[:, fin_i, :], ob[:, fin_i, :], eb[:, fin_i], lb[:, fin_i] = agent_state[:, fin_i, :], agent_output[:, fin_i, :], agent_error[:, fin_i], agent_lp[:, fin_i]
                prev_tgt_w[:, dones, :] = 0.0
                prev_tgt_b[:, dones, :] = 0.0
                plies[dones], accum_losses[dones], accum_variances[dones], accum_fvu[dones], fvu_steps[dones], accum_thinks[dones], loss_steps[dones], dones[dones], winners[dones] = 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0

    champion = run_stable_champion_tournament(
        compiled_model, tracker, hp_bank, agent_state, agent_output, agent_error, agent_lp, agent_noise,
        top_hps=args.top_hps_tourney, thinking_steps=args.thinking_steps, device=device
    )

    os.makedirs("out", exist_ok=True)
    champ_file = os.path.join("out", "champion24_agent.pt")
    raw_save_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save({
        'batch_idx': batch_idx, 'completed_games': completed_games, 'model_state_dict': raw_save_m.state_dict(),
        'champion': champion, 'agent_noise': agent_noise.cpu(), 'agent_state': agent_state.cpu(),
        'agent_output': agent_output.cpu(), 'agent_error': agent_error.cpu(), 'agent_lp': agent_lp.cpu(),
    }, champ_file)
    print(f"[Champion Checkpoint Saved] -> {champ_file} (Completed Games: {completed_games:,})")

    run_stockfish_gauntlet(
        compiled_model, champion, thinking_steps=args.thinking_steps,
        elo_levels=[int(x.strip()) for x in args.sf_gauntlet_elo.split(",") if x.strip()],
        games_per_tier=args.sf_gauntlet_games, num_workers=args.sf_workers, device=device
    )

# ==========================================
# 10. ARGPARSE CONFIGURATION
# ==========================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="NodeChess 24: 4K Split-Weight Hyperparameter Sweep")

    parser.add_argument("--total_games", type=int, default=100000)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--agents_per_hp", type=int, default=8, help="Independent-weight agents per hyperparameter config")
    parser.add_argument("--hp_seed", type=int, default=2026)
    parser.add_argument("--max_plies", type=int, default=300)
    parser.add_argument("--thinking_steps", type=int, default=32)
    parser.add_argument("--min_thinking_steps", type=int, default=2)
    parser.add_argument("--settled_patience", type=int, default=2)
    parser.add_argument("--top_hps_tourney", type=int, default=4)
    parser.add_argument("--sf_interval", type=int, default=10)
    parser.add_argument("--sf_train_games", type=int, default=512, help="Games per Stockfish sweep evaluation")
    parser.add_argument("--sf_train_elo", type=int, default=600)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true")

    parser.add_argument("--ema_alpha", type=float, default=0.05, help="EMA smoothing rate per bot outcome")
    parser.add_argument("--var_window", type=int, default=16, help="Recent history window size for temporal variance")
    parser.add_argument("--stability_var_penalty", type=float, default=1.0, help="CV damping multiplier on (TemporalStd + AgentStd)")
    parser.add_argument("--min_games_per_agent", type=int, default=8, help="Min games per agent before an HP is ranked as mature")

    parser.add_argument("--opponents", type=str, default="pattbot,random", help="Comma-separated bots: pattbot,random")
    parser.add_argument("--bot_ckpt", type=str, default="out/3m_drop_20e_bestval.pt", help="Comma-separated PattBot checkpoint path(s)")
    parser.add_argument("--bot_temp", type=float, default=0.0)

    parser.add_argument("--num_nodes", type=int, default=32)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--input_dim", type=int, default=64)
    parser.add_argument("--dust_grad_clip", type=float, default=1.0)

    parser.add_argument("--halfmove_limit", type=int, default=200)
    parser.add_argument("--sf_gauntlet_elo", type=str, default="400,800,1600,2000")
    parser.add_argument("--sf_gauntlet_games", type=int, default=250)
    parser.add_argument("--sf_workers", type=int, default=8)

    return parser.parse_args(argv)

if __name__ == "__main__":
    args = parse_args()
    torch.cuda.init()
    torch.set_float32_matmul_precision('high')
    run_agent_experiment(args)