import argparse
import glob
import math
import os
import re
import sys

import pygame
import torch
import torch.nn.functional as F

# ==========================================
# MODEL IMPORTS (with robust fallback)
# ==========================================
HAS_PATT = False
HAS_NODENET = False

try:
    from models.chess_bot import (
        DialecticPattChessBot,
        GuardrailedTorchChess as PattGuardrailedTorchChess,
    )
    HAS_PATT = True
except ImportError:
    try:
        from chess_bot import (
            DialecticPattChessBot,
            GuardrailedTorchChess as PattGuardrailedTorchChess,
        )
        HAS_PATT = True
    except ImportError:
        pass

try:
    from nodechess22 import (
        ChessNodeNet,
        GuardrailedTorchChess as NodeGuardrailedTorchChess,
    )
    HAS_NODENET = True
except ImportError:
    try:
        from models.nodenet.nodechess22 import (
            ChessNodeNet,
            GuardrailedTorchChess as NodeGuardrailedTorchChess,
        )
        HAS_NODENET = True
    except ImportError:
        pass

# ==========================================
# 0. CONFIGURATION & CONSTANTS
# ==========================================
WINDOW_WIDTH = 940
WINDOW_HEIGHT = 640
BOARD_SIZE = 640
SQUARE_SIZE = BOARD_SIZE // 8
SIDEBAR_WIDTH = WINDOW_WIDTH - BOARD_SIZE

LIGHT_SQ_COLOR = (240, 217, 181)
DARK_SQ_COLOR  = (181, 136, 99)
HIGHLIGHT_SRC  = (205, 210, 106)
HIGHLIGHT_DST  = (170, 162, 58)
CHECK_SQ_COLOR = (215, 75, 75)
LEGAL_DOT_CLR  = (100, 110, 64, 160)
BG_SIDEBAR     = (32, 33, 36)
TEXT_COLOR     = (220, 220, 220)
ACCENT_COLOR   = (76, 175, 80)
WARN_COLOR     = (244, 67, 54)

PIECE_GLYPHS = {
    0: "",
    1: "♙", 2: "♘", 3: "♗", 4: "♖", 5: "♕", 6: "♔",
    7: "♟", 8: "♞", 9: "♝", 10: "♜", 11: "♛", 12: "♚",
}

FILES = "abcdefgh"


def action_to_uci(act: int) -> str:
    f_sq = act // 64
    t_sq = act % 64
    return f"{FILES[f_sq % 8]}{(f_sq // 8) + 1}{FILES[t_sq % 8]}{(t_sq // 8) + 1}"


# ==========================================
# 1. CHECKPOINT LOADER
# ==========================================
def find_latest_nodenet_checkpoint():
    if os.path.exists("out/champion_agent.pt"):
        return "out/champion_agent.pt"
    ckpts = glob.glob("out/ckpt(*).pt")
    if not ckpts:
        return None

    def extract_idx(p):
        m = re.search(r"ckpt\((\d+)\)\.pt", p)
        return int(m.group(1)) if m else -1

    ckpts.sort(key=extract_idx)
    return ckpts[-1]


def find_default_checkpoint(model_type="auto"):
    if model_type in ("auto", "nodenet"):
        node_ckpt = find_latest_nodenet_checkpoint()
        if node_ckpt:
            return node_ckpt
    if model_type in ("auto", "patt"):
        for p in ("out/dialectic_patt_bot.pt", "out/3m_drop_20e_bestval.pt"):
            if os.path.exists(p):
                return p
    return None


def clean_state_dict(raw_state: dict) -> dict:
    cleaned = {}
    for k, v in raw_state.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if k.startswith("policy_head."):
            k = k[len("policy_head."):]
        cleaned[k] = v
    return cleaned


def detect_model_type(data, cleaned_state: dict) -> str:
    if isinstance(data, dict):
        if "config" in data or "thesis_engine.norm1.weight" in cleaned_state:
            return "patt"
        if "champion" in data or "router.w_rx" in cleaned_state or "w1.weight" in cleaned_state:
            return "nodenet"
    patt_prefixes = ("thesis_engine.", "antithesis_engine.", "rollout_layers.", "proj_from.", "piece_embed.")
    if any(k.startswith(patt_prefixes) for k in cleaned_state):
        return "patt"
    return "nodenet"


def load_agent(device, checkpoint_path=None, requested_type="auto"):
    if checkpoint_path is None:
        checkpoint_path = find_default_checkpoint(requested_type)

    data = None
    cleaned_state = {}
    detected_type = requested_type
    champ_meta = None

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[+] Loading model checkpoint from: {checkpoint_path}")
        data = torch.load(checkpoint_path, map_location=device, weights_only=False)
        raw_state = data["model_state_dict"] if isinstance(data, dict) and "model_state_dict" in data else data
        cleaned_state = clean_state_dict(raw_state)
        if isinstance(data, dict) and "champion" in data:
            champ_meta = data["champion"]
        if requested_type == "auto":
            detected_type = detect_model_type(data, cleaned_state)
    else:
        if requested_type == "auto":
            detected_type = "nodenet" if HAS_NODENET else "patt"
        print(f"[!] No checkpoint found. Running randomly initialized '{detected_type}' agent.")

    if detected_type == "patt":
        if not HAS_PATT:
            raise ImportError("Could not import DialecticPattChessBot from chess_bot.py")

        cfg = data.get("config", {}) if isinstance(data, dict) else {}
        dim = cfg.get("dim", 128)
        num_heads = cfg.get("num_heads", 8 if dim >= 128 else (6 if dim == 96 else 4))
        head_dim = cfg.get(
            "head_dim",
            cleaned_state["proj_from.weight"].shape[0] if "proj_from.weight" in cleaned_state else (dim // num_heads),
        )
        untie_rollout = cfg.get(
            "untie_rollout",
            any(k.startswith("rollout_layers.") for k in cleaned_state) if cleaned_state else True,
        )
        use_linear_biases = cfg.get("use_linear_biases", "bias_from.weight" in cleaned_state if cleaned_state else False)
        use_geo_offset_bias = cfg.get("use_geo_offset_bias", "geo_table" in cleaned_state if cleaned_state else True)

        model = DialecticPattChessBot(
            dim=dim,
            num_patt_tokens=cfg.get("num_patt_tokens", cfg.get("num_tokens", 256)),
            rollout_steps=cfg.get("rollout_steps", 6),
            num_heads=num_heads,
            head_dim=head_dim,
            untie_rollout=untie_rollout,
            use_linear_biases=use_linear_biases,
            use_geo_offset_bias=use_geo_offset_bias,
        ).to(device)

        if cleaned_state:
            model.load_state_dict(cleaned_state, strict=False)
            print(f"[+] Loaded DialecticPattChessBot (dim={dim}, heads={num_heads}, untied={untie_rollout})")

        model.eval()
        env = PattGuardrailedTorchChess(batch_size=1, device=device, halfmove_limit=100)
        return model, env, "patt", None

    elif detected_type == "nodenet":
        if not HAS_NODENET:
            raise ImportError("Could not import ChessNodeNet from nodechess22.py")

        # NodeChess22 architecture defaults: 32 nodes, 32 dim, 64-dim board input
        model = ChessNodeNet(
            num_nodes=32,
            dim=32,
            input_dim=64,
            rank_k=16,
            spatial_sigma=2.5,
            action_logit_scale=3.0,
            lp_alpha=0.45,
            device=device,
        ).to(device)

        if cleaned_state:
            model.load_state_dict(cleaned_state, strict=False)
            model.normalize_sensory_weight()
            model.w1.normalize_weight()
            model.router.normalize_weights()
            model.normalize_motor_heads()
            batch_idx = data.get("batch_idx", "?") if isinstance(data, dict) else "?"
            print(f"[+] Loaded NodeChess22 (Batch Index: {batch_idx})")

        model.eval()
        env = NodeGuardrailedTorchChess(batch_size=1, device=device, halfmove_limit=100)
        return model, env, "nodenet", champ_meta

    else:
        raise ValueError(f"Unknown model type: {detected_type}")


# ==========================================
# 2. PYGAME GUI ENGINE
# ==========================================
class ChessGUI:
    def __init__(
        self,
        human_plays_white=True,
        thinking_steps=32,
        ckpt_path=None,
        model_type="auto",
        temperature=0.0,
        use_mercy=False,
    ):
        pygame.init()
        pygame.font.init()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))

        self.human_plays_white = human_plays_white
        self.view_white = human_plays_white
        self.thinking_steps = thinking_steps
        self.temperature = temperature
        self.use_mercy = use_mercy
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_piece = pygame.font.SysFont(["segoeuisymbol", "dejavusans", "applesymbols", "arial"], 52)
        self.font_coord = pygame.font.SysFont("helvetica", 12, bold=True)
        self.font_ui = pygame.font.SysFont("helvetica", 15)
        self.font_ui_bold = pygame.font.SysFont("helvetica", 17, bold=True)
        self.font_title = pygame.font.SysFont("helvetica", 20, bold=True)

        # Agent & Environment
        self.model, self.env, self.model_type, self.champ_meta = load_agent(
            self.device, checkpoint_path=ckpt_path, requested_type=model_type
        )
        title_name = "Dialectic PATT Chess" if self.model_type == "patt" else "NodeChess22 Swarm"
        pygame.display.set_caption(f"{title_name} vs Human")

        self.reset_game()

    def reset_game(self):
        self.env.reset()
        self.dones = torch.zeros(1, dtype=torch.bool, device=self.device)
        self.winners = torch.zeros(1, dtype=torch.int8, device=self.device)

        if self.model_type == "nodenet":
            if self.champ_meta is not None:
                self.state = self.champ_meta["state"].to(self.device).clone()
                self.output = self.champ_meta["output"].to(self.device).clone()
                self.err_ema = self.champ_meta["error_ema"].to(self.device).clone()
                self.lp_ema = self.champ_meta["lp_ema"].to(self.device).clone()
                self.agent_noise = self.champ_meta["noise"].to(self.device).clone()
            else:
                self.state, self.output, self.err_ema, self.lp_ema = self.model.init_states(batch_size=1)
                self.agent_noise = torch.tensor([0.001], device=self.device)
        else:
            self.state = self.output = self.err_ema = self.lp_ema = self.agent_noise = None

        self.selected_sq = None
        self.valid_destinations = []
        self.last_move = None
        self.last_omega = 0.0
        self.last_threat = 0.0
        self.top_candidates = []
        self.policy_entropy = 0.0
        self.term_reason = ""
        self.ply_count = 0

    def sq_to_screen(self, r, c):
        if self.view_white:
            sx = c * SQUARE_SIZE
            sy = (7 - r) * SQUARE_SIZE
        else:
            sx = (7 - c) * SQUARE_SIZE
            sy = r * SQUARE_SIZE
        return sx, sy

    def screen_to_sq(self, x, y):
        if x >= BOARD_SIZE or x < 0 or y < 0 or y >= BOARD_SIZE:
            return None, None
        c_disp = x // SQUARE_SIZE
        r_disp = y // SQUARE_SIZE
        return (7 - r_disp, c_disp) if self.view_white else (r_disp, 7 - c_disp)

    def get_legal_actions_dict(self):
        legal_mask = self.env.compute_legal_masks()[0]
        legal_indices = torch.nonzero(legal_mask > -1e8).squeeze(-1).tolist()
        moves_by_from = {}
        for act in legal_indices:
            moves_by_from.setdefault(act // 64, []).append(act % 64)
        return moves_by_from

    def _check_terminal(self, step_dones=None, step_winners=None):
        legal_mask = self.env.compute_legal_masks()
        has_legals = (legal_mask[0] > -1e8).any().item()

        if not has_legals:
            self.dones[0] = True
            in_chk = self.env.is_in_check(self.env.players, self.env.boards)[0].item()
            if in_chk:
                self.winners[0] = 2 if self.env.players[0].item() == 0 else 1
                self.term_reason = "Checkmate"
            else:
                self.winners[0] = 3
                self.term_reason = "Stalemate"
            return True

        if step_dones is not None and step_dones[0].item():
            w = step_winners[0].item()
            if w == 3:
                self.dones[0] = True
                self.winners[0] = 3
                self.term_reason = "Draw (Clock/Rep)"
                return True
            elif self.use_mercy:
                self.dones[0] = True
                self.winners[0] = w
                self.term_reason = "Material Resignation"
                return True

        return False

    def step_agent(self):
        legal_mask = self.env.compute_legal_masks()
        if not (legal_mask[0] > -1e8).any().item():
            self._check_terminal()
            return

        with torch.no_grad():
            if self.model_type == "patt":
                is_w = (self.env.players == 0)
                logits = self.model(
                    self.env.boards,
                    is_w,
                    castling_rights=self.env.castling_rights,
                    legal_mask=legal_mask,
                )[0]
            else:
                env_input, threat = self.env.get_obs(self.agent_noise)
                self.last_threat = float(threat[0].item())

                # NodeChess22 thinking steps executed within model.forward
                _, ns, no, ne, nl, omega, _ = self.model(
                    env_input, threat, self.state, self.output, self.err_ema, self.lp_ema,
                    thinking_steps=self.thinking_steps
                )
                self.state, self.output, self.err_ema, self.lp_ema = ns, no, ne, nl
                self.last_omega = omega.mean().item() if isinstance(omega, torch.Tensor) else float(omega)
                logits = self.model.get_action_logits(self.state)[0] + legal_mask[0]

            probs = F.softmax(logits.float(), dim=-1)
            valid_probs = probs[probs > 1e-9]
            self.policy_entropy = -(valid_probs * valid_probs.log()).sum().item()

            k = min(3, int((legal_mask[0] > -1e8).sum().item()))
            top_p, top_idx = torch.topk(probs, k=k)
            self.top_candidates = [
                (action_to_uci(idx.item()), p.item())
                for idx, p in zip(top_idx, top_p)
            ]

            if self.temperature <= 1e-4:
                act = torch.argmax(logits).item()
            else:
                samp_probs = F.softmax(logits.float() / self.temperature, dim=-1)
                act = torch.multinomial(samp_probs, num_samples=1).item()

        self.last_move = (act // 64, act % 64)
        step_dones, step_winners = self.env.step(
            torch.tensor([act], device=self.device), self.dones.clone(), self.winners.clone(), legal_mask=legal_mask
        )
        self.ply_count += 1
        self._check_terminal(step_dones, step_winners)

    def handle_human_click(self, r, c):
        if r is None or self.dones[0].item():
            return

        clicked_sq = r * 8 + c
        legal_moves = self.get_legal_actions_dict()

        if self.selected_sq is not None:
            if clicked_sq in self.valid_destinations:
                act = self.selected_sq * 64 + clicked_sq
                self.last_move = (self.selected_sq, clicked_sq)
                l_mask = self.env.compute_legal_masks()
                step_dones, step_winners = self.env.step(
                    torch.tensor([act], device=self.device), self.dones.clone(), self.winners.clone(), legal_mask=l_mask
                )
                self.ply_count += 1
                self.selected_sq = None
                self.valid_destinations = []
                self._check_terminal(step_dones, step_winners)
                return

            if clicked_sq in legal_moves:
                self.selected_sq = clicked_sq
                self.valid_destinations = legal_moves[clicked_sq]
                return

            self.selected_sq = None
            self.valid_destinations = []
        else:
            if clicked_sq in legal_moves:
                self.selected_sq = clicked_sq
                self.valid_destinations = legal_moves[clicked_sq]

    def draw_board(self):
        board_tensor = self.env.boards[0]
        turn_player = int(self.env.players[0].item())
        in_chk = self.env.is_in_check(self.env.players, self.env.boards)[0].item()
        king_val = 6 if turn_player == 0 else 12

        for r in range(8):
            for c in range(8):
                sx, sy = self.sq_to_screen(r, c)
                sq_idx = r * 8 + c
                is_light = (r + c) % 2 != 0

                color = LIGHT_SQ_COLOR if is_light else DARK_SQ_COLOR

                if self.last_move and sq_idx in self.last_move:
                    color = HIGHLIGHT_DST if sq_idx == self.last_move[1] else HIGHLIGHT_SRC
                if sq_idx == self.selected_sq:
                    color = HIGHLIGHT_SRC

                p = int(board_tensor[r, c].item())
                if in_chk and p == king_val:
                    color = CHECK_SQ_COLOR

                pygame.draw.rect(self.screen, color, (sx, sy, SQUARE_SIZE, SQUARE_SIZE))

                coord_clr = DARK_SQ_COLOR if is_light else LIGHT_SQ_COLOR
                if (self.view_white and c == 0) or (not self.view_white and c == 7):
                    lbl = self.font_coord.render(str(r + 1), True, coord_clr)
                    self.screen.blit(lbl, (sx + 4, sy + 3))
                if (self.view_white and r == 0) or (not self.view_white and r == 7):
                    lbl = self.font_coord.render(FILES[c], True, coord_clr)
                    self.screen.blit(lbl, (sx + SQUARE_SIZE - 12, sy + SQUARE_SIZE - 16))

                if sq_idx in self.valid_destinations:
                    dot_surface = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
                    pygame.draw.circle(dot_surface, LEGAL_DOT_CLR, (SQUARE_SIZE // 2, SQUARE_SIZE // 2), 12)
                    self.screen.blit(dot_surface, (sx, sy))

                if p != 0:
                    glyph = PIECE_GLYPHS[p]
                    cx, cy = sx + SQUARE_SIZE // 2, sy + SQUARE_SIZE // 2
                    if p <= 6:
                        shadow_surf = self.font_piece.render(glyph, True, (40, 40, 40))
                        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            s_rect = shadow_surf.get_rect(center=(cx + dx, cy + dy))
                            self.screen.blit(shadow_surf, s_rect)
                        p_color = (255, 255, 255)
                    else:
                        p_color = (20, 20, 20)

                    text_surf = self.font_piece.render(glyph, True, p_color)
                    rect = text_surf.get_rect(center=(cx, cy))
                    self.screen.blit(text_surf, rect)

    def draw_sidebar(self):
        sidebar_rect = pygame.Rect(BOARD_SIZE, 0, SIDEBAR_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, BG_SIDEBAR, sidebar_rect)

        x_margin = BOARD_SIZE + 20
        y = 22

        title = "Dialectic PATT Chess" if self.model_type == "patt" else "NodeChess22 Swarm"
        self.screen.blit(self.font_title.render(title, True, (255, 255, 255)), (x_margin, y))
        y += 38

        turn_white = (self.env.players[0].item() == 0)
        is_human_turn = (turn_white == self.human_plays_white)
        turn_text = "White to Move" if turn_white else "Black to Move"
        in_chk = self.env.is_in_check(self.env.players, self.env.boards)[0].item()
        if in_chk and not self.dones[0].item():
            turn_text += " (CHECK)"
        turn_clr = ACCENT_COLOR if is_human_turn else (100, 180, 255)
        self.screen.blit(self.font_ui_bold.render(turn_text, True, turn_clr), (x_margin, y))
        y += 26

        role_str = f"You: {'White' if self.human_plays_white else 'Black'} | Temp: {self.temperature:.2f}"
        self.screen.blit(self.font_ui.render(role_str, True, (180, 180, 180)), (x_margin, y))
        y += 32

        self.screen.blit(self.font_ui_bold.render("--- Telemetry ---", True, (160, 160, 160)), (x_margin, y))
        y += 24

        self.screen.blit(self.font_ui.render(f"Ply: {self.ply_count}", True, TEXT_COLOR), (x_margin, y))
        y += 21

        halfmove = int(self.env.halfmove_clock[0].item())
        self.screen.blit(self.font_ui.render(f"50-Move Clock: {halfmove}/100", True, TEXT_COLOR), (x_margin, y))
        y += 21

        if hasattr(self.env, "get_material"):
            wm, bm = self.env.get_material()
            mat_diff = (wm[0] - bm[0]).item() / 100.0
            mat_str = f"Material (W-B): {mat_diff:+.1f}"
            self.screen.blit(self.font_ui.render(mat_str, True, TEXT_COLOR), (x_margin, y))
            y += 21

        if self.last_move:
            lm_str = f"Last Move: {action_to_uci(self.last_move[0] * 64 + self.last_move[1])}"
            self.screen.blit(self.font_ui.render(lm_str, True, TEXT_COLOR), (x_margin, y))
            y += 24

        self.screen.blit(
            self.font_ui.render(f"Policy Entropy: {self.policy_entropy:.3f}", True, TEXT_COLOR),
            (x_margin, y),
        )
        y += 22

        if self.top_candidates:
            self.screen.blit(self.font_ui_bold.render("Bot Top Moves:", True, (160, 160, 160)), (x_margin, y))
            y += 20
            for uci_m, prob in self.top_candidates:
                self.screen.blit(
                    self.font_ui.render(f"  {uci_m}   {prob * 100:5.1f}%", True, TEXT_COLOR),
                    (x_margin, y),
                )
                y += 18
            y += 6

        if self.model_type == "nodenet":
            if hasattr(self.env, "history_len"):
                rep_count = int(self.env.history_len[0].item())
                self.screen.blit(
                    self.font_ui.render(f"Rep Window Len: {rep_count}", True, TEXT_COLOR),
                    (x_margin, y),
                )
                y += 20

            self.screen.blit(
                self.font_ui.render(f"Somatic Stress (H): {self.last_threat:.4f}", True, TEXT_COLOR),
                (x_margin, y),
            )
            y += 18
            bar_w, bar_h = 200, 10
            pygame.draw.rect(self.screen, (60, 60, 60), (x_margin, y, bar_w, bar_h))
            fill_w = int(bar_w * min(1.0, self.last_threat / 0.03))
            pygame.draw.rect(self.screen, WARN_COLOR if self.last_threat > 0.02 else ACCENT_COLOR, (x_margin, y, fill_w, bar_h))
            y += 20

            self.screen.blit(
                self.font_ui.render(f"Epistemic Drive (Ω): {self.last_omega:.4f}", True, TEXT_COLOR),
                (x_margin, y),
            )
            y += 24

        if self.dones[0].item():
            y = max(y + 10, 440)
            w = self.winners[0].item()
            if w == 1:
                res_txt, res_clr = "WHITE WINS!", (255, 215, 0)
            elif w == 2:
                res_txt, res_clr = "BLACK WINS!", (255, 215, 0)
            else:
                res_txt, res_clr = "DRAW!", (200, 200, 200)

            self.screen.blit(self.font_title.render(res_txt, True, res_clr), (x_margin, y))
            y += 26
            if self.term_reason:
                self.screen.blit(self.font_ui.render(f"({self.term_reason})", True, res_clr), (x_margin, y))

        y = WINDOW_HEIGHT - 90
        for line in (
            "R: Restart Game",
            "F: Flip Board View",
            "S: Switch Sides & Restart",
            "T: Toggle Temp (0.0 / 0.25)",
        ):
            self.screen.blit(self.font_ui.render(line, True, (150, 150, 150)), (x_margin, y))
            y += 20

    def run(self):
        running = True
        while running:
            self.clock.tick(60)

            turn_white = (self.env.players[0].item() == 0)
            is_bot_turn = (turn_white != self.human_plays_white) and not self.dones[0].item()

            if is_bot_turn:
                self.draw_board()
                self.draw_sidebar()
                pygame.display.flip()
                self.step_agent()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self.reset_game()
                    elif event.key == pygame.K_f:
                        self.view_white = not self.view_white
                    elif event.key == pygame.K_s:
                        self.human_plays_white = not self.human_plays_white
                        self.view_white = self.human_plays_white
                        self.reset_game()
                    elif event.key == pygame.K_t:
                        self.temperature = 0.25 if self.temperature == 0.0 else 0.0

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if not is_bot_turn:
                        mx, my = pygame.mouse.get_pos()
                        r, c = self.screen_to_sq(mx, my)
                        self.handle_human_click(r, c)

            self.draw_board()
            self.draw_sidebar()
            pygame.display.flip()

        pygame.quit()
        sys.exit()


def parse_args():
    parser = argparse.ArgumentParser(description="Play Chess against NodeChess22 Swarm or DialecticPattChessBot")
    parser.add_argument("pos_side", nargs="?", choices=["white", "black"], help="Optional positional side (white/black)")
    parser.add_argument("pos_ckpt", nargs="?", help="Optional positional checkpoint path")
    parser.add_argument("--side", choices=["white", "black"], default=None, help="Side for human player")
    parser.add_argument("--ckpt", type=str, default="champion_agent.pt", help="Path to model checkpoint")
    parser.add_argument("--model", choices=["auto", "patt", "nodenet"], default="auto", help="Model architecture")
    parser.add_argument("--temp", type=float, default=0.0, help="Bot sampling temperature (0.0 = greedy)")
    parser.add_argument("--thinking-steps", type=int, default=32, help="Recurrent steps (NodeNet only)")
    parser.add_argument("--mercy", action="store_true", help="Enable +1200cp early material resignation rule")
    args = parser.parse_args()

    side = args.side or args.pos_side or "white"
    ckpt = args.ckpt or args.pos_ckpt
    return side, ckpt, args.model, args.temp, args.thinking_steps, args.mercy


if __name__ == "__main__":
    side, ckpt, model_type, temp, thinking_steps, use_mercy = parse_args()
    gui = ChessGUI(
        human_plays_white=(side == "white"),
        thinking_steps=thinking_steps,
        ckpt_path=ckpt,
        model_type=model_type,
        temperature=temp,
        use_mercy=use_mercy,
    )
    gui.run()