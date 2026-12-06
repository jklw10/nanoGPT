import argparse
import glob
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
HAS_NODE26 = False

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
    import models.nodenet.nodechess26 as nc26
    HAS_NODE26 = True
except ImportError:
    try:
        import nodechess26 as nc26
        HAS_NODE26 = True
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
MUTED_COLOR    = (155, 155, 155)

PIECE_GLYPHS = {
    0: "",
    1: "♙", 2: "♘", 3: "♗", 4: "♖", 5: "♕", 6: "♔",
    7: "♟", 8: "♞", 9: "♝", 10: "♜", 11: "♛", 12: "♚",
}

FILES = "abcdefgh"
NODE26_AGENT_PARAM_KEYS = (
    "sensory_weight",
    "w1.weight",
    "router.w_rx",
    "router.w_tx",
    "motor_enc_from",
    "motor_enc_to",
)


def action_to_uci(act: int) -> str:
    f_sq = act // 64
    t_sq = act % 64
    return f"{FILES[f_sq % 8]}{(f_sq // 8) + 1}{FILES[t_sq % 8]}{(t_sq // 8) + 1}"


# ==========================================
# 1. CHECKPOINT LOADER
# ==========================================
def find_latest_node26_checkpoint():
    for p in ("out/champion24_agent.pt", "champion24_agent.pt"):
        if os.path.exists(p):
            return p
    ckpts = glob.glob("out/ckpt24(*).pt")
    if ckpts:
        ckpts.sort(key=lambda p: int(re.search(r"ckpt24\((\d+)\)\.pt", p).group(1)))
        return ckpts[-1]
    return None


def find_latest_nodenet_checkpoint():
    for p in ("out/champion_agent.pt", "champion_agent.pt"):
        if os.path.exists(p):
            return p
    ckpts = glob.glob("out/ckpt(*).pt")
    if not ckpts:
        return None

    def extract_idx(p):
        m = re.search(r"ckpt\((\d+)\)\.pt", p)
        return int(m.group(1)) if m else -1

    ckpts.sort(key=extract_idx)
    return ckpts[-1]


def find_default_checkpoint(model_type="auto"):
    if model_type in ("auto", "node26"):
        n26_ckpt = find_latest_node26_checkpoint()
        if n26_ckpt:
            return n26_ckpt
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
        if "hp.w1_slope" in cleaned_state or "hp_ids" in cleaned_state or (
            "w1.weight" in cleaned_state and cleaned_state["w1.weight"].ndim == 4
        ):
            return "node26"
        if "champion" in data or "router.w_rx" in cleaned_state or "w1.weight" in cleaned_state:
            return "nodenet"
    patt_prefixes = ("thesis_engine.", "antithesis_engine.", "rollout_layers.", "proj_from.", "piece_embed.")
    if any(k.startswith(patt_prefixes) for k in cleaned_state):
        return "patt"
    return "node26" if HAS_NODE26 else "nodenet"


def _resolve_node26_slot(ckpt, ckpt_B: int, ckpt_k: int, req_slot=None, req_hp=None) -> int:
    if req_slot is not None:
        return max(0, min(ckpt_B - 1, int(req_slot)))
    if req_hp is not None:
        return max(0, min(ckpt_B - 1, int(req_hp) * ckpt_k))
    if isinstance(ckpt, dict):
        champ = ckpt.get("champion")
        if isinstance(champ, dict) and "slot_id" in champ:
            return max(0, min(ckpt_B - 1, int(champ["slot_id"])))
        if "best_hp_id" in ckpt:
            return max(0, min(ckpt_B - 1, int(ckpt["best_hp_id"]) * ckpt_k))
    return 0


def load_agent(device, checkpoint_path=None, requested_type="auto", req_slot=None, req_hp=None):
    if checkpoint_path is None:
        checkpoint_path = find_default_checkpoint(requested_type)
    elif HAS_NODE26 and checkpoint_path.lower() in ("latest", "champion"):
        resolved = nc26.resolve_checkpoint_path(checkpoint_path)
        if resolved:
            checkpoint_path = resolved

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
        elif requested_type == "nodenet" and (
            "hp.w1_slope" in cleaned_state or ("w1.weight" in cleaned_state and cleaned_state["w1.weight"].ndim == 4)
        ):
            detected_type = "node26"
    else:
        if requested_type == "auto":
            detected_type = "node26" if HAS_NODE26 else ("nodenet" if HAS_NODENET else "patt")
        print(f"[!] No checkpoint found ({checkpoint_path}). Running randomly initialized '{detected_type}' agent.")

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

    elif detected_type == "node26":
        if not HAS_NODE26:
            raise ImportError("Could not import nodechess26 from models/nodenet/nodechess26.py")

        if cleaned_state and "w1.weight" in cleaned_state:
            ckpt_B = int(cleaned_state["w1.weight"].shape[0])
            ckpt_N = int(cleaned_state["w1.weight"].shape[1])
            ckpt_D = int(cleaned_state["w1.weight"].shape[2])
            ckpt_num_hps = int(cleaned_state["hp.w1_slope"].shape[0]) if "hp.w1_slope" in cleaned_state else 1
            ckpt_k = max(1, ckpt_B // ckpt_num_hps)
            ckpt_in = int(cleaned_state["sensory_weight"].shape[1]) if "sensory_weight" in cleaned_state else 64
        else:
            ckpt_B, ckpt_N, ckpt_D, ckpt_num_hps, ckpt_k, ckpt_in = 1, 32, 32, 1, 1, 64

        slot_id = _resolve_node26_slot(data, ckpt_B, ckpt_k, req_slot=req_slot, req_hp=req_hp)
        hp_id = slot_id // ckpt_k

        hp_bank = nc26.HyperParamBank(nc26.HP_SPECS, num_hps=ckpt_num_hps, seed=2026, device=device)
        # Instantiate batch_size=1 SplitChessNodeNet for the selected agent slot so online DUST runs at 1x cost
        model = nc26.SplitChessNodeNet(
            batch_size=1,
            agents_per_hp=1,
            hp_bank=hp_bank,
            num_nodes=ckpt_N,
            dim=ckpt_D,
            input_dim=ckpt_in,
            min_thinking_steps=2,
            settled_patience=2,
            crust_min_ratio=0.25,
            device=device,
        ).to(device)
        model.hp_ids.fill_(hp_id)

        if cleaned_state:
            sliced_sd = {}
            for k, v in cleaned_state.items():
                if k == "hp_ids":
                    continue
                if k in NODE26_AGENT_PARAM_KEYS and v.shape[0] == ckpt_B:
                    sliced_sd[k] = v[slot_id:slot_id + 1]
                else:
                    sliced_sd[k] = v
            model.load_state_dict(sliced_sd, strict=False)
            model.spatial_affinity.copy_(nc26.rbf_spatial_affinity_2d(model.hp.spatial_sigma, device=device))
            model.sync_fp16_weights()

        base_bufs = None
        base_noise = None
        if isinstance(data, dict) and "agent_state" in data and slot_id < data["agent_state"].shape[1]:
            base_bufs = nc26.AgentBuffers(
                data["agent_state"][:, slot_id:slot_id + 1, :].to(device).clone(),
                data["agent_output"][:, slot_id:slot_id + 1, :].to(device).clone(),
                data["agent_error"][:, slot_id:slot_id + 1].to(device).clone(),
                data["agent_lp"][:, slot_id:slot_id + 1].to(device).clone(),
            )
            if "agent_noise" in data and slot_id < data["agent_noise"].shape[0]:
                base_noise = data["agent_noise"][slot_id:slot_id + 1].to(device).clone()
        elif isinstance(champ_meta, dict) and "state" in champ_meta:
            base_bufs = nc26.AgentBuffers(
                champ_meta["state"].to(device).clone(),
                champ_meta["output"].to(device).clone(),
                champ_meta["error_ema"].to(device).clone(),
                champ_meta["lp_ema"].to(device).clone(),
            )
            if "noise" in champ_meta:
                base_noise = champ_meta["noise"].to(device).clone()

        if base_bufs is None:
            base_bufs = model.init_states(1)
        if base_noise is None:
            base_noise = hp_bank.noise_cap[model.hp_ids] * 0.55

        meta = {
            "slot_id": slot_id,
            "hp_id": hp_id,
            "base_bufs": base_bufs,
            "base_noise": base_noise,
            "batch_idx": data.get("batch_idx", "?") if isinstance(data, dict) else "?",
        }
        print(
            f"[+] Loaded NodeChess26 (Slot #{slot_id} | HP#{hp_id:03d} | Batch: {meta['batch_idx']} | "
            f"Noise: {base_noise.item():.4f})"
        )
        model.eval()
        env = nc26.GuardrailedTorchChess(batch_size=1, device=device, halfmove_limit=200)
        return model, env, "node26", meta

    elif detected_type == "nodenet":
        if not HAS_NODENET:
            raise ImportError("Could not import ChessNodeNet from nodechess22.py")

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
        slot_id=None,
        hp_id=None,
        enable_dust=True,
        mirror_learning=True,
        dust_grad_clip=1.0,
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
        self.enable_dust = enable_dust
        self.mirror_learning = mirror_learning
        self.dust_grad_clip = dust_grad_clip
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_piece = pygame.font.SysFont(["segoeuisymbol", "dejavusans", "applesymbols", "arial"], 52)
        self.font_coord = pygame.font.SysFont("helvetica", 12, bold=True)
        self.font_ui = pygame.font.SysFont("helvetica", 14)
        self.font_ui_bold = pygame.font.SysFont("helvetica", 16, bold=True)
        self.font_title = pygame.font.SysFont("helvetica", 19, bold=True)

        # Agent & Environment
        self.model, self.env, self.model_type, self.meta = load_agent(
            self.device, checkpoint_path=ckpt_path, requested_type=model_type,
            req_slot=slot_id, req_hp=hp_id,
        )

        if self.model_type == "patt":
            title_name = "Dialectic PATT Chess"
        elif self.model_type == "node26":
            title_name = f"NodeChess26 Online Swarm (HP#{self.meta['hp_id']:03d} S#{self.meta['slot_id']})"
        else:
            title_name = "NodeChess22 Swarm"
        pygame.display.set_caption(f"{title_name} vs Human")

        self.session_wdl = [0, 0, 0]  # [Bot Wins, Draws, Bot Losses]
        self.dust_updates_count = 0
        self.mir_hits = 0
        self.mir_total = 0

        if self.model_type == "node26":
            self.base_bufs = self.meta["base_bufs"]
            self.base_noise = self.meta["base_noise"]

        self.reset_game()

    def reset_game(self):
        self.env.reset()
        self.dones = torch.zeros(1, dtype=torch.bool, device=self.device)
        self.winners = torch.zeros(1, dtype=torch.int8, device=self.device)

        if self.model_type == "node26":
            self.bufs = self.base_bufs.clone()
            self.mir_bufs = self.base_bufs.clone()
            self.eligs = nc26.EligBuffers.zeros(1, self.device)
            self.agent_noise = self.base_noise.clone()
            self.state = self.output = self.err_ema = self.lp_ema = None
        elif self.model_type == "nodenet":
            if self.meta is not None:
                self.state = self.meta["state"].to(self.device).clone()
                self.output = self.meta["output"].to(self.device).clone()
                self.err_ema = self.meta["error_ema"].to(self.device).clone()
                self.lp_ema = self.meta["lp_ema"].to(self.device).clone()
                self.agent_noise = self.meta["noise"].to(self.device).clone()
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
        self.last_think_steps = 0
        self.last_loss = 0.0
        self.last_mir_pred = None
        self.last_mir_actual = None
        self.last_mir_fvu = None
        self.top_candidates = []
        self.policy_entropy = 0.0
        self.term_reason = ""
        self.ply_count = 0
        self._game_finalized = False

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

    def _finalize_game_if_needed(self):
        if self._game_finalized or not self.dones[0].item():
            return
        self._game_finalized = True

        w = int(self.winners[0].item())
        bot_is_white = not self.human_plays_white
        if w == 3:
            self.session_wdl[1] += 1
        elif (w == 1 and bot_is_white) or (w == 2 and not bot_is_white):
            self.session_wdl[0] += 1
        elif w in (1, 2):
            self.session_wdl[2] += 1

        if self.model_type == "node26" and self.enable_dust:
            with torch.no_grad():
                ag_is_white = torch.tensor([bot_is_white], dtype=torch.bool, device=self.device)
                ag_won, _, ag_lost = nc26.compute_wdl_masks(self.winners, ag_is_white)
                term_sig = torch.where(ag_won, -1.0, torch.where(ag_lost, 1.0, 0.0))
                eff_lr = torch.where(term_sig != 0, self.model.hp.motor_dust_lr[self.model.hp_ids], 0.0)
                nc26._apply_motor_update(
                    self.model, None, term_sig.view(-1, 1, 1),
                    self.eligs.mf, self.eligs.mt, eff_lr, self.dust_grad_clip,
                )
                nc26.update_agent_somatic_noise(
                    self.agent_noise, self.dones, self.winners,
                    torch.zeros(1, dtype=torch.bool, device=self.device),
                    ag_is_white, self.model.hp.noise_cap, self.model.hp_ids,
                )
                self.base_bufs = self.bufs.clone()
                self.base_noise = self.agent_noise.clone()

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
            self._finalize_game_if_needed()
            return True

        if step_dones is not None and step_dones[0].item():
            w = step_winners[0].item()
            if w == 3:
                self.dones[0] = True
                self.winners[0] = 3
                self.term_reason = "Draw (Clock/Rep)"
                self._finalize_game_if_needed()
                return True
            elif self.use_mercy:
                self.dones[0] = True
                self.winners[0] = w
                self.term_reason = "Material Resignation"
                self._finalize_game_if_needed()
                return True

        return False

    def _update_policy_telemetry(self, logits, legal_mask):
        probs = F.softmax(logits.float(), dim=-1)
        valid_probs = probs[probs > 1e-9]
        self.policy_entropy = -(valid_probs * valid_probs.log()).sum().item()

        k = min(3, int((legal_mask[0] > -1e8).sum().item()))
        if k > 0:
            top_p, top_idx = torch.topk(probs, k=k)
            self.top_candidates = [
                (action_to_uci(idx.item()), p.item())
                for idx, p in zip(top_idx, top_p)
            ]
        else:
            self.top_candidates = []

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
                self._update_policy_telemetry(logits, legal_mask)
                act = (
                    torch.argmax(logits).item()
                    if self.temperature <= 1e-4
                    else torch.multinomial(F.softmax(logits.float() / self.temperature, dim=-1), num_samples=1).item()
                )

            elif self.model_type == "node26":
                s_in, th = self.env.get_obs(self.agent_noise)
                self.last_threat = float(th[0].item())

                if self.enable_dust:
                    acts, _, next_bufs, cur_loss, omg_mean, s_traj, tc, _, _, lat = nc26.think_and_act_ply_full(
                        self.model,
                        s_in,
                        th,
                        self.bufs,
                        legal_mask,
                        motor_mask=torch.ones(1, dtype=torch.bool, device=self.device),
                        thinking_steps=self.thinking_steps,
                        dust_grad_clip=self.dust_grad_clip,
                        eligs=self.eligs,
                    )
                    self.bufs = next_bufs
                    nc26.dust_update_ply_full(
                        self.model,
                        s_in,
                        lat,
                        th,
                        s_traj,
                        next_bufs.e,
                        next_bufs.l,
                        dust_active_mask=torch.ones(1, dtype=torch.bool, device=self.device),
                        sw_active_mask=torch.ones(1, dtype=torch.bool, device=self.device),
                        dust_grad_clip=self.dust_grad_clip,
                    )
                    self.dust_updates_count += 1
                    self.last_omega = float(omg_mean.mean().item())
                    self.last_think_steps = int(tc[0].item())
                    self.last_loss = float(cur_loss[0].item())
                    logits = self.model.get_action_logits(self.bufs.s)[0] + legal_mask[0]
                    self._update_policy_telemetry(logits, legal_mask)
                    act = (
                        int(acts[0].item())
                        if self.temperature <= 1e-4
                        else torch.multinomial(F.softmax(logits.float() / self.temperature, dim=-1), num_samples=1).item()
                    )
                else:
                    cur_loss, ns, no, ne, nl, omgs, _, tc, _, _, _ = self.model(
                        s_in, th, self.bufs.s, self.bufs.o, self.bufs.e, self.bufs.l,
                        thinking_steps=self.thinking_steps,
                    )
                    self.bufs = nc26.AgentBuffers(ns, no, ne, nl)
                    self.last_omega = float(omgs.mean().item())
                    self.last_think_steps = int(tc[0].item())
                    self.last_loss = float(cur_loss[0].item())
                    logits = self.model.get_action_logits(self.bufs.s)[0] + legal_mask[0]
                    self._update_policy_telemetry(logits, legal_mask)
                    act = (
                        torch.argmax(logits).item()
                        if self.temperature <= 1e-4
                        else torch.multinomial(F.softmax(logits.float() / self.temperature, dim=-1), num_samples=1).item()
                    )

            else:
                env_input, threat = self.env.get_obs(self.agent_noise)
                self.last_threat = float(threat[0].item())
                _, ns, no, ne, nl, omega, _ = self.model(
                    env_input, threat, self.state, self.output, self.err_ema, self.lp_ema,
                    thinking_steps=self.thinking_steps,
                )
                self.state, self.output, self.err_ema, self.lp_ema = ns, no, ne, nl
                self.last_omega = omega.mean().item() if isinstance(omega, torch.Tensor) else float(omega)
                logits = self.model.get_action_logits(self.state)[0] + legal_mask[0]
                self._update_policy_telemetry(logits, legal_mask)
                act = (
                    torch.argmax(logits).item()
                    if self.temperature <= 1e-4
                    else torch.multinomial(F.softmax(logits.float() / self.temperature, dim=-1), num_samples=1).item()
                )

        self.last_move = (act // 64, act % 64)
        step_dones, step_winners = self.env.step(
            torch.tensor([act], device=self.device), self.dones.clone(), self.winners.clone(), legal_mask=legal_mask
        )
        self.ply_count += 1
        self._check_terminal(step_dones, step_winners)

    def _run_mirror_pre(self, l_mask):
        with torch.no_grad():
            obs_players = self.env.players.clone()
            s_in_pre, th_mir = self.env.get_obs(self.agent_noise, players_override=obs_players)
            _, mir_clean_acts, mir_next_bufs, _, _, mir_s_traj, _, _, mir_cur_tgt, _ = nc26.think_and_act_ply_full(
                self.model,
                s_in_pre,
                th_mir,
                self.mir_bufs,
                l_mask,
                motor_mask=torch.zeros(1, dtype=torch.bool, device=self.device),
                thinking_steps=self.thinking_steps,
                dust_grad_clip=self.dust_grad_clip,
                eligs=None,
            )
            self.mir_bufs = mir_next_bufs
            return obs_players, th_mir, mir_clean_acts, mir_next_bufs, mir_s_traj, mir_cur_tgt

    def _run_mirror_post(self, human_act: int, pre_ctx):
        obs_players, th_mir, mir_clean_acts, mir_next_bufs, mir_s_traj, mir_cur_tgt = pre_ctx
        with torch.no_grad():
            s_in_post, _ = self.env.get_obs(self.agent_noise, players_override=obs_players)
            lat_post = self.model.project_sensory(s_in_post)
            read_post = self.model.router.read_p(
                lat_post.permute(1, 0, 2).mean(dim=1),
                self.model.hp.rx_slope[self.model.hp_ids],
                self.model.hp.rx_bound[self.model.hp_ids],
                self.model.router.w_rx_flat_fp16,
            )
            tgt_post_sw = F.softsign(read_post)[:, self.model.num_input_nodes:, :].permute(1, 0, 2).contiguous()
            m_mse = (mir_next_bufs.o[self.model.num_input_nodes:] - tgt_post_sw).square().mean()
            m_del = (tgt_post_sw - mir_cur_tgt[self.model.num_input_nodes:]).square().mean() + 1e-6
            self.last_mir_fvu = min(10.0, float((m_mse / m_del).item()))
            self.last_mir_pred = int(mir_clean_acts[0].item())
            self.last_mir_actual = human_act
            self.mir_total += 1
            if self.last_mir_pred == human_act:
                self.mir_hits += 1

            nc26.dust_update_ply_full(
                self.model,
                s_in_post,
                lat_post,
                th_mir,
                mir_s_traj,
                mir_next_bufs.e,
                mir_next_bufs.l,
                dust_active_mask=torch.ones(1, dtype=torch.bool, device=self.device),
                sw_active_mask=torch.zeros(1, dtype=torch.bool, device=self.device),
                dust_grad_clip=self.dust_grad_clip,
            )
            self.dust_updates_count += 1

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

                mir_ctx = None
                if self.model_type == "node26" and self.enable_dust and self.mirror_learning:
                    mir_ctx = self._run_mirror_pre(l_mask)

                step_dones, step_winners = self.env.step(
                    torch.tensor([act], device=self.device), self.dones.clone(), self.winners.clone(), legal_mask=l_mask
                )
                self.ply_count += 1
                self.selected_sq = None
                self.valid_destinations = []
                is_term = self._check_terminal(step_dones, step_winners)
                if mir_ctx is not None and not is_term:
                    self._run_mirror_post(act, mir_ctx)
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

        x_margin = BOARD_SIZE + 18
        y = 16

        if self.model_type == "patt":
            title = "Dialectic PATT Chess"
        elif self.model_type == "node26":
            title = f"NodeChess26 (HP#{self.meta['hp_id']:03d})"
        else:
            title = "NodeChess22 Swarm"
        self.screen.blit(self.font_title.render(title, True, (255, 255, 255)), (x_margin, y))
        y += 28

        turn_white = (self.env.players[0].item() == 0)
        is_human_turn = (turn_white == self.human_plays_white)
        turn_text = "White to Move" if turn_white else "Black to Move"
        in_chk = self.env.is_in_check(self.env.players, self.env.boards)[0].item()
        if in_chk and not self.dones[0].item():
            turn_text += " (CHECK)"
        turn_clr = ACCENT_COLOR if is_human_turn else (100, 180, 255)
        self.screen.blit(self.font_ui_bold.render(turn_text, True, turn_clr), (x_margin, y))
        y += 22

        role_str = f"You: {'White' if self.human_plays_white else 'Black'} | Temp: {self.temperature:.2f}"
        self.screen.blit(self.font_ui.render(role_str, True, (180, 180, 180)), (x_margin, y))
        y += 20

        if self.model_type == "node26":
            dust_lbl = "ON" if self.enable_dust else "OFF"
            mir_lbl = "ON" if (self.enable_dust and self.mirror_learning) else "OFF"
            dust_clr = ACCENT_COLOR if self.enable_dust else (255, 193, 7)
            self.screen.blit(
                self.font_ui.render(f"DUST: {dust_lbl} ({self.dust_updates_count}) | Mir: {mir_lbl}", True, dust_clr),
                (x_margin, y),
            )
            y += 22
        else:
            y += 6

        self.screen.blit(self.font_ui_bold.render("--- Telemetry ---", True, (160, 160, 160)), (x_margin, y))
        y += 20

        wdl_str = f"Ply: {self.ply_count} | Bot W/D/L: {self.session_wdl[0]}/{self.session_wdl[1]}/{self.session_wdl[2]}"
        self.screen.blit(self.font_ui.render(wdl_str, True, TEXT_COLOR), (x_margin, y))
        y += 19

        halfmove = int(self.env.halfmove_clock[0].item())
        hm_lim = getattr(self.env, "halfmove_limit", 100)
        self.screen.blit(self.font_ui.render(f"Halfmove Clock: {halfmove}/{hm_lim}", True, TEXT_COLOR), (x_margin, y))
        y += 19

        if hasattr(self.env, "get_material"):
            wm, bm = self.env.get_material()
            mat_diff = (wm[0] - bm[0]).item() / 100.0
            self.screen.blit(self.font_ui.render(f"Material (W-B): {mat_diff:+.1f}", True, TEXT_COLOR), (x_margin, y))
            y += 19

        if self.last_move:
            lm_str = f"Last Move: {action_to_uci(self.last_move[0] * 64 + self.last_move[1])}"
            self.screen.blit(self.font_ui.render(lm_str, True, TEXT_COLOR), (x_margin, y))
            y += 19

        self.screen.blit(
            self.font_ui.render(f"Policy Entropy: {self.policy_entropy:.3f}", True, TEXT_COLOR),
            (x_margin, y),
        )
        y += 20

        if self.top_candidates:
            self.screen.blit(self.font_ui_bold.render("Bot Top Moves:", True, (160, 160, 160)), (x_margin, y))
            y += 18
            for uci_m, prob in self.top_candidates:
                self.screen.blit(
                    self.font_ui.render(f"  {uci_m}   {prob * 100:5.1f}%", True, TEXT_COLOR),
                    (x_margin, y),
                )
                y += 17
            y += 4

        if self.model_type in ("nodenet", "node26"):
            if hasattr(self.env, "history_len"):
                rep_count = int(self.env.history_len[0].item())
                self.screen.blit(
                    self.font_ui.render(f"Rep Window Len: {rep_count}", True, TEXT_COLOR),
                    (x_margin, y),
                )
                y += 18

            if self.model_type == "node26":
                self.screen.blit(
                    self.font_ui.render(f"Think: {self.last_think_steps}/{self.thinking_steps} | Loss: {self.last_loss:.4f}", True, TEXT_COLOR),
                    (x_margin, y),
                )
                y += 18
                if self.last_mir_pred is not None:
                    hit_pct = (self.mir_hits / max(1, self.mir_total)) * 100.0
                    fvu_s = f"{self.last_mir_fvu:.2f}" if self.last_mir_fvu is not None else "-"
                    self.screen.blit(
                        self.font_ui.render(
                            f"Mir: {action_to_uci(self.last_mir_pred)} ({hit_pct:.0f}% | FVU {fvu_s})",
                            True,
                            TEXT_COLOR,
                        ),
                        (x_margin, y),
                    )
                    y += 18

            self.screen.blit(
                self.font_ui.render(f"Somatic Stress (H): {self.last_threat:.4f}", True, TEXT_COLOR),
                (x_margin, y),
            )
            y += 17
            bar_w, bar_h = 200, 9
            stress_cap = (
                float(self.model.hp.noise_cap[self.model.hp_ids].item())
                if self.model_type == "node26"
                else 0.03
            )
            pygame.draw.rect(self.screen, (60, 60, 60), (x_margin, y, bar_w, bar_h))
            fill_w = int(bar_w * min(1.0, self.last_threat / max(1e-4, stress_cap)))
            bar_clr = WARN_COLOR if self.last_threat > stress_cap * 0.7 else ACCENT_COLOR
            pygame.draw.rect(self.screen, bar_clr, (x_margin, y, fill_w, bar_h))
            y += 15

            self.screen.blit(
                self.font_ui.render(f"Epistemic Drive (Ω): {self.last_omega:.4f}", True, TEXT_COLOR),
                (x_margin, y),
            )
            y += 20

        if self.dones[0].item():
            y = max(y + 4, 420)
            w = self.winners[0].item()
            if w == 1:
                res_txt, res_clr = "WHITE WINS!", (255, 215, 0)
            elif w == 2:
                res_txt, res_clr = "BLACK WINS!", (255, 215, 0)
            else:
                res_txt, res_clr = "DRAW!", (200, 200, 200)

            self.screen.blit(self.font_title.render(res_txt, True, res_clr), (x_margin, y))
            y += 24
            if self.term_reason:
                self.screen.blit(self.font_ui.render(f"({self.term_reason})", True, res_clr), (x_margin, y))

        hotkeys = [
            "R: Restart Game",
            "F: Flip Board View",
            "S: Switch Sides & Restart",
            "T: Toggle Temp (0.0 / 0.25)",
        ]
        if self.model_type == "node26":
            hotkeys.extend([
                "D: Toggle Online DUST",
                "M: Toggle Mirror Learning",
            ])
        y = WINDOW_HEIGHT - (len(hotkeys) * 18 + 10)
        for line in hotkeys:
            self.screen.blit(self.font_ui.render(line, True, MUTED_COLOR), (x_margin, y))
            y += 18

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
                    elif event.key == pygame.K_d and self.model_type == "node26":
                        self.enable_dust = not self.enable_dust
                    elif event.key == pygame.K_m and self.model_type == "node26":
                        self.mirror_learning = not self.mirror_learning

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
    parser = argparse.ArgumentParser(description="Play Chess against NodeChess26 Online Swarm, NodeChess22, or PATT")
    parser.add_argument("pos_side", nargs="?", choices=["white", "black"], help="Optional positional side (white/black)")
    parser.add_argument("pos_ckpt", nargs="?", help="Optional positional checkpoint path")
    parser.add_argument("--side", choices=["white", "black"], default=None, help="Side for human player")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to model checkpoint (or 'latest'/'champion')")
    parser.add_argument("--model", choices=["auto", "patt", "nodenet", "node26"], default="auto", help="Model architecture")
    parser.add_argument("--slot", type=int, default=None, help="Agent slot ID for NodeChess26 checkpoints")
    parser.add_argument("--hp", type=int, default=None, help="Hyperparameter ID for NodeChess26 checkpoints")
    parser.add_argument("--temp", type=float, default=0.0, help="Bot sampling temperature (0.0 = greedy)")
    parser.add_argument("--thinking-steps", type=int, default=32, help="Recurrent steps (NodeNet only)")
    parser.add_argument("--mercy", action="store_true", help="Enable +1200cp early material resignation rule")
    parser.add_argument("--no-dust", action="store_true", help="Disable online DUST weight updates during play")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirror learning on human turns")
    parser.add_argument("--dust-grad-clip", type=float, default=1.0, help="DUST spike guard clip")
    args = parser.parse_args()

    side = args.side or args.pos_side or "white"
    ckpt = args.ckpt or args.pos_ckpt
    return (
        side,
        ckpt,
        args.model,
        args.temp,
        args.thinking_steps,
        args.mercy,
        args.slot,
        args.hp,
        not args.no_dust,
        not args.no_mirror,
        args.dust_grad_clip,
    )


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    (
        side,
        ckpt,
        model_type,
        temp,
        thinking_steps,
        use_mercy,
        slot_id,
        hp_id,
        enable_dust,
        mirror_learning,
        dust_grad_clip,
    ) = parse_args()
    gui = ChessGUI(
        human_plays_white=(side == "white"),
        thinking_steps=thinking_steps,
        ckpt_path=ckpt,
        model_type=model_type,
        temperature=temp,
        use_mercy=use_mercy,
        slot_id=slot_id,
        hp_id=hp_id,
        enable_dust=enable_dust,
        mirror_learning=mirror_learning,
        dust_grad_clip=dust_grad_clip,
    )
    gui.run()