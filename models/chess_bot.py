# =====================================================================
# models/chess_bot.py
# High-Throughput Dialectic PATT Chess Bot (Champion Architecture)
# =====================================================================

import argparse
import math
import os
import shutil
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from parts.chess_utils import (
    GuardrailedTorchChess,
    FastStockfishEvalPool,
    StockfishAgent,
)
from parts.utils import load_model_checkpoint, unwrap_model
# ==========================================
# 1. CHAMPION PATT ARCHITECTURE
# ==========================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        out = (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return out * self.weight

class FlexPattLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, num_tokens: int, cosine_patt: bool = True):
        super().__init__()
        self.cosine_patt = cosine_patt
        self.key_tokens = nn.Parameter(torch.empty(num_tokens, input_dim))
        self.val_tokens = nn.Parameter(torch.empty(num_tokens, output_dim))
        nn.init.kaiming_uniform_(self.key_tokens, a=math.sqrt(5))
        if cosine_patt:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
            nn.init.normal_(self.val_tokens, std=1.0 / math.sqrt(output_dim))
        else:
            nn.init.kaiming_uniform_(self.val_tokens, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cosine_patt:
            x_n = F.normalize(x.float(), dim=-1).to(x.dtype)
            k_n = F.normalize(self.key_tokens.float(), dim=-1).to(x.dtype)
            scale = self.logit_scale.exp().clamp(max=50.0).to(x.dtype)
            scores = (x_n @ k_n.T) * scale
        else:
            scores = (x @ self.key_tokens.T) / math.sqrt(self.key_tokens.shape[0])
        attn = F.softmax(scores.float(), dim=-1).to(self.val_tokens.dtype)
        return attn @ self.val_tokens

class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hidden = max(32, ((int(dim * 8 / 3) + 15) // 16) * 16)
        self.w13 = nn.Linear(dim, hidden * 2, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * val)

class ModernPattAttentionLayer(nn.Module):
    """Post-LN + RMSNorm + Wo + QKNorm + SwiGLU + CosinePatt Engine."""
    def __init__(self, dim: int = 128, num_patt_tokens: int = 256, num_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.patt_q = FlexPattLayer(dim, dim, num_patt_tokens, cosine_patt=True)
        self.patt_k = FlexPattLayer(dim, dim, num_patt_tokens, cosine_patt=True)
        self.proj_v = nn.Linear(dim, dim, bias=False)
        self.proj_o = nn.Linear(dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.mlp = SwiGLUFFN(dim)

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def _attn(self, h: torch.Tensor) -> torch.Tensor:
        B, N, D = h.shape
        q = self.patt_q(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.patt_k(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.proj_v(h).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        ctx = F.scaled_dot_product_attention(q, k, v)
        ctx = ctx.transpose(1, 2).reshape(B, N, D)
        return self.proj_o(ctx)

    def forward(self, x: torch.Tensor, depth_token: torch.Tensor = None) -> torch.Tensor:
        h = (x + depth_token) if depth_token is not None else x
        x = self.norm1(x + self._attn(h))
        x = self.norm2(x + self.mlp(x))
        return x

class DialecticPattChessBot(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        num_patt_tokens: int = 256,
        rollout_steps: int = 6,
        num_heads: int = 8,
        head_dim: int = 16,
        untie_rollout: bool = False,
        use_linear_biases: bool = True,
        use_geo_offset_bias: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.rollout_steps = rollout_steps
        self.untie_rollout = untie_rollout
        self.use_linear_biases = use_linear_biases
        self.use_geo_offset_bias = use_geo_offset_bias

        self.piece_embed = nn.Embedding(14, dim)
        self.rank_embed = nn.Embedding(8, dim)
        self.file_embed = nn.Embedding(8, dim)
        self.turn_embed = nn.Embedding(2, dim)
        self.castling_proj = nn.Linear(4, dim, bias=False)
        self.ply_embed = nn.Embedding(16, dim)
        self.register_buffer("ply_indices", torch.arange(16), persistent=False)

        if untie_rollout:
            self.rollout_layers = nn.ModuleList([
                ModernPattAttentionLayer(dim=dim, num_patt_tokens=num_patt_tokens, num_heads=num_heads)
                for _ in range(rollout_steps)
            ])
        else:
            # Weight-Tied Thesis & Antithesis engines
            self.thesis_engine = ModernPattAttentionLayer(dim=dim, num_patt_tokens=num_patt_tokens, num_heads=num_heads)
            self.antithesis_engine = ModernPattAttentionLayer(dim=dim, num_patt_tokens=num_patt_tokens, num_heads=num_heads)

        self.final_norm = RMSNorm(dim)
        self.proj_from = nn.Linear(dim, head_dim, bias=False)
        self.proj_to = nn.Linear(dim, head_dim, bias=False)

        if use_linear_biases:
            self.bias_from = nn.Linear(dim, 1, bias=False)
            self.bias_to = nn.Linear(dim, 1, bias=False)
        else:
            self.bias_from = None
            self.bias_to = None

        sqs = torch.arange(64)
        self.register_buffer("sq_ranks", sqs // 8, persistent=False)
        self.register_buffer("sq_files", sqs % 8, persistent=False)

        if use_geo_offset_bias:
            self.geo_table = nn.Parameter(torch.zeros(15, 15))
            nn.init.normal_(self.geo_table, std=0.02)
            r = self.sq_ranks
            c = self.sq_files
            dr = (r.unsqueeze(1) - r.unsqueeze(0)) + 7
            dc = (c.unsqueeze(1) - c.unsqueeze(0)) + 7
            self.register_buffer("offset_indices", (dr * 15 + dc).long(), persistent=False)
        else:
            self.geo_table = None

    def forward(self, boards: torch.Tensor, is_white: torch.Tensor, castling_rights: torch.Tensor = None, legal_mask: torch.Tensor = None):
        B = boards.shape[0]
        flat = boards.view(B, 64).long().clamp(0, 12)
        turn_idx = torch.where(is_white, 0, 1).long()

        pos_embed = self.rank_embed(self.sq_ranks) + self.file_embed(self.sq_files)
        tokens = self.piece_embed(flat) + pos_embed.unsqueeze(0) + self.turn_embed(turn_idx).unsqueeze(1)

        if castling_rights is not None:
            tokens = tokens + self.castling_proj(castling_rights.float()).unsqueeze(1)

        x = tokens
        for ply in range(self.rollout_steps):
            depth_token = self.ply_embed(self.ply_indices[ply]).view(1, 1, self.dim)
            if self.untie_rollout:
                engine = self.rollout_layers[ply]
            else:
                engine = self.thesis_engine if (ply % 2 == 0) else self.antithesis_engine
            x = engine(x, depth_token=depth_token)

        x = self.final_norm(x)

        q_fr = self.proj_from(x)
        k_to = self.proj_to(x)
        pairwise = torch.bmm(q_fr, k_to.transpose(1, 2)) * (1.0 / math.sqrt(self.head_dim))

        if self.use_linear_biases:
            pairwise = pairwise + self.bias_from(x) + self.bias_to(x).transpose(1, 2)
        if self.use_geo_offset_bias:
            geo_bias = self.geo_table.view(-1)[self.offset_indices]
            pairwise = pairwise + geo_bias.unsqueeze(0)

        logits = pairwise.view(B, 4096)
        if legal_mask is not None:
            logits = logits + legal_mask
        return logits

    @torch.no_grad()
    def select_action(self, boards, is_white, legal_mask, castling_rights=None, temperature=0.0):
        logits = self.forward(boards, is_white, castling_rights=castling_rights, legal_mask=legal_mask)
        if temperature <= 1e-4:
            return torch.argmax(logits, dim=-1)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


# ==========================================
# 2. FAST EVALUATION GAUNTLET
# ==========================================
@torch.no_grad()
def evaluate_model_elo(model, sf_pool: FastStockfishEvalPool | StockfishAgent, elo=1350, games=64, max_plies=400, device="cuda"):
    model.eval()
    sf_agent = sf_pool if isinstance(sf_pool, StockfishAgent) else StockfishAgent(sf_pool, elo=elo)
    sf_agent.set_elo(elo)

    env = GuardrailedTorchChess(games, device=device, halfmove_limit=min(100, max_plies))
    bot_is_white = torch.arange(games, device=device) < (games // 2)

    dones = torch.zeros(games, dtype=torch.bool, device=device)
    winners = torch.zeros(games, dtype=torch.int8, device=device)
    plies = torch.zeros(games, dtype=torch.long, device=device)

    while not dones.all() and (plies < max_plies).any():
        active = ~dones
        l_mask = env.compute_legal_masks()
        actions = torch.zeros(games, dtype=torch.long, device=device)

        is_w = (env.players == 0)
        has_legals = (l_mask > -1e8).any(dim=-1)
        is_bot = active & (is_w == bot_is_white) & has_legals
        is_sf = active & (is_w != bot_is_white) & has_legals

        if is_bot.any():
            actions[is_bot] = model.select_action(
                env.boards[is_bot],
                is_w[is_bot],
                l_mask[is_bot],
                castling_rights=env.castling_rights[is_bot],
                temperature=0.0,
            )

        if is_sf.any():
            actions[is_sf] = sf_agent.get_actions(env, is_sf, l_mask, plies=plies)

        dones, winners = env.step(actions, dones, winners, legal_mask=l_mask)
        plies[active] += 1

        over = (plies >= max_plies) & (~dones)
        if over.any():
            dones = dones | over
            wm, bm = env.get_material()
            diff = wm - bm
            winners = torch.where(over & (diff >= 200), 1, winners)
            winners = torch.where(over & (diff <= -200), 2, winners)
            winners = torch.where(over & (diff.abs() < 200), 3, winners)

    bot_wins = (((winners == 1) & bot_is_white) | ((winners == 2) & (~bot_is_white))).sum().item()
    sf_wins = (((winners == 2) & bot_is_white) | ((winners == 1) & (~bot_is_white))).sum().item()
    draws = (winners == 3).sum().item()

    wm, bm = env.get_material()
    mat_lead = torch.where(bot_is_white, wm - bm, bm - wm).float().mean().item()

    return {
        "wins": bot_wins, "draws": draws, "losses": sf_wins,
        "score_str": f"{bot_wins}W/{draws}D/{sf_wins}L",
        "mat_str": f"{mat_lead:+5.0f} cp"
    }


# ==========================================
# 3. COMPILED TRAINING PIPELINE
# ==========================================
def train_model(model, dataset, epochs=25, batch_size=2048, lr=1.0e-3, device="cuda"):
    print("\n" + "=" * 90)
    print(f" TRAINING CHAMPION DIALECTIC PATT BOT ({epochs} Epochs | Batch: {batch_size})")
    print("=" * 90)

    boards, is_white, targets = dataset["boards"], dataset["is_white"], dataset["targets"]
    castling = dataset.get("castling_rights", None)
    dataset_size = targets.shape[0]

    effective_size = dataset_size - (dataset_size % batch_size)
    steps_per_epoch = effective_size // batch_size
    total_steps = steps_per_epoch * epochs

    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name for k in ("embed", "castling_proj")):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "lr": lr, "weight_decay": 1e-4},
        {"params": no_decay_params, "lr": lr, "weight_decay": 0.0}
    ], fused=True)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.03)
    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    compiled_model = torch.compile(model, mode="reduce-overhead")
    compiled_model.train()

    start_t = time.time()
    global_step = 0

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(effective_size, device=device)
        epoch_start_t = time.time()
        last_loss = 0.0

        for i in range(0, effective_size, batch_size):
            global_step += 1
            idx = perm[i:i + batch_size]
            b, w, y = boards[idx], is_white[idx], targets[idx]
            c = castling[idx] if castling is not None else None

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                logits = compiled_model(b, w, castling_rights=c)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            last_loss = loss.item()

        dt = time.time() - epoch_start_t
        speed = effective_size / max(1e-4, dt)
        print(f"  Epoch [{epoch:02d}/{epochs:02d}] Step [{global_step:05d}/{total_steps:05d}] | "
              f"Loss: {last_loss:.4f} | Speed: {speed:6.0f} pos/s | Elapsed: {dt:.1f}s")

    total_time = time.time() - start_t
    print(f"\n[Training Finished] Processed {effective_size * epochs:,} positions in {total_time:.2f}s")


def load_dialectic_patt_bot(ckpt_path: str, device: str | torch.device = "cuda", eval = True) -> tuple[DialecticPattChessBot, dict]:
    _, state, cfg = load_model_checkpoint(ckpt_path, device=device, extra_prefixes=("policy_head.",))

    dim = cfg.get("dim", 128)
    num_heads = cfg.get("num_heads", 8 if dim >= 128 else (6 if dim == 96 else 4))
    model_args = {
        "dim": dim,
        "num_patt_tokens": cfg.get("num_patt_tokens", cfg.get("num_tokens", 256)),
        "rollout_steps": cfg.get("rollout_steps", 6),
        "num_heads": num_heads,
        "head_dim": cfg.get(
            "head_dim",
            state["proj_from.weight"].shape[0] if "proj_from.weight" in state else (dim // num_heads),
        ),
        "untie_rollout": cfg.get("untie_rollout", any(k.startswith("rollout_layers.") for k in state)),
        "use_linear_biases": cfg.get("use_linear_biases", "bias_from.weight" in state),
        "use_geo_offset_bias": cfg.get("use_geo_offset_bias", "geo_table" in state),
    }
    model = DialecticPattChessBot(**model_args).to(device)
    model.load_state_dict(state)
    if eval:
        model.eval()
    return model, model_args

# ==========================================
# 4. RL SPARRING PARTNER LOADER
# ==========================================
class PattBotSparringPartner:
    """
    Self-play / RL sparring partner loader for DialecticPattChessBot checkpoints.
    Supports fast batched tensor inference, temperature sampling, and greedy play.
    """
    def __init__(self, ckpt_path="out/dialectic_patt_bot.pt", device="cuda"):
        self.device = device
        self.model, _ = load_dialectic_patt_bot(ckpt_path, device=device)
        
    @torch.no_grad()
    def get_action(self, boards, is_white, legal_mask, castling_rights=None, temperature=0.0):
        return self.model.select_action(
            boards,
            is_white,
            legal_mask=legal_mask,
            castling_rights=castling_rights,
            temperature=temperature,
        )


# ==========================================
# 5. MAIN EXECUTION
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Champion Dialectic Patt Chess Bot Trainer")
    parser.add_argument("--dataset", type=str, default="data/chess/sf_dataset.pt", help="Path to cleaned SF dataset")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")
    parser.add_argument("--lr", type=float, default=1.0e-3, help="Learning rate")
    parser.add_argument("--dim", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--num_tokens", type=int, default=256, help="PATT concept tokens")
    parser.add_argument("--rollout_steps", type=int, default=6, help="Dialectic rollout plies")
    parser.add_argument("--num_heads", type=int, default=8, help="Attention heads")
    parser.add_argument("--head_dim", type=int, default=32, help="Bilinear policy head projection dim")
    parser.add_argument("--tied_rollout", action="store_true", help="Use weight-tied thesis/antithesis engines instead of untied layers")
    parser.add_argument("--linear_biases", action="store_true", help="Include linear from/to biases in policy head")
    parser.add_argument("--no_geo_bias", action="store_true", help="Disable 15x15 geometric offset bias table")
    parser.add_argument("--out", type=str, default="out/dialectic_patt_bot.pt", help="Checkpoint output path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    os.makedirs("out", exist_ok=True)

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset not found at '{args.dataset}'")

    print(f"Loading dataset from '{args.dataset}' into {device}...")
    dataset = torch.load(args.dataset, map_location=device, weights_only=False)
    if "legal_masks" in dataset:
        del dataset["legal_masks"]
        torch.cuda.empty_cache()

    model_cfg = {
        "dim": args.dim,
        "num_patt_tokens": args.num_tokens,
        "rollout_steps": args.rollout_steps,
        "num_heads": args.num_heads,
        "head_dim": args.head_dim,
        "untie_rollout": not args.tied_rollout,
        "use_linear_biases": args.linear_biases,
        "use_geo_offset_bias": not args.no_geo_bias,
    }
    model = DialecticPattChessBot(**model_cfg).to(device)

    train_model(model, dataset, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)

    torch.save({"model_state_dict": model.state_dict(), "config": model_cfg}, args.out)
    print(f"[Artifact Saved] -> {args.out}")

    sf_exec = shutil.which("stockfish") or ("./stockfish.exe" if os.path.exists("stockfish.exe") else None)
    if sf_exec:
        pool = FastStockfishEvalPool(sf_exec, num_workers=min(12, os.cpu_count() or 4), hash_mb=32)
        try:
            for elo in [1350, 1600]:
                print(f"\nEvaluating vs Stockfish Elo {elo} (64 Games)...")
                res = evaluate_model_elo(model, pool, elo=elo, games=64, max_plies=400, device=device)
                print(f"  Result vs {elo}: {res['score_str']} | Mean Material Delta: {res['mat_str']}")
        finally:
            pool.close()

if __name__ == "__main__":
    main()