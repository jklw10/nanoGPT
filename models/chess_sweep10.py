# =====================================================================
# chess_sweep10.py
# QRot + RootKAN + RangeNorm Weight-Step Anti-Overfit Sweep
# =====================================================================

import argparse
import math
import os
import shutil
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.chess_bot import (
    DialecticPattChessBot,
    FastStockfishEvalPool,
    GuardrailedTorchChess,
    evaluate_model_elo,
)
from parts.sweep import (
    Leaderboard,
    ThroughputMeter,
    cleanup_compiled,
    compile_and_warmup,
    cosine_warmup_scheduler,
    cudagraph_step,
    seed_everything,
    select_arms,
    setup_torch,
    split_decay_params,
)


# =====================================================================
# 1. QROT + ROOTKAN FFN MODULES
# =====================================================================
def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


class QRotFFN(nn.Module):
    """
    Quaternion-rotation FFN drop-in for SwiGLUFFN in ModernPattAttentionLayer.
    Supports mode in {"base", "radial", "pre_rootkan", "angle"}.
    Norm & rotation math runs in fp32 for bfloat16 autocast stability.
    """

    def __init__(self, dim: int, up: int = 4, mode: str = "base", bias: bool = False):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"QRotFFN requires even dim, got {dim}")
        if mode not in ("base", "radial", "pre_rootkan", "angle"):
            raise ValueError(f"Unknown QRotFFN mode: {mode!r}")

        self.n_embd = dim
        self.mode = mode
        hidden_dim = up * dim
        qrot_channels = dim // 2

        self.c_fc = nn.Linear(dim, hidden_dim, bias=bias)
        self.c_proj = nn.Linear(2 * dim, dim, bias=bias)

        k3 = torch.arange(1, 4, dtype=torch.float32)
        cheb_d3 = torch.cos((2 * k3 - 1) / (2 * 3) * math.pi)  # [+0.866, 0.0, -0.866]

        if mode == "radial":
            self.radial_roots = nn.Parameter(cheb_d3.view(3, 1, 1).repeat(1, qrot_channels, 1))
            self.radial_scale = nn.Parameter(torch.randn(qrot_channels, 1) * 0.1)
        elif mode == "pre_rootkan":
            self.pre_roots = nn.Parameter(cheb_d3.view(3, 1).repeat(1, 2 * dim))
            self.pre_scale = nn.Parameter(torch.randn(2 * dim) * 0.1)
        elif mode == "angle":
            self.angle_roots = nn.Parameter(cheb_d3.view(3, 1, 1).repeat(1, qrot_channels, 1))
            self.angle_scale = nn.Parameter(torch.randn(qrot_channels, 1) * 0.1)

    @staticmethod
    def _eval_root_product(u: torch.Tensor, roots: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        denom = torch.sqrt(1.0 + roots.pow(2))
        prod = (u - roots[0]) / denom[0]
        prod = prod * ((u - roots[1]) / denom[1])
        prod = prod * ((u - roots[2]) / denom[2])
        return prod * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        b, t, _ = x.shape
        x_proj = self.c_fc(x)

        x4d = x_proj.view(b, t, self.n_embd, 4).float()
        x_norm = torch.sqrt((x4d * x4d).sum(dim=-1, keepdim=True) + 1e-12)
        x_dir = x4d / x_norm
        rotors, rotated = x_dir.chunk(2, dim=2)

        if self.mode == "base":
            x_rotated = quaternion_multiply(rotors, rotated)
            out = x_rotated.reshape(b, t, 2 * self.n_embd).to(in_dtype)
            return self.c_proj(out)

        _, norm_rotated = x_norm.chunk(2, dim=2)

        if self.mode == "radial":
            x_rotated = quaternion_multiply(rotors, rotated)
            poly_r = self._eval_root_product(
                norm_rotated, self.radial_roots.float(), self.radial_scale.float()
            )
            r_gate = norm_rotated * torch.sigmoid(norm_rotated + poly_r)
            out = (x_rotated * r_gate).reshape(b, t, 2 * self.n_embd).to(in_dtype)
            return self.c_proj(out)

        if self.mode == "pre_rootkan":
            x_rotated = quaternion_multiply(rotors, rotated)
            x_aligned = (x_rotated * norm_rotated).reshape(b, t, 2 * self.n_embd)
            y = self._eval_root_product(
                x_aligned,
                self.pre_roots.float().unsqueeze(1),
                self.pre_scale.float().view(1, 1, -1),
            )
            return self.c_proj(y.to(in_dtype))

        # mode == "angle"
        axis = rotors[..., 1:]
        axis_norm = torch.sqrt((axis * axis).sum(dim=-1, keepdim=True) + 1e-12)
        axis_unit = axis / axis_norm
        poly_theta = self._eval_root_product(
            norm_rotated, self.angle_roots.float(), self.angle_scale.float()
        )
        theta = math.pi * torch.tanh(poly_theta)
        w = torch.cos(0.5 * theta)
        xyz = axis_unit * torch.sin(0.5 * theta)
        rotor_dynamic = torch.cat([w, xyz], dim=-1)
        x_rotated = quaternion_multiply(rotor_dynamic, rotated) * norm_rotated
        out = x_rotated.reshape(b, t, 2 * self.n_embd).to(in_dtype)
        return self.c_proj(out)


def apply_ffn_variant(model: DialecticPattChessBot, ffn_mode: str, device: torch.device):
    if ffn_mode == "swiglu":
        return
    layers = model.rollout_layers if model.untie_rollout else [model.thesis_engine, model.antithesis_engine]
    for layer in layers:
        layer.mlp = QRotFFN(dim=model.dim, up=4, mode=ffn_mode, bias=False).to(device)


# =====================================================================
# 2. RANGENORM WEIGHT STEP (Soft Weight Normalization)
# =====================================================================
def range_norm_tensor(x: torch.Tensor, dim=(-1, -2), scale: float = None) -> torch.Tensor:
    if isinstance(dim, int):
        dims = (dim,)
    else:
        dims = tuple(dim)
    if scale is None:
        numel_in_dim = 1
        for d in dims:
            numel_in_dim *= x.shape[d]
        scale = 1.0 + 2.0 / max(1, numel_in_dim)

    w_avg = x.mean(dim=dims, keepdim=True)
    w_max = x.amax(dim=dims, keepdim=True)
    w_min = x.amin(dim=dims, keepdim=True)
    w_range = (w_max - w_min).clamp_min(1e-10)
    return ((x - w_avg) / w_range) * scale


def build_wstep_params(model: nn.Module):
    """
    Select genuine 2D matrix weights for range_norm relaxation.
    Excludes embeddings, castling_proj (128x4), geo_table (15x15),
    1D RMSNorms, and RootKAN roots/scales.
    """
    params = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.ndim != 2:
            continue
        if min(p.shape) < 8:
            continue
        if any(k in name for k in ("embed", "castling_proj", "geo_table", "roots", "scale")):
            continue
        params.append(p)
    return params


@torch.no_grad()
def apply_wstep_rangenorm(wstep_params, alpha: float):
    if alpha <= 0.0:
        return
    for p in wstep_params:
        target = range_norm_tensor(p.data, dim=(-1, -2))
        p.data.sub_((p.data - target) * alpha)


# =====================================================================
# 3. VALIDATION HELPERS
# =====================================================================
@torch.no_grad()
def compute_val_illegal_masks(val_data, device):
    boards = val_data["boards"]
    is_white = val_data["is_white"]
    targets = val_data["targets"]
    castling = val_data.get("castling_rights", None)

    N = targets.shape[0]
    chunk = min(8192, N)
    env = GuardrailedTorchChess(chunk, device=device)

    store_dev = device if (device.type == "cuda" and N <= 100_000) else torch.device("cpu")
    illegal = torch.empty((N, 4096), dtype=torch.bool, device=store_dev)

    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        m = end - start
        env.boards[:m] = boards[start:end]
        env.players[:m] = torch.where(is_white[start:end], 0, 1).to(torch.int8)
        if castling is not None:
            env.castling_rights[:m] = castling[start:end]
        else:
            env.castling_rights[:m] = False
        env.en_passant_sq[:m] = -1

        lm = env.compute_legal_masks()[:m]
        chunk_illegal = lm <= -1e8
        chunk_illegal[torch.arange(m, device=device), targets[start:end]] = False
        illegal[start:end] = chunk_illegal.to(store_dev)

    return illegal


@torch.no_grad()
def evaluate_validation(model, val_data, batch_size, amp_dtype, device):
    model.eval()
    boards = val_data["boards"]
    is_white = val_data["is_white"]
    targets = val_data["targets"]
    castling = val_data.get("castling_rights", None)
    illegal_masks = val_data["illegal_masks"]

    N = targets.shape[0]
    unmasked_loss_sum = 0.0
    masked_loss_sum = 0.0
    unmasked_correct = 0
    masked_correct = 0

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        vb = boards[start:end]
        vw = is_white[start:end]
        vy = targets[start:end]
        vc = castling[start:end] if castling is not None else None
        vill = illegal_masks[start:end].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            logits = model(vb, vw, castling_rights=vc)

        logits_f = logits.float()
        unmasked_loss_sum += F.cross_entropy(logits_f, vy, reduction="sum").item()
        unmasked_correct += int((logits_f.argmax(dim=-1) == vy).sum().item())

        masked_logits = logits_f.masked_fill(vill, -1e9)
        masked_loss_sum += F.cross_entropy(masked_logits, vy, reduction="sum").item()
        masked_correct += int((masked_logits.argmax(dim=-1) == vy).sum().item())

    return {
        "val_loss": unmasked_loss_sum / max(1, N),
        "val_top1": 100.0 * unmasked_correct / max(1, N),
        "val_mloss": masked_loss_sum / max(1, N),
        "val_mtop1": 100.0 * masked_correct / max(1, N),
    }


# =====================================================================
# 4. TRAINING & EVALUATION PER ARM
# =====================================================================
def train_and_eval_arm(
    arm_cfg,
    dataset,
    sf_pool: FastStockfishEvalPool,
    val_dataset=None,
    eval_best_val=False,
    warm_start_ckpt="",
    compile_mode="reduce-overhead",
    epochs=15,
    default_batch=2048,
    elos=(1350, 1600),
    eval_temps=(0.0, 0.7),
    games_per_elo=500,
    max_plies=400,
    amp_dtype=torch.bfloat16,
    device=torch.device("cuda"),
):
    dim = arm_cfg.get("dim", 128)
    num_tokens = arm_cfg.get("num_tokens", 256)
    rollout_steps = arm_cfg.get("rollout_steps", 6)
    num_heads = arm_cfg.get("num_heads", 8)
    head_dim = arm_cfg.get("head_dim", 32)
    untie_rollout = arm_cfg.get("untie_rollout", True)
    use_linear_biases = arm_cfg.get("use_linear_biases", False)
    use_geo_offset_bias = arm_cfg.get("use_geo_offset_bias", True)
    ffn_mode = arm_cfg.get("ffn_mode", "swiglu")
    use_wstep = arm_cfg.get("use_wstep", False)
    wstep_div = arm_cfg.get("wstep_div", 20.0)

    lr = arm_cfg.get("lr", 1.0e-3)
    wd = arm_cfg.get("weight_decay", 1e-4)
    batch_size = arm_cfg.get("batch_size", default_batch)
    warmup_frac = arm_cfg.get("warmup_frac", 0.04)
    min_lr_ratio = arm_cfg.get("min_lr_ratio", 0.10)
    label_smoothing = arm_cfg.get("label_smoothing", 0.0)

    model = DialecticPattChessBot(
        dim=dim,
        num_patt_tokens=num_tokens,
        rollout_steps=rollout_steps,
        num_heads=num_heads,
        head_dim=head_dim,
        untie_rollout=untie_rollout,
        use_linear_biases=use_linear_biases,
        use_geo_offset_bias=use_geo_offset_bias,
    ).to(device)
    apply_ffn_variant(model, ffn_mode, device)

    has_warm_ckpt = bool(warm_start_ckpt and os.path.exists(warm_start_ckpt))
    if has_warm_ckpt:
        ckpt = torch.load(warm_start_ckpt, map_location=device, weights_only=False)
        raw_state = ckpt["model_state_dict"]
        state = {
            (k[len("policy_head."):] if k.startswith("policy_head.") else k): v
            for k, v in raw_state.items()
        }
        model_sd = model.state_dict()
        compatible = {k: v for k, v in state.items() if k in model_sd and v.shape == model_sd[k].shape}
        model.load_state_dict(compatible, strict=False)
        print(f"   [Warm-Start] Loaded {len(compatible)}/{len(model_sd)} matching tensors from {warm_start_ckpt}")
    else:
        print("   [Warm-Start] Training from scratch")

    param_groups = split_decay_params(model, lr=lr, weight_decay=wd)
    optimizer = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))

    wstep_params = build_wstep_params(model) if use_wstep else []

    boards = dataset["boards"]
    is_white = dataset["is_white"]
    targets = dataset["targets"]
    castling = dataset.get("castling_rights", None)

    raw_dataset_size = targets.shape[0]
    effective_size = raw_dataset_size - (raw_dataset_size % batch_size)
    steps_per_epoch = effective_size // batch_size
    total_steps = steps_per_epoch * epochs
    total_positions = effective_size * epochs

    scheduler = cosine_warmup_scheduler(
        optimizer, total_steps, warmup_frac=warmup_frac, min_lr_ratio=min_lr_ratio
    )
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rollout_str = f"untied({rollout_steps})" if untie_rollout else f"tied({rollout_steps})"
    wstep_str = f"RangeNorm(lr/{wstep_div:.0f}, {len(wstep_params)} mats)" if use_wstep else "Off"
    print(
        f"   [Arch] Dim: {dim} (h={num_heads}) | Tokens: {num_tokens} | Rollout: {rollout_str} | "
        f"FFN: {ffn_mode} | WStep: {wstep_str} | Params: {param_count:,} | Peak LR: {lr:.1e} | Compile: {compile_mode}"
    )

    wb, ww, wy = boards[:batch_size], is_white[:batch_size], targets[:batch_size]
    wc = castling[:batch_size] if castling is not None else None

    def warmup_step(m):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            w_logits = m(wb, ww, castling_rights=wc)
            w_loss = F.cross_entropy(w_logits, wy, label_smoothing=label_smoothing)
        w_loss.backward()

    print(f"   [Warmup] Compiling model ({compile_mode})...", end="", flush=True)
    compiled_model = compile_and_warmup(
        model,
        warmup_step,
        mode=compile_mode,
        warmup_iters=2,
        optimizer=optimizer,
        restore_state=True,
        clear_opt_state=False,
        device=str(device),
    )
    print(" Ready.")

    meter = ThroughputMeter(total_positions)
    last_epoch_loss, last_epoch_correct, last_epoch_samples = 0.0, 0, 0
    global_step = 0

    best_val_mloss = float("inf")
    best_val_epoch = 0
    best_val_metrics = None
    best_val_state = None
    last_val_metrics = None

    compiled_model.train()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(effective_size, device=device)
        is_last_epoch = epoch == epochs

        for i in range(0, effective_size, batch_size):
            global_step += 1
            idx = perm[i : i + batch_size]
            b, w, y = boards[idx], is_white[idx], targets[idx]
            c = castling[idx] if castling is not None else None

            cudagraph_step()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                logits = compiled_model(b, w, castling_rights=c)
                loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if use_wstep:
                curr_lr = optimizer.param_groups[0]["lr"]
                apply_wstep_rangenorm(wstep_params, alpha=curr_lr / wstep_div)
            scheduler.step()
            meter.update(batch_size)

            if is_last_epoch:
                with torch.no_grad():
                    correct = (torch.argmax(logits.detach(), dim=-1) == y).sum().item()
                    last_epoch_loss += loss.item() * batch_size
                    last_epoch_correct += correct
                    last_epoch_samples += batch_size

        rate, elapsed_str, eta_str = meter.stats()
        curr_lr = optimizer.param_groups[0]["lr"]

        val_str = ""
        if val_dataset is not None:
            vm = evaluate_validation(model, val_dataset, batch_size, amp_dtype, device)
            compiled_model.train()
            last_val_metrics = vm
            is_best = vm["val_mloss"] < best_val_mloss
            if is_best:
                best_val_mloss = vm["val_mloss"]
                best_val_epoch = epoch
                best_val_metrics = dict(vm)
                best_val_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = "*" if is_best else ""
            val_str = (
                f" | ValLoss: {vm['val_loss']:.4f} | "
                f"ValM: {vm['val_mloss']:.4f} ({vm['val_mtop1']:4.1f}%){star}"
            )

        print(
            f"     Epoch [{epoch:02d}/{epochs:02d}] Step [{global_step:04d}/{total_steps:04d}] | "
            f"Loss: {loss.item():.4f} | LR: {curr_lr:.2e}{val_str} | Speed: {rate:7.0f} pos/s | "
            f"Elapsed: {elapsed_str} | ETA: {eta_str}"
        )

    train_rate, total_elapsed_str, _ = meter.stats()
    final_loss = last_epoch_loss / max(1, last_epoch_samples)
    final_top1 = (last_epoch_correct / max(1, last_epoch_samples)) * 100.0

    print(
        f"   [Arm Trained] {total_positions:,} pos in {total_elapsed_str} ({train_rate:7.0f} pos/s) | "
        f"Train Top-1: {final_top1:4.1f}% | Train Loss: {final_loss:.4f}"
    )

    if val_dataset is not None and best_val_metrics is not None:
        print(
            f"   [Val Summary] Final (Ep {epochs:02d}): Loss {last_val_metrics['val_loss']:.4f} / "
            f"MLoss {last_val_metrics['val_mloss']:.4f} / MTop1 {last_val_metrics['val_mtop1']:4.1f}% | "
            f"Best (Ep {best_val_epoch:02d}): Loss {best_val_metrics['val_loss']:.4f} / "
            f"MLoss {best_val_metrics['val_mloss']:.4f} / MTop1 {best_val_metrics['val_mtop1']:4.1f}%"
        )
        if eval_best_val and best_val_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_val_state.items()})
            print(f"   [Eval Select] Loaded best validation checkpoint (Epoch {best_val_epoch:02d}) for gauntlet.")

    print(
        f"   [Gauntlet] Running parallel SF pool ({sf_pool.num_workers} workers, "
        f"{games_per_elo} games/temp/elo, max_plies={max_plies})..."
    )

    orig_select = model.select_action
    elo_data = {}

    for temp in eval_temps:
        print(f"     -> Evaluating [T={temp:.1f}] ({'Deterministic Greedy' if temp == 0.0 else 'Stochastic Sampling'})...")

        def make_eval_wrapper(t_val):
            def eval_select_wrapper(boards, is_white, legal_mask, castling_rights=None, temperature=0.0):
                return orig_select(boards, is_white, legal_mask, castling_rights=castling_rights, temperature=t_val)
            return eval_select_wrapper

        model.select_action = make_eval_wrapper(temp)
        elo_data[temp] = {}

        for elo in elos:
            res_elo = evaluate_model_elo(
                model,
                sf_pool,
                elo=elo,
                games=games_per_elo,
                max_plies=max_plies,
                device=device,
            )
            elo_data[temp][elo] = res_elo
            print(f"        Elo {elo:<4d} | Score: {res_elo['score_str']:<16} | Mat: {res_elo['mat_str']}")

    model.select_action = orig_select
    cleanup_compiled()

    out_metrics = {
        "loss": final_loss,
        "top1": final_top1,
        "throughput": train_rate,
        "params": param_count,
        "elo": elo_data,
        "model": model,
        "cfg": arm_cfg,
        "best_val_epoch": best_val_epoch,
        "best_val_state": best_val_state,
        "best_val_metrics": best_val_metrics,
        "last_val_metrics": last_val_metrics,
    }
    if last_val_metrics is not None:
        reported_vm = best_val_metrics if (eval_best_val and best_val_metrics is not None) else last_val_metrics
        out_metrics["val_loss"] = reported_vm["val_loss"]
        out_metrics["val_mloss"] = reported_vm["val_mloss"]
        out_metrics["val_mtop1"] = reported_vm["val_mtop1"]

    return out_metrics


# =====================================================================
# 5. MAIN SWEEP RUNNER
# =====================================================================
def main():
    cpu_cores = os.cpu_count() or 8
    default_workers = max(2, min(cpu_cores - 2, 16))

    parser = argparse.ArgumentParser(description="QRot + RootKAN + RangeNorm Weight-Step Sweep")
    parser.add_argument("--dataset", type=str, default="data/chess/sf_dataset.pt", help="Path to SF dataset")
    parser.add_argument("--val_data", type=str, default="data/chess/sf_val_dataset.pt", help="Optional held-out validation dataset path")
    parser.add_argument("--eval_best_val", action="store_true", help="Run SF gauntlet on best-val checkpoint instead of final epoch")
    parser.add_argument("--resume", type=str, default="", help="Pretrained bot checkpoint")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs per arm")
    parser.add_argument("--batch", type=int, default=2048, help="Batch size")
    parser.add_argument("--lr", type=float, default=1.0e-3, help="Peak learning rate")
    parser.add_argument("--compile_mode", type=str, default="reduce-overhead", choices=["reduce-overhead", "max-autotune", "default"], help="torch.compile mode")
    parser.add_argument("--games_per_elo", type=int, default=500, help="Eval games per Elo and Temperature")
    parser.add_argument("--max_plies", type=int, default=400, help="Max plies per eval game")
    parser.add_argument("--eval_workers", type=int, default=default_workers, help="Parallel SF workers")
    parser.add_argument("--eval_temps", type=float, nargs="+", default=[0.0, 0.7], help="Evaluation temperatures")
    parser.add_argument("--only", type=str, nargs="+", default=None, help="Run only matching arms")
    parser.add_argument("--skip", type=str, nargs="+", default=None, help="Skip matching arms")
    parser.add_argument("--champion_out", type=str, default="out/dialectic_patt_bot_sweep10_champion.pt", help="Champion output path")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    args = parser.parse_args()

    device, amp_dtype = setup_torch()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    seed_everything(args.seed)
    os.makedirs("out", exist_ok=True)

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset not found at '{args.dataset}'")

    print(f"\nLoading dataset from '{args.dataset}' into {device}...")
    sf_data = torch.load(args.dataset, map_location=device, weights_only=False)
    if "legal_masks" in sf_data:
        del sf_data["legal_masks"]
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sf_data["boards"] = sf_data["boards"].contiguous()
    sf_data["is_white"] = sf_data["is_white"].contiguous()
    sf_data["targets"] = sf_data["targets"].contiguous()
    if "castling_rights" in sf_data:
        sf_data["castling_rights"] = sf_data["castling_rights"].contiguous()

    print(f"Loaded {sf_data['targets'].shape[0]:,} training positions successfully.")

    val_data = None
    if args.val_data:
        if not os.path.exists(args.val_data):
            raise FileNotFoundError(f"Validation dataset not found at '{args.val_data}'")
        print(f"Loading validation dataset from '{args.val_data}' into {device}...")
        val_data = torch.load(args.val_data, map_location=device, weights_only=False)
        if "legal_masks" in val_data:
            del val_data["legal_masks"]
            if device.type == "cuda":
                torch.cuda.empty_cache()
        val_data["boards"] = val_data["boards"].contiguous()
        val_data["is_white"] = val_data["is_white"].contiguous()
        val_data["targets"] = val_data["targets"].contiguous()
        if "castling_rights" in val_data:
            val_data["castling_rights"] = val_data["castling_rights"].contiguous()
        val_data["illegal_masks"] = compute_val_illegal_masks(val_data, device)
        print(f"Loaded {val_data['targets'].shape[0]:,} validation positions (legal masks precomputed).")

    sf_exec = shutil.which("stockfish") or ("./stockfish.exe" if os.path.exists("stockfish.exe") else None)
    if not sf_exec:
        raise RuntimeError("Stockfish binary required for evaluation gauntlet.")

    test_elos = [1350, 1600]
    base_cfg = {
        "dim": 128,
        "num_tokens": 256,
        "rollout_steps": 6,
        "num_heads": 8,
        "head_dim": 32,
        "untie_rollout": True,
        "use_linear_biases": False,
        "use_geo_offset_bias": True,
        "lr": args.lr,
        "batch_size": args.batch,
        "wstep_div": 20.0,
    }

    all_arms = [
        {
            **base_cfg,
            "name": "1. Baseline SwiGLU",
            "ffn_mode": "swiglu",
            "use_wstep": False,
        },
        {
            **base_cfg,
            "name": "2. SwiGLU + RangeNorm wstep",
            "ffn_mode": "swiglu",
            "use_wstep": True,
        },
        {
            **base_cfg,
            "name": "3. QRot Base + RangeNorm wstep",
            "ffn_mode": "base",
            "use_wstep": True,
        },
        {
            **base_cfg,
            "name": "4. QRot Radial-RootKAN + RangeNorm wstep",
            "ffn_mode": "radial",
            "use_wstep": True,
        },
        {
            **base_cfg,
            "name": "5. QRot Base",
            "ffn_mode": "base",
            "use_wstep": False,
        },
        #{
        #    **base_cfg,
        #    "name": "6. QRot Radial-RootKAN",
        #    "ffn_mode": "radial",
        #    "use_wstep": False,
        #},
    ]

    sweep_arms = select_arms(all_arms, only=args.only, skip=args.skip)
    if not sweep_arms:
        print("[Notice] No sweep arms matched filters.")
        return

    print(
        f" {len(sweep_arms)} Configs | {args.epochs} Epochs/Arm | LR: {args.lr:.1e} | Compile: {args.compile_mode} | "
        f"Eval Pool: {args.eval_workers} SF workers | Gauntlet: {args.games_per_elo} Games @ Elos {test_elos} across Temps {args.eval_temps} (Max Plies: {args.max_plies})"
    )
    print("=" * 145)

    def fmt_cell(t_dict, elo):
        if not t_dict or elo not in t_dict:
            return "N/A"
        cell = t_dict[elo]
        return f"{cell['score_str']} ({cell['mat_str'].strip()})"

    def _parse_mat(cell):
        if "mat_lead" in cell:
            return float(cell["mat_lead"])
        return float(cell.get("mat_str", "0").replace("cp", "").strip() or 0.0)

    def compute_composite_score(res):
        score = res.get("val_mtop1", res["top1"]) * 0.05
        weights = {0.0: 1.0, 0.7: 0.8}
        for temp, t_data in res["elo"].items():
            tw = weights.get(temp, 1.0)
            e13 = t_data.get(1350, {})
            e16 = t_data.get(1600, {})
            tot13 = max(1, e13.get("wins", 0) + e13.get("draws", 0) + e13.get("losses", 0))
            tot16 = max(1, e16.get("wins", 0) + e16.get("draws", 0) + e16.get("losses", 0))

            w13 = e13.get("wins", 0) / tot13
            w16 = e16.get("wins", 0) / tot16
            d13 = e13.get("draws", 0) / tot13
            d16 = e16.get("draws", 0) / tot16
            m13 = _parse_mat(e13)
            m16 = _parse_mat(e16)
            score += tw * ((w16 * 4.0) + (w13 * 2.0) + ((d13 + d16) * 0.75) + ((m13 + m16) / 1000.0 * 1.5))
        return score

    lb_cols = [
        ("Params", "params", 9, ",d"),
        ("Pos/s", "throughput", 6, ".0f"),
        ("Loss", "loss", 7, ".4f"),
        ("Top-1%", "top1", 6, ".1f"),
    ]
    if val_data is not None:
        lb_cols.extend([
            ("ValLoss", "val_loss", 7, ".4f"),
            ("ValMLoss", "val_mloss", 8, ".4f"),
            ("VMTop1%", "val_mtop1", 7, ".1f"),
            ("BestEp", "best_val_epoch", 6, "d"),
        ])
    for t in args.eval_temps:
        for e in test_elos:
            lb_cols.append((
                f"{e} (T={t:.1f})",
                lambda m, temp=t, elo=e: fmt_cell(m["elo"].get(temp, {}), elo),
                22,
                "<22",
            ))

    lb = Leaderboard(
        title="QROT + ROOTKAN + RANGENORM WSTEP LEADERBOARD",
        columns=lb_cols,
        name_width=46,
    )

    sf_pool = FastStockfishEvalPool(sf_exec, num_workers=args.eval_workers, hash_mb=32)
    try:
        for idx, arm in enumerate(sweep_arms):
            print(f"\n[Arm {idx + 1}/{len(sweep_arms)}] Running: {arm['name']} ...")
            res = train_and_eval_arm(
                arm_cfg=arm,
                dataset=sf_data,
                sf_pool=sf_pool,
                val_dataset=val_data,
                eval_best_val=args.eval_best_val,
                warm_start_ckpt=args.resume,
                compile_mode=args.compile_mode,
                epochs=args.epochs,
                default_batch=args.batch,
                elos=test_elos,
                eval_temps=args.eval_temps,
                games_per_elo=args.games_per_elo,
                max_plies=args.max_plies,
                amp_dtype=amp_dtype,
                device=device,
            )

            arm_ckpt_path = f"out/sweep10_arm_{idx}.pt"
            torch.save(
                {
                    "model_state_dict": res["model"].state_dict(),
                    "config": arm,
                    "arm_name": arm["name"],
                    "results": {
                        "loss": res["loss"],
                        "top1": res["top1"],
                        "throughput": res["throughput"],
                        "best_val_epoch": res["best_val_epoch"],
                        "best_val_metrics": res["best_val_metrics"],
                        "last_val_metrics": res["last_val_metrics"],
                        "elo": res["elo"],
                    },
                },
                arm_ckpt_path,
            )

            if res["best_val_state"] is not None:
                best_arm_ckpt_path = f"out/sweep10_arm_{idx}_best_val.pt"
                torch.save(
                    {
                        "model_state_dict": res["best_val_state"],
                        "config": arm,
                        "arm_name": arm["name"],
                        "epoch": res["best_val_epoch"],
                        "val_metrics": res["best_val_metrics"],
                    },
                    best_arm_ckpt_path,
                )

            lb.add(
                name=arm["name"],
                metrics=res,
                score=compute_composite_score(res),
                payload={"arm": arm, "res": res},
            )
    finally:
        sf_pool.close()

    if not lb.rows:
        print("[Notice] No arms completed.")
        return

    ranked = lb.render()
    best = ranked[0]["payload"]
    best_model = best["res"]["model"]

    shape_metadata = {
        "dim": best_model.dim,
        "head_dim": best["arm"]["head_dim"],
        "num_heads": best["arm"]["num_heads"],
        "num_tokens": best["arm"]["num_tokens"],
        "rollout_steps": best["arm"]["rollout_steps"],
        "untie_rollout": best["arm"]["untie_rollout"],
        "use_linear_biases": best["arm"]["use_linear_biases"],
        "use_geo_offset_bias": best["arm"]["use_geo_offset_bias"],
        "ffn_mode": best["arm"]["ffn_mode"],
        "use_wstep": best["arm"]["use_wstep"],
        "tensor_shapes": {k: list(v.shape) for k, v in best_model.state_dict().items()},
    }

    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "config": {**best["arm"], **shape_metadata},
            "arm_name": best["arm"]["name"],
            "base_checkpoint": args.resume,
        },
        args.champion_out,
    )
    print(f"\n[Champion Saved]     -> {args.champion_out} (from {best['arm']['name']})")
    if args.resume:
        print(f"[Pretrained Kept]    -> {args.resume} remains untouched.\n")


if __name__ == "__main__":
    main()