from dataclasses import replace
import math
import random
import torch
import torch.nn.functional as F

from models.kkadam7 import Config, GPT
from optimizers.triton_poincare_soap3 import PoincareSOAPOptimizer


DISTRACTOR_RANGE = (0, 256)
KEY_RANGE = (256, 384)
VAL_RANGE = (384, 512)

TRAIN_NEEDLES = 8
EVAL_NEEDLES = 4


def seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_multi_needle_batch(
    vocab_size: int,
    batch_size: int,
    total_len: int,
    num_needles: int,
    device: str | torch.device,
    num_queries: int = 1,
    target_depth_ratio: float | None = None,
    distractor_range: tuple[int, int] = DISTRACTOR_RANGE,
    key_range: tuple[int, int] = KEY_RANGE,
    val_range: tuple[int, int] = VAL_RANGE,
):
    """
    Plants `num_needles` distinct (KEY, VAL) pairs inside the haystack and
    places `num_queries` queried keys at the end of the sequence.

    - Training (`target_depth_ratio=None`): all needle slots and query order are
      randomized; returns `targets` of shape (B, num_queries).
    - Eval (`target_depth_ratio` in [0, 1]): needle 0 is placed at the target
      depth and queried at `seq[:, -1]` (`num_queries=1`).
    """
    assert 1 <= num_queries <= num_needles
    haystack_len = total_len - num_queries
    n_slots = haystack_len // 2
    assert n_slots >= num_needles, (
        f"total_len={total_len} too small for num_needles={num_needles}, num_queries={num_queries}"
    )

    d_lo, d_hi = distractor_range
    k_lo, k_hi = key_range
    v_lo, v_hi = val_range
    assert k_hi - k_lo >= num_needles

    seq = torch.randint(d_lo, d_hi, (batch_size, total_len), device=device)

    # Distinct keys per sequence so no duplicate keys exist within a haystack
    keys = (
        torch.rand(batch_size, k_hi - k_lo, device=device)
        .topk(num_needles, dim=-1)
        .indices
        + k_lo
    )
    vals = torch.randint(v_lo, v_hi, (batch_size, num_needles), device=device)

    if target_depth_ratio is None:
        chosen_slots = (
            torch.rand(batch_size, n_slots, device=device)
            .topk(num_needles, dim=-1)
            .indices
        )
        positions = chosen_slots * 2
        q_order = (
            torch.rand(batch_size, num_needles, device=device)
            .topk(num_queries, dim=-1)
            .indices
        )
    else:
        assert num_queries == 1
        max_slot = n_slots - 1
        target_slot = min(max_slot, max(0, int(round(target_depth_ratio * max_slot))))
        slot_scores = torch.rand(batch_size, n_slots, device=device)
        slot_scores[:, target_slot] = -1.0
        other_slots = slot_scores.topk(num_needles - 1, dim=-1).indices
        target_col = torch.full(
            (batch_size, 1), target_slot, device=device, dtype=torch.long
        )
        positions = torch.cat([target_col, other_slots], dim=1) * 2
        q_order = torch.zeros((batch_size, 1), device=device, dtype=torch.long)

    b_idx = torch.arange(batch_size, device=device).unsqueeze(1)
    seq[b_idx, positions] = keys
    seq[b_idx, positions + 1] = vals

    q_keys = keys.gather(1, q_order)
    targets = vals.gather(1, q_order)
    seq[:, -num_queries:] = q_keys
    return seq, targets  # (B, total_len), (B, num_queries)


def build_poincare_soap_optimizer(model: GPT, cfg: Config) -> PoincareSOAPOptimizer:
    return PoincareSOAPOptimizer(
        model.parameters(),
        lr=cfg.learning_rate,
        beta1=cfg.soap2_beta1,
        beta2=0.999,
        weight_decay=cfg.weight_decay,
        use_grms=cfg.use_grms,
        use_soap=cfg.use_soap,
        kron_freq=cfg.kron_freq,
        cov_dtype=torch.bfloat16 if cfg.soap2_cov_dtype == "bf16" else torch.float32,
        cov_freq=cfg.soap2_cov_freq,
        m_dtype=torch.bfloat16 if cfg.soap2_m_dtype == "bf16" else torch.float32,
        v_factor=cfg.soap2_v_factor,
        u_scale=cfg.soap2_u_scale,
    )


def train_for_niah(
    model: GPT,
    steps: int = 3000,
    batch_size: int = 64,
    min_len: int = 64,
    max_len: int = 1024,
    num_needles: int = TRAIN_NEEDLES,
    lr: float | None = None,
    min_lr: float | None = None,
    warmup_steps: int = 100,
    log_every: int = 500,
):
    model.train()
    dev = model.wte.weight.device
    cfg = model.cfg
    use_amp = cfg.use_bf16 and dev.type == "cuda"

    peak_lr = cfg.learning_rate if lr is None else lr
    end_lr = cfg.min_lr if min_lr is None else min_lr
    opt = build_poincare_soap_optimizer(model, cfg)

    for step in range(1, steps + 1):
        if step <= warmup_steps:
            cur_lr = peak_lr * step / max(1, warmup_steps)
        else:
            progress = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = end_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (
                peak_lr - end_lr
            )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        T = random.randint(min_len, max_len)
        seq, targets = make_multi_needle_batch(
            cfg.vocab_size,
            batch_size,
            T,
            num_needles=num_needles,
            num_queries=num_needles,
            device=dev,
        )

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h, _, _, _ = model(seq)

        logits = h[:, -num_needles:, :].float() @ model.lm_head.weight.float().T
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        opt.step()

        # Refresh clusters AFTER forward + step so reservoirs are populated
        if cfg.attn_type == "clustered_linear_simplex" and (
            step in cfg.early_warmup_steps
            or (cfg.v11_interval > 0 and step % cfg.v11_interval == 0)
        ):
            model.refresh_attn_clusters()

        if step % log_every == 0 or step == steps:
            acc = (logits.argmax(dim=-1) == targets).float().mean().item()
            print(
                f"  [{cfg.attn_type}] step {step:4d}/{steps} | "
                f"T={T:4d} | loss={loss.item():.3f} | acc={acc * 100:5.1f}%"
            )


@torch.no_grad()
def evaluate_niah(
    model: GPT,
    total_len: int,
    depth: float,
    num_needles: int = EVAL_NEEDLES,
    batch_size: int = 32,
    num_batches: int = 8,
    eval_seed: int | None = None,
):
    model.eval()
    dev = model.wte.weight.device
    cfg = model.cfg
    use_amp = cfg.use_bf16 and dev.type == "cuda"

    if eval_seed is not None:
        seed_everything(eval_seed)

    total_correct = 0
    total_samples = 0
    total_nll = 0.0

    for _ in range(num_batches):
        seq, targets = make_multi_needle_batch(
            cfg.vocab_size,
            batch_size,
            total_len,
            num_needles=num_needles,
            num_queries=1,
            device=dev,
            target_depth_ratio=depth,
        )
        targets = targets.squeeze(1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h, _, _, _ = model(seq)

        last_logits = h[:, -1, :].float() @ model.lm_head.weight.float().T
        preds = last_logits.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_nll += F.cross_entropy(last_logits, targets, reduction="sum").item()
        total_samples += batch_size

    return total_correct / total_samples, total_nll / total_samples


def run_comparative_niah():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    base = Config(
        n_layer=4,
        n_head=8,
        n_embd=256,
        block_size=1024,
        vocab_size=50304,
        loss_mode="ce",
        use_bf16=False,
        cls_use_denom=False,
        # Poincare SOAP (adamless) + dropped LR
        learning_rate=1e-3,
        min_lr=1e-4,
        weight_decay=0.01,
        use_grms=True,
        use_soap=True,
        kron_freq=50,
        soap2_cov_dtype="bf16",
        soap2_cov_freq=1,
        soap2_m_dtype="fp32",
        soap2_v_factor="soap",
        soap2_beta1=0.0,
        soap2_u_scale=1.0,
    )

    specs = {}
    for use_pe in (True, False):
        pe_tag = "wpe" if use_pe else "nope"
        specs[f"sdpa_{pe_tag}"] = replace(
            base, attn_type="causal_sdpa", use_pos_emb=use_pe
        )
        specs[f"focused_{pe_tag}"] = replace(
            base, attn_type="focused_linear_simplex", use_pos_emb=use_pe
        )
        specs[f"clustered_{pe_tag}"] = replace(
            base,
            attn_type="clustered_linear_simplex",
            use_pos_emb=use_pe,
            use_bf16=True,
            cls_inter_bf16=True,
        )

    models = {}
    print("Training models on multi-needle associative recall (PoincareSOAP, beta1=0.0)...")
    for name, cfg in specs.items():
        print(f"-> {name}")
        # Reset seed per model so all architectures share the exact same init & T schedule
        seed_everything(1337)
        m = GPT(cfg).to(device)
        train_for_niah(
            m,
            steps=3000,
            batch_size=64,
            min_len=64,
            max_len=1024,
            num_needles=TRAIN_NEEDLES,
        )
        models[name] = m

    lengths = [128, 256, 512, 1024]
    depths = [0.05, 0.25, 0.50, 0.75, 0.95]

    print("=" * 168)
    print(f"MULTI-NEEDLE NIAH ({EVAL_NEEDLES} needles) ACCURACY & TARGET NLL")
    print("=" * 168)

    for T in lengths:
        print(f"\n--- Sequence Length T = {T} ---")
        print(f"{'Depth':<8} | " + " | ".join(f"{name:<24}" for name in models.keys()))
        print("-" * 168)
        for d in depths:
            eval_seed = 100_000 + T * 100 + int(round(d * 100))
            res_str = []
            for m in models.values():
                acc, nll = evaluate_niah(
                    m,
                    total_len=T,
                    depth=d,
                    num_needles=EVAL_NEEDLES,
                    eval_seed=eval_seed,
                )
                res_str.append(f"acc={acc * 100:5.1f}% (nll={nll:5.2f})")
            print(f"{int(d * 100):>3}%     | " + " | ".join(f"{s:<24}" for s in res_str))


if __name__ == "__main__":
    run_comparative_niah()