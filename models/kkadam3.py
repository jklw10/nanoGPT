"""
kkadam.py
Head-to-head OpenWebText LM benchmark (dense_zipf_poinc_4k) comparing:
  - AdamW baseline
  - poincare soap optimizer
"""

from dataclasses import dataclass, replace
import math
import time
import cut_cross_entropy
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.non_ml.triton_clusters import (
    kmeans_v11,
    warmup_kmeans_graphs,
    warmup_polish_graphs,
    kvars_fit,
    kvars_reproject_step,
    kvars_predict,
)
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer
import parts.utils as utils

torch._inductor.config.disable_cpp_codegen = True
torch._inductor.config.triton.cudagraphs = False
torch._dynamo.config.force_parameter_static_shapes = False
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.accumulated_cache_size_limit = 1024


@dataclass(frozen=True)
class Config:
    dataset: str = "openwebtext"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 1337
    batch_size: int = 64
    block_size: int = 64
    vocab_size: int = 50304
    always_byte: bool = False

    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 256
    bias: bool = False
    use_bf16: bool = False

    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    lr_decay_iters: int = 30000
    max_iters: int = 50000
    eval_interval: int = 1000
    eval_iters: int = 30

    # Vocab Head (Poincaré Zipf-Routed Head)
    loss_mode: str = "zipf_routed"
    zipf_cluster_algo: str = "kmeans_poinc"
    v11_k_coarse: int = 64
    v11_slack: float = 1.10
    v11_sub_n: int = 16384
    tree_depth: int = 10
    k_bank: int = 4096
    k_heavy: int = 1024
    route_chunk_size: int = 512
    polish_steps: int = 3
    robust_cap_q: float | None = 0.95

    reproj_interval: int = 50
    v11_interval: int = 1000
    early_warmup_steps: tuple[int, ...] = (1,2,5,25, 100)

    mlp_type: str = "dense_base"
    hidden_dim: int = 1024

    # Optimizer & Regularization Flags
    optimizer_engine: str = "adamw"  # "adamw" | "soap"
    weight_decay: float = 0.01


    use_grms: bool = False
    use_soap: bool = False
    kron_freq: int = 10


BASE_CFG = Config()

EXPERIMENTS = {
    # 1. Baseline AdamW
    "poinc_adamw": (False, BASE_CFG),

    "adam_cce": (True, replace(
        BASE_CFG, optimizer_engine="adam", weight_decay=0.01,
        loss_mode = "cce"
    )),
    "poinc_soap_50_cce": (True, replace(
        BASE_CFG, optimizer_engine="soap", weight_decay=0.01,
        use_grms=True,
        use_soap = True,
        kron_freq = 50,
        loss_mode = "cce"
    )),
    "poinc_soap_50": (True, replace(
        BASE_CFG, optimizer_engine="soap", weight_decay=0.01,
        use_grms=True,
        use_soap = True,
        kron_freq = 50,
    )),
    "poinc_soap_10": (False, replace(
        BASE_CFG, optimizer_engine="soap", weight_decay=0.01,
        use_grms=True,
        use_soap = True,
    )),
    "poinc_soapless": (False, replace(
        BASE_CFG, optimizer_engine="soap", weight_decay=0.01,
        use_grms=True,
        use_soap = False,
    )),
    "poinc_no_grms": (False, replace(
        BASE_CFG, optimizer_engine="soap", weight_decay=0.01,
        use_grms=False,
    )),

}

decode, vocab_size = utils.get_meta(BASE_CFG.dataset, always_byte=BASE_CFG.always_byte)
get_batch = utils.get_get_batch(BASE_CFG.block_size, BASE_CFG.batch_size, BASE_CFG.dataset, BASE_CFG.device)


def get_lr(it: int, cfg: Config) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    decay = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (cfg.learning_rate - cfg.min_lr)




def zscore_columns(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    return (x - mean) / (std + eps)



def _principal_axis_order(sub: torch.Tensor) -> torch.Tensor:
    centered = sub - sub.mean(dim=0, keepdim=True)
    v = torch.randn(sub.shape[1], device=sub.device, dtype=sub.dtype)
    v = v / (torch.linalg.norm(v) + 1e-9)
    for _ in range(3):
        z = centered @ v
        v = centered.T @ z
        v = v / (torch.linalg.norm(v) + 1e-9)
    return torch.argsort(centered @ v)


def _split_into_m_leaves(W: torch.Tensor, idxs: torch.Tensor, m_leaves: int, out: list):
    if m_leaves <= 1:
        out.append(idxs)
        return
    n = idxs.shape[0]
    if n <= 1:
        out.append(idxs)
        for _ in range(m_leaves - 1):
            out.append(idxs.new_empty(0))
        return
    m_left = m_leaves // 2
    m_right = m_leaves - m_left
    order = _principal_axis_order(W[idxs])
    half = (n * m_left) // m_leaves
    _split_into_m_leaves(W, idxs[order[:half]], m_left, out)
    _split_into_m_leaves(W, idxs[order[half:]], m_right, out)


@torch.no_grad()
def build_v11_tree_buckets(
    W: torch.Tensor,
    depth: int,
    k_coarse: int = 32,
    slack: float = 1.10,
    sub_n: int = 16384,
    cluster_algo: str = "kmeans_poinc",
    polish_steps: int = 3,
    robust_cap_q: float | None = 0.95,
):
    V, _ = W.shape
    M = 1 << depth
    k_c = min(k_coarse, max(2, M // 2))
    S_bucket = math.ceil(slack * V / M)
    eff_sub_n = min(sub_n, V)
    use_g = (W.device.type == "cuda")

    if cluster_algo == "kmeans_poinc":
        C_coarse, coarse_assign, _ = kmeans_v11(
            W, k=k_c, sub_n=eff_sub_n, metric="poincare",
            polish_steps=polish_steps, return_assign=True, half_x=True, use_graph=use_g,
        )
    elif cluster_algo == "kmeans_sph":
        C_coarse, coarse_assign, _ = kmeans_v11(
            W, k=k_c, sub_n=eff_sub_n, metric="spherical",
            polish_steps=polish_steps, return_assign=True, half_x=True, use_graph=use_g,
        )
    else:
        raise ValueError(f"Unknown zipf_cluster_algo: {cluster_algo}")

    k_actual = C_coarse.shape[0]
    counts = torch.bincount(coarse_assign, minlength=k_actual).cpu().tolist()

    while True:
        m_alloc = [math.ceil(c / S_bucket) if c > 0 else 0 for c in counts]
        if sum(m_alloc) <= M:
            break
        S_bucket = math.ceil(S_bucket * 1.05)

    rem = M - sum(m_alloc)
    while rem > 0:
        best_c = max((c for c in range(k_actual) if counts[c] > 0), key=lambda c: counts[c] / m_alloc[c])
        m_alloc[best_c] += 1
        rem -= 1

    buckets = []
    for c in range(k_actual):
        if m_alloc[c] == 0:
            continue
        idxs = (coarse_assign == c).nonzero(as_tuple=True)[0]
        _split_into_m_leaves(W, idxs, m_alloc[c], buckets)

    leaf_tokens = torch.zeros((M, S_bucket), device=W.device, dtype=torch.long)
    leaf_valid = torch.zeros((M, S_bucket), device=W.device, dtype=torch.bool)
    for leaf_id, idxs in enumerate(buckets):
        cnt = idxs.shape[0]
        if cnt > 0:
            leaf_tokens[leaf_id, :cnt] = idxs
            leaf_valid[leaf_id, :cnt] = True
    return leaf_tokens, leaf_valid


class DenseMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.gelu(self.c_fc(x))
        out = self.c_proj(h)
        h_pool = h.mean(dim=1)
        res_pool = out.mean(dim=1)
        return out, h_pool, res_pool


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = DenseMLP(config.n_embd, hidden=config.hidden_dim, bias=config.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln_1(x))
        mlp_out, h_pool, res_pool = self.mlp(self.ln_2(x))
        return x + mlp_out, h_pool, res_pool


class GPT(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight

        V = config.vocab_size
        self.K_heavy = min(config.k_heavy, max(0, V - config.k_bank))
        V_tail = max(1, V - self.K_heavy)
        self.depth = config.tree_depth if V_tail > 2048 else 4
        self.M = 1 << self.depth
        S_bucket = math.ceil(config.v11_slack * V_tail / self.M)
        dev = self.wte.weight.device
        self.register_buffer("token_freq", torch.zeros(V, dtype=torch.float32, device=dev))
        self.register_buffer("heavy_idx", torch.arange(self.K_heavy, dtype=torch.long, device=dev))
        self.register_buffer("leaf_tokens", torch.zeros((self.M, S_bucket), dtype=torch.long, device=dev))
        self.register_buffer("leaf_valid", torch.zeros((self.M, S_bucket), dtype=torch.bool, device=dev))
        self._update_zipf_budget(S_bucket)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _update_zipf_budget(self, S_bucket: int):
        self.S_bucket = S_bucket
        K_rem = max(1, self.cfg.k_bank - self.K_heavy)
        max_p = max(1, (K_rem - 1) // self.S_bucket)
        self.P = min(self.M - 1, max(1, min((2 * K_rem) // (3 * self.S_bucket), max_p)))
        self.K_routed = self.P * self.S_bucket
        self.K_tail = max(1, self.cfg.k_bank - self.K_heavy - self.K_routed)

    @torch.no_grad()
    def track_targets(self, targets: torch.Tensor):
        counts = torch.bincount(targets.reshape(-1), minlength=self.token_freq.shape[0]).float()
        self.token_freq.mul_(0.98).add_(counts)

    @torch.no_grad()
    def refresh_vocab_tree(self):
        freq_order = torch.argsort(self.token_freq, descending=True)
        heavy, tail_vocab = freq_order[:self.K_heavy], freq_order[self.K_heavy:]
        lt, lv = build_v11_tree_buckets(
            self.wte.weight[tail_vocab], self.depth,
            k_coarse=self.cfg.v11_k_coarse, slack=self.cfg.v11_slack, sub_n=self.cfg.v11_sub_n,
            cluster_algo=self.cfg.zipf_cluster_algo, polish_steps=self.cfg.polish_steps,
            robust_cap_q=self.cfg.robust_cap_q,
        )
        if lt.shape != self.leaf_tokens.shape:
            self.leaf_tokens = torch.zeros_like(lt)
            self.leaf_valid = torch.zeros_like(lv)
            self._update_zipf_budget(lt.shape[1])
        self.heavy_idx.copy_(heavy)
        self.leaf_tokens.copy_(tail_vocab[lt])
        self.leaf_valid.copy_(lv)

    def _loss_zipf_routed(self, h_flat: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        centroids = self.wte.weight
        with torch.no_grad():
            leaf_embs = centroids[self.leaf_tokens] * self.leaf_valid.unsqueeze(-1).to(centroids.dtype)
            leaf_counts = self.leaf_valid.sum(dim=1, keepdim=True).clamp(min=1).to(centroids.dtype)
            leaf_centroids = leaf_embs.sum(dim=1) / leaf_counts

        N = h_flat.shape[0]
        tot = 0.0
        heavy_valid = torch.ones(self.K_heavy, dtype=torch.bool, device=h_flat.device)
        exact_cut = self.K_heavy + self.K_routed

        for i in range(0, N, self.cfg.route_chunk_size):
            h_c = h_flat[i:i + self.cfg.route_chunk_size]
            t_c = targets[i:i + self.cfg.route_chunk_size]
            with torch.no_grad():
                coarse_scores = h_c @ leaf_centroids.T
                sorted_clusters = torch.argsort(F.softmax(coarse_scores.float(), dim=-1).sum(dim=0), descending=True)
                routed_c, unrouted_c = sorted_clusters[:self.P], sorted_clusters[self.P:]
                routed_idx = self.leaf_tokens[routed_c].reshape(-1)
                routed_valid = self.leaf_valid[routed_c].reshape(-1)
                rand_u = torch.randint(0, self.M - self.P, (self.K_tail,), device=h_flat.device)
                rand_s = torch.randint(0, self.S_bucket, (self.K_tail,), device=h_flat.device)
                tail_idx = self.leaf_tokens[unrouted_c[rand_u], rand_s]
                tail_valid = self.leaf_valid[unrouted_c[rand_u], rand_s]
                bank_idx = torch.cat([self.heavy_idx, routed_idx, tail_idx], dim=0)
                bank_valid = torch.cat([heavy_valid, routed_valid, tail_valid], dim=0).unsqueeze(0)
                valid_unrouted = self.leaf_valid[unrouted_c].sum().float().clamp(min=1.0)
                tail_scale = valid_unrouted / float(self.K_tail)

            sub_c, pos_c = centroids[bank_idx], centroids[t_c]
            bank_logits = (h_c @ sub_c.T).float()
            pos_score = (h_c * pos_c).sum(dim=-1).float()
            is_target = (bank_idx.unsqueeze(0) == t_c.unsqueeze(1))
            masked_logits = bank_logits.masked_fill(is_target | (~bank_valid), -1e9)

            overall_max = torch.maximum(pos_score.unsqueeze(1), masked_logits.max(dim=1, keepdim=True).values)
            pos_exp = torch.exp(pos_score.unsqueeze(1) - overall_max)
            exact_exp = torch.exp(masked_logits[:, :exact_cut] - overall_max).sum(dim=1, keepdim=True)
            tail_exp = tail_scale * torch.exp(masked_logits[:, exact_cut:] - overall_max).sum(dim=1, keepdim=True)
            tot = tot + (-pos_score.unsqueeze(1) + overall_max + torch.log(pos_exp + exact_exp + tail_exp)).sum()
        return tot / N

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], list[torch.Tensor]]:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)

        mlp_acts_list = []
        res_acts_list = []
        for block in self.blocks:
            x, h_mlp, h_res = block(x)
            mlp_acts_list.append(h_mlp)
            res_acts_list.append(h_res)

        h = self.ln_f(x)
        if targets is None:
            return h, None, mlp_acts_list, res_acts_list

        h_flat = h.view(-1, self.cfg.n_embd)
        t_flat = targets.view(-1)
        if self.cfg.loss_mode == "zipf_routed":
            ce_loss = self._loss_zipf_routed(h_flat, t_flat)
        elif self.cfg.loss_mode == "cce":
            ce_loss = cut_cross_entropy.linear_cross_entropy(h.to(torch.bfloat16), 
                                        self.lm_head.weight.to(torch.bfloat16), 
                                        targets, 
                                        impl='torch_compile')
        else:
            logits = self.lm_head(h)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        return h, ce_loss, mlp_acts_list, res_acts_list


def evaluate_model(raw_model: GPT, val_batches):
    raw_model.eval()
    tot_ce, tot_gen = 0.0, 0.0
    W = raw_model.lm_head.weight
    with torch.no_grad():
        for vx, vy in val_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=raw_model.cfg.use_bf16):
                h, _, _, _ = raw_model(vx)
            h_flat = h.view(-1, raw_model.cfg.n_embd).float()
            t_flat = vy.view(-1)
            W_f = W.float()
            n_tok, chunk_loss = h_flat.shape[0], 0.0
            for i in range(0, n_tok, 1024):
                chunk_loss += F.cross_entropy(h_flat[i:i + 1024] @ W_f.T, t_flat[i:i + 1024], reduction="sum").item()
            tot_ce += chunk_loss / n_tok
            tot_gen += F.cross_entropy(h[:, -1, :].float() @ W_f.T, vy[:, -1]).item()
    raw_model.train()
    return tot_ce / len(val_batches), tot_gen / len(val_batches)


def _warmup_vocab_graphs(active: dict[str, Config]):
    if BASE_CFG.device != "cuda":
        return
    zipf_specs = []
    for cfg in active.values():
        k_heavy = min(cfg.k_heavy, max(0, cfg.vocab_size - cfg.k_bank))
        v_tail = max(1, cfg.vocab_size - k_heavy)
        depth = cfg.tree_depth if v_tail > 2048 else 4
        M = 1 << depth
        k_c = min(cfg.v11_k_coarse, max(2, M // 2))
        eff_n = min(cfg.v11_sub_n, v_tail)
        zipf_specs.append(((k_c, cfg.n_embd), eff_n))

    for (dim, eff_n) in set(zipf_specs):
        warmup_kmeans_graphs([dim], sub_n=eff_n, metric="poincare", half_x=True, device=BASE_CFG.device)
        warmup_polish_graphs([dim], sub_n=eff_n, steps=3, metric="poincare", half_x=True, device=BASE_CFG.device)

def run_benchmarks():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    active = {k: replace(cfg, vocab_size=vocab_size) for k, (enabled, cfg) in EXPERIMENTS.items() if enabled}
    print(f"Device: {BASE_CFG.device} | Vocab: {vocab_size} | Active: {list(active.keys())}")

    # Deterministic validation set from BASE_CFG.seed
    utils.seed_all(BASE_CFG.seed)
    val_batches = [get_batch("val", BASE_CFG.block_size) for _ in range(BASE_CFG.eval_iters)]

    # Deterministic, isolated RNG stream for training batches (independent of eval_iters & active models)
    utils.seed_all(BASE_CFG.seed + 1)
    data_rng_state = utils.capture_rng_state()
    bx_s, by_s = get_batch("train", BASE_CFG.block_size)

    _warmup_vocab_graphs(active)

    raw_models, models, optimizers, cfgs = {}, {}, {}, {}

    for name, cfg in active.items():
        utils.seed_all(cfg.seed)
        m = GPT(cfg).to(cfg.device)
        m.refresh_vocab_tree()

        if cfg.optimizer_engine == "soap":
            opt = PoincareSOAPOptimizer(
                m.parameters(),
                lr=cfg.learning_rate,
                beta1=0.9,
                beta2=0.999,
                weight_decay=cfg.weight_decay,
                use_grms=cfg.use_grms,
                use_soap=cfg.use_soap,
                kron_freq=cfg.kron_freq,
            )
        else:
            opt = torch.optim.AdamW(
                m.parameters(),
                lr=cfg.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=cfg.weight_decay,
                fused=(cfg.device == "cuda"),
            )



        raw_models[name] = m
        cfgs[name] = cfg
        optimizers[name] = opt

        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        t0 = time.perf_counter()
        compiled_m = torch.compile(m)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, loss, _, _ = compiled_m(bx_s, by_s)
            loss.backward()
            opt.zero_grad(set_to_none=True)
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        models[name] = compiled_m
        print(f"  [COMPILED] {name:<22} ({n_params:5.2f}M params) in {(time.perf_counter() - t0):.2f} s")

    col_widths = {n: max(len(n), 16) for n in models.keys()}
    print("-" * 155)
    print(f"{'Step':<6} | " + " | ".join([f"{n:<{col_widths[n]}}" for n in models.keys()]) + " | ms/step")
    print(f"{'':<6} | " + " | ".join([f"{' val_ce    gen':<{col_widths[n]}}" for n in models.keys()]) + " |")
    print("-" * 155)

    interval_timing = {n: 0.0 for n in models.keys()}
    utils.seed_all(BASE_CFG.seed + 2)

    for it in range(BASE_CFG.max_iters):
        model_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(data_rng_state)
        bx, by = get_batch("train", BASE_CFG.block_size)
        data_rng_state = utils.capture_rng_state()
        utils.restore_rng_state(model_rng_state)
        step = it + 1
        is_eval = (step % BASE_CFG.eval_interval == 0 or step == BASE_CFG.max_iters)

        for rm in raw_models.values():
            rm.track_targets(by)

        do_v11 = (step in BASE_CFG.early_warmup_steps) or (step % BASE_CFG.v11_interval == 0)
        if do_v11:
            for rm in raw_models.values():
                rm.refresh_vocab_tree()

        for name, model in models.items():
            cfg, opt = cfgs[name], optimizers[name]
            lr = get_lr(it, cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                _, loss, mlp_acts, res_acts = model(bx, by)



            loss.backward()


            opt.step()

            if cfg.device == "cuda":
                torch.cuda.synchronize()
            interval_timing[name] += (time.perf_counter() - t0) * 1000.0

        if is_eval:
            eval_cells, ms_cells = [], []
            for name, rm in raw_models.items():
                v_ce, v_gen = evaluate_model(rm, val_batches)
                eval_cells.append(f"{f'{v_ce:7.4f} {v_gen:7.4f}':<{col_widths[name]}}")
                ms_cells.append(f"{interval_timing[name] / BASE_CFG.eval_interval:5.1f}")
                interval_timing[name] = 0.0
            print(f"{step:<6d} | " + " | ".join(eval_cells) + " | " + " / ".join(ms_cells))
            
if __name__ == "__main__":
    run_benchmarks()