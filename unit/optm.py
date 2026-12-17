import copy, torch
from optimizers.poincare_soap import PoincareSOAPOptimizer as RefOpt
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer as TritonOpt
import torch.nn.functional as F

#def check_parity(model_fn, use_soap, sync_step1_q=False, steps=15):
#    torch.manual_seed(0)
#    base = model_fn().cuda().float()
#    m_ref, m_tri = copy.deepcopy(base), copy.deepcopy(base)
#    opt_ref = RefOpt(m_ref.parameters(), lr=1e-3, kron_freq=5, gamma=1e-4, use_soap=use_soap)
#    opt_tri = TritonOpt(m_tri.parameters(), lr=1e-3, kron_freq=5, gamma=1e-4, use_soap=use_soap)
#
#    for step in range(steps):
#        for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#            g = torch.randn_like(p_r)
#            p_r.grad = g.clone()
#            p_t.grad = g.clone()
#        opt_ref.step()
#        opt_tri.step()
#
#        if sync_step1_q and step == 0:
#            for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#                sr, st = opt_ref.state[p_r], opt_tri.state[p_t]
#                if sr["Q_L"] is not None:
#                    st["Q_L"].copy_(sr["Q_L"])
#                    st["Q_R"].copy_(sr["Q_R"])
#
#    max_diff = max((a - b).abs().max().item() for a, b in zip(m_ref.parameters(), m_tri.parameters()))
#    return max_diff
#
#print("1) non-SOAP diff:", check_parity(
#    lambda: torch.nn.Sequential(torch.nn.Embedding(4096, 256), torch.nn.Linear(256, 512), torch.nn.LayerNorm(512)),
#    use_soap=False,
#))
#print("2) square SOAP diff:", check_parity(
#    lambda: torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.LayerNorm(256), torch.nn.Linear(256, 256)),
#    use_soap=True,
#))
#print("3) rect SOAP diff (step-1 nullspace Q synced):", check_parity(
#    lambda: torch.nn.Sequential(torch.nn.Embedding(4096, 256), torch.nn.Linear(256, 512), torch.nn.LayerNorm(512), torch.nn.Linear(512, 256)),
#    use_soap=True,
#    sync_step1_q=True,
#))


#torch.backends.cuda.matmul.allow_tf32 = False
#
#def check_soap(model_fn, sync_step1_q=False, steps=15):
#    torch.manual_seed(0)
#    base = model_fn().cuda().float()
#    m_ref, m_tri = copy.deepcopy(base), copy.deepcopy(base)
#    opt_ref = RefOpt(m_ref.parameters(), lr=1e-3, eps=1e-2, kron_freq=5, gamma=1e-4, use_soap=True)
#    opt_tri = TritonOpt(m_tri.parameters(), lr=1e-3, eps=1e-2, kron_freq=5, gamma=1e-4, use_soap=True)
#
#    for step in range(steps):
#        for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#            g = torch.randn_like(p_r)
#            p_r.grad = g.clone()
#            p_t.grad = g.clone()
#        opt_ref.step()
#        opt_tri.step()
#
#        if sync_step1_q and step == 0:
#            for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#                sr, st = opt_ref.state[p_r], opt_tri.state[p_t]
#                if sr["Q_L"] is not None:
#                    st["Q_L"].copy_(sr["Q_L"])
#                    st["Q_R"].copy_(sr["Q_R"])
#
#        if step in (0, 3, 4, 5, 14):
#            d = max((a - b).abs().max().item() for a, b in zip(m_ref.parameters(), m_tri.parameters()))
#            print(f"  step {step+1:2d}: max_diff = {d:.3e}")
#
#print("4. square SOAP (eps=1e-2):")
#check_soap(lambda: torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.LayerNorm(256), torch.nn.Linear(256, 256)))
#
#print("5. rect SOAP (eps=1e-2, step-1 Q synced):")
#check_soap(lambda: torch.nn.Sequential(torch.nn.Embedding(4096, 256), torch.nn.Linear(256, 512), torch.nn.LayerNorm(512), torch.nn.Linear(512, 256)), sync_step1_q=True)


#torch.backends.cuda.matmul.allow_tf32 = False
#torch.manual_seed(0)
#
#base = torch.nn.Sequential(
#    torch.nn.Embedding(4096, 256),
#    torch.nn.Linear(256, 512),
#    torch.nn.LayerNorm(512),
#    torch.nn.Linear(512, 256),
#).cuda().float()
#
#m_ref, m_tri = copy.deepcopy(base), copy.deepcopy(base)
#opt_ref = RefOpt(m_ref.parameters(), lr=1e-3, eps=1e-2, kron_freq=5, gamma=1e-4, use_soap=True)
#opt_tri = TritonOpt(m_tri.parameters(), lr=1e-3, eps=1e-2, kron_freq=5, gamma=1e-4, use_soap=True)
#
#for step in range(15):
#    for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#        g = torch.randn_like(p_r)
#        p_r.grad = g.clone()
#        p_t.grad = g.clone()
#    opt_ref.step()
#    opt_tri.step()
#
#    if step == 0:
#        for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#            sr, st = opt_ref.state[p_r], opt_tri.state[p_t]
#            if sr["Q_L"] is not None:
#                st["Q_L"].copy_(sr["Q_L"])
#                st["Q_R"].copy_(sr["Q_R"])
#
#    p_diffs = [(a - b).abs().max().item() for a, b in zip(m_ref.parameters(), m_tri.parameters())]
#    q_diffs = [
#        max((opt_ref.state[a]["Q_L"] - opt_tri.state[b]["Q_L"]).abs().max().item(),
#            (opt_ref.state[a]["Q_R"] - opt_tri.state[b]["Q_R"]).abs().max().item())
#        for a, b in zip(m_ref.parameters(), m_tri.parameters())
#        if opt_ref.state[a]["Q_L"] is not None
#    ]
#    v_diffs = [
#        (opt_ref.state[a]["exp_avg_sq"] - opt_tri.state[b]["exp_avg_sq"]).abs().max().item()
#        for a, b in zip(m_ref.parameters(), m_tri.parameters())
#        if opt_ref.state[a]["Q_L"] is not None
#    ]
#    print(f"step {step+1:2d} | max_p={max(p_diffs):.3e} (per={','.join(f'{x:.1e}' for x in p_diffs)}) | max_Q={max(q_diffs):.3e} | max_v={max(v_diffs):.3e}")

#torch.backends.cuda.matmul.allow_tf32 = False
#torch.manual_seed(0)
#
#base = torch.nn.Sequential(
#    torch.nn.Embedding(4096, 256),
#    torch.nn.Linear(256, 512),
#    torch.nn.LayerNorm(512),
#    torch.nn.Linear(512, 256),
#).cuda().float()
#
#m_ref, m_tri = copy.deepcopy(base), copy.deepcopy(base)
#opt_ref = RefOpt(m_ref.parameters(), lr=1e-3, eps=1e-2, kron_freq=5, gamma=1e-4, use_soap=True)
#opt_tri = TritonOpt(m_tri.parameters(), lr=1e-3, eps=1e-2, kron_freq=5, gamma=1e-4, use_soap=True)
#
#for step in range(15):
#    for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#        g = torch.randn_like(p_r)
#        p_r.grad = g.clone()
#        p_t.grad = g.clone()
#    opt_ref.step()
#    opt_tri.step()
#    if step == 0:
#        for p_r, p_t in zip(m_ref.parameters(), m_tri.parameters()):
#            sr, st = opt_ref.state[p_r], opt_tri.state[p_t]
#            if sr["Q_L"] is not None:
#                st["Q_L"].copy_(sr["Q_L"])
#                st["Q_R"].copy_(sr["Q_R"])
#    if step in (0, 3, 4, 5, 14):
#        d = max((a - b).abs().max().item() for a, b in zip(m_ref.parameters(), m_tri.parameters()))
#        print(f"step {step+1:2d}: max_diff = {d:.3e}")


#import optimizers.triton_poincare_soap as tps
#
#class MiniGPT(torch.nn.Module):
#    def __init__(self, V=4096, D=256, L=4, H=4):
#        super().__init__()
#        self.wte = torch.nn.Embedding(V, D)
#        self.wpe = torch.nn.Embedding(128, D)
#        self.blocks = torch.nn.ModuleList([
#            torch.nn.TransformerEncoderLayer(D, H, 4 * D, batch_first=True, norm_first=True, dropout=0.0)
#            for _ in range(L)
#        ])
#        self.ln_f = torch.nn.LayerNorm(D)
#        self.head = torch.nn.Linear(D, V, bias=False)
#        self.head.weight = self.wte.weight
#
#    def forward(self, x):
#        h = self.wte(x) + self.wpe(torch.arange(x.size(1), device=x.device))
#        for b in self.blocks:
#            h = b(h)
#        return self.head(self.ln_f(h))
#
#def run_probe(label, eps=1e-8, unbatched_eigh=False, steps=20):
#    torch.manual_seed(0)
#    base = MiniGPT().cuda().bfloat16()
#    m_ref, m_tri = copy.deepcopy(base), copy.deepcopy(base)
#    kw = dict(lr=1e-3, beta1=0.9, beta2=0.999, beta_cov=0.95, kron_freq=10,
#              max_kron_dim=2048, eps=eps, gamma=1e-4, delta=0.1, lambda_ngd=1.0,
#              weight_decay=1e-2, use_soap=True, use_grms=True)
#    opt_ref = RefOpt(m_ref.parameters(), **kw)
#    opt_tri = tps.PoincareSOAPOptimizer(m_tri.parameters(), **kw)
#
#    orig_eigh = torch.linalg.eigh
#    if unbatched_eigh:
#        def seq_eigh(A):
#            if A.ndim == 3:
#                res = [orig_eigh(A[i]) for i in range(A.shape[0])]
#                return torch.stack([r[0] for r in res]), torch.stack([r[1] for r in res])
#            return orig_eigh(A)
#        torch.linalg.eigh = seq_eigh
#
#    try:
#        print(f"\n=== {label} ===")
#        for step in range(1, steps + 1):
#            x = torch.randint(0, 4096, (8, 64), device="cuda")
#            y = torch.randint(0, 4096, (8, 64), device="cuda")
#            for m, opt in ((m_ref, opt_ref), (m_tri, opt_tri)):
#                opt.zero_grad(set_to_none=True)
#                loss = F.cross_entropy(m(x).view(-1, 4096), y.view(-1))
#                loss.backward()
#                opt.step()
#            if step == 1:
#                for (n, pr), (_, pt) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
#                    dp = (pr.float() - pt.float()).abs().max().item()
#                    if dp > 1e-3:
#                        print(f"  step 1 diff > 1e-3: {n} {tuple(pr.shape)} dp={dp:.3e}")
#            if step in (1, 10, 20):
#                with torch.no_grad():
#                    lr_val = F.cross_entropy(m_ref(x).view(-1, 4096), y.view(-1)).item()
#                    lt_val = F.cross_entropy(m_tri(x).view(-1, 4096), y.view(-1)).item()
#                max_p = max((a.float() - b.float()).abs().max().item() for a, b in zip(m_ref.parameters(), m_tri.parameters()))
#                print(f"  step {step:2d} | loss_ref={lr_val:.4f} loss_tri={lt_val:.4f} | max_p_diff={max_p:.3e}")
#    finally:
#        torch.linalg.eigh = orig_eigh
#
#run_probe("A: eps=1e-2 (checks all kernels/math)", eps=1e-2)
#run_probe("B: eps=1e-8 + unbatched eigh", eps=1e-8, unbatched_eigh=True)


#torch.backends.cuda.matmul.allow_tf32 = True
#torch.set_float32_matmul_precision("high")
#
#class MiniGPT(torch.nn.Module):
#    def __init__(self, V=4096, D=256, L=4, H=4):
#        super().__init__()
#        self.wte = torch.nn.Embedding(V, D)
#        self.wpe = torch.nn.Embedding(128, D)
#        self.blocks = torch.nn.ModuleList([
#            torch.nn.TransformerEncoderLayer(D, H, 4 * D, batch_first=True, norm_first=True, dropout=0.0)
#            for _ in range(L)
#        ])
#        self.ln_f = torch.nn.LayerNorm(D)
#        self.head = torch.nn.Linear(D, V, bias=False)
#        self.head.weight = self.wte.weight
#        for m in self.modules():
#            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
#                torch.nn.init.normal_(m.weight, std=0.02)
#
#    def forward(self, x):
#        h = self.wte(x) + self.wpe(torch.arange(x.size(1), device=x.device))
#        for b in self.blocks:
#            h = b(h)
#        return self.head(self.ln_f(h))
#
#def run_trial(seed, sync_after_step1=False, steps=50):
#    torch.manual_seed(seed)
#    base = MiniGPT().cuda().float()
#    m_ref, m_tri = copy.deepcopy(base), copy.deepcopy(base)
#    kw = dict(lr=1e-3, beta1=0.9, beta2=0.999, beta_cov=0.95, kron_freq=10,
#              max_kron_dim=2048, eps=1e-8, gamma=1e-4, delta=0.1, lambda_ngd=1.0,
#              weight_decay=1e-2, use_soap=True, use_grms=True)
#    opt_ref = RefOpt(m_ref.parameters(), **kw)
#    opt_tri = TritonOpt(m_tri.parameters(), **kw)
#
#    for step in range(1, steps + 1):
#        x = torch.randint(0, 4096, (8, 64), device="cuda")
#        y = torch.randint(0, 4096, (8, 64), device="cuda")
#        for m, opt in ((m_ref, opt_ref), (m_tri, opt_tri)):
#            opt.zero_grad(set_to_none=True)
#            loss = F.cross_entropy(m(x).view(-1, 4096), y.view(-1))
#            loss.backward()
#            opt.step()
#
#        if sync_after_step1 and step == 1:
#            with torch.no_grad():
#                for pr, pt in zip(m_ref.parameters(), m_tri.parameters()):
#                    pt.copy_(pr)
#                    sr, st = opt_ref.state[pr], opt_tri.state[pt]
#                    for k in ("exp_avg", "exp_avg_sq", "L_ema", "R_ema", "Q_L", "Q_R", "scale_ref"):
#                        if sr[k] is not None:
#                            st[k].copy_(sr[k])
#
#    with torch.no_grad():
#        lr_val = F.cross_entropy(m_ref(x).view(-1, 4096), y.view(-1)).item()
#        lt_val = F.cross_entropy(m_tri(x).view(-1, 4096), y.view(-1)).item()
#    max_p = max((a - b).abs().max().item() for a, b in zip(m_ref.parameters(), m_tri.parameters()))
#    print(f"seed={seed} sync1={str(sync_after_step1):5s} | loss_ref={lr_val:.4f} loss_tri={lt_val:.4f} | max_p_diff={max_p:.3e}")
#
#for s in (0, 1, 2):
#    run_trial(s, sync_after_step1=False)
#for s in (0, 1, 2):
#    run_trial(s, sync_after_step1=True)

import statistics

from optimizers.poincare_soap import PoincareSOAPOptimizer as RefPoincareSOAPOptimizer
from optimizers.triton_poincare_soap import PoincareSOAPOptimizer as TritonPoincareSOAPOptimizer

torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")


class MiniGPT(torch.nn.Module):
    def __init__(self, V=4096, D=256, L=4, H=4):
        super().__init__()
        self.wte = torch.nn.Embedding(V, D)
        self.wpe = torch.nn.Embedding(128, D)
        self.blocks = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(D, H, 4 * D, batch_first=True, norm_first=True, dropout=0.0)
            for _ in range(L)
        ])
        self.ln_f = torch.nn.LayerNorm(D)
        self.head = torch.nn.Linear(D, V, bias=False)
        self.head.weight = self.wte.weight
        for m in self.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
                torch.nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        h = self.wte(x) + self.wpe(torch.arange(x.size(1), device=x.device))
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln_f(h))


def measure_step_norms(label, eps=1e-8, q_init_step=1, dtype=torch.float32):
    torch.manual_seed(0)
    m = MiniGPT().cuda().to(dtype)
    opt = TritonPoincareSOAPOptimizer(
        m.parameters(), lr=1e-3, kron_freq=10, eps=eps, gamma=1e-4, weight_decay=1e-2, q_init_step=q_init_step
    )
    print(f"\n[1] Update norm anatomy: {label} (dtype={dtype})")
    for step in range(1, 12):
        x = torch.randint(0, 4096, (8, 64), device="cuda")
        y = torch.randint(0, 4096, (8, 64), device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x).view(-1, 4096), y.view(-1))
        loss.backward()
        prev = [p.detach().float().clone() for p in m.parameters() if p.ndim >= 2 and p.shape[0] <= 2048]
        opt.step()
        curr = [p.detach().float() for p in m.parameters() if p.ndim >= 2 and p.shape[0] <= 2048]
        rms_step = statistics.mean((c - p).norm().item() / (1e-3 * (c.numel() ** 0.5)) for c, p in zip(curr, prev))
        if step in (1, 2, 3, 5, 10, 11):
            print(f"  step {step:2d} | RMS(|dp|/lr) on SOAP mats = {rms_step:.4f} | loss={loss.item():.4f}")


def check_ref_vs_triton_parity(label, eps=1e-8, q_init_step=1, seeds=(0, 1, 2, 3, 4), steps=50):
    diffs, l_refs, l_tris = [], [], []
    for seed in seeds:
        torch.manual_seed(seed)
        base = MiniGPT().cuda().float()
        m_ref, m_tri = copy.deepcopy(base), copy.deepcopy(base)
        kw = dict(lr=1e-3, kron_freq=10, eps=eps, gamma=1e-4, weight_decay=1e-2, use_soap=True, use_grms=True)
        if q_init_step == 1:
            opt_ref = RefPoincareSOAPOptimizer(m_ref.parameters(), **kw)
        else:
            # Triton fallback implements exact Ref math with q_init_step support
            opt_ref = TritonPoincareSOAPOptimizer(m_ref.parameters(), **kw, q_init_step=q_init_step)
        opt_tri = TritonPoincareSOAPOptimizer(m_tri.parameters(), **kw, q_init_step=q_init_step)

        for step in range(steps):
            x = torch.randint(0, 4096, (8, 64), device="cuda")
            y = torch.randint(0, 4096, (8, 64), device="cuda")
            for m, opt, force_fb in ((m_ref, opt_ref, q_init_step > 1), (m_tri, opt_tri, False)):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(x).view(-1, 4096), y.view(-1))
                loss.backward()
                if force_fb:
                    with torch.no_grad():
                        for p in m.parameters():
                            if p.grad is None:
                                continue
                            st = opt.state[p]
                            if len(st) == 0:
                                st["step"] = 0
                                st["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float32)
                                st["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float32)
                                st["L_ema"] = st["R_ema"] = st["Q_L"] = st["Q_R"] = None
                                pi = p.detach().float()
                                st["scale_ref"] = torch.clamp(torch.nan_to_num(pi.pow(2).mean().sqrt(), nan=1e-2), min=1e-2)
                            st["step"] += 1
                            is_md = p.ndim >= 2
                            mm, nn = (p.shape[0], p.numel() // p.shape[0]) if is_md else (p.numel(), 1)
                            opt._step_fallback(p, p.grad, st, opt.param_groups[0], st["step"], is_md, mm, nn)
                else:
                    opt.step()

        with torch.no_grad():
            l_refs.append(F.cross_entropy(m_ref(x).view(-1, 4096), y.view(-1)).item())
            l_tris.append(F.cross_entropy(m_tri(x).view(-1, 4096), y.view(-1)).item())
        diffs.append(max((a - b).abs().max().item() for a, b in zip(m_ref.parameters(), m_tri.parameters())))

    print(
        f"  {label:<28} | max_p_diff mean={statistics.mean(diffs):.3e} max={max(diffs):.3e} "
        f"| loss_ref={statistics.mean(l_refs):.4f}±{statistics.stdev(l_refs):.4f} "
        f"loss_tri={statistics.mean(l_tris):.4f}±{statistics.stdev(l_tris):.4f}"
    )


def compare_convergence(dtype=torch.float32, seeds=(0, 1, 2, 3, 4), steps=200):
    configs = [
        ("orig (q=1, eps=1e-8)", dict(eps=1e-8, q_init_step=1)),
        ("eps=1e-6 (q=1)",       dict(eps=1e-6, q_init_step=1)),
        ("q_init=2 (eps=1e-8)",  dict(eps=1e-8, q_init_step=2)),
        ("q_init=10 (eps=1e-8)", dict(eps=1e-8, q_init_step=10)),
    ]
    print(f"\n[3] 200-step convergence & seed variance (dtype={dtype}, {len(seeds)} seeds)")
    eval_x = torch.randint(0, 4096, (32, 64), device="cuda")
    eval_y = torch.randint(0, 4096, (32, 64), device="cuda")
    for label, kw in configs:
        losses = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = MiniGPT().cuda().to(dtype)
            opt = TritonPoincareSOAPOptimizer(m.parameters(), lr=1e-3, kron_freq=10, gamma=1e-4, weight_decay=1e-2, **kw)
            for _ in range(steps):
                x = torch.randint(0, 4096, (8, 64), device="cuda")
                y = torch.randint(0, 4096, (8, 64), device="cuda")
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(m(x).view(-1, 4096), y.view(-1)).backward()
                opt.step()
            with torch.no_grad():
                losses.append(F.cross_entropy(m(eval_x).view(-1, 4096), eval_y.view(-1)).item())
        print(
            f"  {label:<24} | eval_loss = {statistics.mean(losses):.4f} ± {statistics.stdev(losses):.4f} "
            f"(min={min(losses):.4f}, max={max(losses):.4f})"
        )


if __name__ == "__main__":
    measure_step_norms("orig (q_init=1, eps=1e-8)", eps=1e-8, q_init_step=1)
    measure_step_norms("eps=1e-6 (q_init=1)",       eps=1e-6, q_init_step=1)
    measure_step_norms("q_init=2 (eps=1e-8)",       eps=1e-8, q_init_step=2)
    measure_step_norms("q_init=10 (eps=1e-8)",      eps=1e-8, q_init_step=10)

    print("\n[2] Ref vs Triton 5-seed parity (50 steps, fp32 + TF32):")
    check_ref_vs_triton_parity("orig (q=1, eps=1e-8)", eps=1e-8, q_init_step=1)
    check_ref_vs_triton_parity("eps=1e-6 (q=1)",       eps=1e-6, q_init_step=1)
    check_ref_vs_triton_parity("q_init=2 (eps=1e-8)",  eps=1e-8, q_init_step=2)
    check_ref_vs_triton_parity("q_init=10 (eps=1e-8)", eps=1e-8, q_init_step=10)

    compare_convergence(dtype=torch.float32)
    compare_convergence(dtype=torch.bfloat16)