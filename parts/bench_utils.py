# models/non_ml/benchmark_utils.py
from __future__ import annotations
import argparse
import math
import time
from typing import Any
from collections.abc import Callable
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


@torch.no_grad()
def adjusted_rand_index(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    _, yt = torch.unique(y_true, return_inverse=True)
    _, yp = torch.unique(y_pred, return_inverse=True)
    kt = int(yt.max().item()) + 1
    kp = int(yp.max().item()) + 1
    C = torch.bincount(yt * kp + yp, minlength=kt * kp).view(kt, kp).double()
    comb2 = lambda x: x * (x - 1.0) * 0.5
    sum_c = comb2(C).sum().item()
    sum_a = comb2(C.sum(dim=1)).sum().item()
    sum_b = comb2(C.sum(dim=0)).sum().item()
    tot = comb2(C.sum()).item()
    if tot <= 0.0:
        return 1.0
    expected = (sum_a * sum_b) / tot
    denom = 0.5 * (sum_a + sum_b) - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_c - expected) < 1e-12 else 0.0
    return float((sum_c - expected) / denom)


@torch.no_grad()
def normalized_mutual_info(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    _, yt = torch.unique(y_true, return_inverse=True)
    _, yp = torch.unique(y_pred, return_inverse=True)
    kt = int(yt.max().item()) + 1
    kp = int(yp.max().item()) + 1
    C = torch.bincount(yt * kp + yp, minlength=kt * kp).view(kt, kp).double()
    n = C.sum().clamp(min=1.0)
    p_ij = C / n
    p_i = p_ij.sum(dim=1, keepdim=True)
    p_j = p_ij.sum(dim=0, keepdim=True)
    nz = p_ij > 0
    mi = (p_ij[nz] * torch.log(p_ij[nz] / (p_i * p_j)[nz])).sum().item()
    h_t = -(p_i[p_i > 0] * torch.log(p_i[p_i > 0])).sum().item()
    h_p = -(p_j[p_j > 0] * torch.log(p_j[p_j > 0])).sum().item()
    denom = 0.5 * (h_t + h_p)
    return float(mi / denom) if denom > 1e-12 else 1.0



# =====================================================================
# CLI & Seed Helpers
# =====================================================================

def add_seed_args(parser: argparse.ArgumentParser, default_seed: int = 42, default_num_seeds: int = 1):
    parser.add_argument("--seed", type=int, default=default_seed, help="Base random seed")
    parser.add_argument("--num-seeds", type=int, default=default_num_seeds, help="Number of consecutive seeds starting at --seed")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Explicit list of seeds (overrides --seed/--num-seeds)")
    parser.add_argument("--err", choices=["std", "sem"], default="std", help="Error bar metric across seeds")


def resolve_seeds(args) -> list[int]:
    if getattr(args, "seeds", None):
        return list(args.seeds)
    return [args.seed + i for i in range(max(1, getattr(args, "num_seeds", 1)))]


def seed_desc(seeds: list[int], err_mode: str = "std") -> str:
    if len(seeds) == 1:
        return f"Seed: {seeds[0]}"
    return f"Seeds: {len(seeds)} {seeds} | Stats: mean±{err_mode}"


# =====================================================================
# CUDA Timing Helper
# =====================================================================

def timed_cuda(fn: Callable[[], Any], seed: int | None = None) -> tuple[Any, float]:
    """Optionally resets PyTorch RNG, synchronizes CUDA, executes fn(), and returns (output, elapsed_ms)."""
    if seed is not None:
        torch.manual_seed(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


# =====================================================================
# Statistical Aggregation & Table Formatting
# =====================================================================

def mean_err(vals: list[float], err_mode: str = "std") -> tuple[float, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    mean = float(t.mean().item())
    if len(vals) <= 1:
        return mean, 0.0
    std = float(t.std(unbiased=True).item())
    err = std / math.sqrt(len(vals)) if err_mode == "sem" else std
    return mean, err


def fmt_stat(
    vals: list[float],
    fmt: str = ".4f",
    err_mode: str = "std",
    mean_w: int = 0,
    err_w: int = 0,
    suffix: str = "",
) -> str:
    mean, err = mean_err(vals, err_mode)
    mean_s = f"{mean:{fmt}}"
    if mean_w > 0:
        mean_s = f"{mean_s:>{mean_w}}"
    if len(vals) <= 1:
        return f"{mean_s}{suffix}"
    err_fmt = fmt.lstrip("+- ")
    err_s = f"{err:{err_fmt}}"
    if err_w > 0:
        err_s = f"{err_s:>{err_w}}"
    return f"{mean_s} ± {err_s}{suffix}"


def fmt_k(
    vals: list[float],
    err_mode: str = "std",
    mean_w: int = 4,
    err_w: int = 4,
) -> str:
    if len(vals) <= 1:
        return f"{int(round(vals[0])):>{mean_w}d}"
    if all(v == vals[0] for v in vals):
        return f"{int(round(vals[0])):>{mean_w}d}" + " " * (3 + err_w)
    mean, err = mean_err(vals, err_mode)
    return f"{mean:>{mean_w}.1f} ± {err:>{err_w}.1f}"


def fmt_cos_match(cos_vals: list[float], ms_vals: list[float], err_mode: str = "std") -> str:
    c_mean, c_err = mean_err(cos_vals, err_mode)
    t_mean, _ = mean_err(ms_vals, err_mode)
    if len(cos_vals) <= 1:
        return f"{c_mean:+.3f} ({t_mean:4.2f}ms)"
    return f"{c_mean:+.3f} ± {c_err:.3f} ({t_mean:4.2f}ms)"


# =====================================================================
# Shared Clustering Evaluation Metrics
# =====================================================================
def hungarian_f1_and_rare_recall(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """
    Optimal 1-to-1 Hungarian matching from predicted clusters to ground-truth classes.
    Noise labels (y_pred < 0, e.g. from HDBSCAN) count as false negatives for recall/F1.
    Only classes actually present in y_true (true_counts > 0) contribute to MacroF1 and RareRec.
    """
    k_true = int(y_true.max()) + 1
    valid = y_pred >= 0
    if not valid.any():
        return 0.0, 0.0

    yp_valid = y_pred[valid]
    yt_valid = y_true[valid]
    uniq_p, yp_remap = np.unique(yp_valid, return_inverse=True)
    k_pred = len(uniq_p)

    cont = np.zeros((k_pred, k_true), dtype=np.int64)
    np.add.at(cont, (yp_remap, yt_valid), 1)
    row_ind, col_ind = linear_sum_assignment(-cont)

    true_counts = np.bincount(y_true, minlength=k_true)
    pred_counts = np.bincount(yp_remap, minlength=k_pred)

    f1s = np.zeros(k_true, dtype=np.float64)
    recalls = np.zeros(k_true, dtype=np.float64)
    for r, c in zip(row_ind, col_ind):
        if true_counts[c] == 0:
            continue
        tp = float(cont[r, c])
        fn = float(true_counts[c] - tp)
        fp = float(pred_counts[r] - tp)
        rec = tp / max(1.0, tp + fn)
        prec = tp / max(1.0, tp + fp)
        recalls[c] = rec
        f1s[c] = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    present = np.where(true_counts > 0)[0]
    if len(present) == 0:
        return 0.0, 0.0
    n_rare = max(1, len(present) // 4)
    rare_ids = present[np.argsort(true_counts[present])[:n_rare]]
    return float(f1s[present].mean()), float(recalls[rare_ids].mean())


@torch.no_grad()
def pairwise_seed_ari(preds: list[torch.Tensor | np.ndarray], device: torch.device) -> float | None:
    """Mean pairwise ARI across runs with different seeds (measures partition stability)."""
    if len(preds) <= 1:
        return None
    norm_preds: list[torch.Tensor] = []
    for p in preds:
        if isinstance(p, np.ndarray):
            p_np = p.astype(np.int64)
            noise_bucket = int(p_np.max()) + 1 if (p_np >= 0).any() else 0
            norm_preds.append(torch.tensor(np.where(p_np < 0, noise_bucket, p_np), device=device, dtype=torch.int64))
        else:
            norm_preds.append(p.to(device=device, dtype=torch.int64))

    total = 0.0
    pairs = 0
    for i in range(len(norm_preds)):
        for j in range(i + 1, len(norm_preds)):
            total += adjusted_rand_index(norm_preds[i], norm_preds[j])
            pairs += 1
    return total / max(1, pairs)

def score_clustering(
    y_true_t: torch.Tensor,
    y_true_np: np.ndarray,
    y_pred: torch.Tensor | np.ndarray,
) -> dict[str, float]:
    if isinstance(y_pred, np.ndarray):
        yp_np = y_pred.astype(np.int64)
        noise_bucket = int(yp_np.max()) + 1 if (yp_np >= 0).any() else 0
        yp_t = torch.tensor(np.where(yp_np < 0, noise_bucket, yp_np), device=y_true_t.device, dtype=torch.int64)
    else:
        yp_t = y_pred.to(torch.int64)
        yp_np = yp_t.detach().cpu().numpy()

    k_found = int(len(np.unique(yp_np[yp_np >= 0])))
    ari = float(adjusted_rand_index(y_true_t, yp_t))
    nmi = float(normalized_mutual_info(y_true_t, yp_t))
    macro_f1, rare_rec = hungarian_f1_and_rare_recall(y_true_np, yp_np)
    return {
        "k_found": k_found,
        "ari": ari,
        "nmi": nmi,
        "macro_f1": macro_f1,
        "rare_rec": rare_rec,
    }