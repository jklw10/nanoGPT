
import glob
import math
import os
import pickle
import queue
import threading

import random
import numpy as np
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

import ast
#surely a file with this name hasn't been done before.

#everything here is probably a candidate to be made into a kernel.

def scale(n_embd, step, start_perc, max):
    return math.ceil(n_embd * min(start_perc+ (1.0-start_perc)*(step/max),1.0 ))

def funnyMulti(x, y):
    return torch.sign(x) * torch.sqrt(torch.abs(x * y) + 1e-10)

def unfunnyMulti(x, y):
    return torch.sign(x) * torch.abs((x ** 2) / (y + 1e-10))

@torch.compile(backend='inductor', mode='max-autotune')
def compute_criticality_loss(model: nn.Module, lambda_crit: float = 1.0):
    total_crit_loss = 0.0
    
    for module in model.modules():
        if isinstance(module, nn.Linear):
            weight = module.weight
            if weight.dim() < 2:
                continue

            fan_in = weight.shape[1]
            
            # The target variance Kaiming He initialization
            # change based on activation function.
            target_variance = 2.0 / fan_in

            actual_variance = torch.var(weight)

            variance_loss = (actual_variance - target_variance) ** 2
            total_crit_loss += variance_loss

    return lambda_crit * total_crit_loss

def dimnumel(x: torch.tensor, dim):
    if not dim or x.ndim == 1: 
        return x.nelement()
    else:
        if isinstance(dim, int):
            return x.size(dim)
        else:
            return math.prod([x.shape[d] for d in dim])

def printReal(definer, cont, id):
    if  cont is None or \
        id >= len(cont) or \
        cont[id] is None:
        return
    print(f"{definer}{cont[id]:.4f}, ",end="")
    
def concordance_correlation_loss(x, y):
    x=x.float()
    y=y.float()
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-6)
    y = y / (y.norm(dim=-1, keepdim=True) + 1e-6)

    mean_x = x.mean(dim=-1, keepdim=True)
    mean_y = y.mean(dim=-1, keepdim=True)
    
    var_x = x.var(dim=-1, keepdim=True)
    var_y = y.var(dim=-1, keepdim=True)
    
    xm = x - mean_x
    ym = y - mean_y
    cov = (xm * ym).mean(dim=-1, keepdim=True)
    
    numerator = 2 * cov
    denominator = var_x + var_y + (mean_x - mean_y)**2 + 1e-8
    
    ccc = numerator / denominator
    
    return 1.0 - ccc#.mean()

@torch.compile(backend='inductor', mode='max-autotune')
def range_norm(x: torch.tensor, dim = -1, scale = None):  
    if scale is None: #batchsize independent
        numel_in_dim = dimnumel(x,dim)
        scale = 1 + 2 / numel_in_dim 
    w_avg = x.mean(dim=dim, keepdim=True)
    w_max = x.amax(dim=dim, keepdim=True)
    w_min = x.amin(dim=dim, keepdim=True)
    w_range = torch.abs(w_max - w_min + 1e-10)
    return ((x - w_avg) / w_range) * scale

@torch.compile(backend='inductor', mode='max-autotune')
def apply_on_dim(x: torch.Tensor, func, dim, keepdim=True, **kwargs):
    if isinstance(dim, int):
        dims_to_reduce = (dim,)
    else:
        dims_to_reduce = tuple(dim)
    
    actual_dims = tuple(d % x.dim() for d in dims_to_reduce)

    all_dims = list(range(x.dim()))
    kept_dims = [d for d in all_dims if d not in actual_dims]
    
    x_reordered = x.permute(*kept_dims, *actual_dims)
    
    kept_shape = [x.shape[d] for d in kept_dims]
    x_flattened = x_reordered.reshape(*kept_shape, -1)

    result_flat = func(x_flattened, dim=-1, **kwargs)

    if not keepdim:
        return result_flat

    broadcast_shape = list(x.shape)
    for d in actual_dims:
        broadcast_shape[d] = 1
    
    result_flat_kept = func(x_flattened, dim=-1, keepdim=keepdim, **kwargs)

    return result_flat_kept.reshape(broadcast_shape)

@torch.compile(backend='inductor', mode='max-autotune')
def soft_range_clip_norm(x: torch.tensor, dim = -1, perc = 0.01, scale = None):  
    if scale is None: #batchsize independent
        numel_in_dim = dimnumel(x,dim)
        scale = 1 + 2 / numel_in_dim 
    #xr = x.reshape(B, -1)
    #val_lower = torch.quantile(xr, perc, interpolation="lower",  dim=1, keepdim=True).reshape(B,1,1)
    #val_upper = torch.quantile(xr, perc, interpolation="higher", dim=1, keepdim=True).reshape(B,1,1)
    
    val_lower = apply_on_dim(x, torch.quantile, dim, keepdim=True, q=perc, interpolation="lower")
    val_upper = apply_on_dim(x, torch.quantile, dim, keepdim=True, q=1-perc, interpolation="higher")
    x_clipped = torch.clamp(x, min=val_lower, max=val_upper)
    x_softclip = x_clipped + F.tanh(x-x_clipped)
    
    w_avg = x_softclip.mean(dim=dim, keepdim=True)
    w_max = x_softclip.amax(dim=dim, keepdim=True)
    w_min = x_softclip.amin(dim=dim, keepdim=True)
    w_range = torch.abs(w_max - w_min + 1e-10)
    return ((x_softclip - w_avg) / w_range) * scale

@torch.compile(backend='inductor', mode='max-autotune')
def soft_sigma_clip_norm(x: torch.tensor, dim=-1, sigma=2.5, scale=None):
    if scale is None:
        numel = dimnumel(x, dim)
        scale = 1 + 2 / numel

    mean = x.mean(dim=dim, keepdim=True)
    std = x.std(dim=dim, keepdim=True)
    
    val_upper = mean + sigma * std
    val_lower = mean - sigma * std
    
    x_clipped = torch.clamp(x, min=val_lower, max=val_upper)
    x_softclip = x_clipped + torch.tanh(x - x_clipped)
    
    # 4. Range Norm on the "Cleaned" data
    # Note: We can cheat here. We KNOW the approximate range is 2*sigma*std
    # But calculating exact min/max of softclip is safer for non-normal dists
    w_avg = x_softclip.mean(dim=dim, keepdim=True)
    w_range = x_softclip.amax(dim=dim, keepdim=True) - x_softclip.amin(dim=dim, keepdim=True)
    
    return ((x_softclip - w_avg) / (w_range + 1e-10)) * scale

@torch.compile(backend='inductor', mode='max-autotune')
def minmaxnorm(x, dim = -1, epsilon= 1e-10):
    xmin = x.amin(dim=dim, keepdim=True)
    xmax = x.amax(dim=dim, keepdim=True) 
    return (x - xmin) / ( xmax - xmin + epsilon)


@torch.compile(backend='inductor', mode='max-autotune')
def softclipnorm(x: torch.tensor, dim = -1, perc = 0.01):
    B, T, D = x.shape
    xr = x.reshape(B, -1)
    val_lower = torch.quantile(xr, perc, interpolation="lower",  dim=1, keepdim=True).reshape(B,1,1)
    val_upper = torch.quantile(xr, perc, interpolation="higher", dim=1, keepdim=True).reshape(B,1,1)

    x_clipped = torch.clamp(x, min=val_lower, max=val_upper)
    x_softclip = x_clipped + F.tanh(x-x_clipped)
    
    x_min_robust = x_softclip.amin(dim=dim, keepdim=True)
    x_max_robust = x_softclip.amax(dim=dim, keepdim=True)
    x_range_robust = x_max_robust - x_min_robust + 1e-10

    # Detach the scaling factors to not affect their own gradients
    return (x_softclip - x_min_robust) / x_range_robust

def sin_leakyrelu(x):
     base = F.leaky_relu(x)
     sine_mod = F.relu(torch.sign(x)) * torch.sin(1.25 * x)
     return base + sine_mod


def oozing_floor(x):
     base = F.leaky_relu(x)
     oozing_floor = F.relu(torch.sign(x)) * torch.floor(1.25 * x)
     return base + oozing_floor

def sin_gelu_leaky(x, leaky=0.01):
     base = F.gelu(x)
     sine_mod = torch.where(x >= 0, torch.sin(1.25 * x), x * leaky)
     return base + sine_mod

def sin_gelu(x):
     base = F.gelu(x)
     sine_mod = torch.relu(torch.sign(x)) * torch.sin(1.25 * x)
     return base + sine_mod

def sin_gelu_sinleak(x, leaky=0.01):
     base = F.gelu(x)
     lh = F.leaky_relu(torch.sign(x),negative_slope=leaky)
     sine_mod = lh * torch.sin(1.25 * x)
     return base + sine_mod

def sin_relu(x, ratio = 1.25):
     base = F.relu(x)
     sine_mod = F.relu(torch.sign(x)) * torch.sin(ratio * x)
     return base + sine_mod

def leaky_sin_relu_power(x, ratio = 0.9999, power=1.0, pow_max=2.5):
     base = F.leaky_relu(x)
     base_relu = F.relu(x)+1e-5
     #ratio = ratio / (power * (pow_max ** (power - 1)))
     sine_mod = F.relu(torch.sign(x)) * ratio * torch.sin(base_relu**power)
     return base + sine_mod

def modified_sin_gelu_leaky(x, leaky=0.01):
     sqpi = torch.sqrt(torch.ones_like(x)*2/torch.pi)
     base = 0.5 * x * (1 + F.tanh(sqpi * (x + 0.044715 * x**3)))
     sine_mod = torch.where(x >= 0, torch.sin(1.25 * x), x * leaky)
     return base + sine_mod

def softsign(x):
    return x / (1 + abs(x))

def leakytanh(x):
    return torch.tanh(x)+x*0.1

def snake(x):
    return torch.sin(x)*0.99 +x

def sneak(x):
    return x - torch.sin(x)*0.99


# _/
#/
def untanh(x, slope):
    return x - torch.tanh(x)*slope
#    _
#  _/
#_/
def buntanh(x, slope, bound):
    return torch.tanh(x - torch.tanh(x)*slope)*bound

def unsoftsign(x): 
    return x - (x / (1 + abs(x)))*0.99

def unsoftishsign(x): 
    return x - (x / (1 + x*x))*0.99

def sinkhorn_knopp(log_alpha,iter=5,dim=None):
    if dim is None:
        dim = [-1, -2]
    device = log_alpha.device
    d1, d2 = dim
    u = torch.zeros(log_alpha.shape[:d1] + (1,), device=device) # (batch, M, 1)
    v = torch.zeros(log_alpha.shape[:d2] + (1, log_alpha.shape[d1]), device=device) # (batch, 1, N)
    for _ in range(iter):
        u = -torch.logsumexp(log_alpha + v, dim=d1, keepdim=True)
        v = -torch.logsumexp(log_alpha + u, dim=d2, keepdim=True)
    return torch.exp(log_alpha + u + v)

def softsoftplus(x):
    return  torch.log1p(torch.exp(x)) / (2 + torch.abs(x))
def log_softplus(x):
    return torch.log1p(F.softplus(x))
def root_softplus(x):
    return torch.sqrt(F.softplus(x) + 1e-6)

class Puntan(nn.Module):
    def __init__(self, n_embd, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = nn.Parameter(torch.ones(n_embd))
        #torch.nn.init.uniform_(self.alpha,0,1.0)
    def forward(self, x):
        return x - torch.tanh(x)*self.alpha

class Psinrelu(nn.Module):
    def __init__(self, n_embd, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = nn.Parameter(torch.ones(n_embd))
        self.pow = nn.Parameter(torch.ones(n_embd))
        #torch.nn.init.uniform_(self.alpha,0,1.0)
    def forward(self, x):
        slope = torch.sigmoid(self.alpha)*0.99999
        
        power = torch.sigmoid(self.pow)*2+0.5

        return leaky_sin_relu_power(x,slope,power, 2.5)

class Univfun(nn.Module):
    def __init__(self, n_embd, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.xy = nn.Linear(n_embd, n_embd * 2) 
    def forward(self, x):
        x_proj, y_proj = self.xy(x).chunk(2, dim=-1)
        x_proj = torch.clamp(x_proj, max=70.0) 
        y_proj = torch.clamp(y_proj, min=1e-8) 
        return torch.exp(x_proj) - torch.log(y_proj)

def noised_input(input, grad, scale1=0.0,scale2=0.0):
    state_mag = input.abs().sum(dim=[-2,-1], keepdim=True) 
    noise1 = torch.randn_like(input) * grad.std()
    noise2 = torch.randn_like(input) / (1.0 + state_mag)
    return input + noise1*scale1 + noise2*scale2
phi = 1.61803398875
class RatchetRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.relu(x)
        #return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        active_mask = (x > 0).float()
        dead_mask = (x <= 0).float()
        
        scale_out = 0.01 
        scale_in = 0.001
        #hmm yes i wouldn't make an extremely cursed "derivative"
        trapdoor_scale = torch.where(grad_output < 0, scale_out, scale_in)
        
        final_grad = grad_output * (active_mask + dead_mask * trapdoor_scale)
        
        return final_grad

#lovingly named
class DeadRatRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0) 
    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        
        grad_input = grad_output.clone()
        
        dead_mask = (x <= 0)
        
        if dead_mask.any():
            dead_grads = grad_output[dead_mask]
            revival_scale = 0.1 
            suppression_scale = 0.001
            scale = torch.where(dead_grads < 0, revival_scale, suppression_scale)
            
            grad_input[dead_mask] *= scale
            
        return grad_input
    
def dead_rat_relu(x):
     return DeadRatRelu.apply(x)


def gumbell_noise(logits,scale):
    eps = 1e-8
    return logits - scale*torch.log(-torch.log(torch.rand_like(logits) + eps) + eps)
        
class SyntheticReluGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.relu(x)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        #ns = F.softplus(-(x))
        surrogate_grad = F.sigmoid(x)
        grad_x = g * surrogate_grad
        return grad_x

def rat_relu(x):
     return RatchetRelu.apply(x)
def synthrelu(x):
     return SyntheticReluGrad.apply(x)

def idk_loss(ce_loss, logits, targets, idk_token_id, idk_weight=0.1):
    log_probs = F.log_softmax(logits, dim=-1)

    correct_token_log_probs = torch.gather(log_probs, -1, targets.unsqueeze(-1)).squeeze(-1)
    
    correct_token_probs = torch.exp(correct_token_log_probs)
    
    idk_token_log_probs = log_probs[..., idk_token_id]

    incorrectness = 1.0 - correct_token_probs

    idk_encouragement = -idk_token_log_probs * incorrectness

    with torch.no_grad():
        is_correct = (torch.argmax(logits, dim=-1) == targets)
    idk_encouragement[is_correct] = 0.0

    if torch.isnan(idk_encouragement).any():
        return ce_loss
    
    return ce_loss + idk_weight * idk_encouragement.mean()

def check_nan(tensor, name):
    if torch.isnan(tensor).any():
        print(f"!!! NaN detected in tensor: {name} !!!")

def create_memory_causal_mask(memory_length, incoming_length):
    # Create a mask that allows attending to memory tokens and implements
    # causal attention for the incoming tokens
    total_length = memory_length + incoming_length
    mask = torch.zeros((incoming_length, total_length), dtype=torch.bool)
    
    # Allow attending to all memory tokens
    mask[:, :memory_length] = True
    
    # For incoming tokens, implement causal masking
    for i in range(incoming_length):
        mask[i, memory_length:memory_length+i+1] = True
    
    # Convert to attention mask format (False where attention is allowed)
    return ~mask
def create_memory_causal_mask4(memory_length, incoming_length):
    total_length = memory_length + incoming_length
    mask = torch.zeros((total_length,incoming_length))
    mask[incoming_length:,:] = torch.triu(
        torch.ones((incoming_length, incoming_length), dtype=torch.float) * float('-inf'),
        diagonal=1
        )
    return mask

def create_memory_causal_mask2(memory_length, incoming_length):
    total_length = memory_length + incoming_length
    mask = torch.zeros((total_length,total_length))
    mask[incoming_length:,incoming_length:] = torch.triu(
        torch.ones((incoming_length, incoming_length), dtype=torch.float) * float('-inf'),
        diagonal=1
        )
    #mask[incoming_length:,:incoming_length] = torch.triu(
    #    torch.ones((incoming_length, incoming_length), dtype=torch.float) * float('-inf'),
    #    diagonal=1
    #    )
    return mask

def lambda_init_fn(depth):
    return 0.8 - 0.6 * math.exp(-0.3 * depth)

@torch.compile(backend='inductor', mode='max-autotune')
def parallel_quaternion_scan_log_n(q_in: torch.Tensor) -> torch.Tensor:
    original_shape = q_in.shape
    if q_in.dim() == 2:
        q_in = q_in.unsqueeze(0).unsqueeze(2)

    B, T, C, _ = q_in.shape
    device = q_in.device

    next_pow_of_2 = 2**math.ceil(math.log2(T))
    
    if T == next_pow_of_2:
        x = q_in
    else:
        padding_size = next_pow_of_2 - T
        identity_padding = torch.zeros(B, padding_size, C, 4, device=device, dtype=q_in.dtype)
        identity_padding[..., 0] = 1.0
        x = torch.cat([q_in, identity_padding], dim=1)

    padded_q_original = x.clone()
    
    num_levels = int(math.log2(x.shape[1]))

    # --- 2. Up-Sweep (Reduction) Phase ---
    for d in range(num_levels):
        stride = 2**d
        source_up = x[:, :x.shape[1]-stride, :, :]
        target_up = x[:, stride:, :, :]
        res = quaternion_multiply(source_up, target_up)
        mask_indices = torch.arange(2*stride - 1, x.shape[1], 2*stride, device=device)
        x[:, mask_indices] = res[:, mask_indices - stride]

    # --- 3. Down-Sweep (Scan) Phase ---
    x[:, -1, :, :] = 0.0
    x[:, -1, :, 0] = 1.0

    for d in range(num_levels - 1, -1, -1):
        stride = 2**d
        
        mask_indices = torch.arange(stride - 1, x.shape[1] - stride, 2*stride, device=device)
        
        left_val = x[:, mask_indices]
        right_val = x[:, mask_indices + stride]
        
        res = quaternion_multiply(right_val, left_val)#it just makes sense
        
        x[:, mask_indices + stride] = res
        x[:, mask_indices] = right_val

    # --- 4. Final Conversion to Inclusive Scan ---
    inclusive_scan_padded = quaternion_multiply(x, padded_q_original)
    
    final_result = inclusive_scan_padded[:, :T, ...].reshape(original_shape)
    
    return final_result

@torch.compile(backend='inductor', mode='max-autotune')
def quatnorm(x):
    b,t,c = x.size()
    x = x.view(b, t, c//4, 4)
    x = x /  torch.norm(x, p=2, dim=-1, keepdim=True)
    return x.view(b, t, c)

#@torch.compile(backend='inductor', mode='max-autotune')
def pscan(x_in: torch.Tensor, func: nn.Module, ident: torch.Tensor) -> torch.Tensor:
    original_shape = x_in.shape
    B, T, C = original_shape
    device = x_in.device
    dtype = x_in.dtype

    # --- 1. Padding ---
    next_pow_of_2 = 2**math.ceil(math.log2(T))
    if T == next_pow_of_2:
        x = x_in
    else:
        padding_size = next_pow_of_2 - T
        identity_padding = ident.expand(B, padding_size, C)
        x = torch.cat([x_in, identity_padding], dim=1)

    a = x.clone()
    num_items = a.shape[1]
    num_levels = int(math.log2(num_items))

    # --- 2. Up-Sweep (Reduction Phase) ---
    for d in range(num_levels):
        stride = 2**d
        indices = torch.arange(2*stride - 1, num_items, 2*stride, device=device)

        # Use index_select (functional) instead of direct indexing for clarity
        left_operands = torch.index_select(a, 1, indices - stride)
        right_operands = torch.index_select(a, 1, indices)
        
        batch_indices = torch.arange(B, device=device).unsqueeze(1)
        a = torch.index_put(a, (batch_indices, indices), func(left_operands, right_operands))

    # --- 3. Down-Sweep (Scan Phase) ---
    a = torch.cat([a[:, :-1, :], ident.expand(B, 1, C)], dim=1)

    for d in range(num_levels - 1, -1, -1):
        stride = 2**d
        indices = torch.arange(2*stride - 1, num_items, 2*stride, device=device)
        batch_indices = torch.arange(B, device=device).unsqueeze(1)

        # Select the values we need *before* any modification
        left_val = torch.index_select(a, 1, indices - stride)
        right_val = torch.index_select(a, 1, indices)

        a = torch.index_put(a, (batch_indices, indices - stride), right_val)
        a = torch.index_put(a, (batch_indices, indices), func(right_val, left_val))

    inclusive_scan_padded = func(a, x)
    final_result = inclusive_scan_padded[:, :T, :].reshape(original_shape)
    
    return final_result

@torch.compile(backend='inductor', mode='max-autotune')
def pscan2(x_in: torch.Tensor, func: nn.Module, ident: torch.Tensor) -> torch.Tensor:
    """
    A compile-friendly implementation of Blelloch scan.
    Avoids index_select/index_put in favor of reshape/view logic which fuses better.
    """
    B, T, C = x_in.shape
    
    next_pow_of_2 = 2**math.ceil(math.log2(T))
    if T != next_pow_of_2:
        padding_size = next_pow_of_2 - T
        # Expanding ident is cheap (metadata only)
        identity_padding = ident.expand(B, padding_size, C)
        x = torch.cat([x_in, identity_padding], dim=1)
    else:
        x = x_in

    tree = [x]
    
    depth = int(math.log2(next_pow_of_2))
    
    for _ in range(depth):
        current = tree[-1]
        L = current.shape[1]
        
        reshaped = current.view(B, L // 2, 2, C)
        
        left = reshaped[:, :, 0]
        right = reshaped[:, :, 1]
        
        merged = func(left, right)
        tree.append(merged)

    acc = ident.view(1, 1, C).expand(B, 1, C)
    for i in range(depth - 1, -1, -1):
        current_level_vals = tree[i]
        
        reshaped_vals = current_level_vals.view(B, -1, 2, C)
        left_vals = reshaped_vals[:, :, 0] 
        right_acc = func(acc, left_vals)
        
        acc = torch.stack([acc, right_acc], dim=2).flatten(1, 2)

    final_res = func(acc, x)
    
    return final_res[:, :T]

@torch.compile(backend='inductor', mode='max-autotune')
def pscan_naive(x: torch.Tensor, func: nn.Module, ident: torch.tensor) -> torch.Tensor:
    T = x.shape[1]
    cumulative_prod = torch.empty_like(x)
    if T == 0:
        return cumulative_prod
        
    cumulative_prod[:, 0, :] = x[:, 0, :]

    for i in range(1, T):
        cumulative_prod[:, i, :] = func(cumulative_prod[:, i-1, :], x[:, i, :])
    
    return cumulative_prod

@torch.compile(backend='inductor', mode='max-autotune')
def quaternion_inverse(q: torch.Tensor) -> torch.Tensor:
    q_conj = q * torch.tensor([1., -1., -1., -1.], device=q.device, dtype=q.dtype)
    q_norm_sq = torch.sum(q * q, dim=-1, keepdim=True)
    return q_conj / (q_norm_sq + 1e-8)

@torch.compile(backend='inductor', mode='max-autotune')
def lerp(q1, q2, t):
    return (1.0 - t) * q1 + t * q2

@torch.compile(backend='inductor', mode='max-autotune')
def qlerp(q, qident, t):
    "lerp, but a little safer for quaternions"
    dot = torch.sum(qident * q, dim=-1, keepdim=True)
    q = q * ((dot > 0.0).float()*2.0 - 1.0 )
    return lerp(q, qident, t)

@torch.compile(backend='inductor', mode='max-autotune')
def qmlerp(q, qident, s):
    """lerp for sequential quaternion rotations, using previous as a tie breaker, a pseudo momentum, actual momentum is also an interesting idea """
    B, T, C, Q = q.size()
    q_prev = torch.cat([
        qident.expand(B, 1, C, Q), 
        q[:, :-1]
    ], dim=1)
    dot_product = torch.sum(q_prev * q, dim=-1, keepdim=True)
    sign = torch.where(dot_product < 0.0, -1.0, 1.0)
    q=q*sign
    return  (1.0 - s) * qident + s * q

@torch.compile(backend='inductor', mode='max-autotune')
def maprotgate(q: torch.Tensor) -> torch.Tensor:
    B, T, C, Q = q.size() 
    rot = q[..., 1:]
    s = torch.sigmoid(q[..., 0].view(B, T, C, 1))

    return exponential_map(rot*s) 


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, freqs_cis: torch.Tensor):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    if freqs_cis.dim() == 2:
        freqs_cis = freqs_cis.unsqueeze(0) # [1, T, C/2]
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    return xq_out.type_as(xq)

@torch.compile(backend='inductor', mode='max-autotune')
def exponential_map(rot: torch.Tensor, epsilon=1e-8) -> torch.Tensor:
    
    angle = torch.norm(rot, p=2, dim=-1, keepdim=True)
    
    axis = rot / (angle + epsilon)
    
    half_angle = angle / 2
    q_w = torch.cos(half_angle)
    
    q_xyz = axis * torch.sin(half_angle)
    
    return torch.cat([q_w, q_xyz], dim=-1)

@torch.compile(backend='inductor', mode='max-autotune')
def slerp(q1, q2, t, epsilon=1e-7):
    dot = torch.sum(q1 * q2, dim=-1, keepdim=True)

    q2_corr = q2 * ((dot > 0.0).float() * 2.0 - 1.0)

    dot = torch.abs(dot)
    angle = torch.acos(torch.clamp(dot, -1.0, 1.0))
    
    sin_angle = torch.sin(angle)
    
    c1 = torch.sin((1.0 - t) * angle) / (sin_angle + epsilon)
    c2 = torch.sin(t * angle) / (sin_angle + epsilon)
    
    q_slerp = c1 * q1 + c2 * q2_corr
    
    q_lerp = (1.0 - t) * q1 + t * q2_corr
    
    is_close = dot > 0.9995 
    return torch.where(is_close, q_lerp, q_slerp)

@torch.compile(backend='inductor', mode='max-autotune')
def scan_quaternion_multiply_window(
    q: torch.Tensor, 
    window_size: int
) -> torch.Tensor:
    B, T, H, _ = q.shape
    if not (isinstance(window_size, int) and window_size > 0):
        raise ValueError("window_size must be a positive integer.")
    
    if window_size == 1:
        return q.clone()

    cum_prod = parallel_quaternion_scan_log_n(q.clone()) 

    if window_size >= T:
        return cum_prod

    identity_q = torch.tensor([1., 0., 0., 0.], device=q.device, dtype=q.dtype)
    identity_q = identity_q.view(1, 1, 1, 4).expand(B, 1, H, 4)
    
    p_t_minus_k = torch.cat(
        (identity_q, cum_prod[:, :T - window_size, :, :]), 
        dim=1 # Concatenate along the time dimension
    )
    
    inv_p_t_minus_k = quaternion_inverse(p_t_minus_k)
    
    p_t = cum_prod[:, window_size - 1:, :, :]
    
    sliding_results = quaternion_multiply(inv_p_t_minus_k, p_t)
    
    initial_results = cum_prod[:, :window_size - 1, :, :]
    
    final_result = torch.cat((initial_results, sliding_results), dim=1)
    
    return final_result

def naive_scan_quaternion_multiply_window(
    q: torch.Tensor, 
    window_size: int
) -> torch.Tensor:
    """
    Ground truth to check against if touching the window scan
    """
    B, T, H, _ = q.shape
    outputs = []
    for t in range(T):
        start_idx = max(0, t - window_size + 1)
        window_q = q[:, start_idx : t + 1, :, :]
        current_product = window_q[:, 0, :, :]
        for i in range(1, window_q.shape[1]):
            next_q = window_q[:, i, :, :]
            current_product = quaternion_multiply(current_product, next_q)
        outputs.append(current_product)
    return torch.stack(outputs, dim=1)

@torch.compile(backend='inductor', mode='max-autotune')
def parallel_quaternion_scan_naive(q: torch.Tensor) -> torch.Tensor:
    T = q.shape[1]
    cumulative_prod = torch.empty_like(q)
    if T == 0:
        return cumulative_prod
        
    cumulative_prod[:, 0, :, :] = q[:, 0, :, :]

    for i in range(1, T):
        cumulative_prod[:, i, :, :] = quaternion_multiply(cumulative_prod[:, i-1, :, :], q[:, i, :, :])
    
    return cumulative_prod

@torch.compile(backend='inductor', mode='max-autotune')
def qcumprod(q: torch.Tensor) -> torch.Tensor:
    T = q.shape[1]
    cumulative_prod = torch.empty_like(q[:, 0, :, :].view(1,1,1,4))
    if T == 0:
        return cumulative_prod
        
    cumulative_prod[:, 0, :, :] = q[:, 0, :, :]

    for i in range(1, T):
        cumulative_prod = quaternion_multiply(cumulative_prod, q[:, i, :, :])
    
    return cumulative_prod

@torch.compile(backend='inductor', mode='max-autotune')
def qumgate(q: torch.Tensor) -> torch.Tensor:
    T = q.shape[1]
    scan = parallel_quaternion_scan_log_n(q)
    output = torch.empty_like(q)

    #the nth token would be multiplied with all the previous tokens,
    #those multiply results are now the gates for the next cumulative product, up to the nth token.
    #and so for each token i need cumulative product up to that token, not quite  O(N) is that o log n ?
    #and this would still be causal because even though for N token, the gate for N-X is non causal, that gate only knows up to Nth token.


    for x in range( T):
        gates = torch.empty_like(q[:, :x, :, :])
        for y in range(x):
            gates[:, y, :, :] = maprotgate(quaternion_multiply(scan[:, y, :, :] ,scan[:, x, :, :]))
        gates = quaternion_multiply(gates, q[:, :x, :, :])
        output[:, x, :, :] = qcumprod(gates[:, :x, :, :])

    
    return output

@torch.compile(backend='inductor', mode='max-autotune')
def one_hot_to_bitfield(one_hot_tensor):
  indices = torch.argmax(one_hot_tensor, dim=-1)
  return 1 << indices
@torch.compile(backend='inductor', mode='max-autotune')
def bitfield_to_one_hot(bitfield_tensor, num_classes):
  indices = torch.log2(bitfield_tensor.float()).long()
  return F.one_hot(indices, num_classes=num_classes)

@torch.compile(backend='inductor', mode='max-autotune')
def k_hot_to_bitfield(k_hot_tensor):
  num_classes = k_hot_tensor.shape[-1]
  device = k_hot_tensor.device
  powers_of_2 = 2 ** torch.arange(num_classes, device=device, dtype=torch.long)
  bitfields = torch.sum(k_hot_tensor.long() * powers_of_2, dim=-1)
  return bitfields

@torch.compile(backend='inductor', mode='max-autotune')
def bitfield_to_k_hot(bitfield_tensor, num_classes):
  device = bitfield_tensor.device
  powers_of_2 = 2 ** torch.arange(num_classes, device=device, dtype=torch.long)
  k_hot = bitfield_tensor.unsqueeze(-1).bitwise_and(powers_of_2).ne(0).long()
  return k_hot

@torch.compile(backend='inductor', mode='max-autotune')
def quaternion_multiply(q, p):
    # q and p are tensors of shape [..., 4]
    # Ensure they are contiguous, which is good practice anyway
    q = q.contiguous()
    p = p.contiguous()

    # Extract components
    w1, x1, y1, z1 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    w2, x2, y2, z2 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    
    # Calculate the product components directly
    # This is the "Hamilton product"
    w_new = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x_new = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y_new = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z_new = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack([w_new, x_new, y_new, z_new], dim=-1)

@torch.compile(backend='inductor', mode='max-autotune')
def zca_newton_schulz(G, epsilon=1e-5, steps=5, power_iters=10):
    if G.ndim < 2:
        return G
    G = G - G.mean(dim=0, keepdim=True)
    n, d = G.shape
    device, dtype = G.device, G.dtype
    
    # Compute covariance matrix with regularization
    Cov = (1/n) * torch.matmul(G.T, G) + epsilon * torch.eye(d, device=device, dtype=dtype)
    
    # Estimate spectral norm using power iteration
    v = torch.randn(d, 1, device=device, dtype=dtype)
    for _ in range(power_iters):
        u = torch.matmul(Cov, v)
        u = u / u.norm()
        v = torch.matmul(Cov.T, u)
        v = v / v.norm()
    s = torch.matmul(u.T, torch.matmul(Cov, v))#.squeeze()
    
    # Scale Cov to ensure convergence
    B = Cov / s
    Y = torch.eye(d, device=device, dtype=dtype)
    
    # Newton-Schulz iterations for inverse square root of B
    for _ in range(steps):
        Y = 0.5 * torch.matmul(Y, 3 * torch.eye(d, device=device, dtype=dtype) - torch.matmul(Y, torch.matmul(B, Y)))
    
    # Rescale to get Cov^{-1/2}
    W = Y / (s ** 0.5)
    
    return torch.matmul(G, W)
@torch.compile(backend='inductor', mode='max-autotune')
def NS_inverse_update(A_reg, V_old, steps=2):
    """
    Refines the matrix inverse of A_reg using warm-started Newton-Schulz iterations.
    Fuses perfectly under torch.compile to execute directly on Tensor Cores.
    """
    V = V_old
    I = torch.eye(A_reg.size(0), device=A_reg.device, dtype=A_reg.dtype)
    for _ in range(steps):
        # Quadratic Newton-Schulz iteration: V <- V * (2*I - A_reg * V)
        V = torch.matmul(V, 2 * I - torch.matmul(A_reg, V))
    return V

@torch.compile(backend='inductor', mode='max-autotune')
def safe_NS_inverse_update(A_reg, V_old, steps=3, power_iters=3):
    device, dtype = A_reg.device, A_reg.dtype
    d = A_reg.size(0)
    I = torch.eye(d, device=device, dtype=dtype)
    v = torch.ones(d, 1, device=device, dtype=dtype)
    for _ in range(power_iters):
        v = torch.matmul(A_reg, v)
        v = v / (v.norm() + 1e-15)
    s = torch.matmul(v.T, torch.matmul(A_reg, v)).squeeze()
    v_r = torch.ones(d, 1, device=device, dtype=dtype)
    for _ in range(power_iters):
        v_r = v_r - torch.matmul(A_reg, torch.matmul(V_old, v_r))
        v_r = v_r / (v_r.norm() + 1e-15)
    
    rho_R = (v_r - torch.matmul(A_reg, torch.matmul(V_old, v_r))).norm().squeeze()
    
    is_safe = (rho_R < 0.95) & (~torch.isnan(rho_R)) & (~torch.isinf(rho_R))
    V0_fallback = I / (s + 1e-15)
    V = torch.where(is_safe, V_old, V0_fallback)
    for _ in range(steps):
        V = torch.matmul(V, 2 * I - torch.matmul(A_reg, V))
    return V

def whiten_3d_global(x, **kwargs):
    original_shape = x.shape
    batch_size, seq_len, embed_dim = original_shape
    
    x_reshaped = x.reshape(batch_size * seq_len, embed_dim)
    
    x_whitened_reshaped = zca_newton_schulz(x_reshaped, **kwargs)
    
    x_whitened = x_whitened_reshaped.reshape(original_shape)
    
    return x_whitened

@torch.compile(backend='inductor', mode='max-autotune')
def orthogonalize_batches(G, epsilon=1e-5, steps=5):
    if G.ndim < 2: return G
    
    n, d = G.shape
    device, dtype = G.device, G.dtype
    
    G_mean = G.mean(dim=0, keepdim=True)
    G_centered = G - G_mean
    
    if n < d:
        Sigma = (1/n) * torch.matmul(G_centered, G_centered.T) + epsilon * torch.eye(n, device=device, dtype=dtype)
        
        norm_factor = torch.trace(Sigma) / n
        B = Sigma / norm_factor
        Y = torch.eye(n, device=device, dtype=dtype)
        
        for _ in range(steps):
            T = 3 * torch.eye(n, device=device, dtype=dtype) - torch.matmul(Y, torch.matmul(B, Y))
            Y = 0.5 * torch.matmul(Y, T)
            
        inv_sqrt = Y / (norm_factor ** 0.5)
        
        G_white = torch.matmul(inv_sqrt, G_centered)
        
    else:
        Sigma = (1/n) * torch.matmul(G_centered.T, G_centered) + epsilon * torch.eye(d, device=device, dtype=dtype)
        
        norm_factor = torch.trace(Sigma) / d 
        B = Sigma / norm_factor
        Y = torch.eye(d, device=device, dtype=dtype)
        
        for _ in range(steps):
            T = 3 * torch.eye(d, device=device, dtype=dtype) - torch.matmul(Y, torch.matmul(B, Y))
            Y = 0.5 * torch.matmul(Y, T)
            
        inv_sqrt = Y / (norm_factor ** 0.5)
        G_white = torch.matmul(G_centered, inv_sqrt)

    return G_white # + G_mean

def snormstep(p, alpha, dim):
    return (p.data - range_norm(p.data,dim=dim)) * alpha 

def wstep(model, func, alphas = [0.0, 1e-5]):
    for i, p in enumerate(model.parameters()):
        if p.requires_grad:
            with torch.no_grad():
                if p.ndim >= 2:
                    a = alphas[1]
                    dim = [-1,-2]
                elif p.ndim >= 1:
                    a = alphas[0]
                    dim = [-1]
                else:
                    continue
                
                pstep = (p.data - func(p.data,dim=dim)) * a 
                p.data.sub_(pstep)


def apply_reflection(weight, dim = [-1]):
    norms = weight.norm(dim=dim, keepdim=True)
    
    escaped_mask = norms > 1.0
    
    reflected_weights = weight / (norms.pow(2) + 1e-8)
    
    projected_weight = torch.where(escaped_mask, reflected_weights, weight)
    
    return projected_weight

@torch.compile(backend='inductor', mode='max-autotune')
def acwrap(x, ac, z0 = None):
    if(z0 is None):
        z0=0.0
    xn = x.norm(p=2,keepdim=True)+1e-10
    return ac(xn-z0)*x/xn

@torch.compile(backend='inductor', mode='max-autotune')
def wwhite(model, alpha= 1e-5):
    for p in model.parameters():
        if p.requires_grad:
            with torch.no_grad():
                if p.ndim < 2:
                    continue
                pstep = p.data-zca_newton_schulz(p.data)
                p.data.sub_(pstep * alpha)

def justnorm(x, idim=-1):
    dtype = x.dtype
    x = x.float()
    res = (x / x.norm(p=2, dim=idim, keepdim=True)).to(dtype=dtype) 
    return res

wn = torch.nn.utils.parametrizations.weight_norm
class wnormlearnloss(nn.Module):
    def __init__(self, embed):
        super().__init__()
              
        self.head = nn.Sequential(
                wn(nn.Linear(embed, embed*2, bias=False),dim=None),
                nn.GELU(),
                #wn(nn.Linear(config.n_embd*2, config.n_embd*2),dim=None),
                #nn.GELU(),
                wn(nn.Linear(embed*2, 1, bias=False))
            )

    def forward(self, x):
        #TODO reconfigure, try rms, tanh
        loss = (torch.tanh(self.head(x)))#.mean()
        #loss = self.head(x)
        return loss

def get_boltzmann_mu(logits, target_k, steps=5):
    mu = logits.mean(dim=-1, keepdim=True)
    for _ in range(steps):
        probs = torch.sigmoid(logits - mu)
        current_sum = probs.sum(dim=-1, keepdim=True)
        
        grad_mu = -(probs * (1 - probs)).sum(dim=-1, keepdim=True)
        
        grad_mu = torch.where(grad_mu.abs() < 1e-6, -1e-6 * torch.ones_like(grad_mu), grad_mu)
        
        error = current_sum - target_k
        delta = error / grad_mu
        
        delta = delta.clamp(-5.0, 5.0)
        mu = mu - delta
        
    return mu

def k_from_hot(k_hot, max):
    return k_hot.sum(dim=-1, keepdim=True).clamp(1,max)

@torch.compile(backend='inductor', mode='max-autotune')
def bluenoise_indices(batch_size, sequence_length, num_indices, device='cuda'):
    bin_width = sequence_length / num_indices
    bin_starts = torch.arange(0, num_indices, device=device) * bin_width
    jitter = torch.rand(batch_size, num_indices, device=device) * bin_width
    stratified_indices = bin_starts.unsqueeze(0) + jitter
    final_indices = torch.clamp(stratified_indices, 0, sequence_length - 1).long()
    return final_indices

@torch.compile(backend='inductor', mode='max-autotune')
def orthogonalize_gradients(grad, params):
    w = params.view(-1)
    g = grad.view(-1)

    w_norm_sq = torch.dot(w, w) + 1e-30
    proj = torch.dot(w, g) / w_norm_sq

    g_orth = g - proj * w

    g_norm = g.norm(2)
    g_orth_norm = g_orth.norm(2) + 1e-30
    g_orth_scaled = g_orth * (g_norm / g_orth_norm)

    return g_orth_scaled.view_as(grad)

@torch.compile(backend='inductor', mode='max-autotune')
def rotate_gradient(grad, params):
    
    original_shape = grad.shape
    device = grad.device
    dtype = grad.dtype
    
    g_flat = grad.view(-1)
    p_flat = params.view(-1)
    
    n_elements = g_flat.shape[0]
    remainder = n_elements % 4
    if remainder != 0:
        pad_size = 4 - remainder
        g_flat = F.pad(g_flat, (0, pad_size))
        p_flat = F.pad(p_flat, (0, pad_size))
        n_elements = g_flat.shape[0]
        
    g_groups = g_flat.view(-1, 4) # Shape: [num_groups, 4]
    p_groups = p_flat.view(-1, 4) # Shape: [num_groups, 4]
    
    target_indices = torch.argmin(p_groups, dim=1) # Shape: [num_groups]
    
    v_target_groups = F.one_hot(target_indices, num_classes=4).to(dtype) # Shape: [num_groups, 4]
    
    v_source_groups = g_groups

    v_source_u = F.normalize(v_source_groups, p=2, dim=1)
    
    u = v_source_u - v_target_groups # Shape: [num_groups, 4]
    
    u_dot_source = torch.sum(u * v_source_groups, dim=1, keepdim=True) # Shape: [num_groups, 1]
    u_dot_u = torch.sum(u * u, dim=1, keepdim=True) # Shape: [num_groups, 1]
    
    u_dot_u.clamp_(min=1e-30)

    scale = 2 * u_dot_source / u_dot_u # Shape: [num_groups, 1]
    
    rotated_groups = v_source_groups - scale * u # Shape: [num_groups, 4]

    rotated_flat = rotated_groups.view(-1)
    
    if remainder != 0:
        rotated_flat = rotated_flat[:-pad_size]

    return rotated_flat.view(original_shape)

@torch.compile(backend='inductor', mode='max-autotune')
def fft_gauss(grad,center=0.5,sigma=0.5):
    original_shape = grad.shape
    if(grad.ndim>=2):
        adjusted_grad = torch.fft.rfft2(grad) 
        gk = gaussian_kernel_batched(adjusted_grad, center, sigma)
        return torch.fft.irfft2(gk*adjusted_grad,s=original_shape[-2:]).real
    else:
        adjusted_grad = torch.fft.rfft(grad) 
        gk = gaussian_kernel_batched(adjusted_grad, center, sigma)
        return torch.fft.irfft(gk*adjusted_grad,n=original_shape[-1]).real

@torch.compile(backend='inductor', mode='max-autotune')
def fft_bmean_csquish_add(x, x2):
    b,t,c = x.size()
    halfft2 = torch.fft.fft(x2,dim=-1)
    halfft = torch.fft.fft(x,dim=-1)
    xc = halfft.mean(dim=0).unsqueeze(0)
    xc = torch.complex(xc.real[:,:,c//4:-c//4],xc.imag[:,:,c//4:-c//4])
    if((x2 != 0).any()):
        xc += halfft2
        xc /= 2
    
    return torch.fft.ifft(xc,dim=-1).real

def fft_bmean_tsquish_add(x, x2):
    b,t,c = x.size()
    halfft2 = torch.fft.fft(x2,dim=1)
    halfft = torch.fft.fft(x,dim=1)
    xc = halfft.mean(dim=0).unsqueeze(0)
    xc = torch.complex(xc.real[:,t//4:-t//4,:],xc.imag[:,t//4:-t//4,:])
    if((x2 != 0).any()):
        xc += halfft2
        xc /= 2
    
    return torch.fft.ifft(xc,dim=1).real

def neighbor_blend(grad,alpha=0.15):
    if grad is None:
        return
        
    left_neighbor = torch.roll(grad, shifts=-1, dims=-1)
    
    right_neighbor = torch.roll(grad, shifts=1, dims=-1)
    
    retention = 1.0 - (2 * alpha)
    smeared_grad = (grad * retention) + (left_neighbor * alpha) + (right_neighbor * alpha)
    
    return smeared_grad

def topological_adjacency_loss(x: torch.Tensor):
    xroll = torch.roll(x,1,dims=-1)
    return F.mse_loss(x, xroll)

def float_xor_inductor_friendly(x, y):
    large_x = torch.abs(x) > 1
    large_y = torch.abs(y) > 1

    result = torch.where(~large_x & large_y, -y, x)

    signs_differ = torch.sign(x) != torch.sign(y)
    result = torch.where(large_x & large_y & signs_differ, torch.tanh(1.0-abs(result)), torch.sign(result) + torch.tanh(result))
    
    return result
@torch.compile(backend='inductor', mode='max-autotune')
def calculate_linear_chaos_loss(logits: torch.tensor, balance_lambda= 0.1 , target_chaos= 0.1 ) -> float:
    logits = logits.float()
    vocab_size = logits.size(-1)

    probabilities = F.softmax(logits, dim=-1)
    probabilities = probabilities + 1e-9

    # 2. Calculate Shannon Entropy: H(P) = -Σ p * log(p)
    entropy = -torch.sum(probabilities * torch.log(probabilities), dim=-1)

    # 3. Calculate Perplexity: exp(H(P))
    perplexity = torch.exp(entropy)

    # 4. Normalize Perplexity to get LinearChaos [0, 1]
    # This gives us our linear metric.
    linear_chaosness = perplexity / vocab_size

    # 5. Calculate the balance loss
    # We want the average chaosness of the batch to be near our target.
    # Using MSE for a smooth, differentiable loss.
    # .mean() averages the chaosness across all token predictions in the batch.
    l_balance = (linear_chaosness.mean() - target_chaos)**2
    
    return l_balance * balance_lambda, linear_chaosness.mean()

ALPHA = 3.5
BETA = 5.75

def dissonance_curve(ratio):
    x = torch.abs(ratio - 1.0)
    diss = torch.exp(-ALPHA * x) - torch.exp(-BETA * x)
    return F.relu(diss) #todo: better relu choices available

def pairwise_dissonance_from_partials(frequencies, amplitudes):
    """A helper to compute dissonance given a refined list of partials."""
    num_partials = frequencies.shape[-1]
    if num_partials < 2:
        return torch.tensor(0.0, device=frequencies.device)

    freq1 = frequencies.unsqueeze(-1)
    amp1 = amplitudes.unsqueeze(-1)
    freq2 = frequencies.unsqueeze(-2)
    amp2 = amplitudes.unsqueeze(-2)

    ratios = freq2 / (freq1 + 1e-8)
    amp_factor = torch.min(amp1, amp2)
    pairwise_dissonance = amp_factor * dissonance_curve(ratios)
    
    # Mask out self-comparisons. Padding is added to amplitudes of empty spectra,
    # which can result in NaNs if we don't handle the diagonal.
    mask = ~torch.eye(num_partials, num_partials, dtype=torch.bool, device=frequencies.device)
    pairwise_dissonance = pairwise_dissonance * mask

    total_dissonance = torch.nansum(pairwise_dissonance, dim=[-2, -1]) / 2.0
    return total_dissonance


def qisp_latent_dissonance_loss(embeddings, max_partials=16, peak_threshold=-25.0):
    """
    Calculates latent dissonance using Quadratic Interpolation of Spectral Peaks (QISP)
    to get high-precision estimates of latent frequencies and amplitudes.
    """
    embeddings = embeddings.float()
    batch_size, num_tokens, _ = embeddings.shape
    
    # --- 1. Get Latent Spectrum & Log Amplitudes ---
    latent_amplitudes = torch.abs(torch.fft.rfft(embeddings, dim=-1))
    flat_amps = latent_amplitudes.view(batch_size * num_tokens, -1)
    
    # Use log amplitudes for QISP and thresholding
    log_amps = torch.log(flat_amps + 1e-12)

    # --- 2. Find Peaks Vectorially ---
    # A bin is a peak if it's greater than its left and right neighbors.
    is_peak = (log_amps[:, 1:-1] > log_amps[:, :-2]) & (log_amps[:, 1:-1] > log_amps[:, 2:])
    # Pad to restore original dimension
    is_peak = F.pad(is_peak, (1, 1), 'constant', False)

    # Apply threshold: a peak must also be strong enough relative to the max
    max_log_amp = torch.max(log_amps, dim=1, keepdim=True)[0]
    is_peak &= (log_amps > max_log_amp + peak_threshold)
    is_peak[:, 0] = is_peak[:, -1] = False # Ignore peaks at the very edges

    # --- 3. Select Top 'max_partials' Peaks per Spectrum ---
    # To handle a variable number of peaks per spectrum, we focus on the strongest ones up to a limit.
    # We multiply amps by the boolean mask so non-peaks are zero and won't be selected.
    peak_amps = flat_amps * is_peak
    
    # topk gives us the amplitudes and indices of the strongest peaks
    # Shape: [B*T, max_partials]
    top_peak_amps, top_peak_indices = torch.topk(peak_amps, k=max_partials, dim=-1)
    
    # A mask to ignore padded zeros from spectra with < max_partials peaks
    # Shape: [B*T, max_partials]
    valid_peak_mask = top_peak_amps > 1e-9

    # --- 4. Gather Neighbor Amplitudes for QISP ---
    # We now have the indices of the peaks we care about. Gather their neighbors.
    # `torch.gather` is the key to doing this without loops.
    alpha_indices = torch.clamp(top_peak_indices - 1, 0)
    beta_indices = top_peak_indices
    gamma_indices = torch.clamp(top_peak_indices + 1, max=log_amps.shape[1]-1)

    alpha = torch.gather(log_amps, 1, alpha_indices) # log_amp at k-1
    beta = torch.gather(log_amps, 1, beta_indices)   # log_amp at k
    gamma = torch.gather(log_amps, 1, gamma_indices) # log_amp at k+1

    # --- 5. Apply Quinn's Second Estimator Formulas ---
    # Denominator for both formulas
    denom = (alpha - 2 * beta + gamma)
    
    # Frequency correction term (delta)
    # Avoid division by zero for flat peaks
    delta = 0.5 * (alpha - gamma) / (denom + 1e-9)
    
    # Refined Frequency: original bin index + correction. Add 1 to map bin index to freq.
    refined_freqs = (top_peak_indices.float() + delta + 1.0) * valid_peak_mask

    # Refined Amplitude (in log scale)
    refined_log_amps = beta - 0.25 * (alpha - gamma) * delta
    refined_amps = torch.exp(refined_log_amps) * valid_peak_mask
    
    # --- 6. Calculate Dissonance on Refined Partials ---
    dissonance_per_spectrum = pairwise_dissonance_from_partials(refined_freqs, refined_amps)
    
    # Final loss is the mean over all tokens in the batch
    loss = dissonance_per_spectrum.mean()
    
    return loss

@torch.compile(backend='inductor', mode='max-autotune')
def fft_trunc_tsquish(x):
    b,t,c = x.size()
    halfft = torch.fft.fft(x,dim=1)
    xc = torch.complex(halfft.real[:,t//4:-t//4,:],halfft.imag[:,t//4:-t//4,:])
    return torch.fft.ifft(xc,dim=1).real

@torch.compile(backend='inductor', mode='max-autotune')
def rfft_trunc_squish(x, target_dim=None, dim=-1, band = "low"):
    c = x.size(dim)

    if target_dim is None:
        target_dim = c // 2
    
    ff_x = torch.fft.rfft(x, dim=dim)
    
    match band:
        case "low":
            start = 0
            end = target_dim
        case "mid":
            center = c//2
            start = center - target_dim//2
            end = center + target_dim//2
        case "high":
            start = -target_dim
            end = -1
        case _:
            pass
    
    slicer = [slice(None)] * x.ndim 
    slicer[dim] = slice(start, end)
    
    ff_x_trunc = ff_x[tuple(slicer)]

    o = torch.fft.irfft(ff_x_trunc,target_dim, dim=dim).real

    return o

def ramp(iteration, base, warmup):
    if iteration < warmup:
        return base * (iteration + 1) / (warmup + 1)

def cosine_decay(iteration, base, minimum, decay_time, warmup):
    if iteration < warmup:
        return base 
    
    decay_ratio = (iteration - warmup) / (decay_time - warmup)
    
    if iteration > decay_time:
        return minimum
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return minimum + coeff * (base - minimum)

@torch.compile(backend='inductor', mode='max-autotune')
def fft_trunc_csquish(x, target_dim = None, band = "low"):
    b,t,c = x.size()
    halfft = torch.fft.rfft(x,dim=-1)
    if(target_dim is None):
        target_dim = c//2
    match band:
        case "low":
            start = 0
            end = target_dim
        case "mid":
            center = c//2
            start = center - target_dim//2
            end = center + target_dim//2
        case "high":
            start = -target_dim
            end = -1
        case _:
            pass

    xc = torch.complex(halfft.real[:,:,start:end],halfft.imag[:,:,start:end])
    o = torch.fft.irfft(xc,target_dim,dim=-1).real
    return o 
    
def gaussian_bump(x):
    #tails fall off cleaner than exp(-x^2)
    t = torch.tanh(x)
    return 1.0 - t.pow(2)

@torch.compile(backend='inductor', mode='max-autotune')
def gaussian_kernel(grad, center_offset: torch.Tensor, sigma = 3.0, dim=None) -> torch.Tensor:
    size = grad.size(dim)
    device= grad.device
    dtype= grad.dtype
    
    # Calculate total elements and validate input
    
    num_elements = size
    #num_elements = grad.numel
    # Generate position indices
    indices = torch.arange(num_elements, dtype=dtype, device=device)
    
    # Calculate Gaussian parameters
    center = center_offset * (num_elements - 1)
    #max_distance = max(center, (num_elements - 1) - center)
    sigma = sigma * (num_elements - 1)
    
    # Compute Gaussian values and reshape
    kernel = torch.exp(-(indices - center).pow(2) / (2 * sigma**2))
    return kernel.view(size)

@torch.compile(backend='inductor', mode='max-autotune')
def gaussian_kernel_batched(activation_tensor: torch.Tensor, 
                              center_offset: torch.Tensor, 
                              sigma: torch.Tensor) -> torch.Tensor:
    
    features = activation_tensor.shape[-1]
    device = activation_tensor.device
    dtype = activation_tensor.dtype
    indices = torch.arange(features, dtype=dtype, device=device)
    center = center_offset.unsqueeze(-1) * (features - 1)
    sigma = sigma.unsqueeze(-1) * (features - 1)
    sigma = torch.clamp(sigma, min=1e-6)
    kernel = torch.exp(-(indices - center).pow(2) / (2 * sigma**2))
    return kernel
@torch.compile(backend='inductor', mode='max-autotune')
def gaussian_kernel_nd(features: int, 
                       center_offset: float, 
                       sigma_val: float, 
                       device: torch.device, 
                       dtype: torch.dtype) -> torch.Tensor:
    # Generates a clean 1D kernel that automatically broadcasts over any leading dimensions
    indices = torch.arange(features, dtype=dtype, device=device)
    center = center_offset * (features - 1)
    sigma = max(sigma_val * (features - 1), 1e-6)
    kernel = torch.exp(-(indices - center).pow(2) / (2 * sigma**2))
    return kernel

def apply_spectral_filter2(signal: torch.Tensor, center_offset: float = 0.0, sigma_val: float = 0.15) -> torch.Tensor:
    # Compute RFFT along only the last dimension (no flattening)
    noise_fft = torch.fft.rfft(signal, dim=-1)
    
    features = noise_fft.shape[-1]
    kernel = gaussian_kernel_nd(
        features=features, 
        center_offset=center_offset, 
        sigma_val=sigma_val, 
        device=signal.device, 
        dtype=signal.real.dtype
    )
    
    # Broadcast-multiplication automatically scales the last dimension of any ND tensor
    filtered_fft = noise_fft * kernel
    return torch.fft.irfft(filtered_fft, n=signal.shape[-1], dim=-1)

@torch.compile(backend='inductor', mode='max-autotune')
def apply_spectral_filter(noise: torch.Tensor, center_offset: float = 1.0, sigma_val: float = 0.5) -> torch.Tensor:
    dim = noise.shape[-1]
    device = noise.device
    dtype = noise.dtype

    kernel_size = min(31, dim if dim % 2 == 1 else dim - 1)
    if kernel_size < 3:
        return noise
    half_k = kernel_size // 2

    omega_0 = center_offset * math.pi

    sigma_t = max(sigma_val * math.pi, 1e-4)

    t = torch.arange(-half_k, half_k + 1, device=device, dtype=dtype)

    # 4. Modulated Gaussian (Gabor) impulse response
    envelope = torch.exp(-0.5 * (t * sigma_t) ** 2)
    carrier = torch.cos(omega_0 * t)
    kernel = envelope * carrier

    # 5. Energy-preserving normalization (L2 norm = 1)
    kernel = kernel / (torch.norm(kernel, p=2) + 1e-8)
    kernel = kernel.view(1, 1, kernel_size)

    # 6. Apply circular 1D convolution
    orig_shape = noise.shape
    x = noise.reshape(-1, 1, dim)
    
    # Circular padding preserves boundary periodicity identical to FFT
    x_padded = F.pad(x, (half_k, half_k), mode='circular')
    filtered = F.conv1d(x_padded, kernel)
    
    return filtered.reshape(orig_shape)

@torch.compile(backend='inductor', mode='max-autotune')
def wrapping_gaussian_kernel(activation_tensor: torch.Tensor, 
                                     center_offset: torch.Tensor, 
                                     sigma: torch.Tensor) -> torch.Tensor:
    
    features = activation_tensor.shape[-1]
    device = activation_tensor.device
    dtype = activation_tensor.dtype
    
    indices = torch.arange(features, dtype=dtype, device=device)
    
    center = center_offset.unsqueeze(-1) * features
    sigma = sigma.unsqueeze(-1) * features
    sigma = torch.clamp(sigma, min=1e-6)
    
    # Calculate absolute difference
    diff = torch.abs(indices - center)
    diff = torch.min(diff, features - diff)
    
    kernel = torch.exp(-(diff).pow(2) / (2 * sigma**2))
    return kernel

torch.compile(backend='inductor', mode='max-autotune')
def wrapping_gaussian_kernel2(
        activation_tensor: torch.Tensor, 
        center_offset, 
        sigma) -> torch.Tensor:
    
    features = activation_tensor.shape[-1]
    device = activation_tensor.device
    dtype = activation_tensor.dtype
    
    indices = torch.arange(features, dtype=dtype, device=device)
    
    center = center_offset * features
    sigma = sigma * features
    
    # Calculate absolute difference
    diff = torch.abs(indices - center)
    diff = torch.min(diff, features - diff)
    
    kernel = torch.exp(-(diff).pow(2) / (2 * sigma**2))
    return kernel

def dampened_oscilator(t):
    decay = torch.exp(-t * 2.0) 
    value = 0.5 + 0.5 * decay * torch.cos(t * torch.pi * 4.0) 
    return value

def mmdiem(a :torch.Tensor, b :torch.Tensor):
    numel = a.numel()# torch.sqrt(torch.ones(1,device=a.device,dtype=a.dtype)* a.numel())
    afl = a.flatten()
    bfl = b.flatten()
    arange = afl.max() - afl.min() + 1e-10
    brange = bfl.max() - bfl.min() + 1e-10
    anorm = (afl - afl.mean()) / (arange)
    bnorm = (bfl - bfl.mean()) / (brange)
    variance = torch.sqrt(a.var()*b.var()+1e-10)
    return torch.dot(anorm, bnorm) /  numel / variance # + (torch.abs(arange-brange)) + torch.abs(a.var() - b.var())

def dotnear(a :torch.Tensor, b :torch.Tensor):
    
    anorm = a.norm(dim=-1, keepdim=True)
    bnorm = b.norm(dim=-1, keepdim=True)
    dot = torch.dot(a/anorm, b/bnorm)
    return dot * gaussian_bump(anorm-bnorm)

def quaternionize(x):
    b,t,n=x.shape
    x4d = x.view(b, t, n//4, 4)
    x_norm = x4d.norm(dim=-1, keepdim=True) 
    x_normalized = x4d / x_norm             
    return x_normalized

def rms_norm(x, dim=-1, eps=1e-8):
    return x * torch.rsqrt(x.pow(2).mean(dim=dim, keepdim=True) + eps)

def perplexity(logits, dim = -1):
    probs = F.softmax(logits, dim=dim).mean(dim=0)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10))
    perplexity = torch.exp(entropy)
    return perplexity.mean()

def surface_minimize(emb, hidden):
    target_vec = hidden
    v = torch.randn_like(target_vec)
    vjp = torch.autograd.grad(
        target_vec, emb, v, 
        create_graph=True,   # Allows double-backprop
        retain_graph=True,   # Keeps graph for the main task loss backward
        only_inputs=True,
        allow_unused=True    # Safety for decoupled graphs
        )[0]
    reg_loss = (vjp.norm()**2) / vjp.numel()
    return reg_loss
def fast_polar_decomposition(A, polar_iter=2):
    """A cursed attempt at a fast polar decomp, 
    apparently works better for weight orthogonalization than real one
    """
    if A.ndim < 2:
        return A
    U = A.clone()
    d = U.shape[0]
    I_k = torch.eye(d, device=U.device, dtype=U.dtype)
    v = torch.randn(d, 1, device=U.device, dtype=U.dtype)
    for _ in range(polar_iter):
        
        u_p = U @ v
        s = u_p.norm() + 1e-8 
        U_scaled = U / s

        U_scaled_inv = 2 * I_k - U_scaled
            
        U_inv = U_scaled_inv / s
        
        U_inv_T = U_inv.transpose(-2, -1)
        U = 0.5 * (U + U_inv_T)
        
    return U

def rectangular_cursed_polar(A, polar_iter=2):
    rows, cols = A.shape
    U = A.clone()
    
    if rows <= cols:
        I_k = torch.eye(rows, device=A.device, dtype=A.dtype)
        
        for _ in range(polar_iter):
            v = torch.randn(cols, 1, device=A.device, dtype=A.dtype)
            
            u_p = U @ v
            v_norm = v.norm() + 1e-8
            s = (u_p.norm() / v_norm) + 1e-8
            
            U_scaled = U / s
            Gram = U_scaled @ U_scaled.transpose(-2, -1)
            Correction = 3.0 * I_k - Gram
            U = 0.5 * Correction @ U_scaled

    else:
        I_k = torch.eye(cols, device=A.device, dtype=A.dtype)
        
        for _ in range(polar_iter):
            v = torch.randn(rows, 1, device=A.device, dtype=A.dtype)
            u_p = U.transpose(-2, -1) @ v
            v_norm = v.norm() + 1e-8
            s = (u_p.norm() / v_norm) + 1e-8
            
            U_scaled = U / s
            Gram = U_scaled.transpose(-2, -1) @ U_scaled
            Correction = 3.0 * I_k - Gram
            U = 0.5 * U_scaled @ Correction
            
    return U

def fast_polar_decomposition2(W, polar_iter=2):
    norm = W.norm(p='fro') + 1e-9
    X = W / norm
    out_feat, in_feat = W.shape
    for _ in range(polar_iter):
        if  out_feat < in_feat:
            gram = X.mm(X.t())
            eye = torch.eye(out_feat, device=X.device)
            X = 0.5 * (3.0 * eye - gram).mm(X)
        else:
            gram = X.t().mm(X)
            eye = torch.eye(in_feat, device=X.device)
            X = 0.5 * X.mm(3.0 * eye - gram)
    
    return (X * norm)

def polar_decomp3(M, steps=5, epsilon=1e-7):
    if M.ndim < 2:
        return M
        
    rows, cols = M.shape
    frob_norm = M.norm(p='fro')
    if frob_norm < epsilon:
        return M
    X = M / (frob_norm + epsilon)
    if rows < cols:
        for _ in range(steps):
            gram = torch.matmul(X, X.transpose(-2, -1))
            update_mat = 3.0 * torch.eye(rows, device=M.device, dtype=M.dtype) - gram
            X = 0.5 * torch.matmul(update_mat, X)
    else:
        for _ in range(steps):
            cov = torch.matmul(X.transpose(-2, -1), X)
            update_mat = 3.0 * torch.eye(cols, device=M.device, dtype=M.dtype) - cov
            X = 0.5 * torch.matmul(X, update_mat)
    return X

def cursed_polar_decomposition_smart(A, polar_iter=2):
    """
    Handles Square, Wide (1:2), and Tall (2:1) matrices by chunking.
    """
    assert A.ndim >= 2, f"Input tensor must have at least 2 dimensions, got shape {A.shape}"
    
    h, w = A.shape
    
    if h == w:
        return fast_polar_decomposition(A, polar_iter)
        
    elif w == 2 * h:
        w1, w2 = A.chunk(2, dim=1)
        # Decompose blocks independently
        w1 = fast_polar_decomposition(w1, polar_iter)
        w2 = fast_polar_decomposition(w2, polar_iter)
        return torch.cat([w1, w2], dim=1)

    elif h == 2 * w:
        w1, w2 = A.chunk(2, dim=0)
        w1 = fast_polar_decomposition(w1, polar_iter)
        w2 = fast_polar_decomposition(w2, polar_iter)
        return torch.cat([w1, w2], dim=0)

    else:
        #return A #fast_polar_decomposition2(A,polar_iter)
        raise ValueError(
            f"Unsupported Weight Shape: [{h}, {w}]. "
            "Cursed decomposition only supports Square, 1:2 (Wide), or 2:1 (Tall) ratios."
        )

def get_meta(dataset, always_byte=False):
    """returns encoder and vocab size"""
    if dataset == "openwebtext":
        if always_byte:
            vocab_size = 256
            def decode(ll):
                valid_bytes = [b for b in ll if b < vocab_size] 
                return bytes(valid_bytes).decode('utf-8', errors='replace')
            return decode, vocab_size
        enc = tiktoken.get_encoding("gpt2")
        return enc.decode, 50304
    dataset_dir = os.path.join('data', dataset)
    meta_path = os.path.join(dataset_dir, 'meta.pkl')  
    with open(meta_path, 'rb') as f: 
        meta = pickle.load(f)
    _, itos = meta['stoi'], meta['itos']
    
    def decode(ll):
        decoded = []
        for i in ll:
            if i in itos:
                decoded.append(itos[i])
            else:
                decoded.append(f'[UNK{i}]') 
        return ''.join(decoded)
    return decode, len(itos)

class PreloadedLoader(nn.Module):
    """
    Loads the entire file into GPU VRAM. 
    Use this for Validation data and Small datasets (Shakespeare).
    """
    def __init__(self, filepath, block_size, batch_size, device='cuda'):
        super().__init__()
        self.block_size = block_size
        self.batch_size = batch_size
        self.device=device
        data_np = np.fromfile(filepath, dtype=np.uint16)
        
        if 'cuda' in device:
            data = torch.from_numpy(data_np.astype(np.int64)).to(device).detach()
        else:
            data = torch.from_numpy(data_np.astype(np.int64)).to(device).detach()
            
        self.register_buffer('data', data.clone().detach())
            
        print(f"Loaded {filepath} entirely to {device}. Size: {len(self.data)/1e6:.2f}M tokens.")
    
    @torch.compile(backend='inductor', mode='max-autotune')
    def get_batch(self, size=None):
        if size is None:
            size = self.block_size
        ix = torch.randint(len(self.data) - size, (self.batch_size,), device=self.device)
        
        block_idxs = ix.unsqueeze(1) + torch.arange(size + 1, device=self.device).unsqueeze(0)
        
        batch_data = self.data[block_idxs]
        
        x = batch_data[:, :-1].contiguous().detach()
        y = batch_data[:, 1:].contiguous().detach()
        
        return x, y
    
def VotedGeometricMean(x, y):
    mag = (x * y).abs().sqrt()

    sign_vote = (x + y).sign()
    w_eff = sign_vote * mag
    return w_eff

class BufferedLoader(nn.Module):
    def __init__(self, filepath, block_size, batch_size, buffer_size_mb=256, device='cuda'):
        super().__init__()
        self.mm = np.memmap(filepath, dtype=np.uint16, mode='r')
        self.file_len = len(self.mm)
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        
        # Calculate buffer size
        self.chunk_len = block_size + 1
        self.total_samples = (buffer_size_mb * 1024 * 1024) // 2 // self.chunk_len
        self.total_samples = int(self.total_samples)
        
        # Pre-allocate CPU staging
        self.cpu_buffer = torch.empty((self.total_samples, self.chunk_len), dtype=torch.int16)
        self.ptr = 0
        self.register_buffer('gpu_buffer', self.cpu_buffer.clone().detach())
        
        print(f"Initialized Buffered Loader for {filepath}. Buffer: {buffer_size_mb}MB")
        self.refill()

    def refill(self):
        # Random reads from disk
        if self.chunk_len > self.file_len:
            raise ValueError(
                "I highly doubt you want this, file size is smaller than a single block."
                "Either try PreloadedLoader or if you truly want this make your own data loader"
            )
        max_idx = self.file_len- self.chunk_len
        ix = torch.randint(0, max_idx, (self.total_samples,))
        # Numpy vectorized read
        buf = self.cpu_buffer.numpy()
        for i, start in enumerate(ix):
            buf[i] = self.mm[start : start + self.chunk_len].astype(np.int16)
            
        # Move to GPU
        self.gpu_buffer = self.cpu_buffer.pin_memory().to(self.device, non_blocking=True)
        self.ptr = 0

    def get_batch(self, size=None):
        if size is None:
            size = self.block_size
        if self.ptr + self.batch_size >= self.total_samples:
            self.refill()
            
        data = self.gpu_buffer[self.ptr : self.ptr+self.batch_size]
        self.ptr += self.batch_size
        
        # Recover uint16
        data = data.long() & 0xFFFF
        
        x = data[:, :size].contiguous()
        y = data[:, 1:size+1].contiguous()
        return x, y

def get_get_batch_smart(block_size, batch_size, dataset, device):
    data_dir = os.path.join('data', dataset)
    train_path = os.path.join(data_dir, 'train.bin')
    val_path = os.path.join(data_dir, 'val.bin')
    
    train_size_mb = os.path.getsize(train_path) / (1024 * 1024)
    if train_size_mb < 512: # If less than 512MB, just load it all
        train_loader = PreloadedLoader(train_path, block_size, batch_size, device).to(device)
    else:
        train_loader = BufferedLoader(train_path, block_size, batch_size, 256, device)
    # 2. Check Val Size (Almost always small)
    
    val_size_mb = os.path.getsize(train_path) / (1024 * 1024)
    if val_size_mb < 512: # If less than 512MB, just load it all
        val_loader = PreloadedLoader(val_path, block_size, batch_size, device).to(device)
    else:
        val_loader = BufferedLoader(val_path, block_size, batch_size, 256, device)
    
    def get_batch(split, size=None):
        loader = train_loader if split == 'train' else val_loader
        return loader.get_batch(size)
    return get_batch
    


class GPUByteDecompressingLoader(nn.Module):
    def __init__(self, filepath, block_size, batch_size, device='cuda', max_bytes_per_tok=32):
        super().__init__()
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.max_bytes = max_bytes_per_tok
        
        # 1. Memory-map compact uint16 tokens directly from disk
        file_size = os.path.getsize(filepath) // 2
        self.tokens = torch.from_file(filepath, shared=True, size=file_size, dtype=torch.int16)
        self.file_len = len(self.tokens)
        
        # 2. Build 1.6 MB GPU Byte Lookup Table once
        print("Building Vectorized 1.6 MB GPU Byte Lookup Table...")
        enc = tiktoken.get_encoding("gpt2")
        
        byte_table = torch.zeros((enc.n_vocab, max_bytes_per_tok), dtype=torch.uint8)
        byte_lens = torch.zeros(enc.n_vocab, dtype=torch.int32)
        
        for i in range(enc.n_vocab):
            b = bytes(enc.decode_bytes([i]))
            l = min(len(b), max_bytes_per_tok)
            byte_table[i, :l] = torch.tensor(list(b[:l]), dtype=torch.uint8)
            byte_lens[i] = l
            
        self.register_buffer('gpu_byte_table', byte_table.to(device))
        self.register_buffer('gpu_byte_lens', byte_lens.to(device))
        
        # --- PRE-ALLOCATED STATIC BUFFERS (Zero GPU allocations during training) ---
        self.register_buffer('byte_offsets', torch.arange(max_bytes_per_tok, device=device))
        self.register_buffer('batch_grid', torch.arange(batch_size, device=device).view(-1, 1, 1))

    def get_batch(self, size):
        fetch_tok_len = max(size, 128)
        max_idx = self.file_len - fetch_tok_len
        
        ix = torch.randint(max_idx, (self.batch_size, 1))
        offsets = torch.arange(fetch_tok_len)
        block_idxs = ix + offsets 
        
        # PCIe Transfer (16 KB)
        token_batch = (self.tokens[block_idxs].long() & 0xFFFF).to(self.device, non_blocking=True)
        
        padded_bytes = self.gpu_byte_table[token_batch] 
        lens = self.gpu_byte_lens[token_batch]           
        
        start_offsets = torch.cumsum(lens, dim=1) - lens 
        target_positions = start_offsets.unsqueeze(-1) + self.byte_offsets 
        
        valid_mask = (self.byte_offsets < lens.unsqueeze(-1)) & (target_positions < size + 1)
        expanded_grid = self.batch_grid.expand_as(target_positions)
        
        data_bytes = torch.zeros((self.batch_size, size + 1), dtype=torch.uint8, device=self.device)
        data_bytes[expanded_grid[valid_mask], target_positions[valid_mask]] = padded_bytes[valid_mask]
        
        data = data_bytes.long()
        x = data[:, :size].contiguous()
        y = data[:, 1:size+1].contiguous()
        return x, y

class AsyncGPUBytePrefetcher:
    def __init__(self, loader, queue_size=3):
        self.loader = loader
        self.queue = queue.Queue(maxsize=queue_size)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        while True:
            # Runs GPU decompression asynchronously in the background thread
            x, y = self.loader.get_batch(self.loader.block_size)
            self.queue.put((x, y))

    def get_batch(self, size=None):
        if size is None or size == self.loader.block_size:
            return self.queue.get()
        return self.loader.get_batch(size)
#i found the name funny
def get_get_batch(block_size, batch_size, dataset, device, always_byte=False, skip=0, single=False):
    if isinstance(dataset, dict):
        datasets_dict = dataset
        default_task = list(dataset.keys())[0]
    else:
        datasets_dict = {'pretrain': dataset}
        default_task = 'pretrain'
    
    if always_byte:
        byte_loaders = {}
        for task_name, dataset_name in datasets_dict.items():
            data_dir = os.path.join('data', dataset_name)
            train_path = os.path.join(data_dir, 'train.bin')
            val_path = os.path.join(data_dir, 'val.bin')
            byte_loaders[task_name] = {
                'train': GPUByteDecompressingLoader(train_path, block_size, batch_size, device),
                'val': GPUByteDecompressingLoader(val_path, block_size, batch_size, device)
            }

        def get_batch(split, size=None, index=None, task=None):
            if task is None:
                task = default_task
            if size is None:
                size = block_size
            loader = byte_loaders[task][split]
            return loader.get_batch(size)

        return get_batch

    # Non-byte path (np.uint16 memmaps)
    memmaps = {}
    for task_name, dataset_name in datasets_dict.items():
        data_dir = os.path.join('data', dataset_name)
        train_path = os.path.join(data_dir, 'train.bin')
        val_path = os.path.join(data_dir, 'val.bin')

        memmaps[task_name] = {
            'train': np.memmap(train_path, dtype=np.uint16, mode='r'),
            'val': np.memmap(val_path, dtype=np.uint16, mode='r'),
        }

    is_cuda = str(device).startswith('cuda')
    n_slots = 4
    pin_slots: list[torch.Tensor | None] = [None] * n_slots
    slot_idx = 0

    def _get_slot(bs_cur: int, n_need: int) -> torch.Tensor:
        nonlocal slot_idx
        s = slot_idx
        slot_idx = (slot_idx + 1) % n_slots
        buf = pin_slots[s]
        if buf is None or buf.shape[0] < bs_cur or buf.shape[1] < n_need:
            buf = torch.empty((bs_cur, n_need), dtype=torch.int16, pin_memory=is_cuda)
            pin_slots[s] = buf
        return buf

    def get_batch(split, size=None, index=None, task=None):
        if task is None:
            task = default_task
        if size is None:
            size = block_size

        data = memmaps[task][split]
        n_need = size if single else (size + 1)

        # FAST PATH: Sequential / Contiguous Slice by Start Integer Offset
        if isinstance(index, int):
            bs_cur = batch_size
            tot_tokens = bs_cur * n_need
            if index + tot_tokens > len(data):
                # Clamp at end of dataset
                bs_cur = (len(data) - index) // n_need
                if bs_cur <= 0:
                    return None
                tot_tokens = bs_cur * n_need

            buf = _get_slot(bs_cur, n_need)
            buf_np = buf.numpy().view(np.uint16)
            # 1 single C-level bulk memcpy
            buf_np[:bs_cur, :n_need] = data[index : index + tot_tokens].reshape(bs_cur, n_need)

            g = buf[:bs_cur, :n_need].to(device, non_blocking=is_cuda)
            toks = g.long() & 0xFFFF
            if single:
                return toks
            return toks[:, :size].contiguous(), toks[:, 1:size + 1].contiguous()

        # RANDOM / INDEXED LIST PATH
        if index is None:
            max_idx = len(data) - n_need
            low = min(skip, max_idx - 1) if skip > 0 else 0
            if max_idx <= low:
                ix = torch.zeros((batch_size,), dtype=torch.long)
            else:
                ix = torch.randint(low, max_idx, (batch_size,))
        else:
            ix = index

        bs_cur = len(ix)
        buf = _get_slot(bs_cur, n_need)
        buf_np = buf.numpy().view(np.uint16)
        for b, i in enumerate(ix.tolist()):
            buf_np[b, :n_need] = data[i:i + n_need]

        g = buf[:bs_cur, :n_need].to(device, non_blocking=is_cuda)
        toks = g.long() & 0xFFFF
        if single:
            return toks
        return toks[:, :size].contiguous(), toks[:, 1:size + 1].contiguous()

    # Convenience method: stream the entire dataset linearly without replacement
    def iter_epoch(split="train", size=None, task=None):
        if task is None:
            task = default_task
        if size is None:
            size = block_size
        n_need = size if single else (size + 1)
        step = batch_size * n_need
        total_len = len(memmaps[task][split])
        for start in range(0, total_len - step, step):
            yield get_batch(split, size=size, index=start, task=task)

    get_batch.iter_epoch = iter_epoch
    return get_batch

import torchvision
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms

def get_cifar100_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    test_batch_size: int = 256,
    flatten: bool = True,
    max_train_samples: int = None,
    max_test_samples: int = None,
    num_workers: int = 2
):
    """
    Reuses existing CIFAR-100 download from `data_dir`.
    
    Args:
        data_dir: Path to directory containing CIFAR-100 (default: './data')
        batch_size: Batch size for training
        test_batch_size: Batch size for evaluation
        flatten: If True, flattens (3, 32, 32) into a 3072-dim vector for KANs/MLPs.
        max_train_samples: If set, slices a subset for rapid experimentation.
        max_test_samples: If set, slices the test set.
        num_workers: DataLoader background workers.
        
    Returns:
        train_loader, test_loader, in_dim (3072 or (3,32,32)), num_classes (100)
    """
    # Standard CIFAR-100 channel statistics
    cifar100_mean = (0.5071, 0.4867, 0.4408)
    cifar100_std  = (0.2675, 0.2565, 0.2761)

    transform_list = [
        transforms.ToTensor(),
        transforms.Normalize(cifar100_mean, cifar100_std)
    ]
    
    # If using flat models (KAN / MLP), flatten directly inside the pipeline
    if flatten:
        transform_list.append(transforms.Lambda(lambda t: torch.flatten(t)))

    transform = transforms.Compose(transform_list)

    # Loads from existing data_dir without redownloading
    train_set = torchvision.datasets.CIFAR100(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR100(
        root=data_dir, train=False, download=True, transform=transform
    )

    # Optional subset slicing
    if max_train_samples is not None and max_train_samples < len(train_set):
        train_set = Subset(train_set, range(max_train_samples))

    if max_test_samples is not None and max_test_samples < len(test_set):
        test_set = Subset(test_set, range(max_test_samples))

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_set,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    in_dim = 3072 if flatten else (3, 32, 32)
    num_classes = 100

    return train_loader, test_loader, in_dim, num_classes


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

def rbf_spatial_affinity_2d(sigmas: torch.Tensor, device="cuda"):
    r = torch.arange(8, device=device).unsqueeze(1).expand(8, 8).reshape(64)
    c = torch.arange(8, device=device).unsqueeze(0).expand(8, 8).reshape(64)
    coords = torch.stack([r, c], dim=-1).float()
    dist = torch.cdist(coords, coords, p=2).unsqueeze(0)
    affinity = torch.exp(-dist / sigmas.view(-1, 1, 1).clamp(min=1e-3))
    return affinity.masked_fill(torch.eye(64, device=device, dtype=torch.bool).unsqueeze(0), 0.0)

def fourier_spatial_basis_2d(dim=64, device="cuda"):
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

def project_to_sphere_tangent(G, W, dim=-2):
    dot_prod = (G * W).sum(dim=dim, keepdim=True)
    w_norm_sq = (W * W).sum(dim=dim, keepdim=True) + 1e-8
    return G - (dot_prod / w_norm_sq) * W

def pad_replicated_batch(t: torch.Tensor, dim: int, pb: int, pad_n: int, k_rep: int = 1) -> torch.Tensor:
    """Pads a tensor along a batch dimension that has `k_rep` interleaved copies, preserving replica ordering."""
    if pad_n <= 0:
        return t
    if k_rep == 1:
        ex_shape = [pad_n if i == dim else -1 for i in range(t.dim())]
        return torch.cat([t, t.narrow(dim, 0, 1).expand(*ex_shape)], dim=dim)
    shape = list(t.shape)
    t_r = t.view(*(shape[:dim] + [k_rep, pb] + shape[dim + 1:]))
    p_dim = dim + 1
    ex_shape = [pad_n if i == p_dim else -1 for i in range(t_r.dim())]
    t_p = torch.cat([t_r, t_r.narrow(p_dim, 0, 1).expand(*ex_shape)], dim=p_dim)
    return t_p.reshape(*(shape[:dim] + [k_rep * (pb + pad_n)] + shape[dim + 1:]))

def unpad_replicated_batch(t: torch.Tensor, dim: int, pb: int, pb_pad: int, k_rep: int = 1) -> torch.Tensor:
    """Inverse of pad_replicated_batch: strips off padded slots along the interleaved replica dimension."""
    if pb_pad == pb:
        return t
    if k_rep == 1:
        return t.narrow(dim, 0, pb)
    shape = list(t.shape)
    t_r = t.view(*(shape[:dim] + [k_rep, pb_pad] + shape[dim + 1:]))
    return t_r.narrow(dim + 1, 0, pb).reshape(*(shape[:dim] + [k_rep * pb] + shape[dim + 1:]))

def masked_inplace_copy(dst_tensors: list[torch.Tensor], src_tensors: list[torch.Tensor], mask: torch.Tensor):
    """Conditionally copies elements from src_tensors into dst_tensors in-place along batch dim 1."""
    m3 = mask.view(1, -1, 1)
    m2 = mask.view(1, -1)
    for dst, src in zip(dst_tensors, src_tensors):
        if dst.dim() == 3:
            dst.copy_(torch.where(m3, src, dst))
        else:
            dst.copy_(torch.where(m2, src, dst))


def unwrap_model(model: nn.Module) -> nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def clean_state_dict(
    state_dict: dict,
    unwanted_prefixes: tuple[str, ...] = ("_orig_mod.",),
) -> dict:
    cleaned = {}
    for k, v in state_dict.items():
        for prefix in unwanted_prefixes:
            if k.startswith(prefix):
                k = k[len(prefix):]
        cleaned[k] = v
    return cleaned



def load_model_checkpoint(
    ckpt_path: str,
    device: str | torch.device = "cpu",
    extra_prefixes: tuple[str, ...] = (),
) -> tuple[dict, dict, dict]:
    """
    Loads a checkpoint in either nanoGPT format ('model', 'model_args')
    or legacy format ('model_state_dict', 'config').
    Returns: (full_ckpt, cleaned_state_dict, model_args)
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_state = ckpt.get("model", ckpt.get("model_state_dict"))
    if raw_state is None:
        raise KeyError(f"Checkpoint '{ckpt_path}' missing 'model' / 'model_state_dict'.")
    state_dict = clean_state_dict(raw_state, ("_orig_mod.", *extra_prefixes))
    model_args = ckpt.get("model_args") or ckpt.get("config") or {}
    return ckpt, state_dict, model_args


def make_row_bytes_keys(*arrays, dtype=np.int8) -> list[bytes]:
    """Generic byte-key generator for batched tensor/ndarray row deduplication."""
    cols = []
    batch_size = None
    for arr in arrays:
        if isinstance(arr, torch.Tensor):
            np_arr = arr.detach().cpu().numpy()
        else:
            np_arr = np.asarray(arr)
        if batch_size is None:
            batch_size = np_arr.shape[0]
        cols.append(np_arr.reshape(batch_size, -1).astype(dtype, copy=False))
    packed = np.concatenate(cols, axis=1)
    return [packed[i].tobytes() for i in range(batch_size)]


class HyperParamBank(nn.Module):
    def __init__(self, hp_specs, num_hps: int, seed: int = 2026, device="cuda"):
        super().__init__()
        self.num_hps = num_hps
        self.names = [s[0] for s in hp_specs]
        g = torch.Generator(device=device).manual_seed(seed)
        for name, lo, hi, mode, default in hp_specs:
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
        return {
            n: (int(v) if isinstance(v, int) else round(float(v), 5))
            for n in self.names
            for v in [getattr(self, n)[hp_idx].item()]
        }

    def format_short(self, hp_idx: int, keys: tuple[str, ...]):
        return " ".join(f"{k}={getattr(self, k)[hp_idx].item():.4g}" for k in keys)




def midranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie-handling."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman's rank correlation coefficient between two 1D arrays."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return 0.0
    rx = midranks(x[mask])
    ry = midranks(y[mask])
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def rank_biserial_effect(vals: np.ndarray, group1_mask: np.ndarray, group2_mask: np.ndarray) -> float:
    """
    Compute Mann-Whitney U rank-biserial correlation in [-1, +1].
    +1: every element in group1 > every element in group2.
    """
    w = vals[group1_mask]
    a = vals[group2_mask]
    n1, n0 = len(w), len(a)
    if n1 == 0 or n0 == 0:
        return 0.0
    r = midranks(np.concatenate([w, a]))
    u1 = r[:n1].sum() - n1 * (n1 + 1) * 0.5
    return float((2.0 * u1) / (n1 * n0) - 1.0)


def safe_eval_mask(expr: str, env: dict) -> np.ndarray:
    """Safely evaluate boolean filter expressions over (G,) numpy metric/HP arrays via AST."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"Unknown variable '{node.id}'. Available: {sorted(env.keys())}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.Not):
                return ~np.asarray(v, dtype=bool)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
        if isinstance(node, ast.BoolOp):
            vals = [np.asarray(_eval(v), dtype=bool) for v in node.values]
            out = vals[0]
            fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            for v in vals[1:]:
                out = fn(out, v)
            return out
        if isinstance(node, ast.BinOp):
            l, r = _eval(node.left), _eval(node.right)
            ops = {
                ast.BitAnd: np.logical_and,
                ast.BitOr: np.logical_or,
                ast.Add: np.add,
                ast.Sub: np.subtract,
                ast.Mult: np.multiply,
                ast.Div: np.divide,
            }
            if type(node.op) in ops:
                return ops[type(node.op)](l, r)
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            res = None
            cmp_ops = {
                ast.Lt: np.less,
                ast.LtE: np.less_equal,
                ast.Gt: np.greater,
                ast.GtE: np.greater_equal,
                ast.Eq: np.equal,
                ast.NotEq: np.not_equal,
            }
            for op, comp in zip(node.ops, node.comparators):
                right = _eval(comp)
                cur = cmp_ops[type(op)](left, right)
                res = cur if res is None else np.logical_and(res, cur)
                left = right
            return res
        raise ValueError(f"Unsupported syntax in expression: {ast.dump(node)}")

    return np.asarray(_eval(tree), dtype=bool)

def crust_normalize(w: torch.Tensor, max_norm, min_ratio: float = 0.0, dim: int = -2, eps: float = 1e-8) -> torch.Tensor:
    """Projects tensor slices to crust: min_ratio * max_norm <= ||w||_2 <= max_norm."""
    norm = torch.linalg.vector_norm(w, ord=2, dim=dim, keepdim=True)
    min_norm = max_norm * min_ratio
    scale = torch.clamp(norm, min=min_norm, max=max_norm) / norm.clamp(min=eps)
    return w * scale

def input_supressed_noise(s_traj: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return torch.randn_like(s_traj) / (scale + s_traj.abs().sum(dim=(0, 2), keepdim=True))


def dust_symmetric_grad(loss_pos: torch.Tensor, loss_neg: torch.Tensor,
                        sigma: torch.Tensor, xi: torch.Tensor, spike_guard: float = 10.0) -> torch.Tensor:
    grad = ((loss_pos - loss_neg) / (2.0 * sigma)) * xi
    return torch.clamp(grad, -spike_guard, spike_guard)



def ball_normalize(w: torch.Tensor, max_norm, dim: int = -2, eps: float = 1e-8) -> torch.Tensor:
    return crust_normalize(w, max_norm, min_ratio=0.0, dim=dim, eps=eps)


def rms_norm_delta(delta: torch.Tensor, floor: float = 1e-3, dim=(-2, -1)) -> torch.Tensor:
    return delta / (torch.sqrt(delta.square().mean(dim=dim, keepdim=True)) + floor)

def somatic_hunger_switch(s_traj: torch.Tensor) -> torch.Tensor:
    return torch.randn_like(s_traj) / (1.0 + s_traj.abs().sum(dim=(0, 2), keepdim=True))

def weight_decay_shrink(lr: torch.Tensor, wd: float = 0.1, max_shrink: float = 0.01) -> torch.Tensor:
    return 1.0 - (lr * wd).clamp(max=max_shrink)


def seed_all(seed: int) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state():
    return (
        random.getstate(),
        np.random.get_state() if np is not None else None,
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def restore_rng_state(state) -> None:
    py_state, np_state, cpu_state, cuda_state = state
    random.setstate(py_state)
    if np is not None and np_state is not None:
        np.random.set_state(np_state)
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)