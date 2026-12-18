import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DendriTernConfig
from .quant import TernaryQuantLinear


def apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D Rotary Position Embedding to (B, H, T, D_h)."""
    B, H, T, D = q.shape
    half = D // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)  # (T, half)
    cos = angles.cos().to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = angles.sin().to(q.dtype).unsqueeze(0).unsqueeze(0)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


def simulate_int4_kv(x: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Simulated per-group symmetric INT4 quantization for global KV cache."""
    orig_shape = x.shape
    *prefix, D = orig_shape
    groups = x.view(*prefix, D // group_size, group_size)
    scale = (groups.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-5)
    q = (groups / scale).round().clamp(-8.0, 7.0)
    deq = (q * scale).view(orig_shape)
    return x + (deq - x).detach()


class HybridCorticalAttention(nn.Module):
    """Supports:
    - Full causal attention (Stage 0-2)
    - 3:1 Sliding Window (n_win=128) + K=V-Shared INT4-simulated Global Attention (Stage 3)
    - CED single-shot global KV reuse for the recursive core
    """

    def __init__(self, config: DendriTernConfig, layer_idx: int, is_global: bool = True):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.is_global = is_global
        self.swa_window = config.swa_window
        self.kv_int4_sim = config.kv_int4_sim and config.use_memory_hierarchy and is_global
        self.kv_shared = config.use_memory_hierarchy and is_global

        LinearCls = TernaryQuantLinear if config.use_ternary_spatial else nn.Linear
        kw = {"group_size": config.quant_group_size, "tau": config.quant_tau} if config.use_ternary_spatial else {}

        self.q_proj = LinearCls(self.d_model, self.d_model, bias=False, **kw)
        self.k_proj = LinearCls(self.d_model, self.d_model, bias=False, **kw)
        self.v_proj = None if self.kv_shared else LinearCls(self.d_model, self.d_model, bias=False, **kw)
        self.o_proj = LinearCls(self.d_model, self.d_model, bias=False, **kw)

    def forward(
        self,
        x: torch.Tensor,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        active_kv_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if external_kv is not None:
            k, v = external_kv
            q, _ = apply_rope(q, q, self.config.rope_theta)
        else:
            k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = k if self.kv_shared else self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, self.config.rope_theta)
            if active_kv_mask is not None:
                m4 = active_kv_mask[:, None, :, None].to(k.dtype)
                k = k * m4
                v = v * m4
            if self.kv_int4_sim:
                k = simulate_int4_kv(k)
                v = k if self.kv_shared else simulate_int4_kv(v)

        if not self.is_global and self.config.use_memory_hierarchy and T > self.swa_window:
            # Causal sliding-window mask
            idx = torch.arange(T, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            mask = (diff >= 0) & (diff < self.swa_window)
            attn_mask = torch.zeros(T, T, device=x.device, dtype=q.dtype)
            attn_mask.masked_fill_(~mask, float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out), (k, v)
