import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def fast_walsh_hadamard_32(x: torch.Tensor) -> torch.Tensor:
    """Apply normalized 32-point Walsh-Hadamard transform along the last dimension.

    x: (..., 32) or (..., M*32) reshaped to (..., M, 32).
    Exact orthogonal transform (H_32^T H_32 = I_32) with zero multiplications
    except final 1/sqrt(32) scaling. Preserves exact 0.0 for all-zero 32-wide blocks.
    """
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0, f"Last dim {orig_shape[-1]} must be divisible by 32"
    h = x.view(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    base_shape = h.shape
    # 5 butterfly stages for 32 = 2^5
    for step in (1, 2, 4, 8, 16):
        h = h.view(*base_shape[:-1], 32 // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
    h = h.view(*orig_shape) * (1.0 / math.sqrt(32.0))
    return h


def global_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Apply full-dimension power-of-2 Walsh-Hadamard transform along last dimension."""
    d = x.shape[-1]
    assert (d & (d - 1)) == 0 and d > 0, f"Dimension {d} must be a power of 2"
    h = x
    step = 1
    while step < d:
        h = h.view(*x.shape[:-1], d // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    return h.view_as(x) * (1.0 / math.sqrt(float(d)))


def quantize_ternary_ste(
    w: torch.Tensor, group_size: int = 128, tau: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Groupwise AbsMean ternary quantization {-1, 0, +1} with Straight-Through Estimator.

    Returns (w_quant_ste, scales_per_group).
    """
    if tau <= 0.0:
        return w, torch.ones(1, device=w.device, dtype=w.dtype)

    orig_shape = w.shape
    flat = w.float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat_padded = F.pad(flat, (0, pad))
    else:
        flat_padded = flat

    groups = flat_padded.view(-1, group_size)
    scales = groups.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    w_scaled = groups / scales
    w_ternary = w_scaled.round().clamp(-1.0, 1.0)
    w_dequant = (w_ternary * scales).view(-1)[: flat.numel()].view(orig_shape).to(w.dtype)

    if tau < 1.0:
        w_out = (1.0 - tau) * w + tau * w_dequant
    else:
        w_out = w_dequant

    # Straight-Through Estimator
    w_ste = w + (w_out - w).detach()
    return w_ste, scales.squeeze(-1)


def quantize_act_ste(x: torch.Tensor, bits: int = 4, group_size: int = 32, tau: float = 1.0) -> torch.Tensor:
    """Symmetric per-group activation quantization with STE.
    Preserves exact 0.0 for all-zero minicolumn blocks.
    """
    if tau <= 0.0:
        return x
    orig_shape = x.shape
    *prefix, D = orig_shape
    assert D % group_size == 0
    groups = x.float().view(*prefix, D // group_size, group_size)
    qmax = float(2 ** (bits - 1) - 1)
    amax = groups.abs().amax(dim=-1, keepdim=True)
    scale = (amax / qmax).clamp(min=1e-5)
    q = (groups / scale).round().clamp(-qmax - 1.0, qmax)
    deq = torch.where(amax == 0, torch.zeros_like(groups), q * scale).view(orig_shape).to(x.dtype)
    out = (1.0 - tau) * x + tau * deq if tau < 1.0 else deq
    return x + (out - x).detach()


def pack_ternary_2bit(w_ternary: torch.Tensor) -> torch.Tensor:
    """Pack {-1, 0, +1} tensor along last dim (divisible by 16) into int32 (2 bits/weight).

    Mapping: -1 -> 0, 0 -> 1, +1 -> 2.
    """
    assert w_ternary.shape[-1] % 16 == 0, "Last dim must be divisible by 16"
    mapped = (w_ternary.round().clamp(-1, 1).to(torch.int32) + 1)  # {0, 1, 2}
    *prefix, K = mapped.shape
    mapped = mapped.view(*prefix, K // 16, 16)
    shifts = torch.arange(0, 32, 2, device=w_ternary.device, dtype=torch.int32)
    packed = (mapped << shifts).sum(dim=-1, dtype=torch.int32)
    return packed


def unpack_ternary_2bit(packed: torch.Tensor, orig_last_dim: int) -> torch.Tensor:
    """Unpack int32 2-bit packed ternary tensor back to {-1, 0, +1} float32."""
    shifts = torch.arange(0, 32, 2, device=packed.device, dtype=torch.int32)
    unpacked = ((packed.unsqueeze(-1) >> shifts) & 0x3) - 1
    return unpacked.view(*packed.shape[:-1], orig_last_dim).to(torch.float32)


class TernaryQuantLinear(nn.Module):
    """Linear layer with groupwise AbsMean ternary weights {-1, 0, +1} and STE."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 128,
        tau: float = 1.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.tau = tau

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def set_quant_tau(self, tau: float) -> None:
        self.tau = float(max(0.0, min(1.0, tau)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, _ = quantize_ternary_ste(self.weight, self.group_size, self.tau)
        return F.linear(x, w_q.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
