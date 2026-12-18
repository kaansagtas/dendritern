import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DendriTernConfig
from .quant import TernaryQuantLinear, fast_walsh_hadamard_32, global_hadamard, quantize_act_ste


class DenseSwiGLUFFN(nn.Module):
    """Standard Dense SwiGLU FFN for Stage 0 Baseline."""

    def __init__(self, config: DendriTernConfig):
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        lookahead_logits: torch.Tensor | None = None,
        modality_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return out, {}


class LookaheadCorticalFFN(nn.Module):
    """Spatial Sparsity FFN:
    - 1-Layer Lookahead Minicolumn Gate (width c=32, k=16 active of M=64 = 25%)
    - Separate Text (0) vs Vision (1) EMA load-balancing biases
    - Clamped-ReLU^2 (<= 10.0) activation
    - Intra-Column Block-Diagonal Hadamard (I_M ⊗ H_32) solving the Hadamard-Sparsity Paradox
    - Groupwise Ternary {-1, 0, +1} projections
    """

    def __init__(self, config: DendriTernConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.d_ff = config.d_ff
        self.c = config.minicolumn_width
        self.M = config.num_minicolumns
        self.k = config.active_cols
        self.act_clamp = config.act_clamp
        self.hadamard_mode = config.hadamard_mode
        self.lookahead_mode = config.lookahead_mode

        self.w_up = TernaryQuantLinear(
            self.d_model, self.d_ff, bias=False, group_size=config.quant_group_size, tau=config.quant_tau
        )
        self.w_down = TernaryQuantLinear(
            self.d_ff, self.d_model, bias=False, group_size=config.quant_group_size, tau=config.quant_tau
        )

        # Fallback / runtime gate if lookahead_logits not provided (e.g. Layer 0)
        self.runtime_gate = nn.Linear(self.d_model, self.M, bias=False)
        # Predicts NEXT layer's minicolumn firing mask
        self.next_lookahead_gate = nn.Linear(self.d_model, self.M, bias=False)

        # Separate modality load-balancing biases (0=text, 1=vision)
        self.register_buffer("bias_text", torch.zeros(self.M))
        self.register_buffer("bias_vision", torch.zeros(self.M))
        self.register_buffer("usage_ema_text", torch.full((self.M,), self.k / self.M))
        self.register_buffer("usage_ema_vision", torch.full((self.M,), self.k / self.M))

    def _select_minicolumns(
        self, logits: torch.Tensor, modality_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-K minicolumns per token with modality-aware load balancing."""
        if modality_ids is not None:
            is_vis = (modality_ids == 1).unsqueeze(-1)
            bias = torch.where(is_vis, self.bias_vision, self.bias_text)
            biased_logits = logits + bias
        else:
            biased_logits = logits + self.bias_text

        topk_vals, topk_idx = torch.topk(biased_logits, self.k, dim=-1)
        mask = torch.zeros_like(logits)
        mask.scatter_(-1, topk_idx, torch.sigmoid(topk_vals).to(mask.dtype))

        # Update EMA load-balancing biases during training
        if self.training:
            with torch.no_grad():
                hard_mask = torch.zeros_like(logits)
                hard_mask.scatter_(-1, topk_idx, 1.0)
                target = self.k / self.M
                if modality_ids is not None:
                    text_sel = modality_ids == 0
                    vis_sel = modality_ids == 1
                    if text_sel.any():
                        f_t = hard_mask[text_sel].mean(dim=0).float()
                        self.usage_ema_text.lerp_(f_t, 0.05)
                        self.bias_text.add_(0.01 * (target - self.usage_ema_text))
                    if vis_sel.any():
                        f_v = hard_mask[vis_sel].mean(dim=0).float()
                        self.usage_ema_vision.lerp_(f_v, 0.05)
                        self.bias_vision.add_(0.01 * (target - self.usage_ema_vision))
                else:
                    f_t = hard_mask.reshape(-1, self.M).mean(dim=0).float()
                    self.usage_ema_text.lerp_(f_t, 0.05)
                    self.bias_text.add_(0.01 * (target - self.usage_ema_text))

        return mask, topk_idx, logits

    def forward(
        self,
        x: torch.Tensor,
        lookahead_logits: torch.Tensor | None = None,
        modality_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, D = x.shape

        if self.lookahead_mode == "1layer" and lookahead_logits is not None:
            gate_logits = lookahead_logits
        else:
            gate_logits = self.runtime_gate(x)

        col_mask, topk_idx, raw_logits = self._select_minicolumns(gate_logits, modality_ids)

        # Up-projection + Clamped-ReLU^2
        up = self.w_up(x)
        act = F.relu(up).square().clamp(max=self.act_clamp)

        # Apply minicolumn mask (zeroes out M - k inactive 32-wide blocks)
        act_cols = act.view(B, T, self.M, self.c) * col_mask.unsqueeze(-1)
        act_masked = act_cols.view(B, T, self.d_ff)

        # Solve Hadamard-Sparsity Paradox
        if self.hadamard_mode == "intra_column":
            # Exact block-diagonal H_32 inside each minicolumn: inactive columns stay strictly 0.0
            act_rot = fast_walsh_hadamard_32(act_masked)
        elif self.hadamard_mode == "global":
            # Global Hadamard smears energy across all M columns (destroys sparsity)
            act_rot = global_hadamard(act_masked)
        else:
            act_rot = act_masked

        act_q = quantize_act_ste(act_rot, bits=4, group_size=self.c, tau=self.w_down.tau)
        out = self.w_down(act_q)

        # Predict next layer's minicolumn mask
        next_logits = self.next_lookahead_gate(x)

        # Stochastic oracle KL distillation (10% of training steps)
        aux: dict[str, torch.Tensor] = {
            "next_lookahead_logits": next_logits,
            "topk_idx": topk_idx,
            "active_col_frac": (col_mask > 0).float().mean(),
        }
        if self.training and torch.rand((), device=x.device).item() < 0.10:
            with torch.no_grad():
                col_norms = act.float().view(B, T, self.M, self.c).norm(dim=-1)
                oracle_probs = F.softmax(col_norms / 1.0, dim=-1)
            pred_log_probs = F.log_softmax(raw_logits.float(), dim=-1)
            kl = F.kl_div(pred_log_probs, oracle_probs, reduction="batchmean")
            aux["lookahead_kl"] = kl

        return out, aux
