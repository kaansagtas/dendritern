import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DendriTernConfig
from .attention import HybridCorticalAttention
from .ffn import DenseSwiGLUFFN, LookaheadCorticalFFN
from .mhc import SinglePassMHC
from .engram import HostDDR5Engram
from .thalamic import ThalamicMultimodalInput
from .quant import TernaryQuantLinear


class CorticalBlock(nn.Module):
    """Single cortical block combining Attention + FFN with optional Single-Pass mHC."""

    def __init__(self, config: DendriTernConfig, layer_idx: int, is_global: bool = True):
        super().__init__()
        self.config = config
        self.use_mhc = config.use_ternary_spatial

        self.norm1 = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = HybridCorticalAttention(config, layer_idx, is_global=is_global)
        self.norm2 = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = LookaheadCorticalFFN(config) if config.use_ternary_spatial else DenseSwiGLUFFN(config)

        if self.use_mhc:
            self.mhc_attn = SinglePassMHC(config.d_model, config.n_streams, config.sinkhorn_iters)
            self.mhc_ffn = SinglePassMHC(config.d_model, config.n_streams, config.sinkhorn_iters)

    def forward(
        self,
        state: torch.Tensor,
        prev_summary: torch.Tensor | None = None,
        lookahead_logits: torch.Tensor | None = None,
        modality_ids: torch.Tensor | None = None,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        active_kv_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor], dict]:
        aux_all: dict = {}

        if self.use_mhc:
            # Attention sublayer with Single-Pass mHC
            x_in, H_res, beta, prev_summary = self.mhc_attn(state, prev_summary)
            attn_out, kv = self.attn(self.norm1(x_in), external_kv=external_kv, active_kv_mask=active_kv_mask)
            state = SinglePassMHC.mix_and_update(state, attn_out, H_res, beta)

            # FFN sublayer with Single-Pass mHC + Lookahead
            x_in2, H_res2, beta2, prev_summary = self.mhc_ffn(state, prev_summary)
            ffn_out, ffn_aux = self.ffn(self.norm2(x_in2), lookahead_logits=lookahead_logits, modality_ids=modality_ids)
            state = SinglePassMHC.mix_and_update(state, ffn_out, H_res2, beta2)
            next_la = ffn_aux.pop("next_lookahead_logits", None)
            aux_all.update(ffn_aux)
            return state, prev_summary, next_la, kv, aux_all
        else:
            attn_out, kv = self.attn(self.norm1(state), external_kv=external_kv)
            state = state + attn_out
            ffn_out, ffn_aux = self.ffn(self.norm2(state), lookahead_logits=lookahead_logits, modality_ids=modality_ids)
            state = state + ffn_out
            return state, None, None, kv, aux_all


class DendriTernModel(nn.Module):
    """Unified DendriTern Model supporting all 4 ablation stages (0..3)."""

    def __init__(self, config: DendriTernConfig):
        super().__init__()
        self.config = config
        self.thalamic = ThalamicMultimodalInput(config)

        if config.use_temporal_loop:
            # Stage 2 & 3: CED Stem (enc_layers) + Shared Canonical Core (core_layers looped r=1..max_loops)
            self.stem = nn.ModuleList([
                CorticalBlock(
                    config,
                    layer_idx=i,
                    is_global=(not config.use_memory_hierarchy) or ((i + 1) % config.global_attn_every == 0),
                )
                for i in range(config.enc_layers)
            ])
            self.core = nn.ModuleList([
                CorticalBlock(
                    config,
                    layer_idx=config.enc_layers + i,
                    is_global=(not config.use_memory_hierarchy) or (i == config.core_layers - 1),
                )
                for i in range(config.core_layers)
            ])
            self.loop_embs = nn.Parameter(torch.randn(config.max_loops, config.d_model) * 0.02)
            self.reinject_eta = nn.Parameter(torch.full((config.max_loops,), 0.25))
            self.halt_gate = nn.Linear(config.d_model * 2, 1)
            nn.init.zeros_(self.halt_gate.weight)
            nn.init.constant_(self.halt_gate.bias, -1.0)
        else:
            # Stage 0 & 1: Flat 12-layer stack
            self.layers = nn.ModuleList([
                CorticalBlock(
                    config,
                    layer_idx=i,
                    is_global=(not config.use_memory_hierarchy) or ((i + 1) % config.global_attn_every == 0),
                )
                for i in range(config.total_dense_layers)
            ])

        self.engram = HostDDR5Engram(config) if (config.use_memory_hierarchy and config.use_engram) else None
        self.final_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Tie weights
        self.lm_head.weight = self.thalamic.token_emb.weight

    def set_quant_tau(self, tau: float) -> None:
        for m in self.modules():
            if isinstance(m, TernaryQuantLinear):
                m.set_quant_tau(tau)

    def _to_streams(self, x: torch.Tensor) -> torch.Tensor:
        if not self.config.use_ternary_spatial:
            return x
        return x.unsqueeze(2).expand(-1, -1, self.config.n_streams, -1).contiguous()

    def _from_streams(self, state: torch.Tensor) -> torch.Tensor:
        if not self.config.use_ternary_spatial:
            return state
        return state.mean(dim=2)

    def forward(
        self,
        input_ids: torch.Tensor,
        images: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        effort_knob: float | None = None,
        return_telemetry: bool = False,
    ) -> dict[str, torch.Tensor]:
        # Launch async DDR5 Engram prefetch BEFORE Layer 0
        if self.engram is not None:
            self.engram.prefetch_async(input_ids)

        x, modality_ids = self.thalamic(input_ids, images=images)
        B, T, D = x.shape
        state = self._to_streams(x)
        prev_summary: torch.Tensor | None = None
        next_la: torch.Tensor | None = None

        kl_losses = []
        active_fracs = []
        effort = self.config.effort_knob if effort_knob is None else effort_knob

        if not self.config.use_temporal_loop:
            for i, layer in enumerate(self.layers):
                state, prev_summary, next_la, _, aux = layer(
                    state, prev_summary=prev_summary, lookahead_logits=next_la, modality_ids=modality_ids
                )
                if "lookahead_kl" in aux:
                    kl_losses.append(aux["lookahead_kl"])
                if "active_col_frac" in aux:
                    active_fracs.append(aux["active_col_frac"])
                if i == 0 and self.engram is not None:
                    h_curr = self._from_streams(state)
                    eng_out = self.engram(h_curr[:, -input_ids.shape[1]:])
                    if images is not None:
                        eng_pad = torch.zeros_like(h_curr)
                        eng_pad[:, -input_ids.shape[1]:] = eng_out
                        eng_out = eng_pad
                    state = state + (eng_out.unsqueeze(2) if self.config.use_ternary_spatial else eng_out)

            h_final = self._from_streams(state)
            avg_loops = torch.tensor(1.0, device=x.device)
            token_loops = torch.ones(B, T, device=x.device)
        else:
            # CED Stem
            stem_kv = None
            for i, layer in enumerate(self.stem):
                state, prev_summary, next_la, kv, aux = layer(
                    state, prev_summary=prev_summary, lookahead_logits=next_la, modality_ids=modality_ids
                )
                stem_kv = kv
                if "lookahead_kl" in aux:
                    kl_losses.append(aux["lookahead_kl"])
                if "active_col_frac" in aux:
                    active_fracs.append(aux["active_col_frac"])
                if i == 0 and self.engram is not None:
                    h_curr = self._from_streams(state)
                    eng_out = self.engram(h_curr[:, -input_ids.shape[1]:])
                    if images is not None:
                        eng_pad = torch.zeros_like(h_curr)
                        eng_pad[:, -input_ids.shape[1]:] = eng_out
                        eng_out = eng_pad
                    state = state + (eng_out.unsqueeze(2) if self.config.use_ternary_spatial else eng_out)

            h0 = self._from_streams(state)
            prev_h = h0

            # Differentiable Ponder / ACT halting across canonical loops r = 1..max_loops
            cum_halt = torch.zeros(B, T, 1, device=x.device)
            accum_h = torch.zeros_like(h0)
            expected_loops = torch.zeros(B, T, 1, device=x.device)
            still_running = torch.ones(B, T, 1, device=x.device)

            for r in range(self.config.max_loops):
                # Input re-injection + loop step embedding
                reinj = self.reinject_eta[r] * h0 + self.loop_embs[r].view(1, 1, D)
                if self.config.use_ternary_spatial:
                    state = state + reinj.unsqueeze(2)
                else:
                    state = state + reinj

                for j, block in enumerate(self.core):
                    ext_kv = stem_kv if (j == len(self.core) - 1 and self.config.exit_mode == "ced_loop") else None
                    kv_mask = (still_running.squeeze(-1) > 0.5) if (self.config.exit_mode == "naive_early_exit" and r > 0) else None
                    state, prev_summary, next_la, _, aux = block(
                        state,
                        prev_summary=prev_summary,
                        lookahead_logits=next_la,
                        modality_ids=modality_ids,
                        external_kv=ext_kv,
                        active_kv_mask=kv_mask,
                    )
                    if "lookahead_kl" in aux:
                        kl_losses.append(aux["lookahead_kl"])
                    if "active_col_frac" in aux:
                        active_fracs.append(aux["active_col_frac"])

                h_r = self._from_streams(state)
                delta_h = h_r - prev_h
                gate_in = torch.cat([F.rms_norm(h_r, (D,)), F.rms_norm(delta_h, (D,))], dim=-1)
                # Effort knob shifts halting threshold: higher effort -> lower halt prob -> deeper loops
                p_halt = torch.sigmoid(self.halt_gate(gate_in) - 2.0 * (effort - 0.5))

                if r == self.config.max_loops - 1:
                    w_r = still_running
                else:
                    w_r = still_running * p_halt

                accum_h = accum_h + w_r * h_r
                expected_loops = expected_loops + still_running
                cum_halt = cum_halt + w_r
                still_running = (1.0 - cum_halt).clamp(min=0.0)
                prev_h = h_r

                if not self.training and (still_running < (1.0 - effort) * 0.25).all():
                    break

            h_final = accum_h
            avg_loops = expected_loops.mean()
            token_loops = expected_loops.squeeze(-1)

        logits = self.lm_head(self.final_norm(h_final))

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "avg_loops": avg_loops,
        }
        if return_telemetry:
            out["token_loops"] = token_loops
            out["modality_ids"] = modality_ids

        if labels is not None:
            # Align labels with text portion if images were prepended
            text_len = labels.shape[1]
            text_logits = logits[:, -text_len:, :]
            shift_logits = text_logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1), ignore_index=-100)

            loss = ce_loss
            if kl_losses:
                kl_loss = torch.stack(kl_losses).mean()
                loss = loss + self.config.lookahead_kl_weight * kl_loss
                out["kl_loss"] = kl_loss
            if self.config.use_temporal_loop:
                ponder_loss = self.config.ponder_loss_weight * (avg_loops - self.config.target_avg_loops).pow(2)
                loss = loss + ponder_loss
                out["ponder_loss"] = ponder_loss

            out["ce_loss"] = ce_loss
            out["loss"] = loss

        if active_fracs:
            out["active_col_frac"] = torch.stack(active_fracs).mean()

        return out

    def compute_complexity_stats(self) -> dict:
        """Exact auditable parameter, VRAM, and active FLOPs/token statistics."""
        gpu_total = sum(p.numel() for p in self.parameters())
        ternary_params = sum(
            m.weight.numel() for m in self.modules() if isinstance(m, TernaryQuantLinear)
        )
        fp_params = gpu_total - ternary_params
        weight_vram_mb = (fp_params * 2.0 + ternary_params * 0.28125) / (1024 ** 2)
        ddr5_m = (self.engram.host_param_count / 1e6) if self.engram is not None else 0.0

        # Active params per token (accounting for 25% active FFN minicolumns & average loop depth)
        d, d_ff = self.config.d_model, self.config.d_ff
        if self.config.stage == 0:
            active_per_layer = 4 * d * d + 3 * d * d_ff
            n_eff_layers = self.config.total_dense_layers
        elif self.config.stage == 1:
            active_per_layer = 4 * d * d + 2 * d * (d_ff * self.config.active_cols / self.config.num_minicolumns)
            n_eff_layers = self.config.total_dense_layers
        else:
            active_per_layer = 4 * d * d + 2 * d * (d_ff * self.config.active_cols / self.config.num_minicolumns)
            n_eff_layers = self.config.enc_layers + self.config.core_layers * self.config.target_avg_loops

        active_params = n_eff_layers * active_per_layer
        return {
            "gpu_total_params_m": gpu_total / 1e6,
            "gpu_active_params_per_tok_m": active_params / 1e6,
            "ddr5_host_params_m": ddr5_m,
            "weight_vram_mb": weight_vram_mb,
            "active_mflops_per_tok": (2.0 * active_params) / 1e6,
        }
