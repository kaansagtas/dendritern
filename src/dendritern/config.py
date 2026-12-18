from dataclasses import dataclass, field
from typing import Literal


@dataclass
class DendriTernConfig:
    """Configuration for DendriTern across all 4 ablation stages (0..3)."""

    # Ablation stage:
    # 0 = Dense BF16 Baseline (12 layers, full attention, SwiGLU)
    # 1 = +Spatial (Intra-Column Hadamard-Ternary + 1-Layer Lookahead Top-K + Single-Pass mHC)
    # 2 = +Temporal (CED 4-layer Stem + 2-block Shared Canonical Core looped r=1..4 via Surprise)
    # 3 = +Memory (Full DendriTern: + 3:1 SWA/K=V-Shared INT4 Attn + Host-DDR5 Async Engram)
    stage: int = 3

    # Micro-ablation toggles
    hadamard_mode: Literal["intra_column", "global", "none"] = "intra_column"
    lookahead_mode: Literal["1layer", "runtime"] = "1layer"
    exit_mode: Literal["ced_loop", "naive_early_exit", "fixed"] = "ced_loop"

    # Vocabulary & Multimodal Thalamic Input
    vocab_size: int = 50257  # GPT-2 BPE (extended with special multimodal tokens if needed)
    image_size: int = 256
    patch_size: int = 16
    unshuffle_factor: int = 2
    # 256/16 = 16x16 patches -> 2x2 unshuffle -> 8x8 = 64 visual tokens, each 3 * 16*16 * 4 = 3072 dims
    max_seq_len: int = 2048

    # Core Dimensions (~65M-80M active params)
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    minicolumn_width: int = 32  # Warp-aligned c=32
    active_cols: int = 16       # k=16 of M=64 minicolumns active (25%)

    # Quantization & Activation
    quant_group_size: int = 128
    act_clamp: float = 10.0
    quant_tau: float = 1.0  # Annealed 0 -> 1 during warmup

    # Single-Pass mHC
    n_streams: int = 4
    sinkhorn_iters: int = 4

    # CED + Surprise-Gated Cortical Loop
    total_dense_layers: int = 12  # Used in Stage 0 & 1
    enc_layers: int = 4           # Used in Stage 2 & 3
    core_layers: int = 2          # Shared canonical blocks looped r=1..max_loops
    max_loops: int = 4
    target_avg_loops: float = 2.0
    ponder_loss_weight: float = 0.02
    lookahead_kl_weight: float = 0.01
    effort_knob: float = 0.5      # Continuous inference effort b in [0, 1]

    # Hybrid Attention (Stage 3)
    swa_window: int = 128
    global_attn_every: int = 4    # 3:1 SWA : Global
    kv_int4_sim: bool = True

    # Host-DDR5 Engram (Stage 3)
    use_engram: bool = True
    engram_prime: int = 1_000_003  # Prime table size per head
    engram_heads: int = 4
    engram_dim: int = 256          # 4 * 1,000,003 * 256 -> ~1.02B or scaled; let's use 1M * 4 * 64 = ~256M params
    engram_ngrams: tuple[int, ...] = (2, 3)

    # Regularization
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    @property
    def num_minicolumns(self) -> int:
        assert self.d_ff % self.minicolumn_width == 0
        return self.d_ff // self.minicolumn_width

    @property
    def use_ternary_spatial(self) -> bool:
        return self.stage >= 1

    @property
    def use_temporal_loop(self) -> bool:
        return self.stage >= 2

    @property
    def use_memory_hierarchy(self) -> bool:
        return self.stage >= 3
