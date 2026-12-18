"""Custom Triton GPU Kernels for DendriTern."""

import torch
import triton
import triton.language as tl


@triton.jit
def _blocksparse_ternary_gemv_kernel(
    x_ptr,              # (K,) fp16/fp32
    w_packed_ptr,       # (M_cols, C_width, K // 16) int32
    scales_ptr,         # (M_cols, C_width, K // group_size) fp16/fp32
    active_cols_ptr,    # (k_active,) int32
    out_ptr,            # (k_active * C_width,) fp32
    K: tl.constexpr,
    C_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused 2-bit ternary unpack + block-sparse GEMV reading ONLY active minicolumns."""
    pid_col = tl.program_id(0)   # 0 .. k_active - 1
    pid_row = tl.program_id(1)   # 0 .. C_WIDTH - 1

    col_idx = tl.load(active_cols_ptr + pid_col)
    k_packed = K // 16
    n_groups = K // GROUP_SIZE

    acc = 0.0
    for k_start in range(0, K, BLOCK_K):
        # Load x chunk
        offs_k = k_start + tl.arange(0, BLOCK_K)
        x_val = tl.load(x_ptr + offs_k, mask=offs_k < K, other=0.0).to(tl.float32)

        # Load packed int32 weights: each int32 holds 16 ternary values
        offs_p = (k_start // 16) + tl.arange(0, BLOCK_K // 16)
        w_row_base = (col_idx * C_WIDTH + pid_row) * k_packed
        packed = tl.load(w_packed_ptr + w_row_base + offs_p, mask=offs_p < k_packed, other=0)

        # Unpack 16 values per int32 -> (BLOCK_K // 16, 16) -> (BLOCK_K,)
        shifts = tl.arange(0, 16) * 2
        unpacked = ((packed[:, None] >> shifts[None, :]) & 0x3) - 1  # {-1, 0, +1}
        w_fp = tl.reshape(unpacked, (BLOCK_K,)).to(tl.float32)

        # Load group scale (assuming BLOCK_K == GROUP_SIZE or multiple)
        g_idx = k_start // GROUP_SIZE
        s_row_base = (col_idx * C_WIDTH + pid_row) * n_groups
        scale = tl.load(scales_ptr + s_row_base + g_idx).to(tl.float32)

        acc += tl.sum(x_val * w_fp, axis=0) * scale

    out_idx = pid_col * C_WIDTH + pid_row
    tl.store(out_ptr + out_idx, acc)


def triton_blocksparse_ternary_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    active_cols: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Launch block-sparse 2-bit ternary GEMV for active minicolumns only.
    x: (K,)
    w_packed: (M_cols, C_width, K // 16) int32
    scales: (M_cols, C_width, K // group_size)
    active_cols: (k_active,) int32
    Returns: (k_active * C_width,) float32
    """
    K = x.shape[0]
    _, C_width, _ = w_packed.shape
    k_active = active_cols.shape[0]
    out = torch.empty(k_active * C_width, device=x.device, dtype=torch.float32)

    grid = (k_active, C_width)
    _blocksparse_ternary_gemv_kernel[grid](
        x, w_packed, scales, active_cols, out,
        K=K, C_WIDTH=C_width, GROUP_SIZE=group_size, BLOCK_K=group_size,
    )
    return out


@triton.jit
def _fused_single_pass_mhc_kernel(
    streams_ptr,    # (BT, N, D)
    sub_out_ptr,    # (BT, D)
    h_res_ptr,      # (BT, N, N)
    beta_ptr,       # (BT, N)
    out_ptr,        # (BT, N, D)
    D: tl.constexpr,
    N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass fused n=4 mHC stream mixing + sublayer write."""
    pid_bt = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    sub = tl.load(sub_out_ptr + pid_bt * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    # Load all N streams for this token & d-slice
    for i in range(N):
        acc = 0.0 * sub
        for j in range(N):
            h_ij = tl.load(h_res_ptr + pid_bt * N * N + i * N + j).to(tl.float32)
            s_j = tl.load(streams_ptr + (pid_bt * N + j) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += h_ij * s_j
        b_i = tl.load(beta_ptr + pid_bt * N + i).to(tl.float32)
        acc += b_i * sub
        tl.store(out_ptr + (pid_bt * N + i) * D + offs_d, acc, mask=mask_d)


def triton_fused_single_pass_mhc(
    streams: torch.Tensor,
    sublayer_out: torch.Tensor,
    H_res: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Fused single-pass mHC update matching SinglePassMHC.mix_and_update."""
    B, T, N, D = streams.shape
    BT = B * T
    out = torch.empty_like(streams, dtype=torch.float32)
    BLOCK_D = 128
    grid = (BT, triton.cdiv(D, BLOCK_D))
    _fused_single_pass_mhc_kernel[grid](
        streams.contiguous().view(BT, N, D),
        sublayer_out.contiguous().view(BT, D),
        H_res.contiguous().view(BT, N, N),
        beta.contiguous().view(BT, N),
        out,
        D=D, N=N, BLOCK_D=BLOCK_D,
    )
    return out.view(B, T, N, D).to(streams.dtype)
