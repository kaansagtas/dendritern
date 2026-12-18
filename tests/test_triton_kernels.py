import pytest
import torch
from dendritern.quant import pack_ternary_2bit
from dendritern.mhc import SinglePassMHC, sinkhorn_knopp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton tests")
def test_triton_blocksparse_ternary_gemv_matches_pytorch():
    from src.kernels.ternary_sparse_triton import triton_blocksparse_ternary_gemv

    M_cols, C_width, K, group_size = 16, 32, 256, 128
    k_active = 4
    w_t = torch.randint(-1, 2, (M_cols, C_width, K), device="cuda", dtype=torch.float32)
    scales = torch.rand(M_cols, C_width, K // group_size, device="cuda", dtype=torch.float32) + 0.1
    x = torch.randn(K, device="cuda", dtype=torch.float32)
    active_cols = torch.tensor([1, 4, 9, 13], device="cuda", dtype=torch.int32)

    w_packed = pack_ternary_2bit(w_t)
    out_triton = triton_blocksparse_ternary_gemv(x, w_packed, scales, active_cols, group_size=group_size)

    # PyTorch reference
    w_full = (w_t.view(M_cols, C_width, K // group_size, group_size) * scales.unsqueeze(-1)).view(M_cols, C_width, K)
    w_sel = w_full[active_cols.long()].view(k_active * C_width, K)
    out_ref = w_sel @ x

    assert torch.allclose(out_triton, out_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton tests")
def test_triton_fused_single_pass_mhc():
    from src.kernels.ternary_sparse_triton import triton_fused_single_pass_mhc

    B, T, N, D = 2, 8, 4, 256
    streams = torch.randn(B, T, N, D, device="cuda", dtype=torch.float32)
    sub = torch.randn(B, T, D, device="cuda", dtype=torch.float32)
    H_res = sinkhorn_knopp(torch.randn(B, T, N, N, device="cuda"), n_iters=4)
    beta = torch.softmax(torch.randn(B, T, N, device="cuda"), dim=-1) * N

    out_triton = triton_fused_single_pass_mhc(streams, sub, H_res, beta)
    out_ref = SinglePassMHC.mix_and_update(streams, sub, H_res, beta.unsqueeze(-1))
    assert torch.allclose(out_triton, out_ref, atol=1e-2, rtol=1e-2)
