import torch
from dendritern.config import DendriTernConfig
from dendritern.engram import HostDDR5Engram


def test_engram_zero_vram_and_async_prefetch_exactness():
    cfg = DendriTernConfig(stage=3, d_model=128, engram_prime=1009, engram_heads=4, engram_dim=64)
    engram = HostDDR5Engram(cfg)

    # Host table must NOT be an nn.Parameter
    param_names = [n for n, _ in engram.named_parameters()]
    assert "_host_table" not in param_names
    assert not engram._host_table.is_cuda

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engram = engram.to(device)
    assert not engram._host_table.is_cuda

    ids = torch.randint(0, 500, (2, 16), device=device)
    h = torch.randn(2, 16, 128, device=device)

    # Synchronous path
    with torch.no_grad():
        out_sync = engram(h, input_ids=ids)

    # Async prefetch path
    with torch.no_grad():
        engram.prefetch_async(ids)
        out_async = engram(h)

    assert torch.allclose(out_sync, out_async, atol=1e-5)

    # Verify real CPU-side sparse gradient update on touched rows only
    engram.train()
    h_req = torch.randn(2, 16, 128, device=device, requires_grad=True)
    untouched_row = engram._host_table[0, 999].clone()
    engram.prefetch_async(ids)
    touched_idx = engram._prefetched_cpu_idx[0, 0, 0].item()
    touched_before = engram._host_table[0, touched_idx].clone()

    out_tr = engram(h_req)
    out_tr.pow(2).sum().backward()
    engram.step_cpu_sparse_sgd(lr=0.1)

    assert not engram._host_table.is_cuda
    assert not torch.equal(engram._host_table[0, touched_idx], touched_before)
    if touched_idx != 999:
        assert torch.equal(engram._host_table[0, 999], untouched_row)
