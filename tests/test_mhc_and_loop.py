import torch
from dendritern.mhc import SinglePassMHC, sinkhorn_knopp
from dendritern.config import DendriTernConfig
from dendritern.model import DendriTernModel


def test_sinkhorn_doubly_stochastic():
    logits = torch.randn(2, 8, 4, 4)
    mat = sinkhorn_knopp(logits, n_iters=10)
    assert torch.allclose(mat.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-3)
    assert torch.allclose(mat.sum(dim=-2), torch.ones(2, 8, 4), atol=1e-3)


def test_mhc_16_loop_stability():
    mhc = SinglePassMHC(d_model=64, n_streams=4, sinkhorn_iters=4)
    streams = torch.randn(2, 16, 4, 64)
    prev = None
    for _ in range(16):
        x_in, H_res, beta, prev = mhc(streams, prev)
        sub = torch.tanh(x_in) * 0.1
        streams = SinglePassMHC.mix_and_update(streams, sub, H_res, beta)
    assert torch.isfinite(streams).all()
    assert streams.norm(dim=-1).max().item() < 50.0


def test_ced_loop_runs_with_different_efforts():
    cfg = DendriTernConfig(stage=2, d_model=128, n_heads=4, d_ff=256, active_cols=2, vocab_size=256, engram_prime=101)
    model = DendriTernModel(cfg).eval()
    ids = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        out_low = model(ids, effort_knob=0.0)
        out_high = model(ids, effort_knob=1.0)
    assert out_high["avg_loops"].item() >= out_low["avg_loops"].item()
