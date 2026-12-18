import math
import pytest
import torch

from dendritern.config import DendriTernConfig
from dendritern.model import DendriTernModel
from dendritern.optim import MuonAdamWHybrid
from scripts.train import compute_dead_cols_pct


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 stability test")
@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_full_scale_bf16_60_step_stability(stage):
    torch.manual_seed(42)
    device = torch.device("cuda")
    cfg = DendriTernConfig(stage=stage, engram_prime=10007)  # Compact Engram prime for fast unit test
    model = DendriTernModel(cfg).to(device)
    opt = MuonAdamWHybrid(model, lr_muon=5e-3, lr_adam=5e-4, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    losses = []
    avg_loops_last = 1.0

    for step in range(60):
        tau = min(1.0, (step + 1) / 10.0)
        model.set_quant_tau(tau)
        opt.zero_grad()

        ids = torch.randint(0, cfg.vocab_size, (4, 64), device=device)
        imgs = torch.randn(4, 3, 256, 256, device=device) if (step % 4 == 3) else None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, images=imgs, labels=ids)
            loss = out["loss"]

        assert math.isfinite(loss.item()), f"Stage {stage} NaN/Inf at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        losses.append(loss.item())
        avg_loops_last = out["avg_loops"].item()

    assert sum(losses[-10:]) / 10.0 < sum(losses[:10]) / 10.0, f"Stage {stage} loss did not decrease"
    if stage >= 1:
        dead_pct = compute_dead_cols_pct(model)
        assert dead_pct < 25.0, f"Stage {stage} dead_cols_pct too high: {dead_pct:.1f}%"
    if stage >= 2:
        assert 1.2 <= avg_loops_last <= 3.5, f"Stage {stage} halting collapse: avg_loops={avg_loops_last:.2f}"

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    assert peak_gb < 14.0, f"Stage {stage} peak VRAM too high: {peak_gb:.2f} GB"
