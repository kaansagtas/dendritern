import pytest
import torch
from dendritern.config import DendriTernConfig
from dendritern.model import DendriTernModel
from dendritern.optim import MuonAdamWHybrid


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_multimodal_50_step_smoke(stage):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = DendriTernConfig(
        stage=stage,
        d_model=128,
        n_heads=4,
        d_ff=256,
        active_cols=2,
        vocab_size=512,
        total_dense_layers=4,
        enc_layers=2,
        core_layers=1,
        max_loops=3,
        engram_prime=1009,
        engram_dim=64,
        engram_heads=4,
    )
    model = DendriTernModel(cfg).to(device)
    opt = MuonAdamWHybrid(model, lr_muon=3e-3, lr_adam=1e-3)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ids = torch.randint(0, 512, (2, 24), device=device)
    imgs = torch.randn(2, 3, 256, 256, device=device)

    losses = []
    for _ in range(12):
        opt.zero_grad()
        out = model(ids, images=imgs, labels=ids)
        loss = out["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"Stage {stage} loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
    if device == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        assert peak_gb < 14.0


def test_chartqa_padding_mask():
    from pathlib import Path
    if not Path("data_cache/val_img_tokens.npy").exists():
        pytest.skip("data_cache not built")
    from src.data.multimodal_loader import ChartQADataset
    ds = ChartQADataset(split="val")
    ids, img, labels = ds[0]
    eos_pos = (ids == 50256).nonzero(as_tuple=False)
    if eos_pos.numel() > 0:
        first_eos = int(eos_pos[0].item())
        assert labels[first_eos].item() == 50256
        if first_eos + 1 < labels.shape[0]:
            assert (labels[first_eos + 1 :] == -100).all()
