import torch
from dendritern.quant import (
    fast_walsh_hadamard_32,
    global_hadamard,
    quantize_ternary_ste,
    pack_ternary_2bit,
    unpack_ternary_2bit,
)


def test_h32_orthogonality():
    eye = torch.eye(32)
    h = fast_walsh_hadamard_32(eye)
    recon = h.T @ h
    assert torch.allclose(recon, eye, atol=1e-5)


def test_intra_column_hadamard_preserves_zero_blocks():
    # 4 minicolumns of width 32; columns 1 and 3 are strictly inactive (0.0)
    x = torch.randn(2, 4, 32)
    x[:, 1, :] = 0.0
    x[:, 3, :] = 0.0
    x_flat = x.view(2, 128)

    y_intra = fast_walsh_hadamard_32(x_flat).view(2, 4, 32)
    assert torch.equal(y_intra[:, 1, :], torch.zeros(2, 32))
    assert torch.equal(y_intra[:, 3, :], torch.zeros(2, 32))

    # Contrast: global Hadamard smears non-zero energy into inactive columns
    y_global = global_hadamard(x_flat).view(2, 4, 32)
    assert y_global[:, 1, :].abs().max().item() > 1e-3


def test_ternary_pack_unpack_bit_exact():
    w = torch.randint(-1, 2, (8, 128), dtype=torch.float32)
    packed = pack_ternary_2bit(w)
    assert packed.dtype == torch.int32
    assert packed.shape == (8, 8)
    unpacked = unpack_ternary_2bit(packed, 128)
    assert torch.equal(w, unpacked)


def test_ternary_ste_gradients():
    w = torch.randn(64, 128, requires_grad=True)
    x = torch.randn(4, 128)
    wq, _ = quantize_ternary_ste(w, group_size=128, tau=1.0)
    loss = (x @ wq.T).pow(2).sum()
    loss.backward()
    assert w.grad is not None
    assert torch.isfinite(w.grad).all()
    assert w.grad.abs().sum().item() > 0.0


def test_quantize_act_ste_preserves_zero_blocks():
    from dendritern.quant import quantize_act_ste
    x = torch.randn(2, 4, 32)
    x[:, 1, :] = 0.0
    x[:, 3, :] = 0.0
    q = quantize_act_ste(x.view(2, 128), bits=4, group_size=32, tau=1.0).view(2, 4, 32)
    assert torch.equal(q[:, 1, :], torch.zeros(2, 32))
    assert torch.equal(q[:, 3, :], torch.zeros(2, 32))
