import torch
from torch.optim import AdamW


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration to orthogonalize 2D gradient matrix G."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


class MuonAdamWHybrid:
    """Hybrid Optimizer:
    - Muon (momentum + Newton-Schulz orthogonalization) for 2D cortical linear weights
    - AdamW for 1D norms, gates, embeddings, and biases
    - CPU-side sparse update for HostDDR5Engram (0 VRAM optimizer state)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        lr_muon: float = 1e-3,
        lr_adam: float = 3e-4,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
    ):
        self.model = model
        self.base_lr_muon = lr_muon
        self.base_lr_adam = lr_adam
        self.lr_muon = lr_muon
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.muon_params = []
        adam_params = []

        muon_keys = ("q_proj", "k_proj", "v_proj", "o_proj", "w_up", "w_down", "w_gate")
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and any(k in name for k in muon_keys):
                self.muon_params.append(p)
            else:
                adam_params.append(p)

        self.adamw = AdamW(adam_params, lr=lr_adam, weight_decay=weight_decay, betas=(0.9, 0.95))
        self.muon_bufs: dict[int, torch.Tensor] = {}

    def set_lr_scale(self, scale: float) -> None:
        self.lr_muon = self.base_lr_muon * scale
        for pg in self.adamw.param_groups:
            pg["lr"] = self.base_lr_adam * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.adamw.step()
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            if pid not in self.muon_bufs:
                self.muon_bufs[pid] = torch.zeros_like(g)
            buf = self.muon_bufs[pid]
            buf.mul_(self.momentum).add_(g)
            g_orth = zeropower_via_newtonschulz5(g + self.momentum * buf, steps=5)
            if not torch.isfinite(g_orth).all():
                continue
            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.lr_muon * self.weight_decay)
            scale = max(1.0, g.size(0) / g.size(1)) ** 0.5
            p.add_(g_orth, alpha=-self.lr_muon * scale)

        if hasattr(self.model, "engram") and self.model.engram is not None:
            lr_engram = 5e-2 * (self.lr_muon / max(1e-8, self.base_lr_muon))
            self.model.engram.step_cpu_sparse_sgd(lr=lr_engram)
