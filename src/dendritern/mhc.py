import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    """Project (..., n, n) matrix onto the Birkhoff polytope (doubly stochastic) in float32."""
    x = logits.float().clamp(-10.0, 10.0)
    mat = torch.exp(x - x.amax(dim=(-2, -1), keepdim=True))
    for _ in range(n_iters):
        mat = mat / (mat.sum(dim=-1, keepdim=True) + 1e-6)
        mat = mat / (mat.sum(dim=-2, keepdim=True) + 1e-6)
    return mat.to(logits.dtype)


class SinglePassMHC(nn.Module):
    """Single-Pass Manifold-Constrained Hyper-Connections (n=4 residual streams).

    Computes mixing coefficients H_res (doubly stochastic), read weights alpha,
    and write weights beta from the previous layer's stream state X_{l-1} (1-step shifted),
    bounding spectral norm <= 1 to stabilize ternary quantization and deep cortical loops.
    """

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        # Lightweight projection from pooled stream summary -> (n*n + n + n)
        self.proj = nn.Linear(d_model, n_streams * n_streams + 2 * n_streams, bias=True)
        nn.init.zeros_(self.proj.weight)
        # Initialize H_res close to identity, alpha/beta uniform
        with torch.no_grad():
            bias = torch.zeros(n_streams * n_streams + 2 * n_streams)
            eye_logits = torch.eye(n_streams).flatten() * 3.0
            bias[: n_streams * n_streams] = eye_logits
            self.proj.bias.copy_(bias)

    def forward(
        self, streams: torch.Tensor, prev_summary: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        streams: (B, T, n_streams, d_model)
        prev_summary: (B, T, d_model) from layer l-1 (or current stream mean if None)
        Returns: (x_in, H_res, beta, next_summary)
          x_in: (B, T, d_model) weighted read input to sublayer
          H_res: (B, T, n_streams, n_streams) doubly stochastic residual mixer
          beta: (B, T, n_streams, 1) write weights for sublayer output
          next_summary: (B, T, d_model) summary for layer l+1
        """
        B, T, N, D = streams.shape
        curr_summary = streams.mean(dim=2)  # (B, T, D)
        ctrl_src = prev_summary if prev_summary is not None else curr_summary

        params = self.proj(ctrl_src)  # (B, T, N*N + 2N)
        h_logits = params[..., : N * N].view(B, T, N, N)
        alpha_logits = params[..., N * N : N * N + N]
        beta_logits = params[..., N * N + N :]

        H_res = sinkhorn_knopp(h_logits, self.sinkhorn_iters)
        alpha = F.softmax(alpha_logits.float(), dim=-1).to(streams.dtype).unsqueeze(-1)  # (B, T, N, 1)
        beta = F.softmax(beta_logits.float(), dim=-1).to(streams.dtype).unsqueeze(-1)    # (B, T, N, 1)

        x_in = (streams * alpha).sum(dim=2)  # (B, T, D)
        return x_in, H_res, beta, curr_summary

    @staticmethod
    def mix_and_update(
        streams: torch.Tensor,
        sublayer_out: torch.Tensor,
        H_res: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Apply doubly stochastic residual mixing + weighted sublayer write."""
        # H_res: (B, T, N, N), streams: (B, T, N, D) -> einsum btij,btjd->btid
        mixed = torch.einsum("btij,btjd->btid", H_res, streams)
        return mixed + beta * sublayer_out.unsqueeze(2)
