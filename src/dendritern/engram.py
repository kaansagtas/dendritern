import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DendriTernConfig


class HostDDR5Engram(nn.Module):
    """Deterministic N-gram Conditional Memory residing strictly in pinned Host DDR5 RAM (0 VRAM).

    - Table shape: (engram_heads, engram_prime, engram_head_dim) in pinned float16/int8 on CPU.
      With engram_heads=4, engram_prime=1_000_003, engram_dim=256 (head_dim=64): ~256M params (~512 MB DDR5).
    - Deterministic prime-modular hashing of 2-gram and 3-gram token IDs on CPU.
    - Non-blocking async CUDA stream prefetch overlapped with Layer 0 GPU compute.
    - Context-gated sigmoid fusion into the residual stream.
    - Sparse CPU-side SGD/momentum update (zero VRAM optimizer bloat).
    """

    def __init__(self, config: DendriTernConfig):
        super().__init__()
        self.config = config
        self.prime = config.engram_prime
        self.n_heads = config.engram_heads
        self.engram_dim = config.engram_dim
        self.head_dim = config.engram_dim // config.engram_heads
        self.d_model = config.d_model

        # Strictly CPU pinned memory — NOT an nn.Parameter so .to('cuda') never moves it to VRAM!
        table = torch.randn(self.n_heads, self.prime, self.head_dim, dtype=torch.float16) * 0.02
        if torch.cuda.is_available():
            try:
                table = table.pin_memory()
            except RuntimeError:
                pass
        self._host_table = table
        self._prefetch_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self._prefetched_cpu_idx: torch.Tensor | None = None
        self._prefetched_gpu: torch.Tensor | None = None

        # Small GPU-resident context-gating projection
        self.key_proj = nn.Linear(self.engram_dim, self.d_model, bias=False)
        self.val_proj = nn.Linear(self.engram_dim, self.d_model, bias=False)
        self.norm_h = nn.RMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.norm_k = nn.RMSNorm(self.d_model, eps=config.rms_norm_eps)

    @property
    def host_param_count(self) -> int:
        return self._host_table.numel()

    def _compute_ngram_hashes(self, input_ids_cpu: torch.Tensor) -> torch.Tensor:
        """Deterministic multi-head prime-modular hashing for 2-grams and 3-grams.
        input_ids_cpu: (B, T) int64 on CPU.
        Returns: (B, T, n_heads) int64 indices in [0, prime).
        """
        B, T = input_ids_cpu.shape
        x0 = input_ids_cpu
        x1 = F.pad(x0[:, :-1], (1, 0), value=0)
        x2 = F.pad(x0[:, :-2], (2, 0), value=0)

        # Distinct large primes per head
        p1 = torch.tensor([1315423911, 2654435761, 2246822519, 3266489917][: self.n_heads], dtype=torch.int64)
        p2 = torch.tensor([668265263, 374761393, 1597334677, 2048144789][: self.n_heads], dtype=torch.int64)

        h2 = (x0.unsqueeze(-1) * p1 + x1.unsqueeze(-1) * p2) % self.prime
        h3 = (x0.unsqueeze(-1) * p1 + x1.unsqueeze(-1) * p2 + x2.unsqueeze(-1) * 97) % self.prime
        # Alternate 2-gram and 3-gram across heads
        idx = torch.where(
            (torch.arange(self.n_heads) % 2 == 0).view(1, 1, self.n_heads),
            h2,
            h3,
        )
        return idx

    def prefetch_async(self, input_ids: torch.Tensor) -> None:
        """Compute deterministic hashes on CPU and launch async H2D transfer."""
        ids_cpu = input_ids.detach().to("cpu", non_blocking=False)
        idx = self._compute_ngram_hashes(ids_cpu)  # (B, T, H)
        self._prefetched_cpu_idx = idx

        # Gather on CPU (fast 7950X3D L3 + DDR5)
        B, T, H = idx.shape
        gathered = torch.empty(B, T, H, self.head_dim, dtype=torch.float16)
        for h in range(H):
            gathered[:, :, h, :] = self._host_table[h][idx[:, :, h]]
        gathered_flat = gathered.view(B, T, self.engram_dim)

        if self._prefetch_stream is not None and input_ids.is_cuda:
            with torch.cuda.stream(self._prefetch_stream):
                if gathered_flat.is_pinned():
                    self._prefetched_gpu = gathered_flat.to(input_ids.device, non_blocking=True)
                else:
                    self._prefetched_gpu = gathered_flat.pin_memory().to(input_ids.device, non_blocking=True)
        else:
            self._prefetched_gpu = gathered_flat.to(input_ids.device)

    def forward(self, h: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Context-gated fusion of prefetched Engram vectors into residual stream h."""
        if self._prefetched_gpu is None:
            assert input_ids is not None
            self.prefetch_async(input_ids)

        if self._prefetch_stream is not None and h.is_cuda:
            torch.cuda.current_stream(h.device).wait_stream(self._prefetch_stream)

        e = self._prefetched_gpu.to(h.dtype).detach().requires_grad_(self.training)
        self._last_e = e
        if self.training:
            e.retain_grad()
        self._prefetched_gpu = None

        k = self.norm_k(self.key_proj(e))
        h_n = self.norm_h(h)
        gate = torch.sigmoid((h_n * k).sum(dim=-1, keepdim=True) / (self.d_model ** 0.5))
        return gate * self.val_proj(e)

    @torch.no_grad()
    def step_cpu_sparse_sgd(self, lr: float = 5e-2) -> None:
        """Apply real sparse CPU-side gradient update on touched Engram rows (0 VRAM optimizer state)."""
        if self._prefetched_cpu_idx is None or not hasattr(self, "_last_e") or self._last_e is None:
            self._prefetched_cpu_idx = None
            return
        if self._last_e.grad is None:
            self._prefetched_cpu_idx = None
            self._last_e = None
            return

        B, T, _ = self._last_e.shape
        grad_cpu = self._last_e.grad.detach().to("cpu", dtype=torch.float32).view(B, T, self.n_heads, self.head_dim)
        idx = self._prefetched_cpu_idx
        for h in range(self.n_heads):
            rows = idx[:, :, h].reshape(-1)
            g_h = grad_cpu[:, :, h, :].reshape(-1, self.head_dim).clamp_(-1.0, 1.0)
            self._host_table[h].index_put_((rows,), (-lr * g_h).to(torch.float16), accumulate=True)
        self._prefetched_cpu_idx = None
        self._last_e = None
