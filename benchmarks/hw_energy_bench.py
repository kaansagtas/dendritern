"""Real Hardware & NVML Energy Benchmark Suite for DendriTern on RTX 4080 SUPER."""

import json
import os
import threading
import time
from pathlib import Path
import numpy as np
import pynvml
import torch
import torch.nn.functional as F

from dendritern.quant import fast_walsh_hadamard_32, global_hadamard, pack_ternary_2bit, quantize_ternary_ste
from src.kernels.ternary_sparse_triton import triton_blocksparse_ternary_gemv


class NVMLPowerMonitor:
    """100 Hz background GPU power sampler using pynvml."""

    def __init__(self, device_index: int = 0):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.samples_w: list[float] = []
        self._running = False
        self._thread: threading.Thread | None = None

    def _poll(self):
        while self._running:
            mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)
            self.samples_w.append(mw / 1000.0)
            time.sleep(0.01)  # 100 Hz

    def __enter__(self):
        self.samples_w = []
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def bench_hadamard_paradox() -> dict:
    """Empirically measure the Hadamard-Sparsity Paradox."""
    torch.manual_seed(42)
    B, M, C = 128, 64, 32
    d_ff = M * C
    # Create heavy-tailed sparse minicolumn activations (25% active)
    x = torch.zeros(B, M, C, device="cuda")
    active = torch.rand(B, M, device="cuda") < 0.25
    vals = torch.randn(B, M, C, device="cuda").abs().pow(2)
    # Inject realistic LLM outliers
    vals[:, :, 0] *= 8.0
    x[active] = vals[active]
    x_flat = x.view(B, d_ff)

    def _stats(t: torch.Tensor) -> dict:
        t_cols = t.view(B, M, C)
        zero_cols = (t_cols.abs().amax(dim=-1) == 0).float().mean().item() * 100.0
        # Kurtosis
        mu = t.mean()
        sd = t.std() + 1e-8
        kurt = ((t - mu) / sd).pow(4).mean().item()
        # Simulated 4-bit quantization MSE
        scale = (t.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-5)
        q = (t / scale).round().clamp(-8, 7) * scale
        mse = F.mse_loss(q, t).item()
        return {
            "zero_minicolumns_pct": zero_cols,
            "kurtosis": kurt,
            "int4_quant_mse": mse,
        }

    return {
        "no_rotation": _stats(x_flat),
        "global_hadamard": _stats(global_hadamard(x_flat)),
        "intra_column_h32": _stats(fast_walsh_hadamard_32(x_flat)),
    }


def bench_layer_scale(name: str, d_model: int, d_ff: int, n_layers: int, trials: int = 5) -> dict:
    """Benchmark 5 trials (mean +/- std) of decode throughput, VRAM, and Joules/token."""
    c_width = 32
    m_cols = d_ff // c_width
    k_active = m_cols // 4  # 25% active
    group_size = 128
    n_iters = 200

    # Prepare tensors
    x_fp16 = torch.randn(1, d_model, device="cuda", dtype=torch.float16)
    w_fp16 = torch.randn(d_ff, d_model, device="cuda", dtype=torch.float16)

    x_fp32 = x_fp16.squeeze(0).float()
    w_t = torch.randint(-1, 2, (m_cols, c_width, d_model), device="cuda", dtype=torch.float32)
    w_packed = pack_ternary_2bit(w_t)
    scales = torch.rand(m_cols, c_width, d_model // group_size, device="cuda", dtype=torch.float32) + 0.1
    active_cols = torch.randperm(m_cols, device="cuda", dtype=torch.int32)[:k_active]
    all_cols = torch.arange(m_cols, device="cuda", dtype=torch.int32)

    # Real 75% unstructured sparse CSR matrix (no strawman dense multiply)
    unstruct_mask = (torch.rand(d_ff, d_model, device="cuda") > 0.75)
    w_sparse_csr = (w_fp16.float() * unstruct_mask.float()).to_sparse_csr()

    # Warmup Triton
    _ = triton_blocksparse_ternary_gemv(x_fp32, w_packed, scales, active_cols, group_size)
    _ = triton_blocksparse_ternary_gemv(x_fp32, w_packed, scales, all_cols, group_size)
    torch.cuda.synchronize()

    def _run_method(fn, mem_bytes: int, min_seconds: float = 1.5) -> dict:
        tok_s_list, watts_list, joules_list = [], [], []
        for _ in range(trials):
            torch.cuda.synchronize()
            iters = 0
            with NVMLPowerMonitor(0) as mon:
                t0 = time.perf_counter()
                while (time.perf_counter() - t0) < min_seconds:
                    for _ in range(16):
                        fn()
                    iters += 16
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
            avg_w = float(np.mean(mon.samples_w)) if mon.samples_w else 0.0
            tok_s = (iters / n_layers) / dt
            j_per_tok = (avg_w * dt) / (iters / n_layers)
            tok_s_list.append(tok_s)
            watts_list.append(avg_w)
            joules_list.append(j_per_tok)
        return {
            "tok_per_s_mean": float(np.mean(tok_s_list)),
            "tok_per_s_std": float(np.std(tok_s_list)),
            "watts_mean": float(np.mean(watts_list)),
            "joules_per_tok_mean": float(np.mean(joules_list)),
            "joules_per_tok_std": float(np.std(joules_list)),
            "weight_vram_gb": (mem_bytes * n_layers) / (1024 ** 3),
        }

    res_dense_fp16 = _run_method(lambda: F.linear(x_fp16, w_fp16), w_fp16.numel() * 2)
    res_dense_ternary = _run_method(
        lambda: triton_blocksparse_ternary_gemv(x_fp32, w_packed, scales, all_cols, group_size),
        w_packed.numel() * 4 + scales.numel() * 4,
    )
    res_unstruct_sparse = _run_method(
        lambda: torch.mv(w_sparse_csr, x_fp32),
        w_sparse_csr.values().numel() * 4 + w_sparse_csr.col_indices().numel() * 4,
    )
    res_dendritern = _run_method(
        lambda: triton_blocksparse_ternary_gemv(x_fp32, w_packed, scales, active_cols, group_size),
        w_packed.numel() * 4 + scales.numel() * 4,
    )

    return {
        "scale": name,
        "d_model": d_model,
        "d_ff": d_ff,
        "n_layers": n_layers,
        "Dense-FP16": res_dense_fp16,
        "Dense-Ternary": res_dense_ternary,
        "Unstructured-Sparse": res_unstruct_sparse,
        "DendriTern": res_dendritern,
    }


def bench_engram_prefetch(trials: int = 5) -> dict:
    """Measure async pinned-DDR5 Engram prefetch overlapped with GPU compute vs synchronous lookup."""
    from dendritern.config import DendriTernConfig
    from dendritern.engram import HostDDR5Engram

    cfg = DendriTernConfig(stage=3, d_model=512, engram_prime=1_000_003, engram_dim=256, engram_heads=4)
    engram = HostDDR5Engram(cfg).cuda().eval()
    ids = torch.randint(0, 50000, (16, 256), device="cuda")
    h = torch.randn(16, 256, 512, device="cuda")
    w_l0 = torch.randn(512, 512, device="cuda")

    sync_ms, async_ms = [], []
    with torch.no_grad():
        # Warmup 5 iterations to eliminate cold-start jitter
        for _ in range(5):
            _ = F.linear(h, w_l0)
            _ = engram(h, input_ids=ids)
            engram.prefetch_async(ids)
            _ = engram(h)
        torch.cuda.synchronize()

        for _ in range(trials):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                _ = F.linear(h, w_l0)
                _ = engram(h, input_ids=ids)
            torch.cuda.synchronize()
            sync_ms.append((time.perf_counter() - t0) * 100.0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                engram.prefetch_async(ids)
                _ = F.linear(h, w_l0)
                _ = engram(h)
            torch.cuda.synchronize()
            async_ms.append((time.perf_counter() - t0) * 100.0)

    return {
        "host_params_m": engram.host_param_count / 1e6,
        "vram_mb": 0.0,
        "sync_ms_mean": float(np.mean(sync_ms)),
        "sync_ms_std": float(np.std(sync_ms)),
        "async_ms_mean": float(np.mean(async_ms)),
        "async_ms_std": float(np.std(async_ms)),
    }


def bench_mhc_kernel(trials: int = 5) -> dict:
    """Benchmark Single-Pass mHC Triton kernel vs PyTorch einsum reference."""
    from dendritern.mhc import SinglePassMHC, sinkhorn_knopp
    from src.kernels.ternary_sparse_triton import triton_fused_single_pass_mhc

    B, T, N, D = 16, 256, 4, 512
    streams = torch.randn(B, T, N, D, device="cuda", dtype=torch.float32)
    sub = torch.randn(B, T, D, device="cuda", dtype=torch.float32)
    H_res = sinkhorn_knopp(torch.randn(B, T, N, N, device="cuda"), n_iters=4)
    beta = torch.softmax(torch.randn(B, T, N, device="cuda"), dim=-1) * N
    beta_4d = beta.unsqueeze(-1)

    _ = triton_fused_single_pass_mhc(streams, sub, H_res, beta)
    torch.cuda.synchronize()

    pt_ms, tr_ms = [], []
    for _ in range(trials):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = SinglePassMHC.mix_and_update(streams, sub, H_res, beta_4d)
        torch.cuda.synchronize()
        pt_ms.append((time.perf_counter() - t0) * 50.0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = triton_fused_single_pass_mhc(streams, sub, H_res, beta)
        torch.cuda.synchronize()
        tr_ms.append((time.perf_counter() - t0) * 50.0)

    return {
        "pytorch_ms_mean": float(np.mean(pt_ms)),
        "pytorch_ms_std": float(np.std(pt_ms)),
        "triton_ms_mean": float(np.mean(tr_ms)),
        "triton_ms_std": float(np.std(tr_ms)),
        "speedup": float(np.mean(pt_ms) / np.mean(tr_ms)),
    }


def bench_kv_cache_footprint() -> list[dict]:
    """Compare KV-cache bytes/token & total MB at 7B scale (L=32, d=4096) for seq_len 512..16384."""
    L, d = 32, 4096
    out = []
    for seq_len in [512, 2048, 8192, 16384]:
        dense_bytes_per_tok = L * 2 * d * 2  # K+V in FP16
        # DendriTern: 3:1 SWA (win=128) + K=V shared INT4 global (8 global layers, K=V, 0.5 byte + group scale)
        swa_layers = 24
        global_layers = 8
        swa_total = swa_layers * 2 * min(seq_len, 128) * d * 2
        global_total = global_layers * 1 * seq_len * d * 0.5625  # INT4 + FP16 scale/32
        dendri_bytes_per_tok = (swa_total + global_total) / seq_len
        out.append({
            "seq_len": seq_len,
            "dense_fp16_bytes_per_tok": dense_bytes_per_tok,
            "dendritern_bytes_per_tok": dendri_bytes_per_tok,
            "reduction_x": dense_bytes_per_tok / dendri_bytes_per_tok,
        })
    return out


def main():
    Path("results").mkdir(exist_ok=True)
    print("Running Hadamard-Sparsity Paradox benchmark...")
    paradox = bench_hadamard_paradox()
    print(json.dumps(paradox, indent=2))

    print("Running Async DDR5 Engram Prefetch benchmark...")
    engram_bench = bench_engram_prefetch(trials=5)
    print(json.dumps(engram_bench, indent=2))

    print("Running Single-Pass mHC Triton kernel benchmark...")
    mhc_bench = bench_mhc_kernel(trials=5)
    print(json.dumps(mhc_bench, indent=2))

    kv_bench = bench_kv_cache_footprint()

    scales = [
        ("75M-Trained", 512, 2048, 12),
        ("1B-Scale", 2048, 8192, 16),
        ("3B-Scale", 3072, 8192, 24),
        ("7B-Scale", 4096, 11008, 32),
    ]
    scaling_results = []
    for name, dm, dff, nl in scales:
        print(f"Benchmarking {name} (d={dm}, d_ff={dff}, L={nl})...")
        r = bench_layer_scale(name, dm, dff, nl, trials=5)
        scaling_results.append(r)
        print(
            f"  Dense-FP16: {r['Dense-FP16']['tok_per_s_mean']:.1f} tok/s ({r['Dense-FP16']['joules_per_tok_mean']:.4f} J/tok) | "
            f"DendriTern: {r['DendriTern']['tok_per_s_mean']:.1f} tok/s ({r['DendriTern']['joules_per_tok_mean']:.4f} J/tok)"
        )

    out = {
        "hadamard_paradox": paradox,
        "engram_prefetch": engram_bench,
        "mhc_fusion_kernel": mhc_bench,
        "kv_cache": kv_bench,
        "scaling": scaling_results,
    }
    with open("results/hw_energy_benchmarks.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved results/hw_energy_benchmarks.json")


if __name__ == "__main__":
    main()
