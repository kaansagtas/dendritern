# DendriTern: Three-Dimensional Metabolic Sparsity for Brain-Inspired Multimodal Foundation Models

Official PyTorch and Triton implementation of **DendriTern**, an encoder-free multimodal (text + image) foundation model architecture built on **Three-Dimensional Metabolic Factorization** across space, time, and hierarchical memory.

## Key Architectural Contributions

1. **Spatial Sparsity (`I_M ⊗ H_32` + Lookahead Minicolumns):**
   - Partitions FFN layers into warp-aligned cortical minicolumns (*c* = 32) with 1-layer lookahead Top-*K* firing (25% active) and modality-separated EMA load balancing.
   - **Intra-Column Block-Diagonal Walsh-Hadamard Rotation (`I_M ⊗ H_32`)** resolves the *Hadamard–Sparsity Paradox*: it preserves **75.87%** exact block-zero sparsity (vs. 0.0% for global Hadamard) while cutting 4-bit activation quantization MSE by **3.78×** (`0.066` vs. `0.251`).
   - Stabilized via **Single-Pass Manifold-Constrained Hyper-Connections (mHC)** (*n* = 4 streams projected onto the Birkhoff polytope via 4-step float32 Sinkhorn-Knopp).

2. **Temporal Sparsity (CED Stem + Surprise-Gated Cortical Loop):**
   - A 4-layer Causal Encoder-Decoder (CED) stem computes single-shot global KV caches once, feeding a 2-block shared canonical ternary core looped *r* ∈ {1, ..., 4} times under a differentiable Ponder/ACT surprise gate and continuous effort knob *b* ∈ [0, 1].
   - Eliminates early-exit KV-cache corruption.

3. **Memory–Compute Factorization (3:1 SWA/INT4 Global Attention + Host-DDR5 Engram):**
   - Interleaves 3 sliding-window attention (SWA, *n*_win = 128) layers per 1 *K*=*V*-shared INT4 global layer (**24.38×** KV-cache reduction at 16K context).
   - Offloads a 256M-parameter *N*-gram (*n* ∈ {2, 3}) Engram table strictly to **pinned host DDR5 RAM (0 MB GPU VRAM)** with asynchronous CUDA-stream prefetching and CPU-sparse SGD.

4. **Custom Triton GPU Kernels:**
   - `triton_blocksparse_ternary_gemv`: 2-bit packed `int32` block-sparse GEMV loading only lookahead-selected minicolumns (**2.84× faster decode** and **3.00× lower NVML energy** at 7B dimensions on RTX 4080 SUPER).
   - `triton_fused_single_pass_mhc`: Fused *n* = 4 Birkhoff stream mixing (**3.02× speedup** over PyTorch).

---

## Verified Benchmark Highlights (RTX 4080 SUPER + Ryzen 9 7950X3D + 64 GB DDR5)

| 7B FFN Decode Kernel | Throughput (tok/s) | NVML Energy (J/tok) | Weight VRAM (GB) |
|---|---:|---:|---:|
| Dense-FP16 | 237.7 ± 0.0 | 1.0691 ± 0.0228 | 2.688 |
| Dense-Ternary | 182.1 ± 0.0 | 1.3779 ± 0.0066 | 0.378 |
| Unstructured-CSR-75% (FP32) | 161.5 ± 0.0 | 1.4520 ± 0.0211 | 2.687 |
| **DendriTern (Ours)** | **675.0 ± 0.2 (2.84×)** | **0.3561 ± 0.0028 (3.00×)** | **0.378 (7.11×)** |

- **Controlled Multimodal Ablations (~75M scale, 5,000 steps):** Eliminates the +100% to +115% dense ChartQA overfitting collapse (`13.70–15.73` vs. `26.79–26.81` final perplexity) with `0.0%` dead minicolumns and emergent **8×** visual minicolumn specialization.

---

## Repository Structure

```text
dendritern/
├── src/
│   ├── dendritern/          # Core architecture (config, quant, mhc, ffn, attention, engram, thalamic, model, optim)
│   ├── kernels/             # Custom Triton GPU kernels (2-bit block-sparse GEMV & fused Single-Pass mHC)
│   └── data/                # FineWeb-Edu, GSM8K, and ChartQA multimodal data loaders
├── benchmarks/              # 100 Hz NVML hardware energy & 1B–7B kernel scaling benchmarks
├── scripts/                 # Training, Stage 0->3 ablations, 3-seed & effort-knob controls, figure generation
├── tests/                   # 20 unit & full-scale BF16 stability tests
├── results/                 # Verified JSON logs from all experiments
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

*(On Windows, set `TRITON_CACHE_DIR=.triton_cache` if running Triton JIT kernels.)*

---

## Reproducing Results

1. **Run the full test suite (20 tests):**
   ```bash
   pytest tests/ -v
   ```
2. **Run 1B–7B NVML hardware & energy benchmarks:**
   ```bash
   python benchmarks/hw_energy_bench.py
   ```
3. **Run Stage 0 → 3 multimodal ablation suite (~75M scale):**
   ```bash
   python scripts/run_ablation_suite.py
   ```
4. **Run 3-seed micro-ablations, Iso-Active-FLOP baseline, and effort-knob Pareto:**
   ```bash
   python scripts/run_revision_controls.py
   ```

---

## License & Contact

This project is released under the **MIT License** (see [LICENSE](LICENSE)).

- **Author:** Kaan Sağtaş, Semruk Technology Inc., Sivas, Türkiye
- **ORCID:** [0000-0003-4689-7020](https://orcid.org/0000-0003-4689-7020)
