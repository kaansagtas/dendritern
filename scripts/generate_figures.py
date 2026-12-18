"""Generate publication-grade 300-DPI PDF & PNG figures for DendriTern DendriTern paper."""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300,
})

FIG_DIR = Path("paper/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (0.15, 1.7, 1.75, 1.15, "Thalamic Input\n(Encoder-Free)\nText + 256x256\n-> 64 Visual Tokens", "#E8F4F8", "#2B7A9B"),
        (2.30, 1.7, 1.75, 1.15, "CED Stem (4L)\nSingle-Shot KV\n+ Async DDR5\nEngram Prefetch", "#EEF7E8", "#3B7A2B"),
        (4.45, 1.45, 2.45, 1.65, "Canonical Core (2L)\nSingle-Pass mHC (n=4)\nLookahead Minicolumns\nIntra-Col H_32 + Ternary\n+ 4-bit Act STE", "#FFF3E0", "#C66900"),
        (7.30, 1.7, 1.55, 1.15, "Surprise Gate\nEffort b in [0,1]\nr = 1..4 Loops", "#FCE4EC", "#AD1457"),
        (9.20, 1.7, 0.85, 1.15, "LM\nHead", "#EDE7F6", "#4527A0"),
        (2.00, 0.2, 3.00, 0.95, "Host DDR5 RAM + CPU L3 Cache\n256M N-gram Engram\n(0 MB VRAM, Async Stream)", "#F3E5F5", "#6A1B9A"),
    ]
    for x, y, w, h, txt, fc, ec in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8, fontweight="bold", color="#222")

    arrows = [
        ((1.90, 2.27), (2.30, 2.27)),
        ((4.05, 2.27), (4.45, 2.27)),
        ((6.90, 2.27), (7.30, 2.27)),
        ((8.85, 2.27), (9.20, 2.27)),
        ((3.50, 1.15), (3.18, 1.70)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=1.5, color="#333"))

    ax.annotate(
        "High Surprise (r < 4)",
        xy=(5.67, 3.12), xytext=(8.07, 3.70),
        ha="center", fontsize=8.5, color="#AD1457", fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=1.6, color="#AD1457", connectionstyle="arc3,rad=0.22"),
    )
    save_fig(fig, "fig1_architecture")


def fig2_hadamard_paradox(hw: dict):
    p = hw["hadamard_paradox"]
    methods = ["No Rotation\n(Kurt=651.9)", "Global Hadamard\n(Kurt=9.2)", "Intra-Col $H_{32}$\n(Kurt=28.3)"]
    keys = ["no_rotation", "global_hadamard", "intra_column_h32"]
    zeros = [p[k]["zero_minicolumns_pct"] for k in keys]
    mses = [p[k]["int4_quant_mse"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    colors = ["#78909C", "#E53935", "#2E7D32"]
    ax1.bar(methods, zeros, color=colors, width=0.52)
    ax1.set_ylabel("Zero Minicolumns Preserved (%)")
    ax1.set_title("(a) Activation Block Sparsity")
    ax1.set_ylim(0, 95)
    for i, v in enumerate(zeros):
        ax1.text(i, v + 2.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    ax2.bar(methods, mses, color=colors, width=0.52)
    ax2.set_ylabel("INT4 Quantization MSE (lower is better)")
    ax2.set_title("(b) Outlier Smoothing Accuracy")
    ax2.set_ylim(0, max(mses) * 1.24)
    for i, v in enumerate(mses):
        ax2.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig2_hadamard_paradox")


def fig3_ablation_curves(ab: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    colors = ["#455A64", "#1E88E5", "#FB8C00", "#2E7D32"]
    labels = [
        "Stage 0: Dense BF16 (50.3M act)",
        "Stage 1: +Spatial Ternary (18.9M act)",
        "Stage 2: +Temporal Loop (12.6M act)",
        "Stage 3: +DDR5 Engram (12.6M+256M)",
    ]
    for idx, st in enumerate(ab["main_stages"]):
        hist = st["history"]
        steps = [h["step"] for h in hist]
        txt_ppls = [h["val_text_ppl"] for h in hist]
        mm_ppls = [h["val_mm_ppl"] for h in hist]
        ax1.plot(steps, txt_ppls, label=labels[idx], color=colors[idx], lw=1.8)
        ax2.plot(steps, mm_ppls, label=labels[idx], color=colors[idx], lw=1.8)

    with open("results/revision_controls.json") as f:
        rc = json.load(f)
    iso_hist = rc["iso_flop_run"]["history"]
    iso_steps = [h["step"] for h in iso_hist]
    ax1.plot(iso_steps, [h["val_text_ppl"] for h in iso_hist], "--", label="Stage 0-IsoFLOP (12.6M act)", color="#78909C", lw=1.6)
    ax2.plot(iso_steps, [h["val_mm_ppl"] for h in iso_hist], "--", label="Stage 0-IsoFLOP (12.6M act)", color="#78909C", lw=1.6)

    ax1.set_yscale("log")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Text Validation Perplexity (log)")
    ax1.set_title("(a) Text + GSM8K Convergence")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax1.grid(alpha=0.25)

    ax2.set_yscale("log")
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("ChartQA Validation Perplexity (log)")
    ax2.set_title("(b) Multimodal ChartQA Convergence")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig3_ablation_curves")


def fig4_hw_energy_scaling(hw: dict):
    scales = [s for s in hw["scaling"] if s["scale"] != "75M-Trained"]
    names = [s["scale"].replace("-Scale", "") for s in scales]
    x = np.arange(len(names))
    w = 0.19

    methods = [
        ("Dense-FP16", "#546E7A", "Dense-FP16"),
        ("Dense-Ternary", "#1E88E5", "Dense-Ternary"),
        ("Unstructured-Sparse", "#E53935", "CSR-75%"),
        ("DendriTern", "#2E7D32", "DendriTern (Ours)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for i, (m, col, lbl) in enumerate(methods):
        offset = (i - 1.5) * w
        toks = [s[m]["tok_per_s_mean"] for s in scales]
        toks_err = [s[m]["tok_per_s_std"] for s in scales]
        joules = [s[m]["joules_per_tok_mean"] for s in scales]
        joules_err = [s[m]["joules_per_tok_std"] for s in scales]
        ax1.bar(x + offset, toks, w, yerr=toks_err, label=lbl, color=col, capsize=2.5)
        ax2.bar(x + offset, joules, w, yerr=joules_err, label=lbl, color=col, capsize=2.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("(a) 1B–7B FFN Decode Speed (RTX 4080S)")
    ax1.legend(frameon=False, fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Energy per Token (Joules/tok)")
    ax2.set_title("(b) Real 100 Hz NVML Energy / Token")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    save_fig(fig, "fig4_hw_energy_scaling")


def fig5_surprise_heatmaps(tel: dict):
    val_imgs = np.load("data_cache/val_images.npy")
    # Use distinct ChartQA images [0, 2, 4, 6]
    chosen = [tel["samples"][idx] for idx in [0, 2, 4, 6]]

    fig = plt.figure(figsize=(10.2, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.18)

    im_handle = None
    for i, s in enumerate(chosen):
        ax = fig.add_subplot(gs[0, i])
        img = val_imgs[s["sample_idx"]].transpose(1, 2, 0)
        heat = np.array(s["vis_loops_8x8"]).reshape(8, 8)
        ax.imshow(img)
        im_handle = ax.imshow(heat, cmap="magma", alpha=0.50, extent=(0, 256, 256, 0), interpolation="bilinear", vmin=2.15, vmax=2.60)
        ax.set_title(f"Chart {i+1}: Vis r={s['vis_mean_loop']:.2f} | Txt r={s['txt_mean_loop']:.2f}", fontsize=8.2)
        ax.axis("off")

    cbar_ax = fig.add_axes([0.92, 0.54, 0.015, 0.32])
    fig.colorbar(im_handle, cax=cbar_ax, label="Loop Depth r")

    ax_bot = fig.add_subplot(gs[1, :])
    cols = np.arange(len(tel["usage_ema_text_mean"]))
    ax_bot.plot(cols, tel["usage_ema_text_mean"], "o-", color="#1E88E5", lw=1.4, markersize=3.5, label="Text Minicolumn Usage (Uniform: 0.233–0.272)")
    ax_bot.plot(cols, tel["usage_ema_vision_mean"], "s-", color="#AD1457", lw=1.4, markersize=3.5, label="Vision Minicolumn Usage (8x Specialization: 0.062–0.492)")
    ax_bot.axhline(0.25, color="#555", ls="--", lw=1.0, label="Target Top-K Ratio (0.25)")
    ax_bot.set_xlabel("Cortical Minicolumn Index (0..63, width c=32)")
    ax_bot.set_ylabel("EMA Firing Frequency")
    ax_bot.set_title("Emergent Cross-Modal Minicolumn Specialization in Stage 3 DendriTern")
    ax_bot.legend(frameon=False, loc="upper right", fontsize=8)
    ax_bot.grid(alpha=0.25)

    save_fig(fig, "fig5_surprise_heatmaps")


def fig6_effort_pareto(ab: dict):
    par = ab["effort_pareto"]
    bs = [p["effort_b"] for p in par]
    txt_ppls = [p["val_text_ppl"] for p in par]
    mm_ppls = [p["val_mm_ppl"] for p in par]
    loops = [p["avg_loops"] for p in par]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax1.plot(loops, txt_ppls, "o-", color="#1E88E5", lw=2.0, markersize=6)
    for b, lp, pp in zip(bs, loops, txt_ppls):
        ax1.annotate(f"b={b:.2f}", (lp, pp), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax1.set_xlabel("Average Cortical Loop Depth ($\\bar{r}$)")
    ax1.set_ylabel("Text Validation Perplexity")
    ax1.set_title("(a) Text Perplexity vs. Effort Knob")
    ax1.grid(alpha=0.25)

    ax2.plot(loops, mm_ppls, "s-", color="#2E7D32", lw=2.0, markersize=6)
    for b, lp, pp in zip(bs, loops, mm_ppls):
        ax2.annotate(f"b={b:.2f}", (lp, pp), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax2.set_xlabel("Average Cortical Loop Depth ($\\bar{r}$)")
    ax2.set_ylabel("ChartQA Validation Perplexity")
    ax2.set_title("(b) ChartQA Perplexity vs. Effort Knob")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig6_effort_pareto")


def main():
    fig1_architecture()
    with open("results/hw_energy_benchmarks.json") as f:
        hw = json.load(f)
    fig2_hadamard_paradox(hw)
    fig4_hw_energy_scaling(hw)

    with open("results/ablation_results.json") as f:
        ab = json.load(f)
    fig3_ablation_curves(ab)
    fig6_effort_pareto(ab)

    with open("results/multimodal_telemetry.json") as f:
        tel = json.load(f)
    fig5_surprise_heatmaps(tel)
    print("Generated all 6 figures in paper/figures/")


if __name__ == "__main__":
    main()
