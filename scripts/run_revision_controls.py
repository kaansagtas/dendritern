"""Missing Empirical Controls for DendriTern Revision:
1. Iso-Active-FLOP Dense BF16 Baseline (stage0_iso_flop: 3 layers, 12.58M active params, 25.17 MFLOPs/tok)
2. Best-Step vs Final-Step ChartQA PPL + Top-1 / Top-5 Next-Token Accuracy (%) across all stages
3. End-to-End PyTorch-Eager Full-Model Inference & 100 Hz NVML Energy (Stage 0 vs Iso-FLOP vs Stage 3)
4. Real 4K-Context Peak VRAM Stress Test (seq_len=4096, B=1)
"""

import json
import time
from pathlib import Path
import numpy as np
import pynvml
import torch

from dendritern.config import DendriTernConfig
from dendritern.model import DendriTernModel
from src.data.multimodal_loader import get_dataloaders
from scripts.train import train_run


@torch.no_grad()
def eval_topk_accuracy(ckpt_path: Path, cfg: DendriTernConfig, max_batches: int = 16) -> dict:
    device = torch.device("cuda")
    model = DendriTernModel(cfg).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    text_val, mm_val = get_dataloaders("val", batch_size=16, shuffle=False)

    def _acc(loader, is_mm: bool):
        t1, t5, total = 0, 0, 0
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            if is_mm:
                ids, imgs, lbls = batch
                ids, imgs, lbls = ids.to(device), imgs.to(device), lbls.to(device)
            else:
                ids = batch.to(device)
                imgs, lbls = None, ids

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, images=imgs)
            logits = out["logits"][:, -lbls.shape[1] :, :]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = lbls[:, 1:].contiguous()
            valid = shift_labels != -100
            if not valid.any():
                continue
            flat_l = shift_logits[valid]
            flat_y = shift_labels[valid]
            top5 = flat_l.topk(5, dim=-1).indices
            t1 += int((top5[:, 0] == flat_y).sum().item())
            t5 += int((top5 == flat_y.unsqueeze(-1)).any(dim=-1).sum().item())
            total += int(flat_y.numel())
        return 100.0 * t1 / max(1, total), 100.0 * t5 / max(1, total)

    txt_t1, txt_t5 = _acc(text_val, False)
    mm_t1, mm_t5 = _acc(mm_val, True)
    return {
        "text_top1_pct": txt_t1,
        "text_top5_pct": txt_t5,
        "mm_top1_pct": mm_t1,
        "mm_top5_pct": mm_t5,
    }


@torch.no_grad()
def bench_e2e_pytorch(ckpt_path: Path, cfg: DendriTernConfig, trials: int = 5) -> dict:
    device = torch.device("cuda")
    model = DendriTernModel(cfg).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (16, 256), device=device)

    for _ in range(3):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(ids)
    torch.cuda.synchronize()

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    tok_s_list, j_list = [], []
    for _ in range(trials):
        samples_w = []
        iters = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < 1.5:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(ids)
            iters += 1
            samples_w.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        toks = iters * 16 * 256
        avg_w = float(np.mean(samples_w))
        tok_s_list.append(toks / dt)
        j_list.append((avg_w * dt) / toks)

    return {
        "tok_per_s_mean": float(np.mean(tok_s_list)),
        "tok_per_s_std": float(np.std(tok_s_list)),
        "joules_per_tok_mean": float(np.mean(j_list)),
        "joules_per_tok_std": float(np.std(j_list)),
    }


@torch.no_grad()
def bench_4k_vram(cfg: DendriTernConfig) -> float:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = DendriTernModel(cfg).to(device).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 4096), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(ids)
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del model
    torch.cuda.empty_cache()
    return peak_gb


def main():
    # 1. Train Iso-Active-FLOP Dense BF16 Baseline (3 layers -> 12.58M active, 25.17 MFLOPs/tok)
    iso_cfg = DendriTernConfig(stage=0, total_dense_layers=3)
    iso_res = train_run(
        "stage0_iso_flop",
        iso_cfg,
        max_steps=5000,
        batch_size=16,
        grad_accum=4,
        seed=42,
        eval_every=500,
        ckpt_every=1000,
    )

    # 2. Best-vs-Final & Top-1/Top-5 Accuracy across all 5 stages
    with open("results/ablation_results.json") as f:
        ab = json.load(f)

    stage_entries = [
        ("stage0_dense", DendriTernConfig(stage=0), ab["main_stages"][0]),
        ("stage0_iso_flop", iso_cfg, iso_res),
        ("stage1_spatial", DendriTernConfig(stage=1), ab["main_stages"][1]),
        ("stage2_temporal", DendriTernConfig(stage=2), ab["main_stages"][2]),
        ("stage3_dendritern", DendriTernConfig(stage=3), ab["main_stages"][3]),
    ]

    summary = []
    for name, cfg, res in stage_entries:
        ckpt = Path("checkpoints") / name / "latest.pt"
        acc = eval_topk_accuracy(ckpt, cfg)
        hist = res["history"]
        best_mm = min(hist, key=lambda x: x["val_mm_ppl"])
        best_txt = min(hist, key=lambda x: x["val_text_ppl"])
        summary.append({
            "name": name,
            "complexity": res["complexity"],
            "final": res["final"],
            "best_mm_ppl": best_mm["val_mm_ppl"],
            "best_mm_step": best_mm["step"],
            "best_txt_ppl": best_txt["val_text_ppl"],
            "best_txt_step": best_txt["step"],
            "accuracy": acc,
        })

    # 3. End-to-End PyTorch-Eager Inference & 4K VRAM
    e2e = {
        "stage0_dense": bench_e2e_pytorch(Path("checkpoints/stage0_dense/latest.pt"), DendriTernConfig(stage=0)),
        "stage0_iso_flop": bench_e2e_pytorch(Path("checkpoints/stage0_iso_flop/latest.pt"), iso_cfg),
        "stage3_dendritern": bench_e2e_pytorch(Path("checkpoints/stage3_dendritern/latest.pt"), DendriTernConfig(stage=3)),
    }
    vram_4k = {
        "stage0_dense_4k_gb": bench_4k_vram(DendriTernConfig(stage=0)),
        "stage3_dendritern_4k_gb": bench_4k_vram(DendriTernConfig(stage=3)),
    }

    out = {
        "iso_flop_run": iso_res,
        "stage_summary": summary,
        "e2e_pytorch_eager": e2e,
        "vram_4k": vram_4k,
    }
    with open("results/revision_controls.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved results/revision_controls.json")


if __name__ == "__main__":
    main()
