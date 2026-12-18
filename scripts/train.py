"""Turnkey BF16 AMP Training & Evaluation Script for DendriTern (Clean Text/MM Batching + Cosine LR)."""

import math
import time
from pathlib import Path
import pynvml
import torch

from dendritern.config import DendriTernConfig
from dendritern.ffn import LookaheadCorticalFFN
from dendritern.model import DendriTernModel
from dendritern.optim import MuonAdamWHybrid
from src.data.multimodal_loader import get_dataloaders


def cosine_lr_scale(step: int, max_steps: int, warmup_frac: float = 0.05, min_scale: float = 0.1) -> float:
    warmup_steps = max(1, int(warmup_frac * max_steps))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * progress))


def compute_dead_cols_pct(model: DendriTernModel) -> float:
    dead, total = 0, 0
    for m in model.modules():
        if isinstance(m, LookaheadCorticalFFN):
            dead += int((m.usage_ema_text < 0.01).sum().item())
            total += m.usage_ema_text.numel()
    return (100.0 * dead / total) if total > 0 else 0.0


def train_run(
    run_name: str,
    cfg: DendriTernConfig,
    max_steps: int = 5000,
    batch_size: int = 16,
    grad_accum: int = 4,  # 3 text + 1 multimodal per step
    seed: int = 42,
    eval_every: int = 500,
    ckpt_every: int = 1000,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")

    ckpt_dir = Path("checkpoints") / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    model = DendriTernModel(cfg).to(device)
    opt = MuonAdamWHybrid(model, lr_muon=5e-3, lr_adam=5e-4, weight_decay=0.01)

    text_train, mm_train = get_dataloaders("train", batch_size=batch_size, shuffle=True)
    text_val, mm_val = get_dataloaders("val", batch_size=batch_size, shuffle=False)
    text_iter = iter(text_train)
    mm_iter = iter(mm_train)

    start_step = 0
    history = []
    ckpt_path = ckpt_dir / "latest.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_step = ck["step"]
        history = ck.get("history", [])
        print(f"[{run_name}] Resumed from step {start_step}")

    pynvml.nvmlInit()
    nvml_h = pynvml.nvmlDeviceGetHandleByIndex(0)
    total_joules = 0.0
    t_last = time.perf_counter()

    model.train()
    for step in range(start_step, max_steps):
        tau = min(1.0, (step + 1) / max(1, int(0.05 * max_steps)))
        model.set_quant_tau(tau)
        opt.set_lr_scale(cosine_lr_scale(step, max_steps))

        opt.zero_grad()
        loss_accum = 0.0
        for micro in range(grad_accum):
            if (step % 4 == 3) and (micro == grad_accum - 1):
                try:
                    ids, imgs, lbls = next(mm_iter)
                except StopIteration:
                    mm_iter = iter(mm_train)
                    ids, imgs, lbls = next(mm_iter)
                ids = ids.to(device, non_blocking=True)
                imgs_in = imgs.to(device, non_blocking=True)
                lbls_in = lbls.to(device, non_blocking=True)
            else:
                try:
                    ids = next(text_iter)
                except StopIteration:
                    text_iter = iter(text_train)
                    ids = next(text_iter)
                ids = ids.to(device, non_blocking=True)
                imgs_in = None
                lbls_in = ids

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, images=imgs_in, labels=lbls_in)
                loss = out["loss"] / grad_accum
            loss.backward()
            loss_accum += loss.item()

        if not math.isfinite(loss_accum):
            raise RuntimeError(f"[{run_name}] Non-finite loss at step {step+1}: {loss_accum}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        now = time.perf_counter()
        dt = now - t_last
        t_last = now
        mw = pynvml.nvmlDeviceGetPowerUsage(nvml_h)
        total_joules += (mw / 1000.0) * dt

        if (step + 1) % eval_every == 0 or step == max_steps - 1:
            val_metrics = evaluate(model, text_val, mm_val, device)
            val_metrics["step"] = step + 1
            val_metrics["train_loss"] = loss_accum
            val_metrics["total_kj"] = total_joules / 1000.0
            val_metrics["dead_cols_pct"] = compute_dead_cols_pct(model)
            history.append(val_metrics)
            print(
                f"[{run_name}] step {step+1}/{max_steps} | train={loss_accum:.3f} | "
                f"txt_ppl={val_metrics['val_text_ppl']:.2f} | mm_ppl={val_metrics['val_mm_ppl']:.2f} | "
                f"r_bar={val_metrics['avg_loops']:.2f} | dead={val_metrics['dead_cols_pct']:.1f}% | E={val_metrics['total_kj']:.1f} kJ"
            )
            model.train()

        if (step + 1) % ckpt_every == 0 or step == max_steps - 1:
            torch.save({"step": step + 1, "model": model.state_dict(), "history": history}, ckpt_path)

    return {
        "run_name": run_name,
        "stage": cfg.stage,
        "seed": seed,
        "complexity": model.compute_complexity_stats(),
        "final": history[-1] if history else {},
        "history": history,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
    }


@torch.no_grad()
def evaluate(
    model: DendriTernModel,
    text_val,
    mm_val,
    device: torch.device,
    max_batches: int = 16,
    effort: float | None = None,
) -> dict:
    model.eval()
    txt_ce, mm_ce, loops = [], [], []
    for i, ids in enumerate(text_val):
        if i >= max_batches:
            break
        ids = ids.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, images=None, labels=ids, effort_knob=effort)
        txt_ce.append(out["ce_loss"].item())
        loops.append(out["avg_loops"].item())

    for i, (ids, imgs, lbls) in enumerate(mm_val):
        if i >= max_batches:
            break
        ids = ids.to(device)
        imgs = imgs.to(device)
        lbls = lbls.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, images=imgs, labels=lbls, effort_knob=effort)
        mm_ce.append(out["ce_loss"].item())
        loops.append(out["avg_loops"].item())

    m_txt = float(sum(txt_ce) / max(1, len(txt_ce)))
    m_mm = float(sum(mm_ce) / max(1, len(mm_ce)))
    m_comb = 0.75 * m_txt + 0.25 * m_mm
    return {
        "val_text_ce": m_txt,
        "val_text_ppl": math.exp(min(20.0, m_txt)),
        "val_mm_ce": m_mm,
        "val_mm_ppl": math.exp(min(20.0, m_mm)),
        "val_combined_ce": m_comb,
        "val_ppl": math.exp(min(20.0, m_comb)),
        "avg_loops": float(sum(loops) / max(1, len(loops))),
    }
