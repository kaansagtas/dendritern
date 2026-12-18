"""Full DendriTern Stage 0->3 Ablation Suite + 3-Seed Micro-Ablations + Multimodal Telemetry."""

import json
import time
from pathlib import Path
import numpy as np
import torch
import pynvml

from dendritern.config import DendriTernConfig
from dendritern.ffn import LookaheadCorticalFFN
from dendritern.model import DendriTernModel
from src.data.multimodal_loader import prepare_data_cache, get_dataloaders
from scripts.train import train_run, evaluate


def run_effort_pareto(ckpt_path: Path, cfg: DendriTernConfig) -> list[dict]:
    device = torch.device("cuda")
    model = DendriTernModel(cfg).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    text_val, mm_val = get_dataloaders("val", batch_size=16, shuffle=False)

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    pareto = []
    for b in [0.0, 0.25, 0.50, 0.75, 1.0]:
        t0 = time.perf_counter()
        m = evaluate(model, text_val, mm_val, device, max_batches=16, effort=b)
        dt = time.perf_counter() - t0
        mw = pynvml.nvmlDeviceGetPowerUsage(h)
        m["effort_b"] = b
        m["eval_time_s"] = dt
        m["est_watts"] = mw / 1000.0
        pareto.append(m)
    return pareto


def dump_multimodal_telemetry(ckpt_path: Path, cfg: DendriTernConfig) -> dict:
    device = torch.device("cuda")
    model = DendriTernModel(cfg).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    val_imgs = np.load("data_cache/val_images.npy")[:8]
    val_txts = np.load("data_cache/val_img_tokens.npy")[:8]

    samples = []
    with torch.no_grad():
        for i in range(len(val_imgs)):
            img_t = torch.from_numpy(val_imgs[i:i+1]).float().to(device) / 127.5 - 1.0
            txt_t = torch.from_numpy(val_txts[i:i+1].astype(np.int64)).to(device)
            out = model(txt_t, images=img_t, return_telemetry=True)
            vis_loops = out["token_loops"][0, :64].cpu().tolist()
            txt_loops = out["token_loops"][0, 64:].cpu().tolist()
            samples.append({
                "sample_idx": i,
                "vis_loops_8x8": vis_loops,
                "vis_mean_loop": float(np.mean(vis_loops)),
                "txt_mean_loop": float(np.mean(txt_loops)),
            })

    ema_text, ema_vision = [], []
    for m in model.modules():
        if isinstance(m, LookaheadCorticalFFN):
            ema_text.append(m.usage_ema_text.cpu().tolist())
            ema_vision.append(m.usage_ema_vision.cpu().tolist())

    return {
        "samples": samples,
        "usage_ema_text_mean": np.mean(ema_text, axis=0).tolist() if ema_text else [],
        "usage_ema_vision_mean": np.mean(ema_vision, axis=0).tolist() if ema_vision else [],
    }


def main():
    prepare_data_cache(text_tokens_target=25_000_000, num_images=2000, seq_len=256)

    results = {"main_stages": [], "three_seed_micro": {}, "effort_pareto": []}

    # 1. Main Stage 0 -> Stage 3 Ablation Ladder (5000 steps @ 16x4 = 16,384 tok/step -> ~82M tok/stage)
    for stage, name in [
        (0, "stage0_dense"),
        (1, "stage1_spatial"),
        (2, "stage2_temporal"),
        (3, "stage3_dendritern"),
    ]:
        cfg = DendriTernConfig(stage=stage)
        res = train_run(name, cfg, max_steps=5000, batch_size=16, grad_accum=4, seed=42, eval_every=500, ckpt_every=1000)
        results["main_stages"].append(res)

    # 2. DendriTern 3-Seed Core Micro-Ablations (1500 steps each, 3 seeds)
    for label, kwargs in [
        ("global_hadamard", {"stage": 1, "hadamard_mode": "global"}),
        ("intra_column_h32", {"stage": 1, "hadamard_mode": "intra_column"}),
        ("naive_early_exit", {"stage": 2, "exit_mode": "naive_early_exit"}),
        ("ced_loop", {"stage": 2, "exit_mode": "ced_loop"}),
        ("stage0_dense", {"stage": 0}),
        ("stage3_full", {"stage": 3}),
    ]:
        seed_runs = []
        for s in [101, 202, 303]:
            cfg = DendriTernConfig(**kwargs)
            r = train_run(f"micro_{label}_s{s}", cfg, max_steps=1500, batch_size=16, grad_accum=4, seed=s, eval_every=750, ckpt_every=1500)
            seed_runs.append(r["final"])
        ppls = [x["val_ppl"] for x in seed_runs]
        results["three_seed_micro"][label] = {
            "runs": seed_runs,
            "ppl_mean": float(np.mean(ppls)),
            "ppl_std": float(np.std(ppls)),
        }

    # 3. Effort Knob Pareto & Multimodal Telemetry on trained Stage 3
    s3_ckpt = Path("checkpoints/stage3_dendritern/latest.pt")
    s3_cfg = DendriTernConfig(stage=3)
    results["effort_pareto"] = run_effort_pareto(s3_ckpt, s3_cfg)
    telemetry = dump_multimodal_telemetry(s3_ckpt, s3_cfg)

    with open("results/ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("results/multimodal_telemetry.json", "w") as f:
        json.dump(telemetry, f, indent=2)
    print("All ablations complete! Saved results/ablation_results.json and results/multimodal_telemetry.json")


if __name__ == "__main__":
    main()
