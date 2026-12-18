"""Compact Multimodal (Text + Reasoning + Image-Text) Dataset Loader & Cache."""

import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from datasets import load_dataset
from transformers import AutoTokenizer


CACHE_DIR = Path("data_cache")


def get_tokenizer():
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    return tok


def prepare_data_cache(
    text_tokens_target: int = 25_000_000,
    num_images: int = 4000,
    seq_len: int = 256,
) -> None:
    """Download and cache compact local shards for fast, zero-bottleneck GPU training."""
    CACHE_DIR.mkdir(exist_ok=True)
    text_path = CACHE_DIR / "train_text.npy"
    val_text_path = CACHE_DIR / "val_text.npy"
    img_path = CACHE_DIR / "train_images.npy"
    img_txt_path = CACHE_DIR / "train_img_tokens.npy"
    val_img_path = CACHE_DIR / "val_images.npy"
    val_img_txt_path = CACHE_DIR / "val_img_tokens.npy"

    if all(p.exists() for p in [text_path, val_text_path, img_path, img_txt_path, val_img_path, val_img_txt_path]):
        print("Data cache already exists.")
        return

    tok = get_tokenizer()
    if not (text_path.exists() and val_text_path.exists()):
        print("Streaming FineWeb-Edu + GSM8K text/reasoning tokens...")
        all_ids: list[int] = []

        # 1. FineWeb-Edu
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in ds_fw:
            ids = tok.encode(row["text"], add_special_tokens=False)
            all_ids.extend(ids + [tok.eos_token_id])
            if len(all_ids) >= int(text_tokens_target * 0.85):
                break

        # 2. GSM8K reasoning
        ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
        for row in ds_gsm:
            txt = f"Question: {row['question']}\nAnswer: {row['answer']}"
            ids = tok.encode(txt, add_special_tokens=False)
            all_ids.extend(ids + [tok.eos_token_id])
            if len(all_ids) >= text_tokens_target:
                break

        arr = np.array(all_ids[: (len(all_ids) // seq_len) * seq_len], dtype=np.uint16).reshape(-1, seq_len)
        n_val = max(128, int(len(arr) * 0.02))
        np.save(val_text_path, arr[:n_val])
        np.save(text_path, arr[n_val:])
        print(f"Saved text shards: train={arr[n_val:].shape}, val={arr[:n_val].shape}")

    if not (img_path.exists() and img_txt_path.exists() and val_img_path.exists() and val_img_txt_path.exists()):
        # 3. Multimodal Image-Text (ChartQA)
        print(f"Downloading {num_images} ChartQA multimodal image-text pairs...")
        ds_mm = load_dataset("HuggingFaceM4/ChartQA", split="train", streaming=True)
        imgs_list, txts_list = [], []
        for row in ds_mm:
            img = row["image"].convert("RGB").resize((256, 256), Image.BILINEAR)
            img_np = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)  # (3, 256, 256)
            q = row.get("query", "")
            a = row.get("label", [""])[0] if isinstance(row.get("label"), list) else str(row.get("label", ""))
            txt = f"Chart Question: {q}\nAnswer: {a}"
            ids = tok.encode(txt, add_special_tokens=False)[:seq_len]
            if len(ids) < seq_len:
                ids = ids + [tok.eos_token_id] * (seq_len - len(ids))
            imgs_list.append(img_np)
            txts_list.append(np.array(ids, dtype=np.uint16))
            if len(imgs_list) >= num_images:
                break

        imgs_arr = np.stack(imgs_list, axis=0)
        txts_arr = np.stack(txts_list, axis=0)
        n_val_mm = max(64, int(len(imgs_arr) * 0.05))
        np.save(val_img_path, imgs_arr[:n_val_mm])
        np.save(val_img_txt_path, txts_arr[:n_val_mm])
        np.save(img_path, imgs_arr[n_val_mm:])
        np.save(img_txt_path, txts_arr[n_val_mm:])
        print(f"Saved multimodal shards: train={imgs_arr[n_val_mm:].shape}, val={imgs_arr[:n_val_mm].shape}")


class TextDataset(Dataset):
    """Pure text + reasoning dataset (no dummy black images)."""

    def __init__(self, split: str = "train"):
        prefix = "train" if split == "train" else "val"
        self.text = np.load(CACHE_DIR / f"{prefix}_text.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.text[idx].astype(np.int64))


class ChartQADataset(Dataset):
    """Pure multimodal ChartQA image + text dataset."""

    def __init__(self, split: str = "train"):
        prefix = "train" if split == "train" else "val"
        self.imgs = np.load(CACHE_DIR / f"{prefix}_images.npy", mmap_mode="r")
        self.img_txts = np.load(CACHE_DIR / f"{prefix}_img_tokens.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int):
        ids = torch.from_numpy(self.img_txts[idx].astype(np.int64))
        img = torch.from_numpy(self.imgs[idx].copy()).float() / 127.5 - 1.0
        labels = ids.clone()
        eos_positions = (ids == 50256).nonzero(as_tuple=False)
        if eos_positions.numel() > 0:
            first_eos = int(eos_positions[0].item())
            if first_eos + 1 < labels.shape[0]:
                labels[first_eos + 1 :] = -100
        return ids, img, labels


def get_dataloaders(split: str = "train", batch_size: int = 16, shuffle: bool = True) -> tuple[DataLoader, DataLoader]:
    text_ds = TextDataset(split=split)
    mm_ds = ChartQADataset(split=split)
    text_loader = DataLoader(text_ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True, drop_last=True)
    mm_loader = DataLoader(mm_ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True, drop_last=True)
    return text_loader, mm_loader
