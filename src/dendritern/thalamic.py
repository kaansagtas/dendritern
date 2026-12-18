import torch
import torch.nn as nn

from .config import DendriTernConfig


class ThalamicMultimodalInput(nn.Module):
    """Encoder-Free Unified Multimodal Input Stem (inspired by Gemma 4 12B + DeepSeek-V4.1):
    - Text tokens -> standard embedding
    - Raw 256x256 RGB images -> 16x16 patches + 2x2 pixel-unshuffle -> 64 visual tokens
      projected linearly into shared cortical space d_model.
    - Modality-specific RMSNorm + modality_ids (0=text, 1=vision).
    """

    def __init__(self, config: DendriTernConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.patch_size = config.patch_size
        self.unshuffle = config.unshuffle_factor
        self.raw_patch_dim = 3 * (config.patch_size ** 2) * (config.unshuffle_factor ** 2)  # 3072

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.vision_proj = nn.Linear(self.raw_patch_dim, config.d_model, bias=False)
        self.vision_pos_emb = nn.Parameter(torch.randn(1, 64, config.d_model) * 0.02)

        self.norm_text = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_vision = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)

    def patchify_and_unshuffle(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B_img, 3, 256, 256) -> (B_img, 64, 3072)."""
        B, C, H, W = images.shape
        p = self.patch_size
        u = self.unshuffle
        # (B, C, H//p, p, W//p, p) -> (B, H//p, W//p, C*p*p)
        gh, gw = H // p, W // p
        x = images.view(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(B, gh, gw, C * p * p)
        # 2x2 pixel-unshuffle: (B, gh//u, u, gw//u, u, D) -> (B, (gh//u)*(gw//u), u*u*D)
        x = x.view(B, gh // u, u, gw // u, u, C * p * p).permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(B, (gh // u) * (gw // u), self.raw_patch_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        images: torch.Tensor | None = None,
        image_insert_pos: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (embeddings, modality_ids) where modality_ids: 0=text, 1=vision."""
        text_emb = self.norm_text(self.token_emb(input_ids))
        B, T, D = text_emb.shape
        modality_ids = torch.zeros(B, T, dtype=torch.long, device=input_ids.device)

        if images is None:
            return text_emb, modality_ids

        vis_raw = self.patchify_and_unshuffle(images.to(text_emb.dtype))
        vis_emb = self.norm_vision(self.vision_proj(vis_raw) + self.vision_pos_emb.to(text_emb.dtype))
        Nv = vis_emb.shape[1]
        vis_mod = torch.ones(B, Nv, dtype=torch.long, device=input_ids.device)

        if image_insert_pos is None:
            # Prepend visual tokens before text tokens
            emb = torch.cat([vis_emb, text_emb], dim=1)
            mod = torch.cat([vis_mod, modality_ids], dim=1)
        else:
            emb = torch.cat([text_emb[:, :image_insert_pos], vis_emb, text_emb[:, image_insert_pos:]], dim=1)
            mod = torch.cat([modality_ids[:, :image_insert_pos], vis_mod, modality_ids[:, image_insert_pos:]], dim=1)

        return emb, mod
