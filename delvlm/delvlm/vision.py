"""Vision backends: CLIP ViT-L/14-336 (LLaVA-1.5) and MobileNetV5-300M (Gemma 3n's encoder, timm), both frozen.

Each backend gives DelVLM a square "base grid" once per image, and turns it into n tokens per budget:

  CLIP   grid = projector(penultimate-layer patch features), 24 x 24 = 576;
         tokens(n) = M3 avg-pool of the projected grid (project then pool, as M3)
  MNv5   grid = the MSFA fused map before its pooling and norm: stride-16 and stride-32 features, the coarser one
         upsampled (nearest), concatenated, one UIR block; (S/16)^2 positions, 2048 ch (48 x 48 = 2304 at 768 px)
         tokens(n) = projector(msfa.norm(avg-pool to sqrt(n) x sqrt(n)))

Gemma 3n always uses MSFA's fixed 16 x 16 = 256 output (input 256, 512 or 768 px changes detail and compute, not the
token count). The MSFA ends with an avg-pool to that 16 x 16 grid followed by a per-position channel RMSNorm, so pooling
the same fused map to other divisors of its side is the encoder's own operation at another factor: at 768 px the
budgets 2304/576/256/144/64/36/16/9/4/1 are all exact, and n = 256 reproduces timm's forward_features bit for bit
(tests/test_vision.py). No encoder weight changes.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CLIP_DEFAULT = "openai/clip-vit-large-patch14-336"
MNV5_DEFAULT = "timm/mobilenetv5_300m.gemma3n"


def is_mnv5(vision_name: str) -> bool:
    return "mobilenetv5" in vision_name.lower()


class MNv5ImageProcessor:
    """timm's data config for the Gemma 3n weights: bicubic resize to S x S, pixels in [0, 1] (mean 0, std 1)."""

    def __init__(self, size: int = 768):
        self.size = size
        self.image_mean = (0.0, 0.0, 0.0)  # LLaVA pads to square with the mean colour: black here

    def __call__(self, img: Image.Image, return_tensors: str = "pt"):
        img = img.convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(self.size, self.size, 3)
        return {"pixel_values": (x.permute(2, 0, 1).float() / 255.0)[None]}


class CLIPProcessorWrap:
    def __init__(self, vision_name: str):
        from transformers import CLIPImageProcessor
        self.p = CLIPImageProcessor.from_pretrained(vision_name)
        self.image_mean = self.p.image_mean
        self.size = self.p.crop_size["height"]

    def __call__(self, img, return_tensors: str = "pt"):
        return self.p(img, return_tensors=return_tensors)


def make_image_processor(vision_name: str = CLIP_DEFAULT, vision_res: Optional[int] = None):
    if is_mnv5(vision_name):
        return MNv5ImageProcessor(vision_res or 768)
    return CLIPProcessorWrap(vision_name)


def load_mnv5(vision_name: str = MNV5_DEFAULT, pretrained: bool = True):
    import timm
    name = vision_name.split("/", 1)[1] if vision_name.startswith("timm/") else vision_name
    return timm.create_model(name, pretrained=pretrained, num_classes=0)


class MNv5Tower(nn.Module):
    """Frozen MobileNetV5 with the MSFA split at its pooling: fused(x) -> (B, side*side, C), pooled_tokens(...)."""

    def __init__(self, model: nn.Module, image_size: int = 768):
        super().__init__()
        assert getattr(model, "msfa", None) is not None, "MobileNetV5 without MSFA"
        self.m = model
        self.image_size = image_size
        self.hidden_size = model.num_features

    @property
    def dtype(self):
        return next(self.m.parameters()).dtype

    def fused(self, x: torch.Tensor) -> torch.Tensor:
        m, inter, idx = self.m, [], 0
        x = m.conv_stem(x)
        if idx in m.msfa_indices:
            inter.append(x)
        for blk in m.blocks:
            idx += 1
            x = blk(x)
            if idx in m.msfa_indices:
                inter.append(x)
        msfa = m.msfa
        hi = inter[0].shape[-2:]
        inter = [F.interpolate(t, size=hi, mode=msfa.interpolation_mode)
                 if t.shape[-2] < hi[0] or t.shape[-1] < hi[1] else t for t in inter]
        y = msfa.ffn(torch.cat(inter, 1))  # (B, C, side, side), before MSFA's pool and norm
        return y.flatten(2).transpose(1, 2)

    def pooled(self, grid: torch.Tensor, n: int) -> torch.Tensor:
        """(B, L, C) fused grid -> (B, n, C): avg-pool to sqrt(n) x sqrt(n), then MSFA's RMSNorm."""
        B, L, C = grid.shape
        side, s = int(math.isqrt(L)), int(math.isqrt(n))
        assert side * side == L and s * s == n and side % s == 0, f"{n} tokens is not a pooling of a {side}^2 grid"
        g = grid.transpose(1, 2).reshape(B, C, side, side)
        if s != side:
            g = F.avg_pool2d(g, kernel_size=side // s, stride=side // s)
        return self.m.msfa.norm(g).flatten(2).transpose(1, 2)
