"""NERVE — lightweight super-resolution for edge devices (vendored, standalone).

Source: Phips/NERVE (Apache-2.0, Philip Hofmann), nerve_arch.py.
5x5 stem conv -> N residual blocks (Conv-ReLU-Conv, no normalization) ->
PixelShuffle head, plus a bicubic base residual.  ~1.8M params at 4x, ~0.7M at 2x.
Weights are ``.safetensors`` files whose metadata carries the hyperparameters.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NerveBlock(nn.Module):
    """Conv-ReLU-Conv residual block. No normalization, no shortcuts."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x)))


class NERVE(nn.Module):
    """5x5 stem -> n_blocks residual blocks -> PixelShuffle head -> + bicubic(x)."""

    def __init__(
        self,
        *,
        in_ch: int = 3,
        out_ch: int = 3,
        dim: int = 64,
        n_blocks: int = 24,
        upscale: int = 4,
    ) -> None:
        super().__init__()
        self.upscale = upscale
        self.stem = nn.Conv2d(in_ch, dim, 5, padding=2, bias=False)
        self.blocks = nn.Sequential(*[NerveBlock(dim) for _ in range(n_blocks)])
        self.upsampler = nn.Sequential(
            nn.Conv2d(dim, out_ch * upscale**2, 3, padding=1, bias=False),
            nn.PixelShuffle(upscale),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        out = self.upsampler(feat + self.blocks(feat))
        base = F.interpolate(x, scale_factor=self.upscale, mode="bicubic", align_corners=False)
        return out + base
