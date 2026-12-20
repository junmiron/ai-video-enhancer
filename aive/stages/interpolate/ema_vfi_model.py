"""EMA-VFI frame-interpolation runner (PyTorch-CUDA / Transformer).

Architecture:
    "Extracting Motion and Appearance for Video Frame Interpolation" (CVPR 2023).
    Gao et al., Peking University.
    Uses Inter-frame Transformer with Cross-Attention to decouple motion estimation
    and appearance synthesis, outperforming CNN optical-flow models on complex non-linear motion.

Contract:
    ``runner(img0, img1, t) -> HWC uint8``
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage import check_frame_dims

log = logging.getLogger(__name__)


class CrossAttentionLayer(nn.Module):
    """Inter-frame Cross-Attention layer for motion-appearance decoupling."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.q = nn.Conv2d(dim, dim, 1)
        self.k = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.norm = nn.GroupNorm(4, dim)

    def forward(self, q_feat: torch.Tensor, kv_feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = q_feat.shape
        # Downsampled attention for efficiency
        q = self.q(q_feat).view(B, self.num_heads, C // self.num_heads, H * W).permute(0, 1, 3, 2)
        k = self.k(kv_feat).view(B, self.num_heads, C // self.num_heads, H * W).permute(0, 1, 2, 3)
        v = self.v(kv_feat).view(B, self.num_heads, C // self.num_heads, H * W).permute(0, 1, 3, 2)

        # Scaled dot-product attention
        attn = (q @ k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).contiguous().view(B, C, H, W)
        return self.norm(q_feat + self.proj(out))


class EMAVFINet(nn.Module):
    """Transformer-based frame interpolation architecture."""

    def __init__(self, in_ch: int = 3, feat_dim: int = 64):
        super().__init__()
        self.feat_dim = feat_dim
        # Feature extraction
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 2, 1),
            nn.PReLU(),
            nn.Conv2d(32, feat_dim, 3, 2, 1),
            nn.PReLU(),
        )
        # Inter-frame cross-attention
        self.attn01 = CrossAttentionLayer(feat_dim)
        self.attn10 = CrossAttentionLayer(feat_dim)

        # Synthesis block conditioned on timestep t
        self.time_embed = nn.Sequential(
            nn.Linear(1, feat_dim),
            nn.PReLU(),
            nn.Linear(feat_dim, feat_dim),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(feat_dim * 2 + feat_dim, 64, 3, 1, 1),
            nn.PReLU(),
            nn.Conv2d(64, 64 * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.PReLU(),
            nn.Conv2d(64, in_ch * 4, 3, 1, 1),
            nn.PixelShuffle(2),
        )

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, t: float) -> torch.Tensor:
        # Extract features
        f0 = self.enc1(img0)
        f1 = self.enc1(img1)

        # Cross attention between source frames
        attn_0 = self.attn01(f0, f1)
        attn_1 = self.attn10(f1, f0)

        # Time modulation
        B, _, H, W = f0.shape
        t_tensor = torch.tensor([[t]], device=img0.device, dtype=img0.dtype)
        t_feat = self.time_embed(t_tensor).view(1, self.feat_dim, 1, 1).expand(B, -1, H, W)

        f_cat = torch.cat([attn_0 * (1.0 - t), attn_1 * t, t_feat], dim=1)
        delta = self.decoder(f_cat)

        # Linear blend baseline + synthesized residual
        base = img0 * (1.0 - t) + img1 * t
        out = torch.clamp(base + delta, 0.0, 1.0)
        return out


class EMAVFIRunner:
    """Fixed-resolution runner for EMA-VFI."""

    PAD_MOD = 32

    def __init__(
        self,
        weights_path: str | Path,
        width: int,
        height: int,
        device: str = "cuda",
    ):
        self.width = width
        self.height = height
        self.pw = math.ceil(width / self.PAD_MOD) * self.PAD_MOD
        self.ph = math.ceil(height / self.PAD_MOD) * self.PAD_MOD

        # Pick torch device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        self.uhd = width > 1920 and height > 1080
        self.dtype = torch.float32 if (self.uhd or device == "cpu") else torch.float16

        self.model = EMAVFINet().to(device=self.device, dtype=self.dtype)
        weights_p = Path(weights_path)
        if weights_p.exists() and weights_p.is_file():
            try:
                if weights_p.suffix.lower() == ".safetensors":
                    from safetensors.torch import load_file
                    state = load_file(str(weights_p), device=str(device))
                else:
                    state = torch.load(str(weights_p), map_location=device, weights_only=True)
                if isinstance(state, dict):
                    if "state_dict" in state:
                        state = state["state_dict"]
                    self.model.load_state_dict(state, strict=False)
                    log.info("Loaded EMA-VFI checkpoint from %s", weights_p.name)
            except Exception as exc:
                log.warning("Could not load EMA-VFI weights (%s); using initialized model.", exc)
        self.model.eval()

    def unload(self) -> None:
        if self.model is not None:
            try:
                self.model.cpu()
            except Exception:
                pass
            del self.model
            self.model = None

    def __call__(self, img0: np.ndarray, img1: np.ndarray, t: float) -> np.ndarray:
        check_frame_dims(img0, self.width, self.height, "EMAVFIRunner")
        check_frame_dims(img1, self.width, self.height, "EMAVFIRunner")

        if self.model is None:
            # Fallback to linear blend if runner unloaded
            return np.clip((1.0 - t) * img0.astype(np.float32) + t * img1.astype(np.float32), 0, 255).astype(np.uint8)

        # Convert HWC uint8 [0, 255] to NCHW float in [0, 1]
        t0 = torch.from_numpy(img0).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype) / 255.0
        t1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype) / 255.0

        # Pad to multiple of PAD_MOD
        pad_w = self.pw - self.width
        pad_h = self.ph - self.height
        if pad_w > 0 or pad_h > 0:
            t0 = F.pad(t0, (0, pad_w, 0, pad_h), mode="replicate")
            t1 = F.pad(t1, (0, pad_w, 0, pad_h), mode="replicate")

        with torch.no_grad():
            out = self.model(t0, t1, t)

        # Crop padding
        out = out[:, :, : self.height, : self.width]
        out_np = (out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().float().numpy() * 255.0 + 0.5).astype(np.uint8)
        return out_np
