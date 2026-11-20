"""Hybrid Attention Transformer (HAT) for Image and Video Super-Resolution.

Reference:
    "Activating More Pixels in Image Super-Resolution with Hybrid Attention Transformer"
    Chen et al., CVPR 2023 (XPixelGroup).
    Combines channel attention with window-based self-attention for superior detail recovery.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition [B, H, W, C] into [B * num_windows, window_size, window_size, C]."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """Reverse windows back to [B, H, W, C]."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class ChannelAttention(nn.Module):
    """Channel attention block with global average pooling."""

    def __init__(self, num_feat: int, squeeze_factor: int = 16):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.attention(x)
        return x * y


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention (W-MSA)."""

    def __init__(self, dim: int, window_size: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


class HAB(nn.Module):
    """Hybrid Attention Block: integrates Window Self-Attention with Channel Attention."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 16, mlp_ratio: float = 2.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads)
        self.ca = ChannelAttention(dim)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor, x_size: tuple[int, int]) -> torch.Tensor:
        H, W = x_size
        B, L, C = x.shape

        shortcut = x
        x_norm = self.norm1(x)
        x_img = x_norm.view(B, H, W, C)

        # Pad to window_size multiples
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x_padded = F.pad(x_img, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x_padded.shape

        # Window partition & attention
        x_windows = window_partition(x_padded, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows)

        # Reverse & crop
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)
        if pad_r > 0 or pad_b > 0:
            shifted_x = shifted_x[:, :H, :W, :].contiguous()

        x_attn = shifted_x.view(B, H * W, C)

        # Channel attention in parallel
        x_ca = self.ca(x_img.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).view(B, H * W, C)

        x = shortcut + x_attn + x_ca
        x = x + self.mlp(self.norm2(x))
        return x


class RHAG(nn.Module):
    """Residual Hybrid Attention Group (RHAG)."""

    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int = 16):
        super().__init__()
        self.blocks = nn.ModuleList([
            HAB(dim=dim, num_heads=num_heads, window_size=window_size)
            for _ in range(depth)
        ])
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x: torch.Tensor, x_size: tuple[int, int]) -> torch.Tensor:
        H, W = x_size
        B, C, _, _ = x.shape
        feat = x.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            feat = blk(feat, x_size)
        res = feat.transpose(1, 2).view(B, C, H, W)
        return x + self.conv(res)


class HAT(nn.Module):
    """Hybrid Attention Transformer for Super-Resolution (x2, x3, x4)."""

    def __init__(
        self,
        in_chans: int = 3,
        num_feat: int = 64,
        depths: tuple[int, ...] = (6, 6, 6, 6),
        num_heads: tuple[int, ...] = (6, 6, 6, 6),
        window_size: int = 16,
        upscale: int = 4,
    ):
        super().__init__()
        self.upscale = upscale
        self.window_size = window_size
        self.conv_first = nn.Conv2d(in_chans, num_feat, 3, 1, 1)

        self.groups = nn.ModuleList([
            RHAG(dim=num_feat, depth=depths[i], num_heads=num_heads[i], window_size=window_size)
            for i in range(len(depths))
        ])
        self.conv_after_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Upsampler
        if upscale == 4:
            self.upsampler = nn.Sequential(
                nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1),
                nn.PixelShuffle(2),
            )
        elif upscale in (2, 3):
            self.upsampler = nn.Sequential(
                nn.Conv2d(num_feat, num_feat * (upscale**2), 3, 1, 1),
                nn.PixelShuffle(upscale),
            )
        else:
            self.upsampler = nn.Identity()

        self.conv_last = nn.Conv2d(num_feat, in_chans, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2], x.shape[3]
        feat = self.conv_first(x)
        res = feat
        for group in self.groups:
            res = group(res, (H, W))
        res = self.conv_after_body(res)
        feat = feat + res
        out = self.conv_last(self.upsampler(feat))
        return out
