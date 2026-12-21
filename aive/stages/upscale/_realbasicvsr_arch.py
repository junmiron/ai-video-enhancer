"""RealBasicVSR (x4) — recurrent real-world video super-resolution, standalone.

Source: OpenMMLab MMEditing/MMagic (Apache-2.0), basicvsr_net.py +
real_basicvsr_net.py.  Reuses the MMEditing-lineage helpers already vendored
for BasicVSR++ (``_basicvsr_pp_arch``) — identical key layout:
flow_warp, PixelShufflePack, ResidualBlocksWithInputConv, SPyNet.

Network: an image-cleaning module (up to 3 residual passes until the cleaning
residue drops below ``dynamic_refine_thres``) followed by BasicVSR (bidirectional
feature propagation with SPyNet optical flow, 20 residual blocks per branch,
x4 PixelShuffle upsampling).  The released checkpoint stores EMA weights under
``generator_ema.`` (inference weights; ``is_use_ema=True`` in the official config).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ._basicvsr_pp_arch import (
    PixelShufflePack,
    ResidualBlocksWithInputConv,
    SPyNet,
    flow_warp,
)


class BasicVSRNet(nn.Module):
    """BasicVSR: bidirectional propagation + SPyNet flow warping, x4 output."""

    def __init__(self, mid_channels: int = 64, num_blocks: int = 30) -> None:
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = SPyNet()
        self.backward_resblocks = ResidualBlocksWithInputConv(mid_channels + 3, mid_channels, num_blocks)
        self.forward_resblocks = ResidualBlocksWithInputConv(mid_channels + 3, mid_channels, num_blocks)
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 1, 1, 0, bias=True)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, upsample_kernel=3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, upsample_kernel=3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def compute_flow(self, lrs: torch.Tensor):
        n, t, c, h, w = lrs.size()
        lrs_1 = lrs[:, :-1, :, :, :].reshape(-1, c, h, w)
        lrs_2 = lrs[:, 1:, :, :, :].reshape(-1, c, h, w)
        flows_backward = self.spynet(lrs_1, lrs_2).view(n, t - 1, 2, h, w)
        flows_forward = self.spynet(lrs_2, lrs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def forward(self, lrs: torch.Tensor) -> torch.Tensor:
        n, t, c, h, w = lrs.size()
        flows_forward, flows_backward = self.compute_flow(lrs)

        # backward-time propagation
        outputs = []
        feat_prop = lrs.new_zeros(n, self.mid_channels, h, w)
        for i in range(t - 1, -1, -1):
            if i < t - 1:  # no warping required for the last timestep
                flow = flows_backward[:, i, :, :, :]
                feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1))
            feat_prop = torch.cat([lrs[:, i, :, :, :], feat_prop], dim=1)
            feat_prop = self.backward_resblocks(feat_prop)
            outputs.append(feat_prop)
        outputs = outputs[::-1]

        # forward-time propagation and upsampling
        feat_prop = torch.zeros_like(feat_prop)
        for i in range(0, t):
            lr_curr = lrs[:, i, :, :, :]
            if i > 0:  # no warping required for the first timestep
                flow = flows_forward[:, i - 1, :, :, :]
                feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1))
            feat_prop = torch.cat([lr_curr, feat_prop], dim=1)
            feat_prop = self.forward_resblocks(feat_prop)

            out = torch.cat([outputs[i], feat_prop], dim=1)
            out = self.lrelu(self.fusion(out))
            out = self.lrelu(self.upsample1(out))
            out = self.lrelu(self.upsample2(out))
            out = self.lrelu(self.conv_hr(out))
            out = self.conv_last(out)
            out = out + self.img_upsample(lr_curr)
            outputs[i] = out

        return torch.stack(outputs, dim=1)


class RealBasicVSRNet(nn.Module):
    """RealBasicVSR: image cleaning (iterative residual) + BasicVSR, x4 only."""

    def __init__(
        self,
        mid_channels: int = 64,
        num_propagation_blocks: int = 20,
        num_cleaning_blocks: int = 20,
        dynamic_refine_thres: int = 5,
        is_sequential_cleaning: bool = False,
    ) -> None:
        super().__init__()
        # 5/255 is the threshold the upstream config recommends for testing
        # ("change to 5 for test"; training used 255 = one cleaning pass).
        self.dynamic_refine_thres = dynamic_refine_thres / 255.0
        self.is_sequential_cleaning = is_sequential_cleaning

        self.image_cleaning = nn.Sequential(
            ResidualBlocksWithInputConv(3, mid_channels, num_cleaning_blocks),
            nn.Conv2d(mid_channels, 3, 3, 1, 1, bias=True),
        )
        self.basicvsr = BasicVSRNet(mid_channels, num_propagation_blocks)

    def forward(self, lqs: torch.Tensor, return_lqs: bool = False):
        n, t, c, h, w = lqs.size()

        for _ in range(0, 3):  # at most 3 cleaning passes, determined empirically
            if self.is_sequential_cleaning:
                residues = []
                for i in range(0, t):
                    residue_i = self.image_cleaning(lqs[:, i, :, :, :])
                    lqs[:, i, :, :, :] = lqs[:, i, :, :, :] + residue_i
                    residues.append(residue_i)
                residues = torch.stack(residues, dim=1)
            else:  # time -> batch, then apply cleaning at once
                lqs = lqs.view(-1, c, h, w)
                residues = self.image_cleaning(lqs)
                lqs = (lqs + residues).view(n, t, c, h, w)

            if torch.mean(torch.abs(residues)) < self.dynamic_refine_thres:
                break

        outputs = self.basicvsr(lqs)
        if return_lqs:
            return outputs, lqs
        return outputs
