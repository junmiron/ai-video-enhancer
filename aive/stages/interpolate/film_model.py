"""FILM (Frame Interpolation for Large Motion) runner — official TorchScript model.

Reference: "FILM: Frame Interpolation for Large Motion" (ECCV 2022), Reda et al.,
Google Research.  The weights are the official FILM checkpoint exported to
TorchScript by dajes/frame-interpolation-pytorch (``film_net_fp16.pt`` /
``film_net_fp32.pt``); there is no home-grown fallback — a missing or foreign
checkpoint raises instead of silently interpolating with random weights.

Model contract (verified against the checkpoint's TorchScript schema):
    ``forward(x0, x1, batch_dt) -> image``
    x0/x1: (B, 3, H, W) RGB float in [0, 1]; H, W multiples of 64 (pyramid depth 7).
    batch_dt: (B, 1) in [0, 1].  Output: (B, 3, H, W) RGB in [0, 1].

VRAM on a 32 GB card (measured, RTX 5090; padded dims):
    fp16: 1080p 2.9 GiB · 1440p 5.1 GiB · 4K 11.3 GiB   (~1.46 KB per padded pixel)
    fp32: 1080p 5.7 GiB · 4K 22.6 GiB and ~20x slower at 4K
The GPU path therefore always runs fp16 (the fp16 checkpoint is native; an fp32
checkpoint is downcast).  When the estimated full-frame peak would exceed the
current VRAM budget, the runner switches to spatial tiling (64-px-aligned tiles,
64-px context overlap, feathered partition-of-unity blend) so FILM keeps
working on a partially-occupied 32 GB GPU or above 4K; a CUDA OOM at full
frame also falls back to tiling.

Contract:
    ``runner(img0, img1, t) -> HWC uint8`` (BGR, matching the pipeline).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from ..upscale.tiling import apply_edge_floor, blend_into, feather_mask, plan_tiles
from .stage import check_frame_dims

log = logging.getLogger(__name__)

PAD_MOD = 64  # FILM's 7-level pyramid needs both dimensions divisible by 64
FILM_TILE_OVERLAP = 64  # context px per tile edge (large-motion flows need context)

# Measured fp16 peak activation memory per padded input pixel (+ small fixed cost).
_BYTES_PER_PIXEL = 1500.0
_FIXED_OVERHEAD_BYTES = 64 * 2**20
# Fraction of *currently free* VRAM a full-frame (or one tile's) call may use.
_VRAM_BUDGET_FRACTION = 0.65


def _pad_to_mod64(img: np.ndarray) -> np.ndarray:
    """Edge-replicate pad an HWC image up to multiples of PAD_MOD."""
    h, w = img.shape[:2]
    ph = math.ceil(h / PAD_MOD) * PAD_MOD
    pw = math.ceil(w / PAD_MOD) * PAD_MOD
    if ph == h and pw == w:
        return img
    return np.pad(img, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")


def estimate_vram_bytes(height: int, width: int) -> int:
    """Estimated peak GPU memory (bytes) for one full-frame FILM call."""
    ph = math.ceil(height / PAD_MOD) * PAD_MOD
    pw = math.ceil(width / PAD_MOD) * PAD_MOD
    return int(_FIXED_OVERHEAD_BYTES + _BYTES_PER_PIXEL * ph * pw)


class FILMRunner:
    """Fixed-resolution FILM runner: ``runner(img0, img1, t) -> HWC uint8``."""

    def __init__(
        self,
        weights_path: str | Path,
        width: int,
        height: int,
        device: str = "cuda",
    ):
        self.width = int(width)
        self.height = int(height)
        self.pw = math.ceil(self.width / PAD_MOD) * PAD_MOD
        self.ph = math.ceil(self.height / PAD_MOD) * PAD_MOD

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32

        self.jit_model: Optional[torch.jit.ScriptModule] = None
        # None -> full-frame inference; an int -> tile cover side (multiple of PAD_MOD).
        self._tile_cover: Optional[int] = None

        weights_p = Path(weights_path) if weights_path else None
        if weights_p is None or not weights_p.is_file():
            raise FileNotFoundError(
                f"FILM checkpoint not found: {weights_path!r}. Expected the official TorchScript export "
                "(film_net_fp16.pt / film_net_fp32.pt)."
            )
        self._load_torchscript(weights_p)
        self._plan_inference_mode()

    # -- loading ---------------------------------------------------------------

    def _load_torchscript(self, weights_p: Path) -> None:
        try:
            model = torch.jit.load(str(weights_p), map_location="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"FILM checkpoint {weights_p.name} is not a loadable TorchScript module: {exc}"
            ) from exc
        model.eval()
        if self.device == "cuda":
            # Always fp16 on GPU: measured 11.3 GiB at 4K vs 22.6 GiB fp32 (which
            # is also ~20x slower there).  The fp16 checkpoint is native fp16.
            model = model.half().cuda()
            self.dtype = torch.float16
        else:
            model = model.float()
            self.dtype = torch.float32
        self.jit_model = model
        log.info(
            "Loaded TorchScript FILM model %s (%s, %dx%d -> padded %dx%d)",
            weights_p.name, str(self.dtype).replace("torch.", ""), self.width, self.height, self.pw, self.ph,
        )

    # -- VRAM budgeting / tiling ------------------------------------------------

    def _plan_inference_mode(self) -> None:
        if self.device != "cuda":
            return
        from ...inference.trt import free_vram_bytes

        free = free_vram_bytes()
        if free and estimate_vram_bytes(self.height, self.width) > self._budget(free):
            self._tile_cover = self._choose_tile_cover(free)
            log.info(
                "FILM %dx%d: estimated %.2f GiB exceeds budget of %.2f GiB free -> tiled inference "
                "(tile cover %d px, overlap %d px)",
                self.width, self.height, estimate_vram_bytes(self.height, self.width) / 2**30,
                free / 2**30, self._tile_cover, FILM_TILE_OVERLAP,
            )

    @staticmethod
    def _budget(free_vram: int) -> int:
        return max(int(free_vram * _VRAM_BUDGET_FRACTION), 512 * 2**20)

    def _choose_tile_cover(self, free_vram: int) -> int:
        """Largest 64-aligned tile cover whose padded input fits the VRAM budget."""
        budget = self._budget(free_vram)
        max_input_side = int(math.sqrt(max(budget - _FIXED_OVERHEAD_BYTES, 1) / _BYTES_PER_PIXEL))
        cover = max_input_side - 2 * FILM_TILE_OVERLAP
        cover = (cover // PAD_MOD) * PAD_MOD
        cover = max(cover, 2 * PAD_MOD)  # never below 128 px: input <= 256 px ~ 0.1 GiB
        return min(cover, max(self.height, self.width))

    # -- inference --------------------------------------------------------------

    def _to_nchw(self, img_rgb_u8: np.ndarray) -> torch.Tensor:
        arr = img_rgb_u8.astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype)

    def _run_model(self, x0: np.ndarray, x1: np.ndarray, dt: torch.Tensor) -> torch.Tensor:
        """x0/x1: d-dim images whose sides are multiples of 64; returns NCHW output."""
        model = self.jit_model
        if model is None:
            raise RuntimeError("FILMRunner has been unloaded")
        t0 = self._to_nchw(x0)
        t1 = self._to_nchw(x1)
        with torch.no_grad():
            out = model(t0, t1, dt)
        del t0, t1
        return out

    def _infer_full(self, rgb0: np.ndarray, rgb1: np.ndarray, dt: torch.Tensor) -> np.ndarray:
        out = self._run_model(_pad_to_mod64(rgb0), _pad_to_mod64(rgb1), dt)
        out = out[0, :, : self.height, : self.width].float().cpu().numpy()  # (3, H, W)
        return out

    def _infer_tiled(self, rgb0: np.ndarray, rgb1: np.ndarray, dt: torch.Tensor) -> np.ndarray:
        h, w = self.height, self.width
        cover = self._tile_cover
        assert cover is not None
        overlap = FILM_TILE_OVERLAP
        acc = np.zeros((1, 3, h, w), dtype=np.float32)
        wsum = np.zeros((h, w), dtype=np.float32)

        for tile in plan_tiles(h, w, cover, overlap):
            in_t = max(0, tile.top - overlap)
            in_b = min(h, tile.top + tile.cover_h + overlap)
            in_l = max(0, tile.left - overlap)
            in_r = min(w, tile.left + tile.cover_w + overlap)

            out = self._run_model(
                _pad_to_mod64(rgb0[in_t:in_b, in_l:in_r]),
                _pad_to_mod64(rgb1[in_t:in_b, in_l:in_r]),
                dt,
            )[0].float().cpu().numpy()
            out = out[:, : in_b - in_t, : in_r - in_l]

            ct = tile.top - in_t
            cl = tile.left - in_l
            cover_out = np.ascontiguousarray(out[:, ct: ct + tile.cover_h, cl: cl + tile.cover_w][None])

            mask = feather_mask(
                tile.cover_h, tile.cover_w, nominal_h=cover, nominal_w=cover, overlap=overlap
            )
            apply_edge_floor(mask, tile.top, tile.left, tile.cover_h, tile.cover_w, h, w)
            blend_into(acc, wsum, tile.top, tile.left, cover_out, mask)

        with np.errstate(divide="ignore", invalid="ignore"):
            out = acc[0] / wsum[None]
        return np.nan_to_num(out).astype(np.float32)

    def __call__(self, img0: np.ndarray, img1: np.ndarray, t: float) -> np.ndarray:
        check_frame_dims(img0, self.width, self.height, "FILMRunner")
        check_frame_dims(img1, self.width, self.height, "FILMRunner")
        if self.jit_model is None:
            raise RuntimeError("FILMRunner has been unloaded")

        # Pipeline frames are BGR; FILM's official contract is RGB in [0, 1].
        rgb0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
        rgb1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        dt = torch.tensor([[float(t)]], device=self.device, dtype=self.dtype)

        out = None
        if self._tile_cover is None:
            try:
                out = self._infer_full(rgb0, rgb1, dt)
            except torch.cuda.OutOfMemoryError:
                if self.device != "cuda":
                    raise
                log.warning(
                    "FILM full-frame inference at %dx%d ran out of VRAM; switching to tiled inference.",
                    self.width, self.height,
                )
                torch.cuda.empty_cache()
                self._tile_cover = self._choose_tile_cover(self._free_vram_or_fallback())
        if self._tile_cover is not None:
            out = self._infer_tiled(rgb0, rgb1, dt)

        out_hwc = np.clip(out, 0.0, 1.0).transpose(1, 2, 0)
        out_rgb = (out_hwc * 255.0 + 0.5).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def _free_vram_or_fallback(self) -> int:
        from ...inference.trt import free_vram_bytes

        free = free_vram_bytes()
        return free if free else 8 * 2**30

    def unload(self) -> None:
        """Release resident GPU tensors and memory."""
        if self.jit_model is not None:
            try:
                self.jit_model.cpu()
            except Exception:
                pass
            del self.jit_model
            self.jit_model = None
