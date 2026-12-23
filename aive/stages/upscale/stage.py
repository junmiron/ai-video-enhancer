"""Super-resolution pipeline stage (M3): AI upscaling after interpolation.

Pipeline order follows design.md (TAS-proven): interpolate at source resolution,
then upscale — so the SR model sees fewer frames and runs on smaller inputs.

Backends: TensorRT engine (primary; fp16) with a PyTorch-CUDA fallback. On a
32 GB card full-frame inference is the default; when the estimated activation
memory for one frame exceeds 75% of free VRAM, the runner switches to tiled
inference with overlap + feathered blending (see :mod:`tiling`) so no seam
survives at any resolution.

When the requested output scale is an exact integer power of the model's
native scale (e.g. x4 or x8 on an x2 model), the stage cascades that many AI
passes so every step gets real super-resolution detail (true Nx). Any other
target falls back to a single pass at the native scale followed by a LANCZOS
resize.
"""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

import uuid

from ...core.frame_spool import FrameSpool
from ...core.jobqueue import check_control  # M6: per-frame pause/cancel polling
from ...core.temporal_windows import iter_windowed_inference
from .sr_model import SPECS, SRExportWrapper, build_sr, load_sr, spec_for
from .tiling import (
    OVERLAP,
    apply_edge_floor,
    blend_into,
    choose_tile_size,
    feather_mask,
    plan_tiles,
    upscale_mask,
)

log = logging.getLogger(__name__)

# Bump when TensorRT builder settings change: engines are cached by input hash, not
# builder code, so a bump is what forces a rebuild of stale engines.
_ENGINE_REV = 2

# Video-restoration clip models: (window frames, overlap frames) for sliding-window
# inference.  VRT's REDS checkpoint is trained on 6-frame clips; RVRT and BasicVSR++
# are recurrent and accept any length, so their window only bounds memory.
_VIDEO_RESTORE_WINDOWS: dict[str, tuple[int, int]] = {
    "vrt_x4": (6, 2),
    "rvrt_x4": (16, 4),
    "basicvsr_pp_x4": (16, 4),
    "realbasicvsr_x4": (16, 4),
}


@dataclass
class SRPassConfig:
    """One pass in a staged multi-pass upscale pipeline."""

    model: str = "shufflecugan_x2"
    scale: int | None = None
    backend: str = "auto"  # auto | tensorrt | cuda | onnx


@dataclass
class UpscaleConfig:
    """User-facing upscaling settings (M6 UI maps onto this)."""

    enabled: bool = False
    model: str = "shufflecugan_x2"  # registry name (primary / pass 1)
    scale: int | None = None  # target output scale; None -> the model's native scale
    passes: list[SRPassConfig] = field(default_factory=list)  # staged multi-pass sequence
    backend: str = "auto"  # auto | tensorrt | cuda | onnx
    # temporal-stability anchor: blend the SR output with the Lanczos upscale of the input
    # (0 = off; the optimized flow uses 0.20). Applies to the frame and clip model paths.
    lanczos_blend: float = 0.0
    # SDXL "HiRes Fix" detail pass (tiled img2img at low denoise, Ultimate SD Upscale style)
    sdxl_prompt: str = ""
    sdxl_negative: str = ""
    sdxl_denoise: float = 0.30
    sdxl_steps: int = 25
    sdxl_cfg: float = 5.0
    sdxl_tile: int = 1024
    sdxl_overlap: int = 128
    sdxl_seed: int = 42
    # LTX-2.5 (WanGP) upscale: "refine" = Refine Details IC-LoRA (tiled fusion, keeps the source;
    # the default), "pixel" = the creative Pixel Spatial Upscaler (re-renders, can hallucinate).
    ltx_upscale_mode: str = "refine"
    ltx_refine_prompt: str = ""  # style-only prompt; empty = WanGP's default style prompt
    ltx_refine_gentle: bool = True  # start from the source latents, 3 steps
    ltx_refine_window: int = 97  # refiner temporal window (frames; 49..121 step 8)
    ltx_refine_tiles: int = 0  # tiles per model call (0 = auto from free VRAM)


class SRRunner:
    """Runs one SR model at a fixed (padded) resolution on TRT or CUDA.

    Either full-frame (default when it fits in VRAM) or tiled with feathered
    blending — decided once at construction from current free VRAM.
    """

    def __init__(
        self,
        weights_path: str | Path,
        width: int,
        height: int,
        model_name: str,
        use_trt: bool = True,
        backend: str = "auto",
    ):
        import torch

        spec = spec_for(model_name)
        self.spec = spec
        self.torch = torch
        self.width, self.height = width, height
        self.scale = spec.scale
        self.backend = backend
        # fp16-unsafe archs (DAT / DAT-2 overflow to NaN in fp16 on real weights)
        # run fp32 end to end: fp32 weights and a default-precision TRT engine.
        self.precision = "default" if getattr(spec, "fp32", False) else "fp16"
        self._dtype = torch.float32 if getattr(spec, "fp32", False) else torch.float16

        # Padded full-frame dims (model size constraints).
        self.pw = max(math.ceil(width / spec.pad_mod) * spec.pad_mod, spec.min_dim)
        self.ph = max(math.ceil(height / spec.pad_mod) * spec.pad_mod, spec.min_dim)

        # Full frame vs tiling: estimate activation VRAM for one full frame.
        # Conservative (nvidia-smi-aware) estimate: cudaMemGetInfo is blind to
        # VMM-mapped usage by other processes and would over-commit the GPU.
        from ...inference.trt import free_vram_bytes

        tile_cover = choose_tile_size(
            height, width, free_vram_bytes(), spec.bytes_per_pixel, pad_mod=spec.pad_mod
        )
        self.tile_cover = tile_cover  # None -> full-frame mode

        if tile_cover is None:
            self.engine_h, self.engine_w = self.ph, self.pw
        else:
            side = tile_cover + 2 * OVERLAP
            self.engine_h = max(math.ceil(side / spec.pad_mod) * spec.pad_mod, spec.min_dim)
            self.engine_w = max(math.ceil(side / spec.pad_mod) * spec.pad_mod, spec.min_dim)

        log.info(
            "SR %s @ %dx%d: %s (native x%d, engine %dx%d, backend=%s)",
            model_name, width, height,
            f"tiled C={tile_cover} ov={OVERLAP}" if tile_cover else "full-frame",
            self.scale, self.engine_w, self.engine_h, self.backend,
        )

        self._trt_runner = None
        self._onnx_runner = None
        self._torch_model = None

        if backend == "tensorrt" or (backend == "auto" and use_trt):
            try:
                self._build_trt(weights_path)
            except Exception as exc:  # pragma: no cover - TRT build edge cases
                log.warning("TRT engine unavailable for %s (%s); falling back to PyTorch-CUDA.", model_name, exc)
        elif backend == "onnx":
            try:
                self._build_onnx(weights_path)
            except Exception as exc:
                log.warning("ONNX runner unavailable for %s (%s); falling back to PyTorch-CUDA.", model_name, exc)

        if self._trt_runner is None and self._onnx_runner is None:
            self._torch_model = load_sr(model_name, weights_path, device="cuda", dtype=self._dtype).eval()

    # -- backend setup -------------------------------------------------------

    def _build_onnx(self, weights_path: str | Path) -> None:
        from ...inference.backend import ONNXRunner
        from ...inference.trt import engine_cache_dir

        weights_path = Path(weights_path)
        sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()[:16]
        profile = f"{self.spec.name}|{self.width}x{self.height}|eng{self.engine_w}x{self.engine_h}"
        key = hashlib.sha256(f"{sha}|onnx|{profile}".encode()).hexdigest()[:32]

        cache_dir = engine_cache_dir() / "sr"
        cache_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = cache_dir / f"{self.spec.name}_{key}.onnx"

        if not onnx_path.exists():
            model = build_sr(self.spec.name, device="cuda" if self.torch.cuda.is_available() else "cpu", dtype=None)
            from .sr_model import apply_sr_state, finalize_sr, load_sr_state_dict

            apply_sr_state(model, load_sr_state_dict(weights_path))
            finalize_sr(model)
            SRExportWrapper.export(model, self.spec, onnx_path, self.engine_h, self.engine_w)
            del model
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        self._onnx_runner = ONNXRunner(str(onnx_path))
        log.info("SR ONNX runner ready (%s, engine %dx%d)", self.spec.name, self.engine_w, self.engine_h)

    def _build_trt(self, weights_path: str | Path) -> None:
        from ...inference.trt import TrtRunner, build_engine, engine_cache_dir, free_vram_bytes

        weights_path = Path(weights_path)
        sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()[:16]
        profile = f"{self.spec.name}|{self.width}x{self.height}|eng{self.engine_w}x{self.engine_h}"
        key = hashlib.sha256(f"{sha}|fp16|{profile}".encode()).hexdigest()[:32]

        cache_dir = engine_cache_dir() / "sr"
        onnx_path = cache_dir / f"{self.spec.name}_{key}.onnx"
        # Versioned: bump _ENGINE_REV when builder settings change so stale engines
        # (keyed by input hash, not builder code) are rebuilt.
        engine_path = cache_dir / f"{self.spec.name}_{key}_{self.precision}_r{_ENGINE_REV}.engine"

        build_key = (self.spec.name, self.engine_w, self.engine_h, self.precision)
        if not engine_path.exists():
            if build_key in _FAILED_ENGINE_BUILDS:
                log.warning(
                    "TRT build for %s @ %dx%d already failed this run; using PyTorch-CUDA (no retry).",
                    self.spec.name, self.engine_w, self.engine_h,
                )
                raise RuntimeError("TensorRT build already failed for this shape in this run")
            # Engine builds need VRAM headroom beyond inference (largest
            # intermediate tensor + workspace pool). When another process holds
            # most of the GPU, skip the doomed multi-minute build and let the
            # PyTorch-CUDA fallback cover it.
            min_free = (6 if self.spec.scale >= 4 else 3) * 2**30
            free = free_vram_bytes()
            if free < min_free:
                log.info(
                    "Skipping TRT build for %s: %.1f GiB VRAM free (< %.0f GiB headroom); using PyTorch-CUDA.",
                    self.spec.name, free / 2**30, min_free / 2**30,
                )
                return
            model = build_sr(self.spec.name, device="cuda", dtype=None)  # fp32 export; TRT picks layer precision
            from .sr_model import apply_sr_state, finalize_sr, load_sr_state_dict

            apply_sr_state(model, load_sr_state_dict(weights_path))
            finalize_sr(model)  # e.g. SPAN Conv3XC kernel fusion before export
            SRExportWrapper.export(model, self.spec, onnx_path, self.engine_h, self.engine_w)
            del model
            import torch

            torch.cuda.empty_cache()
            try:
                build_engine(onnx_path, engine_path, precision=self.precision)
            except Exception as exc:  # noqa: BLE001 - retried once, then the caller falls back
                # One retry: a transient builder failure would otherwise cost a full
                # rebuild attempt (~2 min) on every segment, since the engine is never cached.
                log.warning("TRT build for %s failed (%s); retrying once.", self.spec.name, exc)
                torch.cuda.empty_cache()
                try:
                    build_engine(onnx_path, engine_path, precision=self.precision)
                except Exception:
                    _FAILED_ENGINE_BUILDS.add(build_key)
                    log.warning(
                        "TRT build for %s @ %dx%d will not be retried this run; PyTorch-CUDA covers it.",
                        self.spec.name, self.engine_w, self.engine_h,
                    )
                    raise
        self._trt_runner = TrtRunner(engine_path)
        log.info("SR TRT runner ready (%s %s, engine %dx%d)", self.spec.name,
                 "fp32" if self.precision == "default" else "fp16", self.engine_w, self.engine_h)

    # -- inference -----------------------------------------------------------

    def __call__(self, frame_hwc_u8: np.ndarray) -> np.ndarray:
        """Upscale one HWC uint8 frame; returns HWC uint8 at native model scale."""
        if self.tile_cover is None:
            out = self._run_full_frame(frame_hwc_u8)
        else:
            out = self._run_tiled(frame_hwc_u8)
        # Model output is [0,1] (sigmoid/tanh-normalized) — scale to uint8
        # before rounding; rounding without *255 binarizes the frame.
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

    def _to_nchw(self, frame_hwc_u8: np.ndarray) -> np.ndarray:
        f = frame_hwc_u8.astype(np.float32) / 255.0
        return np.ascontiguousarray(f.transpose(2, 0, 1)[None])

    def _pad_to_engine(self, region_nchw: np.ndarray) -> np.ndarray:
        """Edge-pad (or pass through) a NCHW region to the fixed engine size.

        Content is kept at [0,0]; the deficit is padded on bottom/right only
        with edge replication. Both consumers crop from the top-left corner
        (full-frame ``[:h, :w]`` and tile cover offsets), so centered padding
        would silently shift every padded region — see test_sr_pad.py.
        The padded area is never used in the output; replicated edges just keep
        it plausible context for models with global ops (SE blocks).
        """
        _, _, rh, rw = region_nchw.shape
        if rh == self.engine_h and rw == self.engine_w:
            return region_nchw
        take_h = min(rh, self.engine_h)
        take_w = min(rw, self.engine_w)
        core = region_nchw[:, :, :take_h, :take_w]
        dh = self.engine_h - take_h
        if dh > 0:
            core = np.concatenate(
                [core, np.repeat(core[:, :, -1:], dh, axis=2)],
                axis=2,
            )
        dw = self.engine_w - take_w
        if dw > 0:
            core = np.concatenate(
                [core, np.repeat(core[:, :, :, -1:], dw, axis=3)],
                axis=3,
            )
        return core

    def _infer(self, nchw_f32: np.ndarray) -> np.ndarray:
        """Run the model on a NCHW float32 [0,1] array at engine size; returns NCHW float32."""
        if self._trt_runner is not None:
            out = self._trt_runner.infer_multi({"input": nchw_f32})["output"]
            return np.ascontiguousarray(out)
        if self._onnx_runner is not None:
            out = self._onnx_runner.infer(nchw_f32)
            return np.ascontiguousarray(out)
        model = self._torch_model
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        with self.torch.no_grad():
            x = self.torch.from_numpy(nchw_f32).to(dev, non_blocking=True).to(dtype)
            out = model(x)
        return out.float().cpu().numpy()

    def _run_full_frame(self, frame_hwc_u8: np.ndarray) -> np.ndarray:
        nchw = self._pad_to_engine(self._to_nchw(frame_hwc_u8))
        out = self._infer(nchw)
        s = self.scale
        return out[0, :, : self.height * s, : self.width * s].transpose(1, 2, 0)

    def _run_tiled(self, frame_hwc_u8: np.ndarray) -> np.ndarray:
        h, w = self.height, self.width
        s = self.scale
        ov = OVERLAP
        acc = np.zeros((1, 3, h * s, w * s), dtype=np.float32)  # NCHW accumulator
        wsum = np.zeros((h * s, w * s), dtype=np.float32)

        for tile in plan_tiles(h, w, self.tile_cover, ov):
            # Model input region: cover expanded by the overlap margin.
            in_t = max(0, tile.top - ov)
            in_b = min(h, tile.top + tile.cover_h + ov)
            in_l = max(0, tile.left - ov)
            in_r = min(w, tile.left + tile.cover_w + ov)
            region = self._to_nchw(frame_hwc_u8[in_t:in_b, in_l:in_r])
            nchw = self._pad_to_engine(region)
            out = self._infer(nchw)

            # Crop the cover part of the model output (offsets account for clamping).
            ct = (tile.top - in_t) * s
            cb = ct + tile.cover_h * s
            cl = (tile.left - in_l) * s
            cr = cl + tile.cover_w * s
            out_crop = np.ascontiguousarray(out[0, :, ct:cb, cl:cr][None])

            mask = feather_mask(
                tile.cover_h, tile.cover_w,
                nominal_h=self.tile_cover, nominal_w=self.tile_cover, overlap=ov
            )
            # Frame-edge rows/cols would otherwise sum to zero weight (the ramp
            # reaches 0 at the tile origin and no neighbor exists beyond the
            # frame) -> normalization would divide by zero. Flooring only those
            # mask rows/cols keeps every other pixel exact.
            apply_edge_floor(mask, tile.top, tile.left, tile.cover_h, tile.cover_w, h, w)
            # Blend at OUTPUT resolution: nearest-upscale the feather mask so it
            # matches out_crop's dims (exact under nearest sampling).
            blend_into(acc, wsum, tile.top * s, tile.left * s, out_crop, upscale_mask(mask, s))

        with np.errstate(divide="ignore", invalid="ignore"):
            out = acc[0] / wsum[None]
        return np.nan_to_num(out).transpose(1, 2, 0)


    def unload(self) -> None:   # noqa - cleanup must never fail a job.
        """Move the TRT engine / PyTorch model off GPU; drop references so VRAM can be reused by later stages."""
        trt = getattr(self, "_trt_runner", None)
        if trt is not None and hasattr(trt, "unload"):
            try:  # noqa - cleanup must never fail a job
                trt.unload()
            except Exception:
                pass
        setattr(self, "_trt_runner", None)
        setattr(self, "_onnx_runner", None)

        model = getattr(self, "_torch_model", None)
        if model is not None and hasattr(model, "parameters"):
            try:  # noqa - cleanup must never fail a job
                dev = next(iter(model.parameters())).device   # may raise on empty module; guarded below?
                if str(dev).startswith("cuda"):
                    model.to("cpu")
            except Exception:
                pass
        setattr(self, "_torch_model", None)


#: (model, engine_w, engine_h, precision) builds that already failed in this process.
#: Engines are only cached when they build, so without this a doomed build is retried
#: on every segment (minutes each).
_FAILED_ENGINE_BUILDS: set[tuple] = set()


def _reset_failed_engine_builds() -> None:
    """Clear the failed-build memory (tests / a new job in the same process)."""
    _FAILED_ENGINE_BUILDS.clear()


def _cascade_passes(native_scale: int, target_scale: int) -> int | None:
    """Number of chained passes so that ``native_scale ** n == target_scale``.

    Returns an integer >= 1 when the target is an exact power of the native
    scale (so a cascade reaches it with no resampling), else ``None`` (the caller
    falls back to one pass + LANCZOS). A target equal to the native scale yields
    1 (a single pass, no resize).
    """
    if native_scale <= 1 or target_scale < native_scale:
        return None
    n = 0
    t = target_scale
    while t % native_scale == 0:
        t //= native_scale
        n += 1
    return n if t == 1 else None


def _blend_lanczos(src: np.ndarray, out: np.ndarray, blend: float) -> np.ndarray:
    """Blend the SR output with the plain Lanczos upscale of the source frame.

    The temporal-stability "anchor": static elements (text, background geometry)
    are pulled back toward the faithful Lanczos version while the SR output keeps
    its added detail (0 = pure SR, 1 = pure Lanczos; the optimized flow uses 0.20).
    """
    import cv2

    oh, ow = out.shape[:2]
    lanc = cv2.resize(src, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
    b = float(blend)
    mixed = out.astype(np.float32) * (1.0 - b) + lanc.astype(np.float32) * b
    return np.clip(mixed + 0.5, 0.0, 255.0).astype(np.uint8)


class UpscaleStage:
    """Pipeline stage: frames at source resolution -> AI-upscaled frames."""

    name = "upscale"

    #: Clip (temporal diffusion) SR models have no fixed native scale; this is
    #: the default target when the user leaves the scale unset.
    CLIP_DEFAULT_SCALE = 4

    def __init__(self, cfg: UpscaleConfig):
        self.cfg = cfg
        # One runner per input resolution. Cascading (target a multiple of the
        # model's native scale) needs a chain of runners at increasing sizes;
        # they're built once and reused across all segments/frames of a job.
        self._runners: dict[tuple[int, int], SRRunner] = {}
        # Clip models (SeedVR2): one runner per (input size, scale) — it is
        # resolution-bound like the per-frame runners.
        self._clip_runners: dict[tuple[str, int, int, int], object] = {}
        # Sliding-window clip restorers (VRT/RVRT/BasicVSR++) loaded once per stage.
        self._video_restore_models: dict[str, object] = {}
        # External engines (RelayVSR / VOSR / Kandinsky): one long-lived child process per
        # (model, input size) — the model loads once per job, not once per scene segment.
        self._engine_runners: dict[tuple, object] = {}
        self.frames_processed = 0

    def _run_seedvr_clip(
        self, frames: Iterator[np.ndarray], cur_w: int, cur_h: int, scale: int, ctl,
    ) -> Iterator[np.ndarray]:
        """Temporal diffusion SR (SeedVR2): buffer the segment's (source-res) frames
        and run them through the windowed :class:`SeedVrRunner`.

        The runner is cached per (input size, scale) so it is not reloaded for
        every scene segment; :meth:`unload` releases it.
        """
        from ...models.downloader import download_model
        from ...models.registry import get_model
        from ._seedvr.runner import SeedVrRunner

        out_w, out_h = cur_w * scale, cur_h * scale
        key = ("seedvr_anime", cur_w, cur_h, scale)
        runner = self._clip_runners.get(key)
        if runner is None:
            info = get_model("seedvr_anime", task="sr")
            weights_dir = download_model(info)
            log.info("Upscaling: %s @ %dx%d (target x%s) - temporal clip SR", info.name, cur_w, cur_h, scale)
            runner = SeedVrRunner(weights_dir, cur_w, cur_h, scale=scale)
            runner.load()
            self._clip_runners[key] = runner

        buf: list[np.ndarray] = []
        for frame in frames:
            check_control(ctl)
            buf.append(frame)
        out_frames = runner(buf)
        need_resize = (runner.out_h, runner.out_w) != (out_h, out_w)
        blend = max(0.0, min(0.45, float(getattr(self.cfg, "lanczos_blend", 0.0) or 0.0)))
        for i, f in enumerate(out_frames):
            check_control(ctl)
            if need_resize:
                import cv2

                f = cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
            if blend > 0.0 and i < len(buf):
                f = _blend_lanczos(buf[i], f, blend)
            yield f

    def _run_windowed_clip(
        self,
        model_name: str,
        frames: Iterator[np.ndarray],
        cur_w: int,
        cur_h: int,
        target_scale: int,
        ctl,
    ) -> Iterator[np.ndarray]:
        """Sliding-window inference for clip-based video restorers (VRT/RVRT/BasicVSR++).

        Bounded RAM: one window of frames is held at a time (see
        :mod:`aive.core.temporal_windows`); overlapping frames are crossfaded so
        window seams do not show.  Frames are edge-padded to the model's pad
        multiple and cropped back to the model's native x-scale output.
        """
        import cv2
        import torch

        if model_name not in _VIDEO_RESTORE_WINDOWS:
            raise ValueError(
                f"Unsupported clip SR model '{model_name}'. Known: {sorted(_VIDEO_RESTORE_WINDOWS)}"
            )
        window, overlap = _VIDEO_RESTORE_WINDOWS[model_name]
        spec = spec_for(model_name)
        pad = max(1, spec.pad_mod)
        pw = max(math.ceil(cur_w / pad) * pad, spec.min_dim)
        ph = max(math.ceil(cur_h / pad) * pad, spec.min_dim)

        native_scale = spec.scale
        out_w, out_h = cur_w * target_scale, cur_h * target_scale
        native_w, native_h = cur_w * native_scale, cur_h * native_scale

        model = self._video_restore_models.get(model_name)
        if model is None:
            from ...models.downloader import download_model
            from ...models.registry import get_model

            info = get_model(model_name, task="sr")
            weights = download_model(info)
            log.info("Upscaling: %s @ %dx%d (padded %dx%d) - sliding-window clip SR",
                     model_name, cur_w, cur_h, pw, ph)
            model = load_sr(model_name, weights, device="cuda", dtype=torch.float32).eval()
            self._video_restore_models[model_name] = model

        def _run(clip: list[np.ndarray]) -> list[np.ndarray]:
            check_control(ctl)
            x = np.empty((1, len(clip), 3, ph, pw), dtype=np.float32)
            for i, frame in enumerate(clip):
                img = frame
                if img.shape[0] != ph or img.shape[1] != pw:
                    img = np.pad(
                        img, ((0, ph - img.shape[0]), (0, pw - img.shape[1]), (0, 0)), mode="edge"
                    )
                x[0, i] = img.astype(np.float32).transpose(2, 0, 1) / 255.0
            with torch.no_grad():
                y = model(torch.from_numpy(x).to("cuda", non_blocking=True))
            y = y[0].float().cpu().numpy()  # (T, 3, H*native, W*native)
            out: list[np.ndarray] = []
            for i in range(len(clip)):
                fr = y[i][:, :native_h, :native_w].transpose(1, 2, 0)
                u8 = np.clip(np.round(fr * 255.0), 0, 255).astype(np.uint8)
                if (u8.shape[1], u8.shape[0]) != (out_w, out_h):
                    interp = cv2.INTER_AREA if target_scale < native_scale else cv2.INTER_LANCZOS4
                    u8 = cv2.resize(u8, (out_w, out_h), interpolation=interp)
                out.append(u8)
            return out

        yield from iter_windowed_inference(frames, _run, window=window, overlap=overlap)

    @staticmethod
    def _default_scale(info) -> int:
        """Native scale of a registry SR model (engine / clip / frame)."""
        from .engine_runner import ENGINE_SPECS

        if info.kind in ("engine", "engine_file"):
            return ENGINE_SPECS[info.name].scale
        if info.kind == "clip":
            return UpscaleStage.CLIP_DEFAULT_SCALE
        return spec_for(info.name).scale

    def _run_engine_pass(
        self, model_name: str, frames: Iterator[np.ndarray], cur_w: int, cur_h: int, target_scale: int, ctl,
    ) -> Iterator[np.ndarray]:
        """Run an external-engine SR model (engines/ venvs) over one pass.

        Streaming engines keep one child process per (model, input size) across
        scene segments; file-based engines (LTX-2.5) upscale the segment as a video.
        The engine always runs at its native scale; a different requested target is
        reached with one LANCZOS resize, like the frame models do.
        """
        import cv2

        from .engine_runner import ENGINE_SPECS, EngineFileRunner, EngineStreamRunner

        spec = ENGINE_SPECS[model_name]
        native = spec.scale
        out_w, out_h = cur_w * target_scale, cur_h * target_scale
        need_resize = target_scale != native
        if spec.engine == "sdxl":
            # the SDXL helper's --u is just its Lanczos factor (1..4): it does its own
            # upscale, so it runs at the requested scale (1 = detail pass at same size)
            native = target_scale
            need_resize = False

        if spec.kind == "file":
            buf: list[np.ndarray] = []
            for f in frames:
                check_control(ctl)
                buf.append(f)
            if not buf:
                return
            from ...config import workspaces_dir
            import uuid

            runner = EngineFileRunner(
                model_name,
                scale=native,
                prompt=self.cfg.ltx_refine_prompt,
                mode=self.cfg.ltx_upscale_mode,
                gentle=self.cfg.ltx_refine_gentle,
                refine_window=self.cfg.ltx_refine_window,
                refine_tiles=self.cfg.ltx_refine_tiles,
            )
            work = workspaces_dir() / "engine_ltx" / uuid.uuid4().hex[:8]
            try:
                out = runner.run(iter(buf), cur_w, cur_h, work, expected=len(buf))
            finally:
                import shutil

                shutil.rmtree(work, ignore_errors=True)
            for f in out:
                check_control(ctl)
                if (f.shape[1], f.shape[0]) != (out_w, out_h):
                    f = cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
                yield f
            return

        key = (model_name, cur_w, cur_h)
        runner = self._engine_runners.get(key)
        if runner is None:
            extra: list[str] = []
            if spec.engine == "sdxl":
                extra = [
                    "--denoise", f"{float(self.cfg.sdxl_denoise):.3f}",
                    "--steps", str(int(self.cfg.sdxl_steps)),
                    "--cfg", f"{float(self.cfg.sdxl_cfg):.2f}",
                    "--prompt", self.cfg.sdxl_prompt or "",
                    "--negative", self.cfg.sdxl_negative or "",
                    "--sdxl-tile", str(int(self.cfg.sdxl_tile)),
                    "--sdxl-overlap", str(int(self.cfg.sdxl_overlap)),
                    "--seed", str(int(self.cfg.sdxl_seed)),
                ]
            log.info("Upscaling: %s @ %dx%d -> x%d (external engine '%s', venv engines/venv_%s)",
                     model_name, cur_w, cur_h, native, spec.engine, spec.engine)
            runner = EngineStreamRunner(model_name, cur_w, cur_h, native, extra_args=extra)
            self._engine_runners[key] = runner
        for f in runner.stream(frames, ctl=ctl):
            check_control(ctl)
            if need_resize:
                f = cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
            yield f

    # -- stage interface ------------------------------------------------------

    def _get_configured_passes(self) -> list[SRPassConfig]:
        """Return the list of passes to execute.

        If `cfg.passes` is populated, returns it. Otherwise returns a single pass
        with `(cfg.model, cfg.scale)` and the stage's configured backend.
        """
        if self.cfg.passes:
            return self.cfg.passes
        return [
            SRPassConfig(
                model=self.cfg.model,
                scale=self.cfg.scale,
                backend=getattr(self.cfg, "backend", "auto"),
            )
        ]

    def output_dims(self, ctx) -> tuple[int, int]:
        """Output (width, height) for a context with the given input dims."""
        if not self.cfg.enabled:
            return (ctx.width, ctx.height)
        from ...models.registry import get_model

        cur_w, cur_h = ctx.width, ctx.height
        for p in self._get_configured_passes():
            info = get_model(p.model, task="sr")
            default_scale = self._default_scale(info)
            scale = p.scale or default_scale
            cur_w, cur_h = cur_w * scale, cur_h * scale
        return (cur_w, cur_h)

    def _execute_single_pass(
        self,
        frames: Iterator[np.ndarray],
        cur_w: int,
        cur_h: int,
        pass_cfg: SRPassConfig,
        ctl,
    ) -> Iterator[np.ndarray]:
        """Execute one SR pass: frame-by-frame model, SeedVR clip model or a
        sliding-window clip model (VRT / RVRT / BasicVSR++)."""
        import torch  # noqa: F401
        from ...models.downloader import download_model
        from ...models.registry import get_model

        info = get_model(pass_cfg.model, task="sr")
        default_scale = self._default_scale(info)
        target_scale = pass_cfg.scale or default_scale

        if info.kind in ("engine", "engine_file"):
            yield from self._run_engine_pass(pass_cfg.model, frames, cur_w, cur_h, target_scale, ctl)
            return
        if info.kind == "clip":
            if pass_cfg.model == "seedvr_anime":
                yield from self._run_seedvr_clip(frames, cur_w, cur_h, target_scale, ctl)
                return
            yield from self._run_windowed_clip(pass_cfg.model, frames, cur_w, cur_h, target_scale, ctl)
            return

        # Frame-by-frame SR model
        native_scale = spec_for(info.name).scale
        passes = _cascade_passes(native_scale, target_scale)
        out_w, out_h = cur_w * target_scale, cur_h * target_scale
        if passes is None and target_scale != native_scale:
            log.info(
                "%s: native x%d, target x%d -> one x%d pass + %s to the target",
                pass_cfg.model, native_scale, target_scale, native_scale,
                "LANCZOS downscale" if target_scale < native_scale else "LANCZOS upscale",
            )
        weights = download_model(info)
        n = passes or 1

        runners = []
        cw, ch = cur_w, cur_h
        for _ in range(n):
            key = (pass_cfg.model, cw, ch)
            runner = self._runners.get(key)
            if runner is None:
                backend = getattr(pass_cfg, "backend", "auto") or "auto"
                runner = SRRunner(weights, cw, ch, model_name=pass_cfg.model, backend=backend)
                self._runners[key] = runner
            runners.append(runner)
            cw *= native_scale
            ch *= native_scale

        blend = max(0.0, min(0.45, float(getattr(self.cfg, "lanczos_blend", 0.0) or 0.0)))
        for frame in frames:
            check_control(ctl)
            src = frame
            up = frame
            for runner in runners:
                up = runner(up)
            if passes is None:
                import cv2

                up = cv2.resize(up, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
            if blend > 0.0:
                up = _blend_lanczos(src, up, blend)
            yield up

    def process(self, frames: Iterator[np.ndarray], ctx) -> Iterator[np.ndarray]:
        import torch  # noqa: F401 - ensure CUDA context is up before first model use

        from ...config import workspaces_dir

        ctl = getattr(ctx, "control", None)
        # A new job: forget engine builds that failed in a previous job of this process.
        _reset_failed_engine_builds()
        passes = self._get_configured_passes()
        spool_dir = workspaces_dir() / "spool"
        spools: list[FrameSpool] = []
        cur_frames: Iterator[np.ndarray] = frames
        cur_w, cur_h = ctx.width, ctx.height
        try:
            for p_idx, p in enumerate(passes):
                info = self._get_info_for(p.model)
                default_scale = self._default_scale(info)
                target_scale = p.scale or default_scale

                log.info(
                    "Upscaling pass %d/%d: %s @ %dx%d -> x%d",
                    p_idx + 1, len(passes), p.model, cur_w, cur_h, target_scale,
                )

                pass_frames = self._execute_single_pass(cur_frames, cur_w, cur_h, p, ctl)
                if p_idx < len(passes) - 1:
                    # Finish this pass into a disk spool (bounded RAM), then free its
                    # models before the next pass loads — passes never co-reside in VRAM.
                    nw, nh = cur_w * target_scale, cur_h * target_scale
                    spool = FrameSpool(spool_dir / f"upscale_pass_{uuid.uuid4().hex}.raw", nw, nh)
                    spools.append(spool)
                    spool.write(pass_frames)
                    self.unload()
                    log.info("Pass %d/%d complete: its runners are released before pass %d loads.",
                             p_idx + 1, len(passes), p_idx + 2)
                    cur_frames = iter(spool)
                else:
                    cur_frames = pass_frames
                cur_w *= target_scale
                cur_h *= target_scale

            for f in cur_frames:
                self.frames_processed += 1
                check_control(ctl)
                yield f
        finally:
            for sp in spools:
                sp.close()

    def _get_info_for(self, model_name: str):
        from ...models.registry import get_model
        return get_model(model_name, task="sr")


    def unload(self) -> None:   # noqa - cleanup must never fail a job.
        """Release every cached SR/clip runner's GPU tensors and clear the caches."""
        for key in list(self._runners.keys()):
            runn = self._runners.pop(key, None)
            if runn is not None:
                try:  # noqa - cleanup must never fail a job
                    getattr(runn, "unload", lambda: None)()
                except Exception:
                    pass
        for key in list(self._clip_runners.keys()):
            runner = self._clip_runners.pop(key, None)
            if runner is not None and hasattr(runner, "unload"):
                try:  # noqa - cleanup must never fail a job
                    runner.unload()
                except Exception:
                    pass
        for key in list(self._video_restore_models.keys()):
            model = self._video_restore_models.pop(key, None)
            if model is None:
                continue
            try:  # noqa - cleanup must never fail a job
                model.to("cpu")
            except Exception:
                pass
            del model
        for key in list(self._engine_runners.keys()):
            runner = self._engine_runners.pop(key, None)
            if runner is not None:
                try:  # noqa - cleanup must never fail a job
                    runner.close()
                except Exception:
                    pass
        try:  # hand the freed blocks back so the next pass/model starts clean
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _fps_from_str(fps: str) -> float:
    """Parse ffmpeg's rational fps string ('24/1', '30000/1001') to float."""
    if "/" in fps:
        num, den = fps.split("/")
        return float(num) / max(1.0, float(den))
    return float(fps)
