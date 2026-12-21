"""Depth-map pass (M5): an independent output generated after enhance completes.

Per design.md §3.4, depth is NOT part of the frame chain: this pass decodes
the SOURCE frames per scene segment and writes a separate depth video/sequence
next to the enhanced file. Scene segments double as cut handling — streaming
windows never cross a hard cut because each segment gets fresh chunk state
(:func:`stream_depth_chunks`), so no cross-cut blending can occur.

Runs on source frames by default (depth models are trained at fixed input
resolutions, so upscaling first buys little and costs a lot); the advanced
``post_upscale`` option pushes every frame through the pipeline's SR runner
first for higher-resolution depth maps.

No checkpointing in v1: the pass always runs fresh after enhance (~5-7 min per
episode at TAS speeds on an RTX 3090-class GPU). A failure here never fails the
job — the enhanced output is already written; the orchestrator records the
error in the result and emits it as a stage-scoped event.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DepthPassConfig:
    """User-facing depth & 3D stereoscopic settings."""

    model: str = "depth_anything_3_small"  # registry name (task=depth): depth_anything_3_small | limbo_v2 | ...
    output: str = "mp4_10bit"  # mp4_10bit | png16
    quality: str = "high"  # per-frame models only: high | medium | low
    window: int = 8  # streaming models: 4 | 8 | 16 | 32 (TAS default is 32)
    post_upscale: bool = False  # advanced: run frames through the SR runner first
    sr_model: str | None = None  # used with post_upscale; None -> pipeline's SR model
    sr_scale: int | None = None  # used with post_upscale; None -> model's native scale

    # 2D to 3D Stereoscopic Conversion
    stereo_enabled: bool = False
    stereo_format: str = "half_sbs"  # half_sbs | full_sbs | anaglyph_red_cyan | half_ou | full_ou
    stereo_separation: float = 0.02
    stereo_convergence: float = 0.5
    stereo_inpaint: str = "fast"
    stereo_anaglyph_mode: str = "dubois"


def depth_output_path(output_path: str | Path, fmt: str) -> Path:
    """Depth output location next to the enhanced file.

    ``mp4_10bit`` -> ``<stem>_depth.mp4`` (file); ``png16`` -> ``<stem>_depth/``
    (folder of %05d.png).
    """
    out = Path(output_path)
    if fmt == "png16":
        return out.with_name(out.stem + "_depth")
    return out.with_name(out.stem + "_depth.mp4")


def stereo3d_output_path(output_path: str | Path) -> Path:
    """Stereoscopic 3D output location next to the enhanced file (<stem>_3d.mp4)."""
    out = Path(output_path)
    return out.with_name(out.stem + "_3d.mp4")


def _sr_frame_stream(
    frames: Iterator[np.ndarray], sr_runner, target_w: int, target_h: int
) -> Iterator[np.ndarray]:
    """Push decoded source frames through the SR runner (post-upscale option)."""
    import cv2

    for frame in frames:
        up = sr_runner(frame)  # HWC uint8 at native scale
        if up.shape[1] != target_w or up.shape[0] != target_h:
            up = cv2.resize(up, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        yield up


def render_stereo_bgr(frame_bgr: np.ndarray, depth_gray: np.ndarray, stereo_cfg) -> np.ndarray:
    """RGB<->BGR boundary for the stereo renderer.

    ``stereo3d.render_stereo_frame`` works in RGB (the Dubois anaglyph photometric
    matrices are R/G/B), while pipeline frames and the Stereo3DWriter are BGR.
    Converting here keeps the red/cyan channels correct for anaglyph output; the
    channel-agnostic SBS/OU formats are unchanged by the round trip.
    """
    import cv2

    from .stereo3d import render_stereo_frame

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(render_stereo_frame(rgb, depth_gray, stereo_cfg), cv2.COLOR_RGB2BGR)


def run_depth_pass(
    source_path: str | Path,
    depth_out_path: str | Path,
    cfg: DepthPassConfig,
    info,
    scene_split: bool = True,
    emit: Callable[[object], None] | None = None,
    control=None,
) -> dict:
    """Generate the depth output for one source video. Returns a summary dict.

    Raises on hard failures (unknown model, no runner, writer error); the
    orchestrator catches and degrades so the enhanced file is never lost.
    """
    from ..scenes import detect_scenes
    from .chunk_stream import stream_depth_chunks, stream_depth_chunks_with_frames
    from .stage import DEPTH_SPECS, disparity_stretch, get_depth_runner, spec_for_depth
    from .stereo3d import Stereo3DConfig
    from .writer import DepthWriter, Stereo3DWriter

    source_path = str(source_path)
    depth_out_path = Path(depth_out_path)
    t0 = time.time()

    def _emit(ev):
        if emit is not None:
            emit(ev)


    # Lazy: the orchestrator module is always loaded by the time this runs
    # (it calls us), and it does not import this module at top level.
    from ...core.orchestrator import PipelineCancelled

    spec = spec_for_depth(cfg.model)
    if cfg.output not in ("mp4_10bit", "png16"):
        raise ValueError(f"Unknown depth output format '{cfg.output}'")

    # Effective frame size: post-upscale runs the SR leg first, so both the
    # runner's process resolution and the writer work at upscaled dims.
    in_w, in_h = info.width, info.height
    out_w, out_h = in_w, in_h
    sr_runner = None
    if cfg.post_upscale:
        from ..upscale.stage import SRRunner, spec_for as sr_spec_for

        from ...models.downloader import download_model
        from ...models.registry import get_model

        sr_name = cfg.sr_model or "shufflecugan_x2"
        sr_info = get_model(sr_name, task="sr")
        if sr_info.kind == "clip":
            raise RuntimeError(
                f"Depth post-upscale needs a per-frame SR model, but '{sr_name}' is a "
                "temporal (clip) diffusion model. Pick a per-frame model for the pipeline "
                "SR stage or disable depth post-upscale."
            )
        if sr_info.kind in ("engine", "engine_file"):
            raise RuntimeError(
                f"Depth post-upscale needs a per-frame SR model, but '{sr_name}' runs in an external engine "
                "(engines/). Pick a per-frame model for the depth post-upscale or disable it."
            )
        weights = download_model(sr_info)
        native_scale = sr_spec_for(sr_name).scale
        target_scale = cfg.sr_scale or native_scale
        out_w, out_h = in_w * target_scale, in_h * target_scale
        log.info("Depth post-upscale: %s x%d -> frames at %dx%d", sr_name, target_scale, out_w, out_h)
        sr_runner = SRRunner(weights, in_w, in_h, model_name=sr_name)

    runner = get_depth_runner(cfg.model, out_w, out_h, quality=cfg.quality, window=cfg.window)
    if runner is None:
        raise RuntimeError(
            f"Depth model '{cfg.model}' unavailable (no CUDA device, download or build failed — "
            "see log). The enhanced output is unaffected."
        )

    segments = detect_scenes(source_path) if scene_split else [(0, info.num_frames)]
    total_frames = sum(e - s for s, e in segments)
    _emit(_stage_started(total_frames))
    log.info(
        "Depth pass: %s (%s) -> %s [%s], %d frames in %d segment(s)",
        cfg.model, spec.mode, depth_out_path, cfg.output, total_frames, len(segments),
    )

    writer = DepthWriter(depth_out_path, out_w, out_h, fps=info.fps, fmt=cfg.output)
    stereo_writer = None
    s3d_path = None
    if cfg.stereo_enabled:
        stereo_cfg = Stereo3DConfig(
            enabled=True,
            format=cfg.stereo_format,
            separation=cfg.stereo_separation,
            convergence=cfg.stereo_convergence,
            inpaint_method=cfg.stereo_inpaint,
            anaglyph_mode=cfg.stereo_anaglyph_mode,
        )
        s3d_out_w, s3d_out_h = out_w, out_h
        if cfg.stereo_format == "full_sbs":
            s3d_out_w = out_w * 2
        elif cfg.stereo_format == "full_ou":
            s3d_out_h = out_h * 2
        s3d_path = stereo3d_output_path(depth_out_path)
        stereo_writer = Stereo3DWriter(s3d_path, s3d_out_w, s3d_out_h, fps=info.fps)

    done = 0
    try:
        for start, end in segments:
            if control is not None:
                control.wait_if_paused()
                if control.cancelled:
                    raise PipelineCancelled()

            from ..ingest import decode_frames

            frames = decode_frames(source_path, start_frame=start, count=end - start)
            if sr_runner is not None:
                frames = _sr_frame_stream(frames, sr_runner, out_w, out_h)

            if spec.mode == "streaming":
                infer_chunk = runner.infer_chunk  # type: ignore[attr-defined]
                for f, d in stream_depth_chunks_with_frames(frames, infer_chunk, cfg.window):
                    gray = disparity_stretch(d)
                    if (gray.shape[0], gray.shape[1]) != (out_h, out_w):
                        import cv2

                        gray = cv2.resize(gray, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                    writer.write(gray)
                    if stereo_writer is not None:
                        stereo_writer.write(render_stereo_bgr(f, gray, stereo_cfg))
                    done += 1
                    _progress(done, total_frames, t0, emit)
                    if control is not None and control.cancelled:
                        raise PipelineCancelled()
            else:
                for frame in frames:
                    gray = runner(frame)  # type: ignore[operator]
                    writer.write(gray)
                    if stereo_writer is not None:
                        stereo_writer.write(render_stereo_bgr(frame, gray, stereo_cfg))
                    done += 1
                    _progress(done, total_frames, t0, emit)
                    if control is not None and control.cancelled:
                        raise PipelineCancelled()
    finally:
        try:
            writer.close()
        except Exception as close_exc:  # pragma: no cover - ffmpeg died mid-write
            log.warning("Depth writer close failed: %s", close_exc)
        if stereo_writer is not None:
            try:
                stereo_writer.close()
            except Exception as close_exc:  # pragma: no cover - ffmpeg died mid-write
                log.warning("Stereo3D writer close failed: %s", close_exc)

    elapsed = time.time() - t0
    result = {
        "path": str(depth_out_path),
        "format": cfg.output,
        "model": cfg.model,
        "frames": done,
        "width": out_w,
        "height": out_h,
        "elapsed_s": round(elapsed, 1),
    }
    if stereo_writer is not None and s3d_path is not None:
        result["stereo_3d_path"] = str(s3d_path)
        result["stereo_format"] = cfg.stereo_format
    log.info("Depth pass finished: %s (%.1fs, %.2f fps)", depth_out_path, elapsed, done / max(elapsed, 1e-6))
    _emit(_stage_finished(elapsed))
    return result


# -- event helpers (lazy imports keep this module light) ---------------------------

_PROGRESS_EVERY = 3  # frames between StageProgress events (depth is slow; stay responsive)


def _stage_started(total_frames: int):
    from ...core.events import StageStarted

    return StageStarted(stage="depth", total_frames=total_frames)


def _stage_finished(elapsed_s: float):
    from ...core.events import StageFinished

    return StageFinished(stage="depth", elapsed_s=elapsed_s)


def _progress(done: int, total: int, t0: float, emit) -> None:
    if done % _PROGRESS_EVERY != 0 and done != total:
        return
    from ...core.events import StageProgress

    elapsed = time.time() - t0
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else 0.0
    if emit is not None:
        emit(StageProgress(stage="depth", frames_done=done, frames_total=total, fps=rate, eta_s=eta))


__all__ = ["DepthPassConfig", "depth_output_path", "stereo3d_output_path", "run_depth_pass"]
