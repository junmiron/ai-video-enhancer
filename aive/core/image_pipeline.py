"""Single-image pipeline (Image tab): decode one image, run the frame stages on a 1-frame
stream (widescreen -> upscale incl. SDXL HiRes Fix -> face -> QA), save PNG / JPEG / WebP.

Reuses the existing stages unchanged: they are frame iterators, so a one-frame stream is
a valid input. Temporal stages (interpolation, stereo, audio, scene split) are disabled
for images; the depth pass is not part of the stage chain.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path
from typing import Callable

from .events import JobFinished, JobStarted, StageFinished, StageStarted
from .jobqueue import ControlToken, PipelineCancelled

log = logging.getLogger(__name__)


def run_image_pipeline(
    job_id: str,
    input_path: str | Path,
    output_path: str | Path,
    cfg,
    emit: Callable[[object], None] | None = None,
    control: ControlToken | None = None,
) -> dict:
    """Enhance one image file. Returns a result summary dict (same keys as run_pipeline)."""
    from ..stages.encode import IMAGE_OUTPUT_FORMATS, decode_image, encode_image
    from ..stages.ingest import probe_image
    from .orchestrator import StageContext, _empty_cuda_cache, _release_stages, build_stage_chain

    input_path, output_path = str(input_path), str(output_path)
    t0 = time.time()

    def _emit(ev):
        if emit is not None:
            ev.job_id = job_id
            emit(ev)

    control = control or ControlToken()
    _emit(JobStarted(input_path=input_path))

    w, h = probe_image(input_path)
    frame = decode_image(input_path)
    h, w = frame.shape[:2]
    log.info("Image job: %s %dx%d -> %s", Path(input_path).name, w, h, Path(output_path).name)

    # AI image edit first (optional; ``ai_edit_model`` picks the engine): edits the source image
    # from a prompt at the same size; the frame stages (widescreen / upscale / SDXL HiRes Fix /
    # face / QA) then work on the edited image.  Ideogram 4.6 (gated weights) or
    # Qwen-Image-Edit-2511 (Apache-2.0; plain edit or + the fal Multiple Angles LoRA, whose
    # prompt is composed from the azimuth / elevation / distance settings) — one-shot helpers.
    if getattr(cfg, "ideogram_enabled", False):
        if control.cancelled:
            raise PipelineCancelled()
        _edit_model = str(getattr(cfg, "ai_edit_model", "ideogram") or "ideogram")
        if _edit_model in ("qwen", "qwen_angles"):
            from ..stages.qwen_edit import (
                QWEN_ANGLES_STRENGTH,
                qwen_angles_lora,
                qwen_angles_prompt,
                qwen_edit,
            )

            _angles = _edit_model == "qwen_angles"
            _lora = qwen_angles_lora() if _angles else None
            _lora_strength = float(getattr(cfg, "qwen_edit_angles_strength", QWEN_ANGLES_STRENGTH)) if _angles else 0.9
            if _angles:
                _prompt = qwen_angles_prompt(
                    str(getattr(cfg, "qwen_edit_angles_azimuth", "front view") or "front view"),
                    str(getattr(cfg, "qwen_edit_angles_elevation", "eye-level shot") or "eye-level shot"),
                    str(getattr(cfg, "qwen_edit_angles_distance", "medium shot") or "medium shot"),
                )
            else:
                _prompt = str(getattr(cfg, "ideogram_prompt", "") or "")
            _emit(StageStarted(stage="qwen_edit", total_frames=1))
            t_ide = time.time()
            log.info("Qwen-Image-Edit-2511%s: %s (%d steps, seed %d, guidance %g%s)",
                     " Multiple Angles" if _angles else "",
                     _prompt[:200],
                     int(getattr(cfg, "ideogram_steps", 40) or 40),
                     int(getattr(cfg, "ideogram_seed", 0) or 0),
                     float(getattr(cfg, "qwen_edit_guidance", 4.0)),
                     f", LoRA {_lora.name} @{_lora_strength:g}" if _lora is not None else "")
            frame = qwen_edit(
                frame,
                _prompt,
                steps=int(getattr(cfg, "ideogram_steps", 40) or 40),
                seed=int(getattr(cfg, "ideogram_seed", 0) or 0),
                guidance=float(getattr(cfg, "qwen_edit_guidance", 4.0)),
                lora=_lora,
                lora_strength=_lora_strength,
                control=control,
            )
            h, w = frame.shape[:2]
            _emit(StageFinished(stage="qwen_edit", elapsed_s=time.time() - t_ide))
        else:
            from ..stages.ideogram import ideogram_edit

            _emit(StageStarted(stage="ideogram", total_frames=1))
            t_ide = time.time()
            log.info("Ideogram 4.6 edit: %s (%s, %d steps, seed %d)",
                     str(getattr(cfg, "ideogram_prompt", ""))[:200], getattr(cfg, "ideogram_variant", "fp8"),
                     int(getattr(cfg, "ideogram_steps", 12) or 12), int(getattr(cfg, "ideogram_seed", 0) or 0))
            frame = ideogram_edit(
                frame,
                str(getattr(cfg, "ideogram_prompt", "") or ""),
                variant=str(getattr(cfg, "ideogram_variant", "fp8") or "fp8"),
                steps=int(getattr(cfg, "ideogram_steps", 12) or 12),
                seed=int(getattr(cfg, "ideogram_seed", 0) or 0),
                snapback=bool(getattr(cfg, "ideogram_snapback", True)),
                control=control,
            )
            h, w = frame.shape[:2]
            _emit(StageFinished(stage="ideogram", elapsed_s=time.time() - t_ide))

    # Images: no temporal stages (interpolation / stereo / audio) and no scene split / HDR.
    icfg = dataclasses.replace(
        cfg,
        fi_enabled=False,
        depth_enabled=False,
        stereo_enabled=False,
        audio_enhance_enabled=False,
        audio_passthrough=False,
        scene_split=False,
        hdr_enabled=False,
    )
    stages = build_stage_chain(icfg)
    ctx = StageContext(
        w, h, "1", 0, 0, 1, input_path=input_path, expected_out_frames=1, control=control,
    )
    out_w, out_h = w, h
    for st in stages:
        out_w, out_h = st.output_dims(StageContext(out_w, out_h, "1"))

    out_frame = frame
    try:
        for st in stages:
            if control.cancelled:
                raise PipelineCancelled()
            control.wait_if_paused()
            _emit(StageStarted(stage=st.name, total_frames=1))
            t_st = time.time()
            stream = st.process(iter([out_frame]), ctx)
            frames = list(stream)
            if not frames:
                raise RuntimeError(f"Stage '{st.name}' produced no frame for the image.")
            out_frame = frames[0]
            _emit(StageFinished(stage=st.name, elapsed_s=time.time() - t_st))
            try:  # free the stage's GPU models before the next stage loads
                st.unload()
            except Exception as exc:  # noqa - cleanup must never fail a job
                log.warning("Unloading stage %s failed: %s", st.name, exc)
            _empty_cuda_cache()
    except PipelineCancelled:
        log.warning("Image pipeline cancelled by user.")
        raise
    finally:
        _release_stages(stages)

    _emit(StageStarted(stage="encode", total_frames=1))
    t_enc = time.time()
    fmt = (cfg.image_output_format or "png").lower()
    if fmt not in IMAGE_OUTPUT_FORMATS:
        raise ValueError(f"Unknown image output format {fmt!r} (known: {', '.join(IMAGE_OUTPUT_FORMATS)})")
    out = encode_image(out_frame, output_path, fmt=fmt, quality=cfg.image_quality)
    _emit(StageFinished(stage="encode", elapsed_s=time.time() - t_enc))

    elapsed = time.time() - t0
    out_h, out_w = out_frame.shape[:2]
    result = {
        "output_path": str(out),
        "elapsed_s": elapsed,
        "segments_total": 1,
        "resumed_from": 0,
        "output_fps": "0",
        "hdr_peak_nits": None,
        "output_frames": 1,
        "output_width": int(out_w),
        "output_height": int(out_h),
        "depth": None,
        "report": None,
        "report_files": None,
    }
    _emit(JobFinished(ok=True, output_path=str(out), elapsed_s=elapsed))
    return result
