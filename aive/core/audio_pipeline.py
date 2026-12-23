"""Audio-only pipeline (Audio tab): enhance an audio file (mp3/wav/flac/...) and write an audio file.

Reuses the existing audio enhancement chain (FFmpeg denoise / 48 kHz upsample / loudnorm,
AudioSR + Demucs/DeFormer stem modes) and then encodes to the chosen audio format
(m4a AAC 256k / flac / wav / mp3 / opus). No video decode/encode runs.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

from ..config import safe_rmtree, workspaces_dir
from ..stages.encode import AUDIO_OUTPUT_FORMATS, encode_audio
from ..stages.ingest import probe_audio_info
from .events import JobFinished, JobStarted, StageFinished, StageStarted
from .jobqueue import ControlToken, PipelineCancelled

log = logging.getLogger(__name__)


def audio_work_dir(src: str | Path, job_id: str) -> Path:
    """Temp work folder for an audio job: in the SAME folder as the original file.

    The enhanced audio (``audio_enhanced.flac`` / the engine's ``enhanced.wav`` + stems) is
    written here next to the original; the final encoded result lands beside the original too
    (``<stem>_enhanced.<fmt>``) and this work folder is removed when the job ends. Falls back
    to the AppData workspaces folder when the source folder is not writable.
    """
    src = Path(src)
    cand = src.with_name(f"{src.stem}_aive_tmp")
    try:
        if cand.exists():
            safe_rmtree(cand)
        cand.mkdir(parents=True, exist_ok=False)
        return cand
    except OSError:
        w = workspaces_dir() / job_id
        w.mkdir(parents=True, exist_ok=True)
        return w


def run_audio_pipeline(
    job_id: str,
    input_path: str | Path,
    output_path: str | Path,
    cfg,
    emit: Callable[[object], None] | None = None,
    control: ControlToken | None = None,
) -> dict:
    """Enhance one audio file. Returns a result summary dict (same keys as run_pipeline)."""
    input_path, output_path = str(input_path), str(output_path)
    t0 = time.time()

    def _emit(ev):
        if emit is not None:
            ev.job_id = job_id
            emit(ev)

    control = control or ControlToken()
    _emit(JobStarted(input_path=input_path))

    info = probe_audio_info(input_path)
    log.info(
        "Audio job: %s — %s %d Hz %d ch %.0f kbps %.1fs",
        Path(input_path).name, info.codec, info.sample_rate, info.channels, info.bitrate_kbps, info.duration_s,
    )

    work = audio_work_dir(input_path, job_id)
    log.info("Audio work folder: %s", work)
    try:
        if control.cancelled:
            raise PipelineCancelled()
        control.wait_if_paused()
        _emit(StageStarted(stage="audio", total_frames=0))
        t_audio = time.time()
        src: str | Path = input_path
        if cfg.audio_enhance_enabled:
            from ..stages.audio.enhance import AudioConfig, enhance_audio

            acfg = AudioConfig(
                enabled=True, mode=cfg.audio_enhance_mode, denoise=cfg.audio_denoise,
                source=None, sr_model=cfg.audio_sr_model, sr_steps=cfg.audio_sr_steps,
                separator=cfg.audio_separator,
                overtone_variant=getattr(cfg, "audio_overtone_variant", "base"),
                overtone_steps=getattr(cfg, "audio_overtone_steps", 2),
            )
            enhanced = enhance_audio(input_path, work / "audio_enhanced", acfg, container="mkv", control=control)
            if enhanced is not None:
                src = enhanced
        _emit(StageFinished(stage="audio", elapsed_s=time.time() - t_audio))

        if control.cancelled:
            raise PipelineCancelled()
        _emit(StageStarted(stage="encode", total_frames=0))
        t_enc = time.time()
        fmt = (cfg.audio_output_format or "m4a").lower()
        if fmt not in AUDIO_OUTPUT_FORMATS:
            raise ValueError(f"Unknown audio output format {fmt!r} (known: {', '.join(AUDIO_OUTPUT_FORMATS)})")
        out = encode_audio(src, output_path, fmt=fmt)
        _emit(StageFinished(stage="encode", elapsed_s=time.time() - t_enc))
    except PipelineCancelled:
        log.warning("Audio pipeline cancelled by user.")
        raise
    finally:
        if not getattr(cfg, "keep_workspace", False):
            safe_rmtree(work)  # temp folder cleared (Windows may hold files for a moment)

    elapsed = time.time() - t0
    result = {
        "output_path": str(out),
        "elapsed_s": elapsed,
        "segments_total": 1,
        "resumed_from": 0,
        "output_fps": "0",
        "hdr_peak_nits": None,
        "output_frames": 0,
        "output_width": 0,
        "output_height": 0,
        "depth": None,
        "report": None,
        "report_files": None,
    }
    _emit(JobFinished(ok=True, output_path=str(out), elapsed_s=elapsed))
    return result
