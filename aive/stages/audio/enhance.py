"""Audio enhancement pass: neural denoise (RNNoise via FFmpeg ``arnndn``),
48 kHz bandwidth upsampling (soxr + air shelf) and loudness normalisation.

Runs as one FFmpeg filter pass over the input's audio track (or an external
audio file given by ``AudioConfig.source``) and writes an encoded audio file
(AAC in ``.m4a`` for mp4, FLAC for mkv) that the final encode stream-copies in
place of the passthrough track.

Why not AudioSR / Demucs here: both need ``torchaudio``, and torchaudio's last
release (2.11.1) has no build that loads against torch 2.12 (verified:
``libtorchaudio.pyd`` fails to load).  Everything in this module works with
FFmpeg alone, so it runs on CPU and GPU machines alike.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ...models.downloader import download_model
from ...models.registry import get_model
from ..ingest import find_ffmpeg, probe_audio, run_hidden

log = logging.getLogger(__name__)

#: Enhancement modes.
MODES = ("denoise", "upsample48k", "denoise_upsample48k", "loudnorm")
#: Denoise choices: RNNoise neural models (FFmpeg arnndn) or FFmpeg's own afftdn.
DENOISE_CHOICES = ("rnnoise_sh", "rnnoise_mp", "afftdn")
#: Streaming loudness target (EBU R128).
TARGET_LUFS = -16.0


@dataclass
class AudioConfig:
    """User-facing audio enhancement settings."""

    enabled: bool = False
    mode: str = "denoise"  # denoise | upsample48k | denoise_upsample48k | loudnorm
    denoise: str = "rnnoise_sh"  # rnnoise_sh | rnnoise_mp | afftdn
    source: str | None = None  # external audio file instead of the video's own track


def _escape_filter_path(path: str | Path) -> str:
    """Escape a path for use as an FFmpeg filter option value (filtergraph syntax)."""
    p = str(path).replace("\\", "/")
    return p.replace(":", "\\:").replace("'", "\\'")


def audio_filter_chain(cfg: AudioConfig) -> str:
    """FFmpeg ``-af`` chain for the configured enhancement mode."""
    parts: list[str] = []
    if cfg.mode in ("denoise", "denoise_upsample48k"):
        if cfg.denoise == "afftdn":
            # adaptive FFT denoiser, tracking the noise profile (no model needed)
            parts.append("afftdn=nr=12:nf=-40:tn=1")
        else:
            info = get_model(cfg.denoise, task="audio")
            model = download_model(info)
            parts.append(f"arnndn=m='{_escape_filter_path(model)}'")
    if cfg.mode in ("upsample48k", "denoise_upsample48k"):
        # soxr resample to 48 kHz, then a gentle air shelf above 12 kHz
        parts.append("aresample=48000:resampler=soxr:precision=28")
        parts.append("highshelf=f=12000:t=q:w=1:g=2")
    if cfg.mode == "loudnorm":
        parts.append(f"loudnorm=I={TARGET_LUFS:.0f}:TP=-1.5:LRA=11")
    if not parts:
        raise ValueError(f"Unknown audio enhancement mode: {cfg.mode!r} (expected one of {MODES})")
    return ",".join(parts)


def enhance_audio(
    source: str | Path,
    out_base: str | Path,
    cfg: AudioConfig,
    container: str = "mp4",
) -> Path | None:
    """Run the enhancement chain on ``source``'s audio and write an encoded file.

    Returns ``None`` when ``source`` has no audio stream (nothing to enhance).
    Output: AAC 256k in ``.m4a`` for mp4 containers, FLAC in ``.flac`` for mkv —
    both stream-copy cleanly into the final encode.
    """
    streams = probe_audio(source)
    if not streams:
        log.info("Audio enhancement: %s has no audio stream; skipping.", source)
        return None
    chain = audio_filter_chain(cfg)
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    if container == "mkv":
        out_path = out_base.with_suffix(".flac")
        codec = ["-c:a", "flac", "-compression_level", "8"]
        if "loudnorm" in chain:
            # loudnorm emits 192000-sample frames; FLAC rejects that block size,
            # so re-chunk through aresample (same 48 kHz rate, no resampling).
            chain += ",aresample=48000"
    else:
        out_path = out_base.with_suffix(".m4a")
        codec = ["-c:a", "aac", "-b:a", "256k"]

    cmd = [find_ffmpeg(), "-v", "error", "-y", "-i", str(source), "-vn", "-sn", "-dn"]
    if "upsample48k" in cfg.mode:
        cmd += ["-ar", "48000"]
    cmd += ["-af", chain, *codec, str(out_path)]
    log.info("Audio enhancement (%s): %s -> %s", cfg.mode, source, out_path)
    proc = run_hidden(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio enhancement failed (rc={proc.returncode}): {proc.stderr[:2000]}"
        )
    return out_path
