"""Audio enhancement pass: neural denoise (RNNoise via FFmpeg ``arnndn``),
48 kHz bandwidth upsampling (soxr + air shelf) and loudness normalisation.

Runs as one FFmpeg filter pass over the input's audio track (or an external
audio file given by ``AudioConfig.source``) and writes an encoded audio file
(AAC in ``.m4a`` for mp4, FLAC for mkv) that the final encode stream-copies in
place of the passthrough track.

The FFmpeg modes work with FFmpeg alone (CPU and GPU machines alike).  The
AudioSR + Demucs modes (``separate_sr_remix`` / ``separate_sr_multichannel``)
need ``torchaudio``, which has no build that loads against the app venv's
torch 2.12, so they run in ``engines/venv_audio`` (see ``engine_audio.py``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ...models.downloader import download_model
from ...models.registry import get_model
from ..ingest import find_ffmpeg, probe_audio, run_hidden

log = logging.getLogger(__name__)

#: Enhancement modes (FFmpeg-only), plus the engine modes handled by
#: :mod:`aive.stages.audio.engine_audio` (Demucs separation + AudioSR, engines/venv_audio).
MODES = (
    "denoise",
    "upsample48k",
    "denoise_upsample48k",
    "loudnorm",
    "separate_sr_remix",
    "separate_sr_multichannel",
    "overtone",
)
#: Denoise choices: RNNoise neural models (FFmpeg arnndn) or FFmpeg's own afftdn.
DENOISE_CHOICES = ("rnnoise_sh", "rnnoise_mp", "afftdn")
#: Streaming loudness target (EBU R128).
TARGET_LUFS = -16.0


@dataclass
class AudioConfig:
    """User-facing audio enhancement settings."""

    enabled: bool = False
    mode: str = "denoise"  # one of MODES
    denoise: str = "rnnoise_sh"  # rnnoise_sh | rnnoise_mp | afftdn
    source: str | None = None  # external audio file instead of the video's own track
    # engine modes (separate_sr_remix | separate_sr_multichannel):
    sr_model: str = "basic"  # AudioSR checkpoint: basic | speech | none
    sr_steps: int = 50  # AudioSR DDIM steps
    stems: tuple[str, ...] = ("vocals", "drums", "bass", "other")
    separator: str = "demucs"  # demucs | deformer_m | deformer_s | deformer_paper | deformer_paper_adv
    # overtone mode (48 kHz stereo bandwidth extension):
    overtone_variant: str = "base"  # base | small
    overtone_steps: int = 2  # flow-matching steps (2 = default)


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
    control=None,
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
    from .engine_audio import ENGINE_AUDIO_MODES

    if cfg.mode in ENGINE_AUDIO_MODES:
        from .engine_audio import separate_and_enhance

        return separate_and_enhance(source, out_base, cfg, container=container, control=control)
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
