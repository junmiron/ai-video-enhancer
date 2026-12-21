"""Engine-backed audio modes: Demucs stem separation + AudioSR 48 kHz super-resolution.

These modes need ``torchaudio`` and AudioSR's pinned stack (numpy<=1.23.5,
librosa==0.9.2, transformers==4.30.2), which cannot load in the app venv
(torch 2.12, Python 3.14).  They therefore run in ``engines/venv_audio``
(Python 3.11, torch/torchaudio 2.10, demucs 4.1, audiosr 0.0.7), created by
``python engines/setup_engines.py audio``.

Flow (``engines/helpers/engine_audio.py``):

1. Demucs (``htdemucs``) separates the audio into stems
   (vocals, drums, bass, other).
2. AudioSR (``basic`` or ``speech``) super-resolves every stem channel to 48 kHz.
3. Recombine:
   * ``separate_sr_remix``        stems summed -> stereo
   * ``separate_sr_multichannel`` stems as channel pairs -> 8-channel 7.1
     (FL/FR vocals, FC/LFE drums, BL/BR bass, SL/SR other)

Output: AAC (``.m4a``, 256k stereo / 512k 8-channel) for mp4 containers, FLAC
for mkv — both stream-copy into the final encode.
"""
from __future__ import annotations

import collections
import logging
import os
import subprocess
from pathlib import Path

from ..ingest import find_ffmpeg, popen_hidden, probe_audio, run_hidden
from ..upscale.engine_runner import _engine_env, _helper, engine_python, engines_dir

log = logging.getLogger(__name__)

#: Audio modes handled by the engine (Demucs + AudioSR).
ENGINE_AUDIO_MODES = ("separate_sr_remix", "separate_sr_multichannel")
#: AudioSR checkpoint choice (``none`` = separate + 48 kHz resample only).
AUDIOSR_MODELS = ("basic", "speech", "none")
#: Demucs stems (htdemucs order).
STEMS = ("vocals", "drums", "bass", "other")
#: Stem separators: Demucs htdemucs, or DeFormer (facebook/DeFormer) checkpoints.
#: DeFormer separates 12 stems, folded into the same 4 groups (vocals, drums, bass,
#: other) for remix / multichannel; all 12 are kept under stems/deformer/.
SEPARATORS: dict[str, tuple[str, str]] = {
    "demucs": ("demucs", ""),
    "deformer_m": ("deformer", "deformer_m.pt"),
    "deformer_s": ("deformer", "deformer_s.pt"),
    "deformer_paper": ("deformer", "deformer_paper.pt"),
    "deformer_paper_adv": ("deformer", "deformer_paper_adv.pt"),
}
DEFAULT_SEPARATOR = "demucs"
#: DeFormer checkpoint folder under engines/apps/audio.
DEFORMER_DIRNAME = "deformer"


def audio_engine_installed() -> bool:
    """True when engines/venv_audio has demucs + audiosr installed."""
    python = engine_python("audio")
    if not python.exists():
        return False
    sp = python.parent.parent / "Lib" / "site-packages"
    return (sp / "audiosr").exists() and (sp / "demucs").exists()


def audio_engine_hint() -> str:
    return (
        "Audio engine (Demucs + AudioSR) is not installed. "
        "Run: python engines/setup_engines.py audio"
    )


def deformer_installed() -> bool:
    """True when the DeFormer package and its default checkpoint are installed."""
    python = engine_python("audio")
    if not python.exists():
        return False
    sp = python.parent.parent / "Lib" / "site-packages"
    ckpt = engines_dir() / "apps" / "audio" / DEFORMER_DIRNAME / "deformer_m.pt"
    return (sp / "deformer").exists() and ckpt.exists()


def deformer_hint() -> str:
    return (
        "DeFormer is not installed. Run: python engines/setup_engines.py audio "
        "(installs the deformer package and its checkpoints)"
    )


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch is a hard dependency
        return "cpu"


def _encode(wav: Path, out_base: Path, container: str, channels: int) -> Path:
    """Encode the engine's float WAV into the container's audio format."""
    out_base = Path(out_base)
    if container == "mkv":
        out = out_base.with_suffix(".flac")
        codec = ["-c:a", "flac", "-compression_level", "8"]
    else:
        out = out_base.with_suffix(".m4a")
        codec = ["-c:a", "aac", "-b:a", "512k" if channels > 2 else "256k"]
    cmd = [find_ffmpeg(), "-v", "error", "-y", "-i", str(wav), "-ar", "48000"]
    if channels == 8:
        # name the 7.1 channel layout so AAC/FLAC carry it (stems in pair order)
        cmd += ["-af", "aformat=channel_layouts=7.1"]
    cmd += [*codec, str(out)]
    proc = run_hidden(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio encode failed (rc={proc.returncode}): {proc.stderr[:2000]}")
    return out


def separate_and_enhance(
    source: str | Path,
    out_base: str | Path,
    cfg,
    container: str = "mp4",
) -> Path | None:
    """Run Demucs + AudioSR on ``source``'s audio; returns the encoded file.

    ``cfg`` is an :class:`aive.stages.audio.enhance.AudioConfig` with ``mode`` one of
    :data:`ENGINE_AUDIO_MODES`, ``sr_model`` (basic/speech/none), ``sr_steps`` and
    ``stems``.  Returns ``None`` when ``source`` has no audio stream.
    """
    streams = probe_audio(source)
    if not streams:
        log.info("Audio engine: %s has no audio stream; skipping.", source)
        return None
    if not audio_engine_installed():
        raise RuntimeError(audio_engine_hint())

    multichannel = cfg.mode == "separate_sr_multichannel"
    stems = tuple(getattr(cfg, "stems", None) or STEMS)
    separator = getattr(cfg, "separator", None) or DEFAULT_SEPARATOR
    if separator not in SEPARATORS:
        raise ValueError(f"Unknown audio separator {separator!r} (expected one of {list(SEPARATORS)})")
    sep_kind, deformer_model = SEPARATORS[separator]
    if sep_kind == "deformer" and not deformer_installed():
        raise RuntimeError(deformer_hint())
    out_base = Path(out_base)
    work = out_base.parent / (out_base.name + "_engine")
    work.mkdir(parents=True, exist_ok=True)
    wav = work / "enhanced.wav"
    wav.unlink(missing_ok=True)

    helper = _helper("engine_audio.py")
    app_dir = engines_dir() / "apps" / "audio"
    app_dir.mkdir(parents=True, exist_ok=True)
    env = _engine_env("audio")
    env["HF_HOME"] = str(app_dir / "hf")
    env["TORCH_HOME"] = str(app_dir / "torch")
    cmd = [
        str(engine_python("audio")), "-u", str(helper),
        "--in", str(source), "--out", str(wav),
        "--mode", "multichannel" if multichannel else "remix",
        "--stems", ",".join(stems),
        "--separator", sep_kind,
        "--sr-model", getattr(cfg, "sr_model", "basic") or "basic",
        "--steps", str(int(getattr(cfg, "sr_steps", 50) or 50)),
        "--device", _device(),
        "--stems-dir", str(work / "stems"),
    ]
    if sep_kind == "deformer":
        cmd += ["--deformer-model", deformer_model, "--deformer-dir", str(app_dir / DEFORMER_DIRNAME)]
    log.info(
        "Audio engine (%s): %s + AudioSR %s (%d steps) on stems %s -> %s",
        cfg.mode, f"DeFormer {deformer_model}" if sep_kind == "deformer" else "demucs htdemucs",
        getattr(cfg, "sr_model", "basic"), int(getattr(cfg, "sr_steps", 50) or 50),
        ",".join(stems), source,
    )
    proc = popen_hidden(
        cmd, cwd=str(app_dir), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    tail: collections.deque[str] = collections.deque(maxlen=40)
    last_pct = -1
    assert proc.stdout is not None
    try:
        for line in iter(proc.stdout.readline, ""):
            line = line.rstrip()
            if not line:
                continue
            tail.append(line)
            if line.startswith("PROGRESS "):
                try:
                    pct = int(float(line.split()[1]) * 100)
                except Exception:
                    pct = -1
                if pct >= last_pct + 5:
                    last_pct = pct
                    log.info("Audio engine %d%%: %s", pct, " ".join(line.split()[2:]))
            else:
                log.debug("[audio] %s", line)
        rc = proc.wait()
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
    if rc != 0 or not wav.exists():
        raise RuntimeError(f"Audio engine failed (rc={rc}): {' | '.join(list(tail)[-8:])}")

    out = _encode(wav, out_base, container, 8 if multichannel else 2)
    log.info("Audio engine wrote %s (%s)", out, "8-channel 7.1" if multichannel else "stereo")
    return out
