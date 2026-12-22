#!/usr/bin/env python
"""Overtone helper: 48 kHz stereo bandwidth extension / codec restoration.

Runs inside ``engines/venv_overtone`` (Python 3.12, torch 2.10 cu128, overtone
0.1).  Used by the app's audio mode ``overtone``: restores compressed or
band-limited stereo audio (low-bitrate MP3/AAC/Vorbis/Opus, low-passed tracks)
to full 48 kHz stereo in a few flow-matching steps (2 by default), operating
directly in cubic-compressed Mid/Side complex STFT space (no neural vocoder).

CLI: --in --out [--variant base|small] [--steps 2] [--seed 42] [--fp16]
     [--device cuda|cpu] [--overtone-dir DIR]

The helper decodes the input with FFmpeg to a 48 kHz float32 stereo WAV, loads
the local checkpoint pair (``overtone-<variant>.safetensors`` + ``.json``) from
``--overtone-dir`` via ``Overtone.from_local`` and writes a 48 kHz float32
stereo WAV.  Progress lines on stdout: ``PROGRESS <0..1> <phase>``;
diagnostics on stderr.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SR_OUT = 48000

#: checkpoint file pair per variant (from mrfakename/overtone on Hugging Face)
OVERTONE_FILES = {
    "base": ("overtone-base.safetensors", "overtone-base.json"),
    "small": ("overtone-small.safetensors", "overtone-small.json"),
}


def log(msg: str) -> None:
    sys.stderr.write(f"[overtone] {msg}\n")
    sys.stderr.flush()


def progress(value: float, phase: str) -> None:
    print(f"PROGRESS {min(1.0, max(0.0, value)):.4f} {phase}", flush=True)


def load_stereo_48k(path: str):
    """Decode any audio file to float32 [2, N] at 48 kHz (ffmpeg -> WAV -> soundfile)."""
    import numpy as np
    import soundfile as sf

    ffmpeg = os.environ.get("AIVE_FFMPEG") or "ffmpeg"
    with tempfile.TemporaryDirectory(prefix="aive_ovt_") as td:
        wav_path = os.path.join(td, "in.wav")
        cmd = [ffmpeg, "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "2",
               "-ar", str(SR_OUT), "-c:a", "pcm_f32le", wav_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(wav_path):
            raise RuntimeError(f"ffmpeg could not decode {path}: {proc.stderr[:400]}")
        data, _sr = sf.read(wav_path, dtype="float32", always_2d=True)
    wav = np.ascontiguousarray(data.T)  # [C, N]
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    return wav[:2].astype(np.float32, copy=False)


def write_wav(path: str, wav) -> None:
    """Write float32 [2, N] @ 48 kHz as a float32 WAV."""
    import numpy as np
    import soundfile as sf

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), np.clip(np.asarray(wav).T, -1.0, 1.0), SR_OUT, subtype="FLOAT")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Overtone 48 kHz stereo bandwidth extension")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True, help="output WAV (48 kHz float32 stereo)")
    ap.add_argument("--variant", default="base", choices=tuple(OVERTONE_FILES))
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true", help="bf16 autocast on cuda (fp16 on mps)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overtone-dir", dest="overtone_dir", default="",
                    help="folder holding overtone-<variant>.safetensors/.json (default: $AIVE_OVERTONE_DIR or ./overtone)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    ddir = a.overtone_dir or os.environ.get("AIVE_OVERTONE_DIR") or "overtone"
    weights_file, config_file = OVERTONE_FILES[a.variant]
    weights = os.path.join(ddir, weights_file)
    config = os.path.join(ddir, config_file)
    for f in (weights, config):
        if not os.path.isfile(f):
            raise SystemExit(
                f"Overtone file not found: {f} (run: python engines/setup_engines.py overtone)"
            )

    progress(0.05, f"loading overtone {a.variant}")
    t0 = time.time()
    from overtone import Overtone

    model = Overtone.from_local(weights, config, device=a.device, fp16=a.fp16)
    log(f"overtone {a.variant} ready in {time.time() - t0:.1f}s (device={a.device}, fp16={a.fp16})")

    progress(0.15, "decoding audio")
    wav = load_stereo_48k(a.inp)
    dur = wav.shape[1] / SR_OUT
    log(f"input {dur:.2f}s stereo @ 48 kHz")

    steps = max(1, int(a.steps))
    progress(0.25, f"overtone enhance ({steps} steps)")
    t1 = time.time()
    out = model.enhance(wav, steps=steps, seed=int(a.seed))
    elapsed = time.time() - t1
    log(f"enhance in {elapsed:.1f}s ({dur / max(elapsed, 1e-6):.2f}x realtime)")

    import numpy as np

    out = np.asarray(out, dtype=np.float32)
    n = min(out.shape[1], wav.shape[1])
    if out.shape[1] == wav.shape[1]:
        write_wav(a.out, out)
    else:  # keep the input length exactly (pad with silence / trim)
        fixed = np.zeros_like(wav)
        fixed[:, :n] = out[:, :n]
        write_wav(a.out, fixed)
    progress(1.0, "done")
    log(f"wrote {a.out} ({wav.shape[1] / SR_OUT:.2f}s stereo @ 48 kHz)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        log(f"error: {exc}")
        sys.exit(1)
