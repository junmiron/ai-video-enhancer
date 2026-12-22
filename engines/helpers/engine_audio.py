#!/usr/bin/env python
"""Audio engine: Demucs stem separation + AudioSR 48 kHz super-resolution.

Runs inside ``engines/venv_audio`` (Python 3.11, torch 2.10 + torchaudio 2.10,
demucs 4.1, audiosr 0.0.7).  Used by the app's audio modes
``separate_sr_remix`` and ``separate_sr_multichannel``:

  1. Stem separation — either Demucs (``htdemucs``: vocals, drums, bass, other)
     or DeFormer (facebook/DeFormer: 12 instrument stems folded into the same 4
     groups; all 12 are kept under ``--stems-dir/deformer/``).
  2. AudioSR (``basic`` music/general or ``speech``) super-resolves every stem
     channel to 48 kHz (one DDIM run per channel).
  3. Output:
       --mode remix          sum of the 48 kHz stems -> stereo WAV
       --mode multichannel   stems as channel pairs -> 8-channel WAV in 7.1 order
                             (FL/FR vocals, FC/LFE drums, BL/BR bass, SL/SR other)
     --stems-dir DIR         also keep each 48 kHz stem as <stem>.wav (stereo)
     --sr-model none         skip AudioSR (only separate + resample to 48 kHz)

Progress lines on stdout: ``PROGRESS <0..1> <phase>``; diagnostics on stderr.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import tempfile
import time
from pathlib import Path

SR_OUT = 48000


def log(msg: str) -> None:
    sys.stderr.write(f"[audio] {msg}\n")
    sys.stderr.flush()


def progress(value: float, phase: str) -> None:
    print(f"PROGRESS {min(1.0, max(0.0, value)):.4f} {phase}", flush=True)


def _patch_torchaudio_load() -> None:
    """torchaudio >= 2.9 routes load() through TorchCodec; use soundfile instead.

    AudioSR calls ``torchaudio.load`` on WAV files only, and the Windows
    torchaudio wheels have no bundled decoder, so swap in a soundfile-based
    loader (same return contract: float32 tensor [channels, samples], rate).
    """
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    def _load(path, *args, **kwargs):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)), int(sr)

    torchaudio.load = _load


def _patch_torch_load() -> None:
    """AudioSR loads its official HF checkpoint with ``torch.load``.

    torch >= 2.6 defaults to ``weights_only=True``, which already handles the
    checkpoint's ``{"state_dict": tensors}`` layout.  Only if that raises a pickle
    error do we retry with ``weights_only=False`` — safe here because the file is
    the official Hugging Face checkpoint fetched over HTTPS by huggingface_hub.
    """
    import torch

    orig = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", True)
        try:
            return orig(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if "weights_only" not in msg and "unpickl" not in msg and "unsupported global" not in msg:
                raise
            kwargs["weights_only"] = False
            return orig(*args, **kwargs)

    torch.load = _load


def _patch_audiosr_lowpass() -> None:
    """AudioSR's lowpass picks a 24 kHz cutoff when the input has almost no content
    (or a very low detected cutoff), which makes scipy's elliptic filter reject
    Wn == 1.0 ("critical frequencies must be 0 < Wn < 1").  Clamp the cutoff into
    a valid range so quiet / bass-only stems do not crash the pass.
    """
    import audiosr.utils as au

    orig = au.lowpass

    def _safe(data, highcut, fs, order=5, _type="butter", **kwargs):
        nyq = 0.5 * float(fs)
        highcut = min(max(float(highcut), 200.0), 0.98 * nyq)
        return orig(data, highcut, fs, order=order, _type=_type, **kwargs)

    au.lowpass = _safe


def _read_audio_48k_stereo(path: str):
    """Read any audio file as float32 [2, N] at 48 kHz (via ffmpeg + soundfile)."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    import subprocess

    ffmpeg = os.environ.get("AIVE_FFMPEG") or "ffmpeg"
    with tempfile.TemporaryDirectory(prefix="aive_aud_") as td:
        wav = os.path.join(td, "in.wav")
        cmd = [ffmpeg, "-v", "error", "-y", "-i", path, "-vn", "-ac", "2", "-ar", str(SR_OUT),
               "-c:a", "pcm_f32le", wav]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(wav):
            raise RuntimeError(f"ffmpeg could not decode {path}: {proc.stderr[:400]}")
        data, sr = sf.read(wav, dtype="float32", always_2d=True)
    t = torch.from_numpy(np.ascontiguousarray(data.T))  # [C, N]
    if t.shape[0] == 1:
        t = t.repeat(2, 1)
    return t[:2].contiguous()


#: DeFormer (facebook/DeFormer) 12 stems in output order and how they fold into the
#: four processing groups the remix / multichannel modes use.
DEFORMER_STEMS = (
    "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind",
    "pitched_perc", "keys", "sitar", "sfx", "strings",
)
DEFORMER_GROUPS = {
    "vocals": ("vocals",),
    "drums": ("drums",),
    "bass": ("bass",),
    "other": ("piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"),
}
DEFORMER_MODELS = ("deformer_m.pt", "deformer_s.pt", "deformer_paper.pt", "deformer_paper_adv.pt")


def group_deformer_stems(stems: dict) -> dict:
    """Fold DeFormer's 12 stems into the 4 processing groups (vocals, drums, bass, other)."""
    out = {}
    for group, members in DEFORMER_GROUPS.items():
        present = [stems[m] for m in members if m in stems]
        if present:
            out[group] = sum(present) if len(present) > 1 else present[0]
    return out


def make_slotwise_decode(readout_cls):
    """Build a memory-bounded ``DeFormer._decode`` (same math as upstream, slot by slot).

    Upstream folds the K=12 slot rows into the batch of the shared decoder and repeats the
    encoder skips K times; the fusion tensors then reach ~2.6 GB fp32 per layer and the
    forward reserves 25-30 GB.  On a 32 GB card (Windows WDDM) that spills to shared memory
    and one 4 s window takes ~80 s instead of ~1 s.  Decoding one slot row at a time and
    running the per-slot readout once on the assembled batch is bit-identical to upstream
    (measured max |diff| = 0.0 on deformer_s) and brings the peak to 6.6-14 GB.
    """

    def _decode(self, x, levels, rows_per_item, summed_readout=False):
        pairs = list(zip(self.fusions, self.upsamplers, reversed(levels)))
        k_slots = int(rows_per_item)
        if k_slots <= 1 or summed_readout:
            # single-row path (B rows) and the additivity probe: upstream behaviour
            for fusion, upsample, (skip, sizes, sizes_in) in pairs:
                x = fusion(x, skip)
                if summed_readout and isinstance(upsample, readout_cls):
                    x = upsample.forward_summed(x, sizes, sizes_in)
                else:
                    x = upsample(x, sizes, sizes_in)
            return x
        import torch

        outs = []
        last = None
        for k in range(k_slots):
            xr = x[k::k_slots]  # one slot row: [B, C, Fr, T] (skip already has B rows)
            for fusion, upsample, (skip, sizes, sizes_in) in pairs:
                xr = fusion(xr, skip)
                if isinstance(upsample, readout_cls):
                    last = (upsample, sizes, sizes_in)
                    continue
                xr = upsample(xr, sizes, sizes_in)
            outs.append(xr)
        x = torch.stack(outs, dim=1).flatten(0, 1)  # [B*K, C, Fr, T] in (b, k) order
        upsample, sizes, sizes_in = last
        return upsample(x, sizes, sizes_in)

    _decode._aive_slotwise = True
    return _decode


def patch_deformer_decode() -> None:
    """Install the slot-wise decoder on ``deformer.model.deformer.DeFormer`` (idempotent)."""
    from deformer.model.blocks import PerSlotReadout
    from deformer.model.deformer import DeFormer

    if getattr(DeFormer, "_aive_slotwise_decode", False):
        return
    DeFormer._decode = make_slotwise_decode(PerSlotReadout)
    DeFormer._aive_slotwise_decode = True
    log("deformer: slot-wise decoder patch installed (bounded VRAM, bit-identical)")


def separate_deformer(path: str, checkpoint: str, device: str):
    """DeFormer 12-stem separation -> ({all 12 stems: tensor [2, N] @ 48 kHz}, 48000)."""
    import torch
    from deformer import Separator, load_model

    t0 = time.time()
    patch_deformer_decode()
    wav = _read_audio_48k_stereo(path)  # [2, N] float32 @ 48 kHz
    model = load_model(checkpoint, device=device)
    sep = Separator(model)
    # One 4 s window per forward; emit a progress line per 5% of them (the forward is the slow part).
    try:
        n_model = int(round(wav.shape[-1] * float(model.cfg.sample_rate) / SR_OUT))
        total_w = max(1, len(sep._window_starts(n_model)))
    except Exception:
        total_w = 1
    orig_forward = model.forward
    state = {"n": 0, "pct": -1}

    def _fwd(*a, **kw):
        out = orig_forward(*a, **kw)
        state["n"] += 1
        pct = int(20 * state["n"] / total_w)
        if pct > state["pct"]:
            state["pct"] = pct
            progress(0.02 + 0.28 * min(1.0, state["n"] / total_w),
                     f"deformer window {state['n']}/{total_w}")
        return out

    model.forward = _fwd
    try:
        stems = sep.separate(wav, SR_OUT)  # resamples to 44.1 kHz and back inside
    finally:
        try:
            del model.forward
        except Exception:
            pass
    stems = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in stems.items()}
    log(f"deformer {os.path.basename(checkpoint)}: {len(stems)} stems in {time.time() - t0:.1f}s")
    return stems, SR_OUT


def separate(path: str, model: str, device: str):
    """Demucs separation -> ({stem: tensor [2, N]}, samplerate)."""
    import torch
    from demucs.api import Separator

    t0 = time.time()
    sep = Separator(model=model, device=device, shifts=1, overlap=0.25, split=True, progress=False)
    _, stems = sep.separate_audio_file(Path(path))
    stems = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in stems.items()}
    log(f"demucs {model}: {', '.join(f'{k} {tuple(v.shape)}' for k, v in stems.items())} in {time.time() - t0:.1f}s")
    return stems, int(sep.samplerate)


def _resample(tensor, sr_in: int, sr_out: int):
    import torchaudio

    if sr_in == sr_out:
        return tensor
    return torchaudio.functional.resample(tensor, sr_in, sr_out)


SR_CHUNK_S = 10.24   # AudioSR is trained on 5.12/10.24 s clips (its own warning for longer input)
SR_HOP_S = 5.12      # 50 % overlap between consecutive chunks, linear crossfade on assembly


def _chunk_starts(total: int, chunk: int, hop: int) -> list[int]:
    """Start offsets of the AudioSR chunks covering ``total`` samples (last chunk ends at total)."""
    if total <= chunk:
        return [0]
    starts = list(range(0, total - chunk + 1, hop))
    if starts[-1] + chunk < total:
        starts.append(total - chunk)
    return starts


def crossfade_chunks(chunks: list[tuple[int, "object"]], total: int, hop: int) -> "object":
    """Assemble ``(start, samples)`` chunks: linear fade-in/out over the overlap, normalised."""
    import numpy as np

    out = np.zeros(total, dtype=np.float32)
    wsum = np.zeros(total, dtype=np.float32)
    last = len(chunks) - 1
    for i, (start, chunk) in enumerate(chunks):
        n = min(len(chunk), total - start)
        if n <= 0:
            continue
        w = np.ones(n, dtype=np.float32)
        k = min(hop, n)
        if i > 0:
            w[:k] = np.linspace(0.0, 1.0, k + 2, dtype=np.float32)[1:-1]
        if i < last:
            w[n - k:] = np.linspace(1.0, 0.0, k + 2, dtype=np.float32)[1:-1]
        out[start:start + n] += np.asarray(chunk[:n], dtype=np.float32) * w
        wsum[start:start + n] += w
    nz = wsum > 1e-6
    out[nz] /= wsum[nz]
    return out


def super_resolve_stem(model, stem_tensor, sr_in: int, tmpdir: Path, args, on_progress=None) -> "object":
    """AudioSR every channel of one stem to 48 kHz; returns float32 [C, N48] numpy.

    Each mono channel is run in ``SR_CHUNK_S`` windows (``SR_HOP_S`` hop) and crossfaded.
    AudioSR's DiT attends over the whole latent sequence: one 232 s channel in a single call
    reserves ~31 GB VRAM + 80 GB RAM, spills to Windows shared memory and runs for over an
    hour without any progress; 10.24 s chunks peak at ~27 GB and run at 2.5-4x realtime.
    """
    import numpy as np
    import soundfile as sf
    import audiosr

    t48 = _resample(stem_tensor, sr_in, SR_OUT)
    expected = t48.shape[-1]
    n_ch = t48.shape[0]
    out = np.zeros((n_ch, expected), dtype=np.float32)
    if args.sr_model == "none":
        out[:] = t48.numpy()
        return out
    mono = tmpdir / "mono_in.wav"
    chunk = int(SR_CHUNK_S * SR_OUT)
    hop = int(SR_HOP_S * SR_OUT)
    starts = _chunk_starts(expected, chunk, hop)
    for c in range(n_ch):
        data = t48[c].numpy()
        parts: list[tuple[int, "object"]] = []
        for i, st in enumerate(starts):
            seg = data[st:st + chunk]
            sf.write(str(mono), seg, SR_OUT, subtype="FLOAT")
            wf = audiosr.super_resolution(
                model, str(mono), seed=args.seed, ddim_steps=args.steps, guidance_scale=args.guidance
            )
            y = np.asarray(wf, dtype=np.float32).reshape(-1)
            if y.shape[0] >= seg.shape[0]:
                y = y[:seg.shape[0]]
            else:
                y = np.pad(y, (0, seg.shape[0] - y.shape[0]))
            parts.append((st, y))
            if on_progress is not None:
                on_progress((c + (i + 1) / len(starts)) / n_ch,
                            f"ch {c + 1}/{n_ch} chunk {i + 1}/{len(starts)}")
        out[c] = crossfade_chunks(parts, expected, hop)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Demucs + AudioSR audio engine")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True, help="output WAV (remix: stereo, multichannel: 2*len(stems) channels)")
    ap.add_argument("--mode", default="remix", choices=("remix", "multichannel"))
    ap.add_argument("--demucs", default="htdemucs", help="demucs model name or 'none'")
    ap.add_argument("--separator", default="demucs", choices=("demucs", "deformer"),
                    help="stem separator: Demucs htdemucs (4 stems) or DeFormer (12 stems)")
    ap.add_argument("--deformer-model", dest="deformer_model", default="deformer_m.pt",
                    help="DeFormer checkpoint file inside --deformer-dir")
    ap.add_argument("--deformer-dir", dest="deformer_dir", default="",
                    help="folder holding the DeFormer checkpoints (default: $AIVE_DEFORMER_DIR or ./deformer)")
    ap.add_argument("--stems", default="vocals,drums,bass,other")
    ap.add_argument("--sr-model", dest="sr_model", default="basic", choices=("basic", "speech", "none"))
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stems-dir", dest="stems_dir", default="")
    a = ap.parse_args()

    import numpy as np
    import soundfile as sf

    want_stems = [s.strip() for s in a.stems.split(",") if s.strip()]
    if a.separator == "deformer":
        ddir = a.deformer_dir or os.environ.get("AIVE_DEFORMER_DIR") or "deformer"
        ckpt = os.path.join(ddir, a.deformer_model)
        if not os.path.isfile(ckpt):
            raise SystemExit(
                f"DeFormer checkpoint not found: {ckpt} "
                "(run: python engines/setup_engines.py audio, or pass --deformer-dir)"
            )
        progress(0.02, "deformer separation")
        all_stems, sr = separate_deformer(a.inp, ckpt, a.device)
        if a.stems_dir:
            d = Path(a.stems_dir) / "deformer"
            d.mkdir(parents=True, exist_ok=True)
            for name, t in all_stems.items():
                sf.write(str(d / f"{name}.wav"), t.numpy().T, sr, subtype="FLOAT")
        stems = group_deformer_stems(all_stems)
        stems = {k: v for k, v in stems.items() if k in want_stems} or stems
    else:
        progress(0.02, "demucs separation")
        if a.demucs == "none":
            stems = {"mix": _read_audio_48k_stereo(a.inp)}
            sr = SR_OUT
        else:
            stems, sr = separate(a.inp, a.demucs, a.device)
            stems = {k: v for k, v in stems.items() if k in want_stems} or stems
    ordered = [s for s in want_stems if s in stems] or list(stems)
    if not ordered:
        raise SystemExit(f"no stems selected (available: {list(stems)})")

    # The separator's model is local to separate()/separate_deformer() and the stems are
    # already CPU tensors, so its VRAM is free once those functions return; drop the
    # allocator's cached blocks too so AudioSR (peak ~27 GB on a long channel) starts
    # from a clean pool instead of a fragmented one.
    gc.collect()
    if a.device != "cpu":
        import torch

        torch.cuda.empty_cache()
        log(f"separator done: VRAM allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB, "
            f"reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB")

    model = None
    if a.sr_model != "none":
        import audiosr

        _patch_audiosr_lowpass()
        t0 = time.time()
        model = audiosr.build_model(model_name=a.sr_model, device=a.device)
        log(f"AudioSR '{a.sr_model}' ready in {time.time() - t0:.1f}s")

    tmpdir = Path(tempfile.mkdtemp(prefix="aive_aud_sr_"))
    out_stems: dict[str, np.ndarray] = {}
    t0 = time.time()
    n_stems = len(ordered)
    for si, name in enumerate(ordered):
        progress(0.32 + 0.66 * si / n_stems, f"AudioSR {name}")

        def _prog(frac: float, msg: str, _si: int = si, _name: str = name) -> None:
            progress(0.32 + 0.66 * (_si + frac) / n_stems, f"AudioSR {_name} {msg}")

        y = super_resolve_stem(model, stems[name], sr, tmpdir, a, on_progress=_prog)
        out_stems[name] = y
        if a.stems_dir:
            Path(a.stems_dir).mkdir(parents=True, exist_ok=True)
            sf.write(str(Path(a.stems_dir) / f"{name}.wav"), y.T, SR_OUT, subtype="FLOAT")
        log(f"stem {name}: {y.shape[0]}ch x {y.shape[1]} samples @ {SR_OUT} Hz")
    log(f"AudioSR pass in {time.time() - t0:.1f}s")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if a.mode == "multichannel":
        # 7.1 channel order: FL/FR, FC/LFE, BL/BR, SL/SR -> one stem pair per 2 channels
        data = np.concatenate([out_stems[n] for n in ordered], axis=0).T  # [N, 2*stems]
        sf.write(str(out_path), data.astype(np.float32), SR_OUT, subtype="FLOAT")
        log(f"wrote {out_path} ({data.shape[1]} channels, {data.shape[0] / SR_OUT:.2f}s)")
    else:
        n = min(v.shape[1] for v in out_stems.values())
        mix = np.zeros((2, n), dtype=np.float32)
        for v in out_stems.values():
            mix += v[:, :n]
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 1.0:
            mix /= peak
        sf.write(str(out_path), mix.T, SR_OUT, subtype="FLOAT")
        log(f"wrote {out_path} (stereo remix of {ordered}, peak {peak:.3f})")
    progress(1.0, "done")
    return 0


if __name__ == "__main__":
    try:
        _patch_torch_load()
        _patch_torchaudio_load()
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        log(f"error: {exc}")
        sys.exit(1)
