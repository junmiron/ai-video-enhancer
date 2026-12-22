"""Technical analysis + suggestion engine for the Home workspace.

Pure functions (no Qt, no torch): probe the file, sample a few frames for a noise
estimate, read the model manifest's VRAM requirements and return a list of
:class:`Suggestion` rows the Home page shows as checkboxes with reasons.

Content type (anime / live action / AI-generated) is NOT guessed here — the template
cards set it. Suggestions cover only what the file's technical facts and the GPU
justify: upscale scale/model, interpolation, temporal stability from the noise
estimate, audio enhancement, and a VRAM-fit model switch.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

#: Noise score above which the temporal-stability pieces are suggested.
NOISE_THRESHOLD = 0.022
#: SR model ladder used when the current model does not fit the GPU.
SR_LADDER = ("seedvr_anime", "realesrgan_x4plus", "shufflecugan_x2")


@dataclass
class Suggestion:
    key: str
    title: str
    detail: str
    fields: dict = field(default_factory=dict)
    checked: bool = True
    optional: bool = False


def _min_vram(name: str) -> float:
    try:
        from ..models.registry import get_model

        return float(getattr(get_model(name), "min_vram_gb", 0) or 0)
    except Exception:
        return 0.0


def _fits(name: str, vram_gb: float) -> bool:
    if vram_gb <= 0:
        return True  # unknown GPU: do not block
    return _min_vram(name) <= vram_gb


def _pick_sr_model(current: str | None, vram_gb: float) -> str:
    if current and _fits(current, vram_gb):
        return current
    for cand in SR_LADDER:
        if _fits(cand, vram_gb):
            return cand
    return SR_LADDER[-1]


def _channels_text(ch: int) -> str:
    return {1: "mono", 2: "stereo"}.get(ch, f"{ch} ch")


def _noise_score(frame) -> float:
    """Robust high-pass noise estimate of one RGB frame (~0.005 clean, 0.03+ noisy/grainy)."""
    import cv2
    import numpy as np

    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    mad = float(np.median(np.abs(hp - np.median(hp))))
    return 1.4826 * mad / 255.0


def _video_noise(path: str | Path, num_frames: int, samples: int) -> float | None:
    try:
        from ..stages.ingest import grab_frame

        if num_frames <= 0:
            return None
        idx = sorted({int(i * max(num_frames - 1, 0) / max(samples - 1, 1)) for i in range(samples)})
        scores = []
        for i in idx:
            fr = grab_frame(path, i)
            if fr is not None:
                scores.append(_noise_score(fr))
        return float(sum(scores) / len(scores)) if scores else None
    except Exception as exc:  # analysis must never fail the UI
        log.warning("Noise estimate failed: %s", exc)
        return None


def analyze_media(path: str | Path, sample_frames: int = 5) -> dict:
    """Technical facts about a video / audio / image file for the suggestion engine."""
    from ..stages.ingest import media_kind, probe, probe_audio, probe_audio_info, probe_image

    kind = media_kind(path)
    facts: dict = {"kind": kind, "path": str(path)}
    if kind == "video":
        info = probe(path)
        audio = None
        if info.audio_streams:
            try:
                s = probe_audio(path)[0]
                audio = {
                    "codec": str(s.get("codec_name", "")),
                    "sample_rate": int(s.get("sample_rate") or 0),
                    "channels": int(s.get("channels") or 0),
                    "bitrate_kbps": float(s.get("bit_rate") or 0) / 1000.0,
                }
            except Exception:
                audio = None
        facts.update(
            width=info.width, height=info.height, fps=info.fps_float, duration_s=info.duration_s,
            video_codec=info.video_codec, num_frames=info.num_frames, audio=audio,
            noise=_video_noise(path, info.num_frames, sample_frames),
        )
    elif kind == "audio":
        ai = probe_audio_info(path)
        facts.update(
            width=0, height=0, fps=0.0, duration_s=ai.duration_s, video_codec="", num_frames=0,
            audio={"codec": ai.codec, "sample_rate": ai.sample_rate, "channels": ai.channels,
                   "bitrate_kbps": ai.bitrate_kbps},
            noise=None,
        )
    elif kind == "image":
        from ..stages.encode import decode_image

        w, h = probe_image(path)
        try:
            noise = _noise_score(decode_image(path))
        except Exception:
            noise = None
        facts.update(width=w, height=h, fps=0.0, duration_s=0.0, video_codec="", num_frames=1,
                     audio=None, noise=noise)
    else:
        raise ValueError(f"Unsupported file type: {Path(path).suffix or path}")
    return facts


def _video_suggestions(f: dict, cur: dict, vram_gb: float) -> list[Suggestion]:
    out: list[Suggestion] = []
    w, h = int(f.get("width") or 0), int(f.get("height") or 0)
    fps = float(f.get("fps") or 0.0)

    # 1. Upscale (scale from the source height; model must fit the GPU).
    if h and h <= 720:
        scale = 4 if h <= 360 else 2
        cur_scale = int(cur.get("sr_scale") or 1)
        if not cur.get("sr_enabled") or cur_scale < scale:
            model = _pick_sr_model(cur.get("sr_model"), vram_gb)
            out.append(Suggestion(
                "upscale", f"Upscale x{scale} — {model}",
                f"{w}×{h} source -> {w * scale}×{h * scale} · needs {_min_vram(model):g} GB VRAM",
                {"sr_enabled": True, "sr_model": model, "sr_scale": scale},
            ))

    # 2. Interpolation when the source is below 30 fps.
    if 0 < fps < 30 and not cur.get("fi_enabled"):
        order_note = "runs after the upscale (temporal-stable)" if cur.get("optimized_flow") else "RIFE 4.25"
        out.append(Suggestion(
            "interpolate", f"Interpolate {fps:g} → 60 fps (RIFE 4.25)",
            f"{fps:g} fps source · {order_note}",
            {"fi_enabled": True, "fi_model": "rife_425", "fi_target_fps": 60.0, "fi_multiplier": None},
        ))

    # 3. Temporal stability from the sampled-frame noise estimate.
    noise = float(f.get("noise") or 0.0)
    if noise >= NOISE_THRESHOLD and not (
        cur.get("preclean_enabled") and cur.get("deflicker_enabled") and cur.get("grain_enabled")
    ):
        out.append(Suggestion(
            "temporal", "Pre-clean + deflicker + grain — temporal stability",
            f"sampled frames look noisy/grainy (σ≈{noise * 100:.1f}%) · hqdn3d 1.5:1.5:6:6 · deflicker 10 · grain 1.5 %",
            {"preclean_enabled": True, "preclean_strength": 1.0, "deflicker_enabled": True,
             "deflicker_size": 10, "grain_enabled": True, "grain_strength": 1.5},
        ))

    # 4. Audio enhancement when the file has a track and enhancement is off.
    a = f.get("audio")
    if a and not cur.get("audio_enhance_enabled"):
        sr = int(a.get("sample_rate") or 0)
        ch = int(a.get("channels") or 0)
        br = float(a.get("bitrate_kbps") or 0.0)
        desc = f"{sr} Hz {_channels_text(ch)} {a.get('codec', '')} {br:.0f} kbps".replace("  ", " ")
        if 0 < sr < 32000:
            model = "speech" if ch == 1 else "basic"
            out.append(Suggestion(
                "audio", f"Audio: denoise + AudioSR {model} → 48 kHz", desc,
                {"audio_enhance_enabled": True, "audio_enhance_mode": "separate_sr_remix",
                 "audio_sr_model": model, "audio_sr_steps": 25},
            ))
        else:
            out.append(Suggestion(
                "audio", "Audio: denoise + 48 kHz resample", desc,
                {"audio_enhance_enabled": True, "audio_enhance_mode": "denoise_upsample48k",
                 "audio_denoise": "rnnoise_sh" if ch == 1 else "rnnoise_mp"},
            ))

    # 5. Optional 3D row (never pre-checked).
    out.append(Suggestion(
        "stereo", "3D stereoscopy (Half SBS)", "off — turn on only if you want the 3D version",
        {"stereo_enabled": True, "stereo_format": "half_sbs"}, checked=False, optional=True,
    ))
    return out


def _audio_suggestions(f: dict, cur: dict, vram_gb: float) -> list[Suggestion]:
    out: list[Suggestion] = []
    a = f.get("audio") or {}
    sr = int(a.get("sample_rate") or 0)
    ch = int(a.get("channels") or 0)
    br = float(a.get("bitrate_kbps") or 0.0)
    desc = f"{sr} Hz {_channels_text(ch)} {a.get('codec', '')} {br:.0f} kbps".replace("  ", " ")

    denoise = "rnnoise_sh" if ch == 1 else "rnnoise_mp"
    low_rate = 0 < sr < 32000 or (0 < br < 96 and 0 < sr < 44100)
    if low_rate:
        model = "speech" if ch == 1 else "basic"
        out.append(Suggestion(
            "audio_sr", f"Denoise + AudioSR {model} → 48 kHz",
            f"{desc} · low sample rate / bitrate — Demucs + AudioSR {model}, 25 steps (slow, engine)",
            {"audio_enhance_enabled": True, "audio_enhance_mode": "separate_sr_remix",
             "audio_sr_model": model, "audio_sr_steps": 25},
        ))
    elif not cur.get("audio_enhance_enabled"):
        if sr and sr < 48000:
            out.append(Suggestion(
                "audio_clean", "Denoise + 48 kHz resample", desc,
                {"audio_enhance_enabled": True, "audio_enhance_mode": "denoise_upsample48k",
                 "audio_denoise": denoise},
            ))
        else:
            out.append(Suggestion(
                "audio_clean", "Denoise (RNNoise / afftdn)", desc,
                {"audio_enhance_enabled": True, "audio_enhance_mode": "denoise", "audio_denoise": denoise},
            ))
    return out


def _image_suggestions(f: dict, cur: dict, vram_gb: float) -> list[Suggestion]:
    out: list[Suggestion] = []
    w, h = int(f.get("width") or 0), int(f.get("height") or 0)
    short = min(w, h) if w and h else 0
    if short and short < 720:
        scale = 4 if short <= 360 else 2
        if not cur.get("sr_enabled") or int(cur.get("sr_scale") or 1) < scale:
            model = _pick_sr_model(cur.get("sr_model") or "realesrgan_x4plus", vram_gb)
            out.append(Suggestion(
                "upscale", f"Upscale x{scale} — {model}",
                f"{w}×{h} image -> {w * scale}×{h * scale} · needs {_min_vram(model):g} GB VRAM",
                {"sr_enabled": True, "sr_model": model, "sr_scale": scale},
            ))
    noise = float(f.get("noise") or 0.0)
    if noise >= NOISE_THRESHOLD and not cur.get("preclean_enabled"):
        out.append(Suggestion(
            "preclean", "Light pre-clean before the upscale",
            f"image looks noisy/grainy (σ≈{noise * 100:.1f}%) · hqdn3d 0.75:0.75:3:3",
            {"preclean_enabled": True, "preclean_strength": 0.5},
        ))
    out.append(Suggestion(
        "detail", "AI detail pass (SDXL HiRes Fix 1×)",
        "adds texture at the same resolution (tiled img2img, denoise 0.30) — optional, slow",
        {"sdxl_hires_enabled": True, "sdxl_hires_scale": 1, "sdxl_denoise": 0.30},
        checked=False, optional=True,
    ))
    return out


def suggest_for(facts: dict, current: dict | None = None, vram_gb: float = 0.0) -> list[Suggestion]:
    """Suggestions for a file's technical facts given the current settings dict and GPU VRAM."""
    cur = dict(current or {})
    kind = facts.get("kind")
    if kind == "video":
        return _video_suggestions(facts, cur, vram_gb)
    if kind == "audio":
        return _audio_suggestions(facts, cur, vram_gb)
    if kind == "image":
        return _image_suggestions(facts, cur, vram_gb)
    return []


def suggest(path: str | Path, current: dict | None = None, vram_gb: float = 0.0) -> tuple[dict, list[Suggestion]]:
    """Analyze a file and return (facts, suggestions)."""
    facts = analyze_media(path)
    return facts, suggest_for(facts, current, vram_gb)


def apply_suggestions(current: dict, suggestions: list[Suggestion], keys: list[str] | None = None) -> dict:
    """Return a copy of ``current`` with the field updates of the selected suggestions applied."""
    out = dict(current)
    for s in suggestions:
        if keys is not None and s.key not in keys:
            continue
        out.update(s.fields)
    return out
