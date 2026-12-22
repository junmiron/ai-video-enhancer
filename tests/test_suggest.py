"""Suggestion engine: analyze_media() facts + technical suggestions per media kind + VRAM fit."""
from __future__ import annotations

import dataclasses
import subprocess

import numpy as np
import pytest

from aive.config import Settings
from aive.core.suggest import (
    NOISE_THRESHOLD,
    Suggestion,
    analyze_media,
    apply_suggestions,
    suggest,
    suggest_for,
)
from aive.stages.ingest import find_ffmpeg

SETTINGS_FIELDS = {f.name for f in dataclasses.fields(Settings)}


def _video(tmp_path, name="clip.mp4", size="320x240", fps=10, dur=1.0, audio="22050:1", noise=False):
    out = tmp_path / name
    cmd = [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={dur}"]
    audio_opts: list[str] = []
    if audio:
        sr, ch = audio.split(":")
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sr}:duration={dur}"]
        audio_opts = ["-ac", ch, "-c:a", "aac", "-b:a", "96k"]
    vf = ["-vf", "noise=alls=35:allf=t"] if noise else []
    cmd += [*vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", *audio_opts, "-shortest", str(out)]
    subprocess.run(cmd, check=True)
    return out


def _audio(tmp_path, name="a.mp3", sr=22050, ch=1, bitrate="64k", dur=1.0):
    out = tmp_path / name
    subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=440:sample_rate={sr}:duration={dur}", "-ac", str(ch),
                    "-b:a", bitrate, str(out)], check=True)
    return out


def _image(tmp_path, name="p.png", w=64, h=48, noisy=False):
    from PIL import Image

    if noisy:
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    else:
        arr = np.full((h, w, 3), 120, dtype=np.uint8)
    p = tmp_path / name
    Image.fromarray(arr).save(p)
    return p


def test_video_facts_and_suggestions(tmp_path):
    clip = _video(tmp_path, audio="22050:1", noise=True)
    facts = analyze_media(clip, sample_frames=3)
    assert facts["kind"] == "video"
    assert (facts["width"], facts["height"]) == (320, 240)
    assert facts["fps"] == pytest.approx(10.0, abs=0.1)
    assert facts["audio"]["sample_rate"] == 22050 and facts["audio"]["channels"] == 1
    assert facts["noise"] is not None and facts["noise"] >= NOISE_THRESHOLD

    sug = suggest_for(facts, {}, vram_gb=32.0)
    keys = [s.key for s in sug]
    assert keys == ["upscale", "interpolate", "temporal", "audio", "stereo"]
    up, fi, tmp, aud, st = sug
    assert up.fields == {"sr_enabled": True, "sr_model": "seedvr_anime", "sr_scale": 4}
    assert "320×240" in up.detail and "1280×960" in up.detail
    assert fi.fields["fi_enabled"] is True and fi.fields["fi_target_fps"] == 60.0
    assert "10 → 60" in fi.title
    assert tmp.fields["preclean_enabled"] and tmp.fields["deflicker_enabled"] and tmp.fields["grain_enabled"]
    assert aud.fields["audio_enhance_mode"] == "separate_sr_remix" and aud.fields["audio_sr_model"] == "speech"
    assert st.checked is False and st.optional is True and st.fields["stereo_enabled"] is True
    # every suggestion field is a real Settings field
    for s in sug:
        assert set(s.fields) <= SETTINGS_FIELDS, s.key


def test_video_suggestions_respect_current_settings_and_vram(tmp_path):
    clip = _video(tmp_path, size="640x480", audio=None)
    facts = analyze_media(clip, sample_frames=2)
    # 480p source -> x2; 2 GB GPU -> CUGAN (2 GB), not SeedVR2 (12 GB)
    sug = suggest_for(facts, {}, vram_gb=2.0)
    up = next(s for s in sug if s.key == "upscale")
    assert up.fields["sr_scale"] == 2 and up.fields["sr_model"] == "shufflecugan_x2"
    # a current model that fits is kept
    sug = suggest_for(facts, {"sr_model": "realesrgan_x4plus"}, vram_gb=8.0)
    up = next(s for s in sug if s.key == "upscale")
    assert up.fields["sr_model"] == "realesrgan_x4plus"
    # already enabled at the right scale -> no upscale suggestion; no audio -> no audio suggestion
    sug = suggest_for(facts, {"sr_enabled": True, "sr_scale": 2, "fi_enabled": True}, vram_gb=8.0)
    assert "upscale" not in [s.key for s in sug] and "audio" not in [s.key for s in sug]
    assert "interpolate" not in [s.key for s in sug]
    # 1080p source -> nothing to upscale
    facts_hi = dict(facts, width=1920, height=1080)
    assert "upscale" not in [s.key for s in suggest_for(facts_hi, {}, 32.0)]


def test_video_audio_suggestion_for_normal_rate(tmp_path):
    clip = _video(tmp_path, audio="48000:2")
    facts = analyze_media(clip, sample_frames=1)
    sug = suggest_for(facts, {}, vram_gb=32.0)
    aud = next(s for s in sug if s.key == "audio")
    assert aud.fields["audio_enhance_mode"] == "denoise_upsample48k" and aud.fields["audio_denoise"] == "rnnoise_mp"


def test_audio_suggestions(tmp_path):
    low = _audio(tmp_path, "low.mp3", sr=22050, ch=1)
    facts = analyze_media(low)
    assert facts["kind"] == "audio" and facts["audio"]["sample_rate"] == 22050
    sug = suggest_for(facts, {}, 32.0)
    assert [s.key for s in sug] == ["audio_sr"]
    assert sug[0].fields["audio_enhance_mode"] == "separate_sr_remix" and sug[0].fields["audio_sr_model"] == "speech"

    mid = _audio(tmp_path, "mid.mp3", sr=44100, ch=2, bitrate="192k")
    sug = suggest_for(analyze_media(mid), {}, 32.0)
    assert [s.key for s in sug] == ["audio_clean"]
    assert sug[0].fields["audio_enhance_mode"] == "denoise_upsample48k" and sug[0].fields["audio_denoise"] == "rnnoise_mp"

    hi = _audio(tmp_path, "hi.flac", sr=48000, ch=2, bitrate="900k")
    sug = suggest_for(analyze_media(hi), {}, 32.0)
    assert [s.key for s in sug] == ["audio_clean"]
    assert sug[0].fields["audio_enhance_mode"] == "denoise"

    # already enhanced -> nothing to suggest
    assert suggest_for(analyze_media(hi), {"audio_enhance_enabled": True}, 32.0) == []


def test_image_suggestions(tmp_path):
    small = _image(tmp_path, w=64, h=48)
    facts = analyze_media(small)
    assert facts["kind"] == "image" and (facts["width"], facts["height"]) == (64, 48)
    sug = suggest_for(facts, {}, 32.0)
    keys = [s.key for s in sug]
    assert keys == ["upscale", "detail"]
    up = sug[0]
    assert up.fields == {"sr_enabled": True, "sr_model": "realesrgan_x4plus", "sr_scale": 4}
    assert sug[1].checked is False and sug[1].fields["sdxl_hires_enabled"] is True

    noisy = _image(tmp_path, name="n.png", w=64, h=48, noisy=True)
    nf = analyze_media(noisy)
    assert nf["noise"] >= NOISE_THRESHOLD
    assert "preclean" in [s.key for s in suggest_for(nf, {}, 32.0)]

    big = _image(tmp_path, name="big.png", w=1000, h=800)
    assert "upscale" not in [s.key for s in suggest_for(analyze_media(big), {}, 32.0)]


def test_apply_suggestions_and_end_to_end(tmp_path):
    clip = _video(tmp_path, audio="22050:1", noise=True)
    facts, sug = suggest(clip, {}, vram_gb=32.0)
    assert facts["kind"] == "video"
    # only checked suggestions (all but the optional 3D row) are applied by default selection
    checked = [s.key for s in sug if s.checked]
    out = apply_suggestions(dataclasses.asdict(Settings()), sug, keys=checked)
    assert out["sr_enabled"] is True and out["sr_scale"] == 4 and out["fi_enabled"] is True
    assert out["preclean_enabled"] is True and out["audio_enhance_enabled"] is True
    assert out["stereo_enabled"] is False  # optional row was not checked
    Settings(**out)  # the merged dict constructs a valid Settings
    # subset apply
    out2 = apply_suggestions({}, sug, keys=["interpolate"])
    assert out2 == sug[1].fields


def test_suggestion_dataclass_defaults():
    s = Suggestion("k", "t", "d", {"a": 1})
    assert s.checked is True and s.optional is False
