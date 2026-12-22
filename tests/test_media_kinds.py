"""Media kinds (video / audio / image) and audio-only / image pipelines.

Covers: media_kind(), probe_audio_info(), probe_image(), encode_audio(), decode/encode_image(),
run_pipeline dispatch to run_audio_pipeline / run_image_pipeline and their outputs.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from aive.core.orchestrator import PipelineConfig, run_pipeline
from aive.stages.encode import (
    AUDIO_OUTPUT_FORMATS,
    IMAGE_OUTPUT_FORMATS,
    decode_image,
    encode_audio,
    encode_image,
)
from aive.stages.ingest import (
    find_ffmpeg,
    media_kind,
    probe_audio_info,
    probe_image,
)


def test_media_kind_classifies_by_extension():
    assert media_kind("a.mp4") == "video" and media_kind("A.MKV") == "video"
    assert media_kind("song.mp3") == "audio" and media_kind("x.flac") == "audio"
    assert media_kind("pic.png") == "image" and media_kind("P.JPEG") == "image"
    assert media_kind("notes.txt") == "" and media_kind("noext") == ""


def test_image_io_round_trip(tmp_path):
    # smooth gradient + a few blocks (JPEG/WebP compress this well; pure noise would not)
    yy, xx = np.mgrid[0:40, 0:60]
    frame = np.stack([(xx * 4) % 256, (yy * 6) % 256, ((xx + yy) * 2) % 256], axis=-1).astype(np.uint8)
    frame[10:20, 15:30] = (200, 40, 60)
    for fmt in IMAGE_OUTPUT_FORMATS:
        out = tmp_path / f"x.{fmt}"
        encode_image(frame, out, fmt=fmt, quality=95)
        assert out.exists() and out.stat().st_size > 0
        assert probe_image(out) == (60, 40)
        back = decode_image(out)
        assert back.shape == (40, 60, 3) and back.dtype == np.uint8
        if fmt == "png":
            assert np.array_equal(back, frame)  # lossless
        else:
            assert np.abs(back.astype(int) - frame.astype(int)).mean() < 12  # lossy but close
    with pytest.raises(ValueError):
        encode_image(frame, tmp_path / "x.gif", fmt="gif")


def _make_audio(tmp_path, name="tone.wav", sr=22050, channels=1, dur=1.0, codec=None):
    path = tmp_path / name
    cmd = [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
           f"sine=frequency=440:sample_rate={sr}:duration={dur}", "-ac", str(channels)]
    if codec:
        cmd += codec
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def test_probe_audio_info_and_encode_audio(tmp_path):
    wav = _make_audio(tmp_path, sr=22050, channels=1, dur=1.0)
    ai = probe_audio_info(wav)
    assert ai.sample_rate == 22050 and ai.channels == 1 and ai.duration_s == pytest.approx(1.0, abs=0.1)
    assert ai.codec.startswith("pcm")
    for fmt in AUDIO_OUTPUT_FORMATS:
        out = tmp_path / f"out.{fmt}"
        encode_audio(wav, out, fmt=fmt)
        assert out.exists() and out.stat().st_size > 0
        assert probe_audio_info(out).duration_s == pytest.approx(1.0, abs=0.15)
    with pytest.raises(ValueError):
        encode_audio(wav, tmp_path / "x.wma", fmt="wma")


def test_audio_pipeline_dispatch_and_enhancement(tmp_path):
    mp3 = _make_audio(tmp_path, "tone.mp3", sr=22050, channels=1, dur=1.5, codec=["-b:a", "64k"])
    events: list = []
    cfg = PipelineConfig(
        audio_enhance_enabled=True, audio_enhance_mode="denoise_upsample48k",
        audio_denoise="rnnoise_sh", audio_output_format="m4a",
    )
    out = tmp_path / "tone_enhanced.m4a"
    res = run_pipeline("aud1", mp3, out, cfg, emit=events.append)
    assert res["output_path"] == str(out) and out.exists()
    oi = probe_audio_info(out)
    assert oi.sample_rate == 48000 and oi.channels == 1
    assert oi.codec == "aac" and oi.duration_s == pytest.approx(1.5, abs=0.2)
    types = [(type(e).__name__, getattr(e, "stage", "")) for e in events]
    assert ("JobStarted", "") in types and ("JobFinished", "") in types
    assert ("StageStarted", "audio") in types and ("StageStarted", "encode") in types


def test_audio_pipeline_plain_transcode_without_enhancement(tmp_path):
    wav = _make_audio(tmp_path, "plain.wav", sr=44100, channels=2, dur=0.8)
    cfg = PipelineConfig(audio_enhance_enabled=False, audio_output_format="flac")
    out = tmp_path / "plain.flac"
    run_pipeline("aud2", wav, out, cfg)
    oi = probe_audio_info(out)
    assert oi.codec == "flac" and oi.sample_rate == 44100 and oi.channels == 2


def test_audio_pipeline_rejects_file_without_audio(tmp_path):
    # A .mp3-extension file with garbage bytes -> probe fails with a clear error.
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(Exception):
        run_pipeline("aud3", bad, tmp_path / "out.m4a", PipelineConfig(audio_enhance_enabled=False))


def _make_png(tmp_path, name="img.png", w=64, h=48, value=90):
    from PIL import Image

    p = tmp_path / name
    Image.fromarray(np.full((h, w, 3), value, dtype=np.uint8)).save(p)
    return p


def test_image_pipeline_passthrough_and_formats(tmp_path):
    png = _make_png(tmp_path)
    cfg = PipelineConfig(sr_enabled=False, widescreen_enabled=False, qa_enabled=False, face_enabled=False,
                         image_output_format="png")
    out = tmp_path / "img_out.png"
    res = run_pipeline("img1", png, out, cfg)
    assert res["output_path"] == str(out) and (res["output_width"], res["output_height"]) == (64, 48)
    assert res["output_frames"] == 1
    assert np.array_equal(decode_image(out), decode_image(png))  # nothing enabled -> identical

    jcfg = PipelineConfig(sr_enabled=False, widescreen_enabled=False, qa_enabled=False, face_enabled=False,
                          image_output_format="jpeg", image_quality=90)
    jout = tmp_path / "img_out.jpg"
    run_pipeline("img2", png, jout, jcfg)
    assert probe_image(jout) == (64, 48) and jout.stat().st_size > 0


def test_image_pipeline_widescreen_and_qa_single_frame(tmp_path):
    png = _make_png(tmp_path)
    cfg = PipelineConfig(sr_enabled=False, widescreen_enabled=True, widescreen_target_aspect="16:9",
                         widescreen_mode="anamorphic_smart", qa_enabled=True, qa_mode="auto",
                         image_output_format="png")
    out = tmp_path / "img_wide.png"
    res = run_pipeline("img3", png, out, cfg)
    w, h = probe_image(out)
    assert h == 48 and w > 64 and abs(w / h - 16 / 9) < 0.1
    assert (res["output_width"], res["output_height"]) == (w, h)


def test_image_pipeline_uses_frame_sr_stage(tmp_path):
    """A 1-frame stream through the upscale stage (frame model) — skipped if weights are not cached."""
    from aive.models.downloader import cached_weights_path
    from aive.models.registry import get_model

    try:
        if cached_weights_path(get_model("shufflecugan_x2")) is None:
            pytest.skip("shufflecugan_x2 weights not cached")
    except Exception:
        pytest.skip("model registry unavailable")
    png = _make_png(tmp_path)
    cfg = PipelineConfig(sr_enabled=True, sr_model="shufflecugan_x2", sr_scale=2, qa_enabled=False,
                         face_enabled=False, widescreen_enabled=False, image_output_format="png")
    out = tmp_path / "img_x2.png"
    res = run_pipeline("img4", png, out, cfg)
    assert probe_image(out) == (128, 96)
    assert (res["output_width"], res["output_height"]) == (128, 96)
