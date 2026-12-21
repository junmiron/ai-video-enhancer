"""SDR -> HDR10 encode path and the audio enhancement pass."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from aive.stages.audio.enhance import AudioConfig, audio_filter_chain, enhance_audio
from aive.stages.encode import (
    CodecPreset,
    concat_encode,
    encode_lossless,
    hdr_expansion_expr,
    hdr_filter_chain,
    hdr_video_args,
)
from aive.stages.ingest import find_ffmpeg, find_ffprobe, probe, probe_audio


def _ffprobe(args: list[str]) -> dict:
    out = subprocess.run(
        [find_ffprobe(), "-v", "error", "-print_format", "json", *args], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[:2000])


# -- HDR10 filter / encoder args ---------------------------------------------


def test_hdr_filter_chain_is_inverse_tonemap():
    chain = hdr_filter_chain(1000)
    for token in ("zscale=", "t=smpte2084", "p=bt2020", "npl=203", "lutyuv=y=", "yuv420p10le"):
        assert token in chain
    assert "rin=pc" in chain  # RGB full-range input (lossless chunks)
    expr = hdr_expansion_expr(1000)
    assert "pow(" in expr and "st(0," in expr
    # YUV limited-range variant uses the BT.709 tv tags
    assert "rin=tv" in hdr_filter_chain(1000, rgb_input=False)


def test_hdr_expansion_scales_with_peak():
    assert hdr_expansion_expr(4000) != hdr_expansion_expr(1000)
    assert "4.9" in hdr_expansion_expr(1000) or "3.926" in hdr_expansion_expr(1000)


def test_hdr_video_args_x265_writes_static_metadata():
    args = hdr_video_args(CodecPreset.X265_10BIT_ANIME, 19, 1000)
    params = args[args.index("-x265-params") + 1]
    assert "bframes=8" in params  # base anime params preserved
    assert "hdr10=1" in params and "repeat-headers=1" in params and "hdr10-opt=1" in params
    assert "master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50)" in params
    assert "max-cll=1000,400" in params
    for flag in ("-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc"):
        assert flag in args
    # 4000-nit peak: MaxCLL 4000, MaxFALL capped at 400
    params4 = hdr_video_args(CodecPreset.X265_10BIT_ANIME, 19, 4000)
    p4 = params4[params4.index("-x265-params") + 1]
    assert "L(40000000,50)" in p4 and "max-cll=4000,400" in p4


def test_hdr_video_args_rejects_h264():
    with pytest.raises(ValueError, match="10-bit"):
        hdr_video_args(CodecPreset.H264, 19, 1000)


def test_concat_encode_hdr10_tags(tmp_path: Path):
    w, h, n = 64, 48, 6
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]
    seg = tmp_path / "seg.mkv"
    encode_lossless(iter(frames), seg, w, h, "10/1")
    lst = tmp_path / "list.txt"
    lst.write_text(f"file '{seg.as_posix()}'\n", encoding="utf-8")

    sdr = tmp_path / "sdr.mp4"
    hdr = tmp_path / "hdr.mp4"
    concat_encode(lst, sdr, fps="10/1", preset=CodecPreset.X265_10BIT_ANIME, crf=30, container="mp4")
    concat_encode(lst, hdr, fps="10/1", preset=CodecPreset.X265_10BIT_ANIME, crf=30, container="mp4", hdr_peak=1000)

    sdr_v = next(s for s in _ffprobe(["-show_streams", str(sdr)])["streams"] if s["codec_type"] == "video")
    assert sdr_v.get("color_transfer") != "smpte2084"

    info = _ffprobe(["-show_streams", "-show_frames", "-read_intervals", "%+#1", str(hdr)])
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert v["pix_fmt"] == "yuv420p10le"
    assert v["color_primaries"] == "bt2020"
    assert v["color_transfer"] == "smpte2084"
    assert v["color_space"] == "bt2020nc"
    assert v["profile"] == "Main 10"
    side = {sd["side_data_type"]: sd for sd in info["frames"][0].get("side_data_list", [])}
    md = side["Mastering display metadata"]
    assert md["max_luminance"] == "10000000/10000"  # 1000 nits
    cll = side["Content light level metadata"]
    assert int(cll["max_content"]) == 1000


# -- audio enhancement ---------------------------------------------------------


def test_audio_filter_chain_modes():
    assert "afftdn=" in audio_filter_chain(AudioConfig(mode="denoise", denoise="afftdn"))
    up = audio_filter_chain(AudioConfig(mode="upsample48k"))
    assert "aresample=48000:resampler=soxr" in up and "highshelf=" in up
    ln = audio_filter_chain(AudioConfig(mode="loudnorm"))
    assert "loudnorm=I=-16" in ln and "TP=-1.5" in ln
    both = audio_filter_chain(AudioConfig(mode="denoise_upsample48k", denoise="afftdn"))
    assert "afftdn=" in both and "aresample=48000" in both
    with pytest.raises(ValueError, match="Unknown audio enhancement mode"):
        audio_filter_chain(AudioConfig(mode="nope"))


def test_enhance_audio_upsample48k_writes_48k_m4a(tmp_path: Path):
    src = tmp_path / "tone.wav"
    _run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
          "sine=frequency=440:sample_rate=22050:duration=1", str(src)])
    out = enhance_audio(src, tmp_path / "enh", AudioConfig(mode="upsample48k"), container="mp4")
    assert out is not None and out.suffix == ".m4a" and out.exists()
    a = _ffprobe(["-show_streams", str(out)])["streams"][0]
    assert a["codec_type"] == "audio" and a["codec_name"] == "aac"
    assert int(a["sample_rate"]) == 48000


def test_enhance_audio_mkv_writes_flac(tmp_path: Path):
    src = tmp_path / "tone.wav"
    _run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
          "sine=frequency=440:sample_rate=48000:duration=1", str(src)])
    out = enhance_audio(src, tmp_path / "enh", AudioConfig(mode="loudnorm"), container="mkv")
    assert out is not None and out.suffix == ".flac" and out.exists()
    a = _ffprobe(["-show_streams", str(out)])["streams"][0]
    assert a["codec_name"] == "flac"


def test_enhance_audio_without_audio_stream_returns_none(static_clip: str, tmp_path: Path):
    assert enhance_audio(static_clip, tmp_path / "enh", AudioConfig(mode="denoise", denoise="afftdn")) is None


def test_probe_audio_reads_audio_only_file(tmp_path: Path):
    wav = tmp_path / "a.wav"
    _run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
          "sine=frequency=440:sample_rate=48000:duration=1", str(wav)])
    streams = probe_audio(wav)
    assert len(streams) == 1 and streams[0]["codec_type"] == "audio"
    with pytest.raises(ValueError, match="No video stream"):
        probe(wav)
