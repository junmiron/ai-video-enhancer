"""End-to-end test on a 5-second video: real models, real GPU, full pipeline.

Clip: 5 s 160x120 @ 10 fps (50 frames) with a 44.1 kHz tone.
Run:  NERVE x2 upscale (PyTorch-CUDA) -> SDR to HDR10 (1000 nits) -> RNNoise
      denoise + 48 kHz upsampling of the audio -> x265 10-bit MP4.

Asserts the produced file: 2x resolution, 50 frames, ~5 s, HDR10 tags + static
metadata, AAC 48 kHz audio.  Skipped when CUDA is unavailable or the required
weights are not in the local model cache (run the app once to fetch them).
"""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

import pytest

from aive.models.downloader import cached_weights_path
from aive.models.registry import get_model
from aive.stages.ingest import find_ffmpeg, find_ffprobe

pytestmark = pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="CUDA required for the 5 s end-to-end run"
)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[:2000])


@pytest.fixture(scope="module")
def five_second_clip(tmp_path_factory) -> str:
    out = tmp_path_factory.mktemp("e2e5s") / "clip5s.mp4"
    _run([
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=5",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=5",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(out),
    ])
    return str(out)


def _require_cached(name: str, task: str) -> None:
    if cached_weights_path(get_model(name, task=task)) is None:
        pytest.skip(f"model weights '{name}' not cached (download them in the app first)")


def test_e2e_5s_video_sr_hdr_audio(five_second_clip: str, tmp_path: Path):
    from aive.core.orchestrator import PipelineConfig, run_pipeline
    from aive.stages.ingest import probe

    _require_cached("nerve_x2", "sr")
    _require_cached("rnnoise_sh", "audio")

    out = tmp_path / "out_5s.mp4"
    cfg = PipelineConfig(
        scene_split=False,
        output_codec="x265-10bit-anime",
        crf=28,
        container="mp4",
        audio_passthrough=True,
        hdr_enabled=True,
        hdr_peak_nits=1000,
        audio_enhance_enabled=True,
        audio_enhance_mode="denoise_upsample48k",
        audio_denoise="rnnoise_sh",
        sr_enabled=True,
        sr_model="nerve_x2",
        sr_scale=2,
        sr_passes=[{"model": "nerve_x2", "scale": 2, "backend": "cuda"}],
        qa_enabled=False,
        inference_backend="cuda",
    )
    job_id = f"e2e5s-{uuid.uuid4().hex[:8]}"
    result = run_pipeline(job_id, five_second_clip, out, cfg)

    # pipeline result
    assert result["output_width"] == 320 and result["output_height"] == 240
    assert result["output_frames"] == 50
    assert result["hdr_peak_nits"] == 1000
    assert out.exists() and out.stat().st_size > 0

    # container/stream inspection
    info = json.loads(subprocess.run(
        [find_ffprobe(), "-v", "error", "-print_format", "json", "-show_streams", "-show_frames",
         "-read_intervals", "%+#1", str(out)], capture_output=True, text=True, check=True
    ).stdout)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert (int(v["width"]), int(v["height"])) == (320, 240)
    assert v["codec_name"] == "hevc" and v["pix_fmt"] == "yuv420p10le" and v["profile"] == "Main 10"
    assert v["color_primaries"] == "bt2020"
    assert v["color_transfer"] == "smpte2084"
    assert v["color_space"] == "bt2020nc"
    side = {sd["side_data_type"]: sd for sd in info["frames"][0].get("side_data_list", [])}
    assert side["Mastering display metadata"]["max_luminance"] == "10000000/10000"
    assert int(side["Content light level metadata"]["max_content"]) == 1000
    assert int(v["nb_frames"]) == 50

    # audio: enhanced track is AAC 48 kHz, same 5 s duration
    assert a["codec_name"] == "aac" and int(a["sample_rate"]) == 48000
    probe_out = probe(out)
    assert abs(probe_out.duration_s - 5.0) < 0.25
    assert probe_out.audio_streams, "enhanced audio track missing"
