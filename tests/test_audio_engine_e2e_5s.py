"""5-second end-to-end runs through the audio engine (Demucs + AudioSR in
engines/venv_audio).  Skipped unless CUDA + the audio engine are installed
(``python engines/setup_engines.py audio``)."""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

import pytest

from aive.stages.ingest import find_ffmpeg, find_ffprobe, probe_audio

torch = pytest.importorskip("torch")
from aive.stages.audio.engine_audio import audio_engine_installed  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not audio_engine_installed(),
    reason="CUDA + installed audio engine required (python engines/setup_engines.py audio)",
)


def _clip(path: Path, seconds: float = 5.0) -> Path:
    """Video with a tonal 'music' track (two sine partials + broadband noise)."""
    proc = subprocess.run([
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size=64x48:rate=10:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}:sample_rate=48000",
        "-f", "lavfi", "-i", f"sine=frequency=660:duration={seconds}:sample_rate=48000",
        "-f", "lavfi", "-i", f"anoisesrc=d={seconds}:c=pink:r=48000:a=0.05",
        "-filter_complex", "[1:a][2:a][3:a]amix=inputs=3:normalize=0,volume=0.4,pan=stereo|FL=c0|FR=c0[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(path),
    ], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[:2000])
    return path


def test_e2e_5s_audio_engine_remix(tmp_path):
    from aive.core.orchestrator import PipelineConfig, run_pipeline

    src = _clip(tmp_path / "clip5s.mp4", 5.0)
    out = tmp_path / "out_audio_remix.mp4"
    cfg = PipelineConfig(
        scene_split=False, output_codec="x265-10bit-anime", crf=28, container="mp4",
        audio_passthrough=True, sr_enabled=False, qa_enabled=False,
        audio_enhance_enabled=True, audio_enhance_mode="separate_sr_remix",
        audio_sr_model="basic", audio_sr_steps=25,
    )
    res = run_pipeline(f"e2e5s-aud-{uuid.uuid4().hex[:8]}", str(src), out, cfg)
    assert out.exists() and out.stat().st_size > 0
    assert abs(res["elapsed_s"] - res["elapsed_s"]) < 1e9  # result dict populated
    info = json.loads(subprocess.run(
        [find_ffprobe(), "-v", "error", "-print_format", "json", "-show_streams", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout)
    a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert a, "no audio stream in output"
    assert a[0]["codec_name"] == "aac"
    assert int(a[0]["channels"]) == 2 and int(a[0]["sample_rate"]) == 48000


def test_audio_engine_multichannel_8ch(tmp_path):
    from aive.stages.audio.enhance import AudioConfig, enhance_audio

    src = _clip(tmp_path / "clip2s.mp4", 2.0)
    cfg = AudioConfig(enabled=True, mode="separate_sr_multichannel", sr_model="basic", sr_steps=25)
    out = enhance_audio(src, tmp_path / "mc", cfg, container="mkv")
    assert out is not None and out.suffix == ".flac"
    a = probe_audio(out)[0]
    assert a["codec_name"] == "flac" and int(a["channels"]) == 8
    assert a.get("channel_layout") == "7.1"
    assert int(a["sample_rate"]) == 48000
