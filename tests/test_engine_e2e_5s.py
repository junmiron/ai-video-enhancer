"""5-second end-to-end runs through the external SR engines.

Each test is skipped unless CUDA is available AND its engine is installed
(``python engines/setup_engines.py relayvsr`` / ``... kandinsky``).
"""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

import pytest

from aive.stages.ingest import find_ffmpeg, find_ffprobe, probe

torch = pytest.importorskip("torch")
from aive.stages.upscale.engine_runner import engine_installed  # noqa: E402

_CUDA = torch.cuda.is_available()


@pytest.fixture(scope="module")
def five_second_clip(tmp_path_factory) -> str:
    out = tmp_path_factory.mktemp("e2e5s_engine") / "clip5s_64x48.mp4"
    proc = subprocess.run([
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=5",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", str(out),
    ], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[:2000])
    return str(out)


def _run_engine_sr(clip: str, tmp_path: Path, model: str, scale: int, out_name: str):
    from aive.core.orchestrator import PipelineConfig, run_pipeline

    out = tmp_path / out_name
    cfg = PipelineConfig(
        scene_split=False,
        output_codec="x265-10bit-anime",
        crf=28,
        container="mp4",
        audio_passthrough=True,
        sr_enabled=True,
        sr_model=model,
        sr_scale=scale,
        sr_passes=[{"model": model, "scale": scale, "backend": "auto"}],
        qa_enabled=False,
    )
    job_id = f"e2e5s-eng-{uuid.uuid4().hex[:8]}"
    result = run_pipeline(job_id, clip, out, cfg)
    return out, result


def _assert_5s_output(out: Path, result: dict, width: int, height: int):
    assert (result["output_width"], result["output_height"]) == (width, height)
    assert result["output_frames"] == 50
    assert out.exists() and out.stat().st_size > 0
    info = json.loads(subprocess.run(
        [find_ffprobe(), "-v", "error", "-print_format", "json", "-show_streams", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (int(v["width"]), int(v["height"])) == (width, height)
    assert int(v["nb_frames"]) == 50
    assert abs(probe(out).duration_s - 5.0) < 0.25


@pytest.mark.skipif(not _CUDA or not engine_installed("relayvsr_x4"),
                    reason="CUDA + installed relayvsr engine required (python engines/setup_engines.py relayvsr")
def test_e2e_5s_video_relayvsr_engine(five_second_clip: str, tmp_path: Path):
    out, result = _run_engine_sr(five_second_clip, tmp_path, "relayvsr_x4", 4, "out_relayvsr_5s.mp4")
    _assert_5s_output(out, result, 256, 192)


@pytest.mark.skipif(not _CUDA or not engine_installed("kandinsky_imagesr_x4"),
                    reason="CUDA + installed kandinsky imagesr engine required (python engines/setup_engines.py kandinsky")
def test_e2e_5s_video_kandinsky_imagesr_engine(five_second_clip: str, tmp_path: Path):
    out, result = _run_engine_sr(five_second_clip, tmp_path, "kandinsky_imagesr_x4", 4, "out_imagesr_5s.mp4")
    _assert_5s_output(out, result, 256, 192)
