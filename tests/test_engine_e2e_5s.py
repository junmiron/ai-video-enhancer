"""5-second end-to-end run through an external engine (RelayVSR in engines/venv_relayvsr).

Skipped unless CUDA is available AND the engine is installed
(``python engines/setup_engines.py relayvsr``).
"""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

import pytest

from aive.stages.ingest import find_ffmpeg, find_ffprobe

torch = pytest.importorskip("torch")
from aive.stages.upscale.engine_runner import engine_installed  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not engine_installed("relayvsr_x4"),
    reason="CUDA + installed relayvsr engine required (python engines/setup_engines.py relayvsr)",
)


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


def test_e2e_5s_video_relayvsr_engine(five_second_clip: str, tmp_path: Path):
    from aive.core.orchestrator import PipelineConfig, run_pipeline
    from aive.stages.ingest import probe

    out = tmp_path / "out_relayvsr_5s.mp4"
    cfg = PipelineConfig(
        scene_split=False,
        output_codec="x265-10bit-anime",
        crf=28,
        container="mp4",
        audio_passthrough=True,
        sr_enabled=True,
        sr_model="relayvsr_x4",
        sr_scale=4,
        sr_passes=[{"model": "relayvsr_x4", "scale": 4, "backend": "auto"}],
        qa_enabled=False,
    )
    job_id = f"e2e5s-eng-{uuid.uuid4().hex[:8]}"
    result = run_pipeline(job_id, five_second_clip, out, cfg)
    assert (result["output_width"], result["output_height"]) == (256, 192)
    assert result["output_frames"] == 50
    assert out.exists() and out.stat().st_size > 0

    info = json.loads(subprocess.run(
        [find_ffprobe(), "-v", "error", "-print_format", "json", "-show_streams", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (int(v["width"]), int(v["height"])) == (256, 192)
    assert int(v["nb_frames"]) == 50
    assert abs(probe(out).duration_s - 5.0) < 0.25
