"""Temp workspace hygiene: audio work folder next to the source, purge on start-up, report
files outside the temp workspace, workspace cleared on failure/cancel."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from aive.config import purge_workspaces, reports_dir, safe_rmtree, workspaces_dir


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    return tmp_path


def test_purge_workspaces_removes_leftovers_and_respects_age_and_keep(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    root = workspaces_dir()
    old = root / "job-old"
    (old / "audio_enhanced_engine").mkdir(parents=True)
    (old / "audio_enhanced_engine" / "enhanced.wav").write_bytes(b"x" * 100)
    old_report = root / "job-report"
    old_report.mkdir()
    (old_report / "artifact-report.json").write_text("{}")
    loose = root / "loose.tmp"
    loose.write_bytes(b"z")
    fresh = root / "job-fresh"
    fresh.mkdir()
    t_old = time.time() - 7200
    for p in (old, old / "audio_enhanced_engine", old / "audio_enhanced_engine" / "enhanced.wav",
              old_report, old_report / "artifact-report.json", loose):
        os.utime(p, (t_old, t_old))

    assert purge_workspaces(min_age_s=600.0) == 3  # old dirs + loose file; fresh is skipped
    assert not old.exists() and not old_report.exists() and not loose.exists()
    assert fresh.exists()
    assert purge_workspaces(keep=True, min_age_s=0.0) == 0  # keep_workspace on -> nothing
    assert fresh.exists()
    assert purge_workspaces(min_age_s=0.0) == 1
    assert not fresh.exists()


def test_safe_rmtree_removes_a_tree(tmp_path):
    d = tmp_path / "t"
    (d / "a").mkdir(parents=True)
    (d / "a" / "f.txt").write_text("x")
    assert safe_rmtree(d) is True and not d.exists()
    assert safe_rmtree(d) is True  # already gone


def test_reports_dir_is_persistent_and_outside_workspaces(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    rd = reports_dir()
    assert rd.is_dir() and "workspaces" not in rd.parts
    assert rd == tmp_path / "appdata" / "ai-video-enhancer" / "reports"


def _tiny_audio(path: Path) -> Path:
    from aive.stages.ingest import find_ffmpeg

    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=44100:duration=0.3", "-b:a", "96k", str(path)],
        check=True,
    )
    return path


def test_audio_work_dir_is_next_to_the_source(tmp_path, monkeypatch):
    from aive.core.audio_pipeline import audio_work_dir

    _isolate(tmp_path, monkeypatch)
    src = tmp_path / "music" / "song.mp3"
    src.parent.mkdir(parents=True)
    work = audio_work_dir(src, "job1")
    assert work == src.parent / "song_aive_tmp" and work.is_dir()
    # a stale leftover of the same name is replaced, not reused
    (work / "stale.bin").write_bytes(b"1")
    work2 = audio_work_dir(src, "job2")
    assert work2 == work and work2.is_dir() and not (work2 / "stale.bin").exists()


def test_audio_job_writes_the_enhanced_audio_next_to_the_source_then_clears_it(tmp_path, monkeypatch):
    from aive.core.orchestrator import PipelineConfig, run_pipeline
    from aive.stages.audio import enhance as enh

    _isolate(tmp_path, monkeypatch)
    src = _tiny_audio(tmp_path / "music" / "tune.mp3")
    seen: dict = {}

    def fake_enhance(source, out_base, cfg, container="mp4", control=None):
        out_base = Path(out_base)
        seen["out_base"] = out_base
        out_base.parent.mkdir(parents=True, exist_ok=True)
        out = out_base.with_suffix(".flac")
        out.write_bytes(b"enhanced")
        return out

    def fake_encode(src_path, out, fmt="m4a", **kw):
        Path(out).write_bytes(b"encoded")
        return Path(out)

    monkeypatch.setattr(enh, "enhance_audio", fake_enhance)
    import aive.stages.encode as enc
    import aive.core.audio_pipeline as ap

    monkeypatch.setattr(ap, "encode_audio", lambda s, o, fmt="m4a", **k: fake_encode(s, o, fmt))

    out = tmp_path / "music" / "tune_enhanced.m4a"
    cfg = PipelineConfig(audio_enhance_enabled=True, audio_enhance_mode="denoise", audio_output_format="m4a")
    res = run_pipeline("audclean1", src, out, cfg)

    # the enhanced audio was generated in the SAME folder as the original...
    assert seen["out_base"].parent.parent == src.parent
    assert seen["out_base"].parent.name == "tune_aive_tmp"
    # ...the final output is next to the original and the temp folder is gone
    assert res["output_path"] == str(out) and out.exists()
    assert not (src.parent / "tune_aive_tmp").exists()
    assert list(workspaces_dir().glob("audclean1*")) == []


def test_video_pipeline_clears_its_workspace_on_failure(tmp_path, monkeypatch):
    from aive.core.orchestrator import PipelineConfig, run_pipeline
    from aive.stages.ingest import find_ffmpeg

    _isolate(tmp_path, monkeypatch)
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=64x48:rate=10:duration=0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    job_id = "failjob1"
    cfg = PipelineConfig(scene_split=False, fi_enabled=False, sr_enabled=False, qa_enabled=False,
                         output_codec="no-such-codec")
    with pytest.raises(Exception):
        run_pipeline(job_id, clip, tmp_path / "out.mp4", cfg)
    # the workspace (chunks, spools, enhanced-audio temp) is cleared after a failure
    assert not (workspaces_dir() / job_id).exists()
