"""Optimized end-to-end flow (temporal stability): effective pipeline options, presets,
decode/encode filter plumbing and the upscale Lanczos anchor — while every piece stays
independently usable."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from aive.config import Settings
from aive.core.orchestrator import PipelineConfig, build_stage_chain
from aive.stages.encode import encode_video
from aive.stages.ingest import decode_filter, decode_frames
from aive.stages.upscale.stage import UpscaleConfig, _blend_lanczos

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def test_effective_helpers_default_off():
    pc = PipelineConfig()
    assert pc.effective_stage_order() == pc.stage_order
    assert pc.effective_preclean_filter() is None
    assert pc.effective_lanczos_blend() == 0.0
    assert pc.effective_post_filters() == ""


def test_effective_helpers_optimized_flow():
    pc = PipelineConfig(optimized_flow=True, stage_order="fi_first")
    assert pc.effective_stage_order() == "sr_first"
    assert pc.effective_preclean_filter() == "hqdn3d=1.50:1.50:6.00:6.00"
    assert pc.effective_lanczos_blend() == pytest.approx(0.20)
    assert pc.effective_post_filters() == "deflicker=mode=am:size=10,noise=alls=15:allf=t+u"


def test_individual_switches_work_without_the_flow():
    pc = PipelineConfig(
        preclean_enabled=True, preclean_strength=2.0,
        deflicker_enabled=True, deflicker_size=5,
        grain_enabled=True, grain_strength=2.0,
        sr_lanczos_blend=0.30,
    )
    assert pc.effective_stage_order() == pc.stage_order  # order untouched
    assert pc.effective_preclean_filter() == "hqdn3d=3.00:3.00:12.00:12.00"
    assert pc.effective_post_filters() == "deflicker=mode=am:size=5,noise=alls=20:allf=t+u"
    assert pc.effective_lanczos_blend() == pytest.approx(0.30)
    # each piece alone
    assert PipelineConfig(deflicker_enabled=True).effective_post_filters() == "deflicker=mode=am:size=10"
    assert PipelineConfig(grain_enabled=True).effective_post_filters() == "noise=alls=15:allf=t+u"
    assert PipelineConfig(preclean_enabled=True).effective_preclean_filter() == "hqdn3d=1.50:1.50:6.00:6.00"
    # clamping
    assert PipelineConfig(sr_lanczos_blend=9.0).effective_lanczos_blend() == pytest.approx(0.45)


def test_settings_flow_and_fingerprint():
    from aive.config import DEFAULTS

    assert DEFAULTS["optimized_flow"] is False and DEFAULTS["preclean_strength"] == 1.0
    assert DEFAULTS["deflicker_size"] == 10 and DEFAULTS["grain_strength"] == 1.5
    s = Settings(optimized_flow=True, sr_enabled=True, sr_model="seedvr_anime", sr_scale=2)
    pc = PipelineConfig.from_settings(s)
    assert pc.optimized_flow is True
    uc = pc.upscale_config()
    assert uc.lanczos_blend == pytest.approx(0.20)
    # preclean / anchor change the chunk content -> fingerprint changes
    base = PipelineConfig(preclean_enabled=True).content_fingerprint()
    assert PipelineConfig(preclean_enabled=True, preclean_strength=2.0).content_fingerprint() != base
    assert PipelineConfig(sr_lanczos_blend=0.3).content_fingerprint() != PipelineConfig().content_fingerprint()
    # deflicker / grain are final-encode look only -> fingerprint unchanged
    assert PipelineConfig(deflicker_enabled=True).content_fingerprint() == PipelineConfig().content_fingerprint()
    assert PipelineConfig(grain_enabled=True, grain_strength=3.0).content_fingerprint() == PipelineConfig().content_fingerprint()


def test_build_stage_chain_optimized_order():
    def cfg(**kw):
        base = dict(sr_enabled=True, sr_model="seedvr_anime", sr_scale=2, fi_enabled=True,
                    fi_model="rife_425", fi_target_fps=60.0, qa_enabled=False, face_enabled=False,
                    widescreen_enabled=False)
        base.update(kw)
        return PipelineConfig(**base)

    assert [st.name for st in build_stage_chain(cfg(stage_order="fi_first"))] == ["interpolate", "upscale"]
    # the optimized flow forces interpolation AFTER the upscale
    assert [st.name for st in build_stage_chain(cfg(stage_order="fi_first", optimized_flow=True))] == ["upscale", "interpolate"]


def test_decode_filter_chain():
    assert decode_filter(0, None) is None
    assert decode_filter(0, "") is None
    assert decode_filter(5, None) == "select='gte(n\\,5)'"
    assert decode_filter(0, "hqdn3d=1.5:1.5:6:6") == "hqdn3d=1.5:1.5:6:6"
    assert decode_filter(3, "hqdn3d=1:1:3:3") == "select='gte(n\\,3)',hqdn3d=1:1:3:3"


def test_blend_lanczos_anchor():
    import cv2

    rng = np.random.default_rng(0)
    src = rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)
    out = rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)
    assert np.array_equal(_blend_lanczos(src, out, 0.0), out)
    lanc = cv2.resize(src, (32, 24), interpolation=cv2.INTER_LANCZOS4)
    assert np.array_equal(_blend_lanczos(src, out, 1.0), lanc)
    mix = _blend_lanczos(src, out, 0.2)
    expect = np.clip(out.astype(np.float32) * 0.8 + lanc.astype(np.float32) * 0.2 + 0.5, 0, 255).astype(np.uint8)
    assert np.array_equal(mix, expect)


def test_optimized_preset():
    from aive.ui.presets import PRESETS, PRESET_ORDER, apply_preset

    assert "optimized" in PRESET_ORDER and PRESET_ORDER.index("optimized") < PRESET_ORDER.index("fast_preview")
    fields = PRESETS["optimized"]["fields"]
    # every preset key must be a real Settings field
    from dataclasses import fields as dc_fields

    names = {f.name for f in dc_fields(Settings)}
    assert set(fields) <= names
    merged = apply_preset({}, "optimized")
    assert merged["optimized_flow"] is True and merged["stage_order"] == "sr_first"
    assert merged["sr_model"] == "seedvr_anime" and merged["sr_scale"] == 2 and merged["sr_passes"] == []
    assert merged["preclean_enabled"] is True and merged["sr_lanczos_blend"] == pytest.approx(0.20)
    assert merged["deflicker_enabled"] is True and merged["grain_enabled"] is True
    assert merged["output_codec"] == "x265-10bit-anime" and merged["crf"] == 17
    assert merged["qa_ai_repairs"] is False
    Settings(**apply_preset(Settings().__dict__, "optimized"))  # constructs cleanly


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not on PATH")
def test_decode_and_encode_with_filters(tmp_path):
    src = tmp_path / "src.mp4"
    r = subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=160x120:rate=24:duration=0.4", "-frames:v", "8",
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(src),
    ], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    frames = list(decode_frames(src, vf="hqdn3d=1.5:1.5:6:6"))
    assert len(frames) == 8 and frames[0].shape == (120, 160, 3)
    tail = list(decode_frames(src, start_frame=2, vf="hqdn3d=1.5:1.5:6:6"))
    assert len(tail) == 6
    out = encode_video(iter(frames[:4]), tmp_path / "out.mp4", 160, 120, "24", crf=18,
                       vf_extra="deflicker=mode=am:size=5,noise=alls=10:allf=t+u")
    assert out.exists() and out.stat().st_size > 0
    from aive.stages.ingest import probe

    info = probe(out)
    assert (info.width, info.height) == (160, 120)


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_optimized_flow_controls(qapp):
    from aive.ui.pages.settings_page import SettingsPage

    page = SettingsPage()
    assert page.opt_flow_cb.isChecked() is False
    page.opt_flow_cb.setChecked(True)  # mirrors the pieces in the controls
    assert page.preclean_cb.isChecked() and page.deflicker_cb.isChecked() and page.grain_cb.isChecked()
    assert page.lanczos_blend_spin.value() == pytest.approx(0.20)
    assert page.order_combo.currentData() == "sr_first"
    data = page.collect()
    assert data["optimized_flow"] is True and data["preclean_enabled"] is True
    assert data["sr_lanczos_blend"] == pytest.approx(0.20)
    assert data["deflicker_enabled"] is True and data["grain_enabled"] is True
    # untick the flow: the pieces keep their state (independent phases still work)
    page.opt_flow_cb.setChecked(False)
    assert page.preclean_cb.isChecked() and page.order_combo.currentData() == "sr_first"
    page.lanczos_blend_spin.setValue(0.35)
    page.deflicker_size_spin.setValue(14)
    page.grain_strength_spin.setValue(2.5)
    page.preclean_strength_spin.setValue(1.5)
    data = page.collect()
    assert data["optimized_flow"] is False and data["sr_lanczos_blend"] == pytest.approx(0.35)
    assert data["deflicker_size"] == 14 and data["grain_strength"] == pytest.approx(2.5)
    assert data["preclean_strength"] == pytest.approx(1.5)
    page.deleteLater()
