"""Home workspace (media tabs, template cards, extras, Analyze & suggest) and main-window wiring."""
from __future__ import annotations

import os
import subprocess

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from aive.config import Settings  # noqa: E402
from aive.core.suggest import Suggestion  # noqa: E402
from aive.stages.ingest import find_ffmpeg  # noqa: E402
from aive.ui.pages.home_page import HomePage  # noqa: E402
from aive.ui.presets import PRESETS, TEMPLATE_SETS, template_keys  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def home(qapp):
    page = HomePage()
    yield page
    page.deleteLater()


def test_templates_cover_all_media_tabs():
    assert set(TEMPLATE_SETS) == {"video", "audio", "image"}
    for kind, keys in TEMPLATE_SETS.items():
        assert keys and all(k in PRESETS for k in keys), kind
        assert template_keys(kind) == list(keys)
    assert "anime" in TEMPLATE_SETS["video"] and "optimized" in TEMPLATE_SETS["video"]
    assert "audio_speech" in TEMPLATE_SETS["audio"] and "image_detail" in TEMPLATE_SETS["image"]


def test_home_tabs_and_template_cards(home):
    assert home.tabs.count() == 3
    assert [home.tabs.tabText(i) for i in range(3)] == ["Video", "Audio", "Image / photo"]
    assert home.current_kind() == "video"
    assert set(home._template_buttons) == set(TEMPLATE_SETS["video"])
    assert home.extras_box.isVisibleTo(home) and not home.audio_panel.isVisibleTo(home)

    home.show_tab("audio")
    assert home.current_kind() == "audio"
    # Audio tab: no template cards, the full audio options instead (same fields as Advanced)
    assert home._template_buttons == {}
    assert home.templates_wrap.isVisibleTo(home) is False and home.tpl_head.isVisibleTo(home) is False
    assert home.audio_panel.isVisibleTo(home) and not home.extras_box.isVisibleTo(home)
    assert home.audio_full_mode_combo.count() == 6
    assert home.audio_denoise_combo.count() == 3 and home.audio_separator_combo.count() == 5
    assert home.audio_sr_model_combo.count() == 3 and home.audio_sr_steps_combo.count() == 4
    assert home.audio_fmt_combo.count() == 5

    home.show_tab("image")
    assert home.current_kind() == "image"
    assert set(home._template_buttons) == set(TEMPLATE_SETS["image"])
    assert home.templates_wrap.isVisibleTo(home) and home.tpl_head.isVisibleTo(home)
    assert home.image_opts.isVisibleTo(home) and not home.audio_panel.isVisibleTo(home)


def test_audio_tab_full_options_sync_and_gating(home):
    patches: list[dict] = []
    home.settings_patch.connect(patches.append)
    home.show_tab("audio")
    home.load(Settings(audio_enhance_enabled=False))
    assert home.audio_enh_cb.isChecked() is False
    assert home.audio_full_mode_combo.isEnabled() is False  # gated by the enable checkbox
    home.audio_enh_cb.setChecked(True)
    assert home.audio_full_mode_combo.isEnabled() is True
    assert patches and patches[-1]["audio_enhance_enabled"] is True
    assert home.audio_cb.isChecked() is True  # mirrored into the video extras
    # separate_sr_* mode enables separator / AudioSR controls, disables the denoiser
    home.audio_full_mode_combo.setCurrentIndex(home.audio_full_mode_combo.findData("separate_sr_remix"))
    assert home.audio_separator_combo.isEnabled() and home.audio_sr_model_combo.isEnabled()
    assert home.audio_sr_steps_combo.isEnabled() and home.audio_denoise_combo.isEnabled() is False
    assert home.audio_mode_combo.currentData() == "separate_sr_remix"  # video extras mirrored
    home.audio_separator_combo.setCurrentIndex(home.audio_separator_combo.findData("deformer_m"))
    home.audio_sr_model_combo.setCurrentIndex(home.audio_sr_model_combo.findData("speech"))
    home.audio_sr_steps_combo.setCurrentIndex(home.audio_sr_steps_combo.findData(100))
    home.audio_fmt_combo.setCurrentIndex(home.audio_fmt_combo.findData("flac"))
    p = patches[-1]
    assert p["audio_separator"] == "deformer_m" and p["audio_sr_model"] == "speech"
    assert p["audio_sr_steps"] == 100 and p["audio_output_format"] == "flac"
    # denoise mode enables the denoiser instead
    home.audio_full_mode_combo.setCurrentIndex(home.audio_full_mode_combo.findData("denoise_upsample48k"))
    assert home.audio_denoise_combo.isEnabled() and home.audio_separator_combo.isEnabled() is False
    # load reflects every audio field (incl. multichannel, absent from the video extras list)
    home.load(Settings(audio_enhance_enabled=True, audio_enhance_mode="separate_sr_multichannel",
                       audio_denoise="afftdn", audio_separator="deformer_paper", audio_sr_model="none",
                       audio_sr_steps=200, audio_output_format="opus"))
    data = home.collect()
    assert data["audio_enhance_mode"] == "separate_sr_multichannel"
    assert data["audio_denoise"] == "afftdn" and data["audio_separator"] == "deformer_paper"
    assert data["audio_sr_model"] == "none" and data["audio_sr_steps"] == 200
    assert data["audio_output_format"] == "opus"
    assert home.audio_full_mode_combo.currentData() == "separate_sr_multichannel"
    # changing the video-extras mode mirrors back into the panel
    home.show_tab("video")
    home.audio_mode_combo.setCurrentIndex(home.audio_mode_combo.findData("loudnorm"))
    assert home.audio_full_mode_combo.currentData() == "loudnorm"


def test_home_minimum_width_fits_screen(home):
    """Long template descriptions must not widen the window (regression: 7894 px min width)."""
    for kind in ("video", "audio", "image"):
        home.show_tab(kind)
        assert home.minimumSizeHint().width() < 1000, kind
        for key, btn in home._template_buttons.items():
            assert "\n" not in btn.text(), key  # label only; description is a wrapped label
            assert len(btn.text()) < 40, key
    home.show_tab("video")
    assert home.templates_grid.count() == len(TEMPLATE_SETS["video"])


def test_template_click_emits_key(home):
    got = []
    home.template_selected.connect(got.append)
    home._template_buttons["video_old_tv"].click()
    assert got == ["video_old_tv"]
    home.set_active_template("video_old_tv")
    assert home._template_buttons["video_old_tv"].isChecked() is True
    home.show_tab("image")
    home._template_buttons["image_detail"].click()
    assert got[-1] == "image_detail"
    home.show_tab("audio")
    assert home._template_buttons == {}  # no templates on the Audio tab


def test_extras_patch_and_load_round_trip(home):
    patches: list[dict] = []
    home.settings_patch.connect(patches.append)
    home.load(Settings(face_enabled=False, face_temporal_flow=True, audio_enhance_enabled=False,
                       widescreen_enabled=False, stereo_enabled=False, depth_enabled=False,
                       audio_output_format="flac", image_output_format="webp", image_quality=88))
    assert patches == []  # load emits nothing
    assert home.face_temporal_cb.isEnabled() is False  # needs face restoration
    home.face_cb.setChecked(True)
    assert home.face_temporal_cb.isEnabled() is True
    assert patches and patches[-1]["face_enabled"] is True
    home.audio_cb.setChecked(True)
    home.audio_mode_combo.setCurrentIndex(home.audio_mode_combo.findData("loudnorm"))
    assert patches[-1]["audio_enhance_enabled"] is True
    assert patches[-1]["audio_enhance_mode"] == "loudnorm"
    home.show_tab("audio")
    home.audio_fmt_combo.setCurrentIndex(home.audio_fmt_combo.findData("mp3"))
    assert patches[-1]["audio_output_format"] == "mp3"
    home.show_tab("image")
    home.image_fmt_combo.setCurrentIndex(home.image_fmt_combo.findData("jpeg"))
    home.image_quality_spin.setValue(80)
    assert patches[-1]["image_output_format"] == "jpeg" and patches[-1]["image_quality"] == 80
    data = home.collect()
    assert data["face_enabled"] and data["face_temporal_flow"] and data["audio_enhance_mode"] == "loudnorm"
    assert data["audio_output_format"] == "mp3" and data["image_output_format"] == "jpeg"
    # every field the Home controls owns is a Settings field
    import dataclasses

    assert set(data) <= {f.name for f in dataclasses.fields(Settings)}


def test_queue_filter_selection_and_current_path(home):
    rows = [
        {"path": "C:/x/clip.mp4", "kind": "video", "status": "pending", "detail": "", "info_text": "320×240 · 10 fps"},
        {"path": "C:/x/song.mp3", "kind": "audio", "status": "pending", "detail": "", "info_text": "22050 Hz mono"},
        {"path": "C:/x/pic.png", "kind": "image", "status": "pending", "detail": "", "info_text": "64×48 image"},
    ]
    home.set_queue(rows)
    assert home.table.rowCount() == 1  # video tab shows only the video
    assert home.current_file_path() == "C:/x/clip.mp4"
    home.show_tab("audio")
    assert home.table.rowCount() == 1
    assert home.table.item(0, 0).text() == "song.mp3"
    assert home.current_file_path() == "C:/x/song.mp3"
    home.table.selectRow(0)
    assert home.selected_paths() == ["C:/x/song.mp3"]
    home.show_tab("image")
    assert home.table.item(0, 0).text() == "pic.png"


def test_suggestions_panel_apply(home):
    applied: list[dict] = []
    home.suggestions_applied.connect(applied.append)
    sug = [
        Suggestion("upscale", "Upscale x4", "detail a", {"sr_enabled": True, "sr_scale": 4}, checked=True),
        Suggestion("stereo", "3D", "optional", {"stereo_enabled": True}, checked=False, optional=True),
    ]
    home.set_suggestions(sug, "320×240 · 10 fps")
    assert home.sug_scroll.isVisibleTo(home) is True
    checks = home._suggestion_checks()
    assert [c.text() for c in checks] == ["Upscale x4", "3D"]
    assert [c.isChecked() for c in checks] == [True, False]
    assert home.apply_btn.isEnabled() is True
    assert home.suggestion_patch() == {"sr_enabled": True, "sr_scale": 4}
    home.apply_btn.click()
    assert applied == [{"sr_enabled": True, "sr_scale": 4}]
    assert home._suggestion_checks() == []  # panel cleared after applying
    assert home.sug_scroll.isVisibleTo(home) is False
    assert home.apply_btn.isEnabled() is False
    home.set_suggestions([], "nothing to suggest")
    assert "nothing" in home.analyze_status.text()


def test_main_window_home_wiring(qapp, tmp_path):
    from aive.ui.main_window import MainWindow

    # media files for add_files / analysis
    mp3 = tmp_path / "tone.mp3"
    subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=22050:duration=0.5", "-ac", "1", "-b:a", "64k", str(mp3)], check=True)
    png = tmp_path / "pic.png"
    from PIL import Image

    Image.fromarray(np.full((48, 64, 3), 100, dtype=np.uint8)).save(png)
    mp4 = tmp_path / "clip.mp4"
    subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=160x120:rate=10:duration=0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(mp4)], check=True)

    win = MainWindow(settings_path=str(tmp_path / "settings.json"))
    try:
        assert [win.nav.item(i).text() for i in range(win.nav.count())] == [
            "Home", "Advanced", "Processing", "Report", "Preview"
        ]
        assert win.home_page.current_kind() == "video"

        # add_files classifies by kind, fills info text and switches to the last file's tab
        win.add_files([str(mp4)])
        assert len(win.queue) == 1 and win.queue[0]["kind"] == "video"
        assert "160×120" in win.queue[0]["info_text"]
        win.add_files([str(mp3), str(png)])
        assert [q["kind"] for q in win.queue] == ["video", "audio", "image"]
        assert "22050 Hz mono" in win.queue[1]["info_text"]
        assert "64×48" in win.queue[2]["info_text"]
        assert win.home_page.current_kind() == "image"
        win.home_page.show_tab("audio")
        assert win.home_page.table.rowCount() == 1

        # Analyze & suggest on the audio file
        win.on_analyze_requested(str(mp3))
        assert len(win.home_page._suggestions) == 1
        assert win.home_page._suggestions[0].key == "audio_sr"
        assert "22050 Hz" in win.home_page.analyze_status.text()
        # applying suggestions patches the shared settings + refreshes the Advanced page
        win.on_home_settings_patch(win.home_page.suggestion_patch())
        assert win.settings.audio_enhance_enabled is True
        assert win.settings.audio_enhance_mode == "separate_sr_remix"
        assert win.settings_page.audio_enh_cb.isChecked() is True
        assert win.settings_page.audio_mode_combo.currentData() == "separate_sr_remix"

        # extras toggles on Home patch the same settings
        win.on_home_settings_patch({"stereo_enabled": True})
        assert win.settings.stereo_enabled is True
        assert win.settings_page.stereo_cb.isChecked() is True

        # a template card applies its preset (audio_speech -> denoise + 48 kHz)
        win.on_preset_changed("audio_speech")
        assert win.settings.audio_enhance_enabled is True
        assert win.settings.audio_enhance_mode == "denoise_upsample48k"
        assert win.settings.audio_output_format == "m4a"
        assert win.settings_page.audio_enh_cb.isChecked() is True
        # and the video template list still works through the Settings preset combo
        win.on_preset_changed("anime")
        assert win.settings.sr_model == "shufflecugan_x2" and win.settings.fi_enabled is True
        # output extension by media kind (used by _start_next)
        from aive.ui.main_window import unique_output_path

        assert unique_output_path(str(mp3), "flac").endswith("tone_enhanced.flac")
        assert unique_output_path(str(png), "jpeg").endswith("pic_enhanced.jpeg")
    finally:
        win.close()
