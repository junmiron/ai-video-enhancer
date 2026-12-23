"""Home workspace (media tabs, embedded Advanced options, Audio panel gating, suggestions)
and main-window wiring."""
from __future__ import annotations

import dataclasses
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
from aive.ui.pages.settings_page import (  # noqa: E402
    GROUP_ABOUT,
    GROUP_AUDIO,
    GROUP_IMAGE_OUTPUT,
    GROUP_INTERP,
    GROUP_OUTPUT,
    IMAGE_GROUPS,
    SettingsPage,
)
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


def _visible_groups(page: SettingsPage) -> list[str]:
    return [t for t, box in page._groups.items() if box.isVisibleTo(page)]


def test_templates_cover_all_media_tabs():
    assert set(TEMPLATE_SETS) == {"video", "audio", "image"}
    for kind, keys in TEMPLATE_SETS.items():
        assert keys and all(k in PRESETS for k in keys), kind
        assert template_keys(kind) == list(keys)
    assert "anime" in TEMPLATE_SETS["video"] and "optimized" in TEMPLATE_SETS["video"]
    assert "audio_speech" in TEMPLATE_SETS["audio"] and "image_detail" in TEMPLATE_SETS["image"]


def test_home_tabs_show_the_options_for_the_kind(home):
    assert home.tabs.count() == 3
    assert [home.tabs.tabText(i) for i in range(3)] == ["Video", "Audio", "Image / photo"]
    assert home.current_kind() == "video"

    # Video tab: the full Advanced options (no cards), every group except About, video presets
    assert home.video_options.isVisibleTo(home)
    assert not home.audio_box.isVisibleTo(home) and not home.image_options.isVisibleTo(home)
    groups = _visible_groups(home.video_options)
    assert GROUP_ABOUT not in groups and GROUP_AUDIO in groups and GROUP_INTERP in groups
    assert len(groups) == len(set(home.video_options.group_titles())) - 1
    video_keys = [home.video_options.preset_combo.itemData(i)
                  for i in range(home.video_options.preset_combo.count())]
    assert video_keys == template_keys("video")
    for attr in ("sr_cb", "sr_combo", "fi_cb", "face_cb", "ws_cb", "depth_cb", "stereo_cb",
                 "order_combo", "codec_combo", "crf_spin", "audio_enh_cb", "backend_combo"):
        assert hasattr(home.video_options, attr), attr

    # Audio tab: the compact audio panel (no embedded Advanced page)
    home.show_tab("audio")
    assert home.current_kind() == "audio"
    assert home.audio_box.isVisibleTo(home)
    assert not home.video_options.isVisibleTo(home) and not home.image_options.isVisibleTo(home)
    assert home.audio_full_mode_combo.count() == 7
    assert home.audio_denoise_combo.count() == 3 and home.audio_separator_combo.count() == 5
    assert home.audio_sr_model_combo.count() == 3 and home.audio_sr_steps_combo.count() == 4
    assert home.audio_fmt_combo.count() == 5

    # Image tab: only the image-relevant Advanced groups + the image presets
    home.show_tab("image")
    assert home.current_kind() == "image"
    assert home.image_options.isVisibleTo(home) and not home.audio_box.isVisibleTo(home)
    assert _visible_groups(home.image_options) == list(IMAGE_GROUPS)
    assert GROUP_IMAGE_OUTPUT in IMAGE_GROUPS and GROUP_OUTPUT not in IMAGE_GROUPS
    image_keys = [home.image_options.preset_combo.itemData(i)
                  for i in range(home.image_options.preset_combo.count())]
    assert image_keys == template_keys("image")


def test_audio_tab_mode_gating_greys_out_the_other_options(home):
    patches: list[dict] = []
    home.settings_patch.connect(patches.append)
    home.show_tab("audio")
    home.load(Settings(audio_enhance_enabled=False))
    assert patches == []
    assert home.audio_enh_cb.isChecked() is False
    assert home.audio_full_mode_combo.isEnabled() is False  # gated by the enable checkbox
    assert home.aud_mode_lbl.isEnabled() is False
    assert home.aud_output_lbl.isEnabled()  # output format always applies
    assert home.audio_fmt_combo.isEnabled()

    home.audio_enh_cb.setChecked(True)
    assert home.audio_full_mode_combo.isEnabled() is True and home.aud_mode_lbl.isEnabled()
    assert patches and patches[-1]["audio_enhance_enabled"] is True

    # denoise mode: denoiser enabled, everything of the other modes greyed (controls + labels)
    home.audio_full_mode_combo.setCurrentIndex(home.audio_full_mode_combo.findData("denoise_upsample48k"))
    assert home.audio_denoise_combo.isEnabled() and home.aud_denoise_lbl.isEnabled()
    for w in (home.audio_separator_combo, home.aud_sep_lbl, home.audio_sr_model_combo, home.aud_srmodel_lbl,
              home.audio_sr_steps_combo, home.aud_srsteps_lbl,
              home.audio_overtone_variant_combo, home.aud_overtone_lbl,
              home.audio_overtone_steps_combo, home.aud_overtone_steps_lbl):
        assert w.isEnabled() is False

    # separate_sr_* mode: separator + AudioSR model/steps enabled, denoiser greyed
    home.audio_full_mode_combo.setCurrentIndex(home.audio_full_mode_combo.findData("separate_sr_remix"))
    assert home.audio_separator_combo.isEnabled() and home.aud_sep_lbl.isEnabled()
    assert home.audio_sr_model_combo.isEnabled() and home.aud_srmodel_lbl.isEnabled()
    assert home.audio_sr_steps_combo.isEnabled() and home.aud_srsteps_lbl.isEnabled()
    assert home.audio_denoise_combo.isEnabled() is False and home.aud_denoise_lbl.isEnabled() is False
    assert home.audio_overtone_variant_combo.isEnabled() is False
    home.audio_sr_model_combo.setCurrentIndex(home.audio_sr_model_combo.findData("none"))
    assert home.audio_sr_steps_combo.isEnabled() is False  # no AudioSR -> no steps
    home.audio_sr_model_combo.setCurrentIndex(home.audio_sr_model_combo.findData("speech"))

    # overtone mode: only the Overtone variant/steps are enabled
    home.audio_full_mode_combo.setCurrentIndex(home.audio_full_mode_combo.findData("overtone"))
    assert home.audio_overtone_variant_combo.isEnabled() and home.aud_overtone_lbl.isEnabled()
    assert home.audio_overtone_steps_combo.isEnabled() and home.aud_overtone_steps_lbl.isEnabled()
    for w in (home.audio_denoise_combo, home.audio_separator_combo, home.audio_sr_model_combo,
              home.audio_sr_steps_combo):
        assert w.isEnabled() is False

    # loudnorm has no mode options at all: every mode-specific row is greyed
    home.audio_full_mode_combo.setCurrentIndex(home.audio_full_mode_combo.findData("loudnorm"))
    for w in (home.audio_denoise_combo, home.audio_separator_combo, home.audio_sr_model_combo,
              home.audio_sr_steps_combo, home.audio_overtone_variant_combo, home.audio_overtone_steps_combo):
        assert w.isEnabled() is False
    assert home.audio_fmt_combo.isEnabled()

    # collect reflects the audio fields
    home.load(Settings(audio_enhance_enabled=True, audio_enhance_mode="separate_sr_multichannel",
                       audio_denoise="afftdn", audio_separator="deformer_paper", audio_sr_model="none",
                       audio_sr_steps=200, audio_output_format="opus"))
    data = home.collect()
    assert data["audio_enhance_mode"] == "separate_sr_multichannel"
    assert data["audio_denoise"] == "afftdn" and data["audio_separator"] == "deformer_paper"
    assert data["audio_sr_model"] == "none" and data["audio_sr_steps"] == 200
    assert data["audio_output_format"] == "opus"
    assert home.audio_full_mode_combo.currentData() == "separate_sr_multichannel"
    assert data["audio_enhance_mode"] in {home.audio_full_mode_combo.itemData(i)
                                          for i in range(home.audio_full_mode_combo.count())}


def test_settings_page_audio_gating_and_embedding(qapp):
    """The Advanced page gets the same mode gating; the embedded-page helpers work."""
    sp = SettingsPage(scroll=False)
    assert "Image output" in sp.group_titles() and GROUP_IMAGE_OUTPUT in sp._groups
    # rows are narrow enough to embed without horizontal scrolling
    assert sp.minimumSizeHint().width() < 1000

    sp.load(Settings(audio_enhance_enabled=True, audio_enhance_mode="separate_sr_remix"))
    assert sp.audio_mode_combo.isEnabled() and sp.audio_separator_combo.isEnabled()
    assert sp.audio_sr_model_combo.isEnabled() and sp.audio_denoise_combo.isEnabled() is False
    assert sp.audio_denoise_lbl.isEnabled() is False and sp.audio_sep_lbl.isEnabled()
    assert sp.audio_overtone_variant_combo.isEnabled() is False
    sp.audio_mode_combo.setCurrentIndex(sp.audio_mode_combo.findData("overtone"))
    assert sp.audio_overtone_variant_combo.isEnabled() and sp.audio_overtone_lbl.isEnabled()
    assert sp.audio_separator_combo.isEnabled() is False
    sp.audio_enh_cb.setChecked(False)
    assert sp.audio_mode_combo.isEnabled() is False and sp.audio_overtone_variant_combo.isEnabled() is False

    # visible groups + preset combo control (what the Home tabs use)
    sp2 = SettingsPage(scroll=False, preset_keys=[], groups=IMAGE_GROUPS)
    assert _visible_groups(sp2) == list(IMAGE_GROUPS)
    assert sp2.preset_combo.count() == 0 and not sp2.preset_combo.isVisibleTo(sp2)
    sp2.set_visible_groups(None)
    assert len(_visible_groups(sp2)) == len(sp2.group_titles())
    sp3 = SettingsPage(scroll=False)
    assert sp3.set_preset_key("optimized") is True and sp3.current_preset_key() == "optimized"
    assert sp3.set_preset_key("not-a-preset") is False
    sp.deleteLater()
    sp2.deleteLater()
    sp3.deleteLater()


def test_home_minimum_width_fits_screen(home):
    """The embedded options must not widen the window past the screen (regression: 7894 px)."""
    for kind in ("video", "audio", "image"):
        home.show_tab(kind)
        assert home.minimumSizeHint().width() < 1000, kind
    assert home.video_options.minimumSizeHint().width() < 1000
    assert home.image_options.minimumSizeHint().width() < 1000


def test_preset_combo_emits_and_can_be_set(home):
    got: list[str] = []
    home.preset_selected.connect(got.append)
    combo = home.video_options.preset_combo
    combo.setCurrentIndex(combo.findData("video_old_tv"))
    assert got == ["video_old_tv"]
    home.set_preset_key("anime")
    assert home.video_options.current_preset_key() == "anime"
    assert got == ["video_old_tv"]  # set_preset_key does not emit
    home.show_tab("image")
    icombo = home.image_options.preset_combo
    icombo.setCurrentIndex(icombo.findData("image_detail"))
    assert got[-1] == "image_detail"


def test_embedded_options_change_emits_and_round_trips(home):
    changed: list[int] = []
    patches: list[dict] = []
    home.options_changed.connect(lambda: changed.append(1))
    home.settings_patch.connect(patches.append)
    home.load(Settings(sr_enabled=False, face_enabled=False, face_temporal_flow=True,
                       audio_enhance_enabled=False, stereo_enabled=False, image_output_format="webp",
                       image_quality=88))
    assert changed == [] and patches == []  # load emits nothing
    assert home.video_options.face_cb.isChecked() is False
    # 0.0-valued / off-valued settings survive load
    assert home.video_options.face_temporal_cb.isCheckable() is True

    home.video_options.face_cb.setChecked(True)
    assert changed, "changing a control in the embedded options must emit options_changed"
    assert home.collect()["face_enabled"] is True
    assert home.video_options.face_temporal_cb.isEnabled() is True  # temporal needs face on

    home.show_tab("image")
    home.image_options.image_fmt_combo.setCurrentIndex(home.image_options.image_fmt_combo.findData("jpeg"))
    home.image_options.image_quality_spin.setValue(80)
    data = home.collect()
    assert data["image_output_format"] == "jpeg" and data["image_quality"] == 80

    home.show_tab("audio")
    home.audio_enh_cb.setChecked(True)
    home.audio_full_mode_combo.setCurrentIndex(home.audio_full_mode_combo.findData("loudnorm"))
    assert patches and patches[-1]["audio_enhance_enabled"] is True
    assert patches[-1]["audio_enhance_mode"] == "loudnorm"
    assert set(home.collect()) <= {f.name for f in dataclasses.fields(Settings)}


def test_video_tab_audio_checkbox_is_not_overwritten_by_the_audio_panel(home):
    """The hidden Audio-tab panel must not override audio fields edited on the Video tab."""
    home.load(Settings(audio_enhance_enabled=True, audio_enhance_mode="loudnorm"))
    home.show_tab("video")
    assert home.audio_enh_cb.isChecked() is True  # panel reflects the setting
    assert home.video_options.audio_enh_cb.isChecked() is True
    # uncheck "Enhance the audio track" in the embedded Advanced audio group
    home.video_options.audio_enh_cb.setChecked(False)
    assert home.collect()["audio_enhance_enabled"] is False
    # the Audio-tab panel is the source only while that tab is shown
    home.show_tab("audio")
    assert home.collect()["audio_enhance_enabled"] is True  # stale panel until reloaded
    home.load(Settings(audio_enhance_enabled=False))
    assert home.audio_enh_cb.isChecked() is False
    assert home.collect()["audio_enhance_enabled"] is False
    # and the other way: enabling on the Audio tab is visible on the Video tab after load
    home.audio_enh_cb.setChecked(True)
    home.load(Settings(**{**dataclasses.asdict(Settings()), "audio_enhance_enabled": True}))
    home.show_tab("video")
    assert home.video_options.audio_enh_cb.isChecked() is True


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
        # applying suggestions patches the shared settings + refreshes the Advanced page + Home panel
        win.on_home_settings_patch(win.home_page.suggestion_patch())
        assert win.settings.audio_enhance_enabled is True
        assert win.settings.audio_enhance_mode == "separate_sr_remix"
        assert win.settings_page.audio_enh_cb.isChecked() is True
        assert win.settings_page.audio_mode_combo.currentData() == "separate_sr_remix"
        assert win.home_page.audio_full_mode_combo.currentData() == "separate_sr_remix"

        # audio enhancement can be unchecked on the Video tab (not overwritten by the hidden panel)
        win.home_page.show_tab("video")
        assert win.home_page.video_options.audio_enh_cb.isChecked() is True
        win.home_page.video_options.audio_enh_cb.setChecked(False)
        assert win.settings.audio_enhance_enabled is False
        assert win.home_page.audio_enh_cb.isChecked() is False
        assert win.settings_page.audio_enh_cb.isChecked() is False
        win.home_page.video_options.audio_enh_cb.setChecked(True)
        assert win.settings.audio_enhance_enabled is True
        assert win.home_page.audio_enh_cb.isChecked() is True

        # a change in the embedded Video options patches settings + the Advanced page
        win.home_page.video_options.sr_cb.setChecked(True)
        assert win.settings.sr_enabled is True
        assert win.settings_page.sr_cb.isChecked() is True
        assert win.home_page.video_options.sr_cb.isChecked() is True
        # ... and the other way round
        win.settings_page.stereo_cb.setChecked(True)
        assert win.home_page.video_options.stereo_cb.isChecked() is True

        # the embedded image options drive the image fields
        win.home_page.show_tab("image")
        win.home_page.image_options.image_fmt_combo.setCurrentIndex(
            win.home_page.image_options.image_fmt_combo.findData("webp"))
        assert win.settings.image_output_format == "webp"
        assert win.settings_page.image_fmt_combo.currentData() == "webp"

        # a preset picked on the Home video tab applies + syncs both preset combos
        vcombo = win.home_page.video_options.preset_combo
        vcombo.setCurrentIndex(vcombo.findData("fast_preview"))
        assert win.settings.fi_enabled is False
        vcombo.setCurrentIndex(vcombo.findData("anime"))
        assert win.settings.sr_model == "shufflecugan_x2" and win.settings.fi_enabled is True
        assert win.settings_page.preset_combo.currentData() == "anime"
        assert win.settings_page.sr_combo.currentData() == "shufflecugan_x2"
        # a preset picked on the Advanced page drives the Home video panel too
        scombo = win.settings_page.preset_combo
        scombo.setCurrentIndex(scombo.findData("optimized"))
        assert win.settings.optimized_flow is True
        assert win.home_page.video_options.opt_flow_cb.isChecked() is True
        assert win.home_page.video_options.current_preset_key() == "optimized"

        # an image preset applies via the image tab preset combo (not in the video preset list)
        win.home_page.show_tab("image")
        icombo = win.home_page.image_options.preset_combo
        icombo.setCurrentIndex(icombo.findData("image_detail"))
        assert win.settings.sdxl_hires_enabled is True
        assert win.settings_page.sdxl_hires_cb.isChecked() is True

        # output extension by media kind (used by _start_next)
        from aive.ui.main_window import unique_output_path

        assert unique_output_path(str(mp3), "flac").endswith("tone_enhanced.flac")
        assert unique_output_path(str(png), "jpeg").endswith("pic_enhanced.jpeg")
    finally:
        win.close()
