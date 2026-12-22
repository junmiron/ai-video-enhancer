"""Home workspace: media tabs (Video / Audio / Image), drop zone, queue table,
template cards, Analyze & suggest, extras toggles and the first-run card.

Home is the one place to set up a job: pick a file, pick a template (preset), let
Analyze & suggest propose technical improvements, toggle the extras, hit Enhance.
All controls write the same :class:`aive.config.Settings` fields as the Advanced
(Settings) page — one source of truth.
"""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...stages.ingest import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS, media_kind
from ..presets import PRESETS, template_keys
from ..theme import ACCENT, DIM, ERR, OK, WARN

_KINDS = ("video", "audio", "image")
_KIND_LABELS = {"video": "Video", "audio": "Audio", "image": "Image / photo"}
_DROP_HINTS = {
    "video": ("Drop video here", "MP4 · MKV · MOV · AVI · WebM — or click Browse"),
    "audio": ("Drop audio here", "MP3 · WAV · FLAC · M4A · OGG · OPUS — or click Browse"),
    "image": ("Drop image here", "PNG · JPG · WebP · BMP · TIFF — or click Browse"),
}
_ALL_EXTS = sorted(VIDEO_EXTS | AUDIO_EXTS | IMAGE_EXTS)

_STATUS_COLORS = {
    "pending": DIM,
    "processing": ACCENT,
    "paused": WARN,
    "done": OK,
    "failed": ERR,
    "cancelled": DIM,
}

#: Audio enhancement modes offered on the Home audio extras row.
_AUDIO_MODES = (
    ("Denoise + 48 kHz", "denoise_upsample48k"),
    ("Denoise only", "denoise"),
    ("Upsample 48 kHz", "upsample48k"),
    ("Loudness (loudnorm)", "loudnorm"),
    ("AudioSR (stems)", "separate_sr_remix"),
    ("Overtone restore (48 kHz)", "overtone"),
)
#: Full audio mode list for the Audio tab (same values/labels as the Advanced page).
_AUDIO_FULL_MODES = (
    ("Denoise (RNNoise neural)", "denoise"),
    ("48 kHz bandwidth upsampling (soxr + air)", "upsample48k"),
    ("Denoise + 48 kHz", "denoise_upsample48k"),
    ("Loudness normalize (EBU R128, -16 LUFS)", "loudnorm"),
    ("Separate stems + AudioSR → remix (stereo, 48 kHz)", "separate_sr_remix"),
    ("Separate stems + AudioSR → multichannel (8ch 7.1, 48 kHz)", "separate_sr_multichannel"),
    ("Overtone — 48 kHz stereo bandwidth extension (codec restoration)", "overtone"),
)
_AUDIO_OUT_FORMATS = ("m4a", "flac", "wav", "mp3", "opus")
_IMAGE_OUT_FORMATS = ("png", "jpeg", "webp")


def is_video(path: str | os.PathLike) -> bool:
    return media_kind(path) == "video"


class DropZone(QFrame):
    """Dashed drop target; emits dropped file paths (video, audio or image files)."""

    files_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(96)

        lay = QVBoxLayout(self)
        self.title = QLabel("Drop video here")
        self.title.setObjectName("dzTitle")
        self.title.setProperty("role", "big")
        self.title.setAlignment(Qt.AlignCenter)
        self.sub = QLabel("MP4 · MKV · MOV — or click Browse")
        self.sub.setProperty("role", "dim")
        self.sub.setAlignment(Qt.AlignCenter)

        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(browse)
        row.addStretch(1)

        lay.addStretch(1)
        lay.addWidget(self.title)
        lay.addWidget(self.sub)
        lay.addLayout(row)
        lay.addStretch(1)
        self.set_kind("video")

    def set_kind(self, kind: str) -> None:
        title, sub = _DROP_HINTS.get(kind, _DROP_HINTS["video"])
        self.title.setText(title)
        self.sub.setText(sub)

    def _browse(self) -> None:
        patterns = " ".join(f"*{e}" for e in _ALL_EXTS)
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select media files", "", f"Media ({patterns});;All files (*)"
        )
        if paths:
            self.files_dropped.emit(paths)

    # -- drag & drop -----------------------------------------------------------

    def _urls(self, ev) -> list[str]:
        return [u.toLocalFile() for u in (ev.mimeData().urls() if ev.mimeData() else [])]

    def dragEnterEvent(self, ev) -> None:  # noqa: N802 - Qt naming
        if ev.mimeData().hasUrls():
            self.setProperty("active", "true")
            self.style().unpolish(self)
            self.style().polish(self)
            ev.acceptProposedAction()

    def dragLeaveEvent(self, ev) -> None:  # noqa: N802
        self.setProperty("active", "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, ev) -> None:  # noqa: N802
        self.setProperty("active", "false")
        self.style().unpolish(self)
        self.style().polish(self)
        paths = [p for p in self._urls(ev) if media_kind(p)]
        if paths:
            ev.acceptProposedAction()
            self.files_dropped.emit(paths)


class HomePage(QWidget):
    """Home workspace: media tabs, queue, templates, suggestions, extras."""

    files_requested = Signal(list)          # browse/drop -> main window adds to queue
    enhance_all_clicked = Signal()
    remove_selected_clicked = Signal()
    clear_finished_clicked = Signal()
    get_started_clicked = Signal()          # first-run: download default models
    make_sample_clicked = Signal()
    template_selected = Signal(str)         # template card clicked (preset key)
    analyze_requested = Signal(str)         # analyze this path
    suggestions_applied = Signal(dict)      # field updates from checked suggestions
    settings_patch = Signal(dict)           # extras / output-format controls changed

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._loading = False
        self._rows: list[dict] = []
        self._visible: list[dict] = []
        self._kind = "video"
        self._suggestions: list = []
        self._template_buttons: dict[str, QPushButton] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 10)
        lay.setSpacing(10)

        # Header: title + GPU badge.
        head = QHBoxLayout()
        title = QLabel("Home")
        title.setProperty("role", "big")
        head.addWidget(title)
        self.hw_label = QLabel("")
        self.hw_label.setProperty("role", "dim")
        head.addStretch(1)
        head.addWidget(self.hw_label)
        lay.addLayout(head)

        # Media tabs.
        self.tabs = QTabBar()
        for k in _KINDS:
            self.tabs.addTab(_KIND_LABELS[k])
        self.tabs.setDrawBase(False)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        lay.addWidget(self.tabs)

        # Drop zone + queue.
        self.drop_zone = DropZone()
        self.drop_zone.files_dropped.connect(self.files_requested.emit)
        lay.addWidget(self.drop_zone)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["File", "Source info", "Status"])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMaximumHeight(150)
        lay.addWidget(self.table)

        # Template cards (rebuilt per media tab; the Audio tab shows the full audio
        # options instead of templates).
        self.tpl_head = QLabel("Template — click to apply")
        self.tpl_head.setProperty("role", "dim")
        lay.addWidget(self.tpl_head)
        self.templates_wrap = QWidget()
        self.templates_grid = QGridLayout(self.templates_wrap)
        self.templates_grid.setContentsMargins(0, 0, 0, 0)
        self.templates_grid.setHorizontalSpacing(8)
        self.templates_grid.setVerticalSpacing(8)
        self._template_group = QButtonGroup(self)
        self._template_group.setExclusive(True)
        lay.addWidget(self.templates_wrap)

        # Analyze & suggest.
        an_row = QHBoxLayout()
        self.analyze_btn = QPushButton("Analyze & suggest")
        self.analyze_btn.setToolTip(
            "Read the file's technical facts (resolution, fps, bitrate, audio, sampled-frame noise) "
            "and your GPU, then propose improvements you can tick/untick."
        )
        self.analyze_btn.clicked.connect(self._on_analyze_clicked)
        self.analyze_status = QLabel("")
        self.analyze_status.setProperty("role", "dim")
        self.analyze_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.analyze_status.setMinimumWidth(40)
        self.apply_btn = QPushButton("Apply suggestions")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._on_apply_suggestions)
        an_row.addWidget(self.analyze_btn)
        an_row.addWidget(self.analyze_status, 1)
        an_row.addWidget(self.apply_btn)
        lay.addLayout(an_row)

        self.suggestions_box = QFrame()
        self._sug_lay = QVBoxLayout(self.suggestions_box)
        self._sug_lay.setContentsMargins(10, 8, 10, 8)
        self._sug_lay.setSpacing(4)
        self.suggestions_box.hide()
        sug_scroll = QScrollArea()
        sug_scroll.setWidgetResizable(True)
        sug_scroll.setFrameShape(QFrame.NoFrame)
        sug_scroll.setWidget(self.suggestions_box)
        sug_scroll.setMaximumHeight(190)
        self.sug_scroll = sug_scroll
        lay.addWidget(sug_scroll)
        self.sug_scroll.hide()

        # Extras (same fields as the Advanced page).
        self.extras_box = QWidget()
        ex = QGridLayout(self.extras_box)
        ex.setContentsMargins(0, 0, 0, 0)
        ex.setHorizontalSpacing(12)
        ex.setVerticalSpacing(4)
        self.face_cb = QCheckBox("Face restoration")
        self.face_temporal_cb = QCheckBox("temporal-stable")
        self.face_temporal_cb.setToolTip("Track faces across frames: pre-clean, anchor blend, temporal smooth.")
        self.audio_cb = QCheckBox("Audio improvements")
        self.audio_mode_combo = QComboBox()
        for label, mode in _AUDIO_MODES:
            self.audio_mode_combo.addItem(label, mode)
        self._compact_combo(self.audio_mode_combo, 12)
        self.widescreen_cb = QCheckBox("Widescreen")
        self.stereo_cb = QCheckBox("3D stereoscopy")
        self.depth_cb = QCheckBox("Depth map")
        ex.addWidget(self.face_cb, 0, 0)
        ex.addWidget(self.face_temporal_cb, 0, 1)
        ex.addWidget(self.audio_cb, 1, 0)
        ex.addWidget(self.audio_mode_combo, 1, 1)
        ex.addWidget(self.widescreen_cb, 2, 0)
        ex.addWidget(self.stereo_cb, 2, 1)
        ex.addWidget(self.depth_cb, 2, 2)
        ex.setColumnStretch(3, 1)
        lay.addWidget(self.extras_box)

        # Audio tab: the full audio options (same fields/labels as the Advanced page).
        self.audio_panel = QWidget()
        ap = QGridLayout(self.audio_panel)
        ap.setContentsMargins(0, 0, 0, 0)
        ap.setHorizontalSpacing(8)
        ap.setVerticalSpacing(6)
        a_hint = QLabel(
            "Audio files skip the video stages: only the audio enhancement below and the output "
            "format apply. Leave enhancement off to just convert the format."
        )
        a_hint.setProperty("role", "dim")
        a_hint.setWordWrap(True)
        a_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        a_hint.setMinimumWidth(40)
        ap.addWidget(a_hint, 0, 0, 1, 4)
        self.audio_enh_cb = QCheckBox("Enhance the audio")
        self.audio_enh_cb.setToolTip(
            "Denoise / 48 kHz upsampling / loudness normalisation (FFmpeg) or stem separation + "
            "AudioSR super-resolution (engine)."
        )
        ap.addWidget(self.audio_enh_cb, 1, 0, 1, 2)
        ap.addWidget(QLabel("Output:"), 1, 2)
        self.audio_fmt_combo = QComboBox()
        for f in _AUDIO_OUT_FORMATS:
            self.audio_fmt_combo.addItem(f, f)
        self.audio_fmt_combo.setToolTip("Output file format (m4a = AAC 256k, mp3 = 320k, wav = 24-bit, flac, opus).")
        self._compact_combo(self.audio_fmt_combo, 5)
        ap.addWidget(self.audio_fmt_combo, 1, 3)
        ap.addWidget(QLabel("Mode:"), 2, 0)
        self.audio_full_mode_combo = QComboBox()
        for label, mode in _AUDIO_FULL_MODES:
            self.audio_full_mode_combo.addItem(label, mode)
        self.audio_full_mode_combo.setToolTip(
            "The last two modes run Demucs/DeFormer stem separation then AudioSR (48 kHz super-resolution "
            "on every stem) in engines/venv_audio. remix sums the stems back to stereo; multichannel writes "
            "the stems as 4 channel pairs (7.1 order)."
        )
        self._compact_combo(self.audio_full_mode_combo, 22)
        ap.addWidget(self.audio_full_mode_combo, 2, 1, 1, 3)
        ap.addWidget(QLabel("Denoiser:"), 3, 0)
        self.audio_denoise_combo = QComboBox()
        self.audio_denoise_combo.addItem("RNNoise — gentle", "rnnoise_sh")
        self.audio_denoise_combo.addItem("RNNoise — stronger", "rnnoise_mp")
        self.audio_denoise_combo.addItem("FFmpeg afftdn (no model)", "afftdn")
        self._compact_combo(self.audio_denoise_combo, 12)
        ap.addWidget(self.audio_denoise_combo, 3, 1)
        ap.addWidget(QLabel("Separator:"), 3, 2)
        self.audio_separator_combo = QComboBox()
        self.audio_separator_combo.addItem("Demucs htdemucs (4 stems)", "demucs")
        self.audio_separator_combo.addItem("DeFormer-M (12 stems → 4 groups)", "deformer_m")
        self.audio_separator_combo.addItem("DeFormer-S (12 stems → 4 groups, fastest)", "deformer_s")
        self.audio_separator_combo.addItem("DeFormer paper (12 stems → 4 groups)", "deformer_paper")
        self.audio_separator_combo.addItem("DeFormer paper + adv (12 stems → 4 groups)", "deformer_paper_adv")
        self.audio_separator_combo.setToolTip(
            "Stem separator for the separate_sr_* modes. Demucs htdemucs: 4 stems (vocals, drums, bass, "
            "other). DeFormer (facebook/DeFormer, weights CC-BY-NC 4.0): 12 stems folded into the same 4 groups."
        )
        self._compact_combo(self.audio_separator_combo, 14)
        ap.addWidget(self.audio_separator_combo, 3, 3)
        ap.addWidget(QLabel("AudioSR model:"), 4, 0)
        self.audio_sr_model_combo = QComboBox()
        self.audio_sr_model_combo.addItem("basic — music / general (48 kHz)", "basic")
        self.audio_sr_model_combo.addItem("speech — voice only", "speech")
        self.audio_sr_model_combo.addItem("none — separate + 48 kHz resample only", "none")
        self._compact_combo(self.audio_sr_model_combo, 12)
        ap.addWidget(self.audio_sr_model_combo, 4, 1)
        ap.addWidget(QLabel("Steps:"), 4, 2)
        self.audio_sr_steps_combo = QComboBox()
        for _st in (25, 50, 100, 200):
            self.audio_sr_steps_combo.addItem(str(_st), _st)
        self.audio_sr_steps_combo.setToolTip("AudioSR DDIM steps (more = slower, slightly better).")
        self._compact_combo(self.audio_sr_steps_combo, 5)
        ap.addWidget(self.audio_sr_steps_combo, 4, 3)
        ap.addWidget(QLabel("Overtone:"), 5, 0)
        self.audio_overtone_variant_combo = QComboBox()
        self.audio_overtone_variant_combo.addItem("base — 30.8M, best quality", "base")
        self.audio_overtone_variant_combo.addItem("small — 18.7M, faster", "small")
        self.audio_overtone_variant_combo.setToolTip(
            "Overtone checkpoint for the 'overtone' mode: restores compressed or band-limited stereo audio "
            "to 48 kHz in 2 flow-matching steps (mrfakename/overtone, Apache-2.0; experimental release)."
        )
        self._compact_combo(self.audio_overtone_variant_combo, 12)
        ap.addWidget(self.audio_overtone_variant_combo, 5, 1)
        ap.addWidget(QLabel("Steps:"), 5, 2)
        self.audio_overtone_steps_combo = QComboBox()
        for _st in (1, 2, 4, 8):
            self.audio_overtone_steps_combo.addItem(str(_st), _st)
        self.audio_overtone_steps_combo.setToolTip("Overtone flow-matching steps (2 = the model's default).")
        self._compact_combo(self.audio_overtone_steps_combo, 5)
        ap.addWidget(self.audio_overtone_steps_combo, 5, 3)
        ap.setColumnStretch(1, 1)
        ap.setColumnStretch(3, 1)
        lay.addWidget(self.audio_panel)

        self.image_opts = QWidget()
        io = QHBoxLayout(self.image_opts)
        io.setContentsMargins(0, 0, 0, 0)
        io.addWidget(QLabel("Image output:"))
        self.image_fmt_combo = QComboBox()
        for f in _IMAGE_OUT_FORMATS:
            self.image_fmt_combo.addItem(f, f)
        io.addWidget(self.image_fmt_combo)
        io.addWidget(QLabel("Quality:"))
        self.image_quality_spin = QDoubleSpinBox()
        self.image_quality_spin.setRange(1, 100)
        self.image_quality_spin.setDecimals(0)
        self.image_quality_spin.setSingleStep(1)
        self.image_quality_spin.setValue(95)
        io.addWidget(self.image_quality_spin)
        io.addStretch(1)
        lay.addWidget(self.image_opts)

        # Action row.
        btns = QHBoxLayout()
        self.enhance_btn = QPushButton("Enhance all")
        self.enhance_btn.setProperty("accent", "true")
        self.enhance_btn.clicked.connect(self.enhance_all_clicked.emit)
        remove_btn = QPushButton("Remove selected")
        remove_btn.clicked.connect(self.remove_selected_clicked.emit)
        clear_btn = QPushButton("Clear finished")
        clear_btn.clicked.connect(self.clear_finished_clicked.emit)
        btns.addWidget(self.enhance_btn)
        btns.addStretch(1)
        btns.addWidget(remove_btn)
        btns.addWidget(clear_btn)
        lay.addLayout(btns)

        # First-run card (hidden until the main window decides it is needed).
        self.first_run = QFrame()
        fr_lay = QVBoxLayout(self.first_run)
        fr_title = QLabel("Welcome — get your models ready")
        fr_title.setProperty("role", "big")
        fr_text = QLabel(
            "The default models for the current template will be downloaded once (cached afterwards). "
            "TensorRT engines build automatically at first use of each model."
        )
        fr_text.setWordWrap(True)
        fr_text.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        fr_text.setMinimumWidth(40)
        self.download_bar = QProgressBar()
        self.download_bar.setRange(0, 100)
        self.download_bar.setValue(0)
        get_btn = QPushButton("Download default models")
        get_btn.setProperty("accent", "true")
        get_btn.clicked.connect(self.get_started_clicked.emit)
        sample_btn = QPushButton("Generate a sample clip (3 s test run)")
        sample_btn.clicked.connect(self.make_sample_clicked.emit)
        fr_row = QHBoxLayout()
        fr_row.addWidget(get_btn)
        fr_row.addStretch(1)
        fr_row.addWidget(sample_btn)
        fr_lay.addWidget(fr_title)
        fr_lay.addWidget(fr_text)
        fr_lay.addWidget(self.download_bar)
        fr_lay.addLayout(fr_row)
        self.first_run.hide()
        lay.addWidget(self.first_run)

        # Wiring for the controls (never while loading settings).
        for cb in (self.face_cb, self.face_temporal_cb, self.audio_cb, self.widescreen_cb,
                   self.stereo_cb, self.depth_cb):
            cb.toggled.connect(self._on_extra_toggled)
        self.audio_mode_combo.currentIndexChanged.connect(self._on_extra_toggled)
        self.image_fmt_combo.currentIndexChanged.connect(self._on_extra_toggled)
        self.image_quality_spin.valueChanged.connect(self._on_extra_toggled)
        self.audio_enh_cb.toggled.connect(self._on_audio_panel_changed)
        for _cb in (self.audio_full_mode_combo, self.audio_denoise_combo, self.audio_separator_combo,
                    self.audio_sr_model_combo, self.audio_sr_steps_combo, self.audio_fmt_combo,
                    self.audio_overtone_variant_combo, self.audio_overtone_steps_combo):
            _cb.currentIndexChanged.connect(self._on_audio_panel_changed)

        self._on_tab_changed(0)

    # -- media tabs --------------------------------------------------------------

    def current_kind(self) -> str:
        return self._kind

    def show_tab(self, kind: str) -> None:
        if kind in _KINDS:
            idx = _KINDS.index(kind)
            if self.tabs.currentIndex() != idx:
                self.tabs.setCurrentIndex(idx)

    def _on_tab_changed(self, index: int) -> None:
        kind = _KINDS[index] if 0 <= index < len(_KINDS) else "video"
        self._kind = kind
        self.drop_zone.set_kind(kind)
        self._rebuild_templates()
        show_templates = kind != "audio"
        self.tpl_head.setVisible(show_templates)
        self.templates_wrap.setVisible(show_templates)
        self.extras_box.setVisible(kind == "video")
        self.audio_panel.setVisible(kind == "audio")
        self.image_opts.setVisible(kind == "image")
        self._clear_suggestions()
        self._apply_filter()

    def _rebuild_templates(self) -> None:
        for b in list(self._template_buttons.values()):
            self._template_group.removeButton(b)
            b.setParent(None)
            b.deleteLater()
        self._template_buttons.clear()
        while self.templates_grid.count():
            it = self.templates_grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        # The Audio tab shows the full audio options instead of template cards.
        keys = template_keys(self._kind) if self._kind != "audio" else []
        cols = 3 if len(keys) > 3 else max(len(keys), 1)
        for i, key in enumerate(keys):
            p = PRESETS[key]
            # A card = short checkable button (title) + wrapped dim description. The
            # description never drives the width (Ignored size policy), so long preset
            # texts cannot widen the window past the screen.
            card = QFrame()
            cl = QVBoxLayout(card)
            cl.setContentsMargins(0, 0, 0, 4)
            cl.setSpacing(2)
            btn = QPushButton(p["label"])
            btn.setCheckable(True)
            btn.setToolTip(p["description"])
            btn.setStyleSheet("text-align: left; padding: 6px 10px; font-weight: 600;")
            # The card's title must not drive the page width either (long labels would).
            btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            btn.setMinimumWidth(60)
            btn.clicked.connect(lambda _checked=False, k=key: self.template_selected.emit(k))
            desc = QLabel(p["description"])
            desc.setProperty("role", "dim")
            desc.setWordWrap(True)
            desc.setContentsMargins(10, 0, 10, 0)
            desc.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            desc.setMinimumWidth(40)
            cl.addWidget(btn)
            cl.addWidget(desc)
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            self._template_group.addButton(btn)
            self.templates_grid.addWidget(card, i // cols, i % cols)
            self._template_buttons[key] = btn
        for c in range(3):
            self.templates_grid.setColumnStretch(c, 1 if c < cols else 0)

    def set_active_template(self, key: str) -> None:
        btn = self._template_buttons.get(key)
        if btn is not None:
            btn.setChecked(True)

    # -- settings sync -----------------------------------------------------------

    def load(self, settings) -> None:
        """Reflect the shared Settings object in the Home controls (no signals emitted)."""
        self._loading = True
        try:
            self.face_cb.setChecked(bool(getattr(settings, "face_enabled", False)))
            self.face_temporal_cb.setChecked(bool(getattr(settings, "face_temporal_flow", False)))
            audio_on = bool(getattr(settings, "audio_enhance_enabled", False))
            self.audio_cb.setChecked(audio_on)
            self.audio_enh_cb.setChecked(audio_on)
            mode = str(getattr(settings, "audio_enhance_mode", "denoise_upsample48k") or "")
            for combo in (self.audio_mode_combo, self.audio_full_mode_combo):
                idx = combo.findData(mode)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            self._set_combo_data(self.audio_denoise_combo, getattr(settings, "audio_denoise", "rnnoise_sh"))
            self._set_combo_data(self.audio_separator_combo, getattr(settings, "audio_separator", "demucs"))
            self._set_combo_data(self.audio_sr_model_combo, getattr(settings, "audio_sr_model", "basic"))
            self._set_combo_data(self.audio_sr_steps_combo, int(getattr(settings, "audio_sr_steps", 50) or 50))
            self._set_combo_data(self.audio_overtone_variant_combo, getattr(settings, "audio_overtone_variant", "base"))
            self._set_combo_data(self.audio_overtone_steps_combo, int(getattr(settings, "audio_overtone_steps", 2) or 2))
            self.widescreen_cb.setChecked(bool(getattr(settings, "widescreen_enabled", False)))
            self.stereo_cb.setChecked(bool(getattr(settings, "stereo_enabled", False)))
            self.depth_cb.setChecked(bool(getattr(settings, "depth_enabled", False)))
            af = str(getattr(settings, "audio_output_format", "m4a") or "m4a")
            i = self.audio_fmt_combo.findData(af)
            if i >= 0:
                self.audio_fmt_combo.setCurrentIndex(i)
            imf = str(getattr(settings, "image_output_format", "png") or "png")
            i = self.image_fmt_combo.findData(imf)
            if i >= 0:
                self.image_fmt_combo.setCurrentIndex(i)
            self.image_quality_spin.setValue(float(getattr(settings, "image_quality", 95) or 95))
        finally:
            self._loading = False
        self._sync_face_controls()
        self._sync_audio_panel_state()

    @staticmethod
    def _compact_combo(combo: QComboBox, chars: int) -> None:
        """Size the combo by a short content length so long item labels never widen the page."""
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(chars)
        combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    @staticmethod
    def _set_combo_data(combo: QComboBox, value) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def collect(self) -> dict:
        """The settings fields the Home controls own."""
        return {
            "face_enabled": bool(self.face_cb.isChecked()),
            "face_temporal_flow": bool(self.face_temporal_cb.isChecked()),
            "audio_enhance_enabled": bool(self.audio_enh_cb.isChecked()),
            "audio_enhance_mode": str(self.audio_full_mode_combo.currentData() or "denoise_upsample48k"),
            "audio_denoise": str(self.audio_denoise_combo.currentData() or "rnnoise_sh"),
            "audio_separator": str(self.audio_separator_combo.currentData() or "demucs"),
            "audio_sr_model": str(self.audio_sr_model_combo.currentData() or "basic"),
            "audio_sr_steps": int(self.audio_sr_steps_combo.currentData() or 50),
            "audio_overtone_variant": str(self.audio_overtone_variant_combo.currentData() or "base"),
            "audio_overtone_steps": int(self.audio_overtone_steps_combo.currentData() or 2),
            "widescreen_enabled": bool(self.widescreen_cb.isChecked()),
            "stereo_enabled": bool(self.stereo_cb.isChecked()),
            "depth_enabled": bool(self.depth_cb.isChecked()),
            "audio_output_format": str(self.audio_fmt_combo.currentData() or "m4a"),
            "image_output_format": str(self.image_fmt_combo.currentData() or "png"),
            "image_quality": int(self.image_quality_spin.value()),
        }

    def _sync_face_controls(self) -> None:
        on = self.face_cb.isChecked()
        self.face_temporal_cb.setEnabled(on)
        self.audio_mode_combo.setEnabled(self.audio_cb.isChecked())

    def _sync_audio_panel_state(self) -> None:
        """Gate the Audio-tab controls by the enable checkbox and the chosen mode."""
        on = self.audio_enh_cb.isChecked()
        mode = str(self.audio_full_mode_combo.currentData() or "")
        self.audio_full_mode_combo.setEnabled(on)
        self.audio_denoise_combo.setEnabled(on and "denoise" in mode)
        sep = on and mode.startswith("separate_sr")
        self.audio_separator_combo.setEnabled(sep)
        self.audio_sr_model_combo.setEnabled(sep)
        self.audio_sr_steps_combo.setEnabled(sep)
        ovt = on and mode == "overtone"
        self.audio_overtone_variant_combo.setEnabled(ovt)
        self.audio_overtone_steps_combo.setEnabled(ovt)

    def _on_extra_toggled(self, *_args) -> None:
        if self._loading:
            return
        # Video-extras audio controls mirror into the Audio-tab panel (one settings source).
        self._loading = True
        try:
            self.audio_enh_cb.setChecked(self.audio_cb.isChecked())
            idx = self.audio_full_mode_combo.findData(self.audio_mode_combo.currentData())
            if idx >= 0:
                self.audio_full_mode_combo.setCurrentIndex(idx)
        finally:
            self._loading = False
        self._sync_face_controls()
        self._sync_audio_panel_state()
        self.settings_patch.emit(self.collect())

    def _on_audio_panel_changed(self, *_args) -> None:
        if self._loading:
            return
        # The Audio-tab panel is authoritative for the audio fields; mirror to the video extras.
        self._loading = True
        try:
            self.audio_cb.setChecked(self.audio_enh_cb.isChecked())
            idx = self.audio_mode_combo.findData(self.audio_full_mode_combo.currentData())
            if idx >= 0:
                self.audio_mode_combo.setCurrentIndex(idx)
        finally:
            self._loading = False
        self._sync_audio_panel_state()
        self.settings_patch.emit(self.collect())

    # -- suggestions -------------------------------------------------------------

    def _on_analyze_clicked(self) -> None:
        path = self.current_file_path()
        if not path:
            self.analyze_status.setText("Add a file to the queue first.")
            return
        self.analyze_status.setText(f"Analyzing {Path(path).name}…")
        self.analyze_requested.emit(path)

    def set_suggestions(self, suggestions: list, facts_text: str = "") -> None:
        self._clear_suggestions()
        self._suggestions = list(suggestions)
        if facts_text:
            self.analyze_status.setText(facts_text)
        if not self._suggestions:
            self.analyze_status.setText(facts_text or "No suggestions — the current settings look fine.")
            return
        for s in self._suggestions:
            cb = QCheckBox(s.title)
            cb.setChecked(bool(s.checked))
            cb.toggled.connect(self._on_suggestion_toggled)
            cb.setToolTip(s.detail)
            det = QLabel(s.detail)
            det.setProperty("role", "dim")
            det.setWordWrap(True)
            det.setContentsMargins(24, 0, 0, 0)
            det.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            det.setMinimumWidth(40)
            cb.setProperty("sug_key", s.key)
            self._sug_lay.addWidget(cb)
            self._sug_lay.addWidget(det)
        self.suggestions_box.adjustSize()
        self.sug_scroll.show()
        self._on_suggestion_toggled()

    def _clear_suggestions(self) -> None:
        self._suggestions = []
        while self._sug_lay.count():
            it = self._sug_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        self.sug_scroll.hide()
        self.apply_btn.setEnabled(False)

    def _suggestion_checks(self) -> list:
        out = []
        for i in range(self._sug_lay.count()):
            w = self._sug_lay.itemAt(i).widget()
            if isinstance(w, QCheckBox):
                out.append(w)
        return out

    def _on_suggestion_toggled(self, *_args) -> None:
        self.apply_btn.setEnabled(any(cb.isChecked() for cb in self._suggestion_checks()))

    def _on_apply_suggestions(self) -> None:
        patch: dict = {}
        checked = {cb.property("sug_key") for cb in self._suggestion_checks() if cb.isChecked()}
        for s in self._suggestions:
            if s.key in checked:
                patch.update(s.fields)
        if patch:
            self.suggestions_applied.emit(patch)
            self.analyze_status.setText("Suggestions applied.")
            self._clear_suggestions()

    def suggestion_patch(self) -> dict:
        """Field updates of the checked suggestions (for tests / programmatic apply)."""
        patch: dict = {}
        checked = {cb.property("sug_key") for cb in self._suggestion_checks() if cb.isChecked()}
        for s in self._suggestions:
            if s.key in checked:
                patch.update(s.fields)
        return patch

    # -- queue -------------------------------------------------------------------

    def set_hardware(self, text: str) -> None:
        self.hw_label.setText(text)

    def set_queue(self, rows: list[dict]) -> None:
        """rows: [{path, kind, status, detail, info_text}] in queue order."""
        self._rows = list(rows)
        self._apply_filter()

    def _apply_filter(self) -> None:
        rows = [q for q in self._rows if (q.get("kind") or media_kind(q.get("path", ""))) == self._kind]
        self._visible = rows
        self.table.setRowCount(len(rows))
        for r, q in enumerate(rows):
            name_item = QTableWidgetItem(Path(q["path"]).name)
            info_item = QTableWidgetItem(q.get("info_text", ""))
            status_item = QTableWidgetItem(f"{q['status'].capitalize()} — {q.get('detail', '')}")
            color = _STATUS_COLORS.get(q["status"], DIM)
            for it in (name_item, info_item, status_item):
                it.setForeground(QColor(color if it is not name_item else "#e9eaef"))
            self.table.setItem(r, 0, name_item)
            self.table.setItem(r, 1, info_item)
            self.table.setItem(r, 2, status_item)

    def selected_paths(self) -> list[str]:
        model = self.table.selectionModel()
        rows = {ix.row() for ix in (model.selectedRows() if model else [])}
        out = []
        for r in sorted(rows):
            if 0 <= r < len(self._visible):
                out.append(self._visible[r]["path"])
        return out

    def current_file_path(self) -> str | None:
        """Selected row, else the first row in the current tab, else None."""
        sel = self.selected_paths()
        if sel:
            return sel[0]
        if self._visible:
            return self._visible[0]["path"]
        return None

    def set_first_run(self, visible: bool) -> None:
        self.first_run.setVisible(visible)

    def set_download_progress(self, model: str | None, frac: float | None) -> None:
        if model is None or frac is None:
            self.download_bar.setFormat("Preparing…")
            return
        pct = int(frac * 100)
        self.download_bar.setValue(pct)
        self.download_bar.setFormat(f"Downloading {model} — {pct}%")
