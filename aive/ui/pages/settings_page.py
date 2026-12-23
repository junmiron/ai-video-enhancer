"""Settings page (design.md §7.2).

Presets drive all defaults; every field stays overridable. The page is a plain
dict <-> widgets bridge: ``load(Settings)`` populates the controls,
``collect()`` returns a dict of Settings fields. Model lists come straight from
the registry manifest (pure JSON — no worker round-trip needed); cached-weight
badges refresh when the worker reports download results.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ... import __version__ as APP_VERSION
from ...config import APP_DISPLAY
from ...models.registry import list_models
from ...stages.qwen_edit import (
    QWEN_ANGLES_AZIMUTHS,
    QWEN_ANGLES_DISTANCES,
    QWEN_ANGLES_ELEVATIONS,
    qwen_angles_prompt,
)
from ...update import UpdateResult, check_for_updates
from ..estimates import estimate_output_bytes, human_bytes
from ..presets import PRESETS, PRESET_ORDER
from ..theme import DIM

# (settings field suffix, display label) — order matches design.md §7.2 sliders.
ARTIFACTS: list[tuple[str, str]] = [
    ("flicker", "Flicker"),
    ("ghosting", "Ghosting"),
    ("banding", "Banding"),
    ("halo", "Halo / ringing"),
    ("lineart", "Line-art"),
    ("color_drift", "Color drift"),
    ("regression", "Regression frame"),
]

RIFE_QUALITY = {"Lite": "rife_425_lite", "Balanced": "rife_425", "Heavy": "rife_425_heavy"}
_RIFE_NAMES = set(RIFE_QUALITY.values())

# -- option group titles -----------------------------------------------------------------
# The same page is embedded in the Home workspace (video / image tabs): the group boxes are
# tracked by title so a host can show only the groups a media kind uses.
GROUP_UPSCALE = "Upscale"
GROUP_SDXL = "SDXL HiRes Fix (tiled img2img detail pass)"
GROUP_TEMPORAL = "Temporal stability (optimized end-to-end flow)"
GROUP_INTERP = "Frame interpolation"
GROUP_ARTIFACTS = "Artifact detection & repair"
GROUP_WIDESCREEN = "Widescreen expansion (4:3 to 16:9 / 21:9)"
GROUP_FACE = "Face restoration & enhancement"
GROUP_DEPTH = "Depth map & 2D-to-3D Stereoscopy"
GROUP_OUTPUT = "Output"
GROUP_IMAGE_OUTPUT = "Image output"
GROUP_IDEOGRAM = "AI image edit (Ideogram 4.6 / Qwen-Image-Edit 2511)"
GROUP_LTX = "LTX-2.5 video upscale"
GROUP_AUDIO = "Audio enhancement (denoise / 48 kHz / loudness / Demucs + AudioSR)"
GROUP_ADVANCED = "Advanced"
GROUP_BACKEND = "Hardware Acceleration & Inference Backend"
GROUP_ABOUT = "About"
#: groups that apply to single images (the image pipeline runs widescreen -> upscale
#: (+ SDXL HiRes Fix) -> face -> QA, then writes the image format/quality)
IMAGE_GROUPS = (
    GROUP_UPSCALE, GROUP_SDXL, GROUP_ARTIFACTS, GROUP_WIDESCREEN, GROUP_FACE, GROUP_IDEOGRAM,
    GROUP_IMAGE_OUTPUT,
)


#: default Steps per AI image edit model (the Model combo moves the Steps spin between these)
_AI_EDIT_STEP_DEFAULTS = {"ideogram": 12, "qwen": 40, "qwen_angles": 40}


def audio_mode_gates(mode: str) -> dict[str, bool]:
    """Which audio option sets a mode uses (shared by the Advanced page and the Home Audio tab)."""
    m = str(mode or "")
    return {
        "denoise": "denoise" in m,
        "separate": m.startswith("separate_sr"),
        "overtone": m == "overtone",
    }


def _group(title: str) -> tuple[QGroupBox, QVBoxLayout]:
    g = QGroupBox(title)
    lay = QVBoxLayout(g)
    return g, lay


def _tight(combo: QComboBox, chars: int) -> QComboBox:
    """Size a combo with long item labels by a short content length so the page stays narrow.

    Qt sizes a QComboBox by its widest item label; a 70-character mode label made the whole
    options page ~1700 px wide (horizontal scrolling on the Home workspace and Advanced page).
    The combo still grows with the layout (Expanding) and shows the full label in its popup.
    """
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(chars)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return combo


class _UpdateChecker(QThread):
    """Runs the update check off the GUI thread (M7 B). Emits an UpdateResult."""

    done = Signal(object)  # aive.update.UpdateResult

    def run(self) -> None:
        try:
            self.done.emit(check_for_updates(APP_VERSION))
        except Exception as exc:  # defensive — never crash the GUI thread
            self.done.emit(
                UpdateResult("error", f"Unexpected error while checking for updates ({type(exc).__name__}).")
            )


class SettingsPage(QWidget):
    settings_changed = Signal()   # any control changed (main window collects + saves)
    preset_changed = Signal(str)  # preset combo picked a different key
    models_requested = Signal()   # "Download / manage models…" button

    def __init__(self, parent: QWidget | None = None, *, scroll: bool = True,
                 preset_keys: list[str] | None = None, groups: tuple[str, ...] | None = None):
        """Options page.

        ``scroll=False`` embeds the page body without its own scroll area (the Home
        workspace scrolls it).  ``preset_keys`` limits the preset combo (None = the
        video ``PRESET_ORDER``; ``[]`` hides the preset row).  ``groups`` keeps only the
        named group boxes visible (None = all).
        """
        super().__init__(parent)
        self._loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll_area: QScrollArea | None = None
        if scroll:
            scroll_area = QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_area.setFrameShape(QScrollArea.NoFrame)
        body = QWidget()
        self._body = body
        lay = QVBoxLayout(body)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(10)

        # -- Preset -----------------------------------------------------------
        preset_row = QHBoxLayout()
        self._preset_label = QLabel("Preset:")
        self.preset_combo = QComboBox()
        for key in (PRESET_ORDER if preset_keys is None else preset_keys):
            self.preset_combo.addItem(PRESETS[key]["label"], key)
        self.preset_desc = QLabel("")
        self.preset_desc.setProperty("role", "dim")
        self.preset_desc.setWordWrap(True)
        preset_row.addWidget(self._preset_label)
        preset_row.addStretch(1)
        preset_row.addWidget(self.preset_combo, 0)
        lay.addLayout(preset_row)
        lay.addWidget(self.preset_desc)
        _show_preset = self.preset_combo.count() > 0
        for _w in (self._preset_label, self.preset_combo, self.preset_desc):
            _w.setVisible(_show_preset)

        # -- Upscale ----------------------------------------------------------
        g, gl = _group(GROUP_UPSCALE)
        self.sr_cb = QCheckBox("Enable AI upscaling")
        self.sr_combo = _tight(QComboBox(), 16)
        self.scale_combo = QComboBox()
        for s in (1, 2, 3, 4):
            self.scale_combo.addItem("1× (detail only)" if s == 1 else f"{s}×", s)
        row1 = QHBoxLayout()
        row1.addWidget(self.sr_cb)
        row1.addStretch(1)
        gl.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Pass 1 Model:"))
        row2.addWidget(self.sr_combo, 1)
        row2.addWidget(QLabel("Scale:"))
        row2.addWidget(self.scale_combo)
        gl.addLayout(row2)

        # Multi-pass stage (e.g. Pass 1: Real-ESRGAN, Pass 2: SeedVR)
        self.sr_pass2_cb = QCheckBox("Enable second pass (Multi-Pass Staging)")
        gl.addWidget(self.sr_pass2_cb)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Pass 2 Model:"))
        self.sr_pass2_combo = _tight(QComboBox(), 16)
        row3.addWidget(self.sr_pass2_combo, 1)
        row3.addWidget(QLabel("Scale:"))
        self.scale_pass2_combo = QComboBox()
        for s in (1, 2, 3, 4):
            self.scale_pass2_combo.addItem("1× (detail only)" if s == 1 else f"{s}×", s)
        row3.addWidget(self.scale_pass2_combo)
        gl.addLayout(row3)
        lay.addWidget(g)

        # -- LTX-2.5 video upscale (Refine Details IC-LoRA) ----------------------
        g, gl = _group(GROUP_LTX)
        ltx_r0 = QHBoxLayout()
        self.ltx_cb = QCheckBox("Enable LTX-2.5 video upscale pass")
        self.ltx_cb.setToolTip(
            "Adds the LTX-2.5 model 'ltx25_x2' as an upscale pass: it runs after the AI-upscale passes, or alone "
            "when 'Enable AI upscaling' is off. Same as selecting 'LTX-2.5 x2' as Pass 1 Model — either way the "
            "options below (Mode, Gentle, Style prompt, Window, Tiles) apply to that pass."
        )
        ltx_r0.addWidget(self.ltx_cb)
        ltx_r0.addWidget(QLabel("Scale:"))
        self.ltx_scale_combo = QComboBox()
        self.ltx_scale_combo.addItem("1× (detail only)", 1)
        self.ltx_scale_combo.addItem("2×", 2)
        self.ltx_scale_combo.setToolTip(
            "1× keeps the resolution (refined at 2x, then Lanczos-resized back = pure detail pass); 2× upscales."
        )
        ltx_r0.addWidget(self.ltx_scale_combo)
        ltx_r0.addStretch(1)
        gl.addLayout(ltx_r0)

        ltx_r1 = QHBoxLayout()
        self.ltx_mode_lbl = QLabel("Mode:")
        ltx_r1.addWidget(self.ltx_mode_lbl)
        self.ltx_mode_combo = _tight(QComboBox(), 20)
        self.ltx_mode_combo.addItem("Refine details (recommended)", "refine")
        self.ltx_mode_combo.addItem("Pixel upscaler (creative)", "pixel")
        self.ltx_mode_combo.setToolTip(
            "For the LTX-2.5 upscale model 'ltx25_x2' (video only).\n"
            "Refine details = the Refine Details IC-LoRA: the source is Lanczos-resized, then fine "
            "texture / edges / grain are rebuilt in overlapping 1024x576 tiles fused at every step — "
            "framing, exposure and colour stay.\n"
            "Pixel upscaler = the Pixel Spatial Upscaler IC-LoRA: a creative re-render that invents "
            "detail (hallucinates objects, faces, text); artistic use only."
        )
        ltx_r1.addWidget(self.ltx_mode_combo, 1)
        self.ltx_gentle_cb = QCheckBox("Gentle (3 steps, from the source)")
        self.ltx_gentle_cb.setChecked(True)
        self.ltx_gentle_cb.setToolTip(
            "Refine details only: start from the Lanczos source latents and run 3 steps — the result stays "
            "closest to the source. Untick to rebuild detail from noise in 8 steps (the official ComfyUI graph)."
        )
        ltx_r1.addWidget(self.ltx_gentle_cb)
        ltx_r1.addStretch(1)
        gl.addLayout(ltx_r1)

        ltx_r2 = QHBoxLayout()
        self.ltx_prompt_lbl = QLabel("Style prompt:")
        ltx_r2.addWidget(self.ltx_prompt_lbl)
        self.ltx_prompt_edit = QLineEdit()
        self.ltx_prompt_edit.setPlaceholderText(
            "look only: sharpness, texture, grain, light — never name objects; empty = WanGP default"
        )
        self.ltx_prompt_edit.setToolTip(
            "Describe rendering only (sharpness, texture, film grain, light). Every tile receives the whole "
            "prompt, so naming objects can paint them into unrelated parts of the frame. Empty = WanGP's "
            "default style prompt."
        )
        ltx_r2.addWidget(self.ltx_prompt_edit, 1)
        gl.addLayout(ltx_r2)

        ltx_r3 = QHBoxLayout()
        self.ltx_window_lbl = QLabel("Window (frames):")
        ltx_r3.addWidget(self.ltx_window_lbl)
        self.ltx_window_spin = QSpinBox()
        self.ltx_window_spin.setRange(49, 121)
        self.ltx_window_spin.setSingleStep(8)
        self.ltx_window_spin.setValue(97)
        self.ltx_window_spin.setToolTip(
            "Refiner temporal window in frames (49..121, step 8; 97 matches the Refine Details training clips)."
        )
        ltx_r3.addWidget(self.ltx_window_spin)
        self.ltx_tiles_lbl = QLabel("Tiles per call:")
        ltx_r3.addWidget(self.ltx_tiles_lbl)
        self.ltx_tiles_spin = QSpinBox()
        self.ltx_tiles_spin.setRange(0, 16)
        self.ltx_tiles_spin.setValue(0)
        self.ltx_tiles_spin.setToolTip(
            "Tiles per model call: 0 = auto (up to a quarter of free VRAM, max 2 GB); lower caps VRAM, "
            "the result is identical, only speed changes."
        )
        ltx_r3.addWidget(self.ltx_tiles_spin)
        ltx_r3.addStretch(1)
        gl.addLayout(ltx_r3)
        lay.addWidget(g)

        # -- SDXL HiRes Fix (tiled img2img detail pass) ------------------------
        g, gl = _group(GROUP_SDXL)
        sdxl_r0 = QHBoxLayout()
        self.sdxl_hires_cb = QCheckBox("Enable SDXL HiRes Fix detail pass")
        self.sdxl_hires_cb.setToolTip(
            "Runs after the upscale passes, or alone when AI upscaling is off. Adds the SDXL HiRes Fix as an "
            "extra pass; the pass is also selectable directly as a model in the Pass 1 / Pass 2 combos."
        )
        sdxl_r0.addWidget(self.sdxl_hires_cb)
        sdxl_r0.addWidget(QLabel("Scale:"))
        self.sdxl_hires_scale_combo = QComboBox()
        self.sdxl_hires_scale_combo.addItem("1× (detail only)", 1)
        for s in (2, 3, 4):
            self.sdxl_hires_scale_combo.addItem(f"{s}×", s)
        self.sdxl_hires_scale_combo.setToolTip(
            "1× keeps the resolution (pure detail pass); 2×/3×/4× also upscale (Lanczos, then tiled img2img)"
        )
        sdxl_r0.addWidget(self.sdxl_hires_scale_combo)
        sdxl_r0.addStretch(1)
        gl.addLayout(sdxl_r0)

        sdxl_r1 = QHBoxLayout()
        sdxl_r1.addWidget(QLabel("Prompt:"))
        self.sdxl_prompt_edit = QLineEdit()
        self.sdxl_prompt_edit.setPlaceholderText(
            "Optional: describe the detail/texture wanted (empty -> 'high detail, crisp texture, sharp focus, "
            "natural lighting, photographic')"
        )
        sdxl_r1.addWidget(self.sdxl_prompt_edit, 1)
        gl.addLayout(sdxl_r1)

        sdxl_r2 = QHBoxLayout()
        sdxl_r2.addWidget(QLabel("Negative:"))
        self.sdxl_negative_edit = QLineEdit()
        self.sdxl_negative_edit.setPlaceholderText(
            "Optional: unwanted content (empty -> 'blurry, low quality, jpeg artifacts, oversharpened, painting, illustration')"
        )
        sdxl_r2.addWidget(self.sdxl_negative_edit, 1)
        gl.addLayout(sdxl_r2)

        sdxl_r3 = QHBoxLayout()
        sdxl_r3.addWidget(QLabel("Denoise:"))
        self.sdxl_denoise_spin = QDoubleSpinBox()
        self.sdxl_denoise_spin.setRange(0.05, 0.60)
        self.sdxl_denoise_spin.setSingleStep(0.05)
        self.sdxl_denoise_spin.setDecimals(2)
        self.sdxl_denoise_spin.setValue(0.30)
        self.sdxl_denoise_spin.setToolTip(
            "img2img strength: 0.2-0.35 adds crisp texture while keeping composition; higher values change content"
        )
        sdxl_r3.addWidget(self.sdxl_denoise_spin)
        sdxl_r3.addWidget(QLabel("Steps:"))
        self.sdxl_steps_spin = QSpinBox()
        self.sdxl_steps_spin.setRange(4, 60)
        self.sdxl_steps_spin.setValue(25)
        self.sdxl_steps_spin.setToolTip("Total img2img steps; effective steps = steps x denoise (e.g. 25 x 0.30 ~ 7)")
        sdxl_r3.addWidget(self.sdxl_steps_spin)
        sdxl_r3.addWidget(QLabel("CFG:"))
        self.sdxl_cfg_spin = QDoubleSpinBox()
        self.sdxl_cfg_spin.setRange(1.0, 10.0)
        self.sdxl_cfg_spin.setSingleStep(0.5)
        self.sdxl_cfg_spin.setValue(5.0)
        sdxl_r3.addWidget(self.sdxl_cfg_spin)
        sdxl_r3.addStretch(1)
        gl.addLayout(sdxl_r3)

        sdxl_r4 = QHBoxLayout()
        sdxl_r4.addWidget(QLabel("Tile:"))
        self.sdxl_tile_combo = QComboBox()
        for t in (512, 768, 1024):
            self.sdxl_tile_combo.addItem(f"{t} px", t)
        self.sdxl_tile_combo.setCurrentIndex(2)
        sdxl_r4.addWidget(self.sdxl_tile_combo)
        sdxl_r4.addWidget(QLabel("Overlap:"))
        self.sdxl_overlap_spin = QSpinBox()
        self.sdxl_overlap_spin.setRange(32, 256)
        self.sdxl_overlap_spin.setSingleStep(32)
        self.sdxl_overlap_spin.setValue(128)
        sdxl_r4.addWidget(self.sdxl_overlap_spin)
        sdxl_r4.addWidget(QLabel("Seed:"))
        self.sdxl_seed_spin = QSpinBox()
        self.sdxl_seed_spin.setRange(0, 2_000_000_000)
        self.sdxl_seed_spin.setValue(42)
        sdxl_r4.addWidget(self.sdxl_seed_spin)
        sdxl_r4.addStretch(1)
        gl.addLayout(sdxl_r4)
        lay.addWidget(g)

        # -- Temporal stability / optimized end-to-end flow --------------------
        g, gl = _group(GROUP_TEMPORAL)
        tf1 = QHBoxLayout()
        self.opt_flow_cb = QCheckBox("Optimized end-to-end flow (temporal stability)")
        self.opt_flow_cb.setToolTip(
            "sr_first stage order, pre-clean denoise (hqdn3d) at decode, interpolation after the upscale, "
            "the SR output blended 20% with a Lanczos anchor, deflicker + film grain on the final encode. "
            "The pieces below stay individually switchable when this is off."
        )
        tf1.addWidget(self.opt_flow_cb)
        tf1.addStretch(1)
        gl.addLayout(tf1)

        tf2 = QHBoxLayout()
        self.preclean_cb = QCheckBox("Pre-clean temporal denoise (hqdn3d)")
        tf2.addWidget(self.preclean_cb)
        tf2.addWidget(QLabel("Strength:"))
        self.preclean_strength_spin = QDoubleSpinBox()
        self.preclean_strength_spin.setRange(0.25, 2.0)
        self.preclean_strength_spin.setSingleStep(0.25)
        self.preclean_strength_spin.setDecimals(2)
        self.preclean_strength_spin.setValue(1.0)
        tf2.addWidget(self.preclean_strength_spin)
        tf2.addStretch(1)
        gl.addLayout(tf2)

        tf2b = QHBoxLayout()
        tf2b.addWidget(QLabel("Lanczos anchor blend:"))
        self.lanczos_blend_spin = QDoubleSpinBox()
        self.lanczos_blend_spin.setRange(0.0, 0.40)
        self.lanczos_blend_spin.setSingleStep(0.05)
        self.lanczos_blend_spin.setDecimals(2)
        self.lanczos_blend_spin.setValue(0.0)
        self.lanczos_blend_spin.setToolTip(
            "Blend the upscaled frame with the plain Lanczos upscale of the source (0.20 = 20% anchor): "
            "pulls static text/background back toward the faithful version while keeping the added detail"
        )
        tf2b.addWidget(self.lanczos_blend_spin)
        tf2b.addStretch(1)
        gl.addLayout(tf2b)

        tf3 = QHBoxLayout()
        self.deflicker_cb = QCheckBox("Deflicker (final encode)")
        tf3.addWidget(self.deflicker_cb)
        tf3.addWidget(QLabel("Window:"))
        self.deflicker_size_spin = QSpinBox()
        self.deflicker_size_spin.setRange(2, 30)
        self.deflicker_size_spin.setValue(10)
        tf3.addWidget(self.deflicker_size_spin)
        tf3.addStretch(1)
        gl.addLayout(tf3)

        tf3b = QHBoxLayout()
        self.grain_cb = QCheckBox("Film grain (final encode)")
        tf3b.addWidget(self.grain_cb)
        tf3b.addWidget(QLabel("Strength %:"))
        self.grain_strength_spin = QDoubleSpinBox()
        self.grain_strength_spin.setRange(0.5, 5.0)
        self.grain_strength_spin.setSingleStep(0.5)
        self.grain_strength_spin.setValue(1.5)
        tf3b.addWidget(self.grain_strength_spin)
        tf3b.addStretch(1)
        gl.addLayout(tf3b)
        lay.addWidget(g)

        # -- Frame interpolation ----------------------------------------------
        g, gl = _group(GROUP_INTERP)
        self.fi_cb = QCheckBox("Enable frame interpolation")
        self.fi_mode_combo = QComboBox()
        self.fi_mode_combo.addItem("Target FPS", "fps")
        self.fi_mode_combo.addItem("Multiplier", "mult")
        self.fps_combo = QComboBox()
        for f in (24, 30, 50, 60, 120):
            self.fps_combo.addItem(f"{f} fps", float(f))
        self.mult_combo = QComboBox()
        for m in (2, 3, 4):
            self.mult_combo.addItem(f"×{m}", int(m))
        self.fi_model_combo = _tight(QComboBox(), 16)
        self.quality_combo = QComboBox()
        for q in RIFE_QUALITY:
            self.quality_combo.addItem(q)

        r1 = QHBoxLayout()
        r1.addWidget(self.fi_cb)
        r1.addStretch(1)
        gl.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Mode:"))
        r2.addWidget(self.fi_mode_combo)
        r2.addWidget(QLabel("Target FPS:"))
        r2.addWidget(self.fps_combo)
        r2.addWidget(QLabel("Multiplier:"))
        r2.addWidget(self.mult_combo)
        gl.addLayout(r2)
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Model:"))
        r3.addWidget(self.fi_model_combo, 1)
        r3.addWidget(QLabel("Quality:"))
        r3.addWidget(self.quality_combo)
        gl.addLayout(r3)
        self.dedup_spin = QDoubleSpinBox()
        self.dedup_spin.setRange(0.0, 0.2)
        self.dedup_spin.setSingleStep(0.005)
        self.dedup_spin.setDecimals(3)
        dedup_row = QHBoxLayout()
        dedup_row.addWidget(QLabel("De-duplicate held frames (threshold):"))
        dedup_row.addWidget(self.dedup_spin)
        dedup_row.addStretch(1)
        gl.addLayout(dedup_row)
        lay.addWidget(g)

        # -- Artifact handling --------------------------------------------------
        g, gl = _group(GROUP_ARTIFACTS)
        self.qa_cb = QCheckBox("Enable artifact QA stage")
        r0 = QHBoxLayout()
        r0.addWidget(self.qa_cb)
        r0.addStretch(1)
        gl.addLayout(r0)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.mode_auto = QRadioButton("Auto (detect + fix)")
        self.mode_detect = QRadioButton("Detect only")
        self.mode_manual = QRadioButton("Manual")
        for rb in (self.mode_auto, self.mode_detect, self.mode_manual):
            mode_row.addWidget(rb)
        mode_row.addStretch(1)
        gl.addLayout(mode_row)

        sens_grid = QGridLayout()
        sens_grid.setHorizontalSpacing(12)
        self._sens_sliders: dict[str, tuple[QSlider, QLabel]] = {}
        for i, (key, label) in enumerate(ARTIFACTS):
            cell = QVBoxLayout()
            head = QHBoxLayout()
            t = QLabel(label)
            val = QLabel("50%")
            val.setProperty("role", "dim")
            head.addWidget(t)
            head.addStretch(1)
            head.addWidget(val)
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(50)
            sl.setMinimumWidth(70)
            cell.addLayout(head)
            cell.addWidget(sl)
            self._sens_sliders[key] = (sl, val)
            sens_grid.addLayout(cell, i // 4, i % 4)
        gl.addLayout(sens_grid)

        gl.addWidget(QLabel("Manual mode — active artifacts:"))
        manual_grid = QGridLayout()
        manual_grid.setHorizontalSpacing(12)
        self._manual_checks: dict[str, QCheckBox] = {}
        for i, (key, label) in enumerate(ARTIFACTS):
            cb = QCheckBox(label)
            cb.setChecked(True)
            self._manual_checks[key] = cb
            manual_grid.addWidget(cb, i // 4, i % 4)
        gl.addLayout(manual_grid)

        r4 = QHBoxLayout()
        self.ai_cb = QCheckBox("AI-model repairs")
        self.report_cb = QCheckBox("Show artifact report")
        r4.addWidget(self.ai_cb)
        r4.addStretch(1)
        r4.addWidget(self.report_cb)
        gl.addLayout(r4)
        lay.addWidget(g)

        # -- Widescreen expansion ---------------------------------------------
        g, gl = _group(GROUP_WIDESCREEN)
        self.ws_cb = QCheckBox("Enable widescreen conversion")
        ws_r1 = QHBoxLayout()
        ws_r1.addWidget(self.ws_cb)
        ws_r1.addStretch(1)
        gl.addLayout(ws_r1)

        ws_r2 = QHBoxLayout()
        ws_r2.addWidget(QLabel("Target aspect:"))
        self.ws_aspect_combo = _tight(QComboBox(), 16)
        self.ws_aspect_combo.addItem("16:9 (Standard Widescreen)", "16:9")
        self.ws_aspect_combo.addItem("21:9 (Ultrawide)", "21:9")
        ws_r2.addWidget(self.ws_aspect_combo)
        ws_r2.addStretch(1)
        gl.addLayout(ws_r2)

        ws_r2b = QHBoxLayout()
        ws_r2b.addWidget(QLabel("Mode:"))
        self.ws_mode_combo = _tight(QComboBox(), 24)
        self.ws_mode_combo.addItem("Smart Anamorphic (1:1 centre plateau + edge stretch)", "anamorphic_smart")
        self.ws_mode_combo.addItem("Ambient Outfill (edge-matched blur wings)", "ambient_fill")
        self.ws_mode_combo.addItem("Mirror Outfill (reflected wings, feathered seam)", "generative_outpaint")
        self.ws_mode_combo.addItem(
            "Generative Outpaint — LTX-2.5 In-Outpainting IC-LoRA (WanGP, slow, needs LTX engine)",
            "ltx_outpaint",
        )
        self.ws_mode_combo.addItem(
            "Generative Outpaint — Ideogram 4.6 Outpaint LoRA (images, needs Ideogram engine)",
            "ideogram_outpaint",
        )
        ws_r2b.addWidget(self.ws_mode_combo, 1)
        gl.addLayout(ws_r2b)

        ws_r3 = QHBoxLayout()
        self.ws_outpaint_prompt_lbl = QLabel("Outpaint prompt:")
        ws_r3.addWidget(self.ws_outpaint_prompt_lbl)
        self.ws_outpaint_prompt_edit = QLineEdit()
        self.ws_outpaint_prompt_edit.setPlaceholderText(
            "Optional: one plain sentence about what goes in the new area (e.g. 'the beach continues with "
            "palms and sea'); empty = the scene continues by itself"
        )
        ws_r3.addWidget(self.ws_outpaint_prompt_edit, 1)
        gl.addLayout(ws_r3)

        ws_r4 = QHBoxLayout()
        self.ws_outpaint_canvas_lbl = QLabel("Outpaint canvas:")
        ws_r4.addWidget(self.ws_outpaint_canvas_lbl)
        self.ws_outpaint_res_combo = QComboBox()
        self.ws_outpaint_res_combo.addItem("Auto (~1 MP for the aspect)", "auto")
        for res in ("1280x704", "1536x640", "1280x960", "1024x1024", "704x1280"):
            self.ws_outpaint_res_combo.addItem(res, res)
        self.ws_outpaint_res_combo.setToolTip(
            "LTX generation canvas for ltx_outpaint (multiples of 64, ~1 MP). Measured ~22.5 GiB VRAM at 1280x704 "
            "with the model kept in VRAM (WanGP profile 1). The result is downscaled to the stage's target size."
        )
        ws_r4.addWidget(self.ws_outpaint_res_combo)
        self.ws_outpaint_seed_lbl = QLabel("Seed:")
        ws_r4.addWidget(self.ws_outpaint_seed_lbl)
        self.ws_outpaint_seed_spin = QSpinBox()
        self.ws_outpaint_seed_spin.setRange(0, 2_000_000_000)
        self.ws_outpaint_seed_spin.setValue(42)
        ws_r4.addWidget(self.ws_outpaint_seed_spin)
        ws_r4.addStretch(1)
        gl.addLayout(ws_r4)

        ws_r5 = QHBoxLayout()
        self.ws_outpaint_strength_lbl = QLabel("Outpaint LoRA strength:")
        ws_r5.addWidget(self.ws_outpaint_strength_lbl)
        self.ws_outpaint_strength_spin = QDoubleSpinBox()
        self.ws_outpaint_strength_spin.setRange(0.0, 1.5)
        self.ws_outpaint_strength_spin.setSingleStep(0.05)
        self.ws_outpaint_strength_spin.setDecimals(2)
        self.ws_outpaint_strength_spin.setValue(0.5)
        self.ws_outpaint_strength_spin.setToolTip(
            "Ideogram 4.6 Outpaint LoRA strength (ideogram_outpaint mode): 0.5 as recommended by the LoRA's "
            "author, 1.0 also works. 0 = plain Ideogram 4.6, which often leaves the gray padding unpainted.\n"
            "The canvas is padded to about 1.4 MP (the trained size); the original pixels are pasted back, "
            "only the last 24 px along the new area are blended."
        )
        ws_r5.addWidget(self.ws_outpaint_strength_spin)
        ws_r5.addStretch(1)
        gl.addLayout(ws_r5)
        lay.addWidget(g)

        # -- Face restoration -------------------------------------------------
        g, gl = _group(GROUP_FACE)
        self.face_cb = QCheckBox("Enable AI face restoration")
        self.face_cb.setToolTip("CodeFormer (fidelity 0.1-1.0) or GFPGAN v1.4 on every detected face.")
        face_r1 = QHBoxLayout()
        face_r1.addWidget(self.face_cb)
        face_r1.addStretch(1)
        gl.addLayout(face_r1)

        face_r2 = QHBoxLayout()
        face_r2.addWidget(QLabel("Model:"))
        self.face_model_combo = _tight(QComboBox(), 12)
        self.face_model_combo.addItem("CodeFormer (Discrete Codebook Lookup, NeurIPS 2022)", "codeformer")
        self.face_model_combo.addItem("GFPGAN v1.4 (StyleGAN2 Facial Prior, CVPR 2021)", "gfp_transformer")
        face_r2.addWidget(self.face_model_combo, 1)

        face_r2.addWidget(QLabel("Restoration strength:"))
        self.face_fidelity_spin = QDoubleSpinBox()
        self.face_fidelity_spin.setRange(0.1, 1.0)
        self.face_fidelity_spin.setSingleStep(0.05)
        self.face_fidelity_spin.setValue(0.90)
        self.face_fidelity_spin.setToolTip(
            "How strongly the restored face replaces the original.\n"
            "1.0 = full model output; lower values blend back toward the input face."
        )
        face_r2.addWidget(self.face_fidelity_spin)
        gl.addLayout(face_r2)

        face_r3 = QHBoxLayout()
        self.face_temporal_cb = QCheckBox("Temporal-stable face workflow")
        self.face_temporal_cb.setToolTip(
            "Only applies when 'Enable AI face restoration' is ticked (greyed out otherwise).\n"
            "Tick both: each face is tracked across frames - temporal pre-clean of the aligned crop, "
            "restore, anchor blend toward the un-restored crop, temporal smoothing of the result "
            "(motion-adaptive).\n"
            "Tick only 'Enable AI face restoration': classic per-frame restore (can flicker).\n"
            "Also switched on by the optimized end-to-end flow."
        )
        face_r3.addWidget(self.face_temporal_cb)
        face_r3.addStretch(1)
        gl.addLayout(face_r3)

        face_r3b = QHBoxLayout()
        face_r3b.addWidget(QLabel("Smooth:"))
        self.face_smooth_spin = QDoubleSpinBox()
        self.face_smooth_spin.setRange(0.0, 0.85)
        self.face_smooth_spin.setSingleStep(0.05)
        self.face_smooth_spin.setDecimals(2)
        self.face_smooth_spin.setValue(0.35)
        face_r3b.addWidget(self.face_smooth_spin)
        face_r3b.addWidget(QLabel("Anchor:"))
        self.face_anchor_spin = QDoubleSpinBox()
        self.face_anchor_spin.setRange(0.0, 0.40)
        self.face_anchor_spin.setSingleStep(0.05)
        self.face_anchor_spin.setDecimals(2)
        self.face_anchor_spin.setValue(0.15)
        face_r3b.addWidget(self.face_anchor_spin)
        face_r3b.addWidget(QLabel("Pre-clean:"))
        self.face_preclean_spin = QDoubleSpinBox()
        self.face_preclean_spin.setRange(0.0, 2.0)
        self.face_preclean_spin.setSingleStep(0.25)
        self.face_preclean_spin.setDecimals(2)
        self.face_preclean_spin.setValue(1.0)
        face_r3b.addWidget(self.face_preclean_spin)
        face_r3b.addStretch(1)
        gl.addLayout(face_r3b)
        lay.addWidget(g)

        # -- Depth map & 2D-to-3D Stereoscopy -----------------------------------
        g, gl = _group(GROUP_DEPTH)
        self.depth_cb = QCheckBox("Generate depth map")
        self.depth_cb.setToolTip("Writes a depth map video alongside the enhanced video.")
        drow = QHBoxLayout()
        drow.addWidget(self.depth_cb)
        drow.addStretch(1)
        gl.addLayout(drow)
        drow2 = QHBoxLayout()
        drow2.addWidget(QLabel("Model:"))
        self.depth_combo = _tight(QComboBox(), 12)
        drow2.addWidget(self.depth_combo, 1)
        drow2.addWidget(QLabel("Output:"))
        self.depth_out_combo = QComboBox()
        self.depth_out_combo.addItem("10-bit MP4", "mp4_10bit")
        self.depth_out_combo.addItem("PNG sequence (16-bit)", "png16")
        drow2.addWidget(self.depth_out_combo)
        gl.addLayout(drow2)

        self.stereo_cb = QCheckBox("Convert 2D to 3D stereoscopic video")
        self.stereo_cb.setToolTip("Depth from Depth Anything V3, then the 3D format below.")
        srow = QHBoxLayout()
        srow.addWidget(self.stereo_cb)
        srow.addStretch(1)
        gl.addLayout(srow)

        srow2 = QHBoxLayout()
        srow2.addWidget(QLabel("3D Format:"))
        self.stereo_format_combo = _tight(QComboBox(), 16)
        self.stereo_format_combo.addItem("Half Side-by-Side (3D TV / VR)", "half_sbs")
        self.stereo_format_combo.addItem("Full Side-by-Side (2W x H)", "full_sbs")
        self.stereo_format_combo.addItem("Red-Cyan Anaglyph (Universal)", "anaglyph_red_cyan")
        self.stereo_format_combo.addItem("Half Over-Under (Top-Bottom)", "half_ou")
        self.stereo_format_combo.addItem("Full Over-Under (W x 2H)", "full_ou")
        srow2.addWidget(self.stereo_format_combo)
        srow2.addStretch(1)
        gl.addLayout(srow2)

        srow2b = QHBoxLayout()
        srow2b.addWidget(QLabel("Separation:"))
        self.stereo_sep_spin = QDoubleSpinBox()
        self.stereo_sep_spin.setRange(0.005, 0.10)
        self.stereo_sep_spin.setSingleStep(0.005)
        self.stereo_sep_spin.setValue(0.02)
        srow2b.addWidget(self.stereo_sep_spin)

        srow2b.addWidget(QLabel("Convergence:"))
        self.stereo_conv_spin = QDoubleSpinBox()
        self.stereo_conv_spin.setRange(0.0, 1.0)
        self.stereo_conv_spin.setSingleStep(0.05)
        self.stereo_conv_spin.setValue(0.50)
        srow2b.addWidget(self.stereo_conv_spin)
        srow2b.addStretch(1)
        gl.addLayout(srow2b)
        lay.addWidget(g)

        # -- Output ---------------------------------------------------------------
        g, gl = _group(GROUP_OUTPUT)
        orow = QHBoxLayout()
        orow.addWidget(QLabel("Container:"))
        self.container_combo = QComboBox()
        self.container_combo.addItem("MP4", "mp4")
        self.container_combo.addItem("MKV", "mkv")
        orow.addWidget(self.container_combo)
        orow.addStretch(1)
        gl.addLayout(orow)
        crow = QHBoxLayout()
        crow.addWidget(QLabel("Codec:"))
        self.codec_combo = _tight(QComboBox(), 18)
        self.codec_combo.addItem("H.265 10-bit (x265, anime profile)", "x265-10bit-anime")
        self.codec_combo.addItem("H.265 10-bit (NVENC — fast)", "nvenc-hevc-10bit")
        self.codec_combo.addItem("H.264 (compatibility)", "h264")
        crow.addWidget(self.codec_combo, 1)
        gl.addLayout(crow)
        qrow = QHBoxLayout()
        qrow.addWidget(QLabel("Quality (CRF):"))
        self.crf_spin = QSpinBox()
        self.crf_spin.setRange(0, 51)
        qrow.addWidget(self.crf_spin)
        self.estimate_label = QLabel("")
        self.estimate_label.setProperty("role", "dim")
        qrow.addStretch(1)
        qrow.addWidget(self.estimate_label)
        gl.addLayout(qrow)
        self.audio_cb = QCheckBox("Audio: passthrough (no re-encode)")
        gl.addWidget(self.audio_cb)

        # SDR -> HDR10 (algorithmic inverse tone mapping; the FFmpeg Forge method)
        hdr_row = QHBoxLayout()
        self.hdr_cb = QCheckBox("Convert SDR to HDR10")
        self.hdr_cb.setToolTip(
            "Converts SDR (BT.709) video to HDR10 (PQ / BT.2020) at the final encode.\n"
            "Algorithmic inverse tone mapping with FFmpeg zscale + lutyuv, like FFmpeg Forge —\n"
            "no neural network: SDR white stays at 203 nits and highlights are expanded up to\n"
            "the chosen peak brightness. x265 writes HDR10 mastering-display + MaxCLL metadata.\n"
            "Needs a 10-bit codec (H.265 10-bit)."
        )
        hdr_row.addWidget(self.hdr_cb)
        hdr_row.addWidget(QLabel("Peak:"))
        self.hdr_peak_combo = QComboBox()
        for nits in (600, 1000, 1500, 2000, 4000):
            self.hdr_peak_combo.addItem(f"{nits} nits", nits)
        self.hdr_peak_combo.setCurrentIndex(1)
        hdr_row.addWidget(self.hdr_peak_combo)
        hdr_row.addStretch(1)
        gl.addLayout(hdr_row)
        lay.addWidget(g)

        # -- AI image edit (Ideogram 4.6 / Qwen-Image-Edit-2511) -------------------
        g, gl = _group(GROUP_IDEOGRAM)
        id_r1 = QHBoxLayout()
        self.ideogram_cb = QCheckBox("Enable AI image edit (image files: edits the image first)")
        self.ideogram_cb.setToolTip(
            "Runs an AI image editor as a pass before widescreen / upscale / face: describe one change and the "
            "model keeps the rest.\n"
            "Model (below): Ideogram 4.6 dev (gated weights, Ideogram Non-Commercial licence, 12 steps) or "
            "Qwen-Image-Edit-2511 (Apache-2.0, 20B MMDiT, 40 steps, true CFG 4.0, NF4 transformer).\n"
            "Image-tab jobs only — the video pipeline ignores this group."
        )
        id_r1.addWidget(self.ideogram_cb)
        id_r1.addStretch(1)
        gl.addLayout(id_r1)

        id_r0 = QHBoxLayout()
        self.ai_edit_model_lbl = QLabel("Model:")
        id_r0.addWidget(self.ai_edit_model_lbl)
        self.ai_edit_model_combo = _tight(QComboBox(), 24)
        self.ai_edit_model_combo.addItem("Ideogram 4.6 dev — non-commercial, 12 steps", "ideogram")
        self.ai_edit_model_combo.addItem("Qwen-Image-Edit 2511 — Apache-2.0, 40 steps, NF4", "qwen")
        self.ai_edit_model_combo.addItem("Qwen-Image-Edit 2511 — Multiple Angles LoRA (camera views)", "qwen_angles")
        self.ai_edit_model_combo.setToolTip(
            "Ideogram 4.6 dev (ideogram-ai/Ideogram-4.6-dev): 9.3B flow-matching DiT + Qwen3-VL text encoder, "
            "12 steps, no CFG, snapback keeps unedited pixels; weights gated on Hugging Face (accept the licence, "
            "hf auth login, then python engines/setup_engines.py ideogram).\n"
            "Qwen-Image-Edit-2511 (Qwen/Qwen-Image-Edit-2511): 20B MMDiT + Qwen2.5-VL-7B text encoder, 40 steps, "
            "true CFG 4.0, 4-bit NF4 transformer (components offloaded one at a time to the GPU); weights are "
            "public Apache-2.0 (~58 GB, python engines/setup_engines.py qwen).\n"
            "Multiple Angles LoRA (fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA): the same Qwen-Image-Edit-2511 "
            "model plus a camera-view LoRA — 96 poses (8 azimuths x 4 elevations x 3 distances); the prompt is "
            "composed for you as '<sks> azimuth elevation distance'."
        )
        id_r0.addWidget(self.ai_edit_model_combo, 1)
        self._ai_model_prev = "ideogram"
        gl.addLayout(id_r0)

        id_r2 = QHBoxLayout()
        self.ideogram_prompt_lbl = QLabel("Edit prompt:")
        id_r2.addWidget(self.ideogram_prompt_lbl)
        self.ideogram_prompt_edit = QLineEdit()
        self.ideogram_prompt_edit.setPlaceholderText(
            "Describe one change, e.g. 'make the sky a sunset, keep everything else the same'"
        )
        id_r2.addWidget(self.ideogram_prompt_edit, 1)
        gl.addLayout(id_r2)

        id_r3 = QHBoxLayout()
        self.ideogram_variant_lbl = QLabel("Variant:")
        id_r3.addWidget(self.ideogram_variant_lbl)
        self.ideogram_variant_combo = _tight(QComboBox(), 14)
        self.ideogram_variant_combo.addItem("fp8 — 21 GB, fits 32 GB VRAM", "fp8")
        self.ideogram_variant_combo.addItem("nf4 — 14 GB, lowest VRAM", "nf4")
        self.ideogram_variant_combo.setToolTip(
            "Ideogram 4.6 weight checkpoint: fp8 (weight-only float8, default) or nf4 (bitsandbytes 4-bit, least "
            "VRAM). The bf16 repo (38 GB) does not fit a 32 GB card."
        )
        id_r3.addWidget(self.ideogram_variant_combo)
        self.ideogram_steps_lbl = QLabel("Steps:")
        id_r3.addWidget(self.ideogram_steps_lbl)
        self.ideogram_steps_spin = QSpinBox()
        self.ideogram_steps_spin.setRange(4, 100)
        self.ideogram_steps_spin.setValue(12)
        self.ideogram_steps_spin.setToolTip(
            "Sampling steps for the selected model: Ideogram's preset is V4_6_TURBO_12 (12 steps, no CFG); "
            "Qwen-Image-Edit-2511's model card uses 40 steps. Switching the Model moves this spin to that "
            "model's default unless you changed it."
        )
        id_r3.addWidget(self.ideogram_steps_spin)
        self.ideogram_seed_lbl = QLabel("Seed:")
        id_r3.addWidget(self.ideogram_seed_lbl)
        self.ideogram_seed_spin = QSpinBox()
        self.ideogram_seed_spin.setRange(0, 2_000_000_000)
        self.ideogram_seed_spin.setValue(0)
        id_r3.addWidget(self.ideogram_seed_spin)
        id_r3.addStretch(1)
        gl.addLayout(id_r3)

        id_r4 = QHBoxLayout()
        self.ideogram_snapback_cb = QCheckBox("Keep unedited pixels exact (snapback, Ideogram)")
        self.ideogram_snapback_cb.setChecked(True)
        self.ideogram_snapback_cb.setToolTip(
            "Ideogram only: restore the pixels the prompt did not change from the input image; untick for the "
            "raw model output."
        )
        id_r4.addWidget(self.ideogram_snapback_cb)
        self.qwen_guidance_lbl = QLabel("Guidance (true CFG):")
        id_r4.addWidget(self.qwen_guidance_lbl)
        self.qwen_guidance_spin = QDoubleSpinBox()
        self.qwen_guidance_spin.setRange(1.0, 10.0)
        self.qwen_guidance_spin.setSingleStep(0.5)
        self.qwen_guidance_spin.setDecimals(1)
        self.qwen_guidance_spin.setValue(4.0)
        self.qwen_guidance_spin.setToolTip(
            "Qwen-Image-Edit-2511 true_cfg_scale (the model card's value is 4.0, with negative prompt ' '); "
            "lower = closer to the source, higher = follows the prompt more strongly."
        )
        id_r4.addWidget(self.qwen_guidance_spin)
        id_r4.addStretch(1)
        gl.addLayout(id_r4)

        # Multiple Angles LoRA (qwen_angles): 8 azimuths x 4 elevations x 3 distances = 96 poses.
        # The LoRA's prompt is composed as "<sks> <azimuth> <elevation> <distance>" (fixed format).
        id_r5 = QHBoxLayout()
        self.qwen_azimuth_lbl = QLabel("Azimuth:")
        id_r5.addWidget(self.qwen_azimuth_lbl)
        self.qwen_azimuth_combo = _tight(QComboBox(), 18)
        for _az in QWEN_ANGLES_AZIMUTHS:
            self.qwen_azimuth_combo.addItem(_az, _az)
        self.qwen_azimuth_combo.setToolTip("Horizontal rotation around the subject (0 deg = front view, 90 = right side, 180 = back).")
        id_r5.addWidget(self.qwen_azimuth_combo, 1)
        self.qwen_elevation_lbl = QLabel("Elevation:")
        id_r5.addWidget(self.qwen_elevation_lbl)
        self.qwen_elevation_combo = _tight(QComboBox(), 14)
        for _el in QWEN_ANGLES_ELEVATIONS:
            self.qwen_elevation_combo.addItem(_el, _el)
        self.qwen_elevation_combo.setCurrentIndex(1)  # eye-level shot
        self.qwen_elevation_combo.setToolTip("Camera height: low-angle (-30 deg), eye-level (0), elevated (30), high-angle (60).")
        id_r5.addWidget(self.qwen_elevation_combo, 1)
        gl.addLayout(id_r5)

        id_r6 = QHBoxLayout()
        self.qwen_distance_lbl = QLabel("Distance:")
        id_r6.addWidget(self.qwen_distance_lbl)
        self.qwen_distance_combo = _tight(QComboBox(), 12)
        for _di in QWEN_ANGLES_DISTANCES:
            self.qwen_distance_combo.addItem(_di, _di)
        self.qwen_distance_combo.setCurrentIndex(1)  # medium shot
        self.qwen_distance_combo.setToolTip("close-up (x0.6), medium shot (x1.0), wide shot (x1.8).")
        id_r6.addWidget(self.qwen_distance_combo)
        self.qwen_angles_strength_lbl = QLabel("LoRA strength:")
        id_r6.addWidget(self.qwen_angles_strength_lbl)
        self.qwen_angles_strength_spin = QDoubleSpinBox()
        self.qwen_angles_strength_spin.setRange(0.0, 1.5)
        self.qwen_angles_strength_spin.setSingleStep(0.05)
        self.qwen_angles_strength_spin.setDecimals(2)
        self.qwen_angles_strength_spin.setValue(0.9)
        self.qwen_angles_strength_spin.setToolTip(
            "Multiple Angles LoRA strength: the LoRA card recommends 0.8-1.0, starting at 0.9."
        )
        id_r6.addWidget(self.qwen_angles_strength_spin)
        id_r6.addStretch(1)
        gl.addLayout(id_r6)

        id_r7 = QHBoxLayout()
        self.qwen_angles_preview_lbl = QLabel("")
        self.qwen_angles_preview_lbl.setStyleSheet(f"color: {DIM};")
        self.qwen_angles_preview_lbl.setToolTip(
            "The prompt the Multiple Angles LoRA receives: '<sks> azimuth elevation distance' (fixed format)."
        )
        id_r7.addWidget(self.qwen_angles_preview_lbl)
        id_r7.addStretch(1)
        gl.addLayout(id_r7)
        lay.addWidget(g)

        # -- Image output (single-image jobs) ---------------------------------------
        g, gl = _group(GROUP_IMAGE_OUTPUT)
        irow = QHBoxLayout()
        irow.addWidget(QLabel("Format:"))
        self.image_fmt_combo = QComboBox()
        for _f in ("png", "jpeg", "webp"):
            self.image_fmt_combo.addItem(_f.upper(), _f)
        self.image_fmt_combo.setToolTip("Output format for Image-tab jobs (single images).")
        irow.addWidget(self.image_fmt_combo)
        irow.addWidget(QLabel("Quality:"))
        self.image_quality_spin = QSpinBox()
        self.image_quality_spin.setRange(1, 100)
        self.image_quality_spin.setToolTip("JPEG / WebP quality (1..100).")
        irow.addWidget(self.image_quality_spin)
        irow.addStretch(1)
        gl.addLayout(irow)
        lay.addWidget(g)

        # -- Audio enhancement -----------------------------------------------------
        g, gl = _group(GROUP_AUDIO)
        self.audio_enh_cb = QCheckBox("Enhance the audio track")
        self.audio_enh_cb.setToolTip("Enhances the video's own audio track, or the external audio file below.")
        arow = QHBoxLayout()
        arow.addWidget(self.audio_enh_cb)
        arow.addStretch(1)
        gl.addLayout(arow)

        arow2 = QHBoxLayout()
        self.audio_mode_lbl = QLabel("Mode:")
        arow2.addWidget(self.audio_mode_lbl)
        self.audio_mode_combo = _tight(QComboBox(), 24)
        self.audio_mode_combo.addItem("Denoise (RNNoise neural)", "denoise")
        self.audio_mode_combo.addItem("48 kHz bandwidth upsampling (soxr + air)", "upsample48k")
        self.audio_mode_combo.addItem("Denoise + 48 kHz", "denoise_upsample48k")
        self.audio_mode_combo.addItem("Loudness normalize (EBU R128, -16 LUFS)", "loudnorm")
        self.audio_mode_combo.addItem("Separate stems + AudioSR → remix (stereo, 48 kHz)", "separate_sr_remix")
        self.audio_mode_combo.addItem("Separate stems + AudioSR → multichannel (8ch 7.1, 48 kHz)", "separate_sr_multichannel")
        self.audio_mode_combo.addItem("Overtone — 48 kHz stereo bandwidth extension (codec restoration)", "overtone")
        self.audio_mode_combo.setToolTip(
            "The last two modes run Demucs (htdemucs stem separation: vocals, drums, bass, other) then "
            "AudioSR (48 kHz super-resolution on every stem) in engines/venv_audio.\n"
            "remix sums the stems back to stereo; multichannel writes the stems as 4 channel pairs "
            "(7.1 order: vocals FL/FR, drums FC/LFE, bass BL/BR, other SL/SR)."
        )
        arow2.addWidget(self.audio_mode_combo, 1)
        self.audio_denoise_lbl = QLabel("Denoiser:")
        arow2.addWidget(self.audio_denoise_lbl)
        self.audio_denoise_combo = _tight(QComboBox(), 12)
        self.audio_denoise_combo.addItem("RNNoise — somnolent-hogwash (gentle)", "rnnoise_sh")
        self.audio_denoise_combo.addItem("RNNoise — marathon-prescription (stronger)", "rnnoise_mp")
        self.audio_denoise_combo.addItem("FFmpeg afftdn (no model)", "afftdn")
        arow2.addWidget(self.audio_denoise_combo)
        gl.addLayout(arow2)

        arow_sr = QHBoxLayout()
        self.audio_sep_lbl = QLabel("Separator:")
        arow_sr.addWidget(self.audio_sep_lbl)
        self.audio_separator_combo = _tight(QComboBox(), 14)
        self.audio_separator_combo.addItem("Demucs htdemucs (4 stems)", "demucs")
        self.audio_separator_combo.addItem("DeFormer-M (12 stems → 4 groups)", "deformer_m")
        self.audio_separator_combo.addItem("DeFormer-S (12 stems → 4 groups, fastest)", "deformer_s")
        self.audio_separator_combo.addItem("DeFormer paper (12 stems → 4 groups)", "deformer_paper")
        self.audio_separator_combo.addItem("DeFormer paper + adv (12 stems → 4 groups)", "deformer_paper_adv")
        self.audio_separator_combo.setToolTip(
            "Stem separator for the separate_sr_* modes. Demucs htdemucs: 4 stems (vocals, drums, bass, other). "
            "DeFormer (facebook/DeFormer, weights CC-BY-NC 4.0): 12 instrument stems folded into the same 4 groups; "
            "all 12 individual stems are kept under stems/deformer/."
        )
        arow_sr.addWidget(self.audio_separator_combo)
        arow_sr.addStretch(1)
        gl.addLayout(arow_sr)

        arow_sr2 = QHBoxLayout()
        self.audio_sr_model_lbl = QLabel("AudioSR model:")
        arow_sr2.addWidget(self.audio_sr_model_lbl)
        self.audio_sr_model_combo = _tight(QComboBox(), 12)
        self.audio_sr_model_combo.addItem("basic — music / general (48 kHz)", "basic")
        self.audio_sr_model_combo.addItem("speech — voice only", "speech")
        self.audio_sr_model_combo.addItem("none — separate + 48 kHz resample only", "none")
        arow_sr2.addWidget(self.audio_sr_model_combo)
        self.audio_sr_steps_lbl = QLabel("Steps:")
        arow_sr2.addWidget(self.audio_sr_steps_lbl)
        self.audio_sr_steps_combo = QComboBox()
        for st in (25, 50, 100, 200):
            self.audio_sr_steps_combo.addItem(str(st), st)
        self.audio_sr_steps_combo.setToolTip("AudioSR DDIM steps (more = slower, slightly better)")
        arow_sr2.addWidget(self.audio_sr_steps_combo)
        arow_sr2.addStretch(1)
        gl.addLayout(arow_sr2)

        arow_out = QHBoxLayout()
        self.audio_out_lbl = QLabel("Audio file output:")
        arow_out.addWidget(self.audio_out_lbl)
        self.audio_out_fmt_combo = QComboBox()
        for _f in ("m4a", "flac", "wav", "mp3", "opus"):
            self.audio_out_fmt_combo.addItem(_f, _f)
        self.audio_out_fmt_combo.setToolTip("Output format for Audio-tab jobs (audio-only files).")
        arow_out.addWidget(self.audio_out_fmt_combo)
        arow_out.addStretch(1)
        gl.addLayout(arow_out)

        arow_ovt = QHBoxLayout()
        self.audio_overtone_lbl = QLabel("Overtone:")
        arow_ovt.addWidget(self.audio_overtone_lbl)
        self.audio_overtone_variant_combo = _tight(QComboBox(), 12)
        self.audio_overtone_variant_combo.addItem("base — 30.8M, best quality", "base")
        self.audio_overtone_variant_combo.addItem("small — 18.7M, faster", "small")
        self.audio_overtone_variant_combo.setToolTip(
            "Overtone checkpoint for the 'overtone' mode: restores compressed or band-limited stereo audio "
            "to 48 kHz in 2 flow-matching steps (mrfakename/overtone, Apache-2.0; experimental release)."
        )
        arow_ovt.addWidget(self.audio_overtone_variant_combo)
        self.audio_overtone_steps_lbl = QLabel("Steps:")
        arow_ovt.addWidget(self.audio_overtone_steps_lbl)
        self.audio_overtone_steps_combo = QComboBox()
        for _st in (1, 2, 4, 8):
            self.audio_overtone_steps_combo.addItem(str(_st), _st)
        self.audio_overtone_steps_combo.setToolTip("Overtone flow-matching steps (2 = the model's default).")
        arow_ovt.addWidget(self.audio_overtone_steps_combo)
        arow_ovt.addStretch(1)
        gl.addLayout(arow_ovt)

        arow3 = QHBoxLayout()
        self.audio_source_lbl = QLabel("External audio file (optional):")
        arow3.addWidget(self.audio_source_lbl)
        self.audio_source_edit = QLineEdit()
        self.audio_source_edit.setPlaceholderText("Leave empty to use the video's own audio track")
        arow3.addWidget(self.audio_source_edit, 1)
        self.audio_browse_btn = QPushButton("Browse…")
        arow3.addWidget(self.audio_browse_btn)
        gl.addLayout(arow3)
        lay.addWidget(g)

        # -- Advanced ---------------------------------------------------------------
        g, gl = _group(GROUP_ADVANCED)
        self.scene_cb = QCheckBox("Scene-cut detection")
        self.scene_cb.setToolTip("Detect scene cuts so interpolation never runs across a cut.")
        self.keep_cb = QCheckBox("Keep lossless workspace chunks")
        self.keep_cb.setToolTip("Keep the lossless workspace chunks after success (debugging aid).")
        self.order_combo = _tight(QComboBox(), 20)
        self.order_combo.addItem("Interpolate → Upscale (fast — TAS order)", "fi_first")
        self.order_combo.addItem("Upscale → Interpolate (max motion detail; slower)", "sr_first")
        self.order_combo.setToolTip(
            "Stage order (design §3.1). 'Interpolate first' runs RIFE at source resolution — much faster, "
            "the TAS-proven default for anime. 'Upscale first' runs RIFE at the upscaled target resolution: "
            "slower and more VRAM-hungry, but best motion fidelity on live-action content. "
            "Artifact QA always runs last either way."
        )
        gl.addWidget(self.scene_cb)
        gl.addWidget(self.keep_cb)
        gl.addWidget(self.order_combo)
        lay.addWidget(g)

        # -- Acceleration Backend ---------------------------------------------
        g_acc, gl_acc = _group(GROUP_BACKEND)
        brow_acc = QHBoxLayout()
        brow_acc.addWidget(QLabel("Inference Engine:"))
        self.backend_combo = _tight(QComboBox(), 18)
        self.backend_combo.addItem("Auto (TensorRT > CUDA fallback)", "auto")
        self.backend_combo.addItem("TensorRT (Fastest on NVIDIA RTX)", "tensorrt")
        self.backend_combo.addItem("PyTorch CUDA (Universal GPU)", "cuda")
        self.backend_combo.addItem("ONNX Runtime — super-resolution only", "onnx")
        self.backend_combo.setToolTip(
            "Select the inference backend:\n"
            "• Auto: TensorRT where an engine exists, PyTorch-CUDA otherwise\n"
            "• TensorRT: FP16/FP32 TensorRT engines (RIFE, SR frame models, restore, depth)\n"
            "• PyTorch CUDA: standard CUDA inference for every model\n"
            "• ONNX Runtime: super-resolution frame models only; frame interpolation, "
            "restore, depth and face always run on TensorRT/CUDA"
        )
        brow_acc.addWidget(self.backend_combo, 1)
        gl_acc.addLayout(brow_acc)
        self.gpu_note = QLabel(
            "No NVIDIA GPU detected — AI stages (upscale, interpolation, depth, face) need an NVIDIA GPU. "
            "TensorRT / ONNX / CUDA backends are hidden on this machine."
        )
        self.gpu_note.setWordWrap(True)
        self.gpu_note.setProperty("role", "dim")
        self.gpu_note.setVisible(False)
        gl_acc.addWidget(self.gpu_note)
        lay.addWidget(g_acc)

        # -- About / updates ---------------------------------------------------
        g, gl = _group(GROUP_ABOUT)
        ver = QLabel(f"{APP_DISPLAY} v{APP_VERSION}")
        self.models_btn = QPushButton("Download / manage models…")
        self.models_btn.setToolTip(
            "Choose which model weights to download now (sizes and licences shown).\n"
            "Models you skip are fetched automatically on first use."
        )
        self.update_btn = QPushButton("Check for updates")
        self.update_label = QLabel("")
        self.update_label.setWordWrap(True)
        self.update_label.setProperty("role", "dim")
        brow = QHBoxLayout()
        brow.addWidget(self.models_btn, 0)
        brow.addWidget(self.update_btn, 0)
        brow.addStretch(1)
        gl.addWidget(ver)
        gl.addLayout(brow)
        gl.addWidget(self.update_label)
        lay.addWidget(g)
        self._updater: _UpdateChecker | None = None

        lay.addStretch(1)
        if scroll_area is not None:
            scroll_area.setWidget(body)
            outer.addWidget(scroll_area)
        else:
            outer.addWidget(body)

        # -- model lists (registry is pure JSON — populate synchronously) --------
        self._fill_model_combo(self.sr_combo, "sr")
        self._fill_model_combo(self.sr_pass2_combo, "sr")
        self._fill_model_combo(self.fi_model_combo, "fi")
        self._fill_model_combo(self.depth_combo, "depth")

        # -- wiring -----------------------------------------------------------------
        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        self.sr_combo.currentIndexChanged.connect(lambda: self._sync_sr_scales(self.sr_combo, self.scale_combo))
        self.sr_pass2_combo.currentIndexChanged.connect(lambda: self._sync_sr_scales(self.sr_pass2_combo, self.scale_pass2_combo))
        self.sr_pass2_cb.toggled.connect(lambda: self._sync_pass2_state())
        self.fi_mode_combo.currentIndexChanged.connect(lambda: self._sync_fi())
        self.fi_model_combo.currentIndexChanged.connect(lambda: self._sync_quality())
        for w in (
            self.sr_combo, self.scale_combo, self.sr_pass2_combo, self.scale_pass2_combo, self.sdxl_tile_combo,
            self.sdxl_hires_scale_combo,
            self.fps_combo, self.mult_combo,
            # fi_model_combo must fire on_settings_changed too so a model pick
            # (e.g. gmfss / m2m) persists immediately instead of being silently
            # dropped when the user never touches another control.
            self.fi_model_combo, self.quality_combo, self.depth_combo,
            self.depth_out_combo, self.container_combo, self.codec_combo,
            self.image_fmt_combo, self.audio_out_fmt_combo,
            self.order_combo, self.backend_combo,
            self.ws_aspect_combo, self.ws_mode_combo, self.ws_outpaint_res_combo, self.stereo_format_combo,
            self.face_model_combo, self.hdr_peak_combo,
            self.audio_mode_combo, self.audio_denoise_combo,
            self.audio_sr_model_combo, self.audio_sr_steps_combo, self.audio_separator_combo,
            self.audio_overtone_variant_combo, self.audio_overtone_steps_combo,
            self.ideogram_variant_combo, self.ai_edit_model_combo, self.qwen_azimuth_combo,
            self.qwen_elevation_combo, self.qwen_distance_combo, self.ltx_mode_combo, self.ltx_scale_combo,
        ):
            w.currentIndexChanged.connect(lambda _i: self._on_change())
        for w in (self.dedup_spin, self.crf_spin, self.stereo_sep_spin, self.stereo_conv_spin, self.face_fidelity_spin,
                  self.sdxl_denoise_spin, self.sdxl_steps_spin, self.sdxl_cfg_spin, self.sdxl_overlap_spin,
                  self.sdxl_seed_spin, self.ws_outpaint_seed_spin, self.preclean_strength_spin,
                  self.lanczos_blend_spin, self.deflicker_size_spin, self.grain_strength_spin,
                  self.face_smooth_spin, self.face_anchor_spin, self.face_preclean_spin,
                  self.image_quality_spin, self.ideogram_steps_spin, self.ideogram_seed_spin,
                  self.ltx_window_spin, self.ltx_tiles_spin, self.ws_outpaint_strength_spin,
                  self.qwen_guidance_spin, self.qwen_angles_strength_spin):
            w.valueChanged.connect(self._on_change)
        for w in (
            self.sr_cb, self.sr_pass2_cb, self.fi_cb, self.qa_cb, self.ai_cb, self.report_cb,
            self.ws_cb, self.depth_cb, self.stereo_cb, self.audio_cb, self.scene_cb, self.keep_cb,
            self.face_cb, self.hdr_cb, self.audio_enh_cb,
            self.opt_flow_cb, self.preclean_cb, self.deflicker_cb, self.grain_cb, self.face_temporal_cb,
            self.sdxl_hires_cb, self.ideogram_cb, self.ideogram_snapback_cb, self.ltx_gentle_cb,
            self.ltx_cb,
        ):
            w.toggled.connect(self._on_change)
        for rb in (self.mode_auto, self.mode_detect, self.mode_manual):
            rb.toggled.connect(self._on_change)
        for sl, val in self._sens_sliders.values():
            sl.valueChanged.connect(
                lambda v, lab=val: (lab.setText(f"{v}%"), self._on_change())
            )
        for cb in self._manual_checks.values():
            cb.toggled.connect(self._on_change)
        self.update_btn.clicked.connect(self._check_updates)
        self.models_btn.clicked.connect(self.models_requested.emit)
        self.audio_source_edit.textChanged.connect(lambda _t: self._on_change())
        self.audio_browse_btn.clicked.connect(self._browse_audio_source)
        self.ws_outpaint_prompt_edit.textChanged.connect(lambda _t: self._on_change())
        self.ideogram_prompt_edit.textChanged.connect(lambda _t: self._on_change())
        self.ltx_prompt_edit.textChanged.connect(lambda _t: self._on_change())
        self.sdxl_prompt_edit.textChanged.connect(lambda _t: self._on_change())
        self.opt_flow_cb.toggled.connect(self._on_opt_flow_toggled)
        self.sdxl_negative_edit.textChanged.connect(lambda _t: self._on_change())
        self._sync_face_state()
        self._sync_ws_state()
        self._groups: dict[str, QGroupBox] = {gb.title(): gb for gb in body.findChildren(QGroupBox)}
        if groups is not None:
            self.set_visible_groups(groups)
            self._sync_audio_state()
            self._sync_ideogram_state()
            self._sync_ltx_state()

    # -- embedded-page helpers -------------------------------------------------

    def group_titles(self) -> list[str]:
        """Titles of the option groups on this page, in layout order."""
        return list(self._groups)

    def set_visible_groups(self, titles) -> None:
        """Show only the named option groups (used when the page is embedded in Home)."""
        keep = None if titles is None else set(titles)
        for title, box in self._groups.items():
            box.setVisible(keep is None or title in keep)

    def set_preset_key(self, key: str) -> bool:
        """Select the preset whose key is ``key`` without emitting preset_changed."""
        idx = self.preset_combo.findData(key)
        if idx < 0:
            return False
        self.preset_combo.blockSignals(True)
        try:
            self.preset_combo.setCurrentIndex(idx)
        finally:
            self.preset_combo.blockSignals(False)
        self._update_preset_desc()
        return True

    def _sync_audio_state(self) -> None:
        """Only the selected audio mode's options stay enabled; the rest is greyed out."""
        enh = self.audio_enh_cb.isChecked()
        gates = audio_mode_gates(self.audio_mode_combo.currentData())
        den = enh and gates["denoise"]
        sep = enh and gates["separate"]
        ovt = enh and gates["overtone"]
        steps = sep and self.audio_sr_model_combo.currentData() != "none"
        for w in (self.audio_mode_combo, self.audio_mode_lbl):
            w.setEnabled(enh)
        for w in (self.audio_denoise_combo, self.audio_denoise_lbl):
            w.setEnabled(den)
        for w in (self.audio_separator_combo, self.audio_sep_lbl,
                  self.audio_sr_model_combo, self.audio_sr_model_lbl):
            w.setEnabled(sep)
        for w in (self.audio_sr_steps_combo, self.audio_sr_steps_lbl):
            w.setEnabled(steps)
        for w in (self.audio_overtone_variant_combo, self.audio_overtone_lbl,
                  self.audio_overtone_steps_combo, self.audio_overtone_steps_lbl):
            w.setEnabled(ovt)
        for w in (self.audio_source_edit, self.audio_browse_btn, self.audio_source_lbl):
            w.setEnabled(enh)

    # -- model combos ---------------------------------------------------------

    def _fill_model_combo(self, combo: QComboBox, task: str) -> None:
        for m in list_models(task=task):
            idx = combo.count()
            combo.addItem(m.name, m.name)
            tip = []
            if m.recommended_for:
                tip.append(m.recommended_for)
            if m.license:
                tip.append(f"License: {m.license}")
            if m.experimental:
                tip.append("Experimental")
            if m.notes:
                tip.append(m.notes)
            if getattr(m, "backends", None):
                b_avail = []
                for b_name in ("tensorrt", "cuda", "onnx"):
                    if m.backends.get(b_name):
                        b_avail.append(b_name.upper() if b_name in ("cuda", "onnx") else b_name.capitalize())
                if b_avail:
                    tip.append(f"Accelerations: {', '.join(b_avail)}")
            combo.setItemData(idx, "\n".join(tip), Qt.ItemDataRole.ToolTipRole)

    def refresh_models(self, rows: list[dict]) -> None:
        """Update '✓ ready' badges from worker models_listed/download_done events."""
        cached = {r["name"]: bool(r.get("cached")) for r in rows}
        for combo in (self.sr_combo, self.fi_model_combo, self.depth_combo):
            for i in range(combo.count()):
                name = combo.itemData(i)
                if name in cached:
                    suffix = " ✓" if cached[name] else ""
                    cur = combo.itemText(i).rstrip(" ✓")
                    combo.setItemText(i, f"{cur}{suffix}")

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value) -> bool:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return True
        return False

    # -- sync helpers -----------------------------------------------------------

    def _sync_pass2_state(self) -> None:
        p2_active = self.sr_pass2_cb.isChecked()
        self.sr_pass2_combo.setEnabled(p2_active)
        self.scale_pass2_combo.setEnabled(p2_active)
        if p2_active:
            self._sync_sr_scales(self.sr_pass2_combo, self.scale_pass2_combo)

    def _sync_sr_scales(self, model_combo: QComboBox, scale_combo: QComboBox) -> None:
        """Grey out scales > 2x for models that do not allow more than 2x."""
        from ...stages.upscale.sr_model import SPECS
        model_name = model_combo.currentData()
        spec = SPECS.get(model_name)
        max_scale = getattr(spec, "max_scale", 4) if spec else 4
        # SDXL HiRes Fix runs at any scale 1..4 (its --u is a Lanczos factor): 1x = detail pass
        detail_only = model_name in ("sdxl_hires_x2", "sdxl_hires_x4")

        cur_scale = scale_combo.currentData()
        for idx in range(scale_combo.count()):
            s_val = int(scale_combo.itemData(idx))
            item = scale_combo.model().item(idx) if hasattr(scale_combo.model(), "item") else None
            # Disable item in dropdown if s_val > max_scale (or 1x unless detail-only is supported)
            allowed = s_val <= max_scale and (s_val > 1 or detail_only)
            if item is not None:
                item.setEnabled(allowed)
                if not allowed:
                    item.setToolTip(
                        f"{model_name} natively supports up to {max_scale}×"
                        if s_val > max_scale else "1× (detail only) is available for the SDXL HiRes Fix models"
                    )

        if cur_scale and int(cur_scale) > max_scale:
            self._set_combo_by_data(scale_combo, max_scale)
        elif cur_scale and int(cur_scale) == 1 and not detail_only:
            self._set_combo_by_data(scale_combo, 2)

    def _sync_fi(self) -> None:
        is_fps = self.fi_mode_combo.currentData() == "fps"
        self.fps_combo.setEnabled(is_fps)
        self.mult_combo.setEnabled(not is_fps)
        self._on_change()

    def _sync_quality(self) -> None:
        model = self.fi_model_combo.currentData()
        rife = model in _RIFE_NAMES
        self.quality_combo.setEnabled(rife)
        if rife:
            for i, name in enumerate(RIFE_QUALITY.values()):
                if name == model:
                    self.quality_combo.setCurrentIndex(i)
                    break

    def _browse_audio_source(self) -> None:
        """Pick an external audio file to use instead of the video's own track."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose an audio file",
            self.audio_source_edit.text() or "",
            "Audio files (*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.ac3 *.wma *.aiff);;All files (*)",
        )
        if path:
            self.audio_source_edit.setText(path)

    def current_preset_key(self) -> str:
        return str(self.preset_combo.currentData() or "")

    # -- load / collect -----------------------------------------------------------

    def set_cuda_available(self, cuda_ok: bool) -> None:
        """Called when the worker reports GPU info: without CUDA the TensorRT/ONNX
        backends are removed and the combo is disabled with an explanatory note."""
        if cuda_ok:
            return
        for i in range(self.backend_combo.count() - 1, -1, -1):
            if self.backend_combo.itemData(i) in ("tensorrt", "onnx"):
                self.backend_combo.removeItem(i)
        self.backend_combo.setCurrentIndex(0)
        self.backend_combo.setEnabled(False)
        self.backend_combo.setToolTip(
            "No NVIDIA GPU detected — AI stages need an NVIDIA GPU. TensorRT / ONNX / CUDA backends are unavailable."
        )
        self.gpu_note.setVisible(True)

    def load(self, s) -> None:  # s: aive.config.Settings
        self._loading = True
        try:
            # Presets are not persisted as a Settings field — the combo keeps its
            # current selection (Anime by default) and re-applies on demand.
            self._update_preset_desc()

            self.sr_cb.setChecked(bool(s.sr_enabled))
            self._set_combo_by_data(self.sr_combo, s.sr_model)
            for i in range(self.scale_combo.count()):
                if int(self.scale_combo.itemData(i)) == (int(s.sr_scale) if s.sr_scale else 2):
                    self.scale_combo.setCurrentIndex(i)
            self._sync_sr_scales(self.sr_combo, self.scale_combo)

            # Pass 2 configuration
            passes = getattr(s, "sr_passes", []) or []
            if len(passes) >= 2:
                self.sr_pass2_cb.setChecked(True)
                p2 = passes[1]
                self._set_combo_by_data(self.sr_pass2_combo, p2.get("model", "seedvr_anime"))
                p2_scale = p2.get("scale", 2) or 2
                for i in range(self.scale_pass2_combo.count()):
                    if int(self.scale_pass2_combo.itemData(i)) == int(p2_scale):
                        self.scale_pass2_combo.setCurrentIndex(i)
            else:
                self.sr_pass2_cb.setChecked(False)
            self._sync_pass2_state()

            self.fi_cb.setChecked(bool(s.fi_enabled))
            self._set_combo_by_data(self.fi_model_combo, s.fi_model)
            if s.fi_target_fps:
                self.fi_mode_combo.setCurrentIndex(0)
                for i in range(self.fps_combo.count()):
                    if abs(float(self.fps_combo.itemData(i)) - float(s.fi_target_fps)) < 0.01:
                        self.fps_combo.setCurrentIndex(i)
            else:
                self.fi_mode_combo.setCurrentIndex(1)
                m = int(s.fi_multiplier or 2)
                for i in range(self.mult_combo.count()):
                    if int(self.mult_combo.itemData(i)) == m:
                        self.mult_combo.setCurrentIndex(i)
            self.dedup_spin.setValue(float(s.fi_dedup_threshold))

            self.qa_cb.setChecked(bool(s.qa_enabled))
            mode = s.qa_mode or "auto"
            for rb, key in ((self.mode_auto, "auto"), (self.mode_detect, "detect_only"), (self.mode_manual, "manual")):
                rb.setChecked(mode == key)
            self._sync_manual()
            for key, _label in ARTIFACTS:
                v = int(round(getattr(s, f"qa_sens_{key}") * 100))
                sl, val = self._sens_sliders[key]
                sl.setValue(v)
                val.setText(f"{v}%")
            manual_set = set(s.qa_manual_artifacts or [])
            for key, cb in self._manual_checks.items():
                cb.setChecked(key in manual_set)
            self.ai_cb.setChecked(bool(s.qa_ai_repairs))
            self.report_cb.setChecked(bool(s.qa_show_report))

            self.depth_cb.setChecked(bool(s.depth_enabled))
            self._set_combo_by_data(self.depth_combo, s.depth_model)
            for i in range(self.depth_out_combo.count()):
                if self.depth_out_combo.itemData(i) == s.depth_output:
                    self.depth_out_combo.setCurrentIndex(i)

            self.ws_cb.setChecked(bool(getattr(s, "widescreen_enabled", False)))
            self._set_combo_by_data(self.ws_aspect_combo, getattr(s, "widescreen_target_aspect", "16:9"))
            self._set_combo_by_data(self.ws_mode_combo, getattr(s, "widescreen_mode", "anamorphic_smart"))
            _txt = str(getattr(s, "widescreen_outpaint_prompt", "") or "")
            if self.ws_outpaint_prompt_edit.text() != _txt:
                self.ws_outpaint_prompt_edit.setText(_txt)
            self._set_combo_by_data(
                self.ws_outpaint_res_combo, getattr(s, "widescreen_outpaint_resolution", "auto") or "auto"
            )
            self.ws_outpaint_seed_spin.setValue(int(getattr(s, "widescreen_outpaint_seed", 42) or 42))
            _ws_str = getattr(s, "widescreen_outpaint_strength", 0.5)
            self.ws_outpaint_strength_spin.setValue(0.5 if _ws_str is None else float(_ws_str))
            self.sdxl_hires_cb.setChecked(bool(getattr(s, "sdxl_hires_enabled", False)))
            self._set_combo_by_data(self.sdxl_hires_scale_combo, int(getattr(s, "sdxl_hires_scale", 1) or 1))
            _txt = str(getattr(s, "sdxl_prompt", "") or "")
            if self.sdxl_prompt_edit.text() != _txt:
                self.sdxl_prompt_edit.setText(_txt)
            _txt = str(getattr(s, "sdxl_negative", "") or "")
            if self.sdxl_negative_edit.text() != _txt:
                self.sdxl_negative_edit.setText(_txt)
            self.sdxl_denoise_spin.setValue(float(getattr(s, "sdxl_denoise", 0.30) or 0.30))
            self.sdxl_steps_spin.setValue(int(getattr(s, "sdxl_steps", 25) or 25))
            self.sdxl_cfg_spin.setValue(float(getattr(s, "sdxl_cfg", 5.0) or 5.0))
            self._set_combo_by_data(self.sdxl_tile_combo, int(getattr(s, "sdxl_tile", 1024) or 1024))
            self.sdxl_overlap_spin.setValue(int(getattr(s, "sdxl_overlap", 128) or 128))
            self.sdxl_seed_spin.setValue(int(getattr(s, "sdxl_seed", 42) or 42))
            self.opt_flow_cb.setChecked(bool(getattr(s, "optimized_flow", False)))
            self.preclean_cb.setChecked(bool(getattr(s, "preclean_enabled", False)))
            self.preclean_strength_spin.setValue(float(getattr(s, "preclean_strength", 1.0) or 1.0))
            self.lanczos_blend_spin.setValue(float(getattr(s, "sr_lanczos_blend", 0.0) or 0.0))
            self.deflicker_cb.setChecked(bool(getattr(s, "deflicker_enabled", False)))
            self.deflicker_size_spin.setValue(int(getattr(s, "deflicker_size", 10) or 10))
            self.grain_cb.setChecked(bool(getattr(s, "grain_enabled", False)))
            self.grain_strength_spin.setValue(float(getattr(s, "grain_strength", 1.5) or 1.5))

            self.face_cb.setChecked(bool(getattr(s, "face_enabled", False)))
            # Unknown/removed model names (e.g. from an older settings file) fall back to the default.
            if not self._set_combo_by_data(self.face_model_combo, getattr(s, "face_model", "codeformer")):
                self.face_model_combo.setCurrentIndex(0)
            self.face_fidelity_spin.setValue(float(getattr(s, "face_fidelity", 0.90) or 0.90))
            self.face_temporal_cb.setChecked(bool(getattr(s, "face_temporal_flow", False)))
            _fs = getattr(s, "face_temporal_smooth", 0.35)
            self.face_smooth_spin.setValue(0.35 if _fs is None else float(_fs))
            _fa = getattr(s, "face_anchor_blend", 0.15)
            self.face_anchor_spin.setValue(0.15 if _fa is None else float(_fa))
            _fp = getattr(s, "face_preclean", 1.0)
            self.face_preclean_spin.setValue(1.0 if _fp is None else float(_fp))

            self.stereo_cb.setChecked(bool(getattr(s, "stereo_enabled", False)))
            self._set_combo_by_data(self.stereo_format_combo, getattr(s, "stereo_format", "half_sbs"))
            self.stereo_sep_spin.setValue(float(getattr(s, "stereo_separation", 0.02)))
            self.stereo_conv_spin.setValue(float(getattr(s, "stereo_convergence", 0.50)))

            self.container_combo.setCurrentIndex(0 if s.container == "mp4" else 1)
            self._set_combo_by_data(self.codec_combo, s.output_codec)
            self.crf_spin.setValue(int(s.crf))
            self._set_combo_by_data(self.image_fmt_combo, getattr(s, "image_output_format", "png"))
            self.image_quality_spin.setValue(int(getattr(s, "image_quality", 95) or 95))
            self._set_combo_by_data(self.audio_out_fmt_combo, getattr(s, "audio_output_format", "m4a"))
            self.audio_cb.setChecked(bool(s.audio_passthrough))
            self.hdr_cb.setChecked(bool(getattr(s, "hdr_enabled", False)))
            self._set_combo_by_data(self.hdr_peak_combo, int(getattr(s, "hdr_peak_nits", 1000)))
            self.ideogram_cb.setChecked(bool(getattr(s, "ideogram_enabled", False)))
            self._set_combo_by_data(self.ai_edit_model_combo, getattr(s, "ai_edit_model", "ideogram") or "ideogram")
            self._ai_model_prev = self.ai_edit_model_combo.currentData() or "ideogram"
            _qg = getattr(s, "qwen_edit_guidance", 4.0)
            self.qwen_guidance_spin.setValue(4.0 if _qg is None else float(_qg))
            self._set_combo_by_data(self.qwen_azimuth_combo, getattr(s, "qwen_edit_angles_azimuth", "front view"))
            self._set_combo_by_data(self.qwen_elevation_combo,
                                    getattr(s, "qwen_edit_angles_elevation", "eye-level shot"))
            self._set_combo_by_data(self.qwen_distance_combo,
                                    getattr(s, "qwen_edit_angles_distance", "medium shot"))
            _qs = getattr(s, "qwen_edit_angles_strength", 0.9)
            self.qwen_angles_strength_spin.setValue(0.9 if _qs is None else float(_qs))
            _id_prompt = str(getattr(s, "ideogram_prompt", "") or "")
            if self.ideogram_prompt_edit.text() != _id_prompt:
                self.ideogram_prompt_edit.setText(_id_prompt)
            self._set_combo_by_data(self.ideogram_variant_combo, getattr(s, "ideogram_variant", "fp8"))
            self.ideogram_steps_spin.setValue(int(getattr(s, "ideogram_steps", 12) or 12))
            self.ideogram_seed_spin.setValue(int(getattr(s, "ideogram_seed", 0) or 0))
            self.ideogram_snapback_cb.setChecked(bool(getattr(s, "ideogram_snapback", True)))
            self.ltx_cb.setChecked(bool(getattr(s, "ltx_enabled", False)))
            self._set_combo_by_data(self.ltx_scale_combo, int(getattr(s, "ltx_scale", 2) or 2))
            self._set_combo_by_data(self.ltx_mode_combo, getattr(s, "ltx_upscale_mode", "refine"))
            _ltx_prompt = str(getattr(s, "ltx_refine_prompt", "") or "")
            if self.ltx_prompt_edit.text() != _ltx_prompt:
                self.ltx_prompt_edit.setText(_ltx_prompt)
            self.ltx_gentle_cb.setChecked(bool(getattr(s, "ltx_refine_gentle", True)))
            self.ltx_window_spin.setValue(int(getattr(s, "ltx_refine_window", 97) or 97))
            self.ltx_tiles_spin.setValue(int(getattr(s, "ltx_refine_tiles", 0) or 0))
            self.audio_enh_cb.setChecked(bool(getattr(s, "audio_enhance_enabled", False)))
            self._set_combo_by_data(self.audio_mode_combo, getattr(s, "audio_enhance_mode", "denoise"))
            self._set_combo_by_data(self.audio_denoise_combo, getattr(s, "audio_denoise", "rnnoise_sh"))
            self._set_combo_by_data(self.audio_sr_model_combo, getattr(s, "audio_sr_model", "basic"))
            self._set_combo_by_data(self.audio_sr_steps_combo, int(getattr(s, "audio_sr_steps", 50) or 50))
            self._set_combo_by_data(self.audio_separator_combo, getattr(s, "audio_separator", "demucs"))
            self._set_combo_by_data(self.audio_overtone_variant_combo, getattr(s, "audio_overtone_variant", "base"))
            self._set_combo_by_data(self.audio_overtone_steps_combo, int(getattr(s, "audio_overtone_steps", 2) or 2))
            _txt = str(getattr(s, "audio_source", "") or "")
            if self.audio_source_edit.text() != _txt:
                self.audio_source_edit.setText(_txt)
            self.scene_cb.setChecked(bool(s.scene_split))
            self.keep_cb.setChecked(bool(s.keep_workspace))
            self._set_combo_by_data(self.order_combo, getattr(s, "stage_order", "fi_first"))
            self._set_combo_by_data(self.backend_combo, getattr(s, "inference_backend", "auto"))

            self._sync_fi()
            self._sync_quality()
        finally:
            self._loading = False
        self._sync_face_state()
        self._sync_audio_state()
        self._sync_ideogram_state()
        self._sync_ltx_state()
        self._sync_ws_state()
        self._update_estimate()

    def collect(self) -> dict:
        """Current control values as a dict of Settings fields."""
        is_fps = self.fi_mode_combo.currentData() == "fps"
        # fi_model_combo holds the authoritative registry name (all FI models incl.
        # rife variants, gmfss, m2m, amt). Only apply the RIFE lite/balanced/heavy
        # refinement when a RIFE base model is actually selected — never remap a
        # non-RIFE pick (gmfss / m2m) based on stale quality-combo state.
        fi_model = self.fi_model_combo.currentData()
        if fi_model in _RIFE_NAMES and self.quality_combo.isEnabled():
            fi_model = RIFE_QUALITY[self.quality_combo.currentText()]
        return {
            "output_codec": self.codec_combo.currentData(),
            "crf": int(self.crf_spin.value()),
            "container": self.container_combo.currentData(),
            "image_output_format": self.image_fmt_combo.currentData(),
            "image_quality": int(self.image_quality_spin.value()),
            "ideogram_enabled": bool(self.ideogram_cb.isChecked()),
            "ai_edit_model": self.ai_edit_model_combo.currentData() or "ideogram",
            "qwen_edit_guidance": float(self.qwen_guidance_spin.value()),
            "qwen_edit_angles_azimuth": self.qwen_azimuth_combo.currentData() or "front view",
            "qwen_edit_angles_elevation": self.qwen_elevation_combo.currentData() or "eye-level shot",
            "qwen_edit_angles_distance": self.qwen_distance_combo.currentData() or "medium shot",
            "qwen_edit_angles_strength": float(self.qwen_angles_strength_spin.value()),
            "ideogram_prompt": self.ideogram_prompt_edit.text().strip(),
            "ideogram_variant": self.ideogram_variant_combo.currentData() or "fp8",
            "ideogram_steps": int(self.ideogram_steps_spin.value()),
            "ideogram_seed": int(self.ideogram_seed_spin.value()),
            "ideogram_snapback": bool(self.ideogram_snapback_cb.isChecked()),
            "ltx_enabled": bool(self.ltx_cb.isChecked()),
            "ltx_scale": int(self.ltx_scale_combo.currentData() or 2),
            "ltx_upscale_mode": self.ltx_mode_combo.currentData() or "refine",
            "ltx_refine_prompt": self.ltx_prompt_edit.text().strip(),
            "ltx_refine_gentle": bool(self.ltx_gentle_cb.isChecked()),
            "ltx_refine_window": int(self.ltx_window_spin.value()),
            "ltx_refine_tiles": int(self.ltx_tiles_spin.value()),
            "audio_output_format": self.audio_out_fmt_combo.currentData(),
            "audio_passthrough": bool(self.audio_cb.isChecked()),
            "hdr_enabled": bool(self.hdr_cb.isChecked()),
            "hdr_peak_nits": int(self.hdr_peak_combo.currentData() or 1000),
            "audio_enhance_enabled": bool(self.audio_enh_cb.isChecked()),
            "audio_enhance_mode": self.audio_mode_combo.currentData() or "denoise",
            "audio_denoise": self.audio_denoise_combo.currentData() or "rnnoise_sh",
            "audio_sr_model": self.audio_sr_model_combo.currentData() or "basic",
            "audio_sr_steps": int(self.audio_sr_steps_combo.currentData() or 50),
            "audio_separator": self.audio_separator_combo.currentData() or "demucs",
            "audio_overtone_variant": self.audio_overtone_variant_combo.currentData() or "base",
            "audio_overtone_steps": int(self.audio_overtone_steps_combo.currentData() or 2),
            "audio_source": (self.audio_source_edit.text().strip() or None),
            "scene_split": bool(self.scene_cb.isChecked()),
            "keep_workspace": bool(self.keep_cb.isChecked()),
            "stage_order": self.order_combo.currentData(),
            "fi_enabled": bool(self.fi_cb.isChecked()),
            "fi_model": fi_model,
            "fi_target_fps": float(self.fps_combo.currentData()) if is_fps else None,
            "fi_multiplier": int(self.mult_combo.currentData()) if not is_fps else None,
            "fi_dedup_threshold": float(self.dedup_spin.value()),
            "sr_enabled": bool(self.sr_cb.isChecked()),
            "sr_model": self.sr_combo.currentData(),
            "sr_scale": int(self.scale_combo.currentData()),
            "sr_passes": (
                [
                    {"model": self.sr_combo.currentData(), "scale": int(self.scale_combo.currentData())},
                    {"model": self.sr_pass2_combo.currentData(), "scale": int(self.scale_pass2_combo.currentData())},
                ]
                if self.sr_pass2_cb.isChecked()
                else [
                    {"model": self.sr_combo.currentData(), "scale": int(self.scale_combo.currentData())}
                ]
            ),
            "qa_enabled": bool(self.qa_cb.isChecked()),
            "qa_mode": (
                "auto" if self.mode_auto.isChecked()
                else "detect_only" if self.mode_detect.isChecked()
                else "manual"
            ),
            **{f"qa_sens_{k}": sl.value() / 100.0 for k, (sl, _v) in self._sens_sliders.items()},
            "qa_manual_artifacts": [k for k, cb in self._manual_checks.items() if cb.isChecked()],
            "qa_ai_repairs": bool(self.ai_cb.isChecked()),
            "qa_show_report": bool(self.report_cb.isChecked()),
            "depth_enabled": bool(self.depth_cb.isChecked()),
            "depth_model": self.depth_combo.currentData(),
            "depth_output": self.depth_out_combo.currentData(),
            "widescreen_enabled": bool(self.ws_cb.isChecked()),
            "widescreen_target_aspect": self.ws_aspect_combo.currentData(),
            "widescreen_mode": self.ws_mode_combo.currentData(),
            "widescreen_outpaint_prompt": self.ws_outpaint_prompt_edit.text().strip(),
            "widescreen_outpaint_resolution": self.ws_outpaint_res_combo.currentData() or "auto",
            "widescreen_outpaint_seed": int(self.ws_outpaint_seed_spin.value()),
            "widescreen_outpaint_strength": float(self.ws_outpaint_strength_spin.value()),
            "sdxl_hires_enabled": bool(self.sdxl_hires_cb.isChecked()),
            "sdxl_hires_scale": int(self.sdxl_hires_scale_combo.currentData() or 1),
            "sdxl_prompt": self.sdxl_prompt_edit.text().strip(),
            "sdxl_negative": self.sdxl_negative_edit.text().strip(),
            "sdxl_denoise": float(self.sdxl_denoise_spin.value()),
            "sdxl_steps": int(self.sdxl_steps_spin.value()),
            "sdxl_cfg": float(self.sdxl_cfg_spin.value()),
            "sdxl_tile": int(self.sdxl_tile_combo.currentData() or 1024),
            "sdxl_overlap": int(self.sdxl_overlap_spin.value()),
            "sdxl_seed": int(self.sdxl_seed_spin.value()),
            "optimized_flow": bool(self.opt_flow_cb.isChecked()),
            "preclean_enabled": bool(self.preclean_cb.isChecked()),
            "preclean_strength": float(self.preclean_strength_spin.value()),
            "sr_lanczos_blend": float(self.lanczos_blend_spin.value()),
            "deflicker_enabled": bool(self.deflicker_cb.isChecked()),
            "deflicker_size": int(self.deflicker_size_spin.value()),
            "grain_enabled": bool(self.grain_cb.isChecked()),
            "grain_strength": float(self.grain_strength_spin.value()),
            "face_enabled": bool(self.face_cb.isChecked()),
            "face_model": self.face_model_combo.currentData(),
            "face_fidelity": float(self.face_fidelity_spin.value()),
            "face_temporal_flow": bool(self.face_temporal_cb.isChecked()),
            "face_temporal_smooth": float(self.face_smooth_spin.value()),
            "face_anchor_blend": float(self.face_anchor_spin.value()),
            "face_preclean": float(self.face_preclean_spin.value()),
            "stereo_enabled": bool(self.stereo_cb.isChecked()),
            "stereo_format": self.stereo_format_combo.currentData(),
            "stereo_separation": float(self.stereo_sep_spin.value()),
            "stereo_convergence": float(self.stereo_conv_spin.value()),
            "inference_backend": self.backend_combo.currentData() or "auto",
        }

    # -- source info / estimate ------------------------------------------------------

    def set_source_info(self, info) -> None:  # MediaInfo | None
        self._src = info
        self._update_estimate()

    @staticmethod
    def _effective_scale(d: dict) -> int:
        """Output scale of the selected upscale passes (AI upscale passes, LTX pass, SDXL pass)."""
        scale = 1.0
        models: list[str] = []
        if d.get("sr_enabled"):
            passes = d.get("sr_passes") or [{"model": d.get("sr_model"), "scale": d.get("sr_scale")}]
            for p in passes:
                models.append(str(p.get("model") or ""))
                scale *= int(p.get("scale") or 2)
        if d.get("ltx_enabled") and "ltx25_x2" not in models:
            scale *= int(d.get("ltx_scale") or 2)
        if d.get("sdxl_hires_enabled"):
            scale *= int(d.get("sdxl_hires_scale") or 1)
        return max(1, int(round(scale)))

    def _update_estimate(self) -> None:
        info = getattr(self, "_src", None)
        if info is None:
            self.estimate_label.setText("Est. size: — (add a video)")
            return
        d = self.collect()
        scale = self._effective_scale(d)
        out_w, out_h = info.width * scale, info.height * scale
        n = estimate_output_bytes(
            src_width=info.width,
            src_height=info.height,
            src_fps=info.fps_float,
            num_frames=max(info.num_frames, 1),
            sr_enabled=scale > 1,
            sr_scale=scale,
            fi_enabled=d["fi_enabled"],
            fi_target_fps=d["fi_target_fps"],
            fi_multiplier=d["fi_multiplier"],
            codec=d["output_codec"],
            crf=int(d["crf"]),
        )
        from ..estimates import fi_ratio

        ratio = fi_ratio(d["fi_enabled"], d["fi_target_fps"], d["fi_multiplier"], info.fps_float)
        out_fps = info.fps_float * ratio
        self.estimate_label.setText(
            f"Est. size: ~{human_bytes(n)} · {out_w}×{out_h} @ {out_fps:g} fps"
        )

    # -- change plumbing ---------------------------------------------------------------

    def _on_preset(self, index: int) -> None:
        if self._loading:
            return
        key = self.preset_combo.itemData(index)
        self._update_preset_desc()
        self.preset_changed.emit(key)

    def _update_preset_desc(self) -> None:
        key = self.current_preset_key()
        self.preset_desc.setText(PRESETS.get(key, {}).get("description", ""))

    def _on_opt_flow_toggled(self, checked: bool) -> None:
        """Ticking the optimized flow mirrors its pieces in the controls (still editable)."""
        if self._loading:
            return
        if checked:
            self.preclean_cb.setChecked(True)
            self.deflicker_cb.setChecked(True)
            self.grain_cb.setChecked(True)
            self.face_temporal_cb.setChecked(True)
            if self.lanczos_blend_spin.value() <= 0.0:
                self.lanczos_blend_spin.setValue(0.20)
            orders = [self.order_combo.itemData(i) for i in range(self.order_combo.count())]
            if "sr_first" in orders:
                self.order_combo.setCurrentIndex(orders.index("sr_first"))
        self._on_change()

    def _sync_manual(self) -> None:
        manual = self.mode_manual.isChecked()
        for cb in self._manual_checks.values():
            cb.setEnabled(manual)

    def _sync_face_state(self) -> None:
        """The temporal face workflow only applies when AI face restoration is enabled."""
        on = self.face_cb.isChecked()
        for w in (self.face_temporal_cb, self.face_smooth_spin, self.face_anchor_spin, self.face_preclean_spin):
            w.setEnabled(on)

    def _sync_ws_state(self) -> None:
        """Widescreen: the outpaint prompt/seed apply to the generative outpaint modes only, the LTX
        canvas only to ltx_outpaint and the Outpaint LoRA strength only to ideogram_outpaint."""
        mode = self.ws_mode_combo.currentData() or "anamorphic_smart"
        outpaint = mode in ("ltx_outpaint", "ideogram_outpaint")
        ltx = mode == "ltx_outpaint"
        ideo = mode == "ideogram_outpaint"
        for w in (self.ws_outpaint_prompt_lbl, self.ws_outpaint_prompt_edit, self.ws_outpaint_seed_lbl,
                  self.ws_outpaint_seed_spin):
            w.setEnabled(outpaint)
        for w in (self.ws_outpaint_canvas_lbl, self.ws_outpaint_res_combo):
            w.setEnabled(ltx)
        for w in (self.ws_outpaint_strength_lbl, self.ws_outpaint_strength_spin):
            w.setEnabled(ideo)

    def _ltx_model_selected(self) -> bool:
        """True when AI upscaling is on and 'ltx25_x2' is picked as Pass 1 or Pass 2 model."""
        if not self.sr_cb.isChecked():
            return False
        return any(cb.currentData() == "ltx25_x2" for cb in (self.sr_combo, self.sr_pass2_combo))

    def _sync_ltx_state(self) -> None:
        """The LTX options apply only when the LTX pass is enabled (its checkbox or the model picker);
        Gentle / window / tiles only apply to the Refine Details mode."""
        active = bool(self.ltx_cb.isChecked()) or self._ltx_model_selected()
        refine = (self.ltx_mode_combo.currentData() or "refine") == "refine"
        for w in (self.ltx_scale_combo, self.ltx_mode_lbl, self.ltx_mode_combo,
                  self.ltx_prompt_lbl, self.ltx_prompt_edit):
            w.setEnabled(active)
        for w in (self.ltx_gentle_cb, self.ltx_window_lbl, self.ltx_window_spin,
                  self.ltx_tiles_lbl, self.ltx_tiles_spin):
            w.setEnabled(active and refine)

    def _sync_ideogram_state(self) -> None:
        """The AI image edit options only apply when the edit is enabled; Variant + snapback are
        Ideogram-4.6-only, Guidance is Qwen-Image-Edit-only, and the Multiple Angles pose combos +
        LoRA strength only apply to the qwen_angles model (which composes its own prompt)."""
        on = self.ideogram_cb.isChecked()
        model = self.ai_edit_model_combo.currentData() or "ideogram"
        is_qwen = model in ("qwen", "qwen_angles")
        is_angles = model == "qwen_angles"
        for w in (self.ai_edit_model_lbl, self.ai_edit_model_combo, self.ideogram_steps_lbl,
                  self.ideogram_steps_spin, self.ideogram_seed_lbl, self.ideogram_seed_spin):
            w.setEnabled(on)
        for w in (self.ideogram_prompt_lbl, self.ideogram_prompt_edit):
            w.setEnabled(on and not is_angles)
        for w in (self.ideogram_variant_lbl, self.ideogram_variant_combo, self.ideogram_snapback_cb):
            w.setEnabled(on and not is_qwen)
        for w in (self.qwen_guidance_lbl, self.qwen_guidance_spin):
            w.setEnabled(on and is_qwen)
        for w in (self.qwen_azimuth_lbl, self.qwen_azimuth_combo, self.qwen_elevation_lbl,
                  self.qwen_elevation_combo, self.qwen_distance_lbl, self.qwen_distance_combo,
                  self.qwen_angles_strength_lbl, self.qwen_angles_strength_spin):
            w.setEnabled(on and is_angles)
        self.qwen_angles_preview_lbl.setEnabled(on and is_angles)
        if is_angles:
            self.qwen_angles_preview_lbl.setText(
                "Prompt: " + qwen_angles_prompt(
                    self.qwen_azimuth_combo.currentData() or "front view",
                    self.qwen_elevation_combo.currentData() or "eye-level shot",
                    self.qwen_distance_combo.currentData() or "medium shot",
                )
            )
        else:
            self.qwen_angles_preview_lbl.setText("")

    def _sync_ai_model_defaults(self) -> None:
        """Switching the AI edit Model moves Steps to the new model's default while the spin still
        holds the other model's default (Ideogram 12 <-> Qwen-Image-Edit 40)."""
        new = self.ai_edit_model_combo.currentData() or "ideogram"
        prev = getattr(self, "_ai_model_prev", new)
        if new != prev:
            d_prev = _AI_EDIT_STEP_DEFAULTS.get(prev, 12)
            d_new = _AI_EDIT_STEP_DEFAULTS.get(new, 40)
            if self.ideogram_steps_spin.value() == d_prev and d_new != d_prev:
                self.ideogram_steps_spin.setValue(d_new)
            self._ai_model_prev = new

    def _on_change(self) -> None:
        if self._loading:
            return
        self._sync_manual()
        self._sync_face_state()
        self._sync_audio_state()
        self._sync_ai_model_defaults()
        self._sync_ideogram_state()
        self._sync_ltx_state()
        self._sync_ws_state()
        self._update_estimate()
        self.settings_changed.emit()

    # -- update check -----------------------------------------------------------

    def _check_updates(self) -> None:
        if self._updater is not None and self._updater.isRunning():
            return  # already checking — ignore double-clicks
        self.update_btn.setEnabled(False)
        self.update_label.setText("Checking for updates…")
        self._updater = _UpdateChecker(self)
        self._updater.done.connect(self._on_update_result)
        self._updater.start()

    def _on_update_result(self, result: UpdateResult) -> None:
        self.update_btn.setEnabled(True)
        text = result.message
        if result.status == "update_available" and result.download_url:
            text += f"\nDownload: {result.download_url}"
        self.update_label.setText(text)
