"""Model download chooser (first run, and Settings → "Download / manage models…").

Shows every model in ``assets/models/manifest.json`` grouped by task with its
download size and whether it is already cached.  "Packs" tick the same models the
app presets use.  The dialog only *selects* models; downloads are executed by the
worker process (``MainWindow`` → ``client.download(names)``) and progress is fed
back through :meth:`set_progress` / :meth:`set_done`.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..models.downloader import cached_weights_path
from ..models.registry import list_models
from .model_chooser_model import (
    MODEL_BUNDLES,
    bundle_names,
    default_selection,
    format_size,
    group_models,
    selection_total,
)


def _is_cached(info) -> bool:
    try:
        return cached_weights_path(info) is not None
    except Exception:  # noqa: BLE001 - manifest/path edge cases must not break the dialog
        return False


def _tooltip(info) -> str:
    lines = [info.name]
    if info.recommended_for:
        lines.append(info.recommended_for)
    if info.license:
        lines.append(f"License: {info.license}")
    if info.min_vram_gb:
        lines.append(f"Min VRAM: {info.min_vram_gb:g} GB")
    if info.notes:
        lines.append(info.notes)
    return "\n".join(lines)


class ModelChooserDialog(QDialog):
    """Modal-less dialog; emits ``download_requested([names])``."""

    download_requested = Signal(list)

    def __init__(self, parent=None, models=None, cached: set[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Choose models to download")
        self.setMinimumSize(760, 640)

        # engine-backed SR models (engines/ venvs) are installed by engines/setup_engines.py,
        # not downloaded here, so they are not offered in this dialog
        self._models = list(models) if models is not None else [
            m for m in list_models() if m.kind not in ("engine", "engine_file")
        ]
        self._by_name = {m.name: m for m in self._models}
        if cached is None:
            cached = {m.name for m in self._models if _is_cached(m)}
        self._cached = set(cached)

        self._checks: dict[str, QCheckBox] = {}
        self._bars: dict[str, QProgressBar] = {}
        self._status: dict[str, QLabel] = {}
        self._downloading: set[str] = set()
        self._pack_buttons: list[QPushButton] = []

        self._build()
        self._apply_defaults()
        self._refresh_total()

    # ------------------------------------------------------------------ build

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(8)

        title = QLabel("<b>Choose models to download</b>")
        title.setStyleSheet("font-size: 15pt;")
        root.addWidget(title)

        intro = QLabel(
            "Model weights come from Hugging Face / GitHub and are SHA-256 verified after download. "
            "You can skip this — any model you use later is fetched automatically on first use — "
            "and reopen this dialog any time from Settings → “Download / manage models…”. "
            "Closing this window does not stop downloads already in progress."
        )
        intro.setWordWrap(True)
        intro.setProperty("role", "muted")
        root.addWidget(intro)

        packs = QHBoxLayout()
        packs.setSpacing(6)
        packs.addWidget(QLabel("Quick select:"))
        for key, (label, _names) in MODEL_BUNDLES.items():
            btn = QPushButton(label)
            btn.setAutoDefault(False)
            btn.clicked.connect(lambda _=False, k=key: self._tick_bundle(k))
            packs.addWidget(btn)
            self._pack_buttons.append(btn)
        all_btn = QPushButton("All")
        all_btn.setAutoDefault(False)
        all_btn.clicked.connect(self._select_all)
        none_btn = QPushButton("None")
        none_btn.setAutoDefault(False)
        none_btn.clicked.connect(self._select_none)
        packs.addWidget(all_btn)
        packs.addWidget(none_btn)
        packs.addStretch(1)
        self._pack_buttons += [all_btn, none_btn]
        root.addLayout(packs)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(4, 4, 8, 4)
        lay.setSpacing(3)

        for _task, task_title, items in group_models(self._models):
            head = QLabel(task_title)
            head.setStyleSheet("font-weight: 600; margin-top: 8px;")
            lay.addWidget(head)
            for m in items:
                lay.addWidget(self._make_row(m))
        lay.addStretch(1)
        scroll.setWidget(inner)
        root.addWidget(scroll, 1)

        footer = QHBoxLayout()
        self._total_label = QLabel("")
        footer.addWidget(self._total_label, 1)
        self._close_btn = QPushButton("Close")
        self._close_btn.clicked.connect(self.accept)
        self._close_btn.setVisible(False)
        self._skip_btn = QPushButton("Skip for now")
        self._skip_btn.setAutoDefault(False)
        self._skip_btn.clicked.connect(self.reject)
        self._download_btn = QPushButton("Download selected")
        self._download_btn.setDefault(True)
        self._download_btn.clicked.connect(self._on_download)
        footer.addWidget(self._close_btn)
        footer.addWidget(self._skip_btn)
        footer.addWidget(self._download_btn)
        root.addLayout(footer)

    def _make_row(self, m) -> QWidget:
        row_w = QWidget()
        row = QHBoxLayout(row_w)
        row.setContentsMargins(6, 0, 0, 0)
        row.setSpacing(8)

        cb = QCheckBox(f"{m.name}   ·   {format_size(getattr(m, 'size_bytes', 0))}")
        cb.setToolTip(_tooltip(m))
        cb.toggled.connect(self._refresh_total)
        if m.name in self._cached:
            cb.setChecked(True)
            cb.setEnabled(False)
            cb.setText(cb.text() + "   ✓ downloaded")
        status = QLabel("")
        status.setProperty("role", "muted")
        status.setMinimumWidth(110)
        status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        bar = QProgressBar()
        bar.setFixedWidth(150)
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setVisible(False)

        row.addWidget(cb, 1)
        row.addWidget(status)
        row.addWidget(bar)
        self._checks[m.name] = cb
        self._status[m.name] = status
        self._bars[m.name] = bar
        return row_w

    # --------------------------------------------------------------- selection

    def _apply_defaults(self) -> None:
        for name in default_selection(self._models, self._cached):
            cb = self._checks.get(name)
            if cb is not None and cb.isEnabled():
                cb.setChecked(True)

    def _tick_bundle(self, key: str) -> None:
        avail = set(self._by_name)
        for name in bundle_names(key, avail):
            cb = self._checks.get(name)
            if cb is not None and cb.isEnabled():
                cb.setChecked(True)

    def _select_all(self) -> None:
        for cb in self._checks.values():
            if cb.isEnabled():
                cb.setChecked(True)

    def _select_none(self) -> None:
        for name, cb in self._checks.items():
            if cb.isEnabled():
                cb.setChecked(False)
            elif name in self._cached:
                cb.setChecked(False)

    def selected(self) -> list[str]:
        return [n for n, cb in self._checks.items() if cb.isChecked() and cb.isEnabled()]

    def _refresh_total(self) -> None:
        if not hasattr(self, "_total_label"):
            return
        if self._downloading:
            self._total_label.setText(f"Downloading {len(self._downloading)} model(s)…")
            self._download_btn.setEnabled(False)
            return
        names = self.selected()
        count, total = selection_total(self._by_name, names)
        if count == 0:
            self._total_label.setText("No models selected")
        else:
            self._total_label.setText(f"{count} model(s) selected  ·  {format_size(total)}")
        self._download_btn.setEnabled(count > 0)

    # --------------------------------------------------------------- downloads

    def _on_download(self) -> None:
        names = self.selected()
        if not names:
            return
        self._downloading = set(names)
        for name in names:
            bar = self._bars.get(name)
            if bar is not None:
                bar.setValue(0)
                bar.setVisible(True)
            st = self._status.get(name)
            if st is not None:
                st.setText("queued")
        self._set_locked(True)
        self._close_btn.setVisible(True)
        self._close_btn.setEnabled(False)
        self.download_requested.emit(list(names))
        self._refresh_total()

    def _set_locked(self, locked: bool) -> None:
        for btn in self._pack_buttons:
            btn.setEnabled(not locked)
        for name, cb in self._checks.items():
            if name in self._cached and not cb.isEnabled():
                continue  # stays disabled/done
            cb.setEnabled(not locked)
        self._skip_btn.setEnabled(not locked)
        if locked:
            self._download_btn.setEnabled(False)

    def set_progress(self, name: str, frac: float) -> None:
        """Called from MainWindow on worker ``model_download_progress`` events."""
        bar = self._bars.get(name)
        if bar is None:
            return
        bar.setVisible(True)
        bar.setValue(int(max(0.0, min(1.0, float(frac))) * 100))
        st = self._status.get(name)
        if st is not None and st.text() in ("queued", ""):
            st.setText("downloading…")

    def set_done(self, name: str, ok: bool, error: str = "") -> None:
        """Called from MainWindow on worker ``download_done`` events."""
        bar = self._bars.get(name)
        if bar is not None:
            bar.setVisible(False)
            bar.setValue(100 if ok else 0)
        st = self._status.get(name)
        cb = self._checks.get(name)
        if ok:
            self._cached.add(name)
            if st is not None:
                st.setText("✓ downloaded")
            if cb is not None:
                cb.setChecked(True)
                cb.setEnabled(False)
                if "downloaded" not in cb.text():
                    cb.setText(cb.text() + "   ✓ downloaded")
        elif st is not None:
            st.setText("✗ failed")
            st.setToolTip(error[:400])
        self._downloading.discard(name)
        if not self._downloading:
            self._set_locked(False)
            self._close_btn.setEnabled(True)
            self._refresh_total()
