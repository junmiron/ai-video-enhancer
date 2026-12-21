"""Audio engine (Demucs + AudioSR in engines/venv_audio): modes, dispatch, encoding,
install checks — without the real engine."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from aive.models.downloader import DownloadError, cached_weights_path, download_model
from aive.models.registry import get_model
from aive.stages.audio import engine_audio as ea
from aive.stages.audio.enhance import MODES, AudioConfig, audio_filter_chain, enhance_audio
from aive.stages.ingest import find_ffmpeg, probe_audio


def _tone(path: Path, seconds: float = 1.0, channels: int = 2) -> Path:
    layout = "stereo" if channels == 2 else "7.1"
    subprocess.run([
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}:sample_rate=48000",
        "-af", f"pan={layout}|FL=c0|FR=c0" + ("|FC=c0|LFE=c0|BL=c0|BR=c0|SL=c0|SR=c0" if channels == 8 else ""),
        "-c:a", "pcm_f32le", str(path),
    ], check=True)
    return path


def test_audio_engine_modes_registered():
    assert "separate_sr_remix" in MODES and "separate_sr_multichannel" in MODES
    assert ea.ENGINE_AUDIO_MODES == ("separate_sr_remix", "separate_sr_multichannel")
    assert ea.AUDIOSR_MODELS == ("basic", "speech", "none")
    assert ea.STEMS == ("vocals", "drums", "bass", "other")
    cfg = AudioConfig(enabled=True, mode="separate_sr_remix")
    assert cfg.sr_model == "basic" and cfg.sr_steps == 50 and cfg.stems == ea.STEMS
    # the FFmpeg chain builder must not accept engine modes (they never use -af)
    with pytest.raises(ValueError):
        audio_filter_chain(cfg)


def test_audio_engine_not_installed_reports_setup_command(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    assert ea.audio_engine_installed() is False
    assert "setup_engines.py audio" in ea.audio_engine_hint()
    for name in ("audiosr_basic", "audiosr_speech", "demucs_htdemucs"):
        info = get_model(name, task="audio")
        assert info.kind == "engine"
        assert cached_weights_path(info) is None
        with pytest.raises(DownloadError, match="setup_engines.py audio"):
            download_model(info)
    with pytest.raises(RuntimeError, match="setup_engines.py audio"):
        ea.separate_and_enhance(_tone(tmp_path / "a.wav"), tmp_path / "out", AudioConfig(mode="separate_sr_remix"))


def test_enhance_audio_dispatches_engine_modes(tmp_path, monkeypatch):
    seen = {}

    def fake_separate(source, out_base, cfg, container="mp4"):
        seen.update(source=str(source), mode=cfg.mode, sr_model=cfg.sr_model, sr_steps=cfg.sr_steps,
                    stems=tuple(cfg.stems), container=container)
        out = Path(out_base).with_suffix(".m4a")
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(ea, "separate_and_enhance", fake_separate)
    src = _tone(tmp_path / "in.wav")
    cfg = AudioConfig(enabled=True, mode="separate_sr_multichannel", sr_model="speech", sr_steps=100,
                      stems=("vocals", "other"))
    out = enhance_audio(src, tmp_path / "enhanced", cfg, container="mkv")
    assert out == tmp_path / "enhanced.m4a"
    assert seen == dict(source=str(src), mode="separate_sr_multichannel", sr_model="speech", sr_steps=100,
                        stems=("vocals", "other"), container="mkv")
    # no audio stream -> None, engine not called
    video = tmp_path / "silent.mp4"
    subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=size=64x48:rate=5:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)], check=True)
    assert enhance_audio(video, tmp_path / "x", cfg) is None


def test_engine_audio_encode_stereo_and_multichannel(tmp_path):
    stereo = _tone(tmp_path / "st.wav", channels=2)
    m4a = ea._encode(stereo, tmp_path / "out_mp4", "mp4", 2)
    assert m4a.suffix == ".m4a"
    a = probe_audio(m4a)[0]
    assert a["codec_name"] == "aac" and int(a["channels"]) == 2 and int(a["sample_rate"]) == 48000
    flac = ea._encode(stereo, tmp_path / "out_mkv", "mkv", 2)
    assert flac.suffix == ".flac" and probe_audio(flac)[0]["codec_name"] == "flac"

    eight = _tone(tmp_path / "8ch.wav", channels=8)
    aac8 = ea._encode(eight, tmp_path / "out8_mp4", "mp4", 8)
    s = probe_audio(aac8)[0]
    assert int(s["channels"]) == 8 and s.get("channel_layout") == "7.1"
    flac8 = ea._encode(eight, tmp_path / "out8_mkv", "mkv", 8)
    s = probe_audio(flac8)[0]
    assert int(s["channels"]) == 8 and s["codec_name"] == "flac"


def test_audio_settings_round_trip():
    from aive.config import DEFAULTS, Settings

    assert DEFAULTS["audio_sr_model"] == "basic" and DEFAULTS["audio_sr_steps"] == 50
    assert DEFAULTS["audio_separator"] == "demucs"
    s = Settings(audio_enhance_enabled=True, audio_enhance_mode="separate_sr_remix",
                 audio_sr_model="speech", audio_sr_steps=100)
    assert s.audio_enhance_mode == "separate_sr_remix" and s.audio_sr_steps == 100


def test_ui_offers_audio_engine_modes(qapp):
    pytest.importorskip("PySide6")
    from aive.ui.pages.settings_page import SettingsPage

    page = SettingsPage()
    modes = [page.audio_mode_combo.itemData(i) for i in range(page.audio_mode_combo.count())]
    assert "separate_sr_remix" in modes and "separate_sr_multichannel" in modes
    sr_models = [page.audio_sr_model_combo.itemData(i) for i in range(page.audio_sr_model_combo.count())]
    assert sr_models == ["basic", "speech", "none"]
    steps = [page.audio_sr_steps_combo.itemData(i) for i in range(page.audio_sr_steps_combo.count())]
    assert 50 in steps
    seps = [page.audio_separator_combo.itemData(i) for i in range(page.audio_separator_combo.count())]
    assert seps == ["demucs", "deformer_m", "deformer_s", "deformer_paper", "deformer_paper_adv"]
    page.audio_mode_combo.setCurrentIndex(modes.index("separate_sr_multichannel"))
    page.audio_sr_model_combo.setCurrentIndex(sr_models.index("speech"))
    page.audio_sr_steps_combo.setCurrentIndex(steps.index(100))
    page.audio_separator_combo.setCurrentIndex(seps.index("deformer_m"))
    data = page.collect()
    assert data["audio_enhance_mode"] == "separate_sr_multichannel"
    assert data["audio_sr_model"] == "speech" and data["audio_sr_steps"] == 100
    assert data["audio_separator"] == "deformer_m"
    page.deleteLater()


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _load_engine_audio_helper():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_audio.py"
    spec = importlib.util.spec_from_file_location("engine_audio_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_deformer_separator_options_and_grouping():
    assert ea.DEFAULT_SEPARATOR == "demucs"
    assert ea.SEPARATORS["demucs"] == ("demucs", "")
    assert ea.SEPARATORS["deformer_m"] == ("deformer", "deformer_m.pt")
    assert set(ea.SEPARATORS) == {"demucs", "deformer_m", "deformer_s", "deformer_paper", "deformer_paper_adv"}
    assert AudioConfig(mode="separate_sr_remix").separator == "demucs"

    helper = _load_engine_audio_helper()
    assert helper.DEFORMER_STEMS == (
        "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind",
        "pitched_perc", "keys", "sitar", "sfx", "strings",
    )
    stems = {name: i + 1.0 for i, name in enumerate(helper.DEFORMER_STEMS)}  # value = i+1
    groups = helper.group_deformer_stems(stems)
    assert set(groups) == {"vocals", "drums", "bass", "other"}
    assert groups["vocals"] == 3.0 and groups["drums"] == 1.0 and groups["bass"] == 2.0
    assert groups["other"] == sum(stems[n] for n in helper.DEFORMER_STEMS if n not in ("drums", "bass", "vocals"))


def test_deformer_not_installed_hint_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    assert ea.deformer_installed() is False
    assert "setup_engines.py audio" in ea.deformer_hint()
    for name in ("deformer_m", "deformer_s", "deformer_paper", "deformer_paper_adv"):
        info = get_model(name, task="audio")
        assert info.kind == "engine" and "CC-BY-NC" in info.license
        assert cached_weights_path(info) is None


def test_separate_and_enhance_passes_separator_args(tmp_path, monkeypatch):
    import io as _io

    seen = {}

    class _FakeProc:
        def __init__(self, cmd):
            self.cmd = cmd
            self.stdout = _io.StringIO("PROGRESS 0.5 working\nPROGRESS 1.0 done\n")

        def wait(self):
            return 0

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = list(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_bytes(b"")  # placeholder wav: _encode is monkeypatched below
        return _FakeProc(cmd)

    monkeypatch.setattr(ea, "audio_engine_installed", lambda: True)
    monkeypatch.setattr(ea, "deformer_installed", lambda: True)
    monkeypatch.setattr(ea, "popen_hidden", fake_popen)
    monkeypatch.setattr(ea, "_encode", lambda wav, out_base, container, channels: Path(str(out_base) + ".m4a"))

    src = _tone(tmp_path / "in.wav")
    cfg = AudioConfig(enabled=True, mode="separate_sr_remix", separator="deformer_m", sr_steps=25)
    out = ea.separate_and_enhance(src, tmp_path / "enhanced", cfg, container="mp4")
    assert out is not None and str(out).endswith(".m4a")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--separator") + 1] == "deformer"
    assert cmd[cmd.index("--deformer-model") + 1] == "deformer_m.pt"
    assert cmd[cmd.index("--deformer-dir") + 1].endswith("deformer")
    assert cmd[cmd.index("--mode") + 1] == "remix" and cmd[cmd.index("--sr-model") + 1] == "basic"
    assert cmd[cmd.index("--steps") + 1] == "25"

    # demucs: no deformer arguments
    cfg2 = AudioConfig(enabled=True, mode="separate_sr_multichannel")
    ea.separate_and_enhance(src, tmp_path / "enhanced2", cfg2, container="mkv")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--separator") + 1] == "demucs" and "--deformer-model" not in cmd
    assert cmd[cmd.index("--mode") + 1] == "multichannel"

    # deformer selected but not installed -> clear hint, engine not started
    monkeypatch.setattr(ea, "deformer_installed", lambda: False)
    seen.clear()
    with pytest.raises(RuntimeError, match="setup_engines.py audio"):
        ea.separate_and_enhance(src, tmp_path / "enhanced3", cfg, container="mp4")
    assert not seen
