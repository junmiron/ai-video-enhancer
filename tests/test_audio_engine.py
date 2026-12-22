"""Audio engine (Demucs + AudioSR in engines/venv_audio): modes, dispatch, encoding,
install checks — without the real engine."""
from __future__ import annotations

import os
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
    assert "separate_sr_remix" in MODES and "separate_sr_multichannel" in MODES and "overtone" in MODES
    assert ea.ENGINE_AUDIO_MODES == ("separate_sr_remix", "separate_sr_multichannel", "overtone")
    assert ea.AUDIOSR_MODELS == ("basic", "speech", "none")
    assert ea.STEMS == ("vocals", "drums", "bass", "other")
    assert ea.OVERTONE_VARIANTS == ("base", "small") and ea.OVERTONE_STEPS == (1, 2, 4, 8)
    cfg = AudioConfig(enabled=True, mode="separate_sr_remix")
    assert cfg.sr_model == "basic" and cfg.sr_steps == 50 and cfg.stems == ea.STEMS
    ocfg = AudioConfig(enabled=True, mode="overtone")
    assert ocfg.overtone_variant == "base" and ocfg.overtone_steps == 2
    # the FFmpeg chain builder must not accept engine modes (they never use -af)
    with pytest.raises(ValueError):
        audio_filter_chain(cfg)
    with pytest.raises(ValueError):
        audio_filter_chain(ocfg)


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

    def fake_separate(source, out_base, cfg, container="mp4", **kwargs):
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


def _load_overtone_helper():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_overtone.py"
    spec = importlib.util.spec_from_file_location("engine_overtone_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_overtone_not_installed_hint_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    assert ea.overtone_installed() is False
    assert "setup_engines.py overtone" in ea.overtone_hint()
    for name in ("overtone_base", "overtone_small"):
        info = get_model(name, task="audio")
        assert info.kind == "engine" and "Apache-2.0" in info.license
        assert cached_weights_path(info) is None
        with pytest.raises(DownloadError, match="setup_engines.py overtone"):
            download_model(info)
    with pytest.raises(RuntimeError, match="setup_engines.py overtone"):
        ea.separate_and_enhance(_tone(tmp_path / "a.wav"), tmp_path / "out", AudioConfig(mode="overtone"))


def test_overtone_restore_builds_command(tmp_path, monkeypatch):
    import io as _io

    seen = {}

    class _FakeProc:
        def __init__(self, cmd):
            self.cmd = cmd
            self.stdout = _io.StringIO("PROGRESS 0.5 enhancing\nPROGRESS 1.0 done\n")

        def wait(self):
            return 0

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = list(cmd)
        seen["env"] = kwargs.get("env") or {}
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_bytes(b"")
        return _FakeProc(cmd)

    monkeypatch.setattr(ea, "overtone_installed", lambda: True)
    monkeypatch.setattr(ea, "popen_hidden", fake_popen)
    monkeypatch.setattr(ea, "_encode", lambda wav, out_base, container, channels: Path(str(out_base) + ".m4a"))

    src = _tone(tmp_path / "in.wav")
    cfg = AudioConfig(enabled=True, mode="overtone", overtone_variant="small", overtone_steps=4)
    out = ea.separate_and_enhance(src, tmp_path / "ovt", cfg, container="mp4")
    assert out is not None and str(out).endswith(".m4a")
    cmd = seen["cmd"]
    assert "venv_overtone" in cmd[0] and cmd[2].endswith("engine_overtone.py")
    assert cmd[cmd.index("--in") + 1] == str(src)
    assert cmd[cmd.index("--out") + 1].endswith("overtone.wav")
    assert cmd[cmd.index("--variant") + 1] == "small"
    assert cmd[cmd.index("--steps") + 1] == "4"
    assert cmd[cmd.index("--overtone-dir") + 1].endswith("overtone")
    assert "--fp16" in cmd  # cuda device in a CUDA build; harmless when cpu (no fp16 flag below)
    assert "--device" in cmd

    # default variant/steps; out-of-list steps snap to the nearest allowed value
    cfg2 = AudioConfig(enabled=True, mode="overtone", overtone_steps=100)
    ea.separate_and_enhance(src, tmp_path / "ovt2", cfg2, container="mkv")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--variant") + 1] == "base" and cmd[cmd.index("--steps") + 1] == "8"

    # invalid variant -> ValueError, engine not started
    seen.clear()
    with pytest.raises(ValueError, match="Overtone variant"):
        ea.overtone_restore(src, tmp_path / "ovt3", AudioConfig(mode="overtone", overtone_variant="huge"))
    assert not seen


def test_overtone_helper_module():
    helper = _load_overtone_helper()
    assert set(helper.OVERTONE_FILES) == {"base", "small"}
    assert helper.OVERTONE_FILES["base"] == ("overtone-base.safetensors", "overtone-base.json")
    assert helper.OVERTONE_FILES["small"] == ("overtone-small.safetensors", "overtone-small.json")
    assert helper.SR_OUT == 48000
    a = helper.parse_args(["--in", "x.mp3", "--out", "y.wav"])
    assert a.variant == "base" and a.steps == 2 and a.fp16 is False and a.seed == 42
    a = helper.parse_args(["--in", "x.mp3", "--out", "y.wav", "--variant", "small", "--steps", "4", "--fp16"])
    assert a.variant == "small" and a.steps == 4 and a.fp16 is True


def test_overtone_settings_flow_and_ui(qapp):
    from aive.config import DEFAULTS, Settings
    from aive.core.orchestrator import PipelineConfig
    from aive.ui.pages.settings_page import SettingsPage

    assert DEFAULTS["audio_overtone_variant"] == "base" and DEFAULTS["audio_overtone_steps"] == 2
    s = Settings(audio_enhance_enabled=True, audio_enhance_mode="overtone",
                 audio_overtone_variant="small", audio_overtone_steps=4)
    pc = PipelineConfig.from_settings(s)
    assert pc.audio_enhance_mode == "overtone"
    assert pc.audio_overtone_variant == "small" and pc.audio_overtone_steps == 4
    # encode-only audio settings never change the content fingerprint
    base = PipelineConfig.from_settings(Settings()).content_fingerprint()
    assert PipelineConfig.from_settings(s).content_fingerprint() == base

    page = SettingsPage()
    modes = [page.audio_mode_combo.itemData(i) for i in range(page.audio_mode_combo.count())]
    assert modes[-1] == "overtone"
    variants = [page.audio_overtone_variant_combo.itemData(i) for i in range(page.audio_overtone_variant_combo.count())]
    steps = [page.audio_overtone_steps_combo.itemData(i) for i in range(page.audio_overtone_steps_combo.count())]
    assert variants == ["base", "small"] and steps == [1, 2, 4, 8]
    page.load(s)
    assert page.audio_mode_combo.currentData() == "overtone"
    assert page.audio_overtone_variant_combo.currentData() == "small"
    assert page.audio_overtone_steps_combo.currentData() == 4
    data = page.collect()
    assert data["audio_enhance_mode"] == "overtone"
    assert data["audio_overtone_variant"] == "small" and data["audio_overtone_steps"] == 4
    page.deleteLater()


def test_overtone_audio_tab_panel(qapp):
    from aive.config import Settings
    from aive.ui.pages.home_page import HomePage

    home = HomePage()
    home.show_tab("audio")
    modes = [home.audio_full_mode_combo.itemData(i) for i in range(home.audio_full_mode_combo.count())]
    assert "overtone" in modes
    home.load(Settings(audio_enhance_enabled=True, audio_enhance_mode="denoise_upsample48k"))
    assert home.audio_overtone_variant_combo.isEnabled() is False  # gated by the mode
    home.audio_full_mode_combo.setCurrentIndex(modes.index("overtone"))
    assert home.audio_overtone_variant_combo.isEnabled() and home.audio_overtone_steps_combo.isEnabled()
    assert home.audio_denoise_combo.isEnabled() is False and home.audio_separator_combo.isEnabled() is False
    home.audio_overtone_variant_combo.setCurrentIndex(home.audio_overtone_variant_combo.findData("small"))
    home.audio_overtone_steps_combo.setCurrentIndex(home.audio_overtone_steps_combo.findData(4))
    data = home.collect()
    assert data["audio_enhance_mode"] == "overtone"
    assert data["audio_overtone_variant"] == "small" and data["audio_overtone_steps"] == 4
    home.load(Settings(audio_enhance_enabled=True, audio_enhance_mode="overtone",
                       audio_overtone_variant="small", audio_overtone_steps=8))
    assert home.audio_overtone_variant_combo.currentData() == "small"
    assert home.audio_overtone_steps_combo.currentData() == 8
    home.deleteLater()


def test_overtone_audio_only_pipeline_passes_fields(tmp_path, monkeypatch):
    """Audio-only job (Audio tab) with mode 'overtone' passes variant/steps through to the engine."""
    import shutil

    import aive.stages.audio.enhance as enh
    from aive.core.audio_pipeline import run_audio_pipeline
    from aive.core.orchestrator import PipelineConfig

    seen = {}

    def fake_enhance(source, out_base, cfg, container="mp4", **kwargs):
        seen.update(mode=cfg.mode, variant=cfg.overtone_variant, steps=cfg.overtone_steps, container=container)
        out = Path(out_base).with_suffix(".wav")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out)  # a real wav so the final encode works
        return out

    monkeypatch.setattr(enh, "enhance_audio", fake_enhance)
    src = _tone(tmp_path / "in.wav")
    cfg = PipelineConfig(audio_enhance_enabled=True, audio_enhance_mode="overtone",
                         audio_overtone_variant="small", audio_overtone_steps=4,
                         audio_output_format="flac")
    out = tmp_path / "result.flac"
    res = run_audio_pipeline("j1", src, out, cfg)
    assert seen == dict(mode="overtone", variant="small", steps=4, container="mkv")
    assert out.exists() and res["output_path"] == str(out)
    assert probe_audio(out)[0]["codec_name"] == "flac"


def test_deformer_slotwise_decode_patch_is_equivalent_and_bounded():
    """DeFormer._decode patch: one slot row at a time, readout once on the assembled batch."""
    import torch

    helper = _load_engine_audio_helper()

    class FakeReadout:
        def __init__(self):
            self.calls = []
            self.summed = []

        def __call__(self, x, sizes, sizes_in):
            self.calls.append(tuple(x.shape))
            return x * 2.0

        def forward_summed(self, x, sizes, sizes_in):
            self.summed.append(tuple(x.shape))
            return x

    B, K, C, Fr, T = 2, 12, 4, 2, 3
    fusion_shapes = []

    def fusion(x, skip):
        fusion_shapes.append(tuple(x.shape))
        return x + skip

    def up_identity(x, sizes, sizes_in):
        return x

    readout = FakeReadout()
    model = type("M", (), {})()
    model.fusions = [fusion, fusion]
    model.upsamplers = [up_identity, readout]
    skip_inner = torch.full((B, C, Fr, T), 1.0)
    skip_outer = torch.full((B, C, Fr, T), 10.0)
    model_levels = [(skip_inner, [1], [1]), (skip_outer, [1], [1])]

    decode = helper.make_slotwise_decode(FakeReadout)
    x = torch.arange(B * K * C * Fr * T, dtype=torch.float32).reshape(B * K, C, Fr, T)
    out = decode(model, x, model_levels, K)

    # every fusion sees ONE slot row (batch B), never the whole K-slot batch
    assert len(fusion_shapes) == 2 * K
    assert all(s[0] == B for s in fusion_shapes)
    # the per-slot readout runs once on the assembled [B*K, ...] batch, in (b, k) order
    assert readout.calls == [(B * K, C, Fr, T)]
    expected = torch.stack([(x[k::K] + skip_inner + skip_outer) * 2.0 for k in range(K)], dim=1).flatten(0, 1)
    assert torch.equal(out, expected)

    # single-row path (K=1) and the training probe path keep the upstream behaviour
    readout.calls.clear()
    x1 = torch.randn(B, C, Fr, T)
    out1 = decode(model, x1, model_levels, 1)
    assert readout.calls == [(B, C, Fr, T)] and torch.allclose(out1, (x1 + skip_inner + skip_outer) * 2.0)
    readout.summed.clear()
    out2 = decode(model, x1, model_levels, K, summed_readout=True)
    assert readout.summed == [(B, C, Fr, T)] and torch.allclose(out2, x1 + skip_inner + skip_outer)


def test_run_helper_cancel_kills_the_child(tmp_path):
    """Cancel must kill the engine child process (it is a separate process)."""
    import sys as _sys
    import threading
    import time

    from aive.core.jobqueue import ControlToken, PipelineCancelled

    tok = ControlToken()
    threading.Timer(0.6, tok.request_cancel).start()
    t0 = time.time()
    with pytest.raises(PipelineCancelled):
        ea._run_helper([_sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ),
                       str(tmp_path), tmp_path / "x.wav", "cancel test", control=tok)
    assert time.time() - t0 < 15  # killed promptly, not after 60 s


def test_run_helper_normal_completion_and_progress(tmp_path):
    import sys as _sys

    wav = tmp_path / "out.wav"
    cmd = [_sys.executable, "-c",
           f"open({str(wav)!r}, 'wb').write(b'x'); print('PROGRESS 0.5 half'); print('PROGRESS 1.0 done')"]
    ea._run_helper(cmd, dict(os.environ), str(tmp_path), wav, "ok test")
    assert wav.exists()
    # non-zero exit -> RuntimeError with the tail
    with pytest.raises(RuntimeError, match="rc=3"):
        ea._run_helper([_sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"], dict(os.environ),
                       str(tmp_path), tmp_path / "missing.wav", "fail test")


def test_audiosr_chunk_starts_cover_the_tail():
    helper = _load_engine_audio_helper()
    chunk, hop = int(10.24 * 48000), int(5.12 * 48000)
    assert helper._chunk_starts(1000, chunk, hop) == [0]          # shorter than one chunk
    assert helper._chunk_starts(chunk, chunk, hop) == [0]
    total = int(232.5 * 48000)
    starts = helper._chunk_starts(total, chunk, hop)
    assert starts[0] == 0 and starts[-1] + chunk == total          # tail covered exactly
    assert all(b - a <= hop for a, b in zip(starts, starts[1:]))   # never a gap
    assert all(b - a == hop for a, b in zip(starts[:-2], starts[1:-1]))
    assert len(starts) == 45                                       # 232.5 s at 5.12 s hop


def test_crossfade_chunks_blends_the_overlap_and_normalises():
    import numpy as np

    helper = _load_engine_audio_helper()
    hop, chunk, total = 8, 16, 32
    c0 = np.ones(chunk, dtype=np.float32)
    c1 = np.full(chunk, 2.0, dtype=np.float32)
    c2 = np.full(chunk, 3.0, dtype=np.float32)
    out = helper.crossfade_chunks([(0, c0), (hop, c1), (2 * hop, c2)], total, hop)
    assert out.shape == (total,)
    assert np.allclose(out[:hop], 1.0)                # first chunk alone
    assert np.allclose(out[3 * hop:], 3.0)            # last chunk alone
    assert np.all(np.diff(out[hop:2 * hop]) > 0)      # 1 -> 2 crossfade
    assert np.all(np.diff(out[2 * hop:3 * hop]) > 0)  # 2 -> 3 crossfade
    assert 1.0 < out[hop] < out[2 * hop - 1] < 2.0
    # constant chunks stay constant: the weights are normalised (no gain bump in the overlap)
    flat = helper.crossfade_chunks([(0, c0), (hop, c0)], 2 * hop, hop)
    assert np.allclose(flat, 1.0)
