"""Engine-backed SR models (RelayVSR / VOSR / Kandinsky / LTX-2.5): registry wiring,
framed-pipe runner and stage integration — all without the real engines."""
from __future__ import annotations

import struct
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from aive.models.downloader import DownloadError, cached_weights_path, download_model
from aive.models.registry import get_model, load_manifest
from aive.stages.upscale import engine_runner as er
from aive.stages.upscale.stage import SRPassConfig, UpscaleConfig, UpscaleStage


def test_engine_models_registered_in_manifest():
    manifest = load_manifest()
    for name, spec in er.ENGINE_SPECS.items():
        info = get_model(name, task="sr")
        assert info.kind in ("engine", "engine_file")
        assert info.kind == ("engine_file" if spec.kind == "file" else "engine")
        assert info.urls == [] or not info.urls
        assert manifest[name].task == "sr"
    assert er.ENGINE_SPECS["relayvsr_x4"].scale == 4
    assert er.ENGINE_SPECS["vosr_x2"].scale == 2
    assert er.ENGINE_SPECS["kandinsky_x2"].scale == 2 and er.ENGINE_SPECS["kandinsky_x4"].scale == 4
    assert er.ENGINE_SPECS["kandinsky_imagesr_x2"].scale == 2 and er.ENGINE_SPECS["kandinsky_imagesr_x4"].scale == 4
    assert er.ENGINE_SPECS["kandinsky_imagesr_x2"].engine == "kandinsky_imagesr"
    assert er.ENGINE_SPECS["ltx25_x2"].kind == "file"


def test_engines_dir_env_override_and_shipped_helpers(tmp_path, monkeypatch):
    assert er._helper("engine_stream.py").exists()  # adapters ship with the app
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "eng"))
    assert er.engines_dir() == tmp_path / "eng"
    monkeypatch.delenv("AIVE_ENGINES_DIR")
    assert er.engines_dir().name == "engines"


def test_engine_not_installed_reports_setup_command(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    assert er.engine_installed("relayvsr_x4") is False
    hint = er.engine_hint("relayvsr_x4")
    assert "setup_engines.py relayvsr" in hint
    info = get_model("relayvsr_x4", task="sr")
    assert cached_weights_path(info) is None
    with pytest.raises(DownloadError, match="setup_engines.py relayvsr"):
        download_model(info)
    with pytest.raises(RuntimeError, match="setup_engines.py relayvsr"):
        er.EngineStreamRunner("relayvsr_x4", 64, 48, 4)
    # Kandinsky ImageSR shares the Kandinsky venv / installer
    assert er.engine_venv("kandinsky_imagesr") == "kandinsky"
    assert er.engine_python("kandinsky_imagesr") == er.engine_python("kandinsky")
    assert "setup_engines.py kandinsky" in er.engine_hint("kandinsky_imagesr_x4")
    assert er.engine_installed("kandinsky_imagesr_x4") is False
    with pytest.raises(RuntimeError, match="setup_engines.py kandinsky"):
        er.EngineStreamRunner("kandinsky_imagesr_x4", 64, 48, 4)


def test_engine_output_dims_follow_native_scale(monkeypatch, tmp_path):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    stage = UpscaleStage(UpscaleConfig(enabled=True, model="vosr_x2", scale=2,
                                       passes=[SRPassConfig(model="vosr_x2", scale=2)]))

    class Ctx:
        width, height = 100, 50

    assert stage.output_dims(Ctx()) == (200, 100)
    stage2 = UpscaleStage(UpscaleConfig(enabled=True, model="relayvsr_x4", scale=4,
                                        passes=[SRPassConfig(model="relayvsr_x4", scale=4)]))
    assert stage2.output_dims(Ctx()) == (400, 200)


_ECHO_ENGINE = textwrap.dedent(
    """
    import struct, sys
    import numpy as np
    END = 0
    QUIT = 0xFFFFFFFF
    w, h, u = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    inp, out = sys.stdin.buffer, sys.stdout.buffer

    def read_exact(n):
        buf = b""
        while len(buf) < n:
            part = inp.read(n - len(buf))
            if not part:
                return None
            buf += part
        return buf

    while True:
        hdr = read_exact(4)
        if hdr is None:
            break
        (size,) = struct.unpack("<I", hdr)
        if size == QUIT:
            break
        if size == END:
            out.write(struct.pack("<I", END)); out.flush(); continue
        data = read_exact(size)
        if data is None:
            break
        frame = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        big = np.repeat(np.repeat(frame, u, axis=0), u, axis=1)
        payload = np.ascontiguousarray(big).tobytes()
        out.write(struct.pack("<I", len(payload))); out.write(payload); out.flush()
    """
)


def _fake_engine_env(tmp_path: Path, monkeypatch):
    """Point the runner at a tiny python script that echoes frames upscaled by repetition."""
    script = tmp_path / "echo_engine.py"
    script.write_text(_ECHO_ENGINE, encoding="utf-8")
    app = tmp_path / "app"
    app.mkdir()

    class _FakePython:
        """Path-like that runs the echo script instead of the real helper."""

    def fake_python(engine):
        return Path(sys.executable)

    def fake_installed(name):
        return True

    monkeypatch.setattr(er, "engine_python", fake_python)
    monkeypatch.setattr(er, "engine_app_dir", lambda engine: app)
    monkeypatch.setattr(er, "engine_installed", fake_installed)
    # EngineStreamRunner passes --engine/--w/--h/--u to the helper; replace the helper
    # invocation with a wrapper that runs the echo script with (w, h, u).
    real_helper = er._helper

    def fake_helper(name):
        wrapper = tmp_path / "wrapper.py"
        wrapper.write_text(
            "import runpy, sys\n"
            "args = sys.argv[1:]\n"
            "w = args[args.index('--w') + 1]; h = args[args.index('--h') + 1]; u = args[args.index('--u') + 1]\n"
            f"sys.argv = [{str(script)!r}, w, h, u]\n"
            f"runpy.run_path({str(script)!r}, run_name='__main__')\n",
            encoding="utf-8",
        )
        return wrapper

    monkeypatch.setattr(er, "_helper", fake_helper)
    return real_helper


def test_stream_runner_framed_protocol_and_reuse(tmp_path, monkeypatch):
    _fake_engine_env(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    w, h = 8, 6
    runner = er.EngineStreamRunner("relayvsr_x4", w, h, 4)
    try:
        for stream in range(2):  # second stream proves the process is reused after END
            frames = [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(3)]
            out = list(runner.stream(iter(frames)))
            assert len(out) == 3
            for src, dst in zip(frames, out):
                assert dst.shape == (h * 4, w * 4, 3) and dst.dtype == np.uint8
                assert np.array_equal(dst[::4, ::4], src)
    finally:
        runner.close()
    assert runner.proc.poll() is not None


def test_engine_pass_through_upscale_stage(tmp_path, monkeypatch):
    _fake_engine_env(tmp_path, monkeypatch)
    w, h = 8, 6
    stage = UpscaleStage(UpscaleConfig(enabled=True, model="vosr_x2", scale=2,
                                       passes=[SRPassConfig(model="vosr_x2", scale=2)]))

    class Ctx:
        width, height, control = w, h, None

    frames = [np.full((h, w, 3), i * 40, dtype=np.uint8) for i in range(4)]
    out = list(stage.process(iter(frames), Ctx()))
    assert len(out) == 4 and out[0].shape == (h * 2, w * 2, 3)
    assert ("vosr_x2", w, h) in stage._engine_runners
    stage.unload()
    assert stage._engine_runners == {}


def test_engine_pass_resizes_to_requested_target(tmp_path, monkeypatch):
    """Engine runs at its native scale; a different target is one LANCZOS resize."""
    _fake_engine_env(tmp_path, monkeypatch)
    w, h = 8, 6
    stage = UpscaleStage(UpscaleConfig(enabled=True, model="vosr_x2", scale=4,
                                       passes=[SRPassConfig(model="vosr_x2", scale=4)]))

    class Ctx:
        width, height, control = w, h, None

    out = list(stage.process(iter([np.zeros((h, w, 3), dtype=np.uint8)]), Ctx()))
    assert len(out) == 1 and out[0].shape == (h * 4, w * 4, 3)
    stage.unload()


def _load_engine_stream_helper():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_stream.py"
    spec = importlib.util.spec_from_file_location("engine_stream_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeIO:
    """In-memory FramedIO stand-in for the Kandinsky clip loop."""

    def __init__(self, msgs):
        self.msgs = list(msgs)
        self.frames = []
        self.ends = 0

    def read_msg(self):
        return self.msgs.pop(0) if self.msgs else 0xFFFFFFFF

    def write_frame(self, payload):
        self.frames.append(np.frombuffer(payload, dtype=np.uint8).copy())

    def write_end(self):
        self.ends += 1


def test_kandinsky_clip_loop_serves_multiple_streams_with_crossfade():
    es = _load_engine_stream_helper()
    H, W = 4, 4

    def frame(v):
        return np.full((H, W, 3), v, dtype=np.uint8)

    # stream 1: 11 frames -> clip of 9 (writes 7, holds 2) + tail clip of 4 (cross-fade 2 + 2)
    # stream 2: 5 frames -> one clip; the loop must survive END and serve the second stream
    msgs = [frame(v).tobytes() for v in range(11)] + [0]
    msgs += [frame(v).tobytes() for v in (100, 101, 102, 103, 104)] + [0]
    io = _FakeIO(msgs)
    es.stream_kandinsky_clips(io, lambda frames: np.stack(frames), H, W, L=9, O=2)
    assert io.ends == 2
    vals = [int(f[0]) for f in io.frames]  # flat RGB24 payload: every byte has the frame value
    assert vals == list(range(11)) + [100, 101, 102, 103, 104]
    assert all(f.size == H * W * 3 for f in io.frames)


def test_kandinsky_clip_loop_short_stream_and_quit():
    es = _load_engine_stream_helper()
    H, W = 4, 4
    msgs = [np.full((H, W, 3), v, dtype=np.uint8).tobytes() for v in (5, 6, 7)] + [0]
    io = _FakeIO(msgs)  # then QUIT (default when messages run out)
    es.stream_kandinsky_clips(io, lambda frames: np.stack(frames), H, W, L=9, O=2)
    assert io.ends == 1
    assert [int(f[0]) for f in io.frames] == [5, 6, 7]
