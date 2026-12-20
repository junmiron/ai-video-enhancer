"""Tests for the bounded-RAM frame spool used between pipeline stages."""
import numpy as np
import pytest

from aive.core.frame_spool import FrameSpool


def _frames(n, h=8, w=10, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(h, w, 3)).astype(np.uint8) for _ in range(n)]


def test_round_trip_preserves_frames_and_order(tmp_path):
    frames = _frames(5, h=12, w=16)
    spool = FrameSpool(tmp_path / "seg.raw", width=16, height=12)

    assert spool.write(iter(frames)) == 5
    assert spool.count == 5
    assert spool.path.exists()

    out = list(spool)
    assert len(out) == 5
    for original, loaded in zip(frames, out):
        assert loaded.shape == (12, 16, 3)
        assert np.array_equal(original, loaded)

    spool.close()
    assert not spool.path.exists()


def test_read_arrays_are_writable_and_independent(tmp_path):
    frames = _frames(2, h=4, w=5)
    spool = FrameSpool(tmp_path / "seg.raw", width=5, height=4)
    spool.write(iter(frames))
    loaded = list(spool)
    loaded[0][0, 0, 0] = (int(loaded[0][0, 0, 0]) + 1) % 256  # must not raise (read-only buffer)
    assert loaded[0].flags.writeable
    spool.close()


def test_empty_stream_writes_zero_frames(tmp_path):
    spool = FrameSpool(tmp_path / "empty.raw", width=4, height=4)
    assert spool.write(iter([])) == 0
    assert list(spool) == []
    spool.close()


def test_wrong_shape_or_dtype_raises(tmp_path):
    spool = FrameSpool(tmp_path / "bad.raw", width=10, height=8)
    with pytest.raises(ValueError):
        spool.write(iter([np.zeros((8, 9, 3), dtype=np.uint8)]))
    with pytest.raises(ValueError):
        spool.write(iter([np.zeros((8, 10, 3), dtype=np.float32)]))
    spool.close()


def test_truncated_spool_raises(tmp_path):
    spool = FrameSpool(tmp_path / "trunc.raw", width=10, height=8)
    spool.write(iter(_frames(2, h=8, w=10)))
    # Chop a few bytes off the end -> second frame is incomplete.
    data = spool.path.read_bytes()
    spool.path.write_bytes(data[:-5])
    it = iter(spool)
    next(it)
    with pytest.raises(OSError):
        next(it)
    spool.close()
