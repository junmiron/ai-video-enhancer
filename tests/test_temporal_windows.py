"""Tests for sliding-window inference with linear overlap blending."""
import numpy as np
import pytest

from aive.core.temporal_windows import iter_windowed_inference


def _frames(n, value=None, h=4, w=4, step=10):
    out = []
    for i in range(n):
        v = (i * step) % 256 if value is None else value
        out.append(np.full((h, w, 3), v, dtype=np.uint8))
    return out


def test_identity_model_preserves_frames_for_many_lengths():
    """No matter how the stream splits into windows, the output equals the input."""
    for n in (1, 2, 3, 5, 6, 7, 12, 16, 17, 20, 31, 40):
        frames = _frames(n)
        out = list(iter_windowed_inference(iter(frames), lambda clip: [f.copy() for f in clip], window=6, overlap=2))
        assert len(out) == n, f"n={n}: got {len(out)} frames"
        for i, (a, b) in enumerate(zip(frames, out)):
            assert np.array_equal(a, b), f"n={n} frame {i} changed"


def test_weights_sum_to_one_in_overlaps():
    """A constant model must produce exactly that constant even across blends."""
    frames = _frames(21, step=37)
    const = np.full((4, 4, 3), 123, dtype=np.uint8)
    out = list(iter_windowed_inference(iter(frames), lambda clip: [const.copy() for _ in clip], window=8, overlap=3))
    assert len(out) == 21
    assert all(np.array_equal(o, const) for o in out)


def test_blend_is_smooth_between_differing_windows():
    """Distinct per-window constants blend monotonically across the overlap (no seam)."""
    # Model returns 0 for the first window, 200 afterwards -> the overlap must ramp.
    calls = {"n": 0}

    def run(clip):
        calls["n"] += 1
        v = 0 if calls["n"] == 1 else 200
        return [np.full((2, 2, 3), v, dtype=np.uint8) for _ in clip]

    out = list(iter_windowed_inference(iter(_frames(14)), run, window=6, overlap=2))
    assert len(out) == 14
    series = [int(o[0, 0, 0]) for o in out]
    # interior of window 0 is pure 0, interior of window 1 is pure 200
    assert series[0] == 0 and series[-1] == 200
    # the two overlap frames are strictly between (a linear crossfade, not a jump)
    overlap_vals = series[4:6]
    assert all(0 < v < 200 for v in overlap_vals), series
    assert overlap_vals[0] < overlap_vals[1], f"ramp must be monotonic: {overlap_vals}"


def test_run_receives_exactly_window_frames_and_bounded_calls():
    sizes = []

    def run(clip):
        sizes.append(len(clip))
        return [f.copy() for f in clip]

    out = list(iter_windowed_inference(iter(_frames(20)), run, window=16, overlap=4))
    assert len(out) == 20
    assert all(s == 16 for s in sizes)
    # n=20, W=16, O=4, stride=12 -> windows starting at 0 and 12 -> 2 calls.
    assert len(sizes) == 2


def test_short_tail_is_padded_and_trimmed():
    seen = {}

    def run(clip):
        seen["len"] = len(clip)
        seen["last_inputs"] = [int(f[0, 0, 0]) for f in clip]
        return [np.full_like(f, 77) for f in clip]

    frames = _frames(3, step=10)  # 0, 10, 20
    out = list(iter_windowed_inference(iter(frames), run, window=6, overlap=2))
    assert len(out) == 3
    # tail padded by repeating the last frame to fill the window
    assert seen["last_inputs"] == [0, 10, 20, 20, 20, 20]
    assert all(np.array_equal(o, np.full((4, 4, 3), 77, dtype=np.uint8)) for o in out)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        list(iter_windowed_inference(iter([]), lambda c: c, window=0, overlap=0))
    with pytest.raises(ValueError):
        list(iter_windowed_inference(iter([]), lambda c: c, window=4, overlap=4))
    with pytest.raises(ValueError):
        list(iter_windowed_inference(iter([]), lambda c: c, window=4, overlap=-1))


def test_wrong_run_output_length_raises():
    with pytest.raises(ValueError, match="returned"):
        list(iter_windowed_inference(iter(_frames(4)), lambda clip: clip[:-1], window=4, overlap=1))


def test_empty_stream_yields_nothing():
    assert list(iter_windowed_inference(iter([]), lambda c: c, window=4, overlap=1)) == []
