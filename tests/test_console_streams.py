"""Regression tests for the windowed-exe null-stream crash.

A windowed build (console=False) has ``sys.stdout``/``sys.stderr`` None, and a
multiprocessing-spawn child (the worker) inherits that.  The vendored SeedVR
sampler draws a tqdm progress bar, which died with
``'NoneType' object has no attribute 'write'`` mid-pipeline.  These tests pin the
guard down without a GPU or the real windowed exe.
"""
from __future__ import annotations

import sys

from aive.logutil import ensure_std_streams


def test_ensure_std_streams_replaces_none(monkeypatch):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    ensure_std_streams()
    assert sys.stdout is not None and sys.stderr is not None
    print("this must not raise", file=sys.stdout)
    sys.stderr.write("nor this\n")


def test_ensure_std_streams_keeps_existing(monkeypatch):
    sentinel_out = object()
    sentinel_err = object()
    monkeypatch.setattr(sys, "stdout", sentinel_out)
    monkeypatch.setattr(sys, "stderr", sentinel_err)
    ensure_std_streams()
    assert sys.stdout is sentinel_out and sys.stderr is sentinel_err


def test_worker_main_survives_null_streams(monkeypatch):
    """worker_main must not crash when spawned with None streams (windowed parent)."""
    import queue

    from aive.ui.worker import worker_main

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    cmd_q: queue.Queue = queue.Queue()
    evt_q: queue.Queue = queue.Queue()
    cmd_q.put({"cmd": "shutdown"})  # queued first: worker_main returns right after start
    worker_main(cmd_q, evt_q)

    assert sys.stdout is not None and sys.stderr is not None


def test_seedvr_runner_disables_tqdm_without_console(monkeypatch):
    """Without usable streams the SeedVR runner must turn vendor tqdm bars off."""
    import importlib

    import tqdm

    import aive.stages.upscale._seedvr.runner as runner_mod

    orig_init = tqdm.tqdm.__init__
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    try:
        importlib.reload(runner_mod)  # re-runs the module-level guard
        bar = tqdm.tqdm(range(2))
        assert bar.disable is True
        bar.close()
    finally:
        tqdm.tqdm.__init__ = orig_init  # type: ignore[method-assign]
