"""Logging setup: console + rotating file under the app data dir."""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def ensure_std_streams() -> None:
    """Give ``sys.stdout``/``sys.stderr`` a usable stream when there is none.

    A windowed exe (``console=False``) has no console, so both are ``None``; on
    Windows a multiprocessing-spawn child of a windowed process inherits that.
    Any library that writes to them (tqdm progress bars in the vendored SeedVR
    sampler, a bare ``print``, ``logging.StreamHandler``) then dies with
    ``'NoneType' object has no attribute 'write'``.  Pointing them at the null
    device keeps those writes harmless while the rotating file log and the GUI
    event log carry the real information.
    """
    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def setup_logging(level: str = "INFO", logfile: str | Path | None = None) -> None:
    ensure_std_streams()
    root = logging.getLogger()
    if root.handlers:  # already configured
        return
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
    root.addHandler(console)

    target = Path(logfile) if logfile else None
    if target is None:
        try:
            from .config import data_dir

            target = data_dir() / "logs" / "aive.log"
        except Exception:  # pragma: no cover - config import edge case
            target = None
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fileh = RotatingFileHandler(target, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        fileh.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(fileh)
