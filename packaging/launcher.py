"""AI Video Enhancer — launcher and first-run setup.

One small executable that is both the installer and the day-to-day launcher::

    ai-video-enhancer            first run  -> provisions _internal/, starts the app (--first-run)
    ai-video-enhancer            later runs -> starts the app directly
    ai-video-enhancer --repair   rebuilds venv/app (keeps portable python + uv cache)
    ai-video-enhancer --setup-only provision, print nothing, exit 0/1/2 (automation)
    ai-video-enhancer --lock cpu force a wheel set (testing)

Layout created at the runtime dir (``--runtime-dir``)::

    Windows: [folder of the exe]\\_internal\\   (keep the exe and _internal\\ together)
    Linux:   $XDG_DATA_HOME/ai-video-enhancer/_internal   (~/.local/share/ai-video-enhancer)
             -- the Windows build ships as one .exe, Linux as one .AppImage; the AppImage
             mount is read-only, so the runtime goes to the user's data dir.

    _internal/
        uv.exe | uv            uv 0.13.7 (bundled in the exe/AppImage, copied out once)
        python/                portable CPython (uv python install 3.14)
        venv/                  uv venv with the pinned wheel set
        app/                   aive/ + run_gui.py + assets/ (from the bundled app.zip)
        stamp.json             app/python/torch versions, GPU probe, wheel set used
        setup.log              provisioning log

GPU gate
--------
``nvidia-smi`` decides the wheel set:

* NVIDIA GPU with driver r580+ -> ``requirements-cu132.lock`` (torch 2.12.1+cu132,
  torchvision+cu132, tensorrt 11.1 with its cu13 libs)
* no NVIDIA GPU -> ``requirements-cpu.lock`` — torch+cpu only; the lock contains
  **no CUDA packages at all** (no torch-cuda, no tensorrt, no onnxruntime-gpu, no
  xformers).  The app shows a "no NVIDIA GPU" banner and hides the TRT/ONNX
  backends.
* NVIDIA GPU with an older driver -> setup stops with a driver-update message;
  it never silently falls back to CPU torch on an NVIDIA machine.

Model weights are NOT downloaded here: the app opens the "Choose models to
download" dialog on first launch (see aive/ui/model_chooser.py).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path

APP_NAME = "AI Video Enhancer"
APP_VERSION = "0.2.0"
PYTHON_SERIES = "3.14"
UV_VERSION = "0.13.7"
MIN_CUDA_DRIVER_MAJOR = 580  # CUDA 13.x wheels need NVIDIA driver r580 or newer
CUDA_INDEX = "https://download.pytorch.org/whl/cu132"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_INDEX = "https://pypi.org/simple"
_IS_WIN = sys.platform == "win32"
UV_BIN_NAME = "uv.exe" if _IS_WIN else "uv"
LOCK_FILES = {
    "cu132": "requirements-cu132.lock" if _IS_WIN else "requirements-cu132-linux.lock",
    "cpu": "requirements-cpu.lock" if _IS_WIN else "requirements-cpu-linux.lock",
}

_CREATE_NO_WINDOW = 0x08000000
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200


class DriverTooOld(RuntimeError):
    """An NVIDIA GPU is present but its driver cannot run the pinned CUDA build."""

    def __init__(self, gpu: dict):
        self.gpu = gpu
        super().__init__(
            f"NVIDIA driver {gpu.get('driver')} is too old for the pinned CUDA 13.2 build "
            f"(needs r{MIN_CUDA_DRIVER_MAJOR} or newer). Update the NVIDIA driver, then retry."
        )


class SetupError(RuntimeError):
    """Provisioning failed; the message carries the last lines of the failing step."""


# --------------------------------------------------------------------------- paths


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def exe_dir() -> Path:
    """Directory that holds the exe (dev: the packaging directory).

    Windows: the exe sits in a writable folder, so ``_internal`` lives next to it.
    Linux (AppImage): the exe is inside the read-only AppImage mount -- use
    :func:`default_runtime_dir` instead (an XDG data dir).
    """
    return Path(sys.executable).resolve().parent if is_frozen() else Path(__file__).resolve().parent


def default_runtime_dir() -> Path:
    """Folder that holds ``_internal`` when ``--runtime-dir`` is not given.

    Windows: next to the exe (keep the exe and ``_internal`` together).
    Linux: ``$XDG_DATA_HOME/ai-video-enhancer`` (default ``~/.local/share/ai-video-enhancer``);
    an AppImage is a single read-only file, and this is also where the app keeps its models
    and engine venvs.
    """
    if _IS_WIN:
        return exe_dir()
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "ai-video-enhancer"


def resource_path(name: str) -> Path:
    """Locate a bundled resource (uv.exe, app.zip, lock files)."""
    base = os.environ.get("AIVE_LAUNCHER_RES")
    if base:
        p = Path(base) / name
        if p.exists():
            return p
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        p = Path(meipass) / name
        if p.exists():
            return p
    here = Path(__file__).resolve().parent
    for cand in (here / "build" / name, here / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Launcher resource missing: {name}")


def paths(internal: Path) -> dict:
    if _IS_WIN:
        venv_python = internal / "venv" / "Scripts" / "python.exe"
        venv_pythonw = internal / "venv" / "Scripts" / "pythonw.exe"
    else:
        venv_python = internal / "venv" / "bin" / "python"
        venv_pythonw = venv_python
    return {
        "internal": internal,
        "uv": internal / UV_BIN_NAME,
        "python_dir": internal / "python",
        "venv": internal / "venv",
        "venv_python": venv_python,
        "venv_pythonw": venv_pythonw,
        "app": internal / "app",
        "stamp": internal / "stamp.json",
        "log": internal / "setup.log",
    }


def site_packages_dir(venv: Path) -> Path:
    """site-packages of a venv: ``Lib/site-packages`` (Windows) or ``lib/python*/site-packages``."""
    if _IS_WIN:
        return venv / "Lib" / "site-packages"
    hits = sorted(venv.glob("lib/python*/site-packages"))
    return hits[0] if hits else venv / "lib" / "python3.14" / "site-packages"


# --------------------------------------------------------------------------- GPU gate


def probe_gpu() -> dict | None:
    """``{"name", "driver", "driver_major", "vram_gb"}`` for the first NVIDIA GPU, or None."""
    exe = shutil.which("nvidia-smi")
    if not exe and _IS_WIN:
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=_CREATE_NO_WINDOW if _IS_WIN else 0,
            stdin=subprocess.DEVNULL,
        )
    except Exception:  # noqa: BLE001 - any failure means "no usable GPU"
        return None
    if proc.returncode != 0:
        return None
    lines = (proc.stdout or "").strip().splitlines()
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    name = parts[0] if parts else "NVIDIA GPU"
    driver = parts[1] if len(parts) > 1 else ""
    try:
        vram_gb = round(float(parts[2]) / 1024.0, 1) if len(parts) > 2 and parts[2] else 0.0
    except ValueError:
        vram_gb = 0.0
    try:
        major = int(driver.split(".")[0]) if driver else 0
    except ValueError:
        major = 0
    return {"name": name, "driver": driver, "driver_major": major, "vram_gb": vram_gb}


def choose_lock(gpu: dict | None, forced: str | None = None) -> str:
    """Pick the wheel set. Raises DriverTooOld for a GPU whose driver is too old."""
    if forced in ("cu132", "cpu"):
        return forced
    if gpu is None:
        return "cpu"
    if int(gpu.get("driver_major", 0)) < MIN_CUDA_DRIVER_MAJOR:
        raise DriverTooOld(gpu)
    return "cu132"


# --------------------------------------------------------------------------- subprocess


def _child_env(internal: Path) -> dict:
    """Environment for uv: our python dir, clean progress, no inherited index/env overrides."""
    env = dict(os.environ)
    for k in (
        "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
        "UV_PYTHON", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_DEFAULT_INDEX", "UV_FIND_LINKS",
        "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_TARGET", "PIP_PREFIX",
    ):
        env.pop(k, None)
    env["UV_PYTHON_INSTALL_DIR"] = str(paths(internal)["python_dir"])
    env["UV_PYTHON_PREFERENCE"] = "only-managed"  # never pick up a system/registry Python
    env["UV_NO_PROGRESS"] = "1"
    return env


def _run(cmd: list, env: dict, log, cwd: Path | None = None) -> tuple[int, list[str]]:
    """Run a command, stream its output lines to ``log``; return (rc, last lines)."""
    cmd = [str(c) for c in cmd]
    log("$ " + " ".join(cmd))
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_CREATE_NO_WINDOW if _IS_WIN else 0,
        )
    except OSError as exc:
        log(f"  ! could not start: {exc}")
        return 127, [str(exc)]
    tail: list[str] = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip()
        if not line:
            continue
        tail.append(line)
        del tail[:-60]
        log("  " + line[:400])
    return proc.wait(), tail


# --------------------------------------------------------------------------- provisioning


def find_managed_python(python_dir: Path) -> str | None:
    """Interpreter of the uv-managed portable CPython under ``_internal/python``.

    Windows: ``cpython-*-windows-*-none/python.exe``; Linux: ``cpython-*-linux-*/bin/python3``.
    """
    if not python_dir.is_dir():
        return None
    pattern = "cpython-*-windows-*-none/python.exe" if _IS_WIN else "cpython-*/bin/python3"
    for cand in sorted(python_dir.glob(pattern)):
        if cand.is_file():
            return str(cand)
    return None


def read_stamp(internal: Path) -> dict | None:
    """Stamp dict if the runtime looks complete, else None."""
    p = paths(internal)
    if not (p["stamp"].exists() and p["venv_python"].exists() and (p["app"] / "run_gui.py").exists()):
        return None
    try:
        return json.loads(p["stamp"].read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - corrupt stamp == not provisioned
        return None


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file (used to decide whether embedded payloads changed)."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stamp_value(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def app_source_stale(internal: Path) -> bool:
    """True when the embedded app source differs from what ``_internal/app`` holds.

    Makes a new launcher exe refresh only the app layer (source + manifest) on the
    next launch: wheels and models stay untouched.
    """
    try:
        want = sha256_file(resource_path("app.zip"))
    except Exception:  # noqa: BLE001 - no app.zip (dev run): nothing to compare
        return False
    return _stamp_value(paths(internal)["app"] / ".app_zip_sha256") != want


def purge(internal: Path) -> None:
    """Drop the venv, app and stamp (keeps the portable python, uv and the uv cache)."""
    p = paths(internal)
    try:
        p["stamp"].unlink(missing_ok=True)
    except OSError:
        pass
    for key in ("venv", "app"):
        shutil.rmtree(p[key], ignore_errors=True)


_VERIFY_CODE = (
    "import json, sys, torch, cv2, PySide6, aive\n"
    "d = {'python': '.'.join(map(str, sys.version_info[:3])), 'torch': torch.__version__,"
    " 'cuda': bool(torch.cuda.is_available()),"
    " 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',"
    " 'cv2': cv2.__version__, 'pyside6': PySide6.__version__}\n"
    "try:\n"
    "    import tensorrt; d['tensorrt'] = str(getattr(tensorrt, '__version__', '') or '')\n"
    "except Exception:\n"
    "    d['tensorrt'] = None\n"
    "print('AIVE_VERIFY ' + json.dumps(d))\n"
)


def provision(
    internal: Path,
    lock: str | None = None,
    log=print,
    status=None,
    force: bool = False,
) -> dict:
    """Create/complete ``_internal`` and return the stamp dict.

    Raises DriverTooOld (GPU with an old driver) or SetupError (any failed step).
    The venv/app steps are skipped when already present unless ``force``.
    """
    st = status or (lambda _msg: None)
    p = paths(internal)
    p["internal"].mkdir(parents=True, exist_ok=True)
    env = _child_env(internal)

    # -- 1. GPU probe + wheel set ------------------------------------------------
    st("Checking GPU…")
    gpu = probe_gpu()
    lock_set = choose_lock(gpu, forced=lock)  # raises DriverTooOld
    if gpu:
        log(f"GPU: {gpu['name']}  driver {gpu['driver']}  VRAM {gpu['vram_gb']} GB")
    if lock in ("cu132", "cpu"):
        log(f"Wheel set: {lock_set} (forced by --lock)")
    elif lock_set == "cpu":
        log("No NVIDIA GPU detected -> CPU wheel set (no CUDA / TensorRT packages are installed).")
    else:
        log("Wheel set: cu132 (torch+cu132, torchvision+cu132, TensorRT 11.1)")

    # -- 2. uv ---------------------------------------------------------------------
    if not p["uv"].exists():
        st("Unpacking uv…")
        shutil.copyfile(resource_path(UV_BIN_NAME), p["uv"])
        try:
            p["uv"].chmod(0o755)
        except OSError:
            pass
        log(f"uv copied to {p['uv']}")

    # -- 3. portable python (managed by uv, inside _internal/python; never a system python) --
    py = find_managed_python(p["python_dir"])
    if py is None:
        st(f"Installing portable Python {PYTHON_SERIES}…")
        rc, tail = _run([p["uv"], "python", "install", "--no-bin", PYTHON_SERIES], env, log)
        if rc != 0:
            raise SetupError("uv python install failed:\n" + "\n".join(tail[-8:]))
        py = find_managed_python(p["python_dir"])
        if py is None:
            raise SetupError(
                f"uv python install succeeded but no Python interpreter was found under {p['python_dir']}"
            )
    log(f"python: {py}")

    # -- 4. venv ---------------------------------------------------------------------
    if force or not p["venv_python"].exists():
        if p["venv"].exists():
            shutil.rmtree(p["venv"], ignore_errors=True)
        st("Creating the virtual environment…")
        rc, tail = _run([p["uv"], "venv", "--python", py, str(p["venv"])], env, log)
        if rc != 0:
            raise SetupError("uv venv failed:\n" + "\n".join(tail[-8:]))

    # -- 5. wheels -------------------------------------------------------------------
    pkg_dir = site_packages_dir(p["venv"])
    marker = pkg_dir / ".aive_wheel_set"
    lock_name = LOCK_FILES[lock_set]
    lock_path = resource_path(lock_name)
    want_marker = f"{lock_set}|{sha256_file(lock_path)}"
    have = _stamp_value(marker)
    if force or have != want_marker:
        index = CUDA_INDEX if lock_set == "cu132" else CPU_INDEX
        st("Installing Python packages (first run downloads several GB)…")
        rc, tail = _run(
            [
                p["uv"], "pip", "install",
                "--python", p["venv_python"],
                "--index-strategy", "unsafe-best-match",
                "--index-url", index,
                "--extra-index-url", PYPI_INDEX,
                "-r", lock_path,
            ],
            env, log, cwd=p["internal"],
        )
        if rc != 0:
            raise SetupError(f"uv pip install failed (lock {lock_name}):\n" + "\n".join(tail[-12:]))
        marker.write_text(want_marker + "\n", encoding="utf-8")
        log(f"installed wheel set {lock_set}")

    # -- 6. app source (re-extracted whenever the embedded app.zip changes) -----------
    app_zip = resource_path("app.zip")
    app_stamp = p["app"] / ".app_zip_sha256"
    want_app = sha256_file(app_zip)
    if force or not (p["app"] / "run_gui.py").exists() or _stamp_value(app_stamp) != want_app:
        st("Unpacking the app…")
        if p["app"].exists():
            shutil.rmtree(p["app"], ignore_errors=True)
        with zipfile.ZipFile(app_zip) as zf:
            zf.extractall(p["app"])
        app_stamp.write_text(want_app + "\n", encoding="utf-8")

    # -- 7. verify -------------------------------------------------------------------
    st("Verifying the installation…")
    rc, tail = _run([p["venv_python"], "-c", _VERIFY_CODE], env, log, cwd=p["app"])
    info: dict = {}
    for line in tail:
        if line.startswith("AIVE_VERIFY "):
            try:
                info = json.loads(line[len("AIVE_VERIFY "):])
            except Exception:  # noqa: BLE001
                info = {}
    if rc != 0 or "torch" not in info:
        raise SetupError("verification import failed:\n" + "\n".join(tail[-12:]))

    if lock_set == "cu132" and not info.get("cuda"):
        # CUDA wheels installed but CUDA cannot initialise: driver/runtime problem.
        raise SetupError(
            "PyTorch CUDA wheels were installed but CUDA is not available "
            f"(torch {info.get('torch')}, driver {gpu.get('driver') if gpu else '?'}). "
            "Update the NVIDIA driver and retry."
        )
    if lock_set == "cpu" and info.get("cuda"):
        log("note: CPU wheel set selected but CUDA reports available (unexpected; stamp records cuda=true)")

    stamp = {
        "app_version": APP_VERSION,
        "python": info.get("python", ""),
        "lock": lock_set,
        "cuda": bool(info.get("cuda")),
        "torch": info.get("torch", ""),
        "tensorrt": info.get("tensorrt"),
        "cv2": info.get("cv2", ""),
        "pyside6": info.get("pyside6", ""),
        "gpu": gpu,
        "uv": UV_VERSION,
        "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    p["stamp"].write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    log(f"verified: torch {stamp['torch']} cuda={stamp['cuda']} python {stamp['python']}")
    return stamp


# --------------------------------------------------------------------------- launching


def launch_app(internal: Path, first_run: bool = False) -> int:
    """Start the app from the provisioned runtime (detached). Returns 0 on spawn."""
    p = paths(internal)
    exe = p["venv_pythonw"] if p["venv_pythonw"].exists() else p["venv_python"]
    args = [str(exe), str(p["app"] / "run_gui.py")]
    if first_run:
        args.append("--first-run")
    if _IS_WIN:
        subprocess.Popen(
            args,
            cwd=str(p["app"]),
            creationflags=_DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW,
            close_fds=True,
            stdin=subprocess.DEVNULL,
        )
    else:
        subprocess.Popen(
            args,
            cwd=str(p["app"]),
            start_new_session=True,
            close_fds=True,
            stdin=subprocess.DEVNULL,
        )
    return 0


# --------------------------------------------------------------------------- Tk setup window


def _make_file_logger(log_path: Path, echo=None):
    """Logger that appends to setup.log and (optionally) echoes via ``echo``."""

    def _log(msg: str) -> None:
        try:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now().strftime('%H:%M:%S')} {msg}\n")
        except OSError:
            pass
        if echo is not None:
            try:
                echo(msg)
            except Exception:  # noqa: BLE001
                pass

    return _log


def run_gui_setup(internal: Path, lock: str | None, auto_launch: bool, force: bool) -> int:
    """Tk window: progress + log, Retry on failure; launches the app when done."""
    import tkinter as tk
    from tkinter import scrolledtext, ttk

    p = paths(internal)
    p["internal"].mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    root.title(f"{APP_NAME} — setup")
    root.geometry("720x480")
    root.minsize(600, 380)

    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)

    title = ttk.Label(
        frame,
        text="Setting up AI Video Enhancer",
        font=("Segoe UI", 14, "bold") if _IS_WIN else ("DejaVu Sans", 14, "bold"),
    )
    title.pack(anchor="w")
    hint = ttk.Label(
        frame,
        text=(
            "The first run creates the runtime folder (_internal: portable Python, "
            "PyTorch / TensorRT wheels, app files). This downloads several GB and can take a few minutes. "
            "Models are chosen inside the app afterwards."
        ),
        wraplength=660,
        justify="left",
    )
    hint.pack(anchor="w", pady=(4, 10))

    status_var = tk.StringVar(value="Starting…")
    status_lbl = ttk.Label(frame, textvariable=status_var)
    status_lbl.pack(anchor="w")
    bar = ttk.Progressbar(frame, mode="indeterminate")
    bar.pack(fill="x", pady=(4, 8))

    logbox = scrolledtext.ScrolledText(
        frame, height=14, font=("Consolas", 9) if _IS_WIN else ("DejaVu Sans Mono", 9), state="disabled"
    )
    logbox.pack(fill="both", expand=True)

    btns = ttk.Frame(frame)
    btns.pack(fill="x", pady=(10, 0))
    retry_btn = ttk.Button(btns, text="Retry", state="disabled")
    open_btn = ttk.Button(btns, text="Open AI Video Enhancer", state="disabled")
    quit_btn = ttk.Button(btns, text="Quit", command=root.destroy)
    quit_btn.pack(side="right")
    open_btn.pack(side="right", padx=(0, 6))
    retry_btn.pack(side="left")

    q: queue.Queue = queue.Queue()
    state = {"running": False, "ok": False}
    first_provisioning = read_stamp(internal) is None

    def _append_log(text: str) -> None:
        logbox.configure(state="normal")
        logbox.insert("end", text + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")

    log = _make_file_logger(p["log"], echo=lambda m: q.put(("log", m)))

    def _worker() -> None:
        try:
            stamp = provision(internal, lock=lock, log=log, status=lambda m: q.put(("status", m)), force=force)
            q.put(("done", stamp))
        except DriverTooOld as exc:
            q.put(("driver", str(exc)))
        except SetupError as exc:
            q.put(("error", str(exc)))
        except Exception as exc:  # noqa: BLE001 - show every failure in the window
            log(f"unexpected error: {exc!r}")
            q.put(("error", f"Unexpected error: {exc}"))

    def _start() -> None:
        state["running"] = True
        state["ok"] = False
        status_var.set("Starting…")
        retry_btn.configure(state="disabled")
        open_btn.configure(state="disabled")
        bar.start(12)
        threading.Thread(target=_worker, daemon=True).start()

    def _on_retry() -> None:
        _append_log("--- retry ---")
        _start()

    def _on_open() -> None:
        try:
            # --first-run opens the model chooser, but only on the very first install
            launch_app(internal, first_run=first_provisioning)
        except Exception as exc:  # noqa: BLE001
            status_var.set(f"Could not start the app: {exc}")

    retry_btn.configure(command=_on_retry)
    open_btn.configure(command=lambda: (_on_open(), root.destroy()))

    def _poll() -> None:
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "log":
                    _append_log(payload)
                elif kind == "status":
                    status_var.set(payload)
                elif kind == "done":
                    state["running"] = False
                    bar.stop()
                    status_var.set("Setup complete.")
                    _append_log("Setup complete.")
                    if auto_launch:
                        _on_open()
                        root.after(200, root.destroy)
                    else:
                        state["ok"] = True
                        open_btn.configure(state="normal")
                        retry_btn.configure(state="disabled")
                elif kind in ("driver", "error"):
                    state["running"] = False
                    bar.stop()
                    status_var.set(payload.splitlines()[0])
                    _append_log(payload)
                    retry_btn.configure(state="normal")
        except queue.Empty:
            pass
        root.after(150, _poll)

    root.after(150, _poll)
    root.after(50, _start)
    root.mainloop()
    return 0


# --------------------------------------------------------------------------- CLI


def _print(msg: str) -> None:
    if sys.stdout is not None:  # windowed exe: sys.stdout is None
        try:
            print(msg, flush=True)
        except Exception:  # noqa: BLE001
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai-video-enhancer", description=f"{APP_NAME} launcher / setup")
    parser.add_argument("--setup-only", action="store_true", help="provision _internal and exit (no window, no app)")
    parser.add_argument("--no-launch", action="store_true", help="after setup, do not start the app")
    parser.add_argument("--repair", action="store_true", help="discard venv/app/stamp and provision again")
    parser.add_argument("--lock", choices=["cu132", "cpu"], default=None, help="force a wheel set (testing)")
    parser.add_argument(
        "--runtime-dir",
        default=None,
        help="directory that holds _internal (default: next to the exe on Windows, "
        "~/.local/share/ai-video-enhancer on Linux)",
    )
    args = parser.parse_args(argv)

    internal = (Path(args.runtime_dir) if args.runtime_dir else default_runtime_dir()) / "_internal"
    if args.repair:
        purge(internal)

    if args.setup_only:
        log = _make_file_logger(paths(internal)["log"], echo=_print)
        try:
            stamp = provision(internal, lock=args.lock, log=log, force=args.repair)
        except DriverTooOld as exc:
            log(f"ERROR: {exc}")
            return 2
        except Exception as exc:  # noqa: BLE001
            log(f"ERROR: {exc}")
            return 1
        log("OK: " + json.dumps(stamp))
        return 0

    if read_stamp(internal) is not None and not args.repair:
        if app_source_stale(internal):
            # A newer launcher carries a newer app source: refresh _internal\app
            # (fast: wheels are skipped) and then start the app.
            if args.no_launch:
                provision(internal, lock=args.lock, log=_make_file_logger(paths(internal)["log"], echo=_print))
                return 0
            return run_gui_setup(internal, lock=args.lock, auto_launch=True, force=False)
        return launch_app(internal, first_run=False)

    try:
        return run_gui_setup(internal, lock=args.lock, auto_launch=not args.no_launch, force=args.repair)
    except Exception as exc:  # noqa: BLE001 - no tkinter / headless
        log = _make_file_logger(paths(internal)["log"], echo=_print)
        log(f"GUI setup unavailable ({exc}); running in --setup-only mode")
        try:
            provision(internal, lock=args.lock, log=log, force=args.repair)
        except Exception as exc2:  # noqa: BLE001
            log(f"ERROR: {exc2}")
            return 1
        return 0 if args.no_launch else launch_app(internal, first_run=True)


if __name__ == "__main__":
    sys.exit(main())
