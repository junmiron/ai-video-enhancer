# Building the packages (Windows launcher + Linux AppImage)

Two ways to ship the app. **The launcher is the primary download**; the PyInstaller
onedir bundle stays as an offline alternative.

| Artifact | Build | Path | Size | What it is |
|---|---|---|---|---|
| **Launcher / first-run setup** (Windows, recommended) | `build_launcher.ps1` | `dist/launcher/ai-video-enhancer.exe` | ~28 MB, one file | Small exe + Tk setup window. First run creates `_internal\` next to it: portable CPython (uv), hash-pinned wheels (`requirements-cu132.lock` or `requirements-cpu.lock`), the app source; then starts the app with `--first-run` → *Choose models to download* dialog. Later runs start the app directly; `--repair` rebuilds `_internal`. |
| **Linux AppImage** (recommended) | `build_appimage.sh` (WSL/Linux) | `dist/ai-video-enhancer-<ver>-linux-x86_64.AppImage` | ~38 MB, one file | The same launcher compiled for Linux and wrapped in an AppImage (type 2). First run provisions the runtime into `~/.local/share/ai-video-enhancer/_internal` (`requirements-cu132-linux.lock` or `requirements-cpu-linux.lock`) and starts the app; later runs start it directly. |
| Offline bundle | `build.ps1` | `dist/ai-video-enhancer/` | ~5.9 GB folder | PyInstaller **onedir**: everything (Python, torch+TensorRT, Qt) inside `_internal\`; `ai-video-enhancer.exe` does not run without the folder next to it. Split ZIP parts for GitHub Releases (<2 GB each). |
| Installer (offline) | `build.ps1` | `packaging/output/ai-video-enhancer-setup-<ver>.exe` | ~ GBs | Inno Setup wrapper around the offline bundle + FFmpeg. |

## Prerequisites

- Python 3.14 with the project deps installed — `C:\Python314\python.exe` (torch 2.12+cu132, tensorrt 11.1 cu13, PySide6, …)
- **PyInstaller ≥ 6** — 6.22.3 verified
- Inno Setup 6 (`build.ps1` installer step only; optional)
- FFmpeg full build (Gyan) — `build.ps1 -FfmpegDir <bin>` (offline bundle only; the launcher
  relies on the FFmpeg that the app already finds on PATH or in `tools\ffmpeg\`)

---

## 1. Launcher / first-run setup (primary)

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_launcher.ps1
```

What it does:
1. **uv.exe** — fetches `uv 0.13.7` (`uv-x86_64-pc-windows-msvc.zip`, sha256
   `0cdc5b38…6e021`) into `packaging\build\uv.exe` (skipped if the stamp matches;
   `-SkipUvDownload` for offline rebuilds).
2. **app.zip** — `packaging\make_app_zip.py` zips `aive/`, `run_gui.py`, `assets/`
   (manifest + small detector files; `assets/models/bundled/` is never shipped) → ~0.7 MB.
3. **PyInstaller onefile** (`packaging\launcher.spec`) embeds Python+Tk, `uv.exe`,
   `app.zip` and the two lock files → `dist\launcher\ai-video-enhancer.exe` (~28 MB).

### Wheel sets (lock files)

| File | Picked when | Contents |
|---|---|---|
| `packaging/requirements-cu132.lock` / `-linux.lock` | NVIDIA GPU with driver **r580+** (CUDA 13.x) | torch 2.12.1+cu132, torchvision 0.27.1+cu132, tensorrt 11.1 (+ tensorrt-cu13 libs), onnxruntime, PySide6, opencv, … |
| `packaging/requirements-cpu.lock` / `-linux.lock` | **no NVIDIA GPU** | torch 2.12.1+cpu, torchvision+cpu, onnxruntime, PySide6, opencv, … — **no CUDA packages at all** (no tensorrt / CUDA wheels / xformers) |

- Compiled from `packaging/requirements.in` (+ `requirements-cu132.in` adds `tensorrt==11.1.0.106`,
  overrides pin the torch build) with:
  ```powershell
  uv pip compile packaging/requirements-cu132.in --python-version 3.14 --python-platform windows `
      --index-strategy unsafe-best-match `
      --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple `
      --override packaging/overrides-cu132.txt -o packaging/requirements-cu132.lock
  # CPU: --index-url https://download.pytorch.org/whl/cpu ... --override packaging/overrides-cpu.txt
  # Linux: same with --python-platform x86_64-unknown-linux-gnu and -o packaging/requirements-<set>-linux.lock
  ```
  The `-linux.lock` files are embedded in the AppImage launcher (their bundled resource
  names are `requirements-<set>-linux.lock`; `launcher.LOCK_FILES` maps per platform).
- An NVIDIA GPU whose driver is **older than r580** stops setup with a driver-update
  message — never a silent CPU fallback. `--lock cpu|cu132` forces a set (testing).
- The app has no working CPU inference path: without CUDA it shows the
  "No NVIDIA GPU detected" banner and hides the TensorRT/ONNX backends.

### Linux AppImage (`build_appimage.sh`)

```bash
# inside WSL (Arch here: pacman -S tk) or a Linux box with python3 3.14 + tkinter
bash packaging/build_appimage.sh
```

1. **uv (linux)** — fetches `uv 0.13.7` (`uv-x86_64-unknown-linux-gnu.tar.gz`, sha256
   `c5221ff4…4196d83`) into `packaging/build/uv` (skipped if present).
2. **app.zip** — `python3 packaging/make_app_zip.py` (same file as on Windows).
3. **PyInstaller onefile** (`packaging/launcher.spec`, platform-aware: embeds `uv`, the `-linux.lock`
   files) with a build venv at `/tmp/aive-pyi-venv` → `dist/launcher-linux/ai-video-enhancer`.
4. **AppDir + appimagetool** (`packaging/appimage/AppRun`, `.desktop`, `assets/ai-video-enhancer-256.png`)
   → `dist/ai-video-enhancer-<ver>-linux-x86_64.AppImage` (type 2, zstd; `appimagetool` cached in
   `packaging/build/`, run with `APPIMAGE_EXTRACT_AND_RUN=1` so no FUSE is needed to build).

The Linux launcher keeps `_internal` in `$XDG_DATA_HOME/ai-video-enhancer` (default
`~/.local/share/ai-video-enhancer`) because the AppImage mount is read-only; the app's XDG dirs
(`~/.config/ai-video-enhancer` settings, `~/.local/share/ai-video-enhancer/{models,engines}`) sit
beside it. Verified in WSL (`--lock cpu`: python 3.14.10, torch 2.12.1+cpu, PySide6 6.9.3,
`run_gui.py` offscreen smoke; default lock on the RTX 5090: cu132 + tensorrt, `cuda=true`).

### Runtime layout (created at first run, next to the exe)

```
ai-video-enhancer.exe
_internal\
  uv.exe              uv 0.13.7
  python\             portable CPython 3.14 (uv python install --no-bin 3.14)
  venv\               uv venv + the pinned wheels (Lib\site-packages\.aive_wheel_set marker)
  app\                aive/ + run_gui.py + assets/ (from app.zip)
  stamp.json          lock, torch/tensorrt/python versions, GPU probe, installed_at
  setup.log           provisioning log
```

- **Self-healing on upgrade**: `_internal\app\` carries `.app_zip_sha256`; running a newer
  launcher exe re-extracts only the app source (wheels/models untouched). The wheel set is
  keyed by `.aive_wheel_set = <set>|<lock sha256>`, so edited lock files reinstall exactly.
- **Repair**: delete `_internal\` or run `ai-video-enhancer.exe --repair` (keeps the
  portable python + uv cache; re-installs venv/app from the local uv cache in seconds).
- **Automation**: `ai-video-enhancer.exe --setup-only [--lock cpu] [--runtime-dir D:\x]` provisions
  without a window and exits 0 (ok) / 1 (error) / 2 (driver too old); `--no-launch` keeps the
  setup window open after success.
- **App updates** only replace `_internal\app\` (source + manifest) — wheels and models stay.
- **Environment overrides** (`launcher.py`): `AIVE_LAUNCHER_RES` points at a directory
  holding `uv.exe` / `app.zip` / locks (used when running `launcher.py` from source).

### Tests

- `tests/test_model_chooser.py` — chooser logic + Qt dialog + launcher helpers (GPU gate,
  stamp, purge, lock contents: CPU lock must contain no CUDA packages).
- `tools/fetch_model_sizes.py` — refreshes `size_bytes` in the manifest (HEAD requests).
- End-to-end (manual, see HANDOFF.md): run the exe `--setup-only` in an empty folder, check
  `_internal\stamp.json`, then start the app from `_internal\venv\Scripts\python.exe`.

---

## 2. Offline bundle (PyInstaller onedir, no internet needed after extraction)

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1     # onedir + installer (if Inno present)
# or just the bundle:
C:\Python314\python.exe -m PyInstaller packaging\aive.spec --noconfirm
```

Useful switches: `-SkipPyInstaller` (reuse existing `dist/`), `-SkipInstaller`, `-Python <path>`,
`-FfmpegDir <bin-folder>`.

> **The onedir exe cannot run alone.** `ai-video-enhancer.exe` is only the bootloader —
> Python DLLs, torch/CUDA/TensorRT and Qt live in `_internal\` beside it. Copying the exe
> by itself fails with a missing `_internal` / python DLL error. Extract the whole folder.

### Release ZIP for GitHub (offline bundle)

GitHub release assets are capped at **2 GB each** and the bundle is ~6 GB, so it ships as
split `.partNN` files. A true single-`.exe` PyInstaller onefile build of the full app is
**not possible**: PyInstaller's onefile archive uses 32-bit offsets (~4 GB hard cap) — that
is exactly why the launcher exists.

```powershell
powershell -ExecutionPolicy Bypass -File packaging\make_release_zip.ps1 [-Version 0.1.0]
```

It stages `ffmpeg.exe`/`ffprobe.exe` into the bundle's `ffmpeg\` folder, zips the folder
with 7-Zip, splits if needed and prints the reassemble command:

```bat
copy /b ai-video-enhancer-0.1.0-win-x64.zip.part01 + ^
        ai-video-enhancer-0.1.0-win-x64.zip.part02 + ^
        ai-video-enhancer-0.1.0-win-x64.zip.part03 = ai-video-enhancer-0.1.0-win-x64.zip
tar -xf ai-video-enhancer-0.1.0-win-x64.zip
```

## How the app finds its pieces (both layouts)

- **Model manifest** — `assets/models/manifest.json` ships in the bundle (`_internal\assets\…`)
  and in `app.zip` → `_internal\app\assets\…`; `aive.models.registry.default_manifest_path()`
  checks `<exe>\assets\…`, then `_MEIPASS\assets\…`, then the source layout.
- **FFmpeg** — PATH first, then `<exe>\ffmpeg\` (installer layout).
- **Qt plugins** — offline bundle: `_internal/PySide6/Qt/plugins` (run_gui.py sets
  `QT_PLUGIN_PATH` when frozen); launcher layout: plain PySide6 package in the venv.
- **Model weights** — *never* bundled; chosen in the first-run chooser and downloaded to
  `%LOCALAPPDATA%\ai-video-enhancer\models\` (sha256-verified, resumable).

## Notes & known trade-offs

- Offline bundle size is dominated by torch (~2.8 GB, CUDA DLLs inside `torch/lib`) and
  TensorRT libs (~2.2 GB). The launcher avoids shipping that: it downloads the same wheels
  from PyPI / download.pytorch.org on first run (uv cache: `%LOCALAPPDATA%\uv\cache`).
- The launcher exe is unsigned: SmartScreen may show "More info → Run anyway" once.
- The Gyan *full* FFmpeg build is ~450 MB for the two exes (offline bundle only).
- No application icon yet — add an `.ico` and set `icon=` in both specs + the `.iss`.
