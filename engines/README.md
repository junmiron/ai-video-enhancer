# engines/ — heavy video-SR engines in their own venvs

The app's own venv (torch 2.12, Python 3.14) cannot host the big diffusion
video-super-resolution engines: each pins its own torch/diffusers generation and
Python version. They therefore live here, each in its own isolated venv, and run
as child processes started by `aive/stages/upscale/engine_runner.py`.

| Model (manifest) | Engine | Venv | Code / weights | Licence |
|---|---|---|---|---|
| `relayvsr_x4` | RelayVSR x4 ("RazorNext") | `venv_relayvsr` (py3.12, torch 2.10 cu128, diffusers 0.37.1) | `apps/relayvsr` + `apps/relayvsr/weights` (10.2 GB) | Apache-2.0 |
| `vosr_x2` | VOSR 2.0 ("VisionNext") | `venv_vosr` (py3.12, torch 2.10 cu128, diffusers 0.35.0) | `apps/vosr` + `apps/vosr/preset/ckpts` (~7 GB) | Apache-2.0 |
| `kandinsky_x2`, `kandinsky_x4` | Kandinsky-6-SR 2.0 | `venv_kandinsky` (py3.12, torch 2.10 cu128, diffusers ≥0.42) | `apps/kandinsky/hf` (~17.5 GB) | MIT (weights: Kandinsky 6 licence) |
| `ltx25_x2` | LTX-2.5 upscale via WanGP | `venv_ltx` (py3.11, torch 2.10 cu130) | `apps/wangp` (models download on first use) | WanGP / LTX-2 Community licences |

One venv per engine on purpose: RelayVSR pins `diffusers==0.37.1`, VOSR pins
`0.35.0`, Kandinsky needs `>=0.42.0`, and WanGP needs Python 3.11 + torchaudio +
CUDA 13 torch. `uv` hardlinks the shared torch wheels from `engines/cache/uv`,
so the duplicates cost disk only for the differing packages.

## Setup

```bash
python engines/setup_engines.py                  # all four engines (venv + code + weights)
python engines/setup_engines.py relayvsr vosr    # selected engines
python engines/setup_engines.py --skip-weights   # venv + code only
python engines/setup_engines.py --status         # what is installed
```

It uses the `uv.exe` that builds the launcher (`packaging/build/uv.exe`, or
`AIVE_UV`), installs a uv-managed Python 3.12 / 3.11 under `engines/python/`,
creates the venvs, installs the pinned wheels, downloads the engine code (pinned
GitHub archives) and the weights from Hugging Face. Everything in this folder
except this README, `setup_engines.py` and `helpers/` is gitignored.

From the packaged launcher the app looks for engines in
`%LOCALAPPDATA%/ai-video-enhancer/engines`; install them there from a checkout with

```bash
AIVE_ENGINES_DIR="$LOCALAPPDATA/ai-video-enhancer/engines" python engines/setup_engines.py
```

(`AIVE_ENGINES_DIR` overrides the location in both the app and the installer;
the helper scripts always run from the app's own `engines/helpers/`.)

## How the app drives them

* **Streaming engines** (RelayVSR, VOSR 2.0, Kandinsky-6-SR) — one long-lived
  child process per pass, talking to `helpers/engine_stream.py` over
  stdin/stdout with a tiny framed RGB24 protocol (`[u32 size][payload]`; size 0
  = end of stream, `0xFFFFFFFF` = quit). The model loads once per job and the
  same process handles every scene segment. Select the model in Settings →
  Upscale like any other SR model; if the engine is not installed the job fails
  with the exact setup command.
* **File-based engine** (LTX-2.5) — each segment is written to a temporary
  lossless video, upscaled by `helpers/engine_ltx.py` through WanGP's headless
  API (`submit_media_postprocessing(..., spatial_upsampling="ltx25*2")`) and
  decoded back; WanGP downloads the LTX-2.5 model files on first use.

## Files

```
setup_engines.py        installer (stdlib only; run with any Python 3)
helpers/engine_stream.py  streaming adapter for RelayVSR / VOSR / Kandinsky
helpers/engine_ltx.py     LTX-2.5 adapter through WanGP
venv_<engine>/          per-engine Python venvs (gitignored)
apps/<engine>/          engine code + weights (gitignored)
python/  cache/uv/      uv-managed interpreters and download cache (gitignored)
```
