# engines/ — heavy video-SR engines in their own venvs

The app's own venv (torch 2.12, Python 3.14) cannot host the big diffusion
video-super-resolution engines: each pins its own torch/diffusers generation and
Python version. They therefore live here, each in its own isolated venv, and run
as child processes started by `aive/stages/upscale/engine_runner.py`.

| Model (manifest) | Engine | Venv | Code / weights | Licence |
|---|---|---|---|---|
| `relayvsr_x4` | RelayVSR x4 ("RazorNext") | `venv_relayvsr` (py3.12, torch 2.10 cu128, diffusers 0.37.1) | `apps/relayvsr` + `apps/relayvsr/weights` (10.2 GB) | Apache-2.0 |
| `vosr_x2` | VOSR 2.0 ("VisionNext") | `venv_vosr` (py3.12, torch 2.10 cu128, diffusers 0.35.0) | `apps/vosr` + `apps/vosr/preset/ckpts` (~7 GB) | Apache-2.0 |
| `kandinsky_x2`, `kandinsky_x4` | Kandinsky-6-SR 2.0 (video) | `venv_kandinsky` (py3.12, torch 2.10 cu128, diffusers ≥0.42) | `apps/kandinsky/hf` (~17.5 GB) | MIT (weights: Kandinsky 6 licence) |
| `kandinsky_imagesr_x2`, `kandinsky_imagesr_x4` | Kandinsky ImageSR 2.0 Flash (one-step per-frame image SR) | same `venv_kandinsky` (`kandinsky-image-sr` 1.2) | `apps/kandinsky/hf` (+4.3 GB) | MIT (FLUX.1-schnell VAE: Apache-2.0) |
| `ltx25_x2` | LTX-2.5 upscale via WanGP | `venv_ltx` (py3.11, torch 2.10 cu130) | `apps/wangp` (models download on first use) | WanGP / LTX-2 Community licences |
| `taomate_x2`, `taomate_x3`, `taomate_x4` | TaoMate-RefVSR (reference-guided two-step video SR on MiniMax-H3 Ref2VA; `comfyui` branch's `--low-vram` single-GPU runner) | `venv_taomate` (py3.12, torch 2.10 cu128 + torchaudio, transformers 4.57.6, diffusers 0.35.2, PyAV) | `apps/taomate/weights`: MiniMax-H3 `Ref2VA/*` at the README's pinned revision (**144.1 GB**) + adapter/upsampler/config (3.86 GB) | **MiniMax H3 Community License — academic research / demonstration only, no commercial use** |
| audio modes `separate_sr_remix` / `separate_sr_multichannel` | Separator: Demucs 4.1 `htdemucs` (4 stems) **or** DeFormer 1.0 (`deformer_m.pt` default; `deformer_s`, `deformer_paper`, `deformer_paper_adv`) — 12 stems folded into the same 4 groups; + AudioSR 0.0.7 (`audiosr_basic`, `audiosr_speech`) | `venv_audio` (py3.11, torch 2.10 cu128 + torchaudio 2.10, numpy 1.23.5, transformers 4.30.2) | `apps/audio/hf` (2 × 6.2 GB AudioSR) + `apps/audio/deformer` (4 checkpoints, 2.0 GB; sha256-checked) + Demucs `htdemucs` on first run | MIT (AudioSR, Demucs); **DeFormer weights CC-BY-NC 4.0 (non-commercial)** |

One venv per engine on purpose: RelayVSR pins `diffusers==0.37.1`, VOSR pins
`0.35.0`, Kandinsky needs `>=0.42.0`, and WanGP needs Python 3.11 + torchaudio +
CUDA 13 torch. The audio engine needs Python 3.11 too, because AudioSR 0.0.7
pins `numpy<=1.23.5`, `librosa==0.9.2` and `transformers==4.30.2`, plus
`torchaudio` which cannot load against the app venv's torch 2.12. `uv` hardlinks
the shared torch wheels from `engines/cache/uv`, so the duplicates cost disk
only for the differing packages.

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
- **TaoMate-RefVSR** (file-based, like LTX) — the segment is written to a temporary
  video and `python -m h3vsr.cli` restores it: `--low-vram --tp 1 --ulysses 1`
  streams the Qwen text encoder and H3 transformer blocks from CPU (peak ~19 GiB
  VRAM for a 121-frame 854×480 → 2560×1440 clip; ~50 GB host RAM), 2 Euler steps,
  `--scale 2|3|4`, optional `--ref` photos (in `<Picture N>` prompt order) and
  `--hd-reference` opening frame. It is a whole-clip model: every scene segment is
  one clip (output at 24 fps, resampled to the segment's frame count), and each
  segment reloads the 144 GB base from disk — turn scene splitting off or use short
  clips to avoid repeated reloads. The prompt (required) and reference photos are
  set in Settings → TaoMate-RefVSR. Weights: `python engines/setup_engines.py
  taomate` (needs ~150 GB free).
- **Audio engine** (Demucs + AudioSR) — `helpers/engine_audio.py` runs once per job
  on the video's audio track (or the external audio file set in Settings):
  Demucs `htdemucs` separates vocals/drums/bass/other, AudioSR super-resolves
  every stem channel to 48 kHz, then the stems are either summed back to stereo
  (`separate_sr_remix`) or written as four channel pairs in 7.1 order
  (`separate_sr_multichannel`). The app encodes the result to AAC (mp4) or FLAC
  (mkv) and stream-copies it into the final video. Select it in Settings → Audio
  enhancement → Mode; AudioSR model (`basic` / `speech` / `none`) and DDIM steps
  are next to it.

## Notes

- **Kandinsky ImageSR 2.0 Flash** runs per frame through the streaming adapter
  (`--engine kandinsky_imagesr`, scale x2/x4, creativity 4). NATTEN (the fast
  neighborhood-attention kernel) has no Windows wheels, so the package falls back
  to its slower PyTorch SDPA neighborhood attention; steady state is still fast
  (about 0.1 s per 64×48 → 256×192 frame on an RTX 5090 once loaded).
- **AudioSR** is run per channel (it is a mono model): 4 stems × 2 channels = 8
  DDIM runs per job; each run pads to a multiple of 5.12 s. The helper swaps
  `torchaudio.load` for soundfile (torchaudio ≥ 2.9 routes through TorchCodec) and
  clamps AudioSR's low-pass cutoff (scipy rejects `Wn == 1.0` on near-empty stems).
- **DeFormer** (facebook/DeFormer, `deformer` 1.0.0 from GitHub @ `4799017`) is an
  alternative separator for the same audio modes: 12 instrument stems
  (drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys,
  sitar, sfx, strings) in one pass, 4 s windows at 44.1 kHz with overlap-add.
  It is installed with `--no-deps` into `venv_audio` because it declares
  `numpy>=1.24` while AudioSR pins `numpy<=1.23.5` (its code only needs torch,
  torchaudio and soundfile). Stems fold into vocals / drums / bass / other for the
  remix and multichannel outputs; all 12 individual stems are written to
  `stems/deformer/<name>.wav` under the job store. The weights are **CC-BY-NC 4.0
  (non-commercial)** — check that before using the output commercially.
- Hugging Face downloads use plain HTTPS (`HF_HUB_DISABLE_XET=1` in the installer):
  the xet backend stalled on the 6 GB AudioSR checkpoint.

## Files

```
setup_engines.py        installer (stdlib only; run with any Python 3)
helpers/engine_stream.py  streaming adapter for RelayVSR / VOSR / Kandinsky (VSR + ImageSR)
helpers/engine_ltx.py     LTX-2.5 adapter through WanGP
helpers/engine_audio.py   Demucs + AudioSR audio pipeline
venv_<engine>/          per-engine Python venvs (gitignored)
apps/<engine>/          engine code + weights (gitignored)
python/  cache/uv/      uv-managed interpreters and download cache (gitignored)
```
