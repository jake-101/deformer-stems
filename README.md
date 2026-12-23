# DeFormer Studio · deformer-stems

Native Apple Silicon 12-stem music source separation powered by Meta FAIR's **DeFormer** and **Apple MLX** — available as a standalone macOS desktop app (**DeFormer Studio**) and a local CLI (`deformer-stems`).

[![Release](https://img.shields.io/badge/release-v0.1.0-f7b955)](https://github.com/jake-101/deformer-stems/releases/tag/v0.1.0)
[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-2dd4bf)](https://github.com/jake-101/deformer-stems)
[![License](https://img.shields.io/badge/license-CC--BY--NC--4.0-blue)](LICENSE)

![DeFormer Studio](docs/deformer-studio.png)

## What is DeFormer Studio?

**DeFormer Studio** is a polished, standalone macOS app that splits a song into up to 12 instrument stems locally on your Mac using Apple MLX fp16 — no cloud, no uploads, no Python setup, and no PyTorch or Homebrew required. Drop in an audio track, press **Separate**, and audition the results right inside the app.

- **Native Apple MLX backend** (`--backend auto|mlx|torch`): a full channels-last (`NHWC`/`NLC`) MLX port of DeFormer with exact 2-axis FIS-RoPE, fused `mx.fast.scaled_dot_product_attention`, slot-chunked decoding to bound unified memory, and atomic `.safetensors` weight caching.
- **12 stems:** `drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`.
- **Two models:** `DeFormer-S` (46M, fast daily driver) and `DeFormer-M` (152.5M, highest quality), loaded directly as pre-converted fp16 weights from Hugging Face (`jasperketon3/DeFormer-MLX`).
- **Explicit first-run opt-in:** DeFormer Studio never silently downloads model weights. A First-Run Setup modal explains the weights source and license and offers **Download DeFormer-S (~88 MB)**, **Download DeFormer-M (~291 MB)**, **Download Both (~379 MB)**, or **Skip for now** — with live byte/percent download progress.
- **Studio controls:** About and Preferences panels, resumable defaults (model, overlap, format, output folder, auto-skip silent stems + threshold, Hugging Face MLX repo, model cache size/clear), saved download opt-in state, custom model cache, and a clear first-run status message while the tiny MLX runtime bootstraps.
- **No surprise downloads later:** if you skipped setup and press **Separate** for a model that is not cached locally yet, an inline prompt asks *“DeFormer-S (~88 MB) is not downloaded yet. Download from jasperketon3/DeFormer-MLX and separate?”* with **Download & Separate** / **Cancel** before any network access.
- **Bring your own audio:** drag-and-drop or browse `.mp3`, `.wav`, `.flac`, `.m4a`, `.aac`, `.aiff`, `.caf`, and `.ogg`. On stock macOS without `ffmpeg`, compressed formats decode through Apple's built-in `/usr/bin/afconvert` automatically.
- **Results:** per-stem RMS / peak dBFS meters, instant `Play` / `Stop` preview (`afplay`), `Reveal` in Finder, and automatic skipping of silent stems.
- **Structured progress:** `--json-progress` emits newline-delimited JSON events (`stage`, `progress`, `download`, `stem`, `done`, `error`) for GUIs and automation, including clean `SIGTERM`/`SIGINT` cancellation.

## Download & Install (v0.1.0)

Grab the latest release from **[GitHub Releases](https://github.com/jake-101/deformer-stems/releases/tag/v0.1.0)**:

| Asset | Use |
| --- | --- |
| `DeFormer-Studio-v0.1.0-macos-arm64.dmg` | Recommended — drag **DeFormer Studio** into `/Applications` |
| `DeFormer-Studio-v0.1.0-macos-arm64.zip` | Portable app archive — unzip and move `DeFormer.app` to `/Applications` |
| `SHA256SUMS.txt` | SHA-256 checksums for both archives |

### Requirements

| Requirement | Details |
| --- | --- |
| **CPU / Chip** | **Apple Silicon Mac** (`arm64` — M1 / M2 / M3 / M4 / M5 or newer). Intel Macs (`x86_64`) are **not supported** (Apple MLX requires Apple Silicon Metal). |
| **OS** | **macOS 13.3+** (Ventura or later). |
| **Unified Memory (RAM / VRAM)** | • **DeFormer-S (`fp16`, app default):** **16 GB+ RAM** recommended (~7.4 GB peak MLX GPU memory; 8 GB Macs will likely swap heavily or OOM).<br>• **DeFormer-M (`fp16`, high quality):** **24 GB+ RAM** recommended (~11.2 GB peak MLX GPU memory; borderline on 16 GB Macs if other apps are open).<br>• *CLI `fp32` mode doubles peak memory: **24 GB+** for DeFormer-S, **36 GB+** for DeFormer-M.* |
| **Disk Space** | ~400 MB for the app and MLX runtime, plus ~88 MB (`DeFormer-S`) / ~291 MB (`DeFormer-M`) for cached weights and room for exported stems. |
| **Software & Network** | Self-contained `.app` — bundles `uv` and a lean MLX-only backend (`mlx`, `numpy`, `soundfile`). **No Python, PyTorch, Homebrew, or `ffmpeg` required** for the standalone `.dmg`/`.zip` app (internet needed once for first-run MLX runtime setup and opt-in weight download; optional `ffmpeg` only if exporting `.mp3` stems). |

### First launch

1. Open `DeFormer-Studio-v0.1.0-macos-arm64.dmg`, drag **DeFormer Studio** to **Applications**, then launch it.
2. **Gatekeeper note (unsigned build):** this release is ad-hoc signed, not notarized by Apple. If macOS blocks the first launch, **right-click `DeFormer.app` → Open → Open**, or run:
   ```bash
   xattr -cr /Applications/DeFormer.app
   ```
3. On first launch, DeFormer Studio automatically prepares the tiny Apple MLX runtime into `~/Library/Application Support/DeFormer Studio/venv` (status: *“Preparing Apple MLX runtime (first run only)...”*). This uses only `mlx`, `numpy`, and `soundfile`, needs an internet connection once, and usually finishes in seconds.
4. **First-Run Setup (explicit opt-in):** when `download_opt_in` is false and no `.safetensors` weights exist yet, a crisp setup modal explains that DeFormer Studio runs Meta FAIR's DeFormer locally on Apple Silicon using weights from **[`jasperketon3/DeFormer-MLX`](https://huggingface.co/jasperketon3/DeFormer-MLX)** (CC-BY-NC-4.0, non-commercial / personal use). Choose **Download DeFormer-S (~88 MB, Fast — recommended)**, **Download DeFormer-M (~291 MB, High Quality)**, **Download Both (~379 MB)**, or **Skip for now**. Nothing is downloaded unless you opt in; live progress is shown while weights save to `~/.cache/deformer-stems/mlx/`, after which the workspace unlocks and runs offline.
5. **Skipping is safe:** choosing **Skip for now** downloads nothing and leaves `download_opt_in` false. If you later press **Separate** for an uncached model, the app shows an inline confirmation prompt (*“DeFormer-S (~88 MB) is not downloaded yet. Download from jasperketon3/DeFormer-MLX and separate?”* with **Download & Separate** / **Cancel**).
6. Open **Preferences** to set defaults and manage the model cache; open **About** for version, links, and license attribution.

> **MP3 output** still requires `ffmpeg` on `PATH` (or `brew install ffmpeg`). Input decoding and **WAV / FLAC** output work on a stock Mac with zero extra tools.

## Performance

Measured on **Apple M5 Max, 64 GB, MLX 0.33.0**, single 4-second window (`176,400` samples @ 44.1 kHz, 12 stems) after one warmup window:

| Model | Backend / dtype | Cached load | Time / 4s window | Speedup vs PyTorch CPU | Peak MLX memory | SNR vs PyTorch CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **DeFormer-S** (46M) | **MLX `fp16` (default)** | **0.02s** | **2.10s** | **~28×** | 7.39 GB | **50.0 dB** |
| DeFormer-S (46M) | MLX `fp32` | 0.02s | 4.14s | ~14× | 14.76 GB | 55.7 dB |
| DeFormer-S (46M) | PyTorch CPU `fp32` | — | 58.24s | 1× | — | ∞ (ref) |
| **DeFormer-M** (152.5M) | **MLX `fp16` (default)** | **0.04s** | **10.72s** | **~16×** | 11.23 GB | **52.0 dB** |
| DeFormer-M (152.5M) | MLX `fp32` | 0.04s | 14.34s | ~12× | 22.43 GB | 56.2 dB |
| DeFormer-M (152.5M) | PyTorch MPS `fp32` | — | 36.5–45.7s | ~4× | — | — |
| DeFormer-M (152.5M) | PyTorch CPU `fp32` | — | 172.26s | 1× | — | ∞ (ref) |

Full-track example: `Feeling Jamsheed.mp3` (209.2s, 48 kHz stereo) with `DeFormer-S` MLX `fp16`, `--overlap 0.25` (70 windows) finished in **4m 26s** on-device.

## CLI usage (`deformer-stems`)

The same MLX engine is available as a Python CLI for scripts and batch jobs.

```bash
# One-time setup (Python 3.12 via uv)
uv sync --python 3.12

# Fast 12-stem separation with DeFormer-S + MLX fp16
uv run deformer-stems "song.mp3" --model s --backend mlx --dtype fp16 --overlap 0.25

# Highest quality with DeFormer-M (default on Apple Silicon)
uv run deformer-stems "song.flac"

# Choose stems / format / explicit output directory
uv run deformer-stems "song.m4a" --stems drums,bass,vocals,keys --format flac -o ./stems

# Skip silent stems below -55 dBFS RMS
uv run deformer-stems "song.wav" --skip-silent --silence-db -55

# Machine-readable progress for GUIs and automation
uv run deformer-stems "song.mp3" --model s --json-progress -o ./out

# Pre-download / prefetch MLX weights only (no audio input; explicit opt-in)
uv run deformer-stems --download-only --model s --json-progress
uv run deformer-stems --download-only --models s,m --mlx-hf-repo jasperketon3/DeFormer-MLX
```

- **Models:** `--model s` (DeFormer-S), `--model m` (DeFormer-M, default), `--model paper`, `--model paper_adv`. The direct pre-converted MLX path is used for `s`/`m` with `fp16`/`auto` when a Hugging Face repo is configured (default `jasperketon3/DeFormer-MLX`, override with `--mlx-hf-repo` or `DEFORMER_MLX_HF_REPO`). Other modes fall back to the official `facebook/DeFormer` `.pt` checkpoint.
- **Backends:** `--backend auto` prefers Apple MLX on Apple Silicon and falls back to PyTorch when installed. `--dtype auto` uses `fp16` for MLX. `--device auto|mps|cpu` controls placement.
- **Output:** with one input and `-o DIR`, stems go directly into `DIR`; with multiple inputs, each track gets `DIR/<track_stem>/`. Without `-o`, the default is `<input_parent>/<input_stem> - stems/`.
- **Formats:** `.wav` (32-bit float), `.flac` (24-bit PCM), `.mp3` (320 kbps, requires `ffmpeg`). Input decoding falls back to `ffmpeg` when present, then macOS `afconvert`.
- **Download-only / prefetch:** `--download-only` accepts `--model s|m` or `--models s,m` (both), skips files already cached, and exits without needing audio inputs. With `--json-progress` it emits `{"event":"download","model":"s","filename":"deformer_s_fp16.safetensors","bytes_downloaded":...,"bytes_total":...,"percent":...,"file_index":1,"file_count":4}` progress lines while streaming.
- **Progress events:** `--json-progress` emits one flushed JSON object per line on stdout (`stage`, `progress`, `download`, `stem`, `done`, `error`); diagnostics stay on stderr. `SIGTERM`/`SIGINT` cancel cleanly with exit code 130.

## Build from source

Prerequisites: macOS on Apple Silicon, [`uv`](https://docs.astral.sh/uv/), Rust toolchain (`rustc`/`cargo`), and macOS Command Line Tools. For CLI development you also need `ffmpeg` for MP3 encoding (and optional PyTorch tests).

```bash
# CLI tests + Rust GPUI tests
uv run pytest
cargo test --manifest-path app/Cargo.toml

# Build dist/DeFormer.app (release binary + bundled uv + MLX-only backend)
./scripts/build-app.sh
open dist/DeFormer.app

# Build all public release artifacts: .zip, .dmg, and SHA256SUMS.txt
./scripts/package-release.sh
```

Release artifacts are written to `dist/` (gitignored):

- `dist/DeFormer-Studio-v0.1.0-macos-arm64.zip` — `ditto` archive of `DeFormer.app`
- `dist/DeFormer-Studio-v0.1.0-macos-arm64.dmg` — compressed drag-to-Applications disk image
- `dist/SHA256SUMS.txt` — checksums for both archives

The standalone bundle contains:

- `DeFormer.app/Contents/Resources/bin/uv` — self-contained `uv` binary (links only to macOS system libraries)
- `DeFormer.app/Contents/Resources/backend/` — `src/deformer_stems/` plus a lean `pyproject.toml` / `uv.lock` with only `mlx`, `numpy`, and `soundfile`
- The app runtime installs into `~/Library/Application Support/DeFormer Studio/venv`, keeping the `.app` read-only and safe to run from `/Applications`.

## Credits & License

DeFormer was created by **Or Tal and Yossi Adi** at **Meta FAIR**:

- Upstream code: [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer)
- Paper: [arxiv.org/pdf/2612.27220](https://arxiv.org/pdf/2612.27220)
- MLX weights: [jasperketon3/DeFormer-MLX](https://huggingface.co/jasperketon3/DeFormer-MLX)

The Apple MLX port, converted MLX weights, and DeFormer Studio are adapted from Meta FAIR's DeFormer source code and distributed under the **Creative Commons Attribution-NonCommercial 4.0 International (`CC-BY-NC-4.0`)** license. **Non-commercial use only** — see [LICENSE](LICENSE) for the full license text.
