# StemLab

Local AI music stem separation for Apple Silicon Macs—powered by **Apple MLX**, **Meta FAIR's Stem Fission**, and **DeFormer**.

Drop in a track, split it into clean stems on your Mac, and audition them right in the app. Your audio never gets uploaded anywhere, there are no subscriptions or credits, and you don't need Python, PyTorch, or Homebrew installed to use the Mac app.

![StemLab](docs/stemlab.png)

## Which model should I use?

StemLab bundles two families of separation models, all ported to run natively on Apple Silicon GPUs through MLX:

- **Stem Fission · `v1-Small`** *(4 stems: vocals, drums, bass, other · MIT)*
  **Start here.** It's fast (~55 seconds for a 3.5-minute song on M5 Max), runs comfortably on 16 GB Macs, and sounds shockingly clean.
- **Stem Fission · `v1-Large`** *(4 stems: vocals, drums, bass, other · MIT)*
  Meta's 1B-parameter studio model with a dedicated network for each stem. Slower and needs more RAM, so use it when you want the cleanest possible split—or check only `Vocals` (or `Drums` / `Bass`) to run 3× faster.
- **Stem Fission · `Vocal De-Reverb`** *(vocals + reverb · MIT)*
  Feed it an isolated vocal to strip room or hall reverb. Turn on **Save Convolution IR** and StemLab will also deconvolve a stereo `ir.wav` you can drop straight into Ableton's Convolution / Hybrid Reverb.
- **DeFormer-S & DeFormer-M** *(12 stems · CC-BY-NC-4.0, non-commercial)*
  When 4 stems aren't enough and you want the "other" bucket broken apart into **drums, bass, vocals, keys, piano, acoustic guitar, electric guitar, strings, wind, pitched percussion, sitar, and SFX**.

## Download & Install (macOS)

Grab the latest Apple Silicon build from the **[Releases page](https://github.com/jake-101/deformer-stems/releases/tag/v0.2.0)**:

- **`StemLab-v0.2.0-macos-arm64.dmg`** — Open it and drag **StemLab** into **Applications**.
- **`StemLab-v0.2.0-macos-arm64.zip`** — Same app if you prefer a plain zip.

### First time opening StemLab

1. **Unsigned app notice:** StemLab isn't notarized with Apple yet. If macOS says it can't verify the developer, right-click **StemLab.app** → **Open** → **Open**, or run:
   ```bash
   xattr -cr /Applications/StemLab.app
   ```
2. **First-run setup:** The first time you run a model, StemLab sets up a tiny local MLX environment in `~/Library/Application Support/StemLab/venv` (just `mlx`, `numpy`, and `soundfile`—no PyTorch).
3. **Model downloads are opt-in:** StemLab won't quietly download gigabytes in the background. On first launch it asks which weights you want (starting with **Stem Fission v1-Small**, ~887 MB), or you can click **Skip for now** and download individual models later when you need them. Cached weights live in `~/.cache/deformer-stems/mlx/`, and everything runs offline once downloaded.

> **Supported audio formats:** `.wav`, `.flac`, `.mp3`, `.m4a`, `.aac`, `.aiff`, `.caf`, and `.ogg`. Stock macOS decodes compressed inputs automatically via Apple's built-in `afconvert` and writes **WAV** and **FLAC** with zero extra tools. Exporting **MP3** stems requires `ffmpeg` (`brew install ffmpeg`).

## System Requirements

| Requirement | Details |
| --- | --- |
| **Mac / CPU** | Apple Silicon Mac (M1, M2, M3, M4, M5 or newer). Intel Macs aren't supported—Apple MLX requires an Apple Silicon GPU. |
| **macOS** | macOS 13.3 (Ventura) or newer |
| **Unified Memory (RAM)** | **16 GB+** for `Stem Fission v1-Small` (~5.3 GB peak) and `DeFormer-S` (~7.4 GB peak). **24 GB+** recommended for `Stem Fission v1-Large` (~13.7 GB peak), `Vocal De-Reverb` (~13.5 GB peak), and `DeFormer-M` (~11.2 GB peak). *(8 GB Macs will likely swap heavily or run out of memory.)* |
| **Disk Space** | ~400 MB for the app + MLX runtime, plus whichever weights you download (`v1-Small` ~887 MB, `v1-Large` ~2.1 GB, `Vocal De-Reverb` ~1.8 GB, `DeFormer-S` ~88 MB, `DeFormer-M` ~291 MB). |
| **Extra software** | None for the standalone app. Internet is needed once for first-run setup and downloading weights. |

## Measured Speed & Accuracy (M5 Max, MLX `fp16`)

All MLX ports were verified against Meta's official PyTorch CPU `fp32` implementations before exporting (`fp16` hits 50–72 dB SNR vs `fp32`—indistinguishable by ear and ~half the memory):

| Model | Stems | Download | Peak MLX Memory | Speed | MLX `fp16` SNR vs PyTorch `fp32` |
| --- | --- | ---: | ---: | --- | ---: |
| **Stem Fission `v1-Small`** | 4 | ~887 MB | 5.3 GB | **1.0s / 8s chunk** (~56s full song) | 60.3 dB |
| **Stem Fission `v1-Large`** | 4 | ~2.1 GB | 13.7 GB | **4.1s / 8s chunk** per head (`medium`) | 63.4 dB |
| **Stem Fission `Vocal De-Reverb`** | 2 (+ IR) | ~1.8 GB | 13.5 GB | **2.1s / 8s chunk** (~3.5m full song) | 71.7 dB |
| **DeFormer-S** | 12 | ~88 MB | 7.4 GB | **2.1s / 4s window** (~4.4m full song at `0.25` overlap) | 50.0 dB |
| **DeFormer-M** | 12 | ~291 MB | 11.2 GB | **8.5–10.7s / 4s window** (~10m full song at `0.25` overlap) | 52.0 dB |

## Using the CLI

If you'd rather run separations from the terminal or script them in batch, clone the repo and run with [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jake-101/deformer-stems.git
cd deformer-stems

# Fast, clean 4-stem split with Stem Fission v1-Small
uv run stemlab "song.wav" --model fission-small

# Studio 4-stem split (or isolate vocals only 3x faster with --stems vocals)
uv run stemlab "song.wav" --model fission-large --quality high

# Strip reverb from an isolated vocal and save a DAW convolution IR (ir.wav)
uv run stemlab "vocals.wav" --model fission-dereverb --save-ir

# 12-stem split with DeFormer-S (or --model m for DeFormer-M)
uv run stemlab "song.wav" --model s --overlap 0.25 --skip-silent
```

Pre-converted MLX weights download automatically from Hugging Face ([`jasperketon3/stem-fission-mlx`](https://huggingface.co/jasperketon3/stem-fission-mlx) and [`jasperketon3/DeFormer-MLX`](https://huggingface.co/jasperketon3/DeFormer-MLX)) with no PyTorch required. Requesting `--dtype fp32` or a missing file falls back to Meta's upstream PyTorch checkpoints and converts locally.

*(Both `uv run stemlab` and `uv run deformer-stems` work identically.)*

## Building from Source

Requires Rust (`cargo`), [`uv`](https://docs.astral.sh/uv/), and Xcode Command Line Tools on an Apple Silicon Mac:

```bash
# Run Python + Rust tests
uv run pytest
cargo test --manifest-path app/Cargo.toml

# Build StemLab.app, .dmg, .zip, and SHA256SUMS.txt into dist/
./scripts/package-release.sh
```

The macOS desktop app lives in `app/` and is built with Rust and [GPUI](https://www.gpui.rs/), following native macOS Light & Dark split-view conventions.

## Credits & Licenses

StemLab wouldn't exist without Meta FAIR's open audio research:

- **Stem Fission** — [facebookresearch/stem-fission](https://github.com/facebookresearch/stem-fission) · [Paper (arXiv:2612.27694)](https://arxiv.org/abs/2612.27694) · [Original Weights](https://huggingface.co/facebook/stem-fission) · [MLX Weights (`jasperketon3/stem-fission-mlx`)](https://huggingface.co/jasperketon3/stem-fission-mlx)
  Released under the **MIT License** (including PupuM2D encoder weights).
- **DeFormer** — [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) · [Paper (arXiv:2612.27220)](https://arxiv.org/pdf/2612.27220) · [Original Weights](https://huggingface.co/facebook/DeFormer) · [MLX Weights (`jasperketon3/DeFormer-MLX`)](https://huggingface.co/jasperketon3/DeFormer-MLX)
  Released under **Creative Commons Attribution-NonCommercial 4.0 International ([`CC-BY-NC-4.0`](LICENSE))** — personal and non-commercial use only.
