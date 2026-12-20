# deformer-stems

Local CLI tool for running Meta FAIR's [DeFormer](https://github.com/facebookresearch/DeFormer) 12-stem music source separation model on Apple Silicon macOS (and CPU).

## Features

- **12 instrument stems**: `drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`.
- **Automatic checkpoint caching**: Downloads official checkpoints from `huggingface.co/facebook/DeFormer` into `~/.cache/deformer-stems/` using atomic `.part` files so interrupted downloads never corrupt the cache.
- **Broad audio I/O**: Reads `.wav`, `.flac`, `.mp3`, `.m4a`, `.aiff`, `.ogg`, etc. (falling back transparently to `ffmpeg` whenever `soundfile` cannot decode a container) and writes `.wav` (32-bit float), `.flac` (24-bit PCM), or `.mp3` (320 kbps via `ffmpeg`).
- **Apple Silicon (MPS) support with automatic CPU fallback**: `--device auto` selects `mps` when available and automatically falls back to `cpu` if MPS fails or produces non-finite (`NaN`/`Inf`) samples.
- **Per-stem level metering**: Prints a concise RMS / peak dBFS summary table after separation, with optional `--skip-silent` / `--silence-db` filtering.

## Requirements

- macOS on Apple Silicon (or any CPU host)
- [`uv`](https://docs.astral.sh/uv/) (Python 3.12 is managed automatically by `uv`)
- [`ffmpeg`](https://ffmpeg.org/) on `PATH` for `.m4a`/fallback decoding and `.mp3` output (`brew install ffmpeg`)

## Installation

```bash
uv sync --python 3.12
```

To invoke `deformer-stems` from any working directory, either call the wrapper script directly or symlink it onto your `PATH`:

```bash
# Direct invocation from any directory
/path/to/deformer-stems/bin/deformer-stems song.mp3

# Or symlink onto PATH
ln -sf /path/to/deformer-stems/bin/deformer-stems ~/.local/bin/deformer-stems
deformer-stems song.mp3
```

## Usage

### Basic examples

```bash
# Separate a track with the default DeFormer-M checkpoint into "<track> - stems/"
deformer-stems "/Users/jake/Downloads/Feeling Jamsheed.mp3"

# Use the faster/smaller DeFormer-S checkpoint with lower overlap
deformer-stems song.mp3 --model s --overlap 0.25

# Export only selected stems as FLAC into a custom output directory
deformer-stems song.m4a --stems drums,bass,vocals --format flac -o ./stems

# Separate multiple tracks into ./out/<track_stem>/<stem>.wav and skip silent stems
deformer-stems track1.mp3 track2.flac -o ./out --skip-silent --silence-db -60

# Run on CPU (avoids macOS GPU/WindowServer load during long runs)
deformer-stems song.mp3 --device cpu

# Use a custom local checkpoint or URL
deformer-stems song.wav --ckpt /path/to/custom.pt
```

### Output directory behavior (`-o / --out`)

| Inputs | `-o / --out` | Output folder per track |
| --- | --- | --- |
| Single file | Omitted | `<input_parent>/<input_stem> - stems/` |
| Single file | Provided (`-o DIR`) | `DIR/` |
| Multiple files | Omitted | `<input_parent>/<input_stem> - stems/` |
| Multiple files | Provided (`-o DIR`) | `DIR/<input_stem>/` |

### Model presets (`--model`)

| Preset | Checkpoint | Notes |
| --- | --- | --- |
| `m` (default) | `deformer_m.pt` | Best quality, 152.5M params (`dims=[4,256,768]`, 12 De-Mix layers) |
| `s` | `deformer_s.pt` | Faster/smaller, 46.0M params (`dims=[4,256,512]`, 6 De-Mix layers) |
| `paper` | `deformer_paper.pt` | Paper architecture checkpoint |
| `paper_adv` | `deformer_paper_adv.pt` | Paper architecture + adversarial fine-tuning |

Checkpoints are cached in `~/.cache/deformer-stems/` (override with `DEFORMER_STEMS_CACHE_DIR`).

### Apple Silicon performance notes

- DeFormer operates on fixed 4.0-second windows with axial joint attention across all 12 stems (`K=12`). On Apple Silicon, PyTorch MPS executes all ops natively in float32 without requiring `PYTORCH_ENABLE_MPS_FALLBACK=1` and matches CPU within ~`3.6e-7` max absolute difference.
- However, the full DeFormer-M model is very compute- and memory-bandwidth-intensive (~36–46s per 4s window on M5 Max MPS), which can cause heavy macOS desktop/UI lag while running on MPS.
- Tips for faster or lighter local runs:
  - Use `--model s` (`deformer_s.pt`, 46M params) for roughly 2x faster inference.
  - Lower `--overlap` (e.g., `--overlap 0.25` or `--overlap 0.0`) to reduce the number of 4s windows.
  - Use `--device cpu` to keep the macOS GPU/UI responsive during long background runs.

## Development & Tests

```bash
uv run pytest
```
