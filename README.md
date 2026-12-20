# deformer-stems

Local CLI tool for running Meta FAIR's [DeFormer](https://github.com/facebookresearch/DeFormer) 12-stem music source separation model on Apple Silicon macOS with a native **Apple MLX** backend (and PyTorch MPS/CPU fallback).

## Features

- **Native Apple MLX backend (`--backend auto|mlx|torch`)**: Full channels-last (`NHWC`/`NLC`) MLX port of DeFormer with exact 2-axis FIS-RoPE, `mx.fast.scaled_dot_product_attention`, slot-chunked decoding to bound unified memory, and atomic `.safetensors` + JSON weight caching in `~/.cache/deformer-stems/mlx/` for ~20–40ms startup on repeat runs.
- **12 instrument stems**: `drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`.
- **Automatic checkpoint caching**: Downloads official checkpoints from `huggingface.co/facebook/DeFormer` into `~/.cache/deformer-stems/` using atomic `.part` files so interrupted downloads never corrupt the cache.
- **Broad audio I/O**: Reads `.wav`, `.flac`, `.mp3`, `.m4a`, `.aiff`, `.ogg`, etc. (falling back transparently to `ffmpeg` whenever `soundfile` cannot decode a container) and writes `.wav` (32-bit float), `.flac` (24-bit PCM), or `.mp3` (320 kbps via `ffmpeg`).
- **Per-stem level metering**: Prints a concise RMS / peak dBFS summary table after separation, with optional `--skip-silent` / `--silence-db` filtering.

## Requirements

- macOS on Apple Silicon (recommended, uses Apple MLX) or any CPU host (PyTorch fallback)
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
# Fast 12-stem separation with MLX fp16 + DeFormer-S (~2.1s per 4s window on M5 Max)
deformer-stems "/Users/jake/Downloads/Feeling Jamsheed.mp3" --model s --overlap 0.25

# Highest-quality separation with default DeFormer-M (MLX fp16 by default on Apple Silicon)
deformer-stems song.mp3

# Choose explicit backend / dtype
deformer-stems song.mp3 --model s --backend mlx --dtype fp16
deformer-stems song.mp3 --model s --backend mlx --dtype fp32
deformer-stems song.mp3 --model s --backend torch --device cpu

# Export only selected stems as FLAC into a custom output directory
deformer-stems song.m4a --stems drums,bass,vocals --format flac -o ./stems

# Separate multiple tracks into ./out/<track_stem>/<stem>.wav and skip silent stems
deformer-stems track1.mp3 track2.flac -o ./out --skip-silent --silence-db -60

# Use a custom local checkpoint or URL
deformer-stems song.wav --ckpt /path/to/custom.pt
```

### Structured JSON progress (`--json-progress`)

For GUI clients and automation, `--json-progress` switches stdout to newline-delimited JSON
(one flushed object per line; human logs stay on stderr):

```bash
deformer-stems song.mp3 --backend mlx --dtype fp16 --json-progress -o ./out
```

| Event | Example payload |
| --- | --- |
| `stage` | `{"event":"stage","stage":"loading","message":"Loading cached MLX weights..."}` (`downloading`, `converting`, `loading`, `decoding`, `separating`, `writing`) |
| `progress` | `{"event":"progress","window":14,"total_windows":70,"elapsed_s":31.2}` |
| `stem` | `{"event":"stem","name":"drums","path":"/out/drums.wav","rms_db":-12.4,"peak_db":-1.2,"skipped":false}` |
| `done` | `{"event":"done","out_dir":"/out","elapsed_s":88.5,"written":9,"skipped":3}` |
| `error` | `{"event":"error","message":"..."}` (also emitted as `"Cancelled"` with exit code 130 on `SIGTERM`/`SIGINT`) |

Non-finite levels (silent stems) are emitted as `null` so output is strict JSON. Every event is
flushed immediately; `SIGTERM`/`SIGINT` stop the run cleanly for Cancel buttons.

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

Checkpoints are cached in `~/.cache/deformer-stems/` (override with `DEFORMER_STEMS_CACHE_DIR`), and converted MLX `.safetensors` weights are cached in `~/.cache/deformer-stems/mlx/`.

### Pre-converted MLX weights on Hugging Face (no PyTorch)

`deformer-stems` can download pre-converted MLX fp16 weights directly from a
Hugging Face model repo and load them without importing PyTorch. It defaults to
`jasperketon3/DeFormer-MLX`; when a preset (`s` or `m`) and compatible dtype
(`auto` or `fp16`) are selected, it fetches `<preset>_fp16.safetensors` +
`<preset>.config.json` from `https://huggingface.co/<repo>/resolve/main/...`
into `~/.cache/deformer-stems/mlx/` using atomic `.part` downloads, emitting
`--json-progress` `stage: downloading` events. Requests for `fp32`, `bf16`,
`paper`, `paper_adv`, explicit `--ckpt`, or a missing/unavailable direct file
fall back to the official `facebook/DeFormer` `.pt` download and local MLX
conversion.

Override the built-in default (`DEFAULT_MLX_HF_REPO` in
`src/deformer_stems/checkpoints.py`) if needed:

- **Default for all runs:** edit `DEFAULT_MLX_HF_REPO` in
  `src/deformer_stems/checkpoints.py` (currently
  `"jasperketon3/DeFormer-MLX"`).
- **Environment variable:** `export DEFORMER_MLX_HF_REPO="jasperketon3/DeFormer-MLX"`
  (also passed through by the Rust app; default hook `DEFAULT_MLX_HF_REPO` in
  `app/src/backend.rs` is also `Some("jasperketon3/DeFormer-MLX")`).
- **Per-command flag:** `deformer-stems song.mp3 --model s --backend mlx --dtype fp16 --mlx-hf-repo jasperketon3/DeFormer-MLX`

#### Building and uploading the bundle

`scripts/export_hf_mlx.py` converts cached `deformer_s` / `deformer_m` weights
into a ready-to-upload bundle in `/Users/jake/Downloads/DeFormer-MLX-hf-upload/`:
`deformer_s_fp16.safetensors` (~92 MB) + `deformer_s.config.json`,
`deformer_m_fp16.safetensors` (~305 MB) + `deformer_m.config.json`,
`manifest.json`, `checksums.sha256`, `LICENSE` (CC-BY-NC-4.0), and `README.md`
(model card). The script verifies SHA-256 checksums and reloads every exported
`.safetensors` into `MLXDeFormer` (fp16, finite values, strict shapes/keys).

```bash
# Regenerate and verify the local bundle (uses cached ~/.cache/deformer-stems/mlx/ weights)
uv run python scripts/export_hf_mlx.py

# One-line upload once the HF repo exists (log in with `hf auth login` first)
hf upload jasperketon3/DeFormer-MLX /Users/jake/Downloads/DeFormer-MLX-hf-upload . --repo-type model
```

After uploading, the built-in `DEFAULT_MLX_HF_REPO` / `DEFORMER_MLX_HF_REPO`
default already points at `jasperketon3/DeFormer-MLX`.

### Apple Silicon Benchmarks (Apple M5 Max, 64 GB, MLX 0.33.0)

Single 4.0-second window (`176,400` samples @ 44.1 kHz, 12 stems), measured on real audio after 1 warmup window:

| Model | Backend / Dtype | Cached Load | Time / 4s window | Peak MLX Mem | Max Diff vs PyTorch CPU | SNR vs PyTorch CPU |
| --- | --- | --- | --- | --- | --- | --- |
| `DeFormer-S` (46M) | **MLX `fp16` (default)** | **0.02s** | **2.10s** | **7.39 GB** | `7.38e-4` | **50.0 dB** |
| `DeFormer-S` (46M) | MLX `bf16` | 0.06s | 2.30s | 7.39 GB | `5.86e-3` | 33.9 dB |
| `DeFormer-S` (46M) | MLX `fp32` | 0.02s | 4.14s | 14.76 GB | `7.62e-4` | 55.7 dB |
| `DeFormer-S` (46M) | PyTorch CPU `fp32` | — | 58.24s | — | 0 (ref) | ∞ |
| `DeFormer-M` (152.5M) | **MLX `fp16` (default)** | **0.04s** | **10.72s** | **11.23 GB** | `9.26e-4` | **52.0 dB** |
| `DeFormer-M` (152.5M) | MLX `bf16` | 0.04s | 9.54s | 11.23 GB | `5.05e-3` | 35.3 dB |
| `DeFormer-M` (152.5M) | MLX `fp32` | 0.04s | 14.34s | 22.43 GB | `9.99e-4` | 56.2 dB |
| `DeFormer-M` (152.5M) | PyTorch MPS `fp32` | — | 36.5–45.7s | — | `3.58e-7` | — |
| `DeFormer-M` (152.5M) | PyTorch CPU `fp32` | — | 172.26s | — | 0 (ref) | ∞ |

Notes:
- `--dtype auto` defaults to **`fp16`** because it achieves **50–52 dB SNR** vs PyTorch CPU `fp32` (~16 dB cleaner than `bf16`) with zero NaNs/Infs and fastest runtime on `DeFormer-S`.
- On MLX CPU `fp32`, the MLX port matches PyTorch CPU `fp32` to `1.79e-7` max absolute difference; on M5 Max GPU (`applegpu_g17s`), MLX `fp32` matmuls use M5's reduced-precision neural accelerator path (`~56 dB` SNR).
- Slot-chunked decoding (`slot_chunk_size=2`) cuts peak decoder unified memory by ~3x (e.g., `DeFormer-S` peak dropped from `23.0 GB` to `7.39 GB`) while speeding up decode by ~32%.
- Full-track end-to-end run on `Feeling Jamsheed.mp3` (209.2s, 48 kHz stereo) with `DeFormer-S` MLX `fp16` (`--overlap 0.25`, 70 windows) completed in **265.8s (4m 26s)** cleanly without freezing macOS.

## macOS Studio App (Rust GPUI)

`app/` contains **DeFormer Studio**, a lightweight native macOS desktop client written in Rust with
Zed's [GPUI](https://crates.io/crates/gpui) that drives the Apple MLX backend through
`--json-progress`.

![DeFormer Studio](docs/deformer-studio.png)

### Features

- **Input:** native macOS picker (`prompt_for_paths`) and drag-and-drop (`ExternalPaths`) for `.mp3`, `.wav`, `.flac`, `.m4a`, `.aiff`, `.ogg`; shows the chosen filename, parent folder, and output folder (`<input_dir>/<track_stem> - deformer stems/` by default, with a custom output-folder picker).
- **Controls:** `DeFormer-S` (Fast, default) / `DeFormer-M` (High Quality), overlap `0.25` / `0.50` / `0.0`, format `WAV` (default) / `FLAC` / `MP3`, auto-skip silent stems toggle (`< -55 dBFS` RMS, on by default), and 12 stem chips with `All` and `Core 4` presets.
- **Run / Cancel / Progress:** pinned transport dock with **Separate** and **Cancel**; Cancel sends `SIGTERM` to the backend process group (and force-kills with `SIGKILL` after 2.5 s or on a second click). Live progress bar shows stage, `Window 14 / 70`, percentage, elapsed time and ETA; failures appear in an inline error banner.
- **Results:** written stems list with RMS / peak dBFS readouts and level bars, `Play` / `Stop` quick audition via macOS `afplay` (one at a time, cleaned up on quit), per-stem `Reveal` (`open -R`) and `Open Folder` (`open`), plus the count/names of skipped silent stems.
- **Backend invocation:** `uv run --project <root> deformer-stems --backend mlx --dtype fp16 --model s|m --overlap ... --format ... --stems ... --json-progress [-o <dir>] [--skip-silent --silence-db -55] <input>`.
- **Direct MLX downloads:** the app inherits/forwards `DEFORMER_MLX_HF_REPO` (with `DEFAULT_MLX_HF_REPO = Some("jasperketon3/DeFormer-MLX")` in `app/src/backend.rs`) so packaged builds fetch the pre-converted MLX fp16 bundle directly from Hugging Face, falling back to the official `facebook/DeFormer` `.pt` checkpoint if a direct file is unavailable, without requiring PyTorch conversion first.
- **Backend root resolution:** (1) `DEFORMER_STEMS_ROOT` if it points at a checkout, (2) the repo compiled into the binary (`app/..`), (3) ancestors of the executable (so `dist/DeFormer.app` finds the repo beside it), (4) `~/Projects/deformer-stems`.
- **Finder-friendly PATH:** the child process always gets `PATH` containing `/opt/homebrew/bin`, `~/.local/bin`, `/usr/local/bin`, `~/.cargo/bin`, `/usr/bin`, `/bin`, `/usr/sbin`, and `/sbin` plus the inherited entries, so `uv` and `ffmpeg` are found even when the `.app` is opened from Finder.

### Build & run

```bash
# Build the release binary and package dist/DeFormer.app (Info.plist + generated .icns)
./scripts/build-app.sh
open dist/DeFormer.app

# Or run directly from source during development
cargo run --release --manifest-path app/Cargo.toml
```

Notes:

- GPUI `0.3.0` currently fails to compile on `rustc 1.99.1` (`gpui-macros` uses the unstable `trim_prefix_suffix` feature), so the app pins `gpui = "0.2.2"` with its `runtime_shaders` feature. Runtime shaders avoid the `xcrun metal` build-tool requirement, so Command Line Tools are enough (no full Xcode install needed).
- `scripts/build-app.sh` compiles `app/Cargo.toml` in release mode, copies the binary to `dist/DeFormer.app/Contents/MacOS/deformer-app`, writes `Contents/Info.plist`, generates `Contents/Resources/AppIcon.icns` with `scripts/make_icon.py` + `sips` + `iconutil`, and ad-hoc signs the bundle.
- `dist/` and `app/target/` are ignored by git.

### App tests

```bash
cargo test --manifest-path app/Cargo.toml
```

Covers the NDJSON parser, CLI argument builder, output-path defaults, ETA/clock/dB formatting, PATH/root resolution, and real child-process streaming (`spawn_backend` against a fake `uv` script).

## Development & Tests

```bash
uv run pytest
cargo test --manifest-path app/Cargo.toml
```
