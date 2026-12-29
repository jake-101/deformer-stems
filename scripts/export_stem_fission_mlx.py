#!/usr/bin/env python3
"""Export converted Stem Fission MLX weights into a Hugging Face upload bundle.

Reads the local MLX cache (``~/.cache/deformer-stems/mlx/``) produced by the
``fission-*`` models / ``--download-only --models fission-*`` flow (converting
from upstream ``facebook/stem-fission`` ``.pt`` files if the cache is missing),
and writes a ready-to-upload bundle containing:

* exact cache-named ``.safetensors`` weights and ``.config.json`` files for
  ``fission-small``, ``fission-large`` and ``fission-dereverb``
* ``manifest.json`` and ``checksums.sha256``
* upstream MIT ``LICENSE`` and ``LICENSE_PupuM2D``
* a Hugging Face model card ``README.md``

Run:
    uv run python scripts/export_stem_fission_mlx.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deformer_stems.stem_fission_checkpoints import (  # noqa: E402
    STEM_FISSION_CLI_MODELS,
    STEM_FISSION_MLX_DTYPE,
    STEM_FISSION_SPECS,
    convert_stem_fission_preset,
    get_cache_dir,
    get_stem_fission_mlx_cache_dir,
    get_stem_fission_spec,
    stem_fission_cache_paths,
)

DEFAULT_OUT_DIR = Path("/Users/jake/Downloads/stem-fission-mlx-hf-upload")
DEFAULT_PRESETS: tuple[str, ...] = STEM_FISSION_CLI_MODELS
LICENSE_URL = "https://raw.githubusercontent.com/facebookresearch/stem-fission/main/LICENSE"
LICENSE_PUPUM2D_URL = (
    "https://raw.githubusercontent.com/facebookresearch/stem-fission/main/LICENSE_PupuM2D"
)
MODEL_CARD_REPO = "stem-fission-mlx"
FORMAT_VERSION = 1
TARGET_DTYPE = STEM_FISSION_MLX_DTYPE

# Measured on the reference Apple M5 Max machine.
BENCHMARKS: dict[str, Any] = {
    "hardware": "Apple M5 Max (64 GB unified memory), MLX 0.33.0",
    "chunk_seconds": 8.0,
    "reference_chunk": (
        "8.0 s stereo excerpt from Feeling Jamsheed.wav (resampled 48 kHz -> 44.1 kHz), "
        "quality medium"
    ),
    "dtype_comparison": [
        {"model": "v1-Small", "dtype": "fp32 (GPU)", "snr_db": 47.6, "time_8s_s": 1.78, "peak_memory_mb": 10257},
        {"model": "v1-Small", "dtype": "bf16", "snr_db": 43.7, "time_8s_s": 1.03, "peak_memory_mb": 5329},
        {"model": "v1-Small", "dtype": "fp16", "snr_db": 60.3, "time_8s_s": 1.05, "peak_memory_mb": 5329},
        {"model": "v1-Large (vocals head + encoder)", "dtype": "fp32 (GPU)", "snr_db": 50.3, "time_8s_s": 5.69, "peak_memory_mb": 25391},
        {"model": "v1-Large (vocals head + encoder)", "dtype": "bf16", "snr_db": 44.2, "time_8s_s": 3.94, "peak_memory_mb": 13498},
        {"model": "v1-Large (vocals head + encoder)", "dtype": "fp16", "snr_db": 63.4, "time_8s_s": 4.12, "peak_memory_mb": 13498},
        {"model": "dereverb-v1-Large (vocals head + encoder)", "dtype": "fp32 (GPU)", "snr_db": 58.4, "time_8s_s": 2.81, "peak_memory_mb": 25357},
        {"model": "dereverb-v1-Large (vocals head + encoder)", "dtype": "bf16", "snr_db": 54.0, "time_8s_s": 3.38, "peak_memory_mb": 13481},
        {"model": "dereverb-v1-Large (vocals head + encoder)", "dtype": "fp16", "snr_db": 71.7, "time_8s_s": 2.08, "peak_memory_mb": 13481},
    ],
    "cpu_strict_parity": {
        "v1-Small (4-stem joint)": 121.8,
        "v1-Large (vocals head + encoder)": 108.9,
        "dereverb-v1-Large (vocals head + encoder)": 122.5,
    },
    "models": {
        "fission-small": {"time_8s_s": 1.02, "peak_memory_mb": 5329, "snr_db": 60.3, "estimated_full_track_min": 0.9},
        "fission-large": {"time_8s_s": 34.18, "peak_memory_mb": 13746, "snr_db": 63.4, "estimated_full_track_min": 61.5},
        "fission-dereverb": {"time_8s_s": 2.08, "peak_memory_mb": 13481, "snr_db": 71.7, "estimated_full_track_min": 3.5},
    },
}


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_license(url: str = LICENSE_URL, *, expected: str = "Meta Platforms") -> str:
    """Fetch one of the upstream MIT license texts."""
    req = urllib.request.Request(url, headers={"User-Agent": "deformer-stems/0.1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    if not text.startswith("MIT License"):
        raise RuntimeError(f"Unexpected license content fetched from {url}")
    if expected not in text:
        raise RuntimeError(f"Fetched license from {url} is missing expected {expected!r}")
    return text


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _component_specs(preset: str) -> list[tuple[str, str, str, tuple[str, ...]]]:
    """Return ``(component_key, filename, source_pt, stems)`` entries in order."""
    spec = get_stem_fission_spec(preset)
    entries: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("encoder", spec.encoder_filename, spec.encoder_pt_filename, ())
    ]
    for index, (stems, filename, pt_name) in enumerate(spec.separator_groups):
        key = "separator" if len(spec.separator_groups) == 1 else f"separator_{index}"
        entries.append((key, filename, pt_name, stems))
    return entries


def _ensure_cached_preset(preset: str, cache_base: Path, dtype: str) -> dict[str, Any]:
    """Ensure exact MLX cache files exist for ``preset`` in ``dtype``."""
    spec = get_stem_fission_spec(preset)
    mlx_dir = get_stem_fission_mlx_cache_dir(cache_base)
    components, config_path = stem_fission_cache_paths(preset, cache_dir=cache_base)
    missing = [
        name
        for name in spec.required_filenames
        if not (mlx_dir / name).is_file() or (mlx_dir / name).stat().st_size <= 0
    ]
    config_dtype: str | None = None
    if config_path.is_file():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("config"), dict):
                raw = raw["config"]
            config_dtype = str(raw.get("dtype"))
        except Exception:
            config_dtype = None
    if missing or config_dtype != dtype:
        convert_stem_fission_preset(preset, cache_dir=cache_base, dtype=dtype)
    for path in (*components.values(), config_path):
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing converted MLX cache file: {path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("config"), dict):
        raw = raw["config"]
    return raw


def _mlx_dtype_name(dtype_str: str) -> Any:
    import mlx.core as mx

    mapping = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_str!r}")
    return mapping[dtype_str]


def export_preset(
    preset: str,
    out_dir: Path,
    cache_base: Path,
    dtype: str = TARGET_DTYPE,
) -> dict[str, Any]:
    """Export all ``.safetensors`` + config files for one preset."""
    import mlx.core as mx

    from deformer_stems.stem_fission_mlx import build_stem_fission_config

    spec = get_stem_fission_spec(preset)
    source_cfg = _ensure_cached_preset(preset, cache_base, dtype)
    mx_dtype = _mlx_dtype_name(dtype)
    source_components, source_config_path = stem_fission_cache_paths(
        preset, cache_dir=cache_base
    )

    components_meta: dict[str, dict[str, Any]] = {}
    parameter_counts: dict[str, int] = {}
    for component_key, filename, _pt_name, stems in _component_specs(preset):
        source_path = source_components[component_key]
        weights = mx.load(str(source_path))
        if not weights:
            raise ValueError(f"Empty weights file: {source_path}")
        casted = {
            key: (value if value.dtype == mx_dtype else value.astype(mx_dtype))
            for key, value in weights.items()
        }
        mx.eval(*casted.values())
        parameter_count = sum(
            int(math.prod(tuple(value.shape))) for value in casted.values()
        )
        metadata = {
            "format": "mlx-stem-fission",
            "preset": preset,
            "upstream_model": spec.upstream_model,
            "dtype": dtype,
            "component": component_key if not stems else f"separator:{','.join(stems)}",
        }
        if stems:
            metadata["stems"] = ",".join(stems)

        out_path = out_dir / filename
        tmp_path = out_path.with_name(f".{filename}.{os.getpid()}.part.safetensors")
        try:
            mx.save_safetensors(str(tmp_path), casted, metadata=metadata)
            os.replace(tmp_path, out_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        del weights, casted
        mx.clear_cache()

        parameter_counts[component_key] = parameter_count
        info: dict[str, Any] = {
            "weights_file": filename,
            "dtype": dtype,
            "layout": "NLC/NHWC",
            "parameter_count": parameter_count,
            "weights_bytes": out_path.stat().st_size,
            "weights_sha256": sha256_file(out_path),
        }
        if stems:
            info["stems"] = list(stems)
        components_meta[component_key] = info

    total_params = sum(parameter_counts.values())
    parameter_counts["total"] = total_params
    config_dict = build_stem_fission_config(
        preset, dtype=dtype, parameter_counts=parameter_counts
    )
    config_name = spec.config_filename
    config_path = out_dir / config_name
    _atomic_write_text(config_path, json.dumps(config_dict, indent=2) + "\n")

    return {
        "preset": preset,
        "upstream_model": spec.upstream_model,
        "dtype": dtype,
        "layout": "NLC/NHWC",
        "stems": list(spec.stems),
        "residual": spec.residual,
        "extend_edges": spec.extend_edges,
        "default_quality": spec.default_quality,
        "config_file": config_name,
        "config_bytes": config_path.stat().st_size,
        "config_sha256": sha256_file(config_path),
        "parameter_count": total_params,
        "components": components_meta,
        "files": [info["weights_file"] for info in components_meta.values()] + [config_name],
    }


def _fmt_bench(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def build_readme(
    presets_meta: dict[str, dict[str, Any]],
    benchmarks: dict[str, Any] | None = None,
    dtype: str | None = None,
) -> str:
    """Build the Hugging Face model card with YAML frontmatter."""
    bench = benchmarks if benchmarks is not None else BENCHMARKS
    target_dtype = dtype or TARGET_DTYPE
    small = presets_meta["fission-small"]
    large = presets_meta["fission-large"]
    derev = presets_meta["fission-dereverb"]

    def _mb(info: dict[str, Any]) -> float:
        total = sum(
            component["weights_bytes"] for component in info["components"].values()
        )
        return total / 1_000_000

    def _total_params(info: dict[str, Any]) -> int:
        return int(info["parameter_count"])

    file_rows = []
    for preset_key, label, info in (
        ("fission-small", "`fission-small` (`v1-Small`)", small),
        ("fission-large", "`fission-large` (`v1-Large`)", large),
        ("fission-dereverb", "`fission-dereverb` (`dereverb-v1-Large`)", derev),
    ):
        files = ", ".join(f"`{c['weights_file']}`" for c in info["components"].values())
        stems = ", ".join(info["stems"])
        file_rows.append(
            f"| {label} | {stems} | {_total_params(info):,} | `{target_dtype}` | "
            f"~{_mb(info):.0f} MB | {files} |"
        )
    file_table = "\n".join(file_rows)

    comparison_rows = []
    for row in bench.get("dtype_comparison", []):
        comparison_rows.append(
            f"| {row.get('model', '—')} | `{row.get('dtype', '—')}` | "
            f"{_fmt_bench(row.get('snr_db'), 1)} dB | "
            f"{_fmt_bench(row.get('time_8s_s'), 2)} s | "
            f"{_fmt_bench(row.get('peak_memory_mb'), 0)} MB |"
        )
    comparison_table = "\n".join(comparison_rows)

    timing_rows = []
    for preset_key, label in (
        ("fission-small", "`fission-small` (v1-Small)"),
        ("fission-large", "`fission-large` (v1-Large)"),
        ("fission-dereverb", "`fission-dereverb` (dereverb-v1-Large)"),
    ):
        m = bench.get("models", {}).get(preset_key, {})
        timing_rows.append(
            f"| {label} | {_fmt_bench(m.get('time_8s_s'), 2)} s | "
            f"{_fmt_bench(m.get('peak_memory_mb'), 0)} MB | "
            f"{_fmt_bench(m.get('snr_db'), 1)} dB | "
            f"{_fmt_bench(m.get('estimated_full_track_min'), 1)} min |"
        )
    timing_table = "\n".join(timing_rows)
    strict_rows = []
    for label, value in bench.get("cpu_strict_parity", {}).items():
        strict_rows.append(f"| {label} | {_fmt_bench(value, 1)} dB |")
    strict_table = "\n".join(strict_rows)

    return f"""---
license: mit
base_model: facebook/stem-fission
base_model_relation: quantized
library_name: mlx
pipeline_tag: audio-to-audio
tags: [mlx, apple-silicon, music-source-separation, audio]
---

# Stem Fission MLX

Pre-converted **Apple MLX** (`{target_dtype}`) weights for
[facebook/stem-fission](https://huggingface.co/facebook/stem-fission) (Meta FAIR's
Stem Fission music source separation models), formatted as `.safetensors` with
channels-last (`NLC` / `NHWC`) layout for fast Apple Silicon inference without PyTorch.

This repository covers all three released models:

- **`fission-small`** (upstream `v1-Small`, 4 stems, joint separation)
- **`fission-large`** (upstream `v1-Large`, 4 stems, 1 network per stem + residual `other`)
- **`fission-dereverb`** (upstream `dereverb-v1-Large`, 2 stems, residual `reverb`)

## Attribution

Stem Fission was created and released by **Meta FAIR** (Reuben Dunn, Labinot Polisi,
Zhentian Qian, Jiahui Cheng, and Gene-Ping Yang). All model architecture, trained
weights, and original reference code are their work:

- Original model: [facebook/stem-fission](https://huggingface.co/facebook/stem-fission)
- Reference code: [github.com/facebookresearch/stem-fission](https://github.com/facebookresearch/stem-fission)
- Paper: [arXiv:2612.27694](https://arxiv.org/abs/2612.27694) — *Stem Fission: Source Separation Using Pre-learned Embeddings*
- License: [MIT License](LICENSE) (`LICENSE`)

The audio encoder architecture (`stem-fission-*-encoder-*.pt`) is derived from
[PupuM2D](https://github.com/sizigi/PupuM2D) and is also covered by the MIT license
included in this repository as [LICENSE_PupuM2D](LICENSE_PupuM2D). We thank the
PupuM2D authors for their work.

## What was modified

This repository is a **format and precision conversion only** of the official
PyTorch `.pt` checkpoints from [facebook/stem-fission](https://huggingface.co/facebook/stem-fission):

- Converted the PyTorch `.pt` checkpoints to Apple MLX `{target_dtype}` `.safetensors`
  weights with exact parity to the upstream reference inference math.
- Transposed convolution weights into Apple Silicon channels-last (`NLC` / `NHWC`)
  layout so MLX can run the PupuM2D encoder and all Stem Fission separators natively
  without PyTorch.
- Preserved the exact architecture configuration metadata in each `.config.json`,
  including the precision `dtype` and exact cache filenames.
- Reimplemented audio resampling, log-mel front-end, STFT/iSTFT, chunked cross-fade
  overlap-add, residual computation, and multi-pass refinement passes in pure
  MLX/NumPy so the lean app bundle needs no PyTorch.

No architecture changes were made. Converted weights are provided under the same
**MIT** license as the original release.

## Files

| Preset | Stems | Params | Dtype | Size | Weights files |
| --- | --- | ---: | --- | ---: | --- |
{file_table}

Exact cache filenames (cached under `~/.cache/deformer-stems/mlx/`):

- `fission-small`: `stem_fission_v1_small_encoder.safetensors`,
  `stem_fission_v1_small_separator.safetensors`,
  `stem_fission_v1_small.config.json`
- `fission-large`: `stem_fission_v1_large_encoder.safetensors`,
  `stem_fission_v1_large_vocals.safetensors`,
  `stem_fission_v1_large_drums.safetensors`,
  `stem_fission_v1_large_bass.safetensors`,
  `stem_fission_v1_large.config.json`
- `fission-dereverb`: `stem_fission_dereverb_v1_large_encoder.safetensors`,
  `stem_fission_dereverb_v1_large_separator.safetensors`,
  `stem_fission_dereverb_v1_large.config.json`

Also included:

- `manifest.json` — format version, presets, filenames, parameter counts, dtype, and SHA-256 checksums.
- `checksums.sha256` — SHA-256 checksums for every file in this repository.
- `LICENSE` — exact upstream Stem Fission MIT license text.
- `LICENSE_PupuM2D` — exact upstream PupuM2D MIT license text.

## Quick usage

Download the native macOS app or CLI from
[jake-101/deformer-stems](https://github.com/jake-101/deformer-stems) (**StemLab**) —
it defaults to this repository (`jasperketon3/stem-fission-mlx`) for direct MLX downloads:

```bash
# Stem Fission v1-Small (fast, ~{_mb(small):.0f} MB download, default quality: medium)
deformer-stems song.wav --model fission-small --backend mlx --quality medium

# Stem Fission v1-Large (highest quality, ~{_mb(large):.0f} MB download, default quality: highest)
deformer-stems song.wav --model fission-large --backend mlx --quality high

# Stem Fission dereverb (isolated vocals -> vocals + reverb, ~{_mb(derev):.0f} MB download)
deformer-stems vocals.wav --model fission-dereverb --backend mlx

# Estimate the room/plate convolution impulse response (writes ir.wav for convolution reverbs)
deformer-stems vocals.wav --model fission-dereverb --save-ir

# Shorthand alias installed by the same package
stemlab song.wav --model fission-small --quality highest

# Request only a subset of stems (v1-Large only runs the needed networks)
deformer-stems song.wav --model fission-large --stems vocals --quality highest

# Optional repo override
export STEM_FISSION_MLX_HF_REPO="jasperketon3/stem-fission-mlx"

# Pre-download MLX weights only (JSON progress events for GUI clients)
deformer-stems --download-only --models fission-small,fission-large,fission-dereverb --json-progress
```

The CLI downloads the exact `.safetensors` and `.config.json` files directly into
`~/.cache/deformer-stems/mlx/` with atomic `.part` downloads, then loads them with
MLX without importing or running PyTorch. If the pre-converted MLX bundle is ever
unavailable (404/network error), the CLI falls back to downloading the upstream
`facebook/stem-fission` `.pt` files into `~/.cache/deformer-stems/stem-fission-pt/`
and converting them locally to the exact MLX cache layout.

Quality settings match upstream Stem Fission:

| Quality | Refinement passes (`v1-Large`) | Chunks per sample |
| --- | ---: | ---: |
| `medium` | 1 | 2 |
| `high` | 3 | 2 |
| `highest` | 3 | 4 |

`v1-Small` defaults to `medium`; `v1-Large` and `dereverb-v1-Large` default to `highest`.

To load the weights directly from Python with MLX:

```python
from deformer_stems.stem_fission_mlx import StemFissionMLXSeparator

separator = StemFissionMLXSeparator.from_cache(
    "fission-small",
    stems=["vocals", "drums", "bass", "other"],
    quality="medium",
    dtype="auto",
)
```

## Apple Silicon benchmarks (M5 Max)

Measured on **{bench.get('hardware', 'Apple M5 Max (64 GB unified memory), MLX 0.33.0')}** with an
8.0-second chunk (`352,800` samples @ 44.1 kHz), after warmup. SNR is measured against
the upstream PyTorch CPU `float32` reference on real audio ({bench.get('reference_chunk', '8 s excerpt')}).
Peak MLX memory is `mx.get_peak_memory()` during the chunk (includes resident model weights).
Apple M5 GPU fp32 matmul runs in a reduced-precision mode, so MLX fp16 is both more accurate
and faster than GPU fp32.

### bf16 vs fp16 comparison

| Model | Dtype | SNR vs PyTorch fp32 | Time / 8 s chunk | Peak MLX memory |
| --- | --- | ---: | ---: | ---: |
{comparison_table}

Selected export dtype: **`{target_dtype}`** (best balance of clean SNR with zero NaNs/Infs
and Apple Silicon speed; fp16 beat bf16 on every model while staying finite).

Strict MLX CPU fp32 parity vs PyTorch CPU fp32 on the same 8 s chunk:

| Model | MLX CPU fp32 SNR |
| --- | ---: |
{strict_table}

### Per-model 8-second chunk benchmarks and full-track estimates

| Model | Time / 8 s chunk | Peak MLX memory | SNR vs PyTorch fp32 | Est. 3:30 track (default quality) |
| --- | ---: | ---: | ---: | ---: |
{timing_table}

`fission-small` was also run end-to-end on a real track on M5 Max (see CLI docs in
[jake-101/deformer-stems](https://github.com/jake-101/deformer-stems)).

## Citation

If you use Stem Fission in your research, please cite the original paper:

```bibtex
@misc{{dunn2026stemfissionsourceseparation,
      title={{Stem Fission: Source Separation Using Pre-learned Embeddings}},
      author={{Reuben Dunn and Labinot Polisi and Zhentian Qian and Jiahui Cheng and Gene-Ping Yang}},
      year={{2026}},
      eprint={{2612.27694}},
      archivePrefix={{arXiv}},
      primaryClass={{cs.LG}},
      url={{https://arxiv.org/abs/2612.27694}},
}}
```
"""


def build_manifest(
    presets_meta: dict[str, dict[str, Any]],
    dtype: str = TARGET_DTYPE,
) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "dtype": dtype,
        "layout": "NLC/NHWC",
        "framework": "mlx",
        "library": "deformer-stems (StemLab)",
        "model_card_repo": MODEL_CARD_REPO,
        "source_model": {
            "name": "Stem Fission",
            "authors": (
                "Meta FAIR (Reuben Dunn, Labinot Polisi, Zhentian Qian, "
                "Jiahui Cheng, Gene-Ping Yang)"
            ),
            "repo": "facebook/stem-fission",
            "url": "https://huggingface.co/facebook/stem-fission",
            "code": "https://github.com/facebookresearch/stem-fission",
            "paper": "https://arxiv.org/abs/2612.27694",
            "license": "MIT",
            "encoder": "PupuM2D (MIT, https://github.com/sizigi/PupuM2D)",
        },
        "presets": presets_meta,
    }


def write_checksums(out_dir: Path) -> Path:
    """Write ``checksums.sha256`` covering every bundle file except itself."""
    checksums_path = out_dir / "checksums.sha256"
    lines = []
    for path in sorted(p for p in out_dir.iterdir() if p.is_file()):
        if path.name == "checksums.sha256" or path.name.startswith("."):
            continue
        lines.append(f"{sha256_file(path)}  {path.name}")
    _atomic_write_text(checksums_path, "\n".join(lines) + "\n")
    return checksums_path


def verify_bundle(
    out_dir: Path,
    reload_models: bool = True,
    expected_dtype: str | None = TARGET_DTYPE,
) -> dict[str, Any]:
    """Verify checksums, manifest, configs, model card, licenses, and MLX reload."""
    import mlx.core as mx

    from deformer_stems.stem_fission_mlx import (
        SFAudioEncoder,
        StemFissionEncoderConfig,
        StemFissionSeparatorConfig,
        StemFissionSeparatorMLX,
        load_stem_fission_weights,
    )

    out_dir = Path(out_dir)
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    required = (
        "manifest.json",
        "checksums.sha256",
        "README.md",
        "LICENSE",
        "LICENSE_PupuM2D",
    )
    for name in required:
        check((out_dir / name).is_file(), f"missing {name}")
    if errors:
        raise AssertionError("Bundle verification failed: " + "; ".join(errors))

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    dtype = str(manifest.get("dtype"))
    if expected_dtype is not None:
        check(dtype == expected_dtype, f"manifest dtype {dtype!r} != {expected_dtype!r}")
    check(manifest.get("format_version") == FORMAT_VERSION, "manifest format_version mismatch")
    check(manifest.get("layout") == "NLC/NHWC", "manifest layout must be NLC/NHWC")
    check(manifest.get("framework") == "mlx", "manifest framework must be mlx")
    source_info = manifest.get("source_model", {})
    check(source_info.get("license") == "MIT", "source_model license must be MIT")
    check("PupuM2D" in str(source_info.get("encoder", "")), "PupuM2D attribution missing")

    # Verify checksums.sha256 covers every file and all hashes match.
    listed: set[str] = set()
    for line in (out_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        listed.add(name)
        target = out_dir / name
        if not target.is_file():
            errors.append(f"checksums lists missing file {name}")
        elif sha256_file(target) != digest:
            errors.append(f"checksum mismatch for {name}")
    actual_files = {
        p.name
        for p in out_dir.iterdir()
        if p.is_file() and p.name != "checksums.sha256" and not p.name.startswith(".")
    }
    if listed != actual_files:
        errors.append(
            f"checksums file set mismatch: missing={sorted(actual_files - listed)}, "
            f"extra={sorted(listed - actual_files)}"
        )

    # Verify licenses and model card frontmatter/attribution.
    license_text = (out_dir / "LICENSE").read_text(encoding="utf-8")
    check(license_text.startswith("MIT License"), "LICENSE is not the upstream MIT text")
    check("Meta Platforms" in license_text, "LICENSE missing Meta Platforms copyright")
    pupu_text = (out_dir / "LICENSE_PupuM2D").read_text(encoding="utf-8")
    check(pupu_text.startswith("MIT License"), "LICENSE_PupuM2D is not MIT text")
    check("PupuM2D" in pupu_text, "LICENSE_PupuM2D missing PupuM2D attribution")
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    check(readme.startswith("---\n"), "README missing YAML frontmatter")
    frontmatter = readme.split("---", 2)[1]
    for line in (
        "license: mit",
        "base_model: facebook/stem-fission",
        "base_model_relation: quantized",
        "library_name: mlx",
        "pipeline_tag: audio-to-audio",
        "tags: [mlx, apple-silicon, music-source-separation, audio]",
    ):
        check(line in frontmatter, f"README frontmatter missing {line!r}")
    for needle in (
        "Meta FAIR",
        "PupuM2D",
        "facebook/stem-fission",
        "github.com/facebookresearch/stem-fission",
        "2612.27694",
        "Reuben Dunn",
        "StemLab",
        "jake-101/deformer-stems",
        "jasperketon3/stem-fission-mlx",
        "v1-Small",
        "v1-Large",
        "dereverb-v1-Large",
        "M5 Max",
        "MIT",
    ):
        check(needle in readme, f"README missing {needle!r}")

    mx_dtype = _mlx_dtype_name(dtype)
    presets = manifest.get("presets", {})
    for preset in DEFAULT_PRESETS:
        info = presets.get(preset)
        if not isinstance(info, dict):
            errors.append(f"manifest missing preset {preset!r}")
            continue
        spec = get_stem_fission_spec(preset)
        expected_components = _component_specs(preset)
        expected_files = {entry[1] for entry in expected_components} | {spec.config_filename}
        if set(info.get("files", [])) != expected_files:
            errors.append(
                f"{preset} manifest files {info.get('files')} != {sorted(expected_files)}"
            )
        check(info.get("dtype") == dtype, f"{preset} manifest dtype mismatch")
        check(info.get("config_file") == spec.config_filename, f"{preset} config filename mismatch")
        config_path = out_dir / spec.config_filename
        if not config_path.is_file():
            errors.append(f"missing preset config {spec.config_filename}")
            continue
        check(
            sha256_file(config_path) == info.get("config_sha256"),
            f"{preset} config sha mismatch",
        )
        check(
            config_path.stat().st_size == info.get("config_bytes"),
            f"{preset} config size mismatch",
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        check(config.get("dtype") == dtype, f"{preset} config dtype mismatch")
        check(config.get("preset") == preset, f"{preset} config preset mismatch")
        check(config.get("stems") == list(spec.stems), f"{preset} config stems mismatch")
        encoder_cfg = StemFissionEncoderConfig.from_dict(config["encoder"])
        separator_cfg = StemFissionSeparatorConfig.from_dict(config["separator"])

        components_meta = info.get("components", {})
        expected_component_keys = [entry[0] for entry in expected_components]
        if list(components_meta.keys()) != expected_component_keys:
            errors.append(f"{preset} manifest component keys mismatch")

        total_params = 0
        for component_key, filename, _pt, _stems in expected_components:
            component_info = components_meta.get(component_key)
            if not isinstance(component_info, dict):
                errors.append(f"{preset} missing component metadata {component_key}")
                continue
            weights_path = out_dir / filename
            if not weights_path.is_file():
                errors.append(f"missing weights file {filename}")
                continue
            if component_info.get("weights_file") != filename:
                errors.append(f"{preset}.{component_key} weights filename mismatch")
            if component_info.get("dtype") != dtype:
                errors.append(f"{preset}.{component_key} manifest dtype mismatch")
            if sha256_file(weights_path) != component_info.get("weights_sha256"):
                errors.append(f"{preset}.{component_key} weights sha mismatch")
            if weights_path.stat().st_size != component_info.get("weights_bytes"):
                errors.append(f"{preset}.{component_key} weights size mismatch")
            weights, metadata = mx.load(str(weights_path), return_metadata=True)
            if str(metadata.get("dtype")) != dtype:
                errors.append(
                    f"{preset}.{component_key} safetensors metadata dtype "
                    f"{metadata.get('dtype')!r} != {dtype!r}"
                )
            if str(metadata.get("preset")) != preset:
                errors.append(f"{preset}.{component_key} safetensors metadata preset mismatch")
            if str(metadata.get("upstream_model")) != spec.upstream_model:
                errors.append(
                    f"{preset}.{component_key} safetensors metadata upstream_model mismatch"
                )
            count = sum(int(math.prod(tuple(v.shape))) for v in weights.values())
            total_params += count
            if count != int(component_info.get("parameter_count", -1)):
                errors.append(
                    f"{preset}.{component_key} parameter_count mismatch: {count} "
                    f"!= {component_info.get('parameter_count')}"
                )
            if reload_models:
                bad_key = None
                for key, weight in weights.items():
                    if weight.dtype != mx_dtype:
                        bad_key = f"{key} dtype {weight.dtype}"
                        break
                    if not bool(mx.all(mx.isfinite(weight))):
                        bad_key = f"{key} non-finite"
                        break
                if bad_key is not None:
                    errors.append(f"{preset}.{component_key} invalid weight: {bad_key}")
                    continue
                if component_key == "encoder":
                    model = SFAudioEncoder(encoder_cfg, compute_dtype=mx_dtype)
                else:
                    model = StemFissionSeparatorMLX(separator_cfg, compute_dtype=mx_dtype)
                try:
                    load_stem_fission_weights(model, weights, mx_dtype)
                except Exception as exc:  # noqa: BLE001 - verification reports details
                    errors.append(f"{preset}.{component_key} failed to reload: {exc}")
                del model
            del weights
            mx.clear_cache()
        if total_params != int(info.get("parameter_count", -1)):
            errors.append(
                f"{preset} total parameter_count mismatch: {total_params} "
                f"!= {info.get('parameter_count')}"
            )

    if errors:
        raise AssertionError("Bundle verification failed: " + "; ".join(errors))
    return manifest


def export_bundle(
    out_dir: Path = DEFAULT_OUT_DIR,
    presets: Sequence[str] = DEFAULT_PRESETS,
    cache_dir: Path | str | None = None,
    license_text: str | None = None,
    pupum2d_license_text: str | None = None,
    dtype: str = TARGET_DTYPE,
    benchmarks: dict[str, Any] | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Export all presets plus metadata files into ``out_dir`` and verify."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_base = Path(cache_dir) if cache_dir is not None else get_cache_dir()

    presets_meta: dict[str, dict[str, Any]] = {}
    for preset in presets:
        if preset not in STEM_FISSION_SPECS:
            raise ValueError(f"Unsupported Stem Fission preset: {preset!r}")
        presets_meta[preset] = export_preset(preset, out_dir, cache_base, dtype=dtype)
    for preset in DEFAULT_PRESETS:
        if preset not in presets_meta:
            raise ValueError(
                f"Bundle requires all presets {DEFAULT_PRESETS}, missing {preset!r}"
            )

    ordered_meta = {preset: presets_meta[preset] for preset in DEFAULT_PRESETS}
    _atomic_write_text(
        out_dir / "README.md",
        build_readme(ordered_meta, benchmarks=benchmarks, dtype=dtype),
    )
    _atomic_write_text(
        out_dir / "LICENSE",
        license_text if license_text is not None else fetch_license(LICENSE_URL),
    )
    _atomic_write_text(
        out_dir / "LICENSE_PupuM2D",
        (
            pupum2d_license_text
            if pupum2d_license_text is not None
            else fetch_license(LICENSE_PUPUM2D_URL, expected="PupuM2D")
        ),
    )
    manifest = build_manifest(ordered_meta, dtype=dtype)
    _atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    write_checksums(out_dir)

    if verify:
        verify_bundle(out_dir, reload_models=True, expected_dtype=dtype)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export converted Stem Fission MLX weights into a Hugging Face model repo bundle."
        )
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output bundle directory.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override checkpoint cache base (default: ~/.cache/deformer-stems).",
    )
    parser.add_argument(
        "--dtype",
        choices=["bf16", "fp16", "fp32"],
        default=TARGET_DTYPE,
        help="Export dtype (default: chosen best dtype).",
    )
    parser.add_argument(
        "--license-file",
        type=Path,
        default=None,
        help=f"Local LICENSE file to use instead of fetching {LICENSE_URL}.",
    )
    parser.add_argument(
        "--pupum2d-license-file",
        type=Path,
        default=None,
        help=f"Local LICENSE_PupuM2D to use instead of fetching {LICENSE_PUPUM2D_URL}.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip reloading exported safetensors into MLX.",
    )
    args = parser.parse_args(argv)

    license_text = (
        args.license_file.read_text(encoding="utf-8")
        if args.license_file is not None
        else None
    )
    pupu_text = (
        args.pupum2d_license_file.read_text(encoding="utf-8")
        if args.pupum2d_license_file is not None
        else None
    )
    manifest = export_bundle(
        out_dir=args.out,
        cache_dir=args.cache_dir,
        license_text=license_text,
        pupum2d_license_text=pupu_text,
        dtype=args.dtype,
        verify=not args.no_verify,
    )

    print(f"Exported Stem Fission MLX Hugging Face bundle -> {args.out}")
    for preset in DEFAULT_PRESETS:
        info = manifest["presets"][preset]
        total_mb = (
            sum(c["weights_bytes"] for c in info["components"].values()) / (1024 * 1024)
        )
        print(
            f"  {preset}: {info['parameter_count']:,} params, {total_mb:.1f} MiB, "
            f"{len(info['components'])} weight file(s), {info['config_file']}"
        )
        for component in info["components"].values():
            print(
                f"    {component['weights_file']} "
                f"({component['weights_bytes'] / (1024 * 1024):.1f} MiB, "
                f"sha256 {component['weights_sha256'][:12]}...)"
            )
    print("  manifest.json, checksums.sha256, LICENSE, LICENSE_PupuM2D, README.md")
    if not args.no_verify:
        print(
            "Verified SHA-256 checksums and reloaded every safetensors component into MLX."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
