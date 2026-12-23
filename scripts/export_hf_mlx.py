#!/usr/bin/env python3
"""Export cached DeFormer MLX weights into a ready-to-upload Hugging Face bundle.

Converts the local MLX fp32 safetensors cache (`~/.cache/deformer-stems/mlx/`)
into compact fp16 `.safetensors` artifacts with exact config metadata, a
`manifest.json`, `checksums.sha256`, the upstream CC-BY-NC-4.0 `LICENSE`, and a
Hugging Face model card `README.md`.

Run:
    uv run python scripts/export_hf_mlx.py
    uv run python scripts/export_hf_mlx.py --out /path/to/DeFormer-MLX-hf-upload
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

DEFAULT_OUT_DIR = Path("/Users/jake/Downloads/DeFormer-MLX-hf-upload")
DEFAULT_PRESETS: tuple[str, ...] = ("s", "m")
LICENSE_URL = "https://raw.githubusercontent.com/facebookresearch/DeFormer/main/LICENSE"
MODEL_CARD_REPO = "DeFormer-MLX"
FORMAT_VERSION = 1
TARGET_DTYPE = "fp16"


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_license(url: str = LICENSE_URL) -> str:
    """Fetch the exact upstream DeFormer LICENSE text."""
    req = urllib.request.Request(url, headers={"User-Agent": "deformer-stems/0.1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    if not text.startswith("Attribution-NonCommercial 4.0 International"):
        raise RuntimeError(f"Unexpected LICENSE content fetched from {url}")
    return text


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _load_source_weights(
    preset: str, cache_base: Path
) -> tuple["MLXDeFormerConfig", dict[str, Any]]:
    """Load the cached MLX fp32 weights/config for a preset (populating cache if needed)."""
    import mlx.core as mx

    from deformer_stems.mlx_model import MLXDeFormerConfig, load_mlx_model

    mlx_dir = cache_base / "mlx"
    weights_src = mlx_dir / f"deformer_{preset}.safetensors"
    meta_src = mlx_dir / f"deformer_{preset}.json"
    if not (weights_src.is_file() and meta_src.is_file()):
        ckpt_pt = cache_base / f"deformer_{preset}.pt"
        if not ckpt_pt.is_file():
            raise FileNotFoundError(
                f"No MLX cache or .pt checkpoint for preset {preset!r} under {cache_base}. "
                "Run `deformer-stems --model <preset>` once to populate the cache."
            )
        load_mlx_model(ckpt_pt, dtype="fp32", cache_dir=cache_base)

    meta = json.loads(meta_src.read_text(encoding="utf-8"))
    cfg = MLXDeFormerConfig.from_dict(meta["config"])
    weights = mx.load(str(weights_src))
    return cfg, weights


def _parameter_count(weights: dict[str, Any]) -> int:
    return sum(int(math.prod(tuple(v.shape))) for v in weights.values())


def export_preset(
    preset: str,
    out_dir: Path,
    cache_base: Path,
) -> dict[str, Any]:
    """Write `<weights>_fp16.safetensors` + `<weights>.config.json` for one preset."""
    import mlx.core as mx

    weights_name = f"deformer_{preset}_fp16.safetensors"
    config_name = f"deformer_{preset}.config.json"

    cfg, weights = _load_source_weights(preset, cache_base)
    param_count = _parameter_count(weights)
    fp16_weights = {key: value.astype(mx.float16) for key, value in weights.items()}
    mx.eval(*fp16_weights.values())

    weights_path = out_dir / weights_name
    # `mx.save_safetensors` always requires/writes a `.safetensors` suffix.
    tmp_weights = weights_path.with_name(f".{weights_name}.{os.getpid()}.part.safetensors")
    try:
        mx.save_safetensors(str(tmp_weights), fp16_weights)
        os.replace(tmp_weights, weights_path)
    except BaseException:
        if tmp_weights.exists():
            tmp_weights.unlink()
        raise

    config_text = json.dumps(cfg.to_dict(), indent=2) + "\n"
    config_path = out_dir / config_name
    _atomic_write_text(config_path, config_text)

    del fp16_weights, weights
    mx.clear_cache()

    return {
        "model": f"deformer_{preset}",
        "weights_file": weights_name,
        "config_file": config_name,
        "dtype": TARGET_DTYPE,
        "layout": "NHWC",
        "parameter_count": param_count,
        "weights_bytes": weights_path.stat().st_size,
        "config_bytes": config_path.stat().st_size,
        "weights_sha256": sha256_file(weights_path),
        "config_sha256": sha256_file(config_path),
    }


def build_readme(presets_meta: dict[str, dict[str, Any]]) -> str:
    """Build the Hugging Face model card with YAML frontmatter."""
    s_info = presets_meta["s"]
    m_info = presets_meta["m"]
    s_mb = s_info["weights_bytes"] / 1_000_000
    m_mb = m_info["weights_bytes"] / 1_000_000
    return f"""---
license: cc-by-nc-4.0
base_model: facebook/DeFormer
base_model_relation: quantized
tags: [mlx, apple-silicon, music-source-separation, audio]
library_name: mlx
pipeline_tag: audio-to-audio
---

# DeFormer-MLX

Pre-converted **Apple MLX** (`fp16`) weights for [facebook/DeFormer](https://huggingface.co/facebook/DeFormer),
Meta FAIR's 12-stem music source separation model, formatted as `.safetensors`
with channels-last (`NHWC`) layout for fast Apple Silicon inference without PyTorch.

## Attribution

DeFormer was created and released by **Meta FAIR** (Or Tal and Yossi Adi).
All model architecture, trained weights, and original code are their work:

- Original model: [facebook/DeFormer](https://huggingface.co/facebook/DeFormer)
- Code: [github.com/facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer)
- Paper: [arXiv:2612.27220](https://arxiv.org/abs/2612.27220)
- License: [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE) (`CC-BY-NC-4.0`)

## What was modified

This repository is a **format and precision conversion only** of the official PyTorch `.pt`
checkpoints from [facebook/DeFormer](https://huggingface.co/facebook/DeFormer):

- Converted the PyTorch `.pt` checkpoints (`deformer_s.pt`, `deformer_m.pt`) to
  Apple MLX fp16 `.safetensors` weights.
- Transposed convolution weights into Apple Silicon channels-last (`NHWC` / `NLC`)
  layout so MLX can run the full DeFormer encoder, De-Mix bottleneck, and decoder.
- Preserved the exact architecture config metadata in each `.config.json` file.

No architecture changes were made. Converted weights are provided under the same
`CC-BY-NC-4.0` license as the original release; commercial use is not permitted.

## Files

| Preset | Weights | Config | Params | Dtype | Size |
| --- | --- | --- | --- | --- | --- |
| `s` (DeFormer-S, fast) | `{s_info["weights_file"]}` | `{s_info["config_file"]}` | {s_info["parameter_count"]:,} | `fp16` | ~{s_mb:.0f} MB |
| `m` (DeFormer-M, high quality) | `{m_info["weights_file"]}` | `{m_info["config_file"]}` | {m_info["parameter_count"]:,} | `fp16` | ~{m_mb:.0f} MB |

Also included:

- `manifest.json` — format version, presets, filenames, parameter counts, dtype, and SHA-256 checksums.
- `checksums.sha256` — SHA-256 checksums for every file in this repository.
- `LICENSE` — exact upstream `CC-BY-NC-4.0` license text.

## Quick usage

Download the native macOS app or CLI from [jake-101/deformer-stems](https://github.com/jake-101/deformer-stems) — it defaults to this repository (`jasperketon3/DeFormer-MLX`) for direct MLX fp16 downloads:

```bash
# DeFormer-S MLX fp16 (fast, ~{s_mb:.0f} MB download)
deformer-stems song.mp3 --model s --backend mlx --dtype fp16 --overlap 0.25

# DeFormer-M MLX fp16 (high quality, ~{m_mb:.0f} MB download)
deformer-stems song.mp3 --model m --backend mlx --dtype fp16

# Optional override if pointing at a mirror/other repo
export DEFORMER_MLX_HF_REPO="jasperketon3/DeFormer-MLX"
```

The CLI downloads `<preset>_fp16.safetensors` and `<preset>.config.json` directly
into `~/.cache/deformer-stems/mlx/` with atomic `.part` downloads, then loads them
with MLX without importing or running PyTorch. Requests for `fp32`, `bf16`, the
`paper` presets, or a missing/unavailable direct file fall back to the official
[facebook/DeFormer](https://huggingface.co/facebook/DeFormer) `.pt` checkpoints and local conversion.

To load the weights directly from Python with MLX:

```python
from deformer_stems.mlx_model import load_mlx_safetensors

model = load_mlx_safetensors(
    "deformer_s_fp16.safetensors",
    "deformer_s.config.json",
    dtype="fp16",
)
```

## Apple Silicon speed (M5 Max, 64 GB, MLX 0.33.0)

Measured on a single 4.0-second window (`176,400` samples @ 44.1 kHz, 12 stems)
after one warmup window, `fp16` MLX:

| Model | Cached load | Time / 4s window | Peak MLX memory | SNR vs PyTorch CPU fp32 |
| --- | --- | --- | --- | --- |
| DeFormer-S (46M) | 0.02 s | **2.10 s** | 7.39 GB | 50.0 dB |
| DeFormer-M (152.5M) | 0.04 s | **10.72 s** | 11.23 GB | 52.0 dB |

A full 209.2-second track with DeFormer-S MLX fp16 (`--overlap 0.25`, 70 windows)
completed end-to-end in 265.8 s (~4 m 26 s) on M5 Max.
"""


def build_manifest(presets_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "dtype": TARGET_DTYPE,
        "layout": "NHWC",
        "framework": "mlx",
        "source_model": {
            "name": "DeFormer",
            "authors": "Meta FAIR (Or Tal and Yossi Adi)",
            "repo": "facebook/DeFormer",
            "url": "https://huggingface.co/facebook/DeFormer",
            "code": "https://github.com/facebookresearch/DeFormer",
            "paper": "https://arxiv.org/abs/2612.27220",
            "license": "CC-BY-NC-4.0",
        },
        "presets": presets_meta,
    }


def write_checksums(out_dir: Path) -> Path:
    """Write `checksums.sha256` covering every bundle file except itself."""
    checksums_path = out_dir / "checksums.sha256"
    lines = []
    for path in sorted(p for p in out_dir.iterdir() if p.is_file()):
        if path.name == "checksums.sha256" or path.name.startswith("."):
            continue
        lines.append(f"{sha256_file(path)}  {path.name}")
    _atomic_write_text(checksums_path, "\n".join(lines) + "\n")
    return checksums_path


def verify_bundle(out_dir: Path, reload_models: bool = True) -> dict[str, Any]:
    """Verify checksums, manifest, configs, model card, and reload all weights into MLX."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from deformer_stems.mlx_model import (
        MLXDeFormer,
        load_mlx_config_json,
        load_weights_into_model,
    )

    out_dir = Path(out_dir)
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    manifest_path = out_dir / "manifest.json"
    checksums_path = out_dir / "checksums.sha256"
    readme_path = out_dir / "README.md"
    license_path = out_dir / "LICENSE"
    for required in (manifest_path, checksums_path, readme_path, license_path):
        check(required.is_file(), f"missing {required.name}")
    if errors:
        raise AssertionError("Bundle verification failed: " + "; ".join(errors))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    check(manifest.get("format_version") == FORMAT_VERSION, "manifest format_version mismatch")
    check(manifest.get("dtype") == TARGET_DTYPE, "manifest dtype must be fp16")
    check(manifest.get("layout") == "NHWC", "manifest layout must be NHWC")

    # Verify checksums.sha256 covers every file and all hashes match.
    listed: set[str] = set()
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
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

    # Verify license and model card frontmatter/attribution.
    license_text = license_path.read_text(encoding="utf-8")
    check(
        license_text.startswith("Attribution-NonCommercial 4.0 International"),
        "LICENSE is not the CC-BY-NC-4.0 text",
    )
    readme = readme_path.read_text(encoding="utf-8")
    check(readme.startswith("---\n"), "README missing YAML frontmatter")
    frontmatter = readme.split("---", 2)[1]
    check("license: cc-by-nc-4.0" in frontmatter, "README frontmatter missing license")
    check(
        "tags: [mlx, apple-silicon, music-source-separation, audio]" in frontmatter,
        "README frontmatter missing tags",
    )
    for needle in (
        "Meta FAIR",
        "Or Tal",
        "Yossi Adi",
        "facebook/DeFormer",
        "github.com/facebookresearch/DeFormer",
        "2612.27220",
        "NHWC",
    ):
        check(needle in readme, f"README missing {needle!r}")

    presets = manifest.get("presets", {})
    for preset in DEFAULT_PRESETS:
        info = presets.get(preset)
        if not isinstance(info, dict):
            errors.append(f"manifest missing preset {preset!r}")
            continue
        weights_path = out_dir / info["weights_file"]
        config_path = out_dir / info["config_file"]
        for path in (weights_path, config_path):
            if not path.is_file():
                errors.append(f"missing preset file {path.name}")
        if not (weights_path.is_file() and config_path.is_file()):
            continue
        check(sha256_file(weights_path) == info.get("weights_sha256"), f"{preset} weights sha mismatch")
        check(sha256_file(config_path) == info.get("config_sha256"), f"{preset} config sha mismatch")
        check(weights_path.stat().st_size == info.get("weights_bytes"), f"{preset} weights size mismatch")
        check(info.get("dtype") == TARGET_DTYPE, f"{preset} manifest dtype mismatch")
        cfg = load_mlx_config_json(config_path)
        check(
            list(info.get("model", "")) == list(f"deformer_{preset}"),
            f"{preset} manifest model id mismatch",
        )
        check(int(info.get("parameter_count", -1)) > 0, f"{preset} missing parameter_count")

        if reload_models:
            model = MLXDeFormer(cfg, compute_dtype=mx.float16)
            expected = dict(tree_flatten(model.parameters()))
            weights = mx.load(str(weights_path))
            if set(weights) != set(expected):
                missing = sorted(set(expected) - set(weights))[:5]
                extra = sorted(set(weights) - set(expected))[:5]
                errors.append(
                    f"{preset} weight key mismatch: missing={missing}, unexpected={extra}"
                )
                continue
            total_params = 0
            for key, weight in weights.items():
                if tuple(weight.shape) != tuple(expected[key].shape):
                    errors.append(
                        f"{preset} shape mismatch for {key}: {weight.shape} != {expected[key].shape}"
                    )
                    break
                if str(weight.dtype) != "mlx.core.float16":
                    errors.append(f"{preset} expected fp16 for {key}, got {weight.dtype}")
                    break
                if not bool(mx.all(mx.isfinite(weight))):
                    errors.append(f"{preset} non-finite values in {key}")
                    break
                total_params += int(math.prod(tuple(weight.shape)))
            else:
                check(
                    total_params == int(info.get("parameter_count", -1)),
                    f"{preset} parameter count mismatch: {total_params}",
                )
                loaded = load_weights_into_model(model, weights, dtype=mx.float16)
                mx.eval(loaded.parameters())
                for key, param in tree_flatten(loaded.parameters()):
                    if not bool(mx.all(mx.isfinite(param))):
                        errors.append(f"{preset} non-finite model param {key}")
                        break
            del model, weights, expected
            mx.clear_cache()

    if errors:
        raise AssertionError("Bundle verification failed: " + "; ".join(errors))
    return manifest


def export_bundle(
    out_dir: Path = DEFAULT_OUT_DIR,
    presets: Sequence[str] = DEFAULT_PRESETS,
    cache_dir: Path | str | None = None,
    license_text: str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Export all presets plus metadata files into `out_dir` and verify."""
    from deformer_stems.checkpoints import get_cache_dir

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_base = Path(cache_dir) if cache_dir is not None else get_cache_dir()

    presets_meta: dict[str, dict[str, Any]] = {}
    for preset in presets:
        if preset not in DEFAULT_PRESETS:
            raise ValueError(f"Unsupported preset for MLX bundle: {preset!r}")
        presets_meta[preset] = export_preset(preset, out_dir, cache_base)

    for preset in DEFAULT_PRESETS:
        if preset not in presets_meta:
            raise ValueError(f"Bundle requires both presets {DEFAULT_PRESETS}, missing {preset!r}")

    ordered_meta = {preset: presets_meta[preset] for preset in DEFAULT_PRESETS}
    _atomic_write_text(out_dir / "README.md", build_readme(ordered_meta))
    _atomic_write_text(out_dir / "LICENSE", license_text if license_text is not None else fetch_license())
    manifest = build_manifest(ordered_meta)
    _atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    write_checksums(out_dir)

    if verify:
        verify_bundle(out_dir, reload_models=True)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export cached DeFormer MLX weights into a Hugging Face model repo bundle."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output bundle directory.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override checkpoint cache base (default: ~/.cache/deformer-stems).",
    )
    parser.add_argument(
        "--license-file",
        type=Path,
        default=None,
        help=f"Local LICENSE file to use instead of fetching {LICENSE_URL}.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip reloading exported safetensors into MLXDeFormer.",
    )
    args = parser.parse_args(argv)

    license_text = (
        args.license_file.read_text(encoding="utf-8") if args.license_file is not None else None
    )
    manifest = export_bundle(
        out_dir=args.out,
        cache_dir=args.cache_dir,
        license_text=license_text,
        verify=not args.no_verify,
    )

    print(f"Exported DeFormer MLX Hugging Face bundle -> {args.out}")
    for preset in DEFAULT_PRESETS:
        info = manifest["presets"][preset]
        size_mb = info["weights_bytes"] / (1024 * 1024)
        print(
            f"  {preset}: {info['weights_file']} ({size_mb:.1f} MiB, "
            f"{info['parameter_count']:,} params, sha256 {info['weights_sha256'][:12]}...) + "
            f"{info['config_file']}"
        )
    print("  manifest.json, checksums.sha256, LICENSE, README.md")
    if not args.no_verify:
        print("Verified SHA-256 checksums and reloaded every preset into MLXDeFormer (finite fp16).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
