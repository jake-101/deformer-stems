"""Stem Fission preset metadata, direct MLX downloads, and PyTorch ``.pt`` fallback.

This module intentionally has **no top-level PyTorch or MLX import**.  The direct
Hugging Face MLX path only needs ``urllib`` (and ``numpy``/MLX when saving or
loading safetensors).  Local conversion of upstream ``.pt`` checkpoints imports
``torch`` lazily inside the conversion function so the lean MLX-only application
bundle can run Stem Fission without PyTorch installed.
"""

from __future__ import annotations

import os
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .checkpoints import HF_RESOLVE_BASE, download_file_atomic, get_cache_dir

# ---------------------------------------------------------------------------
# Preset metadata (mirrors facebookresearch/stem-fission models.py)
# ---------------------------------------------------------------------------

STEM_FISSION_PT_BASE_URL = "https://huggingface.co/facebook/stem-fission/resolve/main"

# Built-in published MLX weights repo on Hugging Face.  Overridable at runtime
# with the ``STEM_FISSION_MLX_HF_REPO`` environment variable or
# ``--stem-fission-hf-repo``.
DEFAULT_STEM_FISSION_MLX_HF_REPO: str = "jasperketon3/stem-fission-mlx"
STEM_FISSION_MLX_HF_REPO_ENV = "STEM_FISSION_MLX_HF_REPO"

# Chosen conversion/precision dtype stored in every cache config and
# safetensors metadata (no dtype suffix in cache filenames).
STEM_FISSION_MLX_DTYPE = "fp16"

STEM_FISSION_CLI_MODELS: tuple[str, ...] = (
    "fission-small",
    "fission-large",
    "fission-dereverb",
)

STEM_FISSION_QUALITIES: tuple[str, ...] = ("medium", "high", "highest")


@dataclass(frozen=True)
class StemFissionPresetSpec:
    """Static architecture and filename metadata for one Stem Fission model."""

    preset: str
    upstream_model: str
    stems: tuple[str, ...]
    residual: str | None
    extend_edges: bool
    default_quality: str
    encoder: dict[str, Any]
    separator: dict[str, Any]
    config_filename: str
    encoder_filename: str
    # (separator stem names in output order, cache filename, upstream .pt filename)
    separator_groups: tuple[tuple[tuple[str, ...], str, str], ...]
    encoder_pt_filename: str

    @property
    def weight_filenames(self) -> tuple[str, ...]:
        names = [self.encoder_filename]
        names.extend(group[1] for group in self.separator_groups)
        return tuple(names)

    @property
    def required_filenames(self) -> tuple[str, ...]:
        return (*self.weight_filenames, self.config_filename)

    @property
    def pt_filenames(self) -> tuple[str, ...]:
        return (
            self.encoder_pt_filename,
            *(group[2] for group in self.separator_groups),
        )


STEM_FISSION_SPECS: dict[str, StemFissionPresetSpec] = {
    "fission-small": StemFissionPresetSpec(
        preset="fission-small",
        upstream_model="v1-Small",
        stems=("vocals", "drums", "bass", "other"),
        residual=None,
        extend_edges=True,
        default_quality="medium",
        encoder={"dim": 1024, "depth": 24, "heads": 16, "loudest_channel": False},
        separator={
            "stems": 4,
            "dim": 384,
            "heads": 6,
            "bands": 128,
            "spectral_dim": 128,
            "spectral_heads": 4,
            "feature_layers": 25,
            "feature_dim": 1024,
            "refinement_passes": 0,
            "strides": [1, 2, 4, 8, 8, 4, 2, 1],
            "conv_kernel": 9,
            "value_gain": True,
            "band_bias": False,
        },
        config_filename="stem_fission_v1_small.config.json",
        encoder_filename="stem_fission_v1_small_encoder.safetensors",
        separator_groups=(
            (
                ("drums", "bass", "other", "vocals"),
                "stem_fission_v1_small_separator.safetensors",
                "stem-fission-v1-Small-separator-967e9642.pt",
            ),
        ),
        encoder_pt_filename="stem-fission-v1-Small-encoder-da2aaa09.pt",
    ),
    "fission-large": StemFissionPresetSpec(
        preset="fission-large",
        upstream_model="v1-Large",
        stems=("vocals", "drums", "bass", "other"),
        residual="other",
        extend_edges=True,
        default_quality="highest",
        encoder={"dim": 1280, "depth": 32, "heads": 16, "loudest_channel": False},
        separator={
            "stems": 1,
            "dim": 512,
            "heads": 8,
            "bands": 256,
            "spectral_dim": 192,
            "spectral_heads": 8,
            "feature_layers": 33,
            "feature_dim": 1024,
            "refinement_passes": 3,
            "strides": [1, 1, 1, 1, 1, 1, 1, 1],
            "conv_kernel": 0,
            "value_gain": False,
            "band_bias": False,
        },
        config_filename="stem_fission_v1_large.config.json",
        encoder_filename="stem_fission_v1_large_encoder.safetensors",
        separator_groups=(
            (
                ("vocals",),
                "stem_fission_v1_large_vocals.safetensors",
                "stem-fission-v1-Large-vocals-9b7b98a7.pt",
            ),
            (
                ("drums",),
                "stem_fission_v1_large_drums.safetensors",
                "stem-fission-v1-Large-drums-d6cba0a7.pt",
            ),
            (
                ("bass",),
                "stem_fission_v1_large_bass.safetensors",
                "stem-fission-v1-Large-bass-ebeedc44.pt",
            ),
        ),
        encoder_pt_filename="stem-fission-v1-Large-encoder-8045edcd.pt",
    ),
    "fission-dereverb": StemFissionPresetSpec(
        preset="fission-dereverb",
        upstream_model="dereverb-v1-Large",
        stems=("vocals", "reverb"),
        residual="reverb",
        extend_edges=False,
        default_quality="highest",
        encoder={"dim": 1280, "depth": 32, "heads": 16, "loudest_channel": True},
        separator={
            "stems": 1,
            "dim": 512,
            "heads": 8,
            "bands": 256,
            "spectral_dim": 192,
            "spectral_heads": 8,
            "feature_layers": 33,
            "feature_dim": 1024,
            "refinement_passes": 0,
            "strides": [1, 1, 1, 1, 1, 1, 1, 1],
            "conv_kernel": 0,
            "value_gain": True,
            "band_bias": True,
        },
        config_filename="stem_fission_dereverb_v1_large.config.json",
        encoder_filename="stem_fission_dereverb_v1_large_encoder.safetensors",
        separator_groups=(
            (
                ("vocals",),
                "stem_fission_dereverb_v1_large_separator.safetensors",
                "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt",
            ),
        ),
        encoder_pt_filename="stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
    ),
}

# Convenience alias used by the CLI and tests.
STEM_FISSION_MLX_HF_DIRECT_PRESETS = STEM_FISSION_CLI_MODELS


class StemFissionBundleUnavailableError(RuntimeError):
    """Raised when a direct Hugging Face MLX bundle file cannot be downloaded."""


@dataclass(frozen=True)
class StemFissionBundleFiles:
    """Resolved local cache paths for one Stem Fission model."""

    preset: str
    repo: str | None
    config_path: Path
    encoder_path: Path
    separator_paths: dict[str, Path]
    separator_stems: dict[str, tuple[str, ...]]

    @property
    def weights_paths(self) -> dict[str, Path]:
        out: dict[str, Path] = {"encoder": self.encoder_path}
        out.update(self.separator_paths)
        return out

    @property
    def all_paths(self) -> tuple[Path, ...]:
        return (self.config_path, self.encoder_path, *self.separator_paths.values())


def is_stem_fission_model(model: str | None) -> bool:
    return str(model) in STEM_FISSION_SPECS


def get_stem_fission_spec(model: str) -> StemFissionPresetSpec:
    try:
        return STEM_FISSION_SPECS[str(model)]
    except KeyError as exc:
        valid = ", ".join(STEM_FISSION_CLI_MODELS)
        raise ValueError(f"Unknown Stem Fission model {model!r}; expected one of: {valid}") from exc


def get_stem_fission_hf_repo(override: str | None = None) -> str | None:
    """Resolve the MLX HF repo id from flag > ``STEM_FISSION_MLX_HF_REPO`` > default."""
    raw = override
    if raw is None or not raw.strip():
        raw = os.environ.get(STEM_FISSION_MLX_HF_REPO_ENV)
    if raw is None or not raw.strip():
        raw = DEFAULT_STEM_FISSION_MLX_HF_REPO
    if raw is None:
        return None
    repo = raw.strip().strip("/")
    if repo.startswith(f"{HF_RESOLVE_BASE}/"):
        repo = repo[len(HF_RESOLVE_BASE) + 1 :].strip("/")
    return repo or None


def stem_fission_hf_filenames(preset: str) -> tuple[str, ...]:
    """Return the exact cache/HF filenames for ``preset`` in download order."""
    return get_stem_fission_spec(preset).required_filenames


def stem_fission_hf_url(repo: str, filename: str) -> str:
    """Return the direct Hugging Face ``resolve/main`` URL for a bundle file."""
    return f"{HF_RESOLVE_BASE}/{repo}/resolve/main/{filename}"


def stem_fission_pt_url(filename: str) -> str:
    """Return the direct upstream ``facebook/stem-fission`` ``.pt`` URL."""
    return f"{STEM_FISSION_PT_BASE_URL}/{filename}"


def get_stem_fission_mlx_cache_dir(cache_dir: Path | None = None) -> Path:
    base = Path(cache_dir) if cache_dir is not None else get_cache_dir()
    return base / "mlx"


def get_stem_fission_pt_cache_dir(cache_dir: Path | None = None) -> Path:
    base = Path(cache_dir) if cache_dir is not None else get_cache_dir()
    return base / "stem-fission-pt"


def stem_fission_cache_paths(
    preset: str, cache_dir: Path | None = None
) -> tuple[dict[str, Path], Path]:
    """Return ``(component_paths, config_path)`` for exact MLX cache filenames."""
    spec = get_stem_fission_spec(preset)
    mlx_dir = get_stem_fission_mlx_cache_dir(cache_dir)
    components: dict[str, Path] = {"encoder": mlx_dir / spec.encoder_filename}
    for group_index, (_stems, filename, _pt) in enumerate(spec.separator_groups):
        key = "separator" if len(spec.separator_groups) == 1 else f"separator_{group_index}"
        components[key] = mlx_dir / filename
    return components, mlx_dir / spec.config_filename


def _bundle_cached(preset: str, cache_dir: Path | None = None) -> bool:
    spec = get_stem_fission_spec(preset)
    mlx_dir = get_stem_fission_mlx_cache_dir(cache_dir)
    for filename in spec.required_filenames:
        path = mlx_dir / filename
        if not path.is_file() or path.stat().st_size <= 0:
            return False
    return True


def stem_fission_needs_download(
    preset: str, cache_dir: Path | None = None
) -> bool:
    """Return True when any exact cache file for ``preset`` is missing."""
    get_stem_fission_spec(preset)
    return not _bundle_cached(preset, cache_dir)


def _bundle_files_from_cache(
    preset: str,
    cache_dir: Path | None,
    repo: str | None,
) -> StemFissionBundleFiles:
    spec = get_stem_fission_spec(preset)
    components, config_path = stem_fission_cache_paths(preset, cache_dir=cache_dir)
    separator_paths: dict[str, Path] = {}
    separator_stems: dict[str, tuple[str, ...]] = {}
    for group_index, (stems, filename, _pt) in enumerate(spec.separator_groups):
        key = "separator" if len(spec.separator_groups) == 1 else f"separator_{group_index}"
        separator_paths[key] = components[key]
        separator_stems[key] = stems
    return StemFissionBundleFiles(
        preset=preset,
        repo=repo,
        config_path=config_path,
        encoder_path=components["encoder"],
        separator_paths=separator_paths,
        separator_stems=separator_stems,
    )


def _default_downloader(
    url: str, dest: Path, progress_callback: Callable[[int, int | None], None]
) -> Path:
    return download_file_atomic(url, dest, progress_callback=progress_callback)


def _download_to(
    url: str,
    dest: Path,
    callback: Callable[[int, int | None], None],
    downloader: Callable[..., Path] | None,
) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        size = dest.stat().st_size
        callback(size, size)
        return dest
    fetch = downloader if downloader is not None else _default_downloader
    result = fetch(url, dest, callback)
    dest = Path(result)
    if not dest.is_file() or dest.stat().st_size <= 0:
        raise StemFissionBundleUnavailableError(
            f"Downloaded file is missing or empty: {dest}"
        )
    return dest


def _try_direct_mlx_download(
    preset: str,
    repo: str,
    cache_dir: Path | None,
    progress_callback: Callable[[str, str, int, int | None, int, int], None] | None,
    downloader: Callable[..., Path] | None,
    file_indices: dict[str, tuple[int, int]] | None = None,
) -> bool:
    """Attempt direct HF MLX download; on any failure return False for fallback."""
    spec = get_stem_fission_spec(preset)
    mlx_dir = get_stem_fission_mlx_cache_dir(cache_dir)
    filenames = spec.required_filenames
    for pos, filename in enumerate(filenames, start=1):
        dest = mlx_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            if progress_callback is not None:
                size = dest.stat().st_size
                idx, count = (
                    file_indices[filename] if file_indices and filename in file_indices else (pos, len(filenames))
                )
                progress_callback(preset, filename, size, size, idx, count)
            continue
        idx, count = (
            file_indices[filename] if file_indices and filename in file_indices else (pos, len(filenames))
        )

        def _cb(downloaded: int, total: int | None, _f=filename, _i=idx, _c=count) -> None:
            if progress_callback is not None:
                progress_callback(preset, _f, int(downloaded), total, _i, _c)

        try:
            _download_to(
                stem_fission_hf_url(repo, filename),
                dest,
                _cb,
                downloader,
            )
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, RuntimeError):
            return False
    return _bundle_cached(preset, cache_dir)


def _download_pt_files(
    preset: str,
    cache_dir: Path | None,
    downloader: Callable[..., Path] | None,
    progress_callback: Callable[[str, str, int, int | None, int, int], None] | None,
    file_indices: dict[str, tuple[int, int]] | None,
) -> dict[str, Path]:
    spec = get_stem_fission_spec(preset)
    pt_dir = get_stem_fission_pt_cache_dir(cache_dir)
    result: dict[str, Path] = {}
    # Map upstream .pt names to their corresponding target cache filenames so
    # download progress lines up with the model's target file slots.
    pt_to_target: dict[str, str] = {spec.encoder_pt_filename: spec.encoder_filename}
    for _stems, target_name, pt_name in spec.separator_groups:
        pt_to_target[pt_name] = target_name
    total_files = len(spec.required_filenames)
    for pos, pt_name in enumerate(spec.pt_filenames, start=1):
        dest = pt_dir / pt_name
        target_name = pt_to_target[pt_name]
        idx, count = (
            file_indices[target_name]
            if file_indices and target_name in file_indices
            else (pos, total_files)
        )

        def _cb(downloaded: int, total: int | None, _p=pt_name, _i=idx, _c=count) -> None:
            if progress_callback is not None:
                progress_callback(preset, _p, int(downloaded), total, _i, _c)

        try:
            result[pt_name] = _download_to(
                stem_fission_pt_url(pt_name), dest, _cb, downloader
            )
        except Exception as exc:  # noqa: BLE001 - clear fallback error
            if isinstance(exc, StemFissionBundleUnavailableError):
                raise
            raise StemFissionBundleUnavailableError(
                f"Failed to download upstream checkpoint {pt_name} from "
                f"{stem_fission_pt_url(pt_name)}: {exc}"
            ) from exc
    return result


def _fallback_convert_pt(
    preset: str,
    cache_dir: Path | None,
    downloader: Callable[..., Path] | None,
    converter: Callable[..., Any] | None,
    progress_callback: Callable[[str, str, int, int | None, int, int], None] | None,
    file_indices: dict[str, tuple[int, int]] | None,
) -> None:
    spec = get_stem_fission_spec(preset)
    pt_paths = _download_pt_files(
        preset, cache_dir, downloader, progress_callback, file_indices
    )
    if converter is None:
        from .stem_fission_mlx import convert_stem_fission_from_pt

        converter = convert_stem_fission_from_pt
    converter(
        preset,
        pt_paths,
        cache_dir=cache_dir,
        dtype=STEM_FISSION_MLX_DTYPE,
    )
    components, config_path = stem_fission_cache_paths(preset, cache_dir=cache_dir)
    targets = [*components.values(), config_path]
    total_files = len(spec.required_filenames)
    for pos, (target_path, target_name) in enumerate(
        zip(targets, (*spec.weight_filenames, spec.config_filename)), start=1
    ):
        if not target_path.is_file() or target_path.stat().st_size <= 0:
            raise StemFissionBundleUnavailableError(
                f"Local conversion did not produce {target_path}"
            )
        if progress_callback is not None:
            size = target_path.stat().st_size
            idx, count = (
                file_indices[target_name]
                if file_indices and target_name in file_indices
                else (pos, total_files)
            )
            progress_callback(preset, target_name, size, size, idx, count)


def resolve_stem_fission_checkpoint(
    preset: str,
    repo: str | None = None,
    cache_dir: Path | None = None,
    downloader: Callable[..., Path] | None = None,
    converter: Callable[..., Any] | None = None,
    progress_callback: Callable[[str, str, int, int | None, int, int], None] | None = None,
) -> StemFissionBundleFiles:
    """Resolve exact MLX cache files for ``preset``.

    Tries ``STEM_FISSION_MLX_HF_REPO`` first (default
    ``jasperketon3/stem-fission-mlx``).  If any file returns a network/404 error,
    falls back to downloading the upstream ``facebook/stem-fission`` ``.pt``
    files into ``<cache>/stem-fission-pt/`` and converting them locally.
    """
    spec = get_stem_fission_spec(preset)
    if _bundle_cached(preset, cache_dir):
        return _bundle_files_from_cache(preset, cache_dir, repo)

    resolved_repo = get_stem_fission_hf_repo(repo)
    if resolved_repo:
        if _try_direct_mlx_download(
            preset,
            resolved_repo,
            cache_dir,
            progress_callback,
            downloader,
            None,
        ):
            return _bundle_files_from_cache(preset, cache_dir, resolved_repo)

    _fallback_convert_pt(
        preset,
        cache_dir,
        downloader,
        converter,
        progress_callback,
        None,
    )
    if not _bundle_cached(preset, cache_dir):
        missing = [
            name
            for name in spec.required_filenames
            if not (get_stem_fission_mlx_cache_dir(cache_dir) / name).is_file()
        ]
        raise StemFissionBundleUnavailableError(
            f"Stem Fission cache incomplete after fallback conversion: missing {missing}"
        )
    return _bundle_files_from_cache(preset, cache_dir, "facebook/stem-fission")


def convert_stem_fission_preset(
    preset: str,
    cache_dir: Path | None = None,
    dtype: str = STEM_FISSION_MLX_DTYPE,
    downloader: Callable[..., Path] | None = None,
    converter: Callable[..., Any] | None = None,
) -> dict[str, Path]:
    """Download (if needed) upstream ``.pt`` weights and convert to MLX cache files."""
    get_stem_fission_spec(preset)
    pt_paths = _download_pt_files(preset, cache_dir, downloader, None, None)
    if converter is None:
        from .stem_fission_mlx import convert_stem_fission_from_pt

        converter = convert_stem_fission_from_pt
    return converter(preset, pt_paths, cache_dir=cache_dir, dtype=dtype)


def prefetch_stem_fission_models(
    models: list[str] | tuple[str, ...],
    repo: str | None = None,
    cache_dir: Path | None = None,
    progress_callback: Callable[[str, str, int, int | None, int, int], None] | None = None,
    downloader: Callable[..., Path] | None = None,
    converter: Callable[..., Any] | None = None,
) -> dict[str, StemFissionBundleFiles]:
    """Download exact MLX cache bundles for one or more Stem Fission presets."""
    ordered: list[str] = []
    for raw in models:
        name = str(raw).strip().lower()
        if name not in STEM_FISSION_SPECS:
            raise ValueError(
                f"Unknown Stem Fission download preset {raw!r}; expected one of: "
                f"{', '.join(STEM_FISSION_CLI_MODELS)}"
            )
        if name not in ordered:
            ordered.append(name)
    if not ordered:
        raise ValueError("At least one Stem Fission model preset is required for download")

    specs = {preset: get_stem_fission_spec(preset) for preset in ordered}
    file_indices: dict[str, tuple[int, int]] = {}
    total_files = sum(len(specs[p].required_filenames) for p in ordered)
    running = 0
    for preset in ordered:
        for filename in specs[preset].required_filenames:
            running += 1
            file_indices[f"{preset}:{filename}"] = (running, total_files)

    resolved_repo = get_stem_fission_hf_repo(repo)
    results: dict[str, StemFissionBundleFiles] = {}
    direct_unavailable = resolved_repo is None

    for preset in ordered:
        spec = specs[preset]
        per_model_indices = {
            filename: file_indices[f"{preset}:{filename}"]
            for filename in spec.required_filenames
        }
        if _bundle_cached(preset, cache_dir):
            # Emit cached file progress events (same style as DeFormer prefetch).
            if progress_callback is not None:
                for filename in spec.required_filenames:
                    size = (get_stem_fission_mlx_cache_dir(cache_dir) / filename).stat().st_size
                    idx, cnt = per_model_indices[filename]
                    progress_callback(preset, filename, size, size, idx, cnt)
            results[preset] = _bundle_files_from_cache(preset, cache_dir, resolved_repo)
            continue

        if not direct_unavailable and resolved_repo is not None:
            ok = _try_direct_mlx_download(
                preset,
                resolved_repo,
                cache_dir,
                progress_callback,
                downloader,
                per_model_indices,
            )
            if ok:
                results[preset] = _bundle_files_from_cache(preset, cache_dir, resolved_repo)
                continue
            # Remember failure so subsequent models skip the doomed direct attempt.
            direct_unavailable = True

        _fallback_convert_pt(
            preset,
            cache_dir,
            downloader,
            converter,
            progress_callback,
            per_model_indices,
        )
        if not _bundle_cached(preset, cache_dir):
            raise StemFissionBundleUnavailableError(
                f"Stem Fission cache incomplete after fallback conversion for {preset}"
            )
        results[preset] = _bundle_files_from_cache(
            preset, cache_dir, "facebook/stem-fission"
        )

    return results


def list_missing_stem_fission_files(
    preset: str, cache_dir: Path | None = None
) -> list[str]:
    """Return exact cache filenames missing for ``preset``."""
    spec = get_stem_fission_spec(preset)
    mlx_dir = get_stem_fission_mlx_cache_dir(cache_dir)
    missing: list[str] = []
    for filename in spec.required_filenames:
        path = mlx_dir / filename
        if not path.is_file() or path.stat().st_size <= 0:
            missing.append(filename)
    return missing
