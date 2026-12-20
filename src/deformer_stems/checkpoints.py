"""Checkpoint presets, resolution, and atomic Hugging Face caching."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HF_BASE_URL = "https://huggingface.co/facebook/DeFormer/resolve/main"
HF_RESOLVE_BASE = "https://huggingface.co"

MODEL_PRESETS: dict[str, str] = {
    "m": "deformer_m.pt",
    "s": "deformer_s.pt",
    "paper": "deformer_paper.pt",
    "paper_adv": "deformer_paper_adv.pt",
}

DEFAULT_MODEL = "m"
CACHE_DIR_ENV = "DEFORMER_STEMS_CACHE_DIR"

# ---------------------------------------------------------------------------
# Direct pre-converted MLX weights on Hugging Face (zero-PyTorch fast path)
# ---------------------------------------------------------------------------

# Built-in published MLX weights repo on Hugging Face. Overridable at runtime
# with the `DEFORMER_MLX_HF_REPO` environment variable or `--mlx-hf-repo`.
DEFAULT_MLX_HF_REPO: str | None = "jasperketon3/DeFormer-MLX"
MLX_HF_REPO_ENV = "DEFORMER_MLX_HF_REPO"
MLX_HF_DIRECT_PRESETS: tuple[str, ...] = ("s", "m")
MLX_HF_DIRECT_DTYPES: tuple[str, ...] = ("auto", "fp16")


class MLXBundleUnavailableError(RuntimeError):
    """Raised when a direct Hugging Face MLX bundle file cannot be downloaded."""


@dataclass(frozen=True)
class MLXBundleFiles:
    """Resolved local paths for a direct Hugging Face MLX safetensors preset."""

    preset: str
    repo: str
    weights_path: Path
    config_path: Path


def get_mlx_hf_repo(override: str | None = None) -> str | None:
    """Resolve the MLX HF repo id from flag > `DEFORMER_MLX_HF_REPO` > default."""
    raw = override
    if raw is None or not raw.strip():
        raw = os.environ.get(MLX_HF_REPO_ENV)
    if raw is None or not raw.strip():
        raw = DEFAULT_MLX_HF_REPO
    if raw is None:
        return None
    repo = raw.strip().strip("/")
    if repo.startswith(f"{HF_RESOLVE_BASE}/"):
        repo = repo[len(HF_RESOLVE_BASE) + 1 :].strip("/")
    return repo or None


def mlx_hf_filenames(preset: str) -> tuple[str, str]:
    """Return `(weights_filename, config_filename)` for a direct MLX HF preset."""
    if preset not in MODEL_PRESETS:
        valid = ", ".join(MODEL_PRESETS)
        raise ValueError(f"Unknown model preset {preset!r}; expected one of: {valid}")
    return f"deformer_{preset}_fp16.safetensors", f"deformer_{preset}.config.json"


def mlx_hf_url(repo: str, filename: str) -> str:
    """Return the direct Hugging Face `resolve/main` URL for a bundle file."""
    return f"{HF_RESOLVE_BASE}/{repo}/resolve/main/{filename}"


def mlx_direct_cache_paths(
    preset: str, cache_dir: Path | None = None
) -> tuple[Path, Path]:
    """Cache paths under `~/.cache/deformer-stems/mlx/` for a direct MLX preset."""
    base = Path(cache_dir) if cache_dir is not None else get_cache_dir()
    weights_name, config_name = mlx_hf_filenames(preset)
    mlx_dir = base / "mlx"
    return mlx_dir / weights_name, mlx_dir / config_name


def mlx_direct_applies(
    model: str,
    dtype: str = "auto",
    ckpt: str | None = None,
    repo: str | None = None,
) -> bool:
    """Return True when the direct MLX HF bundle path can satisfy this request."""
    if ckpt is not None:
        return False
    if model not in MLX_HF_DIRECT_PRESETS:
        return False
    if dtype not in MLX_HF_DIRECT_DTYPES:
        return False
    return get_mlx_hf_repo(repo) is not None


def _mlx_bundle_cached(weights_path: Path, config_path: Path) -> bool:
    return (
        weights_path.is_file()
        and weights_path.stat().st_size > 0
        and config_path.is_file()
        and config_path.stat().st_size > 0
    )


def mlx_direct_needs_download(
    model: str,
    dtype: str = "auto",
    ckpt: str | None = None,
    repo: str | None = None,
    cache_dir: Path | None = None,
) -> bool:
    """Return True when using the direct MLX HF path would download weights/config."""
    if not mlx_direct_applies(model, dtype=dtype, ckpt=ckpt, repo=repo):
        return False
    weights_path, config_path = mlx_direct_cache_paths(model, cache_dir=cache_dir)
    return not _mlx_bundle_cached(weights_path, config_path)


def _ensure_mlx_file(
    url: str,
    dest: Path,
    downloader: Callable[[str, Path], Path] | None,
    filename: str,
) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    try:
        if downloader is not None:
            return downloader(url, dest)
        return download_file_atomic(url, dest, progress_callback=_stderr_progress(filename))
    except MLXBundleUnavailableError:
        raise
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise MLXBundleUnavailableError(f"MLX weights unavailable at {url}: {exc}") from exc


def resolve_mlx_direct_checkpoint(
    model: str = DEFAULT_MODEL,
    dtype: str = "auto",
    ckpt: str | None = None,
    repo: str | None = None,
    cache_dir: Path | None = None,
    downloader: Callable[[str, Path], Path] | None = None,
) -> MLXBundleFiles | None:
    """Resolve/download `(fp16 .safetensors + .config.json)` from a MLX HF repo.

    Returns ``None`` when this request must use the existing `facebook/DeFormer`
    `.pt` + local MLX conversion path: repo unset, preset `paper*`, explicit
    `--ckpt`, a non-fp16 dtype such as `fp32`/`bf16`, or when a remote MLX file
    is missing/unavailable (network/404 errors fall back transparently).
    """
    if not mlx_direct_applies(model, dtype=dtype, ckpt=ckpt, repo=repo):
        return None
    resolved_repo = get_mlx_hf_repo(repo)
    assert resolved_repo is not None
    weights_name, config_name = mlx_hf_filenames(model)
    weights_path, config_path = mlx_direct_cache_paths(model, cache_dir=cache_dir)
    try:
        _ensure_mlx_file(
            mlx_hf_url(resolved_repo, weights_name),
            weights_path,
            downloader,
            weights_name,
        )
        _ensure_mlx_file(
            mlx_hf_url(resolved_repo, config_name),
            config_path,
            downloader,
            config_name,
        )
    except MLXBundleUnavailableError:
        return None
    return MLXBundleFiles(
        preset=model,
        repo=resolved_repo,
        weights_path=weights_path,
        config_path=config_path,
    )


def prefetch_mlx_models(
    models: list[str] | tuple[str, ...],
    repo: str | None = None,
    cache_dir: Path | None = None,
    progress_callback: Callable[[str, str, int, int | None, int, int], None] | None = None,
    downloader: Callable[[str, Path, Callable[[int, int | None], None]], Path] | None = None,
) -> dict[str, MLXBundleFiles]:
    """Download pre-converted fp16 MLX weights + configs for `models` from Hugging Face.

    Only the `s` and `m` presets are available as direct MLX bundles. Existing
    complete files are reused without network access. Returns a mapping of
    preset -> `MLXBundleFiles` with local cache paths.
    """
    ordered: list[str] = []
    for raw in models:
        name = str(raw).strip().lower()
        if name not in MLX_HF_DIRECT_PRESETS:
            raise ValueError(
                f"Unknown MLX download preset {raw!r}; expected one of: "
                f"{', '.join(MLX_HF_DIRECT_PRESETS)}"
            )
        if name not in ordered:
            ordered.append(name)
    if not ordered:
        raise ValueError("At least one model preset (s or m) is required for download")

    resolved_repo = get_mlx_hf_repo(repo)
    if resolved_repo is None:
        raise RuntimeError(
            "No Hugging Face MLX repo is configured; pass --mlx-hf-repo or set DEFORMER_MLX_HF_REPO."
        )

    tasks: list[tuple[str, str, Path, str]] = []
    for model in ordered:
        weights_name, config_name = mlx_hf_filenames(model)
        weights_path, config_path = mlx_direct_cache_paths(model, cache_dir=cache_dir)
        tasks.append((model, weights_name, weights_path, mlx_hf_url(resolved_repo, weights_name)))
        tasks.append((model, config_name, config_path, mlx_hf_url(resolved_repo, config_name)))

    def _default_download(url: str, dest: Path, cb: Callable[[int, int | None], None]) -> Path:
        return download_file_atomic(url, dest, progress_callback=cb)

    fetch = downloader if downloader is not None else _default_download
    file_count = len(tasks)
    result: dict[str, MLXBundleFiles] = {}

    for model in ordered:
        weights_path, config_path = mlx_direct_cache_paths(model, cache_dir=cache_dir)
        result[model] = MLXBundleFiles(
            preset=model,
            repo=resolved_repo,
            weights_path=weights_path,
            config_path=config_path,
        )

    for file_index, (model, filename, dest, url) in enumerate(tasks, start=1):
        total_size: int | None = None

        def _cb(downloaded: int, total: int | None, _model=model, _filename=filename, _index=file_index) -> None:
            nonlocal total_size
            if total is not None:
                total_size = total
            if progress_callback is not None:
                progress_callback(
                    _model, _filename, int(downloaded), total, _index, file_count
                )

        if dest.is_file() and dest.stat().st_size > 0:
            size = dest.stat().st_size
            if progress_callback is not None:
                progress_callback(model, filename, size, size, file_index, file_count)
            continue
        try:
            fetch(url, dest, _cb)
        except Exception as exc:
            raise MLXBundleUnavailableError(f"Failed to download {filename} from {url}: {exc}") from exc
        if not dest.is_file() or dest.stat().st_size == 0:
            raise MLXBundleUnavailableError(f"Downloaded file is missing or empty: {dest}")

    return result


def get_cache_dir() -> Path:
    """Return the checkpoint cache directory (outside the repository)."""
    override = os.environ.get(CACHE_DIR_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "deformer-stems"


def preset_url(model: str) -> str:
    """Return the Hugging Face download URL for a preset model name."""
    if model not in MODEL_PRESETS:
        valid = ", ".join(MODEL_PRESETS)
        raise ValueError(f"Unknown model preset {model!r}; expected one of: {valid}")
    return f"{HF_BASE_URL}/{MODEL_PRESETS[model]}"


def is_url(value: str) -> bool:
    """Return True if `value` looks like an HTTP(S) URL."""
    return value.startswith(("http://", "https://"))


def _url_cache_filename(url: str) -> str:
    """Derive a collision-safe cache filename for an arbitrary checkpoint URL."""
    parsed = urllib.parse.urlparse(url)
    base = Path(parsed.path).name or "checkpoint.pt"
    if url.startswith(f"{HF_BASE_URL}/") and base in MODEL_PRESETS.values():
        return base
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    stem = Path(base).stem or "checkpoint"
    suffix = Path(base).suffix or ".pt"
    return f"{stem}-{digest}{suffix}"


def download_file_atomic(
    url: str,
    dest: Path,
    progress_callback: Callable[[int, int | None], None] | None = None,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download `url` to `dest` atomically via a `.part` temporary file."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.{os.getpid()}.part")

    req = urllib.request.Request(url, headers={"User-Agent": "deformer-stems/0.1.0"})
    try:
        with urllib.request.urlopen(req) as resp:
            total_header = resp.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else None
            downloaded = 0
            with open(part_path, "wb") as fh:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback is not None:
                        progress_callback(downloaded, total_bytes)
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(part_path, dest)
    except BaseException:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise
    return dest


def _stderr_progress(filename: str) -> Callable[[int, int | None], None]:
    """Return a simple progress reporter writing to stderr."""
    last_pct = -1

    def _report(downloaded: int, total: int | None) -> None:
        nonlocal last_pct
        mb_done = downloaded / (1024 * 1024)
        if total:
            pct = int(downloaded * 100 / total)
            if pct == last_pct and downloaded < total:
                return
            last_pct = pct
            mb_total = total / (1024 * 1024)
            end = "\n" if downloaded >= total else "\r"
            sys.stderr.write(f"Downloading {filename}: {mb_done:.1f}/{mb_total:.1f} MiB ({pct}%){end}")
        else:
            sys.stderr.write(f"Downloading {filename}: {mb_done:.1f} MiB\r")
        sys.stderr.flush()

    return _report


def resolve_checkpoint(
    model: str = DEFAULT_MODEL,
    ckpt: str | None = None,
    cache_dir: Path | None = None,
    downloader: Callable[[str, Path], Path] | None = None,
) -> Path:
    """Resolve a local checkpoint path, downloading to the cache if needed.

    Args:
        model: Preset name (`m`, `s`, `paper`, `paper_adv`). Ignored when `ckpt` is set.
        ckpt: Explicit local file path or HTTP(S) URL.
        cache_dir: Optional override for the checkpoint cache directory.
        downloader: Optional callable `(url, dest) -> Path` for testing.
    """
    target_cache = Path(cache_dir) if cache_dir is not None else get_cache_dir()

    if ckpt is not None:
        if is_url(ckpt):
            url = ckpt
            filename = _url_cache_filename(url)
        else:
            local_path = Path(ckpt).expanduser()
            if not local_path.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {local_path}")
            return local_path.resolve()
    else:
        url = preset_url(model)
        filename = MODEL_PRESETS[model]

    dest = target_cache / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    if downloader is not None:
        return downloader(url, dest)

    try:
        return download_file_atomic(url, dest, progress_callback=_stderr_progress(filename))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download checkpoint from {url}: {exc}") from exc


def checkpoint_needs_download(
    model: str = DEFAULT_MODEL,
    ckpt: str | None = None,
    cache_dir: Path | None = None,
) -> bool:
    """Return True when resolving this checkpoint would download a file from the network."""
    target_cache = Path(cache_dir) if cache_dir is not None else get_cache_dir()
    if ckpt is not None:
        if not is_url(ckpt):
            return False
        dest = target_cache / _url_cache_filename(ckpt)
    else:
        preset_url(model)  # validate the preset name
        dest = target_cache / MODEL_PRESETS[model]
    return not (dest.is_file() and dest.stat().st_size > 0)
