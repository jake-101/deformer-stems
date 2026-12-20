"""Checkpoint presets, resolution, and atomic Hugging Face caching."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

HF_BASE_URL = "https://huggingface.co/facebook/DeFormer/resolve/main"

MODEL_PRESETS: dict[str, str] = {
    "m": "deformer_m.pt",
    "s": "deformer_s.pt",
    "paper": "deformer_paper.pt",
    "paper_adv": "deformer_paper_adv.pt",
}

DEFAULT_MODEL = "m"
CACHE_DIR_ENV = "DEFORMER_STEMS_CACHE_DIR"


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
