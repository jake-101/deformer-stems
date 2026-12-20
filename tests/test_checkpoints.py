"""Tests for checkpoint preset resolution and atomic cache downloads."""

from __future__ import annotations

import io
from pathlib import Path
from unittest import mock

import pytest

from deformer_stems.checkpoints import (
    CACHE_DIR_ENV,
    HF_BASE_URL,
    MODEL_PRESETS,
    checkpoint_needs_download,
    download_file_atomic,
    get_cache_dir,
    preset_url,
    resolve_checkpoint,
)


def test_preset_urls_match_huggingface():
    for preset, filename in MODEL_PRESETS.items():
        assert preset_url(preset) == f"{HF_BASE_URL}/{filename}"


def test_unknown_preset_raises():
    with pytest.raises(ValueError, match="Unknown model preset"):
        preset_url("xl")


def test_get_cache_dir_default_and_env_override(monkeypatch, tmp_path):
    monkeypatch.delenv(CACHE_DIR_ENV, raising=False)
    assert get_cache_dir() == Path.home() / ".cache" / "deformer-stems"

    custom = tmp_path / "custom-cache"
    monkeypatch.setenv(CACHE_DIR_ENV, str(custom))
    assert get_cache_dir() == custom


def test_resolve_checkpoint_cache_hit(tmp_path):
    cached = tmp_path / "deformer_m.pt"
    cached.write_bytes(b"fake-weights")

    called = False

    def fail_if_called(url: str, dest: Path) -> Path:
        nonlocal called
        called = True
        raise AssertionError("downloader should not be called on cache hit")

    resolved = resolve_checkpoint(model="m", cache_dir=tmp_path, downloader=fail_if_called)
    assert resolved == cached
    assert not called


def test_resolve_checkpoint_cache_miss_downloads(tmp_path):
    downloads: list[tuple[str, Path]] = []

    def fake_download(url: str, dest: Path) -> Path:
        downloads.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"downloaded")
        return dest

    resolved = resolve_checkpoint(model="s", cache_dir=tmp_path, downloader=fake_download)
    assert resolved == tmp_path / "deformer_s.pt"
    assert downloads == [(f"{HF_BASE_URL}/deformer_s.pt", tmp_path / "deformer_s.pt")]


def test_resolve_checkpoint_local_file_and_missing(tmp_path):
    local = tmp_path / "custom.pt"
    local.write_bytes(b"weights")
    assert resolve_checkpoint(ckpt=str(local), cache_dir=tmp_path) == local.resolve()

    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        resolve_checkpoint(ckpt=str(tmp_path / "does-not-exist.pt"), cache_dir=tmp_path)


def test_resolve_checkpoint_explicit_url(tmp_path):
    seen: list[tuple[str, Path]] = []

    def fake_download(url: str, dest: Path) -> Path:
        seen.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"ok")
        return dest

    url = "https://example.com/models/my_ckpt.pt"
    resolved = resolve_checkpoint(ckpt=url, cache_dir=tmp_path, downloader=fake_download)
    assert resolved.parent == tmp_path
    assert resolved.name.startswith("my_ckpt-")
    assert resolved.suffix == ".pt"
    assert seen == [(url, resolved)]


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, fail_after: int | None = None):
        self._buf = io.BytesIO(payload)
        self._fail_after = fail_after
        self._read = 0
        self.headers = {"Content-Length": str(len(payload))}

    def read(self, n: int = -1) -> bytes:
        if self._fail_after is not None and self._read >= self._fail_after:
            raise OSError("simulated network drop")
        chunk = self._buf.read(n)
        self._read += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_download_file_atomic_success_and_cleanup_on_failure(tmp_path):
    dest = tmp_path / "cache" / "deformer_m.pt"
    payload = b"0123456789abcdef" * 8
    progress: list[tuple[int, int | None]] = []

    with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(payload)):
        out = download_file_atomic(
            "https://example.com/deformer_m.pt",
            dest,
            progress_callback=lambda d, t: progress.append((d, t)),
            chunk_size=32,
        )

    assert out == dest
    assert dest.read_bytes() == payload
    assert list(dest.parent.glob("*.part")) == []
    assert progress[-1] == (len(payload), len(payload))

    # Now simulate a mid-stream failure and ensure no corrupted file or .part remains.
    bad_dest = tmp_path / "cache" / "broken.pt"
    with mock.patch(
        "urllib.request.urlopen",
        return_value=_FakeHTTPResponse(payload, fail_after=32),
    ):
        with pytest.raises(OSError, match="simulated network drop"):
            download_file_atomic("https://example.com/broken.pt", bad_dest, chunk_size=32)

    assert not bad_dest.exists()
    assert list(bad_dest.parent.glob("*.part")) == []


def test_checkpoint_needs_download(tmp_path):
    assert checkpoint_needs_download(model="s", cache_dir=tmp_path) is True
    (tmp_path / "deformer_s.pt").write_bytes(b"weights")
    assert checkpoint_needs_download(model="s", cache_dir=tmp_path) is False
    # Local checkpoint paths never require a download.
    local = tmp_path / "local.pt"
    assert checkpoint_needs_download(ckpt=str(local), cache_dir=tmp_path) is False
    # Remote URL checkpoints depend on the cache entry derived from the URL.
    url = f"{HF_BASE_URL}/deformer_m.pt"
    assert checkpoint_needs_download(ckpt=url, cache_dir=tmp_path) is True
    (tmp_path / "deformer_m.pt").write_bytes(b"m")
    assert checkpoint_needs_download(ckpt=url, cache_dir=tmp_path) is False
