"""Audio I/O (with transparent ffmpeg fallback), level metering, and summary formatting."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

try:  # PyTorch is optional: the standalone MLX build ships without it.
    import torch
except Exception:  # pragma: no cover - exercised in the lean MLX-only bundle
    torch = None  # type: ignore[assignment]

# Extensions that libsndfile cannot decode reliably and should go straight through ffmpeg.
FFMPEG_PREFERRED_EXTENSIONS = frozenset({".m4a", ".aac", ".mp4", ".opus", ".wma", ".webm"})

# Built-in macOS decoder used when ffmpeg is not installed.
AFCONVERT_PATH = "/usr/bin/afconvert"


def _is_torch_tensor(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _as_numpy(wav: Any) -> np.ndarray:
    """Return a float32 NumPy array from a torch.Tensor or array-like waveform."""
    if _is_torch_tensor(wav):
        return wav.detach().float().cpu().numpy()
    return np.asarray(wav, dtype=np.float32)


def _wrap_waveform(arr: np.ndarray) -> Any:
    """Return a contiguous torch.Tensor when PyTorch is installed, else a NumPy array."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if torch is not None:
        return torch.from_numpy(arr)
    return arr


@dataclass(frozen=True)
class StemStats:
    """Level measurements and output status for a single separated stem."""

    name: str
    rms_db: float
    peak_db: float
    output_path: Path | None
    skipped: bool = False


def compute_level_stats(wav: torch.Tensor | np.ndarray) -> tuple[float, float]:
    """Compute (rms_dbfs, peak_dbfs) for a waveform tensor or numpy array.

    Returns `-inf` for silent signals.
    """
    arr = _as_numpy(wav)

    if arr.size == 0:
        return float("-inf"), float("-inf")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio buffer contains NaN or Inf samples")

    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    peak = float(np.max(np.abs(arr)))
    rms_db = 20.0 * math.log10(rms) if rms > 0.0 else float("-inf")
    peak_db = 20.0 * math.log10(peak) if peak > 0.0 else float("-inf")
    return rms_db, peak_db


def format_db(value: float) -> str:
    """Format a dBFS float for table display."""
    if math.isinf(value) and value < 0:
        return "-inf dB"
    return f"{value:6.1f} dB"


def format_summary_table(stats: Iterable[StemStats]) -> str:
    """Render a concise aligned table summarizing separated stems."""
    rows = list(stats)
    if not rows:
        return ""

    name_w = max(len("Stem"), *(len(r.name) for r in rows))
    rms_strs = [format_db(r.rms_db) for r in rows]
    peak_strs = [format_db(r.peak_db) for r in rows]
    rms_w = max(len("RMS dBFS"), *(len(s) for s in rms_strs))
    peak_w = max(len("Peak dBFS"), *(len(s) for s in peak_strs))

    header = f"{'Stem':<{name_w}}  {'RMS dBFS':>{rms_w}}  {'Peak dBFS':>{peak_w}}  Output"
    sep = f"{'-' * name_w}  {'-' * rms_w}  {'-' * peak_w}  {'-' * 6}"
    lines = [header, sep]
    for row, rms_s, peak_s in zip(rows, rms_strs, peak_strs):
        if row.skipped or row.output_path is None:
            out_desc = "[skipped - silent]"
        else:
            out_desc = str(row.output_path)
        lines.append(f"{row.name:<{name_w}}  {rms_s:>{rms_w}}  {peak_s:>{peak_w}}  {out_desc}")
    return "\n".join(lines)


def _require_ffmpeg(feature: str = "this audio format") -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"ffmpeg is required for {feature} but was not found on PATH. "
            "Install it with `brew install ffmpeg`."
        )
    return ffmpeg


def _afconvert_available() -> bool:
    return os.access(AFCONVERT_PATH, os.X_OK)


def _decode_with_ffmpeg(path: Path) -> tuple[Any, int]:
    """Decode any ffmpeg-supported audio file to a temporary float32 WAV."""
    ffmpeg = _require_ffmpeg("decoding this audio format")
    with tempfile.TemporaryDirectory(prefix="deformer-stems-in-") as tmpdir:
        tmp_wav = Path(tmpdir) / "decoded.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-acodec",
            "pcm_f32le",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to decode {path}: {proc.stderr.strip()}")
        data, sample_rate = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        if data.size == 0:
            raise ValueError(f"Decoded audio file is empty: {path}")
        return _wrap_waveform(data.T), int(sample_rate)


def _decode_with_afconvert(path: Path) -> tuple[Any, int]:
    """Decode MP3/M4A/AAC/AIFF/CAF on stock macOS using `/usr/bin/afconvert`."""
    if not _afconvert_available():
        raise RuntimeError(
            f"Cannot decode {path}: ffmpeg is not installed and macOS `afconvert` is unavailable. "
            "Install ffmpeg with `brew install ffmpeg`."
        )
    with tempfile.TemporaryDirectory(prefix="deformer-stems-af-") as tmpdir:
        tmp_wav = Path(tmpdir) / "decoded.wav"
        cmd = [
            AFCONVERT_PATH,
            "-f",
            "WAVE",
            "-d",
            "LEF32",
            str(path),
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size == 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"afconvert failed to decode {path}: {detail}")
        data, sample_rate = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        if data.size == 0:
            raise ValueError(f"Decoded audio file is empty: {path}")
        return _wrap_waveform(data.T), int(sample_rate)


def _decode_fallback(path: Path) -> tuple[Any, int]:
    """Prefer ffmpeg when installed; otherwise use macOS's built-in `afconvert`."""
    if shutil.which("ffmpeg"):
        return _decode_with_ffmpeg(path)
    if _afconvert_available():
        return _decode_with_afconvert(path)
    return _decode_with_ffmpeg(path)  # raises the clear "ffmpeg is required" error


def read_audio(path: str | Path) -> tuple[Any, int]:
    """Read an audio file into `([channels, samples] float32, sample_rate)`.

    Uses `soundfile` directly when supported, then falls back transparently to
    `ffmpeg`, or to macOS's built-in `afconvert` when ffmpeg is not installed.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    use_ffmpeg_first = audio_path.suffix.lower() in FFMPEG_PREFERRED_EXTENSIONS
    if not use_ffmpeg_first:
        try:
            data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
            if data.size > 0 and np.all(np.isfinite(data)):
                return _wrap_waveform(data.T), int(sample_rate)
        except Exception:
            pass

    wav, sample_rate = _decode_fallback(audio_path)
    if np.asarray(wav).size == 0:
        raise ValueError(f"Decoded audio file is empty: {audio_path}")
    return wav, sample_rate


def write_audio(
    path: str | Path,
    wav: Any,
    sample_rate: int,
    fmt: str = "wav",
) -> Path:
    """Write a `[channels, samples]` waveform to `wav`, `flac`, or `mp3`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = _as_numpy(wav)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Refusing to write non-finite samples to {out_path}")

    if fmt == "wav":
        sf.write(str(out_path), arr.T, int(sample_rate), subtype="FLOAT")
        return out_path
    if fmt == "flac":
        sf.write(str(out_path), arr.T, int(sample_rate), subtype="PCM_24")
        return out_path
    if fmt == "mp3":
        ffmpeg = _require_ffmpeg("MP3 output encoding")
        with tempfile.TemporaryDirectory(prefix="deformer-stems-out-") as tmpdir:
            tmp_wav = Path(tmpdir) / "stem.wav"
            sf.write(str(tmp_wav), arr.T, int(sample_rate), subtype="FLOAT")
            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_wav),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed to encode {out_path}: {proc.stderr.strip()}")
        return out_path

    raise ValueError(f"Unsupported output format: {fmt!r}")
