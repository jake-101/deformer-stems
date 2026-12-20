"""Audio I/O (with transparent ffmpeg fallback), level metering, and summary formatting."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch

# Extensions that libsndfile cannot decode reliably and should go straight through ffmpeg.
FFMPEG_PREFERRED_EXTENSIONS = frozenset({".m4a", ".aac", ".mp4", ".opus", ".wma", ".webm"})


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
    if isinstance(wav, torch.Tensor):
        arr = wav.detach().float().cpu().numpy()
    else:
        arr = np.asarray(wav, dtype=np.float32)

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


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required for this audio format but was not found on PATH. "
            "Install it with `brew install ffmpeg`."
        )
    return ffmpeg


def _decode_with_ffmpeg(path: Path) -> tuple[torch.Tensor, int]:
    """Decode any ffmpeg-supported audio file to a temporary float32 WAV."""
    ffmpeg = _require_ffmpeg()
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
        return torch.from_numpy(np.ascontiguousarray(data.T)), int(sample_rate)


def read_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """Read an audio file into `([channels, samples] float32, sample_rate)`.

    Uses `soundfile` directly when supported and falls back transparently to
    `ffmpeg` for containers/codecs that `soundfile` cannot decode cleanly.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    use_ffmpeg_first = audio_path.suffix.lower() in FFMPEG_PREFERRED_EXTENSIONS
    if not use_ffmpeg_first:
        try:
            data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
            if data.size > 0 and np.all(np.isfinite(data)):
                return torch.from_numpy(np.ascontiguousarray(data.T)), int(sample_rate)
        except Exception:
            pass

    wav, sample_rate = _decode_with_ffmpeg(audio_path)
    if wav.numel() == 0:
        raise ValueError(f"Decoded audio file is empty: {audio_path}")
    return wav, sample_rate


def write_audio(
    path: str | Path,
    wav: torch.Tensor,
    sample_rate: int,
    fmt: str = "wav",
) -> Path:
    """Write a `[channels, samples]` waveform to `wav`, `flac`, or `mp3`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = wav.detach().float().cpu().numpy()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Refusing to write non-finite samples to {out_path}")

    if fmt == "wav":
        sf.write(str(out_path), arr.T, int(sample_rate), subtype="FLOAT")
        return out_path
    if fmt == "flac":
        sf.write(str(out_path), arr.T, int(sample_rate), subtype="PCM_24")
        return out_path
    if fmt == "mp3":
        ffmpeg = _require_ffmpeg()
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
