"""Tests for audio I/O, level metering, and summary table formatting."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from deformer_stems.audio import (
    StemStats,
    compute_level_stats,
    format_db,
    format_summary_table,
    read_audio,
    write_audio,
)


def test_compute_level_stats_sine_and_silence():
    sr = 44100
    t = np.linspace(0.0, 0.1, int(sr * 0.1), endpoint=False, dtype=np.float32)
    sine = np.stack([np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0)

    rms_db, peak_db = compute_level_stats(torch.from_numpy(sine))
    assert rms_db == pytest.approx(-3.0103, abs=0.05)
    assert peak_db == pytest.approx(0.0, abs=0.02)

    silent = torch.zeros(2, 1000)
    s_rms, s_peak = compute_level_stats(silent)
    assert math.isinf(s_rms) and s_rms < 0
    assert math.isinf(s_peak) and s_peak < 0

    e_rms, e_peak = compute_level_stats(torch.empty(2, 0))
    assert math.isinf(e_rms) and math.isinf(e_peak)


def test_compute_level_stats_rejects_non_finite():
    bad = torch.tensor([[0.0, float("nan")], [0.1, 0.2]])
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_level_stats(bad)


def test_format_db_and_summary_table(tmp_path):
    assert format_db(float("-inf")) == "-inf dB"
    assert format_db(-12.34) == " -12.3 dB"

    table = format_summary_table(
        [
            StemStats("drums", -14.2, -1.5, tmp_path / "drums.wav", skipped=False),
            StemStats("sitar", float("-inf"), float("-inf"), None, skipped=True),
        ]
    )
    lines = table.splitlines()
    assert len(lines) == 4
    assert "Stem" in lines[0] and "RMS dBFS" in lines[0] and "Peak dBFS" in lines[0]
    assert "drums" in lines[2] and str(tmp_path / "drums.wav") in lines[2]
    assert "sitar" in lines[3] and "[skipped - silent]" in lines[3]


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_write_and_read_audio_roundtrip(tmp_path, fmt):
    sr = 44100
    t = torch.linspace(0.0, 0.05, int(sr * 0.05), dtype=torch.float32)
    wav = torch.stack([0.5 * torch.sin(2 * math.pi * 440 * t), 0.25 * torch.cos(2 * math.pi * 880 * t)])

    out = write_audio(tmp_path / f"tone.{fmt}", wav, sr, fmt=fmt)
    assert out.is_file()

    loaded, loaded_sr = read_audio(out)
    assert loaded_sr == sr
    assert loaded.shape == wav.shape
    assert torch.allclose(loaded, wav, atol=1e-4)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_mp3_encode_and_ffmpeg_decode_fallback(tmp_path):
    sr = 44100
    t = torch.linspace(0.0, 0.2, int(sr * 0.2), dtype=torch.float32)
    wav = torch.stack([0.4 * torch.sin(2 * math.pi * 440 * t)] * 2)

    mp3_path = write_audio(tmp_path / "tone.mp3", wav, sr, fmt="mp3")
    assert mp3_path.is_file() and mp3_path.stat().st_size > 0

    # Force soundfile failure on the first call to verify transparent ffmpeg fallback.
    real_sf_read = __import__("soundfile").read
    calls = {"n": 0}

    def flaky_read(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated libsndfile error")
        return real_sf_read(path, *args, **kwargs)

    with mock.patch("deformer_stems.audio.sf.read", side_effect=flaky_read):
        decoded, decoded_sr = read_audio(mp3_path)

    assert calls["n"] == 2
    assert decoded_sr == sr
    assert decoded.shape[0] == 2
    assert torch.isfinite(decoded).all()


@pytest.mark.skipif(not Path("/usr/bin/afconvert").exists(), reason="macOS afconvert not available")
def test_read_audio_uses_afconvert_fallback_without_ffmpeg(tmp_path):
    """Without ffmpeg on PATH, real MP3/AIFF/CAF files decode through /usr/bin/afconvert."""
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg needed once to generate the MP3 fixture")
    sr = 44100
    src_wav = tmp_path / "source.wav"
    mp3_path = tmp_path / "tone.mp3"
    t = np.linspace(0.0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
    tone = np.stack([0.4 * np.sin(2 * np.pi * 440 * t)] * 2)
    write_audio(src_wav, tone, sr, fmt="wav")
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(src_wav), "-codec:a", "libmp3lame", str(mp3_path)],
        check=True,
    )

    real_sf_read = __import__("soundfile").read

    def fail_once_then_real(path, *args, **kwargs):
        if Path(path).suffix == ".mp3":
            raise RuntimeError("simulated libsndfile mp3 failure")
        return real_sf_read(path, *args, **kwargs)

    with (
        mock.patch("deformer_stems.audio.shutil.which", return_value=None),
        mock.patch("deformer_stems.audio.sf.read", side_effect=fail_once_then_real),
    ):
        decoded, decoded_sr = read_audio(mp3_path)

    assert decoded_sr == sr
    assert tuple(decoded.shape)[0] == 2
    assert decoded.shape[-1] > int(sr * 0.15)
    assert torch.isfinite(decoded).all()
    assert decoded.abs().max() > 0.1


def test_mp3_write_without_ffmpeg_has_clear_error(tmp_path):
    wav = torch.zeros(2, 1000)
    with mock.patch("deformer_stems.audio.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="MP3 output encoding.*ffmpeg"):
            write_audio(tmp_path / "out.mp3", wav, 44100, fmt="mp3")
