"""Apple MLX port of Meta FAIR's Stem Fission models (MIT license).

Implements the complete PupuM2D audio encoder and all three released separator
architectures in pure MLX + NumPy (no PyTorch imports at module scope or on the
pre-converted ``.safetensors`` loading path):

* ``fission-small`` (upstream ``v1-Small``): joint 4-stem separator.
* ``fission-large`` (upstream ``v1-Large``): one refinement separator per stem
  plus residual ``other``.
* ``fission-dereverb`` (upstream ``dereverb-v1-Large``): vocals/reverb
  separator with residual ``reverb``.

Audio processing (sinc resampling, Slaney mel filterbank, STFT/iSTFT, chunked
cross-fade overlap-add, iterative refinement passes) mirrors the upstream
PyTorch implementation exactly and is implemented with NumPy/MLX so the lean
Apple Silicon app bundle never needs PyTorch.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .stem_fission_checkpoints import (
    STEM_FISSION_SPECS,
    STEM_FISSION_MLX_DTYPE,
    StemFissionBundleFiles,
    get_stem_fission_spec,
    get_stem_fission_mlx_cache_dir,
    stem_fission_cache_paths,
)

# ---------------------------------------------------------------------------
# Constants (matching upstream stem_fission/encoder.py & separator.py)
# ---------------------------------------------------------------------------

# PupuM2D audio encoder
ENCODER_SAMPLE_RATE = 24000
ENCODER_N_FFT = 1024
ENCODER_HOP_LENGTH = 240
ENCODER_N_MELS = 128
MEL_MEAN = -4.089994845986366
MEL_STD = 2.0242277159094813
PATCH_SIZE = (4, 16)
PATCHES_PER_STEP = ENCODER_N_MELS // PATCH_SIZE[1]
STEP_LENGTH = PATCH_SIZE[0] * ENCODER_HOP_LENGTH
POOLED_DIM = 128
FEATURE_DIM = PATCHES_PER_STEP * POOLED_DIM

# Separator
SAMPLE_RATE = 44100
CHANNELS = 2
N_FFT = 2048
HOP_LENGTH = 441
N_FREQS = N_FFT // 2 + 1
HEAD_DIM = 64
CHUNK_LENGTH = 8 * SAMPLE_RATE

# Refinement passes per chunk and number of chunks covering every sample.
QUALITY: dict[str, tuple[int, int]] = {
    "medium": (1, 2),
    "high": (3, 2),
    "highest": (3, 4),
}

MLX_DTYPE_MAP: dict[str, mx.Dtype] = {
    "bf16": mx.bfloat16,
    "fp16": mx.float16,
    "fp32": mx.float32,
}
MLX_DTYPE_NAMES: dict[mx.Dtype, str] = {v: k for k, v in MLX_DTYPE_MAP.items()}


def dtype_name_from_mlx(dtype: mx.Dtype) -> str:
    return MLX_DTYPE_NAMES.get(dtype, str(dtype).split(".")[-1])


def resolve_stem_fission_dtype(dtype: str | mx.Dtype = "auto") -> tuple[mx.Dtype, str]:
    """Resolve ``auto|bf16|fp16|fp32`` -> (MLX dtype, canonical dtype name)."""
    if not isinstance(dtype, str):
        return dtype, dtype_name_from_mlx(dtype)
    if dtype == "auto":
        dtype = STEM_FISSION_MLX_DTYPE
    if dtype not in MLX_DTYPE_MAP:
        valid = ", ".join(["auto", *MLX_DTYPE_MAP])
        raise ValueError(f"Unknown Stem Fission dtype {dtype!r}; expected one of: {valid}")
    return MLX_DTYPE_MAP[dtype], dtype


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StemFissionEncoderConfig:
    dim: int
    depth: int
    heads: int = 16
    loudest_channel: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StemFissionEncoderConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class StemFissionSeparatorConfig:
    stems: int
    dim: int
    heads: int
    bands: int
    spectral_dim: int
    spectral_heads: int
    feature_layers: int
    feature_dim: int = 1024
    refinement_passes: int = 0
    strides: tuple[int, ...] = (1,) * 8
    conv_kernel: int = 0
    value_gain: bool = False
    band_bias: bool = False

    def __post_init__(self) -> None:
        self.strides = tuple(int(s) for s in self.strides)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StemFissionSeparatorConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["strides"] = list(self.strides)
        return out


@dataclasses.dataclass
class StemFissionModelConfig:
    preset: str
    upstream_model: str
    dtype: str
    encoder: StemFissionEncoderConfig
    separator: StemFissionSeparatorConfig
    stems: tuple[str, ...]
    residual: str | None
    extend_edges: bool
    default_quality: str
    separator_groups: tuple[tuple[tuple[str, ...], str], ...]
    raw: dict[str, Any] = dataclasses.field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# Pure-NumPy sinc resampling (exact torchaudio.functional.resample math)
# ---------------------------------------------------------------------------


def _hz_to_mel_slaney(freq: float) -> float:
    f_min = 0.0
    f_sp = 200.0 / 3
    mels = (freq - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    if freq >= min_log_hz:
        mels = min_log_mel + math.log(freq / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    mels = np.asarray(mels, dtype=np.float32)
    f_min = 0.0
    f_sp = 200.0 / 3
    freqs = (f_min + f_sp * mels).astype(np.float32)
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    log_t = mels >= min_log_mel
    freqs[log_t] = (
        min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    ).astype(np.float32)
    return freqs


@lru_cache(maxsize=1)
def _mel_filterbank() -> np.ndarray:
    """Exact torchaudio ``melscale_fbanks(..., norm='slaney', mel_scale='slaney')``."""
    n_freqs = ENCODER_N_FFT // 2 + 1
    sample_rate = ENCODER_SAMPLE_RATE
    n_mels = ENCODER_N_MELS
    all_freqs = np.linspace(0, sample_rate // 2, n_freqs, dtype=np.float32)
    m_min = _hz_to_mel_slaney(0.0)
    m_max = _hz_to_mel_slaney(sample_rate / 2)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float32)
    f_pts = _mel_to_hz_slaney(m_pts)

    f_diff = (f_pts[1:] - f_pts[:-1]).astype(np.float32)
    slopes = (f_pts[None, :] - all_freqs[:, None]).astype(np.float32)
    zero = np.zeros(1, dtype=np.float32)
    down_slopes = ((-1.0 * slopes[:, :-2]) / f_diff[:-1]).astype(np.float32)
    up_slopes = (slopes[:, 2:] / f_diff[1:]).astype(np.float32)
    fb = np.maximum(zero, np.minimum(down_slopes, up_slopes))

    enorm = (2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])).astype(np.float32)
    fb = (fb * enorm[None, :]).astype(np.float32)
    return np.ascontiguousarray(fb)


@lru_cache(maxsize=16)
def _resample_kernel(
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int,
    rolloff: float,
    resampling_method: str,
    beta: float,
) -> tuple[np.ndarray, int, int, int]:
    gcd = math.gcd(orig_freq, new_freq)
    orig = orig_freq // gcd
    new = new_freq // gcd
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = np.arange(-width, width + orig, dtype=np.float32) / np.float32(orig)
    idx = idx[None, :]
    t = np.arange(0, -new, -1, dtype=np.float32)[:, None] / np.float32(new) + idx
    t = (t * np.float32(base_freq)).astype(np.float32)
    t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)
    if resampling_method == "sinc_interp_hann":
        window = np.cos(t * np.float32(math.pi / lowpass_filter_width / 2.0)) ** 2
    elif resampling_method == "sinc_interp_kaiser":
        arg = np.sqrt((1.0 - (t / lowpass_filter_width) ** 2).astype(np.float32))
        window = np.i0(np.float32(beta) * arg) / np.i0(np.float32(beta))
    else:
        raise ValueError(f"Invalid resampling method: {resampling_method}")
    t_rad = (t * np.float32(math.pi)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(t_rad == 0, np.float32(1.0), np.sin(t_rad) / t_rad)
    scale = np.float32(base_freq / orig)
    kernel = (sinc * window * scale).astype(np.float32)
    return np.ascontiguousarray(kernel), width, orig, new


def resample_audio(
    wav: np.ndarray,
    orig_freq: int,
    new_freq: int,
    *,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
    resampling_method: str = "sinc_interp_hann",
    beta: float = 14.77,
) -> np.ndarray:
    """Resample ``[..., samples]`` float32 with torchaudio's Kaiser/Hann sinc math."""
    arr = np.asarray(wav, dtype=np.float32)
    if orig_freq == new_freq or arr.shape[-1] == 0:
        return np.ascontiguousarray(arr)
    kernel, width, orig, new = _resample_kernel(
        int(orig_freq),
        int(new_freq),
        int(lowpass_filter_width),
        float(rolloff),
        str(resampling_method),
        float(beta),
    )
    orig_shape = arr.shape
    flat = np.ascontiguousarray(arr.reshape(-1, orig_shape[-1]), dtype=np.float32)
    n_samples = flat.shape[-1]
    pad_left = width
    pad_right = width + orig
    padded = np.pad(flat, ((0, 0), (pad_left, pad_right)), mode="constant")
    k_len = kernel.shape[1]
    frames = (n_samples + pad_left + pad_right - k_len) // orig + 1
    strides = (
        padded.strides[0],
        padded.strides[1] * orig,
        padded.strides[1],
    )
    windows = np.lib.stride_tricks.as_strided(
        padded, shape=(flat.shape[0], frames, k_len), strides=strides
    )
    out = np.matmul(windows, kernel.T)  # [M, frames, new]
    out = out.reshape(flat.shape[0], frames * new)
    target_len = int(math.ceil(new * n_samples / orig))
    out = np.ascontiguousarray(out[:, :target_len], dtype=np.float32)
    return out.reshape(orig_shape[:-1] + (target_len,))


# ---------------------------------------------------------------------------
# Audio post-processing: mel spectrogram, STFT / iSTFT, chunk windows
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _hann_window(length: int) -> np.ndarray:
    n = np.arange(length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)).astype(np.float32)


def log_mel_spectrogram(audio: np.ndarray) -> np.ndarray:
    """Mono ``[B, samples]`` at 24 kHz -> ``[B, frames, 128]`` float32."""
    audio = np.asarray(audio, dtype=np.float32)
    B, _ = audio.shape
    pad = (ENCODER_N_FFT - ENCODER_HOP_LENGTH) // 2
    padded = np.pad(audio, ((0, 0), (pad, pad)), mode="reflect")
    window = _hann_window(ENCODER_N_FFT)
    n_frames = 1 + (padded.shape[-1] - ENCODER_N_FFT) // ENCODER_HOP_LENGTH
    strides = (
        padded.strides[0],
        padded.strides[1] * ENCODER_HOP_LENGTH,
        padded.strides[1],
    )
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(B, n_frames, ENCODER_N_FFT), strides=strides
    )
    windowed = frames * window[None, None, :]
    spec = np.fft.rfft(windowed, n=ENCODER_N_FFT, axis=-1).astype(np.complex64)
    real = spec.real.astype(np.float32)
    imag = spec.imag.astype(np.float32)
    magnitude = np.sqrt(real * real + imag * imag + np.float32(1e-9)).astype(np.float32)
    mel = np.matmul(magnitude, _mel_filterbank()).astype(np.float32)
    mel = np.maximum(mel, np.float32(1e-5))
    out = (np.log(mel) - np.float32(MEL_MEAN)) / np.float32(MEL_STD)
    return out.astype(np.float32)


def stft_center(
    wav: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """``[M, samples]`` -> complex64 ``[M, frames, freqs]`` matching ``torch.stft``."""
    wav = np.asarray(wav, dtype=np.float32)
    M, _ = wav.shape
    pad = n_fft // 2
    padded = np.pad(wav, ((0, 0), (pad, pad)), mode="reflect")
    window = _hann_window(n_fft)
    n_frames = 1 + (padded.shape[-1] - n_fft) // hop_length
    strides = (
        padded.strides[0],
        padded.strides[1] * hop_length,
        padded.strides[1],
    )
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(M, n_frames, n_fft), strides=strides
    )
    spec = np.fft.rfft(frames * window[None, None, :], n=n_fft, axis=-1)
    return spec.astype(np.complex64)


def istft_center(
    spectrum: np.ndarray,
    length: int,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """complex64 ``[M, frames, freqs]`` -> ``[M, length]`` matching ``torch.istft``."""
    spectrum = np.asarray(spectrum)
    M, n_frames, _ = spectrum.shape
    window = _hann_window(n_fft)
    frames = np.fft.irfft(spectrum, n=n_fft, axis=-1).astype(np.float32)
    out_len = n_fft + hop_length * (n_frames - 1)
    y = np.zeros((M, out_len), dtype=np.float32)
    win_sq = window * window
    wsum = np.zeros(out_len, dtype=np.float32)
    for t in range(n_frames):
        start = t * hop_length
        y[:, start : start + n_fft] += frames[:, t, :] * window[None, :]
        wsum[start : start + n_fft] += win_sq
    pad = n_fft // 2
    y = y[:, pad : out_len - pad]
    wsum = wsum[pad : out_len - pad]
    if y.shape[-1] < length:
        y = np.pad(y, ((0, 0), (0, length - y.shape[-1])))
        wsum = np.pad(wsum, (0, length - wsum.shape[-1]))
    y = y[:, :length] / np.maximum(wsum[:length], np.float32(1e-11))[None, :]
    return np.ascontiguousarray(y.astype(np.float32))


# ---------------------------------------------------------------------------
# Stereo regularized Wiener dereverberation impulse response extraction
# ---------------------------------------------------------------------------


def extract_convolution_ir(
    dry_vocals: Any,
    reverb: Any,
    sample_rate: int,
    ir_duration_s: float = 2.5,
) -> np.ndarray:
    """Estimate a causal stereo room/plate impulse response from ``(vocals, reverb)``.

    Uses overlapping Hann-windowed frames over active vocal regions (dry RMS above
    -45 dBFS), accumulates the cross-power ``Y * conj(X)`` and auto-power ``|X|^2``
    per channel, and applies a regularized Wiener deconvolution whose Tikhonov
    regularizer is 2% of the mean active dry auto-power.  The inverse FFT is kept
    causal, trimmed when the decay falls below -60 dB (minimum 0.3 s), tail-faded
    smoothly, DC-removed, and peak-normalized to -1 dBFS.

    Implemented in pure NumPy — no SciPy or PyTorch required.  Returns a float32
    array shaped ``[channels, ir_samples]`` (stereo ``[2, L]`` for stereo stems).
    """
    def _as_wave(x: Any) -> np.ndarray:
        if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
            x = x.detach().float().cpu().numpy()
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[-1] == 0:
            raise ValueError(
                f"Expected [channels, samples] audio, got shape {list(arr.shape)}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Cannot extract impulse response from non-finite audio")
        return arr

    dry = _as_wave(dry_vocals)
    wet = _as_wave(reverb)
    channels = min(dry.shape[0], wet.shape[0])
    if channels not in (1, CHANNELS):
        raise ValueError(f"Expected mono or stereo audio, got {dry.shape[0]} channels")
    n_samples = min(dry.shape[-1], wet.shape[-1])
    if n_samples == 0:
        raise ValueError("Audio must contain at least one sample")
    dry = np.ascontiguousarray(dry[:channels, :n_samples], dtype=np.float32)
    wet = np.ascontiguousarray(wet[:channels, :n_samples], dtype=np.float32)
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    if ir_duration_s <= 0:
        raise ValueError(f"ir_duration_s must be positive, got {ir_duration_s}")

    requested_ir_samples = max(1, int(round(float(ir_duration_s) * sr)))
    min_ir_samples = min(requested_ir_samples, max(1, int(round(0.3 * sr))))
    # Overlapping ~4 s FFT frames (power-of-two FFT length covering the tail).
    target_fft = max(4.0 * sr, float(requested_ir_samples), 1024.0)
    n_fft = 1 << int(math.ceil(math.log2(target_fft)))
    hop = n_fft // 2
    window = _hann_window(n_fft)
    window = window / np.sqrt(max(float(np.mean(window * window)), 1e-12))
    active_threshold = 10.0 ** (-45.0 / 20.0)  # -45 dBFS RMS

    if n_samples <= n_fft:
        starts = [0]
        padded_len = n_fft
    else:
        last_start = n_samples - n_fft
        starts = list(range(0, last_start + 1, hop))
        if starts[-1] != last_start:
            starts.append(last_start)
        padded_len = n_samples
    dry_pad = np.zeros((channels, padded_len), dtype=np.float32)
    wet_pad = np.zeros((channels, padded_len), dtype=np.float32)
    dry_pad[:, :n_samples] = dry
    wet_pad[:, :n_samples] = wet

    n_bins = n_fft // 2 + 1
    cross = np.zeros((channels, n_bins), dtype=np.complex128)
    auto = np.zeros((channels, n_bins), dtype=np.float64)
    active_counts = np.zeros(channels, dtype=np.int64)
    fallback_cross = np.zeros((channels, n_bins), dtype=np.complex128)
    fallback_auto = np.zeros((channels, n_bins), dtype=np.float64)
    for start in starts:
        x_frame = dry_pad[:, start : start + n_fft]
        y_frame = wet_pad[:, start : start + n_fft]
        for c in range(channels):
            xf = x_frame[c]
            yf = y_frame[c]
            rms = float(np.sqrt(np.mean(np.square(xf, dtype=np.float64))))
            X = np.fft.rfft(xf * window, n=n_fft)
            Y = np.fft.rfft(yf * window, n=n_fft)
            cross_c = Y * np.conj(X)
            auto_c = (X.real * X.real + X.imag * X.imag).astype(np.float64)
            fallback_cross[c] += cross_c
            fallback_auto[c] += auto_c
            if rms > active_threshold:
                cross[c] += cross_c
                auto[c] += auto_c
                active_counts[c] += 1
    for c in range(channels):
        if active_counts[c] == 0 and np.max(fallback_auto[c]) > 0:
            cross[c] = fallback_cross[c]
            auto[c] = fallback_auto[c]

    response = np.zeros((channels, n_bins), dtype=np.complex128)
    for c in range(channels):
        auto_c = auto[c]
        mean_auto = float(np.mean(auto_c))
        if mean_auto <= 0.0:
            continue
        # 2% adaptive Tikhonov regularizer suppresses quiet-frequency hiss.
        reg = max(0.02 * mean_auto, 1e-12)
        response[c] = cross[c] / (auto_c + reg)

    ir_full = np.fft.irfft(response, n=n_fft, axis=-1).astype(np.float32)
    ir = np.ascontiguousarray(ir_full[:, :requested_ir_samples])
    # Gentle DC removal (zero-mean impulse response).
    ir = ir - np.mean(ir, axis=-1, keepdims=True)

    peak = float(np.max(np.abs(ir))) if ir.size else 0.0
    if peak > 0.0:
        # Trim trailing decay below -60 dBFS relative to peak, minimum 0.3 s.
        threshold = peak * (10.0 ** (-60.0 / 20.0))
        above = np.flatnonzero(np.any(np.abs(ir) >= threshold, axis=0))
        last = int(above[-1]) + 1 if above.size else 0
        end = min(requested_ir_samples, max(min_ir_samples, last))
        end = max(1, end)
        ir = ir[:, :end].copy()
        # Smooth ~20 ms cosine fade-out at the tail.
        fade_len = min(ir.shape[-1], max(1, int(round(0.02 * sr))))
        if fade_len > 1:
            fade = (
                0.5
                * (
                    1.0
                    + np.cos(
                        np.pi * np.arange(fade_len, dtype=np.float32) / (fade_len - 1)
                    )
                )
            ).astype(np.float32)
            ir[:, -fade_len:] *= fade[None, :]
        ir = ir - np.mean(ir, axis=-1, keepdims=True)
        peak = float(np.max(np.abs(ir)))
        if peak > 0.0:
            target_peak = float(10.0 ** (-1.0 / 20.0))  # -1 dBFS ≈ 0.891
            ir = ir * (target_peak / peak)

    if not np.all(np.isfinite(ir)):
        raise ValueError("Impulse response extraction produced non-finite samples")
    return np.ascontiguousarray(ir.astype(np.float32))


# ---------------------------------------------------------------------------
# MLX rotary embeddings
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _encoder_rotary_tables(steps: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    n_freq = head_dim // 4
    exponents = np.linspace(0.0, math.log2(112.0), n_freq, dtype=np.float32)
    frequencies = (np.float32(math.pi) * np.power(np.float32(2.0), exponents)).astype(
        np.float32
    )
    step_pos = (
        np.linspace(-1.0, 1.0, steps, dtype=np.float32)[:, None, None]
        * frequencies[None, None, :]
    )
    patch_pos = (
        np.linspace(-1.0, 1.0, PATCHES_PER_STEP, dtype=np.float32)[None, :, None]
        * frequencies[None, None, :]
    )
    step_b = np.broadcast_to(step_pos, (steps, PATCHES_PER_STEP, n_freq))
    patch_b = np.broadcast_to(patch_pos, (steps, PATCHES_PER_STEP, n_freq))
    angles = np.concatenate([step_b, patch_b], axis=-1).reshape(-1, head_dim // 2)
    angles = angles.astype(np.float32)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


@lru_cache(maxsize=64)
def _separator_rotary_tables(length: int) -> tuple[np.ndarray, np.ndarray]:
    frequencies = np.power(
        np.float32(10000.0),
        -np.arange(0, HEAD_DIM, 2, dtype=np.float32) / np.float32(HEAD_DIM),
    ).astype(np.float32)
    angles = np.outer(np.arange(length, dtype=np.float32), frequencies).astype(np.float32)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _rotate_pairs_f32(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Interleaved-pair complex rotation in float32, cast back to ``x.dtype``."""
    orig_dtype = x.dtype
    xf = x.astype(mx.float32)
    even = xf[..., 0::2]
    odd = xf[..., 1::2]
    out = mx.stack(
        [even * cos - odd * sin, even * sin + odd * cos],
        axis=-1,
    ).reshape(x.shape)
    return out.astype(orig_dtype)


# ---------------------------------------------------------------------------
# MLX architecture modules (parameter names mirror upstream state_dict)
# ---------------------------------------------------------------------------


class SFRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-24) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class SFEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_out = nn.Linear(dim, dim)
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward_in = nn.Linear(dim, 8 * dim)
        self.feed_forward_out = nn.Linear(4 * dim, dim)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        B, L, D = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(
            B, L, 3, self.heads, self.head_dim
        )
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q = _rotate_pairs_f32(q, cos, sin)
        k = _rotate_pairs_f32(k, cos, sin)
        attended = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5
        )
        x = x + self.attention_out(
            attended.transpose(0, 2, 1, 3).reshape(B, L, D)
        )
        gate, value = mx.split(
            self.feed_forward_in(self.feed_forward_norm(x)), 2, axis=-1
        )
        x = x + self.feed_forward_out(nn.silu(gate) * value)
        return x


class SFAudioEncoder(nn.Module):
    """PupuM2D stereo audio encoder -> per-frame multi-layer features."""

    def __init__(
        self,
        config: StemFissionEncoderConfig,
        compute_dtype: mx.Dtype = mx.float32,
    ) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = compute_dtype
        self.patch_embedding = nn.Conv2d(
            1, config.dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE
        )
        self.patch_norm = nn.LayerNorm(config.dim)
        self.blocks = [
            SFEncoderBlock(config.dim, config.heads) for _ in range(config.depth)
        ]
        self.norm = nn.LayerNorm(config.dim)

    def _downmix(self, audio: np.ndarray) -> np.ndarray:
        if self.config.loudest_channel:
            energies = np.sum(audio.astype(np.float32) ** 2, axis=-1)
            loudest = np.argmax(energies, axis=1)
            return audio[np.arange(audio.shape[0]), loudest].astype(np.float32)
        return np.mean(audio, axis=1).astype(np.float32)

    def _pool(self, x: mx.array) -> mx.array:
        B, steps, patches, dim = x.shape
        pooled = x.reshape(B, steps, patches, POOLED_DIM, dim // POOLED_DIM).mean(
            axis=-1
        )
        return pooled.reshape(B, steps, patches * POOLED_DIM)

    def _encode(self, mel: mx.array, eval_stages: bool = True) -> mx.array:
        B = mel.shape[0]
        x = self.patch_embedding(mel[..., None])
        steps, patches, dim = x.shape[1], x.shape[2], x.shape[3]
        cos_np, sin_np = _encoder_rotary_tables(
            steps, self.config.dim // self.config.heads
        )
        cos = mx.array(cos_np)
        sin = mx.array(sin_np)
        x = x.reshape(B, steps * patches, dim)
        x = self.patch_norm(x)
        features = [self._pool(x.reshape(B, steps, patches, dim))]
        for block in self.blocks[:-1]:
            x = block(x, cos, sin)
            feat = self._pool(x.reshape(B, steps, patches, dim))
            if eval_stages:
                mx.eval(x, feat)
            features.append(feat)
        x = self.norm(self.blocks[-1](x, cos, sin))
        feat = self._pool(x.reshape(B, steps, patches, dim))
        if eval_stages:
            mx.eval(feat)
        features.append(feat)
        out = mx.stack(features, axis=2)
        if eval_stages:
            mx.eval(out)
        return out

    def _interpolate(self, features: mx.array, frames: int) -> mx.array:
        steps = features.shape[1]
        last_step = steps - 1
        seconds = np.arange(frames, dtype=np.float32) * np.float32(
            HOP_LENGTH / SAMPLE_RATE
        )
        position = (
            seconds * np.float32(ENCODER_SAMPLE_RATE)
            - np.float32((STEP_LENGTH - 1) / 2.0)
        ) / np.float32(STEP_LENGTH)
        position = np.clip(position, 0.0, float(last_step)).astype(np.float32)
        left = position.astype(np.int64)
        right = np.minimum(left + 1, last_step)
        weight = (position - left.astype(np.float32)).astype(np.float32)
        left_mx = mx.array(left)
        right_mx = mx.array(right)
        f_left = mx.take(features, left_mx, axis=1)
        f_right = mx.take(features, right_mx, axis=1)
        w = mx.array(weight)[:, None, None].astype(features.dtype)
        return f_left + w * (f_right - f_left)

    def __call__(
        self,
        audio: np.ndarray,
        eval_stages: bool = True,
    ) -> mx.array:
        """audio ``[B, 2, samples]`` float32 at 44.1 kHz -> features mx array."""
        audio = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        if audio.ndim != 3 or audio.shape[1] != CHANNELS:
            raise ValueError(
                f"Expected stereo audio [B, 2, samples], got {list(audio.shape)}"
            )
        frames = math.ceil(audio.shape[-1] / HOP_LENGTH)
        mono = self._downmix(audio)
        mono = resample_audio(mono, SAMPLE_RATE, ENCODER_SAMPLE_RATE)
        if mono.shape[-1] < STEP_LENGTH:
            mono = np.pad(mono, ((0, 0), (0, STEP_LENGTH - mono.shape[-1])))
        mel = log_mel_spectrogram(mono)
        mel_mx = mx.array(mel).astype(self.compute_dtype)
        features = self._encode(mel_mx, eval_stages=eval_stages)
        features = self._interpolate(features, frames)
        features = mx.fast.layer_norm(features, None, None, 1e-5)
        if eval_stages:
            mx.eval(features)
        return features


class SFAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        value_gain: bool,
        bias_length: int = 0,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = HEAD_DIM
        self.norm = SFRMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * heads * HEAD_DIM, bias=False)
        self.gate = nn.Linear(dim, heads)
        self.out = nn.Linear(heads * HEAD_DIM, dim, bias=False)
        self.value_gain = mx.zeros((heads, 1, 1)) if value_gain else None
        self.bias = mx.zeros((heads, bias_length, bias_length)) if bias_length else None

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        h = self.norm(x)
        B, L, _ = h.shape
        qkv = self.qkv(h).reshape(B, L, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q = _rotate_pairs_f32(q, cos, sin)
        k = _rotate_pairs_f32(k, cos, sin)
        attended = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=self.bias
        )
        if self.value_gain is not None:
            attended = attended + self.value_gain * v
        gated = attended.transpose(0, 2, 1, 3) * mx.sigmoid(self.gate(h))[..., None]
        return self.out(gated.reshape(B, L, self.heads * self.head_dim))


class SFGatedConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int) -> None:
        super().__init__()
        self.norm_in = SFRMSNorm(dim)
        self.proj_in = nn.Linear(dim, 2 * dim)
        self.conv = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm_out = SFRMSNorm(dim)
        self.proj_out = nn.Linear(dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.proj_in(self.norm_in(x))
        a, b = mx.split(h, 2, axis=-1)
        h = a * mx.sigmoid(b)
        h = self.conv(h)
        return self.proj_out(nn.silu(self.norm_out(h)))


class SFTransformerBlock(nn.Module):
    def __init__(
        self,
        config: StemFissionSeparatorConfig,
        conv_kernel: int = 0,
        bias_length: int = 0,
    ) -> None:
        super().__init__()
        dim = config.dim
        self.attention = SFAttention(
            dim, config.heads, config.value_gain, bias_length
        )
        self.conv = SFGatedConv(dim, conv_kernel) if conv_kernel else None
        self.feed_forward = [
            SFRMSNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        ]
        self.norm = SFRMSNorm(dim)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attention(x, cos, sin)
        if self.conv is not None:
            x = x + self.conv(x)
        h = self.feed_forward[0](x)
        h = self.feed_forward[1](h)
        h = nn.gelu(h)
        h = self.feed_forward[3](h)
        x = x + h
        return self.norm(x)


class SFAxialLayer(nn.Module):
    def __init__(self, config: StemFissionSeparatorConfig) -> None:
        super().__init__()
        self.time = SFTransformerBlock(config, conv_kernel=config.conv_kernel)
        self.band = SFTransformerBlock(
            config, bias_length=config.bands if config.band_bias else 0
        )

    def __call__(
        self,
        x: mx.array,
        time_cos: mx.array,
        time_sin: mx.array,
        band_cos: mx.array,
        band_sin: mx.array,
    ) -> mx.array:
        B, frames, bands, dim = x.shape
        h = self.time(
            x.transpose(0, 2, 1, 3).reshape(B * bands, frames, dim),
            time_cos,
            time_sin,
        )
        h = h.reshape(B, bands, frames, dim).transpose(0, 2, 1, 3)
        h = self.band(
            h.reshape(B * frames, bands, dim),
            band_cos,
            band_sin,
        )
        return h.reshape(B, frames, bands, dim)


class SFDownsample(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 5, stride=2, padding=2, groups=dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = SFRMSNorm(dim)

    def __call__(self, x: mx.array) -> mx.array:
        B, frames, bands, dim = x.shape
        # MLX Conv1d expects [N, length, channels] / channels-last layout.
        h = self.conv(x.transpose(0, 2, 1, 3).reshape(B * bands, frames, dim))
        h = nn.silu(self.norm(self.proj(h)))
        new_frames = h.shape[1]
        return h.reshape(B, bands, new_frames, dim).transpose(0, 2, 1, 3)


class SFUpsample(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x: mx.array, skip: mx.array) -> mx.array:
        B, frames, bands, dim = x.shape
        following = mx.concatenate([x[:, 1:], x[:, -1:]], axis=1)
        average = (x + following) * 0.5
        up = mx.stack([x, average], axis=2).reshape(B, 2 * frames, bands, dim)
        return up[:, : skip.shape[1]] + self.proj(skip)


class SFSpectralAttention(nn.Module):
    def __init__(self, dim: int, heads: int, queries: int, keys: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.queries = mx.zeros((heads, queries, self.head_dim))
        self.bias = mx.zeros((heads, queries, keys))
        self.norm = SFRMSNorm(dim, eps=1e-6)
        self.key_value = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.feed_forward_norm = SFRMSNorm(dim, eps=1e-6)
        self.feed_forward_in = nn.Linear(dim, 4 * dim)
        self.feed_forward_out = nn.Linear(2 * dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        B, frames, keys, dim = x.shape
        n_queries = self.queries.shape[1]
        kv = self.key_value(self.norm(x)).reshape(
            B * frames, keys, self.heads, 2, self.head_dim
        )
        k = kv[:, :, :, 0, :].transpose(0, 2, 1, 3)
        v = kv[:, :, :, 1, :].transpose(0, 2, 1, 3)
        q = mx.broadcast_to(
            self.queries[None], (B * frames, self.heads, n_queries, self.head_dim)
        )
        o = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=self.bias
        )
        o = o.transpose(0, 2, 1, 3).reshape(
            B * frames, n_queries, self.heads * self.head_dim
        )
        o = self.out(o).reshape(B, frames, n_queries, dim)
        value, gate = mx.split(
            self.feed_forward_in(self.feed_forward_norm(o)), 2, axis=-1
        )
        return o + self.feed_forward_out(value * nn.silu(gate))


class SFSpectralEncoder(nn.Module):
    def __init__(
        self, config: StemFissionSeparatorConfig, channels: int
    ) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(channels, dim, kernel_size=3, padding=1)
        self.norm_in = SFRMSNorm(dim, eps=1e-6)
        self.attention = SFSpectralAttention(
            dim,
            config.spectral_heads,
            queries=config.bands,
            keys=N_FREQS,
        )
        self.conv_out = nn.Conv2d(dim, config.dim, kernel_size=3, padding=1)
        self.norm_out = SFRMSNorm(config.dim, eps=1e-6)

    def __call__(self, spectrum: mx.array) -> mx.array:
        # spectrum is NHWC [B, frames, freqs, channels]
        x = self.norm_in(self.conv_in(spectrum))
        x = self.attention(x)
        return self.norm_out(self.conv_out(x))


class SFSpectralDecoder(nn.Module):
    def __init__(
        self, config: StemFissionSeparatorConfig, channels: int
    ) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(config.dim, dim, kernel_size=3, padding=1)
        self.attention = SFSpectralAttention(
            dim,
            config.spectral_heads,
            queries=N_FREQS,
            keys=config.bands,
        )
        self.conv_out = nn.Conv2d(dim, channels, kernel_size=3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        # x is NHWC [B, frames, bands, config.dim] -> [B, frames, freqs, channels]
        x = self.conv_in(x)
        x = self.attention(x)
        return self.conv_out(x)


class SFAdapter(nn.Module):
    def __init__(self, config: StemFissionSeparatorConfig) -> None:
        super().__init__()
        self.layer_weight = mx.zeros((config.feature_layers, config.feature_dim))
        self.layer_bias = mx.zeros((config.feature_dim,))
        self.proj_in = nn.Linear(config.feature_dim, config.dim)
        self.proj_out = nn.Linear(config.dim, config.dim)
        self.conv = nn.Conv1d(
            config.dim, config.dim, kernel_size=3, padding=1, groups=config.dim
        )

    def __call__(self, features: mx.array) -> mx.array:
        x = mx.sum(features * self.layer_weight, axis=2) + self.layer_bias
        x = self.proj_out(nn.gelu(self.proj_in(x)))
        x = self.conv(x)
        return x[:, :, None, :]


def _add_residual(x: mx.array, residual: mx.array) -> mx.array:
    if residual.shape[1] < x.shape[1]:
        residual = mx.pad(
            residual,
            [(0, 0), (0, x.shape[1] - residual.shape[1]), (0, 0), (0, 0)],
        )
    elif residual.shape[1] > x.shape[1]:
        residual = residual[:, : x.shape[1]]
    return x + residual


class StemFissionSeparatorMLX(nn.Module):
    """MLX separator for a single Stem Fission network (joint or per-stem)."""

    def __init__(
        self,
        config: StemFissionSeparatorConfig,
        compute_dtype: mx.Dtype = mx.float32,
    ) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = compute_dtype
        self.iterative = config.refinement_passes > 0
        self.outputs = config.stems + 1 if self.iterative else config.stems
        self.inputs = self.outputs if self.iterative else 1
        self.channels = 2 * CHANNELS * self.inputs
        self.encoder = SFSpectralEncoder(config, self.channels)
        self.decoder = SFSpectralDecoder(config, self.channels * self.outputs)
        self.pass_embedding = (
            mx.zeros((config.refinement_passes, config.dim))
            if self.iterative
            else None
        )
        self.adapters = [
            SFAdapter(config) for _ in range(len(config.strides) + 1)
        ]
        self.layers = [SFAxialLayer(config) for _ in config.strides]
        levels = int(math.log2(max(config.strides))) if config.strides else 0
        self.downsample = [SFDownsample(config.dim) for _ in range(levels)]
        self.upsample = [SFUpsample(config.dim) for _ in range(levels)]

    def _transform(
        self,
        spectrum: mx.array,
        residuals: list[mx.array],
        embedding: mx.array | None,
        eval_stages: bool,
    ) -> mx.array:
        x = self.encoder(spectrum)
        if embedding is not None:
            x = x + embedding
        x = _add_residual(x, residuals[0])
        band_cos_np, band_sin_np = _separator_rotary_tables(self.config.bands)
        band_cos = mx.array(band_cos_np)
        band_sin = mx.array(band_sin_np)
        skips: list[mx.array] = []
        stride = 1
        for layer, next_stride, residual in zip(
            self.layers, self.config.strides, residuals[1:]
        ):
            if next_stride > stride:
                skips.append(x)
                x = self.downsample[len(skips) - 1](x)
            elif next_stride < stride:
                skip = skips.pop()
                x = self.upsample[len(skips)](x, skip)
            stride = next_stride
            time_cos_np, time_sin_np = _separator_rotary_tables(x.shape[1])
            time_cos = mx.array(time_cos_np)
            time_sin = mx.array(time_sin_np)
            x = layer(x, time_cos, time_sin, band_cos, band_sin)
            x = _add_residual(x, residual)
            if eval_stages:
                mx.eval(x)
        masks = self.decoder(x)
        if eval_stages:
            mx.eval(masks)
        return masks

    def _estimate(
        self,
        sources: np.ndarray,
        residuals: list[mx.array],
        embedding: mx.array | None,
        eval_stages: bool = True,
    ) -> np.ndarray:
        batch, inputs, channels, samples = sources.shape
        flat = sources.reshape(batch * inputs * channels, samples)
        spec = stft_center(flat)  # [M, frames, freqs] complex64
        frames, freqs = spec.shape[1], spec.shape[2]
        spec = spec.reshape(batch, inputs, channels, frames, freqs)
        # Pack (input, channel, real/imag) exactly like the upstream flatten(1, 3).
        packed = np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)
        packed = packed.transpose(0, 1, 2, 5, 3, 4)  # [B, inputs, channels, 2, frames, freqs]
        packed = packed.reshape(batch, self.channels, frames, freqs)
        # MLX Conv2d layers operate on NHWC: [B, frames, freqs, channels].
        packed = np.ascontiguousarray(packed.transpose(0, 2, 3, 1))
        x = mx.array(packed).astype(self.compute_dtype)
        masks = self._transform(x, residuals, embedding, eval_stages=eval_stages)
        masks_np = np.array(masks.astype(mx.float32), copy=False)
        # masks_np: [B, frames, freqs, 4 * inputs * outputs]
        masks_np = masks_np.reshape(
            batch,
            frames,
            freqs,
            2,
            self.outputs,
            inputs,
            channels,
        )
        real = masks_np[:, :, :, 0]
        imag = masks_np[:, :, :, 1]
        # Move to [B, outputs, inputs, channels, frames, freqs]
        real = real.transpose(0, 3, 4, 5, 1, 2)
        imag = imag.transpose(0, 3, 4, 5, 1, 2)
        mask_complex = (real + 1j * imag).astype(np.complex64)
        # spec is [B, inputs, channels, frames, freqs]
        masked = (mask_complex * spec[:, None]).sum(axis=2)
        # [B, outputs, channels, frames, freqs] -> [B*outputs*channels, frames, freqs]
        masked_flat = masked.reshape(batch * self.outputs * channels, frames, freqs)
        estimates = istft_center(masked_flat, length=samples)
        return estimates.reshape(batch, self.outputs, channels, samples)

    def __call__(
        self,
        mixture: np.ndarray,
        features: mx.array,
        passes: int = 1,
        eval_stages: bool = True,
        on_pass: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Separate ``mixture`` [B, 2, samples] -> ``[B, stems, 2, samples]``."""
        strides = (1, *self.config.strides)
        residuals: list[mx.array] = []
        for adapter, stride in zip(self.adapters, strides):
            residual = adapter(features[:, ::stride])
            if eval_stages:
                mx.eval(residual)
            residuals.append(residual)

        mixture4 = np.asarray(mixture, dtype=np.float32)[:, None, :, :]

        if not self.iterative:
            out = self._estimate(mixture4, residuals, None, eval_stages=eval_stages)
            if on_pass is not None:
                on_pass()
            if eval_stages:
                mx.clear_cache()
            return out[:, : self.config.stems]

        estimates = np.broadcast_to(
            mixture4 / np.float32(self.outputs),
            (mixture4.shape[0], self.outputs, mixture4.shape[2], mixture4.shape[3]),
        ).astype(np.float32).copy()
        for step in range(int(passes)):
            assert self.pass_embedding is not None
            embed_index = min(step, self.config.refinement_passes - 1)
            embedding = self.pass_embedding[embed_index]
            estimates = self._estimate(
                estimates, residuals, embedding, eval_stages=eval_stages
            )
            estimates = estimates + (
                mixture4 - estimates.sum(axis=1, keepdims=True)
            ) / np.float32(self.outputs)
            if eval_stages:
                mx.clear_cache()
            if on_pass is not None:
                on_pass()
        return estimates[:, : self.config.stems]


class StemFissionMLXSeparator:
    """Whole-song Stem Fission separator with chunking, refinement, and residual."""

    def __init__(
        self,
        encoder: SFAudioEncoder,
        separators: dict[tuple[str, ...], StemFissionSeparatorMLX],
        stems: Sequence[str],
        *,
        residual: str | None = None,
        extend_edges: bool = True,
        default_quality: str = "highest",
        quality: str | None = None,
        compute_dtype: mx.Dtype = mx.float32,
        dtype_name: str | None = None,
        preset: str | None = None,
        eval_stages: bool = True,
    ) -> None:
        self.encoder = encoder
        self.separators = separators
        self.preset = preset
        self.stems = tuple(stems)
        self.residual = residual
        self.extend_edges = extend_edges
        self.default_quality = default_quality
        self.quality = quality or default_quality
        if self.quality not in QUALITY:
            raise ValueError(
                f"Unknown quality {self.quality!r}; expected one of: {', '.join(QUALITY)}"
            )
        if not self.stems or any(not stem for stem in self.stems):
            raise ValueError("stems must name at least one stem")
        valid_stems = set()
        for names in separators:
            valid_stems.update(names)
        if residual is not None:
            valid_stems.add(residual)
        if not set(self.stems).issubset(valid_stems):
            unknown = sorted(set(self.stems) - valid_stems)
            raise ValueError(f"Unknown stem(s): {', '.join(unknown)}")
        self.passes, self.overlap = QUALITY[self.quality]
        self.compute_dtype = compute_dtype
        self.dtype_name = dtype_name or dtype_name_from_mlx(compute_dtype)
        self.eval_stages = eval_stages
        # One progress unit per separator pass/estimate.
        self._groups = list(separators.items())

    @classmethod
    def from_cache(
        cls,
        preset: str,
        *,
        stems: Sequence[str] | None = None,
        quality: str | None = None,
        cache_dir: Path | None = None,
        dtype: str = "auto",
        eval_stages: bool = True,
    ) -> "StemFissionMLXSeparator":
        spec = get_stem_fission_spec(preset)
        mlx_dir = get_stem_fission_mlx_cache_dir(cache_dir)
        components, config_path = stem_fission_cache_paths(preset, cache_dir=cache_dir)
        separator_stems = {
            ("separator" if len(spec.separator_groups) == 1 else f"separator_{i}"): group[0]
            for i, group in enumerate(spec.separator_groups)
        }
        return cls.from_files(
            preset=preset,
            config_path=config_path,
            encoder_path=components["encoder"],
            separator_paths={
                key: components[key] for key in separator_stems
            },
            separator_stems=separator_stems,
            stems=stems,
            quality=quality,
            dtype=dtype,
            eval_stages=eval_stages,
        )

    @classmethod
    def from_files(
        cls,
        preset: str,
        config_path: Path,
        encoder_path: Path,
        separator_paths: dict[str, Path],
        separator_stems: dict[str, tuple[str, ...]],
        *,
        stems: Sequence[str] | None = None,
        quality: str | None = None,
        dtype: str = "auto",
        eval_stages: bool = True,
    ) -> "StemFissionMLXSeparator":
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("config"), dict):
            raw = raw["config"]
        config_dtype = str(raw.get("dtype", "fp32"))
        if dtype == "auto":
            mx_dtype, dtype_name = resolve_stem_fission_dtype(config_dtype)
        else:
            mx_dtype, dtype_name = resolve_stem_fission_dtype(dtype)
        encoder_cfg = StemFissionEncoderConfig.from_dict(raw["encoder"])
        separator_cfg = StemFissionSeparatorConfig.from_dict(raw["separator"])
        model_stems = tuple(raw.get("stems", get_stem_fission_spec(preset).stems))
        residual = raw.get("residual", None)
        extend_edges = bool(raw.get("extend_edges", True))
        default_quality = str(
            raw.get("default_quality", get_stem_fission_spec(preset).default_quality)
        )
        allowed = set(model_stems)
        requested = tuple(model_stems if stems is None else stems)
        if not requested:
            raise ValueError("stems must name at least one stem")
        if unknown := set(requested) - allowed:
            raise ValueError(
                f"{preset} separates {', '.join(model_stems)}, "
                f"not {', '.join(sorted(unknown))}"
            )

        needed_keys: list[str] = []
        for key, names in separator_stems.items():
            if (residual is not None and residual in requested) or not set(names).isdisjoint(
                requested
            ):
                needed_keys.append(key)

        encoder = SFAudioEncoder(encoder_cfg, compute_dtype=mx_dtype)
        enc_weights = mx.load(str(encoder_path))
        load_stem_fission_weights(encoder, enc_weights, mx_dtype)
        del enc_weights
        mx.clear_cache()

        separators: dict[tuple[str, ...], StemFissionSeparatorMLX] = {}
        for key in needed_keys:
            sep_path = Path(separator_paths[key])
            names = tuple(separator_stems[key])
            sep = StemFissionSeparatorMLX(separator_cfg, compute_dtype=mx_dtype)
            weights = mx.load(str(sep_path))
            load_stem_fission_weights(sep, weights, mx_dtype)
            del weights
            mx.clear_cache()
            separators[names] = sep

        return cls(
            encoder,
            separators,
            requested,
            residual=residual,
            extend_edges=extend_edges,
            default_quality=default_quality,
            quality=quality,
            compute_dtype=mx_dtype,
            dtype_name=dtype_name,
            preset=preset,
            eval_stages=eval_stages,
        )

    def _resample(
        self, waveform: np.ndarray, source_rate: int, target_rate: int
    ) -> np.ndarray:
        if source_rate == target_rate:
            return waveform
        return resample_audio(
            waveform,
            source_rate,
            target_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        )

    def _window(self, length: int, first: bool, last: bool) -> np.ndarray:
        fade = CHUNK_LENGTH // 10 if self.overlap > 1 else 0
        window = np.ones(length, dtype=np.float32)
        if not first and fade:
            window[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:length]
        if not last and fade:
            window[length - fade :] = np.linspace(1.0, 0.0, fade, dtype=np.float32)[
                :length
            ]
        return window

    def _separate_chunk(
        self,
        chunk: np.ndarray,
        progress_step: Callable[[], None] | None = None,
    ) -> np.ndarray:
        samples = chunk.shape[-1]
        chunk_batch = chunk[None, ...]  # [1, 2, samples]
        features = self.encoder(chunk_batch, eval_stages=self.eval_stages)
        if self.eval_stages:
            mx.eval(features)
        pad_len = CHUNK_LENGTH - samples
        if pad_len > 0:
            if self.extend_edges and samples > CHUNK_LENGTH // 2:
                padded = np.pad(
                    chunk_batch, ((0, 0), (0, 0), (0, pad_len)), mode="reflect"
                )
            else:
                padded = np.pad(
                    chunk_batch, ((0, 0), (0, 0), (0, pad_len)), mode="constant"
                )
        else:
            padded = chunk_batch
        estimates = []
        for _names, separator in self.separators.items():
            out = separator(
                padded,
                features,
                passes=self.passes,
                eval_stages=self.eval_stages,
                on_pass=progress_step,
            )
            estimates.append(out)
        if self.eval_stages:
            mx.clear_cache()
        combined = np.concatenate(estimates, axis=1)
        return combined[0, ..., :samples]

    def _separate_song(
        self,
        mixture: np.ndarray,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, np.ndarray]:
        samples = mixture.shape[-1]
        hop = CHUNK_LENGTH // self.overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if self.extend_edges and samples > 2 * margin else 0
        if self.extend_edges:
            starts = list(range(0, padding + samples, hop))
        else:
            last = max(0, samples - CHUNK_LENGTH)
            starts = [*range(0, last, hop), last]
        if padding > 0:
            padded = np.pad(
                mixture, ((0, 0), (padding, padding)), mode="reflect"
            )
        else:
            padded = mixture

        names = [stem for stems_group in self.separators for stem in stems_group]
        total = np.zeros(
            (len(names), *padded.shape), dtype=np.float32
        )
        weight = np.zeros(padded.shape[-1], dtype=np.float32)

        units_per_chunk = 0
        for _names, separator in self.separators.items():
            units_per_chunk += self.passes if separator.iterative else 1
        total_units = max(1, len(starts) * units_per_chunk)
        completed_units = 0

        def _step() -> None:
            nonlocal completed_units
            completed_units += 1
            if progress_callback is not None:
                progress_callback(completed_units, total_units)

        for start in starts:
            end = min(start + CHUNK_LENGTH, padded.shape[-1])
            window = self._window(
                end - start,
                first=start == 0,
                last=end == padded.shape[-1],
            )
            estimates = self._separate_chunk(
                padded[:, start:end], progress_step=_step
            )
            total[..., start:end] += estimates * window
            weight[start:end] += window
        with np.errstate(divide="ignore", invalid="ignore"):
            separated = total / weight
        result = separated[..., padding : padding + samples]
        return {name: result[i] for i, name in enumerate(names)}

    def separate(
        self,
        wav: Any,
        sample_rate: int | None = None,
        stems: Sequence[str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Separate ``[C, samples]`` into stereo stems at the input sample rate."""
        requested = self.stems if stems is None else tuple(stems)
        if not requested:
            raise ValueError("stems must name at least one stem")
        available_stems = {
            stem for stems_group in self.separators for stem in stems_group
        }
        if self.residual is not None:
            available_stems.add(self.residual)
        if unknown := set(requested) - available_stems:
            raise ValueError(
                f"Unknown stem(s): {', '.join(sorted(unknown))}. "
                f"Valid stems: {', '.join(sorted(available_stems))}"
            )
        is_torch = hasattr(wav, "detach") and hasattr(wav, "cpu") and hasattr(wav, "numpy")
        if is_torch:
            wav_np = wav.detach().float().cpu().numpy()
        else:
            wav_np = np.asarray(wav, dtype=np.float32)
        if wav_np.ndim != 2 or wav_np.shape[0] not in (1, CHANNELS) or wav_np.shape[1] == 0:
            raise ValueError(
                "expected a mono or stereo waveform [channels, samples], "
                f"got {list(wav_np.shape)}"
            )
        wav_np = np.asarray(wav_np, dtype=np.float32)
        original_samples = wav_np.shape[-1]
        if wav_np.shape[0] == 1:
            waveform = np.repeat(wav_np, CHANNELS, axis=0)
        else:
            waveform = wav_np
        sr = int(sample_rate or SAMPLE_RATE)
        mixture = self._resample(waveform, sr, SAMPLE_RATE)
        estimates = self._separate_song(mixture, progress_callback=progress_callback)
        stems_out: dict[str, np.ndarray] = {}
        for name, estimate in estimates.items():
            estimate = self._resample(estimate, SAMPLE_RATE, sr)
            if estimate.shape[-1] >= original_samples:
                estimate = estimate[:, :original_samples]
            else:
                estimate = np.pad(
                    estimate, ((0, 0), (0, original_samples - estimate.shape[-1]))
                )
            stems_out[name] = np.ascontiguousarray(estimate, dtype=np.float32)
        if self.residual is not None and self.residual in requested:
            residual = waveform - sum(stems_out.values())
            stems_out[self.residual] = np.ascontiguousarray(residual, dtype=np.float32)
        result = {stem: stems_out[stem] for stem in requested}
        if is_torch:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                return {k: torch_mod.from_numpy(v) for k, v in result.items()}
        return result


# ---------------------------------------------------------------------------
# Weight conversion and loading
# ---------------------------------------------------------------------------


def convert_stem_fission_state_dict(
    state_dict: dict[str, Any],
    dtype: mx.Dtype | None = None,
) -> dict[str, mx.array]:
    """Convert a PyTorch Stem Fission state dict to MLX channels-last arrays."""
    converted: dict[str, mx.array] = {}
    for raw_key, tensor in state_dict.items():
        if hasattr(tensor, "detach"):
            arr = tensor.detach().float().cpu().numpy()
        else:
            arr = np.asarray(tensor, dtype=np.float32)
        if arr.ndim == 4 and raw_key.endswith(".weight"):
            # Conv2d [out, in, kH, kW] -> MLX [out, kH, kW, in]
            arr = np.transpose(arr, (0, 2, 3, 1))
        elif arr.ndim == 3 and raw_key.endswith(".weight"):
            # Conv1d [out, in/g, k] -> MLX [out, k, in/g]
            arr = np.transpose(arr, (0, 2, 1))
        arr = np.ascontiguousarray(arr)
        mx_arr = mx.array(arr)
        if dtype is not None:
            mx_arr = mx_arr.astype(dtype)
        converted[raw_key] = mx_arr
    return converted


def load_stem_fission_weights(
    model: nn.Module,
    weights: dict[str, mx.array],
    dtype: mx.Dtype,
) -> nn.Module:
    """Strictly validate keys/shapes and load weights into an MLX module."""
    expected = dict(tree_flatten(model.parameters()))
    provided = set(weights.keys())
    missing = sorted(set(expected) - provided)
    unexpected = sorted(provided - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"Weight key mismatch: missing={missing[:5]} ({len(missing)}), "
            f"unexpected={unexpected[:5]} ({len(unexpected)})"
        )
    for key, param in expected.items():
        if tuple(weights[key].shape) != tuple(param.shape):
            raise ValueError(
                f"Weight shape mismatch for {key}: {tuple(weights[key].shape)} "
                f"!= {tuple(param.shape)}"
            )
    casted = [(key, value.astype(dtype)) for key, value in weights.items()]
    model.update(tree_unflatten(casted))
    if hasattr(model, "compute_dtype"):
        model.compute_dtype = dtype
    if hasattr(model, "encoder") and hasattr(model.encoder, "compute_dtype"):
        model.encoder.compute_dtype = dtype
    for child in getattr(model, "separators", {}).values() if hasattr(model, "separators") else []:
        if hasattr(child, "compute_dtype"):
            child.compute_dtype = dtype
    mx.eval(model.parameters())
    return model


def build_stem_fission_config(
    preset: str,
    dtype: str = STEM_FISSION_MLX_DTYPE,
    parameter_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    spec = get_stem_fission_spec(preset)
    config: dict[str, Any] = {
        "format_version": 1,
        "preset": preset,
        "upstream_model": spec.upstream_model,
        "dtype": dtype,
        "layout": "NLC/NHWC",
        "stems": list(spec.stems),
        "residual": spec.residual,
        "extend_edges": spec.extend_edges,
        "default_quality": spec.default_quality,
        "encoder": dict(spec.encoder),
        "separator": dict(spec.separator),
        "encoder_file": spec.encoder_filename,
        "separator_groups": [
            {
                "stems": list(stems),
                "file": filename,
                "source_pt": pt_filename,
            }
            for stems, filename, pt_filename in spec.separator_groups
        ],
    }
    if parameter_counts is not None:
        config["parameter_counts"] = parameter_counts
    return config


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _save_safetensors_atomic(
    path: Path,
    weights: dict[str, mx.array],
    metadata: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part.safetensors")
    try:
        mx.save_safetensors(str(tmp), weights, metadata=metadata)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _torch_load_state_dict(path: Path) -> dict[str, Any]:
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for wrapper in ("state_dict", "model"):
            if wrapper in state and isinstance(state[wrapper], dict) and not any(
                getattr(v, "ndim", None) is not None for v in state.values()
            ):
                state = state[wrapper]
                break
    if not isinstance(state, dict):
        raise ValueError(f"Unexpected checkpoint format in {path}")
    return state


def convert_stem_fission_from_pt(
    preset: str,
    pt_paths: dict[str, Path],
    *,
    cache_dir: Path | None = None,
    dtype: str = STEM_FISSION_MLX_DTYPE,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Convert upstream ``facebook/stem-fission`` ``.pt`` weights to MLX cache files.

    ``torch`` is imported lazily only here; direct MLX loading never imports it.
    """
    spec = get_stem_fission_spec(preset)
    mx_dtype, dtype_name = resolve_stem_fission_dtype(dtype)
    components, config_path = stem_fission_cache_paths(preset, cache_dir=cache_dir)
    parameter_counts: dict[str, int] = {}

    def _save_component(
        key: str,
        path: Path,
        pt_filename: str,
        component: str,
        extra_metadata: dict[str, str] | None = None,
    ) -> None:
        state = _torch_load_state_dict(Path(pt_paths[pt_filename]))
        weights = convert_stem_fission_state_dict(state, dtype=mx_dtype)
        del state
        if not weights:
            raise ValueError(f"Empty state dict in {pt_filename}")
        mx.eval(*weights.values())
        parameter_counts[key] = sum(
            int(math.prod(tuple(v.shape))) for v in weights.values()
        )
        metadata = {
            "format": "mlx-stem-fission",
            "preset": preset,
            "upstream_model": spec.upstream_model,
            "dtype": dtype_name,
            "component": component,
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        _save_safetensors_atomic(path, weights, metadata)
        del weights
        mx.clear_cache()
        if progress_callback is not None:
            progress_callback(component)

    _save_component(
        "encoder",
        components["encoder"],
        spec.encoder_pt_filename,
        "encoder",
    )
    for group_index, (stems, filename, pt_filename) in enumerate(
        spec.separator_groups
    ):
        key = "separator" if len(spec.separator_groups) == 1 else f"separator_{group_index}"
        # The key computed above matches stem_fission_cache_paths().
        _save_component(
            key,
            components[key],
            pt_filename,
            "separator:" + ",".join(stems),
            {"stems": ",".join(stems)},
        )
    parameter_counts["total"] = sum(
        v for k, v in parameter_counts.items() if k != "total"
    )
    config = build_stem_fission_config(
        preset, dtype=dtype_name, parameter_counts=parameter_counts
    )
    _atomic_write_json(config_path, config)
    return {"config": config_path, **components}


def load_stem_fission_config(config_path: Path) -> StemFissionModelConfig:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("config"), dict):
        raw = raw["config"]
    preset = str(raw.get("preset", ""))
    groups_raw = raw.get("separator_groups")
    if groups_raw:
        groups = tuple(
            (tuple(g["stems"]), str(g["file"])) for g in groups_raw
        )
    else:
        spec = get_stem_fission_spec(preset)
        groups = tuple(
            (stems, filename) for stems, filename, _pt in spec.separator_groups
        )
    return StemFissionModelConfig(
        preset=preset,
        upstream_model=str(raw.get("upstream_model", "")),
        dtype=str(raw.get("dtype", "fp32")),
        encoder=StemFissionEncoderConfig.from_dict(raw["encoder"]),
        separator=StemFissionSeparatorConfig.from_dict(raw["separator"]),
        stems=tuple(raw.get("stems", [])),
        residual=raw.get("residual", None),
        extend_edges=bool(raw.get("extend_edges", True)),
        default_quality=str(raw.get("default_quality", "highest")),
        separator_groups=groups,
        raw=raw,
    )
