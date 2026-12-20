"""Apple MLX port of Meta FAIR's DeFormer 12-stem music source separation model.

Implements the complete DeFormer inference architecture in channels-last MLX layout
(`NHWC` / `NLC`) with exact 2-axis FIS-RoPE, fused `mx.fast.scaled_dot_product_attention`,
exact NumPy STFT/iSTFT matching PyTorch's rectangular normalized STFT, direct loading from
official `.pt` checkpoints, and atomic `.safetensors` + JSON caching for instant startup.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .checkpoints import get_cache_dir

SLOT_NAMES: tuple[str, ...] = (
    "drums",
    "bass",
    "vocals",
    "piano",
    "ac_guitar",
    "e_guitar",
    "wind",
    "pitched_perc",
    "keys",
    "sitar",
    "sfx",
    "strings",
)

MLX_DTYPE_MAP: dict[str, mx.Dtype] = {
    "bf16": mx.bfloat16,
    "fp16": mx.float16,
    "fp32": mx.float32,
}

TRAINING_ONLY_CONFIG_FIELDS = frozenset({"n_checkpointed", "checkpoint_fusion"})


class BandSpec(NamedTuple):
    """One frequency band: its share of bins, frequency stride, and kernel size."""

    ratio: float
    stride: int
    kernel: int


def band_sizes(n_freq: int, ratios: Sequence[float]) -> list[int]:
    """Bins per band for `n_freq` bins; band edges are rounded up (low, low+mid)."""
    low_end = math.ceil(n_freq * ratios[0])
    mid_end = math.ceil(n_freq * (ratios[0] + ratios[1]))
    return [low_end, mid_end - low_end, n_freq - mid_end]


def band_padding(n_bins: int, stride: int, kernel: int) -> tuple[int, int]:
    """(before, after) frequency padding of one band before its strided convolution."""
    total = kernel - 1 if stride == 1 else -n_bins % stride
    return total // 2, total - total // 2


def downsampled_size(n_bins: int, stride: int, kernel: int) -> int:
    """Bins left in a band after its padded strided convolution."""
    before, after = band_padding(n_bins, stride, kernel)
    return (n_bins + before + after - kernel) // stride + 1


def stream_position_ids(n_streams: int, n_tokens: int) -> np.ndarray:
    """FIS-RoPE ids for `n_streams` concatenated streams of `n_tokens` tokens -> [L, 2]."""
    stream = np.broadcast_to(np.arange(n_streams, dtype=np.int64)[:, None], (n_streams, n_tokens))
    token = np.broadcast_to(np.arange(n_tokens, dtype=np.int64)[None, :], (n_streams, n_tokens))
    flat = stream * n_tokens + token
    return np.stack([flat.reshape(-1), token.reshape(-1)], axis=-1)


def pick_num_heads(dim: int, target_head_dim: int = 64) -> int:
    """Head count whose head dim is divisible by 4 (two even RoPE axes) closest to target."""
    legal = [h for h in range(1, dim + 1) if dim % h == 0 and (dim // h) % 4 == 0]
    if not legal:
        raise ValueError(f"dim={dim} admits no head count with a head dim divisible by 4")
    return min(legal, key=lambda h: (abs(dim // h - target_head_dim), -h))


def _split_indices(sizes: Sequence[int]) -> list[int]:
    """Convert chunk lengths into cumulative split indices for `mx.split`."""
    idx: list[int] = []
    acc = 0
    for sz in sizes[:-1]:
        acc += sz
        idx.append(acc)
    return idx


def _precompute_fis_rope(
    n_streams: int,
    n_tokens: int,
    head_dim: int,
    n_axes: int = 2,
    max_period: float = 10000.0,
) -> tuple[mx.array, mx.array]:
    """Precompute interleaved-pair `(cos, sin)` tables `[1, 1, L, head_dim]` in fp32."""
    axis_dim = head_dim // n_axes
    if axis_dim * n_axes != head_dim or axis_dim % 2 != 0:
        raise ValueError(f"Invalid RoPE dimensions: head_dim={head_dim}, n_axes={n_axes}")
    inv_freq = 1.0 / (max_period ** (np.arange(0, axis_dim, 2, dtype=np.float32) / axis_dim))
    ids = stream_position_ids(n_streams, n_tokens).astype(np.float32)  # [L, n_axes]
    angles = ids[..., None] * inv_freq  # [L, n_axes, axis_dim // 2]
    angles = np.repeat(angles, 2, axis=-1).reshape(ids.shape[0], head_dim)  # [L, head_dim]
    cos = np.cos(angles)[None, None, :, :].astype(np.float32)
    sin = np.sin(angles)[None, None, :, :].astype(np.float32)
    return mx.array(cos), mx.array(sin)


def rotate_pairs(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate adjacent channel pairs of `x [B, H, L, head_dim]` using precomputed `(cos, sin)`."""
    x_rot = mx.stack([-x[..., 1::2], x[..., 0::2]], axis=-1).reshape(x.shape)
    return x * cos.astype(x.dtype) + x_rot * sin.astype(x.dtype)


@dataclasses.dataclass
class MLXDeFormerConfig:
    """Architecture hyper-parameters matching `deformer.model.DeFormerConfig`."""

    sources: list[str] = dataclasses.field(default_factory=lambda: list(SLOT_NAMES))
    sample_rate: int = 44100
    audio_channels: int = 2
    segment_samples: int = 176400
    dims: list[int] = dataclasses.field(default_factory=lambda: [4, 240, 480, 960])
    nfft: int = 4096
    hop_size: int = 1024
    band_ratios: list[float] = dataclasses.field(default_factory=lambda: [0.175, 0.392, 0.433])
    band_strides: list[int] = dataclasses.field(default_factory=lambda: [1, 4, 16])
    band_kernels: list[int] = dataclasses.field(default_factory=lambda: [3, 4, 16])
    band_depths: list[int] = dataclasses.field(default_factory=lambda: [3, 2, 1])
    band_compress: list[float] = dataclasses.field(default_factory=lambda: [4, 4, 4])
    conv_kernel: int = 3
    slot_width: int = 896
    n_demix_layers: int = 6
    mlp_ratio: float = 4.0

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if not isinstance(val, (str, int, float, bool)):
                setattr(self, f.name, list(val))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MLXDeFormerConfig":
        """Build config from a checkpoint or JSON dict, ignoring training-only keys."""
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def bands(self) -> list[BandSpec]:
        return [BandSpec(*b) for b in zip(self.band_ratios, self.band_strides, self.band_kernels)]

    def stft_padding(self) -> int:
        pad = self.hop_size - self.segment_samples % self.hop_size
        if (self.segment_samples + pad) // self.hop_size % 2 == 0:
            pad += self.hop_size
        return pad

    def latent_shape(self) -> tuple[int, int]:
        n_time = (self.segment_samples + self.stft_padding()) // self.hop_size + 1
        n_freq = self.nfft // 2 + 1
        for _ in range(len(self.dims) - 1):
            n_freq = sum(
                downsampled_size(n, b.stride, b.kernel)
                for n, b in zip(band_sizes(n_freq, self.band_ratios), self.bands)
            )
        return n_freq, n_time


# ---------------------------------------------------------------------------
# Sparse band-split encoder / decoder layers (NHWC / NLC)
# ---------------------------------------------------------------------------


class GatedConvLayer(nn.Module):
    """Residual branch over time: GroupNorm(1), GLU Conv1d, depthwise Conv1d, GroupNorm(1), SiLU, 1x1."""

    def __init__(self, channels: int, hidden: int, kernel: int) -> None:
        super().__init__()
        if kernel % 2 != 1:
            raise ValueError(f"Time kernel must be odd, got {kernel}")
        self.norm_in = nn.GroupNorm(1, channels, eps=1e-5, pytorch_compatible=True)
        self.expand = nn.Conv1d(channels, 2 * hidden, kernel, padding=kernel // 2)
        self.depthwise = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden)
        self.norm_hidden = nn.GroupNorm(1, hidden, eps=1e-5, pytorch_compatible=True)
        self.project = nn.Conv1d(hidden, channels, 1)

    def __call__(self, x: mx.array) -> mx.array:
        """x [N, T, C] -> residual update [N, T, C]."""
        h = self.expand(self.norm_in(x))
        a, b = mx.split(h, 2, axis=-1)
        h = a * mx.sigmoid(b)
        h = self.norm_hidden(self.depthwise(h))
        return self.project(nn.silu(h))


class GatedConvStack(nn.Module):
    """Stack of `depth` residual gated-conv layers."""

    def __init__(self, channels: int, depth: int, compress: float, kernel: int) -> None:
        super().__init__()
        hidden = int(channels / compress)
        self.layers = [GatedConvLayer(channels, hidden, kernel) for _ in range(depth)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = x + layer(x)
        return x


class BandSplitDown(nn.Module):
    """One encoder level in NHWC `[B, F, T, C]` layout."""

    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        bands: Sequence[BandSpec],
        depths: Sequence[int],
        compress: Sequence[float],
        kernel: int = 3,
        merge_kernel: int = 3,
    ) -> None:
        super().__init__()
        self.bands = list(bands)
        self.band_convs = [
            nn.Conv2d(channels_in, channels_out, (b.kernel, 1), stride=(b.stride, 1))
            for b in self.bands
        ]
        self.band_mixers = [
            GatedConvStack(channels_out, depth, c, kernel) for depth, c in zip(depths, compress)
        ]
        self.merge = nn.Conv2d(
            channels_out, channels_out, merge_kernel, padding=(merge_kernel - 1) // 2
        )

    def _mix_over_time(self, mixer: GatedConvStack, band: mx.array) -> mx.array:
        """Run a gated-conv stack on every frequency row of `band [B, f, T, C]`."""
        B, f, T, C = band.shape
        rows = mixer(band.reshape(B * f, T, C))
        return nn.gelu(rows.reshape(B, f, T, C))

    def __call__(
        self, x: mx.array
    ) -> tuple[mx.array, mx.array, list[int], list[int]]:
        """x [B, F, T, Cin] -> (out [B, F', T, Cout], skip [B, F', T, Cout], sizes_after, sizes_in)."""
        sizes_in = band_sizes(x.shape[1], [b.ratio for b in self.bands])
        parts = mx.split(x, _split_indices(sizes_in), axis=1)
        outs: list[mx.array] = []
        for spec, conv, mixer, band in zip(self.bands, self.band_convs, self.band_mixers, parts):
            before, after = band_padding(band.shape[1], spec.stride, spec.kernel)
            if before > 0 or after > 0:
                band = mx.pad(band, [(0, 0), (before, after), (0, 0), (0, 0)])
            outs.append(self._mix_over_time(mixer, conv(band)))
        skip = mx.concatenate(outs, axis=1)
        return self.merge(skip), skip, [o.shape[1] for o in outs], sizes_in


class BandSplitUp(nn.Module):
    """One decoder up-sampling level in NHWC `[B, F', T, C]` layout."""

    def __init__(self, channels_in: int, channels_out: int, bands: Sequence[BandSpec]) -> None:
        super().__init__()
        self.band_convs = [
            nn.ConvTranspose2d(channels_in, channels_out, (b.kernel, 1), stride=(b.stride, 1))
            for b in bands
        ]

    def __call__(
        self, x: mx.array, sizes: Sequence[int], sizes_out: Sequence[int]
    ) -> mx.array:
        """x [B, sum(sizes), T, Cin] -> [B, sum(sizes_out), T, Cout]."""
        parts = mx.split(x, _split_indices(sizes), axis=1)
        outs: list[mx.array] = []
        for conv, band, target in zip(self.band_convs, parts, sizes_out):
            up = conv(band)
            start = abs(target - up.shape[1]) // 2
            outs.append(up[:, start : start + target, :, :])
        return mx.concatenate(outs, axis=1)


# ---------------------------------------------------------------------------
# Transformer blocks (QK-RMSNorm, 2-axis FIS-RoPE, fused SDPA)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """RMS normalisation over the last axis with learned `scale` (matches PyTorch parameter name)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.scale, self.eps)


class FeedForward(nn.Module):
    """Position-wise MLP: Linear -> GELU -> Linear."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = round(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class JointAttention(nn.Module):
    """Self-attention over concatenated streams with QK-RMSNorm and precomputed 2-axis FIS-RoPE."""

    def __init__(
        self,
        dim: int,
        n_streams: int,
        n_tokens: int,
        num_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads or pick_num_heads(dim)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        cos, sin = _precompute_fis_rope(n_streams, n_tokens, self.head_dim)
        # Store as non-parameter private attributes so they are not treated as trainable weights.
        self._cos = cos
        self._sin = sin

    def __call__(self, x: mx.array) -> mx.array:
        """x [B, L, C] -> [B, L, C]."""
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # [B, H, L, D]
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        q = rotate_pairs(self.q_norm(q), self._cos, self._sin)
        k = rotate_pairs(self.k_norm(k), self._cos, self._sin)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.out(o.transpose(0, 2, 1, 3).reshape(B, L, C))


class ResidualAttention(nn.Module):
    """Pre-norm residual joint attention over `n_streams` streams of `n_tokens` tokens."""

    def __init__(
        self,
        dim: int,
        n_streams: int,
        n_tokens: int,
        num_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = JointAttention(dim, n_streams, n_tokens, num_heads=num_heads)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.attn(self.norm(x))


class ResidualMLP(nn.Module):
    """Pre-norm residual position-wise MLP."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_ratio)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.mlp(self.norm(x))


class JointFusionLayer(nn.Module):
    """Fuse decoder stream with encoder skip by joint attention along time (NHWC `[B, Fr, T, C]`)."""

    def __init__(self, channels: int, n_time: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.attn = ResidualAttention(channels, n_streams=2, n_tokens=n_time)
        self.mlp = ResidualMLP(channels, mlp_ratio)
        self.proj = nn.Linear(2 * channels, channels)

    def __call__(self, x: mx.array, skip: mx.array) -> mx.array:
        """x, skip [B, Fr, T, C] -> [B, Fr, T, C]."""
        B, Fr, T, C = x.shape
        h = mx.stack([x, skip], axis=2).reshape(B * Fr, 2 * T, C)
        h = self.mlp(self.attn(h))
        h = h.reshape(B * Fr, 2, T, C).transpose(0, 2, 1, 3).reshape(B * Fr, T, 2 * C)
        return self.proj(h).reshape(B, Fr, T, C)


class AxialJointBlock(nn.Module):
    """One De-Mix layer over K slot streams: time attention, frequency attention, MLP."""

    def __init__(
        self,
        dim: int,
        n_slots: int,
        n_freq: int,
        n_time: int,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.time_attn = ResidualAttention(dim, n_slots, n_time)
        self.freq_attn = ResidualAttention(dim, n_slots, n_freq)
        self.mlp = ResidualMLP(dim, mlp_ratio)

    def __call__(self, x: mx.array) -> mx.array:
        """x [B, K, Fr, T, C] -> same shape."""
        B, K, Fr, T, C = x.shape
        h = self.time_attn(x.transpose(0, 2, 1, 3, 4).reshape(B * Fr, K * T, C))
        x = h.reshape(B, Fr, K, T, C).transpose(0, 2, 1, 3, 4)
        h = self.freq_attn(x.transpose(0, 3, 1, 2, 4).reshape(B * T, K * Fr, C))
        x = h.reshape(B, T, K, Fr, C).transpose(0, 2, 3, 1, 4)
        return self.mlp(x)


class DeMixBottleneck(nn.Module):
    """Expand latent into K slot streams, run axial De-Mix blocks, and apply per-slot FiLM."""

    def __init__(
        self,
        channels: int,
        n_slots: int,
        width: int,
        n_freq: int,
        n_time: int,
        n_layers: int,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.width = width
        self.expand = nn.Linear(channels, n_slots * width)
        self.embed = mx.zeros((n_slots, 1, 1, width))
        self.affine_scale = mx.ones((n_slots, 1, 1, channels))
        self.affine_shift = mx.zeros((n_slots, 1, 1, channels))
        self.blocks = [
            AxialJointBlock(width, n_slots, n_freq, n_time, mlp_ratio) for _ in range(n_layers)
        ]
        self.contract = nn.Linear(width, channels)

    def __call__(self, x: mx.array, eval_per_block: bool = True) -> mx.array:
        """x [B, Fr, T, C] -> per-slot latents [B, K, Fr, T, C]."""
        B, Fr, T, _ = x.shape
        h = self.expand(x).reshape(B, Fr, T, self.n_slots, self.width)
        h = h.transpose(0, 3, 1, 2, 4) + self.embed
        for block in self.blocks:
            h = block(h)
            if eval_per_block:
                mx.eval(h)
        return self.contract(h) * self.affine_scale + self.affine_shift


class PerSlotReadout(nn.Module):
    """K independent band-split up-samplers for the final decoder stage."""

    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        bands: Sequence[BandSpec],
        n_slots: int,
    ) -> None:
        super().__init__()
        self.slots = [BandSplitUp(channels_in, channels_out, bands) for _ in range(n_slots)]

    def __call__(
        self,
        x: mx.array,
        sizes: Sequence[int],
        sizes_out: Sequence[int],
        slot_indices: Sequence[int] | None = None,
    ) -> mx.array:
        """x [B*K_sub, Fr', T, Cin] -> [B*K_sub, Fr, T, Cout]."""
        indices = list(range(len(self.slots))) if slot_indices is None else list(slot_indices)
        k_sub = len(indices)
        B = x.shape[0] // k_sub
        xs = x.reshape(B, k_sub, *x.shape[1:])
        outs = [self.slots[slot_idx](xs[:, local_i], sizes, sizes_out) for local_i, slot_idx in enumerate(indices)]
        stacked = mx.stack(outs, axis=1)
        return stacked.reshape(B * k_sub, *stacked.shape[2:])


# ---------------------------------------------------------------------------
# Exact NumPy STFT / iSTFT matching PyTorch rectangular normalized STFT
# ---------------------------------------------------------------------------


def stft_nhwc(wav_bcl: np.ndarray, nfft: int, hop: int) -> np.ndarray:
    """wav `[B, C, L]` -> packed spectrogram `[B, F, T, 2*C]` float32 (channel-major re/im)."""
    B, C, L = wav_bcl.shape
    x = np.ascontiguousarray(wav_bcl.reshape(B * C, L), dtype=np.float32)
    half = nfft // 2
    x = np.pad(x, ((0, 0), (half, half)), mode="reflect")
    n_frames = 1 + (x.shape[-1] - nfft) // hop
    strides = (x.strides[0], x.strides[1] * hop, x.strides[1])
    frames = np.lib.stride_tricks.as_strided(x, shape=(B * C, n_frames, nfft), strides=strides)
    spec = np.fft.rfft(frames, n=nfft, axis=-1) / np.sqrt(np.float32(nfft))  # [B*C, T, F]
    spec = np.transpose(spec, (0, 2, 1))  # [B*C, F, T]
    # Pack [B, C, 2, F, T] -> [B, 2*C, F, T] -> [B, F, T, 2*C]
    packed = np.stack([spec.real, spec.imag], axis=1).astype(np.float32)
    packed = packed.reshape(B, 2 * C, spec.shape[1], spec.shape[2])
    return np.ascontiguousarray(np.transpose(packed, (0, 2, 3, 1)))


def istft_nhwc(
    spec_nftc: np.ndarray,
    n_rows: int,
    audio_channels: int,
    nfft: int,
    hop: int,
) -> np.ndarray:
    """packed spectrogram `[N, F, T, 2*C]` -> wav `[n_rows, N // n_rows, C, L_padded]` float32."""
    N, F_, T, two_c = spec_nftc.shape
    # [N, F, T, 2*C] -> [N, 2*C, F, T] -> [N*C, 2, F, T]
    s = np.transpose(spec_nftc.astype(np.float32, copy=False), (0, 3, 1, 2))
    s = s.reshape(-1, 2, F_, T)
    comp = s[:, 0] + 1j * s[:, 1]  # [M, F, T]
    frames = np.fft.irfft(comp, n=nfft, axis=1) * np.sqrt(np.float32(nfft))  # [M, nfft, T]
    M = frames.shape[0]
    out_len = nfft + hop * (T - 1)
    y = np.zeros((M, out_len), dtype=np.float32)
    win_sq = np.zeros(out_len, dtype=np.float32)
    for t in range(T):
        start = t * hop
        y[:, start : start + nfft] += frames[:, :, t]
        win_sq[start : start + nfft] += 1.0
    half = nfft // 2
    y = y[:, half : out_len - half] / win_sq[half : out_len - half]
    return y.reshape(n_rows, -1, audio_channels, y.shape[-1])


# ---------------------------------------------------------------------------
# Full MLX DeFormer model
# ---------------------------------------------------------------------------


class MLXDeFormer(nn.Module):
    """MLX implementation of DeFormer separating `[B, C, L]` -> `[B, K, C, L]`."""

    def __init__(self, cfg: MLXDeFormerConfig, compute_dtype: mx.Dtype = mx.float32) -> None:
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = compute_dtype
        self.n_slots = len(cfg.sources)
        n_freq, n_time = cfg.latent_shape()
        dims, bands = cfg.dims, cfg.bands

        self.encoder = [
            BandSplitDown(
                dims[i], dims[i + 1], bands, cfg.band_depths, cfg.band_compress, cfg.conv_kernel
            )
            for i in range(len(dims) - 1)
        ]
        self.bottleneck = DeMixBottleneck(
            dims[-1], self.n_slots, cfg.slot_width, n_freq, n_time, cfg.n_demix_layers, cfg.mlp_ratio
        )
        self.fusions = [
            JointFusionLayer(dims[i], n_time, cfg.mlp_ratio) for i in reversed(range(1, len(dims)))
        ]
        self.upsamplers: list[nn.Module] = [
            BandSplitUp(dims[i], dims[i - 1], bands) for i in reversed(range(2, len(dims)))
        ]
        self.upsamplers.append(PerSlotReadout(dims[1], dims[0], bands, self.n_slots))

    def encode(
        self, spec: mx.array
    ) -> tuple[mx.array, list[tuple[mx.array, list[int], list[int]]]]:
        x = spec
        levels: list[tuple[mx.array, list[int], list[int]]] = []
        for block in self.encoder:
            x, skip, sizes, sizes_in = block(x)
            levels.append((skip, sizes, sizes_in))
        return x, levels

    def decode(
        self,
        x: mx.array,
        levels: list[tuple[mx.array, list[int], list[int]]],
        rows_per_item: int,
        eval_per_stage: bool = True,
        slot_chunk_size: int = 2,
    ) -> mx.array:
        """Decode `[B*K, Fr, T, C]` in independent slot chunks to bound peak unified memory."""
        if rows_per_item <= slot_chunk_size or slot_chunk_size <= 0:
            for fusion, upsample, (skip, sizes, sizes_in) in zip(
                self.fusions, self.upsamplers, reversed(levels)
            ):
                skip_rep = mx.repeat(skip, rows_per_item, axis=0)
                x = fusion(x, skip_rep)
                if eval_per_stage:
                    mx.eval(x)
                x = upsample(x, sizes, sizes_in)
                if eval_per_stage:
                    mx.eval(x)
            return x

        B = x.shape[0] // rows_per_item
        x_slots = x.reshape(B, rows_per_item, *x.shape[1:])
        chunks_out: list[mx.array] = []
        for k0 in range(0, rows_per_item, slot_chunk_size):
            k1 = min(k0 + slot_chunk_size, rows_per_item)
            k_sub = k1 - k0
            slot_indices = list(range(k0, k1))
            h = x_slots[:, k0:k1].reshape(B * k_sub, *x_slots.shape[2:])
            for fusion, upsample, (skip, sizes, sizes_in) in zip(
                self.fusions, self.upsamplers, reversed(levels)
            ):
                skip_rep = mx.repeat(skip, k_sub, axis=0)
                h = fusion(h, skip_rep)
                if eval_per_stage:
                    mx.eval(h)
                if isinstance(upsample, PerSlotReadout):
                    h = upsample(h, sizes, sizes_in, slot_indices=slot_indices)
                else:
                    h = upsample(h, sizes, sizes_in)
                if eval_per_stage:
                    mx.eval(h)
            chunks_out.append(h.reshape(B, k_sub, *h.shape[1:]))
        out = mx.concatenate(chunks_out, axis=1)
        return out.reshape(B * rows_per_item, *out.shape[2:])

    def forward_spec(self, spec_nhwc: mx.array, eval_stages: bool = True) -> mx.array:
        """Run encode -> bottleneck -> decode on `[B, F, T, 2*C]` spectrogram."""
        x = spec_nhwc.astype(self.compute_dtype)
        latent, levels = self.encode(x)
        if eval_stages:
            mx.eval(latent, *[lv[0] for lv in levels])
        slots = self.bottleneck(latent, eval_per_block=eval_stages)  # [B, K, Fr, T, C]
        B, K, Fr, T, C = slots.shape
        decoded = self.decode(
            slots.reshape(B * K, Fr, T, C),
            levels,
            self.n_slots,
            eval_per_stage=eval_stages,
        )
        return decoded.astype(mx.float32)

    def __call__(self, mix: np.ndarray, eval_stages: bool = True) -> np.ndarray:
        """Separate a batch of fixed-length mixtures `[B, C, L]` -> `[B, K, C, L]` float32."""
        mix = np.asarray(mix, dtype=np.float32)
        B, _, L = mix.shape
        if L != self.cfg.segment_samples:
            raise ValueError(f"Expected {self.cfg.segment_samples} samples, got {L}")
        pad = self.cfg.stft_padding()
        padded = np.pad(mix, ((0, 0), (0, 0), (0, pad))) if pad > 0 else mix
        spec_np = stft_nhwc(padded, self.cfg.nfft, self.cfg.hop_size)
        stems_spec_mx = self.forward_spec(mx.array(spec_np), eval_stages=eval_stages)
        mx.eval(stems_spec_mx)
        stems_spec_np = np.array(stems_spec_mx, copy=False)
        stems = istft_nhwc(stems_spec_np, B, self.cfg.audio_channels, self.cfg.nfft, self.cfg.hop_size)
        return np.ascontiguousarray(stems[..., :L])


# ---------------------------------------------------------------------------
# Weight conversion from PyTorch & atomic .safetensors caching
# ---------------------------------------------------------------------------


def _map_torch_key(key: str) -> str:
    """Translate PyTorch DeFormer state_dict key into MLX parameter key."""
    key = key.replace(".mlp.mlp.0.", ".mlp.mlp.fc1.")
    key = key.replace(".mlp.mlp.2.", ".mlp.mlp.fc2.")
    return key


def _convert_weight_array(key: str, arr: np.ndarray) -> np.ndarray:
    """Transpose PyTorch conv weights into MLX channels-last layout."""
    if arr.ndim == 3 and key.endswith(".weight"):
        # Conv1d: [out, in/g, kW] -> [out, kW, in/g]
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
    if arr.ndim == 4 and key.endswith(".weight"):
        if key.startswith("upsamplers."):
            # ConvTranspose2d: [in, out, kH, kW] -> [out, kH, kW, in]
            return np.ascontiguousarray(np.transpose(arr, (1, 2, 3, 0)))
        if key.startswith("encoder."):
            # Conv2d: [out, in, kH, kW] -> [out, kH, kW, in]
            return np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
    return np.ascontiguousarray(arr)


def convert_torch_state_dict(
    state_dict: dict[str, Any],
    dtype: mx.Dtype | None = None,
) -> dict[str, mx.array]:
    """Convert a PyTorch DeFormer `state_dict` into MLX parameter arrays."""
    converted: dict[str, mx.array] = {}
    for raw_key, tensor in state_dict.items():
        key = _map_torch_key(raw_key)
        if hasattr(tensor, "detach"):
            arr = tensor.detach().float().cpu().numpy()
        else:
            arr = np.asarray(tensor, dtype=np.float32)
        arr = _convert_weight_array(key, arr)
        mx_arr = mx.array(arr)
        if dtype is not None:
            mx_arr = mx_arr.astype(dtype)
        converted[key] = mx_arr
    return converted


def load_weights_into_model(
    model: MLXDeFormer,
    weights: dict[str, mx.array],
    dtype: mx.Dtype,
) -> MLXDeFormer:
    """Strictly validate and load flat MLX weight dict into `model`, casting to `dtype`."""
    expected_keys = {k for k, _ in tree_flatten(model.parameters())}
    provided_keys = set(weights.keys())
    missing = sorted(expected_keys - provided_keys)
    unexpected = sorted(provided_keys - expected_keys)
    if missing or unexpected:
        raise ValueError(
            f"Weight key mismatch: missing={missing[:5]} ({len(missing)}), "
            f"unexpected={unexpected[:5]} ({len(unexpected)})"
        )
    casted = [(k, v.astype(dtype)) for k, v in weights.items()]
    model.update(tree_unflatten(casted))
    model.compute_dtype = dtype
    mx.eval(model.parameters())
    return model


def get_mlx_cache_dir(cache_dir: Path | None = None) -> Path:
    """Return `~/.cache/deformer-stems/mlx/` (respecting `DEFORMER_STEMS_CACHE_DIR`)."""
    base = Path(cache_dir) if cache_dir is not None else get_cache_dir()
    return base / "mlx"


def _mlx_cache_paths(ckpt_path: Path, cache_dir: Path | None = None) -> tuple[Path, Path]:
    mlx_dir = get_mlx_cache_dir(cache_dir)
    stem = ckpt_path.stem
    return mlx_dir / f"{stem}.safetensors", mlx_dir / f"{stem}.json"


def has_valid_mlx_cache(checkpoint_path: str | Path, cache_dir: Path | None = None) -> bool:
    """Return True when a matching converted `.safetensors` + metadata cache already exists."""
    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    if not ckpt_path.is_file():
        return False
    weights_path, meta_path = _mlx_cache_paths(ckpt_path, cache_dir=cache_dir)
    return weights_path.is_file() and _cache_meta_matches(meta_path, ckpt_path)


def _cache_meta_matches(meta_path: Path, ckpt_path: Path) -> bool:
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st = ckpt_path.stat()
        return (
            meta.get("source_size") == st.st_size
            and meta.get("source_mtime_ns") == st.st_mtime_ns
            and "config" in meta
        )
    except Exception:
        return False


def _save_mlx_cache_atomic(
    weights: dict[str, mx.array],
    cfg: MLXDeFormerConfig,
    ckpt_path: Path,
    weights_path: Path,
    meta_path: Path,
) -> None:
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    part_weights = weights_path.with_name(f"{weights_path.stem}.{os.getpid()}.part.safetensors")
    part_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.part")
    st = ckpt_path.stat()
    meta = {
        "format_version": 1,
        "source_name": ckpt_path.name,
        "source_size": st.st_size,
        "source_mtime_ns": st.st_mtime_ns,
        "config": cfg.to_dict(),
    }
    try:
        mx.save_safetensors(str(part_weights), weights)
        part_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(part_weights, weights_path)
        os.replace(part_meta, meta_path)
    except BaseException:
        for p in (part_weights, part_meta):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        raise


def resolve_mlx_dtype(dtype_name: str = "auto") -> mx.Dtype:
    """Resolve `auto|bf16|fp16|fp32` to an `mx.Dtype` (`auto` -> `mx.float16`)."""
    if dtype_name == "auto":
        return mx.float16
    if dtype_name not in MLX_DTYPE_MAP:
        valid = ", ".join(["auto", *MLX_DTYPE_MAP.keys()])
        raise ValueError(f"Unknown dtype {dtype_name!r}; expected one of: {valid}")
    return MLX_DTYPE_MAP[dtype_name]


def load_mlx_config_json(config_path: str | Path) -> MLXDeFormerConfig:
    """Read a standalone `deformer_*.config.json` (or metadata wrapper) into a config."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid MLX config JSON in {config_path}: expected an object")
    # Accept both the clean HF `deformer_*.config.json` layout (bare config dict)
    # and the cached `deformer_*.json` wrapper carrying source metadata.
    if isinstance(raw.get("config"), dict):
        raw = raw["config"]
    return MLXDeFormerConfig.from_dict(raw)


def load_mlx_safetensors(
    weights_path: str | Path,
    config_path: str | Path,
    dtype: str | mx.Dtype = "auto",
) -> MLXDeFormer:
    """Load pre-converted MLX `.safetensors` + `.config.json` without PyTorch.

    Used for the direct Hugging Face MLX bundle fast path: no `torch` import,
    no PyTorch `.pt` checkpoint, just `mx.load` into a channels-last model.
    """
    w_path = Path(weights_path).expanduser().resolve()
    c_path = Path(config_path).expanduser().resolve()
    if not w_path.is_file():
        raise FileNotFoundError(f"MLX weights not found: {w_path}")
    if not c_path.is_file():
        raise FileNotFoundError(f"MLX config not found: {c_path}")
    mx_dtype = resolve_mlx_dtype(dtype) if isinstance(dtype, str) else dtype
    cfg = load_mlx_config_json(c_path)
    weights = mx.load(str(w_path))
    model = MLXDeFormer(cfg, compute_dtype=mx_dtype)
    return load_weights_into_model(model, weights, dtype=mx_dtype)


def load_mlx_model(
    checkpoint_path: str | Path,
    dtype: str | mx.Dtype = "auto",
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> MLXDeFormer:
    """Load a DeFormer checkpoint into MLX, using/populating `.safetensors` cache.

    When a cached `.safetensors` + `.json` pair exists for `checkpoint_path`,
    PyTorch is not imported at all.
    """
    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    mx_dtype = resolve_mlx_dtype(dtype) if isinstance(dtype, str) else dtype
    weights_path, meta_path = _mlx_cache_paths(ckpt_path, cache_dir=cache_dir)

    if use_cache and weights_path.is_file() and _cache_meta_matches(meta_path, ckpt_path):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = MLXDeFormerConfig.from_dict(meta["config"])
        model = MLXDeFormer(cfg, compute_dtype=mx_dtype)
        weights = mx.load(str(weights_path))
        return load_weights_into_model(model, weights, dtype=mx_dtype)

    # First time: load official PyTorch release checkpoint on CPU and convert to MLX.
    import torch

    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if int(state.get("format_version", 0)) > 1:
        raise ValueError("Checkpoint format_version is newer than supported by deformer-stems")

    cfg = MLXDeFormerConfig.from_dict(state["config"])
    # Store fp32 in safetensors cache so any target dtype (fp32/bf16/fp16) can be loaded losslessly.
    weights_fp32 = convert_torch_state_dict(state["model"], dtype=mx.float32)
    del state

    if use_cache:
        _save_mlx_cache_atomic(weights_fp32, cfg, ckpt_path, weights_path, meta_path)

    model = MLXDeFormer(cfg, compute_dtype=mx_dtype)
    return load_weights_into_model(model, weights_fp32, dtype=mx_dtype)


# ---------------------------------------------------------------------------
# Whole-song overlap-add separator in MLX
# ---------------------------------------------------------------------------


def _hann_window_floored(length: int) -> np.ndarray:
    """Periodic Hann window floored at 1e-2, matching `torch.hann_window(seg, periodic=True)`."""
    n = np.arange(length, dtype=np.float64)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)
    return np.maximum(w, 1e-2).astype(np.float32)


class MLXSeparator:
    """Overlap-add whole-song separator backed by `MLXDeFormer`."""

    def __init__(
        self,
        model: MLXDeFormer,
        overlap: float = 0.5,
        batch_size: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        if not (0.0 <= overlap < 1.0):
            raise ValueError(f"overlap must be in [0, 1), got {overlap}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.model = model
        self.cfg = model.cfg
        self.overlap = overlap
        self.batch_size = batch_size
        self.progress_callback = progress_callback

    def _window_starts(self, n_samples: int) -> list[int]:
        seg = self.cfg.segment_samples
        hop = max(1, int(round(seg * (1.0 - self.overlap))))
        starts = list(range(0, max(n_samples - seg, 0) + 1, hop))
        if starts[-1] + seg < n_samples:
            starts.append(n_samples - seg)
        return starts

    def separate_array(self, wav: np.ndarray) -> np.ndarray:
        """Separate `[C, N]` float32 array at model sample rate -> `[K, C, N]` float32."""
        seg = self.cfg.segment_samples
        wav = np.asarray(wav, dtype=np.float32)
        n = wav.shape[-1]
        if n < seg:
            wav = np.pad(wav, ((0, 0), (0, seg - n)))
        starts = self._window_starts(wav.shape[-1])
        weight = _hann_window_floored(seg)  # [seg]
        acc = np.zeros((len(self.cfg.sources), wav.shape[0], wav.shape[-1]), dtype=np.float32)
        norm = np.zeros(wav.shape[-1], dtype=np.float32)

        total = len(starts)
        completed = 0
        for i in range(0, total, self.batch_size):
            batch = starts[i : i + self.batch_size]
            chunks = np.stack([wav[:, s : s + seg] for s in batch], axis=0)  # [b, C, seg]
            out = self.model(chunks, eval_stages=True)  # [b, K, C, seg]
            mx.clear_cache()
            for s, stems in zip(batch, out):
                acc[..., s : s + seg] += stems * weight
                norm[s : s + seg] += weight
            completed += len(batch)
            if self.progress_callback is not None:
                self.progress_callback(completed, total)

        return (acc / np.maximum(norm, 1e-8))[..., :n]

    def separate(
        self,
        wav: Any,
        sample_rate: int | None = None,
        stems: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Separate `[C, N]` (torch.Tensor or np.ndarray) -> `{name: tensor/array [C, N]}`.

        Returns PyTorch tensors when `wav` is a torch tensor (full dev checkout) and
        NumPy arrays otherwise, so the lean MLX-only bundle never imports PyTorch.
        """
        is_torch = False
        try:
            import torch

            is_torch = isinstance(wav, torch.Tensor)
        except Exception:
            torch = None

        sr = int(sample_rate or self.cfg.sample_rate)
        if is_torch:
            wav_np = wav.detach().float().cpu().numpy()
        else:
            wav_np = np.asarray(wav, dtype=np.float32)
        wav_np = np.ascontiguousarray(wav_np.reshape(-1, wav_np.shape[-1]))
        if wav_np.shape[0] == 1 and self.cfg.audio_channels == 2:
            wav_np = np.repeat(wav_np, 2, axis=0)
        n_in = wav_np.shape[-1]
        if sr != self.cfg.sample_rate:
            wav_np = _resample_array(wav_np, sr, self.cfg.sample_rate)

        out_np = self.separate_array(wav_np)  # [K, C, N']

        names = list(stems or self.cfg.sources)
        result: dict[str, Any] = {}
        for name in names:
            sig = out_np[self.cfg.sources.index(name)]
            if sr != self.cfg.sample_rate:
                sig = _resample_array(sig, self.cfg.sample_rate, sr)
            sig = np.ascontiguousarray(sig[..., :n_in], dtype=np.float32)
            result[name] = torch.from_numpy(sig) if is_torch else sig
        return result


def _resample_array(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample `[C, N]` float32 audio with linear interpolation (no torch/torchaudio)."""
    if orig_sr == target_sr or wav.shape[-1] == 0:
        return np.asarray(wav, dtype=np.float32)
    n_in = wav.shape[-1]
    n_out = max(1, int(round(n_in * float(target_sr) / float(orig_sr))))
    old_x = np.arange(n_in, dtype=np.float64)
    new_x = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
    out = np.empty((wav.shape[0], n_out), dtype=np.float32)
    for ch in range(wav.shape[0]):
        out[ch] = np.interp(new_x, old_x, np.asarray(wav[ch], dtype=np.float64)).astype(np.float32)
    return out
