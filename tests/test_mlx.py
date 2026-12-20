"""Lightweight unit tests for the MLX DeFormer port (runs on MLX CPU in <2s)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
import torch
from deformer.model import DeFormer, DeFormerConfig

from deformer_stems.mlx_model import (
    MLXDeFormer,
    MLXDeFormerConfig,
    MLXSeparator,
    _precompute_fis_rope,
    convert_torch_state_dict,
    has_valid_mlx_cache,
    istft_nhwc,
    load_mlx_model,
    load_weights_into_model,
    resolve_mlx_dtype,
    rotate_pairs,
    stft_nhwc,
)


def _tiny_configs() -> tuple[DeFormerConfig, MLXDeFormerConfig]:
    cfg_t = DeFormerConfig(
        sources=["drums", "bass", "vocals", "other"],
        sample_rate=16000,
        audio_channels=2,
        segment_samples=2048,
        nfft=128,
        hop_size=32,
        dims=[4, 16, 32],
        band_strides=[1, 2, 4],
        band_kernels=[3, 2, 4],
        band_depths=[1, 1, 1],
        band_compress=[2, 2, 2],
        slot_width=32,
        n_demix_layers=1,
    )
    cfg_m = MLXDeFormerConfig.from_dict(dataclasses.asdict(cfg_t))
    return cfg_t, cfg_m


def test_resolve_mlx_dtype():
    assert resolve_mlx_dtype("auto") == mx.float16
    assert resolve_mlx_dtype("fp16") == mx.float16
    assert resolve_mlx_dtype("bf16") == mx.bfloat16
    assert resolve_mlx_dtype("fp32") == mx.float32
    with pytest.raises(ValueError, match="Unknown dtype"):
        resolve_mlx_dtype("int8")


def test_config_roundtrip_and_shapes():
    cfg_t, cfg_m = _tiny_configs()
    assert cfg_m.stft_padding() == cfg_t.stft_padding()
    assert cfg_m.latent_shape() == cfg_t.latent_shape()
    rebuilt = MLXDeFormerConfig.from_dict(cfg_m.to_dict())
    assert rebuilt == cfg_m


def test_fis_rope_parity_vs_pytorch():
    from deformer.model.layers import RotaryEmbedding, stream_position_ids

    n_streams, n_tokens, head_dim = 4, 15, 16
    ids_t = stream_position_ids(n_streams, n_tokens)
    rope_t = RotaryEmbedding(head_dim)
    cos_t, sin_t = rope_t(ids_t)

    torch.manual_seed(0)
    x_t = torch.randn(2, 3, n_streams * n_tokens, head_dim)
    out_t = rope_t.rotate(x_t, cos_t, sin_t).numpy()

    with mx.stream(mx.cpu):
        cos_m, sin_m = _precompute_fis_rope(n_streams, n_tokens, head_dim)
        out_m = np.array(rotate_pairs(mx.array(x_t.numpy()), cos_m, sin_m))

    assert np.max(np.abs(out_t - out_m)) < 1e-6


def test_stft_istft_parity_vs_pytorch():
    cfg_t, cfg_m = _tiny_configs()
    model_t = DeFormer(cfg_t).eval()
    torch.manual_seed(7)
    x_t = torch.randn(1, 2, cfg_t.segment_samples)
    pad = cfg_t.stft_padding()
    x_pad = torch.nn.functional.pad(x_t, (0, pad))

    spec_t = model_t._stft(x_pad)
    rt_t = model_t._istft(spec_t, 1)[:, 0, :, : cfg_t.segment_samples].numpy()

    spec_np = stft_nhwc(x_pad.numpy(), cfg_m.nfft, cfg_m.hop_size)
    rt_np = istft_nhwc(spec_np, 1, cfg_m.audio_channels, cfg_m.nfft, cfg_m.hop_size)[
        :, 0, :, : cfg_m.segment_samples
    ]

    assert np.max(np.abs(spec_t.numpy().transpose(0, 2, 3, 1) - spec_np)) < 1e-5
    assert np.max(np.abs(rt_t - rt_np)) < 1e-5


def test_tiny_model_full_parity_and_slot_chunking():
    cfg_t, cfg_m = _tiny_configs()
    torch.manual_seed(123)
    model_t = DeFormer(cfg_t).eval()
    with torch.no_grad():
        for p in model_t.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)

    x_t = torch.randn(1, 2, cfg_t.segment_samples)
    with torch.no_grad():
        y_t = model_t(x_t).numpy()

    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        weights = convert_torch_state_dict(model_t.state_dict(), dtype=mx.float32)
        model_m = MLXDeFormer(cfg_m, compute_dtype=mx.float32)
        load_weights_into_model(model_m, weights, dtype=mx.float32)
        y_m = model_m(x_t.numpy(), eval_stages=True)
    finally:
        mx.set_default_device(prev_dev)

    assert y_m.shape == y_t.shape
    assert np.all(np.isfinite(y_m))
    assert np.max(np.abs(y_t - y_m)) < 1e-5


def test_weight_loader_rejects_mismatched_keys():
    _, cfg_m = _tiny_configs()
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        model_m = MLXDeFormer(cfg_m, compute_dtype=mx.float32)
        with pytest.raises(ValueError, match="Weight key mismatch"):
            load_weights_into_model(model_m, {"bogus.weight": mx.zeros((1,))}, dtype=mx.float32)
    finally:
        mx.set_default_device(prev_dev)


def test_safetensors_cache_avoids_torch_on_second_load(tmp_path):
    cfg_t, _ = _tiny_configs()
    torch.manual_seed(0)
    model_t = DeFormer(cfg_t).eval()
    ckpt_path = tmp_path / "tiny_deformer.pt"
    torch.save(
        {
            "format_version": 1,
            "config": dataclasses.asdict(cfg_t),
            "model": model_t.state_dict(),
        },
        str(ckpt_path),
    )

    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        m1 = load_mlx_model(ckpt_path, dtype="fp32", cache_dir=tmp_path)
        assert (tmp_path / "mlx" / "tiny_deformer.safetensors").is_file()
        assert (tmp_path / "mlx" / "tiny_deformer.json").is_file()

        # Second load should hit the safetensors cache without invoking torch.load.
        with mock.patch("torch.load", side_effect=AssertionError("torch.load should not be called")):
            m2 = load_mlx_model(ckpt_path, dtype="fp16", cache_dir=tmp_path)
        assert m2.compute_dtype == mx.float16
        assert m2.cfg == m1.cfg

        # Quick overlap-add separator check on CPU.
        sep = MLXSeparator(m1, overlap=0.5, batch_size=1)
        wav = torch.randn(2, cfg_t.segment_samples + 512)
        stems = sep.separate(wav, sample_rate=cfg_t.sample_rate, stems=["drums", "vocals"])
        assert set(stems.keys()) == {"drums", "vocals"}
        for tensor in stems.values():
            assert tensor.shape == wav.shape
            assert torch.isfinite(tensor).all()
    finally:
        mx.set_default_device(prev_dev)


def test_has_valid_mlx_cache_validates_weights_and_metadata(tmp_path):
    ckpt = tmp_path / "deformer_s.pt"
    ckpt.write_bytes(b"stub-checkpoint")
    assert has_valid_mlx_cache(ckpt, cache_dir=tmp_path) is False

    mlx_dir = tmp_path / "mlx"
    mlx_dir.mkdir()
    st = ckpt.stat()
    weights = mlx_dir / "deformer_s.safetensors"
    meta = mlx_dir / "deformer_s.json"
    weights.write_bytes(b"converted")
    meta.write_text(
        json.dumps(
            {
                "format_version": 1,
                "source_size": st.st_size,
                "source_mtime_ns": st.st_mtime_ns,
                "config": {"sources": ["drums"]},
            }
        ),
        encoding="utf-8",
    )
    assert has_valid_mlx_cache(ckpt, cache_dir=tmp_path) is True

    # Any change to the source checkpoint invalidates the cache.
    ckpt.write_bytes(b"stub-checkpoint-resized")
    assert has_valid_mlx_cache(ckpt, cache_dir=tmp_path) is False
    assert has_valid_mlx_cache(tmp_path / "missing.pt", cache_dir=tmp_path) is False
