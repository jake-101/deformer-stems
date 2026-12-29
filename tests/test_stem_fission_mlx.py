"""Tests for the Stem Fission MLX port, cache downloads, CLI, and HF bundle."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import urllib.error
import wave
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from deformer_stems import stem_fission_mlx as sf
from deformer_stems.stem_fission_checkpoints import (
    DEFAULT_STEM_FISSION_MLX_HF_REPO,
    STEM_FISSION_CLI_MODELS,
    STEM_FISSION_MLX_DTYPE,
    STEM_FISSION_MLX_HF_REPO_ENV,
    STEM_FISSION_SPECS,
    get_stem_fission_hf_repo,
    get_stem_fission_spec,
    prefetch_stem_fission_models,
    resolve_stem_fission_checkpoint,
    stem_fission_cache_paths,
    stem_fission_hf_filenames,
    stem_fission_hf_url,
    stem_fission_needs_download,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = Path("/Users/jake/Downloads/stem-fission-mlx-hf-upload")


@pytest.fixture
def mlx_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _randomize_module(module, seed: int = 0, dtype: mx.Dtype = mx.float32):
    rng = np.random.default_rng(seed)
    params = tree_flatten(module.parameters())
    new = [
        (
            key,
            mx.array((rng.standard_normal(value.shape) * 0.05).astype(np.float32)).astype(
                dtype
            ),
        )
        for key, value in params
    ]
    module.update(tree_unflatten(new))
    if hasattr(module, "compute_dtype"):
        module.compute_dtype = dtype
    mx.eval(module.parameters())
    return module


def _tiny_encoder_config(**overrides) -> sf.StemFissionEncoderConfig:
    values = dict(dim=128, depth=1, heads=2, loudest_channel=False)
    values.update(overrides)
    return sf.StemFissionEncoderConfig(**values)


def _tiny_separator_config(**overrides) -> sf.StemFissionSeparatorConfig:
    values = dict(
        stems=1,
        dim=8,
        heads=2,
        bands=4,
        spectral_dim=8,
        spectral_heads=2,
        feature_layers=2,
        strides=(1, 1, 1),
        conv_kernel=0,
        value_gain=True,
        band_bias=False,
    )
    values.update(overrides)
    return sf.StemFissionSeparatorConfig(**values)


# ---------------------------------------------------------------------------
# Tiny-config MLX architecture / residual verification
# ---------------------------------------------------------------------------


def test_tiny_encoder_forward_shape_and_loudest_channel(mlx_cpu):
    cfg = _tiny_encoder_config()
    encoder = _randomize_module(sf.SFAudioEncoder(cfg, compute_dtype=mx.float32), seed=1)
    audio = (0.1 * np.random.default_rng(0).standard_normal((1, 2, 4410))).astype(np.float32)
    features = np.array(encoder(audio))
    assert features.shape == (1, 10, 2, sf.FEATURE_DIM)
    assert np.isfinite(features).all()

    loud_cfg = _tiny_encoder_config(loudest_channel=True)
    loud_enc = _randomize_module(sf.SFAudioEncoder(loud_cfg, compute_dtype=mx.float32), seed=2)
    quiet = 0.05 * np.random.default_rng(3).standard_normal(4410).astype(np.float32)
    loud = 0.5 * np.random.default_rng(4).standard_normal(4410).astype(np.float32)
    a = loud_enc(np.stack([np.stack([quiet, loud])], axis=0))
    b = loud_enc(np.stack([np.stack([loud, quiet])], axis=0))
    assert np.allclose(np.array(a), np.array(b), atol=1e-6)


@pytest.mark.parametrize(
    "label,sep_kwargs,passes,on_pass_expected",
    [
        (
            "pyramid",
            dict(
                stems=2,
                strides=(1, 2, 4, 2, 1),
                conv_kernel=3,
                value_gain=True,
            ),
            1,
            1,
        ),
        (
            "refinement",
            dict(stems=1, refinement_passes=2, strides=(1, 1, 1)),
            2,
            2,
        ),
        (
            "band_bias",
            dict(stems=1, value_gain=True, band_bias=True, strides=(1, 1, 1)),
            1,
            1,
        ),
    ],
)
def test_tiny_separator_variants_shapes_and_missing_features(
    mlx_cpu, label, sep_kwargs, passes, on_pass_expected
):
    cfg = _tiny_separator_config(**sep_kwargs)
    sep = _randomize_module(sf.StemFissionSeparatorMLX(cfg, compute_dtype=mx.float32), seed=5)
    samples = 4410
    mixture = (0.1 * np.random.default_rng(6).standard_normal((1, 2, samples))).astype(np.float32)
    # Deliberately fewer feature frames than STFT frames, matching edge chunks.
    features = np.random.default_rng(7).standard_normal(
        (1, 7, cfg.feature_layers, sf.FEATURE_DIM)
    ).astype(np.float32)
    calls = []
    out = sep(
        mixture,
        mx.array(features),
        passes=passes,
        on_pass=lambda: calls.append(1),
    )
    assert out.shape == (1, cfg.stems, 2, samples)
    assert np.isfinite(out).all()
    assert len(calls) == on_pass_expected
    assert label


def test_tiny_full_pipeline_residual_sum_and_progress(mlx_cpu):
    enc_cfg = _tiny_encoder_config()
    sep_cfg = _tiny_separator_config(stems=1, strides=(1, 1, 1))
    encoder = _randomize_module(sf.SFAudioEncoder(enc_cfg, compute_dtype=mx.float32), seed=11)
    sep_a = _randomize_module(sf.StemFissionSeparatorMLX(sep_cfg, compute_dtype=mx.float32), seed=12)
    sep_b = _randomize_module(sf.StemFissionSeparatorMLX(sep_cfg, compute_dtype=mx.float32), seed=13)
    model = sf.StemFissionMLXSeparator(
        encoder,
        {("a",): sep_a, ("b",): sep_b},
        ["a", "b", "rest"],
        residual="rest",
        extend_edges=True,
        default_quality="medium",
        quality="medium",
        compute_dtype=mx.float32,
        dtype_name="fp32",
    )
    wav = (0.1 * np.random.default_rng(14).standard_normal((2, 4410))).astype(np.float32)
    progress: list[tuple[int, int]] = []
    stems = model.separate(
        wav,
        44100,
        stems=["b", "rest", "a"],
        progress_callback=lambda done, total: progress.append((done, total)),
    )
    assert list(stems) == ["b", "rest", "a"]
    for value in stems.values():
        assert value.shape == wav.shape
        assert np.isfinite(value).all()
    # Residual completes the song exactly (waveform - sum of separated stems).
    total = sum(stems.values())
    assert np.max(np.abs(total - wav)) < 1e-5
    assert progress and progress[-1][0] == progress[-1][1]
    assert [d for d, _t in progress] == list(range(1, len(progress) + 1))

    # Mono input is expanded to stereo and keeps the input length.
    mono = wav[0:1]
    mono_out = model.separate(mono, 44100, stems=["a"])
    assert mono_out["a"].shape == (2, 4410)


def test_downsample_preserves_band_and_dim_layout(mlx_cpu):
    ds = sf.SFDownsample(4)
    conv_w = np.zeros((4, 5, 1), dtype=np.float32)
    for d in range(4):
        conv_w[d, 2, 0] = 1.0
    ds.conv.weight = mx.array(conv_w)
    ds.conv.bias = mx.zeros((4,))
    ds.proj.weight = mx.eye(4)
    ds.proj.bias = mx.zeros((4,))
    ds.norm.weight = mx.ones((4,))
    x = np.zeros((1, 5, 3, 4), dtype=np.float32)
    x[0, 0, 1, 2] = 1.0
    x[0, 2, 2, 3] = 2.0
    out = np.array(ds(mx.array(x)))
    assert out.shape == (1, 3, 3, 4)
    # A single non-zero component is normalized to sqrt(dim)=2 by RMSNorm,
    # then SiLU is applied (mlx RMSNorm eps=1e-24).
    expected = 2.0 / (1.0 + np.exp(-2.0))
    assert np.isclose(out[0, 0, 1, 2], expected, atol=1e-5)
    assert np.isclose(out[0, 1, 2, 3], expected, atol=1e-5)
    mask = np.ones_like(out, dtype=bool)
    mask[0, 0, 1, 2] = False
    mask[0, 1, 2, 3] = False
    assert np.max(np.abs(out[mask])) < 1e-6


def test_extract_convolution_ir_recovers_synthetic_decaying_ir():
    sr = 16000
    rng = np.random.default_rng(0)
    n_samples = 3 * sr
    dry = (0.1 * rng.standard_normal((2, n_samples))).astype(np.float32)
    delay = int(0.05 * sr)
    ir_true = np.zeros((2, int(0.5 * sr)), dtype=np.float32)
    decay = np.exp(-np.arange(ir_true.shape[1] - delay, dtype=np.float32) / (0.12 * sr))
    ir_true[:, delay:] = decay
    wet = np.stack(
        [np.convolve(dry[c], ir_true[c])[:n_samples] for c in range(2)]
    ).astype(np.float32)
    est = sf.extract_convolution_ir(dry, wet, sr, ir_duration_s=0.8)
    assert est.dtype == np.float32
    assert est.shape[0] == 2
    assert 0.3 * sr <= est.shape[1] <= 0.8 * sr + 1
    assert np.isfinite(est).all()
    # Peak normalized to -1 dBFS (~0.891) and recovered near the true delay.
    peak = float(np.max(np.abs(est)))
    assert np.isclose(peak, 10 ** (-1 / 20), atol=1e-4)
    for c in range(2):
        peak_index = int(np.argmax(np.abs(est[c])))
        assert abs(peak_index - delay) <= int(0.005 * sr)
    # Causal decay: early energy is much stronger than the tail.
    early = np.sqrt(np.mean(est[:, delay : delay + int(0.05 * sr)] ** 2))
    late = np.sqrt(np.mean(est[:, -int(0.05 * sr) :] ** 2))
    assert early > late * 2.0

    # Very short decay trims to at least the 0.3 s minimum and fades the tail.
    short_ir = np.zeros((2, int(0.1 * sr)), dtype=np.float32)
    short_ir[:, 10] = 1.0
    short_wet = np.stack(
        [np.convolve(dry[c], short_ir[c])[:n_samples] for c in range(2)]
    ).astype(np.float32)
    trimmed = sf.extract_convolution_ir(dry, short_wet, sr, ir_duration_s=2.5)
    assert trimmed.shape[1] >= int(0.3 * sr)
    assert trimmed.shape[1] < int(2.5 * sr)
    assert np.isfinite(trimmed).all()
    assert abs(float(trimmed[:, -1].max())) < 1e-6


def test_tiny_separator_stems_subset_validation(mlx_cpu):
    enc = _randomize_module(
        sf.SFAudioEncoder(_tiny_encoder_config(), compute_dtype=mx.float32), seed=21
    )
    sep = _randomize_module(
        sf.StemFissionSeparatorMLX(_tiny_separator_config(stems=1), compute_dtype=mx.float32),
        seed=22,
    )
    model = sf.StemFissionMLXSeparator(
        enc, {("vocals",): sep}, ["vocals"], residual=None, compute_dtype=mx.float32
    )
    with pytest.raises(ValueError, match="Unknown stem"):
        model.separate(np.zeros((2, 10), dtype=np.float32), 44100, stems=["guitar"])
    with pytest.raises(ValueError, match="at least one stem"):
        sf.StemFissionMLXSeparator(
            enc, {("vocals",): sep}, [], residual=None, compute_dtype=mx.float32
        )


# ---------------------------------------------------------------------------
# Exact cache filenames, HF URLs, direct download, and .pt fallback
# ---------------------------------------------------------------------------


def test_exact_cache_filenames_for_all_models(tmp_path):
    expected = {
        "fission-small": (
            "stem_fission_v1_small_encoder.safetensors",
            "stem_fission_v1_small_separator.safetensors",
            "stem_fission_v1_small.config.json",
        ),
        "fission-large": (
            "stem_fission_v1_large_encoder.safetensors",
            "stem_fission_v1_large_vocals.safetensors",
            "stem_fission_v1_large_drums.safetensors",
            "stem_fission_v1_large_bass.safetensors",
            "stem_fission_v1_large.config.json",
        ),
        "fission-dereverb": (
            "stem_fission_dereverb_v1_large_encoder.safetensors",
            "stem_fission_dereverb_v1_large_separator.safetensors",
            "stem_fission_dereverb_v1_large.config.json",
        ),
    }
    assert set(STEM_FISSION_SPECS) == set(STEM_FISSION_CLI_MODELS) == set(expected)
    for preset, filenames in expected.items():
        assert tuple(STEM_FISSION_SPECS[preset].required_filenames) == filenames
        assert stem_fission_hf_filenames(preset) == filenames
        components, config_path = stem_fission_cache_paths(preset, cache_dir=tmp_path)
        assert config_path == tmp_path / "mlx" / filenames[-1]
        assert {p.name for p in components.values()} == set(filenames[:-1])
    assert STEM_FISSION_SPECS["fission-small"].residual is None
    assert STEM_FISSION_SPECS["fission-large"].residual == "other"
    assert STEM_FISSION_SPECS["fission-dereverb"].residual == "reverb"
    assert STEM_FISSION_SPECS["fission-small"].default_quality == "medium"
    assert STEM_FISSION_SPECS["fission-large"].default_quality == "highest"
    assert STEM_FISSION_SPECS["fission-dereverb"].default_quality == "highest"


def test_hf_repo_resolution_env_and_urls(monkeypatch, tmp_path):
    monkeypatch.delenv(STEM_FISSION_MLX_HF_REPO_ENV, raising=False)
    assert DEFAULT_STEM_FISSION_MLX_HF_REPO == "jasperketon3/stem-fission-mlx"
    assert get_stem_fission_hf_repo() == "jasperketon3/stem-fission-mlx"
    monkeypatch.setenv(STEM_FISSION_MLX_HF_REPO_ENV, " jake/stem-fission-mlx ")
    assert get_stem_fission_hf_repo() == "jake/stem-fission-mlx"
    assert get_stem_fission_hf_repo("other/stem-fission-mlx") == "other/stem-fission-mlx"
    assert (
        get_stem_fission_hf_repo("https://huggingface.co/jake/stem-fission-mlx/")
        == "jake/stem-fission-mlx"
    )
    assert (
        stem_fission_hf_url("jake/stem-fission-mlx", "stem_fission_v1_small_encoder.safetensors")
        == "https://huggingface.co/jake/stem-fission-mlx/resolve/main/"
        "stem_fission_v1_small_encoder.safetensors"
    )
    assert stem_fission_needs_download("fission-small", cache_dir=tmp_path)


def test_resolve_stem_fission_direct_download_and_cache_hit(tmp_path):
    downloads: list[tuple[str, Path]] = []
    events: list[tuple[str, str, int, int | None, int, int]] = []
    expected_urls = [
        "https://huggingface.co/jake/stem-fission-mlx/resolve/main/"
        "stem_fission_v1_small_encoder.safetensors",
        "https://huggingface.co/jake/stem-fission-mlx/resolve/main/"
        "stem_fission_v1_small_separator.safetensors",
        "https://huggingface.co/jake/stem-fission-mlx/resolve/main/"
        "stem_fission_v1_small.config.json",
    ]

    def fake_downloader(url: str, dest: Path, cb):
        downloads.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = f"payload:{dest.name}".encode()
        dest.write_bytes(payload)
        cb(len(payload), len(payload))
        cb(len(payload), len(payload))
        return dest

    bundle = resolve_stem_fission_checkpoint(
        "fission-small",
        repo="jake/stem-fission-mlx",
        cache_dir=tmp_path,
        downloader=fake_downloader,
        progress_callback=lambda *args: events.append(args),
    )
    assert bundle.repo == "jake/stem-fission-mlx"
    assert bundle.config_path == tmp_path / "mlx" / "stem_fission_v1_small.config.json"
    assert bundle.encoder_path.name == "stem_fission_v1_small_encoder.safetensors"
    assert list(bundle.separator_paths.values())[0].name == (
        "stem_fission_v1_small_separator.safetensors"
    )
    assert [url for url, _ in downloads] == expected_urls
    assert [dest for _, dest in downloads] == [
        tmp_path / "mlx" / name
        for name in (
            "stem_fission_v1_small_encoder.safetensors",
            "stem_fission_v1_small_separator.safetensors",
            "stem_fission_v1_small.config.json",
        )
    ]
    assert all(not p.name.endswith(".part") for p in (tmp_path / "mlx").iterdir())
    assert events
    assert events[-1][0] == "fission-small"
    assert events[-1][1] == "stem_fission_v1_small.config.json"
    assert events[-1][4:] == (3, 3)
    assert not stem_fission_needs_download("fission-small", cache_dir=tmp_path)

    def fail_downloader(url: str, dest: Path, cb):
        raise AssertionError(f"cache hit must not download {url}")

    cached = resolve_stem_fission_checkpoint(
        "fission-small",
        repo="jake/stem-fission-mlx",
        cache_dir=tmp_path,
        downloader=fail_downloader,
    )
    assert cached.config_path == bundle.config_path


@pytest.mark.parametrize("preset", list(STEM_FISSION_CLI_MODELS))
def test_resolve_stem_fission_falls_back_to_upstream_pt(tmp_path, preset):
    spec = get_stem_fission_spec(preset)
    pt_downloads: list[str] = []
    converter_calls: list[dict] = []

    def fake_downloader(url: str, dest: Path, cb):
        if "jasperketon3/stem-fission-mlx" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        pt_downloads.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-pt-weights")
        cb(len(b"fake-pt-weights"), len(b"fake-pt-weights"))
        return dest

    def fake_converter(preset_arg, pt_paths, *, cache_dir=None, dtype=None):
        converter_calls.append(
            {"preset": preset_arg, "pt_paths": pt_paths, "cache_dir": cache_dir, "dtype": dtype}
        )
        components, config_path = stem_fission_cache_paths(preset_arg, cache_dir=cache_dir)
        for path in components.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"converted-mlx")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps({"dtype": dtype, "preset": preset_arg}), encoding="utf-8")
        return {"config": config_path, **components}

    bundle = resolve_stem_fission_checkpoint(
        preset,
        repo="jasperketon3/stem-fission-mlx",
        cache_dir=tmp_path,
        downloader=fake_downloader,
        converter=fake_converter,
    )
    assert bundle.repo == "facebook/stem-fission"
    assert pt_downloads == [
        f"https://huggingface.co/facebook/stem-fission/resolve/main/{name}"
        for name in spec.pt_filenames
    ]
    pt_dir = tmp_path / "stem-fission-pt"
    assert sorted(p.name for p in pt_dir.iterdir()) == sorted(spec.pt_filenames)
    assert len(converter_calls) == 1
    call = converter_calls[0]
    assert call["preset"] == preset
    assert call["cache_dir"] == tmp_path
    assert call["dtype"] == STEM_FISSION_MLX_DTYPE
    assert set(call["pt_paths"]) == set(spec.pt_filenames)
    for name in spec.required_filenames:
        path = tmp_path / "mlx" / name
        assert path.is_file() and path.stat().st_size > 0
    assert not stem_fission_needs_download(preset, cache_dir=tmp_path)


def test_convert_stem_fission_from_pt_writes_exact_cache_with_dtype_metadata(tmp_path, mlx_cpu):
    import torch

    enc_cfg = _tiny_encoder_config()
    sep_cfg = _tiny_separator_config(stems=4, strides=(1, 1, 1), value_gain=True)
    encoder = _randomize_module(sf.SFAudioEncoder(enc_cfg, compute_dtype=mx.float32), seed=41)
    separator = _randomize_module(
        sf.StemFissionSeparatorMLX(sep_cfg, compute_dtype=mx.float32), seed=42
    )

    def _torch_state(module) -> dict[str, torch.Tensor]:
        state = {}
        for key, value in tree_flatten(module.parameters()):
            arr = np.array(value, copy=True)
            if key.endswith(".weight") and arr.ndim == 4:
                arr = np.transpose(arr, (0, 3, 1, 2))
            elif key.endswith(".weight") and arr.ndim == 3:
                arr = np.transpose(arr, (0, 2, 1))
            state[key] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        return state

    spec = get_stem_fission_spec("fission-small")
    enc_pt = tmp_path / "enc.pt"
    sep_pt = tmp_path / "sep.pt"
    torch.save(_torch_state(encoder), str(enc_pt))
    torch.save(_torch_state(separator), str(sep_pt))
    pt_paths = {
        spec.encoder_pt_filename: enc_pt,
        spec.separator_groups[0][2]: sep_pt,
    }
    written = sf.convert_stem_fission_from_pt(
        "fission-small",
        pt_paths,
        cache_dir=tmp_path / "cache",
        dtype="fp16",
    )
    assert written["config"].name == "stem_fission_v1_small.config.json"
    assert written["encoder"].name == "stem_fission_v1_small_encoder.safetensors"
    assert written["separator"].name == "stem_fission_v1_small_separator.safetensors"
    cfg = json.loads(written["config"].read_text(encoding="utf-8"))
    assert cfg["dtype"] == "fp16"
    assert cfg["preset"] == "fission-small"
    assert cfg["parameter_counts"]["total"] == sum(
        cfg["parameter_counts"][k] for k in ("encoder", "separator")
    )
    for component, reference in (("encoder", encoder), ("separator", separator)):
        weights, metadata = mx.load(str(written[component]), return_metadata=True)
        assert metadata["dtype"] == "fp16"
        assert metadata["preset"] == "fission-small"
        ref = dict(tree_flatten(reference.parameters()))
        assert set(weights) == set(ref)
        for key in ref:
            assert tuple(weights[key].shape) == tuple(ref[key].shape)
            assert weights[key].dtype == mx.float16


def test_prefetch_stem_fission_models_progress_and_cache_reuse(tmp_path):
    events: list[tuple[str, str, int, int | None, int, int]] = []

    def fake_downloader(url: str, dest: Path, cb):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x" * 100)
        cb(40, 100)
        cb(100, 100)
        return dest

    result = prefetch_stem_fission_models(
        ["fission-small"],
        repo="jake/stem-fission-mlx",
        cache_dir=tmp_path,
        progress_callback=lambda *args: events.append(args),
        downloader=fake_downloader,
    )
    assert set(result) == {"fission-small"}
    assert result["fission-small"].config_path.name == "stem_fission_v1_small.config.json"
    assert events[0][:2] == ("fission-small", "stem_fission_v1_small_encoder.safetensors")
    assert events[0][4:] == (1, 3)
    assert events[1][0:2] == ("fission-small", "stem_fission_v1_small_encoder.safetensors")
    assert events[-1][1] == "stem_fission_v1_small.config.json"
    assert events[-1][4:] == (3, 3)

    cached_events: list[tuple[str, str, int, int | None, int, int]] = []

    def fail_downloader(url: str, dest: Path, cb):
        raise AssertionError("cache hit must not download")

    again = prefetch_stem_fission_models(
        ["fission-small"],
        repo="jake/stem-fission-mlx",
        cache_dir=tmp_path,
        progress_callback=lambda *args: cached_events.append(args),
        downloader=fail_downloader,
    )
    assert again["fission-small"].config_path.is_file()
    assert [(e[1], e[2], e[3], e[4], e[5]) for e in cached_events] == [
        ("stem_fission_v1_small_encoder.safetensors", 100, 100, 1, 3),
        ("stem_fission_v1_small_separator.safetensors", 100, 100, 2, 3),
        ("stem_fission_v1_small.config.json", 100, 100, 3, 3),
    ]


def test_prefetch_stem_fission_rejects_unknown_preset(tmp_path):
    with pytest.raises(ValueError, match="Unknown Stem Fission download preset"):
        prefetch_stem_fission_models(["v1-Large"], cache_dir=tmp_path)
    with pytest.raises(ValueError, match="At least one Stem Fission"):
        prefetch_stem_fission_models([], cache_dir=tmp_path)


# ---------------------------------------------------------------------------
# Zero-PyTorch import check on the direct MLX safetensors path
# ---------------------------------------------------------------------------


def _write_tiny_fission_small_cache(cache_base: Path) -> Path:
    mlx_dir = cache_base / "mlx"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    enc_cfg = _tiny_encoder_config()
    sep_cfg = _tiny_separator_config(stems=4, strides=(1, 1, 1), value_gain=True)
    encoder = _randomize_module(sf.SFAudioEncoder(enc_cfg, compute_dtype=mx.float32), seed=31)
    separator = _randomize_module(
        sf.StemFissionSeparatorMLX(sep_cfg, compute_dtype=mx.float32), seed=32
    )
    enc_weights = dict(tree_flatten(encoder.parameters()))
    sep_weights = dict(tree_flatten(separator.parameters()))
    mx.eval(*enc_weights.values(), *sep_weights.values())
    mx.save_safetensors(
        str(mlx_dir / "stem_fission_v1_small_encoder.safetensors"),
        enc_weights,
        metadata={"dtype": "fp32", "preset": "fission-small"},
    )
    mx.save_safetensors(
        str(mlx_dir / "stem_fission_v1_small_separator.safetensors"),
        sep_weights,
        metadata={"dtype": "fp32", "preset": "fission-small"},
    )
    config = {
        "preset": "fission-small",
        "upstream_model": "v1-Small",
        "dtype": "fp32",
        "stems": ["vocals", "drums", "bass", "other"],
        "residual": None,
        "extend_edges": True,
        "default_quality": "medium",
        "encoder": {"dim": 128, "depth": 1, "heads": 2, "loudest_channel": False},
        "separator": {
            "stems": 4,
            "dim": 8,
            "heads": 2,
            "bands": 4,
            "spectral_dim": 8,
            "spectral_heads": 2,
            "feature_layers": 2,
            "feature_dim": 1024,
            "refinement_passes": 0,
            "strides": [1, 1, 1],
            "conv_kernel": 0,
            "value_gain": True,
            "band_bias": False,
        },
        "separator_groups": [
            {
                "stems": ["drums", "bass", "other", "vocals"],
                "file": "stem_fission_v1_small_separator.safetensors",
            }
        ],
    }
    config_path = mlx_dir / "stem_fission_v1_small.config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return cache_base


def test_direct_mlx_load_never_imports_torch(tmp_path):
    cache_base = _write_tiny_fission_small_cache(tmp_path)
    script = r'''
import numpy as np
import sys
from pathlib import Path
from deformer_stems.stem_fission_mlx import StemFissionMLXSeparator

sep = StemFissionMLXSeparator.from_cache(
    "fission-small",
    stems=["vocals"],
    quality="medium",
    cache_dir=Path(sys.argv[1]),
    dtype="fp32",
)
assert sep.dtype_name == "fp32"
assert list(sep.stems) == ["vocals"]
assert list(sep.separators) == [("drums", "bass", "other", "vocals")]
out = sep.separate(np.zeros((2, 100), dtype=np.float32), 44100, stems=["vocals"])
assert list(out) == ["vocals"]
assert out["vocals"].shape == (2, 100)
assert np.isfinite(out["vocals"]).all()
torch_modules = [m for m in sys.modules if m == "torch" or m.startswith("torch.")]
assert not torch_modules, torch_modules
print("ok")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(cache_base)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "ok" in proc.stdout


def test_module_source_has_no_top_level_torch_import():
    import ast

    source = (REPO_ROOT / "src" / "deformer_stems" / "stem_fission_mlx.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    top_level_torch_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_torch_imports.extend(
                alias.name for alias in node.names if alias.name.split(".")[0] == "torch"
            )
        elif isinstance(node, ast.ImportFrom) and str(node.module).split(".")[0] == "torch":
            top_level_torch_imports.append(str(node.module))
    assert top_level_torch_imports == []


# ---------------------------------------------------------------------------
# CLI parsing, --quality, --json-progress, --download-only
# ---------------------------------------------------------------------------


def test_cli_parse_fission_models_aliases_stems_and_quality():
    from deformer_stems.cli import parse_args

    args = parse_args(["song.mp3", "--model", "fission-small"])
    assert args.model == "fission-small"
    assert args.stem_list == ["vocals", "drums", "bass", "other"]
    assert args.quality is None
    assert args.save_ir is False
    assert parse_args(["song.mp3", "--model", "fission-dereverb", "--save-ir"]).save_ir is True

    args = parse_args(
        [
            "song.mp3",
            "--model",
            "fission-dereverb",
            "--stems",
            "vocals,reverb,vocals",
            "--quality",
            "highest",
            "--stem-fission-hf-repo",
            "jake/stem-fission-mlx",
        ]
    )
    assert args.model == "fission-dereverb"
    assert args.stem_list == ["vocals", "reverb"]
    assert args.quality == "highest"
    assert args.stem_fission_hf_repo == "jake/stem-fission-mlx"

    assert parse_args(["song.mp3", "--model", "deformer-s"]).model == "s"
    assert parse_args(["song.mp3", "--model", "deformer-m"]).model == "m"
    assert parse_args(["song.mp3", "--model", "s"]).model == "s"
    assert parse_args(["song.mp3", "--model", "m"]).model == "m"

    with pytest.raises(SystemExit):
        parse_args(["song.mp3", "--model", "fission-small", "--stems", "piano"])
    with pytest.raises(SystemExit):
        parse_args(["song.mp3", "--model", "fission-large", "--quality", "ultra"])
    with pytest.raises(SystemExit):
        parse_args(["song.mp3", "--model", "fission-dereverb", "--stems", "other"])
    with pytest.raises(SystemExit):
        parse_args(["song.mp3", "--model", "fission-small", "--save-ir"])
    with pytest.raises(SystemExit):
        parse_args(["song.mp3", "--model", "m", "--save-ir"])

    downloaded = parse_args(
        [
            "--download-only",
            "--models",
            "s,fission-small,fission-large,fission-dereverb",
        ]
    )
    assert downloaded.download_model_list == [
        "s",
        "fission-small",
        "fission-large",
        "fission-dereverb",
    ]
    assert parse_args(["--download-only", "--model", "fission-small"]).download_model_list == [
        "fission-small"
    ]
    assert parse_args(["--download-only", "--models", "deformer-m"]).download_model_list == ["m"]


def _write_tiny_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00" * 2 * 4410)


def test_cli_stem_fission_json_progress_events(tmp_path, monkeypatch, capsys):
    from deformer_stems.cli import main

    src = tmp_path / "demo.wav"
    _write_tiny_wav(src)
    seen: dict[str, object] = {}

    class FakeSeparator:
        dtype_name = "bf16"

        def __init__(self, *args, **kwargs):
            seen["from_cache_args"] = (args, kwargs)

        def separate(self, wav, sample_rate, stems=None, progress_callback=None):
            assert progress_callback is not None
            seen["stems"] = stems
            progress_callback(1, 2)
            progress_callback(2, 2)
            import torch

            return {"vocals": torch.full((2, 4410), 0.2, dtype=torch.float32)}

    class FakeCls:
        @classmethod
        def from_cache(cls, *args, **kwargs):
            return FakeSeparator(*args, **kwargs)

    def fake_resolve(model, repo=None, cache_dir=None, progress_callback=None):
        seen["resolve"] = (model, repo, cache_dir)
        if progress_callback is not None:
            progress_callback(
                model,
                "stem_fission_v1_small_encoder.safetensors",
                40,
                100,
                1,
                3,
            )
        seen["fake"] = True
        return None  # resolver return value is not needed by the CLI

    monkeypatch.setenv(STEM_FISSION_MLX_HF_REPO_ENV, "jake/stem-fission-mlx")
    with (
        mock.patch("deformer_stems.cli.stem_fission_needs_download", return_value=True),
        mock.patch("deformer_stems.cli.resolve_stem_fission_checkpoint", side_effect=fake_resolve),
        mock.patch("deformer_stems.stem_fission_mlx.StemFissionMLXSeparator", FakeCls),
    ):
        rc = main(
            [
                str(src),
                "--model",
                "fission-small",
                "--stems",
                "vocals",
                "--quality",
                "high",
                "--json-progress",
            ]
        )

    assert rc == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    stages = [ev["stage"] for ev in events if ev["event"] == "stage"]
    assert stages == ["downloading", "loading", "decoding", "separating", "writing"]
    download_events = [ev for ev in events if ev["event"] == "download"]
    assert download_events == [
        {
            "event": "download",
            "model": "fission-small",
            "filename": "stem_fission_v1_small_encoder.safetensors",
            "bytes_downloaded": 40,
            "bytes_total": 100,
            "percent": 40.0,
            "file_index": 1,
            "file_count": 3,
        }
    ]
    progress = [ev for ev in events if ev["event"] == "progress"]
    assert [(ev["window"], ev["total_windows"]) for ev in progress] == [(1, 2), (2, 2)]
    assert all(ev["elapsed_s"] >= 0 for ev in progress)
    stems = [ev for ev in events if ev["event"] == "stem"]
    assert len(stems) == 1 and stems[0]["name"] == "vocals"
    assert (src.parent / "demo - stems" / "vocals.wav").is_file()
    done = events[-1]
    assert done["event"] == "done" and done["written"] == 1 and done["skipped"] == 0
    assert seen["stems"] == ["vocals"]
    assert seen["resolve"] == (
        "fission-small",
        "jake/stem-fission-mlx",
        mock.ANY,
    )
    # Quality is forwarded into StemFissionMLXSeparator.from_cache (kwargs).
    assert seen["from_cache_args"][1]["quality"] == "high"


def test_cli_dereverb_save_ir_writes_ir_wav_and_stem_event(tmp_path, capsys):
    from deformer_stems.cli import main

    src = tmp_path / "vocals.wav"
    _write_tiny_wav(src)
    seen: dict[str, object] = {}

    class FakeDereverbSeparator:
        dtype_name = "fp16"

        @classmethod
        def from_cache(cls, *args, **kwargs):
            seen["from_cache"] = (args, kwargs)
            return cls()

        def separate(self, wav, sample_rate, stems=None, progress_callback=None):
            seen["stems"] = list(stems or [])
            assert progress_callback is not None
            progress_callback(1, 1)
            rng = np.random.default_rng(3)
            dry = (0.1 * rng.standard_normal((2, 4410))).astype(np.float32)
            wet = np.zeros_like(dry)
            wet[:, 40:] = 0.6 * dry[:, :-40]
            wet += (0.005 * rng.standard_normal((2, 4410))).astype(np.float32)
            return {"vocals": dry, "reverb": wet}

    with (
        mock.patch("deformer_stems.cli.stem_fission_needs_download", return_value=False),
        mock.patch("deformer_stems.stem_fission_mlx.StemFissionMLXSeparator", FakeDereverbSeparator),
    ):
        rc = main(
            [
                str(src),
                "--model",
                "fission-dereverb",
                "--stems",
                "vocals",
                "--save-ir",
                "--json-progress",
            ]
        )

    assert rc == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    stages = [ev["stage"] for ev in events if ev["event"] == "stage"]
    assert stages == ["loading", "decoding", "separating", "writing"]
    stems = {ev["name"]: ev for ev in events if ev["event"] == "stem"}
    assert list(stems) == ["vocals", "ir"]
    out_dir = tmp_path / "vocals - stems"
    assert stems["vocals"]["path"] == str(out_dir / "vocals.wav")
    assert stems["ir"]["path"] == str(out_dir / "ir.wav")
    assert stems["ir"]["skipped"] is False
    assert stems["ir"]["peak_db"] == pytest.approx(20 * math.log10(0.8912509), abs=0.05)
    assert (out_dir / "ir.wav").is_file()
    assert not (out_dir / "reverb.wav").exists()
    assert seen["stems"] == ["vocals", "reverb"]
    done = events[-1]
    assert done["event"] == "done" and done["written"] == 2 and done["skipped"] == 0
    import soundfile as sf

    ir_data, ir_sr = sf.read(str(out_dir / "ir.wav"), dtype="float32", always_2d=True)
    assert ir_sr == 44100
    assert np.isfinite(ir_data).all()
    assert ir_data.shape[0] >= int(0.3 * 44100)


def test_cli_download_only_stem_fission_and_mixed_json_progress(tmp_path, monkeypatch, capsys):
    from deformer_stems.cli import main

    monkeypatch.setenv("DEFORMER_STEMS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv(STEM_FISSION_MLX_HF_REPO_ENV, "jake/stem-fission-mlx")
    calls: list[tuple[str, object]] = []

    class FakeBundle:
        pass

    def fake_deformer(models, repo=None, progress_callback=None, **_kwargs):
        calls.append(("deformer", list(models)))
        progress_callback("s", "deformer_s_fp16.safetensors", 100, 100, 1, 2)
        progress_callback("s", "deformer_s.config.json", 100, 100, 2, 2)
        return {"s": FakeBundle()}

    def fake_fission(models, repo=None, cache_dir=None, progress_callback=None, **_kwargs):
        calls.append(("fission", list(models), repo))
        progress_callback("fission-small", "stem_fission_v1_small_encoder.safetensors", 50, 100, 1, 3)
        progress_callback("fission-small", "stem_fission_v1_small_separator.safetensors", 100, 100, 2, 3)
        progress_callback("fission-small", "stem_fission_v1_small.config.json", 100, 100, 3, 3)
        return {"fission-small": FakeBundle()}

    with (
        mock.patch("deformer_stems.cli.prefetch_mlx_models", side_effect=fake_deformer),
        mock.patch("deformer_stems.cli.prefetch_stem_fission_models", side_effect=fake_fission),
    ):
        rc = main(
            [
                "--download-only",
                "--models",
                "s,fission-small",
                "--json-progress",
            ]
        )

    assert rc == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    assert events[0]["event"] == "stage"
    assert "DeFormer-S" in events[0]["message"] and "Stem Fission v1-Small" in events[0]["message"]
    downloads = [ev for ev in events if ev["event"] == "download"]
    assert len(downloads) == 5
    assert [(ev["file_index"], ev["file_count"]) for ev in downloads] == [
        (1, 5),
        (2, 5),
        (3, 5),
        (4, 5),
        (5, 5),
    ]
    assert downloads[0]["model"] == "s"
    assert downloads[2]["model"] == "fission-small"
    assert downloads[2]["percent"] == 50.0
    assert downloads[-1]["filename"] == "stem_fission_v1_small.config.json"
    assert events[-1]["event"] == "done"
    assert calls[0] == ("deformer", ["s"])
    assert calls[1] == ("fission", ["fission-small"], "jake/stem-fission-mlx")


def test_cli_download_only_fission_only_no_deformer_calls(tmp_path, monkeypatch, capsys):
    from deformer_stems.cli import main

    monkeypatch.setenv("DEFORMER_STEMS_CACHE_DIR", str(tmp_path))

    class FakeBundle:
        pass

    with (
        mock.patch(
            "deformer_stems.cli.prefetch_mlx_models",
            side_effect=AssertionError("DeFormer prefetch should not run"),
        ),
        mock.patch(
            "deformer_stems.cli.prefetch_stem_fission_models",
            return_value={"fission-large": FakeBundle()},
        ) as mock_prefetch,
    ):
        rc = main(["--download-only", "--model", "fission-large", "--json-progress"])
    assert rc == 0
    mock_prefetch.assert_called_once()
    assert mock_prefetch.call_args.args[0] == ["fission-large"]
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    assert events[0]["event"] == "stage"
    assert events[-1]["event"] == "done"


# ---------------------------------------------------------------------------
# HF bundle manifest / checksum / model-card validation
# ---------------------------------------------------------------------------


def _load_export_script():
    script_path = REPO_ROOT / "scripts" / "export_stem_fission_mlx.py"
    spec = importlib.util.spec_from_file_location("export_stem_fission_mlx", script_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_bundle_matches_manifest_and_frontmatter():
    assert BUNDLE_DIR.is_dir(), f"Expected exported HF bundle at {BUNDLE_DIR}"
    export_script = _load_export_script()
    manifest = export_script.verify_bundle(BUNDLE_DIR, reload_models=False)
    assert manifest["format_version"] == 1
    assert manifest["dtype"] == export_script.TARGET_DTYPE
    assert manifest["framework"] == "mlx"
    assert set(manifest["presets"]) == set(STEM_FISSION_CLI_MODELS)
    for preset in STEM_FISSION_CLI_MODELS:
        info = manifest["presets"][preset]
        spec = get_stem_fission_spec(preset)
        assert info["upstream_model"] == spec.upstream_model
        assert set(info["files"]) == set(spec.required_filenames)
        for component in info["components"].values():
            assert component["dtype"] == manifest["dtype"]
            assert component["weights_bytes"] > 0
            assert len(component["weights_sha256"]) == 64
        cfg = json.loads((BUNDLE_DIR / info["config_file"]).read_text(encoding="utf-8"))
        assert cfg["dtype"] == manifest["dtype"]
        assert cfg["preset"] == preset

    readme = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8")
    frontmatter = readme.split("---", 2)[1]
    for line in (
        "license: mit",
        "base_model: facebook/stem-fission",
        "base_model_relation: quantized",
        "library_name: mlx",
        "pipeline_tag: audio-to-audio",
        "tags: [mlx, apple-silicon, music-source-separation, audio]",
    ):
        assert line in frontmatter
    for needle in (
        "Meta FAIR",
        "PupuM2D",
        "facebook/stem-fission",
        "github.com/facebookresearch/stem-fission",
        "2612.27694",
        "Reuben Dunn",
        "StemLab",
        "jake-101/deformer-stems",
        "jasperketon3/stem-fission-mlx",
        "M5 Max",
    ):
        assert needle in readme
    assert (BUNDLE_DIR / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    assert "Meta Platforms" in (BUNDLE_DIR / "LICENSE").read_text(encoding="utf-8")
    assert (BUNDLE_DIR / "LICENSE_PupuM2D").read_text(encoding="utf-8").startswith("MIT License")
    assert "PupuM2D" in (BUNDLE_DIR / "LICENSE_PupuM2D").read_text(encoding="utf-8")


def test_export_build_readme_matches_hf_model_card_metadata_and_links():
    export_script = _load_export_script()
    meta = {}
    for preset in STEM_FISSION_CLI_MODELS:
        spec = get_stem_fission_spec(preset)
        components = {
            "encoder": {
                "weights_file": spec.encoder_filename,
                "weights_bytes": 1_000_000,
            },
            "separator": {
                "weights_file": spec.separator_groups[0][1],
                "weights_bytes": 2_000_000,
            },
        }
        meta[preset] = {
            "stems": list(spec.stems),
            "parameter_count": 123_456,
            "components": components,
        }
    readme = export_script.build_readme(meta, dtype="bf16")
    assert readme.startswith("---\n")
    frontmatter = readme.split("---", 2)[1]
    for line in (
        "license: mit",
        "base_model: facebook/stem-fission",
        "base_model_relation: quantized",
        "library_name: mlx",
        "pipeline_tag: audio-to-audio",
        "tags: [mlx, apple-silicon, music-source-separation, audio]",
    ):
        assert line in frontmatter
    for needle in (
        "[facebook/stem-fission](https://huggingface.co/facebook/stem-fission)",
        "[github.com/facebookresearch/stem-fission](https://github.com/facebookresearch/stem-fission)",
        "[jake-101/deformer-stems](https://github.com/jake-101/deformer-stems)",
        "StemLab",
        "arXiv:2612.27694",
        "PupuM2D",
        "jasperketon3/stem-fission-mlx",
        "Meta FAIR",
        "fission-small",
        "fission-large",
        "fission-dereverb",
    ):
        assert needle in readme


def test_export_script_checksum_and_tamper_detection(tmp_path):
    export_script = _load_export_script()
    (tmp_path / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    export_script.write_checksums(tmp_path)
    lines = (tmp_path / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    assert lines == [f"{export_script.sha256_file(tmp_path / 'LICENSE')}  LICENSE"]
    (tmp_path / "LICENSE").write_text("tampered\n", encoding="utf-8")
    assert export_script.sha256_file(tmp_path / "LICENSE") != lines[0].split("  ", 1)[0]
