"""Tests for direct Hugging Face MLX weights support, fallbacks, and HF bundle export."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

from deformer_stems.checkpoints import (
    DEFAULT_MLX_HF_REPO,
    HF_BASE_URL,
    MLX_HF_REPO_ENV,
    get_mlx_hf_repo,
    mlx_direct_cache_paths,
    mlx_direct_needs_download,
    mlx_hf_filenames,
    mlx_hf_url,
    prefetch_mlx_models,
    resolve_checkpoint,
    resolve_mlx_direct_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = Path("/Users/jake/Downloads/DeFormer-MLX-hf-upload")


def _load_export_script():
    script_path = REPO_ROOT / "scripts" / "export_hf_mlx.py"
    spec = importlib.util.spec_from_file_location("export_hf_mlx", script_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mlx_hf_filenames_repo_resolution_and_urls(monkeypatch):
    assert mlx_hf_filenames("s") == (
        "deformer_s_fp16.safetensors",
        "deformer_s.config.json",
    )
    assert mlx_hf_filenames("m") == (
        "deformer_m_fp16.safetensors",
        "deformer_m.config.json",
    )
    assert (
        mlx_hf_url("jake/DeFormer-MLX", "deformer_m_fp16.safetensors")
        == "https://huggingface.co/jake/DeFormer-MLX/resolve/main/deformer_m_fp16.safetensors"
    )

    monkeypatch.delenv(MLX_HF_REPO_ENV, raising=False)
    assert DEFAULT_MLX_HF_REPO == "jasperketon3/DeFormer-MLX"
    assert get_mlx_hf_repo() == "jasperketon3/DeFormer-MLX"
    monkeypatch.setenv(MLX_HF_REPO_ENV, " jake/DeFormer-MLX ")
    assert get_mlx_hf_repo() == "jake/DeFormer-MLX"
    assert get_mlx_hf_repo("other/DeFormer-MLX") == "other/DeFormer-MLX"
    assert get_mlx_hf_repo("https://huggingface.co/jake/DeFormer-MLX/") == "jake/DeFormer-MLX"
    # Blank env falls back to the built-in default.
    monkeypatch.setenv(MLX_HF_REPO_ENV, "   ")
    assert get_mlx_hf_repo() == "jasperketon3/DeFormer-MLX"
    monkeypatch.setattr("deformer_stems.checkpoints.DEFAULT_MLX_HF_REPO", None)
    assert get_mlx_hf_repo() is None


def test_resolve_mlx_direct_downloads_fp16_safetensors_and_config(tmp_path):
    downloads: list[tuple[str, Path]] = []

    def fake_downloader(url: str, dest: Path) -> Path:
        downloads.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f"payload:{Path(url).name}".encode())
        return dest

    files = resolve_mlx_direct_checkpoint(
        model="s",
        dtype="fp16",
        repo="jake/DeFormer-MLX",
        cache_dir=tmp_path,
        downloader=fake_downloader,
    )
    assert files is not None
    assert files.repo == "jake/DeFormer-MLX"
    weights_expected, config_expected = mlx_direct_cache_paths("s", cache_dir=tmp_path)
    assert files.weights_path == weights_expected
    assert files.config_path == config_expected
    assert weights_expected.parent == tmp_path / "mlx"
    assert weights_expected.name == "deformer_s_fp16.safetensors"
    assert config_expected.name == "deformer_s.config.json"
    assert downloads == [
        (
            "https://huggingface.co/jake/DeFormer-MLX/resolve/main/deformer_s_fp16.safetensors",
            weights_expected,
        ),
        (
            "https://huggingface.co/jake/DeFormer-MLX/resolve/main/deformer_s.config.json",
            config_expected,
        ),
    ]
    assert weights_expected.read_bytes() == b"payload:deformer_s_fp16.safetensors"
    assert config_expected.read_bytes() == b"payload:deformer_s.config.json"
    assert list((tmp_path / "mlx").glob("*.part")) == []

    # Second resolution hits the cache without touching the network.
    called = False

    def fail_downloader(url: str, dest: Path) -> Path:
        nonlocal called
        called = True
        raise AssertionError("cache hit must not download")

    assert mlx_direct_needs_download(
        "s", dtype="fp16", repo="jake/DeFormer-MLX", cache_dir=tmp_path
    ) is False
    cached = resolve_mlx_direct_checkpoint(
        model="s",
        dtype="auto",
        repo="jake/DeFormer-MLX",
        cache_dir=tmp_path,
        downloader=fail_downloader,
    )
    assert cached is not None and not called


def test_direct_mlx_falls_back_to_facebook_deformer_pt_when_unset_or_fp32(tmp_path, monkeypatch):
    monkeypatch.delenv(MLX_HF_REPO_ENV, raising=False)
    monkeypatch.setattr("deformer_stems.checkpoints.DEFAULT_MLX_HF_REPO", None)
    assert (
        resolve_mlx_direct_checkpoint(
            model="s", dtype="fp16", repo=None, cache_dir=tmp_path
        )
        is None
    )
    assert mlx_direct_needs_download("s", dtype="auto", cache_dir=tmp_path) is False

    # With a repo configured, still fall back for fp32, bf16, paper presets, or --ckpt.
    assert (
        resolve_mlx_direct_checkpoint(
            model="s", dtype="fp32", repo="jake/DeFormer-MLX", cache_dir=tmp_path
        )
        is None
    )
    assert (
        resolve_mlx_direct_checkpoint(
            model="m", dtype="bf16", repo="jake/DeFormer-MLX", cache_dir=tmp_path
        )
        is None
    )
    assert (
        resolve_mlx_direct_checkpoint(
            model="paper", dtype="fp16", repo="jake/DeFormer-MLX", cache_dir=tmp_path
        )
        is None
    )
    assert (
        resolve_mlx_direct_checkpoint(
            model="s",
            dtype="fp16",
            ckpt="/tmp/custom.pt",
            repo="jake/DeFormer-MLX",
            cache_dir=tmp_path,
        )
        is None
    )

    # Fallback resolves the official facebook/DeFormer .pt checkpoint URL.
    seen: list[str] = []

    def fake_downloader(url: str, dest: Path) -> Path:
        seen.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"pt")
        return dest

    resolved = resolve_checkpoint(model="s", cache_dir=tmp_path, downloader=fake_downloader)
    assert resolved == tmp_path / "deformer_s.pt"
    assert seen == [f"{HF_BASE_URL}/deformer_s.pt"]


def test_direct_mlx_missing_file_falls_back_to_facebook_deformer_pt(tmp_path):
    import urllib.error

    def not_found(url: str, dest: Path) -> Path:
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    files = resolve_mlx_direct_checkpoint(
        model="s",
        dtype="fp16",
        repo="jasperketon3/DeFormer-MLX",
        cache_dir=tmp_path,
        downloader=not_found,
    )
    assert files is None
    assert not (tmp_path / "mlx").exists()


def test_cli_falls_back_to_pt_when_hf_mlx_file_is_unavailable(tmp_path, monkeypatch, capsys):
    import urllib.error
    import wave

    import torch

    from deformer_stems.cli import main
    from deformer_stems.separator import SeparationResult

    src = tmp_path / "demo.wav"
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00\x00\x00" * 64)

    monkeypatch.delenv(MLX_HF_REPO_ENV, raising=False)
    monkeypatch.setattr(
        "deformer_stems.checkpoints.get_cache_dir", lambda: tmp_path / "cache"
    )
    seen: dict[str, object] = {}

    class _FakeSep:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def separate(self, wav, sr, stems=None, progress_callback=None):
            return SeparationResult(
                stems={"drums": torch.zeros((2, wav.shape[-1]), dtype=torch.float32)},
                device_used="mlx-gpu",
                fell_back_to_cpu=False,
                elapsed_seconds=0.01,
                backend_used="mlx",
                dtype_used="float16",
            )

    pt_path = tmp_path / "deformer_s.pt"
    with (
        mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(
                "https://huggingface.co/jasperketon3/DeFormer-MLX/resolve/main/"
                "deformer_s_fp16.safetensors",
                404,
                "Not Found",
                {},
                None,
            ),
        ),
        mock.patch(
            "deformer_stems.cli.resolve_checkpoint", return_value=pt_path
        ) as mock_pt,
        mock.patch("deformer_stems.cli.ManagedSeparator", _FakeSep),
    ):
        rc = main(
            [
                str(src),
                "--model",
                "s",
                "--backend",
                "mlx",
                "--dtype",
                "fp16",
                "--stems",
                "drums",
            ]
        )

    assert rc == 0
    mock_pt.assert_called_once_with(model="s", ckpt=None)
    assert seen["checkpoint_path"] == pt_path
    assert "mlx_config_path" not in seen
    assert "falling back to facebook/DeFormer" in capsys.readouterr().err


def test_mlx_model_has_no_top_level_torch_import():
    tree = ast.parse((REPO_ROOT / "src/deformer_stems/mlx_model.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert not any(alias.name.split(".")[0] == "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "torch"


def test_direct_safetensors_path_loads_without_importing_torch(tmp_path):
    """Run in a subprocess with torch import blocked to prove zero-PyTorch direct loading."""
    script = r'''
import importlib.abc
import json
import sys
from pathlib import Path

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError(f"torch must not be imported on direct MLX path: {fullname}")
        return None

sys.meta_path.insert(0, BlockTorch())

import mlx.core as mx
from mlx.utils import tree_flatten

from deformer_stems.checkpoints import resolve_mlx_direct_checkpoint
from deformer_stems.mlx_model import (
    MLXDeFormer,
    MLXDeFormerConfig,
    load_mlx_safetensors,
)

base = Path(sys.argv[1])
cfg_dict = {
    "sources": ["drums", "bass"],
    "sample_rate": 16000,
    "audio_channels": 2,
    "segment_samples": 512,
    "dims": [4, 8, 16],
    "nfft": 64,
    "hop_size": 32,
    "band_ratios": [0.175, 0.392, 0.433],
    "band_strides": [1, 2, 4],
    "band_kernels": [3, 2, 4],
    "band_depths": [1, 1, 1],
    "band_compress": [2, 2, 2],
    "conv_kernel": 3,
    "slot_width": 16,
    "n_demix_layers": 1,
    "mlp_ratio": 4.0,
}
cfg = MLXDeFormerConfig.from_dict(cfg_dict)
model = MLXDeFormer(cfg, compute_dtype=mx.float16)
weights = {k: v.astype(mx.float16) for k, v in tree_flatten(model.parameters())}
mx.eval(*weights.values())
src_weights = base / "source.safetensors"
mx.save_safetensors(str(src_weights), weights)
src_config = base / "source.config.json"
src_config.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

payloads = {
    "deformer_s_fp16.safetensors": src_weights.read_bytes(),
    "deformer_s.config.json": src_config.read_bytes(),
}
downloads = []

def fake_downloader(url, dest):
    downloads.append(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payloads[dest.name])
    return dest

files = resolve_mlx_direct_checkpoint(
    model="s",
    dtype="fp16",
    repo="jake/DeFormer-MLX",
    cache_dir=base / "cache",
    downloader=fake_downloader,
)
assert files is not None
loaded = load_mlx_safetensors(files.weights_path, files.config_path, dtype="fp16")
assert loaded.compute_dtype == mx.float16
assert loaded.cfg.sources == ["drums", "bass"]
assert all(not (m.startswith("torch")) for m in sys.modules), [m for m in sys.modules if m.startswith("torch")]
assert downloads == [
    "https://huggingface.co/jake/DeFormer-MLX/resolve/main/deformer_s_fp16.safetensors",
    "https://huggingface.co/jake/DeFormer-MLX/resolve/main/deformer_s.config.json",
]
print("ok")
'''
    import subprocess

    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "ok" in proc.stdout


def test_export_bundle_matches_source_configs_and_model_card_header(tmp_path):
    assert BUNDLE_DIR.is_dir(), f"Expected exported HF bundle at {BUNDLE_DIR}"

    export_hf_mlx = _load_export_script()
    manifest = export_hf_mlx.verify_bundle(BUNDLE_DIR, reload_models=False)
    assert manifest["format_version"] == 1
    assert manifest["dtype"] == "fp16"
    assert set(manifest["presets"]) == {"s", "m"}

    # Config JSON preserves the exact cached architecture config metadata.
    cache_mlx = Path.home() / ".cache" / "deformer-stems" / "mlx"
    for preset in ("s", "m"):
        info = manifest["presets"][preset]
        exported_cfg = json.loads(
            (BUNDLE_DIR / info["config_file"]).read_text(encoding="utf-8")
        )
        assert isinstance(exported_cfg["dims"], list)
        assert info["parameter_count"] > 0
        cached_meta = cache_mlx / f"deformer_{preset}.json"
        if cached_meta.is_file():
            source_cfg = json.loads(cached_meta.read_text(encoding="utf-8"))["config"]
            assert exported_cfg == source_cfg

    readme = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8")
    frontmatter = readme.split("---", 2)[1]
    assert "license: cc-by-nc-4.0" in frontmatter
    assert "tags: [mlx, apple-silicon, music-source-separation, audio]" in frontmatter
    for needle in (
        "Meta FAIR",
        "Or Tal",
        "Yossi Adi",
        "facebook/DeFormer",
        "github.com/facebookresearch/DeFormer",
        "2612.27220",
        "NHWC",
        "M5 Max",
        "jasperketon3/DeFormer-MLX",
    ):
        assert needle in readme

    license_text = (BUNDLE_DIR / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("Attribution-NonCommercial 4.0 International")
    assert "Creative Commons Attribution-NonCommercial 4.0 International" in license_text


def test_export_build_readme_matches_hf_model_card_metadata_and_links():
    export_hf_mlx = _load_export_script()
    readme = export_hf_mlx.build_readme(
        {
            "s": {
                "weights_file": "deformer_s_fp16.safetensors",
                "config_file": "deformer_s.config.json",
                "parameter_count": 46_009_488,
                "weights_bytes": 92_000_000,
            },
            "m": {
                "weights_file": "deformer_m_fp16.safetensors",
                "config_file": "deformer_m.config.json",
                "parameter_count": 152_484_752,
                "weights_bytes": 305_000_000,
            },
        }
    )
    assert readme.startswith("---\n")
    frontmatter = readme.split("---", 2)[1]
    assert "license: cc-by-nc-4.0" in frontmatter
    assert "base_model: facebook/DeFormer" in frontmatter
    assert "base_model_relation: quantized" in frontmatter
    assert "tags: [mlx, apple-silicon, music-source-separation, audio]" in frontmatter
    assert "library_name: mlx" in frontmatter
    assert "pipeline_tag: audio-to-audio" in frontmatter

    for needle in (
        "[facebook/DeFormer](https://huggingface.co/facebook/DeFormer)",
        "[jake-101/deformer-stems](https://github.com/jake-101/deformer-stems)",
        "github.com/facebookresearch/DeFormer",
        "arXiv:2612.27220",
        "jasperketon3/DeFormer-MLX",
        "Meta FAIR",
        "Or Tal",
        "Yossi Adi",
        "NHWC",
    ):
        assert needle in readme


def test_cli_uses_direct_mlx_bundle_with_json_downloading_stage(tmp_path, monkeypatch, capsys):
    import torch

    from deformer_stems.checkpoints import MLXBundleFiles
    from deformer_stems.cli import main
    from deformer_stems.separator import SeparationResult

    src = tmp_path / "demo.wav"
    import wave

    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00\x00\x00" * 64)

    weights = tmp_path / "cache" / "mlx" / "deformer_s_fp16.safetensors"
    config = tmp_path / "cache" / "mlx" / "deformer_s.config.json"
    direct = MLXBundleFiles(
        preset="s", repo="jake/DeFormer-MLX", weights_path=weights, config_path=config
    )
    seen: dict[str, object] = {}

    class _FakeSep:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            cb = kwargs.get("stage_callback")
            if cb is not None:
                cb("loading", "Loading MLX weights...")

        def separate(self, wav, sr, stems=None, progress_callback=None):
            return SeparationResult(
                stems={"drums": torch.zeros((2, wav.shape[-1]), dtype=torch.float32)},
                device_used="mlx-gpu",
                fell_back_to_cpu=False,
                elapsed_seconds=0.01,
                backend_used="mlx",
                dtype_used="float16",
            )

    monkeypatch.setenv(MLX_HF_REPO_ENV, "jake/DeFormer-MLX")
    with (
        mock.patch("deformer_stems.cli.mlx_direct_needs_download", return_value=True),
        mock.patch(
            "deformer_stems.cli.resolve_mlx_direct_checkpoint", return_value=direct
        ) as mock_direct,
        mock.patch(
            "deformer_stems.cli.resolve_checkpoint",
            side_effect=AssertionError("should not resolve .pt when direct MLX is used"),
        ),
        mock.patch("deformer_stems.cli.ManagedSeparator", _FakeSep),
    ):
        rc = main(
            [
                str(src),
                "--model",
                "s",
                "--backend",
                "mlx",
                "--dtype",
                "fp16",
                "--json-progress",
                "--stems",
                "drums",
            ]
        )

    assert rc == 0
    mock_direct.assert_called_once()
    assert seen["checkpoint_path"] == weights
    assert seen["mlx_config_path"] == config
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    stages = [ev["stage"] for ev in events if ev["event"] == "stage"]
    assert stages[:2] == ["downloading", "loading"]
    assert "jake/DeFormer-MLX" in next(
        ev["message"] for ev in events if ev.get("stage") == "downloading"
    )


def test_cli_fp32_falls_back_to_facebook_deformer_pt(tmp_path, monkeypatch):
    import torch

    from deformer_stems.cli import main
    from deformer_stems.separator import SeparationResult

    src = tmp_path / "demo.wav"
    import wave

    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00\x00\x00" * 64)

    seen: dict[str, object] = {}

    class _FakeSep:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def separate(self, wav, sr, stems=None, progress_callback=None):
            return SeparationResult(
                stems={"drums": torch.zeros((2, wav.shape[-1]), dtype=torch.float32)},
                device_used="mlx-gpu",
                fell_back_to_cpu=False,
                elapsed_seconds=0.01,
                backend_used="mlx",
                dtype_used="float32",
            )

    monkeypatch.setenv(MLX_HF_REPO_ENV, "jake/DeFormer-MLX")
    pt_path = tmp_path / "deformer_s.pt"
    with (
        mock.patch(
            "deformer_stems.cli.resolve_mlx_direct_checkpoint",
            side_effect=AssertionError("fp32 must not use direct fp16 HF bundle"),
        ),
        mock.patch("deformer_stems.cli.checkpoint_needs_download", return_value=False),
        mock.patch("deformer_stems.cli.resolve_checkpoint", return_value=pt_path) as mock_pt,
        mock.patch("deformer_stems.cli.ManagedSeparator", _FakeSep),
    ):
        rc = main(
            [
                str(src),
                "--model",
                "s",
                "--backend",
                "mlx",
                "--dtype",
                "fp32",
                "--stems",
                "drums",
            ]
        )

    assert rc == 0
    mock_pt.assert_called_once_with(model="s", ckpt=None)
    assert seen["checkpoint_path"] == pt_path
    assert "mlx_config_path" not in seen


def test_export_script_tiny_checksum_and_tamper_verification(tmp_path):
    export_hf_mlx = _load_export_script()
    (tmp_path / "LICENSE").write_text("Attribution-NonCommercial 4.0 International\n")
    export_hf_mlx.write_checksums(tmp_path)
    lines = (tmp_path / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    assert lines == [f"{export_hf_mlx.sha256_file(tmp_path / 'LICENSE')}  LICENSE"]

    # Tampering with a file is detected by checksum comparison.
    (tmp_path / "LICENSE").write_text("tampered\n")
    assert export_hf_mlx.sha256_file(tmp_path / "LICENSE") != lines[0].split("  ", 1)[0]


def test_prefetch_mlx_models_downloads_bundle_with_progress_and_reuses_cache(tmp_path):
    calls: list[tuple[str, str]] = []
    events: list[tuple[str, str, int, int | None, int, int]] = []

    def fake_downloader(url: str, dest: Path, cb):
        calls.append((url, dest.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        cb(40, 100)
        cb(100, 100)
        dest.write_bytes(b"x" * 100)
        return dest

    result = prefetch_mlx_models(
        ["s", "m"],
        repo="jake/DeFormer-MLX",
        cache_dir=tmp_path,
        progress_callback=lambda *args: events.append(args),
        downloader=fake_downloader,
    )
    assert set(result) == {"s", "m"}
    assert result["s"].weights_path.name == "deformer_s_fp16.safetensors"
    assert result["m"].config_path.name == "deformer_m.config.json"
    assert all(f.weights_path.is_file() and f.config_path.is_file() for f in result.values())
    assert [name for _, name in calls] == [
        "deformer_s_fp16.safetensors",
        "deformer_s.config.json",
        "deformer_m_fp16.safetensors",
        "deformer_m.config.json",
    ]
    assert calls[0][0] == "https://huggingface.co/jake/DeFormer-MLX/resolve/main/deformer_s_fp16.safetensors"
    assert events[0] == ("s", "deformer_s_fp16.safetensors", 40, 100, 1, 4)
    assert events[1] == ("s", "deformer_s_fp16.safetensors", 100, 100, 1, 4)
    assert events[-1] == ("m", "deformer_m.config.json", 100, 100, 4, 4)

    # Second run hits the cache and never touches the network.
    cached_events: list[tuple[str, str, int, int | None, int, int]] = []

    def fail_downloader(url: str, dest: Path, cb):
        raise AssertionError(f"cache hit must not download: {url}")

    again = prefetch_mlx_models(
        ["s", "m"],
        repo="jake/DeFormer-MLX",
        cache_dir=tmp_path,
        progress_callback=lambda *args: cached_events.append(args),
        downloader=fail_downloader,
    )
    assert set(again) == {"s", "m"}
    assert cached_events == [
        ("s", "deformer_s_fp16.safetensors", 100, 100, 1, 4),
        ("s", "deformer_s.config.json", 100, 100, 2, 4),
        ("m", "deformer_m_fp16.safetensors", 100, 100, 3, 4),
        ("m", "deformer_m.config.json", 100, 100, 4, 4),
    ]


def test_prefetch_mlx_models_validates_presets(tmp_path):
    with pytest.raises(ValueError, match="Unknown MLX download preset"):
        prefetch_mlx_models(["paper"], repo="jake/DeFormer-MLX", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="At least one model"):
        prefetch_mlx_models([], repo="jake/DeFormer-MLX", cache_dir=tmp_path)
