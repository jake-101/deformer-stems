"""Unit tests for device selection and automatic MPS -> CPU fallback (no GPU ops)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from deformer_stems.separator import (
    ManagedSeparator,
    select_backend,
    select_device,
    validate_finite_stems,
)


def test_select_backend_modes():
    with mock.patch("deformer_stems.separator.mlx_is_available", return_value=True):
        assert select_backend("auto", "auto") == "mlx"
        assert select_backend("auto", "cpu") == "torch"
        assert select_backend("auto", "mps") == "torch"
        assert select_backend("mlx", "cpu") == "mlx"
        assert select_backend("torch", "auto") == "torch"

    with mock.patch("deformer_stems.separator.mlx_is_available", return_value=False):
        assert select_backend("auto", "auto") == "torch"


def test_select_device_modes():
    with mock.patch("deformer_stems.separator.mps_is_available", return_value=True):
        assert select_device("auto") == "mps"
        assert select_device("mps") == "mps"
        assert select_device("cpu") == "cpu"

    with mock.patch("deformer_stems.separator.mps_is_available", return_value=False):
        assert select_device("auto") == "cpu"
        assert select_device("cpu") == "cpu"
        with pytest.raises(RuntimeError, match="MPS device requested"):
            select_device("mps")


def test_validate_finite_stems():
    validate_finite_stems({"drums": torch.zeros(2, 10), "bass": torch.ones(2, 10)})

    with pytest.raises(ValueError, match="vocals"):
        validate_finite_stems(
            {
                "drums": torch.zeros(2, 10),
                "vocals": torch.tensor([[0.0, float("nan")], [0.0, 0.0]]),
            }
        )


def test_managed_separator_falls_back_to_cpu_on_non_finite_mps(tmp_path):
    ckpt = tmp_path / "deformer_m.pt"
    ckpt.write_bytes(b"stub")

    class _FakeModel:
        def __init__(self, device: str):
            self.device = device
            self.cfg = SimpleNamespace(sources=["drums"], sample_rate=44100, segment_samples=16)

        def eval(self):
            return self

        def to(self, device: str):
            self.device = device
            return self

    class _FakeProgressSeparator:
        def __init__(self, model, overlap=0.5, batch_size=1, progress_callback=None):
            self.model = model

        def separate(self, wav, sr, stems=None):
            if self.model.device == "mps":
                return {"drums": torch.full_like(wav, float("nan"))}
            return {"drums": torch.zeros_like(wav)}

    with (
        mock.patch("deformer_stems.separator.mps_is_available", return_value=True),
        mock.patch("deformer_stems.separator.load_model", side_effect=lambda p, device: _FakeModel(device)),
        mock.patch("deformer_stems.separator.ProgressSeparator", _FakeProgressSeparator),
    ):
        managed = ManagedSeparator(ckpt, requested_device="auto", requested_backend="torch", verbose=False)
        assert managed.device_used == "mps"

        res = managed.separate(torch.zeros(2, 16), 44100, stems=["drums"])
        assert res.device_used == "cpu"
        assert res.fell_back_to_cpu is True
        assert torch.isfinite(res.stems["drums"]).all()


def test_managed_separator_forwards_stage_and_progress_callbacks(tmp_path):
    ckpt = tmp_path / "deformer_m.pt"
    ckpt.write_bytes(b"stub")
    stages: list[tuple[str, str]] = []
    progress: list[tuple[int, int]] = []

    class _FakeModel:
        def __init__(self, device: str):
            self.device = device
            self.cfg = SimpleNamespace(sources=["drums"], sample_rate=44100, segment_samples=16)

        def eval(self):
            return self

        def to(self, device: str):
            self.device = device
            return self

    class _FakeProgressSeparator:
        def __init__(self, model, overlap=0.5, batch_size=1, progress_callback=None):
            self.progress_callback = progress_callback

        def separate(self, wav, sr, stems=None):
            if self.progress_callback is not None:
                self.progress_callback(4, 8)
            return {"drums": torch.zeros_like(wav)}

    with (
        mock.patch("deformer_stems.separator.mps_is_available", return_value=False),
        mock.patch(
            "deformer_stems.separator.load_model", side_effect=lambda p, device: _FakeModel(device)
        ),
        mock.patch("deformer_stems.separator.ProgressSeparator", _FakeProgressSeparator),
    ):
        managed = ManagedSeparator(
            ckpt,
            requested_device="auto",
            requested_backend="torch",
            verbose=False,
            stage_callback=lambda stage, message: stages.append((stage, message)),
        )
        assert stages and stages[0][0] == "loading"
        res = managed.separate(
            torch.zeros(2, 16),
            44100,
            stems=["drums"],
            progress_callback=lambda done, total: progress.append((done, total)),
        )

    assert progress == [(4, 8)]
    assert res.backend_used == "torch"
