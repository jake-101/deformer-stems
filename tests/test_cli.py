"""Tests for CLI parsing, output path resolution, and mocked end-to-end CLI flow."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
import torch

from deformer_stems.audio import write_audio
from deformer_stems.cli import main, parse_args, parse_stems_arg, resolve_output_dir
from deformer_stems.separator import VALID_STEMS, SeparationResult


def test_parse_args_defaults():
    args = parse_args(["song.mp3"])
    assert args.inputs == [Path("song.mp3")]
    assert args.out is None
    assert args.model == "m"
    assert args.ckpt is None
    assert args.stem_list == list(VALID_STEMS)
    assert args.output_format == "wav"
    assert args.backend == "auto"
    assert args.dtype == "auto"
    assert args.device == "auto"
    assert args.overlap == 0.5
    assert args.batch_size == 1
    assert args.skip_silent is False
    assert args.silence_db == -60.0


def test_parse_args_custom_options():
    args = parse_args(
        [
            "a.mp3",
            "b.flac",
            "-o",
            "out_dir",
            "--model",
            "s",
            "--stems",
            "drums, vocals , drums",
            "--format",
            "mp3",
            "--backend",
            "mlx",
            "--dtype",
            "fp16",
            "--device",
            "cpu",
            "--overlap",
            "0.25",
            "--batch-size",
            "2",
            "--skip-silent",
            "--silence-db",
            "-50",
        ]
    )
    assert args.inputs == [Path("a.mp3"), Path("b.flac")]
    assert args.out == Path("out_dir")
    assert args.model == "s"
    assert args.stem_list == ["drums", "vocals"]
    assert args.output_format == "mp3"
    assert args.backend == "mlx"
    assert args.dtype == "fp16"
    assert args.device == "cpu"
    assert args.overlap == 0.25
    assert args.batch_size == 2
    assert args.skip_silent is True
    assert args.silence_db == -50.0


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["song.mp3", "--overlap", "1.0"],
        ["song.mp3", "--overlap", "-0.1"],
        ["song.mp3", "--batch-size", "0"],
        ["song.mp3", "--stems", "drums,banjo"],
        ["song.mp3", "--model", "xxl"],
        ["song.mp3", "--backend", "onnx"],
        ["song.mp3", "--dtype", "int4"],
    ],
)
def test_parse_args_rejects_invalid_values(bad_argv):
    with pytest.raises(SystemExit):
        parse_args(bad_argv)


def test_parse_stems_arg_errors_on_empty():
    with pytest.raises(ValueError, match="at least one valid stem"):
        parse_stems_arg(" , ")


def test_resolve_output_dir_single_and_multi():
    p = Path("/music/Feeling Jamsheed.mp3")
    assert resolve_output_dir(p, None, multi_input=False) == Path("/music/Feeling Jamsheed - stems")
    assert resolve_output_dir(p, Path("/out"), multi_input=False) == Path("/out")
    assert resolve_output_dir(p, None, multi_input=True) == Path("/music/Feeling Jamsheed - stems")
    assert resolve_output_dir(p, Path("/out"), multi_input=True) == Path("/out/Feeling Jamsheed")


def test_cli_main_missing_input_returns_nonzero(tmp_path, capsys):
    code = main([str(tmp_path / "missing.mp3")])
    assert code == 1
    assert "input file not found" in capsys.readouterr().err


def test_cli_main_writes_stems_and_skips_silent(tmp_path, capsys):
    src = tmp_path / "demo.wav"
    sr = 44100
    wav = torch.full((2, 4410), 0.25, dtype=torch.float32)
    write_audio(src, wav, sr, fmt="wav")

    fake_result = SeparationResult(
        stems={
            "drums": torch.full((2, 4410), 0.2, dtype=torch.float32),
            "sitar": torch.zeros((2, 4410), dtype=torch.float32),
        },
        device_used="cpu",
        fell_back_to_cpu=False,
        elapsed_seconds=0.12,
    )

    fake_sep = mock.MagicMock()
    fake_sep.separate.return_value = fake_result

    with (
        mock.patch("deformer_stems.cli.resolve_checkpoint", return_value=tmp_path / "deformer_m.pt"),
        mock.patch("deformer_stems.cli.ManagedSeparator", return_value=fake_sep),
    ):
        rc = main([str(src), "--stems", "drums,sitar", "--skip-silent", "--silence-db", "-50"])

    assert rc == 0
    out_dir = tmp_path / "demo - stems"
    assert (out_dir / "drums.wav").is_file()
    assert not (out_dir / "sitar.wav").exists()

    stdout = capsys.readouterr().out
    assert "drums" in stdout
    assert "sitar" in stdout
    assert "[skipped - silent]" in stdout
