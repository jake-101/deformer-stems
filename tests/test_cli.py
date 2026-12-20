"""Tests for CLI parsing, output path resolution, and mocked end-to-end CLI flow."""

from __future__ import annotations

import json
import math
import signal
from pathlib import Path
from unittest import mock

import pytest
import torch

from deformer_stems.audio import write_audio


@pytest.fixture(autouse=True)
def _isolate_default_mlx_hf_repo(monkeypatch):
    """Existing CLI tests mock the .pt flow; disable the built-in HF default here."""
    monkeypatch.setattr("deformer_stems.checkpoints.DEFAULT_MLX_HF_REPO", None)
    monkeypatch.delenv("DEFORMER_MLX_HF_REPO", raising=False)
from deformer_stems.cli import (
    CancelledError,
    JsonProgressEmitter,
    _raise_cancelled,
    main,
    parse_args,
    parse_stems_arg,
    resolve_output_dir,
)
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
    assert args.json_progress is False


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
            "--json-progress",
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
    assert args.json_progress is True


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


def _write_tiny_wav(path: Path) -> None:
    write_audio(path, torch.full((2, 4410), 0.25, dtype=torch.float32), 44100, fmt="wav")


class _FakeJsonSeparator:
    """Stands in for ManagedSeparator and drives stage + progress callbacks."""

    def __init__(
        self,
        checkpoint_path,
        requested_device="auto",
        requested_backend="auto",
        dtype="auto",
        overlap=0.5,
        batch_size=1,
        verbose=True,
        stage_callback=None,
    ):
        self.checkpoint_path = checkpoint_path
        self.verbose = verbose
        self.stage_callback = stage_callback
        if stage_callback is not None:
            stage_callback("loading", "Loading cached MLX weights...")

    def separate(self, wav, sample_rate, stems=None, progress_callback=None):
        assert progress_callback is not None
        progress_callback(1, 2)
        progress_callback(2, 2)
        return SeparationResult(
            stems={
                "drums": torch.full((2, 4410), 0.2, dtype=torch.float32),
                "sitar": torch.zeros((2, 4410), dtype=torch.float32),
            },
            device_used="mlx-gpu",
            fell_back_to_cpu=False,
            elapsed_seconds=0.42,
            backend_used="mlx",
            dtype_used="float16",
        )


def test_cli_json_progress_emits_ordered_ndjson_events(tmp_path, capsys):
    src = tmp_path / "demo.wav"
    _write_tiny_wav(src)

    with (
        mock.patch("deformer_stems.cli.checkpoint_needs_download", return_value=True),
        mock.patch("deformer_stems.cli.resolve_checkpoint", return_value=tmp_path / "deformer_s.pt"),
        mock.patch("deformer_stems.cli.ManagedSeparator", _FakeJsonSeparator),
    ):
        rc = main(
            [
                str(src),
                "--model",
                "s",
                "--stems",
                "drums,sitar",
                "--format",
                "flac",
                "--overlap",
                "0.25",
                "--skip-silent",
                "--silence-db",
                "-55",
                "--json-progress",
            ]
        )

    assert rc == 0
    out = capsys.readouterr().out
    assert "Infinity" not in out and "NaN" not in out
    events = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert all(isinstance(ev, dict) and "event" in ev for ev in events)

    stages = [ev["stage"] for ev in events if ev["event"] == "stage"]
    assert stages == ["downloading", "loading", "decoding", "separating", "writing"]
    for ev in events:
        if ev["event"] == "stage":
            assert isinstance(ev["message"], str) and ev["message"]

    progress = [ev for ev in events if ev["event"] == "progress"]
    assert [(ev["window"], ev["total_windows"]) for ev in progress] == [(1, 2), (2, 2)]
    assert all(ev["elapsed_s"] >= 0 and math.isfinite(ev["elapsed_s"]) for ev in progress)

    stems = [ev for ev in events if ev["event"] == "stem"]
    drums, sitar = stems
    out_dir = tmp_path / "demo - stems"
    assert drums["name"] == "drums"
    assert drums["skipped"] is False
    assert drums["path"] == str(out_dir / "drums.flac")
    assert drums["rms_db"] == pytest.approx(20 * math.log10(0.2), abs=0.01)
    assert drums["peak_db"] == pytest.approx(20 * math.log10(0.2), abs=0.01)
    assert sitar["name"] == "sitar"
    assert sitar["skipped"] is True
    assert sitar["path"] is None
    assert sitar["rms_db"] is None and sitar["peak_db"] is None
    assert (out_dir / "drums.flac").is_file()
    assert not (out_dir / "sitar.flac").exists()

    done = events[-1]
    assert done["event"] == "done"
    assert done["out_dir"] == str(out_dir)
    assert done["written"] == 1
    assert done["skipped"] == 1
    assert done["elapsed_s"] >= 0



def test_cli_json_progress_reports_stage_callback_from_managed_separator(tmp_path, capsys):
    """The fake above exposes stage_callback; verify the CLI passes one in JSON mode."""
    src = tmp_path / "demo.wav"
    _write_tiny_wav(src)
    seen = {}

    class _Capturing(_FakeJsonSeparator):
        def __init__(self, *args, **kwargs):
            seen["stage_callback"] = kwargs.get("stage_callback")
            seen["verbose"] = kwargs.get("verbose")
            super().__init__(*args, **kwargs)

    with (
        mock.patch("deformer_stems.cli.checkpoint_needs_download", return_value=False),
        mock.patch("deformer_stems.cli.resolve_checkpoint", return_value=tmp_path / "deformer_m.pt"),
        mock.patch("deformer_stems.cli.ManagedSeparator", _Capturing),
    ):
        rc = main([str(src), "--stems", "drums,sitar", "--json-progress"])

    assert rc == 0
    assert callable(seen["stage_callback"])
    assert seen["verbose"] is False
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    stages = [ev["stage"] for ev in events if ev["event"] == "stage"]
    assert "downloading" not in stages
    assert stages == ["loading", "decoding", "separating", "writing"]


def test_cli_json_progress_error_event(tmp_path, capsys):
    src = tmp_path / "demo.wav"
    _write_tiny_wav(src)

    def boom(*_args, **_kwargs):
        raise RuntimeError("model load exploded")

    with (
        mock.patch("deformer_stems.cli.checkpoint_needs_download", return_value=False),
        mock.patch("deformer_stems.cli.resolve_checkpoint", return_value=tmp_path / "deformer_m.pt"),
        mock.patch("deformer_stems.cli.ManagedSeparator", side_effect=boom),
    ):
        rc = main([str(src), "--json-progress"])

    assert rc == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events == [{"event": "error", "message": "model load exploded"}]


def test_cli_json_progress_missing_input_emits_error_only(tmp_path, capsys):
    missing = tmp_path / "missing.mp3"
    rc = main([str(missing), "--json-progress"])
    assert rc == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events == [{"event": "error", "message": f"input file not found: {missing}"}]


def test_cli_json_progress_cancelled_separation(tmp_path, capsys):
    src = tmp_path / "demo.wav"
    _write_tiny_wav(src)

    class _CancellingSeparator(_FakeJsonSeparator):
        def separate(self, wav, sample_rate, stems=None, progress_callback=None):
            raise CancelledError("Received signal 15")

    with (
        mock.patch("deformer_stems.cli.checkpoint_needs_download", return_value=False),
        mock.patch("deformer_stems.cli.resolve_checkpoint", return_value=tmp_path / "deformer_m.pt"),
        mock.patch("deformer_stems.cli.ManagedSeparator", _CancellingSeparator),
    ):
        rc = main([str(src), "--json-progress"])

    assert rc == 130
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-1] == {"event": "error", "message": "Cancelled"}


def test_signal_handler_raises_cancelled_error():
    with pytest.raises(CancelledError):
        _raise_cancelled(signal.SIGTERM, None)


def test_json_progress_emitter_flushes_each_line():
    class _Recorder:
        def __init__(self):
            self.chunks = []
            self.flushes = 0

        def write(self, chunk):
            self.chunks.append(chunk)

        def flush(self):
            self.flushes += 1

    rec = _Recorder()
    emitter = JsonProgressEmitter(stream=rec)
    emitter.stage("loading", "Loading")
    emitter.progress(3, 10)
    emitter.done(Path("/tmp/out"), 12.5, 9, 3)
    assert rec.flushes == 3
    assert all(chunk.endswith("\n") for chunk in rec.chunks)
    parsed = [json.loads(chunk) for chunk in rec.chunks]
    assert parsed[0] == {"event": "stage", "stage": "loading", "message": "Loading"}
    assert parsed[1]["event"] == "progress" and parsed[1]["window"] == 3
    assert parsed[2] == {
        "event": "done",
        "out_dir": "/tmp/out",
        "elapsed_s": 12.5,
        "written": 9,
        "skipped": 3,
    }


def test_cli_json_progress_handles_sigterm_in_subprocess(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    src = tmp_path / "demo.wav"
    _write_tiny_wav(src)
    script = r'''
import sys, time
from pathlib import Path
from unittest import mock
from deformer_stems.separator import SeparationResult
import deformer_stems.cli as cli

class SlowSeparator:
    def __init__(self, *args, **kwargs):
        cb = kwargs.get("stage_callback")
        if cb is not None:
            cb("loading", "Loading cached MLX weights...")

    def separate(self, wav, sample_rate, stems=None, progress_callback=None):
        for i in range(1, 100):
            time.sleep(0.05)
            if progress_callback is not None:
                progress_callback(i, 99)
        return SeparationResult(stems={}, device_used="cpu", fell_back_to_cpu=False, elapsed_seconds=0.0)

with (
    mock.patch("deformer_stems.checkpoints.DEFAULT_MLX_HF_REPO", None),
    mock.patch("deformer_stems.cli.checkpoint_needs_download", return_value=False),
    mock.patch("deformer_stems.cli.resolve_checkpoint", return_value=Path("fake.pt")),
    mock.patch("deformer_stems.cli.ManagedSeparator", SlowSeparator),
):
    sys.exit(cli.main([sys.argv[1], "--json-progress", "--stems", "drums"]))
'''
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(src)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    lines: list[str] = []
    try:
        deadline = time.time() + 15
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if json.loads(line).get("event") == "progress":
                break
        assert any(json.loads(l)["event"] == "progress" for l in lines if l.strip())
        proc.send_signal(signal.SIGTERM)
        rest, stderr = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    lines.extend(rest.splitlines(keepends=True))
    events = [json.loads(l) for l in lines if l.strip()]
    assert proc.returncode == 130, (proc.returncode, stderr)
    assert events[0] == {
        "event": "stage",
        "stage": "loading",
        "message": "Loading cached MLX weights...",
    }
    assert events[-1] == {"event": "error", "message": "Cancelled"}
    progress = [e for e in events if e["event"] == "progress"]
    assert progress and all(e["total_windows"] == 99 for e in progress)
    # No partial `stem`/`done` events after cancellation.
    assert not any(e["event"] in ("stem", "done") for e in events)


def test_parse_args_download_only_models():
    args = parse_args(
        [
            "--download-only",
            "--models",
            "s,m",
            "--mlx-hf-repo",
            "jake/DeFormer-MLX",
            "--json-progress",
        ]
    )
    assert args.download_only is True
    assert args.download_model_list == ["s", "m"]
    assert args.inputs == []
    assert args.json_progress is True
    assert args.mlx_hf_repo == "jake/DeFormer-MLX"

    single = parse_args(["--download-only", "--model", "s"])
    assert single.download_model_list == ["s"]

    default_model = parse_args(["--download-only"])
    assert default_model.download_model_list == ["m"]

    for bad_argv in (
        ["--download-only", "--model", "paper"],
        ["--download-only", "--models", "s,paper"],
        ["--models", "s", "song.wav"],
        [],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad_argv)


def test_cli_download_only_json_progress_bytes_and_percent(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEFORMER_STEMS_CACHE_DIR", str(tmp_path))
    downloads: list[tuple[str, Path]] = []

    def fake_download(url, dest, progress_callback=None, chunk_size=1024):
        downloads.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        progress_callback(400, 1000)
        progress_callback(1000, 1000)
        dest.write_bytes(b"x" * 1000)
        return dest

    monkeypatch.setattr("deformer_stems.checkpoints.download_file_atomic", fake_download)
    rc = main(
        [
            "--download-only",
            "--models",
            "s,m",
            "--json-progress",
            "--mlx-hf-repo",
            "jake/DeFormer-MLX",
        ]
    )
    assert rc == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert events[0] == {
        "event": "stage",
        "stage": "downloading",
        "message": "Downloading DeFormer-S + DeFormer-M MLX weights from jake/DeFormer-MLX...",
    }
    download_events = [ev for ev in events if ev["event"] == "download"]
    assert len(download_events) == 8
    assert download_events[0] == {
        "event": "download",
        "model": "s",
        "filename": "deformer_s_fp16.safetensors",
        "bytes_downloaded": 400,
        "bytes_total": 1000,
        "percent": 40.0,
        "file_index": 1,
        "file_count": 4,
    }
    assert download_events[1]["percent"] == 100.0
    assert download_events[-1]["model"] == "m"
    assert download_events[-1]["filename"] == "deformer_m.config.json"
    assert download_events[-1]["file_index"] == 4
    assert download_events[-1]["file_count"] == 4
    assert events[-1]["event"] == "done"
    assert len(downloads) == 4
    cache = tmp_path / "mlx"
    assert (cache / "deformer_s_fp16.safetensors").is_file()
    assert (cache / "deformer_s.config.json").is_file()
    assert (cache / "deformer_m_fp16.safetensors").is_file()
    assert (cache / "deformer_m.config.json").is_file()


def test_cli_download_only_error_event(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEFORMER_STEMS_CACHE_DIR", str(tmp_path))

    def boom(url, dest, progress_callback=None, chunk_size=1024):
        raise OSError("network unreachable")

    monkeypatch.setattr("deformer_stems.checkpoints.download_file_atomic", boom)
    rc = main(
        [
            "--download-only",
            "--model",
            "s",
            "--mlx-hf-repo",
            "jasperketon3/DeFormer-MLX",
            "--json-progress",
        ]
    )
    assert rc == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert events[0]["event"] == "stage"
    assert events[-1]["event"] == "error"
    assert "deformer_s_fp16.safetensors" in events[-1]["message"]
