"""Command-line interface for `deformer-stems`."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from .audio import StemStats, compute_level_stats, format_summary_table, read_audio, write_audio
from .checkpoints import (
    DEFAULT_MODEL,
    MLX_HF_DIRECT_PRESETS,
    MODEL_PRESETS,
    checkpoint_needs_download,
    get_cache_dir,
    get_mlx_hf_repo,
    mlx_direct_applies,
    mlx_direct_needs_download,
    prefetch_mlx_models,
    resolve_checkpoint,
    resolve_mlx_direct_checkpoint,
)
from .separator import VALID_BACKENDS, VALID_DEVICES, VALID_DTYPES, VALID_STEMS, ManagedSeparator


def parse_stems_arg(raw: str | None) -> list[str]:
    """Parse and validate a comma-separated `--stems` string."""
    if raw is None:
        return list(VALID_STEMS)
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("--stems must specify at least one valid stem name")
    invalid = [n for n in names if n not in VALID_STEMS]
    if invalid:
        raise ValueError(
            f"Unknown stem(s): {', '.join(invalid)}. Valid stems: {', '.join(VALID_STEMS)}"
        )
    # Preserve user order while deduplicating.
    deduped: list[str] = []
    for name in names:
        if name not in deduped:
            deduped.append(name)
    return deduped


def resolve_output_dir(input_path: Path, out: Path | None, multi_input: bool) -> Path:
    """Compute the output directory for a given input track.

    Rules:
    - Single input, no `-o/--out`: `<input_parent>/<input_stem> - stems`
    - Single input, with `-o/--out`: `<out>`
    - Multiple inputs, no `-o/--out`: `<input_parent>/<input_stem> - stems`
    - Multiple inputs, with `-o/--out`: `<out>/<input_stem>`
    """
    if out is None:
        return input_path.parent / f"{input_path.stem} - stems"
    if multi_input:
        return out / input_path.stem
    return out


def build_parser() -> argparse.ArgumentParser:
    """Build the `deformer-stems` argument parser."""
    parser = argparse.ArgumentParser(
        prog="deformer-stems",
        description=(
            "Separate music into up to 12 instrument stems locally using Meta FAIR's DeFormer."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="One or more input audio files (.mp3, .wav, .flac, .m4a, .aiff, .ogg, ...).",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help=(
            "Output directory. When omitted, defaults to '<input_parent>/<input_stem> - stems'. "
            "When provided with a single input, writes directly into '<out>'; with multiple inputs, "
            "writes into '<out>/<input_stem>'."
        ),
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_PRESETS.keys()),
        default=DEFAULT_MODEL,
        help="Model checkpoint preset (ignored if --ckpt is provided).",
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        help="Explicit checkpoint local path or HTTP(S) URL (overrides --model).",
    )
    parser.add_argument(
        "--mlx-hf-repo",
        default=None,
        help=(
            "Hugging Face repo with pre-converted MLX fp16 weights "
            "(default: jasperketon3/DeFormer-MLX). Overrides DEFORMER_MLX_HF_REPO; "
            "default is DEFAULT_MLX_HF_REPO in checkpoints.py."
        ),
    )
    parser.add_argument(
        "--stems",
        default=None,
        help=f"Comma-separated subset of stems to output. Choices: {','.join(VALID_STEMS)}.",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["wav", "flac", "mp3"],
        default="wav",
        help="Output audio format.",
    )
    parser.add_argument(
        "--backend",
        choices=list(VALID_BACKENDS),
        default="auto",
        help="Inference backend: 'auto' prefers MLX on Apple Silicon, falling back to PyTorch.",
    )
    parser.add_argument(
        "--dtype",
        choices=list(VALID_DTYPES),
        default="auto",
        help="Compute dtype for MLX ('auto' selects the fastest accurate dtype).",
    )
    parser.add_argument(
        "--device",
        choices=list(VALID_DEVICES),
        default="auto",
        help="Compute device: 'auto' prefers MLX/MPS on Apple Silicon and falls back to CPU on error.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Window overlap fraction in [0.0, 1.0). Lower values run faster.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of 4-second windows processed per forward pass.",
    )
    parser.add_argument(
        "--skip-silent",
        action="store_true",
        default=False,
        help="Skip writing stems whose RMS level is below --silence-db.",
    )
    parser.add_argument(
        "--silence-db",
        type=float,
        default=-60.0,
        help="RMS dBFS threshold used with --skip-silent.",
    )
    parser.add_argument(
        "--json-progress",
        action="store_true",
        default=False,
        help=(
            "Emit newline-delimited JSON progress events on stdout "
            "(stage, progress, download, stem, done, error) for GUI clients."
        ),
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        default=False,
        help=(
            "Download pre-converted MLX fp16 weights for --model / --models from "
            "Hugging Face into the cache, then exit (no audio input required)."
        ),
    )
    parser.add_argument(
        "--models",
        default=None,
        help=(
            "Comma-separated MLX presets to download with --download-only "
            "(e.g. 's', 'm', or 's,m' for both). Overrides --model."
        ),
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (0.0 <= args.overlap < 1.0):
        parser.error(f"--overlap must be in [0.0, 1.0), got {args.overlap}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.models is not None and not args.download_only:
        parser.error("--models requires --download-only")
    args.download_model_list = []
    if args.download_only:
        raw_models = args.models if args.models is not None else args.model
        requested: list[str] = []
        for part in str(raw_models).split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name not in MLX_HF_DIRECT_PRESETS:
                parser.error(
                    f"--download-only only supports MLX presets "
                    f"{', '.join(MLX_HF_DIRECT_PRESETS)}; got {name!r}"
                )
            if name not in requested:
                requested.append(name)
        if not requested:
            parser.error("--download-only requires at least one model preset (s or m)")
        args.download_model_list = requested
    elif not args.inputs:
        parser.error("the following arguments are required: inputs")
    try:
        args.stem_list = parse_stems_arg(args.stems)
    except ValueError as exc:
        parser.error(str(exc))
    return args


class CancelledError(KeyboardInterrupt):
    """Raised when the CLI receives SIGTERM or SIGINT during JSON progress mode."""


def _raise_cancelled(signum: int, _frame: Any) -> None:
    raise CancelledError(f"Received signal {signum}")


def _finite_or_none(value: float, digits: int = 3) -> float | None:
    """Round a float for JSON output, mapping NaN/Inf to null (strict JSON)."""
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


class JsonProgressEmitter:
    """Writes newline-delimited JSON events to a dedicated stream and flushes each line."""

    def __init__(self, stream: Any | None = None) -> None:
        self._stream = stream if stream is not None else sys.stdout
        self._separating_started: float | None = None

    def emit(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        self._stream.write(line + "\n")
        self._stream.flush()

    def stage(self, stage: str, message: str) -> None:
        self.emit({"event": "stage", "stage": stage, "message": message})

    def begin_separating(self) -> None:
        self._separating_started = time.perf_counter()

    def elapsed_since_separating(self) -> float:
        if self._separating_started is None:
            return 0.0
        return time.perf_counter() - self._separating_started

    def progress(self, window: int, total_windows: int) -> None:
        self.emit(
            {
                "event": "progress",
                "window": int(window),
                "total_windows": int(total_windows),
                "elapsed_s": _finite_or_none(self.elapsed_since_separating()),
            }
        )

    def download(
        self,
        model: str,
        filename: str,
        bytes_downloaded: int,
        bytes_total: int | None,
        percent: float | None,
        file_index: int,
        file_count: int,
    ) -> None:
        self.emit(
            {
                "event": "download",
                "model": model,
                "filename": filename,
                "bytes_downloaded": int(bytes_downloaded),
                "bytes_total": int(bytes_total) if bytes_total is not None else None,
                "percent": _finite_or_none(percent, 2) if percent is not None else None,
                "file_index": int(file_index),
                "file_count": int(file_count),
            }
        )

    def stem(
        self,
        name: str,
        path: Path | None,
        rms_db: float,
        peak_db: float,
        skipped: bool,
    ) -> None:
        self.emit(
            {
                "event": "stem",
                "name": name,
                "path": str(path) if path is not None else None,
                "rms_db": _finite_or_none(rms_db, 2),
                "peak_db": _finite_or_none(peak_db, 2),
                "skipped": bool(skipped),
            }
        )

    def done(self, out_dir: Path, elapsed_s: float, written: int, skipped: int) -> None:
        self.emit(
            {
                "event": "done",
                "out_dir": str(out_dir),
                "elapsed_s": _finite_or_none(elapsed_s),
                "written": int(written),
                "skipped": int(skipped),
            }
        )

    def error(self, message: str) -> None:
        self.emit({"event": "error", "message": str(message)})


def _run_download(args: argparse.Namespace, emitter: JsonProgressEmitter | None = None) -> None:
    """Download selected MLX model bundles from Hugging Face into the cache."""
    models: list[str] = list(getattr(args, "download_model_list", []) or [])
    repo = get_mlx_hf_repo(getattr(args, "mlx_hf_repo", None))
    repo_label = repo or "Hugging Face"
    cache_mlx = get_cache_dir() / "mlx"
    labels = " + ".join(f"DeFormer-{m.upper()}" for m in models)
    started = time.perf_counter()

    if emitter is not None:
        emitter.stage(
            "downloading",
            f"Downloading {labels} MLX weights from {repo_label}...",
        )
        last_pct: dict[str, int] = {}

        def _cb(model: str, filename: str, downloaded: int, total: int | None, idx: int, count: int) -> None:
            pct = (downloaded * 100.0 / total) if total else None
            emitter.download(model, filename, downloaded, total, pct, idx, count)

    else:
        print(f"Downloading {labels} MLX weights from {repo_label} into {cache_mlx}...")
        last_pct = {}

        def _cb(model: str, filename: str, downloaded: int, total: int | None, idx: int, count: int) -> None:
            pct = int(downloaded * 100.0 / total) if total else None
            if pct is None:
                return
            bucket = pct // 10
            if last_pct.get(filename) != bucket:
                last_pct[filename] = bucket
                print(f"  {filename}: {pct:3d}% ({downloaded / (1024 * 1024):.1f} MiB)", flush=True)

    files = prefetch_mlx_models(
        models,
        repo=repo,
        progress_callback=_cb,
    )
    elapsed = time.perf_counter() - started
    if emitter is not None:
        emitter.done(cache_mlx, elapsed, 0, 0)
    else:
        total_bytes = sum(
            f.weights_path.stat().st_size + f.config_path.stat().st_size
            for f in files.values()
        )
        print(
            f"Downloaded {len(files)} MLX model(s) ({total_bytes / (1024 * 1024):.1f} MiB total) "
            f"to {cache_mlx} in {elapsed:.1f}s."
        )


def _main_download_json(args: argparse.Namespace) -> int:
    """Run --download-only in JSON Lines mode: stdout carries only events."""
    saved_stdout = sys.stdout
    emitter = JsonProgressEmitter(stream=saved_stdout)
    prev_handlers: dict[int, Any] = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev_handlers[sig] = signal.signal(sig, _raise_cancelled)
            except (ValueError, OSError):
                pass
        sys.stdout = sys.stderr
        _run_download(args, emitter)
        return 0
    except KeyboardInterrupt:
        emitter.error("Cancelled")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported as a structured JSON error event
        emitter.error(str(exc) or exc.__class__.__name__)
        return 1
    finally:
        sys.stdout = saved_stdout
        for sig, handler in prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def _uses_direct_mlx(args: argparse.Namespace) -> bool:
    """Return True if this invocation selects Apple MLX as its backend."""
    if args.ckpt is not None or args.backend == "torch":
        return False
    if args.backend == "mlx":
        return True
    if args.device in ("mps", "cpu"):
        return False
    from .separator import mlx_is_available

    return mlx_is_available()


def _run_separation(
    args: argparse.Namespace,
    inputs: list[Path],
    emitter: JsonProgressEmitter | None = None,
) -> None:
    hf_repo = get_mlx_hf_repo(getattr(args, "mlx_hf_repo", None))
    direct_files = None
    direct_attempted = False
    if hf_repo and _uses_direct_mlx(args) and mlx_direct_applies(
        args.model, dtype=args.dtype, ckpt=args.ckpt, repo=hf_repo
    ):
        direct_attempted = True
        if emitter is not None and mlx_direct_needs_download(
            model=args.model, dtype=args.dtype, ckpt=args.ckpt, repo=hf_repo
        ):
            emitter.stage(
                "downloading",
                f"Downloading MLX fp16 weights for DeFormer-{args.model.upper()} from {hf_repo}...",
            )
        direct_files = resolve_mlx_direct_checkpoint(
            model=args.model, dtype=args.dtype, ckpt=args.ckpt, repo=hf_repo
        )
        if direct_files is None and emitter is None:
            sys.stderr.write(
                "[deformer-stems] Direct MLX weights unavailable; falling back to "
                "facebook/DeFormer .pt checkpoint.\n"
            )
            sys.stderr.flush()

    if direct_files is not None:
        ckpt_path = direct_files.weights_path
        mlx_config_path: Path | None = direct_files.config_path
    else:
        if emitter is not None and checkpoint_needs_download(model=args.model, ckpt=args.ckpt):
            emitter.stage("downloading", f"Downloading checkpoint for DeFormer-{args.model.upper()}...")
        ckpt_path = resolve_checkpoint(model=args.model, ckpt=args.ckpt)
        mlx_config_path = None

    sep_kwargs: dict[str, Any] = {
        "checkpoint_path": ckpt_path,
        "requested_device": args.device,
        "requested_backend": args.backend,
        "dtype": args.dtype,
        "overlap": args.overlap,
        "batch_size": args.batch_size,
        "verbose": emitter is None,
        "stage_callback": emitter.stage if emitter is not None else None,
    }
    if mlx_config_path is not None:
        sep_kwargs["mlx_config_path"] = mlx_config_path
    separator = ManagedSeparator(**sep_kwargs)

    multi_input = len(inputs) > 1
    for input_path in inputs:
        out_dir = resolve_output_dir(input_path, args.out, multi_input=multi_input)
        if emitter is not None:
            emitter.stage("decoding", f"Decoding {input_path.name}...")
        wav, sample_rate = read_audio(input_path)
        duration = wav.shape[-1] / sample_rate
        if emitter is not None:
            emitter.begin_separating()
            emitter.stage(
                "separating",
                f"Separating {input_path.name} ({duration:.1f}s at {sample_rate} Hz)...",
            )
            progress_callback = emitter.progress
        else:
            progress_callback = None
            print(
                f"\nSeparating: {input_path} "
                f"({duration:.2f}s, {sample_rate} Hz, {wav.shape[0]} ch) -> {out_dir}"
            )

        result = separator.separate(
            wav, sample_rate, stems=args.stem_list, progress_callback=progress_callback
        )

        if emitter is not None:
            emitter.stage("writing", f"Writing stems to {out_dir}...")
        stats: list[StemStats] = []
        written = 0
        skipped = 0
        for stem_name, stem_wav in result.stems.items():
            rms_db, peak_db = compute_level_stats(stem_wav)
            if args.skip_silent and rms_db < args.silence_db:
                stats.append(
                    StemStats(
                        name=stem_name,
                        rms_db=rms_db,
                        peak_db=peak_db,
                        output_path=None,
                        skipped=True,
                    )
                )
                skipped += 1
                if emitter is not None:
                    emitter.stem(stem_name, None, rms_db, peak_db, True)
                continue

            out_path = out_dir / f"{stem_name}.{args.output_format}"
            write_audio(out_path, stem_wav, sample_rate, fmt=args.output_format)
            stats.append(
                StemStats(
                    name=stem_name,
                    rms_db=rms_db,
                    peak_db=peak_db,
                    output_path=out_path,
                    skipped=False,
                )
            )
            written += 1
            if emitter is not None:
                emitter.stem(stem_name, out_path, rms_db, peak_db, False)

        if emitter is not None:
            emitter.done(out_dir, emitter.elapsed_since_separating(), written, skipped)
        else:
            print(
                f"Done in {result.elapsed_seconds:.2f}s "
                f"(backend={result.backend_used}, device={result.device_used}, dtype={result.dtype_used}"
                f"{', fallback from mps' if result.fell_back_to_cpu else ''}):"
            )
            print(format_summary_table(stats))


def _main_json(
    args: argparse.Namespace,
    inputs: list[Path],
    missing: list[Path],
) -> int:
    """Run in JSON Lines mode: stdout carries only events, everything else moves to stderr."""
    saved_stdout = sys.stdout
    emitter = JsonProgressEmitter(stream=saved_stdout)
    prev_handlers: dict[int, Any] = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev_handlers[sig] = signal.signal(sig, _raise_cancelled)
            except (ValueError, OSError):
                pass
        # Keep stdout pure JSONL even if a dependency prints diagnostics.
        sys.stdout = sys.stderr
        if missing:
            for path in missing:
                emitter.error(f"input file not found: {path}")
            return 1
        _run_separation(args, inputs, emitter)
        return 0
    except KeyboardInterrupt:
        emitter.error("Cancelled")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported as a structured JSON error event
        emitter.error(str(exc) or exc.__class__.__name__)
        return 1
    finally:
        sys.stdout = saved_stdout
        for sig, handler in prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)

    if args.download_only:
        if args.json_progress:
            return _main_download_json(args)
        try:
            _run_download(args, None)
            return 0
        except KeyboardInterrupt:
            sys.stderr.write("Download cancelled.\n")
            return 130
        except Exception as exc:  # noqa: BLE001 - concise CLI error
            sys.stderr.write(f"Error: {exc}\n")
            return 1

    # Validate input paths up front before downloading/loading a large checkpoint.
    inputs = [p.expanduser() for p in args.inputs]
    missing = [p for p in inputs if not p.is_file()]
    if args.json_progress:
        return _main_json(args, inputs, missing)

    if missing:
        for path in missing:
            sys.stderr.write(f"Error: input file not found: {path}\n")
        return 1

    _run_separation(args, inputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
