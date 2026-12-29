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
from .stem_fission_checkpoints import (
    STEM_FISSION_CLI_MODELS,
    STEM_FISSION_MLX_HF_REPO_ENV,
    STEM_FISSION_QUALITIES,
    get_stem_fission_hf_repo,
    get_stem_fission_spec,
    is_stem_fission_model,
    prefetch_stem_fission_models,
    resolve_stem_fission_checkpoint,
    stem_fission_needs_download,
)

DEFORMER_MODEL_PRESETS: tuple[str, ...] = tuple(MODEL_PRESETS.keys())
DEFORMER_MODEL_ALIASES: dict[str, str] = {
    "deformer-s": "s",
    "deformer-m": "m",
}
MODEL_CHOICES: tuple[str, ...] = (
    "s",
    "deformer-s",
    "m",
    "deformer-m",
    "paper",
    "paper_adv",
    *STEM_FISSION_CLI_MODELS,
)


def parse_stems_arg(raw: str | None, valid: Sequence[str] | None = None) -> list[str]:
    """Parse and validate a comma-separated `--stems` string."""
    valid_stems = tuple(valid) if valid is not None else VALID_STEMS
    if raw is None:
        return list(valid_stems)
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("--stems must specify at least one valid stem name")
    invalid = [n for n in names if n not in valid_stems]
    if invalid:
        raise ValueError(
            f"Unknown stem(s): {', '.join(invalid)}. Valid stems: {', '.join(valid_stems)}"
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
            "Separate music into stems locally using Meta FAIR's DeFormer or Stem Fission "
            "on Apple Silicon."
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
        choices=list(MODEL_CHOICES),
        default=DEFAULT_MODEL,
        help=(
            "Model preset: DeFormer 's'/'deformer-s', 'm'/'deformer-m', 'paper', "
            "'paper_adv', or Stem Fission 'fission-small', 'fission-large', "
            "'fission-dereverb' (ignored if --ckpt is provided for DeFormer)."
        ),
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
        "--stem-fission-hf-repo",
        default=None,
        help=(
            "Hugging Face repo with pre-converted Stem Fission MLX weights "
            "(default: jasperketon3/stem-fission-mlx). Overrides "
            f"{STEM_FISSION_MLX_HF_REPO_ENV}."
        ),
    )
    parser.add_argument(
        "--quality",
        choices=list(STEM_FISSION_QUALITIES),
        default=None,
        help=(
            "Stem Fission quality preset (medium, high, highest). Defaults to "
            "medium for fission-small and highest for fission-large / fission-dereverb."
        ),
    )
    parser.add_argument(
        "--save-ir",
        action="store_true",
        default=False,
        help=(
            "For fission-dereverb only: estimate the room/plate convolution impulse "
            "response from the separated (vocals, reverb) stems and write ir.wav."
        ),
    )
    parser.add_argument(
        "--stems",
        default=None,
        help=(
            "Comma-separated subset of stems to output. DeFormer choices: "
            f"{','.join(VALID_STEMS)}; Stem Fission choices depend on --model "
            "(vocals,drums,bass,other or vocals,reverb)."
        ),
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
            "(any combination of s, m, fission-small, fission-large, "
            "fission-dereverb). Overrides --model."
        ),
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args.model = DEFORMER_MODEL_ALIASES.get(args.model, args.model)
    if args.save_ir and args.model != "fission-dereverb":
        parser.error("--save-ir is only supported with --model fission-dereverb")

    if not (0.0 <= args.overlap < 1.0):
        parser.error(f"--overlap must be in [0.0, 1.0), got {args.overlap}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.models is not None and not args.download_only:
        parser.error("--models requires --download-only")
    allowed_download = [*MLX_HF_DIRECT_PRESETS, *STEM_FISSION_CLI_MODELS]
    args.download_model_list = []
    if args.download_only:
        raw_models = args.models if args.models is not None else args.model
        requested: list[str] = []
        for part in str(raw_models).split(","):
            name = part.strip().lower()
            if not name:
                continue
            name = DEFORMER_MODEL_ALIASES.get(name, name)
            if name not in allowed_download:
                parser.error(
                    f"--download-only only supports MLX presets "
                    f"{', '.join(allowed_download)}; got {name!r}"
                )
            if name not in requested:
                requested.append(name)
        if not requested:
            parser.error(
                "--download-only requires at least one model preset "
                f"({', '.join(allowed_download)})"
            )
        args.download_model_list = requested
    elif not args.inputs:
        parser.error("the following arguments are required: inputs")
    try:
        if is_stem_fission_model(args.model):
            spec = get_stem_fission_spec(args.model)
            args.stem_list = parse_stems_arg(args.stems, valid=spec.stems)
        else:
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


def _download_label(model: str) -> str:
    if is_stem_fission_model(model):
        return f"Stem Fission {get_stem_fission_spec(model).upstream_model}"
    return f"DeFormer-{model.upper()}"


def _bundle_total_bytes(bundle: Any) -> int:
    if hasattr(bundle, "all_paths"):
        return sum(Path(p).stat().st_size for p in bundle.all_paths)
    return bundle.weights_path.stat().st_size + bundle.config_path.stat().st_size


def _run_download(args: argparse.Namespace, emitter: JsonProgressEmitter | None = None) -> None:
    """Download selected MLX model bundles from Hugging Face into the cache."""
    models: list[str] = list(getattr(args, "download_model_list", []) or [])
    deformer_models = [m for m in models if m in MLX_HF_DIRECT_PRESETS]
    fission_models = [m for m in models if m in STEM_FISSION_CLI_MODELS]
    deformer_repo = get_mlx_hf_repo(getattr(args, "mlx_hf_repo", None))
    fission_repo = get_stem_fission_hf_repo(getattr(args, "stem_fission_hf_repo", None))
    if deformer_models and fission_models:
        repo_label = " + ".join(x for x in (deformer_repo, fission_repo) if x) or "Hugging Face"
    elif fission_models:
        repo_label = fission_repo or "facebook/stem-fission"
    else:
        repo_label = deformer_repo or "Hugging Face"
    cache_mlx = get_cache_dir() / "mlx"
    labels = " + ".join(_download_label(m) for m in models)
    started = time.perf_counter()

    last_pct: dict[str, int] = {}
    if emitter is not None:
        emitter.stage(
            "downloading",
            f"Downloading {labels} MLX weights from {repo_label}...",
        )

    def _cb(model: str, filename: str, downloaded: int, total: int | None, idx: int, count: int) -> None:
        if emitter is not None:
            pct = (downloaded * 100.0 / total) if total else None
            emitter.download(model, filename, downloaded, total, pct, idx, count)
            return
        pct = int(downloaded * 100.0 / total) if total else None
        if pct is None:
            return
        bucket = pct // 10
        if last_pct.get(filename) != bucket:
            last_pct[filename] = bucket
            print(f"  {filename}: {pct:3d}% ({downloaded / (1024 * 1024):.1f} MiB)", flush=True)

    if emitter is None:
        print(f"Downloading {labels} MLX weights from {repo_label} into {cache_mlx}...")

    total_files = len(deformer_models) * 2 + sum(
        len(get_stem_fission_spec(m).required_filenames) for m in fission_models
    )
    files: dict[str, Any] = {}

    if deformer_models:

        def _deformer_cb(model: str, filename: str, downloaded: int, total: int | None, idx: int, count: int) -> None:
            _cb(model, filename, downloaded, total, idx, total_files or count)

        files.update(
            prefetch_mlx_models(
                deformer_models,
                repo=deformer_repo,
                progress_callback=_deformer_cb,
            )
        )

    if fission_models:
        offset = len(deformer_models) * 2

        def _fission_cb(model: str, filename: str, downloaded: int, total: int | None, idx: int, count: int) -> None:
            _cb(model, filename, downloaded, total, idx + offset, total_files or count)

        files.update(
            prefetch_stem_fission_models(
                fission_models,
                repo=fission_repo,
                progress_callback=_fission_cb,
            )
        )

    elapsed = time.perf_counter() - started
    if emitter is not None:
        emitter.done(cache_mlx, elapsed, 0, 0)
    else:
        total_bytes = sum(_bundle_total_bytes(f) for f in files.values())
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


def _run_stem_fission_separation(
    args: argparse.Namespace,
    inputs: list[Path],
    emitter: JsonProgressEmitter | None = None,
) -> None:
    if args.ckpt is not None:
        raise RuntimeError("--ckpt is only supported for DeFormer models, not Stem Fission")
    if args.backend == "torch":
        raise RuntimeError(
            "Stem Fission is implemented with Apple MLX; use --backend mlx or --backend auto"
        )
    from .stem_fission_mlx import StemFissionMLXSeparator, extract_convolution_ir

    spec = get_stem_fission_spec(args.model)
    repo = get_stem_fission_hf_repo(getattr(args, "stem_fission_hf_repo", None))
    cache_dir = get_cache_dir()
    needs_download = stem_fission_needs_download(args.model, cache_dir=cache_dir)

    if emitter is not None and needs_download:
        emitter.stage(
            "downloading",
            f"Downloading MLX weights for Stem Fission {spec.upstream_model} "
            f"from {repo or 'facebook/stem-fission'}...",
        )

    if needs_download:
        file_count = len(spec.required_filenames)
        file_positions = {
            filename: (i, file_count)
            for i, filename in enumerate(spec.required_filenames, start=1)
        }
        last_pct: dict[str, int] = {}

        def _progress(model: str, filename: str, downloaded: int, total: int | None, idx: int, count: int) -> None:
            if emitter is not None:
                pct = (downloaded * 100.0 / total) if total else None
                emitter.download(model, filename, downloaded, total, pct, idx, count)
                return
            pct_v = int(downloaded * 100.0 / total) if total else None
            if pct_v is None:
                return
            bucket = pct_v // 10
            if last_pct.get(filename) != bucket:
                last_pct[filename] = bucket
                sys.stderr.write(
                    f"  {filename}: {pct_v:3d}% ({downloaded / (1024 * 1024):.1f} MiB)\n"
                )
                sys.stderr.flush()

        # The resolver callback uses the global index within the model files.
        def _resolve_cb(model: str, filename: str, downloaded: int, total: int | None, idx: int, count: int) -> None:
            fixed_idx, fixed_count = file_positions.get(filename, (idx, file_count))
            _progress(model, filename, downloaded, total, fixed_idx, fixed_count)

        resolve_stem_fission_checkpoint(
            args.model,
            repo=repo,
            cache_dir=cache_dir,
            progress_callback=_resolve_cb,
        )

    if emitter is not None:
        emitter.stage(
            "loading",
            f"Loading MLX weights for Stem Fission {spec.upstream_model}...",
        )
    else:
        sys.stderr.write(
            f"[deformer-stems] Loading Stem Fission {spec.upstream_model} MLX weights...\n"
        )
        sys.stderr.flush()

    import mlx.core as mx

    prev_device = mx.default_device()
    try:
        if args.device == "cpu":
            mx.set_default_device(mx.cpu)
            device_used = "mlx-cpu"
        else:
            try:
                mx.set_default_device(mx.gpu)
            except Exception:
                pass
            device_used = "mlx-gpu"
        separator = StemFissionMLXSeparator.from_cache(
            args.model,
            stems=args.stem_list,
            quality=args.quality,
            cache_dir=cache_dir,
            dtype=args.dtype,
        )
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

            requested_stems = list(args.stem_list)
            save_ir = bool(getattr(args, "save_ir", False))
            if save_ir and args.model != "fission-dereverb":
                raise RuntimeError("--save-ir is only supported with --model fission-dereverb")
            separation_stems = list(requested_stems)
            if save_ir:
                for needed in ("vocals", "reverb"):
                    if needed not in separation_stems:
                        separation_stems.append(needed)

            t0 = time.perf_counter()
            result = separator.separate(
                wav,
                sample_rate,
                stems=separation_stems,
                progress_callback=progress_callback,
            )
            elapsed = time.perf_counter() - t0

            ir_wav = None
            if save_ir:
                ir_wav = extract_convolution_ir(
                    result["vocals"],
                    result["reverb"],
                    sample_rate,
                    ir_duration_s=2.5,
                )

            if emitter is not None:
                emitter.stage("writing", f"Writing stems to {out_dir}...")
            stats: list[StemStats] = []
            written = 0
            skipped = 0
            for stem_name in requested_stems:
                stem_wav = result[stem_name]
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

            if ir_wav is not None:
                ir_rms_db, ir_peak_db = compute_level_stats(ir_wav)
                if args.skip_silent and ir_rms_db < args.silence_db:
                    stats.append(
                        StemStats(
                            name="ir",
                            rms_db=ir_rms_db,
                            peak_db=ir_peak_db,
                            output_path=None,
                            skipped=True,
                        )
                    )
                    skipped += 1
                    if emitter is not None:
                        emitter.stem("ir", None, ir_rms_db, ir_peak_db, True)
                else:
                    # Convolution reverb IRs are always written as WAV for DAWs.
                    ir_path = out_dir / "ir.wav"
                    write_audio(ir_path, ir_wav, sample_rate, fmt="wav")
                    stats.append(
                        StemStats(
                            name="ir",
                            rms_db=ir_rms_db,
                            peak_db=ir_peak_db,
                            output_path=ir_path,
                            skipped=False,
                        )
                    )
                    written += 1
                    if emitter is not None:
                        emitter.stem("ir", ir_path, ir_rms_db, ir_peak_db, False)

            if emitter is not None:
                emitter.done(out_dir, emitter.elapsed_since_separating(), written, skipped)
            else:
                print(
                    f"Done in {elapsed:.2f}s "
                    f"(backend=mlx, device={device_used}, dtype={separator.dtype_name}):"
                )
                print(format_summary_table(stats))
    finally:
        try:
            mx.set_default_device(prev_device)
        except Exception:
            pass


def _run_separation(
    args: argparse.Namespace,
    inputs: list[Path],
    emitter: JsonProgressEmitter | None = None,
) -> None:
    if is_stem_fission_model(args.model):
        _run_stem_fission_separation(args, inputs, emitter)
        return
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
