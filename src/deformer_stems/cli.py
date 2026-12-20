"""Command-line interface for `deformer-stems`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .audio import StemStats, compute_level_stats, format_summary_table, read_audio, write_audio
from .checkpoints import DEFAULT_MODEL, MODEL_PRESETS, resolve_checkpoint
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
        nargs="+",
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
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (0.0 <= args.overlap < 1.0):
        parser.error(f"--overlap must be in [0.0, 1.0), got {args.overlap}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    try:
        args.stem_list = parse_stems_arg(args.stems)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)

    # Validate input paths up front before downloading/loading a large checkpoint.
    inputs = [p.expanduser() for p in args.inputs]
    missing = [p for p in inputs if not p.is_file()]
    if missing:
        for path in missing:
            sys.stderr.write(f"Error: input file not found: {path}\n")
        return 1

    ckpt_path = resolve_checkpoint(model=args.model, ckpt=args.ckpt)
    separator = ManagedSeparator(
        checkpoint_path=ckpt_path,
        requested_device=args.device,
        requested_backend=args.backend,
        dtype=args.dtype,
        overlap=args.overlap,
        batch_size=args.batch_size,
        verbose=True,
    )

    multi_input = len(inputs) > 1
    for input_path in inputs:
        out_dir = resolve_output_dir(input_path, args.out, multi_input=multi_input)
        wav, sample_rate = read_audio(input_path)
        duration = wav.shape[-1] / sample_rate
        print(
            f"\nSeparating: {input_path} "
            f"({duration:.2f}s, {sample_rate} Hz, {wav.shape[0]} ch) -> {out_dir}"
        )

        result = separator.separate(wav, sample_rate, stems=args.stem_list)

        stats: list[StemStats] = []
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

        print(
            f"Done in {result.elapsed_seconds:.2f}s "
            f"(backend={result.backend_used}, device={result.device_used}, dtype={result.dtype_used}"
            f"{', fallback from mps' if result.fell_back_to_cpu else ''}):"
        )
        print(format_summary_table(stats))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
