"""Device selection, MPS fallback, and overlap-add separation wrapper."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from deformer.inference import Separator, load_model
from deformer.model.deformer import SLOT_NAMES

VALID_STEMS: tuple[str, ...] = tuple(SLOT_NAMES)
VALID_DEVICES: tuple[str, ...] = ("auto", "mps", "cpu")


@dataclass(frozen=True)
class SeparationResult:
    """Outputs and runtime metadata from separating a single audio file."""

    stems: dict[str, torch.Tensor]
    device_used: str
    fell_back_to_cpu: bool
    elapsed_seconds: float


def mps_is_available() -> bool:
    """Return True if PyTorch MPS is built and available on this host."""
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def select_device(requested: str = "auto") -> str:
    """Resolve `auto|mps|cpu` into a concrete PyTorch device string."""
    if requested not in VALID_DEVICES:
        raise ValueError(f"Unknown device {requested!r}; expected one of: {', '.join(VALID_DEVICES)}")
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        if not mps_is_available():
            raise RuntimeError("MPS device requested (--device mps), but PyTorch MPS is not available.")
        return "mps"
    return "mps" if mps_is_available() else "cpu"


def validate_finite_stems(stems: dict[str, torch.Tensor]) -> None:
    """Raise ValueError if any separated stem contains NaN or Inf values."""
    bad = [name for name, tensor in stems.items() if not bool(torch.isfinite(tensor).all())]
    if bad:
        raise ValueError(f"Non-finite (NaN/Inf) samples produced in stems: {', '.join(bad)}")


class ProgressSeparator(Separator):
    """DeFormer `Separator` that clears MPS cache between batches and reports progress."""

    def __init__(
        self,
        model,
        overlap: float = 0.5,
        batch_size: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        super().__init__(model=model, overlap=overlap, batch_size=batch_size)
        self.progress_callback = progress_callback

    @torch.no_grad()
    def separate_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        """[C, N] at the model rate -> [K, C, N] (on CPU)."""
        seg = self.cfg.segment_samples
        n = wav.shape[-1]
        wav = torch.nn.functional.pad(wav.float().cpu(), (0, max(0, seg - n)))
        starts = self._window_starts(wav.shape[-1])
        weight = torch.hann_window(seg, periodic=True).clamp_min(1e-2)
        acc = torch.zeros(len(self.cfg.sources), wav.shape[0], wav.shape[-1])
        norm = torch.zeros(wav.shape[-1])

        total = len(starts)
        completed = 0
        is_mps = self.device.type == "mps"

        for i in range(0, total, self.batch_size):
            batch = starts[i : i + self.batch_size]
            chunks = torch.stack([wav[:, s : s + seg] for s in batch]).to(self.device)
            out = self.model(chunks).float().cpu()
            if is_mps and hasattr(torch, "mps"):
                del chunks
                torch.mps.empty_cache()
            for s, stems in zip(batch, out):
                acc[..., s : s + seg] += stems * weight
                norm[s : s + seg] += weight
            completed += len(batch)
            if self.progress_callback is not None:
                self.progress_callback(completed, total)

        return (acc / norm.clamp_min(1e-8))[..., :n]


class ManagedSeparator:
    """Holds a loaded DeFormer model and handles automatic MPS -> CPU fallback."""

    def __init__(
        self,
        checkpoint_path: Path,
        requested_device: str = "auto",
        overlap: float = 0.5,
        batch_size: int = 1,
        verbose: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.requested_device = requested_device
        self.overlap = overlap
        self.batch_size = batch_size
        self.verbose = verbose
        self.device_used = select_device(requested_device)
        self.fell_back_to_cpu = False
        self.model = self._load_with_fallback(self.device_used)

    def _log(self, message: str) -> None:
        if self.verbose:
            sys.stderr.write(f"[deformer-stems] {message}\n")
            sys.stderr.flush()

    def _load_with_fallback(self, device: str):
        try:
            self._log(f"Loading checkpoint {self.checkpoint_path.name} on {device}...")
            return load_model(self.checkpoint_path, device=device)
        except Exception as exc:
            if device == "mps" and self.requested_device == "auto":
                self._log(f"MPS model load failed ({exc}); falling back to cpu.")
                if hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                self.device_used = "cpu"
                self.fell_back_to_cpu = True
                return load_model(self.checkpoint_path, device="cpu")
            raise

    def _make_progress_cb(self) -> Callable[[int, int], None] | None:
        if not self.verbose:
            return None
        t0 = time.perf_counter()

        def _cb(done: int, total: int) -> None:
            elapsed = time.perf_counter() - t0
            rate = elapsed / max(done, 1)
            eta = rate * max(total - done, 0)
            end = "\n" if done >= total else "\r"
            sys.stderr.write(
                f"[deformer-stems] Windows {done}/{total} ({self.device_used}, "
                f"{elapsed:.1f}s elapsed, ~{eta:.1f}s remaining){end}"
            )
            sys.stderr.flush()

        return _cb

    def separate(
        self,
        wav: torch.Tensor,
        sample_rate: int,
        stems: Sequence[str] | None = None,
    ) -> SeparationResult:
        """Separate a waveform tensor into stems, falling back to CPU on MPS failure."""
        t0 = time.perf_counter()
        try:
            sep = ProgressSeparator(
                self.model,
                overlap=self.overlap,
                batch_size=self.batch_size,
                progress_callback=self._make_progress_cb(),
            )
            outputs = sep.separate(wav, sample_rate, stems)
            validate_finite_stems(outputs)
            return SeparationResult(
                stems=outputs,
                device_used=self.device_used,
                fell_back_to_cpu=self.fell_back_to_cpu,
                elapsed_seconds=time.perf_counter() - t0,
            )
        except Exception as exc:
            if self.device_used == "mps" and self.requested_device == "auto":
                self._log(f"MPS inference failed or produced invalid output ({exc}); falling back to cpu.")
                self.model = self.model.to("cpu")
                if hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                self.device_used = "cpu"
                self.fell_back_to_cpu = True

                t_cpu = time.perf_counter()
                sep = ProgressSeparator(
                    self.model,
                    overlap=self.overlap,
                    batch_size=self.batch_size,
                    progress_callback=self._make_progress_cb(),
                )
                outputs = sep.separate(wav, sample_rate, stems)
                validate_finite_stems(outputs)
                return SeparationResult(
                    stems=outputs,
                    device_used="cpu",
                    fell_back_to_cpu=True,
                    elapsed_seconds=time.perf_counter() - t_cpu,
                )
            raise
