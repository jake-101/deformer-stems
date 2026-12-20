"""Backend/device selection, MLX & PyTorch separator wrappers, and MPS fallback."""

from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:  # PyTorch is optional: the standalone MLX bundle ships without it.
    import torch
except Exception:  # pragma: no cover - exercised in the lean MLX-only bundle
    torch = None  # type: ignore[assignment]

try:
    from deformer.inference import Separator as _DeFormerSeparator
    from deformer.inference import load_model as _load_model
    from deformer.model.deformer import SLOT_NAMES as _SLOT_NAMES
except Exception:  # pragma: no cover - torch/DeFormer checkout not installed
    _DeFormerSeparator = None
    _load_model = None
    _SLOT_NAMES = None

# Match Meta FAIR's DeFormer slot order when the optional PyTorch package is absent.
_FALLBACK_STEMS: tuple[str, ...] = (
    "drums",
    "bass",
    "vocals",
    "piano",
    "ac_guitar",
    "e_guitar",
    "wind",
    "pitched_perc",
    "keys",
    "sitar",
    "sfx",
    "strings",
)
VALID_STEMS: tuple[str, ...] = tuple(_SLOT_NAMES) if _SLOT_NAMES is not None else _FALLBACK_STEMS
Separator = _DeFormerSeparator


def _torch_unavailable(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError(
        "The PyTorch DeFormer backend is not installed in this environment. "
        "Use the default Apple MLX backend on Apple Silicon (--backend mlx), or run from a "
        "full development checkout with `uv sync` to enable PyTorch."
    )


def load_model(*args: Any, **kwargs: Any) -> Any:
    """Load a PyTorch DeFormer model when the optional torch stack is available."""
    if _load_model is None:
        _torch_unavailable()
    return _load_model(*args, **kwargs)
VALID_DEVICES: tuple[str, ...] = ("auto", "mps", "cpu")
VALID_BACKENDS: tuple[str, ...] = ("auto", "mlx", "torch")
VALID_DTYPES: tuple[str, ...] = ("auto", "bf16", "fp16", "fp32")


@dataclass(frozen=True)
class SeparationResult:
    """Outputs and runtime metadata from separating a single audio file."""

    stems: dict[str, Any]
    device_used: str
    fell_back_to_cpu: bool
    elapsed_seconds: float
    backend_used: str = "torch"
    dtype_used: str = "fp32"


def mlx_is_available() -> bool:
    """Return True if Apple MLX is importable and a Metal GPU device is available."""
    if importlib.util.find_spec("mlx.core") is None:
        return False
    try:
        import mlx.core as mx

        return mx.metal.is_available()
    except Exception:
        return False


def mps_is_available() -> bool:
    """Return True if PyTorch MPS is built and available on this host."""
    if torch is None:
        return False
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def select_backend(requested_backend: str = "auto", requested_device: str = "auto") -> str:
    """Resolve `auto|mlx|torch` into a concrete backend name (`mlx` or `torch`)."""
    if requested_backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unknown backend {requested_backend!r}; expected one of: {', '.join(VALID_BACKENDS)}"
        )
    if requested_backend == "mlx":
        if importlib.util.find_spec("mlx.core") is None:
            raise RuntimeError("MLX backend requested (--backend mlx), but `mlx` is not installed.")
        return "mlx"
    if requested_backend == "torch":
        return "torch"
    # requested_backend == "auto"
    if requested_device in ("mps", "cpu"):
        return "torch"
    return "mlx" if mlx_is_available() else "torch"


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


def validate_finite_stems(stems: dict[str, Any]) -> None:
    """Raise ValueError if any separated stem contains NaN or Inf values."""
    bad = []
    for name, tensor in stems.items():
        if torch is not None and isinstance(tensor, torch.Tensor):
            finite = bool(torch.isfinite(tensor).all())
        else:
            finite = bool(np.isfinite(np.asarray(tensor)).all())
        if not finite:
            bad.append(name)
    if bad:
        raise ValueError(f"Non-finite (NaN/Inf) samples produced in stems: {', '.join(bad)}")


if torch is not None:

    class ProgressSeparator(Separator if Separator is not None else object):
        """PyTorch DeFormer `Separator` that clears MPS cache between batches and reports progress."""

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

else:

    class ProgressSeparator:  # type: ignore[no-redef]
        """Placeholder used only when the optional PyTorch DeFormer stack is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _torch_unavailable()

class ManagedSeparator:
    """Holds a loaded DeFormer model (MLX or PyTorch) and handles progress & fallback."""

    def __init__(
        self,
        checkpoint_path: Path,
        requested_device: str = "auto",
        requested_backend: str = "auto",
        dtype: str = "auto",
        overlap: float = 0.5,
        batch_size: int = 1,
        verbose: bool = True,
        stage_callback: Callable[[str, str], None] | None = None,
        mlx_config_path: Path | None = None,
    ) -> None:
        if dtype not in VALID_DTYPES:
            raise ValueError(f"Unknown dtype {dtype!r}; expected one of: {', '.join(VALID_DTYPES)}")
        self.checkpoint_path = Path(checkpoint_path)
        self.mlx_config_path = Path(mlx_config_path) if mlx_config_path is not None else None
        self.requested_device = requested_device
        self.requested_backend = requested_backend
        self.requested_dtype = dtype
        self.overlap = overlap
        self.batch_size = batch_size
        self.verbose = verbose
        self.stage_callback = stage_callback

        self.backend_used = select_backend(requested_backend, requested_device)
        self.fell_back_to_cpu = False

        if self.backend_used == "mlx":
            import mlx.core as mx

            from .mlx_model import (
                has_valid_mlx_cache,
                load_mlx_model,
                load_mlx_safetensors,
                resolve_mlx_dtype,
            )

            if requested_device == "cpu":
                mx.set_default_device(mx.cpu)
                self.device_used = "mlx-cpu"
            else:
                mx.set_default_device(mx.gpu)
                self.device_used = "mlx-gpu"
            mx_dtype = resolve_mlx_dtype(dtype)
            self.dtype_used = str(mx_dtype).split(".")[-1]
            if self.mlx_config_path is not None:
                self._stage(
                    "loading",
                    f"Loading MLX weights for {self.checkpoint_path.name}...",
                )
                self._log(
                    f"Loading MLX safetensors {self.checkpoint_path.name} "
                    f"(device={self.device_used}, dtype={self.dtype_used})..."
                )
                self.model = load_mlx_safetensors(
                    self.checkpoint_path, self.mlx_config_path, dtype=mx_dtype
                )
            else:
                if has_valid_mlx_cache(self.checkpoint_path):
                    self._stage(
                        "loading",
                        f"Loading cached MLX weights for {self.checkpoint_path.name}...",
                    )
                else:
                    self._stage(
                        "converting",
                        f"Converting {self.checkpoint_path.name} to MLX safetensors...",
                    )
                self._log(
                    f"Loading checkpoint {self.checkpoint_path.name} with MLX "
                    f"(device={self.device_used}, dtype={self.dtype_used})..."
                )
                self.model = load_mlx_model(self.checkpoint_path, dtype=mx_dtype)
        else:
            self.device_used = select_device(requested_device)
            self.dtype_used = "fp32"
            self._stage(
                "loading",
                f"Loading {self.checkpoint_path.name} with torch ({self.device_used})...",
            )
            self.model = self._load_torch_with_fallback(self.device_used)

    def _stage(self, stage: str, message: str) -> None:
        if self.stage_callback is not None:
            self.stage_callback(stage, message)

    def _log(self, message: str) -> None:
        if self.verbose:
            sys.stderr.write(f"[deformer-stems] {message}\n")
            sys.stderr.flush()

    def _load_torch_with_fallback(self, device: str):
        try:
            self._log(f"Loading checkpoint {self.checkpoint_path.name} on torch/{device}...")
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
                f"[deformer-stems] Windows {done}/{total} ({self.backend_used}/{self.device_used}, "
                f"{elapsed:.1f}s elapsed, ~{eta:.1f}s remaining){end}"
            )
            sys.stderr.flush()

        return _cb

    def separate(
        self,
        wav: torch.Tensor,
        sample_rate: int,
        stems: Sequence[str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> SeparationResult:
        """Separate a waveform tensor into stems."""
        cb = progress_callback if progress_callback is not None else self._make_progress_cb()
        if self.backend_used == "mlx":
            from .mlx_model import MLXSeparator

            t0 = time.perf_counter()
            sep = MLXSeparator(
                self.model,
                overlap=self.overlap,
                batch_size=self.batch_size,
                progress_callback=cb,
            )
            outputs = sep.separate(wav, sample_rate, stems)
            validate_finite_stems(outputs)
            return SeparationResult(
                stems=outputs,
                device_used=self.device_used,
                fell_back_to_cpu=False,
                elapsed_seconds=time.perf_counter() - t0,
                backend_used="mlx",
                dtype_used=self.dtype_used,
            )

        t0 = time.perf_counter()
        try:
            sep = ProgressSeparator(
                self.model,
                overlap=self.overlap,
                batch_size=self.batch_size,
                progress_callback=cb,
            )
            outputs = sep.separate(wav, sample_rate, stems)
            validate_finite_stems(outputs)
            return SeparationResult(
                stems=outputs,
                device_used=self.device_used,
                fell_back_to_cpu=self.fell_back_to_cpu,
                elapsed_seconds=time.perf_counter() - t0,
                backend_used="torch",
                dtype_used=self.dtype_used,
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
                    progress_callback=cb,
                )
                outputs = sep.separate(wav, sample_rate, stems)
                validate_finite_stems(outputs)
                return SeparationResult(
                    stems=outputs,
                    device_used="cpu",
                    fell_back_to_cpu=True,
                    elapsed_seconds=time.perf_counter() - t_cpu,
                    backend_used="torch",
                    dtype_used=self.dtype_used,
                )
            raise
