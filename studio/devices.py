"""Device helpers for PyTorch pipelines."""

from __future__ import annotations

import os
from typing import Final

import torch

_MPS_HIGH_WATERMARK: Final[str] = "PYTORCH_MPS_HIGH_WATERMARK_RATIO"


def pick_device() -> torch.device:
    """Select the best available torch device with sane defaults for Apple Silicon."""
    if torch.backends.mps.is_available():  # type: ignore[attr-defined]
        os.environ.setdefault(_MPS_HIGH_WATERMARK, "0.0")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def to_dtype(device: torch.device) -> torch.dtype:
    """Map a device to the preferred floating point precision."""
    if device.type in {"mps", "cuda"}:
        return torch.float16
    return torch.float32
