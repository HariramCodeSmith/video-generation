"""Device helpers for PyTorch pipelines - FIXED for M4 Pro."""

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
    """Map a device to the preferred floating point precision.
    
    CRITICAL FIX: Use float32 on MPS to avoid black images.
    MPS with float16 can have numerical instability in WANAI 2.2.
    """
    # FIXED: Use float32 on MPS for reliable WANAI 2.2 results (48GB RAM can handle it)
    if device.type == "mps":
        return torch.float32  # Changed from float16
    if device.type == "cuda":
        return torch.float16  # CUDA is stable with fp16
    return torch.float32
