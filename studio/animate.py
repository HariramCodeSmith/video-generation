"""Image animation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import imageio.v2 as imageio
import torch
from diffusers import StableVideoDiffusionPipeline
from moviepy.editor import ImageClip, vfx
from PIL import Image
from rich.console import Console

from .devices import pick_device, to_dtype

console = Console()


def svd(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    motion_strength: float = 1.0,
) -> Optional[str]:
    """Animate an image using Stable Video Diffusion; return ``None`` if it fails."""
    try:
        device = pick_device()
        dtype = to_dtype(device)
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid",
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        )
        pipe.to(device)

        num_frames = max(1, int(seconds * fps))
        motion_bucket = max(1, min(255, int(128 * motion_strength)))

        image = Image.open(image_path).convert("RGB")
        video = pipe(
            image,
            decode_chunk_size=8,
            motion_bucket_id=motion_bucket,
            num_frames=num_frames,
            fps=fps,
        ).frames[0]

        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(output.as_posix(), video, fps=fps, codec="libx264")
        console.log(f"[green]SVD clip[/] → {output}")

        pipe.to("cpu")
        del pipe
        if device.type == "mps":
            torch.mps.empty_cache()  # type: ignore[attr-defined]
        return output.as_posix()
    except Exception as error:  # noqa: BLE001 - fallback path should always run
        console.log(f"[yellow]SVD failed ({error}); falling back to Ken Burns[/]")
        return None


def ken_burns(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    zoom: float = 1.12,
) -> str:
    """Create a Ken Burns pan/zoom animation from a still image."""
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    clip = ImageClip(str(image_path), duration=seconds)
    clip = clip.fx(vfx.resize, lambda t: 1.0 + (zoom - 1.0) * (t / max(seconds, 0.01)))
    clip = clip.set_fps(fps)
    clip.write_videofile(output.as_posix(), codec="libx264", audio=False, fps=fps, verbose=False, logger=None)
    return output.as_posix()
