
"""Animation with BULLETPROOF encoding - M4 Pro optimized."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import subprocess
import warnings

import torch
from PIL import Image
from rich.console import Console

console = Console()


def _verify_image_readable(image_path: Path) -> bool:
    """Verify image file is valid."""
    try:
        img = Image.open(image_path)
        img.load()
        
        # Check if black
        pixels = list(img.getdata())[:100]
        if img.mode == 'RGB':
            is_black = all(p == (0, 0, 0) for p in pixels)
        else:
            is_black = all(p == 0 for p in pixels)
        
        if is_black:
            console.log(f"[red]Image is black: {image_path}[/]")
            return False
            
        return True
    except Exception as e:
        console.log(f"[red]Cannot read image: {e}[/]")
        return False


def ken_burns(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    zoom: float = 1.15,
    pan_direction: str = "auto",
    high_quality: bool = True,
) -> str:
    """Create Ken Burns - SKIP MoviePy, use FFmpeg directly."""
    
    image_path = Path(image_path)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    # Verify input
    if not _verify_image_readable(image_path):
        raise ValueError(f"Invalid input image: {image_path}")
    
    console.log(f"[cyan]Ken Burns: {image_path.name} → {output.name}[/]")
    
    # Convert to RGB if needed
    img = Image.open(image_path)
    if img.mode != 'RGB':
        console.log(f"[yellow]Converting {img.mode} → RGB[/]")
        rgb_img = img.convert('RGB')
        temp_path = output.parent / f"rgb_{image_path.name}"
        rgb_img.save(temp_path, format='PNG')
        image_path = temp_path
    
    # ALWAYS use FFmpeg directly (skip MoviePy completely)
    return _ffmpeg_ken_burns(image_path, output, seconds, fps, zoom, high_quality)


def _ffmpeg_ken_burns(
    image_path: Path,
    output: Path,
    seconds: int,
    fps: int,
    zoom: float,
    high_quality: bool,
) -> str:
    """FFmpeg-based Ken Burns - ROCK SOLID."""
    
    # Get image dimensions
    img = Image.open(image_path)
    img_width, img_height = img.size
    
    # Target output dimensions
    out_width = 1920
    out_height = 1080
    
    # Calculate zoom animation
    total_frames = seconds * fps
    
    # Simple, reliable FFmpeg command
    if high_quality:
        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", str(image_path),
            "-vf", (
                f"scale={out_width}:{out_height}:force_original_aspect_ratio=increase,"
                f"crop={out_width}:{out_height},"
                f"zoompan=z='min(zoom+0.001,{zoom})':d={total_frames}:s={out_width}x{out_height}:fps={fps},"
                "format=yuv420p"
            ),
            "-t", str(seconds),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output)
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", str(image_path),
            "-vf", (
                f"scale={out_width}:{out_height}:force_original_aspect_ratio=increase,"
                f"crop={out_width}:{out_height},"
                f"format=yuv420p"
            ),
            "-t", str(seconds),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(output)
        ]
    
    console.log(f"[dim]$ ffmpeg ... (creating {seconds}s video)[/]")
    
    # Run FFmpeg
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    
    if result.returncode != 0:
        console.log(f"[red]FFmpeg error:[/]")
        console.log(result.stderr[-500:])  # Last 500 chars
        raise RuntimeError(f"FFmpeg failed: {result.returncode}")
    
    # Verify output
    if not output.exists():
        raise RuntimeError("FFmpeg did not create output file")
    
    file_size = output.stat().st_size
    if file_size < 10000:  # Less than 10KB is definitely wrong
        raise RuntimeError(f"Output too small: {file_size} bytes")
    
    console.log(f"[green]✓ Video created ({file_size:,} bytes)[/]")
    
    return output.as_posix()


def wanai_motion(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    motion_strength: float = 1.2,
    high_quality: bool = True,
    model_id: str = "wanai/wanai-video-2.2",
) -> Optional[str]:
    """Animate an image with the WANAI 2.2 video generator."""

    image_path = Path(image_path)

    if not _verify_image_readable(image_path):
        console.log("[yellow]Invalid input, skipping WANAI motion[/]")
        return None

    try:
        from diffusers import DiffusionPipeline
        import imageio.v2 as imageio
        from studio.devices import pick_device, to_dtype

        device = pick_device()
        dtype = to_dtype(device)

        console.log(f"[cyan]Loading WANAI 2.2 motion on {device}...[/]")

        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        )
        if hasattr(pipe, "to"):
            pipe = pipe.to(device)

        if device.type == "mps" and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("auto")

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        if width > 1024 or height > 1024:
            scale = 1024 / max(width, height)
            new_w = int(width * scale)
            new_h = int(height * scale)
            new_w = (new_w // 8) * 8
            new_h = (new_h // 8) * 8
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
            console.log(f"[yellow]Resized to {new_w}x{new_h}[/]")

        num_frames = min(25, max(14, int(seconds * fps / 2)))
        motion_bucket = max(1, min(255, int(135 * motion_strength)))

        console.log(f"[cyan]Generating {num_frames} frames with WANAI 2.2...[/]")

        kwargs = {
            "image": image,
            "num_frames": num_frames,
            "motion_bucket_id": motion_bucket,
            "fps": 7,
        }
        call_vars = getattr(pipe.__call__, "__code__", None)
        if call_vars is not None:
            varnames = call_vars.co_varnames
            if "decode_chunk_size" in varnames:
                kwargs["decode_chunk_size"] = 4
            if "noise_aug_strength" in varnames:
                kwargs["noise_aug_strength"] = 0.02

        result = pipe(**kwargs)
        frames = None
        if hasattr(result, "frames"):
            frames = result.frames[0]
        elif isinstance(result, dict) and "frames" in result:
            frames = result["frames"][0]
        else:
            raise RuntimeError("WANAI pipeline did not return frames")

        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        imageio.mimwrite(
            output.as_posix(),
            frames,
            fps=fps,
            codec="libx264",
            quality=9 if high_quality else 7,
            pixelformat="yuv420p",
        )

        console.log(f"[green]✓ WANAI motion complete[/]")

        if hasattr(pipe, "to"):
            pipe.to("cpu")
        del pipe
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

        return output.as_posix()

    except Exception as exc:
        console.log(f"[yellow]WANAI motion failed: {exc}[/]")
        return None

