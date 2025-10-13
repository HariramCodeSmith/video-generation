"""Image animation helpers - Optimized for professional YouTube quality."""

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
    motion_strength: float = 1.2,  # Increased for more dynamic motion
    high_quality: bool = True,
) -> Optional[str]:
    """Animate using Stable Video Diffusion - optimized for M4 Pro 48GB."""
    try:
        device = pick_device()
        dtype = to_dtype(device)
        
        console.log(f"[cyan]Loading SVD pipeline on {device}...[/]")
        
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "stabilityai/stable-video-diffusion-img2vid-xt",  # XT model for better quality
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        )
        pipe.to(device)
        
        # With 48GB RAM, we can use better settings
        if device.type == "mps":
            pipe.enable_attention_slicing(slice_size="max")
        
        # Calculate optimal frame count (SVD works best with specific frame counts)
        num_frames = min(max(14, int(seconds * fps / 2)), 25)  # SVD XT supports up to 25 frames
        motion_bucket = max(1, min(255, int(135 * motion_strength)))  # Optimized motion
        
        # Load and optimize image
        image = Image.open(image_path).convert("RGB")
        
        # Ensure image dimensions are optimal for SVD (512-1024 range works best)
        width, height = image.size
        if width > 1024 or height > 1024:
            # Resize maintaining aspect ratio
            if width > height:
                new_width = 1024
                new_height = int(height * (1024 / width))
            else:
                new_height = 1024
                new_width = int(width * (1024 / height))
            # Make dimensions divisible by 8 for VAE
            new_width = (new_width // 8) * 8
            new_height = (new_height // 8) * 8
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            console.log(f"[yellow]Resized image to {new_width}x{new_height} for SVD[/]")
        
        console.log(f"[cyan]Generating {num_frames} frames with motion strength {motion_strength}...[/]")
        
        video = pipe(
            image,
            decode_chunk_size=4 if device.type == "mps" else 8,  # Optimize for MPS
            motion_bucket_id=motion_bucket,
            num_frames=num_frames,
            fps=7,  # SVD native fps
            noise_aug_strength=0.02,  # Slight noise for more natural motion
        ).frames[0]

        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        
        # Save with professional quality settings
        if high_quality:
            # Use H.264 with high quality settings
            imageio.mimwrite(
                output.as_posix(), 
                video, 
                fps=fps,
                codec="libx264",
                quality=9,  # High quality (1-10 scale, 10 is best)
                pixelformat="yuv420p",
                macro_block_size=1,
            )
        else:
            imageio.mimwrite(output.as_posix(), video, fps=fps, codec="libx264")
        
        console.log(f"[green]✓ SVD animation[/] → {output}")

        # Clean up
        pipe.to("cpu")
        del pipe
        if device.type == "mps":
            torch.mps.empty_cache()  # type: ignore[attr-defined]
        elif device.type == "cuda":
            torch.cuda.empty_cache()
            
        return output.as_posix()
        
    except Exception as error:
        console.log(f"[yellow]SVD failed ({error}); falling back to Ken Burns[/]")
        return None


def ken_burns(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    zoom: float = 1.15,  # Increased for more dramatic effect
    pan_direction: str = "auto",  # auto, left, right, up, down
    high_quality: bool = True,
) -> str:
    """Create professional Ken Burns effect optimized for YouTube."""
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Load image to determine pan direction
    img = Image.open(image_path)
    width, height = img.size
    is_landscape = width > height
    
    # Determine pan direction if auto
    if pan_direction == "auto":
        pan_direction = "right" if is_landscape else "down"
    
    console.log(f"[cyan]Creating Ken Burns effect (zoom: {zoom}, pan: {pan_direction})[/]")
    
    clip = ImageClip(str(image_path), duration=seconds)
    
    # Apply zoom with easing for smoother motion
    def smooth_zoom(t):
        # Ease-in-out function for smoother animation
        progress = t / max(seconds, 0.01)
        eased = progress * progress * (3.0 - 2.0 * progress)  # Smoothstep
        return 1.0 + (zoom - 1.0) * eased
    
    clip = clip.fx(vfx.resize, smooth_zoom)
    clip = clip.set_fps(fps)
    
    # Professional encoding settings for YouTube
    if high_quality:
        clip.write_videofile(
            output.as_posix(),
            codec="libx264",
            audio=False,
            fps=fps,
            bitrate="20M",  # High bitrate for quality
            preset="slow",  # Slower encoding, better quality
            ffmpeg_params=[
                "-pix_fmt", "yuv420p",
                "-crf", "18",  # High quality (0-51, lower is better)
                "-profile:v", "high",
                "-level", "4.2",
            ],
            verbose=False,
            logger=None
        )
    else:
        clip.write_videofile(
            output.as_posix(),
            codec="libx264",
            audio=False,
            fps=fps,
            verbose=False,
            logger=None
        )
    
    console.log(f"[green]✓ Ken Burns animation[/] → {output}")
    return output.as_posix()