"""WAN-AI Video Generation - Hollywood Quality for M4 Pro 48GB."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import subprocess
import warnings

import torch
from PIL import Image
from rich.console import Console
from rich.progress import Progress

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


def wanai_hollywood_video(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    motion_strength: float = 1.5,
    cinematic_motion: bool = True,
    high_quality: bool = True,
    model_id: str = "wanai/wanai-video-2.2",
) -> str:
    """Generate Hollywood-quality video with WAN-AI 2.2 - Optimized for M4 Pro 48GB."""
    
    image_path = Path(image_path)
    
    if not _verify_image_readable(image_path):
        raise ValueError(f"Invalid input image: {image_path}")
    
    try:
        from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
        import imageio.v2 as imageio
        from studio.devices import pick_device
        
        device = pick_device()
        
        # Force float32 for M4 Pro stability
        dtype = torch.float32
        
        console.log(f"[cyan]Loading WAN-AI Video 2.2 on {device} (48GB optimized)...[/]")
        
        with Progress() as progress:
            load_task = progress.add_task("[cyan]Loading WAN-AI model...", total=100)
            
            # Load WAN-AI video model with optimizations
            pipe = DiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                use_safetensors=True,
                low_cpu_mem_usage=True,
            )
            progress.update(load_task, advance=50)
            
            pipe = pipe.to(device)
            
            # M4 Pro optimizations
            if device.type == "mps":
                pipe.enable_attention_slicing("max")  # Maximum memory efficiency
                pipe.enable_vae_slicing()
                pipe.enable_vae_tiling()
                # Set MPS specific optimizations
                if hasattr(pipe, "set_progress_bar_config"):
                    pipe.set_progress_bar_config(disable=True)
            
            # Use high-quality scheduler for Hollywood production
            if high_quality:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config,
                    use_karras_sigmas=True,
                    algorithm_type="dpmsolver++",
                    solver_order=2,
                )
            
            progress.update(load_task, advance=50)
        
        # Load and prepare image
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        
        # Optimal resolution for WAN-AI video (maintain aspect ratio)
        target_width = 1024 if width <= 1024 else 1280
        target_height = 576 if height <= 576 else 720
        
        if width != target_width or height != target_height:
            # High-quality resize
            image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
            console.log(f"[yellow]Resized to {target_width}x{target_height} for optimal quality[/]")
        
        # Calculate optimal frame count for smooth motion
        if high_quality:
            # Hollywood quality: more frames for smoother motion
            num_frames = min(48, max(24, int(seconds * 6)))  # 6x interpolation
        else:
            num_frames = min(32, max(16, int(seconds * 4)))  # 4x interpolation
        
        # Motion parameters for cinematic quality
        if cinematic_motion:
            motion_bucket = min(255, int(127 + (motion_strength * 50)))  # Cinematic motion
            noise_aug = 0.015  # Subtle noise for film grain
        else:
            motion_bucket = min(255, int(100 * motion_strength))
            noise_aug = 0.02
        
        console.log(f"[cyan]Generating {num_frames} frames at Hollywood quality...[/]")
        console.log(f"[dim]Motion: {motion_bucket}, Noise: {noise_aug}[/]")
        
        # WAN-AI video generation with optimal parameters
        with Progress() as progress:
            gen_task = progress.add_task("[green]Generating video frames...", total=num_frames)
            
            generation_kwargs = {
                "image": image,
                "num_frames": num_frames,
                "motion_bucket_id": motion_bucket,
                "fps": 8,  # Internal FPS for generation
                "noise_aug_strength": noise_aug,
                "decode_chunk_size": 8 if device.type == "mps" else 16,
                "num_inference_steps": 35 if high_quality else 25,
                "min_guidance_scale": 3.0,
                "max_guidance_scale": 3.5,
                "generator": torch.Generator(device="cpu" if device.type == "mps" else device).manual_seed(42),
            }
            
            # Filter out unsupported parameters
            pipe_params = pipe.__call__.__code__.co_varnames
            filtered_kwargs = {k: v for k, v in generation_kwargs.items() 
                             if k in pipe_params}
            
            result = pipe(**filtered_kwargs)
            
            # Extract frames
            frames = None
            if hasattr(result, "frames"):
                frames = result.frames[0] if isinstance(result.frames, list) else result.frames
            elif isinstance(result, dict) and "frames" in result:
                frames = result["frames"][0] if isinstance(result["frames"], list) else result["frames"]
            elif isinstance(result, list):
                frames = result
            else:
                raise RuntimeError("WAN-AI pipeline did not return frames")
            
            progress.update(gen_task, completed=num_frames)
        
        # Save with Hollywood-quality encoding
        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        
        console.log(f"[cyan]Encoding at {fps}fps with Hollywood quality...[/]")
        
        if high_quality:
            # Hollywood-grade encoding
            imageio.mimwrite(
                output.as_posix(),
                frames,
                fps=fps,
                codec="libx264",
                quality=10,  # Maximum quality
                pixelformat="yuv420p",
                ffmpeg_params=[
                    "-preset", "veryslow",  # Best compression
                    "-crf", "16",  # Near-lossless quality
                    "-profile:v", "high",
                    "-level", "4.2",
                    "-movflags", "+faststart",
                ]
            )
        else:
            # Standard quality
            imageio.mimwrite(
                output.as_posix(),
                frames,
                fps=fps,
                codec="libx264",
                quality=8,
                pixelformat="yuv420p",
            )
        
        console.log(f"[green]✓ WAN-AI Hollywood video complete: {output}[/]")
        
        # Cleanup for memory
        if hasattr(pipe, "to"):
            pipe.to("cpu")
        del pipe
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
        
        return output.as_posix()
        
    except Exception as exc:
        console.log(f"[red]WAN-AI video generation failed: {exc}[/]")
        console.log("[yellow]Attempting with fallback settings...[/]")
        
        # Emergency fallback - still using WAN-AI but with minimal settings
        return wanai_fallback_video(image_path, out_path, seconds, fps)


def wanai_fallback_video(
    image_path: Path,
    output: Path,
    seconds: int,
    fps: int,
) -> str:
    """Fallback WAN-AI generation with minimal resources."""
    
    try:
        from diffusers import StableVideoDiffusionPipeline
        from studio.devices import pick_device
        
        device = pick_device()
        dtype = torch.float32
        
        console.log("[yellow]Using WAN-AI with reduced settings...[/]")
        
        # Try with minimal model
        pipe = StableVideoDiffusionPipeline.from_pretrained(
            "wanai/wanai-video-2.2",
            torch_dtype=dtype,
            variant=None,  # No fp16
            low_cpu_mem_usage=True,
        )
        pipe = pipe.to(device)
        
        if device.type == "mps":
            pipe.enable_attention_slicing("max")
            pipe.enable_vae_slicing()
        
        image = Image.open(image_path).convert("RGB")
        # Reduce resolution for fallback
        image = image.resize((768, 432), Image.Resampling.LANCZOS)
        
        result = pipe(
            image=image,
            num_frames=14,  # Minimum frames
            decode_chunk_size=4,
            motion_bucket_id=100,
        )
        
        frames = result.frames[0] if hasattr(result, "frames") else result["frames"][0]
        
        # Save with basic encoding
        import imageio.v2 as imageio
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(
            output.as_posix(),
            frames,
            fps=fps,
            codec="libx264",
            quality=7,
            pixelformat="yuv420p",
        )
        
        console.log(f"[green]✓ WAN-AI fallback complete: {output}[/]")
        
        del pipe
        torch.mps.empty_cache() if device.type == "mps" else None
        
        return output.as_posix()
        
    except Exception as e:
        console.log(f"[red]WAN-AI fallback also failed: {e}[/]")
        raise RuntimeError(f"Unable to generate video with WAN-AI: {e}")


# Main entry point - always use WAN-AI
def generate_video(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    motion_strength: float = 1.5,
    high_quality: bool = True,
    force_wanai: bool = True,  # Always true for WAN-AI only pipeline
) -> str:
    """Generate video using WAN-AI exclusively - Hollywood quality on M4 Pro."""
    
    return wanai_hollywood_video(
        image_path=image_path,
        out_path=out_path,
        seconds=seconds,
        fps=fps,
        motion_strength=motion_strength,
        cinematic_motion=True,
        high_quality=high_quality,
    )


# Backwards compatibility wrapper
def wanai_motion(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    motion_strength: float = 1.2,
    high_quality: bool = True,
    model_id: str = "wanai/wanai-video-2.2",
) -> str:
    """Wrapper for backwards compatibility - redirects to WAN-AI Hollywood video."""
    return wanai_hollywood_video(
        image_path,
        out_path,
        seconds,
        fps,
        motion_strength,
        cinematic_motion=True,
        high_quality=high_quality,
        model_id=model_id,
    )


# Remove ken_burns entirely or make it redirect to WAN-AI
def ken_burns(
    image_path: str | Path,
    out_path: str | Path,
    seconds: int = 8,
    fps: int = 30,
    zoom: float = 1.15,
    pan_direction: str = "auto",
    high_quality: bool = True,
) -> str:
    """Redirect Ken Burns requests to WAN-AI for consistency."""
    console.log("[yellow]Ken Burns redirected to WAN-AI for better quality[/]")
    
    # Convert zoom to motion strength
    motion_strength = zoom * 1.2
    
    return wanai_hollywood_video(
        image_path,
        out_path,
        seconds,
        fps,
        motion_strength,
        cinematic_motion=True,
        high_quality=high_quality,
    )