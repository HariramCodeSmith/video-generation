"""Stable Diffusion XL helper with optional LoRA support - Optimized for M4 Pro 48GB."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from diffusers.utils.torch_utils import randn_tensor
from rich.console import Console

from .devices import pick_device, to_dtype

console = Console()


def _load_loras(pipe: StableDiffusionXLPipeline, weights: Iterable[str], scale: float) -> None:
    adapters: List[str] = []
    for path in weights:
        weight_path = Path(path)
        if not weight_path.exists():
            console.log(f"[yellow]LoRA not found:[/] {weight_path}")
            continue
        adapter_name = weight_path.stem
        console.log(f"[green]Loading LoRA[/] {weight_path}")
        pipe.load_lora_weights(weight_path, adapter_name=adapter_name)
        adapters.append(adapter_name)
    if adapters:
        pipe.set_adapters(adapters, adapter_weights=[scale for _ in adapters])


def generate_image(
    prompt: str,
    out_path: str | Path,
    negative: str = "",
    model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
    steps: int = 60,  # Hollywood standard
    guidance: float = 8.0,  # Higher for cinematic quality
    seed: Optional[int] = None,
    lora_weights: Optional[Iterable[str]] = None,
    lora_scale: float = 0.80,
    width: int = 1920,
    height: int = 1080,
    high_quality: bool = True,
    cinematic_mode: bool = True,  # Enable Disney-level enhancements
) -> str:
    """Render a single image optimized for M4 Pro 48GB RAM with Hollywood quality."""

    device = pick_device()
    dtype = to_dtype(device)
    
    console.log(f"[cyan]Generating Hollywood-quality image on {device} with dtype {dtype}[/]")
    
    # Enhance prompt with cinematic keywords if in cinematic mode
    # NEW (OPTIMIZED):
    # NEW (MUCH SHORTER):
    if cinematic_mode:
        cinematic_enhancement = ", cinematic, photorealistic"
        enhanced_prompt = prompt + cinematic_enhancement
    else:
        enhanced_prompt = prompt

    # Build loader kwargs with optimizations for 48GB RAM
    loader_kwargs = dict(
        use_safetensors=True,
        torch_dtype=dtype,
        # Let diffusers handle memory management automatically for M4 Pro
    )
    if dtype == torch.float16:
        loader_kwargs["variant"] = "fp16"

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        **loader_kwargs,
    )

    # Move to accelerator
    if device.type != "cpu":
        pipe.to(device)

    # Professional quality optimizations for M4 Pro
    if high_quality:
        # Use DPM++ scheduler for better quality
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,  # Better noise schedule
            algorithm_type="dpmsolver++",
        )
        console.log("[green]Using DPM++ Karras scheduler for high quality[/]")
    
    # Memory optimizations (safe on MPS with 48GB)
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    
    # With 48GB RAM, we can use better attention
    if device.type == "mps":
        pipe.enable_attention_slicing(slice_size="max")  # Better quality than default
    else:
        pipe.enable_attention_slicing(1)

    # Load LoRAs if provided
    if lora_weights:
        _load_loras(pipe, lora_weights, lora_scale)

    # Reproducibility with optimized generator
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device.type).manual_seed(seed)

    # MPS optimization: pre-create latents
    latents = None
    if generator is not None and device.type == "mps":
        latents = randn_tensor(
            (1, 4, height // 8, width // 8),
            generator=generator,
            device=device,
            dtype=dtype,
        )

    # Generate with professional settings
    console.log(f"[cyan]Generating {width}x{height} Hollywood-quality image ({steps} steps, guidance {guidance})[/]")
    
    result = pipe(
        prompt=enhanced_prompt,
        negative_prompt=negative,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
        generator=generator,
        latents=latents,
        output_type="pil",
    ).images[0]

    # Save with maximum quality
    output_path = Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as PNG for lossless quality
    if high_quality:
        result.save(output_path.as_posix(), quality=100, optimize=False)
    else:
        result.save(output_path.as_posix(), quality=95)
    
    console.log(f"[green]✓ Saved[/] → {output_path}")

    # Clean up memory efficiently (suppress warnings)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.to("cpu")
    del pipe
    if device.type == "mps":
        torch.mps.empty_cache()  # type: ignore[attr-defined]
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return output_path.as_posix()