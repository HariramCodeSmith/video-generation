"""WAN-AI 2.2 Hollywood-Quality Image Generation - M4 Pro Optimized."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional
import warnings

import torch
from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler
from PIL import Image
from rich.console import Console
from rich.progress import Progress

from studio.devices import pick_device

console = Console()

# WAN-AI Models Only
WANAI_IMAGE_MODEL_ID = "wanai/wanai-2.2"
WANAI_IMAGE_MODEL_XL = "wanai/wanai-2.2-xl"  # For even higher quality


def _verify_image_not_black(image: Image.Image) -> bool:
    """Check if image is not completely black."""
    pixels = list(image.getdata())
    sample = pixels[:100]
    if image.mode == "RGB":
        is_black = all(pixel == (0, 0, 0) for pixel in sample)
    else:
        is_black = all(pixel == 0 for pixel in sample)
    return not is_black


def _load_loras(pipe: AutoPipelineForText2Image, weights: Iterable[str], scale: float) -> None:
    """Load LoRA weights for character consistency."""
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


def wanai_hollywood_image(
    prompt: str,
    out_path: str | Path,
    negative: str = "",
    model_id: str = WANAI_IMAGE_MODEL_ID,
    steps: int = 50,
    guidance: float = 7.5,
    seed: Optional[int] = None,
    lora_weights: Optional[Iterable[str]] = None,
    lora_scale: float = 0.85,
    width: int = 1920,
    height: int = 1080,
    high_quality: bool = True,
    hollywood_mode: bool = True,
) -> str:
    """Generate Hollywood-quality images using WAN-AI 2.2 - M4 Pro 48GB Optimized."""
    
    device = pick_device()
    dtype = torch.float32  # Force float32 for M4 Pro stability
    
    console.log(f"[cyan]WAN-AI Hollywood Image Generation on {device}[/]")
    
    # Hollywood enhancement to prompt
    if hollywood_mode:
        enhanced_prompt = (
            f"{prompt}, cinematic composition, Hollywood film quality, "
            "professional cinematography, dramatic lighting, photorealistic, "
            "8K resolution, IMAX quality, award-winning photography, "
            "depth of field, film grain, color graded, epic scale"
        )
        
        enhanced_negative = (
            f"{negative}, low quality, amateur, unprofessional, poor composition, "
            "bad lighting, blurry, out of focus, overexposed, underexposed, "
            "jpeg artifacts, watermark, signature, text, logo, CGI, cartoon, "
            "anime, sketch, drawing, painting, illustration, 3D render"
        )
    else:
        enhanced_prompt = f"{prompt}, high quality, professional"
        enhanced_negative = negative or "low quality, blurry, amateur"
    
    console.log(f"[cyan]Prompt: {enhanced_prompt[:100]}...[/]")
    
    with Progress() as progress:
        load_task = progress.add_task("[cyan]Loading WAN-AI 2.2...", total=100)
        
        # Determine which model to use based on quality needs
        if high_quality and width >= 1920:
            # Use XL model for highest quality at high resolutions
            actual_model = WANAI_IMAGE_MODEL_XL
            console.log("[green]Using WAN-AI 2.2 XL for maximum quality[/]")
        else:
            actual_model = model_id
        
        # Load WAN-AI with M4 Pro optimizations
        loader_kwargs = {
            "torch_dtype": dtype,
            "use_safetensors": True,
            "low_cpu_mem_usage": False,  # We have 48GB
            "add_watermarker": False,  # No watermarks for professional output
        }
        
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(
                actual_model,
                **loader_kwargs,
            )
        except Exception as err:
            console.log(f"[yellow]Falling back to standard model: {err}[/]")
            pipe = AutoPipelineForText2Image.from_pretrained(
                WANAI_IMAGE_MODEL_ID,
                **loader_kwargs,
            )
        
        progress.update(load_task, advance=50)
        
        pipe = pipe.to(device)
        
        # Hollywood-quality scheduler
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
            solver_order=3 if high_quality else 2,
            thresholding=True,
            sample_max_value=1.0,
        )
        
        # M4 Pro memory optimizations
        if device.type == "mps":
            pipe.enable_attention_slicing("auto")
            pipe.enable_vae_slicing()
            
            # Enable tiling for 4K+ resolutions
            if width >= 3840 or height >= 2160:
                pipe.enable_vae_tiling()
                console.log("[yellow]VAE tiling enabled for 4K resolution[/]")
        
        progress.update(load_task, advance=25)
        
        # Load LoRAs for character consistency
        if lora_weights:
            _load_loras(pipe, lora_weights, lora_scale)
        
        progress.update(load_task, advance=25)
    
    # Setup generation
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu" if device.type == "mps" else device)
        generator.manual_seed(seed)
    
    # Hollywood-quality generation parameters
    if high_quality:
        actual_steps = max(50, steps)  # Minimum 50 steps for Hollywood quality
        actual_guidance = max(7.0, guidance)
    else:
        actual_steps = steps
        actual_guidance = guidance
    
    console.log(f"[cyan]Generating {width}x{height} Hollywood image ({actual_steps} steps)[/]")
    
    with Progress() as progress:
        gen_task = progress.add_task("[green]Rendering image...", total=actual_steps)
        
        # Custom callback for progress
        def callback(pipe, i, t, callback_kwargs):
            progress.update(gen_task, advance=1)
            return callback_kwargs
        
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                warnings.filterwarnings("ignore", category=UserWarning)
                
                # WAN-AI generation with Hollywood parameters
                generation_kwargs = {
                    "prompt": enhanced_prompt,
                    "negative_prompt": enhanced_negative,
                    "num_inference_steps": actual_steps,
                    "guidance_scale": actual_guidance,
                    "width": width,
                    "height": height,
                    "generator": generator,
                    "output_type": "pil",
                    "callback": callback if high_quality else None,
                    "callback_steps": 1 if high_quality else None,
                }
                
                # Add Hollywood-specific parameters if supported
                pipe_params = pipe.__call__.__code__.co_varnames
                if "guidance_rescale" in pipe_params:
                    generation_kwargs["guidance_rescale"] = 0.7  # Better color
                if "eta" in pipe_params:
                    generation_kwargs["eta"] = 0.0  # Deterministic for consistency
                
                result = pipe(**{k: v for k, v in generation_kwargs.items() 
                               if k in pipe_params or k in ["prompt", "negative_prompt", 
                                                           "num_inference_steps", "guidance_scale",
                                                           "width", "height", "generator", 
                                                           "output_type", "callback", "callback_steps"]})
                
                # Get the image
                if isinstance(result, list):
                    image = result[0]
                elif hasattr(result, "images"):
                    image = result.images[0]
                else:
                    image = result
                
        except Exception as err:
            console.log(f"[red]Error during WAN-AI generation: {err}[/]")
            console.log("[yellow]Attempting with fallback settings...[/]")
            
            # Fallback with reduced settings
            result = pipe(
                prompt=enhanced_prompt,
                negative_prompt=enhanced_negative,
                num_inference_steps=30,
                guidance_scale=7.0,
                width=min(1280, width),
                height=min(720, height),
                generator=generator,
                output_type="pil",
            )
            image = result.images[0] if hasattr(result, "images") else result[0]
    
    # Verify image quality
    if not _verify_image_not_black(image):
        console.log("[red]WARNING: Generated image appears to be black![/]")
        console.log("[yellow]Retrying with different parameters...[/]")
        
        # Retry with different settings
        result = pipe(
            prompt=prompt,  # Simpler prompt
            negative_prompt="",
            num_inference_steps=25,
            guidance_scale=5.0,
            width=1024,
            height=576,
            generator=torch.Generator(device="cpu").manual_seed(seed + 1 if seed else 42),
            output_type="pil",
        )
        image = result.images[0] if hasattr(result, "images") else result[0]
    
    # Save with maximum quality
    output_path = Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as PNG for lossless quality
    image.save(
        output_path.as_posix(), 
        format="PNG", 
        compress_level=1,  # Minimal compression for quality
        optimize=False  # No optimization to preserve quality
    )
    
    # Verify saved image
    saved_check = _verify_image_not_black(Image.open(output_path))
    if saved_check:
        console.log(f"[green]✓ Hollywood image saved[/] → {output_path}")
    else:
        console.log(f"[red]✗ WARNING: Saved image may be corrupted![/] → {output_path}")
    
    # Cleanup
    del pipe
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    
    return output_path.as_posix()


# Main entry point
def generate_image(
    prompt: str,
    out_path: str | Path,
    negative: str = "",
    model_id: str = WANAI_IMAGE_MODEL_ID,
    steps: int = 50,
    guidance: float = 7.5,
    seed: Optional[int] = None,
    lora_weights: Optional[Iterable[str]] = None,
    lora_scale: float = 0.85,
    width: int = 1920,
    height: int = 1080,
    high_quality: bool = True,
    cinematic_mode: bool = True,
) -> str:
    """Generate images using WAN-AI exclusively - Hollywood quality."""
    
    return wanai_hollywood_image(
        prompt=prompt,
        out_path=out_path,
        negative=negative,
        model_id=model_id,
        steps=steps,
        guidance=guidance,
        seed=seed,
        lora_weights=lora_weights,
        lora_scale=lora_scale,
        width=width,
        height=height,
        high_quality=high_quality,
        hollywood_mode=cinematic_mode,
    )