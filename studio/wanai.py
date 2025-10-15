"""WANAI 2.2 image generation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional
import warnings

import torch
from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler
from PIL import Image
from rich.console import Console

from studio.devices import pick_device, to_dtype

console = Console()


WANAI_IMAGE_MODEL_ID = "wanai/wanai-2.2"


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
    """Load LoRA weights if they exist."""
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
    model_id: str = WANAI_IMAGE_MODEL_ID,
    steps: int = 40,
    guidance: float = 7.5,
    seed: Optional[int] = None,
    lora_weights: Optional[Iterable[str]] = None,
    lora_scale: float = 0.80,
    width: int = 1024,
    height: int = 1024,
    high_quality: bool = True,
    cinematic_mode: bool = True,
) -> str:
    """Generate an image using WANAI 2.2."""

    device = pick_device()
    dtype = to_dtype(device)

    if device.type == "mps" and dtype == torch.float16:
        console.log("[yellow]Note: Using float16 on MPS. If you get black images, set dtype to float32[/]")

    console.log(f"[cyan]Generating image on {device} with dtype {dtype}[/]")

    enhanced_prompt = f"{prompt}, cinematic, photorealistic, high quality" if cinematic_mode else prompt
    console.log(f"[cyan]Prompt: {enhanced_prompt[:100]}...[/]")

    loader_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
    }

    if dtype == torch.float16:
        loader_kwargs["variant"] = "fp16"

    try:
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            **loader_kwargs,
        )
    except Exception as err:
        console.log(f"[yellow]Failed to load WANAI with fp16 variant, retrying without: {err}[/]")
        loader_kwargs.pop("variant", None)
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            **loader_kwargs,
        )

    pipe = pipe.to(device)

    if high_quality:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
        )

    pipe.enable_vae_slicing()

    if width >= 1536 or height >= 1536:
        pipe.enable_vae_tiling()

    if device.type == "mps":
        pipe.enable_attention_slicing("auto")

    if lora_weights:
        _load_loras(pipe, lora_weights, lora_scale)

    generator = None
    if seed is not None:
        if device.type == "mps":
            generator = torch.Generator(device="cpu").manual_seed(seed)
        else:
            generator = torch.Generator(device=device).manual_seed(seed)

    console.log(f"[cyan]Generating {width}x{height} image ({steps} steps, guidance {guidance})[/]")

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)

            result = pipe(
                prompt=enhanced_prompt,
                negative_prompt=negative,
                num_inference_steps=steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                generator=generator,
                output_type="pil",
            ).images[0]

        if not _verify_image_not_black(result):
            console.log("[red]WARNING: Generated image appears to be black![/]")
            console.log("[yellow]Troubleshooting tips:[/]")
            console.log("  1. Try using fewer steps (20-30)")
            console.log("  2. Try different guidance scale (6.0-8.0)")
            console.log("  3. Simplify the prompt")
            console.log("  4. Check if MPS is having issues (try CPU)")

    except Exception as err:
        console.log(f"[red]Error during WANAI generation: {err}[/]")
        console.log("[yellow]Attempting generation with fallback settings...[/]")
        result = pipe(
            prompt=enhanced_prompt,
            negative_prompt=negative,
            num_inference_steps=min(20, steps),
            guidance_scale=7.0,
            width=min(768, width),
            height=min(768, height),
            generator=generator,
            output_type="pil",
        ).images[0]

    output_path = Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result.save(output_path.as_posix(), format="PNG", compress_level=1)

    saved_check = _verify_image_not_black(Image.open(output_path))
    if saved_check:
        console.log(f"[green]✓ Image saved successfully[/] → {output_path}")
    else:
        console.log(f"[red]✗ WARNING: Saved image is black![/] → {output_path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

    return output_path.as_posix()
