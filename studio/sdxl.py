"""Stable Diffusion XL helper with optional LoRA support."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import torch
from diffusers import StableDiffusionXLPipeline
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
    steps: int = 30,
    guidance: float = 6.5,
    seed: Optional[int] = None,
    lora_weights: Optional[Iterable[str]] = None,
    lora_scale: float = 0.8,
    width: int = 1280,
    height: int = 720,
) -> str:
    """Render a single image and save it to ``out_path``."""
    device = pick_device()
    dtype = to_dtype(device)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        add_watermarker=False,
    )
    pipe.to(device)

    if lora_weights:
        _load_loras(pipe, lora_weights, lora_scale)

    generator = torch.Generator(device=device.type)
    if seed is not None:
        generator = generator.manual_seed(seed)
    else:
        generator = None

    latents = None
    if generator is not None and device.type == "mps":
        latents = randn_tensor(
            (1, 4, height // 8, width // 8),
            generator=generator,
            device=device,
            dtype=dtype,
        )

    result = pipe(
        prompt=prompt,
        negative_prompt=negative,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
        generator=generator,
        latents=latents,
    ).images[0]

    output_path = Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path.as_posix())

    pipe.to("cpu")
    del pipe
    if device.type == "mps":
        torch.mps.empty_cache()  # type: ignore[attr-defined]

    return output_path.as_posix()
