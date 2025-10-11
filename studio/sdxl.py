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

    # pick device & dtype using your helpers
    device = pick_device()          # torch.device("mps") | torch.device("cuda") | torch.device("cpu")
    dtype = to_dtype(device)        # torch.float16 for mps/cuda, torch.float32 for cpu

    # Build loader kwargs; only request fp16 variant when we're actually using fp16
    loader_kwargs = dict(
        use_safetensors=True,
        torch_dtype=dtype,          # (diffusers warns to move to 'dtype' in future; this is fine)
        low_cpu_mem_usage=False,    # avoid offload_state_dict route that broke before
    )
    if dtype == torch.float16:
        loader_kwargs["variant"] = "fp16"

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        **loader_kwargs,
    )

    # Move to accelerator if available
    if device.type != "cpu":
        pipe.to(device)

    # Memory/perf tweaks (safe on MPS)
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    pipe.enable_attention_slicing()

    # Optional: load LoRA(s)
    if lora_weights:
        _load_loras(pipe, lora_weights, lora_scale)

    # Reproducibility
    generator = None
    if seed is not None:
        # torch.Generator accepts "mps"/"cuda"/"cpu" strings
        generator = torch.Generator(device=device.type).manual_seed(seed)

    # Workaround for MPS: pre-create latents for speed/stability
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

    # Clean up VRAM/Memory
    pipe.to("cpu")
    del pipe
    if device.type == "mps":
        torch.mps.empty_cache()  # type: ignore[attr-defined]

    return output_path.as_posix()
