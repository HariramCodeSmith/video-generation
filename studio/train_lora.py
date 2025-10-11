"""LoRA training wrapper around the diffusers DreamBooth example."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml
from rich.console import Console

from .utils import run

console = Console()


def ensure_diffusers_examples(repo_dir: Path) -> None:
    """Clone the diffusers repository if the DreamBooth example is missing."""
    example = repo_dir / "examples" / "dreambooth" / "train_dreambooth_lora_sdxl.py"
    if example.exists():
        return
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        run(f"git clone https://github.com/huggingface/diffusers {repo_dir.as_posix()}")
    if not example.exists():
        console.log("[red]DreamBooth example missing after clone — update the repository path[/]")
        raise SystemExit(1)


def _build_class_args(train_cfg: Dict[str, Any], out_dir: Path) -> str:
    if not bool(train_cfg.get("with_prior_preservation", True)):
        return ""
    class_dir = out_dir / "class_person"
    class_dir.mkdir(parents=True, exist_ok=True)
    args = [
        "--with_prior_preservation",
        f"--class_data_dir {class_dir.as_posix()}",
        f'--class_prompt "{train_cfg.get("class_prompt", "photo of a person")}"',
        f"--prior_loss_weight {float(train_cfg.get('prior_loss_weight', 1.0))}",
        f"--num_class_images {int(train_cfg.get('num_class_images', 200))}",
    ]
    return " ".join(args)


def _iter_people(data: Iterable[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    for item in data:
        if isinstance(item, dict):
            yield item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML training config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg: Dict[str, Any] = yaml.safe_load(handle)

    train_cfg: Dict[str, Any] = cfg["train"]
    people_cfg = list(_iter_people(cfg.get("people", [])))
    if not people_cfg:
        console.log("[red]No people defined in config[/]")
        raise SystemExit(1)

    repo_dir = Path(train_cfg.get("diffusers_repo_dir", ".deps/diffusers"))
    ensure_diffusers_examples(repo_dir)
    script = repo_dir / "examples" / "dreambooth" / "train_dreambooth_lora_sdxl.py"

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    for person in people_cfg:
        name = person["name"]
        trigger = person["trigger"]
        data_dir = Path(person["data_dir"]).expanduser().resolve()
        if not data_dir.exists():
            console.log(f"[red]Missing dataset directory:[/] {data_dir}")
            raise SystemExit(1)

        out_dir = Path(train_cfg.get("output_root", "runs/lora")) / name
        out_dir.mkdir(parents=True, exist_ok=True)

        instance_prompt = f"photo of {trigger} person"
        validation_prompt = person.get("validation_prompt", instance_prompt)
        class_args = _build_class_args(train_cfg, out_dir)

        cmd_parts = [
            "accelerate launch",
            script.as_posix(),
            f"--pretrained_model_name_or_path {train_cfg['model_id']}",
            f"--instance_data_dir {data_dir.as_posix()}",
            f'--instance_prompt "{instance_prompt}"',
            f"--resolution {int(train_cfg['resolution'])}",
            f"--train_batch_size {int(train_cfg['train_batch_size'])}",
            f"--gradient_accumulation_steps {int(train_cfg['gradient_accumulation_steps'])}",
            f"--learning_rate {float(train_cfg['learning_rate'])}",
            f"--lr_scheduler {train_cfg.get('lr_scheduler', 'constant')}",
            f"--lr_warmup_steps {int(train_cfg.get('lr_warmup_steps', 0))}",
            f"--max_train_steps {int(train_cfg['max_train_steps'])}",
            "--checkpointing_steps 200",
            f"--seed {int(train_cfg.get('seed', 42))}",
            f"--rank {int(train_cfg.get('rank', 16))}",
            "--mixed_precision fp16",
            f"--output_dir {out_dir.as_posix()}",
            f'--validation_prompt "{validation_prompt}"',
        ]
        if class_args:
            cmd_parts.append(class_args)
        cmd = " ".join(cmd_parts)

        console.rule(f"[bold green]Training LoRA for {name} (trigger: {trigger})[/]")
        run(cmd)

        source_weights = out_dir / "pytorch_lora_weights.safetensors"
        if not source_weights.exists():
            console.log("[yellow]LoRA weights not found — check training logs[/]")
            continue
        destination = Path("models/lora") / f"{name}.safetensors"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_weights.read_bytes())
        console.log(f"[green]Saved LoRA →[/] {destination}")


if __name__ == "__main__":
    main()
