# YouTube Video Studio — Dinosaur Island Adventure Preset

Create a high-quality 20-minute YouTube episode starring you and your son on a cinematic "Dinosaur Island" journey. This repository bundles everything you need on macOS (Apple Silicon ready):

- **LoRA Training (WANAI 2.2)** to learn your faces from 15–40 photos each.
- **Story Planning + Script Writing** that turns a single prompt into chapters and narration beats.
- **Image Generation (WANAI 2.2 + LoRA)** for realistic visuals that keep identities consistent.
- **Animation (WANAI 2.2 motion with Ken Burns fallback)** to turn stills into moving video clips.
- **Narration (Coqui XTTS or macOS `say`)**, background music ducking, captions, and YouTube chapters.
- **Preset YAML** so one command renders the entire "Father & Son — Dinosaur Island Adventure" film.

## Quick Start

```bash
# 1) Install system packages (macOS / Homebrew)
brew install ffmpeg imagemagick git

# 2) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -r requirements.txt

# 3) (Optional but recommended) configure Accelerate for WANAI 2.2 video diffusion
pip install accelerate
accelerate config  # choose single-device, MPS, fp16 on Apple Silicon
```

## Train LoRAs for You and Your Son

1. Collect 15–40 high-quality photos for each person (varied angles, lighting, full and close shots).
2. Place them in:
   - `data/hariram/`
   - `data/son/`
3. Train LoRAs:

```bash
source .venv/bin/activate
python -m studio.train_lora --config configs/lora_train.yaml
```

This produces:
- `models/lora/hariram.safetensors`
- `models/lora/son.safetensors`

## Generate the 20-Minute Dinosaur Island Adventure

After training completes, render the full episode:

```bash
source .venv/bin/activate
python -m studio.cli --config configs/dino_island.yaml
```

Outputs are written to `runs/dino_island_ep1/final/`:
- `final.mp4` – finished 20-minute film
- `captions.srt` – subtitles ready for YouTube
- `chapters.txt` – timestamps for the video description

If WANAI 2.2 motion is unavailable, the pipeline automatically falls back to cinematic Ken Burns animations so the render still completes.

## Customize the Story

Edit `configs/dino_island.yaml` to adjust:
- Prompt wording and tone
- Duration (`minutes`)
- Resolution (`width`/`height`)
- Frame rate (`fps`)
- Music track path
- LoRA paths and scale (`lora`, `lora_scale`)
- Diffusion quality settings (`steps`, `guidance`, `negative` prompt)

## Helpful Commands

```bash
# Reinstall dependencies after modifying requirements
make venv

# Re-run LoRA training
make train-lora

# Re-render the Dinosaur Island preset
make run-dino
```

For 1080p quality, increase width/height and diffusion settings:

```bash
python -m studio.cli --config configs/dino_island.yaml --width 1920 --height 1080 --steps 40 --guidance 7.0
```

Remember to keep photos private and respect the likeness of everyone involved when sharing generated content.
