#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Checking Homebrew dependencies"
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Installing ffmpeg via Homebrew..."
  brew install ffmpeg
fi
if ! command -v convert >/dev/null 2>&1; then
  echo "Installing ImageMagick via Homebrew..."
  brew install imagemagick
fi
if ! command -v git >/dev/null 2>&1; then
  echo "Installing git via Homebrew..."
  brew install git
fi

echo "[2/3] Creating Python virtual environment"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -r requirements.txt

echo "[3/3] Setup complete"
echo "Next steps:"
echo "  1. Place photos in data/hariram and data/son"
echo "  2. source .venv/bin/activate"
echo "  3. (optional) pip install accelerate && accelerate config"
echo "  4. python -m studio.train_lora --config configs/lora_train.yaml"
echo "  5. python -m studio.cli --config configs/dino_island.yaml"
