SHELL := /bin/bash

# Virtual environment setup
venv:
	python3 -m venv .venv && source .venv/bin/activate && pip install -U pip wheel && pip install -r requirements.txt

# LoRA training for character consistency
train-lora:
	source .venv/bin/activate && python -m studio.train_lora --config configs/lora_train.yaml

# WAN-AI Quick Test (1 minute, ~30-40 min render)
test:
	source .venv/bin/activate && python -m studio.cli --config configs/wanai_quick_test.yaml

# WAN-AI 5-Minute Balanced Production (~2-2.5 hours)
balanced:
	source .venv/bin/activate && python -m studio.cli --config configs/wanai_5min_balanced.yaml

# WAN-AI Hollywood Production (20 minutes, ~7-10 hours)
hollywood:
	source .venv/bin/activate && python -m studio.cli --config configs/wanai_hollywood.yaml

# WAN-AI 4K Master (3 minutes, ~5-6 hours)
4k:
	source .venv/bin/activate && python -m studio.cli --config configs/wanai_4k_master.yaml

# Original dinosaur island preset (now uses WAN-AI)
run-dino:
	source .venv/bin/activate && python -m studio.cli --config configs/dino_island.yaml

# Clean output directories
clean:
	rm -rf runs/wanai_test runs/wanai_5min_balanced runs/wanai_hollywood runs/wanai_4k_master

# Clean all runs
clean-all:
	rm -rf runs/

# Show GPU/MPS status
check-gpu:
	source .venv/bin/activate && python -c "import torch; print(f'MPS Available: {torch.backends.mps.is_available()}'); print(f'MPS Built: {torch.backends.mps.is_built()}')"

# Install with M4 Pro optimizations
install-m4:
	bash setup_m4_pro.sh

# Help
help:
	@echo "WAN-AI Hollywood Video Studio Commands:"
	@echo "  make venv         - Create virtual environment"
	@echo "  make install-m4   - Install with M4 Pro optimizations"
	@echo "  make train-lora   - Train LoRA models for characters"
	@echo "  make test         - Quick 1-minute test (~30-40 min)"
	@echo "  make balanced     - 5-minute balanced quality (~2-2.5 hrs)"
	@echo "  make hollywood    - 20-minute Hollywood production (~7-10 hrs)"
	@echo "  make 4k           - 3-minute 4K master (~5-6 hrs)"
	@echo "  make clean        - Clean WAN-AI output directories"
	@echo "  make check-gpu    - Check MPS/GPU availability"

.PHONY: venv train-lora test balanced hollywood 4k run-dino clean clean-all check-gpu install-m4 help

# Default target
.DEFAULT_GOAL := help