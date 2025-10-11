SHELL := /bin/bash

venv:
python3 -m venv .venv && source .venv/bin/activate && pip install -U pip wheel && pip install -r requirements.txt

train-lora:
source .venv/bin/activate && python -m studio.train_lora --config configs/lora_train.yaml

run-dino:
source .venv/bin/activate && python -m studio.cli --config configs/dino_island.yaml
