#!/usr/bin/env bash
set -euo pipefail
python h3former/engine/evaluate.py --config configs/flowers.yaml --checkpoint checkpoints/flowers/h3former_flowers.pth
