#!/usr/bin/env bash
set -euo pipefail
python h3former/engine/evaluate.py --config configs/dogs.yaml --checkpoint checkpoints/dogs/h3former_dogs.pth
