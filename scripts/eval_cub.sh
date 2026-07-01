#!/usr/bin/env bash
set -euo pipefail
python h3former/engine/evaluate.py --config configs/cub.yaml --checkpoint checkpoints/cub/h3former_cub.pth
