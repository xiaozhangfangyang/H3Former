#!/usr/bin/env bash
set -euo pipefail
python h3former/engine/evaluate.py --config configs/nabirds.yaml --checkpoint checkpoints/nabirds/h3former_nabirds.pth
