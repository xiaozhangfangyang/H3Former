"""Evaluate an H3Former checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h3former.datasets.common import build_eval_loader  # noqa: E402
from h3former.models import build_model_from_config  # noqa: E402
from h3former.utils.checkpoint import load_checkpoint  # noqa: E402
from h3former.utils.config import load_config  # noqa: E402


@torch.no_grad()
def evaluate(config_path: str, checkpoint_path: str, device: str = "cuda") -> float:
    config = load_config(config_path)
    device = device if torch.cuda.is_available() and device.startswith("cuda") else "cpu"
    model = build_model_from_config(config).to(device)
    load_checkpoint(model, checkpoint_path, strict=True, map_location="cpu")
    model.eval()
    test_loader = build_eval_loader(config)

    correct = 0
    total = 0
    for images, labels in tqdm(test_loader, desc="Evaluate", dynamic_ncols=True):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images, 0)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += labels.numel()
    acc = 100.0 * correct / max(total, 1)
    print(f"Accuracy: {acc:.3f}")
    return acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint, args.device)


if __name__ == "__main__":
    main()
