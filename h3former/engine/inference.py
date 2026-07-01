"""Single-image inference helper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h3former.models import build_model_from_config  # noqa: E402
from h3former.utils.checkpoint import load_checkpoint  # noqa: E402
from h3former.utils.config import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    size = config["dataset"].get("image_size", 448)
    resize = config["dataset"].get("resize", int(size / 0.75))
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    transform = transforms.Compose(
        [
            transforms.Resize((resize, resize), InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    image = transform(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)
    model = build_model_from_config(config).to(device)
    load_checkpoint(model, args.checkpoint, strict=True)
    model.eval()
    with torch.no_grad():
        logits = model(image, 0)
    print(int(logits.argmax(dim=-1).item()))


if __name__ == "__main__":
    main()
