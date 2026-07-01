"""Dataset and dataloader helpers for the released H3Former package."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import scipy.io
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, SequentialSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _read_pairs(path: Path) -> dict[int, str]:
    pairs: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            left, right = line.strip().split(maxsplit=1)
            pairs[int(left)] = right
    return pairs


def _read_int_pairs(path: Path) -> dict[int, int]:
    pairs: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            left, right = line.strip().split(maxsplit=1)
            pairs[int(left)] = int(right)
    return pairs


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file is missing: {path}")
    return path


def _require_dir(path: Path) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"Required dataset directory is missing: {path}")
    return path


class ImageSamples(Dataset):
    def __init__(self, samples: Iterable[tuple[Path, int]], transform=None, target_transform=None):
        self.samples = list(samples)
        self.transform = transform
        self.target_transform = target_transform
        if not self.samples:
            raise RuntimeError("Dataset split contains no image samples.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, target = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, torch.tensor(target, dtype=torch.long)


class CUB(ImageSamples):
    """CUB-200-2011 dataset loader."""

    def __init__(self, root: str | Path, train: bool = True, transform=None, target_transform=None):
        root = Path(root)
        dataset_root = root if root.name == "CUB_200_2011" or (root / "images.txt").is_file() else root / "CUB_200_2011"
        images_root = _require_dir(dataset_root / "images")
        image_paths = _read_pairs(_require_file(dataset_root / "images.txt"))
        labels = _read_int_pairs(_require_file(dataset_root / "image_class_labels.txt"))
        split = _read_int_pairs(_require_file(dataset_root / "train_test_split.txt"))
        expected = 1 if train else 0
        samples = [
            (images_root / image_paths[image_id], labels[image_id] - 1)
            for image_id in sorted(image_paths)
            if split[image_id] == expected
        ]
        super().__init__(samples, transform=transform, target_transform=target_transform)


class Dogs(ImageSamples):
    """Stanford Dogs dataset loader."""

    def __init__(self, root: str | Path, train: bool = True, transform=None, target_transform=None):
        root = Path(root)
        dataset_root = root if "dog" in root.name.lower() or (root / "Images").is_dir() else root / "Dogs"
        images_root = _require_dir(dataset_root / "Images")
        split_name = "train_list.mat" if train else "test_list.mat"
        mat_path = _require_file(dataset_root / split_name)
        loaded = scipy.io.loadmat(mat_path)
        annotations = [item[0][0] for item in loaded["annotation_list"]]
        labels = [int(item[0]) - 1 for item in loaded["labels"]]
        samples = [(images_root / f"{annotation}.jpg", label) for annotation, label in zip(annotations, labels)]
        super().__init__(samples, transform=transform, target_transform=target_transform)


class OxfordFlowers(ImageSamples):
    """Oxford Flowers dataset loader for train/test class folders."""

    def __init__(self, root: str | Path, train: bool = True, transform=None, target_transform=None):
        root = Path(root)
        dataset_root = root if "flower" in root.name.lower() or (root / "train").is_dir() or (root / "test").is_dir() else root / "flowers"
        split_root = _require_dir(dataset_root / ("train" if train else "test"))
        class_dirs = sorted((path for path in split_root.iterdir() if path.is_dir()), key=lambda path: int(path.name))
        samples: list[tuple[Path, int]] = []
        for label, class_dir in enumerate(class_dirs):
            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() in IMG_EXTENSIONS:
                    samples.append((image_path, label))
        super().__init__(samples, transform=transform, target_transform=target_transform)


class NABirds(ImageSamples):
    """NA-Birds dataset loader."""

    def __init__(self, root: str | Path, train: bool = True, transform=None, target_transform=None):
        root = Path(root)
        root_name = root.name.lower().replace("_", "-")
        dataset_root = root if root_name in {"na-birds", "nabirds"} or (root / "images.txt").is_file() else root / "nabirds"
        images_root = _require_dir(dataset_root / "images")
        image_paths = _read_pairs(_require_file(dataset_root / "images.txt"))
        raw_labels = _read_int_pairs(_require_file(dataset_root / "image_class_labels.txt"))
        split = _read_int_pairs(_require_file(dataset_root / "train_test_split.txt"))
        label_map = {label: idx for idx, label in enumerate(sorted(set(raw_labels.values())))}
        expected = 1 if train else 0
        samples = [
            (images_root / image_paths[image_id], label_map[raw_labels[image_id]])
            for image_id in sorted(image_paths)
            if split[image_id] == expected
        ]
        super().__init__(samples, transform=transform, target_transform=target_transform)


DATASETS = {
    "cub": CUB,
    "dogs": Dogs,
    "flowers": OxfordFlowers,
    "nabirds": NABirds,
}


def build_transforms(config: dict[str, Any]):
    dataset = config["dataset"]
    image_size = int(dataset.get("image_size", 448))
    resize = int(dataset.get("resize", image_size / 0.75))
    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    train_transform = transforms.Compose(
        [
            transforms.Resize((resize, resize), InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(image_size, padding=0),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((resize, resize), InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def build_dataset(config: dict[str, Any], train: bool, transform=None) -> Dataset:
    dataset_cfg = config["dataset"]
    name = str(dataset_cfg["name"]).lower()
    if name not in DATASETS:
        raise KeyError(f"Unsupported dataset: {name}")
    return DATASETS[name](dataset_cfg["root"], train=train, transform=transform)


def build_eval_loader(config: dict[str, Any]) -> DataLoader:
    _, eval_transform = build_transforms(config)
    dataset = build_dataset(config, train=False, transform=eval_transform)
    eval_cfg = config.get("eval", {})
    return DataLoader(
        dataset,
        sampler=SequentialSampler(dataset),
        batch_size=int(eval_cfg.get("batch_size", 16)),
        num_workers=int(eval_cfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
