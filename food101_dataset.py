"""Food-101 dataset loader without torchvision (avoids Jetson torch/torchvision ABI mismatch)."""

from __future__ import annotations

import hashlib
import json
import random
import tarfile
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

_URL = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
_MD5 = "85eeb15f3717b99a5da872d97d918f87"


def _md5_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def ensure_food101_downloaded(root: Union[str, Path]) -> None:
    root = Path(root)
    base = root / "food-101"
    if (base / "meta").is_dir() and (base / "images").is_dir():
        return
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "food-101.tar.gz"
    if not archive.is_file():
        print("Downloading Food-101 (several GB) ...")

        def reporthook(block_num: int, block_size: int, total_size: int) -> None:
            if total_size > 0 and block_num % 256 == 0:
                pct = min(100.0, 100.0 * (block_num * block_size) / total_size)
                print(f"\r  download: {pct:.1f}%", end="", flush=True)

        urllib.request.urlretrieve(_URL, archive, reporthook)
        print()
    digest = _md5_file(archive)
    if digest != _MD5:
        raise RuntimeError(
            f"food-101.tar.gz MD5 mismatch (got {digest}, expected {_MD5}). "
            "Delete the archive and retry."
        )
    print("Extracting Food-101 ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=root)
    print("Extract done.")


def pil_to_tensor_train(pil_img: Image.Image) -> torch.Tensor:
    pil_img = pil_img.convert("RGB")
    pil_img = pil_img.resize((64, 64), Image.BILINEAR)
    if random.random() < 0.5:
        pil_img = ImageOps.mirror(pil_img)
    x = np.asarray(pil_img, dtype=np.float32) / 255.0
    t = torch.from_numpy(x).permute(2, 0, 1)
    t = (t - 0.5) / 0.5
    return t


def pil_to_tensor_eval(pil_img: Image.Image) -> torch.Tensor:
    pil_img = pil_img.convert("RGB")
    pil_img = pil_img.resize((64, 64), Image.BILINEAR)
    x = np.asarray(pil_img, dtype=np.float32) / 255.0
    t = torch.from_numpy(x).permute(2, 0, 1)
    t = (t - 0.5) / 0.5
    return t


class Food101(Dataset):
    """Same layout as torchvision.datasets.Food101 (meta/*.json, images/<class>/*.jpg)."""

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        download: bool = False,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        self.root = Path(root)
        self.transform = transform
        self._base = self.root / "food-101"
        self._meta_dir = self._base / "meta"
        self._images_dir = self._base / "images"
        if download:
            ensure_food101_downloaded(self.root)
        if not self._meta_dir.is_dir() or not self._images_dir.is_dir():
            raise RuntimeError(
                "Food-101 not found. Use download=True or place data under "
                f"{self._base}"
            )
        meta_path = self._meta_dir / f"{split}.json"
        with open(meta_path, encoding="utf-8") as f:
            metadata = json.loads(f.read())
        self.classes = sorted(metadata.keys())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self._labels: list[int] = []
        self._paths: list[Path] = []
        for class_label, rels in metadata.items():
            idx = self.class_to_idx[class_label]
            self._labels.extend([idx] * len(rels))
            for rel in rels:
                self._paths.append(self._images_dir / f"{rel}.jpg")

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        path = self._paths[i]
        label = self._labels[i]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = pil_to_tensor_eval(image)
        return tensor, label
