"""Pix2Pix paired image dataset for LUMEA.

Each image file in the edges2shoes dataset is a side-by-side pair:
  - Left half (256×256): edge/condition image
  - Right half (256×256): real photo target

The dataset splits them at the center axis and applies paired transforms.
Optionally returns auto-generated CLIP text prompts (cached on first run).
"""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path
from typing import Dict, List, Optional

import requests
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from .transforms import PairedTransform, get_train_transforms, get_val_transforms

DATASET_URLS = {
    "edges2shoes": "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/edges2shoes.tar.gz",
    "edges2handbags": "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/edges2handbags.tar.gz",
    "facades": "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz",
}


class Pix2PixDataset(Dataset):
    """PyTorch Dataset for pix2pix-format side-by-side image pairs.

    Args:
        root: Path to the dataset split folder (e.g., data/edges2shoes/train).
        split: "train" or "val" — used for choosing transforms.
        transform: Optional PairedTransform instance. If None, uses defaults.
        max_samples: If set, limit to this many samples (for demo runs).
        return_text_prompt: If True, includes a text prompt in each sample.
        prompt_cache_path: JSON file where CLIP prompts are cached.
        condition_side: "left" or "right" — which half is the edge/condition.
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[PairedTransform] = None,
        max_samples: Optional[int] = None,
        return_text_prompt: bool = False,
        prompt_cache_path: Optional[str] = None,
        condition_side: str = "left",
    ):
        self.root = Path(root)
        self.split = split
        self.condition_side = condition_side
        self.return_text_prompt = return_text_prompt

        if transform is None:
            transform = get_train_transforms() if split == "train" else get_val_transforms()
        self.transform = transform

        # Collect all image paths
        self.image_paths: List[Path] = sorted(
            p
            for p in self.root.iterdir()
            if p.suffix.lower() in self.IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise FileNotFoundError(
                f"No images found in {self.root}. "
                "Run: python main.py download --dataset edges2shoes"
            )

        if max_samples is not None:
            self.image_paths = self.image_paths[:max_samples]

        # Load CLIP prompt cache if needed
        self.prompt_cache: Dict[str, str] = {}
        if return_text_prompt and prompt_cache_path and Path(prompt_cache_path).exists():
            with open(prompt_cache_path) as f:
                self.prompt_cache = json.load(f)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")

        # Split side-by-side image at center
        w, h = image.size
        mid = w // 2
        if self.condition_side == "left":
            condition_img = image.crop((0, 0, mid, h))
            target_img = image.crop((mid, 0, w, h))
        else:
            target_img = image.crop((0, 0, mid, h))
            condition_img = image.crop((mid, 0, w, h))

        condition_tensor, target_tensor = self.transform(condition_img, target_img)

        sample = {
            "condition": condition_tensor,   # [3, H, W], [0, 1]
            "target": target_tensor,          # [3, H, W], [-1, 1]
            "image_path": str(path),
        }

        if self.return_text_prompt:
            sample["text_prompt"] = self.prompt_cache.get(
                str(path), "a photo of a shoe, high quality, realistic"
            )

        return sample


def download_edges2shoes(data_root: str = "data", dataset: str = "edges2shoes") -> None:
    """Download and extract a pix2pix dataset.

    Args:
        data_root: Directory to extract into (creates data_root/dataset/).
        dataset: Name of the dataset (see DATASET_URLS).
    """
    if dataset not in DATASET_URLS:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {list(DATASET_URLS)}")

    url = DATASET_URLS[dataset]
    out_dir = Path(data_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    archive_path = out_dir / f"{dataset}.tar.gz"
    dataset_dir = out_dir / dataset

    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        print(f"Dataset already exists at {dataset_dir}. Skipping download.")
        return

    # Download with progress bar
    print(f"Downloading {dataset} from {url} ...")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))

    with open(archive_path, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dataset
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    # Extract
    print(f"Extracting to {out_dir} ...")
    with tarfile.open(archive_path) as tar:
        tar.extractall(out_dir)

    archive_path.unlink()  # Remove tar after extraction
    print(f"Done. Dataset available at {dataset_dir}")


def build_clip_prompt_cache(
    dataset_root: str,
    output_path: str,
    clip_prompt_generator,
    batch_size: int = 32,
) -> None:
    """Pre-generate and cache CLIP text prompts for all images in a split.

    Args:
        dataset_root: Path to the split folder (e.g., data/edges2shoes/train).
        output_path: Where to save the JSON cache.
        clip_prompt_generator: A CLIPPromptGenerator instance.
        batch_size: Number of images processed per batch.
    """
    root = Path(dataset_root)
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in extensions)

    cache: Dict[str, str] = {}
    print(f"Generating CLIP prompts for {len(paths)} images...")

    for path in tqdm(paths, desc="CLIP prompts"):
        image = Image.open(path).convert("RGB")
        # Extract target (right half) for CLIP classification
        w, h = image.size
        target = image.crop((w // 2, 0, w, h))
        prompt = clip_prompt_generator.generate_prompt(target)
        cache[str(path)] = prompt

    with open(output_path, "w") as f:
        json.dump(cache, f, indent=2)

    print(f"Saved {len(cache)} prompts to {output_path}")
