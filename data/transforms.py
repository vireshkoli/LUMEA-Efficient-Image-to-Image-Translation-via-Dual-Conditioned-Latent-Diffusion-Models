"""Paired image transforms for pix2pix-style datasets.

Critical: geometric augmentations (flip, crop) are applied IDENTICALLY to
both the condition (edge map) and the target (real photo) to preserve spatial
alignment. Photometric augmentations are applied to the target only.

Normalization convention (must match Diffusers ControlNet expectations):
- Target image (for VAE encode): normalized to [-1, 1] via mean=0.5, std=0.5
- Condition image (ControlNet spatial input): kept in [0, 1], NOT normalized
"""

from __future__ import annotations

import random
from typing import Dict, Optional, Tuple

import torch
import torchvision.transforms.functional as TF
from PIL import Image


class PairedTransform:
    """Applies synchronized geometric augmentations to (condition, target) pairs.

    Ensures the same random crop window and flip decision is applied to both
    images, preserving pixel-level spatial correspondence.

    Args:
        image_size: Final output resolution (square).
        augment: Enable random horizontal flip and random crop.
        color_jitter: Enable color jitter on target image only.
    """

    def __init__(
        self,
        image_size: int = 512,
        augment: bool = True,
        color_jitter: bool = False,
    ):
        self.image_size = image_size
        self.augment = augment
        self.color_jitter = color_jitter
        # Crop from a slightly larger resize to allow random crop headroom
        self.resize_size = int(image_size * 1.12)

    def __call__(
        self,
        condition: Image.Image,
        target: Image.Image,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform a (condition, target) image pair.

        Returns:
            condition_tensor: [3, H, W] float in [0, 1]  — ControlNet input
            target_tensor:    [3, H, W] float in [-1, 1] — VAE encode input
        """
        # --- Shared resize ---
        condition = TF.resize(condition, (self.resize_size, self.resize_size), Image.LANCZOS)
        target = TF.resize(target, (self.resize_size, self.resize_size), Image.LANCZOS)

        if self.augment:
            # --- Shared random crop (same parameters for both) ---
            i, j, h, w = _get_random_crop_params(condition, self.image_size)
            condition = TF.crop(condition, i, j, h, w)
            target = TF.crop(target, i, j, h, w)

            # --- Shared random horizontal flip ---
            if random.random() > 0.5:
                condition = TF.hflip(condition)
                target = TF.hflip(target)
        else:
            # Deterministic center crop
            condition = TF.center_crop(condition, self.image_size)
            target = TF.center_crop(target, self.image_size)

        # --- Photometric augmentation on TARGET only ---
        if self.color_jitter and random.random() > 0.5:
            target = TF.adjust_brightness(target, 0.8 + random.random() * 0.4)
            target = TF.adjust_contrast(target, 0.8 + random.random() * 0.4)
            target = TF.adjust_saturation(target, 0.8 + random.random() * 0.4)

        # --- Convert to tensors ---
        condition_tensor = TF.to_tensor(condition)          # [3, H, W], [0, 1]
        target_tensor = TF.to_tensor(target)                # [3, H, W], [0, 1]
        # Normalize target to [-1, 1] for VAE encoding
        target_tensor = TF.normalize(target_tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        return condition_tensor, target_tensor


def _get_random_crop_params(
    image: Image.Image, output_size: int
) -> Tuple[int, int, int, int]:
    """Return (i, j, h, w) parameters for a random square crop."""
    w, h = image.size
    th = tw = output_size
    if w == tw and h == th:
        return 0, 0, h, w
    i = random.randint(0, h - th)
    j = random.randint(0, w - tw)
    return i, j, th, tw


def get_train_transforms(image_size: int = 512) -> PairedTransform:
    """Return a training PairedTransform with augmentation enabled."""
    return PairedTransform(image_size=image_size, augment=True, color_jitter=False)


def get_val_transforms(image_size: int = 512) -> PairedTransform:
    """Return a validation PairedTransform with no augmentation."""
    return PairedTransform(image_size=image_size, augment=False, color_jitter=False)
