"""Image I/O, preprocessing, and visualization utilities for LUMEA."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.utils import make_grid


def load_image(path: Union[str, Path], size: Optional[int] = None) -> Image.Image:
    """Load a PIL image from disk, optionally resizing to a square."""
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.LANCZOS)
    return img


def save_image(image: Union[Image.Image, np.ndarray], path: Union[str, Path]) -> None:
    """Save a PIL image or uint8 numpy array to disk."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    image.save(path)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a [-1, 1] or [0, 1] float tensor to a PIL image.

    Accepts shapes [3, H, W] or [B, 3, H, W] (takes index 0 from batch).
    """
    if tensor.ndim == 4:
        tensor = tensor[0]
    tensor = tensor.detach().cpu().float()
    # Bring from [-1, 1] to [0, 1] if needed
    if tensor.min() < -0.01:
        tensor = (tensor + 1.0) / 2.0
    tensor = tensor.clamp(0.0, 1.0)
    arr = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(image: Image.Image, normalize: bool = True) -> torch.Tensor:
    """Convert a PIL image to a float tensor.

    Args:
        normalize: If True, maps [0, 255] → [-1, 1]. If False, maps to [0, 1].

    Returns:
        Tensor of shape [3, H, W].
    """
    arr = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    if normalize:
        tensor = tensor * 2.0 - 1.0
    return tensor


def apply_canny_edge_detection(
    image: Image.Image,
    low_threshold: int = 100,
    high_threshold: int = 200,
) -> Image.Image:
    """Convert a photo to a 3-channel Canny edge map suitable for ControlNet.

    The output is a white-on-black edge image in [0, 255] uint8, replicated
    to 3 channels to match ControlNet's expected input format.
    """
    arr = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low_threshold, high_threshold)
    edges_rgb = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges_rgb)


def create_comparison_grid(
    condition: Image.Image,
    baseline_output: Image.Image,
    novel_output: Optional[Image.Image] = None,
    ground_truth: Optional[Image.Image] = None,
    labels: Optional[List[str]] = None,
    cell_size: int = 256,
    label_height: int = 24,
) -> Image.Image:
    """Create a horizontal comparison strip with optional text labels.

    Panel order: [Edge Map | Baseline | Novel | Ground Truth?]
    """
    panels: List[Image.Image] = [condition, baseline_output]
    default_labels = ["Edge Map", "Baseline"]

    if novel_output is not None:
        panels.append(novel_output)
        default_labels.append("LUMEA (Novel)")
    if ground_truth is not None:
        panels.append(ground_truth)
        default_labels.append("Ground Truth")

    if labels is None:
        labels = default_labels

    # Resize all panels to cell_size × cell_size
    panels = [p.resize((cell_size, cell_size), Image.LANCZOS) for p in panels]

    n = len(panels)
    total_width = cell_size * n
    total_height = cell_size + label_height

    grid = Image.new("RGB", (total_width, total_height), color=(240, 240, 240))
    draw = ImageDraw.Draw(grid)

    for i, (panel, label) in enumerate(zip(panels, labels)):
        x_offset = i * cell_size
        grid.paste(panel, (x_offset, label_height))
        # Center-align label text above the panel
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except OSError:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_x = x_offset + (cell_size - text_w) // 2
        draw.text((text_x, 4), label, fill=(30, 30, 30), font=font)

    return grid


def save_image_grid(
    images: Sequence[torch.Tensor],
    path: Union[str, Path],
    nrow: int = 4,
    normalize: bool = True,
) -> None:
    """Save a batch of tensors as a grid image using torchvision.utils.make_grid."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    stacked = torch.stack([t.cpu() for t in images])
    grid = make_grid(stacked, nrow=nrow, normalize=normalize, value_range=(-1, 1))
    arr = (grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
