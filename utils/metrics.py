"""Quantitative evaluation metrics for LUMEA: SSIM, PSNR, LPIPS."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _pil_to_uint8(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB")).astype(np.uint8)


def compute_ssim(pred: Image.Image, target: Image.Image) -> float:
    """Structural Similarity Index between two PIL images.

    Range: [-1, 1], higher is better. Typical good results: >0.7.
    """
    pred_arr = _pil_to_uint8(pred)
    target_arr = _pil_to_uint8(target)
    score = structural_similarity(
        pred_arr,
        target_arr,
        channel_axis=2,
        data_range=255,
    )
    return float(score)


def compute_psnr(pred: Image.Image, target: Image.Image) -> float:
    """Peak Signal-to-Noise Ratio between two PIL images.

    Range: [0, ∞) dB, higher is better. Typical good results: >25 dB.
    """
    pred_arr = _pil_to_uint8(pred)
    target_arr = _pil_to_uint8(target)
    score = peak_signal_noise_ratio(target_arr, pred_arr, data_range=255)
    return float(score)


def compute_lpips(
    pred: torch.Tensor,
    target: torch.Tensor,
    lpips_model,
) -> float:
    """Learned Perceptual Image Patch Similarity (LPIPS).

    Args:
        pred: Tensor [B, 3, H, W] or [3, H, W] in [-1, 1].
        target: Same shape and range.
        lpips_model: Pre-loaded lpips.LPIPS(net='alex') instance.

    Returns:
        Scalar float. Range [0, 1], lower is better (0 = identical).
    """
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    if target.ndim == 3:
        target = target.unsqueeze(0)
    with torch.no_grad():
        score = lpips_model(pred.float(), target.float())
    return float(score.mean().item())


class MetricsTracker:
    """Accumulates per-sample metrics and computes aggregate statistics."""

    def __init__(self):
        self.metrics: Dict[str, List[float]] = defaultdict(list)

    def update(self, metric_name: str, value: float) -> None:
        self.metrics[metric_name].append(value)

    def update_batch(self, metric_dict: Dict[str, float]) -> None:
        for k, v in metric_dict.items():
            self.update(k, v)

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {
            k: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v)),
                "min": float(np.min(v)),
                "max": float(np.max(v)),
                "count": len(v),
            }
            for k, v in self.metrics.items()
        }

    def reset(self) -> None:
        self.metrics.clear()

    def __repr__(self) -> str:
        lines = []
        for k, stats in self.summary().items():
            lines.append(f"  {k}: mean={stats['mean']:.4f} ± {stats['std']:.4f}")
        return "MetricsTracker(\n" + "\n".join(lines) + "\n)"
