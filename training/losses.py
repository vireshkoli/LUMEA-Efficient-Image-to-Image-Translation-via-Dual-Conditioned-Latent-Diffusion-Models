"""Loss functions for LUMEA training.

Primary loss: LatentMSELoss — standard DDPM noise prediction objective.
  L = E[ || epsilon - epsilon_theta(z_t, t, c) ||^2 ]
  where epsilon is the actual noise added and epsilon_theta is the model's
  prediction. This operates in the *noise prediction* space, not image space.

Optional: PerceptualLoss — VGG16 feature-space loss for image-space quality.
  Applied only at validation (decoding every training step is too slow).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class LatentMSELoss(nn.Module):
    """MSE between predicted noise and actual noise in latent space.

    This is the standard training objective for diffusion models (DDPM/DDIM).
    """

    def forward(
        self, noise_pred: torch.Tensor, noise_target: torch.Tensor
    ) -> torch.Tensor:
        return F.mse_loss(noise_pred.float(), noise_target.float(), reduction="mean")


class PerceptualLoss(nn.Module):
    """VGG16 perceptual loss for image-space quality assessment.

    Computes feature-space distance at relu2_2 and relu3_3 layers.
    Inputs must be in [-1, 1] range, shape [B, 3, H, W].

    Recommended usage: validation only — decoding VAE latents is expensive.

    Args:
        layers: VGG layer names to use for feature extraction.
        device: Target device.
        weight: Overall loss weight.
    """

    VGG_LAYER_MAP = {
        "relu1_2": 4,
        "relu2_2": 9,
        "relu3_3": 16,
        "relu4_3": 23,
    }

    def __init__(
        self,
        layers: Tuple[str, ...] = ("relu2_2", "relu3_3"),
        device: str = "cuda",
        weight: float = 1.0,
    ):
        super().__init__()
        self.weight = weight
        self.layer_indices = [self.VGG_LAYER_MAP[l] for l in layers]

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        vgg_feats = vgg.features
        vgg_feats.eval()
        for p in vgg_feats.parameters():
            p.requires_grad_(False)

        # Build sub-networks up to each target layer
        self.slices: nn.ModuleList = nn.ModuleList()
        prev_idx = 0
        for idx in self.layer_indices:
            self.slices.append(nn.Sequential(*list(vgg_feats.children())[prev_idx : idx + 1]))
            prev_idx = idx + 1

        self.to(device)

        # ImageNet normalization for [-1, 1] → VGG expected range
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _normalize_vgg(self, x: torch.Tensor) -> torch.Tensor:
        # [-1, 1] → [0, 1] → ImageNet normalized
        x = (x + 1.0) / 2.0
        return (x - self.mean) / self.std

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        pred_n = self._normalize_vgg(pred.float())
        target_n = self._normalize_vgg(target.float())

        loss = torch.tensor(0.0, device=pred.device)
        x_pred, x_tgt = pred_n, target_n
        for layer_slice in self.slices:
            x_pred = layer_slice(x_pred)
            x_tgt = layer_slice(x_tgt)
            loss = loss + F.mse_loss(x_pred, x_tgt.detach())

        return loss * self.weight


class CombinedLoss(nn.Module):
    """Weighted sum of LatentMSELoss and optional PerceptualLoss.

    Args:
        latent_weight: Weight for the primary latent noise MSE loss.
        perceptual_weight: Weight for the perceptual loss. Set to 0 to disable.
        device: Device for perceptual loss VGG model.
    """

    def __init__(
        self,
        latent_weight: float = 1.0,
        perceptual_weight: float = 0.0,
        device: str = "cuda",
    ):
        super().__init__()
        self.latent_weight = latent_weight
        self.latent_loss = LatentMSELoss()

        self.perceptual_weight = perceptual_weight
        if perceptual_weight > 0:
            self.perceptual_loss = PerceptualLoss(device=device, weight=perceptual_weight)
        else:
            self.perceptual_loss = None

    def forward(
        self,
        noise_pred: torch.Tensor,
        noise_target: torch.Tensor,
        pred_image: Optional[torch.Tensor] = None,
        target_image: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute combined loss.

        Returns:
            (total_loss, loss_dict) where loss_dict has per-component values.
        """
        latent_l = self.latent_loss(noise_pred, noise_target)
        total = self.latent_weight * latent_l
        loss_dict = {"latent_mse": latent_l.item()}

        if (
            self.perceptual_loss is not None
            and pred_image is not None
            and target_image is not None
        ):
            perc_l = self.perceptual_loss(pred_image, target_image)
            total = total + perc_l
            loss_dict["perceptual"] = perc_l.item()

        loss_dict["total"] = total.item()
        return total, loss_dict
