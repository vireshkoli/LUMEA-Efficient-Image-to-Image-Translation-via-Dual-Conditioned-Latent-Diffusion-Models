"""Frozen SD v1.5 UNet wrapper that accepts ControlNet residual injections."""

from __future__ import annotations

from typing import List, Optional, Union

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel


class ConditionedUNet(nn.Module):
    """Wraps the Stable Diffusion UNet with ControlNet residual injection support.

    The UNet is fully frozen during LUMEA training. Only the ControlNet
    (and TextResidualFusionLayer) receives gradient updates.

    Args:
        model_id: HuggingFace SD model ID (must contain a unet subfolder).
        use_xformers: Enable memory-efficient attention (requires xformers).
        freeze: Freeze all UNet parameters. Should be True during training.
        torch_dtype: Model precision.
    """

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        use_xformers: bool = True,
        freeze: bool = True,
        torch_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.unet = UNet2DConditionModel.from_pretrained(
            model_id,
            subfolder="unet",
            torch_dtype=torch_dtype,
        )

        if use_xformers:
            self._try_enable_xformers()

        if freeze:
            self._freeze()

    def _freeze(self):
        self.unet.requires_grad_(False)

    def _try_enable_xformers(self):
        try:
            self.unet.enable_xformers_memory_efficient_attention()
            print("xformers memory-efficient attention enabled for UNet.")
        except ImportError:
            print("xformers not available. Continuing with standard attention.")

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing (lower VRAM, slower training)."""
        self.unet.enable_gradient_checkpointing()

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timestep: Union[torch.Tensor, float],
        encoder_hidden_states: torch.Tensor,
        down_block_additional_residuals: Optional[List[torch.Tensor]] = None,
        mid_block_additional_residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict the noise residual for the given noisy latents.

        Args:
            noisy_latents: [B, 4, 64, 64] noisy encoded latent.
            timestep: Diffusion timestep (scalar or [B] tensor).
            encoder_hidden_states: CLIP text embeddings [B, 77, 768].
            down_block_additional_residuals: ControlNet down-block residuals.
            mid_block_additional_residual: ControlNet mid-block residual.

        Returns:
            Predicted noise [B, 4, 64, 64].
        """
        kwargs = dict(
            sample=noisy_latents,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
        )
        if down_block_additional_residuals is not None:
            kwargs["down_block_additional_residuals"] = down_block_additional_residuals
        if mid_block_additional_residual is not None:
            kwargs["mid_block_additional_residual"] = mid_block_additional_residual

        return self.unet(**kwargs).sample
