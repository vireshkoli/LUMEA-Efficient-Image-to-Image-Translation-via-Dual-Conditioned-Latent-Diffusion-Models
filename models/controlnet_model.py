"""LUMEA ControlNet model with the Dual Conditioning novelty.

Architecture overview:
  - LumeaControlNet wraps HuggingFace ControlNetModel
  - In baseline mode (dual_text_weight=0): standard ControlNet behaviour
  - In novel mode (dual_text_weight>0): TextResidualFusionLayer fuses
    CLIP text embeddings into the ControlNet mid-block residual via
    multi-head cross-attention before the residual reaches the UNet

TextResidualFusionLayer design:
  Q  = flattened mid-block spatial features  [B, 64, 1280] (8×8 locations)
  K  = CLIP text token embeddings projected  [B, 77, 1280]
  V  = same as K
  output = mid_residual + weight * reshape(MultiheadCrossAttention(Q, K, V))

Zero-initialization: the output linear projection is initialised to zeros
so that at step 0 the fusion contributes nothing, matching standard
ControlNet. The module learns to contribute progressively during training.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import ControlNetModel


class TextResidualFusionLayer(nn.Module):
    """Fuses ControlNet mid-block residual with CLIP text embeddings.

    This is LUMEA's core novelty: text conditioning injected directly into
    the spatial ControlNet residual, rather than only reaching the frozen
    UNet cross-attention layers.

    Args:
        spatial_channels: Channel count of the mid-block residual (1280 for SD v1.5).
        text_dim: Dimension of CLIP token embeddings (768 for clip-vit-base-patch32).
        num_heads: Number of attention heads.
    """

    def __init__(
        self,
        spatial_channels: int = 1280,
        text_dim: int = 768,
        num_heads: int = 8,
    ):
        super().__init__()
        self.spatial_channels = spatial_channels
        self.num_heads = num_heads
        head_dim = spatial_channels // num_heads

        # Project text embeddings from text_dim → spatial_channels for K/V
        self.text_proj = nn.Linear(text_dim, spatial_channels, bias=False)

        # Multi-head cross-attention: Q from spatial, K/V from text
        self.q_norm = nn.LayerNorm(spatial_channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=spatial_channels,
            num_heads=num_heads,
            batch_first=True,
        )
        # Layer norm after attention
        self.out_norm = nn.LayerNorm(spatial_channels)
        # Output projection — zero-initialized so contribution starts at 0
        self.out_proj = nn.Linear(spatial_channels, spatial_channels, bias=True)

        self._zero_init_output()

    def _zero_init_output(self):
        """Zero-initialise output projection (ControlNet zero-conv principle)."""
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        mid_residual: torch.Tensor,
        text_embeddings: torch.Tensor,
        weight: float = 1.0,
    ) -> torch.Tensor:
        """Fuse text information into the mid-block spatial residual.

        Args:
            mid_residual: [B, C, H, W] — ControlNet mid-block output.
            text_embeddings: [B, 77, text_dim] — CLIP token embeddings.
            weight: Blend factor. 0.0 = no fusion (baseline), 1.0 = full.

        Returns:
            Fused residual of the same shape [B, C, H, W].
        """
        if weight == 0.0:
            return mid_residual

        B, C, H, W = mid_residual.shape

        # Flatten spatial dimensions: [B, C, H, W] → [B, H*W, C]
        spatial_flat = mid_residual.flatten(2).permute(0, 2, 1)  # [B, HW, C]

        # Project text embeddings: [B, 77, text_dim] → [B, 77, C]
        text_kv = self.text_proj(text_embeddings.to(mid_residual.dtype))  # [B, 77, C]

        # Cross-attention: Q from spatial features, K/V from text tokens
        q = self.q_norm(spatial_flat)
        attn_out, _ = self.attn(q, text_kv, text_kv)  # [B, HW, C]

        # Output projection (zero-init ensures stable training start)
        out = self.out_proj(self.out_norm(attn_out))   # [B, HW, C]

        # Reshape back and add residual with blend weight
        out = out.permute(0, 2, 1).view(B, C, H, W)   # [B, C, H, W]
        return mid_residual + weight * out


class LumeaControlNet(nn.Module):
    """ControlNet wrapper with dual conditioning support.

    Loads a pretrained HuggingFace ControlNetModel and optionally attaches
    a TextResidualFusionLayer for the LUMEA dual-conditioning novelty.

    In baseline mode (dual_text_weight=0): acts exactly like standard ControlNet.
    In novel mode (dual_text_weight>0): injects CLIP text into mid-block residual.

    Args:
        controlnet_model_id: HuggingFace model ID for the base ControlNet.
        use_dual_conditioning: Whether to attach the TextResidualFusionLayer.
        text_dim: CLIP embedding dimension (768 for clip-vit-base-patch32).
        spatial_channels: Mid-block channel count (1280 for SD v1.5).
        torch_dtype: Model precision.
    """

    def __init__(
        self,
        controlnet_model_id: str = "lllyasviel/sd-controlnet-canny",
        use_dual_conditioning: bool = True,
        text_dim: int = 768,
        spatial_channels: int = 1280,
        torch_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()

        self.controlnet = ControlNetModel.from_pretrained(
            controlnet_model_id,
            torch_dtype=torch_dtype,
        )
        self.use_dual_conditioning = use_dual_conditioning

        if use_dual_conditioning:
            self.fusion_layer = TextResidualFusionLayer(
                spatial_channels=spatial_channels,
                text_dim=text_dim,
            )
            # Cast fusion layer to match ControlNet dtype
            self.fusion_layer = self.fusion_layer.to(torch_dtype)
        else:
            self.fusion_layer = None

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float],
        encoder_hidden_states: torch.Tensor,
        controlnet_cond: torch.Tensor,
        conditioning_scale: float = 1.0,
        dual_text_weight: float = 0.0,
        return_dict: bool = True,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Run ControlNet forward pass with optional dual conditioning.

        Args:
            sample: Noisy latent [B, 4, 64, 64].
            timestep: Diffusion timestep.
            encoder_hidden_states: CLIP text embeddings [B, 77, 768].
            controlnet_cond: Edge map condition [B, 3, 512, 512] in [0, 1].
            conditioning_scale: ControlNet output scale.
            dual_text_weight: 0.0 = baseline, >0 = novel fusion active.
            return_dict: Ignored; kept for API compatibility.

        Returns:
            (down_block_res_samples, mid_block_res_sample) ready for UNet.
        """
        output = self.controlnet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=controlnet_cond,
            conditioning_scale=conditioning_scale,
            return_dict=True,
        )

        down_block_res_samples = list(output.down_block_res_samples)
        mid_block_res_sample = output.mid_block_res_sample

        # Apply TextResidualFusionLayer on mid-block residual (novel mode)
        if (
            self.use_dual_conditioning
            and self.fusion_layer is not None
            and dual_text_weight > 0.0
        ):
            mid_block_res_sample = self.fusion_layer(
                mid_block_res_sample,
                encoder_hidden_states,
                weight=dual_text_weight,
            )

        return down_block_res_samples, mid_block_res_sample

    def get_trainable_parameters(self):
        """Return only parameters that should receive gradients during training."""
        params = list(self.controlnet.parameters())
        if self.fusion_layer is not None:
            params += list(self.fusion_layer.parameters())
        return params

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing to reduce VRAM at the cost of speed."""
        self.controlnet.enable_gradient_checkpointing()

    def save_pretrained(self, save_dir: str):
        """Save ControlNet and fusion layer weights to disk."""
        import os
        import torch
        os.makedirs(save_dir, exist_ok=True)
        self.controlnet.save_pretrained(save_dir)
        if self.fusion_layer is not None:
            torch.save(
                self.fusion_layer.state_dict(),
                os.path.join(save_dir, "fusion_layer.pt"),
            )

    @classmethod
    def load_pretrained(
        cls,
        save_dir: str,
        use_dual_conditioning: bool = True,
        torch_dtype: torch.dtype = torch.float16,
    ) -> "LumeaControlNet":
        """Load a saved LumeaControlNet from disk."""
        import os
        import torch
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.use_dual_conditioning = use_dual_conditioning
        model.controlnet = ControlNetModel.from_pretrained(save_dir, torch_dtype=torch_dtype)
        if use_dual_conditioning:
            model.fusion_layer = TextResidualFusionLayer().to(torch_dtype)
            fusion_path = os.path.join(save_dir, "fusion_layer.pt")
            if os.path.exists(fusion_path):
                state = torch.load(fusion_path, map_location="cpu")
                model.fusion_layer.load_state_dict(state)
        else:
            model.fusion_layer = None
        return model
