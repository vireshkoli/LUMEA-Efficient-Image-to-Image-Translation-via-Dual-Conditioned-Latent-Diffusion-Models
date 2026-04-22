"""Baseline ControlNet image-to-image pipeline.

Loads a fine-tuned LumeaControlNet checkpoint alongside the frozen SD v1.5
backbone and runs the full denoising inference loop.

In baseline mode, the text prompt is set to an empty string (""), so the
output is determined purely by the edge map condition and the frozen UNet's
prior. This serves as the comparison baseline for the novelty evaluation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import torch
from diffusers import DDIMScheduler, StableDiffusionControlNetPipeline
from diffusers import ControlNetModel
from PIL import Image


class BaseImg2ImgPipeline:
    """Baseline inference pipeline: ControlNet with edge map only.

    Args:
        base_model_id: SD v1.5 HuggingFace model ID.
        controlnet_checkpoint: Path to a saved LumeaControlNet checkpoint
                               (a directory containing diffusion_pytorch_model.safetensors).
        device: Target device string ("cuda" or "cpu").
        use_fp16: Use float16 precision.
        num_inference_steps: DDIM denoising steps.
        guidance_scale: Classifier-free guidance scale.
        controlnet_conditioning_scale: ControlNet output contribution scale.
    """

    def __init__(
        self,
        base_model_id: str = "runwayml/stable-diffusion-v1-5",
        controlnet_checkpoint: Optional[str] = None,
        device: str = "cuda",
        use_fp16: bool = True,
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        controlnet_conditioning_scale: float = 1.0,
    ):
        self.device = device
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.controlnet_conditioning_scale = controlnet_conditioning_scale

        # Load ControlNet: from fine-tuned checkpoint or pretrained HF model
        controlnet_id = controlnet_checkpoint or "lllyasviel/sd-controlnet-canny"
        controlnet = ControlNetModel.from_pretrained(
            controlnet_id,
            torch_dtype=self.dtype,
        )

        # Build the full pipeline
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_model_id,
            controlnet=controlnet,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

        # Use DDIM scheduler for fast, high-quality inference
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

        # Memory optimizations
        self.pipe.enable_attention_slicing()
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(
        self,
        condition_image: Image.Image,
        text_prompt: str = "",
        negative_prompt: str = "blurry, low quality, distorted, cartoon, sketch",
        seed: int = 42,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        controlnet_conditioning_scale: Optional[float] = None,
    ) -> Image.Image:
        """Generate a translated image from an edge map condition.

        Args:
            condition_image: PIL edge map (will be resized to 512×512).
            text_prompt: Text guidance. Empty string for baseline (image-only) mode.
            negative_prompt: Negative guidance text.
            seed: Random seed for reproducibility.
            num_inference_steps: Overrides instance default if provided.
            guidance_scale: Overrides instance default if provided.
            controlnet_conditioning_scale: Overrides instance default if provided.

        Returns:
            Generated PIL image (512×512).
        """
        steps = num_inference_steps or self.num_inference_steps
        scale = guidance_scale or self.guidance_scale
        cond_scale = controlnet_conditioning_scale or self.controlnet_conditioning_scale

        # Ensure correct size
        if condition_image.size != (512, 512):
            condition_image = condition_image.resize((512, 512), Image.LANCZOS)

        generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipe(
            prompt=text_prompt,
            negative_prompt=negative_prompt,
            image=condition_image,
            num_inference_steps=steps,
            guidance_scale=scale,
            controlnet_conditioning_scale=cond_scale,
            generator=generator,
        )
        return result.images[0]

    def load_controlnet_checkpoint(self, checkpoint_path: str) -> None:
        """Hot-swap the ControlNet weights from a training checkpoint."""
        new_controlnet = ControlNetModel.from_pretrained(
            checkpoint_path, torch_dtype=self.dtype
        ).to(self.device)
        self.pipe.controlnet = new_controlnet
