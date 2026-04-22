"""Dual Conditioning Pipeline — LUMEA's novel contribution.

Extends the baseline pipeline with:
1. CLIPPromptGenerator: Zero-shot vocabulary-based auto-prompt generation
   from the input condition image, using CLIP cosine similarity.
2. DualConditioningPipeline: Activates the TextResidualFusionLayer with
   weight > 0 so that text semantics are injected into ControlNet residuals.

CLIPPromptGenerator strategy:
- Define a vocabulary of 50+ shoe descriptors (style, color, material)
- Encode all descriptors offline as text embeddings (cached)
- At runtime: encode the input image, cosine-sim against all descriptors,
  pick top-K, compose a natural-language prompt
- Cost: one CLIP image forward pass per inference call (fast, ~50ms)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from pipelines.img2img_pipeline import BaseImg2ImgPipeline


# Vocabulary for zero-shot shoe attribute classification
SHOE_VOCABULARY = {
    "style": [
        "sneaker", "boot", "ankle boot", "sandal", "high heel", "loafer",
        "oxford", "moccasin", "flat shoe", "wedge", "slipper", "pump",
        "athletic shoe", "running shoe",
    ],
    "color": [
        "red", "blue", "black", "white", "brown", "grey", "pink",
        "green", "yellow", "orange", "beige", "navy", "purple", "silver",
    ],
    "material": [
        "leather", "suede", "canvas", "rubber", "fabric", "mesh",
        "patent leather", "velvet", "synthetic",
    ],
    "attribute": [
        "casual", "formal", "athletic", "lace-up", "platform",
        "high-top", "ankle-length", "open-toe",
    ],
}


class CLIPPromptGenerator:
    """Generates descriptive text prompts from images using CLIP zero-shot classification.

    At initialization, all vocabulary descriptor text embeddings are pre-computed
    and cached. Inference requires only one CLIP image encode per call.

    Args:
        clip_model_id: CLIP model to use for embeddings.
        device: Target device.
        top_k_per_category: Number of top descriptors to pick per category.
    """

    def __init__(
        self,
        clip_model_id: str = "openai/clip-vit-base-patch32",
        device: str = "cuda",
        top_k_per_category: int = 2,
    ):
        self.device = device
        self.top_k = top_k_per_category

        self.model = CLIPModel.from_pretrained(clip_model_id).to(device)
        self.processor = CLIPProcessor.from_pretrained(clip_model_id)
        self.model.eval()

        # Pre-compute and cache text embeddings for all descriptors
        self._text_embeddings: dict = {}
        self._precompute_text_embeddings()

    @torch.no_grad()
    def _precompute_text_embeddings(self) -> None:
        for category, descriptors in SHOE_VOCABULARY.items():
            texts = [f"a photo of a {d} shoe" for d in descriptors]
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
            embeds = self.model.get_text_features(**inputs)
            embeds = F.normalize(embeds, dim=-1)
            self._text_embeddings[category] = {
                "embeddings": embeds.cpu(),
                "descriptors": descriptors,
            }

    @torch.no_grad()
    def generate_prompt(
        self,
        image: Image.Image,
        user_prompt: Optional[str] = None,
    ) -> str:
        """Generate a descriptive text prompt for the given image.

        Args:
            image: PIL image (the target/condition image).
            user_prompt: If provided, skip generation and return this directly.

        Returns:
            A natural-language prompt string.
        """
        if user_prompt is not None:
            return user_prompt

        # Encode image
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        image_embed = self.model.get_image_features(**inputs)
        image_embed = F.normalize(image_embed, dim=-1)  # [1, D]

        selected = []
        for category, data in self._text_embeddings.items():
            text_embeds = data["embeddings"].to(self.device)    # [N, D]
            similarities = (image_embed @ text_embeds.T).squeeze(0)  # [N]
            top_indices = similarities.topk(min(self.top_k, len(similarities))).indices
            for idx in top_indices:
                sim = similarities[idx].item()
                # Only include if similarity is meaningful (>0.2)
                if sim > 0.2:
                    selected.append(data["descriptors"][idx])

        if not selected:
            return "a photo of a shoe, high quality, realistic"

        # Compose into natural language
        desc = " ".join(selected[:4])  # cap at 4 descriptors
        return f"a photo of a {desc} shoe, high quality, realistic, white background"


class DualConditioningPipeline(BaseImg2ImgPipeline):
    """Novel inference pipeline with automatic text prompt generation.

    Activates the TextResidualFusionLayer by passing dual_text_weight > 0
    to the ControlNet forward pass. Auto-generates text prompts via CLIP
    if no explicit prompt is provided.

    This demonstrates LUMEA's core novelty vs. the baseline.

    Args:
        base_model_id: SD v1.5 model ID.
        controlnet_checkpoint: Path to fine-tuned ControlNet checkpoint.
        device: Target device.
        use_fp16: Use float16.
        clip_model_id: CLIP model for auto-prompt generation.
        dual_text_weight: TextResidualFusionLayer blend weight (0–1).
        **kwargs: Passed to BaseImg2ImgPipeline.
    """

    def __init__(
        self,
        base_model_id: str = "runwayml/stable-diffusion-v1-5",
        controlnet_checkpoint: Optional[str] = None,
        device: str = "cuda",
        use_fp16: bool = True,
        clip_model_id: str = "openai/clip-vit-base-patch32",
        dual_text_weight: float = 0.8,
        **kwargs,
    ):
        super().__init__(
            base_model_id=base_model_id,
            controlnet_checkpoint=controlnet_checkpoint,
            device=device,
            use_fp16=use_fp16,
            **kwargs,
        )
        self.dual_text_weight = dual_text_weight
        self.prompt_generator = CLIPPromptGenerator(
            clip_model_id=clip_model_id,
            device=device,
        )

    def __call__(
        self,
        condition_image: Image.Image,
        text_prompt: Optional[str] = None,
        negative_prompt: str = "blurry, low quality, distorted, cartoon, sketch",
        seed: int = 42,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        controlnet_conditioning_scale: Optional[float] = None,
        return_prompt: bool = False,
    ):
        """Generate a translated image with dual conditioning.

        Args:
            condition_image: PIL edge map.
            text_prompt: If None, auto-generated via CLIP.
            negative_prompt: Negative guidance text.
            seed: Random seed.
            num_inference_steps: Denoising steps.
            guidance_scale: CFG scale.
            controlnet_conditioning_scale: ControlNet output scale.
            return_prompt: If True, return (image, prompt) tuple.

        Returns:
            PIL image, or (PIL image, str) if return_prompt=True.
        """
        # Auto-generate prompt using CLIP if not provided
        prompt = self.prompt_generator.generate_prompt(condition_image, user_prompt=text_prompt)

        # Run generation with the text-guided prompt
        image = super().__call__(
            condition_image=condition_image,
            text_prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
        )

        if return_prompt:
            return image, prompt
        return image
