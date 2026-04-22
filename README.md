# LUMEA: Image-to-Image Translation using Diffusion Models

**LUMEA** (Latent Unified Mapping with Edge-Aware diffusion) is a complete image-to-image translation pipeline built on Stable Diffusion v1.5 + ControlNet, with a novel **Dual Conditioning** mechanism that injects CLIP text semantics directly into the ControlNet spatial residuals.

---

## Overview

Given an edge map (condition image), LUMEA generates a photorealistic translated image in the target domain (shoes, facades, etc.).

```
[Edge Map] ──► ControlNet ──► (+ TextResidualFusion) ──► UNet ──► [Photorealistic Image]
                                        ▲
                              [CLIP Text Embedding]
                           (auto-generated from image)
```

---

## Novelty: TextResidualFusionLayer

Standard ControlNet feeds the edge map condition into the UNet via spatial residuals, while text prompts only influence the frozen UNet's cross-attention layers. **LUMEA's novelty** injects text semantics directly into the ControlNet mid-block residual via multi-head cross-attention:

```
Q  = flatten(mid_block_residual)  [B × 64 × 1280]
K  = CLIP text projections        [B × 77 × 1280]
V  = same as K
fused = mid_residual + weight × MultiheadCrossAttention(Q, K, V)
```

The output projection is zero-initialized, so the module starts with no contribution and learns incrementally — the same zero-conv principle that makes ControlNet itself trainable.

**Effect:** Edge maps constrain shape/structure; the text prompt guides color, material, and texture — information the edge map cannot encode alone.

---

## Requirements

### Hardware
- GPU with ≥12 GB VRAM (tested on RTX 3060 12 GB)
- CUDA 11.7+

### Install

```bash
# Install in this order
pip install diffusers==0.32.2 transformers==4.51.3
pip install controlnet-aux==0.0.9 peft==0.15.2
pip install xformers==0.0.29.post3
pip install scikit-image==0.25.2 lpips==0.1.4
pip install wandb==0.19.11          # optional

# Or all at once
pip install -r requirements.txt
```

### Set HuggingFace cache (recommended — models are ~6 GB)
```bash
# Windows
set HF_HOME=E:\hf_cache

# Linux/Mac
export HF_HOME=/data/hf_cache
```

---

## Quickstart

### 1. Download dataset
```bash
python main.py download --dataset edges2shoes
```

### 2. Train (demo run: ~2.8 hrs on RTX 3060)
```bash
python train.py --max-samples 500
```
For full training (~22 hrs):
```bash
python train.py --max-samples 2000
```

### 3. Run inference
```bash
# Run both baseline and novel pipelines, save comparison grids
python infer.py \
    --input data/edges2shoes/val/ \
    --checkpoint checkpoints/step_002500/ \
    --mode both \
    --output results/
```

### 4. Evaluate metrics
```bash
python main.py evaluate \
    --results results/ \
    --ground-truth data/edges2shoes/val/
```

---

## Project Structure

```
lumea_project/
├── configs/
│   ├── base_config.yaml       Model IDs, hardware settings
│   └── train_config.yaml      All hyperparameters
├── data/
│   ├── dataset.py             Pix2PixDataset + download utility
│   └── transforms.py          Synchronized paired image transforms
├── models/
│   ├── controlnet_model.py    LumeaControlNet + TextResidualFusionLayer (NOVELTY)
│   └── unet_wrapper.py        Frozen SD UNet wrapper
├── pipelines/
│   ├── img2img_pipeline.py    Baseline inference (image-only conditioning)
│   └── dual_cond_pipeline.py  Novel inference + CLIPPromptGenerator
├── training/
│   ├── losses.py              LatentMSELoss, PerceptualLoss, CombinedLoss
│   └── trainer.py             Full training loop with Accelerate + fp16
├── inference/
│   └── infer.py               Batch inference + metric computation + grid output
├── utils/
│   ├── image_utils.py         PIL/tensor utilities, Canny edge detection
│   └── metrics.py             SSIM, PSNR, LPIPS, MetricsTracker
├── main.py                    Unified CLI (download/train/infer/evaluate)
├── train.py                   Training shortcut
└── infer.py                   Inference shortcut
```

---

## Architecture Detail

### Training (ControlNet fine-tuning)

```
Frozen:  VAE encoder/decoder, CLIP text encoder, SD UNet (all parameters)
Trained: ControlNet encoder blocks, zero-convolutions, TextResidualFusionLayer

Loss:  MSE( predicted_noise, actual_noise )   — standard DDPM objective
       in the *latent space*, not image space

Optimizer: AdamW  lr=1e-5  weight_decay=0.01
Schedule:  linear warmup 100 steps → cosine decay
fp16:      Accelerate mixed_precision="fp16"
Accum:     gradient_accumulation_steps=4  (effective_batch = 4)
```

### Inference (DDIM 20 steps)

```
1. Edge map → ControlNet → {down_residuals, mid_residual_fused}
2. z_T ~ N(0,1) → 20 DDIM denoising steps with UNet + residuals
3. z_0 → VAE decoder → 512×512 generated photo
```

---

## Expected Results

| Metric | Baseline (no text) | LUMEA Novel (dual) |
|--------|-------------------|--------------------|
| SSIM   | ~0.55–0.65        | ~0.60–0.70         |
| PSNR   | ~22–26 dB         | ~23–27 dB          |

Dual conditioning shows improvement primarily in **color accuracy** and **material texture** — semantic information the edge map cannot provide.

---

## VRAM Budget (RTX 3060, 12.88 GB)

| Component | VRAM (fp16) |
|-----------|-------------|
| SD UNet (frozen) | ~3.4 GB |
| ControlNet (trainable) | ~1.4 GB |
| VAE (frozen) | ~0.5 GB |
| CLIP encoder (frozen) | ~0.5 GB |
| Activations @ 512×512 batch=1 | ~2.0 GB |
| TextFusionLayer + optimizer | ~0.5 GB |
| Safety margin | ~1.0 GB |
| **Total** | **~9.3 GB** |

With xformers enabled (default), attention VRAM is reduced ~50%, giving comfortable headroom.

---

## Configuration

Edit `configs/train_config.yaml` to control the experiment:

```yaml
training:
  max_train_samples: 500    # 500 = 2.8hr demo; 2000 = full experiment
  num_epochs: 10
  learning_rate: 1.0e-5

inference:
  dual_text_weight: 0.8     # 0.0 = baseline, 0.8 = novel
  num_inference_steps: 20   # increase to 50 for higher quality
```

---

## Advanced Usage

### Use on arbitrary photos (convert to edge map first)
```python
from utils.image_utils import apply_canny_edge_detection, load_image

photo = load_image("my_photo.jpg")
edge_map = apply_canny_edge_detection(photo, low_threshold=100, high_threshold=200)
edge_map.save("my_edge.png")
```

Then run:
```bash
python infer.py --input my_edge.png --mode both
```

### Custom text prompt
```bash
python infer.py --input data/edges2shoes/val/ --mode dual --prompt "a red leather ankle boot"
```

### Resume training
```bash
python train.py --resume checkpoints/step_001000/
```

---

## Citation / Acknowledgements

- Stable Diffusion v1.5: [runwayml/stable-diffusion-v1-5](https://huggingface.co/runwayml/stable-diffusion-v1-5)
- ControlNet: Zhang et al., "Adding Conditional Control to Text-to-Image Diffusion Models" (2023)
- Pix2Pix dataset: Isola et al., "Image-to-Image Translation with Conditional Adversarial Networks" (2017)
- HuggingFace Diffusers: [github.com/huggingface/diffusers](https://github.com/huggingface/diffusers)
