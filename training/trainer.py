"""LUMEA training orchestrator.

Training strategy:
- Only ControlNet + TextResidualFusionLayer receive gradients
- UNet, VAE, CLIP text encoder are all frozen (no gradients, no optimizer states)
- fp16 mixed precision via Hugging Face Accelerate
- Gradient accumulation (effective_batch = batch_size * accum_steps)
- DDPMScheduler with scaled-linear beta schedule, noise prediction objective
- Checkpointing every N steps, validation every M steps
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDPMScheduler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from data.dataset import Pix2PixDataset
from data.transforms import get_train_transforms, get_val_transforms
from models.controlnet_model import LumeaControlNet
from models.unet_wrapper import ConditionedUNet
from training.losses import CombinedLoss
from utils.image_utils import create_comparison_grid, save_image, tensor_to_pil
from utils.metrics import MetricsTracker, compute_psnr, compute_ssim


class LumeaTrainer:
    """Full training pipeline for LUMEA.

    Args:
        base_cfg: Parsed base_config.yaml dict.
        train_cfg: Parsed train_config.yaml dict.
    """

    def __init__(self, base_cfg: dict, train_cfg: dict):
        self.base_cfg = base_cfg
        self.train_cfg = train_cfg

        t_cfg = train_cfg["training"]
        self.num_epochs = t_cfg["num_epochs"]
        self.batch_size = t_cfg["batch_size"]
        self.grad_accum = t_cfg["gradient_accumulation_steps"]
        self.lr = t_cfg["learning_rate"]
        self.weight_decay = t_cfg["weight_decay"]
        self.max_grad_norm = t_cfg["max_grad_norm"]
        self.max_train_samples = t_cfg.get("max_train_samples", None)
        self.save_every = t_cfg["save_every_n_steps"]
        self.validate_every = t_cfg["validate_every_n_steps"]
        self.keep_n_checkpoints = t_cfg["keep_last_n_checkpoints"]
        self.log_every = t_cfg["log_every_n_steps"]
        self.noise_offset = t_cfg.get("noise_offset", 0.1)
        self.num_train_timesteps = t_cfg["num_train_timesteps"]
        self.latent_mse_w = t_cfg["latent_mse_weight"]
        self.perceptual_w = t_cfg["perceptual_loss_weight"]
        self.lr_warmup_steps = t_cfg.get("lr_warmup_steps", 100)
        self.log_with = t_cfg.get("log_with", None)

        i_cfg = train_cfg["inference"]
        self.dual_text_weight = i_cfg.get("dual_text_weight", 0.8)

        dl_cfg = train_cfg.get("dataloader", {})
        self.num_workers = dl_cfg.get("num_workers", 2)
        self.pin_memory = dl_cfg.get("pin_memory", True)

        hw_cfg = base_cfg.get("hardware", {})
        if hw_cfg.get("allow_tf32", True) and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.results_dir = Path(base_cfg["project"]["results_dir"])
        self.checkpoint_dir = Path(base_cfg["project"]["checkpoint_dir"])
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.accelerator: Optional[Accelerator] = None
        self.controlnet: Optional[LumeaControlNet] = None
        self.unet: Optional[ConditionedUNet] = None
        self.vae: Optional[AutoencoderKL] = None
        self.text_encoder: Optional[CLIPTextModel] = None
        self.tokenizer: Optional[CLIPTokenizer] = None
        self.noise_scheduler: Optional[DDPMScheduler] = None
        self.optimizer: Optional[AdamW] = None
        self.lr_scheduler = None
        self.loss_fn: Optional[CombinedLoss] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Initialize all models, optimizer, scheduler, and Accelerator."""
        seed = self.base_cfg["project"]["seed"]
        set_seed(seed)

        log_kwargs = {}
        if self.log_with == "wandb":
            log_kwargs["project_name"] = self.base_cfg["project"]["name"]

        self.accelerator = Accelerator(
            mixed_precision="fp16",
            gradient_accumulation_steps=self.grad_accum,
            log_with=self.log_with if self.log_with else None,
            project_config=None,
        )

        device = self.accelerator.device
        # dtype = torch.float16

        base_id = self.base_cfg["model"]["base_model_id"]
        controlnet_id = self.base_cfg["model"]["controlnet_model_id"]
        use_xformers = self.base_cfg["model"].get("use_xformers", True)

        self.accelerator.print("Loading VAE ...")
        # self.vae = AutoencoderKL.from_pretrained(base_id, subfolder="vae", torch_dtype=dtype)
        self.vae = AutoencoderKL.from_pretrained(base_id, subfolder="vae")
        self.vae.requires_grad_(False)
        self.vae.eval()

        self.accelerator.print("Loading CLIP tokenizer and text encoder ...")
        self.tokenizer = CLIPTokenizer.from_pretrained(base_id, subfolder="tokenizer")
        # self.text_encoder = CLIPTextModel.from_pretrained(
        #     base_id, subfolder="text_encoder", torch_dtype=dtype
        # )
        self.text_encoder = CLIPTextModel.from_pretrained(base_id, subfolder="text_encoder")
        self.text_encoder.requires_grad_(False)
        self.text_encoder.eval()

        self.accelerator.print("Loading ControlNet ...")
        # self.controlnet = LumeaControlNet(
        #     controlnet_model_id=controlnet_id,
        #     use_dual_conditioning=True,
        #     torch_dtype=dtype,
        # )
        self.controlnet = LumeaControlNet(
            controlnet_model_id=controlnet_id,
            use_dual_conditioning=True,
        )
        # ✅ FORCE ALL TRAINABLE PARAMS TO FP32

        for p in self.controlnet.parameters():
            if p.requires_grad:
                p.data = p.data.float()

        self.accelerator.print("Loading UNet (frozen) ...")
        # self.unet = ConditionedUNet(
        #     model_id=base_id,
        #     use_xformers=use_xformers,
        #     freeze=True,
        #     torch_dtype=dtype,
        # )
        self.unet = ConditionedUNet(
            model_id=base_id,
            use_xformers=use_xformers,
            freeze=True,
        )
        self.unet = self.unet.float()

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_train_timesteps,
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            prediction_type="epsilon",
        )

        # Only ControlNet parameters need gradients
        trainable_params = self.controlnet.get_trainable_parameters()
        self.optimizer = AdamW(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # LR schedule: linear warmup then cosine decay
        def lr_lambda(step):
            if step < self.lr_warmup_steps:
                return float(step) / max(1, self.lr_warmup_steps)
            return 1.0  # Accelerate cosine LR is handled externally if needed

        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda)

        self.loss_fn = CombinedLoss(
            latent_weight=self.latent_mse_w,
            perceptual_weight=0.0,  # perceptual applied at val only
            device=str(device),
        )

        # Move frozen models to device manually (Accelerate won't wrap them)
        # self.vae = self.vae.to(device)
        # self.text_encoder = self.text_encoder.to(device)
        # self.unet.unet = self.unet.unet.to(device)
        # ✅ Frozen models → just move to device (NO prepare)

        device = self.accelerator.device
        self.vae.to(device)
        self.text_encoder.to(device)
        self.unet.to(device)

        # Wrap trainable components + optimizer + scheduler with Accelerate
        (
            self.controlnet,
            self.optimizer,
            self.lr_scheduler,
        ) = self.accelerator.prepare(
            self.controlnet, self.optimizer, self.lr_scheduler
        )

        if self.log_with == "wandb" and self.accelerator.is_main_process:
            self.accelerator.init_trackers(
                self.base_cfg["project"]["name"],
                config={**self.base_cfg, **self.train_cfg},
            )

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _build_dataloaders(self):
        data_cfg = self.base_cfg["data"]
        data_root = Path(data_cfg["data_root"])
        image_size = data_cfg["image_size"]
        condition_side = data_cfg.get("condition_side", "left")

        train_ds = Pix2PixDataset(
            root=str(data_root / "train"),
            split="train",
            transform=get_train_transforms(image_size),
            max_samples=self.max_train_samples,
            condition_side=condition_side,
        )
        val_ds = Pix2PixDataset(
            root=str(data_root / "val"),
            split="val",
            transform=get_val_transforms(image_size),
            max_samples=8,  # always validate on exactly 8 samples
            condition_side=condition_side,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=0,  # val is small, avoid multiprocessing overhead
            pin_memory=False,
        )

        train_loader = self.accelerator.prepare(train_loader)
        return train_loader, val_loader

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _encode_to_latents(self, images: torch.Tensor) -> torch.Tensor:
        """Encode [-1, 1] images to latents using the frozen VAE."""
        # latents = self.vae.encode(images.to(self.vae.dtype)).latent_dist.sample()
        latents = self.vae.encode(images).latent_dist.sample()
        return latents * self.vae.config.scaling_factor

    @torch.no_grad()
    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents back to [-1, 1] images using the frozen VAE."""
        latents = latents / self.vae.config.scaling_factor
        # return self.vae.decode(latents.to(self.vae.dtype)).sample
        return self.vae.decode(latents).sample

    @torch.no_grad()
    def _encode_text(self, prompts: list) -> torch.Tensor:
        """Tokenize and encode a list of text prompts via frozen CLIP."""
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        return self.text_encoder(tokens.input_ids.to(self.text_encoder.device))[0]

    def _add_noise(self, latents, timesteps):
        noise = torch.randn_like(latents)
        if self.noise_offset > 0:
            # Improves generation of very dark / very bright images
            noise += self.noise_offset * torch.randn(
                latents.shape[0], latents.shape[1], 1, 1, device=latents.device
            )
        noisy = self.noise_scheduler.add_noise(latents, noise, timesteps)
        return noisy, noise

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def _training_step(self, batch: dict) -> torch.Tensor:
        device = self.accelerator.device

        conditions = batch["condition"].to(device)    # [B, 3, H, W], [0,1]
        targets = batch["target"].to(device)          # [B, 3, H, W], [-1,1]
        text_prompts = batch.get("text_prompt", [""] * targets.shape[0])

        # Encode targets to latents (frozen VAE, no grad)
        with torch.no_grad():
            latents = self._encode_to_latents(targets)
            text_embeds = self._encode_text(
                list(text_prompts) if not isinstance(text_prompts, list) else text_prompts
            ).to(device)

        # Sample random timesteps
        B = latents.shape[0]
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=device, dtype=torch.long,
        )

        noisy_latents, noise = self._add_noise(latents, timesteps)

        # ControlNet forward (with dual conditioning)
        down_res, mid_res = self.controlnet(
            sample=noisy_latents,
            timestep=timesteps,
            encoder_hidden_states=text_embeds,
            controlnet_cond=conditions,
            conditioning_scale=1.0,
            dual_text_weight=self.dual_text_weight,
        )

        # UNet forward (frozen) with ControlNet residual injection
        # with torch.no_grad():
        #     noise_pred = self.unet(
        #         noisy_latents=noisy_latents,
        #         timestep=timesteps,
        #         encoder_hidden_states=text_embeds,
        #         down_block_additional_residuals=down_res,
        #         mid_block_additional_residual=mid_res,
        #     )
        noise_pred = self.unet(
            noisy_latents=noisy_latents,
            timestep=timesteps,
            encoder_hidden_states=text_embeds,
            down_block_additional_residuals=down_res,
            mid_block_additional_residual=mid_res,
        )

        loss, loss_dict = self.loss_fn(noise_pred, noise)
        return loss, loss_dict

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader, global_step: int) -> dict:
        self.controlnet.eval()
        device = self.accelerator.device
        tracker = MetricsTracker()
        grid_images = []

        for i, batch in enumerate(val_loader):
            conditions = batch["condition"].to(device)
            targets = batch["target"].to(device)

            # Generate image with ControlNet + UNet
            from diffusers import DDIMScheduler
            scheduler = DDIMScheduler.from_pretrained(
                self.base_cfg["model"]["base_model_id"],
                subfolder="scheduler",
            )
            scheduler.set_timesteps(20)

            text_embeds = self._encode_text([""]).to(device)
            # Replicate for batch
            text_embeds = text_embeds.expand(conditions.shape[0], -1, -1)

            # latents = torch.randn(
            #     conditions.shape[0], 4, 64, 64,
            #     device=device, dtype=torch.float16,
            # )
            latents = torch.randn(
                conditions.shape[0], 4, 64, 64,
                device=device,
            )

            for t in scheduler.timesteps:
                t_batch = t.unsqueeze(0).to(device)
                down_res, mid_res = self.controlnet(
                    sample=latents,
                    timestep=t_batch,
                    encoder_hidden_states=text_embeds,
                    controlnet_cond=conditions,
                    conditioning_scale=1.0,
                    dual_text_weight=0.0,  # baseline at validation
                )
                noise_pred = self.unet(
                    noisy_latents=latents,
                    timestep=t_batch,
                    encoder_hidden_states=text_embeds,
                    down_block_additional_residuals=down_res,
                    mid_block_additional_residual=mid_res,
                )
                latents = scheduler.step(noise_pred, t, latents).prev_sample

            gen_images = self._decode_latents(latents)

            for j in range(conditions.shape[0]):
                pred_pil = tensor_to_pil(gen_images[j])
                gt_pil = tensor_to_pil(targets[j])
                cond_pil = tensor_to_pil(conditions[j])

                tracker.update("ssim", compute_ssim(pred_pil, gt_pil))
                tracker.update("psnr", compute_psnr(pred_pil, gt_pil))

                if len(grid_images) < 4:
                    grid_img = create_comparison_grid(
                        cond_pil, pred_pil, ground_truth=gt_pil
                    )
                    grid_images.append(grid_img)

        # Save validation grid
        if grid_images and self.accelerator.is_main_process:
            grid_path = self.results_dir / f"val_step_{global_step:06d}.png"
            # Stack grid images vertically
            total_h = sum(g.size[1] for g in grid_images)
            total_w = grid_images[0].size[0]
            from PIL import Image
            combined = Image.new("RGB", (total_w, total_h))
            y = 0
            for g in grid_images:
                combined.paste(g, (0, y))
                y += g.size[1]
            combined.save(str(grid_path))

        summary = tracker.summary()
        self.controlnet.train()

        torch.cuda.empty_cache()
        return summary

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, global_step: int) -> None:
        if not self.accelerator.is_main_process:
            return
        save_dir = self.checkpoint_dir / f"step_{global_step:06d}"
        save_dir.mkdir(parents=True, exist_ok=True)

        unwrapped = self.accelerator.unwrap_model(self.controlnet)
        unwrapped.save_pretrained(str(save_dir))

        torch.save(
            {
                "global_step": global_step,
                "optimizer": self.optimizer.state_dict(),
                "lr_scheduler": self.lr_scheduler.state_dict(),
            },
            save_dir / "training_state.pt",
        )

        # Prune old checkpoints
        checkpoints = sorted(self.checkpoint_dir.glob("step_*"))
        while len(checkpoints) > self.keep_n_checkpoints:
            oldest = checkpoints.pop(0)
            import shutil
            shutil.rmtree(oldest)

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """Resume training from a checkpoint. Returns the global step."""
        from models.controlnet_model import LumeaControlNet
        unwrapped = self.accelerator.unwrap_model(self.controlnet)
        state_path = Path(checkpoint_path) / "training_state.pt"
        state = torch.load(state_path, map_location="cpu")
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        return state["global_step"]

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self, resume_from: Optional[str] = None) -> None:
        """Run the full training loop."""
        train_loader, val_loader = self._build_dataloaders()

        global_step = 0
        if resume_from:
            global_step = self.load_checkpoint(resume_from)
            self.accelerator.print(f"Resumed from step {global_step}")

        total_steps = self.num_epochs * len(train_loader)
        self.accelerator.print(
            f"\nTraining LUMEA:\n"
            f"  Epochs: {self.num_epochs}\n"
            f"  Train batches/epoch: {len(train_loader)}\n"
            f"  Total steps: {total_steps}\n"
            f"  Effective batch size: {self.batch_size * self.grad_accum}\n"
            f"  Dual text weight: {self.dual_text_weight}\n"
        )

        progress = tqdm(
            total=total_steps,
            initial=global_step,
            desc="Training",
            disable=not self.accelerator.is_main_process,
        )

        self.controlnet.train()

        for epoch in range(self.num_epochs):
            epoch_loss = 0.0

            for step, batch in enumerate(train_loader):
                with self.accelerator.accumulate(self.controlnet):
                    # loss, loss_dict = self._training_step(batch)
                    # self.accelerator.backward(loss)
                    loss, loss_dict = self._training_step(batch)

                    # 🔥 FORCE FP32 before backward (this fixes your error)
                    loss = loss.float()

                    self.accelerator.backward(loss)

                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            self.controlnet.parameters(), self.max_grad_norm
                        )
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)

                epoch_loss += loss_dict["total"]
                progress.set_postfix(loss=f"{loss_dict['total']:.4f}", step=global_step)
                progress.update(1)

                # Logging
                if (
                    global_step % self.log_every == 0
                    and self.accelerator.is_main_process
                ):
                    lr = self.lr_scheduler.get_last_lr()[0]
                    log_data = {**loss_dict, "lr": lr, "epoch": epoch}
                    if self.log_with and hasattr(self.accelerator, "log"):
                        self.accelerator.log(log_data, step=global_step)

                # Validation
                if global_step % self.validate_every == 0 and global_step > 0:
                    metrics = self._validate(val_loader, global_step)
                    if self.accelerator.is_main_process:
                        ssim = metrics.get("ssim", {}).get("mean", 0)
                        psnr = metrics.get("psnr", {}).get("mean", 0)
                        self.accelerator.print(
                            f"\n[Step {global_step}] SSIM={ssim:.4f} PSNR={psnr:.2f}dB"
                        )
                        if self.log_with and hasattr(self.accelerator, "log"):
                            self.accelerator.log(
                                {"val/ssim": ssim, "val/psnr": psnr},
                                step=global_step,
                            )

                # Checkpointing
                if global_step % self.save_every == 0 and global_step > 0:
                    self._save_checkpoint(global_step)

                global_step += 1

            avg_loss = epoch_loss / max(1, len(train_loader))
            self.accelerator.print(
                f"Epoch {epoch + 1}/{self.num_epochs} — avg loss: {avg_loss:.4f}"
            )

        # Final checkpoint
        self._save_checkpoint(global_step)
        if self.log_with and hasattr(self.accelerator, "end_training"):
            self.accelerator.end_training()

        progress.close()
        self.accelerator.print("Training complete.")
