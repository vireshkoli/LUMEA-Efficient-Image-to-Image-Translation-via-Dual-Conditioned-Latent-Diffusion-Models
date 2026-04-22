"""LUMEA inference runner.

Loads both the baseline and dual-conditioning pipelines, runs them on a set
of input edge map images, and produces:
  1. Side-by-side comparison grids (saved as PNG)
  2. A CSV with per-sample SSIM and PSNR metrics
  3. A summary text file with mean/std statistics
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from tqdm import tqdm

from pipelines.img2img_pipeline import BaseImg2ImgPipeline
from pipelines.dual_cond_pipeline import DualConditioningPipeline
from utils.image_utils import apply_canny_edge_detection, create_comparison_grid, load_image
from utils.metrics import MetricsTracker, compute_psnr, compute_ssim


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class LumeaInference:
    """End-to-end inference runner for both baseline and novel pipelines.

    Args:
        base_cfg: Parsed base_config.yaml dict.
        infer_cfg: Parsed inference section of train_config.yaml.
        controlnet_checkpoint: Path to the trained ControlNet checkpoint directory.
        mode: "baseline", "dual", or "both".
    """

    def __init__(
        self,
        base_cfg: dict,
        infer_cfg: dict,
        controlnet_checkpoint: Optional[str] = None,
        mode: str = "both",
    ):
        self.base_cfg = base_cfg
        self.infer_cfg = infer_cfg
        self.mode = mode

        device = base_cfg.get("hardware", {}).get("device", "cuda")
        base_model_id = base_cfg["model"]["base_model_id"]
        use_fp16 = base_cfg["model"].get("use_fp16", True)
        clip_model_id = base_cfg.get("clip", {}).get("model_id", "openai/clip-vit-base-patch32")

        steps = infer_cfg.get("num_inference_steps", 20)
        guidance = infer_cfg.get("guidance_scale", 7.5)
        cond_scale = infer_cfg.get("controlnet_conditioning_scale", 1.0)

        self.baseline_pipe: Optional[BaseImg2ImgPipeline] = None
        self.dual_pipe: Optional[DualConditioningPipeline] = None

        if mode in ("baseline", "both"):
            print("Loading baseline pipeline...")
            self.baseline_pipe = BaseImg2ImgPipeline(
                base_model_id=base_model_id,
                controlnet_checkpoint=controlnet_checkpoint,
                device=device,
                use_fp16=use_fp16,
                num_inference_steps=steps,
                guidance_scale=guidance,
                controlnet_conditioning_scale=cond_scale,
            )

        if mode in ("dual", "both"):
            print("Loading dual-conditioning pipeline...")
            self.dual_pipe = DualConditioningPipeline(
                base_model_id=base_model_id,
                controlnet_checkpoint=controlnet_checkpoint,
                device=device,
                use_fp16=use_fp16,
                clip_model_id=clip_model_id,
                dual_text_weight=infer_cfg.get("dual_text_weight", 0.8),
                num_inference_steps=steps,
                guidance_scale=guidance,
                controlnet_conditioning_scale=cond_scale,
            )

    def run_single(
        self,
        condition_image: Image.Image,
        output_path: str,
        ground_truth: Optional[Image.Image] = None,
        text_prompt: Optional[str] = None,
        seed: int = 42,
    ) -> Dict:
        """Run inference on a single edge map image and save a comparison grid.

        Args:
            condition_image: Edge map PIL image (512×512 or will be resized).
            output_path: Where to save the comparison grid PNG.
            ground_truth: Optional ground-truth image for metric computation.
            text_prompt: Optional text prompt (dual mode). None = auto-generate.
            seed: Random seed.

        Returns:
            dict with keys: baseline_image, dual_image, prompt_used, metrics.
        """
        result = {}
        negative = self.infer_cfg.get("negative_prompt", "blurry, low quality")

        if self.baseline_pipe is not None:
            baseline_img = self.baseline_pipe(
                condition_image=condition_image,
                text_prompt="",
                negative_prompt=negative,
                seed=seed,
            )
            result["baseline_image"] = baseline_img

        if self.dual_pipe is not None:
            dual_img, used_prompt = self.dual_pipe(
                condition_image=condition_image,
                text_prompt=text_prompt,
                negative_prompt=negative,
                seed=seed,
                return_prompt=True,
            )
            result["dual_image"] = dual_img
            result["prompt_used"] = used_prompt

        # Compute metrics if ground truth is available
        metrics = {}
        if ground_truth is not None:
            if "baseline_image" in result:
                metrics["baseline_ssim"] = compute_ssim(result["baseline_image"], ground_truth)
                metrics["baseline_psnr"] = compute_psnr(result["baseline_image"], ground_truth)
            if "dual_image" in result:
                metrics["dual_ssim"] = compute_ssim(result["dual_image"], ground_truth)
                metrics["dual_psnr"] = compute_psnr(result["dual_image"], ground_truth)
        result["metrics"] = metrics

        # Save comparison grid
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        grid = create_comparison_grid(
            condition=condition_image,
            baseline_output=result.get("baseline_image") or condition_image,
            novel_output=result.get("dual_image"),
            ground_truth=ground_truth,
            labels=self._build_labels(result),
        )
        grid.save(output_path)

        return result

    def _build_labels(self, result: dict) -> List[str]:
        labels = ["Edge Map"]
        if "baseline_image" in result:
            labels.append("Baseline")
        if "dual_image" in result:
            prompt = result.get("prompt_used", "")[:30]
            labels.append(f"LUMEA: {prompt}…" if len(prompt) == 30 else f"LUMEA: {prompt}")
        return labels

    def run_batch(
        self,
        input_dir: str,
        output_dir: str,
        ground_truth_dir: Optional[str] = None,
        num_samples: Optional[int] = None,
        seed: int = 42,
    ) -> List[Dict]:
        """Run inference over all edge maps in input_dir.

        Expects input images to already be edge maps (not raw photos).
        If the input images are side-by-side pix2pix pairs, set
        ground_truth_dir to the same path and the code will split them.

        Args:
            input_dir: Directory containing edge map images.
            output_dir: Directory to save comparison grids.
            ground_truth_dir: Optional directory with matching ground-truth photos.
            num_samples: Limit to first N images.
            seed: Base random seed (incremented per image for variety).

        Returns:
            List of per-sample result dicts.
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(
            p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if num_samples:
            image_paths = image_paths[:num_samples]

        all_results = []
        baseline_tracker = MetricsTracker()
        dual_tracker = MetricsTracker()

        for i, path in enumerate(tqdm(image_paths, desc="Inference")):
            # Load image — handle side-by-side pix2pix format
            img = load_image(str(path))
            w, h = img.size
            if w == h * 2:
                # Side-by-side: left = edge, right = ground truth
                condition = img.crop((0, 0, w // 2, h)).resize((512, 512), Image.LANCZOS)
                gt = img.crop((w // 2, 0, w, h)).resize((512, 512), Image.LANCZOS)
            else:
                condition = img.resize((512, 512), Image.LANCZOS)
                gt = None

            # Load separate ground truth if provided
            if ground_truth_dir and gt is None:
                gt_path = Path(ground_truth_dir) / path.name
                if gt_path.exists():
                    gt = load_image(str(gt_path), size=512)

            out_path = str(output_dir / f"{path.stem}_comparison.png")
            result = self.run_single(
                condition_image=condition,
                output_path=out_path,
                ground_truth=gt,
                seed=seed + i,
            )
            result["image_name"] = path.stem
            all_results.append(result)

            # Accumulate metrics
            m = result.get("metrics", {})
            if "baseline_ssim" in m:
                baseline_tracker.update("ssim", m["baseline_ssim"])
                baseline_tracker.update("psnr", m["baseline_psnr"])
            if "dual_ssim" in m:
                dual_tracker.update("ssim", m["dual_ssim"])
                dual_tracker.update("psnr", m["dual_psnr"])

        # Save metrics CSV
        self._save_metrics_csv(all_results, str(output_dir / "metrics.csv"))
        self._save_metrics_summary(
            baseline_tracker, dual_tracker, str(output_dir / "metrics_summary.txt")
        )

        return all_results

    def _save_metrics_csv(self, results: List[Dict], csv_path: str) -> None:
        fieldnames = [
            "image_name", "prompt_used",
            "baseline_ssim", "baseline_psnr",
            "dual_ssim", "dual_psnr",
        ]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in results:
                row = {"image_name": r.get("image_name", ""), "prompt_used": r.get("prompt_used", "")}
                row.update(r.get("metrics", {}))
                writer.writerow(row)

    def _save_metrics_summary(
        self,
        baseline_tracker: MetricsTracker,
        dual_tracker: MetricsTracker,
        txt_path: str,
    ) -> None:
        lines = ["LUMEA Evaluation Summary", "=" * 40, ""]

        if baseline_tracker.metrics:
            bs = baseline_tracker.summary()
            lines.append("BASELINE (image-only conditioning):")
            lines.append(f"  SSIM: {bs['ssim']['mean']:.4f} ± {bs['ssim']['std']:.4f}")
            lines.append(f"  PSNR: {bs['psnr']['mean']:.2f} ± {bs['psnr']['std']:.2f} dB")
            lines.append("")

        if dual_tracker.metrics:
            ds = dual_tracker.summary()
            lines.append("LUMEA NOVEL (dual conditioning — image + text):")
            lines.append(f"  SSIM: {ds['ssim']['mean']:.4f} ± {ds['ssim']['std']:.4f}")
            lines.append(f"  PSNR: {ds['psnr']['mean']:.2f} ± {ds['psnr']['std']:.2f} dB")
            lines.append("")

        if baseline_tracker.metrics and dual_tracker.metrics:
            bs = baseline_tracker.summary()
            ds = dual_tracker.summary()
            delta_ssim = ds["ssim"]["mean"] - bs["ssim"]["mean"]
            delta_psnr = ds["psnr"]["mean"] - bs["psnr"]["mean"]
            lines.append("IMPROVEMENT (novel vs. baseline):")
            lines.append(f"  ΔSSIM: {delta_ssim:+.4f}")
            lines.append(f"  ΔPSNR: {delta_psnr:+.2f} dB")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print("\n".join(lines))
