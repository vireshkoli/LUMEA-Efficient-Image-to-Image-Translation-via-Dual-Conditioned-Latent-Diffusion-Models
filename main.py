"""LUMEA: Image-to-Image Translation using Diffusion Models

Unified CLI entry point.

Usage:
    python main.py download --dataset edges2shoes
    python main.py train [--config configs/train_config.yaml] [--resume checkpoints/step_000500/]
    python main.py infer --input data/edges2shoes/val/ --checkpoint checkpoints/step_002500/ [--mode both]
    python main.py evaluate --results results/ --ground_truth data/edges2shoes/val/
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def cmd_download(args) -> None:
    from data.dataset import download_edges2shoes
    download_edges2shoes(data_root=args.output, dataset=args.dataset)


def cmd_train(args) -> None:
    base_cfg = load_config(args.base_config)
    train_cfg = load_config(args.config)

    # Override max_train_samples from CLI if provided
    if args.max_samples is not None:
        train_cfg["training"]["max_train_samples"] = args.max_samples

    from training.trainer import LumeaTrainer
    trainer = LumeaTrainer(base_cfg, train_cfg)
    trainer.setup()
    trainer.train(resume_from=args.resume)


def cmd_infer(args) -> None:
    base_cfg = load_config(args.base_config)
    train_cfg = load_config(args.config)
    infer_cfg = train_cfg["inference"]

    from inference.infer import LumeaInference
    runner = LumeaInference(
        base_cfg=base_cfg,
        infer_cfg=infer_cfg,
        controlnet_checkpoint=args.checkpoint,
        mode=args.mode,
    )
    runner.run_batch(
        input_dir=args.input,
        output_dir=args.output,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    print(f"\nResults saved to: {args.output}")


def cmd_evaluate(args) -> None:
    """Compute metrics for already-generated results against ground truth."""
    from pathlib import Path
    from utils.metrics import MetricsTracker, compute_ssim, compute_psnr
    from utils.image_utils import load_image

    results_dir = Path(args.results)
    gt_dir = Path(args.ground_truth)

    baseline_tracker = MetricsTracker()
    dual_tracker = MetricsTracker()

    # Look for saved result images named *_comparison.png
    # For standalone evaluation, compare any PNG pairs by name
    gt_paths = sorted(p for p in gt_dir.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})

    print(f"Evaluating {len(gt_paths)} images...")
    for gt_path in gt_paths:
        # Side-by-side pix2pix: extract right half as ground truth
        img = load_image(str(gt_path))
        w, h = img.size
        if w == h * 2:
            gt = img.crop((w // 2, 0, w, h)).resize((512, 512))
        else:
            gt = img.resize((512, 512))

        # Find matching generated images in results_dir
        baseline_path = results_dir / f"{gt_path.stem}_baseline.png"
        dual_path = results_dir / f"{gt_path.stem}_dual.png"

        if baseline_path.exists():
            pred = load_image(str(baseline_path), size=512)
            baseline_tracker.update("ssim", compute_ssim(pred, gt))
            baseline_tracker.update("psnr", compute_psnr(pred, gt))

        if dual_path.exists():
            pred = load_image(str(dual_path), size=512)
            dual_tracker.update("ssim", compute_ssim(pred, gt))
            dual_tracker.update("psnr", compute_psnr(pred, gt))

    if baseline_tracker.metrics:
        bs = baseline_tracker.summary()
        print(f"\nBaseline  — SSIM: {bs['ssim']['mean']:.4f}  PSNR: {bs['psnr']['mean']:.2f} dB")
    if dual_tracker.metrics:
        ds = dual_tracker.summary()
        print(f"LUMEA     — SSIM: {ds['ssim']['mean']:.4f}  PSNR: {ds['psnr']['mean']:.2f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LUMEA: Image-to-Image Translation with Dual Conditioning Diffusion"
    )
    parser.add_argument(
        "--base-config", default="configs/base_config.yaml",
        help="Path to base_config.yaml"
    )
    parser.add_argument(
        "--config", default="configs/train_config.yaml",
        help="Path to train_config.yaml"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- download ---
    dl = subparsers.add_parser("download", help="Download dataset")
    dl.add_argument("--dataset", default="edges2shoes",
                    choices=["edges2shoes", "edges2handbags", "facades"])
    dl.add_argument("--output", default="data/", help="Output directory")

    # --- train ---
    tr = subparsers.add_parser("train", help="Train LUMEA")
    tr.add_argument("--resume", default=None,
                    help="Checkpoint directory to resume training from")
    tr.add_argument("--max-samples", type=int, default=None,
                    help="Limit training samples (overrides config)")

    # --- infer ---
    inf = subparsers.add_parser("infer", help="Run inference")
    inf.add_argument("--input", required=True, help="Input edge map directory")
    inf.add_argument("--output", default="results/", help="Output directory")
    inf.add_argument("--checkpoint", default=None,
                     help="Trained ControlNet checkpoint directory")
    inf.add_argument("--mode", default="both",
                     choices=["baseline", "dual", "both"])
    inf.add_argument("--num-samples", type=int, default=None,
                     help="Limit to N images")
    inf.add_argument("--seed", type=int, default=42)

    # --- evaluate ---
    ev = subparsers.add_parser("evaluate", help="Compute evaluation metrics")
    ev.add_argument("--results", required=True, help="Generated results directory")
    ev.add_argument("--ground-truth", required=True, dest="ground_truth",
                    help="Ground truth image directory")

    args = parser.parse_args()

    dispatch = {
        "download": cmd_download,
        "train": cmd_train,
        "infer": cmd_infer,
        "evaluate": cmd_evaluate,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
