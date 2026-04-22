"""Convenience inference script.

Usage:
    python infer.py --input data/edges2shoes/val/ --checkpoint checkpoints/step_002500/
    python infer.py --input data/edges2shoes/val/ --mode dual --prompt "a red leather sneaker"
    python infer.py --input my_edge.png --output results/ --mode both
"""

import argparse
import yaml


def main():
    parser = argparse.ArgumentParser(description="Run LUMEA inference")
    parser.add_argument("--base-config", default="configs/base_config.yaml")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--input", required=True,
                        help="Input edge map image or directory")
    parser.add_argument("--output", default="results/",
                        help="Output directory for comparison grids")
    parser.add_argument("--checkpoint", default=None,
                        help="Trained ControlNet checkpoint directory. "
                             "Uses pretrained lllyasviel/sd-controlnet-canny if not provided.")
    parser.add_argument("--mode", default="both",
                        choices=["baseline", "dual", "both"],
                        help="Which pipeline(s) to run")
    parser.add_argument("--prompt", default=None,
                        help="Override text prompt for dual mode (auto-generated if omitted)")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.base_config) as f:
        base_cfg = yaml.safe_load(f)
    with open(args.config) as f:
        train_cfg = yaml.safe_load(f)

    from inference.infer import LumeaInference
    import os
    from pathlib import Path

    runner = LumeaInference(
        base_cfg=base_cfg,
        infer_cfg=train_cfg["inference"],
        controlnet_checkpoint=args.checkpoint,
        mode=args.mode,
    )

    input_path = Path(args.input)
    if input_path.is_file():
        # Single image inference
        from utils.image_utils import load_image, apply_canny_edge_detection
        img = load_image(str(input_path))
        # If the image looks like a photo (not already an edge map), convert it
        out_name = input_path.stem + "_comparison.png"
        out_path = os.path.join(args.output, out_name)
        runner.run_single(
            condition_image=img.resize((512, 512)),
            output_path=out_path,
            text_prompt=args.prompt,
            seed=args.seed,
        )
        print(f"Result saved to: {out_path}")
    else:
        # Batch inference
        runner.run_batch(
            input_dir=str(input_path),
            output_dir=args.output,
            num_samples=args.num_samples,
            seed=args.seed,
        )
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
