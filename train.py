"""Convenience training script.

Usage:
    python train.py
    python train.py --resume checkpoints/step_000500/
    python train.py --max-samples 2000
"""

import argparse
import yaml


def main():
    parser = argparse.ArgumentParser(description="Train LUMEA")
    parser.add_argument("--base-config", default="configs/base_config.yaml")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--resume", default=None,
                        help="Resume from this checkpoint directory")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit training samples (overrides config)")
    args = parser.parse_args()

    with open(args.base_config) as f:
        base_cfg = yaml.safe_load(f)
    with open(args.config) as f:
        train_cfg = yaml.safe_load(f)

    if args.max_samples is not None:
        train_cfg["training"]["max_train_samples"] = args.max_samples

    from training.trainer import LumeaTrainer
    trainer = LumeaTrainer(base_cfg, train_cfg)
    trainer.setup()
    trainer.train(resume_from=args.resume)


if __name__ == "__main__":
    main()
