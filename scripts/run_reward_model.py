#!/usr/bin/env python3
"""
Run Reward Model training as a standalone stage.

This script runs only the reward model training stage.

Usage:
    python scripts/run_reward_model.py --config config/experiments/tulu3_8b.yaml --model path/to/sft/checkpoint
    python scripts/run_reward_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.reward_model.trainer import (
    build_reward_model_command,
    print_reward_model_summary,
)
from src.utils.config import load_config
from src.utils.helpers import run_command, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to the experiment configuration YAML file.",
    )
    parser.add_argument(
        "--open-instruct-path", type=str, default=".",
        help="Path to the open-instruct repository.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the command without executing it.",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Override the model checkpoint (typically the SFT output).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Override the output directory.",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    if args.model:
        config.reward_model.model_name_or_path = args.model
    if args.output_dir:
        config.reward_model.output_dir = args.output_dir

    if not config.reward_model.model_name_or_path:
        logger.error("No model specified. Use --model or set reward_model.model_name_or_path in config.")
        sys.exit(1)

    print_reward_model_summary(config.reward_model)
    cmd = build_reward_model_command(config.reward_model, args.open_instruct_path)

    if args.dry_run:
        logger.info("DRY RUN - command:")
        logger.info("  %s", " ".join(cmd))
    else:
        run_command(cmd)
        logger.info("Reward model training completed!")


if __name__ == "__main__":
    main()
