#!/usr/bin/env python3
"""
Run RLVR/GRPO training as a standalone stage.

This script runs only the reinforcement learning with verifiable rewards
stage using GRPO (Group Relative Policy Optimization).

Usage:
    python scripts/run_rlvr.py --config config/experiments/tulu3_8b.yaml --model path/to/dpo/checkpoint
    python scripts/run_rlvr.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.rlvr.trainer import build_rlvr_command, print_rlvr_summary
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
        help="Override the model checkpoint (typically the DPO output).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Override the output directory.",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    if args.model:
        config.rlvr.model_name_or_path = args.model
    if args.output_dir:
        config.rlvr.output_dir = args.output_dir

    if not config.rlvr.model_name_or_path:
        logger.error("No model specified. Use --model or set rlvr.model_name_or_path in config.")
        sys.exit(1)

    print_rlvr_summary(config.rlvr)
    cmd = build_rlvr_command(config.rlvr, args.open_instruct_path)

    if args.dry_run:
        logger.info("DRY RUN - command:")
        logger.info("  %s", " ".join(cmd))
    else:
        run_command(cmd)
        logger.info("RLVR/GRPO training completed!")


if __name__ == "__main__":
    main()
