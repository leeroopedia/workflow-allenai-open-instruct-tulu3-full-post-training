#!/usr/bin/env python3
"""
Run Supervised Fine-Tuning (SFT) as a standalone stage.

This script runs only the SFT stage of the Tulu 3 pipeline.
Useful when you want to run stages independently or on separate clusters.

Usage:
    python scripts/run_sft.py --config config/experiments/tulu3_8b.yaml
    python scripts/run_sft.py --config config/experiments/tulu3_8b.yaml --dry-run
    python scripts/run_sft.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.sft.trainer import build_sft_command, print_sft_summary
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
        help="Override the base model (e.g., meta-llama/Llama-3.1-8B).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Override the output directory.",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    if args.model:
        config.sft.model_name_or_path = args.model
    if args.output_dir:
        config.sft.output_dir = args.output_dir

    print_sft_summary(config.sft)
    cmd = build_sft_command(config.sft, args.open_instruct_path)

    if args.dry_run:
        logger.info("DRY RUN - command:")
        logger.info("  %s", " ".join(cmd))
    else:
        run_command(cmd)
        logger.info("SFT training completed!")


if __name__ == "__main__":
    main()
