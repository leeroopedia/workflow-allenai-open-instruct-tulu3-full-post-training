#!/usr/bin/env python3
"""
Run the complete Tulu 3 post-training pipeline.

Orchestrates all stages in sequence: SFT -> Reward Model -> DPO -> RLVR.
Each stage produces a checkpoint that feeds into subsequent stages.

Usage:
    python scripts/run_pipeline.py --config config/experiments/tulu3_8b.yaml
    python scripts/run_pipeline.py --config config/experiments/tulu3_8b.yaml --stages sft dpo
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.dpo.trainer import build_dpo_command, print_dpo_summary
from src.training.reward_model.trainer import (
    build_reward_model_command,
    print_reward_model_summary,
)
from src.training.rlvr.trainer import build_rlvr_command, print_rlvr_summary
from src.training.sft.trainer import build_sft_command, print_sft_summary
from src.utils.config import PipelineConfig, load_config
from src.utils.helpers import run_command, setup_logging

logger = logging.getLogger(__name__)

STAGE_ORDER = ["sft", "reward_model", "dpo", "rlvr"]


def run_stage(stage: str, config: PipelineConfig, open_instruct_path: str, dry_run: bool = False) -> None:
    """Run a single training stage.

    Args:
        stage: Name of the stage to run (sft, reward_model, dpo, rlvr).
        config: The full pipeline configuration.
        open_instruct_path: Path to the open-instruct repository.
        dry_run: If True, print the command but do not execute it.
    """
    if stage == "sft":
        print_sft_summary(config.sft)
        cmd = build_sft_command(config.sft, open_instruct_path)
    elif stage == "reward_model":
        if config.skip_reward_model:
            logger.info("Skipping reward model training (skip_reward_model=True)")
            return
        print_reward_model_summary(config.reward_model)
        cmd = build_reward_model_command(config.reward_model, open_instruct_path)
    elif stage == "dpo":
        print_dpo_summary(config.dpo)
        cmd = build_dpo_command(config.dpo, open_instruct_path)
    elif stage == "rlvr":
        print_rlvr_summary(config.rlvr)
        cmd = build_rlvr_command(config.rlvr, open_instruct_path)
    else:
        raise ValueError(f"Unknown stage: {stage}. Must be one of {STAGE_ORDER}")

    if dry_run:
        logger.info("DRY RUN - would execute:")
        logger.info("  %s", " ".join(cmd))
    else:
        run_command(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML experiment configuration file.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGE_ORDER,
        default=STAGE_ORDER,
        help="Which stages to run (default: all stages in order).",
    )
    parser.add_argument(
        "--open-instruct-path",
        type=str,
        default=".",
        help="Path to the open-instruct repository root.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--sft-output",
        type=str,
        default=None,
        help="Override SFT output directory (used as input for later stages).",
    )
    parser.add_argument(
        "--dpo-output",
        type=str,
        default=None,
        help="Override DPO output directory (used as input for RLVR).",
    )
    args = parser.parse_args()

    setup_logging()

    logger.info("Loading configuration from %s", args.config)
    config = load_config(args.config)

    # Wire up stage dependencies: SFT output feeds into RM, DPO, and RLVR
    if args.sft_output:
        config.sft.output_dir = args.sft_output

    # Set model paths for downstream stages based on SFT output
    if not config.reward_model.model_name_or_path:
        config.reward_model.model_name_or_path = config.sft.output_dir
    if not config.dpo.model_name_or_path:
        config.dpo.model_name_or_path = config.sft.output_dir

    if args.dpo_output:
        config.dpo.output_dir = args.dpo_output

    # DPO output feeds into RLVR
    if not config.rlvr.model_name_or_path:
        config.rlvr.model_name_or_path = config.dpo.output_dir

    logger.info("Pipeline stages to run: %s", args.stages)
    logger.info("")

    for stage in args.stages:
        if stage not in STAGE_ORDER:
            logger.error("Unknown stage: %s", stage)
            sys.exit(1)

        logger.info("Starting stage: %s", stage)
        run_stage(stage, config, args.open_instruct_path, args.dry_run)
        logger.info("Completed stage: %s", stage)
        logger.info("")

    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
