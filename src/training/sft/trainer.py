"""
Supervised Fine-Tuning (SFT) trainer.

Implements the first stage of the Tulu 3 post-training pipeline:
fine-tuning a base pretrained model on a curated instruction-following
dataset mixture using Accelerate and DeepSpeed.

Reference: open_instruct/finetune.py from the Open Instruct repository.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.utils.config import SFTConfig
from src.utils.helpers import build_accelerate_command, compute_effective_batch_size

logger = logging.getLogger(__name__)


def build_sft_command(
    config: SFTConfig,
    open_instruct_path: str = ".",
    machine_rank: int = 0,
    main_process_ip: str = "localhost",
    main_process_port: int = 29400,
) -> list[str]:
    """Build the accelerate launch command for SFT training.

    Constructs the full command line for launching supervised fine-tuning
    using Accelerate with DeepSpeed, matching the exact parameters used
    in the Tulu 3 recipe.

    Args:
        config: SFT configuration with hyperparameters.
        open_instruct_path: Path to the open-instruct repository root.
        machine_rank: Rank of this node in multi-node training.
        main_process_ip: IP address of the main node.
        main_process_port: Port for the main process.

    Returns:
        A list of command arguments ready for subprocess execution.
    """
    num_processes = config.num_nodes * config.gpus_per_node
    effective_bs = compute_effective_batch_size(
        num_processes, config.per_device_train_batch_size,
        config.gradient_accumulation_steps,
    )
    logger.info("SFT effective batch size: %d", effective_bs)

    script_path = str(Path(open_instruct_path) / "open_instruct" / "finetune.py")

    training_args = {
        "exp_name": "tulu3_sft",
        "model_name_or_path": config.model_name_or_path,
        "model_revision": "main",
        "tokenizer_name": config.model_name_or_path,
        "tokenizer_revision": "main",
        "use_slow_tokenizer": True,
        "chat_template": config.chat_template,
        "dataset_mixer_list": " ".join(config.dataset_mixer_list),
        "max_seq_length": config.max_seq_length,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": config.lr_scheduler_type,
        "warmup_ratio": config.warmup_ratio,
        "weight_decay": config.weight_decay,
        "num_train_epochs": config.num_train_epochs,
        "use_flash_attn": True,
        "gradient_checkpointing": True,
        "logging_steps": config.logging_steps,
        "seed": config.seed,
        "output_dir": config.output_dir,
    }

    if config.with_tracking:
        training_args["with_tracking"] = True
        training_args["report_to"] = config.report_to

    cmd = build_accelerate_command(
        script_path=script_path,
        num_processes=num_processes,
        deepspeed_config=config.deepspeed_config,
        num_machines=config.num_nodes,
        machine_rank=machine_rank,
        main_process_ip=main_process_ip,
        main_process_port=main_process_port,
        extra_args=training_args,
    )

    return cmd


def print_sft_summary(config: SFTConfig) -> None:
    """Print a summary of the SFT stage configuration.

    Args:
        config: The SFT configuration to summarize.
    """
    num_gpus = config.num_nodes * config.gpus_per_node
    effective_bs = compute_effective_batch_size(
        num_gpus, config.per_device_train_batch_size,
        config.gradient_accumulation_steps,
    )

    logger.info("=" * 60)
    logger.info("Stage 1: Supervised Fine-Tuning (SFT)")
    logger.info("=" * 60)
    logger.info("  Model:              %s", config.model_name_or_path)
    logger.info("  Dataset:            %s", config.dataset_mixer_list)
    logger.info("  Max seq length:     %d", config.max_seq_length)
    logger.info("  Epochs:             %d", config.num_train_epochs)
    logger.info("  Learning rate:      %s", config.learning_rate)
    logger.info("  Scheduler:          %s", config.lr_scheduler_type)
    logger.info("  Warmup ratio:       %s", config.warmup_ratio)
    logger.info("  GPUs:               %d (%d nodes x %d)", num_gpus, config.num_nodes, config.gpus_per_node)
    logger.info("  Effective batch:    %d", effective_bs)
    logger.info("  Output:             %s", config.output_dir)
    logger.info("=" * 60)
