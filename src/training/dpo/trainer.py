"""
Direct Preference Optimization (DPO) trainer.

Implements the DPO stage of the Tulu 3 pipeline, which aligns the SFT model
with human preferences using chosen/rejected response pairs and the
length-normalized DPO loss (dpo_norm).

Reference: open_instruct/dpo_tune_cache.py from the Open Instruct repository.
"""

import logging
from pathlib import Path

from src.utils.config import DPOConfig
from src.utils.helpers import build_accelerate_command, compute_effective_batch_size

logger = logging.getLogger(__name__)


def build_dpo_command(
    config: DPOConfig,
    open_instruct_path: str = ".",
    machine_rank: int = 0,
    main_process_ip: str = "localhost",
    main_process_port: int = 29400,
) -> list[str]:
    """Build the accelerate launch command for DPO training.

    Constructs the full command line for launching DPO preference
    training, using reference logprob caching for efficiency.

    Args:
        config: DPO configuration with hyperparameters.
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
    logger.info("DPO effective batch size: %d", effective_bs)

    script_path = str(Path(open_instruct_path) / "open_instruct" / "dpo_tune_cache.py")

    training_args = {
        "exp_name": "tulu3_dpo",
        "model_name_or_path": config.model_name_or_path,
        "model_revision": "main",
        "tokenizer_name": config.model_name_or_path,
        "tokenizer_revision": "main",
        "use_slow_tokenizer": True,
        "mixer_list": " ".join(config.dataset_mixer_list),
        "max_seq_length": config.max_seq_length,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": config.lr_scheduler_type,
        "warmup_ratio": config.warmup_ratio,
        "weight_decay": config.weight_decay,
        "num_epochs": config.num_epochs,
        "loss_type": config.loss_type,
        "beta": config.beta,
        "use_flash_attn": True,
        "gradient_checkpointing": True,
        "logging_steps": 1,
        "seed": config.seed,
        "output_dir": config.output_dir,
    }

    if config.with_tracking:
        training_args["with_tracking"] = True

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


def print_dpo_summary(config: DPOConfig) -> None:
    """Print a summary of the DPO stage configuration.

    Args:
        config: The DPO configuration to summarize.
    """
    num_gpus = config.num_nodes * config.gpus_per_node
    effective_bs = compute_effective_batch_size(
        num_gpus, config.per_device_train_batch_size,
        config.gradient_accumulation_steps,
    )

    logger.info("=" * 60)
    logger.info("Stage 3: Direct Preference Optimization (DPO)")
    logger.info("=" * 60)
    logger.info("  Model:              %s", config.model_name_or_path)
    logger.info("  Dataset:            %s", config.dataset_mixer_list)
    logger.info("  Max seq length:     %d", config.max_seq_length)
    logger.info("  Epochs:             %d", config.num_epochs)
    logger.info("  Learning rate:      %s", config.learning_rate)
    logger.info("  Loss type:          %s", config.loss_type)
    logger.info("  Beta:               %s", config.beta)
    logger.info("  Warmup ratio:       %s", config.warmup_ratio)
    logger.info("  GPUs:               %d (%d nodes x %d)", num_gpus, config.num_nodes, config.gpus_per_node)
    logger.info("  Effective batch:    %d", effective_bs)
    logger.info("  Output:             %s", config.output_dir)
    logger.info("=" * 60)
