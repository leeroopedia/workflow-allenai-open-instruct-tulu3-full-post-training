"""
Reward Model trainer.

Implements the reward model training stage, which trains a scalar
score head on top of the SFT model using pairwise preference data
and a logsigmoid ranking loss.

Reference: open_instruct/reward_modeling.py from the Open Instruct repository.
"""

import logging
from pathlib import Path

from src.utils.config import RewardModelConfig
from src.utils.helpers import build_accelerate_command, compute_effective_batch_size

logger = logging.getLogger(__name__)


def build_reward_model_command(
    config: RewardModelConfig,
    open_instruct_path: str = ".",
    machine_rank: int = 0,
    main_process_ip: str = "localhost",
    main_process_port: int = 29400,
) -> list[str]:
    """Build the accelerate launch command for reward model training.

    Args:
        config: Reward model configuration with hyperparameters.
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
    logger.info("Reward model effective batch size: %d", effective_bs)

    script_path = str(Path(open_instruct_path) / "open_instruct" / "reward_modeling.py")

    training_args = {
        "exp_name": "tulu3_rm",
        "model_name_or_path": config.model_name_or_path,
        "model_revision": "main",
        "tokenizer_name": config.model_name_or_path,
        "tokenizer_revision": "main",
        "use_slow_tokenizer": True,
        "dataset_mixer_list": " ".join(config.dataset_mixer_list),
        "max_token_length": config.max_token_length,
        "max_prompt_token_length": config.max_prompt_token_length,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": config.lr_scheduler_type,
        "num_train_epochs": config.num_train_epochs,
        "gradient_checkpointing": True,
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


def print_reward_model_summary(config: RewardModelConfig) -> None:
    """Print a summary of the reward model stage configuration.

    Args:
        config: The reward model configuration to summarize.
    """
    num_gpus = config.num_nodes * config.gpus_per_node
    effective_bs = compute_effective_batch_size(
        num_gpus, config.per_device_train_batch_size,
        config.gradient_accumulation_steps,
    )

    logger.info("=" * 60)
    logger.info("Stage 2: Reward Model Training")
    logger.info("=" * 60)
    logger.info("  Model:              %s", config.model_name_or_path)
    logger.info("  Dataset:            %s", config.dataset_mixer_list)
    logger.info("  Max token length:   %d", config.max_token_length)
    logger.info("  Epochs:             %d", config.num_train_epochs)
    logger.info("  Learning rate:      %s", config.learning_rate)
    logger.info("  GPUs:               %d (%d nodes x %d)", num_gpus, config.num_nodes, config.gpus_per_node)
    logger.info("  Effective batch:    %d", effective_bs)
    logger.info("  Output:             %s", config.output_dir)
    logger.info("=" * 60)
