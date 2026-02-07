"""
RLVR (GRPO) trainer.

Implements the final stage of the Tulu 3 pipeline: reinforcement learning
with verifiable rewards using GRPO (Group Relative Policy Optimization).
This stage uses vLLM for async generation and ground-truth verifiers
(math, instruction-following) for reward computation.

Reference: open_instruct/grpo_fast.py from the Open Instruct repository.
"""

import logging
from pathlib import Path
from typing import Optional

from src.utils.config import RLVRConfig

logger = logging.getLogger(__name__)


def build_rlvr_command(
    config: RLVRConfig,
    open_instruct_path: str = ".",
    ray_setup_script: Optional[str] = None,
) -> list[str]:
    """Build the command for GRPO/RLVR training.

    Unlike SFT and DPO which use Accelerate, GRPO uses Ray for distributed
    coordination between training workers and vLLM inference engines.

    Args:
        config: RLVR configuration with hyperparameters.
        open_instruct_path: Path to the open-instruct repository root.
        ray_setup_script: Optional path to a Ray cluster setup script.

    Returns:
        A list of command arguments. If ray_setup_script is provided,
        the command includes sourcing it first.
    """
    script_path = str(Path(open_instruct_path) / "open_instruct" / "grpo_fast.py")

    cmd = ["python", script_path]

    args = {
        "exp_name": "tulu3_grpo",
        "beta": config.beta,
        "num_unique_prompts_rollout": config.num_unique_prompts_rollout,
        "num_samples_per_prompt_rollout": config.num_samples_per_prompt_rollout,
        "kl_estimator": 2,
        "learning_rate": config.learning_rate,
        "dataset_mixer_list": " ".join(config.dataset_mixer_list),
        "dataset_mixer_list_splits": "train",
        "dataset_mixer_eval_list": f"{config.dataset_mixer_list[0]} 16",
        "dataset_mixer_eval_list_splits": "train",
        "max_token_length": config.max_token_length,
        "max_prompt_token_length": config.max_prompt_token_length,
        "response_length": config.response_length,
        "pack_length": config.pack_length,
        "model_name_or_path": config.model_name_or_path,
        "apply_verifiable_reward": str(config.apply_verifiable_reward),
        "non_stop_penalty": str(config.non_stop_penalty),
        "non_stop_penalty_value": config.non_stop_penalty_value,
        "temperature": config.temperature,
        "chat_template_name": config.chat_template_name,
        "total_episodes": config.total_episodes,
        "deepspeed_stage": config.deepspeed_stage,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "num_mini_batches": config.num_mini_batches,
        "num_learners_per_node": config.num_learners_per_node,
        "num_epochs": config.num_epochs,
        "vllm_tensor_parallel_size": config.vllm_tensor_parallel_size,
        "vllm_num_engines": config.vllm_num_engines,
        "lr_scheduler_type": config.lr_scheduler_type,
        "seed": config.seed,
        "local_eval_every": config.local_eval_every,
        "save_freq": config.save_freq,
        "gradient_checkpointing": True,
        "gather_whole_model": False,
        "output_dir": config.output_dir,
    }

    if config.with_tracking:
        args["with_tracking"] = True

    for key, value in args.items():
        cmd.append(f"--{key}")
        if value is not True:
            cmd.append(str(value))

    return cmd


def print_rlvr_summary(config: RLVRConfig) -> None:
    """Print a summary of the RLVR/GRPO stage configuration.

    Args:
        config: The RLVR configuration to summarize.
    """
    num_gpus = config.num_nodes * config.gpus_per_node

    logger.info("=" * 60)
    logger.info("Stage 4: RLVR Training (GRPO)")
    logger.info("=" * 60)
    logger.info("  Model:              %s", config.model_name_or_path)
    logger.info("  Dataset:            %s", config.dataset_mixer_list)
    logger.info("  Beta (KL coeff):    %s", config.beta)
    logger.info("  Prompts/rollout:    %d", config.num_unique_prompts_rollout)
    logger.info("  Samples/prompt:     %d", config.num_samples_per_prompt_rollout)
    logger.info("  Response length:    %d", config.response_length)
    logger.info("  Pack length:        %d", config.pack_length)
    logger.info("  Learning rate:      %s", config.learning_rate)
    logger.info("  Temperature:        %s", config.temperature)
    logger.info("  Total episodes:     %d", config.total_episodes)
    logger.info("  GPUs:               %d (%d nodes x %d)", num_gpus, config.num_nodes, config.gpus_per_node)
    logger.info("  Learners/node:      %d", config.num_learners_per_node)
    logger.info("  vLLM engines:       %d", config.vllm_num_engines)
    logger.info("  DeepSpeed stage:    %d", config.deepspeed_stage)
    logger.info("  Output:             %s", config.output_dir)
    logger.info("=" * 60)
