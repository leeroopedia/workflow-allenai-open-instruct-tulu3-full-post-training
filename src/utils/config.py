"""
Configuration loading and validation for the post-training pipeline.

Handles reading YAML experiment configs and providing structured
configuration objects for each training stage.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class SFTConfig:
    """Configuration for the Supervised Fine-Tuning stage."""

    model_name_or_path: str = "meta-llama/Llama-3.1-8B"
    dataset_mixer_list: list[str] = field(
        default_factory=lambda: ["allenai/tulu-3-sft-mixture", "1.0"]
    )
    max_seq_length: int = 4096
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    learning_rate: float = 5e-06
    lr_scheduler_type: str = "linear"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    num_train_epochs: int = 2
    use_flash_attn: bool = True
    gradient_checkpointing: bool = True
    deepspeed_config: str = "config/deepspeed/zero3_no_offloading.json"
    num_nodes: int = 8
    gpus_per_node: int = 8
    seed: int = 8
    output_dir: str = "output/sft"
    chat_template: str = "tulu"
    use_slow_tokenizer: bool = True
    with_tracking: bool = True
    report_to: str = "wandb"
    logging_steps: int = 1


@dataclass
class RewardModelConfig:
    """Configuration for the Reward Model training stage."""

    model_name_or_path: str = ""  # Set to SFT output
    dataset_mixer_list: list[str] = field(
        default_factory=lambda: ["allenai/llama-3.1-tulu-3-8b-preference-mixture", "1.0"]
    )
    max_token_length: int = 4096
    max_prompt_token_length: int = 2048
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-06
    lr_scheduler_type: str = "linear"
    num_train_epochs: int = 1
    gradient_checkpointing: bool = True
    deepspeed_config: str = "config/deepspeed/zero3_no_offloading.json"
    num_nodes: int = 2
    gpus_per_node: int = 8
    seed: int = 8
    output_dir: str = "output/reward_model"
    with_tracking: bool = True


@dataclass
class DPOConfig:
    """Configuration for the Direct Preference Optimization stage."""

    model_name_or_path: str = ""  # Set to SFT output
    dataset_mixer_list: list[str] = field(
        default_factory=lambda: ["allenai/llama-3.1-tulu-3-8b-preference-mixture", "1.0"]
    )
    max_seq_length: int = 2048
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 5e-07
    lr_scheduler_type: str = "linear"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    num_epochs: int = 1
    loss_type: str = "dpo_norm"
    beta: float = 5.0
    use_flash_attn: bool = True
    gradient_checkpointing: bool = True
    deepspeed_config: str = "config/deepspeed/zero3_no_offloading.json"
    num_nodes: int = 4
    gpus_per_node: int = 8
    seed: int = 8
    output_dir: str = "output/dpo"
    use_slow_tokenizer: bool = True
    with_tracking: bool = True


@dataclass
class RLVRConfig:
    """Configuration for the RLVR (GRPO) training stage."""

    model_name_or_path: str = ""  # Set to DPO output
    dataset_mixer_list: list[str] = field(
        default_factory=lambda: ["allenai/RLVR-GSM-MATH-IF-Mixed-Constraints", "1.0"]
    )
    beta: float = 0.01
    num_unique_prompts_rollout: int = 64
    num_samples_per_prompt_rollout: int = 16
    learning_rate: float = 5e-07
    lr_scheduler_type: str = "constant"
    max_token_length: int = 2048
    max_prompt_token_length: int = 2048
    response_length: int = 2048
    pack_length: int = 4096
    temperature: float = 1.0
    deepspeed_stage: int = 2
    per_device_train_batch_size: int = 1
    num_mini_batches: int = 2
    num_learners_per_node: int = 6
    vllm_tensor_parallel_size: int = 1
    vllm_num_engines: int = 2
    num_epochs: int = 1
    apply_verifiable_reward: bool = True
    non_stop_penalty: bool = True
    non_stop_penalty_value: float = 0.0
    gradient_checkpointing: bool = True
    num_nodes: int = 1
    gpus_per_node: int = 8
    seed: int = 1
    output_dir: str = "output/rlvr"
    chat_template_name: str = "tulu"
    with_tracking: bool = True
    total_episodes: int = 2_000_000
    local_eval_every: int = 20
    save_freq: int = 40


@dataclass
class PipelineConfig:
    """Top-level configuration for the full post-training pipeline."""

    sft: SFTConfig = field(default_factory=SFTConfig)
    reward_model: RewardModelConfig = field(default_factory=RewardModelConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)
    rlvr: RLVRConfig = field(default_factory=RLVRConfig)
    exp_name: str = "tulu3_full_pipeline"
    skip_reward_model: bool = False  # RM is optional for pure verifiable rewards


def load_config(config_path: str) -> PipelineConfig:
    """Load a pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A PipelineConfig with values from the YAML merged over defaults.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    config = PipelineConfig()

    if "sft" in raw:
        for k, v in raw["sft"].items():
            if hasattr(config.sft, k):
                setattr(config.sft, k, v)

    if "reward_model" in raw:
        for k, v in raw["reward_model"].items():
            if hasattr(config.reward_model, k):
                setattr(config.reward_model, k, v)

    if "dpo" in raw:
        for k, v in raw["dpo"].items():
            if hasattr(config.dpo, k):
                setattr(config.dpo, k, v)

    if "rlvr" in raw:
        for k, v in raw["rlvr"].items():
            if hasattr(config.rlvr, k):
                setattr(config.rlvr, k, v)

    logger.info("Loaded pipeline config from %s", config_path)
    return config
