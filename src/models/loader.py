"""
Model loading utilities for the Tulu 3 post-training pipeline.

Handles loading pretrained models with optional LoRA adapters,
flash attention configuration, and gradient checkpointing.
"""

import logging
from typing import Optional

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)


def load_causal_lm(
    model_name_or_path: str,
    torch_dtype: torch.dtype = torch.bfloat16,
    use_flash_attn: bool = True,
    gradient_checkpointing: bool = True,
    use_lora: bool = False,
    lora_rank: int = 64,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    low_cpu_mem_usage: bool = True,
    revision: Optional[str] = None,
) -> PreTrainedModel:
    """Load a causal language model for SFT or DPO training.

    Args:
        model_name_or_path: HuggingFace model name or local checkpoint path.
        torch_dtype: Data type for model weights.
        use_flash_attn: Whether to enable flash attention 2.
        gradient_checkpointing: Whether to enable gradient checkpointing.
        use_lora: Whether to apply LoRA adapter.
        lora_rank: LoRA rank dimension.
        lora_alpha: LoRA scaling factor.
        lora_dropout: LoRA dropout probability.
        low_cpu_mem_usage: Whether to use low CPU memory mode during loading.
        revision: Specific model version to load.

    Returns:
        The loaded PreTrainedModel ready for training.
    """
    logger.info("Loading causal LM: %s", model_name_or_path)

    attn_implementation = "flash_attention_2" if use_flash_attn else "eager"

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        low_cpu_mem_usage=low_cpu_mem_usage,
        revision=revision,
    )

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_config)
        logger.info(
            "LoRA applied (rank=%d, alpha=%d)", lora_rank, lora_alpha
        )
        model.print_trainable_parameters()

    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model loaded: %.2fB parameters (%.2fB trainable)",
        param_count / 1e9,
        trainable_count / 1e9,
    )

    return model


def load_reward_model(
    model_name_or_path: str,
    num_labels: int = 1,
    torch_dtype: torch.dtype = torch.bfloat16,
    use_flash_attn: bool = True,
    gradient_checkpointing: bool = True,
    revision: Optional[str] = None,
) -> PreTrainedModel:
    """Load a sequence classification model for reward modeling.

    Loads a pretrained model with a scalar score head for training
    as a reward model on preference data.

    Args:
        model_name_or_path: HuggingFace model name or local checkpoint path.
        num_labels: Number of output labels (1 for scalar reward).
        torch_dtype: Data type for model weights.
        use_flash_attn: Whether to enable flash attention 2.
        gradient_checkpointing: Whether to enable gradient checkpointing.
        revision: Specific model version to load.

    Returns:
        A PreTrainedModel configured for sequence classification.
    """
    logger.info("Loading reward model: %s", model_name_or_path)

    attn_implementation = "flash_attention_2" if use_flash_attn else "eager"

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        revision=revision,
    )

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Initialize the score head with small weights
    import torch.nn as nn
    if hasattr(model, "score"):
        nn.init.normal_(model.score.weight, std=1 / (model.config.hidden_size + 1))
        logger.info("Score head initialized with std=1/(hidden_size+1)")

    logger.info("Reward model loaded with %d label(s)", num_labels)
    return model


def resize_embeddings_if_needed(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
) -> None:
    """Resize model embeddings if the tokenizer has more tokens.

    Args:
        model: The loaded model.
        tokenizer: The tokenizer (possibly with added special tokens).
    """
    if len(tokenizer) > model.config.vocab_size:
        logger.info(
            "Resizing embeddings: %d -> %d",
            model.config.vocab_size,
            len(tokenizer),
        )
        model.resize_token_embeddings(len(tokenizer))


def save_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    output_dir: str,
    use_lora: bool = False,
) -> None:
    """Save model and tokenizer to disk.

    Args:
        model: The trained model.
        tokenizer: The tokenizer.
        output_dir: Directory to save to.
        use_lora: Whether the model uses LoRA (saves adapter only).
    """
    logger.info("Saving model to %s", output_dir)

    if use_lora:
        model.save_pretrained(output_dir)
    else:
        model.save_pretrained(output_dir, safe_serialization=True)

    tokenizer.save_pretrained(output_dir)
    logger.info("Model and tokenizer saved to %s", output_dir)
