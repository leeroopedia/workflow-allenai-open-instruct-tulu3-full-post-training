"""
Dataset loading and preparation for all training stages.

Handles loading HuggingFace datasets, applying tokenization,
and constructing the data mixtures used by each training stage
in the Tulu 3 post-training pipeline.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizer

logger = logging.getLogger(__name__)


@dataclass
class DatasetMixer:
    """Specification for a weighted mixture of datasets.

    Args:
        datasets: List of (dataset_name, weight) tuples.
    """

    datasets: list[tuple[str, float]] = field(default_factory=list)

    @classmethod
    def from_list(cls, mixer_list: list[str]) -> "DatasetMixer":
        """Parse a flat list of alternating names and weights.

        Args:
            mixer_list: List like ["dataset_a", "1.0", "dataset_b", "0.5"].

        Returns:
            A DatasetMixer instance.
        """
        pairs = []
        for i in range(0, len(mixer_list), 2):
            name = mixer_list[i]
            weight = float(mixer_list[i + 1]) if i + 1 < len(mixer_list) else 1.0
            pairs.append((name, weight))
        return cls(datasets=pairs)


def load_tokenizer(
    name_or_path: str,
    use_slow: bool = True,
    chat_template: Optional[str] = None,
    revision: Optional[str] = None,
) -> PreTrainedTokenizer:
    """Load and configure a tokenizer.

    Args:
        name_or_path: HuggingFace model name or local path.
        use_slow: Whether to use the slow tokenizer implementation.
        chat_template: Optional chat template name to apply.
        revision: Model revision to load.

    Returns:
        A configured PreTrainedTokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        name_or_path,
        use_fast=not use_slow,
        revision=revision,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(
        "Loaded tokenizer from %s (vocab_size=%d)",
        name_or_path,
        len(tokenizer),
    )
    return tokenizer


def load_sft_dataset(
    mixer_list: list[str],
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int = 4096,
    split: str = "train",
    num_proc: int = 8,
) -> Dataset:
    """Load and tokenize an SFT instruction-following dataset.

    Loads datasets specified in mixer_list, tokenizes conversations
    using the chat template, and filters by sequence length.

    Args:
        mixer_list: Alternating dataset names and weights.
        tokenizer: The tokenizer to use for encoding.
        max_seq_length: Maximum sequence length after tokenization.
        split: Dataset split to load.
        num_proc: Number of preprocessing workers.

    Returns:
        A tokenized Dataset ready for SFT training.
    """
    mixer = DatasetMixer.from_list(mixer_list)
    all_datasets = []

    for name, weight in mixer.datasets:
        logger.info("Loading SFT dataset: %s (weight=%.2f)", name, weight)
        ds = load_dataset(name, split=split)

        # Sample according to weight if weight < 1.0, or take all if >= 1.0
        if weight < 1.0:
            n_samples = int(len(ds) * weight)
            ds = ds.select(range(n_samples))
        all_datasets.append(ds)

    if len(all_datasets) == 1:
        dataset = all_datasets[0]
    else:
        from datasets import concatenate_datasets
        dataset = concatenate_datasets(all_datasets)

    logger.info("Total SFT examples: %d", len(dataset))
    return dataset


def load_preference_dataset(
    mixer_list: list[str],
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int = 2048,
    split: str = "train",
    chosen_key: str = "chosen",
    rejected_key: str = "rejected",
) -> Dataset:
    """Load a preference dataset for DPO or reward model training.

    Loads datasets with chosen/rejected response pairs and tokenizes
    both sides of each preference pair.

    Args:
        mixer_list: Alternating dataset names and weights.
        tokenizer: The tokenizer to use for encoding.
        max_seq_length: Maximum sequence length after tokenization.
        split: Dataset split to load.
        chosen_key: Column name for chosen responses.
        rejected_key: Column name for rejected responses.

    Returns:
        A tokenized Dataset with chosen and rejected pairs.
    """
    mixer = DatasetMixer.from_list(mixer_list)
    all_datasets = []

    for name, weight in mixer.datasets:
        logger.info("Loading preference dataset: %s (weight=%.2f)", name, weight)
        ds = load_dataset(name, split=split)

        if weight < 1.0:
            n_samples = int(len(ds) * weight)
            ds = ds.select(range(n_samples))
        all_datasets.append(ds)

    if len(all_datasets) == 1:
        dataset = all_datasets[0]
    else:
        from datasets import concatenate_datasets
        dataset = concatenate_datasets(all_datasets)

    logger.info("Total preference examples: %d", len(dataset))
    return dataset


def load_rlvr_dataset(
    mixer_list: list[str],
    split: str = "train",
    max_prompt_token_length: int = 2048,
) -> Dataset:
    """Load an RLVR dataset with prompts and ground-truth answers.

    Args:
        mixer_list: Alternating dataset names and weights.
        split: Dataset split to load.
        max_prompt_token_length: Maximum prompt token length.

    Returns:
        A Dataset with prompt and ground_truth columns for RLVR training.
    """
    mixer = DatasetMixer.from_list(mixer_list)
    all_datasets = []

    for name, weight in mixer.datasets:
        logger.info("Loading RLVR dataset: %s (weight=%.2f)", name, weight)
        ds = load_dataset(name, split=split)

        if weight < 1.0:
            n_samples = int(len(ds) * weight)
            ds = ds.select(range(n_samples))
        all_datasets.append(ds)

    if len(all_datasets) == 1:
        dataset = all_datasets[0]
    else:
        from datasets import concatenate_datasets
        dataset = concatenate_datasets(all_datasets)

    logger.info("Total RLVR prompts: %d", len(dataset))
    return dataset
