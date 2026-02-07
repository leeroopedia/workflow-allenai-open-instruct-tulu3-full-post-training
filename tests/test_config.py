"""Tests for configuration loading and validation."""

import tempfile
from pathlib import Path

import pytest

from src.utils.config import (
    DPOConfig,
    PipelineConfig,
    RLVRConfig,
    SFTConfig,
    load_config,
)
from src.utils.helpers import adjust_gradient_accumulation, compute_effective_batch_size


class TestSFTConfig:
    def test_defaults(self):
        config = SFTConfig()
        assert config.model_name_or_path == "meta-llama/Llama-3.1-8B"
        assert config.max_seq_length == 4096
        assert config.num_train_epochs == 2
        assert config.learning_rate == 5e-06

    def test_effective_batch_size_64_gpus(self):
        """Tulu3 8B SFT uses 64 GPUs with bs=1 and grad_accum=2 -> effective=128."""
        config = SFTConfig()
        effective = compute_effective_batch_size(
            64, config.per_device_train_batch_size, config.gradient_accumulation_steps
        )
        assert effective == 128

    def test_effective_batch_size_8_gpus(self):
        """With 8 GPUs, need grad_accum=16 to match effective=128."""
        grad_accum = adjust_gradient_accumulation(
            target_batch_size=128, num_gpus=8, per_device_batch_size=1
        )
        assert grad_accum == 16


class TestDPOConfig:
    def test_defaults(self):
        config = DPOConfig()
        assert config.loss_type == "dpo_norm"
        assert config.beta == 5.0
        assert config.max_seq_length == 2048

    def test_effective_batch_size(self):
        """Tulu3 8B DPO: 32 GPUs, bs=1, grad_accum=16 -> effective=512."""
        config = DPOConfig()
        num_gpus = config.num_nodes * config.gpus_per_node  # 4 * 8 = 32
        effective = compute_effective_batch_size(
            num_gpus, config.per_device_train_batch_size, config.gradient_accumulation_steps
        )
        assert effective == 512


class TestRLVRConfig:
    def test_defaults(self):
        config = RLVRConfig()
        assert config.beta == 0.01
        assert config.num_unique_prompts_rollout == 64
        assert config.num_samples_per_prompt_rollout == 16
        assert config.deepspeed_stage == 2


class TestPipelineConfig:
    def test_defaults(self):
        config = PipelineConfig()
        assert isinstance(config.sft, SFTConfig)
        assert isinstance(config.dpo, DPOConfig)
        assert isinstance(config.rlvr, RLVRConfig)


class TestLoadConfig:
    def test_load_yaml(self, tmp_path):
        config_content = """
sft:
  model_name_or_path: "test-model"
  learning_rate: 1e-05
dpo:
  beta: 3.0
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)

        config = load_config(str(config_file))
        assert config.sft.model_name_or_path == "test-model"
        assert config.sft.learning_rate == 1e-05
        assert config.dpo.beta == 3.0
        # Unchanged defaults
        assert config.sft.max_seq_length == 4096

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")


class TestHelpers:
    def test_compute_effective_batch_size(self):
        assert compute_effective_batch_size(8, 1, 16) == 128
        assert compute_effective_batch_size(64, 1, 2) == 128
        assert compute_effective_batch_size(32, 1, 16) == 512

    def test_adjust_gradient_accumulation(self):
        assert adjust_gradient_accumulation(128, 64, 1) == 2
        assert adjust_gradient_accumulation(128, 8, 1) == 16
        assert adjust_gradient_accumulation(512, 32, 1) == 16

    def test_adjust_gradient_accumulation_error(self):
        with pytest.raises(ValueError):
            adjust_gradient_accumulation(128, 7, 1)  # Not divisible
