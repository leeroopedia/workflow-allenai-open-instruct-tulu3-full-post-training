# Tulu 3 Full Post-Training Pipeline

> Complete three-stage post-training pipeline (SFT, DPO, RLVR) for transforming base pretrained language models into high-quality instruction-following models, following the Tulu 3 recipe from Allen AI.

## Overview

### What is this?

This repository implements the full Tulu 3 post-training pipeline that takes a base pretrained language model (like Llama 3.1) and transforms it into an instruction-following model through three sequential training stages. Each stage builds on the previous one, progressively improving the model's ability to follow instructions, align with human preferences, and solve verifiable reasoning tasks.

### Why use this?

Training a production-quality instruction-following LLM requires carefully orchestrating multiple training stages with specific hyperparameters, data mixtures, and infrastructure configurations. This pipeline codifies the exact recipe that produced the [Tulu 3 model family](https://huggingface.co/collections/allenai/tulu-3-models-673b8e0dc3512e30e7dc54f5), making it reproducible and adaptable for new base models.

Without this, you would need to manually configure and run each stage, manage checkpoint handoffs between stages, tune hyperparameters independently, and coordinate multi-node distributed training -- all from scratch.

### When to use this?

Use this pipeline when you want to:

- Reproduce a Tulu 3 model from a base pretrained checkpoint
- Build a custom post-training pipeline following the SFT -> DPO -> RLVR pattern
- Adapt the Tulu 3 recipe to a new base model (e.g., a different Llama variant or OLMo)
- Understand the training configurations behind state-of-the-art instruction-tuned models

**Example use cases:**
- Reproducing `allenai/Llama-3.1-Tulu-3-8B` from `meta-llama/Llama-3.1-8B`
- Training a custom instruction model on your own SFT/preference data mixtures
- Running individual stages (e.g., only DPO) with custom checkpoints

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPUs (minimum 8x GPUs for single-node; up to 64 GPUs for full reproduction)
- [Open Instruct](https://github.com/allenai/open-instruct) repository cloned locally
- HuggingFace account with access to the required model and dataset repositories

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-allenai-open-instruct-tulu3-full-post-training.git
cd workflow-allenai-open-instruct-tulu3-full-post-training
pip install -r requirements.txt
```

### Basic Usage

Run the full pipeline with a dry run to inspect commands:

```bash
python scripts/run_pipeline.py \
    --config config/experiments/tulu3_8b.yaml \
    --open-instruct-path /path/to/open-instruct \
    --dry-run
```

Run a single stage (e.g., SFT only):

```bash
python scripts/run_sft.py \
    --config config/experiments/tulu3_8b.yaml \
    --open-instruct-path /path/to/open-instruct \
    --dry-run
```

---

## Project Structure

```
workflow-allenai-open-instruct-tulu3-full-post-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── deepspeed/
│   │   ├── zero3_no_offloading.json    # DeepSpeed ZeRO Stage 3 config
│   │   └── zero2.json                  # DeepSpeed ZeRO Stage 2 config (RLVR)
│   └── experiments/
│       └── tulu3_8b.yaml               # Default Tulu 3 8B hyperparameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py                  # Dataset loading for all stages
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py                   # Model loading (causal LM, reward model)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── sft/
│   │   │   ├── __init__.py
│   │   │   └── trainer.py              # SFT command builder and config
│   │   ├── dpo/
│   │   │   ├── __init__.py
│   │   │   └── trainer.py              # DPO command builder and config
│   │   ├── reward_model/
│   │   │   ├── __init__.py
│   │   │   └── trainer.py              # Reward model command builder
│   │   └── rlvr/
│   │       ├── __init__.py
│   │       └── trainer.py              # RLVR/GRPO command builder
│   └── utils/
│       ├── __init__.py
│       ├── config.py                   # Configuration dataclasses and YAML loading
│       └── helpers.py                  # Shared utilities (batch size, commands)
├── scripts/
│   ├── run_pipeline.py                 # Full pipeline orchestrator
│   ├── run_sft.py                      # Standalone SFT entry point
│   ├── run_dpo.py                      # Standalone DPO entry point
│   ├── run_reward_model.py             # Standalone RM entry point
│   └── run_rlvr.py                     # Standalone RLVR/GRPO entry point
└── tests/
    ├── __init__.py
    └── test_config.py                  # Configuration and helper tests
```

**Why this structure?** This is an ML training pipeline with four distinct training stages, each with different infrastructure requirements (different GPU counts, different distributed frameworks). The structure separates each stage into its own module under `src/training/`, shares common data loading and model utilities, and provides both a unified pipeline orchestrator and standalone per-stage entry points in `scripts/`. Configuration is separated into `config/` to keep hyperparameters out of code.

---

## Configuration

All hyperparameters are managed through YAML configuration files in `config/experiments/`.

### Experiment Config Structure

The config file defines parameters for each stage:

```yaml
sft:
  model_name_or_path: "meta-llama/Llama-3.1-8B"
  learning_rate: 5e-06
  num_train_epochs: 2
  ...

dpo:
  model_name_or_path: "${sft.output_dir}"
  loss_type: "dpo_norm"
  beta: 5
  ...

rlvr:
  model_name_or_path: "${dpo.output_dir}"
  beta: 0.01
  ...
```

### Key Parameters

#### SFT Stage

| Parameter | Description | Default (8B) |
|-----------|-------------|--------------|
| `model_name_or_path` | Base pretrained model | `meta-llama/Llama-3.1-8B` |
| `dataset_mixer_list` | SFT training data mixture | `allenai/tulu-3-sft-mixture` |
| `max_seq_length` | Maximum sequence length | `4096` |
| `learning_rate` | Peak learning rate | `5e-06` |
| `num_train_epochs` | Number of training epochs | `2` |
| `num_nodes` | Number of compute nodes | `8` |

#### DPO Stage

| Parameter | Description | Default (8B) |
|-----------|-------------|--------------|
| `model_name_or_path` | SFT checkpoint path | SFT output |
| `dataset_mixer_list` | Preference data mixture | `allenai/llama-3.1-tulu-3-8b-preference-mixture` |
| `loss_type` | DPO loss variant | `dpo_norm` |
| `beta` | DPO temperature parameter | `5` |
| `learning_rate` | Peak learning rate | `5e-07` |
| `num_nodes` | Number of compute nodes | `4` |

#### RLVR Stage

| Parameter | Description | Default (8B) |
|-----------|-------------|--------------|
| `model_name_or_path` | DPO checkpoint path | DPO output |
| `dataset_mixer_list` | RLVR prompts with ground truth | `allenai/RLVR-GSM-MATH-IF-Mixed-Constraints` |
| `beta` | KL divergence coefficient | `0.01` |
| `num_unique_prompts_rollout` | Prompts per rollout batch | `64` |
| `num_samples_per_prompt_rollout` | Generations per prompt | `16` |
| `temperature` | Sampling temperature | `1.0` |
| `vllm_num_engines` | Number of vLLM inference engines | `2` |

### Scaling to Different GPU Counts

The effective batch size must remain constant when changing GPU count. Use this formula:

```
effective_batch_size = num_gpus * per_device_batch_size * gradient_accumulation_steps
```

For the 8B SFT stage (target effective batch size = 128):

| GPUs | per_device_batch_size | gradient_accumulation_steps |
|------|-----------------------|-----------------------------|
| 64   | 1                     | 2                           |
| 32   | 1                     | 4                           |
| 8    | 1                     | 16                          |

---

## Detailed Usage

### Running the Full Pipeline

The pipeline orchestrator runs all stages sequentially, automatically passing checkpoints between stages:

```bash
python scripts/run_pipeline.py \
    --config config/experiments/tulu3_8b.yaml \
    --open-instruct-path /path/to/open-instruct
```

Run specific stages only:

```bash
# Run only SFT and DPO (skip RM and RLVR)
python scripts/run_pipeline.py \
    --config config/experiments/tulu3_8b.yaml \
    --stages sft dpo \
    --open-instruct-path /path/to/open-instruct
```

Resume from an existing SFT checkpoint:

```bash
python scripts/run_pipeline.py \
    --config config/experiments/tulu3_8b.yaml \
    --stages dpo rlvr \
    --sft-output /path/to/sft/checkpoint \
    --open-instruct-path /path/to/open-instruct
```

### Running Individual Stages

Each stage can be run independently with its own script:

```bash
# SFT
python scripts/run_sft.py \
    --config config/experiments/tulu3_8b.yaml \
    --model meta-llama/Llama-3.1-8B \
    --output-dir output/my_sft \
    --open-instruct-path /path/to/open-instruct

# DPO
python scripts/run_dpo.py \
    --config config/experiments/tulu3_8b.yaml \
    --model output/my_sft \
    --open-instruct-path /path/to/open-instruct

# Reward Model
python scripts/run_reward_model.py \
    --config config/experiments/tulu3_8b.yaml \
    --model output/my_sft \
    --open-instruct-path /path/to/open-instruct

# RLVR
python scripts/run_rlvr.py \
    --config config/experiments/tulu3_8b.yaml \
    --model output/my_dpo \
    --open-instruct-path /path/to/open-instruct
```

### Pipeline Flow

```
Base Model (e.g., Llama 3.1 8B)
    │
    ▼
┌─────────────────┐
│  Stage 1: SFT   │  Supervised fine-tuning on instruction data
│  (8 nodes, 64 GPU) │  Dataset: tulu-3-sft-mixture
└────────┬────────┘
         │
    SFT Checkpoint
    ┌────┴────┐
    │         │
    ▼         ▼
┌────────┐ ┌────────────┐
│ Stage 2│ │  Stage 3   │
│   RM   │ │    DPO     │  Preference optimization
│(2 nodes)│ │ (4 nodes)  │  Loss: dpo_norm, beta=5
└────┬───┘ └─────┬──────┘
     │           │
     │     DPO Checkpoint
     │           │
     ▼           ▼
    ┌─────────────────┐
    │  Stage 4: RLVR  │  Reinforcement learning with verifiable rewards
    │  (1 node, 8 GPU)│  GRPO with math/IF verifiers
    └────────┬────────┘
             │
       Final Tulu 3 Model
```

### Using with Beaker (AI2 Internal)

For AI2 users, stages can be launched on Beaker using the Open Instruct infrastructure:

```bash
# Build Docker image and launch SFT on Beaker
cd /path/to/open-instruct
./scripts/train/build_image_and_launch.sh scripts/train/tulu3/finetune_8b.sh

# Launch DPO on Beaker
./scripts/train/build_image_and_launch.sh scripts/train/tulu3/dpo_8b.sh

# Launch RLVR on Beaker
./scripts/train/build_image_and_launch.sh scripts/train/tulu3/grpo_fast_8b_single_node.sh
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures.

---

## References

- [Open Instruct Repository](https://github.com/allenai/open-instruct) - Source implementation
- [Tulu 3 Paper](https://arxiv.org/abs/2411.15124) - Research paper describing the training recipe
- [Tulu 3 Models on HuggingFace](https://huggingface.co/collections/allenai/tulu-3-models-673b8e0dc3512e30e7dc54f5) - Pretrained model checkpoints
- [Open Instruct Documentation](https://allenai.github.io/open-instruct/) - Full documentation
- [Tulu 3 Reproduction Guide](https://github.com/allenai/open-instruct/blob/main/docs/tulu3.md) - Step-by-step reproduction instructions

---

## License

This workflow repository is provided for educational and research purposes. The underlying Open Instruct codebase is licensed under the [Apache License 2.0](https://github.com/allenai/open-instruct/blob/main/LICENSE). Model weights and datasets may have their own licenses -- check the respective HuggingFace repositories.
