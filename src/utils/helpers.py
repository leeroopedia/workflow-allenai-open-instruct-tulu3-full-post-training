"""
Shared helper utilities for the post-training pipeline.

Provides logging setup, command building, and common
infrastructure functions used across all training stages.
"""

import logging
import os
import shlex
import subprocess
from pathlib import Path
from typing import Optional


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure logging with a standard format.

    Args:
        level: The logging level.

    Returns:
        The root logger, configured with a stream handler.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(__name__)


def compute_effective_batch_size(
    num_gpus: int,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
) -> int:
    """Compute the effective global batch size.

    Args:
        num_gpus: Total number of GPUs across all nodes.
        per_device_batch_size: Batch size per GPU.
        gradient_accumulation_steps: Number of gradient accumulation steps.

    Returns:
        The effective global batch size.
    """
    return num_gpus * per_device_batch_size * gradient_accumulation_steps


def adjust_gradient_accumulation(
    target_batch_size: int,
    num_gpus: int,
    per_device_batch_size: int,
) -> int:
    """Calculate gradient accumulation steps to match a target effective batch size.

    When scaling to a different number of GPUs, this computes the
    gradient_accumulation_steps needed to preserve the same effective
    batch size as the reference configuration.

    Args:
        target_batch_size: The desired effective batch size.
        num_gpus: Total number of available GPUs.
        per_device_batch_size: Batch size per GPU.

    Returns:
        The required gradient accumulation steps.

    Raises:
        ValueError: If the target batch size is not achievable with
            the given configuration.
    """
    grad_accum = target_batch_size // (num_gpus * per_device_batch_size)
    if grad_accum * num_gpus * per_device_batch_size != target_batch_size:
        raise ValueError(
            f"Cannot achieve target batch size {target_batch_size} with "
            f"{num_gpus} GPUs and per_device_batch_size={per_device_batch_size}. "
            f"The target must be divisible by (num_gpus * per_device_batch_size)."
        )
    return grad_accum


def build_accelerate_command(
    script_path: str,
    num_processes: int,
    deepspeed_config: str,
    mixed_precision: str = "bf16",
    num_machines: int = 1,
    machine_rank: int = 0,
    main_process_ip: str = "localhost",
    main_process_port: int = 29400,
    extra_args: Optional[dict] = None,
) -> list[str]:
    """Build an accelerate launch command for distributed training.

    Args:
        script_path: Path to the training script.
        num_processes: Total number of processes (GPUs).
        deepspeed_config: Path to the DeepSpeed configuration file.
        mixed_precision: Mixed precision mode (bf16, fp16, or no).
        num_machines: Number of nodes.
        machine_rank: Rank of this node.
        main_process_ip: IP of the main process.
        main_process_port: Port of the main process.
        extra_args: Additional arguments to pass to the training script.

    Returns:
        A list of command arguments for subprocess execution.
    """
    cmd = [
        "accelerate", "launch",
        "--mixed_precision", mixed_precision,
        "--num_machines", str(num_machines),
        "--num_processes", str(num_processes),
        "--machine_rank", str(machine_rank),
        "--main_process_ip", main_process_ip,
        "--main_process_port", str(main_process_port),
        "--use_deepspeed",
        "--deepspeed_config_file", deepspeed_config,
        "--deepspeed_multinode_launcher", "standard",
        script_path,
    ]

    if extra_args:
        for key, value in extra_args.items():
            cmd.append(f"--{key}")
            if value is not True:  # Flags with no value
                cmd.append(str(value))

    return cmd


def run_command(
    cmd: list[str],
    env: Optional[dict] = None,
    cwd: Optional[str] = None,
) -> subprocess.CompletedProcess:
    """Run a shell command and stream output to the logger.

    Args:
        cmd: The command to execute as a list of strings.
        env: Optional environment variable overrides.
        cwd: Optional working directory.

    Returns:
        The CompletedProcess result.

    Raises:
        subprocess.CalledProcessError: If the command exits with a nonzero code.
    """
    logger = logging.getLogger(__name__)
    full_env = {**os.environ, **(env or {})}

    logger.info("Running: %s", " ".join(shlex.quote(c) for c in cmd))

    result = subprocess.run(
        cmd,
        env=full_env,
        cwd=cwd,
        check=True,
    )
    return result


def validate_gpu_availability(required_gpus: int) -> None:
    """Check that the required number of GPUs is available.

    Args:
        required_gpus: Number of GPUs required.

    Raises:
        RuntimeError: If not enough GPUs are available.
    """
    try:
        import torch
        available = torch.cuda.device_count()
    except ImportError:
        logging.getLogger(__name__).warning(
            "PyTorch not available; cannot validate GPU count."
        )
        return

    if available < required_gpus:
        raise RuntimeError(
            f"This stage requires {required_gpus} GPUs but only "
            f"{available} are available."
        )
