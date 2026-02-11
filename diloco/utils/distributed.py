"""
Distributed training utilities for DiLoCo.

This module provides helper functions for distributed training setup,
synchronization, and common operations.
"""

import os
import random
import torch
import numpy as np
from typing import Optional


def seed_everything(seed: int, deterministic: bool = False):
    """
    Set random seeds for reproducibility across all libraries.

    Args:
        seed: Random seed value
        deterministic: If True, use deterministic algorithms (may impact performance)

    Example:
        seed_everything(42, deterministic=True)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        # For CUDA >= 10.2
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def get_rank() -> int:
    """
    Get current process rank from environment variables.

    Returns:
        Rank (0 to world_size-1), or 0 if not in distributed mode

    Example:
        rank = get_rank()
        if rank == 0:
            print("Main process")
    """
    return int(os.environ.get('RANK', 0))


def get_world_size() -> int:
    """
    Get total number of processes from environment variables.

    Returns:
        World size, or 1 if not in distributed mode

    Example:
        world_size = get_world_size()
        print(f"Training with {world_size} workers")
    """
    return int(os.environ.get('WORLD_SIZE', 1))


def get_local_rank() -> int:
    """
    Get local rank (rank within the node) from environment variables.

    Returns:
        Local rank, or 0 if not in distributed mode

    Example:
        local_rank = get_local_rank()
        device = torch.device(f'cuda:{local_rank}')
    """
    return int(os.environ.get('LOCAL_RANK', 0))


def is_main_process() -> bool:
    """
    Check if this is the main process (rank 0).

    Returns:
        True if rank == 0

    Example:
        if is_main_process():
            save_checkpoint()
    """
    return get_rank() == 0


def is_distributed() -> bool:
    """
    Check if running in distributed mode.

    Returns:
        True if world_size > 1

    Example:
        if is_distributed():
            initialize_process_group()
    """
    return get_world_size() > 1


def setup_device(local_rank: Optional[int] = None) -> torch.device:
    """
    Setup and return the appropriate device for training.

    Args:
        local_rank: Local rank for device selection. If None, uses get_local_rank()

    Returns:
        torch.device: CUDA device if available, else CPU

    Example:
        device = setup_device()
        model = model.to(device)
    """
    if local_rank is None:
        local_rank = get_local_rank()

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
        # Print device info for rank 0
        if is_main_process():
            print(f"Using CUDA device: {torch.cuda.get_device_name(local_rank)}")
    else:
        device = torch.device('cpu')
        if is_main_process():
            print("CUDA not available, using CPU")

    return device


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count total number of parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Total number of parameters

    Example:
        total_params = count_parameters(model)
        print(f"Model has {total_params:,} parameters")
    """
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """
    Count number of trainable parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters

    Example:
        trainable = count_trainable_parameters(model)
        print(f"Trainable parameters: {trainable:,}")
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def flatten_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    """
    Flatten a list of tensors into a single 1D tensor.

    Args:
        tensors: List of tensors to flatten

    Returns:
        Single flattened tensor

    Example:
        flat = flatten_tensors([torch.randn(3, 3), torch.randn(2, 2)])
        # Returns 1D tensor of length 13
    """
    return torch.cat([t.flatten() for t in tensors])


def unflatten_tensors(
    flat_tensor: torch.Tensor,
    template_tensors: list[torch.Tensor]
) -> list[torch.Tensor]:
    """
    Unflatten a 1D tensor into a list of tensors matching template shapes.

    Args:
        flat_tensor: Flattened 1D tensor
        template_tensors: List of tensors whose shapes to match

    Returns:
        List of tensors with shapes matching templates

    Example:
        templates = [torch.zeros(3, 3), torch.zeros(2, 2)]
        flat = torch.randn(13)
        unflat = unflatten_tensors(flat, templates)
        # Returns list of tensors with shapes (3,3) and (2,2)
    """
    outputs = []
    offset = 0
    for template in template_tensors:
        numel = template.numel()
        outputs.append(
            flat_tensor[offset:offset + numel].reshape(template.shape)
        )
        offset += numel
    return outputs


def clip_grad_norm(
    parameters,
    max_norm: float,
    norm_type: float = 2.0
) -> torch.Tensor:
    """
    Clip gradient norm of parameters.

    Args:
        parameters: Model parameters or parameter list
        max_norm: Maximum norm value
        norm_type: Type of norm (2.0 for L2 norm)

    Returns:
        Total norm of the parameters

    Example:
        total_norm = clip_grad_norm(model.parameters(), max_norm=1.0)
    """
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type)


def get_rng_state() -> dict:
    """
    Get random number generator states for all libraries.

    Returns:
        Dictionary containing RNG states

    Example:
        rng_state = get_rng_state()
        # Save to checkpoint
        torch.save({'rng_state': rng_state}, 'checkpoint.pt')
    """
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()

    return state


def set_rng_state(state: dict):
    """
    Set random number generator states from saved state.

    Args:
        state: Dictionary containing RNG states (from get_rng_state())

    Example:
        checkpoint = torch.load('checkpoint.pt')
        set_rng_state(checkpoint['rng_state'])
    """
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])

    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state_all(state['cuda'])


def format_number(num: int) -> str:
    """
    Format large numbers with K, M, B suffixes.

    Args:
        num: Number to format

    Returns:
        Formatted string

    Example:
        format_number(1500000)  # Returns "1.5M"
    """
    if num < 1000:
        return str(num)
    elif num < 1_000_000:
        return f"{num/1_000:.1f}K"
    elif num < 1_000_000_000:
        return f"{num/1_000_000:.1f}M"
    else:
        return f"{num/1_000_000_000:.1f}B"


def get_memory_usage() -> dict:
    """
    Get current GPU memory usage.

    Returns:
        Dictionary with allocated and reserved memory in GB

    Example:
        mem = get_memory_usage()
        print(f"Allocated: {mem['allocated_gb']:.2f} GB")
    """
    if not torch.cuda.is_available():
        return {'allocated_gb': 0.0, 'reserved_gb': 0.0}

    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3

    return {
        'allocated_gb': allocated,
        'reserved_gb': reserved,
    }
