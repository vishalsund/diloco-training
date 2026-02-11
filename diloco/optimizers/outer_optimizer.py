"""
Outer optimizer for DiLoCo training.

This module implements the outer optimization step as described in the DiLoCo paper.
The outer optimizer receives averaged model deltas from workers and applies
momentum-based updates to the global model.
"""

from typing import List, Dict, Any, Optional
import torch
from copy import deepcopy


class DiLoCoOuterOptimizer:
    """
    Outer optimizer for DiLoCo distributed training.

    This optimizer implements the global model update step in DiLoCo:
    1. Receives averaged model deltas from workers
    2. Applies momentum (with optional Nesterov)
    3. Applies weight decay
    4. Computes global update to broadcast to workers

    The mathematics follow SGD with momentum on model deltas:
        m_t = β * m_{t-1} + Δθ_avg
        θ_global = θ_global + η * m_t  (standard momentum)
        θ_global = θ_global + η * (β * m_t + Δθ_avg)  (Nesterov)

    where:
        - Δθ_avg is the averaged model delta from workers
        - β is the momentum coefficient
        - η is the outer learning rate
        - m_t is the momentum buffer

    Example:
        # Initialize with model parameters
        outer_optimizer = DiLoCoOuterOptimizer(
            params=model.parameters(),
            lr=0.7,
            momentum=0.9,
            nesterov=True
        )

        # During training (after all-reduce of worker deltas)
        global_update = outer_optimizer.step(averaged_deltas)

        # Apply update to all workers
        for worker in workers:
            worker.apply_outer_update(global_update)
    """

    def __init__(
        self,
        params,
        lr: float,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        nesterov: bool = True,
    ):
        """
        Initialize outer optimizer.

        Args:
            params: Model parameters to optimize (typically model.parameters())
            lr: Outer learning rate (typically >> inner learning rate, e.g., 0.7)
            momentum: Momentum coefficient β ∈ [0, 1)
            weight_decay: Weight decay coefficient (L2 regularization on deltas)
            nesterov: Whether to use Nesterov momentum

        Raises:
            ValueError: If hyperparameters are invalid
        """
        if lr <= 0:
            raise ValueError(f"Learning rate must be positive, got {lr}")
        if not 0 <= momentum < 1:
            raise ValueError(f"Momentum must be in [0, 1), got {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Weight decay must be non-negative, got {weight_decay}")

        # Convert params to list if it's an iterator
        if not isinstance(params, list):
            params = list(params)

        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov

        # Initialize momentum buffers (one per parameter)
        self.momentum_buffers = [
            torch.zeros_like(p, memory_format=torch.preserve_format)
            for p in self.params
        ]

        # Track number of steps for debugging/logging
        self.step_count = 0

    def step(self, averaged_deltas: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Perform outer optimization step on averaged worker deltas.

        Args:
            averaged_deltas: List of model parameter deltas, averaged across workers.
                           These are typically obtained via all-reduce with MEAN operation.
                           Length must match self.params.

        Returns:
            global_update: List of tensors representing the update to apply to all workers.
                          Workers should add these updates to their model parameters.

        Raises:
            ValueError: If averaged_deltas doesn't match params length/shape

        Example:
            # After all-reduce of worker deltas
            global_update = outer_optimizer.step(averaged_deltas)

            # Apply to each worker
            for param, update in zip(model.parameters(), global_update):
                param.data.add_(update)
        """
        if len(averaged_deltas) != len(self.params):
            raise ValueError(
                f"Number of deltas ({len(averaged_deltas)}) doesn't match "
                f"number of parameters ({len(self.params)})"
            )

        # Verify shapes match
        for i, (delta, param) in enumerate(zip(averaged_deltas, self.params)):
            if delta.shape != param.shape:
                raise ValueError(
                    f"Shape mismatch at parameter {i}: "
                    f"delta shape {delta.shape} vs param shape {param.shape}"
                )

        global_update = []

        for i, (delta, param, momentum_buffer) in enumerate(
            zip(averaged_deltas, self.params, self.momentum_buffers)
        ):
            # Apply weight decay to delta (L2 regularization)
            if self.weight_decay != 0:
                # δ' = δ + λ * θ
                # This penalizes large parameter values
                delta = delta.add(param.data, alpha=self.weight_decay)

            # Update momentum buffer: m_t = β * m_{t-1} + δ'
            momentum_buffer.mul_(self.momentum).add_(delta)

            # Compute update based on momentum type
            if self.nesterov:
                # Nesterov momentum: u_t = η * (β * m_t + δ')
                # This "looks ahead" by adding the current delta again
                update = delta.add(momentum_buffer, alpha=self.momentum).mul(self.lr)
            else:
                # Standard momentum: u_t = η * m_t
                update = momentum_buffer.mul(self.lr)

            global_update.append(update)

        self.step_count += 1
        return global_update

    def zero_grad(self):
        """
        Zero out momentum buffers.

        This is typically not needed during normal training, but can be useful
        for resetting the optimizer state.
        """
        for momentum_buffer in self.momentum_buffers:
            momentum_buffer.zero_()

    def state_dict(self) -> Dict[str, Any]:
        """
        Get optimizer state for checkpointing.

        Returns:
            Dictionary containing:
                - momentum_buffers: List of momentum buffer tensors
                - step_count: Number of steps taken
                - hyperparameters: lr, momentum, weight_decay, nesterov

        Example:
            state = outer_optimizer.state_dict()
            torch.save(state, 'outer_optimizer.pt')
        """
        return {
            'momentum_buffers': [buf.clone() for buf in self.momentum_buffers],
            'step_count': self.step_count,
            'lr': self.lr,
            'momentum': self.momentum,
            'weight_decay': self.weight_decay,
            'nesterov': self.nesterov,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """
        Restore optimizer state from checkpoint.

        Args:
            state_dict: State dictionary from state_dict()

        Raises:
            ValueError: If state_dict structure doesn't match current optimizer

        Example:
            state = torch.load('outer_optimizer.pt')
            outer_optimizer.load_state_dict(state)
        """
        if len(state_dict['momentum_buffers']) != len(self.momentum_buffers):
            raise ValueError(
                f"Checkpoint has {len(state_dict['momentum_buffers'])} momentum buffers, "
                f"but optimizer has {len(self.momentum_buffers)} parameters"
            )

        # Restore momentum buffers
        for i, buf in enumerate(state_dict['momentum_buffers']):
            if buf.shape != self.momentum_buffers[i].shape:
                raise ValueError(
                    f"Shape mismatch at buffer {i}: "
                    f"checkpoint shape {buf.shape} vs current shape {self.momentum_buffers[i].shape}"
                )
            self.momentum_buffers[i].copy_(buf)

        # Restore step count
        self.step_count = state_dict['step_count']

        # Optionally restore hyperparameters (useful for debugging)
        # Note: We don't force hyperparameter restoration to allow fine-tuning
        # with different hyperparameters from a checkpoint

    def get_momentum_norm(self) -> float:
        """
        Compute L2 norm of momentum buffers.

        Returns:
            L2 norm across all momentum buffers

        This is useful for monitoring and debugging. Large momentum norms
        may indicate instability.

        Example:
            momentum_norm = outer_optimizer.get_momentum_norm()
            if momentum_norm > threshold:
                print("Warning: Large momentum norm detected")
        """
        total_norm = 0.0
        for buf in self.momentum_buffers:
            total_norm += buf.norm().item() ** 2
        return total_norm ** 0.5

    def __repr__(self) -> str:
        """String representation of optimizer."""
        return (
            f"DiLoCoOuterOptimizer("
            f"lr={self.lr}, "
            f"momentum={self.momentum}, "
            f"weight_decay={self.weight_decay}, "
            f"nesterov={self.nesterov}, "
            f"step_count={self.step_count})"
        )
