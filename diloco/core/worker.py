"""
Worker implementation for DiLoCo training.

This module implements the Worker class, which encapsulates a single worker's
training state, model, optimizer, and local training logic.
"""

from typing import Dict, Any, Optional, Iterator
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from copy import deepcopy

from .types import WorkerState, WorkerMetrics   
from ..config import WorkerConfig, InnerOptimizerConfig
from ..utils.distributed import clip_grad_norm


class DiLoCoWorker:
    """
    A single worker in DiLoCo distributed training.

    Each worker maintains:
    - A local replica of the model
    - An inner optimizer for local SGD
    - A reference model copy for computing deltas
    - Training state and metrics

    The worker performs H local training steps, computes the model delta
    (difference from reference), participates in synchronization, and applies
    the global update from the outer optimizer.

    Example:
        worker = DiLoCoWorker(
            rank=0,
            world_size=4,
            model=model,
            inner_optimizer=optimizer,
            dataloader=dataloader,
            device=torch.device('cuda:0'),
            config=worker_config
        )

        # Local training
        metrics = worker.train_local_steps(num_steps=100)

        # Compute delta for synchronization
        delta = worker.compute_model_delta()

        # After all-reduce and outer optimizer
        worker.apply_outer_update(global_update)
        worker.reset_delta_tracking()
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        model: nn.Module,
        inner_optimizer: torch.optim.Optimizer,
        dataloader: DataLoader,
        device: torch.device,
        config: WorkerConfig,
        loss_fn: Optional[nn.Module] = None,
    ):
        """
        Initialize DiLoCo worker.

        Args:
            rank: Worker rank (0 to world_size-1)
            world_size: Total number of workers
            model: Model to train (will be moved to device)
            inner_optimizer: Optimizer for local training (SGD, Adam, etc.)
            dataloader: DataLoader for training data
            device: Device to run training on
            config: Worker configuration
            loss_fn: Loss function (if None, assumes model returns loss directly)

        """
        self.rank = rank
        self.world_size = world_size
        self.config = config
        self.device = device
        self.loss_fn = loss_fn

        # Move model to device
        self.model = model.to(device)
        self.inner_optimizer = inner_optimizer

        # Setup dataloader
        self.dataloader = dataloader
        self.dataloader_iter = iter(dataloader)

        # Store reference model (for delta computation)
        # This is the model state at the last synchronization point
        self.reference_model = deepcopy(model)
        self.reference_model.to(device)

        # Training state
        self.state = WorkerState.INITIALIZING
        self.local_step = 0  # Steps since last sync
        self.global_step = 0  # Total steps across all training
        self.sync_count = 0  # Number of syncs participated in

        # Metrics tracking
        self.accumulated_loss = 0.0
        self.accumulated_steps = 0

        # For gradient accumulation
        self.grad_accumulation_steps = config.gradient_accumulation_steps

        # Set model to training mode
        self.model.train()
        self.state = WorkerState.TRAINING

    def train_local_steps(self, num_steps: int) -> Dict[str, Any]:
        """
        Execute local training for num_steps iterations.

        Performs standard SGD training with the inner optimizer.
        Accumulates gradients if gradient_accumulation_steps > 1.

        Args:
            num_steps: Number of local training steps to perform

        Returns:
            Dictionary with training metrics:
                - loss: Final loss value
                - avg_loss: Average loss over all steps
                - learning_rate: Current learning rate
                - grad_norm: Gradient norm (if clipping enabled)
                - steps_per_second: Training throughput

        Example:
            metrics = worker.train_local_steps(100)
            print(f"Average loss: {metrics['avg_loss']:.4f}")
        """
        self.state = WorkerState.TRAINING
        self.model.train()

        start_time = time.time()
        total_loss = 0.0

        for step in range(num_steps):
            # Zero gradients at start of accumulation
            if step % self.grad_accumulation_steps == 0:
                self.inner_optimizer.zero_grad()

            # Get batch
            try:
                batch = next(self.dataloader_iter)
            except StopIteration:
                # Restart dataloader
                self.dataloader_iter = iter(self.dataloader)
                batch = next(self.dataloader_iter)

            # Move batch to device
            batch = self._move_to_device(batch)

            # Forward pass
            if self.loss_fn is not None:
                # Model returns outputs, loss computed separately
                if isinstance(batch, dict):
                    outputs = self.model(**batch)
                    loss = self.loss_fn(outputs, batch.get('labels', batch.get('targets')))
                else:
                    # Assume batch is (inputs, targets)
                    inputs, targets = batch
                    outputs = self.model(inputs)
                    loss = self.loss_fn(outputs, targets)
            else:
                # Model returns loss directly
                if isinstance(batch, dict):
                    loss = self.model(**batch)
                else:
                    loss = self.model(*batch)

            # Scale loss for gradient accumulation
            scaled_loss = loss / self.grad_accumulation_steps

            # Backward pass
            scaled_loss.backward()

            # Optimizer step (every grad_accumulation_steps)
            if (step + 1) % self.grad_accumulation_steps == 0:
                # Gradient clipping
                grad_norm = None
                if self.config.max_grad_norm is not None:
                    grad_norm = clip_grad_norm(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                # Optimizer step
                self.inner_optimizer.step()

            # Accumulate metrics
            total_loss += loss.item()
            self.local_step += 1
            self.global_step += 1

        end_time = time.time()
        elapsed = end_time - start_time

        # Compute metrics
        avg_loss = total_loss / num_steps
        steps_per_second = num_steps / elapsed if elapsed > 0 else 0.0

        # Get current learning rate
        lr = self.inner_optimizer.param_groups[0]['lr']

        metrics = {
            'loss': total_loss / num_steps,
            'avg_loss': avg_loss,
            'learning_rate': lr,
            'grad_norm': grad_norm.item() if grad_norm is not None else None,
            'steps_per_second': steps_per_second,
            'local_step': self.local_step,
            'global_step': self.global_step,
        }

        return metrics

    def compute_model_delta(self) -> list[torch.Tensor]:
        """
        Compute difference between current and reference model parameters.

        The delta is: Δθ = θ_current - θ_reference

        Returns:
            List of tensors representing parameter deltas (same order as model.parameters())

        Example:
            delta = worker.compute_model_delta()
            # delta can now be all-reduced across workers
        """
        deltas = []

        for param, ref_param in zip(
            self.model.parameters(),
            self.reference_model.parameters()
        ):
            delta = param.data - ref_param.data
            deltas.append(delta)

        return deltas

    def apply_outer_update(self, global_update: list[torch.Tensor]):
        """
        Apply global model update from outer optimizer.

        This adds the global update to the current model parameters:
            θ_new = θ_current + update

        Args:
            global_update: List of tensors to add to model parameters
                          (from outer optimizer, typically after avg across workers)

        Raises:
            ValueError: If global_update length/shape doesn't match model

        Example:
            # After outer optimizer computes global update
            worker.apply_outer_update(global_update)
        """
        if len(global_update) != len(list(self.model.parameters())):
            raise ValueError(
                f"Update length ({len(global_update)}) doesn't match "
                f"number of model parameters ({len(list(self.model.parameters()))})"
            )

        # Apply update to model parameters
        with torch.no_grad():
            for param, update in zip(self.model.parameters(), global_update):
                if param.shape != update.shape:
                    raise ValueError(
                        f"Shape mismatch: param {param.shape} vs update {update.shape}"
                    )
                param.add_(update)

    def reset_delta_tracking(self):
        """
        Reset reference model to current model state.

        This should be called after synchronization to start tracking deltas
        from the new synchronized model state.

        Example:
            worker.apply_outer_update(global_update)
            worker.reset_delta_tracking()
            # Now compute_model_delta() will give deltas from updated model
        """
        # Copy current model state to reference model
        with torch.no_grad():
            for param, ref_param in zip(
                self.model.parameters(),
                self.reference_model.parameters()
            ):
                ref_param.copy_(param)

        # Reset local step counter
        self.local_step = 0
        self.sync_count += 1

    def get_state_dict(self) -> Dict[str, Any]:
        """
        Get complete worker state for checkpointing.

        Returns:
            Dictionary containing:
                - model_state: Model state dict
                - optimizer_state: Inner optimizer state dict
                - reference_model_state: Reference model state dict
                - training_state: Training progress (steps, sync_count, etc.)

        Example:
            state = worker.get_state_dict()
            torch.save(state, f'worker_{worker.rank}_checkpoint.pt')
        """
        return {
            'model_state': self.model.state_dict(),
            'optimizer_state': self.inner_optimizer.state_dict(),
            'reference_model_state': self.reference_model.state_dict(),
            'training_state': {
                'rank': self.rank,
                'local_step': self.local_step,
                'global_step': self.global_step,
                'sync_count': self.sync_count,
                'accumulated_loss': self.accumulated_loss,
                'accumulated_steps': self.accumulated_steps,
            }
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """
        Restore worker state from checkpoint.

        Args:
            state_dict: State dictionary from get_state_dict()

        Example:
            state = torch.load(f'worker_{rank}_checkpoint.pt')
            worker.load_state_dict(state)
        """
        # Restore model states
        self.model.load_state_dict(state_dict['model_state'])
        self.reference_model.load_state_dict(state_dict['reference_model_state'])

        # Restore optimizer state
        self.inner_optimizer.load_state_dict(state_dict['optimizer_state'])

        # Restore training progress
        training_state = state_dict['training_state']
        self.local_step = training_state['local_step']
        self.global_step = training_state['global_step']
        self.sync_count = training_state['sync_count']
        self.accumulated_loss = training_state['accumulated_loss']
        self.accumulated_steps = training_state['accumulated_steps']

    def _move_to_device(self, batch):
        """Move batch data to worker's device."""
        if isinstance(batch, dict):
            return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
        elif isinstance(batch, (list, tuple)):
            return tuple(x.to(self.device) if isinstance(x, torch.Tensor) else x
                        for x in batch)
        elif isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        else:
            return batch

    def __repr__(self) -> str:
        """String representation of worker."""
        return (
            f"DiLoCoWorker(rank={self.rank}, "
            f"world_size={self.world_size}, "
            f"local_step={self.local_step}, "
            f"global_step={self.global_step}, "
            f"sync_count={self.sync_count}, "
            f"state={self.state.value})"
        )
