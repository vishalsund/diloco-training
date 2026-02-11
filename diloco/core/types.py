"""
Common types and enums for DiLoCo training.

This module defines shared types, enums, and dataclasses used across
the DiLoCo framework.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Dict, Any, Optional


class WorkerState(Enum):
    """State of a DiLoCo worker during training."""

    INITIALIZING = "initializing"  # Worker is being set up
    TRAINING = "training"  # Worker is performing local training steps
    SYNCHRONIZING = "synchronizing"  # Worker is participating in sync
    PAUSED = "paused"  # Worker is paused (for debugging/checkpointing)
    FINISHED = "finished"  # Worker has completed training


class SyncStatus(Enum):
    """Status of a synchronization round."""

    PENDING = "pending"  # Sync hasn't started yet
    GATHERING = "gathering"  # Collecting deltas from workers
    REDUCING = "reducing"  # Performing all-reduce
    APPLYING = "applying"  # Applying outer optimizer update
    BROADCASTING = "broadcasting"  # Broadcasting global update to workers
    COMPLETED = "completed"  # Sync round completed successfully
    FAILED = "failed"  # Sync round failed


@dataclass
class WorkerMetrics:
    """
    Metrics collected from a worker during local training.

    This dataclass encapsulates all metrics that a worker tracks during
    its local training phase.
    """

    # Loss metrics
    loss: float  # Current loss value
    avg_loss: Optional[float] = None  # Average loss over local steps

    # Learning rate
    learning_rate: float = 0.0

    # Gradient metrics
    grad_norm: Optional[float] = None  # Gradient norm (if clipping is enabled)

    # Throughput metrics
    samples_per_second: Optional[float] = None
    steps_per_second: Optional[float] = None

    # Training progress
    local_step: int = 0  # Current local step within this sync interval
    global_step: int = 0  # Global step across all training

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for logging."""
        return {
            'loss': self.loss,
            'avg_loss': self.avg_loss,
            'learning_rate': self.learning_rate,
            'grad_norm': self.grad_norm,
            'samples_per_second': self.samples_per_second,
            'steps_per_second': self.steps_per_second,
            'local_step': self.local_step,
            'global_step': self.global_step,
        }


@dataclass
class SyncMetrics:
    """
    Metrics collected during a synchronization round.

    This dataclass tracks timing and communication statistics for each
    sync operation.
    """

    # Timing (in seconds)
    gather_time: float = 0.0  # Time to gather deltas
    reduce_time: float = 0.0  # Time for all-reduce
    optimizer_time: float = 0.0  # Time for outer optimizer step
    broadcast_time: float = 0.0  # Time to broadcast update
    total_time: float = 0.0  # Total synchronization time

    # Communication volume (in bytes)
    bytes_communicated: Optional[int] = None

    # Synchronization metadata
    sync_step: int = 0  # Which sync round this is
    num_workers: int = 0  # Number of workers participating

    # Delta statistics (for monitoring)
    delta_norm: Optional[float] = None  # L2 norm of averaged delta
    update_norm: Optional[float] = None  # L2 norm of global update

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for logging."""
        return {
            'gather_time': self.gather_time,
            'reduce_time': self.reduce_time,
            'optimizer_time': self.optimizer_time,
            'broadcast_time': self.broadcast_time,
            'total_time': self.total_time,
            'bytes_communicated': self.bytes_communicated,
            'sync_step': self.sync_step,
            'num_workers': self.num_workers,
            'delta_norm': self.delta_norm,
            'update_norm': self.update_norm,
        }

    @property
    def communication_overhead(self) -> float:
        """
        Compute communication overhead as percentage of total time.

        Returns:
            Percentage of time spent on communication (0-100)
        """
        if self.total_time == 0:
            return 0.0
        comm_time = self.gather_time + self.reduce_time + self.broadcast_time
        return (comm_time / self.total_time) * 100


@dataclass
class TrainingMetrics:
    """
    Aggregate metrics for the entire training run.

    This dataclass tracks high-level statistics across all workers
    and synchronization rounds.
    """

    # Global progress
    global_step: int = 0
    total_steps: int = 0
    num_syncs: int = 0

    # Aggregate losses
    current_loss: float = 0.0
    best_loss: float = float('inf')

    # Timing
    training_time_seconds: float = 0.0
    total_communication_time: float = 0.0

    # Throughput
    avg_samples_per_second: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for logging."""
        return {
            'global_step': self.global_step,
            'total_steps': self.total_steps,
            'num_syncs': self.num_syncs,
            'current_loss': self.current_loss,
            'best_loss': self.best_loss,
            'training_time_seconds': self.training_time_seconds,
            'total_communication_time': self.total_communication_time,
            'avg_samples_per_second': self.avg_samples_per_second,
            'progress_pct': (self.global_step / self.total_steps * 100) if self.total_steps > 0 else 0.0,
        }

    @property
    def communication_overhead_pct(self) -> float:
        """
        Compute overall communication overhead percentage.

        Returns:
            Percentage of time spent on communication
        """
        if self.training_time_seconds == 0:
            return 0.0
        return (self.total_communication_time / self.training_time_seconds) * 100
