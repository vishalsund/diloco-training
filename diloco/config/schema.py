"""
Configuration schema for DiLoCo training framework.

This module defines type-safe configuration dataclasses for all components
of the DiLoCo training system.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import yaml


@dataclass
class InnerOptimizerConfig:
    """Configuration for local (inner) optimizer used by each worker."""

    name: str = "sgd"  # sgd, adam, adamw
    lr: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 0.0
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        valid_optimizers = ["sgd", "adam", "adamw"]
        if self.name.lower() not in valid_optimizers:
            raise ValueError(
                f"Invalid optimizer name: {self.name}. "
                f"Must be one of {valid_optimizers}"
            )
        if self.lr <= 0:
            raise ValueError(f"Learning rate must be positive, got {self.lr}")


@dataclass
class OuterOptimizerConfig:
    """Configuration for global (outer) DiLoCo optimizer."""

    lr: float = 0.7
    momentum: float = 0.9
    weight_decay: float = 0.0
    nesterov: bool = True

    def __post_init__(self):
        if self.lr <= 0:
            raise ValueError(f"Learning rate must be positive, got {self.lr}")
        if not 0 <= self.momentum < 1:
            raise ValueError(f"Momentum must be in [0, 1), got {self.momentum}")
        if self.weight_decay < 0:
            raise ValueError(f"Weight decay must be non-negative, got {self.weight_decay}")


@dataclass
class CommunicationConfig:
    """Configuration for communication backend."""

    backend: str = "nccl"  # nccl, mpi, local, gloo
    timeout_seconds: int = 1800
    init_method: str = "env://"  # or "tcp://..."

    def __post_init__(self):
        valid_backends = ["nccl", "mpi", "local", "gloo"]
        if self.backend.lower() not in valid_backends:
            raise ValueError(
                f"Invalid backend: {self.backend}. "
                f"Must be one of {valid_backends}"
            )
        if self.timeout_seconds <= 0:
            raise ValueError(f"Timeout must be positive, got {self.timeout_seconds}")


@dataclass
class WorkerConfig:
    """Configuration for individual worker behavior."""

    local_steps: int = 100  # H in the paper - sync every H steps
    gradient_accumulation_steps: int = 1
    max_grad_norm: Optional[float] = 1.0  # Gradient clipping threshold

    def __post_init__(self):
        if self.local_steps <= 0:
            raise ValueError(f"Local steps must be positive, got {self.local_steps}")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                f"Gradient accumulation steps must be positive, "
                f"got {self.gradient_accumulation_steps}"
            )
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError(
                f"Max grad norm must be positive or None, got {self.max_grad_norm}"
            )


@dataclass
class CheckpointConfig:
    """Configuration for checkpointing."""

    enabled: bool = True
    save_dir: str = "./checkpoints"
    save_interval: int = 1000  # Save every N steps
    keep_last_n: int = 3  # Keep last N checkpoints

    def __post_init__(self):
        if self.save_interval <= 0:
            raise ValueError(f"Save interval must be positive, got {self.save_interval}")
        if self.keep_last_n < 0:
            raise ValueError(f"Keep last N must be non-negative, got {self.keep_last_n}")


@dataclass
class LoggingConfig:
    """Configuration for logging and monitoring."""

    log_interval: int = 10  # Log every N steps
    tensorboard: bool = True
    tensorboard_dir: str = "./runs"
    wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR

    def __post_init__(self):
        if self.log_interval <= 0:
            raise ValueError(f"Log interval must be positive, got {self.log_interval}")
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]
        if self.log_level.upper() not in valid_levels:
            raise ValueError(
                f"Invalid log level: {self.log_level}. "
                f"Must be one of {valid_levels}"
            )
        if self.wandb and not self.wandb_project:
            raise ValueError("wandb_project must be specified when wandb is enabled")


@dataclass
class DiLoCoConfig:
    """Main DiLoCo training configuration."""

    # Training parameters
    total_steps: int = 10000
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 42

    # Component configurations
    inner_optimizer: InnerOptimizerConfig = field(default_factory=InnerOptimizerConfig)
    outer_optimizer: OuterOptimizerConfig = field(default_factory=OuterOptimizerConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # Model and data configurations (user-specified)
    model_config: Dict[str, Any] = field(default_factory=dict)
    data_config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.total_steps <= 0:
            raise ValueError(f"Total steps must be positive, got {self.total_steps}")
        if self.batch_size <= 0:
            raise ValueError(f"Batch size must be positive, got {self.batch_size}")
        if self.num_workers <= 0:
            raise ValueError(f"Number of workers must be positive, got {self.num_workers}")

        # Validate that total_steps is divisible by local_steps for clean synchronization
        if self.total_steps % self.worker.local_steps != 0:
            import warnings
            warnings.warn(
                f"total_steps ({self.total_steps}) is not divisible by "
                f"local_steps ({self.worker.local_steps}). "
                f"Training will stop at step {(self.total_steps // self.worker.local_steps) * self.worker.local_steps}"
            )

    @classmethod
    def from_yaml(cls, path: str) -> "DiLoCoConfig":
        """
        Load configuration from YAML file.

        Args:
            path: Path to YAML configuration file

        Returns:
            DiLoCoConfig instance

        Example:
            config = DiLoCoConfig.from_yaml("configs/mnist.yaml")
        """
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)

        # Convert nested dicts to config objects
        if 'inner_optimizer' in config_dict:
            config_dict['inner_optimizer'] = InnerOptimizerConfig(
                **config_dict['inner_optimizer']
            )
        if 'outer_optimizer' in config_dict:
            config_dict['outer_optimizer'] = OuterOptimizerConfig(
                **config_dict['outer_optimizer']
            )
        if 'worker' in config_dict:
            config_dict['worker'] = WorkerConfig(**config_dict['worker'])
        if 'communication' in config_dict:
            config_dict['communication'] = CommunicationConfig(
                **config_dict['communication']
            )
        if 'checkpoint' in config_dict:
            config_dict['checkpoint'] = CheckpointConfig(**config_dict['checkpoint'])
        if 'logging' in config_dict:
            config_dict['logging'] = LoggingConfig(**config_dict['logging'])

        return cls(**config_dict)

    def to_yaml(self, path: str):
        """
        Save configuration to YAML file.

        Args:
            path: Path where to save the YAML file

        Example:
            config.to_yaml("configs/my_config.yaml")
        """
        # Convert dataclasses to dicts
        config_dict = {
            'total_steps': self.total_steps,
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'seed': self.seed,
            'inner_optimizer': {
                'name': self.inner_optimizer.name,
                'lr': self.inner_optimizer.lr,
                'momentum': self.inner_optimizer.momentum,
                'weight_decay': self.inner_optimizer.weight_decay,
                'kwargs': self.inner_optimizer.kwargs,
            },
            'outer_optimizer': {
                'lr': self.outer_optimizer.lr,
                'momentum': self.outer_optimizer.momentum,
                'weight_decay': self.outer_optimizer.weight_decay,
                'nesterov': self.outer_optimizer.nesterov,
            },
            'worker': {
                'local_steps': self.worker.local_steps,
                'gradient_accumulation_steps': self.worker.gradient_accumulation_steps,
                'max_grad_norm': self.worker.max_grad_norm,
            },
            'communication': {
                'backend': self.communication.backend,
                'timeout_seconds': self.communication.timeout_seconds,
                'init_method': self.communication.init_method,
            },
            'checkpoint': {
                'enabled': self.checkpoint.enabled,
                'save_dir': self.checkpoint.save_dir,
                'save_interval': self.checkpoint.save_interval,
                'keep_last_n': self.checkpoint.keep_last_n,
            },
            'logging': {
                'log_interval': self.logging.log_interval,
                'tensorboard': self.logging.tensorboard,
                'tensorboard_dir': self.logging.tensorboard_dir,
                'wandb': self.logging.wandb,
                'wandb_project': self.logging.wandb_project,
                'wandb_entity': self.logging.wandb_entity,
                'log_level': self.logging.log_level,
            },
            'model_config': self.model_config,
            'data_config': self.data_config,
        }

        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def validate(self):
        """
        Validate the full configuration.

        This method is called automatically in __post_init__,
        but can be called manually if configuration is modified.
        """
        # Individual component validation happens in their __post_init__
        # This method can be extended for cross-component validation
        pass
