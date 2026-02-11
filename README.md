# DiLoCo Training Framework

A modular, correctness-focused implementation of **Streaming DiLoCo** (Distributed Low-Communication) training in Python with PyTorch.

## Overview

DiLoCo is a distributed training method that minimizes communication between workers by having them train independently for multiple steps before synchronizing only their model updates (not gradients) via all-reduce operations. This framework implements the Streaming DiLoCo algorithm as described in the Google DeepMind paper.

### Key Features

- **Modular Architecture**: Clean separation between workers, communication, optimization, and coordination
- **Multiple Backends**: Support for NCCL (GPU), Gloo (CPU), and local simulation
- **Type-Safe Configuration**: Dataclass-based configuration with validation
- **Correctness-Focused**: Designed to match paper specifications exactly
- **Extensible Design**: Ready for future heterogeneous hardware support

## Algorithm

The DiLoCo algorithm works as follows:

1. **Local Training**: Each worker trains its model replica for H steps using an inner optimizer
2. **Delta Computation**: Workers compute model deltas: Δθ = θ_current - θ_reference
3. **All-Reduce**: Deltas are averaged across workers via all-reduce
4. **Outer Optimization**: A global optimizer applies momentum-based updates to the averaged delta
5. **Synchronization**: The global update is broadcast to all workers
6. **Repeat**: Workers reset their reference models and continue local training

### Mathematics

```
Local training (H steps): θ_i = θ_i - η_inner * ∇L(θ_i)
Model delta: Δθ_i = θ_i^after - θ_i^before
All-reduce: Δθ_avg = (1/N) * Σ Δθ_i
Momentum: m_t = β * m_{t-1} + Δθ_avg
Global update: θ_global = θ_global + η_outer * m_t
Sync all workers: θ_i ← θ_global
```

## Project Status

### ✅ Completed (Phase 1 & 2)

**Foundation Infrastructure**:
- ✅ Project structure and Python packaging (setup.py, requirements.txt)
- ✅ Configuration system with type-safe dataclasses (`diloco/config/schema.py`)
- ✅ Communication backend abstract interface (`diloco/communication/backend.py`)
- ✅ NCCL backend implementation for GPU communication (`diloco/communication/nccl_backend.py`)
- ✅ Gloo backend for CPU communication
- ✅ Local backend for single-worker simulation
- ✅ Distributed utilities (`diloco/utils/distributed.py`)

**Core Algorithm**:
- ✅ DiLoCo outer optimizer with momentum (`diloco/optimizers/outer_optimizer.py`)
- ✅ Worker implementation with local training and delta computation (`diloco/core/worker.py`)
- ✅ Core types and enums (`diloco/core/types.py`)

### 🚧 In Progress (Phase 3)

- 🚧 Synchronization manager
- 🚧 Coordinator (main training orchestration)
- 🚧 Checkpointing system
- 🚧 Logging and metrics

### 📋 TODO (Phase 4 & 5)

- ⏳ Main training script
- ⏳ Unit tests (outer optimizer, worker, communication)
- ⏳ Integration tests (end-to-end training)
- ⏳ Correctness tests (verify against paper)
- ⏳ MNIST example
- ⏳ Language model example
- ⏳ Documentation (architecture, getting started)

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd diloco-training

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

## Quick Start (Coming Soon)

Once the coordinator and training scripts are implemented, usage will look like:

```python
from diloco import DiLoCoConfig, DiLoCoCoordinator
from diloco.communication import NCCLBackend

# Load configuration
config = DiLoCoConfig.from_yaml("configs/mnist_diloco.yaml")

# Initialize backend
backend = NCCLBackend()
backend.initialize(rank=0, world_size=4)

# Create coordinator
coordinator = DiLoCoCoordinator(
    model_fn=create_model,
    config=config,
    comm_backend=backend,
    dataloader_fn=create_dataloader
)

# Run training
metrics = coordinator.run_training()
```

## Configuration Example

```yaml
# Training parameters
total_steps: 10000
batch_size: 64
num_workers: 4
seed: 42

# Inner optimizer (local training)
inner_optimizer:
  name: "sgd"
  lr: 0.01
  momentum: 0.9
  weight_decay: 0.0001

# Outer optimizer (global updates)
outer_optimizer:
  lr: 0.7  # Typically >> inner lr
  momentum: 0.9
  weight_decay: 0.0
  nesterov: true

# Worker settings
worker:
  local_steps: 100  # H = sync every 100 steps
  max_grad_norm: 1.0

# Communication
communication:
  backend: "nccl"
  init_method: "env://"

# Checkpointing
checkpoint:
  enabled: true
  save_dir: "./checkpoints"
  save_interval: 1000

# Logging
logging:
  log_interval: 10
  tensorboard: true
  tensorboard_dir: "./runs"
```

## Architecture

### Core Components

1. **Worker** (`diloco/core/worker.py`)
   - Manages local model replica and training
   - Executes H local steps with inner optimizer
   - Computes model deltas for synchronization
   - Applies global updates from outer optimizer

2. **Outer Optimizer** (`diloco/optimizers/outer_optimizer.py`)
   - Implements momentum-based global optimization
   - Operates on averaged model deltas (not gradients)
   - Supports Nesterov momentum and weight decay

3. **Communication Backend** (`diloco/communication/`)
   - Abstract interface for pluggable backends
   - NCCL implementation for GPU clusters
   - Gloo implementation for CPU clusters
   - Local backend for single-worker testing

4. **Configuration** (`diloco/config/schema.py`)
   - Type-safe dataclass-based configuration
   - YAML serialization support
   - Automatic validation

5. **Coordinator** (Coming Soon)
   - Orchestrates training across all workers
   - Manages synchronization schedule
   - Handles checkpointing and logging

## Design Philosophy

### Modularity

The framework is designed with clean abstractions:
- Communication backends are swappable (NCCL → MPI → gRPC)
- Workers are independent units
- Optimizers follow standard interfaces

This enables future extensions like:
- Heterogeneous hardware (mixed GPU/CPU/TPU)
- Different communication patterns
- Adaptive synchronization schedules

### Correctness First

Priority is on matching the paper specification:
- Algorithm implementations follow mathematical formulations exactly
- Comprehensive testing strategy (unit, integration, correctness)
- Reference comparisons with standard training

### Extensibility

Designed for future enhancements:
- Streaming/asynchronous updates
- Gradient compression
- Fault tolerance
- Advanced optimizers

## Testing Strategy

### Unit Tests
- Outer optimizer math (momentum, Nesterov, weight decay)
- Worker delta computation accuracy
- Communication operations (all-reduce, broadcast)
- Configuration validation

### Integration Tests
- End-to-end training loops
- Checkpoint save/load/resume
- Multi-worker coordination

### Correctness Tests
- Verify algorithm matches paper (Algorithm 1)
- Single-worker DiLoCo equals standard SGD
- Convergence on toy problems
- Reproducibility with fixed seeds

## Dependencies

- Python >= 3.8
- PyTorch >= 2.0.0
- NumPy >= 1.24.0
- PyYAML >= 6.0
- TensorBoard >= 2.11.0 (for logging)

## Contributing

This is a research implementation focusing on algorithm correctness and modularity. Contributions welcome for:
- Additional backends (MPI, gRPC)
- Performance optimizations
- Additional examples
- Documentation improvements

## References

- [DiLoCo Paper] (Google DeepMind)
- [Streaming DiLoCo Paper] (Google DeepMind)

## License

MIT License (or specify your license)

## Roadmap

### Phase 1: Foundation ✅
- Project structure
- Configuration system
- Communication backends
- Distributed utilities

### Phase 2: Core Algorithm ✅
- Outer optimizer
- Worker implementation
- Core types

### Phase 3: Training Loop 🚧
- Synchronization manager
- Coordinator
- Checkpointing
- Logging

### Phase 4: Validation ⏳
- Unit tests
- Integration tests
- Correctness verification
- MNIST example

### Phase 5: Documentation & Examples ⏳
- Complete documentation
- Language model example
- Performance benchmarks
- Getting started guide

## Contact

For questions or issues, please open an issue on GitHub.
