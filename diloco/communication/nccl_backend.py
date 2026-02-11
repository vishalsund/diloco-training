"""
NCCL communication backend implementation using PyTorch Distributed.

This module provides a production-ready backend for GPU-to-GPU communication
using NVIDIA's NCCL library through PyTorch's distributed package.
"""

from typing import List, Optional
import torch
import torch.distributed as dist
from datetime import timedelta

from .backend import CommunicationBackend, ReduceOp


class NCCLBackend(CommunicationBackend):
    """
    NCCL backend for PyTorch distributed communication.

    This backend uses PyTorch's distributed package with NCCL for efficient
    GPU-to-GPU communication. NCCL is optimized for NVIDIA GPUs and provides
    high-performance collective operations.

    Example:
        import os

        # Set environment variables (usually done by torchrun)
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '4'
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '29500'

        backend = NCCLBackend()
        backend.initialize(
            rank=int(os.environ['RANK']),
            world_size=int(os.environ['WORLD_SIZE']),
            init_method='env://'
        )

        # Use for communication
        tensors = [torch.randn(10, 10).cuda()]
        backend.all_reduce(tensors)

        backend.finalize()
    """

    # Map ReduceOp enum to torch.distributed reduce operations
    _REDUCE_OP_MAP = {
        ReduceOp.SUM: dist.ReduceOp.SUM,
        ReduceOp.MEAN: dist.ReduceOp.SUM,  # We'll divide afterward
        ReduceOp.MAX: dist.ReduceOp.MAX,
        ReduceOp.MIN: dist.ReduceOp.MIN,
        ReduceOp.PRODUCT: dist.ReduceOp.PRODUCT,
    }

    def __init__(self):
        """Initialize NCCL backend."""
        self._rank = -1
        self._world_size = -1
        self._initialized = False

    def initialize(
        self,
        rank: int,
        world_size: int,
        init_method: str = "env://",
        timeout_seconds: int = 1800,
        backend: str = "nccl",
        **kwargs
    ):
        """
        Initialize PyTorch distributed with NCCL backend.

        Args:
            rank: Rank of the current process (0 to world_size-1)
            world_size: Total number of processes
            init_method: Method for process group initialization. Options:
                - "env://": Use environment variables (MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE)
                - "tcp://hostname:port": Use TCP with explicit address
            timeout_seconds: Timeout for collective operations
            backend: Backend to use ("nccl" for GPU, "gloo" for CPU)
            **kwargs: Additional arguments passed to init_process_group

        Raises:
            RuntimeError: If initialization fails or CUDA is not available for NCCL
        """
        if self._initialized:
            raise RuntimeError("Backend already initialized. Call finalize() first.")

        # Validate CUDA availability for NCCL
        if backend == "nccl" and not torch.cuda.is_available():
            raise RuntimeError(
                "NCCL backend requires CUDA, but CUDA is not available. "
                "Use backend='gloo' for CPU-only execution."
            )

        self._rank = rank
        self._world_size = world_size

        # Initialize process group
        try:
            dist.init_process_group(
                backend=backend,
                init_method=init_method,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=timeout_seconds),
                **kwargs
            )
            self._initialized = True
        except Exception as e:
            raise RuntimeError(f"Failed to initialize distributed backend: {e}") from e

        # Verify initialization
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise RuntimeError(
                f"Rank/world_size mismatch after initialization. "
                f"Expected rank={rank}, world_size={world_size}, "
                f"got rank={dist.get_rank()}, world_size={dist.get_world_size()}"
            )

    def all_reduce(
        self,
        tensors: List[torch.Tensor],
        op: ReduceOp = ReduceOp.SUM,
        async_op: bool = False,
    ) -> Optional[List[torch.Tensor]]:
        """
        Perform all-reduce operation using NCCL.

        Args:
            tensors: List of tensors to reduce (must be on GPU for NCCL)
            op: Reduction operation
            async_op: If True, return without waiting for completion

        Returns:
            None if async_op=False, else work handle

        Raises:
            RuntimeError: If backend not initialized or tensors are invalid
        """
        self._check_initialized()

        if not tensors:
            return None

        # Get the torch.distributed reduce op
        torch_op = self._REDUCE_OP_MAP[op]

        # Perform all-reduce on each tensor
        works = []
        for tensor in tensors:
            if not tensor.is_cuda and dist.get_backend() == "nccl":
                raise RuntimeError(
                    f"NCCL backend requires CUDA tensors, "
                    f"but got tensor on device {tensor.device}"
                )

            work = dist.all_reduce(tensor, op=torch_op, async_op=True)
            works.append(work)

        # If MEAN operation, divide by world size after reduction
        if op == ReduceOp.MEAN:
            for work in works:
                work.wait()
            for tensor in tensors:
                tensor.div_(self._world_size)
            return None

        # Wait for completion if synchronous
        if not async_op:
            for work in works:
                work.wait()
            return None
        else:
            # Return work handle for async operations
            return works

    def broadcast(
        self, tensors: List[torch.Tensor], src: int = 0, async_op: bool = False
    ) -> Optional[List[torch.Tensor]]:
        """
        Broadcast tensors from source rank to all ranks.

        Args:
            tensors: List of tensors to broadcast
            src: Source rank
            async_op: If True, return without waiting for completion

        Returns:
            None if async_op=False, else work handle

        Raises:
            RuntimeError: If backend not initialized or src is invalid
        """
        self._check_initialized()

        if not tensors:
            return None

        if not 0 <= src < self._world_size:
            raise ValueError(f"Invalid src rank {src}. Must be in [0, {self._world_size})")

        # Perform broadcast on each tensor
        works = []
        for tensor in tensors:
            if not tensor.is_cuda and dist.get_backend() == "nccl":
                raise RuntimeError(
                    f"NCCL backend requires CUDA tensors, "
                    f"but got tensor on device {tensor.device}"
                )

            work = dist.broadcast(tensor, src=src, async_op=True)
            works.append(work)

        # Wait for completion if synchronous
        if not async_op:
            for work in works:
                work.wait()
            return None
        else:
            return works

    def barrier(self):
        """
        Synchronization barrier across all ranks.

        Blocks until all processes have reached this call.
        """
        self._check_initialized()
        dist.barrier()

    def finalize(self):
        """
        Destroy the process group and clean up resources.
        """
        if self._initialized:
            dist.destroy_process_group()
            self._initialized = False
            self._rank = -1
            self._world_size = -1

    @property
    def rank(self) -> int:
        """Get current process rank."""
        return self._rank

    @property
    def world_size(self) -> int:
        """Get total number of processes."""
        return self._world_size

    @property
    def is_initialized(self) -> bool:
        """Check if backend is initialized."""
        return self._initialized and dist.is_initialized()

    def all_gather_tensors(self, tensor: torch.Tensor) -> List[torch.Tensor]:
        """
        Gather tensors from all workers.

        Args:
            tensor: Tensor to gather from this rank

        Returns:
            List of tensors from all ranks

        Example:
            local_tensor = torch.tensor([rank])
            all_tensors = backend.all_gather_tensors(local_tensor)
            # all_tensors = [tensor([0]), tensor([1]), tensor([2]), tensor([3])]
        """
        self._check_initialized()

        tensor_list = [torch.zeros_like(tensor) for _ in range(self._world_size)]
        dist.all_gather(tensor_list, tensor)
        return tensor_list

    def _check_initialized(self):
        """Check if backend is initialized, raise error if not."""
        if not self._initialized:
            raise RuntimeError(
                "Backend not initialized. Call initialize() before using communication operations."
            )


class GlooBackend(NCCLBackend):
    """
    Gloo backend for CPU-based distributed communication.

    Gloo is a PyTorch backend that works on both CPU and GPU but is
    primarily used for CPU communication. It's useful for:
    - Testing on machines without GPUs
    - CPU-only training
    - Mixed CPU-GPU scenarios

    Usage is identical to NCCLBackend, but specify backend='gloo':
        backend = GlooBackend()
        backend.initialize(rank=0, world_size=4, backend='gloo')
    """

    def initialize(
        self,
        rank: int,
        world_size: int,
        init_method: str = "env://",
        timeout_seconds: int = 1800,
        backend: str = "gloo",
        **kwargs
    ):
        """
        Initialize with Gloo backend (default to gloo instead of nccl).
        """
        super().initialize(
            rank=rank,
            world_size=world_size,
            init_method=init_method,
            timeout_seconds=timeout_seconds,
            backend=backend,
            **kwargs
        )
