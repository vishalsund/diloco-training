"""
Abstract communication backend interface for DiLoCo.

This module defines the abstract base class for communication backends,
enabling support for multiple distributed communication libraries (NCCL, MPI, gRPC, etc.).
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional
import torch


class ReduceOp(Enum):
    """Reduction operations for all-reduce."""

    SUM = "sum"
    MEAN = "mean"
    MAX = "max"
    MIN = "min"
    PRODUCT = "product"


class CommunicationBackend(ABC):
    """
    Abstract base class for distributed communication backends.

    This interface defines the contract that all communication backends must implement.
    Backends handle inter-worker communication for collective operations like
    all-reduce and broadcast.

    Example:
        backend = NCCLBackend()
        backend.initialize(rank=0, world_size=4)
        tensors = [torch.randn(10, 10)]
        backend.all_reduce(tensors)
        backend.finalize()
    """

    @abstractmethod
    def initialize(self, rank: int, world_size: int, **kwargs):
        """
        Initialize the communication backend.

        Args:
            rank: Rank of the current process (0 to world_size-1)
            world_size: Total number of processes
            **kwargs: Backend-specific initialization arguments
                For NCCL: init_method, timeout, etc.
                For MPI: communicator, etc.

        Raises:
            RuntimeError: If initialization fails
        """
        pass

    @abstractmethod
    def all_reduce(
        self,
        tensors: List[torch.Tensor],
        op: ReduceOp = ReduceOp.SUM,
        async_op: bool = False,
    ) -> Optional[List[torch.Tensor]]:
        """
        Perform all-reduce operation across all workers.

        All workers must call this function with tensors of the same shape.
        After the operation, all workers will have the reduced result.

        Args:
            tensors: List of tensors to reduce. All tensors must be on the same device.
            op: Reduction operation to perform (SUM, MEAN, MAX, MIN, PRODUCT)
            async_op: If True, return immediately without waiting for completion.
                     The operation will complete asynchronously.

        Returns:
            If async_op=False: None (tensors are modified in-place)
            If async_op=True: Work handle that can be waited on

        Example:
            # Synchronous all-reduce (blocking)
            tensors = [torch.tensor([1.0, 2.0])]
            backend.all_reduce(tensors, op=ReduceOp.SUM)
            # tensors[0] now contains the sum across all workers

            # Asynchronous all-reduce (non-blocking)
            work = backend.all_reduce(tensors, async_op=True)
            # Do other work...
            work.wait()  # Wait for completion
        """
        pass

    @abstractmethod
    def broadcast(
        self, tensors: List[torch.Tensor], src: int = 0, async_op: bool = False
    ) -> Optional[List[torch.Tensor]]:
        """
        Broadcast tensors from source rank to all other ranks.

        Args:
            tensors: List of tensors to broadcast. On src rank, these are the values
                    to send. On other ranks, these tensors will be overwritten.
            src: Source rank that holds the data to broadcast
            async_op: If True, return immediately without waiting for completion

        Returns:
            If async_op=False: None (tensors are modified in-place)
            If async_op=True: Work handle that can be waited on

        Example:
            tensors = [torch.zeros(10)]
            # Rank 0 broadcasts its tensor to all ranks
            backend.broadcast(tensors, src=0)
        """
        pass

    @abstractmethod
    def barrier(self):
        """
        Synchronization barrier.

        Blocks until all workers in the group have reached this call.
        Useful for ensuring all workers are synchronized before proceeding.

        Example:
            # Ensure all workers complete initialization before training
            initialize_model()
            backend.barrier()
            start_training()
        """
        pass

    @abstractmethod
    def finalize(self):
        """
        Clean up and finalize the communication backend.

        Should be called at the end of training to properly release resources.
        After calling this, the backend cannot be used again.

        Example:
            backend.finalize()
        """
        pass

    @property
    @abstractmethod
    def rank(self) -> int:
        """
        Get the rank of the current process.

        Returns:
            Rank (0 to world_size-1)
        """
        pass

    @property
    @abstractmethod
    def world_size(self) -> int:
        """
        Get the total number of processes.

        Returns:
            World size (total number of workers)
        """
        pass

    @property
    @abstractmethod
    def is_initialized(self) -> bool:
        """
        Check if the backend has been initialized.

        Returns:
            True if initialize() has been called successfully
        """
        pass

    def all_reduce_mean(self, tensors: List[torch.Tensor]) -> None:
        """
        Convenience method for all-reduce with mean operation.

        Equivalent to all_reduce(tensors, op=ReduceOp.MEAN)

        Args:
            tensors: List of tensors to average across all workers
        """
        # Default implementation - can be overridden for efficiency
        self.all_reduce(tensors, op=ReduceOp.SUM)
        for tensor in tensors:
            tensor.div_(self.world_size)

    def all_gather_tensors(
        self, tensor: torch.Tensor
    ) -> List[torch.Tensor]:
        """
        Gather tensors from all workers into a list.

        Optional method that backends can implement for debugging/monitoring.

        Args:
            tensor: Tensor to gather from this worker

        Returns:
            List of tensors from all workers (only on rank 0, empty list on others)
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement all_gather_tensors"
        )


class LocalBackend(CommunicationBackend):
    """
    Local backend for single-process simulation.

    This backend is used for testing and debugging without actual distributed communication.
    All collective operations are no-ops since there's only one worker.

    Example:
        backend = LocalBackend()
        backend.initialize(rank=0, world_size=1)
        # all_reduce, broadcast, etc. become no-ops
    """

    def __init__(self):
        self._rank = 0
        self._world_size = 1
        self._initialized = False

    def initialize(self, rank: int, world_size: int, **kwargs):
        """Initialize local backend (no-op)."""
        if world_size != 1:
            raise ValueError(
                f"LocalBackend only supports world_size=1, got {world_size}"
            )
        self._rank = rank
        self._world_size = world_size
        self._initialized = True

    def all_reduce(
        self,
        tensors: List[torch.Tensor],
        op: ReduceOp = ReduceOp.SUM,
        async_op: bool = False,
    ) -> Optional[List[torch.Tensor]]:
        """No-op for single worker."""
        return None

    def broadcast(
        self, tensors: List[torch.Tensor], src: int = 0, async_op: bool = False
    ) -> Optional[List[torch.Tensor]]:
        """No-op for single worker."""
        return None

    def barrier(self):
        """No-op for single worker."""
        pass

    def finalize(self):
        """Finalize local backend."""
        self._initialized = False

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def is_initialized(self) -> bool:
        return self._initialized
