"""Reusable resource-allocation components for the multi-UAV simulation."""

from .data_rate import DataRateCalculator
from .pipeline import allocate_resource_blocks
from .resource_block_manager import ResourceBlockManager
from .result_logger import AllocationResultLogger
from .strategy import (
    AllocationStrategy,
    DemandWeightedAllocator,
    UAVAllocationRequest,
)
from .schedulers import (
    BestCQIScheduler,
    ProportionalFairScheduler,
    RoundRobinScheduler,
)

__all__ = [
    "AllocationResultLogger",
    "AllocationStrategy",
    "BestCQIScheduler",
    "DataRateCalculator",
    "DemandWeightedAllocator",
    "ProportionalFairScheduler",
    "ResourceBlockManager",
    "RoundRobinScheduler",
    "UAVAllocationRequest",
    "allocate_resource_blocks",
]
