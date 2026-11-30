"""Round-robin resource-block scheduler."""

from typing import Mapping, Sequence

from ..data_rate import DataRateCalculator
from ..strategy import AllocationStrategy, UAVAllocationRequest


class RoundRobinScheduler(AllocationStrategy):
    """Assign RBs cyclically without consulting CQI or channel rate."""

    def __init__(self) -> None:
        self._next_index = 0

    def reset(self) -> None:
        """Reset the cyclic position before a new independent experiment."""
        self._next_index = 0

    def allocate(
        self,
        requests: Sequence[UAVAllocationRequest],
        data_rate_calculator: DataRateCalculator,
    ) -> Mapping[str, int]:
        if not requests:
            return {}

        ordered_requests = sorted(requests, key=lambda request: request.uav_id)
        allocations = {request.uav_id: 0 for request in ordered_requests}
        start_index = self._next_index % len(ordered_requests)
        for offset in range(data_rate_calculator.total_rbs):
            request = ordered_requests[
                (start_index + offset) % len(ordered_requests)
            ]
            allocations[request.uav_id] += 1
        self._next_index = (
            start_index + data_rate_calculator.total_rbs
        ) % len(ordered_requests)
        return allocations
