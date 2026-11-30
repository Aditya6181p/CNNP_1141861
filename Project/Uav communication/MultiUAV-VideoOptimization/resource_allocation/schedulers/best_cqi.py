"""Best-CQI resource-block scheduler."""

from typing import Mapping, Sequence

from ..data_rate import DataRateCalculator
from ..strategy import AllocationStrategy, UAVAllocationRequest


class BestCQIScheduler(AllocationStrategy):
    """Assign the full RB pool to a UAV with the highest current CQI.

    Equal-CQI candidates share winning turns over time. Lower-CQI UAVs receive
    no RBs in that interval, which can reduce their throughput and fairness.
    """

    def __init__(self) -> None:
        self._tie_cursor = 0

    def reset(self) -> None:
        """Reset tie rotation before a new independent experiment."""
        self._tie_cursor = 0

    def allocate(
        self,
        requests: Sequence[UAVAllocationRequest],
        data_rate_calculator: DataRateCalculator,
    ) -> Mapping[str, int]:
        if not requests:
            return {}

        highest_cqi = max(request.cqi for request in requests)
        candidates = sorted(
            request.uav_id for request in requests if request.cqi == highest_cqi
        )
        winner = candidates[self._tie_cursor % len(candidates)]
        self._tie_cursor = (self._tie_cursor + 1) % len(candidates)
        return {
            request.uav_id: (
                data_rate_calculator.total_rbs if request.uav_id == winner else 0
            )
            for request in requests
        }
