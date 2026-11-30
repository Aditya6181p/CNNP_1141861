"""Proportional-fair resource-block scheduler."""

import math
from typing import Mapping, Sequence

from ..data_rate import DataRateCalculator
from ..strategy import AllocationStrategy, UAVAllocationRequest


class ProportionalFairScheduler(AllocationStrategy):
    """Schedule each RB by instantaneous per-RB rate / historical average rate.

    All RBs have the same CQI in this simplified channel model, so a UAV's PF
    score remains constant across the RBs in one interval. Historical average
    rates are updated once after all RB assignments using an EWMA.
    """

    def __init__(
        self,
        averaging_factor: float = 0.1,
        initial_average_rate_mbps: float = 1.0,
    ) -> None:
        if not math.isfinite(averaging_factor) or not 0 < averaging_factor <= 1:
            raise ValueError("averaging_factor must be in (0, 1].")
        if (
            not math.isfinite(initial_average_rate_mbps)
            or initial_average_rate_mbps <= 0
        ):
            raise ValueError("initial_average_rate_mbps must be finite and positive.")
        self.averaging_factor = averaging_factor
        self.initial_average_rate_mbps = initial_average_rate_mbps
        self.historical_average_rates_mbps: dict[str, float] = {}
        self._tie_cursor = 0

    def reset(self) -> None:
        """Clear throughput history before a new independent experiment."""
        self.historical_average_rates_mbps.clear()
        self._tie_cursor = 0

    def allocate(
        self,
        requests: Sequence[UAVAllocationRequest],
        data_rate_calculator: DataRateCalculator,
    ) -> Mapping[str, int]:
        if not requests:
            return {}
        request_by_id = {request.uav_id: request for request in requests}
        if len(request_by_id) != len(requests):
            raise ValueError("PF allocation input contains duplicate UAV IDs.")

        per_rb_rates = {
            request.uav_id: data_rate_calculator.calculate_data_rate_mbps(
                cqi=request.cqi,
                allocated_rbs=1,
                available_channel_rate_mbps=request.available_channel_rate_mbps,
            )
            for request in requests
        }
        allocations = {request.uav_id: 0 for request in requests}
        if max(per_rb_rates.values(), default=0.0) > 0.0:
            for _ in range(data_rate_calculator.total_rbs):
                scores = {
                    uav_id: rate
                    / max(
                        self.historical_average_rates_mbps.get(
                            uav_id, self.initial_average_rate_mbps
                        ),
                        1e-12,
                    )
                    for uav_id, rate in per_rb_rates.items()
                }
                highest_score = max(scores.values())
                candidates = sorted(
                    uav_id
                    for uav_id, score in scores.items()
                    if math.isclose(score, highest_score, rel_tol=1e-12, abs_tol=0.0)
                )
                winner = candidates[self._tie_cursor % len(candidates)]
                self._tie_cursor = (self._tie_cursor + 1) % len(candidates)
                allocations[winner] += 1

        for uav_id, request in request_by_id.items():
            achieved_rate_mbps = data_rate_calculator.calculate_data_rate_mbps(
                cqi=request.cqi,
                allocated_rbs=allocations[uav_id],
                available_channel_rate_mbps=request.available_channel_rate_mbps,
            )
            previous_average = self.historical_average_rates_mbps.get(
                uav_id, self.initial_average_rate_mbps
            )
            self.historical_average_rates_mbps[uav_id] = (
                (1.0 - self.averaging_factor) * previous_average
                + self.averaging_factor * achieved_rate_mbps
            )
        return allocations
