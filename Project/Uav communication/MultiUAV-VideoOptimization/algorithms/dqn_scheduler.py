"""Inner resource-block allocator controlled by a DQN-selected alpha."""

import math
from typing import Sequence

from resource_allocation.data_rate import DataRateCalculator
from resource_allocation.resource_block_manager import ResourceBlockManager
from resource_allocation.strategy import UAVAllocationRequest


class DQNPriorityAllocator:
    """Distribute 25 RBs using efficiency/fairness priority parameter alpha."""

    def __init__(
        self,
        alpha_values: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
        total_rbs: int = 25,
    ) -> None:
        if not alpha_values or any(
            not math.isfinite(alpha) or not 0 <= alpha <= 1
            for alpha in alpha_values
        ):
            raise ValueError("alpha_values must contain finite values in [0, 1].")
        self.alpha_values = tuple(float(alpha) for alpha in alpha_values)
        self.total_rbs = int(total_rbs)
        self._history: dict[str, float] = {}
        self._previous_allocations: dict[str, int] = {}
        self._cumulative_rates: dict[str, float] = {}
        self._interval_counts: dict[str, int] = {}

    @property
    def action_count(self) -> int:
        return len(self.alpha_values)

    def reset(self) -> None:
        self._history.clear()
        self._previous_allocations.clear()
        self._cumulative_rates.clear()
        self._interval_counts.clear()

    def allocate(
        self,
        action: int,
        requests: Sequence[UAVAllocationRequest],
        rate_calculator: DataRateCalculator,
    ) -> dict[str, int]:
        if not 0 <= action < len(self.alpha_values):
            raise ValueError("action is outside the configured alpha action set.")
        if not requests:
            return {}

        alpha = self.alpha_values[action]
        requests_by_id = {request.uav_id: request for request in requests}
        if len(requests_by_id) != len(requests):
            raise ValueError("DQN allocation input contains duplicate UAV IDs.")

        maximum_channel_rate = max(
            request.available_channel_rate_mbps for request in requests
        )
        maximum_channel_rate = max(maximum_channel_rate, 1e-12)
        priorities: dict[str, float] = {}

        for request in requests:
            efficiency = (
                request.available_channel_rate_mbps / maximum_channel_rate
            )
            historical_average = self._history.get(request.uav_id, 1.0)
            inverse_fairness = 1.0 / max(historical_average, 1e-12)
            fairness_priority = inverse_fairness
            if max(
                1.0 / max(
                    self._history.get(item.uav_id, 1.0),
                    1e-12,
                )
                for item in requests
            ) > 0:
                maximum_fairness = max(
                    1.0 / max(
                        self._history.get(item.uav_id, 1.0),
                        1e-12,
                    )
                    for item in requests
                )
                fairness_priority /= max(maximum_fairness, 1e-12)
            priorities[request.uav_id] = (
                alpha * efficiency + (1.0 - alpha) * fairness_priority
            )

        total_priority = sum(priorities.values())
        if total_priority <= 0:
            exact_shares = {
                uav_id: self.total_rbs / len(requests)
                for uav_id in requests_by_id
            }
        else:
            exact_shares = {
                uav_id: self.total_rbs * priority / total_priority
                for uav_id, priority in priorities.items()
            }

        allocations = {
            uav_id: int(math.floor(exact_share))
            for uav_id, exact_share in exact_shares.items()
        }
        remaining_rbs = self.total_rbs - sum(allocations.values())
        remainder_order = sorted(
            requests_by_id,
            key=lambda uav_id: (
                -(exact_shares[uav_id] - allocations[uav_id]),
                uav_id,
            ),
        )
        for uav_id in remainder_order[:remaining_rbs]:
            allocations[uav_id] += 1

        manager = ResourceBlockManager(self.total_rbs)
        allocations = manager.allocate(allocations)
        self._previous_allocations = dict(allocations)

        for request in requests:
            achieved_rate = rate_calculator.calculate_data_rate_mbps(
                cqi=request.cqi,
                allocated_rbs=allocations[request.uav_id],
                available_channel_rate_mbps=request.available_channel_rate_mbps,
            )
            cumulative = self._cumulative_rates.get(request.uav_id, 0.0)
            count = self._interval_counts.get(request.uav_id, 0)
            count += 1
            cumulative += achieved_rate
            self._cumulative_rates[request.uav_id] = cumulative
            self._interval_counts[request.uav_id] = count
            self._history[request.uav_id] = cumulative / count
        return allocations

    def previous_allocations(self) -> dict[str, int]:
        return dict(self._previous_allocations)
