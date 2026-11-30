"""Pluggable RB-allocation strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from numbers import Integral
from typing import Mapping, Sequence

from .data_rate import DataRateCalculator


@dataclass(frozen=True)
class UAVAllocationRequest:
    """Channel and video-demand inputs for one UAV in one time step."""

    uav_id: str
    cqi: int
    available_channel_rate_mbps: float
    required_video_bitrate_mbps: float

    def __post_init__(self) -> None:
        if not isinstance(self.uav_id, str) or not self.uav_id.strip():
            raise ValueError("uav_id must not be empty.")
        if (
            not isinstance(self.cqi, Integral)
            or isinstance(self.cqi, bool)
            or not 1 <= self.cqi <= 15
        ):
            raise ValueError("cqi must be an integer between 1 and 15.")
        if (
            not math.isfinite(self.available_channel_rate_mbps)
            or self.available_channel_rate_mbps < 0
        ):
            raise ValueError(
                "available_channel_rate_mbps must be finite and non-negative."
            )
        if (
            not math.isfinite(self.required_video_bitrate_mbps)
            or self.required_video_bitrate_mbps <= 0
        ):
            raise ValueError(
                "required_video_bitrate_mbps must be finite and positive."
            )


class AllocationStrategy(ABC):
    """Interface for future allocation policies."""

    @abstractmethod
    def allocate(
        self,
        requests: Sequence[UAVAllocationRequest],
        data_rate_calculator: DataRateCalculator,
    ) -> Mapping[str, int]:
        """Return one non-negative integer RB count for every requested UAV."""


class DemandWeightedAllocator(AllocationStrategy):
    """Allocate by RB demand needed to meet each UAV's bitrate requirement.

    If aggregate RB demand is within capacity, only requested RBs are used.
    Otherwise, the pool is apportioned in proportion to each UAV's RB demand,
    using largest remainders and UAV ID as a deterministic tie-breaker.
    This is a simple infrastructure baseline, not PF, Best-CQI, or Round Robin.
    """

    def allocate(
        self,
        requests: Sequence[UAVAllocationRequest],
        data_rate_calculator: DataRateCalculator,
    ) -> dict[str, int]:
        requests_by_id: dict[str, UAVAllocationRequest] = {}
        for request in requests:
            if request.uav_id in requests_by_id:
                raise ValueError(f"Duplicate UAV ID in allocation input: {request.uav_id}")
            requests_by_id[request.uav_id] = request

        total_rbs = data_rate_calculator.total_rbs
        requested_rbs: dict[str, int] = {}
        for uav_id, request in requests_by_id.items():
            one_rb_rate_mbps = data_rate_calculator.calculate_data_rate_mbps(
                cqi=request.cqi,
                allocated_rbs=1,
                available_channel_rate_mbps=request.available_channel_rate_mbps,
            )
            if one_rb_rate_mbps <= 0:
                requested_rbs[uav_id] = 0
            else:
                requested_rbs[uav_id] = min(
                    total_rbs,
                    max(1, math.ceil(
                        request.required_video_bitrate_mbps / one_rb_rate_mbps
                    )),
                )

        total_requested = sum(requested_rbs.values())
        if total_requested <= total_rbs:
            return requested_rbs
        if total_requested == 0:
            return {uav_id: 0 for uav_id in requested_rbs}

        exact_shares = {
            uav_id: total_rbs * requested / total_requested
            for uav_id, requested in requested_rbs.items()
        }
        allocations = {
            uav_id: math.floor(exact_share)
            for uav_id, exact_share in exact_shares.items()
        }
        unassigned = total_rbs - sum(allocations.values())
        remainder_order = sorted(
            (
                uav_id
                for uav_id, requested in requested_rbs.items()
                if allocations[uav_id] < requested
            ),
            key=lambda uav_id: (-(exact_shares[uav_id] - allocations[uav_id]), uav_id),
        )
        if unassigned > len(remainder_order):
            raise ArithmeticError("Unable to apportion the remaining resource blocks.")
        for uav_id in remainder_order[:unassigned]:
            allocations[uav_id] += 1
        return allocations
