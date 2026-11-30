"""Apply a pluggable RB-allocation strategy to per-step channel results."""

import math
from typing import Optional

import pandas as pd

from .data_rate import DataRateCalculator
from .resource_block_manager import ResourceBlockManager
from .strategy import AllocationStrategy, DemandWeightedAllocator, UAVAllocationRequest


REQUIRED_CHANNEL_COLUMNS = (
    "time_step",
    "uav_id",
    "cqi",
    "available_transmission_rate_mbps",
    "required_video_bitrate_mbps",
)


def allocate_resource_blocks(
    channel_results: pd.DataFrame,
    *,
    total_rbs: int = 25,
    bandwidth_mhz: float = 5.0,
    strategy: Optional[AllocationStrategy] = None,
) -> pd.DataFrame:
    """Allocate RBs independently at each time step of a channel DataFrame."""
    if not isinstance(channel_results, pd.DataFrame):
        raise ValueError("channel_results must be a Pandas DataFrame.")
    missing_columns = [
        column for column in REQUIRED_CHANNEL_COLUMNS if column not in channel_results
    ]
    if missing_columns:
        raise ValueError(
            "Channel results are missing required columns: "
            + ", ".join(missing_columns)
        )
    if channel_results.empty:
        raise ValueError("channel_results must contain at least one time step.")
    if channel_results.loc[:, REQUIRED_CHANNEL_COLUMNS].isnull().any().any():
        raise ValueError("Required channel input columns must not contain missing values.")
    if channel_results.duplicated(["time_step", "uav_id"]).any():
        raise ValueError("Each time step must contain at most one row per UAV.")

    manager = ResourceBlockManager(total_rbs)
    rate_calculator = DataRateCalculator(total_rbs, bandwidth_mhz)
    selected_strategy = strategy or DemandWeightedAllocator()
    records: list[dict[str, object]] = []

    for time_step, group in channel_results.groupby("time_step", sort=True):
        requests = [
            UAVAllocationRequest(
                uav_id=row["uav_id"],
                cqi=row["cqi"],
                available_channel_rate_mbps=(
                    row["available_transmission_rate_mbps"]
                ),
                required_video_bitrate_mbps=row["required_video_bitrate_mbps"],
            )
            for row in group.to_dict("records")
        ]
        proposed_allocations = selected_strategy.allocate(requests, rate_calculator)
        requested_uav_ids = {request.uav_id for request in requests}
        if set(proposed_allocations) != requested_uav_ids:
            raise ValueError(
                "Allocation strategy must return exactly one allocation per UAV."
            )
        allocations = manager.allocate(proposed_allocations)
        time_s = (
            float(group["time_s"].iloc[0])
            if "time_s" in group.columns
            else float(time_step)
        )

        for request in requests:
            allocated_rbs = allocations[request.uav_id]
            expected_rate = rate_calculator.calculate_data_rate_mbps(
                cqi=request.cqi,
                allocated_rbs=allocated_rbs,
                available_channel_rate_mbps=request.available_channel_rate_mbps,
            )
            if not math.isfinite(expected_rate):
                raise ArithmeticError("Expected data rate must be finite.")
            records.append(
                {
                    "time_step": time_step,
                    "time_s": time_s,
                    "uav_id": request.uav_id,
                    "cqi": request.cqi,
                    "available_channel_rate_mbps": (
                        request.available_channel_rate_mbps
                    ),
                    "required_video_bitrate_mbps": (
                        request.required_video_bitrate_mbps
                    ),
                    "total_available_rbs": manager.total_rbs,
                    "allocated_rbs": allocated_rbs,
                    "available_rbs_after_allocation": manager.available_rbs,
                    "expected_data_rate_mbps": expected_rate,
                }
            )

    return pd.DataFrame.from_records(records)
