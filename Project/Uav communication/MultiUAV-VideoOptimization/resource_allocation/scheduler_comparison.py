"""Run traditional schedulers on identical channel results and score them."""

from dataclasses import dataclass
import math

import pandas as pd

from .pipeline import allocate_resource_blocks
from .schedulers import (
    BestCQIScheduler,
    ProportionalFairScheduler,
    RoundRobinScheduler,
)


@dataclass(frozen=True)
class SchedulerComparison:
    """Per-UAV, per-step results and aggregate scheduler metrics."""

    scheduling_results: pd.DataFrame
    performance_summary: pd.DataFrame
    per_uav_summary: pd.DataFrame
    throughput_over_time: pd.DataFrame


def jain_fairness_index(throughputs: list[float]) -> float:
    """Calculate Jain's fairness index for non-negative user throughputs."""
    if not throughputs:
        raise ValueError("At least one throughput value is required.")
    if any(not math.isfinite(value) or value < 0 for value in throughputs):
        raise ValueError("Throughputs must be finite and non-negative.")
    total = sum(throughputs)
    sum_of_squares = sum(value * value for value in throughputs)
    if sum_of_squares == 0:
        return 0.0
    value = total * total / (len(throughputs) * sum_of_squares)
    return min(1.0, max(0.0, value))


def run_scheduler_comparison(
    channel_results: pd.DataFrame,
    *,
    total_rbs: int = 25,
    bandwidth_mhz: float = 5.0,
    pf_averaging_factor: float = 0.1,
) -> SchedulerComparison:
    """Evaluate RR, Best-CQI, and PF against the same per-step channel trace."""
    scheduler_factories = (
        ("Round Robin", RoundRobinScheduler),
        ("Best-CQI", BestCQIScheduler),
        (
            "Proportional Fair",
            lambda: ProportionalFairScheduler(
                averaging_factor=pf_averaging_factor
            ),
        ),
    )
    result_frames = []
    for algorithm, scheduler_factory in scheduler_factories:
        allocations = allocate_resource_blocks(
            channel_results,
            total_rbs=total_rbs,
            bandwidth_mhz=bandwidth_mhz,
            strategy=scheduler_factory(),
        )
        allocations.insert(0, "algorithm", algorithm)
        result_frames.append(allocations)

    scheduling_results = pd.concat(result_frames, ignore_index=True)
    scheduling_results["delivered_video_bitrate_mbps"] = (
        scheduling_results["expected_data_rate_mbps"].where(
            scheduling_results["expected_data_rate_mbps"]
            <= scheduling_results["required_video_bitrate_mbps"],
            scheduling_results["required_video_bitrate_mbps"],
        )
    )
    scheduling_results["video_bitrate_satisfied"] = (
        scheduling_results["expected_data_rate_mbps"]
        >= scheduling_results["required_video_bitrate_mbps"]
    )

    per_uav_summary = (
        scheduling_results.groupby(["algorithm", "uav_id"], as_index=False)
        .agg(
            average_throughput_mbps=("expected_data_rate_mbps", "mean"),
            average_allocated_rbs=("allocated_rbs", "mean"),
            average_delivered_video_bitrate_mbps=(
                "delivered_video_bitrate_mbps",
                "mean",
            ),
            average_required_video_bitrate_mbps=(
                "required_video_bitrate_mbps",
                "mean",
            ),
            video_bitrate_satisfaction_fraction=("video_bitrate_satisfied", "mean"),
        )
    )
    per_uav_summary["video_bitrate_satisfaction_percent"] = (
        100.0 * per_uav_summary.pop("video_bitrate_satisfaction_fraction")
    )

    aggregation = {
        "total_system_throughput_mbps": ("expected_data_rate_mbps", "sum"),
        "total_allocated_rbs": ("allocated_rbs", "sum"),
        "total_available_rbs": ("total_available_rbs", "first"),
        "time_s": ("time_s", "first"),
    }
    throughput_over_time = (
        scheduling_results.groupby(["algorithm", "time_step"], as_index=False)
        .agg(**aggregation)
        .sort_values(["algorithm", "time_step"], ignore_index=True)
    )

    summary_rows = []
    for algorithm, group in per_uav_summary.groupby("algorithm", sort=False):
        time_series = throughput_over_time[
            throughput_over_time["algorithm"] == algorithm
        ]
        summary_rows.append(
            {
                "algorithm": algorithm,
                "uav_count": int(group["uav_id"].nunique()),
                "time_steps": int(time_series["time_step"].nunique()),
                "mean_system_throughput_mbps": float(
                    time_series["total_system_throughput_mbps"].mean()
                ),
                "average_uav_throughput_mbps": float(
                    group["average_throughput_mbps"].mean()
                ),
                "average_allocated_rbs_per_uav": float(
                    group["average_allocated_rbs"].mean()
                ),
                "average_delivered_video_bitrate_mbps": float(
                    group["average_delivered_video_bitrate_mbps"].mean()
                ),
                "video_bitrate_satisfaction_percent": float(
                    group["video_bitrate_satisfaction_percent"].mean()
                ),
                "average_rb_utilization_percent": float(
                    100.0
                    * (
                        time_series["total_allocated_rbs"]
                        / time_series["total_available_rbs"]
                    ).mean()
                ),
                "jain_fairness_index": jain_fairness_index(
                    group["average_throughput_mbps"].tolist()
                ),
            }
        )

    return SchedulerComparison(
        scheduling_results=scheduling_results,
        performance_summary=pd.DataFrame.from_records(summary_rows),
        per_uav_summary=per_uav_summary,
        throughput_over_time=throughput_over_time,
    )
