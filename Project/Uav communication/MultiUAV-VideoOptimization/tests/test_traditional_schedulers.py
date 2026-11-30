"""Tests for traditional scheduling behavior and comparison metrics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from environment import NetworkEnvironment
from resource_allocation import (
    DataRateCalculator,
    ProportionalFairScheduler,
    RoundRobinScheduler,
    UAVAllocationRequest,
    allocate_resource_blocks,
)
from resource_allocation.scheduler_comparison import (
    jain_fairness_index,
    run_scheduler_comparison,
)
from resource_allocation.scheduler_logger import SchedulerComparisonLogger


def make_distinct_channel_trace(steps: int = 12) -> pd.DataFrame:
    """Create a stable trace where CQI and rate differences affect scheduling."""
    links = (
        ("UAV-01", 15, 20.0),
        ("UAV-02", 8, 6.25),
        ("UAV-03", 2, 1.0),
    )
    records = []
    for time_step in range(1, steps + 1):
        for uav_id, cqi, available_rate in links:
            records.append(
                {
                    "time_step": time_step,
                    "time_s": float(time_step - 1),
                    "uav_id": uav_id,
                    "cqi": cqi,
                    "available_transmission_rate_mbps": available_rate,
                    "required_video_bitrate_mbps": 10.0,
                }
            )
    return pd.DataFrame.from_records(records)


class SchedulerBehaviorTests(unittest.TestCase):
    def test_round_robin_ignores_channel_quality_and_rotates_remainder(self) -> None:
        trace = make_distinct_channel_trace(steps=4)
        first = allocate_resource_blocks(
            trace,
            total_rbs=25,
            strategy=RoundRobinScheduler(),
        )
        changed_channel = trace.copy()
        changed_channel["cqi"] = changed_channel["uav_id"].map(
            {"UAV-01": 1, "UAV-02": 15, "UAV-03": 3}
        )
        changed_channel["available_transmission_rate_mbps"] = 1.0
        second = allocate_resource_blocks(
            changed_channel,
            total_rbs=25,
            strategy=RoundRobinScheduler(),
        )

        pd.testing.assert_series_equal(first["allocated_rbs"], second["allocated_rbs"])
        rows = first.pivot(
            index="time_step", columns="uav_id", values="allocated_rbs"
        )
        self.assertEqual(rows.loc[1].to_dict(), {
            "UAV-01": 9,
            "UAV-02": 8,
            "UAV-03": 8,
        })
        self.assertEqual(rows.loc[2].to_dict(), {
            "UAV-01": 8,
            "UAV-02": 9,
            "UAV-03": 8,
        })

    def test_pf_updates_average_throughput_history(self) -> None:
        scheduler = ProportionalFairScheduler(averaging_factor=0.2)
        calculator = DataRateCalculator(total_rbs=25)
        requests = [
            UAVAllocationRequest("UAV-01", 15, 20.0, 10.0),
            UAVAllocationRequest("UAV-02", 8, 6.25, 10.0),
        ]

        scheduler.allocate(requests, calculator)
        first_history = dict(scheduler.historical_average_rates_mbps)
        scheduler.allocate(requests, calculator)

        self.assertEqual(set(first_history), {"UAV-01", "UAV-02"})
        self.assertNotEqual(first_history, scheduler.historical_average_rates_mbps)
        scheduler.reset()
        self.assertEqual(scheduler.historical_average_rates_mbps, {})

    def test_jain_index_is_bounded_and_matches_known_values(self) -> None:
        self.assertEqual(jain_fairness_index([4.0, 4.0, 4.0]), 1.0)
        self.assertEqual(jain_fairness_index([1.0, 0.0]), 0.5)

    def test_schedulers_differ_and_obey_allocation_constraints(self) -> None:
        trace = make_distinct_channel_trace()
        comparison = run_scheduler_comparison(trace)
        repeated_comparison = run_scheduler_comparison(trace)
        results = comparison.scheduling_results
        pd.testing.assert_frame_equal(
            results, repeated_comparison.scheduling_results
        )
        allocations = {
            algorithm: frame.pivot(
                index="time_step", columns="uav_id", values="allocated_rbs"
            )
            for algorithm, frame in results.groupby("algorithm")
        }

        self.assertFalse(allocations["Round Robin"].equals(allocations["Best-CQI"]))
        self.assertFalse(
            allocations["Round Robin"].equals(allocations["Proportional Fair"])
        )
        self.assertFalse(
            allocations["Best-CQI"].equals(allocations["Proportional Fair"])
        )
        self.assertTrue(
            results.groupby(["algorithm", "time_step"])["allocated_rbs"]
            .sum()
            .le(25)
            .all()
        )
        self.assertTrue(results["allocated_rbs"].ge(0).all())
        self.assertTrue(
            np.equal(
                results["allocated_rbs"],
                np.floor(results["allocated_rbs"]),
            ).all()
        )
        self.assertTrue(
            comparison.performance_summary["jain_fairness_index"]
            .between(0.0, 1.0)
            .all()
        )

    def test_comparison_uses_identical_channel_rows_for_all_schedulers(self) -> None:
        channel_results = NetworkEnvironment(num_uavs=5, seed=47).run(
            steps=12, verbose=False
        )
        comparison = run_scheduler_comparison(channel_results)
        per_input = comparison.scheduling_results.groupby(
            ["time_step", "uav_id"]
        ).agg(
            cqi_count=("cqi", "nunique"),
            channel_rate_count=("available_channel_rate_mbps", "nunique"),
            demand_count=("required_video_bitrate_mbps", "nunique"),
        )

        self.assertEqual(len(comparison.scheduling_results), 5 * 12 * 3)
        self.assertTrue(per_input["cqi_count"].eq(1).all())
        self.assertTrue(per_input["channel_rate_count"].eq(1).all())
        self.assertTrue(per_input["demand_count"].eq(1).all())
        self.assertTrue(
            comparison.performance_summary["jain_fairness_index"]
            .between(0.0, 1.0)
            .all()
        )

    def test_logger_saves_all_comparison_tables_and_plots(self) -> None:
        comparison = run_scheduler_comparison(make_distinct_channel_trace(steps=4))
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            csv_paths = SchedulerComparisonLogger.save_csvs(
                comparison, output_dir
            )
            plot_paths = SchedulerComparisonLogger.save_plots(
                comparison, output_dir
            )

            self.assertEqual(len(csv_paths), 4)
            self.assertEqual(len(plot_paths), 5)
            self.assertTrue(all(path.is_file() for path in csv_paths.values()))
            self.assertTrue(all(path.is_file() for path in plot_paths))


if __name__ == "__main__":
    unittest.main()
