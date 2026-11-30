"""Tests for RB constraints, rate calculation, and allocation output."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from environment import NetworkEnvironment
from resource_allocation import (
    AllocationResultLogger,
    DataRateCalculator,
    ResourceBlockManager,
    allocate_resource_blocks,
)


class ResourceBlockManagerTests(unittest.TestCase):
    def test_pool_tracks_allocations_and_rejects_invalid_updates_atomically(self) -> None:
        manager = ResourceBlockManager(total_rbs=25)
        manager.allocate({"UAV-01": 10, "UAV-02": 8})
        self.assertEqual(manager.available_rbs, 7)

        with self.assertRaises(ValueError):
            manager.allocate({"UAV-01": 20, "UAV-02": 6})
        self.assertEqual(manager.allocated_rbs, {"UAV-01": 10, "UAV-02": 8})

        with self.assertRaises(ValueError):
            manager.allocate({"UAV-01": -1})
        with self.assertRaises(ValueError):
            manager.allocate({"UAV-01": 1.5})


class DataRateCalculatorTests(unittest.TestCase):
    def test_rate_increases_with_cqi_and_allocated_rbs(self) -> None:
        calculator = DataRateCalculator(total_rbs=25, bandwidth_mhz=5.0)
        low_cqi_rate = calculator.calculate_data_rate_mbps(1, 5, 0.6)
        high_cqi_rate = calculator.calculate_data_rate_mbps(15, 5, 20.0)
        more_rbs_rate = calculator.calculate_data_rate_mbps(15, 10, 20.0)

        self.assertGreater(high_cqi_rate, low_cqi_rate)
        self.assertGreater(more_rbs_rate, high_cqi_rate)
        self.assertLessEqual(more_rbs_rate, 20.0)
        self.assertEqual(
            calculator.calculate_data_rate_mbps(15, 0, 20.0),
            0.0,
        )


class AllocationPipelineTests(unittest.TestCase):
    def test_each_time_step_obeys_capacity_and_rate_limits(self) -> None:
        channel_results = NetworkEnvironment(num_uavs=5, seed=37).run(
            steps=20, verbose=False
        )
        allocations = allocate_resource_blocks(channel_results, total_rbs=25)
        repeated_allocations = allocate_resource_blocks(
            channel_results, total_rbs=25
        )

        self.assertTrue(allocations.equals(repeated_allocations))
        self.assertEqual(len(allocations), 100)
        self.assertTrue(allocations["allocated_rbs"].ge(0).all())
        self.assertTrue(
            np.equal(
                allocations["allocated_rbs"],
                np.floor(allocations["allocated_rbs"]),
            ).all()
        )
        self.assertTrue(
            allocations.groupby("time_step")["allocated_rbs"].sum().le(25).all()
        )
        self.assertTrue(
            allocations["expected_data_rate_mbps"].le(
                allocations["available_channel_rate_mbps"] + 1e-12
            ).all()
        )

    def test_population_and_rb_pool_are_configurable(self) -> None:
        channel_results = NetworkEnvironment(num_uavs=7, seed=5).run(
            steps=4, verbose=False
        )
        allocations = allocate_resource_blocks(channel_results, total_rbs=17)

        self.assertEqual(len(allocations), 28)
        self.assertTrue(allocations["total_available_rbs"].eq(17).all())
        self.assertTrue(
            allocations.groupby("time_step")["allocated_rbs"].sum().le(17).all()
        )

    def test_logger_writes_allocation_csv_and_three_plots(self) -> None:
        channel_results = NetworkEnvironment(num_uavs=2, seed=19).run(
            steps=3, verbose=False
        )
        allocations = allocate_resource_blocks(channel_results)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            csv_path = AllocationResultLogger.save_csv(
                allocations, output_dir / "allocation.csv"
            )
            plot_paths = AllocationResultLogger.save_plots(
                allocations, output_dir
            )

            self.assertTrue(csv_path.is_file())
            self.assertEqual(len(pd.read_csv(csv_path)), len(allocations))
            self.assertEqual(len(plot_paths), 3)
            self.assertTrue(all(plot_path.is_file() for plot_path in plot_paths))


if __name__ == "__main__":
    unittest.main()
