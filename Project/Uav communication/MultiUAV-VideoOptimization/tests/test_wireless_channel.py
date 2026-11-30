"""Focused validation for the reusable wireless channel model."""

import unittest

import numpy as np

from environment import NetworkEnvironment, WirelessChannelModel


class WirelessChannelTests(unittest.TestCase):
    def test_cqi_is_bounded_and_monotonic_with_sinr(self) -> None:
        sinr_values = [-30.0, -6.0, 0.0, 10.0, 30.0]
        cqi_values = [WirelessChannelModel.cqi_from_sinr(value) for value in sinr_values]

        self.assertTrue(all(1 <= cqi <= 15 for cqi in cqi_values))
        self.assertEqual(cqi_values, sorted(cqi_values))
        self.assertEqual(cqi_values[0], 1)
        self.assertEqual(cqi_values[-1], 15)

    def test_custom_cqi_threshold_table_is_used(self) -> None:
        thresholds = tuple(float(value) for value in range(0, 28, 2))
        model = WirelessChannelModel(cqi_sinr_thresholds_db=thresholds)

        self.assertEqual(model.cqi_from_sinr(5.0, model.cqi_sinr_thresholds_db), 4)

    def test_path_loss_and_received_power_increase_with_distance(self) -> None:
        near_model = WirelessChannelModel(seed=9, shadowing_std_db=0.0)
        far_model = WirelessChannelModel(seed=9, shadowing_std_db=0.0)
        near = near_model.sample("UAV-01", 100.0)
        far = far_model.sample("UAV-01", 200.0)

        self.assertGreater(far.path_loss_db, near.path_loss_db)
        self.assertLess(
            far.received_signal_power_dbm, near.received_signal_power_dbm
        )

    def test_samples_are_finite_reproducible_and_cqi_bounded(self) -> None:
        first = WirelessChannelModel(seed=21)
        second = WirelessChannelModel(seed=21)
        measurements_a = [
            first.sample("UAV-01", 300.0) for _ in range(500)
        ]
        measurements_b = [
            second.sample("UAV-01", 300.0) for _ in range(500)
        ]

        self.assertEqual(measurements_a, measurements_b)
        self.assertTrue(all(np.isfinite(item.sinr_db) for item in measurements_a))
        self.assertTrue(all(1 <= item.cqi <= 15 for item in measurements_a))
        self.assertGreater(
            len({item.small_scale_fading_db for item in measurements_a}), 1
        )

    def test_environment_exports_per_uav_channel_measurements(self) -> None:
        environment = NetworkEnvironment(num_uavs=5, seed=13)
        results = environment.run(steps=10, verbose=False)
        repeated_results = environment.run(steps=10, verbose=False)

        self.assertTrue(results.equals(repeated_results))
        self.assertEqual(len(results), 50)
        self.assertEqual(set(results["uav_id"].unique()), {
            "UAV-01",
            "UAV-02",
            "UAV-03",
            "UAV-04",
            "UAV-05",
        })
        self.assertTrue(np.isfinite(results["sinr_db"]).all())
        self.assertTrue(results["cqi"].between(1, 15).all())
        self.assertTrue(np.isfinite(results["received_signal_power_dbm"]).all())
        self.assertTrue(np.isfinite(results["path_loss_db"]).all())
        self.assertTrue(results["sinr_db"].between(-50.0, 80.0).all())


if __name__ == "__main__":
    unittest.main()
