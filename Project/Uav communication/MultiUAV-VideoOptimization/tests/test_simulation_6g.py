"""Unit tests for the 3GPP multi-UAV communication simulation and Our Execution optimizer."""

import unittest
import numpy as np

import simulation


class TestSimulationExecution(unittest.TestCase):
    """Test suite for 3GPP channel, Base Paper equations, and Our Execution optimization."""

    def setUp(self) -> None:
        self.K = 8
        self.N = 25
        self.T = 30
        self.seed = 42

    def test_cqi_trace_generation_bounds_and_shape(self) -> None:
        cqi_trace, uav_dists, sinr_trace, pl_db, pos = simulation.generate_cqi_traces(
            K=self.K, N=self.N, T=self.T, seed=self.seed
        )
        self.assertEqual(cqi_trace.shape, (self.T, self.K, self.N))
        self.assertEqual(sinr_trace.shape, (self.T, self.K))
        self.assertEqual(len(uav_dists), self.K)
        self.assertEqual(len(pl_db), self.K)
        self.assertEqual(pos.shape, (self.K, 3))

        # Check CQI bounds
        self.assertTrue(np.all(cqi_trace >= 1))
        self.assertTrue(np.all(cqi_trace <= 15))

        # Farther drones should have higher path loss
        self.assertGreater(pl_db[-1], pl_db[0])

    def test_mcs_and_video_rate_bounds(self) -> None:
        # 1 user allocated all 25 RBs at CQI 10 (3.9023 bps/Hz)
        x_alloc = np.ones((1, self.N), dtype=int)
        r_cqi = np.full((1, self.N), simulation.CQI_SE_TABLE[10])

        r_cqi_k, r_mcs_k, r_v_k = simulation.compute_mcs_and_video_rate(x_alloc, r_cqi)

        # R^V <= R^{MCS} <= R^{CQI}
        self.assertLessEqual(r_v_k[0], r_mcs_k[0] + 1e-6)
        self.assertLessEqual(r_mcs_k[0], r_cqi_k[0] + 1e-6)
        self.assertGreater(r_v_k[0], 0.0)

    def test_logarithmic_video_quality_formula(self) -> None:
        # Constant video bitrate: 2.0 Mbps
        r_v_hist = np.full((20, 4), 2.0)
        q_tk, q_t, r_bar = simulation.compute_video_quality(r_v_hist, t=15)

        expected_q = simulation.THETA_BASE * np.log10(simulation.BETA_BASE * 2.0)
        self.assertAlmostEqual(q_tk[0], expected_q, places=4)
        self.assertAlmostEqual(q_t, expected_q * 4, places=3)

    def test_our_execution_waste_reduction_and_fairness(self) -> None:
        cqi_trace, uav_dists, _, _, _ = simulation.generate_cqi_traces(
            K=self.K, N=self.N, T=self.T, seed=self.seed
        )
        res_dqn = simulation.simulate_scheduler(cqi_trace, mode="Base Paper (DQN)", uav_distances=uav_dists)
        res_our = simulation.simulate_scheduler(cqi_trace, mode="Our Execution", uav_distances=uav_dists)

        waste_dqn = np.mean(res_dqn["waste_mbps"][10:])
        waste_our = np.mean(res_our["waste_mbps"][10:])

        # Our Execution (pure math/signal processing) must reduce quantization waste
        self.assertLess(waste_our, waste_dqn)

        # Our Execution must achieve valid Jain's fairness in (0, 1]
        self.assertGreater(res_our["jains_fi"], 0.90)
        self.assertLessEqual(res_our["jains_fi"], 1.0)


if __name__ == "__main__":
    unittest.main()
