"""Comprehensive unit tests for the unified Multi-UAV LAWN Simulation Engine."""

from __future__ import annotations

import unittest
import numpy as np
import torch

import simulation


class TestMultiUAVSimulation(unittest.TestCase):
    """Verify channel physics, C1-C5 modules, feasibility constraints, and DRL agents."""

    def setUp(self) -> None:
        self.cfg = simulation.SimConfig(
            num_uavs=12,
            total_rbs=52,
            eval_steps=35,
            dqn_episodes=3,
            dqn_episode_steps=20,
            ppo_episodes=3,
            ppo_episode_steps=20,
            lstm_epochs=3,
        )

    def test_lawn_channel_bounds_and_physics(self) -> None:
        sim = simulation.LAWNChannelSimulator(self.cfg)
        ep1 = sim.generate(K=12, N=52, T=35, seed=42)
        ep2 = sim.generate(K=12, N=52, T=35, seed=42)

        self.assertEqual(ep1.cqi_true.shape, (35, 12, 52))
        self.assertEqual(ep1.cqi_obs.shape, (35, 12, 52))
        self.assertEqual(ep1.positions.shape, (35, 12, 3))
        self.assertTrue(np.all((ep1.cqi_true >= 1) & (ep1.cqi_true <= 15)))
        self.assertTrue(np.all((ep1.cqi_obs >= 1) & (ep1.cqi_obs <= 15)))

        # Deterministic reproducibility under fixed seed
        np.testing.assert_array_equal(ep1.cqi_true, ep2.cqi_true)
        np.testing.assert_array_equal(ep1.cqi_obs, ep2.cqi_obs)
        np.testing.assert_allclose(ep1.positions, ep2.positions)

        # Edge UAVs (1600m) must experience higher path loss and lower LoS probability than 400m
        self.assertGreater(float(np.mean(ep1.pl_db[:, -1])), float(np.mean(ep1.pl_db[:, 0])))
        self.assertLess(float(np.mean(ep1.p_los[:, -1])), float(np.mean(ep1.p_los[:, 0])))

    def test_content_aware_video_quality_c4(self) -> None:
        th_c4, bt_c4, labels_c4 = simulation.assign_uav_video_classes(6, content_aware=True)
        self.assertEqual(len(set(labels_c4)), 3)
        self.assertAlmostEqual(float(th_c4[0]), 0.850, places=3)
        self.assertAlmostEqual(float(th_c4[1]), 0.976, places=3)
        self.assertAlmostEqual(float(th_c4[2]), 1.150, places=3)

        th_base, bt_base, _ = simulation.assign_uav_video_classes(6, content_aware=False)
        np.testing.assert_allclose(th_base, 0.976)
        np.testing.assert_allclose(bt_base, 143.2)

        r_hist = np.full((20, 3), 2.0, dtype=float)
        q_tk, q_t, r_bar = simulation.compute_video_quality(
            r_hist, t=15, window_size=10, theta_k=th_c4[:3], beta_k=bt_c4[:3]
        )
        np.testing.assert_allclose(r_bar, 2.0)
        expected = np.maximum(th_c4[:3] * np.log10(bt_c4[:3] * 2.0), 0.0)
        np.testing.assert_allclose(q_tk, expected, rtol=1e-5)
        self.assertAlmostEqual(q_t, float(np.sum(expected)), places=5)

    def test_ofdma_and_c3_bitrate_repair_constraints(self) -> None:
        sim = simulation.LAWNChannelSimulator(self.cfg)
        ep = sim.generate(K=20, N=52, T=40, seed=77)
        bitrates = self.cfg.discrete_bitrates()
        r_hist = np.full((40, 20), 1.0, dtype=float)
        weights = np.ones(20, dtype=float)

        x_base, r_cqi_b, r_mcs_b, r_v_b, _ = simulation.inner_layer_base(
            ep.cqi_obs[15], weights, bitrates, self.cfg.rb_bandwidth_mhz
        )
        x_c3, r_cqi_c3, r_mcs_c3, r_v_c3, _ = simulation.inner_layer_bitrate_aware(
            ep.cqi_obs[15],
            weights,
            ep.distances_2d[15],
            ep.theta_k,
            ep.beta_k,
            r_hist,
            15,
            bitrates,
            rb_bandwidth_mhz=self.cfg.rb_bandwidth_mhz,
            pred_cqi_mean=None,
            cqi_true_t=None,
            enable_repair=True,
        )

        # Strict OFDMA constraint: each RB assigned to exactly one UAV
        np.testing.assert_array_equal(np.sum(x_base, axis=0), np.ones(52, dtype=int))
        np.testing.assert_array_equal(np.sum(x_c3, axis=0), np.ones(52, dtype=int))
        self.assertTrue(np.all((x_c3 == 0) | (x_c3 == 1)))

        # Rate hierarchy feasibility: R^V <= R^MCS <= R^CQI
        self.assertTrue(np.all(r_v_b <= r_mcs_b + 1e-6))
        self.assertTrue(np.all(r_mcs_b <= r_cqi_b + 1e-6))
        self.assertTrue(np.all(r_v_c3 <= r_mcs_c3 + 1e-6))
        self.assertTrue(np.all(r_mcs_c3 <= r_cqi_c3 + 1e-6))

        # C3 must deliver strictly higher video bitrate efficiency and lower quantization waste than greedy Base
        waste_base = float(np.sum(np.maximum(r_mcs_b - r_v_b, 0.0)))
        waste_c3 = float(np.sum(np.maximum(r_mcs_c3 - r_v_c3, 0.0)))
        self.assertLess(waste_c3, waste_base)

    def test_c2_lstm_predictor_persistence_init_and_bounds(self) -> None:
        model = simulation.ChannelPredictorLSTM(input_dim=5, hidden_dim=16)
        seq = torch.rand((4, 8, 5), dtype=torch.float32)
        seq[:, :, 0] = torch.clamp(seq[:, :, 0], 1.0 / 15.0, 1.0)
        with torch.no_grad():
            pred = model(seq)
        # Zero-initialized residual head must start exactly at last observed CQI (Persistence)
        self.assertTrue(torch.allclose(pred, seq[:, -1, 0], atol=1e-6))

        ep = simulation.LAWNChannelSimulator(self.cfg).generate(K=12, N=52, T=30, seed=42)
        pred_seq = simulation.predict_cqi_sequence(model, ep, history_len=8)
        self.assertEqual(pred_seq.shape, (30, 12))
        self.assertTrue(np.all((pred_seq >= 1.0) & (pred_seq <= 15.0)))

    def test_dqn_training_step(self) -> None:
        dqn, hist = simulation.train_base_dqn(self.cfg, seed=42)
        self.assertEqual(len(hist), self.cfg.dqn_episodes)
        self.assertTrue(np.all(np.isfinite(hist["dqn_reward"].to_numpy())))
        action = dqn.select_action(np.full(6, 0.5, dtype=np.float32), training=False)
        self.assertGreaterEqual(action, 0)
        self.assertLess(action, len(self.cfg.dqn_alpha_grid))

    def test_attention_ppo_zero_shot_and_numpy_equivalence(self) -> None:
        sim = simulation.LAWNChannelSimulator(self.cfg)
        ppo = simulation.AttentionPPOAgent(self.cfg, seed=42)
        ep20 = sim.generate(K=20, N=52, T=30, seed=42)

        state = ppo.build_uav_state(
            ep20, 10, np.mean(ep20.cqi_obs[10], axis=1), np.ones(20), np.full(20, 0.05), 52
        )
        with torch.no_grad():
            mu_torch, _, _ = ppo.net(torch.from_numpy(state).unsqueeze(0))
        mu_np = ppo._act_numpy(state)
        np.testing.assert_allclose(mu_torch.squeeze(0).numpy(), mu_np, atol=1e-5)

        # Zero-shot evaluation across unseen fleet sizes K without retraining
        required_keys = {
            "Q_t", "Q_tk", "R_mcs_sum", "R_v_sum", "waste_mbps",
            "bler_hist", "x_hist", "alpha_hist", "jains_fi", "p5_quality", "outage_rate", "ms_per_tti"
        }
        for k_cnt in (8, 12, 20, 24):
            ep_k = sim.generate(K=k_cnt, N=52, T=25, seed=100 + k_cnt)
            res = simulation.evaluate_scheduler(ep_k, "Proposed (C1-C5)", self.cfg, ppo_agent=ppo)
            self.assertTrue(required_keys.issubset(res.keys()))
            self.assertEqual(res["Q_tk"].shape, (25, k_cnt))
            self.assertTrue(0.0 < res["jains_fi"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
