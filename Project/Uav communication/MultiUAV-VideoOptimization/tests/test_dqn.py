"""Validation tests for the DQN environment, network, agent, and outputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from algorithms.dqn_agent import DQNAgent
from algorithms.dqn_evaluation import (
    build_dqn_comparison,
    evaluate_dqn,
    evaluate_dqn_across_seeds,
    train_dqn,
)
from algorithms.dqn_logger import DQNLogger
from algorithms.dqn_network import DQNNetwork
from algorithms.dqn_scheduler import DQNPriorityAllocator
from environment import NetworkEnvironment
from environment.dqn_environment import DQNResourceEnvironment
from resource_allocation.data_rate import DataRateCalculator
from resource_allocation.strategy import UAVAllocationRequest


class DQNEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.channel_results = NetworkEnvironment(num_uavs=5, seed=41).run(
            steps=12, verbose=False
        )

    def test_state_action_and_reward_are_valid(self) -> None:
        environment = DQNResourceEnvironment(
            self.channel_results,
            total_rbs=25,
            alpha_values=(0.0, 0.25, 0.5, 0.75, 1.0),
        )

        state = environment.reset()
        self.assertEqual(state.shape, (environment.num_uavs * 8,))
        self.assertEqual(state.shape, (environment.state_dim,))
        self.assertTrue(np.isfinite(state).all())
        first_row = (
            self.channel_results.sort_values(["time_step", "uav_id"])
            .iloc[0]
        )
        expected_normalized_sinr = (
            np.clip(first_row["sinr_db"], -30.0, 30.0) + 30.0
        ) / 60.0
        self.assertAlmostEqual(float(state[1]), expected_normalized_sinr)

        state, reward, done, info = environment.step(2)
        self.assertTrue(np.isfinite(reward))
        self.assertGreaterEqual(info["fairness"], 0.0)
        self.assertLessEqual(info["fairness"], 1.0)
        self.assertFalse(done)
        allocations = info["allocations"]
        self.assertTrue(all(isinstance(value, int) for value in allocations.values()))
        self.assertTrue(all(value >= 0 for value in allocations.values()))
        self.assertLessEqual(sum(allocations.values()), 25)
        self.assertFalse(done)

    def test_environment_rejects_nonfinite_channel_measurements(self) -> None:
        invalid_trace = self.channel_results.copy()
        invalid_trace.loc[invalid_trace.index[0], "sinr_db"] = np.nan
        with self.assertRaisesRegex(ValueError, "sinr_db"):
            DQNResourceEnvironment(invalid_trace)

    def test_inner_allocator_caps_pool_and_alpha_actions_are_valid(self) -> None:
        allocator = DQNPriorityAllocator(
            alpha_values=(0.0, 0.25, 0.5, 0.75, 1.0),
            total_rbs=25,
        )
        calculator = DataRateCalculator(total_rbs=25)
        requests = [
            UAVAllocationRequest("UAV-01", 15, 20.0, 4.0),
            UAVAllocationRequest("UAV-02", 1, 0.6, 8.0),
            UAVAllocationRequest("UAV-03", 10, 8.0, 5.0),
        ]

        for action in range(allocator.action_count):
            allocations = allocator.allocate(action, requests, calculator)
            self.assertEqual(sum(allocations.values()), 25)
            self.assertTrue(all(value >= 0 for value in allocations.values()))
            allocator.reset()

        with self.assertRaises(ValueError):
            allocator.allocate(-1, requests, calculator)


class DQNNetworkTests(unittest.TestCase):
    def test_network_shape_target_and_save_load(self) -> None:
        network = DQNNetwork(state_dim=40, action_dim=5)
        output = network(torch.zeros((2, 40)))
        self.assertEqual(output.shape, (2, 5))

        agent = DQNAgent(
            state_dim=40,
            action_dim=5,
            seed=7,
            batch_size=8,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "dqn_model.pth"
            agent.save(model_path, metadata={"selected_episode": 2})
            loaded = DQNAgent(
                state_dim=40,
                action_dim=5,
                seed=7,
                batch_size=8,
            )
            metadata = loaded.load(model_path)
            state = np.zeros(40, dtype=np.float32)
            action = loaded.select_action(state, training=False)
            self.assertTrue(0 <= action < 5)
            self.assertEqual(metadata["selected_episode"], 2)

    def test_replay_buffer_samples_after_capacity(self) -> None:
        agent = DQNAgent(
            state_dim=40,
            action_dim=5,
            seed=11,
            batch_size=4,
        )
        for index in range(10):
            agent.remember(
                np.zeros(40, dtype=np.float32),
                index % 5,
                float(index),
                np.ones(40, dtype=np.float32),
                index == 9,
            )
        loss = agent.replay()
        self.assertIsInstance(loss, float)
        self.assertTrue(np.isfinite(loss))


class DQNTrainingTests(unittest.TestCase):
    def test_training_evaluation_and_comparison_complete_reproducibly(self) -> None:
        channel_results = NetworkEnvironment(num_uavs=5, seed=53).run(
            steps=8, verbose=False
        )
        agent_a, environment_a, history_a = train_dqn(
            channel_results,
            episodes=2,
            seed=123,
            batch_size=16,
            replay_capacity=500,
            target_update_frequency=20,
        )
        evaluation_a = evaluate_dqn(agent_a, environment_a)
        summary_a, per_uav_a, _ = build_dqn_comparison(
            channel_results,
            evaluation_a,
        )

        agent_b, environment_b, history_b = train_dqn(
            channel_results,
            episodes=2,
            seed=123,
            batch_size=16,
            replay_capacity=500,
            target_update_frequency=20,
        )
        evaluation_b = evaluate_dqn(agent_b, environment_b)
        summary_b, per_uav_b, _ = build_dqn_comparison(
            channel_results,
            evaluation_b,
        )

        pd.testing.assert_frame_equal(history_a, history_b)
        pd.testing.assert_frame_equal(evaluation_a, evaluation_b)
        pd.testing.assert_frame_equal(per_uav_a, per_uav_b)
        pd.testing.assert_frame_equal(summary_a, summary_b)
        self.assertEqual(len(history_a), 2)
        self.assertTrue(history_a["episode_reward"].map(np.isfinite).all())
        self.assertEqual(
            len(evaluation_a),
            channel_results["time_step"].nunique()
            * channel_results["uav_id"].nunique(),
        )
        self.assertTrue(
            summary_a["jain_fairness_index"].between(0.0, 1.0).all()
        )
        self.assertTrue(
            evaluation_a["allocated_rbs"].ge(0).all()
        )
        self.assertTrue(
            evaluation_a.groupby("time_step")["allocated_rbs"].sum().le(25).all()
        )

    def test_logger_saves_required_dqn_outputs(self) -> None:
        channel_results = NetworkEnvironment(num_uavs=5, seed=61).run(
            steps=6, verbose=False
        )
        agent, environment, history = train_dqn(
            channel_results,
            episodes=1,
            seed=9,
            batch_size=8,
        )
        evaluation, summary, per_uav = evaluate_dqn_across_seeds(
            agent,
            {
                seed: NetworkEnvironment(num_uavs=5, seed=seed).run(
                    steps=6, verbose=False
                )
                for seed in (62, 63)
            },
            state_scales=environment.state_scales,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            training_path = DQNLogger.save_training_history(
                history, output_dir
            )
            csv_paths = DQNLogger.save_evaluation(
                evaluation,
                summary,
                per_uav,
                output_dir,
            )
            plot_paths = DQNLogger.save_plots(
                history,
                evaluation,
                summary,
                output_dir,
            )

            self.assertTrue(training_path.is_file())
            self.assertEqual(len(csv_paths), 3)
            self.assertEqual(len(plot_paths), 4)
            self.assertTrue(all(path.is_file() for path in csv_paths.values()))
            self.assertTrue(all(path.is_file() for path in plot_paths))
            self.assertEqual(
                training_path.name,
                "dqn_extended_training_history.csv",
            )
            self.assertEqual(
                {path.name for path in plot_paths},
                {
                    "dqn_reward_convergence.png",
                    "dqn_extended_loss.png",
                    "dqn_extended_epsilon.png",
                    "dqn_extended_comparison.png",
                },
            )

    def test_validation_selection_training_updates_and_multi_seed_metrics(self) -> None:
        training_trace = NetworkEnvironment(num_uavs=3, seed=72).run(
            steps=10, verbose=False
        )
        validation_trace = NetworkEnvironment(num_uavs=3, seed=73).run(
            steps=10, verbose=False
        )
        agent, training_environment, history = train_dqn(
            training_trace,
            episodes=3,
            seed=72,
            batch_size=8,
            replay_frequency=1,
            target_update_frequency=2,
            validation_traces={73: validation_trace},
            validation_interval=1,
        )
        self.assertGreater(agent.update_count, 0)
        self.assertGreater(agent.target_update_count, 0)
        self.assertEqual(
            history["training_updates_this_episode"].sum(),
            agent.update_count,
        )
        self.assertTrue(
            np.allclose(
                history["epsilon_after_decay"].iloc[:-1],
                history["epsilon"].iloc[1:],
            )
        )
        self.assertEqual(int(history["is_best_validation_checkpoint"].sum()), 1)
        self.assertIsNotNone(agent.best_validation_episode)
        self.assertTrue(history["reward_moving_average"].map(np.isfinite).all())

        evaluation_traces = {
            seed: NetworkEnvironment(num_uavs=3, seed=seed).run(
                steps=10, verbose=False
            )
            for seed in (81, 82)
        }
        per_seed, summary, per_uav = evaluate_dqn_across_seeds(
            agent,
            evaluation_traces,
            state_scales=training_environment.state_scales,
        )
        repeated_per_seed, repeated_summary, repeated_per_uav = (
            evaluate_dqn_across_seeds(
                agent,
                evaluation_traces,
                state_scales=training_environment.state_scales,
            )
        )
        self.assertEqual(set(per_seed["algorithm"]), {
            "DQN",
            "Round Robin",
            "Best-CQI",
            "Proportional Fair",
        })
        self.assertEqual(len(per_seed), 8)
        self.assertTrue(per_seed["mean_system_throughput_mbps"].map(np.isfinite).all())
        self.assertTrue(summary["jain_fairness_index_mean"].between(0.0, 1.0).all())
        self.assertFalse(per_uav.empty)
        pd.testing.assert_frame_equal(per_seed, repeated_per_seed)
        pd.testing.assert_frame_equal(summary, repeated_summary)
        pd.testing.assert_frame_equal(per_uav, repeated_per_uav)


if __name__ == "__main__":
    unittest.main()
