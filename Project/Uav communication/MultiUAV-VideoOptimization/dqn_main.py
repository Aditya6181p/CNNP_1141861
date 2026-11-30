"""Train, checkpoint-select, and independently evaluate the DQN scheduler."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from algorithms.dqn_agent import DQNAgent
from algorithms.dqn_evaluation import (
    evaluate_dqn_across_seeds,
    train_dqn,
)
from algorithms.dqn_logger import DQNLogger
from environment import BaseStation, NetworkEnvironment
from environment.dqn_environment import DQNResourceEnvironment


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and independently evaluate the outer-layer DQN RB allocator."
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--num-uavs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[901, 902, 903])
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=[1001, 1002, 1003, 1004, 1005])
    parser.add_argument("--validation-interval", type=int, default=25)
    parser.add_argument("--moving-average-window", type=int, default=25)
    parser.add_argument("--total-rbs", type=int, default=25)
    parser.add_argument("--bandwidth-mhz", type=float, default=5.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--target-update-frequency", type=int, default=100)
    parser.add_argument("--replay-frequency", type=int, default=16)
    parser.add_argument("--pf-averaging-factor", type=float, default=0.1)
    parser.add_argument(
        "--channel-csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "simulation_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
    )
    parser.add_argument(
        "--generate-training-trace",
        action="store_true",
        help="Generate the training trace rather than reading the existing simulation CSV.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Load the selected checkpoint and run only independent-seed evaluation.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "dqn_extended_best_model.pth",
    )
    return parser.parse_args()


def _create_channel_trace(
    seed: int,
    *,
    num_uavs: int,
    steps: int,
    bandwidth_mhz: float,
) -> pd.DataFrame:
    base_station = BaseStation(bandwidth_mhz=bandwidth_mhz)
    environment = NetworkEnvironment(
        num_uavs=num_uavs,
        seed=seed,
        base_station=base_station,
    )
    return environment.run(steps=steps, verbose=False)


def _load_training_trace(args: argparse.Namespace) -> pd.DataFrame:
    if not args.generate_training_trace and args.channel_csv.is_file():
        trace = pd.read_csv(args.channel_csv)
    else:
        trace = _create_channel_trace(
            args.seed,
            num_uavs=args.num_uavs,
            steps=args.steps,
            bandwidth_mhz=args.bandwidth_mhz,
        )
    required_columns = {"uav_id", "time_step"}
    if not required_columns.issubset(trace.columns):
        missing = sorted(required_columns.difference(trace.columns))
        raise ValueError(
            "Training trace is missing required columns: " + ", ".join(missing)
        )
    actual_uavs = trace["uav_id"].nunique()
    actual_steps = trace["time_step"].nunique()
    if args.num_uavs != actual_uavs or args.steps != actual_steps:
        raise ValueError(
            "Training trace dimensions do not match --num-uavs/--steps "
            f"(trace has {actual_uavs} UAVs and {actual_steps} steps)."
        )
    return trace


def _validate_args(args: argparse.Namespace) -> None:
    if min(args.episodes, args.steps, args.num_uavs, args.total_rbs) <= 0:
        raise ValueError("episodes, steps, UAV count, and total RBs must be positive.")
    if args.seed < 0:
        raise ValueError("Training seed must be non-negative.")
    if args.validation_interval <= 0 or args.moving_average_window <= 0:
        raise ValueError("Validation interval and moving-average window must be positive.")
    if args.batch_size <= 0 or args.replay_frequency <= 0:
        raise ValueError("Batch size and replay frequency must be positive.")
    if not 0 < args.pf_averaging_factor <= 1:
        raise ValueError("pf-averaging-factor must be in (0, 1].")
    if not args.validation_seeds or len(args.evaluation_seeds) < 2:
        raise ValueError(
            "Provide at least one validation seed and two or more evaluation seeds."
        )
    if len(set(args.validation_seeds)) != len(args.validation_seeds):
        raise ValueError("Validation seeds must be unique.")
    if len(set(args.evaluation_seeds)) != len(args.evaluation_seeds):
        raise ValueError("Evaluation seeds must be unique.")
    if set(args.validation_seeds) & set(args.evaluation_seeds):
        raise ValueError("Validation and final evaluation seeds must be disjoint.")
    if args.seed in set(args.validation_seeds + args.evaluation_seeds):
        raise ValueError("Training, validation, and evaluation seeds must be distinct.")
    if any(seed < 0 for seed in args.validation_seeds + args.evaluation_seeds):
        raise ValueError("Seeds must be non-negative integers.")


def main() -> int:
    args = parse_args()
    try:
        _validate_args(args)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        training_trace = _load_training_trace(args)
        validation_traces = {
            seed: _create_channel_trace(
                seed,
                num_uavs=args.num_uavs,
                steps=args.steps,
                bandwidth_mhz=args.bandwidth_mhz,
            )
            for seed in args.validation_seeds
        }
        evaluation_traces = {
            seed: _create_channel_trace(
                seed,
                num_uavs=args.num_uavs,
                steps=args.steps,
                bandwidth_mhz=args.bandwidth_mhz,
            )
            for seed in args.evaluation_seeds
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)

        if args.evaluate_only:
            if not args.model_path.is_file():
                raise FileNotFoundError(f"Model checkpoint not found: {args.model_path}")
            state_environment = DQNResourceEnvironment(
                training_trace,
                total_rbs=args.total_rbs,
                bandwidth_mhz=args.bandwidth_mhz,
                seed=args.seed,
            )
            agent = DQNAgent(
                state_dim=state_environment.state_dim,
                action_dim=state_environment.action_dim,
                seed=args.seed,
                learning_rate=args.learning_rate,
                gamma=args.gamma,
                epsilon_start=args.epsilon_start,
                epsilon_end=args.epsilon_end,
                epsilon_decay=args.epsilon_decay,
                batch_size=args.batch_size,
                replay_capacity=args.replay_capacity,
                target_update_frequency=args.target_update_frequency,
                replay_frequency=args.replay_frequency,
            )
            metadata = agent.load(args.model_path)
            state_scales = metadata.get("state_scales", state_environment.state_scales)
            history_path = args.output_dir / "dqn_extended_training_history.csv"
            training_history = (
                pd.read_csv(history_path) if history_path.is_file() else None
            )
            print(f"Loaded evaluation checkpoint: {args.model_path.resolve()}")
        else:
            agent, state_environment, training_history = train_dqn(
                training_trace,
                episodes=args.episodes,
                seed=args.seed,
                learning_rate=args.learning_rate,
                gamma=args.gamma,
                epsilon_start=args.epsilon_start,
                epsilon_end=args.epsilon_end,
                epsilon_decay=args.epsilon_decay,
                batch_size=args.batch_size,
                replay_capacity=args.replay_capacity,
                target_update_frequency=args.target_update_frequency,
                replay_frequency=args.replay_frequency,
                validation_traces=validation_traces,
                validation_interval=args.validation_interval,
                moving_average_window=args.moving_average_window,
                total_rbs=args.total_rbs,
                bandwidth_mhz=args.bandwidth_mhz,
            )
            state_scales = state_environment.state_scales
            model_path = args.output_dir / "dqn_extended_best_model.pth"
            agent.save(
                model_path,
                metadata={
                    "selected_by": "mean greedy reward on held-out validation traces",
                    "best_validation_episode": agent.best_validation_episode,
                    "best_validation_reward": agent.best_validation_reward,
                    "state_scales": list(state_scales),
                    "alpha_values": list(state_environment.alpha_values),
                    "training_seed": args.seed,
                    "validation_seeds": args.validation_seeds,
                },
            )
            training_path = DQNLogger.save_training_history(
                training_history,
                args.output_dir,
            )
            print(
                f"Training complete: {args.episodes} episodes, "
                f"{agent.update_count} optimizer updates, "
                f"{agent.target_update_count} target-network updates."
            )
            print(
                f"Best validation checkpoint: episode "
                f"{agent.best_validation_episode}, mean reward "
                f"{agent.best_validation_reward:.4f}; saved to "
                f"{model_path.resolve()}"
            )
            window = min(args.moving_average_window, args.episodes)
            initial_mean = float(
                training_history["episode_reward"].head(window).mean()
            )
            final_mean = float(
                training_history["episode_reward"].tail(window).mean()
            )
            final_std = float(
                training_history["episode_reward"].tail(window).std(ddof=0)
            )
            print(
                f"Reward diagnostic (first/last {window} episodes): "
                f"{initial_mean:.4f} / {final_mean:.4f}; "
                f"last-window SD {final_std:.4f}. "
                "Use the full moving-average curve to judge convergence."
            )
            print(f"Training history saved to: {training_path.resolve()}")

        evaluation, performance_summary, per_uav_metrics = (
            evaluate_dqn_across_seeds(
                agent,
                evaluation_traces,
                total_rbs=args.total_rbs,
                bandwidth_mhz=args.bandwidth_mhz,
                pf_averaging_factor=args.pf_averaging_factor,
                state_scales=state_scales,
            )
        )
        csv_paths = DQNLogger.save_evaluation(
            evaluation,
            performance_summary,
            per_uav_metrics,
            args.output_dir,
        )
        if training_history is not None:
            plot_paths = DQNLogger.save_plots(
                training_history,
                evaluation,
                performance_summary,
                args.output_dir,
            )
        else:
            plot_paths = [
                DQNLogger.save_comparison_plot(
                    performance_summary,
                    args.output_dir,
                )
            ]

        print(
            f"Independent greedy evaluation completed on "
            f"{len(evaluation_traces)} seeds; all per-step RB constraints passed."
        )
        for key, path in csv_paths.items():
            print(f"{key.capitalize()} CSV saved to: {path.resolve()}")
        for path in plot_paths:
            print(f"Plot saved to: {path.resolve()}")
        print("Mean +/- standard deviation across evaluation seeds:")
        for row in performance_summary.to_dict("records"):
            print(
                f"  {row['algorithm']}: "
                f"throughput {row['mean_system_throughput_mbps_mean']:.3f} "
                f"+/- {row['mean_system_throughput_mbps_std']:.3f} Mbps; "
                f"delivered bitrate "
                f"{row['average_delivered_video_bitrate_mbps_mean']:.3f} "
                f"+/- {row['average_delivered_video_bitrate_mbps_std']:.3f} Mbps; "
                f"quality proxy "
                f"{row['average_bitrate_quality_proxy_mean']:.3f} "
                f"+/- {row['average_bitrate_quality_proxy_std']:.3f}; "
                f"Jain fairness {row['jain_fairness_index_mean']:.3f} "
                f"+/- {row['jain_fairness_index_std']:.3f}"
            )
        return 0
    except (OSError, ValueError, ArithmeticError, RuntimeError) as error:
        print(f"DQN execution failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
