"""Training and evaluation orchestration for the DQN scheduler."""

from dataclasses import dataclass
from copy import deepcopy
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from algorithms.dqn_agent import DQNAgent
from environment.dqn_environment import DQNResourceEnvironment
from resource_allocation.scheduler_comparison import (
    jain_fairness_index,
    run_scheduler_comparison,
)


@dataclass(frozen=True)
class DQNRunOutputs:
    training_history: pd.DataFrame
    evaluation_results: pd.DataFrame
    performance_summary: pd.DataFrame
    per_uav_metrics: pd.DataFrame


def train_dqn(
    channel_results: pd.DataFrame,
    *,
    episodes: int = 500,
    seed: int = 42,
    learning_rate: float = 1e-3,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
    batch_size: int = 64,
    replay_capacity: int = 50_000,
    target_update_frequency: int = 100,
    replay_frequency: int = 16,
    validation_traces: Optional[dict[int, pd.DataFrame]] = None,
    validation_interval: int = 25,
    moving_average_window: int = 25,
    state_scales: Optional[Sequence[float]] = None,
    alpha_values: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    total_rbs: int = 25,
    bandwidth_mhz: float = 5.0,
) -> tuple[DQNAgent, DQNResourceEnvironment, pd.DataFrame]:
    """Train a DQN and return agent, environment, and episode history."""
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    if validation_interval <= 0 or moving_average_window <= 0:
        raise ValueError("validation_interval and moving_average_window must be positive.")

    environment = DQNResourceEnvironment(
        channel_results,
        total_rbs=total_rbs,
        bandwidth_mhz=bandwidth_mhz,
        alpha_values=alpha_values,
        seed=seed,
        state_scales=state_scales,
    )
    agent = DQNAgent(
        state_dim=environment.state_dim,
        action_dim=environment.action_dim,
        seed=seed,
        learning_rate=learning_rate,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        batch_size=batch_size,
        replay_capacity=replay_capacity,
        target_update_frequency=target_update_frequency,
        replay_frequency=replay_frequency,
    )

    training_records = []
    best_validation_reward = float("-inf")
    best_validation_state = None
    best_validation_episode = None
    validation_traces = validation_traces or {}
    for episode in range(1, episodes + 1):
        state = environment.reset()
        episode_reward = 0.0
        episode_losses = []
        episode_throughputs = []
        episode_qualities = []
        episode_fairnesses = []
        updates_before_episode = agent.update_count
        done = False
        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done, info = environment.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.replay()
            if loss is not None:
                episode_losses.append(loss)
            episode_reward += reward
            episode_throughputs.append(info["throughput_mbps"])
            episode_qualities.append(info["quality_proxy"])
            episode_fairnesses.append(info["fairness"])
            state = next_state

        epsilon_before_decay = agent.epsilon
        epsilon_after_decay = agent.decay_epsilon()
        record = {
            "episode": episode,
            "episode_reward": float(episode_reward),
            "average_throughput_mbps": float(np.mean(episode_throughputs)),
            "quality_proxy": float(np.mean(episode_qualities)),
            "fairness_index": float(np.mean(episode_fairnesses)),
            "epsilon": float(epsilon_before_decay),
            "epsilon_after_decay": float(epsilon_after_decay),
            "training_loss": float(
                np.mean(episode_losses) if episode_losses else 0.0
            ),
            "training_updates_this_episode": (
                agent.update_count - updates_before_episode
            ),
            "cumulative_training_updates": agent.update_count,
            "cumulative_target_updates": agent.target_update_count,
            "replay_buffer_size": len(agent.replay_buffer),
            "validation_mean_reward": float("nan"),
            "is_best_validation_checkpoint": False,
        }

        should_validate = bool(validation_traces) and (
            episode % validation_interval == 0 or episode == episodes
        )
        if should_validate:
            validation_rewards = []
            saved_epsilon = agent.epsilon
            for validation_seed, trace in sorted(validation_traces.items()):
                validation_environment = DQNResourceEnvironment(
                    trace,
                    total_rbs=total_rbs,
                    bandwidth_mhz=bandwidth_mhz,
                    alpha_values=alpha_values,
                    seed=validation_seed,
                    state_scales=environment.state_scales,
                )
                state = validation_environment.reset()
                done = False
                total_reward = 0.0
                while not done:
                    action = agent.select_action(state, training=False)
                    state, reward, done, _ = validation_environment.step(action)
                    total_reward += reward
                validation_rewards.append(total_reward)
            agent.epsilon = saved_epsilon
            validation_mean_reward = float(np.mean(validation_rewards))
            record["validation_mean_reward"] = validation_mean_reward
            if validation_mean_reward > best_validation_reward:
                best_validation_reward = validation_mean_reward
                best_validation_state = deepcopy(
                    agent.policy_network.state_dict()
                )
                best_validation_episode = episode
                record["is_best_validation_checkpoint"] = True

        training_records.append(record)

    training_history = pd.DataFrame.from_records(training_records)
    training_history["reward_moving_average"] = training_history[
        "episode_reward"
    ].rolling(moving_average_window, min_periods=1).mean()
    if best_validation_state is not None:
        agent.policy_network.load_state_dict(best_validation_state)
        agent.target_network.load_state_dict(best_validation_state)
    agent.best_validation_reward = best_validation_reward
    agent.best_validation_episode = best_validation_episode
    return agent, environment, training_history


def evaluate_dqn(
    agent: DQNAgent,
    environment: DQNResourceEnvironment,
) -> pd.DataFrame:
    """Evaluate greedily with epsilon fixed to zero."""
    agent.epsilon = 0.0
    state = environment.reset()
    done = False
    while not done:
        action = agent.select_action(state, training=False)
        state, _, done, _ = environment.step(action)
    return environment.episode_results()


def evaluate_dqn_across_seeds(
    agent: DQNAgent,
    channel_traces: dict[int, pd.DataFrame],
    *,
    total_rbs: int = 25,
    bandwidth_mhz: float = 5.0,
    pf_averaging_factor: float = 0.1,
    alpha_values: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    state_scales: Optional[Sequence[float]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare greedy DQN and all baselines on each identical seed trace."""
    if not channel_traces:
        raise ValueError("At least one independent evaluation trace is required.")

    per_seed_records: list[dict[str, object]] = []
    per_uav_records: list[dict[str, object]] = []
    for seed, channel_trace in sorted(channel_traces.items()):
        environment = DQNResourceEnvironment(
            channel_trace,
            total_rbs=total_rbs,
            bandwidth_mhz=bandwidth_mhz,
            alpha_values=alpha_values,
            seed=seed,
            state_scales=state_scales,
        )
        dqn_results = evaluate_dqn(agent, environment)
        validate_allocation_results(dqn_results, total_rbs)
        per_seed_records.append(
            _metric_record("DQN", seed, dqn_results, total_rbs)
        )
        per_uav_records.extend(_per_uav_metric_records("DQN", seed, dqn_results))

        baseline_results = run_scheduler_comparison(
            channel_trace,
            total_rbs=total_rbs,
            bandwidth_mhz=bandwidth_mhz,
            pf_averaging_factor=pf_averaging_factor,
        )
        validate_allocation_results(baseline_results.scheduling_results, total_rbs)
        for algorithm in ("Round Robin", "Best-CQI", "Proportional Fair"):
            algorithm_results = baseline_results.scheduling_results[
                baseline_results.scheduling_results["algorithm"] == algorithm
            ].copy()
            per_seed_records.append(
                _metric_record(algorithm, seed, algorithm_results, total_rbs)
            )
            per_uav_records.extend(
                _per_uav_metric_records(algorithm, seed, algorithm_results)
            )

    evaluation = pd.DataFrame.from_records(per_seed_records)
    metric_columns = [
        "mean_system_throughput_mbps",
        "average_delivered_video_bitrate_mbps",
        "average_bitrate_quality_proxy",
        "jain_fairness_index",
        "average_allocated_rbs_per_uav",
    ]
    summary = evaluation.groupby("algorithm")[metric_columns].agg(["mean", "std"])
    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns.to_flat_index()
    ]
    summary = summary.reset_index()
    return evaluation, summary, pd.DataFrame.from_records(per_uav_records)


def validate_allocation_results(
    results: pd.DataFrame,
    total_rbs: int,
) -> None:
    """Raise when a scheduler emits an invalid per-UAV allocation."""
    if results.empty:
        raise ValueError("Scheduler returned no allocation results.")
    if "allocated_rbs" not in results:
        raise ValueError("Scheduler results are missing allocated_rbs.")
    allocations = results["allocated_rbs"]
    if (allocations < 0).any() or not np.equal(
        allocations.to_numpy(), np.floor(allocations.to_numpy())
    ).all():
        raise ValueError("RB allocations must be non-negative integers.")
    grouping_columns = ["time_step"]
    if "algorithm" in results:
        grouping_columns.insert(0, "algorithm")
    if (
        results.groupby(grouping_columns)["allocated_rbs"]
        .sum()
        .gt(total_rbs)
        .any()
    ):
        raise ValueError("A scheduler exceeded the configured RB pool.")


def _metric_record(
    algorithm: str,
    seed: int,
    results: pd.DataFrame,
    total_rbs: int,
) -> dict[str, object]:
    required_column = "required_video_bitrate_mbps"
    delivered_column = "delivered_video_bitrate_mbps"
    rate_column = "expected_data_rate_mbps"
    if delivered_column not in results:
        results[delivered_column] = np.minimum(
            results[rate_column], results[required_column]
        )
    quality = (
        results[delivered_column]
        / results[required_column].clip(lower=1e-12)
    ).clip(0.0, 1.0)
    per_uav_throughput = results.groupby("uav_id")[rate_column].mean()
    total_rbs_by_step = results.groupby("time_step")["allocated_rbs"].sum()
    return {
        "algorithm": algorithm,
        "seed": int(seed),
        "mean_system_throughput_mbps": float(
            results.groupby("time_step")[rate_column].sum().mean()
        ),
        "average_delivered_video_bitrate_mbps": float(
            results[delivered_column].mean()
        ),
        "average_bitrate_quality_proxy": float(quality.mean()),
        "jain_fairness_index": float(
            jain_fairness_index(per_uav_throughput.tolist())
        ),
        "average_allocated_rbs_per_uav": float(results["allocated_rbs"].mean()),
        "average_rb_utilization_percent": float(
            total_rbs_by_step.mean() / total_rbs * 100.0
        ),
    }


def _per_uav_metric_records(
    algorithm: str,
    seed: int,
    results: pd.DataFrame,
) -> list[dict[str, object]]:
    records = []
    for uav_id, group in results.groupby("uav_id", sort=True):
        required = group["required_video_bitrate_mbps"].clip(lower=1e-12)
        delivered = group["delivered_video_bitrate_mbps"]
        records.append(
            {
                "algorithm": algorithm,
                "seed": int(seed),
                "uav_id": uav_id,
                "average_throughput_mbps": float(
                    group["expected_data_rate_mbps"].mean()
                ),
                "average_allocated_rbs": float(group["allocated_rbs"].mean()),
                "average_delivered_video_bitrate_mbps": float(delivered.mean()),
                "average_bitrate_quality_proxy": float(
                    (delivered / required).clip(0.0, 1.0).mean()
                ),
            }
        )
    return records


def build_dqn_comparison(
    channel_results: pd.DataFrame,
    evaluation_results: pd.DataFrame,
    *,
    total_rbs: int = 25,
    bandwidth_mhz: float = 5.0,
    pf_averaging_factor: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build DQN and traditional-baseline performance tables."""
    baselines = run_scheduler_comparison(
        channel_results,
        total_rbs=total_rbs,
        bandwidth_mhz=bandwidth_mhz,
        pf_averaging_factor=pf_averaging_factor,
    )

    dqn_per_uav = (
        evaluation_results.groupby("uav_id", as_index=False)
        .agg(
            average_throughput_mbps=("expected_data_rate_mbps", "mean"),
            average_allocated_rbs=("allocated_rbs", "mean"),
            average_delivered_video_bitrate_mbps=(
                "delivered_video_bitrate_mbps",
                "mean",
            ),
            average_quality_proxy=("quality_proxy", "mean"),
        )
    )
    dqn_throughput = (
        evaluation_results.groupby("time_step", as_index=False)
        .agg(
            total_system_throughput_mbps=("expected_data_rate_mbps", "sum"),
            total_allocated_rbs=("allocated_rbs", "sum"),
            quality_proxy=("quality_proxy", "mean"),
            total_delivered_video_bitrate_mbps=(
                "delivered_video_bitrate_mbps",
                "sum",
            ),
        )
    )
    dqn_fairness = jain_fairness_index(
        dqn_per_uav["average_throughput_mbps"].tolist()
    )
    dqn_summary = pd.DataFrame.from_records(
        [
            {
                "algorithm": "DQN",
                "uav_count": int(dqn_per_uav["uav_id"].nunique()),
                "time_steps": int(evaluation_results["time_step"].nunique()),
                "mean_system_throughput_mbps": float(
                    dqn_throughput["total_system_throughput_mbps"].mean()
                ),
                "average_uav_throughput_mbps": float(
                    dqn_per_uav["average_throughput_mbps"].mean()
                ),
                "average_allocated_rbs_per_uav": float(
                    dqn_per_uav["average_allocated_rbs"].mean()
                ),
                "average_delivered_video_bitrate_mbps": float(
                    dqn_per_uav["average_delivered_video_bitrate_mbps"].mean()
                ),
                "average_bitrate_quality_proxy": float(
                    dqn_per_uav["average_quality_proxy"].mean()
                ),
                "jain_fairness_index": dqn_fairness,
                "average_rb_utilization_percent": float(
                    100.0
                    * dqn_throughput["total_allocated_rbs"].mean()
                    / total_rbs
                ),
            }
        ]
    )

    baseline_summary = baselines.performance_summary.rename(
        columns={
            "average_uav_throughput_mbps": "average_uav_throughput_mbps",
            "average_delivered_video_bitrate_mbps": (
                "average_delivered_video_bitrate_mbps"
            ),
        }
    )
    if "average_delivered_video_bitrate_mbps" not in baseline_summary:
        raise ValueError("Baseline summary is missing delivered bitrate metrics.")
    baseline_quality = baselines.scheduling_results.assign(
        bitrate_quality_proxy=(
            baselines.scheduling_results["delivered_video_bitrate_mbps"]
            / baselines.scheduling_results[
                "required_video_bitrate_mbps"
            ].clip(lower=1e-12)
        ).clip(0.0, 1.0)
    ).groupby("algorithm", as_index=False)["bitrate_quality_proxy"].mean()
    baseline_quality = baseline_quality.rename(
        columns={"bitrate_quality_proxy": "average_bitrate_quality_proxy"}
    )
    baseline_summary = baseline_summary.drop(
        columns=["average_bitrate_quality_proxy"],
        errors="ignore",
    ).merge(baseline_quality, on="algorithm", how="left")

    summary_columns = [
        "algorithm",
        "uav_count",
        "time_steps",
        "mean_system_throughput_mbps",
        "average_uav_throughput_mbps",
        "average_allocated_rbs_per_uav",
        "average_delivered_video_bitrate_mbps",
        "average_bitrate_quality_proxy",
        "jain_fairness_index",
        "average_rb_utilization_percent",
    ]
    baseline_summary = baseline_summary[summary_columns]
    performance_summary = pd.concat(
        [dqn_summary[summary_columns], baseline_summary],
        ignore_index=True,
    )
    return performance_summary, dqn_per_uav, dqn_throughput
