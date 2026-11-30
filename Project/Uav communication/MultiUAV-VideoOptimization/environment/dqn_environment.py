"""Gym-independent DQN scheduling environment using existing channel results."""

import math
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from algorithms.dqn_scheduler import DQNPriorityAllocator
from resource_allocation.data_rate import DataRateCalculator
from resource_allocation.scheduler_comparison import jain_fairness_index
from resource_allocation.strategy import UAVAllocationRequest


class DQNResourceEnvironment:
    """One episode is one complete pass over the supplied channel trace.

    State order for N UAVs: for each UAV, CQI, SINR, achievable rate,
    historical average throughput, previous RB allocation, required bitrate,
    recent delivered bitrate, and previous quality proxy. This is 8*N values.
    """

    REQUIRED_COLUMNS = (
        "time_step",
        "uav_id",
        "cqi",
        "sinr_db",
        "available_transmission_rate_mbps",
        "required_video_bitrate_mbps",
    )

    def __init__(
        self,
        channel_results: pd.DataFrame,
        *,
        total_rbs: int = 25,
        bandwidth_mhz: float = 5.0,
        alpha_values: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
        reward_quality_weight: float = 1.0,
        reward_demand_weight: float = 0.25,
        reward_fairness_weight: float = 0.25,
        seed: int = 42,
        state_scales: Optional[Sequence[float]] = None,
    ) -> None:
        if not isinstance(channel_results, pd.DataFrame):
            raise ValueError("channel_results must be a Pandas DataFrame.")
        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in channel_results
        ]
        if missing:
            raise ValueError(
                "DQN environment missing channel columns: " + ", ".join(missing)
            )
        if channel_results.empty:
            raise ValueError("channel_results must contain at least one row.")
        channel_results = channel_results.copy()
        if channel_results[["time_step", "uav_id"]].isna().any().any():
            raise ValueError("Channel time steps and UAV IDs cannot be missing.")
        numeric_columns = (
            "time_step",
            "cqi",
            "sinr_db",
            "available_transmission_rate_mbps",
            "required_video_bitrate_mbps",
        )
        for column in numeric_columns:
            values = pd.to_numeric(channel_results[column], errors="coerce")
            if values.isna().any() or not np.isfinite(values.to_numpy()).all():
                raise ValueError(f"Channel column {column} must contain finite values.")
            channel_results[column] = values
        if (
            (channel_results["cqi"] < 1).any()
            or (channel_results["cqi"] > 15).any()
            or not np.equal(
                channel_results["cqi"].to_numpy(),
                np.floor(channel_results["cqi"].to_numpy()),
            ).all()
            or (channel_results["available_transmission_rate_mbps"] < 0).any()
            or (channel_results["required_video_bitrate_mbps"] <= 0).any()
        ):
            raise ValueError("Channel CQI, rate, or bitrate demand is out of range.")
        if channel_results.duplicated(["time_step", "uav_id"]).any():
            raise ValueError("Channel trace must contain one row per UAV per step.")
        expected_uav_ids = set(channel_results["uav_id"].unique())
        if any(
            set(group["uav_id"].unique()) != expected_uav_ids
            for _, group in channel_results.groupby("time_step")
        ):
            raise ValueError("Every time step must contain the same UAV set.")
        if total_rbs <= 0:
            raise ValueError("total_rbs must be positive.")
        for weight in (
            reward_quality_weight,
            reward_demand_weight,
            reward_fairness_weight,
        ):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Reward weights must be finite and non-negative.")

        self.channel_results = channel_results.sort_values(
            ["time_step", "uav_id"], ignore_index=True
        )
        self.total_rbs = int(total_rbs)
        self.bandwidth_mhz = float(bandwidth_mhz)
        self.alpha_values = tuple(alpha_values)
        self.reward_quality_weight = reward_quality_weight
        self.reward_demand_weight = reward_demand_weight
        self.reward_fairness_weight = reward_fairness_weight
        self.seed = int(seed)
        self.num_uavs = int(
            self.channel_results.groupby("time_step")["uav_id"].nunique().max()
        )
        self.state_dim = self.num_uavs * 8
        self.action_dim = len(alpha_values)
        self.rate_calculator = DataRateCalculator(
            total_rbs=self.total_rbs,
            bandwidth_mhz=self.bandwidth_mhz,
        )
        self.allocator = DQNPriorityAllocator(
            alpha_values=self.alpha_values,
            total_rbs=self.total_rbs,
        )
        self._groups_by_step = {
            time_step: group.sort_values("uav_id").reset_index(drop=True)
            for time_step, group in self.channel_results.groupby("time_step")
        }
        self._steps = list(self._groups_by_step)
        self._step_index = 0
        self._history: dict[str, float] = {}
        self._cumulative_throughput: dict[str, float] = {}
        self._history_counts: dict[str, int] = {}
        self._recent_delivered: dict[str, float] = {}
        self._previous_quality: dict[str, float] = {}
        self._episode_rows: list[dict[str, object]] = []

        if state_scales is None:
            rate_scale = max(
                float(self.channel_results[
                    "available_transmission_rate_mbps"
                ].max()),
                self.bandwidth_mhz * 4.0,
                1e-12,
            )
            required_scale = max(
                float(self.channel_results[
                    "required_video_bitrate_mbps"
                ].max()),
                1e-12,
            )
            state_scales = (
                15.0,
                1.0,
                rate_scale,
                rate_scale,
                float(self.total_rbs),
                required_scale,
                required_scale,
                1.0,
            )
        self.state_scales = tuple(float(scale) for scale in state_scales)
        if len(self.state_scales) != 8 or any(
            not math.isfinite(scale) or scale <= 0 for scale in self.state_scales
        ):
            raise ValueError("state_scales must contain 8 finite positive values.")

    def reset(self) -> np.ndarray:
        """Reset episode state and all per-UAV history."""
        self._step_index = 0
        self._history.clear()
        self._cumulative_throughput.clear()
        self._history_counts.clear()
        self._recent_delivered.clear()
        self._previous_quality.clear()
        self._episode_rows.clear()
        self.allocator.reset()
        return self._state_for_current_step()

    def _state_for_current_step(self) -> np.ndarray:
        time_step = self._steps[self._step_index]
        group = self._groups_by_step[time_step]
        previous_allocations = self.allocator.previous_allocations()
        state: list[float] = []
        for row in group.to_dict("records"):
            uav_id = row["uav_id"]
            cqi = float(row["cqi"])
            sinr = float(row["sinr_db"])
            available_rate = float(row["available_transmission_rate_mbps"])
            required = float(row["required_video_bitrate_mbps"])
            historical = self._history.get(uav_id, 0.0)
            previous_rb = float(previous_allocations.get(uav_id, 0))
            recent_delivered = float(self._recent_delivered.get(uav_id, 0.0))
            previous_quality = float(self._previous_quality.get(uav_id, 0.0))
            raw_features = (
                cqi,
                (np.clip(sinr, -30.0, 30.0) + 30.0) / 60.0,
                available_rate,
                historical,
                previous_rb,
                required,
                recent_delivered,
                previous_quality,
            )
            state.extend(
                float(np.clip(value / scale, 0.0, 1.0))
                for value, scale in zip(raw_features, self.state_scales)
            )
        state_array = np.asarray(state, dtype=np.float32)
        if state_array.size != self.state_dim:
            raise ValueError(
                f"State dimension mismatch: got {state_array.size}, "
                f"expected {self.state_dim}"
            )
        return state_array

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, dict[str, object]]:
        if not isinstance(action, int) or not 0 <= action < self.action_dim:
            raise ValueError("DQN action is outside the valid action range.")

        time_step = self._steps[self._step_index]
        group = self._groups_by_step[time_step]
        rows_by_uav = {
            row["uav_id"]: row for row in group.to_dict("records")
        }
        requests = [
            UAVAllocationRequest(
                uav_id=row["uav_id"],
                cqi=row["cqi"],
                available_channel_rate_mbps=row[
                    "available_transmission_rate_mbps"
                ],
                required_video_bitrate_mbps=row[
                    "required_video_bitrate_mbps"
                ],
            )
            for row in rows_by_uav.values()
        ]
        allocations = self.allocator.allocate(
            action,
            requests,
            self.rate_calculator,
        )

        delivered_rates: dict[str, float] = {}
        qualities: dict[str, float] = {}
        unmet_demands: dict[str, float] = {}
        for request in requests:
            achieved_rate = self.rate_calculator.calculate_data_rate_mbps(
                cqi=request.cqi,
                allocated_rbs=allocations[request.uav_id],
                available_channel_rate_mbps=request.available_channel_rate_mbps,
            )
            delivered = min(achieved_rate, request.required_video_bitrate_mbps)
            quality = delivered / max(request.required_video_bitrate_mbps, 1e-12)
            unmet = 1.0 - quality
            delivered_rates[request.uav_id] = delivered
            qualities[request.uav_id] = quality
            unmet_demands[request.uav_id] = unmet

            cumulative = self._cumulative_throughput.get(request.uav_id, 0.0)
            count = self._history_counts.get(request.uav_id, 0)
            count += 1
            cumulative += achieved_rate
            self._cumulative_throughput[request.uav_id] = cumulative
            self._history_counts[request.uav_id] = count
            self._history[request.uav_id] = cumulative / count
            self._recent_delivered[request.uav_id] = delivered
            self._previous_quality[request.uav_id] = quality

            self._episode_rows.append(
                {
                    "time_step": time_step,
                    "uav_id": request.uav_id,
                    "cqi": request.cqi,
                    "sinr_db": float(rows_by_uav[request.uav_id]["sinr_db"]),
                    "available_channel_rate_mbps": (
                        request.available_channel_rate_mbps
                    ),
                    "required_video_bitrate_mbps": (
                        request.required_video_bitrate_mbps
                    ),
                    "allocated_rbs": allocations[request.uav_id],
                    "expected_data_rate_mbps": achieved_rate,
                    "delivered_video_bitrate_mbps": delivered,
                    "quality_proxy": quality,
                    "selected_alpha": self.alpha_values[action],
                }
            )

        quality_score = float(np.mean(list(qualities.values())))
        demand_penalty = float(np.mean(list(unmet_demands.values())))
        fairness = jain_fairness_index(list(delivered_rates.values()))
        quality_component = self.reward_quality_weight * quality_score
        demand_component = -self.reward_demand_weight * demand_penalty
        fairness_component = self.reward_fairness_weight * fairness
        reward = (
            quality_component + demand_component + fairness_component
        )
        if not math.isfinite(reward):
            raise ArithmeticError("DQN reward must be finite.")

        throughput = float(sum(delivered_rates.values()))
        self._step_index += 1
        done = self._step_index >= len(self._steps)
        next_state = (
            np.zeros(self.state_dim, dtype=np.float32)
            if done
            else self._state_for_current_step()
        )
        info = {
            "time_step": time_step,
            "alpha": self.alpha_values[action],
            "throughput_mbps": throughput,
            "quality_proxy": quality_score,
            "demand_penalty": demand_penalty,
            "fairness": fairness,
            "reward_quality_component": quality_component,
            "reward_demand_component": demand_component,
            "reward_fairness_component": fairness_component,
            "allocations": dict(allocations),
        }
        return next_state, float(reward), done, info

    def episode_results(self) -> pd.DataFrame:
        """Return a per-UAV, per-step trace for the latest episode."""
        return pd.DataFrame.from_records(self._episode_rows)
