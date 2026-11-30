"""Capacity- and complexity-aware profile and bitrate decisions."""

from dataclasses import dataclass
import math
from typing import Optional, Sequence

from .encoding_profiles import EncodingProfile, validate_profiles


@dataclass(frozen=True)
class EncodingDecision:
    """Controller output for one video interval."""

    profile: Optional[EncodingProfile]
    target_bitrate_bps: Optional[int]
    target_bitrate_mbps: Optional[float]
    output_width: Optional[int]
    output_height: Optional[int]
    output_frame_rate_fps: Optional[float]
    network_capacity_mbps: float
    safety_adjusted_capacity_mbps: float
    profile_changed: bool
    bitrate_changed: bool
    reason: str


@dataclass
class _UavControlState:
    profile_name: str
    target_bitrate_bps: int
    last_profile_change_seconds: float
    last_bitrate_change_seconds: float


class AdaptiveBitrateController:
    """Select an encoding tier under a conservative per-interval rate budget.

    Capacity is reduced by the configured safety margin. Motion class and
    scene-complexity score raise the nominal bitrate demand, but the result is
    always capped by both the adjusted capacity and the UAV's required bitrate.
    Profile upgrades and non-urgent bitrate changes observe a minimum interval;
    capacity-driven downshifts are immediate.
    """

    MOTION_SEVERITY = {"low": 0.0, "medium": 0.5, "high": 1.0}

    def __init__(
        self,
        profiles: Sequence[EncodingProfile],
        *,
        safety_margin: float = 0.15,
        minimum_switch_interval_seconds: float = 6.0,
        motion_bitrate_gain: float = 0.30,
        complexity_bitrate_gain: float = 0.35,
    ) -> None:
        self.profiles = validate_profiles(profiles)
        if (
            not math.isfinite(safety_margin)
            or not 0.0 <= safety_margin < 1.0
        ):
            raise ValueError("safety_margin must be in [0, 1).")
        if (
            not math.isfinite(minimum_switch_interval_seconds)
            or minimum_switch_interval_seconds < 0
        ):
            raise ValueError(
                "minimum_switch_interval_seconds must be finite and non-negative."
            )
        if (
            not math.isfinite(motion_bitrate_gain)
            or motion_bitrate_gain < 0
            or not math.isfinite(complexity_bitrate_gain)
            or complexity_bitrate_gain < 0
        ):
            raise ValueError("Complexity bitrate gains must be finite and non-negative.")
        self.safety_margin = float(safety_margin)
        self.minimum_switch_interval_seconds = float(
            minimum_switch_interval_seconds
        )
        self.motion_bitrate_gain = float(motion_bitrate_gain)
        self.complexity_bitrate_gain = float(complexity_bitrate_gain)
        self._states: dict[str, _UavControlState] = {}

    def reset(self) -> None:
        self._states.clear()

    def select(
        self,
        *,
        uav_id: str,
        time_seconds: float,
        network_capacity_mbps: float,
        required_video_bitrate_mbps: float,
        motion_classification: str,
        scene_complexity_score: float,
        source_width: int,
        source_height: int,
        source_frame_rate_fps: float,
    ) -> EncodingDecision:
        self._validate_measurements(
            uav_id=uav_id,
            time_seconds=time_seconds,
            network_capacity_mbps=network_capacity_mbps,
            required_video_bitrate_mbps=required_video_bitrate_mbps,
            scene_complexity_score=scene_complexity_score,
            source_width=source_width,
            source_height=source_height,
            source_frame_rate_fps=source_frame_rate_fps,
        )
        effective_capacity = network_capacity_mbps * (1.0 - self.safety_margin)
        rate_budget = min(effective_capacity, required_video_bitrate_mbps)
        eligible_profiles = [
            profile
            for profile in self.profiles
            if effective_capacity >= profile.minimum_capacity_mbps
            and rate_budget >= profile.minimum_video_bitrate_mbps
        ]
        if not eligible_profiles:
            reason = (
                "network_capacity_below_minimum_profile"
                if effective_capacity < self.profiles[0].minimum_capacity_mbps
                else "required_bitrate_below_minimum_profile"
            )
            self._states.pop(uav_id, None)
            return EncodingDecision(
                profile=None,
                target_bitrate_bps=None,
                target_bitrate_mbps=None,
                output_width=None,
                output_height=None,
                output_frame_rate_fps=None,
                network_capacity_mbps=network_capacity_mbps,
                safety_adjusted_capacity_mbps=effective_capacity,
                profile_changed=False,
                bitrate_changed=False,
                reason=reason,
            )

        candidate = eligible_profiles[-1]
        previous = self._states.get(uav_id)
        profile = candidate
        reason = "capacity_profile_selected"
        profile_changed = previous is not None and (
            previous.profile_name != candidate.name
        )
        if previous is not None and profile_changed:
            previous_profile = self._profile_by_name(previous.profile_name)
            previous_is_eligible = previous_profile in eligible_profiles
            is_upgrade = (
                self._profile_index(candidate) > self._profile_index(previous_profile)
            )
            time_since_change = (
                time_seconds - previous.last_profile_change_seconds
            )
            if (
                is_upgrade
                and previous_is_eligible
                and time_since_change < self.minimum_switch_interval_seconds
            ):
                profile = previous_profile
                profile_changed = False
                reason = "profile_upgrade_held_by_hysteresis"
            elif not is_upgrade:
                reason = "capacity_downshift"

        motion_class = motion_classification.strip().lower()
        motion_severity = self.MOTION_SEVERITY.get(motion_class)
        if motion_severity is None:
            raise ValueError(
                "motion_classification must be low, medium, or high."
            )
        complexity_factor = (
            1.0 + self.complexity_bitrate_gain * scene_complexity_score
        )
        motion_factor = 1.0 + self.motion_bitrate_gain * motion_severity
        content_target_mbps = (
            profile.nominal_bitrate_mbps * motion_factor * complexity_factor
        )
        desired_mbps = min(
            content_target_mbps,
            effective_capacity,
            required_video_bitrate_mbps,
        )
        target_bitrate_bps = int(math.floor(desired_mbps * 1_000_000.0))

        bitrate_changed = previous is None or (
            previous.target_bitrate_bps != target_bitrate_bps
        )
        if previous is not None:
            same_profile = profile.name == previous.profile_name
            within_switch_interval = (
                time_seconds - previous.last_bitrate_change_seconds
                < self.minimum_switch_interval_seconds
            )
            if (
                same_profile
                and within_switch_interval
                and previous.target_bitrate_bps <= int(
                    math.floor(
                        min(effective_capacity, required_video_bitrate_mbps)
                        * 1_000_000.0
                    )
                )
            ):
                target_bitrate_bps = previous.target_bitrate_bps
                bitrate_changed = False
            else:
                bitrate_changed = (
                    previous.target_bitrate_bps != target_bitrate_bps
                )

        if target_bitrate_bps <= 0:
            raise ArithmeticError("Selected encoding bitrate must be positive.")
        target_bitrate_mbps = target_bitrate_bps / 1_000_000.0
        if target_bitrate_mbps > effective_capacity + 1e-12:
            raise ArithmeticError(
                "Selected target bitrate exceeds the safety-adjusted capacity."
            )

        output_width, output_height = profile.output_dimensions(
            source_width,
            source_height,
        )
        output_fps = profile.output_frame_rate(source_frame_rate_fps)
        if previous is None:
            last_profile_change = time_seconds
            last_bitrate_change = time_seconds
            profile_changed = True
            bitrate_changed = True
        else:
            last_profile_change = (
                time_seconds if profile_changed else previous.last_profile_change_seconds
            )
            last_bitrate_change = (
                time_seconds if bitrate_changed else previous.last_bitrate_change_seconds
            )
        self._states[uav_id] = _UavControlState(
            profile_name=profile.name,
            target_bitrate_bps=target_bitrate_bps,
            last_profile_change_seconds=last_profile_change,
            last_bitrate_change_seconds=last_bitrate_change,
        )
        return EncodingDecision(
            profile=profile,
            target_bitrate_bps=target_bitrate_bps,
            target_bitrate_mbps=target_bitrate_mbps,
            output_width=output_width,
            output_height=output_height,
            output_frame_rate_fps=output_fps,
            network_capacity_mbps=network_capacity_mbps,
            safety_adjusted_capacity_mbps=effective_capacity,
            profile_changed=profile_changed,
            bitrate_changed=bitrate_changed,
            reason=reason,
        )

    def _profile_by_name(self, name: str) -> EncodingProfile:
        for profile in self.profiles:
            if profile.name == name:
                return profile
        raise ValueError(f"Unknown profile in controller history: {name}")

    def _profile_index(self, profile: EncodingProfile) -> int:
        return self.profiles.index(profile)

    @staticmethod
    def _validate_measurements(
        *,
        uav_id: str,
        time_seconds: float,
        network_capacity_mbps: float,
        required_video_bitrate_mbps: float,
        scene_complexity_score: float,
        source_width: int,
        source_height: int,
        source_frame_rate_fps: float,
    ) -> None:
        if not uav_id.strip():
            raise ValueError("uav_id must not be empty.")
        for name, value in (
            ("time_seconds", time_seconds),
            ("network_capacity_mbps", network_capacity_mbps),
            ("required_video_bitrate_mbps", required_video_bitrate_mbps),
            ("scene_complexity_score", scene_complexity_score),
            ("source_frame_rate_fps", source_frame_rate_fps),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if (
            time_seconds < 0
            or network_capacity_mbps < 0
            or required_video_bitrate_mbps < 0
            or not 0.0 <= scene_complexity_score <= 1.0
        ):
            raise ValueError("Encoding input measurements are out of range.")
        if (
            source_width <= 0
            or source_height <= 0
            or source_frame_rate_fps <= 0
        ):
            raise ValueError("Source dimensions and frame rate must be positive.")
