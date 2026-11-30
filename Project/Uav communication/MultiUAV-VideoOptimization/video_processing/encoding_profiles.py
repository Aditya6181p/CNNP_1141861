"""Configurable target profiles for network-aware video encoding."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional, Sequence, Union


@dataclass(frozen=True)
class EncodingProfile:
    """Resolution, frame-rate, and bitrate targets for one capacity tier."""

    name: str
    max_width: int
    max_height: int
    frame_rate_fps: float
    nominal_bitrate_mbps: float
    minimum_capacity_mbps: float
    minimum_video_bitrate_mbps: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Encoding profile name must not be empty.")
        if (
            self.max_width < 2
            or self.max_height < 2
            or self.max_width % 2
            or self.max_height % 2
        ):
            raise ValueError("Profile width and height must be positive even integers.")
        for field_name in (
            "frame_rate_fps",
            "nominal_bitrate_mbps",
            "minimum_capacity_mbps",
            "minimum_video_bitrate_mbps",
        ):
            value = getattr(self, field_name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be finite and positive.")
        if self.nominal_bitrate_mbps < self.minimum_video_bitrate_mbps:
            raise ValueError(
                "A profile's nominal bitrate must not be below its minimum bitrate."
            )

    def output_dimensions(
        self,
        source_width: int,
        source_height: int,
    ) -> tuple[int, int]:
        """Fit within the profile bounds while preserving source aspect ratio."""
        if source_width <= 0 or source_height <= 0:
            raise ValueError("Source dimensions must be positive.")
        scale = min(
            1.0,
            self.max_width / source_width,
            self.max_height / source_height,
        )
        width = max(2, int(source_width * scale) // 2 * 2)
        height = max(2, int(source_height * scale) // 2 * 2)
        return min(width, self.max_width), min(height, self.max_height)

    def output_frame_rate(self, source_frame_rate_fps: float) -> float:
        """Avoid up-converting a source to a higher frame rate."""
        if not math.isfinite(source_frame_rate_fps) or source_frame_rate_fps <= 0:
            raise ValueError("Source frame rate must be finite and positive.")
        return min(self.frame_rate_fps, source_frame_rate_fps)


DEFAULT_PROFILES = (
    EncodingProfile(
        name="low",
        max_width=854,
        max_height=480,
        frame_rate_fps=24.0,
        nominal_bitrate_mbps=0.65,
        minimum_capacity_mbps=0.30,
        minimum_video_bitrate_mbps=0.25,
    ),
    EncodingProfile(
        name="medium",
        max_width=1280,
        max_height=720,
        frame_rate_fps=30.0,
        nominal_bitrate_mbps=1.80,
        minimum_capacity_mbps=1.60,
        minimum_video_bitrate_mbps=0.70,
    ),
    EncodingProfile(
        name="high",
        max_width=1920,
        max_height=1080,
        frame_rate_fps=30.0,
        nominal_bitrate_mbps=4.00,
        minimum_capacity_mbps=4.00,
        minimum_video_bitrate_mbps=1.50,
    ),
)


def validate_profiles(
    profiles: Sequence[EncodingProfile],
) -> tuple[EncodingProfile, ...]:
    """Validate an ordered low-to-high profile set."""
    if not profiles:
        raise ValueError("At least one encoding profile is required.")
    ordered = tuple(sorted(profiles, key=lambda profile: profile.minimum_capacity_mbps))
    names = [profile.name for profile in ordered]
    if len(set(names)) != len(names):
        raise ValueError("Encoding profile names must be unique.")
    for previous, current in zip(ordered, ordered[1:]):
        if (
            current.minimum_capacity_mbps <= previous.minimum_capacity_mbps
            or current.nominal_bitrate_mbps < previous.nominal_bitrate_mbps
            or current.max_width < previous.max_width
            or current.max_height < previous.max_height
        ):
            raise ValueError(
                "Profiles must increase in capacity and not decrease in target quality."
            )
    return ordered


def load_encoding_profiles(
    profiles_path: Optional[Union[str, Path]] = None,
) -> tuple[EncodingProfile, ...]:
    """Load profiles from JSON or return the documented built-in defaults.

    The JSON root is a list of objects with the same field names as
    ``EncodingProfile``.
    """
    if profiles_path is None:
        return validate_profiles(DEFAULT_PROFILES)
    path = Path(profiles_path).expanduser()
    try:
        with path.open("r", encoding="utf-8") as profile_file:
            records = json.load(profile_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read profile configuration {path}: {error}") from error
    if not isinstance(records, list):
        raise ValueError("Profile JSON must contain a list of profile objects.")
    try:
        profiles = tuple(EncodingProfile(**record) for record in records)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid encoding profile configuration: {error}") from error
    return validate_profiles(profiles)
