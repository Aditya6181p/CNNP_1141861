"""UAV model used by the network simulation."""

from dataclasses import dataclass, field
import math
from typing import Optional


@dataclass
class UAV:
    """A surveillance UAV and its latest estimated link state."""

    uav_id: str
    position_m: tuple[float, float, float]
    required_video_bitrate_mbps: float
    distance_m: float = field(default=0.0, init=False)
    cqi: int = field(default=0, init=False)
    sinr_db: float = field(default=float("-inf"), init=False)
    path_loss_db: float = field(default=0.0, init=False)
    shadowing_db: float = field(default=0.0, init=False)
    small_scale_fading_db: float = field(default=0.0, init=False)
    received_signal_power_dbm: float = field(default=float("-inf"), init=False)
    noise_power_dbm: float = field(default=float("-inf"), init=False)
    interference_power_dbm: Optional[float] = field(default=None, init=False)
    available_transmission_rate_mbps: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if not self.uav_id.strip():
            raise ValueError("uav_id must not be empty.")
        if len(self.position_m) != 3 or not all(
            math.isfinite(value) for value in self.position_m
        ):
            raise ValueError("position_m must contain three finite coordinates.")
        if (
            not math.isfinite(self.required_video_bitrate_mbps)
            or self.required_video_bitrate_mbps <= 0
        ):
            raise ValueError("required_video_bitrate_mbps must be finite and positive.")

    def update_link_state(
        self,
        *,
        distance_m: float,
        sinr_db: float,
        cqi: int,
        available_transmission_rate_mbps: float,
        path_loss_db: float = 0.0,
        shadowing_db: float = 0.0,
        small_scale_fading_db: float = 0.0,
        received_signal_power_dbm: float = 0.0,
        noise_power_dbm: float = 0.0,
        interference_power_dbm: Optional[float] = None,
    ) -> None:
        """Store the latest channel and estimated-rate measurements."""
        if not math.isfinite(distance_m) or distance_m <= 0:
            raise ValueError("distance_m must be finite and positive.")
        if not math.isfinite(sinr_db):
            raise ValueError("sinr_db must be finite.")
        if not 1 <= cqi <= 15:
            raise ValueError("cqi must be between 1 and 15.")
        for name, value in (
            ("path_loss_db", path_loss_db),
            ("shadowing_db", shadowing_db),
            ("small_scale_fading_db", small_scale_fading_db),
            ("received_signal_power_dbm", received_signal_power_dbm),
            ("noise_power_dbm", noise_power_dbm),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if interference_power_dbm is not None and not math.isfinite(
            interference_power_dbm
        ):
            raise ValueError("interference_power_dbm must be finite when provided.")
        if (
            not math.isfinite(available_transmission_rate_mbps)
            or available_transmission_rate_mbps < 0
        ):
            raise ValueError(
                "available_transmission_rate_mbps must be finite and non-negative."
            )

        self.distance_m = distance_m
        self.sinr_db = sinr_db
        self.cqi = cqi
        self.path_loss_db = path_loss_db
        self.shadowing_db = shadowing_db
        self.small_scale_fading_db = small_scale_fading_db
        self.received_signal_power_dbm = received_signal_power_dbm
        self.noise_power_dbm = noise_power_dbm
        self.interference_power_dbm = interference_power_dbm
        self.available_transmission_rate_mbps = available_transmission_rate_mbps
