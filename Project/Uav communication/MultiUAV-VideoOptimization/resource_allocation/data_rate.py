"""Estimate per-UAV data rates from CQI, bandwidth, and allocated RB count."""

import math
from numbers import Integral

from environment import BaseStation


class DataRateCalculator:
    """Calculate expected rate with a linear, equal-bandwidth RB assumption.

    The existing channel model's available transmission rate is treated as the
    achievable rate if a UAV used the full configured system bandwidth. Each
    RB is assumed to carry an equal share of that bandwidth, with unchanged
    CQI/spectral efficiency across the allocated RBs. Protocol overhead,
    scheduling gaps, and inter-UAV interference are not modeled.
    """

    def __init__(self, total_rbs: int = 25, bandwidth_mhz: float = 5.0) -> None:
        if (
            not isinstance(total_rbs, Integral)
            or isinstance(total_rbs, bool)
            or total_rbs <= 0
        ):
            raise ValueError("total_rbs must be a positive integer.")
        if not math.isfinite(bandwidth_mhz) or bandwidth_mhz <= 0:
            raise ValueError("bandwidth_mhz must be finite and positive.")
        self.total_rbs = int(total_rbs)
        self.bandwidth_mhz = float(bandwidth_mhz)

    def calculate_data_rate_mbps(
        self,
        cqi: int,
        allocated_rbs: int,
        available_channel_rate_mbps: float,
    ) -> float:
        """Return the expected rate after applying the allocated RB fraction."""
        if (
            not isinstance(cqi, Integral)
            or isinstance(cqi, bool)
            or not 1 <= cqi <= 15
        ):
            raise ValueError("cqi must be an integer between 1 and 15.")
        if (
            not isinstance(allocated_rbs, Integral)
            or isinstance(allocated_rbs, bool)
            or not 0 <= allocated_rbs <= self.total_rbs
        ):
            raise ValueError(
                f"allocated_rbs must be an integer between 0 and {self.total_rbs}."
            )
        if (
            not math.isfinite(available_channel_rate_mbps)
            or available_channel_rate_mbps < 0
        ):
            raise ValueError(
                "available_channel_rate_mbps must be finite and non-negative."
            )

        spectral_efficiency = BaseStation.SPECTRAL_EFFICIENCY_BPS_HZ[int(cqi) - 1]
        cqi_limited_full_band_rate = self.bandwidth_mhz * spectral_efficiency
        full_band_rate = min(
            float(available_channel_rate_mbps), cqi_limited_full_band_rate
        )
        return full_band_rate * int(allocated_rbs) / self.total_rbs
