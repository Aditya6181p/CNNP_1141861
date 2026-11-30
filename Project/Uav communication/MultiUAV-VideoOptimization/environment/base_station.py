"""Base-station link-budget and illustrative CQI/rate calculations."""

import math
from bisect import bisect_right
from typing import Optional

from .wireless_channel import DEFAULT_CQI_SINR_THRESHOLDS_DB


class BaseStation:
    """A single BS with a simplified, independent link estimate per UAV.

    This is a research-oriented abstraction, not a standards-compliant radio
    simulator. Each UAV is evaluated against the configured bandwidth without
    modeling shared scheduling, inter-UAV interference, or protocol overhead.
    """

    # Illustrative SINR thresholds and spectral efficiencies, not a standards table.
    CQI_SINR_THRESHOLDS_DB = DEFAULT_CQI_SINR_THRESHOLDS_DB
    SPECTRAL_EFFICIENCY_BPS_HZ = (
        0.12,
        0.20,
        0.30,
        0.45,
        0.60,
        0.80,
        1.00,
        1.25,
        1.50,
        1.80,
        2.10,
        2.50,
        2.90,
        3.40,
        4.00,
    )

    def __init__(
        self,
        position_m: tuple[float, float, float] = (0.0, 0.0, 20.0),
        *,
        transmit_power_dbm: float = 30.0,
        bandwidth_mhz: float = 5.0,
        noise_figure_db: float = 7.0,
        noise_power_dbm: Optional[float] = None,
        interference_power_dbm: Optional[float] = None,
        carrier_frequency_ghz: float = 2.4,
        reference_distance_m: float = 1.0,
        reference_path_loss_db: float = 40.0,
        path_loss_exponent: float = 3.0,
    ) -> None:
        if len(position_m) != 3 or not all(math.isfinite(value) for value in position_m):
            raise ValueError("position_m must contain three finite coordinates.")
        if not math.isfinite(transmit_power_dbm):
            raise ValueError("transmit_power_dbm must be finite.")
        if not math.isfinite(bandwidth_mhz) or bandwidth_mhz <= 0:
            raise ValueError("bandwidth_mhz must be finite and positive.")
        if not math.isfinite(noise_figure_db) or noise_figure_db < 0:
            raise ValueError("noise_figure_db must be finite and non-negative.")
        if noise_power_dbm is not None and not math.isfinite(noise_power_dbm):
            raise ValueError("noise_power_dbm must be finite when provided.")
        if interference_power_dbm is not None and not math.isfinite(
            interference_power_dbm
        ):
            raise ValueError("interference_power_dbm must be finite when provided.")
        if not math.isfinite(carrier_frequency_ghz) or carrier_frequency_ghz <= 0:
            raise ValueError("carrier_frequency_ghz must be finite and positive.")
        if (
            not math.isfinite(reference_distance_m)
            or reference_distance_m <= 0
            or not math.isfinite(reference_path_loss_db)
        ):
            raise ValueError("Reference distance must be positive and reference loss finite.")
        if not math.isfinite(path_loss_exponent) or path_loss_exponent <= 0:
            raise ValueError("path_loss_exponent must be finite and positive.")

        self.position_m = position_m
        self.transmit_power_dbm = transmit_power_dbm
        self.bandwidth_mhz = bandwidth_mhz
        self.noise_figure_db = noise_figure_db
        self.configured_noise_power_dbm = noise_power_dbm
        self.interference_power_dbm = interference_power_dbm
        self.carrier_frequency_ghz = carrier_frequency_ghz
        self.reference_distance_m = reference_distance_m
        self.reference_path_loss_db = reference_path_loss_db
        self.path_loss_exponent = path_loss_exponent

    @property
    def noise_power_dbm(self) -> float:
        """Return configured noise power or the thermal-noise estimate."""
        if self.configured_noise_power_dbm is not None:
            return self.configured_noise_power_dbm
        return (
            -174.0
            + 10.0 * math.log10(self.bandwidth_mhz * 1_000_000.0)
            + self.noise_figure_db
        )

    def distance_to(self, position_m: tuple[float, float, float]) -> float:
        """Return the three-dimensional Euclidean distance to a position."""
        if len(position_m) != 3 or not all(math.isfinite(value) for value in position_m):
            raise ValueError("position_m must contain three finite coordinates.")
        distance = math.sqrt(
            sum((uav_coord - bs_coord) ** 2 for uav_coord, bs_coord in zip(
                position_m, self.position_m
            ))
        )
        if distance <= 0:
            raise ValueError("A UAV cannot occupy the base-station position.")
        return distance

    def estimate_baseline_sinr_db(self, distance_m: float) -> float:
        """Estimate mean SINR with a log-distance path-loss model.

        The reference loss is 40 dB at 1 m at 2.4 GHz and the path-loss
        exponent is 3.0. These intentionally simplified values are configurable
        only by editing this model; they are not a 5G/3GPP channel model.
        """
        if not math.isfinite(distance_m) or distance_m <= 0:
            raise ValueError("distance_m must be finite and positive.")

        path_loss_db = (
            self.reference_path_loss_db
            + 10.0
            * self.path_loss_exponent
            * math.log10(distance_m / self.reference_distance_m)
            + 20.0 * math.log10(self.carrier_frequency_ghz / 2.4)
        )
        received_power_dbm = self.transmit_power_dbm - path_loss_db
        if self.interference_power_dbm is None:
            noise_plus_interference_dbm = self.noise_power_dbm
        else:
            strongest = max(self.noise_power_dbm, self.interference_power_dbm)
            weakest = min(self.noise_power_dbm, self.interference_power_dbm)
            noise_plus_interference_dbm = strongest + 10.0 * math.log10(
                1.0 + 10.0 ** ((weakest - strongest) / 10.0)
            )
        return received_power_dbm - noise_plus_interference_dbm

    @classmethod
    def cqi_from_sinr(cls, sinr_db: float) -> int:
        """Map SINR to an illustrative CQI in the range 1-15."""
        if not math.isfinite(sinr_db):
            raise ValueError("sinr_db must be finite.")
        return min(15, 1 + bisect_right(cls.CQI_SINR_THRESHOLDS_DB, sinr_db))

    def estimate_transmission_rate_mbps(
        self, cqi: int, bandwidth_mhz: Optional[float] = None
    ) -> float:
        """Estimate a link rate from CQI and the configured bandwidth."""
        if not isinstance(cqi, int) or not 1 <= cqi <= 15:
            raise ValueError("cqi must be an integer between 1 and 15.")
        selected_bandwidth_mhz = (
            self.bandwidth_mhz if bandwidth_mhz is None else bandwidth_mhz
        )
        if not math.isfinite(selected_bandwidth_mhz) or selected_bandwidth_mhz <= 0:
            raise ValueError("bandwidth_mhz must be finite and positive.")
        efficiency = self.SPECTRAL_EFFICIENCY_BPS_HZ[cqi - 1]
        return selected_bandwidth_mhz * efficiency
