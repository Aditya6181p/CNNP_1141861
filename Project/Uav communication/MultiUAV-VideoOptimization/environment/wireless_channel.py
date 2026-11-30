"""Reusable stochastic wireless channel model for UAV-to-BS links."""

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np


DEFAULT_CQI_SINR_THRESHOLDS_DB = (
    -6.0,
    -4.0,
    -2.0,
    0.0,
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    12.0,
    14.0,
    16.0,
    18.0,
    20.0,
)


@dataclass(frozen=True)
class ChannelMeasurement:
    """Wireless channel measurements from one UAV at one time step."""

    distance_m: float
    path_loss_db: float
    shadowing_db: float
    small_scale_fading_db: float
    received_signal_power_dbm: float
    noise_power_dbm: float
    interference_power_dbm: Optional[float]
    sinr_db: float
    cqi: int


class WirelessChannelModel:
    """Model path loss, correlated shadowing, Rayleigh fading, and CQI.

    Path loss follows a log-distance model with a 40 dB reference loss at 1 m
    and 2.4 GHz by default. Large-scale shadowing is a correlated Gaussian
    process in dB. Small-scale fading is Rayleigh amplitude fading, represented
    by an exponentially distributed power gain. These are simplified research
    assumptions, not a standardized cellular or 5G NR channel model.
    """

    def __init__(
        self,
        *,
        transmit_power_dbm: float = 30.0,
        carrier_frequency_ghz: float = 2.4,
        bandwidth_mhz: float = 5.0,
        noise_figure_db: float = 7.0,
        noise_power_dbm: Optional[float] = None,
        interference_power_dbm: Optional[float] = None,
        reference_distance_m: float = 1.0,
        reference_path_loss_db: float = 40.0,
        path_loss_exponent: float = 3.0,
        shadowing_std_db: float = 2.5,
        shadowing_correlation: float = 0.90,
        cqi_sinr_thresholds_db: Sequence[float] = DEFAULT_CQI_SINR_THRESHOLDS_DB,
        seed: int = 42,
    ) -> None:
        finite_values = {
            "transmit_power_dbm": transmit_power_dbm,
            "carrier_frequency_ghz": carrier_frequency_ghz,
            "bandwidth_mhz": bandwidth_mhz,
            "noise_figure_db": noise_figure_db,
            "reference_distance_m": reference_distance_m,
            "reference_path_loss_db": reference_path_loss_db,
            "path_loss_exponent": path_loss_exponent,
            "shadowing_std_db": shadowing_std_db,
            "shadowing_correlation": shadowing_correlation,
        }
        if noise_power_dbm is not None:
            finite_values["noise_power_dbm"] = noise_power_dbm
        if interference_power_dbm is not None:
            finite_values["interference_power_dbm"] = interference_power_dbm
        for name, value in finite_values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if carrier_frequency_ghz <= 0:
            raise ValueError("carrier_frequency_ghz must be positive.")
        if bandwidth_mhz <= 0:
            raise ValueError("bandwidth_mhz must be positive.")
        if noise_figure_db < 0:
            raise ValueError("noise_figure_db must be non-negative.")
        if reference_distance_m <= 0 or path_loss_exponent <= 0:
            raise ValueError("reference_distance_m and path_loss_exponent must be positive.")
        if shadowing_std_db < 0:
            raise ValueError("shadowing_std_db must be non-negative.")
        if not 0 <= shadowing_correlation < 1:
            raise ValueError("shadowing_correlation must be in [0, 1).")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")

        thresholds = tuple(cqi_sinr_thresholds_db)
        if len(thresholds) != 14 or not all(
            math.isfinite(value) for value in thresholds
        ):
            raise ValueError("CQI thresholds must contain 14 finite values.")
        if any(left >= right for left, right in zip(thresholds, thresholds[1:])):
            raise ValueError("CQI thresholds must be strictly increasing.")

        self.transmit_power_dbm = transmit_power_dbm
        self.carrier_frequency_ghz = carrier_frequency_ghz
        self.bandwidth_mhz = bandwidth_mhz
        self.noise_figure_db = noise_figure_db
        self.configured_noise_power_dbm = noise_power_dbm
        self.interference_power_dbm = interference_power_dbm
        self.reference_distance_m = reference_distance_m
        self.reference_path_loss_db = reference_path_loss_db
        self.path_loss_exponent = path_loss_exponent
        self.shadowing_std_db = shadowing_std_db
        self.shadowing_correlation = shadowing_correlation
        self.cqi_sinr_thresholds_db = thresholds
        self.seed = seed
        self.reset(seed)

    @property
    def noise_power_dbm(self) -> float:
        """Return configured noise power or a thermal-noise estimate."""
        if self.configured_noise_power_dbm is not None:
            return self.configured_noise_power_dbm
        return (
            -174.0
            + 10.0 * math.log10(self.bandwidth_mhz * 1_000_000.0)
            + self.noise_figure_db
        )

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset per-UAV shadowing and the RNG to make runs repeatable."""
        selected_seed = self.seed if seed is None else seed
        if not isinstance(selected_seed, int) or selected_seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.seed = selected_seed
        self._rng = np.random.default_rng(selected_seed)
        self._shadowing_by_uav: dict[str, float] = {}

    def path_loss_db(self, distance_m: float) -> float:
        """Compute log-distance path loss with a carrier-frequency adjustment."""
        if not math.isfinite(distance_m) or distance_m <= 0:
            raise ValueError("distance_m must be finite and positive.")
        return (
            self.reference_path_loss_db
            + 10.0
            * self.path_loss_exponent
            * math.log10(distance_m / self.reference_distance_m)
            + 20.0 * math.log10(self.carrier_frequency_ghz / 2.4)
        )

    @staticmethod
    def cqi_from_sinr(
        sinr_db: float,
        thresholds_db: Sequence[float] = DEFAULT_CQI_SINR_THRESHOLDS_DB,
    ) -> int:
        """Map SINR monotonically to an illustrative CQI in the range 1-15."""
        if not math.isfinite(sinr_db):
            raise ValueError("sinr_db must be finite.")
        thresholds = tuple(thresholds_db)
        if len(thresholds) != 14 or not all(
            math.isfinite(value) for value in thresholds
        ):
            raise ValueError("CQI thresholds must contain 14 finite values.")
        if any(left >= right for left, right in zip(thresholds, thresholds[1:])):
            raise ValueError("CQI thresholds must be strictly increasing.")
        return 1 + bisect_right(thresholds, sinr_db)

    @staticmethod
    def _combined_power_dbm(
        first_power_dbm: float, second_power_dbm: Optional[float]
    ) -> float:
        """Add two powers in dBm without converting large values directly."""
        if second_power_dbm is None:
            return first_power_dbm
        strongest = max(first_power_dbm, second_power_dbm)
        weakest = min(first_power_dbm, second_power_dbm)
        return strongest + 10.0 * math.log10(
            1.0 + 10.0 ** ((weakest - strongest) / 10.0)
        )

    def sample(self, uav_id: str, distance_m: float) -> ChannelMeasurement:
        """Sample one independent link measurement for a UAV and time step."""
        if not uav_id.strip():
            raise ValueError("uav_id must not be empty.")

        path_loss_db = self.path_loss_db(distance_m)
        previous_shadowing_db = self._shadowing_by_uav.get(uav_id, 0.0)
        innovation_std_db = self.shadowing_std_db * math.sqrt(
            1.0 - self.shadowing_correlation**2
        )
        shadowing_db = (
            self.shadowing_correlation * previous_shadowing_db
            + self._rng.normal(0.0, innovation_std_db)
        )
        self._shadowing_by_uav[uav_id] = float(shadowing_db)

        fading_power_gain = max(float(self._rng.exponential(1.0)), 1e-300)
        small_scale_fading_db = 10.0 * math.log10(fading_power_gain)
        received_power_dbm = (
            self.transmit_power_dbm
            - path_loss_db
            - shadowing_db
            + small_scale_fading_db
        )
        noise_plus_interference_dbm = self._combined_power_dbm(
            self.noise_power_dbm, self.interference_power_dbm
        )
        sinr_db = received_power_dbm - noise_plus_interference_dbm
        cqi = self.cqi_from_sinr(sinr_db, self.cqi_sinr_thresholds_db)

        measurement = ChannelMeasurement(
            distance_m=distance_m,
            path_loss_db=path_loss_db,
            shadowing_db=float(shadowing_db),
            small_scale_fading_db=small_scale_fading_db,
            received_signal_power_dbm=received_power_dbm,
            noise_power_dbm=self.noise_power_dbm,
            interference_power_dbm=self.interference_power_dbm,
            sinr_db=sinr_db,
            cqi=cqi,
        )
        if not all(
            math.isfinite(value)
            for value in (
                measurement.path_loss_db,
                measurement.shadowing_db,
                measurement.small_scale_fading_db,
                measurement.received_signal_power_dbm,
                measurement.noise_power_dbm,
                measurement.sinr_db,
            )
        ):
            raise ArithmeticError("Channel model produced a non-finite measurement.")
        return measurement
