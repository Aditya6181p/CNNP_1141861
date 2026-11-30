"""Reproducible multi-UAV channel simulation."""

import math
from typing import Optional

import numpy as np
import pandas as pd

from .base_station import BaseStation
from .uav import UAV
from .wireless_channel import WirelessChannelModel


class NetworkEnvironment:
    """Simulate independent UAV-to-BS links under changing channel conditions.

    The time-correlated shadowing and per-step fast-fading terms are simplified
    stochastic variations. No scheduler or resource-allocation policy is used.
    """

    def __init__(
        self,
        num_uavs: int = 5,
        seed: int = 42,
        base_station: Optional[BaseStation] = None,
        channel_model: Optional[WirelessChannelModel] = None,
        *,
        min_distance_m: float = 100.0,
        max_distance_m: float = 1_000.0,
        min_altitude_m: float = 30.0,
        max_altitude_m: float = 120.0,
    ) -> None:
        if not isinstance(num_uavs, int) or num_uavs <= 0:
            raise ValueError("num_uavs must be a positive integer.")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if (
            not math.isfinite(min_distance_m)
            or not math.isfinite(max_distance_m)
            or min_distance_m <= 0
            or max_distance_m <= min_distance_m
        ):
            raise ValueError(
                "Distance limits must be finite, positive, and max must exceed min."
            )
        if (
            not math.isfinite(min_altitude_m)
            or not math.isfinite(max_altitude_m)
            or min_altitude_m < 0
            or max_altitude_m <= min_altitude_m
        ):
            raise ValueError(
                "Altitude limits must be finite, non-negative, and max must exceed min."
            )

        self.num_uavs = num_uavs
        self.seed = seed
        self.base_station = base_station or BaseStation()
        self.channel_model = channel_model or WirelessChannelModel(
            transmit_power_dbm=self.base_station.transmit_power_dbm,
            carrier_frequency_ghz=self.base_station.carrier_frequency_ghz,
            bandwidth_mhz=self.base_station.bandwidth_mhz,
            noise_figure_db=self.base_station.noise_figure_db,
            noise_power_dbm=self.base_station.configured_noise_power_dbm,
            interference_power_dbm=self.base_station.interference_power_dbm,
            reference_distance_m=self.base_station.reference_distance_m,
            reference_path_loss_db=self.base_station.reference_path_loss_db,
            path_loss_exponent=self.base_station.path_loss_exponent,
            cqi_sinr_thresholds_db=self.base_station.CQI_SINR_THRESHOLDS_DB,
            seed=seed,
        )
        self.min_distance_m = min_distance_m
        self.max_distance_m = max_distance_m
        self.min_altitude_m = min_altitude_m
        self.max_altitude_m = max_altitude_m
        self.uavs = self._create_uavs()

    def _create_uavs(self) -> list[UAV]:
        """Create a seeded, spatially distributed set of UAVs."""
        spawn_seed, _ = np.random.SeedSequence(self.seed).spawn(2)
        rng = np.random.default_rng(spawn_seed)
        uavs = []
        for index in range(self.num_uavs):
            # Sampling radius squared produces an even distribution over the area.
            radius_m = math.sqrt(
                rng.uniform(self.min_distance_m**2, self.max_distance_m**2)
            )
            angle_rad = rng.uniform(0.0, 2.0 * math.pi)
            position_m = (
                self.base_station.position_m[0] + radius_m * math.cos(angle_rad),
                self.base_station.position_m[1] + radius_m * math.sin(angle_rad),
                rng.uniform(self.min_altitude_m, self.max_altitude_m),
            )
            uavs.append(
                UAV(
                    uav_id=f"UAV-{index + 1:02d}",
                    position_m=position_m,
                    required_video_bitrate_mbps=float(rng.uniform(2.0, 10.0)),
                )
            )
        return uavs

    def run(self, steps: int = 500, *, verbose: bool = True) -> pd.DataFrame:
        """Run the simulation and return one DataFrame row per UAV and time step.

        Calling run repeatedly on the same instance with the same step count
        yields identical results because the channel RNG is reset from the seed.
        """
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError("steps must be a positive integer.")

        self.channel_model.reset(seed=self.seed)
        records: list[dict[str, object]] = []

        for step in range(steps):
            if verbose:
                print(f"\nTime step {step + 1}/{steps}")
                print(
                    f"{'UAV':<10} {'Position (m)':<38} {'Distance':>9} "
                    f"{'PathLoss':>9} {'Rx(dBm)':>8} {'SINR':>8} "
                    f"{'CQI':>4} {'Required':>10} "
                    f"{'Available':>10} {'Status':>8}"
                )

            for uav in self.uavs:
                distance_m = self.base_station.distance_to(uav.position_m)
                measurement = self.channel_model.sample(uav.uav_id, distance_m)
                rate_mbps = self.base_station.estimate_transmission_rate_mbps(
                    measurement.cqi,
                    bandwidth_mhz=self.channel_model.bandwidth_mhz,
                )
                uav.update_link_state(
                    distance_m=distance_m,
                    sinr_db=measurement.sinr_db,
                    cqi=measurement.cqi,
                    available_transmission_rate_mbps=rate_mbps,
                    path_loss_db=measurement.path_loss_db,
                    shadowing_db=measurement.shadowing_db,
                    small_scale_fading_db=measurement.small_scale_fading_db,
                    received_signal_power_dbm=(
                        measurement.received_signal_power_dbm
                    ),
                    noise_power_dbm=measurement.noise_power_dbm,
                    interference_power_dbm=(
                        measurement.interference_power_dbm
                    ),
                )
                link_satisfied = rate_mbps >= uav.required_video_bitrate_mbps

                records.append(
                    {
                        "time_step": step + 1,
                        "time_s": float(step),
                        "uav_id": uav.uav_id,
                        "x_m": uav.position_m[0],
                        "y_m": uav.position_m[1],
                        "z_m": uav.position_m[2],
                        "distance_m": distance_m,
                        "path_loss_db": measurement.path_loss_db,
                        "shadowing_db": measurement.shadowing_db,
                        "small_scale_fading_db": (
                            measurement.small_scale_fading_db
                        ),
                        "received_signal_power_dbm": (
                            measurement.received_signal_power_dbm
                        ),
                        "noise_power_dbm": measurement.noise_power_dbm,
                        "interference_power_dbm": (
                            measurement.interference_power_dbm
                        ),
                        "sinr_db": measurement.sinr_db,
                        "cqi": measurement.cqi,
                        "required_video_bitrate_mbps": (
                            uav.required_video_bitrate_mbps
                        ),
                        "available_transmission_rate_mbps": rate_mbps,
                        "link_satisfied": link_satisfied,
                    }
                )

                if verbose:
                    position_text = (
                        f"({uav.position_m[0]:.1f}, {uav.position_m[1]:.1f}, "
                        f"{uav.position_m[2]:.1f})"
                    )
                    status = "OK" if link_satisfied else "BELOW"
                    print(
                        f"{uav.uav_id:<10} {position_text:<38} "
                        f"{distance_m:>8.1f}m {measurement.path_loss_db:>8.1f} "
                        f"{measurement.received_signal_power_dbm:>7.1f} "
                        f"{measurement.sinr_db:>7.1f} {measurement.cqi:>4d} "
                        f"{uav.required_video_bitrate_mbps:>8.2f} "
                        f"{rate_mbps:>8.2f} {status:>8}"
                    )

        return pd.DataFrame.from_records(records)
