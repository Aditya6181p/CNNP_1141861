"""Normalize per-UAV channel and allocation CSVs into a common schema."""

import math
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


NETWORK_CONDITION_COLUMNS = (
    "uav_id",
    "time_step",
    "time_seconds",
    "cqi",
    "allocated_rbs",
    "available_transmission_rate_mbps",
    "required_video_bitrate_mbps",
    "estimated_network_capacity_mbps",
    "network_capacity_source",
)


def load_network_conditions(
    csv_path: Union[str, Path],
    *,
    algorithm: Optional[str] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Load per-step network snapshots from Module 1/3/4/5 CSV formats.

    An allocation-aware expected data rate is preferred as estimated capacity.
    If no allocated rate exists, the full-channel rate is used and labelled.
    Aggregate reports without UAV and time-step rows are rejected because they
    cannot be aligned to video intervals.
    """
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Network input CSV does not exist: {path}")
    try:
        source = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Unable to read network CSV {path}: {error}") from error

    required = {"uav_id", "time_step", "cqi", "required_video_bitrate_mbps"}
    missing = required.difference(source.columns)
    if missing:
        if {"algorithm", "seed"}.intersection(source.columns):
            context = (
                "The selected file appears to be an aggregate evaluation report; "
                "use a per-time-step CSV such as resource_allocation_results.csv "
                "or dqn_evaluation_results.csv."
            )
        else:
            context = "Network CSV lacks per-UAV, per-time-step columns."
        raise ValueError(
            f"{context} Missing columns: {', '.join(sorted(missing))}."
        )

    if "algorithm" in source.columns:
        algorithms = source["algorithm"].dropna().unique().tolist()
        if algorithm is not None:
            source = source[source["algorithm"] == algorithm]
            if source.empty:
                raise ValueError(f"Algorithm {algorithm!r} is absent from {path}.")
        elif len(algorithms) > 1:
            raise ValueError(
                "Network CSV contains multiple algorithms; select one with "
                "--algorithm."
            )
    elif algorithm is not None:
        raise ValueError(
            "--algorithm was supplied but this network CSV has no algorithm column."
        )

    if "seed" in source.columns:
        seeds = source["seed"].dropna().unique().tolist()
        if seed is not None:
            source = source[source["seed"] == seed]
            if source.empty:
                raise ValueError(f"Evaluation seed {seed} is absent from {path}.")
        elif len(seeds) > 1:
            raise ValueError(
                "Network CSV contains multiple seeds; select one with --network-seed."
            )
    elif seed is not None:
        raise ValueError(
            "--network-seed was supplied but this network CSV has no seed column."
        )

    if source.empty:
        raise ValueError(f"Network CSV has no usable rows: {path}")
    capacity_column, capacity_source = _select_capacity_column(source)
    time_column = "time_s" if "time_s" in source.columns else None
    if time_column is None:
        source_time = pd.to_numeric(source["time_step"], errors="coerce") - 1.0
    else:
        source_time = pd.to_numeric(source[time_column], errors="coerce")

    full_rate = (
        pd.to_numeric(
            source["available_transmission_rate_mbps"],
            errors="coerce",
        )
        if "available_transmission_rate_mbps" in source.columns
        else pd.Series(np.nan, index=source.index, dtype=np.float64)
    )
    allocated_rbs = (
        pd.to_numeric(source["allocated_rbs"], errors="coerce")
        if "allocated_rbs" in source.columns
        else pd.Series(np.nan, index=source.index, dtype=np.float64)
    )
    normalized = pd.DataFrame(
        {
            "uav_id": source["uav_id"].astype(str).str.strip(),
            "time_step": pd.to_numeric(source["time_step"], errors="coerce"),
            "time_seconds": source_time,
            "cqi": pd.to_numeric(source["cqi"], errors="coerce"),
            "allocated_rbs": allocated_rbs,
            "available_transmission_rate_mbps": full_rate,
            "required_video_bitrate_mbps": pd.to_numeric(
                source["required_video_bitrate_mbps"],
                errors="coerce",
            ),
            "estimated_network_capacity_mbps": pd.to_numeric(
                source[capacity_column],
                errors="coerce",
            ),
            "network_capacity_source": capacity_source,
        }
    )
    numeric_fields = (
        "time_step",
        "time_seconds",
        "cqi",
        "required_video_bitrate_mbps",
        "estimated_network_capacity_mbps",
    )
    for column in numeric_fields:
        values = normalized[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Network column {column} contains invalid values.")
    if (
        normalized["uav_id"].eq("").any()
        or (normalized["time_seconds"] < 0).any()
        or (normalized["estimated_network_capacity_mbps"] < 0).any()
        or (normalized["required_video_bitrate_mbps"] < 0).any()
        or (normalized["cqi"] < 1).any()
        or (normalized["cqi"] > 15).any()
        or not np.equal(
            normalized["cqi"].to_numpy(),
            np.floor(normalized["cqi"].to_numpy()),
        ).all()
    ):
        raise ValueError("Network input contains out-of-range values.")
    if normalized.duplicated(["uav_id", "time_step"]).any():
        raise ValueError(
            "Network CSV must contain at most one row per UAV and time step."
        )
    if normalized["allocated_rbs"].notna().any() and (
        normalized.loc[normalized["allocated_rbs"].notna(), "allocated_rbs"] < 0
    ).any():
        raise ValueError("Allocated Resource Blocks must be non-negative.")
    return normalized.loc[:, NETWORK_CONDITION_COLUMNS].sort_values(
        ["uav_id", "time_seconds"],
        ignore_index=True,
    )


def _select_capacity_column(source: pd.DataFrame) -> tuple[str, str]:
    if "expected_data_rate_mbps" in source.columns:
        return "expected_data_rate_mbps", "allocated_expected_data_rate"
    if "available_channel_rate_mbps" in source.columns:
        return "available_channel_rate_mbps", "full_channel_rate"
    if "available_transmission_rate_mbps" in source.columns:
        return "available_transmission_rate_mbps", "full_channel_rate"
    raise ValueError(
        "Network CSV must include expected_data_rate_mbps, "
        "available_channel_rate_mbps, or available_transmission_rate_mbps."
    )
