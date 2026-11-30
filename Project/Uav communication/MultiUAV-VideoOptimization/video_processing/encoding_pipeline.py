"""Align video intervals with network snapshots and encode safe-rate segments."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .adaptive_bitrate_controller import AdaptiveBitrateController, EncodingDecision
from .encoding_profiles import EncodingProfile, DEFAULT_PROFILES
from .ffmpeg_encoder import (
    EncoderUnavailableError,
    FFmpegExecutionError,
    FFmpegEncoder,
    FFmpegUnavailableError,
)


ENCODING_RESULT_COLUMNS = (
    "uav_id",
    "video_filename",
    "video_source",
    "is_synthetic",
    "interval_index",
    "segment_start_seconds",
    "segment_duration_seconds",
    "network_time_step",
    "network_time_seconds",
    "network_observation_age_seconds",
    "network_capacity_source",
    "estimated_network_capacity_mbps",
    "safety_adjusted_capacity_mbps",
    "available_transmission_rate_mbps",
    "allocated_rbs",
    "cqi",
    "required_video_bitrate_mbps",
    "motion_magnitude_px_per_frame",
    "motion_classification",
    "scene_complexity_score",
    "source_resolution",
    "source_frame_rate_fps",
    "codec",
    "encoding_profile",
    "target_bitrate_bps",
    "target_bitrate_mbps",
    "output_width",
    "output_height",
    "output_frame_rate_fps",
    "output_path",
    "original_file_size_bytes",
    "encoded_file_size_bytes",
    "actual_average_bitrate_bps",
    "actual_average_bitrate_mbps",
    "encoded_width",
    "encoded_height",
    "encoded_frame_rate_fps",
    "encoded_frame_count",
    "ffmpeg_encoding_return_code",
    "ffmpeg_encoding_error_message",
    "ffmpeg_validation_return_code",
    "ffmpeg_validation_error_message",
    "delivered_bitrate_after_network_mbps",
    "status",
    "error_message",
)

PROFILE_HISTORY_COLUMNS = (
    "uav_id",
    "video_filename",
    "interval_index",
    "segment_start_seconds",
    "network_time_step",
    "network_time_seconds",
    "network_observation_age_seconds",
    "estimated_network_capacity_mbps",
    "safety_adjusted_capacity_mbps",
    "cqi",
    "allocated_rbs",
    "motion_magnitude_px_per_frame",
    "motion_classification",
    "scene_complexity_score",
    "encoding_profile",
    "target_bitrate_bps",
    "target_bitrate_mbps",
    "actual_average_bitrate_mbps",
    "ffmpeg_encoding_return_code",
    "ffmpeg_validation_return_code",
    "ffmpeg_validation_error_message",
    "output_width",
    "output_height",
    "output_frame_rate_fps",
    "profile_changed",
    "bitrate_changed",
    "decision_reason",
    "encoding_status",
)

PER_UAV_SUMMARY_COLUMNS = (
    "uav_id",
    "video_filename",
    "video_source",
    "is_synthetic",
    "segments_attempted",
    "segments_encoded",
    "segments_skipped_or_failed",
    "mean_network_capacity_mbps",
    "mean_target_bitrate_mbps",
    "mean_actual_average_bitrate_mbps",
    "original_file_size_bytes",
    "total_encoded_file_size_bytes",
    "status",
)


@dataclass(frozen=True)
class EncodingPipelineOutput:
    """Tables produced by an adaptive encoding run."""

    encoding_results: pd.DataFrame
    profile_history: pd.DataFrame
    per_uav_summary: pd.DataFrame


class AdaptiveEncodingPipeline:
    """Encode one bounded MP4 segment per Module 6 time interval."""

    REQUIRED_FEATURE_COLUMNS = (
        "uav_id",
        "video_filename",
        "interval_index",
        "interval_start_seconds",
        "motion_magnitude_px_per_frame",
        "motion_classification",
        "scene_complexity_score",
        "frame_width",
        "frame_height",
        "frame_rate_fps",
    )
    REQUIRED_SUMMARY_COLUMNS = (
        "uav_id",
        "video_filename",
        "video_path",
        "video_source",
        "is_synthetic",
        "status",
        "video_duration_seconds",
        "analysis_interval_seconds",
    )
    REQUIRED_NETWORK_COLUMNS = (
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

    def __init__(
        self,
        *,
        encoder: Optional[FFmpegEncoder] = None,
        profiles: Sequence[EncodingProfile] = DEFAULT_PROFILES,
        codec: str = "h264",
        safety_margin: float = 0.15,
        minimum_switch_interval_seconds: float = 6.0,
        motion_bitrate_gain: float = 0.30,
        complexity_bitrate_gain: float = 0.35,
        max_network_observation_age_seconds: float = 5.0,
        preset: str = "medium",
    ) -> None:
        if (
            not math.isfinite(max_network_observation_age_seconds)
            or max_network_observation_age_seconds < 0
        ):
            raise ValueError(
                "max_network_observation_age_seconds must be finite and non-negative."
            )
        self.encoder = encoder or FFmpegEncoder()
        self.codec = self.encoder.canonical_encoder_name(codec)
        self.profiles = tuple(profiles)
        self.controller = AdaptiveBitrateController(
            self.profiles,
            safety_margin=safety_margin,
            minimum_switch_interval_seconds=(
                minimum_switch_interval_seconds
            ),
            motion_bitrate_gain=motion_bitrate_gain,
            complexity_bitrate_gain=complexity_bitrate_gain,
        )
        self.max_network_observation_age_seconds = float(
            max_network_observation_age_seconds
        )
        if not preset.strip():
            raise ValueError("FFmpeg preset must not be empty.")
        self.preset = preset

    def run(
        self,
        video_features: pd.DataFrame,
        video_summary: pd.DataFrame,
        network_conditions: pd.DataFrame,
        *,
        encoded_output_dir: Path,
    ) -> EncodingPipelineOutput:
        """Create decisions and encode video intervals when tools are available."""
        self._validate_tables(
            video_features,
            video_summary,
            network_conditions,
        )
        self.controller.reset()
        summary_by_uav = (
            video_summary.drop_duplicates("uav_id")
            .set_index("uav_id", drop=False)
            .to_dict("index")
        )
        network_by_uav = {
            uav_id: group.sort_values("time_seconds").reset_index(drop=True)
            for uav_id, group in network_conditions.groupby("uav_id", sort=True)
        }
        records: list[dict[str, object]] = []
        history: list[dict[str, object]] = []

        ordered_features = video_features.sort_values(
            ["uav_id", "interval_start_seconds", "interval_index"],
            ignore_index=True,
        )
        for feature in ordered_features.to_dict("records"):
            result_record = self._empty_result_record(feature)
            history_record = self._empty_history_record(feature)
            uav_id = str(feature["uav_id"])
            summary = summary_by_uav.get(uav_id)
            if summary is None or summary.get("status") != "ok":
                message = (
                    "No successful Module 6 source-video summary exists for this UAV."
                )
                self._mark_failure(
                    result_record,
                    history_record,
                    "video_summary_unavailable",
                    message,
                )
                records.append(result_record)
                history.append(history_record)
                continue
            if summary["video_filename"] != feature["video_filename"]:
                raise ValueError(
                    f"UAV/video mapping mismatch for {uav_id}: feature table names "
                    f"{feature['video_filename']!r}, summary names "
                    f"{summary['video_filename']!r}."
                )
            video_source_path = Path(str(summary["video_path"])).expanduser()
            result_record.update(
                {
                    "video_source": summary["video_source"],
                    "is_synthetic": bool(summary["is_synthetic"]),
                }
            )
            if uav_id not in network_by_uav:
                self._mark_failure(
                    result_record,
                    history_record,
                    "network_condition_unavailable",
                    f"No network records exist for {uav_id}.",
                )
                records.append(result_record)
                history.append(history_record)
                continue

            segment_start = float(feature["interval_start_seconds"])
            match, age = self._network_at_time(
                network_by_uav[uav_id],
                segment_start,
            )
            if match is None:
                self._mark_failure(
                    result_record,
                    history_record,
                    "network_condition_unavailable",
                    "No sufficiently recent network snapshot precedes this segment.",
                )
                records.append(result_record)
                history.append(history_record)
                continue
            self._copy_network_fields(result_record, history_record, match, age)

            duration_total = float(summary["video_duration_seconds"])
            segment_interval = float(summary["analysis_interval_seconds"])
            segment_duration = min(
                segment_interval,
                max(0.0, duration_total - segment_start),
            )
            result_record["segment_duration_seconds"] = segment_duration
            if segment_duration <= 0:
                self._mark_failure(
                    result_record,
                    history_record,
                    "invalid_video_segment",
                    "The feature interval starts at or after the video duration.",
                )
                records.append(result_record)
                history.append(history_record)
                continue

            decision = self.controller.select(
                uav_id=uav_id,
                time_seconds=segment_start,
                network_capacity_mbps=float(
                    match["estimated_network_capacity_mbps"]
                ),
                required_video_bitrate_mbps=float(
                    match["required_video_bitrate_mbps"]
                ),
                motion_classification=str(feature["motion_classification"]),
                scene_complexity_score=float(
                    feature["scene_complexity_score"]
                ),
                source_width=int(feature["frame_width"]),
                source_height=int(feature["frame_height"]),
                source_frame_rate_fps=float(feature["frame_rate_fps"]),
            )
            self._copy_decision(result_record, history_record, decision)
            if decision.profile is None:
                self._mark_failure(
                    result_record,
                    history_record,
                    "skipped_low_capacity",
                    decision.reason,
                )
                records.append(result_record)
                history.append(history_record)
                continue
            if not video_source_path.is_file():
                self._mark_failure(
                    result_record,
                    history_record,
                    "source_video_missing",
                    f"Source video is unavailable: {video_source_path}",
                )
                records.append(result_record)
                history.append(history_record)
                continue

            try:
                self._ensure_encoding_tools()
                output_path = self._segment_output_path(
                    encoded_output_dir,
                    uav_id=uav_id,
                    video_filename=str(feature["video_filename"]),
                    interval_index=int(feature["interval_index"]),
                    profile=decision.profile,
                )
                original_size = os.path.getsize(video_source_path)
                encoded_path = self.encoder.encode_segment(
                    video_source_path,
                    output_path,
                    codec=self.codec,
                    target_bitrate_bps=int(decision.target_bitrate_bps),
                    width=int(decision.output_width),
                    height=int(decision.output_height),
                    frame_rate_fps=float(decision.output_frame_rate_fps),
                    start_seconds=segment_start,
                    duration_seconds=segment_duration,
                    preset=self.preset,
                )
            except FFmpegExecutionError as error:
                result_record["ffmpeg_encoding_return_code"] = error.return_code
                result_record["ffmpeg_encoding_error_message"] = (
                    error.stderr or str(error)
                )
                history_record["ffmpeg_encoding_return_code"] = error.return_code
                self._mark_failure(
                    result_record,
                    history_record,
                    "encoding_failed",
                    str(error),
                )
                records.append(result_record)
                history.append(history_record)
                continue
            except FFmpegUnavailableError as error:
                self._mark_failure(
                    result_record,
                    history_record,
                    "ffmpeg_unavailable",
                    str(error),
                )
                records.append(result_record)
                history.append(history_record)
                continue
            except EncoderUnavailableError as error:
                self._mark_failure(
                    result_record,
                    history_record,
                    "encoder_unavailable",
                    str(error),
                )
                records.append(result_record)
                history.append(history_record)
                continue
            except (
                FFmpegExecutionError,
                FileNotFoundError,
                FileExistsError,
                OSError,
            ) as error:
                self._mark_failure(
                    result_record,
                    history_record,
                    "encoding_failed",
                    str(error),
                )
                records.append(result_record)
                history.append(history_record)
                continue

            encoded_size = os.path.getsize(encoded_path)
            result_record["ffmpeg_encoding_return_code"] = 0
            history_record["ffmpeg_encoding_return_code"] = 0
            result_record.update(
                {
                    "output_path": str(encoded_path.resolve()),
                    "original_file_size_bytes": original_size,
                    "encoded_file_size_bytes": encoded_size,
                }
            )
            validation = self.encoder.validate_output(encoded_path)
            result_record["ffmpeg_validation_return_code"] = (
                validation.return_code
            )
            result_record["ffmpeg_validation_error_message"] = (
                validation.error_message
            )
            history_record["ffmpeg_validation_return_code"] = (
                validation.return_code
            )
            history_record["ffmpeg_validation_error_message"] = (
                validation.error_message
            )
            if not validation.valid:
                self._mark_failure(
                    result_record,
                    history_record,
                    "output_validation_failed",
                    validation.error_message,
                )
                records.append(result_record)
                history.append(history_record)
                continue
            try:
                metadata = self.encoder.extract_video_metadata(encoded_path)
            except (FileNotFoundError, OSError, ValueError) as error:
                self._mark_failure(
                    result_record,
                    history_record,
                    "metadata_extraction_failed",
                    str(error),
                )
                records.append(result_record)
                history.append(history_record)
                continue

            actual_average_bitrate_bps = (
                self.encoder.calculate_average_bitrate_bps(
                    encoded_size,
                    metadata.duration_seconds,
                )
            )
            result_record.update(
                {
                    "actual_average_bitrate_bps": actual_average_bitrate_bps,
                    "actual_average_bitrate_mbps": (
                        actual_average_bitrate_bps / 1_000_000.0
                    ),
                    "encoded_width": metadata.width,
                    "encoded_height": metadata.height,
                    "encoded_frame_rate_fps": metadata.frame_rate_fps,
                    "encoded_frame_count": metadata.frame_count,
                    "status": "encoded",
                    "error_message": "",
                }
            )
            history_record["actual_average_bitrate_mbps"] = (
                actual_average_bitrate_bps / 1_000_000.0
            )
            history_record["ffmpeg_validation_error_message"] = ""
            history_record["encoding_status"] = "encoded"
            records.append(result_record)
            history.append(history_record)

        encoding_results = pd.DataFrame.from_records(
            records,
            columns=ENCODING_RESULT_COLUMNS,
        )
        profile_history = pd.DataFrame.from_records(
            history,
            columns=PROFILE_HISTORY_COLUMNS,
        )
        per_uav_summary = self._summarize_by_uav(encoding_results)
        return EncodingPipelineOutput(
            encoding_results=encoding_results,
            profile_history=profile_history,
            per_uav_summary=per_uav_summary,
        )

    def _ensure_encoding_tools(self) -> None:
        if not self.encoder.capabilities.ffmpeg_path:
            raise FFmpegUnavailableError("FFmpeg executable was not found.")
        if not self.encoder.supports_codec(self.codec):
            raise EncoderUnavailableError(
                f"FFmpeg does not provide {self.codec}."
            )

    def _network_at_time(
        self,
        observations: pd.DataFrame,
        segment_start_seconds: float,
    ) -> tuple[Optional[dict[str, object]], Optional[float]]:
        times = observations["time_seconds"].to_numpy(dtype=np.float64)
        position = int(np.searchsorted(times, segment_start_seconds, side="right")) - 1
        if position < 0:
            return None, None
        row = observations.iloc[position].to_dict()
        age_seconds = segment_start_seconds - float(row["time_seconds"])
        if age_seconds > self.max_network_observation_age_seconds:
            return None, age_seconds
        return row, age_seconds

    def _empty_result_record(self, feature: dict[str, object]) -> dict[str, object]:
        record = {column: None for column in ENCODING_RESULT_COLUMNS}
        record.update(
            {
                "uav_id": feature["uav_id"],
                "video_filename": feature["video_filename"],
                "video_source": feature.get("video_source"),
                "is_synthetic": feature.get("is_synthetic"),
                "interval_index": feature["interval_index"],
                "segment_start_seconds": feature["interval_start_seconds"],
                "motion_magnitude_px_per_frame": (
                    feature["motion_magnitude_px_per_frame"]
                ),
                "motion_classification": feature["motion_classification"],
                "scene_complexity_score": feature["scene_complexity_score"],
                "source_resolution": (
                    f"{feature['frame_width']}x{feature['frame_height']}"
                ),
                "source_frame_rate_fps": feature["frame_rate_fps"],
                "codec": self.codec,
                "status": "pending",
                "error_message": "",
            }
        )
        return record

    @staticmethod
    def _empty_history_record(
        feature: dict[str, object],
    ) -> dict[str, object]:
        record = {column: None for column in PROFILE_HISTORY_COLUMNS}
        record.update(
            {
                "uav_id": feature["uav_id"],
                "video_filename": feature["video_filename"],
                "interval_index": feature["interval_index"],
                "segment_start_seconds": feature["interval_start_seconds"],
                "motion_magnitude_px_per_frame": (
                    feature["motion_magnitude_px_per_frame"]
                ),
                "motion_classification": feature["motion_classification"],
                "scene_complexity_score": feature["scene_complexity_score"],
            }
        )
        return record

    @staticmethod
    def _copy_network_fields(
        result_record: dict[str, object],
        history_record: dict[str, object],
        network: dict[str, object],
        age_seconds: float,
    ) -> None:
        common = {
            "network_time_step": network["time_step"],
            "network_time_seconds": network["time_seconds"],
            "network_observation_age_seconds": age_seconds,
            "estimated_network_capacity_mbps": (
                network["estimated_network_capacity_mbps"]
            ),
            "network_capacity_source": network["network_capacity_source"],
            "available_transmission_rate_mbps": (
                network["available_transmission_rate_mbps"]
            ),
            "allocated_rbs": network["allocated_rbs"],
            "cqi": network["cqi"],
            "required_video_bitrate_mbps": (
                network["required_video_bitrate_mbps"]
            ),
        }
        result_record.update(common)
        history_record.update(
            {
                key: value
                for key, value in common.items()
                if key != "available_transmission_rate_mbps"
                and key != "required_video_bitrate_mbps"
                and key != "network_capacity_source"
            }
        )

    @staticmethod
    def _copy_decision(
        result_record: dict[str, object],
        history_record: dict[str, object],
        decision: EncodingDecision,
    ) -> None:
        profile_name = decision.profile.name if decision.profile else None
        common = {
            "safety_adjusted_capacity_mbps": (
                decision.safety_adjusted_capacity_mbps
            ),
            "encoding_profile": profile_name,
            "target_bitrate_bps": decision.target_bitrate_bps,
            "target_bitrate_mbps": decision.target_bitrate_mbps,
            "output_width": decision.output_width,
            "output_height": decision.output_height,
            "output_frame_rate_fps": decision.output_frame_rate_fps,
        }
        result_record.update(common)
        history_record.update(
            {
                "safety_adjusted_capacity_mbps": (
                    decision.safety_adjusted_capacity_mbps
                ),
                "encoding_profile": profile_name,
                "target_bitrate_bps": decision.target_bitrate_bps,
                "target_bitrate_mbps": decision.target_bitrate_mbps,
                "output_width": decision.output_width,
                "output_height": decision.output_height,
                "output_frame_rate_fps": decision.output_frame_rate_fps,
                "profile_changed": decision.profile_changed,
                "bitrate_changed": decision.bitrate_changed,
                "decision_reason": decision.reason,
            }
        )

    @staticmethod
    def _mark_failure(
        result_record: dict[str, object],
        history_record: dict[str, object],
        status: str,
        message: str,
    ) -> None:
        result_record["status"] = status
        result_record["error_message"] = message
        history_record["encoding_status"] = status
        if history_record["decision_reason"] is None:
            history_record["decision_reason"] = message

    def _segment_output_path(
        self,
        output_dir: Path,
        *,
        uav_id: str,
        video_filename: str,
        interval_index: int,
        profile: EncodingProfile,
    ) -> Path:
        safe_uav_id = re.sub(r"[^A-Za-z0-9_-]+", "_", uav_id).strip("_")
        safe_stem = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            Path(video_filename).stem,
        ).strip("_")
        return (
            output_dir
            / self.codec
            / f"{safe_uav_id}_{safe_stem}_interval{interval_index:04d}_"
            f"{profile.name}.mp4"
        )

    def _summarize_by_uav(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        rows = []
        for uav_id, group in results.groupby("uav_id", sort=True):
            encoded = group[group["status"] == "encoded"]
            if len(encoded) == len(group):
                uav_status = "encoded"
            elif not encoded.empty:
                uav_status = "partially_encoded"
            elif group["status"].eq("skipped_low_capacity").all():
                uav_status = "skipped_low_capacity"
            else:
                uav_status = "failed"
            rows.append(
                {
                    "uav_id": uav_id,
                    "video_filename": group["video_filename"].iloc[0],
                    "video_source": group["video_source"].dropna().head(1).squeeze(),
                    "is_synthetic": (
                        group["is_synthetic"].dropna().head(1).squeeze()
                    ),
                    "segments_attempted": int(len(group)),
                    "segments_encoded": int(len(encoded)),
                    "segments_skipped_or_failed": int(len(group) - len(encoded)),
                    "mean_network_capacity_mbps": (
                        float(group["estimated_network_capacity_mbps"].mean())
                        if group["estimated_network_capacity_mbps"].notna().any()
                        else None
                    ),
                    "mean_target_bitrate_mbps": (
                        float(encoded["target_bitrate_mbps"].mean())
                        if not encoded.empty
                        else None
                    ),
                    "mean_actual_average_bitrate_mbps": (
                        float(encoded["actual_average_bitrate_mbps"].mean())
                        if not encoded.empty
                        else None
                    ),
                    "original_file_size_bytes": (
                        int(group["original_file_size_bytes"].dropna().iloc[0])
                        if group["original_file_size_bytes"].notna().any()
                        else None
                    ),
                    "total_encoded_file_size_bytes": (
                        int(encoded["encoded_file_size_bytes"].sum())
                        if not encoded.empty
                        else 0
                    ),
                    "status": uav_status,
                }
            )
        return pd.DataFrame.from_records(
            rows,
            columns=PER_UAV_SUMMARY_COLUMNS,
        )

    @classmethod
    def _validate_tables(
        cls,
        video_features: pd.DataFrame,
        video_summary: pd.DataFrame,
        network_conditions: pd.DataFrame,
    ) -> None:
        for label, frame, required in (
            ("video features", video_features, cls.REQUIRED_FEATURE_COLUMNS),
            ("video summary", video_summary, cls.REQUIRED_SUMMARY_COLUMNS),
            ("network conditions", network_conditions, cls.REQUIRED_NETWORK_COLUMNS),
        ):
            if not isinstance(frame, pd.DataFrame):
                raise ValueError(f"{label} must be a Pandas DataFrame.")
            missing = set(required).difference(frame.columns)
            if missing:
                raise ValueError(
                    f"{label} is missing columns: {', '.join(sorted(missing))}."
                )
        if video_features.empty:
            raise ValueError("Video feature table contains no intervals.")
        if video_summary["uav_id"].duplicated().any():
            raise ValueError("Video summary must contain one source video per UAV.")
        if network_conditions.empty:
            raise ValueError("Network conditions contain no per-step observations.")
        for column in (
            "interval_start_seconds",
            "motion_magnitude_px_per_frame",
            "scene_complexity_score",
            "frame_width",
            "frame_height",
            "frame_rate_fps",
        ):
            values = pd.to_numeric(video_features[column], errors="coerce")
            if values.isna().any() or not np.isfinite(values.to_numpy()).all():
                raise ValueError(f"Video feature {column} contains invalid values.")
        unknown = set(video_features["uav_id"]).difference(
            set(video_summary["uav_id"])
        )
        if unknown:
            raise ValueError(
                "Video feature UAV IDs have no matching source summary: "
                + ", ".join(sorted(map(str, unknown)))
            )
        duplicate_network = network_conditions.duplicated(
            ["uav_id", "time_step"]
        )
        if duplicate_network.any():
            raise ValueError(
                "Network conditions must contain one row per UAV and time step."
            )
