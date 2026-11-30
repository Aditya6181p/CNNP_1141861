"""Coordinate input validation and independent per-UAV video analysis."""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np
import pandas as pd
import cv2

from .frame_extractor import VideoProcessingError
from .motion_analyzer import MotionThresholds
from .video_feature_extractor import (
    FRAME_RESULT_COLUMNS,
    INTERVAL_FEATURE_COLUMNS,
    SUMMARY_COLUMNS,
    VideoFeatureExtractor,
)
from .video_loader import VideoInputError, VideoLoader, VideoMetadata


@dataclass(frozen=True)
class FlowVisualization:
    """Color-coded optical-flow image from a selected source frame."""

    uav_id: str
    video_filename: str
    frame_number: int
    image_bgr: np.ndarray


@dataclass(frozen=True)
class VideoAnalysisOutput:
    """All tabular and visualization outputs from a multi-feed analysis."""

    frame_results: pd.DataFrame
    interval_features: pd.DataFrame
    processing_summary: pd.DataFrame
    flow_visualizations: dict[str, FlowVisualization]


class VideoAnalysisPipeline:
    """Validate all feeds, then process valid videos without coupling to DQN."""

    def __init__(
        self,
        *,
        sample_every_n_frames: int = 3,
        interval_seconds: float = 2.0,
        resize_width: Optional[int] = 320,
        low_motion_threshold: float = 0.5,
        high_motion_threshold: float = 2.5,
    ) -> None:
        thresholds = MotionThresholds(
            low_max_px_per_frame=low_motion_threshold,
            medium_max_px_per_frame=high_motion_threshold,
        )
        self.feature_extractor = VideoFeatureExtractor(
            sample_every_n_frames=sample_every_n_frames,
            interval_seconds=interval_seconds,
            resize_width=resize_width,
            motion_thresholds=thresholds,
        )
        self.sample_every_n_frames = sample_every_n_frames
        self.interval_seconds = interval_seconds
        self.motion_thresholds = thresholds

    def analyze(
        self,
        video_feeds: Mapping[str, Union[str, Path]],
        *,
        video_sources: Optional[Mapping[str, str]] = None,
    ) -> VideoAnalysisOutput:
        assignments = VideoLoader.validate_assignments(video_feeds)
        sources = dict(video_sources or {})
        unknown_source_ids = set(sources).difference(assignments)
        if unknown_source_ids:
            raise ValueError(
                "Video source labels refer to unknown UAV IDs: "
                + ", ".join(sorted(unknown_source_ids))
            )
        for uav_id in assignments:
            sources.setdefault(uav_id, "real")
            if sources[uav_id] not in {"real", "synthetic"}:
                raise ValueError(
                    f"Invalid source label for {uav_id}: {sources[uav_id]}"
                )

        metadata_by_uav: dict[str, VideoMetadata] = {}
        summaries: list[dict[str, object]] = []
        for uav_id, path in assignments.items():
            try:
                metadata_by_uav[uav_id] = VideoLoader.inspect_video(path)
            except VideoInputError as error:
                summaries.append(
                    self._error_summary(
                        uav_id,
                        path,
                        sources[uav_id],
                        str(error),
                    )
                )

        frame_tables = []
        interval_tables = []
        flow_visualizations: dict[str, FlowVisualization] = {}
        for uav_id, metadata in metadata_by_uav.items():
            try:
                result = self.feature_extractor.analyze_video(
                    uav_id,
                    metadata,
                    video_source=sources[uav_id],
                )
            except (VideoInputError, VideoProcessingError, cv2.error) as error:
                summaries.append(
                    self._error_summary(
                        uav_id,
                        metadata.path,
                        sources[uav_id],
                        str(error),
                        metadata=metadata,
                    )
                )
                continue
            frame_tables.append(result.frame_results)
            interval_tables.append(result.interval_features)
            summaries.append(result.summary)
            if (
                result.flow_visualization_bgr is not None
                and result.flow_frame_number is not None
            ):
                flow_visualizations[uav_id] = FlowVisualization(
                    uav_id=uav_id,
                    video_filename=metadata.filename,
                    frame_number=result.flow_frame_number,
                    image_bgr=result.flow_visualization_bgr,
                )

        frame_results = (
            pd.concat(frame_tables, ignore_index=True)
            if frame_tables
            else pd.DataFrame(columns=FRAME_RESULT_COLUMNS)
        )
        interval_features = (
            pd.concat(interval_tables, ignore_index=True)
            if interval_tables
            else pd.DataFrame(columns=INTERVAL_FEATURE_COLUMNS)
        )
        processing_summary = pd.DataFrame.from_records(
            summaries,
            columns=SUMMARY_COLUMNS,
        )
        return VideoAnalysisOutput(
            frame_results=frame_results,
            interval_features=interval_features,
            processing_summary=processing_summary,
            flow_visualizations=flow_visualizations,
        )

    def _error_summary(
        self,
        uav_id: str,
        path: Path,
        video_source: str,
        error_message: str,
        *,
        metadata: Optional[VideoMetadata] = None,
    ) -> dict[str, object]:
        values: dict[str, object] = {
            "uav_id": uav_id,
            "video_filename": path.name,
            "video_path": str(path),
            "video_source": video_source,
            "is_synthetic": video_source == "synthetic",
            "status": "error",
            "error_message": error_message,
            "frame_width": None,
            "frame_height": None,
            "resolution": None,
            "frame_rate_fps": None,
            "frame_count": None,
            "video_duration_seconds": None,
            "sampled_frame_count": 0,
            "interval_count": 0,
            "sample_every_n_frames": self.sample_every_n_frames,
            "analysis_interval_seconds": self.interval_seconds,
            "low_motion_threshold_px_per_frame": (
                self.motion_thresholds.low_max_px_per_frame
            ),
            "medium_motion_threshold_px_per_frame": (
                self.motion_thresholds.medium_max_px_per_frame
            ),
            "mean_motion_magnitude_px_per_frame": None,
            "mean_absolute_frame_difference": None,
            "mean_scene_complexity_score": None,
            "mean_brightness_0_255": None,
        }
        if metadata is not None:
            values.update(
                {
                    "frame_width": metadata.frame_width,
                    "frame_height": metadata.frame_height,
                    "resolution": metadata.resolution,
                    "frame_rate_fps": metadata.frame_rate_fps,
                    "frame_count": metadata.frame_count,
                    "video_duration_seconds": metadata.duration_seconds,
                }
            )
        return values
