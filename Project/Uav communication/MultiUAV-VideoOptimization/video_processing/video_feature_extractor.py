"""Extract per-frame and time-interval UAV video feature records."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .frame_extractor import FrameExtractor, VideoProcessingError
from .motion_analyzer import MotionAnalyzer, MotionThresholds
from .scene_complexity import SceneComplexityAnalyzer
from .video_loader import VideoMetadata


FRAME_RESULT_COLUMNS = (
    "uav_id",
    "video_filename",
    "video_source",
    "is_synthetic",
    "interval_index",
    "interval_start_seconds",
    "timestamp_seconds",
    "frame_number",
    "motion_magnitude_px_per_frame",
    "motion_classification",
    "mean_absolute_frame_difference",
    "scene_complexity_score",
    "normalized_entropy",
    "edge_density",
    "mean_brightness_0_255",
    "frame_width",
    "frame_height",
    "resolution",
    "frame_rate_fps",
    "video_duration_seconds",
)

INTERVAL_FEATURE_COLUMNS = (
    "uav_id",
    "video_filename",
    "video_source",
    "is_synthetic",
    "interval_index",
    "interval_start_seconds",
    "timestamp_seconds",
    "frame_number",
    "sampled_frame_count",
    "motion_magnitude_px_per_frame",
    "motion_classification",
    "mean_absolute_frame_difference",
    "scene_complexity_score",
    "normalized_entropy",
    "edge_density",
    "mean_brightness_0_255",
    "frame_width",
    "frame_height",
    "resolution",
    "frame_rate_fps",
    "video_duration_seconds",
)

SUMMARY_COLUMNS = (
    "uav_id",
    "video_filename",
    "video_path",
    "video_source",
    "is_synthetic",
    "status",
    "error_message",
    "frame_width",
    "frame_height",
    "resolution",
    "frame_rate_fps",
    "frame_count",
    "video_duration_seconds",
    "sampled_frame_count",
    "interval_count",
    "sample_every_n_frames",
    "analysis_interval_seconds",
    "low_motion_threshold_px_per_frame",
    "medium_motion_threshold_px_per_frame",
    "mean_motion_magnitude_px_per_frame",
    "mean_absolute_frame_difference",
    "mean_scene_complexity_score",
    "mean_brightness_0_255",
)


@dataclass(frozen=True)
class VideoFeatureResult:
    """Analysis tables and a representative flow visualization for one feed."""

    frame_results: pd.DataFrame
    interval_features: pd.DataFrame
    summary: dict[str, object]
    flow_visualization_bgr: Optional[np.ndarray]
    flow_frame_number: Optional[int]


class VideoFeatureExtractor:
    """Analyse sampled frames and aggregate measurements into fixed intervals."""

    def __init__(
        self,
        *,
        sample_every_n_frames: int = 3,
        interval_seconds: float = 2.0,
        resize_width: Optional[int] = 320,
        motion_thresholds: MotionThresholds = MotionThresholds(),
    ) -> None:
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("interval_seconds must be finite and positive.")
        self.sample_every_n_frames = sample_every_n_frames
        self.interval_seconds = float(interval_seconds)
        self.motion_thresholds = motion_thresholds
        self.frame_extractor = FrameExtractor(
            sample_every_n_frames=sample_every_n_frames,
            resize_width=resize_width,
        )
        self.motion_analyzer = MotionAnalyzer()
        self.scene_analyzer = SceneComplexityAnalyzer()

    def analyze_video(
        self,
        uav_id: str,
        metadata: VideoMetadata,
        *,
        video_source: str = "real",
    ) -> VideoFeatureResult:
        if video_source not in {"real", "synthetic"}:
            raise ValueError("video_source must be 'real' or 'synthetic'.")
        rows: list[dict[str, object]] = []
        previous_gray = None
        previous_frame_number = None
        selected_flow = None
        selected_flow_frame = None
        selected_flow_magnitude = -1.0
        is_synthetic = video_source == "synthetic"

        for sample in self.frame_extractor.iter_samples(metadata.path, metadata):
            frame_gap = (
                1
                if previous_frame_number is None
                else sample.frame_number - previous_frame_number
            )
            motion = self.motion_analyzer.analyze(
                previous_gray,
                sample.gray_frame,
                frame_gap=frame_gap,
            )
            scene = self.scene_analyzer.analyze(sample.gray_frame)
            motion_class = self.motion_analyzer.classify_motion(
                motion.motion_magnitude_px_per_frame,
                self.motion_thresholds,
            )
            interval_index = int(
                sample.timestamp_seconds // self.interval_seconds
            )
            rows.append(
                {
                    "uav_id": uav_id,
                    "video_filename": metadata.filename,
                    "video_source": video_source,
                    "is_synthetic": is_synthetic,
                    "interval_index": interval_index,
                    "interval_start_seconds": (
                        interval_index * self.interval_seconds
                    ),
                    "timestamp_seconds": sample.timestamp_seconds,
                    "frame_number": sample.frame_number,
                    "motion_magnitude_px_per_frame": (
                        motion.motion_magnitude_px_per_frame
                    ),
                    "motion_classification": motion_class,
                    "mean_absolute_frame_difference": (
                        motion.mean_absolute_frame_difference
                    ),
                    "scene_complexity_score": scene.scene_complexity_score,
                    "normalized_entropy": scene.normalized_entropy,
                    "edge_density": scene.edge_density,
                    "mean_brightness_0_255": scene.mean_brightness_0_255,
                    "frame_width": metadata.frame_width,
                    "frame_height": metadata.frame_height,
                    "resolution": metadata.resolution,
                    "frame_rate_fps": metadata.frame_rate_fps,
                    "video_duration_seconds": metadata.duration_seconds,
                }
            )
            if (
                motion.flow_visualization_bgr is not None
                and motion.motion_magnitude_px_per_frame
                > selected_flow_magnitude
            ):
                selected_flow = motion.flow_visualization_bgr
                selected_flow_frame = sample.frame_number
                selected_flow_magnitude = (
                    motion.motion_magnitude_px_per_frame
                )
            previous_gray = sample.gray_frame
            previous_frame_number = sample.frame_number

        if not rows:
            raise VideoProcessingError(
                f"No sampled frames were extracted from {metadata.path}."
            )

        frame_results = pd.DataFrame.from_records(
            rows,
            columns=FRAME_RESULT_COLUMNS,
        )
        interval_features = self._aggregate_intervals(frame_results)
        summary = self._build_summary(
            uav_id,
            metadata,
            video_source,
            frame_results,
            interval_features,
        )
        return VideoFeatureResult(
            frame_results=frame_results,
            interval_features=interval_features,
            summary=summary,
            flow_visualization_bgr=selected_flow,
            flow_frame_number=selected_flow_frame,
        )

    def _aggregate_intervals(
        self,
        frame_results: pd.DataFrame,
    ) -> pd.DataFrame:
        rows = []
        group_columns = ("uav_id", "video_filename", "interval_index")
        for _, group in frame_results.groupby(
            list(group_columns),
            sort=True,
        ):
            first = group.iloc[0]
            mean_motion = float(
                group["motion_magnitude_px_per_frame"].mean()
            )
            rows.append(
                {
                    "uav_id": first["uav_id"],
                    "video_filename": first["video_filename"],
                    "video_source": first["video_source"],
                    "is_synthetic": bool(first["is_synthetic"]),
                    "interval_index": int(first["interval_index"]),
                    "interval_start_seconds": float(
                        first["interval_start_seconds"]
                    ),
                    "timestamp_seconds": float(first["timestamp_seconds"]),
                    "frame_number": int(first["frame_number"]),
                    "sampled_frame_count": int(len(group)),
                    "motion_magnitude_px_per_frame": mean_motion,
                    "motion_classification": (
                        self.motion_analyzer.classify_motion(
                            mean_motion,
                            self.motion_thresholds,
                        )
                    ),
                    "mean_absolute_frame_difference": float(
                        group["mean_absolute_frame_difference"].mean()
                    ),
                    "scene_complexity_score": float(
                        group["scene_complexity_score"].mean()
                    ),
                    "normalized_entropy": float(
                        group["normalized_entropy"].mean()
                    ),
                    "edge_density": float(group["edge_density"].mean()),
                    "mean_brightness_0_255": float(
                        group["mean_brightness_0_255"].mean()
                    ),
                    "frame_width": int(first["frame_width"]),
                    "frame_height": int(first["frame_height"]),
                    "resolution": first["resolution"],
                    "frame_rate_fps": float(first["frame_rate_fps"]),
                    "video_duration_seconds": float(
                        first["video_duration_seconds"]
                    ),
                }
            )
        return pd.DataFrame.from_records(
            rows,
            columns=INTERVAL_FEATURE_COLUMNS,
        )

    def _build_summary(
        self,
        uav_id: str,
        metadata: VideoMetadata,
        video_source: str,
        frame_results: pd.DataFrame,
        interval_features: pd.DataFrame,
    ) -> dict[str, object]:
        return {
            "uav_id": uav_id,
            "video_filename": metadata.filename,
            "video_path": str(metadata.path),
            "video_source": video_source,
            "is_synthetic": video_source == "synthetic",
            "status": "ok",
            "error_message": "",
            "frame_width": metadata.frame_width,
            "frame_height": metadata.frame_height,
            "resolution": metadata.resolution,
            "frame_rate_fps": metadata.frame_rate_fps,
            "frame_count": metadata.frame_count,
            "video_duration_seconds": metadata.duration_seconds,
            "sampled_frame_count": len(frame_results),
            "interval_count": len(interval_features),
            "sample_every_n_frames": self.sample_every_n_frames,
            "analysis_interval_seconds": self.interval_seconds,
            "low_motion_threshold_px_per_frame": (
                self.motion_thresholds.low_max_px_per_frame
            ),
            "medium_motion_threshold_px_per_frame": (
                self.motion_thresholds.medium_max_px_per_frame
            ),
            "mean_motion_magnitude_px_per_frame": float(
                frame_results["motion_magnitude_px_per_frame"].mean()
            ),
            "mean_absolute_frame_difference": float(
                frame_results["mean_absolute_frame_difference"].mean()
            ),
            "mean_scene_complexity_score": float(
                frame_results["scene_complexity_score"].mean()
            ),
            "mean_brightness_0_255": float(
                frame_results["mean_brightness_0_255"].mean()
            ),
        }
