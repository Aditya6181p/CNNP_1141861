"""Video input validation and metadata extraction."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Union

import cv2


class VideoInputError(ValueError):
    """Raised when a video cannot be used as an analysis input."""


@dataclass(frozen=True)
class VideoMetadata:
    """Container for metadata read from an OpenCV video stream."""

    path: Path
    frame_width: int
    frame_height: int
    frame_rate_fps: float
    frame_count: int
    duration_seconds: float

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def resolution(self) -> str:
        return f"{self.frame_width}x{self.frame_height}"


class VideoLoader:
    """Validate supported files and read their stream metadata."""

    SUPPORTED_EXTENSIONS = {".mp4", ".avi"}

    @classmethod
    def validate_assignments(
        cls,
        video_feeds: Mapping[str, Union[str, Path]],
    ) -> dict[str, Path]:
        """Check feed identifiers and reject duplicate input files."""
        if not video_feeds:
            raise ValueError("At least one UAV video assignment is required.")

        normalized: dict[str, Path] = {}
        resolved_paths: dict[Path, str] = {}
        for raw_uav_id, raw_path in video_feeds.items():
            uav_id = str(raw_uav_id).strip()
            if not uav_id:
                raise ValueError("UAV IDs must not be empty.")
            if uav_id in normalized:
                raise ValueError(f"Duplicate UAV ID: {uav_id}")

            path = Path(raw_path).expanduser()
            resolved_path = path.resolve()
            if resolved_path in resolved_paths:
                raise ValueError(
                    f"Video {path} is assigned to both "
                    f"{resolved_paths[resolved_path]} and {uav_id}."
                )
            normalized[uav_id] = path
            resolved_paths[resolved_path] = uav_id
        return normalized

    @classmethod
    def inspect_video(cls, video_path: Union[str, Path]) -> VideoMetadata:
        """Open a supported video, verify it decodes, and read its metadata."""
        path = Path(video_path).expanduser()
        if path.suffix.lower() not in cls.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(cls.SUPPORTED_EXTENSIONS))
            raise VideoInputError(
                f"Unsupported video extension for {path.name}; expected {supported}."
            )
        if not path.exists():
            raise VideoInputError(f"Video file does not exist: {path}")
        if not path.is_file():
            raise VideoInputError(f"Video input is not a file: {path}")

        capture = None
        try:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise VideoInputError(
                    f"OpenCV could not open video file: {path}"
                )

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            reported_frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if width <= 0 or height <= 0:
                raise VideoInputError(
                    f"Video has invalid frame dimensions: {path}"
                )
            if not math.isfinite(fps) or fps <= 0:
                raise VideoInputError(
                    f"Video has an invalid or unavailable frame rate: {path}"
                )
            if (
                not math.isfinite(reported_frames)
                or reported_frames <= 0
            ):
                raise VideoInputError(
                    f"Video has an invalid or unavailable frame count: {path}"
                )
            success, first_frame = capture.read()
            if (
                not success
                or first_frame is None
                or first_frame.size == 0
            ):
                raise VideoInputError(
                    f"Video contains no decodable frames: {path}"
                )
            frame_count = int(round(reported_frames))
            return VideoMetadata(
                path=path.resolve(),
                frame_width=width,
                frame_height=height,
                frame_rate_fps=fps,
                frame_count=frame_count,
                duration_seconds=frame_count / fps,
            )
        except cv2.error as error:
            raise VideoInputError(
                f"OpenCV failed while inspecting {path}: {error}"
            ) from error
        finally:
            if capture is not None:
                capture.release()
