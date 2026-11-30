"""Sample, resize, and convert video frames for feature analysis."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2
import numpy as np

from .video_loader import VideoInputError, VideoMetadata


class VideoProcessingError(RuntimeError):
    """Raised when frames cannot be decoded or prepared for analysis."""


@dataclass(frozen=True)
class ExtractedFrame:
    """A sampled frame with its source frame number and timestamp."""

    frame_number: int
    timestamp_seconds: float
    bgr_frame: np.ndarray
    gray_frame: np.ndarray


class FrameExtractor:
    """Read sequentially and yield every Nth frame in BGR and grayscale."""

    def __init__(
        self,
        sample_every_n_frames: int = 3,
        resize_width: Optional[int] = 320,
    ) -> None:
        if not isinstance(sample_every_n_frames, int) or sample_every_n_frames <= 0:
            raise ValueError("sample_every_n_frames must be a positive integer.")
        if resize_width is not None and (
            not isinstance(resize_width, int) or resize_width <= 0
        ):
            raise ValueError("resize_width must be a positive integer or None.")
        self.sample_every_n_frames = sample_every_n_frames
        self.resize_width = resize_width

    def iter_samples(
        self,
        video_path: Union[str, Path],
        metadata: VideoMetadata,
    ) -> Iterator[ExtractedFrame]:
        """Yield sampled frames; timestamps use the source frame rate."""
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise VideoInputError(f"OpenCV could not reopen video: {video_path}")

        frame_number = 0
        decoded_count = 0
        try:
            while True:
                try:
                    success, frame = capture.read()
                except cv2.error as error:
                    raise VideoProcessingError(
                        f"OpenCV failed decoding {video_path}: {error}"
                    ) from error
                if not success or frame is None:
                    break
                decoded_count += 1
                if frame_number % self.sample_every_n_frames == 0:
                    prepared = self._resize(frame)
                    gray = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)
                    yield ExtractedFrame(
                        frame_number=frame_number,
                        timestamp_seconds=(
                            frame_number / metadata.frame_rate_fps
                        ),
                        bgr_frame=prepared,
                        gray_frame=gray,
                    )
                frame_number += 1
        finally:
            capture.release()

        if decoded_count == 0:
            raise VideoProcessingError(
                f"No frames could be decoded from {video_path}."
            )

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if self.resize_width is None or frame.shape[1] <= self.resize_width:
            return frame
        scale = self.resize_width / frame.shape[1]
        resized_height = max(1, int(round(frame.shape[0] * scale)))
        return cv2.resize(
            frame,
            (self.resize_width, resized_height),
            interpolation=cv2.INTER_AREA,
        )
