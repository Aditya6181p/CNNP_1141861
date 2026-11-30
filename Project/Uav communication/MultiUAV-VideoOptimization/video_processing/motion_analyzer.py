"""Frame differencing, Farneback optical flow, and motion classification."""

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from .frame_extractor import VideoProcessingError


@dataclass(frozen=True)
class MotionThresholds:
    """Per-source-frame optical-flow magnitude thresholds in pixels/frame."""

    low_max_px_per_frame: float = 0.5
    medium_max_px_per_frame: float = 2.5

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.low_max_px_per_frame)
            or not math.isfinite(self.medium_max_px_per_frame)
            or self.low_max_px_per_frame < 0
            or self.medium_max_px_per_frame <= self.low_max_px_per_frame
        ):
            raise ValueError(
                "Motion thresholds must be finite, non-negative, and increasing."
            )


@dataclass(frozen=True)
class MotionMetrics:
    """Motion measurements between two analysed frames."""

    motion_magnitude_px_per_frame: float
    mean_absolute_frame_difference: float
    flow_visualization_bgr: Optional[np.ndarray]


class MotionAnalyzer:
    """Measure pixel changes and dense optical flow between grayscale frames."""

    def analyze(
        self,
        previous_gray: Optional[np.ndarray],
        current_gray: np.ndarray,
        *,
        frame_gap: int = 1,
    ) -> MotionMetrics:
        if current_gray.ndim != 2 or current_gray.size == 0:
            raise ValueError("current_gray must be a non-empty grayscale image.")
        if frame_gap <= 0:
            raise ValueError("frame_gap must be a positive integer.")
        if previous_gray is None:
            return MotionMetrics(0.0, 0.0, None)
        if previous_gray.shape != current_gray.shape:
            raise ValueError("Previous and current frames must have equal dimensions.")

        difference = cv2.absdiff(previous_gray, current_gray)
        frame_difference = float(np.mean(difference))
        try:
            flow = cv2.calcOpticalFlowFarneback(
                previous_gray,
                current_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
        except cv2.error as error:
            raise VideoProcessingError(
                f"Farneback optical flow failed: {error}"
            ) from error

        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mean_magnitude = float(np.mean(magnitude) / frame_gap)
        flow_visualization = self._flow_to_bgr(magnitude, angle)
        if not (
            math.isfinite(frame_difference)
            and math.isfinite(mean_magnitude)
        ):
            raise VideoProcessingError("Motion analysis produced a non-finite value.")
        return MotionMetrics(
            motion_magnitude_px_per_frame=mean_magnitude,
            mean_absolute_frame_difference=frame_difference,
            flow_visualization_bgr=flow_visualization,
        )

    @staticmethod
    def classify_motion(
        magnitude_px_per_frame: float,
        thresholds: MotionThresholds,
    ) -> str:
        if not math.isfinite(magnitude_px_per_frame) or magnitude_px_per_frame < 0:
            raise ValueError("Motion magnitude must be finite and non-negative.")
        if magnitude_px_per_frame <= thresholds.low_max_px_per_frame:
            return "low"
        if magnitude_px_per_frame <= thresholds.medium_max_px_per_frame:
            return "medium"
        return "high"

    @staticmethod
    def _flow_to_bgr(magnitude: np.ndarray, angle: np.ndarray) -> np.ndarray:
        upper_bound = float(np.percentile(magnitude, 99.0))
        if not math.isfinite(upper_bound) or upper_bound <= 0:
            upper_bound = 1.0
        hsv = np.zeros(
            (magnitude.shape[0], magnitude.shape[1], 3),
            dtype=np.uint8,
        )
        hsv[..., 0] = np.uint8(np.mod(angle * (180.0 / (2.0 * math.pi)), 180))
        hsv[..., 1] = 255
        hsv[..., 2] = np.uint8(
            np.clip(magnitude / upper_bound, 0.0, 1.0) * 255
        )
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
