"""Generate labelled synthetic test feeds when no real videos are supplied."""

import math
from pathlib import Path
from typing import Union

import cv2
import numpy as np

from .frame_extractor import VideoProcessingError


class SyntheticVideoGenerator:
    """Create reproducible AVI test patterns; these are not UAV recordings."""

    def generate(
        self,
        output_dir: Union[str, Path],
        *,
        num_uavs: int = 3,
        frame_count: int = 90,
        frame_rate_fps: float = 15.0,
        width: int = 320,
        height: int = 240,
        seed: int = 42,
    ) -> dict[str, Path]:
        if num_uavs <= 0 or frame_count <= 1:
            raise ValueError("num_uavs must be positive and frame_count must exceed 1.")
        if (
            not math.isfinite(frame_rate_fps)
            or frame_rate_fps <= 0
            or width <= 64
            or height <= 64
        ):
            raise ValueError("Synthetic video dimensions and frame rate are invalid.")
        if seed < 0:
            raise ValueError("seed must be non-negative.")

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        feeds = {}
        speeds = (0.25, 1.5, 4.0)
        rng = np.random.default_rng(seed)
        fps_token = format(frame_rate_fps, "g").replace(".", "p")
        for index in range(num_uavs):
            uav_id = f"UAV-{index + 1:02d}"
            path = destination / (
                f"synthetic_{uav_id}_{frame_count}f_{fps_token}fps_"
                f"{width}x{height}_seed{seed}.avi"
            )
            if not path.exists():
                self._write_feed(
                    path,
                    uav_id=uav_id,
                    speed_px_per_frame=speeds[index % len(speeds)],
                    frame_count=frame_count,
                    frame_rate_fps=frame_rate_fps,
                    width=width,
                    height=height,
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
            feeds[uav_id] = path
        return feeds

    @staticmethod
    def _write_feed(
        path: Path,
        *,
        uav_id: str,
        speed_px_per_frame: float,
        frame_count: int,
        frame_rate_fps: float,
        width: int,
        height: int,
        seed: int,
    ) -> None:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            frame_rate_fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise VideoProcessingError(
                f"OpenCV could not create synthetic test video: {path}"
            )

        rng = np.random.default_rng(seed)
        coarse_texture = rng.integers(
            25,
            215,
            size=(max(8, height // 8), max(8, width // 8)),
            dtype=np.uint8,
        )
        base = cv2.resize(
            coarse_texture,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        for x_pos in range(0, width, 40):
            cv2.line(base, (x_pos, 0), (x_pos, height - 1), 230, 1)
        for y_pos in range(0, height, 40):
            cv2.line(base, (0, y_pos), (width - 1, y_pos), 15, 1)
        accent = tuple(
            int(value) for value in rng.integers(80, 240, size=3)
        )
        phase = float(rng.uniform(0.0, math.pi * 2.0))
        try:
            for frame_number in range(frame_count):
                translation = int(round(frame_number * speed_px_per_frame))
                transform = np.float32([[1, 0, translation], [0, 1, 0]])
                frame_gray = cv2.warpAffine(
                    base,
                    transform,
                    (width, height),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_WRAP,
                )
                frame = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

                y_pos = 120 + int(
                    24 * math.sin(frame_number * 0.06 + phase)
                )
                cv2.circle(
                    frame,
                    (
                        int(
                            (width // 3 + frame_number * speed_px_per_frame)
                            % width
                        ),
                        y_pos,
                    ),
                    22,
                    accent,
                    thickness=-1,
                )
                cv2.putText(
                    frame,
                    f"SYNTHETIC TEST - {uav_id}",
                    (8, height - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "NOT REAL SURVEILLANCE FOOTAGE",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
                writer.write(frame)
        except cv2.error as error:
            raise VideoProcessingError(
                f"OpenCV failed generating synthetic video {path}: {error}"
            ) from error
        finally:
            writer.release()
