"""Simple spatial-complexity and brightness measurements."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SceneFeatures:
    """Non-semantic image statistics for one grayscale frame."""

    scene_complexity_score: float
    normalized_entropy: float
    edge_density: float
    mean_brightness_0_255: float


class SceneComplexityAnalyzer:
    """Estimate texture complexity using grayscale entropy and edge density.

    This image-statistics proxy does not perform object recognition or semantic
    scene understanding. The score is a weighted combination of normalized
    Shannon entropy (75%) and Canny edge density (25%), bounded to [0, 1].
    """

    def analyze(self, gray_frame: np.ndarray) -> SceneFeatures:
        if gray_frame.ndim != 2 or gray_frame.size == 0:
            raise ValueError("gray_frame must be a non-empty grayscale image.")

        histogram = np.bincount(
            gray_frame.reshape(-1),
            minlength=256,
        ).astype(np.float64)
        probabilities = histogram / histogram.sum()
        nonzero_probabilities = probabilities[probabilities > 0]
        entropy_bits = float(
            -np.sum(nonzero_probabilities * np.log2(nonzero_probabilities))
        )
        normalized_entropy = float(np.clip(entropy_bits / 8.0, 0.0, 1.0))

        edges = cv2.Canny(gray_frame, threshold1=100, threshold2=200)
        edge_density = float(np.count_nonzero(edges) / edges.size)
        complexity = float(
            np.clip(
                0.75 * normalized_entropy + 0.25 * edge_density,
                0.0,
                1.0,
            )
        )
        brightness = float(np.mean(gray_frame))
        return SceneFeatures(
            scene_complexity_score=complexity,
            normalized_entropy=normalized_entropy,
            edge_density=edge_density,
            mean_brightness_0_255=brightness,
        )
