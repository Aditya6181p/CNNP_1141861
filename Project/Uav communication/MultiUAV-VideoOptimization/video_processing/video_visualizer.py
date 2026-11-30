"""Plot motion, complexity, classifications, and selected optical flow."""

from math import ceil
from pathlib import Path
from typing import Mapping

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from .pipeline import FlowVisualization


class VideoVisualizer:
    """Create video-analysis plots without altering other project graphs."""

    MOTION_CLASSES = ("low", "medium", "high")

    @classmethod
    def save_plots(
        cls,
        interval_features: pd.DataFrame,
        flow_visualizations: Mapping[str, FlowVisualization],
        output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        paths.append(
            cls._save_motion_plot(
                interval_features,
                output_dir / "video_motion_intensity_over_time.png",
            )
        )
        paths.append(
            cls._save_complexity_plot(
                interval_features,
                output_dir / "video_scene_complexity_comparison.png",
            )
        )
        paths.append(
            cls._save_classification_plot(
                interval_features,
                output_dir / "video_motion_classification_distribution.png",
            )
        )
        paths.append(
            cls._save_difference_plot(
                interval_features,
                output_dir / "video_frame_difference_comparison.png",
            )
        )
        paths.append(
            cls._save_flow_plot(
                flow_visualizations,
                output_dir / "video_optical_flow_visualization.png",
            )
        )
        return paths

    @classmethod
    def _save_motion_plot(cls, features: pd.DataFrame, path: Path) -> Path:
        fig, axis = plt.subplots(figsize=(11, 5))
        if features.empty:
            cls._show_no_data(axis)
        else:
            for uav_id, group in features.groupby("uav_id", sort=True):
                axis.plot(
                    group["timestamp_seconds"],
                    group["motion_magnitude_px_per_frame"],
                    marker=".",
                    linewidth=1.2,
                    label=uav_id,
                )
            axis.set_ylabel("Mean flow magnitude (pixels/source frame)")
            axis.legend(ncol=2, fontsize="small")
        axis.set(
            title="Motion Intensity over Time by UAV Feed",
            xlabel="Video time (seconds)",
        )
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        return cls._save(fig, path)

    @classmethod
    def _save_complexity_plot(cls, features: pd.DataFrame, path: Path) -> Path:
        fig, axis = plt.subplots(figsize=(9, 5))
        if features.empty:
            cls._show_no_data(axis)
        else:
            grouped = features.groupby("uav_id", sort=True)[
                "scene_complexity_score"
            ]
            ids = list(grouped.mean().index)
            means = grouped.mean().reindex(ids)
            deviations = grouped.std().reindex(ids).fillna(0.0)
            axis.bar(
                ids,
                means,
                yerr=deviations,
                capsize=4,
                color="tab:purple",
                alpha=0.8,
            )
            axis.set_ylabel("Spatial complexity proxy (0-1)")
            axis.set_ylim(0, 1)
        axis.set(
            title="Scene Complexity Comparison across UAV Feeds",
            xlabel="UAV ID",
        )
        axis.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        return cls._save(fig, path)

    @classmethod
    def _save_classification_plot(
        cls,
        features: pd.DataFrame,
        path: Path,
    ) -> Path:
        fig, axis = plt.subplots(figsize=(9, 5))
        if features.empty:
            cls._show_no_data(axis)
        else:
            counts = pd.crosstab(
                features["uav_id"],
                features["motion_classification"],
            ).reindex(columns=cls.MOTION_CLASSES, fill_value=0)
            counts.plot(
                kind="bar",
                stacked=True,
                ax=axis,
                color=("tab:green", "tab:orange", "tab:red"),
            )
            axis.set_ylabel("Analyzed intervals")
            axis.legend(title="Motion class")
        axis.set(
            title="Motion Classification Distribution",
            xlabel="UAV ID",
        )
        axis.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        return cls._save(fig, path)

    @classmethod
    def _save_difference_plot(cls, features: pd.DataFrame, path: Path) -> Path:
        fig, axis = plt.subplots(figsize=(11, 5))
        if features.empty:
            cls._show_no_data(axis)
        else:
            for uav_id, group in features.groupby("uav_id", sort=True):
                axis.plot(
                    group["timestamp_seconds"],
                    group["mean_absolute_frame_difference"],
                    marker=".",
                    linewidth=1.2,
                    label=uav_id,
                )
            axis.set_ylabel("Mean absolute grayscale difference (0-255)")
            axis.legend(ncol=2, fontsize="small")
        axis.set(
            title="Frame-Difference Comparison by UAV Feed",
            xlabel="Video time (seconds)",
        )
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        return cls._save(fig, path)

    @classmethod
    def _save_flow_plot(
        cls,
        flow_visualizations: Mapping[str, FlowVisualization],
        path: Path,
    ) -> Path:
        entries = list(flow_visualizations.values())
        if not entries:
            fig, axis = plt.subplots(figsize=(8, 4))
            cls._show_no_data(axis)
            axis.set_title("Optical Flow (no valid frames)")
            fig.tight_layout()
            return cls._save(fig, path)

        columns = min(3, len(entries))
        rows = ceil(len(entries) / columns)
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(5 * columns, 3.8 * rows),
            squeeze=False,
        )
        for axis, entry in zip(axes.flat, entries):
            image_rgb = cv2.cvtColor(entry.image_bgr, cv2.COLOR_BGR2RGB)
            axis.imshow(image_rgb)
            axis.set_title(
                f"{entry.uav_id}: {entry.video_filename}\n"
                f"frame {entry.frame_number}"
            )
            axis.axis("off")
        for axis in list(axes.flat)[len(entries):]:
            axis.axis("off")
        fig.suptitle("Farneback Optical Flow (hue: direction, brightness: magnitude)")
        fig.tight_layout()
        return cls._save(fig, path)

    @staticmethod
    def _show_no_data(axis) -> None:
        axis.text(
            0.5,
            0.5,
            "No valid video frames to plot",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_axis_off()

    @staticmethod
    def _save(fig: plt.Figure, path: Path) -> Path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
