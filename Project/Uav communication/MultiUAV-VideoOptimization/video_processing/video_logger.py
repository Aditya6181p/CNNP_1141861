"""Persist video-analysis tables and visualizations under dedicated names."""

from pathlib import Path

from .pipeline import VideoAnalysisOutput
from .video_visualizer import VideoVisualizer


class VideoAnalysisLogger:
    """Save video features without touching existing simulation outputs."""

    @staticmethod
    def save_csvs(output: VideoAnalysisOutput, output_dir: Path) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        tables = {
            "frame_analysis": (
                "video_analysis_results.csv",
                output.frame_results,
            ),
            "uav_features": (
                "uav_video_features.csv",
                output.interval_features,
            ),
            "summary": (
                "video_processing_summary.csv",
                output.processing_summary,
            ),
        }
        paths = {}
        for key, (filename, frame) in tables.items():
            path = output_dir / filename
            frame.to_csv(path, index=False)
            paths[key] = path
        return paths

    @staticmethod
    def save_plots(output: VideoAnalysisOutput, output_dir: Path) -> list[Path]:
        return VideoVisualizer.save_plots(
            output.interval_features,
            output.flow_visualizations,
            output_dir,
        )
