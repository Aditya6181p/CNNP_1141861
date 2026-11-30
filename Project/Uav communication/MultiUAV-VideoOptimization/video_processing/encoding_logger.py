"""Persist Module 7 CSVs and plots under filenames unique to adaptive encoding."""

from pathlib import Path

from .encoding_pipeline import EncodingPipelineOutput
from .encoding_visualizer import ENCODING_PLOT_NAMES, EncodingVisualizer


ENCODING_CSV_NAMES = (
    "adaptive_encoding_results.csv",
    "encoding_profile_history.csv",
    "encoding_per_uav_summary.csv",
)


class EncodingOutputLogger:
    """Write all Module 7 reports without overwriting existing experiments."""

    @staticmethod
    def ensure_output_names_available(output_dir: Path) -> None:
        paths = [
            output_dir / name
            for name in (*ENCODING_CSV_NAMES, *ENCODING_PLOT_NAMES)
        ]
        existing = [str(path) for path in paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing adaptive-encoding reports: "
                + ", ".join(existing)
                + ". Choose a different --output-dir to preserve prior results."
            )

    @staticmethod
    def save_csvs(
        output: EncodingPipelineOutput,
        output_dir: Path,
    ) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        tables = {
            "encoding_results": (
                ENCODING_CSV_NAMES[0],
                output.encoding_results,
            ),
            "profile_history": (
                ENCODING_CSV_NAMES[1],
                output.profile_history,
            ),
            "per_uav_summary": (
                ENCODING_CSV_NAMES[2],
                output.per_uav_summary,
            ),
        }
        paths = [output_dir / filename for filename, _ in tables.values()]
        existing = [str(path) for path in paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing adaptive-encoding CSVs: "
                + ", ".join(existing)
            )
        saved = {}
        for key, (filename, frame) in tables.items():
            path = output_dir / filename
            frame.to_csv(path, index=False)
            saved[key] = path
        return saved

    @staticmethod
    def save_plots(
        output: EncodingPipelineOutput,
        output_dir: Path,
    ) -> list[Path]:
        return EncodingVisualizer.save_plots(
            output.encoding_results,
            output.profile_history,
            output_dir,
        )
