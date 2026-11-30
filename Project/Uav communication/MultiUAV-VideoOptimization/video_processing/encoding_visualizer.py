"""Create adaptive-encoding figures without changing Module 1-6 plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import pandas as pd


ENCODING_PLOT_NAMES = (
    "target_vs_actual_bitrate.png",
    "selected_resolution_by_uav.png",
    "original_vs_encoded_file_size.png",
    "achieved_bitrate_by_uav.png",
)


class EncodingVisualizer:
    """Render comparison plots from encoding output tables."""

    @classmethod
    def save_plots(
        cls,
        results: pd.DataFrame,
        profile_history: pd.DataFrame,
        output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = [output_dir / name for name in ENCODING_PLOT_NAMES]
        cls._assert_new_paths(paths)
        encoded = (
            results[results["status"] == "encoded"]
            if not results.empty
            else results
        )
        cls._plot_target_actual_bitrate(encoded, paths[0])
        cls._plot_resolution(profile_history, paths[1])
        cls._plot_file_sizes(encoded, paths[2])
        cls._plot_achieved_bitrate(encoded, paths[3])
        return paths

    @staticmethod
    def _assert_new_paths(paths: list[Path]) -> None:
        existing = [str(path) for path in paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing encoding graphs: "
                + ", ".join(existing)
                + ". Choose a different --output-dir to preserve prior results."
            )

    @staticmethod
    def _empty_plot(axis: Axes, message: str) -> None:
        axis.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_axis_off()

    @classmethod
    def _plot_target_actual_bitrate(
        cls,
        encoded: pd.DataFrame,
        path: Path,
    ) -> None:
        figure, axis = plt.subplots(figsize=(8, 5))
        if encoded.empty:
            cls._empty_plot(axis, "No segments were encoded.")
        else:
            for uav_id, group in encoded.groupby("uav_id", sort=True):
                axis.scatter(
                    group["target_bitrate_mbps"],
                    group["actual_average_bitrate_mbps"],
                    label=uav_id,
                    alpha=0.8,
                )
            maximum = max(
                float(encoded["target_bitrate_mbps"].max()),
                float(encoded["actual_average_bitrate_mbps"].max()),
            )
            axis.plot([0, maximum], [0, maximum], "k--", alpha=0.5)
            axis.set_xlabel("Target encoding bitrate (Mbps)")
            axis.set_ylabel("Measured average output bitrate (Mbps)")
            axis.set_title("Target versus measured average output bitrate")
            axis.grid(True, alpha=0.3)
            axis.legend(title="UAV")
        figure.tight_layout()
        figure.savefig(path, dpi=160)
        plt.close(figure)

    @classmethod
    def _plot_resolution(
        cls,
        history: pd.DataFrame,
        path: Path,
    ) -> None:
        figure, axis = plt.subplots(figsize=(9, 5))
        selected = history.dropna(subset=["output_width", "output_height"])
        if selected.empty:
            cls._empty_plot(axis, "No encoding profiles were selected.")
        else:
            selected = selected.copy()
            selected["selected_resolution"] = (
                selected["output_width"].astype(int).astype(str)
                + "x"
                + selected["output_height"].astype(int).astype(str)
            )
            pivot = selected.pivot(
                index="uav_id",
                columns="segment_start_seconds",
                values="selected_resolution",
            ).sort_index()
            resolutions = sorted(
                selected["selected_resolution"].unique(),
                key=lambda resolution: (
                    int(resolution.split("x")[0])
                    * int(resolution.split("x")[1])
                ),
            )
            resolution_codes = {
                resolution: index + 1
                for index, resolution in enumerate(resolutions)
            }
            values = pivot.apply(
                lambda column: column.map(resolution_codes)
            ).to_numpy(dtype=float)
            image = axis.imshow(
                values,
                aspect="auto",
                interpolation="nearest",
                cmap="viridis",
            )
            axis.set_yticks(range(len(pivot.index)), labels=pivot.index)
            axis.set_xticks(
                range(len(pivot.columns)),
                labels=[f"{float(value):g}s" for value in pivot.columns],
            )
            for row_index in range(len(pivot.index)):
                for column_index in range(len(pivot.columns)):
                    label = pivot.iloc[row_index, column_index]
                    if pd.notna(label):
                        axis.text(
                            column_index,
                            row_index,
                            label,
                            ha="center",
                            va="center",
                            color="white",
                            fontsize=8,
                        )
            axis.set_xlabel("Video segment start")
            axis.set_ylabel("UAV")
            axis.set_title("Selected output resolution per UAV and segment")
            colorbar = figure.colorbar(
                image,
                ax=axis,
                ticks=list(resolution_codes.values()),
            )
            colorbar.ax.set_yticklabels(resolutions)
        figure.tight_layout()
        figure.savefig(path, dpi=160)
        plt.close(figure)

    @classmethod
    def _plot_file_sizes(
        cls,
        encoded: pd.DataFrame,
        path: Path,
    ) -> None:
        figure, axis = plt.subplots(figsize=(9, 5))
        if encoded.empty:
            cls._empty_plot(axis, "No encoded files were available.")
        else:
            sizes = encoded.groupby("uav_id", sort=True).agg(
                original_bytes=("original_file_size_bytes", "first"),
                encoded_bytes=("encoded_file_size_bytes", "sum"),
            )
            sizes[["original_bytes", "encoded_bytes"]].plot(
                kind="bar",
                ax=axis,
                color=["#7F7F7F", "#70AD47"],
            )
            axis.set_xlabel("UAV")
            axis.set_ylabel("File size (bytes)")
            axis.set_title("Original video size and encoded segment size")
            axis.tick_params(axis="x", rotation=0)
            axis.grid(axis="y", alpha=0.3)
            axis.legend(["Original source", "Encoded segments"])
        figure.tight_layout()
        figure.savefig(path, dpi=160)
        plt.close(figure)

    @classmethod
    def _plot_achieved_bitrate(
        cls,
        encoded: pd.DataFrame,
        path: Path,
    ) -> None:
        figure, axis = plt.subplots(figsize=(9, 5))
        if encoded.empty:
            cls._empty_plot(axis, "No encoded segments were available.")
        else:
            grouped = encoded.groupby("uav_id", sort=True)
            uav_ids = list(grouped.groups)
            means = grouped["actual_average_bitrate_mbps"].mean()
            standard_deviations = grouped[
                "actual_average_bitrate_mbps"
            ].std().fillna(0.0)
            axis.bar(
                uav_ids,
                means.reindex(uav_ids).values,
                yerr=standard_deviations.reindex(uav_ids).values,
                capsize=4,
                color="#ED7D31",
            )
            axis.set_xlabel("UAV")
            axis.set_ylabel("Measured average output bitrate (Mbps)")
            axis.set_title("Achieved encoded bitrate by UAV")
            axis.grid(axis="y", alpha=0.3)
        figure.tight_layout()
        figure.savefig(path, dpi=160)
        plt.close(figure)
