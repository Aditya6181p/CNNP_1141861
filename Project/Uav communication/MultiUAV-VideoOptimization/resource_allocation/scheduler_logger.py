"""CSV and comparison-plot output for traditional scheduler experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .scheduler_comparison import SchedulerComparison


class SchedulerComparisonLogger:
    """Persist detailed scheduling traces and aggregate comparisons."""

    @staticmethod
    def save_csvs(
        comparison: SchedulerComparison,
        output_dir: Path,
    ) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        tables = {
            "per_step": (
                "traditional_scheduler_results.csv",
                comparison.scheduling_results,
            ),
            "summary": (
                "traditional_scheduler_performance_summary.csv",
                comparison.performance_summary,
            ),
            "per_uav": (
                "traditional_scheduler_per_uav_metrics.csv",
                comparison.per_uav_summary,
            ),
            "throughput_over_time": (
                "traditional_scheduler_throughput_over_time.csv",
                comparison.throughput_over_time,
            ),
        }
        paths: dict[str, Path] = {}
        for key, (filename, frame) in tables.items():
            path = output_dir / filename
            frame.to_csv(path, index=False)
            paths[key] = path
        return paths

    @staticmethod
    def save_plots(
        comparison: SchedulerComparison,
        output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = comparison.performance_summary
        per_uav = comparison.per_uav_summary
        algorithm_order = summary["algorithm"].tolist()
        paths: list[Path] = []

        total_throughput_path = output_dir / "scheduler_total_throughput.png"
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.bar(
            summary["algorithm"],
            summary["mean_system_throughput_mbps"],
            color=["tab:blue", "tab:orange", "tab:green"],
        )
        axis.set(
            title="Mean Total System Throughput by Scheduler",
            xlabel="Scheduler",
            ylabel="Mean system throughput (Mbps)",
        )
        axis.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(total_throughput_path, dpi=150)
        plt.close(fig)
        paths.append(total_throughput_path)

        average_throughput_path = (
            output_dir / "scheduler_average_throughput_per_uav.png"
        )
        uav_ids = sorted(per_uav["uav_id"].unique())
        positions = np.arange(len(uav_ids))
        bar_width = 0.8 / len(algorithm_order)
        fig, axis = plt.subplots(
            figsize=(max(9, 0.8 * len(uav_ids)), 5)
        )
        for index, algorithm in enumerate(algorithm_order):
            algorithm_rows = per_uav[
                per_uav["algorithm"] == algorithm
            ].set_index("uav_id")
            values = algorithm_rows.reindex(uav_ids)[
                "average_throughput_mbps"
            ].to_numpy()
            offset = (index - (len(algorithm_order) - 1) / 2.0) * bar_width
            axis.bar(positions + offset, values, bar_width, label=algorithm)
        axis.set(
            title="Average Throughput per UAV",
            xlabel="UAV",
            ylabel="Average throughput (Mbps)",
        )
        axis.set_xticks(positions, labels=uav_ids)
        axis.grid(axis="y", alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(average_throughput_path, dpi=150)
        plt.close(fig)
        paths.append(average_throughput_path)

        fairness_path = output_dir / "scheduler_jain_fairness.png"
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.bar(
            summary["algorithm"],
            summary["jain_fairness_index"],
            color=["tab:blue", "tab:orange", "tab:green"],
        )
        axis.set(
            title="Jain's Fairness Index by Scheduler",
            xlabel="Scheduler",
            ylabel="Jain's fairness index",
        )
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fairness_path, dpi=150)
        plt.close(fig)
        paths.append(fairness_path)

        allocation_path = output_dir / "scheduler_rb_allocation_comparison.png"
        fig, axis = plt.subplots(
            figsize=(max(9, 0.8 * len(uav_ids)), 5)
        )
        for index, algorithm in enumerate(algorithm_order):
            algorithm_rows = per_uav[
                per_uav["algorithm"] == algorithm
            ].set_index("uav_id")
            values = algorithm_rows.reindex(uav_ids)[
                "average_allocated_rbs"
            ].to_numpy()
            offset = (index - (len(algorithm_order) - 1) / 2.0) * bar_width
            axis.bar(positions + offset, values, bar_width, label=algorithm)
        axis.set(
            title="Average RB Allocation per UAV",
            xlabel="UAV",
            ylabel="Average allocated RBs",
        )
        axis.set_xticks(positions, labels=uav_ids)
        axis.grid(axis="y", alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(allocation_path, dpi=150)
        plt.close(fig)
        paths.append(allocation_path)

        throughput_path = output_dir / "scheduler_throughput_over_time.png"
        fig, axis = plt.subplots(figsize=(11, 5))
        for algorithm in algorithm_order:
            rows = comparison.throughput_over_time[
                comparison.throughput_over_time["algorithm"] == algorithm
            ]
            axis.plot(
                rows["time_step"],
                rows["total_system_throughput_mbps"],
                label=algorithm,
                linewidth=1.0,
            )
        axis.set(
            title="Total System Throughput over Time",
            xlabel="Time step",
            ylabel="System throughput (Mbps)",
        )
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(throughput_path, dpi=150)
        plt.close(fig)
        paths.append(throughput_path)
        return paths
