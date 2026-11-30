"""CSV and plot output for resource-allocation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


class AllocationResultLogger:
    """Persist allocation tables and the Module 3 summary graphs."""

    REQUIRED_COLUMNS = (
        "time_step",
        "uav_id",
        "cqi",
        "available_channel_rate_mbps",
        "allocated_rbs",
        "expected_data_rate_mbps",
        "total_available_rbs",
    )

    @classmethod
    def _validate_results(cls, results: pd.DataFrame) -> None:
        missing_columns = [
            column for column in cls.REQUIRED_COLUMNS if column not in results
        ]
        if missing_columns:
            raise ValueError(
                "Allocation results are missing required columns: "
                + ", ".join(missing_columns)
            )
        if results.empty:
            raise ValueError("Allocation results must contain at least one row.")

    @classmethod
    def save_csv(cls, results: pd.DataFrame, csv_path: Path) -> Path:
        """Write allocation rows to CSV and return the resolved output path."""
        cls._validate_results(results)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(csv_path, index=False)
        return csv_path

    @classmethod
    def save_plots(
        cls,
        results: pd.DataFrame,
        output_dir: Path,
    ) -> list[Path]:
        """Save RB allocation, pool utilization, and expected-rate plots."""
        cls._validate_results(results)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []

        allocation_path = output_dir / "rb_allocation_per_uav.png"
        fig, axis = plt.subplots(figsize=(11, 5))
        for uav_id, group in results.groupby("uav_id", sort=True):
            axis.plot(
                group["time_step"],
                group["allocated_rbs"],
                label=uav_id,
                linewidth=1.0,
            )
        axis.set(
            title="Resource Block Allocation per UAV",
            xlabel="Time step",
            ylabel="Allocated RBs",
        )
        axis.grid(True, alpha=0.3)
        axis.legend(ncol=2, fontsize="small")
        fig.tight_layout()
        fig.savefig(allocation_path, dpi=150)
        plt.close(fig)
        paths.append(allocation_path)

        utilization_path = output_dir / "rb_utilization.png"
        totals = results.groupby("time_step", sort=True).agg(
            allocated_rbs=("allocated_rbs", "sum"),
            total_available_rbs=("total_available_rbs", "first"),
        )
        utilization_percent = (
            100.0 * totals["allocated_rbs"] / totals["total_available_rbs"]
        )
        fig, axis = plt.subplots(figsize=(11, 5))
        axis.plot(
            totals.index,
            utilization_percent,
            color="tab:purple",
            linewidth=1.2,
        )
        axis.set(
            title="Total Resource Block Utilization",
            xlabel="Time step",
            ylabel="RB pool used (%)",
        )
        axis.set_ylim(0, 100)
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(utilization_path, dpi=150)
        plt.close(fig)
        paths.append(utilization_path)

        rate_path = output_dir / "expected_data_rate_per_uav.png"
        fig, axis = plt.subplots(figsize=(11, 5))
        for uav_id, group in results.groupby("uav_id", sort=True):
            axis.plot(
                group["time_step"],
                group["expected_data_rate_mbps"],
                label=uav_id,
                linewidth=1.0,
            )
        axis.set(
            title="Expected Data Rate per UAV After RB Allocation",
            xlabel="Time step",
            ylabel="Expected data rate (Mbps)",
        )
        axis.grid(True, alpha=0.3)
        axis.legend(ncol=2, fontsize="small")
        fig.tight_layout()
        fig.savefig(rate_path, dpi=150)
        plt.close(fig)
        paths.append(rate_path)
        return paths
