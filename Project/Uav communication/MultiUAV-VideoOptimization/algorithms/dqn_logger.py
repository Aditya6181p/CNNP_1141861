"""Persist extended DQN experiment tables and plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


class DQNLogger:
    """Write extended outputs under names that preserve earlier experiment files."""

    @staticmethod
    def save_training_history(
        training_history: pd.DataFrame,
        output_dir: Path,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "dqn_extended_training_history.csv"
        training_history.to_csv(path, index=False)
        return path

    @staticmethod
    def save_evaluation(
        evaluation_results: pd.DataFrame,
        performance_summary: pd.DataFrame,
        per_uav_metrics: pd.DataFrame,
        output_dir: Path,
    ) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        tables = {
            "evaluation": (
                "dqn_extended_evaluation.csv",
                evaluation_results,
            ),
            "performance": (
                "dqn_extended_performance_summary.csv",
                performance_summary,
            ),
            "per_uav": (
                "dqn_extended_per_uav_metrics.csv",
                per_uav_metrics,
            ),
        }
        paths = {}
        for key, (filename, frame) in tables.items():
            path = output_dir / filename
            frame.to_csv(path, index=False)
            paths[key] = path
        return paths

    @staticmethod
    def save_plots(
        training_history: pd.DataFrame,
        evaluation_results: pd.DataFrame,
        performance_summary: pd.DataFrame,
        output_dir: Path,
    ) -> list[Path]:
        del evaluation_results
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        fig, axis = plt.subplots(figsize=(10, 5))
        axis.plot(
            training_history["episode"],
            training_history["episode_reward"],
            color="tab:purple",
            alpha=0.35,
            linewidth=0.8,
            label="Episode reward",
        )
        axis.plot(
            training_history["episode"],
            training_history["reward_moving_average"],
            color="tab:blue",
            linewidth=1.8,
            label="Moving average",
        )
        axis.set(
            title="DQN Reward Convergence",
            xlabel="Episode",
            ylabel="Cumulative episode reward",
        )
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.tight_layout()
        paths.append(
            DQNLogger._save_figure(fig, output_dir / "dqn_reward_convergence.png")
        )

        fig, axis = plt.subplots(figsize=(10, 5))
        axis.plot(
            training_history["episode"],
            training_history["training_loss"],
            color="tab:red",
            linewidth=1.0,
        )
        axis.set(
            title="DQN Training Loss",
            xlabel="Episode",
            ylabel="Mean Bellman MSE loss",
        )
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        paths.append(
            DQNLogger._save_figure(fig, output_dir / "dqn_extended_loss.png")
        )

        fig, axis = plt.subplots(figsize=(10, 5))
        axis.plot(
            training_history["episode"],
            training_history["epsilon"],
            label="At episode start",
            color="tab:orange",
        )
        axis.plot(
            training_history["episode"],
            training_history["epsilon_after_decay"],
            label="After decay",
            color="tab:green",
            linestyle="--",
        )
        axis.set(
            title="DQN Epsilon-Greedy Exploration Decay",
            xlabel="Episode",
            ylabel="Epsilon",
        )
        axis.set_ylim(0, 1)
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.tight_layout()
        paths.append(
            DQNLogger._save_figure(fig, output_dir / "dqn_extended_epsilon.png")
        )

        paths.append(DQNLogger.save_comparison_plot(performance_summary, output_dir))
        return paths

    @staticmethod
    def save_comparison_plot(
        performance_summary: pd.DataFrame,
        output_dir: Path,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        algorithms = performance_summary["algorithm"].tolist()
        positions = list(range(len(algorithms)))
        fig, throughput_axis = plt.subplots(figsize=(11, 6))
        throughput_axis.bar(
            positions,
            performance_summary["mean_system_throughput_mbps_mean"],
            yerr=performance_summary[
                "mean_system_throughput_mbps_std"
            ].fillna(0.0),
            capsize=4,
            color="tab:blue",
            alpha=0.8,
            label="Throughput (mean and SD)",
        )
        throughput_axis.set(
            title="DQN and Traditional Scheduler Comparison",
            xlabel="Algorithm",
            ylabel="Mean system throughput (Mbps)",
        )
        throughput_axis.set_xticks(positions, labels=algorithms)
        fairness_axis = throughput_axis.twinx()
        fairness_axis.errorbar(
            positions,
            performance_summary["jain_fairness_index_mean"],
            yerr=performance_summary["jain_fairness_index_std"].fillna(0.0),
            color="tab:orange",
            marker="o",
            capsize=4,
            label="Fairness (mean and SD)",
        )
        fairness_axis.set_ylabel("Jain fairness index")
        fairness_axis.set_ylim(0, 1)
        throughput_axis.grid(axis="y", alpha=0.3)
        handles1, labels1 = throughput_axis.get_legend_handles_labels()
        handles2, labels2 = fairness_axis.get_legend_handles_labels()
        throughput_axis.legend(handles1 + handles2, labels1 + labels2, loc="best")
        fig.tight_layout()
        return DQNLogger._save_figure(
            fig,
            output_dir / "dqn_extended_comparison.png",
        )

    @staticmethod
    def _save_figure(fig: plt.Figure, path: Path) -> Path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
