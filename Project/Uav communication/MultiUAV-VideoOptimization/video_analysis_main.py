"""Run independent per-UAV video motion and scene-complexity analysis."""

import argparse
import sys
from pathlib import Path

from video_processing import (
    MotionThresholds,
    SyntheticVideoGenerator,
    VideoAnalysisLogger,
    VideoAnalysisPipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract motion and spatial-complexity features from UAV videos. "
            "With no --video inputs, labelled synthetic AVI test feeds are generated."
        )
    )
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        metavar="UAV-ID=PATH",
        help="Assign an MP4 or AVI to a UAV; repeat for each feed.",
    )
    parser.add_argument(
        "--sample-every-n-frames",
        type=int,
        default=3,
        help="Analyze every Nth source frame (default: 3).",
    )
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=2.0,
        help="Aggregate sampled frames into this many seconds per feature row.",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=320,
        help="Resize wider frames to this width; use 0 to disable resizing.",
    )
    parser.add_argument(
        "--low-motion-threshold",
        type=float,
        default=0.5,
        help="Upper low-motion threshold in pixels per source frame.",
    )
    parser.add_argument(
        "--high-motion-threshold",
        type=float,
        default=2.5,
        help="Upper medium-motion threshold; larger magnitudes are high motion.",
    )
    parser.add_argument(
        "--synthetic-uavs",
        type=int,
        default=3,
        help="Number of synthetic feeds to create when no --video is supplied.",
    )
    parser.add_argument(
        "--synthetic-frames",
        type=int,
        default=90,
        help="Frame count for generated synthetic feeds.",
    )
    parser.add_argument(
        "--synthetic-fps",
        type=float,
        default=15.0,
        help="Frame rate for generated synthetic feeds.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic-output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "synthetic_video_inputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Destination for the CSV and graph outputs.",
    )
    return parser.parse_args()


def parse_video_assignments(items: list[str]) -> dict[str, Path]:
    feeds: dict[str, Path] = {}
    for item in items:
        uav_id, separator, raw_path = item.partition("=")
        if not separator or not uav_id.strip() or not raw_path.strip():
            raise ValueError(
                f"Invalid --video value {item!r}; expected UAV-ID=PATH."
            )
        uav_id = uav_id.strip()
        if uav_id in feeds:
            raise ValueError(f"UAV ID assigned more than once: {uav_id}")
        feeds[uav_id] = Path(raw_path.strip()).expanduser()
    return feeds


def main() -> int:
    args = parse_args()
    try:
        if args.sample_every_n_frames <= 0:
            raise ValueError("--sample-every-n-frames must be positive.")
        if args.resize_width < 0:
            raise ValueError("--resize-width must be zero or a positive integer.")
        if args.seed < 0:
            raise ValueError("--seed must be non-negative.")
        thresholds = MotionThresholds(
            low_max_px_per_frame=args.low_motion_threshold,
            medium_max_px_per_frame=args.high_motion_threshold,
        )
        video_feeds = parse_video_assignments(args.video)
        video_sources = {}
        if not video_feeds:
            if args.synthetic_uavs <= 0:
                raise ValueError("--synthetic-uavs must be positive.")
            video_feeds = SyntheticVideoGenerator().generate(
                args.synthetic_output_dir,
                num_uavs=args.synthetic_uavs,
                frame_count=args.synthetic_frames,
                frame_rate_fps=args.synthetic_fps,
                seed=args.seed,
            )
            video_sources = {
                uav_id: "synthetic"
                for uav_id in video_feeds
            }
            print(
                "No real video inputs supplied. Processing explicitly labelled "
                f"synthetic test feeds in {args.synthetic_output_dir.resolve()}."
            )
        else:
            video_sources = {uav_id: "real" for uav_id in video_feeds}

        pipeline = VideoAnalysisPipeline(
            sample_every_n_frames=args.sample_every_n_frames,
            interval_seconds=args.interval_seconds,
            resize_width=(
                None if args.resize_width == 0 else args.resize_width
            ),
            low_motion_threshold=thresholds.low_max_px_per_frame,
            high_motion_threshold=thresholds.medium_max_px_per_frame,
        )
        output = pipeline.analyze(
            video_feeds,
            video_sources=video_sources,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        csv_paths = VideoAnalysisLogger.save_csvs(output, args.output_dir)
        plot_paths = VideoAnalysisLogger.save_plots(output, args.output_dir)

        for _, row in output.processing_summary.iterrows():
            if row["status"] == "error":
                print(
                    f"Skipped {row['uav_id']} ({row['video_filename']}): "
                    f"{row['error_message']}",
                    file=sys.stderr,
                )
            else:
                source_label = (
                    "SYNTHETIC TEST"
                    if row["is_synthetic"]
                    else "video input"
                )
                print(
                    f"{row['uav_id']} [{source_label}]: "
                    f"{row['frame_count']} frames, "
                    f"{row['frame_rate_fps']:.3f} FPS, "
                    f"{row['resolution']}, "
                    f"{row['sampled_frame_count']} analyzed samples."
                )
        for name, path in csv_paths.items():
            print(f"{name.replace('_', ' ').capitalize()} CSV: {path.resolve()}")
        for path in plot_paths:
            print(f"Plot: {path.resolve()}")
        return 0 if (output.processing_summary["status"] == "ok").any() else 1
    except (OSError, ValueError, RuntimeError, ArithmeticError) as error:
        print(f"Video analysis failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
