"""Run Module 7 adaptive FFmpeg encoding on existing video/network results."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from video_processing.encoding_logger import EncodingOutputLogger
from video_processing.encoding_pipeline import AdaptiveEncodingPipeline
from video_processing.encoding_profiles import load_encoding_profiles
from video_processing.ffmpeg_encoder import FFmpegEncoder
from video_processing.network_conditions import load_network_conditions


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_ENCODING_RUN_DIR = DEFAULT_RESULTS_DIR / "adaptive_encoding_run_02"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Encode Module 6 UAV video intervals using capacity-aligned "
            "Module 3/4/5 network results. Encoding bitrate is not delivered "
            "wireless bitrate."
        )
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "uav_video_features.csv",
        help="Module 6 interval feature CSV.",
    )
    parser.add_argument(
        "--video-summary-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "video_processing_summary.csv",
        help="Module 6 per-UAV source-video summary CSV.",
    )
    parser.add_argument(
        "--network-csv",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "resource_allocation_results.csv",
        help=(
            "Per-UAV, per-step network CSV; allocation-aware expected rates "
            "are preferred when available."
        ),
    )
    parser.add_argument(
        "--algorithm",
        help="Select an algorithm if the network CSV contains multiple algorithms.",
    )
    parser.add_argument(
        "--network-seed",
        type=int,
        help="Select a seed if the network CSV contains multiple evaluation seeds.",
    )
    parser.add_argument(
        "--codec",
        choices=("h264", "h265"),
        default="h264",
        help="FFmpeg encoder to use (default: H.264/libx264).",
    )
    parser.add_argument(
        "--profiles-json",
        type=Path,
        help="Optional JSON array overriding the built-in capacity profiles.",
    )
    parser.add_argument(
        "--safety-margin",
        type=float,
        default=0.15,
        help="Capacity fraction reserved for overhead and variation (default: 0.15).",
    )
    parser.add_argument(
        "--minimum-switch-interval",
        type=float,
        default=6.0,
        help="Minimum seconds between non-urgent profile/bitrate changes.",
    )
    parser.add_argument(
        "--motion-bitrate-gain",
        type=float,
        default=0.30,
        help="Nominal bitrate demand increase for high-motion content.",
    )
    parser.add_argument(
        "--complexity-bitrate-gain",
        type=float,
        default=0.35,
        help="Nominal bitrate demand increase at scene complexity score 1.",
    )
    parser.add_argument(
        "--max-network-age",
        type=float,
        default=5.0,
        help="Maximum age in seconds for the latest prior network observation.",
    )
    parser.add_argument(
        "--preset",
        default="medium",
        help="FFmpeg encoder speed/compression preset (default: medium).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ENCODING_RUN_DIR,
        help="Destination for Module 7 CSV and graph outputs.",
    )
    parser.add_argument(
        "--encoded-output-dir",
        type=Path,
        default=DEFAULT_ENCODING_RUN_DIR / "encoded_video_segments",
        help="Destination for encoded MP4 segment files.",
    )
    parser.add_argument(
        "--ffmpeg-timeout",
        type=float,
        default=300.0,
        help="Maximum seconds allowed for each FFmpeg subprocess.",
    )
    parser.add_argument(
        "--ffmpeg-path",
        type=Path,
        help="Path to ffmpeg.exe when FFmpeg is installed but not on PATH.",
    )
    return parser.parse_args()


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    path = path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{label} CSV does not exist: {path}")
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Unable to read {label} CSV {path}: {error}") from error


def main() -> int:
    args = parse_args()
    try:
        features = _read_csv(args.features_csv, "Video feature")
        feature_data_columns = [
            column
            for column in AdaptiveEncodingPipeline.REQUIRED_FEATURE_COLUMNS
            if column != "uav_id"
        ]
        missing_feature_columns = set(feature_data_columns).difference(
            features.columns
        )
        if missing_feature_columns:
            raise ValueError(
                "Video feature CSV is missing columns: "
                + ", ".join(sorted(missing_feature_columns))
            )
        empty_feature_rows = features[feature_data_columns].isna().all(axis=1)
        if empty_feature_rows.any():
            print(
                f"Ignoring {int(empty_feature_rows.sum())} malformed feature row(s) "
                "with no interval data.",
                file=sys.stderr,
            )
            features = features.loc[~empty_feature_rows].copy()
        summary = _read_csv(args.video_summary_csv, "Video summary")
        network = load_network_conditions(
            args.network_csv,
            algorithm=args.algorithm,
            seed=args.network_seed,
        )
        profiles = load_encoding_profiles(args.profiles_json)
        encoder = FFmpegEncoder(
            timeout_seconds=args.ffmpeg_timeout,
            ffmpeg_path=args.ffmpeg_path,
        )
        capabilities = encoder.capabilities
        print(
            "Tool check: "
            f"FFmpeg={'available' if capabilities.ffmpeg_path else 'not found'}, "
            f"libx264={'available' if 'libx264' in capabilities.encoders else 'not found'}, "
            f"libx265={'available' if 'libx265' in capabilities.encoders else 'not found'}."
        )
        if not capabilities.ffmpeg_path or not encoder.supports_codec(args.codec):
            print(FFmpegEncoder.installation_instructions(), file=sys.stderr)

        args.output_dir = args.output_dir.expanduser()
        args.encoded_output_dir = args.encoded_output_dir.expanduser()
        EncodingOutputLogger.ensure_output_names_available(args.output_dir)
        pipeline = AdaptiveEncodingPipeline(
            encoder=encoder,
            profiles=profiles,
            codec=args.codec,
            safety_margin=args.safety_margin,
            minimum_switch_interval_seconds=args.minimum_switch_interval,
            motion_bitrate_gain=args.motion_bitrate_gain,
            complexity_bitrate_gain=args.complexity_bitrate_gain,
            max_network_observation_age_seconds=args.max_network_age,
            preset=args.preset,
        )
        output = pipeline.run(
            features,
            summary,
            network,
            encoded_output_dir=args.encoded_output_dir,
        )
        csv_paths = EncodingOutputLogger.save_csvs(output, args.output_dir)
        plot_paths = EncodingOutputLogger.save_plots(output, args.output_dir)

        encoded_count = int(output.encoding_results["status"].eq("encoded").sum())
        print(
            f"Processed {len(output.encoding_results)} video intervals; "
            f"successfully encoded {encoded_count}."
        )
        if encoded_count == 0:
            print(
                "No segment was encoded. Check per-row status/error_message "
                "in adaptive_encoding_results.csv; no wireless delivery is inferred."
            )
        for _, row in output.per_uav_summary.iterrows():
            print(
                f"{row['uav_id']}: {row['status']} "
                f"({row['segments_encoded']}/{row['segments_attempted']} "
                "segments encoded)."
            )
        for key, path in csv_paths.items():
            print(f"{key.replace('_', ' ').capitalize()} CSV: {path.resolve()}")
        for path in plot_paths:
            print(f"Plot: {path.resolve()}")
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        ArithmeticError,
        pd.errors.EmptyDataError,
    ) as error:
        print(f"Adaptive encoding failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
