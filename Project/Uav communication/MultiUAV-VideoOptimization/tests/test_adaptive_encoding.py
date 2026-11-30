"""Tests for network-aware FFmpeg encoding decisions and reporting."""

import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from video_processing.adaptive_bitrate_controller import AdaptiveBitrateController
from video_processing.encoding_logger import EncodingOutputLogger
from video_processing.encoding_pipeline import AdaptiveEncodingPipeline
from video_processing.encoding_profiles import DEFAULT_PROFILES
from video_processing.ffmpeg_encoder import (
    FFmpegCapabilities,
    FFmpegEncoder,
    FFmpegValidationResult,
    OpenCVVideoMetadata,
)
from video_processing.network_conditions import load_network_conditions
from video_processing import SyntheticVideoGenerator, VideoLoader


class StubAvailableFFmpegEncoder(FFmpegEncoder):
    """Pretend FFmpeg is installed while still exercising pipeline control flow."""

    def __init__(
        self,
        validation_result: FFmpegValidationResult = FFmpegValidationResult(
            True,
            0,
            "",
        ),
    ) -> None:
        super().__init__(
            FFmpegCapabilities(
                ffmpeg_path="ffmpeg",
                encoders=frozenset({"libx264"}),
            )
        )
        self.validation_result = validation_result

    def encode_segment(self, input_path, output_path, **kwargs):
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"encoded test segment")
        return destination

    def validate_output(self, video_path):
        return self.validation_result

    def extract_video_metadata(self, video_path):
        return OpenCVVideoMetadata(
            width=320,
            height=240,
            frame_rate_fps=15.0,
            frame_count=30,
            duration_seconds=2.0,
            file_size_bytes=Path(video_path).stat().st_size,
            average_bitrate_bps=Path(video_path).stat().st_size * 8 / 2.0,
            average_bitrate_mbps=Path(video_path).stat().st_size * 4 / 1_000_000,
        )


class AdaptiveEncodingTests(unittest.TestCase):
    def test_controller_keeps_bitrate_within_safe_capacity(self) -> None:
        controller = AdaptiveBitrateController(
            DEFAULT_PROFILES,
            safety_margin=0.2,
            minimum_switch_interval_seconds=0,
        )
        low_motion = controller.select(
            uav_id="UAV-01",
            time_seconds=0,
            network_capacity_mbps=8.0,
            required_video_bitrate_mbps=8.0,
            motion_classification="low",
            scene_complexity_score=0.2,
            source_width=1920,
            source_height=1080,
            source_frame_rate_fps=30,
        )
        high_motion = controller.select(
            uav_id="UAV-02",
            time_seconds=0,
            network_capacity_mbps=8.0,
            required_video_bitrate_mbps=8.0,
            motion_classification="high",
            scene_complexity_score=0.8,
            source_width=1920,
            source_height=1080,
            source_frame_rate_fps=30,
        )

        self.assertIsNotNone(low_motion.profile)
        self.assertIsNotNone(high_motion.profile)
        self.assertLessEqual(low_motion.target_bitrate_mbps, 6.4)
        self.assertLessEqual(high_motion.target_bitrate_mbps, 6.4)
        self.assertGreater(
            high_motion.target_bitrate_mbps,
            low_motion.target_bitrate_mbps,
        )
        self.assertEqual((low_motion.output_width, low_motion.output_height), (1920, 1080))

    def test_network_loader_prefers_allocated_rate_and_rejects_aggregate_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "network.csv"
            pd.DataFrame(
                [
                    {
                        "time_step": 1,
                        "time_s": 0.0,
                        "uav_id": "UAV-01",
                        "cqi": 9,
                        "required_video_bitrate_mbps": 2.0,
                        "available_transmission_rate_mbps": 8.0,
                        "available_channel_rate_mbps": 8.0,
                        "allocated_rbs": 5,
                        "expected_data_rate_mbps": 1.6,
                    }
                ]
            ).to_csv(path, index=False)
            normalized = load_network_conditions(path)
            self.assertEqual(
                normalized.iloc[0]["network_capacity_source"],
                "allocated_expected_data_rate",
            )
            self.assertAlmostEqual(
                normalized.iloc[0]["estimated_network_capacity_mbps"],
                1.6,
            )

            pd.DataFrame([{"algorithm": "DQN", "seed": 1}]).to_csv(
                path,
                index=False,
            )
            with self.assertRaisesRegex(ValueError, "aggregate evaluation"):
                load_network_conditions(path)

    def test_pipeline_uses_latest_prior_network_snapshot_and_logs_missing_ffmpeg(self) -> None:
        unavailable_encoder = FFmpegEncoder(
            FFmpegCapabilities(
                ffmpeg_path=None,
                encoders=frozenset(),
            )
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_video = root / "synthetic.avi"
            source_video.write_bytes(b"synthetic test source placeholder")
            features = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "video_filename": source_video.name,
                        "interval_index": 0,
                        "interval_start_seconds": 1.5,
                        "motion_magnitude_px_per_frame": 2.1,
                        "motion_classification": "high",
                        "scene_complexity_score": 0.7,
                        "frame_width": 1920,
                        "frame_height": 1080,
                        "frame_rate_fps": 30.0,
                    }
                ]
            )
            summary = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "video_filename": source_video.name,
                        "video_path": str(source_video),
                        "video_source": "synthetic",
                        "is_synthetic": True,
                        "status": "ok",
                        "video_duration_seconds": 4.0,
                        "analysis_interval_seconds": 2.0,
                    }
                ]
            )
            network = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "time_step": 1,
                        "time_seconds": 0.0,
                        "cqi": 6,
                        "allocated_rbs": 3,
                        "available_transmission_rate_mbps": 5.0,
                        "required_video_bitrate_mbps": 2.5,
                        "estimated_network_capacity_mbps": 0.8,
                        "network_capacity_source": "allocated_expected_data_rate",
                    },
                    {
                        "uav_id": "UAV-01",
                        "time_step": 2,
                        "time_seconds": 1.0,
                        "cqi": 10,
                        "allocated_rbs": 8,
                        "available_transmission_rate_mbps": 6.0,
                        "required_video_bitrate_mbps": 2.5,
                        "estimated_network_capacity_mbps": 2.0,
                        "network_capacity_source": "allocated_expected_data_rate",
                    },
                    {
                        "uav_id": "UAV-01",
                        "time_step": 3,
                        "time_seconds": 3.0,
                        "cqi": 13,
                        "allocated_rbs": 12,
                        "available_transmission_rate_mbps": 8.0,
                        "required_video_bitrate_mbps": 2.5,
                        "estimated_network_capacity_mbps": 4.0,
                        "network_capacity_source": "allocated_expected_data_rate",
                    },
                ]
            )
            pipeline = AdaptiveEncodingPipeline(
                encoder=unavailable_encoder,
                max_network_observation_age_seconds=2.0,
            )
            output = pipeline.run(
                features,
                summary,
                network,
                encoded_output_dir=root / "encoded",
            )

            row = output.encoding_results.iloc[0]
            self.assertEqual(row["network_time_step"], 2)
            self.assertAlmostEqual(row["network_time_seconds"], 1.0)
            self.assertAlmostEqual(row["network_observation_age_seconds"], 0.5)
            self.assertLessEqual(
                row["target_bitrate_mbps"],
                row["safety_adjusted_capacity_mbps"],
            )
            self.assertEqual(row["status"], "ffmpeg_unavailable")
            self.assertTrue(output.profile_history.iloc[0]["encoding_profile"])
            self.assertEqual(output.per_uav_summary.iloc[0]["segments_encoded"], 0)

            csv_paths = EncodingOutputLogger.save_csvs(output, root / "results")
            plot_paths = EncodingOutputLogger.save_plots(output, root / "results")
            self.assertEqual(len(csv_paths), 3)
            self.assertEqual(len(plot_paths), 4)
            self.assertTrue(all(path.is_file() for path in csv_paths.values()))
            self.assertTrue(all(path.is_file() for path in plot_paths))
            with self.assertRaises(FileExistsError):
                EncodingOutputLogger.ensure_output_names_available(root / "results")

    def test_video_mapping_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            features = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "video_filename": "wrong.avi",
                        "interval_index": 0,
                        "interval_start_seconds": 0.0,
                        "motion_magnitude_px_per_frame": 0.2,
                        "motion_classification": "low",
                        "scene_complexity_score": 0.2,
                        "frame_width": 320,
                        "frame_height": 240,
                        "frame_rate_fps": 15.0,
                    }
                ]
            )
            summary = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "video_filename": "actual.avi",
                        "video_path": str(root / "actual.avi"),
                        "video_source": "real",
                        "is_synthetic": False,
                        "status": "ok",
                        "video_duration_seconds": 2.0,
                        "analysis_interval_seconds": 2.0,
                    }
                ]
            )
            network = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "time_step": 1,
                        "time_seconds": 0.0,
                        "cqi": 8,
                        "allocated_rbs": 5,
                        "available_transmission_rate_mbps": 3.0,
                        "required_video_bitrate_mbps": 2.0,
                        "estimated_network_capacity_mbps": 2.0,
                        "network_capacity_source": "allocated_expected_data_rate",
                    }
                ]
            )
            pipeline = AdaptiveEncodingPipeline()
            with self.assertRaisesRegex(ValueError, "mapping mismatch"):
                pipeline.run(
                    features,
                    summary,
                    network,
                    encoded_output_dir=root / "encoded",
                )

    def test_pipeline_records_ffmpeg_validation_and_opencv_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_video = root / "synthetic.avi"
            source_video.write_bytes(b"synthetic test source placeholder")
            features = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "video_filename": source_video.name,
                        "interval_index": 0,
                        "interval_start_seconds": 0.0,
                        "motion_magnitude_px_per_frame": 1.0,
                        "motion_classification": "medium",
                        "scene_complexity_score": 0.5,
                        "frame_width": 320,
                        "frame_height": 240,
                        "frame_rate_fps": 15.0,
                    }
                ]
            )
            summary = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "video_filename": source_video.name,
                        "video_path": str(source_video),
                        "video_source": "synthetic",
                        "is_synthetic": True,
                        "status": "ok",
                        "video_duration_seconds": 2.0,
                        "analysis_interval_seconds": 2.0,
                    }
                ]
            )
            network = pd.DataFrame(
                [
                    {
                        "uav_id": "UAV-01",
                        "time_step": 1,
                        "time_seconds": 0.0,
                        "cqi": 13,
                        "allocated_rbs": 12,
                        "available_transmission_rate_mbps": 8.0,
                        "required_video_bitrate_mbps": 4.0,
                        "estimated_network_capacity_mbps": 5.0,
                        "network_capacity_source": "allocated_expected_data_rate",
                    }
                ]
            )
            output = AdaptiveEncodingPipeline(
                encoder=StubAvailableFFmpegEncoder()
            ).run(
                features,
                summary,
                network,
                encoded_output_dir=root / "encoded",
            )

            row = output.encoding_results.iloc[0]
            self.assertEqual(row["status"], "encoded")
            self.assertTrue(Path(row["output_path"]).is_file())
            self.assertEqual(row["encoded_width"], 320)
            self.assertEqual(
                row["encoded_file_size_bytes"],
                len(b"encoded test segment"),
            )
            self.assertEqual(row["ffmpeg_encoding_return_code"], 0)
            self.assertEqual(row["ffmpeg_validation_return_code"], 0)
            self.assertGreater(row["actual_average_bitrate_bps"], 0)
            self.assertAlmostEqual(
                row["actual_average_bitrate_bps"],
                os.path.getsize(row["output_path"]) * 8 / 2.0,
            )
            self.assertLessEqual(
                row["target_bitrate_mbps"],
                row["safety_adjusted_capacity_mbps"],
            )
            self.assertEqual(output.per_uav_summary.iloc[0]["segments_encoded"], 1)

            rejected_output = AdaptiveEncodingPipeline(
                encoder=StubAvailableFFmpegEncoder(
                    FFmpegValidationResult(
                        False,
                        1,
                        "FFmpeg decode validation failed.",
                    )
                )
            ).run(
                features,
                summary,
                network,
                encoded_output_dir=root / "rejected",
            )
            rejected_row = rejected_output.encoding_results.iloc[0]
            self.assertEqual(rejected_row["status"], "output_validation_failed")
            self.assertEqual(rejected_row["ffmpeg_encoding_return_code"], 0)
            self.assertEqual(rejected_row["ffmpeg_validation_return_code"], 1)
            self.assertEqual(
                rejected_row["ffmpeg_validation_error_message"],
                "FFmpeg decode validation failed.",
            )
            self.assertTrue(pd.isna(rejected_row["actual_average_bitrate_bps"]))

    def test_opencv_metadata_and_bitrate_calculation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = SyntheticVideoGenerator().generate(
                root / "source",
                num_uavs=1,
                frame_count=24,
                frame_rate_fps=12.0,
                width=160,
                height=120,
                seed=19,
            )["UAV-01"]
            encoder = FFmpegEncoder(
                FFmpegCapabilities(
                    ffmpeg_path=None,
                    encoders=frozenset(),
                )
            )
            metadata = encoder.extract_video_metadata(source)
            actual_size = os.path.getsize(source)
            expected_bitrate = actual_size * 8 / metadata.duration_seconds

            self.assertEqual(metadata.file_size_bytes, actual_size)
            self.assertEqual(metadata.width, 160)
            self.assertEqual(metadata.height, 120)
            self.assertAlmostEqual(metadata.frame_rate_fps, 12.0, places=2)
            self.assertEqual(metadata.frame_count, 24)
            self.assertAlmostEqual(metadata.duration_seconds, 2.0, places=2)
            self.assertAlmostEqual(metadata.average_bitrate_bps, expected_bitrate)
            self.assertAlmostEqual(
                encoder.calculate_average_bitrate_bps(
                    actual_size,
                    metadata.duration_seconds,
                ),
                expected_bitrate,
            )

    @unittest.skipUnless(
        FFmpegEncoder.detect_installation().tools_available
        and "libx264" in FFmpegEncoder.detect_installation().encoders,
        "FFmpeg with libx264 is not installed.",
    )
    def test_real_h264_encoding_and_full_decode_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = SyntheticVideoGenerator().generate(
                root / "source",
                num_uavs=1,
                frame_count=24,
                frame_rate_fps=12.0,
                width=160,
                height=120,
                seed=19,
            )["UAV-01"]
            capabilities = FFmpegEncoder.detect_installation()
            encoder = FFmpegEncoder(capabilities, timeout_seconds=60)
            output = encoder.encode_segment(
                source,
                root / "encoded.mp4",
                codec="h264",
                target_bitrate_bps=300_000,
                width=160,
                height=120,
                frame_rate_fps=12.0,
                start_seconds=0.0,
                duration_seconds=1.5,
            )
            validation = encoder.validate_output(output)
            metadata = encoder.extract_video_metadata(output)

            self.assertTrue(validation.valid, validation.error_message)
            self.assertEqual(validation.return_code, 0)
            self.assertGreater(metadata.file_size_bytes, 0)
            self.assertAlmostEqual(metadata.duration_seconds, 1.5, delta=0.2)
            self.assertEqual(metadata.width, 160)
            self.assertEqual(metadata.height, 120)
            self.assertEqual(metadata.frame_count, 18)
            self.assertGreater(metadata.average_bitrate_bps, 0)
            self.assertTrue(VideoLoader.inspect_video(source).path.is_file())
            invalid_video = root / "invalid.mp4"
            invalid_video.write_bytes(b"not an encoded video")
            invalid_validation = encoder.validate_output(invalid_video)
            self.assertFalse(invalid_validation.valid)
            self.assertNotEqual(invalid_validation.return_code, 0)
            self.assertTrue(invalid_validation.error_message)


if __name__ == "__main__":
    unittest.main()
