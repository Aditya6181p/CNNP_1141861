"""Tests for OpenCV frame sampling and UAV video feature extraction."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from video_processing import (
    FrameExtractor,
    MotionAnalyzer,
    MotionThresholds,
    SceneComplexityAnalyzer,
    SyntheticVideoGenerator,
    VideoAnalysisLogger,
    VideoAnalysisPipeline,
    VideoInputError,
    VideoLoader,
)


class VideoProcessingTests(unittest.TestCase):
    def test_synthetic_video_opens_and_frame_timestamps_follow_source_fps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            feeds = SyntheticVideoGenerator().generate(
                temporary_directory,
                num_uavs=1,
                frame_count=24,
                frame_rate_fps=12.0,
                width=128,
                height=96,
                seed=8,
            )
            video_path = feeds["UAV-01"]
            metadata = VideoLoader.inspect_video(video_path)
            samples = list(
                FrameExtractor(
                    sample_every_n_frames=3,
                    resize_width=64,
                ).iter_samples(video_path, metadata)
            )

            self.assertEqual(metadata.filename, video_path.name)
            self.assertEqual(metadata.frame_width, 128)
            self.assertEqual(metadata.frame_height, 96)
            self.assertAlmostEqual(metadata.frame_rate_fps, 12.0, places=2)
            self.assertEqual([sample.frame_number for sample in samples],
                             [0, 3, 6, 9, 12, 15, 18, 21])
            for sample in samples:
                self.assertAlmostEqual(
                    sample.timestamp_seconds,
                    sample.frame_number / metadata.frame_rate_fps,
                )
                self.assertEqual(sample.bgr_frame.shape, (48, 64, 3))
                self.assertEqual(sample.gray_frame.shape, (48, 64))

    def test_motion_classes_and_scene_measurements_are_finite(self) -> None:
        thresholds = MotionThresholds(
            low_max_px_per_frame=0.5,
            medium_max_px_per_frame=2.5,
        )
        self.assertEqual(MotionAnalyzer.classify_motion(0.5, thresholds), "low")
        self.assertEqual(MotionAnalyzer.classify_motion(0.51, thresholds), "medium")
        self.assertEqual(MotionAnalyzer.classify_motion(2.5, thresholds), "medium")
        self.assertEqual(MotionAnalyzer.classify_motion(2.51, thresholds), "high")

        with tempfile.TemporaryDirectory() as temporary_directory:
            video_path = SyntheticVideoGenerator().generate(
                temporary_directory,
                num_uavs=1,
                frame_count=12,
                frame_rate_fps=12.0,
                width=128,
                height=96,
            )["UAV-01"]
            metadata = VideoLoader.inspect_video(video_path)
            frames = list(FrameExtractor(2, 64).iter_samples(video_path, metadata))
            analyzer = MotionAnalyzer()
            motion = analyzer.analyze(
                frames[0].gray_frame,
                frames[1].gray_frame,
                frame_gap=2,
            )
            scene = SceneComplexityAnalyzer().analyze(frames[1].gray_frame)

            self.assertTrue(np.isfinite(motion.motion_magnitude_px_per_frame))
            self.assertTrue(np.isfinite(motion.mean_absolute_frame_difference))
            self.assertIsNotNone(motion.flow_visualization_bgr)
            self.assertTrue(0.0 <= scene.scene_complexity_score <= 1.0)
            self.assertTrue(0.0 <= scene.normalized_entropy <= 1.0)
            self.assertTrue(0.0 <= scene.edge_density <= 1.0)
            self.assertTrue(0.0 <= scene.mean_brightness_0_255 <= 255.0)

    def test_pipeline_associates_feed_and_writes_csvs_and_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            feeds = SyntheticVideoGenerator().generate(
                root / "synthetic",
                num_uavs=2,
                frame_count=24,
                frame_rate_fps=12.0,
                width=128,
                height=96,
                seed=11,
            )
            output = VideoAnalysisPipeline(
                sample_every_n_frames=3,
                interval_seconds=1.0,
                resize_width=64,
            ).analyze(
                feeds,
                video_sources={uav_id: "synthetic" for uav_id in feeds},
            )

            self.assertEqual(set(output.frame_results["uav_id"]), set(feeds))
            self.assertEqual(
                set(output.frame_results["video_source"]),
                {"synthetic"},
            )
            self.assertTrue(output.frame_results["is_synthetic"].all())
            self.assertTrue(
                np.isfinite(
                    output.frame_results[
                        "motion_magnitude_px_per_frame"
                    ].to_numpy()
                ).all()
            )
            self.assertTrue(
                output.interval_features["scene_complexity_score"]
                .between(0.0, 1.0)
                .all()
            )
            self.assertTrue(output.processing_summary["status"].eq("ok").all())
            self.assertEqual(output.processing_summary["uav_id"].nunique(), 2)

            csv_paths = VideoAnalysisLogger.save_csvs(output, root / "results")
            plot_paths = VideoAnalysisLogger.save_plots(output, root / "results")
            self.assertEqual(
                {path.name for path in csv_paths.values()},
                {
                    "video_analysis_results.csv",
                    "uav_video_features.csv",
                    "video_processing_summary.csv",
                },
            )
            self.assertEqual(len(plot_paths), 5)
            self.assertTrue(all(path.is_file() for path in csv_paths.values()))
            self.assertTrue(all(path.is_file() for path in plot_paths))

    def test_invalid_video_is_reported_without_stopping_other_feeds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            good_video = SyntheticVideoGenerator().generate(
                root / "synthetic",
                num_uavs=1,
                frame_count=12,
                frame_rate_fps=12.0,
                width=128,
                height=96,
            )["UAV-01"]
            bad_video = root / "corrupt.mp4"
            bad_video.write_bytes(b"not a video stream")
            output = VideoAnalysisPipeline(
                sample_every_n_frames=2,
                interval_seconds=1.0,
            ).analyze(
                {"UAV-GOOD": good_video, "UAV-BAD": bad_video}
            )

            statuses = output.processing_summary.set_index("uav_id")["status"]
            self.assertEqual(statuses["UAV-GOOD"], "ok")
            self.assertEqual(statuses["UAV-BAD"], "error")
            self.assertIn("UAV-GOOD", set(output.frame_results["uav_id"]))
            self.assertNotIn("UAV-BAD", set(output.frame_results["uav_id"]))

            with self.assertRaisesRegex(ValueError, "Unsupported video extension"):
                VideoLoader.inspect_video(root / "unsupported.mov")

    def test_duplicate_video_assignment_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            video_path = SyntheticVideoGenerator().generate(
                temporary_directory,
                num_uavs=1,
                frame_count=12,
                frame_rate_fps=12.0,
                width=128,
                height=96,
            )["UAV-01"]
            with self.assertRaisesRegex(ValueError, "assigned to both"):
                VideoAnalysisPipeline().analyze(
                    {"UAV-01": video_path, "UAV-02": video_path}
                )


if __name__ == "__main__":
    unittest.main()
