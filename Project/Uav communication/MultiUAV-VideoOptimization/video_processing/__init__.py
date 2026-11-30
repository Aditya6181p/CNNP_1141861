"""Reusable OpenCV feature extraction for multi-UAV surveillance feeds."""

from .frame_extractor import (
    ExtractedFrame,
    FrameExtractor,
    VideoProcessingError,
)
from .adaptive_bitrate_controller import (
    AdaptiveBitrateController,
    EncodingDecision,
)
from .encoding_logger import EncodingOutputLogger
from .encoding_pipeline import (
    AdaptiveEncodingPipeline,
    EncodingPipelineOutput,
)
from .encoding_profiles import (
    DEFAULT_PROFILES,
    EncodingProfile,
    load_encoding_profiles,
)
from .ffmpeg_encoder import (
    EncoderUnavailableError,
    FFmpegCapabilities,
    FFmpegEncoder,
    FFmpegExecutionError,
    FFmpegUnavailableError,
    FFmpegValidationResult,
    OpenCVVideoMetadata,
)
from .motion_analyzer import (
    MotionAnalyzer,
    MotionMetrics,
    MotionThresholds,
)
from .network_conditions import load_network_conditions
from .pipeline import (
    FlowVisualization,
    VideoAnalysisOutput,
    VideoAnalysisPipeline,
)
from .scene_complexity import SceneComplexityAnalyzer, SceneFeatures
from .synthetic_video_generator import SyntheticVideoGenerator
from .video_feature_extractor import VideoFeatureExtractor
from .video_loader import VideoInputError, VideoLoader, VideoMetadata
from .video_logger import VideoAnalysisLogger

__all__ = [
    "AdaptiveBitrateController",
    "AdaptiveEncodingPipeline",
    "DEFAULT_PROFILES",
    "EncoderUnavailableError",
    "EncodingDecision",
    "EncodingOutputLogger",
    "EncodingPipelineOutput",
    "EncodingProfile",
    "ExtractedFrame",
    "FFmpegCapabilities",
    "FFmpegEncoder",
    "FFmpegExecutionError",
    "FFmpegUnavailableError",
    "FFmpegValidationResult",
    "FlowVisualization",
    "FrameExtractor",
    "MotionAnalyzer",
    "MotionMetrics",
    "MotionThresholds",
    "OpenCVVideoMetadata",
    "SceneComplexityAnalyzer",
    "SceneFeatures",
    "SyntheticVideoGenerator",
    "VideoAnalysisLogger",
    "VideoAnalysisOutput",
    "VideoAnalysisPipeline",
    "VideoFeatureExtractor",
    "VideoInputError",
    "VideoLoader",
    "VideoMetadata",
    "VideoProcessingError",
    "load_encoding_profiles",
    "load_network_conditions",
]
