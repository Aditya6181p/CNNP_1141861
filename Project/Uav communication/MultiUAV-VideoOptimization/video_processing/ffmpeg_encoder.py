"""Safe FFmpeg encoding, validation, and OpenCV output metadata."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Optional

import cv2


class FFmpegUnavailableError(RuntimeError):
    """Raised when the FFmpeg executable is unavailable."""


class EncoderUnavailableError(RuntimeError):
    """Raised when the requested video codec is not built into FFmpeg."""


class FFmpegExecutionError(RuntimeError):
    """Raised when FFmpeg encoding fails."""

    def __init__(
        self,
        message: str,
        *,
        return_code: Optional[int] = None,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.return_code = return_code
        self.stderr = stderr


@dataclass(frozen=True)
class FFmpegCapabilities:
    """FFmpeg executable path, encoder support, and discovery details."""

    ffmpeg_path: Optional[str]
    encoders: frozenset[str]
    ffmpeg_version: Optional[str] = None
    diagnostics: tuple[str, ...] = ()

    @property
    def tools_available(self) -> bool:
        return bool(self.ffmpeg_path)


@dataclass(frozen=True)
class OpenCVVideoMetadata:
    """Video metadata read with OpenCV and the encoded file's actual size."""

    width: int
    height: int
    frame_rate_fps: float
    frame_count: int
    duration_seconds: float
    file_size_bytes: int
    average_bitrate_bps: float
    average_bitrate_mbps: float


@dataclass(frozen=True)
class FFmpegValidationResult:
    """Return code and diagnostic output from a full FFmpeg decode check."""

    valid: bool
    return_code: Optional[int]
    error_message: str


class FFmpegEncoder:
    """Discover FFmpeg tools and encode segments without invoking a shell."""

    CODEC_ENCODERS = {
        "h264": "libx264",
        "libx264": "libx264",
        "h265": "libx265",
        "hevc": "libx265",
        "libx265": "libx265",
    }

    def __init__(
        self,
        capabilities: Optional[FFmpegCapabilities] = None,
        *,
        ffmpeg_path: Optional[str | Path] = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive.")
        if capabilities is not None and ffmpeg_path is not None:
            raise ValueError(
                "Supply either capabilities or ffmpeg_path, not both."
            )
        self.capabilities = capabilities or self.detect_installation(
            ffmpeg_path=ffmpeg_path
        )
        self.timeout_seconds = float(timeout_seconds)

    @classmethod
    def detect_installation(
        cls,
        *,
        ffmpeg_path: Optional[str | Path] = None,
        timeout_seconds: float = 15.0,
    ) -> FFmpegCapabilities:
        """Find FFmpeg and query its compiled encoders; never invokes ffprobe."""
        ffmpeg_executable = cls._find_ffmpeg(ffmpeg_path)
        diagnostics: list[str] = []
        encoders: set[str] = set()
        ffmpeg_version = None

        if ffmpeg_executable:
            ffmpeg_version = cls._read_version(
                ffmpeg_executable,
                timeout_seconds,
                diagnostics,
            )
            try:
                result = subprocess.run(
                    [ffmpeg_executable, "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                    shell=False,
                )
                if result.returncode == 0:
                    output = (result.stdout or "") + "\n" + (result.stderr or "")
                    for encoder_name in ("libx264", "libx265"):
                        if re.search(rf"\b{encoder_name}\b", output):
                            encoders.add(encoder_name)
                else:
                    diagnostics.append(
                        f"FFmpeg encoder query failed: {result.stderr.strip()}"
                    )
            except (OSError, subprocess.TimeoutExpired) as error:
                diagnostics.append(f"Could not query FFmpeg encoders: {error}")
        else:
            diagnostics.append(
                "FFmpeg executable was not found; supply --ffmpeg-path or add "
                "it to PATH."
            )

        return FFmpegCapabilities(
            ffmpeg_path=ffmpeg_executable,
            encoders=frozenset(encoders),
            ffmpeg_version=ffmpeg_version,
            diagnostics=tuple(diagnostics),
        )

    @staticmethod
    def _find_ffmpeg(
        configured_path: Optional[str | Path],
    ) -> Optional[str]:
        if configured_path is not None:
            candidate = Path(configured_path).expanduser()
            if not candidate.is_file():
                raise FFmpegUnavailableError(
                    f"Configured FFmpeg executable does not exist: {candidate}"
                )
            return str(candidate.resolve())
        from_environment = os.environ.get("FFMPEG_PATH")
        if from_environment:
            candidate = Path(from_environment).expanduser()
            if candidate.is_file():
                return str(candidate.resolve())
        on_path = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
        if on_path:
            return on_path
        if os.name == "nt":
            local_app_data = os.environ.get("LOCALAPPDATA")
            if local_app_data:
                package_root = (
                    Path(local_app_data)
                    / "Microsoft"
                    / "WinGet"
                    / "Packages"
                )
                matches = list(
                    package_root.glob(
                        "Gyan.FFmpeg*/*/bin/ffmpeg.exe"
                    )
                )
                if matches:
                    return str(max(matches, key=lambda path: path.stat().st_mtime))
        return None

    @staticmethod
    def _read_version(
        executable: str,
        timeout_seconds: float,
        diagnostics: list[str],
    ) -> Optional[str]:
        try:
            result = subprocess.run(
                [executable, "-version"],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                shell=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            diagnostics.append(f"Could not query {executable} version: {error}")
            return None
        if result.returncode != 0:
            diagnostics.append(
                f"Version query failed for {executable}: {result.stderr.strip()}"
            )
            return None
        output = result.stdout or result.stderr
        return output.splitlines()[0] if output else None

    @staticmethod
    def installation_instructions() -> str:
        return (
            "FFmpeg is required. Install a build that includes "
            "libx264 (and libx265 if HEVC is needed), add its bin directory to "
            "PATH, then open a new terminal. Windows: install a trusted FFmpeg "
            "build (for example with `winget install --id Gyan.FFmpeg -e`) or "
            "`choco install ffmpeg`. macOS: `brew install ffmpeg`. "
            "Ubuntu/Debian: `sudo apt update` then `sudo apt install ffmpeg`. "
            "Verify with `ffmpeg -version` and `ffmpeg -encoders`."
        )

    def supports_codec(self, codec: str) -> bool:
        encoder_name = self._encoder_name(codec)
        return encoder_name in self.capabilities.encoders

    @classmethod
    def canonical_encoder_name(cls, codec: str) -> str:
        """Return the FFmpeg encoder name for a supported codec alias."""
        return cls._encoder_name(codec)

    def encode_segment(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        codec: str,
        target_bitrate_bps: int,
        width: int,
        height: int,
        frame_rate_fps: float,
        start_seconds: float,
        duration_seconds: float,
        preset: str = "medium",
    ) -> Path:
        """Encode one segment with a target video rate and no audio stream."""
        source = Path(input_path)
        destination = Path(output_path)
        encoder_name = self._encoder_name(codec)
        if not self.capabilities.ffmpeg_path:
            raise FFmpegUnavailableError("FFmpeg was not found on PATH.")
        if encoder_name not in self.capabilities.encoders:
            raise EncoderUnavailableError(
                f"FFmpeg does not provide the requested encoder {encoder_name}."
            )
        if not source.is_file():
            raise FileNotFoundError(f"Input video does not exist: {source}")
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing encoded output: {destination}"
            )
        if target_bitrate_bps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Bitrate and output dimensions must be positive.")
        for field_name, value in (
            ("frame_rate_fps", frame_rate_fps),
            ("start_seconds", start_seconds),
            ("duration_seconds", duration_seconds),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite.")
        if frame_rate_fps <= 0 or start_seconds < 0 or duration_seconds <= 0:
            raise ValueError("Frame rate, start time, or segment duration is invalid.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        filter_chain = (
            f"scale={width}:{height}:flags=lanczos,"
            f"fps={frame_rate_fps:.6f}"
        )
        arguments = [
            self.capabilities.ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-n",
            "-ss",
            f"{start_seconds:.6f}",
            "-i",
            str(source),
            "-t",
            f"{duration_seconds:.6f}",
            "-map",
            "0:v:0",
            "-vf",
            filter_chain,
            "-an",
            "-c:v",
            encoder_name,
            "-preset",
            preset,
            "-b:v",
            str(target_bitrate_bps),
            "-maxrate",
            str(target_bitrate_bps),
            "-bufsize",
            str(target_bitrate_bps * 2),
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            str(destination),
        ]
        try:
            result = subprocess.run(
                arguments,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired as error:
            raise FFmpegExecutionError(
                f"FFmpeg timed out encoding {source}.",
                stderr=str(error),
            ) from error
        except OSError as error:
            raise FFmpegUnavailableError(
                f"Unable to execute FFmpeg at {self.capabilities.ffmpeg_path}: {error}"
            ) from error
        encode_stderr = (result.stderr or "").strip()
        if result.returncode != 0 or encode_stderr:
            detail = (encode_stderr or result.stdout or "").strip()
            raise FFmpegExecutionError(
                f"FFmpeg failed for {source} (exit {result.returncode}): "
                f"{detail[-4000:]}",
                return_code=result.returncode,
                stderr=detail[-4000:],
            )
        if not destination.is_file() or destination.stat().st_size <= 0:
            raise FFmpegExecutionError(
                f"FFmpeg returned success but produced no output file: {destination}"
            )
        return destination

    def extract_video_metadata(
        self,
        video_path: str | Path,
    ) -> OpenCVVideoMetadata:
        """Read dimensions, FPS, frame count, duration, and file size with OpenCV."""
        source = Path(video_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Video does not exist: {source}")
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise ValueError(f"OpenCV could not open video: {source}")
            width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            frame_rate_fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        finally:
            capture.release()

        if (
            width <= 0
            or height <= 0
            or frame_count <= 0
            or not math.isfinite(frame_rate_fps)
            or frame_rate_fps <= 0
        ):
            raise ValueError(
                f"OpenCV returned invalid metadata for video: {source}"
            )
        duration_seconds = frame_count / frame_rate_fps
        file_size_bytes = os.path.getsize(source)
        if file_size_bytes <= 0 or duration_seconds <= 0:
            raise ValueError(
                f"Video has an invalid file size or duration: {source}"
            )
        average_bitrate_bps = self.calculate_average_bitrate_bps(
            file_size_bytes,
            duration_seconds,
        )
        return OpenCVVideoMetadata(
            width=width,
            height=height,
            frame_rate_fps=frame_rate_fps,
            frame_count=frame_count,
            duration_seconds=duration_seconds,
            file_size_bytes=file_size_bytes,
            average_bitrate_bps=average_bitrate_bps,
            average_bitrate_mbps=average_bitrate_bps / 1_000_000.0,
        )

    def validate_output(
        self,
        video_path: str | Path,
    ) -> FFmpegValidationResult:
        """Decode a complete output via FFmpeg's null muxer; never uses ffprobe."""
        source = Path(video_path).expanduser()
        if not self.capabilities.ffmpeg_path:
            raise FFmpegUnavailableError("FFmpeg was not found.")
        if not source.is_file():
            return FFmpegValidationResult(
                valid=False,
                return_code=None,
                error_message=f"Encoded video does not exist: {source}",
            )
        null_output = "NUL" if os.name == "nt" else "-"
        arguments = [
            self.capabilities.ffmpeg_path,
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            "-f",
            "null",
            null_output,
        ]
        try:
            result = subprocess.run(
                arguments,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired as error:
            return FFmpegValidationResult(
                valid=False,
                return_code=None,
                error_message=f"FFmpeg output validation timed out: {error}",
            )
        except OSError as error:
            return FFmpegValidationResult(
                valid=False,
                return_code=None,
                error_message=f"Unable to run FFmpeg output validation: {error}",
            )
        error_message = (result.stderr or result.stdout or "").strip()
        if result.returncode != 0 and not error_message:
            error_message = (
                f"FFmpeg validation exited with code {result.returncode}."
            )
        return FFmpegValidationResult(
            valid=result.returncode == 0 and not error_message,
            return_code=result.returncode,
            error_message=error_message,
        )

    @staticmethod
    def calculate_average_bitrate_bps(
        file_size_bytes: int,
        duration_seconds: float,
    ) -> float:
        """Calculate average bitrate from actual file bytes and duration."""
        if file_size_bytes <= 0:
            raise ValueError("file_size_bytes must be positive.")
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("duration_seconds must be finite and positive.")
        return file_size_bytes * 8.0 / duration_seconds

    @classmethod
    def _encoder_name(cls, codec: str) -> str:
        try:
            return cls.CODEC_ENCODERS[codec.strip().lower()]
        except (AttributeError, KeyError) as error:
            raise ValueError(
                "codec must be h264/libx264 or h265/hevc/libx265."
            ) from error

