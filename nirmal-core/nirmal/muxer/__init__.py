"""Stage 4 timestamp-safe assembly planning and FFmpeg execution."""

from .planner import (
    MuxAssessment,
    MuxSegment,
    MuxStrategy,
    assess_copy_concat,
    build_full_stream_nvenc_command,
    build_stream_copy_command,
    probe_mux_segment,
    verify_full_timeline_video,
    verify_full_stream_output,
    verify_stream_copy_video_content,
)
from .runner import MuxExecution, MuxExecutionError, run_full_stream_nvenc, run_mux, run_stream_copy

__all__ = [
    "MuxAssessment",
    "MuxExecution",
    "MuxExecutionError",
    "MuxSegment",
    "MuxStrategy",
    "assess_copy_concat",
    "build_full_stream_nvenc_command",
    "build_stream_copy_command",
    "probe_mux_segment",
    "run_full_stream_nvenc",
    "run_mux",
    "run_stream_copy",
    "verify_full_timeline_video",
    "verify_full_stream_output",
    "verify_stream_copy_video_content",
]
