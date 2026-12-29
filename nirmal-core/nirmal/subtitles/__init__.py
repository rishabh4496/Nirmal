"""Local, hash-gated subtitle generation."""

from .engine import (
    SubtitleCue,
    SubtitleEngineError,
    SubtitleEngineStatus,
    SubtitleJobResult,
    engine_status,
    format_srt,
    generate_subtitles,
    task_for_language,
)

__all__ = [
    "SubtitleCue",
    "SubtitleEngineError",
    "SubtitleEngineStatus",
    "SubtitleJobResult",
    "engine_status",
    "format_srt",
    "generate_subtitles",
    "task_for_language",
]
