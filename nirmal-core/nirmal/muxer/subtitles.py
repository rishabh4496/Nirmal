"""Attach subtitle tracks to completed video without re-encoding video.

The subtitle worker owns generation and passes a completed SRT artifact here.
This module only remuxes local media and fails closed if FFmpeg cannot retain
the source streams in the requested container. Container compatibility is
decided here, before FFmpeg runs, so the API preflight and the mux share one rule.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Subtitle codecs that can be stream-copied into each container with the FFmpeg
# builds exercised by the subtitle mux tests. MP4 keeps only mov_text; SubRip, ASS
# and WebVTT are copied into Matroska. Anything else (bitmap subtitles, unknown or
# missing codec names) is rejected rather than dropped or left to fail at mux time.
MP4_SUBTITLE_CODECS = frozenset({"mov_text"})
MKV_SUBTITLE_CODECS = frozenset({"subrip", "ass", "webvtt"})
_CONTAINER_SUBTITLE_CODECS: dict[str, frozenset[str]] = {"mp4": MP4_SUBTITLE_CODECS, "mkv": MKV_SUBTITLE_CODECS}
_SAFE_CODEC_NAME = re.compile(r"[a-z0-9_]{1,40}")


class SubtitleMuxError(RuntimeError):
    """A generated subtitle could not be attached while preserving source media."""


@dataclass(frozen=True, slots=True)
class SubtitleMuxResult:
    output_path: str
    source_path: str
    source_video_codec: str
    # ``None`` when the mux only preserved existing subtitle tracks and generated none.
    generated_subtitle_codec: str | None
    source_subtitle_streams_preserved: int
    video_reencoded: bool = False


def subtitle_codecs_fit_container(codecs: Sequence[str | None], container: str) -> bool:
    """True only when every subtitle codec can be stream-copied into ``container``."""
    allowed = _CONTAINER_SUBTITLE_CODECS.get(container)
    if allowed is None:
        return False
    return all(isinstance(codec, str) and codec in allowed for codec in codecs)


def resolve_subtitle_container(requested: str, existing_codecs: Sequence[str | None]) -> str | None:
    """Select an output container that can keep every existing subtitle track.

    ``auto`` prefers MP4 and falls back to MKV. An explicit container is never
    changed. ``None`` means no allowed container keeps the tracks, so the caller
    must reject the request before dispatch.
    """
    candidates: tuple[str, ...] = ("mp4", "mkv") if requested == "auto" else (requested,)
    for container in candidates:
        if subtitle_codecs_fit_container(existing_codecs, container):
            return container
    return None


def _executable(explicit: str | None, name: str) -> str:
    from nirmal.core.media_tools import resolve_media_tool

    resolved = resolve_media_tool(name) if name in {"ffmpeg", "ffprobe"} else None
    value = explicit or resolved or shutil.which(name)
    if not value:
        raise SubtitleMuxError(f"{name} executable was not found")
    return value


def _probe_streams(path: Path, executable: str, timeout_seconds: float) -> list[dict[str, Any]]:
    command = [
        executable,
        "-v", "error",
        "-show_entries", "stream=index,codec_type,codec_name:stream_tags=language,title",
        "-of", "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout_seconds,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        payload = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise SubtitleMuxError(f"ffprobe could not inspect {path.name} ({type(exc).__name__})") from exc
    streams = payload.get("streams") if isinstance(payload, dict) else None
    if not isinstance(streams, list) or any(not isinstance(stream, dict) for stream in streams):
        raise SubtitleMuxError(f"ffprobe returned an invalid stream list for {path.name}")
    return streams


def _single_video(streams: list[dict[str, Any]]) -> dict[str, Any]:
    video = [stream for stream in streams if stream.get("codec_type") == "video"]
    if len(video) != 1 or not isinstance(video[0].get("codec_name"), str):
        raise SubtitleMuxError("source must contain exactly one identifiable video stream")
    return video[0]


def _subtitle_codecs(streams: list[dict[str, Any]]) -> list[str | None]:
    return [
        stream.get("codec_name") if isinstance(stream.get("codec_name"), str) else None
        for stream in streams
        if stream.get("codec_type") == "subtitle"
    ]


def _ordered_streams_by_type(streams: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return streams in the video/audio/subtitle order used by the MP4 map."""
    return [
        stream
        for codec_type in ("video", "audio", "subtitle")
        for stream in streams
        if stream.get("codec_type") == codec_type
    ]


def _stream_tags_match(source: dict[str, Any], output: dict[str, Any]) -> bool:
    source_tags = source.get("tags") if isinstance(source.get("tags"), dict) else {}
    output_tags = output.get("tags") if isinstance(output.get("tags"), dict) else {}
    for key, value in source_tags.items():
        normalized_key = str(key).casefold()
        if normalized_key not in {"language", "title"}:
            continue
        output_values = {str(name).casefold(): item for name, item in output_tags.items()}
        actual = output_values.get(normalized_key)
        if not isinstance(actual, str):
            return False
        expected_text, actual_text = str(value).casefold(), actual.casefold()
        if normalized_key == "language" and {expected_text, actual_text} <= {"en", "eng"}:
            continue
        if actual_text != expected_text:
            return False
    return True


def _incompatible_message(codecs: Sequence[str | None], container: str) -> str:
    names = sorted({codec if isinstance(codec, str) and _SAFE_CODEC_NAME.fullmatch(codec) else "unknown" for codec in codecs})
    return f"subtitle track codec(s) {', '.join(names)} cannot be stream-copied into {container.upper()}"


def _partial_path(output: Path) -> Path:
    return output.with_name(f".{output.stem}.nirmal-{uuid.uuid4().hex}.partial{output.suffix}")


def _publish(partial: Path, output: Path, *, overwrite: bool) -> None:
    if overwrite:
        os.replace(partial, output)
        return
    try:
        os.link(partial, output)
    except FileExistsError as exc:
        raise SubtitleMuxError(f"output path already exists: {output}") from exc
    except OSError as exc:
        raise SubtitleMuxError(f"completed subtitle mux could not be published ({type(exc).__name__})") from exc
    partial.unlink(missing_ok=True)


def _validated_output(output_path: str | Path, *, overwrite: bool) -> Path:
    output = Path(output_path).resolve(strict=False)
    if output.suffix.casefold() not in {".mkv", ".mp4"}:
        raise SubtitleMuxError("subtitle output must use an .mkv or .mp4 container")
    if output.exists() and not overwrite:
        raise SubtitleMuxError(f"output path already exists: {output}")
    return output


def _run_ffmpeg(command: list[str], timeout_seconds: float) -> None:
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout_seconds,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise SubtitleMuxError("FFmpeg subtitle mux timed out") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "FFmpeg returned a nonzero exit code")[-4000:].strip()
        raise SubtitleMuxError(f"FFmpeg subtitle mux failed: {detail}") from exc
    except OSError as exc:
        raise SubtitleMuxError(f"FFmpeg could not start ({type(exc).__name__})") from exc


def _mux_and_publish(
    *,
    ffmpeg: str,
    ffprobe: str,
    output: Path,
    build_command: Callable[[str, Path], list[str]],
    verify: Callable[[list[dict[str, Any]]], None],
    timeout_seconds: float,
    overwrite: bool,
) -> None:
    """Run FFmpeg into a private partial file, verify its streams, then publish atomically."""
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial_path(output)
    try:
        _run_ffmpeg(build_command(ffmpeg, partial), timeout_seconds)
        if not partial.is_file() or partial.stat().st_size == 0:
            raise SubtitleMuxError("FFmpeg returned success without a non-empty output")
        verify(_probe_streams(partial, ffprobe, timeout_seconds))
        _publish(partial, output, overwrite=overwrite)
    finally:
        partial.unlink(missing_ok=True)


def mux_generated_english_subtitles(
    *,
    video_path: str | Path,
    subtitle_path: str | Path,
    output_path: str | Path,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    timeout_seconds: float = 3600.0,
    overwrite: bool = False,
) -> SubtitleMuxResult:
    """Append a generated English SRT track, stream-copying every source stream.

    ``video_path`` is the source for subtitle-only work or the already assembled
    video for a restore/upscale/subtitle job. The output container is selected by
    its ``.mp4`` or ``.mkv`` suffix. MP4 converts only the generated SRT stream to
    ``mov_text``; Matroska keeps it as SubRip. Existing streams always use copy.
    An existing subtitle track that the output container cannot hold is rejected
    before FFmpeg runs.
    """
    source = Path(video_path).resolve(strict=True)
    subtitle = Path(subtitle_path).resolve(strict=True)
    if not source.is_file() or not subtitle.is_file():
        raise SubtitleMuxError("video and generated subtitle artifacts must be regular files")
    if subtitle.suffix.casefold() != ".srt":
        raise SubtitleMuxError("generated subtitle artifact must be an .srt file")
    if subtitle.stat().st_size == 0:
        raise SubtitleMuxError("generated subtitle artifact is empty")
    output = _validated_output(output_path, overwrite=overwrite)
    if source == output or subtitle == output:
        raise SubtitleMuxError("output_path must differ from video_path and subtitle_path")

    ffmpeg = _executable(ffmpeg_path, "ffmpeg")
    ffprobe = _executable(ffprobe_path, "ffprobe")
    source_streams = _probe_streams(source, ffprobe, timeout_seconds)
    source_video = _single_video(source_streams)
    source_subtitle_codecs = _subtitle_codecs(source_streams)
    source_subtitle_count = len(source_subtitle_codecs)
    container = output.suffix.casefold()[1:]
    if not subtitle_codecs_fit_container(source_subtitle_codecs, container):
        raise SubtitleMuxError(_incompatible_message(source_subtitle_codecs, container))
    generated_ordinal = source_subtitle_count
    expected_generated_codec = "mov_text" if container == "mp4" else "subrip"
    preserved_source_streams = (
        [stream for stream in source_streams if stream.get("codec_type") in {"video", "audio", "subtitle"}]
        if container == "mp4"
        else source_streams
    )
    def build_command(ffmpeg_exe: str, partial: Path) -> list[str]:
        command = [
            ffmpeg_exe,
            "-hide_banner", "-nostdin", "-xerror", "-n",
            "-i", str(source),
            "-i", str(subtitle),
            *( ["-map", "0:v:0", "-map", "0:a?", "-map", "0:s?"] if container == "mp4" else ["-map", "0"] ),
            "-map", "1:s:0",
            "-map_metadata", "0",
            "-map_chapters", "0",
            "-c", "copy",
        ]
        if container == "mp4":
            command.extend([f"-c:s:{generated_ordinal}", "mov_text"])
        command.extend([
            f"-metadata:s:s:{generated_ordinal}", "language=eng",
            f"-metadata:s:s:{generated_ordinal}", "title=English (generated)",
            str(partial),
        ])
        return command

    def verify(output_streams: list[dict[str, Any]]) -> None:
        if len(output_streams) != len(preserved_source_streams) + 1:
            raise SubtitleMuxError("muxed output stream count does not match source streams plus generated subtitle")
        if container == "mp4":
            expected_preserved = _ordered_streams_by_type(preserved_source_streams)
            actual_preserved = _ordered_streams_by_type(output_streams[:-1])
        else:
            expected_preserved = preserved_source_streams
            actual_preserved = output_streams[:-1]
        if len(expected_preserved) != len(actual_preserved):
            raise SubtitleMuxError("muxed output changed the preserved stream counts by type")
        for source_stream, output_stream in zip(expected_preserved, actual_preserved):
            if (source_stream.get("codec_type"), source_stream.get("codec_name")) != (
                output_stream.get("codec_type"), output_stream.get("codec_name")
            ):
                raise SubtitleMuxError("muxed output changed a source stream codec or stream type")
            if not _stream_tags_match(source_stream, output_stream):
                raise SubtitleMuxError("muxed output changed preserved source stream metadata")
        generated = output_streams[-1]
        generated_tags = generated.get("tags") if isinstance(generated.get("tags"), dict) else {}
        if generated.get("codec_type") != "subtitle" or generated.get("codec_name") != expected_generated_codec:
            raise SubtitleMuxError("muxed output does not contain the expected generated subtitle codec")
        if str(generated_tags.get("language", "")).casefold() not in {"eng", "en"}:
            raise SubtitleMuxError("generated subtitle track is missing its English language tag")

    _mux_and_publish(
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        output=output,
        build_command=build_command,
        verify=verify,
        timeout_seconds=timeout_seconds,
        overwrite=overwrite,
    )
    return SubtitleMuxResult(
        output_path=str(output),
        source_path=str(source),
        source_video_codec=str(source_video["codec_name"]),
        generated_subtitle_codec=expected_generated_codec,
        source_subtitle_streams_preserved=source_subtitle_count,
    )


def mux_preserving_source_subtitles(
    *,
    video_path: str | Path,
    subtitle_source_path: str | Path,
    output_path: str | Path,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    timeout_seconds: float = 3600.0,
    overwrite: bool = False,
) -> SubtitleMuxResult:
    """Attach the source's existing subtitle tracks to an assembled video. Generates nothing.

    Every video and audio stream of ``video_path`` and every subtitle stream of
    ``subtitle_source_path`` is stream-copied. The assembled video must not already
    carry subtitles, and the source must carry at least one. Codec compatibility with
    the output container is checked before FFmpeg runs.
    """
    video = Path(video_path).resolve(strict=True)
    source = Path(subtitle_source_path).resolve(strict=True)
    if not video.is_file() or not source.is_file():
        raise SubtitleMuxError("video and subtitle source artifacts must be regular files")
    output = _validated_output(output_path, overwrite=overwrite)
    if output in {video, source}:
        raise SubtitleMuxError("output_path must differ from video_path and subtitle_source_path")

    ffmpeg = _executable(ffmpeg_path, "ffmpeg")
    ffprobe = _executable(ffprobe_path, "ffprobe")
    video_streams = _probe_streams(video, ffprobe, timeout_seconds)
    assembled_video = _single_video(video_streams)
    if any(stream.get("codec_type") == "subtitle" for stream in video_streams):
        raise SubtitleMuxError("assembled video must not already contain subtitle streams")
    source_streams = _probe_streams(source, ffprobe, timeout_seconds)
    source_subtitle_codecs = _subtitle_codecs(source_streams)
    if not source_subtitle_codecs:
        raise SubtitleMuxError("subtitle source has no subtitle streams to preserve")
    container = output.suffix.casefold()[1:]
    if not subtitle_codecs_fit_container(source_subtitle_codecs, container):
        raise SubtitleMuxError(_incompatible_message(source_subtitle_codecs, container))

    def build_command(ffmpeg_exe: str, partial: Path) -> list[str]:
        return [
            ffmpeg_exe,
            "-hide_banner", "-nostdin", "-xerror", "-n",
            "-i", str(video),
            "-i", str(source),
            "-map", "0",
            "-map", "1:s",
            "-map_metadata", "0",
            "-map_chapters", "0",
            "-c", "copy",
            str(partial),
        ]

    def verify(output_streams: list[dict[str, Any]]) -> None:
        expected_count = len(video_streams) + len(source_subtitle_codecs)
        if len(output_streams) != expected_count:
            raise SubtitleMuxError("preserved output stream count does not match video streams plus source subtitles")
        for source_stream, output_stream in zip(video_streams, output_streams):
            if (source_stream.get("codec_type"), source_stream.get("codec_name")) != (
                output_stream.get("codec_type"), output_stream.get("codec_name")
            ):
                raise SubtitleMuxError("preserved output changed a video or audio stream codec or stream type")
        if _subtitle_codecs(output_streams) != source_subtitle_codecs:
            raise SubtitleMuxError("preserved output does not retain the source subtitle codecs")

    _mux_and_publish(
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        output=output,
        build_command=build_command,
        verify=verify,
        timeout_seconds=timeout_seconds,
        overwrite=overwrite,
    )
    return SubtitleMuxResult(
        output_path=str(output),
        source_path=str(source),
        source_video_codec=str(assembled_video["codec_name"]),
        generated_subtitle_codec=None,
        source_subtitle_streams_preserved=len(source_subtitle_codecs),
    )


__all__ = [
    "MKV_SUBTITLE_CODECS",
    "MP4_SUBTITLE_CODECS",
    "SubtitleMuxError",
    "SubtitleMuxResult",
    "mux_generated_english_subtitles",
    "mux_preserving_source_subtitles",
    "resolve_subtitle_container",
    "subtitle_codecs_fit_container",
]
