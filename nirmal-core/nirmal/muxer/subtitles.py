"""Attach generated English SRT to completed video without re-encoding video.

The subtitle worker owns generation and passes a completed SRT artifact here.
This module only remuxes local media and fails closed if FFmpeg cannot retain
the source streams in the requested container.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SubtitleMuxError(RuntimeError):
    """A generated subtitle could not be attached while preserving source media."""


@dataclass(frozen=True, slots=True)
class SubtitleMuxResult:
    output_path: str
    source_path: str
    source_video_codec: str
    generated_subtitle_codec: str
    source_subtitle_streams_preserved: int
    video_reencoded: bool = False


def _executable(explicit: str | None, name: str) -> str:
    value = explicit or shutil.which(name)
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
    """
    source = Path(video_path).resolve(strict=True)
    subtitle = Path(subtitle_path).resolve(strict=True)
    output = Path(output_path).resolve(strict=False)
    if not source.is_file() or not subtitle.is_file():
        raise SubtitleMuxError("video and generated subtitle artifacts must be regular files")
    if subtitle.suffix.casefold() != ".srt":
        raise SubtitleMuxError("generated subtitle artifact must be an .srt file")
    if subtitle.stat().st_size == 0:
        raise SubtitleMuxError("generated subtitle artifact is empty")
    if output.suffix.casefold() not in {".mkv", ".mp4"}:
        raise SubtitleMuxError("subtitle output must use an .mkv or .mp4 container")
    if source == output or subtitle == output:
        raise SubtitleMuxError("output_path must differ from video_path and subtitle_path")
    if output.exists() and not overwrite:
        raise SubtitleMuxError(f"output path already exists: {output}")

    ffmpeg = _executable(ffmpeg_path, "ffmpeg")
    ffprobe = _executable(ffprobe_path, "ffprobe")
    source_streams = _probe_streams(source, ffprobe, timeout_seconds)
    source_video = [stream for stream in source_streams if stream.get("codec_type") == "video"]
    if len(source_video) != 1 or not isinstance(source_video[0].get("codec_name"), str):
        raise SubtitleMuxError("source must contain exactly one identifiable video stream")
    source_subtitle_count = sum(stream.get("codec_type") == "subtitle" for stream in source_streams)
    generated_subtitle_ordinal = source_subtitle_count
    generated_codec = "mov_text" if output.suffix.casefold() == ".mp4" else "copy"
    expected_generated_codec = "mov_text" if output.suffix.casefold() == ".mp4" else "subrip"

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial_path(output)
    command = [
        ffmpeg,
        "-hide_banner", "-nostdin", "-xerror", "-n",
        "-i", str(source),
        "-i", str(subtitle),
        "-map", "0",
        "-map", "1:s:0",
        "-map_metadata", "0",
        "-map_chapters", "0",
        "-c", "copy",
    ]
    if generated_codec != "copy":
        command.extend([f"-c:s:{generated_subtitle_ordinal}", generated_codec])
    command.extend([
        f"-metadata:s:s:{generated_subtitle_ordinal}", "language=eng",
        f"-metadata:s:s:{generated_subtitle_ordinal}", "title=English (generated)",
        str(partial),
    ])

    try:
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
        if not partial.is_file() or partial.stat().st_size == 0:
            raise SubtitleMuxError("FFmpeg returned success without a non-empty output")

        output_streams = _probe_streams(partial, ffprobe, timeout_seconds)
        if len(output_streams) != len(source_streams) + 1:
            raise SubtitleMuxError("muxed output stream count does not match source streams plus generated subtitle")
        for source_stream, output_stream in zip(source_streams, output_streams):
            if (source_stream.get("codec_type"), source_stream.get("codec_name")) != (
                output_stream.get("codec_type"), output_stream.get("codec_name")
            ):
                raise SubtitleMuxError("muxed output changed a source stream codec or stream type")
        generated = output_streams[-1]
        generated_tags = generated.get("tags") if isinstance(generated.get("tags"), dict) else {}
        if generated.get("codec_type") != "subtitle" or generated.get("codec_name") != expected_generated_codec:
            raise SubtitleMuxError("muxed output does not contain the expected generated subtitle codec")
        if str(generated_tags.get("language", "")).casefold() not in {"eng", "en"}:
            raise SubtitleMuxError("generated subtitle track is missing its English language tag")
        _publish(partial, output, overwrite=overwrite)
        return SubtitleMuxResult(
            output_path=str(output),
            source_path=str(source),
            source_video_codec=str(source_video[0]["codec_name"]),
            generated_subtitle_codec=expected_generated_codec,
            source_subtitle_streams_preserved=source_subtitle_count,
        )
    finally:
        partial.unlink(missing_ok=True)


__all__ = ["SubtitleMuxError", "SubtitleMuxResult", "mux_generated_english_subtitles"]
