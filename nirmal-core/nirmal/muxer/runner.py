"""No-overwrite FFmpeg execution for proven copy concat and NVENC fallback."""

from __future__ import annotations

import os
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from nirmal.scanner.probe import probe_media
from nirmal.scanner.types import MediaProbe

from .planner import (
    MuxAssessment,
    MuxSegment,
    MuxStrategy,
    assess_copy_concat,
    build_full_stream_nvenc_command,
    build_stream_copy_command,
    concat_manifest_text,
    verify_full_timeline_video,
    verify_full_stream_output,
    verify_stream_copy_video_content,
)


class MuxExecutionError(RuntimeError):
    """Raised when the selected FFmpeg path fails before producing a valid file."""


@dataclass(frozen=True, slots=True)
class MuxExecution:
    strategy: MuxStrategy
    output_path: str
    command: tuple[str, ...]
    stderr_tail: str
    fallback_reasons: tuple[str, ...] = ()


def _run(command: Sequence[str], partial_path: Path, *, timeout_seconds: float) -> str:
    try:
        completed = subprocess.run(
            list(command),
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        partial_path.unlink(missing_ok=True)
        raise MuxExecutionError("FFmpeg mux timed out; incomplete output was removed") from exc
    except subprocess.CalledProcessError as exc:
        partial_path.unlink(missing_ok=True)
        detail = (exc.stderr or exc.stdout or "FFmpeg returned a nonzero exit code")[-6000:].strip()
        raise MuxExecutionError(f"FFmpeg mux failed; incomplete output was removed: {detail}") from exc
    except OSError as exc:
        raise MuxExecutionError(f"FFmpeg could not start ({type(exc).__name__})") from exc
    if not partial_path.is_file() or partial_path.stat().st_size == 0:
        partial_path.unlink(missing_ok=True)
        raise MuxExecutionError("FFmpeg returned success without a non-empty output")
    return (completed.stderr or "")[-6000:].strip()


def _partial_path(output_path: Path) -> Path:
    return output_path.with_name(f".{output_path.stem}.nirmal-{uuid.uuid4().hex}.partial{output_path.suffix}")


def _publish_partial(partial_path: Path, output_path: Path) -> None:
    """Publish without replacing a path that another process created meanwhile."""

    try:
        os.link(partial_path, output_path)
    except FileExistsError as exc:
        partial_path.unlink(missing_ok=True)
        raise MuxExecutionError("output path was created by another process; partial output was removed") from exc
    except OSError as exc:
        partial_path.unlink(missing_ok=True)
        raise MuxExecutionError(f"completed output could not be published atomically ({type(exc).__name__})") from exc
    partial_path.unlink(missing_ok=True)


def run_stream_copy(
    *,
    source_path: str | Path,
    segments: Iterable[MuxSegment],
    output_path: str | Path,
    source_probe: MediaProbe,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    timeout_seconds: float = 3600.0,
) -> MuxExecution:
    """Run copy concat only after the planner proves all packet boundaries safe."""

    segments = tuple(segments)
    output = Path(output_path).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(str(output))
    assessment = assess_copy_concat(source_probe, segments)
    if assessment.strategy is not MuxStrategy.STREAM_COPY_CONCAT:
        raise MuxExecutionError("stream-copy concat is unsafe: " + ", ".join(assessment.reasons))
    manifest = output.parent / f".nirmal-concat-{uuid.uuid4().hex}.ffconcat"
    partial = _partial_path(output)
    try:
        manifest.write_text(concat_manifest_text(segments), encoding="utf-8", newline="\n")
        command = build_stream_copy_command(
            source_path=source_path,
            segments=segments,
            concat_manifest_path=manifest,
            output_path=partial,
            source_probe=source_probe,
            ffmpeg_path=ffmpeg_path,
        )
        stderr = _run(command, partial, timeout_seconds=timeout_seconds)
        problems = verify_full_stream_output(
            source_path=source_path,
            output_path=partial,
            ffprobe_path=(
                ffprobe_path
                or (str(Path(ffmpeg_path).with_name("ffprobe" + Path(ffmpeg_path).suffix)) if ffmpeg_path else None)
            ),
        )
        problems += verify_stream_copy_video_content(
            source_path=source_path,
            output_path=partial,
            segments=segments,
            ffprobe_path=(
                ffprobe_path
                or (str(Path(ffmpeg_path).with_name("ffprobe" + Path(ffmpeg_path).suffix)) if ffmpeg_path else None)
            ),
        )
        if problems:
            raise MuxExecutionError("stream-copy output failed packet/timeline verification: " + ", ".join(problems))
        _publish_partial(partial, output)
        return MuxExecution(MuxStrategy.STREAM_COPY_CONCAT, str(output), tuple(command), stderr)
    finally:
        manifest.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def run_full_stream_nvenc(
    *,
    source_path: str | Path,
    composed_video_path: str | Path,
    output_path: str | Path,
    source_probe: MediaProbe | None = None,
    composed_probe: MediaProbe | None = None,
    output_codec: str = "h264",
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    timeout_seconds: float = 3600.0,
) -> MuxExecution:
    """Run the NVDEC/NVENC path after checking full-timeline frame timestamps."""

    source_metadata = source_probe or probe_media(source_path)
    composed_metadata = composed_probe or probe_media(composed_video_path)
    problems = verify_full_timeline_video(source_metadata, composed_metadata)
    if problems:
        raise MuxExecutionError("full-stream fallback input is unsafe: " + ", ".join(problems))
    output = Path(output_path).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(str(output))
    partial = _partial_path(output)
    command = build_full_stream_nvenc_command(
        composed_video_path=composed_video_path,
        source_path=source_path,
        output_path=partial,
        output_codec=output_codec,
        ffmpeg_path=ffmpeg_path,
    )
    try:
        stderr = _run(command, partial, timeout_seconds=timeout_seconds)
        problems = verify_full_stream_output(
            source_path=source_path,
            output_path=partial,
            ffprobe_path=ffprobe_path,
        )
        if problems:
            raise MuxExecutionError("full-stream output failed timeline verification: " + ", ".join(problems))
        _publish_partial(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    return MuxExecution(MuxStrategy.FULL_STREAM_NVDEC_NVENC, str(output), tuple(command), stderr)


def run_mux(
    *,
    source_path: str | Path,
    segments: Iterable[MuxSegment],
    output_path: str | Path,
    composed_video_path: str | Path | None = None,
    source_probe: MediaProbe | None = None,
    composed_probe: MediaProbe | None = None,
    output_codec: str = "h264",
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    timeout_seconds: float = 3600.0,
) -> MuxExecution:
    """Select stream-copy or full-timeline NVENC from measured source evidence.

    MPEG-TS, VFR, discontinuous, or otherwise unproven packet boundaries always
    select the NVDEC/NVENC path. That path requires a separately composed video
    whose decoded frame timestamps have already been checked against the source.
    """

    source_metadata = source_probe or probe_media(source_path)
    source_resolved = str(Path(source_path).resolve(strict=True))
    if str(Path(source_metadata.path).resolve(strict=True)) != source_resolved:
        raise MuxExecutionError("source probe belongs to a different media file")
    ordered_segments = tuple(segments)
    assessment: MuxAssessment = assess_copy_concat(source_metadata, ordered_segments)
    if assessment.strategy is MuxStrategy.STREAM_COPY_CONCAT:
        return run_stream_copy(
            source_path=source_path,
            segments=ordered_segments,
            output_path=output_path,
            source_probe=source_metadata,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            timeout_seconds=timeout_seconds,
        )
    if composed_video_path is None:
        raise MuxExecutionError(
            "source requires full-stream NVDEC/NVENC fallback but composed_video_path is missing: "
            + ", ".join(assessment.reasons)
        )
    execution = run_full_stream_nvenc(
        source_path=source_path,
        composed_video_path=composed_video_path,
        output_path=output_path,
        source_probe=source_metadata,
        composed_probe=composed_probe,
        output_codec=output_codec,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        timeout_seconds=timeout_seconds,
    )
    return MuxExecution(
        strategy=execution.strategy,
        output_path=execution.output_path,
        command=execution.command,
        stderr_tail=execution.stderr_tail,
        fallback_reasons=assessment.reasons,
    )
