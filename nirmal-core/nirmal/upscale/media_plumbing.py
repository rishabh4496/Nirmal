"""PyAV frame-window encoding and verified output publication."""

from __future__ import annotations

import os
import logging
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import cast

import av
import numpy as np
from av.video.codeccontext import VideoCodecContext
from av.video.reformatter import Colorspace

from nirmal.upscale.contract import (
    EngineAdapter,
    FrameIdentity,
    FrameOutput,
    StreamGeometry,
    WindowSpec,
    check_window_output,
)
from nirmal.upscale.decode import iter_windows
from nirmal.upscale.probe import classify_color, probe_video
from nirmal.upscale.segmentation import PartSpec, verify_part
from nirmal.upscale.spandrel_adapter import create_spandrel_adapter

_PLUMBING_WINDOW_SIZE = 32
logger = logging.getLogger(__name__)


class MediaPlumbingError(ValueError):
    """Raised when real media cannot satisfy the runner plumbing contract."""

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code


@dataclass(frozen=True)
class PartEncodeResult:
    """Summary of the exact frames encoded into one temporary part file."""

    frame_count: int
    first_pts: int
    last_pts: int
    time_base: Fraction


@dataclass(frozen=True)
class MergeResult:
    """Frame and timestamp summary for a closed, renamed merged container."""

    path: str
    frame_count: int
    first_pts: int
    last_pts: int
    time_base: Fraction


@dataclass(frozen=True)
class OutputVerdict:
    """Full-decode output verification result for the output_verify stage."""

    verified: bool
    reason_code: str
    detail: str
    frame_count: int | None = None
    first_pts: int | None = None
    last_pts: int | None = None
    time_base: Fraction | None = None
    duration_seconds: float | None = None


@dataclass(frozen=True)
class _VideoStats:
    width: int
    height: int
    fps_num: int
    fps_den: int
    time_base: Fraction
    frame_count: int
    frame_pts: tuple[int, ...]
    first_pts: int
    last_pts: int
    duration: Fraction | None
    color_primaries: int
    color_transfer: int
    color_space: int
    color_range: int


def _output_format(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    formats = {".mp4": "mp4", ".mkv": "matroska"}
    if suffix not in formats:
        raise MediaPlumbingError("unsupported_container", "Output path must end in .mp4 or .mkv.")
    return suffix, formats[suffix]


def _select_encoder() -> tuple[str, str]:
    if "libx264" in av.codecs_available:
        return "libx264", "yuv444p"
    if "mpeg4" in av.codecs_available:
        return "mpeg4", "yuv420p"
    raise MediaPlumbingError("encoder_missing", "Neither libx264 nor mpeg4 is available in PyAV.")


def _source_rgb_geometry(path: str | Path) -> StreamGeometry:
    """Read the source dimensions and exact timing used by the frame adapter."""
    source = Path(path)
    probe = probe_video(str(source))
    try:
        with av.open(source, mode="r") as container:
            stream = container.streams.video[0]
            time_base = stream.time_base
    except (av.error.FFmpegError, OSError, ValueError, IndexError) as exc:
        raise MediaPlumbingError("source_probe_failed", f"Could not inspect source stream: {exc}") from exc
    if time_base is None:
        raise MediaPlumbingError("missing_time_base", "Source video stream has no time base.")
    return StreamGeometry(
        width=probe.width,
        height=probe.height,
        pix_fmt="rgb24",
        color_primaries=probe.color_primaries,
        color_transfer=probe.color_transfer,
        color_space=probe.color_space,
        color_range=probe.color_range,
        fps_num=probe.fps_num,
        fps_den=probe.fps_den,
        frame_count=probe.frame_count,
        time_base_num=int(time_base.numerator),
        time_base_den=int(time_base.denominator),
    )


def _inspect_video(path: str | Path) -> _VideoStats:
    """Fully decode one video and collect actual stream timing/geometry facts."""
    source = Path(path)
    try:
        with av.open(source, mode="r") as container:
            streams = container.streams.video
            if not streams:
                raise MediaPlumbingError("no_video", f"Container has no video stream: {source}")
            stream = streams[0]
            time_base = stream.time_base
            rate = stream.average_rate or stream.guessed_rate
            if time_base is None:
                raise MediaPlumbingError("missing_time_base", f"Video stream has no time base: {source}")
            if rate is None or rate.numerator <= 0 or rate.denominator <= 0:
                raise MediaPlumbingError("unknown_frame_rate", f"Video stream has no valid frame rate: {source}")

            codec = stream.codec_context
            frame_count = 0
            frame_pts: list[int] = []
            first_pts: int | None = None
            last_pts: int | None = None
            previous_pts: int | None = None
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise MediaPlumbingError("missing_pts", f"Decoded frame {frame_count} has no PTS: {source}")
                pts = int(frame.pts)
                if previous_pts is not None and pts <= previous_pts:
                    raise MediaPlumbingError(
                        "non_monotonic_pts",
                        f"Decoded PTS is not strictly increasing at frame {frame_count}: {source}",
                    )
                if first_pts is None:
                    first_pts = pts
                last_pts = pts
                previous_pts = pts
                frame_pts.append(pts)
                frame_count += 1

            if frame_count == 0 or first_pts is None or last_pts is None:
                raise MediaPlumbingError("empty_video", f"Video stream contains no decodable frames: {source}")

            duration = (
                Fraction(last_pts - first_pts) * time_base
                + Fraction(rate.denominator, rate.numerator)
            )

            return _VideoStats(
                width=int(codec.width),
                height=int(codec.height),
                fps_num=int(rate.numerator),
                fps_den=int(rate.denominator),
                time_base=Fraction(time_base.numerator, time_base.denominator),
                frame_count=frame_count,
                frame_pts=tuple(frame_pts),
                first_pts=first_pts,
                last_pts=last_pts,
                duration=duration,
                color_primaries=int(codec.color_primaries or 0),
                color_transfer=int(codec.color_trc or 0),
                color_space=int(codec.colorspace or 0),
                color_range=int(codec.color_range or 0),
            )
    except MediaPlumbingError:
        raise
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        raise MediaPlumbingError("decode_failed", f"Could not fully decode {source}: {exc}") from exc


def _validate_part_boundaries(
    stats: Sequence[_VideoStats],
    *,
    source_frame_pts: Sequence[int] | None = None,
) -> None:
    """Validate adjacent encoded parts against exact source PTS or observed VFR intervals."""
    if not stats:
        return
    if source_frame_pts is not None:
        expected_pts = tuple(int(value) for value in source_frame_pts)
        expected_count = sum(item.frame_count for item in stats)
        if len(expected_pts) != expected_count:
            raise MediaPlumbingError(
                "part_range_gap",
                f"Source PTS count {len(expected_pts)} does not match merged part frame count {expected_count}.",
            )
        if any(right <= left for left, right in pairwise(expected_pts)):
            raise MediaPlumbingError("part_range_gap", "Source PTS must be strictly increasing across merge parts.")
        offset = 0
        for item in stats:
            expected = expected_pts[offset : offset + item.frame_count]
            actual = tuple(getattr(item, "frame_pts", ()))
            if actual != expected:
                raise MediaPlumbingError(
                    "part_range_gap",
                    f"Part PTS range at frame {offset} does not match the planned source timeline.",
                )
            offset += item.frame_count
        return

    observed_intervals = [
        Fraction(right - left) * item.time_base
        for item in stats
        for left, right in pairwise(item.frame_pts)
        if right > left
    ]
    for previous, current in pairwise(stats):
        boundary_interval = Fraction(current.first_pts - previous.last_pts) * previous.time_base
        if boundary_interval <= 0:
            raise MediaPlumbingError(
                "part_range_gap",
                f"Parts overlap or are not strictly increasing in PTS: {previous.last_pts} then {current.first_pts}.",
            )
        if observed_intervals:
            minimum_interval, maximum_interval = min(observed_intervals), max(observed_intervals)
        else:
            minimum_interval = maximum_interval = Fraction(previous.fps_den, previous.fps_num)
        if not minimum_interval <= boundary_interval <= maximum_interval:
            raise MediaPlumbingError(
                "part_range_gap",
                "Part boundary interval is outside the observed source frame interval range: "
                f"parts are not contiguous in PTS: {boundary_interval} not in "
                f"{minimum_interval}..{maximum_interval}.",
            )


def _configure_output_stream(
    container: av.container.OutputContainer,
    geometry: StreamGeometry,
    time_base: Fraction,
    color_tags: tuple[int, int, int, int],
) -> av.video.stream.VideoStream:
    encoder, pixel_format = _select_encoder()
    frame_rate = Fraction(geometry.fps_num, geometry.fps_den)
    stream = cast(av.video.stream.VideoStream, container.add_stream(encoder, rate=frame_rate))
    codec = cast(VideoCodecContext, stream.codec_context)
    codec.width = geometry.width
    codec.height = geometry.height
    codec.pix_fmt = pixel_format
    codec.time_base = time_base
    codec.color_primaries, codec.color_trc, codec.colorspace, codec.color_range = color_tags
    if encoder == "libx264":
        codec.options = {"preset": "ultrafast", "crf": "0", "bf": "0"}
    stream.time_base = time_base
    return stream


def _encode_rgb_frame(
    container: av.container.OutputContainer,
    stream: av.video.stream.VideoStream,
    pixels: np.ndarray,
    pts: int,
    time_base: Fraction,
) -> None:
    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
    frame.pts = pts
    frame.time_base = time_base
    for packet in stream.encode(frame):
        container.mux(packet)


def _publish_no_overwrite(temporary: Path, final: Path) -> None:
    """Publish a sibling temp file atomically, failing if final already exists."""
    publication_source = temporary
    staged: Path | None = None
    if temporary.parent.resolve() != final.parent.resolve():
        descriptor, staged_name = tempfile.mkstemp(
            prefix=f".{final.stem}.",
            suffix=final.suffix,
            dir=final.parent,
        )
        os.close(descriptor)
        staged = Path(staged_name)
        try:
            shutil.copyfile(temporary, staged)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        publication_source = staged

    try:
        os.link(publication_source, final)
    except BaseException:
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise
    if staged is not None:
        _unlink_published_temp_best_effort(staged)
    _unlink_published_temp_best_effort(temporary)


def _unlink_published_temp_best_effort(path: Path) -> None:
    try:
        path.unlink()
    except OSError as exc:
        logger.warning("Published media, but could not remove temporary sibling %s: %s", path, exc)


def encode_part(
    source_path: str | Path,
    spec: PartSpec,
    out_tmp_path: str | Path,
    *,
    adapter: EngineAdapter,
) -> PartEncodeResult:
    """Decode and encode exactly one owned global frame range to a temp file.

    Context frames are decoded and passed into each adapter window, but output
    frames are selected by their global IDs inside the PartSpec. The function
    writes only ``out_tmp_path``; callers use ``finalize_part`` to publish it.
    """
    source = Path(source_path)
    temporary = Path(out_tmp_path)
    _output_format(temporary)
    if temporary.exists():
        raise FileExistsError(f"Temporary part path already exists: {temporary}")
    if spec.start_frame < 0 or spec.end_frame < spec.start_frame:
        raise MediaPlumbingError("invalid_part_range", "PartSpec must be a non-empty inclusive frame range.")

    probe = probe_video(str(source))
    color_verdict = classify_color(probe)
    if not color_verdict.accepted:
        raise MediaPlumbingError("unsupported_color_profile", color_verdict.detail)
    if probe.frame_count is not None and spec.end_frame >= probe.frame_count:
        raise MediaPlumbingError("part_out_of_range", "PartSpec extends beyond the probed source frame count.")
    with av.open(source, mode="r") as input_container:
        source_stream = input_container.streams.video[0]
        source_time_base = source_stream.time_base
        if source_time_base is None:
            raise MediaPlumbingError("missing_time_base", "Source video stream has no time base.")
        actual_time_base = Fraction(source_time_base.numerator, source_time_base.denominator)
        if actual_time_base != Fraction(spec.time_base_num, spec.time_base_den):
            raise MediaPlumbingError("time_base_mismatch", "PartSpec time base does not match the source stream.")
        source_codec = source_stream.codec_context
        source_color_tags = (
            int(source_codec.color_primaries),
            int(source_codec.color_trc),
            int(source_codec.colorspace),
            int(source_codec.color_range),
        )

    context_frames = max(
        spec.context_before,
        spec.context_after,
        adapter.capabilities().temporal_context,
    )
    output_container: av.container.OutputContainer | None = None
    output_stream: av.video.stream.VideoStream | None = None
    output_geometry: StreamGeometry | None = None
    frame_count = 0
    first_pts: int | None = None
    last_pts: int | None = None
    expected_index = spec.start_frame
    try:
        for decoded_window, identities, frames in iter_windows(
            str(source),
            window_size=_PLUMBING_WINDOW_SIZE,
            context=context_frames,
            start_frame=spec.start_frame,
        ):
            core_start = max(decoded_window.start, spec.start_frame)
            core_end = min(decoded_window.end, spec.end_frame + 1)
            if core_start >= core_end:
                continue
            window = WindowSpec(
                start=core_start,
                end=core_end,
                context_before=core_start - identities[0].index,
                context_after=identities[-1].index + 1 - core_end,
            )
            outputs = adapter.process_window(frames, window, identities)
            if not outputs:
                raise MediaPlumbingError("empty_adapter_output", "Adapter returned no core frames for a non-empty window.")
            if output_geometry is None:
                output_geometry = outputs[0].geometry
                if output_geometry.time_base_num != spec.time_base_num or output_geometry.time_base_den != spec.time_base_den:
                    raise MediaPlumbingError("time_base_mismatch", "Adapter output geometry changed the source time base.")
                output_container = av.open(temporary, mode="w", format=_output_format(temporary)[1])
                output_stream = _configure_output_stream(
                    output_container,
                    output_geometry,
                    actual_time_base,
                    source_color_tags,
                )
            check_window_output(window, identities, outputs, output_geometry)

            for output in outputs:
                if output.identity.index != expected_index:
                    raise MediaPlumbingError("frame_identity_mismatch", "Adapter output skipped or reordered an owned frame.")
                if output.identity.pts is None:
                    raise MediaPlumbingError("missing_pts", "Owned output frame has no source PTS.")
                if (
                    output.identity.time_base_num != spec.time_base_num
                    or output.identity.time_base_den != spec.time_base_den
                ):
                    raise MediaPlumbingError("time_base_mismatch", "Adapter changed a frame identity time base.")
                if output.pixels.shape != (output.geometry.height, output.geometry.width, 3):
                    raise MediaPlumbingError("invalid_pixel_shape", "Adapter pixels do not match output geometry.")
                assert output_container is not None and output_stream is not None
                _encode_rgb_frame(
                    output_container,
                    output_stream,
                    output.pixels,
                    output.identity.pts,
                    actual_time_base,
                )
                if first_pts is None:
                    first_pts = output.identity.pts
                last_pts = output.identity.pts
                frame_count += 1
                expected_index += 1

            if decoded_window.end >= spec.end_frame + 1:
                break

        if frame_count != spec.frame_count or expected_index != spec.end_frame + 1:
            raise MediaPlumbingError(
                "frame_count_mismatch",
                f"Encoded {frame_count} frames; PartSpec owns {spec.frame_count}.",
            )
        if first_pts != spec.first_pts or last_pts != spec.last_pts:
            raise MediaPlumbingError(
                "pts_mismatch",
                f"Encoded PTS bounds {first_pts}..{last_pts}; expected {spec.first_pts}..{spec.last_pts}.",
            )
        if output_container is None or output_stream is None:
            raise MediaPlumbingError("empty_part", "No source frames matched the requested PartSpec.")
        for packet in output_stream.encode(None):
            output_container.mux(packet)
        output_container.close()
        output_container = None

        verdict = verify_part(temporary, spec)
        if not verdict.verified:
            raise MediaPlumbingError("part_verification_failed", verdict.detail)
        return PartEncodeResult(frame_count, int(first_pts), int(last_pts), actual_time_base)
    except BaseException:
        try:
            if output_container is not None:
                output_container.close()
        except BaseException:
            pass
        try:
            temporary.unlink(missing_ok=True)
        except BaseException:
            pass
        raise


def finalize_part(
    tmp_path: str | Path,
    final_path: str | Path,
    *,
    overwrite: bool = False,
) -> None:
    """Atomically publish a closed temporary part, refusing collisions by default."""
    temporary = Path(tmp_path)
    final = Path(final_path)
    if not temporary.is_file():
        raise FileNotFoundError(f"Temporary part does not exist: {temporary}")
    if overwrite:
        os.replace(temporary, final)
    else:
        _publish_no_overwrite(temporary, final)


def publish_verified_spandrel_part(
    source_path: str | Path,
    spec: PartSpec,
    out_tmp_path: str | Path,
    final_path: str | Path,
    *,
    model_id: str,
    weights_root: str | Path | None,
) -> PartEncodeResult:
    """Load a verified Spandrel model, encode and verify a part, then publish it.

    Model provenance, artifact byte count, SHA-256, and Spandrel loadability are
    checked before any inference. ``encode_part`` owns PyAV decode/windowing and
    full part verification; publication is the final atomic rename.
    """
    input_geometry = _source_rgb_geometry(source_path)
    adapter = create_spandrel_adapter(model_id, weights_root, input_geometry)
    result = encode_part(source_path, spec, out_tmp_path, adapter=adapter)
    try:
        finalize_part(out_tmp_path, final_path)
    except BaseException:
        Path(out_tmp_path).unlink(missing_ok=True)
        raise
    return result


def merge_parts(
    part_paths_in_order: Sequence[str | Path],
    out_path: str | Path,
    *,
    source_frame_pts: Sequence[int] | None = None,
) -> MergeResult:
    """Concatenate contiguous verified part media into one closed container.

    Input parts are fully decoded before writing. When the planned source PTS
    sequence is supplied, every part is checked against it; otherwise adjoining
    boundaries must fall within the source intervals observed in the parts. The
    merged file is written to a sibling temp
    path, closed, then atomically renamed. The output_verify gate remains a
    separate call to ``verify_output`` after assembly.
    """
    if not part_paths_in_order:
        raise MediaPlumbingError("no_parts", "At least one ready part is required for merge.")
    final = Path(out_path)
    _, container_format = _output_format(final)
    part_probes = [probe_video(str(path)) for path in part_paths_in_order]
    for probe in part_probes:
        color_verdict = classify_color(probe)
        if not color_verdict.accepted:
            raise MediaPlumbingError("unsupported_color_profile", color_verdict.detail)
    stats = [_inspect_video(path) for path in part_paths_in_order]
    first = stats[0]
    for previous, current in pairwise(stats):
        if (
            current.width != first.width
            or current.height != first.height
            or current.fps_num != first.fps_num
            or current.fps_den != first.fps_den
            or current.time_base != first.time_base
        ):
            raise MediaPlumbingError("part_geometry_mismatch", "All merge parts must share geometry, rate, and time base.")
    _validate_part_boundaries(stats, source_frame_pts=source_frame_pts)

    final.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{final.stem}.",
        suffix=final.suffix,
        dir=final.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    output_container: av.container.OutputContainer | None = None
    try:
        output_container = av.open(temporary, mode="w", format=container_format)
        geometry = StreamGeometry(
            width=first.width,
            height=first.height,
            pix_fmt="rgb24",
            color_primaries="bt709",
            color_transfer="bt709",
            color_space="bt709",
            color_range="jpeg",
            fps_num=first.fps_num,
            fps_den=first.fps_den,
            frame_count=sum(item.frame_count for item in stats),
            time_base_num=first.time_base.numerator,
            time_base_den=first.time_base.denominator,
        )
        color_tags = (
            first.color_primaries,
            first.color_transfer,
            first.color_space,
            first.color_range,
        )
        output_stream = _configure_output_stream(output_container, geometry, first.time_base, color_tags)
        total_frames = 0
        for part_path in part_paths_in_order:
            with av.open(Path(part_path), mode="r") as input_container:
                input_stream = input_container.streams.video[0]
                for source_frame in input_container.decode(input_stream):
                    if source_frame.pts is None:
                        raise MediaPlumbingError("missing_pts", f"Merge input frame has no PTS: {part_path}")
                    rgb_frame = source_frame.reformat(
                        format="rgb24",
                        src_colorspace=Colorspace.ITU709,
                        dst_colorspace=Colorspace.ITU709,
                    )
                    _encode_rgb_frame(
                        output_container,
                        output_stream,
                        np.asarray(rgb_frame.to_ndarray(), dtype=np.uint8),
                        int(source_frame.pts),
                        first.time_base,
                    )
                    total_frames += 1
        for packet in output_stream.encode(None):
            output_container.mux(packet)
        output_time_base_value = output_stream.time_base
        if output_time_base_value is None:
            raise MediaPlumbingError("missing_time_base", "Merged output stream has no time base.")
        output_container.close()
        output_container = None
        if total_frames != sum(item.frame_count for item in stats):
            raise MediaPlumbingError("frame_count_mismatch", "Merge input frame count changed during encoding.")
        merged_stats = _inspect_video(temporary)
        if merged_stats.frame_count != total_frames:
            raise MediaPlumbingError(
                "frame_count_mismatch",
                "Closed merged output did not decode to the encoded frame count.",
            )
        if (
            Fraction(merged_stats.first_pts) * merged_stats.time_base
            != Fraction(first.first_pts) * first.time_base
            or Fraction(merged_stats.last_pts) * merged_stats.time_base
            != Fraction(stats[-1].last_pts) * first.time_base
        ):
            raise MediaPlumbingError(
                "timestamp_precision_loss",
                "The selected container cannot preserve the input PTS timeline exactly.",
            )
        _publish_no_overwrite(temporary, final)
        return MergeResult(
            path=str(final),
            frame_count=merged_stats.frame_count,
            first_pts=merged_stats.first_pts,
            last_pts=merged_stats.last_pts,
            time_base=merged_stats.time_base,
        )
    except BaseException:
        try:
            if output_container is not None:
                output_container.close()
        except BaseException:
            pass
        try:
            temporary.unlink(missing_ok=True)
        except BaseException:
            pass
        raise


def verify_output(
    path: str | Path,
    expected_frame_count: int,
    expected_first_pts: int,
    expected_last_pts: int,
    time_base: Fraction,
) -> OutputVerdict:
    """Fully decode an assembled output and verify count, PTS, and duration."""
    try:
        stats = _inspect_video(path)
    except MediaPlumbingError as exc:
        return OutputVerdict(False, exc.reason_code, str(exc))

    if stats.time_base != time_base:
        return OutputVerdict(
            False,
            "time_base_mismatch",
            f"Output time base {stats.time_base} does not match expected {time_base}.",
            frame_count=stats.frame_count,
            first_pts=stats.first_pts,
            last_pts=stats.last_pts,
            time_base=stats.time_base,
        )
    if stats.frame_count != expected_frame_count:
        return OutputVerdict(
            False,
            "frame_count_mismatch",
            f"Decoded {stats.frame_count} frames; expected {expected_frame_count}.",
            frame_count=stats.frame_count,
            first_pts=stats.first_pts,
            last_pts=stats.last_pts,
            time_base=stats.time_base,
        )
    if stats.first_pts != expected_first_pts or stats.last_pts != expected_last_pts:
        return OutputVerdict(
            False,
            "pts_mismatch",
            f"Decoded PTS range {stats.first_pts}..{stats.last_pts}; expected {expected_first_pts}..{expected_last_pts}.",
            frame_count=stats.frame_count,
            first_pts=stats.first_pts,
            last_pts=stats.last_pts,
            time_base=stats.time_base,
        )

    frame_duration = Fraction(stats.fps_den, stats.fps_num)
    expected_duration = expected_frame_count * frame_duration
    actual_duration = stats.duration
    if actual_duration is None:
        actual_duration = Fraction(stats.last_pts - stats.first_pts) * stats.time_base + frame_duration
    if abs(actual_duration - expected_duration) > frame_duration:
        return OutputVerdict(
            False,
            "duration_mismatch",
            "Decoded output duration differs from expected frame duration by more than one frame.",
            frame_count=stats.frame_count,
            first_pts=stats.first_pts,
            last_pts=stats.last_pts,
            time_base=stats.time_base,
            duration_seconds=float(actual_duration),
        )
    return OutputVerdict(
        True,
        "verified",
        "The assembled container decoded fully with the expected frame count, PTS bounds, monotonicity, and duration.",
        frame_count=stats.frame_count,
        first_pts=stats.first_pts,
        last_pts=stats.last_pts,
        time_base=stats.time_base,
        duration_seconds=float(actual_duration),
    )
