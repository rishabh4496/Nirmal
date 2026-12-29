"""PyAV input probing and strict SDR BT.709 classification.

Color classification checks rules in this order: fully verified SDR BT.709
acceptance, HDR transfer, BT.2020 primaries, missing/unspecified metadata,
unsupported bit depth for otherwise BT.709 tags, unsupported pixel format, and
finally any other tagged color combination.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc


class ProbeError(ValueError):
    """Raised when a video cannot be probed or has no video stream."""


@dataclass(frozen=True)
class VideoProbe:
    """Stream metadata read from a video container."""

    path: str
    container: str
    video_codec: str
    width: int
    height: int
    fps_num: int
    fps_den: int
    duration_seconds: float | None
    frame_count: int | None
    pix_fmt: str
    bit_depth: int
    color_primaries: str | None
    color_transfer: str | None
    color_space: str | None
    color_range: str | None
    audio_stream_count: int
    subtitle_stream_count: int


@dataclass(frozen=True)
class ColorVerdict:
    """The result of applying the supported input color policy."""

    accepted: bool
    reason_code: str
    detail: str


def _enum_name(enum_type: type[Any], value: int | None) -> str | None:
    if value is None:
        return None
    try:
        member = enum_type(value)
    except (TypeError, ValueError):
        return f"unknown-{value}"
    return member.name.lower().replace("_", "-")


def _color_space_name(value: int | None) -> str | None:
    """Map PyAV's FFmpeg colorspace integer to the classifier's stable name."""
    if value is None:
        return None
    # PyAV's Colorspace enum calls the BT.709 entry ITU709 and BT.2020 BT2020.
    names = {1: "bt709", 9: "bt2020"}
    if value in names:
        return names[value]
    from av.video.reformatter import Colorspace

    return _enum_name(Colorspace, value)


def _bit_depth(codec_context: Any) -> int:
    raw_depth = int(codec_context.bits_per_raw_sample or 0)
    if raw_depth > 0:
        return raw_depth

    video_format = codec_context.format
    if video_format is None:
        return 0
    component_depths = [int(component.bits) for component in video_format.components]
    return max(component_depths, default=0)


def _fraction_parts(value: Any | None) -> tuple[int, int]:
    if value is None or value.denominator == 0:
        return 0, 1
    return int(value.numerator), int(value.denominator)


def probe_video(path: str) -> VideoProbe:
    """Read container, video, color, audio, and subtitle metadata with PyAV."""
    source = Path(path)
    if not source.is_file():
        raise ProbeError(f"Video file does not exist or is not a file: {path}")

    try:
        with av.open(str(source), mode="r") as container:
            video_streams = container.streams.video
            if not video_streams:
                raise ProbeError(f"Container has no video stream: {path}")

            stream = video_streams[0]
            codec = stream.codec_context
            frame_rate = stream.average_rate or stream.guessed_rate
            fps_num, fps_den = _fraction_parts(frame_rate)
            stream_time_base = stream.time_base
            duration_seconds: float | None = None
            if stream.duration is not None and stream_time_base is not None:
                duration_seconds = float(stream.duration * stream_time_base)
            elif container.duration is not None:
                duration_seconds = float(container.duration / av.time_base)

            pixel_format = codec.format
            if pixel_format is None:
                pixel_format = stream.format
            pix_fmt = pixel_format.name if pixel_format is not None else "unknown"

            format_name = container.format.name if container.format is not None else "unknown"
            frame_count = int(stream.frames) if stream.frames > 0 else None

            return VideoProbe(
                path=str(source),
                container=format_name,
                video_codec=codec.name or "unknown",
                width=int(codec.width),
                height=int(codec.height),
                fps_num=fps_num,
                fps_den=fps_den,
                duration_seconds=duration_seconds,
                frame_count=frame_count,
                pix_fmt=pix_fmt,
                bit_depth=_bit_depth(codec),
                color_primaries=_enum_name(ColorPrimaries, codec.color_primaries),
                color_transfer=_enum_name(ColorTrc, codec.color_trc),
                color_space=_color_space_name(codec.colorspace),
                color_range=_enum_name(ColorRange, codec.color_range),
                audio_stream_count=len(container.streams.audio),
                subtitle_stream_count=len(container.streams.subtitles),
            )
    except ProbeError:
        raise
    except Exception as exc:
        raise ProbeError(f"Could not read video container {path}: {exc}") from exc


def classify_color(probe: VideoProbe) -> ColorVerdict:
    """Apply the ordered SDR BT.709 input acceptance and rejection rules."""
    tags_are_bt709 = (
        probe.color_primaries == "bt709"
        and probe.color_transfer == "bt709"
        and probe.color_space == "bt709"
    )
    if (
        tags_are_bt709
        and probe.bit_depth == 8
        and probe.pix_fmt in {"yuv420p", "yuv422p", "yuv444p"}
    ):
        return ColorVerdict(True, "sdr_bt709", "Verified 8-bit SDR BT.709 input.")
    if probe.color_transfer in {"smpte2084", "arib-std-b67"}:
        return ColorVerdict(False, "hdr_transfer", "HDR transfer characteristics are not supported.")
    if probe.color_primaries == "bt2020":
        return ColorVerdict(False, "wide_gamut", "BT.2020 primaries are not supported.")
    metadata = (probe.color_primaries, probe.color_transfer, probe.color_space)
    if any(value is None or value == "unspecified" for value in metadata):
        return ColorVerdict(
            False,
            "unknown_color_metadata",
            "Color primaries, transfer, and colorspace must all be explicitly tagged.",
        )
    if probe.bit_depth != 8 and tags_are_bt709:
        return ColorVerdict(
            False,
            "unsupported_bit_depth",
            f"Only 8-bit BT.709 input is supported; found {probe.bit_depth}-bit.",
        )
    if probe.pix_fmt not in {"yuv420p", "yuv422p", "yuv444p"}:
        return ColorVerdict(
            False,
            "unsupported_pix_fmt",
            f"Pixel format {probe.pix_fmt!r} is not supported.",
        )
    return ColorVerdict(
        False,
        "unsupported_color_space",
        "The tagged color primaries, transfer, or colorspace are not supported.",
    )
