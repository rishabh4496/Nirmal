"""Closed-GOP planning and verified packet splicing for H.264 and HEVC.

The planner works from packet NAL headers and presentation timestamps. The
executor re-encodes complete dirty closed GOPs, copies complete clean GOPs, and
publishes only after both FFmpeg decode and packet identity checks pass.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Literal


@dataclass(frozen=True, slots=True)
class GopSpan:
    index: int
    start_display_idx: int
    end_display_idx: int
    start_packet_index: int
    end_packet_index: int
    start_pts: int
    end_pts: int
    start_dts: int


@dataclass(frozen=True, slots=True)
class SmartSpliceSegment:
    kind: Literal["clean", "dirty"]
    start_display_idx: int
    end_display_idx: int
    start_gop_index: int
    end_gop_index: int


@dataclass(frozen=True, slots=True)
class SmartSplicePlan:
    eligible: bool
    reasons: tuple[str, ...]
    gops: tuple[GopSpan, ...]
    segments: tuple[SmartSpliceSegment, ...]
    dirty_frame_indices: tuple[int, ...]
    clean_gop_ranges: tuple[tuple[int, int], ...]
    dirty_gop_ranges: tuple[tuple[int, int], ...]
    total_video_frames: int
    total_gops: int
    copied_gop_count: int
    reencoded_gop_count: int
    seam_count: int
    source_codec: str | None
    container_name: str | None
    video_stream_index: int | None


@dataclass(frozen=True, slots=True)
class _PacketInfo:
    pts: int
    dts: int
    duration: int
    payload: bytes
    packet_index: int


@dataclass(frozen=True, slots=True)
class _Inspection:
    source_path: str
    gops: tuple[GopSpan, ...]
    reasons: tuple[str, ...]
    packet_info: tuple[_PacketInfo, ...]
    pts_to_display: dict[int, int]
    display_pts: tuple[int, ...]
    time_base: Fraction | None
    codec_name: str | None
    container_name: str | None
    video_stream_index: int | None
    extradata: bytes
    nal_length_size: int
    packet_annexb: bool
    width: int
    height: int
    pix_fmt: str | None
    rate: Fraction | None
    metadata: dict[str, str]
    stream_metadata: dict[str, str]
    color: tuple[int | None, int | None, int | None, int | None, tuple[int, int] | None]


_H264_STRIPPED = {6, 7, 8, 9, 12}
_HEVC_STRIPPED = {32, 33, 34, 35, 38, 39, 40}


def _codec_family(codec_name: str | None) -> str | None:
    if codec_name is None:
        return None
    name = codec_name.casefold().replace("-", "_")
    if name in {"h264", "avc", "libx264", "libx264rgb", "h264_nvenc", "nvenc_h264"}:
        return "h264"
    if name in {"hevc", "h265", "libx265", "hevc_nvenc", "nvenc_hevc"}:
        return "hevc"
    if "av1" in name:
        return "av1"
    if name == "vp9":
        return "vp9"
    return name


def _annexb_units(payload: bytes) -> tuple[bytes, ...]:
    starts: list[tuple[int, int]] = []
    index = 0
    while index + 3 <= len(payload):
        if payload[index:index + 4] == b"\x00\x00\x00\x01":
            starts.append((index, 4))
            index += 4
        elif payload[index:index + 3] == b"\x00\x00\x01":
            starts.append((index, 3))
            index += 3
        else:
            index += 1
    if not starts:
        raise ValueError("Annex-B packet contains no start code")
    units: list[bytes] = []
    for pos, (start, prefix_size) in enumerate(starts):
        data_start = start + prefix_size
        data_end = starts[pos + 1][0] if pos + 1 < len(starts) else len(payload)
        unit = payload[data_start:data_end].rstrip(b"\x00")
        if not unit:
            raise ValueError("Annex-B packet contains an empty NAL unit")
        units.append(unit)
    return tuple(units)


def _split_nal_units(payload: bytes, *, is_annexb: bool, nal_length_size: int) -> tuple[bytes, ...]:
    if not payload:
        raise ValueError("packet payload is empty")
    if is_annexb:
        return _annexb_units(payload)
    if nal_length_size < 1 or nal_length_size > 4:
        raise ValueError(f"invalid NAL length size {nal_length_size}")
    units: list[bytes] = []
    offset = 0
    try:
        while offset < len(payload):
            if offset + nal_length_size > len(payload):
                raise ValueError("truncated NAL length")
            size = int.from_bytes(payload[offset:offset + nal_length_size], "big")
            offset += nal_length_size
            if size <= 0 or offset + size > len(payload):
                raise ValueError("invalid or truncated NAL payload")
            units.append(payload[offset:offset + size])
            offset += size
    except ValueError:
        if payload.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
            return _annexb_units(payload)
        raise
    if not units:
        raise ValueError("packet contains no NAL units")
    return tuple(units)


def _payload_is_annexb(payload: bytes, nal_length_size: int) -> bool:
    try:
        _split_nal_units(payload, is_annexb=False, nal_length_size=nal_length_size)
        return False
    except ValueError:
        return payload.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01"))


def _pack_nal_units(units: Iterable[bytes], *, is_annexb: bool, nal_length_size: int) -> bytes:
    if is_annexb:
        return b"".join(b"\x00\x00\x00\x01" + unit for unit in units)
    packed = bytearray()
    max_size = (1 << (8 * nal_length_size)) - 1
    for unit in units:
        if len(unit) > max_size:
            raise ValueError("NAL unit does not fit configured length field")
        packed.extend(len(unit).to_bytes(nal_length_size, "big"))
        packed.extend(unit)
    return bytes(packed)


def _h264_slice_type(nal: bytes) -> int | None:
    if len(nal) < 2:
        return None
    rbsp = bytearray()
    zeroes = 0
    for value in nal[1:]:
        if zeroes >= 2 and value == 3:
            zeroes = 0
            continue
        rbsp.append(value)
        zeroes = zeroes + 1 if value == 0 else 0
    bit = 0

    def read_ue() -> int:
        nonlocal bit
        zero_count = 0
        while bit < len(rbsp) * 8:
            byte = rbsp[bit // 8]
            value = (byte >> (7 - bit % 8)) & 1
            bit += 1
            if value:
                break
            zero_count += 1
        else:
            raise ValueError("truncated H.264 slice header")
        suffix = 0
        for _ in range(zero_count):
            if bit >= len(rbsp) * 8:
                raise ValueError("truncated H.264 slice header")
            suffix = (suffix << 1) | ((rbsp[bit // 8] >> (7 - bit % 8)) & 1)
            bit += 1
        return (1 << zero_count) - 1 + suffix

    try:
        read_ue()  # first_mb_in_slice
        return read_ue() % 5
    except ValueError:
        return None


def classify_random_access_packet(codec_name: str, payload: bytes, *, is_annexb: bool = False, nal_length_size: int = 4) -> str | None:
    """Return ``closed_idr``, ``open_random_access`` or ``None`` from packet NALs."""
    family = _codec_family(codec_name)
    if family not in {"h264", "hevc"}:
        raise ValueError(f"unsupported NAL codec {codec_name!r}")
    units = _split_nal_units(payload, is_annexb=is_annexb, nal_length_size=nal_length_size)
    if family == "h264":
        if any((unit[0] & 0x1F) == 5 for unit in units):
            return "closed_idr"
        for unit in units:
            if (unit[0] & 0x1F) == 1 and _h264_slice_type(unit) == 2:
                return "open_random_access"
        return None

    nal_types = {(unit[0] >> 1) & 0x3F for unit in units if len(unit) >= 2}
    if 20 in nal_types:
        return "closed_idr"
    if nal_types.intersection({8, 9, 16, 17, 18, 19, 21}):
        return "open_random_access"
    return None


def normalize_packet_payload_sha256(
    codec_name: str,
    payload: bytes,
    *,
    is_annexb: bool = False,
    nal_length_size: int = 4,
) -> str:
    """Hash only H.264/HEVC slice NAL units, ignoring seam metadata NALs."""
    family = _codec_family(codec_name)
    if family not in {"h264", "hevc"}:
        raise ValueError(f"unsupported NAL codec {codec_name!r}")
    units = _split_nal_units(payload, is_annexb=is_annexb, nal_length_size=nal_length_size)
    stripped = _H264_STRIPPED if family == "h264" else _HEVC_STRIPPED
    if family == "h264":
        slices = [
            unit for unit in units
            if (unit[0] & 0x1F) not in stripped and (unit[0] & 0x1F) in {1, 2, 3, 4, 5, 19, 20, 21}
        ]
    else:
        slices = [
            unit for unit in units
            if ((unit[0] >> 1) & 0x3F) not in stripped and ((unit[0] >> 1) & 0x3F) < 32
        ]
    return hashlib.sha256(b"".join(slices)).hexdigest()


def _container_supported(name: str) -> bool:
    lowered = name.casefold()
    return any(token in lowered for token in ("mov", "mp4", "matroska", "mkv"))


def _nal_config(extradata: bytes, family: str) -> tuple[int, tuple[bytes, ...]]:
    if not extradata:
        return 4, ()
    try:
        if family == "h264" and len(extradata) >= 7 and extradata[0] == 1:
            length_size = (extradata[4] & 3) + 1
            offset = 6
            units: list[bytes] = []
            sps_count = extradata[5] & 0x1F
            for _ in range(sps_count):
                size = int.from_bytes(extradata[offset:offset + 2], "big")
                offset += 2
                units.append(extradata[offset:offset + size])
                offset += size
            pps_count = extradata[offset]
            offset += 1
            for _ in range(pps_count):
                size = int.from_bytes(extradata[offset:offset + 2], "big")
                offset += 2
                units.append(extradata[offset:offset + size])
                offset += size
            return length_size, tuple(units)
        if family == "hevc" and len(extradata) >= 23 and extradata[0] == 1:
            length_size = (extradata[21] & 3) + 1
            arrays_count = extradata[22]
            offset = 23
            units = []
            for _ in range(arrays_count):
                nal_type = extradata[offset] & 0x3F
                count = int.from_bytes(extradata[offset + 1:offset + 3], "big")
                offset += 3
                if nal_type in {32, 33, 34}:
                    for _ in range(count):
                        size = int.from_bytes(extradata[offset:offset + 2], "big")
                        offset += 2
                        units.append(extradata[offset:offset + size])
                        offset += size
                else:
                    for _ in range(count):
                        size = int.from_bytes(extradata[offset:offset + 2], "big")
                        offset += 2 + size
            return length_size, tuple(units)
        if extradata.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
            return 4, _annexb_units(extradata)
    except (IndexError, ValueError, OverflowError):
        return 4, ()
    return 4, ()


def _scan_video_gops(
    source_path: str | Path,
    *,
    container_format: str | None = None,
    video_stream_index: int | None = None,
) -> _Inspection:
    import av

    path = Path(source_path)
    reasons: list[str] = []
    with av.open(str(path), mode="r") as container:
        videos = list(container.streams.video)
        if not videos:
            return _Inspection(str(path), (), ("no_video_stream",), (), {}, (), None, None, container.format.name, None, b"", 4, False, 0, 0, None, None, {}, {}, (None, None, None, None, None))
        stream = next((item for item in videos if item.index == video_stream_index), None) if video_stream_index is not None else videos[0]
        if stream is None:
            return _Inspection(str(path), (), ("video_stream_not_found",), (), {}, (), None, None, container.format.name, video_stream_index, b"", 4, False, 0, 0, None, None, {}, {}, (None, None, None, None, None))
        codec_name = stream.codec_context.name
        family = _codec_family(codec_name)
        container_name = container.format.name or ""
        if not _container_supported(container_name) or (container_format is not None and not _container_supported(container_format)):
            reasons.append("container_unsupported")
        if family not in {"h264", "hevc"}:
            reasons.append("codec_unsupported")

        extradata = bytes(stream.codec_context.extradata or b"")
        nal_length_size, _ = _nal_config(extradata, family or "h264")
        if not extradata:
            reasons.append("missing_extradata")
        stream_tb = Fraction(stream.time_base) if stream.time_base is not None else None
        packets: list[_PacketInfo] = []
        random_access: list[tuple[int, str]] = []
        packet_annexb: bool | None = None
        for packet in container.demux(stream):
            if packet.size <= 0:
                continue
            if packet.pts is None or packet.dts is None:
                reasons.append("missing_timestamps")
                continue
            payload = bytes(packet)
            info = _PacketInfo(int(packet.pts), int(packet.dts), int(packet.duration or 0), payload, len(packets))
            packets.append(info)
            if packet_annexb is None:
                packet_annexb = _payload_is_annexb(payload, nal_length_size)
            if family in {"h264", "hevc"}:
                try:
                    access = classify_random_access_packet(
                        family,
                        payload,
                        is_annexb=bool(packet_annexb),
                        nal_length_size=nal_length_size,
                    )
                except ValueError:
                    reasons.append("corrupt_packet")
                    continue
                if access is not None:
                    random_access.append((info.packet_index, access))

        pts_values = [packet.pts for packet in packets]
        if not packets:
            reasons.append("empty_video_stream")
        if len(set(pts_values)) != len(pts_values):
            reasons.append("non_monotonic_timestamps")
        dts_values = [packet.dts for packet in packets]
        if any(right <= left for left, right in zip(dts_values, dts_values[1:])):
            reasons.append("non_monotonic_timestamps")
        display_pts = tuple(sorted(pts_values))
        pts_to_display = {pts: index for index, pts in enumerate(display_pts)}
        if len(display_pts) > 2:
            rate_obj = stream.average_rate or stream.guessed_rate
            if rate_obj is not None and stream_tb is not None:
                rate = Fraction(rate_obj)
                expected_step = Fraction(1, 1) / rate
                if any(
                    abs(Fraction(pts - display_pts[0]) * stream_tb - index * expected_step) > stream_tb
                    for index, pts in enumerate(display_pts)
                ):
                    reasons.append("variable_frame_rate")
            else:
                deltas = [right - left for left, right in zip(display_pts, display_pts[1:])]
                if any(delta != deltas[0] for delta in deltas[1:]):
                    reasons.append("variable_frame_rate")

        idr_starts = [index for index, kind in random_access if kind == "closed_idr"]
        if family in {"h264", "hevc"} and packets:
            if any(kind == "open_random_access" for _, kind in random_access):
                reasons.append("open_gop_not_closed_idr")
            if not idr_starts or idr_starts[0] != 0:
                reasons.append("open_gop_not_closed_idr")
        spans: list[GopSpan] = []
        if idr_starts and idr_starts[0] == 0:
            starts = idr_starts
            for gop_index, packet_start in enumerate(starts):
                packet_end = starts[gop_index + 1] if gop_index + 1 < len(starts) else len(packets)
                display_indices = [pts_to_display[packets[index].pts] for index in range(packet_start, packet_end)]
                if not display_indices:
                    continue
                display_start = min(display_indices)
                display_end = max(display_indices)
                if display_end - display_start + 1 != packet_end - packet_start:
                    reasons.append("open_gop_not_closed_idr")
                    continue
                display_pts_for_gop = display_pts[display_start:display_end + 1]
                spans.append(
                    GopSpan(
                        index=len(spans),
                        start_display_idx=display_start,
                        end_display_idx=display_end,
                        start_packet_index=packet_start,
                        end_packet_index=packet_end - 1,
                        start_pts=display_pts_for_gop[0],
                        end_pts=display_pts_for_gop[-1],
                        start_dts=packets[packet_start].dts,
                    )
                )
            ordered = sorted(spans, key=lambda span: span.start_display_idx)
            if ordered and (ordered[0].start_display_idx != 0 or ordered[-1].end_display_idx != len(packets) - 1):
                reasons.append("open_gop_not_closed_idr")
            if ordered and any(left.end_display_idx + 1 != right.start_display_idx for left, right in zip(ordered, ordered[1:])):
                reasons.append("open_gop_not_closed_idr")
            spans = ordered

        reasons = list(dict.fromkeys(reasons))
        if reasons:
            spans = []
        ctx = stream.codec_context
        sar_obj = ctx.sample_aspect_ratio
        sar = (int(sar_obj.numerator), int(sar_obj.denominator)) if sar_obj is not None and sar_obj.denominator else None
        color = (
            int(ctx.color_primaries) if ctx.color_primaries is not None else None,
            int(ctx.color_trc) if ctx.color_trc is not None else None,
            int(ctx.colorspace) if ctx.colorspace is not None else None,
            int(ctx.color_range) if ctx.color_range is not None else None,
            sar,
        )
        rate_obj = stream.average_rate or stream.guessed_rate
        rate = Fraction(rate_obj) if rate_obj is not None else None
        metadata = {str(k): str(v) for k, v in dict(container.metadata or {}).items()}
        stream_metadata = {str(k): str(v) for k, v in dict(stream.metadata or {}).items()}
        return _Inspection(
            str(path), tuple(spans), tuple(reasons), tuple(packets), pts_to_display, display_pts, stream_tb,
            codec_name, container_name, stream.index, extradata, nal_length_size,
            bool(packet_annexb), int(ctx.width or 0), int(ctx.height or 0),
            getattr(ctx.format, "name", None), rate, metadata, stream_metadata, color,
        )


def inspect_video_gops(
    source_path: str | Path,
    *,
    container_format: str | None = None,
    video_stream_index: int | None = None,
) -> tuple[tuple[GopSpan, ...], tuple[str, ...]]:
    """Inspect decode-order packets and return display-index GOP spans and reasons."""
    inspection = _scan_video_gops(
        source_path,
        container_format=container_format,
        video_stream_index=video_stream_index,
    )
    return inspection.gops, inspection.reasons


def _merged_ranges(spans: Iterable[GopSpan], dirty_indexes: set[int], *, want_dirty: bool) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    for span in spans:
        is_dirty = span.index in dirty_indexes
        if is_dirty != want_dirty:
            continue
        if ranges and ranges[-1][1] + 1 == span.start_display_idx:
            ranges[-1] = (ranges[-1][0], span.end_display_idx)
        else:
            ranges.append((span.start_display_idx, span.end_display_idx))
    return tuple(ranges)


def _build_plan(
    inspection: _Inspection,
    dirty_frame_indices: Iterable[int],
    *,
    target_codec: str,
) -> SmartSplicePlan:
    raw_dirty = tuple(dirty_frame_indices)
    total_frames = len(inspection.packet_info)
    dirty: set[int] = set()
    for index in raw_dirty:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"dirty frame index must be an integer: {index!r}")
        if index < 0 or index >= total_frames:
            raise ValueError(f"dirty frame index {index} is outside [0, {total_frames - 1}]")
        dirty.add(index)

    reasons = list(inspection.reasons)
    if inspection.codec_name is not None and _codec_family(inspection.codec_name) != _codec_family(target_codec):
        reasons.append("codec_mismatch")
    dirty_gops = {
        span.index
        for span in inspection.gops
        if any(span.start_display_idx <= frame_index <= span.end_display_idx for frame_index in dirty)
    }
    if inspection.gops and len(dirty_gops) == len(inspection.gops):
        reasons.append("all_gops_dirty")

    segments: list[SmartSpliceSegment] = []
    for span in inspection.gops:
        kind: Literal["clean", "dirty"] = "dirty" if span.index in dirty_gops else "clean"
        if segments and segments[-1].kind == kind:
            previous = segments[-1]
            segments[-1] = SmartSpliceSegment(kind, previous.start_display_idx, span.end_display_idx, previous.start_gop_index, span.index)
        else:
            segments.append(SmartSpliceSegment(kind, span.start_display_idx, span.end_display_idx, span.index, span.index))
    clean_ranges = _merged_ranges(inspection.gops, dirty_gops, want_dirty=False)
    dirty_ranges = _merged_ranges(inspection.gops, dirty_gops, want_dirty=True)
    seam_count = sum(left.kind != right.kind for left, right in zip(segments, segments[1:]))
    return SmartSplicePlan(
        eligible=not reasons,
        reasons=tuple(dict.fromkeys(reasons)),
        gops=inspection.gops,
        segments=tuple(segments),
        dirty_frame_indices=tuple(sorted(dirty)),
        clean_gop_ranges=clean_ranges,
        dirty_gop_ranges=dirty_ranges,
        total_video_frames=total_frames,
        total_gops=len(inspection.gops),
        copied_gop_count=sum(span.index not in dirty_gops for span in inspection.gops),
        reencoded_gop_count=len(dirty_gops),
        seam_count=seam_count,
        source_codec=inspection.codec_name,
        container_name=inspection.container_name,
        video_stream_index=inspection.video_stream_index,
    )


def plan_gop_splice(
    source_path: str | Path,
    dirty_frame_indices: Iterable[int],
    *,
    target_codec: str,
    container_format: str | None = None,
    video_stream_index: int | None = None,
) -> SmartSplicePlan:
    inspection = _scan_video_gops(
        source_path,
        container_format=container_format,
        video_stream_index=video_stream_index,
    )
    return _build_plan(inspection, dirty_frame_indices, target_codec=target_codec)


def _cancelled(cancel_event: threading.Event | None, cancel_check: Any) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set()) or bool(cancel_check is not None and cancel_check())


def _reformat_rgb_frame(av: Any, rgb: Any, *, pix_fmt: str, source_color: tuple[int | None, int | None, int | None, int | None, tuple[int, int] | None]) -> Any:
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    src_space = source_color[2]
    dst_space = source_color[2]
    src_range = av.video.reformatter.ColorRange.JPEG
    dst_range_value = source_color[3]
    dst_range = av.video.reformatter.ColorRange(dst_range_value) if dst_range_value is not None else av.video.reformatter.ColorRange.MPEG
    if pix_fmt == "rgb24":
        return frame
    return frame.reformat(
        format=pix_fmt,
        src_colorspace=src_space,
        dst_colorspace=dst_space,
        src_color_range=src_range,
        dst_color_range=dst_range,
    )


def _decode_gop_frames(path: Path, inspection: _Inspection, span: GopSpan) -> dict[int, Any]:
    import av

    result: dict[int, Any] = {}
    with av.open(str(path), mode="r") as container:
        stream = next(item for item in container.streams.video if item.index == inspection.video_stream_index)
        container.seek(span.start_dts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            display_idx = inspection.pts_to_display.get(int(frame.pts))
            if display_idx is not None and span.start_display_idx <= display_idx <= span.end_display_idx:
                result[display_idx] = frame
                if len(result) == span.end_display_idx - span.start_display_idx + 1:
                    break
    return result


def _encode_dirty_gop(
    av: Any,
    *,
    source_stream: Any,
    inspection: _Inspection,
    span: GopSpan,
    replacements: Any,
    config: Any,
) -> tuple[tuple[tuple[int, bytes], ...], bytes, tuple[bytes, ...]]:
    family = _codec_family(inspection.codec_name) or "h264"
    frames = _decode_gop_frames(Path(inspection.source_path), inspection, span)
    expected = span.end_display_idx - span.start_display_idx + 1
    if len(frames) != expected:
        raise ValueError("dirty_gop_decode_incomplete")

    codec_name = config.video_codec
    encoder = av.CodecContext.create(codec_name, "w")
    encoder.width = inspection.width
    encoder.height = inspection.height
    encoder.pix_fmt = config.pix_fmt
    if inspection.rate is not None:
        encoder.framerate = inspection.rate
    encoder.time_base = inspection.time_base
    encoder.flags |= av.codec.context.Flags.global_header
    encoder.options = {key: value for key, value in config.codec_options}
    gop_size = expected
    decode_display_indices = [
        inspection.pts_to_display[inspection.packet_info[index].pts]
        for index in range(span.start_packet_index, span.end_packet_index + 1)
    ]
    max_b_frames = max(
        (display_idx - (packet_index - span.start_packet_index) for packet_index, display_idx in enumerate(decode_display_indices)),
        default=0,
    )
    max_b_frames = max(0, max_b_frames)
    try:
        encoder.gop_size = gop_size
        encoder.max_b_frames = max_b_frames
    except (AttributeError, TypeError, ValueError):
        pass
    encoder.options["bf"] = str(max_b_frames)
    if family == "h264":
        params = f"open-gop=0:repeat-headers=1:keyint={gop_size}:min-keyint={gop_size}:scenecut=0"
        encoder.options["x264-params"] = params
    else:
        params = f"open-gop=0:repeat-headers=1:keyint={gop_size}:min-keyint={gop_size}:scenecut=0:pools=1:frame-threads=1"
        encoder.options["x265-params"] = params
    try:
        profile = source_stream.codec_context.profile
        if profile:
            encoder.options["profile"] = str(profile).casefold()
            encoder.profile = profile
    except (AttributeError, TypeError, ValueError):
        pass
    for attr, value in zip(("color_primaries", "color_trc", "colorspace", "color_range"), inspection.color[:4]):
        if value is not None:
            try:
                setattr(encoder, attr, value)
            except (AttributeError, TypeError, ValueError):
                pass
    encoder.open()
    encoded_in_decode_order: list[tuple[int, bytes]] = []
    for display_idx in range(span.start_display_idx, span.end_display_idx + 1):
        if display_idx in replacements:
            rgb = replacements.get(display_idx)
        else:
            rgb = frames[display_idx].to_ndarray(format="rgb24")
        out_frame = _reformat_rgb_frame(av, rgb, pix_fmt=config.pix_fmt, source_color=inspection.color)
        pts = inspection.display_pts[display_idx]
        out_frame.pts = pts
        out_frame.time_base = inspection.time_base
        out_frame.pict_type = av.video.frame.PictureType.NONE
        for packet in encoder.encode(out_frame):
            if packet.pts is None:
                raise ValueError("dirty_packet_missing_pts")
            encoded_in_decode_order.append((int(packet.pts), bytes(packet)))
    for packet in encoder.encode(None):
        if packet.pts is None:
            raise ValueError("dirty_packet_missing_pts")
        encoded_in_decode_order.append((int(packet.pts), bytes(packet)))
    expected_pts = {inspection.display_pts[index] for index in range(span.start_display_idx, span.end_display_idx + 1)}
    if {pts for pts, _ in encoded_in_decode_order} != expected_pts or len(encoded_in_decode_order) != expected:
        raise ValueError("dirty_packet_timestamps_mismatch")
    extradata = bytes(encoder.extradata or b"")
    _, parameter_sets = _nal_config(extradata, family)
    return tuple(encoded_in_decode_order), extradata, parameter_sets


def _packet_hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _stream_color_signature(stream: Any) -> tuple[int | None, int | None, int | None, int | None, tuple[int, int] | None]:
    ctx = stream.codec_context
    sar_obj = ctx.sample_aspect_ratio
    sar = (int(sar_obj.numerator), int(sar_obj.denominator)) if sar_obj is not None and sar_obj.denominator else None
    return (
        int(ctx.color_primaries) if ctx.color_primaries is not None else None,
        int(ctx.color_trc) if ctx.color_trc is not None else None,
        int(ctx.colorspace) if ctx.colorspace is not None else None,
        int(ctx.color_range) if ctx.color_range is not None else None,
        sar,
    )


def _verify_spliced_output(
    source_path: Path,
    output_path: Path,
    inspection: _Inspection,
    plan: SmartSplicePlan,
    *,
    preserve_audio: bool,
    preserve_subtitles: bool,
    preserve_metadata: bool,
) -> tuple[tuple[str, ...], int, int, int, int, bool]:
    import av

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return ("ffmpeg_unavailable",), 0, 0, 0, 0, False
    check = subprocess.run(
        [ffmpeg, "-v", "error", "-xerror", "-i", str(output_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if check.returncode != 0 or check.stderr:
        detail = check.stderr.strip().replace("\r", " ").replace("\n", " ")[:500]
        return tuple(item for item in ("ffmpeg_decode_failed", detail) if item), 0, 0, 0, 0, False

    output_packet_by_time: dict[Fraction, bytes] = {}
    output_audio: list[list[bytes]] = []
    output_subtitle: list[list[bytes]] = []
    out_metadata: dict[str, str] = {}
    out_stream_metadata: dict[str, str] = {}
    out_color: tuple[int | None, int | None, int | None, int | None, tuple[int, int] | None] | None = None
    out_time_base: Fraction | None = None
    out_dimensions: tuple[int, int] | None = None
    with av.open(str(output_path), mode="r") as container:
        out_metadata = {str(k): str(v) for k, v in dict(container.metadata or {}).items()}
        videos = list(container.streams.video)
        if len(videos) != 1:
            return ("output_video_stream_count_mismatch",), 0, 0, 0, 0, False
        out_video = videos[0]
        out_color = _stream_color_signature(out_video)
        out_time_base = Fraction(out_video.time_base) if out_video.time_base is not None else None
        out_dimensions = (int(out_video.codec_context.width or 0), int(out_video.codec_context.height or 0))
        out_stream_metadata = {str(k): str(v) for k, v in dict(out_video.metadata or {}).items()}
        audio_streams = list(container.streams.audio) if preserve_audio else []
        subtitle_streams = list(container.streams.subtitles) if preserve_subtitles else []
        output_audio = [[] for _ in audio_streams]
        output_subtitle = [[] for _ in subtitle_streams]
        audio_ord = {stream.index: index for index, stream in enumerate(audio_streams)}
        subtitle_ord = {stream.index: index for index, stream in enumerate(subtitle_streams)}
        for packet in container.demux():
            if packet.size <= 0:
                continue
            if packet.stream.index == out_video.index and packet.pts is not None:
                packet_tb = Fraction(packet.time_base or out_video.time_base)
                output_packet_by_time[int(packet.pts) * packet_tb] = bytes(packet)
            elif packet.stream.index in audio_ord:
                output_audio[audio_ord[packet.stream.index]].append(bytes(packet))
            elif packet.stream.index in subtitle_ord:
                output_subtitle[subtitle_ord[packet.stream.index]].append(bytes(packet))

    source_audio: list[list[bytes]] = []
    source_subtitle: list[list[bytes]] = []
    source_color: tuple[int | None, int | None, int | None, int | None, tuple[int, int] | None] | None = None
    with av.open(str(source_path), mode="r") as container:
        source_video = next(stream for stream in container.streams.video if stream.index == inspection.video_stream_index)
        source_color = _stream_color_signature(source_video)
        source_audio_streams = list(container.streams.audio) if preserve_audio else []
        source_sub_streams = list(container.streams.subtitles) if preserve_subtitles else []
        source_audio = [[] for _ in source_audio_streams]
        source_subtitle = [[] for _ in source_sub_streams]
        audio_ord = {stream.index: index for index, stream in enumerate(source_audio_streams)}
        subtitle_ord = {stream.index: index for index, stream in enumerate(source_sub_streams)}
        for packet in container.demux():
            if packet.size <= 0:
                continue
            if packet.stream.index == source_video.index and packet.pts is not None:
                continue
            elif packet.stream.index in audio_ord:
                source_audio[audio_ord[packet.stream.index]].append(bytes(packet))
            elif packet.stream.index in subtitle_ord:
                source_subtitle[subtitle_ord[packet.stream.index]].append(bytes(packet))

    raw_matches = 0
    normalized_matches = 0
    output_family = _codec_family(inspection.codec_name) or "h264"
    for packet in inspection.packet_info:
        display_idx = inspection.pts_to_display[packet.pts]
        if not any(start <= display_idx <= end for start, end in plan.clean_gop_ranges):
            continue
        output_payload = output_packet_by_time.get(Fraction(packet.pts) * (inspection.time_base or Fraction(1, 1)))
        if output_payload is None:
            continue
        if output_payload == packet.payload:
            raw_matches += 1
        try:
            source_normalized = normalize_packet_payload_sha256(
                output_family, packet.payload, is_annexb=inspection.packet_annexb, nal_length_size=inspection.nal_length_size,
            )
            output_normalized = normalize_packet_payload_sha256(
                output_family, output_payload, is_annexb=inspection.packet_annexb, nal_length_size=inspection.nal_length_size,
            )
        except ValueError:
            continue
        if source_normalized == output_normalized:
            normalized_matches += 1

    expected_count = sum(end - start + 1 for start, end in plan.clean_gop_ranges)
    problems: list[str] = []
    if normalized_matches != expected_count:
        problems.append("clean_packet_normalized_hash_mismatch")
    if preserve_audio and source_audio != output_audio:
        problems.append("audio_packet_hash_mismatch")
    if preserve_subtitles and source_subtitle != output_subtitle:
        problems.append("subtitle_packet_hash_mismatch")
    if preserve_metadata:
        expected_meta = {k.casefold(): v for k, v in inspection.metadata.items() if k.casefold() != "encoder"}
        actual_meta = {k.casefold(): v for k, v in out_metadata.items() if k.casefold() != "encoder"}
        if any(actual_meta.get(key) != value for key, value in expected_meta.items()):
            problems.append("metadata_mismatch")
    if source_color != out_color:
        problems.append("color_metadata_mismatch")
    if out_time_base != inspection.time_base:
        problems.append("time_base_mismatch")
    if out_dimensions != (inspection.width, inspection.height):
        problems.append("video_dimensions_mismatch")
    if preserve_metadata:
        expected_stream_meta = {k.casefold(): v for k, v in inspection.stream_metadata.items() if k.casefold() != "encoder"}
        actual_stream_meta = {k.casefold(): v for k, v in out_stream_metadata.items() if k.casefold() != "encoder"}
        if any(actual_stream_meta.get(key) != value for key, value in expected_stream_meta.items()):
            problems.append("video_stream_metadata_mismatch")

    output_times: list[Fraction] = []
    with av.open(str(output_path), mode="r") as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None:
                problems.append("decoded_frame_missing_pts")
                continue
            tb = Fraction(frame.time_base or stream.time_base)
            output_times.append(int(frame.pts) * tb)
    if len(output_times) != plan.total_video_frames:
        problems.append("decoded_frame_count_mismatch")
    if any(right <= left for left, right in zip(output_times, output_times[1:])):
        problems.append("decoded_pts_not_monotonic")
    if len(output_times) == plan.total_video_frames:
        source_times = [Fraction(pts) * (inspection.time_base or Fraction(1, 1)) for pts in inspection.display_pts]
        tolerance = inspection.time_base or Fraction(1, 1)
        if any(abs(left - right) > tolerance for left, right in zip(source_times, output_times)):
            problems.append("decoded_pts_mismatch")
    return tuple(dict.fromkeys(problems)), raw_matches, normalized_matches, len(source_audio), len(source_subtitle), out_color == source_color


def execute_smart_gop_splice(
    *,
    source_path: str | Path,
    output_path: str | Path,
    replacements: Any,
    config: Any,
    cancel_event: threading.Event | None = None,
    cancel_check: Any = None,
    progress_callback: Any = None,
    pre_publish_check: Any = None,
) -> tuple[Any | None, tuple[str, ...]]:
    """Execute a closed-GOP splice; failures return reasons for a safe fallback."""
    from nirmal.muxer.frame_mux import (
        FrameMuxResult,
        FrameMuxStatus,
        _partial_sibling,
        _publish_output,
    )

    source = Path(source_path).resolve(strict=False)
    output = Path(output_path).absolute()
    if _cancelled(cancel_event, cancel_check):
        return (
            FrameMuxResult(
                status=FrameMuxStatus.CANCELLED, output_path=None, source_path=str(source), total_video_frames=0,
                replaced_frame_count=0, passthrough_frame_count=0, video_reencoded=False,
                clean_passthrough_packet_copied=False, source_video_codec=None, output_video_codec=None,
                audio_streams_copied=0, subtitle_streams_copied=0, metadata_preserved=False, timeline_verified=False,
                error_code="frame_mux_cancelled", error_message="Muxing cancelled before smart splice.",
            ),
            (),
        )
    try:
        import av

        if not source.is_file():
            return None, ("source_not_found",)
        if os.path.normcase(str(source)) == os.path.normcase(str(output.resolve(strict=False))):
            return None, ("in_place_overwrite_forbidden",)
        if output.exists() and not config.overwrite:
            return None, ("output_exists",)
        if not source.parent.exists():
            return None, ("source_not_found",)

        inspection = _scan_video_gops(
            source,
            container_format=config.output_format,
            video_stream_index=config.video_stream_index,
        )
        plan = _build_plan(inspection, replacements.frame_indices, target_codec=config.video_codec)
        if not plan.eligible:
            return None, plan.reasons
        if not inspection.packet_info:
            return None, ("empty_video_stream",)
        if inspection.width <= 0 or inspection.height <= 0 or inspection.time_base is None:
            return None, ("invalid_video_stream",)
        if replacements.expected_hw is not None and replacements.expected_hw != (inspection.height, inspection.width):
            return None, ("replacement_shape_mismatch",)
        if config.pix_fmt == "yuv420p" and (inspection.width % 2 or inspection.height % 2):
            return None, ("unsupported_dimensions",)
        if plan.reencoded_gop_count and config.pix_fmt != inspection.pix_fmt:
            return None, ("pix_fmt_mismatch",)

        output.parent.mkdir(parents=True, exist_ok=True)
        dirty_gops = {
            span.index
            for span in plan.gops
            if any(span.start_display_idx <= index <= span.end_display_idx for index in plan.dirty_frame_indices)
        }
        encoded_packets: dict[int, tuple[tuple[int, bytes], ...]] = {}
        encoder_extradata: bytes | None = None
        encoder_parameter_sets: tuple[bytes, ...] = ()
        source_family = _codec_family(inspection.codec_name) or "h264"
        with av.open(str(source), mode="r") as input_container:
            input_video = next(stream for stream in input_container.streams.video if stream.index == inspection.video_stream_index)
            for span in plan.gops:
                if span.index not in dirty_gops:
                    continue
                if _cancelled(cancel_event, cancel_check):
                    return None, ("frame_mux_cancelled",)
                try:
                    by_pts, dirty_extradata, dirty_parameter_sets = _encode_dirty_gop(
                        av, source_stream=input_video, inspection=inspection, span=span,
                        replacements=replacements, config=config,
                    )
                except Exception as exc:
                    return None, (str(exc) if str(exc) else "dirty_gop_encode_failed",)
                encoded_packets[span.index] = by_pts
                if encoder_extradata is None:
                    encoder_extradata = dirty_extradata
                    encoder_parameter_sets = dirty_parameter_sets
                elif encoder_extradata != dirty_extradata:
                    return None, ("dirty_gop_encoder_extradata_changed",)

        extradata_differs = encoder_extradata is not None and encoder_extradata != inspection.extradata
        _, source_parameter_sets = _nal_config(inspection.extradata, source_family)
        if extradata_differs and (not source_parameter_sets or not encoder_parameter_sets):
            return None, ("parameter_set_mismatch",)

        partial = _partial_sibling(output)
        packet_copied = 0
        audio_copied = 0
        subtitle_copied = 0
        dirty_to_clean_idr_pts = {
            inspection.packet_info[span.start_packet_index].pts
            for span in plan.gops
            if span.index not in dirty_gops
            and span.index > 0
            and span.index - 1 in dirty_gops
        }
        display_to_gop = {
            display_idx: span
            for span in plan.gops
            for display_idx in range(span.start_display_idx, span.end_display_idx + 1)
        }
        source_packet_by_pts = {packet.pts: packet for packet in inspection.packet_info}
        emitted_dirty_gops: set[int] = set()
        open_kwargs: dict[str, Any] = {"mode": "w"}
        if config.output_format is not None:
            open_kwargs["format"] = config.output_format
        container_metadata = {k: v for k, v in inspection.metadata.items() if k.casefold() != "encoder"} if config.preserve_metadata else {}
        try:
            with av.open(str(partial), **open_kwargs) as output_container:
                if container_metadata:
                    output_container.metadata.update(container_metadata)
                if config.preserve_metadata:
                    input_video_metadata = {k: v for k, v in inspection.stream_metadata.items() if k.casefold() != "encoder"}
                else:
                    input_video_metadata = {}
                stream_map: dict[int, Any] = {}
                subtitle_streams: list[Any] = []
                with av.open(str(source), mode="r") as input_container:
                    input_video = next(stream for stream in input_container.streams.video if stream.index == inspection.video_stream_index)
                    audio_streams = list(input_container.streams.audio) if config.preserve_audio else []
                    subtitle_streams = list(input_container.streams.subtitles) if config.preserve_subtitles else []
                    if len(input_container.streams.video) > 1 and not config.allow_multiple_video_streams:
                        return None, ("multiple_video_streams_unsupported",)
                    handled_indexes = {input_video.index, *(stream.index for stream in audio_streams), *(stream.index for stream in subtitle_streams)}
                    if config.fail_on_unsupported_streams:
                        unsupported = [
                            (stream.index, stream.type)
                            for stream in input_container.streams
                            if stream.index not in handled_indexes
                        ]
                        if unsupported:
                            return None, ("unsupported_stream_type",)
                    output_video = output_container.add_stream_from_template(input_video)
                    output_video.time_base = input_video.time_base
                    if input_video_metadata:
                        output_video.metadata.update(input_video_metadata)
                    target_container = (config.output_format or output.suffix.lstrip(".")).casefold()
                    if extradata_differs and any(token in target_container for token in ("mp4", "mov", "m4v")):
                        try:
                            output_video.codec_context.codec_tag = "avc3" if source_family == "h264" else "hev1"
                        except (AttributeError, TypeError, ValueError):
                            return None, ("parameter_set_tag_unavailable",)
                    for stream in audio_streams:
                        mapped = output_container.add_stream_from_template(stream)
                        if config.preserve_metadata:
                            mapped.metadata.update({k: v for k, v in dict(stream.metadata or {}).items() if str(k).casefold() != "encoder"})
                        stream_map[stream.index] = mapped
                    for stream in subtitle_streams:
                        mapped = output_container.add_stream_from_template(stream)
                        if config.preserve_metadata:
                            mapped.metadata.update({k: v for k, v in dict(stream.metadata or {}).items() if str(k).casefold() != "encoder"})
                        stream_map[stream.index] = mapped

                    demux_streams = [input_video, *audio_streams, *subtitle_streams]
                    for packet in input_container.demux(demux_streams):
                        if _cancelled(cancel_event, cancel_check):
                            return None, ("frame_mux_cancelled",)
                        if packet.size <= 0:
                            continue
                        if packet.stream.index == input_video.index:
                            if packet.pts is None or packet.dts is None:
                                return None, ("missing_timestamps",)
                            src_pts = int(packet.pts)
                            display_idx = inspection.pts_to_display.get(src_pts)
                            if display_idx is None:
                                return None, ("packet_display_index_missing",)
                            span = display_to_gop[display_idx]
                            if span.index in dirty_gops:
                                if span.index not in emitted_dirty_gops:
                                    encoded_group = encoded_packets.get(span.index, ())
                                    source_group = inspection.packet_info[span.start_packet_index:span.end_packet_index + 1]
                                    if len(encoded_group) != len(source_group):
                                        return None, ("dirty_packet_count_mismatch",)
                                    for slot, (encoded_pts, encoded_payload) in enumerate(encoded_group):
                                        encoder_nal_length = _nal_config(encoder_extradata or b"", source_family)[0]
                                        encoder_annexb = _payload_is_annexb(encoded_payload, encoder_nal_length)
                                        try:
                                            encoded_nals = _split_nal_units(
                                                encoded_payload,
                                                is_annexb=encoder_annexb,
                                                nal_length_size=encoder_nal_length,
                                            )
                                            clean_source_nals = _split_nal_units(
                                                source_packet_by_pts[encoded_pts].payload,
                                                is_annexb=inspection.packet_annexb,
                                                nal_length_size=inspection.nal_length_size,
                                            ) if encoded_pts in dirty_to_clean_idr_pts else ()
                                        except (KeyError, ValueError):
                                            return None, ("dirty_packet_nal_parse_failed",)
                                        is_dirty_idr = any(
                                            ((nal[0] & 0x1F) == 5 if source_family == "h264" else ((nal[0] >> 1) & 0x3F) == 20)
                                            for nal in encoded_nals
                                        )
                                        payload_nals = encoded_nals
                                        if extradata_differs and is_dirty_idr:
                                            payload_nals = list(encoder_parameter_sets) + list(encoded_nals)
                                        if extradata_differs and encoded_pts in dirty_to_clean_idr_pts:
                                            payload_nals = list(source_parameter_sets) + list(clean_source_nals)
                                        payload = _pack_nal_units(
                                            payload_nals,
                                            is_annexb=inspection.packet_annexb,
                                            nal_length_size=inspection.nal_length_size,
                                        )
                                        from av import Packet
                                        outgoing = Packet(payload)
                                        outgoing.stream = output_video
                                        outgoing.pts = encoded_pts
                                        outgoing.dts = source_group[slot].dts
                                        outgoing.duration = source_packet_by_pts[encoded_pts].duration
                                        outgoing.time_base = input_video.time_base
                                        output_container.mux(outgoing)
                                    emitted_dirty_gops.add(span.index)
                                continue
                            packet.stream = output_video
                            packet.time_base = packet.time_base or input_video.time_base
                            if extradata_differs and src_pts in dirty_to_clean_idr_pts:
                                try:
                                    source_nals = _split_nal_units(
                                        bytes(packet),
                                        is_annexb=inspection.packet_annexb,
                                        nal_length_size=inspection.nal_length_size,
                                    )
                                    seam_payload = _pack_nal_units(
                                        (*source_parameter_sets, *source_nals),
                                        is_annexb=inspection.packet_annexb,
                                        nal_length_size=inspection.nal_length_size,
                                    )
                                except ValueError:
                                    return None, ("source_seam_nal_parse_failed",)
                                from av import Packet
                                outgoing = Packet(seam_payload)
                                outgoing.stream = output_video
                                outgoing.pts = packet.pts
                                outgoing.dts = packet.dts
                                outgoing.duration = packet.duration
                                outgoing.time_base = packet.time_base
                                output_container.mux(outgoing)
                            else:
                                output_container.mux(packet)
                            packet_copied += 1
                        else:
                            mapped = stream_map.get(packet.stream.index)
                            if mapped is None:
                                continue
                            packet.stream = mapped
                            packet.time_base = packet.time_base or mapped.time_base
                            output_container.mux(packet)

                if progress_callback is not None:
                    progress_callback(plan.total_video_frames, len(plan.dirty_frame_indices))

            problems, raw_matches, normalized_matches, audio_count, subtitle_count, color_ok = _verify_spliced_output(
                source, partial, inspection, plan,
                preserve_audio=config.preserve_audio,
                preserve_subtitles=config.preserve_subtitles,
                preserve_metadata=config.preserve_metadata,
            )
            expected_clean_count = sum(end - start + 1 for start, end in plan.clean_gop_ranges)
            if problems:
                return None, problems
            if normalized_matches != expected_clean_count:
                return None, ("clean_packet_normalized_hash_mismatch",)
            if _cancelled(cancel_event, cancel_check):
                return None, ("frame_mux_cancelled",)
            if pre_publish_check is not None:
                pre_publish_check()
            if _cancelled(cancel_event, cancel_check):
                return None, ("frame_mux_cancelled",)
            if config.consume_replacements:
                for frame_index in plan.dirty_frame_indices:
                    replacements.pop(frame_index)
            _publish_output(partial, output, overwrite=config.overwrite)
            details = {
                "smart_splice": {
                    "clean_gop_ranges": list(plan.clean_gop_ranges),
                    "total_gops": plan.total_gops,
                    "copied_gop_count": plan.copied_gop_count,
                    "reencoded_gop_count": plan.reencoded_gop_count,
                    "seam_count": plan.seam_count,
                    "clean_packet_raw_match_count": raw_matches,
                    "clean_packet_normalized_match_count": normalized_matches,
                    "seam_decode_verified": True,
                    "audio_packet_copy_count": audio_count,
                    "subtitle_packet_copy_count": subtitle_count,
                    "color_metadata_verified": color_ok,
                    "encoder_parameter_sets_match_source": not extradata_differs,
                }
            }
            result = FrameMuxResult(
                status=FrameMuxStatus.COMPLETED,
                output_path=str(output),
                source_path=str(source),
                total_video_frames=plan.total_video_frames,
                replaced_frame_count=len(plan.dirty_frame_indices),
                passthrough_frame_count=packet_copied,
                video_reencoded=plan.reencoded_gop_count > 0,
                clean_passthrough_packet_copied=packet_copied > 0,
                source_video_codec=inspection.codec_name,
                output_video_codec=inspection.codec_name,
                audio_streams_copied=audio_count,
                subtitle_streams_copied=subtitle_count,
                metadata_preserved=config.preserve_metadata,
                timeline_verified=True,
                details=details,
                packet_copied_frame_count=packet_copied,
                reencoded_frame_count=plan.total_video_frames - packet_copied,
                fallback_reasons=(),
            )
            return result, ()
        finally:
            if partial.exists():
                partial.unlink(missing_ok=True)
    except Exception as exc:
        return None, (f"smart_splice_failed:{type(exc).__name__}",)

\n