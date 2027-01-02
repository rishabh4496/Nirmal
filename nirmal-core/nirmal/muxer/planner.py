"""Conservative concat proofs and hardware fallback command construction."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Iterable

from nirmal.core.media_tools import resolve_media_tool
from nirmal.scanner.types import MediaProbe
from nirmal.scanner.probe import probe_media


class MuxStrategy(str, Enum):
    STREAM_COPY_CONCAT = "stream_copy_concat"
    FULL_STREAM_NVDEC_NVENC = "full_stream_nvdec_nvenc"


@dataclass(frozen=True, slots=True)
class MuxSegment:
    """Observed evidence for one independent segment and its source-copy role."""

    path: str
    start_frame: int
    end_frame: int
    first_pts: int | None
    last_pts: int | None
    time_base: Fraction | None
    codec_signature_sha256: str | None
    starts_with_keyframe: bool
    closed_gop_verified: bool = False
    source_passthrough: bool = True

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1


@dataclass(frozen=True, slots=True)
class MuxAssessment:
    strategy: MuxStrategy
    reasons: tuple[str, ...]

    @property
    def clean_source_copy_proven(self) -> bool:
        return self.strategy is MuxStrategy.STREAM_COPY_CONCAT


def probe_mux_segment(
    path: str | Path,
    *,
    start_frame: int,
    end_frame: int,
    source_passthrough: bool = True,
) -> MuxSegment:
    """Measure a segment's actual keyframe, timestamps, codec and frame count."""

    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("segment frame range must be non-negative and inclusive")
    measured = probe_media(path)
    if measured.frame_count != end_frame - start_frame + 1:
        raise ValueError("segment decoded frame count does not match its inclusive source range")
    if not measured.frame_stamps or any(stamp.pts is None for stamp in measured.frame_stamps):
        raise ValueError("segment frame timestamps are incomplete")
    return MuxSegment(
        path=str(Path(path).resolve(strict=True)),
        start_frame=start_frame,
        end_frame=end_frame,
        first_pts=measured.frame_stamps[0].pts,
        last_pts=measured.frame_stamps[-1].pts,
        time_base=measured.time_base,
        codec_signature_sha256=measured.video_stream.codec_signature_sha256,
        starts_with_keyframe=measured.frame_stamps[0].key_frame,
        closed_gop_verified=_has_independent_random_access_start(path, measured.video_stream.codec_name),
        source_passthrough=source_passthrough,
    )


def _annex_b_nal_types(payload: bytes, *, hevc: bool) -> tuple[int, ...]:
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
    return tuple(
        ((payload[start + size] >> 1) & 0x3F) if hevc else (payload[start + size] & 0x1F)
        for (start, size), (next_start, _) in zip(starts, (*starts[1:], (len(payload), 0)))
        if start + size < next_start
    )


def _length_prefixed_nal_types(payload: bytes, length_size: int, *, hevc: bool) -> tuple[int, ...]:
    types: list[int] = []
    offset = 0
    while offset + length_size <= len(payload):
        size = int.from_bytes(payload[offset:offset + length_size], "big")
        offset += length_size
        if size <= 0 or offset + size > len(payload):
            return ()
        first_byte = payload[offset]
        types.append((first_byte >> 1) & 0x3F if hevc else first_byte & 0x1F)
        offset += size
    return tuple(types) if offset == len(payload) else ()


def _has_independent_random_access_start(path: str | Path, codec_name: str | None) -> bool:
    """Require an actual H.264 IDR or HEVC BLA/IDR packet at the segment start.

    A decoded-frame keyframe flag alone can also describe an open-GOP recovery
    point. Unsupported codecs and missing PyAV remain ineligible for packet copy.
    """

    codec = (codec_name or "").casefold()
    if codec not in {"h264", "hevc", "h265"}:
        return False
    try:
        import av

        with av.open(str(Path(path).resolve(strict=True))) as container:
            stream = next((item for item in container.streams if item.type == "video"), None)
            if stream is None:
                return False
            extradata = bytes(stream.codec_context.extradata or b"")
            for packet in container.demux(stream):
                if packet.size <= 0:
                    continue
                if not packet.is_keyframe:
                    return False
                payload = bytes(packet)
                is_hevc = codec in {"hevc", "h265"}
                if is_hevc and len(extradata) > 21 and extradata[0] == 1:
                    nal_types = _length_prefixed_nal_types(payload, (extradata[21] & 0x03) + 1, hevc=True)
                elif not is_hevc and len(extradata) > 4 and extradata[0] == 1:
                    nal_types = _length_prefixed_nal_types(payload, (extradata[4] & 0x03) + 1, hevc=False)
                else:
                    nal_types = _annex_b_nal_types(payload, hevc=is_hevc)
                safe_types = {17, 18, 19, 20} if is_hevc else {5}
                return any(nal_type in safe_types for nal_type in nal_types)
    except (ImportError, OSError, ValueError, StopIteration):
        return False
    except Exception:
        # Codec parsing is evidence-gated; an unrecognized packet never becomes a
        # packet-copy approval based on an optimistic fallback.
        return False
    return False


def assess_copy_concat(source: MediaProbe, segments: Iterable[MuxSegment]) -> MuxAssessment:
    """Choose packet-copy only when every boundary and stream identity is proven.

    This deliberately rejects MPEG-TS, VFR, discontinuous, missing-PTS, non-keyframe,
    open-GOP, codec-parameter-changing, and time-base-changing inputs. A caller cannot
    opt into packet copy by setting a flag; it must supply complete measured evidence.
    """

    ordered = tuple(sorted(segments, key=lambda item: (item.start_frame, item.end_frame, item.path)))
    reasons: list[str] = []
    if not ordered:
        reasons.append("no_concat_segments")
    if "mpegts" in (source.format_name or "").casefold().split(","):
        reasons.append("mpegts_requires_full_stream_timeline_rebuild")
    if source.variable_frame_rate:
        reasons.append("variable_frame_rate")
    if source.timestamp_discontinuity:
        reasons.append("timestamp_discontinuity")
    if any(stamp.pts is None or stamp.time_base is None for stamp in source.frame_stamps):
        reasons.append("source_frame_timestamps_incomplete")

    if ordered:
        cursor = 0
        for segment in ordered:
            if segment.start_frame != cursor:
                reasons.append("concat_segments_have_a_frame_gap_or_overlap")
                break
            cursor = segment.end_frame + 1
        if cursor != source.frame_count:
            reasons.append("concat_segments_do_not_cover_the_source_timeline")

    source_signature = source.video_stream.codec_signature_sha256
    if not source_signature:
        reasons.append("source_codec_extradata_identity_unavailable")
    for segment in ordered:
        if segment.start_frame < 0 or segment.end_frame < segment.start_frame or segment.end_frame >= source.frame_count:
            reasons.append("invalid_segment_frame_range")
            continue
        if not segment.starts_with_keyframe:
            reasons.append(f"segment_{segment.start_frame}_does_not_start_with_keyframe")
        if not segment.closed_gop_verified:
            reasons.append(f"segment_{segment.start_frame}_closed_gop_not_proven")
        if not segment.codec_signature_sha256 or segment.codec_signature_sha256 != source_signature:
            reasons.append(f"segment_{segment.start_frame}_codec_identity_differs_from_source")
        if segment.time_base is None or segment.time_base != source.time_base:
            reasons.append(f"segment_{segment.start_frame}_time_base_differs_from_source")
        if segment.first_pts is None or segment.last_pts is None:
            reasons.append(f"segment_{segment.start_frame}_boundary_pts_missing")
            continue
        if segment.time_base is None:
            continue
        expected_first = source.frame_stamps[segment.start_frame].display_time
        expected_last = source.frame_stamps[segment.end_frame].display_time
        if expected_first is None or expected_last is None:
            reasons.append(f"segment_{segment.start_frame}_source_boundary_pts_missing")
        else:
            if segment.first_pts * segment.time_base != expected_first:
                reasons.append(f"segment_{segment.start_frame}_first_pts_does_not_match_source")
            if segment.last_pts * segment.time_base != expected_last:
                reasons.append(f"segment_{segment.start_frame}_last_pts_does_not_match_source")

    unique_reasons = tuple(dict.fromkeys(reasons))
    if unique_reasons:
        return MuxAssessment(MuxStrategy.FULL_STREAM_NVDEC_NVENC, unique_reasons)
    return MuxAssessment(MuxStrategy.STREAM_COPY_CONCAT, ())


def verify_full_timeline_video(source: MediaProbe, composed: MediaProbe) -> tuple[str, ...]:
    """Check a full-timeline render while allowing one shared timestamp rebase.

    Containers and encoders can quantize or rebase the first timestamp. The same
    offset must apply to every decoded frame; cadence changes still fail.
    """

    reasons: list[str] = []
    if source.frame_count != composed.frame_count:
        reasons.append("composed_video_frame_count_differs_from_source")
    if len(source.frame_stamps) != len(composed.frame_stamps):
        reasons.append("composed_video_timestamp_count_differs_from_source")
    else:
        source_start = source.frame_stamps[0].display_time if source.frame_stamps else None
        composed_start = composed.frame_stamps[0].display_time if composed.frame_stamps else None
        if source_start is None or composed_start is None:
            reasons.append("source_or_composed_video_start_time_unavailable")
        else:
            common_shift = composed_start - source_start
            tick = composed.time_base or Fraction(0, 1)
            for frame_index, (expected, actual) in enumerate(zip(source.frame_stamps, composed.frame_stamps)):
                if expected.display_time is None or actual.display_time is None:
                    reasons.append("composed_video_has_missing_frame_timestamps")
                    break
                if abs(expected.display_time + common_shift - actual.display_time) > tick:
                    reasons.append(f"composed_video_timestamp_mismatch_at_frame_{frame_index}")
                    break
    if source.variable_frame_rate != composed.variable_frame_rate:
        reasons.append("composed_video_frame_cadence_differs_from_source")
    return tuple(dict.fromkeys(reasons))


def _ffmpeg_executable(ffmpeg_path: str | None) -> str:
    executable = ffmpeg_path or resolve_media_tool("ffmpeg")
    if not executable:
        raise ValueError("ffmpeg was not found on PATH or in managed tool directories")
    return executable


def _quote_concat_path(path: str | Path) -> str:
    value = Path(path).resolve(strict=True).as_posix()
    if "\r" in value or "\n" in value:
        raise ValueError("concat manifest path must not contain CR or LF characters")
    return value.replace("'", "'\\''")


def concat_manifest_text(segments: Iterable[MuxSegment]) -> str:
    return "".join(f"file '{_quote_concat_path(segment.path)}'\n" for segment in segments)


def build_stream_copy_command(
    *,
    source_path: str | Path,
    segments: Iterable[MuxSegment],
    concat_manifest_path: str | Path,
    output_path: str | Path,
    source_probe: MediaProbe,
    ffmpeg_path: str | None = None,
) -> list[str]:
    """Build a copy-only command after a complete source/boundary proof."""

    ordered = tuple(sorted(segments, key=lambda item: (item.start_frame, item.end_frame, item.path)))
    assessment = assess_copy_concat(source_probe, ordered)
    if not assessment.clean_source_copy_proven:
        raise ValueError("stream-copy concat is unsafe: " + ", ".join(assessment.reasons))
    if any(not Path(segment.path).is_file() for segment in ordered):
        raise ValueError("all concat segment files must exist")
    if Path(output_path).exists():
        raise FileExistsError(str(output_path))
    return [
        _ffmpeg_executable(ffmpeg_path),
        "-hide_banner", "-nostdin", "-xerror", "-n", "-copyts",
        "-f", "concat", "-safe", "0", "-i", str(concat_manifest_path),
        "-i", str(Path(source_path).resolve(strict=True)),
        "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?",
        "-map_metadata", "1", "-map_chapters", "1",
        "-c", "copy",
        str(Path(output_path).absolute()),
    ]


def build_full_stream_nvenc_command(
    *,
    composed_video_path: str | Path,
    source_path: str | Path,
    output_path: str | Path,
    output_codec: str = "h264",
    ffmpeg_path: str | None = None,
) -> list[str]:
    """Build a real NVDEC-to-NVENC full-stream fallback command.

    `composed_video_path` must already contain one frame for every source frame with
    identical display timestamps. The command decodes that full timeline with CUDA,
    encodes it with NVENC, and copies original audio/subtitles while mapping source
    metadata and chapters.
    """

    encoders = {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "av1": "av1_nvenc"}
    if output_codec not in encoders:
        raise ValueError("output_codec must be h264, hevc, or av1")
    composed = Path(composed_video_path).resolve(strict=True)
    source = Path(source_path).resolve(strict=True)
    output = Path(output_path).absolute()
    if output.exists():
        raise FileExistsError(str(output))
    return [
        _ffmpeg_executable(ffmpeg_path),
        "-hide_banner", "-nostdin", "-xerror", "-n", "-copyts",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", str(composed),
        "-i", str(source),
        "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?",
        "-map_metadata", "1", "-map_chapters", "1",
        "-c:v", encoders[output_codec], "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0",
        "-fps_mode:v", "passthrough", "-enc_time_base:v", "-1", "-c:a", "copy", "-c:s", "copy",
        str(output),
    ]


@dataclass(frozen=True, slots=True)
class _StreamTimeline:
    index: int
    codec_type: str
    time_base: Fraction
    packets: tuple[tuple[int | None, int | None, int | None], ...]
    packet_hashes: tuple[str | None, ...]
    frame_pts: tuple[int, ...]
    audio_frames: tuple[tuple[int, int], ...]
    sample_rate: int | None
    codec_name: str | None = None


def _ffprobe_executable(ffprobe_path: str | None) -> str:
    executable = ffprobe_path or resolve_media_tool("ffprobe")
    if not executable:
        raise ValueError("ffprobe was not found on PATH or in managed tool directories")
    return executable


def _probe_stream_timelines(path: str | Path, *, ffprobe_path: str | None = None) -> tuple[_StreamTimeline, ...]:
    command = [
        _ffprobe_executable(ffprobe_path), "-v", "error", "-show_streams", "-show_packets", "-show_frames",
        "-show_entries",
        "stream=index,codec_type,codec_name,time_base,sample_rate:packet=stream_index,pts,dts,duration,data_hash:"
        "frame=stream_index,media_type,best_effort_timestamp,pts,pkt_pts,nb_samples",
        "-show_data_hash", "sha256",
        "-of", "json", str(Path(path).resolve(strict=True)),
    ]
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        payload = json.loads(result.stdout)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"ffprobe could not read packet/frame timelines ({type(exc).__name__})") from exc
    streams: dict[int, dict[str, object]] = {}
    for raw in payload.get("streams", []):
        if raw.get("time_base") in (None, "0/0", "N/A"):
            raise ValueError("ffprobe returned a stream without a usable time base")
        try:
            index = int(raw["index"])
            time_base = Fraction(str(raw["time_base"]))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise ValueError("ffprobe returned invalid stream identity or time base") from exc
        streams[index] = {
            "type": str(raw.get("codec_type", "unknown")),
            "codec_name": str(raw.get("codec_name", "")) or None,
            "time_base": time_base,
            "sample_rate": int(raw["sample_rate"]) if raw.get("sample_rate") else None,
            "packets": [], "packet_hashes": [], "frames": [], "audio_frames": [],
        }
    packet_records = payload.get("packets")
    frame_records = payload.get("frames")
    if packet_records is None and frame_records is None:
        packet_records = [item for item in payload.get("packets_and_frames", []) if item.get("type") == "packet"]
        frame_records = [item for item in payload.get("packets_and_frames", []) if item.get("type") == "frame"]
    for packet in packet_records or []:
        index = packet.get("stream_index")
        if index in streams:
            def optional_int(key: str) -> int | None:
                value = packet.get(key)
                return None if value in (None, "N/A") else int(value)
            streams[index]["packets"].append((optional_int("pts"), optional_int("dts"), optional_int("duration")))
            data_hash = packet.get("data_hash")
            streams[index]["packet_hashes"].append(str(data_hash) if data_hash is not None else None)
    for frame in frame_records or []:
        index = frame.get("stream_index")
        if index in streams and frame.get("media_type") in {"video", "audio"}:
            value = frame.get("best_effort_timestamp")
            if value in (None, "N/A", ""):
                value = frame.get("pts")
            if value in (None, "N/A", ""):
                value = frame.get("pkt_pts")
            if value in (None, "N/A", ""):
                raise ValueError("ffprobe returned a decoded audio/video frame without a presentation timestamp")
            if frame.get("media_type") == "video":
                streams[index]["frames"].append(int(value))
            else:
                samples = frame.get("nb_samples")
                if samples in (None, "N/A"):
                    raise ValueError("ffprobe returned a decoded audio frame without its sample count")
                streams[index]["audio_frames"].append((int(value), int(samples)))
    return tuple(
        _StreamTimeline(
            index=index,
            codec_type=str(info["type"]),
            codec_name=info["codec_name"],
            time_base=info["time_base"],
            packets=tuple(info["packets"]),
            packet_hashes=tuple(info["packet_hashes"]),
            frame_pts=tuple(info["frames"]),
            audio_frames=tuple(info["audio_frames"]),
            sample_rate=info["sample_rate"],
        )
        for index, info in sorted(streams.items())
    )


def verify_full_stream_output(
    *,
    source_path: str | Path,
    output_path: str | Path,
    ffprobe_path: str | None = None,
) -> tuple[str, ...]:
    """Verify re-encoded video timing, copied side-stream content, and A/V offset.

    Comparisons use exact rational seconds (`timestamp * stream time_base`). The
    output's one-tick clock is the explicit quantization allowance; source streams
    are never independently rebased to zero for the A/V-offset check. Audio is
    compared as decoded sample frames because TS-to-Matroska remuxing removes ADTS
    transport headers while retaining the exact AAC access units.
    """

    source = _probe_stream_timelines(source_path, ffprobe_path=ffprobe_path)
    output = _probe_stream_timelines(output_path, ffprobe_path=ffprobe_path)
    source_video = [stream for stream in source if stream.codec_type == "video"]
    output_video = [stream for stream in output if stream.codec_type == "video"]
    if len(source_video) != 1 or len(output_video) != 1:
        return ("full-stream mux requires exactly one source and output video stream",)
    source_video, output_video = source_video[0], output_video[0]
    reasons: list[str] = []
    if not source_video.frame_pts or not output_video.frame_pts:
        return ("source or output video frame timestamps are empty",)
    common_shift = output_video.frame_pts[0] * output_video.time_base - source_video.frame_pts[0] * source_video.time_base
    if len(source_video.frame_pts) != len(output_video.frame_pts):
        reasons.append("output_video_frame_count_differs_from_source")
    else:
        tick = output_video.time_base
        for index, (source_pts, output_pts) in enumerate(zip(source_video.frame_pts, output_video.frame_pts)):
            difference = abs(source_pts * source_video.time_base + common_shift - output_pts * output_video.time_base)
            if difference > tick:
                reasons.append(f"output_video_frame_time_exceeds_one_output_tick_at_{index}")
                break

    source_side = [stream for stream in source if stream.codec_type in {"audio", "subtitle"}]
    output_side = [stream for stream in output if stream.codec_type in {"audio", "subtitle"}]
    source_by_type: dict[str, list[_StreamTimeline]] = {"audio": [], "subtitle": []}
    output_by_type: dict[str, list[_StreamTimeline]] = {"audio": [], "subtitle": []}
    for stream in source_side:
        source_by_type[stream.codec_type].append(stream)
    for stream in output_side:
        output_by_type[stream.codec_type].append(stream)
    for codec_type in ("audio", "subtitle"):
        originals, muxed = source_by_type[codec_type], output_by_type[codec_type]
        if len(originals) != len(muxed):
            reasons.append(f"output_{codec_type}_stream_count_differs_from_source")
            continue
        for ordinal, (original, rendered) in enumerate(zip(originals, muxed)):
            if len(original.packets) != len(rendered.packets):
                reasons.append(f"output_{codec_type}_{ordinal}_packet_count_differs_from_source")
                continue
            if codec_type == "subtitle" and original.packet_hashes != rendered.packet_hashes:
                reasons.append(f"output_{codec_type}_{ordinal}_packet_payloads_differ_from_source")
            decoded_audio_samples_match = False
            audio_frame_timing_matches = False
            if codec_type == "audio":
                if len(original.audio_frames) != len(rendered.audio_frames):
                    reasons.append(f"output_audio_{ordinal}_decoded_frame_count_differs_from_source")
                elif original.sample_rate != rendered.sample_rate:
                    reasons.append(f"output_audio_{ordinal}_sample_rate_differs_from_source")
                else:
                    try:
                        source_samples = _decoded_audio_frame_hashes(source_path, original.index)
                        output_samples = _decoded_audio_frame_hashes(output_path, rendered.index)
                    except ImportError:
                        reasons.append("PyAV is required to verify copied audio sample identity")
                        source_samples = output_samples = ()
                    except Exception as exc:
                        reasons.append(f"PyAV could not verify copied audio sample identity ({type(exc).__name__})")
                        source_samples = output_samples = ()
                    if not source_samples or not output_samples:
                        reasons.append(f"output_audio_{ordinal}_decoded_samples_unavailable")
                    elif source_samples != output_samples:
                        reasons.append(f"output_audio_{ordinal}_decoded_samples_differ_from_source")
                    else:
                        decoded_audio_samples_match = True
                    audio_frame_timing_matches = True
                    for frame_index, (source_frame, output_frame) in enumerate(zip(original.audio_frames, rendered.audio_frames)):
                        if source_frame[1] != output_frame[1]:
                            audio_frame_timing_matches = False
                            reasons.append(f"output_audio_{ordinal}_sample_count_differs_at_frame_{frame_index}")
                            break
                        source_frame_time = source_frame[0] * original.time_base + common_shift
                        output_frame_time = output_frame[0] * rendered.time_base
                        if source_frame_time != output_frame_time:
                            audio_frame_timing_matches = False
                        if abs(source_frame_time - output_frame_time) > rendered.time_base:
                            reasons.append(f"output_audio_{ordinal}_frame_time_exceeds_one_output_tick_at_{frame_index}")
                            break
            tick = rendered.time_base
            for packet_index, (source_packet, output_packet) in enumerate(zip(original.packets, rendered.packets)):
                packet_reasons_before = len(reasons)
                for field_index, label in enumerate(("pts", "dts", "duration")):
                    source_value, output_value = source_packet[field_index], output_packet[field_index]
                    if codec_type == "audio" and label == "duration" and (source_value is None or output_value is None):
                        # Containers such as Matroska omit packet duration even when
                        # decoded sample counts and audio frame times are intact.
                        continue
                    if source_value is None or output_value is None:
                        if source_value != output_value:
                            reasons.append(f"output_{codec_type}_{ordinal}_{label}_presence_differs_at_packet_{packet_index}")
                            break
                    else:
                        packet_shift = common_shift if label in {"pts", "dts"} else Fraction(0, 1)
                        difference = abs(
                            source_value * original.time_base + packet_shift
                            - output_value * rendered.time_base
                        )
                        if difference <= tick:
                            continue
                        if (
                            codec_type == "audio"
                            and label == "duration"
                            and packet_index == len(original.packets) - 1
                            and original.codec_name == "aac"
                            and rendered.codec_name == "aac"
                            and original.sample_rate is not None
                            and original.sample_rate == rendered.sample_rate
                            and decoded_audio_samples_match
                            and audio_frame_timing_matches
                            and difference <= Fraction(1024, original.sample_rate)
                        ):
                            continue
                        reasons.append(f"output_{codec_type}_{ordinal}_{label}_exceeds_one_output_tick_at_packet_{packet_index}")
                        break
                if len(reasons) > packet_reasons_before:
                    break

    if source_side and output_side:
        source_audio = source_by_type["audio"]
        output_audio = output_by_type["audio"]
        if source_audio and output_audio and source_video.frame_pts and output_video.frame_pts and source_audio[0].audio_frames and output_audio[0].audio_frames:
            source_audio_start = source_audio[0].audio_frames[0][0]
            output_audio_start = output_audio[0].audio_frames[0][0]
            if source_audio_start is not None and output_audio_start is not None:
                source_offset = source_audio_start * source_audio[0].time_base - source_video.frame_pts[0] * source_video.time_base
                output_offset = output_audio_start * output_audio[0].time_base - output_video.frame_pts[0] * output_video.time_base
                sync_tolerance = max(output_video.time_base, output_audio[0].time_base)
                if abs(source_offset - output_offset) > sync_tolerance:
                    reasons.append("output_audio_video_start_offset_differs_by_more_than_one_output_tick")
    elif source_by_type["audio"] != output_by_type["audio"]:
        reasons.append("output_audio_stream_count_differs_from_source")
    return tuple(dict.fromkeys(reasons))


def verify_stream_copy_video_content(
    *,
    source_path: str | Path,
    output_path: str | Path,
    segments: Iterable[MuxSegment],
    ffprobe_path: str | None = None,
) -> tuple[str, ...]:
    """Prove decoded video content and packet timing for the copy path.

    FFmpeg may re-inject existing codec parameter sets into keyframe packets while
    concatenating MP4 segments. Packet hashes can differ even though the coded
    pictures are unchanged, so decoded frame hashes provide the content proof.
    """

    source = _probe_stream_timelines(source_path, ffprobe_path=ffprobe_path)
    output = _probe_stream_timelines(output_path, ffprobe_path=ffprobe_path)
    source_video = [stream for stream in source if stream.codec_type == "video"]
    output_video = [stream for stream in output if stream.codec_type == "video"]
    if len(source_video) != 1 or len(output_video) != 1:
        return ("stream-copy verification requires exactly one source and output video stream",)
    original, rendered = source_video[0], output_video[0]
    if len(original.packets) != len(rendered.packets):
        return ("stream-copy output video packet count differs from source",)
    if len(original.frame_pts) != len(rendered.frame_pts):
        return ("stream-copy output video frame count differs from source",)
    if not original.frame_pts or not rendered.frame_pts:
        return ("stream-copy source or output video frame timestamps are empty",)
    common_shift = rendered.frame_pts[0] * rendered.time_base - original.frame_pts[0] * original.time_base
    tick = rendered.time_base
    for packet_index, (source_packet, output_packet) in enumerate(zip(original.packets, rendered.packets)):
        for field_index, label in enumerate(("pts", "dts", "duration")):
            source_value, output_value = source_packet[field_index], output_packet[field_index]
            if source_value is None or output_value is None:
                if source_value != output_value:
                    return (f"stream-copy output video {label} presence differs at packet {packet_index}",)
                continue
            shift = common_shift if label in {"pts", "dts"} else Fraction(0, 1)
            difference = abs(source_value * original.time_base + shift - output_value * rendered.time_base)
            if difference > tick:
                return (f"stream-copy output video {label} differs by more than one output tick at packet {packet_index}",)
    try:
        source_hashes = _decoded_video_frame_hashes(source_path)
        output_hashes = _decoded_video_frame_hashes(output_path)
    except ImportError:
        return ("PyAV is required to prove decoded clean-span frame identity",)
    except Exception as exc:
        return (f"PyAV could not verify decoded clean-span frame identity ({type(exc).__name__})",)
    if len(source_hashes) != len(output_hashes):
        return ("stream-copy output decoded frame count differs from source",)
    for segment in segments:
        if not segment.source_passthrough:
            continue
        if (
            segment.start_frame < 0
            or segment.end_frame < segment.start_frame
            or segment.end_frame >= len(source_hashes)
        ):
            return (f"stream-copy segment frame range [{segment.start_frame}, {segment.end_frame}] is out of bounds",)
        for frame_index in range(segment.start_frame, segment.end_frame + 1):
            if source_hashes[frame_index] != output_hashes[frame_index]:
                return (f"stream-copy clean frame differs from source at frame {frame_index}",)
    return ()


def _decoded_video_frame_hashes(path: str | Path) -> tuple[str, ...]:
    import av

    with av.open(str(Path(path).resolve(strict=True))) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            return ()
        hashes: list[str] = []
        for frame in container.decode(streams=stream.index):
            image = frame.to_ndarray()
            digest = hashlib.sha256()
            digest.update(str(image.dtype).encode("ascii"))
            digest.update(repr(image.shape).encode("ascii"))
            digest.update(image.tobytes(order="C"))
            hashes.append(digest.hexdigest())
        return tuple(hashes)


def _decoded_audio_frame_hashes(path: str | Path, stream_index: int) -> tuple[str, ...]:
    import av

    with av.open(str(Path(path).resolve(strict=True))) as container:
        stream = next((item for item in container.streams if item.index == stream_index), None)
        if stream is None or stream.type != "audio":
            return ()
        hashes: list[str] = []
        for frame in container.decode(streams=stream.index):
            samples = frame.to_ndarray()
            digest = hashlib.sha256()
            digest.update(str(samples.dtype).encode("ascii"))
            digest.update(repr(samples.shape).encode("ascii"))
            digest.update(samples.tobytes(order="C"))
            hashes.append(digest.hexdigest())
        return tuple(hashes)


def stream_signature_digest(stream) -> str:
    """Return the normalized signature included by the installed ffprobe wrapper."""

    if not stream.codec_signature_sha256:
        raise ValueError("stream codec signature is unavailable")
    return stream.codec_signature_sha256
