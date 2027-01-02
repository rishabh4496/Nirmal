"""ffprobe-first media probing with a PyAV frame-index/timestamp fallback."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from nirmal.core.media_tools import resolve_media_tool

from .types import FrameStamp, MediaProbe, MediaStream


class MediaProbeError(RuntimeError):
    """Raised when the source cannot be probed into a usable video timeline."""


_STREAM_FIELDS = (
    "index,codec_type,codec_name,codec_tag_string,profile,level,width,height,pix_fmt,extradata,"
    "sample_rate,channels,avg_frame_rate,r_frame_rate,time_base,start_pts,duration_ts,"
    "duration,nb_frames,nb_read_frames"
)
_FRAME_FIELDS = "media_type,stream_index,key_frame,best_effort_timestamp,pts,pkt_pts,duration,pkt_duration"


def _fraction(value: Any) -> Fraction | None:
    if value is None or value in ("", "N/A", "0/0"):
        return None
    try:
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                return None
            return Fraction(str(value))
        parsed = Fraction(str(value))
        return parsed if parsed.denominator and parsed.numerator else None
    except (ValueError, ZeroDivisionError):
        return None


def _integer(value: Any) -> int | None:
    if value is None or value in ("", "N/A"):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _stream_info(raw: dict[str, Any]) -> MediaStream:
    signature_fields = {
        key: raw.get(key)
        for key in (
            "codec_type", "codec_name", "codec_tag_string", "profile", "level",
            "width", "height", "pix_fmt", "time_base", "extradata",
        )
    }
    codec_signature = hashlib.sha256(
        json.dumps(signature_fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return MediaStream(
        index=int(raw["index"]),
        codec_type=str(raw.get("codec_type", "unknown")),
        codec_name=raw.get("codec_name"),
        time_base=_fraction(raw.get("time_base")),
        width=_integer(raw.get("width")),
        height=_integer(raw.get("height")),
        pixel_format=raw.get("pix_fmt"),
        profile=raw.get("profile"),
        level=_integer(raw.get("level")),
        codec_tag=raw.get("codec_tag_string"),
        average_frame_rate=_fraction(raw.get("avg_frame_rate")),
        nominal_frame_rate=_fraction(raw.get("r_frame_rate")),
        sample_rate=_integer(raw.get("sample_rate")),
        channels=_integer(raw.get("channels")),
        start_pts=_integer(raw.get("start_pts")),
        duration_pts=_integer(raw.get("duration_ts")),
        frame_count=_integer(raw.get("nb_read_frames")) or _integer(raw.get("nb_frames")),
        codec_signature_sha256=codec_signature,
    )


def _frame_stamps(raw_frames: list[dict[str, Any]], stream_index: int, time_base: Fraction | None) -> tuple[FrameStamp, ...]:
    stamps: list[FrameStamp] = []
    for raw in raw_frames:
        if _integer(raw.get("stream_index")) != stream_index or raw.get("media_type") not in (None, "video"):
            continue
        pts = _integer(raw.get("best_effort_timestamp"))
        if pts is None:
            pts = _integer(raw.get("pts"))
        if pts is None:
            pts = _integer(raw.get("pkt_pts"))
        duration = _integer(raw.get("duration"))
        if duration is None:
            duration = _integer(raw.get("pkt_duration"))
        stamps.append(FrameStamp(
            frame_index=len(stamps),
            pts=pts,
            time_base=time_base,
            duration=duration,
            key_frame=bool(_integer(raw.get("key_frame")) or 0),
        ))
    return tuple(stamps)


def _timeline_flags(stamps: tuple[FrameStamp, ...], frame_rate: Fraction | None) -> tuple[bool, bool, bool]:
    pts = [stamp.pts for stamp in stamps]
    missing = any(value is None for value in pts)
    valid = [value for value in pts if value is not None]
    if len(valid) < 2:
        return False, False, missing

    time_base = next((stamp.time_base for stamp in stamps if stamp.time_base is not None), None)
    if time_base is None:
        return False, False, True

    expected = (1 / frame_rate) if frame_rate is not None and frame_rate > 0 else None
    deltas: list[Fraction] = []
    discontinuity = False
    previous: int | None = None
    for value in pts:
        if value is None:
            previous = None
            continue
        if previous is not None:
            delta = (value - previous) * time_base
            if delta <= 0:
                discontinuity = True
            elif expected is not None:
                deltas.append(delta)
                if delta > expected * 10:
                    discontinuity = True
        previous = value

    variable = False
    if expected is not None:
        # Quantizing a CFR cadence onto integer time_base ticks adds strictly less
        # than one tick of per-delta rounding error (and zero when expected/time_base
        # is exact). Rejecting >= one tick keeps exact integer cadences strict while
        # avoiding false VFR on quantized deltas such as 33/34ms at 30fps in MKV.
        tolerance = abs(time_base)
        for delta in deltas:
            if abs(delta - expected) >= tolerance:
                variable = True
                break
        # Quantized CFR timestamps may alternate between adjacent integer ticks,
        # but their cumulative endpoint error stays below one source time_base.
        # A uniform off-rate cadence can be within one tick per frame while
        # drifting by many ticks over the clip, so check the aggregate cadence too.
        if not variable and deltas and len(deltas) == len(pts) - 1:
            aggregate_error = abs(sum(deltas, Fraction(0, 1)) - expected * len(deltas))
            if aggregate_error >= tolerance:
                variable = True
    elif len(set(deltas)) > 1:
        variable = True
    return variable, discontinuity, missing


def _pyav_timeline(path: Path, video_stream_index: int) -> tuple[FrameStamp, ...]:
    try:
        import av
    except ImportError as exc:
        raise MediaProbeError("PyAV is required for this source's timestamp/frame-index fallback") from exc

    try:
        with av.open(path) as container:
            stream = next((item for item in container.streams if item.index == video_stream_index), None)
            if stream is None or stream.type != "video":
                raise MediaProbeError(f"PyAV could not reopen video stream {video_stream_index}")
            stamps: list[FrameStamp] = []
            for frame in container.decode(streams=stream.index):
                frame_time_base = _fraction(frame.time_base) or _fraction(stream.time_base)
                stamps.append(FrameStamp(
                    frame_index=len(stamps),
                    pts=_integer(frame.pts),
                    time_base=frame_time_base,
                    duration=_integer(frame.duration),
                    key_frame=bool(frame.key_frame),
                ))
            return tuple(stamps)
    except MediaProbeError:
        raise
    except Exception as exc:
        raise MediaProbeError(f"PyAV timestamp/frame-index fallback failed ({type(exc).__name__})") from exc


def probe_media(path: str | Path, *, ffprobe_path: str | None = None, timeout_seconds: float = 120.0) -> MediaProbe:
    """Probe a local media file and use PyAV for risky container/timestamp cases.

    ffprobe supplies stream/container metadata and decoded frame timestamps. MPEG-TS,
    absent/zero frame counts, missing timestamps, VFR cadence, and PTS discontinuities
    trigger a full PyAV decode so frame indices are counted from actual decoded frames.
    """

    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise MediaProbeError("input must be a local file")
    executable = ffprobe_path or resolve_media_tool("ffprobe") or shutil.which("ffprobe")
    if not executable:
        raise MediaProbeError("ffprobe was not found on PATH or in managed tool directories")

    command = [
        executable,
        "-v", "error",
        "-count_frames",
        "-show_format",
        "-show_streams",
        "-show_frames",
        "-show_data",
        "-show_entries", f"format=format_name,duration:stream={_STREAM_FIELDS}:frame={_FRAME_FIELDS}",
        "-of", "json",
        str(source),
    ]
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        payload = json.loads(completed.stdout)
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError("ffprobe timed out while scanning the media timeline") from exc
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else type(exc).__name__
        raise MediaProbeError(f"ffprobe failed: {detail}") from exc

    streams = tuple(_stream_info(raw) for raw in payload.get("streams", []))
    video = next((stream for stream in streams if stream.codec_type == "video"), None)
    if video is None:
        raise MediaProbeError("input has no video stream")
    frame_rate = video.average_frame_rate or video.nominal_frame_rate
    rate_fields_disagree = bool(
        video.average_frame_rate
        and video.nominal_frame_rate
        and video.average_frame_rate != video.nominal_frame_rate
    )
    stamps = _frame_stamps(payload.get("frames", []), video.index, video.time_base)
    variable, discontinuity, missing = _timeline_flags(stamps, frame_rate)
    variable = variable or rate_fields_disagree
    reasons: list[str] = []
    format_names = set(str(payload.get("format", {}).get("format_name", "")).casefold().split(","))
    if source.suffix.casefold() in {".ts", ".m2ts", ".mts"} or "mpegts" in format_names:
        reasons.append("mpegts_container")
    if not stamps or (video.frame_count is not None and video.frame_count == 0):
        reasons.append("missing_or_zero_frame_count")
    if missing:
        reasons.append("missing_frame_timestamps")
    if variable:
        reasons.append("variable_frame_rate_or_frame_rate_field_disagreement")
    if discontinuity:
        reasons.append("timestamp_discontinuity")

    timeline_source: str = "ffprobe"
    if reasons:
        stamps = _pyav_timeline(source, video.index)
        timeline_source = "pyav"
        variable, discontinuity, missing = _timeline_flags(stamps, frame_rate)
        variable = variable or rate_fields_disagree
        if not stamps:
            raise MediaProbeError("PyAV decoded no video frames")
        if missing and not any(reason == "missing_frame_timestamps" for reason in reasons):
            reasons.append("pyav_missing_frame_timestamps")
    duration = _fraction(payload.get("format", {}).get("duration"))
    return MediaProbe(
        path=str(source),
        format_name=payload.get("format", {}).get("format_name"),
        duration=duration,
        streams=streams,
        video_stream_index=video.index,
        frame_rate=frame_rate,
        frame_count=len(stamps),
        frame_stamps=stamps,
        timeline_source=timeline_source,  # type: ignore[arg-type]
        variable_frame_rate=variable,
        timestamp_discontinuity=discontinuity,
        fallback_reasons=tuple(reasons),
    )
