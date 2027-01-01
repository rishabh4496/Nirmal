"""Authenticated local video probing and on-demand single-frame previews."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib
import io
import json
import math
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from collections import deque
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Literal

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nirmal.core.gpu_preflight import probe_gpu_preflight
from nirmal.core.media_tools import resolve_media_tool
from nirmal.core.models_v2 import ConvertSettings
from nirmal.core.paths import resolve_temp_root

from .model_hub import DEFAULT_MODELS_ROOT, MANIFEST_NAME, LocalModelManifest, LocalRuntime

SUPPORTED_STILL_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
DEFAULT_TEMPORAL_WINDOW_FRAMES = 9
MAX_TEMPORAL_WINDOW_FRAMES = 17
WS_PREVIEW_AUTH_TIMEOUT_SECONDS = 3.0


class _PreviewFault(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        self.status = status
        self.code = code
        self.message = message


class _PreviewBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    path: str = Field(min_length=1, max_length=32768)


class _ProbeBody(_PreviewBody):
    pass


class _MediaTicketBody(_PreviewBody):
    retry: bool = False


class _ArtifactPathBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    path: str | None = Field(default=None, min_length=1, max_length=32768)
    source_path: str | None = Field(default=None, min_length=1, max_length=32768)

    @model_validator(mode="after")
    def one_consistent_path(self) -> _ArtifactPathBody:
        if self.path is None and self.source_path is None:
            raise ValueError("Provide path or source_path.")
        if self.path is not None and self.source_path is not None and self.path != self.source_path:
            raise ValueError("path and source_path must identify the same file when both are provided.")
        return self

    @property
    def resolved_path(self) -> str:
        return self.path if self.path is not None else str(self.source_path)


class _ArtifactSampleBody(_ArtifactPathBody):
    num_samples: int = 12
    seed: int = 42


class _IdentifyArtifactBody(_ArtifactPathBody):
    frame_index: int = Field(ge=0)
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)


class _FrameBody(_PreviewBody):
    frame_index: int | None = Field(default=None, ge=0)
    timestamp_seconds: float | None = Field(default=None, ge=0)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    render_mode: Literal[
        "original",
        "demosaic",
        "deblur",
        "face",
        "upscale",
        "demosaic_and_upscale",
        "convert",
        "subtitle",
        "multi",
    ] = "original"
    convert_settings: dict[str, Any] | None = None
    restoration_model_id: Literal["kiyo-v4", "kiyo-ltx-v1.2"] = "kiyo-v4"
    rescue_mode: Literal["auto_guided", "direct_diffusion", "two_stage"] = "auto_guided"
    restoration_strength: float = Field(default=1.05, ge=0.2, le=1.5)
    demosaic_enabled: bool | None = None
    non_commercial_accepted: bool = False
    blur_rescue_enabled: bool = False
    blur_backend: Literal["auto", "restormer_defocus", "restormer_motion"] = "auto"
    face_enhancement_enabled: bool = False
    face_backend: Literal["auto", "codeformer", "gfpgan"] = "auto"
    subtitle_preview_enabled: bool = False
    subtitle_checkpoint: str = "faster-whisper-small"
    subtitle_task: Literal["transcribe", "translate"] = "transcribe"
    roi_box: list[float] | None = None
    upscale_model_id: Literal[
        "auto", "fast.span", "fast.realplksr", "fast.realesrgan-x4plus"
    ] = "fast.span"
    scale_factor: Literal[1.5, 2.0, 4.0] | None = None
    max_preview_edge: int = 1280

    @model_validator(mode="after")
    def one_frame_selector(self) -> _FrameBody:
        if (self.frame_index is None) == (self.timestamp_seconds is None):
            raise ValueError("Provide exactly one of frame_index or timestamp_seconds.")
        if self.roi_box is not None:
            if len(self.roi_box) != 4 or any(not (0.0 <= float(v) <= 1.0) for v in self.roi_box):
                raise ValueError("roi_box must be four normalized coordinates in [0, 1].")
        return self


class _CancelBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: str = Field(min_length=1, max_length=128)


def _fault_response(exc: _PreviewFault) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "retryable": False,
                "details": {},
            }
        },
    )


def _local_video_path(raw: str) -> Path:
    if "\x00" in raw:
        raise _PreviewFault(400, "invalid_path", "path must be an absolute local video file path.")
    windows = PureWindowsPath(raw)
    unc = raw.startswith(("\\\\", "//")) or windows.drive.startswith("\\\\")
    traversal = any(part == ".." for part in re.split(r"[\\/]", raw))
    if unc or traversal:
        raise _PreviewFault(400, "invalid_path", "UNC paths and traversal components are not allowed.")

    candidate = Path(raw)
    if not candidate.is_absolute():
        raise _PreviewFault(400, "invalid_path", "path must be an absolute local video file path.")
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        raise _PreviewFault(400, "invalid_path", "path must be an absolute local video file path.") from None
    if str(resolved).startswith(("\\\\", "//")) or PureWindowsPath(str(resolved)).drive.startswith("\\\\"):
        raise _PreviewFault(400, "invalid_path", "UNC paths are not allowed.")
    if not resolved.exists():
        raise _PreviewFault(404, "file_not_found", "The video file does not exist.")
    if not resolved.is_file():
        raise _PreviewFault(400, "invalid_path", "path must refer to a regular local video file.")
    return resolved


def _require_av() -> Any:
    try:
        import av
    except ImportError as exc:
        raise _PreviewFault(503, "media_runtime_unavailable", "PyAV is not installed in this runtime.") from exc
    return av


class _CancellationRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._events: dict[str, threading.Event] = {}

    def begin(self, request_id: str) -> threading.Event:
        event = threading.Event()
        with self._lock:
            if request_id in self._events:
                raise _PreviewFault(409, "duplicate_request_id", "A preview request with this ID is already active.")
            self._events[request_id] = event
        return event

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            event = self._events.get(request_id)
            if event is None:
                return False
            event.set()
            return True

    def end(self, request_id: str, event: threading.Event) -> None:
        with self._lock:
            if self._events.get(request_id) is event:
                self._events.pop(request_id, None)

    def check(self, request_id: str | None) -> None:
        if request_id is None:
            return
        with self._lock:
            event = self._events.get(request_id)
        if event is not None and event.is_set():
            raise _PreviewFault(409, "preview_cancelled", "The preview request was cancelled.")


_CANCELLATIONS = _CancellationRegistry()
_PREVIEW_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nirmal-preview")
_PREVIEW_CAPACITY = threading.BoundedSemaphore(8)


async def _run_preview(function: Any, *args: Any) -> Any:
    if not _PREVIEW_CAPACITY.acquire(blocking=False):
        raise _PreviewFault(503, "preview_busy", "Preview workers are busy. Try again shortly.")
    loop = asyncio.get_running_loop()
    try:
        future = loop.run_in_executor(_PREVIEW_EXECUTOR, function, *args)
    except Exception:
        _PREVIEW_CAPACITY.release()
        raise
    future.add_done_callback(lambda _future: _PREVIEW_CAPACITY.release())
    return await asyncio.shield(future)


def _rate(stream: Any) -> float | None:
    value = stream.average_rate or stream.guessed_rate or stream.base_rate
    if value is None or not value.denominator:
        return None
    return int(value.numerator) / int(value.denominator)


def _fraction_rate(value: Any) -> float | None:
    if value in (None, "", "N/A", "0/0"):
        return None
    try:
        if isinstance(value, str) and "/" in value:
            numerator, denominator = value.split("/", 1)
            result = float(numerator) / float(denominator)
        else:
            result = float(value)
        return result if result > 0 and math.isfinite(result) else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _classify_media(path: Path, video_codec: str | None, audio_codec: str | None) -> tuple[bool, bool]:
    suffix = path.suffix.lower()
    codec = (video_codec or "").lower()
    audio = (audio_codec or "").lower()
    if suffix == ".webm":
        video_ok = codec in {"vp8", "vp9", "av1"}
        audio_ok = not audio or audio in {"opus", "vorbis"}
    else:
        video_ok = codec in {"h264", "av1"}
        audio_ok = not audio or audio in {"aac", "mp3"}
    direct = suffix in _WEB_NATIVE_CONTAINERS and video_ok and audio_ok
    return direct, not direct


def _metadata_result(
    path: Path,
    *,
    width: int,
    height: int,
    fps: float | None,
    duration: float | None,
    frame_count: int | None,
    codec: str | None,
    audio_codec: str | None,
    container: str | None,
    pixel_format: str | None,
    r_frame_rate: float | None = None,
    avg_frame_rate: float | None = None,
) -> dict[str, Any]:
    if width <= 0 or height <= 0:
        raise _PreviewFault(400, "invalid_video", "The video stream has invalid frame dimensions.")
    if fps is None:
        fps = avg_frame_rate or r_frame_rate
    if frame_count is not None and frame_count <= 0:
        frame_count = None
    estimated = False
    if frame_count is None and duration is not None and duration > 0 and fps is not None:
        frame_count = max(1, round(duration * fps))
        estimated = True
    if duration is None or duration <= 0:
        duration = (frame_count / fps) if frame_count and fps else None
    if not fps or fps <= 0 or duration is None or duration < 0 or frame_count is None:
        raise _PreviewFault(400, "invalid_video", "The video stream has incomplete timing metadata.")
    is_vfr = bool(
        r_frame_rate and avg_frame_rate
        and abs(r_frame_rate - avg_frame_rate) > max(0.001, r_frame_rate * 0.001)
    )
    can_direct_play, needs_transcode = _classify_media(path, codec, audio_codec)
    return {
        "path": str(path),
        "media_kind": "video",
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "frame_count": int(frame_count),
        "duration_seconds": float(duration),
        "codec": codec or "unknown",
        "size_bytes": path.stat().st_size,
        "frame_count_estimated": estimated,
        "is_vfr": is_vfr,
        "can_direct_play": can_direct_play,
        "needs_transcode": needs_transcode,
        "audio_codec": audio_codec,
        "container": container or path.suffix.lstrip(".").lower() or None,
        "has_audio": audio_codec is not None,
        "pixel_format": pixel_format,
    }


def is_still_image_path(path: str | Path) -> bool:
    """Return True when ``path`` refers to a supported still-image extension."""
    return Path(path).suffix.lower() in SUPPORTED_STILL_IMAGE_EXTENSIONS


def _probe_still_image(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise _PreviewFault(503, "media_runtime_unavailable", "Pillow is not installed in this runtime.") from exc
    try:
        with Image.open(path) as opened:
            fmt = (opened.format or path.suffix.lstrip(".") or "image").lower()
            mode = str(opened.mode or "rgb").lower()
            oriented = ImageOps.exif_transpose(opened)
            width, height = int(oriented.width), int(oriented.height)
    except _PreviewFault:
        raise
    except Exception as exc:
        raise _PreviewFault(400, "invalid_image", f"The file could not be probed as an image ({type(exc).__name__}).") from exc
    if width <= 0 or height <= 0:
        raise _PreviewFault(400, "invalid_image", "The still image has invalid dimensions.")
    return {
        "path": str(path),
        "media_kind": "image",
        "width": width,
        "height": height,
        "fps": 1.0,
        "frame_count": 1,
        "duration_seconds": 0.0,
        "codec": fmt[:32],
        "size_bytes": path.stat().st_size,
        "frame_count_estimated": False,
        "is_vfr": False,
        "can_direct_play": True,
        "needs_transcode": False,
        "audio_codec": None,
        "container": path.suffix.lstrip(".").lower() or None,
        "has_audio": False,
        "pixel_format": mode,
    }


def _decode_still_image_native(path: Path) -> Any:
    """Decode a still image at exact native 1:1 resolution (uint8 RGB) without resizing."""
    try:
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise _PreviewFault(503, "media_runtime_unavailable", "Pillow and NumPy are required to decode still images.") from exc
    try:
        with Image.open(path) as opened:
            oriented = ImageOps.exif_transpose(opened)
            rgb = oriented.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8), dtype=np.uint8)
    except _PreviewFault:
        raise
    except Exception as exc:
        raise _PreviewFault(400, "media_decode_failed", f"The still image could not be decoded ({type(exc).__name__}).") from exc


def _metadata_from_ffprobe(path: Path) -> dict[str, Any] | None:
    ffprobe = resolve_media_tool("ffprobe")
    if ffprobe is None:
        return None
    command = [
        ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path),
    ]
    kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 5, "check": False}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        completed = subprocess.run(command, **kwargs)
        if completed.returncode != 0:
            return None
        payload = json.loads(completed.stdout)
        streams = payload.get("streams", [])
        video = next((item for item in streams if item.get("codec_type") == "video"), None)
        if not isinstance(video, dict):
            raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
        audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
        fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}
        r_rate = _fraction_rate(video.get("r_frame_rate"))
        avg_rate = _fraction_rate(video.get("avg_frame_rate"))
        fps = avg_rate or r_rate
        duration = _fraction_rate(video.get("duration")) or _fraction_rate(fmt.get("duration"))
        frame_count_raw = video.get("nb_frames")
        try:
            frame_count = int(frame_count_raw) if frame_count_raw not in (None, "N/A", "") else None
        except (TypeError, ValueError):
            frame_count = None
        format_name = str(fmt.get("format_name") or "")
        if "matroska" in format_name:
            container_name = "mkv"
        elif "mpegts" in format_name:
            container_name = "ts"
        elif "webm" in format_name:
            container_name = "webm"
        elif "mp4" in format_name or "mov" in format_name:
            container_name = "mp4"
        else:
            container_name = path.suffix.lstrip(".").lower() or None
        return _metadata_result(
            path,
            width=int(video.get("width") or 0),
            height=int(video.get("height") or 0),
            fps=fps,
            duration=duration,
            frame_count=frame_count,
            codec=video.get("codec_name"),
            audio_codec=audio.get("codec_name") if isinstance(audio, dict) else None,
            container=container_name,
            pixel_format=video.get("pix_fmt"),
            r_frame_rate=r_rate,
            avg_frame_rate=avg_rate,
        )
    except _PreviewFault:
        raise
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        return None


def _metadata_from_pyav(path: Path) -> dict[str, Any]:
    av = _require_av()
    try:
        with av.open(str(path), mode="r") as source:
            videos = list(source.streams.video)
            if not videos:
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
            stream = videos[0]
            context = stream.codec_context
            fps = _rate(stream)
            frame_count = int(stream.frames) if stream.frames and stream.frames > 0 else None
            stream_duration = None
            if stream.duration is not None and stream.time_base is not None:
                stream_duration = float(stream.duration * stream.time_base)
            container_duration = float(source.duration / av.time_base) if source.duration else None
            audio = next(iter(source.streams.audio), None)
            audio_codec = str(getattr(getattr(audio, "codec_context", None), "name", "") or "") or None
            return _metadata_result(
                path,
                width=int(context.width or stream.width or 0),
                height=int(context.height or stream.height or 0),
                fps=fps,
                duration=stream_duration or container_duration,
                frame_count=frame_count,
                codec=getattr(context, "name", None),
                audio_codec=audio_codec,
                container=path.suffix.lstrip(".").lower() or None,
                pixel_format=getattr(getattr(context, "format", None), "name", None),
                r_frame_rate=_fraction_rate(stream.base_rate),
                avg_frame_rate=_fraction_rate(stream.average_rate),
            )
    except _PreviewFault:
        raise
    except Exception as exc:
        raise _PreviewFault(400, "invalid_video", f"The file could not be probed as video ({type(exc).__name__}).") from exc


def _media_metadata(path: Path) -> dict[str, Any]:
    if is_still_image_path(path):
        return _probe_still_image(path)
    result = _metadata_from_ffprobe(path)
    return result if result is not None else _metadata_from_pyav(path)


def _quick_media_metadata(path: Path) -> dict[str, Any]:
    if is_still_image_path(path):
        return _probe_still_image(path)
    try:
        return _metadata_from_pyav(path)
    except _PreviewFault:
        return _media_metadata(path)


def _frame_seconds(frame: Any, stream: Any) -> float | None:
    if frame.pts is None or stream.time_base is None:
        return None
    offset = int(stream.start_time or 0)
    return float((frame.pts - offset) * stream.time_base)


def _decode_near_timestamp(
    path: Path,
    timestamp: float,
    *,
    frame_index: int | None = None,
    request_id: str | None = None,
) -> tuple[Any, list[Any], int, float | None]:
    av = _require_av()
    try:
        with av.open(str(path), mode="r") as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
            fps = _rate(stream)
            if fps is None or stream.time_base is None:
                raise _PreviewFault(400, "media_decode_failed", "The video stream has no usable frame rate or timestamp time base.")
            duration = None
            if stream.duration is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)
            if timestamp < 0 or (duration is not None and timestamp >= duration):
                raise _PreviewFault(400, "frame_out_of_range", "The requested frame is outside the video frame range.")
            if timestamp > 0:
                offset = int(stream.start_time or 0) + round(timestamp / float(stream.time_base))
                try:
                    container.seek(max(0, offset), stream=stream, backward=True, any_frame=False)
                except Exception:
                    # Some short or damaged clips do not expose a seekable index.
                    is_tiny_clip = duration is not None and duration <= 5.0
                    if frame_index != 0 and not (is_tiny_clip and timestamp <= 2.0):
                        raise
            recent: deque[Any] = deque(maxlen=4)
            before: tuple[Any, float] | None = None
            after: tuple[Any, float] | None = None
            following: Any | None = None
            decoded_frames = iter(container.decode(stream))
            for decoded in decoded_frames:
                _CANCELLATIONS.check(request_id)
                recent.append(decoded)
                seconds = _frame_seconds(decoded, stream)
                if seconds is None:
                    continue
                if seconds < timestamp:
                    before = (decoded, seconds)
                    continue
                after = (decoded, seconds)
                try:
                    following = next(decoded_frames, None)
                except Exception:
                    following = None
                _CANCELLATIONS.check(request_id)
                if following is not None:
                    recent.append(following)
                break
            if after is None:
                if before is None:
                    raise _PreviewFault(400, "frame_out_of_range", "The requested frame is outside the video frame range.")
                chosen = before
            elif before is not None and timestamp - before[1] < after[1] - timestamp:
                chosen = before
            else:
                chosen = after
            target = chosen[0]
            frames = list(recent)
            position = next((index for index, item in enumerate(frames) if item is target), len(frames) - 1)
            previous = frames[position - 1] if position > 0 else target
            next_frame = frames[position + 1] if position + 1 < len(frames) else target
            seconds = _frame_seconds(target, stream)
            selected_index = max(0, round((seconds if seconds is not None else timestamp) * fps))
            return target, [previous, target, next_frame], selected_index, seconds
    except _PreviewFault:
        raise
    except Exception as exc:
        raise _PreviewFault(400, "media_decode_failed", f"The requested video frame could not be decoded ({type(exc).__name__}).") from exc


def _decode_by_index(
    path: Path,
    frame_index: int,
    request_id: str | None = None,
) -> tuple[Any, list[Any], int, float | None]:
    _CANCELLATIONS.check(request_id)
    metadata = _MEDIA_TICKETS.metadata_for(path)
    if frame_index >= int(metadata["frame_count"]):
        raise _PreviewFault(400, "frame_out_of_range", "frame_index is outside the video frame range.")
    return _decode_near_timestamp(path, frame_index / float(metadata["fps"]), frame_index=frame_index, request_id=request_id)


def _decode_by_timestamp(
    path: Path,
    timestamp: float,
    request_id: str | None = None,
) -> tuple[Any, list[Any], int, float | None]:
    return _decode_near_timestamp(path, timestamp, request_id=request_id)


def _rgb_array(frame: Any, av: Any, np: Any) -> Any:
    try:
        image = frame.reformat(format="rgb24")
        return np.ascontiguousarray(image.to_ndarray(), dtype=np.uint8)
    except Exception as exc:
        raise _PreviewFault(400, "media_decode_failed", "The requested video frame could not be converted to RGB.") from exc


def _fit_edge(pixels: Any, max_edge: int, av: Any, np: Any) -> Any:
    height, width = pixels.shape[:2]
    edge = max(height, width)
    if edge <= max_edge:
        return np.ascontiguousarray(pixels, dtype=np.uint8)
    scale = max_edge / edge
    width_out = max(1, int(round(width * scale)))
    height_out = max(1, int(round(height * scale)))
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")
    return np.ascontiguousarray(frame.reformat(width=width_out, height=height_out, format="rgb24").to_ndarray(), dtype=np.uint8)


class _BoundedLRU:
    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._lock = threading.RLock()
        self._items: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._bytes = 0

    def get(self, key: Any) -> Any | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            self._items.move_to_end(key)
            return item[0]

    def put(self, key: Any, value: Any, size: int) -> None:
        if size < 0 or size > self.max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            self._items[key] = (value, size)
            self._bytes += size
            while len(self._items) > self.max_entries or self._bytes > self.max_bytes:
                _, (_, removed_size) = self._items.popitem(last=False)
                self._bytes -= removed_size


_DECODED_FRAME_CACHE = _BoundedLRU(max_entries=32, max_bytes=64 * 1024 * 1024)
_RENDERED_FRAME_CACHE = _BoundedLRU(max_entries=24, max_bytes=64 * 1024 * 1024)


def _source_fingerprint(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return (str(path.resolve()).casefold(), int(stat.st_size), int(stat.st_mtime_ns))


def _cached_decode(
    path: Path,
    *,
    frame_index: int | None,
    timestamp_seconds: float | None,
    max_preview_edge: int,
    request_id: str | None,
) -> tuple[Any, list[Any], int, float | None, bool, float]:
    av = _require_av()
    try:
        import numpy as np
    except ImportError as exc:
        raise _PreviewFault(503, "media_runtime_unavailable", "NumPy is not installed in this runtime.") from exc
    edge = min(2048, max(256, max_preview_edge))
    selector: tuple[str, int] = (
        ("index", frame_index) if frame_index is not None
        else ("timestamp_us", round(float(timestamp_seconds or 0.0) * 1_000_000))
    )
    try:
        cache_key: tuple[Any, ...] | None = (*_source_fingerprint(path), selector, edge)
    except OSError:
        cache_key = None
    cached = _DECODED_FRAME_CACHE.get(cache_key) if cache_key is not None else None
    if cached is not None:
        original, context, selected_index, selected_time = cached
        return original.copy(), [item.copy() for item in context], selected_index, selected_time, True, 0.0

    started = time.perf_counter()
    _CANCELLATIONS.check(request_id)
    if is_still_image_path(path):
        if frame_index is not None and frame_index > 0:
            raise _PreviewFault(400, "frame_out_of_range", "Still images only contain frame_index 0.")
        if timestamp_seconds is not None and timestamp_seconds > 0.0:
            raise _PreviewFault(400, "frame_out_of_range", "Still images only contain timestamp_seconds 0.")
        native = _decode_still_image_native(path)
        _CANCELLATIONS.check(request_id)
        original = _fit_edge(native, edge, av, np)
        context = [original.copy(), original.copy(), original.copy()]
        selected_index, selected_time = 0, 0.0
    else:
        if frame_index is not None:
            target, context_frames, selected_index, selected_time = _decode_by_index(path, frame_index, request_id)
        else:
            assert timestamp_seconds is not None
            target, context_frames, selected_index, selected_time = _decode_by_timestamp(path, timestamp_seconds, request_id)
        _CANCELLATIONS.check(request_id)
        original = _fit_edge(_rgb_array(target, av, np), edge, av, np)
        context = [_fit_edge(_rgb_array(frame, av, np), edge, av, np) for frame in context_frames]
    size = original.nbytes + sum(item.nbytes for item in context)
    if cache_key is not None:
        _DECODED_FRAME_CACHE.put(cache_key, (original.copy(), [item.copy() for item in context], selected_index, selected_time), size)
    decode_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
    return original, context, selected_index, selected_time, False, decode_ms


def _render_cache_key(body: _FrameBody, path: Path) -> tuple[Any, ...]:
    payload = body.model_dump(mode="json", exclude={"request_id"})
    payload["path"] = str(path.resolve())
    normalized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return (*_source_fingerprint(path), normalized)


def _safe_render_error(exc: Exception) -> str:
    message = str(exc).strip()
    if message.startswith("non_commercial_acceptance_required:"):
        return message
    if "weight" in message.casefold():
        return "Required local model weights are unavailable."
    if isinstance(exc, _PreviewFault):
        return exc.message
    return f"Preview render failed ({type(exc).__name__})."


def _png_bytes(pixels: Any) -> bytes:
    height, width = pixels.shape[:2]
    raw = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=3))
        + chunk(b"IEND", b"")
    )


def _png_data_url(pixels: Any) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(pixels)).decode("ascii")


def _root_candidates(variable_names: tuple[str, ...], default: Path) -> list[Path]:
    roots: list[Path] = []
    for name in variable_names:
        raw = os.environ.get(name, "")
        roots.extend(Path(part) for part in raw.split(os.pathsep) if part)
    roots.append(default)
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = os.path.normcase(str(root))
        if key not in seen and root.is_dir():
            seen.add(key)
            unique.append(root)
    return unique


def _model_hub_manifest_path(path: str | Path | None = None) -> Path | None:
    """Resolve the same persisted Model Hub manifest used by the API runtime."""
    if path is not None:
        candidate = Path(path)
    else:
        configured = os.environ.get("NIRMAL_MODEL_HUB_MANIFEST")
        if configured:
            candidate = Path(configured)
        else:
            data_dir = os.environ.get("NIRMAL_DATA_DIR")
            if data_dir:
                candidate = Path(data_dir) / MANIFEST_NAME
            else:
                app_data = os.environ.get("LOCALAPPDATA")
                if app_data:
                    candidate = Path(app_data) / "Nirmal" / "core" / MANIFEST_NAME
                else:
                    candidate = Path.home() / "AppData" / "Local" / "Nirmal" / "core" / MANIFEST_NAME
    if candidate.is_dir():
        candidate = candidate / MANIFEST_NAME
    return candidate


def _local_model_runtime(manifest_path: str | Path | None = None) -> LocalRuntime:
    path = _model_hub_manifest_path(manifest_path)
    manifest = LocalModelManifest(path) if path is not None else LocalModelManifest(None)
    return LocalRuntime(manifest, models_root=DEFAULT_MODELS_ROOT)


def _persisted_non_commercial_acceptance(manifest_path: str | Path | None = None) -> bool:
    path = _model_hub_manifest_path(manifest_path)
    if path is None or not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(value, dict) and value.get("non_commercial_accepted") is True


def _ltx_acceptance_required(body: _FrameBody) -> bool:
    needs_demosaic = body.render_mode in {"demosaic", "demosaic_and_upscale", "multi"}
    return (
        body.restoration_model_id == "kiyo-ltx-v1.2"
        and needs_demosaic
        and not body.non_commercial_accepted
    )


def _restoration_root() -> Path | None:
    from nirmal.engines.kiyo_v4_engine import check_kiyo_v4_availability

    roots = _root_candidates(
        ("NIRMAL_RESTORATION_MODEL_ROOT", "KUKKIRI_WEIGHTS_ROOT", "NIRMAL_WEIGHTS_ROOTS"),
        DEFAULT_MODELS_ROOT / "restoration",
    )
    for root in roots:
        if check_kiyo_v4_availability(root).available:
            return root
    return roots[0] if roots else None


def _upscale_roots() -> list[Path]:
    return _root_candidates(
        ("NIRMAL_UPSCALE_MODEL_ROOT", "NIRMAL_WEIGHTS_ROOTS", "KUKKIRI_WEIGHTS_ROOT"),
        DEFAULT_MODELS_ROOT / "upscale",
    )


class _PreviewCache:
    """One lock-protected resident Spandrel adapter, explicitly released by unload."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.adapters: dict[tuple[str, str, int, int], Any] = {}

    def adapter(self, model_id: str, root: Path, width: int, height: int, geometry: Any) -> Any:
        key = (model_id, str(root.resolve()), width, height)
        if key not in self.adapters:
            # Keep at most one GPU model resident for previews.
            self.adapters.clear()
            _collect_cuda()
            from nirmal.upscale.spandrel_adapter import create_spandrel_adapter

            self.adapters[key] = create_spandrel_adapter(model_id, root, geometry)
        return self.adapters[key]

    def unload(self) -> tuple[int, bool]:
        with self.lock:
            count = len(self.adapters)
            self.adapters.clear()
            return count, _collect_cuda()


def _collect_cuda() -> bool:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            return True
    except Exception:
        return False
    return False


_CACHE = _PreviewCache()


def _demosaic(frames: list[Any], *, root: Path | None, strength: float = 1.0) -> Any:
    if len(frames) != 3:
        raise RuntimeError("kiyo-v4 preview requires a three-frame context window.")
    if root is None:
        raise RuntimeError("kiyo-v4 weights are not installed in a configured local restoration root.")
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in this runtime.") from exc
    from nirmal.engines.kiyo_v4_engine import KiyoV4WorkerClient, check_kiyo_v4_availability

    availability = check_kiyo_v4_availability(root)
    if not availability.available:
        raise RuntimeError(availability.reason or "kiyo-v4 weights are unavailable or failed registry verification.")
    arrays = [np.ascontiguousarray(frame, dtype=np.uint8) for frame in frames]
    client = KiyoV4WorkerClient(root, device="cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        result = client.restore(
            np.stack(arrays),
            input_color_order="RGB",
            output_color_order="RGB",
            strength=float(strength),
        )
    restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
    if restored.ndim != 4 or restored.shape[0] != 3:
        raise RuntimeError("kiyo-v4 returned an unexpected preview context shape.")
    return restored[1].copy()


def _demosaic_ltx(
    frames: list[Any],
    *,
    manifest_path: str | Path | None = None,
    strength: float = 1.05,
    cancel_event: threading.Event | None = None,
) -> Any:
    if len(frames) < 3 or len(frames) > MAX_TEMPORAL_WINDOW_FRAMES:
        raise RuntimeError(
            f"kiyo-ltx-v1.2 preview requires a 3-to-{MAX_TEMPORAL_WINDOW_FRAMES}-frame temporal context window."
        )
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is not installed in this runtime.") from exc
    runtime = _local_model_runtime(manifest_path)
    roots = runtime.restoration_roots()
    if not roots:
        raise RuntimeError("kiyo-ltx-v1.2 weights are not installed in a configured local restoration root.")
    python_executable = runtime.ltx_python()
    if not python_executable:
        raise RuntimeError("No LTX worker Python is configured or recorded by Model Hub adoption.")

    arrays = [np.ascontiguousarray(frame, dtype=np.uint8) for frame in frames]
    crops = np.stack(arrays)
    failures: list[str] = []
    for root in roots:
        client = runtime.ltx_client(root, python_executable)
        availability = client.check_availability(probe_runtime=False)
        if not availability.available:
            if availability.reason:
                failures.append(availability.reason)
            continue
        result = client.restore(
            crops,
            input_color_order="RGB",
            output_color_order="RGB",
            strength=float(strength),
            cancel_event=cancel_event,
        )
        restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
        if restored.ndim != 4 or restored.shape[0] != len(arrays):
            raise RuntimeError("kiyo-ltx-v1.2 returned an unexpected preview context shape.")
        return restored[len(arrays) // 2].copy()
    detail = failures[0] if failures else "No local LTX worker runtime or verified weights are available."
    raise RuntimeError(detail)


_LTX_PREVIEW_MAX_CROP_DIM = 640
_LTX_PREVIEW_FALLBACK_MAX_EDGE = 512


def _roi_box_to_pixels(roi_box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(width - 1, int(round(roi_box[0] * width))))
    y0 = max(0, min(height - 1, int(round(roi_box[1] * height))))
    x1 = max(x0 + 8, min(width, int(round((roi_box[0] + roi_box[2]) * width))))
    y1 = max(y0 + 8, min(height, int(round((roi_box[1] + roi_box[3]) * height))))
    if x1 <= x0:
        x0 = max(0, x1 - 8)
    if y1 <= y0:
        y0 = max(0, y1 - 8)
    return (x0, y0, x1, y1)


def _clamp_box_to_pixels(box: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    x0 = max(0, min(width - 1, int(math.floor(float(box.x0)))))
    y0 = max(0, min(height - 1, int(math.floor(float(box.y0)))))
    x1 = max(0, min(width, int(math.ceil(float(box.x1)))))
    y1 = max(0, min(height, int(math.ceil(float(box.y1)))))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return (x0, y0, x1, y1)


def _detect_preview_blur_boxes(
    pixels: Any,
    *,
    roi_box: list[float] | None = None,
) -> list[tuple[int, int, int, int]]:
    h, w = pixels.shape[:2]
    if roi_box is not None and len(roi_box) == 4:
        return [_roi_box_to_pixels(roi_box, w, h)]
    try:
        from nirmal.scanner.multi_pattern import detect_localized_blur
    except Exception:
        return []
    candidates = detect_localized_blur(pixels, min_area_percent=0.5)
    boxes: list[tuple[int, int, int, int]] = []
    for candidate in candidates[:4]:
        clamped = _clamp_box_to_pixels(candidate.box, w, h)
        if clamped is not None:
            boxes.append(clamped)
    return boxes


def _detect_preview_demosaic_boxes(
    pixels: Any,
    *,
    roi_box: list[float] | None = None,
) -> list[tuple[int, int, int, int]]:
    h, w = pixels.shape[:2]
    if roi_box is not None and len(roi_box) == 4:
        return [_roi_box_to_pixels(roi_box, w, h)]
    try:
        from nirmal.scanner.frequency import assess_prior_demosaic
        from nirmal.scanner.multi_pattern import detect_localized_blur, detect_mosaic_blocks
    except Exception:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for candidate in detect_mosaic_blocks(pixels, min_area_percent=0.25)[:4]:
        clamped = _clamp_box_to_pixels(candidate.box, w, h)
        if clamped is not None:
            boxes.append(clamped)
    if not boxes:
        for candidate in detect_localized_blur(pixels, min_area_percent=0.5)[:4]:
            if assess_prior_demosaic(pixels, candidate.box) is None:
                continue
            clamped = _clamp_box_to_pixels(candidate.box, w, h)
            if clamped is not None:
                boxes.append(clamped)
    return boxes


def _apply_localized_demosaic(
    prepared: list[Any],
    *,
    boxes: list[tuple[int, int, int, int]],
    restore_fn: Any,
    align_multiple: int,
    max_crop_dim: int | None,
    fallback_max_edge: int | None,
    av: Any,
    np: Any,
) -> Any:
    center = prepared[1]
    frame_h, frame_w = center.shape[:2]
    if not boxes:
        if fallback_max_edge is not None and max(frame_h, frame_w) > fallback_max_edge:
            scaled_frames = [_fit_edge(frame, fallback_max_edge, av, np) for frame in prepared]
            restored_small = restore_fn(scaled_frames)
            return _resize_lanczos(restored_small, frame_w, frame_h, av, np)
        return restore_fn(prepared)

    from nirmal.restore.roi import build_feather_mask, composite_crop_into_frame, compute_window_crop_rect
    from nirmal.restore.types import CropRect

    crop_rects = tuple(CropRect(x0, y0, x1, y1) for (x0, y0, x1, y1) in boxes)
    crop_rect = compute_window_crop_rect(
        [(crop_rects, ())],
        frame_w,
        frame_h,
        margin_px=48,
        align_multiple=align_multiple,
    )
    cropped_frames = [
        np.ascontiguousarray(frame[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1], dtype=np.uint8)
        for frame in prepared
    ]
    crop_h, crop_w = crop_rect.height, crop_rect.width
    if max_crop_dim is not None and max(crop_h, crop_w) > max_crop_dim:
        scale = max_crop_dim / float(max(crop_h, crop_w))
        scaled_w = max(align_multiple, int(round((crop_w * scale) / align_multiple)) * align_multiple)
        scaled_h = max(align_multiple, int(round((crop_h * scale) / align_multiple)) * align_multiple)
        scaled_crops = [_resize_lanczos(crop, scaled_w, scaled_h, av, np) for crop in cropped_frames]
        restored_scaled = restore_fn(scaled_crops)
        restored_crop = _resize_lanczos(restored_scaled, crop_w, crop_h, av, np)
    else:
        restored_crop = restore_fn(cropped_frames)
    alpha = build_feather_mask(
        crop_rect,
        crop_rects,
        frame_width=frame_w,
        frame_height=frame_h,
        feather_px=16,
    )
    return composite_crop_into_frame(center, restored_crop, crop_rect, alpha)


def _apply_localized_smudge_rescue(
    prepared: list[Any],
    *,
    boxes: list[tuple[int, int, int, int]],
    manifest_path: str | Path | None,
    strength: float,
    rescue_mode: Literal["auto_guided", "direct_diffusion", "two_stage"],
    cancel_event: threading.Event | None,
    av: Any,
    np: Any,
) -> tuple[Any, str]:
    """Reconstruct localized prior-demosaic / BasicVSR smudged ROIs with Guided Re-Anchor LTX."""
    from nirmal.engines.prior_demosaic_rescue import (
        DEFAULT_GUIDED_REANCHOR_STRENGTH,
        apply_guided_reanchor_grid,
        match_source_luminance_and_grain,
    )
    from nirmal.restore.roi import build_feather_mask, composite_crop_into_frame, compute_window_crop_rect
    from nirmal.restore.types import CropRect

    center = prepared[1]
    frame_h, frame_w = center.shape[:2]
    crop_rects = tuple(CropRect(x0, y0, x1, y1) for (x0, y0, x1, y1) in boxes)
    crop_rect = compute_window_crop_rect(
        [(crop_rects, ())],
        frame_w,
        frame_h,
        margin_px=48,
        align_multiple=32,
    )
    cropped_frames = [
        np.ascontiguousarray(frame[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1], dtype=np.uint8)
        for frame in prepared
    ]
    crop_h, crop_w = crop_rect.height, crop_rect.width
    alpha_full = build_feather_mask(
        crop_rect,
        crop_rects,
        frame_width=frame_w,
        frame_height=frame_h,
        feather_px=16,
    )
    if max(crop_h, crop_w) > _LTX_PREVIEW_MAX_CROP_DIM:
        scale = _LTX_PREVIEW_MAX_CROP_DIM / float(max(crop_h, crop_w))
        work_w = max(32, int(round((crop_w * scale) / 32)) * 32)
        work_h = max(32, int(round((crop_h * scale) / 32)) * 32)
        work_frames = [_resize_lanczos(crop, work_w, work_h, av, np) for crop in cropped_frames]
    else:
        work_h, work_w = crop_h, crop_w
        work_frames = cropped_frames

    # Build binary ROI mask strictly inside crop space for Guided Re-Anchor.
    sx = float(work_w) / float(max(1, crop_w))
    sy = float(work_h) / float(max(1, crop_h))
    work_mask = np.zeros((work_h, work_w), dtype=np.float32)
    for rect in crop_rects:
        rx0 = max(0, min(work_w, int(math.floor((rect.x0 - crop_rect.x0) * sx))))
        ry0 = max(0, min(work_h, int(math.floor((rect.y0 - crop_rect.y0) * sy))))
        rx1 = max(0, min(work_w, int(math.ceil((rect.x1 - crop_rect.x0) * sx))))
        ry1 = max(0, min(work_h, int(math.ceil((rect.y1 - crop_rect.y0) * sy))))
        if rx1 > rx0 and ry1 > ry0:
            work_mask[ry0:ry1, rx0:rx1] = 1.0

    work_stack = np.ascontiguousarray(np.stack(work_frames, axis=0), dtype=np.uint8)
    roi_masks = np.repeat(work_mask[None, ...], len(work_frames), axis=0)
    elevated_strength = min(1.40, max(float(strength), float(DEFAULT_GUIDED_REANCHOR_STRENGTH)))
    reanchor = apply_guided_reanchor_grid(
        work_stack,
        roi_masks,
        strength=elevated_strength,
    )
    anchored_list = [reanchor.anchored_crops[i] for i in range(len(work_frames))]
    restored_work = _demosaic_ltx(
        anchored_list,
        manifest_path=manifest_path,
        strength=reanchor.effective_strength,
        cancel_event=cancel_event,
    )
    restored_crop = (
        _resize_lanczos(restored_work, crop_w, crop_h, av, np)
        if (work_h, work_w) != (crop_h, crop_w)
        else restored_work
    )
    tag = "smudge_rescue:guided_reanchor_ltx"
    if rescue_mode == "two_stage":
        # Match source luminance and film grain strictly inside the rescued ROI.
        matched_stack = match_source_luminance_and_grain(
            cropped_frames[1][None, ...],
            restored_crop[None, ...],
            alpha_full[..., 0][None, ...],
        )
        restored_crop = matched_stack[0]
        tag = "smudge_rescue:two_stage"
    composited = composite_crop_into_frame(center, restored_crop, crop_rect, alpha_full)
    return composited, tag


def _deblur_frame(
    pixels: Any,
    *,
    backend: Literal["auto", "restormer_defocus", "restormer_motion"] = "auto",
    roi_box: list[float] | None = None,
) -> tuple[Any, str]:
    boxes = _detect_preview_blur_boxes(pixels, roi_box=roi_box)
    if not boxes:
        return pixels.copy(), "blur:no_localized_region"
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in this runtime.") from exc
    from nirmal.engines.blur_restorer import BlurRestoreConfig, BlurRestorerClient

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = BlurRestoreConfig(backend=backend, passes=1, device=device)
    client = BlurRestorerClient(config)
    try:
        restored = pixels.copy()
        for box in boxes:
            restored = client.restore_blur_sequence([restored], [box])[0]
        used = getattr(client, "active_backend", None) or getattr(client, "backend", None) or f"restormer:{backend}"
        return restored, str(used)
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()


def _restore_faces_frame(
    pixels: Any,
    *,
    backend: Literal["auto", "codeformer", "gfpgan"] = "auto",
    roi_box: list[float] | None = None,
) -> tuple[Any, str]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in this runtime.") from exc
    from nirmal.engines.face_restorer import FaceRestoreConfig, FaceRestorerClient

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = FaceRestoreConfig(backend=backend, device=device, use_fp16=(device == "cuda"))
    with FaceRestorerClient(config) as client:
        h, w = pixels.shape[:2]
        if roi_box is not None and len(roi_box) == 4:
            x0 = max(0, min(w - 1, int(round(roi_box[0] * w))))
            y0 = max(0, min(h - 1, int(round(roi_box[1] * h))))
            x1 = max(x0 + 16, min(w, int(round((roi_box[0] + roi_box[2]) * w))))
            y1 = max(y0 + 16, min(h, int(round((roi_box[1] + roi_box[3]) * h))))
            crop = pixels[y0:y1, x0:x1].copy()
            restored_crop = client.restore_face_crop(crop)
            out = pixels.copy()
            out[y0:y1, x0:x1] = restored_crop
            return out, f"face:{client.backend}"
        return client.restore_face_crop(pixels), f"face:{client.backend}"


def _preview_subtitle_at(
    path: Path,
    *,
    timestamp_seconds: float,
    checkpoint: str = "faster-whisper-small",
    task: Literal["transcribe", "translate"] = "transcribe",
) -> tuple[str | None, str | None]:
    """Run a fast localized Faster-Whisper transcription around the current timestamp."""
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is not installed; cannot extract audio for subtitle preview.")
    from nirmal.subtitles.engine import generate_subtitles

    start_sec = max(0.0, float(timestamp_seconds) - 3.5)
    duration_sec = 7.0
    with tempfile.TemporaryDirectory(prefix="nirmal-sub-preview-") as tmpdir:
        clip_path = Path(tmpdir) / "slice.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration_sec:.3f}",
            "-i",
            str(path),
            "-vn",
            "-c:a",
            "aac",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(clip_path),
        ]
        run_kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 20, "check": False}
        if sys.platform == "win32":
            run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        completed = subprocess.run(cmd, **run_kwargs)
        if completed.returncode != 0 or not clip_path.is_file():
            raise RuntimeError("No playable audio track found at this timestamp for subtitle preview.")
        srt_path = Path(tmpdir) / "slice.srt"
        result = generate_subtitles(
            clip_path,
            checkpoint_id=checkpoint,
            srt_output_path=srt_path,
            force_task=task,
        )
        cues = getattr(result, "cues", ()) or ()
        text = " ".join(str(getattr(c, "text", "")).strip() for c in cues if str(getattr(c, "text", "")).strip())
        lang = getattr(result, "detected_language", None) or getattr(result, "language", None)
        return (text or "(no speech detected in ±3.5s window)"), (str(lang) if lang else None)


def _laplacian_variance(pixels: Any, np: Any) -> float:
    gray = (
        0.299 * pixels[..., 0].astype(np.float32)
        + 0.587 * pixels[..., 1].astype(np.float32)
        + 0.114 * pixels[..., 2].astype(np.float32)
    )
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def _sharpness_delta_pct(original: Any, rendered: Any, av: Any, np: Any) -> float | None:
    try:
        orig_h, orig_w = original.shape[:2]
        comp = rendered
        if rendered.shape[:2] != (orig_h, orig_w):
            comp = _resize_lanczos(rendered, orig_w, orig_h, av, np)
        base = _laplacian_variance(original, np)
        after = _laplacian_variance(comp, np)
        if base <= 1e-4:
            return None
        return round(((after - base) / base) * 100.0, 1)
    except Exception:
        return None


def _find_ffmpeg() -> str | None:
    try:
        resolved = resolve_media_tool("ffmpeg")
        if resolved:
            return str(resolved)
    except Exception:
        pass
    return shutil.which("ffmpeg")


_WEB_NATIVE_CONTAINERS = frozenset({".mp4", ".m4v", ".webm"})


class _MediaTicket:
    __slots__ = ("ticket", "file_path", "media_type", "transcoded", "mode", "status", "message", "created_at")

    def __init__(self, ticket: str, file_path: Path, media_type: str, transcoded: bool, mode: str, status: str, message: str | None) -> None:
        self.ticket = ticket
        self.file_path = file_path
        self.media_type = media_type
        self.transcoded = transcoded
        self.mode = mode
        self.status = status
        self.message = message
        self.created_at = time.monotonic()


_PROXY_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nirmal-proxy")


class _MediaTicketStore:
    """In-memory bounded registry mapping opaque random tickets to local playable media."""

    TTL_SECONDS = 4 * 3600
    MAX_TICKETS = 48
    PROXY_TTL_SECONDS = 24 * 3600
    PROXY_MAX_BYTES = 2 * 1024 * 1024 * 1024
    SOURCE_METADATA_TTL_SECONDS = 30.0
    SOURCE_METADATA_MAX_ENTRIES = 64

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tickets: dict[str, _MediaTicket] = {}
        self._proxy_cache: dict[tuple[str, int, int], Path] = {}
        self._proxy_inflight: set[tuple[str, int, int]] = set()
        self._proxy_failures: dict[tuple[str, int, int], str] = {}
        self._source_metadata: dict[tuple[str, int, int], tuple[float, dict[str, Any]]] = {}
        self._active_temps: set[Path] = set()
        self._proxy_dir = Path(resolve_temp_root()) / "nirmal-studio-media-proxy"
        self._prune_proxy_cache()

    def _prune(self, now: float) -> None:
        expired = [k for k, v in self._tickets.items() if now - v.created_at > self.TTL_SECONDS]
        for k in expired:
            self._tickets.pop(k, None)
        while len(self._tickets) > self.MAX_TICKETS:
            oldest = min(self._tickets.values(), key=lambda item: item.created_at)
            self._tickets.pop(oldest.ticket, None)

    def _cache_key(self, path: Path) -> tuple[str, int, int]:
        stat = path.stat()
        return (str(path.resolve()).casefold(), int(stat.st_size), int(stat.st_mtime_ns))

    def metadata_for(self, path: Path) -> dict[str, Any]:
        """Reuse recent probe data while Studio polls for a long proxy build."""
        key = self._cache_key(path)
        now = time.monotonic()
        with self._lock:
            cached = self._source_metadata.get(key)
            if cached is not None and now - cached[0] <= self.SOURCE_METADATA_TTL_SECONDS:
                return dict(cached[1])
            if cached is not None:
                self._source_metadata.pop(key, None)

        metadata = _quick_media_metadata(path)
        with self._lock:
            if len(self._source_metadata) >= self.SOURCE_METADATA_MAX_ENTRIES:
                oldest_key = min(self._source_metadata, key=lambda item: self._source_metadata[item][0])
                self._source_metadata.pop(oldest_key, None)
            self._source_metadata[key] = (time.monotonic(), dict(metadata))
        return dict(metadata)

    def _target_for(self, cache_key: tuple[str, int, int]) -> Path:
        digest = hashlib.sha256(f"{cache_key[0]}:{cache_key[1]}:{cache_key[2]}".encode("utf-8")).hexdigest()[:24]
        return self._proxy_dir / f"proxy-{digest}.mp4"

    def _prune_proxy_cache(self) -> None:
        try:
            self._proxy_dir.mkdir(parents=True, exist_ok=True)
            now = time.time()
            candidates: list[tuple[Path, int, float]] = []
            for candidate in self._proxy_dir.glob("proxy-*"):
                try:
                    if not candidate.is_file():
                        continue
                    stat = candidate.stat()
                    if candidate.name.endswith(".tmp.mp4"):
                        if candidate not in self._active_temps:
                            candidate.unlink(missing_ok=True)
                    elif candidate.suffix.lower() == ".mp4":
                        if now - stat.st_mtime > self.PROXY_TTL_SECONDS:
                            candidate.unlink(missing_ok=True)
                        else:
                            candidates.append((candidate, int(stat.st_size), stat.st_mtime))
                except OSError:
                    continue
            total = sum(size for _, size, _ in candidates)
            for candidate, size, _ in sorted(candidates, key=lambda item: item[2]):
                if total <= self.PROXY_MAX_BYTES:
                    break
                try:
                    candidate.unlink(missing_ok=True)
                    total -= size
                except OSError:
                    pass
            with self._lock:
                self._proxy_cache = {key: value for key, value in self._proxy_cache.items() if value.is_file()}
        except OSError:
            return

    def _cached_proxy(self, path: Path) -> Path | None:
        try:
            cache_key = self._cache_key(path)
        except OSError:
            return None
        with self._lock:
            cached = self._proxy_cache.get(cache_key)
            if cached is not None and cached.is_file() and cached.stat().st_size > 0:
                return cached
        target = self._target_for(cache_key)
        if target.is_file() and target.stat().st_size > 0:
            with self._lock:
                self._proxy_cache[cache_key] = target
            return target
        return None

    def _proxy_bitrate_budget(self, duration_seconds: float) -> tuple[int, int]:
        duration = max(1.0, duration_seconds)
        target_total_bps = max(88_000, int(self.PROXY_MAX_BYTES * 8 * 0.75 / duration))
        audio_bps = min(128_000, max(24_000, target_total_bps // 10))
        video_bps = max(64_000, target_total_bps - audio_bps)
        return video_bps, audio_bps

    def _build_playable_proxy(
        self,
        path: Path,
        *,
        copy_video: bool,
        timeout_seconds: float = 180,
        duration_seconds: float = 3600,
    ) -> Path | None:
        try:
            cache_key = self._cache_key(path)
            source_size = path.stat().st_size
        except OSError:
            return None
        cached = self._cached_proxy(path)
        if cached is not None:
            return cached
        ffmpeg = _find_ffmpeg()
        if ffmpeg is None:
            return None
        self._proxy_dir.mkdir(parents=True, exist_ok=True)
        target = self._target_for(cache_key)
        tmp_target = self._proxy_dir / f"{target.stem}.{secrets.token_hex(4)}.tmp.mp4"
        with self._lock:
            self._active_temps.add(tmp_target)
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        attempts: list[list[str]] = []
        # Skip a likely over-budget remux so a long source doesn't spend hours
        # copying a file that will be thrown away before the bounded transcode.
        if copy_video and source_size <= int(self.PROXY_MAX_BYTES * 0.75):
            attempts.append([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(tmp_target),
            ])
        video_bitrate, audio_bitrate = self._proxy_bitrate_budget(duration_seconds)
        attempts.append([
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-b:v", str(video_bitrate),
            "-maxrate", str(video_bitrate), "-bufsize", str(video_bitrate * 2), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", str(audio_bitrate),
            "-movflags", "+faststart", str(tmp_target),
        ])
        try:
            for command in attempts:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                run_kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": remaining, "check": False}
                if sys.platform == "win32":
                    run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                try:
                    completed = subprocess.run(command, **run_kwargs)
                except subprocess.TimeoutExpired:
                    tmp_target.unlink(missing_ok=True)
                    continue
                if completed.returncode == 0 and tmp_target.is_file() and tmp_target.stat().st_size > 0:
                    if tmp_target.stat().st_size > self.PROXY_MAX_BYTES:
                        tmp_target.unlink(missing_ok=True)
                        continue
                    try:
                        tmp_target.replace(target)
                    except OSError:
                        if not target.is_file():
                            raise
                        tmp_target.unlink(missing_ok=True)
                    with self._lock:
                        self._proxy_cache[cache_key] = target
                    self._prune_proxy_cache()
                    return target if target.is_file() else None
                tmp_target.unlink(missing_ok=True)
            return None
        finally:
            tmp_target.unlink(missing_ok=True)
            with self._lock:
                self._active_temps.discard(tmp_target)

    def _schedule_proxy(self, path: Path, *, copy_video: bool, duration_seconds: float) -> None:
        try:
            key = self._cache_key(path)
        except OSError:
            return
        with self._lock:
            if key in self._proxy_inflight or self._cached_proxy(path) is not None:
                return
            if len(self._proxy_inflight) >= 4:
                self._proxy_failures[key] = "Playback preparation is busy. Retry after another proxy finishes."
                return
            self._proxy_inflight.add(key)

        def build() -> None:
            try:
                timeout_seconds = max(180.0, min(24 * 3600.0, 60.0 + max(0.0, duration_seconds) * 3.0))
                try:
                    proxy = self._build_playable_proxy(
                        path,
                        copy_video=copy_video,
                        timeout_seconds=timeout_seconds,
                        duration_seconds=duration_seconds,
                    )
                except Exception:
                    proxy = None
                with self._lock:
                    if proxy is None:
                        self._proxy_failures[key] = (
                            "Could not prepare a seekable playback copy. Check FFmpeg and free disk space, then retry."
                        )
                    else:
                        self._proxy_failures.pop(key, None)
            finally:
                with self._lock:
                    self._proxy_inflight.discard(key)

        try:
            _PROXY_EXECUTOR.submit(build)
        except RuntimeError:
            with self._lock:
                self._proxy_inflight.discard(key)
                self._proxy_failures[key] = "Playback preparation could not be queued. Retry the stream."

    def issue(self, path: Path, metadata: dict[str, Any], *, retry: bool = False) -> _MediaTicket:
        media_type = "video/webm" if path.suffix.lower() == ".webm" else "video/mp4"
        if metadata["can_direct_play"]:
            playable, transcoded, mode, status, message = path, False, "direct", "ready", None
        else:
            cached = self._cached_proxy(path)
            if cached is not None:
                playable, transcoded, mode, status, message = cached, True, "cached_proxy", "ready", None
            else:
                playable, transcoded, mode = path, True, "preparing"
                key = self._cache_key(path)
                if retry:
                    with self._lock:
                        self._proxy_failures.pop(key, None)
                with self._lock:
                    failure_message = self._proxy_failures.get(key)
                if _find_ffmpeg() is None:
                    status = "error"
                    message = "FFmpeg is not available to prepare seekable playback."
                elif failure_message is not None:
                    status = "error"
                    message = failure_message
                else:
                    status = "preparing"
                    message = "Preparing a seekable playback copy. Frame seeking remains available."
                    self._schedule_proxy(
                        path,
                        copy_video=str(metadata.get("codec", "")).lower() == "h264",
                        duration_seconds=float(metadata.get("duration_seconds") or 0.0),
                    )
                    # A small proxy may finish before the ticket is returned.
                    cached = self._cached_proxy(path)
                    if cached is not None:
                        playable, transcoded, mode, status, message = cached, True, "cached_proxy", "ready", None
                    else:
                        with self._lock:
                            failure_message = self._proxy_failures.get(key)
                        if failure_message is not None:
                            status, message = "error", failure_message
        token = secrets.token_urlsafe(32)
        entry = _MediaTicket(token, playable, media_type, transcoded, mode, status, message)
        with self._lock:
            self._prune(time.monotonic())
            self._tickets[token] = entry
        return entry

    def resolve(self, ticket: str) -> _MediaTicket | None:
        with self._lock:
            self._prune(time.monotonic())
            for key, entry in self._tickets.items():
                if secrets.compare_digest(key, ticket):
                    if entry.file_path.is_file():
                        return entry
                    self._tickets.pop(key, None)
                    return None
        return None


_MEDIA_TICKETS = _MediaTicketStore()


def _parse_byte_range(range_header: str | None, file_size: int) -> tuple[int, int] | None:
    if not range_header or file_size <= 0:
        return None
    match = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", range_header)
    if not match:
        return None
    start_s, end_s = match.group(1), match.group(2)
    if not start_s and not end_s:
        return None
    if start_s:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1
    else:
        suffix_len = int(end_s)
        if suffix_len <= 0:
            return None
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    if start >= file_size or end < start:
        return (-1, -1)
    return start, min(end, file_size - 1)


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 256 * 1024):
    remaining = end - start + 1
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            data = handle.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _iter_live_ffmpeg(entry: _MediaTicket):
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        return
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-fflags", "+genpts", "-i", str(entry.file_path)]
    command.extend(["-map", "0:v:0", "-map", "0:a:0?"])
    if entry.mode == "remux":
        command.extend(["-c:v", "copy"])
    else:
        command.extend(["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p"])
    command.extend([
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "frag_keyframe+empty_moov+default_base_moof",
        "-frag_duration", "1000000", "-f", "mp4", "pipe:1",
    ])
    popen_kwargs: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL, "bufsize": 0}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    process = subprocess.Popen(command, **popen_kwargs)
    try:
        if process.stdout is None:
            return
        while True:
            chunk = process.stdout.read(256 * 1024)
            if not chunk:
                break
            yield chunk
    finally:
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass
        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                except OSError:
                    pass
                try:
                    process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass


def _selected_upscale_model(requested: str) -> str:
    if requested != "auto":
        return requested
    return next(
        (candidate for candidate in ("fast.span", "fast.realplksr", "fast.realesrgan-x4plus") if _has_verified_upscale(candidate)),
        "fast.span",
    )


def _resize_lanczos(pixels: Any, width: int, height: int, av: Any, np: Any) -> Any:
    from av.video.reformatter import Interpolation

    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels, dtype=np.uint8), format="rgb24")
    resized = frame.reformat(
        width=max(1, int(width)),
        height=max(1, int(height)),
        format="rgb24",
        interpolation=Interpolation.LANCZOS,
    )
    return np.ascontiguousarray(resized.to_ndarray(), dtype=np.uint8)


def _upscale(pixels: Any, model_id: str, av: Any, np: Any, torch: Any) -> Any:
    from nirmal.upscale.contract import FrameIdentity, StreamGeometry, WindowSpec

    height, width = pixels.shape[:2]
    roots = _upscale_roots()
    if not roots:
        raise RuntimeError("No local upscaler weights root is configured or present.")
    # The adapter registry performs the authoritative local size, hash, and license checks.
    geometry = StreamGeometry(
        width=width,
        height=height,
        pix_fmt="rgb24",
        color_primaries=None,
        color_transfer=None,
        color_space=None,
        color_range="jpeg",
        fps_num=1,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=1,
    )
    failure = "The requested local upscaler is unavailable or failed registry verification."
    for root in roots:
        try:
            adapter = _CACHE.adapter(model_id, root, width, height, geometry)
            with torch.no_grad():
                output = adapter.process_window(
                    [np.ascontiguousarray(pixels, dtype=np.uint8)],
                    WindowSpec(start=0, end=1, context_before=0, context_after=0),
                    [FrameIdentity(index=0, pts=0, time_base_num=1, time_base_den=1)],
                )
            if output:
                return np.ascontiguousarray(output[0].pixels, dtype=np.uint8)
        except Exception as exc:
            failure = str(exc) or type(exc).__name__
    raise RuntimeError(failure)


def _has_verified_upscale(model_id: str) -> bool:
    try:
        from nirmal.upscale.registry import engine_status

        return any(engine_status(model_id, root).available for root in _upscale_roots())
    except Exception:
        return False


def _render_frame(
    body: _FrameBody,
    path: Path,
    *,
    manifest_path: str | Path | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    convert_settings: ConvertSettings | None = None
    if body.render_mode == "convert":
        try:
            convert_settings = ConvertSettings.model_validate(body.convert_settings or {})
        except ValidationError as exc:
            raise _PreviewFault(422, "validation_error", "Invalid convert_settings.") from exc

    av = _require_av()
    try:
        import numpy as np
    except ImportError as exc:
        raise _PreviewFault(503, "media_runtime_unavailable", "NumPy is not installed in this runtime.") from exc

    _CANCELLATIONS.check(body.request_id)
    edge = min(2048, max(256, body.max_preview_edge))
    original, context_pixels, selected_index, selected_time, cache_hit, decode_ms = _cached_decode(
        path,
        frame_index=body.frame_index,
        timestamp_seconds=body.timestamp_seconds,
        max_preview_edge=edge,
        request_id=body.request_id,
    )
    original_url = _png_data_url(original)
    result: dict[str, Any] = {
        "path": str(path),
        "frame_index": selected_index,
        "timestamp_seconds": selected_time,
        "original_data_url": original_url,
        "rendered_data_url": None,
        "render_available": True,
        "render_error": None,
        "render_error_code": None,
        "render_ms": 0,
        "model_used": None,
        "stages_applied": [],
        "sharpness_delta_pct": None,
        "subtitle_text": None,
        "subtitle_language": None,
        "cache_hit": cache_hit,
        "decode_ms": round(decode_ms, 2),
    }
    if body.render_mode == "original":
        return result

    started = time.perf_counter()
    if body.render_mode == "convert":
        _CANCELLATIONS.check(body.request_id)
        try:
            encoder = importlib.import_module("nirmal.convert.encoder")
            preview_convert_frame = encoder.preview_convert_frame
        except (ImportError, AttributeError) as exc:
            raise _PreviewFault(
                503,
                "convert_engine_unavailable",
                "The local conversion preview engine is not available.",
            ) from exc
        try:
            with tempfile.TemporaryDirectory(prefix="nirmal-convert-preview-") as workdir:
                payload = preview_convert_frame(
                    path,
                    selected_index,
                    convert_settings,
                    workdir=Path(workdir),
                )
            if not isinstance(payload, dict):
                raise RuntimeError("Conversion preview returned an unexpected payload.")
            png_bytes = payload.get("png_bytes")
            if not isinstance(png_bytes, (bytes, bytearray)) or not png_bytes:
                raise RuntimeError("Conversion preview returned empty PNG bytes.")
            image_data_url = "data:image/png;base64," + base64.b64encode(bytes(png_bytes)).decode("ascii")
            estimate_fields = (
                "estimated_bytes",
                "estimated_ratio",
                "estimated_vmaf",
                "estimated_xpsnr",
                "chosen_crf",
                "encoder",
                "vmaf_floor_warning",
            )
            _CANCELLATIONS.check(body.request_id)
            convert_estimate = {field: payload.get(field) for field in estimate_fields}
            result.update(
                rendered_data_url=image_data_url,
                image_data_url=image_data_url,
                convert_estimate=convert_estimate,
                render_available=True,
                render_error=None,
                render_error_code=None,
                render_ms=max(0, round((time.perf_counter() - started) * 1000)),
                model_used=convert_estimate["encoder"],
                stages_applied=[f"convert:{convert_estimate['encoder'] or 'ffmpeg'}"],
            )
        except _PreviewFault:
            raise
        except Exception as exc:
            error = _safe_render_error(exc)
            result.update(
                rendered_data_url=None,
                image_data_url=None,
                convert_estimate=None,
                render_available=False,
                render_error=error,
                render_error_code="convert_preview_failed",
                render_ms=max(0, round((time.perf_counter() - started) * 1000)),
                model_used=None,
            )
        return result

    stages_applied: list[str] = []
    try:
        needs_demosaic = body.render_mode in {"demosaic", "demosaic_and_upscale"} or (
            body.render_mode == "multi" and (
                body.demosaic_enabled
                if body.demosaic_enabled is not None
                else not (
                    body.blur_rescue_enabled
                    or body.face_enhancement_enabled
                    or body.subtitle_preview_enabled
                    or body.scale_factor is not None
                )
            )
        )
        needs_deblur = body.render_mode == "deblur" or body.blur_rescue_enabled
        needs_face = body.render_mode == "face" or body.face_enhancement_enabled
        needs_upscale = body.render_mode in {"upscale", "demosaic_and_upscale"} or (
            body.render_mode == "multi" and body.scale_factor is not None
        )
        needs_subtitle = body.render_mode == "subtitle" or body.subtitle_preview_enabled

        use_ltx_smudge_rescue = (
            needs_deblur
            and body.restoration_model_id == "kiyo-ltx-v1.2"
            and body.blur_backend == "auto"
        )
        _CANCELLATIONS.check(body.request_id)
        if (
            (needs_demosaic or use_ltx_smudge_rescue)
            and body.restoration_model_id == "kiyo-ltx-v1.2"
            and not body.non_commercial_accepted
            and not _persisted_non_commercial_acceptance(manifest_path)
        ):
            raise RuntimeError(
                "non_commercial_acceptance_required: Accept the LTX non-commercial license "
                "before using kiyo-ltx-v1.2 preview."
            )

        subtitle_text: str | None = None
        subtitle_language: str | None = None

        rendered_max_edge = edge
        input_edge = max(256, edge // 4) if needs_upscale else edge
        rendered = _fit_edge(original, input_edge, av, np)
        prepared = [_fit_edge(pixels, input_edge, av, np) for pixels in context_pixels] if (needs_demosaic or use_ltx_smudge_rescue) else []
        smudge_rescue_done = False

        if needs_demosaic:
            _CANCELLATIONS.check(body.request_id)
            mosaic_boxes = _detect_preview_demosaic_boxes(prepared[1], roi_box=body.roi_box)
            if use_ltx_smudge_rescue:
                blur_boxes = _detect_preview_blur_boxes(prepared[1], roi_box=body.roi_box)
                if blur_boxes and (body.roi_box is not None or not mosaic_boxes or mosaic_boxes == blur_boxes):
                    # Localized smudged/prior-demosaiced ROI: run one Guided Re-Anchor LTX pass
                    # strictly inside the smudged ROI instead of running LTX twice or optical Restormer.
                    rendered, rescue_tag = _apply_localized_smudge_rescue(
                        prepared,
                        boxes=blur_boxes,
                        manifest_path=manifest_path,
                        strength=body.restoration_strength,
                        rescue_mode=body.rescue_mode,
                        cancel_event=cancel_event,
                        av=av,
                        np=np,
                    )
                    _CANCELLATIONS.check(body.request_id)
                    stages_applied.append(rescue_tag)
                    smudge_rescue_done = True
            if not smudge_rescue_done:
                if not mosaic_boxes and needs_deblur:
                    mosaic_boxes = _detect_preview_blur_boxes(prepared[1], roi_box=body.roi_box)
                if body.restoration_model_id == "kiyo-v4":
                    with _CACHE.lock:
                        rendered = _apply_localized_demosaic(
                            prepared,
                            boxes=mosaic_boxes,
                            restore_fn=lambda batch: _demosaic(
                                batch,
                                root=_restoration_root(),
                                strength=body.restoration_strength,
                            ),
                            align_multiple=8,
                            max_crop_dim=None,
                            fallback_max_edge=None,
                            av=av,
                            np=np,
                        )
                else:
                    rendered = _apply_localized_demosaic(
                        prepared,
                        boxes=mosaic_boxes,
                        restore_fn=lambda batch: _demosaic_ltx(
                            batch,
                            manifest_path=manifest_path,
                            strength=body.restoration_strength,
                            cancel_event=cancel_event,
                        ),
                        align_multiple=32,
                        max_crop_dim=_LTX_PREVIEW_MAX_CROP_DIM,
                        fallback_max_edge=_LTX_PREVIEW_FALLBACK_MAX_EDGE,
                        av=av,
                        np=np,
                    )
                _CANCELLATIONS.check(body.request_id)
                stages_applied.append(body.restoration_model_id)

        if needs_deblur and use_ltx_smudge_rescue and not smudge_rescue_done:
            _CANCELLATIONS.check(body.request_id)
            smudge_boxes = _detect_preview_blur_boxes(rendered, roi_box=body.roi_box)
            if not smudge_boxes:
                stages_applied.append("blur:no_localized_region")
            else:
                rescue_context = [prepared[0], rendered, prepared[2]] if len(prepared) == 3 else [rendered, rendered, rendered]
                rendered, rescue_tag = _apply_localized_smudge_rescue(
                    rescue_context,
                    boxes=smudge_boxes,
                    manifest_path=manifest_path,
                    strength=body.restoration_strength,
                    rescue_mode=body.rescue_mode,
                    cancel_event=cancel_event,
                    av=av,
                    np=np,
                )
                _CANCELLATIONS.check(body.request_id)
                stages_applied.append(rescue_tag)
            smudge_rescue_done = True

        with _CACHE.lock:
            if needs_deblur and not smudge_rescue_done:
                _CANCELLATIONS.check(body.request_id)
                rendered, blur_tag = _deblur_frame(
                    rendered,
                    backend=body.blur_backend,
                    roi_box=body.roi_box,
                )
                stages_applied.append(blur_tag)

            if needs_face:
                _CANCELLATIONS.check(body.request_id)
                rendered, face_tag = _restore_faces_frame(
                    rendered,
                    backend=body.face_backend,
                    roi_box=body.roi_box,
                )
                stages_applied.append(face_tag)

            if needs_upscale:
                _CANCELLATIONS.check(body.request_id)
                try:
                    import torch
                except ImportError as exc:
                    raise RuntimeError("PyTorch is not installed in this runtime.") from exc
                selected_upscale = _selected_upscale_model(body.upscale_model_id)
                rendered = _upscale(rendered, selected_upscale, av, np, torch)
                if body.scale_factor in {1.5, 2.0}:
                    source_height, source_width = original.shape[:2]
                    target_width = round(source_width * body.scale_factor)
                    target_height = round(source_height * body.scale_factor)
                    rendered = _resize_lanczos(
                        rendered,
                        target_width,
                        target_height,
                        av,
                        np,
                    )
                    rendered_max_edge = max(rendered_max_edge, target_width, target_height)
                stages_applied.append(selected_upscale)

        rendered = _fit_edge(rendered, rendered_max_edge, av, np)
        sharpness_delta = _sharpness_delta_pct(original, rendered, av, np) if (needs_demosaic or needs_deblur or needs_face or needs_upscale) else None
        used = "+".join(stages_applied) if stages_applied else None
        result.update(
            rendered_data_url=_png_data_url(rendered),
            render_available=True,
            render_error=None,
            render_error_code=None,
            render_ms=max(0, round((time.perf_counter() - started) * 1000)),
            model_used=used,
            stages_applied=stages_applied,
            sharpness_delta_pct=sharpness_delta,
            subtitle_text=subtitle_text,
            subtitle_language=subtitle_language,
        )
    except Exception as exc:
        if isinstance(exc, _PreviewFault):
            raise
        error = _safe_render_error(exc)
        result.update(
            rendered_data_url=None,
            render_available=False,
            render_error=error,
            render_error_code=(
                "non_commercial_acceptance_required"
                if error.startswith("non_commercial_acceptance_required:")
                else None
            ),
            render_ms=max(0, round((time.perf_counter() - started) * 1000)),
            model_used=None,
        )
    if needs_subtitle and result.get("render_available") is not False:
        _CANCELLATIONS.check(body.request_id)
        try:
            subtitle_text, subtitle_language = _preview_subtitle_at(
                path,
                timestamp_seconds=float(selected_time or 0.0),
                checkpoint=body.subtitle_checkpoint,
                task=body.subtitle_task,
            )
            stages_applied.append(f"subtitle:{body.subtitle_checkpoint}")
            result.update(subtitle_text=subtitle_text, subtitle_language=subtitle_language, stages_applied=stages_applied)
        except _PreviewFault:
            raise
        except Exception as exc:
            result.update(
                rendered_data_url=None,
                render_available=False,
                render_error=_safe_render_error(exc),
                render_error_code="subtitle_preview_failed",
            )
    _CANCELLATIONS.check(body.request_id)
    return result


def _render_frame_request(
    body: _FrameBody,
    path: Path,
    manifest_path: str | Path | None,
    request_event: threading.Event | None,
) -> dict[str, Any]:
    request_id = body.request_id
    try:
        _CANCELLATIONS.check(request_id)
        key = _render_cache_key(body, path)
        cached = _RENDERED_FRAME_CACHE.get(key)
        if cached is not None:
            result = dict(cached)
            _CANCELLATIONS.check(request_id)
            result["cache_hit"] = True
            result["decode_ms"] = 0.0
            return result
        result = _render_frame(body, path, manifest_path=manifest_path, cancel_event=request_event)
        if result.get("render_available") is not False:
            size = len(json.dumps(result, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
            _RENDERED_FRAME_CACHE.put(key, dict(result), size)
        return result
    finally:
        if request_id is not None and request_event is not None:
            _CANCELLATIONS.end(request_id, request_event)


def _issue_media_ticket(path: Path, retry: bool = False) -> _MediaTicket:
    metadata = _MEDIA_TICKETS.metadata_for(path)
    return _MEDIA_TICKETS.issue(path, metadata, retry=retry)


# ---------------------------------------------------------------------------
# Stage 2 (Pillar C): Two-Tier Progressive Temporal Instant Frame Engine (v2)
# ---------------------------------------------------------------------------


class _InstantFrameCancelled(Exception):
    """Internal control-flow signal when a newer request_seq supersedes an active job."""

    def __init__(self, tier: Literal[1, 2] | None = None) -> None:
        super().__init__("instant frame request cancelled")
        self.tier = tier


class _ManualBrushStrokeBody(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    stroke_id: str = Field(min_length=1, max_length=128)
    frame_index: int = Field(ge=0)
    start_frame: int | None = Field(default=None, ge=0)
    end_frame: int | None = Field(default=None, ge=0)
    propagate_mode: Literal["none", "bbox_track", "optical_flow"] = "none"
    points: list[tuple[float, float]] = Field(min_length=1)
    radius_px: float = Field(gt=0.0)
    erase: bool = False

    @model_validator(mode="after")
    def validate_points(self) -> _ManualBrushStrokeBody:
        for nx, ny in self.points:
            if not (0.0 <= float(nx) <= 1.0 and 0.0 <= float(ny) <= 1.0):
                raise ValueError("manual brush stroke point coordinates must be in [0, 1].")
        if self.start_frame is not None and self.end_frame is not None and self.end_frame < self.start_frame:
            raise ValueError("end_frame must be >= start_frame.")
        return self


class _FaceIdentityBody(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    face_enhancement_enabled: bool
    face_backend: Literal["auto", "codeformer", "gfpgan"] = "auto"
    face_identity_lock_enabled: bool = False
    allow_non_commercial_identity_models: bool = False
    reference_face_path: str | None = None
    reference_frame_index: int | None = Field(default=None, ge=0)
    fidelity: float = Field(default=0.7, ge=0.0, le=1.0)


class _LoraModuleBody(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    module_id: str | None = None
    path: str = Field(min_length=1, max_length=4096)
    strength: float = Field(ge=0.0, le=2.0)
    enabled: bool = True


class _InstantFrameWsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["preview.request"]
    request_seq: int = Field(ge=1)
    path: str = Field(min_length=1, max_length=32768)
    media_kind: Literal["video", "image"]
    frame_index: int | None = Field(default=None, ge=0)
    timestamp_seconds: float | None = Field(default=None, ge=0.0)
    render_mode: str = Field(min_length=1, max_length=64)
    coverage_mode: Literal["auto_spans", "manual_brush", "full_frame"]
    tiers: list[Literal[1, 2]] = Field(default_factory=lambda: [1, 2], min_length=1, max_length=2)
    temporal_window_frames: int = Field(
        default=DEFAULT_TEMPORAL_WINDOW_FRAMES,
        ge=1,
        le=MAX_TEMPORAL_WINDOW_FRAMES,
    )
    roi_box: list[float] | None = None
    manual_strokes: list[_ManualBrushStrokeBody] = Field(default_factory=list)
    restoration_model_id: str = "kiyo-v4"
    restoration_strength: float = Field(default=1.05, ge=0.2, le=1.5)
    blur_backend: str = "auto"
    face_identity: _FaceIdentityBody | None = None
    lora_modules: list[_LoraModuleBody] = Field(default_factory=list)
    upscale_model_id: str | None = None
    scale_factor: float | None = None
    non_commercial_accepted: bool = False

    @model_validator(mode="after")
    def validate_ws_request(self) -> _InstantFrameWsRequest:
        if self.roi_box is not None:
            if len(self.roi_box) != 4 or any(not (0.0 <= float(v) <= 1.0) for v in self.roi_box):
                raise ValueError("roi_box must be four normalized coordinates in [0, 1].")
        deduped_tiers: list[Literal[1, 2]] = []
        for tier in self.tiers:
            if tier not in deduped_tiers:
                deduped_tiers.append(tier)
        self.tiers = deduped_tiers
        if self.media_kind == "video" and self.frame_index is None and self.timestamp_seconds is None:
            self.frame_index = 0
        return self


def encode_instant_frame_packet(header: dict[str, Any], image_bytes: bytes = b"") -> bytes:
    """Encode a binary Instant Frame v2 packet: [uint32_be json_len][utf8 header][image_bytes]."""
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + image_bytes


def decode_instant_frame_packet(packet: bytes) -> tuple[dict[str, Any], bytes]:
    """Decode a binary Instant Frame v2 packet into ``(header_dict, image_bytes)``."""
    if len(packet) < 4:
        raise ValueError("Instant Frame binary packet is shorter than the 4-byte length prefix.")
    (header_len,) = struct.unpack(">I", packet[:4])
    if header_len == 0 or 4 + header_len > len(packet):
        raise ValueError("Instant Frame binary packet header length is out of bounds.")
    header = json.loads(packet[4 : 4 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Instant Frame binary packet header must be a JSON object.")
    return header, packet[4 + header_len :]


def _encode_instant_frame_image(
    pixels: Any,
    *,
    prefer_webp: bool = True,
    lossless: bool = False,
) -> tuple[bytes, Literal["image/webp", "image/png"]]:
    """Encode an RGB uint8 frame to WebP (Q96 / lossless) via Pillow, with PNG fallback."""
    if prefer_webp:
        try:
            from PIL import Image, features

            if features.check("webp"):
                buf = io.BytesIO()
                img = Image.fromarray(pixels, mode="RGB")
                if lossless:
                    img.save(buf, format="WEBP", lossless=True, quality=96, method=2)
                else:
                    img.save(buf, format="WEBP", quality=96, method=1)
                return buf.getvalue(), "image/webp"
        except Exception:
            pass
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(pixels, mode="RGB").save(buf, format="PNG", compress_level=3)
        return buf.getvalue(), "image/png"
    except Exception:
        return _png_bytes(pixels), "image/png"


class _NativeTemporalRingBuffer:
    """Bounded 9-to-17-frame native-resolution (1:1 RGB uint8) ring buffer around the playhead.

    Never pre-downscales or JPEG-recompresses frames prior to mosaic/blur inference.
    """

    def __init__(
        self,
        *,
        max_frames: int = MAX_TEMPORAL_WINDOW_FRAMES,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.max_frames = max(1, min(MAX_TEMPORAL_WINDOW_FRAMES, int(max_frames)))
        self.max_bytes = max(16 * 1024 * 1024, int(max_bytes))
        self._lock = threading.RLock()
        self._fingerprint: tuple[str, int, int] | None = None
        self._frames: OrderedDict[int, Any] = OrderedDict()
        self._timestamps: dict[int, float | None] = {}
        self._total_bytes = 0
        self.decode_calls = 0

    def clear(self) -> int:
        with self._lock:
            count = len(self._frames)
            self._frames.clear()
            self._timestamps.clear()
            self._total_bytes = 0
            self._fingerprint = None
            return count

    def cached_indices(self, fingerprint: tuple[str, int, int] | None = None) -> list[int]:
        with self._lock:
            if fingerprint is not None and self._fingerprint != fingerprint:
                return []
            return sorted(self._frames.keys())

    def _ensure_source(self, fingerprint: tuple[str, int, int]) -> None:
        if self._fingerprint != fingerprint:
            self._frames.clear()
            self._timestamps.clear()
            self._total_bytes = 0
            self._fingerprint = fingerprint

    def get(self, fingerprint: tuple[str, int, int], frame_index: int) -> tuple[Any, float | None] | None:
        with self._lock:
            if self._fingerprint != fingerprint:
                return None
            frame = self._frames.get(frame_index)
            if frame is None:
                return None
            self._frames.move_to_end(frame_index)
            return frame, self._timestamps.get(frame_index)

    def put(
        self,
        fingerprint: tuple[str, int, int],
        frame_index: int,
        pixels: Any,
        timestamp: float | None = None,
        *,
        anchor_index: int | None = None,
    ) -> None:
        nbytes = int(getattr(pixels, "nbytes", 0))
        if nbytes <= 0 or nbytes > self.max_bytes:
            return
        with self._lock:
            self._ensure_source(fingerprint)
            old = self._frames.pop(frame_index, None)
            if old is not None:
                self._total_bytes -= int(getattr(old, "nbytes", 0))
            self._frames[frame_index] = pixels
            self._timestamps[frame_index] = timestamp
            self._total_bytes += nbytes
            while len(self._frames) > self.max_frames or self._total_bytes > self.max_bytes:
                if anchor_index is not None and len(self._frames) > 1:
                    evict_idx = max(
                        (idx for idx in self._frames if idx != frame_index),
                        key=lambda idx: abs(idx - anchor_index),
                    )
                    removed = self._frames.pop(evict_idx)
                    self._timestamps.pop(evict_idx, None)
                else:
                    evict_idx, removed = self._frames.popitem(last=False)
                    self._timestamps.pop(evict_idx, None)
                self._total_bytes -= int(getattr(removed, "nbytes", 0))

    def decode_window(
        self,
        path: Path,
        *,
        media_kind: Literal["video", "image"],
        frame_index: int | None,
        timestamp_seconds: float | None,
        temporal_window_frames: int,
        cancel_check: Callable[[], None],
    ) -> tuple[Any, list[Any], int, int, float | None, list[int], bool]:
        """Return ``(center_rgb, window_rgb_list, center_pos, frame_index, timestamp, indices, cache_hit)``."""
        cancel_check()
        try:
            import numpy as np
        except ImportError as exc:
            raise _PreviewFault(503, "media_runtime_unavailable", "NumPy is not installed in this runtime.") from exc

        fingerprint = _source_fingerprint(path)
        window_size = max(1, min(self.max_frames, int(temporal_window_frames)))

        if media_kind == "image" or is_still_image_path(path):
            if frame_index is not None and frame_index > 0:
                raise _PreviewFault(400, "frame_out_of_range", "Still images only contain frame_index 0.")
            cached = self.get(fingerprint, 0)
            if cached is not None:
                native, _ts = cached
                return native.copy(), [native.copy()], 0, 0, 0.0, [0], True
            cancel_check()
            native = _decode_still_image_native(path)
            with self._lock:
                self.decode_calls += 1
            self.put(fingerprint, 0, native, 0.0, anchor_index=0)
            return native.copy(), [native.copy()], 0, 0, 0.0, [0], False

        metadata = _MEDIA_TICKETS.metadata_for(path)
        frame_count = max(1, int(metadata["frame_count"]))
        fps = float(metadata["fps"])
        duration = float(metadata["duration_seconds"])

        if frame_index is not None:
            if frame_index < 0 or frame_index >= frame_count:
                raise _PreviewFault(400, "frame_out_of_range", "frame_index is outside the video frame range.")
            center_index = frame_index
        else:
            ts = float(timestamp_seconds or 0.0)
            if ts < 0.0 or (duration > 0.0 and ts > duration + (0.5 / max(1.0, fps))):
                raise _PreviewFault(400, "frame_out_of_range", "timestamp_seconds is outside the video duration.")
            center_index = min(frame_count - 1, max(0, int(round(ts * fps))))

        eff_window = min(window_size, frame_count)
        half_before = (eff_window - 1) // 2
        half_after = eff_window - 1 - half_before
        start_idx = max(0, center_index - half_before)
        end_idx = min(frame_count - 1, center_index + half_after)
        if end_idx - start_idx + 1 < eff_window:
            if start_idx == 0:
                end_idx = min(frame_count - 1, eff_window - 1)
            elif end_idx == frame_count - 1:
                start_idx = max(0, frame_count - eff_window)
        desired_indices = list(range(start_idx, end_idx + 1))

        missing: list[int] = []
        for idx in desired_indices:
            if self.get(fingerprint, idx) is None:
                missing.append(idx)

        if not missing:
            frames_out: list[Any] = []
            center_ts: float | None = None
            for idx in desired_indices:
                entry = self.get(fingerprint, idx)
                assert entry is not None
                frames_out.append(entry[0].copy())
                if idx == center_index:
                    center_ts = entry[1]
            center_pos = desired_indices.index(center_index)
            return frames_out[center_pos], frames_out, center_pos, center_index, center_ts, desired_indices, True

        # Decode missing native 1:1 frames sequentially around the window.
        av = _require_av()
        with self._lock:
            self.decode_calls += 1
        min_missing = min(missing)
        seek_start = max(0, min(start_idx, min_missing))
        decoded_map: dict[int, tuple[Any, float | None]] = {}
        try:
            with av.open(str(path), mode="r") as container:
                stream = next(iter(container.streams.video), None)
                if stream is None:
                    raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
                stream_fps = _rate(stream) or fps
                if seek_start > 0 and stream.time_base is not None:
                    seek_ts = seek_start / stream_fps
                    offset = int(stream.start_time or 0) + round(seek_ts / float(stream.time_base))
                    try:
                        container.seek(max(0, offset), stream=stream, backward=True, any_frame=False)
                    except Exception:
                        pass
                fallback_counter = 0
                for av_frame in container.decode(stream):
                    cancel_check()
                    sec = _frame_seconds(av_frame, stream)
                    if sec is not None:
                        idx = max(0, min(frame_count - 1, int(round(sec * stream_fps))))
                    else:
                        idx = min(frame_count - 1, fallback_counter)
                    fallback_counter += 1
                    if idx < start_idx:
                        continue
                    if idx > end_idx:
                        if center_index in decoded_map or self.get(fingerprint, center_index) is not None:
                            break
                        if idx > end_idx + 2:
                            break
                    if start_idx <= idx <= end_idx and idx not in decoded_map:
                        rgb = _rgb_array(av_frame, av, np)
                        decoded_map[idx] = (rgb, sec)
                        self.put(fingerprint, idx, rgb, sec, anchor_index=center_index)
                    if len(decoded_map) >= len(missing) and all(
                        (i in decoded_map or self.get(fingerprint, i) is not None) for i in desired_indices
                    ):
                        break
        except (_PreviewFault, _InstantFrameCancelled):
            raise
        except Exception as exc:
            raise _PreviewFault(
                400,
                "media_decode_failed",
                f"Failed to decode native temporal window ({type(exc).__name__}).",
            ) from exc

        # Assemble exact ordered window; if a VFR timestamp skipped an index, use nearest available neighbor.
        assembled: dict[int, tuple[Any, float | None]] = {}
        for idx in desired_indices:
            if idx in decoded_map:
                assembled[idx] = decoded_map[idx]
            else:
                cached_entry = self.get(fingerprint, idx)
                if cached_entry is not None:
                    assembled[idx] = cached_entry
        if not assembled:
            raise _PreviewFault(400, "frame_out_of_range", "No frames could be decoded in the requested window.")

        available_sorted = sorted(assembled.keys())
        window_frames: list[Any] = []
        center_ts = None
        for idx in desired_indices:
            if idx in assembled:
                rgb, sec = assembled[idx]
            else:
                nearest = min(available_sorted, key=lambda avail: abs(avail - idx))
                rgb, sec = assembled[nearest]
            window_frames.append(rgb.copy())
            if idx == center_index:
                center_ts = sec if sec is not None else (center_index / fps)
        center_pos = desired_indices.index(center_index)
        return window_frames[center_pos], window_frames, center_pos, center_index, center_ts, desired_indices, False


class _WarmPreviewSession:
    """Persistent warm VRAM preview state shared across Instant Frame WebSocket requests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.ring_buffer = _NativeTemporalRingBuffer(max_frames=MAX_TEMPORAL_WINDOW_FRAMES)
        self._gpu_preflight: dict[str, Any] | None = None

    def gpu_preflight(self, *, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._gpu_preflight is None or refresh:
                try:
                    self._gpu_preflight = dict(probe_gpu_preflight())
                except Exception:
                    self._gpu_preflight = {
                        "active_rung": "RUNG_4_DIAGNOSTIC_CPU",
                        "cuda_available": False,
                    }
            return dict(self._gpu_preflight)

    def gpu_rung(self) -> str:
        return str(self.gpu_preflight().get("active_rung") or "RUNG_4_DIAGNOSTIC_CPU")

    def cuda_available(self) -> bool:
        return bool(self.gpu_preflight().get("cuda_available", False))

    def unload(self) -> int:
        with self._lock:
            cleared = self.ring_buffer.clear()
            self._gpu_preflight = None
            return cleared


_WARM_SESSION = _WarmPreviewSession()


class _WsPreviewSessionState:
    """Per-connection monotonic request_seq tracker and atomic cancellation registry."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._latest_seq = 0
        self._active_events: dict[int, threading.Event] = {}

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._latest_seq

    def register_request(self, request_seq: int) -> threading.Event | None:
        """Register ``request_seq`` and atomically cancel all older active jobs.

        Returns ``None`` if ``request_seq`` is already stale (``<= latest_seq``).
        """
        with self._lock:
            if request_seq <= self._latest_seq:
                return None
            self._latest_seq = request_seq
            for old_seq, old_event in list(self._active_events.items()):
                if old_seq < request_seq:
                    old_event.set()
            event = threading.Event()
            self._active_events[request_seq] = event
            return event

    def cancel_seq(self, request_seq: int) -> bool:
        with self._lock:
            cancelled = False
            for seq, event in list(self._active_events.items()):
                if seq <= request_seq:
                    event.set()
                    cancelled = True
            return cancelled

    def is_cancelled(self, request_seq: int, event: threading.Event) -> bool:
        if event.is_set():
            return True
        with self._lock:
            return request_seq < self._latest_seq

    def finish_request(self, request_seq: int, event: threading.Event) -> None:
        with self._lock:
            if self._active_events.get(request_seq) is event:
                self._active_events.pop(request_seq, None)

    def cancel_all(self) -> None:
        with self._lock:
            for event in self._active_events.values():
                event.set()
            self._active_events.clear()


def _resolve_ws_coverage(
    frame: Any,
    request: _InstantFrameWsRequest,
    selected_index: int,
) -> tuple[list[tuple[int, int, int, int]], Any | None]:
    """Resolve active pixel ROI boxes and optional brush mask for ``coverage_mode``."""
    import numpy as np

    h, w = int(frame.shape[0]), int(frame.shape[1])
    if request.coverage_mode == "full_frame":
        return [(0, 0, w, h)], None

    if request.coverage_mode == "manual_brush":
        if request.manual_strokes:
            from nirmal.scanner.grouping import rasterize_brush_strokes_mask

            stroke_dicts = [stroke.model_dump(mode="python") for stroke in request.manual_strokes]
            mask = rasterize_brush_strokes_mask(stroke_dicts, w, h, frame_index=selected_index)
            if not bool(np.any(mask)):
                # Allow single-frame brush strokes drawn on a still/scrub frame to apply cleanly.
                mask = rasterize_brush_strokes_mask(stroke_dicts, w, h, frame_index=None)
            ys, xs = np.nonzero(mask)
            if ys.size > 0:
                box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                return [box], mask
        if request.roi_box is not None:
            return [_roi_box_to_pixels(request.roi_box, w, h)], None
        return [], None

    # coverage_mode == "auto_spans"
    if request.roi_box is not None:
        return [_roi_box_to_pixels(request.roi_box, w, h)], None
    if request.render_mode == "deblur":
        return _detect_preview_blur_boxes(frame, roi_box=None), None
    boxes = _detect_preview_demosaic_boxes(frame, roi_box=None)
    if not boxes and request.render_mode in {"multi", "demosaic", "demosaic_and_upscale"}:
        boxes = _detect_preview_blur_boxes(frame, roi_box=None)
    return boxes, None


def _composite_ws_roi_with_feather(
    source_rgb: Any,
    restored_crop: Any,
    crop_rect: Any,
    active_boxes: list[tuple[int, int, int, int]],
    *,
    brush_mask: Any | None = None,
    use_cuda: bool = False,
) -> Any:
    """Blend ``restored_crop`` into ``source_rgb`` via 2D raised-cosine feathering from ``restore/roi.py``."""
    import numpy as np
    from nirmal.restore.roi import (
        _polygon_feather_alpha,
        build_feather_mask,
        composite_crop_into_frame,
    )
    from nirmal.restore.types import CropRect

    h, w = int(source_rgb.shape[0]), int(source_rgb.shape[1])
    crop_rects = tuple(CropRect(x0, y0, x1, y1) for (x0, y0, x1, y1) in active_boxes)
    if brush_mask is not None:
        local_brush = brush_mask[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1]
        brush_alpha = _polygon_feather_alpha(np, local_brush, feather_px=12)[..., None]
        rect_alpha = build_feather_mask(
            crop_rect,
            crop_rects,
            frame_width=w,
            frame_height=h,
            feather_px=16,
            mode="raised_cosine",
        )
        alpha = np.minimum(brush_alpha, rect_alpha).astype(np.float32)
        return composite_crop_into_frame(source_rgb, restored_crop, crop_rect, alpha)

    if use_cuda:
        try:
            import torch
            from nirmal.restore.roi import build_feather_mask_torch, composite_crop_into_frame_torch

            if torch.cuda.is_available():
                src_t = (
                    torch.from_numpy(np.ascontiguousarray(source_rgb))
                    .to(device="cuda", dtype=torch.float32)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    / 255.0
                )
                crop_t = (
                    torch.from_numpy(np.ascontiguousarray(restored_crop))
                    .to(device="cuda", dtype=torch.float32)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    / 255.0
                )
                alpha_t = build_feather_mask_torch(
                    crop_rect,
                    crop_rects,
                    frame_width=w,
                    frame_height=h,
                    feather_px=16,
                    mode="raised_cosine",
                    device=src_t.device,
                    dtype=src_t.dtype,
                )
                blended_t = composite_crop_into_frame_torch(src_t, crop_t, crop_rect, alpha_t)
                blended_np = (
                    (blended_t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0)
                    .round()
                    .to(dtype=torch.uint8)
                    .cpu()
                    .numpy()
                )
                return np.ascontiguousarray(blended_np, dtype=np.uint8)
        except Exception:
            pass

    alpha = build_feather_mask(
        crop_rect,
        crop_rects,
        frame_width=w,
        frame_height=h,
        feather_px=16,
        mode="raised_cosine",
    )
    return composite_crop_into_frame(source_rgb, restored_crop, crop_rect, alpha)


def _select_centered_triplet(window_frames: list[Any], center_pos: int) -> list[Any]:
    if not window_frames:
        raise RuntimeError("Empty temporal window.")
    prev_f = window_frames[max(0, center_pos - 1)]
    curr_f = window_frames[center_pos]
    next_f = window_frames[min(len(window_frames) - 1, center_pos + 1)]
    return [prev_f, curr_f, next_f]


def _run_native_ws_specialist_pass(
    *,
    tier: Literal[1, 2],
    center_frame: Any,
    window_frames: list[Any],
    center_pos: int,
    selected_index: int,
    request: _InstantFrameWsRequest,
    manifest_path: str | Path | None,
    cancel_event: threading.Event,
    cancel_check: Callable[[], None],
    use_cuda: bool,
) -> tuple[Any, int]:
    """Execute Tier 1 (fast interactive) or Tier 2 (full spatio-temporal) at native 1:1 resolution."""
    import numpy as np
    from nirmal.restore.roi import compute_window_crop_rect
    from nirmal.restore.types import CropRect

    cancel_check()
    temporal_used = 1 if tier == 1 else len(window_frames)
    mode = request.render_mode.strip().lower()
    if mode == "original":
        return center_frame, temporal_used

    needs_demosaic = mode in {"demosaic", "demosaic_and_upscale", "multi"}
    needs_deblur = mode == "deblur" or (mode == "multi" and request.blur_backend != "off")
    face_cfg = request.face_identity
    needs_face = mode == "face" or bool(face_cfg and face_cfg.face_enhancement_enabled)
    needs_upscale = mode in {"upscale", "demosaic_and_upscale"} or (
        mode == "multi" and request.scale_factor is not None
    )

    if (
        needs_demosaic
        and tier == 2
        and request.restoration_model_id == "kiyo-ltx-v1.2"
        and not request.non_commercial_accepted
        and not _persisted_non_commercial_acceptance(manifest_path)
    ):
        raise _PreviewFault(
            409,
            "non_commercial_acceptance_required",
            "Accept the LTX non-commercial license before using kiyo-ltx-v1.2 preview.",
        )

    # Never pre-downscale native frames prior to coverage/mosaic/blur detection.
    active_boxes, brush_mask = _resolve_ws_coverage(center_frame, request, selected_index)
    cancel_check()
    h, w = int(center_frame.shape[0]), int(center_frame.shape[1])
    rendered = center_frame.copy()

    def apply_crop_or_full(
        frames_batch: list[Any],
        restore_fn: Callable[[list[Any]], Any],
        *,
        align_multiple: int,
    ) -> Any:
        cancel_check()
        if request.coverage_mode == "full_frame" or not active_boxes:
            if request.coverage_mode != "full_frame" and not active_boxes:
                return frames_batch[len(frames_batch) // 2].copy()
            return restore_fn(frames_batch)
        crop_rects = tuple(CropRect(x0, y0, x1, y1) for (x0, y0, x1, y1) in active_boxes)
        crop_rect = compute_window_crop_rect(
            [(crop_rects, ())],
            w,
            h,
            margin_px=48,
            align_multiple=align_multiple,
        )
        # Preserve native 1:1 crop pixels (never pre-downscaled prior to inference).
        cropped_batch = [
            np.ascontiguousarray(f[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1], dtype=np.uint8)
            for f in frames_batch
        ]
        cancel_check()
        restored_crop = restore_fn(cropped_batch)
        cancel_check()
        return _composite_ws_roi_with_feather(
            frames_batch[len(frames_batch) // 2],
            restored_crop,
            crop_rect,
            active_boxes,
            brush_mask=brush_mask,
            use_cuda=use_cuda,
        )

    if needs_demosaic:
        cancel_check()
        if tier == 1:
            # Tier 1 fast interactive pass uses fast single/3-frame specialist.
            triplet = _select_centered_triplet(window_frames, center_pos)
            temporal_used = 1 if len(window_frames) == 1 else min(3, len(window_frames))
            with _CACHE.lock:
                rendered = apply_crop_or_full(
                    triplet,
                    lambda batch: _demosaic(
                        batch,
                        root=_restoration_root(),
                        strength=request.restoration_strength,
                    ),
                    align_multiple=8,
                )
        else:
            # Tier 2 full spatio-temporal pass uses full 9..17 native window.
            if request.restoration_model_id == "kiyo-ltx-v1.2" and len(window_frames) >= 3:
                temporal_stack = window_frames
                temporal_used = len(temporal_stack)
                rendered = apply_crop_or_full(
                    temporal_stack,
                    lambda batch: _demosaic_ltx(
                        batch,
                        manifest_path=manifest_path,
                        strength=request.restoration_strength,
                        cancel_event=cancel_event,
                    ),
                    align_multiple=32,
                )
            else:
                triplet = _select_centered_triplet(window_frames, center_pos)
                temporal_used = len(window_frames)
                with _CACHE.lock:
                    rendered = apply_crop_or_full(
                        triplet,
                        lambda batch: _demosaic(
                            batch,
                            root=_restoration_root(),
                            strength=request.restoration_strength,
                        ),
                        align_multiple=8,
                    )

    if needs_deblur and (mode == "deblur" or tier == 2 or not needs_demosaic):
        cancel_check()
        blur_backend = (
            request.blur_backend
            if request.blur_backend in {"auto", "restormer_defocus", "restormer_motion"}
            else "auto"
        )
        if request.coverage_mode == "full_frame":
            deblur_roi: list[float] | None = [0.0, 0.0, 1.0, 1.0]
        elif active_boxes:
            x0 = min(b[0] for b in active_boxes)
            y0 = min(b[1] for b in active_boxes)
            x1 = max(b[2] for b in active_boxes)
            y1 = max(b[3] for b in active_boxes)
            deblur_roi = [x0 / w, y0 / h, max(1.0 / w, (x1 - x0) / w), max(1.0 / h, (y1 - y0) / h)]
        else:
            deblur_roi = request.roi_box
        with _CACHE.lock:
            deblurred, _tag = _deblur_frame(
                rendered,
                backend=blur_backend,  # type: ignore[arg-type]
                roi_box=deblur_roi,
            )
        if active_boxes and request.coverage_mode != "full_frame":
            crop_rects = tuple(CropRect(x0, y0, x1, y1) for (x0, y0, x1, y1) in active_boxes)
            crop_rect = compute_window_crop_rect([(crop_rects, ())], w, h, margin_px=32, align_multiple=8)
            rendered = _composite_ws_roi_with_feather(
                rendered,
                deblurred[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1],
                crop_rect,
                active_boxes,
                brush_mask=brush_mask,
                use_cuda=use_cuda,
            )
        else:
            rendered = deblurred

    if needs_face and (tier == 2 or mode == "face"):
        cancel_check()
        face_backend = face_cfg.face_backend if face_cfg is not None else "auto"
        face_roi = None if request.coverage_mode == "full_frame" else request.roi_box
        with _CACHE.lock:
            rendered, _face_tag = _restore_faces_frame(
                rendered,
                backend=face_backend,  # type: ignore[arg-type]
                roi_box=face_roi,
            )

    if needs_upscale and (tier == 2 or mode == "upscale"):
        cancel_check()
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is not installed in this runtime.") from exc
        av = _require_av()
        with _CACHE.lock:
            selected_upscale = _selected_upscale_model(request.upscale_model_id or "auto")
            rendered = _upscale(rendered, selected_upscale, av, np, torch)
            if request.scale_factor in {1.5, 2.0}:
                rendered = _resize_lanczos(
                    rendered,
                    round(w * float(request.scale_factor)),
                    round(h * float(request.scale_factor)),
                    av,
                    np,
                )

    cancel_check()
    return rendered, temporal_used


def _build_ws_header(
    *,
    packet_type: Literal["preview.frame", "preview.cancelled", "preview.error"],
    request_seq: int,
    tier: Literal[1, 2] | None,
    frame_index: int,
    width: int,
    height: int,
    mime_type: Literal["image/webp", "image/png", "application/octet-stream"],
    elapsed_ms: float,
    gpu_rung: str | None,
    temporal_window_used: int,
    cancelled: bool,
    asset_url: str | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    header: dict[str, Any] = {
        "type": packet_type,
        "request_seq": int(request_seq),
        "tier": tier,
        "frame_index": max(0, int(frame_index)),
        "width": max(0, int(width)),
        "height": max(0, int(height)),
        "mime_type": mime_type,
        "elapsed_ms": round(max(0.0, float(elapsed_ms)), 3),
        "gpu_rung": gpu_rung,
        "temporal_window_used": max(0, int(temporal_window_used)),
        "cancelled": bool(cancelled),
    }
    if asset_url is not None:
        header["asset_url"] = asset_url
    if error is not None:
        header["error"] = error
    return header


def _resolve_expected_ws_token(websocket: WebSocket, explicit_token: str | None) -> str | None:
    if explicit_token:
        return explicit_token
    app = getattr(websocket, "app", None)
    if app is not None:
        for mw in getattr(app, "user_middleware", ()):
            for attr in ("kwargs", "options"):
                mapping = getattr(mw, attr, None)
                if isinstance(mapping, dict) and isinstance(mapping.get("session_token"), str):
                    return mapping["session_token"]
        layer = getattr(app, "middleware_stack", None)
        for _ in range(12):
            if layer is None:
                break
            token_bytes = getattr(layer, "_token", None)
            if isinstance(token_bytes, (bytes, bytearray)):
                return token_bytes.decode("utf-8", errors="strict")
            layer = getattr(layer, "app", None)
    return None


def _extract_ws_upgrade_token(websocket: WebSocket) -> str | None:
    auth_header = websocket.headers.get("authorization")
    if isinstance(auth_header, str) and auth_header.startswith("Bearer "):
        return auth_header[7:]
    nirmal_header = websocket.headers.get("x-nirmal-token")
    if isinstance(nirmal_header, str) and nirmal_header:
        return nirmal_header
    query_token = websocket.query_params.get("token")
    if isinstance(query_token, str) and query_token:
        return query_token
    return None


def _token_matches(presented: str | None, expected: str | None) -> bool:
    if not presented or not expected:
        return False
    try:
        return secrets.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))
    except UnicodeEncodeError:
        return False


def create_preview_router(
    *,
    manifest_path: str | Path | None = None,
    session_token: str | None = None,
) -> APIRouter:
    root_router = APIRouter(tags=["preview"])
    router = APIRouter(prefix="/api/v1/preview", tags=["preview"])
    v2_router = APIRouter(prefix="/api/v2/preview", tags=["preview"])

    @router.post("/probe")
    async def probe(body: _ProbeBody) -> Any:
        try:
            path = _local_video_path(body.path)
            return await _run_preview(_media_metadata, path)
        except _PreviewFault as exc:
            return _fault_response(exc)
        except Exception as exc:
            return _fault_response(_PreviewFault(400, "invalid_video", f"The file could not be probed ({type(exc).__name__})."))

    @router.post("/sample-artifacts")
    async def sample_artifacts(body: _ArtifactSampleBody) -> Any:
        try:
            path = _local_video_path(body.resolved_path)
            from nirmal.scanner.artifact_sampler import sample_video_artifacts

            return await asyncio.to_thread(
                sample_video_artifacts,
                path,
                num_samples=min(24, max(1, body.num_samples)),
                seed=body.seed,
            )
        except _PreviewFault as exc:
            return _fault_response(exc)
        except RuntimeError as exc:
            if " is required " in str(exc):
                return _fault_response(
                    _PreviewFault(503, "media_runtime_unavailable", str(exc))
                )
            return _fault_response(
                _PreviewFault(400, "artifact_sample_failed", f"The source could not be sampled ({type(exc).__name__}).")
            )
        except Exception as exc:
            return _fault_response(
                _PreviewFault(400, "artifact_sample_failed", f"The source could not be sampled ({type(exc).__name__}).")
            )

    @router.post("/identify-artifact")
    async def identify_artifact(body: _IdentifyArtifactBody) -> Any:
        try:
            path = _local_video_path(body.resolved_path)
            from nirmal.scanner.artifact_sampler import identify_artifact_at_point

            return await asyncio.to_thread(
                identify_artifact_at_point,
                path,
                frame_index=body.frame_index,
                x_norm=body.x_norm,
                y_norm=body.y_norm,
            )
        except _PreviewFault as exc:
            return _fault_response(exc)
        except RuntimeError as exc:
            if " is required " in str(exc):
                return _fault_response(
                    _PreviewFault(503, "media_runtime_unavailable", str(exc))
                )
            return _fault_response(
                _PreviewFault(400, "artifact_identify_failed", f"The source could not be identified ({type(exc).__name__}).")
            )
        except Exception as exc:
            return _fault_response(
                _PreviewFault(400, "artifact_identify_failed", f"The source could not be identified ({type(exc).__name__}).")
            )

    @router.post("/media-ticket")
    async def media_ticket(body: _MediaTicketBody) -> Any:
        try:
            path = _local_video_path(body.path)
            entry = await _run_preview(_issue_media_ticket, path, body.retry)
            return {
                "ticket": entry.ticket,
                "stream_path": f"/api/v1/preview/stream/{entry.ticket}",
                "media_type": entry.media_type,
                "transcoded": entry.transcoded,
                "mode": entry.mode,
                "status": entry.status,
                "message": entry.message,
            }
        except _PreviewFault as exc:
            return _fault_response(exc)
        except Exception as exc:
            return _fault_response(
                _PreviewFault(400, "media_stream_failed", f"Could not prepare playable stream ({type(exc).__name__}).")
            )

    @router.api_route("/stream/{ticket}", methods=["GET", "HEAD"])
    def stream_media(ticket: str, request: Request) -> Response:
        entry = _MEDIA_TICKETS.resolve(ticket)
        if entry is None:
            return _fault_response(_PreviewFault(404, "media_ticket_not_found", "Unknown or expired media ticket."))
        if entry.status == "error":
            return _fault_response(_PreviewFault(503, "media_runtime_unavailable", entry.message or "Playable media is unavailable."))
        if entry.status == "preparing":
            return Response(status_code=202, headers={"Retry-After": "1"})
        proxy = _MEDIA_TICKETS._cached_proxy(entry.file_path) if entry.mode not in {"direct", "cached_proxy"} else None
        if proxy is not None:
            entry.file_path = proxy
            entry.mode = "cached_proxy"
        live = entry.mode in {"remux", "live_transcode"}
        if live:
            headers = {
                "Accept-Ranges": "none",
                "Cache-Control": "no-store",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Expose-Headers": "Accept-Ranges",
            }
            if request.method.upper() == "HEAD":
                return Response(status_code=200, headers=headers, media_type=entry.media_type)
            return StreamingResponse(
                _iter_live_ffmpeg(entry),
                status_code=200,
                headers=headers,
                media_type=entry.media_type,
            )
        file_size = entry.file_path.stat().st_size
        range_header = request.headers.get("range")
        byte_range = _parse_byte_range(range_header, file_size)
        base_headers = {
            "Accept-Ranges": "bytes",
            "Cache-Control": "private, max-age=3600",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Expose-Headers": "Accept-Ranges, Content-Range, Content-Length",
        }
        if byte_range == (-1, -1):
            return Response(
                status_code=416,
                headers={**base_headers, "Content-Range": f"bytes */{file_size}"},
            )
        if byte_range is not None:
            start, end = byte_range
            length = end - start + 1
            headers = {
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(length),
            }
            if request.method.upper() == "HEAD":
                return Response(status_code=206, headers=headers, media_type=entry.media_type)
            return StreamingResponse(
                _iter_file_range(entry.file_path, start, end),
                status_code=206,
                headers=headers,
                media_type=entry.media_type,
            )
        headers = {**base_headers, "Content-Length": str(file_size)}
        if request.method.upper() == "HEAD":
            return Response(status_code=200, headers=headers, media_type=entry.media_type)
        return StreamingResponse(
            _iter_file_range(entry.file_path, 0, max(0, file_size - 1)),
            status_code=200,
            headers=headers,
            media_type=entry.media_type,
        )

    @router.post("/frame")
    async def frame(body: _FrameBody) -> Any:
        request_event: threading.Event | None = None
        try:
            request_event = _CANCELLATIONS.begin(body.request_id) if body.request_id is not None else None
            path = _local_video_path(body.path)
            return await _run_preview(_render_frame_request, body, path, manifest_path, request_event)
        except _PreviewFault as exc:
            if body.request_id is not None and request_event is not None:
                _CANCELLATIONS.end(body.request_id, request_event)
            return _fault_response(exc)
        except Exception as exc:
            if body.request_id is not None and request_event is not None:
                _CANCELLATIONS.end(body.request_id, request_event)
            return _fault_response(_PreviewFault(500, "preview_failed", f"Preview processing failed ({type(exc).__name__})."))

    @router.post("/cancel")
    def cancel(body: _CancelBody) -> dict[str, bool]:
        return {"cancelled": _CANCELLATIONS.cancel(body.request_id)}

    @router.post("/unload")
    def unload() -> dict[str, Any]:
        _WARM_SESSION.unload()
        count, cuda_cache_cleared = _CACHE.unload()
        return {"unloaded_models": count, "cuda_cache_cleared": cuda_cache_cleared}

    @v2_router.websocket("/ws")
    async def instant_frame_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        expected_token = _resolve_expected_ws_token(websocket, session_token)
        if not expected_token:
            await websocket.close(code=1008)
            return

        ws_session_id = str(uuid.uuid4())
        upgrade_token = _extract_ws_upgrade_token(websocket)
        if upgrade_token is not None:
            if not _token_matches(upgrade_token, expected_token):
                await websocket.close(code=1008)
                return
        else:
            try:
                auth_frame = await asyncio.wait_for(
                    websocket.receive_json(),
                    timeout=WS_PREVIEW_AUTH_TIMEOUT_SECONDS,
                )
            except (TimeoutError, KeyError, TypeError, ValueError, RuntimeError, WebSocketDisconnect):
                await websocket.close(code=1008)
                return
            if (
                not isinstance(auth_frame, dict)
                or auth_frame.get("type") != "auth"
                or auth_frame.get("protocol_version") not in (None, 2)
                or not isinstance(auth_frame.get("token"), str)
                or not _token_matches(auth_frame["token"], expected_token)
            ):
                await websocket.close(code=1008)
                return
            await websocket.send_json({"type": "auth.ok", "session_id": ws_session_id})

        session = _WsPreviewSessionState()
        send_lock = asyncio.Lock()
        active_tasks: set[asyncio.Task[None]] = set()
        closed = False

        async def send_binary_safe(packet: bytes) -> bool:
            if closed:
                return False
            async with send_lock:
                if closed:
                    return False
                try:
                    await websocket.send_bytes(packet)
                    return True
                except (RuntimeError, WebSocketDisconnect):
                    return False

        async def send_cancelled(
            request_seq: int,
            *,
            tier: Literal[1, 2] | None,
            frame_index: int,
            elapsed_ms: float,
            gpu_rung: str | None,
        ) -> None:
            header = _build_ws_header(
                packet_type="preview.cancelled",
                request_seq=request_seq,
                tier=tier,
                frame_index=frame_index,
                width=0,
                height=0,
                mime_type="application/octet-stream",
                elapsed_ms=elapsed_ms,
                gpu_rung=gpu_rung,
                temporal_window_used=0,
                cancelled=True,
            )
            await send_binary_safe(encode_instant_frame_packet(header, b""))

        async def send_error(
            request_seq: int,
            *,
            tier: Literal[1, 2] | None,
            frame_index: int,
            elapsed_ms: float,
            gpu_rung: str | None,
            code: str,
            message: str,
            retryable: bool = False,
            details: dict[str, Any] | None = None,
        ) -> None:
            header = _build_ws_header(
                packet_type="preview.error",
                request_seq=request_seq,
                tier=tier,
                frame_index=frame_index,
                width=0,
                height=0,
                mime_type="application/octet-stream",
                elapsed_ms=elapsed_ms,
                gpu_rung=gpu_rung,
                temporal_window_used=0,
                cancelled=False,
                error={
                    "code": code,
                    "message": message,
                    "retryable": retryable,
                    "details": details or {},
                },
            )
            await send_binary_safe(encode_instant_frame_packet(header, b""))

        async def run_request(req: _InstantFrameWsRequest, cancel_event: threading.Event) -> None:
            started = time.perf_counter()
            gpu_rung = _WARM_SESSION.gpu_rung()
            use_cuda = _WARM_SESSION.cuda_available()
            resolved_index = req.frame_index or 0
            current_tier: Literal[1, 2] | None = None

            def check_cancelled(tier_hint: Literal[1, 2] | None = None) -> None:
                if session.is_cancelled(req.request_seq, cancel_event):
                    raise _InstantFrameCancelled(tier_hint if tier_hint is not None else current_tier)

            try:
                check_cancelled(None)
                path = _local_video_path(req.path)
                effective_kind: Literal["video", "image"] = (
                    "image" if (req.media_kind == "image" or is_still_image_path(path)) else "video"
                )
                want_tier1 = 1 in req.tiers
                want_tier2 = 2 in req.tiers

                if want_tier1:
                    current_tier = 1
                    t1_start = time.perf_counter()

                    def compute_tier1() -> tuple[bytes, Literal["image/webp", "image/png"], int, int, int, int]:
                        check_cancelled(1)
                        t1_win = 1 if effective_kind == "image" else min(3, req.temporal_window_frames)
                        center_rgb, win_frames, center_pos, sel_idx, _ts, _indices, _hit = (
                            _WARM_SESSION.ring_buffer.decode_window(
                                path,
                                media_kind=effective_kind,
                                frame_index=req.frame_index,
                                timestamp_seconds=req.timestamp_seconds,
                                temporal_window_frames=t1_win,
                                cancel_check=lambda: check_cancelled(1),
                            )
                        )
                        check_cancelled(1)
                        out_rgb, temp_used = _run_native_ws_specialist_pass(
                            tier=1,
                            center_frame=center_rgb,
                            window_frames=win_frames,
                            center_pos=center_pos,
                            selected_index=sel_idx,
                            request=req,
                            manifest_path=manifest_path,
                            cancel_event=cancel_event,
                            cancel_check=lambda: check_cancelled(1),
                            use_cuda=use_cuda,
                        )
                        check_cancelled(1)
                        img_bytes, mime = _encode_instant_frame_image(out_rgb, prefer_webp=True, lossless=False)
                        check_cancelled(1)
                        oh, ow = int(out_rgb.shape[0]), int(out_rgb.shape[1])
                        return img_bytes, mime, sel_idx, ow, oh, temp_used

                    img_bytes, mime, sel_idx, ow, oh, temp_used = await _run_preview(compute_tier1)
                    resolved_index = sel_idx
                    check_cancelled(1)
                    t1_header = _build_ws_header(
                        packet_type="preview.frame",
                        request_seq=req.request_seq,
                        tier=1,
                        frame_index=sel_idx,
                        width=ow,
                        height=oh,
                        mime_type=mime,
                        elapsed_ms=(time.perf_counter() - t1_start) * 1000.0,
                        gpu_rung=gpu_rung,
                        temporal_window_used=temp_used,
                        cancelled=False,
                    )
                    if not await send_binary_safe(encode_instant_frame_packet(t1_header, img_bytes)):
                        return

                if want_tier2:
                    current_tier = 2
                    t2_start = time.perf_counter()
                    check_cancelled(2)

                    def compute_tier2() -> tuple[bytes, Literal["image/webp", "image/png"], int, int, int, int]:
                        check_cancelled(2)
                        t2_win = 1 if effective_kind == "image" else req.temporal_window_frames
                        center_rgb, win_frames, center_pos, sel_idx, _ts, _indices, _hit = (
                            _WARM_SESSION.ring_buffer.decode_window(
                                path,
                                media_kind=effective_kind,
                                frame_index=req.frame_index,
                                timestamp_seconds=req.timestamp_seconds,
                                temporal_window_frames=t2_win,
                                cancel_check=lambda: check_cancelled(2),
                            )
                        )
                        check_cancelled(2)
                        out_rgb, temp_used = _run_native_ws_specialist_pass(
                            tier=2,
                            center_frame=center_rgb,
                            window_frames=win_frames,
                            center_pos=center_pos,
                            selected_index=sel_idx,
                            request=req,
                            manifest_path=manifest_path,
                            cancel_event=cancel_event,
                            cancel_check=lambda: check_cancelled(2),
                            use_cuda=use_cuda,
                        )
                        check_cancelled(2)
                        img_bytes, mime = _encode_instant_frame_image(out_rgb, prefer_webp=True, lossless=True)
                        check_cancelled(2)
                        oh, ow = int(out_rgb.shape[0]), int(out_rgb.shape[1])
                        return img_bytes, mime, sel_idx, ow, oh, temp_used

                    img_bytes, mime, sel_idx, ow, oh, temp_used = await _run_preview(compute_tier2)
                    resolved_index = sel_idx
                    check_cancelled(2)
                    t2_header = _build_ws_header(
                        packet_type="preview.frame",
                        request_seq=req.request_seq,
                        tier=2,
                        frame_index=sel_idx,
                        width=ow,
                        height=oh,
                        mime_type=mime,
                        elapsed_ms=(time.perf_counter() - t2_start) * 1000.0,
                        gpu_rung=gpu_rung,
                        temporal_window_used=temp_used,
                        cancelled=False,
                    )
                    await send_binary_safe(encode_instant_frame_packet(t2_header, img_bytes))
            except _InstantFrameCancelled as exc:
                await send_cancelled(
                    req.request_seq,
                    tier=exc.tier,
                    frame_index=resolved_index,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    gpu_rung=gpu_rung,
                )
            except _PreviewFault as exc:
                await send_error(
                    req.request_seq,
                    tier=current_tier,
                    frame_index=resolved_index,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    gpu_rung=gpu_rung,
                    code=exc.code,
                    message=exc.message,
                    retryable=(exc.status == 503),
                )
            except Exception as exc:
                msg = _safe_render_error(exc)
                err_code = (
                    "non_commercial_acceptance_required"
                    if msg.startswith("non_commercial_acceptance_required:")
                    else "model_weights_missing"
                    if "weight" in msg.casefold()
                    else "preview_failed"
                )
                await send_error(
                    req.request_seq,
                    tier=current_tier,
                    frame_index=resolved_index,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    gpu_rung=gpu_rung,
                    code=err_code,
                    message=msg,
                    retryable=False,
                )
            finally:
                session.finish_request(req.request_seq, cancel_event)

        try:
            while True:
                try:
                    incoming = await websocket.receive_json()
                except WebSocketDisconnect:
                    break
                except (KeyError, TypeError, ValueError):
                    await websocket.close(code=1008)
                    break
                except RuntimeError:
                    break
                if not isinstance(incoming, dict):
                    await websocket.close(code=1008)
                    break
                msg_type = incoming.get("type")
                if msg_type == "auth":
                    if not _token_matches(
                        incoming.get("token") if isinstance(incoming.get("token"), str) else None,
                        expected_token,
                    ):
                        await websocket.close(code=1008)
                        break
                    await websocket.send_json({"type": "auth.ok", "session_id": ws_session_id})
                    continue
                if msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
                    continue
                if msg_type == "preview.cancel":
                    raw_seq = incoming.get("request_seq")
                    if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 1:
                        session.cancel_seq(raw_seq)
                    continue
                if msg_type != "preview.request":
                    await send_error(
                        max(1, session.latest_seq),
                        tier=None,
                        frame_index=0,
                        elapsed_ms=0.0,
                        gpu_rung=_WARM_SESSION.gpu_rung(),
                        code="unsupported_message",
                        message="Unsupported preview WebSocket message type.",
                        retryable=False,
                    )
                    continue
                try:
                    req = _InstantFrameWsRequest.model_validate(incoming)
                except ValidationError as exc:
                    raw_seq = incoming.get("request_seq")
                    seq_val = raw_seq if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 1 else 1
                    first_err = exc.errors()[0]["msg"] if exc.errors() else "Invalid preview.request payload."
                    await send_error(
                        seq_val,
                        tier=None,
                        frame_index=0,
                        elapsed_ms=0.0,
                        gpu_rung=_WARM_SESSION.gpu_rung(),
                        code="validation_error",
                        message=str(first_err).removeprefix("Value error, "),
                        retryable=False,
                    )
                    continue

                cancel_event = session.register_request(req.request_seq)
                if cancel_event is None:
                    await send_cancelled(
                        req.request_seq,
                        tier=None,
                        frame_index=req.frame_index or 0,
                        elapsed_ms=0.0,
                        gpu_rung=_WARM_SESSION.gpu_rung(),
                    )
                    continue

                task = asyncio.create_task(run_request(req, cancel_event))
                active_tasks.add(task)
                task.add_done_callback(active_tasks.discard)
        finally:
            closed = True
            session.cancel_all()
            pending = [t for t in active_tasks if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            try:
                await websocket.close()
            except (RuntimeError, WebSocketDisconnect):
                pass

    root_router.include_router(router)
    root_router.include_router(v2_router)
    return root_router


__all__ = [
    "DEFAULT_TEMPORAL_WINDOW_FRAMES",
    "MAX_TEMPORAL_WINDOW_FRAMES",
    "SUPPORTED_STILL_IMAGE_EXTENSIONS",
    "create_preview_router",
    "decode_instant_frame_packet",
    "encode_instant_frame_packet",
    "is_still_image_path",
]
