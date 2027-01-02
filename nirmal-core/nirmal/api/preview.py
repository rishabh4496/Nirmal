"""Authenticated local video probing and on-demand single-frame previews."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import gc
import hashlib
import importlib
import io
import inspect
import json
import logging
import math
import mimetypes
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
import textwrap
import uuid
import zlib
from collections import deque
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Literal
from urllib.parse import unquote

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nirmal.core.gpu_preflight import probe_gpu_preflight
from nirmal.core.media_tools import resolve_media_tool
from nirmal.core.models_v2 import ConvertSettings
from nirmal.core.paths import resolve_temp_root

from .model_hub import DEFAULT_MODELS_ROOT, MANIFEST_NAME, LocalModelManifest, LocalRuntime


logger = logging.getLogger(__name__)

SUPPORTED_STILL_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".3gp", ".avi", ".flv", ".m2ts", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".mts", ".ts", ".webm", ".wmv"}
)
STAGE_UPLOAD_MAX_BYTES = 512 * 1024 * 1024
MAX_STAGED_UPLOAD_BYTES = STAGE_UPLOAD_MAX_BYTES
MAX_STAGED_UPLOAD_FILES = 24
MAX_STAGED_UPLOAD_CACHE_BYTES = 2 * 1024 * 1024 * 1024
REFERENCE_FACE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
REFERENCE_FACE_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_TEMPORAL_WINDOW_FRAMES = 9
MAX_TEMPORAL_WINDOW_FRAMES = 17
WS_PREVIEW_AUTH_TIMEOUT_SECONDS = 3.0


class _PreviewFault(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        self.status = status
        self.code = code
        self.message = message


class StageUploadTooLarge(Exception):
    """Raised by the security middleware when a streamed stage upload exceeds its cap."""


class _PreviewBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    path: str = Field(min_length=1, max_length=32768)


class _ProbeBody(_PreviewBody):
    pass


class _MediaTicketBody(_PreviewBody):
    retry: bool = False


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
    sensitivity: Literal["low", "normal", "balanced", "high", "aggressive"] = "balanced"
    restore_general_enabled: bool = True
    performance_mode: Literal["turbo_trt", "balanced", "cinema"] = "balanced"
    demosaic_enabled: bool | None = None
    non_commercial_accepted: bool = False
    blur_rescue_enabled: bool = False
    blur_backend: Literal["auto", "restormer_defocus", "restormer_motion"] = "auto"
    face_enhancement_enabled: bool = False
    face_backend: Literal["auto", "codeformer", "gfpgan"] = "auto"
    face_fidelity: float = Field(default=0.7, ge=0.0, le=1.0)
    subtitle_preview_enabled: bool = False
    subtitle_checkpoint: str = "faster-whisper-small"
    subtitle_task: Literal["transcribe", "translate"] = "transcribe"
    roi_box: list[float] | None = None
    coverage_mode: Literal["auto_spans", "manual_brush", "full_frame"] | None = None
    manual_strokes: list[_ManualBrushStrokeBody] = Field(default_factory=list)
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


_AV_DISPOSITION_ATTACHED_PIC = 0x0400
_AV_DISPOSITION_DEFAULT = 0x0001
_STILL_VIDEO_CODECS = frozenset({"mjpeg", "png", "bmp", "webp", "gif", "tiff"})
_MAX_SANE_FPS = 240.0


def _select_primary_video_stream(container: Any) -> Any | None:
    """Select the primary motion video stream, skipping embedded cover art (attached_pic)."""
    videos = list(getattr(getattr(container, "streams", None), "video", ()) or ())
    if not videos:
        return None
    if len(videos) == 1:
        return videos[0]

    def _score(item: tuple[int, Any]) -> tuple[int, int, int, int, int]:
        pos, stream = item
        disp = int(getattr(stream, "disposition", 0) or 0)
        not_attached = 0 if (disp & _AV_DISPOSITION_ATTACHED_PIC) else 1
        ctx = getattr(stream, "codec_context", None)
        codec_name = str(getattr(ctx, "name", "") or "").lower()
        frames = int(getattr(stream, "frames", 0) or 0)
        not_still_cover = 0 if (codec_name in _STILL_VIDEO_CODECS and frames <= 1) else 1
        is_default = 1 if (disp & _AV_DISPOSITION_DEFAULT) else 0
        area = int(getattr(ctx, "width", 0) or getattr(stream, "width", 0) or 0) * int(
            getattr(ctx, "height", 0) or getattr(stream, "height", 0) or 0
        )
        return (not_attached, not_still_cover, is_default, frames > 1, area - pos)

    return max(enumerate(videos), key=_score)[1]


def _select_ffprobe_video_stream(streams: list[Any]) -> dict[str, Any] | None:
    videos = [item for item in streams if isinstance(item, dict) and item.get("codec_type") == "video"]
    if not videos:
        return None
    if len(videos) == 1:
        return videos[0]

    def _score(item: tuple[int, dict[str, Any]]) -> tuple[int, int, int, int]:
        pos, stream = item
        disp = stream.get("disposition") if isinstance(stream.get("disposition"), dict) else {}
        not_attached = 0 if int(disp.get("attached_pic") or 0) == 1 else 1
        codec = str(stream.get("codec_name") or "").lower()
        raw_frames = stream.get("nb_frames")
        try:
            frames = int(raw_frames) if raw_frames not in (None, "N/A", "") else 0
        except (TypeError, ValueError):
            frames = 0
        not_still_cover = 0 if (codec in _STILL_VIDEO_CODECS and frames <= 1) else 1
        is_default = 1 if int(disp.get("default") or 0) == 1 else 0
        return (not_attached, not_still_cover, is_default, -pos)

    return max(enumerate(videos), key=_score)[1]


def _rate(stream: Any) -> float | None:
    for candidate in (
        getattr(stream, "average_rate", None),
        getattr(stream, "guessed_rate", None),
    ):
        if candidate is not None and getattr(candidate, "denominator", 0):
            fps = int(candidate.numerator) / int(candidate.denominator)
            if 0.0 < fps <= _MAX_SANE_FPS:
                return fps
    base = getattr(stream, "base_rate", None)
    if base is not None and getattr(base, "denominator", 0):
        fps = int(base.numerator) / int(base.denominator)
        if 0.0 < fps <= _MAX_SANE_FPS:
            return fps
    frames = getattr(stream, "frames", None)
    duration = getattr(stream, "duration", None)
    time_base = getattr(stream, "time_base", None)
    if frames and frames > 0 and duration and duration > 0 and time_base is not None:
        sec = float(duration * time_base)
        if sec > 0.0:
            est = float(frames) / sec
            if 0.0 < est <= _MAX_SANE_FPS:
                return est
    if base is not None and getattr(base, "denominator", 0):
        fps = int(base.numerator) / int(base.denominator)
        if fps > 0.0:
            return fps
    return None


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
        video = _select_ffprobe_video_stream(streams)
        if not isinstance(video, dict):
            raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
        audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
        fmt = payload.get("format") if isinstance(payload.get("format"), dict) else {}
        r_rate = _fraction_rate(video.get("r_frame_rate"))
        avg_rate = _fraction_rate(video.get("avg_frame_rate"))
        sane_r = r_rate if (r_rate is not None and r_rate <= _MAX_SANE_FPS) else None
        fps = avg_rate or sane_r or r_rate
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
            stream = _select_primary_video_stream(source)
            if stream is None:
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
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
    try:
        return _metadata_from_pyav(path)
    except _PreviewFault:
        result = _metadata_from_ffprobe(path)
        if result is not None:
            return result
        raise


def _quick_media_metadata(path: Path) -> dict[str, Any]:
    if is_still_image_path(path):
        return _probe_still_image(path)
    try:
        return _metadata_from_pyav(path)
    except _PreviewFault:
        return _media_metadata(path)


def _stream_origin_seconds(stream: Any, container: Any | None = None, av_mod: Any | None = None) -> float:
    stream_start = getattr(stream, "start_time", None)
    stream_tb = getattr(stream, "time_base", None)
    if stream_start is not None and stream_tb is not None:
        return float(int(stream_start) * stream_tb)
    if container is not None and av_mod is not None:
        c_start = getattr(container, "start_time", None)
        c_tb = getattr(av_mod, "time_base", None)
        if c_start is not None and c_tb:
            return float(c_start) / float(c_tb)
    return 0.0


def _frame_seconds(
    frame: Any,
    stream: Any,
    *,
    origin_seconds: float | None = None,
) -> float | None:
    pts = getattr(frame, "pts", None)
    if pts is None:
        return None
    frame_tb = getattr(frame, "time_base", None) or getattr(stream, "time_base", None)
    if frame_tb is None:
        return None
    pts_sec = float(pts * frame_tb)
    if origin_seconds is not None:
        return pts_sec - origin_seconds
    stream_tb = getattr(stream, "time_base", None)
    stream_start = getattr(stream, "start_time", None)
    if stream_start is not None and stream_tb is not None:
        return pts_sec - float(int(stream_start) * stream_tb)
    return pts_sec


def _enable_mt_decode(stream: Any) -> None:
    ctx = getattr(stream, "codec_context", None)
    if ctx is not None:
        with contextlib.suppress(Exception):
            ctx.thread_type = "AUTO"
            ctx.thread_count = min(8, max(2, os.cpu_count() or 4))


def _seek_container_verified(
    container: Any,
    stream: Any,
    target_seconds: float,
    *,
    origin_seconds: float,
    av_mod: Any,
) -> bool:
    """Seek backward to ``target_seconds`` using signed stream timestamps, falling back to container timebase."""
    stream_tb = getattr(stream, "time_base", None)
    if stream_tb is not None:
        raw_offset = round((origin_seconds + target_seconds) / float(stream_tb))
        try:
            container.seek(raw_offset, stream=stream, backward=True, any_frame=False)
            return True
        except Exception:
            pass
    c_tb = getattr(av_mod, "time_base", None)
    if c_tb:
        c_offset = int(round((origin_seconds + target_seconds) * float(c_tb)))
        try:
            container.seek(max(0, c_offset), backward=True, any_frame=False)
            return True
        except Exception:
            pass
    return False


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
            stream = _select_primary_video_stream(container)
            if stream is None:
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
            _enable_mt_decode(stream)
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
            origin_seconds = _stream_origin_seconds(stream, container, av)

            def _scan_from_current() -> tuple[deque[Any], tuple[Any, float] | None, tuple[Any, float] | None]:
                recent_q: deque[Any] = deque(maxlen=4)
                before_f: tuple[Any, float] | None = None
                after_f: tuple[Any, float] | None = None
                decoded_iter = iter(container.decode(stream))
                for decoded in decoded_iter:
                    _CANCELLATIONS.check(request_id)
                    recent_q.append(decoded)
                    seconds = _frame_seconds(decoded, stream, origin_seconds=origin_seconds)
                    if seconds is None:
                        continue
                    if seconds < timestamp:
                        before_f = (decoded, seconds)
                        continue
                    after_f = (decoded, seconds)
                    try:
                        following = next(decoded_iter, None)
                    except Exception:
                        following = None
                    _CANCELLATIONS.check(request_id)
                    if following is not None:
                        recent_q.append(following)
                    break
                return recent_q, before_f, after_f

            recent: deque[Any] = deque(maxlen=4)
            before: tuple[Any, float] | None = None
            after: tuple[Any, float] | None = None
            if timestamp > 0:
                seeked = _seek_container_verified(
                    container, stream, timestamp, origin_seconds=origin_seconds, av_mod=av
                )
                if not seeked:
                    is_tiny_clip = duration is not None and duration <= 5.0
                    if frame_index != 0 and not (is_tiny_clip and timestamp <= 2.0):
                        with contextlib.suppress(Exception):
                            container.seek(0, backward=True, any_frame=False)
                recent, before, after = _scan_from_current()
                # Recover when container.seek() overshoots forward past target (e.g. MPEG-TS / unindexed streams).
                if before is None and (after is None or after[1] - timestamp > (2.0 / max(1.0, fps))):
                    for back_sec in (2.0, 8.0, 30.0, timestamp + 1.0):
                        backoff = max(0.0, timestamp - back_sec)
                        c_tb = getattr(av, "time_base", 1_000_000)
                        try:
                            if backoff <= 0.0:
                                container.seek(0, backward=True, any_frame=False)
                            else:
                                container.seek(
                                    max(0, int(round((origin_seconds + backoff) * float(c_tb)))),
                                    backward=True,
                                    any_frame=False,
                                )
                        except Exception:
                            continue
                        cand_recent, cand_before, cand_after = _scan_from_current()
                        if cand_before is not None or cand_after is not None:
                            recent, before, after = cand_recent, cand_before, cand_after
                            if cand_before is not None or backoff <= 0.0:
                                break
            else:
                recent, before, after = _scan_from_current()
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

    def clear(self) -> int:
        with self._lock:
            count = len(self._items)
            self._items.clear()
            self._bytes = 0
            return count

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


def _render_cache_key(
    body: _FrameBody,
    path: Path,
    *,
    manifest_path: str | Path | None = None,
    runtime: LocalRuntime | None = None,
) -> tuple[Any, ...]:
    payload = body.model_dump(mode="json", exclude={"request_id"})
    payload["path"] = str(path.resolve())
    normalized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    resolved_manifest = _model_hub_manifest_path(manifest_path)
    try:
        manifest_stat = resolved_manifest.stat() if resolved_manifest is not None else None
        manifest_fingerprint = (
            str(resolved_manifest.resolve()),
            int(manifest_stat.st_size),
            int(manifest_stat.st_mtime_ns),
        ) if manifest_stat is not None else None
    except OSError:
        manifest_fingerprint = (str(resolved_manifest), None, None) if resolved_manifest is not None else None

    active_runtime = runtime or _local_model_runtime(manifest_path)
    model_roots: list[Path] = []
    for getter_name in ("restoration_roots", "upscale_roots", "lora_roots"):
        getter = getattr(active_runtime, getter_name, None)
        if callable(getter):
            try:
                model_roots.extend(Path(item) for item in getter())
            except Exception:
                continue
    root_fingerprint: list[tuple[str, int | None, int | None]] = []
    seen_roots: set[str] = set()
    for root in model_roots:
        root_key = os.path.normcase(str(root.resolve(strict=False)))
        if root_key in seen_roots:
            continue
        seen_roots.add(root_key)
        try:
            root_stat = root.stat()
            root_fingerprint.append((root_key, int(root_stat.st_size), int(root_stat.st_mtime_ns)))
        except OSError:
            root_fingerprint.append((root_key, None, None))
    return (*_source_fingerprint(path), manifest_fingerprint, tuple(root_fingerprint), normalized)


def _classify_render_error(exc: Exception) -> tuple[str, str]:
    """Map runtime exceptions to honest, safe diagnostic codes and actionable messages."""
    message = str(exc).strip()
    lowered = message.casefold()
    if message.startswith("non_commercial_acceptance_required:"):
        return "non_commercial_acceptance_required", message
    if isinstance(exc, _PreviewFault):
        return exc.code, exc.message
    torch_mod = sys.modules.get("torch")
    oom_type = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if (oom_type is not None and isinstance(exc, oom_type)) or "out of memory" in lowered or "cuda oom" in lowered:
        return (
            "cuda_oom",
            "GPU ran out of memory during preview render. Reduce the temporal window or close other GPU apps.",
        )
    if (
        "ltx worker python" in lowered
        or "worker python executable" in lowered
        or "interpreter" in lowered and "ltx" in lowered
    ):
        return (
            "ltx_python_missing",
            "No LTX worker Python runtime is configured. Adopt a Kukkiri environment in Model Hub.",
        )
    if ("subtitle" in lowered or "whisper" in lowered) and (
        "weight" in lowered
        or "checkpoint" in lowered
        or "missing" in lowered
        or "not found" in lowered
        or "unavailable" in lowered
        or isinstance(exc, FileNotFoundError)
    ):
        return (
            "subtitle_weights_missing",
            "Subtitle Whisper model weights are missing. Download a Faster-Whisper checkpoint in Model Hub.",
        )
    if ("convert" in lowered or "conversion" in lowered) and (
        "fail" in lowered or "error" in lowered or "preview" in lowered
    ):
        detail = message[:240] if message else type(exc).__name__
        return "convert_preview_failed", f"Conversion preview failed: {detail}"
    if "weight" in lowered or "checkpoint" in lowered or isinstance(exc, FileNotFoundError):
        if "kiyo" in lowered or "v4" in lowered:
            return (
                "weights_missing",
                "Kiyo v4 restoration weights are missing or unverified. Install or adopt them in Model Hub.",
            )
        if "ltx" in lowered:
            return (
                "weights_missing",
                "kiyo-ltx-v1.2 weights are missing or unverified. Install or adopt them in Model Hub.",
            )
        return (
            "weights_missing",
            "Required local model weights are unavailable. Install or adopt them in Model Hub.",
        )
    return "preview_failed", f"Preview render failed ({type(exc).__name__})."


def _safe_render_error(exc: Exception) -> str:
    return _classify_render_error(exc)[1]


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


def _restoration_root(runtime: LocalRuntime | None = None) -> Path | None:
    from nirmal.engines.kiyo_v4_engine import check_kiyo_v4_availability

    active_runtime = runtime or _local_model_runtime()
    roots = [Path(root) for root in active_runtime.restoration_roots()]
    for root in roots:
        if check_kiyo_v4_availability(root).available:
            return root
    return roots[0] if roots else None


def _upscale_roots(runtime: LocalRuntime | None = None) -> list[Path]:
    active_runtime = runtime or _local_model_runtime()
    return [Path(root) for root in active_runtime.upscale_roots()]


def _close_engine(engine: Any) -> None:
    """Release an engine instance via close() or release(), swallowing teardown noise."""
    if engine is None:
        return
    for method_name in ("close", "release"):
        method = getattr(engine, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                logger.debug("Ignoring preview engine %s error", method_name, exc_info=True)
            return


def _is_missing_kiyo_v4_weights(detail: str) -> bool:
    normalized = detail.casefold().replace(" ", "-").replace("_", "-")
    return "kiyo-v4" in normalized and "weight" in normalized


def _is_cuda_oom(exc: Exception) -> bool:
    torch_mod = sys.modules.get("torch")
    oom_type = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    lowered = str(exc).casefold()
    return "out of memory" in lowered or "cuda oom" in lowered


def _estimate_result_bytes(value: Any) -> int:
    """Fast recursive byte estimate that avoids re-serializing multi-MB base64 strings."""
    if value is None or isinstance(value, (bool, int, float)):
        return 8
    if isinstance(value, (str, bytes, bytearray)):
        return len(value)
    if isinstance(value, dict):
        return sum(_estimate_result_bytes(k) + _estimate_result_bytes(v) + 4 for k, v in value.items()) + 16
    if isinstance(value, (list, tuple)):
        return sum(_estimate_result_bytes(item) + 2 for item in value) + 16
    return 64


def _normalize_convert_settings_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Fill safe defaults for partial Instant Frame convert_settings dicts."""
    normalized: dict[str, Any] = dict(raw or {})
    codec = normalized.get("codec")
    if codec == "h264" and "bit_depth" not in normalized:
        normalized["bit_depth"] = 8
    rate_mode = normalized.get("rate_mode")
    if rate_mode == "crf" and normalized.get("crf") is None:
        normalized["crf"] = 28 if codec == "av1" else 22
    if (
        rate_mode == "target_size"
        and normalized.get("target_size_mb") is None
        and normalized.get("target_size_percent") is None
    ):
        normalized["target_size_percent"] = 50.0
    for int_field in ("bit_depth", "crf", "film_grain"):
        if int_field in normalized and normalized[int_field] is not None:
            val = normalized[int_field]
            if isinstance(val, float) and val.is_integer():
                normalized[int_field] = int(val)
    for float_field in ("target_vmaf", "target_size_mb", "target_size_percent", "min_vmaf_floor", "sharpen"):
        if float_field in normalized and normalized[float_field] is not None:
            val = normalized[float_field]
            if isinstance(val, int) and not isinstance(val, bool):
                normalized[float_field] = float(val)
    if normalized.get("codec") != "av1" and normalized.get("film_grain") is None:
        normalized.pop("film_grain", None)
    return normalized


_GPU_INFERENCE_LOCK = threading.Lock()


@contextlib.contextmanager
def _acquire_gpu_lock(cancel_check: Callable[[], None] | None = None) -> Any:
    """Serialize GPU inference while letting cancelled requests abort before waiting."""
    if cancel_check is None:
        with _GPU_INFERENCE_LOCK:
            yield
        return
    while True:
        cancel_check()
        if _GPU_INFERENCE_LOCK.acquire(timeout=0.05):
            break
    try:
        cancel_check()
        yield
    finally:
        _GPU_INFERENCE_LOCK.release()


class _PreviewCache:
    """One lock-protected resident Spandrel adapter, explicitly released by unload."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.adapters: dict[tuple[str, str], Any] = {}

    def adapter(self, model_id: str, root: Path, width: int, height: int, geometry: Any) -> Any:
        key = (model_id, str(root.resolve()))
        with self.lock:
            existing = self.adapters.get(key)
            if existing is not None:
                existing.set_input_geometry(geometry)
                return existing
            # Keep at most one GPU model resident for previews.
            self.adapters.clear()
        _collect_cuda()
        from nirmal.upscale.spandrel_adapter import create_spandrel_adapter

        created = create_spandrel_adapter(model_id, root, geometry)
        with self.lock:
            self.adapters.clear()
            self.adapters[key] = created
            return created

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


def _demosaic(
    frames: list[Any],
    *,
    root: Path | None,
    strength: float = 1.0,
    center_index_in_batch: int | None = None,
) -> Any:
    if len(frames) < 3:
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
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def _make_kiyo_client() -> Any:
        init_kwargs: dict[str, Any] = {"device": device}
        try:
            params = inspect.signature(KiyoV4WorkerClient.__init__).parameters
            if "keep_loaded" in params or any(
                item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()
            ):
                init_kwargs["keep_loaded"] = True
        except (TypeError, ValueError):
            pass
        return KiyoV4WorkerClient(root, **init_kwargs)

    warm_session = globals().get("_WARM_SESSION")
    if warm_session is not None and hasattr(warm_session, "kiyo_v4_client"):
        client = warm_session.kiyo_v4_client(root, device, KiyoV4WorkerClient, _make_kiyo_client)
    else:
        client = _make_kiyo_client()
    try:
        with torch.no_grad():
            result = client.restore(
                np.stack(arrays),
                input_color_order="RGB",
                output_color_order="RGB",
                strength=float(strength),
            )
    except Exception as exc:
        if _is_cuda_oom(exc) and warm_session is not None and hasattr(warm_session, "evict_kiyo_v4"):
            warm_session.evict_kiyo_v4()
        raise
    restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
    if restored.ndim != 4 or restored.shape[0] != len(frames):
        raise RuntimeError("kiyo-v4 returned an unexpected preview context shape.")
    center_idx = (len(frames) // 2) if center_index_in_batch is None else max(0, min(len(frames) - 1, int(center_index_in_batch)))
    return restored[center_idx].copy()


def _call_demosaic_ltx(frames: list[Any], **kwargs: Any) -> Any:
    """Call the LTX adapter while keeping older local integration seams usable."""
    try:
        parameters = inspect.signature(_demosaic_ltx).parameters.values()
        accepts_extra = any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters)
        if not accepts_extra:
            accepted = {item.name for item in parameters}
            kwargs = {name: value for name, value in kwargs.items() if name in accepted}
    except (TypeError, ValueError):
        pass
    return _demosaic_ltx(frames, **kwargs)


def _demosaic_ltx(
    frames: list[Any],
    *,
    manifest_path: str | Path | None = None,
    runtime: LocalRuntime | None = None,
    strength: float = 1.05,
    cancel_event: threading.Event | None = None,
    center_index_in_batch: int | None = None,
    lora_modules: list[_LoraModuleBody] | None = None,
) -> Any:
    if hasattr(frames, "ndim") and getattr(frames, "ndim", None) == 4:
        frames = [frames[index] for index in range(int(frames.shape[0]))]
    if len(frames) > MAX_TEMPORAL_WINDOW_FRAMES:
        raise RuntimeError(
            f"kiyo-ltx-v1.2 preview requires a 3-to-{MAX_TEMPORAL_WINDOW_FRAMES}-frame temporal context window."
        )
    if len(frames) == 0:
        raise RuntimeError("kiyo-ltx-v1.2 preview requires at least one frame.")
    if len(frames) == 1:
        frames = [frames[0], frames[0], frames[0]]
        center_index_in_batch = 1
    elif len(frames) == 2:
        selected_center = center_index_in_batch if center_index_in_batch is not None else 1
        if selected_center == 0:
            frames = [frames[0], frames[0], frames[1]]
        else:
            frames = [frames[0], frames[1], frames[1]]
        center_index_in_batch = 1
    if center_index_in_batch is None:
        center_index_in_batch = len(frames) // 2
    if not 0 <= center_index_in_batch < len(frames):
        raise RuntimeError("kiyo-ltx-v1.2 preview center index is outside its temporal context window.")
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is not installed in this runtime.") from exc
    active_runtime = runtime or _local_model_runtime(manifest_path)
    roots = active_runtime.restoration_roots()
    if not roots:
        raise RuntimeError("kiyo-ltx-v1.2 weights are not installed in a configured local restoration root.")
    python_executable = active_runtime.ltx_python()
    if not python_executable:
        raise RuntimeError("No LTX worker Python is configured or recorded by Model Hub adoption.")

    enabled_loras = [module for module in (lora_modules or []) if module.enabled]
    verified_loras: list[tuple[str, float]] = []
    if enabled_loras:
        manifest = getattr(active_runtime, "manifest", None)
        lora_records = manifest.loras() if manifest is not None and callable(getattr(manifest, "loras", None)) else []
        try:
            from .model_hub import ModelHub
        except ImportError as exc:
            raise RuntimeError("The local Model Hub cannot verify LTX LoRA adapters.") from exc

        seen_lora_paths: set[str] = set()
        for requested_lora in enabled_loras:
            if any(part == ".." for part in re.split(r"[\\/]", requested_lora.path)):
                raise RuntimeError("The requested LTX LoRA adapter path contains traversal components.")
            requested_path = Path(requested_lora.path)
            if not requested_path.is_absolute():
                raise RuntimeError("The requested LTX LoRA adapter path must be absolute.")
            try:
                resolved_requested_path = requested_path.resolve(strict=True)
            except OSError as exc:
                raise RuntimeError("The requested LTX LoRA adapter is not an available local file.") from exc
            if not resolved_requested_path.is_file() or requested_path.is_symlink():
                raise RuntimeError("The requested LTX LoRA adapter is not a regular local file.")
            verified_record: dict[str, Any] | None = None
            for record in lora_records:
                record_path_raw = record.get("path")
                if not isinstance(record_path_raw, str):
                    continue
                record_path = Path(record_path_raw).resolve(strict=False)
                id_matches = requested_lora.module_id is None or requested_lora.module_id == record.get("lora_id")
                if id_matches and os.path.normcase(str(record_path)) == os.path.normcase(str(resolved_requested_path)):
                    try:
                        if ModelHub._lora_view(record, registered=True)["verified"] is True:
                            verified_record = record
                            break
                    except Exception:
                        continue
            if verified_record is None:
                raise RuntimeError("The requested LTX LoRA adapter is not registered and verified in the local Model Hub.")
            adapter_path = Path(str(verified_record["path"])).resolve(strict=True)
            normalized_path = os.path.normcase(str(adapter_path))
            if normalized_path in seen_lora_paths:
                raise RuntimeError("The requested LTX LoRA adapter list contains duplicate paths.")
            seen_lora_paths.add(normalized_path)
            verified_loras.append((str(adapter_path), float(requested_lora.strength)))

    arrays = [np.ascontiguousarray(frame, dtype=np.uint8) for frame in frames]
    crops = np.stack(arrays)
    failures: list[str] = []
    for root in roots:
        client = active_runtime.ltx_client(root, python_executable)
        availability_kwargs: dict[str, Any] = {"probe_runtime": False}
        try:
            if verified_loras:
                check_parameters = inspect.signature(client.check_availability).parameters
                if "lora_modules" in check_parameters:
                    availability_kwargs["lora_modules"] = verified_loras
                elif len(verified_loras) == 1 and "adapter_path" in check_parameters:
                    availability_kwargs["adapter_path"] = Path(verified_loras[0][0])
                elif any(item.kind == inspect.Parameter.VAR_KEYWORD for item in check_parameters.values()):
                    availability_kwargs["lora_modules"] = verified_loras
                else:
                    raise RuntimeError("The configured LTX client cannot verify LoRA adapters.")
        except (TypeError, ValueError):
            if verified_loras:
                raise RuntimeError("The configured LTX client cannot verify LoRA adapters.")
        availability = client.check_availability(**availability_kwargs)
        if not availability.available:
            if availability.reason:
                failures.append(availability.reason)
            continue
        restore_kwargs: dict[str, Any] = {
            "input_color_order": "RGB",
            "output_color_order": "RGB",
            "strength": min(1.40, max(0.50, float(strength))),
            "cancel_event": cancel_event,
        }
        if verified_loras:
            try:
                restore_signature = inspect.signature(client.restore)
                if "lora_modules" in restore_signature.parameters:
                    restore_kwargs["lora_modules"] = verified_loras
                elif len(verified_loras) == 1 and "adapter_path" in restore_signature.parameters:
                    restore_kwargs["adapter_path"] = Path(verified_loras[0][0])
                    restore_kwargs["lora_strength"] = verified_loras[0][1]
                elif any(item.kind == inspect.Parameter.VAR_KEYWORD for item in restore_signature.parameters.values()):
                    restore_kwargs["lora_modules"] = verified_loras
                else:
                    raise RuntimeError("The configured LTX client cannot apply LoRA adapters.")
            except (TypeError, ValueError):
                raise RuntimeError("The configured LTX client cannot apply LoRA adapters.")
        warm_session = globals().get("_WARM_SESSION")
        daemon: Any = None
        if (
            warm_session is not None
            and hasattr(warm_session, "ltx_daemon")
            and callable(getattr(client, "persistent_session", None))
        ):
            daemon = warm_session.ltx_daemon(root, python_executable, client)
        try:
            target = daemon if daemon is not None else client
            result = target.restore(crops, **restore_kwargs)
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise _InstantFrameCancelled(2) from exc
            if getattr(exc, "code", None) == "CANCELLED":
                raise _InstantFrameCancelled(2) from exc
            if daemon is not None and warm_session is not None and hasattr(warm_session, "evict_ltx_daemon"):
                code = str(getattr(exc, "code", "") or "")
                if _is_cuda_oom(exc) or code in {"PROTOCOL_ERROR", "CLEANUP_FAILED", "WORKER_CRASHED"}:
                    warm_session.evict_ltx_daemon()
            raise
        restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
        if restored.ndim != 4 or restored.shape[0] != len(arrays):
            raise RuntimeError("kiyo-ltx-v1.2 returned an unexpected preview context shape.")
        return restored[center_index_in_batch].copy()
    detail = failures[0] if failures else "No local LTX worker runtime or verified weights are available."
    raise RuntimeError(detail)


_LTX_PREVIEW_MAX_CROP_DIM = 640
_LTX_PREVIEW_FALLBACK_MAX_EDGE = 512


def _roi_box_to_pixels(roi_box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    width, height = max(1, int(width)), max(1, int(height))
    x0 = max(0, min(width, int(round(float(roi_box[0]) * width))))
    y0 = max(0, min(height, int(round(float(roi_box[1]) * height))))
    x1 = max(0, min(width, int(round((float(roi_box[0]) + float(roi_box[2])) * width))))
    y1 = max(0, min(height, int(round((float(roi_box[1]) + float(roi_box[3])) * height))))
    min_w, min_h = min(8, width), min(8, height)
    if x1 - x0 < min_w:
        x1 = min(width, max(x1, x0 + min_w))
        x0 = max(0, min(x0, x1 - min_w))
    if y1 - y0 < min_h:
        y1 = min(height, max(y1, y0 + min_h))
        y0 = max(0, min(y0, y1 - min_h))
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
    sensitivity: Literal["low", "normal", "balanced", "high", "aggressive"] = "balanced",
) -> list[tuple[int, int, int, int]]:
    h, w = pixels.shape[:2]
    if roi_box is not None and len(roi_box) == 4:
        return [_roi_box_to_pixels(roi_box, w, h)]
    try:
        from nirmal.scanner.multi_pattern import detect_localized_blur
    except Exception:
        return []
    candidates = detect_localized_blur(pixels, min_area_percent=0.5, sensitivity=sensitivity)
    boxes: list[tuple[int, int, int, int]] = []
    for candidate in candidates[:4]:
        clamped = _clamp_box_to_pixels(candidate.box, w, h)
        if clamped is not None:
            boxes.append(clamped)
    return boxes


def _boxes_overlap_or_near(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int], gap_px: int = 0
) -> bool:
    return not (
        a[2] + gap_px < b[0]
        or b[2] + gap_px < a[0]
        or a[3] + gap_px < b[1]
        or b[3] + gap_px < a[1]
    )


def _consolidate_boxes(
    boxes: list[tuple[int, int, int, int]],
    *,
    gap_px: int = 0,
    max_boxes: int = 16,
) -> list[tuple[int, int, int, int]]:
    """Merge overlapping (or within gap_px) boxes and return up to max_boxes largest."""
    merged = list(boxes)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_merged: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x0, y0, x1, y1 = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if _boxes_overlap_or_near((x0, y0, x1, y1), merged[j], gap_px=gap_px):
                    bx0, by0, bx1, by1 = merged[j]
                    x0 = min(x0, bx0)
                    y0 = min(y0, by0)
                    x1 = max(x1, bx1)
                    y1 = max(y1, by1)
                    used[j] = True
                    changed = True
            next_merged.append((x0, y0, x1, y1))
        merged = next_merged
    merged.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return merged[:max_boxes]


def _cluster_region_indices(
    boxes: list[tuple[int, int, int, int]],
    *,
    gap_px: int = 48,
    max_clusters: int = 16,
) -> list[list[int]]:
    """Group overlapping or nearby boxes into distinct restoration clusters."""
    n = len(boxes)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if _boxes_overlap_or_near(boxes[i], boxes[j], gap_px=gap_px):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    clusters = list(groups.values())
    clusters.sort(
        key=lambda idxs: sum((boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]) for i in idxs),
        reverse=True,
    )
    return clusters[:max_clusters]


def _resize_mask_to_crop(
    mask: Any,
    crop_rect: Any,
    *,
    frame_width: int,
    frame_height: int,
    np: Any,
) -> Any | None:
    """Slice or bilinear-upsample a region segmentation mask into crop space [0, 1]."""
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2 or arr.size == 0:
        return None
    crop_h, crop_w = int(crop_rect.height), int(crop_rect.width)
    mh, mw = int(arr.shape[0]), int(arr.shape[1])
    if mh == frame_height and mw == frame_width:
        cropped = arr[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1]
        return np.clip(cropped, 0.0, 1.0)
    if mh == crop_h and mw == crop_w:
        return np.clip(arr, 0.0, 1.0)
    try:
        from PIL import Image

        sx = mw / float(max(1, frame_width))
        sy = mh / float(max(1, frame_height))
        mx0 = max(0, min(mw - 1, int(math.floor(crop_rect.x0 * sx))))
        my0 = max(0, min(mh - 1, int(math.floor(crop_rect.y0 * sy))))
        mx1 = max(mx0 + 1, min(mw, int(math.ceil(crop_rect.x1 * sx))))
        my1 = max(my0 + 1, min(mh, int(math.ceil(crop_rect.y1 * sy))))
        sub = np.clip(arr[my0:my1, mx0:mx1], 0.0, 1.0)
        pil_mask = Image.fromarray(sub, mode="F").resize((crop_w, crop_h), Image.BILINEAR)
        return np.clip(np.asarray(pil_mask, dtype=np.float32), 0.0, 1.0)
    except Exception:
        return None


def _normalize_fast_detector_output(
    raw: Any, width: int, height: int
) -> tuple[list[tuple[int, int, int, int]], list[Any | None]]:
    """Normalize outputs from detect_mosaic_regions_fast into clamped boxes + optional masks."""
    boxes: list[tuple[int, int, int, int]] = []
    masks: list[Any | None] = []
    if raw is None:
        return boxes, masks

    def _clamp_any(box_obj: Any) -> tuple[int, int, int, int] | None:
        if box_obj is None:
            return None
        if hasattr(box_obj, "x0") and hasattr(box_obj, "y0") and hasattr(box_obj, "x1") and hasattr(box_obj, "y1"):
            return _clamp_box_to_pixels(box_obj, width, height)
        if isinstance(box_obj, (tuple, list)) and len(box_obj) == 4:
            x0, y0, x1, y1 = (float(v) for v in box_obj)
            cx0 = max(0, min(width - 1, int(math.floor(x0))))
            cy0 = max(0, min(height - 1, int(math.floor(y0))))
            cx1 = max(0, min(width, int(math.ceil(x1))))
            cy1 = max(0, min(height, int(math.ceil(y1))))
            return (cx0, cy0, cx1, cy1) if (cx1 - cx0 >= 8 and cy1 - cy0 >= 8) else None
        return None

    if isinstance(raw, dict):
        if "detections" in raw:
            raw = raw.get("detections") or ()
        elif "boxes" in raw:
            raw_boxes = list(raw.get("boxes") or ())
            raw_masks = list(raw.get("masks") or ())
            for idx, b in enumerate(raw_boxes):
                clamped = _clamp_any(b)
                if clamped is not None:
                    boxes.append(clamped)
                    masks.append(raw_masks[idx] if idx < len(raw_masks) else None)
            return boxes[:16], masks[:16]
    if hasattr(raw, "boxes") and hasattr(raw, "masks"):
        raw_boxes = list(getattr(raw, "boxes") or ())
        raw_masks = list(getattr(raw, "masks") or ())
        for idx, b in enumerate(raw_boxes):
            clamped = _clamp_any(b)
            if clamped is not None:
                boxes.append(clamped)
                masks.append(raw_masks[idx] if idx < len(raw_masks) else None)
        return boxes[:16], masks[:16]
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], (list, tuple)):
        raw_boxes, raw_masks = raw[0], raw[1]
        if isinstance(raw_masks, (list, tuple)) and (len(raw_boxes) == 0 or len(raw_boxes) == len(raw_masks)):
            if not raw_boxes or not isinstance(raw_boxes[0], (int, float)):
                for idx, b in enumerate(raw_boxes):
                    clamped = _clamp_any(b)
                    if clamped is not None:
                        boxes.append(clamped)
                        masks.append(raw_masks[idx] if idx < len(raw_masks) else None)
                return boxes[:16], masks[:16]

    items = raw if isinstance(raw, (list, tuple)) else ()
    for item in items:
        box_obj: Any = None
        mask_obj: Any = None
        if isinstance(item, dict):
            box_obj = item.get("box") or item.get("bbox")
            mask_obj = item.get("mask")
        elif isinstance(item, tuple) and len(item) == 2:
            box_obj, mask_obj = item
        elif hasattr(item, "box"):
            box_obj = getattr(item, "box")
            mask_obj = getattr(item, "mask", None)
        else:
            box_obj = item
        clamped = _clamp_any(box_obj)
        if clamped is not None:
            boxes.append(clamped)
            masks.append(mask_obj)
    return boxes[:16], masks[:16]


def _detect_preview_demosaic_regions(
    pixels: Any,
    *,
    roi_box: list[float] | None = None,
    sensitivity: Literal["low", "normal", "balanced", "high", "aggressive"] = "balanced",
    runtime: LocalRuntime | None = None,
    ltx_daemon: Any = None,
) -> tuple[list[tuple[int, int, int, int]], list[Any | None], str]:
    """Detect mosaic boxes and optional exact RF-DETR segmentation masks."""
    h, w = pixels.shape[:2]
    if roi_box is not None and len(roi_box) == 4:
        return [_roi_box_to_pixels(roi_box, w, h)], [None], "roi_box"

    # 1. Try fast GPU RF-DETR path (provided by FIX-1 when merged).
    try:
        from nirmal.scanner import detector as _detector_mod

        fast_detect = getattr(_detector_mod, "detect_mosaic_regions_fast", None)
    except Exception:
        fast_detect = None
    if callable(fast_detect):
        try:
            active_runtime = runtime or _local_model_runtime()
            roots = [Path(r) for r in active_runtime.restoration_roots()]
            daemon_for_detect = ltx_daemon
            if daemon_for_detect is None:
                from importlib.util import find_spec

                if find_spec("onnxruntime") is None and find_spec("rfdetr") is None:
                    warm_session = globals().get("_WARM_SESSION")
                    py_exec = active_runtime.ltx_python()
                    if (
                        py_exec is not None
                        and roots
                        and warm_session is not None
                        and hasattr(warm_session, "ltx_daemon")
                    ):
                        try:
                            from nirmal.engines.ltx_worker import LtxWorkerClient, LtxWorkerConfig

                            detect_root = next(
                                (r for r in roots if (r / "ltx-v1.2").exists() or (r / "detectors" / "detector-v2").exists()),
                                next(
                                    (r / "restoration" for r in roots if (r / "restoration" / "ltx-v1.2").exists() or (r / "restoration" / "detectors" / "detector-v2").exists()),
                                    roots[0],
                                ),
                            )
                            det_client = LtxWorkerClient(
                                LtxWorkerConfig(
                                    enabled=True,
                                    python_executable=py_exec,
                                    weights_root=detect_root,
                                )
                            )
                            daemon_for_detect = warm_session.ltx_daemon(detect_root, py_exec, det_client)
                        except Exception:
                            logger.debug("Lazy RF-DETR worker daemon init skipped", exc_info=True)
            threshold_map = {"low": 0.50, "normal": 0.35, "balanced": 0.35, "high": 0.28, "aggressive": 0.22}
            threshold = threshold_map.get(sensitivity, 0.35)
            call_kwargs: dict[str, Any] = {}
            try:
                sig = inspect.signature(fast_detect)
                params = sig.parameters
                accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                candidate_kwargs = {
                    "sensitivity": sensitivity,
                    "threshold": threshold,
                    "roots": roots,
                    "weights_roots": roots,
                    "weights_root": roots[0] if roots else None,
                    "runtime": active_runtime,
                    "ltx_daemon": daemon_for_detect,
                    "daemon": daemon_for_detect,
                    "worker_daemon": daemon_for_detect,
                }
                for key, value in candidate_kwargs.items():
                    if value is None and key not in {"sensitivity"}:
                        continue
                    if key in params or accepts_kw:
                        call_kwargs[key] = value
            except (TypeError, ValueError):
                pass
            raw = fast_detect(pixels, **call_kwargs)
            backend_tag = raw.get("detector_backend") if isinstance(raw, dict) else None
            fast_boxes, fast_masks = _normalize_fast_detector_output(raw, w, h)
            if fast_boxes:
                return fast_boxes, fast_masks, str(backend_tag or "rfdetr_gpu")
            if isinstance(backend_tag, str) and backend_tag not in {"", "unavailable"}:
                return [], [], backend_tag
        except Exception:
            logger.debug("Fast GPU RF-DETR preview detector failed; falling back to CPU scanner", exc_info=True)

    # 2. CPU fallback: consolidate overlapping boxes and keep up to 16 candidates (never truncate at 4).
    try:
        from nirmal.scanner.frequency import assess_prior_demosaic
        from nirmal.scanner.multi_pattern import detect_localized_blur, detect_mosaic_blocks
    except Exception:
        return [], [], "none"
    raw_boxes: list[tuple[int, int, int, int]] = []
    for candidate in detect_mosaic_blocks(pixels, min_area_percent=0.25, sensitivity=sensitivity):
        clamped = _clamp_box_to_pixels(candidate.box, w, h)
        if clamped is not None:
            raw_boxes.append(clamped)
    boxes = _consolidate_boxes(raw_boxes, gap_px=0, max_boxes=16) if raw_boxes else []
    if not boxes:
        blur_raw: list[tuple[int, int, int, int]] = []
        for candidate in detect_localized_blur(pixels, min_area_percent=0.5, sensitivity=sensitivity):
            if assess_prior_demosaic(pixels, candidate.box, sensitivity=sensitivity) is None:
                continue
            clamped = _clamp_box_to_pixels(candidate.box, w, h)
            if clamped is not None:
                blur_raw.append(clamped)
        boxes = _consolidate_boxes(blur_raw, gap_px=0, max_boxes=16) if blur_raw else []
    return boxes, [None] * len(boxes), ("cpu_mosaic_blocks" if boxes else "none")


def _detect_preview_demosaic_boxes(
    pixels: Any,
    *,
    roi_box: list[float] | None = None,
    sensitivity: Literal["low", "normal", "balanced", "high", "aggressive"] = "balanced",
) -> list[tuple[int, int, int, int]]:
    boxes, _masks, _source = _detect_preview_demosaic_regions(
        pixels, roi_box=roi_box, sensitivity=sensitivity
    )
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
    brush_mask: Any | None = None,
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
    if brush_mask is not None:
        from nirmal.restore.roi import _polygon_feather_alpha

        local_brush = brush_mask[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1]
        brush_alpha = _polygon_feather_alpha(np, local_brush, feather_px=12)[..., None]
        alpha = np.minimum(alpha, brush_alpha).astype(np.float32)
    return composite_crop_into_frame(center, restored_crop, crop_rect, alpha)


def _apply_localized_smudge_rescue(
    prepared: list[Any],
    *,
    boxes: list[tuple[int, int, int, int]],
    manifest_path: str | Path | None,
    strength: float,
    rescue_mode: Literal["auto_guided", "direct_diffusion", "two_stage"],
    cancel_event: threading.Event | None,
    lora_modules: list[_LoraModuleBody] | None = None,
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
        **({"lora_modules": lora_modules} if lora_modules else {}),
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


def _engine_root_init_kwargs(cls: Any, roots: list[Path], *, filenames: tuple[str, ...] = ()) -> dict[str, Any]:
    """Build restoration-root constructor kwargs supported by an engine client signature."""
    if not roots:
        return {}
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return {}
    for key in ("roots", "model_roots", "weights_roots"):
        if key in params:
            return {key: [Path(r) for r in roots]}
    if "checkpoint_dir" in params and filenames:
        for root in roots:
            for candidate_dir in (root, root / "specialists", root / "restoration", root / "face", root / "blur"):
                if any((candidate_dir / fname).is_file() for fname in filenames):
                    return {"checkpoint_dir": candidate_dir}
    return {}


def _deblur_frame(
    pixels: Any,
    *,
    backend: Literal["auto", "restormer_defocus", "restormer_motion"] = "auto",
    roi_box: list[float] | None = None,
    sensitivity: Literal["low", "normal", "balanced", "high", "aggressive"] = "balanced",
    runtime: LocalRuntime | None = None,
    fallback_full_frame: bool = False,
) -> tuple[Any, str]:
    boxes = _detect_preview_blur_boxes(pixels, roi_box=roi_box, sensitivity=sensitivity)
    if not boxes:
        if not fallback_full_frame:
            return pixels.copy(), "blur:no_localized_region"
        h, w = int(pixels.shape[0]), int(pixels.shape[1])
        boxes = [(0, 0, w, h)]
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in this runtime.") from exc
    from nirmal.engines.blur_restorer import BlurRestoreConfig, BlurRestorerClient

    device = "cuda" if torch.cuda.is_available() else "cpu"
    active_runtime = runtime or _local_model_runtime()
    try:
        roots = [Path(r) for r in active_runtime.restoration_roots()]
    except Exception:
        roots = []
    config = BlurRestoreConfig(backend=backend, passes=1, device=device)

    def _make_blur_client() -> Any:
        extra = _engine_root_init_kwargs(
            BlurRestorerClient,
            roots,
            filenames=("restormer_defocus.pth", "restormer_motion.pth", "single_image_defocus_deblurring.pth", "motion_deblurring.pth"),
        )
        return BlurRestorerClient(config, **extra)

    warm_session = globals().get("_WARM_SESSION")
    use_warm = warm_session is not None and hasattr(warm_session, "blur_client")
    client = (
        warm_session.blur_client(backend, device, roots, BlurRestorerClient, _make_blur_client)
        if use_warm
        else _make_blur_client()
    )
    try:
        restored = pixels.copy()
        for box in boxes:
            restored = client.restore_blur_sequence([restored], [box])[0]
        used = getattr(client, "active_backend", None) or getattr(client, "backend", None) or f"restormer:{backend}"
        return restored, str(used)
    except Exception as exc:
        if _is_cuda_oom(exc) and use_warm and hasattr(warm_session, "evict_blur"):
            warm_session.evict_blur()
        raise
    finally:
        if not use_warm:
            _close_engine(client)


def _restore_faces_frame(
    pixels: Any,
    *,
    backend: Literal["auto", "codeformer", "gfpgan"] = "auto",
    roi_box: list[float] | None = None,
    fidelity_weight: float = 0.7,
    active_boxes: list[tuple[int, int, int, int]] | None = None,
    brush_mask: Any | None = None,
    runtime: LocalRuntime | None = None,
) -> tuple[Any, str]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in this runtime.") from exc
    from nirmal.engines.face_restorer import FaceRestoreConfig, FaceRestorerClient

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is not installed in this runtime.") from exc

    h, w = pixels.shape[:2]
    if roi_box is not None and len(roi_box) == 4:
        regions = [_roi_box_to_pixels(roi_box, w, h)]
    elif active_boxes and any(box != (0, 0, w, h) for box in active_boxes):
        regions = []
        for raw_x0, raw_y0, raw_x1, raw_y1 in active_boxes:
            x0 = max(0, min(w, int(raw_x0)))
            y0 = max(0, min(h, int(raw_y0)))
            x1 = max(0, min(w, int(raw_x1)))
            y1 = max(0, min(h, int(raw_y1)))
            if x1 - x0 >= min(8, w) and y1 - y0 >= min(8, h):
                regions.append((x0, y0, x1, y1))
    else:
        regions = _detect_preview_face_boxes(pixels)
    if not regions:
        return pixels.copy(), "face:no_candidate_regions"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    active_runtime = runtime or _local_model_runtime()
    try:
        roots = [Path(r) for r in active_runtime.restoration_roots()]
    except Exception:
        roots = []
    config = FaceRestoreConfig(
        backend=backend,
        device=device,
        use_fp16=(device == "cuda"),
        fidelity_weight=float(fidelity_weight),
    )

    def _make_face_client() -> Any:
        extra = _engine_root_init_kwargs(
            FaceRestorerClient,
            roots,
            filenames=("codeformer.pth", "GFPGANv1.4.pth"),
        )
        return FaceRestorerClient(config, **extra)

    warm_session = globals().get("_WARM_SESSION")
    use_warm = warm_session is not None and hasattr(warm_session, "face_client")
    client = (
        warm_session.face_client(backend, device, float(fidelity_weight), roots, FaceRestorerClient, _make_face_client)
        if use_warm
        else _make_face_client()
    )
    try:
        out = pixels.copy()
        for x0, y0, x1, y1 in regions[:8]:
            x0 = max(0, min(w, int(x0)))
            y0 = max(0, min(h, int(y0)))
            x1 = max(0, min(w, int(x1)))
            y1 = max(0, min(h, int(y1)))
            min_w, min_h = min(16, w), min(16, h)
            if x1 - x0 < min_w:
                x1 = min(w, max(x1, x0 + min_w))
                x0 = max(0, min(x0, x1 - min_w))
            if y1 - y0 < min_h:
                y1 = min(h, max(y1, y0 + min_h))
                y0 = max(0, min(y0, y1 - min_h))
            if x1 <= x0 or y1 <= y0:
                continue
            crop = pixels[y0:y1, x0:x1].copy()
            restored_crop = client.restore_face_crop(crop)
            crop_h, crop_w = crop.shape[:2]
            feather_x = max(1, min(crop_w // 2, int(round(crop_w * 0.14))))
            feather_y = max(1, min(crop_h // 2, int(round(crop_h * 0.14))))
            xs = np.arange(crop_w, dtype=np.float32)
            ys = np.arange(crop_h, dtype=np.float32)
            wx = np.minimum(np.clip(xs / feather_x, 0.0, 1.0), np.clip((crop_w - 1 - xs) / feather_x, 0.0, 1.0))
            wy = np.minimum(np.clip(ys / feather_y, 0.0, 1.0), np.clip((crop_h - 1 - ys) / feather_y, 0.0, 1.0))
            alpha = (0.5 - 0.5 * np.cos(np.pi * wy[:, None])) * (0.5 - 0.5 * np.cos(np.pi * wx[None, :]))
            if brush_mask is not None:
                alpha *= np.asarray(brush_mask[y0:y1, x0:x1], dtype=np.float32)
            source_crop = out[y0:y1, x0:x1].astype(np.float32)
            restored = np.asarray(restored_crop, dtype=np.float32)
            out[y0:y1, x0:x1] = np.clip(
                np.rint(source_crop * (1.0 - alpha[..., None]) + restored * alpha[..., None]),
                0,
                255,
            ).astype(np.uint8)
        return out, f"face:{client.backend}"
    except Exception as exc:
        if _is_cuda_oom(exc) and use_warm and hasattr(warm_session, "evict_face"):
            warm_session.evict_face()
        raise
    finally:
        if not use_warm:
            _close_engine(client)


def _detect_preview_face_boxes(pixels: Any) -> list[tuple[int, int, int, int]]:
    h, w = pixels.shape[:2]
    try:
        from nirmal.scanner.multi_pattern import YuNetFaceRouter

        candidates = YuNetFaceRouter().detect_faces(pixels)
    except Exception:
        return []
    regions: list[tuple[int, int, int, int]] = []
    for face in candidates[:8]:
        box = _clamp_box_to_pixels(face, w, h)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0) * 1.55
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        sx0 = max(0, min(w - 1, int(math.floor(cx - side * 0.5))))
        sy0 = max(0, min(h - 1, int(math.floor(cy - side * 0.5))))
        sx1 = min(w, max(sx0 + min(16, w), min(w, int(math.ceil(cx + side * 0.5)))))
        sy1 = min(h, max(sy0 + min(16, h), min(h, int(math.ceil(cy + side * 0.5)))))
        regions.append((sx0, sy0, sx1, sy1))
    return regions


def _preview_subtitle_at(
    path: Path,
    *,
    timestamp_seconds: float,
    checkpoint: str = "faster-whisper-small",
    task: Literal["transcribe", "translate"] = "transcribe",
    model_root: str | Path | None = None,
) -> tuple[str | None, str | None]:
    """Run a fast localized Faster-Whisper transcription around the current timestamp."""
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is not installed; cannot extract audio for subtitle preview.")
    subtitle_engine = importlib.import_module("nirmal.subtitles.engine")
    generate_subtitles = subtitle_engine.generate_subtitles
    if model_root is not None:
        resolved_model_root = Path(model_root)
    else:
        default_root = getattr(subtitle_engine, "_default_subtitles_root", None)
        resolved_model_root = (
            Path(default_root())
            if callable(default_root)
            else Path(subtitle_engine.local_model_root)
        )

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
            checkpoint=checkpoint,
            task=task,
            sidecar_srt_path=srt_path,
            model_root=resolved_model_root,
        )
        produced_srt = getattr(result, "srt", None)
        if isinstance(produced_srt, str):
            srt_text = produced_srt
        elif isinstance(produced_srt, Path):
            srt_text = produced_srt.read_text(encoding="utf-8", errors="replace")
        else:
            srt_text = srt_path.read_text(encoding="utf-8", errors="replace") if srt_path.is_file() else ""
        text = " ".join(
            line.strip()
            for line in srt_text.splitlines()
            if line.strip() and not line.strip().isdigit() and "-->" not in line
        )
        lang = getattr(result, "source_language", None)
        return (text or "(no speech detected in +/-3.5s window)"), (str(lang) if lang else None)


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


_FFMPEG_H264_ENCODERS_LOCK = threading.RLock()
_FFMPEG_H264_ENCODERS_CACHE: dict[str, tuple[str, ...]] = {}


def _ffmpeg_h264_encoder_args(ffmpeg: str, *, bitrate: str | None = None, live: bool = False) -> list[list[str]]:
    """Return ordered H.264 encoder flag lists supported by ``ffmpeg`` (GPL and LGPL builds)."""
    if subprocess.run is not _DEFAULT_SUBPROCESS_RUN or subprocess.Popen is not _DEFAULT_SUBPROCESS_POPEN:
        available: tuple[str, ...] = ("libx264",)
    else:
        with _FFMPEG_H264_ENCODERS_LOCK:
            cached = _FFMPEG_H264_ENCODERS_CACHE.get(ffmpeg)
        if cached is None:
            found: list[str] = []
            try:
                kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 5, "check": False}
                if sys.platform == "win32":
                    kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                res = _DEFAULT_SUBPROCESS_RUN([ffmpeg, "-hide_banner", "-encoders"], **kwargs)
                text = (res.stdout or "") + "\n" + (res.stderr or "")
                for enc in ("libx264", "h264_nvenc", "libopenh264", "h264_mf"):
                    if re.search(rf"(?m)^\s*V\S*\s+{re.escape(enc)}\b", text):
                        found.append(enc)
            except Exception:
                pass
            cached = tuple(found) if found else ("libx264",)
            with _FFMPEG_H264_ENCODERS_LOCK:
                _FFMPEG_H264_ENCODERS_CACHE[ffmpeg] = cached
        available = cached

    ordered = (
        ("h264_nvenc", "libx264", "libopenh264", "h264_mf")
        if not live
        else ("libx264", "h264_nvenc", "libopenh264", "h264_mf")
    )
    configs: list[list[str]] = []
    for enc in ordered:
        if enc not in available:
            continue
        if enc == "libx264":
            args = ["-c:v", "libx264", "-preset", "ultrafast"]
            if live:
                args.extend(["-tune", "zerolatency"])
            if bitrate is not None:
                br = int(bitrate)
                args.extend(["-b:v", bitrate, "-maxrate", bitrate, "-bufsize", str(min(24_000_000, br * 2))])
            args.extend(["-pix_fmt", "yuv420p"])
            configs.append(args)
        elif enc == "h264_nvenc":
            args = ["-c:v", "h264_nvenc", "-preset", "p1"]
            if live:
                args.extend(["-tune", "ull"])
            if bitrate is not None:
                br = int(bitrate)
                args.extend(["-b:v", bitrate, "-maxrate", bitrate, "-bufsize", str(min(24_000_000, br * 2))])
            args.extend(["-pix_fmt", "yuv420p"])
            configs.append(args)
        elif enc == "libopenh264":
            args = ["-c:v", "libopenh264"]
            if bitrate is not None:
                args.extend(["-b:v", bitrate])
            args.extend(["-pix_fmt", "yuv420p"])
            configs.append(args)
        elif enc == "h264_mf":
            args = ["-c:v", "h264_mf"]
            if bitrate is not None:
                args.extend(["-b:v", bitrate])
            args.extend(["-pix_fmt", "yuv420p"])
            configs.append(args)
    return configs or [["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]]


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
    __slots__ = (
        "ticket",
        "file_path",
        "source_path",
        "source_key",
        "compatibility",
        "media_type",
        "transcoded",
        "mode",
        "status",
        "message",
        "created_at",
    )

    def __init__(
        self,
        ticket: str,
        file_path: Path,
        media_type: str,
        transcoded: bool,
        mode: str,
        status: str,
        message: str | None,
        *,
        source_path: Path | None = None,
        source_key: tuple[str, int, int] | None = None,
        compatibility: bool = False,
    ) -> None:
        self.ticket = ticket
        self.file_path = file_path
        self.source_path = source_path or file_path
        self.source_key = source_key
        self.compatibility = compatibility
        self.media_type = media_type
        self.transcoded = transcoded
        self.mode = mode
        self.status = status
        self.message = message
        self.created_at = time.monotonic()


_PROXY_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nirmal-proxy")
_PROXY_PROCESS_LOCK = threading.RLock()
_PROXY_PROCESSES: set[subprocess.Popen[Any]] = set()
_PROXY_FUTURES: set[Future[Any]] = set()
_PROXY_SHUTTING_DOWN = False
_DEFAULT_SUBPROCESS_RUN = subprocess.run
_DEFAULT_SUBPROCESS_POPEN = subprocess.Popen


def start_preview_resources() -> None:
    """Allow proxy work after the Core preview lifespan starts."""
    global _PROXY_SHUTTING_DOWN
    with _PROXY_PROCESS_LOCK:
        _PROXY_SHUTTING_DOWN = False


def shutdown_preview_resources(timeout_seconds: float = 2.0) -> int:
    """Terminate preview proxy FFmpeg processes and release warm preview state."""
    global _PROXY_SHUTTING_DOWN
    with _PROXY_PROCESS_LOCK:
        _PROXY_SHUTTING_DOWN = True
        processes = tuple(_PROXY_PROCESSES)
        futures = tuple(_PROXY_FUTURES)
        for process in processes:
            if process.poll() is None:
                try:
                    process.terminate()
                except OSError:
                    pass
    stopped = 0
    try:
        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        for process in processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                    except OSError:
                        pass
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=1.0)
            if process.poll() is not None:
                stopped += 1
            with _PROXY_PROCESS_LOCK:
                _PROXY_PROCESSES.discard(process)
        for future in futures:
            try:
                future.result(timeout=max(0.0, deadline - time.monotonic()))
            except Exception:
                continue
        warm_session = globals().get("_WARM_SESSION")
        if warm_session is not None:
            close_fn = getattr(warm_session, "close", None)
            if callable(close_fn):
                close_fn()
            else:
                warm_session.unload()
        return stopped
    finally:
        with _PROXY_PROCESS_LOCK:
            _PROXY_SHUTTING_DOWN = False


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

    def _cache_key(self, path: Path, *, compatibility: bool = False) -> tuple[str, int, int]:
        stat = path.stat()
        source_key = str(path.resolve()).casefold()
        if compatibility:
            source_key = f"{source_key}|compat-h264-yuv420p-aac"
        return (source_key, int(stat.st_size), int(stat.st_mtime_ns))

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
            with self._lock:
                self._prune(time.monotonic())
                protected: set[Path] = set()
                for entry in self._tickets.values():
                    if entry.file_path.parent.resolve(strict=False) == self._proxy_dir.resolve(strict=False):
                        protected.add(entry.file_path.resolve(strict=False))
                    if entry.source_key is not None:
                        protected.add(self._target_for(entry.source_key).resolve(strict=False))
            candidates: list[tuple[Path, int, float]] = []
            for candidate in self._proxy_dir.glob("proxy-*"):
                try:
                    if not candidate.is_file():
                        continue
                    stat = candidate.stat()
                    is_protected = candidate.resolve(strict=False) in protected
                    if candidate.name.endswith(".tmp.mp4"):
                        if candidate not in self._active_temps:
                            candidate.unlink(missing_ok=True)
                    elif candidate.suffix.lower() == ".mp4":
                        if now - stat.st_mtime > self.PROXY_TTL_SECONDS and not is_protected:
                            candidate.unlink(missing_ok=True)
                        else:
                            candidates.append((candidate, int(stat.st_size), stat.st_mtime))
                except OSError:
                    continue
            total = sum(size for _, size, _ in candidates)
            for candidate, size, _ in sorted(candidates, key=lambda item: item[2]):
                if total <= self.PROXY_MAX_BYTES:
                    break
                if candidate.resolve(strict=False) in protected:
                    continue
                try:
                    candidate.unlink(missing_ok=True)
                    total -= size
                except OSError:
                    pass
            with self._lock:
                self._proxy_cache = {key: value for key, value in self._proxy_cache.items() if value.is_file()}
        except OSError:
            return

    def _cached_proxy(self, path: Path, *, compatibility: bool = False) -> Path | None:
        try:
            cache_key = self._cache_key(path, compatibility=compatibility)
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
        video_bps = min(12_000_000, max(64_000, target_total_bps - audio_bps))
        return video_bps, audio_bps

    def _build_playable_proxy(
        self,
        path: Path,
        *,
        copy_video: bool,
        timeout_seconds: float = 180,
        duration_seconds: float = 3600,
        compatibility: bool = False,
    ) -> Path | None:
        try:
            cache_key = self._cache_key(path, compatibility=compatibility)
            source_size = path.stat().st_size
        except OSError:
            return None
        cached = self._cached_proxy(path, compatibility=compatibility)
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
        if copy_video and not compatibility and source_size <= int(self.PROXY_MAX_BYTES * 0.75):
            attempts.append([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(tmp_target),
            ])
        video_bitrate, audio_bitrate = self._proxy_bitrate_budget(duration_seconds)
        for vcodec_args in _ffmpeg_h264_encoder_args(ffmpeg, bitrate=str(video_bitrate), live=False):
            attempts.append([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
                "-vf", "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                *vcodec_args,
                "-c:a", "aac", "-b:a", str(audio_bitrate),
                "-movflags", "+faststart", str(tmp_target),
            ])
        try:
            for command in attempts:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    # Older integrations inject subprocess.run as a lightweight
                    # process seam. Production uses tracked Popen instances so
                    # unload/shutdown can terminate in-flight FFmpeg children.
                    if subprocess.run is not _DEFAULT_SUBPROCESS_RUN:
                        run_kwargs: dict[str, Any] = {
                            "capture_output": True,
                            "text": True,
                            "timeout": remaining,
                            "check": False,
                        }
                        if sys.platform == "win32":
                            run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                        completed = subprocess.run(command, **run_kwargs)
                        return_code = int(completed.returncode)
                    else:
                        popen_kwargs: dict[str, Any] = {
                            "stdin": subprocess.DEVNULL,
                            "stdout": subprocess.PIPE,
                            "stderr": subprocess.PIPE,
                            "text": True,
                            "encoding": "utf-8",
                            "errors": "replace",
                        }
                        if sys.platform == "win32":
                            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                        with _PROXY_PROCESS_LOCK:
                            if _PROXY_SHUTTING_DOWN:
                                return None
                            process = subprocess.Popen(command, **popen_kwargs)
                            _PROXY_PROCESSES.add(process)
                        try:
                            process.communicate(timeout=remaining)
                        except subprocess.TimeoutExpired:
                            try:
                                process.terminate()
                            except OSError:
                                pass
                            try:
                                process.communicate(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.communicate()
                            return_code = -1
                        else:
                            return_code = int(process.returncode or 0)
                        finally:
                            with _PROXY_PROCESS_LOCK:
                                _PROXY_PROCESSES.discard(process)
                except subprocess.TimeoutExpired:
                    tmp_target.unlink(missing_ok=True)
                    continue
                except OSError:
                    tmp_target.unlink(missing_ok=True)
                    continue
                if return_code == 0 and tmp_target.is_file() and tmp_target.stat().st_size > 0:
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

    def _schedule_proxy(
        self,
        path: Path,
        *,
        copy_video: bool,
        duration_seconds: float,
        compatibility: bool = False,
    ) -> None:
        try:
            key = self._cache_key(path, compatibility=compatibility)
        except OSError:
            return
        with self._lock:
            if key in self._proxy_inflight or self._cached_proxy(path, compatibility=compatibility) is not None:
                return
            if len(self._proxy_inflight) >= 4:
                self._proxy_failures[key] = "Playback preparation is busy. Retry after another proxy finishes."
                return
            self._proxy_inflight.add(key)

        def build() -> None:
            try:
                timeout_seconds = max(180.0, min(24 * 3600.0, 60.0 + max(0.0, duration_seconds) * 3.0))
                try:
                    build_kwargs: dict[str, Any] = {
                        "copy_video": copy_video,
                        "timeout_seconds": timeout_seconds,
                        "duration_seconds": duration_seconds,
                    }
                    if compatibility:
                        build_kwargs["compatibility"] = True
                    proxy = self._build_playable_proxy(path, **build_kwargs)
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
            with _PROXY_PROCESS_LOCK:
                if _PROXY_SHUTTING_DOWN:
                    with self._lock:
                        self._proxy_inflight.discard(key)
                    return
                future = _PROXY_EXECUTOR.submit(build)
                if future is not None:
                    _PROXY_FUTURES.add(future)

                    def forget_future(completed: Future[Any]) -> None:
                        with _PROXY_PROCESS_LOCK:
                            _PROXY_FUTURES.discard(completed)

                    future.add_done_callback(forget_future)
        except RuntimeError:
            with self._lock:
                self._proxy_inflight.discard(key)
                self._proxy_failures[key] = "Playback preparation could not be queued. Retry the stream."

    @staticmethod
    def _media_type_for_path(path: Path) -> str:
        if is_still_image_path(path):
            guessed, _encoding = mimetypes.guess_type(path.name)
            return guessed if guessed and guessed.startswith("image/") else "image/png"
        if path.suffix.casefold() == ".webm":
            return "video/webm"
        return "video/mp4"

    def issue(self, path: Path, metadata: dict[str, Any], *, retry: bool = False) -> _MediaTicket:
        is_image = is_still_image_path(path)
        compatibility = bool(retry and not is_image)
        source_key = self._cache_key(path, compatibility=compatibility)
        with self._lock:
            self._prune(time.monotonic())
            existing_preparing = next(
                (
                    existing
                    for existing in self._tickets.values()
                    if existing.status == "preparing"
                    and existing.source_key == source_key
                    and existing.compatibility is compatibility
                ),
                None,
            )
        if existing_preparing is not None:
            return self.refresh_preparing_ticket(existing_preparing)
        if metadata.get("can_direct_play") and not compatibility:
            playable, transcoded, mode, status, message = path, False, "direct", "ready", None
            ticket_key = source_key
        else:
            cached = self._cached_proxy(path, compatibility=compatibility)
            if cached is not None:
                playable, transcoded, mode, status, message = cached, True, "cached_proxy", "ready", None
                ticket_key = source_key
            else:
                playable, transcoded, mode = path, True, "preparing"
                with self._lock:
                    self._prune(time.monotonic())
                    if retry:
                        self._proxy_failures.pop(source_key, None)
                    for existing in self._tickets.values():
                        if (
                            existing.status == "preparing"
                            and existing.source_key == source_key
                            and existing.compatibility is compatibility
                        ):
                            return existing
                    failure_message = self._proxy_failures.get(source_key)
                ticket_key = source_key
                if _find_ffmpeg() is None:
                    mode, status = "error", "error"
                    message = "FFmpeg is not available to prepare seekable playback."
                elif failure_message is not None:
                    mode, status = "error", "error"
                    message = failure_message
                else:
                    status = "preparing"
                    message = "Preparing a seekable playback copy. Frame seeking remains available."
                    self._schedule_proxy(
                        path,
                        copy_video=(not compatibility and str(metadata.get("codec", "")).lower() == "h264"),
                        duration_seconds=float(metadata.get("duration_seconds") or 0.0),
                        compatibility=compatibility,
                    )
                    # A small proxy may finish before the ticket is returned.
                    cached = self._cached_proxy(path, compatibility=compatibility)
                    if cached is not None:
                        playable, transcoded, mode, status, message = cached, True, "cached_proxy", "ready", None
                    else:
                        with self._lock:
                            failure_message = self._proxy_failures.get(source_key)
                        if failure_message is not None:
                            mode, status, message = "error", "error", failure_message
        media_type = self._media_type_for_path(playable)
        token = secrets.token_urlsafe(32)
        entry = _MediaTicket(
            token,
            playable,
            media_type,
            transcoded,
            mode,
            status,
            message,
            source_path=path,
            source_key=ticket_key,
            compatibility=compatibility,
        )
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

    def refresh_preparing_ticket(self, entry: _MediaTicket) -> _MediaTicket:
        if entry.status != "preparing":
            return entry
        cached = self._cached_proxy(entry.source_path, compatibility=entry.compatibility)
        with self._lock:
            if entry.status != "preparing":
                return entry
            failure = self._proxy_failures.get(entry.source_key) if entry.source_key is not None else None
            if cached is not None:
                entry.file_path = cached
                entry.media_type = self._media_type_for_path(cached)
                entry.transcoded = True
                entry.mode = "cached_proxy"
                entry.status = "ready"
                entry.message = None
            elif failure is not None:
                entry.mode = "error"
                entry.status = "error"
                entry.message = failure
        return entry


_MEDIA_TICKETS = _MediaTicketStore()


def _safe_staged_upload_name(raw_header: str) -> str:
    decoded = unquote(raw_header).replace("\\", "/")
    basename = decoded.rsplit("/", 1)[-1]
    basename = "".join(
        char
        for char in basename
        if ord(char) >= 32 and ord(char) != 127 and char not in '<>:"/\\|?*'
    ).strip(" .")
    if not basename or basename in {".", ".."}:
        raise _PreviewFault(400, "invalid_upload_filename", "X-Nirmal-Filename must contain a supported local media filename.")
    suffix = Path(basename).suffix.casefold()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS and suffix not in SUPPORTED_STILL_IMAGE_EXTENSIONS:
        raise _PreviewFault(415, "unsupported_upload_type", "The staged upload must use a supported video or still-image extension.")
    if len(basename) > 200:
        stem = Path(basename).stem[: 200 - len(suffix)]
        basename = f"{stem}{suffix}"
    return basename


def _prune_staged_uploads(root: Path, *, preserve: Path | None = None) -> None:
    """Keep the newest staged files under bounded file-count and byte limits."""
    try:
        root.mkdir(parents=True, exist_ok=True)
        protected = {preserve.resolve(strict=False)} if preserve is not None else set()
        store = globals().get("_MEDIA_TICKETS")
        if store is not None:
            with store._lock:
                store._prune(time.monotonic())
                for entry in store._tickets.values():
                    if entry.source_path.parent.resolve(strict=False) == root.resolve(strict=False):
                        protected.add(entry.source_path.resolve(strict=False))
                    if entry.file_path.parent.resolve(strict=False) == root.resolve(strict=False):
                        protected.add(entry.file_path.resolve(strict=False))
        staged: list[tuple[Path, int, int]] = []
        for candidate in root.glob("upload-*"):
            try:
                if candidate.is_file():
                    stat = candidate.stat()
                    staged.append((candidate, int(stat.st_size), int(stat.st_mtime_ns)))
            except OSError:
                continue
        staged.sort(key=lambda item: item[2])
        total_bytes = sum(size for _path, size, _modified in staged)
        count = len(staged)
        for candidate, size, _modified in staged:
            if count <= MAX_STAGED_UPLOAD_FILES and total_bytes <= MAX_STAGED_UPLOAD_CACHE_BYTES:
                break
            if candidate.resolve(strict=False) in protected:
                continue
            try:
                candidate.unlink(missing_ok=True)
                count -= 1
                total_bytes -= size
            except OSError:
                continue
    except OSError:
        return


def _parse_byte_range(range_header: str | None, file_size: int) -> tuple[int, int] | None:
    if not range_header or file_size <= 0:
        return None
    match = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", range_header, flags=re.IGNORECASE)
    if not match:
        return None
    start_s, end_s = match.group(1), match.group(2)
    if not start_s and not end_s:
        return None
    if len(start_s) > 18 or len(end_s) > 18:
        return (-1, -1)
    if start_s:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1
    else:
        suffix_len = int(end_s)
        if suffix_len <= 0:
            return (-1, -1)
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
        command.extend(_ffmpeg_h264_encoder_args(ffmpeg, live=True)[0])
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


def _selected_upscale_model(requested: str, runtime: LocalRuntime | None = None) -> str:
    if requested != "auto":
        return requested
    return next(
        (
            candidate
            for candidate in ("fast.span", "fast.realplksr", "fast.realesrgan-x4plus")
            if _has_verified_upscale(candidate, runtime)
        ),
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


def _upscale(
    pixels: Any,
    model_id: str,
    av: Any,
    np: Any,
    torch: Any,
    *,
    runtime: LocalRuntime | None = None,
) -> Any:
    from nirmal.upscale.contract import FrameIdentity, StreamGeometry, WindowSpec

    height, width = pixels.shape[:2]
    roots = _upscale_roots(runtime)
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


def _has_verified_upscale(model_id: str, runtime: LocalRuntime | None = None) -> bool:
    try:
        from nirmal.upscale.registry import engine_status

        return any(engine_status(model_id, root).available for root in _upscale_roots(runtime))
    except Exception:
        return False


def _render_frame(
    body: _FrameBody,
    path: Path,
    *,
    manifest_path: str | Path | None = None,
    runtime: LocalRuntime | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    convert_settings: ConvertSettings | None = None
    if body.render_mode == "convert":
        try:
            convert_settings = ConvertSettings.model_validate(_normalize_convert_settings_dict(body.convert_settings))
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
        needs_demosaic = body.restore_general_enabled and (
            body.render_mode in {"demosaic", "demosaic_and_upscale"} or (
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
        active_coverage_boxes: list[tuple[int, int, int, int]] | None = None
        brush_mask: Any | None = None
        if needs_demosaic and body.coverage_mode is not None:
            active_coverage_boxes, brush_mask = _resolve_ws_coverage(prepared[1], body, selected_index)
            if body.coverage_mode in {"auto_spans", "manual_brush"} and not active_coverage_boxes:
                needs_demosaic = False

        if needs_demosaic:
            _CANCELLATIONS.check(body.request_id)
            mosaic_boxes = active_coverage_boxes or _detect_preview_demosaic_boxes(
                prepared[1],
                roi_box=body.roi_box,
                sensitivity=body.sensitivity,
            )
            if use_ltx_smudge_rescue:
                blur_boxes = _detect_preview_blur_boxes(
                    prepared[1], roi_box=body.roi_box, sensitivity=body.sensitivity
                )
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
                    mosaic_boxes = _detect_preview_blur_boxes(
                        prepared[1], roi_box=body.roi_box, sensitivity=body.sensitivity
                    )
                if body.restoration_model_id == "kiyo-v4":
                    with _acquire_gpu_lock(lambda: _CANCELLATIONS.check(body.request_id)):
                        rendered = _apply_localized_demosaic(
                            prepared,
                            boxes=mosaic_boxes,
                            restore_fn=lambda batch: _demosaic(
                                batch,
                                root=_restoration_root(runtime),
                                strength=body.restoration_strength,
                            ),
                            align_multiple=8,
                            max_crop_dim=None,
                            fallback_max_edge=None,
                            av=av,
                            np=np,
                            brush_mask=brush_mask,
                        )
                else:
                    rendered = _apply_localized_demosaic(
                        prepared,
                        boxes=mosaic_boxes,
                        restore_fn=lambda batch: _call_demosaic_ltx(
                            batch,
                            manifest_path=manifest_path,
                            runtime=runtime,
                            strength=body.restoration_strength,
                            cancel_event=cancel_event,
                            center_index_in_batch=1,
                        ),
                        align_multiple=32,
                        max_crop_dim=_LTX_PREVIEW_MAX_CROP_DIM,
                        fallback_max_edge=_LTX_PREVIEW_FALLBACK_MAX_EDGE,
                        av=av,
                        np=np,
                        brush_mask=brush_mask,
                    )
                _CANCELLATIONS.check(body.request_id)
                stages_applied.append(body.restoration_model_id)

        if active_coverage_boxes is None and body.coverage_mode is not None:
            active_coverage_boxes, brush_mask = _resolve_ws_coverage(rendered, body, selected_index)
        if body.coverage_mode == "manual_brush" and not active_coverage_boxes:
            needs_demosaic = False
            needs_deblur = False
            needs_face = False

        if needs_deblur and use_ltx_smudge_rescue and not smudge_rescue_done:
            _CANCELLATIONS.check(body.request_id)
            smudge_boxes = _detect_preview_blur_boxes(
                rendered, roi_box=body.roi_box, sensitivity=body.sensitivity
            )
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

        with _acquire_gpu_lock(lambda: _CANCELLATIONS.check(body.request_id)):
            if needs_deblur and not smudge_rescue_done:
                _CANCELLATIONS.check(body.request_id)
                rendered, blur_tag = _deblur_frame(
                    rendered,
                    backend=body.blur_backend,
                    roi_box=body.roi_box,
                    sensitivity=body.sensitivity,
                    runtime=runtime,
                )
                stages_applied.append(blur_tag)

            if needs_face:
                _CANCELLATIONS.check(body.request_id)
                rendered, face_tag = _restore_faces_frame(
                    rendered,
                    backend=body.face_backend,
                    roi_box=body.roi_box,
                    fidelity_weight=body.face_fidelity,
                    active_boxes=active_coverage_boxes,
                    brush_mask=brush_mask,
                    runtime=runtime,
                )
                stages_applied.append(face_tag)

            if needs_upscale:
                _CANCELLATIONS.check(body.request_id)
                try:
                    import torch
                except ImportError as exc:
                    raise RuntimeError("PyTorch is not installed in this runtime.") from exc
                selected_upscale = _selected_upscale_model(body.upscale_model_id, runtime)
                rendered = _upscale(rendered, selected_upscale, av, np, torch, runtime=runtime)
                if body.scale_factor is not None:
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
    except _InstantFrameCancelled as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise _PreviewFault(409, "preview_cancelled", "The preview request was cancelled.") from exc
        raise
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
                model_root=(runtime or _local_model_runtime(manifest_path)).subtitle_model_root(),
            )
            stages_applied.append(f"subtitle:{body.subtitle_checkpoint}")
            result.update(subtitle_text=subtitle_text, subtitle_language=subtitle_language, stages_applied=stages_applied)
        except _PreviewFault:
            raise
        except Exception as exc:
            if body.render_mode == "multi":
                result["subtitle_preview_error"] = _safe_render_error(exc)
            else:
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
    runtime: LocalRuntime | None = None,
) -> dict[str, Any]:
    request_id = body.request_id
    try:
        _CANCELLATIONS.check(request_id)
        key = _render_cache_key(body, path, manifest_path=manifest_path, runtime=runtime)
        cached = _RENDERED_FRAME_CACHE.get(key)
        if cached is not None:
            result = dict(cached)
            _CANCELLATIONS.check(request_id)
            result["cache_hit"] = True
            result["decode_ms"] = 0.0
            return result
        result = _render_frame(
            body,
            path,
            manifest_path=manifest_path,
            runtime=runtime,
            cancel_event=request_event,
        )
        if result.get("render_available") is not False:
            size = _estimate_result_bytes(result)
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
    ]
    coverage_mode: Literal["auto_spans", "manual_brush", "full_frame"]
    tiers: list[Literal[1, 2]] = Field(default_factory=lambda: [1, 2], min_length=1, max_length=2)
    temporal_window_frames: int = Field(
        default=DEFAULT_TEMPORAL_WINDOW_FRAMES,
        ge=1,
        le=MAX_TEMPORAL_WINDOW_FRAMES,
    )
    roi_box: list[float] | None = None
    convert_settings: dict[str, Any] | None = None
    subtitle_preview: dict[str, Any] | None = None
    manual_strokes: list[_ManualBrushStrokeBody] = Field(default_factory=list)
    restoration_model_id: Literal["kiyo-v4", "kiyo-ltx-v1.2"] = "kiyo-v4"
    restoration_strength: float = Field(default=1.05, ge=0.2, le=1.5)
    sensitivity: Literal["low", "normal", "balanced", "high", "aggressive"] | None = "balanced"
    restore_general_enabled: bool | None = True
    demosaic_enabled: bool | None = None
    performance_mode: Literal["turbo_trt", "balanced", "cinema"] | None = "balanced"
    blur_backend: str = "auto"
    face_identity: _FaceIdentityBody | None = None
    lora_modules: list[_LoraModuleBody] = Field(default_factory=list)
    upscale_model_id: str | None = None
    scale_factor: Literal[1.5, 2.0, 4.0] | None = None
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


try:
    from PIL import features as _pil_features

    _WEBP_AVAILABLE: bool = bool(_pil_features.check("webp"))
except Exception:
    _WEBP_AVAILABLE = False


def _encode_instant_frame_image(
    pixels: Any,
    *,
    prefer_webp: bool = True,
    lossless: bool = False,
) -> tuple[bytes, Literal["image/webp", "image/png"]]:
    """Encode an RGB uint8 frame to WebP (fast Tier-1 lossy / bit-exact Tier-2 lossless) via Pillow."""
    if prefer_webp and _WEBP_AVAILABLE:
        try:
            from PIL import Image

            buf = io.BytesIO()
            img = Image.fromarray(pixels, mode="RGB")
            if lossless:
                # In lossless WebP, quality=0 + method=0 is 100% mathematically bit-exact
                # while running ~10-13x faster (~53-90ms vs ~480-1170ms at 1080p).
                img.save(buf, format="WEBP", lossless=True, quality=0, method=0)
            else:
                img.save(buf, format="WEBP", quality=82, method=0)
            return buf.getvalue(), "image/webp"
        except Exception:
            pass
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(pixels, mode="RGB").save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), "image/png"
    except Exception:
        return _png_bytes(pixels), "image/png"


class _NamedSharedFile:
    """Thin buffered file wrapper exposing ``.name`` for PyAV container probing."""

    __slots__ = ("_fp", "name")

    def __init__(self, fp: Any, name: str) -> None:
        self._fp = fp
        self.name = name

    def read(self, size: int = -1) -> bytes:
        return self._fp.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fp.seek(offset, whence)

    def tell(self) -> int:
        return self._fp.tell()

    def close(self) -> None:
        self._fp.close()


def _open_shared_read_file(path: Path) -> _NamedSharedFile | None:
    """Open ``path`` on Windows with FILE_SHARE_DELETE so persistent decoding never locks user files."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import msvcrt

        k32 = ctypes.windll.kernel32
        k32.CreateFileW.restype = ctypes.c_void_p
        handle = k32.CreateFileW(
            str(path),
            0x80000000,  # GENERIC_READ
            0x00000001 | 0x00000002 | 0x00000004,  # FILE_SHARE_READ | WRITE | DELETE
            None,
            3,  # OPEN_EXISTING
            0x00000080 | 0x08000000,  # FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN
            None,
        )
        invalid = ctypes.c_void_p(-1).value
        if handle is None or handle == invalid:
            return None
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        fp = os.fdopen(fd, "rb", buffering=1024 * 1024)
        return _NamedSharedFile(fp, str(path))
    except Exception:
        return None


class _PersistentVideoDecoder:
    """Warm, multi-threaded PyAV decoder kept open across sequential scrubs and Tier 1 -> Tier 2."""

    MAX_SEQUENTIAL_FORWARD_GAP = 64
    LOOKBACK_CAPACITY = MAX_TEMPORAL_WINDOW_FRAMES * 2

    def __init__(self, path: Path, fingerprint: tuple[str, int, int], fallback_fps: float, av_mod: Any) -> None:
        self.path = path
        self.fingerprint = fingerprint
        self.av = av_mod
        self._shared_file: _NamedSharedFile | None = None
        self.container: Any = None
        self.stream: Any = None
        self.frame_iter: Any = None
        self.stream_fps: float = fallback_fps
        self.origin_seconds: float = 0.0
        self.origin_calibrated: bool = False
        self.last_decoded_idx: int | None = None
        self.fallback_counter: int = 0
        self.eof_reached: bool = False
        self.lookback: OrderedDict[int, tuple[float | None, Any]] = OrderedDict()
        self._open(fallback_fps)

    def _open(self, fallback_fps: float) -> None:
        opened_file = _open_shared_read_file(self.path)
        try:
            if opened_file is not None:
                try:
                    self.container = self.av.open(opened_file, mode="r")
                    self._shared_file = opened_file
                except Exception:
                    with contextlib.suppress(Exception):
                        opened_file.close()
                    self._shared_file = None
                    self.container = self.av.open(str(self.path), mode="r")
            else:
                self.container = self.av.open(str(self.path), mode="r")
            stream = _select_primary_video_stream(self.container)
            if stream is None:
                self.close()
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
            self.stream = stream
            _enable_mt_decode(self.stream)
            self.stream_fps = _rate(self.stream) or fallback_fps
            self.origin_seconds = _stream_origin_seconds(self.stream, self.container, self.av)
            self.frame_iter = iter(self.container.decode(self.stream))
            self.last_decoded_idx = None
            self.fallback_counter = 0
            self.eof_reached = False
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.frame_iter = None
        self.lookback.clear()
        self.last_decoded_idx = None
        self.eof_reached = False
        if self.container is not None:
            with contextlib.suppress(Exception):
                self.container.close()
            self.container = None
        if self._shared_file is not None:
            with contextlib.suppress(Exception):
                self._shared_file.close()
            self._shared_file = None
        self.stream = None

    def remember_raw(self, idx: int, sec: float | None, av_frame: Any) -> None:
        self.lookback.pop(idx, None)
        self.lookback[idx] = (sec, av_frame)
        while len(self.lookback) > self.LOOKBACK_CAPACITY:
            self.lookback.popitem(last=False)

    def get_raw(self, idx: int) -> tuple[float | None, Any] | None:
        entry = self.lookback.get(idx)
        if entry is not None:
            self.lookback.move_to_end(idx)
        return entry

    def reset_to_start(self) -> None:
        """Reset stream cleanly to frame 0 (preferring container seek(0), reopening on error)."""
        try:
            self.container.seek(0, backward=True, any_frame=False)
            self.frame_iter = iter(self.container.decode(self.stream))
            self.last_decoded_idx = None
            self.fallback_counter = 0
            self.eof_reached = False
            return
        except Exception:
            pass
        fps = self.stream_fps
        self.close()
        self._open(fps)

    def seek_to_seconds(self, target_sec: float, *, use_container_tb: bool, seek_idx_hint: int) -> bool:
        try:
            if target_sec <= 0.0:
                self.reset_to_start()
                return True
            if not use_container_tb and getattr(self.stream, "time_base", None) is not None:
                raw_offset = round((self.origin_seconds + target_sec) / float(self.stream.time_base))
                self.container.seek(raw_offset, stream=self.stream, backward=True, any_frame=False)
            else:
                c_tb = getattr(self.av, "time_base", 1_000_000) or 1_000_000
                c_offset = max(0, int(round((self.origin_seconds + target_sec) * float(c_tb))))
                self.container.seek(c_offset, backward=True, any_frame=False)
            self.frame_iter = iter(self.container.decode(self.stream))
            self.last_decoded_idx = None
            self.fallback_counter = seek_idx_hint
            self.eof_reached = False
            return True
        except Exception:
            return False

    def next_frame(self, frame_count: int) -> tuple[int, float | None, Any] | None:
        if self.frame_iter is None or self.eof_reached:
            return None
        try:
            av_frame = next(self.frame_iter)
        except StopIteration:
            self.eof_reached = True
            return None
        sec = _frame_seconds(av_frame, self.stream, origin_seconds=self.origin_seconds)
        if sec is not None:
            # If stream started from frame 0 and the very first decodable frame has a positive
            # PTS offset (e.g. unset stream.start_time, edit-list dwell, or dropped leading non-IDR),
            # calibrate origin_seconds so frame 0 aligns cleanly with the first real decoded frame.
            if (
                not self.origin_calibrated
                and self.last_decoded_idx is None
                and self.fallback_counter == 0
                and sec > (1.5 / max(1.0, self.stream_fps))
                and getattr(self.stream, "start_time", None) is None
            ):
                self.origin_seconds += sec
                sec = 0.0
            self.origin_calibrated = True
            idx = max(0, min(frame_count - 1, int(round(sec * self.stream_fps))))
        else:
            idx = min(frame_count - 1, self.fallback_counter)
        self.fallback_counter += 1
        self.last_decoded_idx = idx
        self.remember_raw(idx, sec, av_frame)
        return idx, sec, av_frame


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
        self._decoder_lock = threading.RLock()
        self._decoder: _PersistentVideoDecoder | None = None
        self._fingerprint: tuple[str, int, int] | None = None
        self._frames: OrderedDict[int, Any] = OrderedDict()
        self._timestamps: dict[int, float | None] = {}
        self._total_bytes = 0
        self.decode_calls = 0

    def close_decoder(self) -> None:
        with self._decoder_lock:
            if self._decoder is not None:
                self._decoder.close()
                self._decoder = None

    def clear(self) -> int:
        self.close_decoder()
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

        # Snapshot cached frames while holding the lock. Only copy once when assembling output.
        cached_snapshot: dict[int, tuple[Any, float | None]] = {}
        with self._lock:
            if self._fingerprint == fingerprint:
                for idx in desired_indices:
                    frame = self._frames.get(idx)
                    if frame is not None:
                        cached_snapshot[idx] = (frame, self._timestamps.get(idx))
                        self._frames.move_to_end(idx)
        missing = [idx for idx in desired_indices if idx not in cached_snapshot]
        if not missing:
            frames_out = [cached_snapshot[idx][0].copy() for idx in desired_indices]
            center_pos = desired_indices.index(center_index)
            return (
                frames_out[center_pos],
                frames_out,
                center_pos,
                center_index,
                cached_snapshot[center_index][1],
                desired_indices,
                True,
            )

        av = _require_av()
        with self._lock:
            self.decode_calls += 1

        decoded_map: dict[int, tuple[Any, float | None]] = {}
        with self._decoder_lock:
            try:
                if self._decoder is None or self._decoder.fingerprint != fingerprint:
                    if self._decoder is not None:
                        self._decoder.close()
                    self._decoder = _PersistentVideoDecoder(path, fingerprint, fps, av)
                dec = self._decoder

                # Fast path: pull any missing frames already sitting in the persistent raw lookback
                # buffer (e.g., Tier 1 -> Tier 2 expansion or short backward scrub = 0 re-decodes).
                still_missing: list[int] = []
                for idx in missing:
                    raw = dec.get_raw(idx)
                    if raw is not None:
                        sec, raw_frame = raw
                        rgb = _rgb_array(raw_frame, av, np)
                        decoded_map[idx] = (rgb, sec)
                        self.put(fingerprint, idx, rgb, sec, anchor_index=center_index)
                    else:
                        still_missing.append(idx)

                if still_missing:
                    seek_start = min(still_missing)
                    need_set = set(still_missing)
                    stream_fps = dec.stream_fps or fps

                    best_before: tuple[int, float | None, Any] | None = None
                    first_after: tuple[int, float | None, Any] | None = None

                    def _process_frame(item: tuple[int, float | None, Any]) -> str:
                        nonlocal best_before, first_after
                        idx, sec, av_frame = item
                        if idx < start_idx:
                            if best_before is None or idx >= best_before[0]:
                                best_before = (idx, sec, av_frame)
                            return "continue"
                        if start_idx <= idx <= end_idx:
                            if idx not in decoded_map and idx not in cached_snapshot:
                                rgb = _rgb_array(av_frame, av, np)
                                decoded_map[idx] = (rgb, sec)
                                self.put(fingerprint, idx, rgb, sec, anchor_index=center_index)
                                need_set.discard(idx)
                            if not need_set:
                                return "done"
                            return "continue"
                        # idx > end_idx
                        if first_after is None or idx < first_after[0]:
                            first_after = (idx, sec, av_frame)
                        if (
                            center_index in decoded_map
                            or center_index in cached_snapshot
                            or self.get(fingerprint, center_index) is not None
                        ):
                            return "done"
                        if idx > end_idx + 4:
                            return "past"
                        return "continue"

                    def _scan(first_item: tuple[int, float | None, Any] | None = None) -> None:
                        if first_item is not None:
                            cancel_check()
                            if _process_frame(first_item) in ("done", "past"):
                                return
                        while True:
                            cancel_check()
                            nxt = dec.next_frame(frame_count)
                            if nxt is None:
                                break
                            if _process_frame(nxt) in ("done", "past"):
                                break

                    # Decide whether we can continue sequentially from the warm open decoder (0 seek!)
                    can_continue_seq = (
                        not dec.eof_reached
                        and dec.last_decoded_idx is not None
                        and dec.last_decoded_idx < seek_start
                        and (seek_start - dec.last_decoded_idx) <= dec.MAX_SEQUENTIAL_FORWARD_GAP
                    )

                    if can_continue_seq:
                        _scan()
                    elif seek_start == 0:
                        if dec.last_decoded_idx is not None or dec.eof_reached:
                            dec.reset_to_start()
                        _scan()
                    else:
                        seek_sec = seek_start / stream_fps
                        # Attempt 1: exact signed stream seek; check first decoded frame for overshoot.
                        landed_first: tuple[int, float | None, Any] | None = None
                        if dec.seek_to_seconds(seek_sec, use_container_tb=False, seek_idx_hint=seek_start):
                            cancel_check()
                            landed_first = dec.next_frame(frame_count)

                        overshot = landed_first is None or landed_first[0] > end_idx
                        if overshot:
                            # Attempt 2+: exponential container-timebase backoff (recovers MPEG-TS,
                            # unindexed MKV/FLV/VOB, and sparse-keyframe forward seek jumps).
                            for back_sec in (2.0, 8.0, 30.0, seek_sec + 1.0):
                                cancel_check()
                                target_back = max(0.0, seek_sec - back_sec)
                                hint_idx = max(0, int(round(target_back * stream_fps)))
                                ok = dec.seek_to_seconds(target_back, use_container_tb=True, seek_idx_hint=hint_idx)
                                if not ok:
                                    continue
                                cand = dec.next_frame(frame_count)
                                if cand is not None:
                                    landed_first = cand
                                    if cand[0] <= start_idx or target_back <= 0.0:
                                        break
                        _scan(landed_first)

                        # Final safety net: if a corrupted seek still missed the window with no
                        # pre-window frame seen, scan cleanly once from the beginning of the stream.
                        if not decoded_map and best_before is None:
                            cancel_check()
                            dec.reset_to_start()
                            first_after = None
                            _scan()

                    # VFR gaps, delayed first keyframes, or container-duration overestimates past
                    # video EOF still have real bracketing video frames — use nearest neighbor(s)
                    # instead of falsely failing with frame_out_of_range.
                    if not decoded_map and not cached_snapshot:
                        fallback_candidates: list[tuple[int, float | None, Any]] = []
                        if best_before is not None:
                            fallback_candidates.append(best_before)
                        if first_after is not None:
                            fallback_candidates.append(first_after)
                        if fallback_candidates:
                            chosen = min(
                                fallback_candidates,
                                key=lambda item: (abs(item[0] - center_index), 0 if item[0] <= center_index else 1),
                            )
                            rgb = _rgb_array(chosen[2], av, np)
                            decoded_map[center_index] = (rgb, chosen[1])
                            self.put(fingerprint, center_index, rgb, chosen[1], anchor_index=center_index)
            except (_PreviewFault, _InstantFrameCancelled):
                raise
            except Exception as exc:
                if self._decoder is not None:
                    self._decoder.close()
                    self._decoder = None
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
            elif idx in cached_snapshot:
                assembled[idx] = cached_snapshot[idx]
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
    """Persistent warm VRAM preview engines shared across Instant Frame requests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.ring_buffer = _NativeTemporalRingBuffer(max_frames=MAX_TEMPORAL_WINDOW_FRAMES)
        self._gpu_preflight: dict[str, Any] | None = None
        self._kiyo_v4_key: tuple[str, str, int] | None = None
        self._kiyo_v4_client: Any = None
        self._ltx_key: tuple[str, str, int] | None = None
        self._ltx_client: Any = None
        self._ltx_daemon: Any = None
        self._blur_key: tuple[str, str, tuple[str, ...], int] | None = None
        self._blur_client: Any = None
        self._face_key: tuple[str, str, float, tuple[str, ...], int] | None = None
        self._face_client: Any = None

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

    def kiyo_v4_client(self, root: Path, device: str, cls: Any, factory: Callable[[], Any]) -> Any:
        key = (os.path.normcase(str(root.resolve(strict=False))), str(device), id(cls))
        stale: Any = None
        with self._lock:
            if self._kiyo_v4_client is not None and self._kiyo_v4_key == key:
                return self._kiyo_v4_client
            stale = self._kiyo_v4_client
            self._kiyo_v4_client = None
            self._kiyo_v4_key = None
        _close_engine(stale)
        created = factory()
        with self._lock:
            if self._kiyo_v4_client is not None:
                _close_engine(self._kiyo_v4_client)
            self._kiyo_v4_key = key
            self._kiyo_v4_client = created
            return created

    def evict_kiyo_v4(self) -> None:
        with self._lock:
            stale = self._kiyo_v4_client
            self._kiyo_v4_client = None
            self._kiyo_v4_key = None
        _close_engine(stale)

    def _daemon_is_alive(self, daemon: Any) -> bool:
        if daemon is None:
            return False
        proc = getattr(daemon, "_process", None)
        if proc is not None:
            return proc.poll() is None
        return True

    def ltx_daemon(self, root: str | Path, python_executable: str, client: Any) -> Any:
        key = (
            os.path.normcase(str(Path(root).resolve(strict=False))),
            os.path.normcase(str(python_executable)),
            id(type(client)),
        )
        stale: Any = None
        with self._lock:
            if self._ltx_daemon is not None and self._ltx_key == key and self._daemon_is_alive(self._ltx_daemon):
                return self._ltx_daemon
            stale = self._ltx_daemon
            self._ltx_daemon = None
            self._ltx_client = None
            self._ltx_key = None
        if stale is not None:
            self._close_ltx_daemon(stale)
        daemon = client.persistent_session()
        enter = getattr(daemon, "__enter__", None)
        if callable(enter):
            enter()
        with self._lock:
            if self._ltx_daemon is not None:
                self._close_ltx_daemon(self._ltx_daemon)
            self._ltx_key = key
            self._ltx_client = client
            self._ltx_daemon = daemon
            return daemon

    def active_ltx_daemon(self) -> Any | None:
        with self._lock:
            if self._ltx_daemon is not None and self._daemon_is_alive(self._ltx_daemon):
                return self._ltx_daemon
            return None

    def evict_ltx_daemon(self) -> None:
        with self._lock:
            stale = self._ltx_daemon
            self._ltx_daemon = None
            self._ltx_client = None
            self._ltx_key = None
        if stale is not None:
            self._close_ltx_daemon(stale)

    @staticmethod
    def _close_ltx_daemon(daemon: Any) -> None:
        exit_fn = getattr(daemon, "__exit__", None)
        if callable(exit_fn):
            try:
                exit_fn(None, None, None)
                return
            except Exception:
                logger.debug("Ignoring LTX daemon __exit__ error", exc_info=True)
        _close_engine(daemon)

    def blur_client(self, backend: str, device: str, roots: list[Path], cls: Any, factory: Callable[[], Any]) -> Any:
        root_keys = tuple(os.path.normcase(str(r.resolve(strict=False))) for r in roots)
        key = (str(backend), str(device), root_keys, id(cls))
        stale: Any = None
        with self._lock:
            if (
                self._blur_client is not None
                and self._blur_key == key
                and not getattr(self._blur_client, "_closed", False)
            ):
                return self._blur_client
            stale = self._blur_client
            self._blur_client = None
            self._blur_key = None
        _close_engine(stale)
        created = factory()
        with self._lock:
            if self._blur_client is not None:
                _close_engine(self._blur_client)
            self._blur_key = key
            self._blur_client = created
            return created

    def evict_blur(self) -> None:
        with self._lock:
            stale = self._blur_client
            self._blur_client = None
            self._blur_key = None
        _close_engine(stale)

    def face_client(
        self,
        backend: str,
        device: str,
        fidelity_weight: float,
        roots: list[Path],
        cls: Any,
        factory: Callable[[], Any],
    ) -> Any:
        root_keys = tuple(os.path.normcase(str(r.resolve(strict=False))) for r in roots)
        key = (str(backend), str(device), round(float(fidelity_weight), 4), root_keys, id(cls))
        stale: Any = None
        with self._lock:
            if (
                self._face_client is not None
                and self._face_key == key
                and not getattr(self._face_client, "_closed", False)
            ):
                return self._face_client
            stale = self._face_client
            self._face_client = None
            self._face_key = None
        _close_engine(stale)
        created = factory()
        with self._lock:
            if self._face_client is not None:
                _close_engine(self._face_client)
            self._face_key = key
            self._face_client = created
            return created

    def evict_face(self) -> None:
        with self._lock:
            stale = self._face_client
            self._face_client = None
            self._face_key = None
        _close_engine(stale)

    def unload(self) -> int:
        with self._lock:
            cleared = self.ring_buffer.clear()
            self._gpu_preflight = None
            kiyo = self._kiyo_v4_client
            ltx = self._ltx_daemon
            blur = self._blur_client
            face = self._face_client
            self._kiyo_v4_client = None
            self._kiyo_v4_key = None
            self._ltx_daemon = None
            self._ltx_client = None
            self._ltx_key = None
            self._blur_client = None
            self._blur_key = None
            self._face_client = None
            self._face_key = None
        if ltx is not None:
            self._close_ltx_daemon(ltx)
        _close_engine(kiyo)
        _close_engine(blur)
        _close_engine(face)
        _collect_cuda()
        return cleared

    def close(self) -> int:
        return self.unload()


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


def _resolve_ws_coverage_with_masks(
    frame: Any,
    request: _InstantFrameWsRequest,
    selected_index: int,
    *,
    window_frames: list[Any] | None = None,
    window_indices: list[int] | None = None,
    runtime: LocalRuntime | None = None,
    ltx_daemon: Any = None,
) -> tuple[list[tuple[int, int, int, int]], list[Any | None], Any | None, str]:
    """Resolve active pixel ROI boxes, optional RF-DETR masks, optional brush mask, and detector source."""
    import numpy as np

    h, w = int(frame.shape[0]), int(frame.shape[1])
    if request.coverage_mode == "full_frame":
        return [(0, 0, w, h)], [None], None, "full_frame"

    if request.coverage_mode == "manual_brush":
        if request.manual_strokes:
            from nirmal.scanner.grouping import (
                propagate_brush_bbox,
                propagate_brush_optical_flow,
                rasterize_brush_strokes_mask,
            )
            from nirmal.scanner.types import Box

            frame_map = {
                int(index): pixels
                for index, pixels in zip(window_indices or (), window_frames or ())
            }
            stroke_dicts: list[dict[str, Any]] = []
            for stroke in request.manual_strokes:
                raw = stroke.model_dump(mode="python")
                anchor_index = int(raw["frame_index"])
                start_frame = anchor_index if raw.get("start_frame") is None else int(raw["start_frame"])
                end_frame = anchor_index if raw.get("end_frame") is None else int(raw["end_frame"])
                if not start_frame <= selected_index <= end_frame:
                    continue
                if raw["propagate_mode"] == "none":
                    explicitly_ranged = raw.get("start_frame") is not None or raw.get("end_frame") is not None
                    if selected_index != anchor_index and not explicitly_ranged:
                        continue
                    propagated = dict(raw)
                else:
                    points_px = [
                        (float(nx) * w, float(ny) * h)
                        for nx, ny in raw["points"]
                    ]
                    radius = float(raw["radius_px"])
                    anchor_box = Box(
                        max(0.0, min(x for x, _ in points_px) - radius),
                        max(0.0, min(y for _, y in points_px) - radius),
                        min(float(w), max(x for x, _ in points_px) + radius),
                        min(float(h), max(y for _, y in points_px) + radius),
                    ).clamped(w, h)
                    if raw["propagate_mode"] == "bbox_track":
                        tracked = propagate_brush_bbox(
                            anchor_box,
                            start_frame,
                            end_frame,
                            anchor_index,
                            frame_width=w,
                            frame_height=h,
                        )
                    else:
                        tracked = propagate_brush_optical_flow(
                            anchor_box,
                            anchor_index,
                            start_frame,
                            end_frame,
                            frames=frame_map,
                            frame_width=w,
                            frame_height=h,
                        )
                    target_box = tracked.get(selected_index)
                    if target_box is None:
                        continue
                    dx, dy = target_box.x0 - anchor_box.x0, target_box.y0 - anchor_box.y0
                    propagated = dict(raw)
                    propagated["points"] = [
                        (
                            max(0.0, min(1.0, (float(nx) * w + dx) / max(1, w))),
                            max(0.0, min(1.0, (float(ny) * h + dy) / max(1, h))),
                        )
                        for nx, ny in raw["points"]
                    ]
                propagated["frame_index"] = selected_index
                propagated["start_frame"] = selected_index
                propagated["end_frame"] = selected_index
                propagated["propagate_mode"] = "none"
                stroke_dicts.append(propagated)

            mask = rasterize_brush_strokes_mask(stroke_dicts, w, h, frame_index=selected_index)
            ys, xs = np.nonzero(mask)
            if ys.size > 0:
                box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                return [box], [None], mask, "manual_brush"
        return [], [], None, "manual_brush"

    # coverage_mode == "auto_spans"
    if request.roi_box is not None:
        return [_roi_box_to_pixels(request.roi_box, w, h)], [None], None, "roi_box"
    if request.render_mode in {"original", "convert", "subtitle", "upscale"}:
        return [], [], None, "none"
    sensitivity = request.sensitivity or "balanced"
    if request.render_mode == "deblur":
        blur_boxes = _detect_preview_blur_boxes(frame, roi_box=None, sensitivity=sensitivity)
        return blur_boxes, [None] * len(blur_boxes), None, ("cpu_blur_boxes" if blur_boxes else "none")
    boxes, masks, source = _detect_preview_demosaic_regions(
        frame,
        roi_box=None,
        sensitivity=sensitivity,
        runtime=runtime,
        ltx_daemon=ltx_daemon,
    )
    if not boxes and request.render_mode in {"multi", "demosaic", "demosaic_and_upscale"}:
        blur_boxes = _detect_preview_blur_boxes(frame, roi_box=None, sensitivity=sensitivity)
        return blur_boxes, [None] * len(blur_boxes), None, ("cpu_blur_boxes" if blur_boxes else "none")
    return boxes, masks, None, source


def _resolve_ws_coverage(
    frame: Any,
    request: _InstantFrameWsRequest,
    selected_index: int,
    *,
    window_frames: list[Any] | None = None,
    window_indices: list[int] | None = None,
) -> tuple[list[tuple[int, int, int, int]], Any | None]:
    """Resolve active pixel ROI boxes and optional brush mask for ``coverage_mode``."""
    boxes, _masks, brush_mask, _source = _resolve_ws_coverage_with_masks(
        frame,
        request,
        selected_index,
        window_frames=window_frames,
        window_indices=window_indices,
    )
    return boxes, brush_mask


def _composite_ws_roi_with_feather(
    source_rgb: Any,
    restored_crop: Any,
    crop_rect: Any,
    active_boxes: list[tuple[int, int, int, int]],
    *,
    brush_mask: Any | None = None,
    region_masks: list[Any | None] | None = None,
    use_cuda: bool = False,
) -> Any:
    """Blend ``restored_crop`` strictly into ``out[y0:y1, x0:x1]`` on CPU with optional RF-DETR masks."""
    del use_cuda  # Full-frame CUDA upload/download is slower than direct CPU slice compositing.
    import numpy as np
    from nirmal.restore.roi import (
        _polygon_feather_alpha,
        build_feather_mask,
        composite_crop_into_frame,
    )
    from nirmal.restore.types import CropRect

    h, w = int(source_rgb.shape[0]), int(source_rgb.shape[1])
    crop_rects = tuple(CropRect(x0, y0, x1, y1) for (x0, y0, x1, y1) in active_boxes)
    alpha = build_feather_mask(
        crop_rect,
        crop_rects,
        frame_width=w,
        frame_height=h,
        feather_px=16,
        mode="raised_cosine",
    )
    if brush_mask is not None:
        local_brush = brush_mask[crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1]
        brush_alpha = _polygon_feather_alpha(np, local_brush, feather_px=12)[..., None]
        alpha = np.minimum(alpha, brush_alpha).astype(np.float32)

    valid_masks = [m for m in (region_masks or ()) if m is not None]
    if valid_masks:
        seg_union: Any | None = None
        for raw_mask in valid_masks:
            resized = _resize_mask_to_crop(
                raw_mask,
                crop_rect,
                frame_width=w,
                frame_height=h,
                np=np,
            )
            if resized is None:
                continue
            if seg_union is None:
                seg_union = resized
            else:
                np.maximum(seg_union, resized, out=seg_union)
        if seg_union is not None:
            alpha = (alpha * seg_union[..., None]).astype(np.float32)

    return composite_crop_into_frame(source_rgb, restored_crop, crop_rect, alpha)


def _select_centered_triplet(window_frames: list[Any], center_pos: int) -> list[Any]:
    if not window_frames:
        raise RuntimeError("Empty temporal window.")
    prev_f = window_frames[max(0, center_pos - 1)]
    curr_f = window_frames[center_pos]
    next_f = window_frames[min(len(window_frames) - 1, center_pos + 1)]
    return [prev_f, curr_f, next_f]


def _fast_ws_prior_demosaic_rescue(
    frames: list[Any],
    *,
    center_index: int,
    active_boxes: list[tuple[int, int, int, int]],
    strength: float,
) -> Any:
    """Apply the deterministic prior-demosaic re-anchor pass to one temporal crop."""
    import numpy as np
    from nirmal.engines.prior_demosaic_rescue import apply_guided_reanchor_grid

    stack = np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.uint8)
    _, height, width, _ = stack.shape
    mask = np.zeros((height, width), dtype=np.float32)
    if active_boxes:
        for x0, y0, x1, y1 in active_boxes:
            mask[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)] = 1.0
    else:
        mask.fill(1.0)
    result = apply_guided_reanchor_grid(
        stack,
        np.repeat(mask[None, ...], len(frames), axis=0),
        strength=min(1.40, max(0.50, float(strength))),
    )
    return np.ascontiguousarray(result.anchored_crops[center_index], dtype=np.uint8)


def _identity_lock_ws_frame(
    pixels: Any,
    *,
    request: _InstantFrameWsRequest,
    selected_index: int,
    source_path: Path,
    media_kind: Literal["video", "image"],
    runtime: LocalRuntime | None,
) -> Any:
    face_cfg = request.face_identity
    if face_cfg is None or not face_cfg.face_identity_lock_enabled:
        return pixels
    if not face_cfg.allow_non_commercial_identity_models:
        raise _PreviewFault(
            409,
            "non_commercial_acceptance_required",
            "Accept the local identity model terms before enabling Face Identity Lock.",
        )

    import numpy as np
    from nirmal.engines.face_identity import FaceIdentityConfig, FaceIdentityLocker

    active_runtime = runtime or _local_model_runtime()
    roots = [Path(root) for root in active_runtime.restoration_roots()]

    def model_path(*filenames: str) -> Path | None:
        for filename in filenames:
            for root in roots:
                for candidate in (root / "specialists" / filename, root / "buffalo_l" / filename, root / filename):
                    if candidate.is_file() and not candidate.is_symlink():
                        return candidate.resolve(strict=True)
        return None

    reference_path: Path | None = None
    if face_cfg.reference_face_path is not None:
        raw_reference = face_cfg.reference_face_path
        if any(part == ".." for part in re.split(r"[\\/]", raw_reference)):
            raise _PreviewFault(400, "invalid_reference_face", "Reference face paths cannot contain traversal components.")
        candidate = Path(raw_reference).expanduser()
        if not candidate.is_absolute() or candidate.is_symlink():
            raise _PreviewFault(400, "invalid_reference_face", "The reference face must be an absolute local image path.")
        try:
            reference_path = candidate.resolve(strict=True)
            if (
                not reference_path.is_file()
                or reference_path.suffix.casefold() not in REFERENCE_FACE_EXTENSIONS
                or reference_path.stat().st_size > REFERENCE_FACE_MAX_BYTES
            ):
                raise ValueError("reference face is not an allowed local image")
        except (OSError, ValueError):
            raise _PreviewFault(400, "invalid_reference_face", "The reference face is not a valid local image file.") from None

    locker: Any = None
    try:
        locker = FaceIdentityLocker(
            FaceIdentityConfig(
                swapper_backend="hyperswap_1a_256",
                allow_non_commercial_identity_models=True,
                model_dir=(roots[0] / "specialists") if roots else None,
                detection_model_path=model_path("face_detection_yunet_2023mar.onnx", "scrfd_34g_gnkps.onnx", "det_10g.onnx"),
                arcface_model_path=model_path("arcface_w600k_r50.onnx", "w600k_r50.onnx"),
                swapper_model_path=model_path("hyperswap_1a_256.onnx"),
                xseg_model_path=model_path("xseg_3.onnx", "xseg_2.onnx", "xseg.onnx"),
                reference_frame_index=0 if face_cfg.reference_frame_index is not None else None,
                face_fidelity=float(face_cfg.fidelity),
            )
        )
        if reference_path is not None:
            locker.select_anchor([pixels], reference_face_path=reference_path)
        elif face_cfg.reference_frame_index is not None:
            reference_index = int(face_cfg.reference_frame_index)
            if media_kind == "image" and reference_index != 0:
                raise _PreviewFault(400, "frame_out_of_range", "Still images only contain reference_frame_index 0.")
            if media_kind == "image":
                reference_rgb = pixels
            else:
                reference_frame, _context, _actual_index, _timestamp = _decode_by_index(source_path, reference_index)
                reference_rgb = _rgb_array(reference_frame, _require_av(), np)
            locker.select_anchor([reference_rgb], reference_frame_index=0)
        else:
            return locker.process_frames([pixels])[0]
        return locker.process_frame(pixels, frame_index=selected_index)
    except (ModuleNotFoundError, ImportError, FileNotFoundError):
        restored, _tag = _restore_faces_frame(
            pixels,
            backend=face_cfg.face_backend,
            roi_box=None if request.coverage_mode == "full_frame" else request.roi_box,
            fidelity_weight=float(face_cfg.fidelity),
        )
        return restored
    finally:
        if locker is not None:
            locker.close()


def _render_ws_subtitle_preview(
    pixels: Any,
    *,
    request: _InstantFrameWsRequest,
    selected_index: int,
    source_path: Path,
    media_kind: Literal["video", "image"],
    runtime: LocalRuntime | None,
    status_out: dict[str, Any] | None = None,
) -> Any:
    settings = request.subtitle_preview or {}
    if settings.get("enabled") is False:
        if status_out is not None:
            status_out["subtitle_status"] = "disabled"
        return pixels

    text_value = settings.get("text")
    subtitle_text = text_value.strip() if isinstance(text_value, str) else ""
    if not subtitle_text and media_kind == "video":
        checkpoint = settings.get("checkpoint", "faster-whisper-small")
        if checkpoint not in {
            "faster-whisper-tiny",
            "faster-whisper-base",
            "faster-whisper-small",
            "faster-whisper-medium",
            "faster-whisper-large-v3-turbo",
        }:
            checkpoint = "faster-whisper-small"
        task = settings.get("task", "transcribe")
        if task not in {"transcribe", "translate"}:
            task = "transcribe"
        timestamp = request.timestamp_seconds
        if timestamp is None:
            try:
                metadata = _MEDIA_TICKETS.metadata_for(source_path)
                fps = float(metadata.get("fps") or 0.0)
                timestamp = selected_index / fps if fps > 0.0 else 0.0
            except Exception:
                timestamp = 0.0
        try:
            active_runtime = runtime or _local_model_runtime()
            subtitle_text, _language = _preview_subtitle_at(
                source_path,
                timestamp_seconds=max(0.0, float(timestamp)),
                checkpoint=checkpoint,
                task=task,
                model_root=active_runtime.subtitle_model_root(),
            )
        except Exception as exc:
            detail = str(exc).strip()
            lowered = detail.casefold()
            is_missing_model = isinstance(exc, FileNotFoundError) or any(
                token in lowered
                for token in ("weight", "checkpoint", "model_missing", "not found", "missing", "unavailable")
            )
            if request.render_mode == "subtitle" and is_missing_model:
                raise _PreviewFault(
                    503,
                    "subtitle_weights_missing",
                    f"Subtitle Whisper checkpoint ({checkpoint}) is missing. Download it in Model Hub.",
                ) from exc
            if status_out is not None:
                status_out["subtitle_status"] = "weights_missing" if is_missing_model else "unavailable"
                status_out["preview_note"] = (
                    f"Subtitle checkpoint ({checkpoint}) is missing. Download it in Model Hub."
                    if is_missing_model
                    else f"Subtitle preview unavailable: {detail[:180] or type(exc).__name__}"
                )
            return pixels
    if not subtitle_text:
        if status_out is not None:
            status_out["subtitle_status"] = "no_speech"
            status_out["preview_note"] = "No speech detected around this timestamp."
        return pixels

    try:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        image = Image.fromarray(np.ascontiguousarray(pixels, dtype=np.uint8), mode="RGB")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        width = int(image.width)
        lines = textwrap.wrap(subtitle_text[:1000], width=max(12, min(120, width // 9)))[:4]
        caption = "\n".join(lines)
        bounds = draw.multiline_textbbox((0, 0), caption, font=font, spacing=4, stroke_width=2)
        caption_width, caption_height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        x = max(8, (image.width - caption_width) // 2)
        y = max(8, image.height - caption_height - max(12, image.height // 24))
        draw.multiline_text(
            (x, y),
            caption,
            font=font,
            fill=(255, 255, 255),
            spacing=4,
            align="center",
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
        if status_out is not None:
            status_out["subtitle_status"] = "ok"
        return np.ascontiguousarray(np.asarray(image), dtype=np.uint8)
    except Exception:
        return pixels


def _run_native_ws_specialist_pass(
    *,
    tier: Literal[1, 2],
    center_frame: Any,
    window_frames: list[Any],
    window_indices: list[int] | None = None,
    media_kind: Literal["video", "image"] | None = None,
    center_pos: int,
    selected_index: int,
    request: _InstantFrameWsRequest,
    manifest_path: str | Path | None,
    runtime: LocalRuntime | None = None,
    cancel_event: threading.Event,
    cancel_check: Callable[[], None],
    use_cuda: bool,
    precomputed_coverage: tuple[list[tuple[int, int, int, int]], list[Any | None], Any | None, str] | None = None,
    meta_out: dict[str, Any] | None = None,
) -> tuple[Any, int]:
    """Execute Tier 1 or Tier 2 using native 1:1 frame and temporal context."""
    import numpy as np
    from nirmal.restore.roi import compute_window_crop_rect
    from nirmal.restore.types import CropRect

    cancel_check()
    mode = request.render_mode
    if mode == "original":
        return center_frame, 1 if tier == 1 else len(window_frames)

    rendered = center_frame.copy()
    if mode == "convert":
        try:
            settings = ConvertSettings.model_validate(_normalize_convert_settings_dict(request.convert_settings))
            encoder = importlib.import_module("nirmal.convert.encoder")
            with tempfile.TemporaryDirectory(prefix="nirmal-ws-convert-preview-") as workdir:
                payload = encoder.preview_convert_frame(
                    Path(request.path), selected_index, settings, workdir=Path(workdir)
                )
            from PIL import Image

            png_bytes = payload.get("png_bytes") if isinstance(payload, dict) else None
            if not isinstance(png_bytes, (bytes, bytearray)) or not png_bytes:
                raise RuntimeError("Conversion preview returned empty PNG bytes.")
            with Image.open(io.BytesIO(png_bytes)) as image:
                rendered = np.ascontiguousarray(image.convert("RGB"), dtype=np.uint8)
            if meta_out is not None:
                enc_name = payload.get("encoder") if isinstance(payload, dict) else None
                if isinstance(enc_name, str) and enc_name:
                    meta_out["engine_used"] = enc_name
        except _PreviewFault:
            raise
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else "Invalid convert_settings."
            raise _PreviewFault(422, "convert_preview_failed", f"Invalid convert settings: {first_msg}") from exc
        except Exception as exc:
            detail = str(exc).strip()[:240] or type(exc).__name__
            raise _PreviewFault(503, "convert_preview_failed", f"Conversion preview failed: {detail}") from exc

    needs_demosaic = (
        request.restore_general_enabled is not False
        and request.demosaic_enabled is not False
        and mode in {"demosaic", "demosaic_and_upscale", "multi"}
    )
    needs_deblur = request.restore_general_enabled is not False and (
        mode == "deblur" or (mode == "multi" and request.blur_backend != "off")
    )
    face_cfg = request.face_identity
    needs_face = mode == "face" or bool(
        face_cfg and (face_cfg.face_enhancement_enabled or face_cfg.face_identity_lock_enabled)
    )
    needs_upscale = mode in {"upscale", "demosaic_and_upscale"} or (
        mode == "multi" and (request.scale_factor is not None or request.upscale_model_id is not None)
    ) or (
        mode == "convert" and (request.scale_factor is not None or request.upscale_model_id is not None)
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

    if precomputed_coverage is not None:
        active_boxes, active_masks, brush_mask, detector_source = precomputed_coverage
    else:
        warm_session = globals().get("_WARM_SESSION")
        ltx_daemon = (
            warm_session.active_ltx_daemon()
            if warm_session is not None and hasattr(warm_session, "active_ltx_daemon")
            else None
        )
        active_boxes, active_masks, brush_mask, detector_source = _resolve_ws_coverage_with_masks(
            center_frame,
            request,
            selected_index,
            window_frames=window_frames,
            window_indices=window_indices,
            runtime=runtime,
            ltx_daemon=ltx_daemon,
        )
    if meta_out is not None and active_boxes:
        meta_out["detected_regions"] = len(active_boxes)
        if detector_source and detector_source not in {"none", "full_frame"}:
            meta_out.setdefault("detector_used", detector_source)
    cancel_check()
    h, w = int(center_frame.shape[0]), int(center_frame.shape[1])
    if mode == "convert":
        h, w = int(rendered.shape[0]), int(rendered.shape[1])

    performance_mode = request.performance_mode or "balanced"
    max_crop_dim = {"turbo_trt": 512, "balanced": 640, "cinema": 768}[performance_mode]

    def _run_one_crop(
        frames_batch: list[Any],
        restore_fn: Callable[[list[Any]], Any],
        crop_rect: Any,
        *,
        align_multiple: int,
        crop_dim_limit: int | None,
    ) -> Any:
        cropped_batch = [
            np.ascontiguousarray(frame[crop_rect.y0:crop_rect.y1, crop_rect.x0:crop_rect.x1], dtype=np.uint8)
            for frame in frames_batch
        ]
        crop_h, crop_w = crop_rect.height, crop_rect.width
        if crop_dim_limit is not None and max(crop_h, crop_w) > crop_dim_limit:
            scale = crop_dim_limit / float(max(crop_h, crop_w))
            work_w = max(align_multiple, int((crop_w * scale) // align_multiple) * align_multiple)
            work_h = max(align_multiple, int((crop_h * scale) // align_multiple) * align_multiple)
            work_frames = [_resize_lanczos(crop, work_w, work_h, _require_av(), np) for crop in cropped_batch]
            restored_work = restore_fn(work_frames)
            return _resize_lanczos(restored_work, crop_w, crop_h, _require_av(), np)
        return restore_fn(cropped_batch)

    def apply_crop_or_full(
        frames_batch: list[Any],
        restore_fn: Callable[[list[Any]], Any],
        *,
        center_index_in_batch: int,
        align_multiple: int,
        max_crop_dim: int | None = None,
    ) -> Any:
        cancel_check()
        if not 0 <= center_index_in_batch < len(frames_batch):
            raise RuntimeError("Temporal center index is outside the restoration batch.")
        batch_center = frames_batch[center_index_in_batch]
        full_frame = request.coverage_mode == "full_frame"
        if not full_frame and not active_boxes:
            return batch_center.copy()
        if full_frame:
            crop_rect = compute_window_crop_rect(
                [((CropRect(0, 0, w, h),), ())], w, h, margin_px=0, align_multiple=align_multiple
            )
            restored_crop = _run_one_crop(
                frames_batch,
                restore_fn,
                crop_rect,
                align_multiple=align_multiple,
                crop_dim_limit=max_crop_dim,
            )
            cancel_check()
            return np.ascontiguousarray(restored_crop, dtype=np.uint8)

        # Restore each distinct cluster separately on its own tight crop so distant
        # regions never merge into a giant smudged strip downscaled to 512px.
        clusters = _cluster_region_indices(active_boxes, gap_px=48, max_clusters=16)
        out = batch_center.copy()
        for cluster_indices in clusters:
            cancel_check()
            cluster_boxes = [active_boxes[idx] for idx in cluster_indices]
            cluster_masks = [
                active_masks[idx] if idx < len(active_masks) else None
                for idx in cluster_indices
            ]
            cluster_rects = tuple(CropRect(x0, y0, x1, y1) for (x0, y0, x1, y1) in cluster_boxes)
            crop_rect = compute_window_crop_rect(
                [(cluster_rects, ())], w, h, margin_px=48, align_multiple=align_multiple
            )
            restored_crop = _run_one_crop(
                frames_batch,
                restore_fn,
                crop_rect,
                align_multiple=align_multiple,
                crop_dim_limit=max_crop_dim,
            )
            cancel_check()
            out = _composite_ws_roi_with_feather(
                out,
                restored_crop,
                crop_rect,
                cluster_boxes,
                brush_mask=brush_mask,
                region_masks=cluster_masks,
                use_cuda=False,
            )
        return out

    temporal_used = 1
    if needs_demosaic:
        cancel_check()
        if tier == 1 or request.restoration_model_id == "kiyo-v4":
            if any(module.enabled for module in request.lora_modules):
                logger.warning(
                    "Enabled LTX LoRA adapters were not applied because preview selected the kiyo-v4 route."
                )
            resolved_kind = media_kind or request.media_kind
            if tier == 1 or resolved_kind == "image":
                kiyo_batch = _select_centered_triplet(window_frames, center_pos)
                kiyo_center = 1
                temporal_used = 1 if resolved_kind == "image" else min(3, max(1, len(window_frames)))
            else:
                kiyo_batch = list(window_frames)
                kiyo_center = center_pos
                if len(kiyo_batch) < 3:
                    kiyo_batch = _select_centered_triplet(window_frames, center_pos)
                    kiyo_center = 1
                temporal_used = len(window_frames)

            def restore_kiyo(batch: list[Any]) -> Any:
                kwargs: dict[str, Any] = {
                    "root": _restoration_root(runtime),
                    "strength": request.restoration_strength,
                    "center_index_in_batch": kiyo_center,
                }
                try:
                    params = inspect.signature(_demosaic).parameters.values()
                    accepts_kw = any(item.kind == inspect.Parameter.VAR_KEYWORD for item in params)
                    if not accepts_kw:
                        accepted = {item.name for item in params}
                        kwargs = {k: v for k, v in kwargs.items() if k in accepted}
                except (TypeError, ValueError):
                    pass
                return _demosaic(batch, **kwargs)

            with _acquire_gpu_lock(cancel_check):
                try:
                    rendered = apply_crop_or_full(
                        kiyo_batch,
                        restore_kiyo,
                        center_index_in_batch=kiyo_center,
                        align_multiple=8,
                        max_crop_dim=max_crop_dim if request.coverage_mode != "full_frame" else None,
                    )
                except Exception as exc:
                    if _is_missing_kiyo_v4_weights(str(exc)):
                        raise _PreviewFault(
                            503,
                            "weights_missing",
                            "Kiyo v4 restorer weights are missing or unverified. Install or adopt them in Model Hub.",
                        ) from exc
                    raise
            if meta_out is not None:
                meta_out["model_used"] = "kiyo-v4"
                meta_out["engine_used"] = "kiyo-v4"
        else:
            temporal_stack = list(window_frames)
            ltx_center = center_pos
            if len(temporal_stack) < 3:
                if len(temporal_stack) == 1:
                    temporal_stack = [temporal_stack[0]] * 3
                elif ltx_center == 0:
                    temporal_stack = [temporal_stack[0], temporal_stack[0], temporal_stack[1]]
                else:
                    temporal_stack = [temporal_stack[0], temporal_stack[1], temporal_stack[1]]
                ltx_center = 1
            temporal_used = len(temporal_stack)

            def restore_ltx(batch: list[Any]) -> Any:
                ltx_kwargs: dict[str, Any] = {
                    "manifest_path": manifest_path,
                    "runtime": runtime,
                    "strength": request.restoration_strength,
                    "cancel_event": cancel_event,
                    "center_index_in_batch": ltx_center,
                    "lora_modules": request.lora_modules,
                }
                try:
                    parameters = inspect.signature(_demosaic_ltx).parameters.values()
                    accepts_extra = any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters)
                    accepted = {item.name for item in parameters}
                    if not accepts_extra:
                        ltx_kwargs = {name: value for name, value in ltx_kwargs.items() if name in accepted}
                except (TypeError, ValueError):
                    pass
                return _demosaic_ltx(batch, **ltx_kwargs)

            with _acquire_gpu_lock(cancel_check):
                rendered = apply_crop_or_full(
                    temporal_stack,
                    restore_ltx,
                    center_index_in_batch=ltx_center,
                    align_multiple=32,
                    max_crop_dim=min(_LTX_PREVIEW_MAX_CROP_DIM, max_crop_dim),
                )
            if meta_out is not None:
                meta_out["model_used"] = "kiyo-ltx-v1.2"
                meta_out["engine_used"] = "kiyo-ltx-v1.2"

    if needs_deblur and (mode == "deblur" or tier == 2 or not needs_demosaic):
        cancel_check()
        blur_backend = request.blur_backend if request.blur_backend in {"auto", "restormer_defocus", "restormer_motion"} else "auto"
        deblur_fallback_full = False
        if request.coverage_mode == "full_frame":
            deblur_roi: list[float] | None = [0.0, 0.0, 1.0, 1.0]
        elif active_boxes:
            x0, y0 = min(b[0] for b in active_boxes), min(b[1] for b in active_boxes)
            x1, y1 = max(b[2] for b in active_boxes), max(b[3] for b in active_boxes)
            deblur_roi = [x0 / w, y0 / h, max(1.0 / w, (x1 - x0) / w), max(1.0 / h, (y1 - y0) / h)]
        elif mode == "deblur" and request.coverage_mode == "auto_spans":
            deblur_roi = [0.0, 0.0, 1.0, 1.0]
            deblur_fallback_full = True
        else:
            deblur_roi = None
        with _acquire_gpu_lock(cancel_check):
            deblurred, blur_tag = _deblur_frame(
                rendered,
                backend=blur_backend,
                roi_box=deblur_roi,
                sensitivity=request.sensitivity or "balanced",
                runtime=runtime,
                fallback_full_frame=deblur_fallback_full,
            )
        if active_boxes and request.coverage_mode != "full_frame":
            rects = tuple(CropRect(x0, y0, x1, y1) for x0, y0, x1, y1 in active_boxes)
            rect = compute_window_crop_rect([(rects, ())], w, h, margin_px=32, align_multiple=8)
            rendered = _composite_ws_roi_with_feather(
                rendered,
                deblurred[rect.y0:rect.y1, rect.x0:rect.x1],
                rect,
                active_boxes,
                brush_mask=brush_mask,
                region_masks=active_masks,
                use_cuda=False,
            )
        else:
            rendered = deblurred
        if meta_out is not None:
            meta_out["engine_used"] = blur_tag
            if deblur_fallback_full:
                meta_out["fallback_used"] = True
                meta_out["preview_note"] = "No localized blur region detected; applied full-frame deblur."
        if not needs_demosaic:
            temporal_used = 1

    if needs_face:
        cancel_check()
        face_backend = face_cfg.face_backend if face_cfg is not None else "auto"
        face_roi = None if request.coverage_mode == "full_frame" else request.roi_box
        if mode == "face" or (face_cfg is not None and face_cfg.face_enhancement_enabled):
            with _acquire_gpu_lock(cancel_check):
                rendered, face_tag = _restore_faces_frame(
                    rendered,
                    backend=face_backend,
                    roi_box=face_roi,
                    fidelity_weight=float(face_cfg.fidelity) if face_cfg is not None else 0.7,
                    active_boxes=active_boxes,
                    brush_mask=brush_mask,
                    runtime=runtime,
                )
            if meta_out is not None:
                meta_out.setdefault("engine_used", face_tag)
        if face_cfg is not None and face_cfg.face_identity_lock_enabled:
            rendered = _identity_lock_ws_frame(
                rendered,
                request=request,
                selected_index=selected_index,
                source_path=Path(request.path),
                media_kind=media_kind or request.media_kind,
                runtime=runtime,
            )
        if not needs_demosaic and not needs_deblur:
            temporal_used = 1

    if needs_upscale and (tier == 2 or mode == "upscale" or mode == "convert"):
        cancel_check()
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is not installed in this runtime.") from exc
        av = _require_av()
        with _acquire_gpu_lock(cancel_check):
            selected_upscale = _selected_upscale_model(request.upscale_model_id or "auto", runtime)
            target_factor = float(request.scale_factor) if request.scale_factor is not None else 2.0
            try:
                rendered = _upscale(rendered, selected_upscale, av, np, torch, runtime=runtime)
                if request.scale_factor is not None:
                    rendered = _resize_lanczos(rendered, round(w * target_factor), round(h * target_factor), av, np)
                if meta_out is not None:
                    meta_out["engine_used"] = selected_upscale
                    meta_out["fallback_used"] = False
            except RuntimeError:
                import torch.nn.functional as F

                max_edge = 3840
                eff_scale = min(target_factor, max_edge / float(max(1, w, h))) if max(w, h) * target_factor > max_edge else target_factor
                out_h, out_w = max(1, round(h * eff_scale)), max(1, round(w * eff_scale))
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                ten = torch.as_tensor(np.ascontiguousarray(rendered), device=dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
                up = F.interpolate(ten, size=(out_h, out_w), mode="bicubic", align_corners=False)
                blur = F.avg_pool2d(F.pad(up, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
                sharp = (up + 0.38 * (up - blur)).clamp(0.0, 1.0)
                rendered = (sharp.squeeze(0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy())
                if meta_out is not None:
                    meta_out["engine_used"] = "bicubic_unsharp"
                    meta_out["fallback_used"] = True
                    meta_out["preview_note"] = "Upscaler weights unavailable; using bicubic sharpen fallback."
        if not needs_demosaic and not needs_deblur and not needs_face:
            temporal_used = 1

    if mode == "subtitle" or request.subtitle_preview is not None:
        sub_status: dict[str, Any] = {}
        rendered = _render_ws_subtitle_preview(
            rendered,
            request=request,
            selected_index=selected_index,
            source_path=Path(request.path),
            media_kind=media_kind or request.media_kind,
            runtime=runtime,
            status_out=sub_status,
        )
        if meta_out is not None:
            if sub_status.get("subtitle_status") is not None:
                meta_out["subtitle_status"] = sub_status["subtitle_status"]
            if sub_status.get("preview_note") is not None:
                meta_out["preview_note"] = sub_status["preview_note"]
            if mode == "subtitle":
                meta_out.setdefault("engine_used", f"subtitle:{sub_status.get('subtitle_status', 'unknown')}")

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
    model_used: str | None = None,
    engine_used: str | None = None,
    detected_regions: int | None = None,
    fallback_used: bool | None = None,
    preview_note: str | None = None,
    subtitle_status: str | None = None,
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
    if model_used is not None:
        header["model_used"] = str(model_used)
    if engine_used is not None:
        header["engine_used"] = str(engine_used)
    if detected_regions is not None:
        header["detected_regions"] = max(0, int(detected_regions))
    if fallback_used is not None:
        header["fallback_used"] = bool(fallback_used)
    if preview_note is not None:
        header["preview_note"] = str(preview_note)
    if subtitle_status is not None:
        header["subtitle_status"] = str(subtitle_status)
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
    runtime: LocalRuntime | None = None,
    session_token: str | None = None,
) -> APIRouter:
    active_runtime = runtime or _local_model_runtime(manifest_path)
    root_router = APIRouter(tags=["preview"])
    router = APIRouter(prefix="/api/v1/preview", tags=["preview"])
    v2_router = APIRouter(prefix="/api/v2/preview", tags=["preview"])

    @router.post("/probe")
    async def probe(body: _ProbeBody) -> Any:
        try:
            path = await asyncio.to_thread(_local_video_path, body.path)
            return await _run_preview(_media_metadata, path)
        except _PreviewFault as exc:
            return _fault_response(exc)
        except Exception as exc:
            return _fault_response(_PreviewFault(400, "invalid_video", f"The file could not be probed ({type(exc).__name__})."))

    @router.post("/stage-upload")
    async def stage_upload(request: Request) -> Any:
        try:
            raw_name = request.headers.get("x-nirmal-filename")
            if not raw_name:
                raise _PreviewFault(400, "invalid_upload_filename", "X-Nirmal-Filename is required.")
            safe_name = _safe_staged_upload_name(raw_name)
            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    parsed_content_length = int(content_length)
                    if parsed_content_length < 0:
                        raise _PreviewFault(400, "invalid_content_length", "Content-Length must not be negative.")
                    if parsed_content_length > MAX_STAGED_UPLOAD_BYTES:
                        raise _PreviewFault(413, "upload_too_large", "Staged uploads are limited to 512 MiB.")
                except ValueError:
                    raise _PreviewFault(400, "invalid_content_length", "Content-Length must be a valid integer.") from None
            stage_root = Path(resolve_temp_root()) / "nirmal-studio-staged-uploads"
            stage_root.mkdir(parents=True, exist_ok=True)
            token = uuid.uuid4().hex
            temporary = stage_root / f".upload-{token}.tmp"
            staged_path = stage_root / f"upload-{token}-{safe_name}"
            size = 0
            try:
                with temporary.open("wb") as stream:
                    async for chunk in request.stream():
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > MAX_STAGED_UPLOAD_BYTES:
                            raise _PreviewFault(413, "upload_too_large", "Staged uploads are limited to 512 MiB.")
                        stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
                if size <= 0:
                    raise _PreviewFault(400, "empty_upload", "The staged upload body is empty.")
                temporary.replace(staged_path)
            finally:
                temporary.unlink(missing_ok=True)
            await asyncio.to_thread(_prune_staged_uploads, stage_root, preserve=staged_path)
            return {"path": str(staged_path.resolve()), "name": safe_name, "size_bytes": size}
        except StageUploadTooLarge:
            return _fault_response(_PreviewFault(413, "payload_too_large", "Staged uploads are limited to 512 MiB."))
        except _PreviewFault as exc:
            return _fault_response(exc)
        except OSError as exc:
            return _fault_response(_PreviewFault(500, "upload_stage_failed", f"Could not stage local media ({type(exc).__name__})."))

    @router.post("/sample-artifacts")
    async def sample_artifacts(body: _ArtifactSampleBody) -> Any:
        try:
            path = await asyncio.to_thread(_local_video_path, body.resolved_path)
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
            path = await asyncio.to_thread(_local_video_path, body.resolved_path)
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
            path = await asyncio.to_thread(_local_video_path, body.path)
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
        entry = _MEDIA_TICKETS.refresh_preparing_ticket(entry)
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
            path = await asyncio.to_thread(_local_video_path, body.path)
            return await _run_preview(_render_frame_request, body, path, manifest_path, request_event, active_runtime)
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
        shutdown_preview_resources()
        _RENDERED_FRAME_CACHE.clear()
        _DECODED_FRAME_CACHE.clear()
        count, cuda_cache_cleared = _CACHE.unload()
        start_preview_resources()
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
                path = await asyncio.to_thread(_local_video_path, req.path)
                effective_kind: Literal["video", "image"] = (
                    "image" if (req.media_kind == "image" or is_still_image_path(path)) else "video"
                )
                want_tier1 = 1 in req.tiers
                want_tier2 = 2 in req.tiers
                shared_coverage: tuple[list[tuple[int, int, int, int]], list[Any | None], Any | None, str] | None = None
                cached_upscale_result: tuple[Any, int, int, dict[str, Any]] | None = None

                if want_tier1:
                    current_tier = 1
                    t1_start = time.perf_counter()

                    def compute_tier1() -> tuple[bytes, Literal["image/webp", "image/png"], int, int, int, int, dict[str, Any]]:
                        nonlocal shared_coverage, cached_upscale_result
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
                        if shared_coverage is None:
                            shared_coverage = _resolve_ws_coverage_with_masks(
                                center_rgb,
                                req,
                                sel_idx,
                                window_frames=win_frames,
                                window_indices=_indices,
                                runtime=active_runtime,
                                ltx_daemon=_WARM_SESSION.active_ltx_daemon(),
                            )
                        t1_meta: dict[str, Any] = {}
                        out_rgb, temp_used = _run_native_ws_specialist_pass(
                            tier=1,
                            center_frame=center_rgb,
                            window_frames=win_frames,
                            window_indices=_indices,
                            media_kind=effective_kind,
                            center_pos=center_pos,
                            selected_index=sel_idx,
                            request=req,
                            manifest_path=manifest_path,
                            runtime=active_runtime,
                            cancel_event=cancel_event,
                            cancel_check=lambda: check_cancelled(1),
                            use_cuda=use_cuda,
                            precomputed_coverage=shared_coverage,
                            meta_out=t1_meta,
                        )
                        if req.render_mode == "upscale":
                            cached_upscale_result = (out_rgb, sel_idx, temp_used, dict(t1_meta))
                        check_cancelled(1)
                        img_bytes, mime = _encode_instant_frame_image(out_rgb, prefer_webp=True, lossless=False)
                        check_cancelled(1)
                        oh, ow = int(out_rgb.shape[0]), int(out_rgb.shape[1])
                        return img_bytes, mime, sel_idx, ow, oh, temp_used, t1_meta

                    try:
                        img_bytes, mime, sel_idx, ow, oh, temp_used, t1_meta = await _run_preview(compute_tier1)
                    except (_InstantFrameCancelled,):
                        raise
                    except Exception as exc:
                        if not want_tier2:
                            raise
                        logger.warning(
                            "Instant Frame Tier 1 failed; continuing to Tier 2 (seq=%s, model=%s): %s",
                            req.request_seq,
                            req.restoration_model_id,
                            type(exc).__name__,
                        )
                    else:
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
                            model_used=t1_meta.get("model_used"),
                            engine_used=t1_meta.get("engine_used"),
                            detected_regions=t1_meta.get("detected_regions"),
                            fallback_used=t1_meta.get("fallback_used"),
                            preview_note=t1_meta.get("preview_note"),
                            subtitle_status=t1_meta.get("subtitle_status"),
                        )
                        if not await send_binary_safe(encode_instant_frame_packet(t1_header, img_bytes)):
                            return

                if want_tier2:
                    current_tier = 2
                    t2_start = time.perf_counter()
                    check_cancelled(2)

                    def compute_tier2() -> tuple[bytes, Literal["image/webp", "image/png"], int, int, int, int, dict[str, Any]]:
                        nonlocal shared_coverage
                        check_cancelled(2)
                        if req.render_mode == "upscale" and cached_upscale_result is not None:
                            out_rgb, sel_idx, temp_used, t2_meta = cached_upscale_result
                            img_bytes, mime = _encode_instant_frame_image(out_rgb, prefer_webp=True, lossless=True)
                            check_cancelled(2)
                            oh, ow = int(out_rgb.shape[0]), int(out_rgb.shape[1])
                            return img_bytes, mime, sel_idx, ow, oh, temp_used, dict(t2_meta)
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
                        if shared_coverage is None:
                            shared_coverage = _resolve_ws_coverage_with_masks(
                                center_rgb,
                                req,
                                sel_idx,
                                window_frames=win_frames,
                                window_indices=_indices,
                                runtime=active_runtime,
                                ltx_daemon=_WARM_SESSION.active_ltx_daemon(),
                            )
                        t2_meta: dict[str, Any] = {}
                        out_rgb, temp_used = _run_native_ws_specialist_pass(
                            tier=2,
                            center_frame=center_rgb,
                            window_frames=win_frames,
                            window_indices=_indices,
                            media_kind=effective_kind,
                            center_pos=center_pos,
                            selected_index=sel_idx,
                            request=req,
                            manifest_path=manifest_path,
                            runtime=active_runtime,
                            cancel_event=cancel_event,
                            cancel_check=lambda: check_cancelled(2),
                            use_cuda=use_cuda,
                            precomputed_coverage=shared_coverage,
                            meta_out=t2_meta,
                        )
                        check_cancelled(2)
                        img_bytes, mime = _encode_instant_frame_image(out_rgb, prefer_webp=True, lossless=True)
                        check_cancelled(2)
                        oh, ow = int(out_rgb.shape[0]), int(out_rgb.shape[1])
                        return img_bytes, mime, sel_idx, ow, oh, temp_used, t2_meta

                    img_bytes, mime, sel_idx, ow, oh, temp_used, t2_meta = await _run_preview(compute_tier2)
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
                        model_used=t2_meta.get("model_used"),
                        engine_used=t2_meta.get("engine_used"),
                        detected_regions=t2_meta.get("detected_regions"),
                        fallback_used=t2_meta.get("fallback_used"),
                        preview_note=t2_meta.get("preview_note"),
                        subtitle_status=t2_meta.get("subtitle_status"),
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
                err_code, msg = _classify_render_error(exc)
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
