"""Authenticated local video probing and on-demand single-frame previews."""

from __future__ import annotations

import asyncio
import base64
import gc
import hashlib
import importlib
import json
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
import zlib
from collections import deque
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nirmal.core.models_v2 import ConvertSettings

from .model_hub import DEFAULT_MODELS_ROOT, MANIFEST_NAME, LocalModelManifest, LocalRuntime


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


def _rate(stream: Any) -> float | None:
    value = stream.average_rate or stream.guessed_rate or stream.base_rate
    if value is None or not value.denominator:
        return None
    return int(value.numerator) / int(value.denominator)


def _media_metadata(path: Path) -> dict[str, Any]:
    av = _require_av()
    try:
        with av.open(str(path), mode="r") as container:
            videos = list(container.streams.video)
            if not videos:
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
            stream = videos[0]
            context = stream.codec_context
            fps = _rate(stream)
            frame_count = int(stream.frames) if stream.frames and stream.frames > 0 else None
            stream_duration = None
            if stream.duration is not None and stream.time_base is not None:
                stream_duration = float(stream.duration * stream.time_base)
            container_duration = (
                float(container.duration / av.time_base)
                if container.duration is not None
                else None
            )
            duration = stream_duration or container_duration
            if frame_count is None:
                frame_count = sum(1 for _ in container.decode(stream))
            if (duration is None or duration <= 0) and fps and fps > 0 and frame_count:
                duration = frame_count / fps
            pixel_format = getattr(getattr(context, "format", None), "name", None)
            width = int(context.width or stream.width or 0)
            height = int(context.height or stream.height or 0)
            if width <= 0 or height <= 0:
                raise _PreviewFault(400, "invalid_video", "The video stream has invalid frame dimensions.")
            return {
                "path": str(path),
                "width": width,
                "height": height,
                "fps": fps,
                "duration_seconds": duration,
                "frame_count": frame_count,
                "codec": getattr(context, "name", None),
                "has_audio": bool(container.streams.audio),
                "pixel_format": pixel_format,
                "size_bytes": path.stat().st_size,
            }
    except _PreviewFault:
        raise
    except Exception as exc:
        raise _PreviewFault(400, "invalid_video", f"The file could not be probed as video ({type(exc).__name__}).") from exc


def _frame_seconds(frame: Any, stream: Any) -> float | None:
    if frame.pts is None or stream.time_base is None:
        return None
    offset = int(stream.start_time or 0)
    return float((frame.pts - offset) * stream.time_base)


def _decode_by_index(path: Path, frame_index: int) -> tuple[Any, list[Any], int, float | None]:
    av = _require_av()
    try:
        with av.open(str(path), mode="r") as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
            context: deque[tuple[int, Any]] = deque(maxlen=3)
            target = None
            for index, frame in enumerate(container.decode(stream)):
                context.append((index, frame))
                if index == frame_index:
                    target = frame
                elif index == frame_index + 1 and target is not None:
                    break
            if target is None:
                raise _PreviewFault(400, "frame_out_of_range", "frame_index is outside the video frame range.")
            by_index = dict(context)
            previous = by_index.get(frame_index - 1, target)
            following = by_index.get(frame_index + 1, target)
            return target, [previous, target, following], frame_index, _frame_seconds(target, stream)
    except _PreviewFault:
        raise
    except Exception as exc:
        raise _PreviewFault(400, "media_decode_failed", f"The requested video frame could not be decoded ({type(exc).__name__}).") from exc


def _decode_by_timestamp(path: Path, timestamp: float) -> tuple[Any, list[Any], int, float | None]:
    av = _require_av()
    try:
        with av.open(str(path), mode="r") as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
            if stream.time_base is None:
                raise _PreviewFault(400, "media_decode_failed", "The video stream has no usable timestamp time base.")
            duration = None
            if stream.duration is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)
            if duration is not None and timestamp >= duration:
                raise _PreviewFault(400, "frame_out_of_range", "timestamp_seconds is outside the video frame range.")
            offset = int(stream.start_time or 0) + int(timestamp / float(stream.time_base))
            container.seek(max(0, offset), stream=stream, backward=True, any_frame=False)
            nearby: deque[tuple[Any, float | None]] = deque(maxlen=4)
            chosen: tuple[Any, float | None] | None = None
            after: tuple[Any, float | None] | None = None
            for frame in container.decode(stream):
                seconds = _frame_seconds(frame, stream)
                nearby.append((frame, seconds))
                if seconds is not None and seconds >= timestamp:
                    after = (frame, seconds)
                    before = list(nearby)[:-1]
                    previous = next((item for item in reversed(before) if item[1] is not None), None)
                    if previous is None or abs(timestamp - previous[1]) >= abs(seconds - timestamp):
                        chosen = (frame, seconds)
                    else:
                        chosen = previous
                    break
            if chosen is None:
                if after is not None:
                    chosen = after
                elif nearby:
                    chosen = nearby[-1]
                else:
                    raise _PreviewFault(400, "frame_out_of_range", "timestamp_seconds is outside the video frame range.")
            frame, seconds = chosen
            frames = [item[0] for item in nearby]
            if not any(item is frame for item in frames):
                frames.append(frame)
                frames.sort(key=lambda item: item.pts if item.pts is not None else -1)
            position = next((index for index, item in enumerate(frames) if item is frame), len(frames) - 1)
            previous = frames[position - 1] if position > 0 else frame
            following = frames[position + 1] if position + 1 < len(frames) else frame
            context = [previous, frame, following]
            fps = _rate(stream)
            frame_index = max(0, round((seconds or timestamp) * fps)) if fps else 0
            return frame, context, frame_index, seconds
    except _PreviewFault:
        raise
    except Exception as exc:
        raise _PreviewFault(400, "media_decode_failed", f"The requested video frame could not be decoded ({type(exc).__name__}).") from exc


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


def _png_data_url(pixels: Any) -> str:
    height, width = pixels.shape[:2]
    raw = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=3))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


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
) -> Any:
    if len(frames) != 3:
        raise RuntimeError("kiyo-ltx-v1.2 preview requires a three-frame context window.")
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
        )
        restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
        if restored.ndim != 4 or restored.shape[0] != 3:
            raise RuntimeError("kiyo-ltx-v1.2 returned an unexpected preview context shape.")
        return restored[1].copy()
    detail = failures[0] if failures else "No local LTX worker runtime or verified weights are available."
    raise RuntimeError(detail)


def _deblur_frame(
    pixels: Any,
    *,
    backend: Literal["auto", "restormer_defocus", "restormer_motion"] = "auto",
    roi_box: list[float] | None = None,
) -> tuple[Any, str]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed in this runtime.") from exc
    from nirmal.engines.blur_restorer import BlurRestoreConfig, BlurRestorerClient

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = BlurRestoreConfig(backend=backend, passes=1, device=device)
    client = BlurRestorerClient(config)
    try:
        h, w = pixels.shape[:2]
        if roi_box is not None and len(roi_box) == 4:
            x0 = max(0, min(w - 1, int(round(roi_box[0] * w))))
            y0 = max(0, min(h - 1, int(round(roi_box[1] * h))))
            x1 = max(x0 + 8, min(w, int(round((roi_box[0] + roi_box[2]) * w))))
            y1 = max(y0 + 8, min(h, int(round((roi_box[1] + roi_box[3]) * h))))
            restored = client.restore_blur_sequence([pixels], [(x0, y0, x1, y1)])[0]
        else:
            restored = client.restore_blur_crop(pixels)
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
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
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
        from nirmal.core.media_tools import resolve_ffmpeg

        resolved = resolve_ffmpeg()
        if resolved:
            return str(resolved)
    except Exception:
        pass
    return shutil.which("ffmpeg")


_WEB_NATIVE_CONTAINERS = frozenset({".mp4", ".m4v", ".webm"})
_WEB_NATIVE_VCODECS = frozenset({"h264", "vp8", "vp9", "av1"})
_WEB_NATIVE_ACODECS = frozenset({"aac", "mp3", "opus", "vorbis"})


class _MediaTicket:
    __slots__ = ("ticket", "file_path", "media_type", "transcoded", "created_at")

    def __init__(self, ticket: str, file_path: Path, media_type: str, transcoded: bool) -> None:
        self.ticket = ticket
        self.file_path = file_path
        self.media_type = media_type
        self.transcoded = transcoded
        self.created_at = time.monotonic()


class _MediaTicketStore:
    """In-memory bounded registry mapping opaque random tickets to local playable media."""

    TTL_SECONDS = 4 * 3600
    MAX_TICKETS = 48

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tickets: dict[str, _MediaTicket] = {}
        self._proxy_cache: dict[tuple[str, int, int], Path] = {}
        self._proxy_dir = Path(tempfile.gettempdir()) / "nirmal-studio-media-proxy"

    def _prune(self, now: float) -> None:
        expired = [k for k, v in self._tickets.items() if now - v.created_at > self.TTL_SECONDS]
        for k in expired:
            self._tickets.pop(k, None)
        while len(self._tickets) > self.MAX_TICKETS:
            oldest = min(self._tickets.values(), key=lambda item: item.created_at)
            self._tickets.pop(oldest.ticket, None)

    def _is_directly_playable(self, path: Path) -> tuple[bool, str, bool]:
        suffix = path.suffix.lower()
        if suffix not in _WEB_NATIVE_CONTAINERS:
            return False, "video/mp4", False
        av = _require_av()
        try:
            with av.open(str(path), mode="r") as container:
                vstreams = list(container.streams.video)
                if not vstreams:
                    raise _PreviewFault(400, "invalid_video", "The file does not contain a video stream.")
                vcodec = str(getattr(vstreams[0].codec_context, "name", "") or "").lower()
                astreams = list(container.streams.audio)
                acodec = str(getattr(astreams[0].codec_context, "name", "") or "").lower() if astreams else ""
                v_ok = vcodec in _WEB_NATIVE_VCODECS
                a_ok = (not acodec) or (acodec in _WEB_NATIVE_ACODECS)
                media_type = "video/webm" if suffix == ".webm" else "video/mp4"
                return (v_ok and a_ok), media_type, vcodec == "h264"
        except _PreviewFault:
            raise
        except Exception:
            return False, "video/mp4", False

    def _build_playable_proxy(self, path: Path, *, copy_video: bool) -> Path:
        st = path.stat()
        cache_key = (str(path).lower(), int(st.st_size), int(st.st_mtime_ns))
        with self._lock:
            cached = self._proxy_cache.get(cache_key)
            if cached is not None and cached.is_file() and cached.stat().st_size > 0:
                return cached
        ffmpeg = _find_ffmpeg()
        if ffmpeg is None:
            # Fallback to serving original file directly if FFmpeg is absent.
            return path
        self._proxy_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(f"{cache_key[0]}:{cache_key[1]}:{cache_key[2]}".encode("utf-8")).hexdigest()[:24]
        target = self._proxy_dir / f"proxy-{digest}.mp4"
        if target.is_file() and target.stat().st_size > 0:
            with self._lock:
                self._proxy_cache[cache_key] = target
            return target
        tmp_target = self._proxy_dir / f"proxy-{digest}.{secrets.token_hex(4)}.tmp.mp4"
        # First try lossless stream copy if source video is H.264, else fast H.264 transcode.
        attempts: list[list[str]] = []
        if copy_video:
            attempts.append([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(tmp_target),
            ])
        attempts.append([
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(tmp_target),
        ])
        for cmd in attempts:
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
            if completed.returncode == 0 and tmp_target.is_file() and tmp_target.stat().st_size > 0:
                try:
                    tmp_target.replace(target)
                except OSError:
                    if not target.is_file():
                        raise
                    tmp_target.unlink(missing_ok=True)
                with self._lock:
                    self._proxy_cache[cache_key] = target
                return target
            tmp_target.unlink(missing_ok=True)
        return path

    def issue(self, path: Path) -> _MediaTicket:
        direct_ok, media_type, is_h264 = self._is_directly_playable(path)
        if direct_ok:
            playable = path
            transcoded = False
        else:
            playable = self._build_playable_proxy(path, copy_video=is_h264)
            media_type = "video/mp4"
            transcoded = playable != path
        token = secrets.token_urlsafe(32)
        entry = _MediaTicket(token, playable, media_type, transcoded)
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

    if body.frame_index is not None:
        target, context_frames, selected_index, selected_time = _decode_by_index(path, body.frame_index)
    else:
        assert body.timestamp_seconds is not None
        target, context_frames, selected_index, selected_time = _decode_by_timestamp(path, body.timestamp_seconds)

    edge = min(2048, max(256, body.max_preview_edge))
    original = _fit_edge(_rgb_array(target, av, np), edge, av, np)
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
    }
    if body.render_mode == "original":
        return result

    started = time.perf_counter()
    if body.render_mode == "convert":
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
        except Exception as exc:
            error = str(exc) or type(exc).__name__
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

        if needs_demosaic and body.restoration_model_id == "kiyo-ltx-v1.2" and not body.non_commercial_accepted and not _persisted_non_commercial_acceptance(manifest_path):
            raise RuntimeError(
                "non_commercial_acceptance_required: Accept the LTX non-commercial license "
                "before using kiyo-ltx-v1.2 preview."
            )

        stages_applied: list[str] = []
        subtitle_text: str | None = None
        subtitle_language: str | None = None

        with _CACHE.lock:
            rendered_max_edge = edge
            input_edge = max(256, edge // 4) if needs_upscale else edge
            rendered = _fit_edge(original, input_edge, av, np)

            if needs_demosaic:
                prepared = [_fit_edge(_rgb_array(frame, av, np), input_edge, av, np) for frame in context_frames]
                if body.restoration_model_id == "kiyo-v4":
                    rendered = _demosaic(prepared, root=_restoration_root(), strength=body.restoration_strength)
                else:
                    rendered = _demosaic_ltx(
                        prepared,
                        manifest_path=manifest_path,
                        strength=body.restoration_strength,
                    )
                stages_applied.append(body.restoration_model_id)

            if needs_deblur:
                rendered, blur_tag = _deblur_frame(
                    rendered,
                    backend=body.blur_backend,
                    roi_box=body.roi_box,
                )
                stages_applied.append(blur_tag)

            if needs_face:
                rendered, face_tag = _restore_faces_frame(
                    rendered,
                    backend=body.face_backend,
                    roi_box=body.roi_box,
                )
                stages_applied.append(face_tag)

            if needs_upscale:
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

            if needs_subtitle:
                subtitle_text, subtitle_language = _preview_subtitle_at(
                    path,
                    timestamp_seconds=float(selected_time or 0.0),
                    checkpoint=body.subtitle_checkpoint,
                    task=body.subtitle_task,
                )
                stages_applied.append(f"subtitle:{body.subtitle_checkpoint}")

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
        error = str(exc) or type(exc).__name__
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
    return result


def create_preview_router(*, manifest_path: str | Path | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/v1/preview", tags=["preview"])

    @router.post("/probe")
    def probe(body: _ProbeBody) -> Any:
        try:
            path = _local_video_path(body.path)
            return _media_metadata(path)
        except _PreviewFault as exc:
            return _fault_response(exc)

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
    async def media_ticket(body: _ProbeBody) -> Any:
        try:
            path = _local_video_path(body.path)
            entry = await asyncio.to_thread(_MEDIA_TICKETS.issue, path)
            return {
                "ticket": entry.ticket,
                "stream_path": f"/api/v1/preview/stream/{entry.ticket}",
                "media_type": entry.media_type,
                "transcoded": entry.transcoded,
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
    def frame(body: _FrameBody) -> Any:
        try:
            path = _local_video_path(body.path)
            return _render_frame(body, path, manifest_path=manifest_path)
        except _PreviewFault as exc:
            return _fault_response(exc)

    @router.post("/unload")
    def unload() -> dict[str, Any]:
        count, cuda_cache_cleared = _CACHE.unload()
        return {"unloaded_models": count, "cuda_cache_cleared": cuda_cache_cleared}

    return router


__all__ = ["create_preview_router"]
