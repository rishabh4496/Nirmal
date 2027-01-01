"""Authenticated local video probing and on-demand single-frame previews."""

from __future__ import annotations

import asyncio
import base64
import gc
import importlib
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
import zlib
from collections import deque
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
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
        "original", "demosaic", "upscale", "demosaic_and_upscale", "convert"
    ] = "original"
    convert_settings: dict[str, Any] | None = None
    restoration_model_id: Literal["kiyo-v4", "kiyo-ltx-v1.2"] = "kiyo-v4"
    non_commercial_accepted: bool = False
    upscale_model_id: Literal[
        "auto", "fast.span", "fast.realplksr", "fast.realesrgan-x4plus"
    ] = "fast.span"
    scale_factor: Literal[1.5, 2.0, 4.0] | None = None
    max_preview_edge: int = 1280

    @model_validator(mode="after")
    def one_frame_selector(self) -> _FrameBody:
        if (self.frame_index is None) == (self.timestamp_seconds is None):
            raise ValueError("Provide exactly one of frame_index or timestamp_seconds.")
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
    return (
        body.restoration_model_id == "kiyo-ltx-v1.2"
        and body.render_mode in {"demosaic", "demosaic_and_upscale"}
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


def _demosaic(frames: list[Any], *, root: Path | None) -> Any:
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
        result = client.restore(np.stack(arrays), input_color_order="RGB", output_color_order="RGB", strength=1.0)
    restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
    if restored.ndim != 4 or restored.shape[0] != 3:
        raise RuntimeError("kiyo-v4 returned an unexpected preview context shape.")
    return restored[1].copy()


def _demosaic_ltx(frames: list[Any], *, manifest_path: str | Path | None = None) -> Any:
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
            strength=1.05,
        )
        restored = np.frombuffer(result.data, dtype=np.uint8).reshape(result.shape)
        if restored.ndim != 4 or restored.shape[0] != 3:
            raise RuntimeError("kiyo-ltx-v1.2 returned an unexpected preview context shape.")
        return restored[1].copy()
    detail = failures[0] if failures else "No local LTX worker runtime or verified weights are available."
    raise RuntimeError(detail)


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
        if _ltx_acceptance_required(body) and not _persisted_non_commercial_acceptance(manifest_path):
            raise RuntimeError(
                "non_commercial_acceptance_required: Accept the LTX non-commercial license "
                "before using kiyo-ltx-v1.2 preview."
            )
        with _CACHE.lock:
            needs_demosaic = body.render_mode in {"demosaic", "demosaic_and_upscale"}
            needs_upscale = body.render_mode in {"upscale", "demosaic_and_upscale"}
            rendered_max_edge = edge
            # Leave room for the registry's 4x preview models in the browser transfer budget.
            input_edge = max(256, edge // 4) if needs_upscale else edge
            if needs_demosaic:
                prepared = [_fit_edge(_rgb_array(frame, av, np), input_edge, av, np) for frame in context_frames]
                if body.restoration_model_id == "kiyo-v4":
                    rendered = _demosaic(prepared, root=_restoration_root())
                else:
                    rendered = _demosaic_ltx(prepared, manifest_path=manifest_path)
                used = body.restoration_model_id
            else:
                rendered = _fit_edge(original, input_edge, av, np)
                used = None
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
                used = f"{used}+{selected_upscale}" if used else selected_upscale
            rendered = _fit_edge(rendered, rendered_max_edge, av, np)
            result.update(
                rendered_data_url=_png_data_url(rendered),
                render_available=True,
                render_error=None,
                render_error_code=None,
                render_ms=max(0, round((time.perf_counter() - started) * 1000)),
                model_used=used,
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
