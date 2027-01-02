"""Production API v2 executor bound to every v2 pipeline mode.

Modes and their real stage bindings:

* ``subtitle_only``: pinned local faster-whisper engine -> verified subtitle mux.
* ``restore_only`` (+ ``_and_subtitle``): Stage 1 RF-DETR scan -> Stage 2 isolated
  LTX or native Kiyo v4 restore -> Stage 3 residual verification ->
  Stage 4 verified frame-replacement assembly (audio stream-copied).
* ``upscale_only`` (+ ``_and_subtitle``): verified Spandrel ``.safetensors``
  model over PyAV decode -> lossless-quality verified parts -> FFmpeg final mux
  with source audio stream-copied and source color tags.
* ``restore_then_upscale`` (+ ``_and_subtitle``): verified restoration RGB24
  frames and decoded clean source frames feed the upscaler directly.
* ``convert_only`` (+ ``_and_subtitle``): local perceptual FFmpeg conversion,
  optional subtitle mux, then the same output-verification publication gate.

Every job ends in an output-verification gate (decoded frame count, duration,
A/V offset, bit-exact audio packets, color tags, geometry, subtitle streams);
only a passing candidate is published, inside a store transaction that a racing
Stop cannot interleave with. Stop, Pause, and Resume are honored at work
boundaries; Stop never publishes unverified output and keeps verified parts.
Telemetry values are measured counters only (frames, wall time, VRAM samples).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import hmac
import importlib
import inspect
import json
import logging
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields as dataclass_fields, replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

from nirmal.core import JobStore
from nirmal.core.media_tools import resolve_media_tool
from nirmal.core.models_v2 import (
    ALL_V2_MODES,
    COMBINED_SUBTITLE_MODES,
    CONVERT_MODES,
    ConvertSettings,
    RESTORATION_MODES,
    SUBTITLE_MODES,
    UPSCALE_MODES,
    V2_MODE_STAGES,
    VIDEO_REQUIRED_MODES,
)
from nirmal.convert.encoder import ConversionCancelled, _pixel_bit_depth, _terminate_process_tree, run_convert_encode
from nirmal.muxer.subtitles import (
    SubtitleMuxError,
    mux_generated_english_subtitles,
    mux_preserving_source_subtitles,
    subtitle_codecs_fit_container,
)
from nirmal.subtitles.engine import SubtitleEngineError, generate_subtitles
from nirmal.scanner.artifact_sampler import allowed_span_kinds_for_artifacts
from nirmal.scanner.frequency import get_sensitivity_calibration

from .model_hub import LocalRuntime
from .v2_dispatch import V2WorkerUnavailable

logger = logging.getLogger(__name__)

_ACTIVE_STATES = frozenset({"probing", "scanning", "restoring", "verifying", "upscaling", "output_verifying", "assembling"})
_STOP_STATES = frozenset({"stopping", "cancelling", "stopped", "cancelled"})
_STAGE_STATE = {
    "scan": "scanning",
    "restore": "restoring",
    "verify": "verifying",
    "upscale": "upscaling",
    "assemble": "assembling",
    "output_verify": "output_verifying",
}
# Relative wall-time weights used only to combine measured per-stage progress
# into one overall percentage. They never fabricate progress inside a stage.
_STAGE_WEIGHTS = {"scan": 0.15, "restore": 0.30, "verify": 0.10, "upscale": 0.45, "assemble": 0.12, "output_verify": 0.05}
_CODEC = {
    "h264": ("libx264", {"same_as_source": "18", "higher": "14"}, ["-preset", "medium"]),
    "hevc": ("libx265", {"same_as_source": "20", "higher": "16"}, ["-preset", "medium", "-tag:v", "hvc1"]),
    "av1": ("libsvtav1", {"same_as_source": "30", "higher": "24"}, ["-preset", "8"]),
}
_FRAME_MUX_CODEC = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}
_FRAME_MUX_OPTIONS = {
    "h264": {"same_as_source": (("preset", "medium"), ("crf", "16")), "higher": (("preset", "medium"), ("crf", "14"))},
    "hevc": {"same_as_source": (("preset", "medium"), ("crf", "18")), "higher": (("preset", "medium"), ("crf", "16"))},
    "av1": {"same_as_source": (("preset", "8"), ("crf", "24")), "higher": (("preset", "8"), ("crf", "20"))},
}
_PART_ENCODER_OPTIONS = {"preset": "fast", "crf": "10", "bf": "0"}
_DEFAULT_TILE = 512
_DEFAULT_TILE_OVERLAP = 32
_REPARSE_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _call_with_supported_kwargs(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Pass only options supported by a locally installed track binding."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        parameters = {}
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        supported = kwargs
    else:
        supported = {name: value for name, value in kwargs.items() if name in parameters}
    return function(*args, **supported)


def _restoration_execution_kwargs(
    settings: Mapping[str, Any],
    performance_mode: str,
    *,
    model_id: str | None = None,
    weights_root: str | Path | None = None,
    local_runtime: Any = None,
) -> dict[str, Any]:
    face_enabled = settings.get("face_enhancement_enabled", False) is True
    identity_enabled = settings.get("face_identity_lock_enabled", False) is True
    options = {
        "restore_general_enabled": settings.get("restore_general_enabled", True) is True,
        "face_enhancement_enabled": face_enabled,
        "face_backend": str(settings.get("face_backend", "gfpgan")) if face_enabled else "off",
        "face_identity_lock_enabled": identity_enabled,
        "enable_face_identity_lock": identity_enabled,
        "allow_non_commercial_identity_models": settings.get("allow_non_commercial_identity_models", False) is True,
        "reference_face_path": settings.get("reference_face_path"),
        "performance_mode": performance_mode if performance_mode in {"turbo_trt", "balanced", "cinema"} else "balanced",
        "body_mosaic_model": model_id or str(settings.get("model_id", "kiyo-v4")),
        "weights_root": weights_root,
        "local_runtime": local_runtime,
    }
    optional_execution_fields = (
        "reference_frame_index",
        "face_fidelity",
        "manual_strokes",
        "lora_modules",
        "lora_paths",
        "lora_strength",
        "strict_auto_revert",
        "gpu_memory_cap_percent",
    )
    for name in optional_execution_fields:
        if name in settings:
            options[name] = settings[name]
    if "coverage_mode" in settings:
        options["coverage_mode"] = settings["coverage_mode"]
    elif settings.get("full_frame") is True:
        options["coverage_mode"] = "full_frame"
    if "selected_artifact_types" in settings:
        options["selected_artifact_types"] = settings.get("selected_artifact_types")
    if "blur_backend" in settings:
        options["blur_backend"] = str(settings.get("blur_backend", "auto"))
    return options


def _requires_ltx_license_acceptance(
    model_id: str, performance_mode: str, *, adapter_selected: bool = False
) -> bool:
    return model_id == "kiyo-ltx-v1.2" and (performance_mode != "turbo_trt" or adapter_selected)


def _restoration_status_model_id(
    model_id: str,
    performance_mode: str,
    *,
    adapter_selected: bool = False,
) -> str:
    """Resolve the model used by readiness and body restoration for this mode."""
    if model_id == "kiyo-ltx-v1.2" and performance_mode == "turbo_trt" and not adapter_selected:
        return "kiyo-v4"
    return model_id


@dataclass(frozen=True)
class _SpecialistSinkResult:
    status: str
    error_code: str | None
    span_results: tuple[Any, ...] = ()
    total_inference_calls: int | None = None


def _scan_skip_bypass_payload(frame_count: int, filtered_detection_count: int) -> dict[str, Any]:
    return {
        "skip_bypass": True,
        "reason": "artifact_types_not_selected" if filtered_detection_count > 0 else "no_mosaic_spans_detected",
        "passthrough_frames": frame_count,
        "filtered_detection_count": filtered_detection_count,
    }


def _active_replacement_sink(
    frame_sink: Callable[[int, Any], Any],
    active_frame_indices: set[int] | frozenset[int],
) -> Callable[[int, Any], None]:
    """Persist only active restoration frames; clean frames remain source passthrough."""

    def sink(frame_index: int, frame: Any) -> None:
        if frame_index in active_frame_indices:
            frame_sink(frame_index, frame)

    return sink


_SPECIALIST_STREAM_WINDOW_FRAMES = 128
_SPECIALIST_STREAM_WINDOW_BYTES = 256 * 1024 * 1024


def _specialist_stream_window_frames(width: int, height: int) -> int:
    """Return a frame window that fits the hard RGB24 host-memory budget.

    Sixteen frames remain the preferred temporal minimum when they fit. Large
    frames can require a smaller window because the byte ceiling takes priority.
    """
    frame_bytes = max(1, int(width) * int(height) * 3)
    byte_limited = max(1, _SPECIALIST_STREAM_WINDOW_BYTES // frame_bytes)
    return min(_SPECIALIST_STREAM_WINDOW_FRAMES, byte_limited)


def _filter_target_spans_by_frame_ranges(
    spans: Sequence[Any],
    *,
    frame_count: int,
    trim_range_frames: tuple[int, int] | None,
    excluded_frame_ranges: Sequence[tuple[int, int]],
) -> tuple[Any, ...]:
    """Keep restoration spans only on frames allowed by trim/exclusion ranges."""
    if trim_range_frames is None and not excluded_frame_ranges:
        return tuple(spans)
    if frame_count <= 0:
        return tuple(span for span in spans if str(getattr(getattr(span, "kind", ""), "value", getattr(span, "kind", ""))) == "clean_passthrough")

    if trim_range_frames is None:
        allowed = [(0, frame_count - 1)]
    else:
        trim_start, trim_end = trim_range_frames
        start, end = max(0, trim_start), min(frame_count - 1, trim_end)
        allowed = [(start, end)] if start <= end else []

    for excluded_start, excluded_end in excluded_frame_ranges:
        next_allowed: list[tuple[int, int]] = []
        for start, end in allowed:
            if excluded_end < start or excluded_start > end:
                next_allowed.append((start, end))
                continue
            if start < excluded_start:
                next_allowed.append((start, excluded_start - 1))
            if excluded_end < end:
                next_allowed.append((excluded_end + 1, end))
        allowed = next_allowed

    filtered: list[Any] = []
    for span in spans:
        kind_value = getattr(getattr(span, "kind", ""), "value", getattr(span, "kind", ""))
        if str(kind_value) == "clean_passthrough":
            filtered.append(span)
            continue
        span_start = int(span.start_frame)
        span_end = int(span.end_frame)
        for allowed_start, allowed_end in allowed:
            start, end = max(span_start, allowed_start), min(span_end, allowed_end)
            if start > end:
                continue
            rois = tuple(
                roi
                for roi in getattr(span, "rois", ())
                if start
                <= int(roi[0] if isinstance(roi, tuple) and len(roi) == 2 else getattr(roi, "frame", start))
                <= end
            )
            filtered.append(replace(span, start_frame=start, end_frame=end, rois=rois))
    return tuple(
        sorted(
            filtered,
            key=lambda span: (
                int(getattr(span, "start_frame", 0)),
                int(getattr(span, "end_frame", 0)),
                str(getattr(getattr(span, "kind", ""), "value", getattr(span, "kind", ""))),
                str(getattr(span, "span_id", "")),
            ),
        )
    )


def _restore_with_optional_specialist_adapter(
    fallback: Callable[..., Any],
    *,
    restore_kwargs: Mapping[str, Any],
    specialist_kwargs: Mapping[str, Any],
) -> Any:
    """Use the legacy worker for general restoration and the sink adapter for specialist work."""
    selected_artifact_types = specialist_kwargs.get(
        "selected_artifact_types",
        restore_kwargs.get("selected_artifact_types"),
    )
    allowed_span_kinds = allowed_span_kinds_for_artifacts(selected_artifact_types)
    manifest = restore_kwargs.get("manifest")
    manifest_spans = tuple(getattr(manifest, "spans", ()))
    filtered_spans = tuple(
        span
        for span in manifest_spans
        if allowed_span_kinds is None
        or str(getattr(getattr(span, "kind", ""), "value", getattr(span, "kind", ""))) == "clean_passthrough"
        or str(getattr(getattr(span, "kind", ""), "value", getattr(span, "kind", ""))) in allowed_span_kinds
    )
    restore_kwargs_for_selection = dict(restore_kwargs)
    if len(filtered_spans) != len(manifest_spans):
        if hasattr(manifest, "model_copy"):
            restore_kwargs_for_selection["manifest"] = manifest.model_copy(update={"spans": filtered_spans})
        elif manifest is not None:
            restore_kwargs_for_selection["manifest"] = replace(manifest, spans=filtered_spans)
    if manifest_spans and not filtered_spans:
        return _SpecialistSinkResult(status="completed", error_code=None, total_inference_calls=0)

    restore_general = specialist_kwargs.get("restore_general_enabled", True) is True
    face_enhancement = specialist_kwargs.get("face_enhancement_enabled", False) is True
    face_identity_lock = (
        specialist_kwargs.get("face_identity_lock_enabled", specialist_kwargs.get("enable_face_identity_lock", False))
        is True
    )
    coverage_mode = str(specialist_kwargs.get("coverage_mode", "auto_spans"))
    lora_modules = specialist_kwargs.get("lora_modules")
    active_lora_modules = (
        [module for module in lora_modules if isinstance(module, Mapping) and module.get("enabled") is True]
        if isinstance(lora_modules, Sequence) and not isinstance(lora_modules, (str, bytes))
        else []
    )
    legacy_lora_paths = specialist_kwargs.get("lora_paths", ())
    active_lora_paths = (
        [str(path) for path in legacy_lora_paths if isinstance(path, str)]
        if isinstance(legacy_lora_paths, Sequence) and not isinstance(legacy_lora_paths, (str, bytes))
        else []
    )
    configured_lora_strength = specialist_kwargs.get("lora_strength")
    if configured_lora_strength is None and len(active_lora_modules) == 1:
        configured_lora_strength = active_lora_modules[0].get("strength", 1.0)
    specialist_lora_modules: list[tuple[str, float]] = []
    seen_lora_paths: set[str] = set()
    for module in active_lora_modules:
        module_path = str(module["path"])
        key = os.path.normcase(os.path.normpath(module_path))
        if key not in seen_lora_paths:
            specialist_lora_modules.append((module_path, float(module.get("strength", 1.0))))
            seen_lora_paths.add(key)
    for module_path in active_lora_paths:
        key = os.path.normcase(os.path.normpath(module_path))
        if key not in seen_lora_paths:
            fallback_strength = (
                float(configured_lora_strength)
                if isinstance(configured_lora_strength, (int, float))
                and not isinstance(configured_lora_strength, bool)
                else 1.0
            )
            specialist_lora_modules.append((module_path, fallback_strength))
            seen_lora_paths.add(key)
    manifest_has_deep_mosaic = any(
        str(getattr(getattr(span, "kind", ""), "value", getattr(span, "kind", "")))
        in {"mosaic_ltx", "prior_demosaic_rescue", "face_mosaic"}
        for span in manifest_spans
    )
    performance_mode = str(specialist_kwargs.get("performance_mode", "balanced"))
    if (
        performance_mode != "turbo_trt"
        and restore_general
        and not face_enhancement
        and not face_identity_lock
        and not active_lora_modules
        and not active_lora_paths
        and coverage_mode == "auto_spans"
        and not manifest_has_deep_mosaic
    ):
        return _call_with_supported_kwargs(fallback, **restore_kwargs_for_selection)

    try:
        from nirmal.restore.multi_specialist import (
            FrameRegions,
            MultiSpecialistConfig,
            MultiSpecialistOrchestrator,
            RegionPlan,
        )
    except ImportError as exc:
        raise RuntimeError("The requested specialist restoration adapter is unavailable.") from exc

    source_path = restore_kwargs.get("source_path")
    frame_sink = restore_kwargs.get("frame_sink")
    if source_path is None or not callable(frame_sink):
        raise ValueError("Specialist restoration requires source_path and frame_sink.")

    import av

    cancel_check = restore_kwargs.get("cancel_check")
    performance_mode = str(specialist_kwargs.get("performance_mode", "balanced"))
    device = str(restore_kwargs.get("device", "cuda" if performance_mode == "turbo_trt" else "cpu"))
    require_cuda_decode = performance_mode == "turbo_trt" and device.casefold().startswith("cuda")

    spans = filtered_spans
    active_frame_indices = frozenset(
        frame_index
        for span in spans
        if str(getattr(getattr(span, "kind", ""), "value", getattr(span, "kind", ""))) != "clean_passthrough"
        for frame_index in range(int(span.start_frame), int(span.end_frame) + 1)
    )

    # First pass: inspect stream frame count without retaining all decoded RGB24 arrays in RAM.
    max_roi_frame = -1
    for span in spans:
        span_kind = getattr(span, "kind", "")
        if str(getattr(span_kind, "value", span_kind)) == "clean_passthrough":
            continue
        for roi in getattr(span, "rois", ()):
            max_roi_frame = max(max_roi_frame, int(roi.frame))

    total_frames = 0
    small_frames: list[Any] | None = None
    stream_meta_container = _open_v2_video_container(
        av,
        source_path,
        require_cuda_decode=require_cuda_decode,
        stage="restore",
    )
    with stream_meta_container as container:
        if not container.streams.video:
            raise ValueError("The specialist source has no video stream.")
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        hinted_frames = int(getattr(stream, "frames", 0) or 0)
        if hinted_frames > _SPECIALIST_STREAM_WINDOW_FRAMES:
            # Count exact frames cleanly without buffering RGB arrays.
            for frame_index, _frame in enumerate(container.decode(stream)):
                if frame_index % 64 == 0 and callable(cancel_check) and cancel_check():
                    raise _StopRequested()
                total_frames += 1
        else:
            buffered_frames: list[Any] = []
            buffered_bytes = 0
            switched_to_streaming = False
            for frame_index, frame in enumerate(container.decode(stream)):
                if frame_index % 32 == 0 and callable(cancel_check) and cancel_check():
                    raise _StopRequested()
                total_frames += 1
                if switched_to_streaming:
                    continue
                frame_width = int(getattr(frame, "width", 0) or getattr(stream, "width", 0) or 0)
                frame_height = int(getattr(frame, "height", 0) or getattr(stream, "height", 0) or 0)
                estimated_bytes = frame_width * frame_height * 3
                if (
                    len(buffered_frames) >= _SPECIALIST_STREAM_WINDOW_FRAMES
                    or (
                        estimated_bytes > 0
                        and buffered_bytes + estimated_bytes > _SPECIALIST_STREAM_WINDOW_BYTES
                    )
                ):
                    # Switch before converting another frame so the temporary RGB
                    # array cannot push the retained first-pass buffer over budget.
                    buffered_frames.clear()
                    buffered_bytes = 0
                    switched_to_streaming = True
                    continue
                rgb = frame.to_ndarray(format="rgb24")
                if buffered_bytes + int(rgb.nbytes) > _SPECIALIST_STREAM_WINDOW_BYTES:
                    # The source's frame-count hint can be absent or wrong. Drop the
                    # partial buffer and decode again through bounded windows below.
                    buffered_frames.clear()
                    buffered_bytes = 0
                    switched_to_streaming = True
                    continue
                buffered_frames.append(rgb)
                buffered_bytes += int(rgb.nbytes)
            if not switched_to_streaming:
                small_frames: list[Any] | None = buffered_frames

    if max_roi_frame >= total_frames:
        raise ValueError("A restoration ROI references a frame outside the decoded source.")

    per_frame_regions_by_idx: dict[int, list[Any]] = {}
    per_frame_shots_by_idx: dict[int, int] = {}
    for span in spans:
        span_kind = getattr(span, "kind", "")
        kind = str(getattr(span_kind, "value", span_kind))
        if kind == "clean_passthrough":
            continue
        shot_id = getattr(span, "shot_id", None)
        shot_index = shot_id if type(shot_id) is int else 0
        confidence_value = getattr(span, "confidence", None)
        confidence = 1.0 if confidence_value is None else float(confidence_value)
        for roi in getattr(span, "rois", ()):
            frame_index = int(roi.frame)
            per_frame_regions_by_idx.setdefault(frame_index, []).append(
                RegionPlan(
                    kind=kind,
                    box=(int(roi.x0), int(roi.y0), int(roi.x1), int(roi.y1)),
                    confidence=confidence,
                )
            )
            per_frame_shots_by_idx[frame_index] = shot_index

    def _build_frame_regions(global_start: int, count: int) -> tuple[Any, ...]:
        return tuple(
            FrameRegions(
                local_idx,
                tuple(
                    sorted(
                        per_frame_regions_by_idx.get(global_start + local_idx, ()),
                        key=lambda item: (item.box[1], item.box[0], item.box[3], item.box[2]),
                    )
                ),
                per_frame_shots_by_idx.get(global_start + local_idx, 0),
            )
            for local_idx in range(count)
        )

    face_backend = str(specialist_kwargs.get("face_backend", "gfpgan")) if face_enhancement else "off"
    restore_config = restore_kwargs.get("config")
    active_strength = getattr(restore_config, "strength", None)
    ltx_strength = (
        float(active_strength)
        if isinstance(active_strength, (int, float)) and not isinstance(active_strength, bool)
        else 1.05
    )
    selected = selected_artifact_types
    blur_type_ids = {
        "localized_censor_blur",
        "face_blur",
        "motion_blur",
        "frosted_glass_blur",
    }
    blur_selected = selected is None or bool(blur_type_ids.intersection(selected))
    blur_backend = str(specialist_kwargs.get("blur_backend", "auto")) if blur_selected else "off"
    specialist_config = MultiSpecialistConfig(
        device=device,
        performance_mode=performance_mode,
        restore_general_enabled=restore_general,
        face_backend=face_backend,
        enable_face_identity_lock=face_identity_lock,
        reference_face_path=specialist_kwargs.get("reference_face_path"),
        reference_frame_index=specialist_kwargs.get("reference_frame_index"),
        face_fidelity=float(specialist_kwargs.get("face_fidelity", 0.7)),
        adapter_path=(
            str(active_lora_modules[0]["path"])
            if active_lora_modules
            else (active_lora_paths[0] if active_lora_paths else None)
        ),
        lora_strength=configured_lora_strength,
        lora_modules=tuple(specialist_lora_modules),
        gpu_memory_cap_percent=specialist_kwargs.get("gpu_memory_cap_percent", 90),
        ltx_strength=ltx_strength,
        blur_backend=blur_backend,
        body_mosaic_model=str(specialist_kwargs.get("body_mosaic_model", "kiyo-v4")),
        weights_root=(
            Path(specialist_kwargs["weights_root"])
            if specialist_kwargs.get("weights_root") is not None
            else None
        ),
    )
    identity_locker = None
    if face_identity_lock:
        from nirmal.engines.face_identity import FaceIdentityConfig, FaceIdentityLocker

        identity_locker = FaceIdentityLocker(
            FaceIdentityConfig(
                swapper_backend="hyperswap_1a_256",
                allow_non_commercial_identity_models=(
                    specialist_kwargs.get("allow_non_commercial_identity_models", False) is True
                ),
                reference_frame_index=specialist_kwargs.get("reference_frame_index"),
                face_fidelity=float(specialist_kwargs.get("face_fidelity", 0.7)),
                model_dir=specialist_kwargs.get("weights_root"),
                weights_roots=(
                    tuple(
                        Path(root)
                        for root in (
                            [specialist_kwargs["weights_root"]]
                            + list(
                                specialist_kwargs["local_runtime"].restoration_roots()
                                if specialist_kwargs.get("local_runtime") is not None
                                else ()
                            )
                        )
                    )
                    if specialist_kwargs.get("weights_root") is not None
                    or specialist_kwargs.get("local_runtime") is not None
                    else None
                ),
            )
        )
    orchestrator = MultiSpecialistOrchestrator(
        config=specialist_config,
        face_identity_refiner=identity_locker,
        local_runtime=specialist_kwargs.get("local_runtime"),
    )
    try:
        if small_frames is not None:
            regions = _build_frame_regions(0, len(small_frames))
            adapter_result = orchestrator.restore_frames_to_sink(
                small_frames,
                regions,
                _active_replacement_sink(frame_sink, active_frame_indices),
                cancel_check=cancel_check if callable(cancel_check) else None,
            )
            frames_written = adapter_result.get("frames_written") if isinstance(adapter_result, Mapping) else None
            completed = type(frames_written) is int and frames_written == total_frames
        else:
            # Bounded window streaming: only decode/restore windows that contain active frames.
            frames_written = 0
            completed = True
            stream_container = _open_v2_video_container(
                av,
                source_path,
                require_cuda_decode=require_cuda_decode,
                stage="restore",
            )
            with stream_container as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_type = "AUTO"
                chunk: list[Any] = []
                chunk_start = 0
                window_frames = _specialist_stream_window_frames(
                    int(stream.codec_context.width or stream.width),
                    int(stream.codec_context.height or stream.height),
                )

                def _flush_chunk(start_idx: int, frames_buf: list[Any]) -> bool:
                    nonlocal frames_written
                    if not frames_buf:
                        return True
                    window_end = start_idx + len(frames_buf)
                    window_active = any(start_idx <= idx < window_end for idx in active_frame_indices)
                    if not window_active:
                        frames_written += len(frames_buf)
                        frames_buf.clear()
                        return True

                    def _offset_sink(local_idx: int, out_frame: Any) -> None:
                        global_idx = start_idx + local_idx
                        if global_idx in active_frame_indices:
                            frame_sink(global_idx, out_frame)

                    res = orchestrator.restore_frames_to_sink(
                        frames_buf,
                        _build_frame_regions(start_idx, len(frames_buf)),
                        _offset_sink,
                        cancel_check=cancel_check if callable(cancel_check) else None,
                    )
                    written = res.get("frames_written") if isinstance(res, Mapping) else None
                    ok = type(written) is int and written == len(frames_buf)
                    if ok:
                        frames_written += written
                    frames_buf.clear()
                    return ok

                for frame_index, frame in enumerate(container.decode(stream)):
                    if frame_index % 32 == 0 and callable(cancel_check) and cancel_check():
                        raise _StopRequested()
                    if not chunk:
                        chunk_start = frame_index
                    chunk_has_active = any(
                        chunk_start <= idx < chunk_start + window_frames
                        for idx in active_frame_indices
                    )
                    if chunk_has_active:
                        chunk.append(frame.to_ndarray(format="rgb24"))
                    else:
                        chunk.append(None)
                    if len(chunk) >= window_frames:
                        if not _flush_chunk(chunk_start, chunk):
                            completed = False
                            break
                if completed and chunk:
                    completed = _flush_chunk(chunk_start, chunk)
            completed = completed and frames_written == total_frames
    finally:
        if identity_locker is not None:
            identity_locker.close()

    return _SpecialistSinkResult(
        status="completed" if completed else "failed",
        error_code=None if completed else "specialist_restore_incomplete",
    )


class _ExecutionError(RuntimeError):
    """Typed, non-crashing stage failure persisted as an error envelope."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        stage: str | None = None,
        remediation: str | None = None,
        recoverable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.remediation = remediation
        self.recoverable = recoverable


class _SubtitleExecutionError(_ExecutionError):
    """Subtitle-only failure (kept for the original subtitle execution path)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, stage="assemble")


class _StopRequested(Exception):
    """A durable Stop/Cancel (or shutdown) reached a work boundary."""


def _manual_scan_rois(
    settings: Mapping[str, Any], *, frame_count: int, width: int, height: int
) -> tuple[Any, ...]:
    """Convert normalized editor brush strokes to the scanner's local ROI type."""
    from nirmal.scanner.types import Box, ManualROI

    mode = str(settings.get("coverage_mode", "auto_spans"))
    if mode == "auto_spans":
        return ()
    if frame_count < 1 or width < 1 or height < 1:
        raise _ExecutionError("manual_coverage_invalid", "Manual coverage needs a non-empty source video.", stage="scan")
    if mode == "full_frame":
        return (ManualROI(0, frame_count - 1, "mosaic_ltx", Box(0.0, 0.0, float(width), float(height))),)
    if mode != "manual_brush":
        raise _ExecutionError("coverage_mode_unsupported", "The selected coverage mode is unsupported.", stage="scan")
    strokes = settings.get("manual_strokes", [])
    if not isinstance(strokes, Sequence) or isinstance(strokes, (str, bytes)) or not strokes:
        raise _ExecutionError("manual_strokes_required", "Manual Brush coverage needs at least one brush stroke.", stage="scan")

    parsed: list[tuple[int, int, bool, tuple[float, float, float, float]]] = []
    for stroke in strokes:
        if not isinstance(stroke, Mapping):
            raise _ExecutionError("manual_stroke_invalid", "A manual brush stroke is malformed.", stage="scan")
        start = stroke.get("start_frame", stroke.get("frame_index"))
        end = stroke.get("end_frame", stroke.get("frame_index"))
        points = stroke.get("points")
        radius = stroke.get("radius_px")
        propagate = stroke.get("propagate_mode", "none")
        if propagate == "optical_flow":
            raise _ExecutionError(
                "manual_optical_flow_unavailable",
                "Optical-flow brush propagation is unavailable in this local worker build; use no propagation or bbox tracking.",
                stage="scan",
            )
        if propagate not in {"none", "bbox_track"}:
            raise _ExecutionError("manual_stroke_invalid", "A manual brush propagation mode is unsupported.", stage="scan")
        if propagate == "none":
            start = end = stroke.get("frame_index")
        if (
            type(start) is not int or type(end) is not int or start < 0 or end < start or end >= frame_count
            or not isinstance(points, Sequence) or isinstance(points, (str, bytes)) or not points
            or isinstance(radius, bool) or not isinstance(radius, (int, float)) or not math.isfinite(float(radius)) or radius <= 0
        ):
            raise _ExecutionError("manual_stroke_invalid", "A manual brush stroke has invalid frame, point, or radius data.", stage="scan")
        normalized: list[tuple[float, float]] = []
        for point in points:
            if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) != 2:
                raise _ExecutionError("manual_stroke_invalid", "Manual brush points must be normalized x/y pairs.", stage="scan")
            x, y = point
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not 0.0 <= float(v) <= 1.0 for v in (x, y)):
                raise _ExecutionError("manual_stroke_invalid", "Manual brush point coordinates must be in [0, 1].", stage="scan")
            normalized.append((float(x) * width, float(y) * height))
        x0 = max(0.0, min(x for x, _ in normalized) - float(radius))
        y0 = max(0.0, min(y for _, y in normalized) - float(radius))
        x1 = min(float(width), max(x for x, _ in normalized) + float(radius) + 1.0)
        y1 = min(float(height), max(y for _, y in normalized) + float(radius) + 1.0)
        if x1 <= x0 or y1 <= y0:
            continue
        parsed.append((int(start), int(end), stroke.get("erase") is True, (x0, y0, x1, y1)))

    if not any(not erase for _, _, erase, _ in parsed):
        raise _ExecutionError("manual_strokes_required", "Manual Brush coverage has no active paint strokes.", stage="scan")

    boundaries = sorted({point for start, end, _, _ in parsed for point in (start, end + 1)})
    output: list[Any] = []
    for left, right_exclusive in zip(boundaries, boundaries[1:]):
        right = right_exclusive - 1
        if right < left:
            continue
        active = [item for item in parsed if item[0] <= left and item[1] >= right]
        erasers = [item[3] for item in active if item[2]]
        for _, _, is_erase, raw_box in active:
            if is_erase:
                continue
            fragments = [raw_box]
            for ex0, ey0, ex1, ey1 in erasers:
                next_fragments: list[tuple[float, float, float, float]] = []
                for x0, y0, x1, y1 in fragments:
                    ix0, iy0, ix1, iy1 = max(x0, ex0), max(y0, ey0), min(x1, ex1), min(y1, ey1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        next_fragments.append((x0, y0, x1, y1))
                        continue
                    next_fragments.extend((piece for piece in (
                        (x0, y0, x1, iy0), (x0, iy1, x1, y1),
                        (x0, iy0, ix0, iy1), (ix1, iy0, x1, iy1),
                    ) if piece[2] > piece[0] and piece[3] > piece[1]))
                fragments = next_fragments
            for x0, y0, x1, y1 in fragments:
                output.append(ManualROI(left, right, "mosaic_ltx", Box(x0, y0, x1, y1)))
    if not output:
        raise _ExecutionError("manual_strokes_empty", "The eraser removed every manual brush region.", stage="scan")
    return tuple(output)


# ---------------------------------------------------------------------------
# Injectable stage bindings (defaults are the real modules)
# ---------------------------------------------------------------------------


def _default_load_detector(
    weights_root: str,
    device: str,
    temp_dir: str | None,
    *,
    local_runtime: Any = None,
) -> Any:
    from nirmal.scanner import RfdetrDetector

    return RfdetrDetector.load_verified(
        weights_root,
        device=device,
        temp_dir=temp_dir,
        local_runtime=local_runtime,
    )


def _default_load_verification_detector(settings: dict[str, Any], weights_root: str, device: str, temp_dir: str | None) -> Any:
    from nirmal.verifier.rfdetr import RfdetrResidualBlockDetector

    return RfdetrResidualBlockDetector.load_verified(
        weights_root,
        device=device,
        temp_dir=temp_dir,
        threshold=get_sensitivity_calibration(settings.get("sensitivity", "balanced")).detector_threshold,
        prior_demosaic_sensitivity=settings.get("prior_demosaic_sensitivity", "normal"),
        include_kinds=("mosaic_ltx", "prior_demosaic_rescue"),
    )


def _default_create_upscaler(
    model_id: str,
    weights_root: str | None,
    geometry: Any,
    *,
    device_policy: str = "auto",
    device_ids: list[str] | None = None,
    precision: str = "auto",
) -> Any:
    from nirmal.upscale.spandrel_adapter import create_spandrel_adapter

    return _call_with_supported_kwargs(
        create_spandrel_adapter,
        model_id,
        weights_root,
        geometry,
        device_policy=device_policy,
        device_ids=list(device_ids or []),
        precision=precision,
    )


def _lazy(module: str, name: str) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        import importlib

        return getattr(importlib.import_module(module), name)(*args, **kwargs)

    call.__name__ = name
    setattr(call, "_is_default_lazy_binding", True)
    return call


@dataclass
class V2StageBindings:
    """Stage entry points used by the executor.

    Production uses the defaults (the real scanner, LTX worker, verifier,
    verified muxer, Spandrel adapter, and subtitle engine). Tests can supply
    deterministic doubles to exercise the real media, store, and control flow
    without model weights; such runs are plumbing checks, not inference.
    """

    load_detector: Callable[[str, str, str | None], Any] = _default_load_detector
    load_verification_detector: Callable[[dict[str, Any], str, str, str | None], Any] = _default_load_verification_detector
    create_restore_worker: Callable[..., Any] | None = None
    create_upscaler: Callable[..., Any] = _default_create_upscaler
    generate_subtitles: Callable[..., Any] = generate_subtitles
    scan_video: Callable[..., Any] = field(default_factory=lambda: _lazy("nirmal.scanner", "scan_video"))
    restore_manifest: Callable[..., Any] = field(default_factory=lambda: _lazy("nirmal.restore", "restore_manifest"))
    verify_frame_pairs: Callable[..., Any] = field(default_factory=lambda: _lazy("nirmal.verifier", "verify_frame_pairs"))
    assemble_verified_output: Callable[..., Any] = field(default_factory=lambda: _lazy("nirmal.muxer.verified", "assemble_verified_output"))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _release_cuda_memory() -> None:
    """Free Python references and cached CUDA blocks between model stages."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    with contextlib.suppress(Exception):
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


_VRAM_CACHE: dict[str, Any] = {"at": 0.0, "value": (None, None)}


def _vram_sample() -> tuple[float | None, float | None]:
    """Measured device VRAM in MiB (used, total); ``None`` when unobservable."""
    torch = sys.modules.get("torch")
    if torch is not None:
        with contextlib.suppress(Exception):
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                free, total = torch.cuda.mem_get_info()
                return round((total - free) / 1048576, 1), round(total / 1048576, 1)
    now = time.monotonic()
    if now - _VRAM_CACHE["at"] < 5.0:
        return _VRAM_CACHE["value"]
    value: tuple[float | None, float | None] = (None, None)
    executable = shutil.which("nvidia-smi")
    if executable is not None:
        with contextlib.suppress(Exception):
            result = subprocess.run(
                [executable, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0 and result.stdout.strip():
                used, total = (float(part.strip()) for part in result.stdout.splitlines()[0].split(",")[:2])
                value = (used, total)
    _VRAM_CACHE.update(at=now, value=value)
    return value


def _sha256_file(path: Path, stop: Callable[[], bool] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            if stop is not None and stop():
                raise _StopRequested()
            digest.update(block)
    return digest.hexdigest()


def _validate_adapter_path(
    raw_path: Any,
    *,
    module_id: Any = None,
    manifest: Any = None,
) -> str:
    """Validate a local LoRA file and, when available, its Model Hub pin."""
    if (
        not isinstance(raw_path, str)
        or not raw_path.strip()
        or "\x00" in raw_path
        or raw_path.startswith(("\\\\", "//"))
    ):
        raise ValueError("LoRA adapter path must be a non-empty local path")
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("LoRA adapter path must be absolute and must not contain traversal")
    if candidate.suffix.casefold() != ".safetensors":
        raise ValueError("LoRA adapter path must point to a .safetensors file")
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("LoRA adapter file does not exist") from exc
    if not resolved.is_file():
        raise ValueError("LoRA adapter path must point to an existing file")

    if module_id is not None and manifest is not None:
        loras_getter = getattr(manifest, "loras", None)
        if not callable(loras_getter):
            raise ValueError("configured Model Hub manifest cannot resolve LoRA module ids")
        records = loras_getter()
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise ValueError("configured Model Hub LoRA records are malformed")
        record = next(
            (item for item in records if isinstance(item, Mapping) and item.get("lora_id") == module_id),
            None,
        )
        if record is None:
            raise ValueError("LoRA module_id is not present in the configured Model Hub manifest")
        record_path = record.get("path")
        try:
            pinned_path = Path(str(record_path)).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("Model Hub LoRA record does not point to an existing file") from exc
        if os.path.normcase(str(pinned_path)) != os.path.normcase(str(resolved)):
            raise ValueError("LoRA adapter path does not match its Model Hub module_id")
        expected_sha256 = record.get("sha256")
        if expected_sha256:
            expected = str(expected_sha256).lower()
            if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
                raise ValueError("Model Hub LoRA record contains an invalid SHA-256 pin")
            try:
                actual = _sha256_file(resolved)
            except OSError as exc:
                raise ValueError("LoRA adapter could not be hashed against its Model Hub pin") from exc
            if not hmac.compare_digest(actual, expected):
                raise ValueError("LoRA adapter SHA-256 does not match its Model Hub record")
    return str(resolved)


def _replacement_digest_fingerprint(replacement_sha256: Mapping[int, str]) -> str:
    from nirmal.core.checkpoints import identity_fingerprint

    return identity_fingerprint({"replacement_sha256": [[index, digest] for index, digest in sorted(replacement_sha256.items())]})


def _normalized_packet_payload_sha256(
    payload: bytes,
    codec_name: str = "h264",
    *,
    is_annexb: bool = False,
    nal_length_size: int = 4,
) -> str:
    """Delegate packet slice normalization directly to ``nirmal.muxer.smart_splice``."""
    from nirmal.muxer.smart_splice import normalize_packet_payload_sha256

    return str(normalize_packet_payload_sha256(codec_name, payload, is_annexb=is_annexb, nal_length_size=nal_length_size))


def _clean_gop_packet_digests(
    path: Path,
    info: _MediaInfo,
    ranges: tuple[tuple[int, int], ...],
    *,
    time_shift_seconds: float = 0.0,
) -> tuple[tuple[str, ...], ...]:
    import av

    from nirmal.muxer.smart_splice import _codec_family, _nal_config, _payload_is_annexb

    frame_times_exact = {Fraction(pts) * info.time_base: index for index, pts in enumerate(info.frame_pts)}
    frame_times_sorted = [(float(Fraction(pts) * info.time_base), index) for index, pts in enumerate(info.frame_pts)]
    tolerance_s = max(float(info.time_base), 0.002)
    grouped: list[list[tuple[int, str]]] = [[] for _ in ranges]
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        codec_name = str(stream.codec_context.name or "h264")
        family = _codec_family(codec_name) or codec_name
        extradata = bytes(stream.codec_context.extradata or b"")
        nal_length_size = _nal_config(extradata, family)[0]
        for packet in container.demux(stream):
            if packet.size <= 0 or packet.pts is None:
                continue
            time_base = Fraction(packet.time_base or stream.time_base)
            pkt_time = Fraction(int(packet.pts)) * time_base
            frame_index = frame_times_exact.get(pkt_time)
            if frame_index is None:
                adjusted_s = float(pkt_time) - time_shift_seconds
                for target_s, idx in frame_times_sorted:
                    if abs(adjusted_s - target_s) <= tolerance_s:
                        frame_index = idx
                        break
            if frame_index is None:
                continue
            for range_index, (start, end) in enumerate(ranges):
                if start <= frame_index <= end:
                    payload = bytes(packet)
                    is_annexb = _payload_is_annexb(payload, nal_length_size)
                    grouped[range_index].append((
                        frame_index,
                        _normalized_packet_payload_sha256(
                            payload,
                            family,
                            is_annexb=is_annexb,
                            nal_length_size=nal_length_size,
                        ),
                    ))
                    break
    return tuple(tuple(value for _index, value in sorted(items, key=lambda item: item[0])) for items in grouped)


def _tool(name: str) -> str:
    executable = resolve_media_tool(name) if name in {"ffmpeg", "ffprobe"} else shutil.which(name)
    if executable is None:
        raise _ExecutionError(
            f"{name}_unavailable",
            f"{name} is required for this v2 stage.",
            remediation=f"Install {name} locally or configure its Nirmal media-tool path, then restart Nirmal Core.",
        )
    return executable


def _ffprobe_json(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        raise _ExecutionError("probe_failed", "ffprobe could not read the media file.")
    try:
        data = json.loads(result.stdout)
    except ValueError as exc:
        raise _ExecutionError("probe_failed", "ffprobe returned malformed output.") from exc
    return data if isinstance(data, dict) else {}


_ENCODER_CACHE: dict[str, frozenset[str]] = {}


def _ffmpeg_encoders() -> frozenset[str]:
    if "value" not in _ENCODER_CACHE:
        result = subprocess.run(
            [_tool("ffmpeg"), "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        names: set[str] = set()
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) >= 2 and len(fields[0]) == 6 and fields[0][0] == "V":
                names.add(fields[1])
        _ENCODER_CACHE["value"] = frozenset(names)
    return _ENCODER_CACHE["value"]


def _available_frame_mux_encoders() -> frozenset[str]:
    """Return encoder names visible to PyAV's direct FrameMuxConfig path."""

    try:
        import av
    except ImportError:
        return _ffmpeg_encoders()
    return frozenset(getattr(av, "codecs_available", ()))


@dataclass(frozen=True)
class _MediaInfo:
    path: Path
    width: int
    height: int
    pixel_format: str
    fps: Fraction
    time_base: Fraction
    frame_pts: tuple[int, ...]
    video_start_seconds: float | None
    audio_start_seconds: float | None
    audio_stream_count: int
    subtitle_codecs: tuple[str | None, ...]
    color: dict[str, str | None]
    color_tags: tuple[int, int, int, int]

    @property
    def frame_count(self) -> int:
        return len(self.frame_pts)

    @property
    def frame_duration(self) -> Fraction:
        return Fraction(self.fps.denominator, self.fps.numerator)

    @property
    def duration_seconds(self) -> float:
        if not self.frame_pts:
            return 0.0
        return float(Fraction(self.frame_pts[-1] - self.frame_pts[0]) * self.time_base + self.frame_duration)


def _open_v2_video_container(
    av: Any,
    path: str | Path,
    *,
    require_cuda_decode: bool,
    stage: str,
) -> Any:
    if not require_cuda_decode:
        return av.open(str(path), mode="r")
    try:
        hwaccel = av.codec.hwaccel.HWAccel(
            device_type="cuda",
            allow_software_fallback=False,
        )
        return av.open(str(path), mode="r", hwaccel=hwaccel)
    except Exception as exc:
        raise _ExecutionError(
            "cuda_decode_unavailable",
            "Turbo requires CUDA video decode, and software decode fallback is disabled.",
            stage=stage,
            remediation="Install a PyAV/FFmpeg build with CUDA decoding enabled and verify the NVIDIA driver.",
            recoverable=True,
        ) from exc


def _decoded_pts(
    path: Path,
    stop: Callable[[], bool] | None = None,
    *,
    require_cuda_decode: bool = False,
) -> tuple[list[int], Fraction, Fraction, tuple[int, int, int, int], int, int]:
    import av

    with _open_v2_video_container(
        av,
        path,
        require_cuda_decode=require_cuda_decode,
        stage="probe",
    ) as container:
        if not container.streams.video:
            raise _ExecutionError("no_video_stream", "The media file has no video stream.")
        stream = container.streams.video[0]
        stream.cctx.thread_type = "AUTO"
        time_base = stream.time_base
        rate = stream.average_rate or stream.guessed_rate
        if time_base is None or rate is None or rate.numerator <= 0:
            raise _ExecutionError("unknown_frame_rate", "The video stream has no usable time base or frame rate.")
        codec = stream.codec_context
        tags = (int(codec.color_primaries or 2), int(codec.color_trc or 2), int(codec.colorspace or 2), int(codec.color_range or 0))
        pts: list[int] = []
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise _ExecutionError("missing_pts", "A decoded video frame has no presentation timestamp.")
            value = int(frame.pts)
            if pts and value <= pts[-1]:
                raise _ExecutionError("non_monotonic_pts", "Decoded video timestamps are not strictly increasing.")
            pts.append(value)
            if stop is not None and index % 256 == 0 and stop():
                raise _StopRequested()
        if not pts:
            raise _ExecutionError("empty_video", "The video stream contains no decodable frames.")
        return pts, Fraction(time_base.numerator, time_base.denominator), Fraction(rate.numerator, rate.denominator), tags, int(codec.width), int(codec.height)


def _media_info(
    path: Path,
    stop: Callable[[], bool] | None = None,
    *,
    require_cuda_decode: bool = False,
) -> _MediaInfo:
    probe = _ffprobe_json(path)
    streams = [item for item in probe.get("streams", []) if isinstance(item, dict)]
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    if video is None:
        raise _ExecutionError("no_video_stream", "The media file has no video stream.")
    audio = [item for item in streams if item.get("codec_type") == "audio"]
    subtitles = [item for item in streams if item.get("codec_type") == "subtitle"]
    pts, time_base, fps, tags, width, height = _decoded_pts(
        path,
        stop,
        require_cuda_decode=require_cuda_decode,
    )

    def start(item: dict[str, Any] | None) -> float | None:
        try:
            return float(item["start_time"]) if item and item.get("start_time") not in {None, "N/A"} else None
        except (TypeError, ValueError):
            return None

    def color_name(key: str) -> str | None:
        value = video.get(key)
        return value if isinstance(value, str) and value not in {"unknown", "N/A", "reserved"} else None

    return _MediaInfo(
        path=path,
        width=width,
        height=height,
        pixel_format=str(video.get("pix_fmt") or "unknown"),
        fps=fps,
        time_base=time_base,
        frame_pts=tuple(pts),
        video_start_seconds=start(video),
        audio_start_seconds=start(audio[0]) if audio else None,
        audio_stream_count=len(audio),
        subtitle_codecs=tuple(item.get("codec_name") for item in subtitles),
        color={key: color_name(key) for key in ("color_primaries", "color_transfer", "color_space", "color_range")},
        color_tags=tags,
    )


def _upscale_color_matrix(source_info: _MediaInfo, *, preserve_source: bool) -> Any:
    """Select the matrix used for RGB decode/encode from the source color metadata."""
    from av.video.reformatter import Colorspace

    if not preserve_source:
        return Colorspace.ITU709
    source_space = str(source_info.color.get("color_space") or "").casefold()
    if source_space in {"bt470bg", "bt470m", "smpte170m", "itu601", "bt601"}:
        return Colorspace.ITU601
    if source_space in {"bt2020nc", "bt2020_ncl", "bt2020c", "bt2020_cl", "bt2020"}:
        return Colorspace.BT2020
    if source_space in {"fcc"}:
        return Colorspace.FCC
    if source_space in {"smpte240m"}:
        return Colorspace.SMPTE240M
    return Colorspace.ITU709


def _audio_packet_digests(path: Path) -> list[tuple[int, str, float | None, float | None, float]]:
    """Per audio stream payload digest and measured packet timeline in stream order."""
    import av

    with av.open(str(path), mode="r") as container:
        audio = list(container.streams.audio)
        if not audio:
            return []
        digests = {stream.index: hashlib.sha256() for stream in audio}
        counts = dict.fromkeys(digests, 0)
        starts: dict[int, Fraction | None] = dict.fromkeys(digests)
        ends: dict[int, Fraction | None] = dict.fromkeys(digests)
        resolutions = {
            stream.index: Fraction(stream.time_base.numerator, stream.time_base.denominator)
            for stream in audio
            if stream.time_base is not None
        }
        for packet in container.demux(*audio):
            if packet.size == 0:
                continue
            stream_id = packet.stream.index
            payload = bytes(packet)
            digests[stream_id].update(payload)
            counts[stream_id] += 1
            time_base = resolutions.get(stream_id)
            if packet.pts is not None and time_base is not None:
                packet_start = int(packet.pts) * time_base
                packet_end = packet_start + max(0, int(packet.duration or 0)) * time_base
                starts[stream_id] = packet_start if starts[stream_id] is None else min(starts[stream_id], packet_start)
                ends[stream_id] = packet_end if ends[stream_id] is None else max(ends[stream_id], packet_end)
        result: list[tuple[int, str, float | None, float | None, float]] = []
        for stream in audio:
            stream_id = stream.index
            start = starts[stream_id]
            end = ends[stream_id]
            duration = float(end - start) if start is not None and end is not None else None
            resolution = float(resolutions.get(stream_id, Fraction(1, 1000)))
            result.append((counts[stream_id], digests[stream_id].hexdigest(), float(start) if start is not None else None, duration, resolution))
        return result


def _resize_rgb(pixels: Any, width: int, height: int) -> Any:
    import av
    import numpy as np

    if pixels.shape[1] == width and pixels.shape[0] == height:
        return pixels
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")
    return frame.reformat(width=width, height=height, format="rgb24", interpolation="LANCZOS").to_ndarray()


@dataclass(frozen=True)
class _ScalePlan:
    scaled_width: int
    scaled_height: int
    output_width: int
    output_height: int
    crop: tuple[int, int] | None
    pad: tuple[int, int] | None
    beyond_native: bool


def _even(value: float) -> int:
    rounded = max(2, int(round(value)))
    return rounded - (rounded % 2)


def _scale_plan(scale: dict[str, Any], target_policy: str, width: int, height: int, native: int) -> _ScalePlan:
    if scale.get("kind") == "factor":
        factor = float(scale["value"])
        if factor > native:
            raise _ExecutionError("scale_unsupported", "The requested scale exceeds the verified model's native scale.", stage="upscale")
        out_w, out_h = _even(width * factor), _even(height * factor)
        return _ScalePlan(out_w, out_h, out_w, out_h, None, None, False)
    target_w, target_h = int(scale["width"]), int(scale["height"])
    target_w, target_h = target_w - target_w % 2, target_h - target_h % 2
    if target_w < 2 or target_h < 2:
        raise _ExecutionError("scale_unsupported", "The requested target geometry is too small.", stage="upscale")
    fit = min(target_w / width, target_h / height)
    cover = max(target_w / width, target_h / height)
    if target_policy == "crop":
        scaled_w, scaled_h = max(target_w, _even(width * cover)), max(target_h, _even(height * cover))
        return _ScalePlan(scaled_w, scaled_h, target_w, target_h, ((scaled_w - target_w) // 2, (scaled_h - target_h) // 2), None, cover > native)
    scaled_w, scaled_h = min(target_w, _even(width * fit)), min(target_h, _even(height * fit))
    if target_policy == "pad":
        return _ScalePlan(scaled_w, scaled_h, target_w, target_h, None, ((target_w - scaled_w) // 2, (target_h - scaled_h) // 2), fit > native)
    return _ScalePlan(scaled_w, scaled_h, scaled_w, scaled_h, None, None, fit > native)


def _apply_scale_plan(pixels: Any, plan: _ScalePlan) -> Any:
    import numpy as np

    resized = _resize_rgb(pixels, plan.scaled_width, plan.scaled_height)
    if plan.crop is not None:
        x, y = plan.crop
        return np.ascontiguousarray(resized[y:y + plan.output_height, x:x + plan.output_width])
    if plan.pad is not None:
        x, y = plan.pad
        canvas = np.zeros((plan.output_height, plan.output_width, 3), dtype=np.uint8)
        canvas[y:y + plan.scaled_height, x:x + plan.scaled_width] = resized
        return canvas
    return resized


def _is_cuda_oom(exc: BaseException) -> bool:
    torch = sys.modules.get("torch")
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None) if torch is not None else None
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).casefold()


class _FrameUpscaler:
    """Run a verified frame adapter full-frame or in fixed-size overlapping tiles.

    Tiles always have the adapter's exact input geometry (edge tiles shift
    inward instead of padding), so one verified adapter instance serves every
    tile. Full-frame inference falls back to tiling on a CUDA out-of-memory.
    """

    def __init__(
        self,
        create: Callable[..., Any],
        model_id: str,
        weights_root: str | None,
        geometry: Any,
        tile_size: int | None,
        tile_overlap: int | None,
        *,
        device_policy: str = "auto",
        device_ids: list[str] | None = None,
        precision: str = "auto",
    ) -> None:
        self._create = create
        self._model_id = model_id
        self._weights_root = weights_root
        self._geometry = geometry
        self._create_options = {
            "device_policy": device_policy,
            "device_ids": list(device_ids or []),
            "precision": precision,
        }
        self._adapter: Any = None
        self.tile: int | None = None
        self.overlap = 0
        self.crop_hw: tuple[int, int] | None = None
        if tile_size is None:
            self._adapter = self._create_adapter(geometry)
        else:
            self._init_tiled(int(tile_size), int(tile_overlap or 0))
        capabilities = self._adapter.capabilities()
        factors = [float(value) for value in capabilities.scale_factors]
        if not factors or factors[0] <= 0 or factors[0] != int(factors[0]):
            raise _ExecutionError("upscale_model_invalid", "The verified model reported an unusable native scale.", stage="upscale")
        self.scale = int(factors[0])
        self.device = str(capabilities.device)
        self.precision = str(capabilities.precision)

    @property
    def mode(self) -> str:
        return "tiled" if self.tile is not None else "full_frame"

    def _init_tiled(self, tile: int, overlap: int) -> None:
        height, width = self._geometry.height, self._geometry.width
        overlap = max(0, min(overlap, tile // 2))
        crop_h = min(height, tile + 2 * overlap)
        crop_w = min(width, tile + 2 * overlap)
        tile_geometry = replace(self._geometry, width=crop_w, height=crop_h, frame_count=None)
        self._adapter = self._create_adapter(tile_geometry)
        self.tile, self.overlap, self.crop_hw = tile, overlap, (crop_h, crop_w)

    def _create_adapter(self, geometry: Any) -> Any:
        return _call_with_supported_kwargs(
            self._create,
            self._model_id,
            self._weights_root,
            geometry,
            **self._create_options,
        )

    def close(self) -> None:
        self._adapter = None
        _release_cuda_memory()

    def _infer(self, pixels: Any, identity: Any) -> Any:
        from nirmal.upscale.contract import WindowSpec

        outputs = self._adapter.process_window([pixels], WindowSpec(identity.index, identity.index + 1, 0, 0), [identity])
        if len(outputs) != 1 or outputs[0].identity != identity:
            raise _ExecutionError("upscale_contract_violation", "The upscaler changed frame identity or count.", stage="upscale")
        return outputs[0].pixels

    def upscale(self, pixels: Any, identity: Any) -> Any:
        if self.tile is None:
            try:
                return self._infer(pixels, identity)
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                logger.warning("Full-frame upscale exhausted GPU memory; switching to %spx tiles.", _DEFAULT_TILE)
                self._adapter = None
                _release_cuda_memory()
                self._init_tiled(_DEFAULT_TILE, _DEFAULT_TILE_OVERLAP)
        return self._tiled(pixels, identity)

    def _tiled(self, pixels: Any, identity: Any) -> Any:
        import numpy as np

        assert self.tile is not None and self.crop_hw is not None
        height, width = pixels.shape[:2]
        crop_h, crop_w = self.crop_hw
        scale = self.scale
        core_h = crop_h - 2 * self.overlap if crop_h < height else height
        core_w = crop_w - 2 * self.overlap if crop_w < width else width
        output = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
        for y0 in range(0, height, max(1, core_h)):
            y1 = min(y0 + core_h, height)
            cy = min(max(y0 - self.overlap, 0), height - crop_h)
            for x0 in range(0, width, max(1, core_w)):
                x1 = min(x0 + core_w, width)
                cx = min(max(x0 - self.overlap, 0), width - crop_w)
                tile = np.ascontiguousarray(pixels[cy:cy + crop_h, cx:cx + crop_w])
                result = self._infer(tile, identity)
                output[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = result[(y0 - cy) * scale:(y1 - cy) * scale, (x0 - cx) * scale:(x1 - cx) * scale]
        return output


class _PartEncoder:
    """High-quality yuv444p H.264 part writer that preserves source PTS and time base."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: Fraction,
        time_base: Fraction,
        color_tags: tuple[int, int, int, int],
        color_matrix: Any = None,
    ) -> None:
        import av
        from av.video.reformatter import Colorspace

        if "libx264" not in av.codecs_available:
            raise _ExecutionError("encoder_missing", "PyAV has no libx264 encoder for verified upscale parts.", stage="upscale")
        self.path = path
        self._time_base = time_base
        self._color_matrix = Colorspace.ITU709 if color_matrix is None else color_matrix
        options = {"video_track_timescale": str(time_base.denominator)} if time_base.numerator == 1 else {}
        self._container = av.open(str(path), mode="w", format="mp4", options=options)
        stream = self._container.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv444p"
        codec.time_base = time_base
        codec.color_primaries, codec.color_trc, codec.colorspace, codec.color_range = color_tags
        codec.options = dict(_PART_ENCODER_OPTIONS)
        stream.time_base = time_base
        self._stream = stream
        self.frames = 0

    def encode(self, pixels: Any, pts: int) -> None:
        import av

        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24").reformat(
            format="yuv444p", dst_colorspace=self._color_matrix
        )
        frame.pts = pts
        frame.time_base = self._time_base
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self.frames += 1

    def close(self) -> None:
        for packet in self._stream.encode(None):
            self._container.mux(packet)
        self._container.close()

    def abort(self) -> None:
        with contextlib.suppress(Exception):
            self._container.close()
        with contextlib.suppress(OSError):
            self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Control and telemetry (used from the pipeline worker thread)
# ---------------------------------------------------------------------------


class _StageControl:
    """Honor durable Stop / Pause / Resume at executor work boundaries."""

    def __init__(self, store: JobStore, job_id: str, stop_event: threading.Event, poll_seconds: float = 0.2) -> None:
        self._store = store
        self._job_id = job_id
        self._stop_event = stop_event
        self._poll = poll_seconds
        self._last_check = 0.0
        self._last_stop_probe = 0.0
        self.current_stage: str | None = None
        self._logged_stage: str | None = None

    def stop_requested(self) -> bool:
        """Non-blocking Stop probe for cancel callbacks; polls the store at most every poll interval."""
        if self._stop_event.is_set():
            return True
        now = time.monotonic()
        if now - self._last_stop_probe < self._poll:
            return False
        self._last_stop_probe = now
        try:
            state = self._store.get_v2_job(self._job_id)["state"]
        except Exception:  # noqa: BLE001 - a vanished job must stop work
            self._stop_event.set()
            return True
        if state in _STOP_STATES:
            self._stop_event.set()
            return True
        return False

    def boundary(self, stage: str) -> None:
        """Block until ``stage`` may run: raises on Stop, waits while paused, re-enters on resume."""
        self.current_stage = stage
        target = _STAGE_STATE[stage]
        while True:
            if self._stop_event.is_set():
                raise _StopRequested()
            snapshot = self._store.get_v2_job(self._job_id)
            state = snapshot["state"]
            if state in _STOP_STATES:
                self._stop_event.set()
                raise _StopRequested()
            if state in {"completed", "failed"}:
                raise _StopRequested()
            if snapshot.get("requested_action") == "pause" and (state in _ACTIVE_STATES or state == "queued"):
                self._store.pause_v2_execution(self._job_id)
                continue
            if state == "paused":
                self._stop_event.wait(self._poll)
                continue
            if state == target and snapshot.get("stage") == stage:
                self._last_check = time.monotonic()
                if self._logged_stage != stage:
                    logger.info(
                        "Entering pipeline stage %s.",
                        stage,
                        extra={"source": "job", "job_id": self._job_id, "stage": stage},
                    )
                    self._logged_stage = stage
                return
            if not self._store.begin_v2_stage(self._job_id, stage):
                self._stop_event.wait(self._poll)

    def check(self, stage: str, *, force: bool = False) -> None:
        """Cheap in-loop boundary: always honors the in-memory stop flag, polls the store at most every poll interval."""
        if self._stop_event.is_set():
            raise _StopRequested()
        now = time.monotonic()
        if force or now - self._last_check >= self._poll:
            self._last_check = now
            self.boundary(stage)


class _Telemetry:
    """Measured progress and ``telemetry_frame`` samples pushed to the v2 event stream."""

    def __init__(self, store: JobStore, job_id: str, stages: tuple[str, ...], interval_seconds: float) -> None:
        self._store = store
        self._job_id = job_id
        total = sum(_STAGE_WEIGHTS[stage] for stage in stages) or 1.0
        self._weights = {stage: _STAGE_WEIGHTS[stage] / total for stage in stages}
        self._interval = interval_seconds
        self._completed: set[str] = set()
        self._stage_fps: dict[str, float] = {}
        self._stage: str | None = None
        self._stage_started = time.monotonic()
        self._samples: deque[tuple[float, int]] = deque(maxlen=32)
        self._last_emit = 0.0
        self._last_log = 0.0
        self.skipped_frames = 0
        self.reconstructed_frames = 0

    def start_stage(self, stage: str) -> None:
        if stage != self._stage:
            self._stage = stage
            self._stage_started = time.monotonic()
            self._samples.clear()

    def finish_stage(self, stage: str, frames: int | None = None) -> None:
        elapsed = time.monotonic() - self._stage_started if self._stage == stage else None
        if frames and elapsed and elapsed > 0:
            self._stage_fps[stage] = frames / elapsed
        self._completed.add(stage)

    def report(
        self,
        stage: str,
        done: int | None,
        total: int | None,
        *,
        force: bool = False,
        event_type: str = "job.state",
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.start_stage(stage)
        now = time.monotonic()
        if done is not None:
            self._samples.append((now, int(done)))
        event_due = force or now - self._last_emit >= self._interval
        log_due = force or now - self._last_log >= 2.0
        if not event_due and not log_due:
            return
        elapsed = now - self._stage_started
        fps_avg = (done / elapsed) if done and elapsed > 0 else None
        fps_current = None
        if len(self._samples) >= 2:
            (t0, f0), (t1, f1) = self._samples[0], self._samples[-1]
            if t1 > t0 and f1 >= f0:
                fps_current = (f1 - f0) / (t1 - t0)
        stage_pct = round(min(100.0, 100.0 * done / total), 2) if done is not None and total else None
        overall = sum(self._weights.get(name, 0.0) for name in self._completed if name != stage)
        if stage_pct is not None:
            overall += self._weights.get(stage, 0.0) * stage_pct / 100.0
        eta = round((total - done) / fps_avg, 1) if fps_avg and total and done is not None and total >= done else None
        used, vram_total = _vram_sample()
        bottleneck = min(self._stage_fps, key=self._stage_fps.__getitem__) if self._stage_fps else None
        if log_due:
            self._last_log = now
            logger.info(
                "Progress: stage=%s stage_pct=%s fps_current=%s fps_avg=%s vram_mb=%s/%s skipped_frames=%s reconstructed_frames=%s eta_sec=%s",
                stage,
                stage_pct,
                round(fps_current, 3) if fps_current is not None else None,
                round(fps_avg, 3) if fps_avg is not None else None,
                used,
                vram_total,
                int(self.skipped_frames),
                int(self.reconstructed_frames),
                eta,
                extra={"source": "gpu", "job_id": self._job_id, "stage": stage},
            )
        if not event_due:
            return
        self._last_emit = now
        telemetry = {
            "fps_current": round(fps_current, 3) if fps_current is not None else None,
            "fps_avg": round(fps_avg, 3) if fps_avg is not None else None,
            "vram_used_mb": used,
            "vram_total_mb": vram_total,
            "stage_name": stage,
            "stage_pct": stage_pct,
            "overall_pct": round(min(100.0, overall * 100.0), 2),
            "eta_sec": eta,
            "skipped_frames": int(self.skipped_frames),
            "reconstructed_frames": int(self.reconstructed_frames),
            "bottleneck_stage": bottleneck,
            "worker_pid": os.getpid(),
        }
        progress: dict[str, Any] = {"frames_done": done, "frames_total": total}
        if extra:
            progress.update(extra)
        with contextlib.suppress(Exception):
            self._store.record_v2_progress(self._job_id, stage=stage, progress=progress, telemetry=telemetry, event_type=event_type)


@dataclass
class _RestoreOutcome:
    replacements: Any = None
    results: tuple[Any, ...] = ()
    source_sha256: str | None = None
    replacement_sha256: dict[int, str] = field(default_factory=dict)
    clean_ranges: tuple[tuple[int, int], ...] = ()

    @property
    def verifications(self) -> tuple[Any, ...]:
        return self.results

    @property
    def has_replacements(self) -> bool:
        return self.replacements is not None and bool(self.replacements.frame_indices)


@dataclass
class _UpscaleOutcome:
    part_paths: list[Path]
    part_ids: list[str]
    frame_count: int
    first_pts: int
    time_base: Fraction
    width: int
    height: int
    model_id: str
    device: str
    precision: str
    inference_mode: str
    beyond_native: bool


@dataclass
class _JobContext:
    job_id: str
    request: dict[str, Any]
    mode: str
    source: Path
    output: Path
    workdir: Path
    control: _StageControl
    telemetry: _Telemetry
    stages: tuple[str, ...]
    candidates: list[Path] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


class ProductionV2Executor:
    """Run real v2 jobs through verified local stages.

    Submission returns once a background task owns the job. Stage work runs on
    a worker thread; Stop and Pause are honored only at work boundaries (scan
    checkpoints, restore windows, upscale frames/parts, between muxes). Video
    jobs are serialized and share the process GPU gate with v1 scans so model
    stages never contend for VRAM; GPU memory is released between stages.
    """

    supported_modes = ALL_V2_MODES

    def __init__(
        self,
        store: JobStore,
        *,
        runtime: LocalRuntime | None = None,
        gpu_gate: Any | None = None,
        bindings: V2StageBindings | None = None,
        progress_interval_seconds: float = 1.0,
    ) -> None:
        self._store = store
        self._runtime = runtime or LocalRuntime()
        self._gpu_gate = gpu_gate
        self._bindings = bindings or V2StageBindings()
        self._progress_interval = progress_interval_seconds
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._worker_futures: dict[str, asyncio.Future[Any]] = {}
        self._performance_mode_metadata: dict[str, str] = {}
        self._metadata_lock = threading.Lock()
        self._video_slot: asyncio.Lock | None = None
        self._closed = False

    @property
    def runtime(self) -> LocalRuntime:
        return self._runtime

    def set_performance_mode_metadata(self, job_id: str, performance_mode: str) -> None:
        if performance_mode not in {"turbo_trt", "balanced", "cinema"}:
            raise ValueError("unsupported performance mode metadata")
        with self._metadata_lock:
            self._performance_mode_metadata[job_id] = performance_mode

    def clear_performance_mode_metadata(self, job_id: str) -> None:
        with self._metadata_lock:
            self._performance_mode_metadata.pop(job_id, None)

    def _performance_mode_for_job(self, job_id: str, default: str = "balanced") -> str:
        with self._metadata_lock:
            return self._performance_mode_metadata.get(job_id, default)

    def _turbo_gpu_required(self, ctx: _JobContext) -> bool:
        request = getattr(ctx, "request", {})
        if not isinstance(request, Mapping):
            return False
        settings = request.get("restoration_settings")
        default = (
            settings.get("performance_mode", "balanced")
            if isinstance(settings, Mapping)
            else "balanced"
        )
        requested = request.get("performance_mode")
        mode = requested if requested in {"turbo_trt", "balanced", "cinema"} else default
        job_id = getattr(ctx, "job_id", None)
        if isinstance(job_id, str) and hasattr(self, "_metadata_lock"):
            mode = self._performance_mode_for_job(job_id, str(mode))
        return mode == "turbo_trt"

    async def submit(
        self,
        job_id: str,
        snapshot: dict[str, Any],
        on_finished: Callable[[str], Awaitable[dict[str, Any]]],
    ) -> None:
        request = snapshot.get("request") or {}
        mode = request.get("mode")
        source = request.get("source")
        if not isinstance(source, dict) or not isinstance(source.get("path"), str) or not source["path"]:
            raise V2WorkerUnavailable("The frozen source path is unavailable.")
        if not isinstance(snapshot.get("output_path"), str) or not snapshot["output_path"]:
            raise V2WorkerUnavailable("The frozen output path is unavailable.")
        if mode == "subtitle_only":
            if request.get("subtitle_action") != "generate":
                raise V2WorkerUnavailable("subtitle_only jobs with existing subtitles are skipped, not executed.")
            if not isinstance(request.get("subtitle"), dict):
                raise V2WorkerUnavailable("The frozen subtitle selection is unavailable.")
        elif mode in VIDEO_REQUIRED_MODES:
            if request.get("convert") is not None and not isinstance(request.get("convert"), dict):
                raise V2WorkerUnavailable("The frozen conversion settings are unavailable.")
            if mode in RESTORATION_MODES and not isinstance(request.get("restoration_settings"), dict):
                raise V2WorkerUnavailable("The frozen restoration settings are unavailable.")
            if mode in UPSCALE_MODES and not isinstance(request.get("upscale"), dict):
                raise V2WorkerUnavailable("The frozen upscale settings are unavailable.")
            if mode in COMBINED_SUBTITLE_MODES:
                action = request.get("subtitle_action")
                if action not in {"generate", "preserve_existing"}:
                    raise V2WorkerUnavailable("The frozen subtitle action is unavailable.")
                if action == "generate" and not isinstance(request.get("subtitle"), dict):
                    raise V2WorkerUnavailable("The frozen subtitle selection is unavailable.")
        elif mode in CONVERT_MODES:
            if not isinstance(request.get("convert"), dict):
                raise V2WorkerUnavailable("The frozen conversion settings are unavailable.")
            if (
                mode == "convert_and_subtitle"
                and request.get("subtitle_action") != "preserve_existing"
                and not isinstance(request.get("subtitle"), dict)
            ):
                raise V2WorkerUnavailable("The frozen subtitle selection is unavailable.")
        else:
            raise V2WorkerUnavailable("Unsupported v2 job mode.")
        if self._closed:
            raise V2WorkerUnavailable("The production v2 executor is shutting down.")
        if job_id in self._tasks:
            return
        stop_event = threading.Event()
        self._stop_events[job_id] = stop_event
        self._tasks[job_id] = asyncio.create_task(self._run(job_id, snapshot, on_finished, stop_event))

    async def request_stop(self, job_id: str) -> None:
        stop_event = self._stop_events.get(job_id)
        if stop_event is not None:
            stop_event.set()

    async def close(self) -> None:
        self._closed = True
        for stop_event in tuple(self._stop_events.values()):
            stop_event.set()
        if self._tasks:
            tasks = tuple(self._tasks.values())
            _done, pending = await asyncio.wait(tasks, timeout=5.0)
            if pending:
                for task in pending:
                    task.cancel()
                # Worker awaits are shielded and drained after cancellation. This
                # can extend shutdown beyond the initial grace period, but keeps
                # cleanup, store access, and GPU ownership valid until threads exit.
                await asyncio.gather(*pending, return_exceptions=True)
                logger.warning("V2 executor tasks exceeded the shutdown grace period and were drained after cancellation was requested.")
        with self._metadata_lock:
            self._performance_mode_metadata.clear()

    async def _run_worker_thread(
        self,
        job_id: str,
        stop_event: threading.Event,
        function: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Run blocking work without allowing task cancellation to outlive its resources."""
        loop = asyncio.get_running_loop()
        worker = loop.run_in_executor(None, partial(function, *args, **kwargs))
        self._worker_futures[job_id] = worker
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            stop_event.set()
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except BaseException:
                    break
            if worker.done() and not worker.cancelled():
                with contextlib.suppress(BaseException):
                    worker.result()
            raise
        finally:
            if self._worker_futures.get(job_id) is worker:
                self._worker_futures.pop(job_id, None)

    async def _run(
        self,
        job_id: str,
        snapshot: dict[str, Any],
        on_finished: Callable[[str], Awaitable[dict[str, Any]]],
        stop_event: threading.Event,
    ) -> None:
        try:
            if (snapshot.get("request") or {}).get("mode") == "subtitle_only":
                await self._run_subtitle_only(job_id, snapshot, stop_event)
            else:
                await self._run_video(job_id, snapshot, stop_event)
        except Exception as exc:  # noqa: BLE001 - retain an unexpected worker traceback in terminal logs
            logger.error(
                "v2 job runner failed unexpectedly.",
                exc_info=exc,
                extra={"source": "job", "job_id": job_id, "stage": "worker"},
            )
            raise
        finally:
            self._stop_events.pop(job_id, None)
            self.clear_performance_mode_metadata(job_id)
            if self._tasks.get(job_id) is asyncio.current_task():
                self._tasks.pop(job_id, None)
            try:
                await on_finished(job_id)
            except Exception as exc:  # noqa: BLE001 - cleanup must not become a second worker failure
                logger.error(
                    "v2 job completion callback failed.",
                    exc_info=exc,
                    extra={"source": "job", "job_id": job_id, "stage": "cleanup"},
                )

    # ------------------------------------------------------------------
    # subtitle_only (original verified path)
    # ------------------------------------------------------------------

    async def _run_subtitle_only(self, job_id: str, snapshot: dict[str, Any], stop_event: threading.Event) -> None:
        candidate: Path | None = None
        subtitle_path: Path | None = None
        sidecar_output: Path | None = None
        gpu_owner = f"v2-subtitle:{job_id}"
        gpu_held = False
        stage = "start"
        logger.info(
            "Starting subtitle-only v2 job.",
            extra={"source": "job", "job_id": job_id, "stage": stage},
        )
        try:
            started = await self._run_worker_thread(job_id, stop_event, self._store.begin_v2_subtitle_execution, job_id)
            if not started:
                return

            request = snapshot["request"]
            stage = "subtitle"
            source = Path(request["source"]["path"])
            output = Path(snapshot["output_path"])
            self._verify_input_identity(source, request.get("input_identity"))
            if not await self._at_work_boundary(job_id, stop_event):
                return

            subtitle = request["subtitle"]
            overwrite = (request.get("output") or {}).get("overwrite") == "replace"
            if subtitle.get("sidecar_srt"):
                sidecar_output = output.with_suffix(".srt")
                if sidecar_output.exists() and not overwrite:
                    raise _SubtitleExecutionError("output_collision", "The requested SRT sidecar already exists.")
            if subtitle.get("device", "auto") in {"auto", "cuda"} and self._gpu_gate is not None:
                gpu_held = await self._acquire_gpu(job_id, gpu_owner, stop_event)
                if not gpu_held:
                    return
            model_root = self._runtime.subtitle_model_root()
            try:
                result = await self._run_worker_thread(
                    job_id,
                    stop_event,
                    _call_with_supported_kwargs,
                    self._bindings.generate_subtitles,
                    source,
                    **({"model_root": model_root} if model_root else {}),
                    checkpoint=subtitle["checkpoint"],
                    device=subtitle["device"],
                    vad_filter=subtitle.get("vad_filter", False),
                    source_language=subtitle.get("source_language", "auto"),
                    task=subtitle.get("task", "auto"),
                    sidecar_srt=subtitle.get("sidecar_srt", False),
                )
            except SubtitleEngineError as exc:
                raise _SubtitleExecutionError(exc.reason_code, "Local subtitle generation failed.") from exc
            if result.status != "generated" or not isinstance(result.srt, str) or not result.srt.strip():
                raise _SubtitleExecutionError("source_changed", "The source no longer matches the subtitle-only request.")
            self._verify_input_identity(source, request.get("input_identity"))
            if not await self._at_work_boundary(job_id, stop_event):
                return

            output.parent.mkdir(parents=True, exist_ok=True)
            subtitle_path = self._write_srt(output.parent, f".{output.stem}.nirmal-{uuid.uuid4().hex}", result.srt)
            candidate = output.with_name(f".{output.stem}.nirmal-{uuid.uuid4().hex}.candidate{output.suffix}")
            stage = "assemble"
            logger.info(
                "Muxing generated subtitles into the output candidate.",
                extra={"source": "job", "job_id": job_id, "stage": stage},
            )
            try:
                mux_result = await self._run_worker_thread(
                    job_id,
                    stop_event,
                    mux_generated_english_subtitles,
                    video_path=source,
                    subtitle_path=subtitle_path,
                    output_path=candidate,
                    overwrite=False,
                )
            except SubtitleMuxError as exc:
                raise _SubtitleExecutionError("subtitle_mux_failed", "The generated subtitle track could not be muxed.") from exc
            self._verify_input_identity(source, request.get("input_identity"))

            while True:
                if not await self._at_work_boundary(job_id, stop_event):
                    return
                verification = {
                    "output_path": str(output),
                    "source_video_codec": mux_result.source_video_codec,
                    "generated_subtitle_codec": mux_result.generated_subtitle_codec,
                    "source_subtitle_streams_preserved": mux_result.source_subtitle_streams_preserved,
                    "video_reencoded": mux_result.video_reencoded,
                }
                outcome = await self._run_worker_thread(
                    job_id,
                    stop_event,
                    self._store.commit_v2_subtitle_output,
                    job_id,
                    verification=verification,
                    publish=lambda: self._publish_candidate(
                        candidate,
                        output,
                        overwrite=overwrite,
                    ) if sidecar_output is None else self._publish_candidate_with_sidecar(
                        candidate,
                        output,
                        subtitle_path,
                        sidecar_output,
                        overwrite=overwrite,
                    ),
                )
                if outcome == "completed":
                    candidate = None
                    logger.info(
                        "Subtitle-only v2 job completed.",
                        extra={"source": "job", "job_id": job_id, "stage": "complete"},
                    )
                    return
                if outcome == "pause":
                    if not await self._at_work_boundary(job_id, stop_event):
                        return
                    continue
                return
        except _ExecutionError as exc:
            logger.error(
                "Subtitle-only v2 job failed with code %s.",
                exc.code,
                exc_info=exc,
                extra={"source": "job", "job_id": job_id, "stage": exc.stage or stage},
            )
            await self._run_worker_thread(job_id, stop_event, self._store.fail_v2_subtitle_execution, job_id, exc.code)
        except Exception as exc:  # noqa: BLE001 - persist a truthful failed job for unexpected stage errors
            logger.error(
                "Subtitle-only v2 job failed unexpectedly.",
                exc_info=exc,
                extra={"source": "job", "job_id": job_id, "stage": stage},
            )
            await self._run_worker_thread(
                job_id,
                stop_event,
                self._store.fail_v2_subtitle_execution,
                job_id,
                "subtitle_execution_failed",
            )
        finally:
            if gpu_held and self._gpu_gate is not None:
                self._gpu_gate.release(gpu_owner)
            await self._run_worker_thread(job_id, stop_event, _release_cuda_memory)
            with contextlib.suppress(OSError):
                if candidate is not None:
                    candidate.unlink(missing_ok=True)
                if subtitle_path is not None:
                    subtitle_path.unlink(missing_ok=True)

    async def _at_work_boundary(self, job_id: str, stop_event: threading.Event) -> bool:
        """Honor Stop and Pause only between subtitle inference and mux work units."""
        while True:
            snapshot = await self._run_worker_thread(job_id, stop_event, self._store.get_v2_job, job_id)
            if stop_event.is_set() or snapshot["state"] in _STOP_STATES:
                return False
            if snapshot["state"] == "assembling" and snapshot.get("requested_action") == "pause":
                await self._run_worker_thread(job_id, stop_event, self._store.pause_v2_subtitle_execution, job_id)
                continue
            if snapshot["state"] == "paused":
                await asyncio.sleep(0.05)
                continue
            if snapshot["state"] == "queued":
                await self._run_worker_thread(job_id, stop_event, self._store.begin_v2_subtitle_execution, job_id)
                continue
            return snapshot["state"] == "assembling"

    # ------------------------------------------------------------------
    # Video and combined modes
    # ------------------------------------------------------------------

    async def _run_video(self, job_id: str, snapshot: dict[str, Any], stop_event: threading.Event) -> None:
        request = snapshot["request"]
        mode = str(request["mode"])
        logger.info(
            "Starting v2 video job mode=%s.",
            mode,
            extra={"source": "job", "job_id": job_id, "stage": "start"},
        )
        output = Path(snapshot["output_path"])
        gpu_owner = f"v2-video:{job_id}"
        gpu_held = False
        ctx: _JobContext | None = None
        keep_parts = bool((request.get("segmentation") or {}).get("keep_parts", True))
        outcome = "failed"
        if self._video_slot is None:
            self._video_slot = asyncio.Lock()
        slot_held = False
        try:
            slot_held = await self._acquire_slot(stop_event)
            if not slot_held:
                outcome = "stopped"
                return
            gpu_held = await self._acquire_gpu(job_id, gpu_owner, stop_event)
            if not gpu_held and self._gpu_gate is not None:
                outcome = "stopped"
                return
            workdir = self._create_workdir(request, output, job_id)
            control = _StageControl(self._store, job_id, stop_event)
            ctx = _JobContext(
                job_id=job_id,
                request=request,
                mode=mode,
                source=Path(request["source"]["path"]),
                output=output,
                workdir=workdir,
                control=control,
                telemetry=_Telemetry(self._store, job_id, V2_MODE_STAGES[mode], self._progress_interval),
                stages=V2_MODE_STAGES[mode],
            )
            self._verify_input_identity(ctx.source, request.get("input_identity"))
            await self._run_worker_thread(job_id, stop_event, self._execute_pipeline, ctx)
            outcome = "completed"
            logger.info(
                "v2 video job completed; output verification and publish passed.",
                extra={"source": "job", "job_id": job_id, "stage": "complete"},
            )
        except _StopRequested:
            outcome = "stopped"
        except _ExecutionError as exc:
            logger.error(
                "v2 job failed with code %s.",
                exc.code,
                exc_info=exc,
                extra={
                    "source": "job",
                    "job_id": job_id,
                    "stage": exc.stage or (ctx.control.current_stage if ctx else "start"),
                },
            )
            failed = await self._run_worker_thread(
                job_id,
                stop_event,
                self._store.fail_v2_execution,
                job_id,
                exc.code,
                stage=exc.stage or (ctx.control.current_stage if ctx else None),
                message=str(exc),
                remediation=exc.remediation,
                recoverable=exc.recoverable,
            )
            if failed.get("state") in _STOP_STATES or failed.get("requested_action") in {"stop", "cancel"}:
                outcome = "stopped"
        except Exception as exc:  # noqa: BLE001 - persist a truthful failed job, never crash the core
            logger.error(
                "v2 job failed unexpectedly.",
                exc_info=exc,
                extra={
                    "source": "job",
                    "job_id": job_id,
                    "stage": ctx.control.current_stage if ctx else "start",
                },
            )
            failed = await self._run_worker_thread(
                job_id,
                stop_event,
                self._store.fail_v2_execution,
                job_id,
                "v2_execution_failed",
                stage=ctx.control.current_stage if ctx else None,
                message="The v2 processing operation failed unexpectedly.",
            )
            if failed.get("state") in _STOP_STATES or failed.get("requested_action") in {"stop", "cancel"}:
                outcome = "stopped"
        finally:
            try:
                if ctx is not None:
                    await self._run_worker_thread(job_id, stop_event, self._cleanup, ctx, outcome, keep_parts)
            finally:
                if gpu_held and self._gpu_gate is not None:
                    self._gpu_gate.release(gpu_owner)
                if slot_held and self._video_slot is not None:
                    self._video_slot.release()
                await self._run_worker_thread(job_id, stop_event, _release_cuda_memory)

    async def _acquire_slot(self, stop_event: threading.Event) -> bool:
        """Serialize video jobs while still honoring a Stop that arrives during the wait."""
        assert self._video_slot is not None
        while not stop_event.is_set():
            if not self._video_slot.locked():
                # Uncontended asyncio.Lock.acquire returns without yielding, so
                # no other task can take the slot between the check and here.
                await self._video_slot.acquire()
                return True
            await asyncio.sleep(0.1)
        return False

    async def _acquire_gpu(self, job_id: str, owner: str, stop_event: threading.Event) -> bool:
        if self._gpu_gate is None:
            return False
        while not stop_event.is_set():
            if self._gpu_gate.try_acquire(owner):
                return True
            snapshot = await self._run_worker_thread(job_id, stop_event, self._store.get_v2_job, job_id)
            if snapshot["state"] in _STOP_STATES:
                return False
            await asyncio.sleep(0.25)
        return False

    @staticmethod
    def _create_workdir(request: dict[str, Any], output: Path, job_id: str) -> Path:
        output_settings = request.get("output") or {}
        base = Path(output_settings["temp_root"]) if output_settings.get("temp_root") else output.parent
        base.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=f".nirmal-v2-{job_id[:8]}-", dir=base))

    def _cleanup(self, ctx: _JobContext, outcome: str, keep_parts: bool) -> None:
        for candidate in ctx.candidates:
            with contextlib.suppress(OSError):
                candidate.unlink(missing_ok=True)
        shutil.rmtree(ctx.workdir, ignore_errors=True)
        if outcome == "stopped":
            return
        with contextlib.suppress(Exception):
            for part in self._store.list_job_parts(ctx.job_id):
                if part["state"] in {"queued", "processing", "finalizing"}:
                    self._store.transition_job_part(part["part_id"], "failed", failure_details={"code": "job_ended_before_part_commit", "message": "The job ended before this part was verified."})
        if keep_parts:
            return
        # Completed or failed without keep_parts: remove this job's verified parts.
        with contextlib.suppress(Exception):
            parts = self._store.list_job_parts(ctx.job_id)
            removable = [part for part in parts if part["state"] in {"ready", "partial_ready", "failed"}]
            root = self._parts_root(ctx.request, ctx.output)
            for part in removable:
                with contextlib.suppress(OSError):
                    (root / part["output_relpath"]).unlink(missing_ok=True)
            if removable:
                self._store.discard_job_parts(ctx.job_id, [part["part_id"] for part in removable])
            with contextlib.suppress(OSError):
                (root / ".nirmal-parts" / ctx.job_id).rmdir()

    @staticmethod
    def _parts_root(request: dict[str, Any], output: Path) -> Path:
        settings = request.get("output") or {}
        return Path(settings.get("temp_root") or settings.get("output_root") or output.parent)

    def _execute_pipeline(self, ctx: _JobContext) -> None:
        stop = ctx.control.stop_requested
        ctx.control.boundary(ctx.stages[0])
        subtitle_settings = ctx.request.get("subtitle") or {}
        output_settings = ctx.request.get("output") or {}
        if (
            ctx.mode in COMBINED_SUBTITLE_MODES
            and isinstance(subtitle_settings, Mapping)
            and subtitle_settings.get("sidecar_srt") is True
            and output_settings.get("overwrite") != "replace"
        ):
            sidecar_output = ctx.output.with_suffix(".srt")
            if sidecar_output.exists():
                raise _ExecutionError(
                    "output_collision",
                    "The requested SRT sidecar already exists.",
                    stage="assemble",
                )
        require_cuda_media = self._turbo_gpu_required(ctx)
        source_info = _media_info(
            ctx.source,
            stop,
            require_cuda_decode=require_cuda_media,
        )
        ctx.metrics["source"] = {
            "width": source_info.width,
            "height": source_info.height,
            "frame_count": source_info.frame_count,
            "fps": f"{source_info.fps.numerator}/{source_info.fps.denominator}",
            "duration_seconds": round(source_info.duration_seconds, 6),
            "audio_streams": source_info.audio_stream_count,
            "subtitle_streams": len(source_info.subtitle_codecs),
        }
        logger.info(
            "Probe summary: %sx%s frames=%s fps=%s duration_sec=%.3f audio_streams=%s subtitle_streams=%s.",
            source_info.width,
            source_info.height,
            source_info.frame_count,
            f"{source_info.fps.numerator}/{source_info.fps.denominator}",
            source_info.duration_seconds,
            source_info.audio_stream_count,
            len(source_info.subtitle_codecs),
            extra={"source": "job", "job_id": ctx.job_id, "stage": "probe"},
        )
        restore = _RestoreOutcome()
        try:
            if "scan" in ctx.stages:
                restore = self._run_restoration(ctx, source_info)
            self._execute_pipeline_after_restoration(ctx, source_info, restore)
        finally:
            self._release_restore(restore)

    def _execute_pipeline_after_restoration(self, ctx: _JobContext, source_info: _MediaInfo, restore: _RestoreOutcome) -> None:
        upscaled: _UpscaleOutcome | None = None
        if "upscale" in ctx.stages:
            ctx.control.boundary("upscale")
            if restore.has_replacements and ctx.mode in {"restore_then_upscale", "restore_then_upscale_and_subtitle"}:
                from nirmal.muxer.verified import _hold_source_stable, require_verified_assembly

                require_verified_assembly(
                    restore.replacements,
                    restore.verifications,
                    source_sha256=restore.source_sha256,
                    expected_replacement_sha256=restore.replacement_sha256,
                )
                replacement_indices = restore.replacements.frame_indices
                if any(start <= frame_index <= end for frame_index in replacement_indices for start, end in restore.clean_ranges):
                    raise _ExecutionError(
                        "clean_passthrough_violation",
                        "A restored frame overlaps a clean passthrough range.",
                        stage="upscale",
                    )
                with _hold_source_stable(ctx.source):
                    if _sha256_file(ctx.source, ctx.control.stop_requested) != restore.source_sha256:
                        raise _ExecutionError(
                            "verification_source_mismatch",
                            "The source changed after Stage 3 verification.",
                            stage="upscale",
                        )
                    upscaled = self._run_upscale(
                        ctx,
                        ctx.source,
                        source_info,
                        restore_replacements=restore.replacements,
                        restore_replacement_sha256=restore.replacement_sha256,
                        source_sha256=restore.source_sha256,
                    )
            else:
                upscaled = self._run_upscale(ctx, ctx.source, source_info)

        ctx.control.boundary("assemble")
        logger.info(
            "Assembling and muxing the verified video candidate for mode=%s.",
            ctx.mode,
            extra={"source": "job", "job_id": ctx.job_id, "stage": "assemble"},
        )
        subtitle_mode = ctx.mode in SUBTITLE_MODES
        convert_settings_data = ctx.request.get("convert")
        needs_conversion = convert_settings_data is not None
        if needs_conversion and not isinstance(convert_settings_data, Mapping):
            raise _ExecutionError(
                "convert_settings_invalid",
                "The frozen conversion settings are not an object.",
                stage="assemble",
            )
        final_candidate = ctx.output.with_name(f".{ctx.output.stem}.nirmal-{uuid.uuid4().hex}.candidate{ctx.output.suffix}")
        ctx.output.parent.mkdir(parents=True, exist_ok=True)
        ctx.candidates.append(final_candidate)
        video_destination = ctx.workdir / f"video{ctx.output.suffix}" if subtitle_mode or needs_conversion else final_candidate
        assembly_result: dict[str, Any] | None = None
        smart_splice_details: Mapping[str, Any] | None = None
        if ctx.mode in CONVERT_MODES:
            expected_geometry = (source_info.width, source_info.height)
        elif upscaled is not None:
            self._final_mux_upscaled(ctx, upscaled, source_info, video_destination, include_subtitles=not subtitle_mode)
            expected_geometry = (upscaled.width, upscaled.height)
        elif restore.has_replacements:
            assembly_result = self._assemble_restored(ctx, source_info, restore, video_destination, intermediate_output=False, stage="assemble")
            details = assembly_result.get("smart_splice")
            if isinstance(details, Mapping):
                smart_splice_details = details
            elif assembly_result.get("clean_passthrough_packet_copied"):
                smart_splice_details = {"clean_passthrough_packet_copied": True}
            expected_geometry = (source_info.width, source_info.height)
        else:
            self._remux_source(ctx, source_info, video_destination, include_subtitles=not subtitle_mode)
            expected_geometry = (source_info.width, source_info.height)
        if needs_conversion:
            conversion_source = ctx.source if ctx.mode in CONVERT_MODES else video_destination
            conversion_destination = ctx.workdir / f"converted{ctx.output.suffix}" if subtitle_mode else final_candidate
            output_settings = ctx.request.get("output") or {}
            convert_settings = ConvertSettings.model_validate(dict(convert_settings_data))

            def conversion_progress(progress: dict[str, Any]) -> None:
                done = progress.get("frames_done")
                ctx.telemetry.report(
                    "assemble",
                    min(int(done), source_info.frame_count) if isinstance(done, int) and not isinstance(done, bool) else 0,
                    source_info.frame_count,
                    extra={"operation": str(progress.get("operation") or "convert_encode")},
                )

            try:
                convert_outcome = run_convert_encode(
                    conversion_source,
                    conversion_destination,
                    convert_settings,
                    container=str(output_settings.get("container") or ctx.output.suffix.lstrip(".")),
                    color_policy=str(output_settings.get("color_policy") or "sdr_bt709_only"),
                    cancel_check=ctx.control.stop_requested,
                    progress_callback=conversion_progress,
                    workdir=ctx.workdir,
                )
            except ConversionCancelled:
                if ctx.control.stop_requested():
                    raise _StopRequested() from None
                raise _ExecutionError("convert_cancelled", "The conversion process ended unexpectedly.", stage="assemble") from None
            input_bytes = conversion_source.stat().st_size if conversion_source.is_file() else None
            actual_ratio = (
                round(input_bytes / max(1, convert_outcome.output_bytes), 4)
                if input_bytes is not None
                else round(convert_outcome.estimated_ratio, 4)
            )
            vmaf_score = (
                convert_outcome.measured_vmaf
                if convert_outcome.measured_vmaf is not None
                else convert_outcome.estimated_vmaf
            )
            xpsnr_score = (
                convert_outcome.measured_xpsnr
                if convert_outcome.measured_xpsnr is not None
                else convert_outcome.estimated_xpsnr
            )
            ctx.metrics["convert"] = {
                "encoder": convert_outcome.encoder,
                "encoder_used": convert_outcome.encoder,
                "codec": convert_outcome.codec,
                "bit_depth": convert_outcome.bit_depth,
                "input_bytes": input_bytes,
                "output_bytes": convert_outcome.output_bytes,
                "compression_ratio": actual_ratio,
                "duration_seconds": round(convert_outcome.duration_seconds, 6),
                "chosen_crf": convert_outcome.chosen_crf,
                "estimated_bytes": convert_outcome.estimated_bytes,
                "estimated_ratio": round(convert_outcome.estimated_ratio, 4),
                "estimated_vmaf": convert_outcome.estimated_vmaf,
                "estimated_xpsnr": convert_outcome.estimated_xpsnr,
                "measured_vmaf": convert_outcome.measured_vmaf,
                "measured_xpsnr": convert_outcome.measured_xpsnr,
                "vmaf_score": vmaf_score,
                "xpsnr": xpsnr_score,
                "quality_metric": convert_outcome.quality_metric,
                "vmaf_floor_warning": convert_outcome.vmaf_floor_warning,
                "faststart_verified": convert_outcome.faststart_verified,
            }
            smart_splice_details = None
            video_destination = conversion_destination
        subtitle_result: dict[str, Any] | None = None
        sidecar_candidate: Path | None = None
        if subtitle_mode:
            ctx.control.check("assemble", force=True)
            subtitle_result = self._apply_subtitles(ctx, video_destination, final_candidate)
            raw_sidecar = subtitle_result.pop("_sidecar_srt_candidate", None)
            if isinstance(raw_sidecar, str):
                sidecar_candidate = Path(raw_sidecar)
                ctx.candidates.append(sidecar_candidate)
        self._verify_input_identity(ctx.source, ctx.request.get("input_identity"))
        self._store.complete_v2_stage(ctx.job_id, "assemble", {
            "candidate_ready": True,
            "subtitles": subtitle_result,
            "assembly": assembly_result or ctx.metrics.get("assembly"),
        })
        ctx.telemetry.finish_stage("assemble", source_info.frame_count)
        logger.info(
            "Mux/assemble stage completed; candidate is ready for output verification.",
            extra={"source": "job", "job_id": ctx.job_id, "stage": "assemble"},
        )

        ctx.control.boundary("output_verify")
        verification = self._verify_output(
            ctx,
            final_candidate,
            source_info,
            expected_geometry,
            subtitle_result,
            smart_splice_details=smart_splice_details,
        )
        if verification["verdict"] != "pass":
            failed = [check["name"] for check in verification["checks"] if check["verdict"] != "pass"]
            raise _ExecutionError(
                "output_verification_failed",
                "The output candidate failed verification: " + ", ".join(failed) + ".",
                stage="output_verify",
            )
        overwrite = (ctx.request.get("output") or {}).get("overwrite") == "replace"
        sidecar_output = ctx.output.with_suffix(".srt") if sidecar_candidate is not None else None
        if sidecar_output is not None and sidecar_output.exists() and not overwrite:
            raise _ExecutionError("output_collision", "The requested SRT sidecar already exists.", stage="assemble")
        metrics = {
            **ctx.metrics,
            "telemetry": {
                "skipped_frames": ctx.telemetry.skipped_frames,
                "reconstructed_frames": ctx.telemetry.reconstructed_frames,
                "worker_pid": os.getpid(),
            },
        }
        while True:
            outcome = self._store.commit_v2_output(
                ctx.job_id,
                verification=verification,
                publish=lambda: self._publish_candidate(final_candidate, ctx.output, overwrite=overwrite)
                if sidecar_candidate is None or sidecar_output is None
                else self._publish_candidate_with_sidecar(
                    final_candidate,
                    ctx.output,
                    sidecar_candidate,
                    sidecar_output,
                    overwrite=overwrite,
                ),
                metrics=metrics,
            )
            if outcome == "completed":
                ctx.candidates.remove(final_candidate)
                if sidecar_candidate is not None:
                    ctx.candidates.remove(sidecar_candidate)
                return
            if outcome == "pause":
                ctx.control.boundary("output_verify")
                continue
            raise _StopRequested()

    # -- restoration (Stage 1-3) ---------------------------------------------

    def _create_restore_worker(self, settings: dict[str, Any], status: Any, device: str) -> Any:
        """Create the selected local restoration client without importing it at startup."""
        model_id = settings.get("model_id", "kiyo-ltx-v1.2")
        if model_id == "kiyo-v4":
            if self._bindings.create_restore_worker is not None:
                return self._bindings.create_restore_worker(status.weights_root, device=device)
            try:
                engine = importlib.import_module("nirmal.engines.kiyo_v4_engine")
                client_type = getattr(engine, "KiyoV4WorkerClient")
            except (ImportError, AttributeError) as exc:
                raise _ExecutionError(
                    "restoration_engine_not_installed",
                    "The native Kiyo v4 restoration worker is unavailable in this Nirmal environment.",
                    stage="restore",
                    remediation="Install or merge the local kiyo_v4_engine worker module.",
                    recoverable=True,
                ) from exc
            return client_type(status.weights_root, device=device)
        create_worker = self._bindings.create_restore_worker or self._runtime.ltx_client
        return create_worker(status.weights_root, status.python_executable)

    def _create_restore_worker_for_mode(
        self,
        settings: dict[str, Any],
        status: Any,
        device: str,
        performance_mode: str,
    ) -> Any:
        """Turbo restoration is handled by the specialist adapter's Kiyo v4 client."""
        if performance_mode == "turbo_trt":
            return None
        return self._create_restore_worker(settings, status, device)

    def _run_restoration(self, ctx: _JobContext, source_info: _MediaInfo) -> _RestoreOutcome:
        from nirmal.api.jobs import _resolve_scan_device
        from nirmal.core.models import SourceMedia, SpanKind, SpanManifest, SpanRecord, SpanROI, SpanState
        from nirmal.muxer.frame_mux import ReplacementFrameStore
        from nirmal.restore import RestoreConfig
        from nirmal.scanner import probe_media
        from nirmal.scanner.manifest import sha256_file

        settings = dict(ctx.request["restoration_settings"])
        coverage_mode = str(settings.get("coverage_mode", "full_frame" if settings.get("full_frame") is True else "auto_spans"))
        if coverage_mode not in {"auto_spans", "manual_brush", "full_frame"}:
            raise _ExecutionError("coverage_mode_invalid", "The selected coverage mode is unsupported.", stage="scan")
        settings["coverage_mode"] = coverage_mode
        settings["full_frame"] = coverage_mode == "full_frame"
        gpu_memory_cap_percent = settings.get("gpu_memory_cap_percent", 90)
        if type(gpu_memory_cap_percent) is not int or not 1 <= gpu_memory_cap_percent <= 90:
            raise _ExecutionError(
                "gpu_memory_cap_invalid",
                "GPU memory cap must be an integer percentage in [1, 90].",
                stage="restore",
            )
        settings["gpu_memory_cap_percent"] = gpu_memory_cap_percent

        legacy_lora_paths = settings.get("lora_paths") or []
        if not isinstance(legacy_lora_paths, list) or any(not isinstance(path, str) for path in legacy_lora_paths):
            raise _ExecutionError("lora_module_invalid", "LoRA paths must be local file paths.", stage="restore")
        model_hub_manifest = getattr(self._runtime, "manifest", None)
        raw_lora_strength = settings.get("lora_strength")
        if raw_lora_strength is not None and (
            isinstance(raw_lora_strength, bool)
            or not isinstance(raw_lora_strength, (int, float))
            or not math.isfinite(float(raw_lora_strength))
            or not 0.0 <= float(raw_lora_strength) <= 2.0
        ):
            raise _ExecutionError("lora_module_invalid", "LoRA strength must be in [0, 2].", stage="restore")
        normalized_legacy_paths: list[str] = []
        for path in legacy_lora_paths:
            try:
                normalized_legacy_paths.append(_validate_adapter_path(path, manifest=model_hub_manifest))
            except ValueError as exc:
                raise _ExecutionError("lora_module_invalid", str(exc), stage="restore") from exc
        active_lora_modules: list[Mapping[str, Any]] = []
        raw_lora_modules = settings.get("lora_modules") or []
        if not isinstance(raw_lora_modules, list) or len(raw_lora_modules) > 32:
            raise _ExecutionError("lora_module_invalid", "LoRA module selection is malformed.", stage="restore")
        normalized_lora_modules: list[Mapping[str, Any]] = []
        normalized_module_paths: set[str] = set()
        for module in raw_lora_modules:
            if not isinstance(module, Mapping):
                raise _ExecutionError("lora_module_invalid", "A selected LoRA module is malformed.", stage="restore")
            path = module.get("path")
            strength_value = module.get("strength", 1.0)
            if isinstance(strength_value, bool) or not isinstance(strength_value, (int, float)) or not math.isfinite(float(strength_value)) or not 0.0 <= float(strength_value) <= 2.0:
                raise _ExecutionError("lora_module_invalid", "LoRA strength must be in [0, 2].", stage="restore")
            try:
                normalized_path = _validate_adapter_path(
                    path,
                    module_id=module.get("module_id"),
                    manifest=model_hub_manifest,
                )
            except ValueError as exc:
                raise _ExecutionError(
                    "lora_module_invalid",
                    str(exc),
                    stage="restore",
                ) from exc
            path_key = os.path.normcase(os.path.normpath(normalized_path))
            if path_key in normalized_module_paths:
                raise _ExecutionError("lora_module_invalid", "LoRA module paths must be unique.", stage="restore")
            normalized_module_paths.add(path_key)
            normalized_module = {**module, "path": normalized_path}
            normalized_lora_modules.append(normalized_module)
            if normalized_module.get("enabled") is True:
                active_lora_modules.append(normalized_module)
        effective_lora_strength = raw_lora_strength
        if effective_lora_strength is None and len(active_lora_modules) == 1:
            effective_lora_strength = float(active_lora_modules[0].get("strength", 1.0))
        if effective_lora_strength is not None:
            settings["lora_strength"] = float(effective_lora_strength)
        selected_lora_paths: list[str] = []
        seen_lora_paths: set[str] = set()
        for path in [*normalized_legacy_paths, *(str(module["path"]) for module in active_lora_modules)]:
            key = os.path.normcase(os.path.normpath(path))
            if key not in seen_lora_paths:
                selected_lora_paths.append(path)
                seen_lora_paths.add(key)
        if len(selected_lora_paths) > 32:
            raise _ExecutionError("lora_module_invalid", "At most 32 LoRA adapters may be selected.", stage="restore")
        settings["lora_paths"] = selected_lora_paths
        settings["lora_modules"] = normalized_lora_modules
        model_id = settings.get("model_id", "kiyo-ltx-v1.2")
        performance_mode = ctx.request.get("performance_mode")
        if performance_mode not in {"turbo_trt", "balanced", "cinema"}:
            performance_mode = self._performance_mode_for_job(
                ctx.job_id,
                settings.get("performance_mode", "balanced"),
            )
        adapter_selected = bool(selected_lora_paths)
        status_model_id = _restoration_status_model_id(
            model_id,
            performance_mode,
            adapter_selected=adapter_selected,
        )
        status_settings = {**settings, "model_id": status_model_id}
        uses_kiyo_v4 = status_model_id == "kiyo-v4"
        if (
            _requires_ltx_license_acceptance(
                model_id, performance_mode, adapter_selected=adapter_selected
            )
            and settings.get("non_commercial_accepted") is not True
            and not self._runtime.manifest.non_commercial_accepted()
        ):
            raise _ExecutionError(
                "non_commercial_acceptance_required",
                "Kiyo LTX v1.2 requires acceptance of its non-commercial license terms before use.",
                stage="scan",
                remediation="Accept the Kiyo LTX v1.2 non-commercial terms in the Model Hub, then submit the job again.",
            )
        status = self._runtime.restoration_status(status_settings)
        if not status.ready or status.weights_root is None or (not uses_kiyo_v4 and status.python_executable is None):
            if uses_kiyo_v4:
                message = "The verified Kiyo v4 restoration stack (licensed detector, native worker, and weights) is not ready."
                remediation = "Configure a restoration weights root with the pinned v4 restorer and RF-DETR detector artifacts, and install the local PyTorch/safetensors runtime."
            else:
                message = "The verified restoration stack (licensed detector, LTX worker, weights) is not ready."
                remediation = "Configure NIRMAL_LTX_WORKER_PYTHON and a weights root, or adopt Kukkiri weights in the Model Hub."
            raise _ExecutionError(
                status.reason_code or "restoration_engine_unavailable",
                message,
                stage="scan",
                remediation=remediation,
                recoverable=True,
            )
        if settings.get("respect_hard_cuts", True) is not True:
            raise _ExecutionError("hard_cut_protection_required", "Stage 1 requires hard-cut protection to remain enabled.", stage="scan")

        # Stage 1: scan
        ctx.control.boundary("scan")
        stop = ctx.control.stop_requested
        device = _resolve_scan_device(settings)
        detector = _call_with_supported_kwargs(
            self._bindings.load_detector,
            status.weights_root,
            device,
            str(ctx.workdir),
            local_runtime=self._runtime,
        )
        try:
            probe = probe_media(ctx.source)
            manual_rois = (
                _manual_scan_rois(
                    settings,
                    frame_count=int(probe.frame_count),
                    width=int(probe.video_stream.width),
                    height=int(probe.video_stream.height),
                )
                if coverage_mode != "auto_spans"
                else ()
            )

            def scan_progress(progress: dict[str, object]) -> None:
                decoded = progress.get("decoded_frame")
                total = progress.get("total_frames")
                ctx.telemetry.report(
                    "scan",
                    int(decoded) + 1 if isinstance(decoded, int) else None,
                    int(total) if isinstance(total, int) else source_info.frame_count,
                    extra={"phase": progress.get("phase"), "detector_fps": progress.get("detector_fps"), "positive_count": progress.get("positive_count")},
                )

            scan_kwargs = dict(
                job_id=ctx.job_id,
                detector=detector,
                coarse_stride=6,
                threshold=get_sensitivity_calibration(settings.get("sensitivity", "balanced")).detector_threshold,
                prior_demosaic_sensitivity=settings.get("prior_demosaic_sensitivity", "normal"),
                selected_artifact_types=(
                    [] if coverage_mode != "auto_spans" else settings.get("selected_artifact_types")
                ),
                manual_rois=manual_rois,
                require_cuda_decode=performance_mode == "turbo_trt" and device.casefold().startswith("cuda"),
                cuda_device_index=(
                    int(device.partition(":")[2])
                    if performance_mode == "turbo_trt" and device.casefold().startswith("cuda:")
                    else None
                ),
                gap_bridge_frames=settings.get("gap_bridge_frames", 18),
                context_padding_frames=settings.get("context_padding_frames", 12),
                minimum_area_percent=settings.get("minimum_area_percent", 2.0),
                respect_hard_cuts=True,
                journal_path=ctx.workdir / "scan.sqlite3",
                probe=probe,
                progress_callback=scan_progress,
                control_callback=lambda: ctx.control.check("scan"),
            )
            result = _call_with_supported_kwargs(self._bindings.scan_video, ctx.source, **scan_kwargs)
        finally:
            try:
                close_detector = getattr(detector, "close", None)
                if callable(close_detector):
                    close_detector()
            finally:
                del detector
                _release_cuda_memory()
        manifest = result.manifest
        roi_box = settings.get("roi_box")
        if roi_box is not None and len(roi_box) == 4:
            rx, ry, rw, rh = (float(v) for v in roi_box)
            src_w, src_h = int(probe.video_stream.width), int(probe.video_stream.height)
            rx0 = max(0.0, min(float(src_w), rx * src_w))
            ry0 = max(0.0, min(float(src_h), ry * src_h))
            rx1 = max(0.0, min(float(src_w), (rx + rw) * src_w))
            ry1 = max(0.0, min(float(src_h), (ry + rh) * src_h))
            clipped_spans = []
            for span in manifest.spans:
                if str(getattr(span.kind, "value", span.kind)) == SpanKind.CLEAN_PASSTHROUGH.value:
                    clipped_spans.append(span)
                    continue
                span_rois = []
                for roi in getattr(span, "rois", ()):
                    box = roi.box
                    ix0, iy0 = max(float(box.x0), rx0), max(float(box.y0), ry0)
                    ix1, iy1 = min(float(box.x1), rx1), min(float(box.y1), ry1)
                    if ix1 > ix0 and iy1 > iy0:
                        span_rois.append(replace(roi, box=replace(box, x0=ix0, y0=iy0, x1=ix1, y1=iy1)))
                if span_rois:
                    clipped_spans.append(replace(span, rois=tuple(span_rois)))
            if hasattr(manifest, "model_copy"):
                manifest = manifest.model_copy(update={"spans": tuple(clipped_spans)})
            else:
                manifest = replace(manifest, spans=tuple(clipped_spans))
        trim_range_frames = settings.get("trim_range_frames")
        excluded_frame_ranges = settings.get("excluded_frame_ranges") or ()
        if trim_range_frames is not None or excluded_frame_ranges:
            filtered_spans = _filter_target_spans_by_frame_ranges(
                manifest.spans,
                frame_count=manifest.frame_count,
                trim_range_frames=trim_range_frames,
                excluded_frame_ranges=excluded_frame_ranges,
            )
            if hasattr(manifest, "model_copy"):
                manifest = manifest.model_copy(update={"spans": filtered_spans})
            else:
                manifest = replace(manifest, spans=filtered_spans)
        filtered_detection_count = int(getattr(result, "filtered_detection_count", 0))
        active = [span for span in manifest.spans if str(getattr(span.kind, "value", span.kind)) != SpanKind.CLEAN_PASSTHROUGH.value]
        reconstructed = sum(span.end_frame - span.start_frame + 1 for span in active)
        ctx.telemetry.reconstructed_frames = 0
        ctx.telemetry.skipped_frames = max(0, manifest.frame_count - reconstructed)
        logger.info(
            "Scan summary: frames=%s spans=%s active_spans=%s active_frames=%s skipped_frames=%s hard_cuts=%s.",
            manifest.frame_count,
            len(manifest.spans),
            len(active),
            reconstructed,
            ctx.telemetry.skipped_frames,
            len(result.hard_cut_frames),
            extra={"source": "job", "job_id": ctx.job_id, "stage": "scan"},
        )
        self._store.complete_v2_stage(ctx.job_id, "scan", {
            "frame_count": manifest.frame_count,
            "span_count": len(manifest.spans),
            "active_span_count": len(active),
            "active_frame_count": reconstructed,
            "hard_cut_frames": list(result.hard_cut_frames),
            "filtered_detection_count": filtered_detection_count,
        })
        ctx.telemetry.report("scan", manifest.frame_count, manifest.frame_count, force=True)
        ctx.telemetry.finish_stage("scan", manifest.frame_count)
        ctx.metrics["scan"] = {"active_span_count": len(active), "active_frame_count": reconstructed, "frame_count": manifest.frame_count}
        ctx.metrics["scan"]["filtered_detection_count"] = filtered_detection_count
        ctx.metrics["scan"]["selected_artifact_types"] = settings.get("selected_artifact_types")
        if not active:
            bypass = _scan_skip_bypass_payload(manifest.frame_count, filtered_detection_count)
            self._store.complete_v2_stage(ctx.job_id, "restore", bypass)
            self._store.complete_v2_stage(ctx.job_id, "verify", bypass)
            return _RestoreOutcome(source_sha256=manifest.source_sha256)

        prior_demosaic_active = any(
            str(getattr(span.kind, "value", span.kind)) == SpanKind.PRIOR_DEMOSAIC_RESCUE.value
            for span in active
        )
        if (
            performance_mode == "turbo_trt"
            and prior_demosaic_active
            and settings.get("restore_general_enabled", True) is True
        ):
            if (
                settings.get("non_commercial_accepted") is not True
                and not self._runtime.manifest.non_commercial_accepted()
            ):
                raise _ExecutionError(
                    "non_commercial_acceptance_required",
                    "Turbo prior-demosaic rescue needs the local Kiyo LTX model to synthesize missing detail.",
                    stage="restore",
                    remediation="Accept the Kiyo LTX v1.2 non-commercial terms in the Model Hub, then submit the job again.",
                    recoverable=True,
                )
            ltx_status = self._runtime.restoration_status({**settings, "model_id": "kiyo-ltx-v1.2"})
            if not ltx_status.ready or ltx_status.weights_root is None or ltx_status.python_executable is None:
                raise _ExecutionError(
                    ltx_status.reason_code or "prior_demosaic_engine_unavailable",
                    "Turbo prior-demosaic rescue cannot run without the verified local Kiyo LTX runtime and weights.",
                    stage="restore",
                    remediation="Configure a verified local Kiyo LTX weights root and NIRMAL_LTX_WORKER_PYTHON, then retry.",
                    recoverable=True,
                )

        # Stage 2: restore
        ctx.control.boundary("restore")
        source_sha = sha256_file(ctx.source)
        if source_sha != manifest.source_sha256:
            raise _ExecutionError("source_changed", "The source changed after the Stage 1 scan.", stage="restore")
        width, height = manifest.width, manifest.height
        fps = manifest.fps or source_info.fps
        time_base = manifest.time_base or source_info.time_base

        def span_roi(frame: int, box: Any) -> SpanROI:
            x0, y0 = max(0, math.floor(box.x0)), max(0, math.floor(box.y0))
            return SpanROI(frame=frame, x0=x0, y0=y0, x1=max(x0 + 1, math.ceil(box.x1)), y1=max(y0 + 1, math.ceil(box.y1)))

        records = [
            SpanRecord(
                span_id=str(uuid.uuid4()),
                start_frame=span.start_frame,
                end_frame=span.end_frame,
                kind=SpanKind(str(getattr(span.kind, "value", span.kind))),
                state=SpanState.RESTORING,
                shot_id=span.shot_id,
                confidence=span.confidence,
                rois=[span_roi(frame, box) for frame, box in span.rois],
                context_start_frame=span.context_start_frame,
                context_end_frame=span.context_end_frame,
                retry_count=span.retry_count,
                metrics={"scanner_span_id": span.span_id},
            )
            for span in active
        ]
        core_manifest = SpanManifest(
            job_id=ctx.job_id,
            source=SourceMedia(
                path=str(ctx.source),
                sha256=source_sha,
                width=width,
                height=height,
                fps_num=fps.numerator,
                fps_den=fps.denominator,
                time_base_num=time_base.numerator,
                time_base_den=time_base.denominator,
            ),
            spans=records,
        )
        lora_paths = settings.get("lora_paths") or []
        strength = settings.get("ltx_strength")
        window_frames = settings.get("ltx_window_frames")
        overlap_frames = settings.get("ltx_overlap_frames")
        current_strength = float(strength) if isinstance(strength, (int, float)) and not isinstance(strength, bool) else 1.05
        current_rescue_mode = str(settings.get("rescue_mode", "auto_guided"))
        config_options: dict[str, Any] = {
            "strength": current_strength,
            "window_frames": window_frames if isinstance(window_frames, int) and not isinstance(window_frames, bool) else 96,
            "seam_overlap_frames": overlap_frames if isinstance(overlap_frames, int) and not isinstance(overlap_frames, bool) else 12,
            "crop_align_multiple": 32,
            "adapter_path": lora_paths[0] if len(lora_paths) == 1 else None,
            "gpu_memory_cap_percent": gpu_memory_cap_percent,
            "rescue_mode": current_rescue_mode,
            "tail_reflect_pad_frames": settings.get("tail_reflect_pad_frames"),
        }
        try:
            config_parameters = inspect.signature(RestoreConfig).parameters
        except (TypeError, ValueError):
            config_parameters = {}
        config = RestoreConfig(**{name: value for name, value in config_options.items() if name in config_parameters})
        worker = self._create_restore_worker_for_mode(settings, status, device, performance_mode)
        cancel_event = threading.Event()

        def cancel_check() -> bool:
            if stop():
                cancel_event.set()
                return True
            return False

        replacements: Any = None

        def on_checkpoint(checkpoint: Any) -> None:
            if replacements is None:
                return
            ctx.telemetry.reconstructed_frames = len(replacements.frame_indices)
            ctx.telemetry.report(
                "restore",
                len(replacements.frame_indices),
                reconstructed,
                extra={"window_index": checkpoint.window_index, "window_count": checkpoint.window_count, "phase": checkpoint.phase},
            )
            ctx.control.check("restore")

        from nirmal.core.models import VerificationSettings
        from nirmal.verifier import VerificationStatus
        from nirmal.verifier.stage import plan_verification_escalation

        verification_settings = VerificationSettings.model_validate(settings.get("verification") or {})
        tail_reflect_pad_frames = settings.get("tail_reflect_pad_frames")
        restored: Any = None
        try:
            for attempt in range(verification_settings.max_retries + 1):
                ctx.control.boundary("restore")
                logger.info(
                    "Restoration attempt %s/%s strength=%.2f rescue_mode=%s.",
                    attempt + 1,
                    verification_settings.max_retries + 1,
                    current_strength,
                    current_rescue_mode,
                    extra={"source": "job", "job_id": ctx.job_id, "stage": "restore"},
                )
                if replacements is not None:
                    replacements.close()
                replacements = ReplacementFrameStore(
                    expected_hw=(height, width),
                    spill_dir=ctx.workdir / "replacements" / f"attempt-{attempt}",
                    max_memory_frames=16,
                )
                active_config_options: dict[str, Any] = {"strength": current_strength}
                if "rescue_mode" in config_parameters:
                    active_config_options["rescue_mode"] = current_rescue_mode
                if "tail_reflect_pad_frames" in config_parameters:
                    active_config_options["tail_reflect_pad_frames"] = tail_reflect_pad_frames
                active_config = replace(config, **active_config_options)
                specialist_kwargs = _restoration_execution_kwargs(
                    settings,
                    performance_mode,
                    model_id=status_model_id,
                    weights_root=status.weights_root,
                    local_runtime=self._runtime,
                )
                restore_kwargs: dict[str, Any] = {
                    "manifest": core_manifest,
                    "source_path": ctx.source,
                    "device": device,
                    "worker": worker,
                    "config": active_config,
                    "gpu_memory_cap_percent": gpu_memory_cap_percent,
                    "lora_strength": effective_lora_strength,
                    "lora_modules": tuple(
                        (str(module["path"]), float(module.get("strength", 1.0)))
                        for module in active_lora_modules
                    ),
                    "frame_sink": replacements.frame_sink,
                    "cancel_event": cancel_event,
                    "cancel_check": cancel_check,
                    "checkpoint_callback": on_checkpoint,
                    "rescue_mode": current_rescue_mode,
                    "tail_reflect_pad_frames": tail_reflect_pad_frames,
                }
                try:
                    if not getattr(self._bindings.restore_manifest, "_is_default_lazy_binding", False):
                        restored = _call_with_supported_kwargs(self._bindings.restore_manifest, **restore_kwargs)
                    else:
                        restored = _restore_with_optional_specialist_adapter(
                            self._bindings.restore_manifest,
                            restore_kwargs=restore_kwargs,
                            specialist_kwargs=specialist_kwargs,
                        )
                except BaseException:
                    replacements.close()
                    raise
                if restored.status == "cancelled" or stop():
                    replacements.close()
                    raise _StopRequested()
                if restored.status != "completed":
                    replacements.close()
                    raise _ExecutionError(
                        restored.error_code or "restore_failed",
                        "The restoration stage did not produce a complete result.",
                        stage="restore",
                        recoverable=restored.status == "unavailable",
                    )
                ctx.telemetry.reconstructed_frames = len(replacements.frame_indices)
                _release_cuda_memory()
                verified = self._run_verification(
                    ctx,
                    settings,
                    status.weights_root,
                    device,
                    records,
                    replacements,
                    source_sha,
                    width,
                    height,
                    manifest,
                    retry_index=attempt,
                    strict_auto_revert=settings.get("strict_auto_revert", False) is True,
                )
                failed_result = next((item for item in verified.results if item.status is not VerificationStatus.PASS), None)
                if failed_result is None:
                    logger.info(
                        "Stage 3 verification passed on attempt %s; restored_frames=%s.",
                        attempt + 1,
                        len(replacements.frame_indices),
                        extra={"source": "job", "job_id": ctx.job_id, "stage": "verify"},
                    )
                    counts: dict[str, int] = {}
                    for span_result in restored.span_results:
                        counts[span_result.status.value] = counts.get(span_result.status.value, 0) + 1
                    self._store.complete_v2_stage(ctx.job_id, "restore", {
                        "span_status_counts": counts,
                        "total_inference_calls": restored.total_inference_calls,
                        "replacement_frame_count": len(replacements.frame_indices),
                        "lora_adapter": Path(active_config.adapter_path).name if active_config.adapter_path else None,
                        "verification_retries": attempt,
                        "final_strength": current_strength,
                        "final_rescue_mode": current_rescue_mode,
                    })
                    ctx.telemetry.report("restore", len(replacements.frame_indices), reconstructed, force=True)
                    ctx.telemetry.finish_stage("restore", len(replacements.frame_indices))
                    ctx.metrics["restore"]["verification_retries"] = attempt
                    ctx.metrics["restore"]["final_strength"] = current_strength
                    ctx.metrics["restore"]["final_rescue_mode"] = current_rescue_mode
                    return verified
                if settings.get("strict_auto_revert", False) is not True:
                    logger.warning(
                        "Stage 3 quality needs review; preserving restored frames under telemetry_only policy.",
                        extra={"source": "job", "job_id": ctx.job_id, "stage": "verify"},
                    )
                    telemetry_badges = [
                        {
                            "start_frame": item.start_frame,
                            "end_frame": item.end_frame,
                            "badges": list(item.telemetry_badges),
                            "quality_scores": item.quality_scores,
                        }
                        for item in verified.results
                    ]
                    self._store.complete_v2_stage(ctx.job_id, "restore", {
                        "replacement_frame_count": len(replacements.frame_indices),
                        "verification_retries": attempt,
                        "final_strength": current_strength,
                        "final_rescue_mode": current_rescue_mode,
                        "verification_policy": "telemetry_only",
                    })
                    ctx.metrics["restore"] = {
                        **(ctx.metrics.get("restore") or {}),
                        "verification_retries": attempt,
                        "final_strength": current_strength,
                        "final_rescue_mode": current_rescue_mode,
                        "verification_policy": "telemetry_only",
                        "telemetry_badges": telemetry_badges,
                    }
                    ctx.telemetry.report("restore", len(replacements.frame_indices), reconstructed, force=True)
                    ctx.telemetry.finish_stage("restore", len(replacements.frame_indices))
                    return verified
                plan = plan_verification_escalation(
                    failed_result,
                    current_strength=current_strength,
                    current_rescue_mode=current_rescue_mode,
                )
                logger.info(
                    "Stage 3 verification returned %s on attempt %s; escalation=%s next_strength=%.2f next_rescue_mode=%s.",
                    failed_result.status.value,
                    attempt + 1,
                    plan.action.value,
                    plan.next_strength,
                    plan.next_rescue_mode or current_rescue_mode,
                    extra={"source": "job", "job_id": ctx.job_id, "stage": "verify"},
                )
                if plan.flagged or attempt >= verification_settings.max_retries:
                    replacements.close()
                    raise _ExecutionError(
                        "verification_failed",
                        f"Stage 3 verification returned {failed_result.status.value} after {attempt} retries.",
                        stage="verify",
                        remediation="Review the span in the editor or adjust restoration settings and retry.",
                    )
                current_strength = plan.next_strength
                current_rescue_mode = plan.next_rescue_mode or current_rescue_mode
            raise _ExecutionError("verification_failed", "Stage 3 verification did not pass.", stage="verify")
        except BaseException:
            if replacements is not None:
                replacements.close()
            raise

    def _run_verification(self, ctx, settings, weights_root, device, records, replacements, source_sha, width, height, manifest, *, retry_index: int = 0, strict_auto_revert: bool = False) -> _RestoreOutcome:  # type: ignore[no-untyped-def]
        from nirmal.core.models import SpanKind, SpanROI, VerificationSettings
        from nirmal.restore import compute_window_crop_rect, effective_roi_for_frame, iter_frame_range, resolve_span_rois
        from nirmal.verifier import VerificationStatus

        ctx.control.boundary("verify")
        detector_load_error: str | None = None
        try:
            detector = self._bindings.load_verification_detector(
                settings, weights_root, device, str(ctx.workdir)
            )
        except Exception as exc:
            if strict_auto_revert:
                raise _ExecutionError(
                    "verification_detector_unavailable",
                    "Strict verification could not load the residual mosaic detector.",
                    stage="verify",
                    remediation="Restore the pinned local verification detector or turn off strict auto-revert.",
                    recoverable=True,
                ) from exc
            detector = None
            detector_load_error = type(exc).__name__
        verification_settings = VerificationSettings.model_validate(settings.get("verification") or {})
        results: list[Any] = []
        verified_frames = 0
        total_frames = sum(span.end_frame - span.start_frame + 1 for span in records)
        try:
            for span in records:
                ctx.control.check("verify", force=True)
                indices = range(span.start_frame, span.end_frame + 1)
                if any(index not in replacements for index in indices):
                    raise _ExecutionError("restored_frames_missing", "Restored-frame artifacts are missing for a span.", stage="verify")
                resolved = resolve_span_rois(span, width, height)
                if resolved is None:
                    raise _ExecutionError("verification_roi_missing", "A restored span has no usable ROI evidence.", stage="verify")
                rois = []
                for frame_index in indices:
                    boxes, polygons = effective_roi_for_frame(resolved, frame_index, width, height)
                    rect = compute_window_crop_rect([(boxes, polygons)], width, height, margin_px=0, align_multiple=1)
                    rois.append(SpanROI(frame=frame_index, x0=rect.x0, y0=rect.y0, x1=rect.x1, y1=rect.y1))

                def source_frames(span: Any = span) -> Iterator[Any]:
                    for _, frame in iter_frame_range(ctx.source, span.start_frame, span.end_frame, expected_width=width, expected_height=height, cancel_check=lambda: False):
                        ctx.control.check("verify")
                        yield frame

                def restored_frames(span: Any = span) -> Iterator[Any]:
                    for index in range(span.start_frame, span.end_frame + 1):
                        yield replacements.get(index)

                verify_kwargs: dict[str, Any] = {
                    "detector": detector,
                    "rois": tuple(rois),
                    "start_frame": span.start_frame,
                    "source_sha256": source_sha,
                    "retries_used": retry_index,
                    "settings": verification_settings,
                    "span_kind": str(getattr(span.kind, "value", span.kind)),
                    "calibrated": False,
                    "strict_auto_revert": strict_auto_revert,
                }
                result = _call_with_supported_kwargs(
                    self._bindings.verify_frame_pairs,
                    source_frames(),
                    restored_frames(),
                    **verify_kwargs,
                )
                results.append(result)
                verified_frames += result.frame_count
                ctx.telemetry.report("verify", verified_frames, total_frames, extra={
                    "span_status": result.status.value,
                    "thresholds_calibrated": result.thresholds_calibrated,
                    "retry_index": retry_index,
                })
        finally:
            del detector
            _release_cuda_memory()
        clean = tuple(
            (span.start_frame, span.end_frame)
            for span in manifest.spans
            if str(getattr(span.kind, "value", span.kind)) == SpanKind.CLEAN_PASSTHROUGH.value
        )
        expected = sorted(index for result in results for index in range(result.start_frame, result.end_frame + 1))
        if expected != list(replacements.frame_indices):
            raise _ExecutionError("verification_coverage_mismatch", "Verified frame coverage does not match restored frames.", stage="verify")
        digests = {index: replacements.frame_sha256(index) for index in expected}
        review_payload = {
            "verified_span_count": len(results),
            "verified_frame_count": verified_frames,
            "thresholds_calibrated": all(result.thresholds_calibrated for result in results),
            "statuses": [result.status.value for result in results],
            "verification_policy": "strict_auto_revert" if strict_auto_revert else "telemetry_only",
            "strict_auto_revert": strict_auto_revert,
            "telemetry_badges": [
                {
                    "start_frame": result.start_frame,
                    "end_frame": result.end_frame,
                    "badges": list(result.telemetry_badges),
                    "quality_scores": result.quality_scores,
                }
                for result in results
            ],
            "detector_load_error": detector_load_error,
        }
        self._store.complete_v2_stage(ctx.job_id, "verify", review_payload)
        ctx.telemetry.report("verify", verified_frames, total_frames, force=True)
        ctx.telemetry.finish_stage("verify", verified_frames)
        ctx.metrics["restore"] = {"replacement_frames": len(expected), "verified_spans": len(results)}
        return _RestoreOutcome(replacements, tuple(results), source_sha, digests, clean)

    @staticmethod
    def _release_restore(restore: _RestoreOutcome) -> None:
        if restore.replacements is not None:
            with contextlib.suppress(Exception):
                restore.replacements.close()
            restore.replacements = None

    def _assemble_restored(
        self,
        ctx: _JobContext,
        source_info: _MediaInfo,
        restore: _RestoreOutcome,
        destination: Path,
        *,
        intermediate_output: bool,
        stage: str,
    ) -> dict[str, Any]:
        from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxStatus

        output_settings = ctx.request.get("output") or {}
        if intermediate_output:
            turbo_gpu = self._turbo_gpu_required(ctx)
            config_values = dict(
                video_codec="h264_nvenc" if turbo_gpu else "libx264",
                pix_fmt="yuv444p",
                codec_options=(
                    (("preset", "p4"), ("rc", "vbr"), ("cq", "13"))
                    if turbo_gpu
                    else (("preset", "fast"), ("crf", "8"))
                ),
                require_cuda_decode=turbo_gpu,
                preserve_audio=False,
                preserve_subtitles=False,
                expected_clean_ranges=restore.clean_ranges,
            )
        else:
            codec_id = str(output_settings.get("codec", "h264"))
            quality = str(output_settings.get("quality", "same_as_source"))
            if codec_id not in _FRAME_MUX_CODEC:
                raise _ExecutionError("codec_unsupported", "The requested output codec is unsupported.", stage=stage)
            turbo_gpu = self._turbo_gpu_required(ctx)
            selected_encoder = (
                {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "av1": "av1_nvenc"}[codec_id]
                if turbo_gpu
                else _FRAME_MUX_CODEC[codec_id]
            )
            if turbo_gpu and codec_id == "av1":
                available_encoders = _available_frame_mux_encoders()
                if "av1_nvenc" not in available_encoders:
                    fallback_encoder = next(
                        (
                            encoder
                            for encoder in ("libsvtav1", "hevc_nvenc")
                            if encoder in available_encoders
                        ),
                        None,
                    )
                    if fallback_encoder is None:
                        raise _ExecutionError(
                            "encoder_unavailable",
                            "The local frame muxer does not expose AV1 NVENC, SVT-AV1, or HEVC NVENC.",
                            stage=stage,
                            remediation="Install a local FFmpeg/PyAV build with AV1 NVENC or SVT-AV1 support.",
                            recoverable=True,
                        )
                    selected_encoder = fallback_encoder
                    ctx.metrics["assembly_encoder_fallback"] = {
                        "requested_codec": codec_id,
                        "encoder": fallback_encoder,
                        "reason": "av1_nvenc_unavailable",
                    }
            selected_encoder_is_nvenc = selected_encoder.endswith("_nvenc")
            selected_codec_options = (
                (("preset", "p4"), ("rc", "vbr"), ("cq", "13"))
                if turbo_gpu and selected_encoder_is_nvenc
                else _FRAME_MUX_OPTIONS[codec_id].get(quality, _FRAME_MUX_OPTIONS[codec_id]["same_as_source"])
            )
            config_values = dict(
                video_codec=selected_encoder,
                codec_options=selected_codec_options,
                require_cuda_decode=turbo_gpu,
                preserve_audio=True,
                preserve_subtitles=ctx.mode not in SUBTITLE_MODES,
                preserve_metadata=True,
                expected_clean_ranges=restore.clean_ranges,
            )
            src_pix_fmt = getattr(source_info, "pixel_format", None)
            if (
                isinstance(src_pix_fmt, str)
                and src_pix_fmt
                and src_pix_fmt != "unknown"
                and not selected_encoder_is_nvenc
                and (
                    selected_encoder != "libx264"
                    or src_pix_fmt in {"yuv420p", "yuv422p", "yuv444p"}
                )
            ):
                config_values["pix_fmt"] = src_pix_fmt
            if any(item.name == "splice_mode" for item in dataclass_fields(FrameMuxConfig)):
                requested_splice_mode = output_settings.get("splice_mode")
                if requested_splice_mode in {"smart_gop", "full_reencode"}:
                    config_values["splice_mode"] = requested_splice_mode
                else:
                    config_values["splice_mode"] = "full_reencode" if turbo_gpu else "auto"
        config = FrameMuxConfig(**config_values)
        total = source_info.frame_count

        def progress(done: int, replaced: int) -> None:
            ctx.telemetry.report(stage, done, total, extra={"replaced_frames": replaced, "operation": "verified_frame_assembly"})

        result = self._bindings.assemble_verified_output(
            ctx.source,
            destination,
            restore.replacements,
            restore.results,
            source_sha256=restore.source_sha256,
            config=config,
            expected_replacement_sha256=restore.replacement_sha256,
            strict_auto_revert=(
                ctx.request.get("restoration_settings", {}).get("strict_auto_revert", False) is True
            ),
            cancel_check=ctx.control.stop_requested,
            progress_callback=progress,
        )
        if not result.ok:
            if result.status is FrameMuxStatus.CANCELLED:
                raise _StopRequested()
            reasons = list(getattr(result, "fallback_reasons", ()))
            detail = result.error_message or "Verified frame assembly failed."
            if reasons:
                detail = f"{detail} ({', '.join(str(r) for r in reasons)})"
            raise _ExecutionError(result.error_code or "frame_mux_failed", detail, stage=stage)
        direct_nvenc = str(config.video_codec).endswith("_nvenc")
        if direct_nvenc:
            ctx.metrics["assembly_encoder"] = {
                "encoder": config.video_codec,
                "nvenc_fallback": False,
                "direct_frame_mux": True,
            }
        if (
            not direct_nvenc
            and not intermediate_output
            and not bool(getattr(result, "clean_passthrough_packet_copied", False))
        ):
            encoder_args = self._encoder_args(ctx, stage=stage)
            if any(value.endswith("_nvenc") for value in encoder_args):
                encoded = destination.with_name(f".{destination.stem}.nirmal-{uuid.uuid4().hex}.encoded{destination.suffix}")
                command = [
                    _tool("ffmpeg"), "-hide_banner", "-nostdin", "-xerror", "-n", "-copyts",
                    "-i", str(destination), "-map", "0:v:0", "-map", "0:a?", "-map", "0:s?",
                    "-map_metadata", "0", "-map_chapters", "0",
                    *encoder_args,
                    *self._color_args(source_info),
                    "-c:a", "copy", "-c:s", "copy", "-progress", "pipe:1", "-nostats", str(encoded),
                ]
                try:
                    self._run_ffmpeg_with_encoder_fallback(
                        ctx,
                        command,
                        encoder_args=encoder_args,
                        stage=stage,
                        total_frames=source_info.frame_count,
                        label="restored output encode",
                    )
                    os.replace(encoded, destination)
                    ctx.metrics["assembly_encoder"] = {"encoder": encoder_args[1], "nvenc_fallback": False}
                finally:
                    with contextlib.suppress(OSError):
                        encoded.unlink(missing_ok=True)
        details = getattr(result, "details", {})
        verification_policy = (
            details.get("verification_policy")
            if isinstance(details, Mapping)
            else None
        ) or (
            "strict_auto_revert"
            if ctx.request.get("restoration_settings", {}).get("strict_auto_revert", False) is True
            else "telemetry_only"
        )
        smart_splice = details.get("smart_splice") if isinstance(details, Mapping) else None
        if isinstance(smart_splice, Mapping):
            smart_splice = {**smart_splice, "clean_passthrough_packet_copied": bool(getattr(result, "clean_passthrough_packet_copied", False))}
        assembly = {
            "total_video_frames": result.total_video_frames,
            "replaced_frame_count": result.replaced_frame_count,
            "passthrough_frame_count": result.passthrough_frame_count,
            "audio_streams_copied": result.audio_streams_copied,
            "timeline_verified": result.timeline_verified,
            "clean_passthrough_packet_copied": bool(getattr(result, "clean_passthrough_packet_copied", False)),
            "packet_copied_frame_count": int(getattr(result, "packet_copied_frame_count", 0)),
            "reencoded_frame_count": int(getattr(result, "reencoded_frame_count", result.replaced_frame_count)),
            "fallback_reasons": list(getattr(result, "fallback_reasons", ())),
            "verification_policy": verification_policy,
            "strict_auto_revert": verification_policy == "strict_auto_revert",
            "telemetry_badges": details.get("telemetry_badges", []) if isinstance(details, Mapping) else [],
            "span_quality": details.get("span_quality", []) if isinstance(details, Mapping) else [],
            "smart_splice": smart_splice,
        }
        ctx.metrics["assembly" if not intermediate_output else "restored_intermediate"] = assembly
        return assembly

    # -- upscale ---------------------------------------------------------------

    def _run_upscale(
        self,
        ctx: _JobContext,
        input_path: Path,
        source_info: _MediaInfo,
        *,
        restore_replacements: Any = None,
        restore_replacement_sha256: Mapping[int, str] | None = None,
        source_sha256: str | None = None,
    ) -> _UpscaleOutcome:
        import av

        from nirmal.core.checkpoints import identity_fingerprint
        from nirmal.upscale.contract import FrameIdentity, StreamGeometry

        settings = dict(ctx.request["upscale"])
        model_id = str(settings["model_id"])
        status = self._runtime.upscale_status(model_id)
        if not status.available:
            raise _ExecutionError(
                "upscale_model_unavailable",
                "The selected upscale model is not verified and loadable on this machine.",
                stage="upscale",
                remediation="Download or import the pinned .safetensors artifact in the Model Hub.",
                recoverable=True,
            )
        stop = ctx.control.stop_requested
        info = source_info if input_path == ctx.source else _media_info(
            input_path,
            stop,
            require_cuda_decode=self._turbo_gpu_required(ctx),
        )
        if info.frame_count != source_info.frame_count:
            raise _ExecutionError("frame_count_mismatch", "The upscale input does not match the source frame count.", stage="upscale")
        output_settings = ctx.request.get("output") or {}
        preserve_source_color = output_settings.get("color_policy") == "preserve_source"
        color_matrix = _upscale_color_matrix(source_info, preserve_source=preserve_source_color)
        geometry = StreamGeometry(
            width=info.width,
            height=info.height,
            pix_fmt="rgb24",
            color_primaries=source_info.color.get("color_primaries"),
            color_transfer=source_info.color.get("color_transfer"),
            color_space=source_info.color.get("color_space"),
            color_range=source_info.color.get("color_range"),
            fps_num=info.fps.numerator,
            fps_den=info.fps.denominator,
            frame_count=info.frame_count,
            time_base_num=info.time_base.numerator,
            time_base_den=info.time_base.denominator,
        )
        try:
            upscaler = _FrameUpscaler(
                self._bindings.create_upscaler,
                model_id,
                status.weights_root,
                geometry,
                settings.get("tile_size"),
                settings.get("tile_overlap"),
                device_policy=str(settings.get("device_policy", "auto")),
                device_ids=list(settings.get("device_ids") or []),
                precision=str(settings.get("precision", "auto")),
            )
        except _ExecutionError:
            raise
        except Exception as exc:
            reason = getattr(exc, "reason_code", None)
            code = reason if isinstance(reason, str) and reason.replace("_", "").isalnum() and reason.islower() else "upscale_model_load_failed"
            raise _ExecutionError(code, "The verified upscale model could not be loaded.", stage="upscale") from exc
        try:
            plan = _scale_plan(settings["scale"], str(settings.get("target_policy", "preserve_aspect")), info.width, info.height, upscaler.scale)
            input_sha = source_sha256 if source_sha256 is not None else _sha256_file(input_path, stop)
            identity = {
                "version": 1,
                "input_sha256": input_sha,
                "model_id": model_id,
                "output": [plan.output_width, plan.output_height],
                "scale": settings["scale"],
                "target_policy": settings.get("target_policy"),
                "tiles": [settings.get("tile_size"), settings.get("tile_overlap")],
                "encoder": _PART_ENCODER_OPTIONS,
                "time_base": [info.time_base.numerator, info.time_base.denominator],
            }
            if restore_replacements is not None:
                identity["replacement_sha256_fingerprint"] = _replacement_digest_fingerprint(restore_replacement_sha256 or {})
            fingerprint = identity_fingerprint(identity)
            ranges = self._part_ranges(ctx.request, info)
            root = self._parts_root(ctx.request, ctx.output)
            parts_dir = root / ".nirmal-parts" / ctx.job_id
            parts_dir.mkdir(parents=True, exist_ok=True)
            part_state = self._prepare_parts(ctx, ranges, info, fingerprint, root)
            total = info.frame_count
            done = 0
            effective = f"{plan.output_width}x{plan.output_height}"
            part_paths: list[Path] = []
            part_ids: list[str] = []
            encoder: _PartEncoder | None = None
            current_part: dict[str, Any] | None = None
            part_index = 0
            ctx.control.boundary("upscale")
            with av.open(str(input_path), mode="r") as container:
                stream = container.streams.video[0]
                stream.cctx.thread_type = "AUTO"
                try:
                    for frame_index, frame in enumerate(container.decode(stream)):
                        if frame_index >= total or int(frame.pts) != info.frame_pts[frame_index]:
                            raise _ExecutionError("frame_identity_mismatch", "Decoded frames do not match the planned frame timeline.", stage="upscale")
                        start, end = ranges[part_index]
                        prepared = part_state[part_index]
                        if prepared["reused"]:
                            done += 1
                            if frame_index == end:
                                part_paths.append(root / prepared["part"]["output_relpath"])
                                part_ids.append(prepared["part"]["part_id"])
                                self._reclaim_spilled_restore_replacements(restore_replacements, start, end)
                                part_index += 1
                            continue
                        if encoder is None:
                            ctx.control.boundary("upscale")
                            current_part = self._start_part(ctx, part_index, start, end, info, prepared)
                            temp_path = parts_dir / f".part-{part_index:04d}.{uuid.uuid4().hex}.tmp.mp4"
                            encoder = _PartEncoder(
                                temp_path,
                                plan.output_width,
                                plan.output_height,
                                info.fps,
                                info.time_base,
                                source_info.color_tags,
                                color_matrix,
                            )
                        if restore_replacements is not None and frame_index in restore_replacements:
                            rgb = restore_replacements.get(frame_index)
                        else:
                            rgb = frame.reformat(
                                format="rgb24",
                                src_colorspace=color_matrix,
                                dst_colorspace=color_matrix,
                            ).to_ndarray()
                        native = upscaler.upscale(rgb, FrameIdentity(frame_index, int(frame.pts), info.time_base.numerator, info.time_base.denominator))
                        encoder.encode(_apply_scale_plan(native, plan), int(frame.pts))
                        done += 1
                        ctx.telemetry.report(
                            "upscale",
                            done,
                            total,
                            event_type="upscale.progress",
                            extra={
                                "model_id": model_id,
                                "current_frame": frame_index,
                                "current_window": part_index,
                                "completed_windows": part_index,
                                "total_windows": len(ranges),
                                "effective_resolution": effective,
                                "effective_device": upscaler.device,
                                "inference_mode": upscaler.mode,
                            },
                        )
                        if frame_index == end:
                            assert current_part is not None
                            final = self._finish_part(ctx, encoder, current_part, root, info, fingerprint, identity)
                            self._reclaim_spilled_restore_replacements(
                                restore_replacements,
                                current_part["start_frame"],
                                current_part["end_frame"],
                            )
                            encoder = None
                            part_paths.append(final)
                            part_ids.append(current_part["part_id"])
                            part_index += 1
                            current_part = None
                            ctx.control.check("upscale", force=True)
                        else:
                            ctx.control.check("upscale")
                finally:
                    if encoder is not None:
                        encoder.abort()
            if done != total or part_index != len(ranges):
                raise _ExecutionError("frame_count_mismatch", "The upscale pass did not cover every source frame.", stage="upscale")
            self._store.complete_v2_stage(ctx.job_id, "upscale", {
                "model_id": model_id,
                "frames": total,
                "parts": len(part_paths),
                "reused_parts": sum(1 for item in part_state if item["reused"]),
                "effective_resolution": effective,
                "device": upscaler.device,
                "precision": upscaler.precision,
                "inference_mode": upscaler.mode,
                "native_scale": upscaler.scale,
                "interpolated_beyond_native": plan.beyond_native,
            })
            ctx.telemetry.report("upscale", total, total, force=True, event_type="upscale.progress", extra={
                "model_id": model_id, "current_frame": total - 1, "completed_windows": len(ranges), "total_windows": len(ranges),
                "effective_resolution": effective, "effective_device": upscaler.device,
            })
            ctx.telemetry.finish_stage("upscale", total)
            ctx.metrics["upscale"] = {"model_id": model_id, "effective_resolution": effective, "device": upscaler.device, "inference_mode": upscaler.mode, "parts": len(part_paths)}
            return _UpscaleOutcome(
                part_paths, part_ids, total, info.frame_pts[0], info.time_base, plan.output_width, plan.output_height,
                model_id, upscaler.device, upscaler.precision, upscaler.mode, plan.beyond_native,
            )
        finally:
            upscaler.close()

    @staticmethod
    def _reclaim_spilled_restore_replacements(replacements: Any, start_frame: int, end_frame: int) -> None:
        discard_range = getattr(replacements, "discard_range", None)
        if callable(discard_range):
            discard_range(start_frame, end_frame)
            return
        spilled = getattr(replacements, "_spilled", None)
        if not isinstance(spilled, dict):
            return
        for frame_index, entry in tuple(spilled.items()):
            if start_frame <= frame_index <= end_frame:
                with contextlib.suppress(OSError):
                    entry.path.unlink(missing_ok=True)
                del spilled[frame_index]

    @staticmethod
    def _part_ranges(request: dict[str, Any], info: _MediaInfo) -> list[tuple[int, int]]:
        segmentation = request.get("segmentation") or {}
        enabled = segmentation.get("enabled", "auto")
        active = info.duration_seconds > 300 if enabled == "auto" else bool(enabled)
        total = info.frame_count
        if not active:
            return [(0, total - 1)]
        seconds = int(segmentation.get("target_part_duration_seconds", 300))
        per_part = max(1, round(seconds * info.fps.numerator / info.fps.denominator))
        return [(start, min(total - 1, start + per_part - 1)) for start in range(0, total, per_part)]

    def _prepare_parts(self, ctx: _JobContext, ranges: list[tuple[int, int]], info: _MediaInfo, fingerprint: str, root: Path) -> list[dict[str, Any]]:
        """Reuse parts verified for this exact identity (after a resumable Stop); discard stale ones."""
        existing = {part["part_index"]: part for part in self._store.list_job_parts(ctx.job_id)}
        checkpoints = {row["window_index"]: row for row in self._store.list_upscale_checkpoints(ctx.job_id)}
        prepared: list[dict[str, Any]] = []
        stale: list[str] = []
        for index, (start, end) in enumerate(ranges):
            part = existing.get(index)
            checkpoint = checkpoints.get(index)
            reused = False
            if part is not None and part["state"] in {"ready", "partial_ready"}:
                path = root / part["output_relpath"]
                if (
                    checkpoint is not None
                    and checkpoint.get("identity_fingerprint") == fingerprint
                    and checkpoint.get("output_sha256") == part.get("sha256")
                    and part["start_frame"] == start
                    and part["end_frame"] == end
                    and path.is_file()
                    and _sha256_file(path, ctx.control.stop_requested) == part.get("sha256")
                ):
                    reused = True
                else:
                    with contextlib.suppress(OSError):
                        path.unlink(missing_ok=True)
                    stale.append(part["part_id"])
                    part = None
            elif part is not None and part["state"] == "failed":
                failure = part.get("failure_details") or {}
                if failure.get("code") not in {"interrupted_after_restart", "stopped_before_part_commit"}:
                    stale.append(part["part_id"])
                    part = None
            prepared.append({"reused": reused, "part": part})
        if stale:
            self._store.discard_job_parts(ctx.job_id, stale)
        return prepared

    def _start_part(self, ctx: _JobContext, index: int, start: int, end: int, info: _MediaInfo, prepared: dict[str, Any]) -> dict[str, Any]:
        existing = prepared.get("part")
        part = self._store.create_job_part(
            ctx.job_id,
            index,
            start,
            end,
            info.frame_pts[start],
            info.frame_pts[end],
            info.time_base.numerator,
            info.time_base.denominator,
            start,
            end,
            f".nirmal-parts/{ctx.job_id}/part-{index:04d}.mp4",
            part_id=existing["part_id"] if existing else None,
        )
        return self._store.transition_job_part(part["part_id"], "processing")

    def _finish_part(self, ctx: _JobContext, encoder: _PartEncoder, part: dict[str, Any], root: Path, info: _MediaInfo, fingerprint: str, identity: dict[str, Any]) -> Path:
        encoder.close()
        final = root / part["output_relpath"]
        published = self._store.publish_job_part(part["part_id"], encoder.path, final, frame_count=part["end_frame"] - part["start_frame"] + 1)
        self._store.save_upscale_checkpoint(
            ctx.job_id,
            attempt=1,
            window_index=part["part_index"],
            window_start=part["start_frame"],
            window_end=part["end_frame"],
            pts=part["last_pts"],
            time_base_num=info.time_base.numerator,
            time_base_den=info.time_base.denominator,
            identity=identity,
            output_relpath=part["output_relpath"],
            output_sha256=published["sha256"],
        )
        return final

    def _final_mux_upscaled(self, ctx: _JobContext, upscaled: _UpscaleOutcome, source_info: _MediaInfo, destination: Path, *, include_subtitles: bool) -> None:
        container = "mp4" if destination.suffix.casefold() == ".mp4" else "mkv"
        if include_subtitles and source_info.subtitle_codecs and not subtitle_codecs_fit_container(list(source_info.subtitle_codecs), container):
            raise _ExecutionError("subtitle_container_incompatible", "Source subtitle tracks cannot be kept in the output container.", stage="assemble")
        command = [_tool("ffmpeg"), "-hide_banner", "-nostdin", "-xerror", "-n", "-copyts"]
        if len(upscaled.part_paths) == 1:
            command += ["-i", str(upscaled.part_paths[0])]
        else:
            listing = ctx.workdir / "parts.txt"
            listing.write_text("".join(self._concat_file_line(path) for path in upscaled.part_paths), encoding="utf-8", newline="")
            offset = Fraction(upscaled.first_pts) * upscaled.time_base
            command += ["-itsoffset", f"{float(offset):.9f}", "-f", "concat", "-safe", "0", "-i", str(listing)]
        command += ["-i", str(ctx.source), "-map", "0:v:0", "-map", "1:a?"]
        if include_subtitles and source_info.subtitle_codecs:
            command += ["-map", "1:s?"]
        command += ["-map_metadata", "1", "-map_chapters", "1"]
        encoder_args = self._encoder_args(ctx, stage="assemble")
        command += encoder_args
        command += self._color_args(source_info)
        command += ["-c:a", "copy"]
        if include_subtitles and source_info.subtitle_codecs:
            command += ["-c:s", "copy"]
        if container == "mp4":
            command += ["-movflags", "+faststart"]
        command += ["-progress", "pipe:1", "-nostats", str(destination)]
        self._run_ffmpeg_with_encoder_fallback(
            ctx,
            command,
            encoder_args=encoder_args,
            stage="assemble",
            total_frames=upscaled.frame_count,
            label="final mux",
        )

    def _remux_source(self, ctx: _JobContext, source_info: _MediaInfo, destination: Path, *, include_subtitles: bool) -> None:
        """skip_bypass: no mosaic spans were detected, so the source video is stream-copied losslessly."""
        container = "mp4" if destination.suffix.casefold() == ".mp4" else "mkv"
        keep_subtitles = include_subtitles and bool(source_info.subtitle_codecs)
        if keep_subtitles and not subtitle_codecs_fit_container(list(source_info.subtitle_codecs), container):
            raise _ExecutionError("subtitle_container_incompatible", "Source subtitle tracks cannot be kept in the output container.", stage="assemble")
        command = [_tool("ffmpeg"), "-hide_banner", "-nostdin", "-xerror", "-n", "-i", str(ctx.source), "-map", "0:v:0", "-map", "0:a?"]
        if keep_subtitles:
            command += ["-map", "0:s?"]
        command += ["-map_metadata", "0", "-map_chapters", "0", "-c", "copy"]
        if container == "mp4":
            command += ["-movflags", "+faststart"]
        command += ["-progress", "pipe:1", "-nostats", str(destination)]
        self._run_ffmpeg(ctx, command, stage="assemble", total_frames=source_info.frame_count, label="lossless passthrough remux")
        ctx.metrics["assembly"] = {"strategy": "skip_bypass_stream_copy", "video_reencoded": False}

    @staticmethod
    def _encoder_args(ctx: _JobContext, *, stage: str, force_cpu: bool = False) -> list[str]:
        output_settings = ctx.request.get("output") or {}
        codec_id = str(output_settings.get("codec", "h264"))
        if codec_id not in _CODEC:
            raise _ExecutionError("codec_unsupported", "The requested output codec is unsupported.", stage=stage)
        encoder, crf_by_quality, extra = _CODEC[codec_id]
        crf = crf_by_quality.get(str(output_settings.get("quality", "same_as_source")), crf_by_quality["same_as_source"])
        nvenc_encoder = {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "av1": "av1_nvenc"}[codec_id]
        preference = str(output_settings.get("encoder_preference", "auto"))
        encoders = _ffmpeg_encoders()
        if not force_cpu and preference in {"auto", "nvenc"} and nvenc_encoder in encoders:
            nvenc_extra = ["-preset", "p4", "-rc", "vbr", "-cq", crf]
            if codec_id == "hevc":
                nvenc_extra += ["-tag:v", "hvc1"]
            return ["-c:v", nvenc_encoder, *nvenc_extra, "-pix_fmt", "yuv420p"]
        if encoder not in encoders:
            raise _ExecutionError("encoder_unavailable", f"FFmpeg on this machine has no {encoder} encoder.", stage=stage, remediation="Install an FFmpeg build with the requested encoder.")
        return ["-c:v", encoder, *extra, "-crf", crf, "-pix_fmt", "yuv420p"]

    def _run_ffmpeg_with_encoder_fallback(
        self,
        ctx: _JobContext,
        command: list[str],
        *,
        encoder_args: list[str],
        stage: str,
        total_frames: int,
        label: str,
    ) -> None:
        try:
            self._run_ffmpeg(ctx, command, stage=stage, total_frames=total_frames, label=label)
        except _ExecutionError:
            if not any(value.endswith("_nvenc") for value in encoder_args):
                raise
            try:
                start = next(
                    index
                    for index in range(len(command) - len(encoder_args) + 1)
                    if command[index : index + len(encoder_args)] == encoder_args
                )
            except StopIteration:
                raise _ExecutionError("encoder_fallback_failed", "The NVENC command could not be converted to CPU encoding.", stage=stage) from None
            output = Path(command[-1])
            with contextlib.suppress(OSError):
                output.unlink(missing_ok=True)
            cpu_args = self._encoder_args(ctx, stage=stage, force_cpu=True)
            fallback = command[:start] + cpu_args + command[start + len(encoder_args) :]
            self._run_ffmpeg(ctx, fallback, stage=stage, total_frames=total_frames, label=f"{label} (CPU fallback)")
            ctx.metrics["assembly_encoder"] = {"encoder": cpu_args[1], "nvenc_fallback": True}

    @staticmethod
    def _concat_file_line(path: Path) -> str:
        return "file '" + path.as_posix().replace("'", "'\\''") + "'\n"

    @staticmethod
    def _color_args(source_info: _MediaInfo) -> list[str]:
        args: list[str] = []
        for key, option in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"), ("color_space", "-colorspace"), ("color_range", "-color_range")):
            value = source_info.color.get(key)
            if value:
                args += [option, value]
        return args

    def _run_ffmpeg(
        self,
        ctx: _JobContext,
        command: list[str],
        *,
        stage: str,
        total_frames: int,
        label: str,
        timeout_seconds: float = 24 * 60 * 60,
    ) -> None:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        latest: dict[str, int] = {"frame": 0}
        stderr_tail: deque[str] = deque(maxlen=40)

        def read_progress() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                if line.startswith("frame="):
                    with contextlib.suppress(ValueError):
                        latest["frame"] = int(line.split("=", 1)[1].strip())

        def read_errors() -> None:
            assert process.stderr is not None
            for line in process.stderr:
                message = line.rstrip()
                if not message:
                    continue
                stderr_tail.append(message)
                log_method = logger.warning if any(
                    marker in message.casefold() for marker in ("error", "warning", "failed")
                ) else logger.info
                log_method(
                    "FFmpeg %s: %s",
                    label,
                    message,
                    extra={"source": "ffmpeg", "job_id": ctx.job_id, "stage": stage},
                )

        readers = [threading.Thread(target=read_progress, daemon=True), threading.Thread(target=read_errors, daemon=True)]
        for reader in readers:
            reader.start()
        started = time.monotonic()
        try:
            while process.poll() is None:
                if ctx.control.stop_requested():
                    _terminate_process_tree(process)
                    raise _StopRequested()
                if time.monotonic() - started > timeout_seconds:
                    _terminate_process_tree(process)
                    raise _ExecutionError("ffmpeg_timeout", f"FFmpeg {label} exceeded its time limit.", stage=stage)
                ctx.telemetry.report(stage, min(latest["frame"], total_frames), total_frames, extra={"operation": label})
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                _terminate_process_tree(process)
            for reader in readers:
                reader.join(timeout=5)
        if process.returncode != 0:
            logger.warning("FFmpeg %s failed with exit code %s: %s", label, process.returncode, " | ".join(list(stderr_tail)[-5:]))
            raise _ExecutionError("ffmpeg_failed", f"FFmpeg {label} failed.", stage=stage)
        ctx.telemetry.report(stage, total_frames, total_frames, force=True, extra={"operation": label})

    # -- subtitles ---------------------------------------------------------------

    def _apply_subtitles(self, ctx: _JobContext, video: Path, destination: Path) -> dict[str, Any]:
        action = ctx.request.get("subtitle_action")
        try:
            if action == "preserve_existing":
                result = mux_preserving_source_subtitles(video_path=video, subtitle_source_path=ctx.source, output_path=destination, overwrite=False)
                return {"action": action, "generated_subtitle_codec": None, "source_subtitle_streams_preserved": result.source_subtitle_streams_preserved}
            subtitle = ctx.request["subtitle"]
            model_root = self._runtime.subtitle_model_root()
            try:
                generated = _call_with_supported_kwargs(
                    self._bindings.generate_subtitles,
                    ctx.source,
                    **({"model_root": model_root} if model_root else {}),
                    checkpoint=subtitle["checkpoint"],
                    device=subtitle["device"],
                    vad_filter=subtitle.get("vad_filter", False),
                    source_language=subtitle.get("source_language", "auto"),
                    task=subtitle.get("task", "auto"),
                    sidecar_srt=subtitle.get("sidecar_srt", False),
                )
            except SubtitleEngineError as exc:
                raise _ExecutionError(exc.reason_code if isinstance(exc.reason_code, str) else "subtitle_generation_failed", "Local subtitle generation failed.", stage="assemble") from exc
            if generated.status != "generated" or not isinstance(generated.srt, str) or not generated.srt.strip():
                raise _ExecutionError("subtitle_generation_failed", "The subtitle engine produced no subtitle cues.", stage="assemble")
            _release_cuda_memory()
            ctx.control.check("assemble", force=True)
            srt = ctx.workdir / "generated.srt"
            srt.write_text(generated.srt, encoding="utf-8", newline="")
            result = mux_generated_english_subtitles(video_path=video, subtitle_path=srt, output_path=destination, overwrite=False)
            summary = {"action": "generate", "generated_subtitle_codec": result.generated_subtitle_codec, "source_subtitle_streams_preserved": result.source_subtitle_streams_preserved}
            if subtitle.get("sidecar_srt"):
                sidecar = self._write_srt(ctx.output.parent, f".{ctx.output.stem}.nirmal-{uuid.uuid4().hex}", generated.srt)
                summary["_sidecar_srt_candidate"] = str(sidecar)
            return summary
        except SubtitleMuxError as exc:
            raise _ExecutionError("subtitle_mux_failed", "The subtitle track could not be muxed.", stage="assemble") from exc

    # -- output verification -------------------------------------------------------

    def _verify_output(
        self,
        ctx: _JobContext,
        candidate: Path,
        source_info: _MediaInfo,
        geometry: tuple[int, int],
        subtitle_result: dict[str, Any] | None,
        smart_splice_details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        stop = ctx.control.stop_requested
        checks: list[dict[str, Any]] = []

        def check(name: str, passed: bool, measured: Any, expected: Any, detail: str | None = None) -> None:
            checks.append({"name": name, "verdict": "pass" if passed else "fail", "measured": measured, "expected": expected, "detail": detail})

        ctx.telemetry.report("output_verify", 0, source_info.frame_count, force=True, extra={"operation": "decode_verify"})
        try:
            output_info = _media_info(
                candidate,
                stop,
                require_cuda_decode=self._turbo_gpu_required(ctx),
            )
        except _ExecutionError as exc:
            check("decodable", False, False, True, exc.code)
            return {"verdict": "fail", "output_path": str(ctx.output), "checks": checks}
        check("decodable", True, True, True)
        check("frame_count", output_info.frame_count == source_info.frame_count, output_info.frame_count, source_info.frame_count)
        source_audio = _audio_packet_digests(source_info.path) if source_info.audio_stream_count else []
        output_audio = _audio_packet_digests(candidate) if source_info.audio_stream_count else []
        is_mp4_to_mkv = candidate.suffix.casefold() == ".mkv" and source_info.path.suffix.casefold() != ".mkv"
        timestamp_tolerance = max(float(source_info.time_base), float(output_info.time_base), 1e-6)
        # Matroska cannot store negative AAC encoder priming timestamps, so FFmpeg shifts
        # every stream forward by the exact negative audio priming delay to preserve A/V sync.
        priming_shift = (
            max((-item[2] for item in source_audio if item[2] is not None and item[2] < 0.0), default=0.0)
            if is_mp4_to_mkv
            else 0.0
        )
        expected_shift = 0.0
        if (
            priming_shift > 0.0
            and source_info.frame_pts
            and output_info.frame_pts
        ):
            observed_shift = float(
                Fraction(output_info.frame_pts[0]) * output_info.time_base
                - Fraction(source_info.frame_pts[0]) * source_info.time_base
            )
            if abs(observed_shift - priming_shift) <= max(timestamp_tolerance, 0.002):
                expected_shift = observed_shift
        if output_info.frame_count == source_info.frame_count:
            timestamp_deltas = [
                abs(
                    float(Fraction(output_pts) * output_info.time_base - Fraction(source_pts) * source_info.time_base)
                    - expected_shift
                )
                for source_pts, output_pts in zip(source_info.frame_pts, output_info.frame_pts)
            ]
            max_timestamp_delta = max(timestamp_deltas, default=0.0)
        else:
            max_timestamp_delta = None
        check(
            "video_timestamps",
            max_timestamp_delta is not None and max_timestamp_delta <= timestamp_tolerance + 1e-9,
            round(max_timestamp_delta, 9) if max_timestamp_delta is not None else None,
            round(timestamp_tolerance, 9),
            "Each output frame must retain its source presentation timestamp within one stream time-base tick.",
        )
        frame_seconds = float(source_info.frame_duration)
        duration_delta = abs(output_info.duration_seconds - source_info.duration_seconds)
        check("duration", duration_delta <= frame_seconds + 1e-6, round(output_info.duration_seconds, 6), round(source_info.duration_seconds, 6), "Must match within one frame.")
        check("geometry", (output_info.width, output_info.height) == geometry, f"{output_info.width}x{output_info.height}", f"{geometry[0]}x{geometry[1]}")
        check("audio_stream_count", output_info.audio_stream_count == source_info.audio_stream_count, output_info.audio_stream_count, source_info.audio_stream_count)
        if source_info.audio_stream_count:
            convert_settings = getattr(ctx, "request", {}).get("convert")
            audio_transcoded = isinstance(convert_settings, dict) and convert_settings.get("audio_mode", "aac_192k") != "copy"
            payload_match = len(source_audio) == len(output_audio) and all(
                left[:2] == right[:2] for left, right in zip(source_audio, output_audio)
            )
            if not audio_transcoded:
                check("audio_bitexact", payload_match, [item[0] for item in output_audio], [item[0] for item in source_audio], "Audio packets must be stream-copied byte for byte.")
            audio_dur_tolerance = max(
                0.05 if audio_transcoded or (is_mp4_to_mkv and payload_match) else 0.0,
                float(source_info.frame_duration) if audio_transcoded else 0.0,
            )
            duration_match = len(source_audio) == len(output_audio) and all(
                left[3] is not None
                and right[3] is not None
                and abs(left[3] - right[3]) <= max(left[4], right[4], audio_dur_tolerance) + 1e-9
                for left, right in zip(source_audio, output_audio)
            )
            check(
                "audio_duration",
                duration_match,
                [round(item[3], 6) if item[3] is not None else None for item in output_audio],
                [round(item[3], 6) if item[3] is not None else None for item in source_audio],
                "Audio packet timelines must retain each stream's measured duration within one timestamp tick or one video frame after transcoding.",
            )
            if source_info.video_start_seconds is not None and source_info.audio_start_seconds is not None and output_info.video_start_seconds is not None and output_info.audio_start_seconds is not None:
                source_offset = source_info.video_start_seconds - source_info.audio_start_seconds
                output_offset = (output_info.video_start_seconds - expected_shift) - output_info.audio_start_seconds
                sync_tolerance = max(frame_seconds, 0.05 if audio_transcoded else 0.0)
                check("av_sync_offset", abs(output_offset - source_offset) <= sync_tolerance + 1e-6, round(output_offset, 6), round(source_offset, 6), "Video/audio start offset must match within one frame.")
        preserve_source = (getattr(ctx, "request", {}).get("output") or {}).get("color_policy") == "preserve_source"
        for key in ("color_primaries", "color_transfer", "color_space", "color_range"):
            expected = source_info.color.get(key)
            measured = output_info.color.get(key)
            defaults = {None, "tv"} if key == "color_range" else {None, "bt709"}
            passed = measured == expected if preserve_source or expected else measured in defaults
            check(key, passed, measured, expected)
        if preserve_source:
            source_depth = _pixel_bit_depth(source_info.pixel_format)
            output_depth = _pixel_bit_depth(output_info.pixel_format)
            check("bit_depth", output_depth >= source_depth, output_depth, f">={source_depth}")
        if subtitle_result is not None:
            expected_subtitles = len(source_info.subtitle_codecs) + (1 if subtitle_result.get("generated_subtitle_codec") else 0)
            check("subtitle_stream_count", len(output_info.subtitle_codecs) == expected_subtitles, len(output_info.subtitle_codecs), expected_subtitles)
        if smart_splice_details and smart_splice_details.get("clean_passthrough_packet_copied"):
            clean_ranges: list[tuple[int, int]] = []
            try:
                for value in smart_splice_details.get("clean_gop_ranges", ()):
                    if isinstance(value, Mapping):
                        start = value.get("start_frame", value.get("start"))
                        end = value.get("end_frame", value.get("end"))
                    else:
                        start, end = value
                    if (
                        isinstance(start, bool)
                        or isinstance(end, bool)
                        or not isinstance(start, int)
                        or not isinstance(end, int)
                        or start < 0
                        or end < start
                    ):
                        raise ValueError("clean GOP range is malformed")
                    clean_ranges.append((start, end))
                if not clean_ranges:
                    raise ValueError("packet-copy details do not include clean GOP ranges")
                source_packets = _clean_gop_packet_digests(source_info.path, source_info, tuple(clean_ranges))
                output_packets = _clean_gop_packet_digests(
                    candidate,
                    output_info,
                    tuple(clean_ranges),
                    time_shift_seconds=expected_shift,
                )
                passed = source_packets == output_packets and all(source_packets)
                check(
                    "clean_gop_packets_preserved",
                    passed,
                    source_packets == output_packets,
                    True,
                    "Every packet payload in each copied clean GOP must remain identical after final muxing.",
                )
            except Exception as exc:  # noqa: BLE001 - malformed details or unreadable packet streams fail closed
                check("clean_gop_packets_preserved", False, type(exc).__name__, True, str(exc))
        verdict = "pass" if all(item["verdict"] == "pass" for item in checks) else "fail"
        ctx.telemetry.report("output_verify", output_info.frame_count, source_info.frame_count, force=True, extra={"operation": "decode_verify"})
        return {
            "verdict": verdict,
            "output_path": str(ctx.output),
            "checks": checks,
            "frame_count": output_info.frame_count,
            "duration_seconds": round(output_info.duration_seconds, 6),
            "width": output_info.width,
            "height": output_info.height,
        }

    # -- shared helpers ------------------------------------------------------------

    @staticmethod
    def _verify_input_identity(source: Path, identity: Any) -> None:
        def changed(code: str, message: str) -> _ExecutionError:
            return _ExecutionError(code, message, remediation="Restore the original source file or resubmit the job.")

        try:
            metadata = source.lstat()
        except OSError as exc:
            raise changed("source_changed", "The source is no longer available.") from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & _REPARSE_FLAG:
            raise changed("source_changed", "The source is no longer a regular local file.")
        for parent in source.parents:
            try:
                parent_metadata = parent.lstat()
            except OSError as exc:
                raise changed("source_changed", "The source path is no longer available.") from exc
            if stat.S_ISLNK(parent_metadata.st_mode) or getattr(parent_metadata, "st_file_attributes", 0) & _REPARSE_FLAG:
                raise changed("source_changed", "The source path contains a reparse point.")
        if not isinstance(identity, dict):
            raise changed("source_identity_missing", "The frozen source identity is unavailable.")
        if metadata.st_size != identity.get("size_bytes") or metadata.st_mtime_ns != identity.get("mtime_ns"):
            raise changed("source_changed", "The source changed after the v2 request was accepted.")

    @staticmethod
    def _write_srt(directory: Path, stem: str, content: str) -> Path:
        descriptor, raw_path = tempfile.mkstemp(prefix=f".{stem}.nirmal-", suffix=".srt", dir=directory)
        path = Path(raw_path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path

    @staticmethod
    def _publish_candidate(candidate: Path, output: Path, *, overwrite: bool) -> None:
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise _ExecutionError("output_candidate_missing", "The verified output candidate is unavailable.", stage="output_verify")
        if overwrite:
            os.replace(candidate, output)
            return
        try:
            os.link(candidate, output)
        except FileExistsError as exc:
            raise _ExecutionError("output_collision", "The requested output path already exists.", stage="output_verify") from exc
        candidate.unlink(missing_ok=True)

    @classmethod
    def _publish_candidate_with_sidecar(
        cls,
        candidate: Path,
        output: Path,
        sidecar_candidate: Path,
        sidecar_output: Path,
        *,
        overwrite: bool,
    ) -> None:
        """Publish an SRT sidecar and verified video as one recoverable operation."""
        backup: Path | None = None
        sidecar_published = False
        if overwrite and sidecar_output.exists():
            backup = sidecar_output.with_name(f".{sidecar_output.name}.nirmal-backup-{uuid.uuid4().hex}")
            os.replace(sidecar_output, backup)
        try:
            cls._publish_candidate(sidecar_candidate, sidecar_output, overwrite=overwrite)
            sidecar_published = True
            cls._publish_candidate(candidate, output, overwrite=overwrite)
        except BaseException:
            if sidecar_published:
                with contextlib.suppress(OSError):
                    sidecar_output.unlink(missing_ok=True)
            if backup is not None and backup.exists():
                with contextlib.suppress(OSError):
                    os.replace(backup, sidecar_output)
            raise
        else:
            if backup is not None:
                with contextlib.suppress(OSError):
                    backup.unlink(missing_ok=True)


__all__ = ["ProductionV2Executor", "V2StageBindings"]
