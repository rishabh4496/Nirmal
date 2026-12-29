"""Focused tests for nirmal.restore (Stage 2 span restoration slice).

No test in this file performs or claims real Kukkiri LTX model inference.
Tests cover deterministic ROI resolution and interpolation, same-shape temporal
crop construction, deterministic feathered masking and compositing, real PyAV
bounded frame-range decoding, window planning and seam weights, strict worker
result validation, CLEAN_PASSTHROUGH / DISABLED skip guarantees, missing-ROI
handling, real unavailable worker/runtime behavior, cancellation/checkpoint
boundaries, and truthful manifest status aggregation.
"""

from __future__ import annotations

import hashlib
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from nirmal.core.models import (
    ManualRoi,
    PolygonShape,
    RectShape,
    SourceMedia,
    SpanKind,
    SpanManifest,
    SpanRecord,
    SpanROI,
    SpanState,
)
from nirmal.engines.ltx_protocol import LtxBounds, LtxWorkerErrorCode, LtxWorkerUnavailableError
from nirmal.engines.ltx_worker import LtxAvailability, LtxRestorationResult, LtxWorkerClient, LtxWorkerConfig
from nirmal.restore import (
    CropRect,
    DecodeRangeError,
    RestoreCheckpoint,
    RestoreConfig,
    RestoreContractError,
    RestoreSpanStatus,
    build_feather_mask,
    composite_crop_into_frame,
    compute_window_crop_rect,
    decode_frame_range,
    effective_roi_for_frame,
    extract_crop_stack,
    iter_frame_range,
    plan_temporal_windows,
    probe_video_stream,
    resolve_span_rois,
    restore_manifest,
    restore_span,
    seam_blend_weights,
    validate_worker_result,
)


def _uid() -> str:
    return str(uuid.uuid4())


def _available_encoder() -> str:
    for encoder in ("libx264", "mpeg4"):
        if encoder in av.codecs_available:
            return encoder
    pytest.skip("no supported PyAV video encoder is available")


def _write_test_video(path: Path, frames_rgb: list[np.ndarray], *, fps: int = 24) -> None:
    encoder = _available_encoder()
    h, w = frames_rgb[0].shape[:2]
    container = av.open(str(path), mode="w")
    stream = container.add_stream(encoder, rate=fps)
    codec = stream.codec_context
    codec.width = w
    codec.height = h
    codec.pix_fmt = "yuv420p"
    if encoder == "libx264":
        codec.options = {"preset": "ultrafast", "crf": "0"}
    try:
        for arr in frames_rgb:
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def _solid_frames(count: int, h: int = 48, w: int = 64) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for i in range(count):
        arr = np.empty((h, w, 3), dtype=np.uint8)
        arr[..., 0] = (i * 23 + 15) % 256
        arr[..., 1] = (i * 17 + 60) % 256
        arr[..., 2] = (i * 31 + 110) % 256
        frames.append(arr)
    return frames


def _make_fake_ltx_weights(root: Path, version: str = "ltx-v1.2") -> Path:
    ver_dir = root / version
    shared = root / "shared" / "ltx-2.5-22b-distilled"
    ver_dir.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)
    for path in (
        shared / "ltx-transformer.safetensors",
        shared / "ltx-vae.safetensors",
        shared / "ltx-prompt.safetensors",
        ver_dir / f"{version}-lora.safetensors",
    ):
        path.write_bytes(b"placeholder-not-weights")
    return root


class _RecordingContractWorker:
    """Contract-level test double matching ``LtxWorkerClient`` surface (no real inference)."""

    def __init__(
        self,
        *,
        availability: LtxAvailability = LtxAvailability(available=True),
        bounds: LtxBounds = LtxBounds(),
        output_fn=None,
        raise_on_restore: Exception | None = None,
    ) -> None:
        self.config = LtxWorkerConfig(enabled=availability.available, bounds=bounds)
        self._availability = availability
        self._output_fn = output_fn
        self._raise_on_restore = raise_on_restore
        self.availability_calls = 0
        self.restore_calls: list[dict[str, Any]] = []

    def check_availability(self, *, adapter_path=None) -> LtxAvailability:
        self.availability_calls += 1
        return self._availability

    def restore(self, crops, **kwargs) -> LtxRestorationResult:
        self.restore_calls.append({"crops": np.array(crops, copy=True), **kwargs})
        if self._raise_on_restore is not None:
            raise self._raise_on_restore
        shape = tuple(kwargs["crops_shape"])
        if self._output_fn is not None:
            out_arr, out_shape, out_dtype, out_order, out_sha = self._output_fn(crops, kwargs, len(self.restore_calls))
            data = out_arr.tobytes() if isinstance(out_arr, np.ndarray) else bytes(out_arr)
            digest = hashlib.sha256(data).hexdigest() if out_sha == "auto" else out_sha
            return LtxRestorationResult(
                request_id=f"req-{len(self.restore_calls)}",
                data=data,
                shape=out_shape,
                dtype=out_dtype,
                color_order=out_order,
                sha256=digest,
                runtime={"harness": True},
            )
        # Distinct sentinel output clearly distinguishable from input frames.
        out = np.full(shape, (220, 40, 200), dtype=np.uint8)
        data = out.tobytes()
        return LtxRestorationResult(
            request_id=f"req-{len(self.restore_calls)}",
            data=data,
            shape=shape,
            dtype="uint8",
            color_order="RGB",
            sha256=hashlib.sha256(data).hexdigest(),
            runtime={"harness": True},
        )


# ---------------------------------------------------------------------------
# ROI resolution, interpolation, same-shape crops
# ---------------------------------------------------------------------------


def test_resolve_span_rois_clamps_and_handles_missing_and_manual_rois() -> None:
    empty_span = SpanRecord(span_id=_uid(), start_frame=0, end_frame=5, kind=SpanKind.MOSAIC_LTX)
    assert resolve_span_rois(empty_span, 64, 48) is None

    oob_span = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=3,
        kind=SpanKind.MOSAIC_LTX,
        rois=[SpanROI(frame=1, x0=100, y0=100, x1=140, y1=140)],
    )
    assert resolve_span_rois(oob_span, 64, 48) is None

    disabled_manual = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=3,
        kind=SpanKind.MOSAIC_LTX,
        manual_rois=[
            ManualRoi(
                roi_id=_uid(),
                start_frame=0,
                end_frame=3,
                forced_kind="mosaic_ltx",
                enabled=False,
                shape=RectShape(kind="rect", rect=(4, 4, 20, 20)),
            )
        ],
    )
    assert resolve_span_rois(disabled_manual, 64, 48) is None

    mixed_span = SpanRecord(
        span_id=_uid(),
        start_frame=2,
        end_frame=6,
        kind=SpanKind.MOSAIC_LTX,
        rois=[SpanROI(frame=2, x0=50, y0=30, x1=90, y1=70)],
        manual_rois=[
            ManualRoi(
                roi_id=_uid(),
                start_frame=4,
                end_frame=5,
                forced_kind="mosaic_ltx",
                enabled=True,
                shape=PolygonShape(kind="polygon", points=[(10, 10), (20, 10), (15, 22)]),
            )
        ],
    )
    resolved = resolve_span_rois(mixed_span, 64, 48)
    assert resolved is not None
    assert resolved.anchor_frames == (2, 4, 5)
    assert resolved.boxes_by_frame[2] == (CropRect(50, 30, 64, 48),)
    assert len(resolved.polygons_by_frame[4]) == 1
    assert len(resolved.polygons_by_frame[5]) == 1


def test_effective_roi_interpolation_and_same_shape_crop_rect_are_deterministic() -> None:
    span = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=4,
        kind=SpanKind.MOSAIC_LTX,
        rois=[
            SpanROI(frame=0, x0=10, y0=10, x1=20, y1=20),
            SpanROI(frame=4, x0=20, y0=14, x1=30, y1=24),
        ],
    )
    resolved = resolve_span_rois(span, 64, 48)
    assert resolved is not None
    mid_boxes, mid_polys = effective_roi_for_frame(resolved, 2, 64, 48)
    assert mid_polys == ()
    assert mid_boxes == (CropRect(15, 12, 25, 22),)

    per_frame = [effective_roi_for_frame(resolved, i, 64, 48) for i in range(5)]
    rect_a = compute_window_crop_rect(per_frame, 64, 48, margin_px=4, align_multiple=8)
    rect_b = compute_window_crop_rect(per_frame, 64, 48, margin_px=4, align_multiple=8)
    assert rect_a == rect_b
    # Union is (10,10,30,24), +4 margin -> (6,6,34,28) -> width 28->32, height 22->24.
    assert rect_a.width % 8 == 0
    assert rect_a.height % 8 == 0
    assert rect_a.x0 <= 6 and rect_a.x1 >= 34
    assert rect_a.y0 <= 6 and rect_a.y1 >= 28

    frames = _solid_frames(5, h=48, w=64)
    stack = extract_crop_stack(frames, rect_a)
    assert stack.shape == (5, rect_a.height, rect_a.width, 3)
    assert stack.dtype == np.uint8
    assert stack.flags.c_contiguous

    # Reject mismatched frame dimensions and out-of-bounds crop rect.
    bad_frames = list(frames)
    bad_frames[2] = np.zeros((32, 64, 3), dtype=np.uint8)
    with pytest.raises(RestoreContractError):
        extract_crop_stack(bad_frames, rect_a)
    with pytest.raises(RestoreContractError):
        extract_crop_stack(frames, CropRect(50, 0, 70, 20))


# ---------------------------------------------------------------------------
# Deterministic feathered mask & compositing
# ---------------------------------------------------------------------------


def test_feather_mask_and_composite_preserve_outside_pixels_bit_for_bit() -> None:
    crop_rect = CropRect(10, 8, 50, 40)
    roi = CropRect(20, 16, 40, 32)
    mask1 = build_feather_mask(crop_rect, [roi], frame_width=64, frame_height=48, feather_px=6)
    mask2 = build_feather_mask(crop_rect, [roi], frame_width=64, frame_height=48, feather_px=6)
    assert mask1.shape == (32, 40, 1)
    assert mask1.dtype == np.float32
    assert np.array_equal(mask1, mask2)

    # Interior ROI is strictly 1.0 (margin 10x8 >= feather 6).
    assert np.all(mask1[8:24, 10:30, 0] == 1.0)
    # Pixels at crop border (distance >= 8 > feather 6) are strictly 0.0.
    assert np.all(mask1[0, :, 0] == 0.0)
    assert np.all(mask1[-1, :, 0] == 0.0)
    assert np.all(mask1[:, 0, 0] == 0.0)
    assert np.all(mask1[:, -1, 0] == 0.0)
    # Smooth intermediate values exist in the feather band.
    band = mask1[..., 0]
    assert np.any((band > 0.0) & (band < 1.0))

    orig = np.full((48, 64, 3), (10, 20, 30), dtype=np.uint8)
    orig_snapshot = orig.copy()
    restored = np.full((32, 40, 3), (200, 180, 160), dtype=np.uint8)
    comp = composite_crop_into_frame(orig, restored, crop_rect, mask1)

    assert np.array_equal(orig, orig_snapshot)  # Never mutates input.
    # Outside crop_rect is strictly bit-for-bit identical.
    assert np.array_equal(comp[:8, :, :], orig[:8, :, :])
    assert np.array_equal(comp[40:, :, :], orig[40:, :, :])
    assert np.array_equal(comp[:, :10, :], orig[:, :10, :])
    assert np.array_equal(comp[:, 50:, :], orig[:, 50:, :])
    # Inside ROI core is strictly restored pixels.
    assert np.all(comp[16:32, 20:40, :] == np.array([200, 180, 160], dtype=np.uint8))
    # Border of crop_rect where alpha == 0.0 is strictly original pixels.
    assert np.all(comp[8, 10:50, :] == np.array([10, 20, 30], dtype=np.uint8))

    # Validation checks.
    with pytest.raises(RestoreContractError):
        composite_crop_into_frame(orig, restored[:-1, :, :], crop_rect, mask1)
    bad_mask = mask1.copy()
    bad_mask[0, 0, 0] = float("nan")
    with pytest.raises(RestoreContractError):
        composite_crop_into_frame(orig, restored, crop_rect, bad_mask)
    bad_mask2 = mask1.copy()
    bad_mask2[0, 0, 0] = 1.5
    with pytest.raises(RestoreContractError):
        composite_crop_into_frame(orig, restored, crop_rect, bad_mask2)


def test_feather_mask_binary_and_polygon_and_interior_border_taper() -> None:
    crop_rect = CropRect(10, 10, 40, 40)
    poly = PolygonShape(kind="polygon", points=[(18, 18), (32, 18), (25, 32)])
    binary = build_feather_mask(crop_rect, [], frame_width=64, frame_height=64, feather_px=0, polygons=[poly])
    assert set(np.unique(binary)) == {0.0, 1.0}
    assert binary[15, 15, 0] == 1.0  # (25, 25) inside triangle
    assert binary[0, 0, 0] == 0.0

    feathered = build_feather_mask(crop_rect, [], frame_width=64, frame_height=64, feather_px=4, polygons=[poly])
    assert np.any((feathered > 0.0) & (feathered < 1.0))
    assert np.all(feathered[0, :, 0] == 0.0)

    # Interior taper guarantees crop border hits 0.0 even when margin == 0.
    tight_roi = CropRect(10, 10, 40, 40)
    tight = build_feather_mask(crop_rect, [tight_roi], frame_width=64, frame_height=64, feather_px=5)
    assert np.all(tight[0, :, 0] == 0.0)
    assert np.all(tight[-1, :, 0] == 0.0)
    assert np.all(tight[:, 0, 0] == 0.0)
    assert np.all(tight[:, -1, 0] == 0.0)
    assert tight[15, 15, 0] == 1.0


# ---------------------------------------------------------------------------
# Bounded PyAV frame-range decode
# ---------------------------------------------------------------------------


def test_pyav_bounded_decode_range_and_errors(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    frames = _solid_frames(12, h=32, w=48)
    _write_test_video(video_path, frames, fps=24)

    info = probe_video_stream(video_path)
    assert info.width == 48
    assert info.height == 32

    decoded = list(iter_frame_range(video_path, 3, 6, expected_width=48, expected_height=32))
    assert [idx for idx, _ in decoded] == [3, 4, 5, 6]
    for idx, arr in decoded:
        assert arr.shape == (32, 48, 3)
        assert arr.dtype == np.uint8
        # Lossless/near-lossless color sanity check.
        assert np.abs(arr.mean(axis=(0, 1)) - frames[idx].mean(axis=(0, 1))).max() < 6.0

    eager = decode_frame_range(video_path, 1, 2, max_frames=4)
    assert len(eager) == 2

    with pytest.raises(DecodeRangeError):
        decode_frame_range(video_path, 0, 5, max_frames=4)
    with pytest.raises(DecodeRangeError):
        list(iter_frame_range(video_path, 8, 15))
    with pytest.raises(DecodeRangeError):
        list(iter_frame_range(video_path, 0, 1, expected_width=64, expected_height=32))

    # Cancellation stops at frame boundary.
    seen = 0

    def cancel_after_two() -> bool:
        nonlocal seen
        seen += 1
        return seen > 2

    with pytest.raises(Exception) as exc_info:
        list(iter_frame_range(video_path, 0, 10, cancel_check=cancel_after_two))
    assert "cancelled" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# Temporal windows, seam weights, and worker result validation
# ---------------------------------------------------------------------------


def test_window_planning_and_seam_weights_sum_to_one() -> None:
    windows = plan_temporal_windows(10, 29, window_frames=12, seam_overlap_frames=4)
    assert [(w.start_frame, w.end_frame, w.has_parent, w.has_child) for w in windows] == [
        (10, 21, False, True),
        (18, 29, True, False),
    ]
    total: dict[int, float] = {}
    for w in windows:
        for fi, wt in seam_blend_weights(w, seam_overlap_frames=4).items():
            total[fi] = total.get(fi, 0.0) + wt
    assert set(total) == set(range(10, 30))
    for wt in total.values():
        assert wt == pytest.approx(1.0, abs=1e-12)


def test_validate_worker_result_checks_shape_dtype_order_and_hash() -> None:
    arr = np.full((2, 4, 6, 3), 77, dtype=np.uint8)
    raw = arr.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    good = LtxRestorationResult(
        request_id="r1",
        data=raw,
        shape=(2, 4, 6, 3),
        dtype="uint8",
        color_order="RGB",
        sha256=digest,
    )
    out = validate_worker_result(good, expected_shape=(2, 4, 6, 3), expected_color_order="RGB")
    assert np.array_equal(out, arr)

    with pytest.raises(RestoreContractError, match="shape"):
        validate_worker_result(good, expected_shape=(2, 6, 4, 3))
    with pytest.raises(RestoreContractError, match="color_order"):
        validate_worker_result(good, expected_shape=(2, 4, 6, 3), expected_color_order="BGR")
    with pytest.raises(RestoreContractError, match="dtype"):
        bad_dtype = LtxRestorationResult(
            request_id="r2", data=raw, shape=(2, 4, 6, 3), dtype="float32", color_order="RGB", sha256=digest
        )
        validate_worker_result(bad_dtype, expected_shape=(2, 4, 6, 3))
    with pytest.raises(RestoreContractError, match="sha256"):
        bad_sha = LtxRestorationResult(
            request_id="r3", data=raw, shape=(2, 4, 6, 3), dtype="uint8", color_order="RGB", sha256="0" * 64
        )
        validate_worker_result(bad_sha, expected_shape=(2, 4, 6, 3))


# ---------------------------------------------------------------------------
# Stage behavior: clean skip, missing ROI, unavailable worker/runtime
# ---------------------------------------------------------------------------


def test_clean_passthrough_and_disabled_spans_receive_zero_inference(tmp_path: Path) -> None:
    video_path = tmp_path / "does_not_even_need_to_exist.mp4"
    worker = _RecordingContractWorker()
    checkpoints: list[RestoreCheckpoint] = []

    clean_span = SpanRecord(span_id=_uid(), start_frame=0, end_frame=10, kind=SpanKind.CLEAN_PASSTHROUGH)
    disabled_span = SpanRecord(
        span_id=_uid(),
        start_frame=11,
        end_frame=15,
        kind=SpanKind.MOSAIC_LTX,
        state=SpanState.DISABLED,
        rois=[SpanROI(frame=12, x0=4, y0=4, x1=20, y1=20)],
    )
    res_clean = restore_span(
        job_id=_uid(),
        span=clean_span,
        source_path=video_path,
        worker=worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        checkpoint_callback=checkpoints.append,
    )
    res_disabled = restore_span(
        job_id=_uid(),
        span=disabled_span,
        source_path=video_path,
        worker=worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        checkpoint_callback=checkpoints.append,
    )
    assert res_clean.status is RestoreSpanStatus.SKIPPED_CLEAN
    assert res_clean.ok is True
    assert res_clean.inference_calls == 0
    assert res_clean.frames_processed == 0
    assert res_disabled.status is RestoreSpanStatus.SKIPPED_DISABLED
    assert res_disabled.ok is True
    assert res_disabled.inference_calls == 0
    assert worker.availability_calls == 0
    assert len(worker.restore_calls) == 0
    assert [cp.phase for cp in checkpoints] == ["span_skipped", "span_skipped"]


def test_missing_roi_and_unavailable_worker_never_use_input_as_output(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    _write_test_video(video_path, _solid_frames(6, h=48, w=64))
    emitted: list[tuple[int, np.ndarray]] = []

    no_roi_span = SpanRecord(span_id=_uid(), start_frame=0, end_frame=5, kind=SpanKind.MOSAIC_LTX)
    worker = _RecordingContractWorker()
    res_missing = restore_span(
        job_id=_uid(),
        span=no_roi_span,
        source_path=video_path,
        worker=worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        frame_sink=lambda fi, arr: emitted.append((fi, arr)),
    )
    assert res_missing.status is RestoreSpanStatus.MISSING_ROI
    assert res_missing.ok is False
    assert res_missing.inference_calls == 0
    assert res_missing.error_code == "missing_roi"
    assert emitted == []
    assert len(worker.restore_calls) == 0

    valid_span = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=5,
        kind=SpanKind.MOSAIC_LTX,
        rois=[SpanROI(frame=2, x0=10, y0=10, x1=30, y1=30)],
    )
    disabled_client = LtxWorkerClient(LtxWorkerConfig(enabled=False))
    res_unavail = restore_span(
        job_id=_uid(),
        span=valid_span,
        source_path=video_path,
        worker=disabled_client,
        frame_width=64,
        frame_height=48,
        frame_sink=lambda fi, arr: emitted.append((fi, arr)),
    )
    assert res_unavail.status is RestoreSpanStatus.UNAVAILABLE
    assert res_unavail.ok is False
    assert res_unavail.inference_calls == 0
    assert res_unavail.frames_processed == 0
    assert res_unavail.error_code == LtxWorkerErrorCode.DISABLED.value
    assert emitted == []


def test_real_ltx_subprocess_entry_reports_unavailable_without_kukkiri(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    _write_test_video(video_path, _solid_frames(4, h=32, w=32))
    weights_root = _make_fake_ltx_weights(tmp_path / "weights")
    cache_root = tmp_path / "cache"
    temp_root = tmp_path / "temp"

    client = LtxWorkerClient(
        LtxWorkerConfig(
            enabled=True,
            python_executable=sys.executable,
            weights_root=weights_root,
            cache_root=cache_root,
            temp_root=temp_root,
            forbidden_write_roots=(),
        )
    )
    span = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=3,
        kind=SpanKind.MOSAIC_LTX,
        rois=[SpanROI(frame=1, x0=8, y0=8, x1=24, y1=24)],
    )
    emitted: list[tuple[int, np.ndarray]] = []
    res = restore_span(
        job_id=_uid(),
        span=span,
        source_path=video_path,
        worker=client,
        frame_width=32,
        frame_height=32,
        config=RestoreConfig(window_frames=4, seam_overlap_frames=0, crop_margin_px=4, feather_px=2),
        frame_sink=lambda fi, arr: emitted.append((fi, arr)),
    )
    assert res.status is RestoreSpanStatus.UNAVAILABLE
    assert res.ok is False
    assert res.error_code == LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value
    assert res.frames_processed == 0
    assert emitted == []


# ---------------------------------------------------------------------------
# Multi-window orchestration, lead handoff, cancellation, failure aggregation
# ---------------------------------------------------------------------------


def test_multi_window_restore_composites_only_worker_output_and_emits_checkpoints(tmp_path: Path) -> None:
    video_path = tmp_path / "multi.mp4"
    source_frames = _solid_frames(10, h=48, w=64)
    _write_test_video(video_path, source_frames)

    span = SpanRecord(
        span_id=_uid(),
        start_frame=2,
        end_frame=9,
        kind=SpanKind.MOSAIC_LTX,
        rois=[
            SpanROI(frame=2, x0=16, y0=12, x1=32, y1=28),
            SpanROI(frame=9, x0=20, y0=14, x1=36, y1=30),
        ],
    )
    worker = _RecordingContractWorker()
    emitted: dict[int, np.ndarray] = {}
    checkpoints: list[RestoreCheckpoint] = []

    res = restore_span(
        job_id=_uid(),
        span=span,
        source_path=video_path,
        worker=worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        config=RestoreConfig(
            window_frames=6,
            seam_overlap_frames=2,
            lead_frames=2,
            crop_margin_px=6,
            feather_px=4,
        ),
        frame_sink=lambda fi, arr: emitted.__setitem__(fi, arr),
        checkpoint_callback=checkpoints.append,
    )
    assert res.status is RestoreSpanStatus.RESTORED
    assert res.ok is True
    # Windows: [2..7] and [6..9]
    assert res.inference_calls == 2
    assert res.windows_completed == 2
    assert res.window_count == 2
    assert res.frames_processed == 8
    assert sorted(emitted) == list(range(2, 10))

    # First window has no lead; second window carries 2 actual restored lead frames matching crops shape.
    assert worker.restore_calls[0]["lead"] is None
    lead = worker.restore_calls[1]["lead"]
    assert lead is not None
    assert lead.shape == (2, *worker.restore_calls[1]["crops_shape"][1:])

    # Pixels strictly inside the ROI must reflect ONLY the worker sentinel color (220, 40, 200).
    for fi in range(2, 10):
        center_px = emitted[fi][21, 25]
        assert tuple(int(v) for v in center_px) == (220, 40, 200)
        # Corner pixel outside crop_rect is preserved untouched from source frame.
        assert tuple(int(v) for v in emitted[fi][0, 0]) != (220, 40, 200)

    phases = [cp.phase for cp in checkpoints]
    assert phases.count("window_completed") == 2
    assert phases.count("frame_composited") == 8
    assert phases[-1] == "span_completed"


def test_shape_mismatch_and_cancellation_fail_truthfully(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    _write_test_video(video_path, _solid_frames(6, h=48, w=64))
    span = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=5,
        kind=SpanKind.MOSAIC_LTX,
        rois=[SpanROI(frame=0, x0=10, y0=10, x1=30, y1=30)],
    )

    bad_worker = _RecordingContractWorker(
        output_fn=lambda crops, kwargs, idx: (
            np.zeros((1, 4, 4, 3), dtype=np.uint8),
            (1, 4, 4, 3),
            "uint8",
            "RGB",
            "auto",
        )
    )
    emitted: list[int] = []
    res_bad = restore_span(
        job_id=_uid(),
        span=span,
        source_path=video_path,
        worker=bad_worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        config=RestoreConfig(window_frames=6, seam_overlap_frames=0, crop_margin_px=4, feather_px=2),
        frame_sink=lambda fi, _arr: emitted.append(fi),
    )
    assert res_bad.status is RestoreSpanStatus.FAILED
    assert res_bad.ok is False
    assert res_bad.error_code == "restore_contract_error"
    assert res_bad.frames_processed == 0
    assert emitted == []

    cancel_event = threading.Event()
    cancel_event.set()
    ok_worker = _RecordingContractWorker()
    res_cancel = restore_span(
        job_id=_uid(),
        span=span,
        source_path=video_path,
        worker=ok_worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        cancel_event=cancel_event,
    )
    assert res_cancel.status is RestoreSpanStatus.CANCELLED
    assert res_cancel.ok is False
    assert res_cancel.inference_calls == 0

    # Cancel during compositing after window inference returns CANCELLED (never RESTORED).
    checks = {"n": 0}

    def cancel_mid_composite() -> bool:
        checks["n"] += 1
        return checks["n"] > 12

    res_mid_cancel = restore_span(
        job_id=_uid(),
        span=span,
        source_path=video_path,
        worker=ok_worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        config=RestoreConfig(window_frames=6, seam_overlap_frames=0, crop_margin_px=4, feather_px=2),
        cancel_check=cancel_mid_composite,
    )
    assert res_mid_cancel.status is RestoreSpanStatus.CANCELLED
    assert res_mid_cancel.frames_processed < 6


def test_restore_manifest_truthful_status_aggregation(tmp_path: Path) -> None:
    video_path = tmp_path / "manifest.mp4"
    _write_test_video(video_path, _solid_frames(8, h=48, w=64))
    job_id = _uid()
    source = SourceMedia(
        path=str(video_path),
        sha256="a" * 64,
        width=64,
        height=48,
        fps_num=24,
        fps_den=1,
        time_base_num=1,
        time_base_den=24,
    )
    clean = SpanRecord(span_id=_uid(), start_frame=0, end_frame=2, kind=SpanKind.CLEAN_PASSTHROUGH)
    mosaic_ok = SpanRecord(
        span_id=_uid(),
        start_frame=3,
        end_frame=5,
        kind=SpanKind.MOSAIC_LTX,
        rois=[SpanROI(frame=4, x0=12, y0=12, x1=28, y1=28)],
    )
    mosaic_missing_roi = SpanRecord(
        span_id=_uid(),
        start_frame=6,
        end_frame=7,
        kind=SpanKind.PRIOR_DEMOSAIC_RESCUE,
    )
    manifest = SpanManifest(job_id=job_id, source=source, spans=[clean, mosaic_ok, mosaic_missing_roi])

    # Partial: clean skipped, mosaic restored, rescue missing ROI.
    res_partial = restore_manifest(
        manifest=manifest,
        source_path=video_path,
        worker=_RecordingContractWorker(),  # type: ignore[arg-type]
        config=RestoreConfig(window_frames=4, seam_overlap_frames=0, crop_margin_px=4, feather_px=2),
    )
    assert res_partial.status == "partial"
    assert res_partial.total_inference_calls == 1
    assert [r.status for r in res_partial.span_results] == [
        RestoreSpanStatus.SKIPPED_CLEAN,
        RestoreSpanStatus.RESTORED,
        RestoreSpanStatus.MISSING_ROI,
    ]

    # Unavailable: clean skipped, positive span reports unavailable.
    unavail_manifest = SpanManifest(job_id=job_id, source=source, spans=[clean, mosaic_ok])
    res_unavail = restore_manifest(
        manifest=unavail_manifest,
        source_path=video_path,
        worker=LtxWorkerClient(LtxWorkerConfig(enabled=False)),
    )
    assert res_unavail.status == "unavailable"
    assert res_unavail.total_inference_calls == 0

    # Completed: clean skipped, mosaic restored.
    res_ok = restore_manifest(
        manifest=unavail_manifest,
        source_path=video_path,
        worker=_RecordingContractWorker(),  # type: ignore[arg-type]
        config=RestoreConfig(window_frames=4, seam_overlap_frames=0, crop_margin_px=4, feather_px=2),
    )
    assert res_ok.status == "completed"
    assert res_ok.total_inference_calls == 1

    # Worker unavailable error raised mid-restore stays truthful.
    res_mid_unavail = restore_manifest(
        manifest=unavail_manifest,
        source_path=video_path,
        worker=_RecordingContractWorker(
            raise_on_restore=LtxWorkerUnavailableError("weights disappeared", code=LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE)
        ),  # type: ignore[arg-type]
        config=RestoreConfig(window_frames=4, seam_overlap_frames=0, crop_margin_px=4, feather_px=2),
    )
    assert res_mid_unavail.status == "unavailable"
    assert res_mid_unavail.error_code == LtxWorkerErrorCode.WEIGHTS_UNAVAILABLE.value
