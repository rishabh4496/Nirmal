"""Comprehensive tests for Stage-1 scanner calibration, 3 coverage modes, and ROI feather blending.

Uses pure NumPy synthetic fixtures so all core assertions run even without
optional SciPy, PyAV, or CUDA model weights. PyTorch tensor blending tests run
automatically when ``torch`` is installed.
"""

from __future__ import annotations

import math
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nirmal.core.models import (
    PolygonShape,
    RectShape,
    SpanKind,
    SpanRecord,
    SpanROI,
)
from nirmal.restore.roi import (
    DEFAULT_MODEL_STRIDE,
    DEFAULT_ROI_PAD_PX,
    build_2d_raised_cosine_window,
    build_feather_mask,
    composite_crop_into_frame,
    compute_window_crop_rect,
    pad_and_snap_crop_rect,
)
from nirmal.restore.types import CropRect, RestoreContractError
from nirmal.scanner.frequency import (
    SensitivityPreset,
    assess_frame_blur,
    assess_prior_demosaic,
    classify_blur_artifact,
    get_sensitivity_calibration,
    normalize_sensitivity,
)
from nirmal.scanner.grouping import (
    apply_span_toggles,
    brush_stroke_to_box,
    build_full_frame_spans,
    group_positive_spans,
    manual_brush_strokes_to_spans,
    propagate_brush_bbox,
    propagate_brush_optical_flow,
    rasterize_brush_strokes_mask,
    validate_coverage_mode,
)
from nirmal.scanner.multi_pattern import (
    MultiPatternScanner,
    YuNetFaceRouter,
    detect_localized_blur,
    detect_mosaic_blocks,
)
from nirmal.scanner.scan import scan_video
from nirmal.scanner.types import Box, Detection, FrameStamp, MediaProbe, MediaStream


# ---------------------------------------------------------------------------
# Pure-NumPy synthetic media helpers
# ---------------------------------------------------------------------------


def _box_blur_rgb(image: np.ndarray, kernel_h: int, kernel_w: int, passes: int = 2) -> np.ndarray:
    """Separable pure-NumPy box blur (repeated passes approximate Gaussian/defocus)."""

    out = image.astype(np.float32)
    for _ in range(passes):
        if kernel_w > 1:
            pad_l = kernel_w // 2
            pad_r = kernel_w - 1 - pad_l
            padded = np.pad(out, ((0, 0), (pad_l, pad_r), (0, 0)), mode="edge")
            cs = np.pad(np.cumsum(padded, axis=1), ((0, 0), (1, 0), (0, 0)))
            out = (cs[:, kernel_w:, :] - cs[:, :-kernel_w, :]) / float(kernel_w)
        if kernel_h > 1:
            pad_t = kernel_h // 2
            pad_b = kernel_h - 1 - pad_t
            padded = np.pad(out, ((pad_t, pad_b), (0, 0), (0, 0)), mode="edge")
            cs = np.pad(np.cumsum(padded, axis=0), ((1, 0), (0, 0), (0, 0)))
            out = (cs[kernel_h:, :, :] - cs[:-kernel_h, :, :]) / float(kernel_h)
    return np.clip(out, 0, 255).astype(np.uint8)


def _sharp_texture(height: int = 256, width: int = 320, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width]
    fine = rng.normal(0.0, 26.0, (height, width, 1))
    coarse = np.stack(
        [
            48.0 * np.sin(xx / 19.0 + 0.2) + 42.0 * np.cos(yy / 15.0 + 0.4),
            44.0 * np.sin(xx / 17.0 + 1.1) + 40.0 * np.cos(yy / 21.0 + 0.9),
            46.0 * np.sin(xx / 23.0 + 2.0) + 38.0 * np.cos(yy / 13.0 + 1.7),
        ],
        axis=-1,
    )
    return np.clip(128.0 + fine + coarse, 0, 255).astype(np.uint8)


def _pixelate_region(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    block_w: int,
    block_h: int,
) -> np.ndarray:
    out = image.copy()
    x0, y0, x1, y1 = box
    crop = out[y0:y1, x0:x1].astype(np.float32)
    h, w = crop.shape[:2]
    for by in range(0, h, block_h):
        for bx in range(0, w, block_w):
            ey = min(h, by + block_h)
            ex = min(w, bx + block_w)
            crop[by:ey, bx:ex] = crop[by:ey, bx:ex].mean(axis=(0, 1))
    out[y0:y1, x0:x1] = np.clip(crop, 0, 255).astype(np.uint8)
    return out


def _overlap(box: Box, target: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = target
    inter = max(0.0, min(box.x1, x1) - max(box.x0, x0)) * max(0.0, min(box.y1, y1) - max(box.y0, y0))
    return inter / max(1.0, min(box.area, float((x1 - x0) * (y1 - y0))))


def _synthetic_probe(tmp_path: Path, frame_count: int = 20, width: int = 320, height: int = 240) -> MediaProbe:
    dummy = tmp_path / "dummy.mp4"
    dummy.write_bytes(b"synthetic-media-placeholder")
    stream = MediaStream(
        index=0,
        codec_type="video",
        codec_name="h264",
        time_base=Fraction(1, 24),
        width=width,
        height=height,
        pixel_format="yuv420p",
        average_frame_rate=Fraction(24, 1),
        nominal_frame_rate=Fraction(24, 1),
        frame_count=frame_count,
    )
    stamps = tuple(FrameStamp(i, i, Fraction(1, 24), 1, i == 0) for i in range(frame_count))
    return MediaProbe(
        path=str(dummy.resolve()),
        format_name="mp4",
        duration=Fraction(frame_count, 24),
        streams=(stream,),
        video_stream_index=0,
        frame_rate=Fraction(24, 1),
        frame_count=frame_count,
        frame_stamps=stamps,
        timeline_source="pyav",
        variable_frame_rate=False,
        timestamp_discontinuity=False,
        fallback_reasons=(),
    )


# ---------------------------------------------------------------------------
# 1. Stage-1 Scanner Sensitivity Presets & Artifact Classification
# ---------------------------------------------------------------------------


def test_sensitivity_presets_and_aliases_are_backward_compatible() -> None:
    assert normalize_sensitivity("low") == "low"
    assert normalize_sensitivity("balanced") == "balanced"
    assert normalize_sensitivity("normal") == "balanced"
    assert normalize_sensitivity("aggressive") == "aggressive"
    assert normalize_sensitivity("high") == "aggressive"
    assert normalize_sensitivity(SensitivityPreset.NORMAL) == "balanced"
    assert normalize_sensitivity(SensitivityPreset.HIGH) == "aggressive"
    assert normalize_sensitivity(SensitivityPreset.LOW) == "low"

    low = get_sensitivity_calibration("low")
    bal = get_sensitivity_calibration("balanced")
    agg = get_sensitivity_calibration("aggressive")

    # Legacy exact limits preserved for normal/balanced and high/aggressive.
    assert bal.laplacian_ratio_limit == pytest.approx(0.35)
    assert bal.high_frequency_ratio_limit == pytest.approx(0.45)
    assert agg.laplacian_ratio_limit == pytest.approx(0.55)
    assert agg.high_frequency_ratio_limit == pytest.approx(0.65)

    # Monotonic sensitivity ordering across presets.
    assert low.mosaic_ratio_threshold > bal.mosaic_ratio_threshold > agg.mosaic_ratio_threshold
    assert low.mosaic_edge_threshold > bal.mosaic_edge_threshold > agg.mosaic_edge_threshold
    assert low.laplacian_ratio_limit < bal.laplacian_ratio_limit < agg.laplacian_ratio_limit

    with pytest.raises(ValueError, match="sensitivity"):
        normalize_sensitivity("extreme")


@pytest.mark.parametrize("block_size", [4, 6, 8])
def test_detect_fine_mosaic_blocks_down_to_4px(block_size: int) -> None:
    base = _sharp_texture(256, 320, seed=10 + block_size)
    target = (96, 72, 96 + block_size * 12, 72 + block_size * 10)
    image = _pixelate_region(base, target, block_size, block_size)

    # Verify balanced & aggressive both catch fine blocks with explicit classification.
    for preset in ("balanced", "aggressive"):
        candidates = detect_mosaic_blocks(image, min_block=4, max_block=32, sensitivity=preset)
        assert candidates, f"missed {block_size}px fine mosaic under preset={preset}"
        best = max(candidates, key=lambda c: _overlap(c.box, target))
        assert _overlap(best.box, target) >= 0.60
        assert 0.0 < best.confidence <= 1.0
        assert best.artifact_type == "mosaic_fine"
        assert abs(best.block_w - block_size) <= 1 or abs(best.block_h - block_size) <= 1


def test_detect_coarse_mosaic_classified_separately() -> None:
    base = _sharp_texture(256, 320, seed=77)
    target = (80, 64, 240, 192)
    image = _pixelate_region(base, target, 16, 16)

    candidates = detect_mosaic_blocks(image, sensitivity="balanced")
    assert candidates
    best = max(candidates, key=lambda c: _overlap(c.box, target))
    assert _overlap(best.box, target) >= 0.70
    assert best.artifact_type == "mosaic_coarse"


def test_sharp_natural_texture_avoids_false_positives_across_presets() -> None:
    sharp = _sharp_texture(256, 320, seed=99)
    for preset in ("low", "balanced", "aggressive"):
        assert detect_mosaic_blocks(sharp, sensitivity=preset) == []
        assert detect_localized_blur(sharp, sensitivity=preset) == []
        frame_blur = assess_frame_blur(sharp, sensitivity=preset)
        assert frame_blur.is_blurred is False
        assert frame_blur.artifact_type == "sharp"


def test_localized_defocus_and_motion_blur_detection_and_classification() -> None:
    base = _sharp_texture(256, 320, seed=123)
    target = (96, 64, 224, 192)
    x0, y0, x1, y1 = target

    # Isotropic defocus blur patch.
    defocus = base.copy()
    defocus[y0:y1, x0:x1] = _box_blur_rgb(base[y0:y1, x0:x1], 11, 11, passes=3)
    defocus_cands = detect_localized_blur(defocus, sensitivity="balanced")
    assert defocus_cands
    best_def = max(defocus_cands, key=lambda c: _overlap(c.box, target))
    assert _overlap(best_def.box, target) >= 0.65
    assert best_def.artifact_type == "defocus_blur"
    assert 0.0 < best_def.confidence <= 1.0

    # Directional horizontal motion blur patch (vertical edges blurred out, horizontal remain).
    motion = base.copy()
    motion[y0:y1, x0:x1] = _box_blur_rgb(base[y0:y1, x0:x1], 1, 19, passes=2)
    motion_cands = detect_localized_blur(motion, sensitivity="aggressive")
    assert motion_cands
    best_mot = max(motion_cands, key=lambda c: _overlap(c.box, target))
    assert _overlap(best_mot.box, target) >= 0.55
    assert best_mot.artifact_type == "motion_blur"
    assert best_mot.motion_angle_deg is not None
    assert best_mot.directional_coherence > 0.25

    # Full-frame blur classifier differentiates defocus vs motion blur.
    full_defocus = _box_blur_rgb(base, 13, 13, passes=3)
    full_motion = _box_blur_rgb(base, 1, 21, passes=2)
    res_def = assess_frame_blur(full_defocus, sensitivity="balanced")
    res_mot = assess_frame_blur(full_motion, sensitivity="balanced")
    assert res_def.is_blurred is True and res_def.artifact_type == "defocus_blur"
    assert res_mot.is_blurred is True and res_mot.artifact_type == "motion_blur"
    assert res_mot.confidence > 0.2


def test_assess_prior_demosaic_supports_low_balanced_aggressive_presets() -> None:
    base = _sharp_texture(256, 256, seed=303)
    roi = Box(80, 80, 176, 176)
    mild = base.copy()
    mild[80:176, 80:176] = _box_blur_rgb(base[80:176, 80:176], 5, 5, passes=1)

    ev_low = assess_prior_demosaic(mild, roi, sensitivity="low")
    ev_bal = assess_prior_demosaic(mild, roi, sensitivity="balanced")
    ev_agg = assess_prior_demosaic(mild, roi, sensitivity="aggressive")

    # Stronger blur must always yield higher confidence under aggressive >= balanced >= low.
    strong = base.copy()
    strong[80:176, 80:176] = _box_blur_rgb(base[80:176, 80:176], 15, 15, passes=3)
    s_low = assess_prior_demosaic(strong, roi, sensitivity="low")
    s_bal = assess_prior_demosaic(strong, roi, sensitivity="balanced")
    s_agg = assess_prior_demosaic(strong, roi, sensitivity="aggressive")
    assert s_low is not None and s_bal is not None and s_agg is not None
    assert s_agg.confidence >= s_bal.confidence >= s_low.confidence
    assert s_bal.sensitivity_preset == "balanced"
    assert s_agg.sensitivity_preset == "aggressive"

    # Mild blur should either be caught more confidently at aggressive or abstained at low.
    if ev_low is not None and ev_agg is not None:
        assert ev_agg.confidence >= ev_low.confidence
    elif ev_low is None and ev_bal is not None:
        assert ev_agg is not None


def test_scanner_accepts_sensitivity_preset_alias() -> None:
    scanner = MultiPatternScanner(
        face_router=YuNetFaceRouter(Path("missing-yunet.onnx")),
        use_gpu=False,
        sensitivity="normal",
    )
    assert scanner.sensitivity == "balanced"
    scanner_agg = MultiPatternScanner(
        face_router=YuNetFaceRouter(Path("missing-yunet.onnx")),
        use_gpu=False,
        sensitivity="high",
    )
    assert scanner_agg.sensitivity == "aggressive"


# ---------------------------------------------------------------------------
# 2. Three Explicit Coverage Modes (auto_spans, manual_brush, full_frame)
# ---------------------------------------------------------------------------


def test_coverage_mode_validation() -> None:
    assert validate_coverage_mode("auto_spans") == "auto_spans"
    assert validate_coverage_mode("manual_brush") == "manual_brush"
    assert validate_coverage_mode("full_frame") == "full_frame"
    with pytest.raises(ValueError, match="coverage_mode"):
        validate_coverage_mode("invalid_mode")


def test_auto_spans_include_exclude_toggles() -> None:
    spans = group_positive_spans(
        (
            Detection(2, "mosaic_ltx", 0.9, Box(10, 10, 50, 50)),
            Detection(30, "localized_blur", 0.8, Box(60, 60, 110, 110)),
        ),
        frame_count=40,
        frame_width=160,
        frame_height=120,
        gap_bridge_frames=2,
        context_padding_frames=2,
    )
    positives = [s for s in spans if s.kind != "clean_passthrough"]
    assert len(positives) == 2

    # Exclude overrides include; clean spans remain intact.
    toggled = apply_span_toggles(
        spans,
        include_span_ids=[positives[0].span_id, positives[1].span_id],
        exclude_span_ids=[positives[1].span_id],
    )
    by_id = {s.span_id: s for s in toggled}
    assert by_id[positives[0].span_id].state == "enabled"
    assert by_id[positives[1].span_id].state == "disabled"
    assert all(s.state == "detected" for s in toggled if s.kind == "clean_passthrough")


def test_manual_brush_raster_erase_and_bbox_track_propagation() -> None:
    strokes = [
        {
            "stroke_id": "s1",
            "frame_index": 2,
            "start_frame": 2,
            "end_frame": 6,
            "propagate_mode": "bbox_track",
            "points": [(0.25, 0.5)],
            "radius_px": 10.0,
            "erase": False,
        },
        {
            "stroke_id": "s1",
            "frame_index": 6,
            "start_frame": 6,
            "end_frame": 6,
            "propagate_mode": "bbox_track",
            "points": [(0.75, 0.5)],
            "radius_px": 10.0,
            "erase": False,
        },
    ]

    # Single-frame mask + erase ordering.
    mask = rasterize_brush_strokes_mask(
        [
            {"stroke_id": "a", "frame_index": 0, "points": [(0.5, 0.5)], "radius_px": 12.0, "erase": False},
            {"stroke_id": "e", "frame_index": 0, "points": [(0.5, 0.5)], "radius_px": 5.0, "erase": True},
        ],
        frame_width=100,
        frame_height=100,
        frame_index=0,
    )
    assert mask[50, 50] == False  # erased center
    assert mask[50, 60] == True   # ring remains

    # bbox_track interpolates smoothly across frames 2..6.
    spans = manual_brush_strokes_to_spans(
        strokes,
        frame_count=10,
        frame_width=200,
        frame_height=100,
    )
    pos = [s for s in spans if s.kind != "clean_passthrough"]
    assert len(pos) == 1
    rois_by_frame = {fi: box for fi, box in pos[0].rois}
    assert set(rois_by_frame) == {2, 3, 4, 5, 6}
    cx2 = 0.5 * (rois_by_frame[2].x0 + rois_by_frame[2].x1)
    cx4 = 0.5 * (rois_by_frame[4].x0 + rois_by_frame[4].x1)
    cx6 = 0.5 * (rois_by_frame[6].x0 + rois_by_frame[6].x1)
    assert cx2 == pytest.approx(50.0, abs=1.0)
    assert cx4 == pytest.approx(100.0, abs=1.0)
    assert cx6 == pytest.approx(150.0, abs=1.0)

    # Erase stroke covering frame 4 removes frame 4 from positive coverage.
    erased_spans = manual_brush_strokes_to_spans(
        [
            *strokes,
            {
                "stroke_id": "erase4",
                "frame_index": 4,
                "start_frame": 4,
                "end_frame": 4,
                "propagate_mode": "none",
                "points": [(0.5, 0.5)],
                "radius_px": 25.0,
                "erase": True,
            },
        ],
        frame_count=10,
        frame_width=200,
        frame_height=100,
    )
    covered_frames = {fi for s in erased_spans if s.kind != "clean_passthrough" for fi, _ in s.rois}
    assert 4 not in covered_frames
    assert {2, 3, 5, 6}.issubset(covered_frames)


def test_manual_brush_optical_flow_tracks_moving_patch() -> None:
    rng = np.random.default_rng(7)
    height, width = 96, 128
    base_bg = np.full((height, width, 3), 24, dtype=np.uint8)
    patch = rng.integers(80, 240, size=(24, 24, 3), dtype=np.uint8)

    # Translate textured object +6px in X and +3px in Y each frame.
    frames: dict[int, np.ndarray] = {}
    for fi in range(5):
        img = base_bg.copy()
        px = 20 + fi * 6
        py = 20 + fi * 3
        img[py : py + 24, px : px + 24] = patch
        frames[fi] = img

    anchor = Box(20.0, 20.0, 44.0, 44.0)
    tracked = propagate_brush_optical_flow(
        anchor,
        anchor_frame=0,
        start_frame=0,
        end_frame=4,
        frames=frames,
        frame_width=width,
        frame_height=height,
        search_radius=12,
    )
    for fi in range(5):
        assert tracked[fi].x0 == pytest.approx(20.0 + fi * 6, abs=1.0)
        assert tracked[fi].y0 == pytest.approx(20.0 + fi * 3, abs=1.0)

    # Without frames supplied, falls back deterministically to anchor hold.
    held = propagate_brush_optical_flow(
        anchor,
        anchor_frame=2,
        start_frame=0,
        end_frame=4,
        frames=None,
        frame_width=width,
        frame_height=height,
    )
    assert all(held[fi] == anchor for fi in range(5))


def test_full_frame_spans_bypass_roi_cropping_and_respect_cuts() -> None:
    spans = build_full_frame_spans(
        frame_count=20,
        frame_width=320,
        frame_height=240,
        hard_cut_frames=(10,),
    )
    assert len(spans) == 2
    assert all(s.kind == "mosaic_ltx" and s.state == "enabled" for s in spans)
    assert [(s.start_frame, s.end_frame, s.shot_id) for s in spans] == [(0, 9, 0), (10, 19, 1)]
    full_box = Box(0.0, 0.0, 320.0, 240.0)
    assert all(box == full_box for s in spans for _, box in s.rois)

    # Sub-range produces clean passthrough only outside [5, 12].
    sub = build_full_frame_spans(
        frame_count=20,
        frame_width=320,
        frame_height=240,
        start_frame=5,
        end_frame=12,
        hard_cut_frames=(10,),
    )
    pos_frames = {fi for s in sub if s.kind != "clean_passthrough" for fi in range(s.start_frame, s.end_frame + 1)}
    clean_frames = {fi for s in sub if s.kind == "clean_passthrough" for fi in range(s.start_frame, s.end_frame + 1)}
    assert pos_frames == set(range(5, 13))
    assert clean_frames == set(range(0, 5)) | set(range(13, 20))


def test_scan_video_dispatches_full_frame_and_manual_brush_without_detector(tmp_path: Path) -> None:
    probe = _synthetic_probe(tmp_path, frame_count=12, width=320, height=240)

    class FailingDetector:
        def detect(self, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("detector must not be invoked in full_frame or manual_brush mode")

    full_res = scan_video(
        probe.path,
        job_id=str(uuid.uuid4()),
        detector=FailingDetector(),  # type: ignore[arg-type]
        probe=probe,
        coverage_mode="full_frame",
    )
    assert len(full_res.manifest.spans) == 1
    assert full_res.manifest.spans[0].kind == "mosaic_ltx"
    assert len(full_res.manifest.spans[0].rois) == 12
    assert full_res.manifest.spans[0].rois[0][1] == Box(0.0, 0.0, 320.0, 240.0)

    brush_res = scan_video(
        probe.path,
        job_id=str(uuid.uuid4()),
        detector=FailingDetector(),  # type: ignore[arg-type]
        probe=probe,
        coverage_mode="manual_brush",
        manual_brush_strokes=[
            {
                "stroke_id": "b1",
                "frame_index": 3,
                "start_frame": 3,
                "end_frame": 7,
                "propagate_mode": "bbox_track",
                "points": [(0.2, 0.3), (0.4, 0.5)],
                "radius_px": 12.0,
                "erase": False,
            }
        ],
    )
    pos = [s for s in brush_res.manifest.spans if s.kind != "clean_passthrough"]
    assert len(pos) == 1
    assert (pos[0].start_frame, pos[0].end_frame) == (3, 7)


# ---------------------------------------------------------------------------
# 3. Padded Stride-Snapped ROI & 2D Raised-Cosine / Gaussian Feather Blending
# ---------------------------------------------------------------------------


def test_pad_and_snap_crop_rect_respects_padding_stride_pitch_and_bounds() -> None:
    assert DEFAULT_ROI_PAD_PX == 48
    assert DEFAULT_MODEL_STRIDE == 16

    rect = pad_and_snap_crop_rect(
        CropRect(200, 150, 260, 210),
        frame_width=640,
        frame_height=480,
    )
    assert rect.x0 <= 200 - 48 and rect.x1 >= 260 + 48
    assert rect.y0 <= 150 - 48 and rect.y1 >= 210 + 48
    assert rect.x0 % 16 == 0 and rect.width % 16 == 0
    assert rect.y0 % 16 == 0 and rect.height % 16 == 0

    # Snap to LCM(stride=16, mosaic_pitch=12) = 48.
    pitched = pad_and_snap_crop_rect(
        CropRect(200, 150, 260, 210),
        frame_width=640,
        frame_height=480,
        pad_px=32,
        stride=16,
        mosaic_pitch=12,
    )
    assert pitched.x0 % 48 == 0 and pitched.width % 48 == 0
    assert pitched.y0 % 48 == 0 and pitched.height % 48 == 0

    # Clamp near frame edge without overflowing.
    edge = pad_and_snap_crop_rect(
        CropRect(4, 6, 40, 50),
        frame_width=128,
        frame_height=128,
        pad_px=64,
        stride=32,
    )
    assert 0 <= edge.x0 < edge.x1 <= 128
    assert 0 <= edge.y0 < edge.y1 <= 128
    assert edge.width % 32 == 0
    assert edge.height % 32 == 0

    # compute_window_crop_rect honors optional mosaic_pitch.
    win = compute_window_crop_rect(
        [((CropRect(100, 100, 150, 150),), ())],
        640,
        480,
        margin_px=48,
        align_multiple=16,
        mosaic_pitch=(12, 8),
    )
    assert win.width % 48 == 0
    assert win.height % 16 == 0


@pytest.mark.parametrize("mode", ["raised_cosine", "gaussian"])
def test_2d_feather_window_and_mask_smoothness_numpy(mode: str) -> None:
    win = build_2d_raised_cosine_window(128, 160, border_px=24, mode=mode)
    assert win.shape == (128, 160, 1)
    assert win.dtype == np.float32
    # Borders taper to exact 0.0; interior plateau is exact 1.0.
    assert np.all(win[0, :, 0] == 0.0)
    assert np.all(win[-1, :, 0] == 0.0)
    assert np.all(win[:, 0, 0] == 0.0)
    assert np.all(win[:, -1, 0] == 0.0)
    assert win[64, 80, 0] == pytest.approx(1.0)

    # Smoothness check: no step jump along the feather ramp.
    ramp = win[64, :25, 0]
    diffs = np.diff(ramp)
    assert np.all(diffs >= -1e-6)  # monotonic non-decreasing
    assert float(np.max(diffs)) < 0.12

    if mode == "raised_cosine":
        # C1 boundary derivative near 0.0 is smoothly vanishing.
        assert float(diffs[0]) < 0.01
        assert float(diffs[-1]) < 0.01

    crop_rect = CropRect(32, 32, 160, 160)
    roi = CropRect(56, 56, 136, 136)
    mask = build_feather_mask(
        crop_rect,
        [roi],
        frame_width=256,
        frame_height=256,
        feather_px=20,
        mode=mode,
    )
    assert np.all(mask[0, :, 0] == 0.0)
    assert np.all(mask[-1, :, 0] == 0.0)
    assert np.all(mask[24:104, 24:104, 0] == 1.0)

    orig = np.full((256, 256, 3), (20, 40, 60), dtype=np.uint8)
    orig_copy = orig.copy()
    rest = np.full((128, 128, 3), (220, 200, 180), dtype=np.uint8)
    out = composite_crop_into_frame(orig, rest, crop_rect, mask)

    assert np.array_equal(orig, orig_copy)
    assert np.array_equal(out[:32, :, :], orig[:32, :, :])
    assert np.array_equal(out[32, 32:160, :], orig[32, 32:160, :])
    assert np.all(out[56:136, 56:136, :] == rest[24:104, 24:104, :])
    # Check smooth blend across the seam (bounded midpoint slope over 200-level step,
    # smooth C1-like ramp at both outer and inner boundaries).
    row_profile = out[96, 32:57, 0].astype(np.float32)
    row_diffs = np.abs(np.diff(row_profile))
    assert float(np.max(row_diffs)) <= 22.0
    assert float(row_diffs[0]) <= 1.0
    assert float(row_diffs[-1]) <= 2.0


def test_torch_zero_copy_tensor_feather_compositing() -> None:
    torch = pytest.importorskip("torch")
    from nirmal.restore.roi import (
        build_2d_raised_cosine_window_torch,
        build_feather_mask_torch,
        composite_crop_into_frame_torch,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    crop_rect = CropRect(16, 16, 112, 112)
    roi = CropRect(36, 36, 92, 92)

    for mode in ("raised_cosine", "gaussian"):
        win = build_2d_raised_cosine_window_torch(96, 96, border_px=16, mode=mode, device=device)
        assert win.shape == (1, 1, 96, 96)
        assert win.device == device
        assert float(win[0, 0, 0, 48].item()) == 0.0
        assert float(win[0, 0, 48, 48].item()) == pytest.approx(1.0)

        mask = build_feather_mask_torch(
            crop_rect,
            [roi],
            frame_width=160,
            frame_height=160,
            feather_px=16,
            mode=mode,
            device=device,
        )
        assert mask.shape == (1, 1, 96, 96)
        assert mask.device == device

        # [B, 3, H, W] float tensor path.
        orig_4d = torch.full((2, 3, 160, 160), 0.1, dtype=torch.float32, device=device)
        rest_4d = torch.full((2, 3, 96, 96), 0.9, dtype=torch.float32, device=device)
        out_4d = composite_crop_into_frame_torch(orig_4d, rest_4d, crop_rect, mask)
        assert out_4d.shape == orig_4d.shape
        assert out_4d.device == device
        assert torch.equal(out_4d[:, :, :16, :], orig_4d[:, :, :16, :])
        assert torch.allclose(out_4d[:, :, 36:92, 36:92], rest_4d[:, :, 20:76, 20:76])

        # [3, H, W] float tensor path via composite_crop_into_frame dispatch.
        orig_3d = torch.full((3, 160, 160), 0.1, dtype=torch.float32, device=device)
        rest_3d = torch.full((3, 96, 96), 0.9, dtype=torch.float32, device=device)
        out_3d = composite_crop_into_frame(orig_3d, rest_3d, crop_rect, mask)
        assert out_3d.shape == orig_3d.shape
        assert out_3d.device == device
        assert torch.equal(out_3d[:, :16, :], orig_3d[:, :16, :])
