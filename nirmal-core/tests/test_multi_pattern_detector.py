from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from nirmal.scanner.detector import DetectorArtifact, RfdetrDetector
from nirmal.scanner.grouping import group_positive_spans
from nirmal.scanner.multi_pattern import (
    MultiPatternScanner,
    YuNetFaceRouter,
    detect_localized_blur,
    detect_mosaic_blocks,
)
from nirmal.scanner.types import Box, Detection


def _texture(height: int = 768, width: int = 1024, seed: int = 610) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fine = rng.normal(0.0, 25.0, (height, width, 1))
    coarse = gaussian_filter(rng.normal(0.0, 42.0, (height, width, 3)), sigma=(4.0, 4.0, 0.0))
    image = 128.0 + fine + coarse
    return np.asarray(np.clip(image, 0, 255), dtype=np.uint8)


def _lattice_texture(height: int = 768, width: int = 1024, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width]
    image = np.empty((height, width, 3), dtype=np.float32)
    for channel, phase in enumerate((0.1, 1.2, 2.4)):
        image[..., channel] = (
            125.0
            + 62.0 * np.sin(xx / 24.0 + phase)
            + 55.0 * np.cos(yy / 17.0 + phase)
            + 21.0 * np.sin((xx + yy) / 9.0 + phase)
            + rng.normal(0.0, 12.0, (height, width))
        )
    return np.asarray(np.clip(image, 0, 255), dtype=np.uint8)


def _pixelate_region(image: np.ndarray, box: tuple[int, int, int, int], block_w: int, block_h: int) -> np.ndarray:
    output = image.copy()
    x0, y0, x1, y1 = box
    crop = output[y0:y1, x0:x1]
    small_h = max(1, round(crop.shape[0] / block_h))
    small_w = max(1, round(crop.shape[1] / block_w))
    ys = np.minimum(np.arange(crop.shape[0]) * small_h // crop.shape[0], small_h - 1)
    xs = np.minimum(np.arange(crop.shape[1]) * small_w // crop.shape[1], small_w - 1)
    reduced = np.empty((small_h, small_w, 3), dtype=np.float32)
    for row in range(small_h):
        for col in range(small_w):
            mask = (ys == row)[:, None] & (xs == col)[None, :]
            reduced[row, col] = crop[mask].mean(axis=0)
    output[y0:y1, x0:x1] = np.asarray(reduced[ys[:, None], xs[None, :]], dtype=np.uint8)
    return output


def _overlap(box: Box, target: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = target
    inter = max(0.0, min(box.x1, x1) - max(box.x0, x0)) * max(0.0, min(box.y1, y1) - max(box.y0, y0))
    return inter / min(box.area, (x1 - x0) * (y1 - y0))


def test_detects_small_rectangular_33_by_19_face_mosaic() -> None:
    target = (480, 120, 546, 177)  # 0.51% of this full-body frame.
    image = _pixelate_region(_lattice_texture(), target, 33, 19)

    candidates = detect_mosaic_blocks(image, min_area_percent=0.25)

    assert candidates
    assert max(_overlap(candidate.box, target) for candidate in candidates) >= 0.58
    assert any(abs(candidate.block_w - 33) <= 1 and abs(candidate.block_h - 19) <= 1 for candidate in candidates)


def test_detects_square_16_by_16_body_mosaic() -> None:
    target = (224, 272, 480, 528)
    image = _pixelate_region(_lattice_texture(), target, 16, 16)

    candidates = detect_mosaic_blocks(image, min_area_percent=0.25)

    assert candidates
    assert max(_overlap(candidate.box, target) for candidate in candidates) >= 0.58
    assert any(abs(candidate.block_w - 16) <= 1 and abs(candidate.block_h - 16) <= 1 for candidate in candidates)


def test_detects_large_localized_gaussian_blur_rectangle() -> None:
    image = _texture(384, 512, seed=97)
    target = (160, 104, 352, 280)
    blurred = gaussian_filter(image[target[1]:target[3], target[0]:target[2]].astype(np.float32), sigma=(18, 18, 0))
    image[target[1]:target[3], target[0]:target[2]] = np.asarray(blurred, dtype=np.uint8)

    candidates = detect_localized_blur(image, min_area_percent=1.0)

    assert candidates
    assert max(_overlap(candidate.box, target) for candidate in candidates) >= 0.68
    assert max(candidate.confidence for candidate in candidates) > 0.25


def test_clean_sharp_textured_frame_has_no_mosaic_or_blur_false_positives() -> None:
    image = _texture(384, 512, seed=71)

    assert detect_mosaic_blocks(image) == []
    assert detect_localized_blur(image) == []


def test_face_geometry_router_classifies_small_upper_portrait_mosaic() -> None:
    target = (480, 120, 546, 177)
    image = _pixelate_region(_lattice_texture(), target, 33, 19)
    scanner = MultiPatternScanner(face_router=YuNetFaceRouter(Path("missing-yunet.onnx")))

    detections = scanner.detect(0, image)

    assert any(item.kind == "face_mosaic" and _overlap(item.box, target) >= 0.5 for item in detections)


def test_rfdetr_mosaic_overlapping_a_face_is_routed_only_to_face_kind() -> None:
    class Detector:
        def detect(self, frame_index, image, *, threshold):
            return (Detection(frame_index, "mosaic_ltx", 0.88, Box(80, 40, 150, 120)),)

    class FaceRouter:
        def detect_faces(self, image, *, candidate_boxes=()):
            return (Box(95, 48, 135, 100),)

    scanner = MultiPatternScanner(Detector(), face_router=FaceRouter())  # type: ignore[arg-type]
    detections = scanner.detect(0, np.full((256, 256, 3), 118, dtype=np.uint8))

    assert any(item.kind == "face_mosaic" and item.box == Box(80, 40, 150, 120) for item in detections)
    assert not any(item.kind == "mosaic_ltx" and item.box == Box(80, 40, 150, 120) for item in detections)


def test_temporal_hysteresis_bridges_a_single_missing_frame() -> None:
    class Detector:
        def detect(self, frame_index, image, *, threshold):
            if frame_index == 0:
                return (Detection(0, "face_mosaic", 0.9, Box(100, 80, 170, 150)),)
            return ()

    scanner = MultiPatternScanner(Detector(), face_router=YuNetFaceRouter(Path("missing-yunet.onnx")))
    image = _texture(256, 256, seed=9)

    first = scanner.detect(0, image)
    bridged = scanner.detect(1, image)
    bridged_once_more = scanner.detect(2, image)
    expired = scanner.detect(3, image)

    assert any(item.kind == "face_mosaic" for item in first)
    assert any(item.kind == "face_mosaic" for item in bridged)
    assert bridged[0].score < first[0].score
    assert any(item.kind == "face_mosaic" for item in bridged_once_more)
    assert not any(item.kind == "face_mosaic" for item in expired)


def test_rf_detr_default_face_mapping_and_all_positive_mappings() -> None:
    artifact = DetectorArtifact("w", "m", "0" * 64, "1" * 64, ("mosaic", "face_mosaic"), 384, None, "license")
    detector = RfdetrDetector(artifact, object())
    assert detector.class_to_kind == {"mosaic": "mosaic_ltx", "face_mosaic": "face_mosaic"}

    RfdetrDetector(
        artifact,
        object(),
        class_to_kind={
            "mosaic": "mosaic_ltx",
            "face_mosaic": "face_mosaic",
            "soft blur": "localized_blur",
            "rescue": "prior_demosaic_rescue",
        },
    )


def test_grouping_keeps_all_positive_kinds_as_separate_spans() -> None:
    box = Box(20, 20, 80, 80)
    detections = tuple(
        Detection(3, kind, score, box)
        for kind, score in (
            ("mosaic_ltx", 0.8),
            ("prior_demosaic_rescue", 0.7),
            ("face_mosaic", 0.9),
            ("localized_blur", 0.6),
        )
    )

    spans = group_positive_spans(
        detections,
        frame_count=8,
        frame_width=100,
        frame_height=100,
        include_clean_spans=False,
    )

    assert len(spans) == 4
    assert {span.kind for span in spans} == {item.kind for item in detections}


def test_detect_subject_torso_blur_recovers_torso_blur_below_face() -> None:
    from nirmal.scanner.multi_pattern import detect_subject_torso_blur

    image = _texture(512, 512, seed=123)
    face_box = Box(200.0, 40.0, 312.0, 152.0)
    torso = (185, 165, 325, 360)
    blurred = gaussian_filter(image[torso[1]:torso[3], torso[0]:torso[2]].astype(np.float32), sigma=(14, 14, 0))
    image[torso[1]:torso[3], torso[0]:torso[2]] = np.asarray(blurred, dtype=np.uint8)

    candidates = detect_subject_torso_blur(image, [face_box])

    assert candidates
    assert max(_overlap(c.box, torso) for c in candidates) >= 0.65


def test_consolidate_shot_tracks_bridges_short_gaps_and_prunes_far_outliers_without_crossing_cuts() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    regions = {
        0: (Detection(0, "face_mosaic", 0.9, Box(500, 60, 660, 220)),),
        1: (Detection(1, "face_mosaic", 0.9, Box(504, 60, 664, 220)), Detection(1, "localized_blur", 0.3, Box(20, 400, 120, 560))),
        # Frames 2..4 missing face_mosaic inside shot 0 -> should interpolate
        5: (Detection(5, "face_mosaic", 0.9, Box(520, 60, 680, 220)),),
        # Hard cut at frame 6 -> gap 5..8 must NOT bridge across cut!
        8: (Detection(8, "face_mosaic", 0.9, Box(420, 80, 580, 240)),),
    }
    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=10,
        width=1280,
        height=720,
        hard_cut_frames=(6,),
        max_gap_frames=8,
    )
    # Gap 2,3,4 bridged smoothly inside shot 0
    for fi in (2, 3, 4):
        assert any(d.kind == "face_mosaic" for d in consolidated[fi])
    # Far outlier at x=20..120 pruned
    assert not any(d.kind == "localized_blur" for d in consolidated[1])
    # Hard cut respected: frames 6 and 7 NOT bridged from shot 0
    assert 6 not in consolidated and 7 not in consolidated
