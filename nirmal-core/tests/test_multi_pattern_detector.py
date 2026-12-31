from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from nirmal.scanner.detector import DetectorArtifact, RfdetrDetector
from nirmal.scanner.grouping import group_positive_spans
from nirmal.scanner.multi_pattern import (
    MosaicCandidate,
    MultiPatternScanner,
    YuNetFaceRouter,
    _expand_box_to_local_mosaic_edges,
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


def test_expand_box_to_local_mosaic_edges_covers_33_by_19_overhang() -> None:
    target = (96, 72, 195, 129)
    image = _pixelate_region(_lattice_texture(240, 320, seed=48), target, 33, 19)
    partial = Box(96, 72, 160, 129)

    expanded = _expand_box_to_local_mosaic_edges(image, partial)

    assert expanded.x0 <= target[0] + 4
    assert expanded.x1 >= target[2] - 4
    assert expanded.y0 <= target[1] + 4
    assert expanded.y1 >= target[3] - 4
    assert expanded.x1 < target[2] + 24


def test_expand_box_to_local_mosaic_edges_covers_20_by_8_fine_mosaic() -> None:
    target = (96, 72, 224, 136)
    image = _pixelate_region(_lattice_texture(240, 320, seed=48), target, 20, 8)
    partial = Box(96, 72, 180, 136)

    expanded = _expand_box_to_local_mosaic_edges(image, partial)

    assert expanded.x0 <= target[0] + 4
    assert expanded.x1 >= target[2] - 4
    assert expanded.y0 <= target[1] + 4
    assert expanded.y1 >= target[3] - 4
    assert expanded.x1 < target[2] + 24


def test_detects_large_localized_gaussian_blur_rectangle() -> None:
    image = _texture(384, 512, seed=97)
    target = (160, 104, 352, 280)
    blurred = gaussian_filter(image[target[1]:target[3], target[0]:target[2]].astype(np.float32), sigma=(18, 18, 0))
    image[target[1]:target[3], target[0]:target[2]] = np.asarray(blurred, dtype=np.uint8)

    candidates = detect_localized_blur(image, min_area_percent=1.0)

    assert candidates
    assert max(_overlap(candidate.box, target) for candidate in candidates) >= 0.68
    assert max(candidate.confidence for candidate in candidates) > 0.25


def test_scanner_detects_gaussian_blurred_face_inside_clean_face_proposal() -> None:
    image = _texture(384, 512, seed=98)
    face = Box(196, 108, 316, 228)
    x0, y0, x1, y1 = map(int, (face.x0, face.y0, face.x1, face.y1))
    image[y0:y1, x0:x1] = np.asarray(
        gaussian_filter(image[y0:y1, x0:x1].astype(np.float32), sigma=(18, 18, 0)),
        dtype=np.uint8,
    )

    class FaceRouter:
        def detect_faces(self, image_rgb, *, candidate_boxes=()):
            return (face,)

    scanner = MultiPatternScanner(face_router=FaceRouter(), use_gpu=False)  # type: ignore[arg-type]
    detections = scanner.detect(0, image)

    blurred_faces = [item for item in detections if item.kind == "localized_blur"]
    assert blurred_faces
    assert max(_overlap(item.box, (x0, y0, x1, y1)) for item in blurred_faces) >= 0.55


def test_scan_video_skips_local_rescan_for_tight_high_confidence_mosaic(tmp_path, monkeypatch) -> None:
    import av

    source = tmp_path / "tight-mosaic.mp4"
    with av.open(str(source), mode="w") as output:
        stream = output.add_stream("mpeg4", rate=24)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 128, dtype=np.uint8), format="rgb24")
        for packet in stream.encode(frame):
            output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    box = Box(8, 8, 40, 40)
    candidate = MosaicCandidate(box, 16, 16, 0.92)
    scanner = MultiPatternScanner(use_gpu=False)

    def detect(frame_index, image_rgb, *, threshold=0.35):
        scanner._last_mosaic_candidates = (candidate,)
        scanner._last_detection_frame = frame_index
        return (Detection(frame_index, "mosaic_ltx", candidate.confidence, candidate.box),)

    monkeypatch.setattr(scanner, "detect", detect)
    monkeypatch.setattr(
        "nirmal.scanner.multi_pattern._expand_box_to_local_mosaic_edges",
        lambda *_args, **_kwargs: pytest.fail("tight full-frame mosaic candidate was rescanned"),
    )

    result = scanner.scan_video(source, sample_stride=1)

    assert result.frame_count == 1


def test_clean_sharp_textured_frame_has_no_mosaic_or_blur_false_positives() -> None:
    image = _texture(384, 512, seed=71)

    assert detect_mosaic_blocks(image) == []
    assert detect_localized_blur(image) == []


def test_scanner_can_force_cpu_pattern_detection() -> None:
    scanner = MultiPatternScanner(use_gpu=False)

    assert scanner.use_gpu is False


def test_face_geometry_router_classifies_small_upper_portrait_mosaic() -> None:
    target = (480, 120, 546, 177)
    image = _pixelate_region(_lattice_texture(), target, 33, 19)
    scanner = MultiPatternScanner(face_router=YuNetFaceRouter(Path("missing-yunet.onnx")))

    detections = scanner.detect(0, image)

    assert any(item.kind == "face_mosaic" and _overlap(item.box, target) >= 0.5 for item in detections)


def test_yunet_landmark_decoder_uses_flattened_heads_raw_bgr_and_nms() -> None:
    names = [
        "cls_8", "cls_16", "cls_32",
        "obj_8", "obj_16", "obj_32",
        "bbox_8", "bbox_16", "bbox_32",
        "kps_8", "kps_16", "kps_32",
    ]
    outputs: list[np.ndarray] = []
    heads: dict[str, np.ndarray] = {}
    for stride in (8, 16, 32):
        count = (640 // stride) ** 2
        heads[f"cls_{stride}"] = np.zeros((1, count, 1), dtype=np.float32)
        heads[f"obj_{stride}"] = np.zeros((1, count, 1), dtype=np.float32)
        heads[f"bbox_{stride}"] = np.zeros((1, count, 4), dtype=np.float32)
        heads[f"kps_{stride}"] = np.zeros((1, count, 10), dtype=np.float32)

    # Two overlapping proposals at different strides exercise the 0.30 NMS.
    index8 = 40 * 80 + 40
    heads["cls_8"][0, index8, 0] = 0.81
    heads["obj_8"][0, index8, 0] = 0.64
    heads["bbox_8"][0, index8] = (0.5, 0.5, np.log(10.0), np.log(12.0))
    heads["kps_8"][0, index8] = (
        3.5, 4.0,
        5.0, 4.0,
        4.5, 5.5,
        3.8, 7.0,
        5.2, 7.0,
    )
    index16 = 20 * 40 + 20
    heads["cls_16"][0, index16, 0] = 0.72
    heads["obj_16"][0, index16, 0] = 0.72
    heads["bbox_16"][0, index16] = (0.25, 0.25, np.log(5.0), np.log(6.0))
    heads["kps_16"][0, index16] = heads["kps_8"][0, index8]
    outputs = [heads[name] for name in names]

    router = YuNetFaceRouter(Path("missing-yunet.onnx"))
    router._input_shape = (1, 3, 640, 640)
    detections = router._decode_outputs_with_landmarks(
        outputs,
        names,
        1.0,
        0.5,
        640,
        320,
        score_threshold=0.60,
    )
    image = np.zeros((320, 640, 3), dtype=np.uint8)
    image[..., 0] = 10
    image[..., 1] = 20
    image[..., 2] = 30
    input_tensor, scale_x, scale_y = router._input_tensor(image)

    assert len(detections) == 1
    detection = detections[0]
    assert detection.score == pytest.approx(np.sqrt(0.81 * 0.64), abs=1e-6)
    assert len(detection.landmarks) == 5
    assert (
        detection.box.x0,
        detection.box.y0,
        detection.box.x1,
        detection.box.y1,
    ) == pytest.approx((284.0, 138.0, 364.0, 186.0), abs=1e-5)
    assert all(
        detection.box.x0 - 20 <= x <= detection.box.x1 + 20
        and detection.box.y0 - 20 <= y <= detection.box.y1 + 20
        for x, y in detection.landmarks
    )
    assert tuple(input_tensor[0, :, 100, 100]) == (30.0, 20.0, 10.0)
    assert (scale_x, scale_y) == (1.0, 0.5)


def test_yunet_landmarks_from_local_checkpoint_when_available() -> None:
    router = YuNetFaceRouter()
    if not router.available:
        pytest.skip("local face_detection_yunet_2023mar.onnx checkpoint is unavailable")

    image_module = pytest.importorskip("PIL.Image")
    draw_module = pytest.importorskip("PIL.ImageDraw")
    filter_module = pytest.importorskip("PIL.ImageFilter")
    scale = 3
    canvas = image_module.new("RGB", (640 * scale, 640 * scale), (135, 170, 205))
    draw = draw_module.Draw(canvas)

    def ellipse(box: tuple[int, int, int, int], fill: tuple[int, int, int]) -> None:
        draw.ellipse(tuple(value * scale for value in box), fill=fill)

    def polygon(points: tuple[tuple[int, int], ...], fill: tuple[int, int, int]) -> None:
        draw.polygon([(x * scale, y * scale) for x, y in points], fill=fill)

    polygon(((225, 250), (205, 145), (260, 82), (352, 74), (425, 132), (421, 285)), (42, 31, 27))
    ellipse((242, 95, 400, 290), (180, 125, 95))
    ellipse((226, 174, 251, 214), (180, 125, 95))
    ellipse((391, 174, 416, 214), (180, 125, 95))
    polygon(((285, 300), (355, 300), (378, 366), (260, 366)), (176, 114, 92))
    ellipse((273, 160, 315, 185), (245, 235, 220))
    ellipse((338, 160, 380, 185), (245, 235, 220))
    ellipse((291, 163, 308, 183), (45, 42, 38))
    ellipse((349, 163, 366, 183), (45, 42, 38))
    draw.line(((284 * scale, 155 * scale), (317 * scale, 151 * scale)), fill=(45, 30, 28), width=15)
    draw.line(((337 * scale, 151 * scale), (379 * scale, 155 * scale)), fill=(45, 30, 28), width=15)
    polygon(((324, 177), (310, 232), (339, 235)), (145, 87, 70))
    draw.arc((289 * scale, 226 * scale, 370 * scale, 271 * scale), 5, 175, fill=(93, 37, 39), width=18)
    frame = canvas.resize((640, 640), image_module.Resampling.LANCZOS).filter(filter_module.GaussianBlur(0.5))

    detections = router.detect_faces_with_landmarks(np.asarray(frame, dtype=np.uint8))

    assert detections
    assert all(len(detection.landmarks) == 5 for detection in detections)
    assert all(
        detection.box.x0 - 24 <= x <= detection.box.x1 + 24
        and detection.box.y0 - 24 <= y <= detection.box.y1 + 24
        for detection in detections
        for x, y in detection.landmarks
    )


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


def test_temporal_smoothing_preserves_outward_localized_blur_expansion() -> None:
    scanner = MultiPatternScanner(use_gpu=False)
    first = Box(430, 374, 633, 713)
    expanded = Box(430, 374, 775, 713)

    scanner._temporal_smooth((Detection(0, "localized_blur", 0.8, first),), 0, 1280, 720)
    result = scanner._temporal_smooth(
        (Detection(1, "localized_blur", 0.8, expanded),), 1, 1280, 720
    )

    assert result[0].box == expanded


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


def test_interpolate_detections_clamps_degenerate_tail_extrapolation() -> None:
    from nirmal.scanner.multi_pattern import _interpolate_detections

    left = (Detection(0, "face_mosaic", 0.9, Box(100, 100, 300, 300)),)
    right = (Detection(6, "face_mosaic", 0.9, Box(180, 180, 200, 200)),)
    # Shrinking box extrapolated with amount=2.0 would invert x1 <= x0 without clamp.
    dets = _interpolate_detections(left, right, frame_index=12, amount=2.0)
    assert len(dets) == 1
    assert dets[0].box == right[0].box


def test_interpolate_detections_matches_global_best_torso_pair_before_bokeh() -> None:
    from nirmal.scanner.multi_pattern import _interpolate_detections

    left = (
        Detection(120, "localized_blur", 0.25, Box(166, 562, 260, 680)),
        Detection(120, "localized_blur", 0.25, Box(270, 107, 338, 258)),
        Detection(120, "localized_blur", 0.25, Box(421, 256, 803, 713)),
    )
    right = (Detection(128, "localized_blur", 0.25, Box(446, 202, 825, 713)),)

    detections = _interpolate_detections(left, right, frame_index=122, amount=0.25)

    expected_torso = (427, 242, 808, 713)
    assert any(
        _overlap(detection.box, expected_torso) >= 0.98
        for detection in detections
        if detection.kind == "localized_blur"
    )


def test_interpolate_detections_carries_unmatched_quarter_confidence_blur() -> None:
    from nirmal.scanner.multi_pattern import _interpolate_detections

    left_blur = Detection(120, "localized_blur", 0.25, Box(421, 256, 803, 713))

    detections = _interpolate_detections((left_blur,), (), frame_index=122, amount=0.25)

    assert any(detection.kind == "localized_blur" and detection.box == left_blur.box for detection in detections)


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


def test_detect_subject_torso_blur_reaches_dress_below_partial_top_face() -> None:
    from nirmal.scanner.multi_pattern import detect_subject_torso_blur

    image = _texture(720, 1280, seed=331)
    face_box = Box(495.0, 38.0, 593.0, 113.0)
    torso = (405, 335, 734, 713)
    blurred = gaussian_filter(image[torso[1]:torso[3], torso[0]:torso[2]].astype(np.float32), sigma=(18, 18, 0))
    image[torso[1]:torso[3], torso[0]:torso[2]] = np.asarray(blurred, dtype=np.uint8)

    candidates = detect_subject_torso_blur(image, [face_box])

    assert candidates
    assert max(_overlap(candidate.box, torso) for candidate in candidates) >= 0.60
    assert max(candidate.box.y1 for candidate in candidates) > 691


def test_detect_clamps_wide_blur_that_spans_face_mosaic_center(monkeypatch) -> None:
    from nirmal.scanner import multi_pattern as mp

    face = Box(310, 40, 410, 140)

    class Detector:
        def detect(self, frame_index, image, *, threshold):
            return (Detection(frame_index, "face_mosaic", 0.9, face),)

    class FaceRouter:
        def detect_faces(self, image, *, candidate_boxes=()):
            return (face,)

    scanner = MultiPatternScanner(
        Detector(),
        face_router=FaceRouter(),  # type: ignore[arg-type]
        use_gpu=False,
        hysteresis_frames=0,
    )
    monkeypatch.setattr(mp, "detect_mosaic_blocks", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        mp,
        "detect_localized_blur",
        lambda *_args, **_kwargs: [mp.BlurCandidate(Box(100, 300, 620, 700), 0.8)],
    )
    monkeypatch.setattr(mp, "detect_subject_torso_blur", lambda *_args, **_kwargs: [])

    detections = scanner.detect(0, np.full((720, 1280, 3), 120, dtype=np.uint8))

    blur = next(item for item in detections if item.kind == "localized_blur")
    assert blur.box == Box(150, 300, 570, 700)


def test_consolidate_clamps_subject_spanning_wide_torso_blurs_and_prunes_wide_stray() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    face = Box(509, 57, 775, 250)
    frame_120_blur = Box(165, 306, 754, 692)
    frame_424_blur = Box(312, 95, 1180, 716)
    wide_stray = Box(789, 385, 1276, 716)
    regions = {
        0: (Detection(0, "face_mosaic", 0.9, face), Detection(0, "localized_blur", 0.7, frame_120_blur)),
        1: (Detection(1, "face_mosaic", 0.9, face), Detection(1, "localized_blur", 0.7, frame_424_blur)),
        2: (Detection(2, "face_mosaic", 0.9, face), Detection(2, "localized_blur", 0.7, wide_stray)),
        3: (Detection(3, "face_mosaic", 0.9, face),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=4,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    first_blur = next(item for item in consolidated[0] if item.kind == "localized_blur")
    second_blur = next(item for item in consolidated[1] if item.kind == "localized_blur")
    assert first_blur.box.x0 == pytest.approx(269.6)
    assert (first_blur.box.y0, first_blur.box.x1, first_blur.box.y1) == (306, 754, 692)
    assert (second_blur.box.x0, second_blur.box.y0, second_blur.box.y1) == (312, 95, 716)
    assert second_blur.box.x1 == pytest.approx(1014.4)
    assert not any(
        item.kind == "localized_blur" and item.box == wide_stray
        for item in consolidated[2]
    )


def test_consolidate_uses_upper_quartile_face_width_for_torso_budget() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    narrow_face = Box(627, 60, 725, 190)
    wider_face = Box(562, 19, 790, 303)
    torso_boxes = {
        560: Box(425, 188, 903, 684),
        568: Box(441, 138, 878, 713),
        574: Box(429, 164, 893, 713),
    }
    regions: dict[int, tuple[Detection, ...]] = {}
    for frame_index in range(580):
        face = narrow_face if frame_index < 377 else wider_face
        detections = [Detection(frame_index, "face_mosaic", 0.9, face)]
        if frame_index in torso_boxes:
            detections.append(Detection(frame_index, "localized_blur", 0.7, torso_boxes[frame_index]))
        regions[frame_index] = tuple(detections)

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=580,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    for frame_index, box in torso_boxes.items():
        assert any(
            item.kind == "localized_blur" and item.box == box
            for item in consolidated[frame_index]
        )


@pytest.mark.parametrize(
    "fragment",
    [Box(370, 570, 511, 677), Box(425, 530, 595, 680)],
)
def test_consolidate_small_bottom_fragment_does_not_block_lower_torso_bridge(fragment: Box) -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    torso = Box(400, 500, 620, 680)
    regions = {
        480: (Detection(480, "localized_blur", 0.8, torso),),
        488: (Detection(488, "localized_blur", 0.6, fragment),),
        496: (Detection(496, "localized_blur", 0.8, torso),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=520,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    assert any(
        item.kind == "localized_blur" and item.box == torso
        for item in consolidated[488]
    )


def test_consolidate_expands_shrunk_face_mosaic_between_full_size_anchors() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    left = Box(544, 76, 692, 247)
    fragment = Box(561, 57, 634, 170)
    right = Box(542, 77, 661, 277)
    regions = {
        160: (Detection(160, "face_mosaic", 0.9, left),),
        168: (Detection(168, "face_mosaic", 0.9, Box(510, 134, 608, 287)),),
        184: (Detection(184, "face_mosaic", 0.8, fragment),),
        # The full head anchor can flip to the generic mosaic label on a turn.
        192: (Detection(192, "mosaic_ltx", 0.9, right),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=220,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    face = next(item for item in consolidated[184] if item.kind == "face_mosaic")
    assert face.box.x0 <= 542.75
    assert face.box.y0 <= 76.75
    assert face.box.x1 >= 668.75
    assert face.box.y1 >= 269.5
    frame_168_face = next(
        item for item in consolidated[168] if item.kind == "face_mosaic"
    )
    assert frame_168_face.box.y0 == pytest.approx(76.25)
    assert frame_168_face.box.y1 >= 247


def test_consolidate_does_not_expand_face_fragments_across_cut_or_shot_edge() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    full = Box(500, 60, 660, 220)
    fragment = Box(548, 80, 606, 150)
    regions = {
        0: (Detection(0, "face_mosaic", 0.9, full),),
        4: (Detection(4, "face_mosaic", 0.8, fragment),),
        8: (Detection(8, "face_mosaic", 0.9, full),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=10,
        width=1280,
        height=720,
        hard_cut_frames=(5,),
    )

    # Frame 4 and frame 8 are in different shots, so frame 4 has no right-hand
    # full-size anchor in its shot and keeps the detector's small box.
    frame_four_faces = [item for item in consolidated[4] if item.kind == "face_mosaic"]
    assert len(frame_four_faces) == 1
    assert frame_four_faces[0].box == fragment


def test_consolidate_bridges_full_torso_envelope_over_partial_chest_detection() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    left = Box(386, 375, 734, 713)
    lower_only = Box(386, 536, 734, 713)
    right = Box(386, 352, 734, 713)
    regions = {
        456: (Detection(456, "localized_blur", 0.8, left),),
        464: (Detection(464, "localized_blur", 0.8, lower_only),),
        468: (Detection(468, "localized_blur", 0.8, right),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=480,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    for frame_index in range(460, 465):
        torso = [
            item.box
            for item in consolidated[frame_index]
            if item.kind == "localized_blur" and item.box.y1 >= 720 * 0.72
        ]
        assert torso, f"missing torso coverage at frame {frame_index}"
        assert min(box.y0 for box in torso) <= 375


def test_consolidate_recovers_chest_top_below_face_between_bracketed_torso_anchors() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    regions = {
        456: (
            Detection(456, "face_mosaic", 0.9, Box(528, 95, 755, 364)),
            Detection(456, "localized_blur", 0.8, Box(448, 443, 792, 713)),
        ),
        464: (
            Detection(464, "face_mosaic", 0.9, Box(454, 159, 708, 371)),
            Detection(464, "localized_blur", 0.8, Box(348, 537, 740, 713)),
        ),
        472: (
            Detection(472, "face_mosaic", 0.9, Box(477, 81, 726, 366)),
            Detection(472, "localized_blur", 0.8, Box(362, 278, 777, 713)),
        ),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=480,
        width=1280,
        height=720,
        hard_cut_frames=(),
        sampled_frame_indices=frozenset({456, 464, 472}),
    )

    for frame_index in range(460, 465):
        torso_boxes = [
            item.box
            for item in consolidated[frame_index]
            if item.kind == "localized_blur" and item.box.y1 >= 720 * 0.72
        ]
        assert torso_boxes, f"missing torso coverage at frame {frame_index}"
        assert min(box.y0 for box in torso_boxes) <= 380


def test_consolidate_expands_shrunk_lower_mosaic_between_full_size_anchors() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    left = Box(500, 476, 740, 608)
    fragment = Box(500, 462, 700, 592)
    right = Box(480, 488, 740, 709)
    regions = {
        168: (Detection(168, "mosaic_ltx", 0.9, left),),
        184: (
            Detection(184, "mosaic_ltx", 0.8, fragment),
            Detection(184, "localized_blur", 0.8, Box(425, 413, 633, 713)),
        ),
        192: (Detection(192, "mosaic_ltx", 0.9, right),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=220,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    mosaic = next(item for item in consolidated[184] if item.kind == "mosaic_ltx")
    assert mosaic.box.x0 <= 490
    assert mosaic.box.y0 <= 482
    assert mosaic.box.x1 >= 740
    assert mosaic.box.y1 == pytest.approx(675.3333333333)
    torso = next(
        item for item in consolidated[184] if item.kind == "localized_blur"
    )
    assert torso.box.x1 >= 740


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


def test_consolidate_bridges_lower_torso_blur_through_hair_without_crossing_cut_or_clean_shot() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    left_torso = Box(406, 266, 731, 713)
    right_torso = Box(405, 335, 734, 713)
    upper_hair = Box(524, 59, 721, 302)
    regions = {
        460: (Detection(460, "localized_blur", 0.4, left_torso),),
        504: (Detection(504, "localized_blur", 0.4, right_torso),),
        556: (Detection(556, "localized_blur", 0.4, left_torso),),
        564: (Detection(564, "localized_blur", 0.4, right_torso),),
    }
    for frame_index in range(461, 504):
        regions[frame_index] = (Detection(frame_index, "localized_blur", 0.8, upper_hair),)

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=580,
        width=1280,
        height=720,
        hard_cut_frames=(560,),
    )

    def lower_torso_detections(frame_index: int) -> list[Detection]:
        return [
            detection
            for detection in consolidated.get(frame_index, ())
            if detection.kind == "localized_blur"
            and detection.box.y1 >= 720 * 0.72
            and detection.box.y1 - detection.box.y0 >= 720 * 0.20
        ]

    assert all(lower_torso_detections(frame_index) for frame_index in range(461, 504))
    midpoint = lower_torso_detections(482)
    assert len(midpoint) == 1
    assert midpoint[0].box.x0 == pytest.approx(405.5)
    assert midpoint[0].box.y0 == pytest.approx(300.5)
    assert midpoint[0].box.x1 == pytest.approx(732.5)
    assert midpoint[0].box.y1 == pytest.approx(713.0)

    assert all(lower_torso_detections(frame_index) for frame_index in range(557, 560))
    assert all(lower_torso_detections(frame_index) for frame_index in range(560, 564))
    assert lower_torso_detections(559)[0].box == left_torso
    assert lower_torso_detections(560)[0].box == right_torso
    assert all(
        not any(detection.kind == "localized_blur" for detection in consolidated.get(frame_index, ()))
        for frame_index in range(570, 580)
    )


def test_consolidate_prunes_wide_stray_blur_and_single_subject_face_outlier() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    main_face = Box(560, 60, 720, 220)
    torso_blur = Box(480, 300, 800, 620)
    wide_stray = Box(789, 385, 1276, 716)
    regions = {
        0: (Detection(0, "face_mosaic", 0.9, main_face),),
        1: (
            Detection(1, "face_mosaic", 0.9, main_face),
            Detection(1, "face_mosaic", 0.7, Box(900, 60, 1060, 220)),
            Detection(1, "localized_blur", 0.8, torso_blur),
            Detection(1, "localized_blur", 0.7, wide_stray),
        ),
        2: (Detection(2, "face_mosaic", 0.9, main_face),),
        3: (Detection(3, "face_mosaic", 0.9, main_face),),
        4: (Detection(4, "face_mosaic", 0.9, main_face),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=5,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    frame_one_faces = [d for d in consolidated[1] if d.kind == "face_mosaic"]
    frame_one_blurs = [d for d in consolidated[1] if d.kind == "localized_blur"]
    assert len(frame_one_faces) == 1
    assert frame_one_faces[0].box == main_face
    assert frame_one_blurs == [Detection(1, "localized_blur", 0.8, torso_blur)]


def test_consolidate_keeps_vertically_adjacent_face_mosaic_fragment_for_selected_subject() -> None:
    from nirmal.scanner.multi_pattern import _consolidate_shot_tracks

    main_face = Box(495, 152, 625, 315)
    upper_fragment = Box(495, 58, 593, 125)
    far_face = Box(900, 60, 1060, 220)
    regions = {
        0: (Detection(0, "face_mosaic", 0.9, main_face),),
        1: (
            Detection(1, "face_mosaic", 0.9, main_face),
            Detection(1, "face_mosaic", 0.8, upper_fragment),
            Detection(1, "face_mosaic", 0.7, far_face),
        ),
        2: (Detection(2, "face_mosaic", 0.9, main_face),),
        3: (Detection(3, "face_mosaic", 0.9, main_face),),
    }

    consolidated = _consolidate_shot_tracks(
        regions,
        frame_count=4,
        width=1280,
        height=720,
        hard_cut_frames=(),
    )

    frame_one_faces = [item.box for item in consolidated[1] if item.kind == "face_mosaic"]
    assert main_face in frame_one_faces
    assert upper_fragment in frame_one_faces
    assert far_face not in frame_one_faces


def test_scan_video_interpolates_between_sampled_anchor_boxes(monkeypatch) -> None:
    class Frame:
        def __init__(self, image: np.ndarray) -> None:
            self.image = image

        def to_ndarray(self, *, format: str) -> np.ndarray:
            assert format == "rgb24"
            return self.image

    class Stream:
        type = "video"
        index = 0

    class Container:
        streams = (Stream(),)

        def __init__(self, frames: list[Frame]) -> None:
            self.frames = frames

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def decode(self, *, streams: int):
            assert streams == 0
            return iter(self.frames)

    images = [np.full((80, 120, 3), 100, dtype=np.uint8) for _ in range(5)]
    fake_av = types.ModuleType("av")
    fake_av.open = lambda *_args, **_kwargs: Container([Frame(image) for image in images])
    monkeypatch.setitem(sys.modules, "av", fake_av)

    scanner = MultiPatternScanner(face_router=YuNetFaceRouter(Path("missing-yunet.onnx")))

    def detect(frame_index: int, _image: np.ndarray, *, threshold: float):
        assert threshold == pytest.approx(0.35)
        x0 = 10.0 if frame_index == 0 else 50.0
        return (Detection(frame_index, "mosaic_ltx", 0.9, Box(x0, 20, x0 + 20, 40)),)

    scanner.detect = detect  # type: ignore[method-assign]
    result = scanner.scan_video(
        "unused.mp4",
        sample_stride=4,
        refine_local_stride1=False,
        hard_cut_mad_threshold=1000.0,
    )

    expected = Box(30, 20, 50, 40)
    intermediate = next(d for d in result.regions[2] if d.kind == "mosaic_ltx")
    assert intermediate.box == expected
    assert _overlap(intermediate.box, (30, 20, 50, 40)) == pytest.approx(1.0)


def test_scan_video_lower_torso_bridge_uses_sampled_anchors_not_fragment_interpolation(monkeypatch) -> None:
    class Frame:
        def __init__(self, image: np.ndarray) -> None:
            self.image = image

        def to_ndarray(self, *, format: str) -> np.ndarray:
            assert format == "rgb24"
            return self.image

    class Stream:
        type = "video"
        index = 0

    class Container:
        def __init__(self, frames) -> None:
            self.frames = frames
            self.streams = [Stream()]

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def decode(self, *, streams: int):
            assert streams == 0
            return iter(self.frames)

    image = np.full((720, 1280, 3), 100, dtype=np.uint8)
    fake_av = types.ModuleType("av")
    fake_av.open = lambda *_args, **_kwargs: Container([Frame(image) for _ in range(17)])
    monkeypatch.setitem(sys.modules, "av", fake_av)

    scanner = MultiPatternScanner(face_router=YuNetFaceRouter(Path("missing-yunet.onnx")))
    torso = Box(400, 300, 750, 713)
    fragment = Box(370, 570, 512, 676)

    def detect(frame_index: int, _image: np.ndarray, *, threshold: float):
        assert threshold == pytest.approx(0.35)
        if frame_index == 8:
            return (Detection(frame_index, "localized_blur", 0.7, fragment),)
        return (Detection(frame_index, "localized_blur", 0.8, torso),)

    scanner.detect = detect  # type: ignore[method-assign]
    result = scanner.scan_video(
        "unused.mp4",
        sample_stride=8,
        refine_local_stride1=False,
        hard_cut_mad_threshold=1000.0,
    )

    assert any(item.kind == "localized_blur" and item.box == torso for item in result.regions[8])


def test_interpolate_detections_bridges_face_mosaic_and_mosaic_ltx_label_flip() -> None:
    from nirmal.scanner.multi_pattern import _interpolate_detections

    left = (Detection(368, "face_mosaic", 0.85, Box(495, 0, 808, 351)),)
    right = (Detection(376, "mosaic_ltx", 0.80, Box(495, 0, 776, 372)),)

    mid = _interpolate_detections(left, right, frame_index=372, amount=0.5)
    assert len(mid) == 1
    assert mid[0].kind == "face_mosaic"
    assert mid[0].box.x0 == pytest.approx(495.0)
    assert mid[0].box.y0 == pytest.approx(0.0)
    assert mid[0].box.x1 == pytest.approx(792.0)
    assert mid[0].box.y1 == pytest.approx(361.5)


def test_nested_mosaic_ltx_fragment_is_absorbed_into_face_mosaic(monkeypatch) -> None:
    from nirmal.scanner import multi_pattern as mp

    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    scanner = MultiPatternScanner(face_router=YuNetFaceRouter(Path("missing-yunet.onnx")), use_gpu=False)

    monkeypatch.setattr(
        mp,
        "detect_mosaic_blocks",
        lambda *_args, **_kwargs: [
            mp.MosaicCandidate(Box(495, 0, 808, 351), 33, 19, 0.82),
            mp.MosaicCandidate(Box(660, 0, 791, 73), 33, 19, 0.45),
        ],
    )
    monkeypatch.setattr(mp, "detect_localized_blur", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        scanner.face_router,
        "detect_faces",
        lambda _img, **_kwargs: [Box(495, 100, 650, 351)],
    )

    dets = scanner.detect(368, frame)
    kinds = [d.kind for d in dets]
    assert kinds == ["face_mosaic"]
    assert dets[0].box == Box(495, 0, 808, 351)
