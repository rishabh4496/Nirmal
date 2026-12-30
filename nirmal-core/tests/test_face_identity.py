from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nirmal.engines.face_identity import (
    ARCFACE_112_TEMPLATE,
    DetectedFace,
    FaceIdentityConfig,
    FaceIdentityLocker,
    estimate_similarity_transform,
    inverse_warp_face_5pt,
    select_self_reference_anchor,
    warp_face_5pt,
    yaw_blend_weight,
)


def test_umeyama_transform_round_trips_five_points_below_one_tenth_nanopixel() -> None:
    source = np.asarray(
        [(13.2, 19.1), (77.4, 17.8), (45.0, 53.7), (20.2, 91.3), (72.6, 90.4)],
        dtype=np.float64,
    )
    theta = math.radians(17.3)
    linear = 1.71 * np.asarray(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    expected = np.column_stack((linear, np.asarray((112.3, -8.4))))
    destination = source @ linear.T + expected[:, 2]

    actual = estimate_similarity_transform(source, destination)
    restored = estimate_similarity_transform(destination, source)
    forward_error = np.max(np.abs(source @ actual[:, :2].T + actual[:, 2] - destination))
    round_trip = source @ actual[:, :2].T + actual[:, 2]
    round_trip = round_trip @ restored[:, :2].T + restored[:, 2]

    assert np.allclose(actual, expected, atol=1e-12)
    assert forward_error < 1e-10
    assert np.max(np.abs(round_trip - source)) < 1e-10


def test_face_warp_and_inverse_preserve_geometry_and_return_expected_size() -> None:
    frame = np.zeros((160, 180, 3), dtype=np.uint8)
    frame[30:130, 40:140] = (80, 135, 190)
    landmarks = ARCFACE_112_TEMPLATE * 0.72 + np.asarray((41.0, 27.0))

    aligned, transform = warp_face_5pt(
        frame,
        landmarks,
        "arcface112",
        return_transform=True,
    )
    restored = inverse_warp_face_5pt(aligned, transform, frame.shape)

    assert aligned.shape == (112, 112, 3)
    assert restored.shape == frame.shape
    mapped = landmarks @ transform[:, :2].T + transform[:, 2]
    assert np.max(np.abs(mapped - ARCFACE_112_TEMPLATE)) < 1e-10


@pytest.mark.parametrize(
    ("yaw", "expected"),
    [(0.0, 1.0), (35.0, 1.0), (51.5, 0.5), (68.0, 0.0), (78.0, 0.0)],
)
def test_yaw_weight_has_full_plateau_cosine_taper_and_zero_tail(yaw: float, expected: float) -> None:
    assert yaw_blend_weight(yaw) == pytest.approx(expected, abs=1e-7)
    assert yaw_blend_weight(-yaw) == pytest.approx(expected, abs=1e-7)


def test_yunet_stride_heads_decode_box_landmarks_and_score() -> None:
    names: list[str] = []
    values: list[np.ndarray] = []
    selected = 20 * 80 + 30
    for stride, grid in ((8, 80), (16, 40), (32, 20)):
        count = grid * grid
        cls = np.zeros((1, count, 1), dtype=np.float32)
        obj = np.zeros_like(cls)
        bbox = np.zeros((1, count, 4), dtype=np.float32)
        kps = np.zeros((1, count, 10), dtype=np.float32)
        if stride == 8:
            cls[0, selected, 0] = 0.9
            obj[0, selected, 0] = 0.95
            bbox[0, selected] = (0.5, 0.5, math.log(10.0), math.log(12.0))
            kps[0, selected] = (3.0, 4.0, 7.0, 4.0, 5.0, 7.0, 3.5, 10.0, 6.5, 10.0)
        for suffix, output in (("cls", cls), ("obj", obj), ("bbox", bbox), ("kps", kps)):
            names.append(f"{suffix}_{stride}")
            values.append(output)

    from nirmal.engines.face_identity import decode_yunet_outputs

    faces = decode_yunet_outputs(names, values, score_threshold=0.60)

    assert len(faces) == 1
    face = faces[0]
    assert face.score == pytest.approx(math.sqrt(0.855))
    assert face.box == pytest.approx((204.0, 116.0, 284.0, 212.0))
    assert face.landmarks_5pt[0] == pytest.approx((264.0, 192.0))
    assert face.face_size_px == pytest.approx(96.0)


class _AnchorDetector:
    def __init__(self, face: DetectedFace) -> None:
        self.face = face

    def detect_all(self, image: np.ndarray, *, color_order: str = "BGR") -> list[DetectedFace]:
        return [self.face]


class _SequenceEmbedder:
    def __init__(self, values: list[np.ndarray]) -> None:
        self.values = values
        self.index = 0

    def embed(self, aligned_rgb: np.ndarray, *, already_aligned: bool = True) -> np.ndarray:
        value = self.values[self.index]
        self.index += 1
        return value


def test_self_anchor_picks_medoid_of_cosine_cluster() -> None:
    face = DetectedFace(
        box=(20.0, 20.0, 180.0, 180.0),
        score=0.96,
        landmarks_5pt=ARCFACE_112_TEMPLATE.astype(np.float32) + np.asarray((20.0, 25.0)),
        yaw_estimate_deg=4.0,
        face_size_px=160.0,
    )
    embedder = _SequenceEmbedder(
        [
            np.asarray((1.0, 0.0, 0.0)),
            np.asarray((0.95, 0.10, 0.0)),
            np.asarray((0.0, 0.0, 1.0)),
        ]
    )
    frames = [np.full((220, 220, 3), value, dtype=np.uint8) for value in (30, 70, 120)]

    anchor = select_self_reference_anchor(frames, _AnchorDetector(face), embedder)

    assert anchor.source_mode == "self_anchor"
    assert anchor.confidence == "normal"
    assert anchor.anchor_count == 2
    assert anchor.anchor_frame_index in (0, 1)
    assert np.linalg.norm(anchor.embedding) == pytest.approx(1.0)


def test_license_opt_in_is_checked_before_loading_identity_models() -> None:
    with pytest.raises(PermissionError, match="ResearchRAIL/non-commercial"):
        FaceIdentityLocker(FaceIdentityConfig(swapper_backend="hyperswap_1a_256"))


class _NoFaceDetector:
    def detect_all(self, image: np.ndarray, *, color_order: str = "BGR") -> list[DetectedFace]:
        return []


def test_no_detection_returns_frame_without_any_pixel_changes() -> None:
    locker = FaceIdentityLocker(
        FaceIdentityConfig(restore_aligned_faces=False),
        detector=_NoFaceDetector(),
    )
    frame = np.random.default_rng(13).integers(0, 256, (91, 117, 3), dtype=np.uint8)

    result = locker.process_frame(frame, frame_index=0)

    assert result is not frame
    assert np.array_equal(result, frame)
    locker.close()


def test_real_yunet_cpu_blank_frame_smoke_when_model_is_present() -> None:
    model_path = Path(r"F:\Nirmal\nirmal-core\models\restoration\specialists\face_detection_yunet_2023mar.onnx")
    if not model_path.is_file():
        pytest.skip("The local YuNet ONNX model is not present.")
    from nirmal.engines.face_identity import YuNet5PtDetector

    with YuNet5PtDetector(model_path) as detector:
        faces = detector.detect_all(np.zeros((640, 640, 3), dtype=np.uint8), color_order="BGR")
    assert faces == []
