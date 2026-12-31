from __future__ import annotations

import math
import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

import nirmal.engines.face_identity as face_identity
from nirmal.engines.face_identity import (
    ARCFACE_112_TEMPLATE,
    ArcFaceEmbedder,
    DetectedFace,
    FaceIdentityConfig,
    FaceIdentityLocker,
    OnnxFaceSwapper,
    XSegOcclusionMasker,
    YuNet5PtDetector,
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


def test_injected_swapper_requires_non_commercial_license_opt_in() -> None:
    with pytest.raises(PermissionError, match="ResearchRAIL/non-commercial"):
        FaceIdentityLocker(
            FaceIdentityConfig(swapper_backend="off"),
            detector=_NoFaceDetector(),
            swapper=object(),
        )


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

    with YuNet5PtDetector(model_path, providers=("CPUExecutionProvider",)) as detector:
        faces = detector.detect_all(np.zeros((640, 640, 3), dtype=np.uint8), color_order="BGR")
    assert faces == []


def _specialist_model(name: str) -> Path:
    path = Path(r"F:\Nirmal\nirmal-core\models\restoration\specialists") / name
    if not path.is_file():
        pytest.skip(f"The local {name} model is not present.")
    return path


def test_default_onnx_providers_select_cuda_only_when_runtime_supports_it(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert face_identity._default_onnx_providers("auto") == ("CUDAExecutionProvider", "CPUExecutionProvider")
    assert face_identity._default_onnx_providers("cuda") == ("CUDAExecutionProvider", "CPUExecutionProvider")
    assert face_identity._default_onnx_providers("cpu") == ("CPUExecutionProvider",)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    caplog.set_level(logging.WARNING, logger=face_identity.__name__)
    assert face_identity._default_onnx_providers("auto") == ("CPUExecutionProvider",)
    assert any("CPU fallback" in record.message for record in caplog.records)
    with pytest.raises(RuntimeError, match="CUDA"):
        face_identity._default_onnx_providers("cuda")


def test_onnx_session_retries_cpu_after_cuda_provider_initialization_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ort = pytest.importorskip("onnxruntime")
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"test")
    events: list[tuple[str, tuple[str, ...]]] = []

    class Session:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    def construct(path: str, *, providers: list[str]) -> Session:
        del path
        events.append(("session", tuple(providers)))
        if "CUDAExecutionProvider" in providers:
            raise RuntimeError("CUDA provider failed to initialize")
        return Session()

    monkeypatch.setattr(ort, "InferenceSession", construct)
    monkeypatch.setattr(face_identity, "_default_onnx_providers", lambda device="auto": (
        "CUDAExecutionProvider", "CPUExecutionProvider"
    ))
    monkeypatch.setattr(face_identity, "_ensure_ort_cuda_dlls", lambda: events.append(("preload", ())))

    session = face_identity._make_onnx_session(model_path)

    assert session.get_providers() == ["CPUExecutionProvider"]
    assert events == [
        ("preload", ()),
        ("session", ("CUDAExecutionProvider", "CPUExecutionProvider")),
        ("session", ("CPUExecutionProvider",)),
    ]


def test_onnx_session_does_not_hide_explicit_cuda_initialization_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ort = pytest.importorskip("onnxruntime")
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"test")
    requested: list[tuple[str, ...]] = []

    def construct(path: str, *, providers: list[str]):
        del path
        requested.append(tuple(providers))
        raise RuntimeError("CUDA provider failed to initialize")

    monkeypatch.setattr(ort, "InferenceSession", construct)
    monkeypatch.setattr(
        face_identity,
        "_default_onnx_providers",
        lambda device="auto": ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    monkeypatch.setattr(face_identity, "_ensure_ort_cuda_dlls", lambda: None)

    with pytest.raises(RuntimeError, match="CUDA"):
        face_identity._make_onnx_session(model_path, device="cuda")

    assert requested == [("CUDAExecutionProvider", "CPUExecutionProvider")]


def test_onnx_session_rejects_silent_cpu_provider_downgrade_for_explicit_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ort = pytest.importorskip("onnxruntime")
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"test")

    class CpuSession:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(ort, "InferenceSession", lambda path, *, providers: CpuSession())
    monkeypatch.setattr(
        face_identity,
        "_default_onnx_providers",
        lambda device="auto": ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    monkeypatch.setattr(face_identity, "_ensure_ort_cuda_dlls", lambda: None)

    with pytest.raises(RuntimeError, match="CUDA"):
        face_identity._make_onnx_session(model_path, device="cuda")


def test_affine_warp_requires_explicit_cuda_and_warns_before_auto_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    transform = np.eye(3, dtype=np.float64)

    with pytest.raises(RuntimeError, match="CUDA"):
        face_identity._affine_warp(image, transform, (4, 4), order=1, cval=0.0, device="cuda")

    caplog.set_level(logging.WARNING, logger=face_identity.__name__)
    automatic = face_identity._affine_warp(image, transform, (4, 4), order=1, cval=0.0, device="auto")
    assert np.array_equal(automatic, image)
    assert any("CPU" in record.message and "fallback" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    ("model_type", "filename"),
    [
        (YuNet5PtDetector, "face_detection_yunet_2023mar.onnx"),
        (ArcFaceEmbedder, "arcface_w600k_r50.onnx"),
        (OnnxFaceSwapper, "hyperswap_1a_256.onnx"),
        (XSegOcclusionMasker, "xseg_3.onnx"),
    ],
)
def test_real_face_identity_models_activate_cuda_provider_when_available(model_type: type, filename: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    model = model_type(_specialist_model(filename))
    try:
        assert "CUDAExecutionProvider" in model.active_providers
    finally:
        model.close()


def test_explicit_cpu_provider_override_is_respected() -> None:
    model = YuNet5PtDetector(_specialist_model("face_detection_yunet_2023mar.onnx"), providers=("CPUExecutionProvider",))
    try:
        assert model.active_providers == ("CPUExecutionProvider",)
    finally:
        model.close()


def test_onnx_wrapper_close_releases_session_and_cuda_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    class ValueInfo:
        name = "input"
        shape = [1, 3, 112, 112]
        type = "tensor(float)"

    class OutputInfo:
        name = "embedding"
        shape = [1, 512]

    class Session:
        def get_inputs(self) -> list[ValueInfo]:
            return [ValueInfo()]

        def get_outputs(self) -> list[OutputInfo]:
            return [OutputInfo()]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    released: list[bool] = []
    monkeypatch.setattr(face_identity, "_release_cuda_allocations", lambda: released.append(True))
    model = ArcFaceEmbedder(session=Session())
    model.close()

    assert model._session is None
    assert released == [True]


@pytest.mark.parametrize("image_kind", ["smooth", "structured"])
def test_cuda_face_warps_match_scipy_cpu_within_one_and_a_half_pixels(image_kind: str) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    yy, xx = np.mgrid[:180, :200]
    image = np.stack((38 + xx * 0.55, 45 + yy * 0.72, 67 + (xx + yy) * 0.31), axis=2)
    if image_kind == "structured":
        face = ((xx - 100) / 55) ** 2 + ((yy - 92) / 72) ** 2 < 1
        image[face] = np.stack((155 + xx[face] * 0.12, 112 + yy[face] * 0.20, 88 + xx[face] * 0.08), axis=1)
        for eye_x in (82, 118):
            image[((xx - eye_x) ** 2 + (yy - 74) ** 2) < 6**2] = (27, 31, 36)
        image[((xx - 100) ** 2 + (yy - 94) ** 2) < 4**2] = (190, 100, 70)
        image[(np.abs(yy - 126) < 2) & (np.abs(xx - 100) < 22)] = (75, 28, 40)
    image = np.clip(image, 0, 255).astype(np.uint8)
    landmarks = ARCFACE_112_TEMPLATE * 1.25 + np.asarray((30.0, 22.0))

    cpu_aligned, transform = warp_face_5pt(image, landmarks, "arcface112", device="cpu", return_transform=True)
    gpu_aligned, gpu_transform = warp_face_5pt(image, landmarks, "arcface112", device="cuda", return_transform=True)
    cpu_restored = inverse_warp_face_5pt(cpu_aligned, transform, image.shape, device="cpu")
    gpu_restored = inverse_warp_face_5pt(cpu_aligned, transform, image.shape, device="cuda")

    assert gpu_aligned.shape == cpu_aligned.shape == (112, 112, 3)
    assert gpu_aligned.dtype == cpu_aligned.dtype == np.uint8
    assert gpu_restored.shape == cpu_restored.shape == image.shape
    assert gpu_restored.dtype == cpu_restored.dtype == np.uint8
    assert np.max(np.abs(transform - gpu_transform)) < 1e-10
    assert np.abs(gpu_aligned.astype(np.float32) - cpu_aligned).mean() < 1.5
    assert np.abs(gpu_restored.astype(np.float32) - cpu_restored).mean() < 1.5


@pytest.mark.parametrize("order", [1, 3])
def test_cuda_affine_warp_preserves_nonzero_constant_border(order: int) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    image = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    landmarks = ARCFACE_112_TEMPLATE * 2.2 + np.asarray((-8.0, -11.0))
    cpu = warp_face_5pt(image, landmarks, "arcface112", cval=37, order=order, device="cpu")
    gpu = warp_face_5pt(image, landmarks, "arcface112", cval=37, order=order, device="cuda")
    assert gpu.dtype == cpu.dtype == np.uint8
    assert np.abs(gpu.astype(np.float32) - cpu).mean() < 1.5


def test_stray_refine_methods_are_removed_and_locker_refine_still_works() -> None:
    assert "refine" not in YuNet5PtDetector.__dict__
    assert "refine" not in ArcFaceEmbedder.__dict__
    assert "refine" not in OnnxFaceSwapper.__dict__
    assert "refine" not in XSegOcclusionMasker.__dict__
    assert callable(FaceIdentityLocker.refine)
    locker = FaceIdentityLocker(FaceIdentityConfig(restore_aligned_faces=False), detector=_NoFaceDetector())
    frame = np.full((40, 50, 3), 31, dtype=np.uint8)
    try:
        result = locker.refine([frame])
    finally:
        locker.close()
    assert len(result) == 1 and np.array_equal(result[0], frame)


def test_locker_diagnostics_include_active_onnx_providers() -> None:
    class DetectorWithProviders(_NoFaceDetector):
        active_providers = ("CUDAExecutionProvider", "CPUExecutionProvider")

    locker = FaceIdentityLocker(
        FaceIdentityConfig(restore_aligned_faces=False), detector=DetectorWithProviders()
    )
    try:
        assert locker.diagnostics["active_providers"] == {
            "detector": ("CUDAExecutionProvider", "CPUExecutionProvider")
        }
    finally:
        locker.close()


def test_real_cuda_pass2_component_timing_is_reported() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    frame = np.full((720, 1280, 3), 96, dtype=np.uint8)
    aligned = np.full((112, 112, 3), (91, 121, 153), dtype=np.uint8)
    landmarks = ARCFACE_112_TEMPLATE * 2.0 + np.asarray((280.0, 150.0))

    def measure(run: Callable[[], object]) -> float:
        run()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(3):
            run()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - started) * 1000.0 / 3.0

    with YuNet5PtDetector(_specialist_model("face_detection_yunet_2023mar.onnx")) as detector:
        yunet_ms = measure(lambda: detector.detect_all(frame))
    with ArcFaceEmbedder(_specialist_model("arcface_w600k_r50.onnx")) as embedder:
        embedding = embedder.embed(aligned, already_aligned=True)
        arcface_ms = measure(lambda: embedder.embed(aligned, already_aligned=True))
    with OnnxFaceSwapper(_specialist_model("hyperswap_1a_256.onnx")) as swapper:
        aligned_256 = np.full((256, 256, 3), 96, dtype=np.uint8)
        hyperswap_ms = measure(lambda: swapper.swap(aligned_256, embedding))
    with XSegOcclusionMasker(_specialist_model("xseg_3.onnx")) as xseg:
        xseg_ms = measure(lambda: xseg.mask(aligned_256))
    def gpu_warp_bundle() -> None:
        aligned_112, transform = warp_face_5pt(
            frame, landmarks, "arcface112", device="cuda", return_transform=True
        )
        warp_face_5pt(frame, landmarks, "hyperswap256", device="cuda")
        warp_face_5pt(frame, landmarks, "ffhq512", device="cuda")
        inverse_warp_face_5pt(aligned_112, transform, frame.shape, device="cuda")
        inverse_warp_face_5pt(
            np.ones((112, 112), dtype=np.float32), transform, frame.shape, order=1, device="cuda"
        )

    gpu_warp_ms = measure(gpu_warp_bundle)

    print(
        "PASS2_TIMING_MS_PER_FRAME "
        f"YuNet={yunet_ms:.3f} ArcFace={arcface_ms:.3f} HyperSwap={hyperswap_ms:.3f} "
        f"XSeg={xseg_ms:.3f} GPU_warps={gpu_warp_ms:.3f}"
    )
