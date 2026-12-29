"""Adapter contract and geometry unit tests for ``RfdetrResidualBlockDetector``.

These tests inject deterministic detector objects to exercise the adapter's
geometry, validation, and frame-index contracts. They do not claim or run
real RF-DETR model inference.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nirmal.core.models import SpanROI, VerificationSettings
from nirmal.api import registry
from nirmal.api.registry import ArtifactLicense, ArtifactSpec, ModelSpec
from nirmal.scanner.detector import (
    DetectorArtifact,
    DetectorGateError,
    RfdetrDetector,
    inspect_rfdetr_artifact,
)
from nirmal.scanner.types import Box, Detection
from nirmal.verifier.rfdetr import RfdetrResidualBlockDetector
from nirmal.verifier.stage import (
    CheckStatus,
    ResidualBlockDetector,
    VerificationStatus,
    verify_frame_pairs,
)


def _frame(height: int = 100, width: int = 100, value: int = 96) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def _roi(frame: int, x0: int, y0: int, x1: int, y1: int) -> SpanROI:
    return SpanROI(frame=frame, x0=x0, y0=y0, x1=x1, y1=y1)


def test_inspect_rfdetr_artifact_fails_closed_with_current_unverified_registry(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = registry.BY_ID["rfdetr-seg-medium"]
    assert model.license_status == "verified"
    assert model.license_id == "GPL-3.0-only"
    with pytest.raises(DetectorGateError, match="not found"):
        inspect_rfdetr_artifact(tmp_path)

    unverified = ModelSpec(
        model.model_id,
        model.display_name,
        model.version,
        model.required_hardware,
        tuple(
            ArtifactSpec(
                a.name,
                a.relative_path,
                a.expected_bytes,
                a.sha256,
                ArtifactLicense(None, "Unverified", "unverified", "test unverified gate"),
            )
            for a in model.artifacts
        ),
        "test unverified gate",
    )
    monkeypatch.setitem(registry.BY_ID, "rfdetr-seg-medium", unverified)
    with pytest.raises(DetectorGateError, match="license is not verified"):
        inspect_rfdetr_artifact(tmp_path)


@pytest.mark.parametrize("root_is_weights_file", [False, True])
def test_inspect_rfdetr_artifact_preserves_verified_fixture_path_resolution(
    tmp_path, monkeypatch: pytest.MonkeyPatch, root_is_weights_file: bool
) -> None:
    weights_payload = b"test-only RF-DETR weights"
    metadata_payload = (
        b'{"model_name":"RFDETRSegMedium","rfdetr_version":"fixture-version",'
        b'"args":{"class_names":["mosaic","face_mosaic"],"resolution":384}}'
    )
    artifact_license = ArtifactLicense(
        "fixture-license", "Fixture-only license", "verified", "test-only injected evidence"
    )
    weights_path = tmp_path / "v4" / "detector.safetensors"
    metadata_path = weights_path.parent / "detector.json"
    weights_path.parent.mkdir()
    weights_path.write_bytes(weights_payload)
    metadata_path.write_bytes(metadata_payload)
    model = ModelSpec(
        "rfdetr-seg-medium",
        "RF-DETR Seg Medium test fixture",
        "fixture",
        None,
        (
            ArtifactSpec(
                "detector.safetensors",
                "v4/detector.safetensors",
                len(weights_payload),
                hashlib.sha256(weights_payload).hexdigest(),
                artifact_license,
            ),
            ArtifactSpec(
                "detector.json",
                "v4/detector.json",
                len(metadata_payload),
                hashlib.sha256(metadata_payload).hexdigest(),
                artifact_license,
            ),
        ),
        "test-only injected registry row",
    )
    monkeypatch.setitem(registry.BY_ID, "rfdetr-seg-medium", model)

    artifact = inspect_rfdetr_artifact(weights_path if root_is_weights_file else tmp_path)

    assert artifact.weights_path == str(weights_path.resolve())
    assert artifact.metadata_path == str(metadata_path.resolve())
    assert artifact.class_names == ("mosaic", "face_mosaic")
    assert artifact.resolution == 384
    assert artifact.trained_with_rfdetr == "fixture-version"
    assert artifact.license_id == "fixture-license"


class _InjectedDetector:
    """Test-only adapter stub returning preconfigured detection payloads."""

    def __init__(
        self,
        payload_by_frame: dict[int, Any] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.payload_by_frame = payload_by_frame or {}
        self.error = error
        self.calls: list[tuple[int, float, str]] = []

    def detect(
        self,
        frame_index: int,
        image_rgb: Any,
        *,
        threshold: float = 0.35,
        prior_demosaic_sensitivity: str = "normal",
    ) -> Any:
        self.calls.append((frame_index, threshold, prior_demosaic_sensitivity))
        if self.error is not None:
            raise self.error
        return self.payload_by_frame.get(frame_index, ())


def test_constructor_and_load_verified_fail_closed(tmp_path) -> None:
    with pytest.raises(TypeError, match="callable detect"):
        RfdetrResidualBlockDetector(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threshold"):
        RfdetrResidualBlockDetector(_InjectedDetector(), threshold=1.1)
    with pytest.raises(ValueError, match="threshold"):
        RfdetrResidualBlockDetector(_InjectedDetector(), threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prior_demosaic_sensitivity"):
        RfdetrResidualBlockDetector(_InjectedDetector(), prior_demosaic_sensitivity="extreme")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_kinds"):
        RfdetrResidualBlockDetector(_InjectedDetector(), include_kinds=())
    with pytest.raises(ValueError, match="include_kinds"):
        RfdetrResidualBlockDetector(_InjectedDetector(), include_kinds=("clean_passthrough",))  # type: ignore[arg-type]

    # Empty weights root must fail closed via RfdetrDetector.load_verified.
    with pytest.raises(DetectorGateError):
        RfdetrResidualBlockDetector.load_verified(tmp_path, device="cpu")


def test_union_area_fraction_full_frame_when_no_rois() -> None:
    # Two overlapping 20x20 boxes: [10,30)x[10,30) and [20,40)x[10,30).
    # Exact union is [10,40)x[10,30) = 600 px^2 on a 100x100 frame => 0.06.
    boxes = [
        Detection(0, "mosaic_ltx", 0.9, Box(10.0, 10.0, 30.0, 30.0)),
        Detection(0, "mosaic_ltx", 0.8, Box(20.0, 10.0, 40.0, 30.0)),
    ]
    adapter_a = RfdetrResidualBlockDetector(_InjectedDetector({0: boxes}))
    adapter_b = RfdetrResidualBlockDetector(_InjectedDetector({0: list(reversed(boxes))}))

    frac_a = adapter_a.residual_fraction(_frame(), frame_index=0, rois=())
    frac_b = adapter_b.residual_fraction(_frame(), frame_index=0, rois=())

    assert frac_a == pytest.approx(0.06, abs=1e-12)
    assert frac_a == frac_b


def test_union_area_fraction_over_overlapping_rois_and_partial_clip() -> None:
    # ROIs: [0,20)x[0,20) and [10,30)x[0,20) => ROI union = [0,30)x[0,20) = 600 px^2.
    # Detection crosses both ROI edge and negative frame boundary:
    #   [-5, 15) x [0, 10) clamped to frame => [0, 15) x [0, 10) = 150 px^2.
    # Overlapping detection [5, 25) x [0, 10) intersects ROI union in [5, 25) x [0, 10).
    # Union of clipped boxes = [0, 25) x [0, 10) = 250 px^2 => 250 / 600.
    # Detection [50, 70) x [50, 70) is outside ROIs and contributes 0.
    detections = (
        Detection(7, "mosaic_ltx", 0.9, Box(-5.0, 0.0, 15.0, 10.0)),
        Detection(7, "mosaic_ltx", 0.8, Box(5.0, 0.0, 25.0, 10.0)),
        Detection(7, "mosaic_ltx", 0.95, Box(50.0, 50.0, 70.0, 70.0)),
    )
    adapter = RfdetrResidualBlockDetector(_InjectedDetector({7: detections}))
    rois = (_roi(7, 10, 0, 30, 20), _roi(7, 0, 0, 20, 20))

    fraction = adapter.residual_fraction(_frame(), frame_index=7, rois=rois)

    assert fraction == pytest.approx(250.0 / 600.0, abs=1e-12)


def test_float_boxes_and_duplicate_regions_are_exact_and_order_independent() -> None:
    # ROI [10, 20) x [10, 20) => area 100.
    # Float box [10.5, 15.5) x [10.5, 14.5) => area 20.
    # Overlapping box [12.5, 16.5) x [11.5, 14.5) adds [15.5, 16.5) x [11.5, 14.5) = 3.
    # Total union = 23 => fraction = 0.23.
    detections = (
        Detection(3, "mosaic_ltx", 0.7, Box(10.5, 10.5, 15.5, 14.5)),
        Detection(3, "mosaic_ltx", 0.75, Box(12.5, 11.5, 16.5, 14.5)),
    )
    rois = (_roi(3, 10, 10, 20, 20), _roi(3, 10, 10, 20, 20))
    adapter = RfdetrResidualBlockDetector(_InjectedDetector({3: detections}))

    assert adapter.residual_fraction(_frame(40, 40), frame_index=3, rois=rois) == pytest.approx(
        0.23, abs=1e-12
    )


def test_include_kinds_and_threshold_filtering() -> None:
    detections = (
        Detection(1, "mosaic_ltx", 0.30, Box(0, 0, 10, 10)),
        Detection(1, "prior_demosaic_rescue", 0.90, Box(0, 0, 20, 20)),
    )
    backend = _InjectedDetector({1: detections})
    mosaic_only = RfdetrResidualBlockDetector(backend, threshold=0.35)
    both_kinds = RfdetrResidualBlockDetector(
        backend,
        threshold=0.35,
        prior_demosaic_sensitivity="high",
        include_kinds=("mosaic_ltx", "prior_demosaic_rescue"),
    )

    assert mosaic_only.residual_fraction(_frame(), frame_index=1) == 0.0
    assert both_kinds.residual_fraction(_frame(), frame_index=1) == pytest.approx(0.04, abs=1e-12)
    assert backend.calls == [(1, 0.35, "normal"), (1, 0.35, "high")]


@pytest.mark.parametrize(
    "bad_detection",
    [
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=float("nan"), box=Box(0, 0, 10, 10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=float("inf"), box=Box(0, 0, 10, 10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=-0.01, box=Box(0, 0, 10, 10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=1.01, box=Box(0, 0, 10, 10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=True, box=Box(0, 0, 10, 10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=0.9, box=None),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=0.9, box=SimpleNamespace(x0=10, y0=0, x1=5, y1=10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=0.9, box=SimpleNamespace(x0=10, y0=0, x1=10, y1=10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=0.9, box=SimpleNamespace(x0=0, y0=float("nan"), x1=10, y1=10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=0.9, box=SimpleNamespace(x0=0, y0=0, x1=float("inf"), y1=10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=0.9, box=SimpleNamespace(x0=False, y0=0, x1=10, y1=10)),
        SimpleNamespace(frame_index=0, kind="mosaic_ltx", score=0.9, box=Box(120, 120, 140, 140)),
        SimpleNamespace(frame_index=0, kind="clean_passthrough", score=0.9, box=Box(0, 0, 10, 10)),
        SimpleNamespace(frame_index=1, kind="mosaic_ltx", score=0.9, box=Box(0, 0, 10, 10)),
        SimpleNamespace(frame_index=True, kind="mosaic_ltx", score=0.9, box=Box(0, 0, 10, 10)),
    ],
)
def test_rejects_invalid_detection_scores_boxes_kinds_and_frame_index(bad_detection) -> None:
    adapter = RfdetrResidualBlockDetector(_InjectedDetector({0: (bad_detection,)}))

    with pytest.raises(ValueError):
        adapter.residual_fraction(_frame(), frame_index=0)


def test_rejects_roi_frame_mismatch_and_out_of_bounds() -> None:
    adapter = RfdetrResidualBlockDetector(_InjectedDetector())

    with pytest.raises(ValueError, match="does not match"):
        adapter.residual_fraction(_frame(), frame_index=5, rois=(_roi(4, 0, 0, 10, 10),))
    with pytest.raises(ValueError, match="exceeds the RGB frame bounds"):
        adapter.residual_fraction(_frame(32, 32), frame_index=5, rois=(_roi(5, 0, 0, 33, 10),))
    with pytest.raises(ValueError, match="frame_index"):
        adapter.residual_fraction(_frame(), frame_index=-1)
    with pytest.raises(ValueError, match="frame_index"):
        adapter.residual_fraction(_frame(), frame_index=True)  # type: ignore[arg-type]


def test_wraps_real_rfdetr_detector_api_without_fake_network() -> None:
    # Exercise RfdetrDetector's actual prediction-parsing path with an injected
    # model object to verify end-to-end API compatibility (no weights loaded).
    artifact = DetectorArtifact(
        weights_path="weights.safetensors",
        metadata_path="detector.json",
        weights_sha256="0" * 64,
        metadata_sha256="1" * 64,
        class_names=("mosaic",),
        resolution=384,
        trained_with_rfdetr="1.9.4",
        license_id="gpl-3.0-only",
    )

    class _RawModel:
        def predict(self, image, *, threshold, include_source_image):
            assert include_source_image is False
            assert threshold == 0.4
            return SimpleNamespace(
                xyxy=[[10, 10, 30, 30]],
                confidence=[0.85],
                class_id=[0],
            )

    rfdetr = RfdetrDetector(artifact, _RawModel())
    adapter: ResidualBlockDetector = RfdetrResidualBlockDetector(rfdetr, threshold=0.4)

    assert adapter.residual_fraction(
        _frame(100, 100),
        frame_index=4,
        rois=(_roi(4, 10, 10, 50, 50),),
    ) == pytest.approx(400.0 / 1600.0, abs=1e-12)
    assert adapter.artifact == artifact  # type: ignore[attr-defined]


def test_verify_frame_pairs_keeps_frame_index_contract_and_fails_closed() -> None:
    frames = [_frame(32, 32), _frame(32, 32)]
    rois = [_roi(10, 4, 4, 24, 24), _roi(11, 4, 4, 24, 24)]
    good_backend = _InjectedDetector(
        {
            10: (),
            11: (Detection(11, "mosaic_ltx", 0.8, Box(4, 4, 14, 14)),),  # 100 / 400 = 0.25
        }
    )
    adapter = RfdetrResidualBlockDetector(good_backend)

    result = verify_frame_pairs(
        frames,
        frames,
        detector=adapter,
        rois=rois,
        start_frame=10,
        settings=VerificationSettings(residual_block_threshold=0.15, minimum_sharpness_gain=0.0),
    )

    assert [call[0] for call in good_backend.calls] == [10, 11]
    assert result.metrics["residual_mosaic_fraction"].status is CheckStatus.FAIL
    assert result.metrics["residual_mosaic_fraction"].value == pytest.approx(0.25, abs=1e-12)
    assert result.status is VerificationStatus.FAIL
    assert result.retry.recommended is True

    failing_adapter = RfdetrResidualBlockDetector(
        _InjectedDetector(error=DetectorGateError("missing verified weights"))
    )
    unavailable = verify_frame_pairs(
        frames,
        frames,
        detector=failing_adapter,
        rois=rois,
        start_frame=10,
        settings=VerificationSettings(minimum_sharpness_gain=0.0),
    )

    assert unavailable.metrics["residual_mosaic_fraction"].status is CheckStatus.UNAVAILABLE
    assert unavailable.status is VerificationStatus.UNAVAILABLE
    assert unavailable.retry.recommended is False
