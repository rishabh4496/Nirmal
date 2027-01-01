from __future__ import annotations

import numpy as np
import pytest

from nirmal.api.jobs import ScanJobDispatcher, _verification_result_from_json
from nirmal.core.models import SpanROI, VerificationSettings
from nirmal.verifier import CheckStatus, VerificationStatus, verify_frame_pairs


def _roi(frame: int, *, x0: int = 4, y0: int = 4, x1: int = 28, y1: int = 28) -> SpanROI:
    return SpanROI(frame=frame, x0=x0, y0=y0, x1=x1, y1=y1)


def test_rejects_non_rgb_and_out_of_range_frames() -> None:
    gray = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        verify_frame_pairs([gray], [gray])

    out_of_range = np.full((32, 32, 3), 256, dtype=np.uint16)
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        verify_frame_pairs([out_of_range], [out_of_range])


def test_sharpness_metric_increases_for_added_high_frequency_detail() -> None:
    source = np.full((32, 32, 3), 128, dtype=np.uint8)
    checker = (np.indices((32, 32)).sum(axis=0) % 2 * 255).astype(np.uint8)
    restored = np.repeat(checker[..., None], 3, axis=2)
    settings = VerificationSettings(minimum_sharpness_gain=0.0)

    result = verify_frame_pairs(
        [source, source],
        [restored, restored],
        rois=[_roi(0), _roi(1)],
        settings=settings,
    )

    assert result.metrics["sharpness_gain"].status is CheckStatus.PASS
    assert result.metrics["sharpness_gain"].value is not None
    assert result.metrics["sharpness_gain"].value > 0.0


def test_prior_demosaic_repeat_fails_sharpness_gate() -> None:
    class NoResidual:
        def residual_fraction(self, frame_rgb, *, frame_index, rois):
            return 0.0

    y, x = np.indices((32, 32))
    texture = ((x * 13 + y * 29 + (x * y) % 17) % 256).astype(np.uint8)
    blurry_source = np.repeat(texture[..., None], 3, axis=2)
    result = verify_frame_pairs(
        [blurry_source, blurry_source.copy()],
        [blurry_source.copy(), blurry_source.copy()],
        detector=NoResidual(),  # type: ignore[arg-type]
        rois=[_roi(0), _roi(1)],
        span_kind="prior_demosaic_rescue",
        settings=VerificationSettings(minimum_sharpness_gain=0.10),
    )

    assert result.metrics["sharpness_gain"].value == pytest.approx(0.0)
    assert result.metrics["sharpness_gain"].status is CheckStatus.FAIL
    assert result.status is VerificationStatus.FAIL
    assert result.retry.recommended is True


def test_missing_residual_detector_returns_unavailable() -> None:
    frames = [np.full((32, 32, 3), 64, dtype=np.uint8) for _ in range(2)]
    result = verify_frame_pairs(
        frames,
        frames,
        rois=[_roi(0), _roi(1)],
        settings=VerificationSettings(minimum_sharpness_gain=0.0),
    )

    assert result.metrics["residual_mosaic_fraction"].status is CheckStatus.UNAVAILABLE
    assert result.status is VerificationStatus.UNAVAILABLE
    assert not result.retry.recommended


def test_verification_never_passes_without_a_completed_residual_check() -> None:
    frames = [np.full((32, 32, 3), 96, dtype=np.uint8) for _ in range(2)]
    result = verify_frame_pairs(
        frames,
        frames,
        rois=[_roi(0), _roi(1)],
        settings=VerificationSettings(minimum_sharpness_gain=0.0),
    )

    assert all(
        result.metrics[name].status is CheckStatus.PASS
        for name in ("sharpness_gain", "temporal_excess", "seam_edge_excess")
    )
    assert result.metrics["residual_mosaic_fraction"].status is CheckStatus.UNAVAILABLE
    assert result.status is VerificationStatus.UNAVAILABLE
    assert result.status is not VerificationStatus.PASS


def test_temporal_and_seam_checks_are_reported_for_paired_roi_frames() -> None:
    source = np.full((32, 32, 3), 96, dtype=np.uint8)
    restored = source.copy()
    result = verify_frame_pairs(
        [source, source.copy()],
        [restored, restored.copy()],
        rois=[_roi(0), _roi(1)],
        settings=VerificationSettings(minimum_sharpness_gain=0.0),
    )

    assert result.metrics["temporal_excess"].status is CheckStatus.PASS
    assert result.metrics["temporal_excess"].value == 0.0
    assert result.metrics["seam_edge_excess"].status is CheckStatus.PASS
    assert result.metrics["seam_edge_excess"].value == 0.0


def test_durable_verification_round_trip_preserves_source_and_absolute_range() -> None:
    class NoResidual:
        def residual_fraction(self, frame_rgb, *, frame_index, rois):
            return 0.0

    frame = np.full((32, 32, 3), 96, dtype=np.uint8)
    result = verify_frame_pairs(
        [frame, frame.copy()],
        [frame.copy(), frame.copy()],
        detector=NoResidual(),  # type: ignore[arg-type]
        rois=[_roi(12), _roi(13)],
        start_frame=12,
        source_sha256="a" * 64,
        settings=VerificationSettings(minimum_sharpness_gain=0.0),
    )
    serialized = ScanJobDispatcher._verification_json(result)

    restored = _verification_result_from_json(serialized)

    assert restored == result
    assert restored.start_frame == 12
    assert restored.end_frame == 13
    assert restored.source_sha256 == "a" * 64


@pytest.mark.parametrize(
    "field,value",
    [
        ("frame_count", True),
        ("start_frame", True),
        ("source_sha256", None),
        ("thresholds_calibrated", "false"),
    ],
)
def test_durable_verification_rejects_coerced_or_missing_identity_fields(field, value) -> None:
    class NoResidual:
        def residual_fraction(self, frame_rgb, *, frame_index, rois):
            return 0.0

    frame = np.full((32, 32, 3), 96, dtype=np.uint8)
    result = verify_frame_pairs(
        [frame, frame.copy()],
        [frame.copy(), frame.copy()],
        detector=NoResidual(),  # type: ignore[arg-type]
        rois=[_roi(0), _roi(1)],
        source_sha256="b" * 64,
        settings=VerificationSettings(minimum_sharpness_gain=0.0),
    )
    serialized = ScanJobDispatcher._verification_json(result)
    serialized[field] = value

    with pytest.raises(ValueError, match="durable Stage 3"):
        _verification_result_from_json(serialized)
