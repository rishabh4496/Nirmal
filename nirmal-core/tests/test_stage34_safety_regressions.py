from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nirmal.api import jobs
from nirmal.core import SpanKind, SpanState
from nirmal.muxer.frame_mux import FrameMuxContractError, ReplacementFrameStore
from nirmal.muxer.verified import VerifiedAssemblyRejectedError, require_verified_assembly
from nirmal.verifier import (
    CheckStatus,
    MetricCheck,
    RetryRecommendation,
    VerificationResult,
    VerificationStatus,
)


SOURCE_SHA256 = hashlib.sha256(b"verified source").hexdigest()


def _passing(start_frame: int, frame_count: int, source_sha256: str = SOURCE_SHA256) -> VerificationResult:
    return VerificationResult(
        status=VerificationStatus.PASS,
        metrics={
            "residual_mosaic_fraction": MetricCheck(CheckStatus.PASS, 0.0, 0.1),
            "sharpness_gain": MetricCheck(CheckStatus.PASS, 0.1, 0.0),
            "temporal_excess": MetricCheck(CheckStatus.PASS, 0.0, 0.1),
            "seam_edge_excess": MetricCheck(CheckStatus.PASS, 0.0, 0.1),
        },
        frame_count=frame_count,
        start_frame=start_frame,
        source_sha256=source_sha256,
        retry=RetryRecommendation(False, 0, 0, "no retry needed"),
    )


def test_existing_spill_recovery_indexes_without_rewriting_and_failed_recovery_preserves_files(
    tmp_path,
) -> None:
    spill_dir = tmp_path / "restored"
    spill_dir.mkdir()
    original = np.array([[[10, 20, 30]]], dtype=np.uint8).tobytes()
    original_path = spill_dir / "frame_00000000.rgb"
    original_path.write_bytes(original)

    store = ReplacementFrameStore(expected_hw=(1, 1), max_memory_frames=0, max_memory_bytes=0, spill_dir=spill_dir)
    assert store.index_existing_spill(0) == hashlib.sha256(original).hexdigest()
    assert store.get(0).tobytes() == original

    malformed_path = spill_dir / "frame_00000001.rgb"
    malformed_path.write_bytes(b"short")
    with pytest.raises(FrameMuxContractError):
        store.index_existing_spill(1)
    store.close(preserve_spill_files=True)

    assert original_path.read_bytes() == original
    assert malformed_path.read_bytes() == b"short"


def test_explicit_resume_restore_overwrite_atomically_replaces_old_spill(tmp_path) -> None:
    first = np.array([[[10, 20, 30]]], dtype=np.uint8)
    second = np.array([[[30, 20, 10]]], dtype=np.uint8)
    path = tmp_path / "frame_00000000.rgb"
    path.write_bytes(first.tobytes())
    store = ReplacementFrameStore(
        expected_hw=(1, 1),
        max_memory_frames=0,
        max_memory_bytes=0,
        spill_dir=tmp_path,
        allow_overwrite=True,
    )
    store.index_existing_spill(0)
    store.put(0, second)
    assert path.read_bytes() == second.tobytes()
    assert store.get(0).tobytes() == second.tobytes()
    store.close(preserve_spill_files=True)


def test_durable_replacement_digest_mismatch_blocks_verified_assembly(tmp_path) -> None:
    frame = np.array([[[10, 20, 30]]], dtype=np.uint8)
    with ReplacementFrameStore(expected_hw=(1, 1), max_memory_frames=0, max_memory_bytes=0, spill_dir=tmp_path) as store:
        store.put(0, frame)
        expected = store.frame_sha256(0)
        require_verified_assembly(
            store,
            _passing(0, 1),
            source_sha256=SOURCE_SHA256,
            expected_replacement_sha256={0: expected},
        )
        with pytest.raises(VerifiedAssemblyRejectedError) as exc:
            require_verified_assembly(
                store,
                _passing(0, 1),
                source_sha256=SOURCE_SHA256,
                expected_replacement_sha256={0: hashlib.sha256(b"changed RGB").hexdigest()},
            )
    assert exc.value.code == "replacement_content_mismatch"


def test_persisted_spill_mutation_after_recovery_is_rejected(tmp_path) -> None:
    spill_dir = tmp_path / "restored"
    frame = np.array([[[10, 20, 30]]], dtype=np.uint8)
    original = frame.tobytes()
    expected = hashlib.sha256(original).hexdigest()
    spill_dir.mkdir()
    path = spill_dir / "frame_00000000.rgb"
    path.write_bytes(original)

    store = ReplacementFrameStore(expected_hw=(1, 1), max_memory_frames=0, max_memory_bytes=0, spill_dir=spill_dir)
    assert store.index_existing_spill(0, expected_sha256=expected) == expected
    path.write_bytes(np.array([[[30, 20, 10]]], dtype=np.uint8).tobytes())
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(
            store,
            _passing(0, 1),
            source_sha256=SOURCE_SHA256,
            expected_replacement_sha256={0: expected},
        )
    store.close(preserve_spill_files=True)
    assert exc.value.code == "replacement_content_mismatch"


def test_assembly_coverage_requires_replacements_for_every_verified_non_clean_span() -> None:
    spans = (
        SimpleNamespace(kind=SpanKind.MOSAIC_LTX, state=SpanState.VERIFIED, start_frame=2, end_frame=3),
        SimpleNamespace(kind=SpanKind.CLEAN_PASSTHROUGH, state=SpanState.VERIFIED, start_frame=4, end_frame=5),
        SimpleNamespace(kind=SpanKind.PRIOR_DEMOSAIC_RESCUE, state=SpanState.VERIFIED, start_frame=8, end_frame=8),
    )
    expected = jobs._verified_replacement_indices(spans)
    assert expected == [2, 3, 8]
    with pytest.raises(ValueError, match="verified frame coverage"):
        jobs._require_exact_replacement_coverage(expected, [])
    jobs._require_exact_replacement_coverage(expected, [2, 3, 8])


def test_stage3_checkpoint_replacement_digest_map_is_strict() -> None:
    valid = {"0": hashlib.sha256(b"rgb").hexdigest(), "4": hashlib.sha256(b"rgb2").hexdigest()}
    assert jobs._replacement_digests_from_checkpoint(valid) == {0: valid["0"], 4: valid["4"]}
    for malformed in (None, {"00": valid["0"]}, {"0": "not-a-digest"}, {0: valid["0"]}):
        with pytest.raises(ValueError):
            jobs._replacement_digests_from_checkpoint(malformed)


def test_stage3_detector_includes_both_positive_span_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    sentinel = object()

    def load_verified(*args: Any, **kwargs: Any) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(jobs.RfdetrResidualBlockDetector, "load_verified", load_verified)
    assert jobs._verification_detector({"weights_root": "weights", "sensitivity": "high"}) is sentinel
    assert calls[0]["include_kinds"] == ("mosaic_ltx", "prior_demosaic_rescue")

