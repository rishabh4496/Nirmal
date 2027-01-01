"""Focused tests for the Stage 4 verified-assembly gate (nirmal.muxer.verified).

Pure gate tests run without PyAV: they use real Stage 3 ``VerificationResult``
objects from ``verify_frame_pairs`` and a ``ReplacementFrameStore`` subclass that
reports frame indices without storing any frames. Integration tests generate small
synthetic clips with PyAV (and FFmpeg for audio/subtitle streams) and skip when those
runtimes are unavailable. Nothing here claims lossless packet copy: frame-level
muxing re-encodes video and only stream-copies compatible side streams.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import subprocess
import threading
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nirmal.core.models import SpanROI, VerificationSettings
from nirmal.muxer import verified as gate
from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxResult, FrameMuxStatus, ReplacementFrameStore
from nirmal.muxer.verified import (
    VerifiedAssemblyRejectedError,
    assemble_verified_output,
    require_verified_assembly,
)
from nirmal.verifier import (
    CheckStatus,
    MetricCheck,
    VerificationResult,
    VerificationStatus,
    verify_frame_pairs,
)

FRAME_H, FRAME_W = 32, 48
SOURCE_GRAY = (100, 100, 100)
REPLACEMENT_RED = (200, 40, 40)
FAST_CODEC = (("preset", "ultrafast"), ("crf", "0"))
TEST_SOURCE_SHA = hashlib.sha256(b"stage3 test source").hexdigest()


class _ConstantDetector:
    """Caller-supplied residual detector stub returning one fixed fraction."""

    def __init__(self, fraction: float) -> None:
        self.fraction = fraction

    def residual_fraction(self, frame_rgb: Any, *, frame_index: int, rois: tuple[SpanROI, ...]) -> float:
        return self.fraction


class _IndexedStore(ReplacementFrameStore):
    """Store that reports fixed frame indices without holding frames (no PyAV needed)."""

    def __init__(self, indices: list[int]) -> None:
        super().__init__()
        self._indices = tuple(sorted(indices))

    @property
    def frame_indices(self) -> tuple[int, ...]:
        return self._indices


def _flat(color: tuple[int, int, int]) -> np.ndarray:
    return np.full((FRAME_H, FRAME_W, 3), color, dtype=np.uint8)


def _verify(start: int, count: int, *, fraction: float | None) -> VerificationResult:
    """Run the real Stage 3 verifier over a flat source span and its flat restored span.

    ``fraction=None`` supplies no detector, which the verifier reports as UNAVAILABLE.
    """
    return verify_frame_pairs(
        [_flat(SOURCE_GRAY) for _ in range(count)],
        [_flat(REPLACEMENT_RED) for _ in range(count)],
        detector=None if fraction is None else _ConstantDetector(fraction),
        rois=[SpanROI(frame=start + i, x0=4, y0=4, x1=28, y1=28) for i in range(count)],
        start_frame=start,
        source_sha256=TEST_SOURCE_SHA,
        settings=VerificationSettings(minimum_sharpness_gain=0.0),
    )


def _passing(start: int = 0, count: int = 2) -> VerificationResult:
    result = _verify(start, count, fraction=0.0)
    assert result.status is VerificationStatus.PASS, result
    return result


def _av() -> Any:
    return pytest.importorskip("av")


def _store(indices: list[int]) -> ReplacementFrameStore:
    _av()
    store = ReplacementFrameStore(expected_hw=(FRAME_H, FRAME_W), expected_frame_count=6)
    for idx in indices:
        store.put(idx, _flat(REPLACEMENT_RED))
    return store


def _write_source(path: Path, *, title: str = "gate-source", frames: int = 6) -> None:
    av = _av()
    with av.open(str(path), mode="w") as oc:
        oc.metadata["title"] = title
        vs = oc.add_stream("libx264", rate=25)
        vs.cctx.width = FRAME_W
        vs.cctx.height = FRAME_H
        vs.cctx.pix_fmt = "yuv420p"
        vs.cctx.options = {k: v for k, v in FAST_CODEC}
        vs.cctx.time_base = Fraction(1, 1000)
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(_flat(SOURCE_GRAY), format="rgb24")
            frame.pts = i * 40
            frame.time_base = Fraction(1, 1000)
            for pkt in vs.encode(frame):
                oc.mux(pkt)
        for pkt in vs.encode():
            oc.mux(pkt)


def _write_source_with_audio_and_subtitles(path: Path, tmp_path: Path) -> None:
    _av()
    executable = shutil.which("ffmpeg")
    if executable is None:
        pytest.skip("FFmpeg is required to generate audio/subtitle fixtures")
    srt = tmp_path / "gate-fixture.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,200\nGate subtitle\n", encoding="utf-8")
    subprocess.run(
        [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=gray:s={FRAME_W}x{FRAME_H}:r=25:d=0.24",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=0.24",
            "-i", str(srt),
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-b:a", "64k", "-c:s", "srt",
            "-shortest", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _decoded_means(path: Path) -> list[tuple[float, float, float]]:
    av = _av()
    means: list[tuple[float, float, float]] = []
    with av.open(str(path), mode="r") as ic:
        for frame in ic.decode(ic.streams.video[0]):
            arr = frame.reformat(format="rgb24").to_ndarray()
            means.append(tuple(float(v) for v in arr.reshape(-1, 3).mean(axis=0)))
    return means


def _assert_color(actual: tuple[float, float, float], expected: tuple[int, int, int]) -> None:
    for got, want in zip(actual, expected):
        assert abs(got - want) <= 10, f"decoded mean {actual} is not close to {expected}"


# ---------------------------------------------------------------------------
# Pure gate tests (no PyAV required)
# ---------------------------------------------------------------------------


def test_real_stage3_pass_is_accepted_for_contiguous_matching_frames() -> None:
    require_verified_assembly(_IndexedStore([2, 3]), _passing(start=2, count=2), source_sha256=TEST_SOURCE_SHA)
    require_verified_assembly(_IndexedStore([5, 6, 7]), _passing(start=5, count=3), source_sha256=TEST_SOURCE_SHA)


def test_multiple_verified_spans_cover_disjoint_restored_frames() -> None:
    require_verified_assembly(
        _IndexedStore([0, 1, 4, 5]),
        (_passing(start=0, count=2), _passing(start=4, count=2)),
        source_sha256=TEST_SOURCE_SHA,
    )


def test_verification_for_another_source_is_rejected() -> None:
    foreign = dataclasses.replace(_passing(0, 2), source_sha256=hashlib.sha256(b"different source").hexdigest())
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(_IndexedStore([0, 1]), foreign, source_sha256=TEST_SOURCE_SHA)
    assert exc.value.code == "verification_source_mismatch"


def test_missing_verification_is_rejected() -> None:
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(_IndexedStore([0, 1]), None, source_sha256=TEST_SOURCE_SHA)
    assert exc.value.code == "verification_missing"


def test_non_verification_object_is_rejected() -> None:
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(_IndexedStore([0, 1]), {"status": "pass"}, source_sha256=TEST_SOURCE_SHA)  # type: ignore[arg-type]
    assert exc.value.code == "verification_missing"


@pytest.mark.parametrize(
    ("fraction", "expected_status", "expected_code"),
    [
        (0.16, VerificationStatus.BORDERLINE, "verification_not_passed"),
        (0.9, VerificationStatus.FAIL, "verification_not_passed"),
        (None, VerificationStatus.UNAVAILABLE, "verification_unavailable"),
    ],
)
def test_only_pass_authorizes_assembly(
    fraction: float | None, expected_status: VerificationStatus, expected_code: str
) -> None:
    result = _verify(0, 2, fraction=fraction)
    assert result.status is expected_status  # real verifier output, not a hand-built stub
    # Default revamp v2 policy is telemetry_only (non-destructive: preserves restored spans).
    telemetry = require_verified_assembly(_IndexedStore([0, 1]), result, source_sha256=TEST_SOURCE_SHA)
    assert telemetry["verification_policy"] == "telemetry_only"
    assert telemetry["strict_auto_revert"] is False
    # Explicit strict_auto_revert=True enforces the strict PASS-only gate.
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(
            _IndexedStore([0, 1]), result, source_sha256=TEST_SOURCE_SHA, strict_auto_revert=True
        )
    assert exc.value.code == expected_code


def test_pass_status_with_a_non_pass_metric_is_rejected() -> None:
    base = _passing()
    metrics = dict(base.metrics)
    metrics["seam_edge_excess"] = MetricCheck(CheckStatus.BORDERLINE, 0.06, 0.05, "forced")
    forged = dataclasses.replace(base, metrics=metrics)
    telemetry = require_verified_assembly(_IndexedStore([0, 1]), forged, source_sha256=TEST_SOURCE_SHA)
    assert telemetry["verification_policy"] == "telemetry_only"
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(
            _IndexedStore([0, 1]), forged, source_sha256=TEST_SOURCE_SHA, strict_auto_revert=True
        )
    assert exc.value.code == "verification_not_passed"


def test_pass_status_without_every_required_metric_is_rejected() -> None:
    base = _passing()
    metrics = {k: v for k, v in base.metrics.items() if k != "sharpness_gain"}
    forged = dataclasses.replace(base, metrics=metrics)
    telemetry = require_verified_assembly(_IndexedStore([0, 1]), forged, source_sha256=TEST_SOURCE_SHA)
    assert telemetry["verification_policy"] == "telemetry_only"
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(
            _IndexedStore([0, 1]), forged, source_sha256=TEST_SOURCE_SHA, strict_auto_revert=True
        )
    assert exc.value.code == "verification_not_passed"


def test_string_status_is_not_treated_as_pass() -> None:
    forged = dataclasses.replace(_passing(), status="pass")  # type: ignore[arg-type]
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(_IndexedStore([0, 1]), forged, source_sha256=TEST_SOURCE_SHA)
    assert exc.value.code == "verification_not_passed"


@pytest.mark.parametrize(
    ("verified", "indices", "why"),
    [
        ((2, 2), [2, 3, 4], "more replacement frames than the verification covers"),
        ((2, 3), [2, 3], "fewer replacement frames than the verification covers"),
        ((2, 2), [2, 4], "replacement frames have a gap, so they are not one verified run"),
    ],
)
def test_replacements_must_match_the_verified_run(
    verified: tuple[int, int], indices: list[int], why: str
) -> None:
    start, count = verified
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(_IndexedStore(indices), _passing(start, count), source_sha256=TEST_SOURCE_SHA)
    assert exc.value.code == "verification_coverage_mismatch", why


def test_empty_replacement_store_is_rejected_as_coverage_mismatch() -> None:
    with pytest.raises(VerifiedAssemblyRejectedError) as exc:
        require_verified_assembly(_IndexedStore([]), _passing(0, 2), source_sha256=TEST_SOURCE_SHA)
    assert exc.value.code == "verification_coverage_mismatch"


def test_gate_refuses_before_any_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _must_not_run(**_: Any) -> None:
        raise AssertionError("mux_video_with_replacements must not run without PASS in strict mode")

    monkeypatch.setattr(gate, "mux_video_with_replacements", _must_not_run)
    output = tmp_path / "nested" / "out.mkv"
    with pytest.raises(VerifiedAssemblyRejectedError):
        assemble_verified_output(
            tmp_path / "source.mkv",
            output,
            _IndexedStore([0, 1]),
            _verify(0, 2, fraction=0.9),
            source_sha256=TEST_SOURCE_SHA,
            config=FrameMuxConfig(),
            strict_auto_revert=True,
        )
    assert not output.exists()
    assert not (tmp_path / "nested").exists()


def test_gate_rejects_a_source_hash_that_does_not_match_the_file(tmp_path: Path) -> None:
    source = tmp_path / "src.mkv"
    source.write_bytes(b"source bytes")
    with _store([0, 1]) as replacements:
        with pytest.raises(VerifiedAssemblyRejectedError) as exc:
            assemble_verified_output(
                source,
                tmp_path / "out.mkv",
                replacements,
                _passing(0, 2),
                source_sha256=TEST_SOURCE_SHA,
                config=FrameMuxConfig(),
            )
    assert exc.value.code == "verification_source_mismatch"
    assert not (tmp_path / "out.mkv").exists()


def test_gate_delegates_config_cancellation_and_result_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    sentinel = object()

    def _recorder(**kwargs: Any) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(gate, "mux_video_with_replacements", _recorder)
    config = FrameMuxConfig(expected_clean_ranges=((10, 12),), overwrite=False, preserve_audio=False)
    cancel_event = threading.Event()

    def _progress(total: int, replaced: int) -> None:
        return None

    source = tmp_path / "src.mkv"
    source.write_bytes(b"Stage 3 source bytes")
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    result = assemble_verified_output(
        source,
        "out.mkv",
        _IndexedStore([0, 1]),
        dataclasses.replace(_passing(0, 2), source_sha256=source_digest),
        config=config,
        source_sha256=source_digest,
        cancel_event=cancel_event,
        progress_callback=_progress,
    )

    assert result is sentinel
    assert len(calls) == 1
    call = calls[0]
    assert call["config"] is config
    assert call["cancel_event"] is cancel_event
    assert call["progress_callback"] is _progress
    assert call["cancel_check"] is None
    assert call["source_path"] == source
    assert call["output_path"] == "out.mkv"


def test_non_store_replacements_are_a_type_error() -> None:
    with pytest.raises(TypeError, match="ReplacementFrameStore"):
        require_verified_assembly([0, 1], _passing(0, 2), source_sha256=TEST_SOURCE_SHA)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Integration tests (PyAV required; FFmpeg only for audio/subtitle fixtures)
# ---------------------------------------------------------------------------


def _gate_run(
    tmp_path: Path,
    *,
    indices: list[int],
    verification: VerificationResult,
    config: FrameMuxConfig = FrameMuxConfig(codec_options=FAST_CODEC),
    output: Path | None = None,
    **kwargs: Any,
) -> FrameMuxResult:
    source = tmp_path / "source.mkv"
    if not source.exists():
        _write_source(source)
    with _store(indices) as store:
        return assemble_verified_output(
            source,
            output if output is not None else tmp_path / "out.mkv",
            store,
            dataclasses.replace(verification, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
            config=config,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            **kwargs,
        )


def test_verified_pass_muxes_exactly_the_verified_replacements(tmp_path: Path) -> None:
    _av()
    result = _gate_run(tmp_path, indices=[2, 3], verification=_passing(2, 2))

    assert isinstance(result, FrameMuxResult)
    assert result.status is FrameMuxStatus.COMPLETED and result.ok
    assert result.total_video_frames == 6
    assert result.replaced_frame_count == 2
    assert result.passthrough_frame_count == 4
    assert result.video_reencoded is True
    assert result.clean_passthrough_packet_copied is False
    assert result.output_path == str(tmp_path / "out.mkv")

    means = _decoded_means(tmp_path / "out.mkv")
    assert len(means) == 6
    for i, mean in enumerate(means):
        _assert_color(mean, REPLACEMENT_RED if i in (2, 3) else SOURCE_GRAY)


@pytest.mark.parametrize("verification_kwargs", [{"fraction": 0.16}, {"fraction": 0.9}, {"fraction": None}])
def test_rejected_verification_writes_nothing(tmp_path: Path, verification_kwargs: dict[str, Any]) -> None:
    _av()
    _write_source(tmp_path / "source.mkv")
    with pytest.raises(VerifiedAssemblyRejectedError):
        _gate_run(
            tmp_path,
            indices=[2, 3],
            verification=_verify(2, 2, **verification_kwargs),
            strict_auto_revert=True,
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source.mkv"]


def test_existing_output_is_not_overwritten(tmp_path: Path) -> None:
    _av()
    output = tmp_path / "out.mkv"
    output.write_bytes(b"keep-me")
    result = _gate_run(tmp_path, indices=[2, 3], verification=_passing(2, 2), output=output)

    assert result.status is FrameMuxStatus.FAILED
    assert result.error_code == "output_exists"
    assert output.read_bytes() == b"keep-me"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.mkv", "source.mkv"]


def test_overwrite_opt_in_is_passed_through(tmp_path: Path) -> None:
    _av()
    output = tmp_path / "out.mkv"
    output.write_bytes(b"old-bytes")
    config = FrameMuxConfig(codec_options=FAST_CODEC, overwrite=True)
    result = _gate_run(
        tmp_path, indices=[2, 3], verification=_passing(2, 2), output=output, config=config
    )

    assert result.status is FrameMuxStatus.COMPLETED
    assert output.read_bytes() != b"old-bytes"
    assert len(_decoded_means(output)) == 6


def test_expected_clean_range_violation_is_enforced_through_gate(tmp_path: Path) -> None:
    _av()
    config = FrameMuxConfig(codec_options=FAST_CODEC, expected_clean_ranges=((2, 3),))
    result = _gate_run(tmp_path, indices=[2, 3], verification=_passing(2, 2), config=config)

    assert result.status is FrameMuxStatus.FAILED
    assert result.error_code == "clean_passthrough_violation"
    assert not (tmp_path / "out.mkv").exists()


def test_cancel_before_start_returns_cancelled_without_output(tmp_path: Path) -> None:
    _av()
    cancel_event = threading.Event()
    cancel_event.set()
    result = _gate_run(tmp_path, indices=[2, 3], verification=_passing(2, 2), cancel_event=cancel_event)

    assert result.status is FrameMuxStatus.CANCELLED
    assert result.video_reencoded is False
    assert result.total_video_frames == 0
    assert not (tmp_path / "out.mkv").exists()


def test_pre_cancel_skips_source_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _av()
    cancel_event = threading.Event()
    cancel_event.set()

    def unexpected_hash(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("a pre-cancelled assembly must not read/hash the source")

    monkeypatch.setattr(gate, "_file_sha256", unexpected_hash)
    result = _gate_run(
        tmp_path,
        indices=[2, 3],
        verification=_passing(2, 2),
        cancel_event=cancel_event,
    )

    assert result.status is FrameMuxStatus.CANCELLED
    assert result.video_reencoded is False
    assert result.total_video_frames == 0
    assert not (tmp_path / "out.mkv").exists()


def test_unavailable_source_is_reported_as_typed_gate_error(tmp_path: Path) -> None:
    missing_digest = hashlib.sha256(b"missing").hexdigest()
    with _store([2, 3]) as store:
        with pytest.raises(VerifiedAssemblyRejectedError) as exc_info:
            assemble_verified_output(
                tmp_path / "missing.mkv",
                tmp_path / "out.mkv",
                store,
                dataclasses.replace(_passing(2, 2), source_sha256=missing_digest),
                source_sha256=missing_digest,
                config=FrameMuxConfig(codec_options=FAST_CODEC),
            )

    assert exc_info.value.code == "verification_source_unavailable"
    assert not (tmp_path / "out.mkv").exists()


def test_cancel_mid_run_returns_cancelled_and_removes_partial(tmp_path: Path) -> None:
    _av()
    cancel_event = threading.Event()

    def _progress(total: int, replaced: int) -> None:
        if total >= 3:
            cancel_event.set()

    result = _gate_run(
        tmp_path,
        indices=[2, 3],
        verification=_passing(2, 2),
        cancel_event=cancel_event,
        progress_callback=_progress,
    )

    assert result.status is FrameMuxStatus.CANCELLED
    assert result.total_video_frames < 6
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source.mkv"]


@pytest.mark.parametrize("preserve_metadata", [True, False])
def test_metadata_option_is_passed_through(tmp_path: Path, preserve_metadata: bool) -> None:
    _av()
    config = FrameMuxConfig(codec_options=FAST_CODEC, preserve_metadata=preserve_metadata)
    result = _gate_run(tmp_path, indices=[2, 3], verification=_passing(2, 2), config=config)

    assert result.status is FrameMuxStatus.COMPLETED
    assert result.metadata_preserved is preserve_metadata
    av = _av()
    with av.open(str(tmp_path / "out.mkv"), mode="r") as oc:
        title = dict(oc.metadata).get("title")
    if preserve_metadata:
        assert title == "gate-source"
    else:
        assert title != "gate-source"


@pytest.mark.parametrize(
    ("preserve_audio", "preserve_subtitles", "expected_audio", "expected_subtitles"),
    [(True, True, 1, 1), (False, True, 0, 1), (True, False, 1, 0), (False, False, 0, 0)],
)
def test_audio_and_subtitle_options_are_passed_through(
    tmp_path: Path,
    preserve_audio: bool,
    preserve_subtitles: bool,
    expected_audio: int,
    expected_subtitles: int,
) -> None:
    _av()
    source = tmp_path / "source.mkv"
    _write_source_with_audio_and_subtitles(source, tmp_path)
    config = FrameMuxConfig(
        codec_options=FAST_CODEC,
        preserve_audio=preserve_audio,
        preserve_subtitles=preserve_subtitles,
    )
    result = _gate_run(tmp_path, indices=[2, 3], verification=_passing(2, 2), config=config)

    assert result.status is FrameMuxStatus.COMPLETED, result.error_message
    assert result.audio_streams_copied == expected_audio
    assert result.subtitle_streams_copied == expected_subtitles
    assert result.video_reencoded is True
    assert result.clean_passthrough_packet_copied is False


def test_cancel_arriving_during_source_identity_check_prevents_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _av()
    cancel_event = threading.Event()
    original_hash = gate._file_sha256
    calls = 0

    def hash_then_cancel(path: Path, *, cancel_check=None) -> str:
        nonlocal calls
        calls += 1
        digest = original_hash(path, cancel_check=cancel_check)
        if calls == 2:
            cancel_event.set()
        return digest

    monkeypatch.setattr(gate, "_file_sha256", hash_then_cancel)
    result = _gate_run(
        tmp_path,
        indices=[2, 3],
        verification=_passing(2, 2),
        cancel_event=cancel_event,
    )

    assert calls == 2
    assert result.status is FrameMuxStatus.CANCELLED
    assert not (tmp_path / "out.mkv").exists()
    assert not list(tmp_path.glob(".*.partial.mkv"))


def test_failed_source_recheck_preserves_existing_overwrite_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _av()
    output = tmp_path / "out.mkv"
    output.write_bytes(b"existing output must survive")
    original_hash = gate._file_sha256
    calls = 0

    def mismatch_second_hash(path: Path, *, cancel_check=None) -> str:
        nonlocal calls
        calls += 1
        digest = original_hash(path, cancel_check=cancel_check)
        return "0" * 64 if calls == 2 else digest

    monkeypatch.setattr(gate, "_file_sha256", mismatch_second_hash)
    with pytest.raises(VerifiedAssemblyRejectedError, match="changed during Stage 4"):
        _gate_run(
            tmp_path,
            indices=[2, 3],
            verification=_passing(2, 2),
            output=output,
            config=FrameMuxConfig(codec_options=FAST_CODEC, overwrite=True),
        )

    assert calls == 2
    assert output.read_bytes() == b"existing output must survive"
    assert not list(tmp_path.glob(".*.partial.mkv"))


@pytest.mark.skipif(os.name != "nt", reason="Windows share flags provide the production source lock")
def test_real_mux_holds_source_against_writes_until_publish(tmp_path: Path) -> None:
    _av()
    source = tmp_path / "source.mkv"
    _write_source(source)
    original_bytes = source.read_bytes()
    source_digest = hashlib.sha256(original_bytes).hexdigest()
    output = tmp_path / "out.mkv"
    blocked_write_attempts: list[bool] = []

    def try_mutating_source(total: int, _replaced: int) -> None:
        if total != 1:
            return
        with pytest.raises(PermissionError):
            source.write_bytes(b"unverified replacement bytes")
        blocked_write_attempts.append(True)

    with _store([2, 3]) as store:
        result = assemble_verified_output(
            source,
            output,
            store,
            dataclasses.replace(_passing(2, 2), source_sha256=source_digest),
            source_sha256=source_digest,
            config=FrameMuxConfig(codec_options=FAST_CODEC),
            progress_callback=try_mutating_source,
        )

    assert blocked_write_attempts == [True]
    assert result.status is FrameMuxStatus.COMPLETED
    assert source.read_bytes() == original_bytes
    assert output.exists()
    assert len(_decoded_means(output)) == 6


@pytest.mark.skipif(os.name != "nt", reason="Windows share flags provide the production source lock")
def test_preexisting_writer_causes_source_lock_to_fail_closed(tmp_path: Path) -> None:
    _av()
    source = tmp_path / "source.mkv"
    _write_source(source)
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "out.mkv"

    with source.open("r+b"):
        with _store([2, 3]) as store:
            with pytest.raises(VerifiedAssemblyRejectedError) as exc_info:
                assemble_verified_output(
                    source,
                    output,
                    store,
                    dataclasses.replace(_passing(2, 2), source_sha256=source_digest),
                    source_sha256=source_digest,
                    config=FrameMuxConfig(codec_options=FAST_CODEC),
                )

    assert exc_info.value.code == "verification_source_unavailable"
    assert not output.exists()
