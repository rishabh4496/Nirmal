from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from nirmal.api.v2_executor import _validate_adapter_path
from nirmal.core.models import SpanKind, SpanRecord, SpanROI
from nirmal.engines.ltx_env import WORKER_CACHE_ENV_VARS, WORKER_ENV_ALLOWLIST
from nirmal.engines.ltx_protocol import LtxBounds
from nirmal.engines.ltx_worker import LtxRestorationResult
from nirmal.engines.multi_model import create_engine_adapter
from nirmal.engines.prior_demosaic_rescue import (
    PriorDemosaicRescueConfig,
    PriorDemosaicRescueMode,
    PriorDemosaicRescueUnavailableError,
    run_max_photorealism_two_stage,
    run_prior_demosaic_rescue,
)
from nirmal.engines import trt_cache
from nirmal.muxer.frame_mux import ReplacementFrameStore
from nirmal.muxer.verified import (
    VerifiedAssemblyRejectedError,
    _extended_windows_source_path,
    require_verified_assembly,
)
from nirmal.restore.stage import restore_span
from nirmal.restore.types import RestoreConfig
from nirmal.verifier.stage import (
    CheckStatus,
    RetryRecommendation,
    VerificationResult,
    VerificationSettings,
    VerificationStatus,
    run_verification_escalation_loop,
    verify_frame_pairs,
)


class _NoMosaic:
    def residual_fraction(self, _frame, *, frame_index: int, rois=()):
        del frame_index, rois
        return 0.0


def test_short_jit_temp_override_uses_cache_local_tmp_and_restores_nested_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "custom-cache"
    nested_root = tmp_path / "nested-cache"
    monkeypatch.setenv("NIRMAL_TRT_CACHE_DIR", str(root))
    monkeypatch.setenv("TEMP", "original-temp")
    monkeypatch.setenv("TMP", "original-tmp")
    monkeypatch.delenv("TMPDIR", raising=False)

    with trt_cache.short_jit_temp() as outer:
        assert outer == root / "tmp"
        assert os.environ["TEMP"] == str(outer)
        with trt_cache.short_jit_temp(nested_root) as inner:
            assert inner == nested_root / "tmp"
            assert os.environ["TMPDIR"] == str(inner)
        assert os.environ["TEMP"] == str(outer)
    assert os.environ["TEMP"] == "original-temp"
    assert os.environ["TMP"] == "original-tmp"
    assert "TMPDIR" not in os.environ


def test_trt_artifact_matching_normalizes_cuda_and_keeps_tags_compact(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    model_root = root / "basicvsr"
    model_root.mkdir(parents=True)
    artifact = model_root / "0123456789abcdef-sm89-trt10.2-cuda12_4-fp16-512x512.engine"
    artifact.write_bytes(b"engine")

    assert trt_cache._matching_artifact(root, "basicvsr", "sm89", "10.2", "12.4")
    assert not trt_cache._matching_artifact(root, "basicvsr", "sm89", "10.2", "12.5")
    assert len(trt_cache._path_tag("NVIDIA GeForce RTX 99999 Extremely Long", max_length=20)) <= 20
    assert len(trt_cache._path_tag("999.999.999.999", max_length=16)) <= 16


def test_verifier_measures_temporal_excess_on_roi_union_and_fails_closed_on_missing_seam_roi() -> None:
    source = [np.zeros((24, 24, 3), dtype=np.uint8) for _ in range(2)]
    restored = [frame.copy() for frame in source]
    restored[1][8:16, 8:16] = 255
    result = verify_frame_pairs(
        source,
        restored,
        detector=_NoMosaic(),
        rois=(SpanROI(frame=0, x0=8, y0=8, x1=16, y1=16),),
        calibrated=True,
    )

    assert result.metrics["temporal_excess"].value == pytest.approx(1.0)
    assert result.metrics["seam_edge_excess"].value is None
    assert result.metrics["seam_edge_excess"].status is CheckStatus.UNAVAILABLE


def test_escalation_loop_forwards_calibration_and_strict_policy() -> None:
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)]
    result = run_verification_escalation_loop(
        frames,
        lambda _strength, _mode, _attempt: frames,
        detector=None,
        settings=VerificationSettings(max_retries=0),
        calibrated=False,
        strict_auto_revert=True,
    )
    assert result.final_result.thresholds_calibrated is False
    assert result.final_result.strict_auto_revert is True


def test_result_strict_auto_revert_enforces_verified_assembly_gate(tmp_path: Path) -> None:
    result = VerificationResult(
        status=VerificationStatus.FAIL,
        metrics={},
        frame_count=1,
        retry=RetryRecommendation(True, retries_used=0, max_retries=1, reason="retry"),
        source_sha256="a" * 64,
        strict_auto_revert=True,
    )
    replacements = ReplacementFrameStore(expected_hw=(4, 4), spill_dir=tmp_path / "replacements")
    try:
        with pytest.raises(VerifiedAssemblyRejectedError, match="only 'pass'"):
            require_verified_assembly(
                replacements,
                result,
                source_sha256="a" * 64,
                strict_auto_revert=False,
            )
    finally:
        replacements.close()


def test_long_windows_source_path_uses_extended_prefix() -> None:
    source = "C:\\" + "\\".join(["long-directory"] * 20) + "\\source.mkv"
    prefixed = _extended_windows_source_path(source)
    assert prefixed.startswith("\\\\?\\C:\\")
    assert _extended_windows_source_path(prefixed) == prefixed


def test_rescue_checks_stage_b_before_running_stage_a() -> None:
    calls: list[str] = []

    class _Ltx:
        model_id = "stage-a"

        def check_availability(self, *, adapter_path=None):
            del adapter_path
            return SimpleNamespace(available=True)

        def restore(self, _request):
            calls.append("stage-a")
            raise AssertionError("Stage A should not run")

    class _UnavailablePolisher:
        model_id = "stage-b"

        def check_availability(self, *, adapter_path=None):
            del adapter_path
            return SimpleNamespace(available=False, code="missing_polisher", reason="missing")

    with pytest.raises(PriorDemosaicRescueUnavailableError, match="missing"):
        run_max_photorealism_two_stage(
            np.zeros((1, 8, 8, 3), dtype=np.uint8),
            np.ones((1, 8, 8), dtype=np.float32),
            ltx_engine=_Ltx(),
            polisher_engine=_UnavailablePolisher(),
        )
    assert calls == []


def test_direct_diffusion_preserves_explicit_115_strength_and_reports_feathering() -> None:
    crops = np.full((1, 8, 8, 3), 80, dtype=np.uint8)
    masks = np.zeros((1, 8, 8), dtype=np.float32)
    masks[:, 2:6, 2:6] = 0.5
    engine = create_engine_adapter("seedvr2-3b", backend=lambda frames, _opts: frames.copy())
    result = run_prior_demosaic_rescue(
        crops,
        masks,
        config=PriorDemosaicRescueConfig(
            mode=PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE,
            guided_reanchor_strength=1.15,
        ),
        direct_engine=engine,
    )
    assert result.strength_used == pytest.approx(1.15)
    assert result.diagnostics["feathered_compositing"] is True
    default_result = run_prior_demosaic_rescue(
        crops,
        masks,
        config=PriorDemosaicRescueConfig(mode=PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE),
        direct_engine=engine,
    )
    assert default_result.strength_used == pytest.approx(1.05)


def test_v2_adapter_path_validation_checks_local_file_and_optional_model_hub_pin(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"adapter-bytes")
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    unpinned_manifest = SimpleNamespace(
        loras=lambda: [{"lora_id": "fixture-id", "path": str(adapter), "sha256": None}]
    )
    assert _validate_adapter_path(str(adapter)) == str(adapter.resolve())
    assert _validate_adapter_path(
        str(adapter), module_id="fixture-id", manifest=unpinned_manifest
    ) == str(adapter.resolve())

    pinned_manifest = SimpleNamespace(
        loras=lambda: [{"lora_id": "fixture-id", "path": str(adapter), "sha256": digest}]
    )
    assert _validate_adapter_path(str(adapter), module_id="fixture-id", manifest=pinned_manifest)
    adapter.write_bytes(b"changed-bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        _validate_adapter_path(str(adapter), module_id="fixture-id", manifest=pinned_manifest)
    traversing_path = str(tmp_path / "unused" / ".." / "adapter.safetensors")
    with pytest.raises(ValueError, match="traversal"):
        _validate_adapter_path(traversing_path)


def test_restore_span_forwards_lora_strength_and_modules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from nirmal.restore import stage as restore_stage
    from nirmal.core.models import SpanState

    observed: dict[str, object] = {}
    frame = np.full((12, 12, 3), 80, dtype=np.uint8)

    def _iter_frame_range(*_args, **_kwargs):
        yield 0, frame

    monkeypatch.setattr(restore_stage, "iter_frame_range", _iter_frame_range)

    class _Worker:
        config = SimpleNamespace(bounds=LtxBounds())

        def check_availability(self, *, adapter_path=None):
            del adapter_path
            return SimpleNamespace(available=True)

        def restore(self, _crops, **kwargs):
            observed.update(kwargs)
            shape = tuple(kwargs["crops_shape"])
            data = np.full(shape, 100, dtype=np.uint8).tobytes()
            return LtxRestorationResult(
                request_id="wave3-test",
                data=data,
                shape=shape,
                dtype="uint8",
                color_order="RGB",
                sha256=hashlib.sha256(data).hexdigest(),
            )

    span = SpanRecord(
        span_id="2d172e1c-093d-4bd2-ac2b-d1a2bc1c9779",
        start_frame=0,
        end_frame=0,
        kind=SpanKind.MOSAIC_LTX,
        state=SpanState.RESTORING,
        rois=[SpanROI(frame=0, x0=3, y0=3, x1=9, y1=9)],
    )
    module = tmp_path / "module.safetensors"
    module.write_bytes(b"module")
    result = restore_span(
        job_id="fd1c9edb-e6be-4ed1-96d0-3a4dbe378e70",
        span=span,
        source_path=tmp_path / "synthetic.mkv",
        worker=_Worker(),  # type: ignore[arg-type]
        frame_width=12,
        frame_height=12,
        config=RestoreConfig(window_frames=1, seam_overlap_frames=0, crop_margin_px=0),
        lora_strength=1.75,
        lora_modules=((module, 0.65),),
    )
    assert result.status.value == "restored"
    assert observed["lora_strength"] == pytest.approx(1.75)
    assert observed["lora_modules"] == ((module, 0.65),)


def test_ltx_env_preserves_cuda_allocator_setting_without_unused_cache_tmp() -> None:
    assert "PYTORCH_CUDA_ALLOC_CONF" in WORKER_ENV_ALLOWLIST
    assert "TEMP" not in WORKER_CACHE_ENV_VARS
    assert "TMP" not in WORKER_CACHE_ENV_VARS
    assert "TMPDIR" not in WORKER_CACHE_ENV_VARS


def test_benchmark_command_redaction_and_timeout_kills_descendants(tmp_path: Path) -> None:
    import importlib

    benchmark_dir = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path.insert(0, str(benchmark_dir))
    try:
        benchmark_measure = importlib.import_module("benchmark_measure")
    finally:
        sys.path.remove(str(benchmark_dir))
    BenchmarkMeasurementError = benchmark_measure.BenchmarkMeasurementError
    redact_command_args = benchmark_measure.redact_command_args
    run_measured_command = benchmark_measure.run_measured_command

    assert redact_command_args(
        ["tool", "--token", "token-value", "--session-token=one", "--key=two", "--normal", "value"]
    ) == ["tool", "--token", "<redacted>", "--session-token=<redacted>", "--key=<redacted>", "--normal", "value"]
    psutil = pytest.importorskip("psutil")
    child_pid_file = tmp_path / "child.pid"
    child_code = "import time; time.sleep(60)"
    parent_code = (
        "import pathlib,subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c',sys.argv[2]]); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); time.sleep(60)"
    )
    with pytest.raises(BenchmarkMeasurementError, match="exceeded timeout"):
        run_measured_command(
            [sys.executable, "-c", parent_code, str(child_pid_file), child_code],
            timeout_seconds=0.8,
            sample_interval_seconds=0.02,
        )
    child_pid = int(child_pid_file.read_text(encoding="utf-8"))
    for _ in range(50):
        if not psutil.pid_exists(child_pid):
            break
        try:
            if psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        import time

        time.sleep(0.02)
    assert not psutil.pid_exists(child_pid)
