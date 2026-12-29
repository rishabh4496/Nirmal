from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from nirmal.api.lora import (
    NemoRunManager,
    VideoAdapterVerifyRequest,
    describe_lora_modules,
    verify_video_adapter_manifest,
)
import nirmal.api.lora as lora_module
import nirmal.api.jobs as jobs_module
from nirmal.api.jobs import GpuWorkGate, ScanJobDispatcher
from nirmal.core.errors import ConflictError, ValidationFailure
from nirmal.core import JobCreateRequest, JobSettings, JobState, JobStore, WholeSelection
from nirmal.nemo_lora import NeMoBackend, NeMoRunRequest, NeMoWorkflow, probe_nemo_prerequisites


def _empty_manifest() -> dict[str, object]:
    return {
        "manifest_version": 1,
        "workflow": "video_restoration",
        "base_model": {
            "model_id": "kiyo-ltx-v1.2",
            "revision": "rev-2026-12-01",
            "model_family": "ltx-2.5",
        },
        "adapters": [],
    }


def _nemo_request() -> NeMoRunRequest:
    return NeMoRunRequest(
        workflow=NeMoWorkflow.SFT,
        backend=NeMoBackend.AUTOMODEL,
        model_id="Qwen/Qwen3-8B",
    )


def test_lora_module_status_separates_video_nemo_and_qlora_truthfully() -> None:
    report = probe_nemo_prerequisites(which=lambda _: None, host_os="Windows")

    status = describe_lora_modules(report)

    assert status["video"]["verifier_available"] is True
    assert status["video"]["inference_available"] is False
    assert status["video"]["training_available"] is False
    assert status["nemo_rl"]["adapter_family"] == "nemo_rl_llm_vlm_lora"
    assert status["nemo_rl"]["container_plan_available"] is True
    assert status["nemo_rl"]["execution_available"] is False
    assert status["nemo_framework_qlora"]["available"] is False
    assert status["nemo_framework_qlora"]["distinct_from_nemo_rl"] is True


def test_video_adapter_manifest_verifies_only_under_selected_local_root(tmp_path: Path) -> None:
    root = tmp_path / "weights"
    root.mkdir()
    manifest = root / "stack.json"
    manifest.write_text(json.dumps(_empty_manifest()), encoding="utf-8")

    result = verify_video_adapter_manifest(str(manifest), str(root))

    assert result["inference_available"] is False
    assert result["descriptor"]["workflow"] == "video_restoration"
    assert result["descriptor"]["weights_loaded"] is False
    assert result["descriptor"]["ordered_lora_paths"] == []


def test_video_adapter_manifest_outside_selected_root_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "weights"
    root.mkdir()
    outside_manifest = tmp_path / "stack.json"
    outside_manifest.write_text(json.dumps(_empty_manifest()), encoding="utf-8")

    with pytest.raises(ValidationFailure, match="inside allowed_root"):
        verify_video_adapter_manifest(str(outside_manifest), str(root))


def test_neMo_submit_rejects_while_a_video_worker_is_active() -> None:
    manager = NemoRunManager(has_active_video_work=lambda: True)
    try:
        with pytest.raises(ConflictError, match="active video job"):
            manager.submit(_nemo_request())
    finally:
        manager.close()


def test_neMo_reservation_rejects_while_video_owns_shared_gpu_gate() -> None:
    gate = GpuWorkGate()
    assert gate.try_acquire("video:active") is True
    manager = NemoRunManager(has_active_video_work=lambda: False, gpu_gate=gate)
    try:
        with pytest.raises(ConflictError, match="GPU is reserved"):
            manager.submit(_nemo_request())
    finally:
        assert gate.release("video:active") is True
        manager.close()


def test_video_scan_waits_for_neMo_gpu_reservation_and_releases_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = GpuWorkGate()
    assert gate.try_acquire("nemo:active") is True
    source = tmp_path / "source.mkv"
    source.write_bytes(b"probe only")
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    job = store.create_job(
        JobCreateRequest(
            input=str(source),
            output=str(tmp_path / "output.mkv"),
            selection=WholeSelection(kind="whole"),
            settings=JobSettings(weights_root=str(tmp_path), output_root=str(tmp_path), temp_root=str(tmp_path)),
        )
    )
    loader_called = threading.Event()

    def fail_load(*_args, **_kwargs):
        loader_called.set()
        raise RuntimeError("simulated detector load failure")

    monkeypatch.setattr(jobs_module.RfdetrDetector, "load_verified", fail_load)
    dispatcher = ScanJobDispatcher(store, journal_root=tmp_path / "journals", gpu_gate=gate)

    async def run() -> None:
        await dispatcher.submit(job.job_id)
        await asyncio.sleep(0.12)
        assert store.get_job(job.job_id).state is JobState.QUEUED
        assert loader_called.is_set() is False
        assert gate.release("nemo:active") is True
        for _ in range(100):
            if store.get_job(job.job_id).state is JobState.FAILED:
                break
            await asyncio.sleep(0.02)
        assert store.get_job(job.job_id).state is JobState.FAILED
        assert loader_called.is_set() is True
        # The FAILED state is persisted before the worker's finally releases the GPU, so
        # poll for the release instead of assuming it lands in the same loop turn.
        released = False
        for _ in range(100):
            if gate.try_acquire("test:after-scan-failure"):
                released = True
                break
            await asyncio.sleep(0.01)
        assert released is True
        assert gate.release("test:after-scan-failure") is True
        await dispatcher.close()

    try:
        asyncio.run(run())
    finally:
        gate.release("nemo:active")
        store.close()


@pytest.mark.parametrize("finish_kind", ["failure", "cancel"])
def test_neMo_releases_gpu_reservation_after_failure_or_cancel(
    monkeypatch: pytest.MonkeyPatch, finish_kind: str
) -> None:
    gate = GpuWorkGate()
    entered = threading.Event()

    report = SimpleNamespace(
        blockers=(),
        container_ready=True,
        nemo_rl_image=SimpleNamespace(available=True, reason=None),
        docker_cli=SimpleNamespace(path="docker"),
    )
    plan = SimpleNamespace(can_execute_locally=True, execution_blockers=(), plan_sha256="a" * 64)
    monkeypatch.setattr(lora_module, "probe_nemo_prerequisites", lambda **_kwargs: report)
    monkeypatch.setattr(lora_module, "build_nemo_rl_plan", lambda *_args, **_kwargs: plan)

    def run_plan(*_args, cancel_event, **_kwargs):
        entered.set()
        if finish_kind == "cancel":
            assert cancel_event.wait(timeout=2)
            return SimpleNamespace(
                status=SimpleNamespace(value="cancelled"),
                exit_code=130,
                duration_seconds=0.01,
                reason="cancelled by test",
            )
        raise RuntimeError("simulated runner failure")

    monkeypatch.setattr(lora_module, "run_nemo_rl_plan", run_plan)
    manager = NemoRunManager(has_active_video_work=lambda: False, gpu_gate=gate)
    try:
        run = manager.submit(_nemo_request())
        assert entered.wait(timeout=1)
        if finish_kind == "cancel":
            manager.cancel(run["run_id"])
        expected = "failed" if finish_kind == "failure" else "cancelled"
        for _ in range(100):
            if manager.get(run["run_id"])["state"] == expected:
                break
            time.sleep(0.01)
        assert manager.get(run["run_id"])["state"] == expected

        acquired = False
        for _ in range(100):
            if gate.try_acquire("test:after-nemo-terminal"):
                acquired = True
                break
            time.sleep(0.01)
        assert acquired is True
        assert gate.release("test:after-nemo-terminal") is True
    finally:
        manager.close()


def test_video_verify_request_is_strict_json_contract() -> None:
    parsed = VideoAdapterVerifyRequest.model_validate_json(
        '{"manifest_path":"D:\\\\weights\\\\stack.json","allowed_root":"D:\\\\weights"}'
    )
    assert parsed.manifest_path.endswith("stack.json")
    with pytest.raises(ValidationError):
        VideoAdapterVerifyRequest.model_validate_json(
            '{"manifest_path":"D:\\\\weights\\\\stack.json","allowed_root":"D:\\\\weights","extra":true}'
        )
