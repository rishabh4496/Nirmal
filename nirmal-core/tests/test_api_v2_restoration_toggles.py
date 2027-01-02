from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter
from pydantic import ValidationError

from nirmal.api import app as app_module
from nirmal.api import capabilities as capabilities_module
from nirmal.api import v2_executor as executor_module
from nirmal.api.app import create_app
from nirmal.core.models_v2 import BatchCreateRequest, JobCreateV2Request, RestorationSettings
from nirmal.core import JobStore
from nirmal.restore import image_restorer as image_restorer_module
from nirmal.scanner.types import Box, Detection

TOKEN = "v2-restoration-toggle-test-token"


def test_active_replacement_sink_does_not_persist_clean_passthrough_frames() -> None:
    saved: dict[int, object] = {}
    sink = executor_module._active_replacement_sink(saved.__setitem__, {2, 3, 7})

    for frame_index in range(9):
        sink(frame_index, bytes([frame_index]))

    assert tuple(saved) == (2, 3, 7)
    assert saved == {2: b"\x02", 3: b"\x03", 7: b"\x07"}


class _ReadyExecutor:
    supported_modes = {"restore_only"}

    def __init__(self) -> None:
        self.performance_modes: dict[str, str] = {}

    def set_performance_mode_metadata(self, job_id: str, performance_mode: str) -> None:
        self.performance_modes[job_id] = performance_mode

    async def submit(self, job_id, snapshot, on_finished) -> None:
        self.snapshot = snapshot

    async def request_stop(self, job_id: str) -> None:
        return None


def _output() -> dict[str, object]:
    return {
        "output_root": "C:\\out",
        "container": "auto",
        "codec": "h264",
        "quality": "same_as_source",
        "overwrite": "reject",
        "color_policy": "sdr_bt709_only",
    }


def _batch_body() -> dict[str, object]:
    return {
        "sources": [{"kind": "file", "path": "C:\\media\\clip.mkv"}],
        "mode": "restore_only",
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "output": _output(),
    }


def _upscale() -> dict[str, object]:
    return {
        "family": "fast",
        "model_id": "fast.span",
        "scale": {"kind": "factor", "value": 2.0},
        "temporal_stability": "off",
        "detail_synthesis": "balanced",
        "device_policy": "auto",
    }


def test_restoration_v2_toggles_keep_legacy_defaults_and_do_not_break_v1_settings_validation() -> None:
    settings = RestorationSettings.model_validate({
        "restore_general_enabled": False,
        "face_enhancement_enabled": True,
        "face_backend": "codeformer",
        "face_identity_lock_enabled": True,
        "allow_non_commercial_identity_models": True,
        "reference_face_path": "C:\\private\\reference.png",
    })

    assert settings.restore_general_enabled is False
    assert settings.face_enhancement_enabled is True
    assert settings.face_backend == "codeformer"
    assert settings.face_identity_lock_enabled is True
    assert settings.allow_non_commercial_identity_models is True
    assert settings.reference_face_path == "C:\\private\\reference.png"
    defaults = RestorationSettings()
    assert defaults.restore_general_enabled is True
    assert defaults.face_enhancement_enabled is False
    assert defaults.face_backend == "gfpgan"
    assert defaults.face_identity_lock_enabled is False
    assert defaults.allow_non_commercial_identity_models is False
    assert defaults.reference_face_path is None


@pytest.mark.parametrize("mode", ["turbo_trt", "balanced", "cinema"])
def test_performance_mode_is_supported_on_batch_and_single_job_requests(mode: str) -> None:
    batch = BatchCreateRequest.model_validate_json(json.dumps({**_batch_body(), "performance_mode": mode}))
    job = JobCreateV2Request.model_validate_json(json.dumps({
        "source": {"kind": "file", "path": "C:\\media\\clip.mkv"},
        "mode": "restore_only",
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "output": _output(),
        "performance_mode": mode,
    }))

    assert batch.performance_mode == mode
    assert job.performance_mode == mode


def test_restore_modes_reject_requests_with_every_restoration_toggle_disabled() -> None:
    settings = {
        "restore_general_enabled": False,
        "face_enhancement_enabled": False,
        "face_identity_lock_enabled": False,
    }
    for mode in ("restore_only", "restore_only_and_subtitle", "restore_then_upscale", "restore_then_upscale_and_subtitle"):
        body = {**_batch_body(), "mode": mode, "restoration_settings": settings}
        if "upscale" in mode:
            body["upscale"] = _upscale()
        if "subtitle" in mode:
            body["subtitle"] = {}
        with pytest.raises(ValidationError, match="at least one restoration"):
            BatchCreateRequest.model_validate_json(json.dumps(body))
    with pytest.raises(ValidationError, match="at least one restoration"):
        JobCreateV2Request.model_validate_json(json.dumps({
            "source": {"kind": "file", "path": "C:\\media\\clip.mkv"},
            "mode": "restore_only",
            "restoration_settings": settings,
            "output": _output(),
        }))


def test_identity_lock_requires_non_commercial_opt_in() -> None:
    with pytest.raises(ValidationError, match="allow_non_commercial_identity_models"):
        RestorationSettings.model_validate({"face_identity_lock_enabled": True})


@pytest.mark.parametrize(
    "path",
    [
        "\\\\server\\share\\reference.png",
        "https://example.test/reference.png",
        "C:\\images\\..\\reference.png",
        "C:\\images\\bad\x00name.png",
        "\\\\.\\C:\\reference.png",
        "\\\\?\\C:\\reference.png",
    ],
)
def test_reference_face_path_syntax_rejects_non_local_or_device_paths(path: str) -> None:
    with pytest.raises(ValidationError):
        RestorationSettings.model_validate({"reference_face_path": path})


def test_reference_face_file_must_be_a_small_local_regular_image(tmp_path: Path) -> None:
    validate_file = getattr(app_module, "_validate_reference_face_file", None)
    assert callable(validate_file), "app must validate local reference face files before job acceptance"
    image = tmp_path / "reference.WEBP"
    image.write_bytes(b"fixture image bytes")

    assert validate_file(str(image)) == str(image.resolve(strict=True))
    with pytest.raises(ValueError, match="PNG, JPEG, or WebP"):
        validate_file(str(tmp_path / "reference.gif"))

    oversized = tmp_path / "oversized.jpg"
    with oversized.open("wb") as stream:
        stream.truncate(25 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="25 MiB"):
        validate_file(str(oversized))

    symlink = tmp_path / "linked-reference.png"
    try:
        symlink.symlink_to(image)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"file symlinks are unavailable on this host: {exc}")
    with pytest.raises(ValueError, match="reparse points"):
        validate_file(str(symlink))


def test_public_snapshot_redaction_keeps_only_reference_presence() -> None:
    redact = getattr(app_module, "_redact_reference_face_paths", None)
    assert callable(redact), "public API snapshots must redact the private reference face path"
    path = "C:\\private\\reference.png"
    public = redact({
        "request": {"restoration_settings": {"reference_face_path": path, "face_identity_lock_enabled": True}},
        "settings": {"restoration_settings": {"reference_face_path": path}},
    })

    encoded = json.dumps(public)
    assert path not in encoded
    assert public["request"]["restoration_settings"]["has_reference_face"] is True
    assert public["settings"]["restoration_settings"]["has_reference_face"] is True


def test_single_job_freezes_performance_mode_and_keeps_reference_path_private(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = tmp_path / "reference.jpg"
    image.write_bytes(b"fixture image bytes")
    source = tmp_path / "clip.mkv"
    job_id = str(uuid4())
    output = tmp_path / "output.mkv"
    monkeypatch.setattr(
        app_module,
        "_build_v2_manifest",
        lambda body, package: ([{
            "input": body.source.path if hasattr(body, "source") else body.sources[0].path,
            "size_bytes": 1,
            "mtime_ns": 1,
            "state": "queued",
            "job_id": job_id,
            "output_path": str(output),
            "probe": {"frame_count": 1, "fps_num": 24, "fps_den": 1, "duration_seconds": 1.0},
            "overwrite_existing": False,
        }], []),
    )
    monkeypatch.setattr(app_module, "_load_upscale_api", lambda: object())
    store = JobStore(tmp_path / "api.sqlite3")
    executor = _ReadyExecutor()
    original_create_v2_batch = store.create_v2_batch
    submitted_request: dict[str, object] = {}

    def capture_create_v2_batch(batch_id, request_data, manifest, *, excluded=None):
        submitted_request.update(request_data)
        return original_create_v2_batch(batch_id, request_data, manifest, excluded=excluded)

    monkeypatch.setattr(store, "create_v2_batch", capture_create_v2_batch)
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45231,
        session_id="v2-restoration-toggle-test",
        on_shutdown=lambda: None,
        v2_executor=executor,
        v2_model_is_selectable=lambda: True,
    )
    request = {
        "source": {"kind": "file", "path": str(source)},
        "mode": "restore_only",
        "restoration_settings": {
            "model_id": "kiyo-ltx-v1.2",
            "reference_face_path": str(image),
        },
        "performance_mode": "cinema",
        "output": {
            "output_root": str(tmp_path / "output"),
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }
    with TestClient(app, base_url="http://127.0.0.1:45231") as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        created = client.post("/api/v2/jobs", headers=headers, json=request)
        assert created.status_code == 202, created.text
        created_data = created.json()
        stored = store.get_v2_job(created_data["job_id"])
        assert submitted_request["performance_mode"] == "cinema"
        assert executor.performance_modes[created_data["job_id"]] == "cinema"
        assert "performance_mode" not in stored["request"]["restoration_settings"]
        assert stored["request"]["restoration_settings"]["reference_face_path"] == str(image.resolve(strict=True))

        job_snapshot = client.get(f"/api/v2/jobs/{created_data['job_id']}", headers=headers).json()
        batch_snapshot = client.get(f"/api/v2/batches/{created_data['batch_id']}", headers=headers).json()
        encoded_public = json.dumps({"job": job_snapshot, "batch": batch_snapshot})
        assert str(image) not in encoded_public
        assert job_snapshot["request"]["restoration_settings"]["has_reference_face"] is True
        assert batch_snapshot["settings"]["restoration_settings"]["has_reference_face"] is True
        events = store.v2_events_after(created_data["batch_id"], 0)
        assert str(image) not in json.dumps(events)


def test_identity_lock_api_errors_are_typed_for_missing_consent_and_weights(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "identity.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45232,
        session_id="v2-identity-preflight-test",
        on_shutdown=lambda: None,
    )
    body = {
        "source": {"kind": "file", "path": str(tmp_path / "clip.mkv")},
        "mode": "restore_only",
        "restoration_settings": {
            "model_id": "kiyo-ltx-v1.2",
            "face_identity_lock_enabled": True,
        },
        "output": {
            "output_root": str(tmp_path / "output"),
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }
    with TestClient(app, base_url="http://127.0.0.1:45232") as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        missing_consent = client.post("/api/v2/jobs", headers=headers, json=body)
        assert missing_consent.status_code == 409
        assert missing_consent.json()["error"]["code"] == "identity_model_license_acceptance_required"

        body["restoration_settings"]["allow_non_commercial_identity_models"] = True
        missing_weights = client.post("/api/v2/jobs", headers=headers, json=body)
        assert missing_weights.status_code == 409
        assert missing_weights.json()["error"]["code"] == "identity_models_not_ready"


def test_identity_license_error_is_found_after_another_validation_error(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "identity-multiple-errors.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45233,
        session_id="v2-identity-multiple-errors-test",
        on_shutdown=lambda: None,
    )
    body = {
        "source": {"kind": "file"},
        "mode": "restore_only",
        "restoration_settings": {
            "model_id": "kiyo-ltx-v1.2",
            "face_identity_lock_enabled": True,
            "allow_non_commercial_identity_models": False,
        },
        "output": {
            "output_root": str(tmp_path / "output"),
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }

    with TestClient(app, base_url="http://127.0.0.1:45233") as client:
        response = client.post(
            "/api/v2/jobs",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=body,
        )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "identity_model_license_acceptance_required"


def test_executor_maps_restoration_toggles_to_optional_specialist_kwargs() -> None:
    map_options = getattr(executor_module, "_restoration_execution_kwargs", None)
    assert callable(map_options), "executor must map v2 restoration toggles for specialist adapters"
    weights_root = Path("C:\\models\\restoration")
    local_runtime = object()
    options = map_options(
        {
            "restore_general_enabled": False,
            "face_enhancement_enabled": True,
            "face_backend": "codeformer",
            "face_identity_lock_enabled": True,
            "allow_non_commercial_identity_models": True,
            "reference_face_path": "C:\\private\\reference.png",
        },
        "cinema",
        model_id="kiyo-ltx-v1.2",
        weights_root=weights_root,
        local_runtime=local_runtime,
    )

    assert options == {
        "restore_general_enabled": False,
        "face_enhancement_enabled": True,
        "face_backend": "codeformer",
        "face_identity_lock_enabled": True,
        "enable_face_identity_lock": True,
        "allow_non_commercial_identity_models": True,
        "reference_face_path": "C:\\private\\reference.png",
        "performance_mode": "cinema",
        "body_mosaic_model": "kiyo-ltx-v1.2",
        "weights_root": weights_root,
        "local_runtime": local_runtime,
    }


def test_production_executor_keeps_performance_mode_in_job_metadata(tmp_path: Path) -> None:
    executor = executor_module.ProductionV2Executor(JobStore(tmp_path / "executor-metadata.sqlite3"))
    job_id = str(uuid4())

    executor.set_performance_mode_metadata(job_id, "cinema")
    assert executor._performance_mode_for_job(job_id) == "cinema"

    executor.clear_performance_mode_metadata(job_id)
    assert executor._performance_mode_for_job(job_id) == "balanced"


def test_executor_keeps_general_only_restoration_on_manifest_worker() -> None:
    calls: list[dict[str, object]] = []

    def fallback(**kwargs):
        calls.append(kwargs)
        return "legacy-restore-result"

    restore_kwargs = {"manifest": "manifest-fixture", "frame_sink": object(), "config": "restore-config"}
    result = executor_module._restore_with_optional_specialist_adapter(
        fallback,
        restore_kwargs=restore_kwargs,
        specialist_kwargs={
            "restore_general_enabled": True,
            "face_enhancement_enabled": False,
            "face_identity_lock_enabled": False,
            "performance_mode": "balanced",
        },
    )

    assert result == "legacy-restore-result"
    assert calls == [restore_kwargs]


def test_turbo_mosaic_only_default_path_uses_specialist_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    av = pytest.importorskip("av")
    from nirmal.restore import multi_specialist as multi_specialist_module
    from nirmal.restore import RestoreConfig
    from nirmal.verifier.stage import (
        RetryRecommendation,
        VerificationResult,
        VerificationStatus,
        plan_verification_escalation,
    )

    retry_plan = plan_verification_escalation(
        VerificationResult(
            status=VerificationStatus.FAIL,
            metrics={},
            frame_count=1,
            retry=RetryRecommendation(True, retries_used=0, max_retries=2, reason="test retry"),
        ),
        current_strength=1.05,
        current_rescue_mode="auto_guided",
    )
    assert retry_plan.next_strength == 1.15

    source = tmp_path / "turbo-default.mkv"
    with av.open(str(source), mode="w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=24)
        stream.codec_context.width = 16
        stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), 72, dtype=np.uint8), format="rgb24")
        frame.pts = 0
        for packet in stream.encode(frame):
            output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)

    observed: dict[str, object] = {}

    class SpecialistFixture:
        def __init__(self, config, local_runtime=None, **_kwargs) -> None:
            observed["performance_mode"] = config.performance_mode
            observed["local_runtime"] = local_runtime
            observed["face_backend"] = config.face_backend
            observed["restore_general_enabled"] = config.restore_general_enabled
            observed["ltx_strength"] = config.ltx_strength

        def restore_frames_to_sink(self, frames, regions, frame_sink, **_kwargs):
            observed["regions"] = regions
            for index, frame in enumerate(frames):
                frame_sink(index, frame)
            return {"frames_written": len(frames), "performance_mode": "turbo_trt"}

    monkeypatch.setattr(multi_specialist_module, "MultiSpecialistOrchestrator", SpecialistFixture)

    def fallback(**kwargs):
        raise AssertionError(f"turbo mosaic-only request used legacy worker: {kwargs}")

    written: list[tuple[int, np.ndarray]] = []
    result = executor_module._restore_with_optional_specialist_adapter(
        fallback,
        restore_kwargs={
            "manifest": SimpleNamespace(spans=(SimpleNamespace(
                start_frame=0,
                end_frame=0,
                kind="mosaic_ltx",
                shot_id=0,
                confidence=0.95,
                rois=(SimpleNamespace(frame=0, x0=2, y0=2, x1=12, y1=12),),
            ),)),
            "source_path": source,
            "device": "cpu",
            "config": RestoreConfig(strength=retry_plan.next_strength),
            "frame_sink": lambda index, frame: written.append((index, frame)),
            "cancel_check": lambda: False,
        },
        specialist_kwargs={
            "restore_general_enabled": True,
            "face_enhancement_enabled": False,
            "face_backend": "off",
            "face_identity_lock_enabled": False,
            "performance_mode": "turbo_trt",
        },
    )

    assert result.status == "completed"
    assert observed["performance_mode"] == "turbo_trt"
    assert observed["face_backend"] == "off"
    assert observed["restore_general_enabled"] is True
    assert observed["ltx_strength"] == retry_plan.next_strength
    assert len(observed["regions"]) == 1
    assert observed["regions"][0].regions[0].kind == "mosaic_ltx"
    assert len(written) == 1 and written[0][0] == 0


def test_turbo_specialist_adapter_fails_closed_when_cuda_decode_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    source = tmp_path / "turbo-cuda-decode-required.mkv"
    source.write_bytes(b"source identity fixture")
    observed: dict[str, object] = {}

    def fake_open(path, *, mode, hwaccel):
        observed["path"] = path
        observed["mode"] = mode
        observed["hwaccel"] = hwaccel
        raise RuntimeError("synthetic NVDEC unavailable")

    fake_av = SimpleNamespace(
        codec=SimpleNamespace(
            hwaccel=SimpleNamespace(
                HWAccel=lambda **kwargs: observed.update(kwargs) or object()
            )
        ),
        open=fake_open,
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)

    with pytest.raises(executor_module._ExecutionError) as caught:
        executor_module._restore_with_optional_specialist_adapter(
            lambda **_kwargs: pytest.fail("Turbo used the legacy CPU restore path"),
            restore_kwargs={
                "source_path": source,
                "device": "cuda",
                "frame_sink": lambda *_args: None,
            },
            specialist_kwargs={"performance_mode": "turbo_trt"},
        )

    assert caught.value.code == "cuda_decode_unavailable"
    assert observed["device_type"] == "cuda"
    assert observed["allow_software_fallback"] is False


def test_turbo_executor_skips_ltx_license_and_legacy_worker_gates() -> None:
    assert executor_module._requires_ltx_license_acceptance("kiyo-ltx-v1.2", "balanced") is True
    assert executor_module._requires_ltx_license_acceptance("kiyo-ltx-v1.2", "turbo_trt") is False
    assert executor_module._restoration_status_model_id("kiyo-ltx-v1.2", "turbo_trt") == "kiyo-v4"
    assert executor_module._restoration_status_model_id("kiyo-ltx-v1.2", "balanced") == "kiyo-ltx-v1.2"
    assert executor_module._restoration_status_model_id("kiyo-ltx-v1.2", "cinema") == "kiyo-ltx-v1.2"
    assert (
        executor_module._restoration_status_model_id(
            "kiyo-ltx-v1.2", "turbo_trt", adapter_selected=True
        )
        == "kiyo-ltx-v1.2"
    )

    executor = object.__new__(executor_module.ProductionV2Executor)

    def legacy_worker_was_constructed(*_args, **_kwargs):
        raise AssertionError("turbo must not construct or preload the legacy LTX worker")

    executor._create_restore_worker = legacy_worker_was_constructed
    assert executor._create_restore_worker_for_mode({}, object(), "cuda", "turbo_trt") is None


def test_turbo_job_preflight_skips_ltx_consent_and_probes_kiyo_v4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = str(uuid4())
    source = tmp_path / "default-turbo.mkv"
    output = tmp_path / "default-turbo-restored.mkv"
    monkeypatch.setattr(
        app_module,
        "_build_v2_manifest",
        lambda _body, _package: ([{
            "input": str(source),
            "size_bytes": 1,
            "mtime_ns": 1,
            "state": "queued",
            "job_id": job_id,
            "output_path": str(output),
            "probe": {"frame_count": 1, "fps_num": 24, "fps_den": 1, "duration_seconds": 1.0},
            "overwrite_existing": False,
        }], []),
    )
    probed_models: list[str] = []
    monkeypatch.setattr(
        app_module,
        "_restoration_engine_reason",
        lambda settings: probed_models.append(settings.model_id) or None,
    )
    store = JobStore(tmp_path / "turbo-preflight.sqlite3")
    executor = executor_module.ProductionV2Executor(store)

    async def accept_without_running(_job_id, _snapshot, _on_finished):
        return None

    monkeypatch.setattr(executor, "submit", accept_without_running)
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45237,
        session_id="v2-turbo-preflight-test",
        on_shutdown=lambda: None,
        v2_executor=executor,
        v2_model_is_selectable=lambda: True,
    )
    request = {
        "source": {"kind": "file", "path": str(source)},
        "mode": "restore_only",
        "restoration_settings": {},
        "performance_mode": "turbo_trt",
        "output": {
            "output_root": str(tmp_path / "out"),
            "container": "auto",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }

    with TestClient(app, base_url="http://127.0.0.1:45237") as client:
        response = client.post(
            "/api/v2/jobs",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=request,
        )

    assert response.status_code == 202, response.text
    assert probed_models == ["kiyo-v4"]


def test_executor_uses_real_multi_specialist_sink_signature_for_requested_specialists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    av = pytest.importorskip("av")
    import numpy as np
    import nirmal.engines.face_identity as face_identity_module

    source = tmp_path / "specialist-source.mkv"
    with av.open(str(source), mode="w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=24)
        stream.codec_context.width = 16
        stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        for index, value in enumerate((32, 96)):
            frame = av.VideoFrame.from_ndarray(
                np.full((16, 16, 3), value, dtype=np.uint8),
                format="rgb24",
            )
            frame.pts = index
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)

    manifest = SimpleNamespace(
        spans=(SimpleNamespace(
            start_frame=0,
            end_frame=1,
            kind="face_mosaic",
            shot_id=0,
            confidence=0.9,
            rois=(SimpleNamespace(frame=0, x0=2, y0=2, x1=10, y1=10),),
        ),),
    )
    written: list[tuple[int, object]] = []
    observed: dict[str, object] = {}

    class IdentityLockerFixture:
        def __init__(self, config) -> None:
            observed["config"] = config

        def refine(self, frames, regions, *, reference_face_path=None, **kwargs):
            del kwargs
            observed["regions"] = regions
            observed["reference_face_path"] = reference_face_path
            return [frame.copy() for frame in frames]

        def close(self) -> None:
            return None

    monkeypatch.setattr(face_identity_module, "FaceIdentityLocker", IdentityLockerFixture)

    def fallback(**kwargs):
        raise AssertionError(f"specialist request used legacy worker: {kwargs}")

    result = executor_module._restore_with_optional_specialist_adapter(
        fallback,
        restore_kwargs={
            "manifest": manifest,
            "source_path": source,
            "frame_sink": lambda index, frame: written.append((index, frame)),
            "cancel_check": lambda: False,
        },
        specialist_kwargs={
            "restore_general_enabled": False,
            "face_enhancement_enabled": False,
            "face_identity_lock_enabled": True,
            "allow_non_commercial_identity_models": True,
            "reference_face_path": "C:\\private\\reference.png",
            "face_backend": "off",
            "performance_mode": "balanced",
        },
    )

    assert result.status == "completed"
    assert result.error_code is None
    assert result.span_results == ()
    assert result.total_inference_calls is None
    assert len(written) == 2
    assert [index for index, _ in written] == [0, 1]
    assert all(frame.shape == (16, 16, 3) and frame.dtype == np.uint8 for _, frame in written)
    identity_config = observed["config"]
    assert identity_config.allow_non_commercial_identity_models is True
    assert identity_config.swapper_backend == "hyperswap_1a_256"
    assert observed["reference_face_path"] == "C:\\private\\reference.png"
    mapped_regions = observed["regions"]
    assert len(mapped_regions) == 2
    assert mapped_regions[0].frame_index == 0
    assert mapped_regions[0].regions[0].kind == "face_mosaic"
    assert mapped_regions[0].regions[0].box == (2, 2, 10, 10)


def test_authenticated_image_restore_endpoint_restores_synthetic_png_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "synthetic-source.png"
    destination = tmp_path / "synthetic-restored.png"
    yy, xx = np.indices((64, 80))
    original = np.stack((xx * 3, yy * 4, (xx + yy) * 2), axis=-1).clip(0, 255).astype(np.uint8)
    pixelated = np.asarray(Image.fromarray(original[8:30, 8:30]).resize((5, 5), Image.Resampling.BOX).resize((22, 22), Image.Resampling.NEAREST))
    original[8:30, 8:30] = pixelated
    blurred = np.asarray(Image.fromarray(original).filter(ImageFilter.GaussianBlur(4)))
    original[30:56, 42:68] = blurred[30:56, 42:68]
    Image.fromarray(original).save(source)

    detections = (
        Detection(0, "mosaic_ltx", 0.98, Box(8.0, 8.0, 30.0, 30.0)),
        Detection(0, "localized_blur", 0.91, Box(42.0, 30.0, 68.0, 56.0)),
    )
    seen: dict[str, object] = {}

    class SyntheticScanner:
        def detect(self, frame_index, image_rgb, *, threshold=0.35):
            assert frame_index == 0
            assert image_rgb.shape == (64, 80, 3)
            seen["threshold"] = threshold
            return detections

    class SyntheticOrchestrator:
        def __init__(self, config) -> None:
            seen["config"] = config

        def restore_frames_to_sink(self, frames, regions, frame_sink):
            restored = frames[0].copy()
            for region in regions[0].regions:
                x0, y0, x1, y1 = region.box
                crop = restored[y0:y1, x0:x1].astype(np.int16)
                restored[y0:y1, x0:x1] = np.clip(crop + 40, 0, 255).astype(np.uint8)
            frame_sink(0, restored)
            return {"frames_written": 1, "performance_mode": "turbo_trt"}

    monkeypatch.setattr(image_restorer_module, "_default_scanner", lambda: SyntheticScanner())
    monkeypatch.setattr(
        image_restorer_module,
        "_default_orchestrator",
        lambda config: SyntheticOrchestrator(config),
    )
    app = create_app(
        store=JobStore(tmp_path / "image-restore.sqlite3"),
        session_token=TOKEN,
        bound_port=45235,
        session_id="v2-image-restore-test",
        on_shutdown=lambda: None,
        v2_executor=_ReadyExecutor(),
    )
    request = {
        "input_path": str(source),
        "output_path": str(destination),
        "performance_mode": "turbo_trt",
        "restore_general_enabled": True,
        "face_enhancement_enabled": True,
        "face_backend": "auto",
        "face_identity_lock_enabled": False,
        "allow_non_commercial_identity_models": False,
        "output_format": "lossless",
    }

    with TestClient(app, base_url="http://127.0.0.1:45235") as client:
        unauthorized = client.post("/api/v2/restore/image", json=request)
        assert unauthorized.status_code == 401
        response = client.post(
            "/api/v2/restore/image",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json=request,
        )

    assert response.status_code == 200, response.text
    assert destination.is_file()
    assert response.json()["output_path"] == str(destination.resolve())
    assert response.json()["performance_mode"] == "turbo_trt"
    config = seen["config"]
    assert config.performance_mode == "turbo_trt"
    assert config.restore_general_enabled is True
    assert config.face_enhancement_enabled is True
    assert config.face_backend == "auto"
    assert config.face_identity_lock_enabled is False
    assert config.output_format == "lossless"

    with Image.open(destination) as restored_file:
        restored = np.asarray(restored_file.convert("RGB"))
    mask = np.zeros(original.shape[:2], dtype=np.bool_)
    mask[8:30, 8:30] = True
    mask[30:56, 42:68] = True
    assert np.array_equal(restored[~mask], original[~mask])
    assert np.any(restored[mask] != original[mask])


@pytest.mark.parametrize(
    ("input_suffix", "output_suffix"),
    [(".mp4", ".png"), (".png", ".txt")],
)
def test_image_restore_endpoint_rejects_disallowed_paths_cleanly(
    tmp_path: Path,
    input_suffix: str,
    output_suffix: str,
) -> None:
    source = tmp_path / f"invalid-input{input_suffix}"
    source.write_bytes(b"not decoded because extension must be rejected first")
    destination = tmp_path / f"invalid-output{output_suffix}"
    app = create_app(
        store=JobStore(tmp_path / f"image-restore-invalid-{input_suffix[1:]}-{output_suffix[1:]}.sqlite3"),
        session_token=TOKEN,
        bound_port=45236,
        session_id="v2-image-restore-invalid-test",
        on_shutdown=lambda: None,
        v2_executor=_ReadyExecutor(),
    )

    with TestClient(app, base_url="http://127.0.0.1:45236") as client:
        response = client.post(
            "/api/v2/restore/image",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={"input_path": str(source), "output_path": str(destination)},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert not destination.exists()


def test_capabilities_probe_onnx_provider_and_additive_specialist_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = capabilities_module.importlib.import_module
    monkeypatch.setattr(
        capabilities_module.importlib,
        "import_module",
        lambda name: SimpleNamespace(
            get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"]
        ) if name == "onnxruntime" else original_import(name),
    )
    onnx = capabilities_module._onnx_cuda_ep()
    assert onnx["installed"] is True
    assert onnx["verified"] is True
    assert onnx["ready"] is True
    assert "CUDAExecutionProvider" in onnx["providers"]

    monkeypatch.setattr(capabilities_module, "_trt_cache_ready", lambda: (True, True))
    modes = capabilities_module._performance_mode_readiness(
        {"available": True},
        {"tensorrt": {"installed": True}},
    )
    assert set(modes) == {"turbo_trt", "balanced", "cinema"}
    assert all(mode["ready"] for mode in modes.values())

    face_enhancement, face_identity_lock = capabilities_module._specialist_readiness(
        SimpleNamespace(restoration_roots=lambda: [])
    )
    assert face_enhancement["installed"] is False
    assert face_enhancement["verified"] is False
    assert face_enhancement["ready"] is False
    assert face_identity_lock["installed"] is False
    assert face_identity_lock["verified"] is False
    assert face_identity_lock["ready"] is False
    assert set(face_identity_lock["models"]) == {
        "yunet-2023mar",
        "arcface-w600k-r50",
        "hyperswap-1a-256",
        "xseg-3",
    }


def test_identity_preflight_requires_yunet_and_all_three_identity_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked: list[str] = []
    monkeypatch.setattr(
        app_module,
        "verify_specialist_artifact",
        lambda model_id, root: checked.append(model_id) or model_id == "yunet-face-router",
    )

    missing = app_module._unverified_identity_specialists([tmp_path])

    assert missing == ["arcface-w600k-r50", "hyperswap-1a-256", "xseg-3"]
    assert checked == [
        "yunet-2023mar",
        "yunet-face-router",
        "arcface-w600k-r50",
        "hyperswap-1a-256",
        "xseg-3",
    ]


def test_trt_readiness_uses_runtime_and_verified_engine_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        capabilities_module,
        "probe_trt_runtime",
        lambda: {
            "tensorrt_installed": True,
            "cuda_arch": "sm89",
            "prebuilt_sm89_basicvsr_available": True,
            "prebuilt_sm89_rfdetr_available": True,
        },
    )
    assert capabilities_module._trt_cache_ready() == (True, True)

    monkeypatch.setattr(
        capabilities_module,
        "probe_trt_runtime",
        lambda: {
            "tensorrt_installed": True,
            "cuda_arch": None,
            "prebuilt_sm89_basicvsr_available": True,
            "prebuilt_sm89_rfdetr_available": True,
        },
    )
    assert capabilities_module._trt_cache_ready() == (True, False)

    monkeypatch.setattr(
        capabilities_module,
        "probe_trt_runtime",
        lambda: {
            "tensorrt_installed": True,
            "cuda_arch": "sm89",
            "prebuilt_sm89_basicvsr_available": True,
            "prebuilt_sm89_rfdetr_available": False,
        },
    )
    assert capabilities_module._trt_cache_ready() == (True, False)


def test_capabilities_v2_http_route_forwards_all_specialist_readiness_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = {
        "host": {"platform": "test"},
        "gpu_probe": {"available": False},
        "gpus": [],
        "media_tools": {},
        "pipeline": {"available": True},
        "face_enhancement": {"ready": True},
        "face_identity_lock": {"ready": False},
        "onnx_cuda_ep": {"ready": False},
        "performance_modes": {"turbo_trt": {"ready": False}},
    }

    class CapabilityCacheFixture:
        def __init__(self, **kwargs) -> None:
            del kwargs

        async def get(self, token_present: bool) -> dict[str, object]:
            del token_present
            return observed

    monkeypatch.setattr(app_module, "CapabilityCache", CapabilityCacheFixture)
    store = JobStore(tmp_path / "capabilities-v2.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45234,
        session_id="v2-capabilities-route-test",
        on_shutdown=lambda: None,
        v2_executor=_ReadyExecutor(),
    )

    with TestClient(app, base_url="http://127.0.0.1:45234") as client:
        response = client.get("/api/v2/capabilities", headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["face_enhancement"] == {"ready": True}
    assert payload["face_identity_lock"] == {"ready": False}
    assert payload["onnx_cuda_ep"] == {"ready": False}
    assert isinstance(payload["performance_modes"], dict)
