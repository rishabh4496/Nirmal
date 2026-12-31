from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

from nirmal.api import app as app_module
from nirmal.api import capabilities as capabilities_module
from nirmal.api import v2_executor as executor_module
from nirmal.api.app import create_app
from nirmal.core.models_v2 import BatchCreateRequest, JobCreateV2Request, RestorationSettings
from nirmal.core import JobStore

TOKEN = "v2-restoration-toggle-test-token"


class _ReadyExecutor:
    supported_modes = {"restore_only"}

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
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45231,
        session_id="v2-restoration-toggle-test",
        on_shutdown=lambda: None,
        v2_executor=_ReadyExecutor(),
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
        assert stored["request"]["restoration_settings"]["performance_mode"] == "cinema"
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


def test_executor_maps_restoration_toggles_to_optional_specialist_kwargs() -> None:
    map_options = getattr(executor_module, "_restoration_execution_kwargs", None)
    assert callable(map_options), "executor must map v2 restoration toggles for specialist adapters"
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
    }


def test_executor_uses_composable_sink_adapter_when_lane_p2b_provides_it(monkeypatch: pytest.MonkeyPatch) -> None:
    class SpecialistConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    observed: dict[str, object] = {}

    def restore_frames_to_sink(*, config, manifest, frame_sink, performance_mode, face_backend, restore_config=None):
        observed.update(
            config=config,
            manifest=manifest,
            frame_sink=frame_sink,
            performance_mode=performance_mode,
            face_backend=face_backend,
            restore_config=restore_config,
        )
        return "composable-result"

    module = type("SpecialistModule", (), {
        "MultiSpecialistConfig": SpecialistConfig,
        "restore_frames_to_sink": staticmethod(restore_frames_to_sink),
    })()
    original_import = executor_module.importlib.import_module
    monkeypatch.setattr(
        executor_module.importlib,
        "import_module",
        lambda name: module if name == "nirmal.restore.multi_specialist" else original_import(name),
    )
    fallback_called = False

    def fallback(**kwargs):
        nonlocal fallback_called
        fallback_called = True
        return None

    sink = object()
    result = executor_module._restore_with_optional_specialist_adapter(
        fallback,
        restore_kwargs={"manifest": "manifest-fixture", "frame_sink": sink, "config": "restore-config"},
        specialist_kwargs={
            "restore_general_enabled": False,
            "face_backend": "gfpgan",
            "performance_mode": "cinema",
        },
    )

    assert result == "composable-result"
    assert fallback_called is False
    assert isinstance(observed["config"], SpecialistConfig)
    assert observed["restore_config"] == "restore-config"
    assert observed["frame_sink"] is sink
    assert observed["performance_mode"] == "cinema"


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
