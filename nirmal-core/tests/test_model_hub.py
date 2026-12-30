"""Model Hub routes, verified downloader selection, and local artifact safety."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import pytest

from nirmal.api import model_hub as model_hub_module
from nirmal.api.app import create_app
from nirmal.api.registry import BY_ID
from nirmal.api.model_hub import (
    LocalRuntime,
    ModelDownloadManager,
    ModelHub,
    ModelHubError,
    _DownloadRecord,
    create_model_hub_router,
    pinned_upscale_url,
    validate_lora_path,
)
from nirmal.core import JobStore


def _write_safetensors(path: Path, payload: bytes = b"data") -> None:
    header = json.dumps({"weight": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + payload)


def _runtime(tmp_path: Path) -> LocalRuntime:
    return LocalRuntime(
        environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"},
        models_root=tmp_path / "models",
        cache_seconds=0,
    )


def test_pinned_upscale_urls_accept_nested_registry_artifacts_and_reject_untrusted_sources() -> None:
    nested = SimpleNamespace(
        source_repository="ruchangyao/FlashVSR_plus",
        pinned_revision="1168fe35adad72cd7d4d51a0289591d6b0186f3e",
        artifact_filename="turbo/dit.safetensors",
    )
    assert pinned_upscale_url(nested) == (
        "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/"
        "1168fe35adad72cd7d4d51a0289591d6b0186f3e/turbo/dit.safetensors"
    )
    assert pinned_upscale_url(SimpleNamespace(download_url="https://example.com/model.safetensors")) is None
    assert pinned_upscale_url(SimpleNamespace(source_repository="owner/repo/extra", pinned_revision="a" * 40, artifact_filename="m.safetensors")) is None
    assert pinned_upscale_url(SimpleNamespace(source_repository="owner/repo", pinned_revision="a" * 40, artifact_filename="../m.safetensors")) is None


def test_registry_download_target_uses_pins_and_fails_closed_for_unpinned_models(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    runtime.upscale_models = lambda: []  # type: ignore[method-assign]
    manager = ModelDownloadManager(runtime)

    ltx = manager.target("kiyo-ltx-v1.2")
    detector = manager.target("rfdetr-seg-medium")
    open_jasna = manager.target("open-jasna-ltx")
    unknown = manager.target("not-registered")

    assert ltx is not None and ltx.supported and ltx.category == "restoration"
    assert detector is not None and detector.supported and detector.category == "detector"
    assert open_jasna is not None and not open_jasna.supported and open_jasna.reason_code == "pin_incomplete"
    assert unknown is None


def test_upscale_download_target_requires_complete_license_records(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    incomplete = SimpleNamespace(
        model_id="license-missing",
        source_repository="owner/repo",
        pinned_revision="a" * 40,
        artifact_filename="model.safetensors",
        expected_bytes=4,
        sha256="b" * 64,
        code_license="Apache-2.0",
        checkpoint_license=None,
    )
    runtime.upscale_models = lambda: [incomplete]  # type: ignore[method-assign]
    target = ModelDownloadManager(runtime).target(incomplete.model_id)
    assert target is not None and not target.supported
    assert target.reason_code == "pin_incomplete"


def test_upscale_download_uses_current_verified_downloader_and_progress_shape(tmp_path: Path, monkeypatch) -> None:
    runtime = _runtime(tmp_path)
    spec = SimpleNamespace(
        model_id="generative.flashvsr-plus",
        source_repository="ruchangyao/FlashVSR_plus",
        pinned_revision="1168fe35adad72cd7d4d51a0289591d6b0186f3e",
        artifact_filename="turbo/dit.safetensors",
        expected_bytes=4,
        sha256="b" * 64,
        code_license="Apache-2.0",
        checkpoint_license="Apache-2.0",
    )
    runtime.upscale_models = lambda: [spec]  # type: ignore[method-assign]
    runtime.upscale_status = lambda _model_id: SimpleNamespace(available=True, reason_code="ready")  # type: ignore[method-assign]
    called: dict[str, object] = {}

    def download(model_id, weights_root, *, progress, cancel_event, opener):  # type: ignore[no-untyped-def]
        called.update(model_id=model_id, weights_root=weights_root, cancel_event=cancel_event, opener=opener)
        progress(SimpleNamespace(stage="downloading", bytes_done=3, bytes_total=4))
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok")

    import nirmal.upscale.download as upscale_download

    monkeypatch.setattr(upscale_download, "download_upscale_model", download)
    manager = ModelDownloadManager(runtime)
    record = _DownloadRecord(spec.model_id)

    result = manager._run_upscale(spec, record)

    assert result == ("completed", "installed")
    assert called["model_id"] == spec.model_id
    assert called["weights_root"] == runtime.upscale_download_root()
    assert isinstance(called["cancel_event"], threading.Event)
    assert record.bytes_done == 3 and record.bytes_total == 4


def test_registry_download_uses_model_downloader_progress_and_ephemeral_hf_token(tmp_path: Path, monkeypatch) -> None:
    runtime = _runtime(tmp_path)
    seen: dict[str, object] = {}

    def download(model_id, model_root, *, hf_token, progress, cancel_event, opener, **_kwargs):  # type: ignore[no-untyped-def]
        seen.update(model_id=model_id, model_root=model_root, hf_token=hf_token, cancel_event=cancel_event, opener=opener)
        progress(SimpleNamespace(stage="downloading", bytes_done=7, bytes_total=9))
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok")

    import nirmal.models.downloader as model_downloader

    monkeypatch.setattr(model_downloader, "download_model", download)
    manager = ModelDownloadManager(runtime, hf_token_provider=lambda: "hf-local-secret")
    model = BY_ID["kiyo-ltx-v1.2"]
    record = _DownloadRecord(model.model_id)

    result = manager._run_registry(model, record)

    assert result == ("completed", "installed")
    assert seen["model_id"] == model.model_id
    assert seen["model_root"] == runtime.restoration_download_root()
    assert seen["hf_token"] == "hf-local-secret"
    assert isinstance(seen["cancel_event"], threading.Event)
    assert record.bytes_done == 7 and record.bytes_total == 9


def test_lora_registration_rechecks_current_bytes_instead_of_trusting_size(tmp_path: Path) -> None:
    path = tmp_path / "custom.safetensors"
    _write_safetensors(path, b"aaaa")
    hub = ModelHub.for_store_dir(tmp_path / "state", environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models")

    registered = hub.register_lora(str(path), "Custom detail")
    assert registered["registered"] is True
    assert registered["verified"] is True
    assert registered["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    _write_safetensors(path, b"bbbb")
    view = hub.list_loras()[0]
    assert view["present"] is True
    assert view["verified"] is False
    assert view["reason"] == "file_hash_mismatch"


def test_lora_registration_rejects_non_safetensors_empty_tensors_and_relative_paths(tmp_path: Path) -> None:
    with pytest.raises(ModelHubError):
        validate_lora_path("relative.safetensors")
    empty = tmp_path / "empty.safetensors"
    header = b"{}"
    empty.write_bytes(len(header).to_bytes(8, "little") + header + b"data")
    with pytest.raises(ModelHubError, match="contains no tensors"):
        validate_lora_path(str(empty))
    with pytest.raises(ModelHubError):
        validate_lora_path(str(tmp_path / "not-present.safetensors"))


def test_model_hub_http_routes_cover_catalog_import_lora_download_and_cancel(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(model_hub_module, "DOCUMENTED_KUKKIRI_MODELS_ROOT", tmp_path / "missing-kukkiri")
    hub = ModelHub.for_store_dir(tmp_path / "state", environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"}, models_root=tmp_path / "models")
    hub.runtime.upscale_models = lambda: []  # type: ignore[method-assign]
    root = tmp_path / "kukkiri-models"
    root.mkdir()
    adapter = tmp_path / "api-lora.safetensors"
    _write_safetensors(adapter)
    def start_download(model_id: str) -> dict[str, object]:
        if hub.downloads.target(model_id) is None:
            raise ModelHubError(404, "not_found", "The requested model was not found.")
        return {"model_id": model_id, "download_state": {"state": "downloading"}}

    hub.downloads.start = start_download  # type: ignore[method-assign]
    hub.downloads.cancel = lambda model_id: {"model_id": model_id, "download_state": {"state": "cancelled"}}  # type: ignore[method-assign]

    app = FastAPI()
    app.include_router(create_model_hub_router(hub=hub, list_stored_artifacts=lambda: []))

    @app.exception_handler(ModelHubError)
    async def handle_model_hub_error(_request: Request, exc: ModelHubError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "details": exc.details}})

    with TestClient(app) as client:
        catalog = client.get("/api/v1/models/hub")
        assert catalog.status_code == 200
        assert catalog.json()["categories"] == ["restoration", "detector", "upscale", "subtitle", "lora"]
        assert {"kiyo-ltx-v1.2", "rfdetr-seg-medium", "faster-whisper-small"} <= {
            item["model_id"] for item in catalog.json()["items"]
        }

        imported = client.post("/api/v1/models/import-kukkiri", json={"root_path": str(root)})
        assert imported.status_code == 200
        assert imported.json()["read_only"] is True and imported.json()["adopted"] is True

        registered = client.post("/api/v1/models/lora/register", json={"path": str(adapter), "name": "API LoRA"})
        assert registered.status_code == 201, registered.text
        listed = client.get("/api/v1/models/lora")
        assert listed.status_code == 200 and listed.json()["loras"][0]["verified"] is True

        state = client.get("/api/v1/models/faster-whisper-small/download")
        assert state.status_code == 200 and state.json()["download_state"]["state"] == "idle"
        started = client.post("/api/v1/models/faster-whisper-small/download")
        assert started.status_code == 202 and started.json()["download_state"]["state"] == "downloading"
        cancelled = client.post("/api/v1/models/faster-whisper-small/download/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["download_state"]["state"] == "cancelled"
        missing = client.post("/api/v1/models/unknown/download")
        assert missing.status_code == 404


def test_huggingface_credential_put_route_still_works(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "credentials.sqlite3")
    app = create_app(
        store=store,
        session_token="model-hub-token",
        bound_port=46739,
        session_id="model-hub-credentials",
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url="http://127.0.0.1:46739") as client:
        headers = {"Authorization": "Bearer model-hub-token"}
        saved = client.put("/api/v1/credentials/huggingface", headers=headers, json={"token": "hf-local-secret"})
        assert saved.status_code == 200 and saved.json() == {"configured": True}
        removed = client.delete("/api/v1/credentials/huggingface", headers=headers)
        assert removed.status_code == 200 and removed.json() == {"configured": False}
    store.close()
