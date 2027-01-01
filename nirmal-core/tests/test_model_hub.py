"""Model Hub routes, verified downloader selection, and local artifact safety."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import replace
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


# -- installed-app download state ------------------------------------------

_SMALL_LTX = {"lora.safetensors": b"lora-bytes", "vae.safetensors": b"vae-bytes", "detector.json": b"{}"}


def _shrink_ltx(monkeypatch, tmp_path: Path):
    """Swap the multi-GB LTX pins for tiny ones and hide the real Kukkiri tree."""
    from nirmal.api import registry
    from nirmal.models import kukkiri_weights

    original = registry.BY_ID["kiyo-ltx-v1.2"]
    model = replace(original, artifacts=tuple(
        replace(a, expected_bytes=len(_SMALL_LTX[a.name]), sha256=hashlib.sha256(_SMALL_LTX[a.name]).hexdigest())
        for a in original.artifacts
        if a.name in _SMALL_LTX
    ))
    monkeypatch.setattr(registry, "REGISTRY", (model,))
    monkeypatch.setattr(kukkiri_weights, "REGISTRY", (model,))
    monkeypatch.setitem(registry.BY_ID, model.model_id, model)
    monkeypatch.setattr(model_hub_module, "DOCUMENTED_KUKKIRI_MODELS_ROOT", tmp_path / "no-kukkiri")
    return model


def _write_model(root: Path, model) -> None:
    for artifact in model.artifacts:
        path = root / artifact.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_SMALL_LTX[artifact.name])


def _disk_hub(tmp_path: Path) -> ModelHub:
    return ModelHub.for_store_dir(tmp_path / "state", environ={}, models_root=tmp_path / "models")


def _ltx_card(hub: ModelHub) -> dict:
    return next(item for item in hub.catalog() if item["model_id"] == "kiyo-ltx-v1.2")


def _fake_download(monkeypatch, model) -> None:
    import nirmal.models.downloader as model_downloader

    def download(_model_id, model_root, **_kwargs):  # type: ignore[no-untyped-def]
        _write_model(Path(model_root), model)
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok")

    monkeypatch.setattr(model_downloader, "download_model", download)


def test_downloaded_ltx_is_verified_and_stays_verified_after_restart(tmp_path: Path, monkeypatch) -> None:
    model = _shrink_ltx(monkeypatch, tmp_path)
    _fake_download(monkeypatch, model)
    hub = _disk_hub(tmp_path)

    hub.downloads._run_registry(model, _DownloadRecord(model.model_id))

    assert _ltx_card(hub)["verified"] is True
    restarted = _disk_hub(tmp_path)
    assert _ltx_card(restarted)["verified"] is True

    changed = restarted.runtime.restoration_download_root() / model.artifacts[0].relative_path
    changed.write_bytes(changed.read_bytes()[::-1])
    os.utime(changed, ns=(1, 1))
    assert _ltx_card(_disk_hub(tmp_path))["verified"] is False


def test_adopting_a_weights_folder_verifies_ltx_and_reverify_never_downloads(tmp_path: Path, monkeypatch) -> None:
    import nirmal.models.downloader as model_downloader

    model = _shrink_ltx(monkeypatch, tmp_path)
    external = tmp_path / "kukkiri" / "models"
    _write_model(external, model)
    hub = _disk_hub(tmp_path)

    hub.import_kukkiri(str(external))

    card = _ltx_card(hub)
    assert card["verified"] is True
    assert card["local_path"] == str(external.resolve())

    def refuse(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("re-verifying an adopted copy must not download it again")

    monkeypatch.setattr(model_downloader, "download_model", refuse)
    record = _DownloadRecord(model.model_id)
    assert hub.downloads._run_registry(model, record) == ("completed", "already_installed")
    assert record.bytes_done == record.bytes_total == sum(len(value) for value in _SMALL_LTX.values())


def test_download_start_removes_only_abandoned_staging_folders(tmp_path: Path, monkeypatch) -> None:
    model = _shrink_ltx(monkeypatch, tmp_path)
    _fake_download(monkeypatch, model)
    hub = _disk_hub(tmp_path)
    root = hub.runtime.restoration_download_root()
    abandoned, active = root / ".nirmal-model-download-00000000000000de", root / ".nirmal-model-download-00000000000000a1"
    for folder in (abandoned, active):
        folder.mkdir(parents=True)
        (folder / "001-transformer.part").write_bytes(b"half")
    os.utime(abandoned / "001-transformer.part", (1, 1))
    os.utime(abandoned, (1, 1))

    hub.downloads._run_registry(model, _DownloadRecord(model.model_id))

    assert not abandoned.exists()
    assert active.exists()


def test_packaged_core_keeps_models_in_local_appdata_even_when_imported_from_source(tmp_path: Path) -> None:
    from nirmal.model_paths import default_models_root

    payload = tmp_path / "nirmal-core-runtime"
    core = payload / "nirmal-core"
    core.mkdir(parents=True)
    (core / "pyproject.toml").write_text("", encoding="utf-8")
    env = {"LOCALAPPDATA": str(tmp_path / "appdata")}

    assert default_models_root(core_root=core, environ=env) == core / "models"
    (payload / "stage-manifest.json").write_text("{}", encoding="utf-8")
    assert default_models_root(core_root=core, environ=env) == tmp_path / "appdata" / "Nirmal" / "models"
    env["NIRMAL_MODELS_ROOT"] = str(tmp_path / "custom")
    assert default_models_root(core_root=core, environ=env) == tmp_path / "custom"


@pytest.mark.parametrize("ltx_reason", ["worker_disabled", "weights_unavailable"])
def test_ltx_card_is_not_ready_just_because_another_restorer_is(tmp_path: Path, monkeypatch, ltx_reason: str) -> None:
    from nirmal.api.model_hub import RestorationStatus

    model = _shrink_ltx(monkeypatch, tmp_path)
    unadopted = tmp_path / "unadopted"
    _write_model(unadopted, model)
    monkeypatch.setattr(model_hub_module, "DOCUMENTED_KUKKIRI_MODELS_ROOT", unadopted)
    hub = _disk_hub(tmp_path)

    def status(settings=None):  # type: ignore[no-untyped-def]
        if settings and settings.get("model_id") == "kiyo-ltx-v1.2":
            return RestorationStatus(False, ltx_reason)
        return RestorationStatus(True, None)  # Kiyo v4 satisfies the aggregate.

    monkeypatch.setattr(hub.runtime, "restoration_status", status)

    card = _ltx_card(hub)

    assert card["ready"] is False
    assert card["reason"] == "discovered_in_unadopted_root"


def test_progress_covers_the_whole_model_not_each_file(tmp_path: Path, monkeypatch) -> None:
    import nirmal.models.downloader as model_downloader

    model = _shrink_ltx(monkeypatch, tmp_path)
    record = _DownloadRecord(model.model_id)
    seen: list[tuple[str, int, int | None]] = []

    def download(_model_id, model_root, *, progress, **_kwargs):  # type: ignore[no-untyped-def]
        for artifact in model.artifacts:
            for stage in ("downloading", "verifying"):
                progress(SimpleNamespace(stage=stage, artifact_name=artifact.name, bytes_done=artifact.expected_bytes, bytes_total=artifact.expected_bytes))
                seen.append((record.state, record.bytes_done, record.bytes_total))
        _write_model(Path(model_root), model)
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok")

    monkeypatch.setattr(model_downloader, "download_model", download)
    _disk_hub(tmp_path).downloads._run_registry(model, record)

    total, done = sum(a.expected_bytes for a in model.artifacts), 0
    expected = []
    for artifact in model.artifacts:
        done += artifact.expected_bytes
        expected += [("downloading", done, total), ("verifying", done, total)]
    assert seen == expected


def _blocking_download(monkeypatch, model, *, block: threading.Event) -> None:
    import nirmal.models.downloader as model_downloader

    def download(_model_id, model_root, *, cancel_event, **_kwargs):  # type: ignore[no-untyped-def]
        if block.is_set():
            assert cancel_event.wait(10)
            return SimpleNamespace(status="cancelled", reason_code="cancelled", reason="stopped")
        _write_model(Path(model_root), model)
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok")

    monkeypatch.setattr(model_downloader, "download_model", download)


def test_download_interrupted_by_app_shutdown_continues_on_the_next_start(tmp_path: Path, monkeypatch) -> None:
    model = _shrink_ltx(monkeypatch, tmp_path)
    block = threading.Event()
    block.set()
    _blocking_download(monkeypatch, model, block=block)
    hub = _disk_hub(tmp_path)
    hub.downloads.start(model.model_id)
    hub.close()
    block.clear()

    restarted = _disk_hub(tmp_path)
    restarted.downloads._records[model.model_id].thread.join(10)

    assert restarted.downloads.state(model.model_id)["state"] == "completed"
    assert _disk_hub(tmp_path).downloads.state(model.model_id)["state"] == "idle"


@pytest.mark.parametrize("ending", ["cancelled", "failed"])
def test_cancelled_or_failed_download_is_not_restarted(tmp_path: Path, monkeypatch, ending: str) -> None:
    import nirmal.models.downloader as model_downloader

    model = _shrink_ltx(monkeypatch, tmp_path)
    block = threading.Event()
    block.set()
    _blocking_download(monkeypatch, model, block=block)
    if ending == "failed":
        monkeypatch.setattr(
            model_downloader, "download_model",
            lambda *_a, **_k: SimpleNamespace(status="failed", reason_code="download_failed", reason="offline"),
        )
    hub = _disk_hub(tmp_path)
    hub.downloads.start(model.model_id)
    if ending == "cancelled":
        hub.downloads.cancel(model.model_id)
    else:
        hub.downloads._records[model.model_id].thread.join(10)
    assert hub.downloads.state(model.model_id)["state"] == ending

    assert _disk_hub(tmp_path).downloads.state(model.model_id)["state"] == "idle"


def test_subtitle_progress_counts_the_whole_checkpoint_from_the_first_file(tmp_path: Path, monkeypatch) -> None:
    from nirmal.subtitles import download as subtitle_download
    from nirmal.subtitles import engine

    sizes = dict(engine._CHECKPOINT_BY_ID["faster-whisper-tiny"].file_sizes)
    record = _DownloadRecord("faster-whisper-tiny")
    seen: list[tuple[int, int | None]] = []

    def download(_root, *, progress, **_kwargs):  # type: ignore[no-untyped-def]
        for name, size in sizes.items():
            progress(SimpleNamespace(stage="downloading", filename=name, bytes_done=size, bytes_total=size))
            seen.append((record.bytes_done, record.bytes_total))
        return SimpleNamespace(status="installed", reason_code="installed", reason="ok")

    monkeypatch.setattr(subtitle_download, "download_checkpoint", download)
    ModelDownloadManager(_runtime(tmp_path))._run_subtitle(record)

    assert [total for _, total in seen] == [sum(sizes.values())] * len(sizes)
    assert [done for done, _ in seen] == [sum(list(sizes.values())[: i + 1]) for i in range(len(sizes))]


def test_downloaded_diffusion_upscaler_says_its_runtime_is_missing(tmp_path: Path, monkeypatch) -> None:
    hub = _disk_hub(tmp_path)
    spec = next(m for m in hub.runtime.upscale_models() if m.model_id == "generative.seedvr2-3b")
    path = hub.runtime.upscale_download_root() / spec.artifact_filename
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    monkeypatch.setattr(model_hub_module, "_cached_registry_pin_matches", lambda *_a: True)
    monkeypatch.setattr(hub.runtime, "upscale_status", lambda _id: SimpleNamespace(available=False, reason_code="format_failed"))

    card = next(item for item in hub.catalog() if item["model_id"] == spec.model_id)

    assert card["verified"] is True and card["ready"] is False
    assert card["reason"] == "diffusion_runtime_not_installed"


def test_models_without_any_pin_report_that_instead_of_a_missing_binding(tmp_path: Path) -> None:
    cards = {item["model_id"]: item for item in _disk_hub(tmp_path).catalog()}

    for model_id in ("open-jasna-ltx", "ltx-2.5-ic-loras"):
        assert cards[model_id]["reason"] == "no_pinned_artifacts"


def _age(folder: Path) -> None:
    for entry in [*folder.rglob("*"), folder]:
        os.utime(entry, (1, 1))


def test_staging_cleanup_leaves_user_folders_and_open_downloads_alone(tmp_path: Path) -> None:
    root = tmp_path / "models"
    backup = root / ".nirmal-model-download-backup"
    mixed = root / ".nirmal-model-download-0123456789abcdef"
    busy = root / ".nirmal-model-download-fedcba9876543210"
    for folder, name in ((backup, "001-a.part"), (mixed, "user-notes.txt"), (busy, "001-done.part")):
        folder.mkdir(parents=True)
        (folder / name).write_bytes(b"keep")
        _age(folder)
    with (busy / "002-writing.part").open("wb") as stream:
        stream.write(b"half")
        stream.flush()
        _age(busy)
        model_hub_module._remove_abandoned_staging(root)
        assert (busy / "001-done.part").exists()

    assert (backup / "001-a.part").exists()
    assert (mixed / "user-notes.txt").exists()


def test_ltx_is_not_ready_when_a_weight_file_is_truncated(tmp_path: Path, monkeypatch) -> None:
    from nirmal.api.model_hub import RestorationStatus

    model = _shrink_ltx(monkeypatch, tmp_path)
    hub = _disk_hub(tmp_path)
    root = hub.runtime.restoration_download_root()
    _write_model(root, model)
    (root / model.artifacts[0].relative_path).write_bytes(b"x")
    monkeypatch.setattr(hub.runtime, "restoration_status", lambda settings=None: RestorationStatus(True, None))

    card = _ltx_card(hub)

    assert card["ready"] is False and card["reason"] == "size_mismatch"


def test_a_replaced_file_does_not_inherit_the_earlier_verification(tmp_path: Path) -> None:
    hub = _disk_hub(tmp_path)
    path = tmp_path / "weights.bin"
    path.write_bytes(b"good")
    digest = hashlib.sha256(b"good").hexdigest()
    hub.manifest.record_verified([(path, digest, model_hub_module._file_stamp(path))])
    assert hub.manifest.is_verified(path, digest)
    before = path.stat()

    other = tmp_path / "other.bin"
    other.write_bytes(b"evil")
    os.replace(other, path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    assert not _disk_hub(tmp_path).manifest.is_verified(path, digest)


def test_catalog_prefers_the_verified_copy_over_a_damaged_one(tmp_path: Path, monkeypatch) -> None:
    model = _shrink_ltx(monkeypatch, tmp_path)
    damaged = tmp_path / "kukkiri" / "models"
    _write_model(damaged, model)
    first = damaged / model.artifacts[0].relative_path
    first.write_bytes(first.read_bytes()[::-1])
    hub = _disk_hub(tmp_path)
    hub.manifest.adopt(damaged, None)
    _write_model(hub.runtime.restoration_download_root(), model)

    assert hub.downloads._verify_existing_copy(model, _DownloadRecord(model.model_id))

    assert _ltx_card(hub)["verified"] is True


def test_cancel_right_after_start_works_even_when_saving_is_slow(tmp_path: Path, monkeypatch) -> None:
    model = _shrink_ltx(monkeypatch, tmp_path)
    block = threading.Event()
    block.set()
    _blocking_download(monkeypatch, model, block=block)
    hub = _disk_hub(tmp_path)
    saving, release = threading.Event(), threading.Event()
    remember = hub.manifest.set_pending_download

    def slow(model_id: str, pending: bool) -> None:
        if pending:
            saving.set()
            release.wait(5)
        remember(model_id, pending)

    monkeypatch.setattr(hub.manifest, "set_pending_download", slow)
    starter = threading.Thread(target=hub.downloads.start, args=(model.model_id,))
    starter.start()
    assert saving.wait(5)
    errors: list[BaseException] = []

    def cancel() -> None:
        try:
            hub.downloads.cancel(model.model_id)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    canceller = threading.Thread(target=cancel)
    canceller.start()
    release.set()
    starter.join(10)
    canceller.join(10)

    assert errors == []
    assert hub.downloads.state(model.model_id)["state"] == "cancelled"


def test_user_cancel_stays_cancelled_when_the_app_closes_straight_away(tmp_path: Path, monkeypatch) -> None:
    import nirmal.models.downloader as model_downloader

    model = _shrink_ltx(monkeypatch, tmp_path)
    finish = threading.Event()

    def download(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        finish.wait(20)
        return SimpleNamespace(status="cancelled", reason_code="cancelled", reason="stopped")

    monkeypatch.setattr(model_downloader, "download_model", download)
    hub = _disk_hub(tmp_path)
    hub.downloads.start(model.model_id)
    monkeypatch.setattr(threading.Thread, "join", lambda self, timeout=None: None)
    hub.downloads.cancel(model.model_id)
    hub.close()
    monkeypatch.undo()
    finish.set()
    hub.downloads._records[model.model_id].thread.join(10)

    assert hub.manifest.pending_downloads() == []


def test_a_retry_keeps_its_pending_marker_when_the_old_attempt_finishes_late(tmp_path: Path, monkeypatch) -> None:
    model = _shrink_ltx(monkeypatch, tmp_path)
    block = threading.Event()
    block.set()
    _blocking_download(monkeypatch, model, block=block)
    hub = _disk_hub(tmp_path)
    hub.downloads.start(model.model_id)
    retry = _DownloadRecord(model.model_id, state="downloading")
    old = hub.downloads._records[model.model_id]
    hub.downloads._records[model.model_id] = retry

    old.cancel_event.set()
    old.thread.join(10)

    assert hub.manifest.pending_downloads() == [model.model_id]


def test_app_shutdown_asks_the_downloader_to_keep_its_partial_file_but_cancel_does_not(tmp_path: Path, monkeypatch) -> None:
    import nirmal.models.downloader as model_downloader

    model = _shrink_ltx(monkeypatch, tmp_path)
    started = threading.Event()
    events: list[threading.Event] = []

    def download(_model_id, _root, *, cancel_event, **_kwargs):  # type: ignore[no-untyped-def]
        events.append(cancel_event)
        started.set()
        assert cancel_event.wait(10)
        return SimpleNamespace(status="cancelled", reason_code="cancelled", reason="stopped")

    monkeypatch.setattr(model_downloader, "download_model", download)
    for stop in ("cancel", "close"):
        hub = _disk_hub(tmp_path)
        started.clear()
        if not hub.downloads._records:
            hub.downloads.start(model.model_id)
        assert started.wait(10)
        hub.downloads.cancel(model.model_id) if stop == "cancel" else hub.close()
        assert getattr(events[-1], "keep_partial", False) is (stop == "close")
