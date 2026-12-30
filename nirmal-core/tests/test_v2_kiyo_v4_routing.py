from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from nirmal.api import capabilities, model_hub as model_hub_module, registry
from nirmal.api.model_hub import LocalRuntime, ModelHub, ModelDownloadManager
from nirmal.api.registry import ArtifactLicense, ArtifactSpec, ModelSpec
from nirmal.api.v2_executor import ProductionV2Executor, V2StageBindings


def _test_model(model_id: str, files: dict[str, bytes]) -> ModelSpec:
    license_record = ArtifactLicense("Apache-2.0", "Apache-2.0", "verified", "test registry pin")
    artifacts = tuple(
        ArtifactSpec(
            name=Path(relative_path).name,
            relative_path=relative_path,
            expected_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            license=license_record,
        )
        for relative_path, payload in files.items()
    )
    return ModelSpec(model_id, model_id, "test", (), artifacts, "test registry pins")


def _catalog_models(root: Path) -> tuple[ModelSpec, ...]:
    layouts = {
        "rfdetr-seg-medium": {"v4/detector.safetensors": b"detector-weights", "v4/detector.json": b"detector-metadata"},
        "kiyo-v4": {
            "v4/detector.safetensors": b"detector-weights",
            "v4/detector.json": b"detector-metadata",
            "v4/restorer.safetensors": b"restorer-weights",
        },
        "flashvsr-plus": {"flashvsr-plus/turbo/dit.safetensors": b"flashvsr-weights"},
        "seedvr2-3b": {"seedvr2-3b/seedvr2_ema_3b.pth": b"seedvr2-weights"},
    }
    models: list[ModelSpec] = []
    for model_id, files in layouts.items():
        for relative_path, payload in files.items():
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        models.append(_test_model(model_id, files))
    return tuple(models)


def _hub_for_root(root: Path) -> ModelHub:
    runtime = LocalRuntime(
        environ={"NIRMAL_MODEL_AUTODISCOVERY": "0", "NIRMAL_WEIGHTS_ROOTS": str(root)},
        models_root=root / "unused-models",
        cache_seconds=0,
    )
    return ModelHub(runtime, ModelDownloadManager(runtime))


def test_catalog_verifies_and_caches_pinned_native_and_diffusion_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "weights"
    root.mkdir()
    models = _catalog_models(root)
    monkeypatch.setattr(registry, "REGISTRY", models)
    monkeypatch.setattr(registry, "BY_ID", {model.model_id: model for model in models})
    monkeypatch.setattr(model_hub_module, "detector_reason_for_root", lambda _root: None)
    original_hash = model_hub_module._sha256_file
    hashed_paths: list[str] = []

    def counted_hash(path: Path, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
        hashed_paths.append(str(path))
        return original_hash(path, *args, **kwargs)

    monkeypatch.setattr(model_hub_module, "_sha256_file", counted_hash)
    hub = _hub_for_root(root)
    hub.runtime.restoration_status = lambda settings=None: (  # type: ignore[method-assign]
        SimpleNamespace(ready=True, reason_code=None, weights_root=str(root))
        if settings is not None
        else SimpleNamespace(ready=False, reason_code="worker_disabled", weights_root=None)
    )
    hub.runtime.upscale_models = lambda: []  # type: ignore[method-assign]
    hub.runtime.subtitle_status = lambda: SimpleNamespace(available=False, reason_code="engine_not_installed", model_root=None)  # type: ignore[method-assign]

    first = {item["model_id"]: item for item in hub.catalog()}
    for model_id in ("rfdetr-seg-medium", "kiyo-v4", "flashvsr-plus", "seedvr2-3b"):
        assert first[model_id]["installed"] is True
        assert first[model_id]["verified"] is True
    for model_id in ("flashvsr-plus", "seedvr2-3b"):
        assert first[model_id]["ready"] is False
        assert first[model_id]["reason"] == "diffusion_runtime_not_installed"
    assert len(hashed_paths) == 5

    second = {item["model_id"]: item for item in hub.catalog()}
    assert len(hashed_paths) == 5
    assert all(second[model_id]["verified"] for model_id in ("rfdetr-seg-medium", "kiyo-v4", "flashvsr-plus", "seedvr2-3b"))

    changed_file = root / "flashvsr-plus/turbo/dit.safetensors"
    changed_file.write_bytes(b"x" * changed_file.stat().st_size)
    changed = {item["model_id"]: item for item in hub.catalog()}["flashvsr-plus"]
    assert changed["installed"] is True
    assert changed["verified"] is False
    assert changed["reason"] == "artifact_hash_mismatch"
    assert len(hashed_paths) == 6
    hub.close()


def test_kiyo_v4_readiness_needs_no_ltx_interpreter_and_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "weights"
    (root / "v4").mkdir(parents=True)
    (root / "v4/restorer.safetensors").write_bytes(b"restorer")
    (root / "v4/detector.safetensors").write_bytes(b"detector")
    (root / "v4/detector.json").write_text("{}", encoding="utf-8")
    runtime = LocalRuntime(
        environ={"NIRMAL_MODEL_AUTODISCOVERY": "0", "NIRMAL_WEIGHTS_ROOTS": str(root)},
        models_root=tmp_path / "models",
    )
    monkeypatch.setattr(model_hub_module, "detector_reason_for_root", lambda _root: None)
    original_import = model_hub_module.importlib.import_module
    engine = SimpleNamespace(check_kiyo_v4_availability=lambda _root: SimpleNamespace(available=True))

    def import_engine(name: str):
        if name == "nirmal.engines.kiyo_v4_engine":
            return engine
        return original_import(name)

    monkeypatch.setattr(model_hub_module.importlib, "import_module", import_engine)

    status = runtime.restoration_status({"model_id": "kiyo-v4"})
    assert status.ready is True
    assert status.weights_root == str(root)
    assert status.python_executable is None
    assert status.ltx_ready is False
    assert status.v4_ready is True
    aggregate = runtime.restoration_status()
    assert aggregate.ready is True
    assert aggregate.ltx_ready is False
    assert aggregate.v4_ready is True

    engine.check_kiyo_v4_availability = lambda _root: SimpleNamespace(available=False, code="v4_weights_missing")
    runtime.invalidate()
    missing_weights = runtime.restoration_status({"model_id": "kiyo-v4"})
    assert missing_weights.ready is False
    assert missing_weights.reason_code == "v4_weights_missing"

    def missing_engine(name: str):
        if name == "nirmal.engines.kiyo_v4_engine":
            raise ModuleNotFoundError(name)
        return original_import(name)

    monkeypatch.setattr(model_hub_module.importlib, "import_module", missing_engine)
    runtime.invalidate()
    absent_engine = runtime.restoration_status({"model_id": "kiyo-v4"})
    assert absent_engine.ready is False
    assert absent_engine.reason_code == "restoration_engine_not_installed"


def test_capabilities_allow_restore_only_with_native_kiyo_v4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities.shutil, "which", lambda name: f"C:\\tools\\{name}.exe")
    monkeypatch.setattr(model_hub_module, "detector_reason_for_root", lambda _root: None)
    runtime = SimpleNamespace(
        subtitle_status=lambda: SimpleNamespace(available=False, reason_code="model_missing"),
        verified_upscale_models=lambda: [],
        restoration_status=lambda: SimpleNamespace(ready=True, reason_code=None, ltx_ready=False, v4_ready=True),
        restoration_roots=lambda: [tmp_path],
    )

    pipeline = capabilities._pipeline_readiness(runtime)
    assert pipeline["components"]["restore"]["ready"] is True
    assert pipeline["components"]["ltx_worker"]["required"] is False
    assert pipeline["modes"]["restore_only"]["available"] is True
    assert pipeline["modes"]["restore_only"]["restoration_models_ready"] == ["kiyo-v4"]


def test_v2_executor_routes_kiyo_v4_to_native_worker_binding() -> None:
    seen: dict[str, object] = {}

    def create_worker(weights_root: str, *, device: str):
        seen.update(weights_root=weights_root, device=device)
        return object()

    executor = ProductionV2Executor(
        None,  # type: ignore[arg-type]
        runtime=SimpleNamespace(ltx_client=lambda *_args: pytest.fail("LTX worker must not be used")),
        bindings=V2StageBindings(create_restore_worker=create_worker),
    )
    status = SimpleNamespace(weights_root="C:/weights", python_executable=None)

    worker = executor._create_restore_worker({"model_id": "kiyo-v4"}, status, "cuda:0")

    assert worker is not None
    assert seen == {"weights_root": "C:/weights", "device": "cuda:0"}
