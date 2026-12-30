from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from nirmal.upscale import (
    QUALITY_PRESETS,
    StreamGeometry,
    create_spandrel_adapter,
    engine_status,
    get_model,
    list_models,
    registry,
)
from nirmal.upscale import loader
from nirmal.upscale.loader import ModelLoadError, load_model


def test_all_candidate_models_remain_unverified() -> None:
    models = list_models()
    assert len(models) == 11
    assert {model.family for model in models} == {"fast", "temporal", "generative"}
    assert QUALITY_PRESETS == ("fast", "balanced", "detail")
    assert sum(model.experimental for model in models) == 2
    pinned_ids = {
        "fast.realesrgan-x4plus",
        "fast.span",
        "fast.realplksr",
        "generative.seedvr2-3b",
        "generative.flashvsr-plus",
    }
    for model in models:
        status = engine_status(model.model_id)
        assert not status.available
        if model.model_id in pinned_ids:
            assert model.pinned_revision is not None
            assert model.expected_bytes is not None and model.expected_bytes > 0
            assert model.sha256 is not None and len(model.sha256) == 64
            assert status.state == "missing"
        else:
            assert model.pinned_revision is None
            assert model.expected_bytes is None
            assert model.sha256 is None
            assert status.state == "unverified"
            assert status.reason_code == "unverified"

    real_esrgan = get_model("fast.realesrgan-x4plus")
    assert real_esrgan is not None
    assert real_esrgan.supported_scales == (1.5, 2.0, 4.0)
    assert real_esrgan.scale_factors == (4.0,)
    assert real_esrgan.artifact_filename == "RealESRGAN_x4plus.safetensors"
    assert real_esrgan.sha256 == "37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb"
    assert real_esrgan.source_repository == "Comfy-Org/Real-ESRGAN"
    assert real_esrgan.code_license == "BSD-3-Clause"
    assert real_esrgan.checkpoint_license == "BSD-3-Clause"


def test_registry_lookup_and_unknown_status() -> None:
    assert get_model("fast.span") is not None
    assert get_model("missing.model") is None
    status = engine_status("missing.model")
    assert status.state == "unknown_model"
    assert status.reason_code == "unknown_model"
    assert not status.available


def test_engine_status_checks_missing_and_wrong_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = get_model("fast.span")
    assert base is not None
    spec = replace(
        base,
        artifact_filename="candidate.safetensors",
        sha256="0" * 64,
        code_license="MIT",
        checkpoint_license="MIT",
        source_repository="test-only invalid artifact",
        pinned_revision="test-only invalid revision",
        expected_bytes=len(b"real temporary bytes for hash comparison"),
    )
    monkeypatch.setitem(registry._MODEL_BY_ID, spec.model_id, spec)

    assert engine_status(spec.model_id, tmp_path).state == "missing"
    artifact = tmp_path / "candidate.safetensors"
    artifact.write_bytes(b"wrong size")
    assert engine_status(spec.model_id, tmp_path).state == "size_failed"
    artifact.write_bytes(b"real temporary bytes for hash comparison")
    assert engine_status(spec.model_id, tmp_path).state == "hash_failed"


def test_loader_rejects_direct_unpinned_spec_and_path(tmp_path: Path) -> None:
    spec = get_model("fast.span")
    assert spec is not None
    checkpoint = tmp_path / "untrusted.pth"
    checkpoint.write_bytes(b"not a checkpoint")

    with pytest.raises(ModelLoadError) as error:
        load_model(spec, checkpoint)

    assert error.value.reason_code == "unverified_artifact"


def test_registry_loads_private_snapshot_after_source_is_swapped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = b"verified safetensors bytes"
    replacement = b"different bytes swapped after verification"
    base = get_model("fast.span")
    assert base is not None
    spec = replace(
        base,
        artifact_filename="candidate.safetensors",
        expected_bytes=len(original),
        sha256=hashlib.sha256(original).hexdigest(),
        code_license="MIT",
        checkpoint_license="MIT",
        source_repository="test-only snapshot artifact",
        pinned_revision="test-only revision",
    )
    monkeypatch.setitem(registry._MODEL_BY_ID, spec.model_id, spec)
    source = tmp_path / spec.artifact_filename
    source.write_bytes(original)
    observed: dict[str, object] = {}

    def swap_source_and_load_snapshot(artifact: object) -> object:
        assert registry._is_verified_artifact(artifact)
        observed["snapshot_path"] = artifact.path
        observed["snapshot_is_symlink"] = artifact.path.is_symlink()
        source.write_bytes(replacement)
        observed["loaded_bytes"] = artifact.path.read_bytes()
        return object()

    monkeypatch.setattr(loader, "load_model", swap_source_and_load_snapshot)
    loaded = registry.load_verified_model(spec.model_id, tmp_path)

    assert loaded.status.available
    assert source.read_bytes() == replacement
    assert observed["snapshot_is_symlink"] is False
    assert observed["loaded_bytes"] == original
    assert not Path(observed["snapshot_path"]).exists()


def test_registry_removes_private_snapshot_when_loading_is_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"verified bytes before cancellation"
    base = get_model("fast.span")
    assert base is not None
    spec = replace(
        base,
        artifact_filename="candidate.safetensors",
        expected_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        code_license="MIT",
        checkpoint_license="MIT",
        source_repository="test-only cancellation artifact",
        pinned_revision="test-only revision",
    )
    monkeypatch.setitem(registry._MODEL_BY_ID, spec.model_id, spec)
    (tmp_path / spec.artifact_filename).write_bytes(payload)
    observed: dict[str, Path] = {}

    def cancel_load(artifact: object) -> object:
        assert registry._is_verified_artifact(artifact)
        observed["snapshot"] = artifact.path
        observed["directory"] = artifact.path.parent
        raise asyncio.CancelledError("injected model loading cancellation")

    monkeypatch.setattr(loader, "load_model", cancel_load)
    with pytest.raises(asyncio.CancelledError, match="injected model loading cancellation"):
        registry.load_verified_model(spec.model_id, tmp_path)

    assert not observed["snapshot"].exists()
    assert not observed["directory"].exists()


def test_spandrel_adapter_refuses_candidate_without_verified_artifact(tmp_path: Path) -> None:
    geometry = StreamGeometry(
        width=16,
        height=16,
        pix_fmt="rgb24",
        color_primaries="bt709",
        color_transfer="bt709",
        color_space="bt709",
        color_range="jpeg",
        fps_num=24,
        fps_den=1,
        frame_count=1,
        time_base_num=1,
        time_base_den=24,
    )

    with pytest.raises(ModelLoadError) as unverified_error:
        create_spandrel_adapter("temporal.realbasicvsr", tmp_path, geometry)
    assert unverified_error.value.reason_code == "unverified"

    with pytest.raises(ModelLoadError) as error:
        create_spandrel_adapter("fast.realesrgan-x4plus", tmp_path, geometry)

    assert error.value.reason_code == "missing"
