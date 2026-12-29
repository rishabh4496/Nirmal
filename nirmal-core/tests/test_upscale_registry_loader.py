from __future__ import annotations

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
from nirmal.upscale.loader import ModelLoadError, load_model


def test_all_candidate_models_remain_unverified() -> None:
    models = list_models()
    assert len(models) == 11
    assert {model.family for model in models} == {"fast", "temporal", "generative"}
    assert QUALITY_PRESETS == ("fast", "balanced", "detail")
    assert sum(model.experimental for model in models) == 2
    for model in models:
        assert model.pinned_revision is None
        assert model.expected_bytes is None
        assert model.sha256 is None
        if model.model_id != "fast.realesrgan-x4plus":
            assert model.source_repository is None
            assert model.artifact_filename is None
            assert model.code_license is None
            assert model.checkpoint_license is None
        status = engine_status(model.model_id)
        assert status.state == "unverified"
        assert status.reason_code == "unverified"
        assert not status.available

    real_esrgan = get_model("fast.realesrgan-x4plus")
    assert real_esrgan is not None
    assert real_esrgan.supported_scales == (4.0,)
    assert real_esrgan.scale_factors == (4.0,)
    assert real_esrgan.artifact_filename == "RealESRGAN_x4plus.pth"
    assert real_esrgan.sha256 is None
    assert real_esrgan.source_repository is not None
    assert real_esrgan.code_license == "BSD-3-Clause"
    assert real_esrgan.checkpoint_license == "BSD-3-Clause"
    status = engine_status(real_esrgan.model_id)
    assert "pinned_revision" in status.reason
    assert "expected_bytes" in status.reason
    assert "sha256" in status.reason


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


def test_loader_refuses_pickle_model_files_without_loading_them(tmp_path: Path) -> None:
    spec = get_model("fast.span")
    assert spec is not None
    checkpoint = tmp_path / "untrusted.pth"
    checkpoint.write_bytes(b"not a checkpoint")

    with pytest.raises(ModelLoadError) as error:
        load_model(spec, checkpoint)

    assert error.value.reason_code == "unsafe_format"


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

    with pytest.raises(ModelLoadError) as error:
        create_spandrel_adapter("fast.realesrgan-x4plus", tmp_path, geometry)

    assert error.value.reason_code == "unverified"
    assert "pinned_revision" in str(error.value)
    assert "sha256" in str(error.value)
