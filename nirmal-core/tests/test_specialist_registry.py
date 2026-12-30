from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from nirmal.api import registry
from nirmal.api.registry import ArtifactLicense, ArtifactSpec, ModelSpec


EXPECTED_SPECIALISTS = {
    "yunet-face-router": (
        "face_detection_yunet_2023mar.onnx",
        232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "MIT",
    ),
    "codeformer-face": (
        "codeformer.pth",
        376637898,
        "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
        "NTU-S-Lab-1.0",
    ),
    "gfpgan-v1.4": (
        "GFPGANv1.4.pth",
        348632874,
        "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
        "Apache-2.0-with-third-party-exceptions",
    ),
    "restormer-defocus": (
        "single_image_defocus_deblurring.pth",
        104700429,
        "7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e",
        "MIT",
    ),
    "restormer-motion": (
        "motion_deblurring.pth",
        104700429,
        "194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31",
        "MIT",
    ),
}


def test_specialists_have_exact_artifact_pins_and_verified_license_provenance() -> None:
    assert set(registry.SPECIALIST_BY_ID) == set(EXPECTED_SPECIALISTS)
    assert len(registry.SPECIALIST_MODELS) == len(EXPECTED_SPECIALISTS)

    for specialist_id, (filename, byte_count, sha256, license_id) in EXPECTED_SPECIALISTS.items():
        specialist = registry.SPECIALIST_BY_ID[specialist_id]
        assert specialist.model_id == specialist_id
        assert len(specialist.artifacts) == 1
        artifact = specialist.artifacts[0]
        assert artifact.name == filename
        assert artifact.relative_path == f"restoration/specialists/{filename}"
        assert artifact.expected_bytes == byte_count
        assert artifact.sha256 == sha256
        assert artifact.license.license_id == license_id
        assert registry.artifact_license_is_verified(artifact.license)
        assert artifact.license.evidence
        assert artifact.source_repository
        assert artifact.source_path

    assert "non-commercial research" in registry.SPECIALIST_BY_ID["codeformer-face"].license_evidence
    assert "third-party" in registry.SPECIALIST_BY_ID["gfpgan-v1.4"].license_evidence
    assert registry.SPECIALIST_BY_ID["yunet-face-router"].required_hardware == ("cpu", "vram=0mb")


def test_specialists_are_separate_from_the_legacy_api_registry_and_catalog() -> None:
    assert len(registry.REGISTRY) == 7
    assert set(registry.BY_ID) == {model.model_id for model in registry.REGISTRY}
    assert set(registry.SPECIALIST_BY_ID).isdisjoint(registry.BY_ID)


def _add_fixture_specialist(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    content: bytes,
    relative_path: str = "restoration/specialists/fixture.bin",
    expected_bytes: int | None = None,
    sha256: str | None = None,
    artifact_count: int = 1,
) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

    license_record = ArtifactLicense("MIT", "MIT", "verified", "test fixture license evidence")
    artifact = ArtifactSpec(
        "fixture.bin",
        relative_path,
        len(content) if expected_bytes is None else expected_bytes,
        hashlib.sha256(content).hexdigest() if sha256 is None else sha256,
        license_record,
    )
    artifacts = (artifact,) if artifact_count == 1 else (artifact, artifact)
    model = ModelSpec("fixture-specialist", "Fixture Specialist", None, None, artifacts, "test fixture")
    monkeypatch.setitem(registry.SPECIALIST_BY_ID, model.model_id, model)


def test_verify_specialist_artifact_accepts_matching_local_size_and_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add_fixture_specialist(tmp_path, monkeypatch, content=b"checkpoint bytes")

    assert registry.verify_specialist_artifact("fixture-specialist", tmp_path) is True


@pytest.mark.parametrize(
    ("expected_bytes", "sha256"),
    [
        (100, None),
        (None, "0" * 64),
    ],
    ids=("size-mismatch", "sha256-mismatch"),
)
def test_verify_specialist_artifact_rejects_mismatched_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expected_bytes: int | None,
    sha256: str | None,
) -> None:
    _add_fixture_specialist(
        tmp_path,
        monkeypatch,
        content=b"checkpoint bytes",
        expected_bytes=expected_bytes,
        sha256=sha256,
    )

    assert registry.verify_specialist_artifact("fixture-specialist", tmp_path) is False


def test_verify_specialist_artifact_fails_closed_for_unknown_missing_and_incomplete_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert registry.verify_specialist_artifact("unknown-specialist", tmp_path) is False
    assert registry.verify_specialist_artifact("yunet-face-router", tmp_path / "missing-root") is False

    _add_fixture_specialist(tmp_path, monkeypatch, content=b"checkpoint bytes", sha256="")
    assert registry.verify_specialist_artifact("fixture-specialist", tmp_path) is False


def test_verify_specialist_artifact_rejects_paths_outside_the_models_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add_fixture_specialist(
        tmp_path,
        monkeypatch,
        content=b"checkpoint bytes",
        relative_path="../outside.bin",
    )

    assert registry.verify_specialist_artifact("fixture-specialist", tmp_path) is False


def test_verify_specialist_artifact_requires_exactly_one_pinned_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add_fixture_specialist(tmp_path, monkeypatch, content=b"checkpoint bytes", artifact_count=2)

    assert registry.verify_specialist_artifact("fixture-specialist", tmp_path) is False
