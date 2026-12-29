from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nirmal.api import app as app_module
from nirmal.api.app import create_app
from nirmal.api.registry import ArtifactLicense, ArtifactSpec, ModelSpec, model_descriptor
from nirmal.core import JobStore


TOKEN = "model-registry-license-test-token"
UNVERIFIED_LTX_LABEL = "Unverified (artifact-specific license evidence missing)"


def test_models_api_keeps_byte_pins_but_fails_closed_without_artifact_license_proof(tmp_path):
    store = JobStore(tmp_path / "models.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=45131,
        session_id="model-registry-test",
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url="http://127.0.0.1:45131") as client:
        response = client.get("/api/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200, response.text
    models = {model["model_id"]: model for model in response.json()["models"]}
    ltx = models["kiyo-ltx-v1.2"]
    assert ltx["license_id"] is None
    assert ltx["license_label"] == UNVERIFIED_LTX_LABEL
    assert ltx["license_status"] == "unverified"
    assert ltx["verification_state"] == "missing"
    assert ltx["local_available"] is False
    assert ltx["licenses"] == [
        {
            "license_id": None,
            "license_label": UNVERIFIED_LTX_LABEL,
            "license_status": "unverified",
            "license_evidence": ltx["licenses"][0]["license_evidence"],
        }
    ]
    assert "docs/weights.md:3" in ltx["licenses"][0]["license_evidence"]
    assert "docs/kiyo-ltx.md:67-69" in ltx["licenses"][0]["license_evidence"]
    assert "README.md:179-184" in ltx["licenses"][0]["license_evidence"]
    assert "LTX LICENSE and NOTICE files referenced by the Kukkiri docs are absent from reference/kukkiri" in ltx["licenses"][0]["license_evidence"]
    assert "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327" in ltx["licenses"][0]["license_evidence"]

    expected_identities = {
        ("detector.safetensors", "ltx-v1.2/detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"),
        ("detector.json", "ltx-v1.2/detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429"),
        ("restorer.safetensors", "ltx-v1.2/restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
        ("transformer.safetensors", "shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors", 13364075432, "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09"),
        ("vae.safetensors", "shared/ltx-2.5-22b-distilled/ltx-vae.safetensors", 1452269922, "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
        ("prompt.safetensors", "shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors", 8388704, "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511"),
        ("lora.safetensors", "ltx-v1.2/ltx-v1.2-lora.safetensors", 1308756368, "78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4"),
        ("detector-b32-fp16.onnx", "ltx-v1.2/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0"),
        ("detector-restore.safetensors", "detectors/detector-v2/detector.safetensors", 141176868, "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4"),
        ("detector-restore.json", "detectors/detector-v2/detector.json", 2552, "8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8"),
        ("detector-restore-b32-fp16.onnx", "detectors/detector-v2/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a"),
    }
    artifacts = ltx["expected_artifacts"]
    assert {(item["name"], item["relative_path"], item["expected_bytes"], item["sha256"]) for item in artifacts} == expected_identities
    assert len(artifacts) == len(expected_identities)
    assert all(
        artifact["license"] == {
            "license_id": None,
            "license_label": UNVERIFIED_LTX_LABEL,
            "license_status": "unverified",
            "license_evidence": ltx["licenses"][0]["license_evidence"],
        }
        for artifact in artifacts
    )

    kiyo_v4 = models["kiyo-v4"]
    assert kiyo_v4["license_id"] is None
    assert kiyo_v4["license_status"] == "unverified"
    v4_evidence = kiyo_v4["licenses"][0]["license_evidence"]
    assert "LICENSE-EXCEPTION.md grants broad additional GPL section 7 permission" in v4_evidence
    assert "Kiyo v4 and Kiyo LTX tables pin the same detector bytes" in v4_evidence
    assert "label Kiyo LTX weights LTX-2.x Community licensed" in v4_evidence
    assert "cannot resolve the conflicting source labels for this detector" in v4_evidence
    assert all(
        artifact["license"]["license_id"] is None
        and artifact["license"]["license_status"] == "unverified"
        for artifact in kiyo_v4["expected_artifacts"]
    )
    ltx_hashes = {artifact["sha256"] for artifact in ltx["expected_artifacts"]}
    assert {artifact["sha256"] for artifact in kiyo_v4["expected_artifacts"]} <= ltx_hashes
    v4_detector = next(
        artifact for artifact in kiyo_v4["expected_artifacts"] if artifact["name"] == "detector.safetensors"
    )
    ltx_detector = next(
        artifact for artifact in ltx["expected_artifacts"] if artifact["name"] == "detector.safetensors"
    )
    assert v4_detector["sha256"] == ltx_detector["sha256"]
    assert v4_detector["license"] == ltx_detector["license"]

    rfdetr = models["rfdetr-seg-medium"]
    assert rfdetr["license_id"] is None
    assert rfdetr["license_status"] == "unverified"
    assert all(artifact["license"]["license_id"] is None for artifact in rfdetr["expected_artifacts"])
    restore_detector = next(
        artifact for artifact in kiyo_v4["expected_artifacts"]
        if artifact["sha256"] == "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4"
    )
    assert restore_detector["license"]["license_id"] is None
    assert restore_detector["license"]["license_status"] == "unverified"


def test_model_descriptor_preserves_mixed_license_fields_per_artifact():
    gpl = ArtifactLicense("fixture-license-a", "Fixture License A", "verified", "fixture evidence A")
    ltx = ArtifactLicense("fixture-license-b", "Fixture License B", "verified", "fixture evidence B")
    model = ModelSpec(
        "mixed-fixture",
        "Mixed fixture",
        "1",
        None,
        (
            ArtifactSpec("detector.safetensors", "detector.safetensors", 4, "a" * 64, gpl),
            ArtifactSpec("transformer.safetensors", "transformer.safetensors", 8, "b" * 64, ltx),
        ),
        "fixture evidence",
    )

    descriptor = model_descriptor(model)
    assert descriptor["license_id"] is None
    assert descriptor["license_label"] == "Fixture License A + Fixture License B"
    assert descriptor["license_status"] == "verified"
    assert {entry["license_id"] for entry in descriptor["licenses"]} == {"fixture-license-a", "fixture-license-b"}
    assert {artifact["license"]["license_id"] for artifact in descriptor["expected_artifacts"]} == {
        "fixture-license-a",
        "fixture-license-b",
    }

    unresolved = ArtifactLicense(
        "fixture-license-a",
        "Unverified fixture evidence",
        "unverified",
        "only a fixture; no license claim",
    )
    unresolved_model = ModelSpec(
        "unresolved-fixture",
        "Unresolved fixture",
        "1",
        None,
        (ArtifactSpec("artifact.bin", "artifact.bin", 4, "c" * 64, unresolved),),
        "fixture evidence",
    )
    unresolved_descriptor = model_descriptor(unresolved_model)
    assert unresolved_descriptor["license_id"] is None
    assert unresolved_descriptor["license_status"] == "unverified"


@pytest.mark.parametrize(
    "artifact_kwargs",
    [
        {"expected_bytes": None},
        {"sha256": None},
        {"license": ArtifactLicense("unknown", "GPL", "verified", "evidence")},
        {"license": ArtifactLicense("test-license", "  ", "verified", "evidence")},
        {"license": ArtifactLicense("test-license", "Test License", "verified", "  ")},
    ],
)
def test_weight_import_requires_complete_byte_and_license_evidence(tmp_path, monkeypatch, artifact_kwargs):
    payload = b"verified fixture artifact"
    path = tmp_path / "artifact.bin"
    path.write_bytes(payload)
    license_record = ArtifactLicense("test-license", "Test License", "verified", "checked fixture evidence")
    kwargs = {"expected_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "license": license_record}
    kwargs.update(artifact_kwargs)
    artifact = ArtifactSpec("artifact.bin", "artifact.bin", **kwargs)
    model = ModelSpec("fixture", "Fixture", "v1", None, (artifact,), "test fixture")
    monkeypatch.setattr(app_module, "REGISTRY", (model,))

    (record,) = app_module._scan_root_for_import(tmp_path, threading.Event())

    assert record.verification_state == "unverified"
    if artifact.license.license_id and artifact.license.license_id.strip().casefold() == "unknown":
        assert record.license_id is None


@pytest.mark.parametrize(
    ("source_bytes", "scan_sizes", "expected_state"),
    [
        (None, False, "missing"),
        (b"wrong-size", False, "mismatch"),
        (b"xyz", False, "mismatch"),
        (b"abc", True, "unverified"),
    ],
)
def test_unverified_local_artifact_records_do_not_claim_registry_license(
    tmp_path, monkeypatch, source_bytes, scan_sizes, expected_state
):
    path = tmp_path / "artifact.bin"
    if source_bytes is not None:
        path.write_bytes(source_bytes)
    artifact = ArtifactSpec(
        "artifact.bin",
        "artifact.bin",
        expected_bytes=3,
        sha256=hashlib.sha256(b"abc").hexdigest(),
        license=ArtifactLicense("gpl-3.0-only", "GPL-3.0-only", "verified", "checked fixture evidence"),
    )
    model = ModelSpec("fixture", "Fixture", "v1", None, (artifact,), "test fixture")
    monkeypatch.setattr(app_module, "REGISTRY", (model,))

    records = app_module._scan_root_sizes(tmp_path) if scan_sizes else app_module._scan_root_for_import(tmp_path, threading.Event())

    (record,) = records
    assert record.verification_state == expected_state
    assert record.license_id is None


def test_exactly_verified_local_artifact_may_claim_registry_license(tmp_path, monkeypatch):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"abc")
    artifact = ArtifactSpec(
        "artifact.bin",
        "artifact.bin",
        expected_bytes=3,
        sha256=hashlib.sha256(b"abc").hexdigest(),
        license=ArtifactLicense("gpl-3.0-only", "GPL-3.0-only", "verified", "checked fixture evidence"),
    )
    model = ModelSpec("fixture", "Fixture", "v1", None, (artifact,), "test fixture")
    monkeypatch.setattr(app_module, "REGISTRY", (model,))

    (record,) = app_module._scan_root_for_import(tmp_path, threading.Event())

    assert record.verification_state == "verified"
    assert record.license_id == "gpl-3.0-only"


def test_model_descriptor_does_not_promote_placeholder_license_fields():
    placeholder = ArtifactLicense(" unknown ", "Fixture License", "verified", "fixture evidence")
    model = ModelSpec(
        "placeholder-fixture",
        "Placeholder fixture",
        "v1",
        None,
        (ArtifactSpec("artifact.bin", "artifact.bin", 4, "d" * 64, placeholder),),
        "fixture evidence",
    )

    descriptor = model_descriptor(model)

    assert descriptor["license_id"] is None
    assert descriptor["license_status"] == "unverified"
    assert descriptor["expected_artifacts"][0]["license"]["license_id"] is None
