"""Evidence-backed model registry metadata for the Stage 1 API."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ArtifactLicense:
    license_id: str | None
    license_label: str | None
    status: str
    evidence: str


_LICENSE_PLACEHOLDERS = frozenset({"", "unknown", "unverified", "none", "null", "n/a", "not established"})


def _usable_license_text(value: str | None) -> bool:
    return isinstance(value, str) and value.strip().casefold() not in _LICENSE_PLACEHOLDERS


def artifact_license_is_verified(license: ArtifactLicense) -> bool:
    """Return true only for a complete, non-placeholder artifact license record."""
    return (
        license.status == "verified"
        and _usable_license_text(license.license_id)
        and _usable_license_text(license.license_label)
        and _usable_license_text(license.evidence)
    )


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    name: str
    relative_path: str
    expected_bytes: int | None
    sha256: str | None
    license: ArtifactLicense


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    display_name: str
    version: str | None
    required_hardware: tuple[str, ...] | None
    artifacts: tuple[ArtifactSpec, ...]
    evidence: str

    @property
    def licenses(self) -> tuple[ArtifactLicense, ...]:
        """Distinct license records represented by this model's pinned artifacts."""
        evidence_by_identity: dict[tuple[str | None, str | None, str], list[str]] = {}
        for artifact in self.artifacts:
            license_record = artifact.license
            identity = (
                license_record.license_id,
                license_record.license_label,
                license_record.status,
            )
            evidences = evidence_by_identity.setdefault(identity, [])
            if license_record.evidence and license_record.evidence not in evidences:
                evidences.append(license_record.evidence)
        return tuple(
            ArtifactLicense(license_id, label, status, "; ".join(evidences))
            for (license_id, label, status), evidences in evidence_by_identity.items()
        )

    @property
    def license_id(self) -> str | None:
        """Return an ID only when every artifact has the same verified license."""
        if not self.artifacts or any(
            not artifact_license_is_verified(artifact.license) for artifact in self.artifacts
        ):
            return None
        ids = {artifact.license.license_id for artifact in self.artifacts}
        return next(iter(ids)) if len(ids) == 1 else None

    @property
    def license_label(self) -> str | None:
        labels = list(dict.fromkeys(
            license_record.license_label
            for license_record in self.licenses
            if _usable_license_text(license_record.license_label)
        ))
        if not labels:
            return None
        return " + ".join(labels)

    @property
    def license_status(self) -> str:
        if not self.artifacts:
            return "unknown"
        statuses = {artifact.license.status for artifact in self.artifacts}
        if all(artifact_license_is_verified(artifact.license) for artifact in self.artifacts):
            return "verified"
        if "unverified" in statuses or any(
            artifact.license.status == "verified" and not artifact_license_is_verified(artifact.license)
            for artifact in self.artifacts
        ):
            return "unverified"
        return "unknown"

    @property
    def license_evidence(self) -> str:
        return "; ".join(
            f"{license_record.license_label or license_record.license_id or 'Unknown'}: {license_record.evidence}"
            for license_record in self.licenses
        )


_GPL_KIYO_V4_EVIDENCE = (
    "reference/kukkiri/docs/weights.md:3-4; reference/kukkiri/README.md:179-182; "
    "reference/kukkiri/LICENSE-EXCEPTION.md:11-14; "
    "reference/kukkiri/kukkiri/weights.py:20-24 (RELEASES['v4'] artifact identities)"
)
_GPL_SHARED_DETECTOR_EVIDENCE = (
    "reference/kukkiri/docs/weights.md:3-4,21-28; reference/kukkiri/README.md:179-182; "
    "reference/kukkiri/LICENSE-EXCEPTION.md:11-14; "
    "reference/kukkiri/kukkiri/weights.py:91-95 (RESTORE_DETECTORS['v2'] artifact identities)"
)
_UNVERIFIED_KIYO_LTX_EVIDENCE = (
    "reference/kukkiri/docs/weights.md:3 and docs/kiyo-ltx.md:67-69 describe Kiyo LTX weights as LTX-2.x "
    "Community licensed; README.md:181-184 explicitly says Kiyo LTX weights are not GPL. These are model-level "
    "statements and do not bind a license to this exact artifact hash. The referenced LTX LICENSE and NOTICE files "
    "are on Hugging Face and absent from reference/kukkiri. Artifact byte identity is pinned separately by "
    "reference/kukkiri/kukkiri/weights.py:29-37 (RELEASES['ltx-v1.2']) and reference/kukkiri/kukkiri/weights.py:91-95 (shared RESTORE_DETECTORS['v2'])."
)

GPL_LICENSE = ArtifactLicense("gpl-3.0-only", "GPL-3.0-only", "verified", _GPL_KIYO_V4_EVIDENCE)
GPL_SHARED_DETECTOR_LICENSE = ArtifactLicense(
    "gpl-3.0-only", "GPL-3.0-only", "verified", _GPL_SHARED_DETECTOR_EVIDENCE
)
UNVERIFIED_KIYO_LTX_LICENSE = ArtifactLicense(
    None,
    "Unverified (artifact-specific license evidence missing)",
    "unverified",
    _UNVERIFIED_KIYO_LTX_EVIDENCE,
)
def _artifact(name: str, relative_path: str, expected_bytes: int | None, sha256: str | None, license: ArtifactLicense) -> ArtifactSpec:
    return ArtifactSpec(name, relative_path, expected_bytes, sha256, license)


_RESTORE_DETECTOR_V2 = (
    _artifact(
        "detector-restore.safetensors",
        "detectors/detector-v2/detector.safetensors",
        141176868,
        "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4",
        GPL_SHARED_DETECTOR_LICENSE,
    ),
    _artifact(
        "detector-restore.json",
        "detectors/detector-v2/detector.json",
        2552,
        "8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8",
        GPL_SHARED_DETECTOR_LICENSE,
    ),
    _artifact(
        "detector-restore-b32-fp16.onnx",
        "detectors/detector-v2/export_b32_fp16/rfdetr-seg-medium.h16.onnx",
        65103632,
        "72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a",
        GPL_SHARED_DETECTOR_LICENSE,
    ),
)

_RESTORE_DETECTOR_V2_UNVERIFIED = tuple(
    _artifact(
        artifact.name,
        artifact.relative_path,
        artifact.expected_bytes,
        artifact.sha256,
        UNVERIFIED_KIYO_LTX_LICENSE,
    )
    for artifact in _RESTORE_DETECTOR_V2
)


_V4 = (
    _artifact("detector.safetensors", "v4/detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327", GPL_LICENSE),
    _artifact("detector.json", "v4/detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429", GPL_LICENSE),
    _artifact("restorer.safetensors", "v4/restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766", GPL_LICENSE),
    _artifact("detector-b32-fp16.onnx", "v4/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0", GPL_LICENSE),
    *_RESTORE_DETECTOR_V2,
)

_LTX_V12 = (
    _artifact("detector.safetensors", "ltx-v1.2/detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327", UNVERIFIED_KIYO_LTX_LICENSE),
    _artifact("detector.json", "ltx-v1.2/detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429", UNVERIFIED_KIYO_LTX_LICENSE),
    _artifact("restorer.safetensors", "ltx-v1.2/restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766", UNVERIFIED_KIYO_LTX_LICENSE),
    _artifact(
        "transformer.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors",
        13364075432,
        "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09",
        UNVERIFIED_KIYO_LTX_LICENSE,
    ),
    _artifact(
        "vae.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-vae.safetensors",
        1452269922,
        "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d",
        UNVERIFIED_KIYO_LTX_LICENSE,
    ),
    _artifact(
        "prompt.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors",
        8388704,
        "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511",
        UNVERIFIED_KIYO_LTX_LICENSE,
    ),
    _artifact(
        "lora.safetensors",
        "ltx-v1.2/ltx-v1.2-lora.safetensors",
        1308756368,
        "78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4",
        UNVERIFIED_KIYO_LTX_LICENSE,
    ),
    _artifact("detector-b32-fp16.onnx", "ltx-v1.2/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0", UNVERIFIED_KIYO_LTX_LICENSE),
    *_RESTORE_DETECTOR_V2_UNVERIFIED,
)


REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        "kiyo-ltx-v1.2", "Kiyo LTX v1.2", "ltx-v1.2", None, _LTX_V12,
        _UNVERIFIED_KIYO_LTX_EVIDENCE,
    ),
    ModelSpec(
        "kiyo-v4", "Kiyo v4", "v4", None, _V4,
        "reference/kukkiri/docs/weights.md:3-4; reference/kukkiri/README.md:179-182; "
        "reference/kukkiri/LICENSE-EXCEPTION.md:11-14; reference/kukkiri/kukkiri/weights.py:20-24 (RELEASES['v4'])",
    ),
    ModelSpec(
        "open-jasna-ltx", "Open Jasna LTX", None, None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "seedvr2-3b", "SeedVR2 3B", None, None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "flashvsr-plus", "FlashVSR Plus", None, None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "ltx-2.5-ic-loras", "LTX 2.5 IC LoRAs", None, None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "rfdetr-seg-medium", "RF-DETR Seg Medium", "seg_medium", None,
        tuple(a for a in _V4 if a.name in {"detector.safetensors", "detector.json", "detector-b32-fp16.onnx"}),
        "reference/kukkiri/docs/weights.md:3-4; reference/kukkiri/README.md:179-182; "
        "reference/kukkiri/LICENSE-EXCEPTION.md:11-14; reference/kukkiri/kukkiri/weights.py:20-24 (RELEASES['v4'])",
    ),
)

BY_ID = {model.model_id: model for model in REGISTRY}
DETECTOR_IDS = frozenset({"rfdetr-seg-medium"})
RESTORATION_MODEL_IDS = frozenset(BY_ID) - DETECTOR_IDS


def _license_status_for_display(license: ArtifactLicense) -> str:
    if artifact_license_is_verified(license):
        return "verified"
    if license.status in {"verified", "unverified"}:
        return "unverified"
    return "unknown"


def model_descriptor(model: ModelSpec) -> dict[str, object]:
    return {
        "model_id": model.model_id,
        "display_name": model.display_name,
        "version": model.version,
        "license_id": model.license_id,
        "license_label": model.license_label,
        "license_status": model.license_status,
        "license_evidence": model.license_evidence,
        "licenses": [
            {
                "license_id": license_record.license_id if artifact_license_is_verified(license_record) else None,
                "license_label": license_record.license_label if _usable_license_text(license_record.license_label) else None,
                "license_status": _license_status_for_display(license_record),
                "license_evidence": license_record.evidence,
            }
            for license_record in model.licenses
        ],
        "required_hardware": list(model.required_hardware) if model.required_hardware is not None else None,
        "expected_artifacts": [
            {
                "name": artifact.name,
                "relative_path": artifact.relative_path,
                "expected_bytes": artifact.expected_bytes,
                "sha256": artifact.sha256,
                "license": {
                    "license_id": artifact.license.license_id if artifact_license_is_verified(artifact.license) else None,
                    "license_label": artifact.license.license_label if _usable_license_text(artifact.license.license_label) else None,
                    "license_status": _license_status_for_display(artifact.license),
                    "license_evidence": artifact.license.evidence,
                },
            }
            for artifact in model.artifacts
        ],
        "evidence": model.evidence,
    }
