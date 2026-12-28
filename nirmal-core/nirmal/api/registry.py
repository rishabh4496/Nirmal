"""Evidence-backed model registry metadata for the Stage 1 API."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    name: str
    relative_path: str
    expected_bytes: int | None
    sha256: str | None


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    display_name: str
    version: str | None
    license_id: str | None
    license_label: str | None
    license_status: str
    license_evidence: str
    required_hardware: tuple[str, ...] | None
    artifacts: tuple[ArtifactSpec, ...]
    evidence: str


_RESTORE_DETECTOR_V2 = (
    ArtifactSpec("detector-restore.safetensors", "detectors/detector-v2/detector.safetensors", 141176868, "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4"),
    ArtifactSpec("detector-restore.json", "detectors/detector-v2/detector.json", 2552, "8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8"),
    ArtifactSpec("detector-restore-b32-fp16.onnx", "detectors/detector-v2/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a"),
)


_V4 = (
    ArtifactSpec("detector.safetensors", "v4/detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"),
    ArtifactSpec("detector.json", "v4/detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429"),
    ArtifactSpec("restorer.safetensors", "v4/restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
    ArtifactSpec("detector-b32-fp16.onnx", "v4/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0"),
    *_RESTORE_DETECTOR_V2,
)

_LTX_V12 = (
    ArtifactSpec("detector.safetensors", "ltx-v1.2/detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"),
    ArtifactSpec("detector.json", "ltx-v1.2/detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429"),
    ArtifactSpec("restorer.safetensors", "ltx-v1.2/restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
    ArtifactSpec("transformer.safetensors", "shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors", 13364075432, "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09"),
    ArtifactSpec("vae.safetensors", "shared/ltx-2.5-22b-distilled/ltx-vae.safetensors", 1452269922, "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
    ArtifactSpec("prompt.safetensors", "shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors", 8388704, "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511"),
    ArtifactSpec("lora.safetensors", "ltx-v1.2/ltx-v1.2-lora.safetensors", 1308756368, "78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4"),
    ArtifactSpec("detector-b32-fp16.onnx", "ltx-v1.2/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0"),
    *_RESTORE_DETECTOR_V2,
)


REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        "kiyo-ltx-v1.2", "Kiyo LTX v1.2", "ltx-v1.2",
        "ltx-community-non-commercial", "LTX-2.x Community — Non-Commercial",
        "verified",
        "Kukkiri v0.19.8 docs/weights.md identifies kiyo-ltx weights as LTX-2.x Community License; docs/kiyo-ltx.md links the model license and Hugging Face NOTICE. The local artifact table matches weights.py RELEASES['ltx-v1.2'].",
        None, _LTX_V12,
        "reference/kukkiri/docs/weights.md; reference/kukkiri/docs/kiyo-ltx.md; reference/kukkiri/kukkiri/weights.py RELEASES['ltx-v1.2']",
    ),
    ModelSpec(
        "kiyo-v4", "Kiyo v4", "v4", "gpl-3.0-only", "GPL-3.0", "verified",
        "Kukkiri v0.19.8 docs/weights.md licenses kiyo weights under GPL-3.0-only with the NVIDIA exception; LICENSE-EXCEPTION.md explicitly applies to Kukkiri-owned model weights. The artifact table matches weights.py RELEASES['v4'].",
        None, _V4,
        "reference/kukkiri/docs/weights.md; reference/kukkiri/LICENSE-EXCEPTION.md; reference/kukkiri/kukkiri/weights.py RELEASES['v4']",
    ),
    ModelSpec(
        "open-jasna-ltx", "Open Jasna LTX", None, None, None, "unknown",
        "No artifact or model-weight license evidence was found in the allowed v4 and ltx-v1.2 tables.",
        None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "seedvr2-3b", "SeedVR2 3B", None, None, None, "unknown",
        "No artifact or model-weight license evidence was found in the allowed v4 and ltx-v1.2 tables.",
        None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "flashvsr-plus", "FlashVSR Plus", None, None, None, "unknown",
        "No artifact or model-weight license evidence was found in the allowed v4 and ltx-v1.2 tables.",
        None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "ltx-2.5-ic-loras", "LTX 2.5 IC LoRAs", None, None, None, "unknown",
        "No artifact or model-weight license evidence was found in the allowed v4 and ltx-v1.2 tables.",
        None, (),
        "No matching artifact table in reference/kukkiri/kukkiri/weights.py RELEASES['v4'] or RELEASES['ltx-v1.2'].",
    ),
    ModelSpec(
        "rfdetr-seg-medium", "RF-DETR Seg Medium", "seg_medium", "gpl-3.0-only", "GPL-3.0", "verified",
        "This is Kukkiri's fine-tuned detector artifact, not the upstream RF-DETR default checkpoint. Kukkiri v0.19.8 docs/weights.md licenses kiyo weights under GPL-3.0-only with the NVIDIA exception; LICENSE-EXCEPTION.md includes Kukkiri-owned model weights. The detector artifact table matches weights.py RELEASES['v4'].",
        None,
        tuple(a for a in _V4 if a.name in {"detector.safetensors", "detector.json", "detector-b32-fp16.onnx"}),
        "reference/kukkiri/docs/weights.md; reference/kukkiri/NOTICE.md; reference/kukkiri/LICENSE-EXCEPTION.md; reference/kukkiri/kukkiri/weights.py RELEASES['v4']",
    ),
)

BY_ID = {model.model_id: model for model in REGISTRY}
DETECTOR_IDS = frozenset({"rfdetr-seg-medium"})
RESTORATION_MODEL_IDS = frozenset(BY_ID) - DETECTOR_IDS


def model_descriptor(model: ModelSpec) -> dict[str, object]:
    return {
        "model_id": model.model_id,
        "display_name": model.display_name,
        "version": model.version,
        "license_id": model.license_id,
        "license_label": model.license_label,
        "license_status": model.license_status,
        "license_evidence": model.license_evidence,
        "required_hardware": list(model.required_hardware) if model.required_hardware is not None else None,
        "expected_artifacts": [
            {
                "name": artifact.name,
                "relative_path": artifact.relative_path,
                "expected_bytes": artifact.expected_bytes,
                "sha256": artifact.sha256,
            }
            for artifact in model.artifacts
        ],
        "evidence": model.evidence,
    }
