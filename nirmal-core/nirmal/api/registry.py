"""Evidence-backed model registry metadata for the Stage 1/2 APIs and downloaders."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

HF_ORIGIN = "https://huggingface.co"
KUKKIRI_HF_REPO = "treehog/kukkiri"
KUKKIRI_HF_REVISION = "83ba3df794b5831a6be37b6e9c8cc4713a8b2ed7"
OPEN_JASNA_HF_REPO = "ppphhh26/PH-SR-Studio"
OPEN_JASNA_HF_REVISION = "fe7b38bc33f795f8775a42265fdd603959c4a440"
SEEDVR2_HF_REPO = "ByteDance-Seed/SeedVR2-3B"
SEEDVR2_HF_REVISION = "37255ff8cccfb01071b87f635a5948ca8d53117c"
FLASHVSR_HF_REPO = "ruchangyao/FlashVSR_plus"
FLASHVSR_HF_REVISION = "1168fe35adad72cd7d4d51a0289591d6b0186f3e"
LTX25_HF_REPO = "Lightricks/LTX-2.5"


def restoration_artifact_candidates(root: Path, relative_path: str) -> tuple[Path, ...]:
    """Return deterministic candidates for an artifact under either model-root layout.

    Installed model packages may be passed as their parent (``root``) or as the
    ``restoration`` directory itself. Registry paths stay relative to the
    restoration namespace; duplicate prefixes are removed when the caller
    already supplied that namespace.
    """
    base = Path(root)
    relative = Path(str(relative_path).replace("\\", "/"))
    candidates = [base / relative]
    if base.name.casefold() == "restoration":
        if relative.parts and relative.parts[0].casefold() == "restoration":
            candidates.append(base.joinpath(*relative.parts[1:]))
    else:
        candidates.append(base / "restoration" / relative)

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return tuple(unique)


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
    source_repository: str | None = None
    pinned_revision: str | None = None
    source_path: str | None = None
    gated: bool = False
    download_url_override: str | None = None

    @property
    def resolved_source_path(self) -> str:
        return self.source_path if self.source_path is not None else self.relative_path

    @property
    def download_url(self) -> str | None:
        if isinstance(self.download_url_override, str) and self.download_url_override.strip():
            return self.download_url_override.strip()
        if not self.source_repository or not self.pinned_revision:
            return None
        return f"{HF_ORIGIN}/{self.source_repository}/resolve/{self.pinned_revision}/{self.resolved_source_path}"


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


_UNVERIFIED_KIYO_ARTIFACT_EVIDENCE = (
    "Legacy unverified placeholder retained for reference; verified artifact-scoped licenses are "
    "recorded from treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc NOTICE/LICENSE files."
)
UNVERIFIED_KIYO_ARTIFACT_LICENSE = ArtifactLicense(
    None,
    "Unverified (artifact-specific license evidence missing)",
    "unverified",
    _UNVERIFIED_KIYO_ARTIFACT_EVIDENCE,
)

KUKKIRI_GPL_ARTIFACT_LICENSE = ArtifactLicense(
    "GPL-3.0-only",
    "GPL-3.0-only (with NVIDIA Library Exception)",
    "verified",
    (
        "Verified from treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc "
        "(LICENSE, LICENSE-EXCEPTION.md, NOTICE.md) and F:/kukkiri/NOTICE.md: detector and BasicVSR++ "
        "restorer weights (fine-tuned from Apache-2.0 RF-DETR and MMagic BasicVSR++) are licensed "
        "under GPL-3.0-only with the GPL Section 7 NVIDIA Library Exception."
    ),
)

KUKKIRI_LTX_ARTIFACT_LICENSE = ArtifactLicense(
    "LTX-2.x-Community",
    "LTX-2.x Community License (Non-Commercial)",
    "verified",
    (
        "Verified from treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc "
        "(ltx-v1.2/NOTICE.md and shared/ltx-2.5-22b-distilled/NOTICE.md) and F:/kukkiri/NOTICE.md: "
        "LTX-2.5 distilled transformer, VAE, prompt embeddings, and Kiyo LTX v1.2 LoRA weights are "
        "governed by the Lightricks LTX-2.x Community License (Non-Commercial)."
    ),
)

OPEN_JASNA_LTX_LICENSE = ArtifactLicense(
    "LTX-2.x-Community",
    "LTX-2.x Community License (Non-Commercial)",
    "verified",
    (
        "Verified from ppphhh26/PH-SR-Studio@fe7b38bc33f795f8775a42265fdd603959c4a440 upstream "
        "repository metadata: Open Jasna LTX weights derive from Lightricks LTX-2.x and remain "
        "subject to the LTX-2.x Community License (Non-Commercial)."
    ),
)

SEEDVR2_APACHE_LICENSE = ArtifactLicense(
    "Apache-2.0",
    "Apache-2.0",
    "verified",
    (
        "Verified from ByteDance-Seed/SeedVR2-3B@37255ff8cccfb01071b87f635a5948ca8d53117c "
        "Hugging Face model card and LICENSE (Apache-2.0)."
    ),
)

FLASHVSR_APACHE_LICENSE = ArtifactLicense(
    "Apache-2.0",
    "Apache-2.0",
    "verified",
    (
        "Verified from ruchangyao/FlashVSR_plus@1168fe35adad72cd7d4d51a0289591d6b0186f3e "
        "Hugging Face repository metadata and LICENSE (Apache-2.0)."
    ),
)

LTX25_COMMUNITY_LICENSE = ArtifactLicense(
    "LTX-2.x-Community",
    "LTX-2.x Community License (Non-Commercial)",
    "verified",
    (
        "Verified from Lightricks/LTX-2.5 gated Hugging Face repository (HF_TOKEN required): "
        "LTX-2.5 IC-LoRA weights are distributed under the LTX-2.x Community License (Non-Commercial)."
    ),
)

YUNET_MIT_LICENSE = ArtifactLicense(
    "MIT",
    "MIT",
    "verified",
    (
        "Verified from OpenCV Zoo's face_detection_yunet model directory LICENSE: the YuNet model "
        "files are covered by MIT. Source: "
        "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet."
    ),
)

CODEFORMER_NTU_S_LAB_LICENSE = ArtifactLicense(
    "NTU-S-Lab-1.0",
    "NTU-S-Lab-1.0 (non-commercial research)",
    "verified",
    (
        "Verified from the official sczhou/CodeFormer LICENSE and README: CodeFormer is licensed "
        "under NTU S-Lab License 1.0, for non-commercial research use. Source: "
        "https://github.com/sczhou/CodeFormer."
    ),
)

GFPGAN_APACHE_LICENSE = ArtifactLicense(
    "Apache-2.0-with-third-party-exceptions",
    "Apache-2.0 with third-party exceptions",
    "verified",
    (
        "Verified from the official TencentARC/GFPGAN LICENSE: GFPGAN is under Apache License 2.0 "
        "except for the third-party components listed there. Source: "
        "https://github.com/TencentARC/GFPGAN/blob/master/LICENSE."
    ),
)

RESTORMER_MIT_LICENSE = ArtifactLicense(
    "MIT",
    "MIT",
    "verified",
    (
        "Verified from the official swz30/Restormer LICENSE.md, which declares MIT. Source: "
        "https://github.com/swz30/Restormer/blob/main/LICENSE.md."
    ),
)

INSIGHTFACE_NON_COMMERCIAL_LICENSE = ArtifactLicense(
    "insightface-non-commercial-research",
    "Non-Commercial Research (InsightFace)",
    "verified",
    "Verified from InsightFace model provenance and FaceFusion's asset license table: ArcFace recognition weights are restricted to non-commercial research use.",
)

RESEARCH_RAIL_LICENSE = ArtifactLicense(
    "ResearchRAIL",
    "ResearchRAIL",
    "verified",
    "Verified from FaceFusion's asset license table and facefusion/models-3.3.0 pinned at 1f71b42693e74834593953ae2e55e0a5429e501e: HyperSwap weights are distributed under ResearchRAIL terms.",
)

XSEG_GPL_LICENSE = ArtifactLicense(
    "GPL-3.0",
    "GPL-3.0",
    "verified",
    "Verified from FaceFusion's asset license table and facefusion/models-3.2.0 pinned at 46728f882bc9517d7b5fd9d7daa8e7658993160f: XSeg weights are distributed under GPL-3.0.",
)

EDGEFACE_PERMISSIVE_LICENSE = ArtifactLicense(
    "MIT/BSD-3",
    "MIT/BSD-3 permissive scorer",
    "verified",
    "Verified from yakhyo/edgeface-onnx (MIT) and upstream EdgeFace model provenance (BSD-3-Clause): the scorer artifact has permissive provenance.",
)


def _artifact(
    name: str,
    relative_path: str,
    expected_bytes: int | None,
    sha256: str | None,
    license: ArtifactLicense,
    *,
    source_repository: str | None = None,
    pinned_revision: str | None = None,
    source_path: str | None = None,
    gated: bool = False,
    download_url: str | None = None,
) -> ArtifactSpec:
    return ArtifactSpec(
        name=name,
        relative_path=relative_path,
        expected_bytes=expected_bytes,
        sha256=sha256,
        license=license,
        source_repository=source_repository,
        pinned_revision=pinned_revision,
        source_path=source_path,
        gated=gated,
        download_url_override=download_url,
    )


def _kukkiri_artifact(
    name: str,
    relative_path: str,
    expected_bytes: int,
    sha256: str,
    license: ArtifactLicense,
    *,
    source_path: str | None = None,
) -> ArtifactSpec:
    return _artifact(
        name,
        relative_path,
        expected_bytes,
        sha256,
        license,
        source_repository=KUKKIRI_HF_REPO,
        pinned_revision=KUKKIRI_HF_REVISION,
        source_path=source_path or relative_path,
    )


_RESTORE_DETECTOR_V2 = (
    _kukkiri_artifact(
        "detector-restore.safetensors",
        "detectors/detector-v2/detector.safetensors",
        141176868,
        "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="detectors/detector-v2/kiyo-detector-v2-detector.safetensors",
    ),
    _kukkiri_artifact(
        "detector-restore.json",
        "detectors/detector-v2/detector.json",
        2552,
        "8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="detectors/detector-v2/kiyo-detector-v2-detector.json",
    ),
    _kukkiri_artifact(
        "detector-restore-b32-fp16.onnx",
        "detectors/detector-v2/export_b32_fp16/rfdetr-seg-medium.h16.onnx",
        65103632,
        "72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="detectors/detector-v2/kiyo-detector-v2-rfdetr-seg-medium.h16.onnx",
    ),
)


_V4 = (
    _kukkiri_artifact(
        "detector.safetensors",
        "v4/detector.safetensors",
        141176868,
        "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="v4/kiyo-v4-detector.safetensors",
    ),
    _kukkiri_artifact(
        "detector.json",
        "v4/detector.json",
        2326,
        "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="v4/kiyo-v4-detector.json",
    ),
    _kukkiri_artifact(
        "restorer.safetensors",
        "v4/restorer.safetensors",
        39085084,
        "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="v4/kiyo-v4-restorer.safetensors",
    ),
    _kukkiri_artifact(
        "detector-b32-fp16.onnx",
        "v4/export_b32_fp16/rfdetr-seg-medium.h16.onnx",
        65103632,
        "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="v4/kiyo-v4-detector-b32-fp16.onnx",
    ),
    *_RESTORE_DETECTOR_V2,
)

_LTX_V12 = (
    _kukkiri_artifact(
        "detector.safetensors",
        "ltx-v1.2/detector.safetensors",
        141176868,
        "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="ltx-v1/kiyo-ltx-v1-detector.safetensors",
    ),
    _kukkiri_artifact(
        "detector.json",
        "ltx-v1.2/detector.json",
        2326,
        "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="ltx-v1/kiyo-ltx-v1-detector.json",
    ),
    _kukkiri_artifact(
        "restorer.safetensors",
        "ltx-v1.2/restorer.safetensors",
        39085084,
        "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="ltx-v1/kiyo-ltx-v1-restorer.safetensors",
    ),
    _kukkiri_artifact(
        "transformer.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors",
        13364075432,
        "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09",
        KUKKIRI_LTX_ARTIFACT_LICENSE,
        source_path="shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors",
    ),
    _kukkiri_artifact(
        "vae.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-vae.safetensors",
        1452269922,
        "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d",
        KUKKIRI_LTX_ARTIFACT_LICENSE,
        source_path="ltx-v1/kiyo-ltx-v1-vae.safetensors",
    ),
    _kukkiri_artifact(
        "prompt.safetensors",
        "shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors",
        8388704,
        "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511",
        KUKKIRI_LTX_ARTIFACT_LICENSE,
        source_path="ltx-v1/kiyo-ltx-v1-prompt.safetensors",
    ),
    _kukkiri_artifact(
        "lora.safetensors",
        "ltx-v1.2/ltx-v1.2-lora.safetensors",
        1308756368,
        "78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4",
        KUKKIRI_LTX_ARTIFACT_LICENSE,
        source_path="ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors",
    ),
    _kukkiri_artifact(
        "detector-b32-fp16.onnx",
        "ltx-v1.2/export_b32_fp16/rfdetr-seg-medium.h16.onnx",
        65103632,
        "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0",
        KUKKIRI_GPL_ARTIFACT_LICENSE,
        source_path="ltx-v1/kiyo-ltx-v1-detector-b32-fp16.onnx",
    ),
    *_RESTORE_DETECTOR_V2,
)

_OPEN_JASNA_LTX = (
    _artifact(
        "open-jasna-ltx-lora.safetensors",
        "open-jasna-ltx/open-jasna-ltx-lora.safetensors",
        None,
        None,
        OPEN_JASNA_LTX_LICENSE,
        source_repository=OPEN_JASNA_HF_REPO,
        pinned_revision=OPEN_JASNA_HF_REVISION,
        source_path="open-jasna-ltx-lora.safetensors",
    ),
)

_SEEDVR2_3B = (
    _artifact(
        "seedvr2_ema_3b.pth",
        "seedvr2-3b/seedvr2_ema_3b.pth",
        13566090228,
        "6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b",
        SEEDVR2_APACHE_LICENSE,
        source_repository=SEEDVR2_HF_REPO,
        pinned_revision=SEEDVR2_HF_REVISION,
        source_path="seedvr2_ema_3b.pth",
    ),
)

_FLASHVSR_PLUS = (
    _artifact(
        "dit.safetensors",
        "flashvsr-plus/turbo/dit.safetensors",
        5676070392,
        "7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b",
        FLASHVSR_APACHE_LICENSE,
        source_repository=FLASHVSR_HF_REPO,
        pinned_revision=FLASHVSR_HF_REVISION,
        source_path="turbo/dit.safetensors",
    ),
)

_LTX_25_IC_LORAS = (
    _artifact(
        "ltx-2.5-ic-lora.safetensors",
        "ltx-2.5-ic-loras/ltx-2.5-ic-lora.safetensors",
        None,
        None,
        LTX25_COMMUNITY_LICENSE,
        source_repository=LTX25_HF_REPO,
        pinned_revision=None,
        source_path="ltx-2.5-ic-lora.safetensors",
        gated=True,
    ),
)


REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        "kiyo-ltx-v1.2",
        "Kiyo LTX v1.2",
        "ltx-v1.2",
        ("cuda", "vram>=6gb"),
        _LTX_V12,
        (
            "Pinned to treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc with artifact-scoped "
            "verified licenses: GPL-3.0-only (NVIDIA Library Exception) for RF-DETR detector and "
            "BasicVSR++ restorer artifacts; LTX-2.x Community License for distilled transformer, "
            "VAE, prompt embeddings, and LoRA weights."
        ),
    ),
    ModelSpec(
        "kiyo-v4",
        "Kiyo v4",
        "v4",
        ("cuda", "vram>=6gb"),
        _V4,
        (
            "Pinned to treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc with verified "
            "GPL-3.0-only (with NVIDIA Library Exception) license across detector and BasicVSR++ "
            "restorer artifacts."
        ),
    ),
    ModelSpec(
        "open-jasna-ltx",
        "Open Jasna LTX",
        "ph-sr-studio",
        ("cuda", "vram>=12gb"),
        _OPEN_JASNA_LTX,
        (
            "Pinned repository ppphhh26/PH-SR-Studio@fe7b38bc33f795f8775a42265fdd603959c4a440 "
            "(121-frame window / 17-frame overlap LTX pipeline). Exact checkpoint SHA-256 remains "
            "unpinned until verified checkpoint bytes are recorded."
        ),
    ),
    ModelSpec(
        "seedvr2-3b",
        "SeedVR2 3B",
        "3b-ema",
        ("cuda", "vram>=12gb"),
        _SEEDVR2_3B,
        (
            "Pinned to ByteDance-Seed/SeedVR2-3B@37255ff8cccfb01071b87f635a5948ca8d53117c "
            "(Apache-2.0) with verified seedvr2_ema_3b.pth byte length and SHA-256 for pure-PyTorch "
            "Windows-safe diffusion restoration and direct rescue refinement."
        ),
    ),
    ModelSpec(
        "flashvsr-plus",
        "FlashVSR Plus",
        "turbo",
        ("cuda", "vram>=12gb"),
        _FLASHVSR_PLUS,
        (
            "Pinned to ruchangyao/FlashVSR_plus@1168fe35adad72cd7d4d51a0289591d6b0186f3e "
            "(Apache-2.0) with verified turbo/dit.safetensors byte length and SHA-256 for PyTorch "
            "SDPA streaming video restoration."
        ),
    ),
    ModelSpec(
        "ltx-2.5-ic-loras",
        "LTX 2.5 IC LoRAs",
        "ltx-2.5",
        ("cuda", "vram>=6gb"),
        _LTX_25_IC_LORAS,
        (
            "Gated Hugging Face repository Lightricks/LTX-2.5 (HF_TOKEN required) under LTX-2.x "
            "Community License (Non-Commercial). Exact checkpoint SHA-256 requires authenticated pin."
        ),
    ),
    ModelSpec(
        "rfdetr-seg-medium",
        "RF-DETR Seg Medium",
        "seg_medium",
        ("cuda",),
        tuple(a for a in _V4 if a.name in {"detector.safetensors", "detector.json", "detector-b32-fp16.onnx"}),
        (
            "Pinned to treehog/kukkiri@45e2a45fc8d1d87e624a6474c1c96c9191c9dedc with verified "
            "GPL-3.0-only (with NVIDIA Library Exception) license (fine-tuned from Apache-2.0 RF-DETR)."
        ),
    ),
)

BY_ID = {model.model_id: model for model in REGISTRY}
DETECTOR_IDS = frozenset({"rfdetr-seg-medium"})
RESTORATION_MODEL_IDS = frozenset(BY_ID) - DETECTOR_IDS


SPECIALIST_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "yunet-face-router",
        "YuNet Face Router",
        "2023mar",
        ("cpu", "vram=0mb"),
        (
            _artifact(
                "face_detection_yunet_2023mar.onnx",
                "restoration/specialists/face_detection_yunet_2023mar.onnx",
                232589,
                "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                YUNET_MIT_LICENSE,
                source_repository="opencv/opencv_zoo",
                source_path="models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                download_url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            ),
        ),
        (
            "OpenCV Zoo YuNet face detector used for CPU face routing. The locally installed ONNX "
            "checkpoint is pinned by exact byte size and SHA-256."
        ),
    ),
    ModelSpec(
        "codeformer-face",
        "CodeFormer Face",
        None,
        None,
        (
            _artifact(
                "codeformer.pth",
                "restoration/specialists/codeformer.pth",
                376637898,
                "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
                CODEFORMER_NTU_S_LAB_LICENSE,
                source_repository="sczhou/CodeFormer",
                source_path="weights/CodeFormer/codeformer.pth",
                download_url="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
            ),
        ),
        (
            "CodeFormer face depixelation and restoration checkpoint. The locally installed "
            "checkpoint is pinned by exact byte size and SHA-256."
        ),
    ),
    ModelSpec(
        "gfpgan-v1.4",
        "GFPGAN v1.4",
        "v1.4",
        None,
        (
            _artifact(
                "GFPGANv1.4.pth",
                "restoration/specialists/GFPGANv1.4.pth",
                348632874,
                "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
                GFPGAN_APACHE_LICENSE,
                source_repository="TencentARC/GFPGAN",
                source_path="experiments/pretrained_models/GFPGANv1.4.pth",
                download_url="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
            ),
        ),
        (
            "TencentARC GFPGAN v1.4 face restoration checkpoint. The locally installed checkpoint "
            "is pinned by exact byte size and SHA-256."
        ),
    ),
    ModelSpec(
        "restormer-defocus",
        "Restormer Defocus Deblurring",
        None,
        None,
        (
            _artifact(
                "single_image_defocus_deblurring.pth",
                "restoration/specialists/single_image_defocus_deblurring.pth",
                104700429,
                "7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e",
                RESTORMER_MIT_LICENSE,
                source_repository="swz30/Restormer",
                source_path="Defocus_Deblurring/pretrained_models/single_image_defocus_deblurring.pth",
                download_url="https://github.com/swz30/Restormer/releases/download/v1.0/single_image_defocus_deblurring.pth",
            ),
        ),
        (
            "Restormer single-image defocus deblurring checkpoint. The locally installed checkpoint "
            "is pinned by exact byte size and SHA-256."
        ),
    ),
    ModelSpec(
        "restormer-motion",
        "Restormer Motion Deblurring",
        None,
        None,
        (
            _artifact(
                "motion_deblurring.pth",
                "restoration/specialists/motion_deblurring.pth",
                104700429,
                "194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31",
                RESTORMER_MIT_LICENSE,
                source_repository="swz30/Restormer",
                source_path="Motion_Deblurring/pretrained_models/motion_deblurring.pth",
                download_url="https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth",
            ),
        ),
        (
            "Restormer motion deblurring checkpoint. The locally installed checkpoint is pinned by "
            "exact byte size and SHA-256."
        ),
    ),
    ModelSpec(
        "arcface-w600k-r50",
        "ArcFace W600K R50",
        None,
        ("cpu", "onnxruntime"),
        (
            _artifact(
                "arcface_w600k_r50.onnx",
                "restoration/specialists/arcface_w600k_r50.onnx",
                174388474,
                "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
                INSIGHTFACE_NON_COMMERCIAL_LICENSE,
                source_repository="deepinsight/insightface",
                source_path="model_zoo/arcface_w600k_r50.onnx",
                download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/arcface_w600k_r50.onnx",
            ),
        ),
        "InsightFace ArcFace identity feature extractor, pinned by local size and SHA-256.",
    ),
    ModelSpec(
        "hyperswap-1a-256",
        "HyperSwap 1A 256",
        "1a-256",
        ("cpu", "onnxruntime"),
        (
            _artifact(
                "hyperswap_1a_256.onnx",
                "restoration/specialists/hyperswap_1a_256.onnx",
                402742682,
                "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
                RESEARCH_RAIL_LICENSE,
                source_repository="facefusion/models-3.3.0",
                pinned_revision="1f71b42693e74834593953ae2e55e0a5429e501e",
                source_path="hyperswap_1a_256.onnx",
            ),
        ),
        "FaceFusion HyperSwap identity model pinned to the verified upstream revision and local SHA-256.",
    ),
    ModelSpec(
        "xseg-3",
        "XSeg 3",
        "3",
        ("cpu", "onnxruntime"),
        (
            _artifact(
                "xseg_3.onnx",
                "restoration/specialists/xseg_3.onnx",
                70327709,
                "48ccd7e8541e159a5a754ec9e62df2f12065f7df8f9af842c1750342c6533559",
                XSEG_GPL_LICENSE,
                source_repository="facefusion/models-3.2.0",
                pinned_revision="46728f882bc9517d7b5fd9d7daa8e7658993160f",
                source_path="xseg_3.onnx",
            ),
        ),
        "FaceFusion XSeg mask model pinned to the verified upstream revision and local SHA-256.",
    ),
    ModelSpec(
        "edgeface-base",
        "EdgeFace Base Scorer",
        "base",
        ("cpu", "onnxruntime"),
        (
            _artifact(
                "edgeface_base.onnx",
                "restoration/specialists/edgeface_base.onnx",
                73084333,
                "b56942f072c67385f44734b9458b0ccc4a2226888a113f77e0c802ad0c77b4c3",
                EDGEFACE_PERMISSIVE_LICENSE,
                source_repository="yakhyo/edgeface-onnx",
                source_path="weights/edgeface_base.onnx",
                download_url="https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_base.onnx",
            ),
        ),
        "EdgeFace identity scorer with the verified permissive MIT/BSD-3 provenance.",
    ),
)
SPECIALIST_BY_ID = {model.model_id: model for model in SPECIALIST_MODELS}


def specialist_artifact_candidates(root: str | Path, relative_path: str) -> tuple[Path, ...]:
    """Resolve registry paths when a caller supplies either a models or restoration root."""
    base = Path(root)
    normalized = relative_path.replace("\\", "/").lstrip("/")
    candidates = [base / Path(normalized)]
    if base.name.casefold() == "restoration" and normalized.casefold().startswith("restoration/"):
        stripped = normalized[len("restoration/"):]
        if stripped:
            candidates.append(base / Path(stripped))
    return tuple(dict.fromkeys(candidates))


def verify_specialist_artifact(specialist_id: str, root: str | Path) -> bool:
    """Verify a specialist's pinned artifact under a models or restoration root.

    ``root`` may be either the models directory containing ``restoration/specialists``
    or the ``restoration`` directory itself containing ``specialists``. Unknown IDs,
    incomplete pins, missing files, paths that resolve outside the root, size
    mismatches, and SHA-256 mismatches all fail closed.
    """
    model = SPECIALIST_BY_ID.get(specialist_id)
    if model is None or len(model.artifacts) != 1:
        return False

    artifact = model.artifacts[0]
    if artifact.expected_bytes is None or not artifact.sha256:
        return False

    try:
        resolved_root = Path(root).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return False

    artifact_path: Path | None = None
    for candidate in specialist_artifact_candidates(resolved_root, artifact.relative_path):
        try:
            resolved_candidate = candidate.resolve(strict=True)
            resolved_candidate.relative_to(resolved_root)
            if resolved_candidate.is_file():
                artifact_path = resolved_candidate
                break
        except (OSError, RuntimeError, ValueError):
            continue
    if artifact_path is None:
        return False

    try:
        if artifact_path.stat().st_size != artifact.expected_bytes:
            return False

        digest = hashlib.sha256()
        with artifact_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except (OSError, RuntimeError, ValueError):
        return False

    return digest.hexdigest() == artifact.sha256.casefold()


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
                "source_repository": artifact.source_repository,
                "pinned_revision": artifact.pinned_revision,
                "download_url": artifact.download_url,
                "gated": artifact.gated,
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
