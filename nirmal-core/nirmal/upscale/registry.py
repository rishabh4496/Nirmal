"""Unverified candidate model registry and artifact availability checks."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

FAST = "fast"
TEMPORAL = "temporal"
GENERATIVE = "generative"
QUALITY_PRESETS = ("fast", "balanced", "detail")


@dataclass(frozen=True)
class ModelSpec:
    """Registry facts and validation capabilities for one candidate model."""

    model_id: str
    display_name: str
    family: str
    scale_factors: tuple[float, ...]
    generative: bool
    temporal_context: int
    tile_support: bool
    precision_options: tuple[str, ...]
    source_repository: str | None
    pinned_revision: str | None
    artifact_filename: str | None
    expected_bytes: int | None
    sha256: str | None
    code_license: str | None
    checkpoint_license: str | None
    notes: str
    supported_scales: tuple[float, ...] = ()
    temporal_stability_modes: tuple[str, ...] = ("off",)
    detail_levels: tuple[str, ...] = ()
    experimental: bool = False


def _candidate(
    model_id: str,
    display_name: str,
    family: str,
    *,
    generative: bool = False,
    experimental: bool = False,
) -> ModelSpec:
    label = "Experimental candidate; " if experimental else "Candidate; "
    return ModelSpec(
        model_id=model_id,
        display_name=display_name,
        family=family,
        scale_factors=(),
        generative=generative,
        temporal_context=0,
        tile_support=False,
        precision_options=(),
        source_repository=None,
        pinned_revision=None,
        artifact_filename=None,
        expected_bytes=None,
        sha256=None,
        code_license=None,
        checkpoint_license=None,
        notes=(
            f"{label}Scale, context, tiling, precision, detail levels, and most artifact provenance "
            "are unverified. The generative flag follows the design-document family grouping only. "
            "Availability requires a pinned artifact hash and complete license records."
        ),
        supported_scales=(),
        temporal_stability_modes=("off",),
        detail_levels=(),
        experimental=experimental,
    )


_MODELS: tuple[ModelSpec, ...] = (
    _candidate("fast.span", "SPAN", FAST),
    _candidate("fast.realplksr", "RealPLKSR", FAST),
    ModelSpec(
        model_id="fast.realesrgan-x4plus",
        display_name="Real-ESRGAN x4plus",
        family=FAST,
        scale_factors=(4.0,),
        generative=False,
        temporal_context=0,
        tile_support=False,
        precision_options=(),
        source_repository=(
            "amd/realesrgan-x4plus (Hugging Face mirror; 1:1 mirror of "
            "xinntao/Real-ESRGAN v0.1.0 asset, "
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)"
        ),
        pinned_revision=None,
        artifact_filename="RealESRGAN_x4plus.pth",
        expected_bytes=None,
        sha256=None,
        code_license="BSD-3-Clause",
        checkpoint_license="BSD-3-Clause",
        notes=(
            "Verified model card architecture: RRDBNet(num_in_ch=3, num_out_ch=3, "
            "num_feat=64, num_block=23, num_grow_ch=32, scale=4). Single-frame model "
            "with a frame-to-frame shimmer caveat. Spandrel has no turnkey inference "
            "layer, so an adapter must implement tensor I/O. This .pth remains refused "
            "by the loader because its path is not weights-only; a safetensors conversion "
            "would be a separate artifact needing its own provenance. SHA-256 and pinned "
            "revision are not recorded, so this model remains unverified."
        ),
        supported_scales=(4.0,),
        temporal_stability_modes=("off",),
        detail_levels=(),
    ),
    _candidate("temporal.realbasicvsr", "RealBasicVSR", TEMPORAL),
    _candidate("temporal.realviformer", "RealViformer", TEMPORAL),
    _candidate("generative.vovr-fast", "VOVR-Fast", GENERATIVE, generative=True),
    _candidate("generative.seedvr2-3b", "SeedVR2-3B", GENERATIVE, generative=True),
    _candidate("generative.flashvsr-v1-1", "FlashVSR v1.1", GENERATIVE, generative=True),
    _candidate("generative.infvsr", "InfVSR", GENERATIVE, generative=True),
    _candidate(
        "generative.flashvsr-plus",
        "FlashVSR+",
        GENERATIVE,
        generative=True,
        experimental=True,
    ),
    _candidate("generative.dove", "DOVE", GENERATIVE, generative=True, experimental=True),
)
_MODEL_BY_ID: dict[str, ModelSpec] = {model.model_id: model for model in _MODELS}


def list_models() -> tuple[ModelSpec, ...]:
    """Return the immutable ordered list of candidate models."""
    return _MODELS


def get_model(model_id: str) -> ModelSpec | None:
    """Return a candidate by stable identifier, if it is registered."""
    return _MODEL_BY_ID.get(model_id)


@dataclass(frozen=True)
class EngineStatus:
    """Availability of a model after provenance, hash, and loader checks."""

    model_id: str
    state: str
    reason_code: str
    reason: str

    @property
    def available(self) -> bool:
        """Whether the engine passed every availability gate."""
        return self.state == "available"


@dataclass(frozen=True)
class EngineLoadResult:
    """Verified model descriptor returned by the same gates as engine status."""

    status: EngineStatus
    spec: ModelSpec | None = None
    descriptor: object | None = None


@dataclass(frozen=True)
class _VerifiedArtifact:
    """Short-lived capability for the exact snapshot checked by this registry."""

    spec: ModelSpec
    path: Path
    _seal: object


_VERIFIED_ARTIFACT_SEAL = object()


def _is_verified_artifact(value: object) -> TypeGuard[_VerifiedArtifact]:
    """Recognize only handles issued by the verified snapshot path below."""
    return isinstance(value, _VerifiedArtifact) and value._seal is _VERIFIED_ARTIFACT_SEAL


def _snapshot_artifact(source: Path, snapshot: Path, spec: ModelSpec) -> tuple[str, int]:
    """Copy and hash one opened source stream into a new regular snapshot file."""
    assert spec.artifact_filename is not None
    pinned_extension = Path(spec.artifact_filename).suffix.casefold()
    if (
        not pinned_extension
        or source.suffix.casefold() != pinned_extension
        or snapshot.suffix.casefold() != pinned_extension
    ):
        raise ValueError("The model artifact extension does not match the pinned registry filename.")

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    digest = hashlib.sha256()
    byte_count = 0
    with source.open("rb") as source_stream:
        descriptor = os.open(snapshot, flags, 0o600)
        with os.fdopen(descriptor, "wb") as snapshot_stream:
            for chunk in iter(lambda: source_stream.read(1024 * 1024), b""):
                snapshot_stream.write(chunk)
                digest.update(chunk)
                byte_count += len(chunk)

    snapshot_stat = snapshot.lstat()
    if not stat.S_ISREG(snapshot_stat.st_mode):
        raise OSError("The private model snapshot is not a regular, non-symlink file.")
    return digest.hexdigest(), byte_count


def load_verified_model(model_id: str, weights_root: Path | None = None) -> EngineLoadResult:
    """Load one model only after complete provenance, size, and hash checks."""
    spec = get_model(model_id)
    if spec is None:
        return EngineLoadResult(
            EngineStatus(model_id, "unknown_model", "unknown_model", "Model id is not registered.")
        )

    required_fields = (
        "source_repository",
        "pinned_revision",
        "artifact_filename",
        "expected_bytes",
        "sha256",
        "code_license",
        "checkpoint_license",
    )
    missing_fields = [
        field
        for field in required_fields
        if getattr(spec, field) is None
        or (isinstance(getattr(spec, field), str) and not getattr(spec, field).strip())
    ]
    if missing_fields:
        reason = "Verified artifact metadata is incomplete; missing: " + ", ".join(missing_fields) + "."
        return EngineLoadResult(EngineStatus(model_id, "unverified", "unverified", reason), spec)

    assert spec.artifact_filename is not None
    assert spec.expected_bytes is not None
    assert spec.sha256 is not None
    filename = Path(spec.artifact_filename)
    if (
        filename.name != spec.artifact_filename
        or filename.is_absolute()
        or type(spec.expected_bytes) is not int
        or spec.expected_bytes <= 0
        or re.fullmatch(r"[0-9a-fA-F]{64}", spec.sha256) is None
    ):
        return EngineLoadResult(
            EngineStatus(
                model_id,
                "unverified",
                "unverified",
                "Artifact metadata must include a plain filename, positive byte count, and 64-digit SHA-256.",
            ),
            spec,
        )

    artifact_path = weights_root / spec.artifact_filename if weights_root is not None else None
    if artifact_path is None or not artifact_path.is_file():
        return EngineLoadResult(
            EngineStatus(
                model_id,
                "missing",
                "missing",
                "The pinned model artifact is not present in the configured weights root.",
            ),
            spec,
        )

    try:
        # Spandrel sees only a private copy of the bytes read and hashed below.
        # TemporaryDirectory's context manager removes it on every exit path,
        # including cancellation and other BaseException subclasses.
        with tempfile.TemporaryDirectory(prefix="nirmal-model-") as private_directory:
            snapshot_path = Path(private_directory) / spec.artifact_filename
            try:
                digest, byte_count = _snapshot_artifact(artifact_path, snapshot_path, spec)
            except FileNotFoundError as exc:
                return EngineLoadResult(
                    EngineStatus(model_id, "missing", "missing", f"The model artifact cannot be read: {exc}"),
                    spec,
                )
            except OSError as exc:
                return EngineLoadResult(
                    EngineStatus(model_id, "missing", "missing", f"The model artifact cannot be read: {exc}"),
                    spec,
                )
            except ValueError as exc:
                return EngineLoadResult(
                    EngineStatus(model_id, "format_failed", "format_failed", str(exc)),
                    spec,
                )

            if byte_count != spec.expected_bytes:
                return EngineLoadResult(
                    EngineStatus(
                        model_id,
                        "size_failed",
                        "size_failed",
                        "The model artifact byte count does not match the registry pin.",
                    ),
                    spec,
                )
            if digest.lower() != spec.sha256.lower():
                return EngineLoadResult(
                    EngineStatus(
                        model_id,
                        "hash_failed",
                        "hash_failed",
                        "The model artifact SHA-256 does not match the registry pin.",
                    ),
                    spec,
                )

            from nirmal.upscale.loader import load_model

            artifact = _VerifiedArtifact(spec, snapshot_path, _VERIFIED_ARTIFACT_SEAL)
            try:
                descriptor = load_model(artifact)
            except ImportError as exc:
                return EngineLoadResult(
                    EngineStatus(
                        model_id,
                        "dependency_missing",
                        "dependency_missing",
                        f"The Spandrel/PyTorch loader dependency is unavailable: {exc}",
                    ),
                    spec,
                )
            except Exception as exc:  # noqa: BLE001 - third-party loader failures map to invalid_weights.
                return EngineLoadResult(
                    EngineStatus(
                        model_id,
                        "invalid_weights",
                        "invalid_weights",
                        f"Spandrel could not load the pinned model artifact: {exc}",
                    ),
                    spec,
                )

            return EngineLoadResult(
                EngineStatus(model_id, "available", "available", "Artifact and image-model descriptor verified."),
                spec,
                descriptor,
            )
    except OSError as exc:
        return EngineLoadResult(
            EngineStatus(model_id, "missing", "missing", f"The model artifact snapshot failed: {exc}"),
            spec,
        )


def engine_status(model_id: str, weights_root: Path | None = None) -> EngineStatus:
    """Check model identity, provenance, artifact bytes, and Spandrel loadability."""
    return load_verified_model(model_id, weights_root).status
