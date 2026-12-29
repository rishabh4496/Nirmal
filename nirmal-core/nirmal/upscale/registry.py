"""Unverified candidate model registry and artifact availability checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_status(model_id: str, weights_root: Path | None = None) -> EngineStatus:
    """Check model identity, provenance, artifact bytes, and Spandrel loadability."""
    spec = get_model(model_id)
    if spec is None:
        return EngineStatus(model_id, "unknown_model", "unknown_model", "Model id is not registered.")

    if (
        spec.sha256 is None
        or spec.artifact_filename is None
        or spec.code_license is None
        or spec.checkpoint_license is None
    ):
        return EngineStatus(
            model_id,
            "unverified",
            "unverified",
            "Artifact identity and code/checkpoint license provenance are incomplete.",
        )

    artifact_path = weights_root / spec.artifact_filename if weights_root is not None else None
    if artifact_path is None or not artifact_path.is_file():
        return EngineStatus(
            model_id,
            "missing",
            "missing",
            "The pinned model artifact is not present in the configured weights root.",
        )

    try:
        if _sha256(artifact_path).lower() != spec.sha256.lower():
            return EngineStatus(
                model_id,
                "hash_failed",
                "hash_failed",
                "The model artifact SHA-256 does not match the registry pin.",
            )
    except OSError as exc:
        return EngineStatus(model_id, "missing", "missing", f"The model artifact cannot be read: {exc}")

    try:
        from nirmal.upscale.loader import load_model

        load_model(spec, artifact_path)
    except ImportError as exc:
        return EngineStatus(
            model_id,
            "dependency_missing",
            "dependency_missing",
            f"The Spandrel/PyTorch loader dependency is unavailable: {exc}",
        )
    except Exception as exc:  # noqa: BLE001 - third-party loader failures map to invalid_weights.
        return EngineStatus(
            model_id,
            "invalid_weights",
            "invalid_weights",
            f"Spandrel could not load the pinned model artifact: {exc}",
        )

    return EngineStatus(model_id, "available", "available", "Artifact and image-model descriptor verified.")
