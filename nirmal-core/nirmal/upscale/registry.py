"""Verified and candidate upscaler model registry and artifact availability checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import stat
import struct
import tempfile
import threading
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


_SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_ORIGIN = "https://huggingface.co"


def _is_safe_artifact_filename(value: str) -> bool:
    """Return True for a plain filename or safe nested POSIX relative path without traversal."""
    if not value or "\\" in value or value.startswith("/") or value.endswith("/"):
        return False
    parts = value.split("/")
    if any(not part or part in {".", ".."} or not _SAFE_PATH_SEGMENT_RE.fullmatch(part) for part in parts):
        return False
    candidate = Path(*parts)
    return not candidate.is_absolute()


def pinned_download_url(spec: ModelSpec) -> str | None:
    """Return the pinned HTTPS Hugging Face download URL when provenance is complete."""
    if (
        not spec.source_repository
        or not spec.pinned_revision
        or not spec.artifact_filename
        or not _REPOSITORY_RE.fullmatch(spec.source_repository)
        or not _REVISION_RE.fullmatch(spec.pinned_revision)
        or not _is_safe_artifact_filename(spec.artifact_filename)
    ):
        return None
    return f"{_HF_ORIGIN}/{spec.source_repository}/resolve/{spec.pinned_revision}/{spec.artifact_filename}"


_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="fast.span",
        display_name="4xNomosUni SPAN",
        family=FAST,
        scale_factors=(4.0,),
        generative=False,
        temporal_context=0,
        tile_support=True,
        precision_options=("fp16", "fp32"),
        source_repository="Phips/4xNomosUni_span_multijpg",
        pinned_revision="eb7c9845fb088203dcc9b5d94735c2a5f6b6213a",
        artifact_filename="4xNomosUni_span_multijpg.safetensors",
        expected_bytes=4492232,
        sha256="3bedff643a1ba51b12e0174ebca62649a930ae3e7b0868be9706d8659d4d32a2",
        code_license="Apache-2.0",
        checkpoint_license="CC-BY-4.0",
        notes=(
            "Verified live from Hugging Face API: Phips/4xNomosUni_span_multijpg at commit "
            "eb7c9845fb088203dcc9b5d94735c2a5f6b6213a. Compact 4x SPAN safetensors checkpoint "
            "for fast tiled single-frame super-resolution via Spandrel."
        ),
        supported_scales=(1.5, 2.0, 4.0),
        temporal_stability_modes=("off",),
        detail_levels=("conservative", "balanced", "high"),
    ),
    ModelSpec(
        model_id="fast.realplksr",
        display_name="4x WebPhoto RealPLKSR",
        family=FAST,
        scale_factors=(4.0,),
        generative=False,
        temporal_context=0,
        tile_support=True,
        precision_options=("fp16", "fp32"),
        source_repository="xocialize/4x_webphoto_realplksr",
        pinned_revision="78bd813463479cd151a078d60474ebc11d837cab",
        artifact_filename="4x_webphoto_realplksr.safetensors",
        expected_bytes=29590616,
        sha256="6bbd7a8f87f1b3b214b93bbb2d06ea966354342ad10f33295f60bfc8f9c5a47e",
        code_license="Apache-2.0",
        checkpoint_license="Apache-2.0",
        notes=(
            "Verified live from Hugging Face API: xocialize/4x_webphoto_realplksr at commit "
            "78bd813463479cd151a078d60474ebc11d837cab. 4x RealPLKSR safetensors checkpoint "
            "for tiled single-frame photo and video upscaling via Spandrel."
        ),
        supported_scales=(1.5, 2.0, 4.0),
        temporal_stability_modes=("off",),
        detail_levels=("conservative", "balanced", "high"),
    ),
    ModelSpec(
        model_id="fast.realesrgan-x4plus",
        display_name="Real-ESRGAN x4plus",
        family=FAST,
        scale_factors=(4.0,),
        generative=False,
        temporal_context=0,
        tile_support=True,
        precision_options=("fp16", "fp32"),
        source_repository="Comfy-Org/Real-ESRGAN",
        pinned_revision="5fd49b7b278836f48af63ecd314d0f98ab336105",
        artifact_filename="RealESRGAN_x4plus.safetensors",
        expected_bytes=66857836,
        sha256="37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb",
        code_license="BSD-3-Clause",
        checkpoint_license="BSD-3-Clause",
        notes=(
            "Verified live from Hugging Face API: Comfy-Org/Real-ESRGAN at commit "
            "5fd49b7b278836f48af63ecd314d0f98ab336105. Safe weights-only .safetensors conversion "
            "of RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4) "
            "for tiled single-frame super-resolution via Spandrel."
        ),
        supported_scales=(1.5, 2.0, 4.0),
        temporal_stability_modes=("off",),
        detail_levels=("conservative", "balanced", "high"),
    ),
    _candidate("temporal.realbasicvsr", "RealBasicVSR", TEMPORAL),
    _candidate("temporal.realviformer", "RealViformer", TEMPORAL),
    _candidate("generative.vovr-fast", "VOVR-Fast", GENERATIVE, generative=True),
    ModelSpec(
        model_id="generative.seedvr2-3b",
        display_name="SeedVR2-3B",
        family=GENERATIVE,
        scale_factors=(2.0, 4.0),
        generative=True,
        temporal_context=17,
        tile_support=True,
        precision_options=("fp16", "bf16", "fp8"),
        source_repository="ByteDance-Seed/SeedVR2-3B",
        pinned_revision="37255ff8cccfb01071b87f635a5948ca8d53117c",
        artifact_filename="seedvr2_ema_3b.pth",
        expected_bytes=13566090228,
        sha256="6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b",
        code_license="Apache-2.0",
        checkpoint_license="Apache-2.0",
        notes=(
            "Verified live from Hugging Face API: ByteDance-Seed/SeedVR2-3B at commit "
            "37255ff8cccfb01071b87f635a5948ca8d53117c (Apache-2.0). Generative video restoration "
            "and upscaling model executed through the pure-PyTorch multi-model engine adapter "
            "(not the Spandrel single-frame image loader)."
        ),
        supported_scales=(2.0, 4.0),
        temporal_stability_modes=("off", "flow_confidence"),
        detail_levels=("conservative", "balanced", "high"),
    ),
    _candidate("generative.flashvsr-v1-1", "FlashVSR v1.1", GENERATIVE, generative=True),
    _candidate("generative.infvsr", "InfVSR", GENERATIVE, generative=True),
    ModelSpec(
        model_id="generative.flashvsr-plus",
        display_name="FlashVSR+",
        family=GENERATIVE,
        scale_factors=(2.0, 4.0),
        generative=True,
        temporal_context=16,
        tile_support=True,
        precision_options=("fp16", "bf16"),
        source_repository="ruchangyao/FlashVSR_plus",
        pinned_revision="1168fe35adad72cd7d4d51a0289591d6b0186f3e",
        artifact_filename="turbo/dit.safetensors",
        expected_bytes=5676070392,
        sha256="7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b",
        code_license="Apache-2.0",
        checkpoint_license="Apache-2.0",
        notes=(
            "Verified live from Hugging Face API: ruchangyao/FlashVSR_plus at commit "
            "1168fe35adad72cd7d4d51a0289591d6b0186f3e (Apache-2.0). Streaming video super-resolution "
            "DiT checkpoint executed via PyTorch SDPA generic hardware profile with mod-128 guard "
            "and decode_every=8."
        ),
        supported_scales=(2.0, 4.0),
        temporal_stability_modes=("off", "flow_confidence"),
        detail_levels=("conservative", "balanced", "high"),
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


def load_verified_model(
    model_id: str,
    weights_root: Path | None = None,
    device: str | None = None,
) -> EngineLoadResult:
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
    filename = Path(*spec.artifact_filename.split("/"))
    if (
        not _is_safe_artifact_filename(spec.artifact_filename)
        or type(spec.expected_bytes) is not int
        or spec.expected_bytes <= 0
        or re.fullmatch(r"[0-9a-fA-F]{64}", spec.sha256) is None
    ):
        return EngineLoadResult(
            EngineStatus(
                model_id,
                "unverified",
                "unverified",
                "Artifact metadata must include a safe relative filename, positive byte count, and 64-digit SHA-256.",
            ),
            spec,
        )

    artifact_path = weights_root / filename if weights_root is not None else None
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

    if spec.family != FAST or spec.temporal_context != 0:
        return EngineLoadResult(
            EngineStatus(
                model_id,
                "invalid_weights",
                "invalid_weights",
                "The Spandrel image loader supports fast-family single-frame models only.",
            ),
            spec,
        )

    if artifact_path.suffix.casefold() != ".safetensors" or filename.suffix.casefold() != ".safetensors":
        return EngineLoadResult(
            EngineStatus(
                model_id,
                "format_failed",
                "format_failed",
                "Only .safetensors artifacts are accepted by this loader.",
            ),
            spec,
        )

    try:
        file_stat = artifact_path.stat()
    except OSError as exc:
        return EngineLoadResult(
            EngineStatus(model_id, "missing", "missing", f"The model artifact cannot be read: {exc}"),
            spec,
        )

    if file_stat.st_size != spec.expected_bytes:
        return EngineLoadResult(
            EngineStatus(
                model_id,
                "size_failed",
                "size_failed",
                "The model artifact byte count does not match the registry pin.",
            ),
            spec,
        )

    try:
        # Spandrel sees only a private copy of the bytes read and hashed below.
        # TemporaryDirectory's context manager removes it on every exit path,
        # including cancellation and other BaseException subclasses.
        with tempfile.TemporaryDirectory(prefix="nirmal-model-") as private_directory:
            snapshot_path = Path(private_directory) / filename.name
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
                descriptor = load_model(artifact) if device is None else load_model(artifact, device=device)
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


_STATUS_CACHE_LOCK = threading.Lock()
_STATUS_CACHE: dict[tuple[object, ...], EngineStatus] = {}
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def _validate_safetensors_and_hash(artifact_path: Path) -> tuple[str, int, bool]:
    """Stream-hash one safetensors file and validate its JSON header without GPU allocation."""
    digest = hashlib.sha256()
    byte_count = 0
    header_len: int | None = None
    header_buf = bytearray()
    header_valid = True
    with artifact_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            if header_len is None:
                need = 8 - len(header_buf)
                header_buf.extend(chunk[:need])
                if len(header_buf) == 8:
                    header_len = struct.unpack("<Q", bytes(header_buf))[0]
                    header_buf.clear()
                    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                        header_valid = False
                    else:
                        remainder = chunk[need:]
                        header_buf.extend(remainder[:header_len])
            elif header_valid and len(header_buf) < header_len:
                header_buf.extend(chunk[: header_len - len(header_buf)])
            byte_count += len(chunk)
    if header_len is None or not header_valid or len(header_buf) < header_len:
        header_valid = False
    else:
        try:
            parsed = json.loads(bytes(header_buf).decode("utf-8"))
            if not isinstance(parsed, dict) or not parsed:
                header_valid = False
        except (UnicodeDecodeError, ValueError):
            header_valid = False
    return digest.hexdigest(), byte_count, header_valid


def engine_status(model_id: str, weights_root: Path | None = None) -> EngineStatus:
    """Check model identity, provenance, artifact bytes, and Spandrel runtime readiness.

    Unlike ``load_verified_model``, this probe never allocates CUDA memory or copies
    the full checkpoint to a temp snapshot, and caches verified results keyed by
    resolved path, size, mtime_ns, and pinned spec metadata.
    """
    spec = get_model(model_id)
    if spec is None:
        return EngineStatus(model_id, "unknown_model", "unknown_model", "Model id is not registered.")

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
        return EngineStatus(model_id, "unverified", "unverified", reason)

    assert spec.artifact_filename is not None
    assert spec.expected_bytes is not None
    assert spec.sha256 is not None
    filename = Path(*spec.artifact_filename.split("/"))
    if (
        not _is_safe_artifact_filename(spec.artifact_filename)
        or type(spec.expected_bytes) is not int
        or spec.expected_bytes <= 0
        or re.fullmatch(r"[0-9a-fA-F]{64}", spec.sha256) is None
    ):
        return EngineStatus(
            model_id,
            "unverified",
            "unverified",
            "Artifact metadata must include a safe relative filename, positive byte count, and 64-digit SHA-256.",
        )

    artifact_path = weights_root / filename if weights_root is not None else None
    if artifact_path is None or not artifact_path.is_file():
        return EngineStatus(
            model_id,
            "missing",
            "missing",
            "The pinned model artifact is not present in the configured weights root.",
        )

    if artifact_path.suffix.casefold() != ".safetensors" or filename.suffix.casefold() != ".safetensors":
        return EngineStatus(
            model_id,
            "format_failed",
            "format_failed",
            "Only .safetensors artifacts are accepted by this loader.",
        )

    try:
        file_stat = artifact_path.stat()
    except OSError as exc:
        return EngineStatus(model_id, "missing", "missing", f"The model artifact cannot be read: {exc}")

    if file_stat.st_size != spec.expected_bytes:
        return EngineStatus(
            model_id,
            "size_failed",
            "size_failed",
            "The model artifact byte count does not match the registry pin.",
        )

    if spec.family != FAST or spec.temporal_context != 0:
        return EngineStatus(
            model_id,
            "invalid_weights",
            "invalid_weights",
            "The Spandrel image loader supports fast-family single-frame models only.",
        )

    try:
        runtime_ready = (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("spandrel") is not None
        )
    except (ImportError, ValueError, AttributeError, OSError):
        runtime_ready = False

    cache_key = (
        model_id,
        os.path.normcase(str(artifact_path.resolve(strict=False))),
        file_stat.st_size,
        file_stat.st_mtime_ns,
        spec.sha256.lower(),
        spec.expected_bytes,
        spec.pinned_revision,
        spec.code_license,
        spec.checkpoint_license,
        runtime_ready,
    )
    with _STATUS_CACHE_LOCK:
        cached = _STATUS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        digest, byte_count, header_valid = _validate_safetensors_and_hash(artifact_path)
    except OSError as exc:
        return EngineStatus(model_id, "missing", "missing", f"The model artifact cannot be read: {exc}")

    if byte_count != spec.expected_bytes:
        return EngineStatus(
            model_id,
            "size_failed",
            "size_failed",
            "The model artifact byte count does not match the registry pin.",
        )
    if digest.lower() != spec.sha256.lower():
        return EngineStatus(
            model_id,
            "hash_failed",
            "hash_failed",
            "The model artifact SHA-256 does not match the registry pin.",
        )
    if not runtime_ready:
        return EngineStatus(
            model_id,
            "dependency_missing",
            "dependency_missing",
            "The Spandrel/PyTorch loader dependency is unavailable.",
        )
    if not header_valid:
        return EngineStatus(
            model_id,
            "invalid_weights",
            "invalid_weights",
            "The pinned model artifact does not contain a valid safetensors header.",
        )

    status = EngineStatus(model_id, "available", "available", "Artifact and image-model descriptor verified.")
    with _STATUS_CACHE_LOCK:
        if len(_STATUS_CACHE) > 256:
            _STATUS_CACHE.clear()
        _STATUS_CACHE[cache_key] = status
    return status
