"""Read-only manifest, verification, and stack descriptors for LTX video adapters.

This module validates local ``.safetensors`` adapter manifests for Nirmal's video
restoration workflow and keeps them strictly separate from NVIDIA NeMo LLM/VLM
adapter workflows.

An isolated LTX worker boundary is available, but it is not connected to the
Stage 2 job pipeline. Verification inspects only the JSON manifest and the
bounded ``.safetensors`` header while streaming the file for SHA-256
verification. No pickle loader, PyTorch loader, or weight materializer is
imported or called, and every verified stack descriptor reports
``weights_loaded=False``, ``active=False``, and
``runtime_state="validated_not_loaded"``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import stat
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, BinaryIO, Literal

from nirmal.core.errors import ValidationFailure


ADAPTER_MANIFEST_VERSION = 1
VIDEO_WORKFLOW = "video_restoration"

SUPPORTED_MODEL_FAMILIES: frozenset[str] = frozenset({"ltx-2", "ltx-2.5", "ltx-video"})
SUPPORTED_LTX_BASE_MODELS: frozenset[str] = frozenset({
    "kiyo-ltx-v1.2",
    "open-jasna-ltx",
    "ltx-2.5-ic-loras",
})
SUPPORTED_ADAPTER_FORMATS: frozenset[str] = frozenset({"lora", "ic_lora"})
SUPPORTED_WEIGHT_FORMATS: frozenset[str] = frozenset({"safetensors"})
SUPPORTED_LICENSE_STATUSES: frozenset[str] = frozenset({"verified", "unverified", "unknown"})

MAX_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024
MAX_ADAPTERS_PER_STACK = 16
MAX_TENSOR_NAME_SAMPLES = 16

RUNTIME_NOT_LOADED_REASON = (
    "The isolated LTX worker boundary exists but is not connected to Stage 2 job "
    "processing; adapter manifests and safetensors files were verified read-only, "
    "and no weights were loaded or applied."
)
LOCAL_TRAINING_UNAVAILABLE_REASON = (
    "Official ltx-trainer requires Linux with CUDA/Triton and roughly 32 GB+ VRAM "
    "(80 GB recommended); target consumer RTX GPUs (6-12 GB) do not meet this "
    "guidance, so import compatible pretrained adapters instead."
)

_ADAPTER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}$")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_MUTABLE_REVISIONS: frozenset[str] = frozenset({
    "any",
    "auto",
    "default",
    "head",
    "latest",
    "main",
    "master",
    "none",
    "null",
    "unknown",
    "unspecified",
})
_UNKNOWN_LICENSE_IDS: frozenset[str] = frozenset({
    "n/a",
    "none",
    "null",
    "unknown",
    "unspecified",
})
_NEMO_TEXT_RE = re.compile(
    r"(?:\bnemo\b|nemo[_-]rl|nemo[_-]framework|megatron[_-]cfg|automodel[_-]cfg|"
    r"policy\.megatron_cfg|policy\.automodel_cfg)",
    re.IGNORECASE,
)
_NEMO_TENSOR_MARKERS: tuple[str, ...] = (
    "megatron_cfg",
    "automodel_cfg",
    "nemo_rl",
    "nemo_framework",
    "policy.megatron",
    "policy.automodel",
)
_FAMILY_METADATA_KEYS: frozenset[str] = frozenset({
    "model_family",
    "base_model_family",
    "nirmal_model_family",
})
_SAFETENSORS_DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_TENSOR_ENTRY_KEYS: frozenset[str] = frozenset({"dtype", "shape", "data_offsets"})


class VideoAdapterError(ValidationFailure):
    """Base domain error for invalid, incompatible, or unsafe video adapters."""

    code = "video_adapter_error"


class NemoAdapterRejectedError(VideoAdapterError):
    """Raised when NeMo / LLM / VLM adapter metadata or weights enter the video path."""

    code = "nemo_adapter_rejected"


class UnsupportedModelFamilyError(VideoAdapterError):
    """Raised when a model family is outside Nirmal's LTX video allowlist."""

    code = "unsupported_model_family"


class UnsafeAdapterFormatError(VideoAdapterError):
    """Raised for non-safetensors files, pickle formats, symlinks, or malformed headers."""

    code = "unsafe_adapter_format"


class AdapterHashMismatchError(VideoAdapterError):
    """Raised when an adapter's observed SHA-256 or byte count disagrees with its manifest."""

    code = "adapter_hash_mismatch"


class AdapterCompatibilityError(VideoAdapterError):
    """Raised when an adapter conflicts with the stack's base model, revision, or family."""

    code = "adapter_compatibility_error"


def _fail(
    message: str,
    *,
    error_cls: type[VideoAdapterError] = VideoAdapterError,
    field: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    payload = dict(details or {})
    if field is not None:
        payload["field"] = field
    raise error_cls(message, details=payload)


def _contains_nemo_marker(value: str) -> bool:
    return bool(_NEMO_TEXT_RE.search(value))


def _reject_json_constant(token: str) -> Any:
    raise UnsafeAdapterFormatError(
        f"Non-standard JSON constant {token!r} is not allowed",
        details={"token": token},
    )


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise UnsafeAdapterFormatError(
                f"Duplicate JSON key {key!r} is not allowed",
                details={"key": key},
            )
        result[key] = value
    return result


def _parse_strict_json(raw: bytes, *, context: str) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsafeAdapterFormatError(f"{context} must be valid UTF-8") from exc
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_strict_object_pairs_hook,
        )
    except UnsafeAdapterFormatError:
        raise
    except json.JSONDecodeError as exc:
        raise UnsafeAdapterFormatError(f"{context} must be valid JSON: {exc.msg}") from exc


def _require_mapping(value: Any, *, field: str, allowed_keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f"{field} must be a JSON object", field=field)
    for key in value:
        if not isinstance(key, str):
            _fail(f"{field} keys must be strings", field=field)
    unknown = sorted(set(value) - allowed_keys)
    if unknown:
        if any(_contains_nemo_marker(key) for key in unknown):
            _fail(
                f"{field} contains rejected NeMo configuration keys: {', '.join(unknown)}",
                error_cls=NemoAdapterRejectedError,
                field=field,
                details={"unknown_keys": unknown},
            )
        _fail(
            f"{field} contains unsupported keys: {', '.join(unknown)}",
            field=field,
            details={"unknown_keys": unknown},
        )
    return value


def _require_non_empty_str(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        _fail(f"{field} must be a string", field=field)
    if "\x00" in value or any(ord(ch) < 32 for ch in value):
        _fail(f"{field} must not contain control characters", field=field)
    stripped = value.strip()
    if not stripped:
        _fail(f"{field} must not be empty", field=field)
    return stripped


def _optional_non_empty_str(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(value, field=field)


def _require_bool(value: Any, *, field: str) -> bool:
    if type(value) is not bool:
        _fail(f"{field} must be a boolean", field=field)
    return value


def _require_positive_int(value: Any, *, field: str) -> int:
    if type(value) is not int or value <= 0:
        _fail(f"{field} must be a positive integer", field=field)
    return value


def _require_weight(value: Any, *, field: str) -> float:
    if type(value) not in (int, float):
        _fail(f"{field} must be a finite number", field=field)
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number <= 2.0:
        _fail(f"{field} must be strictly greater than 0.0 and at most 2.0", field=field)
    return number


def _is_local_absolute_path(value: str) -> bool:
    return (
        bool(value)
        and "\x00" not in value
        and not value.startswith(("\\\\", "//"))
        and not _URI_SCHEME_RE.match(value)
        and (PureWindowsPath(value).is_absolute() or Path(value).is_absolute())
    )


def _normalize_path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path))).casefold()


def _validate_adapter_path(value: Any, *, field: str) -> str:
    raw = _require_non_empty_str(value, field=field)
    if not _is_local_absolute_path(raw):
        _fail(f"{field} must be an absolute local path", error_cls=UnsafeAdapterFormatError, field=field)
    suffix = Path(raw).suffix.casefold()
    if suffix != ".safetensors":
        if suffix == ".nemo":
            _fail(
                f"{field} points to a NeMo archive ({suffix}); NeMo adapters are rejected by the video pipeline",
                error_cls=NemoAdapterRejectedError,
                field=field,
                details={"suffix": suffix},
            )
        _fail(
            f"{field} must have a .safetensors extension; got {suffix or '<none>'} (pickle and other formats are rejected)",
            error_cls=UnsafeAdapterFormatError,
            field=field,
            details={"suffix": suffix},
        )
    return raw


def _validate_sha256(value: Any, *, field: str) -> str:
    raw = _require_non_empty_str(value, field=field)
    if not _SHA256_RE.fullmatch(raw):
        _fail(f"{field} must be a 64-character hexadecimal SHA-256 digest", field=field)
    return raw.lower()


def _validate_base_model_id(value: Any, *, field: str) -> str:
    raw = _require_non_empty_str(value, field=field).casefold()
    if _contains_nemo_marker(raw):
        _fail(
            f"{field} identifies a NeMo model ({raw!r}); NeMo models are rejected by the video adapter workflow",
            error_cls=NemoAdapterRejectedError,
            field=field,
            details={"model_id": raw},
        )
    if raw not in SUPPORTED_LTX_BASE_MODELS:
        _fail(
            f"{field} must be a supported LTX base model ({', '.join(sorted(SUPPORTED_LTX_BASE_MODELS))}); got {raw!r}",
            error_cls=AdapterCompatibilityError,
            field=field,
            details={"model_id": raw},
        )
    return raw


def _validate_revision(value: Any, *, field: str) -> str:
    raw = _require_non_empty_str(value, field=field)
    if ".." in raw or not _REVISION_RE.fullmatch(raw) or raw.casefold() in _MUTABLE_REVISIONS:
        _fail(
            f"{field} must be an explicit pinned revision (mutable placeholders like {raw!r} are rejected)",
            error_cls=AdapterCompatibilityError,
            field=field,
            details={"revision": raw},
        )
    return raw


def reject_nemo_or_unknown_family(value: Any, *, field: str = "model_family") -> str:
    """Validate an explicit LTX video model family, rejecting NeMo and unknown values."""

    raw = _require_non_empty_str(value, field=field).casefold()
    if _contains_nemo_marker(raw) or raw in {"llm", "vlm", "automodel", "megatron"}:
        _fail(
            f"{field} {raw!r} belongs to a non-video language/NeMo workflow and is rejected",
            error_cls=NemoAdapterRejectedError,
            field=field,
            details={"model_family": raw},
        )
    if raw not in SUPPORTED_MODEL_FAMILIES:
        _fail(
            f"{field} {raw!r} is unsupported; expected one of {', '.join(sorted(SUPPORTED_MODEL_FAMILIES))}",
            error_cls=UnsupportedModelFamilyError,
            field=field,
            details={"model_family": raw},
        )
    return raw


@dataclass(frozen=True, slots=True)
class AdapterLicense:
    """Independent per-adapter license metadata record."""

    license_id: str
    status: Literal["verified", "unverified", "unknown"]
    evidence: str | None = None
    source_url: str | None = None

    def __post_init__(self) -> None:
        license_id = _require_non_empty_str(self.license_id, field="license.license_id")
        if self.status not in SUPPORTED_LICENSE_STATUSES:
            _fail(
                f"license.status must be one of {', '.join(sorted(SUPPORTED_LICENSE_STATUSES))}",
                field="license.status",
            )
        evidence = _optional_non_empty_str(self.evidence, field="license.evidence")
        source_url = _optional_non_empty_str(self.source_url, field="license.source_url")
        if self.status == "verified":
            if license_id.casefold() in _UNKNOWN_LICENSE_IDS:
                _fail(
                    "verified license status requires a concrete license_id",
                    field="license.license_id",
                )
            if evidence is None:
                _fail(
                    "verified license status requires non-empty license.evidence",
                    field="license.evidence",
                )
        object.__setattr__(self, "license_id", license_id)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "source_url", source_url)

    def to_dict(self) -> dict[str, Any]:
        return {
            "license_id": self.license_id,
            "status": self.status,
            "evidence": self.evidence,
            "source_url": self.source_url,
        }

    @classmethod
    def from_dict(cls, value: Any, *, field: str = "license") -> "AdapterLicense":
        data = _require_mapping(
            value,
            field=field,
            allowed_keys=frozenset({"license_id", "status", "evidence", "source_url"}),
        )
        for key in ("license_id", "status"):
            if key not in data:
                _fail(f"{field}.{key} is required", field=f"{field}.{key}")
        status = _require_non_empty_str(data["status"], field=f"{field}.status")
        if status not in SUPPORTED_LICENSE_STATUSES:
            _fail(
                f"{field}.status must be one of {', '.join(sorted(SUPPORTED_LICENSE_STATUSES))}",
                field=f"{field}.status",
            )
        return cls(
            license_id=_require_non_empty_str(data["license_id"], field=f"{field}.license_id"),
            status=status,  # type: ignore[arg-type]
            evidence=_optional_non_empty_str(data.get("evidence"), field=f"{field}.evidence"),
            source_url=_optional_non_empty_str(data.get("source_url"), field=f"{field}.source_url"),
        )


@dataclass(frozen=True, slots=True)
class BaseModelRef:
    """Explicit LTX base model identity, pinned revision, and model family."""

    model_id: str
    revision: str
    model_family: str

    def __post_init__(self) -> None:
        model_id = _validate_base_model_id(self.model_id, field="base_model.model_id")
        revision = _validate_revision(self.revision, field="base_model.revision")
        family = reject_nemo_or_unknown_family(self.model_family, field="base_model.model_family")
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "model_family", family)

    def to_dict(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "model_family": self.model_family,
        }

    @classmethod
    def from_dict(cls, value: Any, *, field: str = "base_model") -> "BaseModelRef":
        data = _require_mapping(
            value,
            field=field,
            allowed_keys=frozenset({"model_id", "revision", "model_family"}),
        )
        for key in ("model_id", "revision", "model_family"):
            if key not in data:
                _fail(f"{field}.{key} is required", field=f"{field}.{key}")
        return cls(
            model_id=data["model_id"],
            revision=data["revision"],
            model_family=data["model_family"],
        )


@dataclass(frozen=True, slots=True)
class SafetensorsSummary:
    """Header-only metadata extracted safely from a ``.safetensors`` file."""

    file_bytes: int
    header_bytes: int
    tensor_count: int
    dtypes: tuple[str, ...]
    metadata: dict[str, str]
    tensor_names_sample: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_bytes": self.file_bytes,
            "header_bytes": self.header_bytes,
            "tensor_count": self.tensor_count,
            "dtypes": list(self.dtypes),
            "metadata": dict(self.metadata),
            "tensor_names_sample": list(self.tensor_names_sample),
        }


@dataclass(frozen=True, slots=True)
class VideoAdapterSpec:
    """Declared metadata and verification target for a single video adapter."""

    adapter_id: str
    display_name: str
    path: str
    expected_sha256: str
    model_family: str
    base_model: BaseModelRef
    adapter_format: Literal["lora", "ic_lora"]
    license: AdapterLicense
    weight_format: Literal["safetensors"] = "safetensors"
    expected_bytes: int | None = None
    weight: float = 1.0
    enabled: bool = True
    source: str | None = None

    def __post_init__(self) -> None:
        adapter_id = _require_non_empty_str(self.adapter_id, field="adapter.adapter_id").casefold()
        if not _ADAPTER_ID_RE.fullmatch(adapter_id):
            _fail(
                "adapter.adapter_id must be a lowercase identifier matching [a-z0-9][a-z0-9._-]{0,127}",
                field="adapter.adapter_id",
            )
        display_name = _require_non_empty_str(self.display_name, field="adapter.display_name")
        path = _validate_adapter_path(self.path, field="adapter.path")
        expected_sha256 = _validate_sha256(self.expected_sha256, field="adapter.sha256")
        model_family = reject_nemo_or_unknown_family(self.model_family, field="adapter.model_family")
        if not isinstance(self.base_model, BaseModelRef):
            _fail("adapter.base_model must be a BaseModelRef", field="adapter.base_model")
        if model_family != self.base_model.model_family:
            _fail(
                f"adapter.model_family ({model_family!r}) disagrees with adapter.base_model.model_family ({self.base_model.model_family!r})",
                error_cls=AdapterCompatibilityError,
                field="adapter.model_family",
            )
        if self.adapter_format not in SUPPORTED_ADAPTER_FORMATS:
            _fail(
                f"adapter.adapter_format must be one of {', '.join(sorted(SUPPORTED_ADAPTER_FORMATS))}",
                error_cls=UnsafeAdapterFormatError,
                field="adapter.adapter_format",
            )
        if self.weight_format not in SUPPORTED_WEIGHT_FORMATS:
            _fail(
                f"adapter.weight_format must be one of {', '.join(sorted(SUPPORTED_WEIGHT_FORMATS))}",
                error_cls=UnsafeAdapterFormatError,
                field="adapter.weight_format",
            )
        if not isinstance(self.license, AdapterLicense):
            _fail("adapter.license must be an AdapterLicense", field="adapter.license")
        expected_bytes = (
            _require_positive_int(self.expected_bytes, field="adapter.expected_bytes")
            if self.expected_bytes is not None
            else None
        )
        weight = _require_weight(self.weight, field="adapter.weight")
        enabled = _require_bool(self.enabled, field="adapter.enabled")
        source = _optional_non_empty_str(self.source, field="adapter.source")

        object.__setattr__(self, "adapter_id", adapter_id)
        object.__setattr__(self, "display_name", display_name)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "expected_sha256", expected_sha256)
        object.__setattr__(self, "model_family", model_family)
        object.__setattr__(self, "expected_bytes", expected_bytes)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "source", source)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "display_name": self.display_name,
            "path": self.path,
            "sha256": self.expected_sha256,
            "expected_bytes": self.expected_bytes,
            "model_family": self.model_family,
            "base_model": self.base_model.to_dict(),
            "adapter_format": self.adapter_format,
            "weight_format": self.weight_format,
            "weight": self.weight,
            "enabled": self.enabled,
            "license": self.license.to_dict(),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, value: Any, *, index: int) -> "VideoAdapterSpec":
        field = f"adapters[{index}]"
        data = _require_mapping(
            value,
            field=field,
            allowed_keys=frozenset({
                "adapter_id",
                "display_name",
                "path",
                "sha256",
                "expected_bytes",
                "model_family",
                "base_model",
                "adapter_format",
                "weight_format",
                "weight",
                "enabled",
                "license",
                "source",
            }),
        )
        required = (
            "adapter_id",
            "display_name",
            "path",
            "sha256",
            "model_family",
            "base_model",
            "adapter_format",
            "weight_format",
            "license",
        )
        for key in required:
            if key not in data:
                _fail(f"{field}.{key} is required", field=f"{field}.{key}")

        adapter_format = _require_non_empty_str(data["adapter_format"], field=f"{field}.adapter_format").casefold()
        if _contains_nemo_marker(adapter_format):
            _fail(
                f"{field}.adapter_format {adapter_format!r} is rejected by the video adapter workflow",
                error_cls=NemoAdapterRejectedError,
                field=f"{field}.adapter_format",
            )
        weight_format = _require_non_empty_str(data["weight_format"], field=f"{field}.weight_format").casefold()
        if _contains_nemo_marker(weight_format):
            _fail(
                f"{field}.weight_format {weight_format!r} is rejected by the video adapter workflow",
                error_cls=NemoAdapterRejectedError,
                field=f"{field}.weight_format",
            )
        return cls(
            adapter_id=data["adapter_id"],
            display_name=data["display_name"],
            path=data["path"],
            expected_sha256=data["sha256"],
            expected_bytes=data.get("expected_bytes"),
            model_family=data["model_family"],
            base_model=BaseModelRef.from_dict(data["base_model"], field=f"{field}.base_model"),
            adapter_format=adapter_format,  # type: ignore[arg-type]
            weight_format=weight_format,  # type: ignore[arg-type]
            weight=data.get("weight", 1.0),
            enabled=data.get("enabled", True),
            license=AdapterLicense.from_dict(data["license"], field=f"{field}.license"),
            source=data.get("source"),
        )


@dataclass(frozen=True, slots=True)
class VideoAdapterManifest:
    """Validated, ordered manifest of local LTX video adapters."""

    base_model: BaseModelRef
    adapters: tuple[VideoAdapterSpec, ...]
    manifest_version: Literal[1] = ADAPTER_MANIFEST_VERSION  # type: ignore[assignment]
    workflow: Literal["video_restoration"] = VIDEO_WORKFLOW
    notes: str | None = None

    def __post_init__(self) -> None:
        if type(self.manifest_version) is not int or self.manifest_version != ADAPTER_MANIFEST_VERSION:
            _fail(
                f"manifest_version must be {ADAPTER_MANIFEST_VERSION}",
                field="manifest_version",
            )
        if _contains_nemo_marker(str(self.workflow)):
            _fail(
                "NeMo workflows are rejected by the video adapter manifest module",
                error_cls=NemoAdapterRejectedError,
                field="workflow",
            )
        if self.workflow != VIDEO_WORKFLOW:
            _fail(
                f"workflow must be {VIDEO_WORKFLOW!r}",
                field="workflow",
            )
        if not isinstance(self.base_model, BaseModelRef):
            _fail("base_model must be a BaseModelRef", field="base_model")
        if not isinstance(self.adapters, tuple):
            _fail("adapters must be a tuple of VideoAdapterSpec", field="adapters")
        if len(self.adapters) > MAX_ADAPTERS_PER_STACK:
            _fail(
                f"adapter stack exceeds maximum of {MAX_ADAPTERS_PER_STACK} adapters",
                field="adapters",
            )
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()
        for index, adapter in enumerate(self.adapters):
            if not isinstance(adapter, VideoAdapterSpec):
                _fail(f"adapters[{index}] must be a VideoAdapterSpec", field=f"adapters[{index}]")
            if adapter.base_model != self.base_model:
                _fail(
                    f"adapters[{index}] targets {adapter.base_model.model_id}@{adapter.base_model.revision} "
                    f"({adapter.base_model.model_family}), which does not match stack base model "
                    f"{self.base_model.model_id}@{self.base_model.revision} ({self.base_model.model_family})",
                    error_cls=AdapterCompatibilityError,
                    field=f"adapters[{index}].base_model",
                )
            if adapter.adapter_id in seen_ids:
                _fail(
                    f"duplicate adapter_id {adapter.adapter_id!r} in adapter stack",
                    field=f"adapters[{index}].adapter_id",
                )
            seen_ids.add(adapter.adapter_id)
            path_key = _normalize_path_key(adapter.path)
            if path_key in seen_paths:
                _fail(
                    f"duplicate adapter path {adapter.path!r} in adapter stack",
                    field=f"adapters[{index}].path",
                )
            seen_paths.add(path_key)
        notes = _optional_non_empty_str(self.notes, field="notes")
        object.__setattr__(self, "notes", notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "workflow": self.workflow,
            "base_model": self.base_model.to_dict(),
            "adapters": [adapter.to_dict() for adapter in self.adapters],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "VideoAdapterManifest":
        data = _require_mapping(
            value,
            field="manifest",
            allowed_keys=frozenset({"manifest_version", "workflow", "base_model", "adapters", "notes"}),
        )
        for key in ("manifest_version", "workflow", "base_model", "adapters"):
            if key not in data:
                _fail(f"{key} is required", field=key)
        workflow = _require_non_empty_str(data["workflow"], field="workflow").casefold()
        if _contains_nemo_marker(workflow):
            _fail(
                f"workflow {workflow!r} belongs to NeMo and is rejected by the video adapter module",
                error_cls=NemoAdapterRejectedError,
                field="workflow",
            )
        if workflow != VIDEO_WORKFLOW:
            _fail(f"workflow must be {VIDEO_WORKFLOW!r}", field="workflow")
        raw_adapters = data["adapters"]
        if not isinstance(raw_adapters, list):
            _fail("adapters must be a JSON array", field="adapters")
        if len(raw_adapters) > MAX_ADAPTERS_PER_STACK:
            _fail(
                f"adapter stack exceeds maximum of {MAX_ADAPTERS_PER_STACK} adapters",
                field="adapters",
            )
        adapters = tuple(
            VideoAdapterSpec.from_dict(entry, index=index)
            for index, entry in enumerate(raw_adapters)
        )
        return cls(
            manifest_version=data["manifest_version"],
            workflow=workflow,  # type: ignore[arg-type]
            base_model=BaseModelRef.from_dict(data["base_model"]),
            adapters=adapters,
            notes=_optional_non_empty_str(data.get("notes"), field="notes"),
        )


@dataclass(frozen=True, slots=True)
class VerifiedVideoAdapter:
    """Read-only verified adapter entry inside an ordered stack descriptor."""

    order_index: int
    spec: VideoAdapterSpec
    resolved_path: str
    observed_sha256: str
    observed_bytes: int
    safetensors: SafetensorsSummary
    verification_state: Literal["verified"] = "verified"
    weights_loaded: Literal[False] = False
    active: Literal[False] = False
    runtime_state: Literal["validated_not_loaded"] = "validated_not_loaded"

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_index": self.order_index,
            "adapter_id": self.spec.adapter_id,
            "display_name": self.spec.display_name,
            "path": self.resolved_path,
            "sha256": self.observed_sha256,
            "bytes": self.observed_bytes,
            "model_family": self.spec.model_family,
            "base_model": self.spec.base_model.to_dict(),
            "adapter_format": self.spec.adapter_format,
            "weight_format": self.spec.weight_format,
            "weight": self.spec.weight,
            "enabled": self.spec.enabled,
            "license": self.spec.license.to_dict(),
            "source": self.spec.source,
            "safetensors": self.safetensors.to_dict(),
            "verification_state": self.verification_state,
            "weights_loaded": self.weights_loaded,
            "active": self.active,
            "runtime_state": self.runtime_state,
        }


@dataclass(frozen=True, slots=True)
class LtxLoraBinding:
    """Typed, ordered adapter binding ready for a future LTX engine interface.

    Each binding carries the verified read-only ``.safetensors`` path, exact
    strength, SHA-256 identity, base-model/revision pin, and license metadata
    needed to construct an engine-side entry such as
    ``LoraPathStrengthAndSDOps(path=binding.path, strength=binding.strength, sd_ops=...)``.
    ``sd_ops_key`` remains ``None`` here because the verified LTX runtime is not
    installed or implemented in this build; this object does not load or apply
    weights.
    """

    adapter_id: str
    order_index: int
    path: str
    strength: float
    sha256: str
    adapter_format: Literal["lora", "ic_lora"]
    model_family: str
    base_model_id: str
    base_model_revision: str
    license_id: str
    license_status: Literal["verified", "unverified", "unknown"]
    sd_ops_key: str | None = None

    def as_path_strength(self) -> tuple[str, float]:
        """Return the ``(path, strength)`` tuple in exact stack order."""

        return (self.path, self.strength)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "order_index": self.order_index,
            "path": self.path,
            "strength": self.strength,
            "sha256": self.sha256,
            "adapter_format": self.adapter_format,
            "model_family": self.model_family,
            "base_model_id": self.base_model_id,
            "base_model_revision": self.base_model_revision,
            "license_id": self.license_id,
            "license_status": self.license_status,
            "sd_ops_key": self.sd_ops_key,
        }


@dataclass(frozen=True, slots=True)
class VideoAdapterStackDescriptor:
    """Ordered, verified descriptor for an LTX video adapter stack (not loaded)."""

    base_model: BaseModelRef
    adapters: tuple[VerifiedVideoAdapter, ...]
    manifest_version: Literal[1] = ADAPTER_MANIFEST_VERSION  # type: ignore[assignment]
    workflow: Literal["video_restoration"] = VIDEO_WORKFLOW
    weights_loaded: Literal[False] = False
    active: Literal[False] = False
    inference_backend_available: Literal[False] = False
    runtime_state: Literal["validated_not_loaded"] = "validated_not_loaded"
    runtime_reason: str = RUNTIME_NOT_LOADED_REASON
    local_training_available: Literal[False] = False
    local_training_reason: str = LOCAL_TRAINING_UNAVAILABLE_REASON

    @property
    def enabled_adapters(self) -> tuple[VerifiedVideoAdapter, ...]:
        return tuple(entry for entry in self.adapters if entry.spec.enabled)

    def ordered_lora_paths(self) -> tuple[str, ...]:
        """Return enabled, verified adapter paths in exact stack application order."""

        return tuple(entry.resolved_path for entry in self.adapters if entry.spec.enabled)

    def lora_bindings(self) -> tuple[LtxLoraBinding, ...]:
        """Return ordered typed bindings for enabled adapters (not loaded or applied)."""

        return tuple(
            LtxLoraBinding(
                adapter_id=entry.spec.adapter_id,
                order_index=entry.order_index,
                path=entry.resolved_path,
                strength=entry.spec.weight,
                sha256=entry.observed_sha256,
                adapter_format=entry.spec.adapter_format,
                model_family=entry.spec.model_family,
                base_model_id=entry.spec.base_model.model_id,
                base_model_revision=entry.spec.base_model.revision,
                license_id=entry.spec.license.license_id,
                license_status=entry.spec.license.status,
                sd_ops_key=None,
            )
            for entry in self.adapters
            if entry.spec.enabled
        )

    def path_strengths(self) -> tuple[tuple[str, float], ...]:
        """Return exact ordered ``(path, strength)`` pairs for enabled adapters."""

        return tuple(binding.as_path_strength() for binding in self.lora_bindings())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "workflow": self.workflow,
            "base_model": self.base_model.to_dict(),
            "adapters": [entry.to_dict() for entry in self.adapters],
            "ordered_lora_paths": list(self.ordered_lora_paths()),
            "lora_bindings": [binding.to_dict() for binding in self.lora_bindings()],
            "weights_loaded": self.weights_loaded,
            "active": self.active,
            "inference_backend_available": self.inference_backend_available,
            "runtime_state": self.runtime_state,
            "runtime_reason": self.runtime_reason,
            "local_training_available": self.local_training_available,
            "local_training_reason": self.local_training_reason,
        }


def _check_not_symlink(path: Path, *, allow_symlinks: bool, field: str) -> None:
    if not allow_symlinks:
        for candidate in (path, *path.parents):
            if candidate.is_symlink() or (
                hasattr(os.path, "isjunction") and os.path.isjunction(candidate)
            ):
                _fail(
                    f"{field} must not pass through a symlink or junction",
                    error_cls=UnsafeAdapterFormatError,
                    field=field,
                )


def _resolve_allowed_roots(allowed_roots: Sequence[str | Path] | None) -> tuple[Path, ...] | None:
    if allowed_roots is None:
        return None
    if len(allowed_roots) == 0:
        _fail("allowed_roots cannot be empty", field="allowed_roots")
    resolved_roots: list[Path] = []
    for index, raw_root in enumerate(allowed_roots):
        root_str = os.fspath(raw_root)
        if not _is_local_absolute_path(root_str):
            _fail(
                f"allowed_roots[{index}] must be an absolute local directory",
                error_cls=UnsafeAdapterFormatError,
                field=f"allowed_roots[{index}]",
            )
        try:
            root = Path(root_str).resolve(strict=True)
        except OSError as exc:
            raise VideoAdapterError(
                f"allowed_roots[{index}] is not an accessible directory: {exc}",
                details={"field": f"allowed_roots[{index}]"},
            ) from exc
        if not root.is_dir():
            _fail(
                f"allowed_roots[{index}] must be an existing directory",
                field=f"allowed_roots[{index}]",
            )
        resolved_roots.append(root)
    return tuple(resolved_roots)


def _ensure_within_roots(path: Path, roots: tuple[Path, ...] | None, *, field: str) -> None:
    if roots is None:
        return
    for root in roots:
        try:
            path.relative_to(root)
            return
        except ValueError:
            continue
    _fail(
        f"{field} resolves outside the configured allowed adapter roots",
        error_cls=UnsafeAdapterFormatError,
        field=field,
    )


def inspect_safetensors_header(
    stream: BinaryIO,
    *,
    file_bytes: int,
    expected_model_family: str | None = None,
) -> SafetensorsSummary:
    """Safely parse and validate a ``.safetensors`` header without loading weights.

    Only the 8-byte length prefix and bounded JSON header are read. No tensor
    payload bytes are read or deserialized, and no pickle loader is invoked.
    """

    if file_bytes < 8:
        _fail(
            "safetensors file is truncated (smaller than 8-byte header length prefix)",
            error_cls=UnsafeAdapterFormatError,
        )
    stream.seek(0)
    raw_len = stream.read(8)
    if len(raw_len) != 8:
        _fail(
            "safetensors header length prefix could not be read",
            error_cls=UnsafeAdapterFormatError,
        )
    (header_len,) = struct.unpack("<Q", raw_len)
    if header_len == 0:
        _fail("safetensors header length must be positive", error_cls=UnsafeAdapterFormatError)
    if header_len > MAX_SAFETENSORS_HEADER_BYTES:
        _fail(
            f"safetensors header exceeds {MAX_SAFETENSORS_HEADER_BYTES} bytes",
            error_cls=UnsafeAdapterFormatError,
            details={"header_bytes": header_len},
        )
    if 8 + header_len > file_bytes:
        _fail(
            "safetensors header extends past end of file (corrupted file or non-safetensors format such as pickle)",
            error_cls=UnsafeAdapterFormatError,
            details={"header_bytes": header_len, "file_bytes": file_bytes},
        )
    raw_header = stream.read(header_len)
    if len(raw_header) != header_len:
        _fail("safetensors header is truncated", error_cls=UnsafeAdapterFormatError)

    header = _parse_strict_json(raw_header, context="safetensors header")
    if not isinstance(header, dict):
        _fail("safetensors header must be a JSON object", error_cls=UnsafeAdapterFormatError)

    metadata: dict[str, str] = {}
    raw_metadata = header.get("__metadata__")
    if raw_metadata is not None:
        if not isinstance(raw_metadata, dict):
            _fail("safetensors __metadata__ must be a JSON object", error_cls=UnsafeAdapterFormatError)
        for key, val in raw_metadata.items():
            if not isinstance(key, str) or not isinstance(val, str):
                _fail(
                    "safetensors __metadata__ must map strings to strings",
                    error_cls=UnsafeAdapterFormatError,
                )
            if _contains_nemo_marker(key) or _contains_nemo_marker(val):
                _fail(
                    f"safetensors metadata entry {key!r} references NeMo and is rejected",
                    error_cls=NemoAdapterRejectedError,
                    details={"metadata_key": key},
                )
            if key.casefold() in _FAMILY_METADATA_KEYS:
                declared_family = reject_nemo_or_unknown_family(val, field=f"__metadata__.{key}")
                if expected_model_family is not None and declared_family != expected_model_family:
                    _fail(
                        f"safetensors metadata {key}={declared_family!r} disagrees with manifest model_family {expected_model_family!r}",
                        error_cls=AdapterCompatibilityError,
                        details={"metadata_key": key, "metadata_family": declared_family},
                    )
            metadata[key] = val

    payload_bytes = file_bytes - 8 - header_len
    spans: list[tuple[int, int, str]] = []
    dtypes: set[str] = set()
    tensor_names: list[str] = []

    for key, entry in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(key, str) or not key:
            _fail("safetensors tensor names must be non-empty strings", error_cls=UnsafeAdapterFormatError)
        key_lower = key.casefold()
        if any(marker in key_lower for marker in _NEMO_TENSOR_MARKERS):
            _fail(
                f"safetensors tensor name {key!r} references NeMo/LLM schemas and is rejected",
                error_cls=NemoAdapterRejectedError,
                details={"tensor_name": key},
            )
        if not isinstance(entry, dict) or set(entry) != _TENSOR_ENTRY_KEYS:
            _fail(
                f"safetensors tensor {key!r} must contain exactly dtype, shape, and data_offsets",
                error_cls=UnsafeAdapterFormatError,
            )
        dtype = entry["dtype"]
        shape = entry["shape"]
        offsets = entry["data_offsets"]
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_SIZES:
            _fail(
                f"safetensors tensor {key!r} uses unsupported dtype {dtype!r}",
                error_cls=UnsafeAdapterFormatError,
            )
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            _fail(
                f"safetensors tensor {key!r} has an invalid shape",
                error_cls=UnsafeAdapterFormatError,
            )
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(pos) is not int or pos < 0 for pos in offsets)
        ):
            _fail(
                f"safetensors tensor {key!r} has invalid data_offsets",
                error_cls=UnsafeAdapterFormatError,
            )
        start, end = offsets
        if start > end or end > payload_bytes:
            _fail(
                f"safetensors tensor {key!r} data_offsets [{start}, {end}] exceed payload size {payload_bytes}",
                error_cls=UnsafeAdapterFormatError,
            )
        expected_len = math.prod(shape) * _SAFETENSORS_DTYPE_SIZES[dtype]
        if end - start != expected_len:
            _fail(
                f"safetensors tensor {key!r} byte length {end - start} disagrees with shape/dtype size {expected_len}",
                error_cls=UnsafeAdapterFormatError,
            )
        spans.append((start, end, key))
        dtypes.add(dtype)
        tensor_names.append(key)

    if not tensor_names:
        _fail("safetensors file contains no tensors", error_cls=UnsafeAdapterFormatError)

    spans.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            _fail(
                f"safetensors tensor {name!r} has non-contiguous or overlapping data_offsets",
                error_cls=UnsafeAdapterFormatError,
            )
        cursor = end
    if cursor != payload_bytes:
        _fail(
            f"safetensors payload has {payload_bytes - cursor} trailing unreferenced bytes",
            error_cls=UnsafeAdapterFormatError,
        )

    tensor_names.sort()
    return SafetensorsSummary(
        file_bytes=file_bytes,
        header_bytes=header_len,
        tensor_count=len(tensor_names),
        dtypes=tuple(sorted(dtypes)),
        metadata=metadata,
        tensor_names_sample=tuple(tensor_names[:MAX_TENSOR_NAME_SAMPLES]),
    )


def parse_adapter_manifest(data: Mapping[str, Any]) -> VideoAdapterManifest:
    """Parse and strictly validate a video adapter manifest mapping."""

    return VideoAdapterManifest.from_dict(data)


def load_adapter_manifest(
    path: str | Path,
    *,
    allow_symlinks: bool = False,
) -> VideoAdapterManifest:
    """Load and validate a video adapter manifest JSON file in read-only mode."""

    raw_path = os.fspath(path)
    if not _is_local_absolute_path(raw_path):
        _fail(
            "manifest path must be an absolute local path",
            error_cls=UnsafeAdapterFormatError,
            field="manifest_path",
        )
    manifest_path = Path(raw_path)
    _check_not_symlink(manifest_path, allow_symlinks=allow_symlinks, field="manifest_path")
    try:
        resolved = manifest_path.resolve(strict=True)
    except OSError as exc:
        raise VideoAdapterError(
            f"adapter manifest could not be resolved: {exc}",
            details={"field": "manifest_path"},
        ) from exc
    if not resolved.is_file():
        _fail("adapter manifest must be an existing readable regular file", field="manifest_path")
    try:
        with resolved.open("rb") as stream:
            st = os.fstat(stream.fileno())
            if not stat.S_ISREG(st.st_mode):
                _fail("adapter manifest must be a regular file", field="manifest_path")
            if st.st_size > MAX_MANIFEST_BYTES:
                _fail(
                    f"adapter manifest exceeds {MAX_MANIFEST_BYTES} bytes",
                    error_cls=UnsafeAdapterFormatError,
                    field="manifest_path",
                )
            raw = stream.read(MAX_MANIFEST_BYTES + 1)
    except VideoAdapterError:
        raise
    except OSError as exc:
        raise VideoAdapterError(
            f"adapter manifest could not be read: {exc}",
            details={"field": "manifest_path"},
        ) from exc
    if len(raw) > MAX_MANIFEST_BYTES:
        _fail(
            f"adapter manifest exceeds {MAX_MANIFEST_BYTES} bytes",
            error_cls=UnsafeAdapterFormatError,
            field="manifest_path",
        )
    payload = _parse_strict_json(raw, context="adapter manifest")
    return VideoAdapterManifest.from_dict(payload)


def _hash_stream(stream: BinaryIO, *, chunk_bytes: int) -> str:
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    stream.seek(0)
    digest = hashlib.sha256()
    while chunk := stream.read(chunk_bytes):
        digest.update(chunk)
    return digest.hexdigest()


def verify_adapter_file(
    spec: VideoAdapterSpec,
    *,
    order_index: int = 0,
    allowed_roots: Sequence[str | Path] | None = None,
    allow_symlinks: bool = False,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> VerifiedVideoAdapter:
    """Verify a single ``.safetensors`` adapter file read-only without loading weights."""

    if order_index < 0:
        raise ValueError("order_index must be non-negative")
    roots = _resolve_allowed_roots(allowed_roots)
    field = f"adapters[{order_index}].path"
    candidate = Path(spec.path)
    _check_not_symlink(candidate, allow_symlinks=allow_symlinks, field=field)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise VideoAdapterError(
            f"adapter file could not be resolved: {exc}",
            details={"field": field, "adapter_id": spec.adapter_id},
        ) from exc
    if resolved.suffix.casefold() != ".safetensors":
        _fail(
            f"resolved adapter path must have a .safetensors extension; got {resolved.suffix or '<none>'}",
            error_cls=UnsafeAdapterFormatError,
            field=field,
        )
    _ensure_within_roots(resolved, roots, field=field)
    try:
        with resolved.open("rb") as stream:
            st = os.fstat(stream.fileno())
            if not stat.S_ISREG(st.st_mode):
                _fail("adapter path must be a regular file", field=field)
            file_bytes = int(st.st_size)
            if spec.expected_bytes is not None and file_bytes != spec.expected_bytes:
                _fail(
                    f"adapter {spec.adapter_id!r} size mismatch: expected {spec.expected_bytes} bytes, observed {file_bytes}",
                    error_cls=AdapterHashMismatchError,
                    field=f"adapters[{order_index}].expected_bytes",
                    details={"expected_bytes": spec.expected_bytes, "observed_bytes": file_bytes},
                )
            summary = inspect_safetensors_header(
                stream,
                file_bytes=file_bytes,
                expected_model_family=spec.model_family,
            )
            observed_sha256 = _hash_stream(stream, chunk_bytes=chunk_bytes)
    except VideoAdapterError:
        raise
    except OSError as exc:
        raise VideoAdapterError(
            f"adapter file could not be read: {exc}",
            details={"field": field, "adapter_id": spec.adapter_id},
        ) from exc

    if not hmac.compare_digest(observed_sha256, spec.expected_sha256):
        _fail(
            f"adapter {spec.adapter_id!r} SHA-256 mismatch: expected {spec.expected_sha256}, observed {observed_sha256}",
            error_cls=AdapterHashMismatchError,
            field=f"adapters[{order_index}].sha256",
            details={
                "adapter_id": spec.adapter_id,
                "expected_sha256": spec.expected_sha256,
                "observed_sha256": observed_sha256,
            },
        )

    return VerifiedVideoAdapter(
        order_index=order_index,
        spec=spec,
        resolved_path=str(resolved),
        observed_sha256=observed_sha256,
        observed_bytes=file_bytes,
        safetensors=summary,
    )


def verify_adapter_stack(
    manifest: VideoAdapterManifest,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    allow_symlinks: bool = False,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> VideoAdapterStackDescriptor:
    """Verify every adapter in a manifest and build an ordered stack descriptor.

    All adapters—including disabled entries—are verified read-only so disabled
    entries cannot hide unsafe, mismatched, or NeMo artifacts. No weights are
    loaded or applied.
    """

    roots = _resolve_allowed_roots(allowed_roots)
    verified: list[VerifiedVideoAdapter] = []
    seen_resolved: list[Path] = []
    for index, spec in enumerate(manifest.adapters):
        entry = verify_adapter_file(
            spec,
            order_index=index,
            allowed_roots=roots,
            allow_symlinks=allow_symlinks,
            chunk_bytes=chunk_bytes,
        )
        resolved = Path(entry.resolved_path)
        for prior in seen_resolved:
            try:
                is_same = os.path.samefile(prior, resolved)
            except OSError:
                is_same = _normalize_path_key(prior) == _normalize_path_key(resolved)
            if is_same:
                _fail(
                    f"adapter {spec.adapter_id!r} resolves to the same file as an earlier stack entry",
                    field=f"adapters[{index}].path",
                )
        seen_resolved.append(resolved)
        verified.append(entry)

    return VideoAdapterStackDescriptor(
        base_model=manifest.base_model,
        adapters=tuple(verified),
    )


def load_and_verify_adapter_stack(
    manifest_path: str | Path,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    allow_symlinks: bool = False,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> VideoAdapterStackDescriptor:
    """Convenience wrapper: load a manifest JSON file and verify its ordered stack."""

    manifest = load_adapter_manifest(manifest_path, allow_symlinks=allow_symlinks)
    return verify_adapter_stack(
        manifest,
        allowed_roots=allowed_roots,
        allow_symlinks=allow_symlinks,
        chunk_bytes=chunk_bytes,
    )
