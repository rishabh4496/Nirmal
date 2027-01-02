"""Strict, bounded request/result contracts for the isolated LTX worker.

Pure standard library + Pydantic v2: never imports numpy, torch, kukkiri, or
ltx_core in the host process.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
import multiprocessing.shared_memory
import os
import re
import struct
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator

from nirmal.core.errors import NirmalError, PrerequisiteUnavailableError
from nirmal.core.models import StrictModel

ColorOrder = Literal["RGB", "BGR"]
TensorDType = Literal["uint8", "float16", "float32"]

_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DTYPE_ITEMSIZE: dict[str, int] = {"uint8": 1, "float16": 2, "float32": 4}
_FLOAT_UNPACK: dict[str, str] = {"float16": "e", "float32": "f"}
_SUPPORTED_WEIGHTS_VERSIONS = frozenset({"ltx-v1.2", "ltx-v1.1", "ltx-v1"})


class LtxWorkerErrorCode(str, Enum):
    DISABLED = "worker_disabled"
    INTERPRETER_UNAVAILABLE = "interpreter_unavailable"
    RUNTIME_UNAVAILABLE = "runtime_unavailable"
    WEIGHTS_UNAVAILABLE = "weights_unavailable"
    CACHE_PATH_FORBIDDEN = "cache_path_forbidden"
    INVALID_REQUEST = "invalid_request"
    INVALID_RESPONSE = "invalid_response"
    PROTOCOL_ERROR = "protocol_error"
    SUBPROCESS_FAILED = "subprocess_failed"
    TIMEOUT = "worker_timeout"
    CANCELLED = "worker_cancelled"
    INFERENCE_FAILED = "inference_failed"
    CLEANUP_FAILED = "cleanup_failed"


class LtxWorkerError(NirmalError):
    code = LtxWorkerErrorCode.SUBPROCESS_FAILED.value

    def __init__(
        self,
        message: str,
        *,
        code: LtxWorkerErrorCode | str = LtxWorkerErrorCode.SUBPROCESS_FAILED,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        resolved = code.value if isinstance(code, LtxWorkerErrorCode) else code
        super().__init__(message, code=resolved, retryable=retryable, details=details)


class LtxWorkerUnavailableError(PrerequisiteUnavailableError):
    code = LtxWorkerErrorCode.RUNTIME_UNAVAILABLE.value

    def __init__(
        self,
        message: str,
        *,
        code: LtxWorkerErrorCode | str = LtxWorkerErrorCode.RUNTIME_UNAVAILABLE,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        resolved = code.value if isinstance(code, LtxWorkerErrorCode) else code
        super().__init__(message, code=resolved, retryable=retryable, details=details)


@dataclass(frozen=True)
class LtxBounds:
    max_frames: int = 256
    max_height: int = 2048
    max_width: int = 2048
    max_tensor_bytes: int = 512 * 1024 * 1024
    max_manifest_bytes: int = 256 * 1024
    max_output_capture_bytes: int = 64 * 1024

    def __post_init__(self) -> None:
        for name in (
            "max_frames",
            "max_height",
            "max_width",
            "max_tensor_bytes",
            "max_manifest_bytes",
            "max_output_capture_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


class TensorDescriptor(StrictModel):
    file: str
    shape: tuple[
        Annotated[int, Field(strict=True, gt=0)],
        Annotated[int, Field(strict=True, gt=0)],
        Annotated[int, Field(strict=True, gt=0)],
        Annotated[int, Field(strict=True, gt=0)],
    ]
    dtype: TensorDType
    color_order: ColorOrder
    byte_length: Annotated[int, Field(strict=True, gt=0)]
    sha256: str

    @field_validator("file")
    @classmethod
    def valid_filename(cls, value: str) -> str:
        if not _SAFE_FILENAME.fullmatch(value) or ".." in value:
            raise ValueError("tensor file must be a safe single filename without traversal")
        return value

    @field_validator("sha256")
    @classmethod
    def valid_sha256(cls, value: str) -> str:
        normalized = value.lower()
        if not _SHA256_RE.fullmatch(normalized):
            raise ValueError("sha256 must be 64 hexadecimal characters")
        return normalized

    @model_validator(mode="after")
    def valid_layout(self) -> "TensorDescriptor":
        n, h, w, c = self.shape
        if c != 3:
            raise ValueError("tensor channel dimension must be 3 (RGB or BGR)")
        expected = n * h * w * c * _DTYPE_ITEMSIZE[self.dtype]
        if self.byte_length != expected:
            raise ValueError(f"byte_length {self.byte_length} does not match shape/dtype size {expected}")
        return self


@dataclass(frozen=True, slots=True)
class SharedFrameSlotDescriptor:
    """JSON-safe address for one generation of a shared frame slot."""

    name: str
    slot_index: int
    shape: tuple[int, int, int, int]
    dtype: TensorDType
    generation: int
    byte_length: int
    slot_count: int
    slot_capacity: int

    def __post_init__(self) -> None:
        if not _SAFE_FILENAME.fullmatch(self.name) or ".." in self.name:
            raise ValueError("shared-memory name must be a safe single token")
        if isinstance(self.slot_index, bool) or not isinstance(self.slot_index, int) or self.slot_index < 0:
            raise ValueError("slot_index must be a non-negative integer")
        if len(self.shape) != 4 or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in self.shape):
            raise ValueError("shared frame shape must contain four positive dimensions")
        if self.dtype not in _DTYPE_ITEMSIZE:
            raise ValueError("shared frame dtype is unsupported")
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation <= 0 or self.generation % 2:
            raise ValueError("shared frame generation must be a positive even sequence number")
        if self.slot_count < 2 or self.slot_index >= self.slot_count:
            raise ValueError("shared frame slot index is outside slot_count")
        expected = math.prod(self.shape) * _DTYPE_ITEMSIZE[self.dtype]
        if self.byte_length != expected or self.byte_length > self.slot_capacity:
            raise ValueError("shared frame byte length does not match its shape or capacity")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "slot_index": self.slot_index,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "generation": self.generation,
            "byte_length": self.byte_length,
            "slot_count": self.slot_count,
            "slot_capacity": self.slot_capacity,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SharedFrameSlotDescriptor":
        shape = value.get("shape")
        if not isinstance(shape, (list, tuple)) or len(shape) != 4:
            raise ValueError("shared frame descriptor shape is invalid")
        return cls(
            name=value.get("name"),  # type: ignore[arg-type]
            slot_index=value.get("slot_index"),  # type: ignore[arg-type]
            shape=tuple(shape),  # type: ignore[arg-type]
            dtype=value.get("dtype"),  # type: ignore[arg-type]
            generation=value.get("generation"),  # type: ignore[arg-type]
            byte_length=value.get("byte_length"),  # type: ignore[arg-type]
            slot_count=value.get("slot_count"),  # type: ignore[arg-type]
            slot_capacity=value.get("slot_capacity"),  # type: ignore[arg-type]
        )


class SharedFrameRing:
    """Bounded shared-memory ring with a per-slot seqlock generation header.

    Worker messages contain only ``SharedFrameSlotDescriptor`` values. A live
    ``SharedMemory`` handle remains local to the process that opened it.
    """

    _HEADER_BYTES = 8
    _HEADER = struct.Struct("<Q")

    def __init__(self, slot_count: int, slot_capacity: int, *, name: str | None = None) -> None:
        if isinstance(slot_count, bool) or not isinstance(slot_count, int) or slot_count < 2:
            raise ValueError("slot_count must be an integer >= 2")
        if isinstance(slot_capacity, bool) or not isinstance(slot_capacity, int) or slot_capacity < 1:
            raise ValueError("slot_capacity must be a positive integer")
        self.slot_count = slot_count
        self.slot_capacity = slot_capacity
        self._stride = self._HEADER_BYTES + slot_capacity
        self._owner = name is None
        self._memory = multiprocessing.shared_memory.SharedMemory(
            create=self._owner,
            size=self._stride * slot_count if self._owner else 0,
            name=name,
        )
        try:
            if self._owner:
                for slot in range(slot_count):
                    self._HEADER.pack_into(self._memory.buf, slot * self._stride, 0)
            elif self._memory.size < self._stride * slot_count:
                raise ValueError("attached shared-memory ring is smaller than its layout")
        except BaseException:
            if self._owner:
                try:
                    self._memory.unlink()
                except FileNotFoundError:
                    pass
            self._memory.close()
            raise
        self.name = self._memory.name
        self._generations = [0] * slot_count
        self._closed = False
        self._unlinked = False

    @classmethod
    def attach(cls, descriptor: SharedFrameSlotDescriptor | Mapping[str, Any]) -> "SharedFrameRing":
        desc = descriptor if isinstance(descriptor, SharedFrameSlotDescriptor) else SharedFrameSlotDescriptor.from_dict(descriptor)
        return cls(desc.slot_count, desc.slot_capacity, name=desc.name)

    def publish(
        self,
        slot_index: int,
        data: bytes | bytearray | memoryview,
        *,
        shape: tuple[int, int, int, int],
        dtype: TensorDType,
    ) -> SharedFrameSlotDescriptor:
        if self._closed or not self._owner:
            raise LtxWorkerError("only an open ring owner can publish frame slots", code=LtxWorkerErrorCode.INVALID_REQUEST)
        if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not 0 <= slot_index < self.slot_count:
            raise LtxWorkerError("shared frame slot index is out of range", code=LtxWorkerErrorCode.INVALID_REQUEST)
        if dtype not in _DTYPE_ITEMSIZE:
            raise LtxWorkerError("shared frame dtype is unsupported", code=LtxWorkerErrorCode.INVALID_REQUEST)
        if len(shape) != 4 or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in shape):
            raise LtxWorkerError("shared frame shape must contain four positive dimensions", code=LtxWorkerErrorCode.INVALID_REQUEST)
        raw = memoryview(data).cast("B")
        expected = math.prod(shape) * _DTYPE_ITEMSIZE[dtype]
        if len(raw) != expected or expected > self.slot_capacity:
            raise LtxWorkerError("shared frame data length does not match shape or slot capacity", code=LtxWorkerErrorCode.INVALID_REQUEST)
        current = self._generations[slot_index]
        generation = current + 2
        offset = slot_index * self._stride
        self._HEADER.pack_into(self._memory.buf, offset, generation - 1)
        start = offset + self._HEADER_BYTES
        self._memory.buf[start:start + expected] = raw
        self._HEADER.pack_into(self._memory.buf, offset, generation)
        self._generations[slot_index] = generation
        return SharedFrameSlotDescriptor(
            name=self.name,
            slot_index=slot_index,
            shape=shape,
            dtype=dtype,
            generation=generation,
            byte_length=expected,
            slot_count=self.slot_count,
            slot_capacity=self.slot_capacity,
        )

    def read(self, descriptor: SharedFrameSlotDescriptor | Mapping[str, Any]) -> bytes:
        if self._closed:
            raise LtxWorkerError("shared frame ring is closed", code=LtxWorkerErrorCode.INVALID_REQUEST)
        desc = descriptor if isinstance(descriptor, SharedFrameSlotDescriptor) else SharedFrameSlotDescriptor.from_dict(descriptor)
        if desc.name != self.name or desc.slot_count != self.slot_count or desc.slot_capacity != self.slot_capacity:
            raise LtxWorkerError("shared frame descriptor points to a different ring", code=LtxWorkerErrorCode.INVALID_REQUEST)
        offset = desc.slot_index * self._stride
        before = self._HEADER.unpack_from(self._memory.buf, offset)[0]
        if before != desc.generation or before % 2:
            raise LtxWorkerError("shared frame slot generation is stale or being written", code=LtxWorkerErrorCode.INVALID_REQUEST)
        start = offset + self._HEADER_BYTES
        payload = bytes(self._memory.buf[start:start + desc.byte_length])
        after = self._HEADER.unpack_from(self._memory.buf, offset)[0]
        if before != after:
            raise LtxWorkerError("shared frame slot changed during read", code=LtxWorkerErrorCode.INVALID_REQUEST)
        return payload

    def close(self) -> None:
        if not self._closed:
            self._memory.close()
            self._closed = True

    def unlink(self) -> None:
        if not self._owner:
            raise LtxWorkerError("only the ring owner can unlink shared memory", code=LtxWorkerErrorCode.INVALID_REQUEST)
        if not self._unlinked:
            try:
                self._memory.unlink()
            except FileNotFoundError:
                # A killed child may have caused a platform resource tracker to
                # remove the name already. The mapping still needs close().
                pass
            self._unlinked = True

    def cleanup(self) -> None:
        try:
            if self._owner:
                self.unlink()
        finally:
            self.close()

    def __enter__(self) -> "SharedFrameRing":
        if self._closed:
            raise LtxWorkerError("shared frame ring is closed", code=LtxWorkerErrorCode.INVALID_REQUEST)
        return self

    def __exit__(self, *_: object) -> None:
        self.cleanup() if self._owner else self.close()


class LtxWorkerRequest(StrictModel):
    protocol_version: Literal[1] = 1
    request_id: str
    weights_root: str
    weights_version: str = "ltx-v1.2"
    adapter_path: str | None = None
    # ``strength`` is retained as the v1 compatibility spelling. New callers
    # should use lora_strength and/or lora_modules, whose range matches the v2
    # persisted settings contract.
    lora_strength: Annotated[float, Field(strict=True, ge=0.0, le=2.0, allow_inf_nan=False)] | None = None
    lora_modules: list[tuple[str, float]] = Field(default_factory=list, max_length=32)
    gpu_memory_cap_percent: Annotated[int, Field(strict=True, ge=1, le=90)] | None = None
    device: str = "cuda"
    compile: bool = False
    strength: Annotated[float, Field(strict=True, ge=0.50, le=1.40, allow_inf_nan=False)] = 1.05
    resident_blocks: Annotated[int, Field(strict=True, ge=0)] | None = None
    map_blocks: bool = False
    low_memory: bool = False
    crops: TensorDescriptor
    lead: TensorDescriptor | None = None
    crops_shared: dict[str, object] | None = None
    lead_shared: dict[str, object] | None = None
    output_color_order: ColorOrder = "RGB"
    output_file: str = "output.bin"
    result_file: str = "result.json"
    expected_output_shape: tuple[
        Annotated[int, Field(strict=True, gt=0)],
        Annotated[int, Field(strict=True, gt=0)],
        Annotated[int, Field(strict=True, gt=0)],
        Annotated[int, Field(strict=True, gt=0)],
    ]
    expected_output_dtype: Literal["uint8"] = "uint8"
    max_tensor_bytes: Annotated[int, Field(strict=True, gt=0)] = 512 * 1024 * 1024
    max_manifest_bytes: Annotated[int, Field(strict=True, gt=0)] = 256 * 1024

    @field_validator("request_id")
    @classmethod
    def valid_request_id(cls, value: str) -> str:
        if not _REQUEST_ID_RE.fullmatch(value):
            raise ValueError("request_id must contain only ASCII alphanumerics, '.', '_', or '-'")
        return value

    @field_validator("weights_version")
    @classmethod
    def valid_weights_version(cls, value: str) -> str:
        if value not in _SUPPORTED_WEIGHTS_VERSIONS:
            allowed = ", ".join(sorted(_SUPPORTED_WEIGHTS_VERSIONS))
            raise ValueError(f"unsupported weights_version {value!r}; expected one of: {allowed}")
        return value

    @field_validator("output_file", "result_file")
    @classmethod
    def valid_output_filename(cls, value: str) -> str:
        if not _SAFE_FILENAME.fullmatch(value) or ".." in value:
            raise ValueError("output and result filenames must be safe relative filenames")
        return value

    @model_validator(mode="after")
    def valid_request_contract(self) -> "LtxWorkerRequest":
        if self.lora_modules:
            seen: set[str] = set()
            for index, (path, strength) in enumerate(self.lora_modules):
                if not path or not Path(path).is_absolute():
                    raise ValueError(f"lora_modules[{index}] path must be an absolute local path")
                if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(float(strength)) or not 0.0 <= float(strength) <= 2.0:
                    raise ValueError(f"lora_modules[{index}] strength must be finite and in [0, 2]")
                key = os.path.normcase(os.path.normpath(path))
                if key in seen:
                    raise ValueError("lora_modules must not contain duplicate adapter paths")
                seen.add(key)
        if self.crops.dtype != "uint8":
            raise ValueError("crops tensor must use dtype 'uint8'")
        if self.lead is not None:
            if self.lead.dtype != "uint8":
                raise ValueError("lead tensor must use dtype 'uint8'")
            if self.lead.shape[1:] != self.crops.shape[1:]:
                raise ValueError("lead spatial dimensions and channels must match crops")
        if self.expected_output_shape != self.crops.shape:
            raise ValueError("expected_output_shape must match crops.shape")
        for field_name, descriptor, tensor in (
            ("crops_shared", self.crops_shared, self.crops),
            ("lead_shared", self.lead_shared, self.lead),
        ):
            if descriptor is None:
                continue
            if tensor is None:
                raise ValueError(f"{field_name} requires its matching tensor descriptor")
            try:
                shared = SharedFrameSlotDescriptor.from_dict(descriptor)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field_name} is invalid: {exc}") from exc
            if shared.shape != tensor.shape or shared.dtype != tensor.dtype or shared.byte_length != tensor.byte_length:
                raise ValueError(f"{field_name} layout must match its tensor descriptor")
        if len({self.crops.file, self.output_file, self.result_file, *( [self.lead.file] if self.lead else [] )}) != (
            4 if self.lead is not None else 3
        ):
            raise ValueError("request artifact filenames must be distinct")
        return self


class LtxWorkerResult(StrictModel):
    protocol_version: Literal[1] = 1
    request_id: str
    ok: bool
    error_code: str | None = None
    error_message: str | None = None
    output: TensorDescriptor | None = None
    runtime: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_result_state(self) -> "LtxWorkerResult":
        if self.ok:
            if self.output is None:
                raise ValueError("successful result must include an output tensor descriptor")
            if self.error_code is not None or self.error_message is not None:
                raise ValueError("successful result must not set error fields")
        else:
            if not self.error_code:
                raise ValueError("failed result must include error_code")
            if self.output is not None:
                raise ValueError("failed result must not include an output tensor descriptor")
        return self


def _dtype_name(dtype: Any) -> str:
    if isinstance(dtype, str):
        return dtype.lower()
    name = getattr(dtype, "name", None)
    if isinstance(name, str):
        return name.lower()
    return str(dtype).lower()


def extract_buffer_info(
    frames: Any,
    *,
    shape: tuple[int, int, int, int] | None = None,
    dtype: str | None = None,
) -> tuple[bytes, tuple[int, int, int, int], str]:
    """Extract contiguous raw bytes, shape, and dtype without importing numpy.

    Accepts either raw bytes/bytearray/memoryview (with explicit ``shape`` and
    ``dtype``) or a duck-typed ndarray exposing ``shape``, ``dtype``, and
    ``tobytes`` (or C-contiguous buffer protocol).
    """
    if isinstance(frames, (bytes, bytearray, memoryview)):
        if shape is None or dtype is None:
            raise LtxWorkerError(
                "shape and dtype are required when passing raw frame bytes",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )
        raw = bytes(frames)
        resolved_shape = tuple(int(dim) for dim in shape)
        resolved_dtype = _dtype_name(dtype)
    elif hasattr(frames, "shape") and hasattr(frames, "dtype") and hasattr(frames, "tobytes"):
        raw_shape = tuple(getattr(frames, "shape"))
        if shape is not None and tuple(shape) != tuple(raw_shape):
            raise LtxWorkerError(
                f"frame array shape {raw_shape} does not match explicit shape {shape}",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )
        resolved_shape = tuple(int(dim) for dim in raw_shape)
        resolved_dtype = _dtype_name(getattr(frames, "dtype"))
        if dtype is not None and _dtype_name(dtype) != resolved_dtype:
            raise LtxWorkerError(
                f"frame array dtype {resolved_dtype!r} does not match explicit dtype {dtype!r}",
                code=LtxWorkerErrorCode.INVALID_REQUEST,
            )
        flags = getattr(frames, "flags", None)
        if flags is not None and hasattr(flags, "c_contiguous") and not flags.c_contiguous:
            raw = frames.tobytes(order="C")
        else:
            raw = frames.tobytes()
    else:
        raise LtxWorkerError(
            "frames must be bytes-like or a numpy-compatible ndarray object",
            code=LtxWorkerErrorCode.INVALID_REQUEST,
        )

    if len(resolved_shape) != 4:
        raise LtxWorkerError(
            f"frame tensor must have 4 dimensions (N, H, W, 3), got {resolved_shape}",
            code=LtxWorkerErrorCode.INVALID_REQUEST,
        )
    return raw, (resolved_shape[0], resolved_shape[1], resolved_shape[2], resolved_shape[3]), resolved_dtype


def _check_finiteness(data: bytes, dtype: str, *, error_code: LtxWorkerErrorCode) -> None:
    if dtype == "uint8":
        return
    fmt_char = _FLOAT_UNPACK.get(dtype)
    if fmt_char is None:
        raise LtxWorkerError(f"unsupported tensor dtype {dtype!r}", code=error_code)
    itemsize = _DTYPE_ITEMSIZE[dtype]
    count = len(data) // itemsize
    if len(data) != count * itemsize:
        raise LtxWorkerError(f"tensor byte length {len(data)} is not aligned to {dtype}", code=error_code)
    try:
        values = struct.unpack(f"<{count}{fmt_char}", data)
    except struct.error as exc:
        raise LtxWorkerError(f"unable to decode {dtype} tensor buffer: {exc}", code=error_code) from exc
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise LtxWorkerError(
                f"tensor contains non-finite value ({value!r}) at element {index}",
                code=error_code,
                details={"index": index, "dtype": dtype},
            )


def validate_frame_buffer(
    data: bytes,
    *,
    shape: tuple[int, int, int, int],
    dtype: str,
    color_order: ColorOrder,
    bounds: LtxBounds,
    expected_shape: tuple[int, int, int, int] | None = None,
    expected_dtype: str | None = "uint8",
    expected_color_order: ColorOrder | None = None,
    error_code: LtxWorkerErrorCode = LtxWorkerErrorCode.INVALID_REQUEST,
) -> None:
    if color_order not in ("RGB", "BGR"):
        raise LtxWorkerError(
            f"color_order must be 'RGB' or 'BGR', got {color_order!r}",
            code=error_code,
        )
    if expected_color_order is not None and color_order != expected_color_order:
        raise LtxWorkerError(
            f"color_order mismatch: expected {expected_color_order!r}, got {color_order!r}",
            code=error_code,
        )
    if len(shape) != 4 or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in shape):
        raise LtxWorkerError(f"shape must be 4 positive integers (N, H, W, 3), got {shape!r}", code=error_code)
    n, h, w, c = shape
    if c != 3:
        raise LtxWorkerError(f"channel dimension must be 3, got {c}", code=error_code)
    if n > bounds.max_frames or h > bounds.max_height or w > bounds.max_width:
        raise LtxWorkerError(
            f"tensor shape {shape} exceeds bounds ({bounds.max_frames}, {bounds.max_height}, {bounds.max_width}, 3)",
            code=error_code,
            details={"shape": list(shape)},
        )
    if dtype not in _DTYPE_ITEMSIZE:
        raise LtxWorkerError(f"unsupported tensor dtype {dtype!r}", code=error_code)

    expected_bytes = n * h * w * c * _DTYPE_ITEMSIZE[dtype]
    if expected_bytes > bounds.max_tensor_bytes:
        raise LtxWorkerError(
            f"tensor byte size {expected_bytes} exceeds max_tensor_bytes {bounds.max_tensor_bytes}",
            code=error_code,
            details={"byte_length": expected_bytes, "max_tensor_bytes": bounds.max_tensor_bytes},
        )
    if len(data) != expected_bytes:
        raise LtxWorkerError(
            f"tensor byte length {len(data)} does not match shape/dtype size {expected_bytes}",
            code=error_code,
            details={"actual_bytes": len(data), "expected_bytes": expected_bytes},
        )

    # Always check finiteness before reporting dtype/shape mismatches so NaN/Inf
    # from a broken worker is surfaced explicitly.
    _check_finiteness(data, dtype, error_code=error_code)

    if expected_dtype is not None and dtype != expected_dtype:
        raise LtxWorkerError(
            f"dtype mismatch: expected {expected_dtype!r}, got {dtype!r}",
            code=error_code,
            details={"expected_dtype": expected_dtype, "actual_dtype": dtype},
        )
    if expected_shape is not None and shape != expected_shape:
        raise LtxWorkerError(
            f"shape mismatch: expected {expected_shape}, got {shape}",
            code=error_code,
            details={"expected_shape": list(expected_shape), "actual_shape": list(shape)},
        )


def convert_rgb_bgr_bytes(data: bytes, shape: tuple[int, int, int, int]) -> bytes:
    """Explicitly swap RGB <-> BGR channel order for contiguous uint8 NHWC bytes."""
    n, h, w, c = shape
    if c != 3 or len(data) != n * h * w * 3:
        raise LtxWorkerError(
            f"cannot swap RGB/BGR channels for shape {shape} and length {len(data)}",
            code=LtxWorkerErrorCode.INVALID_REQUEST,
        )
    out = bytearray(len(data))
    out[0::3] = data[2::3]
    out[1::3] = data[1::3]
    out[2::3] = data[0::3]
    return bytes(out)


def _resolve_contained_file(directory: Path, filename: str, *, error_code: LtxWorkerErrorCode) -> Path:
    if not _SAFE_FILENAME.fullmatch(filename) or ".." in filename:
        raise LtxWorkerError(f"unsafe artifact filename {filename!r}", code=error_code)
    base = directory.resolve()
    candidate = directory / filename
    if candidate.is_symlink():
        raise LtxWorkerError(f"refusing symlinked artifact {filename!r}", code=error_code)
    resolved = candidate.resolve()
    try:
        inside = os.path.commonpath([os.path.normcase(str(base)), os.path.normcase(str(resolved))]) == os.path.normcase(str(base))
    except ValueError:
        inside = False
    if not inside or resolved == base:
        raise LtxWorkerError(f"artifact path escapes request directory: {filename!r}", code=error_code)
    return resolved


def write_tensor_file(
    directory: Path,
    filename: str,
    data: bytes,
    *,
    shape: tuple[int, int, int, int],
    dtype: TensorDType,
    color_order: ColorOrder,
    bounds: LtxBounds,
) -> TensorDescriptor:
    validate_frame_buffer(
        data,
        shape=shape,
        dtype=dtype,
        color_order=color_order,
        bounds=bounds,
        expected_dtype="uint8",
        error_code=LtxWorkerErrorCode.INVALID_REQUEST,
    )
    target = _resolve_contained_file(directory, filename, error_code=LtxWorkerErrorCode.INVALID_REQUEST)
    digest = hashlib.sha256(data).hexdigest()
    tmp = target.with_name(f"{target.name}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return TensorDescriptor(
        file=filename,
        shape=shape,
        dtype=dtype,
        color_order=color_order,
        byte_length=len(data),
        sha256=digest,
    )


def read_and_validate_tensor_file(
    directory: Path,
    descriptor: TensorDescriptor,
    *,
    expected_shape: tuple[int, int, int, int],
    expected_dtype: TensorDType,
    expected_color_order: ColorOrder,
    bounds: LtxBounds,
    error_code: LtxWorkerErrorCode = LtxWorkerErrorCode.INVALID_RESPONSE,
) -> bytes:
    path = _resolve_contained_file(directory, descriptor.file, error_code=error_code)
    if not path.is_file():
        raise LtxWorkerError(f"missing tensor artifact {descriptor.file!r}", code=error_code)
    file_size = path.stat().st_size
    if file_size > bounds.max_tensor_bytes:
        raise LtxWorkerError(
            f"tensor artifact {descriptor.file!r} exceeds max_tensor_bytes ({file_size} > {bounds.max_tensor_bytes})",
            code=error_code,
        )
    if file_size != descriptor.byte_length:
        raise LtxWorkerError(
            f"tensor artifact {descriptor.file!r} size mismatch ({file_size} != {descriptor.byte_length})",
            code=error_code,
        )
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != descriptor.sha256:
        raise LtxWorkerError(f"tensor artifact {descriptor.file!r} sha256 mismatch", code=error_code)
    validate_frame_buffer(
        data,
        shape=descriptor.shape,
        dtype=descriptor.dtype,
        color_order=descriptor.color_order,
        bounds=bounds,
        expected_shape=expected_shape,
        expected_dtype=expected_dtype,
        expected_color_order=expected_color_order,
        error_code=error_code,
    )
    return data


def validate_manifest_bytes(path: Path, *, max_bytes: int, error_code: LtxWorkerErrorCode) -> bytes:
    if path.is_symlink():
        raise LtxWorkerError(f"refusing symlinked manifest {path.name!r}", code=error_code)
    if not path.is_file():
        raise LtxWorkerError(f"manifest file not found: {path.name!r}", code=error_code)
    size = path.stat().st_size
    if size <= 0 or size > max_bytes:
        raise LtxWorkerError(
            f"manifest {path.name!r} byte size {size} is outside bounds (1..{max_bytes})",
            code=error_code,
        )
    return path.read_bytes()
