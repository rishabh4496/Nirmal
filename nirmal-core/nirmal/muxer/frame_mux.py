"""Bounded-memory single-pass PyAV video muxer for frame-indexed replacements.

Consumes source video frames in presentation order and substitutes restored RGB
frames supplied via a bounded ``ReplacementFrameStore`` whose ``frame_sink``
method matches ``nirmal.restore.restore_span(..., frame_sink=...)`` directly.

Truthfulness guarantees:
- Re-encoding video to splice frame-level RGB replacements sets
  ``video_reencoded=True`` and ``clean_passthrough_packet_copied=False``.
- Untouched source frames are counted solely under ``passthrough_frame_count``,
  never under ``replaced_frame_count``.
- Audio and subtitle streams are stream-copied via ``add_stream_from_template``;
  incompatible container/codec combinations, unsupported stream types, missing
  timestamps, shape mismatches, out-of-range replacements, and clean-span
  violations fail explicitly instead of dropping streams or claiming success.
- Output is written to a sibling ``.partial`` file, verified against source
  frame count, presentation timestamps, and copied stream counts/hashes, and
  published atomically without overwriting existing outputs by default.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from nirmal.core.errors import NirmalError, PrerequisiteUnavailableError


class FrameMuxStatus(str, Enum):
    """Truthful outcome status for bounded-memory frame-replacement muxing."""

    COMPLETED = "completed"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FrameMuxError(NirmalError):
    """Base error for bounded-memory frame-replacement muxing."""

    code = "frame_mux_failed"


class FrameMuxUnavailableError(PrerequisiteUnavailableError):
    """Raised when required PyAV runtime, codec, or container format is unavailable."""

    code = "frame_mux_unavailable"


class FrameMuxContractError(FrameMuxError):
    """Raised when inputs, replacements, streams, or output checks violate contracts."""

    code = "frame_mux_contract_error"


class FrameMuxCancelledError(FrameMuxError):
    """Raised when cancellation is triggered at a safe packet or frame boundary."""

    code = "frame_mux_cancelled"


def _require_av_and_numpy() -> tuple[Any, Any]:
    try:
        import av
    except ImportError as exc:
        raise FrameMuxUnavailableError(
            "PyAV is required for bounded-memory video muxing",
            code="runtime_unavailable",
        ) from exc
    try:
        import numpy as np
    except ImportError as exc:
        raise FrameMuxUnavailableError(
            "numpy is required for bounded-memory video muxing",
            code="runtime_unavailable",
        ) from exc
    return av, np


def _is_cancelled(
    cancel_event: threading.Event | None,
    cancel_check: Callable[[], bool] | None,
) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return True
    if cancel_check is not None and bool(cancel_check()):
        return True
    return False


def _validate_rgb_array(
    np: Any,
    frame_rgb: Any,
    *,
    expected_hw: tuple[int, int] | None = None,
    label: str = "frame_rgb",
) -> Any:
    if not isinstance(frame_rgb, np.ndarray):
        raise FrameMuxContractError(f"{label} must be a numpy.ndarray, got {type(frame_rgb).__name__}")
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise FrameMuxContractError(f"{label} must have shape (H, W, 3), got {frame_rgb.shape}")
    if frame_rgb.dtype != np.uint8:
        raise FrameMuxContractError(f"{label} must have dtype uint8, got {frame_rgb.dtype}")
    if frame_rgb.shape[0] <= 0 or frame_rgb.shape[1] <= 0:
        raise FrameMuxContractError(f"{label} dimensions must be positive, got {frame_rgb.shape}")
    if expected_hw is not None and (int(frame_rgb.shape[0]), int(frame_rgb.shape[1])) != expected_hw:
        raise FrameMuxContractError(
            f"{label} spatial shape {(int(frame_rgb.shape[0]), int(frame_rgb.shape[1]))} "
            f"does not match expected {expected_hw}"
        )
    return frame_rgb


def _validate_frame_index(frame_index: Any) -> int:
    if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
        raise FrameMuxContractError(f"frame_index must be a non-negative integer, got {frame_index!r}")
    return frame_index


@dataclass(frozen=True, slots=True)
class _SpilledFrame:
    path: Path
    shape: tuple[int, int, int]
    byte_length: int
    sha256: str


class ReplacementFrameStore:
    """Bounded-memory store for restored RGB24 frames keyed by 0-based frame index.

    Implements ``frame_sink(frame_index, frame_rgb)`` directly so callers can
    pass it to ``nirmal.restore.restore_span`` without holding an entire video
    in host RAM. Frames exceeding ``max_memory_frames`` or ``max_memory_bytes``
    spill atomically to raw ``uint8`` files under ``spill_dir`` (or an owned
    temporary directory) with SHA-256 verification on readback.
    """

    def __init__(
        self,
        *,
        expected_hw: tuple[int, int] | None = None,
        expected_frame_count: int | None = None,
        max_memory_frames: int = 16,
        max_memory_bytes: int = 256 * 1024 * 1024,
        spill_dir: str | Path | None = None,
        allow_overwrite: bool = False,
    ) -> None:
        if expected_hw is not None:
            eh, ew = expected_hw
            if (
                isinstance(eh, bool)
                or isinstance(ew, bool)
                or not isinstance(eh, int)
                or not isinstance(ew, int)
                or eh <= 0
                or ew <= 0
            ):
                raise ValueError("expected_hw must be two positive integers (height, width)")
        if expected_frame_count is not None and (
            isinstance(expected_frame_count, bool)
            or not isinstance(expected_frame_count, int)
            or expected_frame_count < 0
        ):
            raise ValueError("expected_frame_count must be a non-negative integer")
        if isinstance(max_memory_frames, bool) or not isinstance(max_memory_frames, int) or max_memory_frames < 0:
            raise ValueError("max_memory_frames must be a non-negative integer")
        if isinstance(max_memory_bytes, bool) or not isinstance(max_memory_bytes, int) or max_memory_bytes < 0:
            raise ValueError("max_memory_bytes must be a non-negative integer")

        self._expected_hw: tuple[int, int] | None = expected_hw
        self._expected_frame_count = expected_frame_count
        self._max_memory_frames = max_memory_frames
        self._max_memory_bytes = max_memory_bytes
        self._allow_overwrite = allow_overwrite

        self._memory: OrderedDict[int, Any] = OrderedDict()
        self._memory_bytes = 0
        self._spilled: dict[int, _SpilledFrame] = {}
        self._spill_dir: Path | None = Path(spill_dir).resolve() if spill_dir is not None else None
        self._owns_spill_dir = False
        self._closed = False
        self.spilled_frame_count = 0

    def __enter__(self) -> "ReplacementFrameStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def expected_hw(self) -> tuple[int, int] | None:
        return self._expected_hw

    @property
    def spill_dir(self) -> Path | None:
        """Directory holding disk-backed frames, when disk spilling is enabled."""
        return self._spill_dir

    @property
    def memory_frame_count(self) -> int:
        return len(self._memory)

    @property
    def memory_bytes(self) -> int:
        return self._memory_bytes

    @property
    def spilled_active_count(self) -> int:
        return len(self._spilled)

    @property
    def frame_indices(self) -> tuple[int, ...]:
        return tuple(sorted(set(self._memory) | set(self._spilled)))

    def __len__(self) -> int:
        return len(self._memory) + len(self._spilled)

    def __contains__(self, frame_index: object) -> bool:
        return frame_index in self._memory or frame_index in self._spilled

    def _ensure_open(self) -> None:
        if self._closed:
            raise FrameMuxContractError("ReplacementFrameStore is already closed")

    def _ensure_spill_dir(self) -> Path:
        if self._spill_dir is None:
            self._spill_dir = Path(tempfile.mkdtemp(prefix="nirmal_mux_spill_")).resolve()
            self._owns_spill_dir = True
        else:
            self._spill_dir.mkdir(parents=True, exist_ok=True)
        return self._spill_dir

    def _spill_frame_to_disk(self, frame_index: int, arr: Any) -> None:
        directory = self._ensure_spill_dir()
        filename = f"frame_{frame_index:08d}.rgb"
        target = directory / filename
        if target.is_symlink():
            raise FrameMuxContractError(f"refusing symlinked spill target: {target.name}")
        raw = arr.tobytes(order="C")
        digest = hashlib.sha256(raw).hexdigest()
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        self._spilled[frame_index] = _SpilledFrame(
            path=target,
            shape=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
            byte_length=len(raw),
            sha256=digest,
        )
        self.spilled_frame_count += 1

    def _evict_if_needed(self) -> None:
        while self._memory and (
            len(self._memory) > self._max_memory_frames or self._memory_bytes > self._max_memory_bytes
        ):
            evict_idx, evict_arr = self._memory.popitem(last=False)
            self._memory_bytes -= int(evict_arr.nbytes)
            self._spill_frame_to_disk(evict_idx, evict_arr)

    def frame_sink(self, frame_index: int, frame_rgb: Any) -> None:
        """Accept one restored RGB24 ``uint8`` frame (matches ``restore_span``)."""
        self.put(frame_index, frame_rgb)

    def put(self, frame_index: int, frame_rgb: Any) -> None:
        self._ensure_open()
        _, np = _require_av_and_numpy()
        idx = _validate_frame_index(frame_index)
        if self._expected_frame_count is not None and idx >= self._expected_frame_count:
            raise FrameMuxContractError(
                f"replacement frame_index {idx} exceeds expected_frame_count {self._expected_frame_count}"
            )
        if (idx in self._memory or idx in self._spilled) and not self._allow_overwrite:
            raise FrameMuxContractError(f"duplicate replacement submitted for frame_index {idx}")

        arr = _validate_rgb_array(np, frame_rgb, expected_hw=self._expected_hw, label=f"replacement[{idx}]")
        if self._expected_hw is None:
            self._expected_hw = (int(arr.shape[0]), int(arr.shape[1]))

        owned = np.ascontiguousarray(arr, dtype=np.uint8).copy()

        # Replace an existing memory entry immediately. Existing spill files stay
        # indexed until a replacement has been accepted; spilled writes publish
        # with os.replace, so the old bytes survive any failure before publish.
        if idx in self._memory:
            prev = self._memory.pop(idx)
            self._memory_bytes -= int(prev.nbytes)

        if self._max_memory_frames == 0 or int(owned.nbytes) > self._max_memory_bytes:
            self._spill_frame_to_disk(idx, owned)
            return

        self._memory[idx] = owned
        self._memory_bytes += int(owned.nbytes)
        self._evict_if_needed()
        # If the new value stayed in memory, its prior persisted value is now
        # obsolete. If it was evicted, _spill_frame_to_disk atomically published
        # the new bytes at the same deterministic path and refreshed the entry.
        if idx in self._memory and idx in self._spilled:
            previous = self._spilled.pop(idx)
            previous.path.unlink(missing_ok=True)

    def index_existing_spill(self, frame_index: int, *, expected_sha256: str | None = None) -> str:
        """Index a previously persisted RGB spill without rewriting its bytes.

        This is used when a job resumes after process restart. The deterministic
        spill file is validated in place and registered directly; it is never
        rewritten through :meth:`put`.
        """
        self._ensure_open()
        idx = _validate_frame_index(frame_index)
        if self._expected_frame_count is not None and idx >= self._expected_frame_count:
            raise FrameMuxContractError(
                f"replacement frame_index {idx} exceeds expected_frame_count {self._expected_frame_count}"
            )
        if idx in self._memory or idx in self._spilled:
            raise FrameMuxContractError(f"duplicate replacement submitted for frame_index {idx}")
        if self._spill_dir is None or self._expected_hw is None:
            raise FrameMuxContractError("existing spill indexing requires spill_dir and expected_hw")

        path = self._spill_dir / f"frame_{idx:08d}.rgb"
        if path.is_symlink() or not path.is_file():
            raise FrameMuxContractError(f"persisted replacement frame {idx} is not a regular spill file")
        try:
            if path.resolve(strict=True).parent != self._spill_dir:
                raise FrameMuxContractError(f"persisted replacement frame {idx} escapes spill_dir")
        except OSError as exc:
            raise FrameMuxContractError(f"persisted replacement frame {idx} is unavailable") from exc
        raw = path.read_bytes()
        height, width = self._expected_hw
        expected_length = height * width * 3
        if len(raw) != expected_length:
            raise FrameMuxContractError(
                f"persisted replacement frame {idx} has {len(raw)} bytes; expected {expected_length}"
            )
        digest = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise FrameMuxContractError(f"persisted replacement frame {idx} sha256 does not match its checkpoint")
        self._spilled[idx] = _SpilledFrame(
            path=path,
            shape=(height, width, 3),
            byte_length=expected_length,
            sha256=digest,
        )
        self.spilled_frame_count += 1
        return digest

    def frame_sha256(self, frame_index: int) -> str:
        """Return the SHA-256 of one current replacement frame, validating spills."""
        self._ensure_open()
        idx = _validate_frame_index(frame_index)
        if idx in self._memory:
            return hashlib.sha256(self._memory[idx].tobytes(order="C")).hexdigest()
        if idx in self._spilled:
            entry = self._spilled[idx]
            self._read_spilled(idx, entry)
            return entry.sha256
        raise KeyError(idx)

    def _read_spilled(self, frame_index: int, entry: _SpilledFrame) -> Any:
        _, np = _require_av_and_numpy()
        if entry.path.is_symlink():
            raise FrameMuxContractError(f"refusing symlinked spill file for frame {frame_index}")
        if not entry.path.is_file():
            raise FrameMuxContractError(f"spilled replacement file missing for frame {frame_index}")
        if self._spill_dir is not None:
            base = self._spill_dir.resolve()
            resolved = entry.path.resolve()
            try:
                inside = os.path.commonpath([os.path.normcase(str(base)), os.path.normcase(str(resolved))]) == os.path.normcase(str(base))
            except ValueError:
                inside = False
            if not inside or resolved == base:
                raise FrameMuxContractError(f"spilled replacement escapes spill_dir for frame {frame_index}")
        raw = entry.path.read_bytes()
        if len(raw) != entry.byte_length:
            raise FrameMuxContractError(
                f"spilled replacement size mismatch for frame {frame_index} ({len(raw)} != {entry.byte_length})"
            )
        if hashlib.sha256(raw).hexdigest() != entry.sha256:
            raise FrameMuxContractError(f"spilled replacement sha256 mismatch for frame {frame_index}")
        return np.frombuffer(raw, dtype=np.uint8).reshape(entry.shape).copy()

    def get(self, frame_index: int) -> Any:
        """Read one replacement frame without deleting it."""
        self._ensure_open()
        idx = _validate_frame_index(frame_index)
        if idx in self._memory:
            return self._memory[idx]
        if idx in self._spilled:
            return self._read_spilled(idx, self._spilled[idx])
        raise KeyError(idx)

    def pop(self, frame_index: int) -> Any:
        """Read and release one replacement frame (deleting its spill file if spilled)."""
        self._ensure_open()
        idx = _validate_frame_index(frame_index)
        if idx in self._memory:
            arr = self._memory.pop(idx)
            self._memory_bytes -= int(arr.nbytes)
            return arr
        if idx in self._spilled:
            entry = self._spilled.pop(idx)
            try:
                return self._read_spilled(idx, entry)
            finally:
                entry.path.unlink(missing_ok=True)
        raise KeyError(idx)

    def discard_range(self, start_frame: int, end_frame: int) -> int:
        """Release cached and spilled replacements in ``[start_frame, end_frame]`` inclusive."""
        if self._closed or end_frame < start_frame:
            return 0
        removed = 0
        for idx in [k for k in self._memory if start_frame <= k <= end_frame]:
            arr = self._memory.pop(idx)
            self._memory_bytes -= int(arr.nbytes)
            removed += 1
        for idx in [k for k in self._spilled if start_frame <= k <= end_frame]:
            entry = self._spilled.pop(idx)
            try:
                entry.path.unlink(missing_ok=True)
            except OSError:
                pass
            removed += 1
        return removed

    def close(self, *, preserve_spill_files: bool = False) -> None:
        """Clear memory cache and remove indexed spills unless preservation is requested.

        ``preserve_spill_files`` is intended for failed recovery: indexed files
        existed before this store was opened and must remain available for a retry.
        """
        self._memory.clear()
        self._memory_bytes = 0
        if not preserve_spill_files:
            for entry in list(self._spilled.values()):
                try:
                    entry.path.unlink(missing_ok=True)
                except OSError:
                    pass
        self._spilled.clear()
        if not preserve_spill_files and self._owns_spill_dir and self._spill_dir is not None and self._spill_dir.exists():
            shutil.rmtree(self._spill_dir, ignore_errors=True)
        self._closed = True


@dataclass(frozen=True, slots=True)
class FrameMuxConfig:
    """Configuration for frame replacement with optional closed-GOP splicing."""

    video_codec: str = "libx264"
    pix_fmt: str = "yuv420p"
    codec_options: tuple[tuple[str, str], ...] = (("preset", "medium"), ("crf", "16"))
    require_cuda_decode: bool = False
    output_format: str | None = None
    overwrite: bool = False
    preserve_audio: bool = True
    preserve_subtitles: bool = True
    preserve_metadata: bool = True
    fail_on_unsupported_streams: bool = True
    allow_multiple_video_streams: bool = False
    allow_unconsumed_replacements: bool = False
    consume_replacements: bool = False
    expected_clean_ranges: tuple[tuple[int, int], ...] = ()
    video_stream_index: int | None = None
    splice_mode: Literal["auto", "smart_gop", "full_reencode"] = "full_reencode"

    def __post_init__(self) -> None:
        if not isinstance(self.video_codec, str) or not self.video_codec.strip():
            raise ValueError("video_codec must be a non-empty string")
        if not isinstance(self.pix_fmt, str) or not self.pix_fmt.strip():
            raise ValueError("pix_fmt must be a non-empty string")
        if type(self.require_cuda_decode) is not bool:
            raise TypeError("require_cuda_decode must be bool")
        if not isinstance(self.splice_mode, str) or self.splice_mode not in {"auto", "smart_gop", "full_reencode"}:
            raise ValueError("splice_mode must be 'auto', 'smart_gop', or 'full_reencode'")
        for start, end in self.expected_clean_ranges:
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end < start
            ):
                raise ValueError(f"invalid clean passthrough range ({start}, {end})")


@dataclass(frozen=True, slots=True)
class FrameMuxResult:
    """Truthful outcome summary for bounded-memory frame-replacement muxing."""

    status: FrameMuxStatus
    output_path: str | None
    source_path: str
    total_video_frames: int
    replaced_frame_count: int
    passthrough_frame_count: int
    video_reencoded: bool
    clean_passthrough_packet_copied: bool
    source_video_codec: str | None
    output_video_codec: str | None
    audio_streams_copied: int
    subtitle_streams_copied: int
    metadata_preserved: bool
    timeline_verified: bool
    error_code: str | None = None
    error_message: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    packet_copied_frame_count: int = 0
    reencoded_frame_count: int = 0
    fallback_reasons: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status is FrameMuxStatus.COMPLETED


def _partial_sibling(output_path: Path) -> Path:
    return output_path.with_name(f".{output_path.stem}.nirmal-{uuid.uuid4().hex}.partial{output_path.suffix}")


def _publish_output(partial_path: Path, output_path: Path, *, overwrite: bool) -> None:
    if overwrite:
        os.replace(partial_path, output_path)
        return
    try:
        os.link(partial_path, output_path)
    except FileExistsError as exc:
        raise FrameMuxContractError(
            f"output path already exists: {output_path}",
            code="output_exists",
        ) from exc
    except OSError as exc:
        raise FrameMuxError(
            f"completed output could not be published atomically ({type(exc).__name__})",
            code="publish_failed",
        ) from exc
    partial_path.unlink(missing_ok=True)


def _filtered_metadata(raw: Any) -> dict[str, str]:
    if not raw:
        return {}
    return {
        str(k): str(v)
        for k, v in dict(raw).items()
        if str(k).casefold() != "encoder"
    }


def _copy_color_properties(src_cctx: Any, dst_cctx: Any) -> None:
    for attr in ("color_primaries", "color_trc", "colorspace", "color_range"):
        val = getattr(src_cctx, attr, None)
        if _normalize_color_tag(attr, val) is not None:
            try:
                setattr(dst_cctx, attr, val)
            except (TypeError, ValueError):
                pass
    sar = getattr(src_cctx, "sample_aspect_ratio", None)
    if sar is not None and sar.numerator > 0 and sar.denominator > 0:
        try:
            dst_cctx.sample_aspect_ratio = sar
        except (TypeError, ValueError):
            pass


def _pixel_format_bit_depth(pixel_format: Any) -> int:
    name = str(getattr(pixel_format, "name", pixel_format) or "").casefold()
    if name in {"p010le", "p010be", "p210le", "p210be", "nv20le"}:
        return 10
    if name in {"p016le", "p016be", "p216le", "p216be"}:
        return 16
    if name in {"rgb48le", "rgb48be", "bgr48le", "bgr48be"}:
        return 16
    import re

    match = re.search(r"yuv\d*p(10|12|14|16)|(?:gbrp|gbrap|p|rgb|bgr|gray)(10|12|14|16)", name)
    return int(next(value for value in match.groups() if value)) if match else 8


def _codec_bit_depth(codec_context: Any) -> int:
    raw_depth = getattr(codec_context, "bits_per_raw_sample", None)
    try:
        depth = int(raw_depth or 0)
    except (TypeError, ValueError):
        depth = 0
    if depth > 0:
        return depth
    pixel_format = getattr(codec_context, "format", None)
    components = getattr(pixel_format, "components", ()) if pixel_format is not None else ()
    component_depths = [int(getattr(component, "bits", 0) or 0) for component in components]
    return max(component_depths, default=0) or _pixel_format_bit_depth(pixel_format)


def _requires_even_dimensions(pixel_format: str, width: int, height: int) -> bool:
    normalized = pixel_format.casefold()
    is_420 = normalized.startswith("yuv420p") or normalized in {
        "nv12", "nv21", "p010le", "p016le", "yuvj420p",
    }
    if is_420:
        return width % 2 != 0 or height % 2 != 0
    is_422 = normalized.startswith("yuv422p") or normalized in {"p210le", "p216le", "nv16", "nv20le"}
    return is_422 and width % 2 != 0


def _hdr_output_error(codec_context: Any, output_pixel_format: str) -> str | None:
    source_bit_depth = _codec_bit_depth(codec_context)
    transfer_tag = _normalize_color_tag("color_trc", getattr(codec_context, "color_trc", None))
    if (
        transfer_tag in {"16", "18"}
        and source_bit_depth > 8
        and _pixel_format_bit_depth(output_pixel_format) <= 8
    ):
        return (
            f"Preserving {source_bit_depth}-bit HDR requires a 10-bit-or-higher output pixel format; "
            f"{output_pixel_format!r} would truncate HDR precision."
        )
    return None


def _select_video_encoder(av: Any, requested: str) -> str | None:
    """Use an available H.264 encoder when the configured libx264 is absent."""
    if requested in av.codecs_available:
        return requested
    if requested != "libx264":
        return None
    for candidate in ("h264_nvenc", "libx264", "libopenh264", "h264_mf"):
        if candidate in av.codecs_available:
            try:
                codec = av.codec.Codec(candidate, "w")
            except Exception:
                continue
            if getattr(codec, "type", "video") == "video":
                return candidate
    return None


def _codec_options_for_encoder(encoder: str, options: tuple[tuple[str, str], ...]) -> dict[str, str]:
    selected = dict(options)
    if encoder == "h264_nvenc":
        crf = selected.pop("crf", None)
        if crf is not None:
            selected.setdefault("cq", crf)
    elif encoder != "libx264":
        selected.pop("crf", None)
        selected.pop("preset", None)
    return selected


_COLOR_UNSPECIFIED = {
    "color_primaries": {2},
    "color_trc": {2},
    "colorspace": {2},
    "color_range": {0},
}
_COLOR_NAME_ALIASES = {
    "reserved0": "0",
    "bt709": "1",
    "mpeg": "1",
    "limited": "1",
    "tv": "1",
    "jpeg": "2",
    "full": "2",
    "pc": "2",
    "unspecified": "2",
    "bt470bg": "5",
    "smpte170m": "6",
    "bt2020": "9",
    "smpte2084": "16",
    "arib-std-b67": "18",
}


def _normalize_color_tag(attr: str, value: Any) -> str | None:
    """Normalize PyAV enums, ffprobe names, and numeric color-tag aliases."""
    if value is None:
        return None
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        raw = str(value).casefold().strip()
        if "." in raw:
            raw = raw.rsplit(".", 1)[-1]
        raw = raw.strip("<> ")
        if raw in _COLOR_UNSPECIFIED.get(attr, set()):
            return None
        if raw in {str(item) for item in _COLOR_UNSPECIFIED.get(attr, set())}:
            return None
        return _COLOR_NAME_ALIASES.get(raw, raw)
    if numeric in _COLOR_UNSPECIFIED.get(attr, set()):
        return None
    return _COLOR_NAME_ALIASES.get(str(numeric), str(numeric))


def _specified_color_tags(codec_context: Any) -> dict[str, str]:
    return {
        attr: normalized
        for attr in ("color_primaries", "color_trc", "colorspace", "color_range")
        if (normalized := _normalize_color_tag(attr, getattr(codec_context, attr, None))) is not None
    }


@dataclass(frozen=True, slots=True)
class _AudioTimeline:
    first_timestamp: Fraction
    last_timestamp: Fraction
    packet_end_timestamp: Fraction
    stream_duration: Fraction | None
    time_base: Fraction

    @property
    def duration(self) -> Fraction:
        if self.stream_duration is not None and self.stream_duration > 0:
            return self.stream_duration
        return max(Fraction(0), self.packet_end_timestamp - self.first_timestamp)


def _audio_packet_timeline(
    timeline: _AudioTimeline | None,
    packet: Any,
    stream: Any,
) -> _AudioTimeline | None:
    raw_timestamp = packet.pts if packet.pts is not None else packet.dts
    if raw_timestamp is None:
        return timeline
    packet_time_base = _stream_time_base_fraction(getattr(packet, "time_base", None))
    stream_time_base = _stream_time_base_fraction(getattr(stream, "time_base", None))
    time_base = packet_time_base or stream_time_base
    if time_base is None:
        return timeline
    timestamp = Fraction(int(raw_timestamp)) * time_base
    packet_duration = max(0, int(getattr(packet, "duration", 0) or 0))
    packet_end = timestamp + packet_duration * time_base
    stream_duration_value = getattr(stream, "duration", None)
    stream_duration = (
        Fraction(int(stream_duration_value)) * stream_time_base
        if stream_duration_value is not None and stream_time_base is not None and int(stream_duration_value) > 0
        else None
    )
    if timeline is None:
        return _AudioTimeline(timestamp, timestamp, packet_end, stream_duration, time_base)
    return _AudioTimeline(timeline.first_timestamp, timestamp, packet_end, stream_duration, time_base)


def _audio_timeline_problems(
    expected: _AudioTimeline | None,
    actual: _AudioTimeline | None,
) -> list[str]:
    if expected is None:
        return []
    if actual is None:
        return ["output audio stream has no timestamped packets"]
    tolerance = max(expected.time_base, actual.time_base)
    problems: list[str] = []
    for label, expected_value, actual_value in (
        ("first", expected.first_timestamp, actual.first_timestamp),
        ("last", expected.last_timestamp, actual.last_timestamp),
    ):
        if abs(actual_value - expected_value) > tolerance:
            problems.append(
                f"output audio {label} packet timestamp {actual_value} != source {expected_value} "
                f"within {tolerance}"
            )
    if abs(actual.duration - expected.duration) > tolerance:
        problems.append(
            f"output audio duration {actual.duration} != source {expected.duration} within {tolerance}"
        )
    return problems


def _stream_time_base_fraction(tb: Any) -> Fraction | None:
    if tb is None or tb.denominator == 0:
        return None
    return Fraction(int(tb.numerator), int(tb.denominator))


def _check_clean_ranges(
    replacement_indices: Sequence[int],
    clean_ranges: tuple[tuple[int, int], ...],
) -> None:
    if not clean_ranges or not replacement_indices:
        return
    for idx in replacement_indices:
        for start, end in clean_ranges:
            if start <= idx <= end:
                raise FrameMuxContractError(
                    f"replacement frame {idx} violates clean passthrough range [{start}, {end}]",
                    code="clean_passthrough_violation",
                )


def _verify_muxed_output(
    av: Any,
    output_path: Path,
    *,
    expected_video_times: list[Fraction],
    expected_video_width: int,
    expected_video_height: int,
    expected_video_tb: Fraction,
    expected_audio_packets: list[int],
    expected_audio_codecs: list[str | None],
    expected_subtitle_packets: list[int],
    expected_subtitle_codecs: list[str | None],
    expected_subtitle_hashes: list[str],
    expected_container_metadata: dict[str, str],
    expected_audio_timelines: Sequence[_AudioTimeline | None] = (),
    expected_video_colors: dict[str, str] | None = None,
    require_cuda_decode: bool = False,
) -> tuple[bool, bool, list[str]]:
    problems: list[str] = []
    metadata_ok = True
    try:
        if require_cuda_decode:
            hwaccel = av.codec.hwaccel.HWAccel(
                device_type="cuda",
                allow_software_fallback=False,
            )
            output_container = av.open(str(output_path), mode="r", hwaccel=hwaccel)
        else:
            output_container = av.open(str(output_path), mode="r")
        with output_container as vc:
            if expected_container_metadata:
                out_meta_lower = {str(k).casefold(): str(v) for k, v in dict(vc.metadata).items()}
                for key, value in expected_container_metadata.items():
                    if out_meta_lower.get(key.casefold()) != value:
                        metadata_ok = False
                        break

            v_streams = list(vc.streams.video)
            if len(v_streams) != 1:
                return False, metadata_ok, [f"expected 1 output video stream, found {len(v_streams)}"]
            out_vs = v_streams[0]
            out_w = int(out_vs.cctx.width or 0)
            out_h = int(out_vs.cctx.height or 0)
            if out_w != expected_video_width or out_h != expected_video_height:
                problems.append(
                    f"output dimensions ({out_w}x{out_h}) != source ({expected_video_width}x{expected_video_height})"
                )
            for attr, expected_color in (expected_video_colors or {}).items():
                actual_color = _normalize_color_tag(attr, getattr(out_vs.cctx, attr, None))
                if actual_color != expected_color:
                    problems.append(
                        f"output video {attr} tag {actual_color!r} != copied source tag {expected_color!r}"
                    )

            a_streams = list(vc.streams.audio)
            s_streams = list(vc.streams.subtitles)
            if len(a_streams) != len(expected_audio_packets):
                problems.append(
                    f"output audio stream count {len(a_streams)} != expected {len(expected_audio_packets)}"
                )
            if len(s_streams) != len(expected_subtitle_packets):
                problems.append(
                    f"output subtitle stream count {len(s_streams)} != expected {len(expected_subtitle_packets)}"
                )

            out_tb = _stream_time_base_fraction(out_vs.time_base) or expected_video_tb
            tolerance = max(expected_video_tb, out_tb)

            out_audio_counts = [0] * len(a_streams)
            out_audio_timelines: list[_AudioTimeline | None] = [None] * len(a_streams)
            out_subtitle_counts = [0] * len(s_streams)
            out_subtitle_hashers = [hashlib.sha256() for _ in s_streams]
            audio_ord = {s.index: i for i, s in enumerate(a_streams)}
            sub_ord = {s.index: i for i, s in enumerate(s_streams)}
            out_video_times: list[Fraction] = []

            for i, s in enumerate(a_streams):
                if i < len(expected_audio_codecs) and expected_audio_codecs[i] is not None:
                    if s.codec_context.name != expected_audio_codecs[i]:
                        problems.append(
                            f"output audio[{i}] codec {s.codec_context.name!r} != expected {expected_audio_codecs[i]!r}"
                        )
            for i, s in enumerate(s_streams):
                if i < len(expected_subtitle_codecs) and expected_subtitle_codecs[i] is not None:
                    if s.codec_context.name != expected_subtitle_codecs[i]:
                        problems.append(
                            f"output subtitle[{i}] codec {s.codec_context.name!r} != expected {expected_subtitle_codecs[i]!r}"
                        )

            demux_streams = [out_vs, *a_streams, *s_streams]
            for pkt in vc.demux(demux_streams):
                s_idx = pkt.stream.index
                if s_idx == out_vs.index:
                    for frame in pkt.decode():
                        if frame.pts is None:
                            problems.append(f"output video frame {len(out_video_times)} is missing PTS")
                            continue
                        f_tb = _stream_time_base_fraction(frame.time_base) or out_tb
                        out_video_times.append(int(frame.pts) * f_tb)
                elif s_idx in audio_ord:
                    if pkt.dts is None and pkt.pts is None:
                        continue
                    ord_i = audio_ord[s_idx]
                    out_audio_counts[ord_i] += 1
                    out_audio_timelines[ord_i] = _audio_packet_timeline(
                        out_audio_timelines[ord_i], pkt, a_streams[ord_i]
                    )
                elif s_idx in sub_ord:
                    if pkt.dts is None and pkt.pts is None:
                        continue
                    ord_i = sub_ord[s_idx]
                    out_subtitle_counts[ord_i] += 1
                    out_subtitle_hashers[ord_i].update(bytes(pkt))

            if len(out_video_times) != len(expected_video_times):
                problems.append(
                    f"output video frame count {len(out_video_times)} != source {len(expected_video_times)}"
                )
            else:
                for idx, (src_t, out_t) in enumerate(zip(expected_video_times, out_video_times)):
                    if abs(out_t - src_t) > tolerance:
                        problems.append(
                            f"output video frame {idx} timestamp drift {float(out_t - src_t):.6f}s exceeds tolerance"
                        )
                        break

            for i, expected_cnt in enumerate(expected_audio_packets):
                if i < len(out_audio_counts) and out_audio_counts[i] != expected_cnt:
                    problems.append(
                        f"output audio[{i}] packet count {out_audio_counts[i]} != source {expected_cnt}"
                    )
                if i < len(expected_audio_timelines):
                    actual_timeline = out_audio_timelines[i] if i < len(out_audio_timelines) else None
                    problems.extend(
                        f"output audio[{i}] {problem}"
                        for problem in _audio_timeline_problems(expected_audio_timelines[i], actual_timeline)
                    )
            for i, (expected_cnt, expected_hash) in enumerate(zip(expected_subtitle_packets, expected_subtitle_hashes)):
                if i < len(out_subtitle_counts):
                    if out_subtitle_counts[i] != expected_cnt:
                        problems.append(
                            f"output subtitle[{i}] packet count {out_subtitle_counts[i]} != source {expected_cnt}"
                        )
                    elif out_subtitle_hashers[i].hexdigest() != expected_hash:
                        problems.append(f"output subtitle[{i}] packet payload hash differs from source")
    except Exception as exc:
        problems.append(f"verification failed ({type(exc).__name__}): {exc}")
        return False, metadata_ok, problems

    return len(problems) == 0, metadata_ok, problems


def mux_video_with_replacements(
    *,
    source_path: str | Path,
    output_path: str | Path,
    replacements: ReplacementFrameStore,
    config: FrameMuxConfig = FrameMuxConfig(),
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    pre_publish_check: Callable[[], None] | None = None,
) -> FrameMuxResult:
    """Mux ``source_path`` into ``output_path`` replacing only supplied frame indices.

    Runs the configured bounded-memory mux path:
    - Video frames are decoded in presentation order, replaced only where
      ``frame_index in replacements``, and encoded preserving exact source PTS
      and time_base.
    - Smart splice modes copy complete clean closed GOP packets and encode only
      complete dirty GOPs; unsupported sources fall back only in ``auto`` mode.
    - Audio and subtitle streams are stream-copied directly when enabled and
      supported by the target container; unsupported codecs or stream types fail
      explicitly.
    - ``.partial`` output is verified before atomic publication and always
      removed on error or cancellation. ``pre_publish_check`` runs after output
      verification and before atomic publication.
    """
    source = Path(source_path).resolve(strict=False)
    output = Path(output_path).absolute()
    fallback_reasons: tuple[str, ...] = ()

    def _result(
        status: FrameMuxStatus,
        *,
        total: int = 0,
        replaced: int = 0,
        passthrough: int = 0,
        src_codec: str | None = None,
        out_codec: str | None = None,
        audio_copied: int = 0,
        subtitle_copied: int = 0,
        metadata_preserved: bool = False,
        timeline_verified: bool = False,
        error_code: str | None = None,
        error_message: str | None = None,
        details: dict[str, Any] | None = None,
        video_reencoded: bool = False,
    ) -> FrameMuxResult:
        return FrameMuxResult(
            status=status,
            output_path=str(output) if status is FrameMuxStatus.COMPLETED else None,
            source_path=str(source),
            total_video_frames=total,
            replaced_frame_count=replaced,
            passthrough_frame_count=passthrough,
            video_reencoded=video_reencoded,
            clean_passthrough_packet_copied=False,
            source_video_codec=src_codec,
            output_video_codec=out_codec,
            audio_streams_copied=audio_copied,
            subtitle_streams_copied=subtitle_copied,
            metadata_preserved=metadata_preserved,
            timeline_verified=timeline_verified,
            error_code=error_code,
            error_message=error_message,
            details=dict(details or {}),
            packet_copied_frame_count=0,
            reencoded_frame_count=total if status is FrameMuxStatus.COMPLETED and video_reencoded else 0,
            fallback_reasons=fallback_reasons,
        )

    if _is_cancelled(cancel_event, cancel_check):
        return _result(
            FrameMuxStatus.CANCELLED,
            error_code="frame_mux_cancelled",
            error_message="Muxing cancelled before opening source media.",
        )

    if pre_publish_check is not None and not callable(pre_publish_check):
        return _result(
            FrameMuxStatus.FAILED,
            error_code="invalid_pre_publish_check",
            error_message="pre_publish_check must be callable.",
        )

    try:
        av, np = _require_av_and_numpy()
    except FrameMuxUnavailableError as exc:
        return _result(FrameMuxStatus.UNAVAILABLE, error_code=exc.code, error_message=exc.message)

    if not source.is_file():
        return _result(
            FrameMuxStatus.FAILED,
            error_code="source_not_found",
            error_message=f"Source video file does not exist: {source}",
        )
    if os.path.normcase(str(source)) == os.path.normcase(str(output.resolve(strict=False))):
        return _result(
            FrameMuxStatus.FAILED,
            error_code="in_place_overwrite_forbidden",
            error_message="output_path must differ from source_path",
        )
    if output.exists() and not config.overwrite:
        return _result(
            FrameMuxStatus.FAILED,
            error_code="output_exists",
            error_message=f"Output file already exists and overwrite is False: {output}",
        )
    output_video_codec = _select_video_encoder(av, config.video_codec)
    if output_video_codec is None:
        return _result(
            FrameMuxStatus.UNAVAILABLE,
            error_code="encoder_unavailable",
            error_message=f"Requested video encoder {config.video_codec!r} and supported H.264 fallbacks are not available in PyAV.",
        )
    if config.output_format is not None and config.output_format not in av.formats_available:
        return _result(
            FrameMuxStatus.UNAVAILABLE,
            error_code="format_unavailable",
            error_message=f"Requested output format {config.output_format!r} is not available in PyAV.",
        )

    replacement_indices = replacements.frame_indices
    try:
        _check_clean_ranges(replacement_indices, config.expected_clean_ranges)
    except FrameMuxContractError as exc:
        return _result(FrameMuxStatus.FAILED, error_code=exc.code, error_message=exc.message)

    if config.splice_mode != "full_reencode":
        from nirmal.muxer.smart_splice import execute_smart_gop_splice

        smart_result, smart_reasons = execute_smart_gop_splice(
            source_path=source,
            output_path=output,
            replacements=replacements,
            config=config,
            cancel_event=cancel_event,
            cancel_check=cancel_check,
            progress_callback=progress_callback,
            pre_publish_check=pre_publish_check,
        )
        if smart_result is not None:
            return smart_result
        fallback_reasons = tuple(smart_reasons)
        if "frame_mux_cancelled" in fallback_reasons:
            return _result(
                FrameMuxStatus.CANCELLED,
                error_code="frame_mux_cancelled",
                error_message="Muxing cancelled during smart splice.",
            )
        if config.splice_mode == "smart_gop":
            return _result(
                FrameMuxStatus.FAILED,
                error_code="smart_splice_ineligible",
                error_message="Closed-GOP smart splicing was not eligible or failed verification.",
                details={"fallback_reasons": list(fallback_reasons)},
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial_sibling(output)

    total_frames = 0
    replaced_count = 0
    passthrough_count = 0
    src_video_codec: str | None = None
    audio_copied = 0
    subtitle_copied = 0
    consumed_indices: set[int] = set()
    video_reencoded = False

    try:
        if config.require_cuda_decode:
            try:
                hwaccel = av.codec.hwaccel.HWAccel(
                    device_type="cuda",
                    allow_software_fallback=False,
                )
                input_container = av.open(str(source), mode="r", hwaccel=hwaccel)
            except Exception as exc:
                return _result(
                    FrameMuxStatus.UNAVAILABLE,
                    error_code="cuda_decode_unavailable",
                    error_message=(
                        "CUDA video decode was required and software fallback is disabled "
                        f"({type(exc).__name__})."
                    ),
                )
        else:
            input_container = av.open(str(source), mode="r")
        with input_container as ic:
            video_streams = list(ic.streams.video)
            if not video_streams:
                return _result(
                    FrameMuxStatus.FAILED,
                    error_code="no_video_stream",
                    error_message=f"Source container has no video stream: {source}",
                )
            if len(video_streams) > 1 and not config.allow_multiple_video_streams:
                return _result(
                    FrameMuxStatus.FAILED,
                    error_code="multiple_video_streams_unsupported",
                    error_message=f"Source contains {len(video_streams)} video streams; only single-video muxing is enabled.",
                )
            if config.video_stream_index is None:
                in_vs = video_streams[0]
            else:
                in_vs = next((s for s in video_streams if s.index == config.video_stream_index), None)
                if in_vs is None:
                    return _result(
                        FrameMuxStatus.FAILED,
                        error_code="video_stream_not_found",
                        error_message=f"Video stream index {config.video_stream_index} not found in source.",
                    )

            src_video_codec = in_vs.codec_context.name
            width = int(in_vs.cctx.width or 0)
            height = int(in_vs.cctx.height or 0)
            if width <= 0 or height <= 0:
                return _result(
                    FrameMuxStatus.FAILED,
                    src_codec=src_video_codec,
                    error_code="invalid_source_dimensions",
                    error_message=f"Source video has invalid dimensions ({width}x{height}).",
                )
            if _requires_even_dimensions(config.pix_fmt, width, height):
                return _result(
                    FrameMuxStatus.FAILED,
                    src_codec=src_video_codec,
                    error_code="unsupported_dimensions",
                    error_message=f"Pixel format {config.pix_fmt!r} requires even dimensions, got {width}x{height}.",
                )
            hdr_output_error = _hdr_output_error(in_vs.cctx, config.pix_fmt)
            if hdr_output_error is not None:
                return _result(
                    FrameMuxStatus.FAILED,
                    src_codec=src_video_codec,
                    out_codec=output_video_codec,
                    error_code="hdr_bit_depth_unsupported",
                    error_message=hdr_output_error,
                )
            if replacements.expected_hw is not None and replacements.expected_hw != (height, width):
                return _result(
                    FrameMuxStatus.FAILED,
                    src_codec=src_video_codec,
                    error_code="replacement_shape_mismatch",
                    error_message=(
                        f"Replacement store dimensions {replacements.expected_hw} do not match "
                        f"source video dimensions ({height}, {width})."
                    ),
                )

            src_tb = _stream_time_base_fraction(in_vs.time_base)
            if src_tb is None:
                return _result(
                    FrameMuxStatus.FAILED,
                    src_codec=src_video_codec,
                    error_code="missing_time_base",
                    error_message="Source video stream has no valid time_base.",
                )

            audio_streams = list(ic.streams.audio) if config.preserve_audio else []
            subtitle_streams = list(ic.streams.subtitles) if config.preserve_subtitles else []

            handled_indexes = {in_vs.index} | {s.index for s in audio_streams} | {s.index for s in subtitle_streams}
            if config.fail_on_unsupported_streams:
                unhandled = [
                    (s.index, s.type)
                    for s in ic.streams
                    if s.index not in handled_indexes
                    and not (s.type == "audio" and not config.preserve_audio)
                    and not (s.type == "subtitle" and not config.preserve_subtitles)
                ]
                if unhandled:
                    return _result(
                        FrameMuxStatus.FAILED,
                        src_codec=src_video_codec,
                        error_code="unsupported_stream_type",
                        error_message=f"Source contains unsupported streams that cannot be preserved safely: {unhandled}",
                    )

            rate_obj = in_vs.average_rate or in_vs.guessed_rate
            if rate_obj is not None and rate_obj.numerator > 0 and rate_obj.denominator > 0:
                enc_rate = Fraction(int(rate_obj.numerator), int(rate_obj.denominator))
            else:
                enc_rate = Fraction(30, 1)

            container_meta = _filtered_metadata(ic.metadata) if config.preserve_metadata else {}
            open_kwargs: dict[str, Any] = {"mode": "w"}
            if config.output_format is not None:
                open_kwargs["format"] = config.output_format

            expected_video_times: list[Fraction] = []
            expected_audio_packets = [0] * len(audio_streams)
            expected_audio_codecs = [s.codec_context.name for s in audio_streams]
            expected_audio_timelines: list[_AudioTimeline | None] = [None] * len(audio_streams)
            expected_video_colors = _specified_color_tags(in_vs.cctx)
            expected_subtitle_packets = [0] * len(subtitle_streams)
            expected_subtitle_codecs = [s.codec_context.name for s in subtitle_streams]
            subtitle_hashers = [hashlib.sha256() for _ in subtitle_streams]
            audio_ord = {s.index: i for i, s in enumerate(audio_streams)}
            sub_ord = {s.index: i for i, s in enumerate(subtitle_streams)}

            with av.open(str(partial), **open_kwargs) as oc:
                if container_meta:
                    oc.metadata.update(container_meta)

                out_vs = oc.add_stream(output_video_codec, rate=enc_rate)
                out_vs.cctx.width = width
                out_vs.cctx.height = height
                out_vs.cctx.pix_fmt = config.pix_fmt
                out_vs.cctx.time_base = src_tb
                out_vs.cctx.options = _codec_options_for_encoder(output_video_codec, config.codec_options)
                _copy_color_properties(in_vs.cctx, out_vs.cctx)
                if config.preserve_metadata:
                    v_meta = _filtered_metadata(in_vs.metadata)
                    if v_meta:
                        out_vs.metadata.update(v_meta)

                stream_map: dict[int, Any] = {}
                try:
                    for s in audio_streams:
                        out_s = oc.add_stream_from_template(s)
                        try:
                            out_s.time_base = s.time_base
                        except (AttributeError, TypeError, ValueError):
                            pass
                        if config.preserve_metadata:
                            s_meta = _filtered_metadata(s.metadata)
                            if s_meta:
                                out_s.metadata.update(s_meta)
                        stream_map[s.index] = out_s
                        audio_copied += 1
                    for s in subtitle_streams:
                        out_s = oc.add_stream_from_template(s)
                        try:
                            out_s.time_base = s.time_base
                        except (AttributeError, TypeError, ValueError):
                            pass
                        if config.preserve_metadata:
                            s_meta = _filtered_metadata(s.metadata)
                            if s_meta:
                                out_s.metadata.update(s_meta)
                        stream_map[s.index] = out_s
                        subtitle_copied += 1
                except (ValueError, av.error.FFmpegError) as exc:
                    return _result(
                        FrameMuxStatus.UNAVAILABLE,
                        src_codec=src_video_codec,
                        out_codec=output_video_codec,
                        error_code="codec_container_unsupported",
                        error_message=f"Output container does not support stream-copying source track: {exc}",
                    )

                video_reencoded = True
                demux_streams = [in_vs, *audio_streams, *subtitle_streams]

                for pkt in ic.demux(demux_streams):
                    if _is_cancelled(cancel_event, cancel_check):
                        return _result(
                            FrameMuxStatus.CANCELLED,
                            total=total_frames,
                            replaced=replaced_count,
                            passthrough=passthrough_count,
                            src_codec=src_video_codec,
                            out_codec=output_video_codec,
                            audio_copied=audio_copied,
                            subtitle_copied=subtitle_copied,
                            video_reencoded=video_reencoded,
                            error_code="frame_mux_cancelled",
                            error_message="Muxing cancelled at packet boundary.",
                        )

                    s_idx = pkt.stream.index
                    if s_idx == in_vs.index:
                        for src_frame in pkt.decode():
                            if _is_cancelled(cancel_event, cancel_check):
                                return _result(
                                    FrameMuxStatus.CANCELLED,
                                    total=total_frames,
                                    replaced=replaced_count,
                                    passthrough=passthrough_count,
                                    src_codec=src_video_codec,
                                    out_codec=output_video_codec,
                                    audio_copied=audio_copied,
                                    subtitle_copied=subtitle_copied,
                                    video_reencoded=video_reencoded,
                                    error_code="frame_mux_cancelled",
                                    error_message="Muxing cancelled at video frame boundary.",
                                )
                            if src_frame.pts is None:
                                return _result(
                                    FrameMuxStatus.FAILED,
                                    total=total_frames,
                                    replaced=replaced_count,
                                    passthrough=passthrough_count,
                                    src_codec=src_video_codec,
                                    out_codec=output_video_codec,
                                    video_reencoded=video_reencoded,
                                    error_code="missing_frame_timestamp",
                                    error_message=f"Source video frame {total_frames} is missing PTS.",
                                )

                            frame_tb = _stream_time_base_fraction(src_frame.time_base) or src_tb
                            src_pts = int(src_frame.pts)
                            expected_video_times.append(src_pts * frame_tb)

                            frame_idx = total_frames
                            if frame_idx in replacements:
                                arr = (
                                    replacements.pop(frame_idx)
                                    if config.consume_replacements
                                    else replacements.get(frame_idx)
                                )
                                _validate_rgb_array(
                                    np,
                                    arr,
                                    expected_hw=(height, width),
                                    label=f"replacement[{frame_idx}]",
                                )
                                out_frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                                if config.pix_fmt != "rgb24":
                                    raw_colorspace = getattr(in_vs.cctx, "colorspace", None)
                                    src_space = int(raw_colorspace) if raw_colorspace not in (None, 0, 2) else None
                                    raw_color_range = getattr(in_vs.cctx, "color_range", None)
                                    try:
                                        dst_range = (
                                            av.video.reformatter.ColorRange(raw_color_range)
                                            if raw_color_range not in (None, 0)
                                            else av.video.reformatter.ColorRange.MPEG
                                        )
                                    except (TypeError, ValueError):
                                        dst_range = av.video.reformatter.ColorRange.MPEG
                                    reformat_kwargs: dict[str, Any] = {
                                        "format": config.pix_fmt,
                                        "src_color_range": av.video.reformatter.ColorRange.JPEG,
                                        "dst_color_range": dst_range,
                                    }
                                    if src_space is not None:
                                        reformat_kwargs["src_colorspace"] = src_space
                                        reformat_kwargs["dst_colorspace"] = src_space
                                    out_frame = out_frame.reformat(**reformat_kwargs)
                                replaced_count += 1
                                consumed_indices.add(frame_idx)
                            else:
                                if src_frame.format is not None and src_frame.format.name == config.pix_fmt:
                                    out_frame = src_frame
                                else:
                                    out_frame = src_frame.reformat(format=config.pix_fmt)
                                passthrough_count += 1

                            out_frame.pts = src_pts
                            out_frame.time_base = frame_tb
                            out_frame.pict_type = av.video.frame.PictureType.NONE
                            for out_pkt in out_vs.encode(out_frame):
                                oc.mux(out_pkt)

                            total_frames += 1
                            if progress_callback is not None:
                                progress_callback(total_frames, replaced_count)
                    elif s_idx in audio_ord:
                        if pkt.dts is None and pkt.pts is None:
                            continue
                        ord_i = audio_ord[s_idx]
                        expected_audio_packets[ord_i] += 1
                        expected_audio_timelines[ord_i] = _audio_packet_timeline(
                            expected_audio_timelines[ord_i], pkt, audio_streams[ord_i]
                        )
                        pkt.stream = stream_map[s_idx]
                        oc.mux(pkt)
                    elif s_idx in sub_ord:
                        if pkt.dts is None and pkt.pts is None:
                            continue
                        ord_i = sub_ord[s_idx]
                        expected_subtitle_packets[ord_i] += 1
                        subtitle_hashers[ord_i].update(bytes(pkt))
                        pkt.stream = stream_map[s_idx]
                        oc.mux(pkt)

                # Flush delayed video encoder packets.
                for out_pkt in out_vs.encode():
                    oc.mux(out_pkt)

        if total_frames == 0:
            return _result(
                FrameMuxStatus.FAILED,
                src_codec=src_video_codec,
                out_codec=output_video_codec,
                video_reencoded=video_reencoded,
                error_code="empty_source_video",
                error_message="Source video stream decoded zero frames.",
            )

        out_of_range = sorted(idx for idx in replacement_indices if idx >= total_frames)
        if out_of_range:
            return _result(
                FrameMuxStatus.FAILED,
                total=total_frames,
                replaced=replaced_count,
                passthrough=passthrough_count,
                src_codec=src_video_codec,
                out_codec=output_video_codec,
                video_reencoded=video_reencoded,
                error_code="replacement_out_of_range",
                error_message=(
                    f"Replacement frame indices exceed decoded source frame count ({total_frames}): "
                    f"{out_of_range[:8]}"
                ),
                details={"out_of_range_indices": out_of_range},
            )

        unconsumed = sorted(idx for idx in replacement_indices if idx not in consumed_indices)
        if unconsumed and not config.allow_unconsumed_replacements:
            return _result(
                FrameMuxStatus.FAILED,
                total=total_frames,
                replaced=replaced_count,
                passthrough=passthrough_count,
                src_codec=src_video_codec,
                out_codec=output_video_codec,
                video_reencoded=video_reencoded,
                error_code="unconsumed_replacements",
                error_message=f"Some replacement frames were never consumed: {unconsumed[:8]}",
                details={"unconsumed_indices": unconsumed},
            )

        verified_ok, metadata_ok, problems = _verify_muxed_output(
            av,
            partial,
            expected_video_times=expected_video_times,
            expected_video_width=width,
            expected_video_height=height,
            expected_video_tb=src_tb,
            expected_audio_packets=expected_audio_packets,
            expected_audio_codecs=expected_audio_codecs,
            expected_subtitle_packets=expected_subtitle_packets,
            expected_subtitle_codecs=expected_subtitle_codecs,
            expected_subtitle_hashes=[h.hexdigest() for h in subtitle_hashers],
            expected_container_metadata=container_meta,
            expected_audio_timelines=expected_audio_timelines,
            expected_video_colors=expected_video_colors,
            require_cuda_decode=config.require_cuda_decode,
        )
        if not verified_ok:
            return _result(
                FrameMuxStatus.FAILED,
                total=total_frames,
                replaced=replaced_count,
                passthrough=passthrough_count,
                src_codec=src_video_codec,
                out_codec=output_video_codec,
                audio_copied=audio_copied,
                subtitle_copied=subtitle_copied,
                metadata_preserved=metadata_ok if config.preserve_metadata else False,
                timeline_verified=False,
                video_reencoded=video_reencoded,
                error_code="output_verification_failed",
                error_message="Muxed output failed timeline/stream verification: " + "; ".join(problems),
                details={"problems": problems},
            )

        if _is_cancelled(cancel_event, cancel_check):
            # A pause or cancel that arrived during output verification must take effect
            # before the atomic publish; once published, the output exists for good.
            return _result(
                FrameMuxStatus.CANCELLED,
                total=total_frames,
                replaced=replaced_count,
                passthrough=passthrough_count,
                src_codec=src_video_codec,
                out_codec=output_video_codec,
                audio_copied=audio_copied,
                subtitle_copied=subtitle_copied,
                error_code="frame_mux_cancelled",
                error_message="Muxing cancelled before output publication.",
                video_reencoded=video_reencoded,
            )

        if pre_publish_check is not None:
            pre_publish_check()
        if _is_cancelled(cancel_event, cancel_check):
            # The source-identity callback may hash a large file. A stop/pause
            # received while that check runs must still win before publication.
            return _result(
                FrameMuxStatus.CANCELLED,
                total=total_frames,
                replaced=replaced_count,
                passthrough=passthrough_count,
                src_codec=src_video_codec,
                out_codec=output_video_codec,
                audio_copied=audio_copied,
                subtitle_copied=subtitle_copied,
                error_code="frame_mux_cancelled",
                error_message="Muxing cancelled before output publication.",
                video_reencoded=video_reencoded,
            )
        _publish_output(partial, output, overwrite=config.overwrite)
        return _result(
            FrameMuxStatus.COMPLETED,
            total=total_frames,
            replaced=replaced_count,
            passthrough=passthrough_count,
            src_codec=src_video_codec,
            out_codec=output_video_codec,
            audio_copied=audio_copied,
            subtitle_copied=subtitle_copied,
            metadata_preserved=(metadata_ok if config.preserve_metadata else False),
            timeline_verified=True,
            video_reencoded=video_reencoded,
        )
    except FrameMuxCancelledError as exc:
        return _result(
            FrameMuxStatus.CANCELLED,
            total=total_frames,
            replaced=replaced_count,
            passthrough=passthrough_count,
            src_codec=src_video_codec,
            out_codec=output_video_codec,
            video_reencoded=video_reencoded,
            error_code=exc.code,
            error_message=exc.message,
        )
    except FrameMuxUnavailableError as exc:
        return _result(
            FrameMuxStatus.UNAVAILABLE,
            total=total_frames,
            replaced=replaced_count,
            passthrough=passthrough_count,
            src_codec=src_video_codec,
            out_codec=output_video_codec,
            video_reencoded=video_reencoded,
            error_code=exc.code,
            error_message=exc.message,
        )
    except FrameMuxError as exc:
        return _result(
            FrameMuxStatus.FAILED,
            total=total_frames,
            replaced=replaced_count,
            passthrough=passthrough_count,
            src_codec=src_video_codec,
            out_codec=output_video_codec,
            video_reencoded=video_reencoded,
            error_code=exc.code,
            error_message=exc.message,
        )
    except Exception as exc:
        return _result(
            FrameMuxStatus.FAILED,
            total=total_frames,
            replaced=replaced_count,
            passthrough=passthrough_count,
            src_codec=src_video_codec,
            out_codec=output_video_codec,
            video_reencoded=video_reencoded,
            error_code="frame_mux_failed",
            error_message=f"Muxing failed ({type(exc).__name__}): {exc}",
        )
    finally:
        partial.unlink(missing_ok=True)
