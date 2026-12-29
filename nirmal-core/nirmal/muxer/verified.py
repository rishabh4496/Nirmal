"""Stage 4 assembly gate: frame-replacement muxing only after Stage 3 PASS.

``assemble_verified_output`` is the public entry point. It accepts one or more real
Stage 3 ``VerificationResult`` values only when every result and metric passed, each
result names the same source SHA-256, and the exact union of verified absolute frame
ranges matches the replacement store. Rejected verification calls fail before opening
the source or creating an output. Accepted calls verify the source hash before muxing
and again immediately before atomic publication while holding the source stable
against writes, replacement, and deletion on Windows.

Limits of this gate:
- Stage 3 thresholds are uncalibrated (``thresholds_calibrated`` is False on every
  result today). This gate does not require calibration; PASS means PASS under the
  current provisional thresholds and is not a production quality guarantee.
- Muxing is frame-level: video is decoded and re-encoded, so ``video_reencoded`` is
  True and ``clean_passthrough_packet_copied`` is False. Audio and subtitle streams are
  stream-copied only when the target container supports them.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from contextlib import contextmanager
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Iterator

from nirmal.verifier import CheckStatus, VerificationResult, VerificationStatus

from .frame_mux import (
    FrameMuxConfig,
    FrameMuxCancelledError,
    FrameMuxContractError,
    FrameMuxResult,
    FrameMuxStatus,
    ReplacementFrameStore,
    mux_video_with_replacements,
)

# Metrics that must be present and PASS for a verification to authorize assembly.
REQUIRED_VERIFICATION_METRICS: tuple[str, ...] = (
    "residual_mosaic_fraction",
    "sharpness_gain",
    "temporal_excess",
    "seam_edge_excess",
)


class VerifiedAssemblyRejectedError(FrameMuxContractError):
    """Raised when Stage 3 evidence or source identity does not authorize assembly."""

    code = "verification_gate_rejected"


def _reject(code: str, message: str) -> VerifiedAssemblyRejectedError:
    return VerifiedAssemblyRejectedError(message, code=code)


def _file_sha256(path: Path, *, cancel_check: Callable[[], bool] | None = None) -> str:
    if cancel_check is not None and cancel_check():
        raise FrameMuxCancelledError("Muxing cancelled while checking source identity")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if cancel_check is not None and cancel_check():
                raise FrameMuxCancelledError("Muxing cancelled while checking source identity")
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _hold_source_stable(source: Path) -> Iterator[None]:
    """Prevent source replacement or writes while Stage 4 hashes and demuxes it.

    Windows is the production target. A read handle that shares only reads makes
    Windows reject new write/delete handles until mux publication completes. POSIX
    uses an advisory shared lock for local development and tests.
    """
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        )
        create_file.restype = wintypes.HANDLE
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL

        handle = create_file(
            str(source),
            0x80000000,  # GENERIC_READ
            0x00000001,  # FILE_SHARE_READ: deny new writes and deletes
            None,
            3,  # OPEN_EXISTING
            0x00000080,  # FILE_ATTRIBUTE_NORMAL
            None,
        )
        invalid_handle = wintypes.HANDLE(-1).value
        if handle == invalid_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            close_handle(handle)
        return

    if os.name == "posix":
        import fcntl

        with source.open("rb") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return

    raise _reject("source_lock_unavailable", "source stability cannot be guaranteed on this platform")


def _cancelled_result(source: Path, config: FrameMuxConfig) -> FrameMuxResult:
    return FrameMuxResult(
        status=FrameMuxStatus.CANCELLED,
        output_path=None,
        source_path=str(source),
        total_video_frames=0,
        replaced_frame_count=0,
        passthrough_frame_count=0,
        video_reencoded=False,
        clean_passthrough_packet_copied=False,
        source_video_codec=None,
        output_video_codec=config.video_codec,
        audio_streams_copied=0,
        subtitle_streams_copied=0,
        metadata_preserved=False,
        timeline_verified=False,
        error_code="frame_mux_cancelled",
        error_message="Muxing cancelled while checking source identity.",
    )


def _require_passed(verification: object) -> tuple[VerificationResult, ...]:
    """Return verified spans, or raise unless every result is a full PASS."""
    if verification is None:
        raise _reject("verification_missing", "no Stage 3 verification was supplied")
    if isinstance(verification, VerificationResult):
        results = (verification,)
    elif isinstance(verification, Sequence) and not isinstance(verification, (str, bytes)):
        results = tuple(verification)
    else:
        results = ()
    if not results or any(not isinstance(item, VerificationResult) for item in results):
        raise _reject(
            "verification_missing",
            "Stage 3 verification must contain one or more VerificationResult values",
        )
    for result in results:
        status = result.status
        if status is VerificationStatus.UNAVAILABLE:
            raise _reject("verification_unavailable", "Stage 3 verification is unavailable; assembly is refused")
        if status is not VerificationStatus.PASS:
            raise _reject(
                "verification_not_passed",
                f"Stage 3 verification status is {getattr(status, 'value', status)!r}; only 'pass' may be assembled",
            )
        if isinstance(result.frame_count, bool) or not isinstance(result.frame_count, int) or result.frame_count <= 0:
            raise _reject("verification_missing", "Stage 3 verification must cover at least one frame")
        if isinstance(result.start_frame, bool) or not isinstance(result.start_frame, int) or result.start_frame < 0:
            raise _reject("verification_missing", "Stage 3 verification has an invalid absolute start frame")
        if not isinstance(result.source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", result.source_sha256):
            raise _reject("verification_source_mismatch", "Stage 3 result has no valid source SHA-256")
        metrics = result.metrics or {}
        for name in REQUIRED_VERIFICATION_METRICS:
            if metrics.get(name) is None:
                raise _reject("verification_not_passed", f"Stage 3 verification is missing required metric {name!r}")
        for name, check in metrics.items():
            check_status = getattr(check, "status", None)
            if check_status is not CheckStatus.PASS:
                raise _reject(
                    "verification_not_passed",
                    f"Stage 3 metric {name!r} is {getattr(check_status, 'value', check_status)!r}; all metrics must pass",
                )
    return results


def require_verified_assembly(
    replacements: ReplacementFrameStore,
    verification: VerificationResult | Sequence[VerificationResult] | None,
    *,
    source_sha256: str,
    expected_replacement_sha256: Mapping[int, str] | None = None,
) -> None:
    """Raise ``VerifiedAssemblyRejectedError`` unless ``verification`` authorizes ``replacements``.

    Performs no I/O. Accepts only full PASS results whose absolute frame ranges exactly
    cover the replacement indices, with no gaps, extras, or overlaps.
    """
    if not isinstance(replacements, ReplacementFrameStore):
        raise TypeError("replacements must be a ReplacementFrameStore")
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise _reject("verification_source_mismatch", "expected source SHA-256 must be lowercase hexadecimal")
    results = _require_passed(verification)
    for result in results:
        if result.source_sha256 != source_sha256:
            raise _reject("verification_source_mismatch", "Stage 3 result does not match the assembly source SHA-256")

    indices = replacements.frame_indices  # sorted and unique
    if not indices:
        raise _reject("verification_coverage_mismatch", "no replacement frames were supplied")
    verified_indices: list[int] = []
    for result in results:
        verified_indices.extend(range(result.start_frame, result.end_frame + 1))
    if len(verified_indices) != len(set(verified_indices)) or sorted(verified_indices) != list(indices):
        raise _reject(
            "verification_coverage_mismatch",
            "verified absolute frame ranges do not exactly match replacement frame indices",
        )
    if expected_replacement_sha256 is not None:
        if not isinstance(expected_replacement_sha256, Mapping):
            raise _reject("replacement_content_mismatch", "replacement frame digest checkpoint is malformed")
        checkpoint_indices: list[int] = []
        for frame_index, expected_digest in expected_replacement_sha256.items():
            if (
                isinstance(frame_index, bool)
                or not isinstance(frame_index, int)
                or frame_index < 0
                or not isinstance(expected_digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_digest)
            ):
                raise _reject("replacement_content_mismatch", "replacement frame digest checkpoint is malformed")
            checkpoint_indices.append(frame_index)
        if sorted(checkpoint_indices) != list(indices) or len(checkpoint_indices) != len(set(checkpoint_indices)):
            raise _reject(
                "replacement_content_mismatch",
                "replacement frame digest checkpoint does not exactly match verified frame coverage",
            )
        for frame_index, expected_digest in expected_replacement_sha256.items():
            try:
                actual_digest = replacements.frame_sha256(frame_index)
            except Exception as exc:
                raise _reject(
                    "replacement_content_mismatch",
                    f"replacement frame {frame_index} could not be validated against Stage 3",
                ) from exc
            if actual_digest != expected_digest:
                raise _reject(
                    "replacement_content_mismatch",
                    f"replacement frame {frame_index} changed after Stage 3 verification",
                )


def assemble_verified_output(
    source_path: str | Path,
    output_path: str | Path,
    replacements: ReplacementFrameStore,
    verification: VerificationResult | Sequence[VerificationResult],
    *,
    source_sha256: str,
    config: FrameMuxConfig,
    expected_replacement_sha256: Mapping[int, str] | None = None,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> FrameMuxResult:
    """Mux verified replacement frames into ``output_path``; refuse unless Stage 3 PASSed.

    The gate runs first and performs no I/O. Muxing uses the supplied config and writes
    to a private sibling output. On Windows, a read-only shared handle that denies
    writes/deletes is held from the initial hash through publication, and the source
    identity is rechecked after muxing before the staged result can be published.
    """
    require_verified_assembly(
        replacements,
        verification,
        source_sha256=source_sha256,
        expected_replacement_sha256=expected_replacement_sha256,
    )

    def is_cancelled() -> bool:
        return (cancel_event is not None and cancel_event.is_set()) or (
            cancel_check is not None and bool(cancel_check())
        )

    source_input = Path(source_path)
    if is_cancelled():
        return _cancelled_result(source_input, config)
    try:
        source = source_input.resolve(strict=True)
    except OSError as exc:
        raise _reject(
            "verification_source_unavailable",
            f"source file is unavailable for Stage 4 assembly ({type(exc).__name__})",
        ) from exc

    try:
        with _hold_source_stable(source):
            if _file_sha256(source, cancel_check=is_cancelled) != source_sha256:
                raise _reject("verification_source_mismatch", "source file changed after Stage 3 verification")

            def require_source_identity_at_publication() -> None:
                if _file_sha256(source, cancel_check=is_cancelled) != source_sha256:
                    raise _reject(
                        "verification_source_mismatch",
                        "source file changed during Stage 4 assembly",
                    )

            result = mux_video_with_replacements(
                # Use the resolved path that was identity-checked. Re-resolving
                # the user's original symlink here would allow a retarget race.
                source_path=source,
                output_path=output_path,
                replacements=replacements,
                config=config,
                cancel_event=cancel_event,
                cancel_check=cancel_check,
                progress_callback=progress_callback,
                pre_publish_check=require_source_identity_at_publication,
            )
    except FrameMuxCancelledError:
        return _cancelled_result(source, config)
    except OSError as exc:
        raise _reject(
            "verification_source_unavailable",
            f"source file could not be held stable for Stage 4 assembly ({type(exc).__name__})",
        ) from exc
    if isinstance(result, FrameMuxResult) and result.error_code == "verification_source_mismatch":
        raise _reject(
            "verification_source_mismatch",
            "source file changed during Stage 4 assembly",
        )
    if isinstance(result, FrameMuxResult) and result.error_code == "verification_source_unavailable":
        raise _reject(
            "verification_source_unavailable",
            "source identity could not be read during Stage 4 assembly",
        )
    return result
