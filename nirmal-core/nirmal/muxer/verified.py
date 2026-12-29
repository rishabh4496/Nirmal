"""Stage 4 assembly gate: frame-replacement muxing only after Stage 3 PASS.

``assemble_verified_output`` is the public entry point. It accepts one or more real
Stage 3 ``VerificationResult`` values only when every result and metric passed, each
result names the same source SHA-256, and the exact union of verified absolute frame
ranges matches the replacement store. Rejected verification calls fail before opening
the source or creating an output. Accepted calls verify the source hash before muxing
and again immediately before atomic publication.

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
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from nirmal.verifier import CheckStatus, VerificationResult, VerificationStatus

from .frame_mux import (
    FrameMuxConfig,
    FrameMuxContractError,
    FrameMuxResult,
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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    to a private sibling output. The source identity is rechecked after the muxer has
    consumed it; only then is the staged result atomically published to ``output_path``.
    """
    require_verified_assembly(
        replacements,
        verification,
        source_sha256=source_sha256,
        expected_replacement_sha256=expected_replacement_sha256,
    )
    source = Path(source_path).resolve(strict=True)
    if _file_sha256(source) != source_sha256:
        raise _reject("verification_source_mismatch", "source file changed after Stage 3 verification")

    def require_source_identity_at_publication() -> None:
        if _file_sha256(source) != source_sha256:
            raise _reject(
                "verification_source_mismatch",
                "source file changed during Stage 4 assembly",
            )

    result = mux_video_with_replacements(
        source_path=source_path,
        output_path=output_path,
        replacements=replacements,
        config=config,
        cancel_event=cancel_event,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
        pre_publish_check=require_source_identity_at_publication,
    )
    if isinstance(result, FrameMuxResult) and result.error_code == "verification_source_mismatch":
        raise _reject(
            "verification_source_mismatch",
            "source file changed during Stage 4 assembly",
        )
    return result
