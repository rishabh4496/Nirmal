"""Stage 4 assembly gate: frame-replacement muxing only after Stage 3 PASS.

``assemble_verified_output`` is the public entry point. It writes video only when the
caller supplies a real Stage 3 ``VerificationResult`` with status ``PASS`` and every
metric ``PASS``, and the replacement frames match that verification's frame count and
form one contiguous run. Anything else (missing, failed, borderline, unavailable, or a
mismatched frame set) raises ``VerifiedAssemblyRejectedError`` before any file is
opened, created, or published. Accepted calls return the real ``FrameMuxResult`` from
``mux_video_with_replacements``, with ``config`` and cancellation passed through
unchanged.

Limits of this gate:
- ``VerificationResult`` records no start frame, source identity, or source hash. The
  gate can check the frame count and that the replacements are one contiguous run, but
  it cannot prove which absolute frames were verified or that the verification was
  computed on ``source_path``. The caller must bind those.
- Only one contiguous replacement run is accepted. A multi-span file with clean gaps
  between restored spans is rejected until a multi-verification interface exists.
- Stage 3 thresholds are uncalibrated (``thresholds_calibrated`` is False on every
  result today). This gate does not require calibration; PASS means PASS under the
  current provisional thresholds.
- Muxing is frame-level: video is decoded and re-encoded, so ``video_reencoded`` is
  True and ``clean_passthrough_packet_copied`` is False. Audio and subtitle streams are
  stream-copied only when the target container supports them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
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
    """Raised before any I/O when Stage 3 verification does not authorize assembly."""

    code = "verification_gate_rejected"


def _reject(code: str, message: str) -> VerifiedAssemblyRejectedError:
    return VerifiedAssemblyRejectedError(message, code=code)


def _require_passed(verification: object) -> int:
    """Return the verified frame count, or raise unless the verification is a full PASS."""
    if verification is None:
        raise _reject("verification_missing", "no Stage 3 verification was supplied")
    if not isinstance(verification, VerificationResult):
        raise _reject(
            "verification_missing",
            f"Stage 3 verification must be a VerificationResult, got {type(verification).__name__}",
        )
    status = verification.status
    if status is VerificationStatus.UNAVAILABLE:
        raise _reject("verification_unavailable", "Stage 3 verification is unavailable; assembly is refused")
    if status is not VerificationStatus.PASS:
        value = getattr(status, "value", status)
        raise _reject(
            "verification_not_passed",
            f"Stage 3 verification status is {value!r}; only 'pass' may be assembled",
        )
    frame_count = verification.frame_count
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count <= 0:
        raise _reject("verification_missing", "Stage 3 verification must cover at least one frame")
    metrics = verification.metrics or {}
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
    return frame_count


def require_verified_assembly(replacements: ReplacementFrameStore, verification: VerificationResult | None) -> None:
    """Raise ``VerifiedAssemblyRejectedError`` unless ``verification`` authorizes ``replacements``.

    Performs no I/O. Accepts only a full PASS whose frame count equals the number of
    replacement frames, and only when those frames form one contiguous index run.
    """
    if not isinstance(replacements, ReplacementFrameStore):
        raise TypeError("replacements must be a ReplacementFrameStore")
    frame_count = _require_passed(verification)

    indices = replacements.frame_indices  # sorted and unique
    if not indices:
        raise _reject("verification_coverage_mismatch", "no replacement frames were supplied")
    if len(indices) != frame_count:
        raise _reject(
            "verification_coverage_mismatch",
            f"Stage 3 verified {frame_count} frame(s) but {len(indices)} replacement frame(s) were supplied",
        )
    if indices[-1] - indices[0] + 1 != len(indices):
        raise _reject(
            "verification_coverage_mismatch",
            "replacement frames are not one contiguous run, so one Stage 3 verification cannot cover them",
        )


def assemble_verified_output(
    source_path: str | Path,
    output_path: str | Path,
    replacements: ReplacementFrameStore,
    verification: VerificationResult,
    *,
    config: FrameMuxConfig,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> FrameMuxResult:
    """Mux verified replacement frames into ``output_path``; refuse unless Stage 3 PASSed.

    The gate runs first and performs no I/O. On success the call is delegated unchanged
    to ``mux_video_with_replacements``, so ``config`` (overwrite, expected clean ranges,
    audio/subtitle/metadata options) and cancellation behave exactly as documented there.
    """
    require_verified_assembly(replacements, verification)
    return mux_video_with_replacements(
        source_path=source_path,
        output_path=output_path,
        replacements=replacements,
        config=config,
        cancel_event=cancel_event,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
    )
