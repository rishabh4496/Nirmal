"""Part planning, hard-cut snapping, verification, and safe Stop boundaries.

The frame-difference hard-cut detector uses a mean absolute RGB difference of
at least 0.35 on the normalized [0, 1] range. Requiring a large average change
keeps ordinary local motion from being treated as a cut; this is a deterministic
starting heuristic, not a content-quality claim.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import av
import numpy as np

from nirmal.upscale.probe import ProbeError, probe_video

HARD_CUT_MEAN_ABS_DIFF_THRESHOLD = 0.35


@dataclass(frozen=True)
class SegmentationPolicy:
    """Validated v2 segmentation settings."""

    enabled: str = "auto"
    target_part_duration_seconds: int = 300
    hard_cut_snap_tolerance_seconds: int = 30
    keep_parts: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, str):
            raise TypeError("enabled must be a string.")
        if self.enabled not in {"auto", "true", "false"}:
            raise ValueError("enabled must be 'auto', 'true', or 'false'.")
        if type(self.target_part_duration_seconds) is not int:
            raise TypeError("target_part_duration_seconds must be an integer.")
        if not 60 <= self.target_part_duration_seconds <= 1800:
            raise ValueError("target_part_duration_seconds must be between 60 and 1800.")
        if type(self.hard_cut_snap_tolerance_seconds) is not int:
            raise TypeError("hard_cut_snap_tolerance_seconds must be an integer.")
        if not 0 <= self.hard_cut_snap_tolerance_seconds <= 60:
            raise ValueError("hard_cut_snap_tolerance_seconds must be between 0 and 60.")
        if not isinstance(self.keep_parts, bool):
            raise TypeError("keep_parts must be a boolean.")


@dataclass(frozen=True)
class PartSpec:
    """A zero-based inclusive owned frame range and its exact source PTS bounds."""

    start_frame: int
    end_frame: int
    first_pts: int
    last_pts: int
    time_base_num: int
    time_base_den: int
    context_before: int
    context_after: int

    @property
    def frame_count(self) -> int:
        """Number of globally owned output frames in this part."""
        return self.end_frame - self.start_frame + 1

    @property
    def context_start_frame(self) -> int:
        """Inclusive global index of the first frame available as context."""
        return self.start_frame - self.context_before

    @property
    def context_end_frame(self) -> int:
        """Exclusive global index after the last core/context frame."""
        return self.end_frame + 1 + self.context_after


@dataclass(frozen=True)
class PartVerdict:
    """Result of fully decoding and checking one finalized part file."""

    verified: bool
    reason_code: str
    detail: str
    frame_count: int | None = None
    first_pts: int | None = None
    last_pts: int | None = None


@dataclass(frozen=True)
class PartRecord:
    """Manifest data consumed by contiguous partial-assembly verification."""

    spec: PartSpec
    state: str
    verdict: PartVerdict


@dataclass(frozen=True)
class PartialVerdict:
    """Result of checking verified part records and their frame-range continuity.

    This verdict is about part manifests only; it does not say an assembled
    output exists or can be opened.
    """

    verified: bool
    reason_code: str
    detail: str
    start_frame: int | None = None
    end_frame: int | None = None
    frame_count: int = 0


@dataclass(frozen=True)
class PrefixVerdict:
    """Longest verified ready-frame prefix, without asserting output assembly."""

    start_frame: int | None
    last_safe_frame: int | None
    frame_count: int
    part_count: int
    reason_code: str
    detail: str

    @property
    def is_empty(self) -> bool:
        """Whether frame zero is not covered by a verified ready part."""
        return self.frame_count == 0


class PartPlanningError(ValueError):
    """Raised when exact part PTS cannot be derived from the supplied timing."""


def snap_to_cut(target_frame: int, cut_frames: Sequence[int], tolerance_frames: int) -> int:
    """Snap a target to the nearest detected cut when it is within tolerance."""
    if target_frame < 0:
        raise ValueError("target_frame must be non-negative.")
    if tolerance_frames < 0:
        raise ValueError("tolerance_frames must be non-negative.")
    candidates = [
        int(cut)
        for cut in cut_frames
        if int(cut) >= 0 and abs(int(cut) - target_frame) <= tolerance_frames
    ]
    return min(candidates, key=lambda cut: (abs(cut - target_frame), cut)) if candidates else target_frame


def detect_hard_cuts(
    frames: Sequence[np.ndarray],
    *,
    threshold: float = HARD_CUT_MEAN_ABS_DIFF_THRESHOLD,
) -> tuple[int, ...]:
    """Return indices of new scenes from decoded RGB frame differences.

    Each input must be an HWC RGB array in the 8-bit range. A returned index is
    the first frame on the new side of a cut. Callers pass real decoded frames;
    no image or inference data is fabricated here.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    if len(frames) < 2:
        return ()

    cuts: list[int] = []
    previous = np.asarray(frames[0])
    if previous.ndim != 3 or previous.shape[-1] != 3:
        raise ValueError("Frames must be HWC RGB arrays.")
    for index, frame in enumerate(frames[1:], start=1):
        current = np.asarray(frame)
        if current.shape != previous.shape:
            raise ValueError("All frames must have the same RGB geometry.")
        difference = np.mean(
            np.abs(current.astype(np.float32) - previous.astype(np.float32)),
            dtype=np.float64,
        ) / 255.0
        if difference >= threshold:
            cuts.append(index)
        previous = current
    return tuple(cuts)


def plan_parts(
    frame_count: int,
    fps_num: int,
    fps_den: int,
    time_base_num: int,
    time_base_den: int,
    *,
    policy: SegmentationPolicy = SegmentationPolicy(),
    window_size: int,
    context: int,
    cut_frames: Sequence[int] = (),
    frame_pts: Sequence[int] | None = None,
    first_pts: int = 0,
) -> list[PartSpec]:
    """Plan contiguous part ranges with exact integer PTS and overlapping context.

    ``frame_pts`` may provide the real decoded source PTS sequence. Without it,
    the planner requires an integral frame-to-stream-tick interval and derives
    all timestamps from ``first_pts`` using integer arithmetic. In ``auto`` mode
    segmentation is enabled only when source duration is strictly greater than
    300 seconds. A part split may snap to the nearest detected hard cut within
    the policy tolerance; only each part's context bounds overlap.
    """
    if frame_count <= 0:
        raise PartPlanningError("frame_count must be positive.")
    if fps_num <= 0 or fps_den <= 0:
        raise PartPlanningError("fps numerator and denominator must be positive.")
    if time_base_num <= 0 or time_base_den <= 0:
        raise PartPlanningError("time base numerator and denominator must be positive.")
    if window_size <= 0:
        raise PartPlanningError("window_size must be positive.")
    if context < 0:
        raise PartPlanningError("context must be non-negative.")
    pts_values: Sequence[int] | None
    pts_step: int | None
    if frame_pts is not None:
        if len(frame_pts) != frame_count:
            raise PartPlanningError("frame_pts must contain one PTS per source frame.")
        if any(right <= left for left, right in pairwise(frame_pts)):
            raise PartPlanningError("frame_pts must be strictly increasing.")
        pts_values = frame_pts
        pts_step = None
    else:
        ticks_per_frame = Fraction(fps_den * time_base_den, fps_num * time_base_num)
        if ticks_per_frame.denominator != 1:
            raise PartPlanningError(
                "Exact frame PTS require frame_pts when the frame interval is fractional in the stream time base."
            )
        pts_step = ticks_per_frame.numerator
        pts_values = None

    def source_pts_at(index: int) -> int:
        if pts_values is not None:
            return int(pts_values[index])
        assert pts_step is not None
        return first_pts + index * pts_step

    source_is_longer_than_auto_threshold = frame_count * fps_den > 300 * fps_num
    segmentation_enabled = policy.enabled == "true" or (
        policy.enabled == "auto" and source_is_longer_than_auto_threshold
    )
    target_is_reached = frame_count * fps_den > policy.target_part_duration_seconds * fps_num
    if policy.enabled == "false" or not segmentation_enabled or not target_is_reached:
        boundaries = [0, frame_count]
    else:
        target_frames = max(
            1,
            (policy.target_part_duration_seconds * fps_num) // fps_den,
        )
        tolerance_frames = (
            policy.hard_cut_snap_tolerance_seconds * fps_num
        ) // fps_den
        boundaries = [0]
        start = 0
        while start + target_frames < frame_count:
            target = start + target_frames
            boundary = snap_to_cut(target, cut_frames, tolerance_frames)
            if boundary <= start or boundary >= frame_count:
                boundary = target
            boundaries.append(boundary)
            start = boundary
        boundaries.append(frame_count)

    return [
        PartSpec(
            start_frame=start,
            end_frame=end_exclusive - 1,
            first_pts=source_pts_at(start),
            last_pts=source_pts_at(end_exclusive - 1),
            time_base_num=time_base_num,
            time_base_den=time_base_den,
            context_before=min(context, start),
            context_after=min(context, frame_count - end_exclusive),
        )
        for start, end_exclusive in pairwise(boundaries)
    ]


def verify_part(path: str | Path, spec: PartSpec) -> PartVerdict:
    """Probe and fully decode a finalized part, then verify count/PTS/duration."""
    source = str(path)
    try:
        probe = probe_video(source)
        with av.open(source, mode="r") as container:
            streams = container.streams.video
            if not streams:
                return PartVerdict(False, "no_video", "Part has no video stream.")
            stream = streams[0]
            stream_time_base = stream.time_base
            if stream_time_base is None:
                return PartVerdict(False, "missing_time_base", "Part video stream has no time base.")
            if (
                stream_time_base.numerator != spec.time_base_num
                or stream_time_base.denominator != spec.time_base_den
            ):
                return PartVerdict(
                    False,
                    "time_base_mismatch",
                    "Part stream time base does not match the planned source time base.",
                )

            count = 0
            first_pts: int | None = None
            last_pts: int | None = None
            previous_pts: int | None = None
            for frame in container.decode(stream):
                if frame.pts is None:
                    return PartVerdict(
                        False,
                        "missing_pts",
                        f"Decoded frame {count} has no PTS.",
                        frame_count=count,
                        first_pts=first_pts,
                        last_pts=last_pts,
                    )
                pts = int(frame.pts)
                if previous_pts is not None and pts <= previous_pts:
                    return PartVerdict(
                        False,
                        "non_monotonic_pts",
                        f"Decoded PTS is not strictly increasing at frame {count}.",
                        frame_count=count + 1,
                        first_pts=first_pts,
                        last_pts=pts,
                    )
                if first_pts is None:
                    first_pts = pts
                last_pts = pts
                previous_pts = pts
                count += 1

        expected_count = spec.frame_count
        if count != expected_count:
            return PartVerdict(
                False,
                "frame_count_mismatch",
                f"Decoded {count} frames; the part owns {expected_count}.",
                frame_count=count,
                first_pts=first_pts,
                last_pts=last_pts,
            )
        if first_pts != spec.first_pts or last_pts != spec.last_pts:
            return PartVerdict(
                False,
                "pts_mismatch",
                f"Decoded PTS range {first_pts}..{last_pts}; expected {spec.first_pts}..{spec.last_pts}.",
                frame_count=count,
                first_pts=first_pts,
                last_pts=last_pts,
            )
        if probe.fps_num <= 0 or probe.fps_den <= 0:
            return PartVerdict(
                False,
                "unknown_frame_rate",
                "Part duration cannot be checked without a valid frame rate.",
                frame_count=count,
                first_pts=first_pts,
                last_pts=last_pts,
            )

        expected_duration = Fraction(count * probe.fps_den, probe.fps_num)
        if probe.duration_seconds is not None:
            actual_duration = Fraction(str(probe.duration_seconds))
        else:
            assert first_pts is not None and last_pts is not None
            frame_duration = Fraction(probe.fps_den, probe.fps_num)
            actual_duration = (
                Fraction(last_pts - first_pts, 1)
                * Fraction(spec.time_base_num, spec.time_base_den)
                + frame_duration
            )
        one_frame = Fraction(probe.fps_den, probe.fps_num)
        if abs(actual_duration - expected_duration) > one_frame:
            return PartVerdict(
                False,
                "duration_mismatch",
                "Decoded part duration differs from its owned frame duration by more than one frame.",
                frame_count=count,
                first_pts=first_pts,
                last_pts=last_pts,
            )

        return PartVerdict(
            True,
            "verified",
            "The closed part decoded fully with the planned count, PTS bounds, and duration.",
            frame_count=count,
            first_pts=first_pts,
            last_pts=last_pts,
        )
    except (OSError, ProbeError, av.error.FFmpegError, ValueError) as exc:
        return PartVerdict(False, "decode_failed", f"Could not fully verify part: {exc}")


def verify_partial(parts: Sequence[PartRecord]) -> PartialVerdict:
    """Check ready-part records for verification and contiguous frame ranges.

    This does not inspect or certify an assembled output file; that belongs to
    the coordinator's output verification after assembly.
    """
    if not parts:
        return PartialVerdict(False, "no_ready_parts", "No finalized parts are available.")
    allowed_states = {"ready", "partial_ready"}
    for index, part in enumerate(parts):
        if part.state not in allowed_states:
            return PartialVerdict(
                False,
                "part_not_ready",
                f"Part {index} is in state {part.state!r}, not ready.",
            )
        if not part.verdict.verified:
            return PartialVerdict(
                False,
                "part_unverified",
                f"Part {index} failed verification: {part.verdict.reason_code}.",
            )
        if (
            part.verdict.frame_count is not None
            and part.verdict.frame_count != part.spec.frame_count
        ):
            return PartialVerdict(
                False,
                "part_unverified",
                f"Part {index} verification count does not match its owned range.",
            )
        if part.verdict.first_pts is not None and part.verdict.first_pts != part.spec.first_pts:
            return PartialVerdict(
                False,
                "part_unverified",
                f"Part {index} verification first PTS does not match its manifest.",
            )
        if part.verdict.last_pts is not None and part.verdict.last_pts != part.spec.last_pts:
            return PartialVerdict(
                False,
                "part_unverified",
                f"Part {index} verification last PTS does not match its manifest.",
            )
        if index and parts[index - 1].spec.end_frame + 1 != part.spec.start_frame:
            return PartialVerdict(
                False,
                "part_range_gap",
                f"Part {index} does not begin after the previous part's inclusive end.",
            )
    start_frame = parts[0].spec.start_frame
    end_frame = parts[-1].spec.end_frame
    return PartialVerdict(
        True,
        "verified",
        "All supplied ready parts passed media verification and form one contiguous range.",
        start_frame=start_frame,
        end_frame=end_frame,
        frame_count=end_frame - start_frame + 1,
    )


def longest_contiguous_prefix(parts: Sequence[PartRecord]) -> PrefixVerdict:
    """Return the longest verified ready range beginning at global frame zero.

    Only ``ready`` and ``partial_ready`` records with successful per-part
    verification extend the prefix. The result identifies safe frame bounds; it
    makes no claim about an assembled or playable file.
    """
    ordered_parts = sorted(parts, key=lambda part: part.spec.start_frame)
    expected_start = 0
    included_parts = 0
    for part in ordered_parts:
        if part.spec.start_frame != expected_start:
            break
        if part.state not in {"ready", "partial_ready"} or not part.verdict.verified:
            break
        if (
            part.spec.end_frame < part.spec.start_frame
            or (
                part.verdict.frame_count is not None
                and part.verdict.frame_count != part.spec.frame_count
            )
            or (part.verdict.first_pts is not None and part.verdict.first_pts != part.spec.first_pts)
            or (part.verdict.last_pts is not None and part.verdict.last_pts != part.spec.last_pts)
        ):
            break
        expected_start = part.spec.end_frame + 1
        included_parts += 1

    if included_parts == 0:
        return PrefixVerdict(
            start_frame=None,
            last_safe_frame=None,
            frame_count=0,
            part_count=0,
            reason_code="empty_prefix",
            detail="No verified ready part covers global frame zero.",
        )
    last_safe_frame = expected_start - 1
    return PrefixVerdict(
        start_frame=0,
        last_safe_frame=last_safe_frame,
        frame_count=last_safe_frame + 1,
        part_count=included_parts,
        reason_code="contiguous_prefix",
        detail="Verified ready parts cover a contiguous frame prefix beginning at zero.",
    )


def next_safe_boundary(current_window_index: int, windows_per_part: int) -> int:
    """Return the boundary after the current window, capped at this part's end.

    The returned integer is a window boundary index, not a frame index. A Stop
    or pause requested during a window is therefore honoured only after that
    window has completed; it never interrupts an active engine window.
    """
    if windows_per_part <= 0:
        raise ValueError("windows_per_part must be positive.")
    if not 0 <= current_window_index < windows_per_part:
        raise ValueError("current_window_index must identify a window in this part.")
    return min(current_window_index + 1, windows_per_part)
