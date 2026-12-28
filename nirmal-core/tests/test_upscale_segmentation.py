from __future__ import annotations

import pytest
from nirmal.upscale import (
    PartRecord,
    PartSpec,
    PartVerdict,
    PrefixVerdict,
    SegmentationPolicy,
    longest_contiguous_prefix,
    snap_to_cut,
    verify_partial,
)


def _spec(start: int, end: int) -> PartSpec:
    return PartSpec(
        start_frame=start,
        end_frame=end,
        first_pts=start * 512,
        last_pts=end * 512,
        time_base_num=1,
        time_base_den=12288,
        context_before=min(2, start),
        context_after=2,
    )


def test_segmentation_policy_enforces_v2_ranges_and_defaults() -> None:
    assert SegmentationPolicy() == SegmentationPolicy("auto", 300, 30, True)
    with pytest.raises(ValueError, match="enabled"):
        SegmentationPolicy(enabled="yes")
    with pytest.raises(ValueError, match="target_part_duration_seconds"):
        SegmentationPolicy(target_part_duration_seconds=59)
    with pytest.raises(ValueError, match="hard_cut_snap_tolerance_seconds"):
        SegmentationPolicy(hard_cut_snap_tolerance_seconds=61)
    with pytest.raises(TypeError, match="keep_parts"):
        SegmentationPolicy(keep_parts=1)  # type: ignore[arg-type]


def test_snap_to_cut_uses_nearest_within_tolerance() -> None:
    assert snap_to_cut(100, [96, 103], 5) == 103
    assert snap_to_cut(100, [90], 5) == 100
    assert snap_to_cut(100, [], 5) == 100


def test_partial_verification_requires_verified_contiguous_ready_parts() -> None:
    verified = PartVerdict(True, "verified", "fully decoded", frame_count=5)
    records = [
        PartRecord(_spec(0, 4), "ready", verified),
        PartRecord(_spec(5, 9), "partial_ready", verified),
    ]
    result = verify_partial(records)
    assert result.verified
    assert (result.start_frame, result.end_frame, result.frame_count) == (0, 9, 10)

    four_frames_verified = PartVerdict(True, "verified", "fully decoded", frame_count=4)
    gap = verify_partial([records[0], PartRecord(_spec(6, 9), "ready", four_frames_verified)])
    assert not gap.verified
    assert gap.reason_code == "part_range_gap"

    unverified = verify_partial(
        [PartRecord(_spec(0, 4), "ready", PartVerdict(False, "pts_mismatch", "bad pts"))]
    )
    assert not unverified.verified
    assert unverified.reason_code == "part_unverified"


def test_longest_contiguous_prefix_stops_at_gap_before_partial_part() -> None:
    first = _spec(0, 4)
    after_gap = _spec(7, 10)
    records = [
        PartRecord(
            first,
            "ready",
            PartVerdict(True, "verified", "fully decoded", first.frame_count, first.first_pts, first.last_pts),
        ),
        PartRecord(
            after_gap,
            "partial_ready",
            PartVerdict(
                True,
                "verified",
                "fully decoded",
                after_gap.frame_count,
                after_gap.first_pts,
                after_gap.last_pts,
            ),
        ),
    ]

    prefix = longest_contiguous_prefix(records)

    assert prefix.start_frame == 0
    assert prefix.last_safe_frame == 4
    assert prefix.frame_count == 5
    assert prefix.part_count == 1
    assert prefix.reason_code == "contiguous_prefix"


def test_longest_contiguous_prefix_is_empty_when_frame_zero_is_missing() -> None:
    spec = _spec(1, 4)
    record = PartRecord(
        spec,
        "ready",
        PartVerdict(True, "verified", "fully decoded", spec.frame_count, spec.first_pts, spec.last_pts),
    )

    prefix = longest_contiguous_prefix([record])

    assert prefix == PrefixVerdict(
        start_frame=None,
        last_safe_frame=None,
        frame_count=0,
        part_count=0,
        reason_code="empty_prefix",
        detail="No verified ready part covers global frame zero.",
    )


def test_longest_contiguous_prefix_returns_full_range() -> None:
    first = _spec(0, 4)
    second = _spec(5, 9)
    records = [
        PartRecord(
            first,
            "ready",
            PartVerdict(True, "verified", "fully decoded", first.frame_count, first.first_pts, first.last_pts),
        ),
        PartRecord(
            second,
            "partial_ready",
            PartVerdict(True, "verified", "fully decoded", second.frame_count, second.first_pts, second.last_pts),
        ),
    ]

    prefix = longest_contiguous_prefix(records)

    assert prefix.start_frame == 0
    assert prefix.last_safe_frame == 9
    assert prefix.frame_count == 10
    assert prefix.part_count == 2
    assert not prefix.is_empty
