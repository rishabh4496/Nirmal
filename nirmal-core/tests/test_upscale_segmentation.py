from __future__ import annotations

import pytest
from nirmal.upscale import (
    PartRecord,
    PartSpec,
    PartVerdict,
    SegmentationPolicy,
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
