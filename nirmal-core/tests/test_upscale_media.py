from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import av
import numpy as np
import pytest
from av.video.reformatter import ColorPrimaries, ColorRange, Colorspace, ColorTrc
from nirmal.upscale import (
    HARD_CUT_MEAN_ABS_DIFF_THRESHOLD,
    PartSpec,
    SegmentationPolicy,
    classify_color,
    detect_hard_cuts,
    iter_windows,
    next_safe_boundary,
    plan_parts,
    probe_video,
    verify_part,
)


def _available_encoder() -> str:
    for encoder in ("libx264", "mpeg4"):
        if encoder in av.codecs_available:
            return encoder
    pytest.skip("no supported PyAV video encoder is available")


def _write_clip(
    path: Path,
    colors: Sequence[tuple[int, int, int]],
    *,
    color_tags: tuple[int, int, int, int] | None = (
        int(ColorPrimaries.BT709),
        int(ColorTrc.BT709),
        int(Colorspace.ITU709),
        int(ColorRange.MPEG),
    ),
    fps: int = 24,
) -> None:
    """Encode a real small test clip with PyAV's installed encoder."""
    encoder = _available_encoder()
    container = av.open(str(path), mode="w")
    stream = container.add_stream(encoder, rate=fps)
    codec = stream.codec_context
    codec.width = 16
    codec.height = 16
    codec.pix_fmt = "yuv420p"
    if encoder == "libx264":
        codec.options = {"preset": "ultrafast", "crf": "0"}
    if color_tags is not None:
        codec.color_primaries, codec.color_trc, codec.colorspace, codec.color_range = color_tags

    try:
        for index, color in enumerate(colors):
            pixels = np.empty((16, 16, 3), dtype=np.uint8)
            pixels[:] = color
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()


def _part_spec_from_real_clip(path: Path) -> PartSpec:
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        pts = [int(frame.pts) for frame in container.decode(stream) if frame.pts is not None]
        time_base = stream.time_base
        assert time_base is not None
        return PartSpec(
            start_frame=0,
            end_frame=len(pts) - 1,
            first_pts=pts[0],
            last_pts=pts[-1],
            time_base_num=time_base.numerator,
            time_base_den=time_base.denominator,
            context_before=0,
            context_after=0,
        )


def test_probe_and_classify_real_sdr_hdr_and_untagged_clips(tmp_path: Path) -> None:
    sdr_path = tmp_path / "sdr.mp4"
    hdr_path = tmp_path / "hdr.mp4"
    untagged_path = tmp_path / "untagged.mp4"
    colors = [(40, 80, 120)] * 5
    _write_clip(sdr_path, colors)
    _write_clip(
        hdr_path,
        colors,
        color_tags=(
            int(ColorPrimaries.BT2020),
            int(ColorTrc.SMPTE2084),
            int(Colorspace.BT2020),
            int(ColorRange.MPEG),
        ),
    )
    _write_clip(untagged_path, colors, color_tags=None)

    sdr = probe_video(str(sdr_path))
    assert (sdr.width, sdr.height, sdr.frame_count, sdr.pix_fmt, sdr.bit_depth) == (
        16,
        16,
        5,
        "yuv420p",
        8,
    )
    assert sdr.video_codec == "h264"
    assert classify_color(sdr).reason_code == "sdr_bt709"
    assert classify_color(probe_video(str(hdr_path))).reason_code == "hdr_transfer"
    assert classify_color(probe_video(str(untagged_path))).reason_code == "unknown_color_metadata"


def test_color_classifier_follows_rejection_precedence(tmp_path: Path) -> None:
    clip = tmp_path / "classifier-base.mp4"
    _write_clip(clip, [(40, 80, 120)] * 4)
    base = probe_video(str(clip))

    assert classify_color(replace(base, color_transfer="smpte2084", color_primaries=None)).reason_code == "hdr_transfer"
    assert classify_color(replace(base, color_primaries="bt2020", color_transfer=None)).reason_code == "wide_gamut"
    assert classify_color(replace(base, color_transfer="unspecified", bit_depth=10)).reason_code == "unknown_color_metadata"
    assert classify_color(replace(base, bit_depth=10, pix_fmt="yuv420p10le")).reason_code == "unsupported_bit_depth"
    assert classify_color(replace(base, pix_fmt="yuvj420p")).reason_code == "unsupported_pix_fmt"
    assert classify_color(replace(base, color_transfer="smpte170m")).reason_code == "unsupported_color_space"


def test_probe_rejects_missing_and_unreadable_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        probe_video(str(tmp_path / "missing.mp4"))
    unreadable = tmp_path / "not-video.mp4"
    unreadable.write_bytes(b"not a media container")
    with pytest.raises(ValueError, match="Could not read video container"):
        probe_video(str(unreadable))


def test_decode_windows_have_context_monotonic_pts_and_complete_count(tmp_path: Path) -> None:
    clip = tmp_path / "windows.mp4"
    _write_clip(clip, [(i * 20, 60, 120) for i in range(5)])

    windows = list(iter_windows(str(clip), window_size=2, context=1))

    assert [(window.start, window.end) for window, _, _ in windows] == [(0, 2), (2, 4), (4, 5)]
    assert [[identity.index for identity in identities] for _, identities, _ in windows] == [
        [0, 1, 2],
        [1, 2, 3, 4],
        [3, 4],
    ]
    core_pts = [
        identity.pts
        for window, identities, _ in windows
        for identity in identities
        if window.start <= identity.index < window.end
    ]
    assert all(left is not None and right is not None and left < right for left, right in pairwise(core_pts))
    assert [len(frames) for _, _, frames in windows] == [3, 4, 2]
    assert all(frame.dtype == np.uint8 and frame.shape == (16, 16, 3) for _, _, frames in windows for frame in frames)
    assert [window.context_before for window, _, _ in windows] == [0, 1, 1]
    assert [window.context_after for window, _, _ in windows] == [1, 1, 0]


def test_part_planner_covers_exact_timeline_and_auto_threshold() -> None:
    policy = SegmentationPolicy()
    parts = plan_parts(
        15000,
        24,
        1,
        1,
        24,
        policy=policy,
        window_size=24,
        context=2,
    )
    assert [(part.start_frame, part.end_frame) for part in parts] == [
        (0, 7199),
        (7200, 14399),
        (14400, 14999),
    ]
    assert parts[0].first_pts == 0 and parts[0].last_pts == 7199
    assert parts[1].context_start_frame == 7198
    assert parts[1].context_end_frame == 14402
    owned = [frame for part in parts for frame in range(part.start_frame, part.end_frame + 1)]
    assert owned == list(range(15000))

    exactly_five_minutes = plan_parts(
        7200,
        24,
        1,
        1,
        24,
        policy=policy,
        window_size=24,
        context=2,
    )
    assert len(exactly_five_minutes) == 1


def test_part_planner_can_snap_to_real_detected_cut() -> None:
    policy = SegmentationPolicy(hard_cut_snap_tolerance_seconds=2)
    parts = plan_parts(
        8000,
        24,
        1,
        1,
        24,
        policy=policy,
        window_size=24,
        context=2,
        cut_frames=(7190,),
    )
    assert parts[0].end_frame == 7189
    assert parts[1].start_frame == 7190


def test_part_planner_uses_supplied_nonzero_exact_pts() -> None:
    parts = plan_parts(
        4,
        24,
        1,
        1,
        1000,
        policy=SegmentationPolicy(enabled="false"),
        window_size=2,
        context=1,
        frame_pts=(10, 52, 93, 135),
    )
    assert len(parts) == 1
    assert (parts[0].first_pts, parts[0].last_pts) == (10, 135)


def test_auto_segmentation_uses_strict_300_second_threshold() -> None:
    exactly_300_seconds = plan_parts(
        300_000,
        1000,
        1,
        1,
        1000,
        policy=SegmentationPolicy(enabled="auto"),
        window_size=1000,
        context=0,
    )
    just_over_300_seconds = plan_parts(
        300_001,
        1000,
        1,
        1,
        1000,
        policy=SegmentationPolicy(enabled="auto"),
        window_size=1000,
        context=0,
    )

    assert 300_000 * 1 == 300 * 1000
    assert len(exactly_300_seconds) == 1
    assert 300_001 * 1 > 300 * 1000
    assert len(just_over_300_seconds) > 1
    assert just_over_300_seconds[0].start_frame == 0
    assert just_over_300_seconds[-1].end_frame == 300_000
    assert sum(part.frame_count for part in just_over_300_seconds) == 300_001


def test_frame_difference_detector_finds_real_two_scene_cut(tmp_path: Path) -> None:
    clip = tmp_path / "two-scenes.mp4"
    _write_clip(clip, [(0, 0, 0)] * 3 + [(255, 255, 255)] * 3)
    decoded = [
        frame
        for _, _, frame_window in iter_windows(str(clip), window_size=6, context=0)
        for frame in frame_window
    ]

    cuts = detect_hard_cuts(decoded)

    assert HARD_CUT_MEAN_ABS_DIFF_THRESHOLD == 0.35
    assert cuts == (3,)


def test_part_verification_fully_decodes_closed_pyav_clip(tmp_path: Path) -> None:
    clip = tmp_path / "verified-part.mp4"
    _write_clip(clip, [(25, 50, 75)] * 5)
    spec = _part_spec_from_real_clip(clip)

    verdict = verify_part(clip, spec)

    assert verdict.verified
    assert verdict.reason_code == "verified"
    assert verdict.frame_count == 5
    assert verdict.first_pts == spec.first_pts
    assert verdict.last_pts == spec.last_pts


def test_stop_boundary_is_after_current_window_and_capped_at_part_end() -> None:
    assert next_safe_boundary(2, 4) == 3
    assert next_safe_boundary(3, 4) == 4
    with pytest.raises(ValueError, match="current_window_index"):
        next_safe_boundary(4, 4)
