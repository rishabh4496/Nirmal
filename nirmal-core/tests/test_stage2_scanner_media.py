from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import av
import pytest

from nirmal.scanner import Box, Detection, group_positive_spans, probe_media


def _ffmpeg(*args: str) -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        pytest.skip("FFmpeg is required to generate real Stage 2 media fixtures")
    subprocess.run(
        [executable, "-hide_banner", "-loglevel", "error", "-y", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _video(path: Path, *, vfr: bool = False, mpegts: bool = False) -> None:
    common = [
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2.4",
    ]
    if mpegts:
        common += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.4"]
    if vfr:
        common += ["-vf", "select='not(eq(mod(n,12),5))'", "-fps_mode", "vfr"]
    if mpegts:
        common += [
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "2",
            "-c:a", "aac", "-b:a", "96k", "-shortest", "-f", "mpegts", str(path),
        ]
    else:
        common += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "2", str(path)]
    _ffmpeg(*common)


def test_grouping_bridges_exact_missing_frame_limit_and_partitions_source() -> None:
    box = Box(10, 10, 40, 40)
    bridged = group_positive_spans(
        (Detection(20, "mosaic_ltx", 0.9, box), Detection(39, "mosaic_ltx", 0.8, box)),
        frame_count=80,
        frame_width=128,
        frame_height=72,
        gap_bridge_frames=18,
        context_padding_frames=12,
    )
    mosaic = [span for span in bridged if span.kind == "mosaic_ltx"]
    assert [(span.start_frame, span.end_frame) for span in mosaic] == [(20, 39)]
    assert (mosaic[0].context_start_frame, mosaic[0].context_end_frame) == (8, 51)

    split = group_positive_spans(
        (Detection(20, "mosaic_ltx", 0.9, box), Detection(40, "mosaic_ltx", 0.8, box)),
        frame_count=80,
        frame_width=128,
        frame_height=72,
        gap_bridge_frames=18,
    )
    positives = [span for span in split if span.kind == "mosaic_ltx"]
    assert [(span.start_frame, span.end_frame) for span in positives] == [(20, 20), (40, 40)]
    ranges = sorted((span.start_frame, span.end_frame) for span in split)
    assert ranges[0][0] == 0 and ranges[-1][1] == 79
    assert all(left[1] + 1 == right[0] for left, right in zip(ranges, ranges[1:]))


def test_grouping_keeps_positive_spans_and_context_inside_hard_cut_shots() -> None:
    box = Box(4, 4, 20, 20)
    spans = group_positive_spans(
        (Detection(29, "mosaic_ltx", 0.8, box), Detection(31, "mosaic_ltx", 0.8, box)),
        frame_count=60,
        frame_width=128,
        frame_height=72,
        hard_cut_frames=(30,),
        gap_bridge_frames=18,
        context_padding_frames=12,
    )
    positives = [span for span in spans if span.kind == "mosaic_ltx"]
    assert [(span.start_frame, span.end_frame, span.shot_id) for span in positives] == [
        (29, 29, 0), (31, 31, 1)
    ]
    assert [(span.context_start_frame, span.context_end_frame) for span in positives] == [
        (17, 29), (30, 43)
    ]


@pytest.mark.parametrize("fixture_kind", ["mpegts", "vfr"])
def test_real_media_uses_pyav_fallback_and_preserves_decoded_frame_timestamps(
    tmp_path: Path, fixture_kind: str
) -> None:
    path = tmp_path / ("timestamp-case.ts" if fixture_kind == "mpegts" else "timestamp-case.mkv")
    _video(path, vfr=fixture_kind == "vfr", mpegts=fixture_kind == "mpegts")

    probe = probe_media(path)

    assert probe.timeline_source == "pyav"
    assert probe.frame_count > 0
    assert len(probe.frame_stamps) == probe.frame_count
    assert all(stamp.time_base is not None for stamp in probe.frame_stamps)
    with av.open(str(path)) as container:
        video_stream = next(stream for stream in container.streams if stream.type == "video")
        decoded = tuple(container.decode(video_stream))
    assert len(decoded) == probe.frame_count
    assert tuple(stamp.pts for stamp in probe.frame_stamps) == tuple(frame.pts for frame in decoded)
    if fixture_kind == "mpegts":
        assert "mpegts_container" in probe.fallback_reasons
    else:
        assert probe.variable_frame_rate
