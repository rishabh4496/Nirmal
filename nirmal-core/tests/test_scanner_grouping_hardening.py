from __future__ import annotations

from fractions import Fraction
import shutil
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import av
import numpy as np
import pytest

from nirmal.scanner.grouping import group_positive_spans
from nirmal.scanner.probe import _frame_stamps, _timeline_flags, probe_media
from nirmal.scanner.scan import iter_pyav_rgb_frames
from nirmal.scanner.types import Box, Detection


def _positive(spans):
    return tuple(span for span in spans if span.kind == "mosaic_ltx")


@pytest.mark.parametrize("frame_index", [True, 1.5])
def test_detection_rejects_frame_indices_that_cannot_address_decoded_frames(frame_index) -> None:
    with pytest.raises(ValueError, match="frame_index must be a non-negative integer"):
        Detection(frame_index, "mosaic_ltx", 0.9, Box(2, 3, 12, 13))  # type: ignore[arg-type]


def test_cut_boundaries_are_barriers_and_padding_clamps_at_zero_and_source_end() -> None:
    box = Box(4, 4, 20, 20)
    spans = group_positive_spans(
        (
            Detection(0, "mosaic_ltx", 0.8, box),
            Detection(18, "mosaic_ltx", 0.7, box),
            Detection(20, "mosaic_ltx", 0.9, box),
            Detection(39, "mosaic_ltx", 0.8, box),
            Detection(49, "mosaic_ltx", 0.95, box),
        ),
        frame_count=50,
        frame_width=128,
        frame_height=72,
        gap_bridge_frames=18,
        context_padding_frames=12,
        hard_cut_frames=(20, 49),
    )

    assert [
        (span.start_frame, span.end_frame, span.shot_id, span.context_start_frame, span.context_end_frame)
        for span in _positive(spans)
    ] == [
        (0, 18, 0, 0, 19),
        (20, 39, 1, 20, 48),
        (49, 49, 2, 49, 49),
    ]


def test_gap_one_frame_over_bridge_limit_splits_the_positive_span() -> None:
    spans = group_positive_spans(
        (
            Detection(2, "mosaic_ltx", 0.9, Box(2, 2, 12, 12)),
            Detection(22, "mosaic_ltx", 0.8, Box(2, 2, 12, 12)),
        ),
        frame_count=30,
        frame_width=64,
        frame_height=64,
        gap_bridge_frames=18,
        context_padding_frames=3,
    )

    assert [(span.start_frame, span.end_frame) for span in _positive(spans)] == [(2, 2), (22, 22)]
    assert [(span.context_start_frame, span.context_end_frame) for span in _positive(spans)] == [
        (0, 5),
        (19, 25),
    ]


def test_duplicate_boxes_do_not_change_confidence_or_smoothed_mask_rois() -> None:
    box_a = Box(8, 8, 24, 24)
    box_b = Box(10, 8, 26, 24)
    baseline = (
        Detection(4, "mosaic_ltx", 0.8, box_a),
        Detection(6, "mosaic_ltx", 0.6, box_b),
    )
    with_duplicates_and_reordered_input = (
        Detection(6, "mosaic_ltx", 0.2, box_b),
        Detection(4, "mosaic_ltx", 0.4, box_a),
        Detection(6, "mosaic_ltx", 0.6, box_b),
        Detection(4, "mosaic_ltx", 0.8, box_a),
    )

    expected = _positive(group_positive_spans(
        baseline,
        frame_count=12,
        frame_width=64,
        frame_height=64,
        gap_bridge_frames=2,
        context_padding_frames=2,
    ))
    actual = _positive(group_positive_spans(
        with_duplicates_and_reordered_input,
        frame_count=12,
        frame_width=64,
        frame_height=64,
        gap_bridge_frames=2,
        context_padding_frames=2,
    ))

    assert actual == expected
    assert actual[0].confidence == pytest.approx(0.7)
    assert tuple(frame for frame, _ in actual[0].rois) == (4, 5, 6)


def test_vfr_frame_stamps_map_irregular_pts_to_contiguous_decoded_indices() -> None:
    stamps = _frame_stamps(
        [
            {"stream_index": 3, "media_type": "video", "best_effort_timestamp": "900", "pkt_duration": "40"},
            {"stream_index": 3, "media_type": "video", "best_effort_timestamp": "940", "pkt_duration": "40"},
            {"stream_index": 3, "media_type": "video", "best_effort_timestamp": "1020", "pkt_duration": "40"},
        ],
        stream_index=3,
        time_base=Fraction(1, 1000),
    )

    assert tuple(stamp.frame_index for stamp in stamps) == (0, 1, 2)
    assert tuple(stamp.display_time for stamp in stamps) == (
        Fraction(9, 10),
        Fraction(47, 50),
        Fraction(51, 50),
    )
    variable, discontinuity, missing = _timeline_flags(stamps, Fraction(25, 1))
    assert variable is True
    assert discontinuity is False
    assert missing is False


def test_vfr_decoder_indices_stay_aligned_with_probe_presentation_timestamps(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to generate the VFR scanner fixture")
    path = tmp_path / "scanner-vfr.mkv"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=2.4",
            "-vf", "select='not(eq(mod(n,12),5))'", "-fps_mode", "vfr",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "2",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )

    probe = probe_media(path)
    scanned = tuple(iter_pyav_rgb_frames(path, probe.video_stream_index))
    with av.open(str(path)) as container:
        stream = next(item for item in container.streams if item.index == probe.video_stream_index)
        decoded = tuple(container.decode(streams=stream.index))

    assert probe.variable_frame_rate is True
    assert tuple(index for index, _ in scanned) == tuple(range(probe.frame_count))
    assert len(scanned) == len(decoded) == len(probe.frame_stamps)
    assert tuple(stamp.frame_index for stamp in probe.frame_stamps) == tuple(range(len(decoded)))
    assert tuple(stamp.pts for stamp in probe.frame_stamps) == tuple(frame.pts for frame in decoded)
    assert all(
        np.array_equal(rgb, frame.to_ndarray(format="rgb24"))
        for (_, rgb), frame in zip(scanned, decoded)
    )


def test_turbo_scanner_requests_cuda_decode_without_software_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "strict-cuda-input.mkv"
    source.write_bytes(b"fake input, opened by the fake PyAV module")
    observed: dict[str, object] = {}

    class Frame:
        def to_ndarray(self, *, format: str) -> np.ndarray:
            assert format == "rgb24"
            return np.full((3, 4, 3), 127, dtype=np.uint8)

    class Container:
        streams = [SimpleNamespace(index=2, type="video")]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, *, streams: int):
            assert streams == 2
            return iter((Frame(),))

    def hwaccel(**kwargs):
        observed["hwaccel"] = kwargs
        return object()

    def open_container(path, *, mode, hwaccel):
        observed["path"] = str(path)
        observed["mode"] = mode
        observed["hwaccel_instance"] = hwaccel
        return Container()

    fake_av = SimpleNamespace(
        codec=SimpleNamespace(hwaccel=SimpleNamespace(HWAccel=hwaccel)),
        open=open_container,
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)

    frames = tuple(
        iter_pyav_rgb_frames(source, 2, require_cuda_decode=True)
    )

    assert len(frames) == 1 and frames[0][0] == 0
    assert observed["hwaccel"] == {
        "device_type": "cuda",
        "allow_software_fallback": False,
    }
    assert observed["mode"] == "r"
