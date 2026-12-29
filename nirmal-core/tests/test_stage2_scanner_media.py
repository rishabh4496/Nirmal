from __future__ import annotations

import itertools
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from nirmal.scanner import (
    Box,
    Detection,
    DetectorArtifact,
    RfdetrDetector,
    assess_prior_demosaic,
    group_positive_spans,
    probe_media,
    scan_video,
)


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
    assert all(left[1] + 1 == right[0] for left, right in itertools.pairwise(ranges))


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


@pytest.mark.parametrize(
    ("rate", "expected_deltas"),
    [
        ("30", {33, 34}),
        ("30000/1001", {33, 34}),
        ("24", {41, 42}),
    ],
)
def test_real_cfr_ffv1_mkv_with_quantized_timestamps_is_not_flagged_vfr(
    tmp_path: Path, rate: str, expected_deltas: set[int]
) -> None:
    path = tmp_path / f"cfr-ffv1-{rate.replace('/', '_')}.mkv"
    _ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate={rate}",
        "-frames:v", "30", "-c:v", "ffv1", "-an", str(path),
    )

    probe = probe_media(path)
    video = probe.streams[probe.video_stream_index]
    pts = [stamp.pts for stamp in probe.frame_stamps]
    assert all(value is not None for value in pts)
    deltas = {pts[i + 1] - pts[i] for i in range(len(pts) - 1)}  # type: ignore[operator]

    assert video.time_base == Fraction(1, 1000)
    assert video.average_frame_rate == Fraction(rate)
    assert video.nominal_frame_rate == Fraction(rate)
    assert probe.frame_count == 30
    assert deltas == expected_deltas
    assert not probe.variable_frame_rate
    assert not probe.timestamp_discontinuity
    assert probe.timeline_source == "ffprobe"
    assert probe.fallback_reasons == ()


@pytest.mark.parametrize(
    ("rate", "frame_count", "shift_ms", "expected_deltas", "expect_discontinuity"),
    [
        ("30", 30, "if(eq(N\\,10)\\,2\\,0)", {32, 33, 34, 35}, False),
        ("25", 25, "if(eq(N\\,10)\\,1\\,0)", {39, 40, 41}, False),
        ("30", 30, "if(gte(N\\,15)\\,500\\,0)", {33, 34, 533}, True),
    ],
)
def test_real_irregular_ffv1_mkv_timestamps_remain_flagged(
    tmp_path: Path,
    rate: str,
    frame_count: int,
    shift_ms: str,
    expected_deltas: set[int],
    expect_discontinuity: bool,
) -> None:
    path = tmp_path / f"irregular-ffv1-{rate}-{frame_count}.mkv"
    _ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate={rate}",
        "-vf", f"settb=1/1000,setpts=PTS+{shift_ms}",
        "-fps_mode", "passthrough",
        "-enc_time_base:v", "1/1000",
        "-frames:v", str(frame_count), "-c:v", "ffv1", "-an", str(path),
    )

    probe = probe_media(path)
    video = probe.streams[probe.video_stream_index]
    pts = [stamp.pts for stamp in probe.frame_stamps]
    assert all(value is not None for value in pts)
    deltas = {pts[i + 1] - pts[i] for i in range(len(pts) - 1)}  # type: ignore[operator]

    assert video.time_base == Fraction(1, 1000)
    assert video.average_frame_rate == Fraction(rate)
    assert video.nominal_frame_rate == Fraction(rate)
    assert probe.frame_count == frame_count
    assert deltas == expected_deltas
    assert probe.timeline_source == "pyav"
    assert probe.variable_frame_rate
    assert probe.timestamp_discontinuity is expect_discontinuity
    if expect_discontinuity:
        assert "timestamp_discontinuity" in probe.fallback_reasons


def test_real_uniform_off_rate_mkv_cadence_cumulative_drift_remains_vfr(tmp_path: Path) -> None:
    path = tmp_path / "uniform-34ms-at-30fps.mkv"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30",
        "-vf", "settb=1/1000,setpts=N*34",
        "-fps_mode", "passthrough", "-enc_time_base:v", "1/1000",
        "-frames:v", "300", "-c:v", "ffv1", "-an", str(path),
    )

    probe = probe_media(path)
    pts = [stamp.pts for stamp in probe.frame_stamps]
    assert len(pts) == 300
    assert all(value is not None for value in pts)
    assert probe.variable_frame_rate
    assert probe.timeline_source == "pyav"


def _blurred_target_scene() -> tuple[np.ndarray, np.ndarray, Box]:
    random = np.random.default_rng(44)
    sharp = random.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    blurred = sharp.copy()
    patch = blurred[80:176, 80:176].astype(np.float32)
    for _ in range(8):
        padded = np.pad(patch, ((1, 1), (1, 1), (0, 0)), mode="edge")
        patch = (
            padded[1:-1, 1:-1]
            + padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        ) / 5.0
    blurred[80:176, 80:176] = np.clip(patch, 0, 255).astype(np.uint8)
    return sharp, blurred, Box(80, 80, 176, 176)


def test_frequency_collapse_only_flags_a_target_with_sharp_surroundings() -> None:
    sharp, blurred, box = _blurred_target_scene()

    assert assess_prior_demosaic(blurred, box) is not None
    assert assess_prior_demosaic(sharp, box) is None
    assert assess_prior_demosaic(np.full_like(blurred, 128), box) is None


def test_rf_detr_target_localizer_uses_frequency_gate_for_prior_demosaic() -> None:
    _, blurred, box = _blurred_target_scene()

    class Model:
        def predict(self, image, *, threshold, include_source_image):
            return type("Prediction", (), {
                "xyxy": [[box.x0, box.y0, box.x1, box.y1]],
                "confidence": [0.98],
                "class_id": [1],
            })()

    artifact = DetectorArtifact(
        weights_path="weights.safetensors",
        metadata_path="detector.json",
        weights_sha256="0" * 64,
        metadata_sha256="1" * 64,
        class_names=("mosaic", "genital", "face_mosaic"),
        resolution=384,
        trained_with_rfdetr="1.9.4",
        license_id="gpl-3.0-only",
    )
    detector = RfdetrDetector(artifact, Model())

    detections = detector.detect(7, blurred)

    assert len(detections) == 1
    assert detections[0].kind == "prior_demosaic_rescue"
    assert detections[0].frame_index == 7


def test_default_scan_checks_every_frame_and_reports_durable_progress(tmp_path: Path) -> None:
    path = tmp_path / "sampled-event.mkv"
    _video(path)

    class Detector:
        artifact = None

        def __init__(self) -> None:
            self.seen: list[int] = []

        def detect(self, frame_index, image, *, threshold, prior_demosaic_sensitivity):
            self.seen.append(frame_index)
            if frame_index == 2:
                return (Detection(frame_index, "mosaic_ltx", 0.95, Box(16, 12, 52, 48)),)
            return ()

    detector = Detector()
    progress: list[dict[str, object]] = []
    result = scan_video(
        path,
        job_id="1c6460b0-4da1-49c6-8f4b-64ec84286b60",
        detector=detector,  # type: ignore[arg-type]
        journal_path=tmp_path / "scan.sqlite3",
        progress_callback=progress.append,
        checkpoint_interval_frames=8,
    )

    assert detector.seen == list(range(result.probe.frame_count))
    assert any(span.kind == "mosaic_ltx" and span.start_frame == 2 for span in result.manifest.spans)
    assert any(item.get("phase") == "coarse" for item in progress)
    assert progress[-1]["phase"] == "complete"
    assert progress[-1]["progress_percent"] == 100.0
    assert progress[-1]["elapsed_seconds"] >= 0.0
    assert progress[-1]["phase_eta_seconds"] == 0.0
    assert "samples_per_second" in progress[-1]
