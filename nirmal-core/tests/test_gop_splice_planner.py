from __future__ import annotations

import hashlib
import pickle
import shutil
import subprocess
from pathlib import Path

import pytest

from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxResult, FrameMuxStatus
from nirmal.muxer.smart_splice import (
    GopSpan,
    SmartSplicePlan,
    SmartSpliceSegment,
    classify_random_access_packet,
    inspect_video_gops,
    normalize_packet_payload_sha256,
    plan_gop_splice,
)


def _ffmpeg(*args: str) -> None:
    executable = shutil.which("ffmpeg")
    assert executable is not None, "FFmpeg is required for the real GOP planner fixtures"
    result = subprocess.run(
        [executable, "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr


def _closed_h264(path: Path, *, frames: int = 40, fps: int = 8, gop: int = 4) -> None:
    _ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate={fps}:duration={frames / fps}",
        "-frames:v", str(frames), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "2",
        "-x264-params", "open-gop=0", "-video_track_timescale", "90000", str(path),
    )


def _length_prefixed(*nal_units: bytes) -> bytes:
    return b"".join(len(unit).to_bytes(4, "big") + unit for unit in nal_units)


@pytest.fixture(scope="module")
def closed_h264(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("gop-h264") / "closed.mp4"
    _closed_h264(path)
    return path


def test_u01_dirty_frame_expands_to_its_closed_gop(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [10], target_codec="libx264")
    assert plan.dirty_gop_ranges == ((8, 11),)
    assert plan.reencoded_gop_count == 1


def test_u02_disjoint_dirty_gops_have_four_seams(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [8, 28], target_codec="h264")
    assert plan.dirty_gop_ranges == ((8, 11), (28, 31))
    assert plan.seam_count == 4


def test_u03_dirty_frame_zero_touches_first_gop(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [0], target_codec="h264")
    assert plan.dirty_gop_ranges[0] == (0, 3)


def test_u04_last_frame_touches_final_gop(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [39], target_codec="h264")
    assert plan.dirty_gop_ranges == ((36, 39),)


def test_u05_exact_idr_boundary_starts_one_gop(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [8], target_codec="h264")
    assert plan.dirty_gop_ranges == ((8, 11),)


def test_u06_frame_indices_straddling_idr_expand_both_gops(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [7, 8], target_codec="h264")
    assert plan.dirty_gop_ranges == ((4, 11),)
    assert plan.reencoded_gop_count == 2


def test_u07_zero_dirty_frames_is_pure_copy_plan(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [], target_codec="h264")
    assert plan.eligible
    assert plan.copied_gop_count == plan.total_gops == 10
    assert plan.reencoded_gop_count == 0
    assert plan.seam_count == 0


def test_u08_all_dirty_gops_are_ineligible(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, range(40), target_codec="h264")
    assert not plan.eligible
    assert "all_gops_dirty" in plan.reasons


def test_u09_unsorted_duplicate_dirty_indices_are_coalesced(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [9, 1, 8, 1, 0], target_codec="h264")
    assert plan.dirty_gop_ranges == ((0, 3), (8, 11))


@pytest.mark.parametrize("index", [-1, 40], ids=["negative", "past-end"])
def test_u10_u11_out_of_range_dirty_frame_is_rejected(closed_h264: Path, index: int) -> None:
    with pytest.raises(ValueError, match="dirty frame index"):
        plan_gop_splice(closed_h264, [index], target_codec="h264")


def test_u12_h264_idr_is_a_closed_random_access_point() -> None:
    assert classify_random_access_packet("h264", _length_prefixed(b"\x65\x88\x84")) == "closed_idr"


def test_u13_h264_non_idr_i_slice_is_open_random_access() -> None:
    # first_mb_in_slice=0, slice_type=2 (I), followed by opaque slice data.
    assert classify_random_access_packet("h264", _length_prefixed(b"\x41\xb0")) == "open_random_access"


def test_u14_hevc_idr_n_lp_type_20_is_closed() -> None:
    assert classify_random_access_packet("hevc", _length_prefixed(b"\x28\x01\x80")) == "closed_idr"


@pytest.mark.parametrize("nal_type", [21, 19, 16, 17, 18, 8, 9])
def test_u15_u18_hevc_cra_idr_w_radl_bla_and_rasl_are_not_closed(nal_type: int) -> None:
    packet = _length_prefixed(bytes([(nal_type << 1) & 0x7E, 1, 0x80]))
    assert classify_random_access_packet("hevc", packet) == "open_random_access"


@pytest.mark.parametrize("packet", [b"", b"\x00\x00\x00\x08\x65\x88"])
def test_u19_u20_corrupt_or_empty_nal_packet_is_rejected(packet: bytes) -> None:
    with pytest.raises(ValueError):
        classify_random_access_packet("h264", packet)


@pytest.mark.parametrize("codec", ["h264", "hevc"])
def test_u21_supported_codec_families_are_recognized(codec: str) -> None:
    nal = b"\x65\x88" if codec == "h264" else b"\x28\x01\x80"
    assert classify_random_access_packet(codec, _length_prefixed(nal)) == "closed_idr"


def test_u22_av1_is_rejected_as_unsupported(tmp_path: Path) -> None:
    source = tmp_path / "av1.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=96x54:rate=8:duration=1", "-frames:v", "8",
        "-an", "-c:v", "libaom-av1", "-cpu-used", "8", "-crf", "40", str(source),
    )
    spans, reasons = inspect_video_gops(source)
    assert spans == ()
    assert "codec_unsupported" in reasons


def test_u23_h264_to_hevc_is_a_codec_mismatch(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [4], target_codec="libx265")
    assert not plan.eligible
    assert "codec_mismatch" in plan.reasons


def test_u24_vfr_source_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "vfr.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=8:duration=5", "-vf",
        "select='not(eq(mod(n,7),3))'", "-fps_mode", "vfr", "-an", "-c:v", "libx264",
        "-g", "4", "-keyint_min", "4", "-sc_threshold", "0", "-bf", "2", str(source),
    )
    spans, reasons = inspect_video_gops(source)
    assert spans == ()
    assert "variable_frame_rate" in reasons


def test_u25_mpegts_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source.ts"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=8:duration=2", "-an",
        "-c:v", "libx264", "-g", "4", "-keyint_min", "4", "-sc_threshold", "0", "-bf", "2",
        "-f", "mpegts", str(source),
    )
    spans, reasons = inspect_video_gops(source)
    assert spans == ()
    assert "container_unsupported" in reasons


def test_u26_h264_normalization_strips_non_slice_units() -> None:
    slice_payload = _length_prefixed(b"\x41\x11\x22")
    decorated = _length_prefixed(
        b"\x67\x01", b"\x68\x02", b"\x06\x03", b"\x09\xf0", b"\x0c\x04", b"\x41\x11\x22"
    )
    assert normalize_packet_payload_sha256("h264", slice_payload) == normalize_packet_payload_sha256("h264", decorated)
    assert normalize_packet_payload_sha256("h264", slice_payload) == hashlib.sha256(b"\x41\x11\x22").hexdigest()


def test_u27_hevc_normalization_strips_non_slice_units_and_annexb() -> None:
    slice_payload = b"\x02\x01\x80"
    decorated = b"".join(
        b"\x00\x00\x00\x01" + nal
        for nal in (
            b"\x40\x01\xaa", b"\x42\x01\xbb", b"\x44\x01\xcc", b"\x46\x01\xdd",
            b"\x4c\x01\xee", b"\x4e\x01\xff", b"\x50\x01\xab", b"\x02\x01\x80",
        )
    )
    assert normalize_packet_payload_sha256("hevc", b"\x00\x00\x00\x01" + slice_payload, is_annexb=True) == hashlib.sha256(slice_payload).hexdigest()
    assert normalize_packet_payload_sha256("hevc", decorated, is_annexb=True) == hashlib.sha256(slice_payload).hexdigest()


def test_u28_planner_dataclasses_are_frozen_and_picklable(closed_h264: Path) -> None:
    plan = plan_gop_splice(closed_h264, [5], target_codec="h264")
    assert pickle.loads(pickle.dumps(plan)) == plan
    assert isinstance(plan.gops[0], GopSpan)
    assert isinstance(plan.segments[0], SmartSpliceSegment)
    with pytest.raises((AttributeError, TypeError)):
        plan.eligible = False  # type: ignore[misc]


def test_u29_mux_contract_has_defaulted_truthful_splice_fields() -> None:
    config = FrameMuxConfig()
    assert config.splice_mode == "full_reencode"
    assert FrameMuxResult.__dataclass_fields__["packet_copied_frame_count"].default == 0
    assert FrameMuxResult.__dataclass_fields__["reencoded_frame_count"].default == 0
    assert FrameMuxResult.__dataclass_fields__["fallback_reasons"].default == ()
    with pytest.raises(ValueError, match="splice_mode"):
        FrameMuxConfig(splice_mode="unknown")  # type: ignore[arg-type]
    failed = FrameMuxResult(
        status=FrameMuxStatus.FAILED, output_path=None, source_path="source.mp4", total_video_frames=0,
        replaced_frame_count=0, passthrough_frame_count=0, video_reencoded=False,
        clean_passthrough_packet_copied=False, source_video_codec=None, output_video_codec=None,
        audio_streams_copied=0, subtitle_streams_copied=0, metadata_preserved=False,
        timeline_verified=False,
    )
    assert failed.packet_copied_frame_count == failed.reencoded_frame_count == 0
    assert failed.fallback_reasons == ()

\n