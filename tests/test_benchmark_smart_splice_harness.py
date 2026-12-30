"""Fast, deterministic unit and contract tests for scripts/benchmark_smart_splice.py.

Covers CLI defaults and validation, evenly spaced dirty-GOP selection, the
read-only safe-path guards, atomic JSON writes, the report schema and overall
gate, speedup and median math, H.264/HEVC NAL normalization, and deterministic
synthetic replacement frames. One smoke test runs the real benchmark end to end
on a tiny real FFmpeg clip through its entry point. No model, mock, or CUDA
inference is used anywhere in this file.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_smart_splice.py"
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark_smart_splice", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_benchmark()

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe not on PATH")


# ---------------------------------------------------------------------------
# CLI parsing and run-config validation
# ---------------------------------------------------------------------------


def test_cli_defaults_match_the_1200_frame_1080p_contract(tmp_path: Path) -> None:
    args = bench.parse_args(["--output-json", str(tmp_path / "out.json")])
    assert args.frames == 1200
    assert args.dirty_gops == 12
    assert args.runs == 3
    assert args.width == 1920
    assert args.height == 1080
    assert args.encoder == "libx264"
    assert args.include_hevc is False
    assert args.keep_artifacts is False
    assert args.work_dir is None


def test_cli_requires_output_json() -> None:
    with pytest.raises(SystemExit) as excinfo:
        bench.parse_args([])
    assert excinfo.value.code == 2


def test_cli_rejects_unknown_encoder(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        bench.parse_args(["--output-json", str(tmp_path / "o.json"), "--encoder", "libx265"])
    assert excinfo.value.code == 2


def test_run_config_rejects_frames_that_are_not_whole_gops() -> None:
    with pytest.raises(ValueError, match="multiple of 24"):
        bench.validate_run_config(frames=1190, dirty_gops=12, width=1920, height=1080, runs=3)


def test_run_config_rejects_more_dirty_gops_than_gops() -> None:
    with pytest.raises(ValueError, match="dirty_gops"):
        bench.validate_run_config(frames=48, dirty_gops=3, width=160, height=120, runs=1)


def test_run_config_rejects_odd_dimensions_and_zero_runs() -> None:
    with pytest.raises(ValueError):
        bench.validate_run_config(frames=48, dirty_gops=1, width=161, height=120, runs=1)
    with pytest.raises(ValueError):
        bench.validate_run_config(frames=48, dirty_gops=1, width=160, height=120, runs=0)


# ---------------------------------------------------------------------------
# Evenly spaced dirty-GOP selection (12 of 50 GOPs)
# ---------------------------------------------------------------------------


def test_twelve_of_fifty_gops_yields_288_dirty_and_912_clean_frames() -> None:
    frames = 1200
    gops = bench.total_gops(frames)
    dirty = bench.select_dirty_gops(gops, 12)

    assert gops == 50
    assert len(dirty) == 12
    assert len(set(dirty)) == 12
    assert dirty == sorted(dirty)
    assert all(0 <= g < gops for g in dirty)

    dirty_frames = bench.dirty_frame_indices(dirty, frames)
    clean_ranges = bench.clean_frame_ranges(frames, dirty)
    clean_count = sum(end - start + 1 for start, end in clean_ranges)

    assert len(dirty_frames) == 288
    assert clean_count == 912
    assert len(dirty_frames) + clean_count == frames
    assert set(dirty_frames).isdisjoint(
        {i for start, end in clean_ranges for i in range(start, end + 1)}
    )


def test_dirty_gops_are_spread_across_the_clip_not_clustered() -> None:
    dirty = bench.select_dirty_gops(50, 12)
    gaps = [b - a for a, b in zip(dirty, dirty[1:])]
    assert dirty[0] == 0
    assert max(gaps) - min(gaps) <= 2
    assert max(dirty) >= 40


def test_clean_ranges_are_inclusive_and_cover_only_clean_frames() -> None:
    ranges = bench.clean_frame_ranges(48, [1])
    assert ranges == [(0, 23)]
    assert bench.clean_frame_ranges(48, []) == [(0, 47)]


# ---------------------------------------------------------------------------
# Safe path guards (read-only F:\kukkiri and model directories)
# ---------------------------------------------------------------------------


def test_safe_path_guard_rejects_kukkiri_and_model_directories(tmp_path: Path) -> None:
    forbidden = bench.default_forbidden_roots(REPO_ROOT)
    with pytest.raises(bench.SafePathError):
        bench.validate_output_json_path(r"F:\kukkiri\foo.json", forbidden_roots=forbidden)
    with pytest.raises(bench.SafePathError):
        bench.validate_output_json_path(
            REPO_ROOT / "nirmal-core" / "models" / "bar.json", forbidden_roots=forbidden
        )
    with pytest.raises(bench.SafePathError):
        bench.validate_work_dir(
            REPO_ROOT / "nirmal-core" / "models" / "work", forbidden_roots=forbidden
        )
    with pytest.raises(bench.SafePathError):
        bench.validate_work_dir(r"F:\kukkiri\scratch", forbidden_roots=forbidden)


def test_safe_path_guard_accepts_ordinary_paths_and_requires_json(tmp_path: Path) -> None:
    forbidden = bench.default_forbidden_roots(REPO_ROOT)
    accepted = bench.validate_output_json_path(tmp_path / "report.json", forbidden_roots=forbidden)
    assert accepted.name == "report.json"
    with pytest.raises(bench.SafePathError):
        bench.validate_output_json_path(tmp_path / "report.txt", forbidden_roots=forbidden)
    with pytest.raises(bench.SafePathError):
        bench.validate_output_json_path("https://example.com/x.json", forbidden_roots=forbidden)


# ---------------------------------------------------------------------------
# Atomic JSON write
# ---------------------------------------------------------------------------


def test_write_json_atomic_replaces_and_leaves_no_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    target.write_text('{"old": true}', encoding="utf-8")

    bench.write_json_atomic(target, {"schema": bench.SCHEMA, "value": 7})

    assert json.loads(target.read_text(encoding="utf-8")) == {"schema": bench.SCHEMA, "value": 7}
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


# ---------------------------------------------------------------------------
# Medians, warm/cold summary, speedup math
# ---------------------------------------------------------------------------


def test_median_handles_odd_even_and_rejects_empty() -> None:
    assert bench.median([3.0, 1.0, 2.0]) == 2.0
    assert bench.median([1.0, 2.0, 3.0, 4.0]) == 2.5
    with pytest.raises(ValueError):
        bench.median([])


def test_speedup_ratio_is_baseline_over_smart() -> None:
    assert bench.speedup_ratio(10.0, 4.0) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        bench.speedup_ratio(10.0, 0.0)


def test_summarize_arm_reports_cold_separately_and_warm_median_only() -> None:
    runs = [
        {"wall_seconds": 100.0},  # cold
        {"wall_seconds": 10.0},
        {"wall_seconds": 12.0},
        {"wall_seconds": 11.0},
    ]
    summary = bench.summarize_arm(runs)
    assert summary["cold"]["wall_seconds"] == 100.0
    assert [r["wall_seconds"] for r in summary["warm"]] == [10.0, 12.0, 11.0]
    assert summary["warm_median_s"] == 11.0


# ---------------------------------------------------------------------------
# H.264 / HEVC NAL normalization and clean-packet identity
# ---------------------------------------------------------------------------


def _annexb(*nals: bytes) -> bytes:
    return b"".join(b"\x00\x00\x00\x01" + nal for nal in nals)


def _avcc(*nals: bytes) -> bytes:
    return b"".join(len(nal).to_bytes(4, "big") + nal for nal in nals)


def test_h264_annexb_strips_sps_pps_sei_aud_and_keeps_slices() -> None:
    sps, pps, sei, aud = b"\x67\x42\x00", b"\x68\xce\x3c", b"\x06\x05\x01", b"\x09\xf0"
    idr, non_idr = b"\x65\x88\x84", b"\x41\x9a\x24"
    packet = _annexb(aud, sps, pps, sei, idr) + _annexb(aud, non_idr)

    kept = bench.kept_nal_units(packet, codec="h264")

    assert kept == [idr, non_idr]


def test_h264_length_prefixed_avcc_packets_are_normalized_the_same_way() -> None:
    sps, pps, sei = b"\x67\x42\x00", b"\x68\xce\x3c", b"\x06\x05\x01"
    idr = b"\x65\x88\x84"
    packet = _avcc(sps, pps, sei, idr)

    assert bench.kept_nal_units(packet, codec="h264", length_size=4) == [idr]


def test_hevc_strips_vps_sps_pps_aud_and_sei_and_keeps_slices() -> None:
    vps = b"\x40\x01\x0c"
    sps = b"\x42\x01\x01"
    pps = b"\x44\x01\xc0"
    aud = b"\x46\x01\x50"
    sei_prefix = b"\x4e\x01\x05"
    sei_suffix = b"\x50\x01\x05"
    idr = b"\x26\x01\xaf"
    trail = b"\x02\x01\xd0"
    packet = _annexb(vps, sps, pps, aud, sei_prefix, idr, sei_suffix, trail)

    assert bench.kept_nal_units(packet, codec="hevc") == [idr, trail]


def test_normalized_digest_ignores_reinjected_parameter_sets_but_not_slices() -> None:
    idr = b"\x65\x88\x84"
    with_params = _annexb(b"\x67\x42\x00", b"\x68\xce\x3c", idr)
    without_params = _annexb(idr)
    other_slice = _annexb(b"\x65\x88\x85")

    assert bench.normalized_digest(with_params, codec="h264") == bench.normalized_digest(
        without_params, codec="h264"
    )
    assert bench.normalized_digest(with_params, codec="h264") != bench.normalized_digest(
        other_slice, codec="h264"
    )
    assert bench.raw_digest(with_params) != bench.raw_digest(without_params)


def test_unknown_codec_is_rejected() -> None:
    with pytest.raises(ValueError):
        bench.kept_nal_units(b"\x00\x00\x00\x01\x65", codec="av1")


def test_packet_match_ratio_counts_only_clean_frames_and_treats_missing_as_mismatch() -> None:
    source = {0: "a", 1: "b", 2: "c", 3: "d"}
    output = {0: "a", 1: "b", 2: "X"}  # frame 3 missing from output
    assert bench.packet_match_ratio(source, output, clean_frames=[0, 1, 2, 3]) == pytest.approx(0.5)
    assert bench.packet_match_ratio(source, output, clean_frames=[0, 1]) == 1.0
    with pytest.raises(ValueError):
        bench.packet_match_ratio(source, output, clean_frames=[])


# ---------------------------------------------------------------------------
# Deterministic synthetic replacement frames
# ---------------------------------------------------------------------------


def test_synthetic_mosaic_frame_is_deterministic_rgb24_uint8() -> None:
    first = bench.synthetic_mosaic_frame(7, 120, 160)
    again = bench.synthetic_mosaic_frame(7, 120, 160)
    other = bench.synthetic_mosaic_frame(8, 120, 160)

    assert first.shape == (120, 160, 3)
    assert first.dtype == np.uint8
    assert first.flags["C_CONTIGUOUS"]
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


# ---------------------------------------------------------------------------
# Overall gate and report schema
# ---------------------------------------------------------------------------


def _passing_verification() -> dict:
    return {
        "frame_count": {"expected": 48, "output": 48, "passed": True},
        "audio": {
            "source_packet_count": 10,
            "output_packet_count": 10,
            "bit_exact_packets": True,
            "video_end_s": 2.0,
            "audio_end_s": 2.0,
            "av_duration_delta_s": 0.0,
            "max_allowed_delta_s": bench.AUDIO_VIDEO_DELTA_MAX_S,
            "passed": True,
        },
        "packet_identity": {
            "clean_frame_count": 24,
            "raw_clean_packet_match_ratio": 0.9,
            "normalized_clean_packet_match_ratio": 1.0,
            "passed": True,
        },
        "seam_decode": {"exit_code": 0, "stderr": "", "passed": True},
    }


def test_audio_delta_gate_is_one_aac_frame_at_48khz() -> None:
    assert bench.AUDIO_VIDEO_DELTA_MAX_S == 0.02133


def test_overall_is_failed_when_smart_splice_is_unsupported() -> None:
    overall, reasons = bench.compute_overall(
        smart_supported=False, arms_ok=True, verification={"status": "not_run"}
    )
    assert overall == "FAILED"
    assert any("splice_mode" in reason for reason in reasons)


def test_overall_passes_only_when_every_gate_passes() -> None:
    overall, reasons = bench.compute_overall(
        smart_supported=True, arms_ok=True, verification=_passing_verification()
    )
    assert overall == "PASSED"
    assert reasons == []


def test_overall_fails_on_a_single_failed_gate() -> None:
    verification = _passing_verification()
    verification["seam_decode"] = {"exit_code": 1, "stderr": "bad", "passed": False}
    overall, reasons = bench.compute_overall(
        smart_supported=True, arms_ok=True, verification=verification
    )
    assert overall == "FAILED"
    assert any("seam_decode" in reason for reason in reasons)


def test_build_report_schema_and_speedup_math() -> None:
    baseline = bench.summarize_arm([{"wall_seconds": 90.0}, {"wall_seconds": 10.0}, {"wall_seconds": 12.0}])
    smart = bench.summarize_arm([{"wall_seconds": 30.0}, {"wall_seconds": 4.0}, {"wall_seconds": 6.0}])
    report = bench.build_report(
        config={"frames": 1200},
        environment={"python": "3.12"},
        baseline=baseline,
        smart=smart,
        smart_supported=True,
        verification=_passing_verification(),
        arms_ok=True,
    )

    assert report["schema"] == "nirmal.smart_splice_benchmark/1" == bench.SCHEMA
    assert report["speedup_ratio"] == pytest.approx(11.0 / 5.0)
    assert report["overall"] == "PASSED"
    assert bench.validate_report_schema(report) == []


def test_build_report_without_smart_arm_has_null_speedup_and_fails_honestly() -> None:
    baseline = bench.summarize_arm([{"wall_seconds": 9.0}, {"wall_seconds": 8.0}])
    report = bench.build_report(
        config={"frames": 48},
        environment={},
        baseline=baseline,
        smart={"status": "unsupported", "reason": "no splice_mode"},
        smart_supported=False,
        verification={"status": "not_run"},
        arms_ok=True,
    )
    assert report["speedup_ratio"] is None
    assert report["smart_splice_supported"] is False
    assert report["overall"] == "FAILED"
    assert bench.validate_report_schema(report) == []


def test_validate_report_schema_flags_missing_keys() -> None:
    errors = bench.validate_report_schema({"schema": bench.SCHEMA})
    assert errors
    assert any("overall" in error for error in errors)


# ---------------------------------------------------------------------------
# End-to-end smoke: real FFmpeg, real muxer, real entry point
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_tiny_real_ffmpeg_smoke_run_exits_zero_and_writes_valid_json(tmp_path: Path) -> None:
    output_json = tmp_path / "smoke.json"
    work_dir = tmp_path / "work"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--output-json", str(output_json),
            "--work-dir", str(work_dir),
            "--frames", "48",
            "--dirty-gops", "1",
            "--width", "160",
            "--height", "120",
            "--runs", "1",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        timeout=600,
        check=False,
    )
    stderr_text = completed.stderr.decode("utf-8", errors="replace")
    assert completed.returncode == 0, stderr_text[-2000:]

    report = json.loads(output_json.read_text(encoding="utf-8"))
    assert bench.validate_report_schema(report) == []
    assert report["schema"] == "nirmal.smart_splice_benchmark/1"
    assert report["config"]["frames"] == 48
    assert report["config"]["dirty_frame_count"] == 24

    baseline = report["baseline"]
    assert baseline["cold"]["wall_seconds"] > 0
    assert len(baseline["warm"]) == 1
    assert baseline["cold"]["output_frame_count"] == 48
    assert baseline["cold"]["status"] == "completed"

    # This worktree has no FrameMuxConfig.splice_mode. The smart arm must be
    # recorded as unsupported and the overall gate must fail; it is never faked.
    if report["smart_splice_supported"] is False:
        assert report["smart"]["status"] == "unsupported"
        assert report["speedup_ratio"] is None
        assert report["overall"] == "FAILED"
    else:
        assert report["overall"] == "PASSED", report.get("overall_reasons")
        assert report["speedup_ratio"] is not None
        assert report["smart"]["cold"]["packet_copied_frame_count"] == 24
        assert report["smart"]["cold"]["reencoded_frame_count"] == 24
        assert report["smart"]["cold"]["clean_passthrough_packet_copied"] is True
        assert report["verification"]["packet_identity"]["normalized_clean_packet_match_ratio"] == 1.0
        assert report["verification"]["seam_decode"]["passed"] is True

    assert report["environment"]["python"]
    assert not any(work_dir.glob("smart_splice_*")), "run work dir must be cleaned up"
