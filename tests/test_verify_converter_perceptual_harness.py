"""Fast, deterministic unit and contract tests for scripts/verify_converter_perceptual.py.

Covers CLI defaults and validation, the safe-path guards, atomic JSON writes,
the MP4 top-level box parser (``moov`` before ``mdat`` faststart check), the
dark-ramp banding check, the VMAF / XPSNR / SSIM / PSNR stderr parsers (fed with
real FFmpeg output captured from this machine's build), the pure equal-VMAF
search, encoder flag contracts, and the report schema validator.

One smoke test runs the real harness through its entry point on a tiny real
FFmpeg clip (320x180, 1.5 s, libx265) and checks the real VMAF score, faststart,
the hvc1 tag, the ``-xerror`` decode pass, and the report schema. The search
test uses a synthetic monotone quality curve only to check the search algorithm
itself; no inference, encoder, or metric is mocked anywhere in this file.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_converter_perceptual.py"


def _load_harness():
    spec = importlib.util.spec_from_file_location("verify_converter_perceptual", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


harness = _load_harness()

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


# ---------------------------------------------------------------------------
# CLI parsing and run-config validation
# ---------------------------------------------------------------------------


def test_cli_defaults_match_the_contract(tmp_path: Path) -> None:
    args = harness.parse_args(["--output-json", str(tmp_path / "report.json")])
    assert args.resolutions == ["1080p"]
    assert args.duration == 6.0
    assert args.encoders == ["libsvtav1", "av1_nvenc", "hevc_nvenc", "libx265"]
    assert args.target_vmaf == 95.0
    assert args.vmaf_floor == 93.0
    assert args.work_dir is None
    assert args.save_crops_dir is None
    assert args.keep_artifacts is False


def test_cli_requires_output_json() -> None:
    with pytest.raises(SystemExit) as excinfo:
        harness.parse_args([])
    assert excinfo.value.code == 2


def test_cli_accepts_smoke_and_4k_resolution_lists(tmp_path: Path) -> None:
    args = harness.parse_args(["--output-json", str(tmp_path / "r.json"), "--resolutions", "1080p,4k"])
    assert args.resolutions == ["1080p", "4k"]
    args = harness.parse_args(["--output-json", str(tmp_path / "r.json"), "--resolutions", "smoke"])
    assert args.resolutions == ["smoke"]
    assert harness.RESOLUTIONS["smoke"] == (320, 180)
    assert harness.RESOLUTIONS["1080p"] == (1920, 1080)
    assert harness.RESOLUTIONS["4k"] == (3840, 2160)


@pytest.mark.parametrize("bad", ["720p", "1080p,,4k", "", "1080p,1080p"])
def test_cli_rejects_bad_resolution_lists(tmp_path: Path, bad: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        harness.parse_args(["--output-json", str(tmp_path / "r.json"), "--resolutions", bad])
    assert excinfo.value.code == 2


def test_cli_rejects_unknown_encoder(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        harness.parse_args(["--output-json", str(tmp_path / "r.json"), "--encoders", "libx264"])
    assert excinfo.value.code == 2


def test_cli_accepts_an_encoder_subset(tmp_path: Path) -> None:
    args = harness.parse_args(["--output-json", str(tmp_path / "r.json"), "--encoders", "libx265"])
    assert args.encoders == ["libx265"]


def test_run_config_rejects_floor_above_target() -> None:
    with pytest.raises(ValueError, match="vmaf_floor"):
        harness.validate_run_config(duration=6.0, target_vmaf=90.0, vmaf_floor=93.0)


def test_run_config_rejects_nonpositive_duration_and_out_of_range_vmaf() -> None:
    with pytest.raises(ValueError, match="duration"):
        harness.validate_run_config(duration=0.0, target_vmaf=95.0, vmaf_floor=93.0)
    with pytest.raises(ValueError, match="target_vmaf"):
        harness.validate_run_config(duration=6.0, target_vmaf=101.0, vmaf_floor=93.0)


def test_cli_rejects_invalid_run_config_with_exit_code_2(tmp_path: Path) -> None:
    code = harness.main(
        [
            "--output-json",
            str(tmp_path / "r.json"),
            "--target-vmaf",
            "90",
            "--vmaf-floor",
            "93",
        ]
    )
    assert code == 2
    assert not (tmp_path / "r.json").exists()


# ---------------------------------------------------------------------------
# Safe-path guards (read-only F:\kukkiri and model directories)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "forbidden",
    [
        Path(r"F:\kukkiri\out\report.json"),
        REPO_ROOT / "nirmal-core" / "models" / "report.json",
        REPO_ROOT / "models" / "report.json",
        REPO_ROOT / "reference" / "kukkiri" / "report.json",
    ],
)
def test_output_json_guard_rejects_read_only_roots(forbidden: Path) -> None:
    with pytest.raises(harness.SafePathError):
        harness.validate_output_json_path(forbidden, forbidden_roots=harness.default_forbidden_roots())


@pytest.mark.parametrize(
    "forbidden_dir",
    [
        Path(r"F:\kukkiri"),
        REPO_ROOT / "nirmal-core" / "models",
        REPO_ROOT / "models",
        REPO_ROOT / "reference" / "kukkiri",
    ],
)
def test_work_dir_guard_rejects_read_only_roots(forbidden_dir: Path) -> None:
    with pytest.raises(harness.SafePathError):
        harness.validate_work_dir(forbidden_dir / "work", forbidden_roots=harness.default_forbidden_roots())


def test_guard_allows_temp_paths_and_requires_json_suffix(tmp_path: Path) -> None:
    ok = harness.validate_output_json_path(tmp_path / "report.json", forbidden_roots=harness.default_forbidden_roots())
    assert ok == (tmp_path / "report.json").resolve()
    with pytest.raises(harness.SafePathError):
        harness.validate_output_json_path(tmp_path / "report.txt", forbidden_roots=())


def test_cli_refuses_output_under_forbidden_root_with_exit_code_2() -> None:
    assert harness.main(["--output-json", str(REPO_ROOT / "models" / "report.json")]) == 2


def test_is_path_within_is_not_fooled_by_sibling_prefixes(tmp_path: Path) -> None:
    sibling = tmp_path / "models_extra" / "x.json"
    assert harness.is_path_within(sibling, tmp_path / "models") is False
    assert harness.is_path_within(tmp_path / "models" / "x.json", tmp_path / "models") is True


# ---------------------------------------------------------------------------
# Atomic JSON write
# ---------------------------------------------------------------------------


def test_write_json_atomic_replaces_target_and_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "report.json"
    harness.write_json_atomic(target, {"schema": harness.SCHEMA, "n": 1})
    harness.write_json_atomic(target, {"schema": harness.SCHEMA, "n": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"schema": harness.SCHEMA, "n": 2}
    assert [p.name for p in target.parent.iterdir()] == ["report.json"]


# ---------------------------------------------------------------------------
# MP4 top-level box parser (faststart: moov before mdat)
# ---------------------------------------------------------------------------


def _box(kind: bytes, payload: bytes = b"") -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _box64(kind: bytes, payload: bytes = b"") -> bytes:
    return struct.pack(">I4sQ", 1, kind, 16 + len(payload)) + payload


def test_faststart_true_when_moov_precedes_mdat() -> None:
    data = _box(b"ftyp", b"isom\x00\x00\x02\x00") + _box(b"moov", b"\x00" * 40) + _box(b"mdat", b"\x00" * 100)
    assert harness.check_mp4_moov_before_mdat(data) is True


def test_faststart_false_when_mdat_precedes_moov() -> None:
    data = _box(b"ftyp", b"isom\x00\x00\x02\x00") + _box(b"mdat", b"\x00" * 100) + _box(b"moov", b"\x00" * 40)
    assert harness.check_mp4_moov_before_mdat(data) is False


def test_faststart_handles_64_bit_extended_box_sizes() -> None:
    mdat_first = _box(b"ftyp", b"isom") + _box64(b"mdat", b"\x00" * 100) + _box(b"moov", b"\x00" * 40)
    assert harness.check_mp4_moov_before_mdat(mdat_first) is False
    moov_first = _box(b"ftyp", b"isom") + _box64(b"moov", b"\x00" * 40) + _box64(b"mdat", b"\x00" * 100)
    assert harness.check_mp4_moov_before_mdat(moov_first) is True


def test_box_listing_follows_64_bit_sizes_exactly() -> None:
    ftyp = _box(b"ftyp", b"isom")
    moov = _box64(b"moov", b"\x00" * 33)
    mdat = _box(b"mdat", b"\x00" * 5)
    boxes = harness.list_mp4_top_level_boxes(io.BytesIO(ftyp + moov + mdat))
    assert boxes == [
        ("ftyp", 0, len(ftyp)),
        ("moov", len(ftyp), len(moov)),
        ("mdat", len(ftyp) + len(moov), len(mdat)),
    ]


def test_size_zero_box_extends_to_end_of_file() -> None:
    to_eof = struct.pack(">I4s", 0, b"mdat") + b"\x00" * 64
    data = _box(b"ftyp", b"isom") + _box(b"moov", b"\x00" * 8) + to_eof
    assert harness.check_mp4_moov_before_mdat(data) is True


def test_faststart_false_without_moov() -> None:
    assert harness.check_mp4_moov_before_mdat(_box(b"ftyp", b"isom") + _box(b"mdat", b"\x00" * 9)) is False


# ---------------------------------------------------------------------------
# 10-bit dark-ramp banding check
# ---------------------------------------------------------------------------


def _ramp_10bit(width: int = 1920) -> np.ndarray:
    x = np.arange(width, dtype=np.float64)
    return np.round(64.0 + 64.0 * x / (width - 1)).astype(np.uint16)


def _posterize_to_16_levels(ramp: np.ndarray) -> np.ndarray:
    levels = np.linspace(64, 128, 16)
    idx = np.abs(ramp[:, None].astype(np.float64) - levels[None, :]).argmin(axis=1)
    return np.round(levels[idx]).astype(np.uint16)


def test_banding_passes_on_identical_smooth_ramp_and_counts_steps() -> None:
    ramp = _ramp_10bit()
    strip = np.tile(ramp, (36, 1))
    result = harness.check_dark_ramp_banding(strip, strip.copy())
    assert result["passed"] is True
    assert result["src_steps"] == 64
    assert result["out_steps"] == 64
    assert result["out_mean_flat_run"] == pytest.approx(result["src_mean_flat_run"])


def test_banding_ignores_sub_code_noise_when_counting_steps() -> None:
    """Per-pixel noise far below one 10-bit code must not be counted as ramp steps."""
    rng = np.random.default_rng(7)
    # A decoded ramp sits between integer codes, so its row-mean profile is fractional.
    continuous = 64.0 + 64.0 * np.arange(1920, dtype=np.float64) / 1919.0
    src = np.tile(continuous, (216, 1)) + rng.uniform(-1.0, 1.0, size=(216, 1920))
    out = np.tile(continuous, (216, 1)) + rng.uniform(-1.0, 1.0, size=(216, 1920))
    result = harness.check_dark_ramp_banding(src, out)
    assert result["src_steps"] == 64
    assert result["out_steps"] == 64
    assert result["passed"] is True


def test_banding_passes_on_rgb_strip_with_small_jitter() -> None:
    ramp = _ramp_10bit()
    src = np.stack([np.tile(ramp, (20, 1))] * 3, axis=-1)
    jitter = np.zeros_like(src)
    jitter[::2, ::3, :] = 1
    out = src + jitter
    assert harness.check_dark_ramp_banding(src, out)["passed"] is True


def test_banding_flags_heavily_posterized_4bit_ramp() -> None:
    ramp = _ramp_10bit()
    src = np.tile(ramp, (20, 1))
    banded = np.tile(_posterize_to_16_levels(ramp), (20, 1))
    result = harness.check_dark_ramp_banding(src, banded)
    assert result["passed"] is False
    assert result["out_steps"] < result["src_steps"]
    assert result["out_mean_flat_run"] > 2 * result["src_mean_flat_run"]


# ---------------------------------------------------------------------------
# Perceptual-score stderr parsers (real FFmpeg output samples)
# ---------------------------------------------------------------------------

VMAF_STDERR = (
    "[Parsed_libvmaf_2 @ 0000021dd7d42e80] VMAF score: 95.552946\n"
    "[out#0/null @ 000001] video:15KiB audio:284KiB\n"
)
XPSNR_STDERR = (
    "[Parsed_xpsnr_0 @ 0000012db2ae6900] XPSNR  y: 35.2874  u: 33.6771  v: 32.7615  (minimum: 32.7615)\n"
    "[out#0/null @ 0000012db09ef040] video:15KiB audio:284KiB subtitle:0KiB\n"
)
SSIM_STDERR = (
    "  ssim:default -> Stream #0:0 (wrapped_avframe)\n"
    "[Parsed_ssim_0 @ 000001bb2693fc80] SSIM Y:0.986024 (18.546129) U:0.985535 (18.396936) "
    "V:0.989165 (19.651686) All:0.986466 (18.685728)\n"
)
PSNR_STDERR = (
    "  psnr:default -> Stream #0:0 (wrapped_avframe)\n"
    "[Parsed_psnr_0 @ 0000026b56385000] PSNR y:38.482165 u:38.695451 v:37.451948 "
    "average:38.325920 min:36.262003 max:43.921701\n"
)


def test_vmaf_parser_reads_real_score_and_none_when_absent() -> None:
    assert harness.parse_vmaf(VMAF_STDERR) == pytest.approx(95.552946)
    assert harness.parse_vmaf("frame=36 fps=0.0\n") is None


def test_xpsnr_parser_reads_luma_and_minimum_db() -> None:
    parsed = harness.parse_xpsnr(XPSNR_STDERR)
    assert parsed == {"xpsnr_y": pytest.approx(35.2874), "xpsnr_min": pytest.approx(32.7615)}
    assert harness.parse_xpsnr("nothing here") is None


def test_ssim_parser_reads_all_channel_score() -> None:
    assert harness.parse_ssim(SSIM_STDERR) == pytest.approx(0.986466)
    assert harness.parse_ssim("nothing here") is None


def test_psnr_parser_reads_average_and_ignores_xpsnr_lines() -> None:
    assert harness.parse_psnr(PSNR_STDERR) == pytest.approx(38.325920)
    assert harness.parse_psnr(XPSNR_STDERR) is None


def test_parsers_take_the_last_summary_line() -> None:
    doubled = VMAF_STDERR + "[Parsed_libvmaf_2 @ 1] VMAF score: 90.000001\n"
    assert harness.parse_vmaf(doubled) == pytest.approx(90.000001)


# ---------------------------------------------------------------------------
# Equal-VMAF search (algorithm only; the probe is a pure function here)
# ---------------------------------------------------------------------------


def test_equal_vmaf_search_returns_highest_quality_index_meeting_target() -> None:
    def curve(q: int) -> float:  # monotone: higher q (smaller file) -> lower VMAF
        return 100.0 - 1.5 * (q - 20)

    best_q, best_vmaf, probes, target_met = harness.equal_vmaf_search(curve, lo=20, hi=50, target=95.0)
    assert target_met is True
    assert best_q == 23
    assert best_vmaf >= 95.0
    assert curve(best_q + 1) < 95.0
    assert len(probes) <= 7


def test_equal_vmaf_search_reports_unreachable_target() -> None:
    _, _, _, target_met = harness.equal_vmaf_search(lambda q: 80.0, lo=20, hi=50, target=95.0)
    assert target_met is False


def test_quality_search_ranges_are_defined_for_every_encoder() -> None:
    for encoder in harness.ENCODERS:
        lo, hi = harness.QUALITY_RANGE[encoder]
        assert 0 <= lo < hi


# ---------------------------------------------------------------------------
# Encoder flag contracts (10-bit, correct tags, correct quality flag)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("encoder", "quality_flag", "pix_fmt", "tag"),
    [
        ("libsvtav1", "-crf", "yuv420p10le", "av01"),
        ("av1_nvenc", "-cq", "p010le", "av01"),
        ("hevc_nvenc", "-cq", "p010le", "hvc1"),
        ("libx265", "-crf", "yuv420p10le", "hvc1"),
    ],
)
def test_encoder_flags_are_10bit_tagged_and_use_their_quality_flag(
    encoder: str, quality_flag: str, pix_fmt: str, tag: str
) -> None:
    flags = harness.build_encoder_args(encoder, 30)
    assert flags[flags.index("-c:v") + 1] == encoder
    assert flags[flags.index(quality_flag) + 1] == "30"
    assert flags[flags.index("-pix_fmt") + 1] == pix_fmt
    assert flags[flags.index("-tag:v") + 1] == tag


def test_encoder_flags_reject_unknown_encoder() -> None:
    with pytest.raises(ValueError):
        harness.build_encoder_args("libx264", 20)


def test_compression_metrics_match_definitions() -> None:
    metrics = harness.compression_metrics(input_bytes=1000, output_bytes=250)
    assert metrics["compression_ratio"] == pytest.approx(4.0)
    assert metrics["size_reduction_percent"] == pytest.approx(75.0)


# ---------------------------------------------------------------------------
# Report schema and overall gate
# ---------------------------------------------------------------------------


def _passing_result() -> dict:
    return {
        "status": "PASSED",
        "errors": [],
        "vmaf": 96.0,
        "vmaf_floor": 93.0,
        "integrity": {"decode_ok": True, "faststart": True, "codec_tag": "hvc1"},
        "banding": {"passed": True},
    }


def test_overall_is_failed_when_any_encoder_fails_or_no_results() -> None:
    assert harness.compute_overall([_passing_result()]) == "PASSED"
    failing = dict(_passing_result(), status="FAILED")
    assert harness.compute_overall([_passing_result(), failing]) == "FAILED"
    assert harness.compute_overall([]) == "FAILED"


def test_validate_report_schema_accepts_minimal_valid_report_and_flags_missing_keys() -> None:
    report = {
        "schema": harness.SCHEMA,
        "overall": "PASSED",
        "generated_at": "2026-12-30T00:00:00+00:00",
        "environment": {},
        "results_by_encoder": {},
        "comparison_table": [],
    }
    assert harness.validate_report_schema(report) == []
    broken = dict(report)
    del broken["comparison_table"]
    assert any("comparison_table" in problem for problem in harness.validate_report_schema(broken))
    assert harness.validate_report_schema(dict(report, schema="other/1"))


# ---------------------------------------------------------------------------
# Real FFmpeg smoke run through the entry point (no mocks)
# ---------------------------------------------------------------------------


def test_real_ffmpeg_smoke_run_writes_schema_valid_passing_report(tmp_path: Path) -> None:
    assert FFMPEG and FFPROBE, "ffmpeg and ffprobe must be on PATH for the real smoke run"
    report_path = tmp_path / "report.json"
    work_dir = tmp_path / "work"
    crops_dir = tmp_path / "crops"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--output-json",
            str(report_path),
            "--work-dir",
            str(work_dir),
            "--save-crops-dir",
            str(crops_dir),
            "--resolutions",
            "smoke",
            "--duration",
            "1.5",
            "--encoders",
            "libx265",
            "--target-vmaf",
            "90",
            "--vmaf-floor",
            "85",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert harness.validate_report_schema(report) == []
    assert report["schema"] == "nirmal.converter_verify/1"
    assert report["overall"] == "PASSED"

    result = report["results_by_encoder"]["libx265"]["smoke"]
    assert result["status"] == "PASSED", result
    assert result["vmaf"] is not None and 85.0 <= result["vmaf"] <= 100.0
    assert result["integrity"]["faststart"] is True
    assert result["integrity"]["codec_tag"] == "hvc1"
    assert result["integrity"]["decode_ok"] is True
    assert result["integrity"]["frames_match"] is True
    assert result["integrity"]["pts_strictly_increasing"] is True
    assert result["integrity"]["pix_fmt"] == "yuv420p10le"
    assert result["integrity"]["color_preserved"] is True
    assert result["banding"]["passed"] is True
    assert (crops_dir / "smoke_libx265.png").stat().st_size > 0
    assert not any(work_dir.iterdir()), "temp clips must be removed without --keep-artifacts"
