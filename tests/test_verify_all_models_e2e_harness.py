"""Fast, GPU-free unit and contract tests for scripts/verify_all_models_e2e.py.

These tests cover the CLI, report schema and exit-code rules, safe path and work-dir
handling, image validation, the v2 request builder, and atomic JSON writes. One
group runs the real FFmpeg fixture generator and the real ffprobe verifier on the
generated clip. No model, CUDA device, or inference runs here.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import struct
import sys
import zlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))


def _load_verify_all_models_e2e():
    script_path = REPO_ROOT / "scripts" / "verify_all_models_e2e.py"
    spec = importlib.util.spec_from_file_location("verify_all_models_e2e", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


e2e = _load_verify_all_models_e2e()

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe not on PATH")

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _make_png(width: int, height: int) -> bytes:
    """Build a minimal valid RGB PNG so the decoder is tested on real PNG bytes."""
    raw = b"".join(b"\x00" + b"\x80\x40\x20" * width for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return _PNG_SIG + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def _data_url(mime: str, payload: bytes) -> str:
    return f"data:image/{mime};base64," + base64.b64encode(payload).decode("ascii")


def _ok_result(name: str, *, status: str = "passed", error: str | None = None, peak: float | None = 100.0):
    return e2e.CheckResult(
        name=name,
        status=status,
        enabled=True,
        elapsed_seconds=1.0,
        peak_vram_mb=peak,
        error=error,
    )


def _all_passing_checks(*, include_ltx: bool = False):
    checks = [_ok_result(name) for name in e2e.planned_check_names(include_ltx)]
    if not include_ltx:
        checks.append(e2e.skipped_check(e2e.LTX_PREVIEW_CASE.name, e2e.SKIP_LTX_REASON))
        checks.append(e2e.skipped_check(e2e.LTX_V2_CHECK_NAME, e2e.SKIP_LTX_REASON))
    return checks


# ---------------------------------------------------------------------------
# 1. CLI argument parsing
# ---------------------------------------------------------------------------


def test_cli_defaults_exclude_ltx_and_keep_nothing():
    args = e2e.parse_args([])
    assert args.output_json is None
    assert args.work_dir is None
    assert args.include_ltx is False
    assert args.keep_work_dir is False
    assert args.models_root is None
    assert args.job_timeout_seconds == e2e.DEFAULT_JOB_TIMEOUT_SECONDS


def test_cli_include_ltx_is_opt_in_and_accepts_paths():
    args = e2e.parse_args(["--include-ltx", "--output-json", "temp/r.json", "--work-dir", "temp/w", "--keep-work-dir"])
    assert args.include_ltx is True
    assert args.output_json == "temp/r.json"
    assert args.work_dir == "temp/w"
    assert args.keep_work_dir is True


@pytest.mark.parametrize("bad_timeout", ["0", "-5", "nan", "inf"])
def test_cli_rejects_non_positive_or_non_finite_job_timeout(bad_timeout: str):
    with pytest.raises(SystemExit) as exc:
        e2e.parse_args(["--job-timeout-seconds", bad_timeout])
    assert exc.value.code == 2


def test_cli_rejects_unknown_flag():
    with pytest.raises(SystemExit) as exc:
        e2e.parse_args(["--skip-ltx"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# 2. Check plan and report schema / exit-code contract
# ---------------------------------------------------------------------------


def test_planned_check_names_cover_all_seven_modes_and_preview_paths():
    names = e2e.planned_check_names(include_ltx=False)
    assert len(names) == 1 + len(e2e.PREVIEW_CASES) + 1 + len(e2e.V2_MODE_CASES)
    assert names[0] == "capabilities.health_model_hub_honesty"
    for mode in (
        "subtitle_only", "restore_only", "upscale_only", "restore_only_and_subtitle",
        "upscale_only_and_subtitle", "restore_then_upscale", "restore_then_upscale_and_subtitle",
    ):
        assert f"v2.{mode}" in names
    upscale_previews = {c.upscale_model_id for c in e2e.PREVIEW_CASES if c.render_mode == "upscale"}
    assert upscale_previews == {"fast.span", "fast.realplksr", "fast.realesrgan-x4plus"}
    assert e2e.LTX_V2_CHECK_NAME not in names


def test_planned_check_names_add_ltx_only_when_opted_in():
    names = e2e.planned_check_names(include_ltx=True)
    assert e2e.LTX_PREVIEW_CASE.name in names
    assert e2e.LTX_V2_CHECK_NAME in names
    assert len(names) == len(e2e.planned_check_names(include_ltx=False)) + 2


def test_report_exit_zero_when_all_non_skipped_checks_pass():
    report = e2e.build_report(
        checks=_all_passing_checks(),
        host={"gpu_name": "NVIDIA GeForce RTX 4070"},
        config={"include_ltx": False},
        total_elapsed_seconds=12.5,
    )
    assert e2e.validate_report_schema(report) == []
    assert report["schema"] == "nirmal.verify_all_models_e2e/1"
    assert report["exit_code"] == 0
    assert report["summary"]["overall_status"] == "passed"
    assert report["summary"]["skipped_checks"] == 2
    assert report["summary"]["failed_checks"] == 0


def test_report_exit_one_when_any_check_fails():
    checks = _all_passing_checks()
    checks[3] = _ok_result(checks[3].name, status="failed", error="render unavailable")
    report = e2e.build_report(checks=checks, host={}, config={}, total_elapsed_seconds=1.0)
    assert e2e.validate_report_schema(report) == []
    assert report["exit_code"] == 1
    assert report["summary"]["overall_status"] == "failed"
    assert report["summary"]["failed_checks"] == 1


def test_report_exit_one_when_nothing_passed():
    checks = [e2e.skipped_check("only.skipped", "nothing ran")]
    report = e2e.build_report(checks=checks, host={}, config={}, total_elapsed_seconds=0.1)
    assert report["exit_code"] == 1
    assert report["summary"]["overall_status"] == "failed"


def test_report_rejects_duplicate_check_names():
    with pytest.raises(ValueError, match="duplicate"):
        e2e.build_report(
            checks=[_ok_result("x"), _ok_result("x")], host={}, config={}, total_elapsed_seconds=0.0,
        )


def test_report_peak_vram_is_max_of_checks():
    checks = [_ok_result("a", peak=100.0), _ok_result("b", peak=512.25), _ok_result("c", peak=None)]
    report = e2e.build_report(checks=checks, host={}, config={}, total_elapsed_seconds=0.0)
    assert report["summary"]["peak_vram_mb"] == 512.25


def test_schema_validator_catches_malformed_reports():
    valid = e2e.build_report(checks=_all_passing_checks(), host={}, config={}, total_elapsed_seconds=1.0)
    broken = dict(valid)
    broken["schema"] = "wrong/99"
    broken["exit_code"] = 99
    broken["checks"] = {"v2.restore_only": {"name": "other", "status": "bogus", "enabled": "yes", "elapsed_seconds": -1}}
    errors = e2e.validate_report_schema(broken)
    assert any("unexpected schema" in err for err in errors)
    assert any("invalid status" in err for err in errors)
    assert any("exit_code" in err for err in errors)


def test_schema_validator_rejects_passed_check_that_carries_error():
    report = e2e.build_report(
        checks=[_ok_result("bad", status="passed", error="stale error")],
        host={}, config={}, total_elapsed_seconds=0.0,
    )
    assert any("carries an error" in err for err in e2e.validate_report_schema(report))


def test_schema_validator_rejects_failed_check_without_message():
    checks = [e2e.CheckResult(name="silent", status="failed", enabled=True, elapsed_seconds=0.0)]
    report = e2e.build_report(checks=checks, host={}, config={}, total_elapsed_seconds=0.0)
    assert any("without an error message" in err for err in e2e.validate_report_schema(report))


# ---------------------------------------------------------------------------
# 3. Safe path and work-dir handling
# ---------------------------------------------------------------------------


def test_validate_writable_path_rejects_forbidden_roots(tmp_path: Path):
    readonly = tmp_path / "kukkiri"
    readonly.mkdir()
    allowed = tmp_path / "work"

    assert e2e.validate_writable_path(allowed, label="work_dir", forbidden_roots=(readonly,)) == allowed.resolve()
    with pytest.raises(e2e.SafePathError, match="forbidden root"):
        e2e.validate_writable_path(readonly, label="work_dir", forbidden_roots=(readonly,))
    with pytest.raises(e2e.SafePathError, match="forbidden root"):
        e2e.validate_writable_path(readonly / "models" / "x", label="work_dir", forbidden_roots=(readonly,))


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "bad\x00path", "line\nbreak", "https://example.com/a.json", r"\\server\share\out.json", "//srv/out.json"],
)
def test_validate_writable_path_rejects_empty_control_uri_and_unc(bad: str):
    with pytest.raises(e2e.SafePathError):
        e2e.validate_writable_path(bad, label="work_dir")


def test_validate_output_json_path_enforces_suffix_and_non_directory(tmp_path: Path):
    assert e2e.validate_output_json_path(tmp_path / "report.json") == (tmp_path / "report.json").resolve()
    with pytest.raises(e2e.SafePathError, match=r"\.json"):
        e2e.validate_output_json_path(tmp_path / "report.txt")
    dir_named_json = tmp_path / "dir.json"
    dir_named_json.mkdir()
    with pytest.raises(e2e.SafePathError, match="directory"):
        e2e.validate_output_json_path(dir_named_json)


def test_work_dir_is_unique_subdirectory_and_never_deletes_existing_user_files(tmp_path: Path):
    user_base = tmp_path / "user_base"
    user_base.mkdir()
    precious = user_base / "keep_me.txt"
    precious.write_text("user data", encoding="utf-8")

    run_dir, managed = e2e.create_run_work_dir(user_base, keep=False)
    assert managed is None
    assert run_dir.parent == user_base.resolve()
    assert run_dir.name.startswith("nirmal_e2e_")
    (run_dir / "artifact.bin").write_bytes(b"x")

    e2e.cleanup_run_work_dir(run_dir, keep=False, managed=None)
    assert not run_dir.exists()
    assert precious.read_text(encoding="utf-8") == "user data"
    assert user_base.is_dir()


def test_work_dir_keep_flag_preserves_run_directory(tmp_path: Path):
    run_dir, managed = e2e.create_run_work_dir(tmp_path, keep=True)
    try:
        assert run_dir.is_dir()
        e2e.cleanup_run_work_dir(run_dir, keep=True, managed=managed)
        assert run_dir.is_dir()
    finally:
        if run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)


def test_cleanup_refuses_to_remove_directory_without_run_prefix(tmp_path: Path):
    unrelated = tmp_path / "not_ours"
    unrelated.mkdir()
    (unrelated / "data.txt").write_text("keep", encoding="utf-8")
    e2e.cleanup_run_work_dir(unrelated, keep=False, managed=None)
    assert (unrelated / "data.txt").exists()


def test_resolve_models_root_prefers_explicit_then_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    explicit = tmp_path / "explicit"
    assert e2e.resolve_models_root(explicit) == explicit.resolve()
    monkeypatch.setenv("NIRMAL_E2E_MODELS_ROOT", str(tmp_path / "from_env"))
    assert e2e.resolve_models_root(None) == (tmp_path / "from_env").resolve()


def test_main_returns_usage_for_unsafe_output_path_before_any_model_work(tmp_path: Path):
    readonly = tmp_path / "ro_models"
    readonly.mkdir()
    code = e2e.main(["--models-root", str(readonly), "--output-json", str(readonly / "report.json")])
    assert code == e2e.EXIT_USAGE


def test_main_returns_usage_for_non_json_output_path(tmp_path: Path):
    code = e2e.main(["--models-root", str(tmp_path / "models"), "--output-json", str(tmp_path / "report.txt")])
    assert code == e2e.EXIT_USAGE


def test_write_json_atomic_replaces_and_leaves_no_temp_file(tmp_path: Path):
    target = tmp_path / "report.json"
    e2e._write_json_atomic(target, {"a": 1})
    e2e._write_json_atomic(target, {"a": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


# ---------------------------------------------------------------------------
# 4. Image validation for preview data URLs
# ---------------------------------------------------------------------------


def test_decode_image_data_url_accepts_real_png_and_reports_dimensions():
    png = _make_png(7, 5)
    assert e2e.decode_image_data_url(_data_url("png", png)) == {
        "format": "png", "width": 7, "height": 5, "bytes": len(png),
    }


@pytest.mark.parametrize(
    "bad_url",
    [None, 42, "data:image/png;base64,", "not-a-data-url", "data:text/plain;base64,aGk=", "data:image/png;base64,!!!"],
)
def test_decode_image_data_url_rejects_non_images(bad_url):
    with pytest.raises(ValueError):
        e2e.decode_image_data_url(bad_url)


def test_decode_image_data_url_rejects_declared_format_mismatch():
    with pytest.raises(ValueError, match="declared"):
        e2e.decode_image_data_url(_data_url("jpeg", _make_png(4, 4)))


def test_decode_image_data_url_rejects_garbage_bytes_declared_as_png():
    with pytest.raises(ValueError, match="not a parseable"):
        e2e.decode_image_data_url(_data_url("png", b"definitely not an image"))


def test_image_dimensions_reads_jpeg_sof_marker():
    # SOI, then a SOF0 segment (length 17, 8-bit, height=480, width=640, 3 components).
    jpeg = b"\xff\xd8" + b"\xff\xc0" + struct.pack(">H", 17) + b"\x08" + struct.pack(">HH", 480, 640) + b"\x03" + b"\x00" * 9
    assert e2e._image_dimensions(jpeg) == ("jpeg", 640, 480)


# ---------------------------------------------------------------------------
# 5. Pure verifier helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [([], True), ([0.0], True), ([0.0, 0.041, 0.083], True), ([0.0, 0.041, 0.041], False), ([0.1, 0.05], False)],
)
def test_is_strictly_increasing(values, expected):
    assert e2e.is_strictly_increasing(values) is expected


def test_build_test_clip_command_encodes_the_frozen_fixture_spec(tmp_path: Path):
    out = tmp_path / "clip.mp4"
    cmd = e2e.build_test_clip_command("ffmpeg", out, audio_source=None)
    joined = " ".join(cmd)
    assert "testsrc2=size=192x128:rate=24" in joined
    idx = cmd.index("-frames:v")
    assert cmd[idx + 1] == "12"
    assert "crop=64:48:64:40" in joined  # real pixelated block region
    assert "sine=frequency=440" in joined  # tone fallback when no speech source
    assert "aac" in cmd and "libx264" in cmd
    assert cmd[-1] == str(out)


def test_build_test_clip_command_uses_speech_source_when_given(tmp_path: Path):
    wav = tmp_path / "speech.wav"
    cmd = e2e.build_test_clip_command("ffmpeg", tmp_path / "c.mp4", audio_source=wav)
    assert str(wav) in cmd
    assert not any("sine=" in part for part in cmd)


# ---------------------------------------------------------------------------
# 6. v2 request builder (uses only the model's advertised settings)
# ---------------------------------------------------------------------------

_FAST_SPAN_DESCRIPTOR = {
    "model_id": "fast.span",
    "supported_scales": [2.0, 4.0],
    "temporal_stability_modes": ["off", "flow_confidence"],
    "detail_levels": ["conservative", "balanced"],
}


def _clip_fixture(tmp_path: Path) -> e2e.ClipFixture:
    return e2e.ClipFixture(
        path=tmp_path / "clip.mp4",
        audio_source="tone",
        source_audio_seconds=0.5,
        frame_count=12,
        width=192,
        height=128,
    )


@pytest.mark.parametrize("case", e2e.V2_MODE_CASES, ids=lambda c: c.mode)
def test_v2_job_body_matches_mode_shape(case, tmp_path: Path):
    body = e2e.build_v2_job_body(
        case,
        clip=_clip_fixture(tmp_path),
        output_root=tmp_path / "out",
        temp_root=tmp_path / "tmp",
        upscale_descriptor=_FAST_SPAN_DESCRIPTOR,
    )
    assert body["mode"] == case.mode
    assert body["source"] == {"kind": "file", "path": str(tmp_path / "clip.mp4")}
    assert (body["restoration_settings"] is not None) is case.restores
    assert (body["upscale"] is not None) is case.upscales
    assert (body["subtitle"] is not None) is case.subtitles
    assert body["output"]["overwrite"] == "reject"
    assert body["output"]["color_policy"] == "sdr_bt709_only"
    if case.restores:
        assert body["restoration_settings"] == {"model_id": "kiyo-v4"}
    if case.upscales:
        assert body["upscale"]["model_id"] == "fast.span"
        assert body["upscale"]["scale"] == {"kind": "factor", "value": 4.0}
        assert body["upscale"]["temporal_stability"] == "off"
        assert body["upscale"]["detail_synthesis"] == "conservative"
    if case.subtitles:
        assert body["subtitle"] == {"checkpoint": "faster-whisper-small", "device": "auto"}


def test_v2_upscale_body_refuses_when_model_does_not_advertise_4x(tmp_path: Path):
    descriptor = dict(_FAST_SPAN_DESCRIPTOR, supported_scales=[2.0])
    with pytest.raises(RuntimeError, match="4.0x"):
        e2e.build_v2_job_body(
            e2e.V2_MODE_CASES[2],
            clip=_clip_fixture(tmp_path),
            output_root=tmp_path / "o",
            temp_root=tmp_path / "t",
            upscale_descriptor=descriptor,
        )


def test_v2_upscale_body_refuses_when_model_is_missing(tmp_path: Path):
    with pytest.raises(RuntimeError, match="not present"):
        e2e.build_v2_job_body(
            e2e.V2_MODE_CASES[2],
            clip=_clip_fixture(tmp_path),
            output_root=tmp_path / "o",
            temp_root=tmp_path / "t",
            upscale_descriptor=None,
        )


# ---------------------------------------------------------------------------
# 7. Real FFmpeg fixture and real ffprobe verifier (GPU-free)
# ---------------------------------------------------------------------------


@needs_ffmpeg
def test_generated_fixture_is_real_media_that_passes_the_verifier(tmp_path: Path):
    clip = e2e.generate_test_clip(tmp_path / "media", ffmpeg=FFMPEG, ffprobe=FFPROBE)
    assert clip.path.is_file() and clip.path.stat().st_size > 0
    assert clip.frame_count == 12
    assert (clip.width, clip.height) == (192, 128)
    assert clip.source_audio_seconds > 0.0

    metrics, problems = e2e.verify_output_media(
        FFPROBE,
        clip.path,
        expected_size=(192, 128),
        source_audio_seconds=clip.source_audio_seconds,
        require_subtitles=False,
    )
    assert problems == [], problems
    assert metrics["frame_count"] == 12
    assert metrics["pts_count"] == 12
    assert metrics["audio_stream_count"] == 1


@needs_ffmpeg
def test_verifier_flags_wrong_dimensions_and_missing_subtitles_on_real_fixture(tmp_path: Path):
    clip = e2e.generate_test_clip(tmp_path / "media", ffmpeg=FFMPEG, ffprobe=FFPROBE)
    _, problems = e2e.verify_output_media(
        FFPROBE,
        clip.path,
        expected_size=(768, 512),
        source_audio_seconds=clip.source_audio_seconds,
        require_subtitles=True,
    )
    assert any("expected 768x512" in p for p in problems)
    assert any("no embedded subtitle stream" in p for p in problems)


@needs_ffmpeg
def test_verifier_flags_audio_duration_drift_beyond_tolerance(tmp_path: Path):
    clip = e2e.generate_test_clip(tmp_path / "media", ffmpeg=FFMPEG, ffprobe=FFPROBE)
    _, problems = e2e.verify_output_media(
        FFPROBE,
        clip.path,
        expected_size=(192, 128),
        source_audio_seconds=clip.source_audio_seconds + 0.5,
        require_subtitles=False,
    )
    assert any("audio duration delta" in p for p in problems)
