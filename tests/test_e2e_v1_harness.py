"""Fast, GPU-free unit and contract tests for scripts/verify_e2e_v1.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = REPO_ROOT / "nirmal-core"
if str(CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(CORE_ROOT))


def _load_verify_e2e_v1():
    script_path = REPO_ROOT / "scripts" / "verify_e2e_v1.py"
    spec = importlib.util.spec_from_file_location("verify_e2e_v1", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


e2e = _load_verify_e2e_v1()


# ---------------------------------------------------------------------------
# 1. CLI argument parser tests
# ---------------------------------------------------------------------------


def test_cli_defaults_skip_ltx_by_default():
    args = e2e.parse_args([])
    assert args.output_json is None
    assert args.work_dir is None
    assert args.skip_ltx is True
    assert args.include_ltx is False
    assert args.keep_work_dir is False


def test_cli_include_ltx_flips_skip_ltx():
    args = e2e.parse_args(["--include-ltx", "--output-json", "temp/report.json", "--work-dir", "temp/work"])
    assert args.include_ltx is True
    assert args.skip_ltx is False
    assert args.output_json == "temp/report.json"
    assert args.work_dir == "temp/work"


def test_cli_explicit_skip_ltx_and_mutual_exclusion():
    args = e2e.parse_args(["--skip-ltx"])
    assert args.skip_ltx is True
    assert args.include_ltx is False

    with pytest.raises(SystemExit) as exc:
        e2e.parse_args(["--skip-ltx", "--include-ltx"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# 2. Report schema & exit-code contract tests
# ---------------------------------------------------------------------------


def _sample_checks(*, fail_spandrel: bool = False, include_ltx: bool = False):
    return [
        e2e.CheckResult(
            name="subtitles_mkv_mux",
            status="passed",
            enabled=True,
            elapsed_seconds=1.25,
            peak_vram_mb=120.5,
            metrics={"video_reencoded": False},
        ),
        e2e.CheckResult(
            name="spandrel_cuda_upscale",
            status="failed" if fail_spandrel else "passed",
            enabled=True,
            elapsed_seconds=2.5,
            fps=14.2,
            peak_vram_mb=170.7,
            error="Simulated failure" if fail_spandrel else None,
        ),
        e2e.CheckResult(
            name="rfdetr_mpegts_smart_skip",
            status="passed",
            enabled=True,
            elapsed_seconds=3.1,
            fps=41.2,
            peak_vram_mb=512.0,
        ),
        e2e.CheckResult(
            name="prior_demosaic_escalation",
            status="passed",
            enabled=True,
            elapsed_seconds=0.04,
        ),
        e2e.CheckResult(
            name="ltx_worker_restoration",
            status="passed" if include_ltx else "skipped",
            enabled=include_ltx,
            elapsed_seconds=180.0 if include_ltx else 0.0,
            skip_reason=None if include_ltx else "Skipped by default",
        ),
    ]


def test_report_schema_valid_when_all_enabled_checks_pass():
    report = e2e.build_report(
        checks=_sample_checks(fail_spandrel=False, include_ltx=False),
        host={"os": "Windows-11", "gpu_name": "RTX 4070"},
        config={"include_ltx": False, "skip_ltx": True},
        total_elapsed_seconds=6.89,
    )
    assert e2e.validate_report_schema(report) == []
    assert report["schema"] == e2e.REPORT_SCHEMA
    assert report["exit_code"] == 0
    assert report["summary"]["overall_status"] == "passed"
    assert report["summary"]["enabled_checks"] == 4
    assert report["summary"]["passed_checks"] == 4
    assert report["summary"]["failed_checks"] == 0
    assert report["summary"]["skipped_checks"] == 1
    assert report["summary"]["peak_vram_mb"] == 512.0


def test_report_exit_code_nonzero_when_any_enabled_check_fails():
    report = e2e.build_report(
        checks=_sample_checks(fail_spandrel=True, include_ltx=False),
        host={"os": "Windows-11"},
        config={"include_ltx": False, "skip_ltx": True},
        total_elapsed_seconds=6.89,
    )
    assert e2e.validate_report_schema(report) == []
    assert report["exit_code"] == 1
    assert report["summary"]["overall_status"] == "failed"
    assert report["summary"]["failed_checks"] == 1


def test_report_exit_code_nonzero_when_enabled_check_is_skipped():
    checks = _sample_checks(fail_spandrel=False, include_ltx=False)
    checks[0] = e2e.CheckResult(
        name="subtitles_mkv_mux",
        status="skipped",
        enabled=True,
        elapsed_seconds=0.1,
        skip_reason="SAPI unavailable",
    )
    report = e2e.build_report(
        checks=checks,
        host={"os": "Windows-11"},
        config={"include_ltx": False, "skip_ltx": True},
        total_elapsed_seconds=5.5,
    )
    assert e2e.validate_report_schema(report) == []
    assert report["summary"]["overall_status"] == "failed"
    assert report["exit_code"] == 1


def test_report_schema_validator_catches_malformed_reports():
    valid = e2e.build_report(
        checks=_sample_checks(),
        host={},
        config={},
        total_elapsed_seconds=1.0,
    )
    broken = dict(valid)
    broken["schema"] = "wrong/99"
    broken["exit_code"] = 99
    broken["checks"] = {"subtitles_mkv_mux": {"name": "wrong", "status": "bogus", "enabled": "yes", "elapsed_seconds": -1}}
    errors = e2e.validate_report_schema(broken)
    assert any("unexpected schema" in err for err in errors)
    assert any("missing check entry" in err for err in errors)
    assert any("invalid status" in err for err in errors)
    assert any("exit_code" in err for err in errors)


# ---------------------------------------------------------------------------
# 3. Prior-Demosaic Rescue + Stage 3 Escalation Gate tests (GPU-free)
# ---------------------------------------------------------------------------


def test_check_4_prior_demosaic_and_calibrated_escalation_passes():
    result = e2e.run_check_4_prior_demosaic_escalation()
    assert result.status == "passed", result.error
    assert result.enabled is True
    assert result.metrics["outside_roi_changed_pixels"] == 0
    assert result.metrics["inside_roi_changed_pixels"] > 0
    assert result.metrics["repeat_blur_sharpness_gain"] == 0.0
    assert result.metrics["reanchor_sharpness_gain"] > 0.10

    steps = result.metrics["escalation_steps"]
    assert len(steps) == 3
    assert steps[0]["action"] == "switch_to_guided_reanchor"
    assert steps[0]["next_rescue_mode"] == "guided_reanchor_ltx"
    assert steps[0]["next_strength"] == 1.15
    assert steps[0]["flagged"] is False

    assert steps[1]["action"] == "increase_strength"
    assert steps[1]["next_rescue_mode"] == "guided_reanchor_ltx"
    assert steps[1]["next_strength"] == 1.25
    assert steps[1]["flagged"] is False

    assert steps[2]["action"] == "flag_for_review"
    assert steps[2]["flagged"] is True
    assert result.metrics["pass_action"] == "none"


def test_check_5_skips_cleanly_when_include_ltx_is_false(tmp_path: Path):
    result = e2e.run_check_5_ltx_worker_restoration(
        tmp_path,
        kukkiri_python=tmp_path / "python.exe",
        kukkiri_models_dir=tmp_path / "models",
        include_ltx=False,
    )
    assert result.status == "skipped"
    assert result.enabled is False
    assert result.skip_reason is not None and "include-ltx" in result.skip_reason


# ---------------------------------------------------------------------------
# 4. Safe path handling tests
# ---------------------------------------------------------------------------


def test_validate_writable_path_rejects_forbidden_readonly_roots(tmp_path: Path):
    readonly_root = tmp_path / "kukkiri_readonly"
    readonly_root.mkdir()
    nested = readonly_root / "models" / "scratch"
    allowed = tmp_path / "nirmal_work"

    resolved = e2e.validate_writable_path(allowed, label="work_dir", forbidden_roots=(readonly_root,))
    assert resolved == allowed.resolve()

    with pytest.raises(e2e.SafePathError, match="forbidden root"):
        e2e.validate_writable_path(readonly_root, label="work_dir", forbidden_roots=(readonly_root,))
    with pytest.raises(e2e.SafePathError, match="forbidden root"):
        e2e.validate_writable_path(nested, label="work_dir", forbidden_roots=(readonly_root,))


def test_validate_writable_path_rejects_empty_control_chars_uris_and_unc():
    for bad in ("", "   ", "bad\x00path", "line\nbreak", "https://example.com/a.json", r"\\server\share\out"):
        with pytest.raises(e2e.SafePathError):
            e2e.validate_writable_path(bad, label="work_dir")


def test_validate_output_json_path_enforces_json_suffix_and_non_directory(tmp_path: Path):
    valid = e2e.validate_output_json_path(tmp_path / "report.json")
    assert valid == (tmp_path / "report.json").resolve()

    with pytest.raises(e2e.SafePathError, match=r"\.json"):
        e2e.validate_output_json_path(tmp_path / "report.txt")

    dir_named_json = tmp_path / "dir.json"
    dir_named_json.mkdir()
    with pytest.raises(e2e.SafePathError, match="directory"):
        e2e.validate_output_json_path(dir_named_json)


def test_main_returns_usage_exit_code_on_unsafe_output_path(tmp_path: Path):
    readonly_root = tmp_path / "ro_models"
    readonly_root.mkdir()
    code = e2e.main(
        [
            "--kukkiri-models-dir",
            str(readonly_root),
            "--output-json",
            str(readonly_root / "bad_report.json"),
        ]
    )
    assert code == e2e.EXIT_USAGE
