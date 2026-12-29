"""Tests for scripts/verify_nirmal.py, the truthful headless verification runner.

Pure tests build fact dictionaries by hand and exercise only the verdict logic. They
never stand in for inference or restoration. The integration tests run the real FFmpeg
and ffprobe binaries, the core's own probes, and the real core server. They assert the
runner never reports the production pipeline as PASS.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "verify_nirmal.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("verify_nirmal", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_nirmal"] = module
    spec.loader.exec_module(module)
    return module


verify = _load_runner()

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
requires_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg and ffprobe are required")


def _facts(*, video=None, audio=None, pyav=None, scanner=None) -> dict:
    """A consistent measurement of the 240-frame, 24 fps, BT.709 fixture, with overrides."""
    fv = {
        "codec_name": "h264", "width": 32, "height": 24, "pix_fmt": "yuv420p", "frame_count": 240,
        "avg_frame_rate": "24/1", "duration_seconds": 10.0, "duration_source": "stream",
        "start_time_seconds": 0.0, "color_primaries": "bt709", "color_transfer": "bt709",
        "color_space": "bt709", "color_range": "tv",
    }
    fv.update(video or {})
    fa = {
        "codec_name": "aac", "sample_rate": 48000, "channels": 1, "duration_seconds": 10.0,
        "duration_source": "stream", "start_time_seconds": 0.0,
    }
    fa.update(audio or {})
    pv = {
        "container": "mov,mp4,m4a,3gp,3g2,mj2", "video_codec": "h264", "width": 32, "height": 24,
        "fps": "24/1", "duration_seconds": 10.0, "frame_count": 240, "pix_fmt": "yuv420p", "bit_depth": 8,
        "color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709", "color_range": "mpeg",
        "audio_stream_count": 1, "color_verdict": {"accepted": True, "reason_code": "sdr_bt709"},
    }
    pv.update(pyav or {})
    sc = {
        "frame_count": 240, "duration_seconds": 10.0, "timeline_source": "ffprobe",
        "variable_frame_rate": False, "timestamp_discontinuity": False, "fallback_reasons": [],
        "video": {"codec_name": "h264", "width": 32, "height": 24, "pixel_format": "yuv420p",
                  "sample_rate": None, "channels": None, "average_frame_rate": "24/1", "frame_count": 240},
        "audio": {"codec_name": "aac", "width": None, "height": None, "pixel_format": None,
                  "sample_rate": 48000, "channels": 1, "average_frame_rate": None, "frame_count": 470},
    }
    sc.update(scanner or {})
    return {
        "path": "fixture.mp4", "bytes": 1, "sha256": "0" * 64,
        "ffprobe": {"format_name": "mp4", "format_duration_seconds": 10.0, "video": fv, "audio": fa},
        "nirmal": {"pyav": pv, "scanner": sc},
    }


def _ready_v2(flag):
    return {"protocol_version": 2, "state": "ready", "http_ready": True, "processing_workers_ready": flag}


def _model_lists(*, verified: bool):
    v1 = {"models": [{"model_id": "kiyo-ltx-v1.2", "verification_state": "verified" if verified else "unverified",
                      "local_available": verified}]}
    v2 = {"models": [{"model_id": "kiyo-ltx-v1.2", "verification_state": "verified" if verified else "unverified",
                      "selectable": False}]}
    return v1, v2


def _readiness(*, flag, verified: bool, status, body):
    v1, v2 = _model_lists(verified=verified)
    return verify.evaluate_processing_readiness(
        v2_health=_ready_v2(flag), v1_models=v1, v2_models=v2, submit_status=status, submit_body=body,
    )


# ---------------------------------------------------------------- readiness verdicts

def test_false_ready_without_verified_artifact_is_fail():
    gate = _readiness(flag=True, verified=False, status=202, body={"job_id": "x"})
    assert gate.status == verify.FAIL
    assert any(f.startswith("false ready") for f in gate.failures)


def test_ready_flag_with_refused_submit_probe_is_fail():
    gate = _readiness(flag=True, verified=True, status=503, body={"error": {"code": "workers_not_ready"}})
    assert gate.status == verify.FAIL
    assert any("false ready" in f and "503" in f for f in gate.failures)


def test_unavailable_processing_is_blocked_not_pass():
    gate = _readiness(flag=False, verified=False, status=503, body={"error": {"code": "workers_not_ready"}})
    assert gate.status == verify.BLOCKED
    assert gate.failures == []


def test_accepted_submit_while_processing_unavailable_is_fail():
    gate = _readiness(flag=False, verified=False, status=202, body={"job_id": "x"})
    assert gate.status == verify.FAIL
    assert "contradiction" in gate.detail


def test_backend_fault_on_submit_is_fail_not_blocked():
    gate = _readiness(flag=False, verified=False, status=500, body={"error": {"code": "internal_error"}})
    assert gate.status == verify.FAIL


def test_missing_ready_flag_is_omitted_fact_fail():
    v1, v2 = _model_lists(verified=False)
    gate = verify.evaluate_processing_readiness(
        v2_health={"protocol_version": 2, "state": "ready", "http_ready": True},
        v1_models=v1, v2_models=v2, submit_status=503, submit_body={"error": {"code": "workers_not_ready"}},
    )
    assert gate.status == verify.FAIL
    assert any("omitted fact" in f for f in gate.failures)


def test_ready_with_evidence_still_not_pass_overall():
    processing = _readiness(flag=True, verified=True, status=202, body={"job_id": "x"})
    assert processing.status == verify.PASS
    e2e = verify.production_e2e_gate(processing)
    assert e2e.status == verify.NOT_RUN
    overall, code = verify.decide([processing, e2e])
    assert (overall, code) == (verify.BLOCKED, verify.EXIT_BLOCKED)


def test_unavailable_processing_exits_nonzero_with_e2e_not_run():
    processing = _readiness(flag=False, verified=False, status=503, body={"error": {"code": "workers_not_ready"}})
    e2e = verify.production_e2e_gate(processing)
    plumbing = verify.Gate("media_fixture_plumbing", verify.PASS, "ok", {"x": 1}, [])
    overall, code = verify.decide([plumbing, processing, e2e])
    assert overall == verify.BLOCKED
    assert code == verify.EXIT_BLOCKED != verify.EXIT_PASS
    assert e2e.facts == {"real_inference_executed": False, "end_to_end_executed": False}


def test_backend_shutdown_with_leftover_child_is_fail():
    gate = verify.evaluate_backend_http(
        ready={"type": "nirmal.server.ready", "protocol_versions": [1, 2], "port": 4000,
               "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c"},
        v1_status=200, v1_health={"state": "ready", "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c", "protocol_version": 1},
        v2_status=200, v2_health={"protocol_version": 2, "state": "ready", "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c", "http_ready": True},
        unauth_status=401,
        shutdown={"shutdown_http_status": 202, "exit_code": 0, "forced_kill": False,
                  "children_before_shutdown": [7], "children_alive_after_shutdown": [7],
                  "process_table_observable": True},
    )
    assert gate.status == verify.FAIL
    assert any("child processes still alive" in f for f in gate.failures)


# ---------------------------------------------------------------- media fact checks

def test_matching_fixture_facts_pass_expected_spec():
    assert verify.check_media_facts(_facts(), require_audio=True, expected=verify.FIXTURE_SPEC) == []


def test_frame_count_mismatch_across_probes_fails():
    failures = verify.check_media_facts(_facts(scanner={"frame_count": 239}), require_audio=True)
    assert any("frame-count mismatch" in f for f in failures)


def test_frame_count_differing_from_expected_fails():
    facts = _facts(video={"frame_count": 239}, scanner={"frame_count": 239}, pyav={"frame_count": 239})
    failures = verify.check_media_facts(facts, require_audio=True, expected=verify.FIXTURE_SPEC)
    assert any("differs from expected 240" in f for f in failures)


def test_av_duration_mismatch_fails():
    failures = verify.check_media_facts(_facts(audio={"duration_seconds": 9.5}), require_audio=True)
    assert any("A/V duration mismatch" in f for f in failures)


def test_av_start_offset_beyond_tolerance_fails():
    failures = verify.check_media_facts(_facts(audio={"start_time_seconds": 0.5}), require_audio=True)
    assert any("A/V start offset" in f for f in failures)


def test_small_av_start_offset_within_tolerance_passes():
    failures = verify.check_media_facts(_facts(video={"start_time_seconds": 0.021}), require_audio=True)
    assert failures == []


def test_omitted_ffprobe_color_tag_fails():
    failures = verify.check_media_facts(_facts(video={"color_transfer": None}), require_audio=True)
    assert "omitted fact: ffprobe video.color_transfer" in failures


@pytest.mark.parametrize("key", verify.VIDEO_REQUIRED)
def test_every_required_ffprobe_video_fact_is_enforced(key):
    failures = verify.check_media_facts(_facts(video={key: None}), require_audio=True)
    assert f"omitted fact: ffprobe video.{key}" in failures


@pytest.mark.parametrize("key", verify.AUDIO_REQUIRED)
def test_every_required_ffprobe_audio_fact_is_enforced(key):
    failures = verify.check_media_facts(_facts(audio={key: None}), require_audio=True)
    assert f"omitted fact: ffprobe audio.{key}" in failures


def test_omitted_core_frame_count_fails():
    failures = verify.check_media_facts(_facts(pyav={"frame_count": None}), require_audio=True)
    assert "omitted fact: core pyav.frame_count" in failures


def test_core_color_primaries_disagreeing_with_ffprobe_fails():
    failures = verify.check_media_facts(_facts(pyav={"color_primaries": "bt2020"}), require_audio=True)
    assert any("color color_primaries mismatch" in f for f in failures)


def test_core_rejecting_sdr_bt709_fixture_fails_expected_spec():
    facts = _facts(pyav={"color_verdict": {"accepted": False, "reason_code": "unknown_color_metadata"}})
    failures = verify.check_media_facts(facts, require_audio=True, expected=verify.FIXTURE_SPEC)
    assert any("rejects the fixture" in f for f in failures)


def test_variable_frame_rate_flag_on_cfr_fixture_fails():
    failures = verify.check_media_facts(_facts(scanner={"variable_frame_rate": True}), require_audio=True)
    assert any("variable frame rate" in f for f in failures)


def test_missing_audio_stream_fails_when_required():
    facts = _facts()
    facts["ffprobe"]["audio"] = None
    assert any("no audio stream" in f for f in verify.check_media_facts(facts, require_audio=True))
    assert verify.check_media_facts(facts, require_audio=False) == []


def test_range_aliases_tv_and_mpeg_agree():
    assert verify._range("tv") == verify._range("mpeg") == "limited"
    assert verify.check_media_facts(_facts(), require_audio=True) == []


def test_passthrough_frame_loss_fails():
    reference = _facts()
    output = _facts(video={"frame_count": 238}, scanner={"frame_count": 238}, pyav={"frame_count": 238})
    failures = verify.check_passthrough(reference, output)
    assert any("passthrough frame count 238" in f for f in failures)


def test_passthrough_color_change_fails():
    reference = _facts()
    output = _facts(video={"color_space": "bt470bg"}, pyav={"color_space": "bt470bg"})
    failures = verify.check_passthrough(reference, output)
    assert any("passthrough color_space" in f for f in failures)


def test_passthrough_duration_within_tolerance_passes():
    # Matches the measured MKV stream copy: container start offset 0.021 s, durations within 0.05 s.
    reference = _facts()
    output = _facts(
        video={"duration_seconds": 9.999, "start_time_seconds": 0.021},
        audio={"duration_seconds": 10.026},
        scanner={"duration_seconds": 10.021}, pyav={"duration_seconds": 10.021},
    )
    assert verify.check_passthrough(reference, output) == []


def test_passthrough_missing_output_stream_fails():
    reference = _facts()
    output = _facts()
    output["ffprobe"]["audio"] = None
    assert any("missing a video or audio stream" in f for f in verify.check_passthrough(reference, output))


# ---------------------------------------------------------------- verdict and report completeness

def test_decide_precedence_fail_over_blocked_over_pass():
    def gate(status, facts):
        return verify.Gate("g", status, "", facts, [])

    assert verify.decide([gate("PASS", {"x": 1})]) == (verify.PASS, verify.EXIT_PASS)
    assert verify.decide([gate("PASS", {"x": 1}), gate("BLOCKED", {})]) == (verify.BLOCKED, verify.EXIT_BLOCKED)
    assert verify.decide([gate("BLOCKED", {}), gate("FAIL", {})]) == (verify.FAIL, verify.EXIT_FAIL)
    assert verify.decide([gate("PASS", {"x": 1}), gate("NOT_RUN", {})]) == (verify.BLOCKED, verify.EXIT_BLOCKED)


def test_report_omitting_a_required_field_is_fail():
    report = {"schema": "s", "generated_utc": "t", "repository": {}, "tools": {}, "fixture": {}, "gates": [],
              "limitations": [], "overall": "PASS", "exit_code": 0}
    failures = verify.report_completeness_failures(report)
    assert "omitted report field: claims" in failures


def test_pass_gate_without_facts_is_completeness_failure():
    report = {"gates": [{"name": "media_fixture_plumbing", "status": "PASS", "facts": {}}]}
    assert any("omitted facts for PASS gate media_fixture_plumbing" in f
               for f in verify.report_completeness_failures(report))


def test_output_inside_repository_is_usage_error():
    with pytest.raises(verify.UsageError):
        verify.validate_output_dir(REPO_ROOT / "scratch-verify-output")


def test_non_empty_output_directory_is_usage_error(tmp_path):
    (tmp_path / "old-run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(verify.UsageError):
        verify.validate_output_dir(tmp_path)


def test_missing_core_interpreter_exits_usage(tmp_path):
    code = verify.main(["--output-dir", str(tmp_path / "run"), "--core-python", str(tmp_path / "missing.exe")])
    assert code == verify.EXIT_USAGE
    assert not (tmp_path / "run" / verify.REPORT_NAME).exists()


def test_refuses_repository_output_without_writing(tmp_path):
    target = REPO_ROOT / "scratch-verify-output-should-not-exist"
    assert verify.main(["--output-dir", str(target), "--core-python", sys.executable]) == verify.EXIT_USAGE
    assert not target.exists()


# ---------------------------------------------------------------- integration: real tools

@requires_ffmpeg
def test_real_fixture_generation_and_probes_agree(tmp_path):
    fixture = tmp_path / "synthetic.mp4"
    verify.generate_fixture(FFMPEG, fixture)
    facts = verify.probe_media_facts(Path(sys.executable), FFPROBE, fixture)
    assert verify.check_media_facts(facts, require_audio=True, expected=verify.FIXTURE_SPEC) == []
    assert facts["ffprobe"]["video"]["frame_count"] == 240
    assert facts["nirmal"]["pyav"]["color_verdict"]["accepted"] is True


@requires_ffmpeg
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known core defect: an MKV stream copy of a CFR fixture is reported as variable frame rate "
        "(scanner _timeline_flags uses exact equality on millisecond timestamps), and PyAV reports no frame "
        "count for MKV. Remove this marker when nirmal-core's probes report these facts correctly."
    ),
)
def test_mkv_passthrough_of_fixture_passes_verification(tmp_path):
    fixture = tmp_path / "synthetic.mp4"
    passthrough = tmp_path / "passthrough.mkv"
    verify.generate_fixture(FFMPEG, fixture)
    verify.remux_passthrough(FFMPEG, fixture, passthrough)
    reference = verify.probe_media_facts(Path(sys.executable), FFPROBE, fixture)
    output = verify.probe_media_facts(Path(sys.executable), FFPROBE, passthrough)
    assert verify.check_passthrough(reference, output) == []


@requires_ffmpeg
def test_runner_on_current_repo_is_never_pass(tmp_path):
    out = tmp_path / "run"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output-dir", str(out), "--core-python", sys.executable],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600, check=False,
    )
    report_path = out / verify.REPORT_NAME
    assert report_path.is_file(), completed.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert completed.returncode != 0
    assert completed.returncode == report["exit_code"]
    assert report["overall"] != verify.PASS
    assert report["claims"]["real_inference_executed"] is False
    gates = {g["name"]: g for g in report["gates"]}
    assert gates["production_e2e"]["status"] == verify.NOT_RUN
    assert gates["processing_readiness"]["status"] != verify.PASS
    assert gates["backend_http"]["status"] == verify.PASS
    assert gates["media_fixture_plumbing"]["status"] == verify.PASS
    assert gates["backend_http"]["facts"]["shutdown"]["exit_code"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
