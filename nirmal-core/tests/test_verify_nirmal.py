"""Tests for scripts/verify_nirmal.py, the truthful headless verification runner.

Pure tests build fact dictionaries by hand and exercise only the verdict logic. They
never stand in for inference or restoration. The integration tests run the real FFmpeg
and ffprobe binaries, the core's own probes, and the real core server. They assert the
runner never reports the production pipeline as PASS.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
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


@pytest.mark.parametrize(
    ("status", "error_code"),
    [
        (400, "validation_error"),
        (401, "unauthorized"),
        (403, "forbidden"),
        (404, "not_found"),
        (409, "output_collision"),
        (422, "subtitle_already_present"),
        (500, "workers_not_ready"),
        (503, "internal_error"),
        (503, None),
    ],
)
def test_non_503_workers_not_ready_refusal_is_fail_not_blocked(status, error_code):
    body = {"error": {"code": error_code}} if error_code is not None else {"error": {}}
    gate = _readiness(flag=False, verified=False, status=status, body=body)
    assert gate.status == verify.FAIL
    assert gate.failures
    assert "expected 503 workers_not_ready" in gate.detail


def test_restore_only_ready_scopes_v2_upscale_engine_status():
    v1, v2 = _model_lists(verified=True)
    health_no_v2 = {**_ready_v2(True), "available_engine_count": 0}
    gate_no_v2 = verify.evaluate_processing_readiness(
        v2_health=health_no_v2, v1_models=v1, v2_models=v2, submit_status=202, submit_body={"job_id": "x"},
    )
    assert gate_no_v2.status == verify.PASS
    assert gate_no_v2.facts["submit_probe_mode"] == "restore_only"
    assert gate_no_v2.facts["v2_available_engine_count"] == 0
    assert gate_no_v2.facts["v2_upscale_ready"] is False
    assert "restore_only" in gate_no_v2.detail
    assert "v2 upscale engines not ready" in gate_no_v2.detail

    v2_selectable = {"models": [{"model_id": "kiyo-ltx-v1.2", "verification_state": "available", "selectable": True}]}
    health_v2 = {**_ready_v2(True), "available_engine_count": 1}
    gate_v2 = verify.evaluate_processing_readiness(
        v2_health=health_v2, v1_models=v1, v2_models=v2_selectable, submit_status=202, submit_body={"job_id": "x"},
    )
    assert gate_v2.status == verify.PASS
    assert gate_v2.facts["v2_upscale_ready"] is True
    assert "v2 upscale engines selectable: kiyo-ltx-v1.2" in gate_v2.detail


def test_v2_selectable_contradicting_available_engine_count_is_fail():
    v1, _ = _model_lists(verified=True)
    v2_selectable = {"models": [{"model_id": "kiyo-ltx-v1.2", "verification_state": "available", "selectable": True}]}
    health = {**_ready_v2(True), "available_engine_count": 0}
    gate = verify.evaluate_processing_readiness(
        v2_health=health, v1_models=v1, v2_models=v2_selectable, submit_status=202, submit_body={"job_id": "x"},
    )
    assert gate.status == verify.FAIL
    assert any("contradiction" in f and "available_engine_count=0" in f for f in gate.failures)


@pytest.mark.parametrize("bad_count", [True, False, -1, "1", None])
def test_invalid_available_engine_count_is_fail(bad_count):
    v1, v2 = _model_lists(verified=False)
    health = {**_ready_v2(False), "available_engine_count": bad_count}
    gate = verify.evaluate_processing_readiness(
        v2_health=health, v1_models=v1, v2_models=v2, submit_status=503, submit_body={"error": {"code": "workers_not_ready"}},
    )
    assert gate.status == verify.FAIL
    assert any("available_engine_count" in f for f in gate.failures)


@pytest.mark.parametrize("bad_port", [None, True, False, 0, -1, 65536, "8000", 8000.0])
def test_backend_client_rejects_invalid_ports(bad_port):
    with pytest.raises(ValueError):
        verify.BackendClient(bad_port, "secret-token")


@pytest.mark.parametrize(
    ("port", "ready_port"),
    [
        (None, None),
        (True, True),
        (0, 0),
        (65536, 65536),
        ("8000", "8000"),
        (4000, 4001),
    ],
)
def test_run_backend_checks_refuses_invalid_core_port_before_http(tmp_path, monkeypatch, port, ready_port):
    killed = []

    class FakeCore:
        def __init__(self, core_python, data_dir, token, stderr_log):
            self.ready = {
                "type": "nirmal.server.ready", "protocol_version": 2,
                "protocol_versions": [1, 2], "port": ready_port,
                "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c",
            }
            self.port = port
            self.weights_env_present = []

        def kill_tree(self):
            killed.append(True)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("BackendClient must not be constructed for an invalid ready port")

    monkeypatch.setattr(verify, "CoreProcess", FakeCore)
    monkeypatch.setattr(verify, "BackendClient", fail_if_called)
    backend, processing, extra = verify.run_backend_checks(Path(sys.executable), tmp_path, tmp_path / "fx.mp4")
    assert killed == [True]
    assert backend.status == verify.FAIL
    expected_failure = "core port does not match ready line" if verify._valid_port(port) and verify._valid_port(ready_port) else "ready line port is invalid"
    assert expected_failure in backend.failures
    assert processing.status == verify.NOT_RUN
    assert extra["core_stderr_file"].endswith("core-stderr.log")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("type", "other.server.ready"),
        ("protocol_version", 1),
        ("protocol_version", True),
        ("protocol_version", 2.0),
        ("protocol_versions", [2]),
        ("session_id", "not-a-uuid"),
    ],
)
def test_run_backend_checks_refuses_invalid_ready_envelope_before_http(tmp_path, monkeypatch, field, value):
    killed = []
    ready = {
        "type": "nirmal.server.ready", "protocol_version": 2,
        "protocol_versions": [1, 2], "port": 41000,
        "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c",
    }
    ready[field] = value

    class FakeCore:
        def __init__(self, core_python, data_dir, token, stderr_log):
            self.ready = ready
            self.port = 41000
            self.weights_env_present = []

        def kill_tree(self):
            killed.append(True)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("BackendClient must not send an authenticated request for an invalid ready line")

    monkeypatch.setattr(verify, "CoreProcess", FakeCore)
    monkeypatch.setattr(verify, "BackendClient", fail_if_called)
    backend, processing, _ = verify.run_backend_checks(Path(sys.executable), tmp_path, tmp_path / "fx.mp4")
    assert killed == [True]
    assert backend.status == verify.FAIL
    assert any("ready line" in failure for failure in backend.failures)
    assert processing.status == verify.NOT_RUN


@pytest.mark.parametrize("versions", [[True, 2], [1, False], [1, 2.0], (1, 2)])
def test_ready_envelope_rejects_non_integer_protocol_version_entries(versions):
    ready = {
        "type": "nirmal.server.ready", "protocol_version": 2, "protocol_versions": versions,
        "port": 41000, "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c",
    }
    assert "ready line protocol_versions is not [1, 2]" in verify._ready_line_failures(ready)


def test_backend_http_rejects_boolean_ready_port():
    gate = verify.evaluate_backend_http(
        ready={"type": "nirmal.server.ready", "protocol_version": 2, "protocol_versions": [1, 2], "port": True,
               "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c"},
        v1_status=200, v1_health={"state": "ready", "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c", "protocol_version": 1},
        v2_status=200, v2_health={"protocol_version": 2, "state": "ready", "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c", "http_ready": True},
        unauth_status=401,
        shutdown={"shutdown_http_status": 202, "exit_code": 0, "forced_kill": False,
                  "children_before_shutdown": [], "children_alive_after_shutdown": [],
                  "process_table_observable": True},
    )
    assert gate.status == verify.FAIL
    assert "ready line port is invalid" in gate.failures


@pytest.mark.parametrize("protocol_version", [None, 1])
def test_backend_http_requires_v2_ready_protocol_version(protocol_version):
    ready = {
        "type": "nirmal.server.ready", "protocol_versions": [1, 2], "port": 41000,
        "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c",
    }
    if protocol_version is not None:
        ready["protocol_version"] = protocol_version
    gate = verify.evaluate_backend_http(
        ready=ready,
        v1_status=200,
        v1_health={"state": "ready", "session_id": ready["session_id"], "protocol_version": 1},
        v2_status=200,
        v2_health={"protocol_version": 2, "state": "ready", "session_id": ready["session_id"], "http_ready": True},
        unauth_status=401,
        shutdown={"shutdown_http_status": 202, "exit_code": 0, "forced_kill": False,
                  "children_before_shutdown": [], "children_alive_after_shutdown": [],
                  "process_table_observable": True},
    )
    assert gate.status == verify.FAIL
    assert "ready line protocol_version is not 2" in gate.failures


@pytest.mark.parametrize("protocol_version", [True, 2.0])
def test_backend_http_rejects_bool_or_float_protocol_versions(protocol_version):
    ready = {
        "type": "nirmal.server.ready", "protocol_version": 2,
        "protocol_versions": [1, 2], "port": 41000,
        "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c",
    }
    v1_health = {"state": "ready", "session_id": ready["session_id"], "protocol_version": 1}
    v2_health = {
        "protocol_version": protocol_version, "state": "ready",
        "session_id": ready["session_id"], "http_ready": True,
    }
    gate = verify.evaluate_backend_http(
        ready=ready, v1_status=200, v1_health=v1_health, v2_status=200, v2_health=v2_health,
        unauth_status=401,
        shutdown={"shutdown_http_status": 202, "exit_code": 0, "forced_kill": False,
                  "children_before_shutdown": [], "children_alive_after_shutdown": [],
                  "process_table_observable": True},
    )
    assert gate.status == verify.FAIL
    assert any("v2 health does not match" in failure for failure in gate.failures)


@pytest.mark.parametrize("protocol_version", [True, 1.0])
def test_backend_http_rejects_bool_or_float_v1_protocol_versions(protocol_version):
    ready = {
        "type": "nirmal.server.ready", "protocol_version": 2,
        "protocol_versions": [1, 2], "port": 41000,
        "session_id": "66592305-9e47-4e48-b3d1-0a48e467748c",
    }
    v1_health = {"state": "ready", "session_id": ready["session_id"], "protocol_version": protocol_version}
    v2_health = {
        "protocol_version": 2, "state": "ready",
        "session_id": ready["session_id"], "http_ready": True,
    }
    gate = verify.evaluate_backend_http(
        ready=ready, v1_status=200, v1_health=v1_health, v2_status=200, v2_health=v2_health,
        unauth_status=401,
        shutdown={"shutdown_http_status": 202, "exit_code": 0, "forced_kill": False,
                  "children_before_shutdown": [], "children_alive_after_shutdown": [],
                  "process_table_observable": True},
    )
    assert gate.status == verify.FAIL
    assert any("v1 health does not match" in failure for failure in gate.failures)


def test_core_process_startup_failure_persists_redacted_stderr(tmp_path, monkeypatch):
    stderr_log = tmp_path / "logs" / "core-stderr.log"
    secret = "tok-should-not-appear"
    real_popen = subprocess.Popen

    def crashing_popen(args, **kwargs):
        code = (
            "import os, sys; "
            "sys.stderr.write('boom token=' + os.environ.get('NIRMAL_SESSION_TOKEN', '') + '\\n'); "
            "sys.stderr.flush(); sys.exit(9)"
        )
        return real_popen([sys.executable, "-c", code], **{k: v for k, v in kwargs.items() if k != "cwd"})

    monkeypatch.setattr(verify.subprocess, "Popen", crashing_popen)
    with pytest.raises(verify.ToolError) as excinfo:
        verify.CoreProcess(Path(sys.executable), tmp_path / "data", secret, stderr_log)
    msg = str(excinfo.value)
    assert "boom token=[REDACTED]" in msg
    assert secret not in msg
    assert stderr_log.is_file()
    persisted = stderr_log.read_text(encoding="utf-8")
    assert "boom token=[REDACTED]" in persisted
    assert secret not in persisted


def test_stderr_tail_redacts_before_truncating_token():
    core = verify.CoreProcess.__new__(verify.CoreProcess)
    core._token = "session-secret-value-that-crosses-truncation"
    core._stderr = ["x" * 595 + core._token + "tail"]

    tail = core.stderr_tail()

    assert core._token not in tail
    assert "[REDACTED]" in tail


@pytest.mark.skipif(os.name != "nt", reason="Windows taskkill tree cleanup is required")
def test_kill_tree_reaps_descendants_when_parent_already_exited(tmp_path):
    child_pid_file = tmp_path / "orphan-child.pid"
    child_code = "import time; time.sleep(120)"
    parent_code = (
        "import pathlib, subprocess, sys; "
        "child = subprocess.Popen([sys.executable, '-c', " + repr(child_code) + "], "
        "creationflags=0x08000000); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8'); "
        "import time; time.sleep(120)"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code, str(child_pid_file)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=0x08000000,
    )
    child_pid = None
    try:
        deadline = time.monotonic() + 10
        while not child_pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_pid_file.is_file(), "parent did not publish child PID"
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        table = verify.process_table()
        assert table is not None and child_pid in {pid for pid, _parent, _identity in table}
        child_identity = next(identity for pid, _parent, identity in table if pid == child_pid)
        assert child_identity is not None

        core = verify.CoreProcess.__new__(verify.CoreProcess)
        core.proc = parent
        core._known_children = {child_pid: child_identity}
        parent.terminate()
        parent.wait(timeout=10)
        core.kill_tree()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            after = verify.process_table()
            if after is not None and child_pid not in {pid for pid, _parent, _identity in after}:
                break
            time.sleep(0.05)
        assert after is not None
        assert child_pid not in {pid for pid, _parent, _identity in after}, "orphan child survived CoreProcess.kill_tree"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=10)
        if child_pid is not None:
            verify._terminate_process_if_identity_matches(child_pid, locals().get("child_identity"))


@pytest.mark.skipif(os.name != "nt", reason="Windows process-handle identity check is required")
def test_kill_tree_refuses_a_descendant_pid_with_a_different_creation_identity():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=0x08000000,
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=0x08000000,
    )
    try:
        table = verify.process_table()
        assert table is not None
        actual_identity = next(identity for pid, _parent, identity in table if pid == child.pid)
        assert actual_identity is not None
        core = verify.CoreProcess.__new__(verify.CoreProcess)
        core.proc = parent
        core._known_children = {child.pid: actual_identity + 1}
        core.kill_tree()
        assert child.poll() is None, "a mismatched process generation must not be terminated"
    finally:
        for process in (child, parent):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


@pytest.mark.skipif(os.name != "nt", reason="Windows process-handle identity check is required")
def test_kill_tree_does_not_infer_children_from_a_dead_reused_root_pid(monkeypatch):
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=0x08000000,
    )
    root = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=0x08000000,
    )
    try:
        table = verify.process_table()
        assert table is not None
        unrelated_identity = next(identity for pid, _parent, identity in table if pid == unrelated.pid)
        assert unrelated_identity is not None
        root.terminate()
        root.wait(timeout=10)
        monkeypatch.setattr(
            verify, "process_table",
            lambda: [(unrelated.pid, root.pid, unrelated_identity)],
        )
        core = verify.CoreProcess.__new__(verify.CoreProcess)
        core.proc = root
        core._known_children = {}

        core.kill_tree()

        assert unrelated.poll() is None, "a dead or reused root PID must not identify new descendants"
    finally:
        for process in (unrelated, root):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def test_shutdown_does_not_count_a_reused_child_pid_as_the_same_process(tmp_path, monkeypatch):
    tables = iter([
        [(10, 1, 100), (20, 10, 200)],
        [(20, 999, 201)],
    ])
    monkeypatch.setattr(verify, "process_table", lambda: next(tables))

    class FakeProcess:
        pid = 10
        returncode = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    class FakeClient:
        def request(self, method, path):
            return 202, {"state": "shutting_down"}

    core = verify.CoreProcess.__new__(verify.CoreProcess)
    core.proc = FakeProcess()
    core._threads = []
    core._stderr_log = tmp_path / "core-stderr.log"
    core._stderr = []
    core._token = "token"

    shutdown = core.shutdown(FakeClient())

    assert shutdown["children_before_shutdown"] == [20]
    assert shutdown["children_alive_after_shutdown"] == []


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
    assert "restore_only" in e2e.detail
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


@pytest.mark.parametrize("bad_start", [None, True, "not-a-time"])
def test_media_gate_requires_a_valid_video_start_time(bad_start):
    failures = verify.check_media_facts(_facts(video={"start_time_seconds": bad_start}), require_audio=False)
    assert "omitted or invalid fact: ffprobe video.start_time_seconds" in failures


@pytest.mark.parametrize("bad_start", [None, True, "not-a-time"])
def test_media_gate_requires_audio_start_time_when_audio_is_required(bad_start):
    failures = verify.check_media_facts(_facts(audio={"start_time_seconds": bad_start}), require_audio=True)
    assert "omitted or invalid fact: ffprobe audio.start_time_seconds" in failures


def test_media_gate_does_not_require_optional_audio_start_time():
    assert verify.check_media_facts(_facts(audio={"start_time_seconds": None}), require_audio=False) == []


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


def test_missing_pyav_container_frame_count_is_allowed_with_required_scanner_count():
    failures = verify.check_media_facts(_facts(pyav={"frame_count": None}), require_audio=True)
    assert failures == []


def test_omitted_scanner_frame_count_fails():
    failures = verify.check_media_facts(_facts(scanner={"frame_count": None}), require_audio=True)
    assert "omitted fact: core scanner.frame_count" in failures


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


def test_passthrough_codec_and_start_time_mismatches_fail():
    reference = _facts()
    bad_video = _facts(video={"codec_name": "hevc", "start_time_seconds": 0.25})
    v_failures = verify.check_passthrough(reference, bad_video)
    assert any("passthrough codec_name hevc != source h264" in f for f in v_failures)
    assert any("passthrough video start_time_seconds 0.25 != source 0.0" in f for f in v_failures)

    bad_audio = _facts(audio={"codec_name": "opus", "start_time_seconds": 0.25})
    a_failures = verify.check_passthrough(reference, bad_audio)
    assert any("passthrough audio codec_name opus != source aac" in f for f in a_failures)
    assert any("passthrough audio start_time_seconds 0.25 != source 0.0" in f for f in a_failures)


@pytest.mark.parametrize(
    ("side", "stream"),
    [("source", "video"), ("source", "audio"), ("output", "video"), ("output", "audio")],
)
def test_passthrough_omitted_stream_start_time_fails(side, stream):
    reference = _facts()
    output = _facts()
    target = reference if side == "source" else output
    target["ffprobe"][stream]["start_time_seconds"] = None
    failures = verify.check_passthrough(reference, output)
    assert any(f"missing or invalid passthrough {side} {stream} start_time_seconds" in failure for failure in failures)


def test_omitted_fps_and_scanner_video_facts_fail():
    assert "omitted fact: core pyav.fps" in verify.check_media_facts(_facts(pyav={"fps": None}), require_audio=True)
    assert "omitted fact: core scanner.video" in verify.check_media_facts(_facts(scanner={"video": None}), require_audio=True)
    facts_no_scan_fps = _facts()
    facts_no_scan_fps["nirmal"]["scanner"]["video"]["average_frame_rate"] = None
    assert "omitted fact: core scanner.video.average_frame_rate" in verify.check_media_facts(
        facts_no_scan_fps, require_audio=True,
    )


def test_fps_scan_mismatch_reported_even_when_pyav_fps_disagrees():
    facts = _facts(pyav={"fps": "30/1"})
    facts["nirmal"]["scanner"]["video"]["average_frame_rate"] = "25/1"
    failures = verify.check_media_facts(facts, require_audio=True)
    assert any("ffprobe 24 vs core 30" in f for f in failures)
    assert any("ffprobe 24 vs scanner 25" in f for f in failures)


def test_multi_audio_count_from_ffprobe_is_respected():
    raw = {
        "format": {"format_name": "mkv", "duration": "10.0"},
        "streams": [
            {"codec_type": "video", "codec_name": "h264", "width": 32, "height": 24, "pix_fmt": "yuv420p",
             "nb_read_frames": "240", "avg_frame_rate": "24/1", "duration": "10.0", "start_time": "0.0",
             "color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709", "color_range": "tv"},
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 1, "duration": "10.0", "start_time": "0.0"},
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2, "duration": "10.0", "start_time": "0.0"},
        ],
    }
    normalized = verify.normalize_ffprobe(raw, "ffprobe", Path("dual.mkv"))
    assert normalized["audio_stream_count"] == 2

    facts = _facts(pyav={"audio_stream_count": 2})
    facts["ffprobe"]["audio_stream_count"] = 2
    assert verify.check_media_facts(facts, require_audio=True) == []

    mismatch = _facts(pyav={"audio_stream_count": 1})
    mismatch["ffprobe"]["audio_stream_count"] = 2
    assert any("core reports 1 audio streams; ffprobe reports 2" in f for f in verify.check_media_facts(mismatch, require_audio=True))

    omitted = _facts(pyav={"audio_stream_count": 1})
    omitted["ffprobe"]["audio_stream_count"] = None
    assert "omitted fact: ffprobe audio_stream_count" in verify.check_media_facts(omitted, require_audio=True)


def test_parse_args_resolves_dash_prefixed_media_path(tmp_path, monkeypatch):
    dash_file = tmp_path / "-leading-dash.mp4"
    dash_file.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    args = verify.parse_args(["--media=-leading-dash.mp4"])
    assert args.media.is_absolute()
    assert args.media == dash_file.resolve()


def test_ffprobe_facts_resolves_relative_dash_prefixed_path(tmp_path, monkeypatch):
    dash_file = tmp_path / "-leading-dash.mp4"
    dash_file.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        payload = json.dumps({"format": {"format_name": "mp4", "duration": "1.0"}, "streams": []})
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

    monkeypatch.setattr(verify, "_run", fake_run)
    verify.ffprobe_facts("ffprobe", Path("-leading-dash.mp4"))
    assert seen
    assert seen[0][-1] == str(dash_file.resolve())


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
    assert "omitted report field: gates" in failures
    assert "omitted report field: tools" in failures
    assert "omitted report field: limitations" in failures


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
    assert gates["processing_readiness"]["status"] == verify.BLOCKED
    assert gates["processing_readiness"]["facts"]["submit_probe_status"] == 503
    assert gates["processing_readiness"]["facts"]["submit_probe_error_code"] == "workers_not_ready"
    assert gates["backend_http"]["status"] == verify.PASS
    assert gates["media_fixture_plumbing"]["status"] == verify.PASS
    assert gates["backend_http"]["facts"]["shutdown"]["exit_code"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
