"""Startup handshake gate: protocol 1 and 2 are accepted, anything else is rejected.

These tests launch the real ``nirmal.api.server`` entry point as a subprocess. They
check the NIRMAL_READY line against the fields the Studio Tauri parser requires
(``core_runtime.rs::parse_ready_line``): type, protocol_version equal to the requested
value, a non-zero port, and a UUID session_id. They also check that the session_id
and port match what the authenticated v1 and v2 health endpoints report.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import httpx
import pytest

TOKEN = "handshake-gate-token-abcdefghijklmnopqrstuvwxyz0123456789"
ROOT = Path(__file__).resolve().parents[2]


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "nirmal-core") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["NIRMAL_SESSION_TOKEN"] = TOKEN
    return environment


def _launch(tmp_path: Path, *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-m", "nirmal.api.server", "--host", "127.0.0.1", *args, "--data-dir", str(tmp_path)],
        cwd=ROOT,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


def _first_stdout_line(process: subprocess.Popen[str]) -> str:
    result: queue.Queue[str] = queue.Queue()
    threading.Thread(
        target=lambda: result.put(process.stdout.readline() if process.stdout else ""),
        daemon=True,
    ).start()
    try:
        return result.get(timeout=20)
    except queue.Empty:
        raise AssertionError("server did not write a first stdout line within 20 seconds") from None


def _stop(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    for stream in (process.stdout, process.stderr):
        if stream:
            stream.close()


@pytest.mark.parametrize("protocol_version", [1, 2])
def test_ready_line_accepts_protocol_and_matches_health_session_and_port(tmp_path, protocol_version):
    process = _launch(tmp_path, "--port", "0", "--protocol-version", str(protocol_version))
    try:
        line = _first_stdout_line(process)
        assert line.startswith("NIRMAL_READY ")
        ready = json.loads(line.removeprefix("NIRMAL_READY "))

        # Fields the Studio ReadyHandshake requires; no others are enforced there.
        assert ready["type"] == "nirmal.server.ready"
        assert ready["protocol_version"] == protocol_version
        assert isinstance(ready["port"], int) and 0 < ready["port"] < 65536
        assert str(uuid.UUID(ready["session_id"])) == ready["session_id"]
        assert ready["protocol_versions"] == [1, 2]

        headers = {"Authorization": f"Bearer {TOKEN}"}
        with httpx.Client(base_url=f"http://127.0.0.1:{ready['port']}", headers=headers, timeout=5) as client:
            v1 = client.get("/api/v1/health")
            v2 = client.get("/api/v2/health")
        assert v1.status_code == 200 and v2.status_code == 200
        assert v1.json()["protocol_version"] == 1
        assert v2.json()["protocol_version"] == 2
        assert v1.json()["session_id"] == ready["session_id"]
        assert v2.json()["session_id"] == ready["session_id"]
    finally:
        _stop(process)


@pytest.mark.parametrize("bad_version", ["0", "3", "-1", "2.0"])
def test_invalid_protocol_version_is_rejected_before_ready(tmp_path, bad_version):
    process = _launch(tmp_path, "--port", "0", "--protocol-version", bad_version)
    try:
        exit_code = process.wait(timeout=20)
        stdout = process.stdout.read() if process.stdout else ""
        stderr = process.stderr.read() if process.stderr else ""
        assert exit_code != 0
        assert "NIRMAL_READY" not in stdout
        assert "Unsupported protocol version." in stderr or "invalid int value" in stderr
    finally:
        _stop(process)
