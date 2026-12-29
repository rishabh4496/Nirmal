"""Bootstrap smoke check for an isolated Nirmal core Python 3.12 environment.

Starts ``python -m nirmal.api.server`` the same way Tauri's ``core_runtime.rs`` does,
verifies the readiness handshake, loopback authentication, capabilities/models honesty
(no verified weights, no bundled AI/CUDA stack unless installed), clean shutdown, and
secret hygiene. Does not submit media jobs or perform inference.

Usage: <venv>\\Scripts\\python.exe scripts\\smoke_core_bootstrap.py
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import nirmal

READY = "NIRMAL_READY "


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-check the isolated Nirmal core server.")
    parser.add_argument(
        "--expect-core-only",
        action="store_true",
        help="Fail if torch or tensorrt is unexpectedly importable in this isolated venv.",
    )
    args = parser.parse_args()

    passed = 0
    failures: list[str] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        nonlocal passed
        if ok:
            passed += 1
            print(f"PASS  {name}")
        else:
            failures.append(name)
            print(f"FAIL  {name}  -> {detail!r}")

    with tempfile.TemporaryDirectory(prefix="nirmal-bootstrap-smoke-") as tmp:
        data_dir = Path(tmp) / "data"
        token = secrets.token_urlsafe(32)
        env = dict(os.environ, NIRMAL_SESSION_TOKEN=token, PYTHONUNBUFFERED="1")
        for key in ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_WEIGHTS_ROOTS", "NIRMAL_ALLOWED_ORIGIN"):
            env.pop(key, None)

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "nirmal.api.server",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--protocol-version",
                "1",
                "--data-dir",
                str(data_dir),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        stdout: list[str] = []
        stderr: list[str] = []
        ready_event = threading.Event()

        def reader(stream, sink: list[str], is_stdout: bool) -> None:
            for line in stream:
                sink.append(line)
                if is_stdout:
                    ready_event.set()
            if is_stdout:
                ready_event.set()

        t_out = threading.Thread(target=reader, args=(proc.stdout, stdout, True), daemon=True)
        t_err = threading.Thread(target=reader, args=(proc.stderr, stderr, False), daemon=True)
        t_out.start()
        t_err.start()

        try:
            if not ready_event.wait(20) or not stdout:
                proc.kill()
                redacted_stderr = "".join(stderr).replace(token, "<redacted>")
                print("FAIL  server emitted no ready line:\n" + redacted_stderr, file=sys.stderr)
                return 1

            ready_line = stdout[0].rstrip("\r\n")
            check("ready prefix present", ready_line.startswith(READY), ready_line.replace(token, "<redacted>"))
            ready = None
            try:
                parsed = json.loads(ready_line.removeprefix(READY))
                if isinstance(parsed, dict):
                    ready = parsed
            except (ValueError, TypeError):
                ready = None

            port_num = None
            session_id = ""
            session_uuid = None
            if ready is not None:
                raw_port = ready.get("port", 0)
                if not isinstance(raw_port, bool):
                    try:
                        port_num = int(raw_port)
                    except (ValueError, TypeError):
                        port_num = None
                raw_session = ready.get("session_id", "")
                if isinstance(raw_session, str):
                    session_id = raw_session
                    try:
                        session_uuid = uuid.UUID(session_id)
                    except (ValueError, TypeError, AttributeError):
                        session_uuid = None

            ready_ok = (
                ready is not None
                and ready.get("type") == "nirmal.server.ready"
                and ready.get("protocol_version") == 1
                and port_num is not None
                and 1 <= port_num <= 65535
                and session_uuid is not None
                and session_uuid.version == 4
                and (
                    "protocol_versions" not in ready
                    or (isinstance(ready["protocol_versions"], list) and 1 in ready["protocol_versions"])
                )
            )
            check("ready payload valid", ready_ok, ready if ready is not None else ready_line.replace(token, "<redacted>"))
            if not ready_ok or port_num is None:
                proc.kill()
                proc.wait(5)
                print(f"\n{passed} passed, {len(failures)} failed: " + "; ".join(failures))
                return 1

            def req(path: str, method: str = "GET", auth: bool = True, headers: dict[str, str] | None = None):
                send = {"Content-Type": "application/json"}
                if auth:
                    send["Authorization"] = f"Bearer {token}"
                send.update(headers or {})
                conn = http.client.HTTPConnection("127.0.0.1", port_num, timeout=15)
                try:
                    conn.request(method, "/api/v1" + path, headers=send)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if not raw:
                        return resp.status, None
                    try:
                        return resp.status, json.loads(raw)
                    except (ValueError, UnicodeDecodeError) as exc:
                        return resp.status, {
                            "_invalid_json": raw.decode("utf-8", errors="replace").replace(token, "<redacted>"),
                            "_error": str(exc),
                        }
                finally:
                    conn.close()

            status, health = req("/health")
            check(
                "authenticated health returns ready",
                status == 200
                and health == {
                    "protocol_version": 1,
                    "session_id": session_id,
                    "state": "ready",
                    "core_version": nirmal.__version__,
                },
                (status, health),
            )
            check("unauthenticated health is 401", req("/health", auth=False)[0] == 401)
            check("foreign Origin rejected", 400 <= req("/health", headers={"Origin": "https://evil.example"})[0] < 500)
            check("foreign Host rejected", 400 <= req("/health", headers={"Host": "evil.example"})[0] < 500)

            status, caps = req("/capabilities")
            check("capabilities responds 200", status == 200 and isinstance(caps, dict), (status, caps))
            if args.expect_core_only and isinstance(caps, dict):
                backends = caps.get("optional_backends") or {}
                for pkg in ("torch", "tensorrt"):
                    entry = backends.get(pkg) or {}
                    check(f"core-only env omits {pkg}", entry.get("installed") is False, entry)

            status, models = req("/models")
            listed = models.get("models") if isinstance(models, dict) else models
            check("models list responds 200", status == 200 and isinstance(listed, list) and len(listed) > 0, (status, models))
            check(
                "no model claims verification without weights",
                isinstance(listed, list) and not any(m.get("verification_state") == "verified" for m in listed),
                listed,
            )

            started = time.monotonic()
            shut_status, _ = req("/shutdown", method="POST")
            try:
                exit_code = proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                exit_code = None
            elapsed = time.monotonic() - started
            t_out.join(5)
            t_err.join(5)
            check("clean shutdown under 5s", shut_status == 202 and exit_code == 0 and elapsed < 5.0, (shut_status, exit_code, elapsed))
            check("stdout emitted exactly one line", len(stdout) == 1, stdout)
            check("sqlite database created in data-dir", (data_dir / "nirmal.sqlite3").is_file(), list(data_dir.iterdir()) if data_dir.exists() else [])

            stored = b"".join(p.read_bytes() for p in data_dir.rglob("*") if p.is_file())
            logs = "".join(stdout + stderr)
            check("session token absent from logs and data files", token not in logs and token.encode() not in stored)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(5)

    print(f"\n{passed} passed, {len(failures)} failed" + (": " + "; ".join(failures) if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
