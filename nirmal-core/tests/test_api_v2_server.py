from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import threading
from pathlib import Path

import httpx
import pytest
import websockets
from websockets.exceptions import ConnectionClosedError

PYTHON = Path(r"C:\Users\rishr\.t3\venvs\nirmal-upscale-py312\Scripts\python.exe")
TOKEN = "server-test-token-abcdefghijklmnopqrstuvwxyz0123456789"


def _read_first_line(process: subprocess.Popen[str]) -> str:
    result: queue.Queue[str] = queue.Queue()
    reader = threading.Thread(target=lambda: result.put(process.stdout.readline() if process.stdout else ""), daemon=True)
    reader.start()
    try:
        return result.get(timeout=20)
    except queue.Empty:
        raise AssertionError("server did not write NIRMAL_READY within 20 seconds") from None


def _server(tmp_path: Path, protocol_version: int) -> subprocess.Popen[str]:
    root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root / "nirmal-core") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["NIRMAL_SESSION_TOKEN"] = TOKEN
    return subprocess.Popen(
        [str(PYTHON), "-m", "nirmal.api.server", "--host", "127.0.0.1", "--port", "0", "--protocol-version", str(protocol_version), "--data-dir", str(tmp_path)],
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


async def _socket_auth(port: int, path: str, version: int, *, expected_success: bool) -> None:
    async with websockets.connect(f"ws://127.0.0.1:{port}{path}", proxy=None, open_timeout=5) as socket:
        await socket.send(json.dumps({"type": "auth", "protocol_version": version, "token": TOKEN}))
        if expected_success:
            response = json.loads(await asyncio.wait_for(socket.recv(), timeout=3))
            assert response["type"] == "auth.ok"
        else:
            with pytest.raises(ConnectionClosedError) as closed:
                await asyncio.wait_for(socket.recv(), timeout=3)
            assert closed.value.code == 1008


@pytest.mark.parametrize("protocol_version", [1, 2])
def test_real_server_ready_health_and_websocket_protocol_families(tmp_path, protocol_version):
    process = _server(tmp_path, protocol_version)
    try:
        ready_line = _read_first_line(process)
        assert ready_line.startswith("NIRMAL_READY ")
        ready = json.loads(ready_line.removeprefix("NIRMAL_READY "))
        assert ready["type"] == "nirmal.server.ready"
        assert ready["protocol_version"] == protocol_version
        assert ready["protocol_versions"] == [1, 2]
        assert set(ready) == {"type", "protocol_version", "protocol_versions", "port", "session_id"}
        port = ready["port"]
        assert isinstance(port, int) and 0 < port < 65536

        headers = {"Authorization": f"Bearer {TOKEN}"}
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=headers, timeout=5) as client:
            assert client.get("/api/v1/health").json()["protocol_version"] == 1
            assert client.get("/api/v2/health").json()["protocol_version"] == 2

        asyncio.run(_socket_auth(port, "/api/v1/events", 1, expected_success=True))
        asyncio.run(_socket_auth(port, "/api/v2/events", 2, expected_success=True))
        asyncio.run(_socket_auth(port, "/api/v1/events", 2, expected_success=False))
        asyncio.run(_socket_auth(port, "/api/v2/events", 1, expected_success=False))
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()
