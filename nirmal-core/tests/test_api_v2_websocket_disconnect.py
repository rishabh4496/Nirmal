"""Deterministic regression tests for API v2 WebSocket peer disconnects.

These drive the real ``create_app`` ASGI application (security middleware, Starlette
routing, the real ``WebSocket`` wrapper, and a real SQLite ``JobStore``) with a
scripted peer transport. A send on a closed transport raises ``OSError`` from the
ASGI layer; Starlette converts that into ``WebSocketDisconnect``. A peer drop must
end the endpoint quietly, while cancellation must still propagate.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Callable

import pytest

from nirmal.api.app import create_app
from nirmal.core import JobStore

PORT = 43123
TOKEN = "x" * 64
AUTH_FRAME = {"type": "auth", "protocol_version": 2, "token": TOKEN}


def _frame(message: dict[str, Any]) -> dict[str, Any] | None:
    if message.get("type") == "websocket.send":
        return json.loads(message["text"])
    return None


class _PeerTransport:
    """ASGI receive/send pair whose sends fail once the peer has dropped."""

    def __init__(self, *, fail_when: Callable[[dict[str, Any]], bool] | None = None) -> None:
        self._inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._inbox.put_nowait({"type": "websocket.connect"})
        self._fail_when = fail_when or (lambda _message: False)
        self.receives = 0
        self.failed_sends = 0
        self.sent: list[dict[str, Any]] = []

    async def receive(self) -> dict[str, Any]:
        self.receives += 1
        return await self._inbox.get()

    async def send(self, message: dict[str, Any]) -> None:
        if self._fail_when(message):
            self.failed_sends += 1
            raise ConnectionResetError("peer closed the WebSocket transport")
        frame = _frame(message)
        if frame is not None:
            self.sent.append(frame)

    def push_frame(self, frame: dict[str, Any]) -> None:
        self._inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})

    def push_disconnect(self) -> None:
        self._inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})


def _is_frame_type(frame_type: str) -> Callable[[dict[str, Any]], bool]:
    return lambda message: (_frame(message) or {}).get("type") == frame_type


def _is_event_frame(message: dict[str, Any]) -> bool:
    return "batch_seq" in (_frame(message) or {})


def _is_close(message: dict[str, Any]) -> bool:
    return message.get("type") == "websocket.close"


def _make_app(store: JobStore):
    return create_app(
        store=store,
        session_token=TOKEN,
        bound_port=PORT,
        session_id="ws-disconnect-session",
        on_shutdown=lambda: None,
    )


def _start_endpoint(app, transport: _PeerTransport) -> asyncio.Task[None]:
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "scheme": "ws",
        "http_version": "1.1",
        "path": "/api/v2/events",
        "raw_path": b"/api/v2/events",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", f"127.0.0.1:{PORT}".encode("ascii"))],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", PORT),
        "subprotocols": [],
        "state": {},
    }
    return asyncio.create_task(app(scope, transport.receive, transport.send))


async def _wait_until(predicate: Callable[[], bool], *, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("timed out waiting for the WebSocket endpoint")
        await asyncio.sleep(0.002)


async def _authenticate(transport: _PeerTransport) -> None:
    transport.push_frame(AUTH_FRAME)
    await _wait_until(lambda: any(frame.get("type") == "auth.ok" for frame in transport.sent))


def _seed_batch(store: JobStore, tmp_path: Path) -> str:
    """Persist a real v2 batch so the subscription path has events to drain."""
    source = tmp_path / "source.mkv"
    source.write_bytes(b"ws disconnect source")
    output_root = tmp_path / "out"
    output_root.mkdir(exist_ok=True)
    batch_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    final_output = output_root / "source.restored.mkv"
    request = {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "segmentation": {
            "enabled": False,
            "target_part_duration_seconds": 300,
            "hard_cut_snap_tolerance_seconds": 30,
            "keep_parts": True,
        },
        "output": {
            "output_root": str(output_root),
            "temp_root": None,
            "container": "mkv",
            "codec": "h264",
            "quality": "same_as_source",
            "overwrite": "reject",
            "color_policy": "sdr_bt709_only",
        },
    }
    manifest = [{
        "input": str(source),
        "size_bytes": source.stat().st_size,
        "mtime_ns": source.stat().st_mtime_ns,
        "state": "queued",
        "job_id": job_id,
        "error": None,
        "output_path": str(final_output),
        "probe": {
            "width": 16,
            "height": 16,
            "fps_num": 25,
            "fps_den": 1,
            "frame_count": 3,
            "duration_seconds": 3 / 25,
        },
    }]
    store.create_v2_batch(batch_id, request, manifest)
    return batch_id


def test_auth_ok_send_after_peer_drop_ends_endpoint_quietly(tmp_path: Path) -> None:
    async def scenario() -> None:
        with JobStore(tmp_path / "nirmal.sqlite3") as store:
            transport = _PeerTransport(fail_when=_is_frame_type("auth.ok"))
            task = _start_endpoint(_make_app(store), transport)
            transport.push_frame(AUTH_FRAME)
            # The peer dropped before auth.ok could be delivered; the endpoint
            # must return normally instead of leaking WebSocketDisconnect.
            await asyncio.wait_for(task, timeout=2.0)
        assert transport.failed_sends == 1
        assert transport.sent == []

    asyncio.run(scenario())


def test_event_send_after_peer_drop_ends_endpoint_quietly(tmp_path: Path) -> None:
    async def scenario() -> None:
        with JobStore(tmp_path / "nirmal.sqlite3") as store:
            batch_id = _seed_batch(store, tmp_path)
            transport = _PeerTransport(fail_when=_is_event_frame)
            task = _start_endpoint(_make_app(store), transport)
            await _authenticate(transport)
            transport.push_frame({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 0})
            # The first replayed event hits a closed transport inside drain().
            await asyncio.wait_for(task, timeout=2.0)
        assert transport.failed_sends == 1
        assert [frame["type"] for frame in transport.sent] == ["auth.ok"]

    asyncio.run(scenario())


def test_final_close_after_peer_disconnect_returns_quietly(tmp_path: Path) -> None:
    async def scenario() -> None:
        with JobStore(tmp_path / "nirmal.sqlite3") as store:
            transport = _PeerTransport(fail_when=_is_close)
            task = _start_endpoint(_make_app(store), transport)
            await _authenticate(transport)
            transport.push_disconnect()
            # The receive loop exits on disconnect; the final close then hits a
            # closed transport and must be tolerated like the RuntimeError case.
            await asyncio.wait_for(task, timeout=2.0)
        assert transport.failed_sends == 1

    asyncio.run(scenario())


def test_cancellation_while_waiting_for_peer_still_propagates(tmp_path: Path) -> None:
    async def scenario() -> None:
        with JobStore(tmp_path / "nirmal.sqlite3") as store:
            transport = _PeerTransport()
            task = _start_endpoint(_make_app(store), transport)
            await _authenticate(transport)
            # Auth receive plus the post-auth receive: the loop is now awaiting a frame.
            await _wait_until(lambda: transport.receives >= 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert transport.failed_sends == 0

    asyncio.run(scenario())
