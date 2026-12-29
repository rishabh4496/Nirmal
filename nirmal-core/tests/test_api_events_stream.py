from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import pytest
from starlette.websockets import WebSocketDisconnect

from nirmal.api import app as api_app
from nirmal.api.app import create_app
from nirmal.core import EventType, JobCreateRequest, JobSettings, JobStore, WholeSelection


class _Socket:
    def __init__(self, *, slow_events: bool = False) -> None:
        self.incoming: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []
        self.sent_changed = asyncio.Event()
        self.receive_started = 0
        self.receive_cancelled = 0
        self.slow_events = slow_events
        self.closed_code: int | None = None

    async def accept(self) -> None:
        return None

    async def receive_json(self) -> Any:
        self.receive_started += 1
        try:
            value = await self.incoming.get()
            if value is None:
                raise WebSocketDisconnect(code=1000)
            return value
        except asyncio.CancelledError:
            self.receive_cancelled += 1
            raise

    async def send_json(self, message: dict[str, Any]) -> None:
        if self.slow_events and message.get("type") == "log":
            await asyncio.sleep(0.001)
        self.sent.append(message)
        self.sent_changed.set()

    async def close(self, code: int = 1000) -> None:
        self.closed_code = code

    async def push(self, value: Any) -> None:
        await self.incoming.put(value)


def _new_job(store: JobStore, tmp_path: Path) -> str:
    source = tmp_path / f"source-{uuid.uuid4()}.mkv"
    source.write_bytes(b"stream test source")
    weights = tmp_path / "weights"
    output = tmp_path / "output"
    weights.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    request = JobCreateRequest(
        input=str(source),
        output=str(output / f"out-{uuid.uuid4()}.mkv"),
        selection=WholeSelection(kind="whole"),
        settings=JobSettings(weights_root=str(weights), output_root=str(output)),
    )
    return store.create_job(request).job_id


def _event_endpoint(app):
    return next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/v1/events")


async def _wait_for(socket: _Socket, predicate, *, start: int = 0, timeout: float = 2.0) -> list[dict[str, Any]]:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        matches = [message for message in socket.sent[start:] if predicate(message)]
        if matches:
            return matches
        await asyncio.sleep(0.002)
    raise AssertionError(f"timed out waiting for WebSocket message; received {socket.sent[start:]!r}")


async def _connect(endpoint, socket: _Socket) -> asyncio.Task[None]:
    task = asyncio.create_task(endpoint(socket))
    await socket.push({"type": "auth", "protocol_version": 1, "token": "x" * 64})
    await _wait_for(socket, lambda item: item.get("type") == "auth.ok")
    return task


async def _disconnect(socket: _Socket, task: asyncio.Task[None]) -> None:
    await socket.push(None)
    await asyncio.wait_for(task, timeout=2.0)


def _make_app(store: JobStore):
    return create_app(
        store=store,
        session_token="x" * 64,
        bound_port=43123,
        session_id="events-test-session",
        on_shutdown=lambda: None,
    )


def test_multi_job_subscription_is_validated_before_any_replay(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        valid_job_id = _new_job(store, tmp_path)
        store.append_event(valid_job_id, EventType.LOG, {"message": "stored before subscribe"})
        app = _make_app(store)
        socket = _Socket()

        async def run() -> None:
            task = await _connect(_event_endpoint(app), socket)
            await socket.push({
                "type": "subscribe",
                "job_ids": [valid_job_id, str(uuid.uuid4())],
                "after_seq": 0,
            })
            errors = await _wait_for(socket, lambda item: item.get("error", {}).get("code") == "not_found")
            assert errors
            assert [message.get("type") for message in socket.sent] == ["auth.ok", "error"]
            assert errors[-1]["protocol_version"] == 1
            await _disconnect(socket, task)

        asyncio.run(run())
    finally:
        store.close()


def test_contiguous_replay_does_not_emit_colliding_snapshot(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _new_job(store, tmp_path)
        for index in range(3):
            store.append_event(job_id, EventType.LOG, {"message": f"history-{index}"})
        app = _make_app(store)
        socket = _Socket()

        async def run() -> None:
            task = await _connect(_event_endpoint(app), socket)
            await socket.push({"type": "subscribe", "job_ids": [job_id], "after_seq": 0})
            await _wait_for(socket, lambda item: item.get("seq") == 3)
            frames = [item for item in socket.sent if item.get("job_id") == job_id]
            assert [item["seq"] for item in frames] == [1, 2, 3]
            assert [item["type"] for item in frames] == ["log", "log", "log"]
            await _disconnect(socket, task)

        asyncio.run(run())
    finally:
        store.close()


def test_gap_recovery_emits_snapshot_without_replaying_its_sequence(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _new_job(store, tmp_path)
        for index in range(3):
            store.append_event(job_id, EventType.LOG, {"message": f"history-{index}"})
        with store._lock:
            store._require_connection().execute("DELETE FROM events WHERE job_id=? AND seq < 3", (job_id,))
        app = _make_app(store)
        socket = _Socket()

        async def run() -> None:
            task = await _connect(_event_endpoint(app), socket)
            await socket.push({"type": "subscribe", "job_ids": [job_id], "after_seq": 0})
            snapshots = await _wait_for(socket, lambda item: item.get("type") == "job.snapshot")
            frames = [item for item in socket.sent if item.get("job_id") == job_id]
            assert len(frames) == 1
            assert frames[0] is snapshots[0]
            assert frames[0]["seq"] == 3
            assert frames[0]["data"]["event_cursor"] == 3
            await _disconnect(socket, task)

        asyncio.run(run())
    finally:
        store.close()


def test_unsubscribed_job_events_are_ignored_without_cancelling_receive(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        subscribed_job_id = _new_job(store, tmp_path)
        other_job_id = _new_job(store, tmp_path)
        socket = _Socket()
        app = _make_app(store)

        async def run() -> None:
            task = await _connect(_event_endpoint(app), socket)
            await socket.push({"type": "subscribe", "job_ids": [subscribed_job_id], "after_seq": 0})
            await _wait_for(socket, lambda item: item.get("type") == "job.snapshot")
            before = len(socket.sent)
            for index in range(api_app.WS_QUEUE_SIZE + 4):
                store.append_event(other_job_id, EventType.LOG, {"message": f"other-{index}"})
            await asyncio.sleep(0.05)
            assert len(socket.sent) == before
            assert socket.receive_cancelled == 0
            store.append_event(subscribed_job_id, EventType.LOG, {"message": "subscribed"})
            events = await _wait_for(socket, lambda item: item.get("type") == "log" and item.get("job_id") == subscribed_job_id)
            assert events[-1]["data"]["message"] == "subscribed"
            assert socket.receive_cancelled == 0
            await _disconnect(socket, task)

        asyncio.run(run())
    finally:
        store.close()


def test_queue_overflow_replays_once_and_clears_stale_notifications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_app, "WS_QUEUE_SIZE", 2)
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.initialize()
    try:
        job_id = _new_job(store, tmp_path)
        socket = _Socket(slow_events=True)
        app = _make_app(store)
        event_count = 32

        async def run() -> None:
            task = await _connect(_event_endpoint(app), socket)
            await socket.push({"type": "subscribe", "job_ids": [job_id], "after_seq": 0})
            await _wait_for(socket, lambda item: item.get("type") == "job.snapshot")
            await asyncio.gather(*(
                asyncio.to_thread(store.append_event, job_id, EventType.LOG, {"index": index})
                for index in range(event_count)
            ))
            logs = await _wait_for(
                socket,
                lambda item: item.get("type") == "log" and item.get("job_id") == job_id,
                timeout=5.0,
            )
            while len([item for item in socket.sent if item.get("type") == "log" and item.get("job_id") == job_id]) < event_count:
                await asyncio.sleep(0.002)
            events = [item for item in socket.sent if item.get("type") == "log" and item.get("job_id") == job_id]
            assert len(events) == event_count
            assert [item["seq"] for item in events] == list(range(1, event_count + 1))
            assert socket.receive_cancelled == 0
            await _disconnect(socket, task)

        asyncio.run(run())
    finally:
        store.close()

