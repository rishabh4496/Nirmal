from __future__ import annotations

import asyncio
import hashlib
import threading
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nirmal.api import app as app_module
from nirmal.api import preview as preview_api
from nirmal.api.v2_executor import ProductionV2Executor
from nirmal.core import JobStore
from nirmal.core.errors import ValidationFailure

TOKEN = "wave5-test-token"


def _create_v2_job(store: JobStore, root: Path) -> str:
    batch_id = str(uuid4())
    job_id = str(uuid4())
    request = {
        "sources": [{"kind": "file", "path": "C:\\source.mkv"}],
        "mode": "upscale_only",
        "upscale": {"model_id": "fast-model", "segmentation": {"enabled": "auto"}},
        "output": {"output_root": str(root), "temp_root": str(root)},
    }
    store.create_v2_batch(batch_id, request, [{
        "input": "C:\\source.mkv",
        "size_bytes": 10,
        "mtime_ns": 20,
        "state": "queued",
        "job_id": job_id,
        "error": None,
        "output_path": str(root / "source.upscaled.mkv"),
        "probe": None,
    }])
    return job_id


def test_stage_upload_bypasses_default_body_cap_but_other_routes_keep_it() -> None:
    payload = b"x" * (1024 * 1024 + 1)
    headers = [
        (b"host", b"127.0.0.1:45678"),
        (b"authorization", f"Bearer {TOKEN}".encode()),
        (b"content-length", str(len(payload)).encode()),
    ]
    delivered: list[int] = []

    async def invoke(path: str) -> tuple[int, bool]:
        called = False

        async def inner(scope, receive, send) -> None:
            nonlocal called
            called = True
            size = 0
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    break
                size += len(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            delivered.append(size)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        middleware = app_module._SecurityMiddleware(
            inner,
            session_token=TOKEN,
            bound_port=45678,
            allowed_origins=None,
            max_body_bytes=1024,
        )
        messages = iter([
            {"type": "http.request", "body": payload, "more_body": False},
        ])
        responses: list[dict] = []

        async def receive() -> dict:
            return next(messages, {"type": "http.disconnect"})

        async def send(message: dict) -> None:
            responses.append(message)

        await middleware(
            {"type": "http", "method": "POST", "path": path, "headers": headers},
            receive,
            send,
        )
        return next(message["status"] for message in responses if message["type"] == "http.response.start"), called

    stage_status, stage_called = asyncio.run(invoke("/api/v1/preview/stage-upload"))
    other_status, other_called = asyncio.run(invoke("/api/v1/preview/probe"))
    assert stage_status == 200 and stage_called
    assert delivered == [len(payload)]
    assert other_status == 413 and not other_called


def test_stage_upload_stream_overflow_returns_413_and_removes_partial_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "STAGE_UPLOAD_MAX_BYTES", 4)
    monkeypatch.setattr(preview_api, "MAX_STAGED_UPLOAD_BYTES", 4)
    monkeypatch.setattr(preview_api, "resolve_temp_root", lambda: tmp_path)
    port = 45679
    app = FastAPI()
    app.include_router(preview_api.create_preview_router(session_token=TOKEN))
    app.add_middleware(
        app_module._SecurityMiddleware,
        session_token=TOKEN,
        bound_port=port,
        allowed_origins=None,
        max_body_bytes=2,
    )
    with TestClient(app, base_url=f"http://127.0.0.1:{port}") as client:
        response = client.post(
            "/api/v1/preview/stage-upload",
            headers={"Authorization": f"Bearer {TOKEN}", "X-Nirmal-Filename": "clip.mp4"},
            content=iter((b"abc", b"de")),
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    stage_root = tmp_path / "nirmal-studio-staged-uploads"
    assert not list(stage_root.glob(".upload-*.tmp"))
    assert not list(stage_root.glob("upload-*"))


def test_preview_shutdown_releases_warm_session(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(preview_api._WARM_SESSION, "unload", lambda: calls.append("unload") or 0)
    assert preview_api.shutdown_preview_resources() == 0
    assert calls == ["unload"]
    preview_api.start_preview_resources()


def test_preview_subtitle_uses_callable_default_root_when_local_root_is_path(tmp_path, monkeypatch) -> None:
    selected_roots: list[Path] = []

    def fake_run(command, **_kwargs):
        Path(command[-1]).write_bytes(b"audio")
        return SimpleNamespace(returncode=0)

    def fake_generate(_path, **kwargs):
        selected_roots.append(kwargs["model_root"])
        return SimpleNamespace(srt="1\n00:00:00,000 --> 00:00:01,000\nhello\n", source_language="en")

    engine = SimpleNamespace(
        generate_subtitles=fake_generate,
        local_model_root=tmp_path / "path-is-not-callable",
        _default_subtitles_root=lambda: tmp_path / "default-root",
    )
    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(preview_api.subprocess, "run", fake_run)
    monkeypatch.setattr(preview_api.importlib, "import_module", lambda _name: engine)

    text, language = preview_api._preview_subtitle_at(tmp_path / "source.mp4", timestamp_seconds=1.0)
    assert text == "hello"
    assert language == "en"
    assert selected_roots == [tmp_path / "default-root"]


def test_discarded_part_checkpoints_can_be_saved_again(tmp_path) -> None:
    with JobStore(tmp_path / "discard-checkpoint.sqlite3") as store:
        job_id = _create_v2_job(store, tmp_path)
        part = store.create_job_part(
            job_id,
            0,
            0,
            9,
            0,
            9,
            1,
            25,
            0,
            9,
            f".nirmal-parts/{job_id}/part-0000.mp4",
        )
        store.transition_job_part(part["part_id"], "processing")
        store.transition_job_part(part["part_id"], "failed", failure_details={"code": "test"})
        checkpoint_args = {
            "attempt": 1,
            "window_index": 0,
            "window_start": 0,
            "window_end": 9,
            "pts": 9,
            "time_base_num": 1,
            "time_base_den": 25,
            "identity": {"model_id": "first"},
            "output_relpath": f".nirmal-parts/{job_id}/part-0000.mp4",
            "output_sha256": hashlib.sha256(b"first").hexdigest(),
        }
        store.save_upscale_checkpoint(job_id, **checkpoint_args)
        updated = store.save_upscale_checkpoint(
            job_id,
            **{**checkpoint_args, "identity": {"model_id": "second"}, "output_sha256": hashlib.sha256(b"second").hexdigest()},
        )
        assert updated["identity_json"] == '{"model_id":"second"}'
        assert len(store.list_upscale_checkpoints(job_id)) == 1

        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='completed' WHERE job_id=?", (job_id,))
        store.discard_job_parts(job_id, [part["part_id"]])
        assert store.list_upscale_checkpoints(job_id) == []
        store.save_upscale_checkpoint(job_id, **checkpoint_args)
        assert len(store.list_upscale_checkpoints(job_id)) == 1


def test_retry_of_interrupted_part_removes_only_regular_managed_artifact(tmp_path) -> None:
    root = tmp_path / "managed"
    root.mkdir()
    with JobStore(tmp_path / "retry-part.sqlite3") as store:
        job_id = _create_v2_job(store, root)
        relative = Path(".nirmal-parts") / job_id / "part-0000.mp4"
        destination = root / relative
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"orphaned uncommitted artifact")
        part = store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, str(relative))
        store.transition_job_part(part["part_id"], "processing")
        store.transition_job_part(
            part["part_id"],
            "failed",
            failure_details={"code": "interrupted_after_restart"},
        )

        retried = store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, str(relative))
        assert retried["state"] == "queued"
        assert retried["part_id"] == part["part_id"]
        assert not destination.exists()


def test_interrupted_part_retry_refuses_symlink_artifact(tmp_path) -> None:
    root = tmp_path / "managed"
    root.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"preserve")
    with JobStore(tmp_path / "retry-symlink.sqlite3") as store:
        job_id = _create_v2_job(store, root)
        relative = Path(".nirmal-parts") / job_id / "part-0000.mp4"
        destination = root / relative
        destination.parent.mkdir(parents=True)
        try:
            destination.symlink_to(outside)
        except OSError as exc:
            pytest.skip(f"symlink creation unavailable: {exc}")
        part = store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, str(relative))
        store.transition_job_part(part["part_id"], "processing")
        store.transition_job_part(
            part["part_id"],
            "failed",
            failure_details={"code": "interrupted_after_restart"},
        )
        with pytest.raises(ValidationFailure, match="symlinks or reparse points"):
            store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, str(relative))
        assert outside.read_bytes() == b"preserve"


def test_cancelled_executor_coroutine_drains_worker_before_finally() -> None:
    executor = ProductionV2Executor(store=SimpleNamespace())
    stop_event = threading.Event()
    worker_entered = threading.Event()
    worker_release = threading.Event()
    cleanup_ran = threading.Event()

    def blocking_worker() -> None:
        worker_entered.set()
        worker_release.wait(timeout=5)

    async def run() -> None:
        async def protected_job() -> None:
            try:
                await executor._run_worker_thread("job", stop_event, blocking_worker)
            finally:
                cleanup_ran.set()

        task = asyncio.create_task(protected_job())
        assert await asyncio.to_thread(worker_entered.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert stop_event.is_set()
        assert not cleanup_ran.is_set()
        assert "job" in executor._worker_futures
        worker_release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleanup_ran.is_set()
        assert "job" not in executor._worker_futures

    asyncio.run(run())
