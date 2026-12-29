"""Real-server API v2 integration verification without mocked inference.

Every test here drives the real production server entry point as a subprocess and
uses the real SQLite JobStore, HTTP middleware, routes, and WebSocket endpoint.
There is no fake worker and no mocked inference:

* Readiness, model selectability, and denied submissions are verified against the
  production defaults (``processing_workers_ready=false``, zero available engines).
* Event, cursor, stop, and partial-output contracts use explicitly labeled
  store-seeded protocol fixtures and real PyAV media fixtures. Direct store updates
  only record runner states that no worker currently produces; they do not claim a
  successful inference run.
* True GPU/worker inference remains gated until a verified model artifact and a
  real processing worker exist.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import av
import httpx
import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from nirmal.core import ConflictError, JobStore, ValidationFailure
from scripts import smoke_api_v2

ROOT = Path(__file__).resolve().parents[2]
NIRMAL_CORE = Path(__file__).resolve().parents[1]
TOKEN = "api-v2-integration-token-0123456789abcdefghijklmnopqrstuvwxyz"
RESTART_TOKEN = "api-v2-restart-token-0123456789abcdefghijklmnopqrstuvwxyz"
UNVERIFIED_MODEL_ID = "fast.realesrgan-x4plus"
V2_EVENT_KEYS = {
    "protocol_version",
    "batch_id",
    "job_id",
    "seq",
    "job_seq",
    "batch_seq",
    "at",
    "type",
    "data",
}


class V2Server:
    """A real ``python -m nirmal.api.server --protocol-version 2`` subprocess."""

    def __init__(self, data_dir: Path, *, token: str = TOKEN) -> None:
        self.data_dir = Path(data_dir)
        self.token = token
        self.db_path = self.data_dir / "nirmal.sqlite3"
        self.process: subprocess.Popen[str] | None = None
        self.stdout: list[str] = []
        self.stderr: list[str] = []
        self.ready: dict[str, Any] = {}
        self.port: int = 0
        self.session_id: str = ""
        self._stdout_ready = threading.Event()
        self._readers: list[threading.Thread] = []

    def start(self) -> "V2Server":
        env = os.environ.copy()
        env["PYTHONPATH"] = str(NIRMAL_CORE) + os.pathsep + env.get("PYTHONPATH", "")
        env["NIRMAL_SESSION_TOKEN"] = self.token
        for name in ("KUKKIRI_WEIGHTS_ROOT", "NIRMAL_WEIGHTS_ROOTS", "NIRMAL_ALLOWED_ORIGIN"):
            env.pop(name, None)
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "nirmal.api.server",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--protocol-version",
                "2",
                "--data-dir",
                str(self.data_dir),
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            assert self.process.stdout is not None and self.process.stderr is not None

            def read_stdout() -> None:
                assert self.process is not None and self.process.stdout is not None
                for line in self.process.stdout:
                    self.stdout.append(line)
                    self._stdout_ready.set()
                self._stdout_ready.set()

            def read_stderr() -> None:
                assert self.process is not None and self.process.stderr is not None
                for line in self.process.stderr:
                    self.stderr.append(line)

            self._readers = [
                threading.Thread(target=read_stdout, daemon=True),
                threading.Thread(target=read_stderr, daemon=True),
            ]
            for reader in self._readers:
                reader.start()
            if not self._stdout_ready.wait(20) or not self.stdout:
                raise AssertionError(
                    "server did not write NIRMAL_READY within 20 seconds:\n" + "".join(self.stderr)
                )
            line = self.stdout[0].rstrip("\r\n")
            assert line.startswith("NIRMAL_READY "), line
            self.ready = json.loads(line.removeprefix("NIRMAL_READY "))
            assert self.ready["type"] == "nirmal.server.ready"
            assert self.ready["protocol_version"] == 2
            assert self.ready["protocol_versions"] == [1, 2]
            self.port = int(self.ready["port"])
            self.session_id = str(self.ready["session_id"])
            assert 0 < self.port < 65536
            assert str(uuid.UUID(self.session_id)) == self.session_id
            return self
        except BaseException:
            try:
                self.stop(graceful=False)
            except BaseException:
                # Cleanup must not replace the startup failure that caused it.
                pass
            raise

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/api/v2/events"

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, headers=self.auth_headers, timeout=10, trust_env=False)

    def log_text(self) -> str:
        return "".join(self.stdout + self.stderr)

    def stop(self, *, graceful: bool = True) -> None:
        process = self.process
        try:
            if process is not None:
                try:
                    running = process.poll() is None
                except Exception:
                    running = True
                if running and graceful:
                    try:
                        httpx.post(
                            f"{self.base_url}/api/v1/shutdown",
                            headers=self.auth_headers,
                            timeout=3,
                            trust_env=False,
                        )
                    except Exception:
                        pass
                    try:
                        process.wait(timeout=8)
                    except Exception:
                        pass
                    try:
                        running = process.poll() is None
                    except Exception:
                        running = True
                if running:
                    try:
                        process.terminate()
                    except Exception:
                        try:
                            process.kill()
                        except Exception:
                            pass
                    try:
                        process.wait(timeout=5)
                    except Exception:
                        try:
                            process.kill()
                        except Exception:
                            pass
                        try:
                            process.wait(timeout=5)
                        except Exception:
                            pass
        finally:
            for reader in self._readers:
                # join() raises RuntimeError for a Thread whose start() failed.
                if reader.ident is None:
                    continue
                try:
                    reader.join(timeout=2)
                except Exception:
                    pass
            if process is not None:
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            self._readers = []

    def __enter__(self) -> "V2Server":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class _CleanupStream(io.StringIO):
    def __init__(self, value: str = "", *, fail_close: bool = False) -> None:
        super().__init__(value)
        self.fail_close = fail_close
        self.close_attempted = False

    def close(self) -> None:
        self.close_attempted = True
        if self.fail_close:
            raise OSError("stream close failed")
        super().close()


class _StartupFailureProcess:
    def __init__(self) -> None:
        self.stdout = _CleanupStream("NIRMAL_READY {\n")
        self.stderr = _CleanupStream()

    def poll(self) -> int:
        return 0


class _TerminateFailureProcess:
    def __init__(self) -> None:
        self.stdout = _CleanupStream(fail_close=True)
        self.stderr = _CleanupStream()
        self.returncode: int | None = None
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1
        raise OSError("terminate failed")

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = 0

    def wait(self, *, timeout: float) -> int:
        self.wait_calls += 1
        return self.returncode or 0


@pytest.mark.parametrize("server_cls", [V2Server, smoke_api_v2.V2Server], ids=["integration", "smoke"])
def test_server_startup_error_survives_cleanup_failure(
    server_cls: type[V2Server], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = _StartupFailureProcess()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    server = server_cls(tmp_path, token=TOKEN)
    cleanup_calls: list[bool] = []

    def fail_cleanup(*, graceful: bool = True) -> None:
        cleanup_calls.append(graceful)
        raise OSError("cleanup failed")

    monkeypatch.setattr(server, "stop", fail_cleanup)
    try:
        with pytest.raises(json.JSONDecodeError):
            server.start()
    finally:
        for reader in server._readers:
            if reader.ident is not None:
                reader.join(timeout=1)
        process.stdout.close()
        process.stderr.close()

    assert cleanup_calls == [False]


@pytest.mark.parametrize("server_cls", [V2Server, smoke_api_v2.V2Server], ids=["integration", "smoke"])
def test_server_stop_survives_terminate_and_stream_close_failures(
    server_cls: type[V2Server], tmp_path: Path
) -> None:
    server = server_cls(tmp_path, token=TOKEN)
    process = _TerminateFailureProcess()
    unstarted_reader = threading.Thread(target=lambda: None)
    started_reader = threading.Thread(target=lambda: None)
    started_reader.start()
    server.process = process
    server._readers = [unstarted_reader, started_reader]

    server.stop(graceful=False)

    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process.wait_calls >= 1
    assert process.stdout.close_attempted
    assert process.stderr.close_attempted
    assert unstarted_reader.ident is None
    assert not started_reader.is_alive()
    assert server._readers == []


def _write_ffv1_clip(path: Path, frame_count: int) -> None:
    """Write a small real, playable matroska/FFV1 clip with deterministic frames."""
    if "ffv1" not in av.codecs_available:
        pytest.skip("PyAV FFV1 encoder is unavailable")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=25)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for index in range(frame_count):
            rgb = np.full((16, 16, 3), (index * 17) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


def _clip_metadata(path: Path) -> dict[str, int]:
    with av.open(str(path), mode="r") as media:
        if not media.streams.video:
            raise AssertionError(f"fixture {path} has no video stream")
        stream = media.streams.video[0]
        frames = list(media.decode(video=0))
        return {
            "frame_count": len(frames),
            "first_pts": int(frames[0].pts),
            "last_pts": int(frames[-1].pts),
            "time_base_num": int(stream.time_base.numerator),
            "time_base_den": int(stream.time_base.denominator),
        }


def _output_settings(output_root: Path) -> dict[str, Any]:
    return {
        "output_root": str(output_root),
        "temp_root": None,
        "container": "mkv",
        "codec": "h264",
        "quality": "same_as_source",
        "overwrite": "reject",
        "color_policy": "sdr_bt709_only",
    }


def _segmentation(*, enabled: bool | str = False, target: int = 300) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "target_part_duration_seconds": target,
        "hard_cut_snap_tolerance_seconds": 30,
        "keep_parts": True,
    }


def _restore_job_body(source: Path, output_root: Path) -> dict[str, Any]:
    return {
        "source": {"kind": "file", "path": str(source)},
        "mode": "restore_only",
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "output": _output_settings(output_root),
    }


def _restore_batch_body(source: Path, output_root: Path) -> dict[str, Any]:
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "output": _output_settings(output_root),
    }


def _upscale_settings(model_id: str) -> dict[str, Any]:
    return {
        "family": "fast",
        "model_id": model_id,
        "quality_preset": "balanced",
        "scale": {"kind": "factor", "value": 4.0},
        "target_policy": "preserve_aspect",
        "temporal_stability": "off",
        "detail_synthesis": "balanced",
        "device_policy": "auto",
        "device_ids": [],
        "tile_size": None,
        "tile_overlap": None,
    }


def _upscale_job_body(source: Path, output_root: Path, model_id: str) -> dict[str, Any]:
    return {
        "source": {"kind": "file", "path": str(source)},
        "mode": "upscale_only",
        "restoration_settings": None,
        "upscale": _upscale_settings(model_id),
        "output": _output_settings(output_root),
    }


def _upscale_batch_body(source: Path, output_root: Path, model_id: str) -> dict[str, Any]:
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "upscale_only",
        "profile_id": None,
        "restoration_settings": None,
        "upscale": _upscale_settings(model_id),
        "output": _output_settings(output_root),
    }


def _combined_batch_body(source: Path, output_root: Path) -> dict[str, Any]:
    body = _restore_batch_body(source, output_root)
    body["mode"] = "restore_then_upscale"
    body["upscale"] = _upscale_settings(UNVERIFIED_MODEL_ID)
    return body


def _combined_job_body(source: Path, output_root: Path) -> dict[str, Any]:
    body = _restore_job_body(source, output_root)
    body["mode"] = "restore_then_upscale"
    body["upscale"] = _upscale_settings(UNVERIFIED_MODEL_ID)
    return body


def _assert_api_error(
    response: httpx.Response,
    status: int,
    code: str,
    *,
    field: str | None = None,
    retryable: bool | None = None,
) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}, body
    error = body["error"]
    assert set(error) == {"code", "message", "retryable", "details"}, error
    assert error["code"] == code, error
    if retryable is not None:
        assert error["retryable"] is retryable, error
    if field is not None:
        assert error["details"].get("field") == field, error
    return error


def _v2_table_counts(db_path: Path) -> dict[str, int]:
    with sqlite3.connect(str(db_path), timeout=10) as connection:
        return {
            table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("v2_batches", "v2_jobs", "v2_events", "job_parts")
        }


def _seed_v2_batch(
    store: JobStore,
    *,
    source: Path,
    output_root: Path,
    frame_count: int,
    fps_num: int = 25,
    fps_den: int = 1,
    duration_seconds: float | None = None,
    segmentation: dict[str, Any] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Seed a protocol fixture batch using only the real JobStore."""
    batch_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    segmentation = segmentation or _segmentation()
    if duration_seconds is None:
        duration_seconds = frame_count * fps_den / fps_num
    final_output = output_path or (output_root / f"{source.stem}.restored.mkv")
    request = {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "segmentation": segmentation,
        "output": _output_settings(output_root),
    }
    manifest_item = {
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
            "fps_num": fps_num,
            "fps_den": fps_den,
            "frame_count": frame_count,
            "duration_seconds": duration_seconds,
        },
    }
    store.create_v2_batch(batch_id, request, [manifest_item])
    return {
        "batch_id": batch_id,
        "job_id": job_id,
        "output_root": output_root,
        "output_path": final_output,
        "request": request,
    }


@contextmanager
def _websocket(server: V2Server, *, path: str = "/api/v2/events") -> Iterator[Any]:
    with connect(f"ws://127.0.0.1:{server.port}{path}", proxy=None, open_timeout=5) as socket:
        yield socket


def _recv_json(socket: Any, *, timeout: float = 3.0) -> dict[str, Any]:
    return json.loads(socket.recv(timeout=timeout))


def _recv_many(socket: Any, count: int, *, timeout: float = 3.0) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for _ in range(count):
        frames.append(_recv_json(socket, timeout=timeout))
    return frames


def _authenticate(socket: Any, server: V2Server) -> None:
    socket.send(json.dumps({"type": "auth", "protocol_version": 2, "token": server.token}))
    hello = _recv_json(socket)
    assert hello == {"type": "auth.ok", "session_id": server.session_id}


def _expect_ws_closed(socket: Any, *, timeout: float = 3.0) -> int:
    try:
        frame = socket.recv(timeout=timeout)
    except ConnectionClosed as exc:
        assert exc.rcvd is not None
        return int(exc.rcvd.code)
    raise AssertionError(f"expected the WebSocket to close, received {frame!r}")


def _assert_v2_event(
    event: dict[str, Any],
    *,
    batch_id: str,
    event_type: str,
    seq: int,
    job_id: str | None,
    job_seq: int | None,
) -> None:
    assert set(event) == V2_EVENT_KEYS, event
    assert event["protocol_version"] == 2
    assert event["batch_id"] == batch_id
    assert event["type"] == event_type
    assert event["seq"] == event["batch_seq"] == seq
    assert event["job_id"] == job_id
    assert event["job_seq"] == job_seq
    assert isinstance(event["at"], str) and event["at"].endswith("Z")
    assert isinstance(event["data"], dict)


def test_real_v2_health_models_and_denied_submissions_leave_store_empty(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_ffv1_clip(source, frame_count=3)
    output_root = tmp_path / "out"
    data_dir = tmp_path / "data"
    server = V2Server(data_dir).start()
    try:
        with server.client() as client:
            health = client.get("/api/v2/health")
            assert health.status_code == 200, health.text
            assert health.json() == {
                "protocol_version": 2,
                "session_id": server.session_id,
                "state": "ready",
                "http_ready": True,
                "processing_workers_ready": False,
                "available_engine_count": 0,
                "core_version": health.json()["core_version"],
            }
            assert isinstance(health.json()["core_version"], str) and health.json()["core_version"]
            _assert_api_error(client.get("/api/v2/health", headers={"Authorization": "Bearer wrong"}), 401, "unauthorized")
            _assert_api_error(client.get("/api/v2/health", headers={"Authorization": ""}), 401, "unauthorized")

            models_response = client.get("/api/v2/models")
            assert models_response.status_code == 200, models_response.text
            models = models_response.json()["models"]
            assert isinstance(models, list) and models
            required_model_fields = {
                "model_id",
                "display_name",
                "family",
                "supported_scales",
                "temporal_stability_modes",
                "detail_levels",
                "tile_support",
                "precision_options",
                "temporal_context",
                "generative",
                "source_repository",
                "pinned_revision",
                "artifact_filename",
                "expected_bytes",
                "sha256",
                "code_license",
                "checkpoint_license",
                "notes",
                "verification_state",
                "selectable",
            }
            for model in models:
                assert required_model_fields <= set(model), model
                assert model["selectable"] is False, model
                assert model["verification_state"] == "unverified", model
            assert {"fast.span", "fast.realesrgan-x4plus", "temporal.realbasicvsr"} <= {
                model["model_id"] for model in models
            }

            denied = 0
            _assert_api_error(
                client.post("/api/v2/jobs", json=_restore_job_body(source, output_root)),
                503,
                "workers_not_ready",
                retryable=True,
            )
            denied += 1
            _assert_api_error(
                client.post("/api/v2/jobs", json=_combined_job_body(source, output_root)),
                422,
                "unsupported_mode",
                field="mode",
            )
            denied += 1
            _assert_api_error(
                client.post("/api/v2/jobs", json=_upscale_job_body(source, output_root, UNVERIFIED_MODEL_ID)),
                409,
                "model_unverified",
            )
            denied += 1
            unregistered = client.post(
                "/api/v2/jobs", json=_upscale_job_body(source, output_root, "fast.not-registered")
            )
            assert _assert_api_error(unregistered, 422, "validation_error", field="upscale.model_id")["details"] == {
                "field": "upscale.model_id"
            }
            denied += 1
            extra_field = client.post(
                "/api/v2/jobs", json=dict(_restore_job_body(source, output_root), unexpected=True)
            )
            _assert_api_error(extra_field, 422, "validation_error", field="unexpected")
            denied += 1

            _assert_api_error(
                client.post("/api/v2/batches", json=_restore_batch_body(source, output_root)),
                503,
                "workers_not_ready",
                retryable=True,
            )
            denied += 1
            _assert_api_error(
                client.post("/api/v2/batches", json=_combined_batch_body(source, output_root)),
                422,
                "unsupported_mode",
                field="mode",
            )
            denied += 1
            _assert_api_error(
                client.post("/api/v2/batches", json=_upscale_batch_body(source, output_root, UNVERIFIED_MODEL_ID)),
                409,
                "model_unverified",
            )
            denied += 1
            _assert_api_error(
                client.post(
                    "/api/v2/batches", json=_upscale_batch_body(source, output_root, "fast.not-registered")
                ),
                422,
                "validation_error",
                field="upscale.model_id",
            )
            denied += 1

            assert denied == 9
            assert _v2_table_counts(server.db_path) == {
                "v2_batches": 0,
                "v2_jobs": 0,
                "v2_events": 0,
                "job_parts": 0,
            }
            missing_id = str(uuid.uuid4())
            _assert_api_error(client.get(f"/api/v2/jobs/{missing_id}"), 404, "not_found")
            _assert_api_error(client.get(f"/api/v2/batches/{missing_id}"), 404, "not_found")
            _assert_api_error(client.post(f"/api/v2/jobs/{missing_id}/stop"), 404, "not_found")
            _assert_api_error(
                client.post(f"/api/v2/jobs/{missing_id}/discard", json={"artifact_ids": ["part-id"]}),
                404,
                "not_found",
            )
    finally:
        server.stop()
    assert server.log_text().find(TOKEN) == -1


def test_real_v2_websocket_auth_subscription_cursor_and_live_stop_contracts(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_ffv1_clip(source, frame_count=3)
    output_root = tmp_path / "out"
    output_root.mkdir()
    data_dir = tmp_path / "data"
    with JobStore(data_dir / "nirmal.sqlite3") as store:
        seeded = _seed_v2_batch(store, source=source, output_root=output_root, frame_count=3)
        batch_id = seeded["batch_id"]
        job_id = seeded["job_id"]
        assert store.get_v2_batch(batch_id)["event_cursor"] == 2
        assert store.get_v2_job(job_id)["event_cursor"] == 1

    server = V2Server(data_dir).start()
    try:
        # Query-string tokens are rejected at the handshake before the endpoint accepts.
        with pytest.raises(InvalidStatus) as invalid_status:
            connect(f"{server.ws_url}?token={server.token}", proxy=None, open_timeout=5)
        assert invalid_status.value.response.status_code == 403

        for first_frame in (
            json.dumps({"type": "auth", "protocol_version": 2, "token": "x" * len(TOKEN)}),
            json.dumps({"type": "auth", "protocol_version": 1, "token": server.token}),
            json.dumps({"type": "auth", "protocol_version": 2, "token": server.token, "extra": True}),
            json.dumps(["auth", 2, server.token]),
            "{nope",
        ):
            with _websocket(server) as socket:
                socket.send(first_frame)
                assert _expect_ws_closed(socket) == 1008

        for malformed_subscription in (
            {"type": "ping"},
            {"type": "subscribe", "batch_ids": [batch_id]},
            {"type": "subscribe", "batch_ids": [batch_id], "job_ids": [job_id], "after_seq": 0},
            {"type": "subscribe", "batch_ids": [batch_id], "after_seq": True},
            {"type": "subscribe", "batch_ids": [batch_id], "after_seq": -1},
            {"type": "subscribe", "batch_ids": [batch_id], "after_seq": 0, "extra": 1},
            {"type": "subscribe", "batch_ids": ["not-a-uuid"], "after_seq": 0},
            {"type": "subscribe", "job_ids": [], "after_seq": 0},
        ):
            with _websocket(server) as socket:
                _authenticate(socket, server)
                socket.send(json.dumps(malformed_subscription))
                assert _expect_ws_closed(socket) == 1008

        with _websocket(server) as socket:
            _authenticate(socket, server)
            socket.send("{nope")
            assert _expect_ws_closed(socket) == 1008

        # Unknown job subscriptions report a protocol error and keep the socket open.
        with _websocket(server) as socket:
            _authenticate(socket, server)
            socket.send(json.dumps({"type": "subscribe", "job_ids": [str(uuid.uuid4())], "after_seq": 0}))
            error = _recv_json(socket)
            assert set(error) == {"protocol_version", "type", "error"}
            assert error["protocol_version"] == 2
            assert error["type"] == "error"
            assert error["error"]["code"] == "not_found"
            assert error["error"]["retryable"] is False
            socket.send(json.dumps({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 0}))
            recovered = _recv_many(socket, 2)
            _assert_v2_event(
                recovered[0],
                batch_id=batch_id,
                event_type="batch.snapshot",
                seq=1,
                job_id=None,
                job_seq=None,
            )
            _assert_v2_event(
                recovered[1],
                batch_id=batch_id,
                event_type="batch.item",
                seq=2,
                job_id=job_id,
                job_seq=1,
            )
            assert recovered[1]["data"] == {
                "batch_id": batch_id,
                "input": str(source),
                "job_id": job_id,
                "state": "queued",
                "error": None,
            }

        with _websocket(server) as socket_after_one:
            _authenticate(socket_after_one, server)
            socket_after_one.send(json.dumps({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 1}))
            only_second = _recv_json(socket_after_one)
            _assert_v2_event(
                only_second,
                batch_id=batch_id,
                event_type="batch.item",
                seq=2,
                job_id=job_id,
                job_seq=1,
            )

        # Cursors newer than the durable high-water mark are rejected.
        with _websocket(server) as socket_beyond:
            _authenticate(socket_beyond, server)
            socket_beyond.send(json.dumps({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 3}))
            assert _expect_ws_closed(socket_beyond) == 1008

        with _websocket(server) as socket_live, _websocket(server) as socket_job:
            _authenticate(socket_live, server)
            socket_live.send(json.dumps({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 0}))
            initial = _recv_many(socket_live, 2)
            assert [event["seq"] for event in initial] == [1, 2]

            # Job subscriptions resolve to the containing batch and replay the batch stream.
            _authenticate(socket_job, server)
            socket_job.send(json.dumps({"type": "subscribe", "job_ids": [job_id], "after_seq": 0}))
            by_job = _recv_many(socket_job, 2)
            assert [event["seq"] for event in by_job] == [1, 2]
            assert [event["type"] for event in by_job] == ["batch.snapshot", "batch.item"]

            with server.client() as client:
                first_stop = client.post(f"/api/v2/jobs/{job_id}/stop")
                assert first_stop.status_code == 202, first_stop.text
                assert first_stop.json()["state"] == "stopped"
                assert first_stop.json()["requested_action"] is None
                batch_after_stop = client.get(f"/api/v2/batches/{batch_id}")
                assert batch_after_stop.status_code == 200
                assert batch_after_stop.json()["state"] == "stopped"
                assert batch_after_stop.json()["event_cursor"] == 3

            live_stop = _recv_json(socket_live, timeout=3)
            job_live_stop = _recv_json(socket_job, timeout=3)
            for event in (live_stop, job_live_stop):
                _assert_v2_event(
                    event,
                    batch_id=batch_id,
                    event_type="job.stopped",
                    seq=3,
                    job_id=job_id,
                    job_seq=2,
                )
                assert event["data"] == {
                    "job_id": job_id,
                    "state": "stopped",
                    "completed_percent": 0,
                    "ready_part_ids": [],
                    "partial_ready_part_ids": [],
                    "partial_output_path": None,
                    "resume_eligible": False,
                    "assembly_error": None,
                }

            with server.client() as client:
                repeated_stop = client.post(f"/api/v2/jobs/{job_id}/stop")
                assert repeated_stop.status_code == 200, repeated_stop.text
                assert repeated_stop.json()["state"] == "stopped"
            with pytest.raises(TimeoutError):
                socket_live.recv(timeout=0.8)
            with pytest.raises(TimeoutError):
                socket_job.recv(timeout=0.8)

        with _websocket(server) as socket_replay:
            _authenticate(socket_replay, server)
            socket_replay.send(json.dumps({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 2}))
            replayed = _recv_json(socket_replay, timeout=3)
            _assert_v2_event(
                replayed,
                batch_id=batch_id,
                event_type="job.stopped",
                seq=3,
                job_id=job_id,
                job_seq=2,
            )
            with pytest.raises(TimeoutError):
                socket_replay.recv(timeout=0.8)

        with _websocket(server) as socket_full_replay:
            _authenticate(socket_full_replay, server)
            socket_full_replay.send(json.dumps({"type": "subscribe", "batch_ids": [batch_id], "after_seq": 0}))
            assert [event["seq"] for event in _recv_many(socket_full_replay, 3)] == [1, 2, 3]
    finally:
        server.stop()
    # The only token-bearing log line is uvicorn's access log for the rejected
    # handshake we deliberately sent with ?token= in the URL. No accepted request
    # or auth frame ever logs the bearer/session token.
    token_lines = [line for line in server.log_text().splitlines() if TOKEN in line]
    rejected_handshake = re.compile(rf"WebSocket /api/v2/events\?token={re.escape(TOKEN)}.*403")
    assert all(rejected_handshake.search(line) for line in token_lines), token_lines
    assert "Traceback (most recent call last)" not in server.log_text(), server.log_text()


def test_real_v2_active_stop_partial_output_publication_discard_and_restart(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_ffv1_clip(source, frame_count=120)
    output_root = tmp_path / "output"
    parts_dir = output_root / "parts"
    parts_dir.mkdir(parents=True)
    data_dir = tmp_path / "data"
    db_path = data_dir / "nirmal.sqlite3"

    temporary_part = parts_dir / "part-0000.tmp.mkv"
    _write_ffv1_clip(temporary_part, frame_count=60)
    part_meta = _clip_metadata(temporary_part)
    assert part_meta["frame_count"] == 60

    outside_file = tmp_path / "escape.mkv"
    outside_file.write_bytes(b"must not be deleted")

    with JobStore(db_path) as store:
        seeded = _seed_v2_batch(
            store,
            source=source,
            output_root=output_root,
            frame_count=120,
            fps_num=1,
            fps_den=1,
            duration_seconds=120.0,
            segmentation=_segmentation(enabled=True, target=60),
        )
        batch_id = seeded["batch_id"]
        job_id = seeded["job_id"]
        expected_output = output_root / f"{source.stem}.restored.mkv"
        assert seeded["output_path"] == expected_output
        plan = store.get_v2_job(job_id)["segment_plan"]
        assert [(item["part_index"], item["start_frame"], item["end_frame"], item["frame_count"]) for item in plan] == [
            (0, 0, 59, 60),
            (1, 60, 119, 60),
        ]

        ready_part = store.create_job_part(
            job_id,
            0,
            0,
            59,
            part_meta["first_pts"],
            part_meta["last_pts"],
            part_meta["time_base_num"],
            part_meta["time_base_den"],
            0,
            59,
            "parts/part-0000.mkv",
        )
        store.transition_job_part(ready_part["part_id"], "processing")
        final_part_path = parts_dir / "part-0000.mkv"
        committed = store.publish_job_part(
            ready_part["part_id"], temporary_part, final_part_path, frame_count=60
        )
        assert committed["state"] == "ready"
        assert committed["frame_count"] == 60
        assert committed["sha256"] == hashlib.sha256(final_part_path.read_bytes()).hexdigest()
        assert committed["verification_result"] == {
            "verdict": "pass",
            "playable": True,
            "frame_count": 60,
            "first_pts": part_meta["first_pts"],
            "last_pts": part_meta["last_pts"],
            "time_base_num": part_meta["time_base_num"],
            "time_base_den": part_meta["time_base_den"],
        }
        assert not temporary_part.exists()
        assert final_part_path.is_file()

        unsafe_part = store.create_job_part(
            job_id,
            1,
            60,
            119,
            0,
            0,
            1,
            1000,
            60,
            119,
            "../escape.mkv",
        )
        store.transition_job_part(
            unsafe_part["part_id"], "failed", failure_details={"code": "fixture_unsafe_relpath"}
        )

        # No v2 worker exists. This fixture only records the active runner state
        # needed to exercise graceful Stop, partial publication, and discard.
        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='upscaling' WHERE job_id=?", (job_id,))
        assert store.get_v2_job(job_id)["event_cursor"] == 2
        assert store.v2_event_cursor(batch_id) == 3

    first = V2Server(data_dir, token=TOKEN).start()
    events_all: list[dict[str, Any]] = []
    try:
        with first.client() as client:
            snapshot_response = client.get(f"/api/v2/jobs/{job_id}")
            assert snapshot_response.status_code == 200, snapshot_response.text
            snapshot = snapshot_response.json()
            assert snapshot["state"] == "upscaling"
            assert snapshot["event_cursor"] == 2
            assert snapshot["output_path"] == str(expected_output)
            assert snapshot["partial_output_path"] is None
            assert snapshot["ready_part_paths"] == ["parts/part-0000.mkv"]
            assert [part["state"] for part in snapshot["parts"]] == ["ready", "failed"]
            assert snapshot["parts"][0]["sha256"] == committed["sha256"]
            batch_response = client.get(f"/api/v2/batches/{batch_id}")
            assert batch_response.status_code == 200
            assert batch_response.json()["event_cursor"] == 3
            assert batch_response.json()["manifest"][0]["job_id"] == job_id

        with _websocket(first) as socket:
            _authenticate(socket, first)
            socket.send(json.dumps({"type": "subscribe", "job_ids": [job_id], "after_seq": 0}))
            initial = _recv_many(socket, 3)
            _assert_v2_event(
                initial[0], batch_id=batch_id, event_type="batch.snapshot", seq=1, job_id=None, job_seq=None
            )
            _assert_v2_event(
                initial[1], batch_id=batch_id, event_type="batch.item", seq=2, job_id=job_id, job_seq=1
            )
            _assert_v2_event(
                initial[2], batch_id=batch_id, event_type="part.ready", seq=3, job_id=job_id, job_seq=2
            )
            assert initial[2]["data"]["part_id"] == ready_part["part_id"]
            assert initial[2]["data"]["state"] == "ready"
            assert initial[2]["data"]["sha256"] == committed["sha256"]
            assert initial[2]["data"]["frame_count"] == 60
            assert initial[2]["data"]["verification_result"]["playable"] is True
            events_all.extend(initial)

            with first.client() as client:
                stop_response = client.post(f"/api/v2/jobs/{job_id}/stop")
                assert stop_response.status_code == 202, stop_response.text
                stopped_transition = stop_response.json()
                assert stopped_transition["state"] == "stopping"
                assert stopped_transition["requested_action"] == "stop"
                batch_stopping = client.get(f"/api/v2/batches/{batch_id}").json()
                assert batch_stopping["state"] == "stopping"
                assert batch_stopping["event_cursor"] == 4

            stopping_event = _recv_json(socket, timeout=3)
            _assert_v2_event(
                stopping_event,
                batch_id=batch_id,
                event_type="job.stopping",
                seq=4,
                job_id=job_id,
                job_seq=3,
            )
            assert stopping_event["data"] == {
                "job_id": job_id,
                "state": "stopping",
                "draining": True,
                "last_committed_frame": None,
                "last_committed_pts": None,
            }
            events_all.append(stopping_event)

            with first.client() as client:
                repeated_stop = client.post(f"/api/v2/jobs/{job_id}/stop")
                assert repeated_stop.status_code == 200, repeated_stop.text
                assert repeated_stop.json()["state"] == "stopping"
                assert repeated_stop.json()["requested_action"] == "stop"
            with pytest.raises(TimeoutError):
                socket.recv(timeout=0.8)

            expected_partial = output_root / f"{source.stem}.partial.mkv"
            _write_ffv1_clip(expected_partial, frame_count=60)
            assert _clip_metadata(expected_partial) == part_meta

            # The runner that would assemble the verified partial output does not
            # exist; this test-only call publishes it through the real store API.
            with JobStore(db_path) as writer:
                completed = writer.complete_v2_stop(
                    job_id,
                    partial_output_path=str(expected_partial),
                    assembly_verified=True,
                )
                assert completed["state"] == "stopped"
                assert completed["requested_action"] is None
                assert completed["partial_output_path"] == str(expected_partial)
                assert completed["ready_part_paths"] == ["parts/part-0000.mkv"]
                assert completed["resume_eligible"] is False
                assert completed["event_cursor"] == 5
                assert [part["state"] for part in completed["parts"]] == ["ready", "failed"]

            partial_event = _recv_json(socket, timeout=3)
            stopped_event = _recv_json(socket, timeout=3)
            _assert_v2_event(
                partial_event,
                batch_id=batch_id,
                event_type="output.partial_ready",
                seq=5,
                job_id=job_id,
                job_seq=4,
            )
            assert partial_event["data"] == {
                "job_id": job_id,
                "output_path": str(expected_partial),
                "included_part_ids": [ready_part["part_id"]],
                "start_frame": 0,
                "end_frame": 59,
                "first_pts": part_meta["first_pts"],
                "last_pts": part_meta["last_pts"],
                "time_base_num": part_meta["time_base_num"],
                "time_base_den": part_meta["time_base_den"],
                "frame_count": 60,
                "verification": {"verdict": "pass", "playable": True},
            }
            _assert_v2_event(
                stopped_event,
                batch_id=batch_id,
                event_type="job.stopped",
                seq=6,
                job_id=job_id,
                job_seq=5,
            )
            assert stopped_event["data"] == {
                "job_id": job_id,
                "state": "stopped",
                "completed_percent": 50,
                "ready_part_ids": [ready_part["part_id"]],
                "partial_ready_part_ids": [],
                "partial_output_path": str(expected_partial),
                "resume_eligible": False,
                "assembly_error": None,
                "committed_part_ids": [ready_part["part_id"]],
            }
            events_all.extend([partial_event, stopped_event])

        with first.client() as client:
            final_job = client.get(f"/api/v2/jobs/{job_id}").json()
            final_batch = client.get(f"/api/v2/batches/{batch_id}").json()
        assert final_job["state"] == "stopped"
        assert final_job["partial_output_path"] == str(expected_partial)
        assert final_job["ready_part_paths"] == ["parts/part-0000.mkv"]
        assert final_batch["state"] == "stopped"
        assert final_batch["counts"]["cancelled"] == 1
        assert final_batch["event_cursor"] == 6
        assert expected_partial.is_file()
        assert _clip_metadata(expected_partial)["frame_count"] == 60
        assert not expected_output.exists()
    finally:
        first.stop()

    before_job = final_job
    before_batch = final_batch
    second = V2Server(data_dir, token=RESTART_TOKEN).start()
    try:
        with httpx.Client(base_url=second.base_url, timeout=10, trust_env=False) as unauthenticated:
            _assert_api_error(
                unauthenticated.get(
                    "/api/v2/health", headers={"Authorization": f"Bearer {TOKEN}"}
                ),
                401,
                "unauthorized",
            )
        with second.client() as client:
            health = client.get("/api/v2/health")
            assert health.status_code == 200
            assert health.json()["session_id"] == second.session_id
            assert health.json()["session_id"] != first.session_id
            assert client.get(f"/api/v2/jobs/{job_id}").json() == before_job
            assert client.get(f"/api/v2/batches/{batch_id}").json() == before_batch

        with _websocket(second) as socket:
            _authenticate(socket, second)
            socket.send(json.dumps({"type": "subscribe", "job_ids": [job_id], "after_seq": 0}))
            replayed = _recv_many(socket, 6)
            assert replayed == events_all

        with second.client() as client:
            _assert_api_error(
                client.post(f"/api/v2/jobs/{job_id}/discard", json={"artifact_ids": [str(uuid.uuid4())]}),
                422,
                "validation_error",
                field="artifact_ids",
            )
            _assert_api_error(
                client.post(
                    f"/api/v2/jobs/{job_id}/discard",
                    json={"artifact_ids": [ready_part["part_id"], ready_part["part_id"]]},
                ),
                422,
                "validation_error",
            )
            unsafe_discard = client.post(
                f"/api/v2/jobs/{job_id}/discard", json={"artifact_ids": [unsafe_part["part_id"]]}
            )
            _assert_api_error(unsafe_discard, 409, "conflict")
            assert outside_file.read_bytes() == b"must not be deleted"

            discard_response = client.post(
                f"/api/v2/jobs/{job_id}/discard", json={"artifact_ids": [ready_part["part_id"]]}
            )
            assert discard_response.status_code == 200, discard_response.text
            assert discard_response.json() == {
                "job_id": job_id,
                "discarded_artifact_ids": [ready_part["part_id"]],
            }
            assert not final_part_path.exists()
            assert expected_partial.is_file()
            assert source.is_file()
            assert outside_file.read_bytes() == b"must not be deleted"
            after_discard = client.get(f"/api/v2/jobs/{job_id}").json()
            assert [part["part_id"] for part in after_discard["parts"]] == [unsafe_part["part_id"]]
            assert after_discard["ready_part_paths"] == []
            assert after_discard["partial_output_path"] == str(expected_partial)
            assert after_discard["event_cursor"] == 5
            _assert_api_error(
                client.post(
                    f"/api/v2/jobs/{job_id}/discard", json={"artifact_ids": [ready_part["part_id"]]}
                ),
                422,
                "validation_error",
                field="artifact_ids",
            )
    finally:
        second.stop()
    assert TOKEN not in first.log_text()
    assert RESTART_TOKEN not in second.log_text()


def test_real_v2_part_and_partial_publication_refuse_unverified_or_unsafe_outputs(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _write_ffv1_clip(source, frame_count=3)
    source_meta = _clip_metadata(source)
    assert source_meta["frame_count"] == 3

    with JobStore(tmp_path / "guards.sqlite3") as store:
        # A corrupt part file is rejected and recorded as failed, never renamed.
        root_corrupt = tmp_path / "corrupt-part"
        (root_corrupt / "parts").mkdir(parents=True)
        corrupt_seed = _seed_v2_batch(store, source=source, output_root=root_corrupt, frame_count=3)
        corrupt_part = store.create_job_part(
            corrupt_seed["job_id"],
            0,
            0,
            2,
            source_meta["first_pts"],
            source_meta["last_pts"],
            source_meta["time_base_num"],
            source_meta["time_base_den"],
            0,
            2,
            "parts/part-0000.mkv",
        )
        store.transition_job_part(corrupt_part["part_id"], "processing")
        corrupt_temp = root_corrupt / "parts" / "part-0000.tmp.mkv"
        corrupt_temp.write_bytes(b"not a video")
        corrupt_destination = root_corrupt / "parts" / "part-0000.mkv"
        with pytest.raises(ValidationFailure):
            store.publish_job_part(
                corrupt_part["part_id"], corrupt_temp, corrupt_destination, frame_count=3
            )
        failed_part = store.get_job_part(corrupt_part["part_id"])
        assert failed_part["state"] == "failed"
        assert failed_part["failure_details"]["code"] == "part_verification_failed"
        assert not corrupt_destination.exists()
        assert corrupt_temp.exists()

        # A playable part whose decoded frame count differs from its manifest is rejected.
        root_mismatch = tmp_path / "frame-mismatch"
        (root_mismatch / "parts").mkdir(parents=True)
        mismatch_seed = _seed_v2_batch(store, source=source, output_root=root_mismatch, frame_count=3)
        mismatch_part = store.create_job_part(
            mismatch_seed["job_id"],
            0,
            0,
            2,
            source_meta["first_pts"],
            source_meta["last_pts"],
            source_meta["time_base_num"],
            source_meta["time_base_den"],
            0,
            2,
            "parts/part-0000.mkv",
        )
        store.transition_job_part(mismatch_part["part_id"], "processing")
        mismatch_temp = root_mismatch / "parts" / "part-0000.tmp.mkv"
        _write_ffv1_clip(mismatch_temp, frame_count=2)
        mismatch_destination = root_mismatch / "parts" / "part-0000.mkv"
        with pytest.raises(ValidationFailure):
            store.publish_job_part(
                mismatch_part["part_id"], mismatch_temp, mismatch_destination, frame_count=3
            )
        assert store.get_job_part(mismatch_part["part_id"])["state"] == "failed"
        assert not mismatch_destination.exists()

        # Part publication cannot replace the job's final output path.
        root_final = tmp_path / "final-collision"
        root_final.mkdir()
        final_seed = _seed_v2_batch(store, source=source, output_root=root_final, frame_count=3)
        final_part = store.create_job_part(
            final_seed["job_id"],
            0,
            0,
            2,
            source_meta["first_pts"],
            source_meta["last_pts"],
            source_meta["time_base_num"],
            source_meta["time_base_den"],
            0,
            2,
            final_seed["output_path"].name,
        )
        store.transition_job_part(final_part["part_id"], "processing")
        collision_temp = root_final / "collision.tmp.mkv"
        _write_ffv1_clip(collision_temp, frame_count=3)
        with pytest.raises(ValidationFailure, match="final output"):
            store.publish_job_part(
                final_part["part_id"],
                collision_temp,
                final_seed["output_path"],
                frame_count=3,
            )
        assert not final_seed["output_path"].exists()
        assert store.get_job_part(final_part["part_id"])["state"] == "finalizing"

        def assert_partial_stop_refused(label: str, variant: str) -> None:
            root = tmp_path / label
            (root / "parts").mkdir(parents=True)
            seed = _seed_v2_batch(store, source=source, output_root=root, frame_count=3)
            job_id = seed["job_id"]
            part = store.create_job_part(
                job_id,
                0,
                0,
                2,
                source_meta["first_pts"],
                source_meta["last_pts"],
                source_meta["time_base_num"],
                source_meta["time_base_den"],
                0,
                2,
                "parts/part-0000.mkv",
            )
            store.transition_job_part(part["part_id"], "processing")
            temp = root / "parts" / "part-0000.tmp.mkv"
            _write_ffv1_clip(temp, frame_count=3)
            published = store.publish_job_part(
                part["part_id"], temp, root / "parts" / "part-0000.mkv", frame_count=3
            )
            assert published["state"] == "ready"

            with store._tx() as (connection, _events):
                connection.execute("UPDATE v2_jobs SET state='upscaling' WHERE job_id=?", (job_id,))
            stopping = store.request_v2_stop(job_id)
            assert stopping["snapshot"]["state"] == "stopping"

            expected_partial = root / f"{source.stem}.partial.mkv"
            if variant == "wrong_content":
                _write_ffv1_clip(expected_partial, frame_count=2)
                partial_path = expected_partial
                assembly_verified = True
            elif variant == "wrong_path":
                _write_ffv1_clip(root / "other.partial.mkv", frame_count=3)
                partial_path = root / "other.partial.mkv"
                assembly_verified = True
            elif variant == "unverified_flag":
                _write_ffv1_clip(expected_partial, frame_count=3)
                partial_path = expected_partial
                assembly_verified = False
            else:
                raise AssertionError(f"unknown variant {variant}")

            stopped = store.complete_v2_stop(
                job_id,
                partial_output_path=str(partial_path),
                assembly_verified=assembly_verified,
            )
            assert stopped["state"] == "stopped"
            assert stopped["partial_output_path"] is None
            events = store.v2_events_after(seed["batch_id"], 0)
            assert [event["type"] for event in events] == [
                "batch.snapshot",
                "batch.item",
                "part.ready",
                "job.stopping",
                "job.stopped",
            ]
            assert events[-1]["data"]["partial_output_path"] is None
            assert events[-1]["data"]["assembly_error"]["code"] == "output_verification_failed"

        assert_partial_stop_refused("partial-wrong-content", "wrong_content")
        assert_partial_stop_refused("partial-wrong-path", "wrong_path")
        assert_partial_stop_refused("partial-unverified-flag", "unverified_flag")

        # Public store error types stay stable for the guards exercised above.
        with pytest.raises(ConflictError):
            store.discard_job_parts(
                final_seed["job_id"], [store.get_v2_job(final_seed["job_id"])["parts"][0]["part_id"]]
            )
