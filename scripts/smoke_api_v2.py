"""Non-mocked end-to-end smoke check for the real API v2 server.

Starts ``python -m nirmal.api.server --protocol-version 2`` as a subprocess,
drives it over real HTTP and WebSocket, and restarts it on the same SQLite
database to prove persistence and WebSocket replay.

No worker or inference engine is mocked. Readiness and denied submissions are
checked against production defaults (``processing_workers_ready=false``,
``available_engine_count=0``, all registry models unverified/unselectable).
Store-seeded batches and real PyAV media fixtures exercise protocol, Stop,
partial-output publication, discard safety, and restart contracts only; they do
not claim a successful processing run. True inference remains GATED.

Usage (from repository root, inside the core environment):
    python scripts/smoke_api_v2.py
Exit code 0 means every exercised contract passed; GATED lines do not pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import warnings
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "nirmal-core"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

import av
import httpx
import numpy as np
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from nirmal.core import JobStore, ValidationFailure

READY_PREFIX = "NIRMAL_READY "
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
passed = 0
gated_count = 0
failures: list[str] = []


def check(name: str, ok: bool, detail: object = "") -> None:
    global passed
    if ok:
        passed += 1
    else:
        failures.append(name)
    suffix = "" if ok else f"  -> {repr(detail)[:1200]}"
    print(f"{'PASS' if ok else 'FAIL'}  {name}{suffix}", flush=True)


def gated(name: str, reason: str) -> None:
    global gated_count
    gated_count += 1
    print(f"GATED {name} -- {reason}", flush=True)


def error_ok(
    response: httpx.Response,
    status: int,
    code: str,
    *,
    field: str | None = None,
    retryable: bool | None = None,
) -> bool:
    if response.status_code != status:
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict) or set(body) != {"error"}:
        return False
    error = body["error"]
    if not isinstance(error, dict) or set(error) != {"code", "message", "retryable", "details"}:
        return False
    if error["code"] != code:
        return False
    if not isinstance(error["message"], str) or not error["message"]:
        return False
    if not isinstance(error["retryable"], bool) or not isinstance(error["details"], dict):
        return False
    if retryable is not None and error["retryable"] is not retryable:
        return False
    if field is not None and error["details"].get("field") != field:
        return False
    return True


def response_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def write_ffv1_clip(path: Path, frame_count: int) -> None:
    """Write a small real, playable Matroska/FFV1 clip with deterministic frames."""
    if "ffv1" not in av.codecs_available:
        raise RuntimeError("PyAV FFV1 encoder is unavailable; cannot build media fixtures")
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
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


def clip_metadata(path: Path) -> dict[str, int]:
    with av.open(str(path), mode="r") as media:
        if not media.streams.video:
            raise RuntimeError(f"fixture {path} has no video stream")
        stream = media.streams.video[0]
        frames = list(media.decode(video=0))
        return {
            "frame_count": len(frames),
            "first_pts": int(frames[0].pts),
            "last_pts": int(frames[-1].pts),
            "time_base_num": int(stream.time_base.numerator),
            "time_base_den": int(stream.time_base.denominator),
        }


def output_settings(output_root: Path) -> dict[str, Any]:
    return {
        "output_root": str(output_root),
        "temp_root": None,
        "container": "mkv",
        "codec": "h264",
        "quality": "same_as_source",
        "overwrite": "reject",
        "color_policy": "sdr_bt709_only",
    }


def segmentation(*, enabled: bool | str = False, target: int = 300) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "target_part_duration_seconds": target,
        "hard_cut_snap_tolerance_seconds": 30,
        "keep_parts": True,
    }


def upscale_settings(model_id: str) -> dict[str, Any]:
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


def restore_job_body(source: Path, output_root: Path) -> dict[str, Any]:
    return {
        "source": {"kind": "file", "path": str(source)},
        "mode": "restore_only",
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "output": output_settings(output_root),
    }


def restore_batch_body(source: Path, output_root: Path) -> dict[str, Any]:
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-ltx-v1.2"},
        "upscale": None,
        "output": output_settings(output_root),
    }


def upscale_job_body(source: Path, output_root: Path, model_id: str) -> dict[str, Any]:
    return {
        "source": {"kind": "file", "path": str(source)},
        "mode": "upscale_only",
        "restoration_settings": None,
        "upscale": upscale_settings(model_id),
        "output": output_settings(output_root),
    }


def upscale_batch_body(source: Path, output_root: Path, model_id: str) -> dict[str, Any]:
    return {
        "sources": [{"kind": "file", "path": str(source)}],
        "recursive": False,
        "on_error": "continue",
        "mode": "upscale_only",
        "profile_id": None,
        "restoration_settings": None,
        "upscale": upscale_settings(model_id),
        "output": output_settings(output_root),
    }


def combined_job_body(source: Path, output_root: Path) -> dict[str, Any]:
    body = restore_job_body(source, output_root)
    body["mode"] = "restore_then_upscale"
    body["upscale"] = upscale_settings(UNVERIFIED_MODEL_ID)
    return body


def combined_batch_body(source: Path, output_root: Path) -> dict[str, Any]:
    body = restore_batch_body(source, output_root)
    body["mode"] = "restore_then_upscale"
    body["upscale"] = upscale_settings(UNVERIFIED_MODEL_ID)
    return body


def v2_table_counts(db_path: Path) -> dict[str, int]:
    with sqlite3.connect(str(db_path), timeout=10) as connection:
        return {
            table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("v2_batches", "v2_jobs", "v2_events", "job_parts")
        }


def seed_v2_batch(
    store: JobStore,
    *,
    source: Path,
    output_root: Path,
    frame_count: int,
    fps_num: int = 25,
    fps_den: int = 1,
    duration_seconds: float | None = None,
    segment_settings: dict[str, Any] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Seed a protocol fixture batch using only the real JobStore (not inference)."""
    batch_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    segment_settings = segment_settings or segmentation()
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
        "segmentation": segment_settings,
        "output": output_settings(output_root),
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


def _is_process_running(process: Any, errors: list[Exception]) -> bool:
    try:
        return process.poll() is None
    except Exception as exc:
        errors.append(exc)
        return True


def _terminate_process(process: Any, errors: list[Exception]) -> None:
    terminate_error: Exception | None = None
    try:
        process.terminate()
    except OSError as exc:
        terminate_error = exc
    except Exception as exc:
        terminate_error = exc
        errors.append(exc)

    need_kill = terminate_error is not None
    if not need_kill:
        try:
            process.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            need_kill = True
        except Exception as exc:
            errors.append(exc)
            need_kill = True

    if not need_kill:
        return

    try:
        process.kill()
    except OSError as kill_exc:
        if _is_process_running(process, errors):
            if terminate_error is not None and terminate_error not in errors:
                errors.append(terminate_error)
            errors.append(kill_exc)
        return
    except Exception as kill_exc:
        if terminate_error is not None and terminate_error not in errors:
            errors.append(terminate_error)
        errors.append(kill_exc)
        return

    # kill() succeeded, so the process was still present and terminate() really failed.
    # The kill recovers the teardown, but the terminate failure must still be reported.
    if terminate_error is not None and terminate_error not in errors:
        errors.append(terminate_error)
    try:
        process.wait(timeout=5)
    except Exception as wait_exc:
        errors.append(wait_exc)


def _raise_cleanup_errors(errors: list[Exception]) -> None:
    if not errors:
        return
    if len(errors) == 1:
        raise errors[0]
    raise ExceptionGroup("server cleanup failed", errors)


class V2Server:
    """A real ``python -m nirmal.api.server --protocol-version 2`` process."""

    def __init__(self, data_dir: Path, token: str) -> None:
        self.data_dir = Path(data_dir)
        self.token = token
        self.db_path = self.data_dir / "nirmal.sqlite3"
        self.process: subprocess.Popen[str] | None = None
        self.stdout: list[str] = []
        self.stderr: list[str] = []
        self.ready_line = ""
        self.ready: dict[str, Any] = {}
        self.port = 0
        self.session_id = ""
        self._ready_event = threading.Event()
        self._readers: list[threading.Thread] = []

    def start(self) -> "V2Server":
        env = os.environ.copy()
        env["PYTHONPATH"] = str(CORE) + os.pathsep + env.get("PYTHONPATH", "")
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

            def read_stream(stream: Any, sink: list[str], *, ready: bool) -> None:
                for line in stream:
                    sink.append(line)
                    if ready:
                        self._ready_event.set()
                if ready:
                    self._ready_event.set()

            self._readers = [
                threading.Thread(
                    target=read_stream,
                    args=(self.process.stdout, self.stdout),
                    kwargs={"ready": True},
                    daemon=True,
                ),
                threading.Thread(
                    target=read_stream,
                    args=(self.process.stderr, self.stderr),
                    kwargs={"ready": False},
                    daemon=True,
                ),
            ]
            for reader in self._readers:
                reader.start()
            if not self._ready_event.wait(20) or not self.stdout:
                raise RuntimeError(
                    "server did not write NIRMAL_READY within 20 seconds:\n" + "".join(self.stderr)
                )
            self.ready_line = self.stdout[0].rstrip("\r\n")
            if not self.ready_line.startswith(READY_PREFIX):
                raise RuntimeError(f"unexpected first server line: {self.ready_line!r}")
            self.ready = json.loads(self.ready_line.removeprefix(READY_PREFIX))
            self.port = int(self.ready["port"])
            self.session_id = str(self.ready["session_id"])
            return self
        except BaseException as startup_exc:
            try:
                self.stop(graceful=False)
            except Exception as cleanup_exc:
                # Cleanup must not replace the startup failure that caused it, and must not
                # be dropped either: the cleanup failure is attached to the startup failure.
                startup_exc.add_note(
                    f"server cleanup after startup failure also failed: {cleanup_exc!r}"
                )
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

    def request(
        self,
        method: str,
        path: str,
        body: object = None,
        *,
        auth: bool = True,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> httpx.Response:
        request_headers: dict[str, str] = {}
        if auth:
            request_headers["Authorization"] = f"Bearer {self.token}"
        request_headers.update(headers or {})
        with httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=False) as client:
            if body is None:
                return client.request(method, path, headers=request_headers)
            return client.request(method, path, headers=request_headers, json=body)

    def log_text(self) -> str:
        return "".join(self.stdout + self.stderr)

    def _finish(self) -> None:
        process = self.process
        errors: list[Exception] = []
        interrupted = False
        try:
            if process is not None and _is_process_running(process, errors):
                _terminate_process(process, errors)
        except BaseException:
            interrupted = True
            raise
        finally:
            readers = self._readers
            self._readers = []
            for reader in readers:
                # join() raises RuntimeError for a Thread whose start() failed.
                if reader.ident is None:
                    continue
                try:
                    reader.join(timeout=2)
                except Exception as exc:
                    if not interrupted:
                        errors.append(exc)
            if process is not None:
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception as exc:
                            if not interrupted:
                                errors.append(exc)
        _raise_cleanup_errors(errors)

    def shutdown(self) -> tuple[int | None, int | None, float]:
        started = time.monotonic()
        status: int | None = None
        process = self.process
        if process is not None and process.poll() is None:
            try:
                response = httpx.post(
                    f"{self.base_url}/api/v1/shutdown",
                    headers=self.auth_headers,
                    timeout=3,
                    trust_env=False,
                )
                status = response.status_code
            except httpx.HTTPError:
                pass
        code: int | None = None
        if process is not None:
            try:
                code = process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                code = None
        self._finish()
        return status, code, time.monotonic() - started

    def stop(self, *, graceful: bool = True) -> None:
        process = self.process
        errors: list[Exception] = []
        interrupted = False
        try:
            if process is not None and _is_process_running(process, errors) and graceful:
                post_failed = False
                try:
                    httpx.post(
                        f"{self.base_url}/api/v1/shutdown",
                        headers=self.auth_headers,
                        timeout=3,
                        trust_env=False,
                    )
                except httpx.HTTPError:
                    pass
                except Exception as exc:
                    post_failed = True
                    errors.append(exc)
                if not post_failed:
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        pass
                    except Exception as exc:
                        errors.append(exc)
        except BaseException:
            interrupted = True
            raise
        finally:
            try:
                self._finish()
            except ExceptionGroup as group:
                if not interrupted:
                    errors.extend(group.exceptions)
            except Exception as exc:
                if not interrupted:
                    errors.append(exc)
        _raise_cleanup_errors(errors)


@contextmanager
def websocket(server: V2Server, *, path: str = "/api/v2/events") -> Iterator[Any]:
    with connect(f"ws://127.0.0.1:{server.port}{path}", proxy=None, open_timeout=5) as socket:
        yield socket


def authenticate(socket: Any, server: V2Server) -> None:
    socket.send(json.dumps({"type": "auth", "protocol_version": 2, "token": server.token}))
    hello = recv_json(socket)
    if hello != {"type": "auth.ok", "session_id": server.session_id}:
        raise RuntimeError(f"unexpected auth response: {hello!r}")


def recv_json(socket: Any, *, timeout: float = 5.0) -> dict[str, Any]:
    return json.loads(socket.recv(timeout=timeout))


def recv_many(socket: Any, count: int, *, timeout: float = 5.0) -> list[dict[str, Any]]:
    return [recv_json(socket, timeout=timeout) for _ in range(count)]


def wait_close(socket: Any, *, timeout: float = 5.0) -> tuple[int | str | None, str | None]:
    try:
        frame = socket.recv(timeout=timeout)
        return None, frame
    except ConnectionClosed as exc:
        return (exc.rcvd.code if exc.rcvd is not None else None), None
    except TimeoutError:
        return "timeout", None


def no_message(socket: Any, *, timeout: float = 0.8) -> bool:
    try:
        socket.recv(timeout=timeout)
    except TimeoutError:
        return True
    except ConnectionClosed:
        return False
    return False


def is_v2_event(
    event: dict[str, Any],
    *,
    batch_id: str,
    event_type: str,
    seq: int,
    job_id: str | None,
    job_seq: int | None,
) -> bool:
    return (
        isinstance(event, dict)
        and set(event) == V2_EVENT_KEYS
        and event.get("protocol_version") == 2
        and event.get("batch_id") == batch_id
        and event.get("type") == event_type
        and event.get("seq") == event.get("batch_seq") == seq
        and event.get("job_id") == job_id
        and event.get("job_seq") == job_seq
        and isinstance(event.get("at"), str)
        and event["at"].endswith("Z")
        and isinstance(event.get("data"), dict)
    )


def run_smoke() -> None:
    with tempfile.TemporaryDirectory(prefix="nirmal-smoke-v2-") as tmp:
        root = Path(tmp)
        source_small = root / "source_small.mkv"
        source_long = root / "source_long.mkv"
        write_ffv1_clip(source_small, 3)
        write_ffv1_clip(source_long, 120)
        output_root = root / "out"
        output_root.mkdir()
        data_dir = root / "data"
        db_path = data_dir / "nirmal.sqlite3"
        token1 = "smoke-v2-token-1-" + secrets.token_urlsafe(24)
        token2 = "smoke-v2-token-2-" + secrets.token_urlsafe(24)
        token3 = "smoke-v2-token-3-" + secrets.token_urlsafe(24)
        first: V2Server | None = None
        second: V2Server | None = None
        third: V2Server | None = None
        active: V2Server | None = None

        try:
            # ------------------------------------------------------------
            # Phase 1: honest readiness, models, denied submissions, auth.
            # ------------------------------------------------------------
            first = V2Server(data_dir, token1).start()
            active = first
            check(
                "ready line advertises protocol-v2 server",
                first.ready_line.startswith(READY_PREFIX)
                and set(first.ready)
                == {"type", "protocol_version", "protocol_versions", "port", "session_id"}
                and first.ready["type"] == "nirmal.server.ready"
                and first.ready["protocol_version"] == 2
                and first.ready["protocol_versions"] == [1, 2]
                and 0 < first.port < 65536
                and str(uuid.UUID(first.session_id)) == first.session_id,
                first.ready_line,
            )

            health = first.request("GET", "/api/v2/health")
            health_body = response_json(health)
            check(
                "v2 health reports honest availability",
                health.status_code == 200
                and isinstance(health_body, dict)
                and set(health_body)
                == {
                    "protocol_version",
                    "session_id",
                    "state",
                    "http_ready",
                    "processing_workers_ready",
                    "available_engine_count",
                    "core_version",
                }
                and health_body["protocol_version"] == 2
                and health_body["session_id"] == first.session_id
                and health_body["state"] == "ready"
                and health_body["http_ready"] is True
                and health_body["processing_workers_ready"] is False
                and health_body["available_engine_count"] == 0
                and isinstance(health_body["core_version"], str)
                and bool(health_body["core_version"]),
                (health.status_code, health_body),
            )
            check(
                "missing bearer is 401 unauthorized",
                error_ok(first.request("GET", "/api/v2/health", auth=False), 401, "unauthorized"),
            )
            check(
                "wrong bearer is 401 unauthorized",
                error_ok(
                    first.request("GET", "/api/v2/health", headers={"Authorization": "Bearer wrong"}),
                    401,
                    "unauthorized",
                ),
            )

            models_response = first.request("GET", "/api/v2/models")
            models_body = response_json(models_response)
            models = models_body.get("models") if isinstance(models_body, dict) else None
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
            check(
                "model registry lists unverified unselectable models",
                models_response.status_code == 200
                and isinstance(models, list)
                and bool(models)
                and all(
                    isinstance(model, dict)
                    and required_model_fields <= set(model)
                    and model["verification_state"] == "unverified"
                    and model["selectable"] is False
                    for model in models
                )
                and {"fast.span", "fast.realesrgan-x4plus", "temporal.realbasicvsr"}
                <= {model["model_id"] for model in models},
                (models_response.status_code, models),
            )

            check(
                "restore_only job submission denied while workers are unavailable",
                error_ok(
                    first.request("POST", "/api/v2/jobs", restore_job_body(source_small, output_root)),
                    503,
                    "workers_not_ready",
                    retryable=True,
                ),
            )
            check(
                "combined job submission rejected as unsupported",
                error_ok(
                    first.request("POST", "/api/v2/jobs", combined_job_body(source_small, output_root)),
                    422,
                    "unsupported_mode",
                    field="mode",
                ),
            )
            check(
                "unverified upscale model job is denied",
                error_ok(
                    first.request(
                        "POST",
                        "/api/v2/jobs",
                        upscale_job_body(source_small, output_root, UNVERIFIED_MODEL_ID),
                    ),
                    409,
                    "model_unverified",
                ),
            )
            check(
                "unregistered model job is rejected at upscale.model_id",
                error_ok(
                    first.request(
                        "POST",
                        "/api/v2/jobs",
                        upscale_job_body(source_small, output_root, "fast.not-registered"),
                    ),
                    422,
                    "validation_error",
                    field="upscale.model_id",
                ),
            )
            check(
                "unknown top-level job field is rejected",
                error_ok(
                    first.request(
                        "POST",
                        "/api/v2/jobs",
                        dict(restore_job_body(source_small, output_root), unexpected=True),
                    ),
                    422,
                    "validation_error",
                    field="unexpected",
                ),
            )
            check(
                "restore_only batch submission denied while workers are unavailable",
                error_ok(
                    first.request("POST", "/api/v2/batches", restore_batch_body(source_small, output_root)),
                    503,
                    "workers_not_ready",
                    retryable=True,
                ),
            )
            check(
                "combined batch submission rejected as unsupported",
                error_ok(
                    first.request("POST", "/api/v2/batches", combined_batch_body(source_small, output_root)),
                    422,
                    "unsupported_mode",
                    field="mode",
                ),
            )
            check(
                "unverified upscale model batch is denied",
                error_ok(
                    first.request(
                        "POST",
                        "/api/v2/batches",
                        upscale_batch_body(source_small, output_root, UNVERIFIED_MODEL_ID),
                    ),
                    409,
                    "model_unverified",
                ),
            )
            check(
                "unregistered model batch is rejected at upscale.model_id",
                error_ok(
                    first.request(
                        "POST",
                        "/api/v2/batches",
                        upscale_batch_body(source_small, output_root, "fast.not-registered"),
                    ),
                    422,
                    "validation_error",
                    field="upscale.model_id",
                ),
            )
            check(
                "denied submissions leave zero v2 rows and events",
                v2_table_counts(db_path)
                == {"v2_batches": 0, "v2_jobs": 0, "v2_events": 0, "job_parts": 0},
                v2_table_counts(db_path),
            )
            missing_id = str(uuid.uuid4())
            check(
                "unknown v2 job and batch reads are 404",
                error_ok(first.request("GET", f"/api/v2/jobs/{missing_id}"), 404, "not_found")
                and error_ok(first.request("GET", f"/api/v2/batches/{missing_id}"), 404, "not_found"),
            )
            check(
                "unknown v2 stop and discard are 404",
                error_ok(first.request("POST", f"/api/v2/jobs/{missing_id}/stop"), 404, "not_found")
                and error_ok(
                    first.request(
                        "POST",
                        f"/api/v2/jobs/{missing_id}/discard",
                        {"artifact_ids": ["part-id"]},
                    ),
                    404,
                    "not_found",
                ),
            )

            # Query-string tokens are rejected at the WebSocket handshake.
            query_status: int | None = None
            try:
                with connect(f"{first.ws_url}?token={token1}", proxy=None, open_timeout=5):
                    query_status = 200
            except InvalidStatus as exc:
                query_status = exc.response.status_code
            check("WebSocket query-string token rejected at handshake with 403", query_status == 403, query_status)

            auth_failures = (
                ("wrong token", json.dumps({"type": "auth", "protocol_version": 2, "token": "x" * len(token1)})),
                ("wrong protocol version", json.dumps({"type": "auth", "protocol_version": 1, "token": token1})),
                (
                    "extra auth field",
                    json.dumps(
                        {"type": "auth", "protocol_version": 2, "token": token1, "extra": True}
                    ),
                ),
                ("non-object auth frame", json.dumps(["auth", 2, token1])),
                ("malformed auth JSON", "{nope"),
            )
            for label, frame in auth_failures:
                with websocket(first) as socket:
                    socket.send(frame)
                    close_code, unexpected = wait_close(socket)
                check(f"WebSocket {label} closes with 1008", close_code == 1008, (close_code, unexpected))

            malformed_subscriptions = (
                ("non-subscribe type", {"type": "ping"}),
                (
                    "missing after_seq",
                    {"type": "subscribe", "batch_ids": [str(uuid.uuid4())]},
                ),
                (
                    "both batch_ids and job_ids",
                    {
                        "type": "subscribe",
                        "batch_ids": [str(uuid.uuid4())],
                        "job_ids": [str(uuid.uuid4())],
                        "after_seq": 0,
                    },
                ),
                (
                    "boolean after_seq",
                    {"type": "subscribe", "batch_ids": [str(uuid.uuid4())], "after_seq": True},
                ),
                (
                    "negative after_seq",
                    {"type": "subscribe", "batch_ids": [str(uuid.uuid4())], "after_seq": -1},
                ),
                (
                    "extra subscription field",
                    {
                        "type": "subscribe",
                        "batch_ids": [str(uuid.uuid4())],
                        "after_seq": 0,
                        "extra": 1,
                    },
                ),
                ("invalid batch UUID", {"type": "subscribe", "batch_ids": ["not-a-uuid"], "after_seq": 0}),
                ("empty job_ids", {"type": "subscribe", "job_ids": [], "after_seq": 0}),
            )
            for label, frame in malformed_subscriptions:
                with websocket(first) as socket:
                    authenticate(socket, first)
                    socket.send(json.dumps(frame))
                    close_code, unexpected = wait_close(socket)
                check(f"WebSocket subscription {label} closes with 1008", close_code == 1008, (close_code, unexpected))

            with websocket(first) as socket:
                authenticate(socket, first)
                socket.send("{nope")
                close_code, unexpected = wait_close(socket)
            check(
                "WebSocket post-auth malformed JSON closes with 1008",
                close_code == 1008,
                (close_code, unexpected),
            )

            unknown_job = str(uuid.uuid4())
            with websocket(first) as socket:
                authenticate(socket, first)
                socket.send(json.dumps({"type": "subscribe", "job_ids": [unknown_job], "after_seq": 0}))
                first_error = recv_json(socket)
                socket.send(json.dumps({"type": "subscribe", "job_ids": [unknown_job], "after_seq": 0}))
                second_error = recv_json(socket)
                error_shape_ok = all(
                    set(err) == {"protocol_version", "type", "error"}
                    and err["protocol_version"] == 2
                    and err["type"] == "error"
                    and err["error"]["code"] == "not_found"
                    and err["error"]["retryable"] is False
                    for err in (first_error, second_error)
                )
            check(
                "unknown job subscription returns error frame and keeps socket usable",
                error_shape_ok,
                (first_error, second_error),
            )

            status, code, elapsed = first.shutdown()
            active = None
            check(
                "first server shuts down cleanly",
                status == 202 and code == 0 and elapsed < 5,
                (status, code, elapsed),
            )
            check(
                "first server stdout contains only the ready line",
                len(first.stdout) == 1 and first.stdout[0].startswith(READY_PREFIX),
                first.stdout,
            )

            # ------------------------------------------------------------
            # Seed protocol fixtures while the server is down.
            # ------------------------------------------------------------
            output_basic = root / "out-basic"
            output_basic.mkdir()
            output_pub = root / "output"
            parts_dir = output_pub / "parts"
            parts_dir.mkdir(parents=True)
            outside_file = root / "escape.mkv"
            outside_file.write_bytes(b"must not be deleted")

            temporary_part = parts_dir / "part-0000.tmp.mkv"
            write_ffv1_clip(temporary_part, 60)
            part_meta = clip_metadata(temporary_part)

            with JobStore(db_path) as store:
                seeded_basic = seed_v2_batch(
                    store, source=source_small, output_root=output_basic, frame_count=3
                )
                batch1 = seeded_basic["batch_id"]
                job1 = seeded_basic["job_id"]

                seeded_pub = seed_v2_batch(
                    store,
                    source=source_long,
                    output_root=output_pub,
                    frame_count=120,
                    fps_num=1,
                    fps_den=1,
                    duration_seconds=120.0,
                    segment_settings=segmentation(enabled=True, target=60),
                )
                batch2 = seeded_pub["batch_id"]
                job2 = seeded_pub["job_id"]
                expected_output = output_pub / f"{source_long.stem}.restored.mkv"
                expected_partial = output_pub / f"{source_long.stem}.partial.mkv"
                check(
                    "seeded segmentation plan has two 60-frame parts",
                    seeded_pub["output_path"] == expected_output
                    and [
                        (item["part_index"], item["start_frame"], item["end_frame"], item["frame_count"])
                        for item in store.get_v2_job(job2)["segment_plan"]
                    ]
                    == [(0, 0, 59, 60), (1, 60, 119, 60)],
                    store.get_v2_job(job2)["segment_plan"],
                )

                ready_part = store.create_job_part(
                    job2,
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
                expected_verification = {
                    "verdict": "pass",
                    "playable": True,
                    "frame_count": 60,
                    "first_pts": part_meta["first_pts"],
                    "last_pts": part_meta["last_pts"],
                    "time_base_num": part_meta["time_base_num"],
                    "time_base_den": part_meta["time_base_den"],
                }
                check(
                    "real part publication verifies media and renames atomically",
                    part_meta["frame_count"] == 60
                    and committed["state"] == "ready"
                    and committed["frame_count"] == 60
                    and committed["sha256"] == hashlib.sha256(final_part_path.read_bytes()).hexdigest()
                    and committed["verification_result"] == expected_verification
                    and not temporary_part.exists()
                    and final_part_path.is_file(),
                    (part_meta, committed),
                )

                unsafe_part = store.create_job_part(
                    job2,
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
                # No v2 worker exists. This test-only fixture records the active
                # runner state needed to exercise graceful Stop and discard.
                with store._tx() as (connection, _events):
                    connection.execute("UPDATE v2_jobs SET state='upscaling' WHERE job_id=?", (job2,))
                check(
                    "seeded fixture cursors match protocol contract",
                    store.get_v2_job(job1)["event_cursor"] == 1
                    and store.v2_event_cursor(batch1) == 2
                    and store.get_v2_job(job2)["event_cursor"] == 2
                    and store.v2_event_cursor(batch2) == 3,
                    (
                        store.get_v2_job(job1)["event_cursor"],
                        store.v2_event_cursor(batch1),
                        store.get_v2_job(job2)["event_cursor"],
                        store.v2_event_cursor(batch2),
                    ),
                )

            # ------------------------------------------------------------
            # Phase 2: replay, cursor, live stop, partial publication, discard.
            # ------------------------------------------------------------
            second = V2Server(data_dir, token2).start()
            active = second
            check(
                "restart issues a new session and rejects previous token",
                second.session_id != first.session_id
                and error_ok(
                    second.request(
                        "GET",
                        "/api/v2/health",
                        auth=False,
                        headers={"Authorization": f"Bearer {token1}"},
                    ),
                    401,
                    "unauthorized",
                ),
                second.session_id,
            )

            persisted_batch1 = response_json(second.request("GET", f"/api/v2/batches/{batch1}"))
            check(
                "seeded batch snapshot persists across restart",
                isinstance(persisted_batch1, dict)
                and persisted_batch1["event_cursor"] == 2
                and persisted_batch1["state"] == "queued"
                and persisted_batch1["manifest"][0]["job_id"] == job1,
                persisted_batch1,
            )
            seeded_job2 = response_json(second.request("GET", f"/api/v2/jobs/{job2}"))
            check(
                "seeded active job and verified part persist across restart",
                isinstance(seeded_job2, dict)
                and seeded_job2["state"] == "upscaling"
                and seeded_job2["event_cursor"] == 2
                and seeded_job2["output_path"] == str(expected_output)
                and seeded_job2["partial_output_path"] is None
                and seeded_job2["ready_part_paths"] == ["parts/part-0000.mkv"]
                and [part["state"] for part in seeded_job2["parts"]] == ["ready", "failed"]
                and seeded_job2["parts"][0]["sha256"] == committed["sha256"],
                seeded_job2,
            )

            # Cursors newer than the durable high-water mark close with 1008.
            with websocket(second) as socket:
                authenticate(socket, second)
                socket.send(json.dumps({"type": "subscribe", "batch_ids": [batch1], "after_seq": 3}))
                close_code, unexpected = wait_close(socket)
            check(
                "WebSocket cursor beyond high-water mark closes with 1008",
                close_code == 1008,
                (close_code, unexpected),
            )

            # Unknown job subscription reports an error frame, then the same
            # socket can subscribe to a real batch and replay from the cursor.
            with websocket(second) as socket:
                authenticate(socket, second)
                socket.send(
                    json.dumps({"type": "subscribe", "job_ids": [str(uuid.uuid4())], "after_seq": 0})
                )
                error_frame = recv_json(socket)
                socket.send(json.dumps({"type": "subscribe", "batch_ids": [batch1], "after_seq": 0}))
                recovered = recv_many(socket, 2)
                check(
                    "unknown job error frame is followed by successful subscription on same socket",
                    set(error_frame) == {"protocol_version", "type", "error"}
                    and error_frame["protocol_version"] == 2
                    and error_frame["type"] == "error"
                    and error_frame["error"]["code"] == "not_found"
                    and error_frame["error"]["retryable"] is False
                    and is_v2_event(
                        recovered[0],
                        batch_id=batch1,
                        event_type="batch.snapshot",
                        seq=1,
                        job_id=None,
                        job_seq=None,
                    )
                    and is_v2_event(
                        recovered[1],
                        batch_id=batch1,
                        event_type="batch.item",
                        seq=2,
                        job_id=job1,
                        job_seq=1,
                    )
                    and recovered[1]["data"]
                    == {
                        "batch_id": batch1,
                        "input": str(source_small),
                        "job_id": job1,
                        "state": "queued",
                        "error": None,
                    },
                    (error_frame, recovered),
                )

            with websocket(second) as socket:
                authenticate(socket, second)
                socket.send(json.dumps({"type": "subscribe", "batch_ids": [batch1], "after_seq": 1}))
                one_after = recv_json(socket)
                check(
                    "WebSocket after_seq cursor replays only later events",
                    is_v2_event(
                        one_after,
                        batch_id=batch1,
                        event_type="batch.item",
                        seq=2,
                        job_id=job1,
                        job_seq=1,
                    ),
                    one_after,
                )

            # Live Stop of a queued protocol fixture, plus durable replay.
            with websocket(second) as socket_batch, websocket(second) as socket_job:
                authenticate(socket_batch, second)
                socket_batch.send(json.dumps({"type": "subscribe", "batch_ids": [batch1], "after_seq": 0}))
                initial_batch = recv_many(socket_batch, 2)
                authenticate(socket_job, second)
                socket_job.send(json.dumps({"type": "subscribe", "job_ids": [job1], "after_seq": 0}))
                initial_job = recv_many(socket_job, 2)
                check(
                    "batch and job subscriptions both replay batch stream",
                    [event["seq"] for event in initial_batch] == [1, 2]
                    and [event["seq"] for event in initial_job] == [1, 2]
                    and [event["type"] for event in initial_job] == ["batch.snapshot", "batch.item"],
                    (initial_batch, initial_job),
                )

                stop_response = second.request("POST", f"/api/v2/jobs/{job1}/stop")
                stop_body = response_json(stop_response)
                batch_after_stop = response_json(second.request("GET", f"/api/v2/batches/{batch1}"))
                check(
                    "stop on queued fixture transitions to stopped",
                    stop_response.status_code == 202
                    and isinstance(stop_body, dict)
                    and stop_body["state"] == "stopped"
                    and stop_body["requested_action"] is None
                    and isinstance(batch_after_stop, dict)
                    and batch_after_stop["state"] == "stopped"
                    and batch_after_stop["event_cursor"] == 3,
                    (stop_response.status_code, stop_body, batch_after_stop),
                )
                stop_batch_event = recv_json(socket_batch)
                stop_job_event = recv_json(socket_job)
                expected_stop_data = {
                    "job_id": job1,
                    "state": "stopped",
                    "completed_percent": 0,
                    "ready_part_ids": [],
                    "partial_ready_part_ids": [],
                    "partial_output_path": None,
                    "resume_eligible": False,
                    "assembly_error": None,
                }
                check(
                    "live job.stopped event reaches both subscriptions",
                    all(
                        is_v2_event(
                            event,
                            batch_id=batch1,
                            event_type="job.stopped",
                            seq=3,
                            job_id=job1,
                            job_seq=2,
                        )
                        and event["data"] == expected_stop_data
                        for event in (stop_batch_event, stop_job_event)
                    ),
                    (stop_batch_event, stop_job_event),
                )
                repeated = second.request("POST", f"/api/v2/jobs/{job1}/stop")
                repeated_body = response_json(repeated)
                check(
                    "repeated stop is idempotent and emits no duplicate event",
                    repeated.status_code == 200
                    and isinstance(repeated_body, dict)
                    and repeated_body["state"] == "stopped"
                    and no_message(socket_batch)
                    and no_message(socket_job),
                    (repeated.status_code, repeated_body),
                )

            with websocket(second) as socket:
                authenticate(socket, second)
                socket.send(json.dumps({"type": "subscribe", "batch_ids": [batch1], "after_seq": 2}))
                replay = recv_json(socket)
                check(
                    "cursor replay returns durable job.stopped and nothing extra",
                    is_v2_event(
                        replay,
                        batch_id=batch1,
                        event_type="job.stopped",
                        seq=3,
                        job_id=job1,
                        job_seq=2,
                    )
                    and no_message(socket),
                    replay,
                )
            with websocket(second) as socket:
                authenticate(socket, second)
                socket.send(json.dumps({"type": "subscribe", "batch_ids": [batch1], "after_seq": 0}))
                full = recv_many(socket, 3)
                check(
                    "full replay returns all three batch events in order",
                    [event["seq"] for event in full] == [1, 2, 3],
                    [event["seq"] for event in full],
                )

            # Active Stop with verified part, partial output publication, discard.
            events_all: list[dict[str, Any]] = []
            with websocket(second) as socket:
                authenticate(socket, second)
                socket.send(json.dumps({"type": "subscribe", "job_ids": [job2], "after_seq": 0}))
                initial = recv_many(socket, 3)
                check(
                    "active fixture replay includes verified part.ready event",
                    is_v2_event(
                        initial[0],
                        batch_id=batch2,
                        event_type="batch.snapshot",
                        seq=1,
                        job_id=None,
                        job_seq=None,
                    )
                    and is_v2_event(
                        initial[1],
                        batch_id=batch2,
                        event_type="batch.item",
                        seq=2,
                        job_id=job2,
                        job_seq=1,
                    )
                    and is_v2_event(
                        initial[2],
                        batch_id=batch2,
                        event_type="part.ready",
                        seq=3,
                        job_id=job2,
                        job_seq=2,
                    )
                    and initial[2]["data"]["part_id"] == ready_part["part_id"]
                    and initial[2]["data"]["state"] == "ready"
                    and initial[2]["data"]["sha256"] == committed["sha256"]
                    and initial[2]["data"]["frame_count"] == 60
                    and initial[2]["data"]["verification_result"]["playable"] is True,
                    initial,
                )
                events_all.extend(initial)

                active_stop = second.request("POST", f"/api/v2/jobs/{job2}/stop")
                active_stop_body = response_json(active_stop)
                stopping_batch = response_json(second.request("GET", f"/api/v2/batches/{batch2}"))
                check(
                    "stop on active fixture enters draining stopping state",
                    active_stop.status_code == 202
                    and isinstance(active_stop_body, dict)
                    and active_stop_body["state"] == "stopping"
                    and active_stop_body["requested_action"] == "stop"
                    and isinstance(stopping_batch, dict)
                    and stopping_batch["state"] == "stopping"
                    and stopping_batch["event_cursor"] == 4,
                    (active_stop.status_code, active_stop_body, stopping_batch),
                )
                stopping_event = recv_json(socket)
                check(
                    "live job.stopping event reports draining contract",
                    is_v2_event(
                        stopping_event,
                        batch_id=batch2,
                        event_type="job.stopping",
                        seq=4,
                        job_id=job2,
                        job_seq=3,
                    )
                    and stopping_event["data"]
                    == {
                        "job_id": job2,
                        "state": "stopping",
                        "draining": True,
                        "last_committed_frame": None,
                        "last_committed_pts": None,
                    },
                    stopping_event,
                )
                events_all.append(stopping_event)

                repeated_active = second.request("POST", f"/api/v2/jobs/{job2}/stop")
                repeated_active_body = response_json(repeated_active)
                check(
                    "repeated stop while draining is idempotent and emits no event",
                    repeated_active.status_code == 200
                    and isinstance(repeated_active_body, dict)
                    and repeated_active_body["state"] == "stopping"
                    and repeated_active_body["requested_action"] == "stop"
                    and no_message(socket),
                    (repeated_active.status_code, repeated_active_body),
                )

                write_ffv1_clip(expected_partial, 60)
                check(
                    "real partial output fixture matches verified part media metadata",
                    clip_metadata(expected_partial) == part_meta,
                    clip_metadata(expected_partial),
                )

                # No worker exists to assemble this. The test publishes through
                # the real store API only after assembly_verified=True.
                with JobStore(db_path) as writer:
                    completed = writer.complete_v2_stop(
                        job2,
                        partial_output_path=str(expected_partial),
                        assembly_verified=True,
                    )
                check(
                    "verified stop completion publishes partial output path and clears stop request",
                    completed["state"] == "stopped"
                    and completed["requested_action"] is None
                    and completed["partial_output_path"] == str(expected_partial)
                    and completed["ready_part_paths"] == ["parts/part-0000.mkv"]
                    and completed["resume_eligible"] is False
                    and completed["event_cursor"] == 5
                    and [part["state"] for part in completed["parts"]] == ["ready", "failed"],
                    completed,
                )

                partial_event = recv_json(socket)
                stopped_event = recv_json(socket)
                check(
                    "live output.partial_ready event carries verified media metadata",
                    is_v2_event(
                        partial_event,
                        batch_id=batch2,
                        event_type="output.partial_ready",
                        seq=5,
                        job_id=job2,
                        job_seq=4,
                    )
                    and partial_event["data"]
                    == {
                        "job_id": job2,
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
                    },
                    partial_event,
                )
                check(
                    "live stopped event references committed part and partial output",
                    is_v2_event(
                        stopped_event,
                        batch_id=batch2,
                        event_type="job.stopped",
                        seq=6,
                        job_id=job2,
                        job_seq=5,
                    )
                    and stopped_event["data"]
                    == {
                        "job_id": job2,
                        "state": "stopped",
                        "completed_percent": 50,
                        "ready_part_ids": [ready_part["part_id"]],
                        "partial_ready_part_ids": [],
                        "partial_output_path": str(expected_partial),
                        "resume_eligible": False,
                        "assembly_error": None,
                        "committed_part_ids": [ready_part["part_id"]],
                    },
                    stopped_event,
                )
                events_all.extend([partial_event, stopped_event])

            final_job = response_json(second.request("GET", f"/api/v2/jobs/{job2}"))
            final_batch = response_json(second.request("GET", f"/api/v2/batches/{batch2}"))
            check(
                "stopped job and batch snapshots expose partial output and final output untouched",
                isinstance(final_job, dict)
                and final_job["state"] == "stopped"
                and final_job["partial_output_path"] == str(expected_partial)
                and final_job["ready_part_paths"] == ["parts/part-0000.mkv"]
                and isinstance(final_batch, dict)
                and final_batch["state"] == "stopped"
                and final_batch["counts"]["cancelled"] == 1
                and final_batch["event_cursor"] == 6
                and expected_partial.is_file()
                and clip_metadata(expected_partial)["frame_count"] == 60
                and not expected_output.exists(),
                (final_job, final_batch),
            )

            check(
                "discard rejects unknown and duplicate artifact ids",
                error_ok(
                    second.request(
                        "POST",
                        f"/api/v2/jobs/{job2}/discard",
                        {"artifact_ids": [str(uuid.uuid4())]},
                    ),
                    422,
                    "validation_error",
                    field="artifact_ids",
                )
                and error_ok(
                    second.request(
                        "POST",
                        f"/api/v2/jobs/{job2}/discard",
                        {"artifact_ids": [ready_part["part_id"], ready_part["part_id"]]},
                    ),
                    422,
                    "validation_error",
                ),
            )
            unsafe_discard = second.request(
                "POST", f"/api/v2/jobs/{job2}/discard", {"artifact_ids": [unsafe_part["part_id"]]}
            )
            check(
                "discard refuses unsafe relative artifact path without touching outside file",
                error_ok(unsafe_discard, 409, "conflict")
                and outside_file.read_bytes() == b"must not be deleted",
                (unsafe_discard.status_code, unsafe_discard.text),
            )
            discard_response = second.request(
                "POST", f"/api/v2/jobs/{job2}/discard", {"artifact_ids": [ready_part["part_id"]]}
            )
            after_discard = response_json(second.request("GET", f"/api/v2/jobs/{job2}"))
            check(
                "discard removes only selected committed part and keeps partial/source/outside files",
                discard_response.status_code == 200
                and response_json(discard_response)
                == {
                    "job_id": job2,
                    "discarded_artifact_ids": [ready_part["part_id"]],
                }
                and not final_part_path.exists()
                and expected_partial.is_file()
                and source_long.is_file()
                and outside_file.read_bytes() == b"must not be deleted"
                and isinstance(after_discard, dict)
                and [part["part_id"] for part in after_discard["parts"]] == [unsafe_part["part_id"]]
                and after_discard["ready_part_paths"] == []
                and after_discard["partial_output_path"] == str(expected_partial)
                and after_discard["event_cursor"] == 5,
                (discard_response.status_code, after_discard),
            )
            check(
                "discarding an already discarded artifact is rejected",
                error_ok(
                    second.request(
                        "POST",
                        f"/api/v2/jobs/{job2}/discard",
                        {"artifact_ids": [ready_part["part_id"]]},
                    ),
                    422,
                    "validation_error",
                    field="artifact_ids",
                ),
            )

            persisted_job1 = response_json(second.request("GET", f"/api/v2/jobs/{job1}"))
            persisted_job2 = response_json(second.request("GET", f"/api/v2/jobs/{job2}"))
            persisted_batch2 = response_json(second.request("GET", f"/api/v2/batches/{batch2}"))

            status, code, elapsed = second.shutdown()
            active = None
            check(
                "second server shuts down cleanly",
                status == 202 and code == 0 and elapsed < 5,
                (status, code, elapsed),
            )

            # ------------------------------------------------------------
            # Phase 3: restart persistence and exact WebSocket event replay.
            # ------------------------------------------------------------
            third = V2Server(data_dir, token3).start()
            active = third
            check(
                "third server issues another session and rejects second token",
                third.session_id != second.session_id
                and error_ok(
                    third.request(
                        "GET",
                        "/api/v2/health",
                        auth=False,
                        headers={"Authorization": f"Bearer {token2}"},
                    ),
                    401,
                    "unauthorized",
                ),
                third.session_id,
            )
            check(
                "jobs and batches survive restart byte-for-byte as JSON snapshots",
                response_json(third.request("GET", f"/api/v2/jobs/{job1}")) == persisted_job1
                and response_json(third.request("GET", f"/api/v2/jobs/{job2}")) == persisted_job2
                and response_json(third.request("GET", f"/api/v2/batches/{batch2}")) == persisted_batch2,
                (
                    response_json(third.request("GET", f"/api/v2/jobs/{job2}")),
                    persisted_job2,
                ),
            )
            with websocket(third) as socket:
                authenticate(socket, third)
                socket.send(json.dumps({"type": "subscribe", "job_ids": [job2], "after_seq": 0}))
                replayed = recv_many(socket, len(events_all))
                check(
                    "restart replays durable event stream exactly for cursor recovery",
                    replayed == events_all,
                    (replayed, events_all),
                )

            status, code, elapsed = third.shutdown()
            active = None
            check(
                "third server shuts down cleanly",
                status == 202 and code == 0 and elapsed < 5,
                (status, code, elapsed),
            )

            # ------------------------------------------------------------
            # Phase 4: direct store publication guards with real media.
            # ------------------------------------------------------------
            source_meta = clip_metadata(source_small)
            with JobStore(root / "guards.sqlite3") as store:
                root_corrupt = root / "guards" / "corrupt"
                (root_corrupt / "parts").mkdir(parents=True)
                corrupt_seed = seed_v2_batch(
                    store, source=source_small, output_root=root_corrupt, frame_count=3
                )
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
                corrupt_refused = False
                try:
                    store.publish_job_part(
                        corrupt_part["part_id"], corrupt_temp, corrupt_destination, frame_count=3
                    )
                except ValidationFailure:
                    corrupt_refused = True
                corrupt_after = store.get_job_part(corrupt_part["part_id"])
                check(
                    "corrupt part publication is refused and marked failed",
                    corrupt_refused
                    and corrupt_after["state"] == "failed"
                    and corrupt_after["failure_details"]["code"] == "part_verification_failed"
                    and not corrupt_destination.exists()
                    and corrupt_temp.exists(),
                    corrupt_after,
                )

                root_final = root / "guards" / "final-collision"
                root_final.mkdir(parents=True)
                final_seed = seed_v2_batch(
                    store, source=source_small, output_root=root_final, frame_count=3
                )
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
                write_ffv1_clip(collision_temp, 3)
                collision_refused = False
                try:
                    store.publish_job_part(
                        final_part["part_id"],
                        collision_temp,
                        final_seed["output_path"],
                        frame_count=3,
                    )
                except ValidationFailure:
                    collision_refused = True
                final_part_after = store.get_job_part(final_part["part_id"])
                check(
                    "part publication cannot replace the job final output path",
                    collision_refused
                    and not final_seed["output_path"].exists()
                    and final_part_after["state"] == "finalizing",
                    final_part_after,
                )

                root_partial = root / "guards" / "partial-unverified"
                (root_partial / "parts").mkdir(parents=True)
                partial_seed = seed_v2_batch(
                    store, source=source_small, output_root=root_partial, frame_count=3
                )
                partial_job = partial_seed["job_id"]
                partial_part = store.create_job_part(
                    partial_job,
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
                store.transition_job_part(partial_part["part_id"], "processing")
                partial_temp = root_partial / "parts" / "part-0000.tmp.mkv"
                write_ffv1_clip(partial_temp, 3)
                published_partial_part = store.publish_job_part(
                    partial_part["part_id"],
                    partial_temp,
                    root_partial / "parts" / "part-0000.mkv",
                    frame_count=3,
                )
                with store._tx() as (connection, _events):
                    connection.execute("UPDATE v2_jobs SET state='upscaling' WHERE job_id=?", (partial_job,))
                stopping = store.request_v2_stop(partial_job)
                unverified_partial = root_partial / f"{source_small.stem}.partial.mkv"
                write_ffv1_clip(unverified_partial, 3)
                stopped_unverified = store.complete_v2_stop(
                    partial_job,
                    partial_output_path=str(unverified_partial),
                    assembly_verified=False,
                )
                guard_events = store.v2_events_after(partial_seed["batch_id"], 0)
                guard_event_types = [event["type"] for event in guard_events]
                guard_last_data = guard_events[-1]["data"] if guard_events else {}
                check(
                    "partial stop without verified assembly refuses publication",
                    published_partial_part["state"] == "ready"
                    and stopping["snapshot"]["state"] == "stopping"
                    and stopped_unverified["state"] == "stopped"
                    and stopped_unverified["partial_output_path"] is None
                    and guard_event_types
                    == ["batch.snapshot", "batch.item", "part.ready", "job.stopping", "job.stopped"]
                    and guard_last_data.get("partial_output_path") is None
                    and (guard_last_data.get("assembly_error") or {}).get("code")
                    == "output_verification_failed",
                    (stopped_unverified, guard_events),
                )

            # ------------------------------------------------------------
            # Token/log hygiene and gated true-inference declarations.
            # ------------------------------------------------------------
            assert first is not None and second is not None and third is not None
            for label, server, token, allow_rejected_query in (
                ("first", first, token1, True),
                ("second", second, token2, False),
                ("third", third, token3, False),
            ):
                token_lines = [line for line in server.log_text().splitlines() if token in line]
                if allow_rejected_query:
                    rejected_handshake = re.compile(
                        rf"WebSocket /api/v2/events\?token={re.escape(token)}.*403"
                    )
                    ok = all(rejected_handshake.search(line) for line in token_lines)
                else:
                    ok = not token_lines
                check(f"{label} session token is absent from accepted-request/auth logs", ok, token_lines)

            stored_bytes = b"".join(
                path.read_bytes()
                for path in data_dir.rglob("*")
                if path.is_file()
            )
            check(
                "session tokens are not stored in SQLite data files",
                all(token.encode() not in stored_bytes for token in (token1, token2, token3)),
            )
            all_logs = first.log_text() + second.log_text() + third.log_text()
            check(
                "server logs contain no unhandled tracebacks during exercised contracts",
                "Traceback (most recent call last)" not in all_logs,
                all_logs[-2000:],
            )

            print("\nGated true-inference checks (not executed; no pass claimed):", flush=True)
            gated(
                "real restore_only inference and final output publication",
                "no v2 processing worker is ready (processing_workers_ready=false, NIR-001 pending)",
            )
            gated(
                "real upscale_only inference with verified model artifact",
                "all registry models are unverified/selectable=false and available_engine_count=0 (NIR-002)",
            )
            gated(
                "real restore_then_upscale combined inference",
                "no processing worker and no verified/selectable upscaler model; submissions are denied",
            )
            gated(
                "worker-driven active Stop draining, partial assembly, and verification",
                "no live worker exists; Stop/partial publication was exercised with explicit protocol fixtures only",
            )
            gated(
                "real GPU/runtime timing and quality measurements",
                "no GPU inference run is performed by this API contract smoke (NIR-008/NIR-011)",
            )
        finally:
            if active is not None:
                active.stop()


def main() -> int:
    try:
        run_smoke()
    except Exception as exc:  # keep summary/exit contract even on harness failure
        failures.append(f"unexpected exception: {exc!r}")
        traceback.print_exc()
    print(
        f"\n{passed} passed, {len(failures)} failed, {gated_count} gated"
        + (": " + "; ".join(failures) if failures else ""),
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
