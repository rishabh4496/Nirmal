from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import httpx
from fastapi.testclient import TestClient

from nirmal.api import preview as preview_api
from nirmal.api import server as server_api
from nirmal.api.v2_dispatch import V2JobDispatcher
from nirmal.api.app import create_app
from nirmal.core import JobStore
from nirmal.core.errors import ConflictError

TOKEN = "wave2-preview-integration-token-abcdefghijklmnopqrstuvwxyz"
PORT = 43187


def _app_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, JobStore]:
    monkeypatch.setenv("NIRMAL_ALLOWED_ORIGIN", "http://tauri.localhost")
    store = JobStore(tmp_path / "api.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=PORT,
        session_id=str(uuid.uuid4()),
        on_shutdown=lambda: None,
    )
    return TestClient(app, base_url=f"http://127.0.0.1:{PORT}"), store


def test_cors_keeps_default_headers_and_allows_head_and_nirmal_filename(tmp_path, monkeypatch):
    client, store = _app_client(tmp_path, monkeypatch)
    with client, store:
        default = client.options(
            "/api/v2/health",
            headers={
                "Origin": "http://tauri.localhost",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert default.status_code == 204
        assert default.headers["access-control-allow-headers"] == "Authorization, Content-Type"

        head = client.options(
            "/api/v2/health",
            headers={
                "Origin": "http://tauri.localhost",
                "Access-Control-Request-Method": "HEAD",
                "Access-Control-Request-Headers": "authorization, x-nirmal-filename",
            },
        )
        assert head.status_code == 204
        assert "HEAD" in head.headers["access-control-allow-methods"]
        assert "X-Nirmal-Filename" in head.headers["access-control-allow-headers"]


def test_dev_core_file_is_atomically_written_with_live_connection_fields(tmp_path):
    target = tmp_path / "development" / "core.json"
    server_api._write_dev_core_file(target, 50123, TOKEN)
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "connected": True,
        "port": 50123,
        "sessionToken": TOKEN,
        "statusMessage": "Connected to local nirmal-core",
    }
    assert list(target.parent.glob("*.tmp")) == []


def test_dev_core_file_is_removed_when_server_exits_before_startup(tmp_path, monkeypatch):
    target = tmp_path / "stale-development-core.json"
    target.write_text("stale", encoding="utf-8")
    monkeypatch.setenv("NIRMAL_DEV_CORE_FILE", str(target))
    monkeypatch.delenv("NIRMAL_SESSION_TOKEN", raising=False)

    assert server_api.main(["--host", "0.0.0.0"]) == 2
    assert not target.exists()


def test_real_server_publishes_dev_core_file_after_ready_and_removes_it_on_exit(tmp_path):
    repository_root = Path(__file__).resolve().parents[2]
    ready_file = tmp_path / "development-core.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository_root / "nirmal-core") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["NIRMAL_SESSION_TOKEN"] = TOKEN
    environment["NIRMAL_DEV_CORE_FILE"] = str(ready_file)
    process = subprocess.Popen(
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
            str(tmp_path / "server-data"),
        ],
        cwd=repository_root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    ready_lines: queue.Queue[str] = queue.Queue()
    reader = threading.Thread(
        target=lambda: ready_lines.put(process.stdout.readline() if process.stdout is not None else ""),
        daemon=True,
    )
    reader.start()
    try:
        ready_line = ready_lines.get(timeout=30)
        assert ready_line.startswith("NIRMAL_READY ")
        ready = json.loads(ready_line.removeprefix("NIRMAL_READY "))
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        status = json.loads(ready_file.read_text(encoding="utf-8"))
        assert status == {
            "connected": True,
            "port": ready["port"],
            "sessionToken": TOKEN,
            "statusMessage": "Connected to local nirmal-core",
        }
        response = httpx.post(
            f"http://127.0.0.1:{ready['port']}/api/v1/shutdown",
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=5,
        )
        assert response.status_code == 202
        assert process.wait(timeout=10) == 0
        assert not ready_file.exists()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


def test_ws_request_accepts_optional_controls_and_convert_subtitle_modes(tmp_path):
    request = preview_api._InstantFrameWsRequest.model_validate(
        {
            "type": "preview.request",
            "request_seq": 1,
            "path": str(tmp_path / "source.mp4"),
            "media_kind": "video",
            "render_mode": "convert",
            "coverage_mode": "full_frame",
            "sensitivity": None,
            "restore_general_enabled": False,
            "performance_mode": "turbo_trt",
            "convert_settings": {"rate_mode": "crf", "crf": 22},
            "subtitle_preview": {"checkpoint": "faster-whisper-small", "task": "transcribe"},
        }
    )
    assert request.restore_general_enabled is False
    assert request.performance_mode == "turbo_trt"
    assert request.subtitle_preview is not None
    request.render_mode = "subtitle"
    assert request.render_mode == "subtitle"

    frame = np.zeros((64, 128, 3), dtype=np.uint8)
    captioned = preview_api._render_ws_subtitle_preview(
        frame,
        request=request.model_copy(update={"subtitle_preview": {"text": "A local subtitle preview"}}),
        selected_index=0,
        source_path=tmp_path / "source.mp4",
        media_kind="video",
        runtime=None,
    )
    assert captioned.shape == frame.shape
    assert not np.array_equal(captioned, frame)


def test_ws_restore_general_off_keeps_face_and_upscale_stages(monkeypatch):
    request = preview_api._InstantFrameWsRequest.model_validate(
        {
            "type": "preview.request",
            "request_seq": 2,
            "path": "C:/media/source.mp4",
            "media_kind": "video",
            "render_mode": "multi",
            "coverage_mode": "full_frame",
            "restore_general_enabled": False,
            "face_identity": {"face_enhancement_enabled": True},
            "upscale_model_id": "local-upscaler",
        }
    )
    calls: list[str] = []

    def unexpected_general(*_args, **_kwargs):
        raise AssertionError("general restoration must be skipped")

    monkeypatch.setattr(preview_api, "_demosaic", unexpected_general)
    monkeypatch.setattr(preview_api, "_deblur_frame", unexpected_general)
    monkeypatch.setattr(
        preview_api,
        "_restore_faces_frame",
        lambda pixels, **_kwargs: (calls.append("face") or pixels + 2, "face:test"),
    )
    monkeypatch.setattr(preview_api, "_selected_upscale_model", lambda *_args: "local-upscaler")
    monkeypatch.setattr(
        preview_api,
        "_upscale",
        lambda pixels, *_args, **_kwargs: calls.append("upscale") or pixels + 1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    output, _used = preview_api._run_native_ws_specialist_pass(
        tier=2,
        center_frame=frame,
        window_frames=[frame],
        window_indices=[0],
        media_kind="video",
        center_pos=0,
        selected_index=0,
        request=request,
        manifest_path=None,
        runtime=None,
        cancel_event=__import__("threading").Event(),
        cancel_check=lambda: None,
        use_cuda=False,
    )
    assert calls == ["face", "upscale"]
    assert np.all(output == 3)


def test_ws_tier1_uses_prior_demosaic_rescue_when_kiyo_v4_weights_are_missing(monkeypatch):
    """Wave 7 root-cause fix: missing kiyo-v4 weights fail loudly with 503 weights_missing instead of painting a synthetic 12x12 grid."""
    request = preview_api._InstantFrameWsRequest.model_validate(
        {
            "type": "preview.request",
            "request_seq": 3,
            "path": "C:/media/source.mp4",
            "media_kind": "video",
            "render_mode": "demosaic",
            "coverage_mode": "full_frame",
            "restoration_model_id": "kiyo-ltx-v1.2",
        }
    )
    monkeypatch.setattr(
        preview_api,
        "_demosaic",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("kiyo-v4 weights are missing")),
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(preview_api._PreviewFault) as exc_info:
        preview_api._run_native_ws_specialist_pass(
            tier=1,
            center_frame=frame,
            window_frames=[frame, frame, frame],
            window_indices=[0, 1, 2],
            media_kind="video",
            center_pos=1,
            selected_index=1,
            request=request,
            manifest_path=None,
            runtime=None,
            cancel_event=__import__("threading").Event(),
            cancel_check=lambda: None,
            use_cuda=False,
        )
    assert exc_info.value.status == 503
    assert exc_info.value.code == "weights_missing"


def test_ws_identity_lock_uses_reference_face_and_closes_locker(monkeypatch, tmp_path):
    from nirmal.engines import face_identity

    reference = tmp_path / "reference.png"
    reference.write_bytes(b"local image fixture")
    calls: list[object] = []

    class Locker:
        def __init__(self, config):
            calls.append(("config", config))

        def select_anchor(self, _frames, *, reference_face_path=None, reference_frame_index=None):
            calls.append(("anchor", reference_face_path, reference_frame_index))

        def process_frame(self, pixels, *, frame_index):
            calls.append(("frame", frame_index))
            return pixels + 5

        def process_frames(self, _frames):
            raise AssertionError("explicit reference should select the anchor directly")

        def close(self):
            calls.append(("close",))

    monkeypatch.setattr(face_identity, "FaceIdentityLocker", Locker)
    request = preview_api._InstantFrameWsRequest.model_validate(
        {
            "type": "preview.request",
            "request_seq": 4,
            "path": "C:/media/source.mp4",
            "media_kind": "video",
            "render_mode": "face",
            "coverage_mode": "full_frame",
            "face_identity": {
                "face_enhancement_enabled": False,
                "face_identity_lock_enabled": True,
                "allow_non_commercial_identity_models": True,
                "reference_face_path": str(reference),
            },
        }
    )
    frame = np.zeros((24, 24, 3), dtype=np.uint8)
    output = preview_api._identity_lock_ws_frame(
        frame,
        request=request,
        selected_index=7,
        source_path=Path("C:/media/source.mp4"),
        media_kind="video",
        runtime=SimpleNamespace(restoration_roots=lambda: []),
    )
    assert np.all(output == 5)
    assert calls[1][0] == "anchor"
    assert Path(calls[1][1]) == reference.resolve()
    assert calls[-1] == ("close",)


def test_ltx_preview_forwards_all_verified_loras_and_rejects_traversal(monkeypatch, tmp_path):
    from nirmal.api import model_hub

    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    records = [
        {"lora_id": "lora-a", "path": str(first)},
        {"lora_id": "lora-b", "path": str(second)},
    ]
    monkeypatch.setattr(model_hub.ModelHub, "_lora_view", staticmethod(lambda record, registered: {"verified": True}))
    calls: dict[str, object] = {}

    class Client:
        def check_availability(self, *, lora_modules=None, probe_runtime=True):
            calls["checked"] = lora_modules
            return SimpleNamespace(available=True, reason=None)

        def restore(self, frames, *, lora_modules=None, **_kwargs):
            calls["restored"] = lora_modules
            return SimpleNamespace(data=frames.tobytes(), shape=frames.shape)

    runtime = SimpleNamespace(
        restoration_roots=lambda: [tmp_path],
        ltx_python=lambda: "local-python.exe",
        manifest=SimpleNamespace(loras=lambda: records),
        ltx_client=lambda *_args: Client(),
    )
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    modules = [
        preview_api._LoraModuleBody(module_id="lora-a", path=str(first), strength=0.4),
        preview_api._LoraModuleBody(module_id="lora-b", path=str(second), strength=1.2),
    ]
    output = preview_api._demosaic_ltx([frame, frame, frame], runtime=runtime, lora_modules=modules)
    expected = [(str(first.resolve()), 0.4), (str(second.resolve()), 1.2)]
    assert calls["checked"] == expected
    assert calls["restored"] == expected
    assert np.array_equal(output, frame)

    traversal = preview_api._LoraModuleBody(
        module_id="lora-a",
        path=str(tmp_path / ".." / first.name),
        strength=0.4,
    )
    with pytest.raises(RuntimeError, match="traversal"):
        preview_api._demosaic_ltx([frame, frame, frame], runtime=runtime, lora_modules=[traversal])


def test_v2_discard_checks_job_and_part_state_before_unlink_and_cancel_is_rejected(tmp_path):
    request = {
        "sources": [{"kind": "file", "path": "C:/media/wave2.mkv"}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-v4"},
        "upscale": None,
        "subtitle": None,
        "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
        "output": {"output_root": "C:/out/wave2", "temp_root": None, "container": "auto", "codec": "h264", "quality": "same_as_source", "overwrite": "reject", "color_policy": "sdr_bt709_only"},
    }
    with JobStore(tmp_path / "store.sqlite3") as store:
        batch_id, job_id = str(uuid.uuid4()), str(uuid.uuid4())
        store.create_v2_batch(
            batch_id,
            request,
            [{"input": "C:/media/wave2.mkv", "size_bytes": 10, "mtime_ns": 1, "state": "queued", "job_id": job_id, "error": None, "output_path": "C:/out/wave2/wave2.mkv", "probe": {"width": 320, "height": 180, "fps_num": 25, "fps_den": 1, "frame_count": 10, "duration_seconds": 0.4}}],
        )
        part = store.create_job_part(job_id, 0, 0, 9, 0, 9, 1, 25, 0, 9, "parts/part.mkv")
        deleted = False

        def unlink():
            nonlocal deleted
            deleted = True

        with pytest.raises(ConflictError):
            store.discard_job_parts(job_id, [part["part_id"]], before_delete=unlink)
        assert not deleted
        with pytest.raises(ConflictError, match="non-destructive Stop"):
            store.control_v2_job(job_id, "cancel")

        with store._tx() as (connection, _events):
            connection.execute("UPDATE v2_jobs SET state='completed' WHERE job_id=?", (job_id,))
            connection.execute("UPDATE job_parts SET state='failed' WHERE part_id=?", (part["part_id"],))
        store.discard_job_parts(job_id, [part["part_id"]], before_delete=unlink)
        assert deleted


def test_committed_stop_survives_executor_notification_failure(tmp_path):
    request = {
        "sources": [{"kind": "file", "path": "C:/media/stop-notify.mkv"}],
        "recursive": False,
        "on_error": "continue",
        "mode": "restore_only",
        "profile_id": None,
        "restoration_settings": {"model_id": "kiyo-v4"},
        "upscale": None,
        "subtitle": None,
        "segmentation": {"enabled": "auto", "target_part_duration_seconds": 300, "hard_cut_snap_tolerance_seconds": 30, "keep_parts": True},
        "output": {"output_root": "C:/out/stop-notify", "temp_root": None, "container": "auto", "codec": "h264", "quality": "same_as_source", "overwrite": "reject", "color_policy": "sdr_bt709_only"},
    }

    class Executor:
        async def request_stop(self, _job_id):
            raise RuntimeError("temporary worker transport failure")

    with JobStore(tmp_path / "stop-store.sqlite3") as store:
        batch_id, job_id = str(uuid.uuid4()), str(uuid.uuid4())
        store.create_v2_batch(
            batch_id,
            request,
            [{"input": "C:/media/stop-notify.mkv", "size_bytes": 10, "mtime_ns": 1, "state": "queued", "job_id": job_id, "error": None, "output_path": "C:/out/stop-notify/stop-notify.mkv", "probe": {"width": 320, "height": 180, "fps_num": 25, "fps_den": 1, "frame_count": 10, "duration_seconds": 0.4}}],
        )
        token = object()
        assert store.claim_v2_dispatch(job_id, token) is not None
        assert store.begin_v2_dispatch_handoff(job_id, token)
        assert not store.finish_v2_dispatch_handoff(job_id, token)
        dispatcher = V2JobDispatcher(store, executor=Executor())
        dispatcher._active_jobs[job_id] = token
        result = asyncio.run(dispatcher.control_job(job_id, "stop"))
        assert result["snapshot"]["state"] == "stopping"
        assert store.get_v2_job(job_id)["state"] == "stopping"
