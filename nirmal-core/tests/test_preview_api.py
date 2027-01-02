from __future__ import annotations

import base64
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.api import preview as preview_api
from nirmal.core import JobStore


TOKEN = "p" * 43
BOUND_PORT = 43131
BASE_URL = f"http://127.0.0.1:{BOUND_PORT}"


@pytest.fixture
def api(tmp_path):
    store = JobStore(tmp_path / "preview.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=BOUND_PORT,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        yield client


@pytest.fixture(scope="module")
def generated_videos(tmp_path_factory):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to generate real preview test videos.")
    root = tmp_path_factory.mktemp("preview-media")
    videos = {}
    for suffix in ("mp4", "mkv"):
        path = root / f"sample.{suffix}"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=8:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=1",
            "-shortest",
            "-c:v",
            "mpeg4",
            "-q:v",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ]
        run_kwargs = {"capture_output": True, "text": True, "check": False}
        if sys.platform == "win32":
            run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        result = subprocess.run(command, **run_kwargs)
        assert result.returncode == 0, f"FFmpeg failed ({result.returncode}): {result.stderr}"
        assert path.is_file() and path.stat().st_size > 0
        videos[suffix] = path
    return videos


def auth():
    return {"Authorization": f"Bearer {TOKEN}"}


def assert_error(response, status: int, code: str):
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str)
    return body["error"]


def assert_png_data_url(value: str):
    assert value.startswith("data:image/png;base64,")
    encoded = value.split(",", 1)[1]
    payload = base64.b64decode(encoded, validate=True)
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert payload[12:16] == b"IHDR"
    width, height = struct.unpack(">II", payload[16:24])
    assert width > 0 and height > 0


def test_preview_scale_factor_two_uses_lanczos_from_source_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    import av

    source = np.arange(300 * 150 * 3, dtype=np.uint8).reshape(150, 300, 3)
    monkeypatch.setattr(preview_api, "_decode_by_index", lambda *_: (object(), [object()] * 3, 0, 0.0))
    monkeypatch.setattr(preview_api, "_rgb_array", lambda *_: source.copy())

    def fake_upscale(pixels, *_args, runtime=None):
        assert runtime is None
        return np.repeat(np.repeat(pixels, 2, axis=0), 2, axis=1)

    monkeypatch.setattr(preview_api, "_upscale", fake_upscale)
    monkeypatch.setattr(preview_api, "_selected_upscale_model", lambda *_: "fixture-upscaler")
    monkeypatch.setattr(preview_api, "_require_av", lambda: av)

    body = preview_api._FrameBody(
        path="fixture.mp4",
        frame_index=0,
        render_mode="upscale",
        scale_factor=2.0,
        max_preview_edge=640,
    )
    rendered = preview_api._render_frame(body, Path("fixture.mp4"))

    assert rendered["render_available"] is True
    payload = base64.b64decode(rendered["rendered_data_url"].split(",", 1)[1], validate=True)
    assert struct.unpack(">II", payload[16:24]) == (600, 300)


def test_preview_routes_require_v1_bearer_auth(api, generated_videos):
    response = api.post("/api/v1/preview/probe", json={"path": str(generated_videos["mp4"])})
    assert_error(response, 401, "unauthorized")


@pytest.mark.parametrize("suffix", ["mp4", "mkv"])
def test_probe_reads_real_video_and_audio_metadata(api, generated_videos, suffix):
    started = time.perf_counter()
    response = api.post("/api/v1/preview/probe", headers=auth(), json={"path": str(generated_videos[suffix])})
    probe_ms = (time.perf_counter() - started) * 1000
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["path"] == str(generated_videos[suffix].resolve())
    assert body["width"] == 96
    assert body["height"] == 64
    assert body["fps"] == pytest.approx(8.0)
    assert body["duration_seconds"] == pytest.approx(1.0, abs=0.15)
    assert body["frame_count"] == 8
    assert body["codec"] == "mpeg4"
    assert body["has_audio"] is True
    assert isinstance(body["pixel_format"], str)
    assert isinstance(body["frame_count_estimated"], bool)
    assert isinstance(body["is_vfr"], bool)
    assert isinstance(body["can_direct_play"], bool)
    assert isinstance(body["needs_transcode"], bool)
    assert body["audio_codec"] == "aac"
    assert body["container"] in {"mp4", "mkv"}
    assert probe_ms < 200


def test_frame_result_cache_reports_hits_and_decode_time(api, generated_videos):
    payload = {"path": str(generated_videos["mp4"]), "frame_index": 4, "max_preview_edge": 256}
    first = api.post("/api/v1/preview/frame", headers=auth(), json=payload)
    second = api.post("/api/v1/preview/frame", headers=auth(), json=payload)
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["cache_hit"] is False
    assert second.json()["cache_hit"] is True
    assert first.json()["decode_ms"] >= 0
    assert second.json()["decode_ms"] == 0


def test_cancel_route_sets_active_request_event(api):
    request_id = "preview-cancel-test"
    event = preview_api._CANCELLATIONS.begin(request_id)
    response = api.post("/api/v1/preview/cancel", headers=auth(), json={"request_id": request_id})
    assert response.status_code == 200, response.text
    assert response.json() == {"cancelled": True}
    assert event.is_set()
    preview_api._CANCELLATIONS.end(request_id, event)

    missing = api.post("/api/v1/preview/cancel", headers=auth(), json={"request_id": request_id})
    assert missing.status_code == 200
    assert missing.json() == {"cancelled": False}


def test_ltx_preview_cancellation_reaches_worker_without_holding_cache_lock(api, generated_videos, monkeypatch):
    request_id = f"preview-ltx-cancel-{uuid4()}"
    body = preview_api._FrameBody.model_validate(
        {
            "path": str(generated_videos["mp4"]),
            "frame_index": 2,
            "request_id": request_id,
            "render_mode": "demosaic",
            "restoration_model_id": "kiyo-ltx-v1.2",
            "non_commercial_accepted": True,
        }
    )
    entered_worker = threading.Event()
    release_worker = threading.Event()
    cache_unloaded = threading.Event()
    observed_cancel_events: list[threading.Event | None] = []
    worker_errors: list[BaseException] = []

    def block_ltx_restore(
        _frames,
        *,
        manifest_path,
        strength,
        cancel_event=None,
    ):
        del manifest_path, strength
        observed_cancel_events.append(cancel_event)
        entered_worker.set()
        if cancel_event is None:
            release_worker.wait(timeout=3)
        else:
            cancel_event.wait(timeout=3)
        preview_api._CANCELLATIONS.check(request_id)
        return _frames[1]

    monkeypatch.setattr(preview_api, "_demosaic_ltx", block_ltx_restore)
    request_event = preview_api._CANCELLATIONS.begin(request_id)

    def render() -> None:
        try:
            preview_api._render_frame_request(
                body,
                Path(body.path),
                None,
                request_event,
            )
        except BaseException as exc:
            worker_errors.append(exc)

    render_thread = threading.Thread(target=render, daemon=True)
    unload_thread = threading.Thread(
        target=lambda: (preview_api._CACHE.unload(), cache_unloaded.set()),
        daemon=True,
    )
    unloaded_while_ltx_waited = False
    try:
        render_thread.start()
        assert entered_worker.wait(timeout=2), "LTX preview did not reach the worker call"
        unload_thread.start()
        unloaded_while_ltx_waited = cache_unloaded.wait(timeout=0.25)
        preview_api._CANCELLATIONS.cancel(request_id)
        release_worker.set()
        render_thread.join(timeout=2)
        unload_thread.join(timeout=2)
    finally:
        release_worker.set()
        preview_api._CANCELLATIONS.cancel(request_id)
        preview_api._CANCELLATIONS.end(request_id, request_event)
        if render_thread.ident is not None:
            render_thread.join(timeout=2)
        if unload_thread.ident is not None:
            unload_thread.join(timeout=2)

    assert unloaded_while_ltx_waited, "LTX inference held the shared preview cache lock"
    assert observed_cancel_events == [request_event]
    assert not render_thread.is_alive()
    assert worker_errors and isinstance(worker_errors[0], preview_api._PreviewFault)
    assert worker_errors[0].code == "preview_cancelled"


def test_ltx_worker_client_receives_preview_cancellation_event(monkeypatch):
    import numpy as np

    from types import SimpleNamespace

    crops = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    cancellation = threading.Event()
    observed: list[threading.Event | None] = []

    class FakeClient:
        def check_availability(self, *, probe_runtime: bool):
            assert probe_runtime is False
            return SimpleNamespace(available=True, reason=None)

        def restore(self, frames, **kwargs):
            observed.append(kwargs.get("cancel_event"))
            assert frames.shape == crops.shape
            restored = np.ascontiguousarray(frames)
            return SimpleNamespace(data=restored.tobytes(), shape=restored.shape)

    client = FakeClient()
    runtime = SimpleNamespace(
        restoration_roots=lambda: [Path("verified-weights")],
        ltx_python=lambda: "python.exe",
        ltx_client=lambda _root, _python: client,
    )
    monkeypatch.setattr(preview_api, "_local_model_runtime", lambda _manifest: runtime)

    restored = preview_api._demosaic_ltx(crops, cancel_event=cancellation)

    assert restored.shape == (8, 8, 3)
    assert observed == [cancellation]


def test_ltx_license_error_is_not_overwritten_by_subtitle_preview(api, generated_videos, monkeypatch):
    monkeypatch.setattr(preview_api, "_persisted_non_commercial_acceptance", lambda _manifest: False)
    monkeypatch.setattr(
        preview_api,
        "_preview_subtitle_at",
        lambda *_args, **_kwargs: ("subtitle", "en"),
    )

    response = api.post(
        "/api/v1/preview/frame",
        headers=auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 2,
            "render_mode": "multi",
            "demosaic_enabled": True,
            "restoration_model_id": "kiyo-ltx-v1.2",
            "subtitle_preview_enabled": True,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["render_available"] is False
    assert body["render_error_code"] == "non_commercial_acceptance_required"
    assert body["subtitle_text"] is None


def test_path_validation_rejects_relative_unc_traversal_and_missing_files(api, tmp_path):
    cases = [
        ("relative.mp4", 400, "invalid_path"),
        (r"\\server\share\video.mp4", 400, "invalid_path"),
        (str(tmp_path) + r"\..\video.mp4", 400, "invalid_path"),
        (str(tmp_path / "missing.mp4"), 404, "file_not_found"),
        (str(tmp_path), 400, "invalid_path"),
    ]
    for path, status, code in cases:
        response = api.post("/api/v1/preview/probe", headers=auth(), json={"path": path})
        assert_error(response, status, code)


def test_frame_decodes_exact_zero_index_and_mid_video_timestamp(api, generated_videos):
    path = generated_videos["mp4"]
    first = api.post(
        "/api/v1/preview/frame",
        headers=auth(),
        json={"path": str(path), "frame_index": 0, "max_preview_edge": 256},
    )
    assert first.status_code == 200, first.text
    first_body = first.json()
    assert first_body["frame_index"] == 0
    assert first_body["rendered_data_url"] is None
    assert first_body["render_ms"] == 0
    assert first_body["model_used"] is None
    assert_png_data_url(first_body["original_data_url"])

    middle = api.post(
        "/api/v1/preview/frame",
        headers=auth(),
        json={"path": str(path), "timestamp_seconds": 0.5, "max_preview_edge": 256},
    )
    assert middle.status_code == 200, middle.text
    middle_body = middle.json()
    assert middle_body["frame_index"] in {3, 4}
    assert middle_body["timestamp_seconds"] == pytest.approx(0.5, abs=0.1)
    assert_png_data_url(middle_body["original_data_url"])


def test_frame_rejects_invalid_selector_and_out_of_range_frame(api, generated_videos):
    path = str(generated_videos["mp4"])
    for payload in ({"path": path}, {"path": path, "frame_index": 1, "timestamp_seconds": 0.1}):
        response = api.post("/api/v1/preview/frame", headers=auth(), json=payload)
        assert_error(response, 400, "validation_error")
    out_of_range = api.post(
        "/api/v1/preview/frame",
        headers=auth(),
        json={"path": path, "timestamp_seconds": 1.25},
    )
    assert_error(out_of_range, 400, "frame_out_of_range")


def test_render_fails_closed_when_local_weights_are_missing(api, generated_videos, tmp_path, monkeypatch):
    empty_models = tmp_path / "empty-model-roots"
    empty_models.mkdir()
    monkeypatch.setattr("nirmal.api.preview.DEFAULT_MODELS_ROOT", empty_models)
    monkeypatch.setenv("NIRMAL_RESTORATION_MODEL_ROOT", str(empty_models / "restoration"))
    monkeypatch.setenv("NIRMAL_WEIGHTS_ROOTS", str(empty_models / "weights"))
    monkeypatch.setenv("KUKKIRI_WEIGHTS_ROOT", str(empty_models / "kukkiri"))

    response = api.post(
        "/api/v1/preview/frame",
        headers=auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 2,
            "render_mode": "demosaic",
            "restoration_model_id": "kiyo-v4",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert_png_data_url(body["original_data_url"])
    assert body["rendered_data_url"] is None
    assert body["render_available"] is False
    assert "weights" in body["render_error"].casefold()
    assert body["model_used"] is None

    monkeypatch.setenv("NIRMAL_LTX_WORKER_PYTHON", str(tmp_path / "missing-ltx-python.exe"))
    ltx_response = api.post(
        "/api/v1/preview/frame",
        headers=auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 2,
            "render_mode": "demosaic",
            "restoration_model_id": "kiyo-ltx-v1.2",
        },
    )
    assert ltx_response.status_code == 200, ltx_response.text
    ltx_body = ltx_response.json()
    assert_png_data_url(ltx_body["original_data_url"])
    assert ltx_body["rendered_data_url"] is None
    assert ltx_body["render_available"] is False
    assert ltx_body["model_used"] is None


def test_unload_route_releases_preview_cache(api):
    response = api.post("/api/v1/preview/unload", headers=auth())
    assert response.status_code == 200, response.text
    assert response.json()["unloaded_models"] >= 0
    assert isinstance(response.json()["cuda_cache_cleared"], bool)


def test_real_local_spandrel_preview_inference_when_verified_weights_exist(api, generated_videos, monkeypatch):
    weights_root = Path(r"F:\Nirmal\nirmal-core\models\upscale")
    if not weights_root.is_dir():
        pytest.skip("No local Spandrel model directory is installed at F:\\Nirmal\\nirmal-core\\models\\upscale.")
    from nirmal.upscale.registry import engine_status

    model_id = next(
        (
            candidate
            for candidate in ("fast.span", "fast.realplksr", "fast.realesrgan-x4plus")
            if engine_status(candidate, weights_root).available
        ),
        None,
    )
    if model_id is None:
        pytest.skip("No locally installed Spandrel weights pass the registry verification check.")
    monkeypatch.setenv("NIRMAL_UPSCALE_MODEL_ROOT", str(weights_root))
    response = api.post(
        "/api/v1/preview/frame",
        headers=auth(),
        json={
            "path": str(generated_videos["mp4"]),
            "frame_index": 0,
            "render_mode": "upscale",
            "upscale_model_id": model_id,
            "max_preview_edge": 256,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["render_available"] is True, body["render_error"]
    assert body["model_used"] == model_id
    assert_png_data_url(body["rendered_data_url"])
