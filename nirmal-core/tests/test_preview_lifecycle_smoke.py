"""Preview lifecycle smoke: probe -> media ticket -> ranged stream -> unload, on a real synthetic clip.

Every file is created under pytest's ``tmp_path``. The clip is encoded with PyAV/libx264
and is H.264 in an MP4, so the media ticket is direct-play and no transcoded proxy is written.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nirmal.api import preview as preview_module
from nirmal.api.app import create_app
from nirmal.core import JobStore

TOKEN = "s" * 43
BOUND_PORT = 43132
BASE_URL = f"http://127.0.0.1:{BOUND_PORT}"
WIDTH = 96
HEIGHT = 64
FPS = 8
FRAME_COUNT = 8


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def api(tmp_path: Path):
    store = JobStore(tmp_path / "preview-smoke.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=BOUND_PORT,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        yield client


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    if "libx264" not in av.codecs_available:
        pytest.skip("PyAV build lacks libx264; cannot create a direct-play H.264 smoke clip.")
    path = tmp_path / "smoke-clip.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.codec_context.width = WIDTH
        stream.codec_context.height = HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(FRAME_COUNT):
            pixels = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            pixels[:, :, 0] = (index * 30) % 255
            pixels[16:48, 24:72, 1] = 200
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert path.stat().st_size > 0
    return path


def _snapshot(root: Path) -> set[str]:
    if not root.exists():
        return set()
    return {str(item.relative_to(root)) for item in root.rglob("*")}


def test_probe_returns_valid_dimensions_fps_and_frame_count(api, clip: Path) -> None:
    response = api.post("/api/v1/preview/probe", headers=_auth(), json={"path": str(clip)})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["width"] == WIDTH
    assert body["height"] == HEIGHT
    assert body["frame_count"] == FRAME_COUNT
    assert body["fps"] == pytest.approx(FPS, abs=0.01)
    assert body["codec"] == "h264"
    assert body["has_audio"] is False
    assert body["duration_seconds"] == pytest.approx(FRAME_COUNT / FPS, abs=0.05)
    assert Path(body["path"]).resolve() == clip.resolve()


def test_media_ticket_streams_byte_ranges_with_http_206(api, clip: Path) -> None:
    ticket_response = api.post("/api/v1/preview/media-ticket", headers=_auth(), json={"path": str(clip)})
    assert ticket_response.status_code == 200, ticket_response.text
    ticket = ticket_response.json()
    assert ticket["transcoded"] is False
    assert ticket["media_type"] == "video/mp4"
    stream_path = ticket["stream_path"]
    assert stream_path.startswith("/api/v1/preview/stream/")

    original = clip.read_bytes()
    total = len(original)

    # The <video> element fetches the ticket URL without the session header, as in production.
    head = api.get(stream_path, headers={"Range": "bytes=0-127"})
    assert head.status_code == 206, head.text
    assert head.headers["Content-Range"] == f"bytes 0-127/{total}"
    assert head.headers["Accept-Ranges"] == "bytes"
    assert head.content == original[:128]

    tail = api.get(stream_path, headers={"Range": f"bytes={total - 64}-"})
    assert tail.status_code == 206, tail.text
    assert tail.content == original[-64:]


def test_unload_completes_and_leaves_no_stale_temp_files(api, clip: Path, tmp_path: Path) -> None:
    proxy_dir = preview_module._MEDIA_TICKETS._proxy_dir
    tmp_before = _snapshot(tmp_path)
    proxy_before = _snapshot(proxy_dir)

    probe = api.post("/api/v1/preview/probe", headers=_auth(), json={"path": str(clip)})
    assert probe.status_code == 200, probe.text
    ticket = api.post("/api/v1/preview/media-ticket", headers=_auth(), json={"path": str(clip)})
    assert ticket.status_code == 200, ticket.text
    streamed = api.get(ticket.json()["stream_path"], headers={"Range": "bytes=0-31"})
    assert streamed.status_code == 206

    unload = api.post("/api/v1/preview/unload", headers=_auth())
    assert unload.status_code == 200, unload.text
    body = unload.json()
    assert isinstance(body["unloaded_models"], int)
    assert isinstance(body["cuda_cache_cleared"], bool)

    # Direct-play media must not spawn proxy files, and probe/ticket/unload must not leave
    # scratch files beside the clip or in the proxy cache.
    assert _snapshot(tmp_path) - tmp_before == set()
    assert _snapshot(proxy_dir) - proxy_before == set()
