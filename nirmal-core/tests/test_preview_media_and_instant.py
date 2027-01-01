"""Tests for universal video playback tickets/HTTP Range streaming and extended instant frame preview."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.api.preview import _FrameBody, _laplacian_variance, _sharpness_delta_pct
from nirmal.core import JobStore

TOKEN = "a" * 64


def _make_h264_mp4(path: Path, *, frames: int = 8, width: int = 128, height: int = 96) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 25) % 255
            img[20:76, 30:98, 1] = 200
            img[30:66, 40:88, 2] = 180
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _make_client(tmp_path: Path) -> TestClient:
    store = JobStore(str(tmp_path / "test.sqlite3"))
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=8000,
        session_id="test-session",
        on_shutdown=lambda: None,
    )
    return TestClient(app, base_url="http://127.0.0.1:8000")


def test_media_ticket_and_http_range_stream(tmp_path: Path) -> None:
    video = _make_h264_mp4(tmp_path / "sample.mp4")
    client = _make_client(tmp_path)

    # Unauthenticated ticket minting must still be rejected.
    unauth = client.post("/api/v1/preview/media-ticket", json={"path": str(video)})
    assert unauth.status_code == 401

    # Authenticated ticket minting returns an opaque stream URL.
    resp = client.post(
        "/api/v1/preview/media-ticket",
        headers={"Authorization": f"Bearer {TOKEN}"},
        json={"path": str(video)},
    )
    assert resp.status_code == 200
    payload = resp.json()
    stream_path = payload["stream_path"]
    assert stream_path.startswith("/api/v1/preview/stream/")
    assert payload["media_type"] == "video/mp4"

    # Unknown opaque ticket returns 404.
    missing = client.get("/api/v1/preview/stream/" + ("z" * 43))
    assert missing.status_code == 404

    # Full GET succeeds without exposing session token in URL.
    full = client.get(stream_path)
    assert full.status_code == 200
    assert full.headers.get("accept-ranges") == "bytes"
    file_bytes = video.read_bytes()
    assert full.content == file_bytes

    # RFC-7233 Byte-Range GET returns 206 Partial Content with exact slice.
    partial = client.get(stream_path, headers={"Range": "bytes=0-127"})
    assert partial.status_code == 206
    assert partial.headers.get("content-range") == f"bytes 0-127/{len(file_bytes)}"
    assert partial.content == file_bytes[:128]


def test_extended_frame_body_modes_and_sharpness_metric() -> None:
    body = _FrameBody(
        path="F:\\clip.mp4",
        frame_index=5,
        render_mode="multi",
        demosaic_enabled=True,
        blur_rescue_enabled=True,
        blur_backend="restormer_defocus",
        face_enhancement_enabled=True,
        face_backend="codeformer",
        subtitle_preview_enabled=True,
        roi_box=[0.1, 0.2, 0.5, 0.4],
    )
    assert body.render_mode == "multi"
    assert body.roi_box == [0.1, 0.2, 0.5, 0.4]

    with pytest.raises(ValueError):
        _FrameBody(path="F:\\clip.mp4", frame_index=0, roi_box=[0.1, 0.2, 1.5, 0.4])

    # Sharp checkerboard must score much higher Laplacian variance than uniform blurred image.
    yy, xx = np.indices((64, 64))
    sharp = (((xx // 2 + yy // 2) % 2) * 220).astype(np.uint8)
    sharp_rgb = np.stack([sharp, sharp, sharp], axis=-1)
    blurred_rgb = np.full((64, 64, 3), 110, dtype=np.uint8)
    blurred_rgb[10:54, 10:54] = 116  # tiny edge so base variance > 0

    assert _laplacian_variance(sharp_rgb, np) > _laplacian_variance(blurred_rgb, np)
    delta = _sharpness_delta_pct(blurred_rgb, sharp_rgb, av, np)
    assert delta is not None and delta > 100.0
