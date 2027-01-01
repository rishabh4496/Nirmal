"""Tests for universal video playback tickets/HTTP Range streaming and extended instant frame preview."""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nirmal.api.app import create_app
from nirmal.api import preview as preview_api
from nirmal.api.preview import _FrameBody, _laplacian_variance, _sharpness_delta_pct
from nirmal.core import JobStore

TOKEN = "a" * 64


def _make_h264_mp4(path: Path, *, frames: int = 8, width: int = 128, height: int = 96) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = 24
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


def _make_mpeg4_mkv(path: Path, *, frames: int = 12) -> Path:
    with av.open(str(path), mode="w", format="matroska") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.codec_context.width = 128
        stream.codec_context.height = 96
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(frames):
            pixels = np.full((96, 128, 3), index * 12, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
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


def test_probe_falls_back_to_header_only_pyav_and_estimates_missing_frame_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = _make_h264_mp4(tmp_path / "header-only.mp4")
    stream = SimpleNamespace(
        frames=0,
        duration=None,
        time_base=Fraction(1, 24),
        average_rate=Fraction(24, 1),
        guessed_rate=None,
        base_rate=Fraction(24, 1),
        start_time=0,
        width=128,
        height=96,
        codec_context=SimpleNamespace(name="h264", width=128, height=96, format=SimpleNamespace(name="yuv420p")),
    )

    class HeaderOnlyContainer:
        streams = SimpleNamespace(video=[stream], audio=[])
        duration = 1_000_000

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, *_args):
            raise AssertionError("metadata probing must not decode video frames")

    monkeypatch.setattr(preview_api, "resolve_media_tool", lambda _name: None)
    monkeypatch.setattr(preview_api, "_require_av", lambda: SimpleNamespace(open=lambda *_args, **_kwargs: HeaderOnlyContainer(), time_base=1_000_000))
    metadata = preview_api._media_metadata(video)
    assert metadata["frame_count"] == 24
    assert metadata["frame_count_estimated"] is True
    assert metadata["can_direct_play"] is True


def test_media_tickets_are_instant_for_direct_and_non_native_media(tmp_path: Path) -> None:
    if preview_api._find_ffmpeg() is None:
        pytest.skip("FFmpeg is required to serve a live non-native video stream.")
    direct = _make_h264_mp4(tmp_path / "direct.mp4")
    non_native = _make_mpeg4_mkv(tmp_path / "non-native.mkv")
    client = _make_client(tmp_path)
    headers = {"Authorization": f"Bearer {TOKEN}"}

    started = time.perf_counter()
    direct_response = client.post("/api/v1/preview/media-ticket", headers=headers, json={"path": str(direct)})
    direct_ms = (time.perf_counter() - started) * 1000
    assert direct_response.status_code == 200, direct_response.text
    direct_payload = direct_response.json()
    assert direct_payload["mode"] == "direct"
    assert direct_payload["status"] == "ready"
    assert direct_payload["transcoded"] is False
    assert direct_ms < 100

    started = time.perf_counter()
    non_native_response = client.post("/api/v1/preview/media-ticket", headers=headers, json={"path": str(non_native)})
    non_native_ms = (time.perf_counter() - started) * 1000
    assert non_native_response.status_code == 200, non_native_response.text
    non_native_payload = non_native_response.json()
    assert non_native_payload["mode"] == "live_transcode"
    assert non_native_payload["status"] == "ready"
    assert non_native_payload["transcoded"] is True
    assert non_native_ms < 100
    streamed = client.get(non_native_payload["stream_path"])
    assert streamed.status_code == 200, streamed.text
    assert streamed.headers["content-type"].startswith("video/mp4")
    assert len(streamed.content) > 128


def test_media_ticket_uses_an_existing_cached_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    non_native = _make_mpeg4_mkv(tmp_path / "cached-proxy.mkv")
    store = preview_api._MEDIA_TICKETS
    proxy_dir = tmp_path / "cached-proxy-root"
    monkeypatch.setattr(store, "_proxy_dir", proxy_dir)
    key = store._cache_key(non_native)
    proxy_path = store._target_for(key)
    proxy_path.parent.mkdir(parents=True, exist_ok=True)
    proxy_path.write_bytes(b"cached browser-ready mp4")
    with store._lock:
        store._proxy_cache[key] = proxy_path
    client = _make_client(tmp_path)
    response = client.post(
        "/api/v1/preview/media-ticket",
        headers={"Authorization": f"Bearer {TOKEN}"},
        json={"path": str(non_native)},
    )
    assert response.status_code == 200, response.text
    assert response.json()["mode"] == "cached_proxy"
    assert response.json()["status"] == "ready"
    with store._lock:
        store._proxy_cache.pop(key, None)


def test_late_frame_seek_returns_the_requested_timestamp_and_lru_hit(tmp_path: Path) -> None:
    video = _make_h264_mp4(tmp_path / "long-gop.mp4", frames=240)
    client = _make_client(tmp_path)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    payload = {"path": str(video), "frame_index": 180, "max_preview_edge": 256}

    started = time.perf_counter()
    first = client.post("/api/v1/preview/frame", headers=headers, json=payload)
    seek_wall_ms = (time.perf_counter() - started) * 1000
    second = client.post("/api/v1/preview/frame", headers=headers, json=payload)
    assert first.status_code == 200, first.text
    assert first.json()["frame_index"] == 180
    assert first.json()["timestamp_seconds"] == pytest.approx(7.5, abs=0.05)
    assert first.json()["decode_ms"] < 300
    assert second.status_code == 200, second.text
    assert second.json()["cache_hit"] is True
    assert seek_wall_ms < 300


def test_proxy_cache_cleanup_removes_temporary_mp4_files(tmp_path: Path) -> None:
    store = preview_api._MediaTicketStore()
    store._proxy_dir = tmp_path / "isolated-proxy-cache"
    store.PROXY_MAX_BYTES = 16
    store._proxy_dir.mkdir()
    (store._proxy_dir / "proxy-orphan.tmp.mp4").write_bytes(b"incomplete")
    (store._proxy_dir / "proxy-older.mp4").write_bytes(b"123456789012")
    (store._proxy_dir / "proxy-newer.mp4").write_bytes(b"abcdefghijkl")
    store._prune_proxy_cache()
    assert list(store._proxy_dir.glob("*.tmp.mp4")) == []
    assert sum(path.stat().st_size for path in store._proxy_dir.glob("*.mp4")) <= store.PROXY_MAX_BYTES
