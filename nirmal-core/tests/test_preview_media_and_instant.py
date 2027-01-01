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


def _make_h264_mp4(path: Path, *, frames: int = 8, fps: int = 24, width: int = 128, height: int = 96) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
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


def _make_mpeg4_mkv(
    path: Path,
    *,
    frames: int = 12,
    fps: int = 24,
    width: int = 128,
    height: int = 96,
) -> Path:
    with av.open(str(path), mode="w", format="matroska") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(frames):
            pixels = np.full((height, width, 3), (index * 12) % 256, dtype=np.uint8)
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


def test_direct_media_ticket_is_instant_and_non_native_proxy_starts_in_background(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if preview_api._find_ffmpeg() is None:
        pytest.skip("FFmpeg is required to prepare a seekable non-native media proxy.")
    direct = _make_h264_mp4(tmp_path / "direct.mp4")
    non_native = _make_mpeg4_mkv(tmp_path / "non-native.mkv")
    client = _make_client(tmp_path)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    store = preview_api._MEDIA_TICKETS
    monkeypatch.setattr(store, "_proxy_dir", tmp_path / "playback-proxies")
    monkeypatch.setattr(store, "_schedule_proxy", lambda *_args, **_kwargs: None)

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
    assert non_native_payload["mode"] == "preparing"
    assert non_native_payload["status"] == "preparing"
    assert non_native_payload["transcoded"] is True
    assert non_native_ms < 100
    pending = client.get(non_native_payload["stream_path"])
    assert pending.status_code == 202

    # Once the seekable copy exists, a newly minted ticket serves it with HTTP Range.
    proxy = store._build_playable_proxy(non_native, copy_video=False)
    assert proxy is not None and proxy.is_file()
    ready_response = client.post("/api/v1/preview/media-ticket", headers=headers, json={"path": str(non_native)})
    assert ready_response.status_code == 200, ready_response.text
    ready_payload = ready_response.json()
    assert ready_payload["mode"] == "cached_proxy"
    assert ready_payload["status"] == "ready"
    streamed = client.get(ready_payload["stream_path"], headers={"Range": "bytes=0-127"})
    assert streamed.status_code == 206, streamed.text
    assert streamed.headers["content-type"].startswith("video/mp4")
    assert len(streamed.content) == 128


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


def test_media_ticket_reuses_cached_source_metadata_while_proxy_prepares(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _make_mpeg4_mkv(tmp_path / "metadata-cache.mkv")
    store = preview_api._MediaTicketStore()
    metadata_calls = 0

    def quick_metadata(path: Path) -> dict[str, object]:
        nonlocal metadata_calls
        metadata_calls += 1
        return {
            "can_direct_play": False,
            "codec": "mpeg4",
            "duration_seconds": 0.5,
        }

    monkeypatch.setattr(preview_api, "_MEDIA_TICKETS", store)
    monkeypatch.setattr(preview_api, "_quick_media_metadata", quick_metadata)
    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg.exe")
    monkeypatch.setattr(store, "_schedule_proxy", lambda *_args, **_kwargs: None)

    first = preview_api._issue_media_ticket(video)
    second = preview_api._issue_media_ticket(video)

    assert first.status == second.status == "preparing"
    assert metadata_calls == 1


def test_repeated_frame_seeks_reuse_source_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = _make_h264_mp4(tmp_path / "frame-metadata-cache.mp4", frames=12)
    store = preview_api._MediaTicketStore()
    original_metadata = preview_api._quick_media_metadata
    metadata_calls = 0

    def counted_metadata(path: Path) -> dict[str, object]:
        nonlocal metadata_calls
        metadata_calls += 1
        return original_metadata(path)

    monkeypatch.setattr(preview_api, "_MEDIA_TICKETS", store)
    monkeypatch.setattr(preview_api, "_quick_media_metadata", counted_metadata)

    preview_api._decode_by_index(video, 2)
    preview_api._decode_by_index(video, 3)

    assert metadata_calls == 1


def test_media_ticket_reports_proxy_queue_saturation_instead_of_waiting_forever(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _make_mpeg4_mkv(tmp_path / "queue-saturated.mkv")
    store = preview_api._MediaTicketStore()
    store._proxy_inflight.update({(f"other-{index}", index, index) for index in range(4)})
    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg.exe")

    ticket = store.issue(
        video,
        {
            "can_direct_play": False,
            "codec": "mpeg4",
            "duration_seconds": 0.5,
        },
    )

    assert ticket.status == "error"
    assert ticket.message and "busy" in ticket.message.casefold()


def test_proxy_cache_uses_the_configured_temp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    temp_root = tmp_path / "selected-temp"
    monkeypatch.setattr(preview_api, "resolve_temp_root", lambda: str(temp_root), raising=False)

    store = preview_api._MediaTicketStore()

    assert store._proxy_dir == temp_root / "nirmal-studio-media-proxy"


def test_oversized_remux_attempt_falls_back_to_bounded_transcode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "oversized-remux.mkv"
    video.write_bytes(b"x")
    store = preview_api._MediaTicketStore()
    store.PROXY_MAX_BYTES = 100
    store._proxy_dir = tmp_path / "proxy-output"
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs):
        calls.append(command)
        output = Path(command[-1])
        if "copy" in command:
            output.write_bytes(b"x" * (store.PROXY_MAX_BYTES + 1))
        else:
            output.write_bytes(b"bounded")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg.exe")
    monkeypatch.setattr(preview_api.subprocess, "run", fake_run)

    proxy = store._build_playable_proxy(
        video,
        copy_video=True,
        timeout_seconds=10,
        duration_seconds=10,
    )

    assert proxy is not None and proxy.read_bytes() == b"bounded"
    assert len(calls) == 2
    assert "copy" in calls[0]
    assert "libx264" in calls[1]


def test_proxy_attempt_timeouts_share_one_total_build_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "proxy-deadline.mkv"
    video.write_bytes(b"source")
    store = preview_api._MediaTicketStore()
    store._proxy_dir = tmp_path / "proxy-deadline-output"
    timeouts: list[float] = []
    attempt = 0

    def fake_run(command: list[str], *, timeout: float, **_kwargs):
        nonlocal attempt
        attempt += 1
        timeouts.append(timeout)
        if attempt == 1:
            time.sleep(0.02)
            raise preview_api.subprocess.TimeoutExpired(command, timeout)
        Path(command[-1]).write_bytes(b"bounded")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg.exe")
    monkeypatch.setattr(preview_api.subprocess, "run", fake_run)

    proxy = store._build_playable_proxy(
        video,
        copy_video=True,
        timeout_seconds=10,
        duration_seconds=10,
    )

    assert proxy is not None
    assert len(timeouts) == 2
    assert timeouts[0] <= 10
    assert timeouts[1] < timeouts[0]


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


def test_instant_frame_seek_works_past_two_hours(tmp_path: Path) -> None:
    video = _make_h264_mp4(tmp_path / "two-hours.mp4", frames=7_201, fps=1, width=32, height=32)
    client = _make_client(tmp_path)
    headers = {"Authorization": f"Bearer {TOKEN}"}

    started = time.perf_counter()
    response = client.post(
        "/api/v1/preview/frame",
        headers=headers,
        json={"path": str(video), "frame_index": 7_200, "max_preview_edge": 256},
    )
    wall_ms = (time.perf_counter() - started) * 1000

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["frame_index"] == 7_200
    assert payload["timestamp_seconds"] == pytest.approx(7_200.0, abs=0.05)
    assert payload["decode_ms"] < 300
    assert wall_ms < 1_000


def test_two_hour_non_native_proxy_is_seekable_at_the_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _make_mpeg4_mkv(
        tmp_path / "two-hours-non-native.mkv",
        frames=7_201,
        fps=1,
        width=32,
        height=32,
    )
    store = preview_api._MediaTicketStore()
    store._proxy_dir = tmp_path / "two-hour-proxy-cache"
    metadata = preview_api._quick_media_metadata(video)
    assert metadata["duration_seconds"] >= 7_200

    proxy = store._build_playable_proxy(
        video,
        copy_video=False,
        timeout_seconds=60,
        duration_seconds=float(metadata["duration_seconds"]),
    )

    assert proxy is not None and proxy.is_file()
    assert 0 < proxy.stat().st_size <= store.PROXY_MAX_BYTES
    _frame, _context, frame_index, timestamp = preview_api._decode_by_timestamp(proxy, 7_200.0)
    assert frame_index >= 7_199
    assert timestamp is not None and timestamp >= 7_199.0

    monkeypatch.setattr(preview_api, "_MEDIA_TICKETS", store)
    client = _make_client(tmp_path)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    ticket = client.post("/api/v1/preview/media-ticket", headers=headers, json={"path": str(video)})
    assert ticket.status_code == 200, ticket.text
    assert ticket.json()["status"] == "ready"
    streamed = client.get(ticket.json()["stream_path"], headers={"Range": "bytes=0-63"})
    assert streamed.status_code == 206, streamed.text
    assert len(streamed.content) == 64


def test_long_proxy_timeout_scales_with_video_duration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = _make_mpeg4_mkv(tmp_path / "proxy-timeout.mkv")
    store = preview_api._MediaTicketStore()
    observed_timeouts: list[float] = []

    def build(
        _path: Path,
        *,
        copy_video: bool,
        timeout_seconds: float,
        duration_seconds: float,
    ) -> None:
        assert copy_video is False
        assert duration_seconds == 7_200
        observed_timeouts.append(timeout_seconds)
        return None

    class ImmediateExecutor:
        def submit(self, callback):
            callback()

    monkeypatch.setattr(store, "_build_playable_proxy", build)
    monkeypatch.setattr(preview_api, "_PROXY_EXECUTOR", ImmediateExecutor())
    store._schedule_proxy(video, copy_video=False, duration_seconds=7_200)

    assert observed_timeouts == [21_660]
    assert store._proxy_inflight == set()
    assert store._proxy_failures[store._cache_key(video)].startswith("Could not prepare a seekable")


def test_two_hour_playback_proxy_profile_stays_inside_the_cache_budget() -> None:
    store = preview_api._MediaTicketStore()
    video_bitrate, audio_bitrate = store._proxy_bitrate_budget(7_200)
    projected_bytes = (video_bitrate + audio_bitrate) * 7_200 / 8

    assert video_bitrate > 1_000_000
    assert 0 < audio_bitrate <= 128_000
    assert projected_bytes < store.PROXY_MAX_BYTES * 0.85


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


def _make_textured_frame_with_localized_blur(width: int = 320, height: int = 240) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    yy, xx = np.indices((height, width))
    pattern = (((xx * 3 + yy * 5) % 29) * 8 + (((xx // 2 + yy // 2) % 2) * 90)).astype(np.uint8)
    frame = np.stack(
        [
            pattern,
            np.roll(pattern, 3, axis=1),
            np.roll(pattern, 5, axis=0),
        ],
        axis=-1,
    )
    box = (110, 80, 210, 160)
    x0, y0, x1, y1 = box
    frame[y0:y1, x0:x1] = 128
    return np.ascontiguousarray(frame, dtype=np.uint8), box


def test_deblur_frame_only_modifies_detected_localized_blur_and_preserves_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    frame, blur_box = _make_textured_frame_with_localized_blur()
    observed_boxes: list[tuple[int, int, int, int]] = []
    full_frame_called = False

    class FakeBlurRestorerClient:
        def __init__(self, config) -> None:
            self.config = config
            self.active_backend = "restormer_defocus"

        def restore_blur_crop(self, _pixels):
            nonlocal full_frame_called
            full_frame_called = True
            raise AssertionError("Preview deblur must not deblur the whole frame")

        def restore_blur_sequence(self, frames, boxes):
            observed_boxes.extend(boxes)
            out = frames[0].copy()
            x0, y0, x1, y1 = boxes[0]
            out[y0:y1, x0:x1] = 240
            return [out]

        def close(self) -> None:
            return None

    fake_blur_mod = types.ModuleType("nirmal.engines.blur_restorer")
    fake_blur_mod.BlurRestoreConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    fake_blur_mod.BlurRestorerClient = FakeBlurRestorerClient
    monkeypatch.setitem(sys.modules, "nirmal.engines.blur_restorer", fake_blur_mod)

    restored, tag = preview_api._deblur_frame(frame, backend="auto", roi_box=None)

    assert full_frame_called is False
    assert observed_boxes, "Expected localized blur detector to locate the smudged patch"
    assert "restormer" in tag
    # Pixels well outside the localized blur region must remain bit-exact identical.
    assert np.array_equal(restored[:40, :40], frame[:40, :40])
    assert np.array_equal(restored[-40:, -40:], frame[-40:, -40:])
    # Inside the localized blur patch, restoration was applied.
    bx0, by0, bx1, by1 = blur_box
    assert not np.array_equal(restored[by0 + 10 : by1 - 10, bx0 + 10 : bx1 - 10], frame[by0 + 10 : by1 - 10, bx0 + 10 : bx1 - 10])


def test_deblur_frame_without_roi_leaves_clean_frame_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    yy, xx = np.indices((160, 200))
    sharp = (((xx * 3 + yy * 5) % 29) * 8 + (((xx // 2 + yy // 2) % 2) * 90)).astype(np.uint8)
    clean_frame = np.ascontiguousarray(np.stack([sharp, sharp, sharp], axis=-1), dtype=np.uint8)

    class FailIfConstructedClient:
        def __init__(self, _config) -> None:
            raise AssertionError("Clean frame with no localized blur should not run full-frame Restormer")

    fake_blur_mod = types.ModuleType("nirmal.engines.blur_restorer")
    fake_blur_mod.BlurRestoreConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    fake_blur_mod.BlurRestorerClient = FailIfConstructedClient
    monkeypatch.setitem(sys.modules, "nirmal.engines.blur_restorer", fake_blur_mod)

    restored, tag = preview_api._deblur_frame(clean_frame, backend="auto", roi_box=None)

    assert tag == "blur:no_localized_region"
    assert np.array_equal(restored, clean_frame)


def test_ltx_preview_crops_to_localized_roi_and_preserves_outside_pixels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _make_h264_mp4(tmp_path / "ltx-roi.mp4", frames=6, width=640, height=480)
    seen_shapes: list[tuple[int, int, int]] = []

    def fake_ltx(frames, *, manifest_path, strength, cancel_event=None):
        del manifest_path, strength, cancel_event
        seen_shapes.append(tuple(frames[1].shape))
        return np.full_like(frames[1], 250)

    monkeypatch.setattr(preview_api, "_demosaic_ltx", fake_ltx)
    body = _FrameBody(
        path=str(video),
        frame_index=2,
        render_mode="demosaic",
        restoration_model_id="kiyo-ltx-v1.2",
        non_commercial_accepted=True,
        roi_box=[0.35, 0.35, 0.20, 0.20],
        max_preview_edge=640,
    )
    original, _ctx, _idx, _ts, _hit, _ms = preview_api._cached_decode(
        video,
        frame_index=2,
        timestamp_seconds=None,
        max_preview_edge=640,
        request_id=None,
    )
    result = preview_api._render_frame(body, video)

    assert result["render_available"] is True
    assert len(seen_shapes) == 1
    crop_h, crop_w, _ = seen_shapes[0]
    assert crop_h < 480 and crop_w < 640, f"Expected localized ROI crop, got {seen_shapes[0]}"
    assert crop_h % 32 == 0 and crop_w % 32 == 0

    import base64
    import io
    from PIL import Image

    rendered_bytes = base64.b64decode(result["rendered_data_url"].split(",", 1)[1])
    rendered_pixels = np.asarray(Image.open(io.BytesIO(rendered_bytes)).convert("RGB"), dtype=np.uint8)
    assert rendered_pixels.shape == original.shape
    # Corners far outside the ROI must remain bit-exact identical.
    assert np.array_equal(rendered_pixels[:40, :40], original[:40, :40])
    assert np.array_equal(rendered_pixels[-40:, -40:], original[-40:, -40:])


def test_ltx_preview_without_roi_caps_fallback_canvas_edge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = _make_h264_mp4(tmp_path / "ltx-fallback-cap.mp4", frames=6, width=1280, height=720)
    seen_shapes: list[tuple[int, int, int]] = []

    def fake_ltx(frames, *, manifest_path, strength, cancel_event=None):
        del manifest_path, strength, cancel_event
        seen_shapes.append(tuple(frames[1].shape))
        return frames[1].copy()

    monkeypatch.setattr(preview_api, "_demosaic_ltx", fake_ltx)
    body = _FrameBody(
        path=str(video),
        frame_index=2,
        render_mode="demosaic",
        restoration_model_id="kiyo-ltx-v1.2",
        non_commercial_accepted=True,
        max_preview_edge=1280,
    )
    result = preview_api._render_frame(body, video)

    assert result["render_available"] is True
    assert len(seen_shapes) == 1
    crop_h, crop_w, _ = seen_shapes[0]
    assert max(crop_h, crop_w) <= 512, f"Expected LTX fallback preview edge <= 512, got {seen_shapes[0]}"


def test_combined_demosaic_and_deblur_only_touches_localized_blur_region(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import io
    import sys
    import types
    from PIL import Image

    frame, blur_box = _make_textured_frame_with_localized_blur(width=320, height=240)
    video = tmp_path / "localized-blur.mp4"
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("libx264", rate=8)
        stream.codec_context.width = 320
        stream.codec_context.height = 240
        stream.codec_context.pix_fmt = "yuv420p"
        for _ in range(4):
            av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    seen_ltx_shapes: list[tuple[int, int, int]] = []
    seen_blur_boxes: list[tuple[int, int, int, int]] = []

    def fake_ltx(frames, *, manifest_path, strength, cancel_event=None):
        del manifest_path, strength, cancel_event
        seen_ltx_shapes.append(tuple(frames[1].shape))
        return np.full_like(frames[1], 210)

    class FakeBlurRestorerClient:
        def __init__(self, _config) -> None:
            self.active_backend = "restormer_defocus"

        def restore_blur_crop(self, _pixels):
            raise AssertionError("Combined preview must never run full-frame deblur")

        def restore_blur_sequence(self, frames, boxes):
            seen_blur_boxes.extend(boxes)
            out = frames[0].copy()
            x0, y0, x1, y1 = boxes[0]
            out[y0:y1, x0:x1] = 235
            return [out]

        def close(self) -> None:
            return None

    fake_blur_mod = types.ModuleType("nirmal.engines.blur_restorer")
    fake_blur_mod.BlurRestoreConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    fake_blur_mod.BlurRestorerClient = FakeBlurRestorerClient
    monkeypatch.setitem(sys.modules, "nirmal.engines.blur_restorer", fake_blur_mod)
    monkeypatch.setattr(preview_api, "_demosaic_ltx", fake_ltx)

    original, _ctx, _idx, _ts, _hit, _ms = preview_api._cached_decode(
        video,
        frame_index=1,
        timestamp_seconds=None,
        max_preview_edge=320,
        request_id=None,
    )
    body = _FrameBody(
        path=str(video),
        frame_index=1,
        render_mode="multi",
        demosaic_enabled=True,
        restoration_model_id="kiyo-ltx-v1.2",
        non_commercial_accepted=True,
        blur_rescue_enabled=True,
        blur_backend="restormer_defocus",
        max_preview_edge=320,
    )
    result = preview_api._render_frame(body, video)

    assert result["render_available"] is True
    assert len(seen_ltx_shapes) == 1
    assert seen_ltx_shapes[0][0] < 240 and seen_ltx_shapes[0][1] < 320
    assert seen_blur_boxes, "Expected localized blur region to be restored"

    rendered_bytes = base64.b64decode(result["rendered_data_url"].split(",", 1)[1])
    rendered_pixels = np.asarray(Image.open(io.BytesIO(rendered_bytes)).convert("RGB"), dtype=np.uint8)
    # Rest of the frame outside the localized blurred region must remain bit-exact untouched.
    assert np.array_equal(rendered_pixels[:40, :40], original[:40, :40])
    assert np.array_equal(rendered_pixels[-40:, -40:], original[-40:, -40:])
    bx0, by0, bx1, by1 = blur_box
    assert not np.array_equal(
        rendered_pixels[by0 + 10 : by1 - 10, bx0 + 10 : bx1 - 10],
        original[by0 + 10 : by1 - 10, bx0 + 10 : bx1 - 10],
    )


def test_deblur_with_ltx_auto_runs_guided_reanchor_only_inside_smudged_roi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import io
    import sys
    import types
    from PIL import Image

    # Build a textured frame with a smooth gradient smudged patch in the center
    # (simulating prior-demosaic BasicVSR smudge rather than a constant flat box).
    width, height = 320, 240
    yy, xx = np.indices((height, width))
    pattern = (((xx * 3 + yy * 5) % 29) * 8 + (((xx // 2 + yy // 2) % 2) * 90)).astype(np.uint8)
    frame = np.ascontiguousarray(
        np.stack([pattern, np.roll(pattern, 3, axis=1), np.roll(pattern, 5, axis=0)], axis=-1),
        dtype=np.uint8,
    )
    bx0, by0, bx1, by1 = 100, 72, 220, 168
    gy, gx = np.indices((by1 - by0, bx1 - bx0))
    frame[by0:by1, bx0:bx1, 0] = (90 + (gx * 60) // max(1, bx1 - bx0)).astype(np.uint8)
    frame[by0:by1, bx0:bx1, 1] = (100 + (gy * 50) // max(1, by1 - by0)).astype(np.uint8)
    frame[by0:by1, bx0:bx1, 2] = (110 + ((gx + gy) * 30) // max(1, (bx1 - bx0) + (by1 - by0))).astype(np.uint8)

    video = tmp_path / "basicvsr-smudge.mp4"
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("libx264", rate=8)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        for _ in range(4):
            av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    observed_ltx_inputs: list[np.ndarray] = []
    observed_strengths: list[float] = []

    def fake_ltx(frames, *, manifest_path, strength, cancel_event=None):
        del manifest_path, cancel_event
        observed_ltx_inputs.append(np.asarray(frames[1], dtype=np.uint8).copy())
        observed_strengths.append(float(strength))
        return np.full_like(frames[1], 245)

    class FailIfRestormerUsed:
        def __init__(self, _config) -> None:
            raise AssertionError("auto_guided LTX smudge rescue should not require optical Restormer")

    fake_blur_mod = types.ModuleType("nirmal.engines.blur_restorer")
    fake_blur_mod.BlurRestoreConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    fake_blur_mod.BlurRestorerClient = FailIfRestormerUsed
    monkeypatch.setitem(sys.modules, "nirmal.engines.blur_restorer", fake_blur_mod)
    monkeypatch.setattr(preview_api, "_demosaic_ltx", fake_ltx)

    original, _ctx, _idx, _ts, _hit, _ms = preview_api._cached_decode(
        video,
        frame_index=1,
        timestamp_seconds=None,
        max_preview_edge=320,
        request_id=None,
    )
    body = _FrameBody(
        path=str(video),
        frame_index=1,
        render_mode="multi",
        demosaic_enabled=True,
        restoration_model_id="kiyo-ltx-v1.2",
        rescue_mode="auto_guided",
        non_commercial_accepted=True,
        blur_rescue_enabled=True,
        blur_backend="auto",
        roi_box=[bx0 / width, by0 / height, (bx1 - bx0) / width, (by1 - by0) / height],
        max_preview_edge=320,
    )
    result = preview_api._render_frame(body, video)

    assert result["render_available"] is True
    assert "smudge_rescue:guided_reanchor_ltx" in result["stages_applied"]
    assert len(observed_ltx_inputs) == 1, "Expected single localized Guided Re-Anchor LTX pass"
    assert observed_strengths[0] >= 1.15
    # Verify Guided Re-Anchor created a piecewise-constant block grid inside the smudged ROI crop.
    crop = observed_ltx_inputs[0]
    center = crop[crop.shape[0] // 4 : (crop.shape[0] * 3) // 4, crop.shape[1] // 4 : (crop.shape[1] * 3) // 4]
    zero_dx_ratio = float(np.mean(np.all(np.diff(center, axis=1) == 0, axis=-1)))
    assert zero_dx_ratio > 0.5, f"Expected Guided Re-Anchor grid inside smudged ROI, got zero_dx_ratio={zero_dx_ratio:.2f}"

    rendered_bytes = base64.b64decode(result["rendered_data_url"].split(",", 1)[1])
    rendered_pixels = np.asarray(Image.open(io.BytesIO(rendered_bytes)).convert("RGB"), dtype=np.uint8)
    assert np.array_equal(rendered_pixels[:40, :40], original[:40, :40])
    assert np.array_equal(rendered_pixels[-40:, -40:], original[-40:, -40:])


def test_scanner_finds_localized_prior_demosaic_smear_outside_rfdetr_classes(tmp_path: Path) -> None:
    from nirmal.scanner.scan import scan_video

    width, height = 320, 240
    yy, xx = np.indices((height, width))
    pattern = (((xx * 3 + yy * 5) % 29) * 8 + (((xx // 2 + yy // 2) % 2) * 90)).astype(np.uint8)
    clean = np.ascontiguousarray(
        np.stack([pattern, np.roll(pattern, 3, axis=1), np.roll(pattern, 5, axis=0)], axis=-1),
        dtype=np.uint8,
    )
    smudged = clean.copy()
    smudged[72:168, 100:220] = 128

    video = tmp_path / "smear-partial.mp4"
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("libx264", rate=8)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(6):
            img = smudged if i in (2, 3) else clean
            av_frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    class EmptyRfdetrDetector:
        class_to_kind = {"mosaic": "mosaic_ltx"}
        artifact = None

        def detect(self, _frame_index, _image, *, threshold=0.35, prior_demosaic_sensitivity="normal"):
            del threshold, prior_demosaic_sensitivity
            return ()

    from uuid import uuid4

    result = scan_video(
        video,
        job_id=str(uuid4()),
        detector=EmptyRfdetrDetector(),  # type: ignore[arg-type]
        coarse_stride=1,
        selected_artifact_types=["prior_demosaic_smear"],
        minimum_area_percent=0.5,
        context_padding_frames=0,
        gap_bridge_frames=0,
    )
    rescue_spans = [span for span in result.manifest.spans if span.kind == "prior_demosaic_rescue"]
    assert rescue_spans, "Expected localized prior_demosaic_rescue span even when RF-DETR emits no genital box"
    assert any(span.start_frame <= 2 and span.end_frame >= 3 for span in rescue_spans)
    clean_spans = [span for span in result.manifest.spans if span.kind == "clean_passthrough"]
    assert clean_spans, "Untouched clean frames must remain clean_passthrough"
