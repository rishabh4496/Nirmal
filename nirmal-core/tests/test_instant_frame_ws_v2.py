"""Tests for Stage 2 Two-Tier Progressive Temporal Instant Frame v2 (WS + still images)."""

from __future__ import annotations

import io
import json
import struct
import threading
import time
from pathlib import Path
from uuid import uuid4

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from nirmal.api import preview as preview_api
from nirmal.api.app import create_app
from nirmal.core import JobStore

TOKEN = "w" * 48
BOUND_PORT = 43149
BASE_URL = f"http://127.0.0.1:{BOUND_PORT}"
WS_PATH = f"ws://127.0.0.1:{BOUND_PORT}/api/v2/preview/ws"

ALLOWED_HEADER_KEYS = frozenset({
    "type",
    "request_seq",
    "tier",
    "frame_index",
    "width",
    "height",
    "mime_type",
    "elapsed_ms",
    "gpu_rung",
    "temporal_window_used",
    "cancelled",
    "asset_url",
    "error",
    "model_used",
    "engine_used",
    "detected_regions",
    "fallback_used",
    "preview_note",
    "subtitle_status",
})
REQUIRED_HEADER_KEYS = frozenset({
    "type",
    "request_seq",
    "tier",
    "frame_index",
    "width",
    "height",
    "mime_type",
    "elapsed_ms",
    "gpu_rung",
    "temporal_window_used",
    "cancelled",
})


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def api(tmp_path: Path):
    preview_api._WARM_SESSION.unload()
    preview_api._WARM_SESSION.ring_buffer.decode_calls = 0
    store = JobStore(tmp_path / "instant-frame-v2.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=BOUND_PORT,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        yield client
    preview_api._WARM_SESSION.unload()


@pytest.fixture(scope="module")
def media_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("instant-frame-v2-media")

    # 24-frame synthetic H.264 clip (320x240) with distinct frame intensity & textured canvas.
    video_path = root / "clip_24f.mp4"
    width, height, fps, frame_count = 320, 240, 24, 24
    yy, xx = np.indices((height, width))
    base_tex = (((xx * 3 + yy * 5) % 29) * 7 + (((xx // 2 + yy // 2) % 2) * 60)).astype(np.uint8)
    with av.open(str(video_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = 12
        for i in range(frame_count):
            frame_rgb = np.stack(
                [
                    ((base_tex.astype(np.int32) + i * 7) % 255).astype(np.uint8),
                    np.roll(base_tex, i * 2, axis=1),
                    np.roll(base_tex, i * 2, axis=0),
                ],
                axis=-1,
            )
            # Small marker stripe in top-left identifying frame index.
            frame_rgb[4:16, 4:24, 0] = min(255, i * 10)
            av_frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame_rgb), format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    # High-resolution still image (1440x810 > 1280) to prove zero pre-downscaling prior to inference.
    hires_w, hires_h = 1440, 810
    hy, hx = np.indices((hires_h, hires_w))
    hires_rgb = np.stack(
        [
            ((hx // 8) % 2 * 180 + 30).astype(np.uint8),
            ((hy // 8) % 2 * 160 + 40).astype(np.uint8),
            (((hx + hy) // 16) % 2 * 140 + 50).astype(np.uint8),
        ],
        axis=-1,
    )
    hires_png = root / "still_hires.png"
    Image.fromarray(hires_rgb, mode="RGB").save(hires_png, format="PNG")

    # Compact multi-format still images (.png, .jpg, .webp, .bmp, .tiff).
    small_rgb = np.ascontiguousarray(hires_rgb[:160, :240], dtype=np.uint8)
    paths: dict[str, Path] = {"video": video_path, "hires_png": hires_png}
    for ext, fmt in (
        ("png", "PNG"),
        ("jpg", "JPEG"),
        ("webp", "WEBP"),
        ("bmp", "BMP"),
        ("tiff", "TIFF"),
    ):
        p = root / f"still.{ext}"
        Image.fromarray(small_rgb, mode="RGB").save(p, format=fmt)
        paths[ext] = p
    return paths


def _assert_valid_ws_header(header: dict[str, object]) -> None:
    keys = set(header.keys())
    assert REQUIRED_HEADER_KEYS <= keys, f"Missing required header keys: {REQUIRED_HEADER_KEYS - keys}"
    assert keys <= ALLOWED_HEADER_KEYS, f"Unexpected extra header keys: {keys - ALLOWED_HEADER_KEYS}"
    assert header["type"] in {"preview.frame", "preview.cancelled", "preview.error"}
    assert isinstance(header["request_seq"], int) and header["request_seq"] >= 1
    assert header["tier"] in {1, 2, None}
    assert isinstance(header["frame_index"], int) and header["frame_index"] >= 0
    assert isinstance(header["width"], int) and header["width"] >= 0
    assert isinstance(header["height"], int) and header["height"] >= 0
    assert header["mime_type"] in {"image/webp", "image/png", "application/octet-stream"}
    assert isinstance(header["elapsed_ms"], (int, float)) and header["elapsed_ms"] >= 0
    assert isinstance(header["temporal_window_used"], int) and header["temporal_window_used"] >= 0
    assert isinstance(header["cancelled"], bool)


def _decode_image_bytes(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def test_binary_packet_framing_roundtrip_and_bounds_checks() -> None:
    header = {
        "type": "preview.frame",
        "request_seq": 7,
        "tier": 1,
        "frame_index": 12,
        "width": 320,
        "height": 240,
        "mime_type": "image/webp",
        "elapsed_ms": 14.5,
        "gpu_rung": "RUNG_3_PYTORCH_CUDA_FP16",
        "temporal_window_used": 1,
        "cancelled": False,
    }
    raw_img = b"RIFF\x10\x00\x00\x00WEBPVP8 "
    packet = preview_api.encode_instant_frame_packet(header, raw_img)
    (hdr_len,) = struct.unpack(">I", packet[:4])
    assert hdr_len == len(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    decoded_header, decoded_bytes = preview_api.decode_instant_frame_packet(packet)
    assert decoded_header == header
    assert decoded_bytes == raw_img

    with pytest.raises(ValueError):
        preview_api.decode_instant_frame_packet(b"\x00\x01")
    with pytest.raises(ValueError):
        preview_api.decode_instant_frame_packet(struct.pack(">I", 999) + b"{}")


def test_ws_rejects_unauthenticated_and_query_token(api: TestClient) -> None:
    # Query token must be rejected by _SecurityMiddleware with 1008.
    with pytest.raises(WebSocketDisconnect) as exc_query:
        with api.websocket_connect(f"{WS_PATH}?token={TOKEN}"):
            pass
    assert exc_query.value.code == 1008

    # Wrong first-frame token must close with 1008.
    with api.websocket_connect(WS_PATH) as ws:
        ws.send_json({"type": "auth", "protocol_version": 2, "token": "wrong-token"})
        with pytest.raises(WebSocketDisconnect) as exc_bad:
            ws.receive_json()
        assert exc_bad.value.code == 1008


@pytest.mark.parametrize("ext", ["png", "jpg", "webp", "bmp", "tiff"])
def test_still_image_probe_and_http_frame_preview(
    api: TestClient,
    media_fixtures: dict[str, Path],
    ext: str,
) -> None:
    image_path = media_fixtures[ext]
    probe = api.post("/api/v1/preview/probe", headers=_auth_headers(), json={"path": str(image_path)})
    assert probe.status_code == 200, probe.text
    info = probe.json()
    assert info["media_kind"] == "image"
    assert info["width"] == 240
    assert info["height"] == 160
    assert info["frame_count"] == 1
    assert info["fps"] == 1.0
    assert info["duration_seconds"] == 0.0
    assert info["has_audio"] is False

    frame_ok = api.post(
        "/api/v1/preview/frame",
        headers=_auth_headers(),
        json={"path": str(image_path), "frame_index": 0, "render_mode": "original"},
    )
    assert frame_ok.status_code == 200, frame_ok.text
    assert frame_ok.json()["frame_index"] == 0
    assert frame_ok.json()["original_data_url"].startswith("data:image/png;base64,")

    frame_oob = api.post(
        "/api/v1/preview/frame",
        headers=_auth_headers(),
        json={"path": str(image_path), "frame_index": 1, "render_mode": "original"},
    )
    assert frame_oob.status_code == 400
    assert frame_oob.json()["error"]["code"] == "frame_out_of_range"


def test_ws_progressive_two_tier_video_and_native_ring_buffer_reuse(
    api: TestClient,
    media_fixtures: dict[str, Path],
) -> None:
    video_path = media_fixtures["video"]
    fp = preview_api._source_fingerprint(video_path)

    with api.websocket_connect(WS_PATH) as ws:
        ws.send_json({"type": "auth", "protocol_version": 2, "token": TOKEN})
        auth_ok = ws.receive_json()
        assert auth_ok["type"] == "auth.ok"
        assert isinstance(auth_ok["session_id"], str) and auth_ok["session_id"]

        # Request Tier 1 + Tier 2 with 9-frame temporal window centered at frame 12.
        ws.send_json({
            "type": "preview.request",
            "request_seq": 1,
            "path": str(video_path),
            "media_kind": "video",
            "frame_index": 12,
            "render_mode": "original",
            "coverage_mode": "auto_spans",
            "tiers": [1, 2],
            "temporal_window_frames": 9,
        })
        pkt1 = ws.receive_bytes()
        pkt2 = ws.receive_bytes()

        h1, b1 = preview_api.decode_instant_frame_packet(pkt1)
        h2, b2 = preview_api.decode_instant_frame_packet(pkt2)
        _assert_valid_ws_header(h1)
        _assert_valid_ws_header(h2)

        assert h1["type"] == "preview.frame" and h1["tier"] == 1 and h1["request_seq"] == 1
        assert h2["type"] == "preview.frame" and h2["tier"] == 2 and h2["request_seq"] == 1
        assert h1["frame_index"] == 12 and h2["frame_index"] == 12
        assert h1["width"] == 320 and h1["height"] == 240
        assert h2["width"] == 320 and h2["height"] == 240
        assert h1["temporal_window_used"] == 1
        assert h2["temporal_window_used"] == 9
        assert h1["gpu_rung"] is not None
        assert _decode_image_bytes(b1).shape == (240, 320, 3)
        assert _decode_image_bytes(b2).shape == (240, 320, 3)

        # Ring buffer now holds the exact 9-frame native neighborhood [8..16].
        assert preview_api._WARM_SESSION.ring_buffer.cached_indices(fp) == list(range(8, 17))

        # Request 17-frame window centered at frame 12 -> caches [4..20].
        ws.send_json({
            "type": "preview.request",
            "request_seq": 2,
            "path": str(video_path),
            "media_kind": "video",
            "frame_index": 12,
            "render_mode": "original",
            "coverage_mode": "auto_spans",
            "tiers": [2],
            "temporal_window_frames": 17,
        })
        h_win17, _ = preview_api.decode_instant_frame_packet(ws.receive_bytes())
        _assert_valid_ws_header(h_win17)
        assert h_win17["tier"] == 2
        assert h_win17["temporal_window_used"] == 17
        assert preview_api._WARM_SESSION.ring_buffer.cached_indices(fp) == list(range(4, 21))

        # Scrub to frame 13 with 9-frame window [9..17] -> 100% ring-buffer hit (zero new decode calls!).
        decodes_before = preview_api._WARM_SESSION.ring_buffer.decode_calls
        ws.send_json({
            "type": "preview.request",
            "request_seq": 3,
            "path": str(video_path),
            "media_kind": "video",
            "frame_index": 13,
            "render_mode": "original",
            "coverage_mode": "auto_spans",
            "tiers": [1, 2],
            "temporal_window_frames": 9,
        })
        h_hit1, _ = preview_api.decode_instant_frame_packet(ws.receive_bytes())
        h_hit2, _ = preview_api.decode_instant_frame_packet(ws.receive_bytes())
        assert h_hit1["frame_index"] == 13 and h_hit2["frame_index"] == 13
        assert preview_api._WARM_SESSION.ring_buffer.decode_calls == decodes_before

    # Unload releases the warm ring buffer cleanly.
    unload_resp = api.post("/api/v1/preview/unload", headers=_auth_headers())
    assert unload_resp.status_code == 200
    assert preview_api._WARM_SESSION.ring_buffer.cached_indices(fp) == []


def test_ws_still_image_preserves_native_1_to_1_resolution_without_downscale(
    api: TestClient,
    media_fixtures: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hires_png = media_fixtures["hires_png"]
    seen_shapes: list[tuple[int, int, int]] = []

    def fake_demosaic(frames, *, root, strength):
        del root, strength
        seen_shapes.append(tuple(frames[1].shape))
        out = frames[1].copy()
        out[:, :, 0] = np.clip(out[:, :, 0].astype(np.int16) + 25, 0, 255).astype(np.uint8)
        return out

    monkeypatch.setattr(preview_api, "_demosaic", fake_demosaic)

    # Header-based auth works directly without needing a separate JSON auth frame.
    with api.websocket_connect(WS_PATH, headers=_auth_headers()) as ws:
        ws.send_json({
            "type": "preview.request",
            "request_seq": 1,
            "path": str(hires_png),
            "media_kind": "image",
            "frame_index": 0,
            "render_mode": "demosaic",
            "coverage_mode": "full_frame",
            "tiers": [1, 2],
            "temporal_window_frames": 9,
            "restoration_model_id": "kiyo-v4",
        })
        h1, b1 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
        h2, b2 = preview_api.decode_instant_frame_packet(ws.receive_bytes())

    _assert_valid_ws_header(h1)
    _assert_valid_ws_header(h2)
    assert h1["tier"] == 1 and h2["tier"] == 2
    assert h1["temporal_window_used"] == 1 and h2["temporal_window_used"] == 1
    # Native 1440x810 must NEVER be downscaled to 1280 or 512 prior to inference!
    assert seen_shapes == [(810, 1440, 3), (810, 1440, 3)]
    assert h1["width"] == 1440 and h1["height"] == 810
    assert _decode_image_bytes(b1).shape == (810, 1440, 3)
    assert _decode_image_bytes(b2).shape == (810, 1440, 3)


def test_ws_coverage_modes_manual_brush_and_tier2_temporal_ltx(
    api: TestClient,
    media_fixtures: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_path = media_fixtures["video"]
    tier1_batch_lens: list[int] = []
    tier2_batch_lens: list[int] = []

    def fake_kiyo_v4(frames, *, root, strength):
        del root, strength
        tier1_batch_lens.append(len(frames))
        return np.full_like(frames[1], 240)

    def fake_ltx(frames, *, manifest_path, strength, cancel_event=None):
        del manifest_path, strength, cancel_event
        tier2_batch_lens.append(len(frames))
        return np.full_like(frames[len(frames) // 2], 220)

    monkeypatch.setattr(preview_api, "_demosaic", fake_kiyo_v4)
    monkeypatch.setattr(preview_api, "_demosaic_ltx", fake_ltx)

    # Decode native frame 10 for exact outside-brush comparison.
    orig_frame, *_ = preview_api._WARM_SESSION.ring_buffer.decode_window(
        video_path,
        media_kind="video",
        frame_index=10,
        timestamp_seconds=None,
        temporal_window_frames=1,
        cancel_check=lambda: None,
    )

    with api.websocket_connect(WS_PATH, headers=_auth_headers()) as ws:
        ws.send_json({
            "type": "preview.request",
            "request_seq": 1,
            "path": str(video_path),
            "media_kind": "video",
            "frame_index": 10,
            "render_mode": "demosaic",
            "coverage_mode": "manual_brush",
            "manual_strokes": [
                {
                    "stroke_id": "s1",
                    "frame_index": 10,
                    "points": [[0.45, 0.45], [0.55, 0.55]],
                    "radius_px": 20.0,
                    "erase": False,
                },
            ],
            "tiers": [1, 2],
            "temporal_window_frames": 9,
            "restoration_model_id": "kiyo-ltx-v1.2",
            "non_commercial_accepted": True,
        })
        h1, b1 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
        h2, b2 = preview_api.decode_instant_frame_packet(ws.receive_bytes())

    _assert_valid_ws_header(h1)
    _assert_valid_ws_header(h2)
    assert h1["tier"] == 1 and h2["tier"] == 2
    assert tier1_batch_lens == [3]
    assert tier2_batch_lens == [9]
    assert h2["temporal_window_used"] == 9

    # Tier 2 is lossless WebP/PNG: pixels far outside the painted brush must stay bit-exact identical.
    img2 = _decode_image_bytes(b2)
    assert np.array_equal(img2[:30, :30], orig_frame[:30, :30])
    assert np.array_equal(img2[-30:, -30:], orig_frame[-30:, -30:])
    # Center of painted brush must show restored intensity (~220).
    assert int(img2[120, 160].mean()) > 200
    assert _decode_image_bytes(b1).shape == orig_frame.shape


def test_ws_monotonic_request_seq_atomically_cancels_superseded_job(
    api: TestClient,
    media_fixtures: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_path = media_fixtures["video"]
    seq1_started = threading.Event()
    seq1_cancelled_observed = threading.Event()
    tier2_calls: list[int] = []

    def slow_demosaic(frames, *, root, strength):
        del root, strength
        # First call belongs to request_seq=1 (slow); second belongs to request_seq=2 (fast).
        if not seq1_started.is_set():
            seq1_started.set()
            # Wait briefly so request_seq=2 arrives and trips the atomic cancellation flag.
            time.sleep(0.25)
            return np.full_like(frames[1], 180)
        return np.full_like(frames[1], 210)

    def track_ltx(frames, *, manifest_path, strength, cancel_event=None):
        del manifest_path, strength
        if cancel_event is not None and cancel_event.is_set():
            seq1_cancelled_observed.set()
        tier2_calls.append(len(frames))
        return np.full_like(frames[len(frames) // 2], 230)

    monkeypatch.setattr(preview_api, "_demosaic", slow_demosaic)
    monkeypatch.setattr(preview_api, "_demosaic_ltx", track_ltx)

    packets: list[dict[str, object]] = []
    with api.websocket_connect(WS_PATH, headers=_auth_headers()) as ws:
        ws.send_json({
            "type": "preview.request",
            "request_seq": 1,
            "path": str(video_path),
            "media_kind": "video",
            "frame_index": 5,
            "render_mode": "demosaic",
            "coverage_mode": "full_frame",
            "tiers": [1, 2],
            "temporal_window_frames": 9,
            "restoration_model_id": "kiyo-ltx-v1.2",
            "non_commercial_accepted": True,
        })
        assert seq1_started.wait(timeout=3.0), "request_seq=1 never entered Tier 1"

        # Rapid scrub supersedes request_seq=1 immediately.
        ws.send_json({
            "type": "preview.request",
            "request_seq": 2,
            "path": str(video_path),
            "media_kind": "video",
            "frame_index": 12,
            "render_mode": "demosaic",
            "coverage_mode": "full_frame",
            "tiers": [1, 2],
            "temporal_window_frames": 9,
            "restoration_model_id": "kiyo-ltx-v1.2",
            "non_commercial_accepted": True,
        })

        # Receive packets until request_seq=2 delivers both Tier 1 and Tier 2 (plus seq=1 cancellation).
        seen_seq2_tiers: set[int] = set()
        seen_seq1_cancelled = False
        for _ in range(6):
            hdr, payload = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            _assert_valid_ws_header(hdr)
            packets.append(hdr)
            if hdr["request_seq"] == 1 and hdr["type"] == "preview.cancelled":
                seen_seq1_cancelled = True
                assert hdr["cancelled"] is True
                assert payload == b""
            if hdr["request_seq"] == 2 and hdr["type"] == "preview.frame" and hdr["tier"] in {1, 2}:
                seen_seq2_tiers.add(int(hdr["tier"]))
            if seen_seq1_cancelled and seen_seq2_tiers == {1, 2}:
                break

        # Sending an out-of-order stale request_seq <= 2 must immediately emit preview.cancelled.
        ws.send_json({
            "type": "preview.request",
            "request_seq": 2,
            "path": str(video_path),
            "media_kind": "video",
            "frame_index": 1,
            "render_mode": "original",
            "coverage_mode": "auto_spans",
            "tiers": [1],
        })
        stale_hdr, stale_bytes = preview_api.decode_instant_frame_packet(ws.receive_bytes())
        assert stale_hdr["type"] == "preview.cancelled"
        assert stale_hdr["cancelled"] is True
        assert stale_hdr["request_seq"] == 2
        assert stale_bytes == b""

    assert seen_seq1_cancelled, f"Expected request_seq=1 to be cancelled; got {packets}"
    assert seen_seq2_tiers == {1, 2}, f"Expected request_seq=2 Tier 1 + Tier 2; got {packets}"
    # Tier 2 LTX must have run ONLY ONCE (for request_seq=2), never wasted on cancelled seq=1!
    assert len(tier2_calls) == 1
    assert not any(p["request_seq"] == 1 and p["type"] == "preview.frame" and p["tier"] == 2 for p in packets)


def test_ws_fails_closed_on_missing_ltx_license(
    api: TestClient,
    media_fixtures: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(preview_api, "_persisted_non_commercial_acceptance", lambda _m: False)
    with api.websocket_connect(WS_PATH, headers=_auth_headers()) as ws:
        ws.send_json({
            "type": "preview.request",
            "request_seq": 1,
            "path": str(media_fixtures["video"]),
            "media_kind": "video",
            "frame_index": 4,
            "render_mode": "demosaic",
            "coverage_mode": "full_frame",
            "tiers": [2],
            "restoration_model_id": "kiyo-ltx-v1.2",
            "non_commercial_accepted": False,
        })
        hdr, payload = preview_api.decode_instant_frame_packet(ws.receive_bytes())
        _assert_valid_ws_header(hdr)
        assert hdr["type"] == "preview.error"
        assert hdr["error"] is not None
        assert hdr["error"]["code"] == "non_commercial_acceptance_required"
        assert payload == b""
