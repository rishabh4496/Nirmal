"""Wave 7 FIX-3 tests for Instant Frame warm engines, per-region coverage, workflow modes, and honest errors."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from nirmal.api import app as api_app
from nirmal.api import preview as preview_api
from nirmal.core.models_v2 import ConvertSettings
from nirmal.scanner.types import Box

TOKEN = "7" * 48


def _ws_request(**overrides: Any) -> preview_api._InstantFrameWsRequest:
    payload: dict[str, Any] = {
        "type": "preview.request",
        "request_seq": 1,
        "path": "C:/media/sample.mp4",
        "media_kind": "video",
        "frame_index": 0,
        "render_mode": "demosaic",
        "coverage_mode": "auto_spans",
        "tiers": [1, 2],
        "temporal_window_frames": 5,
        "restoration_model_id": "kiyo-ltx-v1.2",
        "non_commercial_accepted": True,
    }
    payload.update(overrides)
    return preview_api._InstantFrameWsRequest.model_validate(payload)


def _decode_image(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


@pytest.fixture(autouse=True)
def _clean_warm_session():
    preview_api._WARM_SESSION.close()
    yield
    preview_api._WARM_SESSION.close()


def test_warm_kiyo_v4_client_reused_with_keep_loaded_and_closed_on_shutdown(monkeypatch, tmp_path) -> None:
    from nirmal.engines import kiyo_v4_engine

    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_a.mkdir()
    root_b.mkdir()

    created: list[Any] = []
    closed: list[Any] = []

    class FakeKiyo:
        def __init__(self, weights_root, *, device="cpu", keep_loaded=False):
            self.weights_root = weights_root
            self.device = device
            self.keep_loaded = keep_loaded
            created.append(self)

        def restore(self, stack, **_kwargs):
            return SimpleNamespace(data=stack.tobytes(), shape=stack.shape)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(kiyo_v4_engine, "KiyoV4WorkerClient", FakeKiyo)
    monkeypatch.setattr(
        kiyo_v4_engine,
        "check_kiyo_v4_availability",
        lambda root: SimpleNamespace(available=True, reason=None),
    )
    frame = np.full((32, 32, 3), 100, dtype=np.uint8)
    preview_api._demosaic([frame, frame, frame], root=root_a)
    preview_api._demosaic([frame, frame, frame], root=root_a)
    assert len(created) == 1
    assert created[0].keep_loaded is True
    assert closed == []

    # Switching root closes previous warm client.
    preview_api._demosaic([frame, frame, frame], root=root_b)
    assert len(created) == 2
    assert closed == [created[0]]

    # shutdown_preview_resources() closes remaining warm client.
    preview_api.shutdown_preview_resources()
    assert closed == [created[0], created[1]]


def test_warm_ltx_daemon_reused_across_requests_and_closed_on_unload(monkeypatch, tmp_path) -> None:
    root = tmp_path / "ltx_root"
    root.mkdir()
    events: list[str] = []

    class FakeDaemon:
        def __init__(self):
            self._process = None
            events.append("daemon.init")

        def __enter__(self):
            events.append("daemon.enter")
            return self

        def __exit__(self, *_args):
            events.append("daemon.exit")
            return False

        def restore(self, crops, **_kwargs):
            events.append("daemon.restore")
            return SimpleNamespace(data=crops.tobytes(), shape=crops.shape)

    class FakeClient:
        def check_availability(self, **_kwargs):
            return SimpleNamespace(available=True, reason=None)

        def persistent_session(self):
            return FakeDaemon()

        def restore(self, crops, **_kwargs):
            raise AssertionError("should have used persistent daemon")

    runtime = SimpleNamespace(
        restoration_roots=lambda: [root],
        ltx_python=lambda: str(tmp_path / "python.exe"),
        ltx_client=lambda _r, _py: FakeClient(),
    )
    frame = np.full((32, 32, 3), 64, dtype=np.uint8)
    preview_api._demosaic_ltx([frame, frame, frame], runtime=runtime)
    preview_api._demosaic_ltx([frame, frame, frame], runtime=runtime)
    assert events.count("daemon.init") == 1
    assert events.count("daemon.enter") == 1
    assert events.count("daemon.restore") == 2

    preview_api._WARM_SESSION.close()
    assert events.count("daemon.exit") == 1


def test_warm_blur_and_face_clients_reused_and_receive_roots_when_supported(monkeypatch, tmp_path) -> None:
    from nirmal.engines import blur_restorer, face_restorer

    root = tmp_path / "models"
    root.mkdir()
    (root / "codeformer.pth").write_bytes(b"stub")

    blur_inits: list[dict[str, Any]] = []
    blur_closes: list[int] = []

    class FakeBlur:
        active_backend = "restormer_defocus"

        def __init__(self, config, *, roots=None):
            self._closed = False
            blur_inits.append({"config": config, "roots": roots})

        def restore_blur_sequence(self, frames, _boxes):
            return [np.full_like(frames[0], 111)]

        def close(self):
            self._closed = True
            blur_closes.append(1)

    face_inits: list[dict[str, Any]] = []
    face_closes: list[int] = []

    class FakeFace:
        backend = "codeformer"

        def __init__(self, config, *, checkpoint_dir=None):
            self._closed = False
            face_inits.append({"config": config, "checkpoint_dir": checkpoint_dir})

        def restore_face_crop(self, crop):
            return np.full_like(crop, 200)

        def close(self):
            self._closed = True
            face_closes.append(1)

    monkeypatch.setattr(blur_restorer, "BlurRestorerClient", FakeBlur)
    monkeypatch.setattr(face_restorer, "FaceRestorerClient", FakeFace)
    monkeypatch.setattr(preview_api, "_detect_preview_blur_boxes", lambda *_a, **_kw: [(0, 0, 32, 32)])
    monkeypatch.setattr(preview_api, "_detect_preview_face_boxes", lambda *_a, **_kw: [(4, 4, 28, 28)])

    runtime = SimpleNamespace(restoration_roots=lambda: [root])
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    preview_api._deblur_frame(frame, runtime=runtime)
    preview_api._deblur_frame(frame, runtime=runtime)
    assert len(blur_inits) == 1
    assert blur_inits[0]["roots"] == [root]
    assert blur_closes == []

    preview_api._restore_faces_frame(frame, runtime=runtime)
    preview_api._restore_faces_frame(frame, runtime=runtime)
    assert len(face_inits) == 1
    assert face_inits[0]["checkpoint_dir"] == root
    assert face_closes == []

    preview_api._WARM_SESSION.close()
    assert len(blur_closes) == 1
    assert len(face_closes) == 1


def test_fast_gpu_rfdetr_detector_used_when_present_and_cpu_fallback_keeps_up_to_16(monkeypatch, tmp_path) -> None:
    from nirmal.scanner import detector as detector_mod
    from nirmal.scanner import multi_pattern

    root = tmp_path / "models"
    root.mkdir()
    runtime = SimpleNamespace(restoration_roots=lambda: [root])
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.float32)
    mask[10:40, 10:40] = 1.0
    seen_args: dict[str, Any] = {}

    def fake_fast(pixels, *, sensitivity="balanced", roots=None, ltx_daemon=None):
        seen_args.update(sensitivity=sensitivity, roots=roots, ltx_daemon=ltx_daemon)
        return [{"box": (16, 16, 80, 80), "mask": mask}]

    monkeypatch.setattr(detector_mod, "detect_mosaic_regions_fast", fake_fast, raising=False)
    boxes, masks, source = preview_api._detect_preview_demosaic_regions(
        frame, sensitivity="high", runtime=runtime, ltx_daemon="warm-daemon"
    )
    assert source == "rfdetr_gpu"
    assert boxes == [(16, 16, 80, 80)]
    assert len(masks) == 1 and masks[0] is mask
    assert seen_args == {"sensitivity": "high", "roots": [root], "ltx_daemon": "warm-daemon"}

    # CPU fallback consolidates overlaps and keeps up to 16 (never truncates at 4).
    monkeypatch.setattr(detector_mod, "detect_mosaic_regions_fast", None, raising=False)
    many_candidates = [
        SimpleNamespace(box=Box(x * 20, y * 20, x * 20 + 12, y * 20 + 12))
        for y in range(4)
        for x in range(5)
    ]
    # Add an overlapping duplicate that should consolidate with the first box.
    many_candidates.append(SimpleNamespace(box=Box(2, 2, 14, 14)))
    monkeypatch.setattr(multi_pattern, "detect_mosaic_blocks", lambda *_a, **_kw: many_candidates)
    boxes, masks, source = preview_api._detect_preview_demosaic_regions(frame, runtime=runtime)
    assert source == "cpu_mosaic_blocks"
    assert len(boxes) == 16
    assert len(masks) == 16 and all(m is None for m in masks)


def test_per_region_cluster_restoration_and_rfdetr_mask_compositing(monkeypatch) -> None:
    # Two distant non-overlapping regions on a 1080p-ish frame (upper + lower).
    frame = np.full((1000, 800, 3), 20, dtype=np.uint8)
    upper = (100, 50, 260, 210)
    lower = (120, 720, 280, 880)

    mask_upper = np.zeros((1000, 800), dtype=np.float32)
    mask_upper[80:180, 130:230] = 1.0  # Smaller than the box!
    mask_lower = np.zeros((1000, 800), dtype=np.float32)
    mask_lower[740:860, 140:260] = 1.0

    crop_shapes: list[tuple[int, int]] = []

    def fake_demosaic(batch, **_kwargs):
        h, w = batch[0].shape[:2]
        crop_shapes.append((h, w))
        return np.full_like(batch[1], 230)

    monkeypatch.setattr(preview_api, "_demosaic", fake_demosaic)
    req = _ws_request(restoration_model_id="kiyo-v4", coverage_mode="auto_spans", tiers=[1])
    meta: dict[str, Any] = {}
    out, _ = preview_api._run_native_ws_specialist_pass(
        tier=1,
        center_frame=frame,
        window_frames=[frame, frame, frame],
        window_indices=[0, 1, 2],
        media_kind="video",
        center_pos=1,
        selected_index=1,
        request=req,
        manifest_path=None,
        runtime=None,
        cancel_event=threading.Event(),
        cancel_check=lambda: None,
        use_cuda=True,
        precomputed_coverage=([upper, lower], [mask_upper, mask_lower], None, "rfdetr_gpu"),
        meta_out=meta,
    )
    # Must run TWO separate tight crops, NOT one giant ~900px tall merged crop!
    assert len(crop_shapes) == 2
    assert all(h < 400 and w < 400 for h, w in crop_shapes)
    assert meta["detected_regions"] == 2
    assert meta["model_used"] == "kiyo-v4"
    # Pixels inside the mask are restored; pixels inside the box but OUTSIDE the mask stay untouched!
    assert int(out[130, 180].mean()) == 230
    assert int(out[800, 200].mean()) == 230
    assert np.array_equal(out[55, 105], frame[55, 105])
    assert np.array_equal(out[450, 200], frame[450, 200])


def test_missing_kiyo_v4_weights_raises_honest_fault_not_reanchor_grid(monkeypatch) -> None:
    assert preview_api._is_missing_kiyo_v4_weights("Kiyo v4 restorer weights are missing")
    assert preview_api._is_missing_kiyo_v4_weights("kiyo-v4 weights unavailable")

    monkeypatch.setattr(
        preview_api,
        "_demosaic",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Kiyo v4 restorer weights are missing")),
    )
    req = _ws_request(restoration_model_id="kiyo-v4", coverage_mode="full_frame", tiers=[1])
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
            request=req,
            manifest_path=None,
            runtime=None,
            cancel_event=threading.Event(),
            cancel_check=lambda: None,
            use_cuda=False,
        )
    assert exc_info.value.code == "weights_missing"


def test_deblur_auto_spans_empty_boxes_falls_back_full_frame(monkeypatch) -> None:
    calls: list[list[tuple[int, int, int, int]]] = []

    class FakeBlur:
        active_backend = "restormer_defocus"

        def __init__(self, config):
            self._closed = False

        def restore_blur_sequence(self, frames, boxes):
            calls.append(list(boxes))
            return [np.full_like(frames[0], 177)]

        def close(self):
            self._closed = True

    from nirmal.engines import blur_restorer

    monkeypatch.setattr(blur_restorer, "BlurRestorerClient", FakeBlur)
    monkeypatch.setattr(preview_api, "_detect_preview_blur_boxes", lambda *_a, **_kw: [])

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    req = _ws_request(render_mode="deblur", coverage_mode="auto_spans", tiers=[1])
    meta: dict[str, Any] = {}
    out, _ = preview_api._run_native_ws_specialist_pass(
        tier=1,
        center_frame=frame,
        window_frames=[frame],
        center_pos=0,
        selected_index=0,
        request=req,
        manifest_path=None,
        runtime=None,
        cancel_event=threading.Event(),
        cancel_check=lambda: None,
        use_cuda=False,
        meta_out=meta,
    )
    assert calls == [[(0, 0, 64, 48)]]
    assert bool(np.all(out == 177))
    assert meta["fallback_used"] is True
    assert meta["engine_used"] == "restormer_defocus"
    assert "full-frame" in meta["preview_note"].casefold()


def test_subtitle_mode_raises_actionable_weights_missing(monkeypatch, tmp_path) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"mp4")
    monkeypatch.setattr(
        preview_api,
        "_preview_subtitle_at",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("whisper checkpoint not found")),
    )
    req = _ws_request(path=str(source), render_mode="subtitle", subtitle_preview={"checkpoint": "faster-whisper-small"})
    with pytest.raises(preview_api._PreviewFault) as exc_info:
        preview_api._render_ws_subtitle_preview(
            np.zeros((32, 32, 3), dtype=np.uint8),
            request=req,
            selected_index=0,
            source_path=source,
            media_kind="video",
            runtime=SimpleNamespace(subtitle_model_root=lambda: tmp_path),
        )
    assert exc_info.value.code == "subtitle_weights_missing"
    assert "Model Hub" in exc_info.value.message


def test_convert_partial_settings_normalized_cleanly() -> None:
    normalized = preview_api._normalize_convert_settings_dict({"codec": "h264", "rate_mode": "crf", "crf": 22})
    settings = ConvertSettings.model_validate(normalized)
    assert settings.codec == "h264"
    assert settings.bit_depth == 8
    assert settings.rate_mode == "crf"
    assert settings.crf == 22

    normalized_size = preview_api._normalize_convert_settings_dict({"rate_mode": "target_size"})
    settings_size = ConvertSettings.model_validate(normalized_size)
    assert settings_size.target_size_percent == 50.0


def test_ws_computes_coverage_once_reuses_upscale_and_emits_header_metadata(monkeypatch, tmp_path) -> None:
    img_path = tmp_path / "still.png"
    Image.fromarray(np.full((64, 64, 3), 40, dtype=np.uint8)).save(img_path)

    coverage_calls = 0

    def fake_detect(*_a, **_kw):
        nonlocal coverage_calls
        coverage_calls += 1
        return [(8, 8, 56, 56)], [None], "rfdetr_gpu"

    monkeypatch.setattr(preview_api, "_detect_preview_demosaic_regions", fake_detect)
    monkeypatch.setattr(
        preview_api,
        "_demosaic",
        lambda batch, **_kw: np.full_like(batch[1], 180),
    )
    monkeypatch.setattr(
        preview_api,
        "_demosaic_ltx",
        lambda batch, **_kw: np.full_like(batch[len(batch) // 2], 210),
    )

    app = FastAPI()
    app.include_router(preview_api.create_preview_router(session_token=TOKEN))
    with TestClient(app) as client:
        with client.websocket_connect(f"/api/v2/preview/ws?token={TOKEN}") as ws:
            ws.send_json({
                "type": "preview.request",
                "request_seq": 1,
                "path": str(img_path),
                "media_kind": "image",
                "render_mode": "demosaic",
                "coverage_mode": "auto_spans",
                "tiers": [1, 2],
                "restoration_model_id": "kiyo-ltx-v1.2",
                "non_commercial_accepted": True,
            })
            h1, b1 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            h2, b2 = preview_api.decode_instant_frame_packet(ws.receive_bytes())

    assert coverage_calls == 1
    assert h1["model_used"] == "kiyo-v4"
    assert h2["model_used"] == "kiyo-ltx-v1.2"
    assert h1["detected_regions"] == 1
    assert h2["detected_regions"] == 1
    assert _decode_image(b1).shape == (64, 64, 3)
    assert _decode_image(b2).shape == (64, 64, 3)

    # Upscale mode runs single-frame upscale once across Tier 1 and Tier 2.
    upscale_calls = 0

    def fake_upscale(pixels, *_a, **_kw):
        nonlocal upscale_calls
        upscale_calls += 1
        return np.repeat(np.repeat(pixels, 2, axis=0), 2, axis=1)

    monkeypatch.setattr(preview_api, "_selected_upscale_model", lambda *_a, **_kw: "fast.span")
    monkeypatch.setattr(preview_api, "_upscale", fake_upscale)

    with TestClient(app) as client:
        with client.websocket_connect(f"/api/v2/preview/ws?token={TOKEN}") as ws:
            ws.send_json({
                "type": "preview.request",
                "request_seq": 2,
                "path": str(img_path),
                "media_kind": "image",
                "render_mode": "upscale",
                "coverage_mode": "full_frame",
                "tiers": [1, 2],
                "scale_factor": 2.0,
            })
            uh1, ub1 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            uh2, ub2 = preview_api.decode_instant_frame_packet(ws.receive_bytes())

    assert upscale_calls == 1
    assert uh1["engine_used"] == "fast.span"
    assert uh2["engine_used"] == "fast.span"
    assert _decode_image(ub1).shape == (128, 128, 3)
    assert _decode_image(ub2).shape == (128, 128, 3)


def test_error_classification_gpu_lock_cancel_cache_size_and_app_weight_roots(monkeypatch, tmp_path) -> None:
    assert preview_api._classify_render_error(RuntimeError("No LTX worker Python is configured."))[0] == "ltx_python_missing"
    assert preview_api._classify_render_error(RuntimeError("Kiyo v4 weights missing"))[0] == "weights_missing"
    assert preview_api._classify_render_error(RuntimeError("CUDA out of memory"))[0] == "cuda_oom"
    assert preview_api._classify_render_error(RuntimeError("non_commercial_acceptance_required: accept"))[0] == "non_commercial_acceptance_required"
    assert preview_api._classify_render_error(RuntimeError("subtitle whisper checkpoint missing"))[0] == "subtitle_weights_missing"
    assert preview_api._classify_render_error(RuntimeError("conversion preview failed: bad codec"))[0] == "convert_preview_failed"

    assert isinstance(preview_api._WEBP_AVAILABLE, bool)
    assert preview_api._estimate_result_bytes({"data": "a" * 1024}) >= 1024

    # Cancellation check fires before acquiring a held GPU lock.
    acquired = preview_api._GPU_INFERENCE_LOCK.acquire(timeout=1.0)
    assert acquired
    cancelled = threading.Event()
    cancelled.set()
    try:
        started = time.perf_counter()
        with pytest.raises(preview_api._InstantFrameCancelled):
            with preview_api._acquire_gpu_lock(lambda: (_ for _ in ()).throw(preview_api._InstantFrameCancelled(1)) if cancelled.is_set() else None):
                pass
        assert time.perf_counter() - started < 0.25
    finally:
        preview_api._GPU_INFERENCE_LOCK.release()

    # _weight_root_candidates delegates to _root_runtime().restoration_roots().
    adopted = tmp_path / "adopted"
    adopted.mkdir()
    monkeypatch.setattr(api_app, "_ROOT_RUNTIME", SimpleNamespace(restoration_roots=lambda: [adopted]))
    assert api_app._weight_root_candidates() == [str(adopted)]
