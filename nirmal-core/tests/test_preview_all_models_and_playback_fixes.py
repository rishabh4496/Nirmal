"""Regression coverage for preview playback, instant-frame routing, and local model roots."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nirmal.api import preview as preview_api
from nirmal.api.preview import (
    _FrameBody,
    _InstantFrameWsRequest,
    _MediaTicket,
    _MediaTicketStore,
    _ManualBrushStrokeBody,
)

TOKEN = "preview-regression-token"


def _ws_request(**overrides):
    values = {
        "type": "preview.request",
        "request_seq": 1,
        "path": str(Path("C:/preview-test.png")),
        "media_kind": "image",
        "render_mode": "demosaic",
        "coverage_mode": "full_frame",
        "tiers": [2],
        "non_commercial_accepted": True,
    }
    values.update(overrides)
    return _InstantFrameWsRequest.model_validate(values)


def test_proxy_bitrate_budget_is_bounded_for_five_second_video(tmp_path, monkeypatch) -> None:
    store = _MediaTicketStore()
    monkeypatch.setattr(store, "_proxy_dir", tmp_path / "proxy")
    source = tmp_path / "short.mkv"
    source.write_bytes(b"source")
    commands = []

    class FakeProcess:
        returncode = 0

        def __init__(self, command, **_kwargs):
            self.command = command
            commands.append(command)

        def communicate(self, timeout=None):
            Path(self.command[-1]).write_bytes(b"proxy")
            return "", ""

        def terminate(self):
            return None

        def kill(self):
            return None

    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(preview_api.subprocess, "Popen", FakeProcess)
    result = store._build_playable_proxy(source, copy_video=False, duration_seconds=5.0)

    assert result is not None and result.is_file()
    assert len(commands) == 1
    command = commands[0]
    assert int(command[command.index("-maxrate") + 1]) <= 12_000_000
    assert int(command[command.index("-bufsize") + 1]) <= 24_000_000
    assert store._proxy_bitrate_budget(5.0)[0] == 12_000_000


def test_missing_ffmpeg_sets_error_mode_and_error_status(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"source")
    store = _MediaTicketStore()
    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: None)
    entry = store.issue(source, {"can_direct_play": False, "duration_seconds": 5})
    assert (entry.mode, entry.status) == ("error", "error")


def test_retry_uses_distinct_compatibility_h264_transcode(tmp_path, monkeypatch) -> None:
    source = tmp_path / "av1.webm"
    source.write_bytes(b"source")
    store = _MediaTicketStore()
    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg")
    scheduled = []
    monkeypatch.setattr(store, "_schedule_proxy", lambda *a, **kw: scheduled.append((a, kw)))

    entry = store.issue(source, {"can_direct_play": True, "codec": "av1", "duration_seconds": 1}, retry=True)

    assert entry.status == "preparing" and entry.mode == "preparing"
    assert entry.compatibility is True
    assert scheduled[0][1]["compatibility"] is True
    assert scheduled[0][1]["copy_video"] is False
    direct_key = store._cache_key(source)
    assert entry.source_key != direct_key


def test_compatibility_proxy_command_is_h264_yuv420p_aac(tmp_path, monkeypatch) -> None:
    source = tmp_path / "high-bit-depth.mkv"
    source.write_bytes(b"source")
    store = _MediaTicketStore()
    monkeypatch.setattr(store, "_proxy_dir", tmp_path / "proxy")
    commands = []

    class FakeProcess:
        returncode = 0

        def __init__(self, command, **_kwargs):
            self.command = command
            commands.append(command)

        def communicate(self, timeout=None):
            Path(self.command[-1]).write_bytes(b"compat")
            return "", ""

        def terminate(self):
            return None

        def kill(self):
            return None

    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(preview_api.subprocess, "Popen", FakeProcess)
    assert store._build_playable_proxy(source, copy_video=True, duration_seconds=1, compatibility=True)
    command = commands[0]
    assert "libx264" in command
    assert "yuv420p" in command
    assert "aac" in command
    assert "-c:v" in command and command[command.index("-c:v") + 1] == "libx264"


def test_preparing_ticket_is_reused_for_polling(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"source")
    store = _MediaTicketStore()
    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(store, "_schedule_proxy", lambda *_a, **_kw: None)
    metadata = {"can_direct_play": False, "duration_seconds": 2}
    first = store.issue(source, metadata)
    second = store.issue(source, metadata)
    assert first is second


def test_preparing_ticket_promotes_when_proxy_finishes(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"source")
    proxy = tmp_path / "ready.mp4"
    proxy.write_bytes(b"proxy")
    store = _MediaTicketStore()
    entry = _MediaTicket("ticket", source, "video/x-matroska", True, "preparing", "preparing", "wait", source_path=source)
    monkeypatch.setattr(store, "_cached_proxy", lambda *_a, **_kw: proxy)
    promoted = store.refresh_preparing_ticket(entry)
    assert promoted.status == "ready"
    assert promoted.mode == "cached_proxy"
    assert promoted.file_path == proxy
    assert promoted.media_type == "video/mp4"


def test_ticket_prune_protects_proxy_referenced_by_preparing_ticket(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"source")
    store = _MediaTicketStore()
    monkeypatch.setattr(store, "_proxy_dir", tmp_path / "proxy")
    store._proxy_dir.mkdir()
    key = store._cache_key(source)
    proxy = store._target_for(key)
    proxy.write_bytes(b"proxy-bytes")
    entry = _MediaTicket("ticket", source, "video/mp4", True, "preparing", "preparing", None, source_path=source, source_key=key)
    store._tickets[entry.ticket] = entry
    monkeypatch.setattr(store, "PROXY_MAX_BYTES", 1)
    store._prune_proxy_cache()
    assert proxy.exists()


def test_ticket_media_type_uses_playable_proxy_extension(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.webm"
    source.write_bytes(b"source")
    proxy = tmp_path / "proxy.mp4"
    proxy.write_bytes(b"proxy")
    store = _MediaTicketStore()
    monkeypatch.setattr(store, "_cached_proxy", lambda *_a, **_kw: proxy)
    entry = store.issue(source, {"can_direct_play": False, "duration_seconds": 1})
    assert entry.media_type == "video/mp4"


def test_byte_ranges_are_case_insensitive_and_reject_oversized_values() -> None:
    assert preview_api._parse_byte_range("Bytes=2-5", 10) == (2, 5)
    assert preview_api._parse_byte_range("bytes=-0", 10) == (-1, -1)
    assert preview_api._parse_byte_range("bytes=1234567890123456789-", 10) == (-1, -1)
    assert preview_api._parse_byte_range("bytes=-1234567890123456789", 10) == (-1, -1)
    assert preview_api._parse_byte_range("bytes=0-", 10) == (0, 9)


def test_roi_box_clamping_shifts_minimum_extent_inward() -> None:
    assert preview_api._roi_box_to_pixels([0.99, 0.99, 0.01, 0.01], 100, 100) == (92, 92, 100, 100)


def test_http_and_ws_request_schemas_include_sensitivity_and_scale_bounds() -> None:
    http_body = _FrameBody(path="C:/clip.mp4", frame_index=0, sensitivity="high", scale_factor=4.0)
    ws_body = _ws_request(sensitivity="aggressive", scale_factor=1.5)
    assert http_body.sensitivity == "high" and http_body.restore_general_enabled is True
    assert ws_body.sensitivity == "aggressive" and ws_body.performance_mode == "balanced"
    with pytest.raises(Exception):
        _FrameBody(path="C:/clip.mp4", frame_index=0, scale_factor=3.0)
    with pytest.raises(Exception):
        _ws_request(render_mode="typo")
    with pytest.raises(Exception):
        _ws_request(restoration_model_id="other")


def test_detection_helpers_forward_sensitivity(monkeypatch) -> None:
    from nirmal.scanner.types import Box
    from nirmal.scanner import multi_pattern

    seen = []
    monkeypatch.setattr(multi_pattern, "detect_mosaic_blocks", lambda _p, **kw: seen.append(("mosaic", kw["sensitivity"])) or [SimpleNamespace(box=Box(1, 1, 20, 20))])
    monkeypatch.setattr(multi_pattern, "detect_localized_blur", lambda _p, **kw: seen.append(("blur", kw["sensitivity"])) or [])
    preview_api._detect_preview_demosaic_boxes(np.zeros((32, 32, 3), dtype=np.uint8), sensitivity="aggressive")
    preview_api._detect_preview_blur_boxes(np.zeros((32, 32, 3), dtype=np.uint8), sensitivity="low")
    assert seen == [("mosaic", "aggressive"), ("blur", "low")]


def test_manual_brush_none_mode_isolated_to_anchor_frame() -> None:
    stroke = _ManualBrushStrokeBody(
        stroke_id="one", frame_index=8, propagate_mode="none", points=[(0.25, 0.25)], radius_px=8
    )
    request = _ws_request(coverage_mode="manual_brush", manual_strokes=[stroke])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes0, mask0 = preview_api._resolve_ws_coverage(frame, request, 0)
    boxes8, mask8 = preview_api._resolve_ws_coverage(frame, request, 8)
    assert boxes0 == [] and mask0 is None
    assert len(boxes8) == 1 and mask8 is not None and bool(mask8.any())


def test_manual_brush_explicit_range_applies_and_bbox_track_is_supported() -> None:
    stroke = _ManualBrushStrokeBody(
        stroke_id="range", frame_index=0, start_frame=0, end_frame=4,
        propagate_mode="bbox_track", points=[(0.2, 0.2)], radius_px=6,
    )
    request = _ws_request(coverage_mode="manual_brush", manual_strokes=[stroke])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes, mask = preview_api._resolve_ws_coverage(frame, request, 4)
    assert len(boxes) == 1 and mask is not None and bool(mask.any())


def test_manual_brush_optical_flow_receives_window_frames(monkeypatch) -> None:
    from nirmal.scanner import grouping
    from nirmal.scanner.types import Box

    seen = {}
    def propagate(anchor_box, anchor_frame, start_frame, end_frame, **kwargs):
        seen.update(kwargs)
        return {index: anchor_box for index in range(start_frame, end_frame + 1)}

    monkeypatch.setattr(grouping, "propagate_brush_optical_flow", propagate)
    stroke = _ManualBrushStrokeBody(
        stroke_id="flow", frame_index=0, start_frame=0, end_frame=2,
        propagate_mode="optical_flow", points=[(0.2, 0.2)], radius_px=5,
    )
    request = _ws_request(coverage_mode="manual_brush", manual_strokes=[stroke])
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]
    boxes, mask = preview_api._resolve_ws_coverage(frames[2], request, 2, window_frames=frames, window_indices=[0, 1, 2])
    assert len(boxes) == 1 and mask is not None
    assert set(seen["frames"]) == {0, 1, 2}


def test_empty_manual_brush_never_runs_automatic_detection(monkeypatch) -> None:
    request = _ws_request(coverage_mode="manual_brush", manual_strokes=[])
    monkeypatch.setattr(preview_api, "_detect_preview_demosaic_boxes", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("automatic detection used")))
    boxes, mask = preview_api._resolve_ws_coverage(np.zeros((32, 32, 3), dtype=np.uint8), request, 0)
    assert boxes == [] and mask is None


def test_demosaic_ltx_forwards_verified_lora_adapter_and_strength(monkeypatch, tmp_path) -> None:
    weights = tmp_path / "restoration"
    weights.mkdir()
    adapter = tmp_path / "adapter.safetensors"
    adapter.write_bytes(b"adapter")
    seen = {}

    class Client:
        def check_availability(self, *, probe_runtime=False, adapter_path=None):
            seen["availability_adapter"] = adapter_path
            return SimpleNamespace(available=True, reason=None)

        def restore(self, frames, *, strength, cancel_event=None, adapter_path=None, lora_strength=None, **_kwargs):
            seen.update(strength=strength, adapter_path=adapter_path, lora_strength=lora_strength, shape=frames.shape)
            return SimpleNamespace(data=frames.tobytes(), shape=frames.shape)

    manifest = SimpleNamespace(loras=lambda: [{"lora_id": "lora-1", "path": str(adapter)}])
    runtime = SimpleNamespace(
        restoration_roots=lambda: [weights], ltx_python=lambda: "python", ltx_client=lambda *_a: Client(), manifest=manifest
    )
    from nirmal.api.model_hub import ModelHub
    monkeypatch.setattr(ModelHub, "_lora_view", staticmethod(lambda *_a, **_kw: {"verified": True}))
    frames = [np.full((32, 32, 3), index, dtype=np.uint8) for index in range(3)]
    result = preview_api._demosaic_ltx(
        frames, runtime=runtime, strength=1.45,
        lora_modules=[_ManualBrushStrokeBody] if False else [preview_api._LoraModuleBody(module_id="lora-1", path=str(adapter), strength=0.65)],
    )
    assert result.shape == frames[1].shape
    assert seen["availability_adapter"] == adapter.resolve()
    assert seen["adapter_path"] == adapter.resolve()
    assert seen["lora_strength"] == 0.65
    assert seen["strength"] == 1.4


def test_demosaic_ltx_pads_short_windows_and_clamps_low_strength(tmp_path) -> None:
    root = tmp_path / "restoration"
    root.mkdir()
    seen = {}

    class Client:
        def check_availability(self, *, probe_runtime=False):
            return SimpleNamespace(available=True, reason=None)

        def restore(self, frames, *, strength, cancel_event=None, **_kwargs):
            seen["length"] = frames.shape[0]
            seen["strength"] = strength
            return SimpleNamespace(data=frames.tobytes(), shape=frames.shape)

    runtime = SimpleNamespace(restoration_roots=lambda: [root], ltx_python=lambda: "python", ltx_client=lambda *_a: Client(), manifest=None)
    frame = np.full((32, 32, 3), 77, dtype=np.uint8)
    result = preview_api._demosaic_ltx([frame], runtime=runtime, strength=0.3)
    assert result.shape == frame.shape
    assert seen == {"length": 3, "strength": 0.5}


def test_demosaic_ltx_cancelled_worker_becomes_preview_cancelled(tmp_path) -> None:
    root = tmp_path / "restoration"
    root.mkdir()

    class Cancelled(Exception):
        code = "CANCELLED"

    class Client:
        def check_availability(self, *, probe_runtime=False):
            return SimpleNamespace(available=True, reason=None)

        def restore(self, *_a, **_kw):
            raise Cancelled("cancelled")

    runtime = SimpleNamespace(restoration_roots=lambda: [root], ltx_python=lambda: "python", ltx_client=lambda *_a: Client(), manifest=None)
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(3)]
    with pytest.raises(preview_api._InstantFrameCancelled):
        preview_api._demosaic_ltx(frames, runtime=runtime)


def test_ltx_crop_bound_is_enforced_and_upsampled_to_native_geometry(monkeypatch) -> None:
    h, w = 1280, 2048
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    request = _ws_request(restoration_model_id="kiyo-ltx-v1.2", non_commercial_accepted=True)
    seen = {}

    def resize(pixels, width, height, _av, _np):
        return np.zeros((height, width, 3), dtype=np.uint8)

    def restore(batch, **kwargs):
        seen["shape"] = batch[0].shape[:2]
        center = kwargs["center_index_in_batch"]
        return batch[center]

    monkeypatch.setattr(preview_api, "_resize_lanczos", resize)
    monkeypatch.setattr(preview_api, "_require_av", lambda: object())
    monkeypatch.setattr(preview_api, "_demosaic_ltx", restore)
    result, used = preview_api._run_native_ws_specialist_pass(
        tier=2, center_frame=frame, window_frames=[frame] * 3, center_pos=1, selected_index=0,
        request=request, manifest_path=None, runtime=SimpleNamespace(), cancel_event=threading.Event(),
        cancel_check=lambda: None, use_cuda=False,
    )
    assert max(seen["shape"]) <= preview_api._LTX_PREVIEW_MAX_CROP_DIM
    assert seen["shape"][0] % 32 == 0 and seen["shape"][1] % 32 == 0
    assert result.shape == frame.shape and used == 3


def test_center_pos_zero_returns_first_temporal_frame(monkeypatch) -> None:
    frames = [np.full((64, 64, 3), index, dtype=np.uint8) for index in range(9)]
    request = _ws_request(restoration_model_id="kiyo-ltx-v1.2", non_commercial_accepted=True)
    seen = {}

    def restore(batch, **kwargs):
        seen["center"] = kwargs["center_index_in_batch"]
        return batch[kwargs["center_index_in_batch"]].copy()

    monkeypatch.setattr(preview_api, "_demosaic_ltx", restore)
    result, used = preview_api._run_native_ws_specialist_pass(
        tier=2, center_frame=frames[0], window_frames=frames, center_pos=0, selected_index=0,
        request=request, manifest_path=None, runtime=SimpleNamespace(), cancel_event=threading.Event(),
        cancel_check=lambda: None, use_cuda=False,
    )
    assert seen["center"] == 0
    assert np.all(result == 0)
    assert used == 9


def test_face_restore_uses_identity_fidelity_and_detected_face_crop(monkeypatch) -> None:
    seen = {}
    class FakeTorch:
        class cuda:
            @staticmethod
            def is_available():
                return False

    monkeypatch.setitem(__import__("sys").modules, "torch", FakeTorch)
    from nirmal.engines import face_restorer

    class FakeClient:
        def __init__(self, config):
            seen["config"] = config
            self.backend = "fake"
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def restore_face_crop(self, crop):
            seen["crop_shape"] = crop.shape
            return np.full_like(crop, 255)

    monkeypatch.setattr(face_restorer, "FaceRestorerClient", FakeClient)
    monkeypatch.setattr(preview_api, "_detect_preview_face_boxes", lambda _pixels: [(20, 20, 40, 40)])
    source = np.zeros((100, 160, 3), dtype=np.uint8)
    result, _ = preview_api._restore_faces_frame(source, fidelity_weight=0.31)
    assert seen["config"].fidelity_weight == 0.31
    assert seen["crop_shape"] == (20, 20, 3)
    assert result.shape == source.shape


def test_subtitle_preview_binds_current_engine_signature(monkeypatch, tmp_path) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"media")
    seen = {}

    def fake_run(command, **_kwargs):
        Path(command[-1]).write_bytes(b"audio")
        return subprocess.CompletedProcess(command, 0, "", "")

    def generate(path, **kwargs):
        seen.update(path=path, kwargs=kwargs)
        return SimpleNamespace(srt="1\n00:00:00,000 --> 00:00:01,000\nhello there\n", source_language="hi")

    engine = __import__("nirmal.subtitles.engine", fromlist=["generate_subtitles"])
    monkeypatch.setattr(engine, "generate_subtitles", generate)
    monkeypatch.setattr(preview_api, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(preview_api.subprocess, "run", fake_run)
    text, language = preview_api._preview_subtitle_at(
        source, timestamp_seconds=1.0, checkpoint="small", task="translate", model_root=tmp_path / "models"
    )
    assert text == "hello there" and language == "hi"
    assert seen["kwargs"]["checkpoint"] == "small"
    assert seen["kwargs"]["task"] == "translate"
    assert seen["kwargs"]["model_root"] == tmp_path / "models"
    assert "sidecar_srt_path" in seen["kwargs"]


def test_unload_clears_decode_and_render_caches_and_stops_proxy_workers(monkeypatch) -> None:
    app = FastAPI()
    app.include_router(preview_api.create_preview_router(session_token=TOKEN))
    preview_api._DECODED_FRAME_CACHE.put("decode", (1,), 1)
    preview_api._RENDERED_FRAME_CACHE.put("render", {"x": 1}, 1)
    called = []
    monkeypatch.setattr(preview_api, "shutdown_preview_resources", lambda: called.append(True) or 0)
    with TestClient(app) as client:
        response = client.post("/api/v1/preview/unload")
    assert response.status_code == 200
    assert called == [True]
    assert preview_api._DECODED_FRAME_CACHE.get("decode") is None
    assert preview_api._RENDERED_FRAME_CACHE.get("render") is None


def test_render_cache_key_includes_manifest_and_model_root_fingerprints(tmp_path) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    root = tmp_path / "models"
    root.mkdir()
    runtime = SimpleNamespace(restoration_roots=lambda: [root], upscale_roots=lambda: [], lora_roots=lambda: [])
    body = _FrameBody(path=str(source), frame_index=0, render_mode="demosaic")
    first = preview_api._render_cache_key(body, source, manifest_path=manifest, runtime=runtime)
    manifest.write_text('{"changed":true}', encoding="utf-8")
    stat = manifest.stat()
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    second = preview_api._render_cache_key(body, source, manifest_path=manifest, runtime=runtime)
    assert first != second


def test_runtime_model_roots_respect_explicit_autodiscovery_off(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NIRMAL_MODEL_AUTODISCOVERY", "0")
    monkeypatch.delenv("NIRMAL_WEIGHTS_ROOTS", raising=False)
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_RESTORATION_MODEL_ROOT", raising=False)
    monkeypatch.delenv("NIRMAL_UPSCALE_MODEL_ROOT", raising=False)
    monkeypatch.setattr(preview_api, "DEFAULT_MODELS_ROOT", tmp_path / "absent-default")
    assert preview_api._restoration_root() is None
    assert preview_api._upscale_roots() == []


def test_specialist_candidates_resolve_roots_ending_in_restoration(tmp_path) -> None:
    from nirmal.api.registry import specialist_artifact_candidates

    root = tmp_path / "restoration"
    path = "restoration/specialists/codeformer/model.safetensors"
    candidates = specialist_artifact_candidates(root, path)
    assert candidates[-1] == root / "specialists" / "codeformer" / "model.safetensors"


def test_stage_upload_writes_atomic_supported_local_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(preview_api, "resolve_temp_root", lambda: tmp_path)
    app = FastAPI()
    app.include_router(preview_api.create_preview_router(session_token=TOKEN))
    payload = b"local video bytes"
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/preview/stage-upload",
            headers={"X-Nirmal-Filename": "folder%2Fsample%20clip.mp4"},
            content=payload,
        )
    assert response.status_code == 200
    data = response.json()
    staged = Path(data["path"])
    assert staged.parent == tmp_path / "nirmal-studio-staged-uploads"
    assert data["name"] == "sample clip.mp4"
    assert data["size_bytes"] == len(payload)
    assert staged.read_bytes() == payload
    assert not list(staged.parent.glob(".upload-*.tmp"))


def test_stage_upload_rejects_unsupported_extension_and_stream_overflow(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(preview_api, "resolve_temp_root", lambda: tmp_path)
    monkeypatch.setattr(preview_api, "MAX_STAGED_UPLOAD_BYTES", 2)
    app = FastAPI()
    app.include_router(preview_api.create_preview_router(session_token=TOKEN))
    with TestClient(app) as client:
        bad_type = client.post("/api/v1/preview/stage-upload", headers={"X-Nirmal-Filename": "file.txt"}, content=b"x")
        too_large = client.post(
            "/api/v1/preview/stage-upload",
            headers={"X-Nirmal-Filename": "file.mp4", "Content-Length": "1"},
            content=b"abc",
        )
    assert bad_type.status_code == 415
    assert too_large.status_code == 413


def test_image_ticket_reports_image_media_type(tmp_path) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(b"png")
    entry = _MediaTicketStore().issue(image, {"can_direct_play": True, "duration_seconds": 0})
    assert entry.media_type == "image/png"
    assert entry.mode == "direct" and entry.status == "ready"


def test_shutdown_preview_resources_terminates_tracked_process(monkeypatch) -> None:
    class FakeProcess:
        def __init__(self): self.terminated = False
        def poll(self): return 0 if self.terminated else None
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): self.terminated = True; return 0
        def kill(self): self.terminated = True
    process = FakeProcess()
    with preview_api._PROXY_PROCESS_LOCK:
        preview_api._PROXY_PROCESSES.add(process)
    assert preview_api.shutdown_preview_resources() == 1
    assert process.terminated
    assert process not in preview_api._PROXY_PROCESSES


def test_compatibility_retry_ticket_serves_proxy_media_type(tmp_path, monkeypatch) -> None:
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"source")
    proxy = tmp_path / "compat.mp4"
    proxy.write_bytes(b"proxy")
    store = _MediaTicketStore()
    monkeypatch.setattr(store, "_cached_proxy", lambda *_a, **_kw: proxy)
    entry = store.issue(source, {"can_direct_play": False, "duration_seconds": 2}, retry=True)
    assert entry.compatibility and entry.file_path == proxy and entry.media_type == "video/mp4"
    assert entry.mode == "cached_proxy" and entry.status == "ready"


def test_ws_convert_returns_encoded_preview_image(monkeypatch, tmp_path) -> None:
    from io import BytesIO
    from PIL import Image
    from nirmal.convert import encoder

    png_buffer = BytesIO()
    Image.fromarray(np.full((20, 30, 3), 90, dtype=np.uint8)).save(png_buffer, format="PNG")
    seen = {}
    def convert(path, frame_index, settings, *, workdir):
        seen.update(path=path, frame_index=frame_index, settings=settings, workdir=workdir)
        return {"png_bytes": png_buffer.getvalue()}
    monkeypatch.setattr(encoder, "preview_convert_frame", convert)
    source = tmp_path / "clip.mp4"
    request = _ws_request(path=str(source), render_mode="convert", convert_settings={"crf": 20})
    result, temporal = preview_api._run_native_ws_specialist_pass(
        tier=2, center_frame=np.zeros((20, 30, 3), dtype=np.uint8), window_frames=[np.zeros((20, 30, 3), dtype=np.uint8)],
        center_pos=0, selected_index=7, request=request, manifest_path=None, runtime=None,
        cancel_event=threading.Event(), cancel_check=lambda: None, use_cuda=False,
    )
    assert result.shape == (20, 30, 3) and bool(np.all(result == 90))
    assert temporal == 1 and seen["frame_index"] == 7 and seen["path"] == source


def test_tier1_missing_kiyo_v4_weights_falls_through_to_ltx_tier2(monkeypatch, tmp_path) -> None:
    from io import BytesIO
    from PIL import Image
    import struct

    image_path = tmp_path / "still.png"
    Image.fromarray(np.full((64, 64, 3), 80, dtype=np.uint8)).save(image_path)
    monkeypatch.setattr(
        preview_api, "_demosaic",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Kiyo v4 restorer weights are missing")),
    )
    monkeypatch.setattr(
        preview_api, "_demosaic_ltx",
        lambda frames, *, center_index_in_batch=None, **_kw: frames[center_index_in_batch or 0].copy(),
    )
    app = FastAPI()
    app.include_router(preview_api.create_preview_router(session_token=TOKEN))
    with TestClient(app) as client:
        with client.websocket_connect(f"/api/v2/preview/ws?token={TOKEN}") as ws:
            ws.send_json({
                "type": "preview.request", "request_seq": 1, "path": str(image_path), "media_kind": "image",
                "render_mode": "demosaic", "coverage_mode": "full_frame", "tiers": [1, 2],
                "restoration_model_id": "kiyo-ltx-v1.2", "non_commercial_accepted": True,
            })
            packet = ws.receive_bytes()
    header, image_bytes = preview_api.decode_instant_frame_packet(packet)
    assert header["type"] == "preview.frame" and header["tier"] == 2
    assert header["temporal_window_used"] == 3
    assert image_bytes


def test_adopted_models_root_expands_restoration_and_upscale_children_with_autodiscovery_off(tmp_path) -> None:
    from nirmal.api.model_hub import LocalModelManifest, LocalRuntime

    adopted = tmp_path / "kukkiri" / "models"
    restoration = adopted / "restoration"
    upscale = adopted / "upscale"
    restoration.mkdir(parents=True)
    upscale.mkdir(parents=True)
    manifest = LocalModelManifest(tmp_path / "manifest.json")
    manifest.adopt(adopted, None)
    runtime = LocalRuntime(
        manifest,
        environ={"NIRMAL_MODEL_AUTODISCOVERY": "0"},
        models_root=tmp_path / "unrelated-default",
    )
    assert restoration in runtime.restoration_roots()
    assert upscale in runtime.upscale_roots()
