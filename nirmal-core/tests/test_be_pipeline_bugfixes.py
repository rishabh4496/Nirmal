"""Regression tests for BE pipeline and API bugfixes."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from nirmal.api.app import StillImageRestoreRequest, _validated_allowed_origin, create_app
from nirmal.api.jobs import _sensitivity_threshold
from nirmal.api.v2_dispatch import V2JobDispatcher
from nirmal.api.v2_executor import (
    _SPECIALIST_STREAM_WINDOW_FRAMES,
    _manual_scan_rois,
    _restore_with_optional_specialist_adapter,
)
from nirmal.convert.encoder import _MediaProbe
from nirmal.core import JobStore
from nirmal.core.models import Sensitivity, SpanKind, SpanRecord, SpanROI
from nirmal.core.models_v2 import RestorationSettings
from nirmal.muxer.frame_mux import FrameMuxConfig, FrameMuxStatus, ReplacementFrameStore, mux_video_with_replacements
from nirmal.muxer.smart_splice import _audio_timings_match, execute_smart_gop_splice
from nirmal.restore.image_restorer import ImageRestoreConfig, restore_image
from nirmal.scanner.types import Box, Detection
from nirmal.verifier.rfdetr import RfdetrResidualBlockDetector


TOKEN = "d" * 43
BOUND_PORT = 43219


class _StubDetector:
    def __init__(self) -> None:
        self.calls: list[tuple[int, float, str]] = []

    def detect(self, frame_index: int, image_rgb: Any, *, threshold: float = 0.35, prior_demosaic_sensitivity: str = "normal"):
        self.calls.append((frame_index, threshold, prior_demosaic_sensitivity))
        return ()


@pytest.mark.parametrize("preset", ["low", "normal", "balanced", "high", "aggressive"])
def test_sensitivity_presets_supported_end_to_end(preset: str) -> None:
    enum_val = Sensitivity(preset)
    assert enum_val.value == preset
    det = _StubDetector()
    adapter = RfdetrResidualBlockDetector(det, threshold=_sensitivity_threshold(preset), prior_demosaic_sensitivity=preset)  # type: ignore[arg-type]
    assert adapter.residual_fraction(np.zeros((16, 16, 3), dtype=np.uint8), frame_index=0) == 0.0
    assert det.calls[0][0] == 0


def test_rfdetr_rejects_invalid_sensitivity() -> None:
    with pytest.raises(ValueError, match="prior_demosaic_sensitivity"):
        RfdetrResidualBlockDetector(_StubDetector(), prior_demosaic_sensitivity="extreme")  # type: ignore[arg-type]


def test_sensitivity_thresholds_match_calibration() -> None:
    assert _sensitivity_threshold("low") == pytest.approx(0.45)
    assert _sensitivity_threshold("normal") == pytest.approx(0.35)
    assert _sensitivity_threshold("balanced") == pytest.approx(0.35)
    assert _sensitivity_threshold("high") == pytest.approx(0.25)
    assert _sensitivity_threshold("aggressive") == pytest.approx(0.25)


def test_manual_scan_rois_resolves_none_propagation_before_bounds_check() -> None:
    settings = {
        "coverage_mode": "manual_brush",
        "manual_strokes": [
            {
                "stroke_id": "s1",
                "frame_index": 2,
                "start_frame": 999,
                "end_frame": 1000,
                "points": [[0.2, 0.2], [0.4, 0.4]],
                "radius_px": 4.0,
                "erase": False,
                "propagate_mode": "none",
            }
        ],
    }
    rois = _manual_scan_rois(settings, frame_count=10, width=100, height=100)
    assert len(rois) == 1
    assert rois[0].start_frame == 2
    assert rois[0].end_frame == 2


def test_restoration_settings_roi_box_validation() -> None:
    ok = RestorationSettings(roi_box=(0.1, 0.2, 0.5, 0.4))
    assert ok.roi_box == (0.1, 0.2, 0.5, 0.4)
    for bad in ((0.8, 0.0, 0.5, 0.5), (-0.1, 0.0, 0.5, 0.5), (0.0, 0.0, 0.0, 0.5)):
        with pytest.raises(ValidationError):
            RestorationSettings(roi_box=bad)


def test_still_image_restore_request_accepts_extended_v2_fields(tmp_path: Path) -> None:
    req = StillImageRestoreRequest(
        input_path=str(tmp_path / "in.png"),
        output_path=str(tmp_path / "out.png"),
        face_fidelity=0.55,
        reference_face_path=str(tmp_path / "ref.png"),
        detect_threshold=0.4,
        restoration_model_id="kiyo-v4",
        blur_rescue_enabled=True,
        blur_backend="restormer_defocus",
        upscale_enabled=False,
        upscale_model_id=None,
        scale_factor=2.0,
        roi_box=(0.1, 0.1, 0.5, 0.5),
        lora_modules=[],
    )
    assert req.face_fidelity == 0.55
    assert req.blur_backend == "restormer_defocus"
    assert req.roi_box == (0.1, 0.1, 0.5, 0.5)


def test_image_restore_roi_box_clips_detected_regions(tmp_path: Path) -> None:
    src = tmp_path / "src.png"
    dst = tmp_path / "dst.png"
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    Image.fromarray(img).save(src)

    class _Scanner:
        def detect(self, frame_index: int, rgb: np.ndarray, *, threshold: float = 0.35):
            return (Detection(0, "mosaic_ltx", 0.9, Box(0.0, 0.0, 64.0, 64.0)),)

    class _Orch:
        def restore_frames_to_sink(self, frames, regions, sink):
            assert len(regions[0].regions) == 1
            assert regions[0].regions[0].box == (16, 16, 48, 48)
            sink(0, frames[0])
            return {"frames_written": 1}

    result = restore_image(
        src,
        dst,
        config=ImageRestoreConfig(roi_box=(0.25, 0.25, 0.5, 0.5)),
        scanner=_Scanner(),
        orchestrator=_Orch(),
    )
    assert result.clean_passthrough is False
    assert result.regions[0].box == (16, 16, 48, 48)
    assert result.outside_mask_exact_verified is True


def test_api_restore_image_builds_and_closes_identity_locker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src.png"
    dst = tmp_path / "dst.png"
    Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8)).save(src)

    closed = {"count": 0}
    seen_orch = {"value": None}

    class _FakeLocker:
        def close(self) -> None:
            closed["count"] += 1

    fake_orch = object()
    import nirmal.restore.image_restorer as ir

    monkeypatch.setattr(ir, "build_identity_locked_orchestrator", lambda _cfg: (fake_orch, _FakeLocker()))
    monkeypatch.setattr(
        ir,
        "restore_image",
        lambda inp, outp, *, config=None, orchestrator=None, **_kw: (
            seen_orch.__setitem__("value", orchestrator),
            {"input_path": inp, "output_path": outp, "clean_passthrough": True},
        )[1],
    )

    store = JobStore(tmp_path / f"img-{uuid4().hex}.sqlite3")
    app = create_app(store=store, session_token=TOKEN, bound_port=BOUND_PORT, session_id=str(uuid4()), on_shutdown=lambda: None)
    with TestClient(app, base_url=f"http://127.0.0.1:{BOUND_PORT}") as client, store:
        resp = client.post(
            "/api/v2/restore/image",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={
                "input_path": str(src),
                "output_path": str(dst),
                "face_identity_lock_enabled": True,
                "allow_non_commercial_identity_models": True,
            },
        )
    assert resp.status_code == 200, resp.text
    assert seen_orch["value"] is fake_orch
    assert closed["count"] == 1


def test_loopback_cors_origin_host_and_extended_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    origin = "http://127.0.0.1:1420"
    assert _validated_allowed_origin(origin) == origin
    monkeypatch.setenv("NIRMAL_ALLOWED_ORIGIN", origin)
    store = JobStore(tmp_path / f"cors-{uuid4().hex}.sqlite3")
    app = create_app(store=store, session_token=TOKEN, bound_port=BOUND_PORT, session_id=str(uuid4()), on_shutdown=lambda: None)
    with TestClient(app, base_url=f"http://localhost:{BOUND_PORT}") as client, store:
        preflight = client.request(
            "OPTIONS",
            "/api/v2/health",
            headers={
                "Origin": origin,
                "Host": f"localhost:{BOUND_PORT}",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization, accept, x-nirmal-token, range",
            },
        )
        assert preflight.status_code == 204
        assert preflight.headers["access-control-allow-origin"] == origin
        allow_headers = preflight.headers["access-control-allow-headers"].lower()
        for hdr in ("authorization", "accept", "x-nirmal-token", "range"):
            assert hdr in allow_headers
        actual = client.get("/api/v2/health", headers={"Origin": origin, "Authorization": f"Bearer {TOKEN}"})
        assert actual.status_code == 200
        assert actual.headers["access-control-expose-headers"] == "Accept-Ranges, Content-Range, Content-Length"


def test_audio_timings_match_allows_mp4_priming_only() -> None:
    src = [
        (Fraction(-1024, 48000), Fraction(-1024, 48000), Fraction(1024, 48000)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(1024, 48000)),
        (Fraction(1024, 48000), Fraction(1024, 48000), Fraction(896, 48000)),
    ]
    shifted_padded = [
        (Fraction(0, 1), Fraction(0, 1), Fraction(1024, 48000)),
        (Fraction(1024, 48000), Fraction(1024, 48000), Fraction(1024, 48000)),
        (Fraction(2048, 48000), Fraction(2048, 48000), Fraction(1024, 48000)),
    ]
    assert _audio_timings_match(src, shifted_padded, is_mp4_mov=True) is True
    assert _audio_timings_match(src, shifted_padded, is_mp4_mov=False) is False
    bad_mid = list(shifted_padded)
    bad_mid[1] = (Fraction(2000, 48000), Fraction(2000, 48000), Fraction(1024, 48000))
    assert _audio_timings_match(src, bad_mid, is_mp4_mov=True) is False


def test_smart_splice_handles_real_mp4_aac_priming_and_rejects_mkv_priming(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg unavailable")
    mp4_src = tmp_path / "src.mp4"
    mp4_out = tmp_path / "out.mp4"
    mkv_src = tmp_path / "src.mkv"
    mkv_out = tmp_path / "out.mkv"
    subprocess.run(
        [
            ffmpeg, "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=24:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "12", "-keyint_min", "12", "-sc_threshold", "0", "-bf", "0",
            "-x264-params", "open-gop=0:keyint=12:min-keyint=12:scenecut=0",
            "-c:a", "aac", "-b:a", "96k", "-shortest", str(mp4_src),
        ],
        check=True,
    )
    store = ReplacementFrameStore(expected_hw=(72, 128), expected_frame_count=24)
    for idx in range(12):
        store.put(idx, np.full((72, 128, 3), 120, dtype=np.uint8))

    res, reasons = execute_smart_gop_splice(
        source_path=mp4_src,
        output_path=mp4_out,
        replacements=store,
        config=FrameMuxConfig(video_codec="libx264", pix_fmt="yuv420p", splice_mode="smart_gop", preserve_audio=True),
    )
    assert res is not None and res.ok, f"MP4 AAC smart splice failed: {reasons}"
    assert res.packet_copied_frame_count == 12
    assert res.reencoded_frame_count == 12

    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(mp4_src), "-c", "copy", str(mkv_src)], check=True)
    mkv_res, mkv_reasons = execute_smart_gop_splice(
        source_path=mkv_src,
        output_path=mkv_out,
        replacements=store,
        config=FrameMuxConfig(video_codec="libx264", pix_fmt="yuv420p", splice_mode="smart_gop", preserve_audio=True),
    )
    assert mkv_res is None
    assert "matroska_priming_unsupported" in mkv_reasons

    # auto mode falls back cleanly to full_reencode without failing.
    auto_res = mux_video_with_replacements(
        source_path=mkv_src,
        output_path=mkv_out,
        replacements=store,
        config=FrameMuxConfig(video_codec="libx264", pix_fmt="yuv420p", splice_mode="auto", preserve_audio=True),
    )
    assert auto_res.status is FrameMuxStatus.COMPLETED
    assert "matroska_priming_unsupported" in auto_res.fallback_reasons


def test_specialist_streaming_skips_clean_windows_on_long_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg unavailable")
    total = _SPECIALIST_STREAM_WINDOW_FRAMES + 16
    video = tmp_path / "long.mp4"
    subprocess.run(
        [
            ffmpeg, "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=24:d={total / 24:.3f}",
            "-frames:v", str(total), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
    )
    window_sizes: list[int] = []
    emitted: list[int] = []

    import nirmal.restore.multi_specialist as ms

    class _FakeOrchestrator:
        def __init__(self, config, face_identity_refiner=None, local_runtime=None):
            pass

        def restore_frames_to_sink(self, frames, regions, sink, cancel_check=None):
            window_sizes.append(len(frames))
            for idx, frame in enumerate(frames):
                sink(idx, frame)
            return {"frames_written": len(frames)}

    monkeypatch.setattr(ms, "MultiSpecialistOrchestrator", _FakeOrchestrator)
    span = SpanRecord(
        span_id=str(uuid4()),
        start_frame=10,
        end_frame=12,
        kind=SpanKind.FACE_MOSAIC,
        rois=[SpanROI(frame=10, x0=0, y0=0, x1=16, y1=16)],
    )
    manifest = SimpleNamespace(spans=(span,))
    result = _restore_with_optional_specialist_adapter(
        lambda **_kw: None,
        restore_kwargs={
            "source_path": video,
            "manifest": manifest,
            "frame_sink": lambda i, _f: emitted.append(i),
            "device": "cpu",
        },
        specialist_kwargs={
            "performance_mode": "balanced",
            "restore_general_enabled": True,
            "face_enhancement_enabled": True,
        },
    )
    assert result.status == "completed"
    # Second chunk (frames 128..143) has zero active frames and is skipped cleanly.
    assert window_sizes == [_SPECIALIST_STREAM_WINDOW_FRAMES]
    assert emitted == [10, 11, 12]


def test_convert_media_probe_subtitle_container_support() -> None:
    mp4_sub = _MediaProbe(1.0, 100, "yuv420p", 1, 96000, {}, subtitle_codecs=("mov_text",))
    mkv_sub = _MediaProbe(1.0, 100, "yuv420p", 1, 96000, {}, subtitle_codecs=("subrip",))
    assert mp4_sub.subtitle_streams_supported_by("mp4") is True
    assert mp4_sub.subtitle_streams_supported_by("mkv") is False
    assert mkv_sub.subtitle_streams_supported_by("mkv") is True
    assert mkv_sub.subtitle_streams_supported_by("mp4") is False


def test_v2_dispatcher_close_awaits_stop_notification_tasks(tmp_path: Path) -> None:
    async def run() -> bool:
        store = JobStore(tmp_path / f"disp-{uuid4().hex}.sqlite3")
        finished = False

        async def pending_stop() -> None:
            nonlocal finished
            await asyncio.sleep(0.05)
            finished = True

        dispatcher = V2JobDispatcher(store)
        task = asyncio.create_task(pending_stop())
        dispatcher._stop_notification_tasks[("j1", object())] = task
        await dispatcher.close()
        store.close()
        return finished

    assert asyncio.run(run()) is True
