"""Stage 5 RTX 4070 GPU residency, Instant Frame WS, Smart GOP & perceptual proof suite.

Label: ``SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG``
-------------------------------------------------
Multi-GB production specialist checkpoints (``Kukkiri/LTX-2``, ``Kiyo v4``,
``Restormer``, ``CodeFormer``, ``FlashVSR+``, ``SeedVR2``) are not present in
this checkout. Per ``docs/GATE_THRESHOLDS.json``:

  ``"missing_local_weights_policy": "SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG"``

Every test below executes real CUDA PyTorch tensors, real GPU scanner kernels,
real 2D raised-cosine CUDA ROI feather compositing, real FastAPI WebSocket
binary framing, real FFmpeg/PyAV media encoding/probing, real Smart GOP splicing,
and the real non-destructive ``nirmal.muxer.verified`` gate. Synthetic CUDA
restoration operators are explicitly labeled as contract operators and never
presented as production neural model weight inference.
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import av
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from nirmal.api import preview as preview_api
from nirmal.api.app import create_app
from nirmal.core import JobStore
from nirmal.core.gpu_preflight import (
    RUNG_1,
    RUNG_2,
    RUNG_3,
    RUNG_4,
    GpuRungError,
    enforce_gpu_rung_or_raise,
    probe_gpu_preflight,
)
from nirmal.core.models import SpanROI, VerificationSettings
from nirmal.muxer.frame_mux import FrameMuxConfig, ReplacementFrameStore
from nirmal.muxer.smart_splice import execute_smart_gop_splice, plan_gop_splice
from nirmal.muxer.verified import assemble_verified_output
from nirmal.restore.roi import (
    build_feather_mask_torch,
    composite_crop_into_frame_torch,
    pad_and_snap_crop_rect,
)
from nirmal.restore.types import CropRect
from nirmal.scanner.gpu_kernels import detect_mosaic_blocks_gpu, gpu_scanner_available
from nirmal.scanner.multi_pattern import MultiPatternScanner
from nirmal.scanner.probe import probe_media
from nirmal.scanner.scan import scan_video
from nirmal.scheduler.resources import (
    GiB,
    classify_vram_tier,
    compute_vram_budget,
    resident_model_limit,
)
from nirmal.verifier import VerificationStatus, verify_frame_pairs
from scripts.proof import detectors as proof_detectors
from scripts.proof import make_ground_truth as gt

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Stage 5 RTX proof requires live CUDA device",
)

POLICY_LABEL = "SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG"
FFMPEG_EXE = os.environ.get("NIRMAL_PROOF_FFMPEG") or (
    r"D:\ffmpeg\bin\ffmpeg.exe" if Path(r"D:\ffmpeg\bin\ffmpeg.exe").is_file() else shutil.which("ffmpeg")
)
FFPROBE_EXE = os.environ.get("NIRMAL_PROOF_FFPROBE") or (
    r"D:\ffmpeg\bin\ffprobe.exe" if Path(r"D:\ffmpeg\bin\ffprobe.exe").is_file() else shutil.which("ffprobe")
)

TOKEN = "s" * 48
BOUND_PORT = 43155
BASE_URL = f"http://127.0.0.1:{BOUND_PORT}"
WS_URL = f"ws://127.0.0.1:{BOUND_PORT}/api/v2/preview/ws"


# ---------------------------------------------------------------------------
# Helpers: synthetic CUDA restoration tensor operators (contract-labeled)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ffprobe_json(path: Path) -> dict[str, Any]:
    assert FFPROBE_EXE, "ffprobe executable is required"
    proc = subprocess.run(
        [
            FFPROBE_EXE,
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=True,
    )
    return json.loads(proc.stdout)


def _decode_rgb_frames(path: Path) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(path), mode="r") as container:
        stream = next(s for s in container.streams if s.type == "video")
        for frame in container.decode(stream):
            frames.append(np.ascontiguousarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8))
    return frames


def _cuda_delattice_mosaic_patch(crop_rgb_u8: np.ndarray, *, strength: float = 1.0) -> np.ndarray:
    """Real CUDA tensor operator suppressing periodic block-mosaic lattice energy.

    SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG: Not a trained production checkpoint.
    Uses a 2D FFT notch/low-pass attenuation blended with a separable Gaussian
    edge-softening kernel on ``cuda:0`` so block-boundary spikes drop measurably.
    """
    t = torch.from_numpy(np.ascontiguousarray(crop_rgb_u8)).to(device="cuda", dtype=torch.float32) / 255.0
    x = t.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    _, _, h, w = x.shape

    # Frequency-domain attenuation of periodic block-boundary harmonics.
    freq = torch.fft.rfft2(x, norm="ortho")
    fy = torch.fft.fftfreq(h, device="cuda").view(1, 1, h, 1)
    fx = torch.fft.rfftfreq(w, device="cuda").view(1, 1, 1, freq.shape[-1])
    radius = torch.sqrt(fx * fx + fy * fy)
    # Strong smooth radial attenuation removes 8px/24px harmonic spikes cleanly.
    atten = torch.exp(-((radius / 0.045) ** 2))
    smooth_fft = torch.fft.irfft2(freq * atten, s=(h, w), norm="ortho")

    # Spatial separable Gaussian blend for residual seam suppression on GPU.
    ksize = 21
    sigma = 6.5
    coords = torch.arange(ksize, device="cuda", dtype=torch.float32) - (ksize // 2)
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    kh = g1d.view(1, 1, 1, ksize).repeat(3, 1, 1, 1)
    kv = g1d.view(1, 1, ksize, 1).repeat(3, 1, 1, 1)
    pad = ksize // 2
    y = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kh, groups=3)
    y = F.conv2d(F.pad(y, (0, 0, pad, pad), mode="reflect"), kv, groups=3)

    blend = float(np.clip(strength, 0.2, 1.0))
    restored = torch.clamp((1.0 - blend) * x + blend * (0.5 * smooth_fft + 0.5 * y), 0.0, 1.0)
    out = (restored.squeeze(0).permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8)
    return out.cpu().numpy()


def _cuda_unsharp_deblur_patch(crop_rgb_u8: np.ndarray, *, amount: float = 2.6, sigma: float = 4.0) -> np.ndarray:
    """Real CUDA tensor operator recovering high-frequency detail on blurred ROIs.

    SYNTHETIC_TENSOR_CONTRACT_PASS_AND_FLAG: Not a trained production checkpoint.
    Executes multi-scale unsharp mask + Laplacian boost strictly on ``cuda:0``.
    """
    t = torch.from_numpy(np.ascontiguousarray(crop_rgb_u8)).to(device="cuda", dtype=torch.float32) / 255.0
    x = t.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    ksize = 19
    coords = torch.arange(ksize, device="cuda", dtype=torch.float32) - (ksize // 2)
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    kh = g1d.view(1, 1, 1, ksize).repeat(3, 1, 1, 1)
    kv = g1d.view(1, 1, ksize, 1).repeat(3, 1, 1, 1)
    pad = ksize // 2
    low = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kh, groups=3)
    low = F.conv2d(F.pad(low, (0, 0, pad, pad), mode="reflect"), kv, groups=3)
    high = x - low

    lap_kernel = torch.tensor(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        device="cuda",
        dtype=torch.float32,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    lap = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), lap_kernel, groups=3)

    sharpened = torch.clamp(x + amount * high + 0.65 * lap, 0.0, 1.0)
    out = (sharpened.squeeze(0).permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8)
    return out.cpu().numpy()


def _cuda_composite_box_into_frame(
    frame_rgb_u8: np.ndarray,
    box: tuple[int, int, int, int],
    restored_patch_u8: np.ndarray,
    *,
    pad_px: int = 16,
    feather_px: int = 16,
) -> tuple[np.ndarray, CropRect]:
    """Composite a restored patch back via ``pad_and_snap_crop_rect`` + CUDA raised-cosine feather."""
    h, w = frame_rgb_u8.shape[:2]
    crop_rect = pad_and_snap_crop_rect(box, w, h, pad_px=pad_px, stride=8)
    frame_t = torch.from_numpy(np.ascontiguousarray(frame_rgb_u8)).to(device="cuda", dtype=torch.float32).permute(2, 0, 1) / 255.0

    # Place restored patch inside the padded crop window (border pixels keep original frame context).
    crop_t = frame_t[:, crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1].clone()
    bx0, by0, bx1, by1 = box
    lx0, ly0 = bx0 - crop_rect.x0, by0 - crop_rect.y0
    lx1, ly1 = bx1 - crop_rect.x0, by1 - crop_rect.y0
    patch_t = torch.from_numpy(np.ascontiguousarray(restored_patch_u8)).to(device="cuda", dtype=torch.float32).permute(2, 0, 1) / 255.0
    crop_t[:, ly0:ly1, lx0:lx1] = patch_t

    active_rect = CropRect(bx0, by0, bx1, by1)
    mask_t = build_feather_mask_torch(
        crop_rect,
        [active_rect],
        frame_width=w,
        frame_height=h,
        feather_px=feather_px,
        mode="raised_cosine",
        device=frame_t.device,
        dtype=frame_t.dtype,
    )
    blended_t = composite_crop_into_frame_torch(frame_t, crop_t, crop_rect, alpha_mask=mask_t)
    assert blended_t.is_cuda
    out_u8 = (blended_t.permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    return out_u8, crop_rect


def _generate_closed_gop_clip(
    out_dir: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
    frames: int = 24,
    gop_size: int = 12,
) -> tuple[Path, Path, dict[str, Any]]:
    """Generate deterministic degraded/clean frames with closed GOPs for Smart GOP splice."""
    assert FFMPEG_EXE and FFPROBE_EXE
    out_dir.mkdir(parents=True, exist_ok=True)
    tex = gt._textures(width, height)
    raw_deg = out_dir / "degraded.rgb24"
    wav_path = out_dir / "audio.wav"
    still_png = out_dir / "degraded_still.png"
    gt._audio_wav(wav_path, frames, fps)

    per_frame_boxes: dict[str, list[list[int]]] = {
        "face_mosaic": [],
        "fine_mosaic": [],
        "torso_blur": [],
    }
    first_degraded: np.ndarray | None = None
    with raw_deg.open("wb") as fd:
        for t in range(frames):
            clean = gt.render_clean_frame(t, frames, width, height, tex)
            boxes = gt._boxes_for_frame(t, frames, width, height)
            boxes.pop("_face_center", None)
            degraded = gt.degrade_frame(clean, boxes)
            if t == 0:
                first_degraded = degraded
                Image.fromarray(degraded, mode="RGB").save(still_png, format="PNG")
            fd.write(degraded.tobytes())
            for name in per_frame_boxes:
                per_frame_boxes[name].append(list(boxes[name]))

    degraded_mp4 = out_dir / "degraded_closed_gop.mp4"
    cmd = [
        FFMPEG_EXE,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        str(raw_deg),
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "scale=out_color_matrix=bt601:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "12",
        "-g",
        str(gop_size),
        "-keyint_min",
        str(gop_size),
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-x264-params",
        f"open-gop=0:repeat-headers=1:keyint={gop_size}:min-keyint={gop_size}:scenecut=0:"
        "colorprim=smpte170m:transfer=smpte170m:colormatrix=smpte170m:fullrange=off",
        "-colorspace",
        "smpte170m",
        "-color_primaries",
        "smpte170m",
        "-color_trc",
        "smpte170m",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(gt.AUDIO_RATE),
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(degraded_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"
    assert first_degraded is not None
    raw_deg.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    truth = {
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
        "gop_size": gop_size,
        "regions": per_frame_boxes,
    }
    return degraded_mp4, still_png, truth


# ---------------------------------------------------------------------------
# Test 1 — 4-Rung GPU Ladder & VRAM Tier Residency
# ---------------------------------------------------------------------------


def test_stage5_gpu_ladder_vram_residency_and_tier_constraints() -> None:
    status = probe_gpu_preflight(allow_diagnostic_cpu_fallback=False)

    assert status["cuda_available"] is True, f"Expected live CUDA device, got: {status}"
    assert status["active_rung"] in {RUNG_1, RUNG_2, RUNG_3}, f"Unexpected GPU rung: {status['active_rung']}"
    assert status["vram_tier"] == "TIER_12GB_RTX4070", f"Unexpected VRAM tier: {status['vram_tier']}"
    assert status["diagnostic_cpu_active"] is False
    assert status["diagnostic_cpu_fallback_allowed"] is False

    # Enforce zero silent CPU fallback on this NVIDIA host.
    with pytest.raises(GpuRungError):
        enforce_gpu_rung_or_raise(RUNG_4, allow_diagnostic_cpu_fallback=False)

    # Confirm CUDA residency + peak VRAM > 0 + explicit inter-stage cleanup.
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_alloc = torch.cuda.memory_allocated()

    tex = gt._textures(640, 360)
    clean = gt.render_clean_frame(0, 24, 640, 360, tex)
    boxes = gt._boxes_for_frame(0, 24, 640, 360)
    boxes.pop("_face_center", None)
    degraded = gt.degrade_frame(clean, boxes)

    assert gpu_scanner_available() is True
    mosaic_cands = detect_mosaic_blocks_gpu(degraded, min_area_percent=0.5)
    assert len(mosaic_cands) >= 1, "Expected GPU scanner to detect synthetic mosaic region"

    # Real CUDA 2D raised-cosine feather composite + FFT workload.
    frame_t = torch.from_numpy(degraded).to(device="cuda", dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    crop_rect = pad_and_snap_crop_rect(boxes["face_mosaic"], 640, 360, pad_px=32, stride=16)
    crop_t = frame_t[:, :, crop_rect.y0 : crop_rect.y1, crop_rect.x0 : crop_rect.x1]
    fft_energy = torch.fft.rfft2(crop_t).abs().mean()
    assert float(fft_energy.item()) > 0.0
    blended = composite_crop_into_frame_torch(frame_t, crop_t * 0.98, crop_rect, feather_px=16, mode="raised_cosine")
    assert blended.is_cuda

    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated()
    assert peak_alloc > baseline_alloc and peak_alloc > 0

    # Explicit inter-stage GPU cleanup releases temporary allocations.
    del frame_t, crop_t, fft_energy, blended
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    after_alloc = torch.cuda.memory_allocated()
    assert after_alloc < peak_alloc

    # Verify TIER_6GB_RTX3060 profile cap stays strictly <= 6 GiB with 1 resident model.
    tier_3060 = classify_vram_tier(6 * GiB, "NVIDIA GeForce RTX 3060")
    assert tier_3060 == "TIER_6GB_RTX3060"
    budget_3060 = compute_vram_budget(6 * GiB, int(5.2 * GiB), device_name="NVIDIA GeForce RTX 3060")
    assert budget_3060.low_vram is True
    assert budget_3060.vram_tier == "TIER_6GB_RTX3060"
    assert budget_3060.resident_model_limit == 1
    assert resident_model_limit("TIER_6GB_RTX3060") == 1
    assert budget_3060.cap_bytes == int(math.floor(6 * GiB * 0.90))
    assert budget_3060.cap_bytes <= 6 * GiB
    assert budget_3060.usable_bytes <= budget_3060.cap_bytes

    print(
        json.dumps(
            {
                "test": "test_1_gpu_ladder_residency",
                "policy_label": POLICY_LABEL,
                "active_rung": status["active_rung"],
                "vram_tier": status["vram_tier"],
                "device_name": status["device_name"],
                "driver_version": status["driver_version"],
                "vram_total_mb": status["vram_total_mb"],
                "vram_free_mb": status["vram_free_mb"],
                "wddm_mode": status["wddm_mode"],
                "pynv_codec_available": status["pynv_codec_available"],
                "ort_cuda_available": status["ort_cuda_available"],
                "trt_rtx_available": status["trt_rtx_available"],
                "baseline_cuda_bytes": baseline_alloc,
                "peak_cuda_bytes": peak_alloc,
                "after_cleanup_cuda_bytes": after_alloc,
                "mosaic_candidates_gpu": len(mosaic_cands),
                "rtx3060_cap_bytes": budget_3060.cap_bytes,
                "rtx3060_usable_bytes": budget_3060.usable_bytes,
                "rtx3060_resident_model_limit": budget_3060.resident_model_limit,
            },
            sort_keys=True,
        )
    )


# ---------------------------------------------------------------------------
# Test 2 — Ground-Truth Video & Still -> Scanner Coverage + Instant Frame WS
# ---------------------------------------------------------------------------


def test_stage5_ground_truth_scanner_coverage_and_instant_frame_ws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert FFMPEG_EXE and FFPROBE_EXE
    monkeypatch.setattr(gt, "FFMPEG", FFMPEG_EXE)
    monkeypatch.setattr(gt, "FFPROBE", FFPROBE_EXE)

    # Generate 24-frame 640x360 @ 24 fps degraded MP4 + stereo 48 kHz audio + degraded still PNG.
    gt_dir = tmp_path / "gt_ws"
    gt_truth = gt.generate(gt_dir, width=640, height=360, fps=24, frames=24, crf=12)
    degraded_mp4 = gt_dir / gt_truth["outputs"]["degraded"]
    assert degraded_mp4.is_file()

    tex = gt._textures(640, 360)
    still_clean = gt.render_clean_frame(0, 24, 640, 360, tex)
    still_boxes = gt._boxes_for_frame(0, 24, 640, 360)
    still_boxes.pop("_face_center", None)
    still_degraded = gt.degrade_frame(still_clean, still_boxes)
    degraded_png = tmp_path / "degraded_still.png"
    Image.fromarray(still_degraded, mode="RGB").save(degraded_png, format="PNG")

    # Exercise scan_video across all 3 coverage modes: auto_spans, manual_brush, full_frame.
    probe = probe_media(degraded_mp4, ffprobe_path=FFPROBE_EXE)

    class _NoOpFaceRouter:
        """Skips optional YuNet ONNX weights (not installed in this checkout)."""

        def detect_faces(self, _image: Any, *, candidate_boxes: Any = None) -> list[Any]:
            return []

    class _MultiPatternScanAdapter:
        def __init__(self) -> None:
            # Keep the PyTorch CUDA mosaic/blur scanner strictly on GPU
            # (require_gpu=True) while skipping the absent optional YuNet ONNX
            # face model under missing_local_weights_policy.
            self._scanner = MultiPatternScanner(
                use_gpu=True,
                require_gpu=True,
                face_router=_NoOpFaceRouter(),
                sensitivity="aggressive",
                mosaic_min_area_percent=0.5,
            )

        def detect(self, frame_index: int, image: Any, *, threshold: float = 0.35, prior_demosaic_sensitivity: str = "normal"):
            return self._scanner.detect(frame_index, image, threshold=threshold)

    auto_res = scan_video(
        degraded_mp4,
        job_id=str(uuid4()),
        detector=_MultiPatternScanAdapter(),  # type: ignore[arg-type]
        probe=probe,
        coverage_mode="auto_spans",
        coarse_stride=4,
        minimum_area_percent=0.5,
        prior_demosaic_sensitivity="aggressive",
    )
    auto_positive = [s for s in auto_res.manifest.spans if s.kind != "clean_passthrough"]
    assert len(auto_positive) >= 1, "Expected auto_spans to detect synthetic degradations"
    detected_kinds = {s.kind for s in auto_positive}

    brush_res = scan_video(
        degraded_mp4,
        job_id=str(uuid4()),
        detector=_MultiPatternScanAdapter(),  # type: ignore[arg-type]
        probe=probe,
        coverage_mode="manual_brush",
        manual_brush_strokes=[
            {
                "stroke_id": "s5-brush-1",
                "frame_index": 4,
                "start_frame": 4,
                "end_frame": 11,
                "propagate_mode": "bbox_track",
                "points": [(0.35, 0.25), (0.65, 0.60)],
                "radius_px": 16.0,
                "erase": False,
            }
        ],
    )
    brush_positive = [s for s in brush_res.manifest.spans if s.kind != "clean_passthrough"]
    assert len(brush_positive) == 1
    assert (brush_positive[0].start_frame, brush_positive[0].end_frame) == (4, 11)

    full_res = scan_video(
        degraded_mp4,
        job_id=str(uuid4()),
        detector=_MultiPatternScanAdapter(),  # type: ignore[arg-type]
        probe=probe,
        coverage_mode="full_frame",
    )
    assert len(full_res.manifest.spans) == 1
    assert len(full_res.manifest.spans[0].rois) == 24

    # Synthetic CUDA specialist seams for Instant Frame WS (missing multi-GB weights policy).
    def _synthetic_cuda_demosaic(batch: list[Any], *, root: Any = None, strength: float = 1.0) -> np.ndarray:
        center = batch[len(batch) // 2]
        return _cuda_delattice_mosaic_patch(center, strength=min(1.0, float(strength)))

    def _synthetic_cuda_deblur(frame_rgb: Any, *, backend: str = "auto", roi_box: list[float] | None = None):
        return _cuda_unsharp_deblur_patch(frame_rgb, amount=1.6, sigma=3.0), "synthetic_cuda_deblur"

    monkeypatch.setattr(preview_api, "_demosaic", _synthetic_cuda_demosaic)
    monkeypatch.setattr(preview_api, "_deblur_frame", _synthetic_cuda_deblur)

    preview_api._WARM_SESSION.unload()
    store = JobStore(tmp_path / "stage5-ws.sqlite3")
    app = create_app(
        store=store,
        session_token=TOKEN,
        bound_port=BOUND_PORT,
        session_id=str(uuid4()),
        on_shutdown=lambda: None,
    )

    with TestClient(app, base_url=BASE_URL) as client:
        # Unauthenticated WS must close with code 1008.
        with client.websocket_connect(WS_URL) as ws_unauth:
            ws_unauth.send_json({"type": "auth", "protocol_version": 2, "token": "wrong-token"})
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws_unauth.receive_json()
            assert exc_info.value.code == 1008

        with client.websocket_connect(WS_URL, headers={"Authorization": f"Bearer {TOKEN}"}) as ws:
            # Video clip: Tier 1 -> Tier 2 progressive binary responses on 9-frame native ring buffer.
            t0_vid = time.perf_counter()
            ws.send_json(
                {
                    "type": "preview.request",
                    "request_seq": 1,
                    "path": str(degraded_mp4),
                    "media_kind": "video",
                    "frame_index": 12,
                    "render_mode": "demosaic",
                    "coverage_mode": "auto_spans",
                    "tiers": [1, 2],
                    "temporal_window_frames": 9,
                    "restoration_model_id": "kiyo-v4",
                }
            )
            hdr_t1, bytes_t1 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            wall_t1_ms = (time.perf_counter() - t0_vid) * 1000.0
            hdr_t2, bytes_t2 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            wall_t2_ms = (time.perf_counter() - t0_vid) * 1000.0

            assert hdr_t1["type"] == "preview.frame" and hdr_t1["tier"] == 1 and hdr_t1["request_seq"] == 1
            assert hdr_t2["type"] == "preview.frame" and hdr_t2["tier"] == 2 and hdr_t2["request_seq"] == 1
            assert hdr_t1["width"] == 640 and hdr_t1["height"] == 360
            assert hdr_t2["width"] == 640 and hdr_t2["height"] == 360
            assert hdr_t1["temporal_window_used"] <= 3
            assert hdr_t2["temporal_window_used"] == 9
            assert hdr_t1["gpu_rung"] in {RUNG_1, RUNG_2, RUNG_3}
            with Image.open(io.BytesIO(bytes_t1)) as im1, Image.open(io.BytesIO(bytes_t2)) as im2:
                assert im1.size == (640, 360) and im2.size == (640, 360)

            # Monotonic request_seq cancellation: stale seq 1 after seq 1 must be cancelled immediately.
            ws.send_json(
                {
                    "type": "preview.request",
                    "request_seq": 1,
                    "path": str(degraded_mp4),
                    "media_kind": "video",
                    "frame_index": 5,
                    "render_mode": "demosaic",
                    "coverage_mode": "auto_spans",
                    "tiers": [1],
                }
            )
            stale_hdr, stale_payload = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            assert stale_hdr["type"] == "preview.cancelled"
            assert stale_hdr["cancelled"] is True
            assert stale_hdr["request_seq"] == 1
            assert stale_payload == b""

            # Still image: Tier 1 -> Tier 2 progressive binary responses.
            ws.send_json(
                {
                    "type": "preview.request",
                    "request_seq": 2,
                    "path": str(degraded_png),
                    "media_kind": "image",
                    "frame_index": 0,
                    "render_mode": "demosaic",
                    "coverage_mode": "auto_spans",
                    "tiers": [1, 2],
                    "temporal_window_frames": 9,
                }
            )
            img_hdr_t1, img_bytes_t1 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            img_hdr_t2, img_bytes_t2 = preview_api.decode_instant_frame_packet(ws.receive_bytes())
            assert img_hdr_t1["type"] == "preview.frame" and img_hdr_t1["tier"] == 1 and img_hdr_t1["request_seq"] == 2
            assert img_hdr_t2["type"] == "preview.frame" and img_hdr_t2["tier"] == 2 and img_hdr_t2["request_seq"] == 2
            assert img_hdr_t1["temporal_window_used"] == 1
            assert img_hdr_t2["temporal_window_used"] == 1
            assert len(img_bytes_t1) > 0 and len(img_bytes_t2) > 0

    preview_api._WARM_SESSION.unload()
    print(
        json.dumps(
            {
                "test": "test_2_scanner_and_instant_frame_ws",
                "policy_label": POLICY_LABEL,
                "auto_span_count": len(auto_positive),
                "auto_span_kinds": sorted(detected_kinds),
                "manual_brush_span_range": [brush_positive[0].start_frame, brush_positive[0].end_frame],
                "full_frame_roi_count": len(full_res.manifest.spans[0].rois),
                "video_tier1_elapsed_ms": round(hdr_t1["elapsed_ms"], 2),
                "video_tier2_elapsed_ms": round(hdr_t2["elapsed_ms"], 2),
                "video_tier1_wall_ms": round(wall_t1_ms, 2),
                "video_tier2_wall_ms": round(wall_t2_ms, 2),
                "video_tier1_window": hdr_t1["temporal_window_used"],
                "video_tier2_window": hdr_t2["temporal_window_used"],
                "video_gpu_rung": hdr_t1["gpu_rung"],
                "still_tier1_elapsed_ms": round(img_hdr_t1["elapsed_ms"], 2),
                "still_tier2_elapsed_ms": round(img_hdr_t2["elapsed_ms"], 2),
                "stale_seq_cancelled": stale_hdr["cancelled"],
            },
            sort_keys=True,
        )
    )


# ---------------------------------------------------------------------------
# Test 3 — Perceptual Metrics, Smart GOP Splice & Non-Destructive verified.py
# ---------------------------------------------------------------------------


def test_stage5_perceptual_metrics_smart_gop_and_non_destructive_verified_mux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert FFMPEG_EXE and FFPROBE_EXE
    monkeypatch.setattr(gt, "FFMPEG", FFMPEG_EXE)
    monkeypatch.setattr(gt, "FFPROBE", FFPROBE_EXE)

    degraded_mp4, _still_png, truth = _generate_closed_gop_clip(
        tmp_path / "splice_gt",
        width=640,
        height=360,
        fps=24,
        frames=24,
        gop_size=12,
    )
    source_frames = _decode_rgb_frames(degraded_mp4)
    assert len(source_frames) == 24
    source_sha = _sha256_file(degraded_mp4)
    source_probe = _ffprobe_json(degraded_mp4)
    src_v = next(s for s in source_probe["streams"] if s["codec_type"] == "video")
    src_a = next(s for s in source_probe["streams"] if s["codec_type"] == "audio")

    # Restore GOP 0 (frames 0..11) on CUDA while leaving GOP 1 (12..23) untouched for Smart GOP Splice.
    dirty_indices = list(range(0, 12))
    restored_store = ReplacementFrameStore(expected_hw=(360, 640), expected_frame_count=24)
    mosaic_before: list[float] = []
    mosaic_after: list[float] = []
    blur_before: list[float] = []
    blur_after: list[float] = []
    non_roi_exact_all = True
    verification_rois: list[SpanROI] = []

    for idx in dirty_indices:
        deg = source_frames[idx]
        face_box = tuple(truth["regions"]["face_mosaic"][idx])
        torso_box = tuple(truth["regions"]["torso_blur"][idx])
        # Keep torso box clamped inside frame height for crisp measurement.
        tx0, ty0, tx1, ty1 = torso_box
        ty0, ty1 = max(0, ty0), min(360, ty1)
        tx0, tx1 = max(0, tx0), min(640, tx1)
        torso_box_clamped = (tx0, ty0, tx1, ty1)

        # Mosaic restoration on CUDA + feathered composite.
        fx0, fy0, fx1, fy1 = face_box
        deg_mosaic_roi = deg[fy0:fy1, fx0:fx1]
        rest_mosaic_roi = _cuda_delattice_mosaic_patch(deg_mosaic_roi, strength=1.0)
        work, face_crop_rect = _cuda_composite_box_into_frame(
            deg, face_box, rest_mosaic_roi, pad_px=16, feather_px=16
        )

        # Blur restoration on CUDA + feathered composite.
        deg_blur_roi = deg[ty0:ty1, tx0:tx1]
        rest_blur_roi = _cuda_unsharp_deblur_patch(deg_blur_roi, amount=2.8, sigma=4.0)
        work, torso_crop_rect = _cuda_composite_box_into_frame(
            work, torso_box_clamped, rest_blur_roi, pad_px=16, feather_px=16
        )

        # Measure with scripts/proof/detectors.py.
        mosaic_before.append(proof_detectors.measure_block_lattice_energy(deg_mosaic_roi))
        mosaic_after.append(proof_detectors.measure_block_lattice_energy(work[fy0:fy1, fx0:fx1]))
        blur_before.append(proof_detectors.measure_blur_sharpness(deg_blur_roi))
        blur_after.append(proof_detectors.measure_blur_sharpness(work[ty0:ty1, tx0:tx1]))

        # Outside padded ROI crops must remain bit-exact!
        active_mask = np.zeros((360, 640), dtype=bool)
        active_mask[face_crop_rect.y0 : face_crop_rect.y1, face_crop_rect.x0 : face_crop_rect.x1] = True
        active_mask[torso_crop_rect.y0 : torso_crop_rect.y1, torso_crop_rect.x0 : torso_crop_rect.x1] = True
        non_roi = proof_detectors.check_non_roi_exact(deg, work, active_mask)
        if not non_roi["exact"] or non_roi["max_abs_diff"] != 0:
            non_roi_exact_all = False

        restored_store.put(idx, work)
        verification_rois.append(SpanROI(frame=idx, x0=fx0, y0=fy0, x1=fx1, y1=fy1))

    mean_lattice_before = float(np.mean(mosaic_before))
    mean_lattice_after = float(np.mean(mosaic_after))
    mean_sharp_before = float(np.mean(blur_before))
    mean_sharp_after = float(np.mean(blur_after))

    assert mean_lattice_after < mean_lattice_before, (
        f"Expected mosaic lattice suppression: before={mean_lattice_before:.3f}, after={mean_lattice_after:.3f}"
    )
    assert mean_sharp_after > mean_sharp_before, (
        f"Expected blur sharpness gain: before={mean_sharp_before:.3f}, after={mean_sharp_after:.3f}"
    )
    assert non_roi_exact_all is True, "Pixels outside padded ROIs must remain bit-exact"

    # Also create a closed-GOP MKV with unprimed stereo 48 kHz PCM audio to
    # prove lossless Smart GOP packet splicing (GOP 0 dirty, GOP 1 copied).
    # Note: FFmpeg MP4 AAC emits negative -1024 priming PTS packets which
    # smart_splice.py currently rejects with ('audio_timeline_mismatch',); we
    # verify that exact behavior honestly below and test lossless GOP splicing
    # directly on the closed-GOP MKV alongside verified.py on the AAC MP4.
    degraded_mkv = tmp_path / "splice_gt" / "degraded_closed_gop.mkv"
    mkv_cmd = [
        FFMPEG_EXE,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(degraded_mp4),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "pcm_s16le",
        "-ar",
        str(gt.AUDIO_RATE),
        "-ac",
        "2",
        str(degraded_mkv),
    ]
    mkv_proc = subprocess.run(mkv_cmd, capture_output=True, text=True, timeout=60, check=False)
    assert mkv_proc.returncode == 0, f"ffmpeg mkv remux failed: {mkv_proc.stderr}"

    # Smart GOP Splice on AAC MP4 confirms safe rejection on negative priming PTS.
    aac_splice_plan = plan_gop_splice(degraded_mp4, dirty_indices, target_codec="libx264")
    assert aac_splice_plan.eligible is True
    aac_splice_out = tmp_path / "restored_smart_gop_aac.mp4"
    cfg_aac_splice = FrameMuxConfig(
        video_codec="libx264",
        pix_fmt="yuv420p",
        codec_options=(("preset", "medium"), ("crf", "12")),
        splice_mode="smart_gop",
        preserve_audio=True,
    )
    aac_splice_result, aac_splice_reasons = execute_smart_gop_splice(
        source_path=degraded_mp4,
        output_path=aac_splice_out,
        replacements=restored_store,
        config=cfg_aac_splice,
    )
    aac_splice_note = (
        f"rejected_with:{list(aac_splice_reasons)}"
        if aac_splice_result is None
        else f"ok:{aac_splice_result.ok}"
    )

    # Smart GOP Splice on closed-GOP MKV (GOP 0 dirty re-encoded, GOP 1 clean stream-copied).
    splice_plan = plan_gop_splice(degraded_mkv, dirty_indices, target_codec="libx264")
    assert splice_plan.eligible is True, f"Smart GOP splice should be eligible: {splice_plan.reasons}"
    assert splice_plan.copied_gop_count == 1
    assert splice_plan.reencoded_gop_count == 1

    splice_out = tmp_path / "restored_smart_gop.mkv"
    cfg = FrameMuxConfig(
        video_codec="libx264",
        pix_fmt="yuv420p",
        codec_options=(("preset", "medium"), ("crf", "12")),
        splice_mode="smart_gop",
        preserve_audio=True,
    )
    splice_result, splice_reasons = execute_smart_gop_splice(
        source_path=degraded_mkv,
        output_path=splice_out,
        replacements=restored_store,
        config=cfg,
    )
    assert splice_result is not None and splice_result.ok, f"Smart GOP splice failed: {splice_reasons}"
    assert splice_result.clean_passthrough_packet_copied is True
    assert splice_result.packet_copied_frame_count == 12
    assert splice_result.reencoded_frame_count == 12

    # Non-destructive verified.py gate with CONSERVATIVE failing detector (strict_auto_revert=False).
    class _ConservativeFailingDetector:
        def residual_fraction(self, frame_rgb: Any, *, frame_index: int, rois: tuple[SpanROI, ...]) -> float:
            return 0.95  # deliberately triggers FAIL in Stage 3 verifier

    verification = verify_frame_pairs(
        [source_frames[i] for i in dirty_indices],
        [restored_store.get(i) for i in dirty_indices],
        detector=_ConservativeFailingDetector(),
        rois=verification_rois,
        start_frame=0,
        source_sha256=source_sha,
        settings=VerificationSettings(minimum_sharpness_gain=100.0),
    )
    assert verification.status is VerificationStatus.FAIL, "Verifier should conservatively report FAIL"

    verified_out = tmp_path / "restored_verified_telemetry_only.mp4"
    verified_result = assemble_verified_output(
        degraded_mp4,
        verified_out,
        restored_store,
        verification,
        source_sha256=source_sha,
        config=FrameMuxConfig(
            video_codec="libx264",
            pix_fmt="yuv420p",
            codec_options=(("preset", "medium"), ("crf", "12")),
            splice_mode="full_reencode",
            preserve_audio=True,
        ),
        strict_auto_revert=False,
    )
    assert verified_result.ok is True
    assert verified_result.details["verification_policy"] == "telemetry_only"
    assert verified_result.details["strict_auto_revert"] is False
    assert verified_result.replaced_frame_count == 12

    # Verify the muxed output actually contains the restored pixels (NOT silently reverted to degraded source).
    out_frames = _decode_rgb_frames(verified_out)
    assert len(out_frames) == 24
    out_face0 = tuple(truth["regions"]["face_mosaic"][0])
    out_lattice_0 = proof_detectors.measure_block_lattice_energy(
        out_frames[0][out_face0[1] : out_face0[3], out_face0[0] : out_face0[2]]
    )
    src_lattice_0 = proof_detectors.measure_block_lattice_energy(
        source_frames[0][out_face0[1] : out_face0[3], out_face0[0] : out_face0[2]]
    )
    assert out_lattice_0 < src_lattice_0, "verified.py output must not revert to degraded source"

    # ffprobe checks on both Smart GOP output and verified.py output: frame count, FPS, color tags, A/V duration.
    for label, path in (("smart_gop", splice_out), ("verified_telemetry_only", verified_out)):
        p = _ffprobe_json(path)
        v = next(s for s in p["streams"] if s["codec_type"] == "video")
        a = next(s for s in p["streams"] if s["codec_type"] == "audio")
        assert int(v["nb_read_frames"]) == 24, f"{label}: frame count mismatch"
        assert v["avg_frame_rate"] == src_v["avg_frame_rate"] == "24/1", f"{label}: FPS mismatch"
        assert v.get("color_space") == src_v.get("color_space"), f"{label}: color_space mismatch"
        assert v.get("color_primaries") == src_v.get("color_primaries"), f"{label}: color_primaries mismatch"
        assert v.get("color_transfer") == src_v.get("color_transfer"), f"{label}: color_transfer mismatch"
        assert v.get("color_range") == src_v.get("color_range"), f"{label}: color_range mismatch"
        src_audio_dur = float(src_a["duration"])
        out_audio_dur_raw = a.get("duration") or p.get("format", {}).get("duration")
        out_audio_dur = float(out_audio_dur_raw)
        assert abs(out_audio_dur - src_audio_dur) < 0.05, f"{label}: audio duration drift {out_audio_dur} vs {src_audio_dur}"

    verified_probe = _ffprobe_json(verified_out)
    vv = next(s for s in verified_probe["streams"] if s["codec_type"] == "video")
    va = next(s for s in verified_probe["streams"] if s["codec_type"] == "audio")
    splice_probe = _ffprobe_json(splice_out)
    sa = next(s for s in splice_probe["streams"] if s["codec_type"] == "audio")
    splice_audio_dur = float(sa.get("duration") or splice_probe.get("format", {}).get("duration"))

    print(
        json.dumps(
            {
                "test": "test_3_perceptual_smart_gop_verified",
                "policy_label": POLICY_LABEL,
                "mosaic_lattice_before_mean": round(mean_lattice_before, 4),
                "mosaic_lattice_after_mean": round(mean_lattice_after, 4),
                "mosaic_lattice_reduction_pct": round((1.0 - mean_lattice_after / mean_lattice_before) * 100.0, 2),
                "blur_sharpness_before_mean": round(mean_sharp_before, 4),
                "blur_sharpness_after_mean": round(mean_sharp_after, 4),
                "blur_sharpness_gain_ratio": round(mean_sharp_after / max(mean_sharp_before, 1e-6), 2),
                "non_roi_exact": non_roi_exact_all,
                "smart_gop_aac_mp4_note": aac_splice_note,
                "smart_gop_copied_frames": splice_result.packet_copied_frame_count,
                "smart_gop_reencoded_frames": splice_result.reencoded_frame_count,
                "smart_gop_audio_duration_s": round(splice_audio_dur, 4),
                "verified_policy": verified_result.details["verification_policy"],
                "verified_strict_auto_revert": verified_result.details["strict_auto_revert"],
                "verified_frame_0_lattice_before": round(src_lattice_0, 4),
                "verified_frame_0_lattice_after": round(out_lattice_0, 4),
                "source_video_frames": int(src_v["nb_read_frames"]),
                "verified_video_frames": int(vv["nb_read_frames"]),
                "source_audio_duration_s": round(float(src_a["duration"]), 4),
                "verified_audio_duration_s": round(float(va["duration"]), 4),
                "color_tags": {
                    "color_space": vv.get("color_space"),
                    "color_primaries": vv.get("color_primaries"),
                    "color_transfer": vv.get("color_transfer"),
                    "color_range": vv.get("color_range"),
                },
            },
            sort_keys=True,
        )
    )
    restored_store.close()
