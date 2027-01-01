"""Tests for verified multi-model registry, downloader, Prior-Demosaic Rescue, tail reflect-padding, and calibrated Stage 3 verifier."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from nirmal.api import registry as api_registry
from nirmal.core.models import SpanKind, SpanRecord, SpanROI, VerificationSettings
from nirmal.engines.ltx_protocol import LtxBounds
from nirmal.engines.ltx_worker import LtxAvailability, LtxRestorationResult, LtxWorkerConfig
from nirmal.engines.multi_model import (
    EngineExecutionRequest,
    FlashVSRPlusAdapter,
    KiyoLtxAdapter,
    Ltx25IcLoraAdapter,
    MultiModelEngineError,
    OpenJasnaLtxAdapter,
    SUPPORTED_MULTI_MODEL_IDS,
    SeedVR2Adapter,
    VramTier,
    create_engine_adapter,
    crop_from_mod128,
    hardware_profile_for_tier,
    pad_to_mod128,
    release_gpu_memory,
    select_vram_tier,
)
from nirmal.engines.prior_demosaic_rescue import (
    DEFAULT_GUIDED_REANCHOR_STRENGTH,
    PriorDemosaicRescueConfig,
    PriorDemosaicRescueMode,
    PriorDemosaicRescueUnavailableError,
    apply_guided_reanchor_grid,
    match_source_luminance_and_grain,
    normalize_rescue_mode,
    run_direct_diffusion_refine,
    run_max_photorealism_two_stage,
    run_prior_demosaic_rescue,
)
from nirmal.models import downloader as model_downloader
from nirmal.models.downloader import ModelDownloadProgress, download_model
from nirmal.restore.stage import (
    reflect_pad_crop_stack,
    restore_span,
    trim_reflect_padded_stack,
)
from nirmal.restore.types import RestoreConfig, RestoreSpanStatus
from nirmal.verifier.stage import (
    CheckStatus,
    EscalationAction,
    VerificationStatus,
    compute_sharpness_gain,
    plan_verification_escalation,
    run_verification_escalation_loop,
    verify_frame_pairs,
)


def _uid() -> str:
    return str(uuid.uuid4())


class _FakeModelResponse:
    def __init__(self, body: bytes, *, url: str, declared_length: int | None = None, on_read=None) -> None:
        self._body = body
        self._offset = 0
        self._url = url
        self._on_read = on_read
        self.headers = {} if declared_length is None else {"Content-Length": str(declared_length)}
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if self._on_read is not None:
            self._on_read()
        end = len(self._body) if size < 0 else min(len(self._body), self._offset + size)
        chunk = self._body[self._offset : end]
        self._offset = end
        return chunk

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self.closed = True


class _RecordingLtxWorker:
    def __init__(self, *, fill_color: tuple[int, int, int] = (190, 90, 150)) -> None:
        self.config = LtxWorkerConfig(enabled=True, bounds=LtxBounds())
        self.fill_color = fill_color
        self.calls: list[dict[str, Any]] = []

    def check_availability(self, *, adapter_path=None) -> LtxAvailability:
        return LtxAvailability(available=True)

    def restore(self, crops, **kwargs) -> LtxRestorationResult:
        arr = np.array(crops, copy=True)
        self.calls.append({"crops": arr, **kwargs})
        shape = tuple(kwargs["crops_shape"])
        out = np.full(shape, self.fill_color, dtype=np.uint8)
        data = out.tobytes()
        return LtxRestorationResult(
            request_id=f"rec-{len(self.calls)}",
            data=data,
            shape=shape,
            dtype="uint8",
            color_order="RGB",
            sha256=hashlib.sha256(data).hexdigest(),
            runtime={"recorded": True},
        )


def _write_clip(path: Path, frames: list[np.ndarray], fps: int = 24) -> None:
    encoder = "libx264" if "libx264" in av.codecs_available else "mpeg4"
    h, w = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(encoder, rate=fps)
        stream.codec_context.width = w
        stream.codec_context.height = h
        stream.codec_context.pix_fmt = "yuv420p"
        if encoder == "libx264":
            stream.codec_context.options = {"preset": "ultrafast", "crf": "0"}
        for arr in frames:
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


# ---------------------------------------------------------------------------
# 1. API Registry verified artifact-scoped licenses & pinned metadata
# ---------------------------------------------------------------------------


def test_api_registry_assigns_truthful_artifact_scoped_verified_licenses_and_hf_pins() -> None:
    ltx = api_registry.BY_ID["kiyo-ltx-v1.2"]
    assert ltx.license_status == "verified"
    assert ltx.license_id is None  # Mixed GPL-3.0-only + LTX-2.x-Community
    by_name = {a.name: a for a in ltx.artifacts}
    for gpl_name in (
        "detector.safetensors",
        "detector.json",
        "detector-b32-fp16.onnx",
        "detector-restore.safetensors",
        "detector-restore.json",
        "detector-restore-b32-fp16.onnx",
        "restorer.safetensors",
    ):
        assert by_name[gpl_name].license.license_id == "GPL-3.0-only"
        assert by_name[gpl_name].license.status == "verified"
        assert by_name[gpl_name].source_repository == "treehog/kukkiri"
        assert by_name[gpl_name].pinned_revision == "83ba3df794b5831a6be37b6e9c8cc4713a8b2ed7"
        assert by_name[gpl_name].download_url is not None

    for ltx_name in ("transformer.safetensors", "vae.safetensors", "prompt.safetensors", "lora.safetensors"):
        assert by_name[ltx_name].license.license_id == "LTX-2.x-Community"
        assert by_name[ltx_name].license.status == "verified"
        assert by_name[ltx_name].source_repository == "treehog/kukkiri"
        assert by_name[ltx_name].pinned_revision == "83ba3df794b5831a6be37b6e9c8cc4713a8b2ed7"

    assert api_registry.BY_ID["kiyo-v4"].license_id == "GPL-3.0-only"
    assert api_registry.BY_ID["rfdetr-seg-medium"].license_id == "GPL-3.0-only"

    seedvr2 = api_registry.BY_ID["seedvr2-3b"]
    assert seedvr2.license_id == "Apache-2.0"
    assert seedvr2.artifacts[0].expected_bytes == 13566090228
    assert seedvr2.artifacts[0].sha256 == "6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b"
    assert seedvr2.artifacts[0].download_url == (
        "https://huggingface.co/ByteDance-Seed/SeedVR2-3B/resolve/"
        "37255ff8cccfb01071b87f635a5948ca8d53117c/seedvr2_ema_3b.pth"
    )

    flashvsr = api_registry.BY_ID["flashvsr-plus"]
    assert flashvsr.license_id == "Apache-2.0"
    assert flashvsr.artifacts[0].expected_bytes == 5676070392
    assert flashvsr.artifacts[0].sha256 == "7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b"

    open_jasna = api_registry.BY_ID["open-jasna-ltx"]
    assert open_jasna.artifacts[0].source_repository == "ppphhh26/PH-SR-Studio"
    assert open_jasna.artifacts[0].pinned_revision == "fe7b38bc33f795f8775a42265fdd603959c4a440"

    ltx25 = api_registry.BY_ID["ltx-2.5-ic-loras"]
    assert ltx25.artifacts[0].source_repository == "Lightricks/LTX-2.5"
    assert ltx25.artifacts[0].gated is True


# ---------------------------------------------------------------------------
# 2. Pinned HTTPS model downloader (with gated HF_TOKEN handling)
# ---------------------------------------------------------------------------


def test_importing_model_downloader_loads_no_network_stack() -> None:
    package_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys\n"
        f"sys.path.insert(0, {package_root!r})\n"
        "import nirmal.models.downloader\n"
        "banned = [name for name in ('huggingface_hub', 'urllib.request', 'http.client', 'requests', 'httpx') "
        "if name in sys.modules]\n"
        "print(','.join(banned))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert completed.stdout.strip() == ""


def test_model_downloader_verifies_hash_places_atomically_and_handles_gated_hf_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"seedvr2-verified-bytes-payload"
    seed_base = api_registry.BY_ID["seedvr2-3b"]
    patched_seed = replace(
        seed_base,
        artifacts=(
            replace(
                seed_base.artifacts[0],
                expected_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
            ),
        ),
    )
    monkeypatch.setitem(model_downloader.BY_ID, "seedvr2-3b", patched_seed)

    seen_headers: list[dict[str, str]] = []
    progress_events: list[ModelDownloadProgress] = []

    def opener(url: str, timeout: float, headers: dict[str, str]) -> _FakeModelResponse:
        seen_headers.append(dict(headers))
        return _FakeModelResponse(payload, url=url, declared_length=len(payload))

    # Non-gated model must NOT send Authorization even if hf_token is passed.
    res = download_model(
        "seedvr2-3b",
        tmp_path,
        hf_token="hf_should_not_leak",
        progress=progress_events.append,
        opener=opener,
    )
    assert res.status == "installed"
    assert res.ready is True
    assert seen_headers == [{}]
    assert (tmp_path / "seedvr2-3b" / "seedvr2_ema_3b.pth").read_bytes() == payload
    assert [e.stage for e in progress_events][-2:] == ["verifying", "installing"]

    # Second call detects exact match with zero network calls.
    res_again = download_model("seedvr2-3b", tmp_path, opener=opener)
    assert res_again.status == "already_installed"
    assert len(seen_headers) == 1

    # Gated model requires HF_TOKEN and sends Bearer header only when provided.
    gated_payload = b"gated-ltx25-weights"
    ltx25_base = api_registry.BY_ID["ltx-2.5-ic-loras"]
    patched_gated = replace(
        ltx25_base,
        artifacts=(
            replace(
                ltx25_base.artifacts[0],
                pinned_revision="a" * 40,
                expected_bytes=len(gated_payload),
                sha256=hashlib.sha256(gated_payload).hexdigest(),
                gated=True,
            ),
        ),
    )
    monkeypatch.setitem(model_downloader.BY_ID, "ltx-2.5-ic-loras", patched_gated)

    missing_token = download_model("ltx-2.5-ic-loras", tmp_path, hf_token=None, read_env_token=False, opener=opener)
    assert missing_token.status == "failed"
    assert missing_token.reason_code == "hf_token_required"

    gated_headers: list[dict[str, str]] = []

    def gated_opener(url: str, timeout: float, headers: dict[str, str]) -> _FakeModelResponse:
        gated_headers.append(dict(headers))
        return _FakeModelResponse(gated_payload, url=url, declared_length=len(gated_payload))

    ok_gated = download_model("ltx-2.5-ic-loras", tmp_path, hf_token="hf_secret_token", opener=gated_opener)
    assert ok_gated.status == "installed"
    assert gated_headers == [{"Authorization": "Bearer hf_secret_token"}]

    # Cross-host redirects must strip Authorization header.
    http_opener = model_downloader._https_only_opener()
    handler = next(h for h in http_opener.handlers if type(h).__name__ == "_HttpsOnlyRedirects")
    req = urllib.request.Request(
        "https://huggingface.co/Lightricks/LTX-2.5/resolve/aaa/file.safetensors",
        headers={"Authorization": "Bearer hf_secret_token"},
    )
    redirected = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://cdn-lfs.xethub.hf.co/blob?sig=abc",
    )
    assert redirected is not None
    assert "Authorization" not in redirected.headers
    assert "Authorization" not in redirected.unredirected_hdrs


# ---------------------------------------------------------------------------
# 3. Prior-Demosaic Rescue modes
# ---------------------------------------------------------------------------


def test_guided_reanchor_grid_tracks_roi_trajectory_and_preserves_outside_pixels() -> None:
    rng = np.random.default_rng(42)
    crops = rng.integers(20, 230, size=(4, 48, 64, 3), dtype=np.uint8)
    masks = np.zeros((4, 48, 64), dtype=np.float32)
    # Moving 16x16 ROI shifting right by 4px and down by 2px per frame.
    for t in range(4):
        y0, x0 = 8 + t * 2, 10 + t * 4
        masks[t, y0 : y0 + 16, x0 : x0 + 16] = 1.0

    result = apply_guided_reanchor_grid(crops, masks, block_size=8, strength=1.15)
    assert result.effective_strength == pytest.approx(1.15)
    assert result.phase_offsets == ((0, 0), (4, 2), (8, 4), (12, 6))
    assert all(c == 256 for c in result.masked_pixel_counts)

    # Every pixel outside the mask must be bit-for-bit identical.
    outside = masks <= 0.5
    assert np.array_equal(result.anchored_crops[outside], crops[outside])
    # Inside the ROI, pixels are block-averaged (differs from random noise input).
    inside = masks > 0.5
    assert not np.array_equal(result.anchored_crops[inside], crops[inside])


def test_prior_demosaic_rescue_all_three_modes_and_luminance_grain_matching() -> None:
    rng = np.random.default_rng(7)
    crops = rng.integers(60, 160, size=(3, 32, 32, 3), dtype=np.uint8)
    masks = np.zeros((3, 32, 32), dtype=np.float32)
    masks[:, 8:24, 8:24] = 1.0

    assert normalize_rescue_mode("auto_guided") is PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX
    assert normalize_rescue_mode("direct_diffusion") is PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE
    assert normalize_rescue_mode("two_stage") is PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE

    # Mode 1: Guided Re-Anchor LTX
    seen_strengths: list[float] = []
    ltx_adapter = create_engine_adapter(
        "kiyo-ltx-v1.2",
        backend=lambda x, opts: (seen_strengths.append(opts["strength"]) or np.full_like(x, 140)),
    )
    res1 = run_prior_demosaic_rescue(
        crops,
        masks,
        config=PriorDemosaicRescueConfig(mode=PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX),
        ltx_engine=ltx_adapter,
    )
    assert res1.mode is PriorDemosaicRescueMode.GUIDED_REANCHOR_LTX
    assert res1.strength_used == pytest.approx(DEFAULT_GUIDED_REANCHOR_STRENGTH)
    assert seen_strengths == [DEFAULT_GUIDED_REANCHOR_STRENGTH]
    assert np.array_equal(res1.crops[masks == 0.0], crops[masks == 0.0])

    # Mode 2: Direct Diffusion Refine (SeedVR2-3B)
    seed_adapter = create_engine_adapter(
        "seedvr2-3b",
        backend=lambda x, opts: np.clip(x.astype(np.int16) + 25, 0, 255).astype(np.uint8),
    )
    res2 = run_direct_diffusion_refine(crops, masks, engine=seed_adapter)
    assert res2.mode is PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE
    assert res2.engine_id == "seedvr2-3b"
    assert np.array_equal(res2.crops[masks == 0.0], crops[masks == 0.0])

    # Mode 3: Max Photorealism Two-Stage (LTX -> 4x polisher downsample -> luminance/grain match)
    polisher = create_engine_adapter(
        "flashvsr-plus",
        backend=lambda x, opts: np.repeat(np.repeat(np.full_like(x, 210), 2, axis=1), 2, axis=2),
    )
    res3 = run_max_photorealism_two_stage(crops, masks, ltx_engine=ltx_adapter, polisher_engine=polisher)
    assert res3.mode is PriorDemosaicRescueMode.MAX_PHOTOREALISM_TWO_STAGE
    assert res3.engine_id == "kiyo-ltx-v1.2"
    assert res3.polisher_engine_id == "flashvsr-plus"
    assert res3.crops.shape == crops.shape
    assert np.array_equal(res3.crops[masks == 0.0], crops[masks == 0.0])

    # Luminance matching pulls bright ROI back toward darker surrounding ring.
    matched = match_source_luminance_and_grain(crops, np.full_like(crops, 220), masks)
    assert float(matched[:, 8:24, 8:24].mean()) < 220.0
    assert np.array_equal(matched[masks == 0.0], crops[masks == 0.0])

    # Missing required engine fails closed.
    with pytest.raises(PriorDemosaicRescueUnavailableError):
        run_prior_demosaic_rescue(
            crops,
            masks,
            config=PriorDemosaicRescueConfig(mode=PriorDemosaicRescueMode.DIRECT_DIFFUSION_REFINE),
        )


# ---------------------------------------------------------------------------
# 4. Multi-Model Engine Adapters & Hardware Profiles
# ---------------------------------------------------------------------------


def test_hardware_profiles_for_rtx4070_12gb_and_rtx3060_6gb() -> None:
    assert select_vram_tier(12 * 1024**3) is VramTier.TIER_12GB_RTX4070
    assert select_vram_tier(6 * 1024**3) is VramTier.TIER_6GB_RTX3060
    assert select_vram_tier(None) is VramTier.TIER_6GB_RTX3060

    p4070 = hardware_profile_for_tier(VramTier.TIER_12GB_RTX4070)
    assert p4070.quantization == "fp8"
    assert p4070.teacache_enabled is True
    assert p4070.low_memory is False
    assert p4070.use_apex is False
    assert p4070.attention_backend == "sdpa"

    p3060 = hardware_profile_for_tier(VramTier.TIER_6GB_RTX3060)
    assert p3060.quantization == "nf4"
    assert p3060.block_offload is True
    assert p3060.tiled_vae is True
    assert p3060.max_crop_size == 512
    assert p3060.low_memory is True
    assert p3060.vram_cap_mb <= 6144

    p3060_int8 = hardware_profile_for_tier(VramTier.TIER_6GB_RTX3060, quantization_override="int8")
    assert p3060_int8.quantization == "int8"

    mem_info = release_gpu_memory()
    assert "gc_collected" in mem_info


def test_all_six_multi_model_adapters_enforce_contracts_mod128_and_vram_guards(tmp_path: Path) -> None:
    assert set(SUPPORTED_MULTI_MODEL_IDS) == {
        "kiyo-ltx-v1.2",
        "kiyo-v4",
        "open-jasna-ltx",
        "seedvr2-3b",
        "flashvsr-plus",
        "ltx-2.5-ic-loras",
    }

    # Open Jasna LTX defaults to 121-frame window / 17-frame overlap.
    jasna = create_engine_adapter("open-jasna-ltx")
    assert isinstance(jasna, OpenJasnaLtxAdapter)
    assert (jasna.default_window_frames, jasna.default_overlap_frames) == (121, 17)

    # SeedVR2 is pure-PyTorch Windows-safe (use_apex=False, attention_backend='sdpa').
    seed = create_engine_adapter("seedvr2-3b")
    assert isinstance(seed, SeedVR2Adapter)
    seed_args = seed.build_runtime_args(hardware_profile_for_tier(VramTier.TIER_6GB_RTX3060))
    assert seed_args["pure_pytorch"] is True
    assert seed_args["use_apex"] is False
    assert seed_args["attention_backend"] == "sdpa"
    assert seed_args["low_memory"] is True

    # FlashVSR+ enforces --hardware-profile generic, --decode-every 8, and mod-128 pad/crop guard.
    observed_padded_shapes: list[tuple[int, ...]] = []
    flash = create_engine_adapter(
        "flashvsr-plus",
        backend=lambda x, opts: (observed_padded_shapes.append(tuple(x.shape)) or x.copy()),
    )
    assert isinstance(flash, FlashVSRPlusAdapter)
    flash_args = flash.build_runtime_args(hardware_profile_for_tier(VramTier.TIER_12GB_RTX4070))
    assert flash_args["hardware_profile_flag"] == "generic"
    assert "--hardware-profile" in flash_args["cli_flags"]
    assert "--decode-every" in flash_args["cli_flags"]
    assert flash_args["decode_every"] == 8

    odd_crops = np.full((2, 70, 90, 3), 123, dtype=np.uint8)
    padded, pad_hw = pad_to_mod128(odd_crops)
    assert padded.shape == (2, 128, 128, 3)
    assert pad_hw == (58, 38)
    assert crop_from_mod128(padded, (70, 90)).shape == (2, 70, 90, 3)

    flash_res = flash.restore(EngineExecutionRequest(crops=odd_crops))
    assert observed_padded_shapes == [(2, 128, 128, 3)]
    assert flash_res.frames.shape == (2, 70, 90, 3)

    # RTX 3060 6GB rejects >512px crop without tiling.
    oversized = np.zeros((1, 544, 544, 3), dtype=np.uint8)
    with pytest.raises(MultiModelEngineError, match="512x512"):
        flash.restore(
            EngineExecutionRequest(
                crops=oversized,
                hardware_profile=hardware_profile_for_tier(VramTier.TIER_6GB_RTX3060),
            )
        )

    # Kiyo LTX rejects non-.safetensors LoRA adapter and accepts valid .safetensors LoRA.
    bad_lora = tmp_path / "custom.pt"
    bad_lora.write_bytes(b"unsafe")
    good_lora = tmp_path / "custom.safetensors"
    good_lora.write_bytes(b"safe-lora")
    kiyo = create_engine_adapter("kiyo-ltx-v1.2", backend=lambda x, _opts: x.copy())
    assert isinstance(kiyo, KiyoLtxAdapter)
    assert not kiyo.check_availability(adapter_path=bad_lora).available
    assert kiyo.check_availability(adapter_path=good_lora).available

    # LTX-2.5 IC-LoRAs reports hf_token_required when missing local weights and no HF_TOKEN.
    ltx25 = create_engine_adapter("ltx-2.5-ic-loras", weights_root=tmp_path, hf_token="")
    assert isinstance(ltx25, Ltx25IcLoraAdapter)
    avail = ltx25.check_availability()
    assert not avail.available
    assert avail.code == "hf_token_required"
    assert avail.requires_hf_token is True


# ---------------------------------------------------------------------------
# 5. 8-Frame Tail Reflect-Padding & Rescue Integration in restore/stage.py
# ---------------------------------------------------------------------------


def test_reflect_pad_and_trim_tail_frames_and_restore_span_integration(tmp_path: Path) -> None:
    base = np.arange(4 * 4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 4, 3)
    padded = reflect_pad_crop_stack(base, 8)
    assert padded.shape == (12, 4, 4, 3)
    # First reflected frame matches frame index 2 (mirror around last frame 3).
    assert np.array_equal(padded[4], base[2])
    assert np.array_equal(padded[5], base[1])
    assert np.array_equal(padded[6], base[0])
    assert np.array_equal(trim_reflect_padded_stack(padded, 4), base)

    # Single-frame stack repeats safely.
    single = base[:1]
    assert reflect_pad_crop_stack(single, 8).shape == (9, 4, 4, 3)

    # End-to-end restore_span pads ONLY the final window by 8 frames and trims output cleanly.
    video_path = tmp_path / "tail_pad.mp4"
    frames = [np.full((48, 64, 3), (30 + i * 10, 70, 120), dtype=np.uint8) for i in range(10)]
    _write_clip(video_path, frames)

    span = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=9,
        kind=SpanKind.MOSAIC_LTX,
        rois=[SpanROI(frame=0, x0=12, y0=12, x1=36, y1=36)],
    )
    worker = _RecordingLtxWorker()
    emitted: dict[int, np.ndarray] = {}
    res = restore_span(
        job_id=_uid(),
        span=span,
        source_path=video_path,
        worker=worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        config=RestoreConfig(window_frames=6, seam_overlap_frames=2, lead_frames=2, crop_margin_px=4, feather_px=2),
        frame_sink=lambda fi, arr: emitted.__setitem__(fi, arr),
    )
    assert res.status is RestoreSpanStatus.RESTORED
    assert res.frames_processed == 10
    assert sorted(emitted) == list(range(10))
    # Window 0 [0..5] has child -> 6 frames (unpadded); Window 1 [4..9] is final -> 6 + 8 = 14 frames!
    assert worker.calls[0]["crops_shape"][0] == 6
    assert worker.calls[1]["crops_shape"][0] == 14
    assert res.runtime["tail_reflect_pad_frames"] == 8

    # Prior-Demosaic Rescue span in restore_span uses guided_reanchor_ltx at elevated strength 1.15.
    rescue_span = SpanRecord(
        span_id=_uid(),
        start_frame=0,
        end_frame=3,
        kind=SpanKind.PRIOR_DEMOSAIC_RESCUE,
        rois=[SpanROI(frame=0, x0=12, y0=12, x1=36, y1=36)],
    )
    rescue_worker = _RecordingLtxWorker()
    res_rescue = restore_span(
        job_id=_uid(),
        span=rescue_span,
        source_path=video_path,
        worker=rescue_worker,  # type: ignore[arg-type]
        frame_width=64,
        frame_height=48,
        config=RestoreConfig(window_frames=4, seam_overlap_frames=0, crop_margin_px=4, feather_px=2, strength=1.05),
    )
    assert res_rescue.status is RestoreSpanStatus.RESTORED
    assert rescue_worker.calls[0]["strength"] == pytest.approx(1.15)
    assert res_rescue.runtime["rescue_mode"] == "guided_reanchor_ltx"


# ---------------------------------------------------------------------------
# 6. Calibrated Stage 3 Verification Gate & Automatic Escalation Retry Loop
# ---------------------------------------------------------------------------


def test_calibrated_verifier_anti_repeat_sharpness_and_escalation_retry_loop() -> None:
    class _FixedDetector:
        def __init__(self, values: list[float]) -> None:
            self._values = list(values)
            self._idx = 0

        def residual_fraction(self, frame_rgb, *, frame_index, rois) -> float:
            val = self._values[min(self._idx, len(self._values) - 1)]
            return val

        def advance(self) -> None:
            self._idx += 1

    # Construct a blurry source and a crisp multi-edge restored clip (positive Laplacian + Sobel gain).
    yy, xx = np.indices((48, 48))
    smooth_wave = (128 + 10 * np.sin(xx / 6.0) * np.cos(yy / 6.0)).astype(np.uint8)
    sharp_bars = (128 + 80 * ((xx // 2) % 2 - 0.5) + 40 * ((yy // 3) % 2 - 0.5)).clip(0, 255).astype(np.uint8)
    src_frame = np.repeat(smooth_wave[..., None], 3, axis=2)
    sharp_frame = np.repeat(sharp_bars[..., None], 3, axis=2)
    # Keep ROI boundary smoothly matched to source (feathered interior) so seam excess stays clean.
    restored_sharp = src_frame.copy()
    restored_sharp[12:36, 12:36] = sharp_frame[12:36, 12:36]

    combined_gain, lap_gain, sobel_gain = compute_sharpness_gain(
        smooth_wave[10:38, 10:38].astype(np.float32) / 255.0,
        sharp_bars[10:38, 10:38].astype(np.float32) / 255.0,
    )
    assert combined_gain is not None and lap_gain is not None and sobel_gain is not None
    assert lap_gain > 0.5 and sobel_gain > 0.5 and combined_gain > 0.5

    rois = [SpanROI(frame=0, x0=10, y0=10, x1=38, y1=38), SpanROI(frame=1, x0=10, y0=10, x1=38, y1=38)]
    source_pair = [src_frame, src_frame.copy()]

    # 1. Automatic strength escalation (+0.10 per retry) succeeds on retry 1.
    det = _FixedDetector([0.35, 0.02])
    recorded_strengths: list[float] = []

    def restore_by_strength(strength: float, rescue_mode: str | None, attempt: int):
        recorded_strengths.append(strength)
        if attempt > 0:
            det.advance()
            return [restored_sharp, restored_sharp.copy()]
        return [src_frame.copy(), src_frame.copy()]

    loop_ok = run_verification_escalation_loop(
        source_pair,
        restore_by_strength,
        detector=det,
        rois=rois,
        initial_strength=1.05,
        settings=VerificationSettings(residual_block_threshold=0.15, minimum_sharpness_gain=0.10, max_retries=2),
    )
    assert loop_ok.final_result.status is VerificationStatus.PASS
    assert loop_ok.final_result.thresholds_calibrated is True
    assert loop_ok.flagged is False
    assert loop_ok.retries_used == 1
    assert recorded_strengths == [pytest.approx(1.05), pytest.approx(1.15)]

    # 2. Direct Diffusion Refine switches to Guided Re-Anchor LTX on failure, then passes.
    det_switch = _FixedDetector([0.30, 0.01])
    seen_modes: list[tuple[float, str | None]] = []

    def restore_switch(strength: float, rescue_mode: str | None, attempt: int):
        seen_modes.append((strength, rescue_mode))
        if rescue_mode == "guided_reanchor_ltx":
            det_switch.advance()
            return [restored_sharp, restored_sharp.copy()]
        return [src_frame.copy(), src_frame.copy()]

    loop_switch = run_verification_escalation_loop(
        source_pair,
        restore_switch,
        detector=det_switch,
        rois=rois,
        initial_strength=1.05,
        initial_rescue_mode="direct_diffusion_refine",
        settings=VerificationSettings(residual_block_threshold=0.15, minimum_sharpness_gain=0.10, max_retries=2),
    )
    assert loop_switch.final_result.status is VerificationStatus.PASS
    assert loop_switch.flagged is False
    assert seen_modes[0] == (pytest.approx(1.05), "direct_diffusion_refine")
    assert seen_modes[1] == (pytest.approx(1.15), "guided_reanchor_ltx")
    assert loop_switch.attempts[0].escalation.action is EscalationAction.SWITCH_TO_GUIDED_REANCHOR

    # 3. Persistently borderline span exhausts max_retries=2 and is flagged for review.
    det_borderline = _FixedDetector([0.17])  # Between 0.15 and 0.15 * 1.25 = 0.1875 -> BORDERLINE
    loop_flagged = run_verification_escalation_loop(
        source_pair,
        lambda _s, _m, _a: [restored_sharp, restored_sharp.copy()],
        detector=det_borderline,
        rois=rois,
        initial_strength=1.05,
        settings=VerificationSettings(residual_block_threshold=0.15, minimum_sharpness_gain=0.10, max_retries=2),
    )
    assert loop_flagged.final_result.status is VerificationStatus.BORDERLINE
    assert loop_flagged.retries_used == 2
    assert loop_flagged.flagged is True
    assert loop_flagged.attempts[-1].escalation.action is EscalationAction.FLAG_FOR_REVIEW

    # 4. Missing detector returns UNAVAILABLE and flags immediately with zero retries.
    unavail = verify_frame_pairs(source_pair, [restored_sharp, restored_sharp.copy()], detector=None, rois=rois)
    assert unavail.status is VerificationStatus.UNAVAILABLE
    plan = plan_verification_escalation(unavail, current_strength=1.05)
    assert plan.action is EscalationAction.FLAG_FOR_REVIEW
    assert plan.flagged is True


# ---------------------------------------------------------------------------
# 7. Resumable model downloads
# ---------------------------------------------------------------------------

_RESUME_PAYLOAD = bytes(range(64))
_RESUME_PARTIAL_DIR = ".nirmal-partial"


class _DroppingResponse:
    """HTTP response fake with a status line that can reset the connection mid-body."""

    def __init__(self, body: bytes, url: str, *, status: int, headers: dict[str, str], drop_after: int | None) -> None:
        self._body = body
        self._offset = 0
        self._url = url
        self._drop_after = drop_after
        self.status = status
        self.headers = headers

    def read(self, size: int = -1) -> bytes:
        if self._drop_after is not None:
            if self._offset >= self._drop_after:
                raise ConnectionResetError("connection dropped")
            size = min(size, self._drop_after - self._offset)
        chunk = self._body[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        pass


class _RangeServer:
    """Opener fake that honours ``Range`` unless told to misbehave."""

    def __init__(
        self,
        payload: bytes = _RESUME_PAYLOAD,
        *,
        drops: tuple[int, ...] = (),
        ignore_range: bool = False,
        content_range: str | None = None,
        open_errors: tuple[BaseException, ...] = (),
        on_range_error: BaseException | None = None,
    ) -> None:
        self.payload = payload
        self.drops = list(drops)
        self.ignore_range = ignore_range
        self.content_range = content_range
        self.open_errors = list(open_errors)
        self.on_range_error = on_range_error
        self.requests: list[str | None] = []

    def __call__(self, url: str, timeout: float, headers: dict[str, str]) -> _DroppingResponse:
        requested = headers.get("Range")
        self.requests.append(requested)
        if self.open_errors:
            raise self.open_errors.pop(0)
        if requested and self.on_range_error is not None:
            raise self.on_range_error
        start = int(requested[len("bytes=") : -1]) if requested and not self.ignore_range else 0
        body = self.payload[start:]
        response_headers = {"Content-Length": str(len(body))}
        if start:
            response_headers["Content-Range"] = self.content_range or (
                f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}"
            )
        drop = self.drops.pop(0) if self.drops else None
        return _DroppingResponse(body, url, status=206 if start else 200, headers=response_headers, drop_after=drop)


@pytest.fixture
def resume_model(monkeypatch: pytest.MonkeyPatch) -> str:
    base = api_registry.BY_ID["seedvr2-3b"]
    artifact = replace(
        base.artifacts[0],
        expected_bytes=len(_RESUME_PAYLOAD),
        sha256=hashlib.sha256(_RESUME_PAYLOAD).hexdigest(),
    )
    monkeypatch.setitem(model_downloader.BY_ID, "seedvr2-3b", replace(base, artifacts=(artifact,)))
    monkeypatch.setattr(model_downloader, "_TRANSFER_CHUNK_BYTES", 8)
    monkeypatch.setattr(model_downloader, "_RETRY_DELAYS_SECONDS", (0.0, 0.0, 0.0), raising=False)
    return "seedvr2-3b"


def _installed(root: Path) -> Path:
    return root / "seedvr2-3b" / "seedvr2_ema_3b.pth"


def _partials(root: Path) -> list[Path]:
    return sorted((root / _RESUME_PARTIAL_DIR).glob("*.part"))


def _interrupt(model_id: str, root: Path, *, after: int = 24) -> Path:
    """Leave ``after`` bytes behind by dropping the connection until retries run out."""
    result = download_model(model_id, root, opener=_RangeServer(drops=(after, 0, 0, 0)))
    assert (result.status, result.reason_code) == ("failed", "download_failed")
    (partial,) = _partials(root)
    assert partial.stat().st_size == after
    return partial


def test_dropped_connection_resumes_with_range_inside_the_same_call(tmp_path: Path, resume_model: str) -> None:
    server = _RangeServer(drops=(24,))
    events: list[ModelDownloadProgress] = []

    result = download_model(resume_model, tmp_path, opener=server, progress=events.append)

    assert result.status == "installed", result.reason
    assert server.requests == [None, "bytes=24-"]
    assert _installed(tmp_path).read_bytes() == _RESUME_PAYLOAD
    done = [e.bytes_done for e in events if e.stage == "downloading"]
    assert done == sorted(done) and done[-1] == len(_RESUME_PAYLOAD)
    assert not (tmp_path / _RESUME_PARTIAL_DIR).exists()


def test_partial_survives_a_failed_call_outside_staging_and_resumes(tmp_path: Path, resume_model: str) -> None:
    partial = _interrupt(resume_model, tmp_path)
    assert not any(p.name.startswith(model_downloader.STAGING_PREFIX) for p in partial.relative_to(tmp_path).parents)
    assert not _installed(tmp_path).exists()
    server = _RangeServer()
    events: list[ModelDownloadProgress] = []

    result = download_model(resume_model, tmp_path, opener=server, progress=events.append)

    assert result.status == "installed", result.reason
    assert server.requests == ["bytes=24-"]
    assert events[0].bytes_done == 24
    assert _installed(tmp_path).read_bytes() == _RESUME_PAYLOAD
    assert not (tmp_path / _RESUME_PARTIAL_DIR).exists()


def test_partial_survives_a_killed_process(tmp_path: Path, resume_model: str) -> None:
    code = f"""
import hashlib, os, sys
from dataclasses import replace
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from nirmal.models import downloader as d

payload = bytes(range(64))
base = d.BY_ID["seedvr2-3b"]
artifact = replace(base.artifacts[0], expected_bytes=64, sha256=hashlib.sha256(payload).hexdigest())
d.BY_ID["seedvr2-3b"] = replace(base, artifacts=(artifact,))
d._TRANSFER_CHUNK_BYTES = 8

class Response:
    status, headers, sent = 200, {{}}, 0
    def read(self, size):
        if self.sent == 24:
            os._exit(7)
        chunk = payload[self.sent : self.sent + size]
        self.sent += len(chunk)
        return chunk
    def geturl(self):
        return "https://huggingface.co/x"
    def close(self):
        pass

d.download_model("seedvr2-3b", {str(tmp_path)!r}, opener=lambda *a: Response())
"""
    completed = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 7, completed.stderr
    (partial,) = _partials(tmp_path)
    assert partial.stat().st_size == 24
    server = _RangeServer()

    result = download_model(resume_model, tmp_path, opener=server)

    assert result.status == "installed", result.reason
    assert server.requests == ["bytes=24-"]
    assert _installed(tmp_path).read_bytes() == _RESUME_PAYLOAD


def test_server_ignoring_range_starts_over(tmp_path: Path, resume_model: str) -> None:
    _interrupt(resume_model, tmp_path)
    server = _RangeServer(ignore_range=True)

    result = download_model(resume_model, tmp_path, opener=server)

    assert result.status == "installed", result.reason
    assert server.requests == ["bytes=24-"]
    assert _installed(tmp_path).read_bytes() == _RESUME_PAYLOAD


@pytest.mark.parametrize("fault", ["content_range", "http_416", "corrupt", "oversized"])
def test_unusable_partial_is_discarded_and_fetched_from_zero(tmp_path: Path, resume_model: str, fault: str) -> None:
    partial = _interrupt(resume_model, tmp_path)
    server = _RangeServer()
    expected_requests: list[str | None] = ["bytes=24-", None]
    if fault == "content_range":
        server.content_range = "bytes 0-63/64"
    elif fault == "http_416":
        server.on_range_error = urllib.error.HTTPError("https://huggingface.co/x", 416, "range", {}, None)
    elif fault == "corrupt":
        partial.write_bytes(b"\xff" * 24)
    else:
        partial.write_bytes(b"\xff" * 99)
        expected_requests = [None]

    result = download_model(resume_model, tmp_path, opener=server)

    assert result.status == "installed", result.reason
    assert server.requests == expected_requests
    assert _installed(tmp_path).read_bytes() == _RESUME_PAYLOAD


def test_complete_verified_partial_installs_without_a_request(tmp_path: Path, resume_model: str) -> None:
    _interrupt(resume_model, tmp_path).write_bytes(_RESUME_PAYLOAD)
    server = _RangeServer()

    result = download_model(resume_model, tmp_path, opener=server)

    assert result.status == "installed", result.reason
    assert server.requests == []


def test_hash_mismatch_after_resume_retries_once_then_leaves_nothing(tmp_path: Path, resume_model: str) -> None:
    _interrupt(resume_model, tmp_path)
    server = _RangeServer(b"\xff" * len(_RESUME_PAYLOAD))

    result = download_model(resume_model, tmp_path, opener=server)

    assert (result.status, result.reason_code) == ("failed", "artifact_hash_mismatch")
    assert server.requests == ["bytes=24-", None]
    assert list(tmp_path.iterdir()) == []


def test_transient_open_errors_retry_and_permanent_ones_keep_the_partial(tmp_path: Path, resume_model: str) -> None:
    def http_error(code: int) -> urllib.error.HTTPError:
        return urllib.error.HTTPError("https://huggingface.co/x", code, "error", {}, None)

    flaky = _RangeServer(open_errors=(http_error(503), urllib.error.URLError(TimeoutError("slow"))))
    assert download_model(resume_model, tmp_path / "flaky", opener=flaky).status == "installed"
    assert flaky.requests == [None, None, None]

    root = tmp_path / "gone"
    partial = _interrupt(resume_model, root)
    gone = _RangeServer(open_errors=(http_error(404),))
    result = download_model(resume_model, root, opener=gone)
    assert (result.status, result.reason_code) == ("failed", "download_failed")
    assert gone.requests == ["bytes=24-"]
    assert partial.stat().st_size == 24


def test_cancel_interrupts_backoff_and_removes_the_partial(
    tmp_path: Path,
    resume_model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_downloader, "_RETRY_DELAYS_SECONDS", (30.0,), raising=False)
    cancel = threading.Event()
    timer = threading.Timer(0.2, cancel.set)
    timer.start()
    started = time.monotonic()

    result = download_model(resume_model, tmp_path, opener=_RangeServer(drops=(24,)), cancel_event=cancel)

    timer.cancel()
    assert result.status == "cancelled"
    assert time.monotonic() - started < 10
    assert list(tmp_path.iterdir()) == []


def test_cancel_raised_by_the_progress_callback_removes_the_partial(tmp_path: Path, resume_model: str) -> None:
    """The Model Hub cancels by raising from its progress callback."""

    class _HubCancel(Exception):
        pass

    cancel = threading.Event()

    def progress(_sample: ModelDownloadProgress) -> None:
        cancel.set()
        raise _HubCancel()

    with pytest.raises(_HubCancel):
        download_model(resume_model, tmp_path, opener=_RangeServer(), cancel_event=cancel, progress=progress)

    assert list(tmp_path.iterdir()) == []


def test_concurrent_download_does_not_share_the_partial(tmp_path: Path, resume_model: str) -> None:
    second: list[Any] = []
    server = _RangeServer()

    def progress(_sample: ModelDownloadProgress) -> None:
        if not second:
            other = _RangeServer()
            thread = threading.Thread(target=lambda: second.append(download_model(resume_model, tmp_path, opener=other)))
            thread.start()
            thread.join(timeout=30)
            second.append(other.requests)

    first = download_model(resume_model, tmp_path, opener=server, progress=progress)

    assert first.status == "installed", first.reason
    assert (second[0].status, second[0].reason_code) == ("failed", "download_in_progress")
    assert second[1] == []
    assert _installed(tmp_path).read_bytes() == _RESUME_PAYLOAD


def test_redirect_keeps_range_and_drops_token_across_hosts() -> None:
    handler = next(
        h for h in model_downloader._https_only_opener().handlers if type(h).__name__ == "_HttpsOnlyRedirects"
    )
    request = urllib.request.Request(
        "https://huggingface.co/a/b/resolve/c/d",
        headers={"Authorization": "Bearer secret", "Range": "bytes=24-"},
    )

    redirected = handler.redirect_request(request, None, 302, "Found", {}, "https://cdn.hf.co/blob")

    assert redirected.headers == {"Range": "bytes=24-"}


def test_overflow_after_bytes_were_written_leaves_nothing(tmp_path: Path, resume_model: str) -> None:
    class _Endless(_RangeServer):
        def __call__(self, url: str, timeout: float, headers: dict[str, str]) -> _DroppingResponse:
            response = super().__call__(url, timeout, headers)
            response.headers = {}
            return response

    server = _Endless(_RESUME_PAYLOAD + b"extra")

    result = download_model(resume_model, tmp_path, opener=server)

    assert (result.status, result.reason_code) == ("failed", "size_mismatch")
    assert server.requests == [None]
    assert list(tmp_path.iterdir()) == []


def test_shutdown_can_cancel_without_losing_the_partial(tmp_path: Path, resume_model: str) -> None:
    """A core shutting down marks the event so the next launch resumes."""
    cancel = threading.Event()

    def progress(sample: ModelDownloadProgress) -> None:
        if sample.bytes_done >= 24:
            cancel.keep_partial = True  # type: ignore[attr-defined]
            cancel.set()

    result = download_model(resume_model, tmp_path, opener=_RangeServer(), cancel_event=cancel, progress=progress)

    assert result.status == "cancelled"
    (partial,) = _partials(tmp_path)
    assert partial.stat().st_size == 24
    server = _RangeServer()
    assert download_model(resume_model, tmp_path, opener=server).status == "installed"
    assert server.requests == ["bytes=24-"]


@pytest.mark.parametrize("status", [416, 503])
def test_redirect_handler_keeps_the_status_of_the_redirect_target(status: int) -> None:
    import urllib.error

    handler = next(
        h for h in model_downloader._https_only_opener().handlers if type(h).__name__ == "_HttpsOnlyRedirects"
    )
    target = "https://us.aws.cdn.hf.co/blob"

    class Parent:
        def open(self, request, timeout=None):  # type: ignore[no-untyped-def]
            raise urllib.error.HTTPError(request.full_url, status, "from the CDN", {}, None)

    handler.parent = Parent()
    request = urllib.request.Request("https://huggingface.co/a/b/resolve/c/d")
    request.timeout = 1

    with pytest.raises(urllib.error.HTTPError) as caught:
        handler.http_error_302(request, io.BytesIO(), 302, "Found", {"location": target})

    assert caught.value.code == status


def test_full_response_of_the_wrong_length_discards_the_stale_partial(tmp_path: Path, resume_model: str) -> None:
    _interrupt(resume_model, tmp_path)
    requests: list[str | None] = []

    def opener(url: str, timeout: float, headers: dict[str, str]) -> _DroppingResponse:
        requests.append(headers.get("Range"))
        if len(requests) == 1:  # ignores Range and declares the wrong size
            return _DroppingResponse(b"x", url, status=200, headers={"Content-Length": "3"}, drop_after=None)
        return _RangeServer()(url, timeout, headers)

    result = download_model(resume_model, tmp_path, opener=opener)

    assert result.status == "installed", result.reason
    assert requests == ["bytes=24-", None]
    assert _installed(tmp_path).read_bytes() == _RESUME_PAYLOAD
