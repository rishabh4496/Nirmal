from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nirmal.api.v2_executor import (
    _manual_scan_rois,
    _restore_with_optional_specialist_adapter,
    _restoration_execution_kwargs,
)
from nirmal.core.models_v2 import RestorationSettings
from nirmal.engines.kiyo_v4_engine import _fit_to_canvas
from nirmal.muxer.frame_mux import ReplacementFrameStore
from nirmal.muxer.verified import VerifiedAssemblyRejectedError, require_verified_assembly
from nirmal.restore.multi_specialist import (
    FrameRegions,
    MultiSpecialistConfig,
    MultiSpecialistOrchestrator,
    RegionPlan,
    _restore_ltx_window_with_oom_tiles,
)
from nirmal.scheduler.resources import classify_vram_tier, resident_model_limit
from nirmal.verifier.stage import (
    CheckStatus,
    MetricCheck,
    RetryRecommendation,
    VerificationResult,
    VerificationStatus,
)


SOURCE_SHA = hashlib.sha256(b"pipeline truth source").hexdigest()


def _failed_result() -> VerificationResult:
    checks = {
        name: MetricCheck(CheckStatus.FAIL, 0.9, 0.1, "test quality failure")
        for name in (
            "residual_mosaic_fraction",
            "sharpness_gain",
            "temporal_excess",
            "seam_edge_excess",
        )
    }
    return VerificationResult(
        status=VerificationStatus.FAIL,
        metrics=checks,
        frame_count=1,
        retry=RetryRecommendation(False, 0, 0, "review"),
        start_frame=0,
        source_sha256=SOURCE_SHA,
    )


def test_verified_assembly_default_preserves_restored_frames_and_adds_review_telemetry() -> None:
    frame = np.full((4, 4, 3), (180, 30, 50), dtype=np.uint8)
    replacements = ReplacementFrameStore(expected_hw=(4, 4), expected_frame_count=1)
    replacements.put(0, frame)

    telemetry = require_verified_assembly(
        replacements,
        _failed_result(),
        source_sha256=SOURCE_SHA,
    )

    assert telemetry["verification_policy"] == "telemetry_only"
    assert telemetry["strict_auto_revert"] is False
    assert telemetry["telemetry_badges"][0]["badges"] == ["quality_review", "review_required"]
    assert telemetry["span_quality"][0]["scores"]["residual_mosaic_fraction"] == {
        "value": 0.9,
        "threshold": 0.1,
        "status": "fail",
    }
    np.testing.assert_array_equal(replacements.get(0), frame)


def test_verified_assembly_strict_mode_rejects_quality_failure() -> None:
    replacements = ReplacementFrameStore(expected_hw=(4, 4), expected_frame_count=1)
    replacements.put(0, np.zeros((4, 4, 3), dtype=np.uint8))

    with pytest.raises(VerifiedAssemblyRejectedError):
        require_verified_assembly(
            replacements,
            _failed_result(),
            source_sha256=SOURCE_SHA,
            strict_auto_revert=True,
        )


def test_kiyo_canvas_padding_keeps_native_rgb_pixels_without_resampling() -> None:
    source = np.arange(1 * 259 * 319 * 3, dtype=np.uint8).reshape(1, 259, 319, 3)

    canvas, (fit_h, fit_w, top, left, canvas_h, canvas_w) = _fit_to_canvas(np, None, source)

    assert canvas.shape == (1, 320, 320, 3)
    assert (fit_h, fit_w) == (259, 319)
    assert (canvas_h, canvas_w) == (320, 320)
    np.testing.assert_array_equal(
        canvas[:, top : top + fit_h, left : left + fit_w], source
    )


def test_unified_deep_model_receives_native_pixels_soft_mask_and_temporal_stack(tmp_path) -> None:
    source = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    source[:, 16:48, 16:48] = np.arange(3, dtype=np.uint8)[:, None, None, None] * 20 + 80
    input_path = tmp_path / "native.rgb"
    output_path = tmp_path / "restored.rgb"
    source_map = np.memmap(input_path, mode="w+", dtype=np.uint8, shape=source.shape)
    source_map[:] = source
    source_map.flush()
    del source_map

    class RecordingRestorer:
        calls: list[tuple[np.ndarray, np.ndarray | None]] = []

        def restore(self, crops: np.ndarray, *, roi_masks: np.ndarray | None = None, **_: Any) -> Any:
            self.calls.append((crops.copy(), None if roi_masks is None else roi_masks.copy()))
            return SimpleNamespace(
                data=np.ascontiguousarray(crops).tobytes(),
                shape=crops.shape,
                color_order="RGB",
                runtime={},
            )

    restorer = RecordingRestorer()
    orchestrator = MultiSpecialistOrchestrator(
        MultiSpecialistConfig(
            performance_mode="balanced",
            device="cpu",
            ltx_window_frames=9,
            ltx_overlap_frames=2,
            ltx_crop_margin_px=0,
            ltx_feather_px=4,
        ),
        memory_cleanup_hook=lambda: None,
    )
    regions = tuple(
        FrameRegions(index, (RegionPlan("mosaic_ltx", (16, 16, 48, 48)),), 0)
        for index in range(3)
    )

    frames_done, _ = orchestrator._run_unified_ltx_stage(
        np=np,
        input_path=input_path,
        output_path=output_path,
        original=source,
        regions=regions,
        restorer=restorer,
        cancel_check=None,
        progress_callback=None,
    )

    assert frames_done == 3
    assert restorer.calls
    crops, masks = restorer.calls[0]
    assert crops.shape[0] == 3
    np.testing.assert_array_equal(crops, source)
    assert masks is not None and masks.shape == (3, 64, 64)
    assert float(masks.max()) == pytest.approx(1.0)
    assert float(masks.min()) == pytest.approx(0.0)


def test_rgb_float_normalization_and_residual_clamp() -> None:
    torch = pytest.importorskip("torch")
    from nirmal.engines.blur_restorer import BlurRestorerClient, _postprocess_restored_crop
    from nirmal.engines.face_restorer import FaceRestorerClient

    seen_blur: list[Any] = []

    class BlurIdentity:
        def __call__(self, tensor: Any) -> Any:
            seen_blur.append(tensor.detach().clone())
            return tensor

    blur = object.__new__(BlurRestorerClient)
    blur._descriptor = BlurIdentity()
    blur._torch = torch
    blur.device = torch.device("cpu")
    blur._autocast_fp16 = False
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    inferred = blur._infer_tiles([rgb])[0]
    np.testing.assert_array_equal(inferred, rgb)
    assert seen_blur[0][0, :, 0, 0].tolist() == pytest.approx([1.0, 0.0, 0.0])

    seen_face: list[Any] = []

    class FaceIdentity:
        def __call__(self, tensor: Any, **_: Any) -> Any:
            seen_face.append(tensor.detach().clone())
            return tensor

    face = object.__new__(FaceRestorerClient)
    face._torch = torch
    face._model = FaceIdentity()
    face._closed = False
    face._backend = "codeformer"
    face._descriptor = object()
    face._model_kwargs = {}
    face.config = SimpleNamespace(device="cpu", use_fp16=False, fidelity_weight=0.7)
    face_input = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
    face_input[:, 0] = 255.0
    face_out = face._run_model_batch(face_input)
    assert seen_face[0][0, :, 0, 0].tolist() == pytest.approx([1.0, -1.0, -1.0])
    assert float(face_out.min()) >= 0.0 and float(face_out.max()) <= 255.0
    assert face_out[0, :, 0, 0].tolist() == pytest.approx([255.0, 0.0, 0.0])

    reference = np.full((12, 12, 3), 250.0, dtype=np.float32)
    restored = np.full((12, 12, 3), 255.0, dtype=np.float32)
    post = _postprocess_restored_crop(reference, restored, 0.8, device="cpu")
    assert np.isfinite(post).all()
    assert float(post.min()) >= 0.0 and float(post.max()) <= 255.0


def test_multi_specialist_steps_down_native_tiles_after_cuda_oom() -> None:
    source = np.full((1, 200, 1100, 3), 127, dtype=np.uint8)

    class OutOfMemoryError(RuntimeError):
        pass

    class OomThenTileRestorer:
        def restore(self, crops: np.ndarray, **_: Any) -> Any:
            if crops.shape[2] > 768:
                raise OutOfMemoryError("CUDA out of memory")
            return SimpleNamespace(
                data=np.ascontiguousarray(crops).tobytes(),
                shape=crops.shape,
                color_order="RGB",
                runtime={},
            )

    restored, runtime = _restore_ltx_window_with_oom_tiles(
        OomThenTileRestorer(),
        source,
        lead_stack=None,
        roi_masks=np.ones((1, 200, 1100), dtype=np.float32),
        strength=1.0,
        adapter_path=None,
    )

    assert runtime == {"oom_tile_size": 768, "oom_tile_count": 2}
    np.testing.assert_array_equal(restored[0], source[0])


def test_vram_tier_budgets_keep_6gb_single_resident_and_scale_up() -> None:
    assert classify_vram_tier(6 * 1024**3, "NVIDIA GeForce RTX 3060") == "TIER_6GB_RTX3060"
    assert classify_vram_tier(8 * 1024**3, "Generic GPU") == "TIER_8GB"
    assert classify_vram_tier(16 * 1024**3, "Generic GPU") == "TIER_16GB"
    assert classify_vram_tier(24 * 1024**3, "Generic GPU") == "TIER_24GB_PLUS"
    assert resident_model_limit("TIER_6GB_RTX3060") == 1
    assert resident_model_limit("TIER_12GB_RTX4070") == 2
    assert resident_model_limit("TIER_24GB_PLUS") == 4
    assert MultiSpecialistOrchestrator(
        MultiSpecialistConfig(vram_tier="TIER_6GB_RTX3060"),
        memory_cleanup_hook=lambda: None,
    ).resident_model_limit == 1


def test_v2_restoration_settings_accept_new_coverage_face_lora_and_verification_fields() -> None:
    settings = RestorationSettings.model_validate(
        {
            "coverage_mode": "manual_brush",
            "manual_strokes": [
                {
                    "stroke_id": "brush-1",
                    "frame_index": 3,
                    "points": [[0.2, 0.3], [0.5, 0.6]],
                    "radius_px": 12.0,
                    "erase": False,
                }
            ],
            "face_fidelity": 0.82,
            "reference_frame_index": 5,
            "lora_modules": [
                {"path": "C:\\models\\adapter.safetensors", "enabled": True, "strength": 1.0}
            ],
            "strict_auto_revert": True,
        }
    )
    assert settings.coverage_mode == "manual_brush"
    assert settings.face_fidelity == pytest.approx(0.82)
    assert settings.reference_frame_index == 5
    assert settings.lora_modules[0]["enabled"] is True
    assert settings.strict_auto_revert is True
    assert RestorationSettings().coverage_mode == "auto_spans"
    assert RestorationSettings().strict_auto_revert is False
    routed = _restoration_execution_kwargs(settings.model_dump(mode="json"), "balanced")
    assert routed["coverage_mode"] == "manual_brush"
    assert routed["face_fidelity"] == pytest.approx(0.82)
    assert routed["reference_frame_index"] == 5
    assert routed["lora_modules"] == settings.model_dump(mode="json")["lora_modules"]
    assert routed["strict_auto_revert"] is True


def test_v2_dispatch_routes_deep_and_manual_jobs_to_canonical_specialist_graph() -> None:
    calls: list[str] = []

    def fallback(**_: Any) -> Any:
        calls.append("legacy")
        return SimpleNamespace(status="completed")

    manifest = SimpleNamespace(
        spans=(SimpleNamespace(kind="mosaic_ltx", start_frame=1, end_frame=2, rois=()),)
    )
    with pytest.raises(ValueError, match="Specialist restoration requires"):
        _restore_with_optional_specialist_adapter(
            fallback,
            restore_kwargs={"manifest": manifest},
            specialist_kwargs=_restoration_execution_kwargs(
                {"coverage_mode": "manual_brush", "manual_strokes": [{"stroke_id": "s"}]},
                "balanced",
            ),
        )
    assert calls == []

    full_frame = _manual_scan_rois(
        {"coverage_mode": "full_frame"}, frame_count=5, width=1920, height=1080
    )
    assert len(full_frame) == 1
    assert (full_frame[0].start_frame, full_frame[0].end_frame) == (0, 4)
    brush = _manual_scan_rois(
        {
            "coverage_mode": "manual_brush",
            "manual_strokes": [
                {
                    "stroke_id": "paint-1",
                    "frame_index": 3,
                    "points": [[0.25, 0.4], [0.5, 0.6]],
                    "radius_px": 8.0,
                    "erase": False,
                }
            ],
        },
        frame_count=5,
        width=200,
        height=100,
    )
    assert len(brush) == 1
    assert (brush[0].start_frame, brush[0].end_frame) == (3, 3)
